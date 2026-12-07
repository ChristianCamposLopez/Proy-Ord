"""Vectorized PyTorch ANFIS (Takagi-Sugeno-Kang) for multiclass crop recommendation.

Uses original physical units within fixed universes U, log-space firing strengths
with softmax normalization to prevent 7D underflow, binary pruning masks m_r in {0, 1},
and normalized internal MF/consequent scaling for balanced Adam gradients on CPU.
"""

import json
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.data_loader import FEATURE_COLS, PROJECT_ROOT, SEED, load_data
from src.fis_sugeno import (
    SYSTEM_CONFIGS,
    build_uniform_mfs,
    generate_rules_by_clustering,
    get_universe_bounds,
)

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures" / "avance1"


class ANFISNetwork(nn.Module):
    """5-layer vectorized Takagi-Sugeno-Kang ANFIS network."""

    def __init__(
        self,
        num_terms: int,
        antecedent_terms: np.ndarray,
        rule_classes: np.ndarray,
        init_centers: np.ndarray,
        init_sigmas: np.ndarray,
        rule_mask: Optional[np.ndarray] = None,
        num_classes: int = 22,
        order: int = 1,
        sigma_min_ratio: float = 0.02,
    ) -> None:
        super().__init__()
        self.num_features = len(FEATURE_COLS)
        self.num_terms = num_terms
        self.num_classes = num_classes
        self.num_rules = len(rule_classes)
        self.order = order
        self.sigma_min_ratio = sigma_min_ratio

        u_min_np, u_max_np = get_universe_bounds()
        widths_np = u_max_np - u_min_np

        self.register_buffer("u_min", torch.tensor(u_min_np, dtype=torch.float32))
        self.register_buffer("u_max", torch.tensor(u_max_np, dtype=torch.float32))
        self.register_buffer("widths", torch.tensor(widths_np, dtype=torch.float32))
        self.register_buffer(
            "antecedent_terms", torch.tensor(antecedent_terms, dtype=torch.long)
        )
        self.register_buffer(
            "rule_classes", torch.tensor(rule_classes, dtype=torch.long)
        )

        if rule_mask is None:
            mask_np = np.ones(self.num_rules, dtype=np.float32)
        else:
            mask_np = np.asarray(rule_mask, dtype=np.float32)
        self.register_buffer("rule_mask", torch.tensor(mask_np, dtype=torch.float32))

        # Normalized premise parameters in [0, 1] relative to U for balanced gradients
        c_norm = (init_centers - u_min_np[:, None]) / widths_np[:, None]
        s_norm = init_sigmas / widths_np[:, None]
        self.centers_norm = nn.Parameter(torch.tensor(c_norm, dtype=torch.float32))
        self.sigmas_norm = nn.Parameter(
            torch.clamp(torch.tensor(s_norm, dtype=torch.float32), min=sigma_min_ratio)
        )

        # Sugeno consequent parameters: (R, C, F+1) for order 1, (R, C, 1) for order 0
        conseq_dim = (self.num_features + 1) if order == 1 else 1
        init_conseq = torch.zeros(self.num_rules, num_classes, conseq_dim, dtype=torch.float32)
        # Warm-start bias term aligned with clustering rule class
        init_conseq[torch.arange(self.num_rules), self.rule_classes, -1] = 1.0
        self.consequent_weights = nn.Parameter(init_conseq)

    @property
    def centers_phys(self) -> torch.Tensor:
        return self.u_min.unsqueeze(-1) + self.centers_norm * self.widths.unsqueeze(-1)

    @property
    def sigmas_phys(self) -> torch.Tensor:
        return self.sigmas_norm * self.widths.unsqueeze(-1)

    def clamp_premise_params(self) -> None:
        """Keep centers within [0, 1] (i.e. [U_min, U_max]) and sigmas >= sigma_min."""
        with torch.no_grad():
            self.centers_norm.clamp_(0.0, 1.0)
            self.sigmas_norm.clamp_(self.sigma_min_ratio, 1.0)

    def set_rule_mask(self, mask: np.ndarray) -> None:
        with torch.no_grad():
            self.rule_mask.copy_(torch.tensor(mask, dtype=torch.float32, device=self.rule_mask.device))

    def set_mf_params_phys(self, centers_phys: np.ndarray, sigmas_phys: np.ndarray) -> None:
        with torch.no_grad():
            c_norm = (torch.tensor(centers_phys, dtype=torch.float32) - self.u_min.unsqueeze(-1)) / self.widths.unsqueeze(-1)
            s_norm = torch.tensor(sigmas_phys, dtype=torch.float32) / self.widths.unsqueeze(-1)
            self.centers_norm.copy_(c_norm.clamp(0.0, 1.0))
            self.sigmas_norm.copy_(s_norm.clamp(self.sigma_min_ratio, 1.0))

    def active_rules_count(self) -> int:
        return int((self.rule_mask > 0.5).sum().item())

    def active_trainable_params(self) -> int:
        """Count premise parameters + consequent parameters of active rules only."""
        premise_tp = self.centers_norm.numel() + self.sigmas_norm.numel()
        conseq_per_rule = self.num_classes * ((self.num_features + 1) if self.order == 1 else 1)
        return premise_tp + self.active_rules_count() * conseq_per_rule

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Layer 1: Gaussian fuzzification in physical units
        centers = self.centers_phys
        sigmas = torch.clamp(self.sigmas_phys, min=self.sigma_min_ratio * self.widths.unsqueeze(-1))
        diff = x.unsqueeze(-1) - centers.unsqueeze(0)  # (B, 7, K)
        log_mu = -0.5 * (diff / sigmas.unsqueeze(0)) ** 2  # (B, 7, K)

        # Layer 2 & 3: Active rule selection + log-space firing strength + softmax normalization
        active_idx = torch.nonzero(self.rule_mask > 0.5, as_tuple=True)[0]
        ant_active = self.antecedent_terms[active_idx]  # (R_act, 7)

        gather_idx = ant_active.T.unsqueeze(0).expand(x.size(0), -1, -1)  # (B, 7, R_act)
        rule_log_mu = torch.gather(log_mu, dim=2, index=gather_idx)     # (B, 7, R_act)
        log_w = rule_log_mu.sum(dim=1)                                    # (B, R_act)
        w_bar = torch.softmax(log_w, dim=1)                               # (B, R_act)

        # Layers 4 & 5: Sugeno consequents (linear slopes use normalized inputs for stability)
        conseq_active = self.consequent_weights[active_idx]  # (R_act, C, F+1 or 1)
        if self.order == 1:
            x_norm = (x - self.u_min) / self.widths
            x_aug = torch.cat(
                [x_norm, torch.ones(x.size(0), 1, device=x.device, dtype=x.dtype)], dim=1
            )
            rule_out = torch.einsum("bf,rcf->brc", x_aug, conseq_active)
        else:
            rule_out = conseq_active.squeeze(-1).unsqueeze(0).expand(x.size(0), -1, -1)

        logits = torch.einsum("br,brc->bc", w_bar, rule_out)
        return logits


def build_anfis_system(
    system_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int = 22,
    order: int = 1,
    seed: int = SEED,
) -> ANFISNetwork:
    """Create an initialized ANFISNetwork for System A (66), B (110), or C (154)."""
    k_terms = SYSTEM_CONFIGS[system_name]["num_terms"]
    centers, sigmas = build_uniform_mfs(k_terms)
    ant_terms, rule_cls = generate_rules_by_clustering(
        X_train, y_train, num_terms=k_terms, centers=centers, num_classes=num_classes, seed=seed
    )
    return ANFISNetwork(
        num_terms=k_terms,
        antecedent_terms=ant_terms,
        rule_classes=rule_cls,
        init_centers=centers,
        init_sigmas=sigmas,
        num_classes=num_classes,
        order=order,
    )


def train_anfis(
    model: ANFISNetwork,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 0.01,
    weight_decay: float = 1e-4,
    seed: int = SEED,
) -> Dict:
    """Train an ANFISNetwork with Adam + CrossEntropyLoss on Train and monitor Validation."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr).long())
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    X_va_t = torch.from_numpy(X_va)
    y_va_t = torch.from_numpy(y_va).long()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_losses, val_losses, val_f1s = [], [], []
    t_start = time.perf_counter()

    for _ in range(epochs):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            model.clamp_premise_params()
            epoch_loss += loss.item() * xb.size(0)
        train_losses.append(epoch_loss / len(train_ds))

        model.eval()
        with torch.no_grad():
            va_logits = model(X_va_t)
            va_loss = criterion(va_logits, y_va_t).item()
            va_preds = va_logits.argmax(dim=1).numpy()
            va_f1 = float(f1_score(y_va, va_preds, average="macro"))
        val_losses.append(va_loss)
        val_f1s.append(va_f1)

    train_time_s = time.perf_counter() - t_start
    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_f1s": val_f1s,
        "val_f1_final": float(val_f1s[-1]),
        "val_acc_final": float(accuracy_score(y_va, va_preds)),
        "train_time_s": train_time_s,
        "ms_per_epoch": (train_time_s * 1000.0) / epochs,
    }


def evaluate_anfis_no_ga(
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 0.01,
    weight_decay: float = 1e-4,
    order: int = 1,
) -> List[dict]:
    """Train and evaluate ANFIS (no GA) for Systems A, B, and C."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_tr, y_tr, X_va, y_va, X_te, y_te, le, _ = load_data(scale=False)
    num_classes = len(le.classes_)
    X_te_t = torch.from_numpy(X_te)

    all_metrics: List[dict] = []

    for sys_name in ["A", "B", "C"]:
        model = build_anfis_system(
            sys_name, X_tr, y_tr, num_classes=num_classes, order=order, seed=SEED
        )
        history = train_anfis(
            model,
            X_tr,
            y_tr,
            X_va,
            y_va,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            seed=SEED,
        )

        model.eval()
        with torch.no_grad():
            t0 = time.perf_counter()
            te_logits = model(X_te_t)
            inf_ms = ((time.perf_counter() - t0) * 1000.0) / len(X_te)
            te_preds = te_logits.argmax(dim=1).numpy()

        test_acc = float(accuracy_score(y_te, te_preds))
        test_f1 = float(f1_score(y_te, te_preds, average="macro"))
        k_terms = SYSTEM_CONFIGS[sys_name]["num_terms"]

        # Loss curve
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(range(1, epochs + 1), history["train_losses"], label="Train Loss")
        ax.plot(range(1, epochs + 1), history["val_losses"], label="Val Loss")
        ax.set_xlabel("Época")
        ax.set_ylabel("CrossEntropy Loss")
        ax.set_title(f"ANFIS sin GA Sistema {sys_name} ({k_terms} términos) — Curva de Pérdida")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"anfis_loss_sys_{sys_name}.png", dpi=150)
        plt.close(fig)

        # Confusion matrix
        cm = confusion_matrix(y_te, te_preds)
        fig, ax = plt.subplots(figsize=(9, 8))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(
            f"ANFIS sin GA Sistema {sys_name} ({model.active_rules_count()} reglas) — Test F1={test_f1:.4f}"
        )
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")
        ax.set_xticks(range(num_classes))
        ax.set_yticks(range(num_classes))
        ax.set_xticklabels(le.classes_, rotation=90, fontsize=7)
        ax.set_yticklabels(le.classes_, fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"anfis_cm_sys_{sys_name}.png", dpi=150)
        plt.close(fig)

        all_metrics.append(
            {
                "model": f"ANFIS sin GA ({sys_name})",
                "system": sys_name,
                "num_terms": k_terms,
                "active_rules": model.active_rules_count(),
                "trainable_params": model.active_trainable_params(),
                "val_accuracy": round(history["val_acc_final"], 4),
                "val_macro_f1": round(history["val_f1_final"], 4),
                "test_accuracy": round(test_acc, 4),
                "test_macro_f1": round(test_f1, 4),
                "train_time_s": round(history["train_time_s"], 4),
                "ms_per_epoch": round(history["ms_per_epoch"], 2),
                "inference_ms_per_sample": round(inf_ms, 6),
            }
        )

    pd.DataFrame(all_metrics).to_csv(RESULTS_DIR / "anfis_no_ga_metrics.csv", index=False)
    with open(RESULTS_DIR / "anfis_no_ga_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    return all_metrics


if __name__ == "__main__":
    results = evaluate_anfis_no_ga()
    print(json.dumps(results, indent=2))
