"""Standalone MLP baseline (PyTorch) with 30-epoch training and SHAP analysis."""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.data_loader import FEATURE_COLS, PROJECT_ROOT, load_data

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures" / "avance1"


class CropMLP(nn.Module):
    """Dense(64, ReLU) -> Dropout(0.2) -> Dense(32, ReLU) -> Dense(22)."""

    def __init__(self, in_features: int = 7, num_classes: int = 22) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


ACTIVATION_CHOICES = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "gelu": nn.GELU,
}


class FlexibleANN(nn.Module):
    """Configurable dense classifier for the GA + ANN search.

    The architecture is a stack of ``Linear -> [BatchNorm] -> Activation ->
    [Dropout]`` blocks followed by a linear output layer.  Keeping it as a
    plain ``nn.Sequential`` makes the chromosome decoder trivial and the model
    easy to audit.
    """

    def __init__(
        self,
        in_features: int = 7,
        num_classes: int = 22,
        units: tuple[int, ...] = (64, 32),
        activation: str = "relu",
        use_batchnorm: bool = False,
        dropout_rate: float = 0.2,
    ) -> None:
        super().__init__()
        if activation not in ACTIVATION_CHOICES:
            raise ValueError(f"Unknown activation: {activation}")
        if not units:
            raise ValueError("At least one hidden layer is required")

        act_cls = ACTIVATION_CHOICES[activation]
        layers: list[nn.Module] = []
        prev = in_features
        for width in units:
            layers.append(nn.Linear(prev, int(width)))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(int(width)))
            layers.append(act_cls())
            if dropout_rate > 0.0:
                layers.append(nn.Dropout(float(dropout_rate)))
            prev = int(width)
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_classifier(
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    drop_last: bool = False,
) -> dict:
    """Train any torch classifier and monitor Macro F1 on Validation.

    The validation arrays are only used for monitoring and early diagnostics;
    they never participate in the gradient update.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_tr_t = torch.from_numpy(np.asarray(X_tr, dtype=np.float32))
    y_tr_t = torch.from_numpy(np.asarray(y_tr, dtype=np.int64))
    X_val_t = torch.from_numpy(np.asarray(X_val, dtype=np.float32))
    y_val_t = torch.from_numpy(np.asarray(y_val, dtype=np.int64))

    loader = DataLoader(
        TensorDataset(X_tr_t, y_tr_t),
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last,
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_losses: list[float] = []
    val_losses: list[float] = []
    val_f1s: list[float] = []
    t_start = time.perf_counter()

    for _ in range(epochs):
        model.train()
        epoch_loss = 0.0
        seen = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * xb.size(0)
            seen += xb.size(0)
        train_losses.append(epoch_loss / max(1, seen))

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_pred = val_logits.argmax(dim=1).numpy()
        val_losses.append(val_loss)
        val_f1s.append(float(f1_score(y_val, val_pred, average="macro", zero_division=0)))

    train_time_s = time.perf_counter() - t_start
    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_f1s": val_f1s,
        "val_f1_final": float(val_f1s[-1]) if val_f1s else 0.0,
        "val_acc_final": float(accuracy_score(y_val, val_pred)) if val_f1s else 0.0,
        "train_time_s": float(train_time_s),
        "ms_per_epoch": (train_time_s * 1000.0) / max(1, epochs),
    }


def predict_classifier(model: nn.Module, X: np.ndarray) -> np.ndarray:
    """Return class predictions for ``X`` in eval mode."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(np.asarray(X, dtype=np.float32)))
    return logits.argmax(dim=1).numpy()


def train_and_evaluate(
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict:
    """Train standalone MLP on scaled Train, monitor Val, evaluate on Test + SHAP."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    np.random.seed(seed)
    torch.manual_seed(seed)

    X_tr, y_tr, X_va, y_va, X_te, y_te, le, _ = load_data(scale=True)

    train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr).long())
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_va_t = torch.from_numpy(X_va)
    X_te_t = torch.from_numpy(X_te)

    model = CropMLP(in_features=X_tr.shape[1], num_classes=len(le.classes_))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_losses, val_losses, val_f1s = [], [], []
    t_train_start = time.perf_counter()

    for _ in range(epochs):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        train_losses.append(epoch_loss / len(train_ds))

        model.eval()
        with torch.no_grad():
            val_logits = model(X_va_t)
            v_loss = criterion(val_logits, torch.from_numpy(y_va).long()).item()
            v_preds = val_logits.argmax(dim=1).numpy()
            v_f1 = f1_score(y_va, v_preds, average="macro")
        val_losses.append(v_loss)
        val_f1s.append(v_f1)

    train_time_s = time.perf_counter() - t_train_start

    # Test evaluation + inference timing
    model.eval()
    with torch.no_grad():
        t_inf_start = time.perf_counter()
        test_logits = model(X_te_t)
        inf_time_ms = ((time.perf_counter() - t_inf_start) * 1000.0) / len(X_te)
        y_pred = test_logits.argmax(dim=1).numpy()

    test_acc = float(accuracy_score(y_te, y_pred))
    test_f1 = float(f1_score(y_te, y_pred, average="macro"))
    n_params = count_parameters(model)

    # Save training curve
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, epochs + 1), train_losses, label="Train Loss")
    ax.plot(range(1, epochs + 1), val_losses, label="Val Loss")
    ax.set_xlabel("Época")
    ax.set_ylabel("CrossEntropy Loss")
    ax.set_title("MLP Standalone — Curva de Pérdida (30 épocas)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "mlp_loss_curve.png", dpi=150)
    plt.close(fig)

    # Save confusion matrix
    cm = confusion_matrix(y_te, y_pred)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(f"MLP Standalone — Matriz de Confusión Test (F1={test_f1:.4f})")
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_xticks(range(len(le.classes_)))
    ax.set_yticks(range(len(le.classes_)))
    ax.set_xticklabels(le.classes_, rotation=90, fontsize=7)
    ax.set_yticklabels(le.classes_, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "mlp_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # SHAP analysis on Test using DeepExplainer (background: 100 Train samples)
    bg_idx = np.random.choice(len(X_tr), size=100, replace=False)
    bg_tensor = torch.from_numpy(X_tr[bg_idx])
    explainer = shap.DeepExplainer(model, bg_tensor)
    shap_values = explainer.shap_values(X_te_t)

    # shap_values can be list of (N, F) or array (N, F, C) depending on shap version
    if isinstance(shap_values, list):
        mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
    else:
        arr = np.asarray(shap_values)
        if arr.ndim == 3:
            mean_abs_shap = np.abs(arr).mean(axis=(0, 2))
        else:
            mean_abs_shap = np.abs(arr).mean(axis=0)

    shap_df = pd.DataFrame(
        {"feature": FEATURE_COLS, "mean_abs_shap": mean_abs_shap}
    ).sort_values("mean_abs_shap", ascending=False)
    shap_df.to_csv(RESULTS_DIR / "mlp_shap_importance.csv", index=False)

    # SHAP bar summary plot
    fig, ax = plt.subplots(figsize=(7, 4))
    shap_df_sorted = shap_df.sort_values("mean_abs_shap", ascending=True)
    ax.barh(shap_df_sorted["feature"], shap_df_sorted["mean_abs_shap"], color="#2b6cb0")
    ax.set_xlabel("mean(|SHAP value|)")
    ax.set_title("MLP Standalone — Importancia Global SHAP (Test)")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "mlp_shap_summary.png", dpi=150)
    plt.close(fig)

    metrics = {
        "model": "MLP Standalone",
        "epochs": epochs,
        "trainable_params": n_params,
        "val_f1_final": float(val_f1s[-1]),
        "test_accuracy": test_acc,
        "test_macro_f1": test_f1,
        "train_time_s": round(train_time_s, 4),
        "inference_ms_per_sample": round(inf_time_ms, 6),
    }
    with open(RESULTS_DIR / "mlp_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    res = train_and_evaluate()
    print(json.dumps(res, indent=2))
