"""Pure Takagi-Sugeno-Kang Fuzzy Inference System (FIS) without neural training.

Implements Systems A (3 terms, 66 rules), B (5 terms, 110 rules), and C (7 terms, 154 rules)
using per-class clustering on Train in original physical units within fixed universes U.
"""

import json
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.data_loader import FEATURE_COLS, PROJECT_ROOT, SEED, UNIVERSES, load_data

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures" / "avance1"

SYSTEM_CONFIGS: Dict[str, Dict] = {
    "A": {"num_terms": 3, "labels": ["Bajo", "Medio", "Alto"]},
    "B": {"num_terms": 5, "labels": ["Muy Bajo", "Bajo", "Medio", "Alto", "Muy Alto"]},
    "C": {"num_terms": 7, "labels": ["NVB", "NB", "NM", "ZE", "PM", "PB", "PVB"]},
}


def get_universe_bounds() -> Tuple[np.ndarray, np.ndarray]:
    """Return u_min and u_max arrays of shape (7,) in FEATURE_COLS order."""
    u_min = np.array([UNIVERSES[col][0] for col in FEATURE_COLS], dtype=np.float32)
    u_max = np.array([UNIVERSES[col][1] for col in FEATURE_COLS], dtype=np.float32)
    return u_min, u_max


def build_uniform_mfs(num_terms: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build uniformly spaced Gaussian MF centers and widths over U.

    sigmas are initialized proportional to universe width: (U_max - U_min) / (2 * K).
    """
    u_min, u_max = get_universe_bounds()
    widths = u_max - u_min
    centers = np.zeros((len(FEATURE_COLS), num_terms), dtype=np.float32)
    sigmas = np.zeros((len(FEATURE_COLS), num_terms), dtype=np.float32)

    for i in range(len(FEATURE_COLS)):
        centers[i] = np.linspace(u_min[i], u_max[i], num_terms, dtype=np.float32)
        sigmas[i] = np.full(num_terms, widths[i] / (2.0 * num_terms), dtype=np.float32)

    return centers, sigmas


def fit_crop_kmeans(
    X_crop: np.ndarray,
    num_terms: int,
    seed: int,
) -> Tuple[KMeans, np.ndarray]:
    """Fit K-Means on one crop in the normalized universe.

    Returns the fitted model and the normalized matrix so callers can recover
    cluster assignments and draw the K-Means scatter without refitting.
    """
    u_min, u_max = get_universe_bounds()
    widths = u_max - u_min
    X_norm = (X_crop - u_min) / widths
    km = KMeans(n_clusters=num_terms, n_init=10, random_state=seed).fit(X_norm)
    return km, X_norm


def cluster_crop_centroids(
    X_crop: np.ndarray,
    num_terms: int,
    seed: int,
) -> np.ndarray:
    """Run K-Means on one crop and return its centroids in physical units.

    Distances are computed in the normalized universe [0, 1] so all 7 features
    contribute equally; the prototypes are mapped back to physical units. This
    is the single entry point for the rule generation; the explanatory figures
    call ``fit_crop_kmeans`` when they also need the cluster assignments.
    """
    km, _ = fit_crop_kmeans(X_crop, num_terms, seed)
    u_min, u_max = get_universe_bounds()
    return u_min + km.cluster_centers_.astype(np.float32) * (u_max - u_min)


def generate_rules_with_weights(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_terms: int,
    centers: np.ndarray,
    num_classes: int = 22,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate K * num_classes rules plus each prototype's cluster size.

    Clustering distances are normalized by universe width [U_min, U_max] so all
    7 physical features contribute equally, then prototypes are mapped back to
    physical units and matched to the nearest linguistic MF per variable.

    Returns:
        ``antecedent_terms`` (R, 7), ``rule_classes`` (R,) and
        ``rule_weights`` (R,), where the weight is the number of parcels that
        fell in the prototype's cluster.  The weight is used by the coverage
        repair to reactivate the most representative rule of an uncovered crop.
    """
    u_min, u_max = get_universe_bounds()
    widths = u_max - u_min

    antecedent_terms: List[np.ndarray] = []
    rule_classes: List[int] = []
    rule_weights: List[int] = []

    for cls in range(num_classes):
        km, _ = fit_crop_kmeans(X_train[y_train == cls], num_terms, seed + cls)
        centroids_phys = u_min + km.cluster_centers_.astype(np.float32) * widths
        cluster_sizes = np.bincount(km.labels_, minlength=num_terms)

        for proto, size in zip(centroids_phys, cluster_sizes):
            # Closest MF center per variable in original physical units
            terms_idx = np.argmin(np.abs(centers - proto[:, None]), axis=1)
            antecedent_terms.append(terms_idx.astype(np.int64))
            rule_classes.append(cls)
            rule_weights.append(int(size))

    return (
        np.vstack(antecedent_terms),
        np.array(rule_classes, dtype=np.int64),
        np.array(rule_weights, dtype=np.int64),
    )


def generate_rules_by_clustering(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_terms: int,
    centers: np.ndarray,
    num_classes: int = 22,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate K * num_classes rules by per-class K-Means clustering on Train.

    Thin wrapper around :func:`generate_rules_with_weights` for callers that do
    not need the prototype weights.
    """
    antecedent_terms, rule_classes, _ = generate_rules_with_weights(
        X_train,
        y_train,
        num_terms=num_terms,
        centers=centers,
        num_classes=num_classes,
        seed=seed,
    )
    return antecedent_terms, rule_classes


class PureSugenoFIS:
    """Zero-order Takagi-Sugeno FIS using log-space firing strengths (no backprop)."""

    def __init__(
        self,
        num_terms: int,
        centers: np.ndarray,
        sigmas: np.ndarray,
        antecedent_terms: np.ndarray,
        rule_classes: np.ndarray,
        num_classes: int = 22,
    ) -> None:
        self.num_terms = num_terms
        self.centers = centers
        self.sigmas = sigmas
        self.antecedent_terms = antecedent_terms  # (R, 7)
        self.rule_classes = rule_classes          # (R,)
        self.num_classes = num_classes
        self.num_rules = len(rule_classes)

        # Consequent matrix (R, C): one-hot class assignment
        self.consequents = np.zeros((self.num_rules, num_classes), dtype=np.float32)
        self.consequents[np.arange(self.num_rules), rule_classes] = 1.0

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        """Compute normalized class scores in log-firing space to avoid underflow."""
        # X: (B, 7) -> diff: (B, 7, K)
        diff = X[:, :, None] - self.centers[None, :, :]
        log_mu = -0.5 * (diff / self.sigmas[None, :, :]) ** 2  # (B, 7, K)

        # Gather log membership values for each rule's 7 antecedent terms: (B, 7, R)
        feat_idx = np.arange(X.shape[1])[None, :, None]
        term_idx = self.antecedent_terms.T[None, :, :]  # (1, 7, R)
        rule_log_mu = log_mu[np.arange(X.shape[0])[:, None, None], feat_idx, term_idx]

        log_w = rule_log_mu.sum(axis=1)  # (B, R)
        w_bar = softmax(log_w, axis=1)   # (B, R), numerically stable normalization
        return w_bar @ self.consequents  # (B, C)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_scores(X), axis=1)


def evaluate_pure_fis() -> List[dict]:
    """Build and evaluate Pure FIS Systems A (66), B (110), and C (154)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_tr, y_tr, X_va, y_va, X_te, y_te, le, _ = load_data(scale=False)
    num_classes = len(le.classes_)

    all_metrics: List[dict] = []

    for sys_name, cfg in SYSTEM_CONFIGS.items():
        k_terms = cfg["num_terms"]
        centers, sigmas = build_uniform_mfs(k_terms)
        ant_terms, rule_cls = generate_rules_by_clustering(
            X_tr, y_tr, num_terms=k_terms, centers=centers, num_classes=num_classes
        )

        fis = PureSugenoFIS(
            num_terms=k_terms,
            centers=centers,
            sigmas=sigmas,
            antecedent_terms=ant_terms,
            rule_classes=rule_cls,
            num_classes=num_classes,
        )

        va_pred = fis.predict(X_va)
        val_acc = float(accuracy_score(y_va, va_pred))
        val_f1 = float(f1_score(y_va, va_pred, average="macro"))

        t0 = time.perf_counter()
        te_pred = fis.predict(X_te)
        inf_ms = ((time.perf_counter() - t0) * 1000.0) / len(X_te)

        test_acc = float(accuracy_score(y_te, te_pred))
        test_f1 = float(f1_score(y_te, te_pred, average="macro"))

        # Save confusion matrix
        cm = confusion_matrix(y_te, te_pred)
        fig, ax = plt.subplots(figsize=(9, 8))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(
            f"FIS Puro Sistema {sys_name} ({k_terms} términos, {fis.num_rules} reglas) — Test F1={test_f1:.4f}"
        )
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")
        ax.set_xticks(range(num_classes))
        ax.set_yticks(range(num_classes))
        ax.set_xticklabels(le.classes_, rotation=90, fontsize=7)
        ax.set_yticklabels(le.classes_, fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"fis_cm_sys_{sys_name}.png", dpi=150)
        plt.close(fig)

        # Zero trainable parameters (rule-based non-learned FIS)
        all_metrics.append(
            {
                "model": f"FIS Puro ({sys_name})",
                "system": sys_name,
                "num_terms": k_terms,
                "active_rules": fis.num_rules,
                "trainable_params": 0,
                "val_accuracy": round(val_acc, 4),
                "val_macro_f1": round(val_f1, 4),
                "test_accuracy": round(test_acc, 4),
                "test_macro_f1": round(test_f1, 4),
                "inference_ms_per_sample": round(inf_ms, 6),
            }
        )

    pd.DataFrame(all_metrics).to_csv(RESULTS_DIR / "fis_metrics.csv", index=False)
    with open(RESULTS_DIR / "fis_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    return all_metrics


if __name__ == "__main__":
    results = evaluate_pure_fis()
    print(json.dumps(results, indent=2))
