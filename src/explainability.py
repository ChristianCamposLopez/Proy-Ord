"""Explainability (XAI) utilities: convergence curves, MF comparison, rule extraction, and Pareto front."""

import argparse
import glob
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data_loader import FEATURE_COLS, PROJECT_ROOT, UNIVERSES
from src.fis_sugeno import SYSTEM_CONFIGS

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures" / "avance1"

FEATURE_ES = {
    "N": "N",
    "P": "P",
    "K": "K",
    "temperature": "Temperatura",
    "humidity": "Humedad",
    "ph": "pH",
    "rainfall": "Precipitación",
}


def plot_ga_convergence(
    best_histories: Sequence[Sequence[float]],
    mean_histories: Sequence[Sequence[float]],
    output_path: Path,
    title: str = "Convergencia PyGAD (Generación vs. Fitness)",
) -> None:
    """Plot best and mean fitness across generations (supports single or multi-seed)."""
    best_arr = np.asarray(best_histories, dtype=np.float64)
    mean_arr = np.asarray(mean_histories, dtype=np.float64)
    gens = np.arange(1, best_arr.shape[1] + 1)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    best_mu = best_arr.mean(axis=0)
    mean_mu = mean_arr.mean(axis=0)

    ax.plot(gens, best_mu, color="#1a365d", linewidth=2.2, label="Mejor Fitness (media)")
    ax.plot(gens, mean_mu, color="#3182ce", linewidth=1.6, linestyle="--", label="Fitness Medio Población")

    if best_arr.shape[0] > 1:
        best_sd = best_arr.std(axis=0)
        mean_sd = mean_arr.std(axis=0)
        ax.fill_between(gens, best_mu - best_sd, best_mu + best_sd, color="#1a365d", alpha=0.15)
        ax.fill_between(gens, mean_mu - mean_sd, mean_mu + mean_sd, color="#3182ce", alpha=0.12)

    ax.set_xlabel("Generación")
    ax.set_ylabel("Fitness Multiobjetivo (Validation)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_mfs_before_after(
    init_centers: np.ndarray,
    init_sigmas: np.ndarray,
    opt_centers: np.ndarray,
    opt_sigmas: np.ndarray,
    num_terms: int,
    output_path: Path,
    features: Tuple[str, ...] = ("N", "P", "humidity", "rainfall"),
    system_name: str = "B",
) -> None:
    """Plot initial uniform Gaussian MFs vs PyGAD-optimized MFs for key features."""
    term_labels = SYSTEM_CONFIGS[system_name]["labels"]
    cmap = plt.get_cmap("tab10")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    axes_flat = axes.ravel()

    for idx_ax, feat in enumerate(features):
        ax = axes_flat[idx_ax]
        f_idx = FEATURE_COLS.index(feat)
        u_min, u_max = UNIVERSES[feat]
        xs = np.linspace(u_min, u_max, 300)

        for t in range(num_terms):
            color = cmap(t % 10)
            mu_init = np.exp(-0.5 * ((xs - init_centers[f_idx, t]) / init_sigmas[f_idx, t]) ** 2)
            mu_opt = np.exp(-0.5 * ((xs - opt_centers[f_idx, t]) / opt_sigmas[f_idx, t]) ** 2)
            ax.plot(xs, mu_init, linestyle="--", linewidth=1.2, color=color, alpha=0.55)
            ax.plot(
                xs,
                mu_opt,
                linestyle="-",
                linewidth=2.0,
                color=color,
                label=f"{term_labels[t]} (c={opt_centers[f_idx, t]:.1f})",
            )

        ax.set_title(f"{FEATURE_ES.get(feat, feat)} [{u_min}, {u_max}]")
        ax.set_xlabel("Valor físico")
        ax.set_ylabel("Membresía $\\mu(x)$")
        ax.set_ylim(-0.05, 1.08)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7, loc="upper right", ncol=1)

    fig.suptitle(
        f"Funciones de Membresía Antes (---) vs. Después (—) de PyGAD — Sistema {system_name}",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def extract_readable_rules(
    model,
    X_ref: np.ndarray,
    le,
    system_name: str,
    output_path: Path,
    top_per_crop: int = 2,
) -> List[str]:
    """Extract human-readable active fuzzy rules ranked by mean firing strength."""
    term_labels = SYSTEM_CONFIGS[system_name]["labels"]
    model.eval()

    with torch.no_grad():
        x_t = torch.from_numpy(X_ref).float()
        centers = model.centers_phys
        sigmas = torch.clamp(model.sigmas_phys, min=model.sigma_min_ratio * model.widths.unsqueeze(-1))
        diff = x_t.unsqueeze(-1) - centers.unsqueeze(0)
        log_mu = -0.5 * (diff / sigmas.unsqueeze(0)) ** 2

        active_idx = torch.nonzero(model.rule_mask > 0.5, as_tuple=True)[0]
        ant_active = model.antecedent_terms[active_idx]
        gather_idx = ant_active.T.unsqueeze(0).expand(x_t.size(0), -1, -1)
        log_w = torch.gather(log_mu, dim=2, index=gather_idx).sum(dim=1)
        w_bar = torch.softmax(log_w, dim=1).mean(dim=0).numpy()  # (R_act,)

        centers_np = centers.numpy()
        ant_np = ant_active.numpy()
        active_orig_idx = active_idx.numpy()
        rule_classes_np = model.rule_classes[active_idx].numpy()

        # Also inspect dominant learned consequent class at mean normalized input
        conseq_active = model.consequent_weights[active_idx]  # (R_act, C, F+1)
        if model.order == 1:
            x_norm_mean = ((x_t - model.u_min) / model.widths).mean(dim=0)
            x_aug_mean = torch.cat([x_norm_mean, torch.ones(1)])
            rule_mean_logits = torch.einsum("f,rcf->rc", x_aug_mean, conseq_active).numpy()
        else:
            rule_mean_logits = conseq_active.squeeze(-1).numpy()

    lines: List[str] = [
        f"=== REGLAS DIFUSAS EXTRAÍDAS — ANFIS + PyGAD (Sistema {system_name}) ===",
        f"Reglas activas sobrevivientes: {len(active_orig_idx)} / {model.num_rules}",
        "",
    ]

    for cls_idx, crop_name in enumerate(le.classes_):
        # Prefer rules initialized for this crop OR whose learned consequent favors this crop
        candidates = []
        for local_i in range(len(active_orig_idx)):
            learned_cls = int(np.argmax(rule_mean_logits[local_i]))
            if rule_classes_np[local_i] == cls_idx or learned_cls == cls_idx:
                candidates.append((w_bar[local_i], local_i, learned_cls))

        candidates.sort(key=lambda item: item[0], reverse=True)
        lines.append(f"[{crop_name}] (reglas asociadas activas: {len(candidates)})")
        if not candidates:
            lines.append("  (Sin reglas activas directas; predicción por combinación lineal de reglas vecinas)")
            continue

        for mean_w, local_i, learned_cls in candidates[:top_per_crop]:
            clauses = []
            for f_i, feat in enumerate(FEATURE_COLS):
                t_i = int(ant_np[local_i, f_i])
                c_val = centers_np[f_i, t_i]
                clauses.append(f"{FEATURE_ES.get(feat, feat)} es {term_labels[t_i]} ({c_val:.1f})")
            rule_str = (
                f"  - Regla #{int(active_orig_idx[local_i]):03d} "
                f"(w_bar={mean_w:.4f}, clase_consecuente={le.classes_[learned_cls]}): "
                f"SI " + " Y ".join(clauses) + f" ENTONCES {crop_name}"
            )
            lines.append(rule_str)
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return lines


def plot_pareto_front(
    records: List[Dict],
    output_path: Path,
    dt_leaves: int = 34,
    dt_f1: float = 0.986,
) -> None:
    """Plot Active Rules vs Test Macro F1 with Pareto frontier and DT 34-leaf reference."""
    df = pd.DataFrame(records)
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    markers = {"FIS Puro": "s", "ANFIS sin GA": "^", "ANFIS + PyGAD": "o"}
    colors = {"FIS Puro": "#718096", "ANFIS sin GA": "#dd6b20", "ANFIS + PyGAD": "#2b6cb0"}

    for family in df["family"].unique():
        sub = df[df["family"] == family]
        ax.scatter(
            sub["active_rules"],
            sub["test_macro_f1"],
            marker=markers.get(family, "o"),
            color=colors.get(family, "#2b6cb0"),
            s=85,
            alpha=0.88,
            label=family,
            zorder=3,
        )
        for _, row in sub.iterrows():
            ax.annotate(
                row["label"],
                (row["active_rules"], row["test_macro_f1"]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7.5,
            )

    # Compute Pareto front (minimize active_rules, maximize test_macro_f1)
    sorted_df = df.sort_values(["active_rules", "test_macro_f1"], ascending=[True, False])
    pareto_pts = []
    best_f1 = -1.0
    for _, row in sorted_df.iterrows():
        if row["test_macro_f1"] > best_f1:
            pareto_pts.append((row["active_rules"], row["test_macro_f1"]))
            best_f1 = row["test_macro_f1"]

    if len(pareto_pts) >= 2:
        px, py = zip(*pareto_pts)
        ax.plot(px, py, color="#1a365d", linestyle="-", linewidth=1.8, label="Frente de Pareto", zorder=2)

    # Reference DT 34 leaves
    ax.axvline(dt_leaves, color="#e53e3e", linestyle="--", linewidth=1.5, label=f"Cota DT ({dt_leaves} hojas)")
    ax.scatter([dt_leaves], [dt_f1], marker="*", color="#e53e3e", s=180, zorder=4, label=f"DT Baseline (F1={dt_f1:.3f})")

    ax.set_xlabel("Reglas Activas / Hojas")
    ax.set_ylabel("Macro F1-Score (Test)")
    ax.set_title("Frente de Pareto: Precisión (Macro F1) vs. Complejidad (Reglas Activas)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def build_pareto_from_results(results_glob: str = "results/ga_results_*.json") -> None:
    """Aggregate baseline FIS, ANFIS no-GA, and GA JSON files into a Pareto front plot."""
    records: List[Dict] = []

    fis_path = RESULTS_DIR / "fis_metrics.json"
    if fis_path.exists():
        for r in json.loads(fis_path.read_text()):
            records.append(
                {
                    "family": "FIS Puro",
                    "label": f"FIS-{r['system']}",
                    "active_rules": r["active_rules"],
                    "test_macro_f1": r["test_macro_f1"],
                }
            )

    anfis_path = RESULTS_DIR / "anfis_no_ga_metrics.json"
    if anfis_path.exists():
        for r in json.loads(anfis_path.read_text()):
            records.append(
                {
                    "family": "ANFIS sin GA",
                    "label": f"ANFIS-{r['system']}",
                    "active_rules": r["active_rules"],
                    "test_macro_f1": r["test_macro_f1"],
                }
            )

    for p_str in sorted(glob.glob(str(PROJECT_ROOT / results_glob))):
        data = json.loads(Path(p_str).read_text())
        runs = data if isinstance(data, list) else data.get("runs", [data])
        for r in runs:
            w_tag = r.get("weights_tag", "")
            records.append(
                {
                    "family": "ANFIS + PyGAD",
                    "label": f"GA-{r['system']}(s{r['seed']}{',' + w_tag if w_tag else ''})",
                    "active_rules": r["active_rules"],
                    "test_macro_f1": r["test_macro_f1"],
                }
            )

    if records:
        out_path = FIGURES_DIR / "pareto_front.png"
        plot_pareto_front(records, out_path)
        print(f"Pareto front saved to {out_path} ({len(records)} points).")
    else:
        print("No result records found to plot Pareto front.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate XAI & Pareto front artifacts from saved results.")
    parser.add_argument(
        "--results-glob",
        type=str,
        default="results/ga_results_*.json",
        help="Glob pattern relative to project root for GA result JSON files.",
    )
    args = parser.parse_args()
    build_pareto_from_results(args.results_glob)


if __name__ == "__main__":
    main()
