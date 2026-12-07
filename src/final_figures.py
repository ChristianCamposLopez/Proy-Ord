"""Figures for the final delivery (K-Fold, Pareto and coverage).

All figures use a clean white background and the Gruvbox palette already used
in the rest of the project, so they can be dropped into the presentation
without restyling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GRUVBOX = {
    "bg": "#fbf1c7",
    "fg": "#3c3836",
    "blue": "#458588",
    "green": "#79740e",
    "red": "#9d0006",
    "orange": "#d65d0e",
    "purple": "#8f3f71",
    "yellow": "#b57614",
    "aqua": "#689d6a",
    "gray": "#7c6f64",
}

FAMILY_COLORS: Dict[str, str] = {
    "MLP Base": GRUVBOX["blue"],
    "Decision Tree": GRUVBOX["gray"],
    "GA+ANN": GRUVBOX["aqua"],
    "FIS Puro": GRUVBOX["orange"],
    "GA+FIS": GRUVBOX["yellow"],
    "ANFIS sin GA": GRUVBOX["purple"],
    "GA+ANFIS": GRUVBOX["red"],
}

SYSTEM_COLORS = {"A": GRUVBOX["blue"], "B": GRUVBOX["green"], "C": GRUVBOX["orange"]}


def _clean_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(True, axis="y", alpha=0.22, color=GRUVBOX["gray"])
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def plot_kfold_boxplot(runs_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Distribution of Test Macro F1 across folds and seeds per family."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = runs_df.copy()
    df["test_macro_f1"] = pd.to_numeric(df["test_macro_f1"], errors="coerce")
    df = df.dropna(subset=["test_macro_f1"])
    if df.empty:
        raise ValueError("No runs available for the K-Fold boxplot")

    df["label"] = df.apply(
        lambda row: row["family"]
        if pd.isna(row.get("system"))
        else f"{row['family']} ({row['system']})",
        axis=1,
    )
    order = (
        df.groupby("label")["test_macro_f1"].median().sort_values(ascending=False).index.tolist()
    )

    fig, ax = plt.subplots(figsize=(max(9.0, 0.72 * len(order)), 4.9))
    _clean_axes(ax)

    for position, label in enumerate(order, start=1):
        values = df.loc[df["label"] == label, "test_macro_f1"].to_numpy()
        family = label.split(" (")[0]
        color = FAMILY_COLORS.get(family, GRUVBOX["blue"])
        box = ax.boxplot(
            [values],
            positions=[position],
            widths=0.55,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": GRUVBOX["fg"], "linewidth": 1.4},
            whiskerprops={"color": color, "linewidth": 1.1},
            capprops={"color": color, "linewidth": 1.1},
        )
        for patch in box["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
            patch.set_edgecolor(color)
        jitter = np.linspace(-0.14, 0.14, max(1, len(values)))
        ax.scatter(
            np.full(len(values), position) + jitter,
            values,
            s=18,
            color=color,
            alpha=0.9,
            zorder=3,
        )

    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Macro F1-Score (Test)")
    ax.set_title(
        "Distribución de Macro F1 (K-Fold estratificado)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, facecolor="white")
    plt.close(fig)
    return output_path


def plot_pareto_abc(
    pareto_df: pd.DataFrame,
    dt_leaves: int,
    dt_f1: float,
    output_path: str | Path,
) -> Path:
    """Active rules vs Validation Macro F1 for Systems A, B and C."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    _clean_axes(ax)

    if pareto_df.empty:
        ax.text(
            0.5, 0.5, "Sin datos del barrido Pareto",
            ha="center", va="center", transform=ax.transAxes,
        )
    else:
        for system, group in pareto_df.groupby("system"):
            color = SYSTEM_COLORS.get(str(system), GRUVBOX["blue"])
            ax.scatter(
                group["active_rules"],
                group["val_macro_f1"],
                s=70,
                color=color,
                edgecolor="white",
                linewidth=0.8,
                label=f"Sistema {system}",
                zorder=3,
            )
            for _, row in group.iterrows():
                ax.annotate(
                    str(row.get("weights", "")),
                    (row["active_rules"], row["val_macro_f1"]),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=6.5,
                    color=GRUVBOX["fg"],
                )
            # Non-dominated front per system.
            ordered = group.sort_values(["active_rules", "val_macro_f1"], ascending=[True, False])
            frontier = []
            best = -np.inf
            for _, row in ordered.iterrows():
                if float(row["val_macro_f1"]) > best:
                    frontier.append((float(row["active_rules"]), float(row["val_macro_f1"])))
                    best = float(row["val_macro_f1"])
            if len(frontier) >= 2:
                px, py = zip(*frontier)
                ax.plot(px, py, color=color, linewidth=1.4, alpha=0.7)

        default = pareto_df[pareto_df["weights"] == "0.75/0.15/0.10"]
        if not default.empty:
            ax.scatter(
                default["active_rules"],
                default["val_macro_f1"],
                marker="*",
                s=210,
                color=GRUVBOX["green"],
                edgecolor="white",
                linewidth=0.6,
                zorder=5,
                label="Pesos por defecto (0.75/0.15/0.10)",
            )

    if np.isfinite(dt_f1):
        ax.axvline(
            dt_leaves,
            color=GRUVBOX["gray"],
            linestyle="--",
            linewidth=1.2,
            label=f"Cota de interpretabilidad ({dt_leaves} hojas)",
        )
        ax.scatter(
            [dt_leaves],
            [dt_f1],
            marker="D",
            s=90,
            color=GRUVBOX["gray"],
            zorder=4,
            label=f"Árbol de decisión (F1={dt_f1:.3f})",
        )

    ax.set_xlabel("Reglas activas (complejidad)")
    ax.set_ylabel("Macro F1-Score (Validation)")
    ax.set_title(
        "Frente de Pareto: interpretabilidad vs precisión (Sistemas A, B y C)",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(fontsize=8, loc="lower right", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, facecolor="white")
    plt.close(fig)
    return output_path


def plot_class_coverage(
    ablation: Dict[str, object],
    class_names: Sequence[str],
    output_path: str | Path,
) -> Path:
    """Before/after repair: active rules per crop and F1 for rice and jute."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    before = np.asarray(ablation["active_before"], dtype=int)
    after = np.asarray(ablation["active_after"], dtype=int)
    f1_before = np.asarray(ablation["f1_before"], dtype=float)
    f1_after = np.asarray(ablation["f1_after"], dtype=float)
    indices = np.arange(len(class_names))

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [2.1, 1.0]}
    )
    _clean_axes(ax_left)
    _clean_axes(ax_right)

    width = 0.40
    ax_left.bar(
        indices - width / 2, before, width, color=GRUVBOX["orange"], alpha=0.85,
        label="Sin reparación de cobertura",
    )
    ax_left.bar(
        indices + width / 2, after, width, color=GRUVBOX["blue"], alpha=0.9,
        label="Con reparación de cobertura",
    )
    for name in ("rice", "jute"):
        if name in class_names:
            idx = list(class_names).index(name)
            ax_left.axvspan(idx - 0.5, idx + 0.5, color=GRUVBOX["red"], alpha=0.08)
    ax_left.set_xticks(indices)
    ax_left.set_xticklabels(class_names, rotation=55, ha="right", fontsize=7.5)
    ax_left.set_ylabel("Reglas activas")
    ax_left.set_title(
        "Reglas activas por cultivo antes y después de la reparación",
        fontsize=11,
        fontweight="bold",
    )
    ax_left.legend(fontsize=8, loc="upper right")

    focus = [name for name in ("rice", "jute") if name in class_names]
    if focus:
        focus_idx = [list(class_names).index(name) for name in focus]
        positions = np.arange(len(focus))
        ax_right.bar(
            positions - width / 2, f1_before[focus_idx], width,
            color=GRUVBOX["orange"], alpha=0.85, label="Sin reparación",
        )
        ax_right.bar(
            positions + width / 2, f1_after[focus_idx], width,
            color=GRUVBOX["blue"], alpha=0.9, label="Con reparación",
        )
        ax_right.set_xticks(positions)
        ax_right.set_xticklabels([name.upper() for name in focus], fontsize=10)
        ax_right.set_ylim(0.0, 1.05)
        ax_right.set_ylabel("F1 por clase (Test)")
        ax_right.set_title("Cultivos críticos", fontsize=11, fontweight="bold")
        ax_right.legend(fontsize=8, loc="lower right")
        for position, name in zip(positions, focus):
            ax_right.text(
                position,
                max(f1_before[list(class_names).index(name)], f1_after[list(class_names).index(name)]) + 0.04,
                f"{name}",
                ha="center",
                fontsize=8.5,
                color=GRUVBOX["fg"],
            )

    fig.suptitle(
        f"Cobertura por cultivo (Sistema {ablation.get('system', 'B')}, "
        f"semilla {ablation.get('seed')}, fold {ablation.get('fold')}): "
        f"sin cobertura {ablation.get('uncovered_before')} → {ablation.get('uncovered_after')}",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=170, facecolor="white")
    plt.close(fig)
    return output_path


def plot_convergence_multiseed(
    histories: Sequence[Sequence[float]],
    output_path: str | Path,
) -> Path:
    """Mean best fitness across seeds with a ±1 std band."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    arrays = [np.asarray(h, dtype=float) for h in histories if len(h) > 0]
    if not arrays:
        raise ValueError("No convergence histories to plot")
    length = min(len(a) for a in arrays)
    matrix = np.vstack([a[:length] for a in arrays])
    generations = np.arange(1, length + 1)
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    _clean_axes(ax)
    ax.plot(generations, mean, color=GRUVBOX["blue"], linewidth=2.2, label="Mejor fitness (media de corridas)")
    if matrix.shape[0] > 1:
        ax.fill_between(
            generations, mean - std, mean + std, color=GRUVBOX["blue"], alpha=0.18,
            label="Banda ±1 desviación estándar",
        )
        for row in matrix:
            ax.plot(generations, row, color=GRUVBOX["gray"], linewidth=0.7, alpha=0.3)
    ax.set_xlabel("Generación")
    ax.set_ylabel("Fitness (Validation)")
    ax.set_title(
        "Convergencia de GA + ANFIS (Sistema B)",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, facecolor="white")
    plt.close(fig)
    return output_path
