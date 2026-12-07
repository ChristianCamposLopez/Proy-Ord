"""Figures for the final delivery (K-Fold, Pareto and coverage).

The figures keep the Gruvbox palette of the rest of the project but aim for a
plain-language reading: few labels, readable names in Spanish and a visual
metaphor that does not need a caption to be understood.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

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
    "empty": "#efe2c0",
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
SYSTEM_MARKERS = {"A": "o", "B": "s", "C": "^"}

# Short, presentation-friendly names for the 22 crops of the dataset.
CROP_ES = {
    "apple": "Manzana",
    "banana": "Plátano",
    "blackgram": "Black gram",
    "chickpea": "Garbanzo",
    "coconut": "Coco",
    "coffee": "Café",
    "cotton": "Algodón",
    "grapes": "Uva",
    "jute": "Yute",
    "kidneybeans": "Frijol",
    "lentil": "Lenteja",
    "maize": "Maíz",
    "mango": "Mango",
    "mothbeans": "Moth bean",
    "mungbean": "Mungo",
    "muskmelon": "Melón",
    "orange": "Naranja",
    "papaya": "Papaya",
    "pigeonpeas": "Guandú",
    "pomegranate": "Granada",
    "rice": "Arroz",
    "watermelon": "Sandía",
}

SHORT_LABELS = {
    "Decision Tree": "Árbol de decisión",
    "MLP Base": "MLP",
    "GA+ANN": "GA + ANN",
    "FIS Puro": "FIS",
    "GA+FIS": "GA + FIS",
    "ANFIS sin GA": "ANFIS",
    "GA+ANFIS": "GA + ANFIS",
}


def _clean_axes(ax: plt.Axes, axis: str = "x") -> None:
    ax.set_facecolor("white")
    ax.grid(True, axis=axis, alpha=0.20, color=GRUVBOX["gray"])
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _display_name(family: str, system: object) -> str:
    base = SHORT_LABELS.get(family, family)
    if pd.isna(system):
        return base
    return f"{base} · {system}"


def plot_kfold_boxplot(runs_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Mean Test Macro F1 per family with a std bar, sorted for quick reading."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = runs_df.copy()
    df["test_macro_f1"] = pd.to_numeric(df["test_macro_f1"], errors="coerce")
    df = df.dropna(subset=["test_macro_f1"])
    if df.empty:
        raise ValueError("No runs available for the K-Fold figure")

    df["label"] = df.apply(
        lambda row: _display_name(row["family"], row.get("system")), axis=1
    )
    stats = (
        df.groupby("label")["test_macro_f1"]
        .agg(["mean", "std", "count"])
        .sort_values("mean")
    )

    fig, ax = plt.subplots(figsize=(9.4, 6.0))
    _clean_axes(ax, axis="x")

    positions = np.arange(len(stats))
    colors = [
        FAMILY_COLORS.get(df.loc[df["label"] == label, "family"].iloc[0], GRUVBOX["blue"])
        for label in stats.index
    ]

    ax.hlines(
        positions,
        0.0,
        stats["mean"],
        colors=colors,
        linewidth=1.2,
        alpha=0.45,
        zorder=2,
    )
    for y, (mean, std, color) in enumerate(
        zip(stats["mean"], stats["std"].fillna(0.0), colors)
    ):
        ax.errorbar(
            [mean],
            [y],
            xerr=[std],
            fmt="none",
            ecolor=color,
            elinewidth=1.4,
            capsize=4,
            zorder=3,
        )
    ax.scatter(
        stats["mean"],
        positions,
        s=70,
        color=colors,
        edgecolor="white",
        linewidth=0.9,
        zorder=4,
    )
    for y, (mean, std, value) in enumerate(
        zip(stats["mean"], stats["std"].fillna(0.0), stats["count"])
    ):
        ax.text(
            mean + std + 0.012,
            y,
            f"{mean:.3f}",
            va="center",
            fontsize=8.5,
            color=GRUVBOX["fg"],
        )

    # Reference: the 34-leaf decision tree, the simplest strong baseline.
    tree = stats[stats.index == "Árbol de decisión"]
    if not tree.empty:
        reference = float(tree["mean"].iloc[0])
        ax.axvline(
            reference,
            color=GRUVBOX["gray"],
            linestyle="--",
            linewidth=1.1,
            label="Árbol de 34 hojas",
        )

    ax.set_yticks(positions)
    ax.set_yticklabels(stats.index, fontsize=9.5)
    ax.set_xlim(0.50, 1.03)
    ax.set_xlabel("Macro F1 en Test (1.0 = perfecto)")
    ax.legend(fontsize=8.5, loc="lower right", framealpha=0.95)
    ax.set_title(
        "Precisión de cada modelo",
        fontsize=13,
        fontweight="bold",
        loc="left",
        pad=24,
    )
    ax.text(
        0.0,
        1.018,
        "Media de los 5 folds; la barra muestra la variación entre folds.",
        transform=ax.transAxes,
        fontsize=9,
        color=GRUVBOX["gray"],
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

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    _clean_axes(ax, axis="both")

    if pareto_df.empty:
        ax.text(
            0.5, 0.5, "Sin datos del barrido Pareto",
            ha="center", va="center", transform=ax.transAxes,
        )
    else:
        for system, group in pareto_df.groupby("system"):
            system = str(system)
            color = SYSTEM_COLORS.get(system, GRUVBOX["blue"])
            ordered = group.sort_values("active_rules")
            ax.plot(
                ordered["active_rules"],
                ordered["val_macro_f1"],
                color=color,
                linewidth=1.5,
                alpha=0.55,
                zorder=2,
            )
            ax.scatter(
                ordered["active_rules"],
                ordered["val_macro_f1"],
                s=85,
                marker=SYSTEM_MARKERS.get(system, "o"),
                color=color,
                edgecolor="white",
                linewidth=0.9,
                label=f"Sistema {system}",
                zorder=3,
            )

        default = pareto_df[pareto_df["weights"] == "0.75/0.15/0.10"]
        if not default.empty:
            ax.scatter(
                default["active_rules"],
                default["val_macro_f1"],
                marker="*",
                s=230,
                color=GRUVBOX["purple"],
                edgecolor="white",
                linewidth=0.7,
                zorder=4,
                label="Pesos por defecto",
            )

    if np.isfinite(dt_f1):
        ax.scatter(
            [dt_leaves],
            [dt_f1],
            marker="D",
            s=80,
            color=GRUVBOX["gray"],
            zorder=4,
            label="Árbol de decisión",
        )

    ax.set_xlabel("Número de reglas activas (menos = más simple)")
    ax.set_ylabel("Macro F1 en Validation (más alto = mejor)")
    ax.set_title(
        "¿Cuánta precisión cuesta simplificar?",
        fontsize=13,
        fontweight="bold",
        loc="left",
        pad=24,
    )
    ax.text(
        0.0,
        1.018,
        "Cada color es un sistema difuso; sus 4 puntos son los 4 juegos de pesos.",
        transform=ax.transAxes,
        fontsize=9,
        color=GRUVBOX["gray"],
    )
    ax.legend(fontsize=8.5, loc="lower right", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, facecolor="white")
    plt.close(fig)
    return output_path


def _draw_rule_grid(
    ax: plt.Axes,
    counts: np.ndarray,
    n_cols: int,
    color: str,
    title: str,
) -> None:
    """One row per crop, one square per rule (filled = active)."""
    n_rows = len(counts)
    ax.set_xlim(-0.6, n_cols - 0.4)
    ax.set_ylim(n_rows - 0.4, -0.6)
    ax.set_xticks([])
    for row in range(n_rows):
        for col in range(n_cols):
            active = col < counts[row]
            ax.add_patch(
                Rectangle(
                    (col - 0.36, row - 0.36),
                    0.72,
                    0.72,
                    facecolor=color if active else GRUVBOX["empty"],
                    edgecolor="white",
                    linewidth=0.8,
                )
            )
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)


def _format_delta(before: float, after: float) -> str:
    delta = after - before
    if abs(delta) < 1e-3:
        return "sin cambio"
    return f"+{delta:.2f}"


def plot_class_coverage(
    ablation: Dict[str, object],
    class_names: Sequence[str],
    output_path: str | Path,
) -> Path:
    """Coverage map: one row per crop and one square per rule, before and after."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    before = np.asarray(ablation["active_before"], dtype=int)
    after = np.asarray(ablation["active_after"], dtype=int)
    f1_before = np.asarray(ablation["f1_before"], dtype=float)
    f1_after = np.asarray(ablation["f1_after"], dtype=float)
    names_all = [str(name) for name in class_names]

    # Grid order: crops with fewer rules at the bottom (empty rows stand together).
    order = np.lexsort((np.asarray(names_all), -before))
    before_sorted = before[order]
    after_sorted = after[order]
    names_sorted = [names_all[i] for i in order]
    n_cols = int(max(before.max(initial=0), after.max(initial=0), 1))

    fig = plt.figure(figsize=(13.6, 7.0))
    grid = fig.add_gridspec(
        1, 3, width_ratios=[1.0, 1.0, 1.05],
        wspace=0.10, top=0.80, bottom=0.06, left=0.11, right=0.98,
    )
    ax_before = fig.add_subplot(grid[0, 0])
    ax_after = fig.add_subplot(grid[0, 1], sharey=ax_before)
    ax_f1 = fig.add_subplot(grid[0, 2])

    _draw_rule_grid(
        ax_before,
        before_sorted,
        n_cols,
        GRUVBOX["orange"],
        f"Antes: {int(np.count_nonzero(before == 0))} de 22 cultivos sin reglas",
    )
    _draw_rule_grid(
        ax_after,
        after_sorted,
        n_cols,
        GRUVBOX["blue"],
        f"Después: {int(np.count_nonzero(after == 0))} de 22 cultivos sin reglas",
    )

    ax_before.set_yticks(range(len(names_sorted)))
    ax_before.set_yticklabels(
        [CROP_ES.get(name, name) for name in names_sorted], fontsize=9
    )
    for tick, count in zip(ax_before.get_yticklabels(), before_sorted):
        if count == 0:
            tick.set_color(GRUVBOX["red"])
            tick.set_fontweight("bold")
    plt.setp(ax_after.get_yticklabels(), visible=False)
    ax_after.tick_params(length=0)

    # F1 payoff for the crops that had no rule before the repair.  This panel
    # uses the original (unsorted) arrays, so the values match the crop names.
    focus = [index for index in range(len(before)) if before[index] == 0]
    if not focus:
        focus = [int(np.argmin(before))]
    focus.sort(key=lambda index: f1_before[index])

    ax_f1.scatter([], [], s=70, color=GRUVBOX["orange"], label="Antes")
    ax_f1.scatter([], [], s=70, color=GRUVBOX["blue"], label="Después")

    for row, index in enumerate(focus):
        low, high = float(f1_before[index]), float(f1_after[index])
        if abs(high - low) < 1e-6:
            ax_f1.scatter([high], [row], s=70, color=GRUVBOX["blue"], zorder=4)
            ax_f1.text(
                high + 0.02, row, f"{high:.2f}",
                ha="left", va="center", fontsize=9, fontweight="bold",
            )
        else:
            ax_f1.plot(
                [low, high], [row, row],
                color=GRUVBOX["gray"], linewidth=1.4, alpha=0.55, zorder=2,
            )
            ax_f1.scatter([low], [row], s=70, color=GRUVBOX["orange"], zorder=3)
            ax_f1.scatter([high], [row], s=70, color=GRUVBOX["blue"], zorder=4)
            ax_f1.text(
                low - 0.015, row, f"{low:.2f}",
                ha="right", va="center", fontsize=9,
            )
            ax_f1.text(
                high + 0.015, row, f"{high:.2f}",
                ha="left", va="center", fontsize=9, fontweight="bold",
            )
        crop = names_all[index]
        ax_f1.text(
            0.56,
            row - 0.34,
            f"{CROP_ES.get(crop, crop)} ({crop}) · "
            f"{_format_delta(low, high)}",
            fontsize=8.5,
            color=GRUVBOX["gray"],
        )

    ax_f1.set_ylim(len(focus) - 0.4, -0.7)
    ax_f1.set_xlim(0.55, 1.08)
    ax_f1.set_yticks([])
    ax_f1.set_xlabel("F1 en Test")
    ax_f1.set_title("Efecto en los cultivos afectados", fontsize=10.5, fontweight="bold", pad=8)
    ax_f1.legend(fontsize=8.5, loc="lower left", framealpha=0.95)
    _clean_axes(ax_f1, axis="x")

    fig.suptitle(
        "Cobertura por cultivo: cada fila es un cultivo y cada cuadrado una regla",
        fontsize=13.5,
        fontweight="bold",
        x=0.06,
        ha="left",
    )
    fig.text(
        0.06,
        0.925,
        "Si una fila queda vacía, el modelo no tiene ninguna regla propia para ese "
        "cultivo. Sistema B: 5 reglas por cultivo.",
        fontsize=9.5,
        color=GRUVBOX["gray"],
    )
    fig.savefig(output_path, dpi=170, facecolor="white", bbox_inches="tight")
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

    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    _clean_axes(ax, axis="both")
    ax.plot(
        generations,
        mean,
        color=GRUVBOX["blue"],
        linewidth=2.2,
        label="Mejor fitness (media)",
    )
    if matrix.shape[0] > 1:
        ax.fill_between(
            generations,
            mean - std,
            mean + std,
            color=GRUVBOX["blue"],
            alpha=0.18,
            label="Variación entre semillas",
        )
        for row in matrix:
            ax.plot(generations, row, color=GRUVBOX["gray"], linewidth=0.7, alpha=0.3)
    ax.annotate(
        f"{mean[-1]:.3f}",
        (generations[-1], mean[-1]),
        xytext=(-8, 8),
        textcoords="offset points",
        ha="right",
        fontsize=9,
        color=GRUVBOX["fg"],
    )
    ax.set_xlabel("Generación")
    ax.set_ylabel("Calidad del mejor individuo")
    ax.set_title(
        "El GA mejora y se estabiliza",
        fontsize=13,
        fontweight="bold",
        loc="left",
        pad=24,
    )
    ax.text(
        0.0,
        1.018,
        "GA + ANFIS · Sistema B; una línea por semilla.",
        transform=ax.transAxes,
        fontsize=9,
        color=GRUVBOX["gray"],
    )
    ax.legend(fontsize=8.5, loc="lower right", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, facecolor="white")
    plt.close(fig)
    return output_path
