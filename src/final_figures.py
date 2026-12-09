"""Figures for the final delivery (K-Fold, Pareto and coverage).

The figures keep the Gruvbox palette of the rest of the project but aim for a
plain-language reading: few labels, readable names in Spanish and a visual
metaphor that does not need a caption to be understood.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple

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


def plot_f1_vs_params_log(summary_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Macro F1 en Test vs. Parámetros Entrenables en escala log10."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = summary_df.copy()
    df = df.dropna(subset=["trainable_params_mean", "test_macro_f1_mean"])
    df = df[df["trainable_params_mean"] > 0]

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    _clean_axes(ax, axis="both")

    for fam, grp in df.groupby("family"):
        color = FAMILY_COLORS.get(str(fam), GRUVBOX["blue"])
        ax.scatter(
            grp["trainable_params_mean"],
            grp["test_macro_f1_mean"],
            s=95,
            color=color,
            edgecolor="white",
            linewidth=1.0,
            label=SHORT_LABELS.get(str(fam), str(fam)),
            zorder=3,
        )
        for _, r in grp.iterrows():
            sys_lbl = str(r["system"])
            lbl = _display_name(str(r["family"]), None if sys_lbl == "-" else sys_lbl)
            offset_y = 4
            if r["family"] == "GA+ANFIS" and sys_lbl == "B":
                offset_y = -11
            elif r["family"] == "ANFIS sin GA" and sys_lbl == "B":
                offset_y = -11
            elif r["family"] == "FIS Puro" and sys_lbl == "C":
                offset_y = -10
            ax.annotate(
                lbl,
                (float(r["trainable_params_mean"]), float(r["test_macro_f1_mean"])),
                xytext=(6, offset_y),
                textcoords="offset points",
                fontsize=8,
                color=GRUVBOX["fg"],
            )

    # Pareto frontier (minimize params, maximize F1)
    ordered = df.sort_values(["trainable_params_mean", "test_macro_f1_mean"], ascending=[True, False])
    pareto_pts = []
    best_f1 = -1.0
    for _, r in ordered.iterrows():
        f1_val = float(r["test_macro_f1_mean"])
        if f1_val > best_f1:
            pareto_pts.append((float(r["trainable_params_mean"]), f1_val))
            best_f1 = f1_val
    if len(pareto_pts) >= 2:
        px, py = zip(*pareto_pts)
        ax.plot(px, py, linestyle="--", linewidth=1.6, color=GRUVBOX["fg"], alpha=0.65, label="Frente eficiente", zorder=2)

    ax.set_xscale("log")
    ax.set_xlabel("Parámetros entrenables (escala log10, menos = más compacto)")
    ax.set_ylabel("Macro F1 en Test (más alto = mejor)")
    ax.set_title(
        "Eficiencia paramétrica: Macro F1 vs. Parámetros (log10)",
        fontsize=13,
        fontweight="bold",
        loc="left",
        pad=24,
    )
    ax.text(
        0.0,
        1.018,
        "Esquina superior izquierda = máxima precisión con mínima complejidad.",
        transform=ax.transAxes,
        fontsize=9,
        color=GRUVBOX["gray"],
    )
    ax.legend(fontsize=8.5, loc="lower right", framealpha=0.95, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, facecolor="white")
    plt.close(fig)
    return output_path


def plot_learning_curves_base_vs_ga(
    curves_data: Dict[str, Dict[str, object]],
    output_path: str | Path,
) -> Path:
    """Compare Validation Loss and Macro F1 curves between Base and GA models."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = {
        "MLP Base": (GRUVBOX["blue"], "--", "MLP Base"),
        "GA+ANN": (GRUVBOX["aqua"], "-", "GA + ANN"),
        "ANFIS sin GA (B)": (GRUVBOX["purple"], "--", "ANFIS sin GA (B)"),
        "GA+ANFIS (B)": (GRUVBOX["red"], "-", "GA + ANFIS (B)"),
    }

    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    _clean_axes(ax_loss, axis="both")
    _clean_axes(ax_f1, axis="both")

    for key, (color, ls, label) in styles.items():
        entry = curves_data.get(key)
        if not entry or not entry.get("val_losses"):
            continue
        val_losses = np.asarray(entry["val_losses"], dtype=float)
        val_f1s = np.asarray(entry["val_f1s"], dtype=float)
        epochs = np.arange(1, len(val_losses) + 1)
        ax_loss.plot(epochs, val_losses, color=color, linestyle=ls, linewidth=2.0, label=label)
        ax_f1.plot(epochs, val_f1s, color=color, linestyle=ls, linewidth=2.0, label=label)

    ax_loss.set_xlabel("Época")
    ax_loss.set_ylabel("CrossEntropy Loss (Validation)")
    ax_loss.set_title("Pérdida en Validación: Base vs. GA", fontsize=11, fontweight="bold")
    ax_loss.legend(fontsize=8.5, loc="upper right", framealpha=0.95)

    ax_f1.set_xlabel("Época")
    ax_f1.set_ylabel("Macro F1 (Validation)")
    ax_f1.set_title("Macro F1 en Validación: Base vs. GA", fontsize=11, fontweight="bold")
    ax_f1.set_ylim(0.0, 1.03)
    ax_f1.legend(fontsize=8.5, loc="lower right", framealpha=0.95)

    fig.suptitle(
        "Curvas de aprendizaje: Modelos Base vs. Optimizados con PyGAD",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_rule_pruning_heatmap_22xK(
    pruning_grids: Dict[str, Dict[str, object]],
    class_names: Sequence[str],
    output_path: str | Path,
) -> Path:
    """Single unified 22-crop x K-prototype pruning matrix across Systems A, B, C."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    systems = [s for s in ("A", "B", "C") if s in pruning_grids]
    if not systems:
        raise ValueError("No pruning grids available")

    n_crops = len(class_names)
    ratios = [int(pruning_grids[s]["num_terms"]) for s in systems]
    fig, axes = plt.subplots(
        1, len(systems), figsize=(3.6 * len(systems) + 3.0, 7.6), sharey=True,
        gridspec_kw={"width_ratios": ratios, "wspace": 0.16},
    )
    if len(systems) == 1:
        axes = [axes]

    for idx_ax, (ax, sys_name) in enumerate(zip(axes, systems)):
        info = pruning_grids[sys_name]
        k_terms = int(info["num_terms"])
        mask = np.asarray(info["mask"], dtype=int)
        r_cls = np.asarray(info["rule_classes"], dtype=int)
        color = SYSTEM_COLORS.get(sys_name, GRUVBOX["blue"])

        # Matrix (22 x K) preserving prototype slot
        mat = np.zeros((n_crops, k_terms), dtype=int)
        for c_id in range(n_crops):
            c_indices = np.flatnonzero(r_cls == c_id)[:k_terms]
            for j, r_idx in enumerate(c_indices):
                mat[c_id, j] = int(mask[r_idx] > 0)

        ax.set_xlim(-0.5, k_terms - 0.5)
        ax.set_ylim(n_crops - 0.5, -0.5)
        for row in range(n_crops):
            for col in range(k_terms):
                active = mat[row, col] == 1
                ax.add_patch(
                    Rectangle(
                        (col - 0.40, row - 0.38),
                        0.80,
                        0.76,
                        facecolor=color if active else GRUVBOX["empty"],
                        edgecolor="white",
                        linewidth=0.8,
                    )
                )
        act_cnt = int(info["active_rules"])
        tot_cnt = int(info["total_rules"])
        unc_cnt = int(np.count_nonzero(mat.sum(axis=1) == 0))
        ax.set_xticks(range(k_terms))
        ax.set_xticklabels([f"P{j+1}" for j in range(k_terms)], fontsize=8.5)
        ax.set_title(
            f"Sistema {sys_name} ({act_cnt}/{tot_cnt})\n0 sin cobertura={unc_cnt == 0}",
            fontsize=10.5,
            fontweight="bold",
            pad=10,
        )
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)

        if idx_ax == 0:
            ax.set_yticks(range(n_crops))
            ax.set_yticklabels(
                [CROP_ES.get(str(c), str(c)) for c in class_names], fontsize=8.8
            )

    fig.subplots_adjust(top=0.86)
    fig.suptitle(
        "Mapa unificado de poda de reglas (22 cultivos × K prototipos): Activas vs. Podadas",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.942,
        "Color sólido = regla activa sobreviviente; beige = regla podada por PyGAD. Todas las filas conservan cobertura ≥ 1.",
        ha="center",
        fontsize=9,
        color=GRUVBOX["gray"],
    )
    fig.savefig(output_path, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_mfs_asymmetric_reconfig_abc(
    mfs_comparison: Dict[str, Dict[str, object]],
    output_path: str | Path,
    features: Tuple[str, ...] = ("N", "P", "humidity", "rainfall"),
) -> Path:
    """Compare initial uniform Gaussian MFs vs PyGAD-reconfigured asymmetric MFs (A, B, C)."""
    from src.data_loader import FEATURE_COLS, UNIVERSES
    from src.fis_sugeno import SYSTEM_CONFIGS

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    systems = [s for s in ("A", "B", "C") if s in mfs_comparison]
    feat_es = {"N": "Nitrógeno (N)", "P": "Fósforo (P)", "humidity": "Humedad (%)", "rainfall": "Precipitación (mm)"}
    palette = [GRUVBOX["blue"], GRUVBOX["green"], GRUVBOX["orange"], GRUVBOX["purple"], GRUVBOX["red"], GRUVBOX["aqua"], GRUVBOX["yellow"]]

    fig, axes = plt.subplots(
        len(systems), len(features), figsize=(13.5, 3.2 * len(systems)), squeeze=False
    )
    for row_i, sys_name in enumerate(systems):
        entry = mfs_comparison[sys_name]
        k_terms = int(entry["num_terms"])
        c_init = np.asarray(entry["init_centers"], dtype=float)
        s_init = np.asarray(entry["init_sigmas"], dtype=float)
        c_opt = np.asarray(entry["opt_centers"], dtype=float)
        s_opt = np.asarray(entry["opt_sigmas"], dtype=float)
        labels = SYSTEM_CONFIGS[sys_name]["labels"]

        for col_i, feat in enumerate(features):
            ax = axes[row_i, col_i]
            _clean_axes(ax, axis="both")
            f_idx = FEATURE_COLS.index(feat)
            u_min, u_max = UNIVERSES[feat]
            xs = np.linspace(u_min, u_max, 250)

            for t in range(k_terms):
                col = palette[t % len(palette)]
                mu_i = np.exp(-0.5 * ((xs - c_init[f_idx, t]) / max(1e-6, s_init[f_idx, t])) ** 2)
                mu_o = np.exp(-0.5 * ((xs - c_opt[f_idx, t]) / max(1e-6, s_opt[f_idx, t])) ** 2)
                ax.plot(xs, mu_i, linestyle="--", linewidth=1.0, color=col, alpha=0.45)
                ax.plot(xs, mu_o, linestyle="-", linewidth=1.8, color=col, label=labels[t] if col_i == 0 else None)

            if row_i == 0:
                ax.set_title(feat_es.get(feat, feat), fontsize=10.5, fontweight="bold")
            if col_i == 0:
                ax.set_ylabel(f"Sistema {sys_name}\nμ(x)", fontsize=9.5, fontweight="bold")
                ax.legend(fontsize=6.5, loc="upper right", ncol=2, framealpha=0.85)
            ax.set_ylim(-0.05, 1.08)

    fig.suptitle(
        "Reconfiguración asimétrica de Funciones de Membresía: Inicial (---) vs. PyGAD (—)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=170, facecolor="white")
    plt.close(fig)
    return output_path


def plot_multimetric_tradeoff_abc(summary_df: pd.DataFrame, output_path: str | Path) -> Path:
    """2x2 trade-off panel comparing Systems A, B, C across FIS/ANFIS families."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    families = ["FIS Puro", "GA+FIS", "ANFIS sin GA", "GA+ANFIS"]
    systems = ["A", "B", "C"]
    panels = [
        ("test_macro_f1_mean", "Macro F1 (Test)", (0.55, 1.02)),
        ("rule_retention_pct_mean", "% Reglas Activas", (0.0, 108.0)),
        ("inference_ms_per_sample_mean", "Latencia de Inferencia (ms/muestra)", None),
        ("memory_mb_mean", "Memoria en RAM (MB)", None),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    x = np.arange(len(systems))
    width = 0.19

    for ax, (col_name, title, ylim) in zip(axes.ravel(), panels):
        _clean_axes(ax, axis="y")
        for idx_f, fam in enumerate(families):
            vals = []
            for sys_name in systems:
                sub = summary_df[(summary_df["family"] == fam) & (summary_df["system"] == sys_name)]
                val = float(sub[col_name].iloc[0]) if (not sub.empty and col_name in sub.columns and pd.notna(sub[col_name].iloc[0])) else 0.0
                vals.append(val)
            offset = (idx_f - 1.5) * width
            ax.bar(
                x + offset,
                vals,
                width=width,
                color=FAMILY_COLORS.get(fam, GRUVBOX["blue"]),
                edgecolor="white",
                label=SHORT_LABELS.get(fam, fam),
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"Sistema {s}" for s in systems], fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.legend(fontsize=8, loc="best", framealpha=0.92)

    fig.suptitle(
        "Compromiso multimétrico entre granularidades A, B y C",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=170, facecolor="white")
    plt.close(fig)
    return output_path


def plot_rule_ablation_importance(ablation_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Plot Leave-One-Rule-Out ΔF1 importance for the best GA+ANFIS (B) model."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df_b = ablation_df[ablation_df["system"] == "B"].copy()
    if df_b.empty:
        df_b = ablation_df.copy()
    df_b = df_b.sort_values(["delta_f1", "mean_firing_weight"], ascending=[False, False]).reset_index(drop=True)

    top_n = df_b.head(25).iloc[::-1].reset_index(drop=True)
    cat_colors = {
        "Crítica": GRUVBOX["red"],
        "Moderada": GRUVBOX["orange"],
        "Marginal/Redundante": GRUVBOX["gray"],
    }
    colors = [cat_colors.get(str(c), GRUVBOX["blue"]) for c in top_n["impact_category"]]

    fig, ax = plt.subplots(figsize=(9.5, max(5.2, 0.28 * len(top_n) + 1.5)))
    _clean_axes(ax, axis="x")

    y = np.arange(len(top_n))
    ax.hlines(y, 0.0, top_n["delta_f1"], colors=colors, linewidth=2.0, alpha=0.8)
    ax.scatter(top_n["delta_f1"], y, s=55, color=colors, edgecolor="white", zorder=3)
    ax.axvline(0.0, color=GRUVBOX["fg"], linewidth=0.8)

    labels = [
        f"R#{int(r['rule_id']):03d} · {CROP_ES.get(str(r['crop']), str(r['crop']))}"
        for _, r in top_n.iterrows()
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Caída Δ Macro F1 en Validation al suprimir la regla")

    n_crit = int((df_b["impact_category"] == "Crítica").sum())
    n_mod = int((df_b["impact_category"] == "Moderada").sum())
    n_marg = int((df_b["impact_category"] == "Marginal/Redundante").sum())

    for cat, col in cat_colors.items():
        ax.scatter([], [], color=col, s=55, label=cat)
    ax.legend(fontsize=8.5, loc="lower right", framealpha=0.95)
    ax.set_title(
        "Importancia de reglas activas (Ablación Leave-One-Rule-Out · GA+ANFIS B)",
        fontsize=12,
        fontweight="bold",
        loc="left",
        pad=24,
    )
    ax.text(
        0.0,
        1.018,
        f"Top {len(top_n)} reglas mostradas | Total activas={len(df_b)}: {n_crit} Críticas (≥0.01), {n_mod} Moderadas, {n_marg} Marginales.",
        transform=ax.transAxes,
        fontsize=8.8,
        color=GRUVBOX["gray"],
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, facecolor="white")
    plt.close(fig)
    return output_path


# ============================================================
# NUEVAS FIGURAS UNIFICADAS PARA EXTENSIÓN DE EXPLICABILIDAD
# ============================================================

FEATURE_ES = {
    "N": "Nitrógeno (N) [kg/ha]",
    "P": "Fósforo (P) [kg/ha]",
    "K": "Potasio (K) [kg/ha]",
    "temperature": "Temperatura [°C]",
    "humidity": "Humedad [%]",
    "ph": "pH",
    "rainfall": "Precipitación [mm]",
}

SYSTEM_LABELS_B = ["Muy Bajo", "Bajo", "Medio", "Alto", "Muy Alto"]


def plot_unified_permutation_importance(
    results_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Figura unificada: Permutation Importance comparativo entre familias.
    
    results_df columnas: feature, model, importance_mean, importance_std
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    models = results_df["model"].unique()
    features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    n_models = len(models)
    n_features = len(features)
    
    x = np.arange(n_features)
    width = 0.8 / n_models
    
    fig, ax = plt.subplots(figsize=(12, 7))
    _clean_axes(ax, axis="y")
    
    for i, model in enumerate(models):
        model_data = results_df[results_df["model"] == model].set_index("feature").loc[features]
        means = model_data["importance_mean"].values
        stds = model_data["importance_std"].values
        color = {"Random Forest": GRUVBOX["gray"],
                 "GA+ANN": GRUVBOX["aqua"],
                 "FIS Puro B": GRUVBOX["orange"],
                 "ANFIS sin GA B": GRUVBOX["purple"],
                 "GA+ANFIS B": GRUVBOX["red"]}.get(model, GRUVBOX["blue"])
        
        offset = (i - n_models/2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=3,
               color=color, alpha=0.8, label=model, edgecolor="white", linewidth=0.5)
    
    ax.set_xticks(x)
    ax.set_xticklabels([FEATURE_ES[f] for f in features], rotation=15, ha="right")
    ax.set_ylabel("Δ Macro F1 (caída al permutar)")
    ax.set_title("Permutation Importance: Importancia relativa de variables por familia de modelos")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3, axis="y")
    ax.axhline(0, color=GRUVBOX["fg"], linewidth=0.8)
    
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    return output_path


def plot_unified_aciertos_por_cultivo(
    audit_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Figura unificada: Aciertos/Recall por cultivo entre 3 modelos difusos.
    
    audit_df columnas: crop, model, recall_mean, recall_std, n_rules_active
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    crops = audit_df["crop"].unique()
    models = ["FIS Puro B", "ANFIS sin GA B", "GA+ANFIS B"]
    n_crops = len(crops)
    n_models = len(models)
    
    x = np.arange(n_crops)
    width = 0.8 / n_models
    
    fig, ax = plt.subplots(figsize=(14, 8))
    _clean_axes(ax, axis="y")
    
    for i, model in enumerate(models):
        model_data = audit_df[audit_df["model"] == model].set_index("crop").loc[crops]
        means = model_data["recall_mean"].values
        stds = model_data["recall_std"].values
        color = {"FIS Puro B": GRUVBOX["orange"],
                 "ANFIS sin GA B": GRUVBOX["purple"],
                 "GA+ANFIS B": GRUVBOX["red"]}[model]
        
        offset = (i - n_models/2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=2,
               color=color, alpha=0.8, label=model, edgecolor="white", linewidth=0.5)
    
    # Línea de referencia: Árbol de Decisión
    ax.axhline(0.9812, color=GRUVBOX["gray"], linestyle="--", linewidth=1.5,
               label="Árbol Decisión (34 hojas, ref.)")
    
    ax.set_xticks(x)
    ax.set_xticklabels(crops, rotation=90, fontsize=7)
    ax.set_ylabel("Recall (μ ± σ OOF)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Recall por cultivo: FIS Puro B vs ANFIS sin GA B vs GA+ANFIS B")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3, axis="y")
    
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    return output_path


def plot_unified_thresholds_comparison(
    thresholds_dfs: Dict[str, pd.DataFrame],
    output_path: str | Path,
) -> Path:
    """Figura unificada: Umbrales físicos comparativos (top 4 variables).
    
    thresholds_dfs: dict con claves "FIS Puro B", "ANFIS sin GA B", "GA+ANFIS B"
                    valores: DataFrame de compute_thresholds_physical
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    top_vars = ["P", "N", "humidity", "rainfall"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    model_styles = {
        "FIS Puro B": (GRUVBOX["yellow"], "--"),
        "ANFIS sin GA B": (GRUVBOX["orange"], "-"),
        "GA+ANFIS B": (GRUVBOX["purple"], "-"),
    }
    
    from src.data_loader import UNIVERSES
    
    for idx, var in enumerate(top_vars):
        ax = axes[idx]
        u_min, u_max = UNIVERSES[var]
        xs = np.linspace(u_min, u_max, 300)
        
        for model_name, df in thresholds_dfs.items():
            color, style = model_styles[model_name]
            var_data = df[df["feature"] == var].sort_values("center")

            for term_idx, (_, row) in enumerate(var_data.iterrows()):
                c = row["center"]
                s = row["sigma"]
                mu = np.exp(-0.5 * ((xs - c) / s) ** 2)
                ax.plot(
                    xs, mu, style, color=color, linewidth=1.6, alpha=0.8,
                    label=model_name if (idx == 0 and term_idx == 0) else "",
                )

                # Punto de corte
                if not np.isnan(row["x_star_next"]):
                    ax.axvline(row["x_star_next"], color=color,
                               linestyle=":", linewidth=1.0, alpha=0.55)

        ax.set_xlabel(f"{FEATURE_ES[var]} [{u_min:g}, {u_max:g}]")
        ax.set_ylabel("Membresía μ(x)")
        ax.set_title(f"{FEATURE_ES[var]}: MFs y cortes x*")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-0.05, 1.05)

    # Leyenda compartida limpia (3 modelos)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=10,
               bbox_to_anchor=(0.5, -0.02))
    
    fig.suptitle("Umbrales lingüísticos físicos: Sin GA vs Con GA (Sistema B)", 
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_unified_confusion_matrix(
    cm: np.ndarray,
    le,
    output_path: str | Path,
    title: str = "Matriz de Confusión GA+ANFIS B (22×22)",
) -> Path:
    """Figura unificada: Matriz de confusión 22×22."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Normalizar por fila para visualización
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)
    
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    
    # Anotar conteos enteros
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color=color, fontsize=7, fontweight="bold")
    
    ax.set_xticks(range(len(le.classes_)))
    ax.set_yticks(range(len(le.classes_)))
    ax.set_xticklabels(le.classes_, rotation=90, fontsize=7)
    ax.set_yticklabels(le.classes_, fontsize=7)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title(title)
    
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Proporción (normalizado por fila real)")
    
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    return output_path


def plot_unified_false_alarms(
    false_alarm_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Figura unificada: Falsas alarmas por cultivo comparando 3 modelos.
    
    false_alarm_df columnas: crop, model, FP, FPR_pct, Precision (o *_mean/*_std si agregado)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    # Ordenar cultivos por FP acumulado descendente (priorizando los que tienen falsas alarmas > 0)
    fp_col = "FP_mean" if "FP_mean" in false_alarm_df.columns else "FP"
    crop_order = (
        false_alarm_df.groupby("crop")[fp_col].sum().sort_values(ascending=False)
    )
    active_crops = crop_order[crop_order > 0].index.tolist()
    crops = active_crops if len(active_crops) >= 4 else crop_order.index.tolist()
    models = ["FIS Puro B", "ANFIS sin GA B", "GA+ANFIS B"]
    n_crops = len(crops)
    n_models = len(models)

    x = np.arange(n_crops)
    width = 0.8 / n_models

    # Detectar nombres de columnas (con o sin _mean/_std)
    fpr_col = "FPR_mean" if "FPR_mean" in false_alarm_df.columns else "FPR_pct"
    prec_col = "Precision_mean" if "Precision_mean" in false_alarm_df.columns else "Precision"
    fpr_std_col = "FPR_std" if "FPR_std" in false_alarm_df.columns else None
    prec_std_col = "Precision_std" if "Precision_std" in false_alarm_df.columns else None

    # FPR (%)
    ax = axes[0]
    _clean_axes(ax, axis="y")
    for i, model in enumerate(models):
        model_data = false_alarm_df[false_alarm_df["model"] == model].set_index("crop").loc[crops]
        means = model_data[fpr_col].values.astype(float)
        stds = model_data[fpr_std_col].values.astype(float) if fpr_std_col and fpr_std_col in model_data.columns else np.zeros(len(crops))
        color = {"FIS Puro B": GRUVBOX["orange"],
                 "ANFIS sin GA B": GRUVBOX["purple"],
                 "GA+ANFIS B": GRUVBOX["red"]}[model]

        offset = (i - n_models / 2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=2,
               color=color, alpha=0.85, label=model, edgecolor="white", linewidth=0.5)

    ax.set_ylabel("Tasa Falsas Alarmas (FPR %)")
    ax.set_title("Cultivos con Falsas Alarmas (FP > 0): FIS Puro B vs ANFIS sin GA B vs GA+ANFIS B")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3, axis="y")

    # Precision (%)
    ax = axes[1]
    _clean_axes(ax, axis="y")
    for i, model in enumerate(models):
        model_data = false_alarm_df[false_alarm_df["model"] == model].set_index("crop").loc[crops]
        raw_means = model_data[prec_col].values.astype(float)
        scale = 100.0 if np.nanmax(raw_means) <= 1.05 else 1.0
        means = raw_means * scale
        stds = (model_data[prec_std_col].values.astype(float) * scale) if prec_std_col and prec_std_col in model_data.columns else np.zeros(len(crops))
        color = {"FIS Puro B": GRUVBOX["orange"],
                 "ANFIS sin GA B": GRUVBOX["purple"],
                 "GA+ANFIS B": GRUVBOX["red"]}[model]

        offset = (i - n_models / 2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=2,
               color=color, alpha=0.85, label=model, edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(crops, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Precisión por cultivo (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Precisión por cultivo (%)")
    ax.grid(True, alpha=0.3, axis="y")
    
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    return output_path
