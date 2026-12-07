"""K-Means -> reglas difusas: extracción y visualización para todos los cultivos.

El sistema difuso de Sugeno no escribe sus reglas a mano. Para cada cultivo:

1. se toman sus parcelas de Train;
2. se normalizan con el universo de discurso ``U``;
3. se agrupan con K-Means en ``num_terms`` clústeres;
4. cada centroide se traduce al término lingüístico más cercano;
5. el vector de 7 términos se convierte en una regla ``SI ... ENTONCES cultivo``.

Este módulo expone ese proceso como funciones reutilizables y genera:

- ``results/avance2_fis_centroids_B.csv`` con los 110 centroides;
- una figura 5x7 por cultivo (22 archivos);
- una vista general con los 22 cultivos en una sola imagen.

Uso como módulo::

    from src.kmeans_rules import generate_kmeans_rule_artifacts

Uso por línea de comandos::

    uv run python -m src.kmeans_rules
"""

from __future__ import annotations

from math import ceil
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from sklearn.preprocessing import LabelEncoder

from src.data_loader import FEATURE_COLS, PROJECT_ROOT, SEED
from src.fis_sugeno import cluster_crop_centroids

__all__ = [
    "FEATURE_ES",
    "extract_crop_centroids",
    "generate_kmeans_rule_artifacts",
    "plot_all_crops_overview",
    "plot_crop_terms_table",
]

# Paleta Gruvbox clara, consistente con el resto del proyecto.
GRUVBOX = {
    "bg": "#fbf1c7",
    "fg": "#3c3836",
    "grid": "#d5c4a1",
    "blue": "#458588",
    "green": "#79740e",
    "red": "#9d0006",
    "purple": "#8f3f71",
    "orange": "#d65d0e",
    "aqua": "#427b58",
    "yellow": "#b57614",
}

GRUVBOX_CYCLE = [
    GRUVBOX["blue"],
    GRUVBOX["aqua"],
    GRUVBOX["green"],
    GRUVBOX["yellow"],
    GRUVBOX["orange"],
    GRUVBOX["red"],
    GRUVBOX["purple"],
    GRUVBOX["fg"],
]

FEATURE_ES = {
    "N": "N",
    "P": "P",
    "K": "K",
    "temperature": "Temperatura",
    "humidity": "Humedad",
    "ph": "pH",
    "rainfall": "Precipitación",
}


def extract_crop_centroids(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    label_encoder: LabelEncoder,
    num_terms: int,
    mf_centers: np.ndarray,
    term_labels: Sequence[str],
    feature_cols: Sequence[str] = FEATURE_COLS,
    feature_labels: Mapping[str, str] | None = None,
    seed: int = SEED,
) -> pd.DataFrame:
    """Run per-crop K-Means and return one row per centroid.

    Args:
        X_train_raw: Train features in original physical units, shape ``(n, 7)``.
        y_train: Encoded Train labels, shape ``(n,)``.
        label_encoder: Fitted ``LabelEncoder`` whose ``classes_`` names the crops.
        num_terms: Number of clusters (and linguistic terms) per crop.
        mf_centers: MF centers, shape ``(7, num_terms)``.
        term_labels: Linguistic labels, length ``num_terms``.
        feature_cols: Feature names in the same order as the columns of ``X``.
        feature_labels: Optional Spanish labels for the rule text.
        seed: Base random seed; crop ``c`` uses ``seed + c`` for reproducibility.

    Returns:
        DataFrame with columns ``cultivo``, ``grupo``, the 7 physical values,
        the 7 ``termino_*`` columns and the full ``regla`` text.
    """
    if len(term_labels) != num_terms:
        raise ValueError("term_labels y num_terms no coinciden")
    if mf_centers.shape != (len(feature_cols), num_terms):
        raise ValueError("mf_centers debe tener forma (n_features, num_terms)")

    labels = feature_labels or FEATURE_ES
    rows: list[dict[str, object]] = []

    for cls, crop in enumerate(label_encoder.classes_):
        X_cls = X_train_raw[y_train == cls]
        if len(X_cls) == 0:
            raise ValueError(f"El cultivo {crop!r} no tiene muestras de Train")

        centroids_phys = cluster_crop_centroids(X_cls, num_terms, seed + cls)

        for cluster, physical in enumerate(centroids_phys):
            terms = tuple(
                term_labels[int(np.argmin(np.abs(mf_centers[f] - physical[f])))]
                for f in range(len(feature_cols))
            )

            row: dict[str, object] = {"cultivo": str(crop), "grupo": cluster + 1}
            row.update(
                {
                    feature_cols[f]: round(float(physical[f]), 3)
                    for f in range(len(feature_cols))
                }
            )
            row.update(
                {
                    f"termino_{feature_cols[f]}": terms[f]
                    for f in range(len(feature_cols))
                }
            )
            row["regla"] = (
                "SI "
                + " Y ".join(
                    f"{labels[feature_cols[f]]} es {terms[f]}"
                    for f in range(len(feature_cols))
                )
                + f" ENTONCES {crop}"
            )
            rows.append(row)

    return pd.DataFrame(rows)


def _term_matrix(
    df_crop: pd.DataFrame,
    feature_cols: Sequence[str],
    term_labels: Sequence[str],
) -> np.ndarray:
    """Convert a crop's ``termino_*`` columns into a small integer matrix."""
    index = {term: i for i, term in enumerate(term_labels)}
    matrix = np.zeros((len(df_crop), len(feature_cols)), dtype=int)
    for i, (_, row) in enumerate(df_crop.iterrows()):
        for j, feature in enumerate(feature_cols):
            matrix[i, j] = index[row[f"termino_{feature}"]]
    return matrix


def plot_crop_terms_table(
    df_crop: pd.DataFrame,
    crop: str,
    feature_labels: Mapping[str, str],
    term_labels: Sequence[str],
    output_path: str | Path,
    feature_cols: Sequence[str] = FEATURE_COLS,
    system_name: str = "B",
    csv_name: str = "avance2_fis_centroids_B.csv",
) -> Path:
    """Save the 5x7 term table of a single crop and return its path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sub = df_crop.sort_values("grupo").reset_index(drop=True)
    term_matrix = [
        [sub.loc[i, f"termino_{feature}"] for feature in feature_cols]
        for i in range(len(sub))
    ]

    fig, ax = plt.subplots(figsize=(12.5, 4.9))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    table = ax.table(
        cellText=term_matrix,
        rowLabels=[f"C{int(g)}" for g in sub["grupo"]],
        colLabels=[feature_labels[f] for f in feature_cols],
        cellLoc="center",
        rowLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 2.7)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(GRUVBOX["grid"])
        cell.set_linewidth(0.8)
        if row == 0 or col == -1:
            cell.set_facecolor("#f2e5bc")
            cell.set_text_props(weight="bold", color=GRUVBOX["fg"])
        else:
            cell.set_facecolor("white" if row % 2 else "#f9f5e6")
            cell.set_text_props(color=GRUVBOX["fg"])

    ax.set_title(
        f"{crop}: cada fila es un centroide y su regla\n"
        f"(Sistema {system_name}, {len(term_labels)} términos)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    fig.text(
        0.5,
        0.105,
        "Variables agronómicas (columnas) →",
        ha="center",
        fontsize=9.5,
        color=GRUVBOX["fg"],
    )
    fig.text(
        0.025,
        0.5,
        "Centroides (filas): cada fila genera una regla →",
        va="center",
        rotation=90,
        fontsize=9.5,
        color=GRUVBOX["fg"],
    )
    fig.text(
        0.5,
        0.025,
        f"Cada celda es el término lingüístico del centroide. Todas las filas "
        f"concluyen en {crop}. Los valores físicos están en results/{csv_name}.",
        ha="center",
        fontsize=8,
        color=GRUVBOX["fg"],
    )
    fig.tight_layout(rect=[0.05, 0.12, 1, 0.90])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_all_crops_overview(
    df: pd.DataFrame,
    feature_labels: Mapping[str, str],
    term_labels: Sequence[str],
    output_path: str | Path,
    feature_cols: Sequence[str] = FEATURE_COLS,
    system_name: str = "B",
    ncols: int = 5,
) -> Path:
    """Save a contact sheet with the 5x7 term matrix of every crop."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    crops = list(dict.fromkeys(df["cultivo"]))
    nrows = ceil(len(crops) / ncols)
    cmap = ListedColormap(GRUVBOX_CYCLE[: len(term_labels)])

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.2 * ncols, 3.2 * nrows),
        squeeze=False,
    )

    for ax, crop in zip(axes.ravel(), crops):
        sub = df[df["cultivo"] == crop].sort_values("grupo").reset_index(drop=True)
        matrix = _term_matrix(sub, feature_cols, term_labels)

        ax.imshow(
            matrix,
            cmap=cmap,
            vmin=-0.5,
            vmax=len(term_labels) - 0.5,
            aspect="auto",
            interpolation="nearest",
        )
        n_unique = int(sub["regla"].nunique())
        ax.set_title(f"{crop}  ({n_unique} reglas únicas)", fontsize=9, fontweight="bold")
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels([f"C{int(g)}" for g in sub["grupo"]], fontsize=6)
        ax.set_xticks(range(len(feature_cols)))
        ax.set_xticklabels(
            [feature_labels[f] for f in feature_cols],
            rotation=45,
            ha="right",
            fontsize=6,
        )
        ax.set_xticks(np.arange(-0.5, len(feature_cols), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(sub), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", length=0)

    for ax in axes.ravel()[len(crops) :]:
        ax.axis("off")

    handles = [
        Patch(facecolor=GRUVBOX_CYCLE[i], label=term_labels[i])
        for i in range(len(term_labels))
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(term_labels),
        frameon=False,
        title="Término lingüístico",
    )
    fig.suptitle(
        f"K-Means por cultivo: {len(crops)} cultivos × "
        f"{len(term_labels)} centroides × {len(feature_cols)} variables "
        f"(Sistema {system_name})",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    fig.savefig(output_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    return output_path


def generate_kmeans_rule_artifacts(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    label_encoder: LabelEncoder,
    num_terms: int,
    mf_centers: np.ndarray,
    term_labels: Sequence[str],
    figures_dir: str | Path,
    results_dir: str | Path,
    feature_cols: Sequence[str] = FEATURE_COLS,
    feature_labels: Mapping[str, str] | None = None,
    crops: Sequence[str] | None = None,
    seed: int = SEED,
    system_name: str = "B",
    csv_name: str = "avance2_fis_centroids_B.csv",
    figure_prefix: str = "avance2_fis_kmeans",
) -> dict[str, object]:
    """Generate the centroid CSV, one table per crop and the overview figure.

    Returns a dictionary with ``dataframe``, ``csv``, ``figures`` (list of
    per-crop paths) and ``overview`` (path).
    """
    figures_dir = Path(figures_dir)
    results_dir = Path(results_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    labels = feature_labels or FEATURE_ES
    df = extract_crop_centroids(
        X_train_raw=X_train_raw,
        y_train=y_train,
        label_encoder=label_encoder,
        num_terms=num_terms,
        mf_centers=mf_centers,
        term_labels=term_labels,
        feature_cols=feature_cols,
        feature_labels=labels,
        seed=seed,
    )

    csv_path = results_dir / csv_name
    df.to_csv(csv_path, index=False)

    selected = list(crops) if crops is not None else list(label_encoder.classes_)
    figure_paths: list[Path] = []
    for crop in selected:
        df_crop = df[df["cultivo"] == crop]
        if df_crop.empty:
            raise ValueError(f"No hay centroides para el cultivo {crop!r}")
        figure_paths.append(
            plot_crop_terms_table(
                df_crop=df_crop,
                crop=crop,
                feature_labels=labels,
                term_labels=term_labels,
                output_path=figures_dir / f"{figure_prefix}_{crop}.png",
                feature_cols=feature_cols,
                system_name=system_name,
                csv_name=csv_name,
            )
        )

    overview_path = plot_all_crops_overview(
        df=df,
        feature_labels=labels,
        term_labels=term_labels,
        output_path=figures_dir / f"{figure_prefix}_all_crops.png",
        feature_cols=feature_cols,
        system_name=system_name,
    )

    return {
        "dataframe": df,
        "csv": csv_path,
        "figures": figure_paths,
        "overview": overview_path,
    }


def main() -> None:
    """CLI: regenerate the K-Means rule artifacts for System B."""
    import matplotlib

    matplotlib.use("Agg")

    from src.data_loader import load_data
    from src.fis_sugeno import SYSTEM_CONFIGS, build_uniform_mfs

    system = "B"
    config = SYSTEM_CONFIGS[system]
    X_tr, y_tr, _, _, _, _, le, _ = load_data(scale=False)
    centers, _ = build_uniform_mfs(config["num_terms"])

    artifacts = generate_kmeans_rule_artifacts(
        X_train_raw=X_tr,
        y_train=y_tr,
        label_encoder=le,
        num_terms=config["num_terms"],
        mf_centers=centers,
        term_labels=config["labels"],
        figures_dir=PROJECT_ROOT / "figures" / "avance2",
        results_dir=PROJECT_ROOT / "results",
        feature_cols=FEATURE_COLS,
        feature_labels=FEATURE_ES,
        seed=SEED,
        system_name=system,
    )

    df = artifacts["dataframe"]
    print(f"Centroides exportados : {len(df)} filas")
    print(f"Reglas únicas         : {df['regla'].nunique()} de {len(df)}")
    print(f"Cultivos              : {df['cultivo'].nunique()}")
    print(f"Figuras por cultivo   : {len(artifacts['figures'])}")
    print(f"Vista general         : {artifacts['overview']}")
    print(f"CSV                   : {artifacts['csv']}")


if __name__ == "__main__":
    main()
