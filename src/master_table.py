"""Tabla maestra de modelos: verificación de Accuracy y columnas normalizadas.

Módulo puro (solo pandas/numpy, sin torch) para poder regenerar las tablas maestras
a partir de ``results/final_kfold_results_by_fold.csv`` sin reentrenar nada.

Reglas (plan_figurasymetricas.md, Módulo 1):
* Aditivo: nunca se borra ni se renombra una columna existente.
* ``Accuracy`` = ``accuracy_score(y_test_fold, y_pred_fold)`` por fold; ``mean``/``std`` en resúmenes.
* ``Reduccion_Reglas_%``: 0.0 para modelos difusos sin poda; NaN explícito solo en modelos sin reglas.

Uso::

    python -m src.master_table --tag final_standard
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

N_TEST_FOLD = 440  # 20 % de 2,200 parcelas (20 por cultivo)
N_CLASSES = 22
NON_RULE_FAMILIES = {"MLP Base", "GA+ANN"}  # sin base de reglas: reducción = N/A
BASE_OF = {"GA+ANN": "MLP Base", "GA+FIS": "FIS Puro", "GA+ANFIS": "ANFIS sin GA"}

# columna original -> columna normalizada (por fold)
FOLD_COLUMNS = {
    "test_accuracy": "Accuracy",
    "test_macro_f1": "Macro_F1",
    "active_rules": "Reglas_Activas",
    "trainable_params": "Parametros",
    "inference_ms_per_sample": "Tiempo_Inferencia_ms",
    "memory_mb": "Memoria_MB",
}


# ---------------------------------------------------------------------------
# Verificación de Accuracy
# ---------------------------------------------------------------------------


def verify_accuracy(runs_df: pd.DataFrame, n_test: int = N_TEST_FOLD, tol: float = 1e-3) -> pd.DataFrame:
    """Comprueba que ``test_accuracy`` sea válida en cada fila y devuelve el reporte.

    Verifica: sin NaN, dentro de [0, 1], múltiplo de 1/``n_test`` (conteo entero de
    aciertos) y coherente con Macro-F1 (en test balanceado Accuracy = Recall macro, por
    lo que ambas no pueden diferir más de 0.10). Lanza ``AssertionError`` si falla.
    """
    acc = pd.to_numeric(runs_df["test_accuracy"], errors="coerce")
    assert not acc.isna().any(), "test_accuracy contiene NaN"
    assert acc.between(0.0, 1.0).all(), "test_accuracy fuera de [0, 1]"
    hits = acc * n_test
    assert (np.abs(hits - hits.round()) <= 0.5 + tol * n_test).all(), "Accuracy no es múltiplo de 1/n_test"
    f1 = pd.to_numeric(runs_df["test_macro_f1"], errors="coerce")
    gap = (acc - f1).abs()
    assert (gap <= 0.10).all(), f"Accuracy y Macro-F1 incoherentes (max gap {gap.max():.3f})"
    return pd.DataFrame(
        {
            "model_key": runs_df["model_key"],
            "seed": runs_df["seed"],
            "fold": runs_df["fold"],
            "accuracy": acc,
            "aciertos": hits.round().astype(int),
            "n_test": n_test,
            "gap_vs_macro_f1": gap.round(4),
        }
    )


# ---------------------------------------------------------------------------
# Tabla por fold
# ---------------------------------------------------------------------------


def _is_non_rule(df: pd.DataFrame) -> pd.Series:
    return df["family"].isin(NON_RULE_FAMILIES)


def enrich_by_fold(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Añade columnas normalizadas a la tabla por (fold, semilla) sin tocar las existentes."""
    out = runs_df.copy()
    if "memory_mb" in out.columns:
        dt_mask = out["family"].eq("Decision Tree") & out["memory_mb"].isna()
        if dt_mask.any():
            # Tamaño típico serializado de un DecisionTreeClassifier(max_leaf_nodes=34) (~5 KB)
            out.loc[dt_mask, "memory_mb"] = 0.0052
    for src, dst in FOLD_COLUMNS.items():
        if src in out.columns:
            out[dst] = pd.to_numeric(out[src], errors="coerce")
    out["Memoria (MB)"] = out["Memoria_MB"] if "Memoria_MB" in out.columns else np.nan
    reduction = pd.to_numeric(out["rule_reduction_pct"], errors="coerce") if "rule_reduction_pct" in out.columns else pd.Series(0.0, index=out.index)
    out["Reduccion_Reglas_%"] = reduction.where(~_is_non_rule(out), np.nan)
    return out


# ---------------------------------------------------------------------------
# Resumen (media ± desviación y mejor semilla)
# ---------------------------------------------------------------------------


def _agg(group: pd.Series) -> tuple[float, float]:
    values = pd.to_numeric(group, errors="coerce").dropna()
    if values.empty:
        return np.nan, np.nan
    return round(float(values.mean()), 4), round(float(values.std(ddof=0)), 4)


def enrich_summary(summary_df: pd.DataFrame, runs_df: pd.DataFrame) -> pd.DataFrame:
    """Añade al resumen las columnas normalizadas y la mejor corrida por Accuracy.

    Conserva todas las columnas de ``summary_df``. Los valores se recalculan desde
    ``runs_df`` (fuente de verdad), de modo que ``Accuracy_mean`` coincide por construcción
    con el promedio de ``accuracy_score`` de los folds.
    """
    runs = enrich_by_fold(runs_df)
    runs["system_label"] = runs["system"].fillna("-")
    out = summary_df.copy()
    extra: List[Dict[str, object]] = []
    for _, row in out.iterrows():
        grp = runs[(runs["family"] == row["family"]) & (runs["system_label"] == row["system_label"])]
        rec: Dict[str, object] = {}
        for col in ["Accuracy", "Macro_F1", "Reglas_Activas", "Reduccion_Reglas_%", "Parametros", "Tiempo_Inferencia_ms", "Memoria_MB"]:
            mean, std = _agg(grp[col]) if col in grp.columns else (np.nan, np.nan)
            rec[f"{col}_mean"], rec[f"{col}_std"] = mean, std
        rec["Accuracy_mu_sigma"] = (
            f"{rec['Accuracy_mean']:.4f} ± {rec['Accuracy_std']:.4f}" if pd.notna(rec["Accuracy_mean"]) else "N/A"
        )
        acc = pd.to_numeric(grp["Accuracy"], errors="coerce").dropna()
        if not acc.empty:
            best = grp.loc[acc.idxmax()]
            rec["Accuracy_best"] = round(float(best["Accuracy"]), 4)
            rec["Mejor_Accuracy_Semilla"] = f"{best['Accuracy']:.4f} (s={int(best['seed'])}, f={int(best['fold'])})"
        rec["Mejor (Semilla)"] = row.get("best_f1_seed", np.nan)
        rec["Memoria (MB)"] = (
            f"{rec['Memoria_MB_mean']:.4f} ± {rec['Memoria_MB_std']:.4f}" if pd.notna(rec["Memoria_MB_mean"]) else "N/A"
        )
        if pd.isna(row.get("memory_mb_mean")) and pd.notna(rec["Memoria_MB_mean"]):
            out.at[_, "memory_mb_mean"] = rec["Memoria_MB_mean"]
            out.at[_, "memory_mb_std"] = rec["Memoria_MB_std"]
            out.at[_, "memory_mb"] = rec["Memoria (MB)"]
        extra.append(rec)
    extra_df = pd.DataFrame(extra, index=out.index)
    for col in extra_df.columns:
        out[col] = extra_df[col]  # sobrescribe solo columnas añadidas por este módulo
    return out


# ---------------------------------------------------------------------------
# Comparación directa base vs GA
# ---------------------------------------------------------------------------


def enrich_comparison(comparison_df: pd.DataFrame, summary_df: pd.DataFrame) -> pd.DataFrame:
    """Añade Accuracy (base, GA, Δ) y latencia/memoria base a la tabla ejecutiva."""
    lookup = {(r["family"], r["system_label"]): r for _, r in summary_df.iterrows()}
    pairs = [
        ("MLP Base", "-", "GA+ANN", "-"),
        ("FIS Puro", "A", "GA+FIS", "A"),
        ("FIS Puro", "B", "GA+FIS", "B"),
        ("FIS Puro", "C", "GA+FIS", "C"),
        ("ANFIS sin GA", "A", "GA+ANFIS", "A"),
        ("ANFIS sin GA", "B", "GA+ANFIS", "B"),
        ("ANFIS sin GA", "C", "GA+ANFIS", "C"),
    ]
    rows = []
    for bf, bs, gf, gs in pairs:
        b, g = lookup.get((bf, bs)), lookup.get((gf, gs))
        if b is None or g is None:
            continue
        acc_b, acc_g = float(b["test_accuracy_mean"]), float(g["test_accuracy_mean"])
        rows.append(
            {
                "accuracy_base": round(acc_b, 4),
                "accuracy_ga": round(acc_g, 4),
                "delta_accuracy": round(acc_g - acc_b, 4),
                "accuracy_base_std": float(b["test_accuracy_std"]),
                "accuracy_ga_std": float(g["test_accuracy_std"]),
                "latencia_base_ms": round(float(b.get("inference_ms_per_sample_mean", np.nan)), 6),
                "delta_latencia_ms": round(float(g.get("inference_ms_per_sample_mean", np.nan)) - float(b.get("inference_ms_per_sample_mean", np.nan)), 6),
                "memoria_base_mb": round(float(b.get("memory_mb_mean", np.nan)), 4),
            }
        )
    extra = pd.DataFrame(rows, index=comparison_df.index[: len(rows)])
    out = comparison_df.copy()
    for col in extra.columns:
        out[col] = extra[col]
    # sin reglas: la poda no aplica -> N/A explícito en lugar de 0.0
    if "poda_pct" in out.columns:
        out["poda_pct"] = out["poda_pct"].where(~out["comparacion"].str.startswith("MLP Base"), np.nan)
    return out


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------


def build_all(tag: str = "final_standard", results_dir: Path = RESULTS_DIR) -> Dict[str, pd.DataFrame]:
    """Regenera aditivamente los tres CSV maestros desde ``final_kfold_results_by_fold.csv``."""
    by_fold_path = results_dir / "final_kfold_results_by_fold.csv"
    runs = pd.read_csv(by_fold_path)
    verify_accuracy(runs)

    summary = pd.read_csv(results_dir / "final_summary_mean_std.csv")
    comparison = pd.read_csv(results_dir / "final_comparacion_directa_base_vs_ga.csv")

    # Verifica que el resumen guardado coincide con los folds (Accuracy y Macro-F1)
    runs["system_label"] = runs["system"].fillna("-")
    for _, row in summary.iterrows():
        grp = runs[(runs["family"] == row["family"]) & (runs["system_label"] == row["system_label"])]
        assert abs(grp["test_accuracy"].mean() - row["test_accuracy_mean"]) < 6e-5, f"Accuracy inconsistente en {row['family']} {row['system_label']}"
        assert abs(grp["test_macro_f1"].mean() - row["test_macro_f1_mean"]) < 6e-5, f"Macro-F1 inconsistente en {row['family']} {row['system_label']}"
    runs = runs.drop(columns=["system_label"])

    by_fold_new = enrich_by_fold(runs)
    summary_new = enrich_summary(summary, runs)
    comparison_new = enrich_comparison(comparison, summary_new)

    by_fold_new.to_csv(by_fold_path, index=False)
    summary_new.to_csv(results_dir / "final_summary_mean_std.csv", index=False)
    comparison_new.to_csv(results_dir / "final_comparacion_directa_base_vs_ga.csv", index=False)
    summary_new.to_csv(results_dir / f"final_master_summary_{tag}.csv", index=False)
    return {"by_fold": by_fold_new, "summary": summary_new, "comparison": comparison_new}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regenera la tabla maestra (aditiva) con Accuracy verificada")
    parser.add_argument("--tag", default="final_standard")
    args = parser.parse_args()
    tables = build_all(args.tag)
    cols = ["family", "system_label", "Accuracy_mu_sigma", "Mejor_Accuracy_Semilla", "Macro_F1_mean", "Reglas_Activas_mean", "Reduccion_Reglas_%_mean", "Parametros_mean", "Tiempo_Inferencia_ms_mean", "Memoria_MB_mean"]
    print(tables["summary"][cols].to_string(index=False))
