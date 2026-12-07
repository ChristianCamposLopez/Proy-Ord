"""Reconstrucción determinista, auditoría y análisis post-hoc para la entrega final.

Este módulo implementa la reconstrucción fiel de modelos desde cromosomas persistidos,
validación de fidelidad histórica, y los cinco módulos de extensión:
1. Tabla maestra con Accuracy y columnas normalizadas
2. Permutation Importance comparativo
3. Auditoría por cultivo, casos frontera y pares confundidos
4. Umbrales lingüísticos físicos (sin GA vs con GA)
5. Matriz de confusión 22x22 y falsas alarmas

Toda la lógica es agnóstica al modelo y reutiliza src/ existente.
"""

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import MinMaxScaler

from src.anfis_pytorch import ANFISNetwork, build_anfis_system, train_anfis
from src.coverage import active_rules_per_class, repair_full_class_coverage
from src.data_loader import (
    FEATURE_COLS,
    PROJECT_ROOT,
    SEED,
    UNIVERSES,
    FoldSplit,
    load_data,
    load_full_dataset,
    make_stratified_folds,
)
from src.explainability import extract_readable_rules
from src.fis_sugeno import (
    SYSTEM_CONFIGS,
    PureSugenoFIS,
    build_uniform_mfs,
    generate_rules_by_clustering,
    generate_rules_with_weights,
    get_universe_bounds,
)
from src.ga_optimizer import (
    ChromosomeCodec,
    build_ga_anfis_model,
    parse_weights,
    repair_monotonic_centers,
)
from src.mlp_standalone import FlexibleANN, train_classifier, count_parameters

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures" / "final"
CROP_FIGURES_DIR = PROJECT_ROOT / "figures" / "por_cultivo"

# Configuración de estilos para figuras unificadas
GRUVBOX = {
    "bg": "#fbf1c7", "fg": "#3c3836", "red": "#cc241d", "green": "#98971a",
    "yellow": "#d79921", "blue": "#458588", "purple": "#b16286",
    "aqua": "#689d6a", "orange": "#d65d0e", "gray": "#928374",
    "grid": "#ebdbb2",
}
GRUVBOX_CYCLE = [
    GRUVBOX["blue"], GRUVBOX["aqua"], GRUVBOX["green"], GRUVBOX["yellow"],
    GRUVBOX["orange"], GRUVBOX["red"], GRUVBOX["purple"], GRUVBOX["fg"],
]

FEATURE_ES = {
    "N": "Nitrógeno (N)", "P": "Fósforo (P)", "K": "Potasio (K)",
    "temperature": "Temperatura", "humidity": "Humedad",
    "ph": "pH", "rainfall": "Precipitación",
}

SYSTEM_LABELS_B = SYSTEM_CONFIGS["B"]["labels"]  # ["Muy Bajo", "Bajo", "Medio", "Alto", "Muy Alto"]


@dataclass
class FoldModels:
    """Contenedor de modelos reconstruidos para un fold específico."""
    fold: int
    seed: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    le: object  # LabelEncoder
    
    # Modelos base
    rf_model: Optional[RandomForestClassifier] = None
    mlp_base: Optional[FlexibleANN] = None
    ga_ann_model: Optional[FlexibleANN] = None
    
    # Modelos difusos/neuro-difusos Sistema B
    fis_b: Optional[PureSugenoFIS] = None
    anfis_b: Optional[ANFISNetwork] = None
    ga_anfis_b: Optional[ANFISNetwork] = None
    
    # Metadatos del cromosoma GA para Sistema B
    ga_chromosome: Optional[Dict] = None
    ga_mask: Optional[np.ndarray] = None
    ga_centers: Optional[np.ndarray] = None
    ga_sigmas: Optional[np.ndarray] = None
    
    # Historiales de entrenamiento
    anfis_history: Optional[Dict] = None
    ga_anfis_history: Optional[Dict] = None
    ga_ann_history: Optional[Dict] = None


def _set_seeds(seed: int) -> None:
    """Fija semillas para reproducibilidad total."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _predict_torch(model: torch.nn.Module, X: np.ndarray) -> np.ndarray:
    """Inferencia en modo eval para modelos PyTorch."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X.astype(np.float32)))
    return logits.argmax(dim=1).numpy()


def _predict_sklearn(model, X: np.ndarray) -> np.ndarray:
    """Inferencia para modelos scikit-learn."""
    return model.predict(X)


def reconstruct_fold_models(
    fold_split: FoldSplit,
    seed: int,
    ga_chromosome_b: Optional[Dict] = None,
    ga_ann_chromosome: Optional[Dict] = None,
    epochs_final: int = 30,
) -> FoldModels:
    """Reconstruye todos los modelos de un fold de forma determinista.
    
    Args:
        fold_split: FoldSplit con datos ya particionados (sin escalar para FIS/ANFIS)
        seed: Semilla para reproducibilidad
        ga_chromosome_b: Cromosoma decodificado del GA para Sistema B (opcional)
        ga_ann_chromosome: Cromosoma del GA para ANN (opcional)
        epochs_final: Épocas de reentrenamiento final (30 por defecto)
    
    Returns:
        FoldModels con todos los modelos reconstruidos y validados
    """
    _set_seeds(seed)
    
    X_tr = fold_split.X_train
    y_tr = fold_split.y_train
    X_va = fold_split.X_val
    y_va = fold_split.y_val
    X_te = fold_split.X_test
    y_te = fold_split.y_test
    num_classes = len(fold_split.le.classes_) if hasattr(fold_split, 'le') else 22
    
    # Cargar LabelEncoder si no está en fold_split
    if not hasattr(fold_split, 'le') or fold_split.le is None:
        _, _, _, _, _, _, le, _ = load_data(scale=False)
    else:
        le = fold_split.le
    
    models = FoldModels(
        fold=fold_split.fold,
        seed=seed,
        X_train=X_tr, y_train=y_tr,
        X_val=X_va, y_val=y_va,
        X_test=X_te, y_test=y_te,
        le=le,
    )
    
    # ============================================================
    # 1. Random Forest (línea base clásica, datos escalados)
    # ============================================================
    scaler_rf = MinMaxScaler().fit(X_tr)
    X_tr_rf = scaler_rf.transform(X_tr)
    X_va_rf = scaler_rf.transform(X_va)
    X_te_rf = scaler_rf.transform(X_te)
    
    rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
    rf.fit(X_tr_rf, y_tr)
    models.rf_model = rf
    
    # ============================================================
    # 2. MLP Base (entrenamiento estándar 30 épocas)
    # ============================================================
    X_tr_s = scaler_rf.transform(X_tr)
    X_va_s = scaler_rf.transform(X_va)
    X_te_s = scaler_rf.transform(X_te)
    
    mlp_base = FlexibleANN(
        in_features=7, num_classes=num_classes,
        units=(64, 32), activation="relu", use_batchnorm=False, dropout_rate=0.2,
    )
    train_classifier(mlp_base, X_tr_s, y_tr, X_va_s, y_va,
                     epochs=30, batch_size=32, lr=1e-3, weight_decay=1e-4, seed=seed)
    models.mlp_base = mlp_base
    
    # ============================================================
    # 3. GA+ANN (red neuronal optimizada evolutivamente)
    # ============================================================
    if ga_ann_chromosome is not None:
        # Reconstruir arquitectura desde cromosoma
        hidden = ga_ann_chromosome.get("hidden")
        activation = ga_ann_chromosome.get("activation")
        use_bn = ga_ann_chromosome.get("batchnorm")
        dropout = ga_ann_chromosome.get("dropout")
        
        # Usar defaults si faltan (ANN-3: Profunda 3 capas)
        if hidden is None:
            hidden = (128, 64, 32)
        if activation is None:
            activation = "leaky_relu"
        if use_bn is None:
            use_bn = True
        if dropout is None:
            dropout = 0.1
        
        ga_ann = FlexibleANN(
            in_features=7, num_classes=num_classes,
            units=hidden, activation=activation, use_batchnorm=use_bn, dropout_rate=dropout,
        )
        hist = train_classifier(
            ga_ann, X_tr_s, y_tr, X_va_s, y_va,
            epochs=epochs_final,
            batch_size=ga_ann_chromosome.get("batch_size", 16),
            lr=ga_ann_chromosome.get("lr", 5e-3),
            weight_decay=ga_ann_chromosome.get("weight_decay", 1e-4),
            seed=seed,
        )
        models.ga_ann_model = ga_ann
        models.ga_ann_history = hist
    
    # ============================================================
    # 4. FIS Puro Sistema B (sin entrenamiento, solo reglas K-Means)
    # ============================================================
    k_terms_b = SYSTEM_CONFIGS["B"]["num_terms"]  # 5
    centers_b, sigmas_b = build_uniform_mfs(k_terms_b)
    ant_terms_b, rule_cls_b, rule_weights_b = generate_rules_with_weights(
        X_tr, y_tr, num_terms=k_terms_b, centers=centers_b,
        num_classes=num_classes, seed=seed,
    )
    
    fis_b = PureSugenoFIS(
        num_terms=k_terms_b, centers=centers_b, sigmas=sigmas_b,
        antecedent_terms=ant_terms_b, rule_classes=rule_cls_b,
        num_classes=num_classes,
    )
    models.fis_b = fis_b
    
    # ============================================================
    # 5. ANFIS sin GA Sistema B (entrenado con Adam, 30 épocas)
    # ============================================================
    anfis_b = build_anfis_system("B", X_tr, y_tr, num_classes=num_classes, seed=seed)
    hist_anfis = train_anfis(
        anfis_b, X_tr, y_tr, X_va, y_va,
        epochs=epochs_final, batch_size=32, lr=0.01, weight_decay=1e-4, seed=seed,
    )
    models.anfis_b = anfis_b
    models.anfis_history = hist_anfis
    
    # ============================================================
    # 6. GA+ANFIS Sistema B (reconstruido desde cromosoma GA)
    # ============================================================
    if ga_chromosome_b is not None:
        # Extraer parámetros decodificados y convertir a numpy arrays
        centers_ga = np.array(ga_chromosome_b["centers"], dtype=np.float32) if ga_chromosome_b["centers"] is not None else None
        sigmas_ga = np.array(ga_chromosome_b["sigmas"], dtype=np.float32) if ga_chromosome_b["sigmas"] is not None else None
        mask_ga = np.array(ga_chromosome_b["mask"], dtype=np.float32) if ga_chromosome_b["mask"] is not None else None
        hyper_ga = ga_chromosome_b["hyper"]
        
        # Guardar para auditoría de umbrales
        models.ga_centers = centers_ga
        models.ga_sigmas = sigmas_ga
        models.ga_mask = mask_ga
        models.ga_chromosome = ga_chromosome_b
        
        # Reconstruir modelo con máscara y premisas fijas
        ga_anfis_b = build_ga_anfis_model(
            num_terms=k_terms_b,
            ant_terms=ant_terms_b,
            rule_cls=rule_cls_b,
            centers=centers_ga,
            sigmas=sigmas_ga,
            mask=mask_ga,
            num_classes=num_classes,
            freeze_premises=True,
        )
        
        # Reentrenar consecuentes (30 épocas)
        hist_ga = train_anfis(
            ga_anfis_b, X_tr, y_tr, X_va, y_va,
            epochs=epochs_final,
            batch_size=hyper_ga["batch_size"],
            lr=hyper_ga["lr"],
            weight_decay=hyper_ga["weight_decay"],
            seed=seed,
        )
        models.ga_anfis_b = ga_anfis_b
        models.ga_anfis_history = hist_ga
    
    gc.collect()
    return models


def validate_fidelity(models: FoldModels, historical_metrics: Dict) -> bool:
    """Valida que los modelos reconstruidos reproducen métricas históricas.
    
    Args:
        models: FoldModels con modelos reconstruidos
        historical_metrics: Diccionario con métricas esperadas del CSV histórico
            Claves: 'rf_f1', 'mlp_f1', 'ga_ann_f1', 'fis_b_f1', 'anfis_b_f1', 'ga_anfis_b_f1',
                    'rf_acc', 'mlp_acc', 'ga_ann_acc', 'fis_b_acc', 'anfis_b_acc', 'ga_anfis_b_acc'
    
    Returns:
        True si todas las validaciones pasan
    """
    X_te = models.X_test
    y_te = models.y_test
    
    # Scaler para modelos que lo necesitan (RF, MLP, GA+ANN)
    scaler = MinMaxScaler().fit(models.X_train)
    
    # Random Forest
    rf_pred = _predict_sklearn(models.rf_model, scaler.transform(X_te))
    rf_f1 = f1_score(y_te, rf_pred, average="macro")
    rf_acc = accuracy_score(y_te, rf_pred)
    
    assert np.isclose(rf_f1, historical_metrics.get("rf_f1", rf_f1), atol=1e-3), \
        f"RF F1 mismatch: {rf_f1:.4f} vs {historical_metrics.get('rf_f1', 'N/A')}"
    assert np.isclose(rf_acc, historical_metrics.get("rf_acc", rf_acc), atol=1e-3), \
        f"RF Acc mismatch: {rf_acc:.4f} vs {historical_metrics.get('rf_acc', 'N/A')}"
    
    # MLP Base
    mlp_pred = _predict_torch(models.mlp_base, scaler.transform(X_te))
    mlp_f1 = f1_score(y_te, mlp_pred, average="macro")
    mlp_acc = accuracy_score(y_te, mlp_pred)
    assert np.isclose(mlp_f1, historical_metrics.get("mlp_f1", mlp_f1), atol=1e-3), \
        f"MLP F1 mismatch: {mlp_f1:.4f} vs {historical_metrics.get('mlp_f1', 'N/A')}"
    
    # GA+ANN
    if models.ga_ann_model is not None:
        ga_ann_pred = _predict_torch(models.ga_ann_model, scaler.transform(X_te))
        ga_ann_f1 = f1_score(y_te, ga_ann_pred, average="macro")
        ga_ann_acc = accuracy_score(y_te, ga_ann_pred)
        assert np.isclose(ga_ann_f1, historical_metrics.get("ga_ann_f1", ga_ann_f1), atol=1e-3), \
            f"GA+ANN F1 mismatch: {ga_ann_f1:.4f} vs {historical_metrics.get('ga_ann_f1', 'N/A')}"
    
    # FIS Puro B
    fis_pred = models.fis_b.predict(X_te)
    fis_f1 = f1_score(y_te, fis_pred, average="macro")
    fis_acc = accuracy_score(y_te, fis_pred)
    assert np.isclose(fis_f1, historical_metrics.get("fis_b_f1", fis_f1), atol=1e-3), \
        f"FIS B F1 mismatch: {fis_f1:.4f} vs {historical_metrics.get('fis_b_f1', 'N/A')}"
    
    # ANFIS sin GA B
    anfis_pred = _predict_torch(models.anfis_b, X_te)
    anfis_f1 = f1_score(y_te, anfis_pred, average="macro")
    anfis_acc = accuracy_score(y_te, anfis_pred)
    assert np.isclose(anfis_f1, historical_metrics.get("anfis_b_f1", anfis_f1), atol=1e-3), \
        f"ANFIS B F1 mismatch: {anfis_f1:.4f} vs {historical_metrics.get('anfis_b_f1', 'N/A')}"
    
    # GA+ANFIS B
    if models.ga_anfis_b is not None:
        ga_anfis_pred = _predict_torch(models.ga_anfis_b, X_te)
        ga_anfis_f1 = f1_score(y_te, ga_anfis_pred, average="macro")
        ga_anfis_acc = accuracy_score(y_te, ga_anfis_pred)
        assert np.isclose(ga_anfis_f1, historical_metrics.get("ga_anfis_b_f1", ga_anfis_f1), atol=1e-3), \
            f"GA+ANFIS B F1 mismatch: {ga_anfis_f1:.4f} vs {historical_metrics.get('ga_anfis_b_f1', 'N/A')}"
    
    return True


def load_ga_chromosomes_from_checkpoint(tag: str = "final_standard") -> Dict:
    """Carga cromosomas GA persistidos desde checkpoint JSON.
    
    Prioriza final_best_chromosomes.json para datos completos (centers, sigmas, mask)
    y usa final_runs_{tag}.json para metadatos de runs.
    
    Args:
        tag: Etiqueta del checkpoint (ej. "final_standard", "full")
    
    Returns:
        Diccionario con cromosomas decodificados por (fold, seed, system)
    """
    chromosomes = {}
    
    # 1. Cargar final_best_chromosomes.json para datos completos del cromosoma
    best_path = RESULTS_DIR / "final_best_chromosomes.json"
    if best_path.exists():
        with open(best_path, "r") as f:
            best_data = json.load(f)
        
        if isinstance(best_data, dict):
            for model_key, info in best_data.items():
                if not isinstance(info, dict):
                    continue
                mk = info.get("model_key", "")
                family = mk.split(" ")[0] if " " in mk else mk
                if family in {"GA+ANFIS", "GA+FIS", "GA+ANN"}:
                    fold = info.get("fold", 1)
                    seed = info.get("seed", 10)
                    system = "B"
                    if "(" in mk and ")" in mk:
                        system = mk.split("(")[1].split(")")[0]
                    key = (fold, seed, system)
                    
                    decoded = info.get("decoded_hyperparameters", {})
                    if not isinstance(decoded, dict):
                        decoded = {}
                    chromosomes[key] = {
                        "hyper": {
                            "lr": decoded.get("learning_rate", decoded.get("lr", 0.01)),
                            "batch_size": decoded.get("batch_size", 32),
                            "weight_decay": decoded.get("weight_decay", 1e-4),
                        },
                        "centers": info.get("centers"),
                        "sigmas": info.get("sigmas"),
                        "mask": info.get("mask"),
                        "hidden": decoded.get("units"),
                        "activation": decoded.get("activation"),
                        "batchnorm": decoded.get("use_batchnorm"),
                        "dropout": decoded.get("dropout_rate"),
                    }
    
    # 2. Cargar final_runs_{tag}.json para metadatos adicionales y runs que no estén en best
    runs_path = RESULTS_DIR / f"final_runs_{tag}.json"
    if runs_path.exists():
        with open(runs_path, "r") as f:
            runs_data = json.load(f)
        
        if isinstance(runs_data, dict) and "runs" in runs_data:
            runs = runs_data["runs"]
            for run in runs:
                family = run.get("family")
                if family in {"GA+ANFIS", "GA+FIS", "GA+ANN"}:
                    fold = run["fold"]
                    seed = run["seed"]
                    system = run.get("system")
                    if system is None:
                        system = "ANN" if family == "GA+ANN" else "B"
                    key = (fold, seed, system)
                    
                    # Solo agregar si no existe ya (preferir best_chromosomes)
                    if key not in chromosomes:
                        run_key = run.get("run_key", "")
                        chromosomes[key] = {
                            "hyper": {
                                "lr": run.get("best_lr", 0.01),
                                "batch_size": run.get("best_batch_size", 32),
                                "weight_decay": run.get("best_weight_decay", 1e-4),
                            },
                            "centers": run.get("centers"),
                            "sigmas": run.get("sigmas"),
                            "mask": run.get("mask"),
                            "hidden": None,
                            "activation": None,
                            "batchnorm": None,
                            "dropout": None,
                        }
    
    return chromosomes


def compute_permutation_importance(
    model,
    X: np.ndarray,
    y: np.ndarray,
    n_repeats: int = 20,
    seed: int = SEED,
    predict_fn: Optional[Callable] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calcula Permutation Importance como caída en Macro F1.
    
    Args:
        model: Modelo a evaluar
        X: Datos de prueba (n_samples, n_features)
        y: Etiquetas verdaderas
        n_repeats: Número de permutaciones por feature
        seed: Semilla base
        predict_fn: Función de predicción personalizada (modelo, X) -> y_pred
    
    Returns:
        (mean_importance, std_importance) arrays de shape (n_features,)
    """
    if predict_fn is None:
        if hasattr(model, "predict"):
            predict_fn = lambda m, X: m.predict(X)
        else:
            predict_fn = _predict_torch
    
    rng = np.random.default_rng(seed)
    n_features = X.shape[1]
    
    # Baseline
    y_pred_base = predict_fn(model, X)
    base_f1 = f1_score(y, y_pred_base, average="macro")
    
    importances = np.zeros((n_repeats, n_features))
    
    for feat_idx in range(n_features):
        for rep in range(n_repeats):
            X_perm = X.copy()
            X_perm[:, feat_idx] = rng.permutation(X_perm[:, feat_idx])
            y_pred_perm = predict_fn(model, X_perm)
            perm_f1 = f1_score(y, y_pred_perm, average="macro")
            importances[rep, feat_idx] = base_f1 - perm_f1
    
    return importances.mean(axis=0), importances.std(axis=0)


def build_master_summary_table(
    runs_df: pd.DataFrame,
    tag: str = "final_standard",
) -> pd.DataFrame:
    """Genera/actualiza tabla maestra con Accuracy y columnas normalizadas.
    
    Conserva todas las columnas existentes y añade/actualiza:
    - accuracy_test, accuracy_mean, accuracy_std
    - Reglas_Activas, Reduccion_Reglas_%, Parametros
    - uncovered_classes, Tiempo_Inferencia_ms, Memoria_MB
    - Mejor_Semilla (best_f1_seed)
    
    Args:
        runs_df: DataFrame con resultados por fold/semilla (final_kfold_results_by_fold.csv)
        tag: Etiqueta para identificación
    
    Returns:
        DataFrame resumen actualizado (equivalente a final_summary_mean_std.csv)
    """
    from src.final_experiments import build_summary
    
    # Usar build_summary existente y enriquecer
    summary = build_summary(runs_df)
    
    # Asegurar columnas de Accuracy explícitas
    if "accuracy_test" in runs_df.columns:
        # Ya está en build_summary como test_accuracy_mean/std
        pass
    
    # Calcular Reduccion_Reglas_% donde falte
    if "rule_reduction_pct" not in summary.columns and "rule_retention_pct" in summary.columns:
        summary["rule_reduction_pct"] = 100.0 - summary["rule_retention_pct"]
    
    # Renombrar para tabla maestra legible
    rename_map = {
        "test_accuracy_mean": "Accuracy_mean",
        "test_accuracy_std": "Accuracy_std",
        "test_macro_f1_mean": "Macro_F1_mean",
        "test_macro_f1_std": "Macro_F1_std",
        "active_rules_mean": "Reglas_Activas_mean",
        "active_rules_std": "Reglas_Activas_std",
        "rule_reduction_pct_mean": "Reduccion_Reglas_%_mean",
        "rule_reduction_pct_std": "Reduccion_Reglas_%_std",
        "trainable_params_mean": "Parametros_mean",
        "trainable_params_std": "Parametros_std",
        "uncovered_classes_mean": "uncovered_classes",
        "inference_ms_per_sample_mean": "Tiempo_Inferencia_ms_mean",
        "inference_ms_per_sample_std": "Tiempo_Inferencia_ms_std",
        "memory_mb_mean": "Memoria_MB_mean",
        "memory_mb_std": "Memoria_MB_std",
        "best_f1_seed": "Mejor_Semilla",
    }
    summary = summary.rename(columns=rename_map)
    
    # Guardar tabla maestra actualizada
    master_path = RESULTS_DIR / f"final_master_summary_{tag}.csv"
    summary.to_csv(master_path, index=False)
    
    # También actualizar final_summary_mean_std.csv si es tag principal
    if tag in {"final_standard", "full"}:
        summary.to_csv(RESULTS_DIR / "final_summary_mean_std.csv", index=False)
    
    return summary


def extract_confused_pairs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    le,
    min_count: int = 1,
) -> pd.DataFrame:
    """Extrae pares confundidos (off-diagonal) de matriz de confusión."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(le.classes_)))
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] >= min_count:
                real_crop = le.classes_[i]
                pred_crop = le.classes_[j]
                count = cm[i, j]
                # Diagnóstico agronómico simple: solapamiento de rangos
                diagnosis = _agronomic_diagnosis(real_crop, pred_crop)
                pairs.append({
                    "Cultivo_Real": real_crop,
                    "Cultivo_Predicho": pred_crop,
                    "Conteo_Fallas": count,
                    "Diagnostico_Agronomico": diagnosis,
                })
    return pd.DataFrame(pairs).sort_values("Conteo_Fallas", ascending=False)


def _agronomic_diagnosis(crop1: str, crop2: str) -> str:
    """Diagnóstico agronómico básico basado en similitud de nombres/grupos."""
    legumes = {"blackgram", "chickpea", "kidneybeans", "lentil", "mothbeans", "mungbean", "pigeonpeas"}
    cereals = {"maize", "rice", "wheat"}
    fibers = {"cotton", "jute"}
    fruits = {"apple", "banana", "grapes", "mango", "muskmelon", "orange", "papaya", "pomegranate", "watermelon"}
    vegetables = {"coconut", "coffee"}
    
    groups = []
    for name, group in [("leguminosas", legumes), ("cereales", cereals), 
                         ("fibras", fibers), ("frutas", fruits), ("otros", vegetables)]:
        if crop1 in group and crop2 in group:
            groups.append(name)
    
    if groups:
        return f"Mismo grupo agronómico: {', '.join(groups)} (rangos edafoclimáticos solapados)"
    return "Grupos diferentes; revisar solapamiento de variables específicas"


def compute_thresholds_physical(
    centers: np.ndarray,
    sigmas: np.ndarray,
    feature_names: List[str] = FEATURE_COLS,
    labels: List[str] = SYSTEM_LABELS_B,
) -> pd.DataFrame:
    """Calcula umbrales físicos: centros, intervalos μ≥0.5 y puntos de corte x*.
    
    Args:
        centers: Array (7, K) con centros en unidades físicas
        sigmas: Array (7, K) con sigmas en unidades físicas
        feature_names: Nombres de las 7 variables
        labels: Etiquetas lingüísticas (ordenadas por centro)
    
    Returns:
        DataFrame con columnas: feature, label, center, sigma, x_inf_05, x_sup_05,
                                x_star_next (punto de corte con siguiente etiqueta)
    """
    u_min, u_max = get_universe_bounds()
    rows = []
    
    for feat_idx, feat_name in enumerate(feature_names):
        K = centers.shape[1]
        # Ordenar por centro para etiquetado lingüístico consistente
        order = np.argsort(centers[feat_idx])
        c_sorted = centers[feat_idx, order]
        s_sorted = sigmas[feat_idx, order]
        labels_sorted = [labels[i] for i in order]
        
        for k in range(K):
            c_k = c_sorted[k]
            s_k = s_sorted[k]
            label = labels_sorted[k]
            
            # Intervalo μ ≥ 0.5  (1.1774 = sqrt(2*ln(2)))
            half_width = 1.1774 * s_k
            x_inf = max(u_min[feat_idx], c_k - half_width)
            x_sup = min(u_max[feat_idx], c_k + half_width)
            
            # Punto de corte con siguiente etiqueta
            x_star = np.nan
            if k < K - 1:
                c_next = c_sorted[k + 1]
                s_next = s_sorted[k + 1]
                # Resolver intersección analítica de dos Gaussianas
                # (x - c1)^2 / (2*s1^2) = (x - c2)^2 / (2*s2^2)
                a = 1.0 / (s_k ** 2) - 1.0 / (s_next ** 2)
                b = -2.0 * c_k / (s_k ** 2) + 2.0 * c_next / (s_next ** 2)
                c = c_k ** 2 / (s_k ** 2) - c_next ** 2 / (s_next ** 2)
                
                if abs(a) < 1e-10:  # Mismos sigma -> punto medio
                    x_star = (c_k + c_next) / 2.0
                else:
                    disc = b ** 2 - 4 * a * c
                    if disc >= 0:
                        x1 = (-b + np.sqrt(disc)) / (2 * a)
                        x2 = (-b - np.sqrt(disc)) / (2 * a)
                        # Elegir raíz entre c_k y c_next
                        candidates = [x for x in [x1, x2] if c_k <= x <= c_next]
                        x_star = candidates[0] if candidates else (c_k + c_next) / 2.0
                    else:
                        x_star = (c_k + c_next) / 2.0
            
            rows.append({
                "feature": feat_name,
                "label": label,
                "center": round(float(c_k), 4),
                "sigma": round(float(s_k), 4),
                "x_inf_05": round(float(x_inf), 4),
                "x_sup_05": round(float(x_sup), 4),
                "x_star_next": round(float(x_star), 4) if not np.isnan(x_star) else np.nan,
            })
    
    return pd.DataFrame(rows)


def compute_false_alarms(
    cm: np.ndarray,
) -> pd.DataFrame:
    """Calcula métricas de falsas alarmas por cultivo desde matriz de confusión."""
    n_classes = cm.shape[0]
    rows = []
    total = cm.sum()
    
    for c in range(n_classes):
        TP = cm[c, c]
        FN = cm[c, :].sum() - TP
        FP = cm[:, c].sum() - TP
        TN = total - TP - FN - FP
        
        FPR = FP / (FP + TN) if (FP + TN) > 0 else 0.0
        Precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        Recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        
        rows.append({
            "cultivo_idx": c,
            "TP": int(TP),
            "FN": int(FN),
            "FP": int(FP),
            "FPR_pct": round(100.0 * FPR, 2),
            "Precision": round(Precision, 4),
            "Recall": round(Recall, 4),
        })
    
    df = pd.DataFrame(rows).sort_values("FP", ascending=False)
    return df


def audit_inference_cases(
    models: FoldModels,
    case_indices: List[int] = None,
) -> List[Dict]:
    """Audita casos específicos de inferencia en Test.
    
    Args:
        models: FoldModels con modelos cargados
        case_indices: Índices de casos a auditar (None = auto-seleccionar 2 casos)
    
    Returns:
        Lista de diccionarios con detalles de inferencia por modelo
    """
    X_te = models.X_test
    y_te = models.y_test
    le = models.le
    
    if case_indices is None:
        # Buscar 1 caso de alta confianza y 1 frontera en GA+ANFIS B
        ga_anfis = models.ga_anfis_b
        if ga_anfis is None:
            return []
        
        ga_anfis.eval()
        with torch.no_grad():
            logits = ga_anfis(torch.from_numpy(X_te.astype(np.float32)))
            probs = torch.softmax(logits, dim=1).numpy()
            preds = probs.argmax(axis=1)
            confidences = probs.max(axis=1)
            margins = np.sort(probs, axis=1)[:, -1] - np.sort(probs, axis=1)[:, -2]
        
        # Alta confianza: acierto con máxima confianza
        correct = preds == y_te
        high_conf_idx = np.where(correct)[0][np.argmax(confidences[correct])]
        
        # Frontera: acierto con margen mínimo
        frontier_idx = np.where(correct)[0][np.argmin(margins[correct])]
        
        case_indices = [int(high_conf_idx), int(frontier_idx)]
    
    audits = []
    for idx in case_indices:
        x = X_te[idx:idx+1]
        y_true = y_te[idx]
        crop_true = le.classes_[y_true]
        
        case_audit = {
            "sample_idx": idx,
            "true_crop": crop_true,
            "features": dict(zip(FEATURE_COLS, x[0])),
        }
        
        # FIS B
        fis_scores = models.fis_b.predict_scores(x)
        fis_pred = le.classes_[fis_scores.argmax()]
        case_audit["fis_b"] = {
            "prediction": fis_pred,
            "correct": fis_pred == crop_true,
            "top5_scores": dict(zip(le.classes_[np.argsort(fis_scores[0])[-5:][::-1]], 
                                    np.sort(fis_scores[0])[-5:][::-1])),
        }
        
        # ANFIS sin GA B
        anfis_scores = _predict_torch(models.anfis_b, x)
        anfis_logits = models.anfis_b(torch.from_numpy(x.astype(np.float32)))
        anfis_probs = torch.softmax(anfis_logits, dim=1).detach().numpy()
        anfis_pred = le.classes_[anfis_scores[0]]
        case_audit["anfis_b"] = {
            "prediction": anfis_pred,
            "correct": anfis_pred == crop_true,
            "confidence": float(anfis_probs[0].max()),
            "margin": float(np.sort(anfis_probs[0])[-1] - np.sort(anfis_probs[0])[-2]),
        }
        
        # GA+ANFIS B
        if models.ga_anfis_b is not None:
            ga_scores = _predict_torch(models.ga_anfis_b, x)
            ga_logits = models.ga_anfis_b(torch.from_numpy(x.astype(np.float32)))
            ga_probs = torch.softmax(ga_logits, dim=1).detach().numpy()
            ga_pred = le.classes_[ga_scores[0]]
            case_audit["ga_anfis_b"] = {
                "prediction": ga_pred,
                "correct": ga_pred == crop_true,
                "confidence": float(ga_probs[0].max()),
                "margin": float(np.sort(ga_probs[0])[-1] - np.sort(ga_probs[0])[-2]),
            }
        
        audits.append(case_audit)
    
    return audits


# ============================================================
# Funciones de graficación para figuras individuales por cultivo
# ============================================================

def save_crop_performance_figure(
    crop_name: str,
    models: FoldModels,
    output_dir: Path,
) -> None:
    """Guarda figura individual: desempeño por cultivo entre 3 modelos difusos."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    X_te = models.X_test
    y_te = models.y_test
    le = models.le
    crop_idx = list(le.classes_).index(crop_name)
    mask_crop = y_te == crop_idx
    
    if not mask_crop.any():
        return
    
    X_crop = X_te[mask_crop]
    y_crop = y_te[mask_crop]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f"Desempeño y Perfil Físico — {crop_name}", fontsize=14, fontweight="bold")
    
    # 1. Aciertos/Fallas por modelo
    ax = axes[0, 0]
    model_names = ["FIS Puro B", "ANFIS sin GA B", "GA+ANFIS B"]
    preds_dict = {
        "FIS Puro B": models.fis_b.predict(X_crop),
        "ANFIS sin GA B": _predict_torch(models.anfis_b, X_crop),
    }
    if models.ga_anfis_b is not None:
        preds_dict["GA+ANFIS B"] = _predict_torch(models.ga_anfis_b, X_crop)
    
    for i, (name, preds) in enumerate(preds_dict.items()):
        correct = (preds == y_crop).sum()
        total = len(y_crop)
        ax.bar(i, correct, color=GRUVBOX_CYCLE[i], alpha=0.8, label=f"{name}: {correct}/{total}")
        ax.bar(i, total - correct, bottom=correct, color=GRUVBOX["gray"], alpha=0.5)
    
    ax.set_xticks(range(len(preds_dict)))
    ax.set_xticklabels(list(preds_dict.keys()), rotation=15, ha="right")
    ax.set_ylabel("Muestras (20 por fold)")
    ax.set_title("Aciertos (color) vs Fallas (gris)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")
    
    # 2. Reglas activas asignadas a este cultivo
    ax = axes[0, 1]
    if models.ga_anfis_b is not None and models.ga_mask is not None:
        ant_terms = models.ga_anfis_b.antecedent_terms.cpu().numpy()
        rule_cls = models.ga_anfis_b.rule_classes.cpu().numpy()
        mask = models.ga_mask > 0.5
        active_rules_crop = np.where((rule_cls == crop_idx) & mask)[0]
        ax.barh(range(len(active_rules_crop)), [1]*len(active_rules_crop), color=GRUVBOX["blue"])
        ax.set_yticks(range(len(active_rules_crop)))
        ax.set_yticklabels([f"Regla {r}" for r in active_rules_crop], fontsize=7)
        ax.set_title(f"Reglas activas para {crop_name} ({len(active_rules_crop)})")
    else:
        ax.text(0.5, 0.5, "Sin datos de reglas GA", ha="center", va="center", transform=ax.transAxes)
    ax.grid(True, alpha=0.3, axis="x")
    
    # 3. Distribución física de variables para aciertos vs fallas (GA+ANFIS)
    ax = axes[1, 0]
    if models.ga_anfis_b is not None:
        ga_preds = _predict_torch(models.ga_anfis_b, X_crop)
        correct_mask = ga_preds == y_crop
        
        # Mostrar 3 variables más importantes
        important_vars = ["P", "N", "humidity", "rainfall"][:3]
        for j, var in enumerate(important_vars):
            feat_idx = FEATURE_COLS.index(var)
            vals_correct = X_crop[correct_mask, feat_idx]
            vals_wrong = X_crop[~correct_mask, feat_idx]
            
            if len(vals_correct) > 0:
                ax.hist(vals_correct, bins=10, alpha=0.5, label=f"{var} aciertos", density=True)
            if len(vals_wrong) > 0:
                ax.hist(vals_wrong, bins=10, alpha=0.5, label=f"{var} fallas", density=True, histtype="step", linewidth=2)
        
        ax.set_xlabel("Valor físico")
        ax.set_ylabel("Densidad")
        ax.set_title("Distribución física: aciertos vs fallas (GA+ANFIS B)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    
    # 4. Perfil de variables físicas (promedio ± std)
    ax = axes[1, 1]
    means = X_crop.mean(axis=0)
    stds = X_crop.std(axis=0)
    colors = [GRUVBOX_CYCLE[i % len(GRUVBOX_CYCLE)] for i in range(7)]
    ax.barh(range(7), means[::-1], xerr=stds[::-1], color=colors[::-1], alpha=0.7, capsize=3)
    ax.set_yticks(range(7))
    ax.set_yticklabels([FEATURE_ES[f] for f in FEATURE_COLS[::-1]], fontsize=8)
    ax.set_xlabel("Valor físico promedio ± DE")
    ax.set_title(f"Perfil edafoclimático medio de {crop_name} en Test")
    ax.grid(True, alpha=0.3, axis="x")
    
    fig.tight_layout()
    fig.savefig(output_dir / f"desempeno_y_perfil_{crop_name}.png", dpi=300, facecolor="white")
    plt.close(fig)


def save_crop_rules_thresholds_figure(
    crop_name: str,
    models: FoldModels,
    output_dir: Path,
) -> None:
    """Guarda figura individual: reglas activas y umbrales físicos por cultivo."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if models.ga_anfis_b is None or models.ga_centers is None:
        return
    
    le = models.le
    crop_idx = list(le.classes_).index(crop_name)
    
    # Extraer reglas activas de este cultivo
    ant_terms = models.ga_anfis_b.antecedent_terms.cpu().numpy()
    rule_cls = models.ga_anfis_b.rule_classes.cpu().numpy()
    
    # Obtener máscara de reglas activas (desde ga_mask si existe, sino inferir)
    if models.ga_mask is not None:
        mask = models.ga_mask > 0.5
    else:
        # Inferir máscara: todas las reglas activas (aproximación)
        mask = np.ones(len(rule_cls), dtype=bool)
    
    crop_rules = np.where((rule_cls == crop_idx) & mask)[0]
    
    if len(crop_rules) == 0:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Reglas Activas y Umbrales — {crop_name} ({len(crop_rules)} reglas)", fontsize=14, fontweight="bold")
    
    # 1. Heatmap de antecedentes (reglas x variables)
    ax = axes[0, 0]
    antecedent_matrix = ant_terms[crop_rules]  # (n_rules, 7)
    im = ax.imshow(antecedent_matrix, aspect="auto", cmap="viridis", vmin=0, vmax=4)
    ax.set_xticks(range(7))
    ax.set_xticklabels([FEATURE_ES[f] for f in FEATURE_COLS], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(crop_rules)))
    ax.set_yticklabels([f"R{rule}" for rule in crop_rules], fontsize=7)
    ax.set_title("Términos lingüísticos por regla (0=Muy Bajo ... 4=Muy Alto)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    # 2. MFs optimizadas para este cultivo (variables top)
    ax = axes[0, 1]
    top_vars = ["P", "N", "humidity", "rainfall"]
    for var in top_vars:
        feat_idx = FEATURE_COLS.index(var)
        u_min, u_max = UNIVERSES[var]
        xs = np.linspace(u_min, u_max, 300)
        
        for term_idx in range(5):
            c = models.ga_centers[feat_idx, term_idx]
            s = models.ga_sigmas[feat_idx, term_idx]
            mu = np.exp(-0.5 * ((xs - c) / s) ** 2)
            color = GRUVBOX_CYCLE[term_idx]
            ax.plot(xs, mu, "-", color=color, linewidth=1.5, alpha=0.7,
                    label=SYSTEM_LABELS_B[term_idx] if var == top_vars[0] else "")
        
        ax.axvline(models.X_test[models.y_test == crop_idx, feat_idx].mean(), 
                   color="red", linestyle="--", linewidth=1, alpha=0.5)
    
    ax.set_xlabel("Valor físico")
    ax.set_ylabel("Membresía μ(x)")
    ax.set_title("MFs optimizadas GA (variables top) + media Test (rojo)")
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    
    # 3. Intervalos μ≥0.5 y puntos de corte
    ax = axes[1, 0]
    thresholds_df = compute_thresholds_physical(models.ga_centers, models.ga_sigmas)
    
    for feat_idx, var in enumerate(FEATURE_COLS):
        var_data = thresholds_df[thresholds_df["feature"] == var]
        y_pos = feat_idx
        u_min, u_max = UNIVERSES[var]
        
        for _, row in var_data.iterrows():
            # Intervalo μ≥0.5
            ax.plot([row["x_inf_05"], row["x_sup_05"]], [y_pos, y_pos], 
                    color=GRUVBOX_CYCLE[SYSTEM_LABELS_B.index(row["label"])],
                    linewidth=8, alpha=0.5, solid_capstyle="butt")
            # Centro
            ax.plot(row["center"], y_pos, "o", color=GRUVBOX_CYCLE[SYSTEM_LABELS_B.index(row["label"])], markersize=6)
            # Punto de corte
            if not np.isnan(row["x_star_next"]):
                ax.plot(row["x_star_next"], y_pos, "|", color="black", markersize=10, markeredgewidth=2)
    
    ax.set_yticks(range(7))
    ax.set_yticklabels([FEATURE_ES[f] for f in FEATURE_COLS], fontsize=8)
    ax.set_xlabel("Valor físico (kg/ha, °C, %, pH, mm)")
    ax.set_title("Intervalos μ≥0.5 (barras), centros (●) y cortes x* (|) — GA+ANFIS B")
    ax.grid(True, alpha=0.3, axis="x")
    
    # 4. Tabla de reglas legibles
    ax = axes[1, 1]
    ax.axis("off")
    
    # Generar texto de reglas
    rule_texts = []
    for rule_idx in crop_rules:
        terms = ant_terms[rule_idx]
        conditions = []
        for feat_idx, term_idx in enumerate(terms):
            if term_idx >= 0:
                conditions.append(f"{FEATURE_ES[FEATURE_COLS[feat_idx]]} es {SYSTEM_LABELS_B[term_idx]}")
        rule_text = f"SI {' Y '.join(conditions)} ENTONCES {crop_name}"
        rule_texts.append(rule_text)
    
    table_text = "\n".join([f"{i+1}. {t}" for i, t in enumerate(rule_texts[:10])])
    if len(rule_texts) > 10:
        table_text += f"\n... y {len(rule_texts) - 10} reglas más"
    
    ax.text(0.05, 0.95, table_text, transform=ax.transAxes, fontsize=7,
            verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor=GRUVBOX["bg"], alpha=0.8))
    
    fig.tight_layout()
    fig.savefig(output_dir / f"reglas_y_umbrales_{crop_name}.png", dpi=300, facecolor="white")
    plt.close(fig)


def save_crop_confusion_figure(
    crop_name: str,
    models: FoldModels,
    output_dir: Path,
) -> None:
    """Guarda figura individual: matriz de confusión y falsas alarmas por cultivo."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    X_te = models.X_test
    y_te = models.y_test
    le = models.le
    crop_idx = list(le.classes_).index(crop_name)
    
    # Predicciones de los 3 modelos
    fis_pred = models.fis_b.predict(X_te)
    anfis_pred = _predict_torch(models.anfis_b, X_te)
    ga_pred = _predict_torch(models.ga_anfis_b, X_te) if models.ga_anfis_b is not None else None
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f"Confusión y Falsas Alarmas — {crop_name}", fontsize=14, fontweight="bold")
    
    # 1. FN: ¿Qué se predice cuando el real es este cultivo?
    ax = axes[0, 0]
    mask_true = y_te == crop_idx
    if mask_true.any():
        fis_fn = fis_pred[mask_true]
        anfis_fn = anfis_pred[mask_true]
        ga_fn = ga_pred[mask_true] if ga_pred is not None else None
        
        # Contar predicciones erróneas
        model_names = ["FIS B", "ANFIS B", "GA+ANFIS B"]
        for i, (name, preds) in enumerate([("FIS B", fis_fn), ("ANFIS B", anfis_fn), ("GA+ANFIS B", ga_fn)]):
            if preds is None:
                continue
            wrong = preds[preds != crop_idx]
            if len(wrong) > 0:
                unique, counts = np.unique(wrong, return_counts=True)
                for u, c in zip(unique, counts):
                    ax.barh(f"{name}: {le.classes_[u]}", c, color=GRUVBOX_CYCLE[i % len(GRUVBOX_CYCLE)], alpha=0.7)
    
    ax.set_xlabel("Conteo de fallas (FN)")
    ax.set_title(f"Falsos negativos: real={crop_name} → predicho")
    ax.grid(True, alpha=0.3, axis="x")
    
    # 2. FP: ¿Cuándo se predice este cultivo erróneamente?
    ax = axes[0, 1]
    model_names = ["FIS B", "ANFIS B", "GA+ANFIS B"]
    for i, (name, preds) in enumerate([("FIS B", fis_pred), ("ANFIS B", anfis_pred), ("GA+ANFIS B", ga_pred)]):
        if preds is None:
            continue
        wrong = preds[preds == crop_idx]
        true_wrong = y_te[preds == crop_idx]
        wrong = true_wrong[true_wrong != crop_idx]
        if len(wrong) > 0:
            unique, counts = np.unique(wrong, return_counts=True)
            for u, c in zip(unique, counts):
                ax.barh(f"{name}: real={le.classes_[u]}", c, color=GRUVBOX_CYCLE[i % len(GRUVBOX_CYCLE)], alpha=0.7)
    
    ax.set_xlabel("Conteo de falsas alarmas (FP)")
    ax.set_title(f"Falsas alarmas: predicho={crop_name} ← real")
    ax.grid(True, alpha=0.3, axis="x")
    
    # 3. Métricas FP/FN por modelo (barras agrupadas)
    ax = axes[1, 0]
    model_names = ["FIS B", "ANFIS B", "GA+ANFIS B"]
    fn_counts = []
    fp_counts = []
    
    for name, preds in [("FIS B", fis_pred), ("ANFIS B", anfis_pred), ("GA+ANFIS B", ga_pred)]:
        if preds is None:
            fn_counts.append(0)
            fp_counts.append(0)
            continue
        fn = ((y_te == crop_idx) & (preds != crop_idx)).sum()
        fp = ((y_te != crop_idx) & (preds == crop_idx)).sum()
        fn_counts.append(fn)
        fp_counts.append(fp)
    
    x = np.arange(len(model_names))
    width = 0.35
    ax.bar(x - width/2, fn_counts, width, label="FN (omisiones)", color=GRUVBOX["red"], alpha=0.8)
    ax.bar(x + width/2, fp_counts, width, label="FP (falsas alarmas)", color=GRUVBOX["orange"], alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.set_ylabel("Conteo")
    ax.set_title(f"FN vs FP por modelo para {crop_name}")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    
    # 4. Tasas FPR y Precision
    ax = axes[1, 1]
    fpr_vals = []
    prec_vals = []
    
    for name, preds in [("FIS B", fis_pred), ("ANFIS B", anfis_pred), ("GA+ANFIS B", ga_pred)]:
        if preds is None:
            fpr_vals.append(0)
            prec_vals.append(0)
            continue
        TP = ((y_te == crop_idx) & (preds == crop_idx)).sum()
        FP = ((y_te != crop_idx) & (preds == crop_idx)).sum()
        FN = ((y_te == crop_idx) & (preds != crop_idx)).sum()
        TN = ((y_te != crop_idx) & (preds != crop_idx)).sum()
        
        fpr = FP / (FP + TN) if (FP + TN) > 0 else 0
        prec = TP / (TP + FP) if (TP + FP) > 0 else 0
        fpr_vals.append(fpr * 100)
        prec_vals.append(prec * 100)
    
    x = np.arange(len(model_names))
    ax.bar(x - width/2, fpr_vals, width, label="FPR %", color=GRUVBOX["red"], alpha=0.8)
    ax.bar(x + width/2, prec_vals, width, label="Precision %", color=GRUVBOX["green"], alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.set_ylabel("Porcentaje")
    ax.set_title(f"FPR y Precision para {crop_name}")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    
    fig.tight_layout()
    fig.savefig(output_dir / f"confusion_y_falsas_alarmas_{crop_name}.png", dpi=300, facecolor="white")
    plt.close(fig)


# ============================================================
# Funciones de graficación unificadas (para libretas finales)
# ============================================================

def plot_unified_permutation_importance(
    results_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Figura unificada: Permutation Importance comparativo entre familias."""
    # results_df columnas: feature, model, importance_mean, importance_std
    fig, ax = plt.subplots(figsize=(12, 7))
    
    models = results_df["model"].unique()
    features = FEATURE_COLS
    n_models = len(models)
    n_features = len(features)
    
    x = np.arange(n_features)
    width = 0.8 / n_models
    
    for i, model in enumerate(models):
        model_data = results_df[results_df["model"] == model].set_index("feature").loc[features]
        means = model_data["importance_mean"].values
        stds = model_data["importance_std"].values
        color = GRUVBOX_CYCLE[i % len(GRUVBOX_CYCLE)]
        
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


def plot_unified_aciertos_por_cultivo(
    audit_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Figura unificada: Aciertos/Recall por cultivo entre 3 modelos difusos.
    
    audit_df columnas: crop, model, recall_mean, recall_std, n_rules_active
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    
    crops = audit_df["crop"].unique()
    models = ["FIS Puro B", "ANFIS sin GA B", "GA+ANFIS B"]
    n_crops = len(crops)
    n_models = len(models)
    
    x = np.arange(n_crops)
    width = 0.8 / n_models
    
    for i, model in enumerate(models):
        model_data = audit_df[audit_df["model"] == model].set_index("crop").loc[crops]
        means = model_data["recall_mean"].values
        stds = model_data["recall_std"].values
        color = GRUVBOX_CYCLE[i % len(GRUVBOX_CYCLE)]
        
        offset = (i - n_models/2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=2,
               color=color, alpha=0.8, label=model, edgecolor="white", linewidth=0.5)
    
    # Línea de referencia: Árbol de Decisión
    ax.axhline(0.9812, color=GRUVBOX["red"], linestyle="--", linewidth=1.5,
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


def plot_unified_thresholds_comparison(
    thresholds_dfs: Dict[str, pd.DataFrame],
    output_path: Path,
) -> None:
    """Figura unificada: Umbrales físicos comparativos (top 4 variables).
    
    thresholds_dfs: dict con claves "FIS Puro B", "ANFIS sin GA B", "GA+ANFIS B"
                    valores: DataFrame de compute_thresholds_physical
    """
    top_vars = ["P", "N", "humidity", "rainfall"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, var in enumerate(top_vars):
        ax = axes[idx]
        u_min, u_max = UNIVERSES[var]
        xs = np.linspace(u_min, u_max, 300)
        
        for model_name, df in thresholds_dfs.items():
            color_base = {"FIS Puro B": GRUVBOX["yellow"], 
                          "ANFIS sin GA B": GRUVBOX["orange"],
                          "GA+ANFIS B": GRUVBOX["purple"]}[model_name]
            
            var_data = df[df["feature"] == var].sort_values("center")
            
            for _, row in var_data.iterrows():
                term_idx = SYSTEM_LABELS_B.index(row["label"])
                c = row["center"]
                s = row["sigma"]
                mu = np.exp(-0.5 * ((xs - c) / s) ** 2)
                style = "--" if model_name == "FIS Puro B" else "-"
                alpha = 0.5 if model_name == "FIS Puro B" else 0.8
                lw = 1.5 if model_name == "FIS Puro B" else 2.0
                ax.plot(xs, mu, style, color=color_base, linewidth=lw, alpha=alpha,
                        label=f"{model_name}: {row['label']}" if var == top_vars[0] else "")
                
                # Punto de corte
                if not np.isnan(row["x_star_next"]):
                    ax.axvline(row["x_star_next"], color=color_base, 
                              linestyle=":", linewidth=1, alpha=0.6)
        
        ax.set_xlabel(f"{FEATURE_ES[var]} [{u_min:g}, {u_max:g}]")
        ax.set_ylabel("Membresía μ(x)")
        ax.set_title(f"{FEATURE_ES[var]}: MFs y cortes x*")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-0.05, 1.05)
    
    # Leyenda compartida
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    
    fig.suptitle("Umbrales lingüísticos físicos: Sin GA vs Con GA (Sistema B)", 
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_unified_confusion_matrix(
    cm: np.ndarray,
    le,
    output_path: Path,
    title: str = "Matriz de Confusión GA+ANFIS B (22×22)",
) -> None:
    """Figura unificada: Matriz de confusión 22×22."""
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


def plot_unified_false_alarms(
    false_alarm_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Figura unificada: Falsas alarmas por cultivo comparando 3 modelos.
    
    false_alarm_df columnas: crop, model, FP_mean, FP_std, FPR_mean, Precision_mean
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    crops = false_alarm_df["crop"].unique()
    models = ["FIS Puro B", "ANFIS sin GA B", "GA+ANFIS B"]
    n_crops = len(crops)
    n_models = len(models)
    
    x = np.arange(n_crops)
    width = 0.8 / n_models
    
    # FPR
    ax = axes[0]
    for i, model in enumerate(models):
        model_data = false_alarm_df[false_alarm_df["model"] == model].set_index("crop").loc[crops]
        means = model_data["FPR_mean"].values
        stds = model_data.get("FPR_std", pd.Series(0, index=crops)).values
        color = GRUVBOX_CYCLE[i % len(GRUVBOX_CYCLE)]
        
        offset = (i - n_models/2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=2,
               color=color, alpha=0.8, label=model, edgecolor="white", linewidth=0.5)
    
    ax.set_ylabel("Tasa Falsas Alarmas (FPR %)")
    ax.set_title("FPR por cultivo: FIS Puro B vs ANFIS sin GA B vs GA+ANFIS B")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3, axis="y")
    
    # Precision
    ax = axes[1]
    for i, model in enumerate(models):
        model_data = false_alarm_df[false_alarm_df["model"] == model].set_index("crop").loc[crops]
        means = model_data["Precision_mean"].values
        stds = model_data.get("Precision_std", pd.Series(0, index=crops)).values
        color = GRUVBOX_CYCLE[i % len(GRUVBOX_CYCLE)]
        
        offset = (i - n_models/2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=2,
               color=color, alpha=0.8, label=model, edgecolor="white", linewidth=0.5)
    
    ax.set_xticks(x)
    ax.set_xticklabels(crops, rotation=90, fontsize=7)
    ax.set_ylabel("Precisión por cultivo (%)")
    ax.set_title("Precision por cultivo")
    ax.grid(True, alpha=0.3, axis="y")
    
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    # Test básico de importación
    print("final_audit.py cargado correctamente")
    print(f"PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"RESULTS_DIR: {RESULTS_DIR}")
    print(f"FIGURES_DIR: {FIGURES_DIR}")
    print(f"CROP_FIGURES_DIR: {CROP_FIGURES_DIR}")