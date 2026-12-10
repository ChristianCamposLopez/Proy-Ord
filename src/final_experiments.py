"""Final block: stratified K-Fold, multi-seed and evolutionary experiments.

This module implements the four mandatory tasks of the final delivery:

1. Per-crop rule coverage: penalty in the GA fitness and optional repair.
2. Stratified K-Fold with an inner Train/Validation split and strict isolation
   of the outer test fold.
3. PyGAD optimisation for the three families: ANN, pure FIS and ANFIS A/B/C.
4. Multi-seed reports, a Pareto sweep and paired statistical tests.

Everything that learns from data sees only ``X_train`` (inner train) or
``X_val`` (inner validation).  ``X_test`` is evaluated once per run, after the
model has been selected and trained.  The checks in
:func:`assert_no_leakage` make that contract explicit.
"""

from __future__ import annotations

import gc
import json
import os
import pickle
import time
import tracemalloc
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pygad
import torch
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

from src.anfis_pytorch import ANFISNetwork, train_anfis
from src.coverage import (
    active_rules_per_class,
    repair_full_class_coverage,
    uncovered_classes,
)
from src.data_loader import (
    FEATURE_COLS,
    PROJECT_ROOT,
    FoldSplit,
    LabelEncoder,
    make_stratified_folds,
)
from src.fis_sugeno import (
    SYSTEM_CONFIGS,
    PureSugenoFIS,
    build_uniform_mfs,
    generate_rules_with_weights,
)
from src.ga_optimizer import (
    ChromosomeCodec,
    build_ga_anfis_model,
    repair_monotonic_centers,
)
from src.mlp_standalone import (
    FlexibleANN,
    CropMLP,
    count_parameters,
    predict_classifier,
    train_classifier,
)
from src.final_audit import (
    reconstruct_fold_models,
    validate_fidelity,
    _predict_torch,
    load_ga_chromosomes_from_checkpoint,
    build_master_summary_table,
)

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures" / "final"

ANN_UNITS_1 = [32, 64, 128, 256]
ANN_UNITS_2 = [16, 32, 64, 128]
ANN_UNITS_3 = [16, 32, 64]
ANN_ACTIVATIONS = ["relu", "leaky_relu", "gelu"]
ANN_DROPOUT_BOUNDS = (0.0, 0.4)
ANN_LR_BOUNDS = (-4.0, -2.0)  # log10(lr)

DEFAULT_WEIGHTS = (0.75, 0.15, 0.10)
DEFAULT_LAMBDA_COV = 5.0
PARETO_WEIGHTS = (
    (0.90, 0.05, 0.05),
    (0.75, 0.15, 0.10),
    (0.60, 0.25, 0.15),
    (0.50, 0.35, 0.15),
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExperimentConfig:
    """Budget and protocol of the final experiments.

    ``fast`` keeps the full K-Fold protocol but uses small evolutionary
    budgets so the notebook can be reproduced on a laptop.  ``full`` is the
    configuration requested for the final official run.
    """

    mode: str = "fast"
    n_splits: int = 5
    split_seed: int = 42
    seeds: Tuple[int, ...] = (10,)
    systems: Tuple[str, ...] = ("A", "B", "C")
    epochs_baseline: int = 30

    pop_ann: int = 8
    gen_ann: int = 8
    epochs_ann_fast: int = 4
    epochs_ann_final: int = 15

    pop_fis: int = 12
    gen_fis: int = 10

    pop_anfis: int = 6
    gen_anfis: int = 6
    epochs_anfis_fast: int = 2
    epochs_anfis_final: int = 10

    pop_pareto: int = 6
    gen_pareto: int = 5
    epochs_pareto_fast: int = 2
    epochs_pareto_final: int = 8
    pareto_fold: int = 1
    pareto_seed: int = 10
    pareto_weights: Tuple[Tuple[float, float, float], ...] = PARETO_WEIGHTS

    weights: Tuple[float, float, float] = DEFAULT_WEIGHTS
    lambda_cov: float = DEFAULT_LAMBDA_COV

    @classmethod
    def fast(cls) -> "ExperimentConfig":
        return cls()

    @classmethod
    def standard(cls) -> "ExperimentConfig":
        """Reproducible notebook budget: 5 folds, 1 seed, pop/gen = 15."""
        return cls(
            mode="standard",
            seeds=(10,),
            epochs_baseline=30,
            pop_ann=12,
            gen_ann=10,
            epochs_ann_fast=6,
            epochs_ann_final=30,
            pop_fis=15,
            gen_fis=15,
            pop_anfis=15,
            gen_anfis=15,
            epochs_anfis_fast=6,
            epochs_anfis_final=30,
            pop_pareto=8,
            gen_pareto=8,
            epochs_pareto_fast=4,
            epochs_pareto_final=20,
        )

    @classmethod
    def full(cls) -> "ExperimentConfig":
        return cls(
            mode="full",
            seeds=(10, 20, 30, 40, 50),
            epochs_baseline=30,
            pop_ann=30,
            gen_ann=50,
            epochs_ann_fast=10,
            epochs_ann_final=30,
            pop_fis=30,
            gen_fis=50,
            pop_anfis=30,
            gen_anfis=50,
            epochs_anfis_fast=6,
            epochs_anfis_final=30,
            pop_pareto=30,
            gen_pareto=50,
            epochs_pareto_fast=6,
            epochs_pareto_final=30,
        )

    def with_overrides(self, **overrides) -> "ExperimentConfig":
        clean = {k: v for k, v in overrides.items() if v is not None}
        return replace(self, **clean)


# ---------------------------------------------------------------------------
# Metrics and records
# ---------------------------------------------------------------------------


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 22,
) -> Dict[str, object]:
    """Return accuracy, macro/weighted F1 and per-class F1."""
    labels = np.arange(num_classes)
    per_class = f1_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "per_class_f1": [float(x) for x in per_class],
    }


def _measure_inference_and_memory(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    model_obj: object = None,
    n_repeats: int = 100,
) -> Tuple[float, float]:
    """Measure 100-pass inference latency (ms/sample) and RAM footprint (MB)."""
    predict_fn(X)  # warmup
    t0 = time.perf_counter()
    for _ in range(n_repeats):
        predict_fn(X)
    elapsed = time.perf_counter() - t0
    inf_ms = (elapsed * 1000.0) / max(1, n_repeats * len(X))

    static_bytes = 0
    if isinstance(model_obj, torch.nn.Module):
        for p in model_obj.parameters():
            static_bytes += int(p.numel()) * int(p.element_size())
        for b in model_obj.buffers():
            static_bytes += int(b.numel()) * int(b.element_size())
    elif isinstance(model_obj, PureSugenoFIS):
        for arr in (
            model_obj.centers,
            model_obj.sigmas,
            model_obj.antecedent_terms,
            model_obj.rule_classes,
            model_obj.consequents,
        ):
            static_bytes += int(np.asarray(arr).nbytes)
    elif model_obj is not None:
        try:
            static_bytes = len(pickle.dumps(model_obj))
        except Exception:
            static_bytes = 0

    tracemalloc.start()
    try:
        predict_fn(X)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    memory_mb = (static_bytes + peak_bytes) / (1024.0 * 1024.0)
    return float(inf_ms), float(memory_mb)


def _inference_time_ms(predict_fn: Callable[[np.ndarray], np.ndarray], X: np.ndarray) -> float:
    inf_ms, _ = _measure_inference_and_memory(predict_fn, X, n_repeats=100)
    return inf_ms


def _make_record(
    *,
    model_key: str,
    family: str,
    system: Optional[str],
    seed: int,
    fold: int,
    val_metrics: Dict[str, object],
    test_metrics: Dict[str, object],
    num_terms: Optional[int] = None,
    initial_rules: Optional[int] = None,
    active_rules: Optional[int] = None,
    trainable_params: Optional[int] = None,
    train_time_s: float = 0.0,
    inference_ms_per_sample: float = 0.0,
    memory_mb: float = 0.0,
    active_per_class: Optional[Sequence[int]] = None,
    extra: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Build one flat, JSON-serialisable result row."""
    reduction = 0.0
    retention = 100.0
    if initial_rules:
        retention = 100.0 * float(active_rules or 0) / float(initial_rules)
        reduction = 100.0 - retention

    record: Dict[str, object] = {
        "model_key": model_key,
        "family": family,
        "system": system,
        "seed": int(seed),
        "fold": int(fold),
        "num_terms": num_terms,
        "initial_rules": initial_rules,
        "active_rules": active_rules,
        "rule_retention_pct": round(retention, 2),
        "rule_reduction_pct": round(reduction, 2),
        "trainable_params": trainable_params,
        "val_accuracy": round(float(val_metrics["accuracy"]), 4),
        "val_macro_f1": round(float(val_metrics["macro_f1"]), 4),
        "val_weighted_f1": round(float(val_metrics["weighted_f1"]), 4),
        "test_accuracy": round(float(test_metrics["accuracy"]), 4),
        "test_macro_f1": round(float(test_metrics["macro_f1"]), 4),
        "test_weighted_f1": round(float(test_metrics["weighted_f1"]), 4),
        "test_per_class_f1": list(test_metrics["per_class_f1"]),
        "train_time_s": round(float(train_time_s), 4),
        "inference_ms_per_sample": round(float(inference_ms_per_sample), 6),
        "memory_mb": round(float(memory_mb), 4),
        "uncovered_classes": (
            None
            if active_per_class is None
            else int(np.count_nonzero(np.asarray(active_per_class) == 0))
        ),
        "active_per_class": None if active_per_class is None else [int(x) for x in active_per_class],
    }
    if extra:
        record.update(extra)
    return record


def _run_key(
    model_key: str,
    seed: int,
    fold: int,
    system: Optional[str] = None,
    weights: Optional[Tuple[float, float, float]] = None,
) -> str:
    parts = [model_key, f"seed={seed}", f"fold={fold}"]
    if system is not None:
        parts.append(f"sys={system}")
    if weights is not None:
        parts.append("w=" + "_".join(f"{w:.2f}" for w in weights))
    return "|".join(parts)


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def run_mlp_baseline(split: FoldSplit, seed: int, epochs: int = 30) -> Dict[str, object]:
    """Dense 64-32 MLP trained with the scaled inner Train/Validation split."""
    model = CropMLP(in_features=split.X_train_scaled.shape[1], num_classes=22)
    history = train_classifier(
        model,
        split.X_train_scaled,
        split.y_train,
        split.X_val_scaled,
        split.y_val,
        epochs=epochs,
        batch_size=32,
        lr=1e-3,
        weight_decay=1e-4,
        seed=seed,
    )
    val_pred = predict_classifier(model, split.X_val_scaled)
    test_pred = predict_classifier(model, split.X_test_scaled)
    inf_ms, mem_mb = _measure_inference_and_memory(
        lambda X: predict_classifier(model, X), split.X_test_scaled, model_obj=model
    )
    record = _make_record(
        model_key="MLP Base",
        family="MLP Base",
        system=None,
        seed=seed,
        fold=split.fold,
        val_metrics=evaluate_predictions(split.y_val, val_pred),
        test_metrics=evaluate_predictions(split.y_test, test_pred),
        trainable_params=count_parameters(model),
        train_time_s=history["train_time_s"],
        inference_ms_per_sample=inf_ms,
        memory_mb=mem_mb,
        extra={
            "train_losses": [round(float(x), 5) for x in history["train_losses"]],
            "val_losses": [round(float(x), 5) for x in history["val_losses"]],
            "val_f1s": [round(float(x), 5) for x in history["val_f1s"]],
        },
    )
    record["run_key"] = _run_key("MLP Base", seed, split.fold)
    return record


def run_decision_tree_baseline(
    split: FoldSplit,
    seed: int,
    max_leaf_nodes: int = 34,
) -> Dict[str, object]:
    """Decision tree with at most 34 leaves, the interpretability bound."""
    model = DecisionTreeClassifier(
        max_leaf_nodes=max_leaf_nodes, random_state=seed
    )
    t0 = time.perf_counter()
    model.fit(split.X_train, split.y_train)
    train_time = time.perf_counter() - t0

    val_pred = model.predict(split.X_val)
    test_pred = model.predict(split.X_test)
    n_leaves = int(model.get_n_leaves())
    inf_ms, mem_mb = _measure_inference_and_memory(
        model.predict, split.X_test, model_obj=model
    )
    record = _make_record(
        model_key=f"Decision Tree ({max_leaf_nodes} hojas)",
        family="Decision Tree",
        system=None,
        seed=seed,
        fold=split.fold,
        val_metrics=evaluate_predictions(split.y_val, val_pred),
        test_metrics=evaluate_predictions(split.y_test, test_pred),
        initial_rules=max_leaf_nodes,
        active_rules=n_leaves,
        trainable_params=n_leaves,
        train_time_s=train_time,
        inference_ms_per_sample=inf_ms,
        memory_mb=mem_mb,
    )
    record["tree_depth"] = int(model.get_depth())
    record["run_key"] = _run_key(f"Decision Tree ({max_leaf_nodes} hojas)", seed, split.fold)
    return record


def _prepare_rule_system(
    split: FoldSplit,
    system: str,
    seed: int,
) -> Dict[str, object]:
    """Build the K-Means rule base of one crop system on the inner Train set."""
    k_terms = SYSTEM_CONFIGS[system]["num_terms"]
    centers, sigmas = build_uniform_mfs(k_terms)
    ant_terms, rule_classes, rule_weights = generate_rules_with_weights(
        split.X_train,
        split.y_train,
        num_terms=k_terms,
        centers=centers,
        num_classes=22,
        seed=seed,
    )
    return {
        "num_terms": k_terms,
        "centers": centers,
        "sigmas": sigmas,
        "antecedent_terms": ant_terms,
        "rule_classes": rule_classes,
        "rule_weights": rule_weights,
        "num_rules": int(len(rule_classes)),
    }


def run_fis_baseline(
    split: FoldSplit,
    system: str,
    seed: int,
    rules: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Pure Sugeno FIS without gradient training or pruning."""
    rules = rules or _prepare_rule_system(split, system, seed)
    fis = PureSugenoFIS(
        num_terms=rules["num_terms"],
        centers=rules["centers"],
        sigmas=rules["sigmas"],
        antecedent_terms=rules["antecedent_terms"],
        rule_classes=rules["rule_classes"],
        num_classes=22,
    )
    val_pred = fis.predict(split.X_val)
    test_pred = fis.predict(split.X_test)
    structural_params = 14 * int(rules["num_terms"]) + int(rules["num_rules"]) * 22
    active = active_rules_per_class(
        np.ones(rules["num_rules"], dtype=int), rules["rule_classes"], 22
    )
    inf_ms, mem_mb = _measure_inference_and_memory(fis.predict, split.X_test, model_obj=fis)
    record = _make_record(
        model_key=f"FIS Puro ({system})",
        family="FIS Puro",
        system=system,
        seed=seed,
        fold=split.fold,
        val_metrics=evaluate_predictions(split.y_val, val_pred),
        test_metrics=evaluate_predictions(split.y_test, test_pred),
        num_terms=int(rules["num_terms"]),
        initial_rules=int(rules["num_rules"]),
        active_rules=int(rules["num_rules"]),
        trainable_params=int(structural_params),
        train_time_s=0.0,
        inference_ms_per_sample=inf_ms,
        memory_mb=mem_mb,
        active_per_class=active,
    )
    record["run_key"] = _run_key(f"FIS Puro ({system})", seed, split.fold, system)
    return record


def run_anfis_baseline(
    split: FoldSplit,
    system: str,
    seed: int,
    epochs: int = 30,
    rules: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """ANFIS trained with Adam but without evolutionary optimisation."""
    rules = rules or _prepare_rule_system(split, system, seed)
    model = ANFISNetwork(
        num_terms=rules["num_terms"],
        antecedent_terms=rules["antecedent_terms"],
        rule_classes=rules["rule_classes"],
        init_centers=rules["centers"],
        init_sigmas=rules["sigmas"],
        num_classes=22,
        order=1,
    )
    history = train_anfis(
        model,
        split.X_train,
        split.y_train,
        split.X_val,
        split.y_val,
        epochs=epochs,
        batch_size=32,
        lr=0.01,
        weight_decay=1e-4,
        seed=seed,
    )
    val_pred = _predict_torch(model, split.X_val)
    test_pred = _predict_torch(model, split.X_test)
    active = active_rules_per_class(
        np.ones(rules["num_rules"], dtype=int), rules["rule_classes"], 22
    )
    inf_ms, mem_mb = _measure_inference_and_memory(
        lambda X: _predict_torch(model, X), split.X_test, model_obj=model
    )
    record = _make_record(
        model_key=f"ANFIS sin GA ({system})",
        family="ANFIS sin GA",
        system=system,
        seed=seed,
        fold=split.fold,
        val_metrics=evaluate_predictions(split.y_val, val_pred),
        test_metrics=evaluate_predictions(split.y_test, test_pred),
        num_terms=int(rules["num_terms"]),
        initial_rules=int(rules["num_rules"]),
        active_rules=int(rules["num_rules"]),
        trainable_params=model.active_trainable_params(),
        train_time_s=history["train_time_s"],
        inference_ms_per_sample=inf_ms,
        memory_mb=mem_mb,
        active_per_class=active,
        extra={
            "train_losses": [round(float(x), 5) for x in history["train_losses"]],
            "val_losses": [round(float(x), 5) for x in history["val_losses"]],
            "val_f1s": [round(float(x), 5) for x in history["val_f1s"]],
        },
    )
    record["run_key"] = _run_key(f"ANFIS sin GA ({system})", seed, split.fold, system)
    return record


def _predict_torch(model: ANFISNetwork, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(np.asarray(X, dtype=np.float32)))
    return logits.argmax(dim=1).numpy()


# ---------------------------------------------------------------------------
# GA + ANN
# ---------------------------------------------------------------------------


def decode_ann_chromosome(solution: Sequence[float]) -> Dict[str, object]:
    """Decode the 8-gene ANN chromosome into a FlexibleANN configuration."""
    sol = np.asarray(solution, dtype=np.float64)
    n_layers = int(np.clip(np.round(sol[0]), 1, 3))
    units = [
        ANN_UNITS_1[int(np.clip(np.round(sol[1]), 0, len(ANN_UNITS_1) - 1))],
        ANN_UNITS_2[int(np.clip(np.round(sol[2]), 0, len(ANN_UNITS_2) - 1))],
        ANN_UNITS_3[int(np.clip(np.round(sol[3]), 0, len(ANN_UNITS_3) - 1))],
    ][:n_layers]
    activation = ANN_ACTIVATIONS[
        int(np.clip(np.round(sol[4]), 0, len(ANN_ACTIVATIONS) - 1))
    ]
    use_batchnorm = bool(int(np.clip(np.round(sol[5]), 0, 1)))
    dropout = float(np.clip(sol[6], *ANN_DROPOUT_BOUNDS))
    log_lr = float(np.clip(sol[7], *ANN_LR_BOUNDS))
    return {
        "units": tuple(units),
        "activation": activation,
        "use_batchnorm": use_batchnorm,
        "dropout_rate": dropout,
        "lr": 10.0**log_lr,
        "n_layers": n_layers,
    }


def _ann_gene_space() -> Tuple[List, List]:
    gene_space: List = [
        [1, 2, 3],
        ANN_UNITS_1,
        ANN_UNITS_2,
        ANN_UNITS_3,
        list(range(len(ANN_ACTIVATIONS))),
        [0, 1],
        {"low": ANN_DROPOUT_BOUNDS[0], "high": ANN_DROPOUT_BOUNDS[1]},
        {"low": ANN_LR_BOUNDS[0], "high": ANN_LR_BOUNDS[1]},
    ]
    gene_type = [int, int, int, int, int, int, float, float]
    return gene_space, gene_type


def _ann_initial_population(pop_size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pop = np.zeros((pop_size, 8), dtype=np.float64)
    pop[0] = [2, 1, 1, 0, 0, 0, 0.20, -3.0]  # 64-32 ReLU, dropout 0.2, lr 1e-3
    for i in range(1, pop_size):
        pop[i] = [
            rng.integers(1, 4),
            rng.integers(0, len(ANN_UNITS_1)),
            rng.integers(0, len(ANN_UNITS_2)),
            rng.integers(0, len(ANN_UNITS_3)),
            rng.integers(0, len(ANN_ACTIVATIONS)),
            rng.integers(0, 2),
            rng.uniform(*ANN_DROPOUT_BOUNDS),
            rng.uniform(*ANN_LR_BOUNDS),
        ]
    return pop


def run_ga_ann(
    split: FoldSplit,
    seed: int,
    pop_size: int,
    num_generations: int,
    epochs_fast: int,
    epochs_final: int,
) -> Dict[str, object]:
    """Evolve the FlexibleANN architecture and evaluate the winner on test."""
    gene_space, gene_type = _ann_gene_space()
    init_pop = _ann_initial_population(pop_size, seed)

    budget_model = FlexibleANN(
        units=(256, 128, 64), use_batchnorm=True, dropout_rate=0.0
    )
    param_budget = max(1, count_parameters(budget_model))

    cache: Dict[Tuple, Tuple[float, float, int]] = {}
    cache_stats = {"hits": 0, "misses": 0}
    best_hist: List[float] = []
    mean_hist: List[float] = []

    def fitness_func(ga_instance, solution, solution_idx) -> float:
        cfg = decode_ann_chromosome(solution)
        key = (
            cfg["units"],
            cfg["activation"],
            cfg["use_batchnorm"],
            round(cfg["dropout_rate"], 3),
            round(float(np.log10(cfg["lr"])), 4),
        )
        if key in cache:
            cache_stats["hits"] += 1
            return cache[key][0]
        cache_stats["misses"] += 1

        model = FlexibleANN(
            units=cfg["units"],
            activation=cfg["activation"],
            use_batchnorm=cfg["use_batchnorm"],
            dropout_rate=cfg["dropout_rate"],
        )
        history = train_classifier(
            model,
            split.X_train_scaled,
            split.y_train,
            split.X_val_scaled,
            split.y_val,
            epochs=epochs_fast,
            batch_size=32,
            lr=cfg["lr"],
            weight_decay=1e-4,
            seed=seed,
            drop_last=cfg["use_batchnorm"],
        )
        params = count_parameters(model)
        compactness = max(0.0, 1.0 - params / float(param_budget))
        fitness = 0.85 * history["val_f1_final"] + 0.15 * compactness
        cache[key] = (float(fitness), float(history["val_f1_final"]), int(params))
        del model
        return float(fitness)

    def on_generation(ga_instance: pygad.GA) -> None:
        fits = np.asarray(ga_instance.last_generation_fitness, dtype=np.float64)
        best_hist.append(float(fits.max()))
        mean_hist.append(float(fits.mean()))
        gc.collect()

    t_ga = time.perf_counter()
    ga = pygad.GA(
        num_generations=num_generations,
        num_parents_mating=max(2, pop_size // 2),
        fitness_func=fitness_func,
        initial_population=init_pop,
        gene_type=gene_type,
        gene_space=gene_space,
        parent_selection_type="tournament",
        K_tournament=3,
        keep_elitism=1,
        crossover_type="uniform",
        mutation_type="adaptive",
        mutation_percent_genes=[25, 5],
        mutation_by_replacement=True,
        on_generation=on_generation,
        random_seed=seed,
        suppress_warnings=True,
    )
    ga.run()
    ga_time = time.perf_counter() - t_ga

    best_solution, best_fitness, _ = ga.best_solution()
    best_cfg = decode_ann_chromosome(best_solution)
    final_model = FlexibleANN(
        units=best_cfg["units"],
        activation=best_cfg["activation"],
        use_batchnorm=best_cfg["use_batchnorm"],
        dropout_rate=best_cfg["dropout_rate"],
    )
    final_history = train_classifier(
        final_model,
        split.X_train_scaled,
        split.y_train,
        split.X_val_scaled,
        split.y_val,
        epochs=epochs_final,
        batch_size=32,
        lr=best_cfg["lr"],
        weight_decay=1e-4,
        seed=seed,
        drop_last=best_cfg["use_batchnorm"],
    )
    val_pred = predict_classifier(final_model, split.X_val_scaled)
    test_pred = predict_classifier(final_model, split.X_test_scaled)
    inf_ms, mem_mb = _measure_inference_and_memory(
        lambda X: predict_classifier(final_model, X), split.X_test_scaled, model_obj=final_model
    )
    total_evals = cache_stats["hits"] + cache_stats["misses"]
    cache_hit_rate = round(100.0 * cache_stats["hits"] / max(1, total_evals), 2)

    record = _make_record(
        model_key="GA+ANN",
        family="GA+ANN",
        system=None,
        seed=seed,
        fold=split.fold,
        val_metrics=evaluate_predictions(split.y_val, val_pred),
        test_metrics=evaluate_predictions(split.y_test, test_pred),
        trainable_params=count_parameters(final_model),
        train_time_s=ga_time + final_history["train_time_s"],
        inference_ms_per_sample=inf_ms,
        memory_mb=mem_mb,
        extra={
            "units": "x".join(str(u) for u in best_cfg["units"]),
            "activation": best_cfg["activation"],
            "use_batchnorm": int(best_cfg["use_batchnorm"]),
            "dropout_rate": round(float(best_cfg["dropout_rate"]), 4),
            "learning_rate": round(float(best_cfg["lr"]), 6),
            "best_fitness_val": round(float(best_fitness), 4),
            "ga_time_s": round(ga_time, 2),
            "cache_hit_rate": cache_hit_rate,
            "best_fitness_history": [round(x, 5) for x in best_hist],
            "mean_fitness_history": [round(x, 5) for x in mean_hist],
            "train_losses": [round(float(x), 5) for x in final_history["train_losses"]],
            "val_losses": [round(float(x), 5) for x in final_history["val_losses"]],
            "val_f1s": [round(float(x), 5) for x in final_history["val_f1s"]],
            "active_per_class": None,
        },
    )
    record["run_key"] = _run_key("GA+ANN", seed, split.fold)
    return record


# ---------------------------------------------------------------------------
# GA + FIS (no gradient)
# ---------------------------------------------------------------------------


def fis_structural_params(num_terms: int, active_rules: int, num_classes: int = 22) -> int:
    """Premise parameters (centres + sigmas) plus active rule consequents."""
    return int(14 * num_terms + active_rules * num_classes)


def _fis_gene_space(num_terms: int, num_rules: int) -> Tuple[List, List]:
    from src.fis_sugeno import get_universe_bounds

    u_min, u_max = get_universe_bounds()
    widths = u_max - u_min
    sigma_min = 0.02 * widths
    sigma_max = 0.50 * widths

    gene_space: List = []
    gene_type: List = []
    for i in range(7):
        for _ in range(num_terms):
            gene_space.append({"low": float(u_min[i]), "high": float(u_max[i])})
            gene_type.append(float)
    for i in range(7):
        for _ in range(num_terms):
            gene_space.append({"low": float(sigma_min[i]), "high": float(sigma_max[i])})
            gene_type.append(float)
    for _ in range(num_rules):
        gene_space.append([0, 1])
        gene_type.append(int)
    return gene_space, gene_type


def _fis_initial_population(
    num_terms: int,
    num_rules: int,
    rule_classes: np.ndarray,
    rule_priorities: np.ndarray,
    pop_size: int,
    seed: int,
) -> np.ndarray:
    from src.fis_sugeno import get_universe_bounds

    centers, sigmas = build_uniform_mfs(num_terms)
    u_min, u_max = get_universe_bounds()
    widths = u_max - u_min
    sigma_min = 0.02 * widths
    sigma_max = 0.50 * widths

    rng = np.random.default_rng(seed)
    n_c = 7 * num_terms
    pop = np.zeros((pop_size, 2 * n_c + num_rules), dtype=np.float64)

    pop[0, :n_c] = centers.ravel()
    pop[0, n_c : 2 * n_c] = sigmas.ravel()
    pop[0, 2 * n_c :] = 1

    keep_probs = np.linspace(0.30, 0.95, max(1, pop_size - 1))
    for i in range(1, pop_size):
        c_pert = centers + rng.normal(0.0, 0.08 * widths[:, None], size=centers.shape)
        c_rep = repair_monotonic_centers(c_pert, u_min, u_max)
        s_rep = np.clip(
            sigmas * rng.uniform(0.7, 1.35, size=sigmas.shape),
            sigma_min[:, None],
            sigma_max[:, None],
        )
        mask = (rng.random(num_rules) < keep_probs[i - 1]).astype(int)
        if mask.sum() == 0:
            mask[rng.integers(0, num_rules)] = 1
        mask, _ = repair_full_class_coverage(
            mask, rule_classes, num_classes=22, priorities=rule_priorities
        )
        pop[i, :n_c] = c_rep.ravel()
        pop[i, n_c : 2 * n_c] = s_rep.ravel()
        pop[i, 2 * n_c :] = mask
    return pop


def _decode_fis_solution(
    solution: np.ndarray,
    num_terms: int,
    num_rules: int,
    rule_classes: np.ndarray,
    rule_priorities: np.ndarray,
    enforce: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    from src.fis_sugeno import get_universe_bounds

    u_min, u_max = get_universe_bounds()
    widths = u_max - u_min
    sigma_min = 0.02 * widths
    sigma_max = 0.50 * widths
    n_c = 7 * num_terms

    sol = np.nan_to_num(np.asarray(solution, dtype=np.float64))
    centers = repair_monotonic_centers(
        sol[:n_c].reshape(7, num_terms), u_min, u_max
    )
    sigmas = np.clip(
        sol[n_c : 2 * n_c].reshape(7, num_terms),
        sigma_min[:, None],
        sigma_max[:, None],
    ).astype(np.float32)
    raw_mask = np.clip(np.round(sol[2 * n_c :]), 0, 1).astype(int)
    if raw_mask.sum() == 0:
        raw_mask[0] = 1

    active_before = active_rules_per_class(raw_mask, rule_classes, 22)
    mask = raw_mask
    if enforce:
        mask, _ = repair_full_class_coverage(
            mask, rule_classes, num_classes=22, priorities=rule_priorities
        )
    repaired = np.concatenate([centers.ravel(), sigmas.ravel(), mask.astype(float)])
    return centers, sigmas, mask, int(np.count_nonzero(active_before == 0)), repaired


def run_ga_fis(
    split: FoldSplit,
    system: str,
    seed: int,
    pop_size: int,
    num_generations: int,
    weights: Tuple[float, float, float] = DEFAULT_WEIGHTS,
    lambda_cov: float = DEFAULT_LAMBDA_COV,
    enforce_full_class_coverage: bool = True,
    rules: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Evolve MF geometry and the rule mask of a pure Sugeno FIS."""
    rules = rules or _prepare_rule_system(split, system, seed)
    num_terms = int(rules["num_terms"])
    num_rules = int(rules["num_rules"])
    rule_classes = np.asarray(rules["rule_classes"], dtype=np.int64)
    rule_priorities = np.asarray(rules["rule_weights"], dtype=np.float64)

    gene_space, gene_type = _fis_gene_space(num_terms, num_rules)
    init_pop = _fis_initial_population(
        num_terms, num_rules, rule_classes, rule_priorities, pop_size, seed
    )
    w1, w2, w3 = weights
    tp_total = fis_structural_params(num_terms, num_rules)

    cache: Dict[Tuple, float] = {}
    cache_stats = {"hits": 0, "misses": 0}
    best_hist: List[float] = []
    mean_hist: List[float] = []

    def fitness_func(ga_instance, solution, solution_idx) -> float:
        key = tuple(np.round(np.asarray(solution, dtype=np.float64), 4))
        if key in cache:
            cache_stats["hits"] += 1
            return cache[key]
        cache_stats["misses"] += 1

        centers, sigmas, mask, _, _ = _decode_fis_solution(
            solution, num_terms, num_rules, rule_classes, rule_priorities,
            enforce_full_class_coverage,
        )
        active = int(mask.sum())
        if active == 0:
            return -100.0
        fis = PureSugenoFIS(
            num_terms=num_terms,
            centers=centers,
            sigmas=sigmas,
            antecedent_terms=np.asarray(rules["antecedent_terms"])[mask == 1],
            rule_classes=rule_classes[mask == 1],
            num_classes=22,
        )
        val_pred = fis.predict(split.X_val)
        val_f1 = float(f1_score(split.y_val, val_pred, average="macro", zero_division=0))
        tp = fis_structural_params(num_terms, active)
        unc = uncovered_classes(mask, rule_classes, 22)
        fitness = (
            w1 * val_f1
            + w2 * (1.0 - active / float(num_rules))
            + w3 * (1.0 - tp / float(tp_total))
            - lambda_cov * unc
        )
        cache[key] = float(fitness)
        return float(fitness)

    def on_generation(ga_instance: pygad.GA) -> None:
        for i in range(ga_instance.population.shape[0]):
            *_, rep_vec = _decode_fis_solution(
                ga_instance.population[i], num_terms, num_rules,
                rule_classes, rule_priorities, enforce_full_class_coverage,
            )
            ga_instance.population[i] = rep_vec
        fits = np.asarray(ga_instance.last_generation_fitness, dtype=np.float64)
        valid = fits[fits > -50.0]
        best_hist.append(float(fits.max()))
        mean_hist.append(float(valid.mean()) if len(valid) else float(fits.mean()))
        gc.collect()

    t_ga = time.perf_counter()
    ga = pygad.GA(
        num_generations=num_generations,
        num_parents_mating=max(2, pop_size // 2),
        fitness_func=fitness_func,
        initial_population=init_pop,
        gene_type=gene_type,
        gene_space=gene_space,
        parent_selection_type="tournament",
        K_tournament=3,
        keep_elitism=1,
        crossover_type="uniform",
        mutation_type="adaptive",
        mutation_percent_genes=[25, 5],
        mutation_by_replacement=True,
        on_generation=on_generation,
        random_seed=seed,
        suppress_warnings=True,
    )
    ga.run()
    ga_time = time.perf_counter() - t_ga

    best_solution, best_fitness, _ = ga.best_solution()
    centers, sigmas, mask, _, _ = _decode_fis_solution(
        best_solution, num_terms, num_rules, rule_classes, rule_priorities,
        enforce_full_class_coverage,
    )
    active = int(mask.sum())
    fis = PureSugenoFIS(
        num_terms=num_terms,
        centers=centers,
        sigmas=sigmas,
        antecedent_terms=np.asarray(rules["antecedent_terms"])[mask == 1],
        rule_classes=rule_classes[mask == 1],
        num_classes=22,
    )
    val_pred = fis.predict(split.X_val)
    test_pred = fis.predict(split.X_test)
    active_per_class = active_rules_per_class(mask, rule_classes, 22)
    inf_ms, mem_mb = _measure_inference_and_memory(fis.predict, split.X_test, model_obj=fis)
    total_evals = cache_stats["hits"] + cache_stats["misses"]
    cache_hit_rate = round(100.0 * cache_stats["hits"] / max(1, total_evals), 2)

    record = _make_record(
        model_key=f"GA+FIS ({system})",
        family="GA+FIS",
        system=system,
        seed=seed,
        fold=split.fold,
        val_metrics=evaluate_predictions(split.y_val, val_pred),
        test_metrics=evaluate_predictions(split.y_test, test_pred),
        num_terms=num_terms,
        initial_rules=num_rules,
        active_rules=active,
        trainable_params=fis_structural_params(num_terms, active),
        train_time_s=ga_time,
        inference_ms_per_sample=inf_ms,
        memory_mb=mem_mb,
        active_per_class=active_per_class,
        extra={
            "best_fitness_val": round(float(best_fitness), 4),
            "ga_time_s": round(ga_time, 2),
            "cache_hit_rate": cache_hit_rate,
            "best_centers": np.round(centers, 4).tolist(),
            "best_sigmas": np.round(sigmas, 4).tolist(),
            "best_mask": [int(x) for x in mask],
            "best_fitness_history": [round(x, 5) for x in best_hist],
            "mean_fitness_history": [round(x, 5) for x in mean_hist],
        },
    )
    record["run_key"] = _run_key(f"GA+FIS ({system})", seed, split.fold, system)
    return record


# ---------------------------------------------------------------------------
# GA + ANFIS
# ---------------------------------------------------------------------------


def run_ga_anfis(
    split: FoldSplit,
    system: str,
    seed: int,
    pop_size: int,
    num_generations: int,
    epochs_fast: int,
    epochs_final: int,
    weights: Tuple[float, float, float] = DEFAULT_WEIGHTS,
    lambda_cov: float = DEFAULT_LAMBDA_COV,
    enforce_full_class_coverage: bool = True,
    rules: Optional[Dict[str, object]] = None,
    include_solution: bool = False,
    tag: Optional[str] = None,
) -> Dict[str, object]:
    """Evolve an ANFIS A/B/C system and evaluate the retrained winner on test."""
    rules = rules or _prepare_rule_system(split, system, seed)
    num_terms = int(rules["num_terms"])
    num_rules = int(rules["num_rules"])
    rule_classes = np.asarray(rules["rule_classes"], dtype=np.int64)
    rule_priorities = np.asarray(rules["rule_weights"], dtype=np.float64)
    ant_terms = np.asarray(rules["antecedent_terms"])

    codec = ChromosomeCodec(
        num_terms=num_terms,
        num_rules=num_rules,
        rule_classes=rule_classes,
        enforce_full_class_coverage=enforce_full_class_coverage,
        rule_priorities=rule_priorities,
        num_classes=22,
    )
    gene_space, gene_type = codec.build_gene_specs()
    init_pop = codec.create_initial_population(
        pop_size, rules["centers"], rules["sigmas"], seed=seed
    )

    ref_model = ANFISNetwork(
        num_terms=num_terms,
        antecedent_terms=ant_terms,
        rule_classes=rule_classes,
        init_centers=rules["centers"],
        init_sigmas=rules["sigmas"],
        num_classes=22,
        order=1,
    )
    tp_total = ref_model.active_trainable_params()
    w1, w2, w3 = weights

    cache: Dict[Tuple, float] = {}
    cache_stats = {"hits": 0, "misses": 0}
    best_hist: List[float] = []
    mean_hist: List[float] = []

    def fitness_func(ga_instance, solution, solution_idx) -> float:
        hyper, centers, sigmas, mask, p_invalid, _, info = codec.decode_with_info(solution)
        key = (
            round(hyper["lr"], 6),
            hyper["batch_size"],
            round(hyper["weight_decay"], 7),
            tuple(np.round(centers.ravel(), 3)),
            tuple(np.round(sigmas.ravel(), 3)),
            tuple(mask.astype(int)),
            round(float(p_invalid), 6),
        )
        if key in cache:
            cache_stats["hits"] += 1
            return cache[key]
        cache_stats["misses"] += 1

        model = build_ga_anfis_model(
            num_terms, ant_terms, rule_classes, centers, sigmas, mask, 22,
            freeze_premises=True,
        )
        history = train_anfis(
            model,
            split.X_train,
            split.y_train,
            split.X_val,
            split.y_val,
            epochs=epochs_fast,
            batch_size=hyper["batch_size"],
            lr=hyper["lr"],
            weight_decay=hyper["weight_decay"],
            seed=seed,
        )
        active = model.active_rules_count()
        tp = model.active_trainable_params()
        unc = int(info["uncovered_after"] or 0)
        fitness = (
            w1 * history["val_f1_final"]
            + w2 * (1.0 - active / float(num_rules))
            + w3 * (1.0 - tp / float(tp_total))
            - lambda_cov * unc
            - 100.0 * p_invalid
        )
        cache[key] = float(fitness)
        del model
        return float(fitness)

    def on_generation(ga_instance: pygad.GA) -> None:
        for i in range(ga_instance.population.shape[0]):
            _, _, _, _, _, rep_vec, _ = codec.decode_with_info(ga_instance.population[i])
            ga_instance.population[i] = rep_vec
        fits = np.asarray(ga_instance.last_generation_fitness, dtype=np.float64)
        valid = fits[fits > -50.0]
        best_hist.append(float(fits.max()))
        mean_hist.append(float(valid.mean()) if len(valid) else float(fits.mean()))
        gc.collect()

    t_ga = time.perf_counter()
    ga = pygad.GA(
        num_generations=num_generations,
        num_parents_mating=max(2, pop_size // 2),
        fitness_func=fitness_func,
        initial_population=init_pop,
        gene_type=gene_type,
        gene_space=gene_space,
        parent_selection_type="tournament",
        K_tournament=3,
        keep_elitism=1,
        crossover_type="uniform",
        mutation_type="adaptive",
        mutation_percent_genes=[25, 5],
        mutation_by_replacement=True,
        on_generation=on_generation,
        random_seed=seed,
        suppress_warnings=True,
    )
    ga.run()
    ga_time = time.perf_counter() - t_ga

    best_solution, best_fitness, _ = ga.best_solution()
    best_hyper, best_centers, best_sigmas, best_mask, _, _, best_info = codec.decode_with_info(
        best_solution
    )
    final_model = build_ga_anfis_model(
        num_terms, ant_terms, rule_classes, best_centers, best_sigmas, best_mask, 22,
        freeze_premises=True,
    )
    final_history = train_anfis(
        final_model,
        split.X_train,
        split.y_train,
        split.X_val,
        split.y_val,
        epochs=epochs_final,
        batch_size=best_hyper["batch_size"],
        lr=best_hyper["lr"],
        weight_decay=best_hyper["weight_decay"],
        seed=seed,
    )
    val_pred = _predict_torch(final_model, split.X_val)
    test_pred = _predict_torch(final_model, split.X_test)
    active = final_model.active_rules_count()
    active_per_class = active_rules_per_class(best_mask, rule_classes, 22)
    inf_ms, mem_mb = _measure_inference_and_memory(
        lambda X: _predict_torch(final_model, X), split.X_test, model_obj=final_model
    )
    total_evals = cache_stats["hits"] + cache_stats["misses"]
    cache_hit_rate = round(100.0 * cache_stats["hits"] / max(1, total_evals), 2)

    model_key = f"GA+ANFIS ({system})" if tag is None else tag
    family = "GA+ANFIS"
    record = _make_record(
        model_key=model_key,
        family=family,
        system=system,
        seed=seed,
        fold=split.fold,
        val_metrics=evaluate_predictions(split.y_val, val_pred),
        test_metrics=evaluate_predictions(split.y_test, test_pred),
        num_terms=num_terms,
        initial_rules=num_rules,
        active_rules=active,
        trainable_params=final_model.active_trainable_params(),
        train_time_s=ga_time + final_history["train_time_s"],
        inference_ms_per_sample=inf_ms,
        memory_mb=mem_mb,
        active_per_class=active_per_class,
        extra={
            "weights_tag": "/".join(f"{w:.2f}" for w in weights),
            "best_lr": round(float(best_hyper["lr"]), 6),
            "best_batch_size": int(best_hyper["batch_size"]),
            "best_weight_decay": round(float(best_hyper["weight_decay"]), 7),
            "best_fitness_val": round(float(best_fitness), 4),
            "ga_time_s": round(ga_time, 2),
            "cache_hit_rate": cache_hit_rate,
            "uncovered_before_repair": int(best_info["uncovered_before"] or 0),
            "reactivated_rules": len(best_info["reactivated"]),
            "best_centers": np.round(best_centers, 4).tolist(),
            "best_sigmas": np.round(best_sigmas, 4).tolist(),
            "best_mask": [int(x) for x in best_mask],
            "best_fitness_history": [round(x, 5) for x in best_hist],
            "mean_fitness_history": [round(x, 5) for x in mean_hist],
            "train_losses": [round(float(x), 5) for x in final_history["train_losses"]],
            "val_losses": [round(float(x), 5) for x in final_history["val_losses"]],
            "val_f1s": [round(float(x), 5) for x in final_history["val_f1s"]],
        },
    )
    if include_solution:
        record["best_solution"] = [float(x) for x in np.asarray(best_solution)]
    record["run_key"] = _run_key(model_key, seed, split.fold, system, weights)
    return record


# ---------------------------------------------------------------------------
# Coverage ablation (before vs after repair)
# ---------------------------------------------------------------------------


def run_coverage_ablation(
    split: FoldSplit,
    system: str,
    seed: int,
    config: ExperimentConfig,
) -> Dict[str, object]:
    """Compare the raw GA mask against the repaired full-coverage mask.

    A single GA run is enough: the best chromosome is decoded twice, once
    without repair and once with the coverage repair.  Both masks are retrained
    with the same budget and evaluated on the outer test fold, which isolates
    the effect of the repair from the effect of evolution.
    """
    rules = _prepare_rule_system(split, system, seed)
    num_terms = int(rules["num_terms"])
    rule_classes = np.asarray(rules["rule_classes"], dtype=np.int64)
    rule_priorities = np.asarray(rules["rule_weights"], dtype=np.float64)
    ant_terms = np.asarray(rules["antecedent_terms"])

    raw_record = run_ga_anfis(
        split,
        system,
        seed,
        pop_size=config.pop_pareto,
        num_generations=config.gen_pareto,
        epochs_fast=config.epochs_pareto_fast,
        epochs_final=config.epochs_pareto_final,
        weights=config.weights,
        lambda_cov=config.lambda_cov,
        enforce_full_class_coverage=True,
        rules=rules,
        include_solution=True,
        tag=f"GA+ANFIS cobertura ({system})",
    )
    solution = np.asarray(raw_record["best_solution"], dtype=np.float64)

    codec_no = ChromosomeCodec(
        num_terms=num_terms,
        num_rules=int(rules["num_rules"]),
        rule_classes=rule_classes,
        enforce_full_class_coverage=False,
        rule_priorities=rule_priorities,
        num_classes=22,
    )
    codec_yes = ChromosomeCodec(
        num_terms=num_terms,
        num_rules=int(rules["num_rules"]),
        rule_classes=rule_classes,
        enforce_full_class_coverage=True,
        rule_priorities=rule_priorities,
        num_classes=22,
    )
    hyper, c_raw, s_raw, mask_raw, _, _, _ = codec_no.decode_with_info(solution)
    _, c_rep, s_rep, mask_rep, _, _, info_rep = codec_yes.decode_with_info(solution)

    def _train_and_eval(centers: np.ndarray, sigmas: np.ndarray, mask: np.ndarray):
        model = build_ga_anfis_model(
            num_terms, ant_terms, rule_classes, centers, sigmas, mask, 22,
            freeze_premises=True,
        )
        history = train_anfis(
            model,
            split.X_train,
            split.y_train,
            split.X_val,
            split.y_val,
            epochs=config.epochs_pareto_final,
            batch_size=hyper["batch_size"],
            lr=hyper["lr"],
            weight_decay=hyper["weight_decay"],
            seed=seed,
        )
        pred = _predict_torch(model, split.X_test)
        return model, history, evaluate_predictions(split.y_test, pred)

    model_raw, hist_raw, metrics_raw = _train_and_eval(c_raw, s_raw, mask_raw)
    model_rep, hist_rep, metrics_rep = _train_and_eval(c_rep, s_rep, mask_rep)

    return {
        "run_key": _run_key("Coverage Ablation", seed, split.fold, system),
        "model_key": f"Coverage Ablation ({system})",
        "family": "Coverage Ablation",
        "system": system,
        "seed": int(seed),
        "fold": int(split.fold),
        "active_before": active_rules_per_class(mask_raw, rule_classes, 22).tolist(),
        "active_after": active_rules_per_class(mask_rep, rule_classes, 22).tolist(),
        "f1_before": list(metrics_raw["per_class_f1"]),
        "f1_after": list(metrics_rep["per_class_f1"]),
        "macro_f1_before": round(float(metrics_raw["macro_f1"]), 4),
        "macro_f1_after": round(float(metrics_rep["macro_f1"]), 4),
        "uncovered_before": int(uncovered_classes(mask_raw, rule_classes, 22)),
        "uncovered_after": int(uncovered_classes(mask_rep, rule_classes, 22)),
        "reactivated_rules": len(info_rep["reactivated"]),
        "train_time_before_s": round(float(hist_raw["train_time_s"]), 4),
        "train_time_after_s": round(float(hist_rep["train_time_s"]), 4),
    }


def run_avance2_coverage_case_study(
    epochs: int = 30,
    seed: int = 42,
    state_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Before/after repair using the real Avance 2 GA state.

    ``results/avance2_ga_state.npz`` keeps the best System B chromosome of the
    previous delivery: 43 of 110 active rules, with ``rice``, ``jute`` and
    ``pomegranate`` left without a single rule.  This function reuses that
    state, regenerates the rule-to-crop mapping on the same Avance 2 Train
    split, and retrains two otherwise identical ANFIS models: one with the raw
    mask and one with the coverage repair.  The comparison is a genuine
    before/after of the limitation described in the final specification.
    """
    from src.data_loader import load_data

    # Match the thread budget of run_final_pipeline so the ANFIS training is
    # deterministic regardless of whether the function is called from the
    # notebook (before the pipeline) or from the CLI (inside it).
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    state_path = Path(state_path or RESULTS_DIR / "avance2_ga_state.npz")
    if not state_path.exists():
        raise FileNotFoundError(
            f"Missing {state_path}; run the Avance 2 notebook or delete the cache."
        )

    X_tr, y_tr, X_va, y_va, X_te, y_te, le, _ = load_data(scale=False)
    num_terms = SYSTEM_CONFIGS["B"]["num_terms"]
    uniform_centers, uniform_sigmas = build_uniform_mfs(num_terms)
    ant_terms, rule_classes, rule_weights = generate_rules_with_weights(
        X_tr, y_tr, num_terms=num_terms, centers=uniform_centers,
        num_classes=22, seed=seed,
    )

    state = np.load(state_path)
    centers = np.asarray(state["centers"], dtype=np.float32)
    sigmas = np.asarray(state["sigmas"], dtype=np.float32)
    mask_raw = np.clip(np.round(np.asarray(state["mask"], dtype=np.float64)), 0, 1).astype(int)
    mask_rep, reactivated = repair_full_class_coverage(
        mask_raw, rule_classes, num_classes=22, priorities=rule_weights
    )

    def _train_and_eval(mask: np.ndarray):
        model = ANFISNetwork(
            num_terms=num_terms,
            antecedent_terms=ant_terms,
            rule_classes=rule_classes,
            init_centers=centers,
            init_sigmas=sigmas,
            rule_mask=mask,
            num_classes=22,
            order=1,
        )
        history = train_anfis(
            model, X_tr, y_tr, X_va, y_va,
            epochs=epochs, batch_size=32, lr=0.01, weight_decay=1e-4, seed=seed,
        )
        pred = _predict_torch(model, X_te)
        return history, evaluate_predictions(y_te, pred)

    history_raw, metrics_raw = _train_and_eval(mask_raw)
    history_rep, metrics_rep = _train_and_eval(mask_rep)

    return {
        "model_key": "Coverage Ablation (B)",
        "family": "Coverage Ablation",
        "system": "B",
        "seed": int(seed),
        "fold": 0,
        "source": str(state_path.relative_to(PROJECT_ROOT)),
        "active_before": active_rules_per_class(mask_raw, rule_classes, 22).tolist(),
        "active_after": active_rules_per_class(mask_rep, rule_classes, 22).tolist(),
        "f1_before": list(metrics_raw["per_class_f1"]),
        "f1_after": list(metrics_rep["per_class_f1"]),
        "macro_f1_before": round(float(metrics_raw["macro_f1"]), 4),
        "macro_f1_after": round(float(metrics_rep["macro_f1"]), 4),
        "uncovered_before": int(uncovered_classes(mask_raw, rule_classes, 22)),
        "uncovered_after": int(uncovered_classes(mask_rep, rule_classes, 22)),
        "reactivated_rules": [int(x) for x in reactivated],
        "train_time_before_s": round(float(history_raw["train_time_s"]), 4),
        "train_time_after_s": round(float(history_rep["train_time_s"]), 4),
    }


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------


class RunCheckpoint:
    """Incremental JSON checkpoint that survives interrupted runs."""

    def __init__(self, path: Path, config: ExperimentConfig, force: bool = False) -> None:
        self.path = Path(path)
        self.config_json = json.loads(json.dumps(asdict(config)))
        self.runs: List[Dict[str, object]] = []
        if self.path.exists() and not force:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("config") != self.config_json:
                raise ValueError(
                    f"Checkpoint {self.path} was created with another configuration. "
                    "Use --force or a different tag."
                )
            self.runs = data.get("runs", [])

    def find(self, key: str) -> Optional[Dict[str, object]]:
        for run in self.runs:
            if run.get("run_key") == key:
                return run
        return None

    def add(self, record: Dict[str, object]) -> Dict[str, object]:
        key = record.get("run_key")
        for idx, run in enumerate(self.runs):
            if run.get("run_key") == key:
                self.runs[idx] = record
                break
        else:
            self.runs.append(record)
        self._save()
        return record

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(
                {"config": self.config_json, "runs": self.runs},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        tmp.replace(self.path)


def _cached(
    checkpoint: RunCheckpoint,
    key: str,
    builder: Callable[[], Dict[str, object]],
    verbose: bool = True,
) -> Dict[str, object]:
    existing = checkpoint.find(key)
    if existing is not None:
        if verbose:
            print(f"[cache] {key}", flush=True)
        return existing
    if verbose:
        print(f"[run]   {key}", flush=True)
    record = builder()
    record["run_key"] = key
    checkpoint.add(record)
    return record


# ---------------------------------------------------------------------------
# Anti-leakage audit
# ---------------------------------------------------------------------------


def assert_no_leakage(folds: Sequence[FoldSplit]) -> None:
    """Fail loudly if the outer test fold overlaps Train or Validation."""
    for split in folds:
        train = set(int(i) for i in split.train_idx)
        val = set(int(i) for i in split.val_idx)
        test = set(int(i) for i in split.test_idx)
        assert train.isdisjoint(test), f"Fold {split.fold}: Train/Test overlap"
        assert val.isdisjoint(test), f"Fold {split.fold}: Val/Test overlap"
        assert train.isdisjoint(val), f"Fold {split.fold}: Train/Val overlap"
        assert len(train) + len(val) + len(test) == 2200
        assert len(train) == 3 * len(val), "Inner split must be 75/25"


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_final_pipeline(
    config: ExperimentConfig,
    tag: str = "final",
    force: bool = False,
    verbose: bool = True,
) -> Dict[str, object]:
    """Run the complete K-Fold protocol and write every artifact."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "figures" / "final").mkdir(parents=True, exist_ok=True)

    # Keep CPU maths deterministic and avoid thread oversubscription on small
    # matrices; the models are tiny compared to the thread start-up cost.
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    folds, le = make_stratified_folds(
        n_splits=config.n_splits, seed=config.split_seed, scale=True
    )
    assert_no_leakage(folds)
    checkpoint = RunCheckpoint(RESULTS_DIR / f"final_runs_{tag}.json", config, force=force)

    if verbose:
        print(
            f"Modo {config.mode}: {len(folds)} folds, semillas {list(config.seeds)}, "
            f"sistemas {list(config.systems)}",
            flush=True,
        )

    # ---- Baselines -------------------------------------------------------
    for split in folds:
        for seed in config.seeds:
            _cached(
                checkpoint,
                _run_key("MLP Base", seed, split.fold),
                lambda s=split, sd=seed: run_mlp_baseline(s, sd, config.epochs_baseline),
                verbose,
            )
            _cached(
                checkpoint,
                _run_key("Decision Tree (34 hojas)", seed, split.fold),
                lambda s=split, sd=seed: run_decision_tree_baseline(s, sd, 34),
                verbose,
            )

    # Rule bases are shared by FIS/ANFIS baselines and GA runs of the same fold.
    for split in folds:
        for seed in config.seeds:
            for system in config.systems:
                rules = _prepare_rule_system(split, system, seed)
                _cached(
                    checkpoint,
                    _run_key(f"FIS Puro ({system})", seed, split.fold, system),
                    lambda s=split, sy=system, sd=seed, r=rules: run_fis_baseline(
                        s, sy, sd, rules=r
                    ),
                    verbose,
                )
                _cached(
                    checkpoint,
                    _run_key(f"ANFIS sin GA ({system})", seed, split.fold, system),
                    lambda s=split, sy=system, sd=seed, r=rules: run_anfis_baseline(
                        s, sy, sd, epochs=config.epochs_baseline, rules=r
                    ),
                    verbose,
                )

    # ---- GA + ANN --------------------------------------------------------
    for split in folds:
        for seed in config.seeds:
            _cached(
                checkpoint,
                _run_key("GA+ANN", seed, split.fold),
                lambda s=split, sd=seed: run_ga_ann(
                    s, sd, config.pop_ann, config.gen_ann,
                    config.epochs_ann_fast, config.epochs_ann_final,
                ),
                verbose,
            )

    # ---- GA + FIS and GA + ANFIS ----------------------------------------
    for split in folds:
        for seed in config.seeds:
            for system in config.systems:
                rules = _prepare_rule_system(split, system, seed)
                _cached(
                    checkpoint,
                    _run_key(f"GA+FIS ({system})", seed, split.fold, system),
                    lambda s=split, sy=system, sd=seed, r=rules: run_ga_fis(
                        s, sy, sd, config.pop_fis, config.gen_fis,
                        config.weights, config.lambda_cov, True, r,
                    ),
                    verbose,
                )
                _cached(
                    checkpoint,
                    _run_key(f"GA+ANFIS ({system})", seed, split.fold, system),
                    lambda s=split, sy=system, sd=seed, r=rules: run_ga_anfis(
                        s, sy, sd, config.pop_anfis, config.gen_anfis,
                        config.epochs_anfis_fast, config.epochs_anfis_final,
                        config.weights, config.lambda_cov, True, r,
                    ),
                    verbose,
                )

    # ---- Pareto sweep on one fold ---------------------------------------
    pareto_split = next((s for s in folds if s.fold == config.pareto_fold), folds[0])
    for system in config.systems:
        rules = _prepare_rule_system(pareto_split, system, config.pareto_seed)
        for w in config.pareto_weights:
            key = _run_key(
                f"GA+ANFIS Pareto ({system})",
                config.pareto_seed,
                pareto_split.fold,
                system,
                w,
            )
            _cached(
                checkpoint,
                key,
                lambda sy=system, ww=w, r=rules: run_ga_anfis(
                    pareto_split,
                    sy,
                    config.pareto_seed,
                    config.pop_pareto,
                    config.gen_pareto,
                    config.epochs_pareto_fast,
                    config.epochs_pareto_final,
                    ww,
                    config.lambda_cov,
                    True,
                    r,
                    tag=f"GA+ANFIS Pareto ({sy})",
                ),
                verbose,
            )

    # ---- Coverage case study: Avance 2 raw mask vs repaired mask --------
    _cached(
        checkpoint,
        _run_key("Coverage Ablation", 42, 0, "B"),
        lambda: run_avance2_coverage_case_study(
            epochs=config.epochs_baseline, seed=42
        ),
        verbose,
    )

    # ---- Leave-one-rule-out ablation (A/B/C) & diagnostic curves/memory --
    _cached(
        checkpoint,
        _run_key("Rule Ablation & Diagnostics ABC", int(config.seeds[0]), 1),
        lambda: run_rule_ablation_and_diagnostics(
            folds, checkpoint.runs, config, le
        ),
        verbose,
    )

    artifacts = build_artifacts(checkpoint.runs, le, config, tag=tag)
    artifacts["checkpoint_path"] = str(checkpoint.path)
    return artifacts


def _format_rule_text(
    ant_row: np.ndarray,
    centers: np.ndarray,
    system: str,
    crop_name: str,
) -> str:
    """Format one rule in human-readable Spanish physical units."""
    feat_es = {
        "N": "N",
        "P": "P",
        "K": "K",
        "temperature": "Temp",
        "humidity": "Humedad",
        "ph": "pH",
        "rainfall": "Lluvia",
    }
    labels = SYSTEM_CONFIGS[system]["labels"]
    clauses = []
    for f_idx, feat in enumerate(FEATURE_COLS):
        t_idx = int(ant_row[f_idx])
        c_val = float(centers[f_idx, t_idx])
        clauses.append(f"{feat_es.get(feat, feat)} es {labels[t_idx]} ({c_val:.1f})")
    return "SI " + " Y ".join(clauses) + f" ENTONCES {crop_name}"


def run_rule_ablation_and_diagnostics(
    folds: Sequence[FoldSplit],
    runs: Sequence[Dict[str, object]],
    config: ExperimentConfig,
    le: LabelEncoder,
) -> Dict[str, object]:
    """Leave-One-Rule-Out ablation on Validation for best GA+ANFIS A/B/C + diagnostics.

    Strictly uses Validation (split.X_val) for rule ablation so Test is never touched.
    Also captures learning curves and RAM memory if missing from older checkpoints.
    """
    class_names = list(le.classes_)
    fold_map = {split.fold: split for split in folds}
    ablation_rows: List[Dict[str, object]] = []
    mfs_comparison: Dict[str, Dict[str, object]] = {}
    pruning_grids: Dict[str, Dict[str, object]] = {}

    for system in config.systems:
        candidates = [
            r for r in runs if r.get("model_key") == f"GA+ANFIS ({system})"
        ]
        if not candidates:
            continue
        # Select strictly by Validation Macro F1 (zero Test leakage)
        best_run = max(candidates, key=lambda r: float(r.get("val_macro_f1", 0.0)))
        split = fold_map[int(best_run["fold"])]
        seed = int(best_run["seed"])
        rules = _prepare_rule_system(split, system, seed)
        num_terms = int(rules["num_terms"])
        num_rules = int(rules["num_rules"])
        ant_terms = np.asarray(rules["antecedent_terms"])
        rule_classes = np.asarray(rules["rule_classes"], dtype=np.int64)

        if "best_centers" in best_run and "best_sigmas" in best_run and "best_mask" in best_run:
            best_centers = np.asarray(best_run["best_centers"], dtype=np.float32)
            best_sigmas = np.asarray(best_run["best_sigmas"], dtype=np.float32)
            best_mask = np.asarray(best_run["best_mask"], dtype=np.float32)
        else:
            # Recover exact decoded chromosome for the single winning run
            recomputed = run_ga_anfis(
                split,
                system,
                seed,
                config.pop_anfis,
                config.gen_anfis,
                config.epochs_anfis_fast,
                config.epochs_anfis_final,
                config.weights,
                config.lambda_cov,
                True,
                rules,
            )
            best_centers = np.asarray(recomputed["best_centers"], dtype=np.float32)
            best_sigmas = np.asarray(recomputed["best_sigmas"], dtype=np.float32)
            best_mask = np.asarray(recomputed["best_mask"], dtype=np.float32)

        init_centers = np.asarray(rules["centers"], dtype=np.float32)
        init_sigmas = np.asarray(rules["sigmas"], dtype=np.float32)

        mfs_comparison[system] = {
            "num_terms": num_terms,
            "init_centers": np.round(init_centers, 4).tolist(),
            "init_sigmas": np.round(init_sigmas, 4).tolist(),
            "opt_centers": np.round(best_centers, 4).tolist(),
            "opt_sigmas": np.round(best_sigmas, 4).tolist(),
        }
        pruning_grids[system] = {
            "num_terms": num_terms,
            "mask": [int(x) for x in best_mask],
            "rule_classes": [int(x) for x in rule_classes],
            "active_rules": int(np.sum(best_mask > 0.5)),
            "total_rules": num_rules,
        }

        # Retrain winning GA+ANFIS once on Train and evaluate ablation strictly on Validation
        model = build_ga_anfis_model(
            num_terms, ant_terms, rule_classes, best_centers, best_sigmas, best_mask, 22,
            freeze_premises=True,
        )
        train_anfis(
            model,
            split.X_train,
            split.y_train,
            split.X_val,
            split.y_val,
            epochs=config.epochs_anfis_final,
            batch_size=int(best_run.get("best_batch_size", 32)),
            lr=float(best_run.get("best_lr", 0.01)),
            weight_decay=float(best_run.get("best_weight_decay", 1e-4)),
            seed=seed,
        )
        model.eval()
        X_val_t = torch.from_numpy(np.asarray(split.X_val, dtype=np.float32))
        with torch.no_grad():
            full_val_preds = model(X_val_t).argmax(dim=1).numpy()
            f1_full_val = float(
                f1_score(split.y_val, full_val_preds, average="macro", zero_division=0)
            )
            # Mean normalized firing weights w_bar on Validation
            centers_t = model.centers_phys
            sigmas_t = torch.clamp(
                model.sigmas_phys, min=model.sigma_min_ratio * model.widths.unsqueeze(-1)
            )
            diff = X_val_t.unsqueeze(-1) - centers_t.unsqueeze(0)
            log_mu = -0.5 * (diff / sigmas_t.unsqueeze(0)) ** 2
            active_idx = torch.nonzero(model.rule_mask > 0.5, as_tuple=True)[0]
            ant_act = model.antecedent_terms[active_idx]
            gather_idx = ant_act.T.unsqueeze(0).expand(X_val_t.size(0), -1, -1)
            log_w = torch.gather(log_mu, dim=2, index=gather_idx).sum(dim=1)
            w_bar_mean = torch.softmax(log_w, dim=1).mean(dim=0).numpy()

        active_indices = np.flatnonzero(best_mask > 0.5)
        for local_i, r_idx in enumerate(active_indices):
            temp_mask = best_mask.copy()
            temp_mask[r_idx] = 0.0
            if np.sum(temp_mask > 0.5) == 0:
                f1_without = 0.0
            else:
                model.set_rule_mask(temp_mask)
                with torch.no_grad():
                    preds_wo = model(X_val_t).argmax(dim=1).numpy()
                f1_without = float(
                    f1_score(split.y_val, preds_wo, average="macro", zero_division=0)
                )
            delta_f1 = float(f1_full_val - f1_without)
            if delta_f1 >= 0.01:
                category = "Crítica"
            elif delta_f1 >= 0.001:
                category = "Moderada"
            else:
                category = "Marginal/Redundante"

            crop_id = int(rule_classes[r_idx])
            crop_name = class_names[crop_id]
            ablation_rows.append(
                {
                    "system": system,
                    "seed": seed,
                    "fold": split.fold,
                    "rule_id": int(r_idx),
                    "crop": crop_name,
                    "mean_firing_weight": round(float(w_bar_mean[local_i]), 6),
                    "f1_val_full": round(f1_full_val, 4),
                    "f1_val_without_rule": round(f1_without, 4),
                    "delta_f1": round(delta_f1, 6),
                    "impact_category": category,
                    "rule_text": _format_rule_text(
                        ant_terms[r_idx], best_centers, system, crop_name
                    ),
                }
            )
        model.set_rule_mask(best_mask)
        del model
        gc.collect()

    # Diagnostic learning curves & memory fallback for older checkpoints
    diag_curves: Dict[str, Dict[str, object]] = {}
    memory_fallback: Dict[str, float] = {}
    fold1 = folds[0]
    seed0 = int(config.seeds[0])

    def _has_curves(mkey: str) -> Optional[Dict[str, object]]:
        for r in runs:
            if r.get("model_key") == mkey and r.get("train_losses"):
                return {
                    "train_losses": r["train_losses"],
                    "val_losses": r["val_losses"],
                    "val_f1s": r["val_f1s"],
                }
        return None

    diag_curves["MLP Base"] = _has_curves("MLP Base") or {}
    if not diag_curves["MLP Base"]:
        mlp_rec = run_mlp_baseline(fold1, seed0, epochs=config.epochs_baseline)
        diag_curves["MLP Base"] = {
            "train_losses": mlp_rec["train_losses"],
            "val_losses": mlp_rec["val_losses"],
            "val_f1s": mlp_rec["val_f1s"],
        }
        memory_fallback["MLP Base"] = float(mlp_rec["memory_mb"])

    diag_curves["GA+ANN"] = _has_curves("GA+ANN") or {}
    if not diag_curves["GA+ANN"]:
        ga_ann_rec = next(
            (r for r in runs if r.get("model_key") == "GA+ANN"), None
        )
        units = tuple(int(x) for x in str(ga_ann_rec.get("units", "64x32")).split("x")) if ga_ann_rec else (64, 32)
        ann_m = FlexibleANN(
            units=units,
            activation=str(ga_ann_rec.get("activation", "relu")) if ga_ann_rec else "relu",
            use_batchnorm=bool(ga_ann_rec.get("use_batchnorm", 0)) if ga_ann_rec else False,
            dropout_rate=float(ga_ann_rec.get("dropout_rate", 0.2)) if ga_ann_rec else 0.2,
        )
        ann_h = train_classifier(
            ann_m,
            fold1.X_train_scaled,
            fold1.y_train,
            fold1.X_val_scaled,
            fold1.y_val,
            epochs=config.epochs_baseline,
            batch_size=32,
            lr=float(ga_ann_rec.get("learning_rate", 1e-3)) if ga_ann_rec else 1e-3,
            weight_decay=1e-4,
            seed=seed0,
            drop_last=bool(ga_ann_rec.get("use_batchnorm", 0)) if ga_ann_rec else False,
        )
        _, mem_ann = _measure_inference_and_memory(
            lambda X: predict_classifier(ann_m, X), fold1.X_test_scaled, model_obj=ann_m, n_repeats=10
        )
        diag_curves["GA+ANN"] = {
            "train_losses": [round(float(x), 5) for x in ann_h["train_losses"]],
            "val_losses": [round(float(x), 5) for x in ann_h["val_losses"]],
            "val_f1s": [round(float(x), 5) for x in ann_h["val_f1s"]],
        }
        memory_fallback["GA+ANN"] = round(mem_ann, 4)

    for sys_name in config.systems:
        anfis_key = f"ANFIS sin GA ({sys_name})"
        if sys_name == "B" or not any(r.get("memory_mb", 0.0) for r in runs if r.get("model_key") == anfis_key):
            r_sys = _prepare_rule_system(fold1, sys_name, seed0)
            a_rec = run_anfis_baseline(fold1, sys_name, seed0, epochs=config.epochs_baseline, rules=r_sys)
            memory_fallback[anfis_key] = float(a_rec["memory_mb"])
            if sys_name == "B":
                diag_curves[anfis_key] = _has_curves(anfis_key) or {
                    "train_losses": a_rec["train_losses"],
                    "val_losses": a_rec["val_losses"],
                    "val_f1s": a_rec["val_f1s"],
                }

            fis_rec = run_fis_baseline(fold1, sys_name, seed0, rules=r_sys)
            memory_fallback[f"FIS Puro ({sys_name})"] = float(fis_rec["memory_mb"])

        ga_anfis_key = f"GA+ANFIS ({sys_name})"
        if sys_name in mfs_comparison and sys_name in pruning_grids:
            r_b = _prepare_rule_system(fold1, sys_name, seed0)
            c_b = np.asarray(mfs_comparison[sys_name]["opt_centers"], dtype=np.float32)
            s_b = np.asarray(mfs_comparison[sys_name]["opt_sigmas"], dtype=np.float32)
            m_b = np.asarray(pruning_grids[sys_name]["mask"], dtype=np.float32)
            m_ga = build_ga_anfis_model(
                int(r_b["num_terms"]), r_b["antecedent_terms"], r_b["rule_classes"],
                c_b, s_b, m_b, 22, freeze_premises=True,
            )
            h_ga = train_anfis(
                m_ga, fold1.X_train, fold1.y_train, fold1.X_val, fold1.y_val,
                epochs=config.epochs_anfis_final if sys_name == "B" else 5,
                batch_size=32, lr=0.01, weight_decay=1e-4, seed=seed0,
            )
            _, mem_ga = _measure_inference_and_memory(
                lambda X, m=m_ga: _predict_torch(m, X), fold1.X_test, model_obj=m_ga, n_repeats=10
            )
            memory_fallback[ga_anfis_key] = round(mem_ga, 4)

            fis_ga_m = PureSugenoFIS(
                num_terms=int(r_b["num_terms"]),
                centers=c_b,
                sigmas=s_b,
                antecedent_terms=np.asarray(r_b["antecedent_terms"])[m_b > 0.5],
                rule_classes=np.asarray(r_b["rule_classes"])[m_b > 0.5],
                num_classes=22,
            )
            _, mem_fis_ga = _measure_inference_and_memory(
                fis_ga_m.predict, fold1.X_test, model_obj=fis_ga_m, n_repeats=10
            )
            memory_fallback[f"GA+FIS ({sys_name})"] = round(mem_fis_ga, 4)

            if sys_name == "B" and not _has_curves(ga_anfis_key):
                diag_curves[ga_anfis_key] = {
                    "train_losses": [round(float(x), 5) for x in h_ga["train_losses"]],
                    "val_losses": [round(float(x), 5) for x in h_ga["val_losses"]],
                    "val_f1s": [round(float(x), 5) for x in h_ga["val_f1s"]],
                }

    return {
        "family": "Rule Ablation",
        "model_key": "Rule Ablation ABC",
        "ablation_rows": ablation_rows,
        "mfs_comparison": mfs_comparison,
        "pruning_grids": pruning_grids,
        "diag_curves": diag_curves,
        "memory_fallback": memory_fallback,
    }


# ---------------------------------------------------------------------------
# Tables, Pareto front and statistical tests
# ---------------------------------------------------------------------------


def _runs_dataframe(
    runs: Sequence[Dict[str, object]],
    memory_fallback: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    rows = []
    mem_map = memory_fallback or {}
    for run in runs:
        if "fold" not in run:
            continue
        row = {k: v for k, v in run.items() if not isinstance(v, (list, dict))}
        if "rule_retention_pct" not in row and "rule_reduction_pct" in row:
            row["rule_retention_pct"] = round(100.0 - float(row["rule_reduction_pct"]), 2)
        if not row.get("memory_mb"):
            mkey = str(row.get("model_key", ""))
            if mkey in mem_map:
                row["memory_mb"] = mem_map[mkey]
        rows.append(row)
    return pd.DataFrame(rows)


def build_summary(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate numeric metrics as mean ± std plus best (seed) and compression ratio."""
    metrics = [
        "val_accuracy",
        "val_macro_f1",
        "val_weighted_f1",
        "test_accuracy",
        "test_macro_f1",
        "test_weighted_f1",
        "active_rules",
        "rule_retention_pct",
        "rule_reduction_pct",
        "trainable_params",
        "uncovered_classes",
        "train_time_s",
        "inference_ms_per_sample",
        "memory_mb",
        "cache_hit_rate",
    ]

    df = runs_df.copy()
    df["system_label"] = df["system"].fillna("-")
    grouped = df.groupby(["family", "system_label"], dropna=False)

    rows = []
    for (family, system_label), group in grouped:
        row: Dict[str, object] = {
            "family": family,
            "system": system_label,
            "system_label": system_label,
            "n_runs": int(len(group)),
        }
        for metric in metrics:
            if metric not in group.columns:
                continue
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            if values.empty:
                continue
            mean = float(values.mean())
            std = float(values.std(ddof=0))
            row[f"{metric}_mean"] = round(mean, 4)
            row[f"{metric}_std"] = round(std, 4)
            row[metric] = f"{mean:.4f} \u00b1 {std:.4f}"

        # Best single run (seed / fold) by Test Macro F1
        f1_series = pd.to_numeric(group["test_macro_f1"], errors="coerce").dropna()
        if not f1_series.empty:
            best_idx = f1_series.idxmax()
            best_row = group.loc[best_idx]
            best_f1 = float(best_row["test_macro_f1"])
            best_seed = int(best_row["seed"])
            best_fold = int(best_row["fold"])
            row["best_test_macro_f1"] = round(best_f1, 4)
            row["best_seed"] = best_seed
            row["best_fold"] = best_fold
            row["best_f1_seed"] = f"{best_f1:.4f} (s={best_seed}, f={best_fold})"
        rows.append(row)

    summary = pd.DataFrame(rows).sort_values(["family", "system_label"]).reset_index(drop=True)

    # Compression ratio TP_opt / TP_base relative to un-optimized counterpart
    base_lookup = {
        (r["family"], r["system_label"]): r.get("trainable_params_mean")
        for _, r in summary.iterrows()
    }
    comp_ratios = []
    for _, r in summary.iterrows():
        fam, sys_lbl = r["family"], r["system_label"]
        tp_cur = r.get("trainable_params_mean")
        base_fam = {"GA+ANN": "MLP Base", "GA+FIS": "FIS Puro", "GA+ANFIS": "ANFIS sin GA"}.get(fam)
        if base_fam and tp_cur and base_lookup.get((base_fam, sys_lbl)):
            ratio = float(tp_cur) / float(base_lookup[(base_fam, sys_lbl)])
            comp_ratios.append(round(ratio, 4))
        else:
            comp_ratios.append(1.0 if fam in {"MLP Base", "FIS Puro", "ANFIS sin GA"} else np.nan)
    summary["compression_ratio"] = comp_ratios
    return summary


def build_base_vs_ga_comparison(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Executive direct comparison table: Base vs PyGAD-optimized counterparts."""
    pairs = [
        ("MLP Base", "-", "GA+ANN", "-"),
        ("FIS Puro", "A", "GA+FIS", "A"),
        ("FIS Puro", "B", "GA+FIS", "B"),
        ("FIS Puro", "C", "GA+FIS", "C"),
        ("ANFIS sin GA", "A", "GA+ANFIS", "A"),
        ("ANFIS sin GA", "B", "GA+ANFIS", "B"),
        ("ANFIS sin GA", "C", "GA+ANFIS", "C"),
    ]
    idx_map = {
        (row["family"], row["system_label"]): row for _, row in summary_df.iterrows()
    }
    rows = []
    for b_fam, b_sys, g_fam, g_sys in pairs:
        b = idx_map.get((b_fam, b_sys))
        g = idx_map.get((g_fam, g_sys))
        if b is None or g is None:
            continue
        f1_b = float(b.get("test_macro_f1_mean", 0.0))
        f1_g = float(g.get("test_macro_f1_mean", 0.0))
        r_b = b.get("active_rules_mean", np.nan)
        r_g = g.get("active_rules_mean", np.nan)
        tp_b = float(b.get("trainable_params_mean", 0.0) or 0.0)
        tp_g = float(g.get("trainable_params_mean", 0.0) or 0.0)
        t_b = float(b.get("train_time_s_mean", 0.0) or 0.0)
        t_g = float(g.get("train_time_s_mean", 0.0) or 0.0)
        rows.append(
            {
                "comparacion": f"{b_fam} ({b_sys}) vs {g_fam} ({g_sys})" if b_sys != "-" else f"{b_fam} vs {g_fam}",
                "f1_base": round(f1_b, 4),
                "f1_ga": round(f1_g, 4),
                "delta_f1": round(f1_g - f1_b, 4),
                "reglas_base": round(float(r_b), 2) if pd.notna(r_b) else None,
                "reglas_ga": round(float(r_g), 2) if pd.notna(r_g) else None,
                "delta_reglas": round(float(r_g) - float(r_b), 2) if pd.notna(r_b) and pd.notna(r_g) else None,
                "poda_pct": round(float(g.get("rule_reduction_pct_mean", 0.0)), 2) if "rule_reduction_pct_mean" in g else None,
                "tp_base": round(tp_b, 1),
                "tp_ga": round(tp_g, 1),
                "ratio_compresion_tp": round(tp_g / tp_b, 4) if tp_b > 0 else None,
                "tiempo_base_s": round(t_b, 2),
                "tiempo_ga_s": round(t_g, 2),
                "delta_tiempo_s": round(t_g - t_b, 2),
                "latencia_ga_ms": round(float(g.get("inference_ms_per_sample_mean", 0.0) or 0.0), 6),
                "memoria_ga_mb": round(float(g.get("memory_mb_mean", 0.0) or 0.0), 4),
            }
        )
    return pd.DataFrame(rows)


def export_best_chromosomes(
    runs: Sequence[Dict[str, object]],
    rule_ablation_rec: Optional[Dict[str, object]],
    output_path: Path,
) -> Dict[str, object]:
    """Export decoded best chromosome parameters for each evolutionary family."""
    exported: Dict[str, object] = {}
    targets = ["GA+ANN", "GA+FIS (A)", "GA+FIS (B)", "GA+FIS (C)", "GA+ANFIS (A)", "GA+ANFIS (B)", "GA+ANFIS (C)"]
    mfs_comp = (rule_ablation_rec or {}).get("mfs_comparison", {})
    prune_grids = (rule_ablation_rec or {}).get("pruning_grids", {})

    for key in targets:
        cands = [r for r in runs if r.get("model_key") == key]
        if not cands:
            continue
        best = max(cands, key=lambda r: float(r.get("val_macro_f1", 0.0)))
        entry: Dict[str, object] = {
            "model_key": key,
            "seed": int(best["seed"]),
            "fold": int(best["fold"]),
            "val_macro_f1": float(best["val_macro_f1"]),
            "test_macro_f1": float(best["test_macro_f1"]),
            "best_fitness_val": best.get("best_fitness_val"),
            "trainable_params": best.get("trainable_params"),
            "active_rules": best.get("active_rules"),
            "cache_hit_rate": best.get("cache_hit_rate"),
        }
        if key == "GA+ANN":
            entry["decoded_hyperparameters"] = {
                "units": best.get("units"),
                "activation": best.get("activation"),
                "use_batchnorm": best.get("use_batchnorm"),
                "dropout_rate": best.get("dropout_rate"),
                "learning_rate": best.get("learning_rate"),
            }
        else:
            sys_name = str(best.get("system", ""))
            entry["decoded_hyperparameters"] = {
                "lr": best.get("best_lr"),
                "batch_size": best.get("best_batch_size"),
                "weight_decay": best.get("best_weight_decay"),
            }
            if "best_centers" in best:
                entry["centers"] = best["best_centers"]
                entry["sigmas"] = best["best_sigmas"]
                entry["rule_mask"] = best["best_mask"]
            elif key.startswith("GA+ANFIS") and sys_name in mfs_comp:
                entry["centers"] = mfs_comp[sys_name]["opt_centers"]
                entry["sigmas"] = mfs_comp[sys_name]["opt_sigmas"]
                entry["rule_mask"] = prune_grids[sys_name]["mask"]
        exported[key] = entry

    output_path.write_text(json.dumps(exported, indent=2, ensure_ascii=False), encoding="utf-8")
    return exported


def export_rule_ablation_annex(
    ablation_rows: Sequence[Dict[str, object]],
    csv_path: Path,
    txt_path: Path,
) -> pd.DataFrame:
    """Save final_rule_ablation_report.csv and final_anexo_reglas_optimizadas_ABC.txt."""
    df = pd.DataFrame(ablation_rows)
    if df.empty:
        df = pd.DataFrame(
            columns=[
                "system", "seed", "fold", "rule_id", "crop", "mean_firing_weight",
                "f1_val_full", "f1_val_without_rule", "delta_f1", "impact_category", "rule_text",
            ]
        )
    df.to_csv(csv_path, index=False)

    lines = [
        "==============================================================================",
        "ANEXO DE BASE DE REGLAS OPTIMIZADAS — GA+ANFIS (SISTEMAS A, B Y C)",
        "Evaluación de supresión regla por regla (Leave-One-Rule-Out) en Validation",
        "==============================================================================",
        "",
    ]
    if not df.empty:
        for sys_name, grp in df.groupby("system"):
            grp_s = grp.sort_values(["delta_f1", "mean_firing_weight"], ascending=[False, False])
            n_crit = int((grp_s["impact_category"] == "Crítica").sum())
            n_mod = int((grp_s["impact_category"] == "Moderada").sum())
            n_marg = int((grp_s["impact_category"] == "Marginal/Redundante").sum())
            lines.append(
                f"--- SISTEMA {sys_name} (seed={grp_s['seed'].iloc[0]}, fold={grp_s['fold'].iloc[0]}) | "
                f"Activas={len(grp_s)} | F1_val={grp_s['f1_val_full'].iloc[0]:.4f} | "
                f"Críticas={n_crit}, Moderadas={n_mod}, Marginales={n_marg} ---"
            )
            for _, row in grp_s.iterrows():
                lines.append(
                    f"  [R#{int(row['rule_id']):03d} | {row['crop']} | {row['impact_category']} | "
                    f"w_bar={row['mean_firing_weight']:.4f} | dF1={row['delta_f1']:+.5f}] "
                    f"{row['rule_text']}"
                )
            lines.append("")
    txt_path.write_text("\n".join(lines), encoding="utf-8")
    return df


def build_coverage_report(runs: Sequence[Dict[str, object]], class_names: Sequence[str]) -> pd.DataFrame:
    """Long-form active rules and F1 per crop for the pruned fuzzy models."""
    rows = []
    for run in runs:
        if run.get("family") not in {"GA+FIS", "GA+ANFIS", "FIS Puro", "ANFIS sin GA"}:
            continue
        active = run.get("active_per_class")
        f1 = run.get("test_per_class_f1")
        if active is None or f1 is None:
            continue
        for idx, crop in enumerate(class_names):
            rows.append(
                {
                    "family": run["family"],
                    "system": run.get("system"),
                    "seed": run["seed"],
                    "fold": run["fold"],
                    "crop": crop,
                    "active_rules": int(active[idx]),
                    "test_f1": round(float(f1[idx]), 4),
                    "uncovered": int(active[idx] == 0),
                }
            )
    return pd.DataFrame(rows)


def add_pareto_flag(df: pd.DataFrame, f1_col: str = "val_macro_f1") -> pd.DataFrame:
    """Mark non-dominated points (min rules, max F1)."""
    if df.empty:
        df = df.copy()
        df["pareto_optimal"] = []
        return df
    ordered = df.sort_values(["active_rules", f1_col], ascending=[True, False]).copy()
    best = -np.inf
    flags = {}
    for idx, row in ordered.iterrows():
        if float(row[f1_col]) > best:
            flags[idx] = True
            best = float(row[f1_col])
        else:
            flags[idx] = False
    df = df.copy()
    df["pareto_optimal"] = [bool(flags.get(idx, False)) for idx in df.index]
    return df


def _safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    if len(a) == 0 or np.allclose(a, b):
        return 0.0, 1.0
    try:
        stat, p_value = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        return float(stat), float(p_value)
    except ValueError:
        return 0.0, 1.0


def run_statistical_tests(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Paired Wilcoxon tests plus a Friedman test across the main families."""
    if runs_df.empty:
        return pd.DataFrame(
            columns=["test", "comparison", "n_blocks", "statistic", "p_value", "significant_0.05"]
        )

    pivot = runs_df.pivot_table(
        index=["seed", "fold"],
        columns="model_key",
        values="test_macro_f1",
        aggfunc="mean",
    )
    rows = []

    comparisons = [("MLP Base", "GA+ANN")]
    for system in ("A", "B", "C"):
        comparisons.append((f"FIS Puro ({system})", f"GA+FIS ({system})"))
        comparisons.append((f"ANFIS sin GA ({system})", f"GA+ANFIS ({system})"))

    for left, right in comparisons:
        if left not in pivot.columns or right not in pivot.columns:
            continue
        pair = pivot[[left, right]].dropna()
        stat, p_value = _safe_wilcoxon(pair[left].to_numpy(), pair[right].to_numpy())
        rows.append(
            {
                "test": "Wilcoxon",
                "comparison": f"{left} vs {right}",
                "n_blocks": int(len(pair)),
                "statistic": round(stat, 4),
                "p_value": round(p_value, 6),
                "significant_0.05": bool(p_value < 0.05),
            }
        )

    friedman_keys = [
        "MLP Base",
        "GA+ANN",
        "FIS Puro (B)",
        "GA+FIS (B)",
        "ANFIS sin GA (B)",
        "GA+ANFIS (B)",
    ]
    available = [k for k in friedman_keys if k in pivot.columns]
    if len(available) >= 3:
        block = pivot[available].dropna()
        if len(block) >= 2:
            stat, p_value = friedmanchisquare(
                *[block[column].to_numpy() for column in available]
            )
            rows.append(
                {
                    "test": "Friedman",
                    "comparison": " / ".join(available),
                    "n_blocks": int(len(block)),
                    "statistic": round(float(stat), 4),
                    "p_value": round(float(p_value), 6),
                    "significant_0.05": bool(p_value < 0.05),
                }
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Artifact builder
# ---------------------------------------------------------------------------


def build_artifacts(
    runs: Sequence[Dict[str, object]],
    le: LabelEncoder,
    config: ExperimentConfig,
    tag: str = "final",
) -> Dict[str, object]:
    """Write all final tables, annexes and unified figures, returning their paths."""
    from src.final_figures import (
        plot_class_coverage,
        plot_convergence_multiseed,
        plot_f1_vs_params_log,
        plot_kfold_boxplot,
        plot_learning_curves_base_vs_ga,
        plot_mfs_asymmetric_reconfig_abc,
        plot_multimetric_tradeoff_abc,
        plot_pareto_abc,
        plot_rule_ablation_importance,
        plot_rule_pruning_heatmap_22xK,
        plot_unified_permutation_importance,
        plot_unified_aciertos_por_cultivo,
        plot_unified_thresholds_comparison,
        plot_unified_confusion_matrix,
        plot_unified_false_alarms,
    )
    from src.final_audit import (
        build_master_summary_table,
        compute_permutation_importance,
        compute_thresholds_physical,
        compute_false_alarms,
        extract_confused_pairs,
        audit_inference_cases,
    )

    class_names = list(le.classes_)

    rule_ablation_rec = next(
        (r for r in runs if r.get("family") == "Rule Ablation"), None
    )
    memory_fallback = (rule_ablation_rec or {}).get("memory_fallback", {})

    main_runs = [
        run
        for run in runs
        if run.get("family") not in {"Coverage Ablation", "Rule Ablation"}
        and not str(run.get("model_key", "")).startswith("GA+ANFIS Pareto")
    ]
    runs_df = _runs_dataframe(main_runs, memory_fallback=memory_fallback)
    summary = build_summary(runs_df)
    comparison = build_base_vs_ga_comparison(summary)
    coverage = build_coverage_report(main_runs, class_names)
    tests = run_statistical_tests(runs_df)

    pareto_runs = [
        run
        for run in runs
        if str(run.get("model_key", "")).startswith("GA+ANFIS Pareto")
    ]
    pareto_df = pd.DataFrame(
        [
            {
                "system": run["system"],
                "weights": run.get("weights_tag", ""),
                "seed": run["seed"],
                "fold": run["fold"],
                "active_rules": run["active_rules"],
                "val_macro_f1": run["val_macro_f1"],
                "test_macro_f1": run["test_macro_f1"],
                "trainable_params": run["trainable_params"],
                "uncovered_classes": run.get("uncovered_classes"),
            }
            for run in pareto_runs
        ]
    )
    pareto_df = add_pareto_flag(pareto_df, f1_col="val_macro_f1")

    fig_dir = PROJECT_ROOT / "figures" / "final"
    paths = {
        "by_fold": RESULTS_DIR / "final_kfold_results_by_fold.csv",
        "summary": RESULTS_DIR / "final_summary_mean_std.csv",
        "comparison": RESULTS_DIR / "final_comparacion_directa_base_vs_ga.csv",
        "coverage": RESULTS_DIR / "final_class_coverage_report.csv",
        "pareto": RESULTS_DIR / "final_pareto_front.csv",
        "tests": RESULTS_DIR / "final_statistical_tests.csv",
        "best_chromosomes": RESULTS_DIR / "final_best_chromosomes.json",
        "ablation_csv": RESULTS_DIR / "final_rule_ablation_report.csv",
        "ablation_txt": RESULTS_DIR / "final_anexo_reglas_optimizadas_ABC.txt",
        "boxplot": fig_dir / "final_kfold_boxplot_f1.png",
        "f1_params_log": fig_dir / "final_f1_vs_params_log.png",
        "learning_curves": fig_dir / "final_learning_curves_base_vs_ga.png",
        "pareto_fig": fig_dir / "final_pareto_front_ABC.png",
        "coverage_fig": fig_dir / "final_class_coverage_rice_jute.png",
        "pruning_heatmap": fig_dir / "final_rule_pruning_heatmap_22xK.png",
        "mfs_reconfig": fig_dir / "final_mfs_asymmetric_reconfig_ABC.png",
        "multimetric": fig_dir / "final_multimetric_tradeoff_ABC.png",
        "ablation_fig": fig_dir / "final_rule_ablation_importance.png",
        "convergence_fig": fig_dir / "final_ga_convergence_multiseed.png",
    }

    # Tabla maestra aditiva: Accuracy verificada + columnas normalizadas (src/master_table.py)
    from src.master_table import enrich_by_fold, enrich_comparison, enrich_summary, verify_accuracy

    verify_accuracy(runs_df)
    summary = enrich_summary(summary, runs_df)
    comparison = enrich_comparison(comparison, summary)
    enrich_by_fold(runs_df).to_csv(paths["by_fold"], index=False)
    summary.to_csv(paths["summary"], index=False)
    comparison.to_csv(paths["comparison"], index=False)
    coverage.to_csv(paths["coverage"], index=False)
    pareto_df.to_csv(paths["pareto"], index=False)
    tests.to_csv(paths["tests"], index=False)

    best_chromosomes = export_best_chromosomes(
        main_runs, rule_ablation_rec, paths["best_chromosomes"]
    )
    ablation_df = export_rule_ablation_annex(
        (rule_ablation_rec or {}).get("ablation_rows", []),
        paths["ablation_csv"],
        paths["ablation_txt"],
    )

    # Decision-tree reference for the Pareto figure (same fold as the sweep).
    dt_rows = runs_df[
        (runs_df["family"] == "Decision Tree")
        & (runs_df["seed"] == config.pareto_seed)
        & (runs_df["fold"] == config.pareto_fold)
    ]
    dt_leaves = int(dt_rows["active_rules"].iloc[0]) if not dt_rows.empty else 34
    dt_f1 = float(dt_rows["val_macro_f1"].iloc[0]) if not dt_rows.empty else np.nan

    plot_kfold_boxplot(runs_df, paths["boxplot"])
    plot_f1_vs_params_log(summary, paths["f1_params_log"])
    plot_pareto_abc(pareto_df, dt_leaves, dt_f1, paths["pareto_fig"])
    plot_multimetric_tradeoff_abc(summary, paths["multimetric"])

    # Learning curves (collect from main runs or fallback diagnostics)
    curves_data = dict((rule_ablation_rec or {}).get("diag_curves", {}))
    for mkey in ("MLP Base", "GA+ANN", "ANFIS sin GA (B)", "GA+ANFIS (B)"):
        if not curves_data.get(mkey):
            match = next(
                (r for r in main_runs if r.get("model_key") == mkey and r.get("train_losses")),
                None,
            )
            if match:
                curves_data[mkey] = {
                    "train_losses": match["train_losses"],
                    "val_losses": match["val_losses"],
                    "val_f1s": match["val_f1s"],
                }
    if curves_data:
        plot_learning_curves_base_vs_ga(curves_data, paths["learning_curves"])

    ablation = next(
        (
            run
            for run in runs
            if run.get("family") == "Coverage Ablation" and "source" in run
        ),
        None,
    )
    if ablation is None:
        ablation = next(
            (run for run in runs if run.get("family") == "Coverage Ablation"), None
        )
    if ablation is not None:
        plot_class_coverage(ablation, class_names, paths["coverage_fig"])

    pruning_grids = (rule_ablation_rec or {}).get("pruning_grids", {})
    if pruning_grids:
        plot_rule_pruning_heatmap_22xK(pruning_grids, class_names, paths["pruning_heatmap"])

    mfs_comp = (rule_ablation_rec or {}).get("mfs_comparison", {})
    if mfs_comp:
        plot_mfs_asymmetric_reconfig_abc(mfs_comp, paths["mfs_reconfig"])

    if not ablation_df.empty:
        plot_rule_ablation_importance(ablation_df, paths["ablation_fig"])

    convergence = [
        run.get("best_fitness_history")
        for run in runs
        if run.get("model_key") == "GA+ANFIS (B)"
    ]
    convergence = [h for h in convergence if h]
    if convergence:
        plot_convergence_multiseed(convergence, paths["convergence_fig"])

    # ============================================================
    # EXTENSIÓN DE EXPLICABILIDAD: 5 módulos adicionales
    # ============================================================
    # Carga cromosomas persistidos desde final_best_chromosomes.json + final_runs_<tag>.json
    chrom_map = load_ga_chromosomes_from_checkpoint(tag=tag)

    # Identificar (seed, fold) con cromosoma GA+ANFIS (B) completo disponible.
    # En --mode full todos los (fold, seed) tienen best_centers/best_sigmas/best_mask;
    # en --tag final_standard se selecciona automáticamente el (seed, fold) ganador
    # de GA+ANFIS (B) en final_best_chromosomes.json (ej. seed=10, fold=4).
    ga_b_entries = [
        (fold_i, seed_i, chrom)
        for (fold_i, seed_i, sys_k), chrom in chrom_map.items()
        if sys_k == "B"
        and chrom.get("centers") is not None
        and chrom.get("sigmas") is not None
        and (chrom.get("rule_mask") is not None or chrom.get("mask") is not None)
    ]
    ga_b_entries.sort(key=lambda item: (item[1], item[0]))

    best_b_info = best_chromosomes.get("GA+ANFIS (B)") if isinstance(best_chromosomes, dict) else None
    if not ga_b_entries and isinstance(best_b_info, dict) and best_b_info.get("centers") is not None:
        ga_b_entries = [
            (
                int(best_b_info["fold"]),
                int(best_b_info["seed"]),
                {
                    "hyper": best_b_info.get("decoded_hyperparameters", {}),
                    "centers": best_b_info.get("centers"),
                    "sigmas": best_b_info.get("sigmas"),
                    "rule_mask": best_b_info.get("rule_mask", best_b_info.get("mask")),
                    "mask": best_b_info.get("rule_mask", best_b_info.get("mask")),
                },
            )
        ]

    if ga_b_entries:
        folds_ext, le_folds = make_stratified_folds(
            n_splits=config.n_splits,
            seed=config.split_seed,
            scale=True,
        )
        fold_lookup = {f.fold: f for f in folds_ext}
        n_classes = len(le_folds.classes_)

        # Acumuladores multi-fold / multi-semilla para los módulos 2-5
        perm_by_model: Dict[str, List[np.ndarray]] = {}
        perm_std_by_model: Dict[str, List[np.ndarray]] = {}
        audit_acc: Dict[Tuple[str, str], Dict[str, List[float]]] = {}
        cm_accum: Dict[str, np.ndarray] = {
            "FIS Puro B": np.zeros((n_classes, n_classes), dtype=np.int64),
            "ANFIS sin GA B": np.zeros((n_classes, n_classes), dtype=np.int64),
            "GA+ANFIS B": np.zeros((n_classes, n_classes), dtype=np.int64),
        }
        fa_per_run: Dict[Tuple[str, str], Dict[str, List[float]]] = {}
        thresholds_runs: Dict[str, List[pd.DataFrame]] = {
            "FIS Puro B": [],
            "ANFIS sin GA B": [],
            "GA+ANFIS B": [],
        }

        ref_models = None
        ref_seed = ga_b_entries[0][1]
        ref_fold = ga_b_entries[0][0]
        if isinstance(best_b_info, dict):
            ref_seed = int(best_b_info.get("seed", ref_seed))
            ref_fold = int(best_b_info.get("fold", ref_fold))

        for fold_i, seed_i, ga_b_chrom in ga_b_entries:
            split_i = fold_lookup[fold_i]
            # Buscar cromosoma GA+ANN para el mismo (fold, seed), con fallback al ganador global
            ga_ann_chrom = chrom_map.get((fold_i, seed_i, "ANN"))
            if ga_ann_chrom is None and isinstance(best_chromosomes, dict):
                ann_entry = best_chromosomes.get("GA+ANN")
                if isinstance(ann_entry, dict):
                    ga_ann_chrom = ann_entry

            models_i = reconstruct_fold_models(
                split_i,
                seed=seed_i,
                ga_chromosome_b=ga_b_chrom,
                ga_ann_chromosome=ga_ann_chrom,
                epochs_final=config.epochs_anfis_final,
            )

            # Compuerta obligatoria de fidelidad histórica (F1 y Accuracy)
            hist_map = {
                "MLP Base": "mlp",
                "GA+ANN": "ga_ann",
                "FIS Puro (B)": "fis_b",
                "ANFIS sin GA (B)": "anfis_b",
                "GA+ANFIS (B)": "ga_anfis_b",
            }
            historical: Dict[str, float] = {}
            sub_df = runs_df[(runs_df["fold"] == fold_i) & (runs_df["seed"] == seed_i)]
            for _, row in sub_df.iterrows():
                prefix = hist_map.get(str(row.get("model_key", "")))
                if prefix:
                    historical[f"{prefix}_f1"] = float(row["test_macro_f1"])
                    historical[f"{prefix}_acc"] = float(row["test_accuracy"])

            if historical:
                validate_fidelity(models_i, historical)
                print(
                    f"✓ Fidelidad histórica validada (F1 y Accuracy) para fold={fold_i}, seed={seed_i}"
                )

            if (fold_i == ref_fold and seed_i == ref_seed) or ref_models is None:
                ref_models = models_i

            # ---- Módulo 2: Permutation Importance (5 modelos representativos, 20 reps) ----
            scaler_i = split_i.scaler if split_i.scaler is not None else MinMaxScaler().fit(split_i.X_train)
            model_specs = [
                ("Random Forest", models_i.rf_model, lambda m, X, sc=scaler_i: m.predict(sc.transform(X).astype(np.float32))),
                ("GA+ANN", models_i.ga_ann_model, lambda m, X, sc=scaler_i: _predict_torch(m, sc.transform(X).astype(np.float32))),
                ("FIS Puro B", models_i.fis_b, None),
                ("ANFIS sin GA B", models_i.anfis_b, None),
                ("GA+ANFIS B", models_i.ga_anfis_b, None),
            ]
            for m_label, m_obj, p_fn in model_specs:
                if m_obj is None:
                    continue
                imp_m, imp_s = compute_permutation_importance(
                    m_obj,
                    models_i.X_test,
                    models_i.y_test,
                    n_repeats=20,
                    seed=seed_i,
                    predict_fn=p_fn,
                )
                perm_by_model.setdefault(m_label, []).append(imp_m)
                perm_std_by_model.setdefault(m_label, []).append(imp_s)

            # ---- Módulos 3 y 5: Auditoría por cultivo, balance de CM y falsas alarmas ----
            preds_map = {
                "FIS Puro B": models_i.fis_b.predict(models_i.X_test),
                "ANFIS sin GA B": _predict_torch(models_i.anfis_b, models_i.X_test),
                "GA+ANFIS B": _predict_torch(models_i.ga_anfis_b, models_i.X_test),
            }
            rule_cls_np = models_i.ga_anfis_b.rule_classes.cpu().numpy()
            mask_np = models_i.ga_mask > 0.5
            # Verificar cobertura 100 % en GA+ANFIS B
            uncov_i = sum(1 for c in range(n_classes) if int(np.sum((rule_cls_np == c) & mask_np)) == 0)
            assert uncov_i == 0, f"GA+ANFIS B dejó {uncov_i} clases sin cobertura en fold={fold_i}, seed={seed_i}"

            for m_label, y_pred in preds_map.items():
                cm_i = confusion_matrix(models_i.y_test, y_pred, labels=range(n_classes))
                # Aserción de balance de matriz de confusión (TP_c + FN_c == 20 y sum(FP) == 440 - sum(TP))
                tp_vec = np.diag(cm_i)
                fn_vec = cm_i.sum(axis=1) - tp_vec
                fp_vec = cm_i.sum(axis=0) - tp_vec
                assert np.all(tp_vec + fn_vec == 20), f"Desbalance TP+FN!=20 en {m_label} fold={fold_i}"
                assert int(fp_vec.sum()) == int(len(models_i.y_test) - tp_vec.sum()), (
                    f"Desbalance sum(FP) en {m_label} fold={fold_i}"
                )
                cm_accum[m_label] += cm_i

                fa_i = compute_false_alarms(cm_i)
                for _, frow in fa_i.iterrows():
                    c_idx = int(frow["cultivo_idx"])
                    c_name = str(le_folds.classes_[c_idx])
                    n_r = 5 if m_label != "GA+ANFIS B" else int(np.sum((rule_cls_np == c_idx) & mask_np))
                    a_rec = audit_acc.setdefault(
                        (c_name, m_label),
                        {"tp": [], "fn": [], "recall": [], "rules": []},
                    )
                    a_rec["tp"].append(float(frow["TP"]))
                    a_rec["fn"].append(float(frow["FN"]))
                    a_rec["recall"].append(float(frow["Recall"]))
                    a_rec["rules"].append(float(n_r))

                    f_rec = fa_per_run.setdefault(
                        (c_name, m_label),
                        {"TP": [], "FN": [], "FP": [], "FPR_pct": [], "Precision": [], "Recall": []},
                    )
                    for k_col in ("TP", "FN", "FP", "FPR_pct", "Precision", "Recall"):
                        f_rec[k_col].append(float(frow[k_col]))

            # ---- Módulo 4: Umbrales físicos (3 etapas, ordenamiento post-hoc en copia) ----
            fis_c, fis_s = build_uniform_mfs(5)
            anfis_c = models_i.anfis_b.centers_phys.detach().cpu().numpy().copy()
            anfis_s = models_i.anfis_b.sigmas_phys.detach().cpu().numpy().copy()
            thresholds_runs["FIS Puro B"].append(compute_thresholds_physical(fis_c, fis_s))
            thresholds_runs["ANFIS sin GA B"].append(compute_thresholds_physical(anfis_c, anfis_s))
            thresholds_runs["GA+ANFIS B"].append(
                compute_thresholds_physical(models_i.ga_centers, models_i.ga_sigmas)
            )

        # ---- Exportar Módulo 2: Permutation Importance ----
        perm_rows = []
        for m_label, arr_list in perm_by_model.items():
            mat = np.vstack(arr_list)  # (n_runs, 7)
            std_mat = np.vstack(perm_std_by_model[m_label])
            mean_imp = mat.mean(axis=0)
            std_imp = mat.std(axis=0, ddof=0) if len(arr_list) > 1 else std_mat[0]
            for feat_idx, feat in enumerate(FEATURE_COLS):
                perm_rows.append({
                    "feature": feat,
                    "model": m_label,
                    "importance_mean": round(float(mean_imp[feat_idx]), 6),
                    "importance_std": round(float(std_imp[feat_idx]), 6),
                    "n_folds_evaluated": len(arr_list),
                })
        perm_df = pd.DataFrame(perm_rows)
        perm_path = RESULTS_DIR / "final_comparativa_permutation_importance.csv"
        perm_df.to_csv(perm_path, index=False)
        perm_fig_path = FIGURES_DIR / "final_comparativa_permutation_importance.png"
        plot_unified_permutation_importance(perm_df, perm_fig_path)

        # ---- Exportar Módulo 3: Auditoría por cultivo, pares confundidos y casos frontera ----
        audit_rows = []
        for c_name in le_folds.classes_:
            for m_label in ("FIS Puro B", "ANFIS sin GA B", "GA+ANFIS B"):
                rec = audit_acc[(str(c_name), m_label)]
                audit_rows.append({
                    "crop": str(c_name),
                    "model": m_label,
                    "TP_mean": round(float(np.mean(rec["tp"])), 2),
                    "TP_std": round(float(np.std(rec["tp"], ddof=0)), 2),
                    "FN_mean": round(float(np.mean(rec["fn"])), 2),
                    "FN_std": round(float(np.std(rec["fn"], ddof=0)), 2),
                    "recall_mean": round(float(np.mean(rec["recall"])), 4),
                    "recall_std": round(float(np.std(rec["recall"], ddof=0)), 4),
                    "n_rules_active": round(float(np.mean(rec["rules"])), 2),
                    "n_folds_evaluated": len(rec["recall"]),
                })
        audit_df = pd.DataFrame(audit_rows)
        audit_path = RESULTS_DIR / "final_auditoria_aciertos_fallas_por_cultivo.csv"
        audit_df.to_csv(audit_path, index=False)

        cm_ga_total = cm_accum["GA+ANFIS B"]
        confused_rows = []
        for i in range(n_classes):
            for j in range(n_classes):
                if i != j and cm_ga_total[i, j] > 0:
                    from src.final_audit import _agronomic_diagnosis
                    r_crop = str(le_folds.classes_[i])
                    p_crop = str(le_folds.classes_[j])
                    confused_rows.append({
                        "Cultivo_Real": r_crop,
                        "Cultivo_Predicho": p_crop,
                        "Conteo_Fallas": int(cm_ga_total[i, j]),
                        "Diagnostico_Agronomico": _agronomic_diagnosis(r_crop, p_crop),
                    })
        confused_df = (
            pd.DataFrame(confused_rows).sort_values("Conteo_Fallas", ascending=False).reset_index(drop=True)
            if confused_rows
            else pd.DataFrame(columns=["Cultivo_Real", "Cultivo_Predicho", "Conteo_Fallas", "Diagnostico_Agronomico"])
        )
        confused_path = RESULTS_DIR / "final_pares_confundidos_test.csv"
        confused_df.to_csv(confused_path, index=False)

        inference_audits = audit_inference_cases(ref_models)
        audit_cases_path = RESULTS_DIR / "final_casos_inferencia_auditados.json"
        audit_cases_path.write_text(
            json.dumps(inference_audits, indent=2, default=str, ensure_ascii=False),
            encoding="utf-8",
        )

        aciertos_fig_path = FIGURES_DIR / "final_aciertos_por_cultivo_fis_vs_anfis.png"
        plot_unified_aciertos_por_cultivo(audit_df, aciertos_fig_path)

        # ---- Exportar Módulo 4: Umbrales físicos consolidados ----
        thresholds_agg_dfs: Dict[str, pd.DataFrame] = {}
        all_thresholds = []
        for m_label, df_list in thresholds_runs.items():
            concat_df = pd.concat(df_list, ignore_index=True)
            agg = (
                concat_df.groupby(["feature", "label"], sort=False, as_index=False)
                .agg(
                    center=("center", "mean"),
                    center_std=("center", lambda s: float(np.std(s, ddof=0))),
                    sigma=("sigma", "mean"),
                    sigma_std=("sigma", lambda s: float(np.std(s, ddof=0))),
                    x_inf_05=("x_inf_05", "mean"),
                    x_sup_05=("x_sup_05", "mean"),
                    x_star_next=("x_star_next", "mean"),
                    x_star_std=("x_star_next", lambda s: float(np.std(s.dropna(), ddof=0)) if s.notna().any() else np.nan),
                )
            )
            for col in ("center", "center_std", "sigma", "sigma_std", "x_inf_05", "x_sup_05", "x_star_next", "x_star_std"):
                agg[col] = agg[col].round(4)
            thresholds_agg_dfs[m_label] = agg
            agg_copy = agg.copy()
            agg_copy["model"] = m_label
            agg_copy["n_folds_evaluated"] = len(df_list)
            all_thresholds.append(agg_copy)
        thresholds_all_df = pd.concat(all_thresholds, ignore_index=True)
        thresholds_path = RESULTS_DIR / "final_umbrales_fisicos_sin_vs_con_ga.csv"
        thresholds_all_df.to_csv(thresholds_path, index=False)

        umbrales_fig_path = FIGURES_DIR / "final_umbrales_comparativos_top_variables.png"
        plot_unified_thresholds_comparison(thresholds_agg_dfs, umbrales_fig_path)

        # ---- Exportar Módulo 5: Matriz de Confusión 22x22 y Falsas Alarmas ----
        cm_fig_path = FIGURES_DIR / "final_anfis_pygad_confusion_matrix.png"
        n_eval_samples = int(cm_ga_total.sum())
        plot_unified_confusion_matrix(
            cm_ga_total,
            le_folds,
            cm_fig_path,
            title=f"Matriz de Confusión GA+ANFIS B (22×22, N={n_eval_samples}, seed={ref_seed}, fold={ref_fold})",
        )

        fa_rows = []
        for m_label in ("FIS Puro B", "ANFIS sin GA B", "GA+ANFIS B"):
            for c_idx, c_name in enumerate(le_folds.classes_):
                rec = fa_per_run[(str(c_name), m_label)]
                fa_rows.append({
                    "cultivo_idx": c_idx,
                    "crop": str(c_name),
                    "model": m_label,
                    "TP": int(round(float(np.sum(rec["TP"])))),
                    "TP_mean": round(float(np.mean(rec["TP"])), 2),
                    "TP_std": round(float(np.std(rec["TP"], ddof=0)), 2),
                    "FN": int(round(float(np.sum(rec["FN"])))),
                    "FN_mean": round(float(np.mean(rec["FN"])), 2),
                    "FP": int(round(float(np.sum(rec["FP"])))),
                    "FP_mean": round(float(np.mean(rec["FP"])), 2),
                    "FP_std": round(float(np.std(rec["FP"], ddof=0)), 2),
                    "FPR_pct": round(float(np.mean(rec["FPR_pct"])), 4),
                    "FPR_std": round(float(np.std(rec["FPR_pct"], ddof=0)), 4),
                    "Precision": round(float(np.mean(rec["Precision"])), 4),
                    "Precision_std": round(float(np.std(rec["Precision"], ddof=0)), 4),
                    "Recall": round(float(np.mean(rec["Recall"])), 4),
                    "n_folds_evaluated": len(rec["FP"]),
                })
        false_alarm_all = (
            pd.DataFrame(fa_rows)
            .sort_values(["FP_mean", "FPR_pct"], ascending=[False, False])
            .reset_index(drop=True)
        )
        false_alarm_path = RESULTS_DIR / "final_falsas_alarmas_por_cultivo.csv"
        false_alarm_all.to_csv(false_alarm_path, index=False)

        fa_fig_path = FIGURES_DIR / "final_falsas_alarmas_por_cultivo.png"
        plot_unified_false_alarms(false_alarm_all, fa_fig_path)

        # ---- Etapa 1 (disco local, NO mostrar en notebook): 66 figuras individuales por cultivo ----
        from src.final_crop_figures import generate_all_crop_figures
        generate_all_crop_figures(ref_models, output_base=PROJECT_ROOT / "figures" / "por_cultivo")

        # Actualizar tabla maestra persistida por tag
        master_summary = build_master_summary_table(runs_df, tag=tag)

        extended_paths = {
            "permutation_importance_csv": str(perm_path),
            "permutation_importance_fig": str(perm_fig_path),
            "auditoria_cultivo_csv": str(audit_path),
            "pares_confundidos_csv": str(confused_path),
            "casos_inferencia_json": str(audit_cases_path),
            "aciertos_cultivo_fig": str(aciertos_fig_path),
            "umbrales_csv": str(thresholds_path),
            "umbrales_fig": str(umbrales_fig_path),
            "confusion_matrix_fig": str(cm_fig_path),
            "false_alarms_csv": str(false_alarm_path),
            "false_alarms_fig": str(fa_fig_path),
            "master_summary_csv": str(RESULTS_DIR / f"final_master_summary_{tag}.csv"),
        }
        paths.update(extended_paths)

    return {
        "tag": tag,
        "runs": runs,
        "runs_df": runs_df,
        "summary": summary,
        "comparison": comparison,
        "coverage": coverage,
        "tests": tests,
        "pareto": pareto_df,
        "ablation": ablation,
        "rule_ablation_df": ablation_df,
        "best_chromosomes": best_chromosomes,
        "paths": {k: str(v) for k, v in paths.items()},
        "class_names": class_names,
    }


# ---------------------------------------------------------------------------
# Convenience entry point
# ---------------------------------------------------------------------------


def config_from_mode(mode: str) -> ExperimentConfig:
    """Return the preset configuration for ``fast``, ``standard`` or ``full``."""
    presets = {
        "fast": ExperimentConfig.fast,
        "standard": ExperimentConfig.standard,
        "full": ExperimentConfig.full,
    }
    if mode not in presets:
        raise ValueError(f"Unknown mode {mode!r}; use fast, standard or full")
    return presets[mode]()


def run_from_mode(
    mode: str = "standard",
    tag: Optional[str] = None,
    force: bool = False,
    **overrides,
) -> Dict[str, object]:
    """Build a config from ``mode`` and run the pipeline."""
    config = config_from_mode(mode).with_overrides(**overrides)
    return run_final_pipeline(
        config, tag=tag or f"final_{config.mode}", force=force
    )
