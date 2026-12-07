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

import json
import os
import time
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


def _inference_time_ms(predict_fn: Callable[[np.ndarray], np.ndarray], X: np.ndarray) -> float:
    t0 = time.perf_counter()
    predict_fn(X)
    return ((time.perf_counter() - t0) * 1000.0) / max(1, len(X))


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
    active_per_class: Optional[Sequence[int]] = None,
    extra: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Build one flat, JSON-serialisable result row."""
    reduction = 0.0
    if initial_rules:
        reduction = 100.0 * (1.0 - float(active_rules or 0) / float(initial_rules))

    record: Dict[str, object] = {
        "model_key": model_key,
        "family": family,
        "system": system,
        "seed": int(seed),
        "fold": int(fold),
        "num_terms": num_terms,
        "initial_rules": initial_rules,
        "active_rules": active_rules,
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
        inference_ms_per_sample=_inference_time_ms(
            lambda X: predict_classifier(model, X), split.X_test_scaled
        ),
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
        inference_ms_per_sample=_inference_time_ms(model.predict, split.X_test),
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
        inference_ms_per_sample=_inference_time_ms(fis.predict, split.X_test),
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
        inference_ms_per_sample=_inference_time_ms(
            lambda X: _predict_torch(model, X), split.X_test
        ),
        active_per_class=active,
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
            return cache[key][0]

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
        return float(fitness)

    def on_generation(ga_instance: pygad.GA) -> None:
        fits = np.asarray(ga_instance.last_generation_fitness, dtype=np.float64)
        best_hist.append(float(fits.max()))
        mean_hist.append(float(fits.mean()))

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
        inference_ms_per_sample=_inference_time_ms(
            lambda X: predict_classifier(final_model, X), split.X_test_scaled
        ),
        extra={
            "units": "x".join(str(u) for u in best_cfg["units"]),
            "activation": best_cfg["activation"],
            "use_batchnorm": int(best_cfg["use_batchnorm"]),
            "dropout_rate": round(float(best_cfg["dropout_rate"]), 4),
            "learning_rate": round(float(best_cfg["lr"]), 6),
            "best_fitness_val": round(float(best_fitness), 4),
            "ga_time_s": round(ga_time, 2),
            "best_fitness_history": [round(x, 5) for x in best_hist],
            "mean_fitness_history": [round(x, 5) for x in mean_hist],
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
    best_hist: List[float] = []
    mean_hist: List[float] = []

    def fitness_func(ga_instance, solution, solution_idx) -> float:
        key = tuple(np.round(np.asarray(solution, dtype=np.float64), 4))
        if key in cache:
            return cache[key]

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
        inference_ms_per_sample=_inference_time_ms(fis.predict, split.X_test),
        active_per_class=active_per_class,
        extra={
            "best_fitness_val": round(float(best_fitness), 4),
            "ga_time_s": round(ga_time, 2),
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
            return cache[key]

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
        return float(fitness)

    def on_generation(ga_instance: pygad.GA) -> None:
        for i in range(ga_instance.population.shape[0]):
            _, _, _, _, _, rep_vec, _ = codec.decode_with_info(ga_instance.population[i])
            ga_instance.population[i] = rep_vec
        fits = np.asarray(ga_instance.last_generation_fitness, dtype=np.float64)
        valid = fits[fits > -50.0]
        best_hist.append(float(fits.max()))
        mean_hist.append(float(valid.mean()) if len(valid) else float(fits.mean()))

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
        inference_ms_per_sample=_inference_time_ms(
            lambda X: _predict_torch(final_model, X), split.X_test
        ),
        active_per_class=active_per_class,
        extra={
            "weights_tag": "/".join(f"{w:.2f}" for w in weights),
            "best_lr": round(float(best_hyper["lr"]), 6),
            "best_batch_size": int(best_hyper["batch_size"]),
            "best_weight_decay": round(float(best_hyper["weight_decay"]), 7),
            "best_fitness_val": round(float(best_fitness), 4),
            "ga_time_s": round(ga_time, 2),
            "uncovered_before_repair": int(best_info["uncovered_before"] or 0),
            "reactivated_rules": len(best_info["reactivated"]),
            "best_fitness_history": [round(x, 5) for x in best_hist],
            "mean_fitness_history": [round(x, 5) for x in mean_hist],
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

    artifacts = build_artifacts(checkpoint.runs, le, config, tag=tag)
    artifacts["checkpoint_path"] = str(checkpoint.path)
    return artifacts


# ---------------------------------------------------------------------------
# Tables, Pareto front and statistical tests
# ---------------------------------------------------------------------------


def _runs_dataframe(runs: Sequence[Dict[str, object]]) -> pd.DataFrame:
    rows = []
    for run in runs:
        if "fold" not in run:
            continue
        row = {k: v for k, v in run.items() if not isinstance(v, (list, dict))}
        rows.append(row)
    return pd.DataFrame(rows)


def build_summary(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate every numeric metric as mean ± std across folds and seeds."""
    metrics = [
        "val_accuracy",
        "val_macro_f1",
        "val_weighted_f1",
        "test_accuracy",
        "test_macro_f1",
        "test_weighted_f1",
        "active_rules",
        "rule_reduction_pct",
        "trainable_params",
        "train_time_s",
        "inference_ms_per_sample",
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
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["family", "system_label"]).reset_index(drop=True)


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
    """Write the five final tables, the four figures and return their paths."""
    from src.final_figures import (
        plot_class_coverage,
        plot_convergence_multiseed,
        plot_kfold_boxplot,
        plot_pareto_abc,
    )

    class_names = list(le.classes_)

    main_runs = [
        run
        for run in runs
        if run.get("family") != "Coverage Ablation"
        and not str(run.get("model_key", "")).startswith("GA+ANFIS Pareto")
    ]
    runs_df = _runs_dataframe(main_runs)
    summary = build_summary(runs_df)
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

    paths = {
        "by_fold": RESULTS_DIR / f"final_kfold_results_by_fold.csv",
        "summary": RESULTS_DIR / f"final_summary_mean_std.csv",
        "coverage": RESULTS_DIR / f"final_class_coverage_report.csv",
        "pareto": RESULTS_DIR / f"final_pareto_front.csv",
        "tests": RESULTS_DIR / f"final_statistical_tests.csv",
        "boxplot": PROJECT_ROOT / "figures" / "final" / "final_kfold_boxplot_f1.png",
        "pareto_fig": PROJECT_ROOT / "figures" / "final" / "final_pareto_front_ABC.png",
        "coverage_fig": PROJECT_ROOT / "figures" / "final" / "final_class_coverage_rice_jute.png",
        "convergence_fig": PROJECT_ROOT / "figures" / "final" / "final_ga_convergence_multiseed.png",
    }

    runs_df.to_csv(paths["by_fold"], index=False)
    summary.to_csv(paths["summary"], index=False)
    coverage.to_csv(paths["coverage"], index=False)
    pareto_df.to_csv(paths["pareto"], index=False)
    tests.to_csv(paths["tests"], index=False)

    # Decision-tree reference for the Pareto figure (same fold as the sweep).
    dt_rows = runs_df[
        (runs_df["family"] == "Decision Tree")
        & (runs_df["seed"] == config.pareto_seed)
        & (runs_df["fold"] == config.pareto_fold)
    ]
    dt_leaves = int(dt_rows["active_rules"].iloc[0]) if not dt_rows.empty else 34
    dt_f1 = float(dt_rows["val_macro_f1"].iloc[0]) if not dt_rows.empty else np.nan

    plot_kfold_boxplot(runs_df, paths["boxplot"])
    plot_pareto_abc(pareto_df, dt_leaves, dt_f1, paths["pareto_fig"])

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

    convergence = [
        run.get("best_fitness_history")
        for run in runs
        if run.get("model_key") == "GA+ANFIS (B)"
    ]
    convergence = [h for h in convergence if h]
    if convergence:
        plot_convergence_multiseed(convergence, paths["convergence_fig"])

    return {
        "runs": runs,
        "runs_df": runs_df,
        "summary": summary,
        "coverage": coverage,
        "tests": tests,
        "pareto": pareto_df,
        "ablation": ablation,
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
