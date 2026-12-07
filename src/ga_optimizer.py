"""Evolutionary optimization of ANFIS (hyperparameters, MF geometry, rule pruning) via PyGAD.

Strictly isolates Test from evolution: fitness is evaluated ONLY on Validation
after training each candidate for `epochs_fast` epochs on Train. The best
chromosome is retrained from scratch for `epochs_final` epochs before Test evaluation.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pygad
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.anfis_pytorch import ANFISNetwork, train_anfis
from src.coverage import active_rules_per_class, repair_full_class_coverage
from src.data_loader import FEATURE_COLS, PROJECT_ROOT, load_data
from src.explainability import (
    build_pareto_from_results,
    extract_readable_rules,
    plot_ga_convergence,
    plot_mfs_before_after,
)
from src.fis_sugeno import (
    SYSTEM_CONFIGS,
    build_uniform_mfs,
    generate_rules_by_clustering,
    generate_rules_with_weights,
    get_universe_bounds,
)

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures" / "avance1"

BATCH_CHOICES = [16, 32, 64, 128]


def parse_weights(w_str: str) -> Tuple[float, float, float]:
    parts = [float(x.strip()) for x in w_str.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 weights 'w1,w2,w3', got: {w_str}")
    return parts[0], parts[1], parts[2]


def repair_monotonic_centers(
    centers: np.ndarray,
    u_min: np.ndarray,
    u_max: np.ndarray,
    min_gap_ratio: float = 0.02,
) -> np.ndarray:
    """Repair centers (7, K) to be strictly monotonic within [U_min, U_max]."""
    repaired = np.clip(centers.copy(), u_min[:, None], u_max[:, None])
    widths = u_max - u_min
    num_feat, k_terms = repaired.shape

    for i in range(num_feat):
        delta = min_gap_ratio * widths[i]
        c = np.sort(repaired[i])
        c[0] = max(c[0], u_min[i])
        for j in range(1, k_terms):
            if c[j] < c[j - 1] + delta:
                c[j] = c[j - 1] + delta
        if c[-1] > u_max[i]:
            c[-1] = u_max[i]
            for j in range(k_terms - 2, -1, -1):
                if c[j] > c[j + 1] - delta:
                    c[j] = c[j + 1] - delta
        repaired[i] = np.clip(c, u_min[i], u_max[i])
    return repaired.astype(np.float32)


class ChromosomeCodec:
    """Encode, decode, and repair the 3-block ANFIS-GA chromosome."""

    def __init__(
        self,
        num_terms: int,
        num_rules: int,
        rule_classes: Optional[np.ndarray] = None,
        enforce_full_class_coverage: bool = False,
        rule_priorities: Optional[np.ndarray] = None,
        num_classes: int = 22,
    ) -> None:
        self.num_features = len(FEATURE_COLS)
        self.num_terms = num_terms
        self.num_rules = num_rules
        self.u_min, self.u_max = get_universe_bounds()
        self.widths = self.u_max - self.u_min
        self.sigma_min = 0.02 * self.widths
        self.sigma_max = 0.50 * self.widths

        # Optional per-class coverage machinery (Tarea 1 of the final block).
        self.rule_classes = (
            None if rule_classes is None else np.asarray(rule_classes, dtype=np.int64).ravel()
        )
        if self.rule_classes is not None and len(self.rule_classes) != num_rules:
            raise ValueError("rule_classes must have one entry per rule")
        self.enforce_full_class_coverage = bool(enforce_full_class_coverage)
        self.rule_priorities = (
            None if rule_priorities is None else np.asarray(rule_priorities, dtype=np.float64).ravel()
        )
        self.num_classes = int(num_classes)

        # Gene index slices
        self.n_hyper = 3
        self.n_centers = self.num_features * self.num_terms
        self.n_sigmas = self.num_features * self.num_terms
        self.n_mask = self.num_rules
        self.num_genes = self.n_hyper + self.n_centers + self.n_sigmas + self.n_mask

        self.c_start = self.n_hyper
        self.s_start = self.c_start + self.n_centers
        self.m_start = self.s_start + self.n_sigmas

    def build_gene_specs(self) -> Tuple[List[Dict], List]:
        """Return (gene_space, gene_type) lists for PyGAD."""
        gene_space: List = [
            {"low": -4.0, "high": -2.0},     # log10(lr) -> [1e-4, 1e-2]
            [0, 1, 2, 3],                    # batch_size index
            {"low": -6.0, "high": -2.0},     # log10(weight_decay) -> [1e-6, 1e-2]
        ]
        gene_type: List = [float, int, float]

        for i in range(self.num_features):
            for _ in range(self.num_terms):
                gene_space.append({"low": float(self.u_min[i]), "high": float(self.u_max[i])})
                gene_type.append(float)

        for i in range(self.num_features):
            for _ in range(self.num_terms):
                gene_space.append({"low": float(self.sigma_min[i]), "high": float(self.sigma_max[i])})
                gene_type.append(float)

        for _ in range(self.num_rules):
            gene_space.append([0, 1])
            gene_type.append(int)

        return gene_space, gene_type

    def decode_with_info(
        self, solution: np.ndarray
    ) -> Tuple[Dict, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, Dict]:
        """Decode a chromosome and report the before/after class coverage.

        Returns the same six values as :meth:`decode_and_repair` plus an ``info``
        dictionary with the per-class active rules before and after the optional
        coverage repair.  Keeping the diagnostics separate lets the final
        experiments compare raw pruning against the repaired mask without
        changing the historical API.
        """
        sol = np.asarray(solution, dtype=np.float64).copy()
        p_invalid = 0.0

        if np.isnan(sol).any() or np.isinf(sol).any():
            p_invalid += 1.0
            sol = np.nan_to_num(sol, nan=0.0, posinf=0.0, neginf=0.0)

        # Block 1: Hyperparameters
        log_lr = float(np.clip(sol[0], -4.0, -2.0))
        batch_idx = int(np.clip(np.round(sol[1]), 0, len(BATCH_CHOICES) - 1))
        log_l2 = float(np.clip(sol[2], -6.0, -2.0))
        hyper = {
            "lr": 10.0 ** log_lr,
            "batch_size": BATCH_CHOICES[batch_idx],
            "weight_decay": 10.0 ** log_l2,
        }

        # Block 2: MF Geometry
        raw_c = sol[self.c_start : self.s_start].reshape(self.num_features, self.num_terms)
        raw_s = sol[self.s_start : self.m_start].reshape(self.num_features, self.num_terms)

        centers = repair_monotonic_centers(raw_c, self.u_min, self.u_max)
        sigmas = np.clip(raw_s, self.sigma_min[:, None], self.sigma_max[:, None]).astype(np.float32)

        # Verify strict monotonicity after repair
        for i in range(self.num_features):
            if np.any(np.diff(centers[i]) <= 0.0):
                p_invalid += 1.0

        # Block 3: Binary rule mask
        raw_m = np.round(sol[self.m_start :]).astype(np.int64)
        raw_m = np.clip(raw_m, 0, 1)
        if int(raw_m.sum()) < 1:
            p_invalid += 1.0
            raw_m[0] = 1

        active_before = None
        reactivated: list[int] = []
        if self.rule_classes is not None:
            active_before = active_rules_per_class(
                raw_m, self.rule_classes, self.num_classes
            )
            if self.enforce_full_class_coverage:
                raw_m, reactivated = repair_full_class_coverage(
                    raw_m,
                    self.rule_classes,
                    num_classes=self.num_classes,
                    priorities=self.rule_priorities,
                )

        mask = raw_m.astype(np.float32)
        active_after = (
            None
            if self.rule_classes is None
            else active_rules_per_class(raw_m, self.rule_classes, self.num_classes)
        )
        info = {
            "active_before": active_before,
            "active_after": active_after,
            "reactivated": reactivated,
            "uncovered_before": (
                None if active_before is None else int(np.count_nonzero(active_before == 0))
            ),
            "uncovered_after": (
                None if active_after is None else int(np.count_nonzero(active_after == 0))
            ),
        }

        # Re-pack repaired vector
        repaired_vec = np.empty_like(sol)
        repaired_vec[0] = log_lr
        repaired_vec[1] = batch_idx
        repaired_vec[2] = log_l2
        repaired_vec[self.c_start : self.s_start] = centers.ravel()
        repaired_vec[self.s_start : self.m_start] = sigmas.ravel()
        repaired_vec[self.m_start :] = mask

        return hyper, centers, sigmas, mask, p_invalid, repaired_vec, info

    def decode_and_repair(
        self, solution: np.ndarray
    ) -> Tuple[Dict, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        """Decode chromosome, apply structural repair, and compute P_invalid."""
        hyper, centers, sigmas, mask, p_invalid, repaired_vec, _ = self.decode_with_info(
            solution
        )
        return hyper, centers, sigmas, mask, p_invalid, repaired_vec

    def create_initial_population(
        self,
        pop_size: int,
        init_centers: np.ndarray,
        init_sigmas: np.ndarray,
        seed: int,
    ) -> np.ndarray:
        """Create diverse, structurally valid initial population."""
        rng = np.random.default_rng(seed)
        pop = np.zeros((pop_size, self.num_genes), dtype=np.float64)

        # Individual 0: clean baseline with all rules active
        pop[0, 0] = -2.0  # lr = 0.01
        pop[0, 1] = 1     # batch_size = 32
        pop[0, 2] = -4.0  # weight_decay = 1e-4
        pop[0, self.c_start : self.s_start] = init_centers.ravel()
        pop[0, self.s_start : self.m_start] = init_sigmas.ravel()
        pop[0, self.m_start :] = 1

        keep_probs = np.linspace(0.25, 0.95, max(1, pop_size - 1))
        for idx in range(1, pop_size):
            pop[idx, 0] = rng.uniform(-3.3, -2.0)
            pop[idx, 1] = int(rng.integers(0, len(BATCH_CHOICES)))
            pop[idx, 2] = rng.uniform(-5.5, -2.5)

            c_pert = init_centers + rng.normal(0.0, 0.08 * self.widths[:, None])
            c_rep = repair_monotonic_centers(c_pert, self.u_min, self.u_max)
            s_pert = init_sigmas * rng.uniform(0.7, 1.35, size=init_sigmas.shape)
            s_rep = np.clip(s_pert, self.sigma_min[:, None], self.sigma_max[:, None])

            mask = (rng.random(self.num_rules) < keep_probs[idx - 1]).astype(int)
            if mask.sum() == 0:
                mask[rng.integers(0, self.num_rules)] = 1
            if self.enforce_full_class_coverage and self.rule_classes is not None:
                mask, _ = repair_full_class_coverage(
                    mask,
                    self.rule_classes,
                    num_classes=self.num_classes,
                    priorities=self.rule_priorities,
                )

            pop[idx, self.c_start : self.s_start] = c_rep.ravel()
            pop[idx, self.s_start : self.m_start] = s_rep.ravel()
            pop[idx, self.m_start :] = mask

        return pop


def build_ga_anfis_model(
    num_terms: int,
    ant_terms: np.ndarray,
    rule_cls: np.ndarray,
    centers: np.ndarray,
    sigmas: np.ndarray,
    mask: np.ndarray,
    num_classes: int,
    freeze_premises: bool = True,
) -> ANFISNetwork:
    """Instantiate ANFISNetwork configured by a GA chromosome."""
    model = ANFISNetwork(
        num_terms=num_terms,
        antecedent_terms=ant_terms,
        rule_classes=rule_cls,
        init_centers=centers,
        init_sigmas=sigmas,
        rule_mask=mask,
        num_classes=num_classes,
        order=1,
    )
    if freeze_premises:
        model.centers_norm.requires_grad_(False)
        model.sigmas_norm.requires_grad_(False)
    return model


def run_single_ga(
    system_name: str,
    seed: int,
    pop_size: int,
    num_generations: int,
    epochs_fast: int,
    epochs_final: int,
    weights: Tuple[float, float, float],
    tag_suffix: str = "",
) -> Dict:
    """Run one PyGAD optimization on Validation and evaluate final retrained model on Test."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_tr, y_tr, X_va, y_va, X_te, y_te, le, _ = load_data(scale=False)
    num_classes = len(le.classes_)

    k_terms = SYSTEM_CONFIGS[system_name]["num_terms"]
    init_centers, init_sigmas = build_uniform_mfs(k_terms)
    ant_terms, rule_cls, rule_weights = generate_rules_with_weights(
        X_tr, y_tr, num_terms=k_terms, centers=init_centers, num_classes=num_classes, seed=42
    )
    num_rules = len(rule_cls)

    codec = ChromosomeCodec(
        num_terms=k_terms,
        num_rules=num_rules,
        rule_classes=rule_cls,
        enforce_full_class_coverage=True,
        rule_priorities=rule_weights,
        num_classes=num_classes,
    )
    gene_space, gene_type = codec.build_gene_specs()
    init_pop = codec.create_initial_population(pop_size, init_centers, init_sigmas, seed=seed)

    # Reference total trainable parameters with all rules active
    ref_model = build_ga_anfis_model(
        k_terms, ant_terms, rule_cls, init_centers, init_sigmas, np.ones(num_rules), num_classes
    )
    tp_total = ref_model.active_trainable_params()
    w1, w2, w3 = weights

    eval_cache: Dict[Tuple, Tuple[float, float, int]] = {}
    best_hist: List[float] = []
    mean_hist: List[float] = []
    gen_t0 = [time.perf_counter()]

    def fitness_func(ga_instance, solution, solution_idx) -> float:
        hyper, centers, sigmas, mask, p_invalid, _, info = codec.decode_with_info(solution)
        cache_key = (
            round(hyper["lr"], 6),
            hyper["batch_size"],
            round(hyper["weight_decay"], 7),
            tuple(np.round(centers.ravel(), 3)),
            tuple(np.round(sigmas.ravel(), 3)),
            tuple(mask.astype(int)),
            p_invalid,
        )
        if cache_key in eval_cache:
            return eval_cache[cache_key][0]

        model = build_ga_anfis_model(
            k_terms, ant_terms, rule_cls, centers, sigmas, mask, num_classes, freeze_premises=True
        )
        hist = train_anfis(
            model,
            X_tr,
            y_tr,
            X_va,
            y_va,
            epochs=epochs_fast,
            batch_size=hyper["batch_size"],
            lr=hyper["lr"],
            weight_decay=hyper["weight_decay"],
            seed=seed,
        )
        val_f1 = hist["val_f1_final"]
        r_act = model.active_rules_count()
        tp_act = model.active_trainable_params()

        n_uncovered = (
            0 if info["uncovered_after"] is None else int(info["uncovered_after"])
        )
        fitness = (
            w1 * val_f1
            + w2 * (1.0 - r_act / float(num_rules))
            + w3 * (1.0 - tp_act / float(tp_total))
            - 5.0 * n_uncovered
            - 100.0 * p_invalid
        )
        eval_cache[cache_key] = (float(fitness), float(val_f1), int(r_act))
        return float(fitness)

    def on_generation(ga_instance: pygad.GA) -> None:
        # Repair population in place so offspring preserve monotonic MFs
        for i in range(ga_instance.population.shape[0]):
            _, _, _, _, _, rep_vec = codec.decode_and_repair(ga_instance.population[i])
            ga_instance.population[i] = rep_vec

        fits = np.asarray(ga_instance.last_generation_fitness, dtype=np.float64)
        valid_fits = fits[fits > -50.0]
        mean_f = float(valid_fits.mean()) if len(valid_fits) > 0 else float(fits.mean())
        best_f = float(fits.max())
        best_idx = int(np.argmax(fits))

        _, _, _, best_mask, _, _ = codec.decode_and_repair(ga_instance.population[best_idx])
        best_hist.append(best_f)
        mean_hist.append(mean_f)

        dt = time.perf_counter() - gen_t0[0]
        gen_t0[0] = time.perf_counter()
        print(
            f"[Sys {system_name} | seed={seed}] Gen {ga_instance.generations_completed:02d}/{num_generations} | "
            f"BestFit={best_f:.4f} | MeanFit={mean_f:.4f} | ActiveRules={int(best_mask.sum())}/{num_rules} | {dt:.2f}s",
            flush=True,
        )

    t_ga_start = time.perf_counter()
    ga = pygad.GA(
        num_generations=num_generations,
        num_parents_mating=max(2, pop_size // 2),
        fitness_func=fitness_func,
        initial_population=init_pop,
        gene_type=gene_type,
        gene_space=gene_space,
        parent_selection_type="tournament",
        K_tournament=3,
        keep_elitism=2,
        crossover_type="uniform",
        mutation_type="adaptive",
        mutation_percent_genes=[25, 5],
        mutation_by_replacement=True,
        on_generation=on_generation,
        random_seed=seed,
        suppress_warnings=True,
    )
    ga.run()
    ga_time_s = time.perf_counter() - t_ga_start

    best_sol, best_fit, _ = ga.best_solution()
    best_hyper, best_centers, best_sigmas, best_mask, _, _, best_info = codec.decode_with_info(
        best_sol
    )

    # Retrain best chromosome from scratch for epochs_final (30) epochs on Train
    final_model = build_ga_anfis_model(
        k_terms, ant_terms, rule_cls, best_centers, best_sigmas, best_mask, num_classes, freeze_premises=True
    )
    final_hist = train_anfis(
        final_model,
        X_tr,
        y_tr,
        X_va,
        y_va,
        epochs=epochs_final,
        batch_size=best_hyper["batch_size"],
        lr=best_hyper["lr"],
        weight_decay=best_hyper["weight_decay"],
        seed=seed,
    )

    # Evaluate ONLY ONCE on Test after full retraining
    final_model.eval()
    X_te_t = torch.from_numpy(X_te)
    with torch.no_grad():
        t0 = time.perf_counter()
        te_logits = final_model(X_te_t)
        inf_ms = ((time.perf_counter() - t0) * 1000.0) / len(X_te)
        te_preds = te_logits.argmax(dim=1).numpy()

    test_acc = float(accuracy_score(y_te, te_preds))
    test_f1 = float(f1_score(y_te, te_preds, average="macro"))
    active_rules = final_model.active_rules_count()
    reduction_pct = 100.0 * (1.0 - active_rules / float(num_rules))
    tp_active = final_model.active_trainable_params()

    w_tag = f"{w1:.2f}_{w2:.2f}_{w3:.2f}"
    run_tag = f"sys_{system_name}_seed_{seed}_w_{w_tag}{tag_suffix}"

    # Save per-run plots
    plot_ga_convergence(
        [best_hist],
        [mean_hist],
        FIGURES_DIR / f"ga_convergence_{run_tag}.png",
        title=f"Convergencia PyGAD — Sistema {system_name} (seed={seed}, w={w1}/{w2}/{w3})",
    )
    plot_mfs_before_after(
        init_centers,
        init_sigmas,
        best_centers,
        best_sigmas,
        num_terms=k_terms,
        output_path=FIGURES_DIR / f"ga_mfs_{run_tag}.png",
        system_name=system_name,
    )

    # Confusion matrix
    cm = confusion_matrix(y_te, te_preds)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(
        f"ANFIS + PyGAD Sistema {system_name} ({active_rules}/{num_rules} reglas) — Test F1={test_f1:.4f}"
    )
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(le.classes_, rotation=90, fontsize=7)
    ax.set_yticklabels(le.classes_, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"ga_cm_{run_tag}.png", dpi=150)
    plt.close(fig)

    # Extract readable rules using Validation reference (never leaking Test)
    extract_readable_rules(
        final_model,
        X_va,
        le,
        system_name=system_name,
        output_path=RESULTS_DIR / f"extracted_rules_{run_tag}.txt",
    )

    return {
        "model": f"ANFIS + PyGAD ({system_name})",
        "system": system_name,
        "num_terms": k_terms,
        "seed": seed,
        "weights_tag": f"{w1:.2f}/{w2:.2f}/{w3:.2f}",
        "pop_size": pop_size,
        "num_generations": num_generations,
        "best_fitness_val": round(float(best_fit), 4),
        "best_lr": round(best_hyper["lr"], 6),
        "best_batch_size": best_hyper["batch_size"],
        "best_weight_decay": round(best_hyper["weight_decay"], 7),
        "initial_rules": num_rules,
        "active_rules": active_rules,
        "rule_reduction_pct": round(reduction_pct, 2),
        "uncovered_classes": int(best_info["uncovered_after"] or 0),
        "reactivated_rules": len(best_info["reactivated"]),
        "trainable_params": tp_active,
        "total_params_unpruned": tp_total,
        "val_accuracy": round(final_hist["val_acc_final"], 4),
        "val_macro_f1": round(final_hist["val_f1_final"], 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "ga_time_s": round(ga_time_s, 2),
        "final_retrain_s": round(final_hist["train_time_s"], 3),
        "inference_ms_per_sample": round(inf_ms, 6),
        "best_fitness_history": [round(x, 5) for x in best_hist],
        "mean_fitness_history": [round(x, 5) for x in mean_hist],
    }


def summarize_runs(runs: List[Dict]) -> List[Dict]:
    """Compute mu +/- std summaries grouped by (system, weights_tag)."""
    df = pd.DataFrame(runs)
    summaries = []
    for (sys_name, w_tag), grp in df.groupby(["system", "weights_tag"]):
        summaries.append(
            {
                "system": sys_name,
                "weights_tag": w_tag,
                "n_seeds": int(len(grp)),
                "active_rules_mean": round(float(grp["active_rules"].mean()), 2),
                "active_rules_std": round(float(grp["active_rules"].std(ddof=0)), 2),
                "rule_reduction_pct_mean": round(float(grp["rule_reduction_pct"].mean()), 2),
                "trainable_params_mean": round(float(grp["trainable_params"].mean()), 1),
                "test_accuracy_mean": round(float(grp["test_accuracy"].mean()), 4),
                "test_accuracy_std": round(float(grp["test_accuracy"].std(ddof=0)), 4),
                "test_macro_f1_mean": round(float(grp["test_macro_f1"].mean()), 4),
                "test_macro_f1_std": round(float(grp["test_macro_f1"].std(ddof=0)), 4),
                "ga_time_s_mean": round(float(grp["ga_time_s"].mean()), 2),
                "inference_ms_mean": round(float(grp["inference_ms_per_sample"].mean()), 6),
            }
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="ANFIS + PyGAD Evolutionary Optimizer")
    parser.add_argument("--systems", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[10, 20, 30, 40, 50])
    parser.add_argument("--pop", type=int, default=30, help="Population size (sol_per_pop)")
    parser.add_argument("--gen", type=int, default=50, help="Number of generations")
    parser.add_argument("--epochs-fast", type=int, default=6, help="Fast training epochs inside GA fitness")
    parser.add_argument("--epochs-final", type=int, default=30, help="Full retrain epochs for best chromosome")
    parser.add_argument(
        "--pareto-weights",
        nargs="+",
        default=["0.75,0.15,0.10"],
        help="List of 'w1,w2,w3' fitness weight tuples",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke test: System B, 1 seed (10), pop=15, gen=15, default weights",
    )
    parser.add_argument("--tag", type=str, default="", help="Optional output filename tag")
    args = parser.parse_args()

    if args.quick:
        args.systems = ["B"]
        args.seeds = [10]
        args.pop = 15
        args.gen = 15
        args.pareto_weights = ["0.75,0.15,0.10"]
        tag_suffix = "_quick" if not args.tag else f"_{args.tag}"
    else:
        tag_suffix = f"_{args.tag}" if args.tag else ""

    weight_tuples = [parse_weights(w) for w in args.pareto_weights]
    all_runs: List[Dict] = []

    for sys_name in args.systems:
        for w_tuple in weight_tuples:
            best_hists, mean_hists = [], []
            for seed in args.seeds:
                res = run_single_ga(
                    system_name=sys_name,
                    seed=seed,
                    pop_size=args.pop,
                    num_generations=args.gen,
                    epochs_fast=args.epochs_fast,
                    epochs_final=args.epochs_final,
                    weights=w_tuple,
                    tag_suffix=tag_suffix,
                )
                all_runs.append(res)
                best_hists.append(res["best_fitness_history"])
                mean_hists.append(res["mean_fitness_history"])

            if len(args.seeds) > 1:
                w_tag = f"{w_tuple[0]:.2f}_{w_tuple[1]:.2f}_{w_tuple[2]:.2f}"
                plot_ga_convergence(
                    best_hists,
                    mean_hists,
                    FIGURES_DIR / f"ga_convergence_agg_sys_{sys_name}_w_{w_tag}{tag_suffix}.png",
                    title=f"Convergencia PyGAD ({len(args.seeds)} semillas) — Sistema {sys_name}",
                )

    out_stem = f"ga_results_{'_'.join(args.systems)}{tag_suffix}"
    json_path = RESULTS_DIR / f"{out_stem}.json"
    csv_path = RESULTS_DIR / f"{out_stem}.csv"
    summary_path = RESULTS_DIR / f"ga_summary_{'_'.join(args.systems)}{tag_suffix}.json"

    with open(json_path, "w") as f:
        json.dump(all_runs, f, indent=2)

    df_out = pd.DataFrame(
        [{k: v for k, v in r.items() if not k.endswith("_history")} for r in all_runs]
    )
    df_out.to_csv(csv_path, index=False)

    summaries = summarize_runs(all_runs)
    with open(summary_path, "w") as f:
        json.dump(summaries, f, indent=2)

    # Update aggregated Pareto front across all saved results
    build_pareto_from_results("results/ga_results_*.json")

    print("\n=== Resumen GA ===")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
