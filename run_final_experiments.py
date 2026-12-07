"""CLI orchestrator for the final K-Fold / multi-seed experiments.

Examples
--------
Fast smoke run used by the notebook (5 folds, 1 seed, small GA budgets):

    python run_final_experiments.py --mode fast

Full official run (5 folds x 5 seeds, pop=30, gen=50):

    python run_final_experiments.py --mode full --tag full

The run is checkpointed after every model in
``results/final_runs_<tag>.json``.  Re-running the same command resumes from
the last completed model instead of starting over.  Use ``--force`` to ignore
the checkpoint.
"""

from __future__ import annotations

import argparse
from typing import Optional, Tuple

from src.final_experiments import (
    PROJECT_ROOT,
    config_from_mode,
    run_final_pipeline,
)


def _parse_weights(values: Optional[list[str]]) -> Optional[Tuple[Tuple[float, float, float], ...]]:
    if not values:
        return None
    parsed = []
    for value in values:
        parts = [float(x.strip()) for x in value.split(",")]
        if len(parts) != 3:
            raise argparse.ArgumentTypeError(f"Expected 'w1,w2,w3', got {value!r}")
        parsed.append((parts[0], parts[1], parts[2]))
    return tuple(parsed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Final K-Fold, multi-seed and evolutionary experiments"
    )
    parser.add_argument(
        "--mode",
        choices=["fast", "standard", "full"],
        default="standard",
        help=(
            "fast = smoke test; standard = reproducible notebook budget "
            "(5 folds, 1 seed, pop/gen 15); full = official 5 seeds x 5 folds"
        ),
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Checkpoint / run tag (default: final_<mode>)",
    )
    parser.add_argument("--force", action="store_true", help="Ignore the checkpoint")
    parser.add_argument("--folds", type=int, default=None, help="Number of outer folds")
    parser.add_argument("--split-seed", type=int, default=None, help="Seed of StratifiedKFold")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Evolution seeds")
    parser.add_argument(
        "--systems", nargs="+", choices=["A", "B", "C"], default=None,
        help="Fuzzy granularities to run",
    )
    parser.add_argument("--pop-ann", type=int, default=None)
    parser.add_argument("--gen-ann", type=int, default=None)
    parser.add_argument("--pop-fis", type=int, default=None)
    parser.add_argument("--gen-fis", type=int, default=None)
    parser.add_argument("--pop-anfis", type=int, default=None)
    parser.add_argument("--gen-anfis", type=int, default=None)
    parser.add_argument("--epochs-fast", type=int, default=None, help="ANFIS GA epochs")
    parser.add_argument("--epochs-final", type=int, default=None, help="ANFIS final epochs")
    parser.add_argument("--epochs-baseline", type=int, default=None)
    parser.add_argument(
        "--pareto-weights",
        nargs="+",
        default=None,
        help="List of 'w1,w2,w3' tuples for the Pareto sweep",
    )
    parser.add_argument("--lambda-cov", type=float, default=None, help="Coverage penalty")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    base = config_from_mode(args.mode)
    overrides = {
        "n_splits": args.folds,
        "split_seed": args.split_seed,
        "seeds": tuple(args.seeds) if args.seeds else None,
        "systems": tuple(args.systems) if args.systems else None,
        "epochs_baseline": args.epochs_baseline,
        "pop_ann": args.pop_ann,
        "gen_ann": args.gen_ann,
        "pop_fis": args.pop_fis,
        "gen_fis": args.gen_fis,
        "pop_anfis": args.pop_anfis,
        "gen_anfis": args.gen_anfis,
        "epochs_anfis_fast": args.epochs_fast,
        "epochs_anfis_final": args.epochs_final,
        "lambda_cov": args.lambda_cov,
        "pareto_weights": _parse_weights(args.pareto_weights),
    }
    config = base.with_overrides(**overrides)
    tag = args.tag or f"final_{config.mode}"

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Config       : {config}")
    artifacts = run_final_pipeline(config, tag=tag, force=args.force)

    print("\n=== Artefactos ===")
    for name, path in artifacts["paths"].items():
        print(f"{name:16s}: {path}")
    print(f"\nCheckpoint      : {artifacts['checkpoint_path']}")
    print("\n=== Resumen media ± desviacion ===")
    if not artifacts["summary"].empty:
        columns = [
            "family", "system", "n_runs", "test_macro_f1",
            "active_rules", "trainable_params",
        ]
        print(artifacts["summary"][columns].to_string(index=False))


if __name__ == "__main__":
    main()
