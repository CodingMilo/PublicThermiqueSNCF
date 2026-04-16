from __future__ import annotations

import argparse
import json

from validate_model.pipeline import run_and_save_fixed_validation


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run fixed train/test validation on Rennes+Toulouse 2023 (July+August) "
            "with daily split and hypercube optimization."
        )
    )
    parser.add_argument("--n-train-days", type=int, default=20, help="Number of random train days per run.")
    parser.add_argument("--n-repeats", type=int, default=10, help="Number of repeated random train/test splits.")
    parser.add_argument("--seed", type=int, default=42, help="Master random seed.")
    parser.add_argument(
        "--no-max-metrics",
        action="store_true",
        help="Disable max-based metrics at the end of the pipeline.",
    )
    parser.add_argument(
        "--unfreeze-neb-factor",
        action="store_true",
        help="Allow neb_factor to be optimized instead of fixed.",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Ignore cache and recompute even if a hashed JSON already exists.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    result = run_and_save_fixed_validation(
        n_train_days=args.n_train_days,
        n_repeats=args.n_repeats,
        random_seed=args.seed,
        compute_max_metrics=not args.no_max_metrics,
        freeze_neb_factor=not args.unfreeze_neb_factor,
        use_cache=not args.force_rerun,
    )

    output = {
        "config_hash": result["config_hash"],
        "result_path": result["result_path"],
        "n_runs": result["config"]["n_repeats"],
        "n_train_days": result["config"]["n_train_days"],
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
