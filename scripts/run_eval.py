"""Post-benchmark evaluation CLI producing statistical tables, tests, and plots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from etip.config.settings import load_config
from etip.eval.metrics import load_results_jsonl
from etip.eval.plots import generate_all_plots
from etip.eval.stats import save_statistical_report
from etip.utils.logging_config import configure_logging_from_config, get_logger

_LOGGER = get_logger("scripts.run_eval")


def run_evaluation(
    trials_jsonl: Path,
    output_dir: Path,
    theta_sweep_json: Path | None = None,
    chosen_theta: float | None = None,
    alpha: float = 0.05,
    experiment_group: str | None = "main",
) -> tuple[dict[str, Path], dict[str, tuple[Path, Path]]]:
    """Load saved benchmark trials and write stats reports and PNG/PDF figures."""
    records = load_results_jsonl(trials_jsonl)
    if not records:
        raise FileNotFoundError(f"No trial records found at {trials_jsonl}")

    stats_dir = output_dir / "stats"
    plots_dir = output_dir / "figures"

    report_paths = save_statistical_report(
        records=records,
        output_dir=stats_dir,
        alpha=alpha,
        experiment_group=experiment_group,
    )
    plot_paths = generate_all_plots(
        records=records,
        output_dir=plots_dir,
        theta_points=theta_sweep_json,
        chosen_theta=chosen_theta,
    )
    _LOGGER.info(
        "Evaluation complete for %d trials: stats=%s figures=%s",
        len(records),
        stats_dir,
        plots_dir,
    )
    return report_paths, plot_paths


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run post-benchmark statistical evaluation and plotting."""
    parser = argparse.ArgumentParser(
        description="Run ETIP biostatistical summary, Holm hypothesis tests, and PNG/PDF plots."
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional path to YAML config.")
    parser.add_argument(
        "--trials-jsonl",
        type=Path,
        default=None,
        help="Path to benchmark_trials.jsonl produced by scripts/run_benchmark.py.",
    )
    parser.add_argument(
        "--theta-sweep",
        type=Path,
        default=None,
        help="Optional path to theta_sweep.json produced by scripts/tune_theta.py.",
    )
    parser.add_argument(
        "--chosen-theta",
        type=float,
        default=None,
        help="Optional explicit chosen theta_on override for false-trigger figure.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output root for stats/ and figures/ subdirectories.",
    )
    parser.add_argument("--alpha", type=float, default=0.05, help="Holm/Wilson significance alpha.")
    parser.add_argument(
        "--experiment-group",
        type=str,
        default="main",
        help="Experiment group for summary tables and paired tests (or 'all').",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    configure_logging_from_config(cfg.logging, log_file="run_eval.log")

    results_root = Path(cfg.logging.results_dir)
    trials_jsonl = (
        args.trials_jsonl
        if args.trials_jsonl is not None
        else results_root / "benchmark" / "benchmark_trials.jsonl"
    )
    default_theta_path = results_root / "theta_tuning" / "theta_sweep.json"
    theta_sweep = (
        args.theta_sweep
        if args.theta_sweep is not None
        else (default_theta_path if default_theta_path.is_file() else None)
    )
    out_dir = args.output_dir if args.output_dir is not None else trials_jsonl.parent / "eval"
    group_filter = None if args.experiment_group.lower() == "all" else args.experiment_group

    report_paths, plot_paths = run_evaluation(
        trials_jsonl=trials_jsonl,
        output_dir=out_dir,
        theta_sweep_json=theta_sweep,
        chosen_theta=args.chosen_theta,
        alpha=args.alpha,
        experiment_group=group_filter,
    )
    print(f"Statistical report written: {report_paths['report_md']}")
    print(f"Generated {len(plot_paths)} figure pairs (PNG + PDF) under {out_dir / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
