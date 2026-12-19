"""CLI script to run the ETIP paired-seed benchmark matrix with resume support.

Supports:
- Main matrix: speeds (2, 5, 10 m/s) x 3 modes x N paired trials (default 270 flights).
- Control runs: static_corridor only for false-trigger rate and cruise CPU.
- Fixed-D sweep: proposed mode at 5 m/s across D in {2, 4, 6} m (N=30 or N=15 via flag).
- Optional sensor-sensitivity sweep with shorter sense_teb range and longer delay.

Multiprocessing note:
Parallel execution (``--workers > 1``) runs across independent trials only (one
process per trial), never inside a trial. Because concurrent workers share CPU
cores/caches, single-core CPU % metrics should be taken from a serial run
(``--workers 1``) or a dedicated serial subset.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

# Pin BLAS/OpenMP worker threads for reproducible single-core CPU accounting.
for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from etip.config.settings import EtipConfig, load_config
from etip.eval.metrics import (
    TrialMetricsRecord,
    aggregate_trial_metrics,
    append_trial_csv,
    append_trial_jsonl,
    load_results_jsonl,
    save_summary_csv,
)
from etip.runner.runner import run_trial
from etip.utils.logging_config import configure_logging_from_config, get_logger

_LOGGER = get_logger("scripts.run_benchmark")


@dataclass(frozen=True)
class BenchmarkTrialSpec:
    """Self-contained, picklable specification for one benchmark flight."""

    experiment_group: str
    scenario: str
    mode: str
    speed_mps: float
    seed: int
    lookahead_m: float
    sense_range_m: float
    sense_delay_s: float

    @property
    def key(self) -> tuple[str, str, str, float, float, int, float, float]:
        """Return canonical deduplication key for resume checks."""
        return (
            self.experiment_group,
            self.scenario,
            self.mode,
            round(float(self.speed_mps), 3),
            round(float(self.lookahead_m), 3),
            int(self.seed),
            round(float(self.sense_range_m), 3),
            round(float(self.sense_delay_s), 4),
        )


def _record_key(rec: TrialMetricsRecord) -> tuple[str, str, str, float, float, int, float, float]:
    """Return canonical resume key matching ``BenchmarkTrialSpec.key``."""
    return (
        rec.experiment_group,
        rec.scenario,
        rec.mode,
        round(float(rec.speed_mps), 3),
        round(float(rec.lookahead_m), 3),
        int(rec.trial_index),
        round(float(rec.sense_range_m), 3),
        round(float(rec.sense_delay_s), 4),
    )


def build_trial_matrix(
    cfg: EtipConfig,
    groups: Sequence[str] = ("main", "control", "d_sweep"),
    n_trials: int | None = None,
    d_sweep_n: int | None = None,
    control_n: int | None = None,
    include_sensitivity: bool = False,
) -> list[BenchmarkTrialSpec]:
    """Build the ordered list of benchmark flights across requested experiment groups."""
    main_n = n_trials if n_trials is not None else cfg.experiment.n_trials
    sweep_n = d_sweep_n if d_sweep_n is not None else cfg.experiment.d_sweep_n_trials
    ctrl_n = control_n if control_n is not None else cfg.experiment.control_n_trials

    specs: list[BenchmarkTrialSpec] = []
    group_set = set(groups)
    if include_sensitivity:
        group_set.add("sensitivity")

    if "main" in group_set:
        for speed in cfg.experiment.speeds_mps:
            for seed in range(main_n):
                for mode in cfg.experiment.modes:
                    specs.append(
                        BenchmarkTrialSpec(
                            experiment_group="main",
                            scenario="dynamic_crossing",
                            mode=mode,
                            speed_mps=float(speed),
                            seed=seed,
                            lookahead_m=cfg.tier2.lookahead_m,
                            sense_range_m=cfg.sense_teb.range_m,
                            sense_delay_s=cfg.sense_teb.delay_s,
                        )
                    )

    if "control" in group_set:
        for seed in range(ctrl_n):
            specs.append(
                BenchmarkTrialSpec(
                    experiment_group="control",
                    scenario="static_corridor",
                    mode="proposed",
                    speed_mps=5.0,
                    seed=seed,
                    lookahead_m=cfg.tier2.lookahead_m,
                    sense_range_m=cfg.sense_teb.range_m,
                    sense_delay_s=cfg.sense_teb.delay_s,
                )
            )

    if "d_sweep" in group_set:
        for lookahead_d in cfg.experiment.d_sweep_values_m:
            for seed in range(sweep_n):
                specs.append(
                    BenchmarkTrialSpec(
                        experiment_group="d_sweep",
                        scenario="dynamic_crossing",
                        mode="proposed",
                        speed_mps=5.0,
                        seed=seed,
                        lookahead_m=float(lookahead_d),
                        sense_range_m=cfg.sense_teb.range_m,
                        sense_delay_s=cfg.sense_teb.delay_s,
                    )
                )

    if "sensitivity" in group_set:
        for seed in range(main_n):
            for mode in cfg.experiment.modes:
                specs.append(
                    BenchmarkTrialSpec(
                        experiment_group="sensitivity",
                        scenario="dynamic_crossing",
                        mode=mode,
                        speed_mps=cfg.experiment.sensitivity_speed_mps,
                        seed=seed,
                        lookahead_m=cfg.tier2.lookahead_m,
                        sense_range_m=cfg.experiment.sensitivity_range_m,
                        sense_delay_s=cfg.experiment.sensitivity_delay_s,
                    )
                )

    return specs


def _execute_one_spec(
    spec: BenchmarkTrialSpec,
    cfg: EtipConfig,
) -> TrialMetricsRecord:
    """Execute one ``BenchmarkTrialSpec`` in a single-threaded process and return its metrics."""
    trial_cfg = replace(
        cfg,
        tier2=replace(cfg.tier2, lookahead_m=spec.lookahead_m),
        sense_teb=replace(
            cfg.sense_teb,
            range_m=spec.sense_range_m,
            delay_s=spec.sense_delay_s,
        ),
    )
    res = run_trial(
        mode=spec.mode,
        speed=spec.speed_mps,
        seed=spec.seed,
        config=trial_cfg,
        scenario_name=spec.scenario,
        experiment_group=spec.experiment_group,
    )
    return res.metrics


def _select_pilot_specs(
    pending: Sequence[BenchmarkTrialSpec],
    pilot_count: int = 3,
) -> list[BenchmarkTrialSpec]:
    """Select up to 3 representative pending trials (covering distinct modes when available)."""
    if len(pending) <= pilot_count:
        return list(pending)
    selected: list[BenchmarkTrialSpec] = []
    seen_modes: set[str] = set()
    for item in pending:
        if item.mode not in seen_modes:
            selected.append(item)
            seen_modes.add(item.mode)
            if len(selected) == pilot_count:
                return selected
    for item in pending:
        if item not in selected:
            selected.append(item)
            if len(selected) == pilot_count:
                break
    return selected


def run_benchmark(
    cfg: EtipConfig,
    output_dir: Path,
    groups: Sequence[str] = ("main", "control", "d_sweep"),
    n_trials: int | None = None,
    d_sweep_n: int | None = None,
    control_n: int | None = None,
    include_sensitivity: bool = False,
    workers: int = 1,
    pilot_only: bool = False,
    skip_pilot: bool = False,
) -> Path:
    """Execute the paired-seed benchmark with pilot time estimate and resume support."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if workers > 1:
        _LOGGER.warning(
            "Running across %d worker processes; single-core CPU %% metrics should be "
            "taken from a serial (--workers 1) run or limited-parallelism subset.",
            workers,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "benchmark_trials.jsonl"
    csv_path = output_dir / "benchmark_trials.csv"
    summary_path = output_dir / "benchmark_summary.csv"
    manifest_path = output_dir / "benchmark_manifest.json"

    all_specs = build_trial_matrix(
        cfg=cfg,
        groups=groups,
        n_trials=n_trials,
        d_sweep_n=d_sweep_n,
        control_n=control_n,
        include_sensitivity=include_sensitivity,
    )
    existing_records = load_results_jsonl(jsonl_path)
    completed_keys = {_record_key(rec) for rec in existing_records}

    pending_specs = [s for s in all_specs if s.key not in completed_keys]
    _LOGGER.info(
        "Benchmark matrix: total=%d already_saved=%d pending=%d",
        len(all_specs),
        len(all_specs) - len(pending_specs),
        len(pending_specs),
    )
    print(
        f"Benchmark matrix: total={len(all_specs)}, resumed={len(all_specs) - len(pending_specs)}, "
        f"pending={len(pending_specs)}"
    )

    def _persist(rec: TrialMetricsRecord) -> None:
        append_trial_jsonl(rec, jsonl_path)
        append_trial_csv(rec, csv_path)
        existing_records.append(rec)
        completed_keys.add(_record_key(rec))

    pilot_mean_s = 0.0
    estimated_total_s = 0.0

    if pending_specs and (not skip_pilot or pilot_only):
        pilot_specs = _select_pilot_specs(pending_specs, pilot_count=3)
        t_pilot0 = time.perf_counter_ns()
        for spec in pilot_specs:
            rec = _execute_one_spec(spec, cfg)
            _persist(rec)
        pilot_wall_s = (time.perf_counter_ns() - t_pilot0) / 1_000_000_000.0
        pilot_mean_s = pilot_wall_s / float(len(pilot_specs))
        pending_specs = [s for s in pending_specs if s.key not in completed_keys]
        estimated_total_s = (len(pending_specs) * pilot_mean_s) / float(workers)
        est_msg = (
            f"3-trial pilot finished in {pilot_wall_s:.2f}s ({pilot_mean_s:.2f}s/trial). "
            f"Estimated remaining time for {len(pending_specs)} trials "
            f"(workers={workers}): {estimated_total_s / 60.0:.2f} min ({estimated_total_s:.1f}s)"
        )
        print(est_msg)
        _LOGGER.info(est_msg)

    if not pilot_only and pending_specs:
        if workers == 1:
            for idx, spec in enumerate(pending_specs, start=1):
                rec = _execute_one_spec(spec, cfg)
                _persist(rec)
                if idx % 10 == 0 or idx == len(pending_specs):
                    _LOGGER.info("Completed %d / %d pending trials", idx, len(pending_specs))
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(_execute_one_spec, spec, cfg): spec
                    for spec in pending_specs
                }
                for done_idx, fut in enumerate(concurrent.futures.as_completed(futures), start=1):
                    rec = fut.result()
                    _persist(rec)
                    if done_idx % 10 == 0 or done_idx == len(pending_specs):
                        _LOGGER.info(
                            "Completed %d / %d pending trials", done_idx, len(pending_specs)
                        )

    summaries = aggregate_trial_metrics(existing_records)
    save_summary_csv(summaries, summary_path)

    manifest = {
        "groups": list(groups) + (["sensitivity"] if include_sensitivity and "sensitivity" not in groups else []),
        "main_n_trials": n_trials if n_trials is not None else cfg.experiment.n_trials,
        "d_sweep_n_trials": d_sweep_n if d_sweep_n is not None else cfg.experiment.d_sweep_n_trials,
        "control_n_trials": control_n if control_n is not None else cfg.experiment.control_n_trials,
        "workers": workers,
        "pilot_only": pilot_only,
        "pilot_mean_s_per_trial": pilot_mean_s,
        "estimated_remaining_s": estimated_total_s,
        "total_matrix_trials": len(all_specs),
        "total_saved_trials": len(existing_records),
        "cpu_timing_note": (
            "Single-core CPU % metrics should be read from --workers 1 runs "
            "or a dedicated serial subset to avoid cross-process contention."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _LOGGER.info("Saved benchmark summary (%d rows) to %s", len(summaries), summary_path)
    return jsonl_path


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and execute the ETIP paired-seed benchmark."""
    parser = argparse.ArgumentParser(description="Run ETIP paired-seed benchmark matrix.")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to YAML config.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override results directory.")
    parser.add_argument(
        "--groups",
        nargs="+",
        default=["main", "control", "d_sweep"],
        choices=["main", "control", "d_sweep", "sensitivity"],
        help="Experiment groups to include.",
    )
    parser.add_argument("--n-trials", type=int, default=None, help="Override N for main & sensitivity.")
    parser.add_argument("--d-sweep-n", type=int, default=None, help="Override N for D sweep (e.g. 15 or 30).")
    parser.add_argument("--control-n", type=int, default=None, help="Override N for control runs.")
    parser.add_argument("--include-sensitivity", action="store_true", help="Include worse sense_teb run.")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker processes across trials (use 1 for clean CPU %% timing).",
    )
    parser.add_argument("--pilot-only", action="store_true", help="Run only the 3-trial pilot and save.")
    parser.add_argument("--skip-pilot", action="store_true", help="Skip the 3-trial pilot estimate.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    configure_logging_from_config(cfg.logging, log_file="run_benchmark.log")
    out_dir = args.output_dir if args.output_dir is not None else Path(cfg.logging.results_dir) / "benchmark"
    run_benchmark(
        cfg=cfg,
        output_dir=out_dir,
        groups=tuple(args.groups),
        n_trials=args.n_trials,
        d_sweep_n=args.d_sweep_n,
        control_n=args.control_n,
        include_sensitivity=args.include_sensitivity,
        workers=args.workers,
        pilot_only=args.pilot_only,
        skip_pilot=args.skip_pilot,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
