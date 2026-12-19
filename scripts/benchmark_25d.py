"""Benchmark comparing 2D altitude-hold vs. 2.5D (x, y) + z(s) on vertical_corridor."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from etip.config.settings import EtipConfig, load_config
from etip.runner.runner import TrialResult, run_trial
from etip.scheduler.yolo_scheduler import YoloDetection
from etip.sim.scenarios import build_scenario
from etip.utils.logging_config import configure_logging_from_config, get_logger

_LOGGER = get_logger("scripts.benchmark_25d")


@dataclass(frozen=True)
class VerticalBenchmarkTrial:
    """Per-trial comparison metrics between 2D-hold and 2.5D on vertical_corridor."""

    variant: str
    mode: str
    seed: int
    success: bool
    collided: bool
    avoided: bool
    min_clearance_m: float
    flight_time_s: float
    xy_planner_cpu_s: float
    z_profile_cpu_s: float
    xy_cpu_per_flight_s: float
    z_cpu_per_flight_s: float
    total_cpu_percent: float
    passed_under_beam: bool
    passed_over_floor_block: bool


def _dummy_yolo(frame: np.ndarray) -> tuple[YoloDetection, ...]:
    del frame
    return ()


def check_vertical_obstacle_traversal(
    trajectory_log: tuple[tuple[float, float, float, float], ...],
    beam_x_m: float = 4.0,
    beam_z_bottom_m: float = 1.20,
    floor_block_x_m: float = 6.5,
    floor_block_z_top_m: float = 0.70,
    window_x_m: float = 0.25,
) -> tuple[bool, bool]:
    """Check from logged 3D flight path whether drone cleared under beam and over block."""
    if not trajectory_log:
        return False, False
    pts = np.asarray(trajectory_log, dtype=np.float64)[:, 1:4]
    near_beam = pts[np.abs(pts[:, 0] - beam_x_m) <= window_x_m]
    near_block = pts[np.abs(pts[:, 0] - floor_block_x_m) <= window_x_m]
    passed_under_beam = bool(
        near_beam.size > 0 and np.all(near_beam[:, 2] < beam_z_bottom_m)
    )
    passed_over_block = bool(
        near_block.size > 0 and np.all(near_block[:, 2] > floor_block_z_top_m)
    )
    return passed_under_beam, passed_over_block


def run_2d_vs_25d_benchmark(
    cfg: EtipConfig,
    mode: str = "ablation",
    n_trials: int = 3,
    start_seed: int = 0,
    speed_mps: float = 5.0,
    output_dir: Path | None = None,
    use_dummy_yolo: bool = False,
) -> list[VerticalBenchmarkTrial]:
    """Run paired 2D altitude-hold vs. 2.5D z(s) trials on ``vertical_corridor``."""
    out_dir = (
        output_dir
        if output_dir is not None
        else Path(cfg.logging.results_dir) / "benchmark_25d"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    yolo_fn = _dummy_yolo if use_dummy_yolo else None
    base_cfg = (
        replace(
            cfg,
            yolo=replace(
                cfg.yolo,
                latency_dist="fixed",
                median_from_measured=False,
                fallback_median_s=0.10,
            ),
        )
        if use_dummy_yolo
        else cfg
    )

    variants = (
        (
            "2D_altitude_hold",
            replace(
                base_cfg,
                tier2=replace(base_cfg.tier2, enable_sz_profile=False, enable_2_5d=False),
                scenario=replace(base_cfg.scenario, enable_2_5d_layout=True),
            ),
        ),
        (
            "2.5D_sz_profile",
            replace(
                base_cfg,
                tier2=replace(base_cfg.tier2, enable_sz_profile=True, enable_2_5d=True),
                scenario=replace(base_cfg.scenario, enable_2_5d_layout=True),
            ),
        ),
    )

    spec_ref = build_scenario("vertical_corridor", speed_mps=speed_mps, seed=start_seed, cfg=variants[1][1])
    beam_boxes = [b for b in spec_ref.vertical_boxes if b.obstacle_kind == "beam"]
    block_boxes = [b for b in spec_ref.vertical_boxes if b.obstacle_kind == "floor_block"]
    beam_x = float(beam_boxes[0].center_m[0]) if beam_boxes else 4.0
    beam_bottom = float(beam_boxes[0].center_m[2] - beam_boxes[0].half_extents_m[2]) if beam_boxes else 1.20
    block_x = float(block_boxes[0].center_m[0]) if block_boxes else 6.5
    block_top = float(block_boxes[0].center_m[2] + block_boxes[0].half_extents_m[2]) if block_boxes else 0.70

    rows: list[VerticalBenchmarkTrial] = []
    for seed_offset in range(n_trials):
        seed = start_seed + seed_offset
        for variant_name, variant_cfg in variants:
            res: TrialResult = run_trial(
                mode=mode,
                speed=speed_mps,
                seed=seed,
                config=variant_cfg,
                scenario_name="vertical_corridor",
                yolo_model_fn=yolo_fn,
                experiment_group="benchmark_25d",
            )
            under_beam, over_block = check_vertical_obstacle_traversal(
                res.trajectory_log,
                beam_x_m=beam_x,
                beam_z_bottom_m=beam_bottom,
                floor_block_x_m=block_x,
                floor_block_z_top_m=block_top,
            )
            flight_s = max(res.flight_sim_seconds, 1e-9)
            rows.append(
                VerticalBenchmarkTrial(
                    variant=variant_name,
                    mode=mode,
                    seed=seed,
                    success=res.success,
                    collided=res.collided,
                    avoided=not res.collided,
                    min_clearance_m=res.min_clearance_m,
                    flight_time_s=res.flight_sim_seconds,
                    xy_planner_cpu_s=res.planner_cpu_s,
                    z_profile_cpu_s=res.z_profile_cpu_s,
                    xy_cpu_per_flight_s=res.planner_cpu_s / flight_s,
                    z_cpu_per_flight_s=res.z_profile_cpu_s / flight_s,
                    total_cpu_percent=res.cpu_percent,
                    passed_under_beam=under_beam,
                    passed_over_floor_block=over_block,
                )
            )

    if not rows:
        _LOGGER.warning("No trials executed in benchmark_25d (n_trials=%d)", n_trials)
        return rows

    csv_path = out_dir / "benchmark_25d_trials.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)

    summary_rows = []
    for variant_name, _ in variants:
        v_rows = [r for r in rows if r.variant == variant_name]
        n = len(v_rows)
        finite_clr = [r.min_clearance_m for r in v_rows if np.isfinite(r.min_clearance_m)]
        summary = {
            "variant": variant_name,
            "n_trials": n,
            "success_rate": sum(r.success for r in v_rows) / n,
            "avoidance_rate": sum(r.avoided for r in v_rows) / n,
            "collision_rate": sum(r.collided for r in v_rows) / n,
            "mean_min_clearance_m": float(np.mean(finite_clr)) if finite_clr else float("inf"),
            "mean_xy_cpu_s_per_flight_s": float(np.mean([r.xy_cpu_per_flight_s for r in v_rows])),
            "mean_z_profile_cpu_s_per_flight_s": float(np.mean([r.z_cpu_per_flight_s for r in v_rows])),
            "mean_total_cpu_percent": float(np.mean([r.total_cpu_percent for r in v_rows])),
            "beam_pass_rate": sum(r.passed_under_beam for r in v_rows) / n,
            "block_pass_rate": sum(r.passed_over_floor_block for r in v_rows) / n,
        }
        summary_rows.append(summary)
        msg = (
            f"{variant_name}: N={n} success={summary['success_rate']:.2f} "
            f"avoid={summary['avoidance_rate']:.2f} min_clr={summary['mean_min_clearance_m']:.3f}m "
            f"xy_cpu={summary['mean_xy_cpu_s_per_flight_s']:.5f}s/s "
            f"z_cpu={summary['mean_z_profile_cpu_s_per_flight_s']:.5f}s/s "
            f"beam_pass={summary['beam_pass_rate']:.2f} block_pass={summary['block_pass_rate']:.2f}"
        )
        print(msg)
        _LOGGER.info(msg)

    sum_path = out_dir / "benchmark_25d_summary.csv"
    if summary_rows:
        with sum_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

        _LOGGER.info("Saved 2.5D benchmark results to %s and %s", csv_path, sum_path)
    return rows


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for comparing 2D altitude-hold vs. 2.5D z(s) planning."""
    parser = argparse.ArgumentParser(description="Benchmark 2D altitude-hold vs 2.5D z(s) on vertical_corridor.")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config path.")
    parser.add_argument("--mode", type=str, default="ablation", choices=["baseline", "ablation", "proposed"])
    parser.add_argument("--n-trials", type=int, default=3)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--speed", type=float, default=5.0)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--fast-yolo", action="store_true", help="Use zero-cost dummy YOLO for fast corridor check.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    configure_logging_from_config(cfg.logging, log_file="benchmark_25d.log")
    run_2d_vs_25d_benchmark(
        cfg=cfg,
        mode=args.mode,
        n_trials=args.n_trials,
        start_seed=args.start_seed,
        speed_mps=args.speed,
        output_dir=args.output_dir,
        use_dummy_yolo=args.fast_yolo,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
