"""Verification tests for eval/metrics.py and scripts/run_benchmark.py."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from etip.config.settings import load_config
from etip.eval.metrics import (
    TrialMetricsRecord,
    aggregate_trial_metrics,
    append_trial_jsonl,
    compute_path_recovery_rmse,
    load_results_jsonl,
    save_results_csv,
)
from scripts import run_benchmark as rb


def test_path_recovery_rmse_on_toy_data() -> None:
    """Path recovery RMSE is None without dodges and exact over recovery window."""
    ref = [(0.0, 0.0), (10.0, 0.0)]
    traj = [
        (0.0, 0.0, 0.0, 1.0),
        (1.0, 1.0, 0.5, 1.0),
        (1.5, 1.5, 0.5, 1.0),
        (2.0, 2.0, 0.1, 1.0),  # within eps=0.15 -> stops here
        (2.5, 2.5, 9.9, 1.0),  # must be ignored after recovery
    ]
    assert compute_path_recovery_rmse(traj, ref, ()) is None

    rmse = compute_path_recovery_rmse(
        trajectory_log=traj,
        pre_dodge_reference=ref,
        dodge_timestamps_s=(1.0,),
        recovery_epsilon_m=0.15,
        max_recovery_window_s=3.0,
    )
    expected = math.sqrt((0.5**2 + 0.5**2 + 0.1**2) / 3.0)
    assert rmse == pytest.approx(expected)


def test_aggregate_metrics_and_serialization(tmp_path: Path) -> None:
    """Aggregation computes all 6 metric groups accurately and round-trips CSV/JSONL."""
    r1 = TrialMetricsRecord(
        mode="proposed",
        scenario="dynamic_crossing",
        speed_mps=5.0,
        trial_index=0,
        trial_seed=100,
        success=True,
        collided=False,
        flight_time_s=10.0,
        min_clearance_m=0.5,
        planner_cpu_s=0.10,
        reflex_cpu_s=0.20,
        cpu_percent=3.0,
        yolo_inference_s=1.0,
        yolo_frames_completed=50,
        yolo_frames_discarded=2,
        yolo_throughput_fps=5.0,
        num_tier2_wakes=4,
        num_tier3_dodges=1,
        z_profile_cpu_s=0.05,
        yolo_started=53,
        yolo_skipped=4,
        rtf=2.0,
        path_recovery_rmse_m=0.40,
        num_false_triggers=0,
    )
    r2 = TrialMetricsRecord(
        mode="proposed",
        scenario="dynamic_crossing",
        speed_mps=5.0,
        trial_index=1,
        trial_seed=101,
        success=False,
        collided=True,
        flight_time_s=5.0,
        min_clearance_m=0.2,
        planner_cpu_s=0.10,
        reflex_cpu_s=0.10,
        cpu_percent=4.0,
        yolo_inference_s=0.5,
        yolo_frames_completed=20,
        yolo_frames_discarded=1,
        yolo_throughput_fps=4.0,
        num_tier2_wakes=6,
        num_tier3_dodges=0,
        z_profile_cpu_s=0.0,
        yolo_started=21,
        yolo_skipped=2,
        rtf=1.0,
        path_recovery_rmse_m=None,
        num_false_triggers=1,
    )

    jsonl_path = tmp_path / "trials.jsonl"
    append_trial_jsonl(r1, jsonl_path)
    append_trial_jsonl(r2, jsonl_path)
    loaded = load_results_jsonl(jsonl_path)
    assert len(loaded) == 2
    assert loaded[0] == r1
    assert loaded[1] == r2

    csv_path = save_results_csv(loaded, tmp_path / "trials.csv")
    assert csv_path.is_file()

    summaries = aggregate_trial_metrics(loaded)
    assert len(summaries) == 1
    s = summaries[0]
    assert s.n_trials == 2
    assert s.avoidance_rate == pytest.approx(0.5)
    assert s.collision_rate == pytest.approx(0.5)
    assert s.median_cpu_percent == pytest.approx(3.5)
    assert s.median_planner_cpu_percent == pytest.approx(1.5)
    assert s.median_z_profile_cpu_percent == pytest.approx(0.25)
    assert s.median_reflex_cpu_percent == pytest.approx(2.0)
    assert s.median_yolo_cpu_percent == pytest.approx(10.0)
    assert s.total_yolo_started == 74
    assert s.total_yolo_completed == 70
    assert s.total_yolo_discarded == 3
    assert s.total_yolo_skipped == 6
    assert s.n_recovery_trials == 1
    assert s.median_path_recovery_rmse_m == pytest.approx(0.40)
    assert s.false_trigger_trial_rate == pytest.approx(0.5)
    assert s.mean_false_triggers_per_flight == pytest.approx(0.5)
    assert s.median_wake_ups == pytest.approx(5.0)


def test_benchmark_matrix_counts_and_resume_skips_completed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matrix sizes match spec (270 main, 90 d_sweep) and resume skips saved trials."""
    cfg = load_config()
    main_specs = rb.build_trial_matrix(cfg, groups=("main",))
    assert len(main_specs) == 3 * 3 * 30  # 270 flights
    sweep_30 = rb.build_trial_matrix(cfg, groups=("d_sweep",))
    assert len(sweep_30) == 3 * 30  # 90 flights
    sweep_15 = rb.build_trial_matrix(cfg, groups=("d_sweep",), d_sweep_n=15)
    assert len(sweep_15) == 3 * 15  # 45 flights
    sens = rb.build_trial_matrix(cfg, groups=("sensitivity",), n_trials=10)
    assert len(sens) == 3 * 10

    executed_keys: list[tuple[object, ...]] = []

    def fake_exec(spec: rb.BenchmarkTrialSpec, _cfg) -> TrialMetricsRecord:
        executed_keys.append(spec.key)
        return TrialMetricsRecord(
            mode=spec.mode,
            scenario=spec.scenario,
            speed_mps=spec.speed_mps,
            trial_index=spec.seed,
            trial_seed=spec.seed,
            success=True,
            collided=False,
            flight_time_s=4.0,
            min_clearance_m=0.8,
            planner_cpu_s=0.05,
            reflex_cpu_s=0.05,
            cpu_percent=2.5,
            yolo_inference_s=0.2,
            yolo_frames_completed=10,
            yolo_frames_discarded=0,
            yolo_throughput_fps=2.5,
            num_tier2_wakes=4,
            num_tier3_dodges=0,
            experiment_group=spec.experiment_group,
            lookahead_m=spec.lookahead_m,
            sense_range_m=spec.sense_range_m,
            sense_delay_s=spec.sense_delay_s,
            yolo_started=10,
            yolo_skipped=0,
            rtf=2.0,
        )

    monkeypatch.setattr(rb, "_execute_one_spec", fake_exec)

    # First run: pilot-only runs 3 trials and saves them.
    out_dir = tmp_path / "bench"
    rb.run_benchmark(
        cfg=cfg,
        output_dir=out_dir,
        groups=("d_sweep",),
        d_sweep_n=2,  # 3 D-values * 2 = 6 total trials
        pilot_only=True,
    )
    assert len(executed_keys) == 3
    assert len(load_results_jsonl(out_dir / "benchmark_trials.jsonl")) == 3

    # Resume run: skips the 3 saved trials and executes ONLY the 3 remaining ones.
    executed_keys.clear()
    rb.run_benchmark(
        cfg=cfg,
        output_dir=out_dir,
        groups=("d_sweep",),
        d_sweep_n=2,
        skip_pilot=True,
    )
    assert len(executed_keys) == 3
    assert len(load_results_jsonl(out_dir / "benchmark_trials.jsonl")) == 6
    assert (out_dir / "benchmark_trials.csv").is_file()
    assert (out_dir / "benchmark_summary.csv").is_file()
    assert (out_dir / "benchmark_manifest.json").is_file()
