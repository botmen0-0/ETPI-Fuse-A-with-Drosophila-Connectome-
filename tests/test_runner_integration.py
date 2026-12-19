"""End-to-end integration tests for etip/runner/runner.py across all three modes."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from etip.config.settings import load_config
from etip.runner.modes import ExecutionMode
from etip.runner.runner import EpisodeRunner, TrialResult, run_trial
from etip.scheduler.yolo_scheduler import YoloDetection


def _fast_fake_yolo(frame: np.ndarray) -> tuple[YoloDetection, ...]:
    del frame
    return (
        YoloDetection(
            class_id=0,
            class_name="person",
            confidence=0.85,
            bbox_xyxy=(50.0, 50.0, 150.0, 200.0),
        ),
    )


@pytest.mark.slow
def test_all_three_modes_complete_5mps_trial_and_proposed_saves_cpu() -> None:
    """Baseline, ablation, and proposed all complete a 5 m/s trial; proposed < baseline CPU %."""
    cfg = load_config()
    short_cfg = replace(
        cfg,
        sim=replace(cfg.sim, max_flight_time_s=8.0),
        yolo=replace(cfg.yolo, latency_dist="fixed", median_from_measured=False, fallback_median_s=0.05),
    )

    results: dict[str, TrialResult] = {}
    for mode in (ExecutionMode.BASELINE, ExecutionMode.ABLATION, ExecutionMode.PROPOSED):
        res = run_trial(
            mode=mode,
            speed=5.0,
            seed=0,
            config=short_cfg,
            scenario_name="static_corridor",
            yolo_model_fn=_fast_fake_yolo,
        )
        results[mode.value] = res
        expected_cpu_pct = (
            (res.planner_cpu_s + res.reflex_cpu_s) / res.flight_sim_seconds
        ) * 100.0
        assert res.cpu_percent == pytest.approx(expected_cpu_pct)
        assert res.flight_sim_seconds > 0.5
        assert res.wall_seconds > 0.0
        assert res.rtf > 0.0
        assert len(res.trajectory_log) > 10
        assert res.metrics.cpu_percent == pytest.approx(res.cpu_percent)

    base = results["baseline"]
    abl = results["ablation"]
    prop = results["proposed"]
    assert prop.wake_up_count < base.wake_up_count
    assert abl.wake_up_count < base.wake_up_count
    assert prop.cpu_percent < base.cpu_percent


@pytest.mark.slow
def test_same_seed_reproduces_identical_trial_results() -> None:
    """Re-running run_trial with the same seed reproduces identical trajectories and events."""
    cfg = load_config()
    det_cfg = replace(
        cfg,
        sim=replace(cfg.sim, max_flight_time_s=4.0),
        yolo=replace(cfg.yolo, latency_dist="fixed", median_from_measured=False, fallback_median_s=0.05),
    )
    runner = EpisodeRunner(det_cfg, yolo_model_fn=_fast_fake_yolo)
    r1 = runner.run_trial("proposed", "dynamic_crossing", 5.0, trial_index=1)
    r2 = runner.run_trial("proposed", "dynamic_crossing", 5.0, trial_index=1)

    assert r1.trial_seed == r2.trial_seed
    assert r1.success == r2.success
    assert r1.collided == r2.collided
    assert r1.collision_time == r2.collision_time
    assert r1.wake_up_count == r2.wake_up_count
    assert r1.wake_timestamps_s == r2.wake_timestamps_s
    assert r1.dodge_timestamps_s == r2.dodge_timestamps_s
    assert r1.flight_sim_seconds == pytest.approx(r2.flight_sim_seconds)
    assert r1.min_clearance_m == pytest.approx(r2.min_clearance_m)
    assert np.allclose(r1.trajectory_xy_m, r2.trajectory_xy_m)
    assert r1.yolo_counters["started"] == r2.yolo_counters["started"]
    assert r1.yolo_counters["completed"] == r2.yolo_counters["completed"]
    assert r1.yolo_counters["discarded"] == r2.yolo_counters["discarded"]
    assert r1.yolo_counters["skipped"] == r2.yolo_counters["skipped"]


@pytest.mark.slow
def test_paired_yolo_determinism_under_default_config_and_jitter() -> None:
    """Under default config, wall-clock YOLO jitter does not alter simulated YOLO counters."""
    import time as _time

    cfg = load_config()
    assert cfg.yolo.median_from_measured is False
    short_cfg = replace(cfg, sim=replace(cfg.sim, max_flight_time_s=3.5))

    def _make_timed_fake(delay_s: float):
        def _fn(frame: np.ndarray) -> tuple[YoloDetection, ...]:
            _time.sleep(delay_s)
            return _fast_fake_yolo(frame)

        return _fn

    r_fast = run_trial(
        mode="proposed",
        speed=5.0,
        seed=2,
        config=short_cfg,
        scenario_name="dynamic_crossing",
        yolo_model_fn=_make_timed_fake(0.0005),
    )
    r_slow = run_trial(
        mode="proposed",
        speed=5.0,
        seed=2,
        config=short_cfg,
        scenario_name="dynamic_crossing",
        yolo_model_fn=_make_timed_fake(0.0040),
    )

    assert r_fast.yolo_counters["started"] == r_slow.yolo_counters["started"]
    assert r_fast.yolo_counters["completed"] == r_slow.yolo_counters["completed"]
    assert r_fast.yolo_counters["discarded"] == r_slow.yolo_counters["discarded"]
    assert r_fast.yolo_counters["skipped"] == r_slow.yolo_counters["skipped"]
    assert r_fast.yolo_counters["mean_simulated_latency_s"] == pytest.approx(
        r_slow.yolo_counters["mean_simulated_latency_s"],
        abs=5e-4,
    )
    assert r_slow.yolo_counters["yolo_inference_total_s"] > r_fast.yolo_counters["yolo_inference_total_s"]


@pytest.mark.slow
def test_headless_3s_trial_invariants_and_paired_launch_fairness() -> None:
    """Headless 3s trials preserve monotonic sim_time, counter consistency, and identical paired launches."""
    from etip.runner.modes import create_navigation_mode
    from etip.sim.scenarios import build_scenario
    from etip.utils.seeding import derive_trial_rngs

    cfg = load_config()
    assert cfg.sim.gui is False
    three_sec_cfg = replace(
        cfg,
        sim=replace(cfg.sim, gui=False, max_flight_time_s=3.0),
        yolo=replace(cfg.yolo, latency_dist="fixed", median_from_measured=False, fallback_median_s=0.05),
    )

    # Verify paired fairness: all three modes receive identical launch schedules and sense_teb config.
    specs_by_mode = {}
    modes_by_name = {}
    for mode in (ExecutionMode.BASELINE, ExecutionMode.ABLATION, ExecutionMode.PROPOSED):
        streams = derive_trial_rngs(three_sec_cfg.experiment.master_seed, 3, 5.0)
        spec = build_scenario("dynamic_crossing", speed_mps=5.0, seed=3, cfg=three_sec_cfg)
        specs_by_mode[mode.value] = spec
        modes_by_name[mode.value] = create_navigation_mode(
            mode, three_sec_cfg, spec, streams.sensor_noise
        )

    ref_spec = specs_by_mode["baseline"]
    for name in ("ablation", "proposed"):
        assert len(specs_by_mode[name].dynamic_spheres) == len(ref_spec.dynamic_spheres)
        for s_ref, s_other in zip(ref_spec.dynamic_spheres, specs_by_mode[name].dynamic_spheres):
            assert s_other.launch_time_s == pytest.approx(s_ref.launch_time_s)
            assert np.allclose(s_other.start_pos_m, s_ref.start_pos_m)
            assert np.allclose(s_other.velocity_mps, s_ref.velocity_mps)
        assert modes_by_name[name].sense_teb_config == modes_by_name["baseline"].sense_teb_config

    for mode in (ExecutionMode.BASELINE, ExecutionMode.ABLATION, ExecutionMode.PROPOSED):
        res = run_trial(
            mode=mode,
            speed=5.0,
            seed=3,
            config=three_sec_cfg,
            scenario_name="dynamic_crossing",
            yolo_model_fn=_fast_fake_yolo,
        )
        times = np.array([row[0] for row in res.trajectory_log], dtype=np.float64)
        assert times.size >= 10
        assert np.all(np.diff(times) > 0.0)
        assert res.flight_sim_seconds == pytest.approx(float(times[-1]))
        assert res.wake_up_count == len(res.wake_timestamps_s)
        assert len(res.dodge_events) == len(res.dodge_timestamps_s)
        started = int(res.yolo_counters["started"])
        completed = int(res.yolo_counters["completed"])
        discarded = int(res.yolo_counters["discarded"])
        assert completed + discarded <= started <= completed + discarded + 1
