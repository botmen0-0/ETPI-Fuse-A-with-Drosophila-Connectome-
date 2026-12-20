"""Verification tests for YOLOv8n scheduler, latency contention model, and counters."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from etip.config.settings import load_config
from etip.runner.modes import ProposedMode
from etip.scheduler.latency import LatencyModel, PlannerLoadTracker
from etip.scheduler.yolo_scheduler import YoloDetection, YoloScheduler
from etip.sim.env import EtipSimEnv, TargetCommand
from etip.sim.scenarios import build_scenario, spawn_scenario
from etip.utils.seeding import derive_trial_rngs
from etip.utils.timing import TimingRegistry


def _fake_detector(frame: np.ndarray) -> tuple[YoloDetection, ...]:
    del frame
    return (
        YoloDetection(
            class_id=0,
            class_name="person",
            confidence=0.9,
            bbox_xyxy=(10.0, 20.0, 100.0, 200.0),
        ),
    )


def test_latency_model_seeded_determinism_and_contention() -> None:
    """Same seed produces identical latency sequence; planner_load scales as 1/(1-load)."""
    cfg = load_config()
    yolo_cfg = replace(cfg.yolo, median_from_measured=False, fallback_median_s=0.10)

    lm_a = LatencyModel(yolo_cfg)
    lm_b = LatencyModel(yolo_cfg)
    rng_a = derive_trial_rngs(42, 0, 5.0).yolo_latency
    rng_b = derive_trial_rngs(42, 0, 5.0).yolo_latency

    seq_a = [lm_a.sample_s(rng_a, planner_load=0.0) for _ in range(10)]
    seq_b = [lm_b.sample_s(rng_b, planner_load=0.0) for _ in range(10)]
    assert np.allclose(seq_a, seq_b)

    # Contention factor 1 / (1 - 0.5) = 2.0 on identical RNG draw.
    rng_zero = derive_trial_rngs(42, 1, 5.0).yolo_latency
    rng_half = derive_trial_rngs(42, 1, 5.0).yolo_latency
    assert lm_a.sample_s(rng_half, planner_load=0.5) == pytest.approx(
        2.0 * lm_a.sample_s(rng_zero, planner_load=0.0)
    )

    tracker = PlannerLoadTracker(window_s=1.0, max_load=0.95)
    tracker.record(0.5, 0.15)
    tracker.record(1.0, 0.15)
    assert tracker.current_load(1.0) == pytest.approx(0.30)
    # After 1.6s, sample at 0.5s has left the 1.0s trailing window.
    assert tracker.current_load(1.6) == pytest.approx(0.15)
    # At t=0.005s after a 10ms initial solve, load is 0.01/1.0 = 0.01 (not saturated).
    tracker.reset()
    tracker.record(0.005, 0.01)
    assert tracker.current_load(0.005) == pytest.approx(0.01)


def test_scheduler_scripted_counters_completed_discarded_skipped() -> None:
    """Fake model + fake clock verifies exact started/completed/discarded/skipped counts."""
    cfg = load_config()
    yolo_cfg = replace(
        cfg.yolo,
        latency_dist="fixed",
        median_from_measured=False,
        fallback_median_s=0.10,
        skip_if_sleep_lt_median=True,
        discard_on_checkpoint_wake=False,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    rng = derive_trial_rngs(42, 0, 5.0).yolo_latency
    reg = TimingRegistry()
    sched = YoloScheduler(yolo_cfg, LatencyModel(yolo_cfg), timing_registry=reg, model_fn=_fake_detector)

    # 1. Not sleeping -> does not start and does not count as skip_if_sleep_lt_median.
    r0 = sched.step(0.00, frame, rng, opportunistic=True, is_sleeping=False, expected_remaining_sleep_s=0.5)
    assert not r0.started and not r0.skipped

    # 2. Sleeping but remaining sleep (0.05s) < median (0.10s) -> skipped += 1.
    r1 = sched.step(0.05, frame, rng, opportunistic=True, is_sleeping=True, expected_remaining_sleep_s=0.05)
    assert r1.skipped and r1.skipped_reason == "sleep_lt_median"

    # 3. Sleeping with enough budget (0.30s >= 0.10s) -> starts, pending until t=0.20s.
    r2 = sched.step(0.10, frame, rng, opportunistic=True, is_sleeping=True, expected_remaining_sleep_s=0.30)
    assert r2.started and r2.pending and not r2.completed

    r3 = sched.step(0.15, frame, rng, opportunistic=True, is_sleeping=True, expected_remaining_sleep_s=0.25)
    assert r3.pending and not r3.completed

    r4 = sched.step(0.20, frame, rng, opportunistic=True, is_sleeping=True, expected_remaining_sleep_s=0.20)
    assert r4.completed and r4.num_detections == 1
    assert r4.started and r4.pending  # Completed job 1 and immediately admitted job 2.

    # 4. Pending 2nd job discarded on Tier 3 dodge at t=0.23s.
    r5 = sched.step(
        0.23,
        frame,
        rng,
        opportunistic=True,
        is_sleeping=False,
        dodge_triggered=True,
        dodge_active=True,
        wake_reason="interrupt",
    )
    assert r5.discarded and not r5.pending and not r5.started

    # 5. Start 3rd job at t=0.60s; checkpoint wake at t=0.65s does NOT discard (flag=False), delivers at t=0.70s.
    r6 = sched.step(0.60, frame, rng, opportunistic=True, is_sleeping=True, expected_remaining_sleep_s=0.25)
    assert r6.started and r6.pending
    r7 = sched.step(0.65, None, rng, opportunistic=True, is_sleeping=True, wake_reason="checkpoint", expected_remaining_sleep_s=0.5)
    assert not r7.discarded and r7.pending
    r8 = sched.step(0.70, None, rng, opportunistic=True, is_sleeping=True, expected_remaining_sleep_s=0.45)
    assert r8.completed and not r8.pending

    stats = sched.stats(flight_sim_s=1.0, wall_time_s=0.5)
    assert stats["started"] == 3
    assert stats["completed"] == 2
    assert stats["discarded"] == 1
    assert stats["skipped"] == 1
    assert stats["simulated_fps"] == pytest.approx(2.0)
    assert stats["wall_clock_fps"] == pytest.approx(4.0)
    assert stats["rtf"] == pytest.approx(2.0)
    assert reg.total_s("yolo") > 0.0

    # Variant with discard_on_checkpoint_wake=True discards on checkpoint wake.
    sched_strict = YoloScheduler(
        replace(yolo_cfg, discard_on_checkpoint_wake=True),
        LatencyModel(replace(yolo_cfg, discard_on_checkpoint_wake=True)),
        model_fn=_fake_detector,
    )
    sched_strict.step(0.0, frame, rng, opportunistic=True, is_sleeping=True, expected_remaining_sleep_s=0.5)
    r_cp = sched_strict.step(0.05, None, rng, opportunistic=True, is_sleeping=True, wake_reason="checkpoint", expected_remaining_sleep_s=0.5)
    assert r_cp.discarded is True


def test_scheduler_best_effort_baseline_ignores_sleep_gate() -> None:
    """Best-effort mode starts YOLO jobs when idle regardless of sleep state."""
    cfg = load_config()
    yolo_cfg = replace(cfg.yolo, latency_dist="fixed", median_from_measured=False, fallback_median_s=0.05)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    rng = derive_trial_rngs(42, 0, 5.0).yolo_latency
    sched = YoloScheduler(yolo_cfg, LatencyModel(yolo_cfg), model_fn=_fake_detector)

    r0 = sched.step(0.00, frame, rng, opportunistic=False, is_sleeping=False, expected_remaining_sleep_s=0.0)
    assert r0.started and r0.pending
    r1 = sched.step(0.05, None, rng, opportunistic=False, is_sleeping=False, expected_remaining_sleep_s=0.0)
    assert r1.completed and not r1.pending


@pytest.mark.slow
def test_short_flight_sim_time_advances_smoothly_during_pending_yolo() -> None:
    """During a pending YOLO job, 240 Hz physics and 120 Hz Tier 3 keep advancing sim_time."""
    cfg = load_config()
    yolo_cfg = replace(cfg.yolo, latency_dist="fixed", median_from_measured=False, fallback_median_s=0.10)
    spec = build_scenario("static_corridor", 5.0, seed=0, cfg=cfg)
    streams = derive_trial_rngs(cfg.experiment.master_seed, 0, 5.0)
    reg = TimingRegistry()
    mode = ProposedMode(cfg, spec, streams.sensor_noise, timing_registry=reg)
    mode.reset()
    sched = YoloScheduler(yolo_cfg, LatencyModel(yolo_cfg), timing_registry=reg, model_fn=_fake_detector)

    sim_times_during_pending: list[float] = []
    forward_ticks_during_pending = 0

    with EtipSimEnv(cfg) as env:
        state = env.reset(seed=streams.trial_seed)
        world = spawn_scenario(env.client_id, spec)
        for _ in range(int(1.0 * cfg.sim.physics_hz)):
            fwd = env.get_forward_frame() if env.is_forward_frame_tick else None
            m_out = mode.plan_step(state, env.sim_time, forward_gray=fwd, dynamic_threat_active=False)
            y_res = sched.step(
                sim_time_s=env.sim_time,
                rgb_frame_or_fn=env.get_downward_frame,
                latency_rng=streams.yolo_latency,
                opportunistic=True,
                is_sleeping=m_out.is_sleeping,
                expected_remaining_sleep_s=m_out.expected_remaining_sleep_s,
                dodge_active=m_out.dodge_active,
                dodge_triggered=m_out.dodge_triggered,
                wake_reason=None if m_out.wake_reason is None else m_out.wake_reason.value,
            )
            if y_res.pending:
                sim_times_during_pending.append(env.sim_time)
                if env.is_forward_frame_tick:
                    forward_ticks_during_pending += 1

            state = env.step(m_out.target_cmd)
            world.step(state.sim_time_s)

    assert len(sim_times_during_pending) >= 15
    assert forward_ticks_during_pending >= 7
    assert np.allclose(np.diff(sim_times_during_pending[:10]), 1.0 / cfg.sim.physics_hz)
    assert sched.stats(flight_sim_s=1.0)["completed"] >= 3


def test_frozen_calibration_and_default_decoupled_anchor() -> None:
    """Default config keeps median_s() decoupled from measurements; calibrate_median freezes anchor."""
    cfg = load_config()
    assert cfg.yolo.median_from_measured is False

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    lm = LatencyModel(cfg.yolo)
    lm.record_measurement(0.999)
    assert lm.median_s() == pytest.approx(cfg.yolo.fallback_median_s)
    assert lm.measurements_s == (0.999,)

    sched = YoloScheduler(cfg.yolo, latency_model=LatencyModel(cfg.yolo), model_fn=_fake_detector)
    calibrated = sched.calibrate_median(frame, n_trials=2)
    assert calibrated > 0.0
    assert sched._latency_model.frozen_median_s == pytest.approx(calibrated)
    sched._latency_model.record_measurement(1.234)
    assert sched._latency_model.median_s() == pytest.approx(calibrated)


def test_yolo_device_auto_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    """yolo.device='auto' resolves to 'cuda:0' when CUDA is available and 'cpu' otherwise."""
    import torch

    from etip.scheduler.yolo_scheduler import resolve_yolo_device

    assert resolve_yolo_device("cpu") == "cpu"
    assert resolve_yolo_device("cuda:0") == "cuda:0"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_yolo_device("auto") == "cuda:0"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_yolo_device("auto") == "cpu"
