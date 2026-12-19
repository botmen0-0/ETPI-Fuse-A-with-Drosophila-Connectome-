"""Verification tests for unified navigation modes (baseline, ablation, proposed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from etip.config.settings import load_config
from etip.runner.modes import (
    AblationMode,
    BaselineMode,
    ExecutionMode,
    ProposedMode,
    create_navigation_mode,
)
from etip.sim.env import DroneState
from etip.sim.scenarios import build_scenario
from etip.utils.seeding import derive_trial_rngs
from etip.utils.timing import TimingRegistry
from scripts.test_looming_offline import make_disc_frame


def test_modes_share_identical_scenario_seeds_and_sense_teb_config() -> None:
    """All three modes receive identical paired scenario specs, sensor RNGs, and sense_teb params."""
    cfg = load_config()
    speed = 5.0
    trial_idx = 3

    specs = [build_scenario("dynamic_crossing", speed, trial_idx, cfg) for _ in range(3)]
    modes = [
        create_navigation_mode(
            mode,
            cfg,
            specs[i],
            derive_trial_rngs(cfg.experiment.master_seed, trial_idx, speed).sensor_noise,
            TimingRegistry(),
        )
        for i, mode in enumerate((ExecutionMode.BASELINE, ExecutionMode.ABLATION, ExecutionMode.PROPOSED))
    ]

    for m in modes:
        m.reset()

    for m in modes[1:]:
        assert m.sense_teb_config == modes[0].sense_teb_config
        assert m.scenario_spec.static_footprints_xy == modes[0].scenario_spec.static_footprints_xy
        assert m.global_path.success is True
        assert np.allclose(m.global_path.waypoints_xy_m, modes[0].global_path.waypoints_xy_m)
        for s_a, s_b in zip(
            modes[0].scenario_spec.dynamic_spheres,
            m.scenario_spec.dynamic_spheres,
        ):
            assert s_a.launch_time_s == pytest.approx(s_b.launch_time_s)
            assert np.allclose(s_a.start_pos_m, s_b.start_pos_m)
            assert np.allclose(s_a.velocity_mps, s_b.velocity_mps)

    # Identical sensor_noise RNG streams across all three modes.
    draws = [m._sensor_rng.normal(size=6) for m in modes]
    assert np.allclose(draws[0], draws[1])
    assert np.allclose(draws[0], draws[2])


def test_baseline_20hz_vs_duty_cycled_modes_teb_rate() -> None:
    """Baseline runs TEB & sense_teb at ~20 Hz with no sleep; proposed is much lower."""
    cfg = load_config()
    spec = build_scenario("static_corridor", 5.0, seed=0, cfg=cfg)
    regs = {m: TimingRegistry() for m in ExecutionMode}

    base = BaselineMode(
        cfg, spec, derive_trial_rngs(cfg.experiment.master_seed, 0, 5.0).sensor_noise, regs[ExecutionMode.BASELINE]
    )
    abl = AblationMode(
        cfg, spec, derive_trial_rngs(cfg.experiment.master_seed, 0, 5.0).sensor_noise, regs[ExecutionMode.ABLATION]
    )
    prop = ProposedMode(
        cfg, spec, derive_trial_rngs(cfg.experiment.master_seed, 0, 5.0).sensor_noise, regs[ExecutionMode.PROPOSED]
    )
    for m in (base, abl, prop):
        m.reset()

    duration_s = 4.0
    dt_s = 0.025  # 40 Hz step grid -> 20 Hz ticks every 2nd step
    n_steps = int(round(duration_s / dt_s))

    for idx in range(n_steps):
        t_s = idx * dt_s
        x_m = min(11.5, 2.0 * t_s)
        state = DroneState(
            position_m=np.array([x_m, 0.0, cfg.sim.flight_altitude_m]),
            velocity_mps=np.array([2.0, 0.0, 0.0]),
            quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
            rpy_rad=np.zeros(3),
            ang_vel_rps=np.zeros(3),
            sim_time_s=t_s,
        )
        out_b = base.plan_step(state, t_s)
        out_a = abl.plan_step(state, t_s)
        out_p = prop.plan_step(state, t_s)

        assert out_b.is_sleeping is False
        assert out_b.yolo_should_run is True
        assert out_a.dodge_triggered is False
        assert out_p.dodge_triggered is False

    base_rate_hz = base.teb_call_count / duration_s
    abl_rate_hz = abl.teb_call_count / duration_s
    prop_rate_hz = prop.teb_call_count / duration_s

    assert base_rate_hz == pytest.approx(20.0, abs=0.5)
    assert base.sense_teb_call_count == base.teb_call_count
    assert abl_rate_hz < 5.0
    assert prop_rate_hz < 5.0
    assert regs[ExecutionMode.BASELINE].total_s("planner") > 0.0
    assert regs[ExecutionMode.PROPOSED].total_s("planner") > 0.0


def test_only_proposed_mode_triggers_tier3_on_looming_frames() -> None:
    """Ablation ignores looming frames; Proposed triggers Tier 3 dodge + YOLO discard."""
    cfg = load_config()
    spec = build_scenario("dynamic_crossing", 5.0, seed=0, cfg=cfg)
    abl = AblationMode(
        cfg, spec, derive_trial_rngs(cfg.experiment.master_seed, 0, 5.0).sensor_noise, TimingRegistry()
    )
    prop = ProposedMode(
        cfg, spec, derive_trial_rngs(cfg.experiment.master_seed, 0, 5.0).sensor_noise, TimingRegistry()
    )
    abl.reset()
    prop.reset()

    h, w = cfg.sim.forward_cam_height, cfg.sim.forward_cam_width
    radii = np.linspace(10.0, 26.0, 6)
    prop_triggered = False
    abl_triggered = False

    for i, r in enumerate(radii):
        t_s = i / cfg.sim.forward_cam_hz
        frame = make_disc_frame(h, w, float(r))
        state = DroneState(
            position_m=np.array([2.0, 0.0, cfg.sim.flight_altitude_m]),
            velocity_mps=np.array([1.5, 0.0, 0.0]),
            quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
            rpy_rad=np.zeros(3),
            ang_vel_rps=np.zeros(3),
            sim_time_s=t_s,
        )
        oa = abl.plan_step(state, t_s, forward_gray=frame)
        op = prop.plan_step(state, t_s, forward_gray=frame)
        abl_triggered = abl_triggered or oa.dodge_triggered
        if op.dodge_triggered:
            prop_triggered = True
            assert op.yolo_discard_event is True
            assert op.yolo_should_run is False

    assert abl_triggered is False
    assert prop_triggered is True


def test_single_initial_astar_solve_and_3d_scenario_truth() -> None:
    """Mode constructor does not run A*; reset() runs and times Tier 1 replan_from once per episode."""
    cfg = load_config()
    spec = build_scenario("dynamic_crossing", 5.0, seed=0, cfg=cfg)
    for cls in (BaselineMode, AblationMode, ProposedMode):
        reg = TimingRegistry()
        mode = cls(
            cfg, spec, derive_trial_rngs(cfg.experiment.master_seed, 0, 5.0).sensor_noise, reg
        )
        assert reg.call_count("planner") == 0
        assert mode.global_path.status == "uninitialized"
        mode.reset()
        assert reg.call_count("planner") == 1
        assert mode.global_path.success is True
        mode.reset()
        assert reg.call_count("planner") == 2


@pytest.mark.slow
def test_always_render_forward_camera_preserves_channel_separation(monkeypatch: pytest.MonkeyPatch) -> None:
    """When sim.always_render_forward_camera=True, baseline/ablation render at 120 Hz but drop frames."""
    from dataclasses import replace

    from etip.runner.runner import run_trial
    from etip.sim.env import EtipSimEnv

    cfg = load_config()
    assert cfg.sim.always_render_forward_camera is False
    fair_cfg = replace(
        cfg,
        sim=replace(cfg.sim, always_render_forward_camera=True, max_flight_time_s=0.25),
        yolo=replace(cfg.yolo, latency_dist="fixed", fallback_median_s=0.10),
    )

    render_calls = 0
    orig_get_fwd = EtipSimEnv.get_forward_frame

    def counted_get_fwd(self):  # type: ignore[no-untyped-def]
        nonlocal render_calls
        render_calls += 1
        return orig_get_fwd(self)

    monkeypatch.setattr(EtipSimEnv, "get_forward_frame", counted_get_fwd)

    res_abl = run_trial(
        mode="ablation",
        speed=5.0,
        seed=0,
        config=fair_cfg,
        scenario_name="static_corridor",
        yolo_model_fn=lambda f: (),
    )
    assert render_calls >= 28  # ~30 ticks at 120 Hz over 0.25 s
    assert res_abl.reflex_cpu_s == 0.0
    assert res_abl.dodge_events == ()


def test_teb_solve_count_separated_from_wake_up_count_on_dead_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dead-end fallback + retry increments wake_up_count by 1 and teb_solve_count by 2 in all modes."""
    from etip.tier2.state_machine import WakeReason
    from etip.tier2.teb import TebLocalPlanner, TebTrajectory

    cfg = load_config()
    spec = build_scenario("dynamic_crossing", 5.0, seed=0, cfg=cfg)
    orig_plan = TebLocalPlanner.plan
    call_idx = {"n": 0}

    def fake_fail_then_succeed(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        call_idx["n"] += 1
        traj: TebTrajectory = orig_plan(self, *args, **kwargs)
        if call_idx["n"] % 2 == 1:
            return TebTrajectory(
                waypoints=traj.waypoints,
                positions_xy_m=traj.positions_xy_m,
                velocities_xy_mps=traj.velocities_xy_mps,
                timestamps_s=traj.timestamps_s,
                dt_s=traj.dt_s,
                total_duration_s=traj.total_duration_s,
                feasible=False,
                status="infeasible",
                min_clearance_m=traj.min_clearance_m,
                max_speed_mps=traj.max_speed_mps,
                max_accel_mps2=traj.max_accel_mps2,
                solve_time_ms=traj.solve_time_ms,
                cost=traj.cost,
            )
        return traj

    monkeypatch.setattr(TebLocalPlanner, "plan", fake_fail_then_succeed)

    state = DroneState(
        position_m=np.array([0.0, 0.0, cfg.sim.flight_altitude_m]),
        velocity_mps=np.array([1.5, 0.0, 0.0]),
        quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
        rpy_rad=np.zeros(3),
        ang_vel_rps=np.zeros(3),
        sim_time_s=0.0,
    )

    for mode_cls in (BaselineMode, AblationMode, ProposedMode):
        mode = mode_cls(
            cfg, spec, derive_trial_rngs(cfg.experiment.master_seed, 0, 5.0).sensor_noise, TimingRegistry()
        )
        mode.reset()
        out = mode.plan_step(state, 0.0)
        assert out.wake_reason == WakeReason.DEAD_END
        assert mode.wake_up_count == 1
        assert mode.teb_solve_count == 2
        assert mode.teb_call_count == 1


def test_mode_encapsulation_properties_and_duty_cycled_reset() -> None:
    """BaseNavigationMode exposes typed properties and reset() re-zeros latest 3D kinematics."""
    cfg = load_config()
    spec = build_scenario("dynamic_crossing", 5.0, seed=0, cfg=cfg)
    rng = derive_trial_rngs(cfg.experiment.master_seed, 0, 5.0).sensor_noise

    baseline = BaselineMode(cfg, spec, rng, TimingRegistry())
    baseline.reset()
    assert baseline.state_machine is None
    assert baseline.tier3_dodge is None
    assert baseline.last_dodge_cmd is None
    assert baseline.false_triggers == ()

    proposed = ProposedMode(cfg, spec, rng, TimingRegistry())
    proposed.reset()
    assert proposed.state_machine is not None
    assert proposed.tier3_dodge is not None
    assert proposed.false_triggers == ()

    moved_state = DroneState(
        position_m=np.array([3.2, -1.1, 1.8]),
        velocity_mps=np.array([1.4, 0.3, -0.5]),
        quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
        rpy_rad=np.zeros(3),
        ang_vel_rps=np.zeros(3),
        sim_time_s=0.1,
    )
    out = proposed.plan_step(moved_state, sim_time_s=0.1, forward_gray=np.zeros((72, 96), dtype=np.uint8))
    assert out.dodge_cmd is not None
    assert out.dodge_cmd is proposed.last_dodge_cmd
    assert np.allclose(proposed._latest_drone_pos_3d, moved_state.position_m)
    assert np.allclose(proposed._latest_drone_vel_3d, moved_state.velocity_mps)

    proposed.reset()
    assert proposed.last_dodge_cmd is None
    assert np.allclose(proposed._latest_drone_pos_3d, spec.start_pos_m)
    assert np.allclose(proposed._latest_drone_vel_3d, np.zeros(3))


def test_runner_has_no_getattr_or_print_calls() -> None:
    """runner.py avoids getattr private-member hacks and print() calls."""
    import ast

    runner_src = (
        Path(__file__).resolve().parents[1] / "etip" / "runner" / "runner.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(runner_src)
    call_names = [
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    private_attrs = [
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr in {"_tier3_dodge", "_last_dodge_cmd"}
    ]
    assert "getattr" not in call_names
    assert "print" not in call_names
    assert private_attrs == []
