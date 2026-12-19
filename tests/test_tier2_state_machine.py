"""Unit tests for Tier 2 Wake-and-Plan / Sleep-and-Wait state machine."""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
import pytest

from etip.config.settings import load_config
from etip.tier2.state_machine import IntermittentPlannerSM, PlannerState, WakeReason
from etip.tier2.teb import TebLocalPlanner, TebObstacle


def test_sm_blind_sleep_and_checkpoint_wake_vs_continuous() -> None:
    """sense_teb() is NOT called during sleep; intermittent wakes << 20 Hz continuous."""
    cfg = load_config()
    route = np.column_stack([np.linspace(0.0, 12.0, 49), np.zeros(49)])

    sense_calls: list[float] = []

    def fake_sense(t_s: float, pos_xy: np.ndarray, yaw: float) -> tuple[TebObstacle, ...]:
        del pos_xy, yaw
        sense_calls.append(t_s)
        return ()

    teb_inter = TebLocalPlanner(cfg.tier2, cfg.drone, flight_altitude_m=cfg.sim.flight_altitude_m)
    sm_inter = IntermittentPlannerSM(
        cfg=cfg.tier2,
        teb_planner=teb_inter,
        continuous_mode=False,
        sense_teb_fn=fake_sense,
    )
    sm_inter.reset(global_waypoints_xy_m=route, goal_xy_m=route[-1])

    # Tick 0: initial WAKE_AND_PLAN -> calls sense_teb ONCE, then enters SLEEP_AND_WAIT.
    d0 = sm_inter.step(0.0, current_xy_m=[0.0, 0.0], current_vel_xy_mps=[1.5, 0.0])
    assert d0.did_plan is True
    assert d0.wake_reason == WakeReason.INITIAL
    assert d0.is_sleeping is True
    assert d0.state == PlannerState.SLEEP_AND_WAIT
    assert d0.expected_remaining_sleep_s > 0.0
    assert len(sense_calls) == 1

    # Intermediate steps while far from checkpoint D (at ~4.0 m) -> MUST remain blind!
    for idx in range(1, 20):
        t_s = idx * 0.05
        x_m = 1.5 * t_s  # reaches 1.425 m, still > 1.5 m away from D=4.0 m
        dec = sm_inter.step(t_s, current_xy_m=[x_m, 0.0], current_vel_xy_mps=[1.5, 0.0])
        assert dec.is_sleeping is True
        assert dec.did_plan is False
        assert dec.command_waypoint is not None
    assert len(sense_calls) == 1

    # Advance near checkpoint D (x = 2.7 m -> 1.3 m from D=4.0 m <= wake_distance_m=1.5 m)
    d_cp = sm_inter.step(1.80, current_xy_m=[2.7, 0.0], current_vel_xy_mps=[1.5, 0.0])
    assert d_cp.did_plan is True
    assert d_cp.wake_reason == WakeReason.CHECKPOINT
    assert d_cp.is_sleeping is True
    assert len(sense_calls) == 2

    # Compare wake counts over a 4-second cruise at 2.0 m/s: intermittent vs 20 Hz continuous.
    sense_calls.clear()
    sm_inter.reset(global_waypoints_xy_m=route, goal_xy_m=route[-1])
    for step_idx in range(80):  # 4.0 s at 20 Hz step
        t_s = step_idx * 0.05
        x_m = min(11.5, 2.0 * t_s)
        sm_inter.step(t_s, current_xy_m=[x_m, 0.0], current_vel_xy_mps=[2.0, 0.0])

    cont_calls = 0

    def fake_sense_cont(t_s: float, pos_xy: np.ndarray, yaw: float) -> tuple[TebObstacle, ...]:
        nonlocal cont_calls
        del t_s, pos_xy, yaw
        cont_calls += 1
        return ()

    teb_cont = TebLocalPlanner(cfg.tier2, cfg.drone, flight_altitude_m=cfg.sim.flight_altitude_m)
    sm_cont = IntermittentPlannerSM(
        cfg=cfg.tier2,
        teb_planner=teb_cont,
        continuous_mode=True,
        sense_teb_fn=fake_sense_cont,
    )
    sm_cont.reset(global_waypoints_xy_m=route, goal_xy_m=route[-1])
    for step_idx in range(80):
        t_s = step_idx * 0.05
        x_m = min(11.5, 2.0 * t_s)
        sm_cont.step(t_s, current_xy_m=[x_m, 0.0], current_vel_xy_mps=[2.0, 0.0])

    assert sm_inter.wake_count < sm_cont.wake_count
    assert sm_inter.wake_count <= 10
    assert sm_cont.wake_count == 80
    assert cont_calls == 80


def test_sm_dead_end_triggers_tier1_replan() -> None:
    """Infeasible TEB plan triggers Tier 1 replan_from and recovers cleanly."""
    cfg = load_config()
    blocked_wall = ((3.5, -3.0, 4.5, 3.0),)
    initial_route = np.column_stack([np.linspace(0.0, 8.0, 33), np.zeros(33)])
    detour_route = np.array([[0.0, 0.0], [1.5, 1.5], [3.5, 1.5], [5.5, 0.0], [8.0, 0.0]])

    replan_calls: list[tuple[np.ndarray, np.ndarray]] = []

    def fake_tier1_replan(cur_xy: np.ndarray, goal_xy: np.ndarray) -> np.ndarray:
        replan_calls.append((cur_xy.copy(), goal_xy.copy()))
        return detour_route

    # Remove wall after Tier 1 routes around it, or test with wall only over y in [-3, 1.0].
    partial_wall = ((3.5, -3.0, 4.5, 0.8),)
    teb = TebLocalPlanner(cfg.tier2, cfg.drone, flight_altitude_m=cfg.sim.flight_altitude_m)
    sm = IntermittentPlannerSM(
        cfg=cfg.tier2,
        teb_planner=teb,
        continuous_mode=False,
        sense_teb_fn=lambda t, p, y: (),
        tier1_replan_fn=fake_tier1_replan,
        static_footprints_xy=partial_wall,
    )
    # Initial straight route ends at [4.0, 0.0] inside partial_wall -> TEB infeasible -> Tier 1 detour!
    sm.reset(global_waypoints_xy_m=initial_route, goal_xy_m=initial_route[-1])
    dec = sm.step(0.0, current_xy_m=[0.0, 0.0], current_vel_xy_mps=[1.0, 0.0])

    assert len(replan_calls) == 1
    assert dec.wake_reason == WakeReason.DEAD_END
    assert dec.active_trajectory is not None
    assert dec.active_trajectory.feasible is True
    assert any(ev.reason == WakeReason.DEAD_END for ev in sm.wake_events)


def test_sm_tier3_interrupt_defers_output_until_hold_ends_and_logs_transitions(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Tier 3 interrupt saves pre-dodge plan, plans from post-dodge state, and defers until hold ends."""
    cfg = load_config()
    route = np.column_stack([np.linspace(0.0, 12.0, 49), np.zeros(49)])
    teb = TebLocalPlanner(cfg.tier2, cfg.drone, flight_altitude_m=cfg.sim.flight_altitude_m)
    sm = IntermittentPlannerSM(
        cfg=cfg.tier2,
        teb_planner=teb,
        continuous_mode=False,
        sense_teb_fn=lambda t, p, y: (),
    )
    sm.reset(global_waypoints_xy_m=route, goal_xy_m=route[-1])

    with caplog.at_level(logging.INFO, logger="etip.tier2.state_machine"):
        d_init = sm.step(0.0, current_xy_m=[0.0, 0.0], current_vel_xy_mps=[1.5, 0.0])
        assert d_init.is_sleeping is True
        pre_dodge_id = id(sm.active_trajectory)

        # Tier 3 fires at t = 0.50 s with post-dodge target [1.0, -0.5] and active dodge hold.
        sm.notify_tier3_interrupt(sim_time_s=0.50, post_dodge_pos_xy_m=[1.0, -0.5])
        d_trig = sm.step(
            0.50,
            current_xy_m=[1.0, 0.0],
            current_vel_xy_mps=[1.5, 0.0],
            dodge_active=True,
            post_dodge_pos_xy_m=[1.0, -0.5],
        )
        assert d_trig.did_plan is True
        assert d_trig.wake_reason == WakeReason.INTERRUPT
        assert d_trig.is_sleeping is False
        assert d_trig.dodge_hold_active is True
        assert d_trig.active_trajectory is None  # Deferred until dodge hold ends
        assert sm.pre_dodge_trajectory is not None
        assert id(sm.pre_dodge_trajectory) == pre_dodge_id

        # Mid-hold (t = 0.65 s): stays awake and does not re-apply yet.
        d_hold = sm.step(0.65, current_xy_m=[1.0, -0.3], dodge_active=True)
        assert d_hold.is_sleeping is False
        assert d_hold.did_plan is False
        assert d_hold.active_trajectory is None

        # Hold ends (t = 0.80 s): post-dodge rejoin trajectory activates & Tier 2 sleeps.
        d_rel = sm.step(0.80, current_xy_m=[1.0, -0.5], dodge_active=False)
        assert d_rel.is_sleeping is True
        assert d_rel.dodge_hold_active is False
        assert d_rel.active_trajectory is not None
        assert d_rel.command_waypoint is not None
        assert d_rel.active_trajectory.positions_xy_m[0, 0] == pytest.approx(1.0, abs=0.05)
        assert d_rel.active_trajectory.positions_xy_m[0, 1] == pytest.approx(-0.5, abs=0.05)
        # Rejoins global path (y ~ 0) at lookahead D.
        assert abs(d_rel.active_trajectory.positions_xy_m[-1, 1]) < 0.05

    assert "Tier2 transition:" in caplog.text
    assert "reason=interrupt" in caplog.text
    assert "reason=post_dodge_release" in caplog.text


def test_sm_empty_global_route_and_empty_replan_avoid_busy_wake() -> None:
    """Empty A* route or dead-end replan_from returning empty holds hover with bounded wakes."""
    cfg = load_config()
    teb = TebLocalPlanner(cfg.tier2, cfg.drone, flight_altitude_m=cfg.sim.flight_altitude_m)

    # 1. Empty initial route -> stays at 1 wake before max_sleep_s, retries only after cooldown.
    sm = IntermittentPlannerSM(cfg=cfg.tier2, teb_planner=teb, continuous_mode=False)
    sm.reset(global_waypoints_xy_m=np.empty((0, 2)), goal_xy_m=[12.0, 0.0])
    for idx in range(240):
        dec = sm.step(idx / 240.0, current_xy_m=[0.0, 0.0], current_vel_xy_mps=[0.0, 0.0])
        assert dec.command_waypoint is None
    assert sm.wake_count == 1

    # 2. Initial route hits a full wall and replan_from returns empty (0, 2) "no path".
    full_wall = ((3.5, -3.0, 4.5, 3.0),)
    blocked_route = np.column_stack([np.linspace(0.0, 12.0, 49), np.zeros(49)])
    replan_calls = 0

    def empty_replan(cur_xy: np.ndarray, goal_xy: np.ndarray) -> np.ndarray:
        nonlocal replan_calls
        del cur_xy, goal_xy
        replan_calls += 1
        return np.empty((0, 2), dtype=np.float64)

    sm_dead = IntermittentPlannerSM(
        cfg=cfg.tier2,
        teb_planner=teb,
        continuous_mode=False,
        sense_teb_fn=lambda t, p, y: (),
        tier1_replan_fn=empty_replan,
        static_footprints_xy=full_wall,
    )
    sm_dead.reset(global_waypoints_xy_m=blocked_route, goal_xy_m=blocked_route[-1])
    for idx in range(240):  # 1.0 s < max_sleep_s=2.0 s
        sm_dead.step(idx / 240.0, current_xy_m=[0.0, 0.0], current_vel_xy_mps=[0.0, 0.0])
    assert sm_dead.wake_count == 1
    assert replan_calls == 1

    # Verify PreDodgeRecord combines local ~4m band with downstream global tail beyond checkpoint.
    sm.reset(global_waypoints_xy_m=blocked_route, goal_xy_m=blocked_route[-1])
    sm.step(0.0, current_xy_m=[0.0, 0.0], current_vel_xy_mps=[1.5, 0.0])
    sm.notify_tier3_interrupt(sim_time_s=0.5, post_dodge_pos_xy_m=[1.0, -0.5])
    rec = sm.pre_dodge_records[0]
    combined = rec.combined_reference_xy_m
    assert rec.reference_polyline_xy_m is not None
    assert rec.trajectory.positions_xy_m[-1, 0] <= 4.25
    assert combined[-1, 0] == pytest.approx(12.0)

    # Recovery beyond the 4m local band (e.g. x=6.5m on centerline) must yield ~0 lateral error.
    from etip.eval.metrics import compute_path_recovery_rmse

    traj_log = [
        (0.5, 1.0, -0.5, 1.0),
        (1.0, 5.0, -0.4, 1.0),
        (1.5, 6.5, 0.0, 1.0),
    ]
    rmse = compute_path_recovery_rmse(
        trajectory_log=traj_log,
        pre_dodge_reference=tuple((float(p[0]), float(p[1])) for p in combined),
        dodge_timestamps_s=(0.5,),
        recovery_epsilon_m=0.15,
    )
    assert rmse is not None
    assert rmse < 0.50
