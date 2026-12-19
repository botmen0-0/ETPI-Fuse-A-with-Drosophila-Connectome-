"""Verification tests for Tier 2 TEB-lite local planner."""

from __future__ import annotations

import numpy as np

from etip.config.settings import load_config
from etip.sensing.sense_teb import ObstacleDetection, predict
from etip.tier2.teb import TebLocalPlanner, TebObstacle, project_obstacles_to_2d
from etip.utils.timing import TimingRegistry


def test_teb_avoids_static_pillar_and_respects_kinematic_limits() -> None:
    """TEB bends around a static pillar, respects v/a limits, and satisfies clearance."""
    cfg = load_config()
    reg = TimingRegistry()
    planner = TebLocalPlanner(
        tier2_cfg=cfg.tier2,
        drone_cfg=cfg.drone,
        flight_altitude_m=cfg.sim.flight_altitude_m,
        timing_registry=reg,
    )
    global_route = np.column_stack([np.linspace(0.0, 6.0, 25), np.zeros(25)])
    start_xy = np.array([0.0, 0.0])
    subgoal_xy, _ = planner.select_lookahead_goal(start_xy, global_route)

    pillar = (
        TebObstacle(
            obstacle_id=1,
            position_m=np.array([2.0, 0.05, cfg.sim.flight_altitude_m]),
            velocity_mps=np.zeros(3),
            radius_m=0.30,
            is_static=True,
        ),
    )
    traj = planner.plan(
        current_xy_m=start_xy,
        current_vel_xy_mps=np.zeros(2),
        subgoal_xy_m=subgoal_xy,
        obstacles=pillar,
        reference_waypoints_xy_m=global_route,
    )

    assert traj.feasible is True
    assert traj.status == "ok"
    assert len(traj.waypoints) == cfg.tier2.horizon_steps
    assert traj.min_clearance_m >= cfg.drone.collision_threshold_m - 0.02
    assert traj.max_speed_mps <= cfg.drone.max_speed_mps * 1.05
    assert traj.max_accel_mps2 <= cfg.drone.max_accel_mps2 * 1.10
    assert float(np.max(np.abs(traj.positions_xy_m[:, 1]))) > 0.20
    assert reg.total_s("planner") > 0.0


def test_teb_bends_away_from_moving_obstacle_and_meets_budget() -> None:
    """With a moving obstacle predicted via sense_teb.predict(), TEB bends and solves < 50 ms."""
    cfg = load_config()
    reg = TimingRegistry()
    planner = TebLocalPlanner(
        tier2_cfg=cfg.tier2,
        drone_cfg=cfg.drone,
        flight_altitude_m=cfg.sim.flight_altitude_m,
        timing_registry=reg,
        predict_fn=predict,
    )
    global_route = np.column_stack([np.linspace(0.0, 6.0, 25), np.zeros(25)])
    start_xy = np.array([0.0, 0.0])
    subgoal_xy, _ = planner.select_lookahead_goal(start_xy, global_route)

    dyn = (
        ObstacleDetection(
            obstacle_id=10,
            position_m=np.array([2.2, -1.6, cfg.sim.flight_altitude_m]),
            velocity_mps=np.array([0.0, 1.8, 0.0]),
            radius_m=0.20,
            is_static=False,
        ),
    )
    rollout = predict(dyn, horizon=cfg.tier2.horizon_steps, dt=cfg.tier2.dt_s)

    for _ in range(15):
        traj = planner.plan(
            current_xy_m=start_xy,
            current_vel_xy_mps=np.zeros(2),
            subgoal_xy_m=subgoal_xy,
            obstacles=dyn,
            reference_waypoints_xy_m=global_route,
            predicted_rollout=rollout,
        )

    assert traj.feasible is True
    assert float(np.max(np.abs(traj.positions_xy_m[:, 1]))) > 0.15
    assert traj.min_clearance_m >= cfg.drone.collision_threshold_m - 0.02
    stats = planner.latency_summary_ms()
    assert stats["mean_ms"] < 50.0
    assert stats["p99_ms"] < 50.0


def test_teb_2d_altitude_projection_and_infeasible_dead_end() -> None:
    """Obstacles outside flight altitude band are ignored; impassable walls return infeasible."""
    cfg = load_config()
    obs_list = (
        # Overhead beam above altitude + vertical_clearance -> excluded.
        TebObstacle(
            obstacle_id=1,
            position_m=np.array([2.0, 0.0, 2.2]),
            velocity_mps=np.zeros(3),
            radius_m=0.0,
            is_static=True,
            half_extents_m=np.array([0.3, 1.0, 0.3]),
        ),
        # Pillar intersecting flight altitude -> included.
        TebObstacle(
            obstacle_id=2,
            position_m=np.array([2.0, 0.5, 1.0]),
            velocity_mps=np.zeros(3),
            radius_m=0.3,
            is_static=True,
        ),
    )
    circles, boxes = project_obstacles_to_2d(
        obstacles=obs_list,
        flight_altitude_m=cfg.sim.flight_altitude_m,
        vertical_clearance_m=cfg.tier2.vertical_clearance_m,
    )
    assert len(circles) == 1
    assert len(boxes) == 0

    # Impassable wall across the subgoal returns status='infeasible' cleanly.
    planner = TebLocalPlanner(cfg.tier2, cfg.drone, flight_altitude_m=cfg.sim.flight_altitude_m)
    wall = ((3.5, -3.0, 4.5, 3.0),)
    traj = planner.plan(
        current_xy_m=np.array([0.0, 0.0]),
        current_vel_xy_mps=np.zeros(2),
        subgoal_xy_m=np.array([4.0, 0.0]),
        static_footprints_xy=wall,
    )
    assert traj.feasible is False
    assert traj.status == "infeasible"
