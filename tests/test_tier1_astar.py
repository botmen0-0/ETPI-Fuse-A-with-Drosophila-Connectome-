"""Verification tests for Tier 1 occupancy grid, 8-connected A*, smoothing, and replan_from."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from etip.config.settings import load_config
from etip.sim.scenarios import build_scenario
from etip.tier1.astar import AStarPlanner
from etip.tier1.occupancy import OccupancyGrid2D
from etip.utils.timing import TimingRegistry


def test_astar_corridor_and_slalom_no_inflated_waypoints() -> None:
    """Valid route exists on static_corridor and cluttered_slalom with zero inflated waypoints."""
    cfg = load_config()
    for scenario_name in ("static_corridor", "cluttered_slalom"):
        spec = build_scenario(scenario_name, 5.0, seed=0, cfg=cfg)
        grid = OccupancyGrid2D.from_bounds_and_boxes(
            bounds_xy_m=spec.bounds_xy_m,
            boxes_xy=spec.static_footprints_xy,
            cfg=cfg.tier1,
            drone_cfg=cfg.drone,
        )
        reg = TimingRegistry()
        planner = AStarPlanner(grid, cfg.tier1, timing_registry=reg)
        path = planner.replan_from(spec.start_pos_m, spec.goal_pos_m)

        assert path.success is True
        assert path.status == "ok"
        assert path.waypoints_xy_m.shape[0] >= 2
        assert path.total_length_m >= float(np.linalg.norm(spec.goal_pos_m[0:2] - spec.start_pos_m[0:2]))
        assert all(grid.is_world_free(wp) for wp in path.waypoints_xy_m)
        assert reg.total_s("planner") > 0.0


def test_replan_from_off_route_and_inflated_snap(caplog: pytest.LogCaptureFixture) -> None:
    """replan_from works from an off-route pose and snaps inflated endpoints with a warning."""
    cfg = load_config()
    spec = build_scenario("cluttered_slalom", 5.0, seed=0, cfg=cfg)
    grid = OccupancyGrid2D.from_bounds_and_boxes(
        bounds_xy_m=spec.bounds_xy_m,
        boxes_xy=spec.static_footprints_xy,
        cfg=cfg.tier1,
        drone_cfg=cfg.drone,
    )
    planner = AStarPlanner(grid, cfg.tier1)

    off_route = np.array([4.0, 1.35], dtype=np.float64)
    p_off = planner.replan_from(off_route, spec.goal_pos_m)
    assert p_off.success is True
    assert all(grid.is_world_free(wp) for wp in p_off.waypoints_xy_m)

    # Start inside a pillar's inflated footprint (boxes[2] is first pillar).
    pillar_edge = np.array([spec.static_boxes[2].center_m[0], spec.static_boxes[2].center_m[1]])
    with caplog.at_level(logging.WARNING, logger="etip.tier1.astar"):
        p_snap = planner.replan_from(pillar_edge, spec.goal_pos_m)
    assert p_snap.success is True
    assert p_snap.snapped_start is True
    assert "snapped to free cell" in caplog.text
    assert all(grid.is_world_free(wp) for wp in p_snap.waypoints_xy_m)


def test_unreachable_goal_returns_no_path() -> None:
    """An impassable barrier or out-of-bounds goal returns status='no path' without raising."""
    cfg = load_config()
    bounds = (-1.0, -2.5, 13.0, 2.5)
    # Full vertical wall across y in [-2.5, 2.5] at x=6.0 separates start and goal.
    boxes = ((5.8, -2.5, 6.2, 2.5),)
    grid = OccupancyGrid2D.from_bounds_and_boxes(bounds, boxes, cfg.tier1, drone_cfg=cfg.drone)
    planner = AStarPlanner(grid, cfg.tier1)

    res_blocked = planner.replan_from(np.array([0.0, 0.0]), np.array([12.0, 0.0]))
    assert res_blocked.success is False
    assert res_blocked.status == "no path"
    assert res_blocked.waypoints_xy_m.shape == (0, 2)

    res_oob = planner.replan_from(np.array([0.0, 0.0]), np.array([50.0, 0.0]))
    assert res_oob.success is False
    assert res_oob.status == "no path"
