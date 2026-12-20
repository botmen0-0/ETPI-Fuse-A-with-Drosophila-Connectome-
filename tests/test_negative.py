"""Negative tests verifying clean error handling on invalid configs, weights, maps, frames, and NaNs."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re

import numpy as np
import pytest

from etip.config.settings import load_config
from etip.scheduler.latency import LatencyModel
from etip.scheduler.yolo_scheduler import YoloScheduler
from etip.sensing.sense_teb import SenseTebSensor, TrueObstacleState
from etip.tier1.astar import AStarPlanner
from etip.tier1.occupancy import OccupancyGrid2D
from etip.tier3.looming import Lplc2LoomingDetector
from etip.utils.seeding import derive_trial_rngs


def test_negative_bad_config_values(tmp_path: Path) -> None:
    """Missing YAML, non-mapping YAML, and out-of-range fields raise clear errors."""
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")

    bad_type_yaml = tmp_path / "list_root.yaml"
    bad_type_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML mapping"):
        load_config(bad_type_yaml)

    base_text = (
        Path(__file__).resolve().parents[1] / "etip" / "config" / "default.yaml"
    ).read_text(encoding="utf-8")

    # Out-of-range theta_off_ratio >= 1.0
    bad_ratio = tmp_path / "bad_ratio.yaml"
    bad_ratio.write_text(base_text.replace("theta_off_ratio: 0.60", "theta_off_ratio: 1.25"), encoding="utf-8")
    with pytest.raises(ValueError, match="theta_off_ratio"):
        load_config(bad_ratio)

    # Negative physics_hz
    bad_hz = tmp_path / "bad_hz.yaml"
    bad_hz.write_text(base_text.replace("physics_hz: 240", "physics_hz: 0"), encoding="utf-8")
    with pytest.raises(ValueError, match="physics_hz"):
        load_config(bad_hz)

    # Negative pos_sigma
    bad_sigma = tmp_path / "bad_sigma.yaml"
    bad_sigma.write_text(base_text.replace("pos_sigma: 0.05", "pos_sigma: -0.1"), encoding="utf-8")
    with pytest.raises(ValueError, match="pos_sigma"):
        load_config(bad_sigma)

    # Unknown latency_dist
    bad_dist = tmp_path / "bad_dist.yaml"
    bad_dist.write_text(base_text.replace('latency_dist: "lognormal"', 'latency_dist: "cauchy"'), encoding="utf-8")
    with pytest.raises(ValueError, match="yolo.latency_dist"):
        load_config(bad_dist)

    # Unknown yolo.device
    bad_dev = tmp_path / "bad_dev.yaml"
    bad_dev.write_text(
        re.sub(r'device:\s*"[^"]+"', 'device: "tpu:0"', base_text, count=1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="yolo.device"):
        load_config(bad_dev)


def test_negative_missing_model_weights(tmp_path: Path) -> None:
    """Loading missing local YOLO weights fails offline with FileNotFoundError."""
    cfg = load_config()
    missing_weights = tmp_path / "missing_yolov8n_weights.pt"
    bad_yolo_cfg = replace(cfg.yolo, model_name=str(missing_weights))
    sched = YoloScheduler(bad_yolo_cfg, LatencyModel(bad_yolo_cfg))
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    with pytest.raises(FileNotFoundError):
        sched.warmup(dummy_frame)


def test_negative_goal_inside_obstacle_and_unreachable_goal() -> None:
    """Goal inside an obstacle snaps safely or returns 'no path' when completely blocked."""
    cfg = load_config()
    bounds = (-1.0, -2.0, 9.0, 2.0)

    # Case A: Goal sits inside an obstacle box that has adjacent free space -> snaps cleanly.
    single_pillar = ((4.0, -0.5, 5.0, 0.5),)
    grid_snap = OccupancyGrid2D.from_bounds_and_boxes(
        bounds, single_pillar, cfg.tier1, drone_cfg=cfg.drone
    )
    planner_snap = AStarPlanner(grid_snap, cfg.tier1)
    path_snap = planner_snap.replan_from(np.array([0.0, 0.0]), np.array([4.5, 0.0]))
    assert path_snap.success is True
    assert path_snap.snapped_goal is True
    assert all(grid_snap.is_world_free(wp) for wp in path_snap.waypoints_xy_m)

    # Case B: Unreachable goal separated from start by a wall across the full width -> 'no path'.
    barrier_boxes = ((3.5, -2.0, 4.0, 2.0),)
    grid_blocked = OccupancyGrid2D.from_bounds_and_boxes(
        bounds, barrier_boxes, cfg.tier1, drone_cfg=cfg.drone
    )
    planner_blocked = AStarPlanner(grid_blocked, cfg.tier1)
    path_blocked = planner_blocked.replan_from(np.array([0.0, 0.0]), np.array([7.0, 0.0]))
    assert path_blocked.success is False
    assert path_blocked.status == "no path"
    assert path_blocked.waypoints_xy_m.shape == (0, 2)

    # Case C: Completely filled map (no free cell to snap goal/start) -> 'no path'.
    grid_full = OccupancyGrid2D.from_bounds_and_boxes(
        bounds, (bounds,), cfg.tier1, drone_cfg=cfg.drone
    )
    planner_full = AStarPlanner(grid_full, cfg.tier1)
    path_full = planner_full.replan_from(np.array([0.0, 0.0]), np.array([4.5, 0.0]))
    assert path_full.success is False
    assert path_full.status == "no path"
    assert path_full.waypoints_xy_m.shape == (0, 2)


def test_negative_empty_frame_raises_value_error() -> None:
    """Lplc2LoomingDetector rejects empty grayscale or RGB frames cleanly with ValueError."""
    cfg = load_config()
    detector = Lplc2LoomingDetector(cfg.tier3)

    with pytest.raises(ValueError, match="Empty frame"):
        detector.process_frame(np.empty((0, 0), dtype=np.uint8), sim_time_s=0.0)

    with pytest.raises(ValueError, match="Empty frame"):
        detector.process_frame(np.empty((0, 64, 3), dtype=np.uint8), sim_time_s=0.01)


def test_negative_nan_in_sensor_data_raises_value_error() -> None:
    """SenseTebSensor rejects NaN/Inf in drone pose or dynamic obstacle measurements."""
    cfg = load_config()
    rng = derive_trial_rngs(cfg.experiment.master_seed, 0, 5.0).sensor_noise
    sensor = SenseTebSensor(cfg.sense_teb, rng=rng)

    nan_obs = TrueObstacleState(
        obstacle_id=99,
        position_m=np.array([2.0, np.nan, 1.0], dtype=np.float64),
        velocity_mps=np.array([-1.0, 0.0, 0.0], dtype=np.float64),
        radius_m=0.2,
    )
    with pytest.raises(ValueError, match="Non-finite"):
        sensor.sense_teb(
            sim_time_s=0.1,
            drone_pos_m=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            drone_yaw_rad=0.0,
            dynamic_obstacles=(nan_obs,),
        )

    sensor.reset(rng)
    with pytest.raises(ValueError, match="Non-finite"):
        sensor.sense_teb(
            sim_time_s=0.1,
            drone_pos_m=np.array([0.0, 0.0, np.nan], dtype=np.float64),
            drone_yaw_rad=0.0,
            dynamic_obstacles=(),
        )
