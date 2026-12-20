"""Verification tests for scenario reproducibility, collision detection, and YOLO ground targets."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from ultralytics import YOLO

from etip.config.settings import load_config
from etip.sim.collision import CollisionMonitor
from etip.sim.env import EtipSimEnv, TargetCommand
from etip.sim.scenarios import build_scenario, spawn_scenario


def test_scenario_reproducibility_and_2_5d_flag() -> None:
    """Identical (scenario_type, speed, seed) produces identical launch positions and maps."""
    import math

    cfg = load_config()
    max_bearing_rad = math.radians(cfg.scenario.dynamic_launch_max_bearing_deg)
    for speed in cfg.experiment.speeds_mps:
        spec_a = build_scenario("dynamic_crossing", speed, seed=7, cfg=cfg)
        spec_b = build_scenario("dynamic_crossing", speed, seed=7, cfg=cfg)
        assert len(spec_a.dynamic_spheres) == cfg.scenario.num_dynamic_threats
        assert spec_a.static_footprints_xy == spec_b.static_footprints_xy
        for sa, sb in zip(spec_a.dynamic_spheres, spec_b.dynamic_spheres):
            assert sa.launch_time_s == pytest.approx(sb.launch_time_s)
            assert np.allclose(sa.start_pos_m, sb.start_pos_m)
            assert np.allclose(sa.aim_pos_m, sb.aim_pos_m)
            assert np.allclose(sa.velocity_mps, sb.velocity_mps)
            assert np.linalg.norm(sa.velocity_mps) == pytest.approx(speed)
            delta = sa.start_pos_m - sa.aim_pos_m
            assert abs(math.atan2(float(delta[1]), float(delta[0]))) <= max_bearing_rad + 1e-6

    # Different seed yields different dynamic launch positions.
    spec_other = build_scenario("dynamic_crossing", 5.0, seed=8, cfg=cfg)
    spec_ref = build_scenario("dynamic_crossing", 5.0, seed=7, cfg=cfg)
    assert not np.allclose(
        spec_ref.dynamic_spheres[0].start_pos_m,
        spec_other.dynamic_spheres[0].start_pos_m,
    )

    # Stretch-goal 2.5D vertical-obstacle layout adds overhead/floor boxes behind config flag.
    cfg_25d = replace(cfg, scenario=replace(cfg.scenario, enable_2_5d_layout=True))
    spec_25d = build_scenario("static_corridor", 5.0, seed=0, cfg=cfg_25d)
    assert spec_25d.enable_2_5d_layout is True
    assert len(spec_25d.static_boxes) > len(spec_ref.static_boxes)


@pytest.mark.slow
def test_collision_pillar_hit_vs_clear_corridor() -> None:
    """Flying into a pillar registers a collision; flying the clear centerline does not."""
    cfg = load_config()
    spec = build_scenario("static_corridor", 5.0, seed=0, cfg=cfg)
    # Identify the first corridor pillar (boxes[0:2] are side walls).
    pillar_box = spec.static_boxes[2]

    # Case 1: Command straight into the first pillar.
    with EtipSimEnv(cfg) as env:
        env.reset(seed=0)
        world = spawn_scenario(env.client_id, spec)
        monitor = CollisionMonitor(cfg.drone)
        target_into_pillar = TargetCommand(
            position_m=np.array(
                [pillar_box.center_m[0], pillar_box.center_m[1], cfg.sim.flight_altitude_m],
                dtype=np.float64,
            ),
            velocity_mps=np.array([1.2, 0.0, 0.0], dtype=np.float64),
        )
        for _ in range(int(4.5 * cfg.sim.physics_hz)):
            state = env.step(target_into_pillar)
            world.step(state.sim_time_s)
            monitor.update(
                env.client_id,
                env.drone_id,
                world.active_obstacle_ids(state.sim_time_s),
                state.sim_time_s,
            )
            if monitor.collided:
                break

        assert monitor.collided is True
        assert monitor.first_collision is not None
        assert monitor.first_collision.obstacle_id in world.static_body_ids
        assert monitor.first_collision.distance_m < cfg.drone.collision_threshold_m

    # Case 2: Fly a clear straight centerline along y = 0.0.
    with EtipSimEnv(cfg) as env:
        env.reset(seed=0)
        world = spawn_scenario(env.client_id, spec)
        monitor = CollisionMonitor(cfg.drone)
        total_steps = int(4.0 * cfg.sim.physics_hz)
        for step_idx in range(total_steps):
            t_s = (step_idx + 1) / float(cfg.sim.physics_hz)
            clear_cmd = TargetCommand(
                position_m=np.array([min(4.5, 1.0 * t_s), 0.0, cfg.sim.flight_altitude_m]),
                velocity_mps=np.array([1.0, 0.0, 0.0]),
            )
            state = env.step(clear_cmd)
            world.step(state.sim_time_s)
            monitor.update(
                env.client_id,
                env.drone_id,
                world.active_obstacle_ids(state.sim_time_s),
                state.sim_time_s,
            )

        assert monitor.collided is False
        assert monitor.first_collision is None
        assert monitor.min_distance_m >= cfg.drone.collision_threshold_m


@pytest.mark.slow
def test_yolo_detects_downward_ground_target() -> None:
    """YOLOv8n detects at least one COCO object on a downward camera frame over a ground target."""
    cfg = load_config()
    spec = build_scenario("static_corridor", 5.0, seed=0, cfg=cfg)
    assert len(spec.ground_targets) >= 1
    first_target_xy = spec.ground_targets[0].center_xy_m

    model = YOLO(cfg.yolo.model_name)
    with EtipSimEnv(cfg) as env:
        env.reset(
            seed=0,
            initial_xyz=[first_target_xy[0] - 1.0, first_target_xy[1], cfg.sim.flight_altitude_m],
        )
        spawn_scenario(env.client_id, spec)
        down_frame = env.get_downward_frame()
        results = model.predict(
            source=down_frame,
            conf=cfg.yolo.conf_threshold,
            device=cfg.yolo.device,
            verbose=False,
        )
        boxes = results[0].boxes
        assert boxes is not None and len(boxes) >= 1


@pytest.mark.slow
def test_world_true_dynamic_obstacles_returns_3d() -> None:
    """ScenarioWorld.true_dynamic_obstacles exposes full 3D position and velocity tuples."""
    cfg = load_config()
    spec = build_scenario("dynamic_crossing", 5.0, seed=0, cfg=cfg)
    t_after_launch = max(s.launch_time_s for s in spec.dynamic_spheres) + 0.05
    with EtipSimEnv(cfg) as env:
        env.reset(seed=0)
        world = spawn_scenario(env.client_id, spec)
        obs = world.true_dynamic_obstacles(t_after_launch)
        assert len(obs) == len(spec.dynamic_spheres)
        for pos_3d, vel_3d, rad in obs:
            assert pos_3d.shape == (3,)
            assert vel_3d.shape == (3,)
            assert rad > 0.0


def test_collision_boundary_at_exactly_radius_plus_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    """Collision triggers strictly when distance < drone_radius + safety_margin."""
    import pybullet as p

    from etip.sim.collision import check_collision, compute_min_clearance

    cfg = load_config()
    threshold = cfg.drone.radius_m + cfg.drone.safety_margin_m
    assert cfg.drone.collision_threshold_m == pytest.approx(threshold)

    drone_pos = (0.0, 0.0, 1.0)
    monkeypatch.setattr(p, "getBasePositionAndOrientation", lambda body_id, physicsClientId=0: (drone_pos, (0.0, 0.0, 0.0, 1.0)))

    def _mock_closest_points(dist_to_surface: float):
        # PyBullet getClosestPoints element [6] is surface point on B, [8] is signed separation.
        pt = (None,) * 6 + ((dist_to_surface, 0.0, 1.0), None, dist_to_surface)
        return lambda **kwargs: [pt]

    # Exactly on threshold (distance == threshold) -> NOT collided (< is strict).
    monkeypatch.setattr(p, "getClosestPoints", _mock_closest_points(threshold))
    ev_exact = check_collision(client_id=0, drone_body_id=1, obstacle_ids=[10], drone_cfg=cfg.drone, sim_time_s=0.5)
    assert ev_exact.occurred is False
    assert ev_exact.distance_m == pytest.approx(threshold)

    # Slightly below threshold -> collided.
    monkeypatch.setattr(p, "getClosestPoints", _mock_closest_points(threshold - 1e-4))
    ev_below = check_collision(client_id=0, drone_body_id=1, obstacle_ids=[10], drone_cfg=cfg.drone, sim_time_s=0.5)
    assert ev_below.occurred is True
    assert ev_below.obstacle_id == 10

    # Slightly above threshold -> NOT collided.
    monkeypatch.setattr(p, "getClosestPoints", _mock_closest_points(threshold + 1e-4))
    ev_above = check_collision(client_id=0, drone_body_id=1, obstacle_ids=[10], drone_cfg=cfg.drone, sim_time_s=0.5)
    assert ev_above.occurred is False

    # compute_min_clearance matches exact radius + clearance math.
    clr = compute_min_clearance(
        drone_pos_m=np.array([0.0, 0.0, 1.0]),
        obstacle_positions_m=np.array([[threshold + 0.20, 0.0, 1.0]]),
        obstacle_radii_m=np.array([0.20]),
        drone_radius_m=cfg.drone.radius_m,
    )
    assert clr == pytest.approx(cfg.drone.safety_margin_m)
