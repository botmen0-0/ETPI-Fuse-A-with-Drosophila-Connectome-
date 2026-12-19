"""Verification tests for 2.5D obstacle split, z(s) solver, separate timing, and PyBullet flight."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from etip.config.settings import load_config
from etip.runner.runner import run_trial
from etip.scheduler.yolo_scheduler import YoloDetection
from etip.sim.scenarios import build_scenario
from etip.tier2.teb import TebLocalPlanner
from etip.tier2.teb_sz import (
    Teb25DProfilePlanner,
    VerticalObstacle,
    attach_altitude_profile,
    compute_cumulative_arc_length,
    split_obstacles_25d,
)
from etip.utils.timing import TimingRegistry
from scripts.benchmark_25d import check_vertical_obstacle_traversal, run_2d_vs_25d_benchmark


def _fast_fake_yolo(frame: np.ndarray) -> tuple[YoloDetection, ...]:
    del frame
    return ()


def test_obstacle_split_arc_length_and_separate_z_timing() -> None:
    """Obstacle split defers vertical boxes, arc length handles pure-y motion, and z_profile is timed separately."""
    cfg = load_config()
    cfg_25d = replace(cfg, tier2=replace(cfg.tier2, enable_sz_profile=True))
    spec = build_scenario("vertical_corridor", speed_mps=5.0, seed=0, cfg=cfg_25d)

    full_height, deferred_vert = split_obstacles_25d(spec.static_boxes)
    assert len(full_height) == 2 + cfg.scenario.num_pillars
    assert {b.obstacle_kind for b in full_height} == {"wall", "pillar"}
    assert {b.obstacle_kind for b in deferred_vert} == {"beam", "floor_block", "low_ceiling"}
    # Deferred vertical obstacles must NOT be in the (x, y) planning footprints when 2.5D is enabled.
    assert spec.static_footprints_xy == spec.full_height_footprints_xy

    # Pure-y segment avoids division-by-zero / frame flips via cumulative arc length.
    pure_y = np.array([[0.0, 0.0], [0.0, 2.0], [0.0, 4.0]], dtype=np.float64)
    s_pure_y = compute_cumulative_arc_length(pure_y)
    assert np.allclose(s_pure_y, [0.0, 2.0, 4.0])

    reg = TimingRegistry()
    teb = TebLocalPlanner(cfg_25d.tier2, cfg_25d.drone, flight_altitude_m=1.0, timing_registry=reg)
    z_planner = Teb25DProfilePlanner(
        cfg_25d.tier2,
        nominal_altitude_m=1.0,
        drone_cfg=cfg_25d.drone,
        timing_registry=reg,
    )

    # Band 1: x in [1.5, 5.5] covering overhead beam at x=4.0
    ref1 = np.column_stack([np.linspace(1.5, 5.5, 20), np.zeros(20)])
    traj1 = teb.plan(
        current_xy_m=np.array([1.5, 0.0]),
        current_vel_xy_mps=np.array([1.5, 0.0]),
        subgoal_xy_m=np.array([5.5, 0.0]),
        obstacles=(),
        reference_waypoints_xy_m=ref1,
        static_footprints_xy=(),
    )
    prof1 = z_planner.compute_z_profile(
        positions_xy_m=traj1.positions_xy_m,
        current_z_m=1.0,
        target_z_m=1.0,
        timestamps_s=traj1.timestamps_s,
        vertical_obstacles=deferred_vert,
        current_vz_mps=0.0,
    )
    traj_25d_1 = attach_altitude_profile(traj1, prof1)

    # Band 2: x in [5.5, 10.0] covering floor block at x=6.5 and low ceiling at x=9.0
    ref2 = np.column_stack([np.linspace(5.5, 10.0, 20), np.zeros(20)])
    traj2 = teb.plan(
        current_xy_m=np.array([5.5, 0.0]),
        current_vel_xy_mps=np.array([1.5, 0.0]),
        subgoal_xy_m=np.array([10.0, 0.0]),
        obstacles=(),
        reference_waypoints_xy_m=ref2,
        static_footprints_xy=(),
    )
    prof2 = z_planner.compute_z_profile(
        positions_xy_m=traj2.positions_xy_m,
        current_z_m=float(prof1.altitudes_m[-1]),
        target_z_m=1.0,
        timestamps_s=traj2.timestamps_s,
        vertical_obstacles=deferred_vert,
        current_vz_mps=float(prof1.vertical_vels_mps[-1]),
    )
    traj_25d_2 = attach_altitude_profile(traj2, prof2)

    assert traj_25d_1.feasible and traj_25d_2.feasible
    assert prof1.max_vertical_speed_mps <= cfg_25d.tier2.sz_max_vel_mps + 0.05
    assert prof2.max_vertical_speed_mps <= cfg_25d.tier2.sz_max_vel_mps + 0.05
    assert prof1.max_vertical_accel_mps2 <= cfg_25d.tier2.sz_max_accel_mps2 + 0.10
    assert prof2.max_vertical_accel_mps2 <= cfg_25d.tier2.sz_max_accel_mps2 + 0.10
    assert prof1.min_clearance_m >= cfg_25d.drone.collision_threshold_m - 0.02
    assert prof2.min_clearance_m >= cfg_25d.drone.collision_threshold_m - 0.02
    assert reg.call_count("planner") == 2 and reg.total_s("planner") > 0.0
    assert reg.call_count("z_profile") == 2 and reg.total_s("z_profile") > 0.0

    xs1 = traj_25d_1.positions_xy_m[:, 0]
    zs1 = np.array([wp.z_m for wp in traj_25d_1.waypoints])
    beam_z = float(zs1[np.argmin(np.abs(xs1 - 4.0))])

    xs2 = traj_25d_2.positions_xy_m[:, 0]
    zs2 = np.array([wp.z_m for wp in traj_25d_2.waypoints])
    block_z = float(zs2[np.argmin(np.abs(xs2 - 6.5))])
    ceil_z = float(zs2[np.argmin(np.abs(xs2 - 9.0))])
    assert beam_z <= 1.20 - cfg_25d.drone.collision_threshold_m
    assert block_z >= 0.70 + cfg_25d.drone.collision_threshold_m
    assert ceil_z <= 1.15 - cfg_25d.drone.collision_threshold_m


@pytest.mark.slow
def test_25d_passes_vertical_corridor_while_2d_hold_fails() -> None:
    """In PyBullet simulation, 2.5D clears under the beam & over the floor block while 2D-hold fails."""
    cfg = load_config()
    cfg_2d = replace(
        cfg,
        sim=replace(cfg.sim, max_flight_time_s=6.0),
        tier2=replace(cfg.tier2, enable_sz_profile=False, enable_2_5d=False),
        scenario=replace(cfg.scenario, enable_2_5d_layout=True),
        yolo=replace(cfg.yolo, latency_dist="fixed", median_from_measured=False, fallback_median_s=0.10),
    )
    cfg_25d = replace(
        cfg,
        sim=replace(cfg.sim, max_flight_time_s=12.0),
        tier2=replace(cfg.tier2, enable_sz_profile=True, enable_2_5d=True),
        scenario=replace(cfg.scenario, enable_2_5d_layout=True),
        yolo=replace(cfg.yolo, latency_dist="fixed", median_from_measured=False, fallback_median_s=0.10),
    )

    res_2d = run_trial(
        mode="ablation",
        speed=5.0,
        seed=0,
        config=cfg_2d,
        scenario_name="vertical_corridor",
        yolo_model_fn=_fast_fake_yolo,
    )
    res_25d = run_trial(
        mode="ablation",
        speed=5.0,
        seed=0,
        config=cfg_25d,
        scenario_name="vertical_corridor",
        yolo_model_fn=_fast_fake_yolo,
    )

    assert res_2d.success is False
    assert res_2d.z_profile_cpu_s == 0.0
    assert res_2d.metrics.z_profile_cpu_s == 0.0

    assert res_25d.success is True
    assert res_25d.collided is False
    assert res_25d.planner_cpu_s > 0.0
    assert res_25d.z_profile_cpu_s > 0.0
    assert res_25d.metrics.z_profile_cpu_s == pytest.approx(res_25d.z_profile_cpu_s)
    assert res_25d.metrics.z_profile_cpu_percent > 0.0
    assert res_25d.per_module_cpu_s["z_profile"] == pytest.approx(res_25d.z_profile_cpu_s)

    under_beam, over_block = check_vertical_obstacle_traversal(res_25d.trajectory_log)
    assert under_beam is True
    assert over_block is True


def test_benchmark_25d_empty_trials_guard(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """n_trials=0 returns [] cleanly without indexing rows[0]."""
    cfg = load_config()
    rows = run_2d_vs_25d_benchmark(
        cfg=cfg,
        mode="ablation",
        n_trials=0,
        output_dir=tmp_path,
        use_dummy_yolo=True,
    )
    assert rows == []
