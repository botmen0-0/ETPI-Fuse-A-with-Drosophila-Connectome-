"""Verification tests for sensing/sense_teb.py."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from etip.config.settings import load_config
from etip.sensing.sense_teb import (
    ObstacleDetection,
    SenseTebSensor,
    TrueObstacleState,
    predict,
)
from etip.utils.seeding import derive_trial_rngs


def test_sense_teb_fov_range_and_static_map() -> None:
    """Dynamic obstacles outside range or FOV are filtered out; static map is unnoised."""
    cfg = load_config()
    no_delay_no_noise = replace(cfg.sense_teb, delay_s=0.0, pos_sigma=0.0, vel_sigma=0.0)
    rng = derive_trial_rngs(42, 0, 5.0).sensor_noise
    sensor = SenseTebSensor(no_delay_no_noise, rng=rng)

    drone_pos = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    static_obs = (
        TrueObstacleState(
            obstacle_id=1,
            position_m=np.array([2.5, 0.9, 1.0]),
            velocity_mps=np.zeros(3),
            radius_m=0.3,
            is_static=True,
        ),
    )
    dynamic_obs = (
        # Inside cone (0 deg) and inside range (3.0 m) -> MUST appear.
        TrueObstacleState(
            obstacle_id=10,
            position_m=np.array([3.0, 0.0, 1.0]),
            velocity_mps=np.array([-5.0, 0.0, 0.0]),
            radius_m=0.15,
        ),
        # Outside range (8.0 m > 6.0 m) -> MUST NOT appear.
        TrueObstacleState(
            obstacle_id=11,
            position_m=np.array([8.0, 0.0, 1.0]),
            velocity_mps=np.array([-5.0, 0.0, 0.0]),
            radius_m=0.15,
        ),
        # Outside FOV (+90 deg > +/-60 deg) -> MUST NOT appear.
        TrueObstacleState(
            obstacle_id=12,
            position_m=np.array([0.0, 2.0, 1.0]),
            velocity_mps=np.array([0.0, -5.0, 0.0]),
            radius_m=0.15,
        ),
        # Behind drone (180 deg) -> MUST NOT appear.
        TrueObstacleState(
            obstacle_id=13,
            position_m=np.array([-2.0, 0.0, 1.0]),
            velocity_mps=np.array([5.0, 0.0, 0.0]),
            radius_m=0.15,
        ),
    )

    reading = sensor.sense_teb(
        sim_time_s=0.10,
        drone_pos_m=drone_pos,
        drone_yaw_rad=0.0,
        dynamic_obstacles=dynamic_obs,
        static_obstacles=static_obs,
    )
    ids = {det.obstacle_id for det in reading.detections}
    assert ids == {1, 10}
    static_det = next(det for det in reading.detections if det.obstacle_id == 1)
    assert np.allclose(static_det.position_m, [2.5, 0.9, 1.0])
    assert np.allclose(static_det.velocity_mps, [0.0, 0.0, 0.0])


def test_sense_teb_delay_buffer_and_rate_limit() -> None:
    """Output at t reflects world state at t - delay_s and respects rate_hz cap."""
    cfg = load_config()
    no_noise_cfg = replace(cfg.sense_teb, pos_sigma=0.0, vel_sigma=0.0)
    rng = derive_trial_rngs(42, 0, 5.0).sensor_noise
    sensor = SenseTebSensor(no_noise_cfg, rng=rng)

    drone_pos = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    # Push truth at 0.00, 0.025, 0.05, 0.075 without sampling until t = 0.10.
    for t_s in (0.00, 0.025, 0.05, 0.075):
        obs = (
            TrueObstacleState(
                obstacle_id=99,
                position_m=np.array([4.0 - 5.0 * t_s, 0.0, 1.0]),
                velocity_mps=np.array([-5.0, 0.0, 0.0]),
                radius_m=0.15,
            ),
        )
        sensor.record_truth(t_s, drone_pos, 0.0, obs)

    # Sample at t = 0.10 s -> must return state from t - 0.05 = 0.05 s (x = 3.75 m).
    obs_now = (
        TrueObstacleState(
            obstacle_id=99,
            position_m=np.array([4.0 - 5.0 * 0.10, 0.0, 1.0]),
            velocity_mps=np.array([-5.0, 0.0, 0.0]),
            radius_m=0.15,
        ),
    )
    r_10 = sensor.sense_teb(0.10, drone_pos, 0.0, obs_now)
    assert r_10.sample_time_s == pytest.approx(0.05)
    assert len(r_10.detections) == 1
    assert r_10.detections[0].position_m[0] == pytest.approx(3.75)

    # Sample again at t = 0.12 s (< 1 / 20 Hz = 0.05 s later) -> rate-limited cached sample.
    r_12 = sensor.sense_teb(0.12, drone_pos, 0.0, obs_now)
    assert r_12.timestamp_s == pytest.approx(0.10)
    assert r_12.sample_time_s == pytest.approx(0.05)

    # Sample at t = 0.15 s -> advances to new sample (state from t = 0.10 s -> x = 3.50 m).
    r_15 = sensor.sense_teb(0.15, drone_pos, 0.0, obs_now)
    assert r_15.timestamp_s == pytest.approx(0.15)
    assert r_15.sample_time_s == pytest.approx(0.10)
    assert r_15.detections[0].position_m[0] == pytest.approx(3.50)


def test_sense_teb_seeded_noise_determinism() -> None:
    """Identical seeds yield identical sensor noise; different seeds yield different noise."""
    cfg = load_config()
    drone_pos = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dyn = (
        TrueObstacleState(
            obstacle_id=5,
            position_m=np.array([3.0, 0.2, 1.0]),
            velocity_mps=np.array([-5.0, 0.0, 0.0]),
            radius_m=0.15,
        ),
    )

    def _sample_once(trial_idx: int) -> ObstacleDetection:
        rng = derive_trial_rngs(cfg.experiment.master_seed, trial_idx, 5.0).sensor_noise
        sensor = SenseTebSensor(cfg.sense_teb, rng=rng)
        sensor.record_truth(0.0, drone_pos, 0.0, dyn)
        reading = sensor.sense_teb(0.05, drone_pos, 0.0, dyn)
        assert len(reading.detections) == 1
        return reading.detections[0]

    d_a = _sample_once(0)
    d_b = _sample_once(0)
    d_diff = _sample_once(1)

    assert np.allclose(d_a.position_m, d_b.position_m)
    assert np.allclose(d_a.velocity_mps, d_b.velocity_mps)
    assert not np.allclose(d_a.position_m, d_diff.position_m)
    assert not np.allclose(d_a.velocity_mps, d_diff.velocity_mps)


def test_predict_constant_velocity_extrapolation() -> None:
    """predict() extrapolates dynamic obstacles linearly and keeps static obstacles fixed."""
    obs = [
        ObstacleDetection(
            obstacle_id=1,
            position_m=np.array([2.0, 1.0, 1.0]),
            velocity_mps=np.zeros(3),
            radius_m=0.3,
            is_static=True,
        ),
        ObstacleDetection(
            obstacle_id=2,
            position_m=np.array([4.0, 0.0, 1.0]),
            velocity_mps=np.array([-5.0, 1.0, 0.0]),
            radius_m=0.15,
            is_static=False,
        ),
    ]
    rollout = predict(obs, horizon=4, dt=0.1)
    assert len(rollout) == 4
    # At k=3 -> t = 0.3s: dynamic moves by (-1.5, +0.3, 0.0), static stays fixed.
    static_k3, dyn_k3 = rollout[3]
    assert np.allclose(static_k3.position_m, [2.0, 1.0, 1.0])
    assert np.allclose(dyn_k3.position_m, [2.5, 0.3, 1.0])
