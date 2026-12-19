"""Tests for CF2X 240 Hz single-step simulation environment and dual cameras."""

from __future__ import annotations

import numpy as np
import pytest

from etip.config.settings import load_config
from etip.sim.env import EtipSimEnv, TargetCommand


@pytest.mark.slow
def test_sim_env_step_clock_and_camera_ticks() -> None:
    """EtipSimEnv advances 1/240s per step, gates forward frames at 120 Hz, and tracks target."""
    cfg = load_config()
    with EtipSimEnv(cfg) as env:
        init_state = env.reset(seed=cfg.experiment.master_seed)
        assert env.sim_time == pytest.approx(0.0)
        assert env.step_count == 0
        assert not env.is_forward_frame_tick
        assert init_state.position_m.shape == (3,)

        # Step 1 (odd physics tick): forward frame is not valid on odd 240 Hz ticks.
        cmd = TargetCommand(
            position_m=np.array([0.2, 0.0, cfg.sim.flight_altitude_m], dtype=np.float64),
            velocity_mps=np.array([0.2, 0.0, 0.0], dtype=np.float64),
        )
        s1 = env.step(cmd)
        assert env.step_count == 1
        assert env.sim_time == pytest.approx(1.0 / cfg.sim.physics_hz)
        assert not env.is_forward_frame_tick
        with pytest.raises(RuntimeError, match="120 Hz ticks"):
            env.get_forward_frame()

        # Step 2 (even physics tick): forward 120 Hz tick is valid.
        s2 = env.step(cmd)
        assert env.step_count == 2
        assert env.sim_time == pytest.approx(2.0 / cfg.sim.physics_hz)
        assert env.is_forward_frame_tick
        assert s2.sim_time_s == pytest.approx(env.sim_time)

        fwd = env.get_forward_frame()
        assert fwd.shape == (cfg.sim.forward_cam_height, cfg.sim.forward_cam_width)
        assert fwd.dtype == np.uint8

        down = env.get_downward_frame()
        assert down.shape == (cfg.sim.downward_cam_height, cfg.sim.downward_cam_width, 3)
        assert down.dtype == np.uint8

        # Run up to 1.0 simulated second hovering at target and confirm stable tracking.
        hover_cmd = np.array([0.0, 0.0, cfg.sim.flight_altitude_m], dtype=np.float64)
        for _ in range(cfg.sim.physics_hz - 2):
            state = env.step(hover_cmd)
        assert env.sim_time == pytest.approx(1.0)
        assert abs(state.position_m[2] - cfg.sim.flight_altitude_m) < 0.25
        assert np.linalg.norm(state.position_m[0:2]) < 0.25
