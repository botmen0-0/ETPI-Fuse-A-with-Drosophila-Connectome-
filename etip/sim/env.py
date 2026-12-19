"""PyBullet / gym-pybullet-drones CF2X simulation environment wrapper."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pybullet as p
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics

from etip.config.settings import EtipConfig
from etip.sim.cameras import DownwardRgbCamera, ForwardGrayCamera
from etip.utils.logging_config import get_logger

_LOGGER = get_logger("sim.env")


@dataclass(frozen=True)
class DroneState:
    """Instantaneous CF2X quadcopter kinematic state."""

    position_m: np.ndarray
    velocity_mps: np.ndarray
    quaternion_xyzw: np.ndarray
    rpy_rad: np.ndarray
    ang_vel_rps: np.ndarray
    sim_time_s: float


@dataclass(frozen=True)
class TargetCommand:
    """Reference trajectory command tracked by the CF2X PID controller."""

    position_m: np.ndarray
    velocity_mps: np.ndarray | None = None
    yaw_rad: float = 0.0
    yaw_rate_rps: float = 0.0


def _coerce_target_command(
    target_cmd: TargetCommand | Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Normalize a TargetCommand or array-like command into (pos, vel, yaw, yaw_rate)."""
    if isinstance(target_cmd, TargetCommand):
        pos = np.asarray(target_cmd.position_m, dtype=np.float64).reshape(3)
        vel = (
            np.zeros(3, dtype=np.float64)
            if target_cmd.velocity_mps is None
            else np.asarray(target_cmd.velocity_mps, dtype=np.float64).reshape(3)
        )
        return pos, vel, float(target_cmd.yaw_rad), float(target_cmd.yaw_rate_rps)

    arr = np.asarray(target_cmd, dtype=np.float64).ravel()
    if arr.shape == (3,):
        return arr, np.zeros(3, dtype=np.float64), 0.0, 0.0
    if arr.shape == (6,):
        return arr[0:3], arr[3:6], 0.0, 0.0
    raise ValueError(
        f"target_cmd must be TargetCommand or shape (3,) / (6,), got shape {arr.shape}"
    )


def _state_from_obs(obs_row: np.ndarray, sim_time_s: float) -> DroneState:
    """Extract a DroneState snapshot from a 20-element BaseAviary observation row."""
    return DroneState(
        position_m=np.array(obs_row[0:3], dtype=np.float64, copy=True),
        quaternion_xyzw=np.array(obs_row[3:7], dtype=np.float64, copy=True),
        rpy_rad=np.array(obs_row[7:10], dtype=np.float64, copy=True),
        velocity_mps=np.array(obs_row[10:13], dtype=np.float64, copy=True),
        ang_vel_rps=np.array(obs_row[13:16], dtype=np.float64, copy=True),
        sim_time_s=sim_time_s,
    )


class EtipSimEnv:
    """Single-drone CF2X PyBullet environment stepping at 240 Hz with dual cameras."""

    def __init__(self, cfg: EtipConfig) -> None:
        """Initialize the simulation wrapper and camera definitions from config."""
        self._cfg = cfg
        self._drone_model = DroneModel(cfg.drone.model.lower())
        self._physics_hz = cfg.sim.physics_hz
        self._ctrl_hz = cfg.sim.ctrl_hz
        self._ctrl_stride = self._physics_hz // self._ctrl_hz
        self._ctrl_dt_s = 1.0 / float(self._ctrl_hz)
        self._forward_stride = cfg.sim.forward_cam_every_n_steps

        self._forward_cam = ForwardGrayCamera(cfg.sim)
        self._downward_cam = DownwardRgbCamera(cfg.sim)
        self._ctrl = DSLPIDControl(drone_model=self._drone_model)

        self._aviary: CtrlAviary | None = None
        self._client_id: int | None = None
        self._drone_id: int | None = None
        self._last_obs: np.ndarray | None = None
        self._last_state: DroneState | None = None
        self._last_rpm = np.zeros(4, dtype=np.float64)
        self._step_count = 0
        self._sim_time = 0.0
        self._cached_fwd_step = -1
        self._cached_fwd_frame: np.ndarray | None = None
        self._cached_down_step = -1
        self._cached_down_frame: np.ndarray | None = None

    def __enter__(self) -> "EtipSimEnv":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @property
    def sim_time(self) -> float:
        """Return elapsed simulated time in seconds, separate from wall time."""
        return self._sim_time

    @property
    def sim_time_s(self) -> float:
        """Alias for ``sim_time`` in simulated seconds."""
        return self._sim_time

    @property
    def step_count(self) -> int:
        """Return total executed physics steps in the current episode."""
        return self._step_count

    @property
    def is_forward_frame_tick(self) -> bool:
        """Return True when the current physics step lies on a 120 Hz forward camera tick."""
        return self._step_count > 0 and (self._step_count % self._forward_stride == 0)

    @property
    def client_id(self) -> int:
        """Return the active PyBullet physics client ID."""
        if self._client_id is None:
            raise RuntimeError("Simulation has not been reset yet; call env.reset(seed) first.")
        return self._client_id

    @property
    def drone_id(self) -> int:
        """Return the PyBullet body ID for the CF2X quadcopter."""
        if self._drone_id is None:
            raise RuntimeError("Simulation has not been reset yet; call env.reset(seed) first.")
        return self._drone_id

    def reset(
        self,
        seed: int | None = None,
        initial_xyz: Sequence[float] | np.ndarray | None = None,
        initial_rpy: Sequence[float] | np.ndarray | None = None,
    ) -> DroneState:
        """Reset PyBullet world, PID controller, and clocks, returning initial state."""
        init_xyz_arr = (
            np.array([[0.0, 0.0, self._cfg.sim.flight_altitude_m]], dtype=np.float64)
            if initial_xyz is None
            else np.asarray(initial_xyz, dtype=np.float64).reshape(1, 3)
        )
        init_rpy_arr = (
            np.zeros((1, 3), dtype=np.float64)
            if initial_rpy is None
            else np.asarray(initial_rpy, dtype=np.float64).reshape(1, 3)
        )

        if self._aviary is None or not p.isConnected(physicsClientId=self._client_id or 0):
            # Set ctrl_freq=physics_hz so each aviary.step() advances exactly one physics step.
            self._aviary = CtrlAviary(
                drone_model=self._drone_model,
                num_drones=1,
                initial_xyzs=init_xyz_arr,
                initial_rpys=init_rpy_arr,
                physics=Physics.PYB,
                pyb_freq=self._physics_hz,
                ctrl_freq=self._physics_hz,
                gui=self._cfg.sim.gui,
                record=False,
                obstacles=False,
                user_debug_gui=False,
            )
        else:
            self._aviary.INIT_XYZS = init_xyz_arr
            self._aviary.INIT_RPYS = init_rpy_arr

        obs, _ = self._aviary.reset(seed=seed)
        self._ctrl.reset()
        self._client_id = int(self._aviary.getPyBulletClient())
        self._drone_id = int(self._aviary.getDroneIds()[0])

        self._step_count = 0
        self._sim_time = 0.0
        self._cached_fwd_step = -1
        self._cached_fwd_frame = None
        self._cached_down_step = -1
        self._cached_down_frame = None
        self._last_obs = np.array(obs[0], dtype=np.float64, copy=True)
        self._last_rpm = np.full(4, self._aviary.HOVER_RPM, dtype=np.float64)
        self._last_state = _state_from_obs(self._last_obs, self._sim_time)

        _LOGGER.debug(
            "Environment reset complete (seed=%s, physics_hz=%d, ctrl_hz=%d)",
            seed,
            self._physics_hz,
            self._ctrl_hz,
        )
        return self._last_state

    def step(self, target_cmd: TargetCommand | Sequence[float] | np.ndarray) -> DroneState:
        """Advance physics by one 240 Hz step using PID tracking of ``target_cmd``."""
        if self._aviary is None or self._last_obs is None:
            raise RuntimeError("Cannot step before calling env.reset(seed).")

        target_pos, target_vel, target_yaw, target_yaw_rate = _coerce_target_command(target_cmd)
        if self._step_count % self._ctrl_stride == 0:
            target_rpy = np.array([0.0, 0.0, target_yaw], dtype=np.float64)
            target_rpy_rates = np.array([0.0, 0.0, target_yaw_rate], dtype=np.float64)
            rpm, _, _ = self._ctrl.computeControlFromState(
                control_timestep=self._ctrl_dt_s,
                state=self._last_obs,
                target_pos=target_pos,
                target_rpy=target_rpy,
                target_vel=target_vel,
                target_rpy_rates=target_rpy_rates,
            )
            self._last_rpm = np.asarray(rpm, dtype=np.float64).reshape(4)

        obs, _, _, _, _ = self._aviary.step(self._last_rpm.reshape(1, 4))
        self._step_count += 1
        self._sim_time = self._step_count / float(self._physics_hz)
        self._last_obs = np.array(obs[0], dtype=np.float64, copy=True)
        self._last_state = _state_from_obs(self._last_obs, self._sim_time)
        return self._last_state

    def get_forward_frame(self) -> np.ndarray:
        """Capture and return the forward grayscale frame (only valid on 120 Hz ticks)."""
        if self._last_state is None or self._client_id is None:
            raise RuntimeError("Cannot capture forward frame before env.reset(seed).")
        if not self.is_forward_frame_tick:
            raise RuntimeError(
                f"Forward frame is only valid on 120 Hz ticks (every {self._forward_stride} "
                f"physics steps); current step_count={self._step_count}"
            )
        if self._cached_fwd_step != self._step_count or self._cached_fwd_frame is None:
            self._cached_fwd_frame = self._forward_cam.capture(
                client_id=self._client_id,
                position_m=self._last_state.position_m,
                quaternion_xyzw=self._last_state.quaternion_xyzw,
            )
            self._cached_fwd_step = self._step_count
        return self._cached_fwd_frame

    def get_downward_frame(self) -> np.ndarray:
        """Capture and return the downward 640x480 RGB frame at the current drone pose."""
        if self._last_state is None or self._client_id is None:
            raise RuntimeError("Cannot capture downward frame before env.reset(seed).")
        if self._cached_down_step != self._step_count or self._cached_down_frame is None:
            self._cached_down_frame = self._downward_cam.capture(
                client_id=self._client_id,
                position_m=self._last_state.position_m,
                rpy_rad=self._last_state.rpy_rad,
            )
            self._cached_down_step = self._step_count
        return self._cached_down_frame

    def get_state(self) -> DroneState:
        """Return the latest CF2X state without advancing simulation time."""
        if self._last_state is None:
            raise RuntimeError("State unavailable before env.reset(seed).")
        return self._last_state

    def close(self) -> None:
        """Disconnect the underlying PyBullet client and release resources."""
        if self._aviary is not None:
            if self._client_id is not None and p.isConnected(physicsClientId=self._client_id):
                self._aviary.close()
            self._aviary = None
            self._client_id = None
            self._drone_id = None
