"""sense_teb(): abstract FOV/range-limited obstacle position+velocity sensor for Tier 2.

IMPORTANT DESIGN WARNING:
Keep this sensor deliberately imperfect. If it is too good (long range, no delay,
no noise), the continuous baseline can dodge on TEB alone and Tier 3 will look
pointless.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from etip.config.settings import SenseTebConfig


@dataclass(frozen=True)
class TrueObstacleState:
    """Ground-truth obstacle state fed into the sense_teb() sensor model."""

    obstacle_id: int
    position_m: np.ndarray
    velocity_mps: np.ndarray
    radius_m: float
    is_static: bool = False


@dataclass(frozen=True)
class ObstacleDetection:
    """Obstacle detection returned by sense_teb() to Tier 2 TEB."""

    obstacle_id: int
    position_m: np.ndarray
    velocity_mps: np.ndarray
    radius_m: float
    is_static: bool = False

    @property
    def position_xy_m(self) -> np.ndarray:
        """Return 2D (x, y) obstacle position in meters."""
        return self.position_m[0:2]

    @property
    def velocity_xy_mps(self) -> np.ndarray:
        """Return 2D (vx, vy) obstacle velocity in m/s."""
        return self.velocity_mps[0:2]


@dataclass(frozen=True)
class SenseTebReading:
    """Timestamped batch of metric obstacle detections returned by sense_teb()."""

    timestamp_s: float
    sample_time_s: float
    detections: tuple[ObstacleDetection, ...]


@dataclass(frozen=True)
class _BufferedSnapshot:
    """Internal world-state snapshot stored for delay_s lookback."""

    sim_time_s: float
    drone_pos_m: np.ndarray
    drone_yaw_rad: float
    dynamic_obstacles: tuple[TrueObstacleState, ...]


def _wrap_angle_rad(angle_rad: float) -> float:
    """Wrap angle into [-pi, pi]."""
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def predict(
    obstacles: Sequence[ObstacleDetection],
    horizon: int,
    dt: float,
) -> list[tuple[ObstacleDetection, ...]]:
    """Extrapolate obstacle states over ``horizon`` steps of ``dt`` via constant velocity.

    Step ``k = 0`` corresponds to ``t = 0`` (the current detection), and step ``k``
    corresponds to ``t = k * dt`` for ``k in 0 .. horizon - 1``.
    Static obstacles (``is_static=True``) remain stationary across all horizon steps.
    """
    if horizon <= 0:
        raise ValueError(f"horizon must be > 0, got {horizon}")
    if dt <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")

    rollout: list[tuple[ObstacleDetection, ...]] = []
    for k in range(horizon):
        t_offset = k * dt
        step_dets: list[ObstacleDetection] = []
        for obs in obstacles:
            if obs.is_static:
                pred_pos = obs.position_m.copy()
                pred_vel = np.zeros(3, dtype=np.float64)
            else:
                pred_pos = obs.position_m + obs.velocity_mps * t_offset
                pred_vel = obs.velocity_mps.copy()
            step_dets.append(
                ObstacleDetection(
                    obstacle_id=obs.obstacle_id,
                    position_m=pred_pos,
                    velocity_mps=pred_vel,
                    radius_m=obs.radius_m,
                    is_static=obs.is_static,
                )
            )
        rollout.append(tuple(step_dets))
    return rollout


class SenseTebSensor:
    """Simulates delayed, rate-limited, FOV/range-bounded obstacle sensing for Tier 2.

    IMPORTANT DESIGN WARNING:
    Keep this sensor deliberately imperfect. If it is too good (long range, no delay,
    no noise), the continuous baseline can dodge on TEB alone and Tier 3 will look
    pointless.

    Information-channel contract:
    - Feeds Tier 2 TEB exclusively, behaving identically across all three modes
      (only the call cadence differs: ~20 Hz continuous vs. at wake).
    - Never supplies data to Tier 3 looming reflex or the opportunistic YOLO payload.
    """

    def __init__(self, cfg: SenseTebConfig, rng: np.random.Generator | None = None) -> None:
        """Initialize FOV, range, rate limit, delay buffer, and seeded RNG."""
        self._cfg = cfg
        self._half_fov_rad = math.radians(cfg.fov_deg * 0.5)
        self._period_s = 1.0 / cfg.rate_hz
        self._rng = rng
        self._buffer: deque[_BufferedSnapshot] = deque()
        self._last_sample_time_s: float | None = None
        self._last_reading: SenseTebReading | None = None

    def set_rng(self, rng: np.random.Generator) -> None:
        """Bind a seeded ``np.random.Generator`` stream (e.g. ``streams.sensor_noise``)."""
        self._rng = rng

    def reset(self, rng: np.random.Generator | None = None) -> None:
        """Clear delay history and rate-limiter cache at the start of an episode."""
        self._buffer.clear()
        self._last_sample_time_s = None
        self._last_reading = None
        if rng is not None:
            self._rng = rng

    def record_truth(
        self,
        sim_time_s: float,
        drone_pos_m: np.ndarray,
        drone_yaw_rad: float,
        dynamic_obstacles: Sequence[TrueObstacleState],
    ) -> None:
        """Push a ground-truth snapshot into the rolling delay history buffer."""
        if self._buffer and sim_time_s <= self._buffer[-1].sim_time_s + 1e-12:
            return
        drone_pos_arr = np.array(drone_pos_m, dtype=np.float64, copy=True).reshape(3)
        if not np.all(np.isfinite(drone_pos_arr)) or not math.isfinite(float(drone_yaw_rad)):
            raise ValueError(
                f"Non-finite drone pose passed to SenseTebSensor: pos={drone_pos_arr.tolist()}, yaw={drone_yaw_rad}"
            )
        copied_list: list[TrueObstacleState] = []
        for obs in dynamic_obstacles:
            if obs.is_static:
                continue
            pos_arr = np.array(obs.position_m, dtype=np.float64, copy=True).reshape(3)
            vel_arr = np.array(obs.velocity_mps, dtype=np.float64, copy=True).reshape(3)
            rad = float(obs.radius_m)
            if (
                not np.all(np.isfinite(pos_arr))
                or not np.all(np.isfinite(vel_arr))
                or not math.isfinite(rad)
            ):
                raise ValueError(
                    f"Non-finite sensor/obstacle data for obstacle_id={obs.obstacle_id}: "
                    f"pos={pos_arr.tolist()}, vel={vel_arr.tolist()}, radius={rad}"
                )
            copied_list.append(
                TrueObstacleState(
                    obstacle_id=obs.obstacle_id,
                    position_m=pos_arr,
                    velocity_mps=vel_arr,
                    radius_m=rad,
                    is_static=False,
                )
            )
        copied_dyn = tuple(copied_list)
        self._buffer.append(
            _BufferedSnapshot(
                sim_time_s=float(sim_time_s),
                drone_pos_m=drone_pos_arr,
                drone_yaw_rad=float(drone_yaw_rad),
                dynamic_obstacles=copied_dyn,
            )
        )
        # Retain slightly more than delay_s so lookback always stays bounded in memory.
        retain_after_s = sim_time_s - max(1.0, self._cfg.delay_s * 4.0)
        while len(self._buffer) > 2 and self._buffer[1].sim_time_s < retain_after_s:
            self._buffer.popleft()

    def _lookup_delayed_snapshot(self, target_time_s: float) -> _BufferedSnapshot | None:
        """Return the latest buffered snapshot with ``sim_time_s <= target_time_s``."""
        if target_time_s < -1e-9 or not self._buffer:
            return None
        if self._buffer[0].sim_time_s > target_time_s + 1e-9:
            return None
        chosen: _BufferedSnapshot | None = None
        for snap in self._buffer:
            if snap.sim_time_s <= target_time_s + 1e-9:
                chosen = snap
            else:
                break
        return chosen

    def _in_forward_cone_and_range(
        self,
        drone_pos_m: np.ndarray,
        drone_yaw_rad: float,
        obstacle_pos_m: np.ndarray,
        obstacle_radius_m: float,
    ) -> bool:
        """Check whether an obstacle falls within max range and +/- (fov_deg / 2)."""
        delta_xy = obstacle_pos_m[0:2] - drone_pos_m[0:2]
        dist_3d = float(np.linalg.norm(obstacle_pos_m - drone_pos_m))
        if (dist_3d - obstacle_radius_m) > self._cfg.range_m:
            return False
        if float(np.linalg.norm(delta_xy)) < 1e-9:
            return True
        bearing = math.atan2(float(delta_xy[1]), float(delta_xy[0]))
        rel_angle = abs(_wrap_angle_rad(bearing - drone_yaw_rad))
        return rel_angle <= (self._half_fov_rad + 1e-9)

    def sense_teb(
        self,
        sim_time_s: float,
        drone_pos_m: np.ndarray,
        drone_yaw_rad: float,
        dynamic_obstacles: Sequence[TrueObstacleState],
        static_obstacles: Sequence[TrueObstacleState] = (),
        noise_rng: np.random.Generator | None = None,
    ) -> SenseTebReading:
        """Return static map obstacles (unnoised) plus delayed, noisy dynamic detections.

        Rate-limited to ``cfg.rate_hz``: calls faster than ``1 / rate_hz`` return
        the latest cached sample without exceeding the configured update rate.
        """
        self.record_truth(
            sim_time_s=sim_time_s,
            drone_pos_m=drone_pos_m,
            drone_yaw_rad=drone_yaw_rad,
            dynamic_obstacles=dynamic_obstacles,
        )

        if (
            self._last_sample_time_s is not None
            and self._last_reading is not None
            and (sim_time_s - self._last_sample_time_s) < (self._period_s - 1e-9)
        ):
            return self._last_reading

        rng = noise_rng if noise_rng is not None else self._rng
        if rng is None:
            raise RuntimeError(
                "SenseTebSensor requires a seeded np.random.Generator via __init__, "
                "reset(), set_rng(), or noise_rng."
            )

        static_dets = [
            ObstacleDetection(
                obstacle_id=obs.obstacle_id,
                position_m=np.array(obs.position_m, dtype=np.float64, copy=True).reshape(3),
                velocity_mps=np.zeros(3, dtype=np.float64),
                radius_m=float(obs.radius_m),
                is_static=True,
            )
            for obs in static_obstacles
        ]

        delayed_target_s = sim_time_s - self._cfg.delay_s
        snap = self._lookup_delayed_snapshot(delayed_target_s)
        dynamic_dets: list[ObstacleDetection] = []
        sample_time_s = float(sim_time_s)

        if snap is not None:
            sample_time_s = snap.sim_time_s
            for obs in snap.dynamic_obstacles:
                if not self._in_forward_cone_and_range(
                    drone_pos_m=snap.drone_pos_m,
                    drone_yaw_rad=snap.drone_yaw_rad,
                    obstacle_pos_m=obs.position_m,
                    obstacle_radius_m=obs.radius_m,
                ):
                    continue
                pos_noise = (
                    rng.normal(0.0, self._cfg.pos_sigma, size=3)
                    if self._cfg.pos_sigma > 0.0
                    else np.zeros(3, dtype=np.float64)
                )
                vel_noise = (
                    rng.normal(0.0, self._cfg.vel_sigma, size=3)
                    if self._cfg.vel_sigma > 0.0
                    else np.zeros(3, dtype=np.float64)
                )
                dynamic_dets.append(
                    ObstacleDetection(
                        obstacle_id=obs.obstacle_id,
                        position_m=obs.position_m + pos_noise,
                        velocity_mps=obs.velocity_mps + vel_noise,
                        radius_m=obs.radius_m,
                        is_static=False,
                    )
                )

        reading = SenseTebReading(
            timestamp_s=float(sim_time_s),
            sample_time_s=sample_time_s,
            detections=tuple(static_dets + dynamic_dets),
        )
        self._last_sample_time_s = float(sim_time_s)
        self._last_reading = reading
        return reading
