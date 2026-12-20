"""Tier 2 2D Timed Elastic Band (TEB-lite) local trajectory optimizer."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from etip.config.settings import DroneConfig, Tier2Config
from etip.utils.logging_config import get_logger
from etip.utils.timing import DEFAULT_TIMING_REGISTRY, TimingRegistry, timed

_LOGGER = get_logger("tier2.teb")


@dataclass(frozen=True)
class TebObstacle:
    """Obstacle descriptor accepted by TEB (3D circle or box projected to 2D)."""

    obstacle_id: int
    position_m: np.ndarray
    velocity_mps: np.ndarray
    radius_m: float
    is_static: bool = False
    half_extents_m: np.ndarray | None = None


@dataclass(frozen=True)
class _ProjectedCircle2D:
    pos0_xy: np.ndarray
    vel_xy: np.ndarray
    radius_m: float
    is_static: bool


@dataclass(frozen=True)
class _ProjectedBox2D:
    center_xy: np.ndarray
    half_extents_xy: np.ndarray


@dataclass(frozen=True)
class TebWaypoint:
    """Single time-stamped trajectory command for PID tracking."""

    t_s: float
    x_m: float
    y_m: float
    z_m: float
    vx_mps: float
    vy_mps: float
    vz_mps: float = 0.0


@dataclass(frozen=True)
class TebTrajectory:
    """Time-parameterized 2D local trajectory produced by TEB-lite."""

    waypoints: tuple[TebWaypoint, ...]
    positions_xy_m: np.ndarray
    velocities_xy_mps: np.ndarray
    timestamps_s: np.ndarray
    dt_s: np.ndarray
    total_duration_s: float
    feasible: bool
    status: str
    min_clearance_m: float
    max_speed_mps: float
    max_accel_mps2: float
    solve_time_ms: float
    cost: float

    @property
    def converged(self) -> bool:
        """Backward-compatible alias for ``feasible``."""
        return self.feasible


def _coerce_obstacle(obs: Any, default_id: int = 0) -> TebObstacle:
    """Convert tuple, ObstacleDetection, or TebObstacle into a canonical ``TebObstacle``."""
    if isinstance(obs, TebObstacle):
        return obs
    if hasattr(obs, "position_m") and hasattr(obs, "velocity_mps"):
        pos = np.asarray(obs.position_m, dtype=np.float64).reshape(-1)
        vel = np.asarray(obs.velocity_mps, dtype=np.float64).reshape(-1)
        if pos.size == 2:
            pos = np.array([pos[0], pos[1], 1.0], dtype=np.float64)
        if vel.size == 2:
            vel = np.array([vel[0], vel[1], 0.0], dtype=np.float64)
        half_ext = getattr(obs, "half_extents_m", None)
        return TebObstacle(
            obstacle_id=int(getattr(obs, "obstacle_id", default_id)),
            position_m=pos[0:3],
            velocity_mps=vel[0:3],
            radius_m=float(getattr(obs, "radius_m", 0.0)),
            is_static=bool(getattr(obs, "is_static", False)),
            half_extents_m=(
                None if half_ext is None else np.asarray(half_ext, dtype=np.float64).reshape(3)
            ),
        )
    if isinstance(obs, tuple) and len(obs) == 3:
        pos_raw, vel_raw, rad = obs
        pos_arr = np.asarray(pos_raw, dtype=np.float64).ravel()
        vel_arr = np.asarray(vel_raw, dtype=np.float64).ravel()
        pos3 = pos_arr[0:3] if pos_arr.size >= 3 else np.array([pos_arr[0], pos_arr[1], 1.0])
        vel3 = vel_arr[0:3] if vel_arr.size >= 3 else np.array([vel_arr[0], vel_arr[1], 0.0])
        return TebObstacle(
            obstacle_id=default_id,
            position_m=pos3,
            velocity_mps=vel3,
            radius_m=float(rad),
            is_static=float(np.linalg.norm(vel3)) < 1e-9,
        )
    raise TypeError(f"Unsupported obstacle format: {type(obs).__name__}")


def project_obstacles_to_2d(
    obstacles: Sequence[Any],
    flight_altitude_m: float | None = None,
    vertical_clearance_m: float = 0.35,
    static_footprints_xy: Sequence[tuple[float, float, float, float]] = (),
    *,
    current_z_m: float | None = None,
) -> tuple[list[_ProjectedCircle2D], list[_ProjectedBox2D]]:
    """Project all 3D obstacles intersecting ``current_z_m +/- vertical_clearance_m`` into 2D.

    Static 2D map footprints ``(x_min, y_min, x_max, y_max)`` are converted into
    exact axis-aligned 2D boxes; 3D boxes and spheres are filtered by vertical
    overlap with the drone's current altitude window before projection.
    """
    ref_z_m = (
        float(current_z_m)
        if current_z_m is not None
        else (float(flight_altitude_m) if flight_altitude_m is not None else 1.0)
    )
    z_lo = ref_z_m - vertical_clearance_m
    z_hi = ref_z_m + vertical_clearance_m

    circles: list[_ProjectedCircle2D] = []
    boxes: list[_ProjectedBox2D] = []

    for x_min, y_min, x_max, y_max in static_footprints_xy:
        boxes.append(
            _ProjectedBox2D(
                center_xy=np.array([0.5 * (x_min + x_max), 0.5 * (y_min + y_max)], dtype=np.float64),
                half_extents_xy=np.array([0.5 * (x_max - x_min), 0.5 * (y_max - y_min)], dtype=np.float64),
            )
        )

    for idx, raw_obs in enumerate(obstacles):
        obs = _coerce_obstacle(raw_obs, default_id=idx)
        cz = float(obs.position_m[2])
        if obs.half_extents_m is not None:
            hz = float(obs.half_extents_m[2])
            if (cz + hz) < z_lo or (cz - hz) > z_hi:
                continue
            boxes.append(
                _ProjectedBox2D(
                    center_xy=np.array(obs.position_m[0:2], dtype=np.float64),
                    half_extents_xy=np.array(obs.half_extents_m[0:2], dtype=np.float64),
                )
            )
        else:
            r = float(obs.radius_m)
            if (cz + r) < z_lo or (cz - r) > z_hi:
                continue
            circles.append(
                _ProjectedCircle2D(
                    pos0_xy=np.array(obs.position_m[0:2], dtype=np.float64),
                    vel_xy=np.zeros(2, dtype=np.float64) if obs.is_static else np.array(obs.velocity_mps[0:2], dtype=np.float64),
                    radius_m=r,
                    is_static=obs.is_static,
                )
            )
    return circles, boxes


def _sample_rollout_at_time(
    rollout_by_id: dict[int, list[tuple[np.ndarray, np.ndarray, float]]],
    obstacle_id: int,
    t_s: float,
    dt_step_s: float,
    fallback_pos0: np.ndarray,
    fallback_vel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate constant-velocity rollout produced by ``sense_teb.predict()``."""
    series = rollout_by_id.get(obstacle_id)
    if not series:
        return fallback_pos0 + fallback_vel * t_s, fallback_vel
    if t_s <= 0.0:
        p0, v0, _ = series[0]
        return p0, v0
    # Rollout was generated by constant-velocity extrapolation from step 0.
    p0, v0, _ = series[0]
    return p0 + v0 * t_s, v0


def _box_center_to_surface(px: float, py: float, box: _ProjectedBox2D) -> tuple[float, float, float]:
    """Return ``(dist_to_surface, grad_x, grad_y)`` from point ``(px, py)`` to 2D box."""
    dx = px - float(box.center_xy[0])
    dy = py - float(box.center_xy[1])
    hx = float(box.half_extents_xy[0])
    hy = float(box.half_extents_xy[1])
    qx = abs(dx) - hx
    qy = abs(dy) - hy

    if qx > 0.0 or qy > 0.0:
        cx = max(0.0, qx)
        cy = max(0.0, qy)
        dist = math.hypot(cx, cy)
        if dist <= 1e-9:
            return 0.0, 0.0, 0.0
        gx = (1.0 if dx >= 0.0 else -1.0) * (cx / dist)
        gy = (1.0 if dy >= 0.0 else -1.0) * (cy / dist)
        return dist, gx, gy

    # Inside the box: surface distance is 0, push toward nearest exit face.
    if abs(qx) < abs(qy):
        return 0.0, (1.0 if dx >= 0.0 else -1.0), 0.0
    return 0.0, 0.0, (1.0 if dy >= 0.0 else -1.0)


class TebLocalPlanner:
    """Constant-altitude 2D Timed Elastic Band (TEB-lite) local planner."""

    def __init__(
        self,
        tier2_cfg: Tier2Config,
        drone_cfg: DroneConfig,
        flight_altitude_m: float = 1.0,
        timing_registry: TimingRegistry | None = None,
        predict_fn: Callable[[Sequence[Any], int, float], Sequence[Sequence[Any]]] | None = None,
    ) -> None:
        """Initialize TEB-lite optimizer weights, bounds, and optional predict hook."""
        self._cfg = tier2_cfg
        self._drone_cfg = drone_cfg
        self._altitude_m = float(flight_altitude_m)
        self._timing_registry = (
            timing_registry if timing_registry is not None else DEFAULT_TIMING_REGISTRY
        )
        self._predict_fn = predict_fn
        self._solve_times_ms: list[float] = []

    def reset(self) -> None:
        """Clear recorded solve-time telemetry."""
        self._solve_times_ms.clear()

    def latency_summary_ms(self) -> dict[str, float]:
        """Return count, mean, and p99 TEB solve time in milliseconds."""
        if not self._solve_times_ms:
            return {"count": 0.0, "mean_ms": 0.0, "p99_ms": 0.0}
        arr = np.asarray(self._solve_times_ms, dtype=np.float64)
        return {
            "count": float(arr.size),
            "mean_ms": float(np.mean(arr)),
            "p99_ms": float(np.percentile(arr, 99)),
        }

    def select_lookahead_goal(
        self,
        current_xy_m: np.ndarray | Sequence[float],
        global_waypoints_xy_m: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Select subgoal at lookahead distance ``D`` and sample ``N`` reference poses."""
        cur = np.asarray(current_xy_m, dtype=np.float64).ravel()[0:2]
        wps = np.asarray(global_waypoints_xy_m, dtype=np.float64).reshape(-1, 2)
        n_pts = self._cfg.horizon_steps

        if wps.shape[0] == 0:
            ref = np.repeat(cur.reshape(1, 2), n_pts, axis=0)
            return cur.copy(), ref
        if wps.shape[0] == 1:
            goal = wps[0]
            alphas = np.linspace(0.0, 1.0, n_pts)[:, None]
            return goal.copy(), cur[None, :] + alphas * (goal - cur)[None, :]

        dists = np.linalg.norm(wps - cur[None, :], axis=1)
        nearest_idx = int(np.argmin(dists))
        tail = wps[nearest_idx:]
        if tail.shape[0] == 1:
            goal = tail[0]
            alphas = np.linspace(0.0, 1.0, n_pts)[:, None]
            return goal.copy(), cur[None, :] + alphas * (goal - cur)[None, :]

        diffs = np.diff(tail, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
        target_s = min(float(cum_s[-1]), self._cfg.lookahead_m)

        sample_s = np.linspace(0.0, target_s, n_pts)
        xs = np.interp(sample_s, cum_s, tail[:, 0])
        ys = np.interp(sample_s, cum_s, tail[:, 1])
        ref = np.column_stack([xs, ys]).astype(np.float64)
        ref[0] = cur
        return ref[-1].copy(), ref

    def _build_initial_guess(
        self,
        ref_xy: np.ndarray,
        circles: list[_ProjectedCircle2D],
        boxes: list[_ProjectedBox2D],
        req_clearance: float,
    ) -> np.ndarray:
        """Initialize band along reference route with lateral nudge away from obstacles."""
        n_pts = ref_xy.shape[0]
        pts = ref_xy.copy()
        chord = pts[-1] - pts[0]
        chord_len = float(np.linalg.norm(chord))
        tangent = chord / chord_len if chord_len > 1e-6 else np.array([1.0, 0.0])
        normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)

        # Evaluate +normal vs -normal perturbation if any reference knot is blocked.
        def _penalty(cand_pts: np.ndarray) -> tuple[float, int]:
            pen = 0.0
            worst_k = max(1, n_pts // 2)
            worst_pen = 0.0
            for k in range(1, n_pts - 1):
                t_k = k * self._cfg.dt_s
                px, py = float(cand_pts[k, 0]), float(cand_pts[k, 1])
                knot_pen = 0.0
                for c in circles:
                    oc = c.pos0_xy + c.vel_xy * t_k
                    d = math.hypot(px - float(oc[0]), py - float(oc[1])) - c.radius_m
                    if d < req_clearance:
                        knot_pen += req_clearance - d
                for b in boxes:
                    d, _, _ = _box_center_to_surface(px, py, b)
                    if d < req_clearance:
                        knot_pen += req_clearance - d
                pen += knot_pen
                if knot_pen > worst_pen:
                    worst_pen = knot_pen
                    worst_k = k
            return pen, worst_k

        base_pen, worst_k = _penalty(pts)
        if base_pen > 0.0:
            ks = np.arange(n_pts, dtype=np.float64)
            global_bump = np.sin(np.linspace(0.0, math.pi, n_pts))[:, None]
            # Local Gaussian bump avoids colliding downstream knots into distant pillars.
            taper = np.sin(np.linspace(0.0, math.pi, n_pts))
            local_bump = (
                np.exp(-0.5 * ((ks - float(worst_k)) / 1.6) ** 2) * (taper > 0.0)
            )
            local_bump[0] = 0.0
            local_bump[-1] = 0.0
            max_lb = float(np.max(local_bump))
            if max_lb > 1e-6:
                local_bump /= max_lb
            profiles = (global_bump, local_bump[:, None])

            best_pts = pts
            best_pen = base_pen
            for profile in profiles:
                for mag in (0.35, 0.70, 1.10):
                    for sign in (1.0, -1.0):
                        cand = ref_xy + (sign * mag) * profile * normal[None, :]
                        p_val, _ = _penalty(cand)
                        if p_val < best_pen:
                            best_pen = p_val
                            best_pts = cand
            pts = best_pts

        seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cruise_v = min(self._drone_cfg.max_speed_mps * 0.7, 1.8)
        dt_init = np.clip(seg_lens / max(0.3, cruise_v), self._cfg.dt_min_s, self._cfg.dt_max_s)
        return np.concatenate([pts[:, 0], pts[:, 1], dt_init])

    def _build_waypoints_and_metrics(
        self,
        pts: np.ndarray,
        dts: np.ndarray,
        start_vel_xy: np.ndarray,
        circles: list[_ProjectedCircle2D],
        boxes: list[_ProjectedBox2D],
    ) -> tuple[tuple[TebWaypoint, ...], np.ndarray, np.ndarray, float, float, float]:
        """Compute velocities, timestamps, obstacle clearance, and kinematic peaks."""
        n_pts = pts.shape[0]
        timestamps = np.concatenate([[0.0], np.cumsum(dts)])
        seg_vels = np.diff(pts, axis=0) / dts[:, None]
        knot_vels = np.zeros((n_pts, 2), dtype=np.float64)
        knot_vels[0] = 0.5 * (start_vel_xy + seg_vels[0]) if seg_vels.size else start_vel_xy
        if n_pts > 2:
            knot_vels[1:-1] = 0.5 * (seg_vels[:-1] + seg_vels[1:])
        knot_vels[-1] = np.zeros(2, dtype=np.float64)

        max_speed = float(np.max(np.linalg.norm(seg_vels, axis=1))) if seg_vels.size else 0.0
        if n_pts >= 3:
            dt_avg = 0.5 * (dts[:-1] + dts[1:])
            accels = np.diff(seg_vels, axis=0) / dt_avg[:, None]
            max_accel = float(np.max(np.linalg.norm(accels, axis=1)))
        else:
            max_accel = 0.0

        min_center_to_surface = math.inf
        for k in range(n_pts):
            t_k = float(timestamps[k])
            px, py = float(pts[k, 0]), float(pts[k, 1])
            for c in circles:
                oc = c.pos0_xy + c.vel_xy * t_k
                d = math.hypot(px - float(oc[0]), py - float(oc[1])) - c.radius_m
                min_center_to_surface = min(min_center_to_surface, max(0.0, d))
            for b in boxes:
                d, _, _ = _box_center_to_surface(px, py, b)
                min_center_to_surface = min(min_center_to_surface, d)

        waypoints = tuple(
            TebWaypoint(
                t_s=float(timestamps[k]),
                x_m=float(pts[k, 0]),
                y_m=float(pts[k, 1]),
                z_m=self._altitude_m,
                vx_mps=float(knot_vels[k, 0]),
                vy_mps=float(knot_vels[k, 1]),
            )
            for k in range(n_pts)
        )
        return waypoints, knot_vels, timestamps, min_center_to_surface, max_speed, max_accel

    def project_obstacles_to_2d(
        self,
        obstacles: Sequence[Any],
        current_z_m: float | None = None,
        static_footprints_xy: Sequence[tuple[float, float, float, float]] = (),
    ) -> tuple[list[_ProjectedCircle2D], list[_ProjectedBox2D]]:
        """Project 3D obstacles intersecting ``current_z_m +/- vertical_clearance_m`` into 2D."""
        ref_z = self._altitude_m if current_z_m is None else float(current_z_m)
        return project_obstacles_to_2d(
            obstacles=obstacles,
            vertical_clearance_m=self._cfg.vertical_clearance_m,
            static_footprints_xy=static_footprints_xy,
            current_z_m=ref_z,
        )

    def plan(
        self,
        current_xy_m: np.ndarray | Sequence[float],
        current_vel_xy_mps: np.ndarray | Sequence[float],
        subgoal_xy_m: np.ndarray | Sequence[float],
        obstacles: Sequence[Any] = (),
        reference_waypoints_xy_m: np.ndarray | None = None,
        static_footprints_xy: Sequence[tuple[float, float, float, float]] = (),
        predicted_rollout: Sequence[Sequence[Any]] | None = None,
        current_z_m: float | None = None,
        flight_altitude_m_override: float | None = None,
    ) -> TebTrajectory:
        """Optimize a collision-free 2D TEB trajectory over the configured horizon."""
        t0_ns = time.perf_counter_ns()
        with timed("planner", registry=self._timing_registry):
            cfg = self._cfg
            n_pts = cfg.horizon_steps
            start_xy = np.asarray(current_xy_m, dtype=np.float64).ravel()[0:2]
            start_vel = np.asarray(current_vel_xy_mps, dtype=np.float64).ravel()[0:2]
            goal_xy = np.asarray(subgoal_xy_m, dtype=np.float64).ravel()[0:2]

            if reference_waypoints_xy_m is not None:
                _, ref_xy = self.select_lookahead_goal(start_xy, reference_waypoints_xy_m)
                ref_xy[-1] = goal_xy
            else:
                alphas = np.linspace(0.0, 1.0, n_pts)[:, None]
                ref_xy = start_xy[None, :] + alphas * (goal_xy - start_xy)[None, :]

            if predicted_rollout is None and self._predict_fn is not None and obstacles:
                predicted_rollout = self._predict_fn(obstacles, n_pts, cfg.dt_s)

            if predicted_rollout is not None and len(predicted_rollout) > 0:
                rollout_source = predicted_rollout[0]
            else:
                rollout_source = obstacles

            proj_altitude_m = (
                float(current_z_m)
                if current_z_m is not None
                else (
                    float(flight_altitude_m_override)
                    if flight_altitude_m_override is not None
                    else self._altitude_m
                )
            )
            circles, boxes = self.project_obstacles_to_2d(
                obstacles=rollout_source,
                current_z_m=proj_altitude_m,
                static_footprints_xy=static_footprints_xy,
            )

            # Degenerate / already-at-goal fast path.
            if float(np.linalg.norm(goal_xy - start_xy)) < 1e-3:
                pts = np.repeat(start_xy.reshape(1, 2), n_pts, axis=0)
                dts = np.full(n_pts - 1, cfg.dt_min_s, dtype=np.float64)
                wps, vels, ts, min_clr, vmax, amax = self._build_waypoints_and_metrics(
                    pts, dts, start_vel, circles, boxes
                )
                solve_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
                self._solve_times_ms.append(solve_ms)
                feasible = min_clr >= self._drone_cfg.collision_threshold_m - 1e-2
                return TebTrajectory(
                    waypoints=wps,
                    positions_xy_m=pts,
                    velocities_xy_mps=vels,
                    timestamps_s=ts,
                    dt_s=dts,
                    total_duration_s=float(ts[-1]),
                    feasible=feasible,
                    status="ok" if feasible else "infeasible",
                    min_clearance_m=min_clr,
                    max_speed_mps=vmax,
                    max_accel_mps2=amax,
                    solve_time_ms=solve_ms,
                    cost=0.0,
                )

            req_clearance = self._drone_cfg.collision_threshold_m + cfg.extra_clearance_m
            x0 = self._build_initial_guess(ref_xy, circles, boxes, req_clearance)
            lb = np.concatenate([np.full(2 * n_pts, -np.inf), np.full(n_pts - 1, cfg.dt_min_s)])
            ub = np.concatenate([np.full(2 * n_pts, np.inf), np.full(n_pts - 1, cfg.dt_max_s)])

            n_obs_total = len(circles) + len(boxes)
            n_vars = 3 * n_pts - 1
            n_res = (
                2  # start
                + 2  # end
                + (n_pts - 1) * n_obs_total
                + (n_pts - 1)  # velocity
                + (n_pts - 2)  # accel
                + (n_pts - 1)  # time
                + 2 * (n_pts - 2)  # smoothness
                + 2 * n_pts  # ref attraction
            )

            w_s = cfg.weight_start
            w_e = cfg.weight_end
            w_o = cfg.weight_obstacle
            w_v = cfg.weight_velocity
            w_a = cfg.weight_accel
            w_t = cfg.weight_time
            w_sm = cfg.weight_smooth
            w_r = cfg.weight_ref
            v_max = self._drone_cfg.max_speed_mps
            a_max = self._drone_cfg.max_accel_mps2

            def residual_fn(z: np.ndarray) -> np.ndarray:
                xs = z[:n_pts]
                ys = z[n_pts : 2 * n_pts]
                dts = z[2 * n_pts :]
                pts = np.column_stack([xs, ys])
                ts = np.concatenate([[0.0], np.cumsum(dts)])

                res = np.empty(n_res, dtype=np.float64)
                idx = 0

                res[idx] = w_s * (pts[0, 0] - start_xy[0])
                res[idx + 1] = w_s * (pts[0, 1] - start_xy[1])
                idx += 2

                res[idx] = w_e * (pts[-1, 0] - goal_xy[0])
                res[idx + 1] = w_e * (pts[-1, 1] - goal_xy[1])
                idx += 2

                if n_obs_total > 0:
                    for k in range(1, n_pts):
                        t_k = float(ts[k])
                        px, py = float(pts[k, 0]), float(pts[k, 1])
                        for c in circles:
                            oc = c.pos0_xy + c.vel_xy * t_k
                            d = math.hypot(px - float(oc[0]), py - float(oc[1])) - c.radius_m
                            res[idx] = w_o * max(0.0, req_clearance - d)
                            idx += 1
                        for b in boxes:
                            d, _, _ = _box_center_to_surface(px, py, b)
                            res[idx] = w_o * max(0.0, req_clearance - d)
                            idx += 1

                diffs = np.diff(pts, axis=0)
                vels = diffs / dts[:, None]
                vmag = np.linalg.norm(vels, axis=1)
                res[idx : idx + n_pts - 1] = w_v * np.maximum(0.0, vmag - v_max)
                idx += n_pts - 1

                dt_avg = 0.5 * (dts[:-1] + dts[1:])
                acc = np.diff(vels, axis=0) / dt_avg[:, None]
                amag = np.linalg.norm(acc, axis=1)
                res[idx : idx + n_pts - 2] = w_a * np.maximum(0.0, amag - a_max)
                idx += n_pts - 2

                res[idx : idx + n_pts - 1] = w_t * dts
                idx += n_pts - 1

                smooth = pts[2:] - 2.0 * pts[1:-1] + pts[:-2]
                res[idx : idx + 2 * (n_pts - 2)] = (w_sm * smooth).ravel()
                idx += 2 * (n_pts - 2)

                res[idx : idx + 2 * n_pts] = (w_r * (pts - ref_xy)).ravel()
                return res

            def jac_fn(z: np.ndarray) -> np.ndarray:
                xs = z[:n_pts]
                ys = z[n_pts : 2 * n_pts]
                dts = z[2 * n_pts :]
                pts = np.column_stack([xs, ys])
                ts = np.concatenate([[0.0], np.cumsum(dts)])

                J = np.zeros((n_res, n_vars), dtype=np.float64)
                row = 0

                J[row, 0] = w_s
                J[row + 1, n_pts] = w_s
                row += 2

                J[row, n_pts - 1] = w_e
                J[row + 1, 2 * n_pts - 1] = w_e
                row += 2

                if n_obs_total > 0:
                    for k in range(1, n_pts):
                        t_k = float(ts[k])
                        px, py = float(pts[k, 0]), float(pts[k, 1])
                        for c in circles:
                            oc = c.pos0_xy + c.vel_xy * t_k
                            dx = px - float(oc[0])
                            dy = py - float(oc[1])
                            dist_c = math.hypot(dx, dy)
                            surf_d = dist_c - c.radius_m
                            if surf_d < req_clearance and dist_c > 1e-8:
                                ux = dx / dist_c
                                uy = dy / dist_c
                                J[row, k] = -w_o * ux
                                J[row, n_pts + k] = -w_o * uy
                                if not c.is_static:
                                    d_dot_v = ux * float(c.vel_xy[0]) + uy * float(c.vel_xy[1])
                                    J[row, 2 * n_pts : 2 * n_pts + k] = w_o * d_dot_v
                            row += 1
                        for b in boxes:
                            d, gx, gy = _box_center_to_surface(px, py, b)
                            if d < req_clearance:
                                J[row, k] = -w_o * gx
                                J[row, n_pts + k] = -w_o * gy
                            row += 1

                diffs = np.diff(pts, axis=0)
                vels = diffs / dts[:, None]
                vmag = np.linalg.norm(vels, axis=1)
                for k in range(n_pts - 1):
                    if vmag[k] > v_max and vmag[k] > 1e-9:
                        ux = vels[k, 0] / vmag[k]
                        uy = vels[k, 1] / vmag[k]
                        inv_dt = 1.0 / dts[k]
                        J[row, k] = -w_v * ux * inv_dt
                        J[row, k + 1] = w_v * ux * inv_dt
                        J[row, n_pts + k] = -w_v * uy * inv_dt
                        J[row, n_pts + k + 1] = w_v * uy * inv_dt
                        J[row, 2 * n_pts + k] = -w_v * (ux * vels[k, 0] + uy * vels[k, 1]) * inv_dt
                    row += 1

                dt_avg = 0.5 * (dts[:-1] + dts[1:])
                acc = np.diff(vels, axis=0) / dt_avg[:, None]
                amag = np.linalg.norm(acc, axis=1)
                for k in range(n_pts - 2):
                    if amag[k] > a_max and amag[k] > 1e-9:
                        ux = acc[k, 0] / amag[k]
                        uy = acc[k, 1] / amag[k]
                        da = dt_avg[k]
                        dt0, dt1 = dts[k], dts[k + 1]
                        c0 = w_a / (da * dt0)
                        c1 = -w_a * (1.0 / dt0 + 1.0 / dt1) / da
                        c2 = w_a / (da * dt1)
                        J[row, k] = c0 * ux
                        J[row, k + 1] = c1 * ux
                        J[row, k + 2] = c2 * ux
                        J[row, n_pts + k] = c0 * uy
                        J[row, n_pts + k + 1] = c1 * uy
                        J[row, n_pts + k + 2] = c2 * uy
                        dvx_dt0 = vels[k, 0] / dt0
                        dvy_dt0 = vels[k, 1] / dt0
                        dvx_dt1 = -vels[k + 1, 0] / dt1
                        dvy_dt1 = -vels[k + 1, 1] / dt1
                        J[row, 2 * n_pts + k] = (
                            w_a * (ux * (dvx_dt0 - 0.5 * acc[k, 0]) + uy * (dvy_dt0 - 0.5 * acc[k, 1])) / da
                        )
                        J[row, 2 * n_pts + k + 1] = (
                            w_a * (ux * (dvx_dt1 - 0.5 * acc[k, 0]) + uy * (dvy_dt1 - 0.5 * acc[k, 1])) / da
                        )
                    row += 1

                for k in range(n_pts - 1):
                    J[row, 2 * n_pts + k] = w_t
                    row += 1

                for k in range(n_pts - 2):
                    J[row, k] = w_sm
                    J[row, k + 1] = -2.0 * w_sm
                    J[row, k + 2] = w_sm
                    J[row + 1, n_pts + k] = w_sm
                    J[row + 1, n_pts + k + 1] = -2.0 * w_sm
                    J[row + 1, n_pts + k + 2] = w_sm
                    row += 2

                for k in range(n_pts):
                    J[row, k] = w_r
                    J[row + 1, n_pts + k] = w_r
                    row += 2

                return J

            sol = least_squares(
                residual_fn,
                x0,
                jac=jac_fn,
                bounds=(lb, ub),
                method="trf",
                ftol=cfg.opt_tol,
                xtol=cfg.opt_tol,
                gtol=cfg.opt_tol,
                max_nfev=cfg.max_nfev,
            )

            opt_pts = np.column_stack([sol.x[:n_pts], sol.x[n_pts : 2 * n_pts]])
            opt_dts = np.asarray(sol.x[2 * n_pts :], dtype=np.float64)
            wps, vels, ts, min_clr, vmax, amax = self._build_waypoints_and_metrics(
                opt_pts, opt_dts, start_vel, circles, boxes
            )
            goal_err = float(np.linalg.norm(opt_pts[-1] - goal_xy))
            total_cost = float(sol.cost)

            feasible = (
                min_clr >= (self._drone_cfg.collision_threshold_m - 0.02)
                and vmax <= (v_max * 1.05)
                and amax <= (a_max * 1.10)
                and goal_err <= max(cfg.goal_tolerance_m, 0.35)
                and total_cost <= cfg.infeasible_cost_threshold
            )
            status = "ok" if feasible else "infeasible"
            if not feasible:
                _LOGGER.warning(
                    "TEB infeasible: min_clr=%.3fm vmax=%.2fm/s amax=%.2fm/s^2 goal_err=%.3fm cost=%.3f",
                    min_clr,
                    vmax,
                    amax,
                    goal_err,
                    total_cost,
                )

            solve_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
            self._solve_times_ms.append(solve_ms)

            return TebTrajectory(
                waypoints=wps,
                positions_xy_m=opt_pts,
                velocities_xy_mps=vels,
                timestamps_s=ts,
                dt_s=opt_dts,
                total_duration_s=float(ts[-1]),
                feasible=feasible,
                status=status,
                min_clearance_m=min_clr,
                max_speed_mps=vmax,
                max_accel_mps2=amax,
                solve_time_ms=solve_ms,
                cost=total_cost,
            )
