"""2.5D local trajectory extension: (x, y) obstacle split followed by 1D z(s) profile."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from etip.config.settings import DroneConfig, Tier2Config
from etip.tier2.teb import TebTrajectory, TebWaypoint
from etip.utils.logging_config import get_logger
from etip.utils.timing import DEFAULT_TIMING_REGISTRY, TimingRegistry, timed

_LOGGER = get_logger("tier2.teb_sz")


@dataclass(frozen=True)
class VerticalObstacle:
    """Obstacle deferred from (x, y) planning to the 1D (s, z) altitude pass."""

    obstacle_id: int
    center_m: np.ndarray
    half_extents_m: np.ndarray
    obstacle_kind: str = "beam"

    @property
    def z_min_m(self) -> float:
        """Return lower vertical face elevation in world frame."""
        return float(self.center_m[2] - self.half_extents_m[2])

    @property
    def z_max_m(self) -> float:
        """Return upper vertical face elevation in world frame."""
        return float(self.center_m[2] + self.half_extents_m[2])

    @property
    def is_full_height(self) -> bool:
        """Return True for walls and pillars that cannot be cleared vertically."""
        return self.obstacle_kind in {"wall", "pillar"}


@dataclass(frozen=True)
class AltitudeProfile25D:
    """Arc-length parameterized altitude profile z(s) paired with a 2D (x, y) path."""

    arc_lengths_m: np.ndarray
    altitudes_m: np.ndarray
    vertical_vels_mps: np.ndarray
    timestamps_s: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    vertical_accels_mps2: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    feasible: bool = True
    min_clearance_m: float = math.inf
    max_vertical_speed_mps: float = 0.0
    max_vertical_accel_mps2: float = 0.0
    solve_time_ms: float = 0.0
    cost: float = 0.0


def _extract_box_fields(obs: Any, default_id: int) -> tuple[int, np.ndarray, np.ndarray, str, bool]:
    """Normalize duck-typed static box or VerticalObstacle objects."""
    obs_id = int(getattr(obs, "obstacle_id", default_id))
    center_raw = getattr(obs, "center_m", getattr(obs, "position_m", None))
    half_raw = getattr(obs, "half_extents_m", None)
    if center_raw is None or half_raw is None:
        raise TypeError(f"Expected 3D box obstacle with center and half_extents, got {type(obs).__name__}")
    center = np.asarray(center_raw, dtype=np.float64).ravel()[0:3]
    half_ext = np.asarray(half_raw, dtype=np.float64).ravel()[0:3]
    kind = str(getattr(obs, "obstacle_kind", "pillar"))
    full_height_attr = getattr(obs, "is_full_height", None)
    is_full = bool(full_height_attr) if full_height_attr is not None else kind in {"wall", "pillar"}
    return obs_id, center, half_ext, kind, is_full


def split_obstacles_25d(
    static_obstacles: Sequence[Any],
) -> tuple[tuple[Any, ...], tuple[VerticalObstacle, ...]]:
    """Split 3D static obstacles into (x, y) map blockers vs. z(s)-deferred vertical obstacles.

    Full-height obstacles (pillars and walls) stay in the (x, y) map; overhead beams,
    low ceilings, and floor blocks are deferred to ``Teb25DProfilePlanner``.
    """
    full_height: list[Any] = []
    vertical_only: list[VerticalObstacle] = []
    for idx, obs in enumerate(static_obstacles):
        obs_id, center, half_ext, kind, is_full = _extract_box_fields(obs, idx)
        if is_full:
            full_height.append(obs)
        else:
            vertical_only.append(
                VerticalObstacle(
                    obstacle_id=obs_id,
                    center_m=center,
                    half_extents_m=half_ext,
                    obstacle_kind=kind,
                )
            )
    return tuple(full_height), tuple(vertical_only)


def compute_cumulative_arc_length(positions_xy_m: np.ndarray) -> np.ndarray:
    """Compute cumulative 2D Euclidean arc length s_i along ``positions_xy_m``."""
    pts = np.asarray(positions_xy_m, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if pts.shape[0] == 1:
        return np.zeros(1, dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    return np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(seg_lengths)])


def _xy_distance_to_box(px: float, py: float, center_m: np.ndarray, half_ext_m: np.ndarray) -> float:
    """Return horizontal Euclidean distance from point ``(px, py)`` to axis-aligned 2D box."""
    dx = max(0.0, abs(px - float(center_m[0])) - float(half_ext_m[0]))
    dy = max(0.0, abs(py - float(center_m[1])) - float(half_ext_m[1]))
    return math.hypot(dx, dy)


def _compute_vertical_kinematics(
    z: np.ndarray,
    dt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-node vertical velocities and interior accelerations from ``t(s)``."""
    n = z.size
    if n <= 1:
        return np.zeros(n, dtype=np.float64), np.zeros(0, dtype=np.float64)
    seg_vz = np.diff(z) / dt
    node_vz = np.empty(n, dtype=np.float64)
    node_vz[0] = seg_vz[0]
    if n > 2:
        node_vz[1:-1] = 0.5 * (seg_vz[:-1] + seg_vz[1:])
    node_vz[-1] = seg_vz[-1]
    if seg_vz.size >= 2:
        dt_mid = 0.5 * (dt[:-1] + dt[1:])
        az = np.diff(seg_vz) / np.maximum(1e-3, dt_mid)
    else:
        az = np.zeros(0, dtype=np.float64)
    return node_vz, az


class Teb25DProfilePlanner:
    """Lightweight 1D (s, z) altitude profile QP solved after the 2D (x, y) TEB pass."""

    def __init__(
        self,
        cfg: Tier2Config,
        nominal_altitude_m: float = 1.0,
        drone_cfg: DroneConfig | None = None,
        timing_registry: TimingRegistry | None = None,
    ) -> None:
        """Initialize 2.5D z(s) profile constraints around the nominal flight altitude."""
        self._cfg = cfg
        self._drone_cfg = drone_cfg
        self._nominal_altitude_m = float(nominal_altitude_m)
        self._timing_registry = (
            timing_registry if timing_registry is not None else DEFAULT_TIMING_REGISTRY
        )
        self._solve_times_ms: list[float] = []

    def reset(self) -> None:
        """Clear accumulated z(s) solve latency telemetry."""
        self._solve_times_ms.clear()

    def latency_summary_ms(self) -> dict[str, float]:
        """Return count, mean, and p99 solve time in milliseconds for z(s)."""
        if not self._solve_times_ms:
            return {"count": 0.0, "mean_ms": 0.0, "p99_ms": 0.0}
        arr = np.asarray(self._solve_times_ms, dtype=np.float64)
        return {
            "count": float(arr.size),
            "mean_ms": float(np.mean(arr)),
            "p99_ms": float(np.percentile(arr, 99)),
        }

    def _build_safe_corridor(
        self,
        positions_xy: np.ndarray,
        vertical_obstacles: Sequence[VerticalObstacle],
        target_z_m: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Compute hard/preferred vertical bounds and obstacle-aware z reference per node."""
        n = positions_xy.shape[0]
        hard_clr = (
            self._drone_cfg.collision_threshold_m
            if self._drone_cfg is not None
            else self._cfg.vertical_clearance_m
        )
        pref_clr = hard_clr + min(0.18, 1.8 * self._cfg.extra_clearance_m)
        horiz_guard = hard_clr + 1.2 * self._cfg.extra_clearance_m

        z_lo_hard = np.full(n, self._cfg.sz_min_altitude_m, dtype=np.float64)
        z_hi_hard = np.full(n, self._cfg.sz_max_altitude_m, dtype=np.float64)
        z_lo_pref = np.full(n, self._cfg.sz_min_altitude_m, dtype=np.float64)
        z_hi_pref = np.full(n, self._cfg.sz_max_altitude_m, dtype=np.float64)

        for i in range(n):
            px, py = float(positions_xy[i, 0]), float(positions_xy[i, 1])
            sample_points: list[tuple[float, float]] = [(px, py)]
            if i < n - 1:
                nx, ny = float(positions_xy[i + 1, 0]), float(positions_xy[i + 1, 1])
                for alpha in (0.25, 0.5, 0.75):
                    sample_points.append((px + alpha * (nx - px), py + alpha * (ny - py)))

            for obs in vertical_obstacles:
                hg_obs = (
                    max(horiz_guard, 0.72)
                    if obs.obstacle_kind in {"beam", "low_ceiling"}
                    else horiz_guard
                )
                d_xy = min(
                    _xy_distance_to_box(sx, sy, obs.center_m, obs.half_extents_m)
                    for sx, sy in sample_points
                )
                if d_xy > hg_obs:
                    continue

                obs_z_min = obs.z_min_m
                obs_z_max = obs.z_max_m
                under_hi_hard = obs_z_min - hard_clr
                over_lo_hard = obs_z_max + hard_clr
                under_feasible = under_hi_hard >= self._cfg.sz_min_altitude_m
                over_feasible = over_lo_hard <= self._cfg.sz_max_altitude_m

                if obs.obstacle_kind in {"beam", "low_ceiling"} and under_feasible:
                    go_under = True
                elif obs.obstacle_kind == "floor_block" and over_feasible:
                    go_under = False
                elif under_feasible and over_feasible:
                    go_under = abs(under_hi_hard - self._nominal_altitude_m) <= abs(
                        over_lo_hard - self._nominal_altitude_m
                    )
                elif under_feasible:
                    go_under = True
                else:
                    go_under = False

                affected = (
                    (i, i + 1)
                    if (
                        i < n - 1
                        and _xy_distance_to_box(px, py, obs.center_m, obs.half_extents_m)
                        > hg_obs
                    )
                    else (i,)
                )
                for idx_k in affected:
                    if go_under:
                        z_hi_hard[idx_k] = min(z_hi_hard[idx_k], under_hi_hard)
                        z_hi_pref[idx_k] = min(z_hi_pref[idx_k], obs_z_min - pref_clr)
                    else:
                        z_lo_hard[idx_k] = max(z_lo_hard[idx_k], over_lo_hard)
                        z_lo_pref[idx_k] = max(z_lo_pref[idx_k], obs_z_max + pref_clr)

        z_ref = np.linspace(float(target_z_m), float(target_z_m), n, dtype=np.float64)
        for i in range(n):
            if z_lo_pref[i] > z_hi_pref[i]:
                mid = 0.5 * (z_lo_hard[i] + z_hi_hard[i])
                z_lo_pref[i] = mid
                z_hi_pref[i] = mid
            z_ref[i] = float(np.clip(z_ref[i], z_lo_pref[i], z_hi_pref[i]))

        return z_lo_hard, z_hi_hard, z_lo_pref, z_hi_pref, z_ref, hard_clr

    def _compute_min_3d_clearance(
        self,
        positions_xy: np.ndarray,
        z: np.ndarray,
        vertical_obstacles: Sequence[VerticalObstacle],
    ) -> float:
        """Compute minimum 3D Euclidean surface distance from trajectory nodes to vertical boxes."""
        if not vertical_obstacles:
            return math.inf
        min_dist = math.inf
        for i in range(positions_xy.shape[0]):
            px, py, pz = float(positions_xy[i, 0]), float(positions_xy[i, 1]), float(z[i])
            for obs in vertical_obstacles:
                dx = max(0.0, abs(px - float(obs.center_m[0])) - float(obs.half_extents_m[0]))
                dy = max(0.0, abs(py - float(obs.center_m[1])) - float(obs.half_extents_m[1]))
                dz = max(0.0, abs(pz - float(obs.center_m[2])) - float(obs.half_extents_m[2]))
                min_dist = min(min_dist, math.sqrt(dx * dx + dy * dy + dz * dz))
        return min_dist

    def compute_z_profile(
        self,
        positions_xy_m: np.ndarray,
        current_z_m: float,
        target_z_m: float | None = None,
        timestamps_s: np.ndarray | None = None,
        vertical_obstacles: Sequence[Any] = (),
        current_vz_mps: float = 0.0,
    ) -> AltitudeProfile25D:
        """Generate a kinematically feasible 2.5D z(s) profile over the TEB (x, y) path.

        Uses cumulative arc length ``s_i`` and the TEB timing curve ``t(s)`` to
        enforce vertical velocity and acceleration limits while clearing beams,
        low ceilings, and floor blocks. Timed strictly under ``"z_profile"``.
        """
        positions_xy = np.asarray(positions_xy_m, dtype=np.float64).reshape(-1, 2)
        n = positions_xy.shape[0]
        if n == 0:
            raise ValueError("positions_xy_m must contain at least one pose.")

        t_goal_z = self._nominal_altitude_m if target_z_m is None else float(target_z_m)
        normalized_obs = tuple(
            obs
            if isinstance(obs, VerticalObstacle)
            else VerticalObstacle(
                obstacle_id=int(getattr(obs, "obstacle_id", idx)),
                center_m=np.asarray(getattr(obs, "center_m", getattr(obs, "position_m")), dtype=np.float64).ravel()[0:3],
                half_extents_m=np.asarray(getattr(obs, "half_extents_m"), dtype=np.float64).ravel()[0:3],
                obstacle_kind=str(getattr(obs, "obstacle_kind", "beam")),
            )
            for idx, obs in enumerate(vertical_obstacles)
            if not bool(getattr(obs, "is_full_height", False))
        )

        with timed("z_profile", registry=self._timing_registry):
            start_ns = time.perf_counter_ns()
            s = compute_cumulative_arc_length(positions_xy)

            if timestamps_s is not None and np.asarray(timestamps_s).size == n:
                t_arr = np.asarray(timestamps_s, dtype=np.float64).ravel()
            else:
                nom_v = max(0.5, self._cfg.lookahead_m / max(1e-3, (n - 1) * self._cfg.dt_s))
                t_arr = s / nom_v

            if n == 1:
                z_out = np.array([float(np.clip(current_z_m, self._cfg.sz_min_altitude_m, self._cfg.sz_max_altitude_m))], dtype=np.float64)
                solve_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                self._solve_times_ms.append(solve_ms)
                return AltitudeProfile25D(
                    arc_lengths_m=s,
                    altitudes_m=z_out,
                    vertical_vels_mps=np.zeros(1, dtype=np.float64),
                    timestamps_s=t_arr,
                    vertical_accels_mps2=np.zeros(0, dtype=np.float64),
                    feasible=True,
                    min_clearance_m=self._compute_min_3d_clearance(positions_xy, z_out, normalized_obs),
                    max_vertical_speed_mps=0.0,
                    max_vertical_accel_mps2=0.0,
                    solve_time_ms=solve_ms,
                    cost=0.0,
                )

            dt = np.maximum(1e-3, np.diff(t_arr))
            dt_mid = 0.5 * (dt[:-1] + dt[1:]) if dt.size >= 2 else np.zeros(0, dtype=np.float64)

            z_lo_hard, z_hi_hard, z_lo_pref, z_hi_pref, z_ref, hard_clr = self._build_safe_corridor(
                positions_xy=positions_xy,
                vertical_obstacles=normalized_obs,
                target_z_m=t_goal_z,
            )

            z_init = z_ref.copy()
            z_init[0] = float(
                np.clip(current_z_m, self._cfg.sz_min_altitude_m, self._cfg.sz_max_altitude_m)
            )
            # Smooth initial guess across neighbors to aid fast 1D QP convergence.
            for _ in range(3):
                for i in range(1, n - 1):
                    sm = 0.5 * (z_init[i - 1] + z_init[i + 1])
                    z_init[i] = float(np.clip(0.5 * z_init[i] + 0.5 * sm, z_lo_pref[i], z_hi_pref[i]))

            lb = np.full(n, self._cfg.sz_min_altitude_m, dtype=np.float64)
            ub = np.full(n, self._cfg.sz_max_altitude_m, dtype=np.float64)

            w_start = self._cfg.sz_weight_start
            w_nom = self._cfg.sz_weight_nominal
            w_clr = self._cfg.sz_weight_clearance
            w_vel = self._cfg.sz_weight_vel
            w_acc = self._cfg.sz_weight_accel
            w_sm = self._cfg.sz_weight_smooth
            vz_max = self._cfg.sz_max_vel_mps
            az_max = self._cfg.sz_max_accel_mps2
            cur_z = float(current_z_m)
            cur_vz = float(current_vz_mps)
            z_min_bnd = self._cfg.sz_min_altitude_m
            z_max_bnd = self._cfg.sz_max_altitude_m

            def _eval_qp_terms(
                z_vec: np.ndarray,
            ) -> tuple[float, np.ndarray, np.ndarray]:
                """Return (cost, gradient, Gauss-Newton Hessian) for the active-set 1D QP."""
                h_mat = np.zeros((n, n), dtype=np.float64)
                grad = np.zeros(n, dtype=np.float64)
                cost_acc = 0.0

                def _add_pair(idx_list: tuple[int, ...], coeffs: tuple[float, ...], residual: float) -> None:
                    nonlocal cost_acc
                    cost_acc += 0.5 * residual * residual
                    for a_i, idx_i in enumerate(idx_list):
                        c_i = coeffs[a_i]
                        grad[idx_i] += c_i * residual
                        for a_j, idx_j in enumerate(idx_list):
                            h_mat[idx_i, idx_j] += c_i * coeffs[a_j]

                # 1. Start anchor + initial vertical velocity continuity
                _add_pair((0,), (w_start,), w_start * (z_vec[0] - cur_z))
                inv_dt0 = 1.0 / dt[0]
                w_v0 = 0.4 * w_sm
                _add_pair(
                    (0, 1),
                    (-w_v0 * inv_dt0, w_v0 * inv_dt0),
                    w_v0 * ((z_vec[1] - z_vec[0]) * inv_dt0 - cur_vz),
                )

                # 2. Nominal / target altitude & corridor clearance hinges
                for k in range(1, n):
                    w_k = 2.0 * w_nom if k == n - 1 else w_nom
                    _add_pair((k,), (w_k,), w_k * (z_vec[k] - z_ref[k]))
                for k in range(n):
                    if z_vec[k] < z_lo_pref[k]:
                        _add_pair((k,), (w_clr,), w_clr * (z_vec[k] - z_lo_pref[k]))
                    elif z_vec[k] > z_hi_pref[k]:
                        _add_pair((k,), (w_clr,), w_clr * (z_vec[k] - z_hi_pref[k]))

                # 3. Segment velocity smoothness + vz_max limit hinge
                for k in range(n - 1):
                    inv_dt = 1.0 / dt[k]
                    vz_k = (z_vec[k + 1] - z_vec[k]) * inv_dt
                    w_s1 = 0.35 * w_sm
                    _add_pair((k, k + 1), (-w_s1 * inv_dt, w_s1 * inv_dt), w_s1 * vz_k)
                    if vz_k > vz_max:
                        _add_pair((k, k + 1), (-w_vel * inv_dt, w_vel * inv_dt), w_vel * (vz_k - vz_max))
                    elif vz_k < -vz_max:
                        _add_pair((k, k + 1), (-w_vel * inv_dt, w_vel * inv_dt), w_vel * (vz_k + vz_max))

                # 4. Acceleration smoothness + az_max limit hinge
                for k in range(n - 2):
                    inv_dt_a = 1.0 / dt[k]
                    inv_dt_b = 1.0 / dt[k + 1]
                    c0 = inv_dt_a
                    c1 = -(inv_dt_a + inv_dt_b)
                    c2 = inv_dt_b
                    dvz_k = c0 * z_vec[k] + c1 * z_vec[k + 1] + c2 * z_vec[k + 2]
                    _add_pair((k, k + 1, k + 2), (w_sm * c0, w_sm * c1, w_sm * c2), w_sm * dvz_k)

                    inv_dtm = 1.0 / max(1e-3, dt_mid[k])
                    az_k = dvz_k * inv_dtm
                    if az_k > az_max:
                        s_a = w_acc * inv_dtm
                        _add_pair(
                            (k, k + 1, k + 2),
                            (s_a * c0, s_a * c1, s_a * c2),
                            w_acc * (az_k - az_max),
                        )
                    elif az_k < -az_max:
                        s_a = w_acc * inv_dtm
                        _add_pair(
                            (k, k + 1, k + 2),
                            (s_a * c0, s_a * c1, s_a * c2),
                            w_acc * (az_k + az_max),
                        )

                return cost_acc, grad, h_mat

            z_opt = z_init.copy()
            reg_eye = 1e-6 * np.eye(n, dtype=np.float64)
            final_cost = 0.0
            for _ in range(12):
                cost_cur, grad_cur, h_cur = _eval_qp_terms(z_opt)
                final_cost = cost_cur
                step = np.linalg.solve(h_cur + reg_eye, -grad_cur)
                if float(np.max(np.abs(step))) < 1e-5:
                    break
                accepted = False
                for alpha in (1.0, 0.5, 0.25, 0.125):
                    cand = np.clip(z_opt + alpha * step, z_min_bnd, z_max_bnd)
                    cand_cost, _, _ = _eval_qp_terms(cand)
                    if cand_cost <= cost_cur + 1e-9:
                        z_opt = cand
                        final_cost = cand_cost
                        accepted = True
                        break
                if not accepted:
                    break

            node_vz, az_arr = _compute_vertical_kinematics(z_opt, dt)
            seg_vz_opt = np.diff(z_opt) / dt

            min_clr = self._compute_min_3d_clearance(positions_xy, z_opt, normalized_obs)
            max_vz = float(np.max(np.abs(seg_vz_opt))) if seg_vz_opt.size else 0.0
            max_az = float(np.max(np.abs(az_arr))) if az_arr.size else 0.0
            corridor_conflict = bool(np.any(z_lo_hard > z_hi_hard + 1e-6))
            feasible = (not corridor_conflict) and (min_clr >= hard_clr - 0.02)

            solve_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            self._solve_times_ms.append(solve_ms)

        _LOGGER.debug(
            "Solved 2.5D z(s): N=%d z_range=[%.2f, %.2f] max_vz=%.2f min_clr=%.2f solve=%.3fms",
            n,
            float(np.min(z_opt)),
            float(np.max(z_opt)),
            max_vz,
            min_clr,
            solve_ms,
        )
        return AltitudeProfile25D(
            arc_lengths_m=s,
            altitudes_m=z_opt,
            vertical_vels_mps=node_vz,
            timestamps_s=t_arr,
            vertical_accels_mps2=az_arr,
            feasible=feasible,
            min_clearance_m=min_clr,
            max_vertical_speed_mps=max_vz,
            max_vertical_accel_mps2=max_az,
            solve_time_ms=solve_ms,
            cost=final_cost,
        )


def attach_altitude_profile(
    traj: TebTrajectory,
    profile: AltitudeProfile25D,
) -> TebTrajectory:
    """Attach a 2.5D ``z(s)`` altitude profile onto an existing 2D ``TebTrajectory``."""
    if len(traj.waypoints) != profile.altitudes_m.size:
        raise ValueError(
            f"Waypoint count ({len(traj.waypoints)}) must match altitude profile "
            f"length ({profile.altitudes_m.size})"
        )
    new_wps = tuple(
        TebWaypoint(
            t_s=wp.t_s,
            x_m=wp.x_m,
            y_m=wp.y_m,
            z_m=float(profile.altitudes_m[idx]),
            vx_mps=wp.vx_mps,
            vy_mps=wp.vy_mps,
            vz_mps=float(profile.vertical_vels_mps[idx]),
        )
        for idx, wp in enumerate(traj.waypoints)
    )
    return TebTrajectory(
        waypoints=new_wps,
        positions_xy_m=traj.positions_xy_m,
        velocities_xy_mps=traj.velocities_xy_mps,
        timestamps_s=traj.timestamps_s,
        dt_s=traj.dt_s,
        total_duration_s=traj.total_duration_s,
        feasible=bool(traj.feasible and profile.feasible),
        status=traj.status if profile.feasible else "z_profile_infeasible",
        min_clearance_m=min(traj.min_clearance_m, profile.min_clearance_m),
        max_speed_mps=traj.max_speed_mps,
        max_accel_mps2=traj.max_accel_mps2,
        solve_time_ms=traj.solve_time_ms,
        cost=traj.cost,
    )
