"""Tier 1 A* global planner on an inflated 2D occupancy grid."""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from etip.config.settings import Tier1Config
from etip.tier1.occupancy import OccupancyGrid2D
from etip.utils.logging_config import get_logger
from etip.utils.timing import DEFAULT_TIMING_REGISTRY, TimingRegistry, timed

_LOGGER = get_logger("tier1.astar")
_SQRT2 = math.sqrt(2.0)

_CARDINAL_MOVES: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
)
_DIAGONAL_MOVES: tuple[tuple[int, int, float], ...] = (
    (-1, -1, _SQRT2),
    (-1, 1, _SQRT2),
    (1, -1, _SQRT2),
    (1, 1, _SQRT2),
)


@dataclass(frozen=True)
class GlobalPath:
    """Global 2D waypoint path returned by Tier 1 A*."""

    waypoints_xy_m: np.ndarray
    raw_waypoints_xy_m: np.ndarray
    total_length_m: float
    success: bool
    status: str = "ok"
    snapped_start: bool = False
    snapped_goal: bool = False


def _octile_heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
    """Admissible 8-connected octile distance heuristic."""
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    return float((dr + dc) + (_SQRT2 - 2.0) * min(dr, dc))


def _path_length(points_xy: np.ndarray) -> float:
    """Compute cumulative Euclidean polyline length in meters."""
    if points_xy.shape[0] < 2:
        return 0.0
    diffs = np.diff(points_xy, axis=0)
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def _segment_is_free(
    grid: OccupancyGrid2D,
    p0: np.ndarray,
    p1: np.ndarray,
) -> bool:
    """Check densely along segment ``p0 -> p1`` that no point hits an inflated cell."""
    dist = float(np.linalg.norm(p1 - p0))
    step_size = max(1e-3, 0.25 * grid.resolution_m)
    n_samples = max(2, int(math.ceil(dist / step_size)) + 1)
    alphas = np.linspace(0.0, 1.0, n_samples)
    for alpha in alphas:
        pt = p0 + alpha * (p1 - p0)
        if not grid.is_world_free(pt):
            return False
    return True


def _shortcut_los(grid: OccupancyGrid2D, raw_waypoints: np.ndarray) -> np.ndarray:
    """Prune redundant intermediate vertices via greedy line-of-sight checks."""
    n_pts = raw_waypoints.shape[0]
    if n_pts <= 2:
        return raw_waypoints.copy()

    kept: list[np.ndarray] = [raw_waypoints[0]]
    anchor_idx = 0
    while anchor_idx < n_pts - 1:
        furthest_idx = anchor_idx + 1
        for candidate_idx in range(n_pts - 1, anchor_idx + 1, -1):
            if _segment_is_free(grid, raw_waypoints[anchor_idx], raw_waypoints[candidate_idx]):
                furthest_idx = candidate_idx
                break
        kept.append(raw_waypoints[furthest_idx])
        anchor_idx = furthest_idx
    return np.vstack(kept)


def _chaikin_smooth_safe(grid: OccupancyGrid2D, poly: np.ndarray) -> np.ndarray:
    """Apply one collision-checked corner-rounding pass keeping endpoints exact."""
    if poly.shape[0] < 3:
        return poly.copy()

    smoothed: list[np.ndarray] = [poly[0]]
    for i in range(poly.shape[0] - 1):
        p0 = poly[i]
        p1 = poly[i + 1]
        if i == 0:
            q_pt = 0.75 * p0 + 0.25 * p1
            r_pt = 0.25 * p0 + 0.75 * p1
            cand = [r_pt]
        elif i == poly.shape[0] - 2:
            q_pt = 0.75 * p0 + 0.25 * p1
            cand = [q_pt]
        else:
            q_pt = 0.75 * p0 + 0.25 * p1
            r_pt = 0.25 * p0 + 0.75 * p1
            cand = [q_pt, r_pt]
        for pt in cand:
            if _segment_is_free(grid, smoothed[-1], pt):
                smoothed.append(pt)
    if not _segment_is_free(grid, smoothed[-1], poly[-1]):
        return poly.copy()
    smoothed.append(poly[-1])
    return np.vstack(smoothed)


def _resample_polyline(poly: np.ndarray, spacing_m: float) -> np.ndarray:
    """Resample a 2D polyline at approximately uniform ``spacing_m`` arc-length intervals."""
    if poly.shape[0] <= 1:
        return poly.copy()
    diffs = np.diff(poly, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_s[-1])
    if total_len <= 1e-9:
        return poly[[0]].copy()

    n_intervals = max(1, int(math.ceil(total_len / spacing_m)))
    target_s = np.linspace(0.0, total_len, n_intervals + 1)
    xs = np.interp(target_s, cum_s, poly[:, 0])
    ys = np.interp(target_s, cum_s, poly[:, 1])
    return np.column_stack([xs, ys]).astype(np.float64)


class AStarPlanner:
    """Global 2D A* planner exposing ``replan_from(current_pos, goal_pos)``."""

    def __init__(
        self,
        occupancy_grid: OccupancyGrid2D,
        cfg: Tier1Config,
        timing_registry: TimingRegistry | None = None,
    ) -> None:
        """Initialize A* planner with an inflated 2D occupancy grid and Tier 1 config."""
        self._grid = occupancy_grid
        self._cfg = cfg
        self._timing_registry = (
            timing_registry if timing_registry is not None else DEFAULT_TIMING_REGISTRY
        )
        self._moves = (
            _CARDINAL_MOVES + _DIAGONAL_MOVES if cfg.allow_diagonal else _CARDINAL_MOVES
        )

    def _resolve_endpoint(
        self,
        pos_xy: np.ndarray,
        label: str,
    ) -> tuple[tuple[int, int] | None, np.ndarray, bool]:
        """Map a world endpoint to a free cell, snapping inflated cells with a warning."""
        rc = self._grid.world_to_grid(pos_xy)
        if not self._grid.in_bounds(rc):
            _LOGGER.warning("%s %s lies outside occupancy grid bounds", label, pos_xy.tolist())
            return None, pos_xy, False
        if self._grid.is_free(rc):
            return rc, pos_xy, False

        snapped_rc = self._grid.nearest_free_cell(rc)
        if snapped_rc is None:
            _LOGGER.warning("No free cell available to snap %s %s", label, pos_xy.tolist())
            return None, pos_xy, False

        snapped_xy = self._grid.grid_to_world(snapped_rc)
        _LOGGER.warning(
            "%s %s fell inside an inflated cell %s; snapped to free cell %s (%s)",
            label,
            np.round(pos_xy, 3).tolist(),
            rc,
            snapped_rc,
            np.round(snapped_xy, 3).tolist(),
        )
        return snapped_rc, snapped_xy, True

    def _run_astar_cells(
        self,
        start_rc: tuple[int, int],
        goal_rc: tuple[int, int],
    ) -> list[tuple[int, int]] | None:
        """Execute 8-connected A* search over free grid cells."""
        if start_rc == goal_rc:
            return [start_rc]

        open_heap: list[tuple[float, float, tuple[int, int]]] = []
        heapq.heappush(open_heap, (_octile_heuristic(start_rc, goal_rc), 0.0, start_rc))

        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], float] = {start_rc: 0.0}
        closed: set[tuple[int, int]] = set()

        while open_heap:
            _, current_g, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == goal_rc:
                path_cells = [current]
                while current in came_from:
                    current = came_from[current]
                    path_cells.append(current)
                path_cells.reverse()
                return path_cells
            closed.add(current)

            r, c = current
            for dr, dc, step_cost in self._moves:
                nr, nc = r + dr, c + dc
                neighbor = (nr, nc)
                if neighbor in closed or not self._grid.is_free(neighbor):
                    continue
                # Prevent corner-cutting through diagonal gaps between inflated obstacles.
                if dr != 0 and dc != 0:
                    if not (self._grid.is_free((r + dr, c)) and self._grid.is_free((r, c + dc))):
                        continue

                tentative_g = current_g + step_cost
                if tentative_g < g_score.get(neighbor, math.inf):
                    g_score[neighbor] = tentative_g
                    came_from[neighbor] = current
                    f_score = tentative_g + _octile_heuristic(neighbor, goal_rc)
                    heapq.heappush(open_heap, (f_score, tentative_g, neighbor))

        return None

    def replan_from(
        self,
        current_pos: np.ndarray | Sequence[float],
        goal_pos: np.ndarray | Sequence[float],
    ) -> GlobalPath:
        """Compute an obstacle-free smoothed 2D route from ``current_pos`` to ``goal_pos``.

        Returns a ``GlobalPath`` with ``success=False, status='no path'`` when no
        feasible path exists rather than raising.
        """
        with timed("planner", registry=self._timing_registry):
            start_xy = np.asarray(current_pos, dtype=np.float64).ravel()[0:2]
            goal_xy = np.asarray(goal_pos, dtype=np.float64).ravel()[0:2]

            start_rc, start_world, snapped_start = self._resolve_endpoint(start_xy, "start")
            goal_rc, goal_world, snapped_goal = self._resolve_endpoint(goal_xy, "goal")

            if start_rc is None or goal_rc is None:
                return GlobalPath(
                    waypoints_xy_m=np.empty((0, 2), dtype=np.float64),
                    raw_waypoints_xy_m=np.empty((0, 2), dtype=np.float64),
                    total_length_m=0.0,
                    success=False,
                    status="no path",
                    snapped_start=snapped_start,
                    snapped_goal=snapped_goal,
                )

            cells = self._run_astar_cells(start_rc, goal_rc)
            if cells is None:
                _LOGGER.warning(
                    "A* found no path from %s to %s",
                    np.round(start_world, 3).tolist(),
                    np.round(goal_world, 3).tolist(),
                )
                return GlobalPath(
                    waypoints_xy_m=np.empty((0, 2), dtype=np.float64),
                    raw_waypoints_xy_m=np.empty((0, 2), dtype=np.float64),
                    total_length_m=0.0,
                    success=False,
                    status="no path",
                    snapped_start=snapped_start,
                    snapped_goal=snapped_goal,
                )

            raw_pts = np.vstack([self._grid.grid_to_world(rc) for rc in cells])
            # Preserve exact world endpoints if the endpoints themselves are free.
            raw_pts[0] = start_world
            raw_pts[-1] = goal_world

            shortcut = _shortcut_los(self._grid, raw_pts)
            rounded = _chaikin_smooth_safe(self._grid, shortcut)
            smoothed = _resample_polyline(rounded, self._cfg.waypoint_spacing_m)

            # Final invariant guard: if resampling stepped onto an inflated corner, fall back.
            if not all(self._grid.is_world_free(pt) for pt in smoothed):
                smoothed = _resample_polyline(shortcut, self._cfg.waypoint_spacing_m)

            return GlobalPath(
                waypoints_xy_m=smoothed,
                raw_waypoints_xy_m=raw_pts,
                total_length_m=_path_length(smoothed),
                success=True,
                status="ok",
                snapped_start=snapped_start,
                snapped_goal=snapped_goal,
            )
