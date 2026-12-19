"""2D occupancy grid representation and morphological obstacle inflation."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy import ndimage

from etip.config.settings import DroneConfig, Tier1Config


class OccupancyGrid2D:
    """Discretized 2D occupancy map with Euclidean inflation via ``scipy.ndimage``.

    In ``grid`` and ``raw_grid``, ``True`` marks occupied/inflated cells and
    ``False`` marks free space.
    """

    def __init__(
        self,
        origin_xy_m: tuple[float, float],
        resolution_m: float,
        grid: np.ndarray,
        raw_grid: np.ndarray | None = None,
        inflation_radius_m: float = 0.0,
    ) -> None:
        """Initialize a 2D boolean occupancy grid."""
        self.origin_xy_m = (float(origin_xy_m[0]), float(origin_xy_m[1]))
        self.resolution_m = float(resolution_m)
        self.grid = np.asarray(grid, dtype=bool)
        self.raw_grid = (
            self.grid.copy() if raw_grid is None else np.asarray(raw_grid, dtype=bool)
        )
        self.inflation_radius_m = float(inflation_radius_m)

    @property
    def shape(self) -> tuple[int, int]:
        """Return ``(n_rows, n_cols)`` corresponding to ``(y, x)`` grid dimensions."""
        return (int(self.grid.shape[0]), int(self.grid.shape[1]))

    @classmethod
    def from_bounds_and_boxes(
        cls,
        bounds_xy_m: tuple[float, float, float, float],
        boxes_xy: Sequence[tuple[float, float, float, float]],
        cfg: Tier1Config,
        drone_cfg: DroneConfig | None = None,
    ) -> "OccupancyGrid2D":
        """Build an inflated 2D occupancy grid from world bounds and static footprints.

        Inflation radius equals ``max(cfg.inflation_radius_m, drone_radius + safety_margin) + extra_inflation_m``
        when ``drone_cfg`` is provided, or ``cfg.inflation_radius_m + cfg.extra_inflation_m``
        otherwise. Uses ``scipy.ndimage.distance_transform_edt`` for exact Euclidean
        inflation.
        """
        x_min, y_min, x_max, y_max = (float(v) for v in bounds_xy_m)
        res = cfg.grid_resolution_m
        n_cols = max(1, int(math.ceil((x_max - x_min) / res)))
        n_rows = max(1, int(math.ceil((y_max - y_min) / res)))

        raw_grid = np.zeros((n_rows, n_cols), dtype=bool)
        for bx_min, by_min, bx_max, by_max in boxes_xy:
            c0 = max(0, int(math.floor((bx_min - x_min) / res)))
            c1 = min(n_cols - 1, int(math.floor((bx_max - x_min) / res)))
            r0 = max(0, int(math.floor((by_min - y_min) / res)))
            r1 = min(n_rows - 1, int(math.floor((by_max - y_min) / res)))
            if c1 >= c0 and r1 >= r0:
                raw_grid[r0 : r1 + 1, c0 : c1 + 1] = True

        base_margin = (
            max(cfg.inflation_radius_m, drone_cfg.collision_threshold_m)
            if drone_cfg is not None
            else cfg.inflation_radius_m
        )
        total_inflation_m = base_margin + cfg.extra_inflation_m

        if total_inflation_m > 0.0 and np.any(raw_grid):
            dist_to_occ_cells = ndimage.distance_transform_edt(~raw_grid)
            inflated_grid = (dist_to_occ_cells * res) <= (total_inflation_m + 1e-9)
        else:
            inflated_grid = raw_grid.copy()

        return cls(
            origin_xy_m=(x_min, y_min),
            resolution_m=res,
            grid=inflated_grid,
            raw_grid=raw_grid,
            inflation_radius_m=total_inflation_m,
        )

    def in_bounds(self, cell_rc: tuple[int, int]) -> bool:
        """Return True if ``(row, col)`` lies inside the grid."""
        r, c = cell_rc
        n_rows, n_cols = self.shape
        return 0 <= r < n_rows and 0 <= c < n_cols

    def world_to_grid(self, pos_xy_m: np.ndarray | Sequence[float]) -> tuple[int, int]:
        """Convert world ``(x, y)`` meters into integer ``(row, col)`` grid indices."""
        x = float(pos_xy_m[0])
        y = float(pos_xy_m[1])
        col = int(math.floor((x - self.origin_xy_m[0]) / self.resolution_m))
        row = int(math.floor((y - self.origin_xy_m[1]) / self.resolution_m))
        return (row, col)

    def grid_to_world(self, cell_rc: tuple[int, int]) -> np.ndarray:
        """Convert ``(row, col)`` grid cell center back to world ``(x, y)`` meters."""
        row, col = cell_rc
        x = self.origin_xy_m[0] + (col + 0.5) * self.resolution_m
        y = self.origin_xy_m[1] + (row + 0.5) * self.resolution_m
        return np.array([x, y], dtype=np.float64)

    def is_free(self, cell_rc: tuple[int, int]) -> bool:
        """Return True if the cell lies inside bounds and is outside inflated obstacles."""
        if not self.in_bounds(cell_rc):
            return False
        r, c = cell_rc
        return not bool(self.grid[r, c])

    def is_world_free(self, pos_xy_m: np.ndarray | Sequence[float]) -> bool:
        """Return True if world ``(x, y)`` falls inside bounds and outside inflated cells."""
        return self.is_free(self.world_to_grid(pos_xy_m))

    def nearest_free_cell(self, cell_rc: tuple[int, int]) -> tuple[int, int] | None:
        """Find the closest free cell in Euclidean distance, or None if grid is full."""
        free_coords = np.argwhere(~self.grid)
        if free_coords.size == 0:
            return None
        n_rows, n_cols = self.shape
        clamped_r = min(max(cell_rc[0], 0), n_rows - 1)
        clamped_c = min(max(cell_rc[1], 0), n_cols - 1)
        if not self.grid[clamped_r, clamped_c]:
            return (clamped_r, clamped_c)

        deltas = free_coords - np.array([[clamped_r, clamped_c]], dtype=np.int64)
        sq_dists = np.sum(deltas * deltas, axis=1)
        best_idx = int(np.argmin(sq_dists))
        best_rc = free_coords[best_idx]
        return (int(best_rc[0]), int(best_rc[1]))
