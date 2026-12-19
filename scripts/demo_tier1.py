"""Standalone demo plotting Tier 1 occupancy grid, raw A* route, and smoothed path."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from etip.config.settings import load_config
from etip.sim.scenarios import build_scenario
from etip.tier1.astar import AStarPlanner
from etip.tier1.occupancy import OccupancyGrid2D
from etip.utils.logging_config import configure_logging_from_config, get_logger
from etip.utils.timing import TimingRegistry


def run_tier1_demo(scenario_name: str, output_path: Path) -> Path:
    """Build occupancy grid, run A* + replan_from, and save the map plot."""
    cfg = load_config()
    configure_logging_from_config(cfg.logging, log_file="demo_tier1.log")
    logger = get_logger("scripts.demo_tier1")

    spec = build_scenario(scenario_name, speed_mps=5.0, seed=0, cfg=cfg)
    grid = OccupancyGrid2D.from_bounds_and_boxes(
        bounds_xy_m=spec.bounds_xy_m,
        boxes_xy=spec.static_footprints_xy,
        cfg=cfg.tier1,
        drone_cfg=cfg.drone,
    )
    registry = TimingRegistry()
    planner = AStarPlanner(grid, cfg.tier1, timing_registry=registry)

    main_path = planner.replan_from(spec.start_pos_m, spec.goal_pos_m)
    off_route_pos = np.array([4.2, -1.25], dtype=np.float64)
    replan_path = planner.replan_from(off_route_pos, spec.goal_pos_m)

    if not main_path.success or not replan_path.success:
        raise RuntimeError(f"Expected valid Tier 1 paths, got main={main_path.status}, replan={replan_path.status}")

    logger.info(
        "Tier 1 demo (%s): grid=%s inflation=%.2fm main_len=%.2fm (%d wps) "
        "replan_len=%.2fm planner_cpu=%.3fms",
        scenario_name,
        grid.shape,
        grid.inflation_radius_m,
        main_path.total_length_m,
        len(main_path.waypoints_xy_m),
        replan_path.total_length_m,
        registry.total_s("planner") * 1000.0,
    )

    x0, y0 = grid.origin_xy_m
    n_rows, n_cols = grid.shape
    extent = [x0, x0 + n_cols * grid.resolution_m, y0, y0 + n_rows * grid.resolution_m]

    # Encode 0=free, 1=inflated margin, 2=static obstacle
    vis_map = np.zeros(grid.shape, dtype=np.int32)
    vis_map[grid.grid] = 1
    vis_map[grid.raw_grid] = 2

    cmap = matplotlib.colors.ListedColormap(["#ffffff", "#f4b183", "#404040"])
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.imshow(vis_map, origin="lower", extent=extent, cmap=cmap, vmin=0, vmax=2, aspect="equal")

    ax.plot(
        main_path.raw_waypoints_xy_m[:, 0],
        main_path.raw_waypoints_xy_m[:, 1],
        linestyle="--",
        color="#1f77b4",
        linewidth=1.5,
        label="Raw 8-connected A*",
    )
    ax.plot(
        main_path.waypoints_xy_m[:, 0],
        main_path.waypoints_xy_m[:, 1],
        color="#2ca02c",
        linewidth=2.4,
        marker="o",
        markersize=3.0,
        label="Smoothed global route",
    )
    ax.plot(
        replan_path.waypoints_xy_m[:, 0],
        replan_path.waypoints_xy_m[:, 1],
        color="#9467bd",
        linewidth=1.8,
        linestyle="-.",
        label="replan_from([4.2, -1.25])",
    )
    ax.scatter([spec.start_pos_m[0]], [spec.start_pos_m[1]], c="lime", edgecolors="black", s=80, zorder=5, label="Start")
    ax.scatter([spec.goal_pos_m[0]], [spec.goal_pos_m[1]], c="gold", edgecolors="black", marker="*", s=140, zorder=5, label="Goal")

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(
        f"Tier 1 Occupancy Grid & A* Global Route ({scenario_name}, "
        f"res={grid.resolution_m:.2f}m, inflation={grid.inflation_radius_m:.2f}m)"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved Tier 1 route plot to {output_path}")
    return output_path


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for the Tier 1 occupancy + A* demo."""
    parser = argparse.ArgumentParser(description="Plot Tier 1 occupancy grid and A* routes.")
    parser.add_argument(
        "--scenario",
        default="static_corridor",
        choices=["static_corridor", "cluttered_slalom"],
        help="Static scenario layout to visualize.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/tier1/static_corridor_astar.png"),
        help="Output PNG path.",
    )
    args = parser.parse_args(argv)
    run_tier1_demo(args.scenario, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
