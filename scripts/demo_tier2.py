"""Standalone demo plotting Tier 2 TEB-lite bands for static and moving obstacles."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.patches import Circle, Rectangle

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from etip.config.settings import load_config
from etip.sensing.sense_teb import ObstacleDetection, predict
from etip.tier2.teb import TebLocalPlanner
from etip.utils.logging_config import configure_logging_from_config, get_logger
from etip.utils.timing import TimingRegistry


def run_tier2_demo(output_path: Path) -> Path:
    """Solve static and dynamic TEB cases, report mean/p99 latency, and plot results."""
    cfg = load_config()
    configure_logging_from_config(cfg.logging, log_file="demo_tier2.log")
    logger = get_logger("scripts.demo_tier2")

    reg = TimingRegistry()
    planner = TebLocalPlanner(
        tier2_cfg=cfg.tier2,
        drone_cfg=cfg.drone,
        flight_altitude_m=cfg.sim.flight_altitude_m,
        timing_registry=reg,
        predict_fn=predict,
    )

    global_route = np.column_stack([np.linspace(0.0, 6.0, 25), np.zeros(25)])
    start_xy = np.array([0.0, 0.0], dtype=np.float64)
    subgoal_xy, _ = planner.select_lookahead_goal(start_xy, global_route)
    corridor_walls = (
        (-0.5, 2.08, 6.5, 2.32),
        (-0.5, -2.32, 6.5, -2.08),
    )

    # Case 1: Static pillar directly obstructing the straight global route.
    static_pillar = (
        ObstacleDetection(
            obstacle_id=1,
            position_m=np.array([2.0, 0.05, cfg.sim.flight_altitude_m]),
            velocity_mps=np.zeros(3),
            radius_m=0.30,
            is_static=True,
        ),
    )
    traj_static = planner.plan(
        current_xy_m=start_xy,
        current_vel_xy_mps=np.zeros(2),
        subgoal_xy_m=subgoal_xy,
        obstacles=static_pillar,
        reference_waypoints_xy_m=global_route,
        static_footprints_xy=corridor_walls,
    )

    # Case 2: Dynamic obstacle crossing the route on a collision course around t=0.8s..1.1s.
    dyn_obs = (
        ObstacleDetection(
            obstacle_id=2,
            position_m=np.array([2.2, -1.6, cfg.sim.flight_altitude_m]),
            velocity_mps=np.array([0.0, 1.8, 0.0]),
            radius_m=0.20,
            is_static=False,
        ),
    )
    rollout = predict(dyn_obs, horizon=cfg.tier2.horizon_steps, dt=cfg.tier2.dt_s)
    traj_dyn = planner.plan(
        current_xy_m=start_xy,
        current_vel_xy_mps=np.zeros(2),
        subgoal_xy_m=subgoal_xy,
        obstacles=dyn_obs,
        reference_waypoints_xy_m=global_route,
        static_footprints_xy=corridor_walls,
        predicted_rollout=rollout,
    )

    # Timing benchmark across 30 solves for N and D from config.
    for _ in range(30):
        planner.plan(
            current_xy_m=start_xy,
            current_vel_xy_mps=np.zeros(2),
            subgoal_xy_m=subgoal_xy,
            obstacles=dyn_obs,
            reference_waypoints_xy_m=global_route,
            static_footprints_xy=corridor_walls,
            predicted_rollout=rollout,
        )

    stats = planner.latency_summary_ms()
    msg = (
        f"TEB-lite (N={cfg.tier2.horizon_steps}, D={cfg.tier2.lookahead_m:.1f}m): "
        f"static(feasible={traj_static.feasible}, clr={traj_static.min_clearance_m:.2f}m, "
        f"vmax={traj_static.max_speed_mps:.2f}m/s), "
        f"dynamic(feasible={traj_dyn.feasible}, clr={traj_dyn.min_clearance_m:.2f}m, "
        f"vmax={traj_dyn.max_speed_mps:.2f}m/s) | "
        f"solve mean={stats['mean_ms']:.2f}ms p99={stats['p99_ms']:.2f}ms (budget=50.0ms)"
    )
    print(msg)
    logger.info(msg)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, sharey=True)

    for ax, title, traj in (
        (ax1, "Static Pillar Avoidance", traj_static),
        (ax2, "Moving Obstacle Crossing Route", traj_dyn),
    ):
        for x0, y0, x1, y1 in corridor_walls:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#404040", alpha=0.85))
        ax.plot(
            global_route[:, 0],
            global_route[:, 1],
            linestyle="--",
            color="#1f77b4",
            linewidth=1.5,
            label="Global A* route",
        )
        ax.plot(
            traj.positions_xy_m[:, 0],
            traj.positions_xy_m[:, 1],
            color="#2ca02c",
            linewidth=2.4,
            marker="o",
            markersize=4.5,
            label=f"TEB band (feasible={traj.feasible}, T={traj.total_duration_s:.2f}s)",
        )
        ax.scatter([subgoal_xy[0]], [subgoal_xy[1]], c="gold", edgecolors="black", marker="*", s=120, zorder=5, label="Lookahead D")
        ax.set_ylabel("y (m)")
        ax.set_title(title)
        ax.grid(True, alpha=0.25)

    # Static obstacle patch
    ax1.add_patch(
        Circle(
            (static_pillar[0].position_m[0], static_pillar[0].position_m[1]),
            static_pillar[0].radius_m,
            color="#d95f02",
            alpha=0.85,
            label="Static pillar",
        )
    )
    ax1.add_patch(
        Circle(
            (static_pillar[0].position_m[0], static_pillar[0].position_m[1]),
            static_pillar[0].radius_m + cfg.drone.collision_threshold_m,
            fill=False,
            linestyle=":",
            edgecolor="#d95f02",
            label="Inflated safety radius",
        )
    )
    ax1.legend(loc="upper right", fontsize=8)

    # Dynamic obstacle trajectory along predicted rollout
    dyn_p0 = dyn_obs[0].position_m[0:2]
    dyn_v = dyn_obs[0].velocity_mps[0:2]
    dyn_ts = traj_dyn.timestamps_s
    dyn_xy = dyn_p0[None, :] + dyn_ts[:, None] * dyn_v[None, :]
    ax2.plot(dyn_xy[:, 0], dyn_xy[:, 1], color="#d95f02", linestyle="-.", linewidth=1.6, label="Obstacle trajectory")
    for k in (0, len(dyn_ts) // 2, len(dyn_ts) - 1):
        ax2.add_patch(
            Circle(
                (dyn_xy[k, 0], dyn_xy[k, 1]),
                dyn_obs[0].radius_m,
                color="#d95f02",
                alpha=0.35 + 0.25 * (k > 0),
            )
        )
    ax2.legend(loc="upper right", fontsize=8)
    ax2.set_xlabel("x (m)")
    ax2.set_xlim(-0.3, 5.2)
    ax2.set_ylim(-2.4, 2.4)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved Tier 2 TEB demo plot to {output_path}")
    return output_path


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Tier 2 TEB demo."""
    parser = argparse.ArgumentParser(description="Plot Tier 2 TEB bands for static and dynamic obstacles.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/tier2/teb_demo.png"),
        help="Output PNG path.",
    )
    args = parser.parse_args(argv)
    run_tier2_demo(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
