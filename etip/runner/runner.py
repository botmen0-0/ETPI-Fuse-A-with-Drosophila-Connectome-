"""Episode runner wiring sim, sensing, tier1, tier2, tier3, scheduler, and eval."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import pybullet as p

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from etip.config.settings import EtipConfig, load_config
from etip.eval.metrics import TrialMetricsRecord, compute_path_recovery_rmse
from etip.runner.modes import (
    BaseNavigationMode,
    ExecutionMode,
    ModeStepOutput,
    create_navigation_mode,
    get_mode_flags,
)
from etip.scheduler.latency import LatencyModel
from etip.scheduler.yolo_scheduler import (
    YoloDetection,
    YoloScheduler,
    annotate_detections,
)
from etip.sensing.sense_teb import TrueObstacleState
from etip.sim.collision import CollisionMonitor
from etip.sim.env import EtipSimEnv
from etip.sim.scenarios import ScenarioSpec, build_scenario, spawn_scenario
from etip.tier1.astar import AStarPlanner
from etip.tier1.occupancy import OccupancyGrid2D
from etip.tier3.dodge import FalseTriggerRecord
from etip.utils.logging_config import configure_logging_from_config, get_logger
from etip.utils.seeding import derive_trial_rngs
from etip.utils.timing import TimingRegistry

_LOGGER = get_logger("runner.runner")


@dataclass(frozen=True)
class DodgeEventRecord:
    """Recorded Tier 3 dodge trigger event during an episode."""

    sim_time_s: float
    direction: str | None
    escalated: bool
    override_target_m: tuple[float, float, float] | None


@dataclass(frozen=True)
class TrialResult:
    """Complete outcome of one simulated trial for a (mode, scenario, speed, seed)."""

    mode: str
    scenario: str
    speed_mps: float
    seed: int
    trial_seed: int
    success: bool
    collided: bool
    collision_time: float | None
    collision_obstacle_id: int | None
    min_clearance_m: float
    dodge_events: tuple[DodgeEventRecord, ...]
    false_triggers: tuple[FalseTriggerRecord, ...]
    wake_up_count: int
    wake_timestamps_s: tuple[float, ...]
    dodge_timestamps_s: tuple[float, ...]
    planner_cpu_s: float
    reflex_cpu_s: float
    cpu_percent: float
    flight_sim_seconds: float
    wall_seconds: float
    rtf: float
    yolo_counters: dict[str, int | float]
    trajectory_log: tuple[tuple[float, float, float, float], ...]
    trajectory_xy_m: tuple[tuple[float, float], ...]
    pre_dodge_reference: tuple[tuple[float, float], ...]
    per_module_cpu_s: dict[str, float]
    metrics: TrialMetricsRecord
    z_profile_cpu_s: float = 0.0


def _draw_demo_side_window(
    spec: ScenarioSpec,
    global_path_xy: np.ndarray,
    traj_xy: list[tuple[float, float]],
    mode_name: str,
    m_out: ModeStepOutput,
    dodge_count: int,
    latest_dets: Sequence[YoloDetection],
    latest_down_frame: np.ndarray | None,
    sim_time_s: float,
    wake_latch_active: bool = False,
    dodge_latch_active: bool = False,
) -> None:
    """Render live 2D map, mode state, dodge markers, and YOLO labels in an OpenCV window."""
    panel = np.full((520, 680, 3), 245, dtype=np.uint8)
    x_min, y_min, x_max, y_max = spec.bounds_xy_m
    map_w, map_h = 640, 230
    ox, oy = 20, 20

    def to_px(xy: Sequence[float]) -> tuple[int, int]:
        px = ox + int((float(xy[0]) - x_min) / max(1e-6, x_max - x_min) * map_w)
        py = oy + map_h - int((float(xy[1]) - y_min) / max(1e-6, y_max - y_min) * map_h)
        return (px, py)

    cv2.rectangle(panel, (ox, oy), (ox + map_w, oy + map_h), (200, 200, 200), 1)
    for bx0, by0, bx1, by1 in spec.static_footprints_xy:
        p0 = to_px((bx0, by1))
        p1 = to_px((bx1, by0))
        cv2.rectangle(panel, p0, p1, (80, 80, 80), -1)

    if len(global_path_xy) == 0:
        cv2.putText(
            panel,
            "No 2D A* path (2D blocked - pass --enable-2-5d for vertical_corridor)",
            (ox + 12, oy + 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 80, 200),
            1,
            cv2.LINE_AA,
        )

    for i in range(len(global_path_xy) - 1):
        cv2.line(panel, to_px(global_path_xy[i]), to_px(global_path_xy[i + 1]), (200, 140, 40), 1)
    for i in range(max(0, len(traj_xy) - 1)):
        cv2.line(panel, to_px(traj_xy[i]), to_px(traj_xy[i + 1]), (30, 170, 30), 2)
    if traj_xy:
        cv2.circle(panel, to_px(traj_xy[-1]), 5, (0, 0, 220), -1)

    status_y = 275
    is_dodge_display = bool(m_out.dodge_active or dodge_latch_active)
    is_active_display = bool((not m_out.is_sleeping) or m_out.teb_ran or wake_latch_active)
    if is_dodge_display:
        state_label = "DODGE"
        badge_bg = (0, 60, 225)
        badge_fg = (255, 255, 255)
    elif is_active_display:
        state_label = "ACTIVE (TEB)"
        badge_bg = (35, 160, 45)
        badge_fg = (255, 255, 255)
    else:
        state_label = "SLEEP"
        badge_bg = (220, 225, 230)
        badge_fg = (40, 40, 40)

    cv2.putText(
        panel,
        f"Mode: {mode_name.upper()} | t={sim_time_s:.2f}s",
        (20, status_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )
    badge_x0, badge_y0 = 330, status_y - 19
    badge_text = f"State: {state_label}"
    (tw, _), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(panel, (badge_x0, badge_y0), (badge_x0 + tw + 16, status_y + 7), badge_bg, -1)
    cv2.putText(
        panel,
        badge_text,
        (badge_x0 + 8, status_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        badge_fg,
        2 if (is_dodge_display or is_active_display) else 1,
        cv2.LINE_AA,
    )

    lines = [
        f"Sleep left est: {m_out.expected_remaining_sleep_s:.2f}s | Dodges: {dodge_count}",
        f"Latest YOLO labels: {', '.join(f'{d.class_name}({d.confidence:.2f})' for d in latest_dets[:4]) or 'none'}",
    ]
    for idx, line in enumerate(lines, start=1):
        cv2.putText(
            panel,
            line,
            (20, status_y + idx * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )

    if latest_down_frame is not None:
        ann = annotate_detections(latest_down_frame, latest_dets)
        thumb = cv2.resize(cv2.cvtColor(ann, cv2.COLOR_RGB2BGR), (240, 180))
        panel[330:510, 20:260] = thumb

    cv2.imshow("ETIP Telemetry", panel)
    cv2.waitKey(1)


def _extract_pre_dodge_reference(
    nav_mode: BaseNavigationMode,
    global_path_xy: np.ndarray,
) -> tuple[tuple[float, float], ...]:
    """Return pre-dodge trajectory combined with downstream global route tail for first dodge."""
    sm = nav_mode.state_machine
    if sm is not None and sm.pre_dodge_records:
        pts = sm.pre_dodge_records[0].combined_reference_xy_m
        return tuple((float(p[0]), float(p[1])) for p in pts)
    return tuple((float(p[0]), float(p[1])) for p in global_path_xy)


def run_trial(
    mode: ExecutionMode | str,
    speed: float,
    seed: int,
    config: EtipConfig,
    scenario_name: str = "dynamic_crossing",
    yolo_model_fn: Callable[[np.ndarray], Sequence[YoloDetection]] | None = None,
    demo: bool = False,
    stop_on_collision: bool = True,
    experiment_group: str = "main",
) -> TrialResult:
    """Execute one deterministic single-threaded CF2X navigation trial."""
    resolved_mode = ExecutionMode(mode)
    mode_flags = get_mode_flags(resolved_mode)
    effective_cfg = (
        replace(config, sim=replace(config.sim, gui=True)) if demo else config
    )

    streams = derive_trial_rngs(effective_cfg.experiment.master_seed, seed, float(speed))
    reg = TimingRegistry()

    # Pre-build Tier 1 reference path on static map so dynamic threats aim along the planned path.
    base_spec = build_scenario(
        scenario_type=scenario_name,
        speed_mps=float(speed),
        seed=seed,
        cfg=effective_cfg,
    )
    occ_grid = OccupancyGrid2D.from_bounds_and_boxes(
        bounds_xy_m=base_spec.bounds_xy_m,
        boxes_xy=base_spec.static_footprints_xy,
        cfg=effective_cfg.tier1,
        drone_cfg=effective_cfg.drone,
    )
    pre_astar = AStarPlanner(occ_grid, effective_cfg.tier1)
    pre_path = pre_astar.replan_from(base_spec.start_pos_m, base_spec.goal_pos_m)
    planned_wps = pre_path.waypoints_xy_m if pre_path.success else None
    nominal_drone_speed = min(1.8, effective_cfg.drone.max_speed_mps)

    spec = build_scenario(
        scenario_type=scenario_name,
        speed_mps=float(speed),
        seed=seed,
        cfg=effective_cfg,
        planned_waypoints_xy=planned_wps,
        nominal_drone_speed_mps=nominal_drone_speed,
    )

    nav_mode = create_navigation_mode(
        mode=resolved_mode,
        cfg=effective_cfg,
        scenario_spec=spec,
        sensor_noise_rng=streams.sensor_noise,
        timing_registry=reg,
    )

    yolo_sched = YoloScheduler(
        cfg=effective_cfg.yolo,
        latency_model=LatencyModel(effective_cfg.yolo),
        timing_registry=reg,
        model_fn=yolo_model_fn,
    )
    yolo_sched.reset()

    collision_monitor = CollisionMonitor(effective_cfg.drone)
    max_steps = int(round(effective_cfg.sim.max_flight_time_s * effective_cfg.sim.physics_hz))
    threat_windows = tuple(
        (
            sph.launch_time_s,
            sph.launch_time_s + effective_cfg.scenario.warning_distance_m / float(speed),
        )
        for sph in spec.dynamic_spheres
    )

    trajectory_log: list[tuple[float, float, float, float]] = []
    trajectory_xy: list[tuple[float, float]] = []
    dodge_events: list[DodgeEventRecord] = []
    latest_dets: tuple[YoloDetection, ...] = ()
    latest_down_frame: np.ndarray | None = None
    goal_reached = False

    wall_start_ns = time.perf_counter_ns()
    with EtipSimEnv(effective_cfg) as env:
        state = env.reset(
            seed=streams.trial_seed,
            initial_xyz=spec.start_pos_m,
        )
        world = spawn_scenario(env.client_id, spec)
        yolo_sched.warmup(env.get_downward_frame())
        wall_start_ns = time.perf_counter_ns()
        nav_mode.reset()
        if effective_cfg.sim.gui:
            p.resetDebugVisualizerCamera(
                cameraDistance=2.2,
                cameraYaw=-90.0,
                cameraPitch=-25.0,
                cameraTargetPosition=state.position_m.tolist(),
                physicsClientId=env.client_id,
            )

        trajectory_log.append(
            (
                state.sim_time_s,
                float(state.position_m[0]),
                float(state.position_m[1]),
                float(state.position_m[2]),
            )
        )
        trajectory_xy.append((float(state.position_m[0]), float(state.position_m[1])))

        _demo_latch_s = 0.45
        wake_latch_until_s = -1.0
        dodge_latch_until_s = -1.0

        prev_planner_s = reg.total_s("planner") + reg.total_s("z_profile")
        m_out = nav_mode.plan_step(state, env.sim_time, dynamic_threat_active=False)
        yolo_sched.record_planner_cpu(
            env.sim_time,
            (reg.total_s("planner") + reg.total_s("z_profile")) - prev_planner_s,
        )
        if demo and (m_out.teb_ran or m_out.wake_reason is not None):
            wake_latch_until_s = state.sim_time_s + _demo_latch_s

        for step_idx in range(max_steps):
            prev_pos = state.position_m.copy()
            state = env.step(m_out.target_cmd)
            world.step(state.sim_time_s)
            if effective_cfg.sim.gui and step_idx % 6 == 0:
                p.resetDebugVisualizerCamera(
                    cameraDistance=2.2,
                    cameraYaw=-90.0,
                    cameraPitch=-25.0,
                    cameraTargetPosition=state.position_m.tolist(),
                    physicsClientId=env.client_id,
                )

            trajectory_log.append(
                (
                    state.sim_time_s,
                    float(state.position_m[0]),
                    float(state.position_m[1]),
                    float(state.position_m[2]),
                )
            )
            trajectory_xy.append((float(state.position_m[0]), float(state.position_m[1])))

            if demo and step_idx % 8 == 0:
                p.addUserDebugLine(
                    prev_pos.tolist(),
                    state.position_m.tolist(),
                    [0.1, 0.85, 0.2],
                    lineWidth=2.0,
                    physicsClientId=env.client_id,
                )

            col_ev = collision_monitor.update(
                client_id=env.client_id,
                drone_body_id=env.drone_id,
                obstacle_ids=world.active_obstacle_ids(state.sim_time_s),
                sim_time_s=state.sim_time_s,
            )

            dist_to_goal = float(np.linalg.norm(state.position_m[0:2] - spec.goal_pos_m[0:2]))
            if dist_to_goal <= effective_cfg.tier2.goal_tolerance_m:
                goal_reached = True
                break
            if stop_on_collision and col_ev.occurred:
                break

            fwd_gray: np.ndarray | None = None
            if env.is_forward_frame_tick and (
                mode_flags.tier3_enabled
                or demo
                or effective_cfg.sim.always_render_forward_camera
            ):
                rendered_fwd = env.get_forward_frame()
                # Preserve channel separation: drop rendered frames in baseline/ablation.
                fwd_gray = rendered_fwd if mode_flags.tier3_enabled else None
            dyn_truth = tuple(
                TrueObstacleState(
                    obstacle_id=100 + idx,
                    position_m=pos_3d,
                    velocity_mps=vel_3d,
                    radius_m=rad,
                    is_static=False,
                )
                for idx, (pos_3d, vel_3d, rad) in enumerate(
                    world.true_dynamic_obstacles(state.sim_time_s)
                )
            )
            threat_active = any(t0 <= state.sim_time_s <= t1 for t0, t1 in threat_windows)

            prev_planner_s = reg.total_s("planner") + reg.total_s("z_profile")
            m_out = nav_mode.plan_step(
                state=state,
                sim_time_s=state.sim_time_s,
                true_dynamic_obstacles=dyn_truth,
                forward_gray=fwd_gray,
                dynamic_threat_active=threat_active,
            )
            yolo_sched.record_planner_cpu(
                state.sim_time_s,
                (reg.total_s("planner") + reg.total_s("z_profile")) - prev_planner_s,
            )
            if demo:
                if m_out.dodge_triggered or m_out.dodge_active:
                    dodge_latch_until_s = max(
                        dodge_latch_until_s, state.sim_time_s + _demo_latch_s
                    )
                if m_out.teb_ran or m_out.wake_reason is not None:
                    wake_latch_until_s = max(
                        wake_latch_until_s, state.sim_time_s + _demo_latch_s
                    )

            if m_out.dodge_triggered:
                last_cmd = m_out.dodge_cmd
                ovr = (
                    (
                        float(last_cmd.override_target_m[0]),
                        float(last_cmd.override_target_m[1]),
                        float(last_cmd.override_target_m[2]),
                    )
                    if last_cmd is not None and last_cmd.override_target_m is not None
                    else None
                )
                dodge_events.append(
                    DodgeEventRecord(
                        sim_time_s=state.sim_time_s,
                        direction=None if last_cmd is None else last_cmd.dodge_direction,
                        escalated=bool(
                            last_cmd is not None and last_cmd.escalated_during_cooldown
                        ),
                        override_target_m=ovr,
                    )
                )

            def _capture_downward() -> np.ndarray:
                nonlocal latest_down_frame
                latest_down_frame = env.get_downward_frame()
                return latest_down_frame

            y_res = yolo_sched.step(
                sim_time_s=state.sim_time_s,
                rgb_frame_or_fn=_capture_downward,
                latency_rng=streams.yolo_latency,
                opportunistic=mode_flags.opportunistic_yolo,
                is_sleeping=m_out.is_sleeping,
                expected_remaining_sleep_s=m_out.expected_remaining_sleep_s,
                dodge_active=m_out.dodge_active,
                dodge_triggered=m_out.dodge_triggered,
                wake_reason=None if m_out.wake_reason is None else m_out.wake_reason.value,
            )
            if y_res.completed:
                latest_dets = y_res.detections

            if demo and step_idx % 8 == 0:
                _draw_demo_side_window(
                    spec=spec,
                    global_path_xy=nav_mode.global_path.waypoints_xy_m,
                    traj_xy=trajectory_xy,
                    mode_name=resolved_mode.value,
                    m_out=m_out,
                    dodge_count=len(dodge_events),
                    latest_dets=latest_dets,
                    latest_down_frame=latest_down_frame,
                    sim_time_s=state.sim_time_s,
                    wake_latch_active=(state.sim_time_s <= wake_latch_until_s),
                    dodge_latch_active=(state.sim_time_s <= dodge_latch_until_s),
                )

        flight_sim_s = max(env.sim_time, 1e-9)

    if demo:
        cv2.destroyAllWindows()

    wall_seconds = (time.perf_counter_ns() - wall_start_ns) / 1_000_000_000.0
    rtf = flight_sim_s / wall_seconds if wall_seconds > 0.0 else 0.0
    per_module_cpu = reg.report_seconds()
    planner_cpu_s = per_module_cpu["planner"]
    z_profile_cpu_s = per_module_cpu["z_profile"]
    reflex_cpu_s = per_module_cpu["reflex"]
    cpu_pct = reg.cpu_percent(flight_sim_s)
    yolo_stats = yolo_sched.stats(flight_sim_s=flight_sim_s, wall_time_s=wall_seconds)

    false_triggers = nav_mode.false_triggers
    first_col = collision_monitor.first_collision
    collided = collision_monitor.collided
    success = goal_reached and not collided
    pre_dodge_ref = _extract_pre_dodge_reference(
        nav_mode, nav_mode.global_path.waypoints_xy_m
    )
    recovery_rmse = compute_path_recovery_rmse(
        trajectory_log=trajectory_log,
        pre_dodge_reference=pre_dodge_ref,
        dodge_timestamps_s=nav_mode.dodge_timestamps_s,
        recovery_epsilon_m=effective_cfg.experiment.recovery_epsilon_m,
        max_recovery_window_s=effective_cfg.experiment.recovery_window_s,
    )

    metrics = TrialMetricsRecord(
        mode=resolved_mode.value,
        scenario=scenario_name,
        speed_mps=float(speed),
        trial_index=int(seed),
        trial_seed=streams.trial_seed,
        success=success,
        collided=collided,
        flight_time_s=flight_sim_s,
        min_clearance_m=collision_monitor.min_distance_m,
        planner_cpu_s=planner_cpu_s,
        reflex_cpu_s=reflex_cpu_s,
        cpu_percent=cpu_pct,
        yolo_inference_s=float(yolo_stats["yolo_inference_total_s"]),
        yolo_frames_completed=int(yolo_stats["completed"]),
        yolo_frames_discarded=int(yolo_stats["discarded"]),
        yolo_throughput_fps=float(yolo_stats["simulated_fps"]),
        num_tier2_wakes=nav_mode.wake_up_count,
        num_tier3_dodges=len(dodge_events),
        experiment_group=experiment_group,
        lookahead_m=float(effective_cfg.tier2.lookahead_m),
        sense_range_m=float(effective_cfg.sense_teb.range_m),
        sense_delay_s=float(effective_cfg.sense_teb.delay_s),
        z_profile_cpu_s=z_profile_cpu_s,
        yolo_started=int(yolo_stats["started"]),
        yolo_skipped=int(yolo_stats["skipped"]),
        rtf=rtf,
        path_recovery_rmse_m=recovery_rmse,
        num_false_triggers=len(false_triggers),
    )

    _LOGGER.info(
        "Trial done: mode=%s scenario=%s speed=%.1f seed=%d success=%s collided=%s "
        "flight=%.2fs wall=%.2fs rtf=%.2f wakes=%d dodges=%d cpu=%.2f%% yolo_fps=%.2f",
        resolved_mode.value,
        scenario_name,
        float(speed),
        seed,
        success,
        collided,
        flight_sim_s,
        wall_seconds,
        rtf,
        nav_mode.wake_up_count,
        len(dodge_events),
        cpu_pct,
        float(yolo_stats["simulated_fps"]),
    )

    return TrialResult(
        mode=resolved_mode.value,
        scenario=scenario_name,
        speed_mps=float(speed),
        seed=int(seed),
        trial_seed=streams.trial_seed,
        success=success,
        collided=collided,
        collision_time=None if first_col is None else first_col.sim_time_s,
        collision_obstacle_id=None if first_col is None else first_col.obstacle_id,
        min_clearance_m=collision_monitor.min_distance_m,
        dodge_events=tuple(dodge_events),
        false_triggers=false_triggers,
        wake_up_count=nav_mode.wake_up_count,
        wake_timestamps_s=nav_mode.wake_timestamps_s,
        dodge_timestamps_s=nav_mode.dodge_timestamps_s,
        planner_cpu_s=planner_cpu_s,
        reflex_cpu_s=reflex_cpu_s,
        cpu_percent=cpu_pct,
        flight_sim_seconds=flight_sim_s,
        wall_seconds=wall_seconds,
        rtf=rtf,
        yolo_counters=yolo_stats,
        trajectory_log=tuple(trajectory_log),
        trajectory_xy_m=tuple(trajectory_xy),
        pre_dodge_reference=pre_dodge_ref,
        per_module_cpu_s=per_module_cpu,
        metrics=metrics,
        z_profile_cpu_s=z_profile_cpu_s,
    )


class EpisodeRunner:
    """Wires all independent subsystems together across single trials or full matrices."""

    def __init__(
        self,
        cfg: EtipConfig,
        yolo_model_fn: Callable[[np.ndarray], Sequence[YoloDetection]] | None = None,
    ) -> None:
        """Construct runner with typed ETIP configuration and optional YOLO model override."""
        self._cfg = cfg
        self._yolo_model_fn = yolo_model_fn

    def run_trial(
        self,
        mode: ExecutionMode | str,
        scenario_name: str,
        speed_mps: float,
        trial_index: int,
        demo: bool = False,
    ) -> TrialResult:
        """Execute a single deterministic paired-seed trial and return ``TrialResult``."""
        return run_trial(
            mode=mode,
            speed=speed_mps,
            seed=trial_index,
            config=self._cfg,
            scenario_name=scenario_name,
            yolo_model_fn=self._yolo_model_fn,
            demo=demo,
        )

    def run_matrix(self) -> list[TrialResult]:
        """Run the full paired-seed matrix across modes, scenarios, speeds, and trials."""
        results: list[TrialResult] = []
        for scenario_name in self._cfg.experiment.scenarios:
            for speed_mps in self._cfg.experiment.speeds_mps:
                for trial_idx in range(self._cfg.experiment.n_trials):
                    for mode in self._cfg.experiment.modes:
                        results.append(
                            self.run_trial(
                                mode=mode,
                                scenario_name=scenario_name,
                                speed_mps=speed_mps,
                                trial_index=trial_idx,
                            )
                        )
        return results


def _apply_cli_overrides(cfg: EtipConfig, args: argparse.Namespace) -> EtipConfig:
    """Return an updated ``EtipConfig`` applying CLI overrides without mutating YAML."""
    sim_cfg = replace(cfg.sim, gui=bool(args.gui or args.demo))
    tier2_cfg = (
        replace(cfg.tier2, lookahead_m=float(args.D))
        if args.D is not None
        else cfg.tier2
    )
    scenario_cfg = cfg.scenario
    use_2_5d = bool(
        ("enable_2_5d" in vars(args) and args.enable_2_5d)
        or ("scenario" in vars(args) and args.scenario == "vertical_corridor")
    )
    if use_2_5d:
        tier2_cfg = replace(tier2_cfg, enable_sz_profile=True, enable_2_5d=True)
        scenario_cfg = replace(scenario_cfg, enable_2_5d_layout=True)
    dodge_cfg = (
        replace(cfg.dodge, theta_on=float(args.theta_on))
        if args.theta_on is not None
        else cfg.dodge
    )
    return replace(cfg, sim=sim_cfg, tier2=tier2_cfg, dodge=dodge_cfg, scenario=scenario_cfg)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running a single ETIP trial or interactive --demo."""
    parser = argparse.ArgumentParser(description="Run a single ETIP navigation trial.")
    parser.add_argument(
        "--mode",
        type=str,
        default="proposed",
        choices=["baseline", "ablation", "proposed"],
        help="Execution mode.",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="dynamic_crossing",
        choices=["static_corridor", "dynamic_crossing", "cluttered_slalom", "vertical_corridor"],
        help="Scenario type.",
    )
    parser.add_argument("--speed", type=float, default=5.0, help="Dynamic threat speed (m/s).")
    parser.add_argument("--D", type=float, default=None, help="Override tier2.lookahead_m (m).")
    parser.add_argument("--theta-on", type=float, default=None, help="Override dodge.theta_on.")
    parser.add_argument("--seed", type=int, default=0, help="Paired trial seed index.")
    parser.add_argument(
        "--gui",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable or disable PyBullet GUI.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Enable GUI, trajectory lines, and OpenCV telemetry side window.",
    )
    parser.add_argument(
        "--enable-2-5d",
        "--25d",
        action="store_true",
        help="Enable 2.5D (x, y) + z(s) altitude profile (required for vertical_corridor).",
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config path.")
    args = parser.parse_args(argv)

    cfg = _apply_cli_overrides(load_config(args.config), args)
    configure_logging_from_config(cfg.logging, log_file="runner.log")
    result = run_trial(
        mode=args.mode,
        speed=args.speed,
        seed=args.seed,
        config=cfg,
        scenario_name=args.scenario,
        demo=args.demo,
    )

    summary_line = (
        f"mode={result.mode} scenario={result.scenario} speed={result.speed_mps:.1f} seed={result.seed} | "
        f"success={result.success} collided={result.collided} col_t={result.collision_time} | "
        f"flight={result.flight_sim_seconds:.2f}s wall={result.wall_seconds:.2f}s rtf={result.rtf:.2f} | "
        f"wakes={result.wake_up_count} dodges={len(result.dodge_events)} false_trig={len(result.false_triggers)} | "
        f"planner_cpu={result.planner_cpu_s:.4f}s reflex_cpu={result.reflex_cpu_s:.4f}s "
        f"cpu%={result.cpu_percent:.2f}% | yolo_completed={result.yolo_counters['completed']} "
        f"yolo_fps={result.yolo_counters['simulated_fps']:.2f}"
    )
    _LOGGER.info("%s", summary_line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
