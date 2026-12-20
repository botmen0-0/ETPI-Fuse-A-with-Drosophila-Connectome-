"""Execution mode definitions and unified navigation-mode classes for ETIP."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from etip.config.settings import EtipConfig
from etip.sensing.sense_teb import SenseTebSensor, TrueObstacleState, predict
from etip.sim.env import DroneState, TargetCommand
from etip.sim.scenarios import ScenarioSpec
from etip.tier1.astar import AStarPlanner, GlobalPath
from etip.tier1.occupancy import OccupancyGrid2D
from etip.tier2.state_machine import (
    IntermittentPlannerSM,
    WakeReason,
    _interpolate_trajectory,
)
from etip.tier2.teb import TebLocalPlanner, TebTrajectory, TebWaypoint
from etip.tier2.teb_sz import (
    Teb25DProfilePlanner,
    VerticalObstacle,
    attach_altitude_profile,
    split_obstacles_25d,
)
from etip.tier3.dodge import DodgeCommand, FalseTriggerRecord, LoomingDodgeController
from etip.tier3.looming import Lplc2LoomingDetector
from etip.utils.logging_config import get_logger
from etip.utils.timing import DEFAULT_TIMING_REGISTRY, TimingRegistry

_LOGGER = get_logger("runner.modes")


class ExecutionMode(str, Enum):
    """The three paired-seed evaluation modes in ETIP."""

    BASELINE = "baseline"
    ABLATION = "ablation"
    PROPOSED = "proposed"


@dataclass(frozen=True)
class ModeFlags:
    """Subsystem switches derived deterministically from an ``ExecutionMode``."""

    mode: ExecutionMode
    continuous_teb: bool
    tier3_enabled: bool
    opportunistic_yolo: bool
    yolo_rule: str


def get_mode_flags(mode: ExecutionMode | str) -> ModeFlags:
    """Resolve subsystem switches for ``baseline``, ``ablation``, or ``proposed``."""
    resolved = ExecutionMode(mode)
    if resolved is ExecutionMode.BASELINE:
        return ModeFlags(
            mode=resolved,
            continuous_teb=True,
            tier3_enabled=False,
            opportunistic_yolo=False,
            yolo_rule="best_effort",
        )
    if resolved is ExecutionMode.ABLATION:
        return ModeFlags(
            mode=resolved,
            continuous_teb=False,
            tier3_enabled=False,
            opportunistic_yolo=True,
            yolo_rule="opportunistic_sleep",
        )
    return ModeFlags(
        mode=resolved,
        continuous_teb=False,
        tier3_enabled=True,
        opportunistic_yolo=True,
        yolo_rule="opportunistic_sleep",
    )


@dataclass(frozen=True)
class ModeStepOutput:
    """Unified output of ``BaseNavigationMode.plan_step(state, sim_time)``."""

    target_cmd: TargetCommand
    dodge_active: bool
    dodge_triggered: bool
    teb_ran: bool
    sense_teb_called: bool
    is_sleeping: bool
    expected_remaining_sleep_s: float
    yolo_should_run: bool
    yolo_discard_event: bool
    wake_reason: WakeReason | None
    dodge_cmd: DodgeCommand | None = None


class BaseNavigationMode(ABC):
    """Shared navigation stack behind a single ``plan_step(state, sim_time)`` API.

    All three modes share identical Tier 1, Tier 2 TEB, ``sense_teb()``, and
    paired-seed scenario/sensor parameters. They differ ONLY in:
    1. TEB call pattern (continuous ~20 Hz vs. duty-cycled Wake/Sleep).
    2. Tier 3 looming reflex enabled vs. disabled.
    3. YOLO start rule (best-effort vs. opportunistic sleep-window).
    """

    def __init__(
        self,
        mode: ExecutionMode,
        cfg: EtipConfig,
        scenario_spec: ScenarioSpec,
        sensor_noise_rng: np.random.Generator,
        timing_registry: TimingRegistry | None = None,
    ) -> None:
        """Construct shared Tier 1, Tier 2, sense_teb, and optional Tier 3 components."""
        self.mode = mode
        self.flags = get_mode_flags(mode)
        self._cfg = cfg
        self._spec = scenario_spec
        self._sensor_rng = sensor_noise_rng
        self._timing_registry = (
            timing_registry if timing_registry is not None else DEFAULT_TIMING_REGISTRY
        )

        self._sense_teb = SenseTebSensor(cfg.sense_teb, rng=sensor_noise_rng)
        self._occupancy = OccupancyGrid2D.from_bounds_and_boxes(
            bounds_xy_m=scenario_spec.bounds_xy_m,
            boxes_xy=scenario_spec.static_footprints_xy,
            cfg=cfg.tier1,
            drone_cfg=cfg.drone,
        )
        self._tier1 = AStarPlanner(
            self._occupancy,
            cfg.tier1,
            timing_registry=self._timing_registry,
        )
        self._global_path: GlobalPath = GlobalPath(
            waypoints_xy_m=np.empty((0, 2), dtype=np.float64),
            raw_waypoints_xy_m=np.empty((0, 2), dtype=np.float64),
            total_length_m=0.0,
            success=False,
            status="uninitialized",
        )
        self._teb = TebLocalPlanner(
            tier2_cfg=cfg.tier2,
            drone_cfg=cfg.drone,
            flight_altitude_m=cfg.sim.flight_altitude_m,
            timing_registry=self._timing_registry,
            predict_fn=predict,
        )
        _, deferred_vertical = split_obstacles_25d(scenario_spec.static_boxes)
        self._vertical_obstacles: tuple[VerticalObstacle, ...] = deferred_vertical
        self._z_planner: Teb25DProfilePlanner | None = (
            Teb25DProfilePlanner(
                cfg=cfg.tier2,
                nominal_altitude_m=cfg.sim.flight_altitude_m,
                drone_cfg=cfg.drone,
                timing_registry=self._timing_registry,
            )
            if cfg.tier2.sz_enabled
            else None
        )

        self._tier3_detector: Lplc2LoomingDetector | None = (
            Lplc2LoomingDetector(
                cfg.tier3,
                timing_registry=self._timing_registry,
                frame_shape_hw=(cfg.sim.forward_cam_height, cfg.sim.forward_cam_width),
            )
            if self.flags.tier3_enabled
            else None
        )
        self._tier3_dodge: LoomingDodgeController | None = (
            LoomingDodgeController(
                cfg.dodge,
                enabled=True,
                timing_registry=self._timing_registry,
                min_altitude_m=max(
                    cfg.drone.collision_threshold_m,
                    cfg.tier2.sz_min_altitude_m,
                    cfg.dodge.min_override_altitude_m,
                ),
            )
            if self.flags.tier3_enabled
            else None
        )

        self._teb_call_count = 0
        self._teb_solve_count = 0
        self._wake_up_count = 0
        self._sense_teb_call_count = 0
        self._dodge_trigger_count = 0
        self._wake_timestamps_s: list[float] = []
        self._dodge_timestamps_s: list[float] = []
        self._last_dodge_active = False
        self._last_dodge_cmd = None

    @property
    def sense_teb_config(self):
        """Return the active ``SenseTebConfig`` (identical across all modes)."""
        return self._cfg.sense_teb

    @property
    def scenario_spec(self) -> ScenarioSpec:
        """Return the scenario specification bound to this mode instance."""
        return self._spec

    @property
    def global_path(self) -> GlobalPath:
        """Return the active Tier 1 A* global reference path."""
        return self._global_path

    @property
    def teb_call_count(self) -> int:
        """Return total number of Tier 2 wake/replan control steps executed."""
        return self._teb_call_count

    @property
    def teb_solve_count(self) -> int:
        """Return total number of TEB solver calls (including dead-end retries)."""
        return self._teb_solve_count

    @property
    def wake_up_count(self) -> int:
        """Return total number of Tier 2 wake-ups (at most 1 per control step across modes)."""
        return self._wake_up_count

    @property
    def tier3_dodge(self) -> LoomingDodgeController | None:
        """Return the active Tier 3 dodge controller when Tier 3 is enabled."""
        return self._tier3_dodge

    @property
    def last_dodge_cmd(self) -> DodgeCommand | None:
        """Return the most recent Tier 3 dodge command emitted in this episode."""
        return self._last_dodge_cmd

    @property
    def false_triggers(self) -> tuple[FalseTriggerRecord, ...]:
        """Return recorded Tier 3 false triggers when Tier 3 is active."""
        return self._tier3_dodge.false_triggers if self._tier3_dodge is not None else ()

    @property
    def state_machine(self) -> IntermittentPlannerSM | None:
        """Return the Tier 2 duty-cycled state machine when used by this mode."""
        return None

    @property
    def sense_teb_call_count(self) -> int:
        """Return total number of ``sense_teb()`` sensor queries executed."""
        return self._sense_teb_call_count

    @property
    def dodge_trigger_count(self) -> int:
        """Return total number of Tier 3 dodge triggers fired."""
        return self._dodge_trigger_count

    @property
    def wake_timestamps_s(self) -> tuple[float, ...]:
        """Return simulation timestamps of all planner wakes/replans."""
        return tuple(self._wake_timestamps_s)

    @property
    def dodge_timestamps_s(self) -> tuple[float, ...]:
        """Return simulation timestamps of all Tier 3 dodge triggers."""
        return tuple(self._dodge_timestamps_s)

    def _query_sense_teb(
        self,
        sim_time_s: float,
        drone_pos_m: np.ndarray,
        drone_yaw_rad: float,
        true_dynamic_obstacles: Sequence[TrueObstacleState],
    ):
        """Invoke ``sense_teb()`` identically across all modes and count calls."""
        self._sense_teb_call_count += 1
        reading = self._sense_teb.sense_teb(
            sim_time_s=sim_time_s,
            drone_pos_m=drone_pos_m,
            drone_yaw_rad=drone_yaw_rad,
            dynamic_obstacles=true_dynamic_obstacles,
            static_obstacles=(),
            noise_rng=self._sensor_rng,
        )
        return reading.detections

    def _tier1_replan(self, cur_xy: np.ndarray, goal_xy: np.ndarray) -> np.ndarray | None:
        """Replan Tier 1 A* route for dead-end recovery."""
        new_path = self._tier1.replan_from(cur_xy, goal_xy)
        if new_path.success:
            self._global_path = new_path
            return new_path.waypoints_xy_m
        return None

    def _waypoint_to_cmd(self, wp: TebWaypoint | None, fallback_pos: np.ndarray) -> TargetCommand:
        """Convert a ``TebWaypoint`` into a 3D PID ``TargetCommand``."""
        if wp is None:
            return TargetCommand(
                position_m=np.array(
                    [fallback_pos[0], fallback_pos[1], self._cfg.sim.flight_altitude_m],
                    dtype=np.float64,
                ),
                velocity_mps=np.zeros(3, dtype=np.float64),
            )
        return TargetCommand(
            position_m=np.array([wp.x_m, wp.y_m, wp.z_m], dtype=np.float64),
            velocity_mps=np.array([wp.vx_mps, wp.vy_mps, wp.vz_mps], dtype=np.float64),
        )

    def _apply_z_profile(
        self,
        traj: TebTrajectory,
        current_z_m: float,
        current_vz_mps: float,
    ) -> TebTrajectory:
        """Apply optional 2.5D z(s) altitude profiling when enabled by config."""
        if self._z_planner is None or not traj.feasible:
            return traj
        z_prof = self._z_planner.compute_z_profile(
            positions_xy_m=traj.positions_xy_m,
            current_z_m=current_z_m,
            target_z_m=self._cfg.sim.flight_altitude_m,
            timestamps_s=traj.timestamps_s,
            vertical_obstacles=self._vertical_obstacles,
            current_vz_mps=current_vz_mps,
        )
        return attach_altitude_profile(traj, z_prof)

    @abstractmethod
    def reset(self) -> None:
        """Reset mode-specific state before starting a trial."""

    @abstractmethod
    def plan_step(
        self,
        state: DroneState,
        sim_time_s: float,
        true_dynamic_obstacles: Sequence[TrueObstacleState] = (),
        forward_gray: np.ndarray | None = None,
        dynamic_threat_active: bool = True,
    ) -> ModeStepOutput:
        """Advance navigation by one control/sim tick and return target command."""


class BaselineMode(BaseNavigationMode):
    """Continuous ~20 Hz TEB + ``sense_teb()`` at every replan, Tier 3 off, best-effort YOLO."""

    def __init__(
        self,
        cfg: EtipConfig,
        scenario_spec: ScenarioSpec,
        sensor_noise_rng: np.random.Generator,
        timing_registry: TimingRegistry | None = None,
    ) -> None:
        super().__init__(
            mode=ExecutionMode.BASELINE,
            cfg=cfg,
            scenario_spec=scenario_spec,
            sensor_noise_rng=sensor_noise_rng,
            timing_registry=timing_registry,
        )
        self._replan_period_s = 1.0 / cfg.tier2.replan_hz
        self._last_replan_time_s = -math.inf
        self._active_traj: TebTrajectory | None = None
        self._plan_start_time_s = 0.0

    def reset(self) -> None:
        """Reset continuous TEB state and delay sensor buffers."""
        self._sense_teb.reset(self._sensor_rng)
        self._teb.reset()
        if self._z_planner is not None:
            self._z_planner.reset()
        self._global_path = self._tier1.replan_from(
            self._spec.start_pos_m,
            self._spec.goal_pos_m,
        )
        self._last_replan_time_s = -math.inf
        self._active_traj = None
        self._plan_start_time_s = 0.0
        self._teb_call_count = 0
        self._teb_solve_count = 0
        self._wake_up_count = 0
        self._sense_teb_call_count = 0
        self._dodge_trigger_count = 0
        self._wake_timestamps_s.clear()
        self._dodge_timestamps_s.clear()
        self._last_dodge_active = False
        self._last_dodge_cmd = None

    def plan_step(
        self,
        state: DroneState,
        sim_time_s: float,
        true_dynamic_obstacles: Sequence[TrueObstacleState] = (),
        forward_gray: np.ndarray | None = None,
        dynamic_threat_active: bool = True,
    ) -> ModeStepOutput:
        """Run continuous ~20 Hz TEB without sleeping or Tier 3 reflex."""
        del forward_gray, dynamic_threat_active
        yaw = float(state.rpy_rad[2])
        self._sense_teb.record_truth(sim_time_s, state.position_m, yaw, true_dynamic_obstacles)

        due_for_replan = (
            self._active_traj is None
            or (sim_time_s - self._last_replan_time_s) >= (self._replan_period_s - 1e-9)
        )
        teb_ran = False
        sense_called = False
        wake_reason: WakeReason | None = None

        if due_for_replan:
            wake_reason = (
                WakeReason.INITIAL if self._active_traj is None else WakeReason.CONTINUOUS_TICK
            )
            detections = self._query_sense_teb(
                sim_time_s, state.position_m, yaw, true_dynamic_obstacles
            )
            sense_called = True

            cur_xy = state.position_m[0:2]
            cur_vel = state.velocity_mps[0:2]
            subgoal_xy, _ = self._teb.select_lookahead_goal(
                cur_xy, self._global_path.waypoints_xy_m
            )
            traj = self._teb.plan(
                current_xy_m=cur_xy,
                current_vel_xy_mps=cur_vel,
                subgoal_xy_m=subgoal_xy,
                obstacles=detections,
                reference_waypoints_xy_m=self._global_path.waypoints_xy_m,
                static_footprints_xy=self._spec.static_footprints_xy,
                current_z_m=float(state.position_m[2]),
            )
            self._teb_solve_count += 1
            if not traj.feasible:
                wake_reason = WakeReason.DEAD_END
                new_wps = self._tier1_replan(cur_xy, self._spec.goal_pos_m[0:2])
                if new_wps is not None:
                    subgoal_xy, _ = self._teb.select_lookahead_goal(cur_xy, new_wps)
                    traj = self._teb.plan(
                        current_xy_m=cur_xy,
                        current_vel_xy_mps=cur_vel,
                        subgoal_xy_m=subgoal_xy,
                        obstacles=detections,
                        reference_waypoints_xy_m=new_wps,
                        static_footprints_xy=self._spec.static_footprints_xy,
                        current_z_m=float(state.position_m[2]),
                    )
                    self._teb_solve_count += 1

            self._active_traj = self._apply_z_profile(
                traj,
                current_z_m=float(state.position_m[2]),
                current_vz_mps=float(state.velocity_mps[2]),
            )
            self._plan_start_time_s = float(sim_time_s)
            self._last_replan_time_s = float(sim_time_s)
            self._wake_up_count += 1
            self._teb_call_count += 1
            self._wake_timestamps_s.append(float(sim_time_s))
            teb_ran = True

        wp = (
            _interpolate_trajectory(
                self._active_traj, elapsed_s=max(0.0, sim_time_s - self._plan_start_time_s)
            )
            if self._active_traj is not None
            else None
        )
        return ModeStepOutput(
            target_cmd=self._waypoint_to_cmd(wp, state.position_m),
            dodge_active=False,
            dodge_triggered=False,
            teb_ran=teb_ran,
            sense_teb_called=sense_called,
            is_sleeping=False,
            expected_remaining_sleep_s=0.0,
            yolo_should_run=True,
            yolo_discard_event=False,
            wake_reason=wake_reason,
            dodge_cmd=None,
        )


class _DutyCycledNavigationMode(BaseNavigationMode):
    """Shared implementation for duty-cycled Ablation and Proposed modes."""

    def __init__(
        self,
        mode: ExecutionMode,
        cfg: EtipConfig,
        scenario_spec: ScenarioSpec,
        sensor_noise_rng: np.random.Generator,
        timing_registry: TimingRegistry | None = None,
    ) -> None:
        super().__init__(
            mode=mode,
            cfg=cfg,
            scenario_spec=scenario_spec,
            sensor_noise_rng=sensor_noise_rng,
            timing_registry=timing_registry,
        )
        self._latest_dynamic_truth: Sequence[TrueObstacleState] = ()
        self._latest_drone_pos_3d = scenario_spec.start_pos_m.copy()
        self._latest_drone_vel_3d = np.zeros(3, dtype=np.float64)
        self._sm = IntermittentPlannerSM(
            cfg=cfg.tier2,
            teb_planner=self._teb,
            continuous_mode=False,
            sense_teb_fn=self._sm_sense_adapter,
            tier1_replan_fn=self._tier1_replan,
            static_footprints_xy=scenario_spec.static_footprints_xy,
            z_profile_fn=self._sm_z_profile_adapter,
        )

    @property
    def state_machine(self) -> IntermittentPlannerSM:
        """Expose the underlying Tier 2 state machine for sleep/recovery inspection."""
        return self._sm

    def _sm_z_profile_adapter(self, traj: TebTrajectory) -> TebTrajectory:
        """Solve z(s) using the latest known 3D altitude and vertical velocity."""
        return self._apply_z_profile(
            traj,
            current_z_m=float(self._latest_drone_pos_3d[2]),
            current_vz_mps=float(self._latest_drone_vel_3d[2]),
        )

    def _sm_sense_adapter(
        self,
        sim_time_s: float,
        plan_xy: np.ndarray,
        yaw_rad: float,
    ):
        pos3 = np.array(
            [float(plan_xy[0]), float(plan_xy[1]), float(self._latest_drone_pos_3d[2])],
            dtype=np.float64,
        )
        return self._query_sense_teb(sim_time_s, pos3, yaw_rad, self._latest_dynamic_truth)

    def reset(self) -> None:
        """Reset Tier 2 SM, Tier 3 reflex (if enabled), and delay sensor."""
        self._sense_teb.reset(self._sensor_rng)
        self._teb.reset()
        if self._z_planner is not None:
            self._z_planner.reset()
        self._global_path = self._tier1.replan_from(
            self._spec.start_pos_m,
            self._spec.goal_pos_m,
        )
        self._sm.reset(
            global_waypoints_xy_m=self._global_path.waypoints_xy_m,
            goal_xy_m=self._spec.goal_pos_m[0:2],
        )
        self._latest_dynamic_truth = ()
        self._latest_drone_pos_3d = self._spec.start_pos_m.copy()
        self._latest_drone_vel_3d = np.zeros(3, dtype=np.float64)
        if self._tier3_detector is not None:
            self._tier3_detector.reset()
        if self._tier3_dodge is not None:
            self._tier3_dodge.reset()
        self._teb_call_count = 0
        self._teb_solve_count = 0
        self._wake_up_count = 0
        self._sense_teb_call_count = 0
        self._dodge_trigger_count = 0
        self._wake_timestamps_s.clear()
        self._dodge_timestamps_s.clear()
        self._last_dodge_active = False
        self._last_dodge_cmd = None

    def plan_step(
        self,
        state: DroneState,
        sim_time_s: float,
        true_dynamic_obstacles: Sequence[TrueObstacleState] = (),
        forward_gray: np.ndarray | None = None,
        dynamic_threat_active: bool = True,
    ) -> ModeStepOutput:
        """Advance duty-cycled Tier 2 and optional Tier 3 looming reflex."""
        yaw = float(state.rpy_rad[2])
        self._latest_dynamic_truth = true_dynamic_obstacles
        self._latest_drone_pos_3d = state.position_m
        self._latest_drone_vel_3d = state.velocity_mps
        self._sense_teb.record_truth(sim_time_s, state.position_m, yaw, true_dynamic_obstacles)

        dodge_cmd: DodgeCommand | None = self._last_dodge_cmd
        dodge_triggered = False
        yolo_discard = False
        post_dodge_xy: np.ndarray | None = None

        if (
            self.flags.tier3_enabled
            and self._tier3_detector is not None
            and self._tier3_dodge is not None
            and forward_gray is not None
        ):
            looming = self._tier3_detector.process_frame(forward_gray, sim_time_s)
            dodge_cmd = self._tier3_dodge.update(
                looming=looming,
                sim_time_s=sim_time_s,
                current_pos_m=state.position_m,
                drone_yaw_rad=yaw,
                drone_ang_vel_rps=state.ang_vel_rps,
                gray_frame=forward_gray,
                dynamic_threat_active=dynamic_threat_active,
            )
            self._last_dodge_cmd = dodge_cmd
            if dodge_cmd.triggered_this_step:
                dodge_triggered = True
                self._dodge_trigger_count += 1
                self._dodge_timestamps_s.append(float(sim_time_s))
            if dodge_cmd.scheduler_discard_event:
                yolo_discard = True
            if dodge_cmd.wake_interrupt:
                post_dodge_xy = (
                    dodge_cmd.override_target_m[0:2]
                    if dodge_cmd.override_target_m is not None
                    else state.position_m[0:2]
                )
                self._sm.notify_tier3_interrupt(
                    sim_time_s=sim_time_s,
                    post_dodge_pos_xy_m=post_dodge_xy,
                )

        dodge_active = bool(dodge_cmd is not None and dodge_cmd.active)
        if post_dodge_xy is None and dodge_cmd is not None and dodge_cmd.override_target_m is not None:
            post_dodge_xy = dodge_cmd.override_target_m[0:2]

        prev_sense_count = self._sense_teb_call_count
        sm_dec = self._sm.step(
            sim_time_s=sim_time_s,
            current_xy_m=state.position_m[0:2],
            current_vel_xy_mps=state.velocity_mps[0:2],
            drone_yaw_rad=yaw,
            dodge_active=dodge_active,
            post_dodge_pos_xy_m=post_dodge_xy,
            current_z_m=float(state.position_m[2]),
        )
        sense_called = self._sense_teb_call_count > prev_sense_count
        if sm_dec.did_plan:
            self._wake_up_count += 1
            self._teb_call_count += 1
            self._teb_solve_count += sm_dec.teb_solves
            self._wake_timestamps_s.append(float(sim_time_s))

        if dodge_active and dodge_cmd is not None and dodge_cmd.override_target_m is not None:
            delta = dodge_cmd.override_target_m - state.position_m
            dist = float(np.linalg.norm(delta))
            dodge_vel = np.zeros(3, dtype=np.float64)
            if dist > 0.05:
                escape_speed = min(
                    max(
                        self._cfg.drone.max_speed_mps,
                        self._cfg.dodge.offset_m / max(self._cfg.dodge.t_hold_s, 0.15),
                    ),
                    dist / 0.15,
                )
                dodge_vel = (delta / dist) * escape_speed
            target_cmd = TargetCommand(
                position_m=dodge_cmd.override_target_m.copy(),
                velocity_mps=dodge_vel,
            )
        else:
            target_cmd = self._waypoint_to_cmd(sm_dec.command_waypoint, state.position_m)

        return ModeStepOutput(
            target_cmd=target_cmd,
            dodge_active=dodge_active,
            dodge_triggered=dodge_triggered,
            teb_ran=sm_dec.did_plan,
            sense_teb_called=sense_called,
            is_sleeping=sm_dec.is_sleeping,
            expected_remaining_sleep_s=sm_dec.expected_remaining_sleep_s,
            yolo_should_run=bool(sm_dec.is_sleeping and not dodge_active),
            yolo_discard_event=yolo_discard,
            wake_reason=sm_dec.wake_reason,
            dodge_cmd=dodge_cmd,
        )


class AblationMode(_DutyCycledNavigationMode):
    """Duty-cycled TEB + opportunistic YOLO with Tier 3 looming reflex disabled."""

    def __init__(
        self,
        cfg: EtipConfig,
        scenario_spec: ScenarioSpec,
        sensor_noise_rng: np.random.Generator,
        timing_registry: TimingRegistry | None = None,
    ) -> None:
        super().__init__(
            mode=ExecutionMode.ABLATION,
            cfg=cfg,
            scenario_spec=scenario_spec,
            sensor_noise_rng=sensor_noise_rng,
            timing_registry=timing_registry,
        )


class ProposedMode(_DutyCycledNavigationMode):
    """Duty-cycled TEB + Tier 3 looming reflex with cooldown + opportunistic YOLO."""

    def __init__(
        self,
        cfg: EtipConfig,
        scenario_spec: ScenarioSpec,
        sensor_noise_rng: np.random.Generator,
        timing_registry: TimingRegistry | None = None,
    ) -> None:
        super().__init__(
            mode=ExecutionMode.PROPOSED,
            cfg=cfg,
            scenario_spec=scenario_spec,
            sensor_noise_rng=sensor_noise_rng,
            timing_registry=timing_registry,
        )


def create_navigation_mode(
    mode: ExecutionMode | str,
    cfg: EtipConfig,
    scenario_spec: ScenarioSpec,
    sensor_noise_rng: np.random.Generator,
    timing_registry: TimingRegistry | None = None,
) -> BaseNavigationMode:
    """Factory instantiating ``BaselineMode``, ``AblationMode``, or ``ProposedMode``."""
    resolved = ExecutionMode(mode)
    cls_map: dict[ExecutionMode, type[BaseNavigationMode]] = {
        ExecutionMode.BASELINE: BaselineMode,
        ExecutionMode.ABLATION: AblationMode,
        ExecutionMode.PROPOSED: ProposedMode,
    }
    return cls_map[resolved](
        cfg=cfg,
        scenario_spec=scenario_spec,
        sensor_noise_rng=sensor_noise_rng,
        timing_registry=timing_registry,
    )
