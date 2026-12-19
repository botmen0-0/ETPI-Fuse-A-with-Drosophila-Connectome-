"""Wake-and-Plan / Sleep-and-Wait state machine wrapping Tier 2 TEB-lite."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from etip.config.settings import Tier2Config
from etip.tier2.teb import TebLocalPlanner, TebTrajectory, TebWaypoint
from etip.utils.logging_config import get_logger

_LOGGER = get_logger("tier2.state_machine")
_MIN_SPEED_FLOOR_MPS = 0.5


class PlannerState(str, Enum):
    """Operating state of the intermittent Tier 2 local planner."""

    WAKE_AND_PLAN = "wake_and_plan"
    SLEEP_AND_WAIT = "sleep_and_wait"


class WakeReason(str, Enum):
    """Canonical wake triggers emitted on the wake-event stream."""

    INITIAL = "initial"
    CHECKPOINT = "checkpoint"
    DEAD_END = "dead-end"
    INTERRUPT = "interrupt"
    CONTINUOUS_TICK = "continuous_tick"

    # Backward-compatible aliases from initial skeleton
    CHECKPOINT_EXPIRED = "checkpoint"
    REFLEX_ESCALATION = "interrupt"


@dataclass(frozen=True)
class WakeEvent:
    """Single wake-event record exposed to the YOLO scheduler and telemetry."""

    sim_time_s: float
    reason: WakeReason
    checkpoint_xy_m: np.ndarray | None = None
    detail: str = ""


@dataclass(frozen=True)
class PreDodgeRecord:
    """Snapshot of the pre-dodge planned trajectory for post-dodge recovery RMSE."""

    interrupt_time_s: float
    trajectory: TebTrajectory
    global_waypoints_xy_m: np.ndarray


@dataclass(frozen=True)
class StateMachineDecision:
    """Outcome of a single Tier 2 state-machine step."""

    state: PlannerState
    is_sleeping: bool
    did_plan: bool
    wake_reason: WakeReason | None
    expected_remaining_sleep_s: float
    active_trajectory: TebTrajectory | None
    command_waypoint: TebWaypoint | None
    checkpoint_xy_m: np.ndarray | None
    dodge_hold_active: bool


def _interpolate_trajectory(
    traj: TebTrajectory,
    elapsed_s: float,
) -> TebWaypoint:
    """Interpolate a ``TebTrajectory`` at ``elapsed_s`` since plan activation."""
    ts = traj.timestamps_s
    pts = traj.positions_xy_m
    vels = traj.velocities_xy_mps
    z_m = traj.waypoints[0].z_m if traj.waypoints else 1.0

    if pts.shape[0] == 1 or elapsed_s <= 0.0:
        return TebWaypoint(
            t_s=0.0,
            x_m=float(pts[0, 0]),
            y_m=float(pts[0, 1]),
            z_m=z_m,
            vx_mps=float(vels[0, 0]),
            vy_mps=float(vels[0, 1]),
        )
    if elapsed_s >= float(ts[-1]):
        return TebWaypoint(
            t_s=float(ts[-1]),
            x_m=float(pts[-1, 0]),
            y_m=float(pts[-1, 1]),
            z_m=z_m,
            vx_mps=0.0,
            vy_mps=0.0,
        )

    idx = int(np.searchsorted(ts, elapsed_s, side="right")) - 1
    idx = max(0, min(idx, pts.shape[0] - 2))
    span = float(ts[idx + 1] - ts[idx])
    alpha = (elapsed_s - float(ts[idx])) / span if span > 1e-9 else 0.0
    pos = pts[idx] + alpha * (pts[idx + 1] - pts[idx])
    vel = vels[idx] + alpha * (vels[idx + 1] - vels[idx])
    return TebWaypoint(
        t_s=float(elapsed_s),
        x_m=float(pos[0]),
        y_m=float(pos[1]),
        z_m=z_m,
        vx_mps=float(vel[0]),
        vy_mps=float(vel[1]),
    )


class IntermittentPlannerSM:
    """Wake-and-Plan / Sleep-and-Wait state machine wrapping ``TebLocalPlanner``."""

    def __init__(
        self,
        cfg: Tier2Config,
        teb_planner: TebLocalPlanner | None = None,
        continuous_mode: bool = False,
        sense_teb_fn: Callable[[float, np.ndarray, float], Sequence[Any]] | None = None,
        tier1_replan_fn: Callable[[np.ndarray, np.ndarray], np.ndarray | None] | None = None,
        static_footprints_xy: Sequence[tuple[float, float, float, float]] = (),
    ) -> None:
        """Initialize the Tier 2 state machine and optional subsystem callbacks."""
        self._cfg = cfg
        self._teb = teb_planner
        self._continuous_mode = continuous_mode
        self._sense_teb_fn = sense_teb_fn
        self._tier1_replan_fn = tier1_replan_fn
        self._static_footprints_xy = tuple(static_footprints_xy)

        self._state = PlannerState.WAKE_AND_PLAN
        self._global_waypoints = np.empty((0, 2), dtype=np.float64)
        self._goal_xy = np.zeros(2, dtype=np.float64)
        self._active_trajectory: TebTrajectory | None = None
        self._staged_trajectory: TebTrajectory | None = None
        self._staged_checkpoint_xy: np.ndarray | None = None
        self._checkpoint_xy: np.ndarray | None = None
        self._plan_start_time_s = 0.0
        self._last_plan_time_s = -math.inf
        self._expected_remaining_sleep_s = 0.0
        self._pending_interrupt = False
        self._awaiting_dodge_release = False
        self._post_dodge_target_xy: np.ndarray | None = None

        self._wake_count = 0
        self._wake_events: list[WakeEvent] = []
        self._pre_dodge_records: list[PreDodgeRecord] = []

    @property
    def state(self) -> PlannerState:
        """Return current Tier 2 planner state."""
        return self._state

    @property
    def is_sleeping(self) -> bool:
        """Observable flag for the YOLO scheduler: True only during SLEEP_AND_WAIT."""
        return self._state == PlannerState.SLEEP_AND_WAIT

    @property
    def expected_remaining_sleep(self) -> float:
        """Observable remaining sleep duration estimate in seconds."""
        return self._expected_remaining_sleep_s

    @property
    def wake_events(self) -> tuple[WakeEvent, ...]:
        """Return the ordered wake-event stream recorded during this flight."""
        return tuple(self._wake_events)

    @property
    def wake_count(self) -> int:
        """Return total number of Tier 2 wake-ups in the current flight."""
        return self._wake_count

    @property
    def active_trajectory(self) -> TebTrajectory | None:
        """Return the currently tracked TEB trajectory, if any."""
        return self._active_trajectory

    @property
    def pre_dodge_trajectory(self) -> TebTrajectory | None:
        """Return the most recent pre-dodge trajectory snapshot, or None."""
        return self._pre_dodge_records[-1].trajectory if self._pre_dodge_records else None

    @property
    def pre_dodge_records(self) -> tuple[PreDodgeRecord, ...]:
        """Return all pre-dodge trajectory snapshots for recovery RMSE evaluation."""
        return tuple(self._pre_dodge_records)

    def reset(
        self,
        global_waypoints_xy_m: np.ndarray | None = None,
        goal_xy_m: np.ndarray | Sequence[float] | None = None,
    ) -> None:
        """Reset timers, wake counters, and enter initial WAKE_AND_PLAN state."""
        self._state = PlannerState.WAKE_AND_PLAN
        if global_waypoints_xy_m is not None:
            self._global_waypoints = np.asarray(global_waypoints_xy_m, dtype=np.float64).reshape(-1, 2)
        else:
            self._global_waypoints = np.empty((0, 2), dtype=np.float64)

        if goal_xy_m is not None:
            self._goal_xy = np.asarray(goal_xy_m, dtype=np.float64).ravel()[0:2]
        elif self._global_waypoints.shape[0] > 0:
            self._goal_xy = self._global_waypoints[-1].copy()
        else:
            self._goal_xy = np.zeros(2, dtype=np.float64)

        self._active_trajectory = None
        self._staged_trajectory = None
        self._staged_checkpoint_xy = None
        self._checkpoint_xy = None
        self._plan_start_time_s = 0.0
        self._last_plan_time_s = -math.inf
        self._expected_remaining_sleep_s = 0.0
        self._pending_interrupt = False
        self._awaiting_dodge_release = False
        self._post_dodge_target_xy = None
        self._wake_count = 0
        self._wake_events.clear()
        self._pre_dodge_records.clear()

    def set_global_route(self, global_waypoints_xy_m: np.ndarray) -> None:
        """Update the global reference route used for lookahead D selection."""
        self._global_waypoints = np.asarray(global_waypoints_xy_m, dtype=np.float64).reshape(-1, 2)
        if self._global_waypoints.shape[0] > 0:
            self._goal_xy = self._global_waypoints[-1].copy()

    def notify_tier3_interrupt(
        self,
        sim_time_s: float,
        post_dodge_pos_xy_m: np.ndarray | Sequence[float] | None = None,
    ) -> None:
        """Wake Tier 2 immediately on Tier 3 reflex trigger and snapshot pre-dodge plan."""
        self._pending_interrupt = True
        self._post_dodge_target_xy = (
            None
            if post_dodge_pos_xy_m is None
            else np.asarray(post_dodge_pos_xy_m, dtype=np.float64).ravel()[0:2]
        )
        if self._active_trajectory is not None:
            self._pre_dodge_records.append(
                PreDodgeRecord(
                    interrupt_time_s=float(sim_time_s),
                    trajectory=self._active_trajectory,
                    global_waypoints_xy_m=self._global_waypoints.copy(),
                )
            )
        if self._state != PlannerState.WAKE_AND_PLAN:
            self._transition(PlannerState.WAKE_AND_PLAN, sim_time_s, WakeReason.INTERRUPT.value)

    def force_wake(self, reason: WakeReason = WakeReason.INTERRUPT, sim_time_s: float = 0.0) -> None:
        """Force an immediate transition to WAKE_AND_PLAN (alias for interrupt/dead-end)."""
        if reason == WakeReason.INTERRUPT:
            self.notify_tier3_interrupt(sim_time_s=sim_time_s)
        else:
            self._transition(PlannerState.WAKE_AND_PLAN, sim_time_s, reason.value)

    def _transition(self, new_state: PlannerState, sim_time_s: float, reason: str) -> None:
        """Update FSM state and log every transition with simulation timestamp and reason."""
        old_state = self._state
        if old_state != new_state:
            self._state = new_state
            _LOGGER.info(
                "Tier2 transition: %s -> %s at sim_time=%.4fs reason=%s",
                old_state.value,
                new_state.value,
                sim_time_s,
                reason,
            )

    def _estimate_remaining_sleep(
        self,
        current_xy: np.ndarray,
        current_vel_xy: np.ndarray,
    ) -> float:
        """Estimate remaining sleep duration as distance to checkpoint / current speed."""
        if self._state != PlannerState.SLEEP_AND_WAIT or self._checkpoint_xy is None:
            return 0.0
        dist = float(np.linalg.norm(self._checkpoint_xy - current_xy))
        speed = max(float(np.linalg.norm(current_vel_xy)), _MIN_SPEED_FLOOR_MPS)
        raw_s = dist / speed
        return float(min(self._cfg.max_sleep_s, max(0.0, raw_s)))

    def _run_wake_and_plan(
        self,
        sim_time_s: float,
        plan_from_xy: np.ndarray,
        plan_from_vel_xy: np.ndarray,
        drone_yaw_rad: float,
        reason: WakeReason,
    ) -> tuple[TebTrajectory | None, np.ndarray, WakeReason]:
        """Call sense_teb() once, run TEB to lookahead D, and recover via Tier 1 on dead-end."""
        if self._teb is None:
            raise RuntimeError("IntermittentPlannerSM requires a TebLocalPlanner instance to plan.")

        self._wake_count += 1
        obstacles = (
            self._sense_teb_fn(sim_time_s, plan_from_xy, drone_yaw_rad)
            if self._sense_teb_fn is not None
            else ()
        )

        subgoal_xy, _ = self._teb.select_lookahead_goal(plan_from_xy, self._global_waypoints)
        traj = self._teb.plan(
            current_xy_m=plan_from_xy,
            current_vel_xy_mps=plan_from_vel_xy,
            subgoal_xy_m=subgoal_xy,
            obstacles=obstacles,
            reference_waypoints_xy_m=self._global_waypoints,
            static_footprints_xy=self._static_footprints_xy,
        )

        final_reason = reason
        if not traj.feasible:
            # Dead-end trigger: ask Tier 1 to replan global route from current pose, then retry TEB.
            final_reason = WakeReason.DEAD_END
            self._wake_events.append(
                WakeEvent(
                    sim_time_s=float(sim_time_s),
                    reason=WakeReason.DEAD_END,
                    checkpoint_xy_m=subgoal_xy.copy(),
                    detail="TEB infeasible; invoking Tier 1 replan_from",
                )
            )
            _LOGGER.warning(
                "Tier2 dead-end at sim_time=%.4fs pos=%s; triggering Tier 1 replan_from",
                sim_time_s,
                np.round(plan_from_xy, 3).tolist(),
            )
            if self._tier1_replan_fn is not None:
                new_route = self._tier1_replan_fn(plan_from_xy, self._goal_xy)
                if new_route is not None and np.asarray(new_route).size >= 2:
                    self.set_global_route(np.asarray(new_route, dtype=np.float64))
                    subgoal_xy, _ = self._teb.select_lookahead_goal(
                        plan_from_xy, self._global_waypoints
                    )
                    traj = self._teb.plan(
                        current_xy_m=plan_from_xy,
                        current_vel_xy_mps=plan_from_vel_xy,
                        subgoal_xy_m=subgoal_xy,
                        obstacles=obstacles,
                        reference_waypoints_xy_m=self._global_waypoints,
                        static_footprints_xy=self._static_footprints_xy,
                    )
        else:
            self._wake_events.append(
                WakeEvent(
                    sim_time_s=float(sim_time_s),
                    reason=reason,
                    checkpoint_xy_m=subgoal_xy.copy(),
                )
            )

        self._last_plan_time_s = float(sim_time_s)
        return traj, subgoal_xy, final_reason

    def _should_wake_for_checkpoint(
        self,
        sim_time_s: float,
        current_xy: np.ndarray,
    ) -> bool:
        """Check whether checkpoint D (or continuous replan interval) has been reached."""
        if self._active_trajectory is None or self._checkpoint_xy is None:
            return True

        if self._continuous_mode:
            replan_period_s = 1.0 / self._cfg.replan_hz
            return (sim_time_s - self._last_plan_time_s) >= (replan_period_s - 1e-9)

        dist_to_goal = float(np.linalg.norm(self._goal_xy - current_xy))
        if dist_to_goal <= self._cfg.goal_tolerance_m:
            return False

        dist_to_checkpoint = float(np.linalg.norm(self._checkpoint_xy - current_xy))
        checkpoint_is_final_goal = (
            float(np.linalg.norm(self._checkpoint_xy - self._goal_xy)) <= 1e-3
        )
        elapsed_on_plan = sim_time_s - self._plan_start_time_s

        if not checkpoint_is_final_goal and dist_to_checkpoint <= self._cfg.wake_distance_m:
            return True
        if elapsed_on_plan >= max(self._cfg.min_sleep_s, self._active_trajectory.total_duration_s):
            return True
        return False

    def step(
        self,
        sim_time_s: float,
        current_xy_m: np.ndarray | Sequence[float],
        current_vel_xy_mps: np.ndarray | Sequence[float] = (0.0, 0.0),
        drone_yaw_rad: float = 0.0,
        dodge_active: bool = False,
        post_dodge_pos_xy_m: np.ndarray | Sequence[float] | None = None,
    ) -> StateMachineDecision:
        """Advance the Tier 2 FSM by one control/sim tick."""
        cur_xy = np.asarray(current_xy_m, dtype=np.float64).ravel()[0:2]
        cur_vel = np.asarray(current_vel_xy_mps, dtype=np.float64).ravel()[0:2]

        did_plan = False
        wake_reason: WakeReason | None = None

        # Handle interrupt trigger arriving directly through step() or notify_tier3_interrupt().
        if self._pending_interrupt:
            self._pending_interrupt = False
            wake_reason = WakeReason.INTERRUPT
            plan_origin = (
                np.asarray(post_dodge_pos_xy_m, dtype=np.float64).ravel()[0:2]
                if post_dodge_pos_xy_m is not None
                else (
                    self._post_dodge_target_xy
                    if self._post_dodge_target_xy is not None
                    else cur_xy
                )
            )
            plan_vel = np.zeros(2, dtype=np.float64) if dodge_active else cur_vel
            traj, checkpoint_xy, wake_reason = self._run_wake_and_plan(
                sim_time_s=sim_time_s,
                plan_from_xy=plan_origin,
                plan_from_vel_xy=plan_vel,
                drone_yaw_rad=drone_yaw_rad,
                reason=WakeReason.INTERRUPT,
            )
            did_plan = True
            if dodge_active:
                # Defer output application until Tier 3's dodge hold finishes.
                self._staged_trajectory = traj
                self._staged_checkpoint_xy = checkpoint_xy
                self._awaiting_dodge_release = True
                self._transition(
                    PlannerState.WAKE_AND_PLAN, sim_time_s, "interrupt_hold_deferral"
                )
            else:
                self._active_trajectory = traj
                self._checkpoint_xy = checkpoint_xy
                self._plan_start_time_s = float(sim_time_s)
                self._awaiting_dodge_release = False
                self._transition(PlannerState.SLEEP_AND_WAIT, sim_time_s, wake_reason.value)

        elif self._awaiting_dodge_release:
            if not dodge_active:
                # Dodge hold just ended: apply post-dodge rejoin plan and enter SLEEP_AND_WAIT.
                self._awaiting_dodge_release = False
                if self._staged_trajectory is not None:
                    self._active_trajectory = self._staged_trajectory
                    self._checkpoint_xy = self._staged_checkpoint_xy
                    self._staged_trajectory = None
                    self._staged_checkpoint_xy = None
                    self._plan_start_time_s = float(sim_time_s)
                self._transition(PlannerState.SLEEP_AND_WAIT, sim_time_s, "post_dodge_release")

        elif self._state == PlannerState.WAKE_AND_PLAN or self._should_wake_for_checkpoint(
            sim_time_s, cur_xy
        ):
            trigger = (
                WakeReason.INITIAL
                if self._active_trajectory is None
                else (
                    WakeReason.CONTINUOUS_TICK
                    if self._continuous_mode
                    else WakeReason.CHECKPOINT
                )
            )
            if self._state != PlannerState.WAKE_AND_PLAN:
                self._transition(PlannerState.WAKE_AND_PLAN, sim_time_s, trigger.value)
            traj, checkpoint_xy, wake_reason = self._run_wake_and_plan(
                sim_time_s=sim_time_s,
                plan_from_xy=cur_xy,
                plan_from_vel_xy=cur_vel,
                drone_yaw_rad=drone_yaw_rad,
                reason=trigger,
            )
            did_plan = True
            self._active_trajectory = traj
            self._checkpoint_xy = checkpoint_xy
            self._plan_start_time_s = float(sim_time_s)
            self._transition(PlannerState.SLEEP_AND_WAIT, sim_time_s, wake_reason.value)

        self._expected_remaining_sleep_s = self._estimate_remaining_sleep(cur_xy, cur_vel)
        cmd_wp: TebWaypoint | None = None
        if not self._awaiting_dodge_release and self._active_trajectory is not None:
            cmd_wp = _interpolate_trajectory(
                self._active_trajectory,
                elapsed_s=max(0.0, sim_time_s - self._plan_start_time_s),
            )

        return StateMachineDecision(
            state=self._state,
            is_sleeping=self.is_sleeping,
            did_plan=did_plan,
            wake_reason=wake_reason,
            expected_remaining_sleep_s=self._expected_remaining_sleep_s,
            active_trajectory=None if self._awaiting_dodge_release else self._active_trajectory,
            command_waypoint=cmd_wp,
            checkpoint_xy_m=(
                None if self._checkpoint_xy is None else self._checkpoint_xy.copy()
            ),
            dodge_hold_active=self._awaiting_dodge_release,
        )
