"""Tier 3 reflex dodge decision layer with hysteresis, hold, cooldown, and escalation."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

from etip.config.settings import DodgeConfig
from etip.tier3.looming import LoomingResult
from etip.utils.logging_config import get_logger
from etip.utils.timing import DEFAULT_TIMING_REGISTRY, TimingRegistry, timed

_LOGGER = get_logger("tier3.dodge")


class ReflexState(str, Enum):
    """Finite-state machine states of the Tier 3 looming reflex."""

    IDLE = "idle"
    DODGING = "dodging"
    COOLDOWN = "cooldown"


@dataclass(frozen=True)
class FalseTriggerRecord:
    """Diagnostic record emitted whenever Tier 3 triggers without an active dynamic threat."""

    sim_time_s: float
    sector: str
    score: float
    suspected_cause: str
    ang_rate_rps: float
    texture_var: float


@dataclass(frozen=True)
class DodgeCommand:
    """Reactive avoidance decision, latched override target, and Tier 2 / YOLO events."""

    state: ReflexState
    active: bool
    triggered_this_step: bool
    escalated_during_cooldown: bool
    dodge_direction: str | None
    offset_xyz_m: np.ndarray
    override_target_m: np.ndarray | None
    wake_interrupt: bool
    scheduler_discard_event: bool
    cooldown_blocked_dodge: bool
    suppressed_by_ang_rate: bool = False


class LoomingDodgeController:
    """Finite-state machine (IDLE -> DODGING -> COOLDOWN -> IDLE) over ``LoomingResult``.

    Handoff specification:
    - Trigger when any sector exceeds ``theta_on`` and no cooldown is active.
    - Override target to ``current_pos + offset_m`` away from the strongest sector
      (using a lateral escape bias on symmetric/dead-center expansion), held for
      ``t_hold_s`` or until looming remains below ``theta_off`` for 3 consecutive
      frames, whichever occurs first.
    - Cooldown (``t_cool_s``) starts when hold ends; blocks further dodges unless
      looming exceeds ``escalate_ratio * theta_on``, while still allowing Tier 2
      wake interrupts when looming exceeds ``theta_on``.
    - Publishes ``scheduler_discard_event=True`` on trigger so the YOLO scheduler
      discards pending jobs until Tier 2 sleeps again.
    """

    def __init__(
        self,
        cfg: DodgeConfig,
        enabled: bool = True,
        timing_registry: TimingRegistry | None = None,
        on_trigger: Callable[[DodgeCommand], None] | None = None,
        min_altitude_m: float | None = None,
    ) -> None:
        """Initialize reflex FSM parameters, optional timing registry, and trigger hook."""
        self._cfg = cfg
        self._enabled = enabled
        self._timing_registry = (
            timing_registry if timing_registry is not None else DEFAULT_TIMING_REGISTRY
        )
        self._on_trigger = on_trigger
        self._min_altitude_m = max(
            cfg.min_override_altitude_m,
            0.0 if min_altitude_m is None else float(min_altitude_m),
        )

        self._state = ReflexState.IDLE
        self._hold_start_time_s = 0.0
        self._cooldown_end_time_s = 0.0
        self._below_off_streak = 0
        self._latched_direction: str | None = None
        self._latched_offset_m = np.zeros(3, dtype=np.float64)
        self._latched_target_m: np.ndarray | None = None
        self._trigger_count = 0
        self._escalation_count = 0
        self._false_triggers: list[FalseTriggerRecord] = []

    @property
    def state(self) -> ReflexState:
        """Return current FSM state."""
        return self._state

    @property
    def theta_on(self) -> float:
        """Return active trigger threshold."""
        return self._cfg.theta_on

    @property
    def theta_off(self) -> float:
        """Return hysteresis release threshold ``theta_off_ratio * theta_on``."""
        return self._cfg.theta_off_ratio * self._cfg.theta_on

    @property
    def escalate_threshold(self) -> float:
        """Return cooldown escape threshold ``escalate_ratio * theta_on``."""
        return self._cfg.escalate_ratio * self._cfg.theta_on

    @property
    def trigger_count(self) -> int:
        """Return total reflex triggers in the current episode."""
        return self._trigger_count

    @property
    def escalation_count(self) -> int:
        """Return total cooldown escalation dodges in the current episode."""
        return self._escalation_count

    @property
    def false_triggers(self) -> tuple[FalseTriggerRecord, ...]:
        """Return recorded false-trigger diagnostics for the current episode."""
        return tuple(self._false_triggers)

    def reset(self) -> None:
        """Reset FSM timers, latched override target, and episode counters."""
        self._state = ReflexState.IDLE
        self._hold_start_time_s = 0.0
        self._cooldown_end_time_s = 0.0
        self._below_off_streak = 0
        self._latched_direction = None
        self._latched_offset_m = np.zeros(3, dtype=np.float64)
        self._latched_target_m = None
        self._trigger_count = 0
        self._escalation_count = 0
        self._false_triggers.clear()

    def _compute_escape_vector(
        self,
        looming: LoomingResult,
        drone_yaw_rad: float,
    ) -> tuple[str, np.ndarray]:
        """Map per-sector looming scores to an escape direction and 3D offset vector."""
        scores = looming.sector_scores
        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        strongest_sector, strongest_val = ordered[0]
        second_val = ordered[1][1] if len(ordered) > 1 else 0.0

        # Symmetric / dead-center expansion: apply default lateral escape bias (body-right).
        is_symmetric = (
            strongest_val > 0.0
            and ((strongest_val - second_val) / strongest_val) <= self._cfg.symmetry_rel_tol
        )
        body_right = np.array(
            [math.sin(drone_yaw_rad), -math.cos(drone_yaw_rad), 0.0],
            dtype=np.float64,
        )
        body_left = -body_right

        if is_symmetric or strongest_sector == "left":
            direction = "right"
            unit_vec = body_right
        elif strongest_sector == "right":
            direction = "left"
            unit_vec = body_left
        elif strongest_sector == "up":
            direction = "down"
            unit_vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        else:
            direction = "up"
            unit_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        return direction, unit_vec * self._cfg.offset_m

    def _record_false_trigger(
        self,
        looming: LoomingResult,
        drone_ang_vel_rps: np.ndarray | None,
        gray_frame: np.ndarray | None,
    ) -> None:
        """Classify and log a trigger that fired with no active dynamic threat."""
        ang_rate = (
            float(np.linalg.norm(drone_ang_vel_rps))
            if drone_ang_vel_rps is not None
            else 0.0
        )
        tex_var = 0.0
        if gray_frame is not None and gray_frame.size > 0:
            gray_2d = (
                cv2.cvtColor(gray_frame, cv2.COLOR_RGB2GRAY)
                if gray_frame.ndim == 3
                else gray_frame
            )
            lap = cv2.Laplacian(gray_2d, cv2.CV_32F)
            tex_var = float(np.var(lap))

        if ang_rate >= self._cfg.false_trigger_ang_rate_rps:
            cause = "fast camera motion"
        elif tex_var >= self._cfg.false_trigger_texture_var:
            cause = "textured surface"
        else:
            cause = "unknown"

        rec = FalseTriggerRecord(
            sim_time_s=looming.timestamp_s,
            sector=looming.strongest_sector,
            score=looming.max_score,
            suspected_cause=cause,
            ang_rate_rps=ang_rate,
            texture_var=tex_var,
        )
        self._false_triggers.append(rec)
        _LOGGER.warning(
            "Tier3 false trigger: sim_time=%.4fs sector=%s score=%.4f suspected_cause=%s "
            "(ang_rate=%.3frad/s tex_var=%.1f)",
            rec.sim_time_s,
            rec.sector,
            rec.score,
            rec.suspected_cause,
            rec.ang_rate_rps,
            rec.texture_var,
        )

    def _inactive_command(
        self,
        *,
        wake_interrupt: bool = False,
        scheduler_discard_event: bool = False,
        cooldown_blocked_dodge: bool = False,
        suppressed_by_ang_rate: bool = False,
    ) -> DodgeCommand:
        """Build an inactive ``DodgeCommand`` with optional wake/suppression flags."""
        return DodgeCommand(
            state=self._state,
            active=False,
            triggered_this_step=False,
            escalated_during_cooldown=False,
            dodge_direction=None,
            offset_xyz_m=np.zeros(3, dtype=np.float64),
            override_target_m=None,
            wake_interrupt=wake_interrupt,
            scheduler_discard_event=scheduler_discard_event,
            cooldown_blocked_dodge=cooldown_blocked_dodge,
            suppressed_by_ang_rate=suppressed_by_ang_rate,
        )

    def _pitch_roll_suppressed(self, drone_ang_vel_rps: np.ndarray | None) -> bool:
        """Return True when body pitch/roll rate exceeds configured gate threshold."""
        if drone_ang_vel_rps is None or self._cfg.pitch_roll_gate_rps <= 0.0:
            return False
        ang = np.asarray(drone_ang_vel_rps, dtype=np.float64).ravel()
        if ang.size < 2:
            return False
        pitch_roll_rate = math.hypot(float(ang[0]), float(ang[1]))
        return pitch_roll_rate > self._cfg.pitch_roll_gate_rps

    def _enter_dodge(
        self,
        looming: LoomingResult,
        sim_time_s: float,
        current_pos_m: np.ndarray,
        drone_yaw_rad: float,
        drone_ang_vel_rps: np.ndarray | None,
        gray_frame: np.ndarray | None,
        dynamic_threat_active: bool,
        escalated: bool,
    ) -> DodgeCommand:
        """Transition into DODGING state, latch override target, and emit events."""
        direction, offset_vec = self._compute_escape_vector(looming, drone_yaw_rad)
        self._state = ReflexState.DODGING
        self._hold_start_time_s = float(sim_time_s)
        self._below_off_streak = 0
        self._latched_direction = direction
        self._latched_offset_m = offset_vec
        target = np.asarray(current_pos_m, dtype=np.float64).reshape(3) + offset_vec
        target[2] = max(self._min_altitude_m, float(target[2]))
        self._latched_target_m = target
        self._trigger_count += 1
        if escalated:
            self._escalation_count += 1

        if not dynamic_threat_active:
            self._record_false_trigger(looming, drone_ang_vel_rps, gray_frame)

        cmd = DodgeCommand(
            state=self._state,
            active=True,
            triggered_this_step=True,
            escalated_during_cooldown=escalated,
            dodge_direction=self._latched_direction,
            offset_xyz_m=self._latched_offset_m.copy(),
            override_target_m=self._latched_target_m.copy(),
            wake_interrupt=True,
            scheduler_discard_event=True,
            cooldown_blocked_dodge=False,
        )
        if self._on_trigger is not None:
            self._on_trigger(cmd)
        return cmd

    def update(
        self,
        looming: LoomingResult,
        sim_time_s: float,
        current_pos_m: np.ndarray | None = None,
        drone_yaw_rad: float = 0.0,
        drone_ang_vel_rps: np.ndarray | None = None,
        gray_frame: np.ndarray | None = None,
        dynamic_threat_active: bool = True,
    ) -> DodgeCommand:
        """Advance the reflex FSM on ``(sim_time_s, looming)`` and return a DodgeCommand."""
        with timed("reflex", registry=self._timing_registry):
            pos = (
                np.zeros(3, dtype=np.float64)
                if current_pos_m is None
                else np.asarray(current_pos_m, dtype=np.float64).reshape(3)
            )
            if not self._enabled:
                return DodgeCommand(
                    state=ReflexState.IDLE,
                    active=False,
                    triggered_this_step=False,
                    escalated_during_cooldown=False,
                    dodge_direction=None,
                    offset_xyz_m=np.zeros(3, dtype=np.float64),
                    override_target_m=None,
                    wake_interrupt=False,
                    scheduler_discard_event=False,
                    cooldown_blocked_dodge=False,
                )

            if self._state == ReflexState.COOLDOWN and sim_time_s >= self._cooldown_end_time_s:
                self._state = ReflexState.IDLE

            if self._state == ReflexState.DODGING:
                if looming.max_score < self.theta_off:
                    self._below_off_streak += 1
                else:
                    self._below_off_streak = 0

                hold_elapsed = (sim_time_s - self._hold_start_time_s) >= self._cfg.t_hold_s
                hysteresis_cleared = self._below_off_streak >= self._cfg.hysteresis_frames

                if hold_elapsed or hysteresis_cleared:
                    self._state = ReflexState.COOLDOWN
                    self._cooldown_end_time_s = float(sim_time_s) + self._cfg.t_cool_s
                    self._latched_direction = None
                    self._latched_offset_m = np.zeros(3, dtype=np.float64)
                    self._latched_target_m = None
                    # Fall through to COOLDOWN handling below if t_cool_s == 0.
                    if sim_time_s >= self._cooldown_end_time_s:
                        self._state = ReflexState.IDLE
                else:
                    return DodgeCommand(
                        state=self._state,
                        active=True,
                        triggered_this_step=False,
                        escalated_during_cooldown=False,
                        dodge_direction=self._latched_direction,
                        offset_xyz_m=self._latched_offset_m.copy(),
                        override_target_m=(
                            None
                            if self._latched_target_m is None
                            else self._latched_target_m.copy()
                        ),
                        wake_interrupt=False,
                        scheduler_discard_event=False,
                        cooldown_blocked_dodge=False,
                    )

            if self._state == ReflexState.COOLDOWN:
                if looming.max_score > self.escalate_threshold:
                    if self._pitch_roll_suppressed(drone_ang_vel_rps):
                        _LOGGER.debug(
                            "Suppressed Tier 3 cooldown escalation during rapid pitch/roll maneuver at t=%.4fs",
                            sim_time_s,
                        )
                        return self._inactive_command(suppressed_by_ang_rate=True)
                    return self._enter_dodge(
                        looming=looming,
                        sim_time_s=sim_time_s,
                        current_pos_m=pos,
                        drone_yaw_rad=drone_yaw_rad,
                        drone_ang_vel_rps=drone_ang_vel_rps,
                        gray_frame=gray_frame,
                        dynamic_threat_active=dynamic_threat_active,
                        escalated=True,
                    )
                if looming.max_score > self.theta_on:
                    if self._pitch_roll_suppressed(drone_ang_vel_rps):
                        return self._inactive_command(suppressed_by_ang_rate=True)
                    # Cooldown blocks a new dodge, but NOT Tier 2 wakes.
                    return self._inactive_command(
                        wake_interrupt=True,
                        scheduler_discard_event=True,
                        cooldown_blocked_dodge=True,
                    )
                return self._inactive_command()

            # IDLE state
            if looming.max_score > self.theta_on:
                if self._pitch_roll_suppressed(drone_ang_vel_rps):
                    _LOGGER.debug(
                        "Suppressed Tier 3 trigger during rapid pitch/roll maneuver at t=%.4fs",
                        sim_time_s,
                    )
                    return self._inactive_command(suppressed_by_ang_rate=True)
                return self._enter_dodge(
                    looming=looming,
                    sim_time_s=sim_time_s,
                    current_pos_m=pos,
                    drone_yaw_rad=drone_yaw_rad,
                    drone_ang_vel_rps=drone_ang_vel_rps,
                    gray_frame=gray_frame,
                    dynamic_threat_active=dynamic_threat_active,
                    escalated=False,
                )

            return self._inactive_command()
