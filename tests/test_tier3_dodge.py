"""Unit tests for Tier 3 dodge FSM transitions, escalation clause, and false-trigger logs."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from etip.config.settings import load_config
from etip.tier3.dodge import DodgeCommand, LoomingDodgeController, ReflexState
from etip.tier3.looming import LoomingResult
from etip.utils.timing import TimingRegistry


def _make_looming(
    left: float = 0.0,
    right: float = 0.0,
    up: float = 0.0,
    down: float = 0.0,
    t_s: float = 0.0,
) -> LoomingResult:
    scores = {"left": left, "right": right, "up": up, "down": down}
    strongest = max(scores, key=lambda k: scores[k])
    return LoomingResult(
        sector_scores=scores,
        strongest_sector=strongest,
        total_score=sum(scores.values()),
        max_score=scores[strongest],
        timestamp_s=t_s,
    )


def test_dodge_fsm_trigger_hold_time_cooldown_and_idle() -> None:
    """IDLE -> DODGING (hold t_hold_s) -> COOLDOWN (t_cool_s) -> IDLE."""
    cfg = load_config()
    dodge_cfg = replace(cfg.dodge, theta_on=1.0, theta_off_ratio=0.6, t_hold_s=0.3, t_cool_s=0.5)
    events: list[DodgeCommand] = []
    reg = TimingRegistry()
    ctrl = LoomingDodgeController(dodge_cfg, timing_registry=reg, on_trigger=events.append)

    pos = np.array([2.0, 0.0, 1.0])
    # Below threshold -> stays IDLE
    c0 = ctrl.update(_make_looming(left=0.5, t_s=0.10), sim_time_s=0.10, current_pos_m=pos)
    assert c0.state == ReflexState.IDLE
    assert not c0.active
    assert not c0.wake_interrupt

    # Exceeds theta_on on left -> triggers right dodge + wake + scheduler discard
    c1 = ctrl.update(_make_looming(left=1.5, t_s=0.20), sim_time_s=0.20, current_pos_m=pos)
    assert c1.state == ReflexState.DODGING
    assert c1.active and c1.triggered_this_step
    assert c1.dodge_direction == "right"
    assert c1.wake_interrupt and c1.scheduler_discard_event
    assert c1.override_target_m is not None
    assert np.allclose(c1.override_target_m, [2.0, -dodge_cfg.offset_m, 1.0])
    assert len(events) == 1

    # Mid-hold (0.35s < 0.20 + 0.30): holds latched target even if drone moves
    c2 = ctrl.update(
        _make_looming(left=0.8, t_s=0.35),
        sim_time_s=0.35,
        current_pos_m=np.array([2.1, -0.2, 1.0]),
    )
    assert c2.state == ReflexState.DODGING
    assert c2.active and not c2.triggered_this_step
    assert np.allclose(c2.override_target_m, [2.0, -dodge_cfg.offset_m, 1.0])

    # Hold expires at t = 0.50s -> transitions to COOLDOWN until t = 1.00s
    c3 = ctrl.update(_make_looming(left=0.8, t_s=0.50), sim_time_s=0.50, current_pos_m=pos)
    assert c3.state == ReflexState.COOLDOWN
    assert not c3.active

    # During cooldown, score > theta_on (but <= 2*theta_on) blocks dodge BUT emits wake_interrupt
    c4 = ctrl.update(_make_looming(right=1.4, t_s=0.70), sim_time_s=0.70, current_pos_m=pos)
    assert c4.state == ReflexState.COOLDOWN
    assert not c4.active
    assert c4.cooldown_blocked_dodge is True
    assert c4.wake_interrupt is True

    # After cooldown expires at t = 1.00s -> returns to IDLE
    c5 = ctrl.update(_make_looming(left=0.1, t_s=1.00), sim_time_s=1.00, current_pos_m=pos)
    assert c5.state == ReflexState.IDLE
    assert not c5.active
    assert reg.total_s("reflex") > 0.0


def test_dodge_hysteresis_three_frames_below_off_ends_hold_early() -> None:
    """Hold ends early when max_score stays below theta_off for 3 consecutive frames."""
    cfg = load_config()
    dodge_cfg = replace(cfg.dodge, theta_on=1.0, theta_off_ratio=0.6, t_hold_s=0.3, t_cool_s=0.5)
    ctrl = LoomingDodgeController(dodge_cfg)
    pos = np.array([0.0, 0.0, 1.0])

    ctrl.update(_make_looming(right=1.5, t_s=0.00), sim_time_s=0.00, current_pos_m=pos)
    assert ctrl.state == ReflexState.DODGING

    # 2 frames below theta_off (0.6), then 1 frame at 0.7 resets streak
    ctrl.update(_make_looming(right=0.4, t_s=0.01), sim_time_s=0.01, current_pos_m=pos)
    ctrl.update(_make_looming(right=0.4, t_s=0.02), sim_time_s=0.02, current_pos_m=pos)
    assert ctrl.state == ReflexState.DODGING
    ctrl.update(_make_looming(right=0.7, t_s=0.03), sim_time_s=0.03, current_pos_m=pos)
    assert ctrl.state == ReflexState.DODGING

    # Now 3 consecutive frames below 0.6 -> transitions to COOLDOWN before t_hold_s=0.30
    ctrl.update(_make_looming(right=0.3, t_s=0.04), sim_time_s=0.04, current_pos_m=pos)
    ctrl.update(_make_looming(right=0.3, t_s=0.05), sim_time_s=0.05, current_pos_m=pos)
    c_end = ctrl.update(_make_looming(right=0.3, t_s=0.06), sim_time_s=0.06, current_pos_m=pos)
    assert c_end.state == ReflexState.COOLDOWN
    assert not c_end.active


def test_dodge_cooldown_escalation_and_symmetric_bias() -> None:
    """Escalation clause (> escalate_ratio * theta_on) overrides cooldown; symmetric uses lateral bias."""
    cfg = load_config()
    dodge_cfg = replace(cfg.dodge, theta_on=1.0, escalate_ratio=2.0, t_hold_s=0.1, t_cool_s=0.5)
    ctrl = LoomingDodgeController(dodge_cfg)
    pos = np.array([1.0, 1.0, 1.0])

    # Symmetric expansion across all 4 sectors -> uses default lateral bias ("right")
    c_sym = ctrl.update(
        _make_looming(left=1.50, right=1.48, up=1.49, down=1.47, t_s=0.0),
        sim_time_s=0.0,
        current_pos_m=pos,
    )
    assert c_sym.state == ReflexState.DODGING
    assert c_sym.dodge_direction == "right"

    # End hold at t=0.10 -> COOLDOWN until t=0.60
    ctrl.update(_make_looming(t_s=0.10), sim_time_s=0.10, current_pos_m=pos)
    assert ctrl.state == ReflexState.COOLDOWN

    # Escalation at t=0.20 (2.5 > 2.0 * 1.0) -> allowed during cooldown!
    c_esc = ctrl.update(_make_looming(up=2.5, t_s=0.20), sim_time_s=0.20, current_pos_m=pos)
    assert c_esc.state == ReflexState.DODGING
    assert c_esc.active is True
    assert c_esc.triggered_this_step is True
    assert c_esc.escalated_during_cooldown is True
    assert c_esc.dodge_direction == "down"
    assert c_esc.wake_interrupt and c_esc.scheduler_discard_event
    assert ctrl.escalation_count == 1


def test_false_trigger_logging_causes() -> None:
    """Triggers without an active threat log time, sector, score, and suspected cause."""
    cfg = load_config()
    dodge_cfg = replace(cfg.dodge, theta_on=1.0, t_hold_s=0.05, t_cool_s=0.0)
    ctrl = LoomingDodgeController(dodge_cfg)

    # Cause 1: fast camera motion (high angular rate)
    ctrl.update(
        _make_looming(left=1.3, t_s=0.10),
        sim_time_s=0.10,
        drone_ang_vel_rps=np.array([0.0, 0.0, 1.2]),
        dynamic_threat_active=False,
    )
    ctrl.update(_make_looming(t_s=0.20), sim_time_s=0.20)

    # Cause 2: textured surface (high Laplacian variance) with low angular rate
    rng = np.random.default_rng(0)
    noisy_tex = rng.integers(0, 256, size=(72, 96), dtype=np.uint8)
    ctrl.update(
        _make_looming(right=1.4, t_s=0.30),
        sim_time_s=0.30,
        drone_ang_vel_rps=np.zeros(3),
        gray_frame=noisy_tex,
        dynamic_threat_active=False,
    )
    ctrl.update(_make_looming(t_s=0.40), sim_time_s=0.40)

    # Cause 3: unknown (flat frame, zero angular rate)
    flat = np.full((72, 96), 128, dtype=np.uint8)
    ctrl.update(
        _make_looming(up=1.2, t_s=0.50),
        sim_time_s=0.50,
        drone_ang_vel_rps=np.zeros(3),
        gray_frame=flat,
        dynamic_threat_active=False,
    )

    assert len(ctrl.false_triggers) == 3
    assert ctrl.false_triggers[0].suspected_cause == "fast camera motion"
    assert ctrl.false_triggers[1].suspected_cause == "textured surface"
    assert ctrl.false_triggers[2].suspected_cause == "unknown"


def test_dodge_vertical_floor_clamp_and_pitch_roll_gate() -> None:
    """'up' sector dodge clamps target above floor and high pitch/roll rate suppresses triggers."""
    cfg = load_config()
    min_safe_z = max(cfg.drone.collision_threshold_m, cfg.tier2.sz_min_altitude_m)
    dodge_cfg = replace(cfg.dodge, theta_on=1.0, offset_m=0.50, pitch_roll_gate_rps=1.5)
    ctrl = LoomingDodgeController(dodge_cfg, min_altitude_m=min_safe_z)

    # 1. Rapid pitch maneuver (2.2 rad/s > 1.5) suppresses false looming trigger cleanly.
    suppressed = ctrl.update(
        _make_looming(up=2.2, t_s=0.05),
        sim_time_s=0.05,
        current_pos_m=np.array([2.0, 0.0, 0.45], dtype=np.float64),
        drone_ang_vel_rps=np.array([0.0, 2.2, 0.0], dtype=np.float64),
        dynamic_threat_active=False,
    )
    assert suppressed.state == ReflexState.IDLE
    assert suppressed.active is False
    assert suppressed.triggered_this_step is False
    assert suppressed.wake_interrupt is False
    assert suppressed.suppressed_by_ang_rate is True
    assert ctrl.trigger_count == 0

    # 2. Slow body rate with 'up' sector near floor clamps override target >= max(collision_threshold, sz_min_altitude).
    low_pos = np.array([2.0, 0.0, 0.45], dtype=np.float64)
    cmd = ctrl.update(
        _make_looming(up=2.0, t_s=0.10),
        sim_time_s=0.10,
        current_pos_m=low_pos,
        drone_ang_vel_rps=np.array([0.0, 0.2, 0.0], dtype=np.float64),
    )
    assert cmd.triggered_this_step is True
    assert cmd.dodge_direction == "down"
    assert cmd.override_target_m is not None
    assert cmd.override_target_m[2] == pytest.approx(min_safe_z)
    assert cmd.override_target_m[2] >= min_safe_z
