"""CLI script to tune dodge.theta_on via no-threat control and threat sweeps."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from etip.config.settings import DEFAULT_CONFIG_PATH, EtipConfig, load_config
from etip.sim.env import EtipSimEnv, TargetCommand
from etip.sim.scenarios import build_scenario, spawn_scenario
from etip.tier3.dodge import LoomingDodgeController
from etip.tier3.looming import LoomingResult, Lplc2LoomingDetector
from etip.utils.logging_config import configure_logging_from_config, get_logger
from etip.utils.timing import TimingRegistry

_DEFAULT_CANDIDATES: tuple[float, ...] = (
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.75,
    0.85,
    0.90,
    0.95,
    1.00,
    1.10,
    1.30,
    1.60,
    2.00,
)


@dataclass(frozen=True)
class _RecordedFrame:
    sim_time_s: float
    looming: LoomingResult
    gray_frame: np.ndarray
    pos_m: np.ndarray
    yaw_rad: float
    ang_vel_rps: np.ndarray


@dataclass(frozen=True)
class _RecordedRun:
    scenario: str
    speed_mps: float
    seed: int
    duration_s: float
    frames: tuple[_RecordedFrame, ...]
    threat_windows_s: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class ThetaSweepRow:
    """Evaluated metrics for one candidate ``theta_on`` threshold."""

    theta_on: float
    false_trigger_trial_rate: float
    false_triggers_total: int
    detection_rate_by_speed: dict[float, float]
    lead_time_by_speed_s: dict[float, float]


def _capture_episode_frames(
    cfg: EtipConfig,
    scenario: str,
    speed_mps: float,
    seed: int,
    duration_s: float,
    detector: Lplc2LoomingDetector,
) -> _RecordedRun:
    """Simulate one corridor flight and record 120 Hz looming outputs and drone poses."""
    nominal_speed = min(1.8, cfg.drone.max_speed_mps)
    spec = build_scenario(
        scenario_type=scenario,
        speed_mps=speed_mps,
        seed=seed,
        cfg=cfg,
        nominal_drone_speed_mps=nominal_speed,
    )
    threat_windows = tuple(
        (
            sph.launch_time_s,
            sph.launch_time_s + cfg.scenario.warning_distance_m / float(speed_mps),
        )
        for sph in spec.dynamic_spheres
    )

    detector.reset()
    recorded: list[_RecordedFrame] = []
    total_steps = int(round(duration_s * cfg.sim.physics_hz))

    with EtipSimEnv(cfg) as env:
        env.reset(seed=seed)
        world = spawn_scenario(env.client_id, spec)
        for step_idx in range(total_steps):
            t_s = (step_idx + 1) / float(cfg.sim.physics_hz)
            target_x = min(float(spec.goal_pos_m[0]), nominal_speed * t_s)
            vel_x = nominal_speed if target_x < float(spec.goal_pos_m[0]) else 0.0
            cmd = TargetCommand(
                position_m=np.array([target_x, 0.0, cfg.sim.flight_altitude_m], dtype=np.float64),
                velocity_mps=np.array([vel_x, 0.0, 0.0], dtype=np.float64),
            )
            state = env.step(cmd)
            world.step(state.sim_time_s)
            if env.is_forward_frame_tick:
                gray = env.get_forward_frame()
                looming = detector.process_frame(gray, state.sim_time_s)
                recorded.append(
                    _RecordedFrame(
                        sim_time_s=state.sim_time_s,
                        looming=looming,
                        gray_frame=gray.copy(),
                        pos_m=state.position_m.copy(),
                        yaw_rad=float(state.rpy_rad[2]),
                        ang_vel_rps=state.ang_vel_rps.copy(),
                    )
                )

    return _RecordedRun(
        scenario=scenario,
        speed_mps=speed_mps,
        seed=seed,
        duration_s=duration_s,
        frames=tuple(recorded),
        threat_windows_s=threat_windows,
    )


def _evaluate_candidate(
    cfg: EtipConfig,
    theta_on: float,
    control_runs: list[_RecordedRun],
    threat_runs: list[_RecordedRun],
) -> ThetaSweepRow:
    """Replay control and threat runs with a candidate ``theta_on``."""
    dodge_cfg = replace(cfg.dodge, theta_on=float(theta_on))

    false_trials = 0
    false_total = 0
    for run in control_runs:
        ctrl = LoomingDodgeController(dodge_cfg, enabled=True)
        for frame in run.frames:
            ctrl.update(
                looming=frame.looming,
                sim_time_s=frame.sim_time_s,
                current_pos_m=frame.pos_m,
                drone_yaw_rad=frame.yaw_rad,
                drone_ang_vel_rps=frame.ang_vel_rps,
                gray_frame=frame.gray_frame,
                dynamic_threat_active=False,
            )
        if ctrl.trigger_count > 0:
            false_trials += 1
        false_total += ctrl.trigger_count

    false_rate = false_trials / float(len(control_runs)) if control_runs else 0.0

    by_speed_detected: dict[float, list[bool]] = {s: [] for s in cfg.experiment.speeds_mps}
    by_speed_lead: dict[float, list[float]] = {s: [] for s in cfg.experiment.speeds_mps}

    for run in threat_runs:
        ctrl = LoomingDodgeController(dodge_cfg, enabled=True)
        triggers_t: list[float] = []
        for frame in run.frames:
            active_now = any(t0 <= frame.sim_time_s <= t1 for t0, t1 in run.threat_windows_s)
            cmd = ctrl.update(
                looming=frame.looming,
                sim_time_s=frame.sim_time_s,
                current_pos_m=frame.pos_m,
                drone_yaw_rad=frame.yaw_rad,
                drone_ang_vel_rps=frame.ang_vel_rps,
                gray_frame=frame.gray_frame,
                dynamic_threat_active=active_now,
            )
            if cmd.triggered_this_step:
                triggers_t.append(frame.sim_time_s)

        for t_launch, t_arrive in run.threat_windows_s:
            window_hits = [t for t in triggers_t if t_launch <= t <= t_arrive]
            if window_hits:
                by_speed_detected[run.speed_mps].append(True)
                by_speed_lead[run.speed_mps].append(t_arrive - window_hits[0])
            else:
                by_speed_detected[run.speed_mps].append(False)

    det_rate = {
        spd: (sum(vals) / float(len(vals)) if vals else 0.0)
        for spd, vals in by_speed_detected.items()
    }
    lead_mean = {
        spd: (float(np.mean(vals)) if vals else 0.0)
        for spd, vals in by_speed_lead.items()
    }
    return ThetaSweepRow(
        theta_on=float(theta_on),
        false_trigger_trial_rate=false_rate,
        false_triggers_total=false_total,
        detection_rate_by_speed=det_rate,
        lead_time_by_speed_s=lead_mean,
    )


def _select_recommended_theta(rows: list[ThetaSweepRow]) -> float:
    """Pick smallest theta_on achieving near-zero false triggers with best 5 m/s detection."""
    min_false = min(r.false_trigger_trial_rate for r in rows)
    clean_rows = [r for r in rows if r.false_trigger_trial_rate <= min_false + 1e-9]
    target_speed = 5.0
    best = max(
        clean_rows,
        key=lambda r: (
            r.detection_rate_by_speed.get(target_speed, 0.0),
            r.lead_time_by_speed_s.get(target_speed, 0.0),
            -r.theta_on,
        ),
    )
    return best.theta_on


def _save_plots(rows: list[ThetaSweepRow], chosen_theta: float, out_dir: Path) -> tuple[Path, Path]:
    """Render and save false-trigger and threat-detection sweep figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    thetas = [r.theta_on for r in rows]
    false_rates = [r.false_trigger_trial_rate for r in rows]

    fig1, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.plot(thetas, false_rates, marker="o", linewidth=2, label="False-trigger trial rate")
    ax1.axvline(chosen_theta, color="green", linestyle="--", label=f"Chosen theta_on={chosen_theta:.2f}")
    ax1.set_xlabel("theta_on")
    ax1.set_ylabel("False-Trigger Rate (fraction of control runs)")
    ax1.set_title("No-Threat Static Corridor Control: False-Trigger Rate vs theta_on")
    ax1.set_ylim(-0.05, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    fig1.tight_layout()
    false_plot_path = out_dir / "false_trigger_rate_vs_theta.png"
    fig1.savefig(false_plot_path, dpi=150)
    plt.close(fig1)

    fig2, (ax_det, ax_lead) = plt.subplots(2, 1, figsize=(7.5, 6.8), sharex=True)
    speeds = sorted(rows[0].detection_rate_by_speed.keys())
    for spd in speeds:
        det_vals = [r.detection_rate_by_speed[spd] for r in rows]
        lead_vals = [r.lead_time_by_speed_s[spd] for r in rows]
        ax_det.plot(thetas, det_vals, marker="o", linewidth=2, label=f"{spd:.0f} m/s")
        ax_lead.plot(thetas, lead_vals, marker="s", linewidth=2, label=f"{spd:.0f} m/s")

    for ax in (ax_det, ax_lead):
        ax.axvline(chosen_theta, color="green", linestyle="--", label=f"theta_on={chosen_theta:.2f}")
        ax.grid(True, alpha=0.3)
        ax.legend()

    ax_det.set_ylabel("Detection Rate")
    ax_det.set_ylim(-0.05, 1.05)
    ax_det.set_title("Dynamic Threat Detection Rate & Lead Time vs theta_on")
    ax_lead.set_xlabel("theta_on")
    ax_lead.set_ylabel("Mean Detection Lead Time (s)")
    fig2.tight_layout()
    threat_plot_path = out_dir / "threat_detection_vs_theta.png"
    fig2.savefig(threat_plot_path, dpi=150)
    plt.close(fig2)

    return false_plot_path, threat_plot_path


def _write_theta_to_yaml(theta_on: float, config_path: Path) -> None:
    """Update ``dodge.theta_on`` in YAML while preserving existing comments."""
    text = config_path.read_text(encoding="utf-8")
    updated, count = re.subn(
        r"(^\s*theta_on:\s*)([0-9.eE+-]+)",
        rf"\g<1>{theta_on:.2f}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise RuntimeError(f"Could not locate dodge.theta_on in {config_path}")
    config_path.write_text(updated, encoding="utf-8")


def tune_theta_on(
    cfg: EtipConfig,
    candidates: tuple[float, ...],
    n_control_seeds: int = 5,
    n_threat_seeds: int = 3,
    output_dir: Path | None = None,
    save_to_config: bool = True,
    config_path: Path | None = None,
) -> float:
    """Run no-threat control and threat sweeps, plot curves, and save recommended theta_on."""
    logger = get_logger("scripts.tune_theta")
    control_reg = TimingRegistry()
    control_det = Lplc2LoomingDetector(cfg.tier3, timing_registry=control_reg)

    control_seeds = tuple(range(n_control_seeds))
    control_runs = [
        _capture_episode_frames(
            cfg=cfg,
            scenario="static_corridor",
            speed_mps=5.0,
            seed=seed,
            duration_s=5.0,
            detector=control_det,
        )
        for seed in control_seeds
    ]
    control_flight_s = sum(r.duration_s for r in control_runs)
    cruise_cpu_s = control_reg.total_s("reflex")
    cruise_cpu_pct = control_reg.cpu_percent(control_flight_s)

    threat_det = Lplc2LoomingDetector(cfg.tier3, timing_registry=TimingRegistry())
    threat_runs: list[_RecordedRun] = []
    for spd in cfg.experiment.speeds_mps:
        for seed in range(n_threat_seeds):
            threat_runs.append(
                _capture_episode_frames(
                    cfg=cfg,
                    scenario="dynamic_crossing",
                    speed_mps=spd,
                    seed=seed,
                    duration_s=5.5,
                    detector=threat_det,
                )
            )

    rows = [
        _evaluate_candidate(cfg, theta, control_runs, threat_runs)
        for theta in sorted(candidates)
    ]
    chosen = _select_recommended_theta(rows)

    out_dir = output_dir if output_dir is not None else Path(cfg.logging.results_dir) / "theta_tuning"
    false_plot, threat_plot = _save_plots(rows, chosen, out_dir)
    sweep_json = out_dir / "theta_sweep.json"
    sweep_payload = [
        {
            **asdict(r),
            "detection_rate_by_speed": {str(k): v for k, v in r.detection_rate_by_speed.items()},
            "lead_time_by_speed_s": {str(k): v for k, v in r.lead_time_by_speed_s.items()},
            "chosen_theta_on": chosen,
        }
        for r in rows
    ]
    sweep_json.write_text(json.dumps(sweep_payload, indent=2), encoding="utf-8")

    target_yaml = config_path if config_path is not None else DEFAULT_CONFIG_PATH
    if save_to_config:
        _write_theta_to_yaml(chosen, target_yaml)

    print(
        f"No-threat control: N={len(control_runs)}, seeds={list(control_seeds)}, "
        f"reflex_cruise_cpu={cruise_cpu_s:.4f}s / {control_flight_s:.1f}s ({cruise_cpu_pct:.3f}%)"
    )
    for r in rows:
        det_str = ", ".join(
            f"{spd:.0f}m/s:det={r.detection_rate_by_speed[spd]:.2f}/lead={r.lead_time_by_speed_s[spd]:.3f}s"
            for spd in sorted(r.detection_rate_by_speed.keys())
        )
        line = (
            f"theta_on={r.theta_on:4.2f} | false_rate={r.false_trigger_trial_rate:.2f} "
            f"(triggers={r.false_triggers_total:2d}) | {det_str}"
        )
        print(line)
        logger.info(line)

    print(f"Recommended theta_on: {chosen:.2f} (saved={save_to_config} -> {target_yaml})")
    print(f"Saved plots: {false_plot}, {threat_plot} | Sweep JSON: {sweep_json}")
    return chosen


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and execute the theta_on calibration sweep."""
    parser = argparse.ArgumentParser(description="Tune Tier 3 looming reflex threshold theta_on.")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to YAML config.")
    parser.add_argument(
        "--candidates",
        type=float,
        nargs="+",
        default=list(_DEFAULT_CANDIDATES),
        help="Candidate theta_on values to evaluate.",
    )
    parser.add_argument("--control-seeds", type=int, default=5, help="Number of static control seeds.")
    parser.add_argument("--threat-seeds", type=int, default=3, help="Number of threat seeds per speed.")
    parser.add_argument("--no-save", action="store_true", help="Do not overwrite default.yaml.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    configure_logging_from_config(cfg.logging, log_file="tune_theta.log")
    tune_theta_on(
        cfg=cfg,
        candidates=tuple(args.candidates),
        n_control_seeds=args.control_seeds,
        n_threat_seeds=args.threat_seeds,
        save_to_config=not args.no_save,
        config_path=args.config,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
