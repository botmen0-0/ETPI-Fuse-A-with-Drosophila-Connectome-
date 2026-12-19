"""Rendering rate acceptance test for ETIP forward (120 Hz) and downward cameras."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pybullet as p

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from etip.config.settings import EtipConfig, load_config
from etip.sim.env import EtipSimEnv, TargetCommand
from etip.utils.logging_config import configure_logging_from_config, get_logger


@dataclass(frozen=True)
class CameraRateReport:
    """Measured rendering rate and real-time factor acceptance metrics."""

    sim_time_s: float
    wall_time_s: float
    rtf: float
    min_rtf: float
    frames_expected: int
    frames_obtained: int
    dropped_frames: int
    mean_render_ms: float
    passed: bool
    forward_sample_path: Path | None
    downward_sample_path: Path | None


def _populate_visual_reference_props(client_id: int, altitude_m: float) -> None:
    """Add a forward obstacle box and ground color markers for visual frame verification."""
    box_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.25, 0.25, 0.6], physicsClientId=client_id)
    box_vis = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=[0.25, 0.25, 0.6],
        rgbaColor=[0.85, 0.25, 0.15, 1.0],
        physicsClientId=client_id,
    )
    p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=box_col,
        baseVisualShapeIndex=box_vis,
        basePosition=[2.2, 0.0, altitude_m],
        physicsClientId=client_id,
    )

    marker_specs = (
        ([0.0, 0.0, 0.015], [0.15, 0.75, 0.25, 1.0]),
        ([0.45, 0.25, 0.015], [0.15, 0.35, 0.90, 1.0]),
        ([0.45, -0.25, 0.015], [0.95, 0.80, 0.10, 1.0]),
    )
    for pos, rgba in marker_specs:
        vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=0.18,
            length=0.02,
            rgbaColor=rgba,
            physicsClientId=client_id,
        )
        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=vis,
            basePosition=pos,
            physicsClientId=client_id,
        )


def run_camera_rate_acceptance(
    cfg: EtipConfig,
    duration_s: float | None = None,
    min_rtf: float | None = None,
    save_frames_dir: Path | None = None,
) -> CameraRateReport:
    """Run ``duration_s`` simulated seconds with forward camera at configured 120 Hz cadence."""
    logger = get_logger("scripts.accept_camera_rate")
    sim_duration_s = duration_s if duration_s is not None else cfg.sim.acceptance_duration_s
    rtf_floor = min_rtf if min_rtf is not None else cfg.sim.min_rtf

    total_physics_steps = int(round(sim_duration_s * cfg.sim.physics_hz))
    frames_expected = total_physics_steps // cfg.sim.forward_cam_every_n_steps
    expected_fwd_shape = (cfg.sim.forward_cam_height, cfg.sim.forward_cam_width)

    frames_obtained = 0
    render_ns_total = 0
    sample_forward: np.ndarray | None = None
    sample_downward: np.ndarray | None = None

    with EtipSimEnv(cfg) as env:
        env.reset(seed=cfg.experiment.master_seed)
        _populate_visual_reference_props(env.client_id, cfg.sim.flight_altitude_m)

        mid_step = total_physics_steps // 2
        wall_start_ns = time.perf_counter_ns()
        for step_idx in range(total_physics_steps):
            t_target = (step_idx + 1) / float(cfg.sim.physics_hz)
            # Gentle 0.05 m/s cruise toward the reference box while holding altitude.
            target_x = min(0.6, 0.06 * t_target)
            cmd = TargetCommand(
                position_m=np.array([target_x, 0.0, cfg.sim.flight_altitude_m], dtype=np.float64),
                velocity_mps=np.array([0.06 if target_x < 0.6 else 0.0, 0.0, 0.0], dtype=np.float64),
            )
            env.step(cmd)

            if env.is_forward_frame_tick:
                t_ren0 = time.perf_counter_ns()
                frame = env.get_forward_frame()
                render_ns_total += time.perf_counter_ns() - t_ren0
                if frame.shape == expected_fwd_shape and frame.dtype == np.uint8:
                    frames_obtained += 1
                    if step_idx >= mid_step and sample_forward is None:
                        sample_forward = frame.copy()

            if step_idx == mid_step:
                sample_downward = env.get_downward_frame().copy()

        wall_time_s = (time.perf_counter_ns() - wall_start_ns) / 1_000_000_000.0
        sim_time_s = env.sim_time

    dropped_frames = frames_expected - frames_obtained
    rtf = sim_time_s / wall_time_s if wall_time_s > 0.0 else 0.0
    mean_render_ms = (
        (render_ns_total / float(frames_obtained)) / 1_000_000.0
        if frames_obtained > 0
        else 0.0
    )
    passed = (dropped_frames == 0) and (rtf >= rtf_floor)

    fwd_path: Path | None = None
    down_path: Path | None = None
    if save_frames_dir is not None:
        save_frames_dir.mkdir(parents=True, exist_ok=True)
        if sample_forward is not None:
            fwd_path = save_frames_dir / "sample_forward_gray.png"
            cv2.imwrite(str(fwd_path), sample_forward)
        if sample_downward is not None:
            down_path = save_frames_dir / "sample_downward_rgb.png"
            cv2.imwrite(str(down_path), cv2.cvtColor(sample_downward, cv2.COLOR_RGB2BGR))

    logger.info(
        "Camera acceptance: expected=%d obtained=%d dropped=%d wall=%.3fs rtf=%.3f mean_render=%.3fms passed=%s",
        frames_expected,
        frames_obtained,
        dropped_frames,
        wall_time_s,
        rtf,
        mean_render_ms,
        passed,
    )

    return CameraRateReport(
        sim_time_s=sim_time_s,
        wall_time_s=wall_time_s,
        rtf=rtf,
        min_rtf=rtf_floor,
        frames_expected=frames_expected,
        frames_obtained=frames_obtained,
        dropped_frames=dropped_frames,
        mean_render_ms=mean_render_ms,
        passed=passed,
        forward_sample_path=fwd_path,
        downward_sample_path=down_path,
    )


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run the 120 Hz camera-rate acceptance test."""
    parser = argparse.ArgumentParser(description="Verify ETIP camera rendering rate and RTF.")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to YAML config.")
    parser.add_argument("--duration", type=float, default=None, help="Simulated test duration (s).")
    parser.add_argument("--min-rtf", type=float, default=None, help="Minimum acceptable RTF floor.")
    parser.add_argument(
        "--save-frames-dir",
        type=Path,
        default=Path("logs/camera_samples"),
        help="Directory to write sample forward & downward PNGs.",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    configure_logging_from_config(cfg.logging, log_file="accept_camera_rate.log")
    report = run_camera_rate_acceptance(
        cfg=cfg,
        duration_s=args.duration,
        min_rtf=args.min_rtf,
        save_frames_dir=args.save_frames_dir,
    )

    print(f"Simulated time      : {report.sim_time_s:.2f} s")
    print(f"Wall time           : {report.wall_time_s:.3f} s")
    print(f"Real-Time Factor    : {report.rtf:.3f} (floor: {report.min_rtf:.2f})")
    print(f"Frames expected     : {report.frames_expected}")
    print(f"Frames obtained     : {report.frames_obtained}")
    print(f"Dropped frames      : {report.dropped_frames}")
    print(f"Mean render / frame : {report.mean_render_ms:.3f} ms")
    if report.forward_sample_path is not None:
        print(f"Forward sample      : {report.forward_sample_path}")
    if report.downward_sample_path is not None:
        print(f"Downward sample     : {report.downward_sample_path}")

    if report.passed:
        print("Result: PASS")
        return 0

    print("Result: FAIL")
    print(
        "Recommendation: lower forward camera resolution "
        "(sim.forward_cam_width / sim.forward_cam_height, e.g. 64x48) "
        "or reduce capture rate by increasing sim.forward_cam_every_n_steps "
        "(e.g. from 2 to 3 or 4) in etip/config/default.yaml."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
