"""Standalone offline synthetic test harness for Tier 3 LPLC2 looming detection.

Feeds four synthetic 120 Hz grayscale sequences:
1. Expanding dark disc on a bright background (positive trigger case).
2. Receding dark disc on a bright background (negative case).
3. Static textured scene (negative case).
4. Uniformly translating textured scene / camera pan (negative case).

Reports per-sector scores, total score, strongest sector, TimingRegistry reflex
CPU-seconds, and mean / p99 per-frame processing latency vs the 8.33 ms budget.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from etip.config.settings import load_config
from etip.tier3.looming import LoomingResult, Lplc2LoomingDetector
from etip.utils.logging_config import configure_logging_from_config, get_logger
from etip.utils.timing import TimingRegistry


def make_disc_frame(
    height: int,
    width: int,
    radius_px: float,
    center_xy: tuple[float, float] | None = None,
) -> np.ndarray:
    """Render a synthetic dark disc on a bright background."""
    cx = (width - 1) * 0.5 if center_xy is None else center_xy[0]
    cy = (height - 1) * 0.5 if center_xy is None else center_xy[1]
    yy, xx = np.ogrid[:height, :width]
    frame = np.full((height, width), 220, dtype=np.uint8)
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius_px**2
    frame[mask] = 40
    return cv2.GaussianBlur(frame, (3, 3), 0.8)


def make_textured_scene(height: int, width: int, seed: int = 0) -> np.ndarray:
    """Generate a smooth deterministic textured grayscale image."""
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
    return cv2.GaussianBlur(raw, (5, 5), 1.0)


def run_sequence(
    detector: Lplc2LoomingDetector,
    frames: list[np.ndarray],
    dt_s: float,
) -> list[LoomingResult]:
    """Feed a sequence of frames through ``detector`` and return per-frame results."""
    detector.reset()
    results: list[LoomingResult] = []
    for idx, frame in enumerate(frames):
        results.append(detector.process_frame(frame, sim_time_s=idx * dt_s))
    return results


def build_synthetic_cases(
    height: int,
    width: int,
    num_frames: int = 30,
) -> dict[str, list[np.ndarray]]:
    """Build the four canonical offline synthetic looming test sequences."""
    radii_expand = np.linspace(8.0, 24.0, num_frames)
    radii_recede = np.linspace(24.0, 8.0, num_frames)
    tex = make_textured_scene(height, width, seed=123)

    return {
        "expanding_disc": [make_disc_frame(height, width, float(r)) for r in radii_expand],
        "receding_disc": [make_disc_frame(height, width, float(r)) for r in radii_recede],
        "static_texture": [tex.copy() for _ in range(num_frames)],
        "uniform_pan": [np.roll(tex, shift=2 * i, axis=1) for i in range(num_frames)],
    }


def main(argv: list[str] | None = None) -> int:
    """Run the offline looming benchmark and print summary metrics."""
    parser = argparse.ArgumentParser(description="Offline synthetic harness for Tier 3 looming.")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to YAML config.")
    parser.add_argument("--frames", type=int, default=60, help="Frames per synthetic sequence.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    configure_logging_from_config(cfg.logging, log_file="test_looming_offline.log")
    logger = get_logger("scripts.test_looming_offline")

    registry = TimingRegistry()
    detector = Lplc2LoomingDetector(cfg.tier3, timing_registry=registry)
    height = cfg.sim.forward_cam_height
    width = cfg.sim.forward_cam_width
    dt_s = 1.0 / cfg.sim.forward_cam_hz
    budget_ms = dt_s * 1_000.0

    cases = build_synthetic_cases(height=height, width=width, num_frames=args.frames)
    all_times_ms: list[float] = []
    peak_totals: dict[str, float] = {}
    peak_maxes: dict[str, float] = {}

    for name, seq in cases.items():
        results = run_sequence(detector, seq, dt_s=dt_s)
        stats = detector.latency_summary_ms()
        # Skip frame 0 (initial frame has no previous frame).
        valid = results[1:]
        best = max(valid, key=lambda r: r.total_score)
        peak_totals[name] = best.total_score
        peak_maxes[name] = best.max_score
        all_times_ms.append(stats["mean_ms"])
        msg = (
            f"{name:16s} | peak_total={best.total_score:7.4f} peak_max={best.max_score:7.4f} "
            f"strongest={best.strongest_sector:5s} sectors="
            + str({k: round(v, 4) for k, v in best.sector_scores.items()})
            + f" | mean={stats['mean_ms']:.4f}ms p99={stats['p99_ms']:.4f}ms"
        )
        print(msg)
        logger.info(msg)

    # Measure high-sample-count steady-state mean and p99 across 500 frames.
    detector.reset()
    exp_seq = cases["expanding_disc"]
    for i in range(500):
        detector.process_frame(exp_seq[i % len(exp_seq)], sim_time_s=i * dt_s)
    steady = detector.latency_summary_ms()
    reflex_cpu_s = registry.total_s("reflex")

    print(
        f"\nSteady-state (500 frames @ {width}x{height}): "
        f"mean={steady['mean_ms']:.4f} ms, p99={steady['p99_ms']:.4f} ms "
        f"(budget={budget_ms:.2f} ms), reflex_cpu_s={reflex_cpu_s:.4f} s"
    )
    passed = (
        peak_totals["expanding_disc"] > 5.0 * max(
            peak_totals["receding_disc"],
            peak_totals["static_texture"],
            peak_totals["uniform_pan"],
            1e-6,
        )
        and steady["mean_ms"] < budget_ms
    )
    print(f"Checkpoint: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
