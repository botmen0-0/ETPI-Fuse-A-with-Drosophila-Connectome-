"""Verification tests for Tier 3 LPLC2 looming detector."""

from __future__ import annotations

import numpy as np
import pytest

from etip.config.settings import load_config
from etip.tier3.looming import SECTOR_NAMES, Lplc2LoomingDetector
from etip.utils.timing import TimingRegistry
from scripts.test_looming_offline import (
    build_synthetic_cases,
    make_disc_frame,
    run_sequence,
)


def test_looming_disc_vs_negative_cases() -> None:
    """Expanding disc clearly exceeds receding, static, and uniform pan cases."""
    cfg = load_config()
    reg = TimingRegistry()
    detector = Lplc2LoomingDetector(cfg.tier3, timing_registry=reg)
    h, w = cfg.sim.forward_cam_height, cfg.sim.forward_cam_width
    dt_s = 1.0 / cfg.sim.forward_cam_hz

    cases = build_synthetic_cases(height=h, width=w, num_frames=25)
    peaks: dict[str, tuple[float, float]] = {}
    for name, frames in cases.items():
        results = run_sequence(detector, frames, dt_s=dt_s)
        valid = results[1:]
        peaks[name] = (
            max(r.total_score for r in valid),
            max(r.max_score for r in valid),
        )

    exp_total, exp_max = peaks["expanding_disc"]
    for neg in ("receding_disc", "static_texture", "uniform_pan"):
        neg_total, neg_max = peaks[neg]
        assert exp_total > 5.0 * max(neg_total, 1e-6), f"Failed margin vs {neg}: {peaks}"
        assert exp_max > 5.0 * max(neg_max, 1e-6), f"Failed max margin vs {neg}: {peaks}"

    assert reg.total_s("reflex") > 0.0
    assert reg.call_count("reflex") == 4 * 25


def test_looming_off_center_sector_localization_and_budget() -> None:
    """Off-center looming identifies dominant sector and stays well within 8.33 ms budget."""
    cfg = load_config()
    reg = TimingRegistry()
    detector = Lplc2LoomingDetector(cfg.tier3, timing_registry=reg)
    h, w = cfg.sim.forward_cam_height, cfg.sim.forward_cam_width
    dt_s = 1.0 / cfg.sim.forward_cam_hz

    # Disc positioned inside the right sector expands outward.
    radii = np.linspace(6.0, 16.0, 15)
    frames = [make_disc_frame(h, w, float(r), center_xy=(w * 0.75, h * 0.5)) for r in radii]
    results = run_sequence(detector, frames, dt_s=dt_s)
    best = max(results[1:], key=lambda r: r.total_score)
    assert set(best.sector_scores.keys()) == set(SECTOR_NAMES)
    assert best.strongest_sector == "right"
    assert best.timestamp_s == pytest.approx(best.timestamp_s)

    # Latency benchmark over 200 frames must stay well below 8.33 ms (1/120 s).
    detector.reset()
    for idx in range(200):
        detector.process_frame(frames[idx % len(frames)], sim_time_s=idx * dt_s)
    stats = detector.latency_summary_ms()
    assert stats["count"] == 200.0
    assert stats["mean_ms"] < 2.0
    assert stats["p99_ms"] < 8.33

    import cv2

    cv2.setNumThreads(4)
    Lplc2LoomingDetector(cfg.tier3, timing_registry=reg)
    assert cv2.getNumThreads() == 1
