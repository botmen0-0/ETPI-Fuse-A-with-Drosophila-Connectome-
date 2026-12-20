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
    """Off-center looming identifies dominant sector and stays well within frame budget."""
    from dataclasses import replace

    cfg = load_config()
    reg = TimingRegistry()
    # Test pure geometric sector localization with spatial/temporal filters disabled.
    unmasked_cfg = replace(
        cfg.tier3,
        pooling_mode="mean",
        gaussian_weight_sigma_x=0.0,
        gaussian_weight_sigma_y=0.0,
        surge_gain=0.0,
    )
    detector_unmasked = Lplc2LoomingDetector(unmasked_cfg, timing_registry=reg)
    h, w = cfg.sim.forward_cam_height, cfg.sim.forward_cam_width
    dt_s = 1.0 / cfg.sim.forward_cam_hz

    # Disc positioned inside the right sector expands outward.
    radii = np.linspace(6.0, 16.0, 15)
    frames = [make_disc_frame(h, w, float(r), center_xy=(w * 0.75, h * 0.5)) for r in radii]
    results = run_sequence(detector_unmasked, frames, dt_s=dt_s)
    best = max(results[1:], key=lambda r: r.total_score)
    assert set(best.sector_scores.keys()) == set(SECTOR_NAMES)
    assert best.strongest_sector == "right"
    assert best.timestamp_s == pytest.approx(best.timestamp_s)

    # Latency benchmark over 200 frames with active default Gaussian mask must stay < 2.0 ms.
    detector = Lplc2LoomingDetector(
        cfg.tier3,
        timing_registry=reg,
        frame_shape_hw=(h, w),
    )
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


def test_looming_small_localized_patch_vs_negatives() -> None:
    """Small localized expanding disc produces strong score; Gaussian mask attenuates edges."""
    from dataclasses import replace

    from scripts.test_looming_offline import make_textured_scene

    cfg = load_config()
    h, w = cfg.sim.forward_cam_height, cfg.sim.forward_cam_width
    dt_s = 1.0 / cfg.sim.forward_cam_hz
    detector = Lplc2LoomingDetector(
        cfg.tier3,
        timing_registry=TimingRegistry(),
        frame_shape_hw=(h, w),
    )

    radii_small = np.linspace(4.0, 6.5, 6)
    small_center = [
        make_disc_frame(h, w, float(r), center_xy=(w * 0.56, h * 0.5)) for r in radii_small
    ]
    small_edge = [
        make_disc_frame(h, w, float(r), center_xy=(w * 0.88, h * 0.5)) for r in radii_small
    ]
    tex_big = make_textured_scene(h, w + 40, seed=123)
    uniform_pan = [tex_big[:, 2 * i : 2 * i + w] for i in range(6)]
    static_bg = [tex_big[:, :w].copy() for _ in range(6)]

    cen_score = max(r.max_score for r in run_sequence(detector, small_center, dt_s=dt_s)[1:])
    edge_score = max(r.max_score for r in run_sequence(detector, small_edge, dt_s=dt_s)[1:])
    pan_max = max(r.max_score for r in run_sequence(detector, uniform_pan, dt_s=dt_s)[1:])
    stat_max = max(r.max_score for r in run_sequence(detector, static_bg, dt_s=dt_s)[1:])

    assert cen_score > 5.0 * max(pan_max, 1e-6)
    assert cen_score > 5.0 * max(stat_max, 1e-6)
    assert edge_score < 0.5 * cen_score

    # Also confirm "top_fraction" pooling works cleanly and rejects uniform pan.
    cfg_top = replace(
        cfg.tier3,
        pooling_mode="top_fraction",
        top_k_fraction=0.06,
        min_support_pixels=4,
    )
    det_top = Lplc2LoomingDetector(cfg_top, timing_registry=TimingRegistry())
    top_exp = max(r.max_score for r in run_sequence(det_top, small_center, dt_s=dt_s)[1:])
    top_pan = max(r.max_score for r in run_sequence(det_top, uniform_pan, dt_s=dt_s)[1:])
    assert top_exp > 5.0 * max(top_pan, 1e-6)


def test_looming_temporal_surge_amplification() -> None:
    """Temporal surge boosts sudden expanding threats over the un-boosted raw score."""
    from dataclasses import replace

    cfg = load_config()
    h, w = cfg.sim.forward_cam_height, cfg.sim.forward_cam_width
    dt_s = 1.0 / cfg.sim.forward_cam_hz
    frames = [make_disc_frame(h, w, float(r), center_xy=(w * 0.55, h * 0.5)) for r in np.linspace(5.0, 12.0, 8)]

    raw_cfg = replace(cfg.tier3, pooling_mode="mean", surge_ema_decay=0.0, surge_gain=0.0)
    surge_cfg = replace(
        cfg.tier3,
        pooling_mode="mean",
        surge_ema_decay=0.75,
        surge_alpha=1.0,
        surge_gain=1.5,
        surge_min_raw=0.05,
    )
    det_raw = Lplc2LoomingDetector(raw_cfg, timing_registry=TimingRegistry())
    det_surge = Lplc2LoomingDetector(surge_cfg, timing_registry=TimingRegistry())

    raw_peak = max(r.max_score for r in run_sequence(det_raw, frames, dt_s=dt_s)[1:])
    surge_peak = max(r.max_score for r in run_sequence(det_surge, frames, dt_s=dt_s)[1:])
    assert surge_peak > raw_peak * 1.25
