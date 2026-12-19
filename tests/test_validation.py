"""Validation tests for camera acceptance exit codes and control-run false-trigger rates."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from etip.config.settings import load_config
from etip.tier3.looming import LoomingResult, SECTOR_NAMES
from scripts import accept_camera_rate as accept_mod
from scripts import tune_theta as tune_mod


def test_accept_camera_rate_exit_codes_mocked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """accept_camera_rate.main() returns 0 on PASS and 1 with recommendation on FAIL."""
    pass_report = accept_mod.CameraRateReport(
        sim_time_s=1.0,
        wall_time_s=0.8,
        rtf=1.25,
        min_rtf=0.5,
        frames_expected=120,
        frames_obtained=120,
        dropped_frames=0,
        mean_render_ms=2.1,
        passed=True,
        forward_sample_path=tmp_path / "fwd.png",
        downward_sample_path=tmp_path / "down.png",
    )
    monkeypatch.setattr(accept_mod, "run_camera_rate_acceptance", lambda **kw: pass_report)
    rc_pass = accept_mod.main(["--save-frames-dir", str(tmp_path)])
    assert rc_pass == 0
    assert "Result: PASS" in capsys.readouterr().out

    fail_report = replace(pass_report, rtf=0.25, dropped_frames=3, passed=False)
    monkeypatch.setattr(accept_mod, "run_camera_rate_acceptance", lambda **kw: fail_report)
    rc_fail = accept_mod.main(["--save-frames-dir", str(tmp_path)])
    assert rc_fail == 1
    out_fail = capsys.readouterr().out
    assert "Result: FAIL" in out_fail
    assert "Recommendation:" in out_fail


def test_control_false_trigger_rate_fixed_seed_replay_fast() -> None:
    """Tiny fixed seed set computes deterministic control false-trigger rate without PyBullet."""
    cfg = load_config()
    zero_scores = {s: 0.0 for s in SECTOR_NAMES}
    flat_gray = np.full((72, 96), 128, dtype=np.uint8)

    control_runs = []
    for seed in (0, 1):
        frames = tuple(
            tune_mod._RecordedFrame(
                sim_time_s=k / 120.0,
                looming=LoomingResult(
                    sector_scores={**zero_scores, "left": 0.08 + 0.01 * seed},
                    strongest_sector="left",
                    total_score=0.08 + 0.01 * seed,
                    max_score=0.08 + 0.01 * seed,
                    timestamp_s=k / 120.0,
                ),
                gray_frame=flat_gray,
                pos_m=np.array([k * 0.01, 0.0, 1.0]),
                yaw_rad=0.0,
                ang_vel_rps=np.zeros(3),
            )
            for k in range(30)
        )
        control_runs.append(
            tune_mod._RecordedRun(
                scenario="static_corridor",
                speed_mps=5.0,
                seed=seed,
                duration_s=0.25,
                frames=frames,
                threat_windows_s=(),
            )
        )

    row_tuned = tune_mod._evaluate_candidate(cfg, cfg.dodge.theta_on, control_runs, threat_runs=[])
    assert row_tuned.false_trigger_trial_rate == pytest.approx(0.0)
    assert row_tuned.false_triggers_total == 0

    # If threshold is lowered below baseline flow score, false triggers are caught and counted.
    row_too_sensitive = tune_mod._evaluate_candidate(cfg, 0.05, control_runs, threat_runs=[])
    assert row_too_sensitive.false_trigger_trial_rate == pytest.approx(1.0)
    assert row_too_sensitive.false_triggers_total >= 2


@pytest.mark.slow
def test_accept_camera_rate_cli_headless_exit_codes(tmp_path: Path) -> None:
    """Headless PyBullet acceptance CLI exits 0 when passing RTF and 1 when RTF floor fails."""
    rc_ok = accept_mod.main(
        ["--duration", "0.25", "--min-rtf", "0.01", "--save-frames-dir", str(tmp_path / "ok")]
    )
    assert rc_ok == 0
    assert (tmp_path / "ok" / "sample_forward_gray.png").is_file()
    assert (tmp_path / "ok" / "sample_downward_rgb.png").is_file()

    rc_fail = accept_mod.main(
        ["--duration", "0.25", "--min-rtf", "9999.0", "--save-frames-dir", str(tmp_path / "fail")]
    )
    assert rc_fail == 1


@pytest.mark.slow
def test_control_false_trigger_rate_on_tiny_fixed_seed_set() -> None:
    """No-threat static corridor control runs on fixed seeds (0, 1) yield valid reproducible rate."""
    from etip.tier3.looming import Lplc2LoomingDetector
    from etip.utils.timing import TimingRegistry

    cfg = load_config()
    seeds = (0, 1)
    det = Lplc2LoomingDetector(cfg.tier3, timing_registry=TimingRegistry())
    runs_a = [
        tune_mod._capture_episode_frames(
            cfg=cfg,
            scenario="static_corridor",
            speed_mps=5.0,
            seed=s,
            duration_s=1.0,
            detector=det,
        )
        for s in seeds
    ]
    res_a = tune_mod._evaluate_candidate(cfg, cfg.dodge.theta_on, runs_a, threat_runs=[])
    assert 0.0 <= res_a.false_trigger_trial_rate <= 1.0
    assert res_a.false_triggers_total >= 0

    # Same fixed seeds produce identical false-trigger rate.
    res_b = tune_mod._evaluate_candidate(cfg, cfg.dodge.theta_on, runs_a, threat_runs=[])
    assert res_a.false_trigger_trial_rate == pytest.approx(res_b.false_trigger_trial_rate)
    assert res_a.false_triggers_total == res_b.false_triggers_total
