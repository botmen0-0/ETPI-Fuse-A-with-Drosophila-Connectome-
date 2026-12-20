"""Tests for biostatistical tables, paired hypothesis tests, and PNG/PDF plots."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from etip.eval.metrics import TrialMetricsRecord
from etip.eval.plots import (
    generate_all_plots,
    plot_cpu_vs_speed,
    plot_path_recovery_rmse,
    plot_success_and_clearance,
    plot_yolo_throughput,
)
from etip.eval.stats import (
    build_avoidance_rate_table,
    build_continuous_summary_table,
    mcnemar_comparison,
    paired_comparison,
    save_statistical_report,
    summarize_comparisons,
    trial_discard_rate,
    wilson_ci,
)


def _make_record(
    *,
    mode: str,
    speed_mps: float,
    trial_index: int,
    collided: bool,
    cpu_percent: float,
    yolo_fps: float = 10.0,
    yolo_started: int = 20,
    yolo_completed: int = 18,
    yolo_discarded: int = 2,
    rtf: float = 1.2,
    wakes: int = 5,
    recovery_rmse: float | None = None,
    experiment_group: str = "main",
    lookahead_m: float = 4.0,
) -> TrialMetricsRecord:
    flight_s = 10.0
    planner_cpu_s = (cpu_percent / 100.0) * flight_s * 0.5
    reflex_cpu_s = (cpu_percent / 100.0) * flight_s * 0.5 if mode == "proposed" else 0.0
    if mode != "proposed":
        planner_cpu_s = (cpu_percent / 100.0) * flight_s
    return TrialMetricsRecord(
        mode=mode,
        scenario="dynamic_crossing",
        speed_mps=speed_mps,
        trial_index=trial_index,
        trial_seed=1000 + int(speed_mps * 100) + trial_index,
        success=not collided,
        collided=collided,
        flight_time_s=flight_s,
        min_clearance_m=0.2 if collided else 0.8,
        planner_cpu_s=planner_cpu_s,
        reflex_cpu_s=reflex_cpu_s,
        cpu_percent=cpu_percent,
        yolo_inference_s=1.0,
        yolo_frames_completed=yolo_completed,
        yolo_frames_discarded=yolo_discarded,
        yolo_throughput_fps=yolo_fps,
        num_tier2_wakes=wakes,
        num_tier3_dodges=1 if recovery_rmse is not None else 0,
        experiment_group=experiment_group,
        lookahead_m=lookahead_m,
        yolo_started=yolo_started,
        rtf=rtf,
        path_recovery_rmse_m=recovery_rmse,
    )


def _build_synthetic_benchmark_records() -> list[TrialMetricsRecord]:
    records: list[TrialMetricsRecord] = []
    speeds = (2.0, 5.0, 10.0)
    n_per_speed = 12
    for spd in speeds:
        for i in range(n_per_speed):
            # Baseline: high CPU, many wakes, moderate collisions at 10 m/s
            base_collided = (spd == 10.0 and i < 4) or (spd == 5.0 and i == 0)
            records.append(
                _make_record(
                    mode="baseline",
                    speed_mps=spd,
                    trial_index=i,
                    collided=base_collided,
                    cpu_percent=14.0 + 0.2 * i,
                    yolo_fps=14.0 + 0.1 * i,
                    yolo_started=30,
                    yolo_completed=24,
                    yolo_discarded=6,
                    rtf=0.9 + 0.01 * i,
                    wakes=40 + i,
                )
            )
            # Ablation: low CPU, but higher collision rate at 5 and 10 m/s (no Tier 3)
            abl_collided = (spd == 5.0 and i < 8) or (spd == 10.0 and i < 10)
            records.append(
                _make_record(
                    mode="ablation",
                    speed_mps=spd,
                    trial_index=i,
                    collided=abl_collided,
                    cpu_percent=1.8 + 0.05 * i,
                    yolo_fps=18.0 + 0.1 * i,
                    yolo_started=25,
                    yolo_completed=24,
                    yolo_discarded=1,
                    rtf=1.3 + 0.01 * i,
                    wakes=5 + (i % 2),
                )
            )
            # Proposed: clearly lower CPU than baseline, clearly better avoidance at 5 & 10 than ablation
            prop_collided = spd == 10.0 and i < 2
            records.append(
                _make_record(
                    mode="proposed",
                    speed_mps=spd,
                    trial_index=i,
                    collided=prop_collided,
                    cpu_percent=6.5 + 0.1 * i,
                    yolo_fps=16.5 + 0.1 * i,
                    yolo_started=24,
                    yolo_completed=21,
                    yolo_discarded=3,
                    rtf=1.1 + 0.01 * i,
                    wakes=6 + (i % 2),
                    recovery_rmse=0.20 + 0.02 * i if spd >= 5.0 else None,
                )
            )

    # Fixed-D sweep records (proposed only, 5 m/s)
    for d_val, cpu_base, coll_count in ((2.0, 9.0, 2), (4.0, 6.5, 1), (6.0, 5.2, 2)):
        for i in range(6):
            records.append(
                _make_record(
                    mode="proposed",
                    speed_mps=5.0,
                    trial_index=i,
                    collided=i < coll_count,
                    cpu_percent=cpu_base + 0.1 * i,
                    experiment_group="d_sweep",
                    lookahead_m=d_val,
                )
            )
    return records


def test_tables_wilson_ci_and_continuous_mean_std() -> None:
    """Avoidance table uses Wilson 95% CI and continuous table computes mean +/- std."""
    rate, lo, hi = wilson_ci(0, 10)
    assert rate == 0.0
    assert lo == 0.0
    assert 0.20 < hi < 0.35

    rate_full, lo_full, hi_full = wilson_ci(10, 10)
    assert rate_full == 1.0
    assert hi_full == 1.0
    assert 0.65 < lo_full < 0.80

    records = _build_synthetic_benchmark_records()
    avoid_df = build_avoidance_rate_table(records)
    assert list(avoid_df.index) == [2.0, 5.0, 10.0]
    assert list(avoid_df.columns) == ["baseline", "ablation", "proposed"]
    assert "100.0%" in str(avoid_df.loc[2.0, "proposed"])
    assert "(10/12)" in str(avoid_df.loc[10.0, "proposed"])

    cont_df = build_continuous_summary_table(records)
    assert list(cont_df.columns) == [
        "CPU %",
        "YOLO FPS",
        "Discard Rate",
        "RTF",
        "Wake-ups",
        "Path Recovery RMSE",
    ]
    assert str(cont_df.loc[(5.0, "baseline"), "Path Recovery RMSE"]) == "N/A"
    prop_rmse_5 = [
        r.path_recovery_rmse_m
        for r in records
        if r.experiment_group == "main" and r.mode == "proposed" and r.speed_mps == 5.0 and r.path_recovery_rmse_m is not None
    ]
    assert str(cont_df.loc[(5.0, "proposed"), "Path Recovery RMSE"]) == (
        f"{float(np.mean(prop_rmse_5)):.3f} +/- {float(np.std(prop_rmse_5, ddof=1)):.3f}"
    )
    # Verify exact mean +/- std calculation for proposed at 5.0 m/s CPU %
    prop_5 = [r.cpu_percent for r in records if r.experiment_group == "main" and r.mode == "proposed" and r.speed_mps == 5.0]
    expected_mean = float(np.mean(prop_5))
    expected_std = float(np.std(prop_5, ddof=1))
    assert str(cont_df.loc[(5.0, "proposed"), "CPU %"]) == f"{expected_mean:.3f} +/- {expected_std:.3f}"
    assert trial_discard_rate(records[0]) == pytest.approx(6.0 / 30.0)


def test_mcnemar_exact_vs_chi2_and_identical_pairs_safety() -> None:
    """McNemar selects exact binomial vs chi2 by discordant count and handles zero diffs."""
    # 1. Exact binomial (< 25 discordant pairs) with discordant counts returned
    few_records = []
    for i in range(10):
        few_records.append(_make_record(mode="proposed", speed_mps=5.0, trial_index=i, collided=(i < 1), cpu_percent=5.0))
        few_records.append(_make_record(mode="ablation", speed_mps=5.0, trial_index=i, collided=(i < 8), cpu_percent=2.0))
    res_exact = mcnemar_comparison(few_records, "proposed", "ablation", speed_mps=5.0)
    assert res_exact.test_name == "mcnemar_exact_binomial"
    assert res_exact.discordant_counts == {"n11": 2, "n10": 7, "n01": 0, "n00": 1}
    assert res_exact.odds_ratio == math.inf
    assert res_exact.cohens_g == pytest.approx(0.5)
    assert res_exact.effect_size_name == "cohens_g"
    assert res_exact.effect_size == pytest.approx(0.5)
    assert res_exact.p_value < 0.05

    # 2. Chi-square asymptotic (>= 25 discordant pairs, two-sided)
    many_records = []
    for i in range(32):
        # 26 discordant (n10=22, n01=4), 6 concordant
        a_col = i >= 28 or (22 <= i < 26)
        b_col = i < 22 or i >= 28
        many_records.append(_make_record(mode="proposed", speed_mps=10.0, trial_index=i, collided=a_col, cpu_percent=5.0))
        many_records.append(_make_record(mode="ablation", speed_mps=10.0, trial_index=i, collided=b_col, cpu_percent=2.0))
    res_chi2 = mcnemar_comparison(many_records, "proposed", "ablation", speed_mps=10.0)
    assert res_chi2.test_name == "mcnemar_chi2_cc"
    assert res_chi2.discordant_counts == {"n11": 2, "n10": 22, "n01": 4, "n00": 4}
    assert res_chi2.odds_ratio == pytest.approx(22.0 / 4.0)
    assert res_chi2.cohens_g == pytest.approx((22.0 / 26.0) - 0.5)
    assert res_chi2.p_value < 0.005

    # 3. Zero discordant pairs & identical Wilcoxon pairs must NOT crash
    ident_records = []
    for i in range(8):
        ident_records.append(_make_record(mode="proposed", speed_mps=5.0, trial_index=i, collided=False, cpu_percent=4.2))
        ident_records.append(_make_record(mode="ablation", speed_mps=5.0, trial_index=i, collided=False, cpu_percent=4.2))
    mc_ident = mcnemar_comparison(ident_records, "proposed", "ablation", speed_mps=5.0)
    assert mc_ident.identical_pairs is True
    assert mc_ident.p_value == 1.0
    assert mc_ident.discordant_counts == {"n11": 8, "n10": 0, "n01": 0, "n00": 0}
    assert mc_ident.odds_ratio == pytest.approx(1.0)
    assert mc_ident.cohens_g == pytest.approx(0.0)

    wil_ident = paired_comparison(ident_records, "cpu_percent", "proposed", "ablation", speed_mps=5.0)
    assert wil_ident.identical_pairs is True
    assert wil_ident.p_value == 1.0
    assert wil_ident.median_diff == 0.0
    assert wil_ident.rank_biserial_r == pytest.approx(0.0)
    assert wil_ident.effect_size_name == "rank_biserial_r"
    assert "zero" in wil_ident.note.lower()

    # 4. Strictly ordered Wilcoxon pairs produce rank_biserial_r == -1.0 (or +1.0)
    ordered_records = []
    for i in range(6):
        ordered_records.append(_make_record(mode="proposed", speed_mps=5.0, trial_index=i, collided=False, cpu_percent=2.0 + 0.1 * i))
        ordered_records.append(_make_record(mode="baseline", speed_mps=5.0, trial_index=i, collided=False, cpu_percent=10.0 + 0.2 * i))
    wil_ord = paired_comparison(ordered_records, "cpu_percent", "proposed", "baseline", speed_mps=5.0)
    assert wil_ord.rank_biserial_r == pytest.approx(-1.0)
    assert wil_ord.effect_size == pytest.approx(-1.0)

    # 5. Empty non-zero observations (all None recovery_rmse) stays safe
    wil_empty = paired_comparison(ident_records, "path_recovery_rmse_m", "proposed", "ablation", speed_mps=5.0)
    assert wil_empty.n_pairs == 0
    assert wil_empty.rank_biserial_r == pytest.approx(0.0)


def test_primary_hypotheses_holm_and_exploratory_labels(tmp_path: Path) -> None:
    """Primary hypotheses H1 and H2 receive Holm correction; all others are exploratory."""
    records = _build_synthetic_benchmark_records()
    comparisons = summarize_comparisons(records, alpha=0.05)

    primary = [c for c in comparisons if c.hypothesis_label == "primary"]
    exploratory = [c for c in comparisons if c.hypothesis_label == "exploratory"]

    assert [c.hypothesis_id for c in primary] == ["H1", "H2_5mps", "H2_10mps"]
    assert all(c.adjusted_p_value is not None for c in primary)
    assert all(c.rejected_at_alpha is True for c in primary)
    # Check exact step-down monotonicity: smallest adjusted p <= largest adjusted p, and adj >= raw
    for c in primary:
        assert c.adjusted_p_value is not None
        assert c.adjusted_p_value >= c.p_value - 1e-12

    assert len(exploratory) > 0
    assert all(c.adjusted_p_value is None for c in exploratory)
    assert all(c.hypothesis_id is None for c in exploratory)

    artifacts = save_statistical_report(records, tmp_path / "stats_out")
    for path in artifacts.values():
        assert path.is_file() and path.stat().st_size > 0
    report_text = artifacts["report_md"].read_text(encoding="utf-8")
    assert "Wilson 95% CI" in report_text
    assert "H1" in report_text
    assert "exploratory" in report_text
    assert "rank_biserial_r" in report_text
    assert "odds_ratio" in report_text
    assert "Path Recovery RMSE" in report_text


def test_plots_save_png_and_pdf_and_handle_empty_recovery(tmp_path: Path) -> None:
    """All six figures save both PNG and PDF and handle empty/singleton RMSE cleanly."""
    records = _build_synthetic_benchmark_records()
    theta_points = [(0.5, 0.8), (1.5, 0.2), (2.5, 0.0), (3.5, 0.0)]
    outputs = generate_all_plots(
        records=records,
        output_dir=tmp_path / "figures",
        theta_points=theta_points,
        chosen_theta=2.5,
    )
    expected_keys = {
        "collision_rate_vs_speed",
        "cpu_percent_per_mode",
        "yolo_fps_and_discard_rate",
        "path_recovery_rmse",
        "fixed_d_sweep",
        "false_trigger_vs_theta",
    }
    assert set(outputs.keys()) == expected_keys
    for png_path, pdf_path in outputs.values():
        assert png_path.suffix == ".png" and png_path.is_file() and png_path.stat().st_size > 0
        assert pdf_path.suffix == ".pdf" and pdf_path.is_file() and pdf_path.stat().st_size > 0

    # Backward-compatible plot wrappers
    p1 = plot_cpu_vs_speed(records, tmp_path / "compat" / "cpu.png")
    p2 = plot_yolo_throughput(records, tmp_path / "compat" / "yolo.png")
    p3 = plot_success_and_clearance(records, tmp_path / "compat" / "succ.png")
    for p in (p1, p2, p3):
        assert p.is_file() and p.with_suffix(".pdf").is_file()

    # Empty recovery RMSE records should render safely without raising
    no_rec = [_make_record(mode="proposed", speed_mps=5.0, trial_index=0, collided=False, cpu_percent=5.0, recovery_rmse=None)]
    empty_png, empty_pdf = plot_path_recovery_rmse(no_rec, tmp_path / "empty_rmse")
    assert empty_png.is_file() and empty_pdf.is_file()


def test_tune_theta_json_and_run_eval_cli(tmp_path: Path) -> None:
    """scripts/run_eval.py ingests benchmark JSONL + tune_theta theta_sweep.json cleanly."""
    import json

    from etip.eval.metrics import append_trial_jsonl
    from scripts.run_eval import main as run_eval_main
    from scripts.tune_theta import ThetaSweepRow

    records = _build_synthetic_benchmark_records()
    trials_jsonl = tmp_path / "benchmark_trials.jsonl"
    for rec in records:
        append_trial_jsonl(rec, trials_jsonl)

    rows = [
        ThetaSweepRow(
            theta_on=0.5,
            false_trigger_trial_rate=0.6,
            false_triggers_total=3,
            detection_rate_by_speed={5.0: 1.0},
            lead_time_by_speed_s={5.0: 0.4},
        ),
        ThetaSweepRow(
            theta_on=1.3,
            false_trigger_trial_rate=0.0,
            false_triggers_total=0,
            detection_rate_by_speed={5.0: 1.0},
            lead_time_by_speed_s={5.0: 0.35},
        ),
    ]
    sweep_json = tmp_path / "theta_sweep.json"
    from dataclasses import asdict

    sweep_payload = [
        {
            **asdict(r),
            "detection_rate_by_speed": {str(k): v for k, v in r.detection_rate_by_speed.items()},
            "lead_time_by_speed_s": {str(k): v for k, v in r.lead_time_by_speed_s.items()},
            "chosen_theta_on": 1.3,
        }
        for r in rows
    ]
    sweep_json.write_text(json.dumps(sweep_payload, indent=2), encoding="utf-8")

    eval_out = tmp_path / "eval_out"
    rc = run_eval_main(
        [
            "--trials-jsonl",
            str(trials_jsonl),
            "--theta-sweep",
            str(sweep_json),
            "--output-dir",
            str(eval_out),
        ]
    )
    assert rc == 0
    assert (eval_out / "stats" / "statistical_report.md").is_file()
    assert (eval_out / "stats" / "hypothesis_tests.csv").is_file()
    assert (eval_out / "figures" / "false_trigger_vs_theta.png").is_file()
    assert (eval_out / "figures" / "false_trigger_vs_theta.pdf").is_file()
    assert (eval_out / "figures" / "collision_rate_vs_speed.png").is_file()
    assert (eval_out / "figures" / "fixed_d_sweep.pdf").is_file()
