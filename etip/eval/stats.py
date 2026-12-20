"""Biostatistical summary tables and paired hypothesis tests for ETIP."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata, wilcoxon
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from etip.eval.metrics import TrialMetricsRecord

DEFAULT_MODES: tuple[str, ...] = ("baseline", "ablation", "proposed")

CONTINUOUS_TABLE_METRICS: tuple[tuple[str, str], ...] = (
    ("cpu_percent", "CPU %"),
    ("yolo_throughput_fps", "YOLO FPS"),
    ("discard_rate", "Discard Rate"),
    ("rtf", "RTF"),
    ("num_tier2_wakes", "Wake-ups"),
    ("path_recovery_rmse_m", "Path Recovery RMSE"),
)


def trial_discard_rate(record: TrialMetricsRecord) -> float:
    """Compute per-trial YOLO job discard fraction among started/evaluated jobs."""
    if record.yolo_started > 0:
        return float(record.yolo_frames_discarded) / float(record.yolo_started)
    evaluated = record.yolo_frames_completed + record.yolo_frames_discarded
    if evaluated > 0:
        return float(record.yolo_frames_discarded) / float(evaluated)
    return 0.0


def extract_metric_value(record: TrialMetricsRecord, metric_name: str) -> float | None:
    """Extract a numeric metric value from a ``TrialMetricsRecord``."""
    lookup: dict[str, float | None] = {
        "cpu_percent": float(record.cpu_percent),
        "planner_cpu_percent": float(record.planner_cpu_percent),
        "z_profile_cpu_percent": float(record.z_profile_cpu_percent),
        "reflex_cpu_percent": float(record.reflex_cpu_percent),
        "yolo_throughput_fps": float(record.yolo_throughput_fps),
        "yolo_fps": float(record.yolo_throughput_fps),
        "discard_rate": trial_discard_rate(record),
        "rtf": float(record.rtf),
        "num_tier2_wakes": float(record.num_tier2_wakes),
        "wake_ups": float(record.num_tier2_wakes),
        "min_clearance_m": float(record.min_clearance_m),
        "yolo_inference_s": float(record.yolo_inference_s),
        "yolo_cpu_percent": float(record.yolo_cpu_percent),
        "flight_time_s": float(record.flight_time_s),
        "path_recovery_rmse_m": (
            None if record.path_recovery_rmse_m is None else float(record.path_recovery_rmse_m)
        ),
        "avoidance": 0.0 if record.collided else 1.0,
        "collision": 1.0 if record.collided else 0.0,
    }
    if metric_name not in lookup:
        raise ValueError(f"Unsupported evaluation metric {metric_name!r}")
    return lookup[metric_name]


def wilson_ci(successes: int, total: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Return ``(proportion, ci_low, ci_high)`` using the Wilson score interval."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    rate = float(successes) / float(total)
    ci_low, ci_high = proportion_confint(count=successes, nobs=total, alpha=alpha, method="wilson")
    return rate, float(max(0.0, ci_low)), float(min(1.0, ci_high))


@dataclass(frozen=True)
class AvoidanceRateCell:
    """Single cell of the collision avoidance rate table with Wilson 95% CI."""

    speed_mps: float
    mode: str
    n_avoided: int
    n_total: int
    rate: float
    ci_low: float
    ci_high: float
    formatted: str


@dataclass(frozen=True)
class ContinuousSummaryCell:
    """Mean +/- sample standard deviation for one continuous metric cell."""

    speed_mps: float
    mode: str
    metric_name: str
    metric_label: str
    n: int
    mean: float
    std: float
    formatted: str


@dataclass(frozen=True)
class PairedComparison:
    """Paired statistical comparison between two execution modes on one metric."""

    metric_name: str
    mode_a: str
    mode_b: str
    speed_mps: float | None
    n_pairs: int
    median_diff: float
    p_value: float
    test_name: str
    mean_diff: float = 0.0
    statistic: float = 0.0
    alternative: str = "two-sided"
    adjusted_p_value: float | None = None
    hypothesis_id: str | None = None
    hypothesis_label: str = "exploratory"
    rejected_at_alpha: bool = False
    identical_pairs: bool = False
    discordant_counts: dict[str, int] | None = None
    rank_biserial_r: float | None = None
    odds_ratio: float | None = None
    cohens_g: float | None = None
    effect_size_name: str = ""
    effect_size: float | None = None
    note: str = ""


def _filter_group(
    records: Sequence[TrialMetricsRecord],
    experiment_group: str | None,
) -> list[TrialMetricsRecord]:
    if experiment_group is None:
        return list(records)
    return [r for r in records if r.experiment_group == experiment_group]


def _resolve_speeds(
    records: Sequence[TrialMetricsRecord],
    speeds: Sequence[float] | None,
) -> list[float]:
    if speeds is not None:
        return [float(s) for s in speeds]
    return sorted({float(r.speed_mps) for r in records})


def _resolve_modes(
    records: Sequence[TrialMetricsRecord],
    modes: Sequence[str] | None,
) -> list[str]:
    if modes is not None:
        return list(modes)
    present = {r.mode for r in records}
    ordered = [m for m in DEFAULT_MODES if m in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def compute_avoidance_rate_cells(
    records: Sequence[TrialMetricsRecord],
    experiment_group: str | None = "main",
    modes: Sequence[str] | None = DEFAULT_MODES,
    speeds: Sequence[float] | None = None,
    alpha: float = 0.05,
) -> list[AvoidanceRateCell]:
    """Compute collision avoidance rates with Wilson 95% CIs per speed and mode."""
    filtered = _filter_group(records, experiment_group)
    target_speeds = _resolve_speeds(filtered, speeds)
    target_modes = _resolve_modes(filtered, modes)

    grouped: dict[tuple[float, str], list[TrialMetricsRecord]] = defaultdict(list)
    for rec in filtered:
        grouped[(float(rec.speed_mps), rec.mode)].append(rec)

    cells: list[AvoidanceRateCell] = []
    for spd in target_speeds:
        for mode in target_modes:
            items = grouped.get((spd, mode), [])
            n_total = len(items)
            n_avoided = sum(1 for r in items if not r.collided)
            rate, ci_low, ci_high = wilson_ci(n_avoided, n_total, alpha=alpha)
            formatted = (
                f"{rate * 100.0:.1f}% [{ci_low * 100.0:.1f}%, {ci_high * 100.0:.1f}%] "
                f"({n_avoided}/{n_total})"
                if n_total > 0
                else "N/A (0/0)"
            )
            cells.append(
                AvoidanceRateCell(
                    speed_mps=spd,
                    mode=mode,
                    n_avoided=n_avoided,
                    n_total=n_total,
                    rate=rate,
                    ci_low=ci_low,
                    ci_high=ci_high,
                    formatted=formatted,
                )
            )
    return cells


def build_avoidance_rate_table(
    records: Sequence[TrialMetricsRecord],
    experiment_group: str | None = "main",
    modes: Sequence[str] | None = DEFAULT_MODES,
    speeds: Sequence[float] | None = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Build table with rows=speeds, columns=modes, cells=avoidance rate + Wilson 95% CI."""
    cells = compute_avoidance_rate_cells(
        records=records,
        experiment_group=experiment_group,
        modes=modes,
        speeds=speeds,
        alpha=alpha,
    )
    filtered = _filter_group(records, experiment_group)
    target_speeds = _resolve_speeds(filtered, speeds)
    target_modes = _resolve_modes(filtered, modes)

    by_key = {(c.speed_mps, c.mode): c.formatted for c in cells}
    rows = []
    for spd in target_speeds:
        row: dict[str, Any] = {"speed_mps": spd}
        for mode in target_modes:
            row[mode] = by_key.get((spd, mode), "N/A (0/0)")
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.set_index("speed_mps")
    return df


def compute_continuous_summary_cells(
    records: Sequence[TrialMetricsRecord],
    experiment_group: str | None = "main",
    modes: Sequence[str] | None = DEFAULT_MODES,
    speeds: Sequence[float] | None = None,
    metrics: Sequence[tuple[str, str]] = CONTINUOUS_TABLE_METRICS,
) -> list[ContinuousSummaryCell]:
    """Compute mean +/- std per mode and speed for continuous benchmark metrics."""
    filtered = _filter_group(records, experiment_group)
    target_speeds = _resolve_speeds(filtered, speeds)
    target_modes = _resolve_modes(filtered, modes)

    grouped: dict[tuple[float, str], list[TrialMetricsRecord]] = defaultdict(list)
    for rec in filtered:
        grouped[(float(rec.speed_mps), rec.mode)].append(rec)

    cells: list[ContinuousSummaryCell] = []
    for spd in target_speeds:
        for mode in target_modes:
            items = grouped.get((spd, mode), [])
            for metric_name, metric_label in metrics:
                vals = [
                    v
                    for r in items
                    if (v := extract_metric_value(r, metric_name)) is not None and math.isfinite(v)
                ]
                n = len(vals)
                if n == 0:
                    mean_v, std_v, fmt = 0.0, 0.0, "N/A"
                elif n == 1:
                    mean_v, std_v = float(vals[0]), 0.0
                    fmt = f"{mean_v:.3f} +/- 0.000"
                else:
                    arr = np.asarray(vals, dtype=np.float64)
                    mean_v = float(np.mean(arr))
                    std_v = float(np.std(arr, ddof=1))
                    fmt = f"{mean_v:.3f} +/- {std_v:.3f}"
                cells.append(
                    ContinuousSummaryCell(
                        speed_mps=spd,
                        mode=mode,
                        metric_name=metric_name,
                        metric_label=metric_label,
                        n=n,
                        mean=mean_v,
                        std=std_v,
                        formatted=fmt,
                    )
                )
    return cells


def build_continuous_summary_table(
    records: Sequence[TrialMetricsRecord],
    experiment_group: str | None = "main",
    modes: Sequence[str] | None = DEFAULT_MODES,
    speeds: Sequence[float] | None = None,
    metrics: Sequence[tuple[str, str]] = CONTINUOUS_TABLE_METRICS,
) -> pd.DataFrame:
    """Build DataFrame with mean +/- std for CPU %, YOLO FPS, discard rate, RTF, wake-ups."""
    cells = compute_continuous_summary_cells(
        records=records,
        experiment_group=experiment_group,
        modes=modes,
        speeds=speeds,
        metrics=metrics,
    )
    filtered = _filter_group(records, experiment_group)
    target_speeds = _resolve_speeds(filtered, speeds)
    target_modes = _resolve_modes(filtered, modes)

    by_key = {(c.speed_mps, c.mode, c.metric_label): c.formatted for c in cells}
    rows = []
    for spd in target_speeds:
        for mode in target_modes:
            row: dict[str, Any] = {"speed_mps": spd, "mode": mode}
            for _, label in metrics:
                row[label] = by_key.get((spd, mode, label), "N/A")
            rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.set_index(["speed_mps", "mode"])
    return df


def _pair_records(
    records: Sequence[TrialMetricsRecord],
    mode_a: str,
    mode_b: str,
    speed_mps: float | None,
    experiment_group: str | None = "main",
) -> list[tuple[TrialMetricsRecord, TrialMetricsRecord]]:
    """Pair records between ``mode_a`` and ``mode_b`` on matching scenario/speed/seed."""
    filtered = _filter_group(records, experiment_group)
    if speed_mps is not None:
        filtered = [r for r in filtered if math.isclose(float(r.speed_mps), float(speed_mps))]

    by_mode_a: dict[tuple[str, float, int, int], TrialMetricsRecord] = {}
    by_mode_b: dict[tuple[str, float, int, int], TrialMetricsRecord] = {}
    for rec in filtered:
        key = (rec.scenario, float(rec.speed_mps), int(rec.trial_index), int(rec.trial_seed))
        if rec.mode == mode_a:
            by_mode_a[key] = rec
        elif rec.mode == mode_b:
            by_mode_b[key] = rec

    common_keys = sorted(set(by_mode_a.keys()) & set(by_mode_b.keys()))
    return [(by_mode_a[k], by_mode_b[k]) for k in common_keys]


def mcnemar_comparison(
    records: Sequence[TrialMetricsRecord],
    mode_a: str,
    mode_b: str,
    speed_mps: float | None,
    experiment_group: str | None = "main",
    exact_threshold: int = 25,
    alternative: str = "two-sided",
    hypothesis_id: str | None = None,
    hypothesis_label: str = "exploratory",
) -> PairedComparison:
    """Run paired McNemar test on collision avoidance (``not collided``).

    Uses the exact binomial test when total discordant pairs ``n10 + n01`` is
    below ``exact_threshold`` (or for directional alternatives), and the
    continuity-corrected asymptotic McNemar chi-square test otherwise.
    Identical pairs (zero discordant pairs) return ``p_value = 1.0`` safely.
    """
    pairs = _pair_records(records, mode_a, mode_b, speed_mps, experiment_group=experiment_group)
    if not pairs:
        return PairedComparison(
            metric_name="collision_avoidance",
            mode_a=mode_a,
            mode_b=mode_b,
            speed_mps=speed_mps,
            n_pairs=0,
            median_diff=0.0,
            p_value=1.0,
            test_name="mcnemar_empty",
            alternative=alternative,
            hypothesis_id=hypothesis_id,
            hypothesis_label=hypothesis_label,
            identical_pairs=True,
            discordant_counts={"n11": 0, "n10": 0, "n01": 0, "n00": 0},
            note="No matched pairs available for McNemar test.",
        )

    n11 = 0
    n10 = 0
    n01 = 0
    n00 = 0
    diffs: list[float] = []
    for rec_a, rec_b in pairs:
        a_ok = 0 if rec_a.collided else 1
        b_ok = 0 if rec_b.collided else 1
        diffs.append(float(a_ok - b_ok))
        if a_ok == 1 and b_ok == 1:
            n11 += 1
        elif a_ok == 1 and b_ok == 0:
            n10 += 1
        elif a_ok == 0 and b_ok == 1:
            n01 += 1
        else:
            n00 += 1

    counts = {"n11": n11, "n10": n10, "n01": n01, "n00": n00}
    n_disc = n10 + n01
    med_diff = float(np.median(diffs))
    mean_diff = float(np.mean(diffs))

    if n_disc == 0:
        return PairedComparison(
            metric_name="collision_avoidance",
            mode_a=mode_a,
            mode_b=mode_b,
            speed_mps=speed_mps,
            n_pairs=len(pairs),
            median_diff=0.0,
            p_value=1.0,
            test_name="mcnemar_identical_pairs",
            mean_diff=0.0,
            statistic=0.0,
            alternative=alternative,
            hypothesis_id=hypothesis_id,
            hypothesis_label=hypothesis_label,
            identical_pairs=True,
            discordant_counts=counts,
            odds_ratio=1.0,
            cohens_g=0.0,
            effect_size_name="cohens_g",
            effect_size=0.0,
            note="All paired binary outcomes are identical (0 discordant pairs).",
        )

    odds_ratio = float("inf") if n01 == 0 else float(n10) / float(n01)
    cohens_g = (float(n10) / float(n_disc)) - 0.5

    if n_disc < exact_threshold or alternative != "two-sided":
        binom_res = binomtest(k=n10, n=n_disc, p=0.5, alternative=alternative)
        p_val = float(binom_res.pvalue)
        stat = float(n10)
        test_name = "mcnemar_exact_binomial"
    else:
        table = [[n11, n10], [n01, n00]]
        mc_res = mcnemar(table, exact=False, correction=True)
        p_val = float(mc_res.pvalue)
        stat = float(mc_res.statistic)
        test_name = "mcnemar_chi2_cc"

    return PairedComparison(
        metric_name="collision_avoidance",
        mode_a=mode_a,
        mode_b=mode_b,
        speed_mps=speed_mps,
        n_pairs=len(pairs),
        median_diff=med_diff,
        p_value=p_val,
        test_name=test_name,
        mean_diff=mean_diff,
        statistic=stat,
        alternative=alternative,
        hypothesis_id=hypothesis_id,
        hypothesis_label=hypothesis_label,
        identical_pairs=False,
        discordant_counts=counts,
        odds_ratio=odds_ratio,
        cohens_g=cohens_g,
        effect_size_name="cohens_g",
        effect_size=cohens_g,
    )


def paired_comparison(
    records: Sequence[TrialMetricsRecord],
    metric_name: str,
    mode_a: str,
    mode_b: str,
    speed_mps: float | None,
    experiment_group: str | None = "main",
    alternative: str = "two-sided",
    hypothesis_id: str | None = None,
    hypothesis_label: str = "exploratory",
) -> PairedComparison:
    """Run paired Wilcoxon signed-rank test on ``mode_a - mode_b`` for identical seeds."""
    pairs = _pair_records(records, mode_a, mode_b, speed_mps, experiment_group=experiment_group)
    vals_a: list[float] = []
    vals_b: list[float] = []
    for rec_a, rec_b in pairs:
        va = extract_metric_value(rec_a, metric_name)
        vb = extract_metric_value(rec_b, metric_name)
        if va is None or vb is None:
            continue
        if math.isfinite(va) and math.isfinite(vb):
            vals_a.append(va)
            vals_b.append(vb)

    if not vals_a:
        return PairedComparison(
            metric_name=metric_name,
            mode_a=mode_a,
            mode_b=mode_b,
            speed_mps=speed_mps,
            n_pairs=0,
            median_diff=0.0,
            p_value=1.0,
            test_name="wilcoxon_empty",
            alternative=alternative,
            hypothesis_id=hypothesis_id,
            hypothesis_label=hypothesis_label,
            identical_pairs=True,
            rank_biserial_r=0.0,
            effect_size_name="rank_biserial_r",
            effect_size=0.0,
            note="No matched pairs with finite observations.",
        )

    arr_a = np.asarray(vals_a, dtype=np.float64)
    arr_b = np.asarray(vals_b, dtype=np.float64)
    diffs = arr_a - arr_b
    med_diff = float(np.median(diffs))
    mean_diff = float(np.mean(diffs))

    nz_mask = np.abs(diffs) > 1e-12
    nz_diffs = diffs[nz_mask]
    if nz_diffs.size == 0:
        return PairedComparison(
            metric_name=metric_name,
            mode_a=mode_a,
            mode_b=mode_b,
            speed_mps=speed_mps,
            n_pairs=len(vals_a),
            median_diff=0.0,
            p_value=1.0,
            test_name="wilcoxon_identical_pairs",
            mean_diff=0.0,
            statistic=0.0,
            alternative=alternative,
            hypothesis_id=hypothesis_id,
            hypothesis_label=hypothesis_label,
            identical_pairs=True,
            rank_biserial_r=0.0,
            effect_size_name="rank_biserial_r",
            effect_size=0.0,
            note="All paired differences are zero; Wilcoxon signed-rank skipped safely.",
        )

    ranks = rankdata(np.abs(nz_diffs), method="average")
    w_plus = float(np.sum(ranks[nz_diffs > 0.0]))
    w_minus = float(np.sum(ranks[nz_diffs < 0.0]))
    w_total = w_plus + w_minus
    rank_biserial_r = ((w_plus - w_minus) / w_total) if w_total > 0.0 else 0.0

    w_res = wilcoxon(arr_a, arr_b, zero_method="wilcox", alternative=alternative)
    return PairedComparison(
        metric_name=metric_name,
        mode_a=mode_a,
        mode_b=mode_b,
        speed_mps=speed_mps,
        n_pairs=len(vals_a),
        median_diff=med_diff,
        p_value=float(w_res.pvalue),
        test_name="wilcoxon_signed_rank",
        mean_diff=mean_diff,
        statistic=float(w_res.statistic),
        alternative=alternative,
        hypothesis_id=hypothesis_id,
        hypothesis_label=hypothesis_label,
        identical_pairs=False,
        rank_biserial_r=rank_biserial_r,
        effect_size_name="rank_biserial_r",
        effect_size=rank_biserial_r,
    )


def apply_holm_correction(
    comparisons: Sequence[PairedComparison],
    alpha: float = 0.05,
) -> list[PairedComparison]:
    """Apply Holm step-down multiplicity correction across ``primary`` hypotheses only."""
    primary_indices = [
        idx for idx, comp in enumerate(comparisons) if comp.hypothesis_label == "primary"
    ]
    if not primary_indices:
        return list(comparisons)

    raw_pvals = [comparisons[idx].p_value for idx in primary_indices]
    rejected, corrected, _, _ = multipletests(raw_pvals, alpha=alpha, method="holm")

    updated = list(comparisons)
    for pos, comp_idx in enumerate(primary_indices):
        orig = updated[comp_idx]
        updated[comp_idx] = PairedComparison(
            metric_name=orig.metric_name,
            mode_a=orig.mode_a,
            mode_b=orig.mode_b,
            speed_mps=orig.speed_mps,
            n_pairs=orig.n_pairs,
            median_diff=orig.median_diff,
            p_value=orig.p_value,
            test_name=orig.test_name,
            mean_diff=orig.mean_diff,
            statistic=orig.statistic,
            alternative=orig.alternative,
            adjusted_p_value=float(corrected[pos]),
            hypothesis_id=orig.hypothesis_id,
            hypothesis_label=orig.hypothesis_label,
            rejected_at_alpha=bool(rejected[pos]),
            identical_pairs=orig.identical_pairs,
            discordant_counts=orig.discordant_counts,
            rank_biserial_r=orig.rank_biserial_r,
            odds_ratio=orig.odds_ratio,
            cohens_g=orig.cohens_g,
            effect_size_name=orig.effect_size_name,
            effect_size=orig.effect_size,
            note=orig.note,
        )
    return updated


def summarize_comparisons(
    records: Sequence[TrialMetricsRecord],
    alpha: float = 0.05,
    experiment_group: str | None = "main",
    exact_threshold: int = 25,
) -> list[PairedComparison]:
    """Run primary hypotheses (Holm-corrected) and exploratory paired comparisons.

    Primary hypotheses:
      - H1: ``cpu_percent`` is lower in ``proposed`` than in ``baseline`` (pooled paired trials).
      - H2 (5 m/s, 10 m/s): ``proposed`` has a higher collision avoidance rate than
        ``ablation`` at 5 m/s and 10 m/s (McNemar exact/asymptotic test).

    All remaining per-speed binary and continuous paired comparisons are labeled
    ``"exploratory"`` without Holm adjustment.
    """
    filtered = _filter_group(records, experiment_group)
    speeds = _resolve_speeds(filtered, None)

    comparisons: list[PairedComparison] = []

    # Primary H1: overall paired navigation CPU % lower in proposed than baseline
    h1 = paired_comparison(
        filtered,
        metric_name="cpu_percent",
        mode_a="proposed",
        mode_b="baseline",
        speed_mps=None,
        experiment_group=None,
        alternative="less",
        hypothesis_id="H1",
        hypothesis_label="primary",
    )
    comparisons.append(h1)

    # Primary H2: higher collision avoidance rate in proposed vs ablation at 5 and 10 m/s
    for h2_speed in (5.0, 10.0):
        if any(math.isclose(s, h2_speed) for s in speeds):
            comparisons.append(
                mcnemar_comparison(
                    filtered,
                    mode_a="proposed",
                    mode_b="ablation",
                    speed_mps=h2_speed,
                    experiment_group=None,
                    exact_threshold=exact_threshold,
                    alternative="greater",
                    hypothesis_id=f"H2_{int(h2_speed)}mps",
                    hypothesis_label="primary",
                )
            )

    # Exploratory binary McNemar comparisons (two-sided)
    for spd in speeds:
        comparisons.append(
            mcnemar_comparison(
                filtered,
                mode_a="proposed",
                mode_b="baseline",
                speed_mps=spd,
                experiment_group=None,
                exact_threshold=exact_threshold,
                alternative="two-sided",
                hypothesis_id=None,
                hypothesis_label="exploratory",
            )
        )
        comparisons.append(
            mcnemar_comparison(
                filtered,
                mode_a="proposed",
                mode_b="ablation",
                speed_mps=spd,
                experiment_group=None,
                exact_threshold=exact_threshold,
                alternative="two-sided",
                hypothesis_id=None,
                hypothesis_label="exploratory",
            )
        )

    # Exploratory continuous Wilcoxon signed-rank comparisons per speed
    exploratory_metrics = (
        "cpu_percent",
        "planner_cpu_percent",
        "yolo_throughput_fps",
        "discard_rate",
        "rtf",
        "num_tier2_wakes",
    )
    for spd in speeds:
        for mode_b in ("baseline", "ablation"):
            for metric_name in exploratory_metrics:
                comparisons.append(
                    paired_comparison(
                        filtered,
                        metric_name=metric_name,
                        mode_a="proposed",
                        mode_b=mode_b,
                        speed_mps=spd,
                        experiment_group=None,
                        alternative="two-sided",
                        hypothesis_id=None,
                        hypothesis_label="exploratory",
                    )
                )

    return apply_holm_correction(comparisons, alpha=alpha)


def comparisons_to_dataframe(comparisons: Sequence[PairedComparison]) -> pd.DataFrame:
    """Convert ``PairedComparison`` results into a flat ``pandas.DataFrame``."""
    rows: list[dict[str, Any]] = []
    for c in comparisons:
        counts = c.discordant_counts or {}
        rows.append(
            {
                "hypothesis_label": c.hypothesis_label,
                "hypothesis_id": c.hypothesis_id or "",
                "metric_name": c.metric_name,
                "mode_a": c.mode_a,
                "mode_b": c.mode_b,
                "speed_mps": "all" if c.speed_mps is None else c.speed_mps,
                "n_pairs": c.n_pairs,
                "test_name": c.test_name,
                "alternative": c.alternative,
                "median_diff": c.median_diff,
                "mean_diff": c.mean_diff,
                "statistic": c.statistic,
                "p_value": c.p_value,
                "adjusted_p_value": c.adjusted_p_value,
                "rejected_at_alpha": c.rejected_at_alpha,
                "identical_pairs": c.identical_pairs,
                "n11": counts.get("n11"),
                "n10": counts.get("n10"),
                "n01": counts.get("n01"),
                "n00": counts.get("n00"),
                "effect_size_name": c.effect_size_name,
                "effect_size": c.effect_size,
                "rank_biserial_r": c.rank_biserial_r,
                "odds_ratio": c.odds_ratio,
                "cohens_g": c.cohens_g,
                "note": c.note,
            }
        )
    return pd.DataFrame(rows)


def _df_to_markdown(df: pd.DataFrame, include_index: bool = True) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table without extra deps."""
    if df.empty:
        return "_No data._"
    work = df.reset_index() if include_index else df.copy()
    headers = [str(col) for col in work.columns]
    rows = [[str(val) for val in row] for row in work.itertuples(index=False, name=None)]
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]

    def _fmt_row(vals: Sequence[str]) -> str:
        return "| " + " | ".join(v.ljust(widths[i]) for i, v in enumerate(vals)) + " |"

    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    return "\n".join([_fmt_row(headers), sep, *(_fmt_row(r) for r in rows)])


def format_statistical_report_markdown(
    records: Sequence[TrialMetricsRecord],
    alpha: float = 0.05,
    experiment_group: str | None = "main",
) -> str:
    """Render both summary tables and hypothesis test results as Markdown."""
    avoid_df = build_avoidance_rate_table(records, experiment_group=experiment_group, alpha=alpha)
    cont_df = build_continuous_summary_table(records, experiment_group=experiment_group)
    comps = summarize_comparisons(records, alpha=alpha, experiment_group=experiment_group)
    comp_df = comparisons_to_dataframe(comps)

    lines: list[str] = [
        "# ETIP Statistical Evaluation Report",
        "",
        "## 1. Collision Avoidance Rate (Wilson 95% CI)",
        "",
        _df_to_markdown(avoid_df, include_index=True),
        "",
        "## 2. Continuous Performance Metrics (Mean +/- Std)",
        "",
        _df_to_markdown(cont_df, include_index=True),
        "",
        f"## 3. Paired Hypothesis Tests (Primary Holm alpha={alpha:.2f}; Remaining Exploratory)",
        "",
        _df_to_markdown(comp_df, include_index=False),
        "",
    ]
    return "\n".join(lines)


def save_statistical_report(
    records: Sequence[TrialMetricsRecord],
    output_dir: Path | str,
    alpha: float = 0.05,
    experiment_group: str | None = "main",
) -> dict[str, Path]:
    """Write statistical tables and hypothesis test CSV/Markdown artifacts to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    avoid_df = build_avoidance_rate_table(records, experiment_group=experiment_group, alpha=alpha)
    cont_df = build_continuous_summary_table(records, experiment_group=experiment_group)
    comp_df = comparisons_to_dataframe(
        summarize_comparisons(records, alpha=alpha, experiment_group=experiment_group)
    )

    avoid_path = out / "avoidance_rate_wilson_table.csv"
    cont_path = out / "continuous_metrics_table.csv"
    comp_path = out / "hypothesis_tests.csv"
    md_path = out / "statistical_report.md"

    avoid_df.to_csv(avoid_path)
    cont_df.to_csv(cont_path)
    comp_df.to_csv(comp_path, index=False)
    md_path.write_text(
        format_statistical_report_markdown(records, alpha=alpha, experiment_group=experiment_group),
        encoding="utf-8",
    )

    return {
        "avoidance_table_csv": avoid_path,
        "continuous_table_csv": cont_path,
        "hypothesis_tests_csv": comp_path,
        "report_md": md_path,
    }
