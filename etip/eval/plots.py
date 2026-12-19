"""Publication-ready matplotlib plots (saved as both PNG and PDF) for ETIP."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from etip.eval.metrics import TrialMetricsRecord
from etip.eval.stats import (
    DEFAULT_MODES,
    compute_avoidance_rate_cells,
    compute_continuous_summary_cells,
    wilson_ci,
)

_MODE_COLORS: dict[str, str] = {
    "baseline": "#1f77b4",
    "ablation": "#ff7f0e",
    "proposed": "#2ca02c",
}
_MODE_MARKERS: dict[str, str] = {
    "baseline": "o",
    "ablation": "s",
    "proposed": "^",
}
_MODE_LABELS: dict[str, str] = {
    "baseline": "Baseline (Continuous TEB)",
    "ablation": "Ablation (Sleep TEB, No Tier 3)",
    "proposed": "Proposed (Sleep TEB + Tier 3)",
}


def _mode_color(mode: str, idx: int) -> str:
    fallback = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd")
    return _MODE_COLORS.get(mode, fallback[idx % len(fallback)])


def _mode_label(mode: str) -> str:
    return _MODE_LABELS.get(mode, mode.title())


def _save_png_and_pdf(fig: plt.Figure, output_path: Path | str, dpi: int = 200) -> tuple[Path, Path]:
    """Save ``fig`` to both ``.png`` and ``.pdf`` sibling paths and close it."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    stem_path = target.with_suffix("") if target.suffix.lower() in {".png", ".pdf"} else target
    png_path = stem_path.with_suffix(".png")
    pdf_path = stem_path.with_suffix(".pdf")
    fig.tight_layout()
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def _ordered_modes(records: Sequence[TrialMetricsRecord]) -> list[str]:
    present = {r.mode for r in records}
    ordered = [m for m in DEFAULT_MODES if m in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def _filter_group(
    records: Sequence[TrialMetricsRecord],
    experiment_group: str | None,
) -> list[TrialMetricsRecord]:
    if experiment_group is None:
        return list(records)
    grouped = [r for r in records if r.experiment_group == experiment_group]
    return grouped


def plot_collision_rate_vs_speed(
    records: Sequence[TrialMetricsRecord],
    output_path: Path | str,
    experiment_group: str | None = "main",
) -> tuple[Path, Path]:
    """Plot collision rate vs. speed per mode with Wilson 95% CI error bars."""
    filtered = _filter_group(records, experiment_group)
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    if not filtered:
        ax.text(0.5, 0.5, "No benchmark records available", ha="center", va="center")
        ax.set_title("Collision Rate vs. Threat Speed")
        return _save_png_and_pdf(fig, output_path)

    modes = _ordered_modes(filtered)
    speeds = sorted({float(r.speed_mps) for r in filtered})
    cells = compute_avoidance_rate_cells(
        filtered,
        experiment_group=None,
        modes=modes,
        speeds=speeds,
    )
    by_key = {(c.mode, c.speed_mps): c for c in cells}

    offsets = np.linspace(-0.18, 0.18, num=max(1, len(modes))) if len(modes) > 1 else [0.0]
    for idx, mode in enumerate(modes):
        xs = np.asarray(speeds, dtype=np.float64) + offsets[idx]
        ys = []
        err_low = []
        err_high = []
        for spd in speeds:
            cell = by_key.get((mode, spd))
            if cell is None or cell.n_total == 0:
                ys.append(np.nan)
                err_low.append(0.0)
                err_high.append(0.0)
                continue
            coll_rate = 1.0 - cell.rate
            coll_low = 1.0 - cell.ci_high
            coll_high = 1.0 - cell.ci_low
            ys.append(coll_rate)
            err_low.append(max(0.0, coll_rate - coll_low))
            err_high.append(max(0.0, coll_high - coll_rate))

        ax.errorbar(
            xs,
            ys,
            yerr=[err_low, err_high],
            marker=_MODE_MARKERS.get(mode, "o"),
            color=_mode_color(mode, idx),
            linewidth=2.0,
            markersize=6,
            capsize=4,
            label=_mode_label(mode),
        )

    ax.set_xticks(speeds)
    ax.set_xticklabels([f"{s:g}" for s in speeds])
    ax.set_xlabel("Threat Speed (m/s)")
    ax.set_ylabel("Collision Rate (with Wilson 95% CI)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Collision Rate vs. Speed per Mode (95% Wilson CI)")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)
    return _save_png_and_pdf(fig, output_path)


def plot_cpu_percent_per_mode(
    records: Sequence[TrialMetricsRecord],
    output_path: Path | str,
    experiment_group: str | None = "main",
) -> tuple[Path, Path]:
    """Plot navigation CPU % per mode across speeds as grouped bars with std error bars."""
    filtered = _filter_group(records, experiment_group)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    if not filtered:
        ax.text(0.5, 0.5, "No benchmark records available", ha="center", va="center")
        ax.set_title("Single-Core Navigation CPU % per Mode")
        return _save_png_and_pdf(fig, output_path)

    modes = _ordered_modes(filtered)
    speeds = sorted({float(r.speed_mps) for r in filtered})
    cells = compute_continuous_summary_cells(
        filtered,
        experiment_group=None,
        modes=modes,
        speeds=speeds,
        metrics=(("cpu_percent", "CPU %"),),
    )
    by_key = {(c.mode, c.speed_mps): c for c in cells}

    x = np.arange(len(speeds), dtype=np.float64)
    width = 0.72 / max(1, len(modes))
    for idx, mode in enumerate(modes):
        offset = (idx - (len(modes) - 1) / 2.0) * width
        means = [by_key[(mode, s)].mean if (mode, s) in by_key else 0.0 for s in speeds]
        stds = [by_key[(mode, s)].std if (mode, s) in by_key else 0.0 for s in speeds]
        ax.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=stds,
            capsize=4,
            color=_mode_color(mode, idx),
            alpha=0.88,
            label=_mode_label(mode),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{s:g} m/s" for s in speeds])
    ax.set_xlabel("Threat Speed")
    ax.set_ylabel("Navigation CPU % (Mean +/- Std)")
    ax.set_title("Single-Core Planner + Reflex CPU % per Mode")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=True)
    return _save_png_and_pdf(fig, output_path)


def plot_yolo_fps_and_discard_rate(
    records: Sequence[TrialMetricsRecord],
    output_path: Path | str,
    experiment_group: str | None = "main",
) -> tuple[Path, Path]:
    """Plot YOLO simulated FPS and discard rate per mode across speeds."""
    filtered = _filter_group(records, experiment_group)
    fig, (ax_fps, ax_disc) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    if not filtered:
        for ax, title in (
            (ax_fps, "YOLO Simulated Throughput (FPS)"),
            (ax_disc, "YOLO Discard Rate"),
        ):
            ax.text(0.5, 0.5, "No benchmark records available", ha="center", va="center")
            ax.set_title(title)
        return _save_png_and_pdf(fig, output_path)

    modes = _ordered_modes(filtered)
    speeds = sorted({float(r.speed_mps) for r in filtered})
    cells = compute_continuous_summary_cells(
        filtered,
        experiment_group=None,
        modes=modes,
        speeds=speeds,
        metrics=(
            ("yolo_throughput_fps", "YOLO FPS"),
            ("discard_rate", "Discard Rate"),
        ),
    )
    by_key = {(c.metric_name, c.mode, c.speed_mps): c for c in cells}

    x = np.arange(len(speeds), dtype=np.float64)
    width = 0.72 / max(1, len(modes))

    for idx, mode in enumerate(modes):
        offset = (idx - (len(modes) - 1) / 2.0) * width
        color = _mode_color(mode, idx)
        label = _mode_label(mode)

        fps_means = [by_key[("yolo_throughput_fps", mode, s)].mean for s in speeds]
        fps_stds = [by_key[("yolo_throughput_fps", mode, s)].std for s in speeds]
        ax_fps.bar(
            x + offset,
            fps_means,
            width=width * 0.92,
            yerr=fps_stds,
            capsize=3,
            color=color,
            alpha=0.88,
            label=label,
        )

        disc_means = [by_key[("discard_rate", mode, s)].mean * 100.0 for s in speeds]
        disc_stds = [by_key[("discard_rate", mode, s)].std * 100.0 for s in speeds]
        ax_disc.bar(
            x + offset,
            disc_means,
            width=width * 0.92,
            yerr=disc_stds,
            capsize=3,
            color=color,
            alpha=0.88,
            label=label,
        )

    for ax in (ax_fps, ax_disc):
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s:g} m/s" for s in speeds])
        ax.set_xlabel("Threat Speed")
        ax.set_ylim(bottom=0.0)
        ax.grid(True, axis="y", alpha=0.3)

    ax_fps.set_ylabel("Simulated FPS (Mean +/- Std)")
    ax_fps.set_title("Opportunistic YOLOv8n Throughput")
    ax_disc.set_ylabel("Discard Rate % (Mean +/- Std)")
    ax_disc.set_title("YOLOv8n Job Discard Rate")
    ax_disc.legend(frameon=True)
    return _save_png_and_pdf(fig, output_path)


def plot_path_recovery_rmse(
    records: Sequence[TrialMetricsRecord],
    output_path: Path | str,
    experiment_group: str | None = "main",
) -> tuple[Path, Path]:
    """Plot path recovery RMSE distribution (violin + box) with ``n`` annotated."""
    filtered = _filter_group(records, experiment_group)
    recovery_records = [
        r
        for r in filtered
        if r.path_recovery_rmse_m is not None and math.isfinite(float(r.path_recovery_rmse_m))
    ]
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    if not recovery_records:
        ax.text(
            0.5,
            0.5,
            "No dodge recovery events (n = 0)",
            ha="center",
            va="center",
        )
        ax.set_title("Post-Dodge Path Recovery RMSE Distribution (n = 0)")
        ax.set_ylabel("Path Recovery RMSE (m)")
        return _save_png_and_pdf(fig, output_path)

    grouped: dict[tuple[str, float], list[float]] = defaultdict(list)
    for r in recovery_records:
        grouped[(r.mode, float(r.speed_mps))].append(float(r.path_recovery_rmse_m))

    mode_order = {m: i for i, m in enumerate(DEFAULT_MODES)}
    keys = sorted(grouped.keys(), key=lambda k: (mode_order.get(k[0], 99), k[0], k[1]))
    datasets = [grouped[k] for k in keys]
    positions = np.arange(1, len(keys) + 1, dtype=np.float64)

    # Violin plot requires at least 2 points per group in some matplotlib builds; pad singletons cleanly.
    violin_inputs = [vals if len(vals) >= 2 else [vals[0], vals[0]] for vals in datasets]
    vp = ax.violinplot(violin_inputs, positions=positions, showmeans=False, showextrema=False, widths=0.6)
    for idx, body in enumerate(vp["bodies"]):
        mode = keys[idx][0]
        body.set_facecolor(_mode_color(mode, idx))
        body.set_edgecolor("black")
        body.set_alpha(0.35)

    ax.boxplot(
        datasets,
        positions=positions,
        widths=0.22,
        patch_artist=True,
        boxprops={"facecolor": "white", "alpha": 0.85},
        medianprops={"color": "black", "linewidth": 1.8},
    )

    y_max = max(max(vals) for vals in datasets)
    y_span = max(0.05, y_max)
    for pos, vals in zip(positions, datasets):
        top = max(vals)
        ax.text(
            pos,
            top + 0.04 * y_span,
            f"n={len(vals)}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xticks(positions)
    ax.set_xticklabels([f"{m}\n{s:g} m/s" for m, s in keys])
    ax.set_ylabel("Path Recovery RMSE (m)")
    ax.set_ylim(bottom=0.0, top=y_max + 0.18 * y_span)
    ax.set_title("Post-Dodge Path Recovery RMSE Distribution (Trials with Dodges)")
    ax.grid(True, axis="y", alpha=0.3)
    return _save_png_and_pdf(fig, output_path)


def plot_fixed_d_sweep(
    records: Sequence[TrialMetricsRecord],
    output_path: Path | str,
    experiment_group: str | None = "d_sweep",
) -> tuple[Path, Path]:
    """Plot collision rate (Wilson 95% CI) and CPU % vs. lookahead ``D``."""
    filtered = _filter_group(records, experiment_group)
    if not filtered and experiment_group == "d_sweep":
        # Allow callers who already passed filtered records regardless of group tag.
        distinct_d = {float(r.lookahead_m) for r in records}
        if len(distinct_d) > 1:
            filtered = list(records)

    fig, (ax_coll, ax_cpu) = plt.subplots(1, 2, figsize=(11.0, 4.5))
    if not filtered:
        for ax, title in (
            (ax_coll, "Collision Rate vs. Lookahead D"),
            (ax_cpu, "Navigation CPU % vs. Lookahead D"),
        ):
            ax.text(0.5, 0.5, "No fixed-D sweep records available", ha="center", va="center")
            ax.set_title(title)
        return _save_png_and_pdf(fig, output_path)

    by_d: dict[float, list[TrialMetricsRecord]] = defaultdict(list)
    for r in filtered:
        by_d[float(r.lookahead_m)].append(r)

    ds = sorted(by_d.keys())
    coll_rates = []
    coll_err_low = []
    coll_err_high = []
    cpu_means = []
    cpu_stds = []

    for d_val in ds:
        items = by_d[d_val]
        n_tot = len(items)
        n_avoid = sum(1 for r in items if not r.collided)
        avoid_rate, ci_low, ci_high = wilson_ci(n_avoid, n_tot)
        coll_rate = 1.0 - avoid_rate
        coll_rates.append(coll_rate)
        coll_err_low.append(max(0.0, coll_rate - (1.0 - ci_high)))
        coll_err_high.append(max(0.0, (1.0 - ci_low) - coll_rate))

        cpus = np.asarray([r.cpu_percent for r in items], dtype=np.float64)
        cpu_means.append(float(np.mean(cpus)))
        cpu_stds.append(float(np.std(cpus, ddof=1)) if cpus.size > 1 else 0.0)

    ax_coll.errorbar(
        ds,
        coll_rates,
        yerr=[coll_err_low, coll_err_high],
        marker="o",
        color="#d62728",
        linewidth=2.0,
        capsize=4,
    )
    ax_coll.set_xticks(ds)
    ax_coll.set_xlabel("Lookahead Distance D (m)")
    ax_coll.set_ylabel("Collision Rate (Wilson 95% CI)")
    ax_coll.set_ylim(-0.05, 1.05)
    ax_coll.set_title("Fixed-D Sweep: Collision Rate vs. D")
    ax_coll.grid(True, alpha=0.3)

    ax_cpu.errorbar(
        ds,
        cpu_means,
        yerr=cpu_stds,
        marker="s",
        color="#2ca02c",
        linewidth=2.0,
        capsize=4,
    )
    ax_cpu.set_xticks(ds)
    ax_cpu.set_xlabel("Lookahead Distance D (m)")
    ax_cpu.set_ylabel("Navigation CPU % (Mean +/- Std)")
    ax_cpu.set_ylim(bottom=0.0)
    ax_cpu.set_title("Fixed-D Sweep: CPU % vs. D")
    ax_cpu.grid(True, alpha=0.3)

    return _save_png_and_pdf(fig, output_path)


def _extract_theta_pairs(
    theta_points: Sequence[tuple[float, float]] | Sequence[Mapping[str, Any]] | Sequence[Any] | Path | str,
) -> list[tuple[float, float]]:
    """Normalize Step 6 ``theta_on`` false-trigger sweep data into ``(theta, rate)`` pairs."""
    if isinstance(theta_points, (str, Path)):
        path = Path(theta_points)
        if not path.is_file():
            return []
        if path.suffix.lower() == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            return _extract_theta_pairs(raw)
        pairs: list[tuple[float, float]] = []
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                theta = float(row["theta_on"])
                rate_str = row.get("false_trigger_trial_rate") or row.get("false_trigger_rate") or "0.0"
                pairs.append((theta, float(rate_str)))
        return sorted(pairs, key=lambda p: p[0])

    out: list[tuple[float, float]] = []
    for item in theta_points:
        if isinstance(item, Mapping):
            theta = float(item["theta_on"])
            rate = float(item.get("false_trigger_trial_rate", item.get("false_trigger_rate", 0.0)))
            out.append((theta, rate))
        elif hasattr(item, "theta_on"):
            theta = float(getattr(item, "theta_on"))
            rate = float(
                getattr(
                    item,
                    "false_trigger_trial_rate",
                    getattr(item, "false_trigger_rate", 0.0),
                )
            )
            out.append((theta, rate))
        elif isinstance(item, Sequence) and len(item) >= 2:
            out.append((float(item[0]), float(item[1])))
    return sorted(out, key=lambda p: p[0])


def _extract_chosen_theta(
    theta_points: Sequence[tuple[float, float]] | Sequence[Mapping[str, Any]] | Sequence[Any] | Path | str,
) -> float | None:
    """Extract ``chosen_theta_on`` metadata from ``theta_sweep.json`` or dict rows if present."""
    if isinstance(theta_points, (str, Path)):
        path = Path(theta_points)
        if path.is_file() and path.suffix.lower() == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping) and raw.get("chosen_theta_on") is not None:
                return float(raw["chosen_theta_on"])
            return _extract_chosen_theta(raw)
        return None
    if isinstance(theta_points, Mapping) and theta_points.get("chosen_theta_on") is not None:
        return float(theta_points["chosen_theta_on"])
    for item in theta_points:
        if isinstance(item, Mapping) and item.get("chosen_theta_on") is not None:
            return float(item["chosen_theta_on"])
    return None


def plot_false_trigger_vs_theta(
    theta_points: Sequence[tuple[float, float]] | Sequence[Mapping[str, Any]] | Sequence[Any] | Path | str,
    output_path: Path | str,
    chosen_theta: float | None = None,
) -> tuple[Path, Path]:
    """Plot control-run false-trigger rate vs. ``theta_on`` threshold."""
    pairs = _extract_theta_pairs(theta_points)
    effective_chosen = chosen_theta if chosen_theta is not None else _extract_chosen_theta(theta_points)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    if not pairs:
        ax.text(0.5, 0.5, "No theta_on sweep data available", ha="center", va="center")
        ax.set_title("False-Trigger Rate vs. theta_on")
        return _save_png_and_pdf(fig, output_path)

    thetas = [p[0] for p in pairs]
    rates = [p[1] for p in pairs]
    ax.plot(thetas, rates, marker="o", linewidth=2.0, color="#1f77b4", label="False-trigger rate")
    if effective_chosen is not None:
        ax.axvline(
            float(effective_chosen),
            color="#2ca02c",
            linestyle="--",
            linewidth=1.8,
            label=f"Chosen theta_on = {float(effective_chosen):.2f}",
        )

    ax.set_xlabel("Looming Threshold theta_on")
    ax.set_ylabel("False-Trigger Rate (fraction of control runs)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Static Corridor Control: False-Trigger Rate vs. theta_on")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)
    return _save_png_and_pdf(fig, output_path)


def plot_cpu_vs_speed(records: Sequence[TrialMetricsRecord], output_path: Path | str) -> Path:
    """Plot planner+reflex single-core CPU % against speed across all three modes."""
    png_path, _ = plot_cpu_percent_per_mode(records, output_path=output_path, experiment_group=None)
    return png_path


def plot_yolo_throughput(records: Sequence[TrialMetricsRecord], output_path: Path | str) -> Path:
    """Plot opportunistic YOLOv8n throughput (fps) and discard rate across modes."""
    png_path, _ = plot_yolo_fps_and_discard_rate(
        records,
        output_path=output_path,
        experiment_group=None,
    )
    return png_path


def plot_success_and_clearance(
    records: Sequence[TrialMetricsRecord],
    output_path: Path | str,
) -> Path:
    """Plot collision rate (Wilson 95% CI) and minimum clearance across modes/speeds."""
    fig, (ax_coll, ax_clr) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    if not records:
        for ax, title in (
            (ax_coll, "Collision Rate vs. Speed"),
            (ax_clr, "Minimum Obstacle Clearance vs. Speed"),
        ):
            ax.text(0.5, 0.5, "No benchmark records available", ha="center", va="center")
            ax.set_title(title)
        png_path, _ = _save_png_and_pdf(fig, output_path)
        return png_path

    modes = _ordered_modes(records)
    speeds = sorted({float(r.speed_mps) for r in records})
    cells = compute_avoidance_rate_cells(records, experiment_group=None, modes=modes, speeds=speeds)
    by_key = {(c.mode, c.speed_mps): c for c in cells}
    offsets = np.linspace(-0.15, 0.15, num=max(1, len(modes))) if len(modes) > 1 else [0.0]

    for idx, mode in enumerate(modes):
        xs = np.asarray(speeds, dtype=np.float64) + offsets[idx]
        c_rates, c_low, c_high = [], [], []
        clr_means, clr_stds = [], []
        for s in speeds:
            cell = by_key.get((mode, s))
            if cell is None or cell.n_total == 0:
                c_rates.append(np.nan)
                c_low.append(0.0)
                c_high.append(0.0)
            else:
                cr = 1.0 - cell.rate
                c_rates.append(cr)
                c_low.append(max(0.0, cr - (1.0 - cell.ci_high)))
                c_high.append(max(0.0, (1.0 - cell.ci_low) - cr))
            clrs = [
                r.min_clearance_m
                for r in records
                if r.mode == mode and math.isclose(float(r.speed_mps), s) and math.isfinite(r.min_clearance_m)
            ]
            if clrs:
                clr_means.append(float(np.mean(clrs)))
                clr_stds.append(float(np.std(clrs, ddof=1)) if len(clrs) > 1 else 0.0)
            else:
                clr_means.append(np.nan)
                clr_stds.append(0.0)

        color = _mode_color(mode, idx)
        marker = _MODE_MARKERS.get(mode, "o")
        label = _mode_label(mode)
        ax_coll.errorbar(xs, c_rates, yerr=[c_low, c_high], marker=marker, color=color, capsize=4, label=label)
        ax_clr.errorbar(xs, clr_means, yerr=clr_stds, marker=marker, color=color, capsize=4, label=label)

    for ax in (ax_coll, ax_clr):
        ax.set_xticks(speeds)
        ax.set_xticklabels([f"{s:g}" for s in speeds])
        ax.set_xlabel("Threat Speed (m/s)")
        ax.grid(True, alpha=0.3)

    ax_coll.set_ylim(-0.05, 1.05)
    ax_coll.set_ylabel("Collision Rate (Wilson 95% CI)")
    ax_coll.set_title("Collision Rate vs. Speed")
    ax_clr.set_ylabel("Min Clearance (m, Mean +/- Std)")
    ax_clr.set_title("Minimum Obstacle Clearance")
    ax_clr.legend(frameon=True)

    png_path, _ = _save_png_and_pdf(fig, output_path)
    return png_path


def generate_all_plots(
    records: Sequence[TrialMetricsRecord],
    output_dir: Path | str,
    theta_points: Sequence[tuple[float, float]] | Sequence[Mapping[str, Any]] | Sequence[Any] | Path | str | None = None,
    chosen_theta: float | None = None,
) -> dict[str, tuple[Path, Path]]:
    """Generate all six evaluation figures (PNG + PDF) inside ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, tuple[Path, Path]] = {
        "collision_rate_vs_speed": plot_collision_rate_vs_speed(
            records,
            out / "collision_rate_vs_speed",
        ),
        "cpu_percent_per_mode": plot_cpu_percent_per_mode(
            records,
            out / "cpu_percent_per_mode",
        ),
        "yolo_fps_and_discard_rate": plot_yolo_fps_and_discard_rate(
            records,
            out / "yolo_fps_and_discard_rate",
        ),
        "path_recovery_rmse": plot_path_recovery_rmse(
            records,
            out / "path_recovery_rmse",
        ),
        "fixed_d_sweep": plot_fixed_d_sweep(
            records,
            out / "fixed_d_sweep",
        ),
    }
    if theta_points is not None:
        outputs["false_trigger_vs_theta"] = plot_false_trigger_vs_theta(
            theta_points,
            out / "false_trigger_vs_theta",
            chosen_theta=chosen_theta,
        )
    return outputs
