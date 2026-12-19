"""Per-trial metrics schema, path recovery RMSE, aggregation, and CSV/JSONL I/O."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TrialMetricsRecord:
    """Standardized metrics captured for a single benchmark trial."""

    mode: str
    scenario: str
    speed_mps: float
    trial_index: int
    trial_seed: int
    success: bool
    collided: bool
    flight_time_s: float
    min_clearance_m: float
    planner_cpu_s: float
    reflex_cpu_s: float
    cpu_percent: float
    yolo_inference_s: float
    yolo_frames_completed: int
    yolo_frames_discarded: int
    yolo_throughput_fps: float
    num_tier2_wakes: int
    num_tier3_dodges: int
    experiment_group: str = "main"
    lookahead_m: float = 4.0
    sense_range_m: float = 6.0
    sense_delay_s: float = 0.05
    z_profile_cpu_s: float = 0.0
    yolo_started: int = 0
    yolo_skipped: int = 0
    rtf: float = 0.0
    path_recovery_rmse_m: float | None = None
    num_false_triggers: int = 0

    @property
    def planner_cpu_percent(self) -> float:
        """Return (x, y) planner CPU % over flight duration."""
        return (self.planner_cpu_s / self.flight_time_s * 100.0) if self.flight_time_s > 0.0 else 0.0

    @property
    def z_profile_cpu_percent(self) -> float:
        """Return 2.5D z(s) profile CPU % over flight duration."""
        return (self.z_profile_cpu_s / self.flight_time_s * 100.0) if self.flight_time_s > 0.0 else 0.0

    @property
    def reflex_cpu_percent(self) -> float:
        """Return Tier 3 reflex CPU % over flight duration."""
        return (self.reflex_cpu_s / self.flight_time_s * 100.0) if self.flight_time_s > 0.0 else 0.0

    @property
    def yolo_cpu_percent(self) -> float:
        """Return YOLO wall-clock inference CPU % in its own separate column."""
        return (self.yolo_inference_s / self.flight_time_s * 100.0) if self.flight_time_s > 0.0 else 0.0


@dataclass(frozen=True)
class AggregatedMetrics:
    """Summary statistics grouped by (experiment_group, mode, scenario, speed_mps, lookahead_m)."""

    experiment_group: str
    mode: str
    scenario: str
    speed_mps: float
    lookahead_m: float
    n_trials: int
    avoidance_rate: float
    success_rate: float
    collision_rate: float
    median_cpu_percent: float
    iqr_cpu_percent: float
    median_planner_cpu_percent: float
    median_z_profile_cpu_percent: float
    median_reflex_cpu_percent: float
    median_yolo_throughput_fps: float
    median_yolo_inference_s: float
    median_yolo_cpu_percent: float
    total_yolo_started: int
    total_yolo_completed: int
    total_yolo_discarded: int
    total_yolo_skipped: int
    median_rtf: float
    median_path_recovery_rmse_m: float | None
    n_recovery_trials: int
    false_trigger_trial_rate: float
    mean_false_triggers_per_flight: float
    median_wake_ups: float
    median_min_clearance_m: float


def _point_to_polyline_distance_sq(point_xy: np.ndarray, polyline_xy: np.ndarray) -> float:
    """Return squared minimum Euclidean distance from ``point_xy`` to ``polyline_xy``."""
    if polyline_xy.shape[0] == 0:
        return 0.0
    if polyline_xy.shape[0] == 1:
        diff = point_xy - polyline_xy[0]
        return float(np.dot(diff, diff))

    best_sq = math.inf
    for idx in range(polyline_xy.shape[0] - 1):
        a = polyline_xy[idx]
        b = polyline_xy[idx + 1]
        ab = b - a
        ab_sq = float(np.dot(ab, ab))
        if ab_sq <= 1e-12:
            d_sq = float(np.sum((point_xy - a) ** 2))
        else:
            t = max(0.0, min(1.0, float(np.dot(point_xy - a, ab) / ab_sq)))
            proj = a + t * ab
            d_sq = float(np.sum((point_xy - proj) ** 2))
        if d_sq < best_sq:
            best_sq = d_sq
    return best_sq


def compute_path_recovery_rmse(
    trajectory_log: Sequence[tuple[float, float, float, float]],
    pre_dodge_reference: Sequence[tuple[float, float]],
    dodge_timestamps_s: Sequence[float],
    recovery_epsilon_m: float = 0.15,
    max_recovery_window_s: float = 3.0,
) -> float | None:
    """Compute post-dodge path-recovery RMSE against the pre-dodge reference route.

    Measured from the first dodge trigger ``t0`` until the drone returns within
    ``recovery_epsilon_m`` of ``pre_dodge_reference`` (after leaving the path or
    completing the initial step) or until ``t0 + max_recovery_window_s``.
    Returns ``None`` if no dodge occurred or inputs are empty.
    """
    if not dodge_timestamps_s or not trajectory_log or not pre_dodge_reference:
        return None

    ref_xy = np.asarray(pre_dodge_reference, dtype=np.float64).reshape(-1, 2)
    t0 = float(dodge_timestamps_s[0])
    t_max = t0 + float(max_recovery_window_s)
    eps_sq = float(recovery_epsilon_m) ** 2

    sq_errors: list[float] = []
    left_corridor = False
    for t_s, x_m, y_m, _ in trajectory_log:
        if t_s < t0 - 1e-9:
            continue
        if t_s > t_max + 1e-9:
            break
        d_sq = _point_to_polyline_distance_sq(np.array([x_m, y_m], dtype=np.float64), ref_xy)
        sq_errors.append(d_sq)
        if d_sq > eps_sq:
            left_corridor = True
        elif left_corridor and (t_s - t0) > 0.05:
            break

    if not sq_errors:
        return None
    return float(math.sqrt(sum(sq_errors) / float(len(sq_errors))))


def trial_record_to_dict(record: TrialMetricsRecord) -> dict[str, Any]:
    """Serialize a ``TrialMetricsRecord`` into a JSON/CSV-friendly dictionary."""
    data = asdict(record)
    data["planner_cpu_percent"] = record.planner_cpu_percent
    data["z_profile_cpu_percent"] = record.z_profile_cpu_percent
    data["reflex_cpu_percent"] = record.reflex_cpu_percent
    data["yolo_cpu_percent"] = record.yolo_cpu_percent
    return data


def trial_record_from_dict(raw: dict[str, Any]) -> TrialMetricsRecord:
    """Deserialize a dictionary (from CSV or JSONL) back into ``TrialMetricsRecord``."""
    valid_fields = {f.name for f in fields(TrialMetricsRecord)}
    filtered = {k: v for k, v in raw.items() if k in valid_fields}

    def _to_bool(val: Any) -> bool:
        if isinstance(val, bool):
            return val
        return str(val).strip().lower() in {"true", "1", "yes"}

    def _to_opt_float(val: Any) -> float | None:
        if val is None or val == "" or str(val).lower() == "none":
            return None
        f = float(val)
        return None if math.isnan(f) else f

    return TrialMetricsRecord(
        mode=str(filtered["mode"]),
        scenario=str(filtered["scenario"]),
        speed_mps=float(filtered["speed_mps"]),
        trial_index=int(filtered["trial_index"]),
        trial_seed=int(filtered["trial_seed"]),
        success=_to_bool(filtered["success"]),
        collided=_to_bool(filtered["collided"]),
        flight_time_s=float(filtered["flight_time_s"]),
        min_clearance_m=float(filtered["min_clearance_m"]),
        planner_cpu_s=float(filtered["planner_cpu_s"]),
        reflex_cpu_s=float(filtered["reflex_cpu_s"]),
        cpu_percent=float(filtered["cpu_percent"]),
        yolo_inference_s=float(filtered["yolo_inference_s"]),
        yolo_frames_completed=int(filtered["yolo_frames_completed"]),
        yolo_frames_discarded=int(filtered["yolo_frames_discarded"]),
        yolo_throughput_fps=float(filtered["yolo_throughput_fps"]),
        num_tier2_wakes=int(filtered["num_tier2_wakes"]),
        num_tier3_dodges=int(filtered["num_tier3_dodges"]),
        experiment_group=str(filtered.get("experiment_group", "main")),
        lookahead_m=float(filtered.get("lookahead_m", 4.0)),
        sense_range_m=float(filtered.get("sense_range_m", 6.0)),
        sense_delay_s=float(filtered.get("sense_delay_s", 0.05)),
        z_profile_cpu_s=float(filtered.get("z_profile_cpu_s", 0.0)),
        yolo_started=int(filtered.get("yolo_started", 0)),
        yolo_skipped=int(filtered.get("yolo_skipped", 0)),
        rtf=float(filtered.get("rtf", 0.0)),
        path_recovery_rmse_m=_to_opt_float(filtered.get("path_recovery_rmse_m")),
        num_false_triggers=int(filtered.get("num_false_triggers", 0)),
    )


def append_trial_jsonl(record: TrialMetricsRecord, jsonl_path: Path | str) -> Path:
    """Append one trial record immediately to a JSONL file and flush to disk."""
    path = Path(jsonl_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(trial_record_to_dict(record)) + "\n")
        handle.flush()
    return path


def append_trial_csv(record: TrialMetricsRecord, csv_path: Path | str) -> Path:
    """Append one trial record immediately to a CSV file (writing header if new)."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = trial_record_to_dict(record)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
    return path


def load_results_jsonl(jsonl_path: Path | str) -> list[TrialMetricsRecord]:
    """Load saved ``TrialMetricsRecord`` rows from a JSONL file."""
    path = Path(jsonl_path)
    if not path.is_file():
        return []
    records: list[TrialMetricsRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(trial_record_from_dict(json.loads(stripped)))
    return records


def save_results_csv(records: Sequence[TrialMetricsRecord], output_path: Path | str) -> Path:
    """Write all per-trial metric records cleanly to a CSV file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        path.write_text("", encoding="utf-8")
        return path
    rows = [trial_record_to_dict(r) for r in records]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_summary_csv(summaries: Sequence[AggregatedMetrics], output_path: Path | str) -> Path:
    """Write aggregated summary metrics to a CSV file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not summaries:
        path.write_text("", encoding="utf-8")
        return path
    rows = [asdict(s) for s in summaries]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _median_and_iqr(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return float(q50), float(q75 - q25)


def aggregate_trial_metrics(records: Sequence[TrialMetricsRecord]) -> list[AggregatedMetrics]:
    """Group trial records by ``(experiment_group, mode, scenario, speed_mps, lookahead_m)``."""
    grouped: dict[tuple[str, str, str, float, float], list[TrialMetricsRecord]] = defaultdict(list)
    for rec in records:
        key = (
            rec.experiment_group,
            rec.mode,
            rec.scenario,
            float(rec.speed_mps),
            float(rec.lookahead_m),
        )
        grouped[key].append(rec)

    summaries: list[AggregatedMetrics] = []
    for key in sorted(grouped.keys()):
        group_name, mode, scenario, speed_mps, lookahead_m = key
        items = grouped[key]
        n = len(items)
        collision_rate = sum(1 for r in items if r.collided) / float(n)
        avoidance_rate = 1.0 - collision_rate
        success_rate = sum(1 for r in items if r.success) / float(n)

        med_cpu, iqr_cpu = _median_and_iqr([r.cpu_percent for r in items])
        med_plan_cpu, _ = _median_and_iqr([r.planner_cpu_percent for r in items])
        med_z_cpu, _ = _median_and_iqr([r.z_profile_cpu_percent for r in items])
        med_ref_cpu, _ = _median_and_iqr([r.reflex_cpu_percent for r in items])
        med_yolo_fps, _ = _median_and_iqr([r.yolo_throughput_fps for r in items])
        med_yolo_inf, _ = _median_and_iqr([r.yolo_inference_s for r in items])
        med_yolo_cpu, _ = _median_and_iqr([r.yolo_cpu_percent for r in items])
        med_rtf, _ = _median_and_iqr([r.rtf for r in items])
        med_wakes, _ = _median_and_iqr([float(r.num_tier2_wakes) for r in items])
        finite_clearances = [
            r.min_clearance_m for r in items if math.isfinite(r.min_clearance_m)
        ]
        med_clr, _ = _median_and_iqr(finite_clearances)

        recovery_vals = [
            r.path_recovery_rmse_m for r in items if r.path_recovery_rmse_m is not None
        ]
        med_rec = float(np.median(recovery_vals)) if recovery_vals else None

        false_trial_rate = sum(1 for r in items if r.num_false_triggers > 0) / float(n)
        mean_false = sum(r.num_false_triggers for r in items) / float(n)

        summaries.append(
            AggregatedMetrics(
                experiment_group=group_name,
                mode=mode,
                scenario=scenario,
                speed_mps=speed_mps,
                lookahead_m=lookahead_m,
                n_trials=n,
                avoidance_rate=avoidance_rate,
                success_rate=success_rate,
                collision_rate=collision_rate,
                median_cpu_percent=med_cpu,
                iqr_cpu_percent=iqr_cpu,
                median_planner_cpu_percent=med_plan_cpu,
                median_z_profile_cpu_percent=med_z_cpu,
                median_reflex_cpu_percent=med_ref_cpu,
                median_yolo_throughput_fps=med_yolo_fps,
                median_yolo_inference_s=med_yolo_inf,
                median_yolo_cpu_percent=med_yolo_cpu,
                total_yolo_started=sum(r.yolo_started for r in items),
                total_yolo_completed=sum(r.yolo_frames_completed for r in items),
                total_yolo_discarded=sum(r.yolo_frames_discarded for r in items),
                total_yolo_skipped=sum(r.yolo_skipped for r in items),
                median_rtf=med_rtf,
                median_path_recovery_rmse_m=med_rec,
                n_recovery_trials=len(recovery_vals),
                false_trigger_trial_rate=false_trial_rate,
                mean_false_triggers_per_flight=mean_false,
                median_wake_ups=med_wakes,
                median_min_clearance_m=med_clr,
            )
        )
    return summaries
