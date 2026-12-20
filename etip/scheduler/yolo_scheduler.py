"""Opportunistic YOLOv8n scheduler with decoupled compute and sim-time delivery."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from etip.config.settings import YoloConfig
from etip.scheduler.latency import LatencyModel, PlannerLoadTracker
from etip.utils.logging_config import get_logger
from etip.utils.timing import DEFAULT_TIMING_REGISTRY, TimingRegistry, timed

_LOGGER = get_logger("scheduler.yolo")


@dataclass(frozen=True)
class YoloDetection:
    """Single bounding-box detection produced by YOLOv8n (for throughput/vis only)."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class YoloDeliveryRecord:
    """Completed YOLOv8n job record delivered at ``delivered_sim_time_s``."""

    frame_sim_time_s: float
    delivered_sim_time_s: float
    latency_s: float
    measured_compute_s: float
    detections: tuple[YoloDetection, ...]


@dataclass(frozen=True)
class _PendingYoloJob:
    start_sim_time_s: float
    ready_sim_time_s: float
    latency_s: float
    measured_compute_s: float
    detections: tuple[YoloDetection, ...]


@dataclass(frozen=True)
class YoloJobResult:
    """Outcome of one scheduler tick (start, delivery, discard, or skip)."""

    started: bool
    completed: bool
    discarded: bool
    skipped: bool
    pending: bool
    inference_time_s: float
    simulated_latency_s: float
    detections: tuple[YoloDetection, ...]
    skipped_reason: str | None = None

    @property
    def executed(self) -> bool:
        """Backward-compatible alias for ``started``."""
        return self.started

    @property
    def num_detections(self) -> int:
        """Return number of delivered detections on this tick."""
        return len(self.detections)


def resolve_yolo_device(device_spec: str) -> str:
    """Resolve ``yolo.device`` ('auto', 'cpu', 'cuda', 'cuda:<idx>') to an active device."""
    spec = device_spec.strip().lower()
    if spec == "auto":
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return spec


class _UltralyticsYoloRunner:
    """Lazy loader and inference wrapper for Ultralytics YOLOv8n."""

    def __init__(self, cfg: YoloConfig) -> None:
        self._cfg = cfg
        self._model = None
        self.resolved_device = resolve_yolo_device(cfg.device)
        self._warmed_up = False

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(self._cfg.torch_num_threads)
        cv2.setNumThreads(self._cfg.cv2_num_threads)
        self.resolved_device = resolve_yolo_device(self._cfg.device)
        self._model = YOLO(self._cfg.model_name)
        if not self._warmed_up:
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            self._model.predict(
                source=dummy,
                conf=self._cfg.conf_threshold,
                device=self.resolved_device,
                verbose=False,
            )
            self._warmed_up = True

    def warmup(self, sample_frame: np.ndarray) -> None:
        """Load weights and run one untimed warmup pass before trial timing begins."""
        self._ensure_loaded()
        assert self._model is not None
        self._model.predict(
            source=sample_frame,
            conf=self._cfg.conf_threshold,
            device=self.resolved_device,
            verbose=False,
        )
        self._warmed_up = True

    def __call__(self, rgb_frame: np.ndarray) -> tuple[YoloDetection, ...]:
        self._ensure_loaded()
        assert self._model is not None
        results = self._model.predict(
            source=rgb_frame,
            conf=self._cfg.conf_threshold,
            device=self.resolved_device,
            verbose=False,
        )
        if not results or results[0].boxes is None:
            return ()
        boxes = results[0].boxes
        names = self._model.names
        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy()
        dets: list[YoloDetection] = []
        for coords, conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
            cid = int(cls_id)
            dets.append(
                YoloDetection(
                    class_id=cid,
                    class_name=str(names.get(cid, cid)),
                    confidence=float(conf),
                    bbox_xyxy=(
                        float(coords[0]),
                        float(coords[1]),
                        float(coords[2]),
                        float(coords[3]),
                    ),
                )
            )
        return tuple(dets)


def annotate_detections(
    rgb_frame: np.ndarray,
    detections: Sequence[YoloDetection],
) -> np.ndarray:
    """Draw bounding boxes and labels onto a copy of ``rgb_frame`` for visualization."""
    canvas = rgb_frame.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox_xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 40), 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        cv2.putText(
            canvas,
            label,
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 220, 40),
            1,
            cv2.LINE_AA,
        )
    return canvas


class YoloScheduler:
    """Schedules YOLOv8n jobs with decoupled compute and simulated-time delivery.

    Information-channel contract: YOLO detections are stored purely as
    throughput/visualization metrics and NEVER influence navigation.
    """

    def __init__(
        self,
        cfg: YoloConfig,
        latency_model: LatencyModel | None = None,
        timing_registry: TimingRegistry | None = None,
        model_fn: Callable[[np.ndarray], Sequence[YoloDetection]] | None = None,
    ) -> None:
        """Initialize YOLO runner, latency/contention model, and counters."""
        self._cfg = cfg
        self._latency_model = latency_model if latency_model is not None else LatencyModel(cfg)
        self._timing_registry = (
            timing_registry if timing_registry is not None else DEFAULT_TIMING_REGISTRY
        )
        self._model_fn = model_fn if model_fn is not None else _UltralyticsYoloRunner(cfg)
        self._load_tracker = PlannerLoadTracker(
            window_s=1.0,
            max_load=cfg.max_planner_load,
        )

        self._pending: _PendingYoloJob | None = None
        self._started = 0
        self._completed = 0
        self._discarded = 0
        self._skipped = 0
        self._compute_times_s: list[float] = []
        self._sim_latencies_s: list[float] = []
        self._delivered_records: list[YoloDeliveryRecord] = []

    @property
    def resolved_device(self) -> str:
        """Return the resolved inference device ('cuda:0' or 'cpu')."""
        dev = getattr(self._model_fn, "resolved_device", None)
        return str(dev) if dev is not None else resolve_yolo_device(self._cfg.device)

    @property
    def is_pending(self) -> bool:
        """Return True if a YOLO job is currently awaiting simulated delivery."""
        return self._pending is not None

    @property
    def delivered_records(self) -> tuple[YoloDeliveryRecord, ...]:
        """Return all completed detection deliveries (stored for metrics/demo only)."""
        return tuple(self._delivered_records)

    def reset(self, reset_latency_model: bool = False) -> None:
        """Reset episode job counters, pending job state, and planner load window."""
        self._pending = None
        self._started = 0
        self._completed = 0
        self._discarded = 0
        self._skipped = 0
        self._compute_times_s.clear()
        self._sim_latencies_s.clear()
        self._delivered_records.clear()
        self._load_tracker.reset()
        if reset_latency_model:
            self._latency_model.reset()

    def warmup(self, sample_frame: np.ndarray) -> None:
        """Warm up the underlying detector outside timed simulation steps."""
        cv2.setNumThreads(self._cfg.cv2_num_threads)
        warmup_fn = getattr(self._model_fn, "warmup", None)
        if callable(warmup_fn):
            warmup_fn(sample_frame)

    def calibrate_median(self, sample_frame: np.ndarray, n_trials: int = 3) -> float:
        """Run an untimed pre-trial calibration pass and freeze ``LatencyModel``'s median."""
        if n_trials < 1:
            raise ValueError(f"n_trials must be >= 1, got {n_trials}")
        self.warmup(sample_frame)
        samples_s: list[float] = []
        for _ in range(n_trials):
            t0_ns = time.perf_counter_ns()
            self._model_fn(sample_frame)
            elapsed_s = max(1e-9, (time.perf_counter_ns() - t0_ns) / 1_000_000_000.0)
            samples_s.append(elapsed_s)
        calibrated = float(np.median(samples_s))
        self._latency_model.freeze_median(calibrated)
        return calibrated

    def record_planner_cpu(self, sim_time_s: float, delta_planner_cpu_s: float) -> None:
        """Update the trailing 1-second planner CPU load tracker."""
        self._load_tracker.record(sim_time_s, delta_planner_cpu_s)

    def step(
        self,
        sim_time_s: float,
        rgb_frame_or_fn: Callable[[], np.ndarray] | np.ndarray | None,
        latency_rng: np.random.Generator,
        opportunistic: bool = True,
        is_sleeping: bool = True,
        expected_remaining_sleep_s: float = 0.0,
        dodge_active: bool = False,
        dodge_triggered: bool = False,
        wake_reason: str | None = None,
        planner_load: float | None = None,
    ) -> YoloJobResult:
        """Advance scheduler by one sim tick: cancel/deliver pending jobs and admit new ones."""
        discarded_now = False
        completed_now = False
        started_now = False
        skipped_now = False
        skipped_reason: str | None = None
        delivered_dets: tuple[YoloDetection, ...] = ()
        infer_s = 0.0
        sim_lat_s = 0.0

        # 1. Cancellation checks on any pending job.
        if self._pending is not None:
            interrupt_cancel = dodge_triggered or dodge_active or wake_reason in (
                "dead-end",
                "interrupt",
            )
            checkpoint_cancel = (
                opportunistic
                and wake_reason == "checkpoint"
                and self._cfg.discard_on_checkpoint_wake
            )
            if interrupt_cancel or checkpoint_cancel:
                self._pending = None
                self._discarded += 1
                discarded_now = True
                _LOGGER.debug(
                    "Discarded pending YOLO job at sim_time=%.4fs (dodge=%s wake=%s)",
                    sim_time_s,
                    dodge_triggered or dodge_active,
                    wake_reason,
                )

        # 2. Delivery check for undisturbed pending job.
        if self._pending is not None and sim_time_s >= (self._pending.ready_sim_time_s - 1e-9):
            job = self._pending
            self._pending = None
            self._completed += 1
            completed_now = True
            delivered_dets = job.detections
            infer_s = job.measured_compute_s
            sim_lat_s = job.latency_s
            self._delivered_records.append(
                YoloDeliveryRecord(
                    frame_sim_time_s=job.start_sim_time_s,
                    delivered_sim_time_s=float(sim_time_s),
                    latency_s=job.latency_s,
                    measured_compute_s=job.measured_compute_s,
                    detections=job.detections,
                )
            )

        # 3. Admission check if idle and a frame source is available.
        if self._pending is None and rgb_frame_or_fn is not None:
            if opportunistic:
                if not is_sleeping or dodge_active or dodge_triggered:
                    skipped_reason = "not_sleeping"
                elif (
                    self._cfg.skip_if_sleep_lt_median
                    and expected_remaining_sleep_s < self._latency_model.median_s()
                ):
                    self._skipped += 1
                    skipped_now = True
                    skipped_reason = "sleep_lt_median"
                else:
                    started_now = True
            else:
                # Best-effort baseline: no sleep gate, start whenever idle.
                started_now = True

            if started_now:
                frame = rgb_frame_or_fn() if callable(rgb_frame_or_fn) else rgb_frame_or_fn
                t0_ns = time.perf_counter_ns()
                with timed("yolo", registry=self._timing_registry):
                    raw_dets = self._model_fn(frame)
                infer_s = (time.perf_counter_ns() - t0_ns) / 1_000_000_000.0
                if infer_s > 0.0:
                    self._latency_model.record_measurement(infer_s)

                load = (
                    self._load_tracker.current_load(sim_time_s)
                    if planner_load is None
                    else float(planner_load)
                )
                sim_lat_s = self._latency_model.sample_s(latency_rng, planner_load=load)
                dets_tuple = tuple(raw_dets)
                self._pending = _PendingYoloJob(
                    start_sim_time_s=float(sim_time_s),
                    ready_sim_time_s=float(sim_time_s) + sim_lat_s,
                    latency_s=sim_lat_s,
                    measured_compute_s=infer_s,
                    detections=dets_tuple,
                )
                self._started += 1
                self._compute_times_s.append(infer_s)
                self._sim_latencies_s.append(sim_lat_s)

                if sim_lat_s <= 1e-9:
                    job = self._pending
                    self._pending = None
                    self._completed += 1
                    completed_now = True
                    delivered_dets = job.detections
                    self._delivered_records.append(
                        YoloDeliveryRecord(
                            frame_sim_time_s=job.start_sim_time_s,
                            delivered_sim_time_s=float(sim_time_s),
                            latency_s=job.latency_s,
                            measured_compute_s=job.measured_compute_s,
                            detections=job.detections,
                        )
                    )
        elif self._pending is not None and skipped_reason is None:
            skipped_reason = "job_pending"

        return YoloJobResult(
            started=started_now,
            completed=completed_now,
            discarded=discarded_now,
            skipped=skipped_now,
            pending=self._pending is not None,
            inference_time_s=infer_s,
            simulated_latency_s=sim_lat_s,
            detections=delivered_dets,
            skipped_reason=skipped_reason,
        )

    def maybe_run_during_sleep(
        self,
        rgb_frame: np.ndarray,
        remaining_sleep_s: float,
        latency_rng: np.random.Generator,
        sim_time_s: float = 0.0,
        is_sleeping: bool = True,
        dodge_active: bool = False,
        dodge_triggered: bool = False,
        wake_reason: str | None = None,
    ) -> YoloJobResult:
        """Convenience wrapper for opportunistic sleep-window YOLO scheduling."""
        return self.step(
            sim_time_s=sim_time_s,
            rgb_frame_or_fn=rgb_frame,
            latency_rng=latency_rng,
            opportunistic=True,
            is_sleeping=is_sleeping,
            expected_remaining_sleep_s=remaining_sleep_s,
            dodge_active=dodge_active,
            dodge_triggered=dodge_triggered,
            wake_reason=wake_reason,
        )

    def run_best_effort(
        self,
        rgb_frame: np.ndarray,
        latency_rng: np.random.Generator,
        sim_time_s: float = 0.0,
    ) -> YoloJobResult:
        """Convenience wrapper for continuous baseline best-effort YOLO scheduling."""
        return self.step(
            sim_time_s=sim_time_s,
            rgb_frame_or_fn=rgb_frame,
            latency_rng=latency_rng,
            opportunistic=False,
        )

    def stats(
        self,
        flight_sim_s: float | None = None,
        wall_time_s: float | None = None,
    ) -> dict[str, int | float]:
        """Return counters, simulated/wall FPS, RTF, and inference-time statistics."""
        sim_fps = (
            self._completed / float(flight_sim_s)
            if flight_sim_s is not None and flight_sim_s > 0.0
            else 0.0
        )
        wall_fps = (
            self._completed / float(wall_time_s)
            if wall_time_s is not None and wall_time_s > 0.0
            else 0.0
        )
        rtf = (
            float(flight_sim_s) / float(wall_time_s)
            if flight_sim_s is not None and wall_time_s is not None and wall_time_s > 0.0
            else 0.0
        )
        comp_arr = np.asarray(self._compute_times_s, dtype=np.float64)
        lat_arr = np.asarray(self._sim_latencies_s, dtype=np.float64)
        total_dets = sum(len(r.detections) for r in self._delivered_records)

        return {
            "started": self._started,
            "completed": self._completed,
            "discarded": self._discarded,
            "skipped": self._skipped,
            "pending": int(self._pending is not None),
            "simulated_fps": sim_fps,
            "wall_clock_fps": wall_fps,
            "rtf": rtf,
            "yolo_inference_total_s": self._timing_registry.total_s("yolo"),
            "mean_compute_ms": float(np.mean(comp_arr) * 1000.0) if comp_arr.size else 0.0,
            "median_compute_ms": float(np.median(comp_arr) * 1000.0) if comp_arr.size else 0.0,
            "p99_compute_ms": float(np.percentile(comp_arr, 99) * 1000.0) if comp_arr.size else 0.0,
            "mean_simulated_latency_s": float(np.mean(lat_arr)) if lat_arr.size else 0.0,
            "total_detections": total_dets,
        }
