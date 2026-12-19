"""Lognormal/empirical latency and planner-contention model for YOLOv8n scheduling.

MODELLING ASSUMPTION (CPU Contention):
Effective simulated YOLO latency is modelled as::

    latency_s = base_sample_s / (1.0 - planner_load)

where ``base_sample_s`` is drawn from a seeded log-normal distribution whose
median is anchored to measured wall-clock YOLOv8n inference times (when
``median_from_measured=True``) or ``fallback_median_s``, and ``planner_load`` is
the planner CPU fraction accumulated over the trailing 1.0 simulated second
(clamped to ``yolo.max_planner_load < 1.0``). This captures single-core
processor-sharing contention between continuous/frequent planning and the
background perception payload.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from etip.config.settings import YoloConfig


class PlannerLoadTracker:
    """Computes trailing 1-second planner CPU fraction from sim-time deltas."""

    def __init__(self, window_s: float = 1.0, max_load: float = 0.95) -> None:
        self._window_s = float(window_s)
        self._max_load = float(max_load)
        self._samples: deque[tuple[float, float]] = deque()
        self._window_cpu_s = 0.0

    def reset(self) -> None:
        """Clear sliding window samples."""
        self._samples.clear()
        self._window_cpu_s = 0.0

    def record(self, sim_time_s: float, delta_planner_cpu_s: float) -> None:
        """Record planner CPU time consumed at ``sim_time_s``."""
        if delta_planner_cpu_s > 0.0:
            self._samples.append((float(sim_time_s), float(delta_planner_cpu_s)))
            self._window_cpu_s += float(delta_planner_cpu_s)
        self._prune(sim_time_s)

    def _prune(self, sim_time_s: float) -> None:
        cutoff = float(sim_time_s) - self._window_s
        while self._samples and self._samples[0][0] < cutoff:
            _, cpu_s = self._samples.popleft()
            self._window_cpu_s = max(0.0, self._window_cpu_s - cpu_s)

    def current_load(self, sim_time_s: float) -> float:
        """Return clamped planner CPU fraction in ``[0.0, max_load]`` over the trailing window."""
        self._prune(sim_time_s)
        if sim_time_s <= 0.0:
            return 0.0
        load = self._window_cpu_s / self._window_s
        return float(min(self._max_load, max(0.0, load)))


class LatencyModel:
    """Tracks measured YOLOv8n inference times and samples contention-scaled latency."""

    def __init__(self, cfg: YoloConfig) -> None:
        """Initialize latency distribution settings from ``YoloConfig``."""
        self._cfg = cfg
        self._measurements_s: list[float] = []
        self._frozen_median_s: float | None = None

    def reset(self, clear_frozen: bool = False) -> None:
        """Clear recorded empirical inference durations (preserving frozen calibration unless requested)."""
        self._measurements_s.clear()
        if clear_frozen:
            self._frozen_median_s = None

    @property
    def frozen_median_s(self) -> float | None:
        """Return pre-trial frozen calibrated median latency in seconds, if set."""
        return self._frozen_median_s

    def freeze_median(self, median_s: float) -> None:
        """Freeze a fixed calibrated median latency anchor across paired runs."""
        if median_s <= 0.0:
            raise ValueError(f"median_s must be > 0, got {median_s}")
        self._frozen_median_s = float(median_s)

    def clear_frozen_median(self) -> None:
        """Clear any frozen median latency override."""
        self._frozen_median_s = None

    @property
    def measurements_s(self) -> tuple[float, ...]:
        """Return all recorded wall-clock inference durations in seconds."""
        return tuple(self._measurements_s)

    def record_measurement(self, duration_s: float) -> None:
        """Record one measured YOLOv8n wall-clock inference duration in seconds."""
        if duration_s <= 0.0:
            raise ValueError(f"duration_s must be > 0, got {duration_s}")
        self._measurements_s.append(float(duration_s))

    def median_s(self) -> float:
        """Return deterministic median latency anchor (frozen, measured if enabled, or fallback)."""
        if self._frozen_median_s is not None:
            return self._frozen_median_s
        if self._cfg.median_from_measured and self._measurements_s:
            return float(np.median(self._measurements_s))
        return float(self._cfg.fallback_median_s)

    def sample_s(
        self,
        rng: np.random.Generator,
        planner_load: float = 0.0,
    ) -> float:
        """Sample a stochastic, contention-adjusted simulated latency in seconds.

        Applies the single-core processor-sharing contention factor
        ``1 / (1 - clamped_planner_load)``.
        """
        anchor_s = self.median_s()
        dist = self._cfg.latency_dist

        if dist == "fixed":
            base_s = anchor_s
        elif dist == "empirical":
            if self._measurements_s:
                idx = int(rng.integers(0, len(self._measurements_s)))
                base_s = self._measurements_s[idx]
            else:
                base_s = anchor_s
        else:
            # Log-normal with exact median == anchor_s: exp(ln(anchor) + sigma * Z)
            z_val = float(rng.normal(0.0, self._cfg.lognormal_sigma))
            base_s = anchor_s * math.exp(z_val)

        clamped_load = min(self._cfg.max_planner_load, max(0.0, float(planner_load)))
        return float(base_s / (1.0 - clamped_load))
