"""Bio-inspired LPLC2 looming detector operating on 120 Hz forward grayscale frames.

Implements a lightweight, allocation-light approximation of the Drosophila LPLC2
radial-outward looming circuit (Klapoetke et al., 2017, Nature):
consecutive low-resolution grayscale frames are processed via OpenCV
``DISOpticalFlow`` (ULTRAFAST preset) and projected onto outward radial unit
vectors across four cardinal sectors (``left``, ``right``, ``up``, ``down``),
rectifying away inward/receding motion.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from etip.config.settings import Tier3Config
from etip.utils.timing import DEFAULT_TIMING_REGISTRY, TimingRegistry, timed

SECTOR_NAMES: tuple[str, ...] = ("left", "right", "up", "down")


@dataclass(frozen=True)
class LoomingResult:
    """Per-sector outward radial expansion rate output (no identity, no range)."""

    sector_scores: dict[str, float]
    strongest_sector: str
    total_score: float
    max_score: float
    timestamp_s: float


LoomingFrameOutput = LoomingResult


class Lplc2LoomingDetector:
    """Computes per-sector outward radial looming rates from 120 Hz grayscale frames.

    Information-channel contract:
    - Consumes low-res forward grayscale frames only.
    - Outputs per-sector outward expansion scores only (no object identity, no range).
    """

    def __init__(
        self,
        cfg: Tier3Config,
        timing_registry: TimingRegistry | None = None,
    ) -> None:
        """Initialize DIS optical flow solver, precomputed radial templates, and buffers."""
        self._cfg = cfg
        self._timing_registry = (
            timing_registry if timing_registry is not None else DEFAULT_TIMING_REGISTRY
        )
        cv2.setNumThreads(1)
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        # Warm up OpenCV DIS internal buffers once during init so frame 1 avoids cold-start lag.
        _dummy = np.zeros((48, 64), dtype=np.uint8)
        self._dis.calc(_dummy, _dummy, None)

        self._shape_hw: tuple[int, int] | None = None
        self._has_prev = False
        self._prev_u8: np.ndarray | None = None
        self._curr_u8: np.ndarray | None = None
        self._curr_f32: np.ndarray | None = None
        self._flow_f32: np.ndarray | None = None
        self._u_rel_f32: np.ndarray | None = None
        self._v_rel_f32: np.ndarray | None = None
        self._proj_f32: np.ndarray | None = None
        self._rx_f32: np.ndarray | None = None
        self._ry_f32: np.ndarray | None = None
        self._sector_indices: dict[str, np.ndarray] = {}
        self._frame_times_ns: list[int] = []

    def reset(self) -> None:
        """Reset previous-frame history and timing telemetry for a new episode."""
        self._has_prev = False
        self._frame_times_ns.clear()

    def _allocate_for_shape(self, height: int, width: int) -> None:
        """Preallocate all working buffers and radial sector templates once per resolution."""
        self._shape_hw = (height, width)
        self._prev_u8 = np.empty((height, width), dtype=np.uint8)
        self._curr_u8 = np.empty((height, width), dtype=np.uint8)
        self._curr_f32 = np.empty((height, width), dtype=np.float32)
        self._flow_f32 = np.zeros((height, width, 2), dtype=np.float32)
        self._u_rel_f32 = np.empty((height, width), dtype=np.float32)
        self._v_rel_f32 = np.empty((height, width), dtype=np.float32)
        self._proj_f32 = np.empty((height, width), dtype=np.float32)

        yy, xx = np.mgrid[:height, :width].astype(np.float32)
        dx = xx - np.float32((width - 1) * 0.5)
        dy = yy - np.float32((height - 1) * 0.5)
        radius = np.hypot(dx, dy)
        safe_radius = np.where(radius > 1e-6, radius, np.float32(1.0))

        self._rx_f32 = (dx / safe_radius).astype(np.float32)
        self._ry_f32 = (dy / safe_radius).astype(np.float32)
        self._rx_f32[radius <= 1e-6] = 0.0
        self._ry_f32[radius <= 1e-6] = 0.0

        norm_x = np.abs(dx) / np.float32(width)
        norm_y = np.abs(dy) / np.float32(height)
        masks = {
            "left": (dx < 0.0) & (norm_x >= norm_y),
            "right": (dx > 0.0) & (norm_x >= norm_y),
            "up": (dy < 0.0) & (norm_y > norm_x),
            "down": (dy > 0.0) & (norm_y > norm_x),
        }
        self._sector_indices = {
            name: np.flatnonzero(mask.ravel()) for name, mask in masks.items()
        }
        self._has_prev = False

    def _preprocess(self, frame: np.ndarray) -> None:
        """Ensure 2D grayscale, apply optional light blur, and update reusable buffers."""
        if frame.size == 0:
            raise ValueError(f"Empty frame provided to Lplc2LoomingDetector (shape={frame.shape})")
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        elif frame.ndim == 2:
            gray = frame
        else:
            raise ValueError(f"Expected 2D grayscale or 3D RGB frame, got shape {frame.shape}")

        height, width = gray.shape
        if height <= 0 or width <= 0:
            raise ValueError(f"Frame dimensions must be positive, got shape {gray.shape}")
        stride = max(1, self._cfg.flow_downsample)
        if stride > 1:
            gray = np.ascontiguousarray(gray[::stride, ::stride])
            height, width = gray.shape

        if self._shape_hw != (height, width):
            self._allocate_for_shape(height, width)

        assert self._curr_u8 is not None and self._curr_f32 is not None
        if gray.dtype != np.uint8:
            np.clip(gray, 0, 255, out=self._curr_f32)
            gray_u8 = self._curr_f32.astype(np.uint8)
        else:
            gray_u8 = gray

        ksize = self._cfg.blur_kernel_size
        if ksize >= 3:
            cv2.GaussianBlur(gray_u8, (ksize, ksize), 0.8, dst=self._curr_u8)
        else:
            np.copyto(self._curr_u8, gray_u8)

        # Maintain float32 preprocessed copy for normalized intensity inspection/filtering.
        np.multiply(self._curr_u8, np.float32(1.0 / 255.0), out=self._curr_f32)

    def latency_summary_ms(self) -> dict[str, float]:
        """Return count, mean, and p99 per-frame execution time in milliseconds."""
        if not self._frame_times_ns:
            return {"count": 0.0, "mean_ms": 0.0, "p99_ms": 0.0}
        arr_ms = np.asarray(self._frame_times_ns, dtype=np.float64) / 1_000_000.0
        return {
            "count": float(arr_ms.size),
            "mean_ms": float(np.mean(arr_ms)),
            "p99_ms": float(np.percentile(arr_ms, 99)),
        }

    def process_frame(self, gray_frame: np.ndarray, sim_time_s: float) -> LoomingResult:
        """Process one grayscale frame and return outward radial expansion scores."""
        t0_ns = time.perf_counter_ns()
        with timed("reflex", registry=self._timing_registry):
            self._preprocess(gray_frame)
            assert (
                self._prev_u8 is not None
                and self._curr_u8 is not None
                and self._flow_f32 is not None
                and self._u_rel_f32 is not None
                and self._v_rel_f32 is not None
                and self._proj_f32 is not None
                and self._rx_f32 is not None
                and self._ry_f32 is not None
            )

            if not self._has_prev:
                np.copyto(self._prev_u8, self._curr_u8)
                self._has_prev = True
                zero_scores = {name: 0.0 for name in SECTOR_NAMES}
                result = LoomingResult(
                    sector_scores=zero_scores,
                    strongest_sector=SECTOR_NAMES[0],
                    total_score=0.0,
                    max_score=0.0,
                    timestamp_s=float(sim_time_s),
                )
            else:
                self._dis.calc(self._prev_u8, self._curr_u8, self._flow_f32)
                np.copyto(self._prev_u8, self._curr_u8)

                u = self._flow_f32[..., 0]
                v = self._flow_f32[..., 1]

                if self._cfg.pan_suppression:
                    mean_u = np.float32(np.mean(u))
                    mean_v = np.float32(np.mean(v))
                    np.subtract(u, mean_u, out=self._u_rel_f32)
                    np.subtract(v, mean_v, out=self._v_rel_f32)
                else:
                    np.copyto(self._u_rel_f32, u)
                    np.copyto(self._v_rel_f32, v)

                # Radial outward projection: (u_rel * rx + v_rel * ry), clipped >= 0.
                np.multiply(self._u_rel_f32, self._rx_f32, out=self._proj_f32)
                self._proj_f32 += self._v_rel_f32 * self._ry_f32
                if self._cfg.rectify_threshold > 0.0:
                    self._proj_f32 -= np.float32(self._cfg.rectify_threshold)
                np.maximum(self._proj_f32, np.float32(0.0), out=self._proj_f32)

                flat_proj = self._proj_f32.ravel()
                sector_scores: dict[str, float] = {}
                for name in SECTOR_NAMES:
                    idx = self._sector_indices[name]
                    sector_scores[name] = float(np.mean(flat_proj[idx])) if idx.size > 0 else 0.0

                strongest_sector = max(SECTOR_NAMES, key=lambda s: sector_scores[s])
                max_score = sector_scores[strongest_sector]
                total_score = float(sum(sector_scores.values()))
                result = LoomingResult(
                    sector_scores=sector_scores,
                    strongest_sector=strongest_sector,
                    total_score=total_score,
                    max_score=max_score,
                    timestamp_s=float(sim_time_s),
                )

        self._frame_times_ns.append(time.perf_counter_ns() - t0_ns)
        return result
