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
        frame_shape_hw: tuple[int, int] | None = None,
    ) -> None:
        """Initialize DIS optical flow solver, precomputed radial templates, and buffers."""
        self._cfg = cfg
        self._timing_registry = (
            timing_registry if timing_registry is not None else DEFAULT_TIMING_REGISTRY
        )
        cv2.setNumThreads(1)
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self._dis.setFinestScale(int(cfg.dis_finest_scale))
        self._dis.setGradientDescentIterations(int(cfg.dis_gd_iterations))
        self._dis.setUseSpatialPropagation(bool(cfg.dis_spatial_propagation))
        self._dis.setUseMeanNormalization(bool(cfg.dis_use_mean_normalization))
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
        self._tmp_f32: np.ndarray | None = None
        self._rx_f32: np.ndarray | None = None
        self._ry_f32: np.ndarray | None = None
        self._gaussian_mask_f32: np.ndarray | None = None
        self._sector_id_flat: np.ndarray | None = None
        self._sector_counts: np.ndarray | None = None
        self._sector_flat_indices: tuple[np.ndarray, ...] = ()
        self._patch_ps: int = 1
        self._patch_h: int = 1
        self._patch_w: int = 1
        self._patch_crop_h: int = 1
        self._patch_crop_w: int = 1
        self._patch_sector_indices: tuple[np.ndarray, ...] = ()
        self._sector_ema: dict[str, float] = {name: 0.0 for name in SECTOR_NAMES}
        self._frame_times_ns: list[int] = []
        if frame_shape_hw is not None:
            h, w = int(frame_shape_hw[0]), int(frame_shape_hw[1])
            stride = max(1, self._cfg.flow_downsample)
            self._allocate_for_shape(max(1, h // stride), max(1, w // stride))

    def reset(self) -> None:
        """Reset previous-frame history and timing telemetry for a new episode."""
        self._has_prev = False
        self._frame_times_ns.clear()
        for name in SECTOR_NAMES:
            self._sector_ema[name] = 0.0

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
        self._tmp_f32 = np.empty((height, width), dtype=np.float32)

        yy, xx = np.mgrid[:height, :width].astype(np.float32)
        dx = xx - np.float32((width - 1) * 0.5)
        dy = yy - np.float32((height - 1) * 0.5)
        radius = np.hypot(dx, dy)
        safe_radius = np.where(radius > 1e-6, radius, np.float32(1.0))

        self._rx_f32 = (dx / safe_radius).astype(np.float32)
        self._ry_f32 = (dy / safe_radius).astype(np.float32)
        self._rx_f32[radius <= 1e-6] = 0.0
        self._ry_f32[radius <= 1e-6] = 0.0

        sigma_x = float(self._cfg.gaussian_weight_sigma_x)
        sigma_y = float(self._cfg.gaussian_weight_sigma_y)
        exponent = np.zeros((height, width), dtype=np.float32)
        has_gaussian = False
        if sigma_x > 0.0 and width > 1:
            x_norm = dx / np.float32((width - 1) * 0.5)
            exponent += np.float32(-0.5 / (sigma_x * sigma_x)) * (x_norm * x_norm)
            has_gaussian = True
        if sigma_y > 0.0 and height > 1:
            y_norm = dy / np.float32((height - 1) * 0.5)
            exponent += np.float32(-0.5 / (sigma_y * sigma_y)) * (y_norm * y_norm)
            has_gaussian = True
        self._gaussian_mask_f32 = np.exp(exponent).astype(np.float32) if has_gaussian else None

        norm_x = np.abs(dx) / np.float32(width)
        norm_y = np.abs(dy) / np.float32(height)
        masks = (
            (dx < 0.0) & (norm_x >= norm_y),
            (dx > 0.0) & (norm_x >= norm_y),
            (dy < 0.0) & (norm_y > norm_x),
            (dy > 0.0) & (norm_y > norm_x),
        )
        sector_ids = np.full(height * width, len(SECTOR_NAMES), dtype=np.intp)
        counts = np.ones(len(SECTOR_NAMES), dtype=np.float64)
        flat_indices: list[np.ndarray] = []
        for idx, mask in enumerate(masks):
            flat_mask = mask.ravel()
            sector_ids[flat_mask] = idx
            counts[idx] = float(max(1, int(np.count_nonzero(flat_mask))))
            flat_indices.append(np.flatnonzero(flat_mask))
        self._sector_id_flat = sector_ids
        self._sector_counts = counts
        self._sector_flat_indices = tuple(flat_indices)

        ps = max(1, min(int(self._cfg.patch_size), height, width))
        ph = max(1, height // ps)
        pw = max(1, width // ps)
        self._patch_ps = ps
        self._patch_h = ph
        self._patch_w = pw
        self._patch_crop_h = ph * ps
        self._patch_crop_w = pw * ps

        py_centers = (ps * 0.5 - 0.5) + ps * np.arange(ph, dtype=np.float32)
        px_centers = (ps * 0.5 - 0.5) + ps * np.arange(pw, dtype=np.float32)
        p_yy, p_xx = np.meshgrid(py_centers, px_centers, indexing="ij")
        p_dx = p_xx - np.float32((width - 1) * 0.5)
        p_dy = p_yy - np.float32((height - 1) * 0.5)
        p_nx = np.abs(p_dx) / np.float32(width)
        p_ny = np.abs(p_dy) / np.float32(height)
        p_masks = (
            (p_dx < 0.0) & (p_nx >= p_ny),
            (p_dx > 0.0) & (p_nx >= p_ny),
            (p_dy < 0.0) & (p_ny > p_nx),
            (p_dy > 0.0) & (p_ny > p_nx),
        )
        self._patch_sector_indices = tuple(
            np.flatnonzero(pm.ravel()) for pm in p_masks
        )
        self._has_prev = False
        for name in SECTOR_NAMES:
            self._sector_ema[name] = 0.0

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
                and self._tmp_f32 is not None
                and self._rx_f32 is not None
                and self._ry_f32 is not None
                and self._sector_id_flat is not None
                and self._sector_counts is not None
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
                    # O(N) quickselect median rejects one-sided flat-surface DIS outliers.
                    u_flat = u.ravel()
                    v_flat = v.ravel()
                    mid_idx = u_flat.size // 2
                    pan_u = np.float32(np.partition(u_flat, mid_idx)[mid_idx])
                    pan_v = np.float32(np.partition(v_flat, mid_idx)[mid_idx])
                    np.subtract(u, pan_u, out=self._u_rel_f32)
                    np.subtract(v, pan_v, out=self._v_rel_f32)
                else:
                    np.copyto(self._u_rel_f32, u)
                    np.copyto(self._v_rel_f32, v)

                # Radial outward projection: (u_rel * rx + v_rel * ry), clipped >= 0.
                np.multiply(self._u_rel_f32, self._rx_f32, out=self._proj_f32)
                np.multiply(self._v_rel_f32, self._ry_f32, out=self._tmp_f32)
                self._proj_f32 += self._tmp_f32
                if self._cfg.rectify_threshold > 0.0:
                    self._proj_f32 -= np.float32(self._cfg.rectify_threshold)
                np.maximum(self._proj_f32, np.float32(0.0), out=self._proj_f32)
                if self._gaussian_mask_f32 is not None:
                    self._proj_f32 *= self._gaussian_mask_f32

                sector_scores = self._pool_sector_scores()
                if self._cfg.surge_gain > 0.0 and self._cfg.surge_ema_decay > 0.0:
                    decay = float(self._cfg.surge_ema_decay)
                    alpha = float(self._cfg.surge_alpha)
                    gain = float(self._cfg.surge_gain)
                    min_raw = float(self._cfg.surge_min_raw)
                    boosted_scores: dict[str, float] = {}
                    for name in SECTOR_NAMES:
                        raw = float(sector_scores[name])
                        prev_ema = self._sector_ema[name]
                        surge = max(0.0, raw - alpha * prev_ema) if raw >= min_raw else 0.0
                        boosted_scores[name] = raw + gain * surge
                        self._sector_ema[name] = decay * prev_ema + (1.0 - decay) * raw
                    sector_scores = boosted_scores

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

    def _pool_sector_scores(self) -> dict[str, float]:
        """Aggregate positive outward radial expansion per sector using configured RF pooling."""
        assert self._proj_f32 is not None and self._sector_id_flat is not None
        assert self._sector_counts is not None

        mode = self._cfg.pooling_mode
        if mode == "mean":
            sums = np.bincount(
                self._sector_id_flat,
                weights=self._proj_f32.ravel(),
                minlength=len(SECTOR_NAMES) + 1,
            )
            return {
                name: float(sums[idx] / self._sector_counts[idx])
                for idx, name in enumerate(SECTOR_NAMES)
            }

        if mode == "top_fraction":
            flat_proj = self._proj_f32.ravel()
            frac = self._cfg.top_k_fraction
            min_sup = self._cfg.min_support_pixels
            scores: dict[str, float] = {}
            for idx, name in enumerate(SECTOR_NAMES):
                s_idx = self._sector_flat_indices[idx]
                if s_idx.size == 0:
                    scores[name] = 0.0
                    continue
                vals = flat_proj[s_idx]
                k = min(vals.size, max(min_sup, int(vals.size * frac)))
                scores[name] = float(np.mean(np.partition(vals, vals.size - k)[-k:]))
            return scores

        # Default "patch_top_k": coarse sub-grid of (patch_size x patch_size) localized patches.
        ps = self._patch_ps
        ph = self._patch_h
        pw = self._patch_w
        cropped = self._proj_f32[: self._patch_crop_h, : self._patch_crop_w]
        block_means = cropped.reshape(ph, ps, pw, ps).mean(axis=(1, 3)).ravel()
        top_k = self._cfg.patch_top_k
        scores = {}
        for idx, name in enumerate(SECTOR_NAMES):
            p_idx = self._patch_sector_indices[idx]
            if p_idx.size == 0:
                scores[name] = 0.0
                continue
            vals = block_means[p_idx]
            k = min(top_k, vals.size)
            scores[name] = float(np.mean(np.partition(vals, vals.size - k)[-k:]))
        return scores
