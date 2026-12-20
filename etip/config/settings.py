"""Typed configuration dataclasses, YAML loader, and range validation."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping, TypeVar

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "default.yaml"

_VALID_MODES = frozenset({"baseline", "ablation", "proposed"})
_VALID_LATENCY_DISTS = frozenset({"lognormal", "fixed", "empirical"})
_VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})

_T = TypeVar("_T")


class ConfigValidationError(ValueError):
    """Raised when a configuration file or parameter fails schema or range validation."""


def _require_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigValidationError(f"{name} must be a positive int, got {value!r}")
    return value


def _require_non_negative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigValidationError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _require_positive_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0.0:
        raise ConfigValidationError(f"{name} must be > 0, got {value!r}")
    return float(value)


def _require_non_negative_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) < 0.0:
        raise ConfigValidationError(f"{name} must be >= 0, got {value!r}")
    return float(value)


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ConfigValidationError(f"{name} must be a bool, got {value!r}")
    return value


def _require_non_empty_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigValidationError(f"{name} must be a non-empty string, got {value!r}")
    return value


@dataclass(frozen=True)
class SimConfig:
    """Simulation timing, camera geometry, and episode limits."""

    physics_hz: int
    ctrl_hz: int
    forward_cam_every_n_steps: int
    forward_cam_width: int
    forward_cam_height: int
    forward_cam_fov_deg: float
    downward_cam_width: int
    downward_cam_height: int
    downward_cam_fov_deg: float
    flight_altitude_m: float
    max_flight_time_s: float
    acceptance_duration_s: float
    min_rtf: float
    gui: bool
    always_render_forward_camera: bool = False

    def __post_init__(self) -> None:
        _require_positive_int("sim.physics_hz", self.physics_hz)
        _require_positive_int("sim.ctrl_hz", self.ctrl_hz)
        if self.physics_hz % self.ctrl_hz != 0:
            raise ConfigValidationError(
                f"sim.physics_hz ({self.physics_hz}) must be divisible by sim.ctrl_hz ({self.ctrl_hz})"
            )
        _require_positive_int("sim.forward_cam_every_n_steps", self.forward_cam_every_n_steps)
        if self.physics_hz % self.forward_cam_every_n_steps != 0:
            raise ConfigValidationError(
                f"sim.physics_hz ({self.physics_hz}) must be divisible by "
                f"sim.forward_cam_every_n_steps ({self.forward_cam_every_n_steps})"
            )
        _require_positive_int("sim.forward_cam_width", self.forward_cam_width)
        _require_positive_int("sim.forward_cam_height", self.forward_cam_height)
        if not (64 <= self.forward_cam_width <= 160 and 48 <= self.forward_cam_height <= 120):
            raise ConfigValidationError(
                "sim.forward_cam_width/height must lie within 64x48..160x120, "
                f"got {self.forward_cam_width}x{self.forward_cam_height}"
            )
        fov_fwd = _require_positive_float("sim.forward_cam_fov_deg", self.forward_cam_fov_deg)
        if fov_fwd >= 180.0:
            raise ConfigValidationError(f"sim.forward_cam_fov_deg must be < 180, got {fov_fwd}")
        _require_positive_int("sim.downward_cam_width", self.downward_cam_width)
        _require_positive_int("sim.downward_cam_height", self.downward_cam_height)
        if self.downward_cam_width != 640 or self.downward_cam_height != 480:
            raise ConfigValidationError(
                "sim.downward_cam_width/height must be 640x480, "
                f"got {self.downward_cam_width}x{self.downward_cam_height}"
            )
        fov_down = _require_positive_float("sim.downward_cam_fov_deg", self.downward_cam_fov_deg)
        if fov_down >= 180.0:
            raise ConfigValidationError(f"sim.downward_cam_fov_deg must be < 180, got {fov_down}")
        _require_positive_float("sim.flight_altitude_m", self.flight_altitude_m)
        _require_positive_float("sim.max_flight_time_s", self.max_flight_time_s)
        _require_positive_float("sim.acceptance_duration_s", self.acceptance_duration_s)
        _require_positive_float("sim.min_rtf", self.min_rtf)
        _require_bool("sim.gui", self.gui)
        _require_bool(
            "sim.always_render_forward_camera", self.always_render_forward_camera
        )

    @property
    def forward_cam_hz(self) -> float:
        """Return nominal forward camera capture rate in Hz."""
        return self.physics_hz / self.forward_cam_every_n_steps


@dataclass(frozen=True)
class DroneConfig:
    """Physical quadcopter geometry and kinematic limits."""

    model: str
    radius_m: float
    safety_margin_m: float
    max_speed_mps: float
    max_accel_mps2: float

    def __post_init__(self) -> None:
        model = _require_non_empty_str("drone.model", self.model)
        if model != "CF2X":
            raise ConfigValidationError(f"drone.model must be 'CF2X', got {model!r}")
        _require_positive_float("drone.radius_m", self.radius_m)
        _require_non_negative_float("drone.safety_margin_m", self.safety_margin_m)
        _require_positive_float("drone.max_speed_mps", self.max_speed_mps)
        _require_positive_float("drone.max_accel_mps2", self.max_accel_mps2)

    @property
    def collision_threshold_m(self) -> float:
        """Return effective collision distance (radius + safety margin) in meters."""
        return self.radius_m + self.safety_margin_m


@dataclass(frozen=True)
class Tier1Config:
    """Tier 1 global 2D occupancy grid and A* planner parameters."""

    grid_resolution_m: float
    inflation_radius_m: float
    extra_inflation_m: float
    waypoint_spacing_m: float
    allow_diagonal: bool

    def __post_init__(self) -> None:
        _require_positive_float("tier1.grid_resolution_m", self.grid_resolution_m)
        _require_non_negative_float("tier1.inflation_radius_m", self.inflation_radius_m)
        _require_non_negative_float("tier1.extra_inflation_m", self.extra_inflation_m)
        _require_positive_float("tier1.waypoint_spacing_m", self.waypoint_spacing_m)
        _require_bool("tier1.allow_diagonal", self.allow_diagonal)


@dataclass(frozen=True)
class Tier2Config:
    """Tier 2 intermittent 2D/2.5D TEB local planner parameters."""

    lookahead_m: float
    replan_hz: float
    horizon_steps: int
    dt_s: float
    dt_min_s: float
    dt_max_s: float
    max_nfev: int
    opt_tol: float
    vertical_clearance_m: float
    extra_clearance_m: float
    weight_start: float
    weight_end: float
    weight_obstacle: float
    weight_velocity: float
    weight_accel: float
    weight_time: float
    weight_smooth: float
    weight_ref: float
    infeasible_cost_threshold: float
    goal_tolerance_m: float
    wake_distance_m: float
    min_sleep_s: float
    max_sleep_s: float
    enable_2_5d: bool
    enable_sz_profile: bool = False
    sz_min_altitude_m: float = 0.40
    sz_max_altitude_m: float = 2.20
    sz_max_vel_mps: float = 1.50
    sz_max_accel_mps2: float = 2.50
    sz_weight_start: float = 20.0
    sz_weight_nominal: float = 0.80
    sz_weight_clearance: float = 60.0
    sz_weight_vel: float = 18.0
    sz_weight_accel: float = 16.0
    sz_weight_smooth: float = 2.5

    @property
    def sz_enabled(self) -> bool:
        """Return True when 2.5D (x, y) + z(s) altitude profiling is enabled."""
        return bool(self.enable_sz_profile or self.enable_2_5d)

    def __post_init__(self) -> None:
        _require_positive_float("tier2.lookahead_m", self.lookahead_m)
        _require_positive_float("tier2.replan_hz", self.replan_hz)
        horizon = _require_positive_int("tier2.horizon_steps", self.horizon_steps)
        if horizon < 3:
            raise ConfigValidationError(f"tier2.horizon_steps must be >= 3, got {horizon}")
        _require_positive_float("tier2.dt_s", self.dt_s)
        dt_min = _require_positive_float("tier2.dt_min_s", self.dt_min_s)
        dt_max = _require_positive_float("tier2.dt_max_s", self.dt_max_s)
        if dt_max <= dt_min:
            raise ConfigValidationError(
                f"tier2.dt_max_s ({dt_max}) must be > tier2.dt_min_s ({dt_min})"
            )
        _require_positive_int("tier2.max_nfev", self.max_nfev)
        _require_positive_float("tier2.opt_tol", self.opt_tol)
        _require_non_negative_float("tier2.vertical_clearance_m", self.vertical_clearance_m)
        _require_non_negative_float("tier2.extra_clearance_m", self.extra_clearance_m)
        for w_name in (
            "weight_start",
            "weight_end",
            "weight_obstacle",
            "weight_velocity",
            "weight_accel",
            "weight_time",
            "weight_smooth",
            "weight_ref",
            "infeasible_cost_threshold",
            "sz_weight_start",
            "sz_weight_nominal",
            "sz_weight_clearance",
            "sz_weight_vel",
            "sz_weight_accel",
            "sz_weight_smooth",
        ):
            _require_positive_float(f"tier2.{w_name}", getattr(self, w_name))
        _require_positive_float("tier2.goal_tolerance_m", self.goal_tolerance_m)
        _require_positive_float("tier2.wake_distance_m", self.wake_distance_m)
        min_sleep = _require_non_negative_float("tier2.min_sleep_s", self.min_sleep_s)
        max_sleep = _require_positive_float("tier2.max_sleep_s", self.max_sleep_s)
        if max_sleep < min_sleep:
            raise ConfigValidationError(
                f"tier2.max_sleep_s ({max_sleep}) must be >= tier2.min_sleep_s ({min_sleep})"
            )
        _require_bool("tier2.enable_2_5d", self.enable_2_5d)
        _require_bool("tier2.enable_sz_profile", self.enable_sz_profile)
        sz_min = _require_positive_float("tier2.sz_min_altitude_m", self.sz_min_altitude_m)
        sz_max = _require_positive_float("tier2.sz_max_altitude_m", self.sz_max_altitude_m)
        if sz_max <= sz_min:
            raise ConfigValidationError(
                f"tier2.sz_max_altitude_m ({sz_max}) must be > tier2.sz_min_altitude_m ({sz_min})"
            )
        _require_positive_float("tier2.sz_max_vel_mps", self.sz_max_vel_mps)
        _require_positive_float("tier2.sz_max_accel_mps2", self.sz_max_accel_mps2)


@dataclass(frozen=True)
class DodgeConfig:
    """Tier 3 reflex trigger, hysteresis, hold/cooldown, and escalation thresholds."""

    theta_on: float
    theta_off_ratio: float
    offset_m: float
    t_hold_s: float
    t_cool_s: float
    escalate_ratio: float
    hysteresis_frames: int
    symmetry_rel_tol: float
    false_trigger_ang_rate_rps: float
    false_trigger_texture_var: float
    min_override_altitude_m: float = 0.40
    pitch_roll_gate_rps: float = 1.65

    def __post_init__(self) -> None:
        _require_positive_float("dodge.theta_on", self.theta_on)
        off_ratio = _require_positive_float("dodge.theta_off_ratio", self.theta_off_ratio)
        if off_ratio >= 1.0:
            raise ConfigValidationError(
                f"dodge.theta_off_ratio must be in (0, 1), got {off_ratio}"
            )
        _require_positive_float("dodge.offset_m", self.offset_m)
        _require_non_negative_float("dodge.t_hold_s", self.t_hold_s)
        _require_non_negative_float("dodge.t_cool_s", self.t_cool_s)
        escalate = _require_positive_float("dodge.escalate_ratio", self.escalate_ratio)
        if escalate <= 1.0:
            raise ConfigValidationError(
                f"dodge.escalate_ratio must be > 1.0, got {escalate}"
            )
        _require_positive_int("dodge.hysteresis_frames", self.hysteresis_frames)
        sym = _require_non_negative_float("dodge.symmetry_rel_tol", self.symmetry_rel_tol)
        if sym >= 1.0:
            raise ConfigValidationError(
                f"dodge.symmetry_rel_tol must be in [0, 1), got {sym}"
            )
        _require_positive_float(
            "dodge.false_trigger_ang_rate_rps", self.false_trigger_ang_rate_rps
        )
        _require_positive_float(
            "dodge.false_trigger_texture_var", self.false_trigger_texture_var
        )
        _require_non_negative_float(
            "dodge.min_override_altitude_m", self.min_override_altitude_m
        )
        _require_non_negative_float(
            "dodge.pitch_roll_gate_rps", self.pitch_roll_gate_rps
        )


@dataclass(frozen=True)
class Tier3Config:
    """Bio-inspired LPLC2 looming detector signal-processing parameters."""

    num_sectors: int
    highpass_tau_s: float
    rectify_threshold: float
    blur_kernel_size: int
    flow_downsample: int
    pan_suppression: bool
    dis_finest_scale: int = 2
    dis_gd_iterations: int = 3
    dis_spatial_propagation: bool = True
    dis_use_mean_normalization: bool = False
    pooling_mode: str = "patch_top_k"
    patch_size: int = 5
    patch_top_k: int = 4
    top_k_fraction: float = 0.06
    min_support_pixels: int = 4
    gaussian_weight_sigma_x: float = 0.45
    gaussian_weight_sigma_y: float = 0.65
    surge_ema_decay: float = 0.0
    surge_alpha: float = 1.0
    surge_gain: float = 0.0
    surge_min_raw: float = 0.0

    def __post_init__(self) -> None:
        sectors = _require_positive_int("tier3.num_sectors", self.num_sectors)
        if sectors != 4:
            raise ConfigValidationError(
                f"tier3.num_sectors must be 4 (left, right, up, down), got {sectors}"
            )
        _require_positive_float("tier3.highpass_tau_s", self.highpass_tau_s)
        _require_non_negative_float("tier3.rectify_threshold", self.rectify_threshold)
        ksize = _require_non_negative_int("tier3.blur_kernel_size", self.blur_kernel_size)
        if ksize != 0 and (ksize < 3 or ksize % 2 == 0):
            raise ConfigValidationError(
                f"tier3.blur_kernel_size must be 0 or an odd int >= 3, got {ksize}"
            )
        _require_positive_int("tier3.flow_downsample", self.flow_downsample)
        _require_bool("tier3.pan_suppression", self.pan_suppression)
        _require_non_negative_int("tier3.dis_finest_scale", self.dis_finest_scale)
        _require_positive_int("tier3.dis_gd_iterations", self.dis_gd_iterations)
        _require_bool("tier3.dis_spatial_propagation", self.dis_spatial_propagation)
        _require_bool("tier3.dis_use_mean_normalization", self.dis_use_mean_normalization)
        pm = _require_non_empty_str("tier3.pooling_mode", self.pooling_mode)
        if pm not in {"patch_top_k", "top_fraction", "mean"}:
            raise ConfigValidationError(
                f"tier3.pooling_mode must be 'patch_top_k', 'top_fraction', or 'mean', got {pm!r}"
            )
        _require_positive_int("tier3.patch_size", self.patch_size)
        _require_positive_int("tier3.patch_top_k", self.patch_top_k)
        frac = _require_positive_float("tier3.top_k_fraction", self.top_k_fraction)
        if frac > 1.0:
            raise ConfigValidationError(
                f"tier3.top_k_fraction must be in (0, 1], got {frac}"
            )
        _require_positive_int("tier3.min_support_pixels", self.min_support_pixels)
        _require_non_negative_float(
            "tier3.gaussian_weight_sigma_x", self.gaussian_weight_sigma_x
        )
        _require_non_negative_float(
            "tier3.gaussian_weight_sigma_y", self.gaussian_weight_sigma_y
        )
        decay = _require_non_negative_float("tier3.surge_ema_decay", self.surge_ema_decay)
        if decay >= 1.0:
            raise ConfigValidationError(
                f"tier3.surge_ema_decay must be in [0, 1), got {decay}"
            )
        _require_non_negative_float("tier3.surge_alpha", self.surge_alpha)
        _require_non_negative_float("tier3.surge_gain", self.surge_gain)
        _require_non_negative_float("tier3.surge_min_raw", self.surge_min_raw)


@dataclass(frozen=True)
class SenseTebConfig:
    """Abstract range/depth sensor parameters feeding Tier 2 TEB."""

    fov_deg: float
    range_m: float
    rate_hz: float
    delay_s: float
    pos_sigma: float
    vel_sigma: float

    def __post_init__(self) -> None:
        fov = _require_positive_float("sense_teb.fov_deg", self.fov_deg)
        if fov > 360.0:
            raise ConfigValidationError(f"sense_teb.fov_deg must be <= 360, got {fov}")
        _require_positive_float("sense_teb.range_m", self.range_m)
        _require_positive_float("sense_teb.rate_hz", self.rate_hz)
        _require_non_negative_float("sense_teb.delay_s", self.delay_s)
        _require_non_negative_float("sense_teb.pos_sigma", self.pos_sigma)
        _require_non_negative_float("sense_teb.vel_sigma", self.vel_sigma)


@dataclass(frozen=True)
class YoloConfig:
    """Opportunistic YOLOv8n payload and sleep-window scheduling parameters."""

    model_name: str
    latency_dist: str
    median_from_measured: bool
    fallback_median_s: float
    lognormal_sigma: float
    skip_if_sleep_lt_median: bool
    discard_on_checkpoint_wake: bool
    conf_threshold: float
    device: str
    torch_num_threads: int
    max_planner_load: float
    cv2_num_threads: int = 1

    def __post_init__(self) -> None:
        _require_non_empty_str("yolo.model_name", self.model_name)
        dist = _require_non_empty_str("yolo.latency_dist", self.latency_dist)
        if dist not in _VALID_LATENCY_DISTS:
            raise ConfigValidationError(
                f"yolo.latency_dist must be one of {sorted(_VALID_LATENCY_DISTS)}, got {dist!r}"
            )
        _require_bool("yolo.median_from_measured", self.median_from_measured)
        _require_positive_float("yolo.fallback_median_s", self.fallback_median_s)
        _require_non_negative_float("yolo.lognormal_sigma", self.lognormal_sigma)
        _require_bool("yolo.skip_if_sleep_lt_median", self.skip_if_sleep_lt_median)
        _require_bool("yolo.discard_on_checkpoint_wake", self.discard_on_checkpoint_wake)
        conf = _require_non_negative_float("yolo.conf_threshold", self.conf_threshold)
        if conf > 1.0:
            raise ConfigValidationError(f"yolo.conf_threshold must be <= 1.0, got {conf}")
        dev = _require_non_empty_str("yolo.device", self.device).lower()
        if dev not in {"auto", "cpu", "cuda"} and not (
            dev.startswith("cuda:") and dev[5:].isdigit()
        ):
            raise ConfigValidationError(
                "yolo.device must be 'auto', 'cpu', 'cuda', or 'cuda:<index>', "
                f"got {self.device!r}"
            )
        object.__setattr__(self, "device", dev)
        _require_positive_int("yolo.torch_num_threads", self.torch_num_threads)
        _require_positive_int("yolo.cv2_num_threads", self.cv2_num_threads)
        max_load = _require_positive_float("yolo.max_planner_load", self.max_planner_load)
        if max_load >= 1.0:
            raise ConfigValidationError(
                f"yolo.max_planner_load must be < 1.0, got {max_load}"
            )


@dataclass(frozen=True)
class ExperimentConfig:
    """Paired-seed benchmark matrix and evaluation parameters."""

    master_seed: int
    n_trials: int
    d_sweep_n_trials: int
    d_sweep_values_m: tuple[float, ...]
    control_n_trials: int
    recovery_epsilon_m: float
    recovery_window_s: float
    sensitivity_speed_mps: float
    sensitivity_range_m: float
    sensitivity_delay_s: float
    speeds_mps: tuple[float, ...]
    modes: tuple[str, ...]
    scenarios: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_non_negative_int("experiment.master_seed", self.master_seed)
        _require_positive_int("experiment.n_trials", self.n_trials)
        _require_positive_int("experiment.d_sweep_n_trials", self.d_sweep_n_trials)
        if not self.d_sweep_values_m:
            raise ConfigValidationError("experiment.d_sweep_values_m must be non-empty")
        object.__setattr__(
            self,
            "d_sweep_values_m",
            tuple(_require_positive_float("experiment.d_sweep_values_m[]", d) for d in self.d_sweep_values_m),
        )
        _require_positive_int("experiment.control_n_trials", self.control_n_trials)
        _require_positive_float("experiment.recovery_epsilon_m", self.recovery_epsilon_m)
        _require_positive_float("experiment.recovery_window_s", self.recovery_window_s)
        _require_positive_float("experiment.sensitivity_speed_mps", self.sensitivity_speed_mps)
        _require_positive_float("experiment.sensitivity_range_m", self.sensitivity_range_m)
        _require_non_negative_float("experiment.sensitivity_delay_s", self.sensitivity_delay_s)
        if not self.speeds_mps:
            raise ConfigValidationError("experiment.speeds_mps must be non-empty")
        normalized_speeds = tuple(
            _require_positive_float("experiment.speeds_mps[]", s) for s in self.speeds_mps
        )
        object.__setattr__(self, "speeds_mps", normalized_speeds)

        if not self.modes:
            raise ConfigValidationError("experiment.modes must be non-empty")
        normalized_modes = tuple(_require_non_empty_str("experiment.modes[]", m) for m in self.modes)
        invalid_modes = set(normalized_modes) - _VALID_MODES
        if invalid_modes:
            raise ConfigValidationError(
                f"experiment.modes contains invalid mode(s) {sorted(invalid_modes)}; "
                f"allowed: {sorted(_VALID_MODES)}"
            )
        object.__setattr__(self, "modes", normalized_modes)

        if not self.scenarios:
            raise ConfigValidationError("experiment.scenarios must be non-empty")
        normalized_scenarios = tuple(
            _require_non_empty_str("experiment.scenarios[]", sc) for sc in self.scenarios
        )
        object.__setattr__(self, "scenarios", normalized_scenarios)


@dataclass(frozen=True)
class ScenarioConfig:
    """World layout, static corridor, dynamic threat launcher, and 2.5D options."""

    corridor_length_m: float
    corridor_half_width_m: float
    wall_thickness_m: float
    wall_height_m: float
    pillar_half_extent_m: float
    num_pillars: int
    dynamic_sphere_radius_m: float
    warning_distance_m: float
    launch_t_min_s: float
    launch_t_max_s: float
    num_dynamic_threats: int
    num_ground_targets: int
    enable_2_5d_layout: bool
    dynamic_launch_max_bearing_deg: float = 35.0

    def __post_init__(self) -> None:
        _require_positive_float("scenario.corridor_length_m", self.corridor_length_m)
        _require_positive_float("scenario.corridor_half_width_m", self.corridor_half_width_m)
        _require_positive_float("scenario.wall_thickness_m", self.wall_thickness_m)
        _require_positive_float("scenario.wall_height_m", self.wall_height_m)
        _require_positive_float("scenario.pillar_half_extent_m", self.pillar_half_extent_m)
        _require_non_negative_int("scenario.num_pillars", self.num_pillars)
        _require_positive_float("scenario.dynamic_sphere_radius_m", self.dynamic_sphere_radius_m)
        _require_positive_float("scenario.warning_distance_m", self.warning_distance_m)
        max_bearing = _require_positive_float(
            "scenario.dynamic_launch_max_bearing_deg",
            self.dynamic_launch_max_bearing_deg,
        )
        if max_bearing > 180.0:
            raise ConfigValidationError(
                f"scenario.dynamic_launch_max_bearing_deg must be <= 180.0, got {max_bearing}"
            )
        t_min = _require_non_negative_float("scenario.launch_t_min_s", self.launch_t_min_s)
        t_max = _require_positive_float("scenario.launch_t_max_s", self.launch_t_max_s)
        if t_max < t_min:
            raise ConfigValidationError(
                f"scenario.launch_t_max_s ({t_max}) must be >= scenario.launch_t_min_s ({t_min})"
            )
        _require_non_negative_int("scenario.num_dynamic_threats", self.num_dynamic_threats)
        _require_non_negative_int("scenario.num_ground_targets", self.num_ground_targets)
        _require_bool("scenario.enable_2_5d_layout", self.enable_2_5d_layout)


@dataclass(frozen=True)
class LoggingConfig:
    """Logging destinations and verbosity settings."""

    level: str
    log_dir: str
    results_dir: str
    console: bool
    file: bool

    def __post_init__(self) -> None:
        lvl = _require_non_empty_str("logging.level", self.level).upper()
        if lvl not in _VALID_LOG_LEVELS:
            raise ConfigValidationError(
                f"logging.level must be one of {sorted(_VALID_LOG_LEVELS)}, got {self.level!r}"
            )
        object.__setattr__(self, "level", lvl)
        _require_non_empty_str("logging.log_dir", self.log_dir)
        _require_non_empty_str("logging.results_dir", self.results_dir)
        _require_bool("logging.console", self.console)
        _require_bool("logging.file", self.file)


@dataclass(frozen=True)
class EtipConfig:
    """Root typed configuration for all ETIP subsystems."""

    sim: SimConfig
    drone: DroneConfig
    tier1: Tier1Config
    tier2: Tier2Config
    dodge: DodgeConfig
    tier3: Tier3Config
    sense_teb: SenseTebConfig
    yolo: YoloConfig
    experiment: ExperimentConfig
    scenario: ScenarioConfig
    logging: LoggingConfig


_SECTION_CLASSES: dict[str, type[Any]] = {
    "sim": SimConfig,
    "drone": DroneConfig,
    "tier1": Tier1Config,
    "tier2": Tier2Config,
    "dodge": DodgeConfig,
    "tier3": Tier3Config,
    "sense_teb": SenseTebConfig,
    "yolo": YoloConfig,
    "experiment": ExperimentConfig,
    "scenario": ScenarioConfig,
    "logging": LoggingConfig,
}


def _build_section(cls: type[_T], raw: Any, section_name: str) -> _T:
    """Instantiate a frozen config dataclass after checking exact key membership."""
    if not isinstance(raw, Mapping):
        raise ConfigValidationError(
            f"Section '{section_name}' must be a mapping, got {type(raw).__name__}"
        )
    expected_keys = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    actual_keys = set(raw.keys())
    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    if missing or extra:
        parts: list[str] = []
        if missing:
            parts.append(f"missing keys: {missing}")
        if extra:
            parts.append(f"unexpected keys: {extra}")
        raise ConfigValidationError(f"Invalid keys in section '{section_name}': {'; '.join(parts)}")
    return cls(**{k: raw[k] for k in expected_keys})


def validate_config(cfg: EtipConfig) -> None:
    """Validate cross-section invariants on an EtipConfig instance."""
    if not isinstance(cfg, EtipConfig):
        raise ConfigValidationError(f"Expected EtipConfig, got {type(cfg).__name__}")
    for section_field in fields(EtipConfig):
        section_obj = getattr(cfg, section_field.name)
        section_obj.__post_init__()
    if cfg.tier1.inflation_radius_m < cfg.drone.radius_m:
        raise ConfigValidationError(
            f"tier1.inflation_radius_m ({cfg.tier1.inflation_radius_m}) must be >= "
            f"drone.radius_m ({cfg.drone.radius_m})"
        )


def load_config(path: Path | str | None = None) -> EtipConfig:
    """Load and validate an ETIP YAML configuration file into typed dataclasses.

    Args:
        path: Optional path to a YAML configuration file. Defaults to
            ``etip/config/default.yaml``.

    Returns:
        Validated ``EtipConfig`` instance.

    Raises:
        FileNotFoundError: If the configuration path does not exist.
        ConfigValidationError: If YAML parsing or schema/range validation fails.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        try:
            raw_root = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ConfigValidationError(f"Failed to parse YAML in {config_path}: {exc}") from exc

    if not isinstance(raw_root, Mapping):
        raise ConfigValidationError(
            f"Root of {config_path} must be a YAML mapping, got {type(raw_root).__name__}"
        )

    expected_sections = set(_SECTION_CLASSES.keys())
    actual_sections = set(raw_root.keys())
    missing = sorted(expected_sections - actual_sections)
    extra = sorted(actual_sections - expected_sections)
    if missing or extra:
        parts: list[str] = []
        if missing:
            parts.append(f"missing sections: {missing}")
        if extra:
            parts.append(f"unexpected sections: {extra}")
        raise ConfigValidationError(f"Invalid top-level config structure: {'; '.join(parts)}")

    built = {
        name: _build_section(cls, raw_root[name], name)
        for name, cls in _SECTION_CLASSES.items()
    }
    cfg = EtipConfig(**built)
    validate_config(cfg)
    return cfg
