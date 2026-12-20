"""Deterministic navigation scenario definitions, spawning, and threat launcher."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pybullet as p
import ultralytics

from etip.config.settings import EtipConfig
from etip.utils.logging_config import get_logger
from etip.utils.seeding import derive_trial_rngs

_LOGGER = get_logger("sim.scenarios")

_SIM_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_GROUND_QUAD_OBJ = _SIM_ASSETS_DIR / "ground_quad.obj"
_SPHERE_TEXTURE_PATH = _SIM_ASSETS_DIR / "sphere_high_contrast.png"
_ULTRALYTICS_ASSETS_DIR = Path(ultralytics.__file__).resolve().parent / "assets"
_GROUND_TARGET_TEXTURES = ("bus.jpg", "zidane.jpg")
_INACTIVE_PARK_POS = (0.0, 0.0, -20.0)


@dataclass(frozen=True)
class StaticBox:
    """Axis-aligned static obstacle box in world coordinates."""

    center_m: np.ndarray
    half_extents_m: np.ndarray
    rgba: tuple[float, float, float, float] = (0.55, 0.40, 0.28, 1.0)
    obstacle_kind: str = "pillar"

    @property
    def is_full_height(self) -> bool:
        """Return True for full-height walls/pillars that belong in the 2D (x, y) map."""
        return self.obstacle_kind in {"wall", "pillar"}

    @property
    def footprint_xy(self) -> tuple[float, float, float, float]:
        """Return 2D bounding footprint ``(x_min, y_min, x_max, y_max)`` in meters."""
        cx, cy = float(self.center_m[0]), float(self.center_m[1])
        hx, hy = float(self.half_extents_m[0]), float(self.half_extents_m[1])
        return (cx - hx, cy - hy, cx + hx, cy + hy)

    def intersects_altitude(self, altitude_m: float, clearance_half_z_m: float = 0.20) -> bool:
        """Return True if the box vertical span overlaps ``altitude_m +- clearance_half_z_m``."""
        cz = float(self.center_m[2])
        hz = float(self.half_extents_m[2])
        return (cz - hz) <= (altitude_m + clearance_half_z_m) and (cz + hz) >= (
            altitude_m - clearance_half_z_m
        )


@dataclass(frozen=True)
class DynamicSphere:
    """Moving spherical obstacle with deterministic launch position and velocity."""

    start_pos_m: np.ndarray
    aim_pos_m: np.ndarray
    velocity_mps: np.ndarray
    radius_m: float
    launch_time_s: float


@dataclass(frozen=True)
class GroundTargetSpec:
    """Visual-only textured ground target detectable by COCO-pretrained YOLOv8n."""

    center_xy_m: tuple[float, float]
    yaw_rad: float
    texture_path: Path


@dataclass(frozen=True)
class ScenarioSpec:
    """Complete deterministic world specification for ``(scenario_type, speed_mps, seed)``."""

    scenario_type: str
    speed_mps: float
    seed: int
    start_pos_m: np.ndarray
    goal_pos_m: np.ndarray
    bounds_xy_m: tuple[float, float, float, float]
    static_boxes: tuple[StaticBox, ...]
    static_footprints_xy: tuple[tuple[float, float, float, float], ...]
    dynamic_spheres: tuple[DynamicSphere, ...]
    ground_targets: tuple[GroundTargetSpec, ...]
    enable_2_5d_layout: bool
    vertical_boxes: tuple[StaticBox, ...] = ()
    full_height_footprints_xy: tuple[tuple[float, float, float, float], ...] = ()


def _sample_path_at_time(
    waypoints_xy: np.ndarray,
    nominal_speed_mps: float,
    time_s: float,
    altitude_m: float,
) -> np.ndarray:
    """Interpolate the drone's expected 3D position along ``waypoints_xy`` at ``time_s``."""
    if waypoints_xy.shape[0] == 1 or time_s <= 0.0:
        return np.array([waypoints_xy[0, 0], waypoints_xy[0, 1], altitude_m], dtype=np.float64)

    diffs = np.diff(waypoints_xy, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    target_dist = nominal_speed_mps * time_s

    traveled = 0.0
    for idx, seg_len in enumerate(seg_lengths):
        if seg_len <= 1e-9:
            continue
        if traveled + seg_len >= target_dist:
            alpha = (target_dist - traveled) / seg_len
            xy = waypoints_xy[idx] + alpha * diffs[idx]
            return np.array([float(xy[0]), float(xy[1]), altitude_m], dtype=np.float64)
        traveled += float(seg_len)

    end_xy = waypoints_xy[-1]
    return np.array([float(end_xy[0]), float(end_xy[1]), altitude_m], dtype=np.float64)


def _build_corridor_boxes(
    cfg: EtipConfig,
    scenario_type: str,
    enable_2_5d_layout: bool,
) -> list[StaticBox]:
    """Construct corridor walls, staggered pillars, and optional 2.5D vertical obstacles."""
    sc = cfg.scenario
    alt = cfg.sim.flight_altitude_m
    half_wall_len = 0.5 * (sc.corridor_length_m + 3.0)
    wall_center_x = 0.5 * sc.corridor_length_m
    wall_half_z = 0.5 * sc.wall_height_m

    boxes: list[StaticBox] = []
    for side in (-1.0, 1.0):
        boxes.append(
            StaticBox(
                center_m=np.array(
                    [wall_center_x, side * sc.corridor_half_width_m, wall_half_z],
                    dtype=np.float64,
                ),
                half_extents_m=np.array(
                    [half_wall_len, 0.5 * sc.wall_thickness_m, wall_half_z],
                    dtype=np.float64,
                ),
                rgba=(0.32, 0.36, 0.42, 1.0),
                obstacle_kind="wall",
            )
        )

    if sc.num_pillars > 0:
        x_positions = np.linspace(2.5, sc.corridor_length_m - 2.0, sc.num_pillars)
        lateral_offset = 0.35 if scenario_type == "cluttered_slalom" else 0.90
        for idx, x_pos in enumerate(x_positions):
            side = -1.0 if idx % 2 == 0 else 1.0
            boxes.append(
                StaticBox(
                    center_m=np.array([float(x_pos), side * lateral_offset, wall_half_z], dtype=np.float64),
                    half_extents_m=np.array(
                        [sc.pillar_half_extent_m, sc.pillar_half_extent_m, wall_half_z],
                        dtype=np.float64,
                    ),
                    rgba=(0.65, 0.42, 0.28, 1.0),
                    obstacle_kind="pillar",
                )
            )

    if enable_2_5d_layout:
        # 2.5D vertical-obstacle layout: wall-to-wall overhead beam, floor block, low ceiling.
        span_half_y = sc.corridor_half_width_m - 0.5 * sc.wall_thickness_m
        boxes.append(
            StaticBox(
                center_m=np.array([4.0, 0.0, alt + 0.55], dtype=np.float64),
                half_extents_m=np.array([0.25, span_half_y, 0.35], dtype=np.float64),
                rgba=(0.25, 0.55, 0.75, 1.0),
                obstacle_kind="beam",
            )
        )
        boxes.append(
            StaticBox(
                center_m=np.array([6.5, 0.0, 0.35], dtype=np.float64),
                half_extents_m=np.array([0.30, span_half_y, 0.35], dtype=np.float64),
                rgba=(0.55, 0.60, 0.25, 1.0),
                obstacle_kind="floor_block",
            )
        )
        boxes.append(
            StaticBox(
                center_m=np.array([9.0, 0.0, alt + 0.45], dtype=np.float64),
                half_extents_m=np.array([0.50, span_half_y, 0.30], dtype=np.float64),
                rgba=(0.25, 0.55, 0.75, 1.0),
                obstacle_kind="low_ceiling",
            )
        )

    return boxes


def _build_dynamic_threats(
    cfg: EtipConfig,
    speed_mps: float,
    launch_rng: np.random.Generator,
    planned_waypoints_xy: np.ndarray,
    nominal_drone_speed_mps: float,
) -> list[DynamicSphere]:
    """Generate deterministic collision-course spherical threats from a seeded RNG stream."""
    sc = cfg.scenario
    alt = cfg.sim.flight_altitude_m
    threats: list[DynamicSphere] = []

    # At 10 m/s with 3 m of warning there are only about 0.3 s, so a lower
    # avoidance rate there is a valid boundary result.
    tau_s = sc.warning_distance_m / float(speed_mps)

    for idx in range(sc.num_dynamic_threats):
        window_span = (sc.launch_t_max_s - sc.launch_t_min_s) / max(1, sc.num_dynamic_threats)
        t_lo = sc.launch_t_min_s + idx * window_span
        t_hi = t_lo + window_span
        launch_time_s = float(launch_rng.uniform(t_lo, t_hi))
        arrival_time_s = launch_time_s + tau_s

        aim_pos = _sample_path_at_time(
            waypoints_xy=planned_waypoints_xy,
            nominal_speed_mps=nominal_drone_speed_mps,
            time_s=arrival_time_s,
            altitude_m=alt,
        )

        # Sample launch azimuth within configured cone so incoming threats enter the forward FOV.
        max_bearing_rad = math.radians(sc.dynamic_launch_max_bearing_deg)
        bearing_rad = float(launch_rng.uniform(-max_bearing_rad, max_bearing_rad))
        offset = np.array(
            [
                sc.warning_distance_m * math.cos(bearing_rad),
                sc.warning_distance_m * math.sin(bearing_rad),
                0.0,
            ],
            dtype=np.float64,
        )
        start_pos = aim_pos + offset
        max_y = sc.corridor_half_width_m - sc.wall_thickness_m - sc.dynamic_sphere_radius_m
        start_pos[1] = float(np.clip(start_pos[1], -max_y, max_y))

        delta = aim_pos - start_pos
        dist = float(np.linalg.norm(delta))
        if dist <= 1e-6:
            velocity = np.array([-float(speed_mps), 0.0, 0.0], dtype=np.float64)
        else:
            velocity = (delta / dist) * float(speed_mps)

        sphere = DynamicSphere(
            start_pos_m=start_pos,
            aim_pos_m=aim_pos,
            velocity_mps=velocity,
            radius_m=sc.dynamic_sphere_radius_m,
            launch_time_s=launch_time_s,
        )
        threats.append(sphere)
        _LOGGER.info(
            "Planned dynamic threat #%d: launch_t=%.3fs start=%s aim=%s vel=%s (speed=%.2fm/s)",
            idx,
            sphere.launch_time_s,
            np.round(sphere.start_pos_m, 3).tolist(),
            np.round(sphere.aim_pos_m, 3).tolist(),
            np.round(sphere.velocity_mps, 3).tolist(),
            speed_mps,
        )
    return threats


def _build_ground_targets(
    cfg: EtipConfig,
    trial_rng: np.random.Generator,
) -> list[GroundTargetSpec]:
    """Place visual-only upright COCO-detectable target panels outside the flight lane."""
    sc = cfg.scenario
    if sc.num_ground_targets <= 0:
        return []

    x_centers = np.linspace(2.5, sc.corridor_length_m - 1.5, sc.num_ground_targets)
    lateral_base = max(1.05, sc.corridor_half_width_m - 0.5 * sc.wall_thickness_m - 0.54)
    targets: list[GroundTargetSpec] = []
    for idx, base_x in enumerate(_x for _x in x_centers):
        tex_name = _GROUND_TARGET_TEXTURES[idx % len(_GROUND_TARGET_TEXTURES)]
        tex_path = _ULTRALYTICS_ASSETS_DIR / tex_name
        if not tex_path.is_file():
            raise FileNotFoundError(f"Expected ground target texture missing: {tex_path}")
        side = 1.0 if idx % 2 == 0 else -1.0
        y_pos = side * lateral_base + float(trial_rng.uniform(-0.08, 0.08))
        yaw_rad = float(trial_rng.uniform(-0.20, 0.20))
        targets.append(
            GroundTargetSpec(
                center_xy_m=(float(base_x), float(y_pos)),
                yaw_rad=yaw_rad,
                texture_path=tex_path,
            )
        )
    return targets


def build_scenario(
    scenario_type: str,
    speed_mps: float,
    seed: int,
    cfg: EtipConfig,
    planned_waypoints_xy: np.ndarray | None = None,
    nominal_drone_speed_mps: float | None = None,
) -> ScenarioSpec:
    """Construct a fully reproducible ``ScenarioSpec`` from ``(scenario_type, speed, seed)``."""
    sc = cfg.scenario
    alt = cfg.sim.flight_altitude_m
    start_pos = np.array([0.0, 0.0, alt], dtype=np.float64)
    goal_pos = np.array([sc.corridor_length_m, 0.0, alt], dtype=np.float64)
    bounds_xy = (
        -1.5,
        -sc.corridor_half_width_m - sc.wall_thickness_m,
        sc.corridor_length_m + 1.5,
        sc.corridor_half_width_m + sc.wall_thickness_m,
    )

    streams = derive_trial_rngs(cfg.experiment.master_seed, seed, speed_mps)
    sz_enabled = cfg.tier2.sz_enabled
    enable_2_5d = bool(
        scenario_type == "vertical_corridor" or sc.enable_2_5d_layout or sz_enabled
    )

    static_boxes = _build_corridor_boxes(
        cfg=cfg,
        scenario_type=scenario_type,
        enable_2_5d_layout=enable_2_5d,
    )
    full_height_footprints = tuple(
        box.footprint_xy
        for box in static_boxes
        if box.is_full_height
    )
    vertical_boxes = tuple(box for box in static_boxes if not box.is_full_height)
    if sz_enabled:
        # 2.5D obstacle split: only full-height walls/pillars enter (x, y); beams,
        # low ceilings, and floor blocks are deferred exclusively to z(s).
        footprints = full_height_footprints
    else:
        footprints = tuple(
            box.footprint_xy
            for box in static_boxes
            if box.intersects_altitude(alt)
        )

    if planned_waypoints_xy is None:
        waypoints = np.vstack([start_pos[0:2], goal_pos[0:2]])
    else:
        waypoints = np.asarray(planned_waypoints_xy, dtype=np.float64).reshape(-1, 2)

    drone_speed = (
        float(nominal_drone_speed_mps)
        if nominal_drone_speed_mps is not None
        else min(1.5, cfg.drone.max_speed_mps)
    )

    if scenario_type == "dynamic_crossing":
        threats = _build_dynamic_threats(
            cfg=cfg,
            speed_mps=speed_mps,
            launch_rng=streams.launch_positions,
            planned_waypoints_xy=waypoints,
            nominal_drone_speed_mps=drone_speed,
        )
    else:
        threats = []

    ground_targets = _build_ground_targets(cfg=cfg, trial_rng=streams.trial)

    return ScenarioSpec(
        scenario_type=scenario_type,
        speed_mps=float(speed_mps),
        seed=int(seed),
        start_pos_m=start_pos,
        goal_pos_m=goal_pos,
        bounds_xy_m=bounds_xy,
        static_boxes=tuple(static_boxes),
        static_footprints_xy=footprints,
        dynamic_spheres=tuple(threats),
        ground_targets=tuple(ground_targets),
        enable_2_5d_layout=enable_2_5d,
        vertical_boxes=vertical_boxes,
        full_height_footprints_xy=full_height_footprints,
    )


class ScenarioWorld:
    """Active PyBullet bodies spawned from a ``ScenarioSpec`` and dynamic threat updater."""

    def __init__(
        self,
        client_id: int,
        spec: ScenarioSpec,
        static_body_ids: tuple[int, ...],
        dynamic_body_ids: tuple[int, ...],
        ground_target_ids: tuple[int, ...],
    ) -> None:
        self._client_id = client_id
        self.spec = spec
        self.static_body_ids = static_body_ids
        self.dynamic_body_ids = dynamic_body_ids
        self.ground_target_ids = ground_target_ids
        self._launched: list[bool] = [False] * len(spec.dynamic_spheres)

    def active_obstacle_ids(self, sim_time_s: float) -> tuple[int, ...]:
        """Return PyBullet IDs of all static obstacles and currently launched dynamic threats."""
        active_dyn = [
            body_id
            for body_id, sphere in zip(self.dynamic_body_ids, self.spec.dynamic_spheres)
            if sim_time_s >= sphere.launch_time_s
        ]
        return self.static_body_ids + tuple(active_dyn)

    def step(self, sim_time_s: float) -> None:
        """Advance kinematic positions of active dynamic spheres at ``sim_time_s``."""
        for idx, (body_id, sphere) in enumerate(
            zip(self.dynamic_body_ids, self.spec.dynamic_spheres)
        ):
            if sim_time_s < sphere.launch_time_s:
                continue
            if not self._launched[idx]:
                self._launched[idx] = True
                _LOGGER.info(
                    "Dynamic threat #%d launched at t=%.4fs from %s with velocity %s",
                    idx,
                    sim_time_s,
                    np.round(sphere.start_pos_m, 3).tolist(),
                    np.round(sphere.velocity_mps, 3).tolist(),
                )
            dt = sim_time_s - sphere.launch_time_s
            pos = sphere.start_pos_m + sphere.velocity_mps * dt
            p.resetBasePositionAndOrientation(
                body_id,
                pos.tolist(),
                (0.0, 0.0, 0.0, 1.0),
                physicsClientId=self._client_id,
            )

    def true_dynamic_obstacles(
        self, sim_time_s: float
    ) -> tuple[tuple[np.ndarray, np.ndarray, float], ...]:
        """Return 3D ground-truth ``(pos_3d, vel_3d, radius)`` for launched spheres."""
        obstacles: list[tuple[np.ndarray, np.ndarray, float]] = []
        for sphere in self.spec.dynamic_spheres:
            if sim_time_s < sphere.launch_time_s:
                continue
            dt = sim_time_s - sphere.launch_time_s
            pos_3d = sphere.start_pos_m + sphere.velocity_mps * dt
            obstacles.append(
                (
                    np.array(pos_3d[0:3], dtype=np.float64),
                    np.array(sphere.velocity_mps[0:3], dtype=np.float64),
                    float(sphere.radius_m),
                )
            )
        return tuple(obstacles)

    def true_dynamic_obstacles_3d(
        self, sim_time_s: float
    ) -> tuple[tuple[np.ndarray, np.ndarray, float], ...]:
        """Backward-compatible alias for ``true_dynamic_obstacles`` returning 3D vectors."""
        return self.true_dynamic_obstacles(sim_time_s)


def _ensure_sphere_texture() -> Path:
    """Create a deterministic high-contrast dark/white striped texture for dynamic spheres."""
    if not _SPHERE_TEXTURE_PATH.is_file():
        _SIM_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        tex = np.full((128, 256, 3), 12, dtype=np.uint8)
        for col_start in range(0, 256, 64):
            tex[:, col_start : col_start + 24] = 250
        cv2.imwrite(str(_SPHERE_TEXTURE_PATH), tex)
    return _SPHERE_TEXTURE_PATH


def spawn_scenario(client_id: int, spec: ScenarioSpec) -> ScenarioWorld:
    """Instantiate static boxes, dynamic threat spheres, and textured ground targets in PyBullet."""
    if not _GROUND_QUAD_OBJ.is_file():
        raise FileNotFoundError(f"Ground target mesh missing: {_GROUND_QUAD_OBJ}")

    static_ids: list[int] = []
    for box in spec.static_boxes:
        col_id = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=box.half_extents_m.tolist(),
            physicsClientId=client_id,
        )
        vis_id = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=box.half_extents_m.tolist(),
            rgbaColor=list(box.rgba),
            physicsClientId=client_id,
        )
        body_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col_id,
            baseVisualShapeIndex=vis_id,
            basePosition=box.center_m.tolist(),
            physicsClientId=client_id,
        )
        static_ids.append(int(body_id))

    dynamic_ids: list[int] = []
    sphere_tex_id: int | None = None
    if spec.dynamic_spheres:
        sphere_tex_id = int(
            p.loadTexture(str(_ensure_sphere_texture()), physicsClientId=client_id)
        )
    for sphere in spec.dynamic_spheres:
        col_id = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=sphere.radius_m,
            physicsClientId=client_id,
        )
        vis_id = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=sphere.radius_m,
            rgbaColor=[1.0, 1.0, 1.0, 1.0],
            physicsClientId=client_id,
        )
        # Park unlaunched threats safely below the floor until sphere.launch_time_s.
        body_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col_id,
            baseVisualShapeIndex=vis_id,
            basePosition=list(_INACTIVE_PARK_POS),
            physicsClientId=client_id,
        )
        if sphere_tex_id is not None:
            p.changeVisualShape(
                body_id,
                -1,
                rgbaColor=[1.0, 1.0, 1.0, 1.0],
                textureUniqueId=sphere_tex_id,
                physicsClientId=client_id,
            )
        dynamic_ids.append(int(body_id))

    texture_cache: dict[Path, int] = {}
    target_ids: list[int] = []
    for target in spec.ground_targets:
        vis_id = p.createVisualShape(
            p.GEOM_MESH,
            fileName=str(_GROUND_QUAD_OBJ),
            rgbaColor=[1.0, 1.0, 1.0, 1.0],
            physicsClientId=client_id,
        )
        # Rotate 90 deg upright (-pi/2 pitch) standing on the floor and facing -X.
        quat = p.getQuaternionFromEuler([0.0, -math.pi / 2.0, target.yaw_rad])
        body_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=vis_id,
            basePosition=[target.center_xy_m[0], target.center_xy_m[1], 0.36],
            baseOrientation=quat,
            physicsClientId=client_id,
        )
        tex_id = texture_cache.get(target.texture_path)
        if tex_id is None:
            tex_id = int(p.loadTexture(str(target.texture_path), physicsClientId=client_id))
            texture_cache[target.texture_path] = tex_id
        p.changeVisualShape(body_id, -1, textureUniqueId=tex_id, physicsClientId=client_id)
        target_ids.append(int(body_id))

    return ScenarioWorld(
        client_id=client_id,
        spec=spec,
        static_body_ids=tuple(static_ids),
        dynamic_body_ids=tuple(dynamic_ids),
        ground_target_ids=tuple(target_ids),
    )
