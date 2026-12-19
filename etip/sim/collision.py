"""Collision and minimum-clearance evaluation helpers for CF2X trajectories."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pybullet as p

from etip.config.settings import DroneConfig
from etip.utils.logging_config import get_logger

_LOGGER = get_logger("sim.collision")
_QUERY_DISTANCE_M = 100.0


@dataclass(frozen=True)
class CollisionEvent:
    """Record describing a drone-obstacle collision or safety-margin check."""

    occurred: bool
    sim_time_s: float
    distance_m: float
    threshold_m: float
    obstacle_id: int | None


def compute_min_clearance(
    drone_pos_m: np.ndarray,
    obstacle_positions_m: np.ndarray,
    obstacle_radii_m: np.ndarray,
    drone_radius_m: float,
) -> float:
    """Compute minimum surface-to-surface clearance against spherical obstacles in meters."""
    if obstacle_positions_m.size == 0:
        return math.inf
    dists = np.linalg.norm(obstacle_positions_m - drone_pos_m.reshape(1, -1), axis=1)
    clearances = dists - obstacle_radii_m - drone_radius_m
    return float(np.min(clearances))


def check_collision(
    client_id: int,
    drone_body_id: int,
    obstacle_ids: Sequence[int],
    drone_cfg: DroneConfig,
    sim_time_s: float,
) -> CollisionEvent:
    """Check whether the drone center is closer than ``radius + safety_margin`` to any obstacle.

    This is the single canonical collision check shared across all execution modes.
    """
    threshold_m = drone_cfg.collision_threshold_m
    if not obstacle_ids:
        return CollisionEvent(
            occurred=False,
            sim_time_s=sim_time_s,
            distance_m=math.inf,
            threshold_m=threshold_m,
            obstacle_id=None,
        )

    drone_pos_tuple, _ = p.getBasePositionAndOrientation(drone_body_id, physicsClientId=client_id)
    drone_center = np.asarray(drone_pos_tuple, dtype=np.float64)

    min_distance_m = math.inf
    closest_obstacle_id: int | None = None

    for obs_id in obstacle_ids:
        points = p.getClosestPoints(
            bodyA=drone_body_id,
            bodyB=obs_id,
            distance=_QUERY_DISTANCE_M,
            physicsClientId=client_id,
        )
        for pt in points:
            contact_dist = float(pt[8])
            if contact_dist <= 0.0:
                dist_m = 0.0
            else:
                surface_pt = np.asarray(pt[6], dtype=np.float64)
                dist_m = float(np.linalg.norm(drone_center - surface_pt))
            if dist_m < min_distance_m:
                min_distance_m = dist_m
                closest_obstacle_id = int(obs_id)

    occurred = min_distance_m < threshold_m
    return CollisionEvent(
        occurred=occurred,
        sim_time_s=sim_time_s,
        distance_m=min_distance_m,
        threshold_m=threshold_m,
        obstacle_id=closest_obstacle_id,
    )


class CollisionMonitor:
    """Tracks episode minimum center-to-surface distance and logs the first collision."""

    def __init__(self, drone_cfg: DroneConfig) -> None:
        self._drone_cfg = drone_cfg
        self._first_collision: CollisionEvent | None = None
        self._min_distance_m: float = math.inf

    @property
    def first_collision(self) -> CollisionEvent | None:
        """Return the first recorded collision event, or None if collision-free."""
        return self._first_collision

    @property
    def collided(self) -> bool:
        """Return True if at least one collision occurred during the episode."""
        return self._first_collision is not None

    @property
    def min_distance_m(self) -> float:
        """Return minimum center-to-obstacle-surface distance observed in meters."""
        return self._min_distance_m

    def reset(self) -> None:
        """Clear collision state before a new episode."""
        self._first_collision = None
        self._min_distance_m = math.inf

    def update(
        self,
        client_id: int,
        drone_body_id: int,
        obstacle_ids: Sequence[int],
        sim_time_s: float,
    ) -> CollisionEvent:
        """Evaluate ``check_collision`` and record/log the first collision if one occurs."""
        event = check_collision(
            client_id=client_id,
            drone_body_id=drone_body_id,
            obstacle_ids=obstacle_ids,
            drone_cfg=self._drone_cfg,
            sim_time_s=sim_time_s,
        )
        if event.distance_m < self._min_distance_m:
            self._min_distance_m = event.distance_m
        if event.occurred and self._first_collision is None:
            self._first_collision = event
            _LOGGER.warning(
                "First collision detected at t=%.4fs | obstacle_id=%s distance=%.4fm threshold=%.4fm",
                event.sim_time_s,
                event.obstacle_id,
                event.distance_m,
                event.threshold_m,
            )
        return event
