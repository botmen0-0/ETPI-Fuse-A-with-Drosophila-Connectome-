"""Simulation environment, cameras, scenarios, and collision utilities."""

from etip.sim.cameras import CameraIntrinsics, DownwardRgbCamera, ForwardGrayCamera
from etip.sim.collision import (
    CollisionEvent,
    CollisionMonitor,
    check_collision,
    compute_min_clearance,
)
from etip.sim.env import DroneState, EtipSimEnv, TargetCommand
from etip.sim.scenarios import (
    DynamicSphere,
    GroundTargetSpec,
    ScenarioSpec,
    ScenarioWorld,
    StaticBox,
    build_scenario,
    spawn_scenario,
)

__all__ = [
    "CameraIntrinsics",
    "CollisionEvent",
    "CollisionMonitor",
    "DownwardRgbCamera",
    "DroneState",
    "DynamicSphere",
    "EtipSimEnv",
    "ForwardGrayCamera",
    "GroundTargetSpec",
    "ScenarioSpec",
    "ScenarioWorld",
    "StaticBox",
    "TargetCommand",
    "build_scenario",
    "check_collision",
    "compute_min_clearance",
    "spawn_scenario",
]
