"""Single-threaded PyBullet testbed for the Phase 1 drone scenarios."""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pybullet as p

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from configs.default import (  # noqa: E402
    COLLISION_THRESHOLD,
    CORRIDOR_HALF_LENGTH,
    CORRIDOR_HALF_WIDTH,
    CTRL_FREQ,
    DEFAULT_RANDOM_SEED,
    DOWNWARD_CAMERA_HEIGHT,
    DOWNWARD_CAMERA_WIDTH,
    DRONE_MODEL,
    DRONE_RADIUS,
    DYNAMIC_OBSTACLE_SPEEDS,
    FLIGHT_ALTITUDE,
    FORWARD_CAMERA_HEIGHT,
    FORWARD_CAMERA_WIDTH,
    FORWARD_CAMERA_MIN_SIZE,
    FORWARD_CAMERA_MAX_SIZE,
    PHYSICS,
    PYB_FREQ,
    SAFETY_MARGIN,
    validate_forward_camera_size,
)
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary  # noqa: E402


@dataclass(frozen=True)
class DynamicThreat:
    body_id: int
    start_position: np.ndarray
    velocity: np.ndarray


class SimulationTestbed:
    """Owns one CtrlAviary instance, its scene, and its camera captures."""

    def __init__(
        self,
        scenario: str,
        speed: float = 5.0,
        seed: int = DEFAULT_RANDOM_SEED,
        gui: bool = False,
        forward_width: int = FORWARD_CAMERA_WIDTH,
        forward_height: int = FORWARD_CAMERA_HEIGHT,
    ) -> None:
        if scenario not in ("static", "dynamic"):
            raise ValueError("scenario must be 'static' or 'dynamic'")
        if speed not in DYNAMIC_OBSTACLE_SPEEDS:
            raise ValueError(f"speed must be one of {DYNAMIC_OBSTACLE_SPEEDS}")
        validate_forward_camera_size(forward_width, forward_height)

        self.scenario = scenario
        self.speed = speed
        self.seed = seed
        self.gui = gui
        self.forward_width = forward_width
        self.forward_height = forward_height
        self.rng = np.random.default_rng(seed)
        self.forward_camera = None
        self.downward_camera = None
        self.obstacle_ids: list[int] = []
        self.ground_target_ids: list[int] = []
        self.dynamic_threat: DynamicThreat | None = None
        self.step_count = 0
        self.closed = False

        self.aviary = CtrlAviary(
            drone_model=DRONE_MODEL,
            num_drones=1,
            physics=PHYSICS,
            pyb_freq=PYB_FREQ,
            ctrl_freq=CTRL_FREQ,
            initial_xyzs=np.array([[0.0, 0.0, FLIGHT_ALTITUDE]]),
            gui=gui,
            user_debug_gui=False,
        )
        self.aviary.reset(seed=seed)
        self.client = self.aviary.getPyBulletClient()
        self.drone_id = int(self.aviary.getDroneIds()[0])

        self.build_static_corridor()
        self.build_ground_targets()
        if scenario == "dynamic":
            self.launch_dynamic_threat(speed)

    def _create_box(
        self,
        center: tuple[float, float, float],
        half_extents: tuple[float, float, float],
        color: tuple[float, float, float, float],
    ) -> int:
        collision_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            physicsClientId=self.client,
        )
        visual_shape = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=color,
            physicsClientId=self.client,
        )
        return p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=center,
            physicsClientId=self.client,
        )

    def build_static_corridor(self) -> list[int]:
        """Build corridor walls and staggered pillars at flight altitude."""
        built: list[int] = []
        wall_z = FLIGHT_ALTITUDE
        for side in (-1.0, 1.0):
            built.append(
                self._create_box(
                    (0.0, side * CORRIDOR_HALF_WIDTH, wall_z),
                    (CORRIDOR_HALF_LENGTH, 0.12, 1.0),
                    (0.32, 0.36, 0.42, 1.0),
                )
            )

        for index, x_position in enumerate((2.5, 5.0, 7.5, 10.0)):
            side = -1.0 if index % 2 == 0 else 1.0
            built.append(
                self._create_box(
                    (x_position, side * 0.95, wall_z),
                    (0.3, 0.3, 1.0),
                    (0.65, 0.42, 0.28, 1.0),
                )
            )

        self.obstacle_ids.extend(built)
        return built

    def build_ground_targets(self) -> list[int]:
        """Place visual-only colored markers beneath the flight corridor."""
        built: list[int] = []
        colors = (
            (0.9, 0.12, 0.12, 1.0),
            (0.12, 0.8, 0.2, 1.0),
            (0.12, 0.3, 0.95, 1.0),
        )
        for x_position, color in zip((-3.0, 0.0, 3.0), colors):
            visual_shape = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=0.3,
                length=0.025,
                rgbaColor=color,
                physicsClientId=self.client,
            )
            body_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=visual_shape,
                basePosition=(x_position, 0.0, 0.015),
                physicsClientId=self.client,
            )
            built.append(body_id)
        self.ground_target_ids.extend(built)
        return built

    def launch_dynamic_threat(self, speed: float) -> int:
        """Launch a seeded, constant-speed kinematic sphere toward the drone."""
        if speed not in DYNAMIC_OBSTACLE_SPEEDS:
            raise ValueError(f"speed must be one of {DYNAMIC_OBSTACLE_SPEEDS}")

        start = np.array(
            [
                self.rng.uniform(4.0, 6.0),
                self.rng.uniform(-0.65, 0.65),
                FLIGHT_ALTITUDE + self.rng.uniform(-0.15, 0.15),
            ],
            dtype=float,
        )
        velocity = np.array([-speed, 0.0, 0.0], dtype=float)
        collision_shape = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=0.12,
            physicsClientId=self.client,
        )
        visual_shape = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.12,
            rgbaColor=(1.0, 0.28, 0.04, 1.0),
            physicsClientId=self.client,
        )
        body_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=start.tolist(),
            physicsClientId=self.client,
        )
        self.dynamic_threat = DynamicThreat(body_id, start, velocity)
        self.obstacle_ids.append(body_id)
        return body_id

    def _advance_dynamic_threat(self) -> None:
        if self.dynamic_threat is None:
            return
        elapsed = self.step_count / CTRL_FREQ
        position = self.dynamic_threat.start_position + self.dynamic_threat.velocity * elapsed
        p.resetBasePositionAndOrientation(
            self.dynamic_threat.body_id,
            position.tolist(),
            (0.0, 0.0, 0.0, 1.0),
            physicsClientId=self.client,
        )

    def step(self) -> np.ndarray:
        """Advance one control tick using a hover-RPM command."""
        if self.closed:
            raise RuntimeError("Cannot step a closed testbed")
        action = np.full((1, 4), self.aviary.HOVER_RPM, dtype=np.float64)
        observation, _, _, _, _ = self.aviary.step(action)
        self.step_count += 1
        self._advance_dynamic_threat()
        return observation

    def _camera_rgb(self, width: int, height: int, downward: bool) -> np.ndarray:
        position, orientation = p.getBasePositionAndOrientation(
            self.drone_id,
            physicsClientId=self.client,
        )
        position_array = np.asarray(position, dtype=float)
        yaw = p.getEulerFromQuaternion(orientation)[2]
        forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])

        if downward:
            eye = position_array + np.array([0.0, 0.0, 0.05])
            target = np.array([position_array[0], position_array[1], 0.0])
            up = forward.tolist()
            fov = 70.0
        else:
            eye = position_array + np.array([0.0, 0.0, 0.04])
            target = eye + 4.0 * forward
            up = [0.0, 0.0, 1.0]
            fov = 90.0

        view_matrix = p.computeViewMatrix(
            cameraEyePosition=eye.tolist(),
            cameraTargetPosition=target.tolist(),
            cameraUpVector=up,
        )
        projection_matrix = p.computeProjectionMatrixFOV(
            fov=fov,
            aspect=float(width) / height,
            nearVal=0.05,
            farVal=50.0,
        )
        _, _, rgba, _, _ = p.getCameraImage(
            width=width,
            height=height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.client,
        )
        return np.asarray(rgba, dtype=np.uint8).reshape((height, width, 4))[:, :, :3].copy()

    def capture_forward_frame(self) -> np.ndarray:
        """Capture the forward camera as an 8-bit grayscale image."""
        rgb = self._camera_rgb(self.forward_width, self.forward_height, downward=False)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    def capture_downward_frame(self) -> np.ndarray:
        """Capture the downward camera as an 8-bit RGB image."""
        return self._camera_rgb(DOWNWARD_CAMERA_WIDTH, DOWNWARD_CAMERA_HEIGHT, downward=True)

    def check_collision(
        self,
        drone_radius: float = DRONE_RADIUS,
        safety_margin: float = SAFETY_MARGIN,
    ) -> tuple[bool, float, int | None]:
        """Return whether any obstacle is within the requested surface clearance."""
        threshold = drone_radius + safety_margin
        min_dist = math.inf
        obstacle_id = None
        for candidate_id in self.obstacle_ids:
            points = p.getClosestPoints(
                bodyA=self.drone_id,
                bodyB=candidate_id,
                distance=1_000.0,
                physicsClientId=self.client,
            )
            for point in points:
                distance = float(point[8])
                if distance < min_dist:
                    min_dist = distance
                    obstacle_id = candidate_id
        return min_dist <= threshold, min_dist, obstacle_id

    def verify_collision_detection(self) -> tuple[bool, float, int | None]:
        """Place a small probe inside the safety clearance and assert detection."""
        drone_position = np.asarray(self.aviary.pos[0], dtype=float)
        probe_position = drone_position + np.array([COLLISION_THRESHOLD * 0.7, 0.0, 0.0])
        collision_shape = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=0.01,
            physicsClientId=self.client,
        )
        visual_shape = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.01,
            rgbaColor=(1.0, 0.0, 1.0, 1.0),
            physicsClientId=self.client,
        )
        probe_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=probe_position.tolist(),
            physicsClientId=self.client,
        )
        self.obstacle_ids.append(probe_id)
        try:
            result = self.check_collision()
            collided, min_dist, detected_id = result
            if not collided or detected_id != probe_id:
                raise AssertionError(
                    "Collision probe was not detected within "
                    f"{COLLISION_THRESHOLD:.3f} m (min_dist={min_dist:.4f}, id={detected_id})"
                )
            return result
        finally:
            self.obstacle_ids.remove(probe_id)
            p.removeBody(probe_id, physicsClientId=self.client)

    def close(self) -> None:
        if not self.closed:
            if p.isConnected(physicsClientId=self.client):
                self.aviary.close()
            self.closed = True


def _show_preview(forward: np.ndarray, downward: np.ndarray) -> bool:
    cv2.imshow("Forward looming camera", forward)
    cv2.imshow("Downward surveillance camera", cv2.cvtColor(downward, cv2.COLOR_RGB2BGR))
    return (cv2.waitKey(1) & 0xFF) == ord("q")


def run_scenario(
    scenario: str,
    speed: float,
    seed: int,
    gui: bool,
    preview: bool,
    steps: int | None,
    verify_collision: bool,
    forward_width: int,
    forward_height: int,
) -> None:
    testbed = SimulationTestbed(
        scenario=scenario,
        speed=speed,
        seed=seed,
        gui=gui,
        forward_width=forward_width,
        forward_height=forward_height,
    )
    client = testbed.client
    try:
        forward = testbed.capture_forward_frame()
        downward = testbed.capture_downward_frame()
        if forward.shape != (forward_height, forward_width) or forward.dtype != np.uint8:
            raise AssertionError(f"Unexpected forward frame: {forward.shape} {forward.dtype}")
        if downward.shape != (DOWNWARD_CAMERA_HEIGHT, DOWNWARD_CAMERA_WIDTH, 3):
            raise AssertionError(f"Unexpected downward frame shape: {downward.shape}")
        if downward.dtype != np.uint8:
            raise AssertionError(f"Unexpected downward frame dtype: {downward.dtype}")
        print(
            f"{scenario}: forward={forward.shape}/{forward.dtype}, "
            f"downward={downward.shape}/{downward.dtype}"
        )

        collided, min_dist, obstacle_id = testbed.check_collision()
        print(f"{scenario}: initial collision={collided}, min_dist={min_dist:.4f}, obstacle_id={obstacle_id}")
        closest_distance = min_dist
        closest_obstacle_id = obstacle_id
        collision_during_run = collided

        step_limit = steps if steps is not None else (None if gui else 60)
        completed_steps = 0
        while (step_limit is None or completed_steps < step_limit) and p.isConnected(
            physicsClientId=client
        ):
            testbed.step()
            completed_steps += 1
            step_collision, step_distance, step_obstacle_id = testbed.check_collision()
            collision_during_run = collision_during_run or step_collision
            if step_distance < closest_distance:
                closest_distance = step_distance
                closest_obstacle_id = step_obstacle_id
            if gui:
                if preview:
                    forward = testbed.capture_forward_frame()
                    downward = testbed.capture_downward_frame()
                    if _show_preview(forward, downward):
                        break
                time.sleep(1.0 / CTRL_FREQ)

        if not p.isConnected(physicsClientId=client):
            print(f"{scenario}: PyBullet GUI closed after {completed_steps} steps")
            return

        collided, min_dist, obstacle_id = testbed.check_collision()
        print(
            f"{scenario}: after {completed_steps} steps collision={collided}, "
            f"burst_collision={collision_during_run}, closest_dist={closest_distance:.4f}, "
            f"closest_obstacle_id={closest_obstacle_id}, final_dist={min_dist:.4f}, "
            f"final_obstacle_id={obstacle_id}"
        )
        if verify_collision:
            collided, min_dist, obstacle_id = testbed.verify_collision_detection()
            print(
                f"{scenario}: threshold probe collision={collided}, "
                f"min_dist={min_dist:.4f}, obstacle_id={obstacle_id}"
            )
    finally:
        testbed.close()
        if p.isConnected(physicsClientId=client):
            raise RuntimeError(f"PyBullet client {client} remained connected after close")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gui", dest="gui", action="store_true", help="Run with the PyBullet GUI")
    mode.add_argument("--headless", dest="gui", action="store_false", help="Run without a GUI")
    parser.set_defaults(gui=False)
    parser.add_argument("--preview", action="store_true", help="Show both camera frames with OpenCV")
    parser.add_argument("--scenario", choices=("static", "dynamic", "both"), default="both")
    parser.add_argument("--speed", type=float, choices=DYNAMIC_OBSTACLE_SPEEDS, default=5.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--steps", type=int, default=None, help="Control steps; GUI runs until closed by default")
    parser.add_argument("--verify-collision", action="store_true", help="Run a safety-threshold probe")
    parser.add_argument("--forward-width", type=int, default=FORWARD_CAMERA_WIDTH)
    parser.add_argument("--forward-height", type=int, default=FORWARD_CAMERA_HEIGHT)
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()
    if args.preview and not args.gui:
        parser.error("--preview requires --gui")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    try:
        validate_forward_camera_size(args.forward_width, args.forward_height)
    except ValueError as error:
        parser.error(str(error))

    scenarios = ("static", "dynamic") if args.scenario == "both" else (args.scenario,)
    try:
        for scenario in scenarios:
            run_scenario(
                scenario=scenario,
                speed=args.speed,
                seed=args.seed,
                gui=args.gui,
                preview=args.preview,
                steps=args.steps,
                verify_collision=args.verify_collision,
                forward_width=args.forward_width,
                forward_height=args.forward_height,
            )
    finally:
        if args.preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
