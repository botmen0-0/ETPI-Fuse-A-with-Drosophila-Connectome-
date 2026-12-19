"""Default simulation, safety, and camera parameters."""

from gym_pybullet_drones.utils.enums import DroneModel, Physics

DRONE_MODEL = DroneModel.CF2X
PHYSICS = Physics.PYB
PYB_FREQ = 240
CTRL_FREQ = 48

DRONE_RADIUS = 0.1
SAFETY_MARGIN = 0.25
COLLISION_THRESHOLD = DRONE_RADIUS + SAFETY_MARGIN

FORWARD_CAMERA_WIDTH = 96
FORWARD_CAMERA_HEIGHT = 72
FORWARD_CAMERA_MIN_SIZE = (64, 48)
FORWARD_CAMERA_MAX_SIZE = (128, 96)
FORWARD_CAMERA_GRAYSCALE = True

DOWNWARD_CAMERA_WIDTH = 640
DOWNWARD_CAMERA_HEIGHT = 480
DOWNWARD_CAMERA_RGB = True

DYNAMIC_OBSTACLE_SPEEDS = (2.0, 5.0, 10.0)
DEFAULT_RANDOM_SEED = 42

FLIGHT_ALTITUDE = 1.0
CORRIDOR_HALF_WIDTH = 2.2
CORRIDOR_HALF_LENGTH = 10.0


def validate_forward_camera_size(width: int, height: int) -> None:
    min_width, min_height = FORWARD_CAMERA_MIN_SIZE
    max_width, max_height = FORWARD_CAMERA_MAX_SIZE
    if not (min_width <= width <= max_width and min_height <= height <= max_height):
        raise ValueError(
            "Forward camera size must be within "
            f"{FORWARD_CAMERA_MIN_SIZE}..{FORWARD_CAMERA_MAX_SIZE}, got {(width, height)}"
        )
