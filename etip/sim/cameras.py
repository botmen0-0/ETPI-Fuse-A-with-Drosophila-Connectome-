"""Forward grayscale (120 Hz) and downward RGB (640x480) simulated camera interfaces."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import pybullet as p

from etip.config.settings import SimConfig

_FORWARD_OFFSET_BODY_M = np.array([0.06, 0.0, 0.02], dtype=np.float64)
_DOWNWARD_OFFSET_WORLD_M = np.array([0.0, 0.0, -0.02], dtype=np.float64)
_FORWARD_LOOK_DIST_M = 4.0
_DOWNWARD_LOOK_AHEAD_M = 2.0
_DOWNWARD_LOOK_DROP_M = 1.4
_CAM_NEAR_M = 0.05
_CAM_FAR_M = 30.0


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera geometry and resolution specification."""

    width: int
    height: int
    fov_deg: float
    near_m: float
    far_m: float


class _BasePyBulletCamera:
    """Shared PyBullet TinyRenderer helper for onboard virtual cameras."""

    def __init__(self, width: int, height: int, fov_deg: float) -> None:
        self.intrinsics = CameraIntrinsics(
            width=width,
            height=height,
            fov_deg=fov_deg,
            near_m=_CAM_NEAR_M,
            far_m=_CAM_FAR_M,
        )
        self._projection_matrix = p.computeProjectionMatrixFOV(
            fov=fov_deg,
            aspect=float(width) / float(height),
            nearVal=_CAM_NEAR_M,
            farVal=_CAM_FAR_M,
        )

    def _render_rgb(
        self,
        client_id: int,
        eye_m: np.ndarray,
        target_m: np.ndarray,
        up_vec: list[float],
    ) -> np.ndarray:
        """Render an RGB uint8 image of shape (height, width, 3) via TinyRenderer."""
        view_matrix = p.computeViewMatrix(
            cameraEyePosition=eye_m.tolist(),
            cameraTargetPosition=target_m.tolist(),
            cameraUpVector=up_vec,
            physicsClientId=client_id,
        )
        _, _, rgba, _, _ = p.getCameraImage(
            width=self.intrinsics.width,
            height=self.intrinsics.height,
            viewMatrix=view_matrix,
            projectionMatrix=self._projection_matrix,
            shadow=0,
            flags=p.ER_NO_SEGMENTATION_MASK,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=client_id,
        )
        rgba_arr = np.asarray(rgba, dtype=np.uint8).reshape(
            (self.intrinsics.height, self.intrinsics.width, 4)
        )
        return np.ascontiguousarray(rgba_arr[:, :, :3])


class ForwardGrayCamera(_BasePyBulletCamera):
    """Low-resolution forward-facing grayscale camera (64x48..128x96 at 120 Hz)."""

    def __init__(self, sim_cfg: SimConfig) -> None:
        """Configure forward grayscale camera dimensions and capture cadence."""
        super().__init__(
            width=sim_cfg.forward_cam_width,
            height=sim_cfg.forward_cam_height,
            fov_deg=sim_cfg.forward_cam_fov_deg,
        )
        self.every_n_steps = sim_cfg.forward_cam_every_n_steps

    def capture(
        self,
        client_id: int,
        position_m: np.ndarray,
        quaternion_xyzw: np.ndarray,
    ) -> np.ndarray:
        """Render a single uint8 grayscale frame of shape (height, width)."""
        rot_mat = np.asarray(
            p.getMatrixFromQuaternion(quaternion_xyzw.tolist()),
            dtype=np.float64,
        ).reshape(3, 3)
        eye = position_m + rot_mat @ _FORWARD_OFFSET_BODY_M
        forward_vec = rot_mat @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        up_vec = (rot_mat @ np.array([0.0, 0.0, 1.0], dtype=np.float64)).tolist()
        target = eye + _FORWARD_LOOK_DIST_M * forward_vec
        rgb = self._render_rgb(client_id=client_id, eye_m=eye, target_m=target, up_vec=up_vec)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


class DownwardRgbCamera(_BasePyBulletCamera):
    """Oblique forward-downward (~35 deg pitch) 640x480 RGB camera for YOLO payload."""

    def __init__(self, sim_cfg: SimConfig) -> None:
        """Configure oblique downward RGB camera dimensions."""
        super().__init__(
            width=sim_cfg.downward_cam_width,
            height=sim_cfg.downward_cam_height,
            fov_deg=sim_cfg.downward_cam_fov_deg,
        )

    def capture(
        self,
        client_id: int,
        position_m: np.ndarray,
        rpy_rad: np.ndarray,
    ) -> np.ndarray:
        """Render a single uint8 RGB frame of shape (480, 640, 3) aimed ~35 deg down along heading."""
        yaw = float(rpy_rad[2])
        eye = position_m + _DOWNWARD_OFFSET_WORLD_M
        target = eye + np.array(
            [
                _DOWNWARD_LOOK_AHEAD_M * math.cos(yaw),
                _DOWNWARD_LOOK_AHEAD_M * math.sin(yaw),
                -_DOWNWARD_LOOK_DROP_M,
            ],
            dtype=np.float64,
        )
        up_vec = [0.0, 0.0, 1.0]
        return self._render_rgb(client_id=client_id, eye_m=eye, target_m=target, up_vec=up_vec)
