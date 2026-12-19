"""Stretch-goal 2.5D planner: (x, y) TEB planning followed by a z(s) altitude profile."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from etip.config.settings import Tier2Config


@dataclass(frozen=True)
class AltitudeProfile25D:
    """Arc-length parameterized altitude profile z(s) paired with a 2D (x, y) path."""

    arc_lengths_m: np.ndarray
    altitudes_m: np.ndarray
    vertical_vels_mps: np.ndarray


class Teb25DProfilePlanner:
    """Computes a smooth 2.5D z(s) altitude profile over an existing (x, y) TEB path."""

    def __init__(self, cfg: Tier2Config, nominal_altitude_m: float) -> None:
        """Initialize 2.5D z(s) profile constraints around the nominal flight altitude."""
        self._cfg = cfg
        self._nominal_altitude_m = nominal_altitude_m

    def compute_z_profile(
        self,
        positions_xy_m: np.ndarray,
        current_z_m: float,
        target_z_m: float,
    ) -> AltitudeProfile25D:
        """Generate a 2.5D z(s) profile along the 2D (x, y) trajectory arc length."""
        raise NotImplementedError("Teb25DProfilePlanner.compute_z_profile is a stretch-goal stub.")
