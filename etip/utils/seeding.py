"""Deterministic, paired RNG stream derivation for ETIP experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrialRngStreams:
    """Independent reproducible RNG streams for a single (master_seed, trial, speed).

    Because ``mode`` is intentionally excluded from seed derivation, identical
    ``(master_seed, trial_index, speed)`` arguments yield identical streams
    across ``baseline``, ``ablation``, and ``proposed`` runs (paired seeds).
    """

    trial_seed: int
    launch_positions: np.random.Generator
    sensor_noise: np.random.Generator
    yolo_latency: np.random.Generator
    trial: np.random.Generator


def _build_seed_sequence(
    master_seed: int,
    trial_index: int,
    speed: float,
) -> np.random.SeedSequence:
    """Build a canonical SeedSequence from (master_seed, trial_index, speed)."""
    if isinstance(master_seed, bool) or not isinstance(master_seed, int) or master_seed < 0:
        raise ValueError(f"master_seed must be a non-negative int, got {master_seed!r}")
    if isinstance(trial_index, bool) or not isinstance(trial_index, int) or trial_index < 0:
        raise ValueError(f"trial_index must be a non-negative int, got {trial_index!r}")
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or float(speed) <= 0.0:
        raise ValueError(f"speed must be > 0, got {speed!r}")

    # Quantize speed to integer micrometers/sec so float formatting never skews seeds.
    speed_um_per_s = int(round(float(speed) * 1_000_000))
    return np.random.SeedSequence([master_seed, trial_index, speed_um_per_s])


def derive_trial_seed(master_seed: int, trial_index: int, speed: float) -> int:
    """Return a deterministic 32-bit integer seed for a (master_seed, trial, speed) tuple."""
    root_seq = _build_seed_sequence(master_seed, trial_index, speed)
    return int(root_seq.generate_state(1, dtype=np.uint32)[0])


def derive_trial_rngs(
    master_seed: int,
    trial_index: int,
    speed: float,
) -> TrialRngStreams:
    """Derive independent, reproducible RNG streams from master seed, trial, and speed.

    Args:
        master_seed: Root experiment seed (>= 0).
        trial_index: Zero-based trial index (>= 0).
        speed: Obstacle/flight speed parameter in m/s (> 0).

    Returns:
        ``TrialRngStreams`` containing independent ``np.random.Generator`` instances
        for launch positions, sensor noise, YOLO latency, and general per-trial draws.
    """
    root_seq = _build_seed_sequence(master_seed, trial_index, speed)
    trial_seed = int(root_seq.generate_state(1, dtype=np.uint32)[0])
    launch_seq, noise_seq, yolo_seq, trial_seq = root_seq.spawn(4)
    return TrialRngStreams(
        trial_seed=trial_seed,
        launch_positions=np.random.Generator(np.random.PCG64(launch_seq)),
        sensor_noise=np.random.Generator(np.random.PCG64(noise_seq)),
        yolo_latency=np.random.Generator(np.random.PCG64(yolo_seq)),
        trial=np.random.Generator(np.random.PCG64(trial_seq)),
    )
