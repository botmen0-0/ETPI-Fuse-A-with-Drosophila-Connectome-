"""Environment Go/No-Go verification script for ETIP.

Verifies core imports, a 2-second headless ``CtrlAviary`` + ``DSLPIDControl``
simulation, ``torch.set_num_threads`` from config, and a dummy 640x480
``yolov8n.pt`` inference pass.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from etip.config.settings import EtipConfig, load_config
from etip.utils.logging_config import configure_logging_from_config, get_logger


@dataclass(frozen=True)
class CheckResult:
    """Outcome of a single environment verification check."""

    name: str
    passed: bool
    detail: str


def check_imports() -> tuple[CheckResult, dict[str, object]]:
    """Import pybullet, gym_pybullet_drones, cv2, ultralytics, and torch."""
    modules: dict[str, object] = {}
    try:
        import cv2
        import gym_pybullet_drones
        import pybullet
        import torch
        import ultralytics

        modules = {
            "pybullet": pybullet,
            "gym_pybullet_drones": gym_pybullet_drones,
            "cv2": cv2,
            "ultralytics": ultralytics,
            "torch": torch,
        }
        detail = (
            f"cv2={cv2.__version__}, torch={torch.__version__}, "
            f"ultralytics={ultralytics.__version__}"
        )
        return CheckResult("imports", True, detail), modules
    except Exception as exc:  # pragma: no cover - runtime env failure path
        return CheckResult("imports", False, f"{type(exc).__name__}: {exc}"), modules


def check_headless_sim(cfg: EtipConfig, duration_s: float = 2.0) -> CheckResult:
    """Run one headless CtrlAviary + DSLPIDControl episode for ~2 simulated seconds."""
    env = None
    try:
        from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
        from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
        from gym_pybullet_drones.utils.enums import DroneModel, Physics

        drone_model = DroneModel(cfg.drone.model.lower())
        init_xyz = np.array([[0.0, 0.0, cfg.sim.flight_altitude_m]], dtype=np.float64)
        init_rpy = np.zeros((1, 3), dtype=np.float64)
        target_pos = np.array([0.0, 0.0, cfg.sim.flight_altitude_m], dtype=np.float64)

        env = CtrlAviary(
            drone_model=drone_model,
            num_drones=1,
            initial_xyzs=init_xyz,
            initial_rpys=init_rpy,
            physics=Physics.PYB,
            pyb_freq=cfg.sim.physics_hz,
            ctrl_freq=cfg.sim.ctrl_hz,
            gui=False,
            record=False,
            obstacles=False,
            user_debug_gui=False,
        )
        ctrl = DSLPIDControl(drone_model=drone_model)
        obs, _ = env.reset(seed=cfg.experiment.master_seed)

        num_steps = int(round(duration_s * env.CTRL_FREQ))
        action = np.zeros((1, 4), dtype=np.float64)
        t0_ns = time.perf_counter_ns()
        for _ in range(num_steps):
            action[0, :], _, _ = ctrl.computeControlFromState(
                control_timestep=env.CTRL_TIMESTEP,
                state=obs[0],
                target_pos=target_pos,
                target_rpy=init_rpy[0],
            )
            obs, _, _, _, _ = env.step(action)
        wall_s = (time.perf_counter_ns() - t0_ns) / 1_000_000_000.0

        final_pos = obs[0, 0:3]
        if not np.all(np.isfinite(final_pos)):
            return CheckResult("headless_sim", False, f"Non-finite state: {final_pos}")
        sim_s = num_steps / env.CTRL_FREQ
        return CheckResult(
            "headless_sim",
            True,
            (
                f"sim={sim_s:.2f}s ({num_steps} ctrl steps) in {wall_s:.3f}s wall, "
                f"final_pos={np.round(final_pos, 3).tolist()}"
            ),
        )
    except Exception as exc:  # pragma: no cover - runtime env failure path
        return CheckResult("headless_sim", False, f"{type(exc).__name__}: {exc}")
    finally:
        if env is not None:
            env.close()


def check_torch_threads(cfg: EtipConfig) -> CheckResult:
    """Configure torch.set_num_threads from config and verify it sticks."""
    try:
        import torch

        torch.set_num_threads(cfg.yolo.torch_num_threads)
        actual = torch.get_num_threads()
        passed = actual == cfg.yolo.torch_num_threads
        return CheckResult(
            "torch_threads",
            passed,
            f"configured={cfg.yolo.torch_num_threads}, actual={actual}",
        )
    except Exception as exc:  # pragma: no cover - runtime env failure path
        return CheckResult("torch_threads", False, f"{type(exc).__name__}: {exc}")


def check_yolo_inference(cfg: EtipConfig) -> CheckResult:
    """Load yolov8n.pt and run one inference on a dummy 640x480 RGB frame."""
    try:
        from ultralytics import YOLO

        model = YOLO(cfg.yolo.model_name)
        frame = np.zeros(
            (cfg.sim.downward_cam_height, cfg.sim.downward_cam_width, 3),
            dtype=np.uint8,
        )
        t0_ns = time.perf_counter_ns()
        results = model.predict(
            source=frame,
            conf=cfg.yolo.conf_threshold,
            device=cfg.yolo.device,
            verbose=False,
        )
        infer_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
        n_boxes = len(results[0].boxes) if results and results[0].boxes is not None else 0
        return CheckResult(
            "yolo_inference",
            True,
            (
                f"model={cfg.yolo.model_name}, frame={frame.shape}, "
                f"infer={infer_ms:.1f}ms, boxes={n_boxes}"
            ),
        )
    except Exception as exc:  # pragma: no cover - runtime env failure path
        return CheckResult("yolo_inference", False, f"{type(exc).__name__}: {exc}")


def run_all_checks(cfg: EtipConfig) -> list[CheckResult]:
    """Execute all Go/No-Go environment checks in sequence."""
    results: list[CheckResult] = []
    import_res, _ = check_imports()
    results.append(import_res)
    if not import_res.passed:
        return results
    results.append(check_torch_threads(cfg))
    results.append(check_headless_sim(cfg, duration_s=2.0))
    results.append(check_yolo_inference(cfg))
    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ETIP environment verification."""
    parser = argparse.ArgumentParser(description="Verify ETIP simulation and ML environment.")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to YAML config.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    configure_logging_from_config(cfg.logging, log_file="check_env.log")
    logger = get_logger("scripts.check_env")

    py_ver = sys.version.split()[0]
    print(f"Python version: {py_ver}")
    logger.info("Starting environment check on Python %s", py_ver)

    results = run_all_checks(cfg)
    all_passed = True
    for res in results:
        status = "PASS" if res.passed else "FAIL"
        print(f"[{status}] {res.name}: {res.detail}")
        logger.info("[%s] %s: %s", status, res.name, res.detail)
        if not res.passed:
            all_passed = False

    overall = "PASS" if all_passed else "FAIL"
    print(f"Overall: {overall}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
