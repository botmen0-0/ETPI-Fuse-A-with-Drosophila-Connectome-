"""Verification tests for ETIP config, utilities, stubs, and architectural rules."""

from __future__ import annotations

import ast
import logging
import time
from pathlib import Path

import numpy as np
import pytest

from etip.config.settings import ConfigValidationError, load_config
from etip.runner.modes import ExecutionMode, get_mode_flags
from etip.utils.logging_config import configure_logging, get_logger
from etip.utils.seeding import derive_trial_rngs, derive_trial_seed
from etip.utils.timing import TimingRegistry, profiled, timed

ETIP_ROOT = Path(__file__).resolve().parents[1] / "etip"
ISOLATED_SUBPACKAGES = ("tier1", "tier2", "tier3", "sensing", "scheduler")


def test_load_default_config() -> None:
    """Default YAML loads cleanly into validated typed dataclasses."""
    cfg = load_config()
    assert cfg.sim.physics_hz == 240
    assert cfg.sim.forward_cam_every_n_steps in (2, 4)
    assert cfg.sim.forward_cam_hz == pytest.approx(
        cfg.sim.physics_hz / cfg.sim.forward_cam_every_n_steps
    )
    assert cfg.drone.radius_m == pytest.approx(0.10)
    assert cfg.drone.safety_margin_m == pytest.approx(0.20)
    assert cfg.experiment.speeds_mps == (2.0, 5.0, 10.0)
    assert cfg.experiment.modes == ("baseline", "ablation", "proposed")


def test_config_rejects_bad_values(tmp_path: Path) -> None:
    """Invalid range or unknown key raises ConfigValidationError."""
    default_yaml = (ETIP_ROOT / "config" / "default.yaml").read_text(encoding="utf-8")
    bad_yaml = default_yaml.replace("theta_off_ratio: 0.60", "theta_off_ratio: 1.25")
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(bad_yaml, encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="theta_off_ratio"):
        load_config(bad_path)

    extra_key_yaml = default_yaml + "\nextra_section:\n  foo: 1\n"
    extra_path = tmp_path / "extra.yaml"
    extra_path.write_text(extra_key_yaml, encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="unexpected sections"):
        load_config(extra_path)


def test_timing_registry_sleep_and_cpu_percent() -> None:
    """TimingRegistry measures a 1 ms sleep with nonzero CPU-seconds and excludes YOLO."""
    reg = TimingRegistry()

    with timed("planner", registry=reg):
        time.sleep(0.002)

    @profiled("reflex", registry=reg)
    def dummy_reflex() -> int:
        time.sleep(0.001)
        return 7

    @profiled("yolo", registry=reg)
    def dummy_yolo() -> None:
        time.sleep(0.005)

    assert dummy_reflex() == 7
    dummy_yolo()

    report = reg.report_seconds()
    assert report["planner"] > 0.0
    assert report["reflex"] > 0.0
    assert report["yolo"] > 0.0
    assert reg.call_count("planner") == 1
    assert reg.call_count("reflex") == 1
    assert reg.call_count("yolo") == 1

    expected_cpu_pct = ((report["planner"] + report["reflex"]) / 1.0) * 100.0
    assert reg.cpu_percent(1.0) == pytest.approx(expected_cpu_pct)


def test_seeding_reproducibility_and_independence() -> None:
    """Identical (master_seed, trial_index, speed) produces identical independent streams."""
    s1 = derive_trial_rngs(42, 0, 5.0)
    s2 = derive_trial_rngs(42, 0, 5.0)
    s_diff_trial = derive_trial_rngs(42, 1, 5.0)
    s_diff_speed = derive_trial_rngs(42, 0, 10.0)

    assert s1.trial_seed == s2.trial_seed == derive_trial_seed(42, 0, 5.0)
    assert np.allclose(s1.launch_positions.normal(size=5), s2.launch_positions.normal(size=5))
    assert np.allclose(s1.sensor_noise.normal(size=5), s2.sensor_noise.normal(size=5))
    assert np.allclose(s1.yolo_latency.normal(size=5), s2.yolo_latency.normal(size=5))
    assert np.allclose(s1.trial.normal(size=5), s2.trial.normal(size=5))

    # Streams within the same trial must be distinct, and different trials/speeds must differ.
    s1_fresh = derive_trial_rngs(42, 0, 5.0)
    assert not np.allclose(s1_fresh.launch_positions.random(4), s1_fresh.sensor_noise.random(4))
    assert not np.allclose(
        derive_trial_rngs(42, 0, 5.0).launch_positions.random(4),
        s_diff_trial.launch_positions.random(4),
    )
    assert not np.allclose(
        derive_trial_rngs(42, 0, 5.0).launch_positions.random(4),
        s_diff_speed.launch_positions.random(4),
    )


def test_logging_to_console_and_file(tmp_path: Path) -> None:
    """Structured logger writes JSON lines to file without duplicate handlers."""
    configure_logging(level="DEBUG", log_dir=tmp_path, log_file="test.log", console=True, file=True)
    configure_logging(level="DEBUG", log_dir=tmp_path, log_file="test.log", console=True, file=True)

    root_pkg_logger = logging.getLogger("etip")
    assert len(root_pkg_logger.handlers) == 2

    log = get_logger("tests", mode="proposed", trial=0)
    log.info("Structured check")

    for h in root_pkg_logger.handlers:
        h.flush()
    contents = (tmp_path / "test.log").read_text(encoding="utf-8")
    assert "Structured check" in contents
    assert '"mode": "proposed"' in contents


def test_mode_flags() -> None:
    """Mode flags match baseline, ablation, and proposed definitions."""
    base = get_mode_flags(ExecutionMode.BASELINE)
    abl = get_mode_flags("ablation")
    prop = get_mode_flags("proposed")
    assert base.continuous_teb and not base.tier3_enabled and not base.opportunistic_yolo
    assert not abl.continuous_teb and not abl.tier3_enabled and abl.opportunistic_yolo
    assert not prop.continuous_teb and prop.tier3_enabled and prop.opportunistic_yolo


def test_architecture_isolation_and_project_rules() -> None:
    """Enforce zero cross-imports among isolated tiers and banned patterns across etip/."""
    for subpkg in ISOLATED_SUBPACKAGES:
        forbidden = {f"etip.{other}" for other in ISOLATED_SUBPACKAGES if other != subpkg}
        for py_file in (ETIP_ROOT / subpkg).glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not any(
                            alias.name == f or alias.name.startswith(f"{f}.") for f in forbidden
                        ), f"{py_file} illegally imports {alias.name}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not any(
                        node.module == f or node.module.startswith(f"{f}.") for f in forbidden
                    ), f"{py_file} illegally imports from {node.module}"

    for py_file in ETIP_ROOT.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "process_time" not in text, f"Forbidden time.process_time reference in {py_file}"
        assert "pseudo-3d" not in text.lower(), f"Forbidden terminology in {py_file}"
