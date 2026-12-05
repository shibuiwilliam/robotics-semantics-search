"""ControllerParams validation, registry errors, config loading (no simulation needed)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from robosearch.sim.controllers import (
    NON_CONTROLLER_KEYS,
    ControllerParams,
    list_controllers,
    load_controller_config,
    make_controller,
)
from robosearch.sim.controllers.config import CONTROLLER_CONFIG_DIR, ControllerConfig
from robosearch.sim.sampler import load_sampler_spec, sample
from tests.unit.sim.controllers.conftest import HOLD, PICK

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_defaults_are_valid() -> None:
    p = ControllerParams()
    assert p.target_object == "cylinder"
    assert 0.0 <= p.grasp_strength <= 1.0


def test_physical_and_identity_keys_are_ignored() -> None:
    sampled: dict[str, object] = {k: 1.0 for k in NON_CONTROLLER_KEYS}
    sampled.update(robot_model="franka_panda", task_type=PICK, lighting_preset="dim")
    sampled.update(ctrl_mode="position", waypoint_jitter_m=0.01)
    p = ControllerParams.from_sampled(sampled)
    assert p.waypoint_jitter_m == 0.01


def test_unknown_key_raises_with_its_name() -> None:
    with pytest.raises(ValueError, match="grasp_strenght"):
        ControllerParams.from_sampled({"grasp_strenght": 0.5})


@pytest.mark.parametrize("mode", ["torque", "velocity", "impedance"])
def test_only_position_ctrl_mode(mode: str) -> None:
    with pytest.raises(ValueError, match="position"):
        ControllerParams.from_sampled({"ctrl_mode": mode})


@pytest.mark.parametrize(
    "bad",
    [
        {"waypoint_jitter_m": -0.001},
        {"waypoint_jitter_m": 0.5},
        {"ctrl_noise_std": float("nan")},
        {"grasp_strength": 1.5},
        {"disturbance_force_n": -1.0},
        {"duration_sec": 1.0},
        {"target_object": "cone"},  # not one of the five shapes (ADR-0021 D-3)
        {"lift_speed_mps": 0.0},
    ],
)
def test_out_of_range_values_are_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ControllerParams.from_sampled(bad)


def test_default_dr_spec_dicts_validate_for_every_sampled_episode() -> None:
    spec = load_sampler_spec(REPO_ROOT / "configs" / "sim" / "dr" / "default.yaml")
    for ep in sample(spec, 64, seed=3):
        ControllerParams.from_sampled(ep.params)


def test_registry_lists_franka_tasks_and_rejects_unknown() -> None:
    assert ("franka_panda", PICK) in list_controllers()
    assert ("franka_panda", HOLD) in list_controllers()
    with pytest.raises(KeyError, match="registered"):
        make_controller("franka_panda", "stack_blocks", {})
    with pytest.raises(KeyError):
        make_controller("nonexistent_robot", PICK, {})


def test_make_controller_builds_protocol_objects() -> None:
    from robosearch.sim.controllers import Controller

    for task in (PICK, HOLD):
        c = make_controller("franka_panda", task, {})
        assert isinstance(c, Controller)
        assert task in c.controller_id
        assert c.phase == "init"  # accessors work before reset
        assert not c.done
        assert c.duration_sec == ControllerParams().duration_sec
        with pytest.raises(RuntimeError, match="reset"):
            c.outcome()


def test_shipped_config_validates_and_rejects_extra_keys(tmp_path: Path) -> None:
    cfg = load_controller_config("franka.yaml")
    assert cfg.robot_model == "franka_panda"
    raw = yaml.safe_load((CONTROLLER_CONFIG_DIR / "franka.yaml").read_text(encoding="utf-8"))
    raw["ik"]["bogus"] = 1
    (tmp_path / "bad.yaml").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_controller_config("bad.yaml", tmp_path)
    with pytest.raises(FileNotFoundError):
        load_controller_config("missing.yaml", tmp_path)
    assert isinstance(cfg, ControllerConfig)


def test_control_before_reset_raises() -> None:
    c = make_controller("franka_panda", PICK, {})
    with pytest.raises(RuntimeError, match="reset"):
        c.control(None, None)


def test_reset_without_any_rng_raises() -> None:
    from tests.unit.sim.controllers.support import Scene

    scene = Scene("franka_panda")
    c = make_controller("franka_panda", PICK, {})
    with pytest.raises(ValueError, match="rng"):
        c.reset(scene.model, scene.data)  # type: ignore[call-arg]
