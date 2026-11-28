"""Tests for the robot descriptor loader (contract shared by P1-05, P1-07a/b, P1-08)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
import yaml
from pydantic import ValidationError

from robosearch.sim.robot_descriptor import (
    DESCRIPTOR_DIR,
    RobotDescriptor,
    list_robot_models,
    load_robot_descriptor,
    repo_root,
)

MODELS = ("franka_panda", "ur5e_2f85")


def test_shipped_robot_models_are_listed() -> None:
    assert set(MODELS) <= set(list_robot_models())


@pytest.mark.parametrize("model", MODELS)
def test_shipped_descriptors_load_and_point_at_real_files(model: str) -> None:
    desc = load_robot_descriptor(model)
    assert desc.robot_model == model
    assert desc.timestep_sec == 0.002
    for rel in (desc.scene_file, desc.robot_file, *desc.asset_dirs):
        assert desc.resolve(rel).exists(), rel
    assert len(desc.arm_joints) == len(desc.torque_limits.arm_nm)
    assert desc.resolve(desc.menagerie_root).is_dir()


def test_unknown_model_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_robot_descriptor("nope")


def _raw(model: str = "franka_panda") -> dict[str, object]:
    loaded = yaml.safe_load((DESCRIPTOR_DIR / f"{model}.yaml").read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return cast("dict[str, object]", loaded)


def test_unknown_key_is_rejected() -> None:
    raw = _raw()
    raw["surprise"] = 1
    with pytest.raises(ValidationError):
        RobotDescriptor.model_validate(raw)


def test_length_mismatch_is_rejected() -> None:
    raw = _raw()
    raw["home_arm_qpos"] = [0.0]
    with pytest.raises(ValidationError, match="equal length"):
        RobotDescriptor.model_validate(raw)


def test_nonpositive_torque_limit_is_rejected() -> None:
    raw = _raw()
    limits = raw["torque_limits"]
    assert isinstance(limits, dict)
    raw["torque_limits"] = {**limits, "arm_nm": [0.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0]}
    with pytest.raises(ValidationError, match="positive"):
        RobotDescriptor.model_validate(raw)


def test_file_name_must_match_robot_model(tmp_path: Path) -> None:
    raw = _raw()
    (tmp_path / "other.yaml").write_text(json.dumps(raw), encoding="utf-8")  # JSON is valid YAML
    with pytest.raises(ValueError, match="file name"):
        load_robot_descriptor("other", tmp_path)


@pytest.mark.parametrize("bad", ["/etc/passwd", "../outside"])
def test_resolve_refuses_absolute_and_parent_paths(bad: str) -> None:
    desc = load_robot_descriptor("franka_panda")
    with pytest.raises(ValueError, match="repo-relative"):
        desc.resolve(bad)


def test_repo_root_has_pyproject() -> None:
    assert (repo_root() / "pyproject.toml").is_file()


def test_gripper_force_scale_defaults_and_validation() -> None:
    assert load_robot_descriptor("franka_panda").gripper_force_scale == 5.0
    raw = _raw()
    del raw["gripper_force_scale"]
    assert RobotDescriptor.model_validate(raw).gripper_force_scale == 1.0
    raw["gripper_force_scale"] = 0.0
    with pytest.raises(ValidationError):
        RobotDescriptor.model_validate(raw)
