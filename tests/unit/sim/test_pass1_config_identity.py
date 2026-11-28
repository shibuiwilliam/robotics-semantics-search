"""Pass 1 run identity covers every input that changes what is generated (RV-1 B-3).

The identity hashes the controller configs, the robot descriptors, the scene / robot XML and the
asset manifest of the selected robots, so editing any of them makes ``load_committed`` /
``open_run`` see a different run instead of silently recovering stale episodes.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from robosearch.sim._pass1 import config as cfg_mod
from robosearch.sim._pass1.config import PASS1_LAYOUT_VERSION, Pass1Config
from robosearch.sim.controllers.config import CONTROLLER_CONFIG_DIR
from robosearch.sim.robot_descriptor import DESCRIPTOR_DIR, load_robot_descriptor, repo_root


def _digests(identity: Any) -> dict[str, Any]:
    """The ``input_digests`` section of an identity mapping."""
    return cast("dict[str, Any]", cast("dict[str, Any]", identity)["input_digests"])


def _cfg(**overrides: Any) -> Pass1Config:
    base: dict[str, Any] = {"n_episodes": 2, "robot_models": ("franka_panda",)}
    base.update(overrides)
    return Pass1Config.model_validate(base)


def test_layout_version_is_three() -> None:
    assert PASS1_LAYOUT_VERSION == 3
    assert _cfg().identity()["pass1_layout_version"] == 3


def test_identity_is_stable_and_reports_its_inputs() -> None:
    first = _cfg().identity()
    assert first == _cfg().identity()
    inputs = _digests(first)
    assert set(inputs) == {"controller_configs_sha256", "robots"}
    robots = inputs["robots"]
    assert set(robots) == {"franka_panda"}
    assert set(robots["franka_panda"]) == {
        "descriptor_sha256",
        "scene_sha256",
        "robot_xml_sha256",
        "asset_manifest_sha256",
    }


def test_identity_only_covers_the_selected_robots() -> None:
    both = _cfg(robot_models=("franka_panda", "ur5e_2f85")).identity()
    robots = _digests(both)["robots"]
    assert set(robots) == {"franka_panda", "ur5e_2f85"}


def test_changing_a_controller_gain_changes_the_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctl = tmp_path / "controllers"
    shutil.copytree(CONTROLLER_CONFIG_DIR, ctl)
    monkeypatch.setattr(cfg_mod, "CONTROLLER_CONFIG_DIR", ctl)
    before = _cfg().identity()
    path = ctl / "franka.yaml"
    path.write_text(path.read_text(encoding="utf-8") + "\n# edited gain\n", encoding="utf-8")
    after = _cfg().identity()
    assert before != after
    assert (
        _digests(before)["controller_configs_sha256"]
        != _digests(after)["controller_configs_sha256"]
    )


def test_changing_a_robot_descriptor_changes_the_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    robots = tmp_path / "robots"
    shutil.copytree(DESCRIPTOR_DIR, robots)
    monkeypatch.setattr(cfg_mod, "DESCRIPTOR_DIR", robots)
    before = _cfg().identity()
    path = robots / "franka_panda.yaml"
    original = path.read_text(encoding="utf-8")
    path.write_text(original + "\n# edited\n", encoding="utf-8")
    assert _cfg().identity() != before
    # the other robot's descriptor is not an input of a franka-only corpus
    other = robots / "ur5e_2f85.yaml"
    path.write_text(original, encoding="utf-8")
    assert _cfg().identity() == before
    other.write_text(other.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    assert _cfg().identity() == before


@pytest.mark.parametrize("attr", ["scene_file", "robot_file"])
def test_changing_the_scene_or_robot_xml_changes_the_identity(
    attr: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    desc = load_robot_descriptor("franka_panda")
    target = str(repo_root() / getattr(desc, attr))
    before = _cfg().identity()
    real = cfg_mod._file_sha256  # pyright: ignore[reportPrivateUsage]

    def patched(path: Path) -> str:
        return "0" * 64 if str(path) == target else real(path)

    monkeypatch.setattr(cfg_mod, "_file_sha256", patched)
    assert _cfg().identity() != before


def test_changing_the_asset_manifest_changes_the_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = _cfg().identity()

    def fake_manifest(dirs: object, root: object) -> str:
        return "f" * 64

    monkeypatch.setattr(cfg_mod, "compute_asset_manifest_sha256", fake_manifest)
    assert _cfg().identity() != before


def test_identity_is_independent_of_pythonhashseed_and_process() -> None:
    """Same inputs hash identically in fresh interpreters with different hash seeds."""
    code = (
        "import json;from robosearch.sim._pass1.config import Pass1Config;"
        "c=Pass1Config.model_validate({'n_episodes':2,'robot_models':['franka_panda','ur5e_2f85']});"
        "print(json.dumps(c.identity(),sort_keys=True))"
    )
    outputs: list[str] = []
    for seed in ("0", "1", "4242"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        done = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        outputs.append(done.stdout.strip())
    assert len(set(outputs)) == 1
    here = json.dumps(
        Pass1Config.model_validate(
            {"n_episodes": 2, "robot_models": ["franka_panda", "ur5e_2f85"]}
        ).identity(),
        sort_keys=True,
    )
    assert outputs[0] == here
