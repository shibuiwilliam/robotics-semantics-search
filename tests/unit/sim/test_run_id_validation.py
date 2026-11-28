"""Run ids are validated first, in every entry point, before any path is built (RV-1 A-2).

``--run-id ../../d3/runs/killw`` used to reach ``runs_dir / run_id`` and ``exists()`` before the
manifest layer's own check, so an existing directory outside the runs directory was opened.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from robosearch.settings import Settings
from robosearch.sim.episode_ids import check_run_id
from robosearch.sim.pass1_physics import Pass1Config, plan_shards, run_pass1
from robosearch.sim.pass2_render import Pass2Config, run_pass2
from robosearch.sim.pass2_select import load_pass2_select_config

BAD_IDS = [
    "../../d3/runs/killw",
    "../x",
    "..",
    ".",
    ".hidden",
    "/abs/path",
    "/etc/passwd",
    "a/b",
    "a\\b",
    "a..b",
    "",
    " ",
    "a b",
    "ok\n",
    "x" * 65,
    "-leading-dash",
    "_leading_underscore",
    "naïve",
]
GOOD_IDS = ["run1", "franka_pick-s42-n50", "bench-tiny", "A.b_c-1", "x" * 64, "latest-ish"]


def _settings(data_dir: Path) -> Settings:
    return Settings(_env_file=None, data_dir=data_dir)  # pyright: ignore[reportCallIssue]


@pytest.mark.parametrize("bad", BAD_IDS)
def test_check_run_id_rejects(bad: str) -> None:
    with pytest.raises(ValueError, match="run id"):
        check_run_id(bad)


@pytest.mark.parametrize("good", GOOD_IDS)
def test_check_run_id_accepts(good: str) -> None:
    assert check_run_id(good) == good


@pytest.mark.parametrize("bad", BAD_IDS)
def test_run_pass1_validates_before_touching_the_filesystem(tmp_path: Path, bad: str) -> None:
    settings = _settings(tmp_path / "data")
    # a real directory the traversal would reach: the pre-fix code opened it
    victim = tmp_path / "d3" / "runs" / "killw"
    victim.mkdir(parents=True)
    before = sorted(p for p in tmp_path.rglob("*"))
    cfg = Pass1Config(n_episodes=1, workers=0)
    with pytest.raises(ValueError, match="run id"):
        run_pass1(cfg, run_id=bad, settings=settings)
    assert sorted(p for p in tmp_path.rglob("*")) == before


def test_run_pass1_traversal_to_an_existing_run_directory_is_rejected(tmp_path: Path) -> None:
    settings = _settings(tmp_path / "data" / "x")
    settings.runs_dir.mkdir(parents=True)
    rel = "../../d3/runs/killw"
    (settings.runs_dir / rel).resolve().mkdir(parents=True)  # an existing dir outside runs/
    assert (settings.runs_dir / rel).exists()
    with pytest.raises(ValueError, match="run id"):
        run_pass1(Pass1Config(n_episodes=1, workers=0), run_id=rel, settings=settings)


def test_plan_shards_validates_the_run_id(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="run id"):
        plan_shards(Pass1Config(n_episodes=1), "../evil", _settings(tmp_path / "data"))


@pytest.mark.parametrize("bad", BAD_IDS)
def test_run_pass2_validates_before_touching_the_filesystem(tmp_path: Path, bad: str) -> None:
    settings = _settings(tmp_path / "data")
    before = sorted(p for p in tmp_path.rglob("*"))
    cfg: Any = Pass2Config(selection=load_pass2_select_config())
    with pytest.raises(ValueError, match="run id"):
        run_pass2(cfg, run_id=bad, settings=settings)
    assert sorted(p for p in tmp_path.rglob("*")) == before
