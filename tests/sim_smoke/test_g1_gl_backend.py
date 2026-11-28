"""G1 bullet 1: the GL backend is configured, never hardcoded (CLAUDE.md 2.3, invariant 4).

Black-box: only ``robosearch.sim.configure_mujoco_gl`` and a fresh interpreter importing
``robosearch.sim`` are exercised.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from robosearch.sim import configure_mujoco_gl


def test_darwin_defaults_to_glfw() -> None:
    env: dict[str, str] = {}
    assert configure_mujoco_gl(env=env, platform="darwin") == "glfw"
    assert env["MUJOCO_GL"] == "glfw"


def test_egl_is_never_used_on_macos() -> None:
    # "egl does not exist on macOS; do not use it" (CLAUDE.md 2.3)
    env = {"MUJOCO_GL": "egl"}
    with pytest.raises(ValueError):
        configure_mujoco_gl(env=env, platform="darwin")


def test_linux_picks_egl_with_gpu_else_osmesa() -> None:
    assert configure_mujoco_gl(env={}, platform="linux", has_gpu=True) == "egl"
    assert configure_mujoco_gl(env={}, platform="linux", has_gpu=False) == "osmesa"


def test_existing_value_is_respected() -> None:
    env = {"MUJOCO_GL": "osmesa"}
    assert configure_mujoco_gl(env=env, platform="linux", has_gpu=True) == "osmesa"
    assert env["MUJOCO_GL"] == "osmesa"


def test_real_environment_untouched_by_injected_calls() -> None:
    before = os.environ.get("MUJOCO_GL")
    configure_mujoco_gl(env={}, platform="darwin")
    assert os.environ.get("MUJOCO_GL") == before


@pytest.mark.skipif(sys.platform != "darwin", reason="glfw auto-selection is the macOS default")
def test_fresh_process_auto_selects_glfw_on_darwin() -> None:
    """Importing ``robosearch.sim`` in a clean environment exports MUJOCO_GL=glfw (not egl)."""
    env = {k: v for k, v in os.environ.items() if k != "MUJOCO_GL"}
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, robosearch.sim; print(os.environ.get('MUJOCO_GL', ''))",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout.strip()
    assert out == "glfw"
