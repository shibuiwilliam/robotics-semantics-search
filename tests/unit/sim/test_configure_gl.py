"""``sim.configure_mujoco_gl`` platform matrix and import-time guarantees (invariant 4)."""

from __future__ import annotations

import glob
import os
import subprocess
import sys

import pytest

from robosearch.sim import configure_mujoco_gl, import_mujoco

pytestmark = pytest.mark.unit


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("MUJOCO_GL", None)
    return env


def _run(code: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=90
    )


@pytest.mark.parametrize("preset", ["glfw", "egl", "osmesa"])
def test_preset_is_respected_on_linux(preset: str) -> None:
    env = {"MUJOCO_GL": preset}
    assert configure_mujoco_gl(env, platform="linux", has_gpu=True) == preset
    assert env == {"MUJOCO_GL": preset}


def test_empty_preset_is_treated_as_unset() -> None:
    env = {"MUJOCO_GL": ""}
    assert configure_mujoco_gl(env, platform="darwin") == "glfw"
    assert env["MUJOCO_GL"] == "glfw"


def test_darwin_defaults_to_glfw() -> None:
    env: dict[str, str] = {}
    assert configure_mujoco_gl(env, platform="darwin") == "glfw"
    assert env == {"MUJOCO_GL": "glfw"}


def test_darwin_accepts_preset_glfw() -> None:
    assert configure_mujoco_gl({"MUJOCO_GL": "glfw"}, platform="darwin") == "glfw"


@pytest.mark.parametrize("bad", ["egl", "osmesa"])
def test_darwin_rejects_non_glfw_preset(bad: str) -> None:
    env = {"MUJOCO_GL": bad}
    with pytest.raises(ValueError, match="macOS"):
        configure_mujoco_gl(env, platform="darwin")
    assert env == {"MUJOCO_GL": bad}  # not silently rewritten


def test_linux_with_gpu_uses_egl() -> None:
    env: dict[str, str] = {}
    assert configure_mujoco_gl(env, platform="linux", has_gpu=True) == "egl"
    assert env["MUJOCO_GL"] == "egl"


def test_linux_without_gpu_uses_osmesa() -> None:
    env: dict[str, str] = {}
    assert configure_mujoco_gl(env, platform="linux", has_gpu=False) == "osmesa"
    assert env["MUJOCO_GL"] == "osmesa"


def test_linux_gpu_detection_is_used_when_not_injected(monkeypatch: pytest.MonkeyPatch) -> None:
    import robosearch.sim as sim

    monkeypatch.setattr(sim, "detect_gpu", lambda: True)
    assert configure_mujoco_gl({}, platform="linux") == "egl"
    monkeypatch.setattr(sim, "detect_gpu", lambda: False)
    assert configure_mujoco_gl({}, platform="linux") == "osmesa"


def test_windows_uses_glfw() -> None:
    env: dict[str, str] = {}
    assert configure_mujoco_gl(env, platform="win32", has_gpu=True) == "glfw"
    assert env["MUJOCO_GL"] == "glfw"


@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
@pytest.mark.parametrize("bad", ["EGL", "x11", "metal", " glfw", "glfw "])
def test_unknown_value_raises_everywhere(platform: str, bad: str) -> None:
    with pytest.raises(ValueError, match="MUJOCO_GL"):
        configure_mujoco_gl({"MUJOCO_GL": bad}, platform=platform, has_gpu=True)


def test_unsupported_platform_without_preset_raises() -> None:
    with pytest.raises(ValueError, match="platform"):
        configure_mujoco_gl({}, platform="plan9")


def test_injected_env_leaves_os_environ_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    configure_mujoco_gl({}, platform="linux", has_gpu=True)
    assert "MUJOCO_GL" not in os.environ


def test_default_env_is_os_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    chosen = configure_mujoco_gl(platform="linux", has_gpu=False)
    assert os.environ["MUJOCO_GL"] == chosen == "osmesa"


def test_import_sim_sets_env_without_importing_mujoco() -> None:
    code = (
        "import sys, os\n"
        "import robosearch.sim\n"
        "print('mujoco' in sys.modules)\n"
        "print(os.environ.get('MUJOCO_GL'))\n"
    )
    proc = _run(code, _clean_env())
    assert proc.returncode == 0, proc.stderr
    imported, gl = proc.stdout.split()
    assert imported == "False"
    assert gl == ("glfw" if sys.platform == "darwin" else gl)
    assert gl in {"glfw", "egl", "osmesa"}


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS-specific default")
def test_import_sim_defaults_to_glfw_on_mac() -> None:
    proc = _run("import os, robosearch.sim; print(os.environ['MUJOCO_GL'])", _clean_env())
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "glfw"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS-specific error")
def test_import_sim_on_mac_with_egl_fails_clearly() -> None:
    env = _clean_env()
    env["MUJOCO_GL"] = "egl"
    proc = _run("import robosearch.sim", env)
    assert proc.returncode != 0
    assert "EGL does not exist on macOS" in proc.stderr


def test_import_mujoco_returns_configured_module() -> None:
    code = (
        "import os, sys\n"
        "from robosearch.sim import import_mujoco\n"
        "m = import_mujoco()\n"
        "print(m.__name__, m is sys.modules['mujoco'], os.environ['MUJOCO_GL'])\n"
    )
    proc = _run(code, _clean_env())
    assert proc.returncode == 0, proc.stderr
    name, same, gl = proc.stdout.split()
    assert (name, same) == ("mujoco", "True")
    assert gl in {"glfw", "egl", "osmesa"}
    if sys.platform == "darwin":
        assert gl == "glfw"


def test_import_mujoco_in_process() -> None:
    module = import_mujoco()
    assert module.__name__ == "mujoco"
    assert os.environ["MUJOCO_GL"] in {"glfw", "egl", "osmesa"}


# ------------------------------------------------------------------- P0-27 hardening
def _patch_gpu_probes(
    monkeypatch: pytest.MonkeyPatch, *, present: set[str], render_nodes: list[str]
) -> list[str]:
    globbed: list[str] = []

    def fake_exists(path: str | os.PathLike[str]) -> bool:
        return os.fspath(path) in present

    def fake_glob(pattern: str, **_: object) -> list[str]:
        globbed.append(pattern)
        return list(render_nodes)

    monkeypatch.setattr(os.path, "exists", fake_exists)
    monkeypatch.setattr(glob, "glob", fake_glob)
    return globbed


def test_detect_gpu_dri_render_node_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    from robosearch.sim import detect_gpu

    globbed = _patch_gpu_probes(monkeypatch, present=set(), render_nodes=["/dev/dri/renderD128"])
    assert detect_gpu() is True
    assert globbed == ["/dev/dri/renderD*"]


def test_detect_gpu_false_without_any_device(monkeypatch: pytest.MonkeyPatch) -> None:
    from robosearch.sim import detect_gpu

    globbed = _patch_gpu_probes(monkeypatch, present=set(), render_nodes=[])
    assert detect_gpu() is False
    assert globbed == ["/dev/dri/renderD*"]


@pytest.mark.parametrize("node", ["/dev/nvidiactl", "/proc/driver/nvidia"])
def test_detect_gpu_nvidia_branches(monkeypatch: pytest.MonkeyPatch, node: str) -> None:
    from robosearch.sim import detect_gpu

    _patch_gpu_probes(monkeypatch, present={node}, render_nodes=[])
    assert detect_gpu() is True


def test_linux_egl_choice_driven_by_render_node(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_gpu_probes(monkeypatch, present=set(), render_nodes=["/dev/dri/renderD129"])
    assert configure_mujoco_gl({}, platform="linux") == "egl"
    _patch_gpu_probes(monkeypatch, present=set(), render_nodes=[])
    assert configure_mujoco_gl({}, platform="linux") == "osmesa"


def test_import_mujoco_configures_when_env_was_cleared(monkeypatch: pytest.MonkeyPatch) -> None:
    """GL11: ``import_mujoco`` must not rely on the import-time call having run."""
    monkeypatch.setenv("MUJOCO_GL", "glfw")  # registers undo -> restored to its prior state
    monkeypatch.delenv("MUJOCO_GL")
    assert "MUJOCO_GL" not in os.environ
    module = import_mujoco()
    assert module.__name__ == "mujoco"
    assert os.environ["MUJOCO_GL"] in {"glfw", "egl", "osmesa"}
    if sys.platform == "darwin":
        assert os.environ["MUJOCO_GL"] == "glfw"


def test_import_mujoco_configures_when_import_time_call_was_skipped() -> None:
    code = (
        "import os, sys\n"
        "import robosearch.sim as sim\n"
        "del os.environ['MUJOCO_GL']\n"  # simulate: the import-time call never happened
        "assert 'mujoco' not in sys.modules\n"
        "sim.import_mujoco()\n"
        "print(os.environ['MUJOCO_GL'], 'mujoco' in sys.modules)\n"
    )
    proc = _run(code, _clean_env())
    assert proc.returncode == 0, proc.stderr
    gl, imported = proc.stdout.split()
    assert imported == "True"
    assert gl in {"glfw", "egl", "osmesa"}


def test_import_mujoco_rejects_bad_env_before_importing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MUJOCO_GL", "bogus")
    with pytest.raises(ValueError, match="unsupported MUJOCO_GL"):
        import_mujoco()


# ------------------------------------------------------------------- P1-10 / ADR-0007: cgl opt-in
def test_darwin_accepts_explicit_cgl_without_rewriting() -> None:
    env = {"MUJOCO_GL": "cgl"}
    assert configure_mujoco_gl(env, platform="darwin") == "cgl"
    assert env == {"MUJOCO_GL": "cgl"}


def test_cgl_is_never_chosen_automatically() -> None:
    for platform in ("darwin", "linux", "win32"):
        env: dict[str, str] = {}
        assert configure_mujoco_gl(env, platform=platform, has_gpu=False) != "cgl"
        assert env["MUJOCO_GL"] != "cgl"


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_cgl_is_rejected_off_macos(platform: str) -> None:
    env = {"MUJOCO_GL": "cgl"}
    with pytest.raises(ValueError, match="cgl"):
        configure_mujoco_gl(env, platform=platform, has_gpu=True)
    assert env == {"MUJOCO_GL": "cgl"}


def test_darwin_still_rejects_egl_and_osmesa_with_cgl_hint() -> None:
    with pytest.raises(ValueError, match="cgl"):
        configure_mujoco_gl({"MUJOCO_GL": "egl"}, platform="darwin")


def test_darwin_default_stays_glfw_and_empty_cgl_value_is_unset() -> None:
    env = {"MUJOCO_GL": ""}
    assert configure_mujoco_gl(env, platform="darwin") == "glfw"


@pytest.mark.skipif(sys.platform != "darwin", reason="cgl is a macOS backend")
def test_import_mujoco_works_with_explicit_cgl_on_mac() -> None:
    env = _clean_env()
    env["MUJOCO_GL"] = "cgl"
    code = (
        "import os\n"
        "from robosearch.sim import import_mujoco\n"
        "m = import_mujoco()\n"
        "print(m.__name__, os.environ['MUJOCO_GL'])\n"
    )
    proc = _run(code, env)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["mujoco", "cgl"]
