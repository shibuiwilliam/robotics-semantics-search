"""Device resolution (P0-06): lazy torch, auto order, unavailable errors, no env side effects."""

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from robosearch.providers.device import configure_torch_env, resolve_device
from robosearch.schemas.errors import ProviderUnavailableError
from robosearch.settings import DeviceChoice

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]

REAL_TORCH = os.environ.get("PYTEST_REAL_TORCH") == "1"
needs_real_torch = pytest.mark.skipif(
    not REAL_TORCH,
    reason="cold `import torch` costs ~10 s; set PYTEST_REAL_TORCH=1 to run against real torch "
    "(the fake-torch tests below are the default proof)",
)


def _fake_torch(*, cuda: bool, mps: bool) -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.cuda = types.SimpleNamespace(is_available=lambda: cuda)  # pyright: ignore[reportAttributeAccessIssue]  # fake torch
    mod.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps))  # pyright: ignore[reportAttributeAccessIssue]  # fake torch
    return mod


def test_import_does_not_import_torch_or_touch_env() -> None:
    code = (
        "import os, sys\n"
        "os.environ.pop('PYTORCH_ENABLE_MPS_FALLBACK', None)\n"
        "import robosearch.providers.device as d\n"
        "assert d.resolve_device.__name__ == 'resolve_device'\n"
        "print('torch' in sys.modules, 'PYTORCH_ENABLE_MPS_FALLBACK' in os.environ)\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_ENABLE_MPS_FALLBACK"}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
        cwd=ROOT,
        timeout=60,
    )
    assert proc.stdout.strip() == "False False"


def test_cpu_never_imports_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)  # any import would raise ImportError
    assert resolve_device(DeviceChoice.CPU) == "cpu"


def test_cpu_resolution_imports_no_torch_in_a_fresh_process() -> None:
    code = (
        "import sys\n"
        "from robosearch.providers.device import resolve_device\n"
        "from robosearch.settings import DeviceChoice\n"
        "print(resolve_device(DeviceChoice.CPU), 'torch' in sys.modules)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
        timeout=60,
    )
    assert proc.stdout.strip() == "cpu False"


@needs_real_torch
def test_real_machine_resolution() -> None:
    torch = pytest.importorskip("torch")
    auto = resolve_device(DeviceChoice.AUTO)
    cuda_ok = bool(torch.cuda.is_available())
    mps_ok = bool(torch.backends.mps.is_available())
    assert auto == ("cuda" if cuda_ok else "mps" if mps_ok else "cpu")
    if sys.platform == "darwin":
        assert auto in {"mps", "cpu"}
        assert not cuda_ok
        with pytest.raises(ProviderUnavailableError):
            resolve_device(DeviceChoice.CUDA)
        if mps_ok:
            assert resolve_device(DeviceChoice.MPS) == "mps"
    assert resolve_device(DeviceChoice.CPU) == "cpu"


@needs_real_torch
def test_explicit_cuda_raises_on_this_machine() -> None:
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("CUDA machine")
    with pytest.raises(ProviderUnavailableError, match="cuda"):
        resolve_device(DeviceChoice.CUDA)


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_priority_with_fake_torch(
    monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool, expected: str
) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=cuda, mps=mps))
    assert resolve_device(DeviceChoice.AUTO) == expected


def test_explicit_unavailable_with_fake_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=False, mps=True))
    assert resolve_device(DeviceChoice.MPS) == "mps"
    with pytest.raises(ProviderUnavailableError):
        resolve_device(DeviceChoice.CUDA)
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=True, mps=False))
    assert resolve_device(DeviceChoice.CUDA) == "cuda"
    with pytest.raises(ProviderUnavailableError):
        resolve_device(DeviceChoice.MPS)


def test_torch_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    assert resolve_device(DeviceChoice.AUTO) == "cpu"
    for choice in (DeviceChoice.MPS, DeviceChoice.CUDA):
        with pytest.raises(ProviderUnavailableError, match="not installed"):
            resolve_device(choice)


def test_configure_torch_env_sets_default_without_overriding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # setenv first: monkeypatch only records an undo entry for a variable that exists or is touched
    # via setenv, so a bare delenv(raising=False) on an ABSENT variable would let
    # configure_torch_env() leak PYTORCH_ENABLE_MPS_FALLBACK=1 past this test (found by G0).
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "placeholder")
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK")
    configure_torch_env()
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    configure_torch_env()
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
