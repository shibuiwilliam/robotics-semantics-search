"""ADR-0017 end to end: a scheduled run reproduces the manual smoke pipeline.

Run A is the four ``robosearch`` commands typed here; run B is one tick of the Dagster schedule of
``configs/orchestration/smoke.yaml`` (4 episodes, 1 rendered) against a persistent instance in
another data directory; run C is the negative control (another seed). Real subprocesses, real
Pass 1 workers and renderer (Pass 2 needs the logged-in GUI session), mock embedding providers, no
daemon, no webserver. Every process gets a decoy ``HOME`` and a socket guard that refuses and
records non-loopback connections. Run it under the heavy-job lock; the orchestrated processes use
a lock file of their own (the wrapper holds the real one)::

    uv run --no-sync python scripts/heavy_lock.py --timeout 3600 -- \\
        uv run --no-sync pytest tests/integration/test_orchestration.py -q -s
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch.storage.run_manifest import read_run_summary

pytest.importorskip("dagster")

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = "configs/orchestration/smoke.yaml"
RUN = "orchestration-smoke"
STAGES = ["pass1", "pass2", "annotate", "index"]
TICK_TIME = "2026-11-30T03:00:00+00:00"

_PROVIDERS = textwrap.dedent(
    """
    text_embed:  {tier: mock, provider: mock, dims: 48}
    video_embed: {tier: mock, provider: mock, dims: 64}
    ts_embed:    {tier: mock, provider: mock, dims: 80}
    captioner:   {tier: mock, provider: mock}
    router_llm:  {tier: mock, provider: mock}
    judge:       {tier: mock, provider: mock}
    """
)

# imported automatically at interpreter start by every process that has it on PYTHONPATH
_SOCKET_GUARD = textwrap.dedent(
    """
    import os, socket

    _log = os.environ["ROBOSEARCH_TEST_NETWORK_LOG"]
    open(_log + ".loaded", "a").write(str(os.getpid()) + "\\n")

    def _check(family, address):
        if family in (socket.AF_INET, socket.AF_INET6):
            host = str(address[0])
            if not (host.startswith("127.") or host in ("::1", "localhost")):
                open(_log, "a").write(repr(address) + "\\n")
                raise OSError("non-loopback connection refused by the test guard")

    _connect, _connect_ex = socket.socket.connect, socket.socket.connect_ex
    _getaddrinfo = socket.getaddrinfo

    def connect(self, address):
        _check(self.family, address)
        return _connect(self, address)

    def connect_ex(self, address):
        _check(self.family, address)
        return _connect_ex(self, address)

    def getaddrinfo(host, *args, **kwargs):
        if host not in (None, "localhost", "127.0.0.1", "::1"):
            open(_log, "a").write("dns " + repr(host) + "\\n")
        return _getaddrinfo(host, *args, **kwargs)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.getaddrinfo = getaddrinfo
    """
)


class World:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.home = root / "decoy-home"
        self.network_log = root / "network.log"
        guard = root / "guard"
        for directory in (self.home, guard):
            directory.mkdir()
        (guard / "sitecustomize.py").write_text(_SOCKET_GUARD, encoding="utf-8")
        providers = root / "providers.yaml"
        providers.write_text(_PROVIDERS, encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DAGSTER_", "ROBOSEARCH_"))}
        env.update(
            HOME=str(self.home),
            XDG_CACHE_HOME=str(root / "xdg"),
            PYTHONPATH=str(guard),
            HF_HUB_OFFLINE="1",
            ROBOSEARCH_ENV_FILE="",
            ROBOSEARCH_WORKERS="2",
            ROBOSEARCH_PROVIDERS_CONFIG_PATH=str(providers),
            ROBOSEARCH_HEAVY_LOCK=str(root / "heavy-lock" / "heavy.lock"),
            ROBOSEARCH_TEST_NETWORK_LOG=str(self.network_log),
        )
        self.env = env

    def python(self, *args: str, expect: int = 0) -> subprocess.CompletedProcess[str]:
        started = time.perf_counter()
        done = subprocess.run(
            [sys.executable, *args],
            cwd=REPO_ROOT,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        print(f"[{time.perf_counter() - started:5.1f} s] exit {done.returncode}: {' '.join(args)}")
        assert done.returncode == expect, (done.stdout[-3000:], done.stderr[-6000:])
        return done

    def cli(self, data: Path, *args: str) -> subprocess.CompletedProcess[str]:
        return self.python("-m", "robosearch.cli", "--data-dir", str(data), "--workers", "2", *args)

    def orchestrate(self, *args: str, expect: int = 0) -> dict[str, Any]:
        done = self.python("-m", "robosearch.orchestration", *args, "--json", expect=expect)
        body: dict[str, Any] = json.loads(done.stdout)
        return body

    def compare(
        self, a: Path, b: Path, codes_a: Sequence[int], codes_b: Sequence[int], *, expect: int
    ) -> dict[str, Any]:
        return self.orchestrate(
            "compare",
            "--config",
            CONFIG,
            "--data-dir-a",
            str(a),
            "--data-dir-b",
            str(b),
            "--exit-codes-a",
            ",".join(map(str, codes_a)),
            "--exit-codes-b",
            ",".join(map(str, codes_b)),
            expect=expect,
        )


def _manual_run(world: World, data: Path) -> list[int]:
    """The four commands of the smoke pipeline, typed out."""
    commands = [
        ["pass1", "--config", "configs/sim/pass1/smoke.yaml", "--episodes", "4", "--seed", "1",
         "--run-id", RUN],
        ["pass2", "--run-id", RUN, "--max-render", "1"],
        ["annotate", "--run-id", RUN],
        ["index", "--run-id", RUN, "--backend", "local", "--index-name", RUN],
    ]  # fmt: skip
    return [world.cli(data, *command).returncode for command in commands]


def _stage_codes(summary: dict[str, Any]) -> list[int]:
    assert summary["success"], summary
    assert [s["stage"] for s in summary["stages"]] == STAGES
    assert [s["status"] for s in summary["stages"]] == ["success"] * 4
    return [s["exit_code"] for s in summary["stages"]]


def _tails(summary: dict[str, Any]) -> dict[str, str]:
    return {s["stage"]: "\n".join(s["output_tail"]) for s in summary["stages"]}


def _lake_state(data: Path) -> dict[str, tuple[str, int]]:
    """``file -> (sha256, mtime_ns)`` of every lake file (lock files excluded)."""
    state: dict[str, tuple[str, int]] = {}
    for path in sorted((data / "lake").rglob("*")):
        if path.is_file() and not path.name.endswith(".lock"):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            state[path.relative_to(data).as_posix()] = (digest, path.stat().st_mtime_ns)
    return state


def _assert_telemetry_off(world: World, data: Path) -> None:
    dagster_home = data / "dagster"
    instance = yaml.safe_load((dagster_home / "dagster.yaml").read_text(encoding="utf-8"))
    assert instance["telemetry"] == {"enabled": False}
    for root in (dagster_home, world.home):
        assert not list(root.rglob(".telemetry")), root.name
        assert not list(root.rglob("event.log")), root.name
    assert not (world.home / ".dagster").exists()


def _assert_nothing_absolute_persisted(data: Path) -> None:
    files = [p for p in (data / "dagster").rglob("*") if p.is_file()]
    assert any(p.name == "runs.db" for p in files)  # a persistent instance
    for path in files:
        content = path.read_bytes()
        for needle in (str(data), str(REPO_ROOT), str(Path.home())):
            assert needle.encode() not in content, (path.name, needle)


@pytest.mark.timeout(900)
def test_a_scheduled_run_reproduces_the_manual_smoke_pipeline(tmp_path: Path) -> None:
    config = yaml.safe_load((REPO_ROOT / CONFIG).read_text(encoding="utf-8"))
    assert (config["run_id"], config["index"]["index_name"]) == (RUN, RUN)
    assert (config["pass1"]["episodes"], config["pass2"]["max_render"]) == (4, 1)
    world = World(tmp_path)
    manual, scheduled, control = tmp_path / "a", tmp_path / "b", tmp_path / "c"

    # -- run A: typed manually
    codes_a = _manual_run(world, manual)

    # -- run B: one schedule tick
    tick = world.orchestrate(
        "tick", "--config", CONFIG, "--data-dir", str(scheduled), "--workers", "2",
        "--at", TICK_TIME,
    )  # fmt: skip
    assert tick["run_requests"] == 1
    assert tick["telemetry_enabled"] is False and tick["nux_enabled"] is False
    codes_b = _stage_codes(tick)
    # stage order, from the run manifests the stages themselves created
    ledgers = [
        scheduled / "runs" / RUN,
        scheduled / "runs" / f"pass2-{RUN}",
        next((scheduled / "runs").glob(f"annotate-{RUN}-*")),
        scheduled / "runs" / f"index-{RUN}",
    ]
    created = [read_run_summary(path).meta.created for path in ledgers]
    assert created == sorted(created)
    assert "rendered: 1 of 1 selected" in _tails(tick)["pass2"]
    _assert_telemetry_off(world, scheduled)
    _assert_nothing_absolute_persisted(scheduled)

    # -- the equality definition of the ADR
    report = world.compare(manual, scheduled, codes_a, codes_b, expect=0)
    assert report["verdict"] == "equal", report
    assert report["differences"] == [] and report["mock_embeddings"] is True
    assert report["segments_a"] == report["segments_b"] > 0
    vectors = report["vector_max_abs_diff"]
    assert {"text_emb", "motion_sensor_emb_canonical", "video_emb_wrist"} <= set(vectors)
    assert set(vectors.values()) == {0.0}
    for data in (manual, scheduled):
        assert len(list((data / "lake" / "episodes").rglob("*.mp4"))) == 2  # one episode, 2 cams

    # -- a repeated scheduled run does no work
    before = _lake_state(scheduled)
    again = world.orchestrate(
        "tick", "--config", CONFIG, "--data-dir", str(scheduled), "--workers", "2",
        "--at", TICK_TIME,
    )  # fmt: skip
    codes_again = _stage_codes(again)
    assert again["dagster_run_id"] != tick["dagster_run_id"]
    tails = _tails(again)
    assert "(simulated 0, recovered 0)" in tails["pass1"]
    assert "rendered: 0 of " in tails["pass2"] and "frames: 0 " in tails["pass2"]
    # "recovered" = the record was already there: nothing was annotated
    assert "annotated 0," in tails["annotate"] and "segments: " in tails["annotate"]
    assert "(0 written now" in tails["annotate"]
    assert "indexed 0, already done" in tails["index"]
    assert "segments: 0 fed now" in tails["index"]
    assert _lake_state(scheduled) == before  # no lake file rewritten
    unchanged = world.compare(manual, scheduled, codes_a, codes_again, expect=0)
    assert unchanged["verdict"] == "equal" and unchanged["segments_b"] == report["segments_b"]
    _assert_telemetry_off(world, scheduled)

    # -- negative control: another seed must be reported unequal
    other = yaml.safe_load((REPO_ROOT / CONFIG).read_text(encoding="utf-8"))
    other["pass1"]["seed"] = 2
    other_config = tmp_path / "other-seed.yaml"
    other_config.write_text(
        yaml.safe_dump(other),  # pyright: ignore[reportUnknownMemberType]
        encoding="utf-8",
    )
    run = world.orchestrate(
        "run", "--config", str(other_config), "--data-dir", str(control), "--workers", "2"
    )
    assert run["run_requests"] is None
    codes_c = _stage_codes(run)
    unequal = world.compare(manual, control, codes_a, codes_c, expect=1)
    assert unequal["verdict"] == "unequal"
    assert any("fingerprint" in line for line in unequal["differences"]), unequal
    _assert_telemetry_off(world, control)

    # -- no process tried to leave the machine, and the guard really was in them
    assert Path(f"{world.network_log}.loaded").stat().st_size > 0
    attempts = world.network_log.read_text(encoding="utf-8") if world.network_log.exists() else ""
    assert attempts == ""
