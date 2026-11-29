"""``PROMOTED.json``: the contract fixtures, the seal, refused writes and atomicity (D-7)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._promotion.errors import (
    PointerConflictError,
    PointerError,
    PromotionBusyError,
)
from robosearch.ltr._promotion.paths import PromotionPaths
from robosearch.ltr._promotion.pointer import (
    Evidence,
    ModelBlock,
    Pointer,
    build_pointer,
    pointer_sha256_of,
    promotion_lock,
    read_pointer,
    write_pointer,
)
from robosearch.schemas import RankingProfile
from robosearch.settings import Settings

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
FIXTURES = REPO / "tests" / "fixtures" / "phase4"
ANOMALY = RankingProfile.sensor_anomaly_debug
NOW = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


def _paths(tmp_path: Path) -> PromotionPaths:
    return PromotionPaths.from_settings(Settings(data_dir=tmp_path / "data"))


def _block(letter: str) -> ModelBlock:
    return ModelBlock(
        f"20261129T000000000000Z-{letter * 12}",
        letter * 64,
        letter * 64,
        None,
        Evidence(
            kind="adr-0012-evidence",
            run_id="p3-eval-x",
            report_sha256="9" * 64,
            eval_set_id=None,
            look_no=None,
            fresh=False,
            rrf_verdict="PASS",
        ),
    )


def _place(paths: PromotionPaths, profile: RankingProfile, data: bytes) -> None:
    path = paths.pointer(profile)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.mark.parametrize(
    ("name", "profile"),
    [
        ("pointer_promoted.json", ANOMALY),
        ("pointer_demoted.json", RankingProfile.training_data_mining),
    ],
)
def test_the_contract_fixtures_read_and_reseal_to_themselves(
    tmp_path: Path, name: str, profile: RankingProfile
) -> None:
    raw = (FIXTURES / name).read_bytes()
    paths = _paths(tmp_path)
    _place(paths, profile, raw)
    read = read_pointer(paths.models, profile)
    assert read.status == "ok", read.reason
    assert read.pointer is not None
    dumped = read.pointer.model_dump(mode="json", by_alias=True)
    assert dumped == json.loads(raw)
    assert pointer_sha256_of(dumped) == read.pointer.pointer_sha256


def _mutate(body: dict[str, Any], key: str, value: object, *, reseal: bool) -> bytes:
    body[key] = value
    if reseal:
        body["pointer_sha256"] = pointer_sha256_of(body)
    return json.dumps(body).encode()


@pytest.mark.parametrize(
    ("key", "value", "reseal", "needle"),
    [
        ("action", "rollback", False, "pointer_sha256"),
        ("schema", "robosearch-promoted-v2", True, "schema"),
        ("profile", "scene_discovery", True, "experiment_id"),
        ("extra", 1, True, "invalid"),
        ("version", None, True, "invalid"),
        ("version", "../../etc", True, "invalid"),
        ("model_sha256", "z" * 64, True, "invalid"),
        ("written_at", "2026-11-29T08:00:00Z", True, "invalid"),
        ("demotions", None, True, "invalid"),
    ],
)
def test_a_damaged_pointer_is_invalid_not_absent(
    tmp_path: Path, key: str, value: object, reseal: bool, needle: str
) -> None:
    body = json.loads((FIXTURES / "pointer_promoted.json").read_bytes())
    paths = _paths(tmp_path)
    _place(paths, ANOMALY, _mutate(body, key, value, reseal=reseal))
    read = read_pointer(paths.models, ANOMALY)
    assert (read.status, read.pointer) == ("invalid", None)
    assert read.digest is not None and needle in (read.reason or "")
    assert str(tmp_path) not in (read.reason or "")


def test_a_missing_key_wrong_profile_garbage_and_directory_are_invalid(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    assert read_pointer(paths.models, ANOMALY).status == "absent"
    body = json.loads((FIXTURES / "pointer_promoted.json").read_bytes())
    del body["override"]
    body["pointer_sha256"] = pointer_sha256_of(body)
    for data in (json.dumps(body).encode(), b"{", b"[]", b"", b"\xff\xfe"):
        _place(paths, ANOMALY, data)
        assert read_pointer(paths.models, ANOMALY).status == "invalid", data
    other = (FIXTURES / "pointer_demoted.json").read_bytes()
    _place(paths, ANOMALY, other)
    read = read_pointer(paths.models, ANOMALY)
    assert read.status == "invalid" and "training_data_mining" in (read.reason or "")
    paths.pointer(ANOMALY).unlink()
    paths.pointer(ANOMALY).mkdir()
    assert read_pointer(paths.models, ANOMALY).status == "invalid"
    paths.pointer(ANOMALY).rmdir()
    paths.pointer(ANOMALY).symlink_to(tmp_path / "gone")
    assert read_pointer(paths.models, ANOMALY).status == "invalid"


def test_evidence_and_block_rules() -> None:
    with pytest.raises(ValueError, match="never fresh"):
        Evidence(
            kind="adr-0012-evidence",
            run_id="r",
            report_sha256="1" * 64,
            eval_set_id=None,
            look_no=None,
            fresh=True,
            rrf_verdict="PASS",
        )
    with pytest.raises(ValueError, match="eval_set_id"):
        Evidence(
            kind="promotion-gate",
            run_id="r",
            report_sha256="1" * 64,
            eval_set_id=None,
            look_no=1,
            fresh=True,
            rrf_verdict="PASS",
        )
    with pytest.raises(PointerError, match="timezone"):
        build_pointer(ANOMALY, "rollback", served=None, written_at=datetime(2026, 1, 1))


def test_write_is_refused_when_the_file_changed_since_it_was_read(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    first = build_pointer(ANOMALY, "bootstrap", served=_block("a"), written_at=NOW)
    second = build_pointer(ANOMALY, "rollback", served=None, written_at=NOW)
    with promotion_lock(paths, timeout_sec=1) as lock:
        digest = write_pointer(lock, first, expected_digest=None)
        assert read_pointer(paths.models, ANOMALY).digest == digest
        with pytest.raises(PointerConflictError):
            write_pointer(lock, second, expected_digest=None)
        with pytest.raises(PointerConflictError):
            write_pointer(lock, second, expected_digest="0" * 64)
        assert read_pointer(paths.models, ANOMALY).pointer == first
        write_pointer(lock, second, expected_digest=digest)
    assert read_pointer(paths.models, ANOMALY).pointer == second
    assert [p.name for p in paths.pointer(ANOMALY).parent.iterdir()] == ["PROMOTED.json"]


def test_a_failure_before_the_replace_keeps_the_old_pointer_and_no_temp_file(
    tmp_path: Path,
) -> None:
    paths = _paths(tmp_path)
    first = build_pointer(ANOMALY, "bootstrap", served=_block("a"), written_at=NOW)

    def boom() -> None:
        raise OSError("disk full")

    with promotion_lock(paths, timeout_sec=1) as lock:
        digest = write_pointer(lock, first, expected_digest=None)
        with pytest.raises(OSError, match="disk full"):
            write_pointer(
                lock,
                build_pointer(ANOMALY, "rollback", served=None, written_at=NOW),
                expected_digest=digest,
                before_replace=boom,
            )
    assert read_pointer(paths.models, ANOMALY).pointer == first
    assert [p.name for p in paths.pointer(ANOMALY).parent.iterdir()] == ["PROMOTED.json"]


def test_a_tampered_seal_is_never_written(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    pointer = build_pointer(ANOMALY, "bootstrap", served=_block("a"), written_at=NOW)
    forged: Pointer = pointer.model_copy(update={"action": "promotion"})
    with promotion_lock(paths, timeout_sec=1) as lock, pytest.raises(PointerError, match="seal"):
        write_pointer(lock, forged, expected_digest=None)
    assert read_pointer(paths.models, ANOMALY).status == "absent"


def test_the_lock_is_exclusive_across_holders(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    with (
        promotion_lock(paths, timeout_sec=1),
        pytest.raises(PromotionBusyError),
        promotion_lock(paths, timeout_sec=0.05),
    ):
        raise AssertionError("two holders")
    with promotion_lock(paths, timeout_sec=0.05):
        pass


_WRITER = """
from datetime import UTC, datetime
from pathlib import Path
from robosearch.ltr._promotion.pointer import (
    build_pointer, promotion_lock, read_pointer, write_pointer)
from robosearch.ltr._promotion.paths import PromotionPaths
from robosearch.settings import Settings
from tests.unit.ltr.test_promotion_pointer import ANOMALY, _block

paths = PromotionPaths.from_settings(Settings(data_dir=Path({data!r})))
pointers = [build_pointer(ANOMALY, "bootstrap", served=_block(c)) for c in "ab"]
i = 0
with promotion_lock(paths, timeout_sec=5) as lock:
    while True:
        digest = read_pointer(paths.models, ANOMALY).digest
        write_pointer(lock, pointers[i % 2], expected_digest=digest)
        i += 1
        if i == 3:
            print("ready", flush=True)
"""


def test_the_pointer_is_whole_after_sigkill_at_any_moment(tmp_path: Path) -> None:
    data = tmp_path / "data"
    paths = _paths(tmp_path)
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    for delay in (0.0, 0.003, 0.011, 0.027):
        process = subprocess.Popen(
            [sys.executable, "-c", _WRITER.format(data=str(data))],
            cwd=REPO,
            env=env,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert process.stdout is not None
            assert process.stdout.readline().strip() == "ready"
            time.sleep(delay)
        finally:
            process.kill()
            process.wait(timeout=30)
            if process.stdout is not None:
                process.stdout.close()
        read = read_pointer(paths.models, ANOMALY)
        assert read.status == "ok", read.reason
        assert read.pointer is not None and read.pointer.version is not None
        # the dead holder's lock is free again
        with promotion_lock(paths, timeout_sec=5):
            pass
