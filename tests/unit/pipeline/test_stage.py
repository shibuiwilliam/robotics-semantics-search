"""Run-id / index-name validation and the LATEST handling of the shared stage plumbing."""

from __future__ import annotations

from pathlib import Path

import pytest

from robosearch.pipeline._stage import (
    _restore_latest,  # pyright: ignore[reportPrivateUsage]
    check_name,
    open_stage_manifest,
    resolve_source_run,
)
from robosearch.storage.run_manifest import LATEST_NAME

pytestmark = pytest.mark.unit

BAD_NAMES = [
    "",
    "a/b",
    "/abs",
    "a/../../escape",
    "..",
    ".",
    "../x",
    "a\\b",
    ".hidden",
    "-dash-first",
    "with space",
    "latest",
    "LATEST",
    "Latest",
    "events.jsonl",
    "EVENTS.JSONL",
    "manifest.json",
    "a" * 129,
    "a\nb",
    "ünï",
]


@pytest.mark.parametrize("name", BAD_NAMES)
def test_check_name_refuses_unsafe_names(name: str) -> None:
    with pytest.raises(ValueError, match="invalid index name"):
        check_name(name, "index name")


@pytest.mark.parametrize("name", ["a", "bench-small", "unit.index_1", "A" * 128, "9x"])
def test_check_name_accepts_plain_names(name: str) -> None:
    assert check_name(name, "run id") == name


def test_check_name_refusal_names_the_kind() -> None:
    with pytest.raises(ValueError, match="invalid run id"):
        check_name("../x", "run id")


def test_resolve_source_run_validates_explicit_ids(tmp_path: Path) -> None:
    assert resolve_source_run(tmp_path, "bench-small") == "bench-small"
    for bad in ("../x", "a/b", "events.jsonl"):
        with pytest.raises(ValueError, match="invalid run id"):
            resolve_source_run(tmp_path, bad)


def test_latest_strips_stage_prefixes_but_never_down_to_nothing(tmp_path: Path) -> None:
    latest = tmp_path / LATEST_NAME
    for run in ("index-annotate-pass2-src", "annotate-", "pass2-"):
        (tmp_path / run).mkdir()
    latest.write_text("index-annotate-pass2-src\n", encoding="utf-8")
    assert resolve_source_run(tmp_path, "latest") == "src"
    # a bare prefix is a (silly but valid) run id: it must not be stripped to the empty string
    latest.write_text("annotate-\n", encoding="utf-8")
    assert resolve_source_run(tmp_path, "latest") == "annotate-"
    latest.write_text("pass2-\n", encoding="utf-8")
    assert resolve_source_run(tmp_path, "latest") == "pass2-"


def test_latest_pointing_at_an_unsafe_name_is_refused(tmp_path: Path) -> None:
    (tmp_path / LATEST_NAME).write_text("annotate-../x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid run id"):
        resolve_source_run(tmp_path, "latest")


def test_stage_manifest_restores_latest_and_respects_a_concurrent_mover(tmp_path: Path) -> None:
    latest = tmp_path / LATEST_NAME
    latest.write_text("pass1-src\n", encoding="utf-8")
    manifest = open_stage_manifest(
        tmp_path, "annotate", "annotate-src-abc", {"k": 1}, max_attempts=2
    )
    manifest.close()
    assert latest.read_text(encoding="utf-8").strip() == "pass1-src"  # not stolen
    # no LATEST before: none is left behind either
    other = tmp_path / "sub"
    other.mkdir()
    open_stage_manifest(other, "annotate", "annotate-src-abc", {"k": 1}, max_attempts=2).close()
    assert not (other / LATEST_NAME).exists()


def test_restore_latest_leaves_a_pointer_that_someone_else_moved(tmp_path: Path) -> None:
    latest = tmp_path / LATEST_NAME
    latest.write_text("other-run\n", encoding="utf-8")
    _restore_latest(tmp_path, "pass1-src", "annotate-src-abc")  # LATEST is no longer ours
    assert latest.read_text(encoding="utf-8").strip() == "other-run"
    latest.write_text("annotate-src-abc\n", encoding="utf-8")
    _restore_latest(tmp_path, "pass1-src", "annotate-src-abc")  # ours: put the old one back
    assert latest.read_text(encoding="utf-8").strip() == "pass1-src"
