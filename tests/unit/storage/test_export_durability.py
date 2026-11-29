"""The archive is durable before it is published, and destination write failures are told apart
from unreadable lake data (review RV-4 A)."""

from __future__ import annotations

import errno
import os
import stat
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

import pytest

from robosearch.storage import export as export_module
from robosearch.storage import video_io
from robosearch.storage.export import (
    DatasetExporter,
    ExportError,
    ExportErrorKind,
    ExportFormat,
    ExportRequest,
)
from tests.integration.contract_support import episode_id_of
from tests.unit.storage.export_support import exporter, plant_episode, segment_id

pytestmark = pytest.mark.unit

ALL = tuple(ExportFormat)


@pytest.fixture
def lake(tmp_path: Path) -> Path:
    root = tmp_path / "lake"
    plant_episode(root, 0, steps=1500)
    return root


def whole(fmt: ExportFormat = ExportFormat.parquet) -> ExportRequest:
    return ExportRequest(fmt, episode_ids=(episode_id_of(0),))


def window(fmt: ExportFormat = ExportFormat.parquet) -> ExportRequest:
    return ExportRequest(fmt, segment_ids=(segment_id(0, 1),))  # re-encoded clips


def refused(made: DatasetExporter, wanted: ExportRequest) -> ExportError:
    with pytest.raises(ExportError) as caught:
        made.export(wanted)
    return caught.value


def assert_disk_full(tmp_path: Path, error: ExportError) -> None:
    assert (error.kind, error.code) == (ExportErrorKind.storage_full, "export_storage_full")
    assert "disk full" in error.detail and str(tmp_path) not in str(error)
    assert list((tmp_path / "exports").iterdir()) == []


def no_space(number: int = errno.ENOSPC) -> OSError:
    return OSError(number, os.strerror(number))


# ------------------------------------------------------------------------------- durability
def test_the_archive_is_synced_before_the_rename_and_the_directory_after_it(
    tmp_path: Path, lake: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exports = tmp_path / "exports"
    events: list[tuple[str, bool]] = []  # (kind, was the archive already published)
    real = os.fsync

    def spy(fd: int) -> None:
        kind = "directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"
        events.append((kind, any(exports.glob("*.zip"))))
        real(fd)

    monkeypatch.setattr(export_module.os, "fsync", spy)
    result = exporter(tmp_path).export(whole())
    assert events == [("file", False), ("directory", True)]
    assert (exports / f"{result.export_id}.zip").stat().st_size == result.archive_bytes


@pytest.mark.parametrize(
    ("number", "kind", "code"),
    [
        (errno.EIO, ExportErrorKind.source, "export_failed"),
        (errno.ENOSPC, ExportErrorKind.storage_full, "export_storage_full"),
    ],
)
@pytest.mark.parametrize("target", ["file", "directory"])
def test_a_failed_sync_publishes_nothing(
    tmp_path: Path,
    lake: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    number: int,
    kind: ExportErrorKind,
    code: str,
) -> None:
    real = os.fsync

    def failing(fd: int) -> None:
        found = "directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"
        if found == target:
            raise no_space(number)
        real(fd)

    monkeypatch.setattr(export_module.os, "fsync", failing)
    error = refused(exporter(tmp_path), whole())
    assert (error.kind, error.code) == (kind, code)
    assert list((tmp_path / "exports").iterdir()) == []


# ------------------------------------------------------------------------------- disk full
Opener = Callable[..., IO[Any]]


def failing_open(
    monkeypatch: pytest.MonkeyPatch, match: Callable[[Path, str], bool], error: OSError
) -> None:
    real: Opener = Path.open

    def opened(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> IO[Any]:
        if match(self, mode):
            raise error
        return real(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)


@pytest.mark.parametrize("number", [errno.ENOSPC, errno.EDQUOT])
@pytest.mark.parametrize("fmt", ALL)
def test_a_full_disk_while_copying_a_video_is_storage_full(
    tmp_path: Path, lake: Path, monkeypatch: pytest.MonkeyPatch, fmt: ExportFormat, number: int
) -> None:
    exports = tmp_path / "exports"
    failing_open(
        monkeypatch,
        lambda path, mode: "w" in mode and path.suffix == ".mp4" and exports in path.parents,
        no_space(number),
    )
    assert_disk_full(tmp_path, refused(exporter(tmp_path), whole(fmt)))


@pytest.mark.parametrize("fmt", ALL)
def test_a_full_disk_while_publishing_a_re_encoded_clip_is_storage_full(
    tmp_path: Path, lake: Path, monkeypatch: pytest.MonkeyPatch, fmt: ExportFormat
) -> None:
    def full(uri: str) -> Any:
        raise no_space()

    monkeypatch.setattr(video_io, "open_write", full)
    assert_disk_full(tmp_path, refused(exporter(tmp_path), window(fmt)))


@pytest.mark.parametrize(
    "error",
    [
        video_io.VideoError("ffmpeg failed: exit code 1; out.mp4: No space left on device"),
        RuntimeError(
            "Can't write data (file write failed: errno = 28, "
            "error message = 'No space left on device')"
        ),
        OSError("[Errno 28] Error writing bytes to file. Detail: No space left on device"),
    ],
    ids=["ffmpeg_log", "hdf5", "arrow"],
)
def test_library_errors_that_report_a_full_disk_are_storage_full(
    tmp_path: Path, lake: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def broken(*args: object, **kwargs: object) -> Any:
        raise error

    monkeypatch.setattr(export_module, "write_parquet_dataset", broken)
    assert_disk_full(tmp_path, refused(exporter(tmp_path), whole()))


def test_a_wrapped_disk_full_error_is_found(
    tmp_path: Path, lake: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> Any:
        try:
            raise no_space()
        except OSError as exc:
            raise RuntimeError("writer failed") from exc

    monkeypatch.setattr(export_module, "write_parquet_dataset", broken)
    assert_disk_full(tmp_path, refused(exporter(tmp_path), whole()))


@pytest.mark.parametrize("number", [errno.EIO, errno.ENOSPC])
def test_a_failed_read_of_a_lake_video_stays_a_source_error(
    tmp_path: Path, lake: Path, monkeypatch: pytest.MonkeyPatch, number: int
) -> None:
    """Whatever the number: only WRITES to the destination may report a full disk."""
    failing_open(
        monkeypatch,
        lambda path, mode: mode == "rb" and path.suffix == ".mp4" and lake in path.parents,
        no_space(number),
    )
    error = refused(exporter(tmp_path), whole())
    assert (error.kind, error.code) == (ExportErrorKind.source, "export_source_unreadable")
    assert str(tmp_path) not in str(error)
    assert list((tmp_path / "exports").iterdir()) == []


def test_an_encoder_failure_is_not_reported_as_unreadable_lake_data(
    tmp_path: Path, lake: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(uri: str) -> Any:
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))

    monkeypatch.setattr(video_io, "open_write", full)
    error = refused(exporter(tmp_path), window())
    assert (error.kind, error.code) == (ExportErrorKind.source, "export_failed")
    assert list((tmp_path / "exports").iterdir()) == []
