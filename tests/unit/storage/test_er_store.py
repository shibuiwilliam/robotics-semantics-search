"""Unit tests for the embodied-reasoning lake record store (``robosearch.storage.er_store``)."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from robosearch.schemas.er import (
    ERErrorClass,
    ERFrameRef,
    ERPartition,
    ERPlanRecord,
    ERPointList,
    ERRecord,
    ERRecordItem,
    ERUsage,
    er_options,
    er_schemas_sha256,
)
from robosearch.schemas.uri import uri_from_local_path
from robosearch.storage import er_store, uri
from robosearch.storage.er_store import (
    ERStoreError,
    er_digest,
    iter_er_records,
    list_er_partitions,
    list_er_plan_partitions,
    merge_items,
    partition_manifest,
    read_er_plan_record,
    read_er_record,
    read_partition_manifest,
    sweep_stale_temp,
    write_er_plan_record,
    write_er_record,
)
from robosearch.storage.lake_paths import LakePaths
from tests import fixture_support as fs

pytestmark = pytest.mark.unit

ER_FIXTURES = fs.FIXTURE_ROOT / "er"
EP_A = "01JDK3M9Q2R7T5V8X1ZB4C6D0A"
EP_B = "01JDK3M9Q2R7T5V8X1ZB4C6D0B"
EP_C = "01JDK3M9Q2R7T5V8X1ZB4C6D0C"
SHA = "c" * 64


def _partition(prompt_version: str = "erb-v1", thinking_level: str = "low") -> ERPartition:
    options = er_options(
        thinking_level=thinking_level,
        caps={"erb-point-named-v1": 1024},
        keyframe_rule="kf2fps-v1",
        resolution=(320, 240),
        views=["third_person_cam"],
        schema_sha256=er_schemas_sha256([ERPointList]),
    )
    return ERPartition.build(
        provider="gemini_api",
        model="gemini-robotics-er-2-preview",
        prompt_version=prompt_version,
        options=options,
    )


def _ok(item_id: str, label: str = "red cube", **kw: Any) -> ERRecordItem:
    text = f'[{{"point": [512, 340], "label": "{label}"}}]'
    parsed = ERPointList.model_validate_json(text)
    return ERRecordItem.ok(
        item_id=item_id,
        request_sha256=SHA,
        response_text=text,
        parsed=parsed,
        frames=[ERFrameRef(label="F00", frame_index=0, t_sec=0.0)],
        usage=ERUsage(input_tokens=10, output_tokens=5),
        **kw,
    )


def _failed(item_id: str, error_class: ERErrorClass = ERErrorClass.transient) -> ERRecordItem:
    return ERRecordItem.failed(item_id=item_id, error_class=error_class, request_sha256=SHA)


def _record(
    episode_id: str = EP_A,
    items: tuple[ERRecordItem, ...] | None = None,
    partition: ERPartition | None = None,
) -> ERRecord:
    if items is None:
        items = (_ok("p/K1"), _failed("p/K2"), _ok("p/K3", label="blue ball"))
    return ERRecord(episode_id=episode_id, partition=partition or _partition(), items=items)


@pytest.fixture
def lake(tmp_path: Path) -> LakePaths:
    return LakePaths(root=uri_from_local_path(tmp_path / "lake"))


def _file(lake: LakePaths, record: ERRecord) -> Path:
    path = uri.local_store_path(lake.er_record(record.episode_id, record.partition.partition_id))
    assert path is not None
    return path


# ---------------------------------------------------------------------------------- paths
def test_lake_paths_er_layout(lake: LakePaths) -> None:
    pid = _partition().partition_id
    assert lake.er_dir(EP_A) == f"{lake.root}/episodes/{EP_A}/er"
    assert lake.er_record(EP_A, pid) == f"{lake.root}/episodes/{EP_A}/er/{pid}.json"
    for bad in ("", "../x", "a/b", "UPPER__v__00000000", "m__v__zzzzzzzz", f"{pid}\n"):
        with pytest.raises(ValueError):
            lake.er_record(EP_A, bad)
    with pytest.raises(ValueError):
        lake.er_record("not-a-ulid", pid)


# ------------------------------------------------------------------------------ round trip
def test_round_trip_and_canonical_bytes(lake: LakePaths) -> None:
    record = _record()
    digest = write_er_record(lake, record)
    assert digest == record.sha256()
    path = _file(lake, record)
    assert path.read_bytes() == record.canonical_bytes()
    assert path.read_bytes().endswith(b"\n")
    got = read_er_record(lake, EP_A, record.partition.partition_id)
    assert got == record
    assert got is not None
    assert [i.item_id for i in got.items] == ["p/K1", "p/K2", "p/K3"]


def test_root_may_be_a_plain_storage_uri(tmp_path: Path) -> None:
    root = uri_from_local_path(tmp_path / "lake")
    record = _record()
    write_er_record(root, record)
    assert read_er_record(root, EP_A, record.partition.partition_id) == record
    assert list_er_partitions(root, EP_A) == [record.partition.partition_id]
    assert root.startswith("file://")


def test_fixture_record_round_trips_byte_for_byte(lake: LakePaths) -> None:
    data = (ER_FIXTURES / "record.json").read_bytes()
    record = ERRecord.from_canonical_bytes(data)
    digest = write_er_record(lake, record)
    assert _file(lake, record).read_bytes() == data
    assert digest == (ER_FIXTURES / "record.sha256").read_text(encoding="utf-8").split()[0]


def test_read_of_a_missing_record_is_none(lake: LakePaths) -> None:
    assert read_er_record(lake, EP_A, _partition().partition_id) is None
    assert list_er_partitions(lake, EP_A) == []


def test_rewrite_is_byte_identical_and_item_order_free(lake: LakePaths) -> None:
    items = (_ok("p/K1"), _failed("p/K2"), _ok("p/K3", label="blue ball"))
    first = _record(items=items)
    write_er_record(lake, first)
    before = _file(lake, first).read_bytes()
    write_er_record(lake, _record(items=tuple(reversed(items))))
    assert _file(lake, first).read_bytes() == before
    assert sorted(p.name for p in _file(lake, first).parent.iterdir()) == [_file(lake, first).name]


def test_overwrite_with_new_content_replaces(lake: LakePaths) -> None:
    write_er_record(lake, _record(items=(_failed("p/K1"),)))
    new = _record(items=(_ok("p/K1"),))
    write_er_record(lake, new)
    assert read_er_record(lake, EP_A, new.partition.partition_id) == new


def test_listing_is_sorted_and_ignores_foreign_files(lake: LakePaths) -> None:
    p1, p2 = _partition("erb-v1"), _partition("erb-v2")
    write_er_record(lake, _record(partition=p2))
    write_er_record(lake, _record(partition=p1))
    directory = uri.local_store_path(lake.er_dir(EP_A))
    assert directory is not None
    (directory / "notes.txt").write_text("x", encoding="utf-8")
    (directory / "not-a-partition.json").write_text("{}", encoding="utf-8")
    (directory / ".0123abcd.tmp").write_bytes(b"partial")
    assert list_er_partitions(lake, EP_A) == sorted([p1.partition_id, p2.partition_id])


# -------------------------------------------------------------------------------- atomicity
def test_failed_replace_leaves_the_old_record_and_no_temp(
    lake: LakePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = _record(items=(_failed("p/K1"),))
    write_er_record(lake, old)
    before = _file(lake, old).read_bytes()

    def boom(src: object, dst: object) -> None:
        raise OSError("disk went away")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk went away"):
        write_er_record(lake, _record(items=(_ok("p/K1"),)))
    monkeypatch.undo()
    assert _file(lake, old).read_bytes() == before
    assert [p.name for p in _file(lake, old).parent.iterdir()] == [_file(lake, old).name]


def test_failed_first_write_leaves_nothing(
    lake: LakePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _record()

    def boom(src: object, dst: object) -> None:
        raise OSError("no")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        write_er_record(lake, record)
    monkeypatch.undo()
    assert read_er_record(lake, EP_A, record.partition.partition_id) is None
    assert list_er_partitions(lake, EP_A) == []


def test_sigkill_between_temp_and_replace_leaves_old_or_none(
    lake: LakePaths, tmp_path: Path
) -> None:
    """A real SIGKILL in the window between the temp file and the replace."""
    old = _record(items=(_failed("p/K1"),))
    new = _record(items=(_ok("p/K1"),))
    script = textwrap.dedent(
        """
        import os, signal, sys
        from pathlib import Path
        from robosearch.schemas.er import ERRecord
        from robosearch.storage.er_store import write_er_record

        record = ERRecord.from_canonical_bytes(Path(sys.argv[2]).read_bytes())
        os.replace = lambda src, dst: os.kill(os.getpid(), signal.SIGKILL)
        write_er_record(sys.argv[1], record)
        """
    )
    for first, record in ((True, old), (False, new)):
        if not first:
            write_er_record(lake, old)
        spec = tmp_path / "record.json"
        spec.write_bytes(record.canonical_bytes())
        proc = subprocess.run(
            [sys.executable, "-c", script, lake.root, str(spec)],
            capture_output=True,
            check=False,
            timeout=120,
        )
        assert proc.returncode == -9, proc.stderr.decode()
        got = read_er_record(lake, EP_A, old.partition.partition_id)
        if first:
            assert got is None  # the file is the commit marker: no file, no record
            assert list_er_partitions(lake, EP_A) == []
        else:
            assert got == old
        directory = _file(lake, old).parent
        leftovers = [p for p in directory.iterdir() if p.name.endswith(".tmp")]
        assert len(leftovers) == 1  # the killed writer cannot clean up
        for p in leftovers:
            old_time = time.time() - 7200
            os.utime(p, (old_time, old_time))
        assert sweep_stale_temp(lake, EP_A) == 1
        assert not [p for p in directory.iterdir() if p.name.endswith(".tmp")]


def test_sweep_removes_only_old_temp_files(lake: LakePaths) -> None:
    record = _record()
    write_er_record(lake, record)
    directory = _file(lake, record).parent
    stale, fresh, user = (directory / n for n in (".deadbeef.tmp", ".cafe0123.tmp", "user.tmp"))
    for p in (stale, fresh, user):
        p.write_bytes(b"x")
    long_ago = time.time() - 7200
    os.utime(stale, (long_ago, long_ago))
    os.utime(user, (long_ago, long_ago))
    assert sweep_stale_temp(lake, EP_A) == 1
    assert not stale.exists()
    assert fresh.exists()
    assert user.exists()  # only names written by the atomic writer are touched
    assert _file(lake, record).exists()
    assert sweep_stale_temp(lake, EP_B) == 0  # no directory is not an error
    assert sweep_stale_temp(lake, EP_A, min_age_sec=0.0) == 1
    assert not fresh.exists()
    with pytest.raises(ValueError):
        sweep_stale_temp(lake, EP_A, min_age_sec=-1.0)


def test_write_sweeps_stale_temp_of_the_directory(lake: LakePaths) -> None:
    record = _record()
    write_er_record(lake, record)
    stale = _file(lake, record).parent / ".deadbeef.tmp"
    stale.write_bytes(b"partial")
    long_ago = time.time() - 7200
    os.utime(stale, (long_ago, long_ago))
    write_er_record(lake, record)
    assert not stale.exists()


# --------------------------------------------------------------------------------- refusals
def test_partition_path_mismatch_is_refused(lake: LakePaths) -> None:
    record = _record()
    other = _partition("erb-v2").partition_id
    with pytest.raises(ERStoreError, match="partition"):
        write_er_record(lake, record, partition_id=other)
    with pytest.raises(ERStoreError, match="episode"):
        write_er_record(lake, record, episode_id=EP_B)
    assert list_er_partitions(lake, EP_A) == []
    assert list_er_partitions(lake, EP_B) == []
    write_er_record(
        lake, record, partition_id=record.partition.partition_id, episode_id=record.episode_id
    )


def test_inconsistent_record_is_refused(lake: LakePaths) -> None:
    """A record built around the validators (``model_construct``) cannot be published."""
    good = _record()
    forged_partition = good.partition.model_copy(
        update={"partition_id": "evil__erb-v1__00000000"}  # model_copy does not validate
    )
    forged = ERRecord.model_construct(
        record_schema="er-record-v1",
        episode_id=EP_A,
        partition=forged_partition,
        items=good.items,
    )
    with pytest.raises(ERStoreError):
        write_er_record(lake, forged)
    assert list_er_partitions(lake, EP_A) == []


def test_read_refuses_a_file_whose_embedded_partition_differs(lake: LakePaths) -> None:
    record = _record()
    other = _partition("erb-v2")
    target = lake.er_record(EP_A, other.partition_id)
    uri.write_bytes(target, record.canonical_bytes())  # right bytes under the wrong name
    with pytest.raises(ERStoreError, match="partition"):
        read_er_record(lake, EP_A, other.partition_id)


def test_read_refuses_a_file_of_another_episode(lake: LakePaths) -> None:
    record = _record(EP_B)
    uri.write_bytes(lake.er_record(EP_A, record.partition.partition_id), record.canonical_bytes())
    with pytest.raises(ERStoreError, match="episode"):
        read_er_record(lake, EP_A, record.partition.partition_id)


_MUTATIONS: list[Callable[[bytes], bytes]] = [
    lambda b: b[:-1],  # no trailing newline: not canonical
    lambda b: b.replace(b'"schema"', b'"schema" '),  # whitespace: not canonical
    lambda b: b"{not json",
    lambda b: b"\xff\xfe",
    lambda b: b"[]\n",
    lambda b: b"",
]


@pytest.mark.parametrize("mutate", _MUTATIONS)
def test_read_is_strict(lake: LakePaths, mutate: Callable[[bytes], bytes]) -> None:
    record = _record()
    uri.write_bytes(
        lake.er_record(EP_A, record.partition.partition_id), mutate(record.canonical_bytes())
    )
    with pytest.raises(ERStoreError) as info:
        read_er_record(lake, EP_A, record.partition.partition_id)
    assert str(lake.root) not in str(info.value)  # messages carry no paths


def _failed_with_text(text: str) -> ERRecordItem:
    return ERRecordItem.failed(
        item_id="p/K2",
        error_class=ERErrorClass.invalid_output,
        request_sha256=SHA,
        response_text=text,
    )


@pytest.mark.parametrize(
    "text",
    [
        "/Users/x/data/y",
        "/home/someone/data/frame.png",
        "/private/var/folders/ab/frame.png",
        "~/data/frame.png",
        "C:\\Users\\someone\\frame.png",
        "Authorization: Bearer abcdef0123456789",
        "sk-abcdefgh12345678",
        "AIzaSyA1234567890abcdefghijklmnopqrstuvw",
        "see AIzaSyA1234567890abcdefghijklmnopqrstuvw in the log",
        "https://user:pw@example.com/x",
    ],
)
def test_secrets_and_whole_string_paths_in_model_text_are_refused(
    lake: LakePaths, text: str
) -> None:
    record = _record(items=(_ok("p/K1"), _failed_with_text(text)))
    with pytest.raises(ERStoreError) as info:
        write_er_record(lake, record)
    assert "p/K2" in str(info.value)  # names the item and the field, not the value
    assert "response_text" in str(info.value)
    assert text not in str(info.value)
    assert list_er_partitions(lake, EP_A) == []


@pytest.mark.parametrize(
    "text",
    [
        "the monkey: grasps",
        "move to the bin /shelf",
        "3 /4 of the frame",
        "Primary key = 3",
        "see /var/folders/ab/cd/frame.png for details",
        "api_key=abcdefgh12345 is just prose here",
        "Bearer authentication is not used",
    ],
)
def test_benign_model_text_is_accepted(lake: LakePaths, text: str) -> None:
    write_er_record(lake, _record(items=(_failed_with_text(text),)))
    parsed = ERPointList.model_validate_json(f'[{{"point": [1, 2], "label": "{text}"}}]')
    ok = ERRecordItem.ok(item_id="p/K1", request_sha256=SHA, response_text=text, parsed=parsed)
    write_er_record(lake, _record(EP_B, items=(ok,)))


@pytest.mark.parametrize(
    "text", ["/Users/x/data/y", "Bearer abcdef0123456789", "sk-abcdefgh12345678"]
)
def test_dirty_answer_strings_are_refused(lake: LakePaths, text: str) -> None:
    item = _ok("p/K1", label=text)
    # response_text carries the same label; clean it so only ``answer`` is under test
    item = item.model_copy(
        update={"response_text": "ok", "response_sha256": hashlib.sha256(b"ok").hexdigest()}
    )
    with pytest.raises(ERStoreError, match="answer"):
        write_er_record(lake, _record(items=(item,)))


@pytest.mark.parametrize(
    "value",
    [
        "/Users/someone/model-v1",
        "see /var/folders/ab/cd/frame.png",
        "api_key=abcdefgh12345",
        "Bearer abcdef0123456789",
        "C:\\Users\\someone\\m",
    ],
)
def test_strict_scan_on_metadata_fields_is_unchanged(lake: LakePaths, value: str) -> None:
    item = _ok("p/K1", served_model_version=value)
    with pytest.raises(ERStoreError, match="served_model_version") as info:
        write_er_record(lake, _record(items=(item,)))
    assert value not in str(info.value)
    assert list_er_partitions(lake, EP_A) == []


def test_a_secret_in_a_label_of_an_answer_is_refused(lake: LakePaths) -> None:
    item = _ok("p/K1", label="sk-abcdefgh12345678")
    with pytest.raises(ERStoreError):
        write_er_record(lake, _record(items=(item,)))


@pytest.mark.parametrize(
    "text",
    [
        "The cube is in the middle.",
        "left/right of the bin, 40/60 done",
        "keyframes F00 to F07 show it",
        "file:///lake/episodes/x/er.json",
        "token count is 5",
        "[1, 2] and/or {3}",
    ],
)
def test_ordinary_text_is_accepted(lake: LakePaths, text: str) -> None:
    item = ERRecordItem.failed(
        item_id="p/K1",
        error_class=ERErrorClass.invalid_output,
        request_sha256=SHA,
        response_text=text,
    )
    write_er_record(lake, _record(items=(item,)))


def test_fixture_texts_pass_the_scan(lake: LakePaths) -> None:
    record = ERRecord.from_canonical_bytes((ER_FIXTURES / "record.json").read_bytes())
    write_er_record(lake, record)


# ------------------------------------------------------------------------------ mixed reads
def test_iter_er_records_reads_one_partition_in_episode_order(lake: LakePaths) -> None:
    pa, pb = _partition("erb-v1"), _partition("erb-v2")
    for ep in (EP_C, EP_A, EP_B):
        write_er_record(lake, _record(ep, partition=pa))
    write_er_record(lake, _record(EP_A, partition=pb))
    got = list(iter_er_records(lake, pa.partition_id))
    assert [r.episode_id for r in got] == [EP_A, EP_B, EP_C]
    assert {r.partition.partition_id for r in got} == {pa.partition_id}
    only = list(iter_er_records(lake, pa.partition_id, [EP_C, EP_A, EP_A]))
    assert [r.episode_id for r in only] == [EP_A, EP_C]
    assert [r.episode_id for r in iter_er_records(lake, pb.partition_id)] == [EP_A]
    assert list(iter_er_records(lake, "never__erb-v1__00000000")) == []


def test_iter_skips_absent_records_unless_all_are_required(lake: LakePaths) -> None:
    pa = _partition()
    write_er_record(lake, _record(EP_A, partition=pa))
    assert [r.episode_id for r in iter_er_records(lake, pa.partition_id, [EP_A, EP_B])] == [EP_A]
    with pytest.raises(ERStoreError, match="1 of 2"):
        list(iter_er_records(lake, pa.partition_id, [EP_A, EP_B], require_all=True))


def test_iter_raises_on_a_record_with_a_foreign_embedded_partition(lake: LakePaths) -> None:
    pa, pb = _partition("erb-v1"), _partition("erb-v2")
    write_er_record(lake, _record(EP_A, partition=pa))
    uri.write_bytes(
        lake.er_record(EP_B, pa.partition_id), _record(EP_B, partition=pb).canonical_bytes()
    )
    with pytest.raises(ERStoreError, match="partition"):
        list(iter_er_records(lake, pa.partition_id))


def test_partition_manifest_counts_items(lake: LakePaths) -> None:
    pa = _partition()
    a = _record(EP_A, partition=pa)
    b = _record(
        EP_B,
        partition=pa,
        items=(
            _failed("p/K1", ERErrorClass.rate_limited),
            _failed("p/K2", ERErrorClass.invalid_output),
            _ok("p/K3", served_model_version="m-0730"),
        ),
    )
    manifest = partition_manifest([b, a])
    assert manifest.partition_id == pa.partition_id
    assert manifest.episode_ids == (EP_A, EP_B)
    assert manifest.n_episodes == 2
    assert (manifest.n_items, manifest.n_ok, manifest.n_failed) == (6, 3, 3)
    assert manifest.failed_by_class == {"invalid_output": 1, "rate_limited": 1, "transient": 1}
    assert manifest.served_model_versions == ("m-0730",)
    assert manifest.digest == er_digest([a, b])
    for r in (a, b):
        write_er_record(lake, r)
    assert read_partition_manifest(lake, pa.partition_id) == manifest
    assert read_partition_manifest(lake, pa.partition_id, [EP_B]).n_episodes == 1


def test_partition_manifest_refuses_mixtures_empty_and_duplicates() -> None:
    a = _record(EP_A, partition=_partition("erb-v1"))
    b = _record(EP_B, partition=_partition("erb-v2"))
    with pytest.raises(ERStoreError, match="mix"):
        partition_manifest([a, b])
    with pytest.raises(ERStoreError, match=r"no records"):
        partition_manifest([])
    with pytest.raises(ERStoreError, match="duplicate"):
        partition_manifest([a, a])
    # same id but different options is also a mixture (a hand-forged id cannot slip through)
    twin = _record(EP_B, partition=_partition("erb-v1", thinking_level="high"))
    assert twin.partition.partition_id != a.partition.partition_id
    with pytest.raises(ERStoreError, match="mix"):
        partition_manifest([a, twin])


# ----------------------------------------------------------------------------------- digest
def test_er_digest_is_stable_and_order_independent() -> None:
    pa = _partition()
    a, b, c = (_record(ep, partition=pa) for ep in (EP_A, EP_B, EP_C))
    # sorted by episode id: A, B, C
    expected = hashlib.sha256(a.canonical_bytes() + b.canonical_bytes() + c.canonical_bytes())
    assert er_digest([a, b, c]) == expected.hexdigest()
    assert er_digest([c, a, b]) == er_digest([b, c, a]) == expected.hexdigest()
    assert er_digest(iter([a, b, c])) == expected.hexdigest()
    changed = _record(EP_B, partition=pa, items=(_ok("p/K1", label="other"),))
    assert er_digest([a, changed, c]) != expected.hexdigest()
    assert er_digest([a]) == hashlib.sha256(a.canonical_bytes()).hexdigest() == a.sha256()


def test_er_digest_refuses_mixtures_duplicates_and_nothing() -> None:
    a = _record(EP_A, partition=_partition("erb-v1"))
    b = _record(EP_B, partition=_partition("erb-v2"))
    with pytest.raises(ERStoreError):
        er_digest([a, b])
    with pytest.raises(ERStoreError):
        er_digest([a, a])
    with pytest.raises(ERStoreError):
        er_digest([])


def test_digest_of_the_fixture_record_matches_its_pin() -> None:
    record = ERRecord.from_canonical_bytes((ER_FIXTURES / "record.json").read_bytes())
    pinned = (ER_FIXTURES / "record.sha256").read_text(encoding="utf-8").split()[0]
    assert er_digest([record]) == pinned


# ------------------------------------------------------------------------------ merge_items
def test_merge_replaces_only_failed_items_and_never_ok_ones() -> None:
    old = _record(
        items=(
            _ok("p/K1", label="old one"),
            _failed("p/K2", ERErrorClass.transient),
            _failed("p/K3", ERErrorClass.rate_limited),
            _ok("p/K4", label="old four"),
        )
    )
    new = _record(
        items=(
            _ok("p/K1", label="NEW one"),  # old was ok: never overwritten
            _ok("p/K2", label="fixed two"),  # old failed, new ok: replaced
            _failed("p/K3", ERErrorClass.invalid_output),  # failed again: latest failure kept
            _failed("p/K4", ERErrorClass.transient),  # old was ok: never overwritten
        )
    )
    merged = merge_items(old, new)
    by_id = {i.item_id: i for i in merged.items}
    assert by_id["p/K1"] == old.items[0]
    assert by_id["p/K2"] == new.items[1]
    assert by_id["p/K3"].error_class is ERErrorClass.invalid_output
    assert by_id["p/K4"] == old.items[3]
    assert merged.episode_id == old.episode_id
    assert merged.partition == old.partition
    assert [i.item_id for i in merged.items] == ["p/K1", "p/K2", "p/K3", "p/K4"]


def test_merge_keeps_unretried_failures_and_adds_new_items() -> None:
    old = _record(items=(_failed("p/K1"), _ok("p/K2")))
    new = _record(items=(_ok("p/K9", label="never tried before"),))
    merged = merge_items(old, new)
    assert [i.item_id for i in merged.items] == ["p/K1", "p/K2", "p/K9"]
    assert merged.items[0] == old.items[0]  # still failed, still there
    assert merged.items[2].status == "ok"


def test_merge_is_deterministic_and_idempotent() -> None:
    old = _record(items=(_ok("p/K1"), _failed("p/K2")))
    new = _record(items=(_ok("p/K2", label="fixed"),))
    merged = merge_items(old, new)
    assert merge_items(old, new).canonical_bytes() == merged.canonical_bytes()
    assert merge_items(merged, new) == merged  # replaying the retry changes nothing
    assert merge_items(old, old) == old
    assert old.items[1].status == "failed"  # inputs are untouched (frozen)


def test_merge_refuses_another_partition_or_episode() -> None:
    old = _record(EP_A, partition=_partition("erb-v1"))
    with pytest.raises(ERStoreError, match="partition"):
        merge_items(old, _record(EP_A, partition=_partition("erb-v2")))
    with pytest.raises(ERStoreError, match="episode"):
        merge_items(old, _record(EP_B, partition=_partition("erb-v1")))


def test_merge_then_write_is_the_retry_failed_flow(lake: LakePaths) -> None:
    old = _record(items=(_ok("p/K1"), _failed("p/K2")))
    write_er_record(lake, old)
    got = read_er_record(lake, EP_A, old.partition.partition_id)
    assert got is not None
    merged = merge_items(got, _record(items=(_ok("p/K2", label="fixed"),)))
    write_er_record(lake, merged)
    final = read_er_record(lake, EP_A, old.partition.partition_id)
    assert final is not None
    assert final == merged
    assert partition_manifest([final]).n_failed == 0


# ------------------------------------------------------------------------ plan records (E2)
def _plan_record(name: str = "plan_record.json") -> ERPlanRecord:
    return ERPlanRecord.from_canonical_bytes((ER_FIXTURES / name).read_bytes())


def _plan_file(lake: LakePaths, record: ERPlanRecord) -> Path:
    path = uri.local_store_path(lake.er_plan_record(record.episode_id, record.er_partition_id))
    assert path is not None
    return path


def test_plan_record_path_is_next_to_the_er_record(lake: LakePaths) -> None:
    pid = _partition().partition_id
    assert lake.er_plan_record(EP_A, pid) == f"{lake.root}/episodes/{EP_A}/er/{pid}.plan.json"
    for bad in ("", "../x", "a/b", "UPPER__v__00000000", f"{pid}.plan", f"{pid}\n"):
        with pytest.raises(ValueError):
            lake.er_plan_record(EP_A, bad)
    with pytest.raises(ValueError):
        lake.er_plan_record("not-a-ulid", pid)
    assert lake.er_frames_dir(EP_A) == f"{lake.root}/episodes/{EP_A}/er_frames"


@pytest.mark.parametrize("name", ["plan_record.json", "plan_record_rejected.json"])
def test_plan_record_round_trip_is_canonical_and_atomic(lake: LakePaths, name: str) -> None:
    record = _plan_record(name)
    digest = write_er_plan_record(lake, record)
    assert digest == record.sha256() == hashlib.sha256(record.canonical_bytes()).hexdigest()
    path = _plan_file(lake, record)
    assert path.read_bytes() == record.canonical_bytes() == (ER_FIXTURES / name).read_bytes()
    assert read_er_plan_record(lake, record.episode_id, record.er_partition_id) == record
    before = path.read_bytes()
    assert write_er_plan_record(lake, record) == digest  # idempotent: byte-identical rewrite
    assert path.read_bytes() == before
    assert not [p for p in path.parent.iterdir() if p.name.endswith(".tmp")]


def test_a_missing_plan_record_reads_as_none(lake: LakePaths) -> None:
    record = _plan_record()
    assert read_er_plan_record(lake, record.episode_id, record.er_partition_id) is None
    assert list_er_plan_partitions(lake, record.episode_id) == []


def test_plan_records_do_not_appear_as_er_partitions_and_vice_versa(lake: LakePaths) -> None:
    plan = _plan_record()
    record = _record(EP_A, partition=_partition())
    write_er_plan_record(lake, plan)
    write_er_record(lake, record)
    assert list_er_partitions(lake, EP_A) == [record.partition.partition_id]
    assert list_er_plan_partitions(lake, EP_A) == [plan.er_partition_id]
    assert not list(iter_er_records(lake, plan.er_partition_id))  # the ER readers ignore plans
    # a stray file is ignored by both listings
    stray = _plan_file(lake, plan).parent / "notes.plan.json"
    stray.write_text("{}", encoding="utf-8")
    assert list_er_plan_partitions(lake, EP_A) == [plan.er_partition_id]


def test_plan_records_of_two_partitions_are_listed_sorted(lake: LakePaths) -> None:
    base = _plan_record()
    other = base.model_copy(
        update={"er_partition_id": "gemini-robotics-er-2-preview__er-plan-v1__00000001"}
    )
    write_er_plan_record(lake, base)
    write_er_plan_record(lake, other)
    assert list_er_plan_partitions(lake, EP_A) == sorted(
        [base.er_partition_id, other.er_partition_id]
    )


def test_a_plan_record_file_under_another_name_is_never_read_as_that_partition(
    lake: LakePaths,
) -> None:
    record = _plan_record()
    write_er_plan_record(lake, record)
    other = "gemini-robotics-er-2-preview__er-plan-v1__00000002"
    target = uri.local_store_path(lake.er_plan_record(EP_A, other))
    assert target is not None
    target.write_bytes(_plan_file(lake, record).read_bytes())
    with pytest.raises(ERStoreError, match="never mix"):
        read_er_plan_record(lake, EP_A, other)
    moved = uri.local_store_path(lake.er_plan_record(EP_B, record.er_partition_id))
    assert moved is not None
    moved.parent.mkdir(parents=True)
    moved.write_bytes(record.canonical_bytes())
    with pytest.raises(ERStoreError, match="another episode"):
        read_er_plan_record(lake, EP_B, record.er_partition_id)


def test_a_torn_or_non_canonical_plan_record_is_refused(lake: LakePaths) -> None:
    record = _plan_record()
    write_er_plan_record(lake, record)
    path = _plan_file(lake, record)
    path.write_bytes(path.read_bytes()[:40])
    with pytest.raises(ERStoreError, match="invalid or not canonical"):
        read_er_plan_record(lake, EP_A, record.er_partition_id)
    path.write_bytes(b"{ " + record.canonical_bytes()[1:])  # valid JSON, not canonical bytes
    with pytest.raises(ERStoreError, match="invalid or not canonical"):
        read_er_plan_record(lake, EP_A, record.er_partition_id)


def test_a_plan_record_with_a_path_or_a_secret_is_refused(lake: LakePaths) -> None:
    record = _plan_record()
    for field, value in (("camera", "/Users/someone/cam"), ("robot_model", "key=abcd1234efgh")):
        dirty = record.model_copy(update={field: value})
        with pytest.raises(ERStoreError, match="absolute path or a secret"):
            write_er_plan_record(lake, dirty)
    assert not _plan_file(lake, record).exists()


def test_a_plan_record_that_does_not_validate_is_refused(lake: LakePaths) -> None:
    record = _plan_record()
    fields: dict[str, Any] = {**record.__dict__, "status": "rejected"}
    broken = ERPlanRecord.model_construct(None, **fields)
    with pytest.raises(ERStoreError, match="not a valid canonical record"):
        write_er_plan_record(lake, broken)
    assert not _plan_file(lake, record).exists()


def test_the_plan_record_hook_uses_the_er_directory_sweep(lake: LakePaths) -> None:
    record = _plan_record()
    write_er_plan_record(lake, record)
    stale = _plan_file(lake, record).parent / ".deadbeef.tmp"
    stale.write_bytes(b"x")
    old = time.time() - 2 * er_store.STALE_TEMP_AGE_SEC
    os.utime(stale, (old, old))
    write_er_plan_record(lake, record)
    assert not stale.exists()


# -------------------------------------------------------------------------- layering guard
def test_er_store_imports_only_schemas_lake_paths_and_uri() -> None:
    source = Path(er_store.__file__).read_text(encoding="utf-8")
    internal = sorted(
        {
            line.split()[1]
            for line in source.splitlines()
            if line.startswith(("from robosearch", "import robosearch"))
        }
    )
    allowed = {"robosearch.storage.lake_paths", "robosearch.storage.uri"}
    assert all(m in allowed or m.startswith("robosearch.schemas") for m in internal), internal
