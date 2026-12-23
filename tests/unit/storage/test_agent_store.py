"""Unit tests of the ER agent store (``robosearch.storage.agent_store``; ADR-0023 A-18, A-21).

Trace records (canonical bytes, atomic publish, refusal of mixed partitions, hygiene), sealed
outcome files with their vault, the reveal of a trace, and the lake path helpers of the E1
artefacts. The frames of an attempt are stored by ``sim._attempt.frames_io`` (tested in
``tests/unit/sim/test_attempt_frames_io.py``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from robosearch.schemas.episode import FailureMode
from robosearch.schemas.er import (
    ERAgentTraceRecord,
    ERAttemptOutcome,
    ERPartition,
)
from robosearch.schemas.uri import local_path_from_uri
from robosearch.storage import agent_store
from robosearch.storage.agent_store import (
    AgentStoreError,
    SealedOutcomeVault,
    agent_digest,
    iter_agent_traces,
    list_agent_partitions,
    list_agent_records,
    read_agent_trace,
    reveal_trace,
    sealed_outcome_exists,
    write_agent_trace,
    write_sealed_outcome,
)
from robosearch.storage.lake_paths import LakePaths
from tests import fixture_support as fs

pytestmark = pytest.mark.unit

FIXTURE = fs.FIXTURE_ROOT / "er" / "agent_trace.json"
KEY = "fc0d2e706a0962f8f978a8d7c7f8a24f711089f381be31334197cb407c9a4fbc"  # the fixture's attempt
OTHER_KEY = "ab" * 32


def _trace(**changes: Any) -> ERAgentTraceRecord:
    document: dict[str, Any] = json.loads(FIXTURE.read_text())
    document.update(changes)
    return ERAgentTraceRecord.model_validate(document)


def _other_partition() -> ERPartition:
    base = _trace().partition
    options = {**base.options, "thinking_level": "medium"}
    return ERPartition.build(
        provider=base.provider,
        model=base.model,
        prompt_version=base.prompt_version,
        options=options,
    )


def _in_other_partition(record: ERAgentTraceRecord) -> ERAgentTraceRecord:
    document = record.model_dump(mode="json", by_alias=True)
    document["partition"] = _other_partition().model_dump(mode="json")
    return ERAgentTraceRecord.model_validate(document)


@pytest.fixture
def lake(tmp_path: Path) -> LakePaths:
    return LakePaths(root=(tmp_path / "lake").as_uri())


def _file(lake: LakePaths, record: ERAgentTraceRecord) -> Path:
    uri = lake.agent_record(record.partition.partition_id, record.task_id, record.arm)
    return local_path_from_uri(uri)


# ------------------------------------------------------------------------------- trace records
def test_the_fixture_is_a_valid_canonical_record() -> None:
    record = ERAgentTraceRecord.from_canonical_bytes(FIXTURE.read_bytes())
    assert record.task_id == "e1-007" and record.arm == "t" and record.reveal is None


def test_round_trip_in_canonical_bytes(lake: LakePaths) -> None:
    record = _trace()
    digest = write_agent_trace(lake, record)
    path = _file(lake, record)
    assert path.relative_to(local_path_from_uri(lake.root)).parts == (
        "agent",
        record.partition.partition_id,
        "e1-007__t.json",
    )
    assert path.read_bytes() == record.canonical_bytes() == FIXTURE.read_bytes()
    assert digest == record.sha256()
    assert read_agent_trace(lake, record.partition.partition_id, "e1-007", "t") == record
    assert read_agent_trace(lake, record.partition.partition_id, "e1-008", "t") is None
    # a string root works as well as LakePaths, and rewriting is byte-identical
    assert write_agent_trace(str(lake.root), record) == digest
    assert path.read_bytes() == FIXTURE.read_bytes()


def test_no_absolute_path_or_secret_in_the_stored_bytes(lake: LakePaths, tmp_path: Path) -> None:
    write_agent_trace(lake, _trace())
    for p in (tmp_path / "lake").rglob("*"):
        if p.is_file():
            assert str(tmp_path).encode() not in p.read_bytes()


def test_listing_and_iteration_are_sorted_and_per_partition(lake: LakePaths) -> None:
    a = _trace()
    b = _trace(task_id="e1-001", arm="n", reveal=None)
    c = _in_other_partition(_trace(task_id="e1-002"))
    for record in (a, b, c):
        write_agent_trace(lake, record)
    pid = a.partition.partition_id
    assert list_agent_partitions(lake) == sorted([pid, c.partition.partition_id])
    assert list_agent_records(lake, pid) == [("e1-001", "n"), ("e1-007", "t")]
    assert [r.task_id for r in iter_agent_traces(lake, pid)] == ["e1-001", "e1-007"]
    assert [r.task_id for r in iter_agent_traces(lake, pid, arm="t")] == ["e1-007"]
    assert list_agent_records(lake, "other-model__er-agent-v1__00000000") == []
    with pytest.raises(ValueError, match="arm"):
        iter_agent_traces(lake, pid, arm="x")


def test_digest_is_order_independent_and_refuses_mixtures_and_duplicates() -> None:
    a, b = _trace(), _trace(task_id="e1-001")
    assert agent_digest([a, b]) == agent_digest([b, a])
    with pytest.raises(AgentStoreError, match="mixed partitions"):
        agent_digest([a, _in_other_partition(b)])
    with pytest.raises(AgentStoreError, match="duplicate"):
        agent_digest([a, a])
    with pytest.raises(AgentStoreError, match="no records"):
        agent_digest([])


def test_the_reader_refuses_a_file_under_the_wrong_name(lake: LakePaths) -> None:
    record = _trace()
    write_agent_trace(lake, record)
    other = _other_partition().partition_id
    # a record of one partition copied into the directory of another is never read as that one
    wrong_dir = _file(lake, record).parent.parent / other
    wrong_dir.mkdir()
    (wrong_dir / "e1-007__t.json").write_bytes(record.canonical_bytes())
    with pytest.raises(AgentStoreError, match="partitions never mix"):
        read_agent_trace(lake, other, "e1-007", "t")
    with pytest.raises(AgentStoreError, match=r"mix|partition"):
        list(iter_agent_traces(lake, other))
    # a record stored under another task / arm name
    (wrong_dir.parent / record.partition.partition_id / "e1-009__n.json").write_bytes(
        record.canonical_bytes()
    )
    with pytest.raises(AgentStoreError, match="another task or arm"):
        read_agent_trace(lake, record.partition.partition_id, "e1-009", "n")
    # not canonical bytes (pretty printed) is refused too
    (wrong_dir.parent / record.partition.partition_id / "e1-010__t.json").write_text(
        json.dumps(json.loads(FIXTURE.read_text()), indent=2)
    )
    with pytest.raises(AgentStoreError, match="not canonical"):
        read_agent_trace(lake, record.partition.partition_id, "e1-010", "t")


def test_writing_refuses_what_the_caller_did_not_mean(lake: LakePaths) -> None:
    record = _trace()
    for kwargs in (
        {"partition_id": _other_partition().partition_id},
        {"task_id": "e1-999"},
        {"arm": "n"},
    ):
        with pytest.raises(AgentStoreError, match="refusing"):
            write_agent_trace(lake, record, **kwargs)
    assert not (local_path_from_uri(lake.root) / "agent").exists()
    write_agent_trace(
        lake,
        record,
        partition_id=record.partition.partition_id,
        task_id=record.task_id,
        arm=record.arm,
    )


def test_a_record_that_does_not_survive_its_serialisation_is_refused(lake: LakePaths) -> None:
    broken = _trace().model_copy(update={"turns": ()})  # model_copy does not validate
    with pytest.raises(AgentStoreError, match="not a valid canonical record"):
        write_agent_trace(lake, broken)
    assert not (local_path_from_uri(lake.root) / "agent").exists()


def _with_turn_field(field: str, value: str) -> ERAgentTraceRecord:
    document = _trace().model_dump(mode="json", by_alias=True)
    document["turns"][0][field] = value
    if field == "response_text":
        import hashlib

        document["turns"][0]["response_sha256"] = hashlib.sha256(value.encode()).hexdigest()
    return ERAgentTraceRecord.model_validate(document)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("response_text", "AIza" + "x" * 30),
        ("response_text", "/Users/someone/data/lake"),
        ("tool_result_text", "sk-" + "a" * 24),
        ("tool_result_text", "https://user:pw@host/x"),
        ("served_model_version", "/Users/someone/model"),
        ("served_model_version", "api_key=abcdef123456"),
    ],
)
def test_secrets_and_paths_are_refused(lake: LakePaths, field: str, value: str) -> None:
    record = _with_turn_field(field, value)
    with pytest.raises(AgentStoreError, match="absolute path or a secret"):
        write_agent_trace(lake, record)
    assert not (local_path_from_uri(lake.root) / "agent").exists()


@pytest.mark.parametrize(
    "text",
    [
        "move to the bin /shelf then lift",
        "3 /4 of the frame",
        "the monkey: grasps",
        "Bearer authentication",
    ],
)
def test_ordinary_model_prose_is_not_mistaken_for_a_path(lake: LakePaths, text: str) -> None:
    write_agent_trace(lake, _with_turn_field("response_text", text))


def test_the_error_message_never_names_the_value(lake: LakePaths) -> None:
    record = _with_turn_field("response_text", "AIza" + "Q" * 30)
    with pytest.raises(AgentStoreError) as info:
        write_agent_trace(lake, record)
    assert "AIza" not in str(info.value) and "QQQQ" not in str(info.value)


# --------------------------------------------------------------------------------- atomic publish
def test_a_failed_publish_keeps_the_old_record_and_leaves_no_temp_file(
    lake: LakePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = _trace()
    write_agent_trace(lake, old)

    def boom(src: object, dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    changed = _with_turn_field("tool_result_text", "another result")
    assert changed.canonical_bytes() != old.canonical_bytes()
    with pytest.raises(OSError, match="disk full"):
        write_agent_trace(lake, changed)
    monkeypatch.undo()
    directory = _file(lake, old).parent
    assert [p.name for p in directory.iterdir()] == ["e1-007__t.json"]
    assert read_agent_trace(lake, old.partition.partition_id, "e1-007", "t") == old


def test_sigkill_between_the_temp_file_and_the_replace_leaves_no_partial_record(
    lake: LakePaths, tmp_path: Path
) -> None:
    script = textwrap.dedent(
        """
        import os, signal, sys
        from pathlib import Path
        from robosearch.schemas.er import ERAgentTraceRecord
        from robosearch.storage.agent_store import write_agent_trace

        record = ERAgentTraceRecord.from_canonical_bytes(Path(sys.argv[2]).read_bytes())
        os.replace = lambda src, dst: os.kill(os.getpid(), signal.SIGKILL)
        write_agent_trace(sys.argv[1], record)
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, lake.root, str(FIXTURE)],
        capture_output=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == -9, proc.stderr.decode()
    record = _trace()
    assert read_agent_trace(lake, record.partition.partition_id, "e1-007", "t") is None
    assert list_agent_records(lake, record.partition.partition_id) == []  # no file, no record


# ------------------------------------------------------------------------------- sealed outcomes
def _outcome(mode: FailureMode = FailureMode.slip, duration: float = 9.5) -> ERAttemptOutcome:
    return ERAttemptOutcome(
        task_success=mode is FailureMode.none, failure_mode=mode, duration_sec=duration
    )


def test_a_sealed_outcome_round_trips_through_the_vault_only(lake: LakePaths) -> None:
    vault = SealedOutcomeVault(lake)
    with pytest.raises(KeyError):
        vault.reveal(KEY)
    assert not sealed_outcome_exists(lake, KEY)
    write_sealed_outcome(lake, KEY, _outcome())
    assert sealed_outcome_exists(lake, KEY)
    assert vault.reveal(KEY) == _outcome()
    path = local_path_from_uri(lake.agent_sealed(KEY))
    assert path.read_bytes() == (
        b'{"duration_sec":9.5,"failure_mode":"slip","task_success":false}\n'
    )
    # idempotent for equal content
    write_sealed_outcome(lake, KEY, _outcome())
    assert SealedOutcomeVault(str(lake.root)).reveal(KEY) == _outcome()


def test_a_different_outcome_for_the_same_key_is_refused(lake: LakePaths) -> None:
    write_sealed_outcome(lake, KEY, _outcome())
    with pytest.raises(AgentStoreError, match="different content"):
        write_sealed_outcome(lake, KEY, _outcome(FailureMode.drop))
    assert SealedOutcomeVault(lake).reveal(KEY) == _outcome()


def test_a_damaged_sealed_file_is_an_error_not_a_default(lake: LakePaths) -> None:
    path = local_path_from_uri(lake.agent_sealed(KEY))
    path.parent.mkdir(parents=True)
    path.write_text("not json")
    with pytest.raises(AgentStoreError, match="invalid"):
        SealedOutcomeVault(lake).reveal(KEY)
    path.write_text('{"task_success": true, "failure_mode": "none", "duration_sec": 5.0}')
    with pytest.raises(AgentStoreError, match="not canonical"):
        SealedOutcomeVault(lake).reveal(KEY)


def test_the_sealed_path_is_keyed_by_the_attempt_key_and_leaks_nothing() -> None:
    lake = LakePaths(root="file:///x/lake")
    uri = lake.agent_sealed(KEY)
    assert uri.endswith(f"/agent_sealed/{KEY}.json")
    for outcome in (_outcome(), _outcome(FailureMode.none)):
        assert outcome.failure_mode.value not in uri


# ------------------------------------------------------------------------------------------ reveal
class _DictVault:
    def __init__(self, outcomes: dict[str, ERAttemptOutcome]) -> None:
        self._outcomes = outcomes

    def reveal(self, attempt_key: str) -> ERAttemptOutcome:
        return self._outcomes[attempt_key]


def test_reveal_adds_the_sealed_outcomes_once_and_the_record_is_then_final(
    lake: LakePaths,
) -> None:
    record = _trace()
    write_agent_trace(lake, record)
    write_sealed_outcome(lake, KEY, _outcome(FailureMode.none, 10.0))
    revealed = reveal_trace(lake, record, SealedOutcomeVault(lake))
    assert revealed.reveal is not None
    (entry,) = revealed.reveal
    assert (entry.attempt_index, entry.task_success, entry.failure_mode) == (
        1,
        True,
        FailureMode.none,
    )
    stored = read_agent_trace(lake, record.partition.partition_id, "e1-007", "t")
    assert stored == revealed and stored is not None and stored.turns == record.turns
    # idempotent
    assert reveal_trace(lake, revealed, SealedOutcomeVault(lake)) == revealed
    # a different reveal, or replacing the revealed record by other content, is refused
    other = _DictVault({KEY: _outcome(FailureMode.drop)})
    with pytest.raises(AgentStoreError, match="different reveal"):
        reveal_trace(lake, revealed, other)
    with pytest.raises(AgentStoreError, match="final"):
        write_agent_trace(lake, record)  # the unrevealed version of the same trace
    # and a missing sealed outcome is a KeyError (an infrastructure failure of the pair)
    document = _trace(task_id="e1-008").model_dump(mode="json", by_alias=True)
    document["attempts"][0]["attempt_key"] = OTHER_KEY
    fresh = ERAgentTraceRecord.model_validate(document)
    with pytest.raises(KeyError):
        reveal_trace(lake, fresh, SealedOutcomeVault(lake))


def test_an_unrevealed_trace_may_be_replaced_by_the_rerun(lake: LakePaths) -> None:
    first = _trace()
    write_agent_trace(lake, first)
    rerun = _trace(final={"ended_by": "finish", "finish_attempt_index": 1})
    assert rerun == first  # same content: a byte-identical rewrite
    write_agent_trace(lake, rerun)


# ----------------------------------------------------------------------------------------- paths
def test_lake_path_helpers_validate_their_ids() -> None:
    lake = LakePaths(root="file:///x/lake")
    pid = _trace().partition.partition_id
    assert lake.agent_record(pid, "e1-007", "n").endswith(f"/agent/{pid}/e1-007__n.json")
    assert lake.agent_attempt_frames(KEY, 320, 240).endswith(
        f"/agent_attempts/{KEY}/frames_320x240"
    )
    for bad in ("../x", "a__b", "", ".hidden", "x" * 65, "a/b"):
        with pytest.raises(ValueError, match="task_id"):
            lake.agent_record(pid, bad, "n")
    with pytest.raises(ValueError, match="arm"):
        lake.agent_record(pid, "e1-007", "x")
    with pytest.raises(ValueError, match="partition"):
        lake.agent_record("not-a-partition", "e1-007", "n")
    for bad_key in ("", "AB" * 32, "ab" * 31, "../" + "a" * 61, KEY + "0"):
        with pytest.raises(ValueError, match="attempt_key"):
            lake.agent_sealed(bad_key)
        with pytest.raises(ValueError, match="attempt_key"):
            lake.agent_attempt_frames(bad_key, 320, 240)
    with pytest.raises(ValueError, match="size"):
        lake.agent_attempt_frames(KEY, 0, 240)


def test_the_module_exports_what_it_defines() -> None:
    for name in agent_store.__all__:
        assert hasattr(agent_store, name)
