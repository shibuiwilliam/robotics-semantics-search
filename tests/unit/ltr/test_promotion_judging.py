"""Stage-B judging of a gate set: grades that never change, and the local judge wired over a real
(tiny) index with the mock judge provider."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from robosearch.index.local_backend import make_local_backend
from robosearch.ltr._labels.judge import load_judge_config, open_cache
from robosearch.ltr._promotion.errors import GateSetError, JudgingIncompleteError
from robosearch.ltr._promotion.judging import GradeStore, LocalStageBJudge, StageBPair
from robosearch.ltr._promotion.run import default_dependencies
from robosearch.providers.factory import build_provider
from robosearch.schemas import query_hash_of, uri_from_local_path
from robosearch.settings import Settings, load_providers_config
from tests.integration.contract_support import base_manifest, make_doc

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]


def test_a_stored_grade_never_changes(tmp_path: Path) -> None:
    store = GradeStore(tmp_path / "set")
    assert store.read() == {}
    assert store.merge({("q", "a"): 3}) == {("q", "a"): 3}
    assert store.merge({("q", "a"): 0, ("q", "b"): 1}) == {("q", "a"): 3, ("q", "b"): 1}
    assert GradeStore(tmp_path / "set").read() == {("q", "a"): 3, ("q", "b"): 1}
    before = store.path.read_bytes()
    assert store.merge({}) and store.path.read_bytes() == before
    with pytest.raises(ValueError, match="invalid grade"):
        store.merge({("q", "c"): 5})
    with store.path.open("ab") as handle:
        handle.write(b'{"query_hash": "q", "segm')  # torn by a crash: never committed
    assert len(store.read()) == 2
    assert store.merge({("q", "c"): 2})[("q", "c")] == 2 and len(store.read()) == 3
    store.path.write_bytes(b"junk\n" + store.path.read_bytes())
    with pytest.raises(GateSetError, match="unreadable"):
        store.read()


def _world(tmp_path: Path) -> tuple[Settings, list[StageBPair], str]:
    raw = yaml.safe_load((REPO / "configs" / "providers.yaml").read_text(encoding="utf-8"))
    raw["judge"] = {"tier": "mock", "provider": "mock"}
    providers = tmp_path / "providers.yaml"
    providers.write_text(
        str(yaml.safe_dump(raw)),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
        encoding="utf-8",
    )
    settings = Settings(data_dir=tmp_path / "data", providers_config_path=providers)
    docs = [make_doc(n) for n in range(6)]
    location = settings.index_dir / "gate-1"
    location.mkdir(parents=True)
    backend = make_local_backend(uri_from_local_path(location), base_manifest(), create=True)
    try:
        assert backend.feed(docs).n_failed == 0
    finally:
        backend.close()
    pairs = [
        StageBPair(
            f"q{i}",
            query_hash_of(f"query {i}"),
            doc.segment_id,
            "scene_discovery",
            "en",
            f"query {i}",
        )
        for i in range(2)
        for doc in docs[:4]
    ]
    provider = build_provider("judge", load_providers_config(providers).get("judge"))
    try:
        partition = open_cache(
            provider.info,  # type: ignore[arg-type]
            load_judge_config(),
            root=settings.labels_dir / "tier2",
        ).identity.partition_name()
    finally:
        provider.close()
    return settings, pairs, partition


def _record(partition: str) -> SimpleNamespace:
    return SimpleNamespace(
        index_name="gate-1", identity=SimpleNamespace(judge_partition_id=partition)
    )


def test_the_local_judge_grades_the_pairs_from_the_gate_index_and_resumes(
    tmp_path: Path,
) -> None:
    settings, pairs, partition = _world(tmp_path)
    lines: list[str] = []
    judge = LocalStageBJudge(settings, _record(partition), announce=lines.append)  # type: ignore[arg-type]
    assert judge.partition_id == partition and judge.judge([]) == {}
    grades = judge.judge(pairs[:5])
    assert set(grades) == {p.key for p in pairs[:5]}
    assert all(0 <= g <= 4 for g in grades.values())
    again = judge.judge(pairs)
    assert {k: again[k] for k in grades} == grades and len(again) == len(pairs)
    assert "5 cached" in lines[-1]  # only the new pairs were judged


def test_the_local_judge_refuses_another_partition_and_unknown_segments(
    tmp_path: Path,
) -> None:
    settings, pairs, partition = _world(tmp_path)
    other = LocalStageBJudge(settings, _record("another"), announce=None)  # type: ignore[arg-type]
    with pytest.raises(JudgingIncompleteError, match="partition"):
        other.judge(pairs)
    judge = LocalStageBJudge(settings, _record(partition), announce=None)  # type: ignore[arg-type]
    missing = StageBPair(
        "q", "h" * 64, "01JDK3M9Q2R7T5V8X1ZB4C9999:sliding_2s:0000", "p", "en", "t"
    )
    with pytest.raises(JudgingIncompleteError, match="missing from the index"):
        judge.judge([missing])


def test_the_default_dependencies_use_the_committed_configs(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    deps = default_dependencies(settings)
    assert deps.ship is not None and deps.ship_error is None
    assert deps.config.looks.max_per_set_and_profile == 1  # ADR-0019 D-3 (was 3)
    assert deps.eval_config.bootstrap.B == deps.config.bootstrap.B
    assert deps.sources.corpus_episodes("nothing") == {}
