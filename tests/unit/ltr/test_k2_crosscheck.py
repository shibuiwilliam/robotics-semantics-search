"""P7-K2 cross-check judge runner: inputs, guards, partitioning, resume, template captions."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch.ltr._labels import k2_crosscheck as k2
from robosearch.ltr._labels.judge import JudgeConfig
from robosearch.ltr._labels.judge_cache import JudgeIdentity, Tier2Qrels
from robosearch.ltr._labels.judge_prompt import PROMPT_VERSION, PromptOptions
from robosearch.ltr._labels.k2_crosscheck import (
    K2Error,
    K2JudgeRefusedError,
    PairRow,
    VisualQuery,
    check_cross_check_judge,
    read_pairs,
    read_queries,
    run_k2,
    select_pairs,
)
from robosearch.ltr._labels.k2_stats import query_grades
from robosearch.providers.base import ProviderInfo
from robosearch.schemas import CaptionSource, SegmentDocument
from robosearch.schemas.feature_log import query_hash_of
from robosearch.settings import Tier, clear_settings_cache
from tests.unit.ltr.test_judge_support import FakeJudge

CODER = "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"
CODER_REV = "019cc73c45c770444708a6dd8690c66243cc5c80"
ER_TEXT = "ER-CAPTION-SENTINEL the gripper pinches a ball above the blue table"

Q1 = "a ball is carried by the arm and set down gently on the table"
Q2 = "right after the arm lifts a cylinder, it slides out between the fingers"


def _jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _queries_file(tmp_path: Path) -> Path:
    return _jsonl(
        tmp_path / "queries.jsonl",
        [
            {"id": "v1-en-001", "language": "en", "text": Q1, "intended_gates": {"x": 1}},
            {"id": "v1-ja-002", "language": "ja", "text": Q2},
        ],
    )


def _pair_rows(segments: Sequence[SegmentDocument], n: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(n):
        seg = segments[i]
        rows.append(
            {
                "query_id": "v1-en-001" if i % 2 == 0 else "v1-ja-002",
                "segment_id": seg.segment_id,
                "episode_id": seg.episode_id,
                "sources": ["bench-diverse"] if i % 3 else ["bench-diverse", "bench-diverse-er"],
            }
        )
    return rows


def _docs(segments: Sequence[SegmentDocument]) -> k2.DocumentSource:
    by_id = {s.segment_id: s for s in segments}

    def load(ids: Sequence[str]) -> Mapping[str, SegmentDocument]:
        return {i: by_id[i] for i in ids if i in by_id}

    return load


def _setup(
    tmp_path: Path, segments: Sequence[SegmentDocument], n: int
) -> tuple[list[PairRow], dict[str, VisualQuery]]:
    queries = read_queries(_queries_file(tmp_path))
    pairs = read_pairs(_jsonl(tmp_path / "pairs.jsonl", _pair_rows(segments, n)), queries)
    return pairs, queries


# ----------------------------------------------------------------------------- inputs
def test_queries_and_pairs_are_read(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    pairs, queries = _setup(tmp_path, fixture_segments, 6)
    assert set(queries) == {"v1-en-001", "v1-ja-002"}
    assert queries["v1-en-001"].query_hash == query_hash_of(Q1)
    assert len(pairs) == 6
    assert pairs == sorted(pairs, key=lambda p: (p.query_id, p.segment_id))
    assert pairs[0].sources


Row = dict[str, Any]


def _unknown_column(r: Row) -> Row:
    return {**r, "extra": 1}


def _missing_column(r: Row) -> Row:
    return {k: v for k, v in r.items() if k != "episode_id"}


def _unknown_query(r: Row) -> Row:
    return {**r, "query_id": "v9-unknown"}


def _wrong_episode(r: Row) -> Row:
    return {**r, "episode_id": "01JDK3M9Q2R7T5V8X1ZB4C6D0B"}


def _no_sources(r: Row) -> Row:
    return {**r, "sources": []}


def _int_sources(r: Row) -> Row:
    return {**r, "sources": 3}


def _empty_segment(r: Row) -> Row:
    return {**r, "segment_id": ""}


@pytest.mark.parametrize(
    "mutate",
    [
        _unknown_column,
        _missing_column,
        _unknown_query,
        _wrong_episode,
        _no_sources,
        _int_sources,
        _empty_segment,
    ],
)
def test_pairs_fail_closed(
    tmp_path: Path, fixture_segments: list[SegmentDocument], mutate: Callable[[Row], Row]
) -> None:
    queries = read_queries(_queries_file(tmp_path))
    rows = _pair_rows(fixture_segments, 3)
    rows[1] = mutate(rows[1])
    with pytest.raises(K2Error):
        read_pairs(_jsonl(tmp_path / "p.jsonl", rows), queries)


def test_step1_columns_and_string_sources_are_accepted(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    queries = read_queries(_queries_file(tmp_path))
    rows = [
        {
            **r,
            "sources": "overlay",
            "rendered": True,
            "rank_base": None,
            "rank_overlay": 3,
            "rrf_score_base": None,
            "rrf_score_overlay": 0.0123,
        }
        for r in _pair_rows(fixture_segments, 2)
    ]
    pairs = read_pairs(_jsonl(tmp_path / "p.jsonl", rows), queries)
    assert [p.sources for p in pairs] == [("overlay",), ("overlay",)]


def test_duplicate_pair_and_bad_files_fail_closed(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    queries = read_queries(_queries_file(tmp_path))
    rows = _pair_rows(fixture_segments, 2)
    with pytest.raises(K2Error, match="duplicate pair"):
        read_pairs(_jsonl(tmp_path / "p.jsonl", [*rows, rows[0]]), queries)
    with pytest.raises(K2Error, match="cannot read"):
        read_pairs(tmp_path / "missing.jsonl", queries)
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(K2Error, match="invalid JSON"):
        read_pairs(bad, queries)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(K2Error, match="no rows"):
        read_pairs(empty, queries)


def test_queries_fail_closed(tmp_path: Path) -> None:
    base = {"id": "a", "language": "en", "text": Q1}
    cases: list[list[dict[str, Any]]] = [
        [{**base, "gates": 1}],  # unknown column
        [{"id": "a", "text": Q1}],  # missing language
        [base, {**base, "text": Q2}],  # duplicate id
        [base, {**base, "id": "b"}],  # same text twice
        [{**base, "text": "  "}],
    ]
    for rows in cases:
        with pytest.raises(K2Error):
            read_queries(_jsonl(tmp_path / "q.jsonl", rows))


def test_select_pairs_is_seeded_and_limited() -> None:
    pairs = [PairRow("q", f"01JDK3M9Q2R7T5V8X1ZB4C6D0A:s:{i:04d}", "x", ("a",)) for i in range(40)]
    pairs = [
        PairRow(p.query_id, p.segment_id, p.segment_id.partition(":")[0], p.sources) for p in pairs
    ]
    first = select_pairs(pairs, limit=30, seed=0)
    assert first == select_pairs(list(reversed(pairs)), limit=30, seed=0)
    assert len(first) == 30 and len(set(first)) == 30
    assert first != select_pairs(pairs, limit=30, seed=1)
    assert [p.segment_id for p in select_pairs(pairs, limit=None, seed=0)] == sorted(
        p.segment_id for p in pairs
    )
    with pytest.raises(K2Error):
        select_pairs(pairs, limit=0, seed=0)


# ----------------------------------------------------------------------------- guards
def _info(model: str, revision: str | None, tier: Tier = Tier.LOCAL) -> ProviderInfo:
    return ProviderInfo(
        provider="mlx_local", model=model, revision=revision, tier=tier, task="judge"
    )


def test_pinned_7b_and_api_are_refused() -> None:
    cfg = JudgeConfig()
    with pytest.raises(K2JudgeRefusedError, match="pinned"):
        check_cross_check_judge(_info(k2.PINNED_JUDGE_MODEL, k2.PINNED_JUDGE_REVISION), cfg)
    with pytest.raises(K2JudgeRefusedError, match="api"):
        check_cross_check_judge(_info(CODER, CODER_REV, Tier.API), cfg)
    with pytest.raises(K2JudgeRefusedError, match="revision"):
        check_cross_check_judge(_info(CODER, None), cfg)


def test_expectations_must_match() -> None:
    cfg = JudgeConfig()
    check_cross_check_judge(
        _info(CODER, CODER_REV), cfg, expect_model=CODER, expect_revision=CODER_REV
    )
    with pytest.raises(K2JudgeRefusedError, match="expected"):
        check_cross_check_judge(_info(CODER, CODER_REV), cfg, expect_model="other/model")
    with pytest.raises(K2JudgeRefusedError, match="expected"):
        check_cross_check_judge(_info(CODER, CODER_REV), cfg, expect_revision="0" * 40)


def test_two_model_ids_give_two_partitions_carrying_model_and_revision() -> None:
    cfg = JudgeConfig()
    a = check_cross_check_judge(_info(CODER, CODER_REV), cfg)
    b = check_cross_check_judge(_info("mlx-community/Other-Judge-4bit", CODER_REV), cfg)
    pinned = JudgeIdentity(
        provider="mlx_local",
        model=k2.PINNED_JUDGE_MODEL,
        revision=k2.PINNED_JUDGE_REVISION,
        prompt_version=PROMPT_VERSION,
        options_hash=PromptOptions().options_hash(),
    )
    names = {a.partition_name(), b.partition_name(), pinned.partition_name()}
    assert len(names) == 3
    assert a.partition_name().startswith("mlx-community-Qwen2.5-Coder-7B-Instruct-4bit__019cc73c")
    assert "tier2-judge-v2s" in a.partition_name()
    assert pinned.partition_name().startswith("mlx-community-Qwen2.5-7B-Instruct-4bit__c26a38f6")
    # the guard's slug mirror agrees with the cache's partition name
    assert a.partition_name().startswith(
        f"{k2._safe_slug(CODER, 48)}__{k2._safe_slug(CODER_REV, 16)}__"  # pyright: ignore[reportPrivateUsage]
    )


def test_same_model_other_revision_is_a_different_partition() -> None:
    cfg = JudgeConfig()
    ident = check_cross_check_judge(_info(k2.PINNED_JUDGE_MODEL, "1" * 40), cfg)
    other = JudgeIdentity.from_provider(
        _info(k2.PINNED_JUDGE_MODEL, k2.PINNED_JUDGE_REVISION),
        prompt_version=PROMPT_VERSION,
        options_hash=PromptOptions().options_hash(),
    )
    assert ident.partition_name() != other.partition_name()


# ----------------------------------------------------------------------------- run
def _run(
    judge: FakeJudge,
    tmp_path: Path,
    segments: Sequence[SegmentDocument],
    n: int = 6,
    **kw: Any,
) -> k2.K2Outcome:
    pairs, queries = _setup(tmp_path, segments, n)
    return run_k2(
        judge,
        pairs=pairs,
        queries=queries,
        documents=_docs(segments),
        cache_root=tmp_path / "tier2",
        config=JudgeConfig(),
        announce=None,
        **kw,
    )


def test_partition_is_keyed_on_the_judge_and_a_rerun_costs_no_call(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    coder = FakeJudge(model=CODER, revision=CODER_REV)
    out = _run(coder, tmp_path, fixture_segments)
    assert coder.n_calls == 6 and out.report.n_judged == 6 and out.n_cached == 0
    assert out.partition.startswith("mlx-community-Qwen2.5-Coder-7B-Instruct-4bit__019cc73c")
    again = FakeJudge(model=CODER, revision=CODER_REV)
    out2 = _run(again, tmp_path, fixture_segments)
    assert again.n_calls == 0 and out2.n_cached == 6 and out2.report.n_judged == 0
    # another model id lands in another partition and judges everything again
    other = FakeJudge(model="mlx-community/Other-Judge-4bit", revision=CODER_REV)
    out3 = _run(other, tmp_path, fixture_segments)
    assert other.n_calls == 6 and out3.partition != out.partition
    assert sorted(p.name for p in (tmp_path / "tier2").iterdir()) == sorted(
        [out.partition, out3.partition]
    )
    # the 7B partition directory was never created
    assert not [p for p in (tmp_path / "tier2").iterdir() if "Qwen2.5-7B" in p.name]


def test_pinned_judge_is_refused_before_any_io(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    pinned = FakeJudge(model=k2.PINNED_JUDGE_MODEL, revision=k2.PINNED_JUDGE_REVISION)
    with pytest.raises(K2JudgeRefusedError):
        _run(pinned, tmp_path, fixture_segments)
    assert pinned.n_calls == 0 and not (tmp_path / "tier2").exists()


def test_dry_run_prints_numbers_and_makes_no_call_or_write(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    lines: list[str] = []
    judge = FakeJudge(model=CODER, revision=CODER_REV)
    pairs, queries = _setup(tmp_path, fixture_segments, 6)
    kwargs: dict[str, Any] = {
        "pairs": pairs,
        "queries": queries,
        "documents": _docs(fixture_segments),
        "cache_root": tmp_path / "tier2",
        "config": JudgeConfig(),
        "announce": lines.append,
    }
    out = run_k2(judge, dry_run=True, sec_per_pair=2.5, **kwargs)
    assert judge.n_calls == 0 and not (tmp_path / "tier2").exists()
    assert (out.n_pairs, out.n_cached, out.n_calls_needed) == (6, 0, 6)
    assert out.est_input_tokens > 6 * 600 / 4
    assert out.est_seconds == pytest.approx(15.0)
    text = "\n".join(lines)
    assert "6 pairs" in text and "6 cached" not in text and "estimated 15 s" in text
    # after a real run of 2 pairs the dry run sees them cached
    run_k2(judge, limit=2, seed=0, **kwargs)
    again = run_k2(judge, dry_run=True, sec_per_pair=2.0, **kwargs)
    assert (again.n_pairs, again.n_cached, again.n_calls_needed) == (6, 2, 4)
    assert again.est_seconds == pytest.approx(8.0)


def test_limit_runs_a_seeded_prefix_and_the_full_run_only_adds_the_rest(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    judge = FakeJudge(model=CODER, revision=CODER_REV)
    first = _run(judge, tmp_path, fixture_segments, 8, limit=3, seed=5)
    assert judge.n_calls == 3 and first.report.n_judged == 3
    asked = [r.query for r in judge.requests]
    # the same seed repeats the same pairs: nothing is called again
    judge2 = FakeJudge(model=CODER, revision=CODER_REV)
    _run(judge2, tmp_path, fixture_segments, 8, limit=3, seed=5)
    assert judge2.n_calls == 0
    judge3 = FakeJudge(model=CODER, revision=CODER_REV)
    full = _run(judge3, tmp_path, fixture_segments, 8)
    assert judge3.n_calls == 5 and full.n_cached == 3 and len(asked) == 3


def test_judge_sees_physics_facts_and_the_template_caption(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    judge = FakeJudge(model=CODER, revision=CODER_REV)
    _run(judge, tmp_path, fixture_segments, 2)
    req = judge.requests[0]
    assert req.prompt is not None
    assert req.query in (Q1, Q2) and f"Query: {req.query}" in req.prompt
    assert "Caption (en, template):" in req.candidate_caption
    assert "Physics events in time order:" in req.candidate_caption
    assert "Grading rubric" in req.prompt and '"grade"' in req.prompt
    assert req.facts is not None


def test_er_caption_never_reaches_the_prompt(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    base = fixture_segments[:4]
    overlay = [
        s.model_copy(update={"auto_caption_en": ER_TEXT, "caption_source": CaptionSource.vlm})
        for s in base
    ]
    assert all(ER_TEXT in o.auto_caption_en for o in overlay)
    # the runner reads the BASE documents: the ER text is absent from every request it makes
    judge = FakeJudge(model=CODER, revision=CODER_REV)
    _run(judge, tmp_path, base, 4)
    assert judge.n_calls == 4
    for r in judge.requests:
        assert "ER-CAPTION-SENTINEL" not in (r.prompt or "")
        assert "ER-CAPTION-SENTINEL" not in r.candidate_caption
        assert "template" in r.candidate_caption
    # a document source that serves the overlay documents is refused before a call
    trap = FakeJudge(model=CODER, revision=CODER_REV)
    (tmp_path / "o").mkdir()
    pairs, queries = _setup(tmp_path / "o", overlay, 4)
    with pytest.raises(K2Error, match="non-template caption"):
        run_k2(
            trap,
            pairs=pairs,
            queries=queries,
            documents=_docs(overlay),
            cache_root=tmp_path / "tier2b",
            config=JudgeConfig(),
            announce=None,
        )
    assert trap.n_calls == 0 and not (tmp_path / "tier2b").exists()


def test_missing_segment_fails_closed_before_any_call(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    judge = FakeJudge(model=CODER, revision=CODER_REV)
    pairs, queries = _setup(tmp_path, fixture_segments, 4)
    with pytest.raises(K2Error, match="missing from the index"):
        run_k2(
            judge,
            pairs=pairs,
            queries=queries,
            documents=_docs(fixture_segments[:2]),
            cache_root=tmp_path / "tier2",
            config=JudgeConfig(),
            announce=None,
        )
    assert judge.n_calls == 0


def test_graded_partition_becomes_per_query_grades(
    tmp_path: Path, fixture_segments: list[SegmentDocument]
) -> None:
    from robosearch.ltr._labels.judge import open_cache

    judge = FakeJudge(model=CODER, revision=CODER_REV)
    pairs, queries = _setup(tmp_path, fixture_segments, 6)
    _run(judge, tmp_path, fixture_segments, 6)
    cache = open_cache(judge.info, JudgeConfig(), root=tmp_path / "tier2")
    qrels = Tier2Qrels.from_cache(cache)
    grades = query_grades(qrels, {q: v.text for q, v in queries.items()})
    assert set(grades) == {"v1-en-001", "v1-ja-002"}
    assert sum(len(v) for v in grades.values()) == 6
    first = pairs[0]
    assert grades[first.query_id][first.segment_id] in range(5)


# ----------------------------------------------------------------------------- command line
def _fake_documents(segments: Sequence[SegmentDocument]) -> Callable[[str], k2.DocumentSource]:
    def factory(_index_name: str) -> k2.DocumentSource:
        return _docs(segments)

    return factory


def _providers_yaml(tmp_path: Path) -> Path:
    repo = Path(__file__).resolve().parents[3] / "configs" / "providers.yaml"
    raw: dict[str, Any] = yaml.safe_load(repo.read_text(encoding="utf-8"))
    raw["judge"] = {"tier": "mock", "provider": "mock"}
    out = tmp_path / "providers.yaml"
    out.write_text(json.dumps(raw), encoding="utf-8")  # JSON is YAML
    return out


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("ROBOSEARCH_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(_providers_yaml(tmp_path)))
    clear_settings_cache()
    yield tmp_path
    clear_settings_cache()


def test_main_dry_run_and_run_with_a_mock_judge_row(
    cli_env: Path,
    fixture_segments: list[SegmentDocument],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tmp_path = cli_env
    queries_path = _queries_file(tmp_path)
    pairs_path = _jsonl(tmp_path / "pairs.jsonl", _pair_rows(fixture_segments, 6))
    monkeypatch.setattr(k2, "_documents_from_index", _fake_documents(fixture_segments))
    base = ["--pairs", str(pairs_path), "--queries", str(queries_path)]

    assert k2.main(["run", *base, "--dry-run", "--sec-per-pair", "3"]) == 0
    out = capsys.readouterr().out
    assert "6 pairs" in out and "estimated 18 s" in out
    assert not (tmp_path / "data" / "labels" / "tier2").exists()

    assert k2.main(["run", *base, "--limit", "2"]) == 0
    assert k2.main(["run", *base]) == 0
    grades_path = tmp_path / "grades.json"
    assert k2.main(["grades", *base, "--out", str(grades_path)]) == 0
    payload = json.loads(grades_path.read_text(encoding="utf-8"))
    assert payload["n_graded"] == 6 and set(payload["grades"]) == {"v1-en-001", "v1-ja-002"}
    assert payload["partition"].startswith("mock__mock__tier2-judge-v2s")


def test_main_refuses_the_pinned_7b_row_and_bad_inputs(
    cli_env: Path,
    fixture_segments: list[SegmentDocument],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import robosearch.providers.factory as factory

    tmp_path = cli_env
    queries_path = _queries_file(tmp_path)
    pairs_path = _jsonl(tmp_path / "pairs.jsonl", _pair_rows(fixture_segments, 4))
    monkeypatch.setattr(k2, "_documents_from_index", _fake_documents(fixture_segments))
    pinned = FakeJudge(model=k2.PINNED_JUDGE_MODEL, revision=k2.PINNED_JUDGE_REVISION)

    def build_pinned(*_args: object, **_kwargs: object) -> FakeJudge:
        return pinned

    monkeypatch.setattr(factory, "build_provider", build_pinned)
    base = ["--pairs", str(pairs_path), "--queries", str(queries_path)]
    assert k2.main(["run", *base]) == 2
    assert "pinned" in capsys.readouterr().err
    assert pinned.n_calls == 0 and not (tmp_path / "data" / "labels" / "tier2").exists()

    missing = ["--pairs", str(tmp_path / "nope.jsonl"), "--queries", str(queries_path)]
    assert k2.main(["run", *missing]) == 2
    assert "cannot read" in capsys.readouterr().err
