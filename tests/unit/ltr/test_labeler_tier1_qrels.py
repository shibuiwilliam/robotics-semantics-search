"""Tier 1 queries, splits, qrels (build/write/read), determinism and scale."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from robosearch.ltr._labels.queries import (
    LabeledQuery,
    QueryIntent,
    generate_queries,
    materialize_waveform,
)
from robosearch.ltr._labels.tier1_config import (
    LabelConfigError,
    Tier1Config,
    config_sha256,
    default_labels_config_path,
    load_tier1_config,
)
from robosearch.ltr._labels.tier1_qrels import (
    LabelPoolError,
    Qrels,
    build_tier1_qrels,
    candidate_pool,
    episode_of_segment_id,
    label_candidates,
    read_tier1_qrels,
    write_tier1_qrels,
)
from robosearch.ltr._labels.tier1_rules import label_vector
from robosearch.ltr._labels.tier1_splits import episode_fold, episode_split, split_name
from robosearch.schemas.events import PhysicsEventType
from robosearch.schemas.feature_log import query_hash_of
from robosearch.schemas.ltr import PARAM_TARGET_FEATURES, RankingProfile
from robosearch.schemas.search import EventQuery
from tests.unit.ltr.test_labeler_tier1_corpus import make_rows, make_table, ulid

P = RankingProfile
CFG: Tier1Config = load_tier1_config()
PER = {p: 20 for p in P}


# ------------------------------------------------------------------------------------ config
def test_default_config_loads_and_hashes_stably() -> None:
    assert default_labels_config_path().name == "labels.yaml"
    assert config_sha256(CFG) == config_sha256(load_tier1_config())
    changed = CFG.model_copy(update={"exclude_seed_episode": False})
    assert config_sha256(changed) != config_sha256(CFG)


def _edited(tmp_path: Path, section: tuple[str, ...], key: str, value: object) -> Path:
    """The default config with ``section[...][key] = value`` written to a temp file."""
    raw: dict[str, Any] = yaml.safe_load(default_labels_config_path().read_text())  # pyright: ignore[reportUnknownMemberType]
    node = raw
    for name in section:
        node = node[name]
    node[key] = value
    path = tmp_path / "labels.yaml"
    path.write_text(json.dumps(raw))  # JSON is valid YAML
    return path


def test_config_rejects_bad_values(tmp_path: Path) -> None:
    bad: list[tuple[tuple[str, ...], str, object]] = [
        ((), "bogus", 1),
        ((), "anomaly_tokens", ["NOT_AN_EVENT"]),
        (("rules", "sensor_anomaly_debug"), "grade2_min_sim", 0.9),
        (("rules", "sim_config_match"), "band4", 0.5),
        (("splits",), "n_folds", 2),
    ]
    for section, key, value in bad:
        with pytest.raises(LabelConfigError):
            load_tier1_config(_edited(tmp_path, section, key, value))
    with pytest.raises(LabelConfigError):
        load_tier1_config(tmp_path / "missing.yaml")
    # a benign edit loads and changes the hash
    ok = load_tier1_config(_edited(tmp_path, ("splits",), "n_folds", 4))
    assert ok.splits.n_folds == 4 and config_sha256(ok) != config_sha256(CFG)


# ------------------------------------------------------------------------------------ splits
def test_split_is_stable_and_corpus_independent() -> None:
    ids = [ulid(i) for i in range(1, 400)]
    folds = [episode_fold(e, 5, 0) for e in ids]
    assert folds == [episode_fold(e, 5, 0) for e in reversed(ids)][::-1]
    assert set(folds) == {0, 1, 2, 3, 4}
    assert all(0 <= f < 5 for f in folds)
    # a different seed reshuffles; the assignment of one episode never depends on the others
    assert folds != [episode_fold(e, 5, 1) for e in ids]
    assert episode_fold(ids[10], 5, 0) == folds[10]
    names = [episode_split(e, 5, 0) for e in ids]
    assert 0.5 < names.count("train") / len(ids) < 0.7
    assert split_name(4, 5) == "test" and split_name(3, 5) == "val" and split_name(0, 5) == "train"
    with pytest.raises(ValueError):
        episode_fold(ids[0], 2, 0)


def test_table_splits_follow_the_hash() -> None:
    table = make_table(50)
    cfg = CFG
    split = table.split_of_segments(cfg.splits.n_folds, cfg.splits.seed)
    for i in range(0, table.n_segments, 11):
        assert split[i] == episode_split(
            str(table.episode_ids[i]), cfg.splits.n_folds, cfg.splits.seed
        )


# ------------------------------------------------------------------------------------ queries
def test_queries_are_typed_hashed_and_consistent() -> None:
    table = make_table(60)
    qs = generate_queries(table, CFG, seed=1, per_profile=PER)
    assert len(qs) == 80
    ids = [q.query_id for q in qs]
    assert len(set(ids)) == len(ids)
    ep_split = {
        e: episode_split(e, CFG.splits.n_folds, CFG.splits.seed) for e in set(table.episode_ids)
    }
    for q in qs:
        assert q.split == ep_split[q.seed_episode_id]
        assert q.seed_segment_id.startswith(q.seed_episode_id)
        assert q.content_hash and len(q.content_hash) == 64
        if q.text is not None:
            assert q.query_hash == query_hash_of(q.text)
        for key, value in q.param_targets.items():
            assert key in PARAM_TARGET_FEATURES
            assert isinstance(value, str | float)
        if q.event_query is not None:
            EventQuery(
                tokens=tuple(PhysicsEventType(t) for t in q.event_query.tokens),
                max_gap=q.event_query.max_gap,
                ordered=q.event_query.ordered,
            )
    by = {p: [q for q in qs if q.profile is p] for p in P}
    assert all(len(v) == 20 for v in by.values())
    # scene discovery: both languages, text always present
    langs = {q.lang for q in by[P.scene_discovery]}
    assert langs == {"en", "ja"}
    assert all(q.text for q in by[P.scene_discovery])
    # anomaly: all three kinds appear; waveform specs only on waveform kinds
    kinds = {q.kind for q in by[P.sensor_anomaly_debug]}
    assert kinds == {"event", "waveform", "event_waveform"}
    for q in by[P.sensor_anomaly_debug]:
        assert (q.waveform is not None) == ("waveform" in q.kind)
        assert (q.event_query is not None) == (q.kind != "waveform")
        assert q.intent.event_tokens  # the GT signature is always known
        assert 0.8 <= (q.waveform.time_warp if q.waveform else 1.0) <= 1.25
    # sim config: targets from the seed, perturbed (not identical to the seed values)
    for q in by[P.sim_config_match]:
        assert q.param_targets
        assert "object_mass_kg" in q.param_targets or "surface_friction" in q.param_targets
    # mining: no numeric targets
    assert all(not q.param_targets for q in by[P.training_data_mining])


TEMPLATE_PHRASES = (
    "the episode succeeds",
    "contact starts",
    "pick-and-place of a",
    "the grasp is acquired",
    "fails due to",
    "peak contact force",
    "no physics events",
    "episode",
)


def test_scene_text_does_not_reuse_template_caption_phrasing() -> None:
    table = make_table(60)
    qs = generate_queries(table, CFG, seed=2, per_profile={**PER, P.scene_discovery: 200})
    for q in qs:
        if q.profile is P.scene_discovery and q.lang == "en":
            assert q.text is not None
            assert not any(ph in q.text.lower() for ph in TEMPLATE_PHRASES), q.text
        if q.profile is P.scene_discovery and q.lang == "ja":
            assert q.text is not None
            assert "このエピソード" not in q.text and "エピソードは" not in q.text, q.text


def test_query_hash_validator_detects_tampering() -> None:
    q = generate_queries(make_table(20), CFG, seed=1, per_profile={p: 1 for p in P})[0]
    data = q.model_dump(mode="json")
    data["seed_episode_id"] = ulid(999)
    with pytest.raises(ValueError):
        LabeledQuery.model_validate(data)
    assert LabeledQuery.model_validate(q.model_dump(mode="json")) == q


def test_intent_requires_nothing_but_is_typed() -> None:
    assert QueryIntent().event_tokens == ()
    with pytest.raises(ValueError):
        QueryIntent(bogus=1)  # type: ignore[call-arg]


# --------------------------------------------------------------------------------- waveforms
def _source(rows: int = 100, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(rows, 16)).astype(np.float32)


def test_waveform_materialisation_properties() -> None:
    table = make_table(40)
    qs = [
        q for q in generate_queries(table, CFG, seed=4, per_profile=PER) if q.waveform is not None
    ]
    assert qs
    src = _source()
    for q in qs:
        spec = q.waveform
        assert spec is not None
        a = materialize_waveform(spec, src)
        b = materialize_waveform(spec, src)
        assert a.dtype == np.float32 and a.ndim == 2 and a.shape[1] == 16
        assert np.isfinite(a).all()
        np.testing.assert_array_equal(a, b)
        assert abs(a.shape[0] - round(100 * spec.time_warp)) <= 1
        assert not np.array_equal(a[: min(a.shape[0], 100)], src[: min(a.shape[0], 100)])


def test_waveform_zero_variance_and_tiny_sources_are_guarded() -> None:
    q = next(
        q
        for q in generate_queries(make_table(30), CFG, seed=4, per_profile=PER)
        if q.waveform is not None
    )
    spec = q.waveform
    assert spec is not None
    flat = np.zeros((50, 16), dtype=np.float32)
    out = materialize_waveform(spec, flat)
    assert np.isfinite(out).all() and np.all(out == 0.0)
    one = materialize_waveform(spec, _source(1))
    assert one.shape[0] >= 2 and np.isfinite(one).all()
    with pytest.raises(ValueError):
        materialize_waveform(spec, np.zeros((0, 16), dtype=np.float32))
    with pytest.raises(ValueError):
        materialize_waveform(spec, np.zeros((10, 5), dtype=np.float32))


# --------------------------------------------------------------------------------------- qrels
def _qrels(seed: int = 3, n_ep: int = 50) -> tuple[Qrels, tuple[LabeledQuery, ...]]:
    table = make_table(n_ep)
    qs = generate_queries(table, CFG, seed=seed, per_profile=PER)
    return build_tier1_qrels(table, qs, CFG, seed=seed), qs


def test_pairs_never_cross_splits_and_exclude_the_seed_episode() -> None:
    table = make_table(50)
    qs = generate_queries(table, CFG, seed=3, per_profile=PER)
    qrels = build_tier1_qrels(table, qs, CFG, seed=3)
    by_id = {q.query_id: q for q in qs}
    n_folds, fseed = CFG.splits.n_folds, CFG.splits.seed
    assert len(qrels.query_ids) > 0
    for qid, sid in zip(qrels.query_ids, qrels.segment_ids, strict=True):
        q = by_id[str(qid)]
        ep = episode_of_segment_id(str(sid))
        assert ep != q.seed_episode_id
        assert episode_split(ep, n_folds, fseed) == q.split
    # the stats count the pool pairs per profile, positives per grade
    for p in P:
        st = qrels.stats[p.value]
        assert st.n_queries == 20
        assert st.pairs == sum(st.grade_counts.values())
        assert st.pairs > 0 and sum(st.grade_counts[g] for g in (1, 2, 3, 4)) == st.positives


def test_candidate_pool_is_split_pure_and_counts_match_stats() -> None:
    table = make_table(50)
    qs = generate_queries(table, CFG, seed=3, per_profile=PER)
    qrels = build_tier1_qrels(table, qs, CFG, seed=3)
    seg_split = table.split_of_segments(CFG.splits.n_folds, CFG.splits.seed)
    expected_pairs = {p.value: 0 for p in P}
    for q in qs:
        pool = candidate_pool(q, table, CFG)
        assert not pool[table.episode_ids == q.seed_episode_id].any()  # seed episode excluded
        assert (seg_split[pool] == q.split).all()  # one split only
        expected_pairs[q.profile.value] += int(pool.sum())
    assert {k: v.pairs for k, v in qrels.stats.items()} == expected_pairs
    # corpus scope (diagnostics only) keeps every split but still drops the seed episode
    corpus_cfg = CFG.model_copy(update={"pool_scope": "corpus"})
    q0 = qs[0]
    wide = candidate_pool(q0, table, corpus_cfg)
    assert len(set(seg_split[wide])) > 1 and not wide[table.episode_ids == q0.seed_episode_id].any()


def test_qrels_equal_label_function_on_the_pool() -> None:
    table = make_table(50)
    qs = generate_queries(table, CFG, seed=3, per_profile=PER)
    qrels = build_tier1_qrels(table, qs, CFG, seed=3)
    seg_split = table.split_of_segments(CFG.splits.n_folds, CFG.splits.seed)
    for q in qs[::7]:
        vec = label_vector(q, table, CFG)
        pool = (seg_split == q.split) & (table.episode_ids != q.seed_episode_id)
        expected = {
            str(table.segment_ids[i]): int(vec[i]) for i in np.flatnonzero(pool & (vec >= 1))
        }
        assert qrels.positives_of(q.query_id) == expected


def test_determinism_and_seed_sensitivity(tmp_path: Path) -> None:
    def run(seed: int, where: str) -> dict[str, bytes]:
        qrels, _ = _qrels(seed=seed)
        out = Path(write_tier1_qrels(qrels, str(tmp_path / where), corpus="synthetic"))
        return {
            n: (out / n).read_bytes() for n in ("qrels.parquet", "queries.jsonl", "manifest.json")
        }

    a, b, c = run(3, "a"), run(3, "b"), run(4, "c")
    assert a == b  # identical bytes in every file
    assert a["qrels.parquet"] != c["qrels.parquet"]
    assert a["queries.jsonl"] != c["queries.jsonl"]


def test_writer_reader_roundtrip_manifest_and_tamper(tmp_path: Path) -> None:
    qrels, qs = _qrels()
    out = Path(write_tier1_qrels(qrels, str(tmp_path), corpus="synthetic"))
    assert out.parent.name == "synthetic" and out.parent.parent == tmp_path
    manifest = json.loads((out / "manifest.json").read_text())
    for key in (
        "generator_version",
        "seed",
        "corpus_fingerprint",
        "config_sha256",
        "counts",
        "files",
        "version",
    ):
        assert key in manifest
    assert manifest["config_sha256"] == config_sha256(CFG)
    assert manifest["corpus_fingerprint"] == "f" * 64
    assert set(manifest["files"]) >= {"qrels.parquet", "queries.jsonl"}
    assert "/Users" not in json.dumps(manifest)
    back = read_tier1_qrels(str(out))
    assert back.queries == tuple(sorted(qs, key=lambda q: q.query_id))
    np.testing.assert_array_equal(back.segment_ids, qrels.segment_ids)
    np.testing.assert_array_equal(back.grades, qrels.grades)
    assert back.stats == qrels.stats
    # idempotent rewrite of identical content is fine; different content is refused
    assert write_tier1_qrels(qrels, str(tmp_path), corpus="synthetic") == str(out)
    other, _ = _qrels(seed=9)
    forced = Path(
        write_tier1_qrels(other, str(tmp_path), corpus="synthetic", version="manual-same")
    )
    with pytest.raises(FileExistsError):
        write_tier1_qrels(qrels, str(tmp_path), corpus="synthetic", version=forced.name)
    # tampering is detected
    f = out / "qrels.parquet"
    f.write_bytes(f.read_bytes()[:-1] + b"\x00")
    with pytest.raises(ValueError, match="sha256"):
        read_tier1_qrels(str(out))


def test_label_candidates_semantics() -> None:
    table = make_table(50)
    qs = generate_queries(table, CFG, seed=3, per_profile=PER)
    qrels = build_tier1_qrels(table, qs, CFG, seed=3)
    q = next(x for x in qs if x.profile is P.sim_config_match)
    pos = qrels.positives_of(q.query_id)
    assert pos
    seg_split = table.split_of_segments(CFG.splits.n_folds, CFG.splits.seed)
    in_pool = [
        str(table.segment_ids[i])
        for i in range(table.n_segments)
        if seg_split[i] == q.split and table.episode_ids[i] != q.seed_episode_id
    ]
    zero = next(s for s in in_pool if s not in pos)
    seed_seg = q.seed_segment_id
    foreign = next(
        str(table.segment_ids[i]) for i in range(table.n_segments) if seg_split[i] != q.split
    )
    got = label_candidates(qrels, q.query_id, [*pos, zero, seed_seg])
    assert got == {**pos, zero: 0}  # absent from the qrels -> 0; the seed episode is dropped
    with pytest.raises(LabelPoolError):
        label_candidates(qrels, q.query_id, [foreign])
    assert label_candidates(qrels, q.query_id, [foreign], foreign="drop") == {}
    assert label_candidates(qrels, q.query_id, [foreign], foreign="zero") == {foreign: 0}
    with pytest.raises(KeyError):
        label_candidates(qrels, "no-such-query", [zero])
    assert list(label_candidates(qrels, q.query_id, [zero, *pos])) == [zero, *pos]  # input order


def test_episode_of_segment_id() -> None:
    ep = ulid(5)
    assert episode_of_segment_id(f"{ep}:sliding_2s:003") == ep
    with pytest.raises(ValueError):
        episode_of_segment_id("not-a-segment")


# --------------------------------------------------------------------------------- group ids
def test_group_ids_for_group_kfold() -> None:
    qrels, _ = _qrels()
    groups = qrels.groups()
    assert set(groups) == {"episode_id", "query_id"}
    assert len(groups["episode_id"]) == len(groups["query_id"]) == len(qrels.query_ids)
    assert groups["episode_id"][0] == episode_of_segment_id(str(qrels.segment_ids[0]))


# ------------------------------------------------------------------------------------- scale
def test_vectorised_pipeline_scales_to_a_large_corpus() -> None:
    """10k segments / 1000 episodes x 40 queries finishes in seconds (no per-pair Python)."""
    rows = make_rows(1000, seed=13)
    from robosearch.ltr._labels.tier1_table import table_from_rows

    table = table_from_rows(rows, corpus="big", fingerprint="a" * 64)
    assert table.n_segments == 1000 * 10
    t0 = time.perf_counter()
    qs = generate_queries(table, CFG, seed=1, per_profile={p: 10 for p in P})
    qrels = build_tier1_qrels(table, qs, CFG, seed=1)
    elapsed = time.perf_counter() - t0
    total_pairs = sum(s.pairs for s in qrels.stats.values())
    assert total_pairs > 40 * 3000  # every query sees its split pool (>= ~60% of 10k)
    assert elapsed < 30.0, elapsed


def test_tiny_corpus_does_not_crash() -> None:
    table = make_table(3)
    qs = generate_queries(table, CFG, seed=1, per_profile={p: 3 for p in P})
    qrels = build_tier1_qrels(table, qs, CFG, seed=1)
    assert isinstance(qrels.stats, dict)
