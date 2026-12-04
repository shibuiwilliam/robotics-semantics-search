"""Japanese-baseline switch J3 (ADR-0019 D-5): ``cjk_rrf_weights`` of ``profiles.yaml``.

A per-channel RRF multiplier that applies only to queries whose text contains Japanese (the
router's CJK pattern). The default is empty: every weight stays 1.0 / the profile's ``rrf_weights``.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch.schemas import (
    ParsedSearchPlan,
    QueryVectorKey,
    RankingProfile,
    RecallChannel,
    VectorQuery,
)
from robosearch.search._orchestrator.config import (
    ProfilesConfig,
    ProfilesConfigError,
    default_profiles_path,
    load_profiles_config,
    parse_profiles_config,
)
from robosearch.search.query_router import QueryRouter
from tests.unit.search.cjk_switch_support import (
    CJK,
    gold_texts,
    rankings,
    requests_digest,
    with_cjk_weights,
)
from tests.unit.search.test_cjk_embed_switch import GOLD_REQUESTS_SHA256
from tests.unit.search.test_orchestrator_support import (
    AlignedText,
    doc,
    hits,
    make_backend,
    make_orchestrator,
)

ANN_TEXT = "ann_text:text_to_text_emb"
J3 = {RecallChannel.ann_text: 0.5}
JA, EN = "力覚スパイクと滑りが同時に起きた", "force spike and slip at the same time"


def _raw() -> dict[str, Any]:
    return yaml.safe_load(default_profiles_path().read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _plan() -> ParsedSearchPlan:
    return ParsedSearchPlan(
        lexical_query="force spike",
        vector_queries=(VectorQuery(key=QueryVectorKey.text_to_text_emb, embed_text="x"),),
        ranking_profile=RankingProfile.scene_discovery,
    )


def _fuse(profiles: ProfilesConfig, text: str | None) -> list[tuple[str, float]]:
    """bm25f = [s1], ann_text = [s0]: unweighted they tie (s0 wins by id), J3 puts s1 first."""
    docs = [doc(i, episode=i) for i in range(2)]
    s0, s1 = docs[0].segment_id, docs[1].segment_id
    backend = make_backend(docs, script={"bm25f": hits(s1), ANN_TEXT: hits(s0)})
    with make_orchestrator(backend, profiles=profiles, text_embedder=AlignedText()) as orch:
        response = orch.search(text, plan=_plan())
    return [(c.segment_id, c.rrf_score) for c in response.candidates]


# -------------------------------------------------------------------------------- the default
def test_default_is_empty_for_every_profile() -> None:
    cfg = load_profiles_config()
    for p in RankingProfile:
        assert dict(cfg.get(p).cjk_rrf_weights) == {}
    assert dict(parse_profiles_config(_raw()).get("scene_discovery").cjk_rrf_weights) == {}


def test_default_recall_requests_are_the_pre_switch_ones(router: QueryRouter) -> None:
    # the committed profiles.yaml: JA and EN gold queries send exactly the old requests
    assert requests_digest(router, gold_texts(), load_profiles_config()) == GOLD_REQUESTS_SHA256


def test_default_rankings_equal_an_explicit_empty_weight_map(router: QueryRouter) -> None:
    base = load_profiles_config()
    explicit = with_cjk_weights(base, {})
    texts = gold_texts()
    assert rankings(router, base, texts) == rankings(router, explicit, texts)


def test_default_fuses_unweighted_for_japanese_and_english_text() -> None:
    base = load_profiles_config()
    ja, en = _fuse(base, JA), _fuse(base, EN)
    assert ja == en
    assert [score for _, score in ja] == [pytest.approx(1 / 61)] * 2


# --------------------------------------------------------------------------------- J3 weights
def test_j3_halves_the_ann_text_leg_for_japanese_text_only() -> None:
    j3 = with_cjk_weights(load_profiles_config(), J3)
    docs = [doc(i, episode=i) for i in range(2)]
    s0, s1 = docs[0].segment_id, docs[1].segment_id
    assert _fuse(j3, JA) == [(s1, pytest.approx(1 / 61)), (s0, pytest.approx(0.5 / 61))]
    # English text, a plan without text and blank text are all unchanged
    unweighted = _fuse(load_profiles_config(), EN)
    assert _fuse(j3, EN) == unweighted
    assert _fuse(j3, None) == unweighted
    assert _fuse(j3, "   ") == unweighted
    assert unweighted[0][0] == s0  # the tie that J3 breaks for Japanese text


def test_j3_does_not_change_the_other_legs() -> None:
    j3 = with_cjk_weights(load_profiles_config(), J3)
    docs = [doc(i, episode=i) for i in range(3)]
    ids = [d.segment_id for d in docs]
    backend = make_backend(docs, script={"bm25f": hits(ids[0], ids[1], ids[2])})
    with make_orchestrator(backend, profiles=j3) as orch:
        response = orch.search(JA, plan=ParsedSearchPlan(lexical_query="force"))
    got = {c.segment_id: c.rrf_score for c in response.candidates}
    assert got == {
        ids[0]: pytest.approx(1 / 61),
        ids[1]: pytest.approx(1 / 62),
        ids[2]: pytest.approx(1 / 63),
    }


def test_j3_composes_with_the_profiles_own_rrf_weights() -> None:
    base = load_profiles_config()
    updated = {
        p: s.model_copy(update={"rrf_weights": {RecallChannel.bm25f: 2.0}, "cjk_rrf_weights": J3})
        for p, s in base.profiles.items()
    }
    cfg = base.model_copy(update={"profiles": updated})
    ja = dict(_fuse(cfg, JA))
    en = dict(_fuse(cfg, EN))
    docs = [doc(i, episode=i) for i in range(2)]
    s0, s1 = docs[0].segment_id, docs[1].segment_id
    assert ja[s1] == pytest.approx(2.0 / 61) and ja[s0] == pytest.approx(0.5 / 61)  # both apply
    assert en[s1] == pytest.approx(2.0 / 61) and en[s0] == pytest.approx(1 / 61)  # bm25f only


def test_j3_leaves_every_non_cjk_gold_ranking_and_every_request_unchanged(
    router: QueryRouter,
) -> None:
    base = load_profiles_config()
    j3 = with_cjk_weights(base, J3)
    non_cjk = [t for t in gold_texts() if not CJK.search(t)]
    assert len(non_cjk) >= 50
    assert rankings(router, base, non_cjk) == rankings(router, j3, non_cjk)
    # requests never carry weights: all 145 gold queries send the same requests under J3
    assert requests_digest(router, gold_texts(), j3) == GOLD_REQUESTS_SHA256


def test_j3_changes_some_japanese_gold_rankings(router: QueryRouter) -> None:
    base = load_profiles_config()
    j3 = with_cjk_weights(base, J3)
    cjk = [t for t in gold_texts() if CJK.search(t)]
    a, b = rankings(router, base, cjk), rankings(router, j3, cjk)
    assert any(x != y for x, y in zip(a, b, strict=True))


# ----------------------------------------------------------------------- loading and validation
def _raw_with(defaults: dict[str, Any], profiles: dict[str, Any] | None = None) -> dict[str, Any]:
    raw = _raw()
    raw["defaults"] = {**raw["defaults"], **defaults}
    if profiles is not None:
        raw["profiles"] = profiles
    return raw


def test_j3_loads_from_defaults_and_a_profile_can_override_it() -> None:
    raw = _raw_with(
        {"cjk_rrf_weights": {"ann_text": 0.5}},
        {
            "scene_discovery": {},
            "sensor_anomaly_debug": {"cjk_rrf_weights": {}},
            "training_data_mining": {"cjk_rrf_weights": {"ann_text": 0.25, "bm25f": 2.0}},
            "sim_config_match": {},
        },
    )
    cfg = parse_profiles_config(raw)
    assert dict(cfg.get("scene_discovery").cjk_rrf_weights) == {RecallChannel.ann_text: 0.5}
    assert dict(cfg.get("sensor_anomaly_debug").cjk_rrf_weights) == {}
    assert dict(cfg.get("training_data_mining").cjk_rrf_weights) == {
        RecallChannel.ann_text: 0.25,
        RecallChannel.bm25f: 2.0,
    }
    assert dict(cfg.get("sim_config_match").cjk_rrf_weights) == {RecallChannel.ann_text: 0.5}


@pytest.mark.parametrize(
    "bad",
    [
        {"ann_text": 0.0},
        {"ann_text": -0.5},
        {"ann_text": math.nan},
        {"ann_text": math.inf},
        {"ann_text": "heavy"},
        {"ann_texts": 0.5},
        {"not_a_channel": 0.5},
        [0.5],
        0.5,
    ],
)
def test_invalid_weights_are_refused(bad: object) -> None:
    with pytest.raises(ProfilesConfigError, match="cjk_rrf_weights"):
        parse_profiles_config(_raw_with({"cjk_rrf_weights": bad}))
    profile_level = {
        "scene_discovery": {"cjk_rrf_weights": bad},
        "sensor_anomaly_debug": {},
        "training_data_mining": {},
        "sim_config_match": {},
    }
    with pytest.raises(ProfilesConfigError, match="cjk_rrf_weights"):
        parse_profiles_config(_raw_with({}, profile_level))


def test_unknown_profile_keys_are_still_refused() -> None:
    with pytest.raises(ProfilesConfigError):
        parse_profiles_config(_raw_with({"cjk_rrf_weight": {"ann_text": 0.5}}))


def _scratch(path: Path, weights: dict[str, float]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = _raw_with({"cjk_rrf_weights": weights})
    text: str = yaml.safe_dump(raw, sort_keys=False)  # pyright: ignore[reportUnknownMemberType]
    path.write_text(text, encoding="utf-8")
    return path


def test_content_hash_and_parsed_diff_change_with_the_key(tmp_path: Path) -> None:
    a = _scratch(tmp_path / "a" / "profiles.yaml", {})
    b = _scratch(tmp_path / "b" / "profiles.yaml", {"ann_text": 0.5})
    c = _scratch(tmp_path / "c" / "profiles.yaml", {"ann_text": 0.6})
    hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p in (a, b, c)}
    assert len(hashes) == 3
    da = load_profiles_config(a).model_dump(mode="json")["profiles"]
    db = load_profiles_config(b).model_dump(mode="json")["profiles"]
    changed = sorted(k for k in da if da[k] != db[k])
    assert changed == sorted(p.value for p in RankingProfile)
    for k in changed:
        assert {f for f in da[k] if da[k][f] != db[k][f]} == {"cjk_rrf_weights"}
