"""Japanese-baseline switch J1 / J2 of the router (ADR-0019 D-5): ``cjk_embed_text`` in router.yaml.

C0 (default) embeds ``"<original> (<lexical_query>)"``, J1 the cleaned original only, J2 the lexical
query when it is non-empty (else the original). Only text matching the router's CJK pattern is
affected; plans of other text are identical for every value.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch.schemas import ParsedSearchPlan, QueryVectorKey
from robosearch.search._router.config import (
    RouterConfig,
    RouterConfigError,
    default_config_dir,
    load_router_config,
)
from robosearch.search._router.embed_text import CjkEmbedText, compose_embed_text, has_cjk
from robosearch.search.query_router import QueryRouter, safe_plan
from tests.unit.search.cjk_switch_support import CJK, gold_texts, plans_digest, requests_digest

# Computed from the tree before the switches existed (HEAD of phase-4-iteration-2): the default
# must keep producing exactly these plans / recall requests for the 145 gold queries.
# Re-pinned by P6-C2 for ADR-0021 D-11: the 10 gold queries naming a box, cube or cylinder
# (gold_support.P6_SHAPE_RULE) gain one appended `mjcf_entities` filter and nothing else; with
# those filters stripped the plans / requests reproduce the previous pins exactly
# (plans e9649b9b368ec22a0b139e236684866b28dc975dbca0bd34df9ff0ac3c50556a,
# requests 09761055100ba7777c4e88f04cddbcceaad81367d25e315c2914408351c9a7b8).
GOLD_PLANS_SHA256 = "00c7bda5ab34aea0dd6227fe14bf767988f5f331301c084e10d56b603a8063d3"
GOLD_REQUESTS_SHA256 = "b14cb363fd77aadbd85063fcd7d22bfdb91e03ea539b8c2dc0ea31139e05cf69"
MODES: tuple[str, ...] = ("original_with_lexical", "original", "lexical_or_original")


def _router_with(router: QueryRouter, mode: str) -> QueryRouter:
    cfg = router.config.model_copy(update={"cjk_embed_text": mode})
    return QueryRouter(cfg, router.glossary)


def _text_vector(plan: ParsedSearchPlan) -> str | None:
    found = [v.embed_text for v in plan.vector_queries if v.key is QueryVectorKey.text_to_text_emb]
    return found[0] if found else None


def _without_text_vector(plan: ParsedSearchPlan) -> dict[str, Any]:
    dumped = plan.model_dump(mode="json")
    dumped["vector_queries"] = [
        v for v in dumped["vector_queries"] if v["key"] != QueryVectorKey.text_to_text_emb.value
    ]
    return dumped


# --------------------------------------------------------------------------------- the default
def test_default_is_the_current_behaviour() -> None:
    assert RouterConfig.model_fields["cjk_embed_text"].default == "original_with_lexical"
    assert load_router_config().cjk_embed_text == "original_with_lexical"


def test_default_reproduces_the_gold_plans_and_recall_requests(router: QueryRouter) -> None:
    texts = gold_texts()
    assert len(texts) == 145
    assert plans_digest(router, texts) == GOLD_PLANS_SHA256
    assert requests_digest(router, texts) == GOLD_REQUESTS_SHA256


def test_default_embed_text_is_original_with_the_lexical_query(router: QueryRouter) -> None:
    limit = router.config.limits.max_embed_chars
    checked = 0
    for text in gold_texts():
        plan, diag = router.route_with_diagnostics(text)
        embed = _text_vector(plan)
        if embed is None or diag.safe_default or not CJK.search(text) or not plan.lexical_query:
            continue
        # the old formula, restated: the text here is already clean (no controls, one space)
        assert embed == f"{text} ({plan.lexical_query})"[:limit]
        checked += 1
    assert checked >= 10  # the gold set has Japanese queries with a text vector


# ------------------------------------------------------------------------- each switch value
@pytest.mark.parametrize("mode", MODES)
def test_cjk_embed_source_text_per_switch_value(router: QueryRouter, mode: str) -> None:
    switched = _router_with(router, mode)
    limit = router.config.limits.max_embed_chars
    checked = 0
    for text in gold_texts():
        base = router.route(text)
        got, diag = switched.route_with_diagnostics(text)
        embed = _text_vector(got)
        assert (embed is None) == (_text_vector(base) is None)  # which plans have the vector
        if embed is None or diag.safe_default or not CJK.search(text) or not got.lexical_query:
            continue
        expected = {
            "original_with_lexical": f"{text} ({got.lexical_query})"[:limit],
            "original": text,
            "lexical_or_original": got.lexical_query[:limit],
        }[mode]
        assert embed == expected
        checked += 1
    assert checked >= 10


@pytest.mark.parametrize("mode", MODES)
def test_only_the_text_embedding_source_changes(router: QueryRouter, mode: str) -> None:
    switched = _router_with(router, mode)
    for text in gold_texts():
        assert _without_text_vector(switched.route(text)) == _without_text_vector(
            router.route(text)
        )


def test_the_three_values_differ_on_japanese_text(router: QueryRouter) -> None:
    text = "力覚スパイクと滑りが同時に起きた"
    seen = {m: _text_vector(_router_with(router, m).route(text)) for m in MODES}
    assert seen == {
        "original_with_lexical": "力覚スパイクと滑りが同時に起きた (force spike slip 同時)",
        "original": "力覚スパイクと滑りが同時に起きた",
        "lexical_or_original": "force spike slip 同時",
    }


# --------------------------------------------------------------------------- non-CJK text
@pytest.mark.parametrize("mode", MODES)
def test_non_cjk_text_is_unchanged_under_every_value(router: QueryRouter, mode: str) -> None:
    switched = _router_with(router, mode)
    non_cjk = [t for t in gold_texts() if not CJK.search(t)]
    assert len(non_cjk) >= 50
    for text in non_cjk:
        assert switched.route(text) == router.route(text)
    assert plans_digest(switched, non_cjk) == plans_digest(router, non_cjk)


@pytest.mark.parametrize("mode", MODES)
def test_safe_default_plan_is_the_same_for_every_value(router: QueryRouter, mode: str) -> None:
    cfg = router.config.model_copy(update={"cjk_embed_text": mode})
    for text in ("force spike during lift", "力覚スパイクと滑り", "摩擦が0.3以下 force slip"):
        assert safe_plan(cfg, text) == safe_plan(router.config, text)


# ------------------------------------------------------------------------------ pure helper
def test_has_cjk_matches_hiragana_katakana_and_han_only() -> None:
    assert has_cjk("滑り") and has_cjk("ひらがな") and has_cjk("カタカナ") and has_cjk("a 滑 b")
    assert not has_cjk("force spike") and not has_cjk("") and not has_cjk("한국어")
    assert not has_cjk("ｱｲｳ")  # half-width katakana is outside the router's pattern


@pytest.mark.parametrize(
    ("mode", "lexical", "expected"),
    [
        ("original_with_lexical", "force spike", "滑り (force spike)"),
        ("original_with_lexical", None, "滑り"),
        ("original_with_lexical", "", "滑り"),
        ("original", "force spike", "滑り"),
        ("original", None, "滑り"),
        ("lexical_or_original", "force spike", "force spike"),
        ("lexical_or_original", None, "滑り"),
        ("lexical_or_original", "", "滑り"),
    ],
)
def test_compose_embed_text_cases(mode: CjkEmbedText, lexical: str | None, expected: str) -> None:
    assert compose_embed_text("滑り", lexical, mode, limit=300) == expected


def test_compose_embed_text_never_touches_non_cjk_text() -> None:
    for mode in MODES:
        got = compose_embed_text("force spike", "force spike", mode, limit=300)  # type: ignore[arg-type]
        assert got == "force spike"


def test_compose_embed_text_truncates_to_the_limit() -> None:
    assert compose_embed_text(
        "滑りのテキスト", "force spike", "original_with_lexical", limit=8
    ) == ("滑りのテキスト ")
    assert compose_embed_text("滑り", "f" * 50, "lexical_or_original", limit=10) == "f" * 10


# ------------------------------------------------------------------ validation and the hash
@pytest.mark.parametrize("bad", ["J1", "lexical", "", "ORIGINAL", 1, True, None, ["original"]])
def test_invalid_values_are_refused(router: QueryRouter, bad: object) -> None:
    raw = router.config.model_dump(mode="json")
    raw["cjk_embed_text"] = bad
    with pytest.raises(ValueError, match="cjk_embed_text"):
        RouterConfig.model_validate(raw)


def _scratch_router_yaml(tmp_path: Path, **patch: object) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    raw: dict[str, Any] = yaml.safe_load(
        (default_config_dir() / "router.yaml").read_text(encoding="utf-8")
    )
    raw.update(patch)
    out = tmp_path / "router.yaml"
    text: str = yaml.safe_dump(raw, allow_unicode=True, sort_keys=False)  # pyright: ignore[reportUnknownMemberType]
    out.write_text(text, encoding="utf-8")
    return out


def test_loader_accepts_each_value_and_refuses_others(tmp_path: Path) -> None:
    for mode in MODES:
        assert (
            load_router_config(_scratch_router_yaml(tmp_path, cjk_embed_text=mode)).cjk_embed_text
            == mode
        )
    with pytest.raises(RouterConfigError, match="cjk_embed_text"):
        load_router_config(_scratch_router_yaml(tmp_path / "bad", cjk_embed_text="J3"))


def test_loader_still_rejects_unknown_keys(tmp_path: Path) -> None:
    with pytest.raises(RouterConfigError):
        load_router_config(_scratch_router_yaml(tmp_path / "typo", cjk_embed_texts="original"))


def test_config_content_hash_changes_with_the_key(tmp_path: Path) -> None:
    def sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    a = _scratch_router_yaml(tmp_path / "a", cjk_embed_text="original_with_lexical")
    ha = sha(a)
    b = _scratch_router_yaml(tmp_path / "b", cjk_embed_text="original")
    hb = sha(b)
    c = _scratch_router_yaml(tmp_path / "c", cjk_embed_text="lexical_or_original")
    hc = sha(c)
    assert len({ha, hb, hc}) == 3
    # and the parsed config (what a harness can diff) differs exactly in that key
    base = load_router_config(a).model_dump(mode="json")
    other = load_router_config(b).model_dump(mode="json")
    assert [k for k in base if base[k] != other[k]] == ["cjk_embed_text"]
