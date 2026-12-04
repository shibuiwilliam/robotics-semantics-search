"""One shared index and embedders, one orchestrator per candidate (scratch router and profiles)."""

from __future__ import annotations

import pytest

from robosearch.ltr._dev.stacks import SharedParts, VariantStacks
from robosearch.ltr._dev.variants import VARIANTS
from robosearch.schemas import ParsedSearchPlan, RankingProfile
from robosearch.search._orchestrator.config import load_profiles_config
from robosearch.search._router.config import load_router_config
from tests.unit.ltr.test_dev_support import docs_for
from tests.unit.search.test_orchestrator_support import (
    AlignedImageText,
    AlignedText,
    hits,
    make_backend,
    profiles_with,
)

pytestmark = pytest.mark.unit
JA, EN = "把持して持ち上げたあと落下した動作", "a franka lifts a heavy box slowly"
ANN = "ann_text:text_to_text_emb"
MINING = RankingProfile.training_data_mining


def _stacks(*, script: dict[str, list[str]] | None = None):
    docs = docs_for(range(1, 7))
    ids = [d.segment_id for d in docs]
    backend = make_backend(
        docs,
        script=script or {"bm25f": hits(*ids), ANN: hits(*reversed(ids))},  # type: ignore[arg-type]
    )
    text = AlignedText()
    closed: list[str] = []
    shared = SharedParts(
        backend=backend,
        text=text,
        image=AlignedImageText(),
        ts=None,
        dtw=None,
        waveform_maker=None,
        glossary=None,
        index_manifest_sha256="a" * 64,
        closers=[lambda: closed.append("shared")],
    )
    base_profiles = profiles_with(mmr_lambda=1.0)
    stacks = VariantStacks(shared, load_router_config(), base_profiles)
    return stacks, text, backend, closed, ids


def _embedded(text: AlignedText, role: str = "query") -> list[str]:
    return [t for texts, r in text.calls if r == role for t in texts]


def test_a_variant_stack_is_built_once_and_has_its_own_capture() -> None:
    stacks, _, _, _, _ = _stacks()
    a = stacks.stack_for(VARIANTS["C0"])
    assert stacks.stack_for(VARIANTS["C0"]) is a
    b = stacks.stack_for(VARIANTS["J1"])
    assert b is not a and b.capture is not a.capture and b.orchestrator is not a.orchestrator
    assert stacks.index_manifest_sha256 == "a" * 64


def test_c0_embeds_original_with_lexical_and_j1_the_original_only_for_japanese() -> None:
    c0_stacks, c0_text, _, _, _ = _stacks()
    c0_stacks.stack_for(VARIANTS["C0"]).orchestrator.search(JA, profile=MINING, top_k=5)
    j1_stacks, j1_text, _, _, _ = _stacks()
    j1_stacks.stack_for(VARIANTS["J1"]).orchestrator.search(JA, profile=MINING, top_k=5)
    c0, j1 = _embedded(c0_text), _embedded(j1_text)
    assert c0 and j1 and c0 != j1
    assert all("(" not in t for t in j1)
    assert any("(" in t for t in c0)  # C0 appends "(<lexical query>)"
    # English text is untouched by every candidate
    for vid in ("C0", "J1", "J2", "J3"):
        s, t, _, _, _ = _stacks()
        s.stack_for(VARIANTS[vid]).orchestrator.search(EN, profile=MINING, top_k=5)
        base_s, base_t, _, _, _ = _stacks()
        base_s.stack_for(VARIANTS["C0"]).orchestrator.search(EN, profile=MINING, top_k=5)
        assert _embedded(t) == _embedded(base_t), vid


def test_the_planning_router_of_a_stack_is_the_scratch_router_too() -> None:
    stacks, _, _, _, _ = _stacks()
    plan_c0, _ = stacks.stack_for(VARIANTS["C0"]).router.route_with_diagnostics(JA)
    plan_j1, _ = stacks.stack_for(VARIANTS["J1"]).router.route_with_diagnostics(JA)
    key = "text_to_text_emb"

    def text(plan: ParsedSearchPlan) -> list[str | None]:
        return [v.embed_text for v in plan.vector_queries if v.key.value == key]

    assert text(plan_c0) != text(plan_j1)


def test_j3_changes_the_fused_order_for_japanese_text_only() -> None:
    stacks, _, _, _, ids = _stacks()
    c0, j3 = stacks.stack_for(VARIANTS["C0"]), stacks.stack_for(VARIANTS["J3"])
    ja_c0 = c0.orchestrator.search(JA, profile=MINING, top_k=50).displayed_ids
    ja_j3 = j3.orchestrator.search(JA, profile=MINING, top_k=50).displayed_ids
    en_c0 = c0.orchestrator.search(EN, profile=MINING, top_k=50).displayed_ids
    en_j3 = j3.orchestrator.search(EN, profile=MINING, top_k=50).displayed_ids
    assert ja_c0 != ja_j3  # bm25f outvotes the half-weight ann_text leg
    assert en_c0 == en_j3
    assert ja_j3[0] == ids[0]  # the bm25f order wins under J3


def test_close_closes_every_orchestrator_and_the_shared_parts_once() -> None:
    stacks, _, _, closed, _ = _stacks()
    stacks.stack_for(VARIANTS["C0"])
    stacks.stack_for(VARIANTS["J2"])
    stacks.close()
    stacks.close()
    assert closed == ["shared"]


def test_the_committed_profiles_object_is_the_base_of_every_stack() -> None:
    stacks, _, _, _, _ = _stacks()
    assert stacks.stack_for(VARIANTS["C0"]).orchestrator.profiles.get(MINING).mmr_lambda == 1.0
    assert load_profiles_config().get(MINING).mmr_lambda != 1.0  # the loaded default is untouched
