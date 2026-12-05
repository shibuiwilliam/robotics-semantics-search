"""Phase 6 caption vocabulary (ADR-0021 D-3, D-4, D-11; task P6-B2).

* every new task type, shape, material class, controller style and environment part has its
  fixed EN and JA words;
* captions are never empty, bounded and faithful for every task x shape x material x style x
  parts-present/absent combination;
* legacy facts (no scenario keys, no scenario entities) caption byte-identically to the
  pre-Phase-6 templates (sha256 pin captured from commit ``b635854`` code before the change).
"""

# ruff: noqa: RUF001  (Japanese full-width punctuation is the expected caption text)

from __future__ import annotations

import hashlib
import itertools
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from robosearch.pipeline.captioner_template import (
    CaptionEvent,
    CaptionFacts,
    CaptionTemplateConfig,
    Language,
    PerLangInt,
    caption_claims,
    caption_pair,
    caption_segment,
    default_caption_templates,
    facts_claims,
)
from robosearch.schemas.episode import FailureMode
from robosearch.schemas.events import PhysicsEventType
from robosearch.schemas.segment import PhaseLabel, SegmentDocument
from robosearch.sim.scenario import CONTROLLER_STYLES, MATERIAL_CLASSES
from tests.p6_fixtures import (
    ENVIRONMENT_PARTS,
    FAILURE_MODE_OF_TASK,
    SHAPES,
    STACK_SHAPES,
    TASK_TYPES,
    P6Episode,
    entities_for,
    make_p6_segment,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
CFG = default_caption_templates()
LANGS: tuple[Language, Language] = ("en", "ja")
BIG_CFG = CFG.model_copy(update={"max_chars": PerLangInt(en=100_000, ja=100_000), "max_events": 64})

# ------------------------------------------------------------------ the fixed words (D-3, D-11)
TASK_WORDS: dict[str, tuple[str, str]] = {
    "cluttered_pick": ("pick from a cluttered table", "散らかったテーブルからのピック"),
    "bin_place": ("bin placement", "ビンへの配置"),
    "shelf_place": ("shelf placement", "棚への配置"),
    "stack": ("stacking", "積み上げ"),
    "push_slide": ("push-and-slide", "押し滑らせ"),
}
SHAPE_WORDS: dict[str, tuple[str, str]] = {
    "box": ("box", "箱"),
    "cylinder": ("cylinder", "円柱"),
    "sphere": ("sphere", "球"),
    "capsule": ("capsule", "カプセル"),
    "ellipsoid": ("ellipsoid", "楕円体"),
}
MATERIAL_WORDS: dict[str, tuple[str, str]] = {
    "wood": ("wooden", "木製"),
    "plastic": ("plastic", "プラスチック製"),
    "metal": ("metal", "金属製"),
    "rubber": ("rubber", "ゴム製"),
}
STYLE_WORDS: dict[str, tuple[str, str]] = {
    "cautious": ("with a cautious controller", "慎重な制御で"),
    "aggressive": ("with an aggressive controller", "攻撃的な制御で"),
}
PART_WORDS: dict[str, tuple[str, str]] = {  # entity kind -> (EN, JA) word in the caption
    "bin": ("bin", "ビン"),
    "shelf": ("shelf", "棚"),
    "obstacle": ("obstacle", "障害物"),
}


def facts(**kw: Any) -> CaptionFacts:
    kw.setdefault("robot_model", "franka_panda")
    return CaptionFacts(**kw)


# --------------------------------------------------------------------------------- vocabulary
def test_every_new_value_has_en_and_ja_words() -> None:
    assert set(TASK_TYPES) <= set(CFG.tasks)
    for task, (en, ja) in TASK_WORDS.items():
        assert (CFG.tasks[task].en, CFG.tasks[task].ja) == (en, ja)
    for shape in SHAPES:
        assert (CFG.entities[shape].en, CFG.entities[shape].ja) == SHAPE_WORDS[shape]
        assert CFG.entities[shape].role == "object"
    assert set(CFG.materials) == set(MATERIAL_CLASSES)
    for cls, (en, ja) in MATERIAL_WORDS.items():
        assert (CFG.materials[cls].en, CFG.materials[cls].ja) == (en, ja)
    assert set(CFG.styles) == set(CONTROLLER_STYLES) - {"nominal"}  # nominal is never narrated
    for style, (en, ja) in STYLE_WORDS.items():
        assert (CFG.styles[style].en, CFG.styles[style].ja) == (en, ja)
    for kind, (en, ja) in PART_WORDS.items():
        assert (CFG.entities[kind].en, CFG.entities[kind].ja) == (en, ja)
        assert CFG.entities[kind].role == "part"
    assert CFG.entities["distractor"].role == "part"
    assert CFG.entities["stack_base"].role == "support"
    assert CFG.task_failures["push_slide"][FailureMode.drop].en == "the object toppling"
    assert CFG.task_failures["push_slide"][FailureMode.drop].ja == "物体の転倒"
    assert CFG.task_failures["stack"][FailureMode.drop].en == "the stack collapsing"
    assert CFG.task_failures["stack"][FailureMode.drop].ja == "積み上げの崩れ"
    assert CFG.task_failures["stack"][FailureMode.drop].requires_collapse is True
    assert CFG.task_failures["push_slide"][FailureMode.drop].requires_collapse is False


def test_every_environment_part_name_resolves_to_its_kind() -> None:
    kinds = {
        "bin": "bin",
        "shelf_board": "shelf",
        "obstacle": "obstacle",
        "distractor": "distractor",
        "stack_base": "stack_base",
    }
    for name in ENVIRONMENT_PARTS:
        expected = next(v for k, v in kinds.items() if name.startswith(k))
        claims = facts_claims(facts(mjcf_entities=(name,)))
        assert f"entity:{expected}" in claims, name


def test_config_rejects_bad_phase6_entries() -> None:
    raw = CFG.model_dump(mode="json")
    raw["entities"]["stack_base"].pop("one")
    with pytest.raises(ValidationError, match="support kind"):
        CaptionTemplateConfig.model_validate(raw)
    raw = CFG.model_dump(mode="json")
    raw["entities"]["box"]["en_plural"] = "boxes"
    with pytest.raises(ValidationError, match="only for support and part"):
        CaptionTemplateConfig.model_validate(raw)
    raw = CFG.model_dump(mode="json")
    raw["entities"]["distractor"]["many"]["en"] = " with {count} others"
    with pytest.raises(ValidationError, match="placeholders"):
        CaptionTemplateConfig.model_validate(raw)
    raw = CFG.model_dump(mode="json")
    raw["task_failures"]["stack"]["none"] = {"en": "x", "ja": "x"}
    with pytest.raises(ValidationError, match="not a failure mode"):
        CaptionTemplateConfig.model_validate(raw)
    raw = CFG.model_dump(mode="json")
    raw["text"]["en"]["style"] = ", {styles}"
    with pytest.raises(ValidationError, match="placeholders"):
        CaptionTemplateConfig.model_validate(raw)


# ------------------------------------------------------------------------ exact example captions
def test_shelf_place_metal_capsule_aggressive_example() -> None:
    f = facts(
        task_type="shelf_place",
        mjcf_entities=entities_for("shelf_place", "capsule"),
        events=(CaptionEvent(token=PhysicsEventType.CONTACT_START, t_sec=1.0),),
        peak_contact_force_n=18.4,
        task_success=False,
        failure_mode=FailureMode.timeout,
        object_mass_kg=0.64,
        material_class="metal",
        controller_style="aggressive",
    )
    en, ja = caption_pair(f)
    assert en == (
        "Franka Panda shelf placement of a metal capsule (0.64 kg) on the table, with a shelf, "
        "with an aggressive controller. Contact starts. Peak contact force 18.4 N. "
        "The episode fails due to a timeout."
    )
    assert ja == (
        "Franka Pandaによる棚への配置（0.64kgの金属製のカプセル、テーブル上、棚あり、"
        "攻撃的な制御で）。接触が始まった。最大接触力18.4N。エピソードはタイムアウトにより失敗した。"
    )
    for text, lang in zip((en, ja), LANGS, strict=True):
        assert caption_claims(text, lang) <= facts_claims(f)
        assert {"material:metal", "style:aggressive", "entity:shelf", "task:shelf_place"} <= (
            caption_claims(text, lang)
        )


def test_count_phrases_stack_and_clutter() -> None:
    stack = facts(
        robot_model="ur5e_2f85",
        task_type="stack",
        mjcf_entities=entities_for("stack", "cylinder", n_stack_base=2),
        object_mass_kg=0.3,
        task_success=False,
        failure_mode=FailureMode.drop,
        material_class="wood",
        controller_style="cautious",
        scene_collapse=True,
    )
    en, ja = caption_pair(stack)
    assert en.startswith(
        "UR5e stacking of a wooden cylinder (0.3 kg) on a stack of 2 boxes on the table, "
        "with a cautious controller."
    )
    assert en.endswith("The episode fails due to the stack collapsing.")
    assert ja.startswith(
        "UR5eによる積み上げ（0.3kgの木製の円柱、2個の箱の上、テーブル上、慎重な制御で）。"
    )
    assert ja.endswith("エピソードは積み上げの崩れにより失敗した。")
    one = caption_segment(
        facts(task_type="stack", mjcf_entities=entities_for("stack", "box", n_stack_base=1)),
        language="en",
    )
    assert "of a box on a stack of 1 box on the table." in one
    pairs: list[tuple[str, Language]] = [(en, "en"), (ja, "ja"), (one, "en")]
    for text, lang in pairs:
        claims = caption_claims(text, lang)
        assert "entity:stack_base" in claims
        if "円柱" in text or "cylinder" in text:
            assert "entity:box" not in claims  # "boxes" / "箱" inside the stack phrase
    clutter = facts(
        task_type="cluttered_pick",
        mjcf_entities=entities_for("cluttered_pick", "ellipsoid", n_obstacles=2, n_distractors=3),
        controller_style="nominal",
        material_class="rubber",
    )
    en, ja = caption_pair(clutter)
    assert en.startswith(
        "Franka Panda pick from a cluttered table of a rubber ellipsoid on the table, "
        "with 2 obstacles, with 3 other objects on the table."
    )
    assert "controller" not in en and "制御" not in ja  # nominal is never narrated
    assert ja.startswith(
        "Franka Pandaによる散らかったテーブルからのピック（ゴム製の楕円体、テーブル上、"
        "障害物2個あり、テーブル上に他の物体が3個）。"
    )
    single = caption_pair(
        facts(
            task_type="cluttered_pick",
            mjcf_entities=entities_for("cluttered_pick", "box", n_obstacles=1, n_distractors=1),
        )
    )
    assert "with an obstacle, with 1 other object on the table." in single[0]
    assert "障害物あり、テーブル上に他の物体が1個" in single[1]


def test_push_slide_drop_is_a_topple_and_other_tasks_keep_the_drop_wording() -> None:
    push = facts(task_type="push_slide", task_success=False, failure_mode=FailureMode.drop)
    en, ja = caption_pair(push)
    assert en.endswith("The episode fails due to the object toppling.")
    assert ja.endswith("エピソードは物体の転倒により失敗した。")
    for text, lang in zip((en, ja), LANGS, strict=True):
        outcomes = {c for c in caption_claims(text, lang) if c.startswith("outcome:")}
        assert outcomes == {"outcome:failure:drop"}
    plain = caption_segment(
        facts(task_type="bin_place", task_success=False, failure_mode=FailureMode.drop),
        language="en",
    )
    assert plain.endswith("The episode fails due to an object drop.")
    slip = caption_segment(
        facts(task_type="push_slide", task_success=False, failure_mode=FailureMode.timeout),
        language="en",
    )
    assert slip.endswith("The episode fails due to a timeout.")


@pytest.mark.parametrize("collapse", [True, False, None])
def test_stack_drop_is_a_collapse_only_when_the_bases_collapsed(collapse: bool | None) -> None:
    """Review P6-RV finding 2: for ``stack`` the failure mode ``drop`` covers a base collapse AND
    a target dropped from the gripper. "the stack collapsing" / 「積み上げの崩れ」 is narrated
    only when ``scene_collapse`` is True; otherwise (False, or unknown) the generic drop wording.
    The outcome claim is ``outcome:failure:drop`` either way."""
    f = facts(
        task_type="stack",
        mjcf_entities=entities_for("stack", "box", n_stack_base=2),
        task_success=False,
        failure_mode=FailureMode.drop,
        scene_collapse=collapse,
    )
    en, ja = caption_pair(f)
    if collapse is True:
        assert en.endswith("The episode fails due to the stack collapsing.")
        assert ja.endswith("エピソードは積み上げの崩れにより失敗した。")
    else:
        assert en.endswith("The episode fails due to an object drop.")
        assert ja.endswith("エピソードは物体の落下により失敗した。")
        assert "collaps" not in en and "崩れ" not in ja
    for text, lang in zip((en, ja), LANGS, strict=True):
        claims = caption_claims(text, lang)
        assert {c for c in claims if c.startswith("outcome:")} == {"outcome:failure:drop"}
        assert claims <= facts_claims(f)


def test_scene_collapse_changes_no_other_wording() -> None:
    """The collapse fact only selects the stack drop reason: other modes, other tasks and the
    unconditional push_slide topple wording ignore it."""
    for task, mode in (
        ("stack", FailureMode.slip),
        ("stack", FailureMode.timeout),
        ("bin_place", FailureMode.drop),
        ("push_slide", FailureMode.drop),
        ("pick_and_place", FailureMode.drop),
    ):
        base = facts(task_type=task, task_success=False, failure_mode=mode)
        for collapse in (True, False):
            assert caption_pair(base.model_copy(update={"scene_collapse": collapse})) == (
                caption_pair(base)
            ), (task, mode)
    push = caption_pair(
        facts(task_type="push_slide", task_success=False, failure_mode=FailureMode.drop)
    )
    assert push[0].endswith("The episode fails due to the object toppling.")
    assert push[1].endswith("エピソードは物体の転倒により失敗した。")


def test_config_requires_collapse_defaults_to_false() -> None:
    raw = CFG.model_dump(mode="json")
    raw["task_failures"]["stack"]["drop"].pop("requires_collapse")
    cfg = CaptionTemplateConfig.model_validate(raw)
    assert cfg.task_failures["stack"][FailureMode.drop].requires_collapse is False
    f = facts(task_type="stack", task_success=False, failure_mode=FailureMode.drop)
    assert caption_segment(f, language="en", config=cfg).endswith("the stack collapsing.")
    raw["task_failures"]["stack"]["drop"]["requires_colapse"] = True  # typo: rejected
    with pytest.raises(ValidationError):
        CaptionTemplateConfig.model_validate(raw)


def test_part_masks_stop_at_a_word_boundary() -> None:
    """Review P6-RV finding 3: the EN mask ", with a bin" must not match inside ", with a
    binder" (a word that merely starts with the part noun); the real phrases still match."""
    assert "entity:bin" not in caption_claims("UR5e manipulation, with a binder.", "en")
    assert "entity:shelf" not in caption_claims("UR5e manipulation, with a shelfish thing.", "en")
    assert "entity:obstacle" not in caption_claims("UR5e manipulation, with 2 obstaclesx.", "en")
    assert "entity:bin" in caption_claims("UR5e bin placement of a box, with a bin.", "en")
    assert "entity:obstacle" in caption_claims("UR5e manipulation, with 2 obstacles.", "en")
    assert "entity:stack_base" in caption_claims(
        "UR5e stacking of a box on a stack of 2 boxes.", "en"
    )
    assert "entity:stack_base" not in caption_claims(
        "UR5e stacking of a box on a stack of 2 boxesque thing.", "en"
    )


def test_task_words_do_not_claim_entities() -> None:
    """'bin placement', 'shelf placement', 'cluttered table' name the task, not an entity."""
    for task in TASK_WORDS:
        f = facts(task_type=task)
        for lang in LANGS:
            text = caption_segment(f, language=lang)
            claims = caption_claims(text, lang)
            assert f"task:{task}" in claims
            assert not {c for c in claims if c.startswith("entity:")}, (task, text)
            assert claims <= facts_claims(f)


def test_unknown_material_or_style_is_not_narrated() -> None:
    base = facts(task_type="pick_and_place", mjcf_entities=("object_box", "table_top"))
    odd = base.model_copy(update={"material_class": "glass", "controller_style": "turbo"})
    assert caption_pair(odd) == caption_pair(base)
    assert not {c for c in facts_claims(odd) if c.startswith(("material:", "style:"))}


def test_material_needs_a_single_target_object() -> None:
    two = facts(mjcf_entities=("object_box", "object_cylinder"), material_class="metal")
    assert caption_pair(two) == caption_pair(two.model_copy(update={"material_class": None}))
    none = facts(object_mass_kg=0.2, material_class="metal")
    assert caption_pair(none) == caption_pair(none.model_copy(update={"material_class": None}))


# ------------------------------------------------------------------------- full combination grid
def _grid() -> list[tuple[str, str, str | None, str | None, bool]]:
    out: list[tuple[str, str, str | None, str | None, bool]] = []
    for task in TASK_TYPES:
        shapes = STACK_SHAPES if task == "stack" else SHAPES
        for shape, material, style, parts in itertools.product(
            shapes, (None, *MATERIAL_CLASSES), (None, *CONTROLLER_STYLES), (True, False)
        ):
            out.append((task, shape, material, style, parts))
    return out


def _grid_facts(
    i: int, task: str, shape: str, material: str | None, style: str | None, parts: bool
) -> CaptionFacts:
    if parts:
        n_obs, n_dis = (1 + i % 2, 2 + i % 4) if task == "cluttered_pick" else (0, 0)
        entities = entities_for(
            task,
            shape,
            n_obstacles=n_obs,
            n_distractors=n_dis,
            n_stack_base=(1 + i % 2) if task == "stack" else 0,
        )
    else:
        entities = (f"object_{shape}", "table_top")
    success = i % 3 == 0
    return facts(
        robot_model=("franka_panda", "ur5e_2f85")[i % 2],
        task_type=task,
        phase_label=(None, *PhaseLabel)[i % 7],
        mjcf_entities=entities,
        events=(
            CaptionEvent(token=PhysicsEventType.CONTACT_START, t_sec=0.5),
            CaptionEvent(token=PhysicsEventType.FORCE_SPIKE_Z, t_sec=0.9, magnitude=41.2),
        )
        if i % 2
        else (),
        peak_contact_force_n=41.2 if i % 2 else None,
        task_success=success,
        failure_mode=FailureMode.none if success else FAILURE_MODE_OF_TASK[task],
        object_mass_kg=0.05 + 0.01 * (i % 90),
        surface_friction=0.2 + 0.01 * (i % 130),
        disturbance_force_n=float(i % 9),
        material_class=material,
        controller_style=style,
    )


def test_every_combination_is_non_empty_bounded_faithful_and_complete() -> None:
    grid = _grid()
    assert len(grid) == 6 * 5 * 5 * 4 * 2 + 2 * 5 * 4 * 2  # 6 tasks x 5 shapes, stack x 2
    for i, (task, shape, material, style, parts) in enumerate(grid):
        f = _grid_facts(i, task, shape, material, style, parts)
        allowed = facts_claims(f)
        for lang in LANGS:
            text = caption_segment(f, language=lang)
            assert text and text == text.strip() and "\n" not in text, text
            assert all(ch.isprintable() for ch in text)
            assert len(text) <= CFG.max_chars.get(lang)
            claims = caption_claims(text, lang)
            assert claims <= allowed, (claims - allowed, text)
            # the header is never dropped: task, shape, material, style and parts are all said
            k = 0 if lang == "en" else 1
            header = re.split(r"\.(?: |$)" if lang == "en" else "。", text)[0]
            task_word = TASK_WORDS.get(task, (CFG.tasks[task].en, CFG.tasks[task].ja))[k]
            assert task_word in header, (task_word, text)
            assert SHAPE_WORDS[shape][k] in header, text
            assert f"entity:{shape}" in claims
            if material is not None:
                assert MATERIAL_WORDS[material][k] in header and f"material:{material}" in claims
            else:
                assert not any(w[k] in header for w in MATERIAL_WORDS.values()), text
            if style in STYLE_WORDS:
                assert STYLE_WORDS[style][k] in header and f"style:{style}" in claims
            else:
                assert "controller" not in header and "制御" not in header, text
            kinds = {c for c in claims if c.startswith("entity:")}
            expected_parts = {
                f"entity:{kind}"
                for kind in ("bin", "shelf", "obstacle", "distractor", "stack_base")
                if f"entity:{kind}" in allowed
            }
            assert expected_parts <= kinds, (expected_parts - kinds, text)
            if not parts:
                assert not expected_parts


# --------------------------------------------------------------------------- property tests
P6_ENTITY_NAMES = [
    *(f"object_{s}" for s in SHAPES),
    "table_top",
    *ENVIRONMENT_PARTS,
    "wrist_cam",
    "link7",
]
OPT_POS = st.one_of(
    st.none(), st.floats(min_value=0.0, max_value=1e4, allow_nan=False, allow_infinity=False)
)


@st.composite
def p6_facts(draw: st.DrawFn) -> CaptionFacts:
    success = draw(st.sampled_from([True, False, None]))
    mode = (
        draw(st.sampled_from([None, FailureMode.none]))
        if success is True
        else draw(st.sampled_from([None, *FailureMode]))
    )
    n_events = draw(st.integers(0, 10))
    events = tuple(
        CaptionEvent(
            token=draw(st.sampled_from(list(PhysicsEventType))),
            t_sec=draw(st.floats(0.0, 20.0, allow_nan=False)),
            magnitude=draw(st.one_of(st.none(), st.floats(0.0, 500.0, allow_nan=False))),
        )
        for _ in range(n_events)
    )
    return CaptionFacts(
        robot_model=draw(st.sampled_from(["franka_panda", "ur5e_2f85", "xarm7"])),
        task_type=draw(st.sampled_from([None, *TASK_TYPES, "mystery_task"])),
        phase_label=draw(st.one_of(st.none(), st.sampled_from(list(PhaseLabel)))),
        mjcf_entities=tuple(draw(st.lists(st.sampled_from(P6_ENTITY_NAMES), max_size=9))),
        events=events,
        peak_contact_force_n=draw(OPT_POS),
        peak_slip_velocity_mps=draw(OPT_POS),
        ee_path_length_m=draw(OPT_POS),
        task_success=success,
        failure_mode=mode,
        object_mass_kg=draw(st.one_of(st.none(), st.floats(1e-3, 50.0, allow_nan=False))),
        surface_friction=draw(OPT_POS),
        disturbance_force_n=draw(OPT_POS),
        material_class=draw(st.sampled_from([None, *MATERIAL_CLASSES, "glass"])),
        controller_style=draw(st.sampled_from([None, *CONTROLLER_STYLES, "turbo"])),
    )


@settings(max_examples=300, deadline=None)
@given(f=p6_facts(), lang=st.sampled_from(LANGS))
def test_property_p6_faithful_bounded_and_clean(f: CaptionFacts, lang: Language) -> None:
    text = caption_segment(f, language=lang)
    assert text and "\n" not in text and all(ch.isprintable() for ch in text)
    assert len(text) <= CFG.max_chars.get(lang)
    claims = caption_claims(text, lang)
    assert claims <= facts_claims(f), (claims - facts_claims(f), text)
    assert caption_segment(f, language=lang) == text


@settings(max_examples=200, deadline=None)
@given(f=p6_facts(), lang=st.sampled_from(LANGS))
def test_property_p6_unbounded_caption_claims_all_core_facts(
    f: CaptionFacts, lang: Language
) -> None:
    text = caption_segment(f, language=lang, config=BIG_CFG)
    claims = caption_claims(text, lang, config=BIG_CFG)
    allowed = facts_claims(f, config=BIG_CFG)
    assert claims <= allowed, (claims - allowed, text)
    required = {
        c
        for c in allowed
        if c.split(":")[0] in {"robot", "task", "phase", "entity", "outcome", "style"}
    }
    n_objects = len({c for c in allowed if c.removeprefix("entity:") in SHAPES})
    if n_objects == 1:
        required |= {c for c in allowed if c.startswith("material:")}
    assert required <= claims, (required - claims, text)


# --------------------------------------------------------------------- annotator-shaped facts
def test_from_segment_reads_the_scenario_facts_of_controller_params() -> None:
    seg = make_p6_segment(P6Episode(number=7, task_type="shelf_place", shape="capsule"))
    params: dict[str, object] = {
        "material_class": "metal",
        "controller_style": "aggressive",
        "n_distractors": 0,
        "place_target": "shelf",
        "scenario_config_sha256": "a" * 64,
    }
    f = CaptionFacts.from_segment(seg, controller_params=params)
    assert (f.material_class, f.controller_style) == ("metal", "aggressive")
    en = caption_segment(f, language="en")
    assert en.startswith(
        "Franka Panda shelf placement of a metal capsule (0.3 kg) on the table, with a shelf, "
        "with an aggressive controller."
    )
    bare = CaptionFacts.from_segment(seg)
    assert (bare.material_class, bare.controller_style) == (None, None)
    weird = CaptionFacts.from_segment(seg, controller_params={"material_class": 3, "x": "y"})
    assert (weird.material_class, weird.controller_style) == (None, None)


# ---------------------------------------------------------------------- legacy byte identity
LEGACY_DIGEST = "47d5cd77e6e9f9b8e5214a556d35e972ab1dbde1b380b2fd91d9a70b93e7fb29"
"""sha256 of the 430 caption pairs below (fixture segments + :func:`legacy_facts_grid`), computed
with the pre-Phase-6 ``captioner_template.py`` and ``caption_templates.yaml`` of commit
``b635854`` (``git show``) before P6-B2 changed them."""

_ROBOTS = ("franka_panda", "ur5e_2f85", "franka_emika_panda", "kuka_iiwa")
_TASKS = (None, "pick_and_place", "lift_and_hold_with_disturbance", "stack_blocks")
_ENTITY_SETS: tuple[tuple[str, ...], ...] = (
    (),
    ("object_box", "table_top"),
    ("object_cylinder", "table_top"),
    ("object_cylinder", "object_box", "table_top"),
    ("object_box",),
    ("table_top",),
    ("franka_emika_panda", "object_box", "table", "wrist_cam"),
)


def legacy_facts_kwargs() -> list[dict[str, Any]]:
    """400 deterministic legacy ``CaptionFacts`` keyword sets (explicit ``np.random.Generator``;
    events as ``(token, t_sec, magnitude)`` triples so the pin can be recomputed with any
    version of the module)."""
    rng = np.random.default_rng(6021)
    tokens = list(PhysicsEventType)
    phases: tuple[PhaseLabel | None, ...] = (None, *PhaseLabel)
    modes: tuple[FailureMode | None, ...] = (None, *FailureMode)

    def pick[T](seq: Sequence[T]) -> T:
        return seq[int(rng.integers(len(seq)))]

    def opt(lo: float, hi: float) -> float | None:
        return None if rng.random() < 0.25 else round(float(rng.uniform(lo, hi)), 5)

    out: list[dict[str, Any]] = []
    for _ in range(400):
        success = pick((True, False, None))
        mode = FailureMode.none if success else pick(modes)
        if success is None and mode is FailureMode.none:
            mode = None
        timed = bool(rng.random() < 0.7)
        events: list[tuple[PhysicsEventType, float | None, float | None]] = []
        for _ in range(int(rng.integers(0, 9))):
            mag = None if rng.random() < 0.5 else round(float(rng.uniform(0.0, 80.0)), 4)
            t = round(float(rng.uniform(0.0, 10.0)), 3) if timed else None
            events.append((pick(tokens), t, mag))
        out.append(
            {
                "robot_model": pick(_ROBOTS),
                "task_type": pick(_TASKS),
                "phase_label": pick(phases),
                "mjcf_entities": pick(_ENTITY_SETS),
                "events": events,
                "peak_contact_force_n": opt(0.0, 90.0),
                "mean_contact_force_n": opt(0.0, 30.0),
                "peak_slip_velocity_mps": opt(0.0, 0.3),
                "max_joint_torque_ratio": opt(0.0, 1.5),
                "torque_sat_ratio": opt(0.0, 0.5),
                "ee_path_length_m": opt(0.0, 2.0),
                "task_success": success,
                "failure_mode": mode,
                "physics_stability_score": opt(0.0, 1.0),
                "object_mass_kg": opt(0.05, 2.0),
                "surface_friction": opt(0.05, 1.6),
                "disturbance_force_n": opt(0.0, 20.0),
            }
        )
    return out


def legacy_facts_grid() -> list[CaptionFacts]:
    out: list[CaptionFacts] = []
    for kw in legacy_facts_kwargs():
        events = tuple(
            CaptionEvent(token=tok, t_sec=t, magnitude=mag) for tok, t, mag in kw.pop("events")
        )
        out.append(CaptionFacts(events=events, **kw))
    return out


def _legacy_lines(controller_params: dict[str, object] | None) -> list[str]:
    raw = json.loads((REPO_ROOT / "tests/fixtures/catalog/segments.json").read_text("utf-8"))
    segments = [SegmentDocument.model_validate(d) for d in raw]
    facts_list = [
        CaptionFacts.from_segment(s, controller_params=controller_params) for s in segments
    ]
    lines: list[str] = []
    for f in [*facts_list, *legacy_facts_grid()]:
        en, ja = caption_pair(f)
        lines.append(en + "\t" + ja)
    return lines


@pytest.mark.parametrize(
    "controller_params",
    [
        None,
        {},
        # legacy controller_params: the ControllerParams dump and program summaries only
        {"approach_speed_mps": 0.3, "controller_kp_scale": 1.1, "place_xy_m": [0.4, 0.1]},
    ],
)
def test_legacy_captions_are_byte_identical(controller_params: dict[str, object] | None) -> None:
    lines = _legacy_lines(controller_params)
    assert len(lines) == 430
    digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    assert digest == LEGACY_DIGEST


def test_legacy_captions_contain_no_phase6_words() -> None:
    words = [w for pair in (*MATERIAL_WORDS.values(), *STYLE_WORDS.values()) for w in pair]
    words += [w for pair in TASK_WORDS.values() for w in pair]
    words += ["capsule", "カプセル", "ellipsoid", "楕円体", "other object", "障害物", "toppling"]
    for line in _legacy_lines(None):
        for word in words:
            assert not re.search(rf"(?<![A-Za-z]){re.escape(word)}(?![A-Za-z])", line), (
                word,
                line,
            )
