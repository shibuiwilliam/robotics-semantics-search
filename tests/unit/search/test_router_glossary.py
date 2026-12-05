"""Glossary and rule-config loaders: schema, duplicate / conflicting keys, vocabulary coverage."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from robosearch.schemas.episode import FailureMode
from robosearch.schemas.events import PhysicsEventType
from robosearch.search._router.config import (
    Glossary,
    GlossaryCategory,
    RouterConfig,
    RouterConfigError,
    default_config_dir,
    load_glossary,
    load_router_config,
)
from robosearch.search._router.lexicon import Lexicon
from robosearch.search._router.text import normalize_text

REPO = Path(__file__).resolve().parents[3]


def _raw_glossary() -> dict[str, Any]:
    return cast(
        "dict[str, Any]", yaml.safe_load((default_config_dir() / "glossary_ja_en.yaml").read_text())
    )  # pyright: ignore[reportUnknownMemberType]


def test_glossary_loads_and_has_every_documented_category() -> None:
    glossary = load_glossary()
    assert set(glossary.categories) == set(GlossaryCategory)
    for category in ("robot", "task", "failure_mode", "event", "quantity", "viewpoint"):
        assert glossary.categories[GlossaryCategory(category)]


def test_every_physics_event_and_failure_mode_has_ja_and_en_surfaces() -> None:
    glossary = load_glossary()
    events = {e.id: e for e in glossary.categories[GlossaryCategory.event]}
    assert set(events) == {m.value for m in PhysicsEventType}
    failures = {e.id: e for e in glossary.categories[GlossaryCategory.failure_mode]}
    assert set(failures) == {m.value for m in FailureMode if m.value != "none"}
    for entry in [*events.values(), *failures.values()]:
        assert entry.ja, f"{entry.id}: no Japanese surface"
        assert entry.en_aliases, f"{entry.id}: no English alias"


def test_robot_ids_cover_the_simulated_robot_models() -> None:
    sampler = yaml.safe_load((REPO / "configs" / "sim" / "dr" / "default.yaml").read_text())  # pyright: ignore[reportUnknownMemberType]
    choices = cast("list[str]", sampler["params"]["robot_model"]["choices"])
    ids = {e.id for e in load_glossary().categories[GlossaryCategory.robot]}
    assert set(choices) <= ids


def test_no_surface_maps_to_two_entries_of_one_category() -> None:
    glossary = load_glossary()
    for category, entries in glossary.categories.items():
        seen: dict[str, str] = {}
        for entry in entries:
            for surface in entry.surfaces(category):
                assert seen.setdefault(surface, entry.id) == entry.id, (category, surface)


def test_a_surface_shared_across_categories_has_one_english_expansion() -> None:
    glossary = load_glossary()
    expansion: dict[str, str] = {}
    for category, entry in glossary.items():
        for surface in entry.surfaces(category):
            assert expansion.setdefault(surface, entry.en) == entry.en, surface


def test_surfaces_are_normalized() -> None:
    for category, entry in load_glossary().items():
        for surface in entry.surfaces(category):
            assert surface == normalize_text(surface)


def test_duplicate_surface_in_one_category_is_rejected() -> None:
    raw = _raw_glossary()
    raw["categories"]["robot"][1]["ja"].append("フランカ")  # already owned by franka_panda
    with pytest.raises(ValueError, match="maps to both"):
        Glossary.model_validate(raw)


def test_conflicting_expansion_across_categories_is_rejected() -> None:
    raw = _raw_glossary()
    raw["categories"]["object"][0]["ja"].append("滑り")  # failure_mode slip expands to "slip"
    with pytest.raises(ValueError, match="expands to"):
        Glossary.model_validate(raw)


def test_unknown_event_id_and_duplicate_ids_are_rejected() -> None:
    raw = _raw_glossary()
    raw["categories"]["event"][0]["id"] = "NOT_AN_EVENT"
    with pytest.raises(ValueError, match="not in"):
        Glossary.model_validate(raw)
    raw = _raw_glossary()
    raw["categories"]["robot"].append(dict(raw["categories"]["robot"][0]))
    with pytest.raises(ValueError, match="duplicate ids"):
        Glossary.model_validate(raw)


def test_missing_category_and_extra_keys_are_rejected() -> None:
    raw = _raw_glossary()
    del raw["categories"]["viewpoint"]
    with pytest.raises(ValueError, match="missing or empty"):
        Glossary.model_validate(raw)
    raw = _raw_glossary()
    raw["categories"]["robot"][0]["typo"] = 1
    with pytest.raises(ValueError, match="typo"):
        Glossary.model_validate(raw)


def test_loader_wraps_errors(tmp_path: Path) -> None:
    bad = tmp_path / "g.yaml"
    bad.write_text("version: 1\ncategories: {}\n")
    with pytest.raises(RouterConfigError):
        load_glossary(bad)
    with pytest.raises(RouterConfigError):
        load_glossary(tmp_path / "missing.yaml")


def test_router_config_loads_and_quantities_are_numeric_filter_fields() -> None:
    cfg = load_router_config()
    assert cfg.default_profile.value == "scene_discovery"
    assert {"mass", "friction", "contact_force", "stability"} <= set(cfg.quantities)
    glossary_quantities = {e.id for e in load_glossary().categories[GlossaryCategory.quantity]}
    assert glossary_quantities == set(cfg.quantities)
    glossary_qualifiers = {e.id for e in load_glossary().categories[GlossaryCategory.qualifier]}
    assert glossary_qualifiers == set(cfg.qualifiers)


def test_router_config_rejects_bad_references() -> None:
    raw = cast("dict[str, Any]", yaml.safe_load((default_config_dir() / "router.yaml").read_text()))  # pyright: ignore[reportUnknownMemberType]
    raw["qualifiers"]["heavy"]["quantity"] = "nonexistent"
    with pytest.raises(ValueError, match="unknown quantity"):
        RouterConfig.model_validate(raw)
    raw = cast("dict[str, Any]", yaml.safe_load((default_config_dir() / "router.yaml").read_text()))  # pyright: ignore[reportUnknownMemberType]
    raw["quantities"]["mass"]["field"] = "params.robot_model"  # not numeric
    with pytest.raises(ValueError, match="numeric"):
        RouterConfig.model_validate(raw)
    raw = cast("dict[str, Any]", yaml.safe_load((default_config_dir() / "router.yaml").read_text()))  # pyright: ignore[reportUnknownMemberType]
    raw["reject_patterns"] = ["("]
    with pytest.raises(ValueError, match="invalid regular expression"):
        RouterConfig.model_validate(raw)


# ------------------------------------------------------------ ADR-0021 D-11 Phase 6 vocabulary
# The minimum surface table of D-11 (the router may know more): entry -> (EN, JA surfaces).
D11_OBJECTS: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    "box": (
        ("box", "boxes", "cuboid", "crate", "block", "blocks"),
        ("箱", "ボックス", "直方体", "ブロック"),
        ("object_box",),
    ),
    "cube": (("cube", "cubes"), ("立方体", "キューブ"), ("object_box",)),
    "cylinder": (
        ("cylinder", "cylinders", "cylindrical"),
        ("円柱", "円筒", "シリンダ", "シリンダー"),
        ("object_cylinder",),
    ),
    "sphere": (
        ("sphere", "spheres", "ball", "balls", "spherical"),
        ("球体", "球形", "ボール"),
        ("object_sphere",),
    ),
    "capsule": (("capsule", "capsules", "pill"), ("カプセル",), ("object_capsule",)),
    "ellipsoid": (
        ("ellipsoid", "ellipsoids", "egg-shaped", "oval"),
        ("楕円体", "楕円球", "卵形"),
        ("object_ellipsoid",),
    ),
    "bin": (("bin", "bins", "tote"), ("ビン",), ("bin",)),
    "shelf": (("shelf", "shelves", "rack"), ("棚",), ("shelf_board",)),
    "obstacle": (("obstacle", "obstacles"), ("障害物",), ("obstacle_1", "obstacle_2")),
}
D11_TASKS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "cluttered_pick": (
        ("cluttered", "clutter", "cluttered table", "messy table"),
        ("散らかった", "散らかったテーブル", "雑然とした"),
    ),
    "bin_place": (
        ("into the bin", "in the bin", "bin placement", "place in a bin"),
        ("ビンに入れ", "ビンに置", "ビンへの配置", "箱に入れ", "箱の中に入れ"),
    ),
    "shelf_place": (
        ("on the shelf", "onto the shelf", "shelf placement"),
        ("棚に置", "棚に載せ", "棚への配置"),
    ),
    "stack": (
        ("stack", "stacks", "stacking", "stacked"),
        ("積み上げ", "積む", "積んだ", "積み重ね", "スタック"),
    ),
    "push_slide": (
        ("push", "pushes", "pushing", "pushed", "push and slide"),
        ("押して滑らせ", "押す", "押して", "押した", "押し滑らせ", "プッシュ"),
    ),
}
D11_DROP = (("toppled", "tipped over", "topple", "collapsed", "collapse"), ("倒れ", "転倒", "崩れ"))
D11_LEXICAL = {"metal", "plastic", "wooden", "rubber", "cautious", "aggressive"}


def _owner(glossary: Glossary) -> dict[str, tuple[GlossaryCategory, str]]:
    return {s: (c, e.id) for c, e in glossary.items() for s in e.surfaces(c)}


def test_d11_object_entries_carry_their_entities_and_surfaces() -> None:
    glossary = load_glossary()
    objects = {e.id: e for e in glossary.categories[GlossaryCategory.object]}
    owner = _owner(glossary)
    for entry_id, (en, ja, entities) in D11_OBJECTS.items():
        assert objects[entry_id].entities == entities, entry_id
        for surface in (*en, *ja):
            assert owner[normalize_text(surface)] == (GlossaryCategory.object, entry_id), surface
    shapes = {i for i, (_, _, ents) in D11_OBJECTS.items() if ents[0].startswith("object_")}
    assert {objects[i].entity_group for i in shapes} == {"target_object"}
    assert {objects[i].entity_group for i in ("bin", "shelf", "obstacle")} == {
        "bin",
        "shelf",
        "obstacle",
    }


def test_d11_task_and_drop_surfaces() -> None:
    glossary = load_glossary()
    owner = _owner(glossary)
    tasks = {e.id: e for e in glossary.categories[GlossaryCategory.task]}
    for task, (en, ja) in D11_TASKS.items():
        assert tasks[task].filter, task
        for surface in (*en, *ja):
            assert owner[normalize_text(surface)] == (GlossaryCategory.task, task), surface
    for surface in (*D11_DROP[0], *D11_DROP[1]):
        assert owner[normalize_text(surface)] == (GlossaryCategory.failure_mode, "drop"), surface


def test_d11_words_that_must_not_filter() -> None:
    glossary = load_glossary()
    owner = _owner(glossary)
    # materials and styles are lexical descriptors (no entities: only object entries may have them)
    for word in D11_LEXICAL:
        assert owner[word][0] is GlossaryCategory.descriptor, word
    # container words stay lexical; bin / ビン moved to the bin entry
    container = next(e for e in glossary.categories[GlossaryCategory.object] if e.id == "container")
    assert not container.entities
    assert {"bin", "ビン"}.isdisjoint(container.surfaces(GlossaryCategory.object))
    # the bare 球 and slide / sliding are not surfaces of anything; 段ボール is not the sphere
    for word in ("球", "slide", "sliding"):
        assert word not in owner, word
    assert owner["段ボール"][0] is GlossaryCategory.descriptor
    assert owner["push force"] == (GlossaryCategory.quantity, "disturbance_force")
    only_objects = {c for c, e in glossary.items() if e.entities}
    assert only_objects == {GlossaryCategory.object}


def test_compound_stop_surfaces_are_lexical_descriptors() -> None:
    owner = _owner(load_glossary())
    for compound in (
        "ball bearing",
        "ボールベアリング",
        "ball screw",
        "ボールねじ",
        "ball joint",
        "ボールジョイント",
        "shelf life",
        "rack and pinion",
        "stack overflow",
    ):
        assert owner[normalize_text(compound)][0] is GlossaryCategory.descriptor, compound


def test_push_slide_yields_to_force_and_disturbance_wording() -> None:
    glossary = load_glossary()
    push = next(e for e in glossary.categories[GlossaryCategory.task] if e.id == "push_slide")
    for context in ("押す力", "外乱で押", "外力で押", "pushing force", "pushing disturbance"):
        assert context in push.stop_contexts, context
    lexicon = Lexicon(glossary)
    for text in ("押す力が10n以上", "外乱で押して落とした", "pushed by a disturbance"):
        ids = {m.entry.id for m in lexicon.scan(text)}
        assert "push_slide" not in ids, text
    for text in ("押して滑らせる", "push the box", "外乱があるときに押した"):
        ids = {m.entry.id for m in lexicon.scan(text)}
        assert "push_slide" in ids, text


def test_stop_contexts_are_validated() -> None:
    raw = _raw_glossary()
    task = raw["categories"]["task"]
    push = next(e for e in task if e["id"] == "push_slide")
    push["stop_contexts"] = ["no overlap here"]
    with pytest.raises(ValueError, match="stop context"):
        Glossary.model_validate(raw)
    push["stop_contexts"] = ["押"]  # inside a surface: would silence every 押す
    with pytest.raises(ValueError, match="stop context"):
        Glossary.model_validate(raw)
    push["stop_contexts"] = ["押す"]  # equal to a surface
    with pytest.raises(ValueError, match="stop context"):
        Glossary.model_validate(raw)
    push["stop_contexts"] = ["外乱で押", "押す力", "pushing force"]  # overlap at either edge
    Glossary.model_validate(raw)


def test_stop_context_suppresses_only_its_own_entry() -> None:
    raw = _raw_glossary()
    sphere = next(e for e in raw["categories"]["object"] if e["id"] == "sphere")
    sphere["stop_contexts"] = ["ball near"]
    glossary = Glossary.model_validate(raw)
    mentions = Lexicon(glossary).scan("ball near a red box")
    assert [m.entry.id for m in mentions] == ["red", "box"]
    # the suppressed word stays free text: no other entry is forced onto it
    assert all(m.start >= len("ball near") for m in mentions)


def test_entities_are_validated() -> None:
    raw = _raw_glossary()
    raw["categories"]["descriptor"][0]["entities"] = ["object_box"]
    with pytest.raises(ValueError, match="only object entries"):
        Glossary.model_validate(raw)
    raw = _raw_glossary()
    raw["categories"]["object"][0]["entities"] = ["object box"]
    with pytest.raises(ValueError, match="does not match"):
        Glossary.model_validate(raw)
    raw = _raw_glossary()
    raw["categories"]["object"][0]["entities"] = ["object_box", "object_box"]
    with pytest.raises(ValueError, match="duplicate entity"):
        Glossary.model_validate(raw)
