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
