"""Use-case preset files and loader (ADR-0021 D-9, D-10; ``search/usecases.py``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch.schemas import (
    OutcomeRelation,
    RangeFilter,
    RankingProfile,
    ResultShaping,
    UseCasePreset,
    VariationAxis,
    VariationRequest,
)
from robosearch.search._orchestrator.config import ProfileSettings, load_profiles_config
from robosearch.search._orchestrator.defaults import merge_default_filters
from robosearch.search.usecases import (
    UnknownUseCaseError,
    UseCaseConfigError,
    UseCaseRegistry,
    default_usecases,
    default_usecases_dir,
    load_usecases,
    parse_usecase,
    preset_shaping,
    preset_variation,
    resolve_variation,
)

SIX = (
    "controller_debug",
    "dataset_curation",
    "device_recall",
    "qa_failure_triage",
    "scene_browse",
    "sim_to_real_match",
)

# ADR-0021 D-10, verbatim: (profile, default filters, top_k, mmr, cap, exclude, keep, examples)
D10: dict[str, tuple[Any, ...]] = {
    "qa_failure_triage": (
        None,
        ({"field": "params.task_success", "eq": False},),
        20,
        None,
        1,
        True,
        (),
        (
            ("failed shelf placements", "棚への配置に失敗したケース"),
            ("collisions on a cluttered table", "散らかったテーブルでの衝突"),
        ),
    ),
    "controller_debug": (
        RankingProfile.sensor_anomaly_debug,
        (),
        20,
        None,
        2,
        True,
        (),
        (
            ("slip while lifting a heavy object", "重い物体を持ち上げ中に滑った"),
            ("force spike during stacking", "積み上げ中の力覚スパイク"),
        ),
    ),
    "dataset_curation": (
        RankingProfile.training_data_mining,
        (),
        50,
        None,
        1,
        True,
        (),
        (
            ("clean successful stacking", "きれいに積み上げに成功した例"),
            ("successful bin placement with the Franka", "Frankaでビンに置くのに成功した例"),
        ),
    ),
    "sim_to_real_match": (
        RankingProfile.sim_config_match,
        (),
        20,
        None,
        1,
        True,
        (),
        (
            (
                "UR5e picking a cylinder with friction 0.4 and mass 0.8 kg",
                "摩擦0.4、質量0.8kgの円柱をUR5eでつかむ",
            ),
            (
                "Franka pushing a sphere on a low-friction table",
                "低摩擦のテーブルでFrankaが球体を押す",
            ),
        ),
    ),
    "scene_browse": (
        RankingProfile.scene_discovery,
        (),
        20,
        None,
        1,
        False,
        (),
        (
            ("grasping a cylinder on a cluttered table", "散らかったテーブルで円柱をつかむ"),
            ("placing a capsule into a bin", "カプセルをビンに入れる"),
        ),
    ),
    "device_recall": (
        RankingProfile.sim_config_match,
        (),
        10,
        None,
        1,
        True,
        (VariationAxis.robot_model, VariationAxis.task_type),
        (
            ("UR5e stacking boxes", "UR5eで箱を積む"),
            ("Franka push and slide", "Frankaで押して滑らせる"),
        ),
    ),
}


def _write(directory: Path, stem: str, doc: object) -> Path:
    path = directory / f"{stem}.yaml"
    text = yaml.safe_dump(doc, allow_unicode=True)  # pyright: ignore[reportUnknownMemberType]
    path.write_text(text, encoding="utf-8")
    return path


def _minimal(name: str, **extra: object) -> dict[str, object]:
    return {
        "name": name,
        "description": "test preset",
        "example_queries": [{"en": "a", "ja": "あ"}, {"en": "b", "ja": "い"}],
        **extra,
    }


# --------------------------------------------------------------------------- repository files


def test_all_six_presets_load_in_name_order() -> None:
    registry = load_usecases()
    assert registry.names == SIX
    assert [p.name for p in registry] == list(SIX)
    assert len(registry) == 6
    files = sorted(p.stem for p in default_usecases_dir().glob("*.yaml"))
    assert tuple(files) == SIX


@pytest.mark.parametrize("name", SIX)
def test_preset_matches_adr_0021_d10(name: str) -> None:
    preset = load_usecases().get(name)
    profile, filters, top_k, mmr, cap, exclude, keep, examples = D10[name]
    assert preset.name == name
    assert preset.description.strip()
    assert preset.ranking_profile == profile
    assert preset.default_filters == tuple(RangeFilter.model_validate(f) for f in filters)
    assert preset.top_k == top_k
    assert preset.mmr_lambda == mmr
    assert preset.max_per_episode == cap
    assert preset.exclude_same_episode is exclude
    assert preset.keep == keep
    assert preset.vary == ()
    assert preset.outcome is None
    assert tuple((e.en, e.ja) for e in preset.example_queries) == examples


def test_preset_profiles_exist_in_profiles_yaml() -> None:
    profiles = load_profiles_config()
    for preset in load_usecases():
        if preset.ranking_profile is not None:
            assert profiles.get(preset.ranking_profile) is not None


def test_default_usecases_is_cached() -> None:
    assert default_usecases() is default_usecases()
    assert default_usecases().names == SIX


def test_unknown_preset_is_refused_with_the_known_names() -> None:
    registry = default_usecases()
    with pytest.raises(UnknownUseCaseError) as info:
        registry.get("no_such_preset")
    err = info.value
    assert isinstance(err, ValueError) and isinstance(err, LookupError)
    assert err.name == "no_such_preset"
    assert err.known == SIX
    for name in SIX:
        assert name in str(err)
    assert "no_such_preset" not in registry
    assert "scene_browse" in registry


# --------------------------------------------------------------------------- loader rules


def test_loader_order_is_independent_of_creation_order(tmp_path: Path) -> None:
    for name in ("zeta", "alpha", "mid"):
        _write(tmp_path, name, _minimal(name))
    (tmp_path / "ignored.yml").write_text("not: a preset\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    assert load_usecases(tmp_path).names == ("alpha", "mid", "zeta")
    assert load_usecases(str(tmp_path)).names == ("alpha", "mid", "zeta")


def test_name_must_equal_the_file_stem(tmp_path: Path) -> None:
    _write(tmp_path, "alpha", _minimal("beta"))
    with pytest.raises(UseCaseConfigError, match="must equal the file stem"):
        load_usecases(tmp_path)


@pytest.mark.parametrize(
    "doc",
    [
        ["not", "a", "mapping"],
        None,
        _minimal("bad", unknown_key=1),
        _minimal("bad", top_k=0),
        _minimal("bad", mmr_lambda=1.5),
        _minimal("bad", ranking_profile="no_profile"),
        _minimal("bad", keep=["robot_model"], vary=["robot_model"]),
        _minimal("bad", keep=["task_success"], outcome="same"),
        _minimal(
            "bad",
            default_filters=[
                {"field": "params.task_success", "eq": True},
                {"field": "params.task_success", "eq": False},
            ],
        ),
        _minimal("bad", default_filters=[{"field": "params.nope", "eq": 1}]),
        {"name": "bad", "description": "x", "example_queries": [{"en": "a", "ja": "あ"}]},
    ],
)
def test_invalid_presets_are_refused(tmp_path: Path, doc: object) -> None:
    _write(tmp_path, "bad", doc)
    with pytest.raises(UseCaseConfigError):
        load_usecases(tmp_path)


def test_unparsable_yaml_and_missing_directory(tmp_path: Path) -> None:
    (tmp_path / "broken.yaml").write_text("name: [unclosed\n", encoding="utf-8")
    with pytest.raises(UseCaseConfigError, match=r"cannot read broken\.yaml"):
        load_usecases(tmp_path)
    with pytest.raises(UseCaseConfigError, match="does not exist"):
        load_usecases(tmp_path / "missing")


def test_list_field_default_filters_may_repeat() -> None:
    preset = parse_usecase(
        _minimal(
            "boxes_on_tables",
            default_filters=[
                {"field": "mjcf_entities", "eq": "object_box"},
                {"field": "mjcf_entities", "eq": "table_top"},
            ],
        ),
        stem="boxes_on_tables",
    )
    assert len(preset.default_filters) == 2


def test_registry_rejects_duplicates_and_empty_registry_is_allowed(tmp_path: Path) -> None:
    a = parse_usecase(_minimal("a"), stem="a")
    with pytest.raises(UseCaseConfigError, match="duplicate"):
        UseCaseRegistry.of([a, a])
    empty = load_usecases(tmp_path)
    assert len(empty) == 0
    with pytest.raises(UnknownUseCaseError, match=r"\(none\)"):
        empty.get("a")


# --------------------------------------------------------------------------- helpers


def test_preset_shaping() -> None:
    by = default_usecases()
    assert preset_shaping(by.get("qa_failure_triage")) == ResultShaping(
        max_per_episode=1, exclude_same_episode=True
    )
    assert preset_shaping(by.get("controller_debug")) == ResultShaping(
        max_per_episode=2, exclude_same_episode=True
    )
    assert preset_shaping(by.get("scene_browse")) == ResultShaping(max_per_episode=1)
    unset = parse_usecase(_minimal("unset"), stem="unset")
    assert preset_shaping(unset) == ResultShaping()  # null = today's default (no cap, no exclusion)


def test_preset_variation_and_resolution_precedence() -> None:
    device = default_usecases().get("device_recall")
    keep = (VariationAxis.robot_model, VariationAxis.task_type)
    assert preset_variation(device) == VariationRequest(keep=keep)
    # nothing given: the preset's; no preset: the default
    assert resolve_variation(device) == VariationRequest(keep=keep)
    assert resolve_variation(None) == VariationRequest()
    # each field separately: a given keep replaces the preset's keep, the rest stays
    assert resolve_variation(device, keep=[VariationAxis.object_entity]) == VariationRequest(
        keep=(VariationAxis.object_entity,)
    )
    # an empty sequence is given ("none")
    assert resolve_variation(device, keep=()) == VariationRequest()
    assert resolve_variation(
        device, vary=[VariationAxis.friction_bin], outcome=OutcomeRelation.opposite
    ) == VariationRequest(
        keep=keep, vary=(VariationAxis.friction_bin,), outcome=OutcomeRelation.opposite
    )
    # a request value that conflicts with the preset's is refused by the L1 rules
    with pytest.raises(ValueError, match="both kept and varied"):
        resolve_variation(device, vary=[VariationAxis.robot_model])


def test_preset_outcome_counts_as_any_when_null() -> None:
    preset = UseCasePreset.model_validate(_minimal("x", keep=["task_success"]))
    assert preset_variation(preset).outcome is OutcomeRelation.any


# --------------------------------------------------------------------------- filter tiers


def _f(field: str, **kw: object) -> RangeFilter:
    return RangeFilter.model_validate({"field": field, **kw})


def test_merge_replaces_scalar_fields_and_ands_list_fields() -> None:
    plan = (_f("params.task_success", eq=True), _f("mjcf_entities", eq="object_box"))
    defaults = (
        _f("params.task_success", eq=False),
        _f("mjcf_entities", eq="table_top"),
        _f("params.robot_model", eq="ur5e_2f85"),
    )
    merged = merge_default_filters(plan, defaults)
    assert merged.filters == (*plan, defaults[1], defaults[2])
    assert merged.applied == (defaults[1], defaults[2])
    assert merged.overridden == (defaults[0],)


def test_profile_default_filters_one_per_scalar_field() -> None:
    base = load_profiles_config().get(RankingProfile.scene_discovery).model_dump()
    ok = ProfileSettings.model_validate(
        base
        | {
            "default_filters": [
                {"field": "mjcf_entities", "eq": "object_box"},
                {"field": "mjcf_entities", "eq": "table_top"},
            ]
        }
    )
    assert len(ok.default_filters) == 2
    with pytest.raises(ValueError, match="more than one filter"):
        ProfileSettings.model_validate(
            base
            | {
                "default_filters": [
                    {"field": "params.task_success", "eq": True},
                    {"field": "params.task_success", "eq": False},
                ]
            }
        )
