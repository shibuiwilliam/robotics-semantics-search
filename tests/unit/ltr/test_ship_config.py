"""``configs/ltr/ship.yaml`` (ADR-0012 D-7.9): the pinned lists and the validation contract."""

from __future__ import annotations

import copy
import datetime
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch.ltr._eval import gate
from robosearch.ltr.ship import (
    GATE_TARGET_IDS,
    ShipConfig,
    ShipConfigError,
    default_ship_config_path,
    load_ship_config,
    ship_config_sha256,
)
from robosearch.schemas import RankingProfile

pytestmark = pytest.mark.unit


def _raw() -> dict[str, Any]:
    return yaml.safe_load(default_ship_config_path().read_text(encoding="utf-8"))


def _write(tmp_path: Path, raw: object) -> Path:
    path = tmp_path / "ship.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")  # pyright: ignore[reportUnknownMemberType]
    return path


def test_the_committed_lists_are_pinned() -> None:
    cfg = load_ship_config()
    assert cfg.adr == "0012" and cfg.g3_rule == "adr-0012-rev1" and cfg.version == 1
    assert cfg.decided_on == datetime.date(2026, 11, 29)
    assert cfg.evidence_run == "p3-eval-cf330fdf543c"
    assert cfg.evidence_quality_digest == (
        "b265651003721461a15829aea687fe28da8df4026fa99f2c6f22ccc31f805581"
    )
    assert cfg.shipped_model_profiles == ("sensor_anomaly_debug", "training_data_mining")
    assert set(cfg.rrf_fallback_profiles) == {"scene_discovery", "sim_config_match"}
    assert cfg.shipped == {"sensor_anomaly_debug", "training_data_mining"}
    assert cfg.fallback == {"scene_discovery", "sim_config_match"}
    assert cfg.is_fallback("scene_discovery") and not cfg.is_fallback("training_data_mining")
    assert cfg.fallback_reason("training_data_mining") is None
    assert "CI includes 0" in str(cfg.fallback_reason("scene_discovery"))
    assert "rule_relearning" in str(cfg.fallback_reason("sim_config_match"))


def test_only_the_five_user_approved_deviations_are_listed_with_the_approval_date() -> None:
    cfg = load_ship_config()
    assert cfg.approved_deviations == (
        "sensor_anomaly_debug:recall_episode@50",
        "sim_config_match:param_error",
        # ADR-0012 addendum (PLAN D-037): approved, still not_met
        "sensor_anomaly_debug:mrr",
        "training_data_mining:diversity_gain",
        "scene_discovery:ndcg@10",
    )
    assert cfg.approved_on == datetime.date(2026, 11, 29)
    # exactly these gate items are NOT approved: latency, DTW, and corrupted_rate (not a deviation)
    assert GATE_TARGET_IDS - set(cfg.approved_deviations) == {
        "training_data_mining:corrupted_rate",
        "scene_discovery:latency_p95",
        "sensor_anomaly_debug:latency_p95",
        "sim_config_match:latency_p95",
        "sensor_anomaly_debug:dtw_200",
    }


@pytest.mark.parametrize(
    "unknown",
    [
        "scene_discovery:mrr",  # a real profile and metric, but not a gate item
        "sensor_anomaly_debug:MRR",  # ids are case sensitive
        "training_data_mining:latency_p95",  # this profile has no latency item
        "sensor_anomaly_debug:mrr ",  # no silent normalisation
    ],
)
def test_an_unknown_id_added_to_the_committed_list_is_rejected(
    tmp_path: Path, unknown: str
) -> None:
    raw = _raw()
    raw["approved_deviations"].append(unknown)
    with pytest.raises(ShipConfigError, match="not gate target ids"):
        load_ship_config(_write(tmp_path, raw))


def test_the_report_block_carries_hash_and_both_lists() -> None:
    cfg = load_ship_config()
    block = cfg.report_block()
    assert block == {
        "sha256": ship_config_sha256(cfg),
        "shipped_model_profiles": ["sensor_anomaly_debug", "training_data_mining"],
        "rrf_fallback_profiles": ["scene_discovery", "sim_config_match"],
    }
    assert len(block["sha256"]) == 64


def test_the_hash_is_formatting_independent_and_changes_with_content(tmp_path: Path) -> None:
    base = load_ship_config()
    again = load_ship_config(_write(tmp_path, _raw()))
    assert ship_config_sha256(again) == ship_config_sha256(base)
    raw = _raw()
    raw["rrf_fallback_profiles"]["scene_discovery"]["reason"] = "another reason"
    assert ship_config_sha256(load_ship_config(_write(tmp_path, raw))) != ship_config_sha256(base)


def test_the_gate_target_ids_are_the_ids_of_the_gate_tests() -> None:
    quality = {
        f"{p}:{t}"
        for p, t in [
            ("scene_discovery", "ndcg@10"),
            ("sensor_anomaly_debug", "recall_episode@50"),
            ("sensor_anomaly_debug", "mrr"),
            ("training_data_mining", "diversity_gain"),
            ("training_data_mining", "corrupted_rate"),
            ("sim_config_match", "param_error"),
        ]
    }
    latency = {f"{p}:latency_p95" for p in ("scene_discovery", "sensor_anomaly_debug",
                                            "sim_config_match")}  # fmt: skip
    assert quality | latency | {"sensor_anomaly_debug:dtw_200"} == set(GATE_TARGET_IDS)
    assert set(gate.PROFILES) == {p.value for p in RankingProfile}


def _mutated(**changes: object) -> dict[str, Any]:
    raw = copy.deepcopy(_raw())
    raw.update(changes)
    return raw


@pytest.mark.parametrize(
    "bad",
    [
        {"surprise": 1},  # unknown key
        {"version": 2},
        {"adr": "0009"},
        {"g3_rule": "adr-0009"},
        {"shipped_model_profiles": []},  # at least one shipped
        {"shipped_model_profiles": ["sensor_anomaly_debug", "sensor_anomaly_debug"]},
        {"shipped_model_profiles": ["sensor_anomaly_debug", "nonsense"]},  # not a profile
        # overlap: shipped and fallback
        {
            "shipped_model_profiles": [
                "sensor_anomaly_debug",
                "training_data_mining",
                "scene_discovery",
            ]
        },
        # not covering: sim_config_match is nowhere
        {"rrf_fallback_profiles": {"scene_discovery": {"reason": "x"}}},
        # an unknown fallback profile
        {
            "rrf_fallback_profiles": {
                "scene_discovery": {"reason": "x"},
                "sim_config_match": {"reason": "x"},
                "nonsense": {"reason": "x"},
            }
        },
        # empty reason
        {
            "rrf_fallback_profiles": {
                "scene_discovery": {"reason": ""},
                "sim_config_match": {"reason": "x"},
            }
        },
        {"rrf_fallback_profiles": {"scene_discovery": {"reason": "x"}, "sim_config_match": {}}},
        # a fallback entry with an unknown key
        {
            "rrf_fallback_profiles": {
                "scene_discovery": {"reason": "x", "why": "y"},
                "sim_config_match": {"reason": "x"},
            }
        },
        {"approved_deviations": ["sensor_anomaly_debug:ndcg"]},  # not a gate target id
        {"approved_deviations": ["scene_discovery"]},  # a bare profile is not a target id
        {"approved_deviations": ["sim_config_match:param_error", "sim_config_match:param_error"]},
        {"approved_on": None},  # approved deviations without a date
        {"evidence_quality_digest": None},  # approved deviations without their evidence
        {"evidence_quality_digest": "b2656510"},  # not a full sha256
        {"evidence_quality_digest": "B" * 64},
        {"evidence_run": ""},
        {"decided_on": "not a date"},
    ],
)
def test_invalid_configs_are_rejected(tmp_path: Path, bad: dict[str, Any]) -> None:
    with pytest.raises(ShipConfigError):
        load_ship_config(_write(tmp_path, _mutated(**bad)))


def test_a_fallback_only_split_without_shipped_profiles_is_invalid(tmp_path: Path) -> None:
    raw = _mutated(
        shipped_model_profiles=[],
        rrf_fallback_profiles={p.value: {"reason": "x"} for p in RankingProfile},
    )
    with pytest.raises(ShipConfigError, match="at least one"):
        load_ship_config(_write(tmp_path, raw))


def test_a_different_valid_partition_loads(tmp_path: Path) -> None:
    raw = _mutated(
        shipped_model_profiles=[p.value for p in RankingProfile],
        rrf_fallback_profiles={},
        approved_deviations=[],
        approved_on=None,
    )
    cfg = load_ship_config(_write(tmp_path, raw))
    assert cfg.fallback == frozenset() and len(cfg.shipped) == 4


def test_missing_or_unparseable_files_are_ship_config_errors(tmp_path: Path) -> None:
    with pytest.raises(ShipConfigError, match="cannot read"):
        load_ship_config(tmp_path / "absent.yaml")
    broken = tmp_path / "ship.yaml"
    broken.write_text("shipped_model_profiles: [unclosed", encoding="utf-8")
    with pytest.raises(ShipConfigError):
        load_ship_config(broken)
    broken.write_text("- a\n- list\n", encoding="utf-8")
    with pytest.raises(ShipConfigError):
        load_ship_config(broken)


def _missing(tmp_path: Path) -> Path:
    return tmp_path / "absent.yaml"


def _directory(tmp_path: Path) -> Path:
    path = tmp_path / "ship.yaml"
    path.mkdir()
    return path


def _unparseable(tmp_path: Path) -> Path:
    path = tmp_path / "ship.yaml"
    path.write_text("shipped_model_profiles: [unclosed", encoding="utf-8")
    return path


def _not_utf8(tmp_path: Path) -> Path:
    path = tmp_path / "ship.yaml"
    path.write_bytes(b"\xff\xfe\x00bad")
    return path


def _unknown_key(tmp_path: Path) -> Path:
    return _write(tmp_path, _mutated(surprise=1))


def _path_as_value(tmp_path: Path) -> Path:
    return _write(tmp_path, _mutated(version=str(tmp_path / "secret.yaml")))


@pytest.mark.parametrize(
    "make",
    [_missing, _directory, _unparseable, _not_utf8, _unknown_key, _path_as_value],
)
def test_errors_carry_no_filesystem_paths(tmp_path: Path, make: Callable[[Path], Path]) -> None:
    with pytest.raises(ShipConfigError) as exc:
        load_ship_config(make(tmp_path))
    rendered = "".join(traceback.format_exception(exc.value))
    assert str(tmp_path) not in str(exc.value)
    # not through a chained cause either (a logged traceback would carry it)
    assert exc.value.__cause__ is None and exc.value.__suppress_context__
    assert str(tmp_path / "secret.yaml") not in rendered
    assert f"'{tmp_path}" not in rendered
    assert "ship.yaml" in str(exc.value)


def test_errors_still_say_what_is_wrong(tmp_path: Path) -> None:
    with pytest.raises(ShipConfigError, match="FileNotFoundError"):
        load_ship_config(_missing(tmp_path))
    with pytest.raises(ShipConfigError, match="surprise"):
        load_ship_config(_unknown_key(tmp_path))
    with pytest.raises(ShipConfigError, match="line 1"):
        load_ship_config(_unparseable(tmp_path))


def test_the_config_model_is_frozen() -> None:
    cfg = load_ship_config()
    assert isinstance(cfg, ShipConfig)
    with pytest.raises(Exception):  # noqa: B017 (pydantic ValidationError on a frozen model)
        cfg.evidence_run = "x"  # type: ignore[misc]


def test_the_module_imports_only_schemas_and_yaml() -> None:
    import ast

    import robosearch.ltr.ship as module

    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    internal = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("robosearch")
    }
    assert internal == {"robosearch.schemas"}
