from __future__ import annotations

import importlib
import json
import platform
from typing import Any

import pytest
from pydantic import ValidationError

from robosearch.schemas import (
    CtrlMode,
    DomainRandParams,
    EpisodeRecord,
    FailureMode,
    SimConfig,
    platform_token,
)

from ._examples import episode_data, sim_config_data

pytestmark = pytest.mark.unit


def test_episode_roundtrip() -> None:
    ep = EpisodeRecord.model_validate(episode_data())
    assert ep.ctrl_mode is CtrlMode.impedance
    assert ep.failure_mode is FailureMode.slip
    assert EpisodeRecord.model_validate_json(ep.model_dump_json()) == ep


def test_episode_with_policy_checkpoint_uri_roundtrip() -> None:
    data = episode_data() | {"policy_checkpoint_uri": "s3://bucket/ckpt/pi.safetensors"}
    ep = EpisodeRecord.model_validate(data)
    assert EpisodeRecord.model_validate_json(ep.model_dump_json()) == ep


def test_sim_config_roundtrip_and_defaults() -> None:
    cfg = SimConfig.model_validate(sim_config_data())
    assert cfg.timestep_sec == 0.002
    assert SimConfig.model_validate_json(cfg.model_dump_json()) == cfg
    minimal = sim_config_data()
    for k in ("render_fps", "render_width_px", "render_height_px", "camera_names"):
        del minimal[k]
    cfg2 = SimConfig.model_validate(minimal)
    assert cfg2.timestep_sec == 0.002 and cfg2.camera_names == ("wrist_cam", "third_person_cam")


def test_domain_rand_roundtrip() -> None:
    p = DomainRandParams(object_mass_kg=1.0, surface_friction=0.0, gravity_mps2=1.62)
    assert DomainRandParams.model_validate_json(p.model_dump_json()) == p


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("object_mass_kg", 0.0),
        ("object_mass_kg", -1.0),
        ("object_mass_kg", float("nan")),
        ("surface_friction", -0.1),
        ("gravity_mps2", -0.1),
        ("gravity_mps2", 100.5),
        ("random_seed", 2**63),
        ("platform", "macOS-15.1-arm64"),
        ("platform", "Darwin-arm64"),
        ("platform", "darwin-aarch64"),
        ("controller_params", {"kp": float("nan")}),
        ("controller_params", {"a": {"b": [1.0, {"c": float("inf")}]}}),
        ("disturbance_force_n", -1.0),
        ("physics_stability_score", 1.01),
        ("physics_stability_score", -0.01),
        ("physics_stability_score", float("nan")),
        ("duration_sec", 0.0),
        ("total_energy_j", -1.0),
        ("random_seed", -1),
        ("ctrl_mode", "bogus"),
        ("failure_mode", "explosion"),
        ("mjcf_uri", "http://example.com/x.xml"),
        ("policy_checkpoint_uri", "ftp://host/ckpt"),
        ("mjcf_sha256", "xyz"),
        ("menagerie_commit", "not-a-commit"),
    ],
)
def test_episode_rejections(key: str, value: Any) -> None:
    with pytest.raises(ValidationError):
        EpisodeRecord.model_validate(episode_data() | {key: value})


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "01JD8Z3X6QK4M7N9P2R5T8V0W",  # 25 chars
        "01JD8Z3X6QK4M7N9P2R5T8V0WYZ",  # 27 chars
        "01JD8Z3X6QK4M7N9P2R5T8V0WI",  # 'I' not Crockford
        "01JD8Z3X6QK4M7N9P2R5T8V0WL",  # 'L'
        "01jd8z3x6qk4m7n9p2r5t8v0wy",  # lower case
        "81JD8Z3X6QK4M7N9P2R5T8V0WY",  # overflow first char
    ],
)
def test_bad_ulid_rejected(bad_id: str) -> None:
    with pytest.raises(ValidationError):
        EpisodeRecord.model_validate(episode_data() | {"episode_id": bad_id})


def test_success_with_failure_mode_rejected() -> None:
    with pytest.raises(ValidationError):
        EpisodeRecord.model_validate(episode_data() | {"task_success": True})
    ok = EpisodeRecord.model_validate(
        episode_data() | {"task_success": True, "failure_mode": "none"}
    )
    assert ok.task_success


def test_extra_fields_and_mutation_rejected() -> None:
    with pytest.raises(ValidationError):
        EpisodeRecord.model_validate(episode_data() | {"surprise": 1})
    ep = EpisodeRecord.model_validate(episode_data())
    with pytest.raises(ValidationError):
        ep.run_id = "other"  # pyright: ignore[reportAttributeAccessIssue]  # frozen-model test


def test_sim_config_rejections() -> None:
    with pytest.raises(ValidationError):
        SimConfig.model_validate(sim_config_data() | {"timestep_sec": 0.0})
    with pytest.raises(ValidationError):
        SimConfig.model_validate(sim_config_data() | {"duration_sec": 0.001})
    with pytest.raises(ValidationError):
        SimConfig.model_validate(sim_config_data() | {"camera_names": ["a", "a"]})
    bad_params = sim_config_data()
    bad_params["params"]["object_mass_kg"] = -0.5
    with pytest.raises(ValidationError):
        SimConfig.model_validate(bad_params)


def test_zero_gravity_and_max_seed_accepted() -> None:
    ep = EpisodeRecord.model_validate(
        episode_data() | {"gravity_mps2": 0.0, "random_seed": 2**63 - 1, "platform": "linux-x86_64"}
    )
    assert ep.gravity_mps2 == 0.0
    DomainRandParams(object_mass_kg=1.0, surface_friction=0.1, gravity_mps2=0.0)


def test_nested_controller_params_roundtrip() -> None:
    params = {"gains": {"kp": [120.0, 80.5], "ki": 0}, "tag": "nominal", "on": True, "x": None}
    ep = EpisodeRecord.model_validate(episode_data() | {"controller_params": params})
    assert EpisodeRecord.model_validate_json(ep.model_dump_json()) == ep
    poisoned = ep.model_dump_json().replace('"ki":0', '"ki":NaN')
    assert poisoned != ep.model_dump_json()
    with pytest.raises(ValidationError):
        EpisodeRecord.model_validate_json(poisoned)


@pytest.mark.parametrize("big", [2**53, -(2**53), 2**62, 2**63])
def test_controller_params_ints_must_fit_53_bits(big: int) -> None:
    for params in ({"seed": big}, {"nested": {"xs": [1, big]}}):
        with pytest.raises(ValidationError, match="53 bits"):
            EpisodeRecord.model_validate(episode_data() | {"controller_params": params})
    ok = {"a": 2**53 - 1, "b": -(2**53 - 1), "flag": True}
    EpisodeRecord.model_validate(episode_data() | {"controller_params": ok})


def test_linux_arm64_platform_accepted() -> None:
    EpisodeRecord.model_validate(episode_data() | {"platform": "linux-arm64"})
    EpisodeRecord.model_validate(episode_data() | {"platform": "windows-x86_64"})


@pytest.mark.parametrize(
    ("system", "machine", "token"),
    [
        ("Darwin", "arm64", "darwin-arm64"),
        ("Linux", "aarch64", "linux-arm64"),
        ("Linux", "x86_64", "linux-x86_64"),
        ("Windows", "AMD64", "windows-x86_64"),
        ("Darwin", "x86_64", "darwin-x86_64"),
    ],
)
def test_platform_token_normalises(
    monkeypatch: pytest.MonkeyPatch, system: str, machine: str, token: str
) -> None:
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    assert platform_token() == token
    EpisodeRecord.model_validate(episode_data() | {"platform": platform_token()})


@pytest.mark.parametrize(("system", "machine"), [("FreeBSD", "arm64"), ("Linux", "riscv64")])
def test_platform_token_rejects_unsupported(
    monkeypatch: pytest.MonkeyPatch, system: str, machine: str
) -> None:
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    with pytest.raises(ValueError, match="unsupported platform"):
        platform_token()


def test_platform_token_on_this_machine_matches_pattern() -> None:
    try:
        token = platform_token()
    except ValueError:
        pytest.skip("unsupported host platform")
    EpisodeRecord.model_validate(episode_data() | {"platform": token})


def test_catalog_row_roundtrip() -> None:
    ep = EpisodeRecord.model_validate(
        episode_data() | {"controller_params": {"kp": 1.5, "g": {"a": [1, 2]}, "n": None}}
    )
    row = ep.to_catalog_row()
    assert "controller_params" not in row
    assert isinstance(row["controller_params_json"], str)
    assert json.loads(row["controller_params_json"]) == ep.controller_params
    assert row["ctrl_mode"] == "impedance" and type(row["ctrl_mode"]) is str
    assert row["failure_mode"] == "slip" and type(row["failure_mode"]) is str
    assert row["policy_checkpoint_uri"] is None
    assert ep.to_catalog_row() == row  # deterministic
    assert EpisodeRecord.from_catalog_row(row) == ep
    json.dumps(row)  # fully JSON-able


def test_catalog_rows_with_heterogeneous_controller_params_fit_one_arrow_table() -> None:
    pa: Any = importlib.import_module("pyarrow")  # no type stubs shipped

    variants: list[dict[str, Any]] = [
        {"kp": 120.5},
        {"waypoints": [[0.1, 0.2], [0.3, 0.4]], "mode": "nominal"},
        {},
        {"nested": {"a": 1, "b": {"c": True}}, "kp": "high"},
    ]
    eps = [
        EpisodeRecord.model_validate(episode_data() | {"controller_params": p, "random_seed": i})
        for i, p in enumerate(variants)
    ]
    table = pa.Table.from_pylist([e.to_catalog_row() for e in eps])
    assert table.num_rows == 4
    assert pa.types.is_string(table.schema.field("controller_params_json").type)
    back = [EpisodeRecord.from_catalog_row(r) for r in table.to_pylist()]
    assert back == eps
    # the unencoded form is NOT table-safe for heterogeneous params (why the JSON column exists)
    with pytest.raises(Exception):  # noqa: B017  # pyarrow raises ArrowInvalid/TypeError
        pa.Table.from_pylist([e.model_dump(mode="json") for e in eps])
