"""``configs/search/dtw.yaml`` loader and validation."""

from __future__ import annotations

from typing import Any

import pytest
import yaml

from robosearch.schemas.raw import CANONICAL_CHANNELS
from robosearch.search._dtw.config import (
    FORCE_CHANNEL,
    DtwConfig,
    DtwConfigError,
    default_dtw_path,
    load_dtw_config,
    parse_dtw_config,
)

pytestmark = pytest.mark.unit


def raw() -> dict[str, Any]:
    loaded: object = yaml.safe_load(default_dtw_path().read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    assert isinstance(loaded, dict)
    return dict(loaded)  # pyright: ignore[reportUnknownArgumentType]


def test_repository_config_loads_with_the_documented_defaults() -> None:
    cfg = load_dtw_config()
    assert cfg.band_ratio == 0.15
    assert cfg.sample_rate_hz == 50
    assert "total_normal_force_n" in cfg.channels and "ee_lin_vel_norm" in cfg.channels
    assert cfg.xcorr.channel == "total_normal_force_n"
    assert cfg.max_query_samples == 200
    assert cfg.with_workers(2).io.workers == 2 and cfg.io.workers >= 1


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("band_ratio",), -0.1),
        (("band_ratio",), 1.5),
        (("cost_clip",), 0.0),
        (("sample_rate_hz",), 100),
        (("io", "workers"), 0),
        (("window", "min_query_ratio"), 0.5),
        (("window", "max_window_sec"), 1.0),  # < ratio * max_len_sec
        (("query", "min_len_samples"), 1),
        (("xcorr", "channel"), "ee_lin_vel_norm"),  # not a stored column
        (("channels",), {}),
        (("channels",), {"no_such_channel": {"scale": 1.0, "weight": 1.0}}),
        (("channels",), {"total_normal_force_n": {"scale": 0.0, "weight": 1.0}}),
        (("channels",), {"total_normal_force_n": {"scale": 1.0, "weight": -1.0}}),
    ],
)
def test_invalid_values_are_rejected(path: tuple[str, ...], value: object) -> None:
    doc = raw()
    node = doc
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(DtwConfigError):
        parse_dtw_config(doc)


def test_the_force_channel_is_required_in_channels() -> None:
    """A missing entry would make ``subseq_dtw_force`` read 0.0, i.e. a perfect match."""
    assert FORCE_CHANNEL == CANONICAL_CHANNELS[9] == "total_normal_force_n"
    doc = raw()
    del doc["channels"][FORCE_CHANNEL]
    assert doc["channels"], "the other channels stay, so only the missing one is at fault"
    with pytest.raises(DtwConfigError, match="channels must include 'total_normal_force_n'"):
        parse_dtw_config(doc)


def test_the_xcorr_channel_must_be_the_force_channel() -> None:
    """``xcorr_peak_force`` reads the force key only; another channel would leave it at 0.0."""
    doc = raw()
    doc["xcorr"]["channel"] = "max_slip_vel_mps"  # a stored, configured channel
    with pytest.raises(DtwConfigError, match=r"xcorr\.channel must be 'total_normal_force_n'"):
        parse_dtw_config(doc)


def test_a_config_with_the_force_channel_alone_is_valid() -> None:
    doc = raw()
    doc["channels"] = {FORCE_CHANNEL: doc["channels"][FORCE_CHANNEL]}
    assert parse_dtw_config(doc).channel_names == (FORCE_CHANNEL,)


def test_unknown_keys_and_wrong_types_are_rejected() -> None:
    doc = raw()
    doc["surprise"] = 1
    with pytest.raises(DtwConfigError):
        parse_dtw_config(doc)
    with pytest.raises(DtwConfigError):
        parse_dtw_config([1, 2])
    doc = raw()
    del doc["band_ratio"]
    with pytest.raises(DtwConfigError):
        parse_dtw_config(doc)


def test_missing_file_is_a_config_error(tmp_path: object) -> None:
    with pytest.raises(DtwConfigError):
        load_dtw_config(str(tmp_path) + "/nope.yaml")


def test_config_is_frozen() -> None:
    cfg: DtwConfig = load_dtw_config()
    with pytest.raises(Exception, match="frozen"):
        cfg.band_ratio = 0.5  # pyright: ignore[reportAttributeAccessIssue]
