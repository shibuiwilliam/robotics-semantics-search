from __future__ import annotations

import copy
import pickle

import pytest

from robosearch.schemas import (
    C_CANON,
    CANONICAL_CHANNELS,
    CANONICAL_DOWNSAMPLE_FACTOR,
    CONTACT_SUMMARY_COLUMNS,
    DEFAULT_TIMESTEP_SEC,
    DERIVED_CHANNELS,
    SAX_SOURCE_CHANNEL,
    TIMESTEP_SEC_DEFAULT,
    ZARR_ARRAY_NAMES,
    ZARR_FRAME_TIMESTAMPS_GROUP,
    ZARR_OPTIONAL_ARRAY_NAMES,
    ApiNotAllowedError,
    BudgetExceededError,
    ManifestMismatchError,
    ProviderError,
    ProviderUnavailableError,
    SaxField,
    SegmentDocument,
    StructuredOutputError,
)

pytestmark = pytest.mark.unit


def test_error_hierarchy() -> None:
    assert issubclass(ProviderError, RuntimeError)
    assert issubclass(ProviderUnavailableError, ProviderError)
    assert issubclass(ApiNotAllowedError, ProviderUnavailableError)
    assert issubclass(BudgetExceededError, ProviderError)
    assert not issubclass(BudgetExceededError, ProviderUnavailableError)
    assert issubclass(StructuredOutputError, ProviderError)
    assert issubclass(ManifestMismatchError, ValueError)


def test_structured_output_error_attributes() -> None:
    e = StructuredOutputError(
        "bad", attempts=3, last_raw_output="{oops", validation_errors=["a", "b"]
    )
    assert (e.attempts, e.last_raw_output, e.validation_errors) == (3, "{oops", ("a", "b"))
    assert str(e) == "bad"
    d = StructuredOutputError("x", attempts=1)
    assert d.last_raw_output is None and d.validation_errors == ()


def test_manifest_mismatch_error_keeps_differences() -> None:
    e = ManifestMismatchError(["a", "b"])
    assert e.differences == ["a", "b"]
    assert "a; b" in str(e)


def test_canonical_channels() -> None:
    assert C_CANON == 16 == len(CANONICAL_CHANNELS) == len(set(CANONICAL_CHANNELS))
    assert CANONICAL_CHANNELS[0] == "ee_lin_vel_x"
    assert CANONICAL_CHANNELS[9] == "total_normal_force_n"
    assert CANONICAL_CHANNELS[11] == "max_slip_vel_mps"
    assert CANONICAL_CHANNELS[12] == "max_torque_load_ratio"
    assert CANONICAL_CHANNELS[15] == "ee_jerk_norm_mps3"
    assert CANONICAL_CHANNELS[:9] == tuple(
        f"{p}_{a}" for p in ("ee_lin_vel", "ee_ang_vel", "com_lin_vel") for a in "xyz"
    )


def test_contact_summary_and_zarr_names() -> None:
    assert len(CONTACT_SUMMARY_COLUMNS) == 8
    assert CONTACT_SUMMARY_COLUMNS[0] == "n_contacts"
    assert CONTACT_SUMMARY_COLUMNS[-1] == "unexpected_collision_flag"
    assert set(ZARR_ARRAY_NAMES) == {
        "time",
        "qpos",
        "qvel",
        "qacc",
        "ctrl",
        "act",
        "actuator_force",
        "sensordata",
        "canonical",
        "canonical_50hz",
        "contact_summary",
    }
    assert len(ZARR_ARRAY_NAMES) == len(set(ZARR_ARRAY_NAMES))
    assert set(ZARR_OPTIONAL_ARRAY_NAMES) == {"mocap_pos", "mocap_quat"}
    assert ZARR_FRAME_TIMESTAMPS_GROUP == "frame_timestamps_sec"
    assert TIMESTEP_SEC_DEFAULT == DEFAULT_TIMESTEP_SEC == 0.002
    assert CANONICAL_DOWNSAMPLE_FACTOR == 10


def test_sax_fields_and_sources() -> None:
    assert [f.value for f in SaxField] == ["force", "slip", "torque", "ee_vel"]
    assert {
        SaxField.force: "total_normal_force_n",
        SaxField.slip: "max_slip_vel_mps",
        SaxField.torque: "max_torque_load_ratio",
        SaxField.ee_vel: "ee_lin_vel_norm",
    } == SAX_SOURCE_CHANNEL
    stored = set(CANONICAL_CHANNELS)
    for f, channel in SAX_SOURCE_CHANNEL.items():
        assert channel in stored or channel in DERIVED_CHANNELS, f
    assert DERIVED_CHANNELS == ("ee_lin_vel_norm",)
    assert "ee_lin_vel_norm" not in stored


def test_sax_fields_match_segment_document_fields() -> None:
    for f in SaxField:
        assert f"sax_tokens_{f.value}" in SegmentDocument.model_fields
    assert {n for n in SegmentDocument.model_fields if n.startswith("sax_tokens_")} == {
        f"sax_tokens_{f.value}" for f in SaxField
    }


def _same_structured(a: StructuredOutputError, b: StructuredOutputError) -> None:
    assert type(a) is type(b)
    assert str(a) == str(b)
    assert (a.message, a.attempts, a.last_raw_output, a.validation_errors) == (
        b.message,
        b.attempts,
        b.last_raw_output,
        b.validation_errors,
    )
    assert a.args == b.args


def _clones(e: Exception) -> list[Exception]:
    return [pickle.loads(pickle.dumps(e)), copy.copy(e), copy.deepcopy(e)]


@pytest.mark.parametrize(
    "error",
    [
        StructuredOutputError(
            "bad json", attempts=3, last_raw_output="{oops", validation_errors=["a", "b"]
        ),
        StructuredOutputError("minimal", attempts=1),
    ],
)
def test_structured_output_error_survives_pickle_and_copy(error: StructuredOutputError) -> None:
    for clone in _clones(error):
        assert isinstance(clone, StructuredOutputError)
        _same_structured(error, clone)
        assert isinstance(clone.validation_errors, tuple)


def test_manifest_mismatch_error_survives_pickle_and_copy() -> None:
    e = ManifestMismatchError(["dims 4 != 8", "revision 'a' != 'b'"])
    for clone in _clones(e):
        assert isinstance(clone, ManifestMismatchError)
        assert str(clone) == str(e)
        assert clone.differences == e.differences
        assert clone.args == e.args
    c = copy.deepcopy(e)
    c.differences.append("x")  # deep copy does not alias
    assert len(e.differences) == 2


@pytest.mark.parametrize(
    "cls", [ProviderError, ProviderUnavailableError, ApiNotAllowedError, BudgetExceededError]
)
def test_simple_provider_errors_survive_pickle(cls: type[Exception]) -> None:
    e = cls("boom")
    for clone in _clones(e):
        assert type(clone) is cls and str(clone) == "boom"
