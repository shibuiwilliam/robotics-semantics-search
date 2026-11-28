from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from robosearch.schemas import (
    VECTOR_FIELD_TO_TASK,
    IndexManifest,
    ManifestMismatchError,
    VectorDType,
    VectorFieldManifest,
    feature_spec_hash,
)

pytestmark = pytest.mark.unit


def _vf(field: str = "text_emb", **kw: object) -> VectorFieldManifest:
    data: dict[str, object] = {
        "field": field,
        "provider": "hf_local",
        "model": "intfloat/multilingual-e5-large",
        "revision": "abc123",
        "dims": 1024,
        "dtype": "float16",
    }
    return VectorFieldManifest.model_validate(data | kw)


def _manifest(**kw: object) -> IndexManifest:
    data: dict[str, object] = {
        "schema_version": 1,
        "feature_spec_hash": feature_spec_hash(),
        "vector_fields": (_vf("text_emb"), _vf("motion_sensor_emb_canonical", dims=256)),
        "created_at": datetime(2026, 11, 27, 9, 30, tzinfo=UTC),
        "corpus_name": "bench_small",
        "segment_count": 1200,
    }
    return IndexManifest.model_validate(data | kw)


def test_roundtrip() -> None:
    m = _manifest()
    assert IndexManifest.model_validate_json(m.model_dump_json()) == m
    vf = _vf()
    assert VectorFieldManifest.model_validate_json(vf.model_dump_json()) == vf
    assert vf.dtype is VectorDType.float16


def test_compatible_ignores_informational_fields() -> None:
    a = _manifest()
    b = _manifest(
        corpus_name="other",
        segment_count=5,
        created_at=datetime(2027, 1, 1, tzinfo=UTC),
    )
    a.assert_compatible(b)
    b.assert_compatible(a)


@pytest.mark.parametrize(
    ("patch", "needle"),
    [
        ({"provider": "mlx_local"}, "provider"),
        ({"model": "other-model"}, "model"),
        ({"revision": "def456"}, "revision"),
        ({"dims": 768}, "dims"),
        ({"dtype": "float32"}, "dtype"),
    ],
)
def test_space_mismatch_raises(patch: dict[str, object], needle: str) -> None:
    a = _manifest()
    b = _manifest(
        vector_fields=(_vf("text_emb", **patch), _vf("motion_sensor_emb_canonical", dims=256))
    )
    with pytest.raises(ManifestMismatchError, match=needle) as exc:
        a.assert_compatible(b)
    assert any(d.startswith("text_emb") for d in exc.value.differences)


def test_schema_version_hash_and_field_set_mismatch() -> None:
    a = _manifest()
    with pytest.raises(ManifestMismatchError, match="schema_version"):
        a.assert_compatible(_manifest(schema_version=2))
    with pytest.raises(ManifestMismatchError, match="feature_spec_hash"):
        a.assert_compatible(_manifest(feature_spec_hash="0" * 64))
    with pytest.raises(ManifestMismatchError, match="present only in"):
        a.assert_compatible(_manifest(vector_fields=(_vf("text_emb"),)))


def test_mismatch_error_is_value_error_listing_all_differences() -> None:
    a = _manifest()
    b = _manifest(schema_version=3, feature_spec_hash="1" * 64)
    with pytest.raises(ManifestMismatchError) as exc:
        a.assert_compatible(b)
    assert isinstance(exc.value, ValueError)
    assert len(exc.value.differences) == 2


def test_rejections() -> None:
    with pytest.raises(ValidationError):
        _vf(dims=0)
    with pytest.raises(ValidationError):
        _vf("not_a_vector_field")
    with pytest.raises(ValidationError):
        _vf(revision="")
    with pytest.raises(ValidationError):
        _vf(provider="")
    with pytest.raises(ValidationError):
        _manifest(vector_fields=(_vf("text_emb"), _vf("text_emb")))
    with pytest.raises(ValidationError):
        _manifest(created_at=datetime(2026, 1, 1))
    with pytest.raises(ValidationError):
        _manifest(feature_spec_hash="short")
    with pytest.raises(ValidationError):
        _manifest(schema_version=0)


def test_error_is_importable_from_both_homes() -> None:
    from robosearch.schemas import errors, index

    assert index.ManifestMismatchError is errors.ManifestMismatchError is ManifestMismatchError


def test_vector_field_to_task_covers_every_vector_field() -> None:
    from robosearch.schemas import SegmentVectors

    assert set(VECTOR_FIELD_TO_TASK) == set(SegmentVectors.model_fields)
    assert VECTOR_FIELD_TO_TASK == {
        "text_emb": "text_embed",
        "video_emb_wrist": "video_embed",
        "video_emb_third_person": "video_embed",
        "motion_sensor_emb_canonical": "ts_embed",
        "motion_sensor_emb_robot": "ts_embed",
    }
