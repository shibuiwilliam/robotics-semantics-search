"""``lineage.json`` of a retrained candidate (ADR-0013 D-6), published atomically with the model.

Schema ``robosearch-ltr-lineage-v1``: profile, the hashes of the model and its masked twin, the
dataset fingerprint (equal to the manifest's), the training corpora, the sorted episode ids of
every train and val row including seed and example episodes, the query hashes of the training and
val queries, the Tier 1 frames, the Tier 3 block, config hashes and ``lineage_sha256`` (sha256 of
the canonical JSON of every other field). No paths. The seal detects corruption and casual edits;
it is not a signature.

Fields beyond the D-6 list: ``variant`` (``full`` | ``masked``), ``masked_model_sha256`` (how the
gate finds the twin) and ``negative_control`` (the label-shuffle seed of a D-10.5 negative control,
``null`` for a real candidate; the gate refuses to promote a model that carries it).

``tier3.training_rows`` (optional, additive) names the logged rows the Tier 3 part was trained on,
for the D-10 item 1 parity check. When absent it is left out of the file and of the seal, so a
lineage written without it keeps its bytes and its ``lineage_sha256``.

ADR-0019 adds two more optional top-level fields with the same rule (left out of the file and of
the seal when empty / absent, so every older lineage keeps its bytes and seal):
``training_exclusion`` (the sorted features ``trainer.yaml`` removed from every model of the run:
the full model's mask, and part of the twin's mask, D-7) and ``null_ensemble_sha256`` (sha256 of
the ``nulls.json`` bytes of the candidate's label-shuffled null ensemble, D-3; only on the
``full`` variant of a candidate).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from robosearch.schemas import RankingProfile

__all__ = [
    "LINEAGE_FILE",
    "LINEAGE_SCHEMA",
    "Lineage",
    "LineageError",
    "NegativeControlInfo",
    "Tier1Lineage",
    "Tier3Lineage",
    "Tier3TrainingRows",
    "read_lineage",
]

LINEAGE_FILE: Final[str] = "lineage.json"
LINEAGE_SCHEMA: Final[str] = "robosearch-ltr-lineage-v1"
_Sha = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_NonEmpty = Annotated[str, Field(min_length=1)]


class LineageError(ValueError):
    """``lineage.json`` is missing, malformed, altered or inconsistent with its model."""


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class Tier1Lineage(_Frozen):
    """The Tier 1 part of the mixed set: the frames version and the qrels behind it."""

    frames_corpus: _NonEmpty
    frames_version: _NonEmpty
    frames_manifest_sha256: _Sha
    qrels_version: _NonEmpty
    qrels_manifest_sha256: _Sha
    n_train_queries: int = Field(ge=1)
    n_val_queries: int = Field(ge=1)


class Tier3TrainingRows(_Frozen):
    """The Tier 3 training rows: ``{query_id: sorted segment ids}`` and the digest of their logged
    features (``ltr._labels.tier3_rows.training_rows_sha256``)."""

    segment_ids: dict[_NonEmpty, tuple[_NonEmpty, ...]] = Field(min_length=1)
    features_sha256: _Sha

    @model_validator(mode="after")
    def _sorted_segments(self) -> Tier3TrainingRows:
        for query_id, segments in self.segment_ids.items():
            if not segments or list(segments) != sorted(set(segments)):
                raise ValueError(f"segment ids of {query_id} must be non-empty, sorted and unique")
        return self


class Tier3Lineage(_Frozen):
    """The Tier 3 part: cutoff, counts, exclusions, propensity, weighting and hashes."""

    cutoff: _NonEmpty
    training_corpus: _NonEmpty
    n_queries: int = Field(ge=1)
    n_rows: int = Field(ge=1)
    grade_counts: dict[str, int]
    exclusions: dict[str, int]
    eta: float = Field(ge=0.0)
    eta_source: Literal["assumed", "fitted"]
    scheme: _NonEmpty
    floor: float = Field(gt=0.0, le=1.0)
    alpha: float = Field(gt=0.0)
    val_scores: dict[str, float]
    val_metric: _NonEmpty
    label_gain: tuple[int, ...]
    eta_report_sha256: _Sha | None
    session_manifest_sha256s: tuple[_Sha, ...]
    training_rows: Tier3TrainingRows | None = None

    @model_validator(mode="after")
    def _fitted_has_report(self) -> Tier3Lineage:
        if (self.eta_source == "fitted") != (self.eta_report_sha256 is not None):
            raise ValueError("eta_report_sha256 is set exactly when eta_source is 'fitted'")
        return self

    @model_validator(mode="after")
    def _rows_match_counts(self) -> Tier3Lineage:
        rows = self.training_rows
        if rows is not None and (
            len(rows.segment_ids) != self.n_queries
            or sum(len(s) for s in rows.segment_ids.values()) != self.n_rows
        ):
            raise ValueError("training_rows disagrees with n_queries / n_rows")
        return self


class NegativeControlInfo(_Frozen):
    shuffle_seed: int = Field(ge=0)


class Lineage(_Frozen):
    schema_id: Literal["robosearch-ltr-lineage-v1"] = Field(alias="schema")
    profile: RankingProfile
    variant: Literal["full", "masked"]
    model_sha256: _Sha
    masked_model_sha256: _Sha | None
    dataset_fingerprint: _NonEmpty
    training_corpora: tuple[_NonEmpty, ...] = Field(min_length=1)
    episode_ids: tuple[_NonEmpty, ...] = Field(min_length=1)
    query_hashes: tuple[_Sha, ...]
    tier1: Tier1Lineage
    tier3: Tier3Lineage
    config_sha256s: dict[str, _Sha]
    negative_control: NegativeControlInfo | None
    training_exclusion: tuple[_NonEmpty, ...] = ()
    null_ensemble_sha256: _Sha | None = None
    lineage_sha256: _Sha

    @model_validator(mode="after")
    def _sorted(self) -> Lineage:
        for name, values in (
            ("episode_ids", self.episode_ids),
            ("query_hashes", self.query_hashes),
            ("training_corpora", self.training_corpora),
            ("training_exclusion", self.training_exclusion),
        ):
            if list(values) != sorted(set(values)):
                raise ValueError(f"{name} must be sorted and unique")
        return self

    def _dump(self) -> dict[str, Any]:
        """The file's content: an absent optional field is left out (not written as ``null``)."""
        body = self.model_dump(mode="json", by_alias=True)
        if self.tier3.training_rows is None:
            del body["tier3"]["training_rows"]
        if not self.training_exclusion:
            del body["training_exclusion"]
        if self.null_ensemble_sha256 is None:
            del body["null_ensemble_sha256"]
        return body

    def _body(self) -> dict[str, Any]:
        body = self._dump()
        body.pop("lineage_sha256")
        return body

    def compute_sha256(self) -> str:
        text = json.dumps(self._body(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @classmethod
    def sealed(cls, fields: Mapping[str, Any]) -> Lineage:
        """Validate ``fields`` (without ``schema`` / ``lineage_sha256``) and attach the seal."""
        body = {**fields, "schema": LINEAGE_SCHEMA, "lineage_sha256": "0" * 64}
        draft = cls.model_validate(body)
        hit = _path_like(draft.model_dump(mode="json", by_alias=True))
        if hit is not None:
            raise LineageError(f"refusing a path-like value in the lineage at {hit}")
        return draft.model_copy(update={"lineage_sha256": draft.compute_sha256()})

    def to_json(self) -> str:
        return json.dumps(self._dump(), sort_keys=True, indent=2, allow_nan=False) + "\n"


def _path_like(obj: object, where: str = "$") -> str | None:
    if isinstance(obj, str):
        return where if obj.startswith(("/", "~", "file:", "sqlite:")) else None
    if isinstance(obj, dict):
        for key, value in cast("dict[str, object]", obj).items():
            hit = _path_like(key, where) or _path_like(value, f"{where}.{key}")
            if hit:
                return hit
    elif isinstance(obj, list | tuple):
        for i, value in enumerate(cast("list[object]", obj)):
            hit = _path_like(value, f"{where}[{i}]")
            if hit:
                return hit
    return None


def read_lineage(directory: Path | str) -> Lineage | None:
    """The verified lineage of a model directory; ``None`` when it has none.

    :class:`LineageError` when the file is unreadable, malformed or altered. The caller checks it
    against the manifest (model hash and dataset fingerprint).
    """
    path = Path(directory) / LINEAGE_FILE
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise LineageError(f"cannot read {LINEAGE_FILE}: {exc.strerror or 'io error'}") from None
    try:
        lineage = Lineage.model_validate_json(raw)
    except ValidationError as exc:
        fields = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'lineage'}: {e['msg']}"
            for e in exc.errors(include_url=False, include_input=False, include_context=False)
        )
        raise LineageError(f"{LINEAGE_FILE} is malformed: {fields}") from None
    if lineage.compute_sha256() != lineage.lineage_sha256:
        raise LineageError(f"{LINEAGE_FILE} was altered (lineage_sha256 mismatch)")
    return lineage
