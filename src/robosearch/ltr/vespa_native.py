"""Export of a trained model for native evaluation in Vespa (ADR-0014, optional Phase 5 path).

:func:`export_native_model` turns a ``TrainedModel`` into the LightGBM JSON that
``scripts/vespa_deploy.py --model`` deploys as ``<key>.json``: the dump of
``exporter.export_vespa_json`` with feature names ``ltr_<feature>`` and rewritten split
thresholds, nothing else. The Python ranker stays the reference; the server computes no feature
(the values of ``ltr/features.py`` are sent per query, ``NativeModelScorer.score_features``).

The thresholds
    LightGBM sends a value LEFT when ``x <= t``; Vespa when ``x < t``. For doubles,
    ``x <= t`` is ``x < nextafter(t, inf)``. LightGBM's dense predict (what
    ``TrainedModel.predict`` calls) also reads every input in ``[-Z, Z]``, ``Z`` = its
    ``kZeroThreshold``, as 0.0, and its binning puts splits at exactly ``-Z`` and ``Z``. Vespa
    compares the value as sent, so a threshold ``t`` inside that band needs the edge of the band
    instead: ``-Z <= t < 0`` (no value of the band goes left) becomes ``-Z``, and
    ``0 <= t <= Z`` (the whole band goes left) becomes ``nextafter(Z, inf)``. Feature values are
    never altered.

Only what has been verified to give equal scores is exported; anything else is refused
(:class:`VespaExportError`): a model of another ``FEATURE_SPEC`` (hash or feature order), default
directions for missing values, categorical splits, linear trees (a leaf computes a regression, not
its ``leaf_value``), averaged forests, objectives other than the trainer's ranking ones, and
thresholds that are not finite.

Which candidates it may rank
    Exporting does not allow ranking. A model is bound to the lexical scorer of its training data
    (``schemas.model_may_score``) and ``NativeModelScorer.score_features`` receives only a model
    key, so it cannot enforce that: whoever ranks with its scores MUST check
    ``model_may_score`` against ``index.base.backend_scorer_id`` first. The native path is a
    parity path, not serving.
"""

from __future__ import annotations

import json
import math
import re
import tempfile
from pathlib import Path
from typing import Any, Final

import numpy as np

from robosearch.ltr.exporter import VespaExportError, export_vespa_json
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import (
    NATIVE_FUNCTION_PREFIX,
    feature_names,
    feature_spec_hash,
    native_model_key,
)

__all__ = ["LIGHTGBM_ZERO", "export_native_model", "native_threshold"]

LIGHTGBM_ZERO: Final[float] = float(np.float32(1e-35))
"""LightGBM's ``kZeroThreshold``, a C ``float``: inputs with ``|x| <= `` it are read as 0.0."""

_DUMP_CLAMP: Final[float] = 1e300
"""``Booster.dump_model`` writes any threshold beyond +-1e300 (infinity included) as +-1e300."""

_OBJECTIVES: Final[tuple[str, ...]] = ("lambdarank", "rank_xendcg")
_LINEAR_TREE: Final[re.Pattern[str]] = re.compile(r"^is_linear=1$", re.MULTILINE)
"""The per-tree flag of the model text; the dump of such a tree carries ``leaf_coeff`` beside a
``leaf_value`` that is not what LightGBM predicts."""


def native_threshold(threshold: float) -> float:
    """The ``T`` for which Vespa's ``x < T`` is LightGBM's decision at split ``threshold`` for
    every finite ``x`` (see the module docstring)."""
    if not math.isfinite(threshold):
        raise VespaExportError(f"split threshold {threshold!r} is not finite")
    if -LIGHTGBM_ZERO <= threshold < 0.0:
        return -LIGHTGBM_ZERO
    if 0.0 <= threshold <= LIGHTGBM_ZERO:
        threshold = LIGHTGBM_ZERO
    above = math.nextafter(threshold, math.inf)
    if not math.isfinite(above):
        raise VespaExportError(f"split threshold {threshold!r} has no finite successor")
    return above


def _native_name(feature: str) -> str:
    return NATIVE_FUNCTION_PREFIX + feature


def _rewrite_thresholds(dump: dict[str, Any]) -> None:
    for tree in dump["tree_info"]:
        stack: list[dict[str, Any]] = [tree["tree_structure"]]
        while stack:
            node = stack.pop()
            if "split_feature" not in node:
                continue
            threshold = float(node["threshold"])
            if abs(threshold) >= _DUMP_CLAMP:
                raise VespaExportError(
                    f"split threshold {threshold!r} stands for a value that is not finite or "
                    "that the model dump cannot hold"
                )
            node["threshold"] = native_threshold(threshold)
            stack.append(node["left_child"])
            stack.append(node["right_child"])


def export_native_model(model: TrainedModel) -> tuple[str, bytes]:
    """``(native model key, JSON bytes)`` of ``model``; deterministic, the model is not changed.

    The key is ``schemas.native_model_key(model.model_text())``; deploy the bytes as
    ``<key>.json``. Raises :class:`VespaExportError` for a model that cannot be evaluated with
    equal scores.
    """
    if model.spec_hash != feature_spec_hash() or tuple(model.feature_names) != feature_names():
        raise VespaExportError(
            "the model was trained against another FEATURE_SPEC (its hash or feature names/order "
            "differ from the running one); retrain it"
        )
    if _LINEAR_TREE.search(model.model_text()) is not None:
        raise VespaExportError(
            "the model has linear trees (linear_tree): its leaves are regressions, the server "
            "sums leaf values"
        )
    with tempfile.TemporaryDirectory(prefix="robosearch-native-") as directory:
        out = Path(directory) / "model.json"
        export_vespa_json(model, out, name_map=_native_name, strict=True)
        dump: dict[str, Any] = json.loads(out.read_bytes())
    if dump.get("average_output"):
        raise VespaExportError("the model averages its trees (average_output); the server sums")
    objective = str(dump.get("objective", "")).split(" ", 1)[0]
    if objective not in _OBJECTIVES:
        raise VespaExportError(
            f"objective {objective!r} is not verified for native evaluation {_OBJECTIVES}"
        )
    _rewrite_thresholds(dump)
    data = json.dumps(dump, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return native_model_key(model.model_text()), data
