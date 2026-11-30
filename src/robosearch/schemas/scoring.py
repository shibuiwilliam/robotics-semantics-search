"""Training-serving consistency across index backends and native model naming (ADR-0014).

Lexical recall scores are backend-specific (tokenizer statistics, field-length encoding), and
several LTR features are computed from them (``bm25_*``, ``rrf_rank_score``,
``channel_hit_count``). A model is therefore bound to the lexical scorer its training data came
from; :func:`model_may_score` is the single rule, and its default answer is "no".

The native-scoring names are shared by the L5 exporter (``ltr/``) and the L2 application
renderer (``index/``), which must not import each other.
"""

from __future__ import annotations

import hashlib
from typing import Final

LEXICAL_SCORER_TANTIVY: Final[str] = "tantivy-bm25-v1"
"""``LocalIndexBackend``. Every model trained before Phase 5 was trained on this scorer."""

LEXICAL_SCORER_VESPA: Final[str] = "vespa-tensor-bm25-v1"
"""``VespaIndexBackend`` (BM25 over term-frequency tensors with per-index statistics)."""

NATIVE_FUNCTION_PREFIX: Final[str] = "ltr_"
"""Vespa rank-profile function of LTR feature ``f``: ``ltr_f`` (the exported model's feature
names)."""

NATIVE_INPUT_PREFIX: Final[str] = "x_"
"""Vespa query tensor of LTR feature ``f``: ``query(x_f)``, mapped over candidate documents."""

NATIVE_MODEL_KEY_PATTERN: Final[str] = r"^m_[0-9a-f]{12}$"


def native_model_key(model_text: str) -> str:
    """Deployment key of a LightGBM model: ``m_`` + 12 hex of sha256 of its text form.

    The 12 hex digits equal those of the serving ``model_version``.
    """
    if not model_text:
        raise ValueError("model_text must be non-empty")
    return "m_" + hashlib.sha256(model_text.encode("utf-8")).hexdigest()[:12]


def model_may_score(*, model_scorer_id: str | None, backend_scorer_id: str | None) -> bool:
    """Whether a trained model may rank the candidates of a backend.

    ``model_scorer_id``: the lexical scorer of the model's training data; ``None`` means a model
    recorded before Phase 5, which is :data:`LEXICAL_SCORER_TANTIVY`. ``backend_scorer_id``:
    what the serving backend declares; ``None`` (undeclared) is refused. A refused model is not
    an error: the profile serves the RRF order.
    """
    if backend_scorer_id is None:
        return False
    trained_on = LEXICAL_SCORER_TANTIVY if model_scorer_id is None else model_scorer_id
    return trained_on == backend_scorer_id
