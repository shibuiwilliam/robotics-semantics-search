"""Which models a serving backend may use (ADR-0014; the rule is ``schemas.model_may_score``).

Lexical features depend on the backend's scorer, so a model may rank only the candidates of a
backend whose scorer produced its training data.
"""

from __future__ import annotations

from robosearch.schemas import LEXICAL_SCORER_TANTIVY, model_may_score

__all__ = ["recorded_scorer_id", "scorer_refusal"]


def recorded_scorer_id(model: object) -> str | None:
    """The lexical scorer ``model`` records (attribute ``lexical_scorer_id``); ``None``: none.

    No model records one today (neither ``TrainedModel`` nor its sidecar has the field), which
    ``model_may_score`` reads as tantivy. A record that is not a string is returned as ``""``,
    which no backend declares: such a model is refused, never taken for an unrecorded one.
    """
    value: object = getattr(model, "lexical_scorer_id", None)
    if value is None:
        return None
    return value if isinstance(value, str) else ""


def scorer_refusal(model: object, backend_scorer_id: str | None) -> str | None:
    """Why ``model`` may not rank this backend's candidates; ``None`` when it may."""
    recorded = recorded_scorer_id(model)
    if model_may_score(model_scorer_id=recorded, backend_scorer_id=backend_scorer_id):
        return None
    trained_on = LEXICAL_SCORER_TANTIVY if recorded is None else recorded
    declared = (
        "the backend declares no lexical scorer"
        if backend_scorer_id is None
        else f"the backend declares {backend_scorer_id!r}"
    )
    return f"trained on lexical scorer {trained_on!r}, {declared}"
