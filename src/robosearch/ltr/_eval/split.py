"""The evaluated split of a harness run (task P3-18, decisions D-030).

``test`` is the default and the ONLY split a G3 verdict may be computed on. ``val`` evaluates the
Tier 1 validation fold (the episode fold before the test fold, ``ltr/_labels/tier1_splits``) with
the same pool, NMS, MMR and metrics, so that a sweep (``mmr_lambda``, model settings) can be
decided on validation data without ever reading the test fold or the Tier 2 judgments. Tier 2 is a
held-out TEST set: a ``val`` run neither loads it nor accepts it, and computes no verdict.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final, Literal

__all__ = [
    "G3_NOT_APPLICABLE_VAL",
    "SPLITS",
    "EvalSplit",
    "SplitError",
    "check_split_inputs",
    "not_applicable_decisions",
    "tier2_enabled",
]

EvalSplit = Literal["test", "val"]
SPLITS: Final[tuple[EvalSplit, ...]] = ("test", "val")
G3_NOT_APPLICABLE_VAL: Final[str] = "not_applicable_val_split"
_VAL_REASON: Final[str] = (
    "val split: the G3 verdict is computed on the test split only (ADR-0009, D-030)"
)
_TIER2_WHY: Final[str] = (
    "Tier 2 is a held-out TEST set (CLAUDE.md 4.6): a val run is used to choose settings, so it "
    "must never read the Tier 2 queries or judgments"
)


class SplitError(ValueError):
    """The requested split and the inputs of a run contradict each other."""


def tier2_enabled(split: str, no_tier2: bool) -> bool:
    """Whether the Tier 2 data is loaded: never for ``val`` (implied ``--no-tier2``)."""
    if split not in SPLITS:
        raise SplitError(f"unknown split {split!r}; expected one of {list(SPLITS)}")
    return split == "test" and not no_tier2


def check_split_inputs(split: str, tier2_present: bool) -> None:
    """Refuse a ``val`` run that carries Tier 2 data (queries or judgments)."""
    if split not in SPLITS:
        raise SplitError(f"unknown split {split!r}; expected one of {list(SPLITS)}")
    if split == "val" and tier2_present:
        raise SplitError(f"a val run cannot include Tier 2: {_TIER2_WHY}")


def not_applicable_decisions(profile_names: Sequence[str]) -> dict[str, Any]:
    """The ``decisions`` section of a ``val`` report: no verdict, only the marker."""
    out: dict[str, Any] = {
        name: {
            "t1_strict": None,
            "t2_positive": None,
            "t2_strong": None,
            "rule_relearning": None,
            "verdict": G3_NOT_APPLICABLE_VAL,
            "reasons": [_VAL_REASON],
        }
        for name in profile_names
    }
    out["g3"] = G3_NOT_APPLICABLE_VAL
    return out
