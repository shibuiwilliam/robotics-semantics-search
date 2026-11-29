"""Exceptions of the promotion gate (ADR-0013). No message carries an absolute path."""

from __future__ import annotations

__all__ = [
    "CandidateError",
    "GateSetError",
    "JudgingIncompleteError",
    "LedgerUnreadableError",
    "LedgerWriteError",
    "PointerConflictError",
    "PointerError",
    "PromotionBusyError",
    "PromotionConfigError",
    "PromotionError",
    "PromotionRefusedError",
    "PromotionUsageError",
]


class PromotionError(RuntimeError):
    """Base class of the promotion gate's failures."""


class PromotionConfigError(PromotionError):
    """``configs/ltr/promotion.yaml`` is missing, invalid or looser than ADR-0013."""


class PromotionUsageError(PromotionError):
    """A command was called with invalid arguments (the CLI's usual usage error)."""


class PromotionRefusedError(PromotionError):
    """A command (init, rollback, share, register) was refused; nothing changed.

    ``reasons`` lists every ground of the refusal.
    """

    def __init__(self, reasons: list[str] | tuple[str, ...] | str) -> None:
        items = (reasons,) if isinstance(reasons, str) else tuple(reasons)
        self.reasons: tuple[str, ...] = items
        super().__init__("; ".join(items))


class PromotionBusyError(PromotionError):
    """Another promotion command holds the promotion lock (one at a time, ADR-0013 D-8)."""


class PointerError(PromotionError):
    """A ``PROMOTED.json`` pointer cannot be built or is invalid."""


class PointerConflictError(PointerError):
    """The pointer on disk differs from the one the command read: the write is refused (D-7)."""


class LedgerUnreadableError(PromotionError):
    """The ledger exists but cannot be read or is inconsistent: fail closed (D-9)."""


class LedgerWriteError(PromotionError):
    """An entry could not be appended durably to the ledger."""


class GateSetError(PromotionError):
    """A gate set cannot be registered, loaded or verified (D-9)."""


class CandidateError(PromotionError):
    """A candidate (or its masked twin or lineage) does not verify (D-6, D-8)."""


class JudgingIncompleteError(PromotionError):
    """The stage-B judging job did not finish: the look stays incomplete (D-8.3, D-9)."""
