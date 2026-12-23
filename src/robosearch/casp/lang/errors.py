"""Structured errors of the PolicyPy validator and interpreter (ADR-0024 D-2).

The codes are CamelCase strings; the runtime converts them to ``schemas.ValidationErrorInfo``
(this package must not import the schemas, contract C16). A ``PolicyValidationError`` carries every
issue found, ``PolicyRuntimeError`` and ``BudgetExceeded`` carry one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

VALIDATION_CODES: Final[tuple[str, ...]] = (
    "SyntaxError",
    "SourceTooLarge",
    "TooDeep",
    "TooManyNodes",
    "TooManyFunctions",
    "ForbiddenSyntax",
    "ForbiddenOperator",
    "ForbiddenAttribute",
    "ForbiddenName",
    "ForbiddenFormat",
    "BadBinding",
    "UnknownPrimitive",
    "UnknownArgument",
    "AliasedCallee",
    "ComputedCallee",
    "StoreIntoHandle",
    "RecursionRefused",
    "MissingEntry",
    "LiteralTooLarge",
)
"""Every ``code`` a ``PolicyValidationError`` issue can carry."""

BUDGET_KINDS: Final[tuple[str, ...]] = (
    "steps",
    "element_charge",
    "int_magnitude",
    "float_range",
    "range_cap",
    "container_size",
    "call_depth",
    "wall_sec",
)
"""The kinds the interpreter itself raises; the host adds its own (``calls``, ``rows``,
``output_bytes``, ``stop_file``, ...) through the ``on_primitive_call`` hook."""


@dataclass(frozen=True)
class ValidationIssue:
    """One validator finding: ``line`` is 1-based and ``None`` for a source-level error."""

    code: str
    line: int | None
    col: int | None
    message: str
    hint: str | None = None


class PolicyValidationError(Exception):
    """The source was refused; ``errors`` lists every issue found (ordered by position)."""

    def __init__(self, errors: tuple[ValidationIssue, ...]) -> None:
        first = errors[0] if errors else None
        super().__init__(
            f"{first.code}: {first.message}" if first is not None else "policy refused"
        )
        self.errors: tuple[ValidationIssue, ...] = errors


class PolicyRuntimeError(Exception):
    """A structured run-time error of the policy (never a bare Python exception)."""

    def __init__(self, code: str, line: int | None, message: str, hint: str | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.line = line
        self.message = message
        self.hint = hint


class BudgetExceeded(Exception):
    """A budget was exhausted; ``kind`` names it (see ``BUDGET_KINDS`` and the host's own kinds)."""

    def __init__(self, kind: str, message: str = "", line: int | None = None) -> None:
        super().__init__(f"{kind}: {message}" if message else kind)
        self.kind = kind
        self.message = message
        self.line = line


class PrimitiveFailure(Exception):
    """Raised by a primitive for a problem the policy author can act on (bad argument, empty
    vocabulary match ...). The interpreter turns it into a ``PolicyRuntimeError`` with the same
    ``code`` after scrubbing the message; any other exception from a primitive is reported by type
    name only."""

    def __init__(
        self, code: str = "PrimitiveError", message: str = "", hint: str | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
