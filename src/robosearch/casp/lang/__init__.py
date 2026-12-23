"""PolicyPy validator and interpreter (P8-L1, P8-L2). Self-contained: see contract C16.

Imports only the standard library modules ``__future__``, ``ast``, ``collections.abc``,
``dataclasses``, ``enum``, ``math`` and ``typing`` and this package: everything the language needs
from the outside (primitives, handle types, clock, hooks, limits) is injected as plain Python.
"""

from __future__ import annotations

from .digest import canonical_value_bytes
from .errors import (
    BUDGET_KINDS,
    VALIDATION_CODES,
    BudgetExceeded,
    PolicyRuntimeError,
    PolicyValidationError,
    PrimitiveFailure,
    ValidationIssue,
)
from .interpreter import Interpreter
from .limits import Hooks, RunLimits, RunStats, ValidatorLimits
from .scrub import scrub_text
from .sha256 import sha256_hex
from .validator import FunctionInfo, ValidatedModule, validate

__all__ = [
    "BUDGET_KINDS",
    "VALIDATION_CODES",
    "BudgetExceeded",
    "FunctionInfo",
    "Hooks",
    "Interpreter",
    "PolicyRuntimeError",
    "PolicyValidationError",
    "PrimitiveFailure",
    "RunLimits",
    "RunStats",
    "ValidatedModule",
    "ValidationIssue",
    "ValidatorLimits",
    "canonical_value_bytes",
    "scrub_text",
    "sha256_hex",
    "validate",
]
