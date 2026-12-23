"""Limits and hooks injected into the validator and the interpreter (nothing is read here)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class ValidatorLimits:
    """Static limits: the byte cap is checked BEFORE ``ast.parse``."""

    max_source_bytes: int = 32_768
    max_nodes: int = 20_000
    max_depth: int = 64
    max_functions: int = 32
    max_errors: int = 25


@dataclass(frozen=True)
class RunLimits:
    """Run-time limits. ``max_int_abs`` bounds every integer result; every builtin that touches
    ``n`` elements is charged ``n`` (or more) steps before the work is done."""

    max_steps: int = 2_000_000
    wall_sec: float = 30.0
    max_call_depth: int = 12
    max_eval_depth: int = 160
    max_container_len: int = 200_000
    max_string_len: int = 1_000_000
    max_range_len: int = 200_000
    max_int_abs: int = 2**63
    max_nesting: int = 24
    deadline_check_every: int = 256


@dataclass(frozen=True)
class Hooks:
    """Optional callbacks of the host.

    ``on_primitive_call(name)`` runs before every primitive call (after the deadline check): the
    runtime charges call classes there and raises ``BudgetExceeded`` (``calls``, ``stop_file``...).
    ``read_attribute(value, name)`` reads an allow-listed attribute of a handle (the interpreter
    never uses ``getattr``); without it a ``Mapping`` handle is read with ``value[name]``.
    """

    on_primitive_call: Callable[[str], None] | None = None
    read_attribute: Callable[[object, str], object] | None = None


@dataclass(frozen=True)
class RunStats:
    """What the last run consumed (for the runtime's accounting and the tests)."""

    steps: int
    primitive_calls: int
    max_eval_depth: int
