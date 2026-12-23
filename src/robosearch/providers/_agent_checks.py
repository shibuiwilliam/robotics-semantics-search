"""Pure checks of an agent turn's tool calls (ADR-0023 A-20, A-21).

Shared by the mock (``mock_er.py``) and the Gemini adapter (``gemini_robotics.py``) so neither
imports the other for it. Imports only ``providers.base`` and ``schemas``; no I/O, never raises.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

from pydantic import ValidationError

from robosearch.providers.base import ERToolCall
from robosearch.schemas.er import AGENT_TOOL_ARG_MODELS

__all__ = [
    "NO_TOOL_CALL_REASON",
    "PROVIDER_ERROR_PREFIX",
    "agent_invalid_reason",
    "check_agent_call",
]

NO_TOOL_CALL_REASON = "the model made no tool call"

PROVIDER_ERROR_PREFIX = "provider_error: "
"""Prefix of :attr:`ERAgentTurn.invalid_reason` for a provider failure of one turn that does not
stop the run (incomplete, blocked, paid transient, invalid request, rate limit or transient after
the last attempt): ``f"{PROVIDER_ERROR_PREFIX}{ERErrorClass value}"``, for example
``"provider_error: incomplete"``. The turn has ``text=''`` and no calls. The agent harness parses
this exact format into the trace's ``error_class``; do not change it without the harness."""


def check_agent_call(call: ERToolCall, declared: Collection[str]) -> str | None:
    """Why ``call`` is not a valid call (``None`` when it is): an undeclared or unknown tool, or
    arguments that fail the tool's argument model of :data:`AGENT_TOOL_ARG_MODELS` (validated from
    the canonical JSON, as the trace record does). Never raises."""
    if call.name not in declared:
        return f"unknown tool {call.name!r}; declared: {', '.join(sorted(declared))}"
    model = AGENT_TOOL_ARG_MODELS.get(call.name)
    if model is None:
        return f"tool {call.name!r} has no argument model"
    try:
        model.model_validate_json(call.arguments_json)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {e['msg']}" for e in exc.errors()
        )
        return f"invalid arguments for {call.name}: {details}"[:400]
    return None


def agent_invalid_reason(calls: Sequence[ERToolCall], declared: Collection[str]) -> str | None:
    """The :attr:`ERAgentTurn.invalid_reason` of a turn that made ``calls``: no call at all, or the
    verdict of :func:`check_agent_call` on the first one (later calls are the loop's
    ``ignored: one call per turn`` case and are not judged)."""
    if not calls:
        return NO_TOOL_CALL_REASON
    return check_agent_call(calls[0], declared)
