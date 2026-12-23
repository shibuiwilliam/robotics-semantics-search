"""Classification of a model-call failure in the agent loop (ADR-0023 A-37).

``agentic`` must not import ``providers.gemini_robotics`` (contract C13), so the rule of
``gemini_robotics.run_must_stop`` is restated here over the attributes every provider error carries:

* ``ProviderUnavailableError`` (ledger down, key missing, api tier not allowed, model retired, a
  rate limit or a transient failure after the provider's own retries), an exceeded budget, an error
  with ``stops_run`` true and any error without an ``error_class`` (an unknown failure) **stop the
  run**: exit 6, ``provider_unavailable``, resumable, nothing excluded and no turn recorded;
* every other ``ProviderError`` that has an ``error_class`` (an incomplete response, a blocked
  response, a paid transient failure, an invalid request, an invalid output) is a **failed turn**:
  the loop answers it like an invalid call, the turn counts, the journal keeps it so that a resume
  does not ask the same question again.

The provider adapter returns such a turn itself (``ERAgentTurn.invalid_reason`` starting with
:data:`PROVIDER_ERROR_PREFIX`); the loop also catches the exception form should one escape.
"""

from __future__ import annotations

from typing import Final

from robosearch.schemas.er import ERErrorClass
from robosearch.schemas.errors import (
    BudgetExceededError,
    ProviderError,
    ProviderUnavailableError,
    StructuredOutputError,
)

__all__ = [
    "PROVIDER_ERROR_PREFIX",
    "failed_turn_reason",
    "is_failed_turn_error",
    "parse_provider_error_class",
    "provider_error_class",
    "stops_run",
]

PROVIDER_ERROR_PREFIX: Final[str] = "provider_error: "
"""``ERAgentTurn.invalid_reason`` of a provider failure that became a failed turn."""


def provider_error_class(exc: BaseException) -> ERErrorClass | None:
    """The ``error_class`` an error carries (``None``: unclassified, so run-stopping)."""
    value: object = getattr(exc, "error_class", None)
    if isinstance(value, ERErrorClass):
        return value
    if isinstance(exc, StructuredOutputError):
        return ERErrorClass.invalid_output
    return None


def stops_run(exc: ProviderError) -> bool:
    """True when the run must stop (see the module docstring); false for a failed turn."""
    if isinstance(exc, (ProviderUnavailableError, BudgetExceededError)):
        return True
    if getattr(exc, "stops_run", False) is True:
        return True
    return provider_error_class(exc) is None


def is_failed_turn_error(exc: BaseException) -> bool:
    """True for a provider error that becomes a failed turn instead of stopping the run."""
    return isinstance(exc, ProviderError) and not stops_run(exc)


def failed_turn_reason(exc: BaseException) -> str:
    """The ``invalid_reason`` of the failed turn made from ``exc``."""
    cls = provider_error_class(exc) or ERErrorClass.invalid_output
    return f"{PROVIDER_ERROR_PREFIX}{cls.value}"


def parse_provider_error_class(reason: str | None) -> ERErrorClass | None:
    """The error class named by an ``invalid_reason`` ``provider_error: <class>``, else ``None``.

    An unknown class after the prefix is read as ``invalid_output`` (the turn is still a failed
    provider turn, never a silent success).
    """
    if reason is None or not reason.startswith(PROVIDER_ERROR_PREFIX):
        return None
    word = reason[len(PROVIDER_ERROR_PREFIX) :].split(maxsplit=1)
    token = word[0].rstrip(":;,.") if word else ""
    try:
        return ERErrorClass(token)
    except ValueError:
        return ERErrorClass.invalid_output
