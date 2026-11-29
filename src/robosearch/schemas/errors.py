"""Shared exception types (L1, so every layer can raise/catch them without cross-imports)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def _rebuild_structured_output_error(
    message: str, attempts: int, last_raw_output: str | None, validation_errors: tuple[str, ...]
) -> StructuredOutputError:
    return StructuredOutputError(
        message,
        attempts=attempts,
        last_raw_output=last_raw_output,
        validation_errors=validation_errors,
    )


class ProviderError(RuntimeError):
    """Base class of all provider failures."""


class ProviderUnavailableError(ProviderError):
    """The backing model/service cannot be used (weights absent, server down, API not allowed)."""


class ApiNotAllowedError(ProviderUnavailableError):
    """An API-tier call was refused because the task is not on the CLAUDE.md 2.2 allowlist."""


class BudgetExceededError(ProviderError):
    """An API-tier call would exceed the configured budget."""


class StructuredOutputError(ProviderError):
    """``StructuredLLM.generate_json`` could not produce schema-valid output after all retries.

    Carries the diagnostics needed by the caller (e.g. the router, which then falls back to its
    safe default plan, CLAUDE.md section 3.2 step 1).
    """

    def __init__(
        self,
        message: str,
        *,
        attempts: int,
        last_raw_output: str | None = None,
        validation_errors: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.message: str = message
        self.attempts: int = attempts
        self.last_raw_output: str | None = last_raw_output
        self.validation_errors: tuple[str, ...] = tuple(validation_errors)

    def __reduce__(self) -> tuple[Any, ...]:
        # Keyword-only constructor arguments would break the default Exception pickling.
        return (
            _rebuild_structured_output_error,
            (self.message, self.attempts, self.last_raw_output, self.validation_errors),
        )


class FeedbackWriteError(RuntimeError):
    """Feedback events could not be made durable; nothing of the batch is acknowledged.

    Raised by ``FeedbackSink.record_events`` (ADR-0013 D-4: the API answers 503). The message
    holds no absolute path and no secret (invariant 14).
    """


class ManifestMismatchError(ValueError):
    """Raised when two index manifests describe incompatible embedding spaces or schemas."""

    def __init__(self, differences: list[str]) -> None:
        self.differences: list[str] = differences
        super().__init__("index manifest mismatch: " + "; ".join(differences))

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (list(self.differences),))
