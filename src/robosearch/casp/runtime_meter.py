"""The budget meter of a CaSP run (ADR-0024 D-5): limits come from the immutable ``Budget`` only.

:class:`BudgetMeter` is the object the SDK charges (it satisfies :class:`robosearch.casp.sdk.Meter`)
and the object the interpreter calls before every primitive (:meth:`BudgetMeter.on_primitive_call`,
the ``Hooks.on_primitive_call`` of ``casp/lang``). It counts

* wall seconds against an injected monotonic clock (the deadline is ``start + budget.wall_sec``;
  one meter covers a whole task, repair rounds included);
* primitive calls per cost class (``free``, ``cheap``, ``moderate``, ``expensive``): the call that
  would exceed a class limit is refused BEFORE it runs, so no call starts past a limit;
* rows materialised, interpreter steps (reported after each cell), output rows and bytes, the
  generation attempts and generated tokens of the generator.

Every ``charge_*`` raises ``lang.BudgetExceeded(kind)`` when a limit is exceeded. Row charges
arrive after the work of a primitive, so the overshoot of the whole run is at most one primitive
call. A ``STOP`` signal (an injected callable, ``RunDirectory.stop_requested`` in a real run) is
read before every primitive call and raises ``BudgetExceeded("stop_file")``; a STOP created during
a primitive takes effect when it returns (the next call sees it).

A meter that was aborted (the deadline watcher abandoned a primitive) refuses every further charge,
so a late worker thread cannot spend or count anything.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Final

from robosearch.casp.lang import BudgetExceeded
from robosearch.schemas import COST_CLASSES, Budget, CallLimits

__all__ = ["STOP_KIND", "BudgetMeter"]

STOP_KIND: Final[str] = "stop_file"
"""The ``BudgetExceeded`` kind that means "stopped" (not "budget_exhausted")."""


class BudgetMeter:
    """Counts the resources of one task against a :class:`~robosearch.schemas.Budget`."""

    def __init__(
        self,
        budget: Budget,
        *,
        clock: Callable[[], float] = time.monotonic,
        stop_requested: Callable[[], bool] | None = None,
    ) -> None:
        self._budget = budget
        self._clock = clock
        self._stop_requested = stop_requested
        self._started = clock()
        self._calls: dict[str, int] = {name: 0 for name in COST_CLASSES}
        self._rows = 0
        self._steps = 0
        self._output_rows = 0
        self._output_bytes = 0
        self._attempts = 0
        self._tokens = 0
        self._primitive_calls = 0
        self._by_name: dict[str, int] = {}
        self._aborted: str | None = None

    # ------------------------------------------------------------------ identity and clock
    @property
    def budget(self) -> Budget:
        """The immutable limits (the only source of every limit)."""
        return self._budget

    @property
    def clock(self) -> Callable[[], float]:
        return self._clock

    @property
    def started_at(self) -> float:
        return self._started

    @property
    def deadline(self) -> float:
        """The monotonic time at which the wall budget is spent."""
        return self._started + self._budget.wall_sec

    def elapsed(self) -> float:
        return max(0.0, self._clock() - self._started)

    # ------------------------------------------------------------------ counters (read-only)
    @property
    def total_calls(self) -> int:
        """Charges of the SDK so far (all classes)."""
        return sum(self._calls.values())

    @property
    def primitive_calls(self) -> int:
        """Primitive calls the interpreter started (the hook count)."""
        return self._primitive_calls

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def output_rows(self) -> int:
        return self._output_rows

    @property
    def output_bytes(self) -> int:
        return self._output_bytes

    @property
    def aborted(self) -> str | None:
        return self._aborted

    def calls_by_class(self) -> dict[str, int]:
        return dict(self._calls)

    def calls_by_name(self) -> dict[str, int]:
        return dict(self._by_name)

    # ------------------------------------------------------------------ lifecycle
    def abort(self, kind: str) -> None:
        """Refuse every further charge (the deadline watcher abandoned a primitive)."""
        if self._aborted is None:
            self._aborted = kind

    def _refuse_if_aborted(self) -> None:
        if self._aborted is not None:
            raise BudgetExceeded(self._aborted, "the run has already ended")

    # ------------------------------------------------------------------ the sdk Meter protocol
    def check_deadline(self) -> None:
        self._refuse_if_aborted()
        if self._clock() > self.deadline:
            raise BudgetExceeded(
                "wall_sec", f"the wall budget of {self._budget.wall_sec:g} s is spent"
            )

    def charge_call(self, cost_class: str) -> None:
        self._refuse_if_aborted()
        if cost_class not in self._calls:
            raise ValueError(f"unknown cost class {cost_class!r}")
        limit = getattr(self._budget.calls, cost_class)
        assert isinstance(limit, int)
        if self._calls[cost_class] >= limit:
            raise BudgetExceeded(
                "calls", f"the budget of {limit} {cost_class} primitive calls is spent"
            )
        self._calls[cost_class] += 1

    def charge_rows(self, n: int) -> None:
        self._refuse_if_aborted()
        if n < 0:
            raise ValueError("rows must be non-negative")
        self._rows += n
        if self._rows > self._budget.rows:
            raise BudgetExceeded(
                "rows", f"{self._rows} rows materialised; the budget is {self._budget.rows}"
            )

    # ------------------------------------------------------------------ the interpreter hook
    def check_stop(self) -> None:
        """Raise ``BudgetExceeded("stop_file")`` when a STOP was requested."""
        if self._stop_requested is not None and self._stop_requested():
            raise BudgetExceeded(STOP_KIND, "a STOP was requested for this run")

    def on_primitive_call(self, name: str) -> None:
        """``Hooks.on_primitive_call``: STOP and deadline are read before the primitive starts."""
        self._refuse_if_aborted()
        self.check_stop()
        self.check_deadline()
        self._primitive_calls += 1
        self._by_name[name] = self._by_name.get(name, 0) + 1

    # ------------------------------------------------------------------ steps, output, generation
    def note_steps(self, steps: int) -> None:
        """Add the steps a finished cell used (the interpreter enforces the per-run limit)."""
        self._steps += max(0, steps)

    def steps_left(self) -> int:
        return max(0, self._budget.steps - self._steps)

    def output_limits(self) -> tuple[int, int]:
        """``(rows, bytes)`` a result may hold."""
        return self._budget.output_rows, self._budget.output_bytes

    def note_output(self, rows: int, size_bytes: int) -> None:
        """Account the emitted result; more than the limits raises ``BudgetExceeded``."""
        self._output_rows = rows
        self._output_bytes = size_bytes
        if rows > self._budget.output_rows:
            raise BudgetExceeded("output_rows", f"{rows} output rows; the limit is this budget's")
        if size_bytes > self._budget.output_bytes:
            raise BudgetExceeded("output_bytes", f"{size_bytes} output bytes exceed the limit")

    def charge_generation(self, *, tokens: int) -> None:
        """One generator attempt that produced ``tokens`` tokens."""
        self._attempts += 1
        self._tokens += max(0, tokens)
        if self._attempts > self._budget.generation_attempts:
            raise BudgetExceeded(
                "generation_attempts",
                f"the budget of {self._budget.generation_attempts} generations is spent",
            )
        if self._tokens > self._budget.generated_tokens:
            raise BudgetExceeded(
                "generated_tokens",
                f"{self._tokens} generated tokens; the budget is {self._budget.generated_tokens}",
            )

    # ------------------------------------------------------------------ remaining
    def remaining(self) -> Budget:
        """A read-only snapshot of what is left (zeros allowed; not exposed as a primitive)."""
        b = self._budget
        calls = CallLimits(
            free=max(0, b.calls.free - self._calls["free"]),
            cheap=max(0, b.calls.cheap - self._calls["cheap"]),
            moderate=max(0, b.calls.moderate - self._calls["moderate"]),
            expensive=max(0, b.calls.expensive - self._calls["expensive"]),
        )
        return Budget(
            wall_sec=round(max(0.0, self.deadline - self._clock()), 6),
            steps=max(0, b.steps - self._steps),
            calls=calls,
            rows=max(0, b.rows - self._rows),
            output_rows=b.output_rows,
            output_bytes=b.output_bytes,
            generation_attempts=max(0, b.generation_attempts - self._attempts),
            generated_tokens=max(0, b.generated_tokens - self._tokens),
        )

    def usage(self) -> dict[str, int | float]:
        """What the task consumed so far (the ``costs.jsonl`` record; no secrets, no paths)."""
        return {
            "wall_sec": round(self.elapsed(), 6),
            "steps": self._steps,
            "primitive_calls": self._primitive_calls,
            "calls_free": self._calls["free"],
            "calls_cheap": self._calls["cheap"],
            "calls_moderate": self._calls["moderate"],
            "calls_expensive": self._calls["expensive"],
            "rows": self._rows,
            "output_rows": self._output_rows,
            "output_bytes": self._output_bytes,
            "generation_attempts": self._attempts,
            "generated_tokens": self._tokens,
        }
