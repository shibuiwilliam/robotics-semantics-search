"""Spawn target of an attempt: a trampoline that keeps ``mujoco`` out of the parent process.

``multiprocessing`` pickles the target by reference, which imports its module in the parent. The
real worker imports ``mujoco`` (through ``sim.import_mujoco``), so the parent, the agent loop
process (ADR-0023 A-18 rule 1), must never import it: this module imports only the standard library
and runs the worker by a late import inside the child.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

__all__ = ["attempt_entry"]


def attempt_entry(payload: Any, send: Callable[[object], None]) -> None:
    """Run ``robosearch.sim._attempt.worker.run_worker(payload, send)`` in the child process."""
    worker = importlib.import_module("robosearch.sim._attempt.worker")
    worker.run_worker(payload, send)
