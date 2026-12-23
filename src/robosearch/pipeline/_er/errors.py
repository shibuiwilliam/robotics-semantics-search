"""Errors of the ER-Sim-Bench ground truth (messages carry ids and reason codes, never paths)."""

from __future__ import annotations

__all__ = ["ConfigMismatchError", "GroundTruthError", "GtUnavailableError"]


class GroundTruthError(RuntimeError):
    """The ground truth of an episode cannot be computed (broken or inconsistent lake data)."""


class GtUnavailableError(GroundTruthError):
    """A quantity is undefined for this episode (no camera, no annotation, no cut window, ...).

    ``reason`` is a stable machine-readable code (``no_rendered_camera``, ``no_annotation``,
    ``no_phase_window``, ``unknown_task_type``, ...); the caller counts it and moves on.
    """

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}" if detail else reason)


class ConfigMismatchError(GroundTruthError):
    """The stored config hashes differ from the current files (``gt_config_mismatch``).

    The goal thresholds are read from the current YAML files; when the simulator used other ones
    the computation must refuse rather than score against the wrong goal (ADR-0023 D-3).
    """

    reason = "gt_config_mismatch"
