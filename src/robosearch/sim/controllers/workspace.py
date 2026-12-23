"""Workspace boxes and plan-check tolerances of ER-planned rollouts (ADR-0023 A-22).

``configs/sim/er_plan/workspace.yaml`` holds, per robot, a conservative axis-aligned box on the
world xy plane that every plan point must lie in, and the tolerances of the plan stage's blocking
checks (surface band, static-path margin, IK tolerance). The ``er_planned`` controller validates
its plan against the box before the first step; ``sim.reach`` and the plan stage read the same
numbers, so no check carries a literal. The file sits outside ``configs/sim/controllers`` on
purpose: every controller YAML is hashed into ``controller_configs_sha256``, so adding a section
there would change the identity of every existing corpus.

Units SI; frame world.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from robosearch.sim.robot_descriptor import repo_root

__all__ = [
    "WORKSPACE_PATH",
    "RobotWorkspace",
    "WorkspaceLibrary",
    "load_workspace_library",
    "robot_workspace",
]

WORKSPACE_PATH: Final[Path] = repo_root() / "configs" / "sim" / "er_plan" / "workspace.yaml"

_Range = tuple[FiniteFloat, FiniteFloat]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RobotWorkspace(_Frozen):
    """One robot's xy box (inclusive bounds, world frame)."""

    x_m: _Range
    y_m: _Range

    @model_validator(mode="after")
    def _ordered(self) -> RobotWorkspace:
        if not (self.x_m[0] < self.x_m[1] and self.y_m[0] < self.y_m[1]):
            raise ValueError("workspace ranges must satisfy low < high")
        return self

    def contains(self, x_m: float, y_m: float) -> bool:
        """Whether ``(x_m, y_m)`` is inside the box (a non-finite point is never inside)."""
        return bool(self.x_m[0] <= x_m <= self.x_m[1] and self.y_m[0] <= y_m <= self.y_m[1])


class WorkspaceLibrary(_Frozen):
    """``configs/sim/er_plan/workspace.yaml``."""

    version: Literal[1]
    surface_band_m: FiniteFloat = Field(gt=0.0)
    path_margin_m: FiniteFloat = Field(ge=0.0)
    ik_tolerance_m: FiniteFloat = Field(gt=0.0)
    robots: dict[str, RobotWorkspace]


@cache
def _load(path: str) -> WorkspaceLibrary:
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return WorkspaceLibrary.model_validate(raw)


def load_workspace_library(path: Path | None = None) -> WorkspaceLibrary:
    """Validated ``workspace.yaml`` (default :data:`WORKSPACE_PATH`; memoized per path)."""
    return _load(str(WORKSPACE_PATH if path is None else path))


def robot_workspace(robot_model: str, path: Path | None = None) -> RobotWorkspace:
    """The xy box of ``robot_model`` (``KeyError`` naming the known robots if absent)."""
    library = load_workspace_library(path)
    try:
        return library.robots[robot_model]
    except KeyError:
        raise KeyError(
            f"workspace.yaml has no box for {robot_model!r}; known: {sorted(library.robots)}"
        ) from None
