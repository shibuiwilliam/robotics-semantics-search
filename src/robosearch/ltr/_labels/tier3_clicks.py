"""Click model of the simulated user (ADR-0008 D-9). Shared by E-B26 and the P4-08 simulator.

``P(examined | r) = r^-eta_true``; attractiveness ``a(g) = 0.05 + 0.90 (2^g - 1) / 15`` with ``g``
the GROUND-TRUTH grade of the item for the query (never a feature value). Click iff examined and
``Bernoulli(a(g))``. A click gives a play of at least ``min_play_sec`` with probability 0.9 (else a
shorter play), a bookmark with probability 0.3 if ``g >= 3``, an export with probability 0.2 if
``g == 4`` and 0.05 if ``g == 3``.

Every call consumes the same number of uniforms whatever the outcomes, so runs that differ only in
``eta_true`` use common random numbers. Training never reads ``eta_true``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._labels.tier3_config import GradeMapConfig
from robosearch.ltr._labels.tier3_weights import examination_propensity

__all__ = ["ClickModel", "SimulatedActions", "action_grades", "simulate_actions"]

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]
Bool = NDArray[np.bool_]

_N_DRAWS = 5  # examine, attract, long play, bookmark, export


@dataclass(frozen=True, slots=True)
class ClickModel:
    """Constants of ADR-0008 D-9 (defaults are the ADR's values)."""

    eta_true: float = 1.0
    attract_base: float = 0.05
    attract_span: float = 0.90
    p_long_play: float = 0.9
    bookmark_min_grade: int = 3
    p_bookmark: float = 0.3
    p_export_grade4: float = 0.2
    p_export_grade3: float = 0.05

    def attractiveness(self, true_grades: I64) -> F64:
        """``a(g)``: probability that an EXAMINED item of ground-truth grade ``g`` is clicked."""
        g = np.asarray(true_grades)
        if g.size and (int(g.min()) < 0 or int(g.max()) > 4):
            raise ValueError("ground-truth grades must be in 0..4")
        return self.attract_base + self.attract_span * (np.exp2(g.astype(np.float64)) - 1.0) / 15.0


@dataclass(frozen=True, slots=True, eq=False)
class SimulatedActions:
    """Outcome per displayed item (arrays share the shape of the input grades)."""

    examined: Bool
    clicked: Bool
    long_play: Bool
    """Clicked and watched at least ``min_play_sec``; ``clicked & ~long_play`` is a short play."""
    bookmarked: Bool
    exported: Bool


def simulate_actions(
    true_grades: I64, ranks: I64, rng: np.random.Generator, model: ClickModel | None = None
) -> SimulatedActions:
    """Actions of one simulated user on items of ``true_grades`` shown at 1-based ``ranks``."""
    m = model or ClickModel()
    g = np.asarray(true_grades, dtype=np.int64)
    r = np.asarray(ranks)
    if g.shape != r.shape:
        raise ValueError("true_grades and ranks must have the same shape")
    u = rng.random((_N_DRAWS, *g.shape))
    examined = u[0] < examination_propensity(r, m.eta_true)
    clicked = examined & (u[1] < m.attractiveness(g))
    long_play = clicked & (u[2] < m.p_long_play)
    bookmarked = clicked & (g >= m.bookmark_min_grade) & (u[3] < m.p_bookmark)
    p_export = np.where(g == 4, m.p_export_grade4, np.where(g == 3, m.p_export_grade3, 0.0))
    exported = clicked & (u[4] < p_export)
    return SimulatedActions(examined, clicked, long_play, bookmarked, exported)


def action_grades(actions: SimulatedActions, grades: GradeMapConfig) -> I64:
    """ADR-0008 D-3 label of every displayed item: the MAXIMUM grade of its actions."""
    out = np.full(actions.clicked.shape, grades.no_action, dtype=np.int64)
    for mask, grade in (
        (actions.long_play, grades.play),
        (actions.bookmarked, grades.bookmark),
        (actions.exported, grades.export),
    ):
        out = np.where(mask, np.maximum(out, grade), out)
    return out
