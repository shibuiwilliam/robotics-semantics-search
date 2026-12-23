"""Guards the mutation testing of the validator and the interpreter.

The full run (``mutation_runner.py``: every mutant must be killed by the suite) takes about a
minute, so it is opt-in: ``CASP_RUN_MUTANTS=1 pytest tests/unit/casp/lang/test_mutants.py``. The
cheap checks below always run: each snippet occurs exactly once (a mutant cannot rot), there are at
least fifteen mutants, they cover both modules, and the aliasing machinery of ``conftest.py`` is
exercised by the control run of one mutant.
"""

from __future__ import annotations

import os

import pytest

from tests.unit.casp.lang.mutants import MUTANTS
from tests.unit.casp.lang.mutation_runner import occurrences, run_mutant

pytestmark = pytest.mark.unit


def test_there_are_at_least_fifteen_mutants_over_the_validator_and_the_interpreter() -> None:
    assert len(MUTANTS) >= 15
    assert len({m.mutant_id for m in MUTANTS}) == len(MUTANTS)
    assert {m.module for m in MUTANTS} >= {"validator.py", "interpreter.py"}


@pytest.mark.parametrize("mutant", MUTANTS, ids=[m.mutant_id for m in MUTANTS])
def test_each_mutant_snippet_occurs_exactly_once_and_changes_the_source(mutant: object) -> None:
    from tests.unit.casp.lang.mutants import Mutant

    assert isinstance(mutant, Mutant)
    assert occurrences(mutant) == 1, mutant.mutant_id
    assert mutant.old != mutant.new


@pytest.mark.skipif(not os.environ.get("CASP_RUN_MUTANTS"), reason="opt-in: CASP_RUN_MUTANTS=1")
def test_every_mutant_is_killed() -> None:
    assert run_mutant(None).killed, "the control run (no mutation) must pass"
    survivors = [m.mutant_id for m in MUTANTS if not run_mutant(m).killed]
    assert not survivors, survivors
