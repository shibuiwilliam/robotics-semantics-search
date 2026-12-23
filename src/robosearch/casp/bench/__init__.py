"""CaSP-Bench: the strict task loader, the scorers T1 to T8, the gold reader, the accounting, the
score report and the system drivers B1, B4 and P (task P8-B3a; ADR-0024 D-9, D-13).

* ``tasks``: the frozen task files, loaded fail-closed into ``TaskRecord`` plus the scorer options;
* ``answers``, ``scorers``: pure functions from an answer and a gold object to a verdict (no file
  access, no embedded gold);
* ``gold``: the run-time reader of a gold directory the caller names;
* ``accounting``, ``scoring``: calls, tokens shown and seconds per task; the per-task table and the
  summary of a run, with deterministic digests;
* ``b1``, ``b4``, ``drivers``: the baseline systems and the shared per-task harness that
  ``cli_casp`` plugs into ``SYSTEM_PREPARE`` and ``SYSTEM_DRIVERS``.

Imports nothing from ``ltr``, ``pipeline``, ``sim``, ``api``, ``agentic``, an index or a provider
implementation (contracts C14 and C15); the generator, the orchestrator and the reranker are
injected by ``cli_casp``.
"""
