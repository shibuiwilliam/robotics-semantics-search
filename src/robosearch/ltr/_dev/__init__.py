"""Development tooling of the second Phase 4 iteration (ADR-0019, task P4-14 WP-2).

Everything here decides nothing by itself: the pure rules of D-5 / D-6 / D-9 (``rules``), the
scoring of the TRAIN or VAL fold over the evaluation stack (``fold``), the refusals (``guards``),
the ledger of val evaluations (``ledger``) and the commands that tie them together
(``commands``); ``robosearch.ltr.dev_eval`` is the CLI. No module of ``_eval`` is edited.
"""

from __future__ import annotations
