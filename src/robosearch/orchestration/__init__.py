"""Optional Dagster scheduling of the ``robosearch`` CLI stages (ADR-0017).

Top layer: it imports only ``schemas``, ``settings``, ``storage`` and itself, and runs every
pipeline stage as a ``python -m robosearch.cli`` subprocess, so it adds no stage logic. Nothing
imports it. ``dagster`` (the ``orchestration`` extra) is imported only by :mod:`.definitions` and,
lazily, by :mod:`.runner`; importing this package, the config, the comparison or the entry point
needs no optional package.

Entry point: ``python -m robosearch.orchestration run|tick|compare``.
"""
