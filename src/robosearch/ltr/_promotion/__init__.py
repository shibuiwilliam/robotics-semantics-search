"""Internals of the Phase 4 promotion gate (ADR-0013); the public facade is ``ltr.promotion``.

This package imports nothing eagerly: ``resolve`` (what serving loads) must stay importable without
the evaluation harness, and the harness imports ``resolve`` lazily.
"""
