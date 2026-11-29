"""Diagnostics side-channel records of the router (the schemas carry no notes field)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RouterNote:
    """One recorded decision: ``code`` is a stable machine-readable reason, ``detail`` free text.

    Codes: ``empty_query``, ``too_long``, ``control_chars``, ``injection_like``,
    ``nothing_extracted``, ``internal_error``, ``out_of_physical_range``, ``non_finite_number``,
    ``unit_mismatch``, ``contradictory_range``, ``contradictory_outcome``, ``unsatisfiable_bound``,
    ``invalid_filter``, ``qualifier_band`` (detail ``band:<word>=<field><bound> (hard|soft)``: a
    qualitative word became a constraint), ``negated_mention`` (a negated robot / failure / event
    / mode was dropped, never turned positive), ``negated_value`` (a negated numeric clause with
    no complement: ``not between``, ``not exactly``), ``or_dropped`` (``A or B`` across different
    fields, or two separate bounds of one field: no hard filter), ``mixed_event_direction``,
    ``fallback_used``, ``fallback_failed``, ``fallback_invalid``.
    """

    code: str
    detail: str = ""
