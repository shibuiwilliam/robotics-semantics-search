"""Private helpers shared by the schema modules (JSON safety checks)."""

from __future__ import annotations

import math
from typing import Final

from pydantic import JsonValue

MAX_SAFE_INT: Final[int] = 2**53 - 1
"""Largest magnitude of an integer that survives JS / Parquet double round trips."""


def assert_finite_json(value: JsonValue, where: str = "value") -> None:
    """Raise ``ValueError`` if a float inside ``value`` is NaN/inf or an int exceeds 53 bits."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite number at {where}")
    elif isinstance(value, int):
        if abs(value) > MAX_SAFE_INT:
            raise ValueError(f"integer at {where} does not fit in 53 bits (JS/Parquet safe)")
    elif isinstance(value, dict):
        for key, item in value.items():
            assert_finite_json(item, f"{where}.{key}")
    else:
        for i, item in enumerate(value):
            assert_finite_json(item, f"{where}[{i}]")
