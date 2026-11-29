"""Typed accessors for the free-form ``extra`` mapping of a ``ProviderTaskConfig`` (private).

Every accessor rejects values of the wrong type loudly (bool is never an int, no silent
truncation), so a typo in ``configs/providers.yaml`` fails at provider construction.
"""

from __future__ import annotations

from collections.abc import Mapping

__all__ = ["extra_bool", "extra_float", "extra_int", "extra_str"]


def extra_str(extra: Mapping[str, object], key: str, default: str | None) -> str | None:
    value = extra.get(key, default)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"extra.{key} must be a string, got {value!r}")
    return value


def extra_bool(extra: Mapping[str, object], key: str, default: bool) -> bool:
    value = extra.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"extra.{key} must be a boolean, got {value!r}")
    return value


def extra_int(extra: Mapping[str, object], key: str, default: int, *, minimum: int = 1) -> int:
    raw = extra.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"extra.{key} must be an integer, got {raw!r}")
    if isinstance(raw, float):
        if not raw.is_integer():
            raise ValueError(f"extra.{key} must be an integer, got {raw!r}")
        raw = int(raw)
    if raw < minimum:
        raise ValueError(f"extra.{key} must be >= {minimum}, got {raw}")
    return raw


def extra_float(extra: Mapping[str, object], key: str, default: float) -> float:
    raw = extra.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"extra.{key} must be a number, got {raw!r}")
    return float(raw)
