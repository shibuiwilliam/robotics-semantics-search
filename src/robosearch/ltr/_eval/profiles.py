"""The orchestrator profile settings of a harness run (``--profiles-config``, task P3-18).

A sweep (for example over ``mmr_lambda``) evaluates a SCRATCH copy of
``configs/search/profiles.yaml`` without touching the repository: the file is only READ. The
report records the sha256 of the settings file and the dotted keys in which it differs from the
repository default (never a filesystem path), and the run id depends on that hash
(``evaluation.build_run_parts``).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from robosearch.search._orchestrator.config import (
    ProfilesConfig,
    ProfilesConfigError,
    default_profiles_path,
    load_profiles_config,
)

__all__ = ["ProfilesSource", "flatten_diff", "load_profiles_source"]


@dataclass(frozen=True, slots=True, eq=False)
class ProfilesSource:
    """The loaded profile settings and how they relate to the repository default."""

    config: ProfilesConfig
    sha256: str
    override: bool
    overridden_keys: tuple[str, ...]

    def info(self) -> dict[str, Any]:
        """The ``inputs.profiles`` block of the report (hash and keys, no path)."""
        return {
            "sha256": self.sha256,
            "override": self.override,
            "overridden_keys": list(self.overridden_keys),
        }


def flatten_diff(a: object, b: object, prefix: str = "") -> list[str]:
    """Dotted keys where two JSON-like documents differ (sorted; list items compare whole)."""
    if isinstance(a, dict) and isinstance(b, dict):
        ma, mb = cast("Mapping[str, object]", a), cast("Mapping[str, object]", b)
        out: list[str] = []
        for key in sorted(set(ma) | set(mb)):
            where = f"{prefix}.{key}" if prefix else str(key)
            if key not in ma or key not in mb:
                out.append(where)
            else:
                out.extend(flatten_diff(ma[key], mb[key], where))
        return out
    return [] if a == b else [prefix or "<root>"]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_profiles_source(
    path: Path | str | None, *, default_path: Path | None = None
) -> ProfilesSource:
    """Load ``path`` (the override) or the repository default; READ-ONLY.

    ``path=None`` is the production settings (``override=False``, no overridden keys). A missing
    or invalid file raises ``FileNotFoundError`` / ``ProfilesConfigError`` whose message carries
    the file name only.
    """
    base_path = default_path if default_path is not None else default_profiles_path()
    base = load_profiles_config(base_path)
    if path is None:
        return ProfilesSource(base, _sha256(base_path), False, ())
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"profiles config {target.name!r} does not exist")
    try:
        config = load_profiles_config(target)
    except ProfilesConfigError as exc:
        # validation messages carry no path (the unreadable-file branch is excluded by is_file)
        raise ProfilesConfigError(f"profiles config {target.name!r} is invalid: {exc}") from exc
    keys = flatten_diff(base.model_dump(mode="json"), config.model_dump(mode="json"))
    return ProfilesSource(config, _sha256(target), True, tuple(keys))
