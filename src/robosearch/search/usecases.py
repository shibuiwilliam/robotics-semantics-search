"""Use-case presets (``configs/search/usecases/<name>.yaml``; ADR-0021 D-9, D-10).

One YAML file per preset, validated against the frozen L1 model
:class:`~robosearch.schemas.UseCasePreset`; the preset's ``name`` must equal the file stem.
:func:`load_usecases` reads a directory into a :class:`UseCaseRegistry` (presets in name order,
so every listing is deterministic); :func:`default_usecases` is the cached registry of the
repository's ``configs/search/usecases``. An unknown name raises :class:`UnknownUseCaseError` (a
``ValueError`` that lists the known names; the API maps it to 422 ``unknown_usecase``).

Precedence (D-9): a request field counts as given iff it is in the request model's
``model_fields_set``; request value > preset value > today's default. The orchestrator applies
the profile, ``top_k``, the default filters, ``mmr_lambda`` and the shaping
(``SearchOrchestrator.search_request``); the helpers here give the preset's own parts in the
form the orchestrator and the variation search consume:

* :func:`preset_shaping` -> the ``fallback`` of ``orchestrator.request_shaping``;
* :func:`preset_variation` / :func:`resolve_variation` -> the ``keep`` / ``vary`` / ``outcome``
  of a similar-segment request (each field separately: query parameter > preset > default).

No preset means today's behaviour bit for bit: nothing in this module runs for such a request.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Final

import yaml
from pydantic import ValidationError

from robosearch.schemas import (
    OutcomeRelation,
    ResultShaping,
    UseCasePreset,
    VariationAxis,
    VariationRequest,
)

__all__ = [
    "USECASES_DIR",
    "UnknownUseCaseError",
    "UseCaseConfigError",
    "UseCaseRegistry",
    "default_usecases",
    "default_usecases_dir",
    "load_usecases",
    "parse_usecase",
    "preset_shaping",
    "preset_variation",
    "resolve_variation",
]

USECASES_DIR: Final[str] = "usecases"
"""Directory of the preset files under ``configs/search``."""

_SUFFIX: Final[str] = ".yaml"


class UseCaseConfigError(ValueError):
    """A preset file is missing, unparsable, invalid or misnamed (name != file stem)."""


class UnknownUseCaseError(ValueError, LookupError):
    """A request names a preset that does not exist (API: 422 ``unknown_usecase``).

    ``name`` is the requested name, ``known`` the existing names in order.
    """

    def __init__(self, name: str, known: Sequence[str]) -> None:
        self.name = name
        self.known: tuple[str, ...] = tuple(known)
        listing = ", ".join(self.known) if self.known else "(none)"
        super().__init__(f"unknown usecase {name!r}; known usecases: {listing}")


@dataclass(frozen=True, slots=True)
class UseCaseRegistry:
    """The validated presets by name (iteration, :attr:`names` and :attr:`presets` in name
    order)."""

    _by_name: Mapping[str, UseCasePreset]

    def __post_init__(self) -> None:
        ordered = {name: self._by_name[name] for name in sorted(self._by_name)}
        for name, preset in ordered.items():
            if preset.name != name:
                raise UseCaseConfigError(f"preset {preset.name!r} registered as {name!r}")
        object.__setattr__(self, "_by_name", MappingProxyType(ordered))

    @classmethod
    def of(cls, presets: Sequence[UseCasePreset]) -> UseCaseRegistry:
        """A registry of ``presets`` (names must be unique)."""
        names = [p.name for p in presets]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise UseCaseConfigError(f"duplicate usecase names: {dup}")
        return cls({p.name: p for p in presets})

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._by_name)

    @property
    def presets(self) -> tuple[UseCasePreset, ...]:
        return tuple(self._by_name.values())

    def get(self, name: str) -> UseCasePreset:
        """The preset ``name``; :class:`UnknownUseCaseError` if there is none."""
        preset = self._by_name.get(name)
        if preset is None:
            raise UnknownUseCaseError(name, self.names)
        return preset

    def __contains__(self, name: object) -> bool:
        return name in self._by_name

    def __iter__(self) -> Iterator[UseCasePreset]:
        return iter(self._by_name.values())

    def __len__(self) -> int:
        return len(self._by_name)


def default_usecases_dir() -> Path:
    """``configs/search/usecases`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "search" / USECASES_DIR
        if candidate.is_dir():
            return candidate
    raise UseCaseConfigError(f"configs/search/{USECASES_DIR} not found above this package")


def parse_usecase(raw: object, *, stem: str) -> UseCasePreset:
    """Validate one parsed YAML document whose file stem is ``stem`` (used by the loader and by
    tests)."""
    if not isinstance(raw, dict):
        raise UseCaseConfigError(f"{stem}{_SUFFIX}: the document must be a mapping")
    try:
        preset = UseCasePreset.model_validate(raw)
    except ValidationError as exc:
        raise UseCaseConfigError(f"{stem}{_SUFFIX}: invalid preset: {exc}") from exc
    if preset.name != stem:
        raise UseCaseConfigError(
            f"{stem}{_SUFFIX}: name {preset.name!r} must equal the file stem {stem!r}"
        )
    return preset


def load_usecases(directory: Path | str | None = None) -> UseCaseRegistry:
    """Load and validate every ``*.yaml`` preset of ``directory`` (default: the repository's
    ``configs/search/usecases``). Raises :class:`UseCaseConfigError` on any bad file."""
    target = Path(directory) if directory is not None else default_usecases_dir()
    if not target.is_dir():
        raise UseCaseConfigError(f"usecase directory {target.name!r} does not exist")
    presets: list[UseCasePreset] = []
    for path in sorted(target.glob(f"*{_SUFFIX}")):
        try:
            raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
        except (OSError, yaml.YAMLError) as exc:
            raise UseCaseConfigError(f"cannot read {path.name}: {exc}") from exc
        presets.append(parse_usecase(raw, stem=path.stem))
    return UseCaseRegistry.of(presets)


@cache
def default_usecases() -> UseCaseRegistry:
    """The repository's presets, loaded once per process."""
    return load_usecases()


def preset_shaping(preset: UseCasePreset) -> ResultShaping:
    """The preset's result shaping (the ``fallback`` of ``orchestrator.request_shaping``):
    ``max_per_episode`` as set (``None``: no cap) and ``exclude_same_episode`` (``None``:
    false)."""
    return ResultShaping(
        max_per_episode=preset.max_per_episode,
        exclude_same_episode=bool(preset.exclude_same_episode),
    )


def preset_variation(preset: UseCasePreset) -> VariationRequest:
    """The preset's ``keep`` / ``vary`` / ``outcome`` (``outcome=None`` counts as ``any``)."""
    return VariationRequest(
        keep=preset.keep, vary=preset.vary, outcome=preset.outcome or OutcomeRelation.any
    )


def resolve_variation(
    preset: UseCasePreset | None,
    *,
    keep: Sequence[VariationAxis] | None = None,
    vary: Sequence[VariationAxis] | None = None,
    outcome: OutcomeRelation | None = None,
) -> VariationRequest:
    """The effective variation of a similar-segment request (ADR-0021 D-9, each field
    separately): a given query parameter (not ``None``; an empty sequence is given and means
    "none") wins over the preset's value, which wins over the default (empty, empty, ``any``).

    The result is validated by :class:`VariationRequest` (``ValueError`` on a combination that
    breaks its rules, e.g. a request ``keep`` that overlaps the preset's ``vary``).
    """
    base = preset_variation(preset) if preset is not None else VariationRequest()
    return VariationRequest(
        keep=base.keep if keep is None else tuple(keep),
        vary=base.vary if vary is None else tuple(vary),
        outcome=base.outcome if outcome is None else outcome,
    )
