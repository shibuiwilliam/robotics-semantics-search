"""Refusals of the development tool (ADR-0019 D-1: "the dev tool refuses the test split, Tier 2
data and gate corpora"; D-1 frozen data: the original index name stays unopened).

Every check raises :class:`DevInputError` BEFORE anything is opened or written; messages carry no
filesystem paths beyond the argument that was refused.

Names are compared FOLDED (NFKC + casefold) and protected directories by FILE IDENTITY
(``st_dev``, ``st_ino``): the reference machine's APFS volume is case-insensitive, so
``reports/P3-EVAL`` is the very directory ``reports/p3-eval`` (RV-5 F4). Identity needs no name
at all (it also catches aliases such as macOS firmlinks); the folded names keep protecting where
a protected root does not exist yet or exists in one spelling only on a case-sensitive volume.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePosixPath
from typing import Final, Literal

from robosearch.schemas import G4_PROFILES, RankingProfile

__all__ = [
    "DEV_CORPUS",
    "PROTECTED_REPORT_DIRS",
    "DevInputError",
    "Fold",
    "check_corpus",
    "check_fold",
    "check_index_name",
    "check_no_protected_path",
    "check_profile",
    "check_version",
    "protected_roots",
]

Fold = Literal["train", "val"]
DEV_CORPUS: Final[str] = "bench-medium"
_VERSION: Final[re.Pattern[str]] = re.compile(
    r"g\d+-s\d+-c[0-9a-f]{8}-f[0-9a-f]{8}-q(?:\d+|[0-9a-f]{8})(?P<aug>-aug[0-9a-f]{8})?"
)
# ASCII digits only: ``\d`` would also accept e.g. Arabic-Indic digits
_CLONE: Final[re.Pattern[str]] = re.compile(r"bench-medium-i[0-9]+")
_GATE_CORPUS_PREFIX: Final[str] = "bench-gate"
PROTECTED_REPORT_DIRS: Final[frozenset[str]] = frozenset({"p4-gate", "p4-12", "p3-06", "p3-eval"})


def _fold(name: str) -> str:
    """``name`` as a case- and compatibility-insensitive volume would see it (NFKC casefold)."""
    return unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", name).casefold())


class DevInputError(ValueError):
    """An argument is refused by a rule of the development tool (nothing was opened or written)."""


def check_version(
    version: str | None, *, base_only: bool = False, augmented_only: bool = False
) -> str:
    """A pinned Tier 1 version name (``g2-s42-c<8>-f<8>-q<n>[-aug<8>]``).

    ``None``, the empty string, ``latest`` / ``newest`` and anything with another shape (paths,
    whitespace) is a floating or malformed version and is refused: the harness' "newest by mtime"
    default must never decide what a development command reads. ``base_only`` additionally refuses
    an augmented version, ``augmented_only`` a base version.
    """
    if version is None or not _VERSION.fullmatch(version):
        raise DevInputError(
            f"Tier 1 version {version!r} is not a pinned version name "
            "(g<gen>-s<seed>-c<hash8>-f<hash8>-q<count>[-aug<hash8>]); floating versions "
            "(latest, newest, unset) are refused"
        )
    augmented = _VERSION.fullmatch(version) is not None and "-aug" in version
    if base_only and augmented:
        raise DevInputError(
            f"Tier 1 version {version!r} is an augmented version; a base version is required here"
        )
    if augmented_only and not augmented:
        raise DevInputError(
            f"Tier 1 version {version!r} is a base version; an augmented version "
            "(-aug<hash8>) is required here"
        )
    return version


def check_index_name(name: str) -> str:
    """Only clone names of the shape ``bench-medium-i<N>`` may be opened.

    Opening an index takes its exclusive writer lock, and the original ``bench-medium`` (like every
    gate index) must stay untouched until G3 is closed, so the original name is refused.
    """
    if _CLONE.fullmatch(name) is None:
        raise DevInputError(
            f"index {name!r} is refused: only clones named bench-medium-i<N> may be opened "
            "(opening an index takes its writer lock; the original bench-medium and the gate "
            "indices must stay untouched until G3 is closed)"
        )
    return name


def check_corpus(name: str) -> str:
    """The development corpus is ``bench-medium``; gate corpora and anything else are refused."""
    if _fold(name).startswith(_GATE_CORPUS_PREFIX):
        raise DevInputError(f"corpus {name!r} is a gate corpus and is refused (ADR-0019 D-1)")
    if name != DEV_CORPUS:
        raise DevInputError(f"corpus {name!r} is refused: development uses {DEV_CORPUS} only")
    return name


def check_fold(fold: str) -> Fold:
    """``train`` or ``val``; the test split is never scored by the development tool."""
    if fold == "test":
        raise DevInputError("the test split is refused: the dev tool scores train and val only")
    if fold not in ("train", "val"):
        raise DevInputError(f"unknown fold {fold!r}; expected train or val")
    return fold  # type: ignore[return-value]


def _resolved(path: Path) -> Path:
    """``path`` made absolute with every symlink followed and every ``..`` applied (missing
    trailing components are kept as they are: ``resolve(strict=False)``)."""
    return Path(path).expanduser().resolve(strict=False)


def protected_roots(data_dir: Path) -> tuple[Path, ...]:
    """The protected directories of ``data_dir``, RESOLVED: its search logs, its Tier 2 labels
    and the frozen evidence directories of its reports tree. They follow the data directory
    whatever it is called (a data directory need not be named ``data``)."""
    root = _resolved(data_dir)
    return (
        root / "logs",
        root / "labels" / "tier2",
        *(root / "reports" / name for name in sorted(PROTECTED_REPORT_DIRS)),
    )


def _named_rule_hit(parts: Sequence[str]) -> bool:
    folded = [_fold(p) for p in parts]
    for i, part in enumerate(folded):
        nxt = folded[i + 1] if i + 1 < len(folded) else None
        if (
            part == "tier2"
            or (part == "reports" and nxt in PROTECTED_REPORT_DIRS)
            or (part == "data" and nxt == "logs")
        ):
            return True
    return False


def _identity(path: Path) -> tuple[int, int] | None:
    """``(st_dev, st_ino)`` of an existing path (symlinks followed); ``None`` if it cannot be
    stat'ed (missing, not a directory component, no permission)."""
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return (st.st_dev, st.st_ino)


def _same_file_or_inside(path: Path, roots: Iterable[Path]) -> bool:
    """Whether ``path`` (which need not exist) IS one of the existing ``roots`` or lies inside one,
    by file identity: ``path`` and each of its existing ancestors is compared with the roots."""
    wanted = {i for r in roots if (i := _identity(r)) is not None}
    if not wanted:
        return False
    return any(_identity(p) in wanted for p in (path, *path.parents))


def _folded_inside(path: Path, roots: Iterable[Path]) -> bool:
    """Whether ``path`` equals or lies under one of ``roots`` when every name is folded."""
    parts = [_fold(p) for p in path.parts]
    for root in roots:
        prefix = [_fold(p) for p in root.parts]
        if parts[: len(prefix)] == prefix:
            return True
    return False


def check_no_protected_path(path: Path, *, data_dir: Path | None = None) -> Path:
    """Refuse a path under Tier 2 data, the evidence directories or the search logs.

    The tool reads Tier 1 labels, indices and model directories and writes reports under its own
    report directory; none of those may sit under ``tier2``, ``reports/{p4-gate,p4-12,p3-06,
    p3-eval}`` or the search logs. The check is made on the path as written AND on the path
    RESOLVED (symlinks followed, ``..`` applied), so ``reports/p4-iter2/../p3-eval/...`` or a
    symlink into the evidence is refused. With ``data_dir`` the resolved path is also compared
    with the resolved :func:`protected_roots` of that data directory, so ``<data_dir>/logs`` is
    refused whatever the data directory is called (the name rule ``data/logs`` stays as an extra
    net). Names are compared folded (``reports/P3-EVAL`` is refused on any volume) and, with
    ``data_dir``, the resolved path and its existing ancestors are compared with the existing
    protected roots by file identity. Returns ``path`` unchanged.
    """
    lexical: Sequence[str] = PurePosixPath(path.as_posix()).parts
    resolved = _resolved(path)
    hit = _named_rule_hit(lexical) or _named_rule_hit(PurePosixPath(resolved.as_posix()).parts)
    if not hit and data_dir is not None:
        roots = protected_roots(data_dir)
        hit = (
            any(resolved == r or r in resolved.parents for r in roots)
            or _folded_inside(resolved, roots)
            or _same_file_or_inside(resolved, roots)
        )
    if hit:
        raise DevInputError(
            f"path {path.as_posix()!r} is refused: Tier 2 data, gate evidence and search logs "
            "are protected (protected path)"
        )
    return path


def check_profile(profile: str) -> RankingProfile:
    """A profile of ``G4_PROFILES`` (today ``sensor_anomaly_debug``)."""
    try:
        resolved = RankingProfile(profile)
    except ValueError:
        raise DevInputError(f"unknown profile {profile!r}") from None
    if resolved not in G4_PROFILES:
        raise DevInputError(
            f"profile {resolved.value} is outside G4_PROFILES "
            f"({[p.value for p in G4_PROFILES]}); no model command applies to it"
        )
    return resolved
