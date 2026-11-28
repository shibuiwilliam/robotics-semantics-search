"""Deterministic episode identifiers (CLAUDE.md 4.1 ``episode_id`` = ULID, invariant 9).

L2 (``sim``): numpy only. A ULID is a 48-bit millisecond timestamp followed by 80 random bits,
written as 26 Crockford base32 characters. Pass 1 needs ids that are

* **deterministic**: rebuilding a corpus from the same config yields the same ids (the catalog
  hashes of two builds must match, P1-12), so neither the wall clock nor OS entropy is used;
* **ordered**: ids sort by episode index, so ``ORDER BY episode_id`` is generation order;
* **valid** ``schemas.ULID_PATTERN`` strings.

Hence ``timestamp_ms = episode_epoch_ms + index`` (the "clock" is the episode counter) and the
80 random bits come from a generator seeded with ``SeedSequence(run_seed, spawn_key=(tag,
index))`` -- a pure function of ``(run_seed, index)`` that never touches global RNG state.
"""

from __future__ import annotations

import re
from typing import Final

import numpy as np

__all__ = ["DEFAULT_EPISODE_EPOCH_MS", "check_run_id", "episode_id_for", "ulid_timestamp_ms"]

_RUN_ID_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def check_run_id(run_id: str) -> str:
    """Return ``run_id`` if it is a safe single path component, else raise ``ValueError``.

    Pass 1, Pass 2 and the CLI validate every explicit run id with this *before* building any
    path from it (``runs_dir / run_id``): 1-64 characters of ``[A-Za-z0-9._-]``, an alphanumeric
    first character (so no leading dot, ``.`` or ``..``) and no ``..`` anywhere, hence no
    separator, traversal or absolute path can pass. The alias ``latest`` is resolved by the
    callers before this check; the manifest layer additionally rejects its reserved names.
    """
    if _RUN_ID_RE.fullmatch(run_id) is None or ".." in run_id:
        raise ValueError(
            f"invalid run id {run_id!r}: expected 1-64 characters of [A-Za-z0-9._-] starting "
            "with a letter or digit, without '..' or path separators"
        )
    return run_id


DEFAULT_EPISODE_EPOCH_MS: Final[int] = 1_764_288_000_000
"""2025-11-28T00:00:00Z in epoch milliseconds: the default base of the timestamp field."""

_ALPHABET: Final[str] = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"  # Crockford base32 (no I, L, O, U)
_TS_BITS: Final[int] = 48
_RAND_BITS: Final[int] = 80
_ID_DOMAIN_TAG: Final[int] = 0x554C4944  # "ULID": separates this stream from sampler seeds
_HALF: Final[int] = _RAND_BITS // 2


def _encode(value: int) -> str:
    """128-bit integer -> 26 base32 characters (5 bits each, most significant first)."""
    chars: list[str] = []
    for _ in range(26):
        chars.append(_ALPHABET[value & 0x1F])
        value >>= 5
    return "".join(reversed(chars))


def episode_id_for(run_seed: int, index: int, epoch_ms: int = DEFAULT_EPISODE_EPOCH_MS) -> str:
    """ULID of episode ``index`` of the run seeded with ``run_seed``.

    Raises:
        ValueError: negative arguments, or ``epoch_ms + index`` does not fit 48 bits.
    """
    if run_seed < 0:
        raise ValueError(f"run_seed must be >= 0, got {run_seed}")
    if index < 0:
        raise ValueError(f"index must be >= 0, got {index}")
    if epoch_ms < 0:
        raise ValueError(f"epoch_ms must be >= 0, got {epoch_ms}")
    timestamp = epoch_ms + index
    if timestamp >= 1 << _TS_BITS:
        raise ValueError(f"epoch_ms + index must fit {_TS_BITS} bits, got {timestamp}")
    rng = np.random.default_rng(np.random.SeedSequence(run_seed, spawn_key=(_ID_DOMAIN_TAG, index)))
    hi, lo = (int(x) for x in rng.integers(0, 1 << _HALF, size=2, dtype=np.uint64))
    randomness = (hi << _HALF) | lo
    return _encode((timestamp << _RAND_BITS) | randomness)


def ulid_timestamp_ms(ulid: str) -> int:
    """The 48-bit timestamp field (milliseconds) of a ULID string."""
    if len(ulid) != 26:
        raise ValueError(f"a ULID has 26 characters, got {len(ulid)}")
    value = 0
    for ch in ulid[:10]:
        value = (value << 5) | _ALPHABET.index(ch)
    return value
