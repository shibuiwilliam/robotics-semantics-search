"""SAX encoding of segment windows (CLAUDE.md 4.4 item 2) and the ``segment_entropy`` statistic.

L3 (``pipeline``): imports ``schemas`` and numpy/numba/yaml only.

Per channel the encoder follows the classic SAX recipe:

1. **Guards** (explicit, never silent). A window containing NaN/inf raises :class:`ValueError`
   (a poisoned segment must not get plausible tokens). An empty window or one shorter than
   ``word_length`` samples is *too short*: no tokens (``""``, valid for ``SAX_TOKEN_PATTERN``) and
   entropy 0.0. Otherwise, population ``sigma < flat_sigma`` (default ``1e-6``, absolute, in the
   channel's own unit) is *flat*: the token string is ``"FLAT_0"``.
2. z-normalize (population mean/sigma, float64) -> PAA with ``word_length`` (W=16) segments, using
   exact fractional weights for lengths not divisible by W (integer arithmetic: sample ``i`` spans
   ``[i*W, (i+1)*W)`` and PAA segment ``j`` spans ``[j*n, (j+1)*n)`` in units of 1/W sample; the
   overlap is an exact integer) -> symbol ``k`` = number of Gaussian breakpoints ``<= z`` (a value
   exactly on a breakpoint takes the upper letter) -> overlapping ``ngram_n``-grams
   (``abc bcd cde``), space separated.
3. Tie robustness: z-values are rounded to 9 decimals before the breakpoint comparison, so a value
   that is analytically 0 (breakpoint of the middle of an even alphabet) is not flipped by
   1e-16 float noise. Consequence: the tokens are invariant under ``x -> c*x + b`` (``c > 0``).

Breakpoints are the exact standard-normal quantiles ``Phi^-1(k/A)``; the hard-coded table is
verified against ``scipy.stats.norm.ppf`` in the unit tests.

``segment_entropy`` (CLAUDE.md 4.1) is the mean over the four SAX channels of the normalized
Shannon entropy ``H / ln(A)`` of the PAA-symbol histogram (the ``word_length`` letters, not the
n-grams), in ``[0, 1]``. A flat or too-short channel has a single (or no) symbol, so its entropy
is defined as 0.0; it still counts in the mean (a segment where three channels are silent is
"low entropy" by design).

Input of :func:`encode_segment` is a ``(n, 16)`` canonical window (the 50 Hz ``canonical_50hz``
rows of the segment; a 2 s window is 100 samples) in the layout of
``schemas.raw.CANONICAL_CHANNELS``; windows are located by ``time`` with
``pipeline.segmenter.window_slice`` (invariant 2), never by index arithmetic.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numba
import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from robosearch.schemas.raw import C_CANON, CANONICAL_CHANNELS, SAX_SOURCE_CHANNEL, SaxField

__all__ = [
    "DEFAULT_SAX_CONFIG",
    "FLAT_TOKEN",
    "SaxChannel",
    "SaxConfig",
    "SaxSegmentEncoding",
    "breakpoints",
    "ee_lin_vel_norm",
    "encode_channel",
    "encode_segment",
    "load_sax_config",
    "paa",
    "sax_ngrams",
    "sax_symbols",
]

F64 = NDArray[np.float64]
F32 = NDArray[np.float32]
I8 = NDArray[np.int8]

FLAT_TOKEN: Final[str] = "FLAT_0"
_ALPHABET: Final[str] = "abcdefgh"
_TIE_DECIMALS: Final[int] = 9

_njit = cast("Callable[..., Callable[..., Any]]", numba.njit)  # pyright: ignore[reportUnknownMemberType]

# Phi^-1(k/A), k = 1..A-1 (verified against scipy.stats.norm.ppf in the tests). Built from the
# positive half so the table is exactly symmetric.
_POSITIVE_HALF: Final[dict[int, tuple[float, ...]]] = {
    2: (),
    3: (0.43072729929545744,),
    4: (0.6744897501960817,),
    5: (0.2533471031357997, 0.8416212335729143),
    6: (0.43072729929545744, 0.9674215661017012),
    7: (0.18001236979270496, 0.5659488219328631, 1.0675705238781414),
    8: (0.31863936396437514, 0.6744897501960817, 1.1503493803760079),
}


def breakpoints(alphabet_size: int) -> F64:
    """Gaussian breakpoints for ``alphabet_size`` equiprobable letters; shape ``(A - 1,)``."""
    if alphabet_size not in _POSITIVE_HALF:
        raise ValueError(f"alphabet_size must be in 2..8, got {alphabet_size}")
    pos = _POSITIVE_HALF[alphabet_size]
    middle = (0.0,) if alphabet_size % 2 == 0 else ()
    values = (*(-v for v in reversed(pos)), *middle, *pos)
    return np.array(values, dtype=np.float64)


class SaxConfig(BaseModel):
    """SAX parameters (``configs/pipeline/sax.yaml``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    word_length: int = Field(default=16, ge=2, le=1024)
    alphabet_size: int = Field(default=8, ge=2, le=8)
    flat_sigma: FiniteFloat = Field(default=1e-6, gt=0.0)
    ngram_n: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def _check(self) -> SaxConfig:
        if self.ngram_n != 3:
            raise ValueError("ngram_n must be 3: SAX_TOKEN_PATTERN fixes 3-letter words")
        if self.ngram_n > self.word_length:
            raise ValueError("ngram_n must not exceed word_length")
        return self


DEFAULT_SAX_CONFIG: Final[SaxConfig] = SaxConfig()
"""Mirror of ``configs/pipeline/sax.yaml`` (a unit test pins them together)."""


def load_sax_config(path: str | Path) -> SaxConfig:
    """Parse and validate a SAX YAML file (unknown keys are rejected)."""
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return SaxConfig.model_validate(cast("Mapping[str, object]", raw))


@_njit
def _paa_kernel(x: F64, w: int) -> F64:  # shape: (n,) -> (w,)
    n = x.shape[0]
    out = np.zeros(w, dtype=np.float64)
    for j in range(w):
        seg_lo = j * n
        seg_hi = (j + 1) * n
        i_first = seg_lo // w
        i_last = (seg_hi - 1) // w
        acc = 0.0
        for i in range(i_first, i_last + 1):
            lo = max(seg_lo, i * w)
            hi = min(seg_hi, (i + 1) * w)
            acc += x[i] * (hi - lo)
        out[j] = acc / n
    return out


def paa(x: F64, word_length: int) -> F64:
    """Piecewise aggregate approximation with exact fractional weights; shape ``(word_length,)``.

    Requires ``len(x) >= 1``; ``len(x) < word_length`` repeats samples (fractional weights).
    """
    if x.ndim != 1 or x.shape[0] < 1:
        raise ValueError("paa expects a non-empty 1-D array")
    if word_length < 1:
        raise ValueError("word_length must be >= 1")
    return cast("F64", _paa_kernel(np.ascontiguousarray(x, dtype=np.float64), int(word_length)))


@dataclass(frozen=True, slots=True)
class SaxChannel:
    """Encoding of one channel window.

    ``symbols`` has ``word_length`` entries (letters as ints ``0..A-1``) for a normal channel and is
    ``None`` for a flat or too-short one; ``tokens`` is the schema string.
    """

    tokens: str
    symbols: I8 | None
    flat: bool
    entropy: float


def _as_window(x: NDArray[np.floating[Any]]) -> F64:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"SAX expects a 1-D window, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("SAX window contains NaN or inf")
    return arr


def sax_symbols(x: NDArray[np.floating[Any]], config: SaxConfig = DEFAULT_SAX_CONFIG) -> I8 | None:
    """PAA letters (``int8`` in ``0..A-1``, length ``word_length``) of a window.

    Returns ``None`` when the window is too short or flat (see module docstring); raises
    :class:`ValueError` for non-finite input or a non-1-D array.
    """
    arr = _as_window(x)
    if arr.shape[0] < config.word_length:
        return None
    mean = float(np.mean(arr))
    sigma = float(np.sqrt(np.mean((arr - mean) ** 2)))
    if sigma < config.flat_sigma:
        return None
    z = paa((arr - mean) / sigma, config.word_length)
    z = np.round(z, _TIE_DECIMALS)
    bps = breakpoints(config.alphabet_size)
    return np.searchsorted(bps, z, side="right").astype(np.int8)


def sax_ngrams(symbols: I8, n: int = 3) -> str:
    """Space-separated overlapping ``n``-grams of a letter sequence (``abcd`` -> ``abc bcd``)."""
    letters = "".join(_ALPHABET[int(s)] for s in symbols)
    if len(letters) < n:
        return ""
    return " ".join(letters[i : i + n] for i in range(len(letters) - n + 1))


def _normalized_entropy(symbols: I8, alphabet_size: int) -> float:
    counts = np.bincount(symbols.astype(np.int64), minlength=alphabet_size).astype(np.float64)
    p = counts[counts > 0] / counts.sum()
    h = float(-np.sum(p * np.log(p)))
    return min(1.0, max(0.0, h / math.log(alphabet_size)))


def encode_channel(
    x: NDArray[np.floating[Any]], config: SaxConfig = DEFAULT_SAX_CONFIG
) -> SaxChannel:
    """Encode one channel window: tokens, letters, flat flag and normalized entropy."""
    arr = _as_window(x)
    if arr.shape[0] < config.word_length:
        return SaxChannel(tokens="", symbols=None, flat=False, entropy=0.0)
    symbols = sax_symbols(arr, config)
    if symbols is None:
        return SaxChannel(tokens=FLAT_TOKEN, symbols=None, flat=True, entropy=0.0)
    return SaxChannel(
        tokens=sax_ngrams(symbols, config.ngram_n),
        symbols=symbols,
        flat=False,
        entropy=_normalized_entropy(symbols, config.alphabet_size),
    )


def ee_lin_vel_norm(canonical: NDArray[np.floating[Any]]) -> F64:
    """Euclidean norm of ``ee_lin_vel_{x,y,z}`` (canonical columns 0..2); shape ``(n,)``."""
    arr = np.asarray(canonical, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"expected a (n, >=3) canonical array, got shape {arr.shape}")
    return cast("F64", np.sqrt(np.sum(arr[:, 0:3] ** 2, axis=1)))


@dataclass(frozen=True, slots=True)
class SaxSegmentEncoding:
    """The four SAX token strings of a segment plus its ``segment_entropy`` in ``[0, 1]``."""

    tokens: Mapping[SaxField, str]
    segment_entropy: float

    @property
    def sax_tokens_force(self) -> str:
        return self.tokens[SaxField.force]

    @property
    def sax_tokens_slip(self) -> str:
        return self.tokens[SaxField.slip]

    @property
    def sax_tokens_torque(self) -> str:
        return self.tokens[SaxField.torque]

    @property
    def sax_tokens_ee_vel(self) -> str:
        return self.tokens[SaxField.ee_vel]


def encode_segment(
    canonical_window: NDArray[np.floating[Any]], config: SaxConfig = DEFAULT_SAX_CONFIG
) -> SaxSegmentEncoding:
    """SAX-encode the four channels of a ``(n, 16)`` canonical window (see module docstring)."""
    arr = np.asarray(canonical_window)
    if arr.ndim != 2 or arr.shape[1] != C_CANON:
        raise ValueError(f"expected a (n, {C_CANON}) canonical window, got shape {arr.shape}")
    tokens: dict[SaxField, str] = {}
    entropies: list[float] = []
    for field in SaxField:
        channel = SAX_SOURCE_CHANNEL[field]
        if channel == "ee_lin_vel_norm":
            series = ee_lin_vel_norm(arr)
        else:
            series = np.asarray(arr[:, CANONICAL_CHANNELS.index(channel)], dtype=np.float64)
        result = encode_channel(series, config)
        tokens[field] = result.tokens
        entropies.append(result.entropy)
    return SaxSegmentEncoding(tokens=tokens, segment_entropy=float(np.mean(entropies)))
