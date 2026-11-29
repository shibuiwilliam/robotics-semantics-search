"""SAX encoder: breakpoints, FLAT_0, PAA, invariances, guards, segment_entropy (P2-03)."""

from __future__ import annotations

import importlib
import itertools
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from robosearch.pipeline.sax_encoder import (
    DEFAULT_SAX_CONFIG,
    FLAT_TOKEN,
    SaxConfig,
    breakpoints,
    ee_lin_vel_norm,
    encode_channel,
    encode_segment,
    load_sax_config,
    paa,
    sax_ngrams,
    sax_symbols,
)
from robosearch.schemas.raw import C_CANON, CANONICAL_CHANNELS, SaxField
from robosearch.schemas.segment import SAX_TOKEN_PATTERN

REPO_ROOT = Path(__file__).resolve().parents[3]
F64 = NDArray[np.float64]
_RNG = np.random.default_rng(7)


def _tokens(x: F64) -> str:
    return encode_channel(x).tokens


@pytest.mark.parametrize("a", range(2, 9))
def test_breakpoints_match_standard_normal_quantiles(a: int) -> None:
    stats: Any = importlib.import_module("scipy.stats")  # scipy ships no type stubs
    expected = np.asarray(stats.norm.ppf(np.arange(1, a) / a), dtype=np.float64)
    got = breakpoints(a)
    assert got.shape == (a - 1,)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)
    assert np.all(np.diff(got) > 0)
    np.testing.assert_array_equal(got, -got[::-1])  # exactly symmetric


def test_breakpoints_reject_unsupported_alphabet() -> None:
    with pytest.raises(ValueError):
        breakpoints(9)


def test_config_yaml_matches_default_and_validates() -> None:
    assert load_sax_config(REPO_ROOT / "configs/pipeline/sax.yaml") == DEFAULT_SAX_CONFIG
    assert DEFAULT_SAX_CONFIG.word_length == 16
    assert DEFAULT_SAX_CONFIG.alphabet_size == 8
    assert DEFAULT_SAX_CONFIG.flat_sigma == 1e-6
    assert DEFAULT_SAX_CONFIG.ngram_n == 3
    with pytest.raises(ValueError):
        SaxConfig(ngram_n=2)
    with pytest.raises(ValueError):
        SaxConfig(alphabet_size=9)
    with pytest.raises(ValueError):
        SaxConfig.model_validate({"word_length": 16, "bogus": 1})


@pytest.mark.parametrize("const", [0.0, 3.5, -1e3, 1e5])
def test_constant_signal_is_flat(const: float) -> None:
    res = encode_channel(np.full(100, const))
    assert res.tokens == FLAT_TOKEN
    assert res.flat
    assert res.symbols is None
    assert res.entropy == 0.0


def test_flat_threshold_is_sigma_1e_6() -> None:
    n = 100
    ramp = np.linspace(-1.0, 1.0, n)
    ramp = (ramp - ramp.mean()) / ramp.std()  # sigma exactly 1
    assert _tokens(ramp * 0.5e-6) == FLAT_TOKEN
    assert _tokens(ramp * 2e-6) != FLAT_TOKEN
    assert _tokens(ramp * 2e-6) == _tokens(ramp)


def test_tokens_have_overlapping_ngram_structure() -> None:
    t = np.linspace(0, 1, 160)
    res = encode_channel(np.sin(2 * np.pi * t) + t)
    assert res.symbols is not None
    assert len(res.symbols) == 16
    grams = res.tokens.split(" ")
    assert len(grams) == 14
    letters = "".join("abcdefgh"[s] for s in res.symbols)
    assert grams == [letters[i : i + 3] for i in range(14)]
    for g1, g2 in itertools.pairwise(grams):
        assert g1[1:] == g2[:2]
    assert re.fullmatch(SAX_TOKEN_PATTERN, res.tokens)


def test_monotone_ramp_gives_ascending_letters_covering_alphabet() -> None:
    res = encode_channel(np.arange(160, dtype=np.float64))
    assert res.symbols is not None
    assert list(res.symbols) == sorted(res.symbols)
    assert res.symbols[0] == 0
    assert res.symbols[-1] == 7
    # A uniform ramp is not Gaussian: the outer letters are used more often than the inner ones.
    assert sorted(np.unique(res.symbols)) == list(range(8))
    assert 0.9 < res.entropy < 1.0


def test_sax_ngrams_helper() -> None:
    assert sax_ngrams(np.array([0, 1, 2, 3], dtype=np.int8)) == "abc bcd"
    assert sax_ngrams(np.array([0, 1], dtype=np.int8)) == ""


def test_paa_exact_division_is_block_mean() -> None:
    x = np.arange(32, dtype=np.float64)
    np.testing.assert_allclose(paa(x, 16), x.reshape(16, 2).mean(axis=1))


def test_paa_fractional_weights_preserve_mean_and_match_reference() -> None:
    x = _RNG.normal(size=37)
    got = paa(x, 16)
    # Reference: integral of the piecewise-constant signal over each fractional segment.
    edges = np.linspace(0.0, 37.0, 17)
    expected = np.empty(16)
    for j in range(16):
        acc = 0.0
        for i in range(37):
            overlap = max(0.0, min(edges[j + 1], i + 1) - max(edges[j], i))
            acc += x[i] * overlap
        expected[j] = acc / (37.0 / 16.0)
    np.testing.assert_allclose(got, expected, atol=1e-12)
    assert got.mean() == pytest.approx(x.mean(), abs=1e-12)  # equal-length segments


def test_paa_short_input_repeats_samples() -> None:
    np.testing.assert_allclose(paa(np.array([1.0, 3.0]), 4), [1.0, 1.0, 3.0, 3.0])
    with pytest.raises(ValueError):
        paa(np.zeros(0), 16)


@pytest.mark.parametrize("n", [0, 1, 15])
def test_short_or_empty_window_has_no_tokens(n: int) -> None:
    res = encode_channel(_RNG.normal(size=n))
    assert res.tokens == ""
    assert not res.flat
    assert res.symbols is None
    assert res.entropy == 0.0
    assert sax_symbols(np.zeros(n)) is None
    assert re.fullmatch(SAX_TOKEN_PATTERN, res.tokens)


def test_exactly_word_length_samples_encodes() -> None:
    res = encode_channel(_RNG.normal(size=16))
    assert res.symbols is not None
    assert len(res.tokens.split(" ")) == 14


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_window_raises(bad: float) -> None:
    x = _RNG.normal(size=50)
    x[10] = bad
    with pytest.raises(ValueError, match="NaN or inf"):
        encode_channel(x)
    with pytest.raises(ValueError):
        sax_symbols(x)


def test_non_1d_window_raises() -> None:
    with pytest.raises(ValueError):
        encode_channel(np.zeros((10, 2)))


def test_deterministic_and_float32_input_ok() -> None:
    x = _RNG.normal(size=123).astype(np.float32)
    assert encode_channel(x).tokens == encode_channel(x.copy()).tokens
    assert encode_channel(x).tokens == encode_channel(x.astype(np.float64)).tokens


def test_input_not_mutated() -> None:
    x = _RNG.normal(size=100)
    before = x.copy()
    encode_channel(x)
    np.testing.assert_array_equal(x, before)


_finite = st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False)


@st.composite
def _windows(draw: st.DrawFn) -> F64:
    n = draw(st.integers(min_value=16, max_value=300))
    x = np.array(draw(st.lists(_finite, min_size=n, max_size=n)), dtype=np.float64)
    assume(float(x.std()) > 1e-2)
    return x


@settings(max_examples=150, deadline=None)
@given(
    x=_windows(),
    scale=st.floats(min_value=0.1, max_value=100.0, allow_nan=False),
    offset=st.floats(min_value=-1e3, max_value=1e3, allow_nan=False),
)
def test_tokens_invariant_to_scale_and_offset(x: F64, scale: float, offset: float) -> None:
    base = encode_channel(x)
    assert base.tokens != FLAT_TOKEN
    shifted = encode_channel(x * scale + offset)
    assert shifted.tokens == base.tokens
    assert shifted.entropy == pytest.approx(base.entropy)


@settings(max_examples=100, deadline=None)
@given(x=_windows())
def test_output_always_matches_schema_pattern(x: F64) -> None:
    res = encode_channel(x)
    assert re.fullmatch(SAX_TOKEN_PATTERN, res.tokens)
    assert 0.0 <= res.entropy <= 1.0
    assert res.symbols is not None
    assert int(res.symbols.min()) >= 0
    assert int(res.symbols.max()) <= 7


@settings(max_examples=50, deadline=None)
@given(
    c=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False),
    n=st.integers(min_value=16, max_value=200),
)
def test_any_constant_is_flat(c: float, n: int) -> None:
    assert _tokens(np.full(n, c)) == FLAT_TOKEN


def test_entropy_bounds_flat_vs_uniform_vs_two_level() -> None:
    two_level = np.tile(np.array([0.0, 1.0]), 50)
    res = encode_channel(two_level)
    assert res.symbols is not None
    assert res.entropy == pytest.approx(np.log(2) / np.log(8))  # two letters, half each


def _canonical_window(n: int = 100) -> NDArray[np.float32]:
    c = np.zeros((n, C_CANON), dtype=np.float32)
    t = np.linspace(0, 2, n)
    c[:, 0] = np.sin(3 * t)
    c[:, 1] = 0.5 * np.cos(2 * t)
    c[:, 2] = t
    c[:, CANONICAL_CHANNELS.index("total_normal_force_n")] = 5 * t**2
    c[:, CANONICAL_CHANNELS.index("max_slip_vel_mps")] = np.maximum(0, np.sin(5 * t))
    c[:, CANONICAL_CHANNELS.index("max_torque_load_ratio")] = 0.3 + 0.1 * np.sin(8 * t)
    return c


def test_ee_lin_vel_norm_is_euclidean_of_first_three_columns() -> None:
    c = _canonical_window()
    np.testing.assert_allclose(
        ee_lin_vel_norm(c),
        np.sqrt(c[:, 0].astype(np.float64) ** 2 + c[:, 1] ** 2 + c[:, 2] ** 2),
    )
    with pytest.raises(ValueError):
        ee_lin_vel_norm(np.zeros((5, 2)))


def test_encode_segment_fields_map_to_source_channels() -> None:
    c = _canonical_window()
    enc = encode_segment(c)
    assert enc.sax_tokens_force == encode_channel(c[:, 9]).tokens
    assert enc.sax_tokens_slip == encode_channel(c[:, 11]).tokens
    assert enc.sax_tokens_torque == encode_channel(c[:, 12]).tokens
    assert enc.sax_tokens_ee_vel == encode_channel(ee_lin_vel_norm(c)).tokens
    assert set(enc.tokens) == set(SaxField)
    for tok in enc.tokens.values():
        assert re.fullmatch(SAX_TOKEN_PATTERN, tok)
        assert tok not in ("", FLAT_TOKEN)
    assert 0.0 < enc.segment_entropy <= 1.0


def test_encode_segment_flat_channels_and_entropy_definition() -> None:
    c = np.zeros((100, C_CANON), dtype=np.float32)
    enc = encode_segment(c)
    assert all(tok == FLAT_TOKEN for tok in enc.tokens.values())
    assert enc.segment_entropy == 0.0
    # One non-flat ramp channel (force), three flat: mean entropy = entropy(ramp) / 4.
    c[:, 9] = np.arange(100, dtype=np.float32)
    enc = encode_segment(c)
    assert enc.sax_tokens_force != FLAT_TOKEN
    assert enc.sax_tokens_slip == FLAT_TOKEN
    assert enc.segment_entropy == pytest.approx(encode_channel(c[:, 9]).entropy / 4, abs=1e-12)


def test_encode_segment_short_window_and_shape_guard() -> None:
    enc = encode_segment(np.zeros((5, C_CANON), dtype=np.float32))
    assert all(tok == "" for tok in enc.tokens.values())
    assert enc.segment_entropy == 0.0
    enc = encode_segment(np.zeros((0, C_CANON), dtype=np.float32))
    assert enc.segment_entropy == 0.0
    with pytest.raises(ValueError):
        encode_segment(np.zeros((10, 8), dtype=np.float32))
    bad = _canonical_window()
    bad[3, 9] = np.nan
    with pytest.raises(ValueError):
        encode_segment(bad)


def test_segment_encoding_invariant_to_force_unit_scale() -> None:
    c = _canonical_window()
    scaled = c.copy()
    scaled[:, 9] *= 4.0
    assert encode_segment(scaled).sax_tokens_force == encode_segment(c).sax_tokens_force
