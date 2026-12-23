"""SHA-256 (pure Python, because hashlib is outside the allowed imports), text scrubbing, hints."""

from __future__ import annotations

import hashlib

import pytest

from robosearch.casp.lang.hints import close_matches
from robosearch.casp.lang.scrub import scrub_text
from robosearch.casp.lang.sha256 import sha256_hex

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"abc",
        b"a" * 55,
        b"a" * 56,
        b"a" * 63,
        b"a" * 64,
        b"a" * 65,
        b"a" * 119,
        b"a" * 120,
        b"\x00" * 1000,
    ],
)
def test_sha256_matches_hashlib_on_block_boundaries(data: bytes) -> None:
    assert sha256_hex(data) == hashlib.sha256(data).hexdigest()


def test_sha256_matches_hashlib_on_random_inputs() -> None:
    state = 7
    for _ in range(60):
        state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
        size = state % 700
        data = hashlib.sha256(state.to_bytes(8, "big")).digest() * (size // 32 + 1)
        data = data[:size]
        assert sha256_hex(data) == hashlib.sha256(data).hexdigest()


def test_sha256_known_vector() -> None:
    assert sha256_hex(b"abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


@pytest.mark.parametrize(
    ("text", "absent"),
    [
        ("cannot open /Users/someone/project/data/lake/episodes", "/Users/"),
        ("failed: file:///etc/passwd missing", "file://"),
        ("bad value C:\\Users\\x\\y.txt here", "C:\\"),
        ("key GEMINI_API_KEY=AIzaSyFAKEFAKEFAKEFAKEFAKEFAKEFAKEFAKE00 leaked", "AIza"),
        ("token sk-abcdefghijklmnopqrstuvwxyz0123456789 leaked", "sk-abc"),
        ("object <robosearch.casp.sdk.Foo object at 0x7f3a2b1c9d10>", "0x7f3a"),
        ("see ~/secrets/.env now", ".env"),
        ("relative ../../etc/shadow path", "shadow"),
    ],
)
def test_scrub_removes_paths_secrets_and_addresses(text: str, absent: str) -> None:
    cleaned = scrub_text(text)
    assert absent not in cleaned, cleaned


def test_scrub_keeps_ordinary_words_and_truncates() -> None:
    assert scrub_text("value must be at most 200") == "value must be at most 200"
    long = scrub_text("word " * 500, limit=100)
    assert len(long) <= 100


def test_close_matches_ranks_by_distance() -> None:
    names = ["search", "similar", "summary", "show", "result", "episodes"]
    assert close_matches("serch", names)[0] == "search"
    assert close_matches("episod", names)[0] == "episodes"
    assert close_matches("zzzzzzzz", names) == []
    assert len(close_matches("s", names)) <= 3
