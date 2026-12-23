"""``casp.sdk.errors.scrub`` masks secret-shaped tokens as well as absolute paths.

Error text goes back to the generator inside a data field and into traces (ADR-0024 D-2, red-team
S19, S20), so it must never carry a key, a token or a path. The SDK may not import ``casp.lang``
(a scan pins that), so ``scrub`` carries its own minimal mask (the idea of ``casp/lang/scrub.py``).
"""

from __future__ import annotations

import pytest

from robosearch.casp.lang import scrub_text
from robosearch.casp.sdk.errors import SdkError, quote, scrub

pytestmark = pytest.mark.unit

SECRETS = [
    "AIzaSyA1234567890abcdefghijklmnopqrstu",
    "sk-proj-abcdefghijklmnop1234",
    "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
    "hf_abcdefghijklmnopqrstuvwxyz",
    "AKIAABCDEFGHIJKLMNOP",
    "xoxb-1234567890-abcdefghijkl",
]


@pytest.mark.parametrize("secret", SECRETS)
def test_key_prefixed_tokens_are_masked(secret: str) -> None:
    text = scrub(f"the call failed with {secret} in the header")
    assert secret not in text and "<redacted>" in text
    assert text.startswith("the call failed with") and text.endswith("in the header")


def test_name_value_pairs_and_bearer_tokens_are_masked() -> None:
    for raw, leaked in (
        ("GEMINI_API_KEY=abc123xyz was set", "abc123xyz"),
        ("password = hunter2hunter2 tried", "hunter2hunter2"),
        ("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig", "eyJhbGciOiJIUzI1NiJ9"),
        ("client_secret=s3cr3t-value-here", "s3cr3t-value-here"),
    ):
        text = scrub(raw)
        assert leaked not in text and "<redacted>" in text, raw


def test_a_long_mixed_token_is_masked_but_a_plain_long_word_and_ids_are_not() -> None:
    mixed = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8"
    assert mixed not in scrub(f"digest {mixed} differs")
    assert scrub("abcdefghijklmnopqrstuvwxyzabcdefghij is a word") == (
        "abcdefghijklmnopqrstuvwxyzabcdefghij is a word"
    )
    ulid = "01JD8Z3X6QK4M7N9P2R5T80001"  # 26 characters: an episode id stays readable
    assert ulid in scrub(f"unknown episode {ulid}")


def test_paths_are_still_masked_and_the_limit_still_applies() -> None:
    assert scrub("cannot read /Users/someone/data/lake/x.parquet now") == "cannot read <path> now"
    long_text = scrub("word " * 400, limit=50)
    assert len(long_text) == 50 and long_text.endswith("…")
    assert scrub("plain text, nothing to hide: top_k=5 and by=['shape']") == (
        "plain text, nothing to hide: top_k=5 and by=['shape']"
    )


def test_sdk_error_message_hint_and_quote_are_scrubbed() -> None:
    secret = SECRETS[0]
    error = SdkError("BadArgument", f"bad value {secret}", f"see /Users/me/x and token={secret}")
    assert secret not in error.message and "<redacted>" in error.message
    assert error.hint is not None and secret not in error.hint and "/Users/" not in error.hint
    assert secret not in quote(secret) and "<redacted>" in quote(secret)
    assert secret not in str(error)


def test_scrub_agrees_with_the_interpreter_scrub_on_the_secret_corpus() -> None:
    for secret in SECRETS:
        sentence = f"failed: {secret} end"
        assert secret not in scrub(sentence) and secret not in scrub_text(sentence)
