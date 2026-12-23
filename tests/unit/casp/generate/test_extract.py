"""``extract_policy``: the first fenced block of the RAW reply, and what is not a block."""

from __future__ import annotations

import pytest

from robosearch.casp.generate import extract_policy
from robosearch.schemas import REPAIR_ERROR_CLASSES

pytestmark = pytest.mark.unit

BODY = "def policy(ctx, objective):\n    return ctx.result(items=[])"


def _block(tag: str = "python", body: str = BODY, fence: str = "```") -> str:
    return f"{fence}{tag}\n{body}\n{fence}"


def test_the_code_between_the_fences_is_the_source_and_line_one_is_its_first_line() -> None:
    got = extract_policy(_block())
    assert got.source == BODY + "\n"
    assert got.error is None and got.fence_found and got.n_blocks == 1
    assert not got.blocks_differ and not got.unterminated and got.outside_chars == 0


@pytest.mark.parametrize(
    "tag", ["python", "Python", "PY", "py", "python3", "policypy", "policy", ""]
)
def test_language_tag_variants_are_accepted(tag: str) -> None:
    assert extract_policy(_block(tag)).source == BODY + "\n"


def test_an_info_string_after_the_tag_is_ignored() -> None:
    assert extract_policy(_block("python title=policy.py")).source == BODY + "\n"


def test_a_block_of_another_language_is_not_a_policy_block() -> None:
    got = extract_policy(_block("json", '{"a": 1}'))
    assert got.source is None and got.error is not None
    assert got.error.code == "NoCodeBlock" and not got.fence_found


def test_a_policy_block_after_a_block_of_another_language_is_found() -> None:
    text = _block("json", "{}") + "\n\n" + _block()
    got = extract_policy(text)
    assert got.source == BODY + "\n" and got.n_blocks == 1
    assert got.outside_chars > 0  # the json block counts as outside text


def test_a_reply_without_a_fence_is_refused_even_if_it_looks_like_code() -> None:
    got = extract_policy(BODY)
    assert got.source is None and got.error is not None
    assert got.error.code == "NoCodeBlock" and got.error.hint
    assert got.error.line is None and not got.fence_found


def test_an_empty_reply_is_no_code_block() -> None:
    got = extract_policy("")
    assert got.error is not None and got.error.code == "NoCodeBlock"


def test_two_blocks_with_the_same_code_are_one_policy() -> None:
    got = extract_policy(_block() + "\n\nagain:\n" + _block())
    assert got.source == BODY + "\n" and got.n_blocks == 2 and not got.blocks_differ


def test_two_blocks_with_different_code_take_the_first_and_say_so() -> None:
    other = "def policy(ctx, objective):\n    return ctx.result(items=[], stop='no_results')"
    got = extract_policy(_block() + "\n\n" + _block(body=other))
    assert got.source == BODY + "\n"
    assert got.n_blocks == 2 and got.blocks_differ


def test_text_outside_the_fence_is_ignored_but_counted() -> None:
    plain = extract_policy(_block())
    wordy = extract_policy("Here is the policy:\n\n" + _block() + "\n\nHope this helps!")
    assert wordy.source == plain.source
    assert wordy.outside_chars == len("Here is the policy:") + len("Hope this helps!")


def test_crlf_and_lone_cr_line_ends_give_the_same_source() -> None:
    lf = extract_policy(_block())
    crlf = extract_policy(_block().replace("\n", "\r\n"))
    cr = extract_policy(_block().replace("\n", "\r"))
    assert crlf.source == lf.source == cr.source
    assert "\r" not in (crlf.source or "")


def test_trailing_blanks_are_trimmed_and_the_source_ends_with_one_newline() -> None:
    got = extract_policy("```python\nx = 1   \n\n\n```")
    assert got.source == "x = 1\n"


def test_leading_blank_lines_are_kept_so_error_lines_match_the_block() -> None:
    got = extract_policy("```python\n\ndef policy(ctx, objective):\n    return 1\n```")
    assert got.source is not None and got.source.splitlines()[2].startswith("    return")


def test_a_longer_fence_can_hold_a_shorter_one() -> None:
    body = BODY + "\n# ```\n# note"
    got = extract_policy("````python\n" + body + "\n````")
    assert got.source == body + "\n"


def test_a_closing_fence_needs_at_least_the_opening_width() -> None:
    got = extract_policy("````python\nx = 1\n```\ny = 2\n````")
    assert got.source == "x = 1\n```\ny = 2\n"


def test_an_indented_fence_of_up_to_three_spaces_counts() -> None:
    got = extract_policy("   ```python\nx = 1\n   ```")
    assert got.source == "x = 1\n"


def test_an_unterminated_fence_of_a_truncated_reply_is_a_truncation_error() -> None:
    cut = "```python\n" + BODY[:30]
    got = extract_policy(cut, "length")
    assert got.source is None and got.error is not None
    assert got.error.code == "TruncatedBlock" and got.error.hint
    assert got.truncated and got.unterminated and got.fence_found


def test_an_unterminated_fence_of_a_finished_reply_is_accepted_as_written() -> None:
    got = extract_policy("```python\n" + BODY, "stop")
    assert got.source == BODY + "\n" and got.unterminated and got.error is None
    assert extract_policy("```python\n" + BODY).source == BODY + "\n"  # finish reason unknown


def test_a_truncated_reply_without_any_fence_is_a_truncation_error_too() -> None:
    got = extract_policy("Sure, here is the", "length")
    assert got.error is not None and got.error.code == "TruncatedBlock"
    assert not got.fence_found


def test_a_closed_block_in_a_truncated_reply_is_still_good() -> None:
    got = extract_policy(_block() + "\n\nand some more text that was cut", "length")
    assert got.source == BODY + "\n" and got.error is None


def test_an_empty_block_is_its_own_error() -> None:
    got = extract_policy("```python\n\n   \n```")
    assert got.source is None and got.error is not None
    assert got.error.code == "EmptyCodeBlock" and got.fence_found


def test_every_extraction_error_has_a_valid_code_and_message() -> None:
    for text, reason in [("x", None), ("x", "length"), ("```python\n```", None)]:
        error = extract_policy(text, reason).error
        assert error is not None and error.message and error.hint
    assert "SyntaxError" in REPAIR_ERROR_CLASSES  # the class under which they are repaired


def test_extraction_is_a_pure_function() -> None:
    text = "intro\n" + _block() + "\noutro"
    assert extract_policy(text) == extract_policy(text)
