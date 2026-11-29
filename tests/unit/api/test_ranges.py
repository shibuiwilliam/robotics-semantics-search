"""``api.ranges.parse_range``: RFC 9110 single byte ranges, ignored and unsatisfiable forms."""

from __future__ import annotations

import pytest

from robosearch.api.ranges import ByteRange, RangeNotSatisfiableError, parse_range

pytestmark = pytest.mark.unit

SIZE = 1000


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("bytes=0-0", (0, 0)),
        ("bytes=0-99", (0, 99)),
        ("bytes=100-199", (100, 199)),
        ("bytes=900-", (900, 999)),
        ("bytes=0-", (0, 999)),
        ("bytes=-100", (900, 999)),
        ("bytes=-1", (999, 999)),
        ("bytes=-5000", (0, 999)),  # a suffix longer than the file is the whole file
        ("bytes=990-5000", (990, 999)),  # the end is clamped
        ("bytes=999-999", (999, 999)),
        ("BYTES=10-19", (10, 19)),
        (" bytes = 10-19 ", (10, 19)),
    ],
)
def test_satisfiable_single_ranges(header: str, expected: tuple[int, int]) -> None:
    got = parse_range(header, SIZE)
    assert got == ByteRange(*expected)
    assert got is not None and got.length == expected[1] - expected[0] + 1


@pytest.mark.parametrize("header", [None, "", "   ", "items=0-5", "garbage", "bytes=0-1,5-6"])
def test_ignored_headers_serve_the_whole_file(header: str | None) -> None:
    assert parse_range(header, SIZE) is None


@pytest.mark.parametrize(
    "header",
    [
        "bytes=1000-",
        "bytes=1000-1005",
        "bytes=5000-",
        "bytes=-0",
        "bytes=-",
        "bytes=5-2",
        "bytes=a-b",
    ],
)
def test_unsatisfiable_or_malformed_ranges_raise(header: str) -> None:
    with pytest.raises(RangeNotSatisfiableError):
        parse_range(header, SIZE)


def test_empty_file_has_no_satisfiable_range() -> None:
    for header in ("bytes=0-", "bytes=0-0", "bytes=-1"):
        with pytest.raises(RangeNotSatisfiableError):
            parse_range(header, 0)
    assert parse_range(None, 0) is None


def test_huge_numbers_do_not_overflow() -> None:
    with pytest.raises(RangeNotSatisfiableError):
        parse_range("bytes=99999999999999999999-", SIZE)  # 20 digits: refused by the pattern
    with pytest.raises(RangeNotSatisfiableError):
        parse_range("bytes=9999999999999999999-", SIZE)  # beyond the size


def test_content_range_text() -> None:
    assert ByteRange(5, 9).content_range(100) == "bytes 5-9/100"
