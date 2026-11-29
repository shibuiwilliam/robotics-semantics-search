"""Analyzers, Japanese pre-tokenization and the query/index symmetry (``_local/text.py``)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from robosearch.index._local.text import (
    analyze_sax,
    analyze_text,
    japanese_field_text,
    japanese_tokens,
)


def test_english_analyzer_splits_lowercases_and_does_not_stem() -> None:
    assert analyze_text("FORCE_SPIKE_Z pick-and-place") == [
        "force",
        "spike",
        "z",
        "pick",
        "and",
        "place",
    ]
    # the spike's en_stem turned these into "ur5" and "cylind"
    assert analyze_text("UR5e Cylinder grasping") == ["ur5e", "cylinder", "grasping"]
    assert analyze_text("") == [] and analyze_text("!!! ???") == []


def test_sax_analyzer_is_whitespace_only_and_keeps_case() -> None:
    assert analyze_sax("aaa abc  bca") == ["aaa", "abc", "bca"]
    assert analyze_sax("FLAT_0") == ["FLAT_0"]


def test_japanese_drops_function_words_and_normalises() -> None:
    assert japanese_tokens("力覚スパイク直後に滑った") == ["力", "覚", "スパイク", "直後", "滑る"]
    assert japanese_field_text("Franka が円柱を掴んだ") == "franka 円柱 掴む"
    assert japanese_tokens("") == []
    assert japanese_tokens("、。 ()") == []  # only symbols and blanks


def test_japanese_field_text_is_stable_and_query_side_symmetric() -> None:
    caption = "ロボットが円柱を掴んで持ち上げた"
    assert japanese_field_text(caption) == japanese_field_text(caption)
    # the same pipeline analyses the query: a caption token is found among the query tokens
    assert "円柱" in analyze_text(japanese_field_text("円柱を掴む"))
    assert "円柱" in analyze_text(japanese_field_text(caption))


def test_one_sudachi_tokenizer_per_thread() -> None:
    """A shared sudachipy tokenizer raises 'Tokenizer is already in use' under threads."""
    texts = [f"円柱を{i}回掴んだ" for i in range(200)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(japanese_field_text, texts * 5))
    assert results == [japanese_field_text(t) for t in texts] * 5
