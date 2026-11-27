"""Regression tests for rich.cells boundary handling, ZWJ parity, and chop_cells."""

from __future__ import annotations

import io
import random

import pytest

from rich.cells import (
    _split_text,
    cell_len,
    chop_cells,
    set_cell_size,
    split_graphemes,
    split_text,
)
from rich.console import Console
from rich.text import Text


@pytest.mark.parametrize("text", ["x", "xy", "hello", "hello─world", ""])
@pytest.mark.parametrize("pos", [-10, -2, -1, 0])
def test_split_text_non_positive_offset_single_cell(text: str, pos: int) -> None:
    """Non-positive cell_position returns ('', text) even on the single-cell fast path."""
    left, right = split_text(text, pos)
    assert left == ""
    assert right == text
    assert cell_len(left) == 0
    assert cell_len(right) == cell_len(text)


@pytest.mark.parametrize(
    "text", ["", "\x1b", "\u200b", "\u0301", "\ufe0f", "\x1b\u200b"]
)
@pytest.mark.parametrize("pos", [1, 2, 5])
def test_split_text_zero_width_strings_positive_offset(text: str, pos: int) -> None:
    """Zero-width-only strings with positive offsets return (text, '') without ZeroDivisionError."""
    assert split_text(text, pos) == (text, "")
    assert _split_text(text, pos) == (text, "")


@pytest.mark.parametrize("text", ["\x1b", "\u200b", "\u0301", "\ufe0f"])
@pytest.mark.parametrize("pos", [-3, -1, 0])
def test_split_text_zero_width_strings_non_positive_offset(text: str, pos: int) -> None:
    """Zero-width-only strings with non-positive offsets return ('', text)."""
    assert split_text(text, pos) == ("", text)
    assert _split_text(text, pos) == ("", text)


@pytest.mark.parametrize(
    "text,expected_width",
    [
        ("💩", 2),
        ("你好", 4),
        ("👩\u200d🔧", 2),
        ("a\u200b💩", 3),
        ("中文abc", 7),
        ("\u2764\ufe0f", 2),
    ],
)
@pytest.mark.parametrize("extra", [0, 1, 2, 10])
def test_split_text_at_or_beyond_cell_length(
    text: str, expected_width: int, extra: int
) -> None:
    """cell_position >= cell_length returns (text, '') cleanly without IndexError."""
    assert cell_len(text) == expected_width
    pos = expected_width + extra
    assert split_text(text, pos) == (text, "")
    assert _split_text(text, pos) == (text, "")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "x",
        "xy",
        "hello",
        "💩",
        "你好",
        "👩\u200d🔧",
        "a\u200b💩",
        "\u200b",
    ],
)
@pytest.mark.parametrize("total", [-10, -2, -1, 0])
def test_set_cell_size_non_positive_total(text: str, total: int) -> None:
    """Non-positive target width always returns empty string for both ASCII and wide strings."""
    result = set_cell_size(text, total)
    assert result == ""
    assert cell_len(result) == 0


@pytest.mark.parametrize(
    "text,target,version,expected",
    [
        # Under Unicode 4.1.0, U+1F4A9 (💩) and U+1FAF6 (🫶) are narrow (width 1 each)
        ("💩💩", 1, "4.1.0", "💩"),
        ("💩💩", 2, "4.1.0", "💩💩"),
        ("💩💩", 3, "4.1.0", "💩💩 "),
        ("💩💩", 4, "4.1.0", "💩💩  "),
        ("🫶🫶", 1, "4.1.0", "🫶"),
        ("🫶🫶", 2, "4.1.0", "🫶🫶"),
        ("🫶🫶", 3, "4.1.0", "🫶🫶 "),
        # Under Unicode 17.0.0, 💩 and 🫶 are wide (width 2 each)
        ("💩💩", 1, "17.0.0", " "),
        ("💩💩", 2, "17.0.0", "💩"),
        ("💩💩", 3, "17.0.0", "💩 "),
        ("💩💩", 4, "17.0.0", "💩💩"),
        ("🫶🫶", 1, "17.0.0", " "),
        ("🫶🫶", 2, "17.0.0", "🫶"),
        ("🫶🫶", 3, "17.0.0", "🫶 "),
        ("🫶🫶", 4, "17.0.0", "🫶🫶"),
        # U+0487 (Cyrillic combining pokrytie): width 1 in 4.1.0, width 0 in 17.0.0
        ("\u0487", 1, "4.1.0", "\u0487"),
        ("\u0487", 2, "4.1.0", "\u0487 "),
        ("\u0487", 1, "17.0.0", "\u0487 "),
        ("\u0487", 2, "17.0.0", "\u0487  "),
    ],
)
def test_set_cell_size_honors_unicode_version(
    text: str, target: int, version: str, expected: str
) -> None:
    """set_cell_size passes unicode_version to cell_len and matches exact version widths."""
    result = set_cell_size(text, target, unicode_version=version)
    assert result == expected
    assert cell_len(result, unicode_version=version) == target


def _assert_contiguous_spans(text: str, spans: list[tuple[int, int, int]]) -> None:
    if not text:
        assert spans == []
        return
    assert spans[0][0] == 0
    assert spans[-1][1] == len(text)
    for idx, (start, end, width) in enumerate(spans):
        assert start < end
        assert width >= 0
        if idx > 0:
            assert spans[idx - 1][1] == start


@pytest.mark.parametrize(
    "text,expected_width",
    [
        ("\u200d\u200d💩", 2),
        ("\u200d\u200d💩a", 3),
        ("\u200d🔧", 2),
        ("\u200d😀", 2),
        ("\x1b\u200d😀", 2),
        ("\ufe0f\u200d😀", 2),
        ("\u200b\u200d😀", 2),
    ],
)
def test_zwj_leading_and_post_zero_width_parity(text: str, expected_width: int) -> None:
    """Leading, consecutive, and post-zero-width ZWJ stay in parity between cell_len and split_graphemes."""
    spans, total_width = split_graphemes(text)
    assert total_width == expected_width
    assert cell_len(text) == total_width
    assert sum(w for _, _, w in spans) == total_width
    _assert_contiguous_spans(text, spans)

    cropped = set_cell_size(text, 1)
    assert cell_len(cropped) == 1


@pytest.mark.parametrize(
    "text",
    [
        "\u2764\ufe0f\u200d🔥",
        "\U0001f3f3\ufe0f\u200d🌈",
        "\U0001f441\ufe0f\u200d\U0001f5e8\ufe0f",
        "\u26f9\ufe0f\u200d\u2640\ufe0f",
        "👨\u200d👩\u200d👧\u200d👦",
    ],
)
def test_vs16_and_zwj_sequences_are_single_two_cell_spans(text: str) -> None:
    """Valid VS16 + ZWJ emoji sequences remain a single contiguous 2-cell grapheme span."""
    spans, total_width = split_graphemes(text)
    assert spans == [(0, len(text), 2)]
    assert total_width == 2
    assert cell_len(text) == 2


def test_cell_len_and_split_graphemes_randomized_parity() -> None:
    """Seeded randomized strings satisfy cell_len(s) == split_graphemes(s)[1] and span contiguity."""
    rng = random.Random(20261127)
    alphabet = [
        "a",
        "x",
        " ",
        "中",
        "あ",
        "💩",
        "😀",
        "🔧",
        "\u2764",
        "\u200d",
        "\ufe0f",
        "\x1b",
        "\u200b",
        "\u0301",
    ]
    for _ in range(300):
        text = "".join(rng.choices(alphabet, k=rng.randint(0, 12)))
        spans, total_width = split_graphemes(text)
        assert cell_len(text) == total_width
        assert sum(w for _, _, w in spans) == total_width
        _assert_contiguous_spans(text, spans)


@pytest.mark.parametrize("text", ["", "abc", "あいう", "a\u200b💩"])
@pytest.mark.parametrize("width", [0, -1, -5])
def test_chop_cells_non_positive_width_returns_empty(text: str, width: int) -> None:
    """chop_cells with width <= 0 returns [] cleanly without ValueError."""
    assert chop_cells(text, width) == []


@pytest.mark.parametrize(
    "text,expected",
    [
        ("あいう", ["あ", "い", "う"]),
        ("\u200bあいう", ["\u200bあ", "い", "う"]),
        ("💩", ["💩"]),
    ],
)
def test_chop_cells_width_one_wide_chars_no_leading_empty_line(
    text: str, expected: list[str]
) -> None:
    """chop_cells at width=1 emits wide graphemes one per line with no phantom leading ''."""
    lines = chop_cells(text, 1)
    assert lines == expected
    assert "" not in lines


def test_console_width_one_fold_wide_chars_no_phantom_blank_line() -> None:
    """Folding wide CJK text in a 1-column console produces no phantom blank line."""
    console = Console(
        file=io.StringIO(),
        width=1,
        height=25,
        record=True,
        legacy_windows=False,
        _environ={},
    )
    console.print(Text("x あいう", overflow="fold"))
    assert console.export_text() == "x\n \n \n \n"
