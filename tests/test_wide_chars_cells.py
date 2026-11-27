"""Regression tests for rich.cells boundary handling and unicode_version propagation."""

from __future__ import annotations

import pytest

from rich.cells import _split_text, cell_len, set_cell_size, split_text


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
