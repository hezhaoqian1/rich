"""Regression tests for rich.cells boundary handling, ZWJ parity, and chop_cells."""

from __future__ import annotations

import functools
import inspect
import io
import os
import pickle
import random
import sys
import threading
import typing
from collections.abc import Iterator, Mapping, MutableMapping
from unittest import mock

import pytest

import rich._unicode_data as unicode_data
from rich import box
from rich._emoji_codes import EMOJI
from rich._unicode_data import _resolve_version
from rich._unicode_data import load as load_unicode_data
from rich._unicode_data._versions import VERSIONS as UNICODE_VERSIONS
from rich.cells import (
    CellTable,
    _cell_len,
    _split_text,
    cached_cell_len,
    cell_len,
    chop_cells,
    get_character_cell_size,
    set_cell_size,
    split_graphemes,
    split_text,
)
from rich.console import Console
from rich.panel import Panel
from rich.progress import SpinnerColumn
from rich.segment import Segment
from rich.table import Table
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


@pytest.mark.parametrize(
    "text,expected_spans,expected_width",
    [
        ("🇺🇸", [(0, 2, 2)], 2),
        ("🇨🇳", [(0, 2, 2)], 2),
        ("🇺🇸🇬🇧", [(0, 2, 2), (2, 4, 2)], 4),
        ("🇺🇸🇺", [(0, 2, 2), (2, 3, 1)], 3),
        ("🇨🇳🇺🇸🇨", [(0, 2, 2), (2, 4, 2), (4, 5, 1)], 5),
    ],
)
def test_regional_indicator_flag_pairs_and_odd_runs(
    text: str, expected_spans: list[tuple[int, int, int]], expected_width: int
) -> None:
    """Regional Indicator pairs stay grouped into 2-cell graphemes, with odd trailing RI width 1."""
    spans, total = split_graphemes(text)
    assert spans == expected_spans
    assert total == expected_width
    assert cell_len(text) == expected_width


@pytest.mark.parametrize(
    "pos,expected_left,expected_right",
    [
        (1, " ", " 🇬🇧"),
        (2, "🇺🇸", "🇬🇧"),
        (3, "🇺🇸 ", " "),
    ],
)
def test_regional_indicator_split_never_forges_new_flag(
    pos: int, expected_left: str, expected_right: str
) -> None:
    """Splitting adjacent flags never leaves half-flags or forms a bogus Singapore '🇸🇬' flag."""
    left, right = split_text("🇺🇸🇬🇧", pos)
    assert (left, right) == (expected_left, expected_right)
    assert "🇸🇬" not in left and "🇸🇬" not in right
    assert cell_len(left) == pos
    assert cell_len(left) + cell_len(right) == 4


def test_panel_width_three_does_not_split_flag_across_lines() -> None:
    """A 3-wide Panel (1-cell interior) replaces a 2-cell flag rather than splitting '🇨'/'🇳'."""
    console = Console(
        file=io.StringIO(),
        width=3,
        height=25,
        record=True,
        legacy_windows=False,
        _environ={},
    )
    console.print(Panel(Text("🇨🇳"), padding=(0, 0), expand=False))
    lines = console.export_text().splitlines()
    assert lines == ["╭─╮", "│ │", "╰─╯"]
    assert all(cell_len(ln) == 3 for ln in lines)


NARROW_EMOJI_MODIFIER_BASES: list[str] = [
    "\u261d\U0001f3fb",  # ☝🏻
    "\u26f9\U0001f3fc",  # ⛹🏼
    "\u270c\U0001f3fd",  # ✌🏽
    "\u270d\U0001f3ff",  # ✍🏿
    "\U0001f3cb\U0001f3fd",  # 🏋🏽
    "\U0001f3cc\U0001f3fd",  # 🏌🏽
    "\U0001f574\U0001f3fb",  # 🕴🏻
    "\U0001f575\U0001f3fd",  # 🕵🏽
    "\U0001f590\U0001f3fe",  # 🖐🏾
]


@pytest.mark.parametrize(
    "text",
    NARROW_EMOJI_MODIFIER_BASES
    + [
        "\u270c\U0001f3fd\ufe0f",  # ✌🏽️
        "\u270c\ufe0f\U0001f3fd",  # ✌️🏽
        "\U0001f3cb\U0001f3fd\u200d\u2642\ufe0f",  # 🏋🏽‍♂️
    ],
)
def test_narrow_emoji_modifier_base_with_skin_tone_is_two_cells(text: str) -> None:
    """All 9 narrow Emoji_Modifier_Base + Fitzpatrick skin-tone sequences measure width 2, single span."""
    spans, total = split_graphemes(text)
    assert spans == [(0, len(text), 2)]
    assert total == 2
    assert cell_len(text) == 2
    assert split_text(text, 1) == (" ", " ")


@pytest.mark.parametrize(
    "text,expected_width",
    [
        ("\u270c\U0001f3fd", 2),
        ("\u261d\U0001f3fb", 2),
        ("\u270c\U0001f3fd\ufe0f", 2),
        ("\u270c\ufe0f\U0001f3fd", 3),
        ("\U0001f3cb\U0001f3fd\u200d\u2642\ufe0f", 2),
    ],
)
def test_narrow_skin_tone_unicode_4_1_0_parity_no_double_widen(
    text: str, expected_width: int
) -> None:
    """Under Unicode 4.1.0, cell_len and split_graphemes stay in parity without double-widening."""
    spans, total = split_graphemes(text, unicode_version="4.1.0")
    assert total == expected_width
    assert cell_len(text, unicode_version="4.1.0") == total
    assert sum(w for _, _, w in spans) == total
    _assert_contiguous_spans(text, spans)


def test_unicode_data_load_cache_bounded_and_nul_width_zero() -> None:
    """_unicode_data.load cache is bounded to maxsize=64 and NUL character width is 0."""
    assert load_unicode_data.cache_info().maxsize == 64
    assert get_character_cell_size("\x00") == 0
    assert cell_len("\x00") == 0


@pytest.mark.parametrize(
    "text",
    [
        "\u270c\ufe0e\U0001f3fd",  # ✌ + VS15 + skin tone
        "\u270c\u200b\U0001f3fd",  # ✌ + ZWSP + skin tone
        "\u270c\u0301\U0001f3fd",  # ✌ + combining acute + skin tone
        "\u261d\x00\U0001f3fb",  # ☝ + NUL + skin tone
    ],
)
def test_intervening_zero_width_blocks_skin_tone_widening(text: str) -> None:
    """Zero-width codepoints between a narrow base and skin tone block widening per UTS #51."""
    assert cell_len(text) == 1
    assert split_graphemes(text) == ([(0, len(text), 1)], 1)
    assert split_text(text, 1) == (text, "")


@pytest.mark.parametrize(
    "text",
    [
        "\u270c\ufe0f\U0001f3fd",  # ✌️🏽
        "\u270c\U0001f3fd\ufe0f",  # ✌🏽️
        "\U0001f3cb\U0001f3fd\u200d\u2642\ufe0f",  # 🏋🏽‍♂️
        "1\ufe0f\u20e3",  # 1️⃣
    ],
)
def test_valid_emoji_modifier_and_keycap_sequences_remain_two_cells(text: str) -> None:
    """Valid VS16, skin-tone, ZWJ, and keycap sequences remain 2-cell atomic graphemes."""
    assert cell_len(text) == 2
    assert split_graphemes(text) == ([(0, len(text), 2)], 2)
    assert split_text(text, 1) == (" ", " ")


def test_skin_tone_widening_gated_by_unicode_version() -> None:
    """Skin-tone widening on narrow Emoji_Modifier_Base requires Unicode >= 9.0.0."""
    assert cell_len("👍\U0001f3fd", "8.0.0") == 1
    for text in ("\u270c\U0001f3fd", "\u261d\U0001f3fb"):
        assert cell_len(text, "8.0.0") == 1
        assert split_graphemes(text, "8.0.0") == ([(0, 2, 1)], 1)

    for version in ("9.0.0", "17.0.0"):
        assert cell_len("\u270c\U0001f3fd", version) == 2
        assert split_graphemes("\u270c\U0001f3fd", version) == ([(0, 2, 2)], 2)


def test_regional_indicator_pairing_gated_by_unicode_version() -> None:
    """Regional Indicator pairing into 2-cell flag spans requires Unicode >= 6.0.0."""
    assert split_graphemes("\U0001f1fa\U0001f1f8", "5.2.0") == (
        [(0, 1, 1), (1, 2, 1)],
        2,
    )
    assert cell_len("\U0001f1fa\U0001f1f8", "5.2.0") == 2

    for version in ("6.0.0", "17.0.0"):
        assert split_graphemes("\U0001f1fa\U0001f1f8", version) == ([(0, 2, 2)], 2)
        assert cell_len("\U0001f1fa\U0001f1f8", version) == 2


def _expected_split_from_graphemes(
    text: str, cell_position: int, unicode_version: str = "auto"
) -> tuple[str, str]:
    """Reference split derived directly from split_graphemes() for streaming parity checks."""
    if cell_position <= 0:
        return "", text
    spans, total = split_graphemes(text, unicode_version)
    if cell_position >= total:
        return text, ""
    col = 0
    for start, end, width in spans:
        if col == cell_position and width > 0:
            return text[:start], text[start:]
        if col + width > cell_position:
            return text[:start] + " ", " " + text[end:]
        col += width
    return text, ""


def test_streaming_split_text_long_mixed_cjk_emoji_parity() -> None:
    """Streaming early-exit _split_text matches split_graphemes on >512-char mixed CJK/emoji strings."""
    unit = "简体中文🚀👩\u200d🔧🇺🇸👍🏽✌🏽\u2764\ufe0f\u200d🔥a\u0301"
    long_text = unit * 28
    assert len(long_text) > 512

    total = cell_len(long_text)
    cuts = [
        1,
        2,
        10,
        40,
        total // 2 - 1,
        total // 2,
        total // 2 + 1,
        total - 2,
        total - 1,
        total,
        total + 1,
    ]
    for cut in cuts:
        left, right = _split_text(long_text, cut)
        assert (left, right) == _expected_split_from_graphemes(long_text, cut)
        assert cell_len(left) == min(cut, total)
        assert cell_len(left) + cell_len(right) == total
        # Ensure Regional Indicator flags are never severed at the boundary
        assert not left.endswith("\U0001f1fa")
        assert not right.startswith("\U0001f1f8")

    # Long pure-CJK Segment (>512 chars) early split at cut=40
    long_cjk = "简体中文表格测试" * 80
    assert len(long_cjk) == 640
    seg_left, seg_right = Segment(long_cjk).split_cells(40)
    assert seg_left.cell_length == 40
    assert seg_left.cell_length + seg_right.cell_length == 1280
    assert seg_left.text == "简体中文表格测试" * 2 + "简体中文"
    assert seg_left.text + seg_right.text == long_cjk


@pytest.mark.parametrize(
    "version",
    ["4.1.0", "5.2.0", "6.0.0", "8.0.0", "9.0.0", "17.0.0"],
)
@pytest.mark.parametrize(
    "text",
    [
        "\u200d💩a",
        "\x1b\u0301ab",
        "\u2764\ufe0fb",
        "\u2764\x00\ufe0f",
        "\U0001f1fa\U0001f1f8\u0301b",
        "\u261d\U0001f3fd",
        "👨\u200d👩\u200d👧\u200d👦x",
    ],
)
def test_streaming_split_text_multi_version_boundary_parity(
    version: str, text: str
) -> None:
    """Streaming _split_text matches split_graphemes and conserves _cell_len across Unicode versions."""
    _, total = split_graphemes(text, version)
    assert _cell_len(text, version) == total

    for cut in range(-1, total + 2):
        left, right = _split_text(text, cut, version)
        assert (left, right) == _expected_split_from_graphemes(text, cut, version)
        expected_left = min(max(0, cut), total)
        assert _cell_len(left, version) == expected_left
        assert _cell_len(left, version) + _cell_len(right, version) == total


def test_cell_len_long_ascii_printable_vs_control_chars() -> None:
    """Long printable ASCII hits the fast path while ASCII control chars stay zero-width."""
    printable = "Abc123 !~-_" * 60
    assert len(printable) == 660
    assert cell_len(printable) == 660
    assert _cell_len(printable, "17.0.0") == 660
    assert split_graphemes(printable)[1] == 660

    for ctrl in ("\x00", "\x1b", "\t", "\x7f", "\n", "\r"):
        long_with_ctrl = ("a" * 300) + ctrl + ("b" * 300)
        assert len(long_with_ctrl) == 601
        assert cell_len(long_with_ctrl) == 600
        assert _cell_len(long_with_ctrl, "17.0.0") == 600
        assert split_graphemes(long_with_ctrl)[1] == 600

        short_with_ctrl = f"abc{ctrl}def"
        assert cell_len(short_with_ctrl) == 6


@pytest.mark.parametrize(
    "sample,expected_spans,expected_width",
    [
        ("🇺🇸\u200d🇬🇧", [(0, 3, 2), (3, 5, 2)], 4),
        ("🇺🇸\u200d🇺🇸", [(0, 3, 2), (3, 5, 2)], 4),
        ("👩\u200d🇺🇸", [(0, 2, 2), (2, 4, 2)], 4),
        ("🇬\u200d🇧", [(0, 2, 1), (2, 3, 1)], 2),
        ("🇺🇸\u200d👩", [(0, 4, 2)], 2),
    ],
)
def test_zwj_regional_indicator_cell_len_graphemes_and_split_parity(
    sample: str, expected_spans: list[tuple[int, int, int]], expected_width: int
) -> None:
    """ZWJ never swallows a following Regional Indicator; cell_len, split_graphemes, _split_text & Segment agree."""
    assert cell_len(sample) == expected_width
    assert _cell_len(sample, "auto") == expected_width
    assert split_graphemes(sample) == (expected_spans, expected_width)

    for cut in range(-1, expected_width + 2):
        expected_pair = _expected_split_from_graphemes(sample, cut)
        left, right = _split_text(sample, cut)
        assert (left, right) == expected_pair
        assert cell_len(left) == min(max(0, cut), expected_width)
        assert cell_len(left) + cell_len(right) == expected_width

        if cut >= 0:
            seg_left, seg_right = Segment(sample).split_cells(cut)
            assert (seg_left.text, seg_right.text) == expected_pair
            assert seg_left.cell_length == min(cut, expected_width)
            assert seg_left.cell_length + seg_right.cell_length == expected_width

    if sample == "🇺🇸\u200d🇬🇧":
        assert _split_text(sample, 2) == ("🇺🇸\u200d", "🇬🇧")
        assert _split_text(sample, 1) == (" ", " 🇬🇧")
        assert _split_text(sample, 3) == ("🇺🇸\u200d ", " ")


@pytest.mark.parametrize(
    "sample,expected_width",
    [
        ("1\u200d2", 1),
        ("1\u200d", 1),
        ("👨\u200d👩\u200d👧\u200d👦", 2),
        ("👩🏽\u200d🔧", 2),
        ("\u2764\ufe0f\u200d🔥", 2),
    ],
)
def test_zwj_non_regional_indicator_sequences_preserved(
    sample: str, expected_width: int
) -> None:
    """Standard non-RI ZWJ sequences and trailing ZWJ preserve exact width without IndexError."""
    assert cell_len(sample) == expected_width
    assert _cell_len(sample, "auto") == expected_width
    _, total = split_graphemes(sample)
    assert total == expected_width

    for cut in range(-1, expected_width + 2):
        left, right = _split_text(sample, cut)
        assert (left, right) == _expected_split_from_graphemes(sample, cut)
        assert cell_len(left) == min(max(0, cut), expected_width)
        assert cell_len(left) + cell_len(right) == expected_width


def test_zwj_regional_indicator_unicode_version_gating_parity() -> None:
    """ZWJ+RI follows pair_regional_indicators gating consistently across _cell_len, split_graphemes, _split_text."""
    sample = "🇺🇸\u200d🇬🇧"

    # Unicode 5.2.0: pair_regional_indicators=False -> consistent width 3 across all 3 functions
    assert cell_len(sample, "5.2.0") == 3
    assert _cell_len(sample, "5.2.0") == 3
    assert split_graphemes(sample, "5.2.0")[1] == 3
    for cut in range(-1, 5):
        left, right = _split_text(sample, cut, "5.2.0")
        assert (left, right) == _expected_split_from_graphemes(sample, cut, "5.2.0")
        assert _cell_len(left, "5.2.0") + _cell_len(right, "5.2.0") == 3

    # Unicode >= 6.0.0: pair_regional_indicators=True -> consistent width 4 across all 3 functions
    for version in ("6.0.0", "17.0.0"):
        assert cell_len(sample, version) == 4
        assert _cell_len(sample, version) == 4
        assert split_graphemes(sample, version) == ([(0, 3, 2), (3, 5, 2)], 4)
        for cut in range(-1, 6):
            left, right = _split_text(sample, cut, version)
            assert (left, right) == _expected_split_from_graphemes(sample, cut, version)
            assert _cell_len(left, version) + _cell_len(right, version) == 4


def test_table_and_panel_render_zwj_flag_pair_uniformly_without_splitting_flags() -> (
    None
):
    """Table and Panel render '中英 🇺🇸\\u200d🇬🇧 测试' with uniform borders and intact flags."""
    sample = "中英 🇺🇸\u200d🇬🇧 测试"
    assert cell_len(sample) == 14

    def _render(renderable: Table | Panel, width: int) -> list[str]:
        con = Console(
            file=io.StringIO(),
            width=width,
            height=25,
            record=True,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            _environ={},
        )
        con.print(renderable)
        return con.export_text(styles=False).splitlines()

    # Panel.fit at standard width
    panel_lines = _render(Panel.fit(sample), width=30)
    assert len(panel_lines) == 3
    assert [cell_len(line) for line in panel_lines] == [18, 18, 18]
    assert sample in panel_lines[1]

    # Table at standard width and narrow wrapping width
    for width in (30, 12):
        table = Table(box=box.SQUARE)
        table.add_column("标志", overflow="fold")
        table.add_row(sample)
        table_lines = _render(table, width=width)
        assert table_lines
        assert len({cell_len(line) for line in table_lines}) == 1
        assert cell_len(table_lines[0]) <= width
        if width == 30:
            assert any(sample in line for line in table_lines)
        # No Regional Indicator pair is ever severed across cell/line boundaries
        for line in table_lines:
            inner = line.strip("│┌┐├┤└┘─ ")
            assert not inner.endswith(("\U0001f1fa", "\U0001f1ec"))
            assert not inner.startswith(("\U0001f1f8", "\U0001f1e7"))


def test_runtime_unicode_version_env_flip_without_cache_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Flipping UNICODE_VERSION at runtime resolves 'auto' live without cache_clear()."""
    rocket = "🚀"
    victory_skin = "\u270c\U0001f3fd"  # ✌🏽
    zwj_flags = "🇺🇸\u200d🇬🇧"
    long_rockets = rocket * 512  # Exercises uncached _cell_len (len >= 512)

    # 1. Warm all "auto" caches under Unicode 17.0.0
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    assert load_unicode_data("auto").unicode_version == "17.0.0"
    assert get_character_cell_size(rocket) == 2
    assert cached_cell_len(rocket) == 2
    assert cell_len(rocket) == 2
    assert cell_len(long_rockets) == 1024
    assert cell_len(victory_skin) == 2
    assert cached_cell_len(victory_skin) == 2
    assert split_graphemes(victory_skin) == ([(0, 2, 2)], 2)
    assert set_cell_size(victory_skin, 1) == " "
    assert cell_len(zwj_flags) == 4
    assert cached_cell_len(zwj_flags) == 4
    assert split_graphemes(zwj_flags) == ([(0, 3, 2), (3, 5, 2)], 4)

    # 2. Switch to Unicode 8.0.0 WITHOUT cache_clear()
    #    In Unicode 8.0.0: U+1F680 (🚀) is width 1 (emoji widened in 9.0.0),
    #    U+1F3FD is width 0 without narrow-base skin-tone widening (✌🏽 -> width 1),
    #    CJK (中) remains width 2, and RI pairs remain width 4.
    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    assert load_unicode_data("auto").unicode_version == "8.0.0"
    assert cell_len(victory_skin) == 1
    assert cached_cell_len(victory_skin) == 1
    assert get_character_cell_size(rocket) == 1
    assert cell_len(rocket) == 1
    assert cell_len(long_rockets) == 512
    assert get_character_cell_size("中") == 2
    assert split_graphemes(victory_skin) == ([(0, 2, 1)], 1)
    assert set_cell_size(victory_skin, 1) == victory_skin
    assert cell_len(zwj_flags) == 4

    # 3. Switch to Unicode 5.2.0 WITHOUT cache_clear()
    #    In Unicode 5.2.0: 🚀 is width 1 and pre-RI pairing makes 🇺🇸\u200d🇬🇧 width 3.
    monkeypatch.setenv("UNICODE_VERSION", "5.2.0")
    assert load_unicode_data("auto").unicode_version == "5.2.0"
    assert cell_len(rocket) == 1
    assert cached_cell_len(rocket) == 1
    assert get_character_cell_size(rocket) == 1
    assert cell_len(long_rockets) == 512
    assert cell_len(zwj_flags) == 3
    assert cached_cell_len(zwj_flags) == 3
    assert split_graphemes(zwj_flags) == ([(0, 1, 1), (1, 4, 1), (4, 5, 1)], 3)
    assert set_cell_size(rocket, 1) == rocket

    # 4. Switch back to Unicode 17.0.0 WITHOUT cache_clear()
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    assert load_unicode_data("auto").unicode_version == "17.0.0"
    assert cell_len(rocket) == 2
    assert get_character_cell_size(rocket) == 2
    assert cell_len(long_rockets) == 1024
    assert cell_len(victory_skin) == 2
    assert set_cell_size(victory_skin, 1) == " "
    assert cell_len(zwj_flags) == 4
    assert split_graphemes(zwj_flags) == ([(0, 3, 2), (3, 5, 2)], 4)

    # 5. Flip to 5.2.0 then unset UNICODE_VERSION -> resolves live back to latest (17.0.0)
    monkeypatch.setenv("UNICODE_VERSION", "5.2.0")
    assert cell_len(zwj_flags) == 3
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    assert load_unicode_data("auto").unicode_version == "17.0.0"
    assert cell_len(rocket) == 2
    assert cell_len(zwj_flags) == 4


def test_unicode_version_env_invalid_and_uncanonicalized_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid/uncanonicalized UNICODE_VERSION env values resolve consistently across all APIs."""
    rocket = "🚀"
    victory_skin = "\u270c\U0001f3fd"
    zwj_flags = "🇺🇸\u200d🇬🇧"

    # Warm "auto" under 5.2.0 so stale caches cannot accidentally masquerade as 17.0.0
    monkeypatch.setenv("UNICODE_VERSION", "5.2.0")
    assert load_unicode_data("auto").unicode_version == "5.2.0"
    assert get_character_cell_size(rocket) == 1
    assert cell_len(rocket) == 1
    assert cell_len(zwj_flags) == 3

    # Invalid / meta env values must all fall back consistently to "latest" (17.0.0)
    for bad_env in ("invalid-999", "", "auto", "latest"):
        monkeypatch.setenv("UNICODE_VERSION", bad_env)
        assert load_unicode_data("auto").unicode_version == "17.0.0"
        assert get_character_cell_size(rocket) == 2
        assert cell_len(rocket) == 2
        assert cell_len(victory_skin) == 2
        assert cell_len(zwj_flags) == 4
        assert split_graphemes(zwj_flags) == ([(0, 3, 2), (3, 5, 2)], 4)
        assert set_cell_size(victory_skin, 1) == " "
        assert Segment(rocket).cell_length == 2
        assert Segment(rocket).split_cells(1) == (Segment(" "), Segment(" "))
        assert Segment(zwj_flags).cell_length == 4
        assert Segment(zwj_flags).split_cells(2) == (
            Segment("🇺🇸\u200d"),
            Segment("🇬🇧"),
        )

    # Uncanonicalized valid version strings also resolve consistently without cache_clear()
    monkeypatch.setenv("UNICODE_VERSION", "8.0")
    assert load_unicode_data("auto").unicode_version == "8.0.0"
    assert cell_len(victory_skin) == 1
    assert Segment(victory_skin).cell_length == 1
    assert Segment(victory_skin).split_cells(1) == (Segment(victory_skin), Segment(""))

    monkeypatch.setenv("UNICODE_VERSION", "5.2")
    assert load_unicode_data("auto").unicode_version == "5.2.0"
    assert cell_len(zwj_flags) == 3
    assert Segment(zwj_flags).cell_length == 3

    monkeypatch.setenv("UNICODE_VERSION", "99.0.0")
    assert load_unicode_data("auto").unicode_version == "17.0.0"
    assert cell_len(rocket) == 2
    assert Segment(rocket).cell_length == 2


def test_unicode_width_caches_api_and_boundedness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """load, cached_cell_len, and get_character_cell_size preserve function identity, cache API, and bounds."""
    cached_fns = (
        (load_unicode_data, 64),
        (get_character_cell_size, 4096),
        (cached_cell_len, 4096),
    )
    for fn, expected_maxsize in cached_fns:
        assert inspect.isfunction(fn)
        assert fn.__doc__ is not None and "Args:" in fn.__doc__
        assert pickle.loads(pickle.dumps(fn)) is fn
        assert getattr(fn, "cache_info")().maxsize == expected_maxsize
        assert getattr(fn, "cache_parameters")()["maxsize"] == expected_maxsize

    assert (
        len(typing.get_type_hints(load_unicode_data, localns={"CellTable": CellTable}))
        > 0
    )
    assert len(typing.get_type_hints(get_character_cell_size)) > 0
    assert len(typing.get_type_hints(cached_cell_len)) > 0

    for fn, _ in cached_fns:
        getattr(fn, "cache_clear")()
        assert getattr(fn, "cache_info")().currsize == 0

    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    assert load_unicode_data("auto").unicode_version == "17.0.0"
    assert load_unicode_data("auto").unicode_version == "17.0.0"
    assert cached_cell_len("🚀") == 2
    assert cached_cell_len("🚀") == 2
    assert get_character_cell_size("🚀") == 2
    assert get_character_cell_size("🚀") == 2

    load_info = getattr(load_unicode_data, "cache_info")()
    cell_info = getattr(cached_cell_len, "cache_info")()
    char_info = getattr(get_character_cell_size, "cache_info")()

    assert 1 <= load_info.currsize <= 64 and load_info.hits >= 1
    assert 1 <= cell_info.currsize <= 4096 and cell_info.hits >= 1
    assert 1 <= char_info.currsize <= 4096 and char_info.hits >= 1

    # Distinct invalid env values stay bounded and consistently resolve to latest (17.0.0)
    for i in range(80):
        monkeypatch.setenv("UNICODE_VERSION", f"invalid-{i}")
        assert load_unicode_data("auto").unicode_version == "17.0.0"
        assert cached_cell_len("🚀") == 2
        assert get_character_cell_size("🚀") == 2

    for fn, expected_maxsize in cached_fns:
        info = getattr(fn, "cache_info")()
        assert info.maxsize == expected_maxsize
        assert info.currsize <= expected_maxsize
        getattr(fn, "cache_clear")()
        assert getattr(fn, "cache_info")().currsize == 0


def test_zwj_ellipsis_truncate_table_and_panel_render() -> None:
    """ZWJ never swallows U+2026 ellipsis in Text.truncate, Table, or Panel borders."""
    truncated = Text("🇺🇸\u200d🇬🇧")
    truncated.truncate(3, overflow="ellipsis")
    assert truncated.plain == "🇺🇸\u200d…"
    assert cell_len(truncated.plain) == 3

    def _render(renderable: Table | Panel, width: int = 20) -> list[str]:
        con = Console(
            file=io.StringIO(),
            width=width,
            height=25,
            record=True,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            _environ={},
        )
        con.print(renderable)
        return con.export_text(styles=False).splitlines()

    # Borderless width=3 Table (default overflow="ellipsis"): zero extra padding space
    table_bare = Table(
        width=3, show_header=False, show_edge=False, pad_edge=False, padding=(0, 0)
    )
    table_bare.add_column()
    table_bare.add_row("🇺🇸\u200d🇬🇧")
    bare_lines = _render(table_bare)
    assert bare_lines == ["🇺🇸\u200d…"]
    assert cell_len(bare_lines[0]) == 3

    # Fresh local ASCII box (upstream tests/test_table.py mutates global box.ASCII)
    ascii_box = box.Box(
        "+--+\n| ||\n|-+|\n| ||\n|-+|\n|-+|\n| ||\n+--+\n",
        ascii=True,
    )

    # Boxed 3-cell column Tables (SQUARE and ASCII): zero extra padding space before border
    for table_box, expected_lines in (
        (box.SQUARE, ["┌───┐", "│🇺🇸\u200d…│", "└───┘"]),
        (ascii_box, ["+---+", "|🇺🇸\u200d…|", "+---+"]),
    ):
        tbl = Table(box=table_box, padding=(0, 0), show_header=False)
        tbl.add_column(width=3)
        tbl.add_row("🇺🇸\u200d🇬🇧")
        lines = _render(tbl)
        assert lines == expected_lines
        assert [cell_len(line) for line in lines] == [5, 5, 5]

    # ASCII border adjacent to trailing ZWJ stays 4 cells wide
    tbl_trailing_zwj = Table(box=ascii_box, padding=(0, 0), show_header=False)
    tbl_trailing_zwj.add_column()
    tbl_trailing_zwj.add_row("🇺🇸\u200d")
    trailing_lines = _render(tbl_trailing_zwj)
    assert trailing_lines == ["+--+", "|🇺🇸\u200d|", "+--+"]
    assert [cell_len(line) for line in trailing_lines] == [4, 4, 4]

    # Panel(width=8) truncates padded title " 🇺🇸\u200d🇬🇧 " to 4 cells " 🇺🇸\u200d…"
    # wrapped by "╭─" + "─╮" -> exact 8 cells "╭─ 🇺🇸\u200d…─╮" (NOT 9-cell "╭─ 🇺🇸\u200d…──╮")
    panel_8_lines = _render(
        Panel("OK", title=Text("🇺🇸\u200d🇬🇧", overflow="ellipsis"), width=8)
    )
    assert panel_8_lines == ["╭─ 🇺🇸\u200d…─╮", "│ OK   │", "╰──────╯"]
    assert [cell_len(line) for line in panel_8_lines] == [8, 8, 8]

    # Panel(width=9) with full 3-cell title "🇺🇸\u200d…" -> exact 9 cells "╭─ 🇺🇸\u200d… ─╮"
    panel_9_lines = _render(Panel("OK", title=Text("🇺🇸\u200d…"), width=9))
    assert panel_9_lines == ["╭─ 🇺🇸\u200d… ─╮", "│ OK    │", "╰───────╯"]
    assert [cell_len(line) for line in panel_9_lines] == [9, 9, 9]


@pytest.mark.parametrize(
    "text,expected_width",
    [
        # Ellipsis
        ("🇺🇸\u200d…", 3),
        # CJK / Kana / Hangul / Fullwidth punctuation
        ("🇺🇸\u200d中", 4),
        ("🇺🇸\u200dあ", 4),
        ("🇺🇸\u200d한", 4),
        ("🇺🇸\u200d，", 4),
        ("🇺🇸\u200d！", 4),
        # Unicode & ASCII whitespace
        ("a\u200d\u3000", 3),
        ("a\u200d\xa0", 2),
        ("🇺🇸\u200d ", 3),
        # Box drawing & block elements
        ("🇺🇸\u200d│", 3),
        ("🇺🇸\u200d─", 3),
        ("🇺🇸\u200d▌", 3),
        # ASCII borders & punctuation
        ("|🇺🇸\u200d|", 4),
        ("🇺🇸\u200d+", 3),
        ("🇺🇸\u200d-", 3),
        ("🇺🇸\u200d=", 3),
        # ASCII & C1 controls (not swallowed by ZWJ; control breaks VS16 widening)
        ("🇺🇸\u200d\t", 2),
        ("🇺🇸\u200d\n", 2),
        ("🇺🇸\u200d\x1b", 2),
        ("🇺🇸\u200d\x85", 2),
        ("\u2764\u200d\t\ufe0f", 1),
        ("\u2764\u200d\x1b\ufe0f", 1),
        ("\u2764\u200d\x85\ufe0f", 1),
    ],
)
def test_zwj_non_joinable_chars_four_way_parity(text: str, expected_width: int) -> None:
    """Non-joinable chars after ZWJ stay in strict parity across cell_len, split_graphemes, _split_text & set_cell_size."""
    assert cell_len(text) == expected_width
    assert _cell_len(text, "17.0.0") == expected_width

    spans, total_width = split_graphemes(text)
    assert total_width == expected_width
    assert sum(w for _, _, w in spans) == expected_width
    _assert_contiguous_spans(text, spans)

    for cut in range(-1, expected_width + 2):
        left, right = _split_text(text, cut)
        assert (left, right) == _expected_split_from_graphemes(text, cut)
        assert cell_len(left) == min(max(0, cut), expected_width)
        assert cell_len(left) + cell_len(right) == expected_width

    for target in range(0, expected_width + 3):
        sized = set_cell_size(text, target)
        assert cell_len(sized) == target


RGI_ZWJ_EMOJI_SEQUENCES: tuple[str, ...] = (
    "👩\u200d🔧",  # 👩‍🔧
    "👨\u200d👩\u200d👧\u200d👦",  # 👨‍👩‍👧‍👦
    "\u2764\ufe0f\u200d🔥",  # ❤️‍🔥
    "\u26f9\ufe0f\u200d\u2640\ufe0f",  # ⛹️‍♀️
    "🏋🏽\u200d\u2642\ufe0f",  # 🏋🏽‍♂️
    "🏴\u200d☠\ufe0f",  # 🏴‍☠️
    "🏳\ufe0f\u200d🌈",  # 🏳️‍🌈
    "🏳\ufe0f\u200d⚧\ufe0f",  # 🏳️‍⚧️
    "👁\ufe0f\u200d🗨\ufe0f",  # 👁️‍🗨️
    "🐕\u200d🦺",  # 🐕‍🦺
    "🐻\u200d❄\ufe0f",  # 🐻‍❄️
    "🐦\u200d⬛",  # 🐦‍⬛
    "🍋\u200d🟩",  # 🍋‍🟩
    "🍄\u200d🟫",  # 🍄‍🟫
    "🙂\u200d↔\ufe0f",  # 🙂‍↔️
    "🙂\u200d↕\ufe0f",  # 🙂‍↕️
    "🧑\u200d🧑\u200d🧒\u200d🧒",  # 🧑‍🧑‍🧒‍🧒
    "👩\u200d\u2764\ufe0f\u200d💋\u200d👨",  # 👩‍❤️‍💋‍👨
)


@pytest.mark.parametrize(
    "sequence,expected_width",
    [(seq, 2) for seq in RGI_ZWJ_EMOJI_SEQUENCES]
    + [
        ("1\u200d2", 1),
        ("👩\u200d\u200d🔧", 4),
    ],
)
def test_rgi_zwj_emoji_and_locked_zwj_sequences_parity(
    sequence: str, expected_width: int
) -> None:
    """All 18 RGI ZWJ emoji sequences plus locked '1\\u200d2' and double-ZWJ preserve exact widths and splits."""
    assert cell_len(sequence) == expected_width
    assert _cell_len(sequence, "17.0.0") == expected_width

    spans, total_width = split_graphemes(sequence)
    assert total_width == expected_width
    assert sum(w for _, _, w in spans) == expected_width
    _assert_contiguous_spans(sequence, spans)
    if expected_width <= 2:
        assert spans == [(0, len(sequence), expected_width)]
    else:
        assert spans == [(0, 3, 2), (3, 4, 2)]

    for cut in range(-1, expected_width + 2):
        left, right = _split_text(sequence, cut)
        assert (left, right) == _expected_split_from_graphemes(sequence, cut)
        assert cell_len(left) == min(max(0, cut), expected_width)
        assert cell_len(left) + cell_len(right) == expected_width

    if expected_width == 2:
        assert _split_text(sequence, 1) == (" ", " ")


@pytest.mark.parametrize(
    "text,expected_end",
    [
        # Kill-on-revert retroactive-widening cases (width 2 before Fix #4 -> width 1)
        ("\u270c\u200d\u200d\U0001f3fd", 4),  # ✌\u200d\u200d🏽
        ("\u270c\u200d1\U0001f3fd", 4),  # ✌\u200d1🏽
        ("\u2764\u200d1\ufe0f", 4),  # ❤\u200d1️
        ("\u2764\u200d\u200d\ufe0f", 4),  # ❤\u200d\u200d️
        ("\u2764\u200d\ufe0f\ufe0f", 4),  # ❤\u200d️️
        # Sanity cases (direct modifier / VS16 right after ZWJ)
        ("\u270c\u200d\U0001f3fd", 3),  # ✌\u200d🏽
        ("\u2764\u200d\ufe0f", 3),  # ❤\u200d️
    ],
)
def test_zwj_clears_last_measured_character_no_retroactive_widening(
    text: str, expected_end: int
) -> None:
    """ZWJ clears last_measured_character so later VS16/skin-tone modifiers cannot retroactively widen."""
    assert cell_len(text) == 1
    assert _cell_len(text, "17.0.0") == 1
    assert split_graphemes(text) == ([(0, expected_end, 1)], 1)

    for cut in range(-1, 4):
        left, right = _split_text(text, cut)
        assert (left, right) == _expected_split_from_graphemes(text, cut)
        assert cell_len(left) == min(max(0, cut), 1)
        assert cell_len(left) + cell_len(right) == 1
    assert _split_text(text, 1) == (text, "")

    assert set_cell_size(text, 0) == ""
    assert set_cell_size(text, 1) == text
    assert set_cell_size(text, 2) == f"{text} "


@pytest.mark.parametrize(
    "sequence",
    [
        "\u2764\ufe0f\u200d🔥",  # ❤️‍🔥
        "\u2764\ufe0f\u200d🩹",  # ❤️‍🩹
        "\u26f9\ufe0f\u200d\u2640\ufe0f",  # ⛹️‍♀️
        "\u26f9\U0001f3fd\u200d\u2640\ufe0f",  # ⛹🏽‍♀️
        "\U0001f3cb\ufe0f\u200d\u2642\ufe0f",  # 🏋️‍♂️
        "\U0001f3cb\U0001f3fd\u200d\u2642\ufe0f",  # 🏋🏽‍♂️
        "\U0001f3f3\ufe0f\u200d🌈",  # 🏳️‍🌈
        "\U0001f3f3\ufe0f\u200d\u26a7\ufe0f",  # 🏳️‍⚧️
        "\U0001f441\ufe0f\u200d\U0001f5e8\ufe0f",  # 👁️‍🗨️
        "\u26d3\ufe0f\u200d💥",  # ⛓️‍💥
    ],
)
def test_narrow_base_rgi_zwj_emojis_remain_two_cells(sequence: str) -> None:
    """Narrow-base RGI ZWJ emojis widened by VS16 or skin tone before ZWJ remain 2 cells."""
    assert cell_len(sequence) == 2
    assert _cell_len(sequence, "17.0.0") == 2
    assert split_graphemes(sequence) == ([(0, len(sequence), 2)], 2)
    assert _split_text(sequence, 1) == (" ", " ")
    for cut in range(-1, 4):
        left, right = _split_text(sequence, cut)
        assert (left, right) == _expected_split_from_graphemes(sequence, cut)
        assert cell_len(left) == min(max(0, cut), 2)
        assert cell_len(left) + cell_len(right) == 2
    assert set_cell_size(sequence, 1) == " "
    assert set_cell_size(sequence, 2) == sequence


UNQUALIFIED_NARROW_BASE_ZWJ_EMOJIS: tuple[str, ...] = (
    "\U0001f575\u200d\u2640\ufe0f",  # Woman Detective unqualified
    "\U0001f575\u200d\u2642\ufe0f",  # Man Detective unqualified
    "\u26f9\u200d\u2640\ufe0f",  # Woman Bouncing Ball unqualified
    "\u26f9\u200d\u2642\ufe0f",  # Man Bouncing Ball unqualified
    "\U0001f3cb\u200d\u2640\ufe0f",  # Woman Lifting Weights unqualified
    "\U0001f3cb\u200d\u2642\ufe0f",  # Man Lifting Weights unqualified
    "\U0001f3cc\u200d\u2640\ufe0f",  # Woman Golfing unqualified
    "\U0001f3cc\u200d\u2642\ufe0f",  # Man Golfing unqualified
    "\U0001f441\u200d\U0001f5e8\ufe0f",  # Eye in Speech Bubble unqualified
    "\U0001f3f3\u200d\u26a7\ufe0f",  # Transgender Flag unqualified
)


@pytest.mark.parametrize("sequence", UNQUALIFIED_NARROW_BASE_ZWJ_EMOJIS)
def test_unqualified_narrow_base_zwj_emojis_width_and_split_parity(
    sequence: str,
) -> None:
    """All 10 unqualified narrow-base ZWJ emoji sequences measure width 2 with full API parity."""
    assert cell_len(sequence) == 2
    assert cached_cell_len(sequence) == 2
    assert _cell_len(sequence, "17.0.0") == 2
    # Exercise uncached long-string _cell_len path (len >= 512)
    long_seq = sequence * 130
    assert len(long_seq) >= 512
    assert cell_len(long_seq) == 260

    assert split_graphemes(sequence) == ([(0, len(sequence), 2)], 2)
    assert split_text(sequence, 1) == (" ", " ")
    assert _split_text(sequence, 1) == (" ", " ")

    for sample, expected_width in ((sequence, 2), (f"a{sequence}b", 4)):
        spans, total = split_graphemes(sample)
        assert total == expected_width
        assert cell_len(sample) == expected_width
        _assert_contiguous_spans(sample, spans)
        for cut in range(-1, expected_width + 2):
            expected_pair = _expected_split_from_graphemes(sample, cut)
            left, right = split_text(sample, cut)
            assert (left, right) == expected_pair
            assert _split_text(sample, cut) == expected_pair
            assert cell_len(left) == min(max(0, cut), expected_width)
            assert cell_len(left) + cell_len(right) == expected_width

    assert set_cell_size(sequence, 0) == ""
    assert set_cell_size(sequence, 1) == " "
    assert set_cell_size(sequence, 2) == sequence
    assert set_cell_size(sequence, 3) == f"{sequence} "

    assert chop_cells(sequence, 1) == [sequence]
    assert chop_cells(sequence, 2) == [sequence]
    assert chop_cells(f"{sequence}{sequence}", 2) == [sequence, sequence]
    assert chop_cells(f"a{sequence}b", 2) == ["a", sequence, "b"]
    assert chop_cells(f"a{sequence}b", 3) == [f"a{sequence}", "b"]


def test_unqualified_narrow_base_zwj_emojis_panel_and_table_alignment() -> None:
    """Panel and Table borders align identically for unqualified and fully-qualified narrow-base ZWJ emojis."""

    def _render(renderable: Table | Panel, width: int = 40) -> list[str]:
        con = Console(
            file=io.StringIO(),
            width=width,
            height=40,
            record=True,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            _environ={},
        )
        con.print(renderable)
        return con.export_text(styles=False).splitlines()

    all_ten = " ".join(UNQUALIFIED_NARROW_BASE_ZWJ_EMOJIS)
    assert cell_len(all_ten) == 29  # 10 * 2 + 9 spaces

    panel_lines = _render(Panel.fit(all_ten), width=40)
    assert len(panel_lines) == 3
    assert [cell_len(line) for line in panel_lines] == [33, 33, 33]
    assert all_ten in panel_lines[1]

    table = Table(box=box.SQUARE, show_header=True)
    table.add_column("Unqualified")
    table.add_column("Qualified")
    for unq in UNQUALIFIED_NARROW_BASE_ZWJ_EMOJIS:
        rgi = unq[0] + "\ufe0f" + unq[1:]
        assert cell_len(unq) == cell_len(rgi) == 2
        table.add_row(f"{unq} OK", f"{rgi} OK")

    table_lines = _render(table, width=40)
    assert len(table_lines) == 14  # top + header + sep + 10 rows + bottom
    line_widths = {cell_len(line) for line in table_lines}
    assert len(line_widths) == 1
    # Every data row aligns columns identically for unqualified vs qualified pairs
    for line in table_lines[3:-1]:
        assert line.startswith("│") and line.endswith("│")
        assert cell_len(line) == cell_len(table_lines[0])


def test_unqualified_narrow_base_zwj_all_unicode_versions_and_gating() -> None:
    """All 10 unqualified narrow-base ZWJ sequences maintain 21-version parity while preserving 8.0.0 vs 9.0.0+ gating."""
    # narrow_to_wide holds all 213 VS16 codepoints across all 21 Unicode tables (4.1.0..17.0.0),
    # matching direct VS16 and fully-qualified RGI narrow-base ZWJ behavior.
    for version in UNICODE_VERSIONS:
        for seq in UNQUALIFIED_NARROW_BASE_ZWJ_EMOJIS:
            assert _cell_len(seq, version) == 2
            assert cell_len(seq, version) == 2
            spans, total = split_graphemes(seq, version)
            assert (spans, total) == ([(0, len(seq), 2)], 2)
            for cut in (-1, 0, 1, 2, 3):
                left, right = _split_text(seq, cut, version)
                assert (left, right) == _expected_split_from_graphemes(
                    seq, cut, version
                )
                assert _cell_len(left, version) == min(max(0, cut), 2)
                assert _cell_len(left, version) + _cell_len(right, version) == 2
            assert set_cell_size(seq, 1, version) == " "
            assert set_cell_size(seq, 2, version) == seq
            assert chop_cells(seq, 1, version) == [seq]

    # Narrow-base skin-tone ZWJ sequences MUST remain gated at 8.0.0 (width 1) vs 9.0.0..17.0.0 (width 2),
    # and 4.1.0 (width 2 = base 1 + unallocated skin tone 1, no widening to 3).
    skin_tone_zwj_sequences = (
        "\U0001f575\U0001f3fd\u200d\u2640\ufe0f",  # 🕵🏽‍♀️
        "\u26f9\U0001f3fd\u200d\u2640\ufe0f",  # ⛹🏽‍♀️
        "\U0001f3cb\U0001f3fd\u200d\u2642\ufe0f",  # 🏋🏽‍♂️
        "\U0001f3cc\U0001f3fd\u200d\u2642\ufe0f",  # 🏌🏽‍♂️
    )
    for seq in skin_tone_zwj_sequences:
        assert _cell_len(seq, "8.0.0") == 1
        assert split_graphemes(seq, "8.0.0") == ([(0, len(seq), 1)], 1)
        assert _split_text(seq, 1, "8.0.0") == (seq, "")

        assert _cell_len(seq, "4.1.0") == 2
        assert split_graphemes(seq, "4.1.0") == ([(0, 1, 1), (1, len(seq), 1)], 2)
        assert _split_text(seq, 1, "4.1.0") == (seq[:1], seq[1:])

        for version in ("9.0.0", "13.0.0", "17.0.0"):
            assert _cell_len(seq, version) == 2
            assert split_graphemes(seq, version) == ([(0, len(seq), 2)], 2)
            assert _split_text(seq, 1, version) == (" ", " ")

    # Wide-base ZWJ + narrow_to_wide + VS16 sequences MUST stay width 1 on 8.0.0 vs width 2 on 9.0.0..17.0.0.
    wide_base_zwj_vs16_sequences = (
        "\U0001f468\u200d\u2695\ufe0f",  # 👨‍⚕️
        "\U0001f3f4\u200d\u2620\ufe0f",  # 🏴‍☠️
        "\U0001f43b\u200d\u2744\ufe0f",  # 🐻‍❄️
        "\U0001f642\u200d\u2194\ufe0f",  # 🙂‍↔️
    )
    for seq in wide_base_zwj_vs16_sequences:
        assert _cell_len(seq, "8.0.0") == 1
        assert split_graphemes(seq, "8.0.0") == ([(0, len(seq), 1)], 1)
        assert _split_text(seq, 1, "8.0.0") == (seq, "")
        for version in ("9.0.0", "15.1.0", "17.0.0"):
            assert _cell_len(seq, version) == 2
            assert split_graphemes(seq, version) == ([(0, len(seq), 2)], 2)
            assert _split_text(seq, 1, version) == (" ", " ")


@pytest.mark.parametrize(
    "text,expected_spans,expected_width",
    [
        # Non-emoji / ASCII / intervening zero-width / post-ZWJ skin-tone guards stay width 1
        ("!\u200da\ufe0f", [(0, 4, 1)], 1),
        ("#\u200dx\ufe0f", [(0, 4, 1)], 1),
        ("a\u200d\u2764\ufe0f", [(0, 4, 1)], 1),
        ("\u2764\u200da\ufe0f", [(0, 4, 1)], 1),
        ("1\u200d2\ufe0f", [(0, 4, 1)], 1),
        ("1\u200d\u2640\ufe0f", [(0, 4, 1)], 1),
        ("\U0001f575\u200d1\ufe0f", [(0, 4, 1)], 1),
        ("\u270c\u200d\u26f9\U0001f3fd", [(0, 4, 1)], 1),
        ("\U0001f575\u200d\u2640\U0001f3fd", [(0, 4, 1)], 1),
        ("\U0001f575\u200b\u200d\u2640\ufe0f", [(0, 5, 1)], 1),
        ("\U0001f575\u200d\u2640\u200b\ufe0f", [(0, 5, 1)], 1),
        ("\U0001f575\u200d\u2640\ufe0e\ufe0f", [(0, 5, 1)], 1),
        ("\U0001f575\u200d\u2640", [(0, 3, 1)], 1),
        # No double-widening to 3 on repeated VS16, trailing skin tone, chained ZWJ, or RI + ZWJ
        ("\U0001f575\u200d\u2640\ufe0f\ufe0f", [(0, 5, 2)], 2),
        ("\U0001f575\u200d\u2640\ufe0f\U0001f3fd", [(0, 5, 2)], 2),
        ("\U0001f575\u200d\u2640\ufe0f\u200d\u2642\ufe0f", [(0, 7, 2)], 2),
        ("\U0001f575\u200d\u2640\u200d\u2642\ufe0f", [(0, 6, 2)], 2),
        ("\U0001f1fa\U0001f1f8\u200d\u2640\ufe0f", [(0, 5, 2)], 2),
        # Leading ZWJ and double ZWJ boundaries
        ("\u200d\u2640\ufe0f", [(0, 1, 0), (1, 3, 2)], 2),
        ("\U0001f575\u200d\u200d\u2640\ufe0f", [(0, 3, 1), (3, 5, 2)], 3),
    ],
)
def test_zwj_vs16_edge_cases_guards_and_no_double_widening(
    text: str,
    expected_spans: list[tuple[int, int, int]],
    expected_width: int,
) -> None:
    """ZWJ+VS16 widening blocks non-emoji/ASCII/intervening-ZW/skin-tone leakage and never double-widens."""
    assert cell_len(text) == expected_width
    assert _cell_len(text, "17.0.0") == expected_width
    assert split_graphemes(text) == (expected_spans, expected_width)

    for cut in range(-1, expected_width + 2):
        left, right = _split_text(text, cut)
        assert (left, right) == _expected_split_from_graphemes(text, cut)
        assert cell_len(left) == min(max(0, cut), expected_width)
        assert cell_len(left) + cell_len(right) == expected_width


def test_all_rgi_zwj_emojis_in_emoji_catalog_width_two() -> None:
    """Every ZWJ emoji in rich._emoji_codes.EMOJI measures width 2 with full split parity."""
    zwj_emojis = sorted({value for value in EMOJI.values() if "\u200d" in value})
    assert len(zwj_emojis) == 718
    for seq in zwj_emojis:
        assert cell_len(seq) == 2
        assert _cell_len(seq, "17.0.0") == 2
        assert split_graphemes(seq) == ([(0, len(seq), 2)], 2)
        assert _split_text(seq, 1) == (" ", " ")


class _CustomReadOnlyEnv(Mapping[str, str]):
    """Minimal read-only Mapping without _data to exercise the fallback lookup path."""

    def __init__(self, values: dict[str, str]) -> None:
        self._values = dict(values)

    def __getitem__(self, key: str) -> str:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)


def test_unicode_version_env_fast_path_skips_encodekey(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Intact os.environ resolves UNICODE_VERSION via _data without calling its configured encodekey."""
    if not hasattr(os.environ, "_data") or not hasattr(os.environ, "encodekey"):
        pytest.skip("Platform os.environ does not expose _Environ._data/encodekey")

    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    calls = 0
    orig_encodekey = os.environ.encodekey

    def spy_encodekey(key: str) -> str | bytes:
        nonlocal calls
        calls += 1
        return orig_encodekey(key)

    try:
        with monkeypatch.context() as mp:
            mp.setattr(os.environ, "encodekey", spy_encodekey)
            assert unicode_data._configure_fast_environ(os.environ) is True
            calls = 0

            # 1. Unset UNICODE_VERSION: zero encodekey calls across all hot entry points
            assert _resolve_version("auto") == "17.0.0"
            assert load_unicode_data("auto").unicode_version == "17.0.0"
            assert get_character_cell_size("🚀") == 2
            assert cached_cell_len("🚀") == 2
            assert cell_len("🚀") == 2
            assert Segment("🚀").split_cells(1) == (Segment(" "), Segment(" "))
            assert calls == 0

            # 2. Canonical version ("8.0.0") & "latest": zero encodekey calls on reads
            mp.setenv("UNICODE_VERSION", "8.0.0")
            calls = 0
            assert _resolve_version("auto") == "8.0.0"
            assert load_unicode_data("auto").unicode_version == "8.0.0"
            assert get_character_cell_size("🚀") == 1
            assert cached_cell_len("🚀") == 1
            assert cell_len("🚀") == 1
            assert Segment("🚀").split_cells(1) == (Segment("🚀"), Segment(""))
            assert calls == 0

            mp.setenv("UNICODE_VERSION", "latest")
            calls = 0
            assert _resolve_version("auto") == "17.0.0"
            assert unicode_data._get_env_version() == "latest"
            assert load_unicode_data("auto").unicode_version == "17.0.0"
            assert cell_len("🚀") == 2
            assert calls == 0

            # 3. Uncanonicalized ("5.2") and invalid ("bad-ver"): still zero encodekey calls
            mp.setenv("UNICODE_VERSION", "5.2")
            calls = 0
            assert _resolve_version("auto") == "5.2.0"
            assert load_unicode_data("auto").unicode_version == "5.2.0"
            assert cell_len("🇺🇸\u200d🇬🇧") == 3
            assert calls == 0

            mp.setenv("UNICODE_VERSION", "bad-ver")
            calls = 0
            assert _resolve_version("auto") == "17.0.0"
            assert load_unicode_data("auto").unicode_version == "17.0.0"
            assert cell_len("🚀") == 2
            assert calls == 0
    finally:
        assert unicode_data._configure_fast_environ(os.environ) is True


def test_unicode_version_env_windows_lowercase_and_mock_patch_dict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live updates via mock.patch.dict (including clear=True) and Windows lowercase env keys work."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    assert _resolve_version("auto") == "17.0.0"
    assert cell_len("🚀") == 2

    # unittest.mock.patch.dict mutates os.environ in-place and restores on exit
    with mock.patch.dict(os.environ, {"UNICODE_VERSION": "8.0.0"}):
        assert _resolve_version("auto") == "8.0.0"
        assert load_unicode_data("auto").unicode_version == "8.0.0"
        assert get_character_cell_size("🚀") == 1
        assert cached_cell_len("🚀") == 1
        assert cell_len("🚀") == 1
        assert Segment("🚀").split_cells(1) == (Segment("🚀"), Segment(""))

        with mock.patch.dict(os.environ, {"UNICODE_VERSION": "5.2.0"}, clear=True):
            assert _resolve_version("auto") == "5.2.0"
            assert load_unicode_data("auto").unicode_version == "5.2.0"
            assert cell_len("🇺🇸\u200d🇬🇧") == 3

        assert _resolve_version("auto") == "8.0.0"
        assert cell_len("🚀") == 1

    assert _resolve_version("auto") == "17.0.0"
    assert cell_len("🚀") == 2

    # clear=True with UNICODE_VERSION absent restores latest cleanly
    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    assert cell_len("🚀") == 1
    with mock.patch.dict(os.environ, {}, clear=True):
        assert _resolve_version("auto") == "17.0.0"
        assert load_unicode_data("auto").unicode_version == "17.0.0"
        assert cell_len("🚀") == 2
    assert _resolve_version("auto") == "8.0.0"
    assert cell_len("🚀") == 1

    # On Windows, env var names are case-insensitive (encodekey uppercases keys in _data)
    if os.name == "nt":
        monkeypatch.setenv("unicode_version", "5.2.0")
        assert _resolve_version("auto") == "5.2.0"
        assert load_unicode_data("auto").unicode_version == "5.2.0"
        assert cell_len("🇺🇸\u200d🇬🇧") == 3

        monkeypatch.delenv("unicode_version", raising=False)
        assert _resolve_version("auto") == "17.0.0"
        assert cell_len("🚀") == 2


def test_unicode_version_env_replaced_environ_and_custom_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replacing os.environ (dict, custom Mapping without _data) or swapping _data falls back cleanly."""
    # Warm fast-path cache under 17.0.0 first
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    assert cell_len("🚀") == 2
    assert cell_len("🇺🇸\u200d🇬🇧") == 4

    # 1. Plain dict replacing os.environ
    with monkeypatch.context() as mp:
        mp.setattr(os, "environ", {"UNICODE_VERSION": "5.2.0"})
        assert _resolve_version("auto") == "5.2.0"
        assert load_unicode_data("auto").unicode_version == "5.2.0"
        assert get_character_cell_size("🚀") == 1
        assert cached_cell_len("🚀") == 1
        assert cell_len("🚀") == 1
        assert cell_len("🇺🇸\u200d🇬🇧") == 3
        assert Segment("🚀").split_cells(1) == (Segment("🚀"), Segment(""))

        # Empty plain dict -> latest (17.0.0)
        mp.setattr(os, "environ", {})
        assert _resolve_version("auto") == "17.0.0"
        assert load_unicode_data("auto").unicode_version == "17.0.0"
        assert cell_len("🚀") == 2

    # 2. Custom read-only Mapping without _data (restore before pytest teardown writes PYTEST_CURRENT_TEST)
    with monkeypatch.context() as mp:
        mp.setattr(os, "environ", _CustomReadOnlyEnv({"UNICODE_VERSION": "8.0.0"}))
        assert _resolve_version("auto") == "8.0.0"
        assert load_unicode_data("auto").unicode_version == "8.0.0"
        assert cell_len("🚀") == 1
        assert cell_len("\u270c\U0001f3fd") == 1

        mp.setattr(os, "environ", _CustomReadOnlyEnv({"UNICODE_VERSION": "8.0"}))
        assert _resolve_version("auto") == "8.0.0"
        assert load_unicode_data("auto").unicode_version == "8.0.0"

        mp.setattr(os, "environ", _CustomReadOnlyEnv({}))
        assert _resolve_version("auto") == "17.0.0"
        assert cell_len("🚀") == 2


def _require_cpython_environ_class() -> type[object]:
    """Return CPython's os._Environ class or skip if os.environ lacks its internals."""
    env_cls: object = getattr(os, "_Environ", None)
    if (
        not isinstance(env_cls, type)
        or not isinstance(os.environ, env_cls)
        or not hasattr(os.environ, "_data")
        or not hasattr(os.environ, "encodekey")
        or not hasattr(os.environ, "encodevalue")
        or not hasattr(os.environ, "decodevalue")
    ):
        pytest.skip("Platform os.environ does not expose CPython os._Environ internals")
    return env_cls


def test_unicode_version_env_swapped_data_dict_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Swapping os.environ._data on the original _Environ triggers fallback without stale reads."""
    _require_cpython_environ_class()

    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    assert _resolve_version("auto") == "17.0.0"

    raw_key = os.environ.encodekey("UNICODE_VERSION")
    raw_val = os.environ.encodevalue("5.2.0")
    monkeypatch.setattr(os.environ, "_data", {raw_key: raw_val})

    assert _resolve_version("auto") == "5.2.0"
    assert load_unicode_data("auto").unicode_version == "5.2.0"
    assert cell_len("🚀") == 1
    assert cell_len("🇺🇸\u200d🇬🇧") == 3


def test_unicode_version_env_simulated_posix_bytes_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulated POSIX bytes-backed os._Environ resolves bytes values cleanly with zero encodekey calls."""
    env_cls = _require_cpython_environ_class()
    raw_data: dict[bytes, bytes] = {}
    encode_calls = 0
    decode_calls = 0

    def encode_utf8(value: str) -> bytes:
        nonlocal encode_calls
        encode_calls += 1
        return value.encode("utf-8", "surrogateescape")

    def encode_val_utf8(value: str) -> bytes:
        return value.encode("utf-8", "surrogateescape")

    def decode_utf8(value: bytes) -> str:
        nonlocal decode_calls
        decode_calls += 1
        return value.decode("utf-8", "surrogateescape")

    posix_env = env_cls.__new__(env_cls)
    setattr(posix_env, "_data", raw_data)
    setattr(posix_env, "encodekey", encode_utf8)
    setattr(posix_env, "decodekey", decode_utf8)
    setattr(posix_env, "encodevalue", encode_val_utf8)
    setattr(posix_env, "decodevalue", decode_utf8)

    orig_environ = os.environ
    with monkeypatch.context() as mp:
        mp.setattr(os, "environ", posix_env)
        try:
            # 1. Before configuring fast path for posix_env: fallback via posix_env.get() works
            raw_data[b"UNICODE_VERSION"] = b"8.0.0"
            assert _resolve_version("auto") == "8.0.0"
            assert load_unicode_data("auto").unicode_version == "8.0.0"
            assert cell_len("🚀") == 1

            # 2. Configure fast path for POSIX bytes-backed _Environ (mirrors import on Linux/macOS)
            assert unicode_data._configure_fast_environ(posix_env) is True
            encode_calls = 0
            decode_calls = 0

            # Canonical bytes value b"8.0.0" -> fast path, zero encodekey & zero decodevalue calls
            assert _resolve_version("auto") == "8.0.0"
            assert load_unicode_data("auto").unicode_version == "8.0.0"
            assert get_character_cell_size("🚀") == 1
            assert cached_cell_len("🚀") == 1
            assert cell_len("🚀") == 1
            assert Segment("🚀").split_cells(1) == (Segment("🚀"), Segment(""))
            assert encode_calls == 0
            assert decode_calls == 0

            # Switch live to b"5.2.0" and b"latest"
            raw_data[b"UNICODE_VERSION"] = b"5.2.0"
            assert _resolve_version("auto") == "5.2.0"
            assert cell_len("🇺🇸\u200d🇬🇧") == 3
            assert encode_calls == 0

            raw_data[b"UNICODE_VERSION"] = b"latest"
            assert _resolve_version("auto") == "17.0.0"
            assert cell_len("🚀") == 2
            assert encode_calls == 0

            # Uncanonicalized bytes b"8.0" -> decodes via decodevalue cleanly without encodekey
            raw_data[b"UNICODE_VERSION"] = b"8.0"
            assert _resolve_version("auto") == "8.0.0"
            assert load_unicode_data("auto").unicode_version == "8.0.0"
            assert cell_len("🚀") == 1
            assert encode_calls == 0
            assert decode_calls >= 2

            # Non-UTF-8 bytes b"\xff\xfe" -> surrogateescape decodevalue + fallback to latest
            raw_data[b"UNICODE_VERSION"] = b"\xff\xfe"
            assert _resolve_version("auto") == "17.0.0"
            assert load_unicode_data("auto").unicode_version == "17.0.0"
            assert cell_len("🚀") == 2
            assert encode_calls == 0

            # Unset (deleted from raw_data) -> returns latest immediately
            del raw_data[b"UNICODE_VERSION"]
            assert _resolve_version("auto") == "17.0.0"
            assert load_unicode_data("auto").unicode_version == "17.0.0"
            assert cell_len("🚀") == 2
            assert encode_calls == 0

            # Swapping posix_env._data invalidates fast path and falls back to posix_env.get()
            setattr(posix_env, "_data", {b"UNICODE_VERSION": b"5.2.0"})
            assert _resolve_version("auto") == "5.2.0"
            assert load_unicode_data("auto").unicode_version == "5.2.0"
            assert cell_len("🇺🇸\u200d🇬🇧") == 3
            assert encode_calls >= 1
        finally:
            if hasattr(unicode_data, "_configure_fast_environ"):
                unicode_data._configure_fast_environ(orig_environ)


def test_unicode_version_env_all_21_versions_live_switching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 21 bundled Unicode versions resolve live via UNICODE_VERSION without cache_clear()."""
    assert len(UNICODE_VERSIONS) == 21
    assert UNICODE_VERSIONS[0] == "4.1.0"
    assert UNICODE_VERSIONS[-1] == "17.0.0"

    for version in UNICODE_VERSIONS:
        monkeypatch.setenv("UNICODE_VERSION", version)
        assert _resolve_version("auto") == version
        assert load_unicode_data("auto").unicode_version == version
        expected_rocket = 1 if int(version.split(".")[0]) < 9 else 2
        assert get_character_cell_size("🚀") == expected_rocket
        assert cached_cell_len("🚀") == expected_rocket
        assert cell_len("🚀") == expected_rocket
        assert get_character_cell_size("中") == 2
        assert cell_len("中文测试") == 8
        assert Segment("🚀").cell_length == expected_rocket


class _UnhashableStr(str):
    """str subclass with __eq__ and no __hash__ (unhashable at runtime)."""

    def __eq__(self, other: object) -> bool:
        return super().__eq__(other)


class _LyingStr(str):
    """str subclass whose hash/equality claim to be '8.0.0' regardless of value."""

    def __hash__(self) -> int:
        return hash("8.0.0")

    def __eq__(self, other: object) -> bool:
        return other == "8.0.0"


class _ExplodingEqStr(str):
    """str subclass whose __eq__ raises RuntimeError on any equality check."""

    def __hash__(self) -> int:
        return super().__hash__()

    def __eq__(self, other: object) -> bool:
        raise RuntimeError("__eq__ should not be invoked by fast path")


class _UnhashableBytes(bytes):
    """bytes subclass with __eq__ and no __hash__ (unhashable at runtime)."""

    def __eq__(self, other: object) -> bool:
        return super().__eq__(other)


class _LyingBytes(bytes):
    """bytes subclass whose hash/equality claim b'8.0.0' while decode() returns '5.2.0'."""

    def __hash__(self) -> int:
        return hash(b"8.0.0")

    def __eq__(self, other: object) -> bool:
        return other == b"8.0.0"

    def decode(self, encoding: str = "utf-8", errors: str = "strict") -> str:
        return "5.2.0"


def _make_simulated_posix_environ(
    env_cls: type[object], raw_data: dict[object, object]
) -> object:
    """Build a CPython os._Environ instance mimicking POSIX bytes-backed codecs."""

    def encode_utf8(value: str) -> bytes:
        return value.encode("utf-8", "surrogateescape")

    def decode_utf8(value: bytes) -> str:
        return value.decode("utf-8", "surrogateescape")

    posix_env = env_cls.__new__(env_cls)
    setattr(posix_env, "_data", raw_data)
    setattr(posix_env, "encodekey", encode_utf8)
    setattr(posix_env, "decodekey", decode_utf8)
    setattr(posix_env, "encodevalue", encode_utf8)
    setattr(posix_env, "decodevalue", decode_utf8)
    return posix_env


def test_unicode_version_env_get_monkeypatches_respected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mock.patch / mock.patch.object / monkeypatch on os.environ.get are honored everywhere."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    assert _resolve_version("auto") == "17.0.0"
    assert SpinnerColumn("earth").get_table_column().no_wrap is True

    # 1. mock.patch("os.environ.get", ...)
    with mock.patch("os.environ.get", return_value="4.1.0"):
        assert _resolve_version("auto") == "4.1.0"
        assert unicode_data._get_env_version() == "4.1.0"
        assert load_unicode_data("auto").unicode_version == "4.1.0"
        assert cell_len("🚀") == 1
        assert cached_cell_len("🚀") == 1
        assert get_character_cell_size("🚀") == 1

    # 2. mock.patch.object(os.environ, "get", ...) including SpinnerColumn("earth")
    with mock.patch.object(os.environ, "get", return_value="4.1.0"):
        assert _resolve_version("auto") == "4.1.0"
        assert unicode_data._get_env_version() == "4.1.0"
        assert load_unicode_data("auto").unicode_version == "4.1.0"
        assert SpinnerColumn("earth").get_table_column().no_wrap is False

    assert _resolve_version("auto") == "17.0.0"
    assert SpinnerColumn("earth").get_table_column().no_wrap is True

    # 3. Also honored when UNICODE_VERSION is currently set in os.environ
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    with mock.patch.object(os.environ, "get", return_value="5.2.0"):
        assert _resolve_version("auto") == "5.2.0"
        assert unicode_data._get_env_version() == "5.2.0"
        assert load_unicode_data("auto").unicode_version == "5.2.0"
        assert cell_len("🇺🇸\u200d🇬🇧") == 3

    # 4. monkeypatch.setattr(os.environ, "get", ...) with canonical & uncanonical values
    def fake_get(key: str, default: str | None = None) -> str | None:
        if key == "UNICODE_VERSION":
            return "8.0"
        return default

    with monkeypatch.context() as mp:
        mp.setattr(os.environ, "get", fake_get)
        assert _resolve_version("auto") == "8.0.0"
        assert unicode_data._get_env_version() == "8.0"
        assert load_unicode_data("auto").unicode_version == "8.0.0"
        assert cell_len("🚀") == 1


def test_unicode_version_env_class_mro_and_subenviron_patches_respected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Class/MRO patches on os._Environ/MutableMapping/Mapping and __class__ swaps are honored."""
    env_cls = _require_cpython_environ_class()
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    assert _resolve_version("auto") == "17.0.0"

    def make_get(
        version: str,
    ) -> typing.Callable[[object, str, str | None], str | None]:
        def _custom_get(
            self: object, key: str, default: str | None = None
        ) -> str | None:
            if key == "UNICODE_VERSION":
                return version
            return default

        return _custom_get

    # 1. os._Environ.get
    with mock.patch.object(env_cls, "get", make_get("4.1.0")):
        assert _resolve_version("auto") == "4.1.0"
        assert unicode_data._get_env_version() == "4.1.0"
        assert load_unicode_data("auto").unicode_version == "4.1.0"
        assert cell_len("🚀") == 1

    # 2. os._Environ.__getitem__
    orig_getitem = getattr(env_cls, "__getitem__")

    def custom_getitem(self: object, key: str) -> str:
        if key == "UNICODE_VERSION":
            return "5.2.0"
        return str(orig_getitem(self, key))

    with mock.patch.object(env_cls, "__getitem__", custom_getitem):
        assert _resolve_version("auto") == "5.2.0"
        assert unicode_data._get_env_version() == "5.2.0"
        assert load_unicode_data("auto").unicode_version == "5.2.0"
        assert cell_len("🇺🇸\u200d🇬🇧") == 3

    # 3. os._Environ.__getattribute__
    def custom_getattribute(self: object, name: str) -> object:
        if name == "get":

            def _bound_get(key: str, default: str | None = None) -> str | None:
                if key == "UNICODE_VERSION":
                    return "8.0.0"
                return default

            return _bound_get
        return object.__getattribute__(self, name)

    with mock.patch.object(env_cls, "__getattribute__", custom_getattribute):
        assert _resolve_version("auto") == "8.0.0"
        assert unicode_data._get_env_version() == "8.0.0"
        assert load_unicode_data("auto").unicode_version == "8.0.0"
        assert cell_len("🚀") == 1

    # 4. MutableMapping.get
    with mock.patch.object(MutableMapping, "get", make_get("5.2.0")):
        assert _resolve_version("auto") == "5.2.0"
        assert unicode_data._get_env_version() == "5.2.0"
        assert load_unicode_data("auto").unicode_version == "5.2.0"

    # 5. Mapping.get
    with mock.patch.object(Mapping, "get", make_get("4.1.0")):
        assert _resolve_version("auto") == "4.1.0"
        assert unicode_data._get_env_version() == "4.1.0"
        assert load_unicode_data("auto").unicode_version == "4.1.0"

    # 6. os.environ.__class__ = SubEnviron
    sub_cls = type("_SubEnviron", (env_cls,), {"get": make_get("5.2.0")})
    try:
        setattr(os.environ, "__class__", sub_cls)
        assert _resolve_version("auto") == "5.2.0"
        assert unicode_data._get_env_version() == "5.2.0"
        assert load_unicode_data("auto").unicode_version == "5.2.0"
        assert cell_len("🇺🇸\u200d🇬🇧") == 3
    finally:
        setattr(os.environ, "__class__", env_cls)

    assert _resolve_version("auto") == "17.0.0"


def test_unicode_version_env_decodevalue_monkeypatch_respected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Patching os.environ.decodevalue is honored for canonical and uncanonical values."""
    _require_cpython_environ_class()

    # 1. Canonical value ("8.0.0") with patched decodevalue -> "5.2.0"
    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    with mock.patch.object(os.environ, "decodevalue", lambda _v: "5.2.0"):
        assert _resolve_version("auto") == "5.2.0"
        assert unicode_data._get_env_version() == "5.2.0"
        assert load_unicode_data("auto").unicode_version == "5.2.0"
        assert cell_len("🇺🇸\u200d🇬🇧") == 3

    # 2. Uncanonical value ("8.0") with patched decodevalue -> "4.1.0"
    monkeypatch.setenv("UNICODE_VERSION", "8.0")
    with mock.patch.object(os.environ, "decodevalue", lambda _v: "4.1.0"):
        assert _resolve_version("auto") == "4.1.0"
        assert unicode_data._get_env_version() == "4.1.0"
        assert load_unicode_data("auto").unicode_version == "4.1.0"
        assert cell_len("🚀") == 1

    # 3. Unset UNICODE_VERSION must not invoke decodevalue (matches HEAD)
    monkeypatch.delenv("UNICODE_VERSION", raising=False)

    def fail_decode(_value: object) -> str:
        raise AssertionError(
            "decodevalue must not be called when UNICODE_VERSION is unset"
        )

    with mock.patch.object(os.environ, "decodevalue", fail_decode):
        assert _resolve_version("auto") == "17.0.0"
        assert unicode_data._get_env_version() == "17.0.0"
        assert load_unicode_data("auto").unicode_version == "17.0.0"

    # 4. Deleting os.environ.decodevalue falls through cleanly to os.environ.get()
    env_cls = _require_cpython_environ_class()
    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    orig_decode: object = getattr(os.environ, "decodevalue")
    try:
        delattr(os.environ, "decodevalue")
        with pytest.raises(AttributeError):
            _resolve_version("auto")
        with pytest.raises(AttributeError):
            unicode_data._get_env_version()
        with pytest.raises(AttributeError):
            load_unicode_data("auto")
        with mock.patch.object(
            env_cls, "decodevalue", lambda _self, _v: "5.2.0", create=True
        ):
            assert _resolve_version("auto") == "5.2.0"
            assert unicode_data._get_env_version() == "5.2.0"
            assert load_unicode_data("auto").unicode_version == "5.2.0"
    finally:
        setattr(os.environ, "decodevalue", orig_decode)


def test_configure_fast_environ_rejects_pre_import_patches_and_lying_codecs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_configure_fast_environ rejects patched get/MRO, selective decodevalue, LyingStr, and mismatched raw_type."""
    env_cls = _require_cpython_environ_class()
    orig_environ = os.environ

    def make_str_env(
        *,
        encodekey: typing.Callable[[str], object] = lambda k: k,
        encodevalue: typing.Callable[[str], object] = lambda v: v,
        decodevalue: typing.Callable[[object], object] = lambda v: str(v),
    ) -> object:
        env = env_cls.__new__(env_cls)
        setattr(env, "_data", {})
        setattr(env, "encodekey", encodekey)
        setattr(env, "decodekey", lambda k: str(k))
        setattr(env, "encodevalue", encodevalue)
        setattr(env, "decodevalue", decodevalue)
        return env

    try:
        # 1. Pre-import instance get patch
        env_inst_get = make_str_env()
        setattr(env_inst_get, "get", lambda _k, _d=None: "4.1.0")
        assert unicode_data._configure_fast_environ(env_inst_get) is False
        with monkeypatch.context() as mp:
            mp.setattr(os, "environ", env_inst_get)
            assert _resolve_version("auto") == "4.1.0"
            assert load_unicode_data("auto").unicode_version == "4.1.0"

        # 2. Pre-import selective decodevalue ("latest"->"latest", "8.0.0"->"5.2.0")
        def selective_decode(val: object) -> str:
            if val == "8.0.0":
                return "5.2.0"
            return str(val)

        env_selective = make_str_env(decodevalue=selective_decode)
        assert unicode_data._configure_fast_environ(env_selective) is False
        getattr(env_selective, "_data")["UNICODE_VERSION"] = "8.0.0"
        with monkeypatch.context() as mp:
            mp.setattr(os, "environ", env_selective)
            assert _resolve_version("auto") == "5.2.0"
            assert load_unicode_data("auto").unicode_version == "5.2.0"

        # 3. encodevalue returning LyingStr (subclass of str)
        env_lying_val = make_str_env(encodevalue=lambda v: _LyingStr(v))
        assert unicode_data._configure_fast_environ(env_lying_val) is False

        # 4. encodekey returning LyingStr (subclass of str)
        env_lying_key = make_str_env(encodekey=lambda k: _LyingStr(k))
        assert unicode_data._configure_fast_environ(env_lying_key) is False

        # 5. decodevalue returning LyingStr (subclass of str)
        env_lying_dec = make_str_env(decodevalue=lambda v: _LyingStr(str(v)))
        assert unicode_data._configure_fast_environ(env_lying_dec) is False

        # 6. Non-matching raw_type (mixed str and bytes across versions / key vs value)
        def mixed_encodevalue(version: str) -> object:
            return version.encode("ascii") if version == "8.0.0" else version

        def mixed_decodevalue(val: object) -> str:
            return val.decode("ascii") if isinstance(val, bytes) else str(val)

        env_mixed_val = make_str_env(
            encodevalue=mixed_encodevalue,
            decodevalue=mixed_decodevalue,
        )
        assert unicode_data._configure_fast_environ(env_mixed_val) is False

        env_key_val_mismatch = make_str_env(
            encodekey=lambda k: k,
            encodevalue=lambda v: v.encode("ascii"),
            decodevalue=lambda v: v.decode("ascii") if isinstance(v, bytes) else str(v),
        )
        assert unicode_data._configure_fast_environ(env_key_val_mismatch) is False

        # 7. Subclass of os._Environ rejected
        sub_cls = type("_PreImportSubEnviron", (env_cls,), {})
        sub_env: object = object.__new__(sub_cls)
        setattr(sub_env, "_data", {})
        setattr(sub_env, "encodekey", lambda k: k)
        setattr(sub_env, "decodekey", lambda k: str(k))
        setattr(sub_env, "encodevalue", lambda v: v)
        setattr(sub_env, "decodevalue", lambda v: str(v))
        assert unicode_data._configure_fast_environ(sub_env) is False

        # 8. Pre-import patched Mapping.get (spoofed __module__/__qualname__ and functools.wraps)
        orig_mapping_get = Mapping.get

        @functools.wraps(orig_mapping_get)
        def wrapped_mapping_get(
            self: Mapping[str, str], key: str, default: str | None = None
        ) -> str | None:
            return orig_mapping_get(self, key, default)

        with mock.patch.object(Mapping, "get", wrapped_mapping_get):
            assert unicode_data._configure_fast_environ(make_str_env()) is False

        def spoofed_mapping_get(
            self: Mapping[str, str], key: str, default: str | None = None
        ) -> str | None:
            return default

        spoofed_mapping_get.__module__ = "collections.abc"
        spoofed_mapping_get.__qualname__ = "Mapping.get"
        with mock.patch.object(Mapping, "get", spoofed_mapping_get):
            assert unicode_data._configure_fast_environ(make_str_env()) is False

        # 9. Pre-import patched os._Environ.__getitem__ and __getattribute__
        orig_getitem = getattr(env_cls, "__getitem__")

        @functools.wraps(orig_getitem)
        def wrapped_getitem(self: object, key: str) -> str:
            return str(orig_getitem(self, key))

        with mock.patch.object(env_cls, "__getitem__", wrapped_getitem):
            assert unicode_data._configure_fast_environ(make_str_env()) is False

        with mock.patch.object(
            env_cls,
            "__getattribute__",
            lambda self, n: object.__getattribute__(self, n),
        ):
            assert unicode_data._configure_fast_environ(make_str_env()) is False
    finally:
        assert unicode_data._configure_fast_environ(orig_environ) is True


def test_unicode_version_env_adversarial_str_subclasses_and_list_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Adversarial str subclasses and list/None values in os.environ._data never crash or lie."""
    _require_cpython_environ_class()
    raw_key = os.environ.encodekey("UNICODE_VERSION")
    if type(raw_key) is not str:
        pytest.skip("Live os.environ._data uses bytes keys on this platform")

    env_data: dict[object, object] = getattr(os.environ, "_data")
    had_key = raw_key in env_data
    orig_val = env_data.get(raw_key)
    try:
        # 1. UnhashableStr("8.0.0") -> str(raw) == "8.0.0", no TypeError crash
        env_data[raw_key] = _UnhashableStr("8.0.0")
        assert _resolve_version("auto") == "8.0.0"
        assert unicode_data._get_env_version() == "8.0.0"
        assert load_unicode_data("auto").unicode_version == "8.0.0"
        assert cell_len("🚀") == 1

        # 2. LyingStr("5.2.0") that hashes/equals "8.0.0" -> resolves "5.2.0", NOT "8.0.0"
        env_data[raw_key] = _LyingStr("5.2.0")
        assert _resolve_version("auto") == "5.2.0"
        assert unicode_data._get_env_version() == "5.2.0"
        assert load_unicode_data("auto").unicode_version == "5.2.0"
        assert cell_len("🇺🇸\u200d🇬🇧") == 3

        # 3. ExplodingEqStr("8.0.0") -> no RuntimeError crash
        env_data[raw_key] = _ExplodingEqStr("8.0.0")
        assert _resolve_version("auto") == "8.0.0"
        assert unicode_data._get_env_version() == "8.0.0"
        assert load_unicode_data("auto").unicode_version == "8.0.0"
        assert cell_len("🚀") == 1

        # 4. Non-str unhashable list [] -> matches os.environ.get ("[]") -> falls back to 17.0.0
        env_data[raw_key] = []
        assert unicode_data._get_env_version() == os.environ.get(
            "UNICODE_VERSION", "17.0.0"
        )
        assert _resolve_version("auto") == "17.0.0"
        assert load_unicode_data("auto").unicode_version == "17.0.0"

        # 5. Explicit None value -> matches os.environ.get ("None"), not missing sentinel
        env_data[raw_key] = None
        assert unicode_data._get_env_version() == os.environ.get(
            "UNICODE_VERSION", "17.0.0"
        )
        assert _resolve_version("auto") == "17.0.0"
        assert load_unicode_data("auto").unicode_version == "17.0.0"
    finally:
        if had_key:
            env_data[raw_key] = orig_val
        else:
            env_data.pop(raw_key, None)


def test_unicode_version_env_simulated_posix_adversarial_bytes_and_none_sentinel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulated POSIX fast path handles UnhashableBytes, LyingBytes, and None sentinel like HEAD."""
    env_cls = _require_cpython_environ_class()
    raw_data: dict[object, object] = {}
    posix_env = _make_simulated_posix_environ(env_cls, raw_data)
    orig_environ = os.environ

    with monkeypatch.context() as mp:
        mp.setattr(os, "environ", posix_env)
        try:
            assert unicode_data._configure_fast_environ(posix_env) is True

            # 1. UnhashableBytes(b"8.0.0") -> falls back cleanly to decodevalue -> "8.0.0"
            raw_data[b"UNICODE_VERSION"] = _UnhashableBytes(b"8.0.0")
            assert _resolve_version("auto") == "8.0.0"
            assert unicode_data._get_env_version() == "8.0.0"
            assert load_unicode_data("auto").unicode_version == "8.0.0"
            assert cell_len("🚀") == 1

            # 2. LyingBytes(b"5.2.0") that hashes/equals b"8.0.0" -> "5.2.0", NOT "8.0.0"
            raw_data[b"UNICODE_VERSION"] = _LyingBytes(b"5.2.0")
            assert _resolve_version("auto") == "5.2.0"
            assert unicode_data._get_env_version() == "5.2.0"
            assert load_unicode_data("auto").unicode_version == "5.2.0"
            assert cell_len("🇺🇸\u200d🇬🇧") == 3

            # 3. Stored None value -> raises AttributeError matching HEAD, NOT "17.0.0"
            raw_data[b"UNICODE_VERSION"] = None
            with pytest.raises(AttributeError):
                _resolve_version("auto")
            with pytest.raises(AttributeError):
                unicode_data._get_env_version()
            with pytest.raises(AttributeError):
                load_unicode_data("auto")

            # 4. Actually missing key -> returns latest ("17.0.0")
            del raw_data[b"UNICODE_VERSION"]
            assert _resolve_version("auto") == "17.0.0"
            assert unicode_data._get_env_version() == "17.0.0"
            assert load_unicode_data("auto").unicode_version == "17.0.0"
        finally:
            assert unicode_data._configure_fast_environ(orig_environ) is True


def test_unicode_version_env_posix_concurrent_reconfigure_no_corrupted_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent _configure_fast_environ(posix_env) and reader threads produce 0 corrupted reads."""
    env_cls = _require_cpython_environ_class()
    raw_data: dict[object, object] = {b"UNICODE_VERSION": b"8.0.0"}
    posix_env = _make_simulated_posix_environ(env_cls, raw_data)
    orig_environ = os.environ

    stop_event = threading.Event()
    corrupted: list[str] = []
    errors: list[BaseException] = []
    lock = threading.Lock()
    read_counts: list[int] = [0] * 4

    def reader(idx: int) -> None:
        local_reads = 0
        try:
            while not stop_event.is_set():
                v1 = _resolve_version("auto")
                v2 = unicode_data._get_env_version()
                v3 = load_unicode_data("auto").unicode_version
                local_reads += 3
                if v1 != "8.0.0" or v2 != "8.0.0" or v3 != "8.0.0":
                    with lock:
                        corrupted.append(f"{v1!r}/{v2!r}/{v3!r}")
        except BaseException as exc:  # pragma: no cover - defensive failure capture
            with lock:
                errors.append(exc)
        finally:
            read_counts[idx] = local_reads

    orig_interval = sys.getswitchinterval()
    with monkeypatch.context() as mp:
        mp.setattr(os, "environ", posix_env)
        try:
            sys.setswitchinterval(1e-6)
            assert unicode_data._configure_fast_environ(posix_env) is True
            threads = [
                threading.Thread(target=reader, args=(i,), daemon=True)
                for i in range(4)
            ]
            for thread in threads:
                thread.start()
            try:
                for _ in range(5000):
                    assert unicode_data._configure_fast_environ(posix_env) is True
            finally:
                stop_event.set()
                for thread in threads:
                    thread.join(timeout=10.0)
                    assert not thread.is_alive()
        finally:
            sys.setswitchinterval(orig_interval)
            assert unicode_data._configure_fast_environ(orig_environ) is True

    assert errors == []
    assert corrupted == []
    assert sum(read_counts) > 0


def test_unicode_version_env_encodekey_monkeypatch_respected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Post-import os.environ.encodekey patches and deletions are honored on str and bytes _Environ."""
    env_cls = _require_cpython_environ_class()
    orig_environ = os.environ

    # 1. Live str-backed os.environ: redirect UNICODE_VERSION -> ALT_UNICODE_VERSION
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    monkeypatch.setenv("ALT_UNICODE_VERSION", "5.2.0")
    orig_encodekey = os.environ.encodekey
    spy_calls = 0

    def redirect_encodekey(key: str) -> str | bytes:
        nonlocal spy_calls
        spy_calls += 1
        if key == "UNICODE_VERSION":
            return orig_encodekey("ALT_UNICODE_VERSION")
        return orig_encodekey(key)

    with mock.patch.object(os.environ, "encodekey", redirect_encodekey):
        assert _resolve_version("auto") == "5.2.0"
        assert unicode_data._get_env_version() == "5.2.0"
        assert load_unicode_data("auto").unicode_version == "5.2.0"
        assert cell_len("🇺🇸\u200d🇬🇧") == 3
        assert spy_calls >= 4

        # Also honored when UNICODE_VERSION itself is unset in _data
        monkeypatch.delenv("UNICODE_VERSION", raising=False)
        monkeypatch.setenv("ALT_UNICODE_VERSION", "4.1.0")
        spy_calls = 0
        assert _resolve_version("auto") == "4.1.0"
        assert unicode_data._get_env_version() == "4.1.0"
        assert load_unicode_data("auto").unicode_version == "4.1.0"
        assert cell_len("🚀") == 1
        assert spy_calls >= 4

    # 2. Deleting os.environ.encodekey / _data raises AttributeError (never KeyError) and honors class attrs
    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    orig_env_encodekey: object = getattr(os.environ, "encodekey")
    try:
        delattr(os.environ, "encodekey")
        with pytest.raises(AttributeError):
            _resolve_version("auto")
        with pytest.raises(AttributeError):
            unicode_data._get_env_version()
        with mock.patch.object(
            env_cls,
            "encodekey",
            lambda _self, key: orig_encodekey(
                "ALT_UNICODE_VERSION" if key == "UNICODE_VERSION" else key
            ),
            create=True,
        ):
            assert _resolve_version("auto") == "4.1.0"
            assert unicode_data._get_env_version() == "4.1.0"
    finally:
        setattr(os.environ, "encodekey", orig_env_encodekey)

    orig_env_data: object = getattr(os.environ, "_data")
    try:
        delattr(os.environ, "_data")
        with pytest.raises(AttributeError):
            _resolve_version("auto")
        with pytest.raises(AttributeError):
            unicode_data._get_env_version()
        with mock.patch.object(
            env_cls,
            "_data",
            {orig_encodekey("UNICODE_VERSION"): os.environ.encodevalue("5.2.0")},
            create=True,
        ):
            assert _resolve_version("auto") == "5.2.0"
            assert unicode_data._get_env_version() == "5.2.0"
    finally:
        setattr(os.environ, "_data", orig_env_data)

    # 3. Simulated POSIX bytes-backed _Environ: post-config encodekey patch & deletion
    raw_data: dict[object, object] = {
        b"UNICODE_VERSION": b"17.0.0",
        b"ALT_UNICODE_VERSION": b"8.0.0",
    }
    posix_env = _make_simulated_posix_environ(env_cls, raw_data)
    with monkeypatch.context() as mp:
        mp.setattr(os, "environ", posix_env)
        try:
            assert unicode_data._configure_fast_environ(posix_env) is True
            assert _resolve_version("auto") == "17.0.0"

            posix_calls = 0

            def posix_redirect_encodekey(key: str) -> bytes:
                nonlocal posix_calls
                posix_calls += 1
                if key == "UNICODE_VERSION":
                    return b"ALT_UNICODE_VERSION"
                return key.encode("utf-8", "surrogateescape")

            with mock.patch.object(posix_env, "encodekey", posix_redirect_encodekey):
                assert _resolve_version("auto") == "8.0.0"
                assert unicode_data._get_env_version() == "8.0.0"
                assert load_unicode_data("auto").unicode_version == "8.0.0"
                assert posix_calls >= 3

                del raw_data[b"UNICODE_VERSION"]
                raw_data[b"ALT_UNICODE_VERSION"] = b"5.2.0"
                posix_calls = 0
                assert _resolve_version("auto") == "5.2.0"
                assert unicode_data._get_env_version() == "5.2.0"
                assert posix_calls >= 2

            orig_posix_encodekey: object = getattr(posix_env, "encodekey")
            try:
                delattr(posix_env, "encodekey")
                with pytest.raises(AttributeError):
                    _resolve_version("auto")
            finally:
                setattr(posix_env, "encodekey", orig_posix_encodekey)
        finally:
            assert unicode_data._configure_fast_environ(orig_environ) is True


def test_unicode_version_env_class_descriptors_and_deleted_mapping_get(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Class data descriptors on _Environ/Mapping and deleted Mapping.get + __getattr__ are honored."""
    env_cls = _require_cpython_environ_class()
    orig_environ = os.environ
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    monkeypatch.setenv("ALT_UNICODE_VERSION", "4.1.0")
    raw_key = os.environ.encodekey("UNICODE_VERSION")
    raw_alt_key = os.environ.encodekey("ALT_UNICODE_VERSION")
    raw_520 = os.environ.encodevalue("5.2.0")
    raw_800 = os.environ.encodevalue("8.0.0")

    class _StealthNoneDescriptor:
        """Data descriptor whose __get__(None, owner) returns None."""

        def __init__(self, value: object) -> None:
            self._value = value
            self.calls = 0

        def __get__(self, inst: object, owner: object = None) -> object:
            if inst is None:
                return None
            self.calls += 1
            return self._value

        def __set__(self, inst: object, value: object) -> None:
            self._value = value

    class _StealthAttrErrorDescriptor:
        """Data descriptor whose __get__(None, owner) raises AttributeError."""

        def __init__(self, value: object) -> None:
            self._value = value
            self.calls = 0

        def __get__(self, inst: object, owner: object = None) -> object:
            if inst is None:
                raise AttributeError("class access blocked")
            self.calls += 1
            return self._value

        def __set__(self, inst: object, value: object) -> None:
            self._value = value

    # 1. property data descriptors on os._Environ and Mapping for _data, encodekey, decodevalue
    for target_cls in (env_cls, Mapping):
        data_hits = 0

        def _get_fake_data(_self: object) -> dict[object, object]:
            nonlocal data_hits
            data_hits += 1
            return {raw_key: raw_520}

        with mock.patch.object(
            target_cls, "_data", property(_get_fake_data), create=True
        ):
            data_hits = 0
            assert _resolve_version("auto") == "5.2.0"
            assert data_hits == 1
            assert unicode_data._get_env_version() == "5.2.0"
            assert load_unicode_data("auto").unicode_version == "5.2.0"

        enc_hits = 0

        def _get_fake_encodekey(_self: object) -> typing.Callable[[str], object]:
            nonlocal enc_hits
            enc_hits += 1
            return lambda k: raw_alt_key if k == "UNICODE_VERSION" else raw_key

        with mock.patch.object(
            target_cls, "encodekey", property(_get_fake_encodekey), create=True
        ):
            enc_hits = 0
            assert _resolve_version("auto") == "4.1.0"
            assert enc_hits == 1
            assert unicode_data._get_env_version() == "4.1.0"
            assert load_unicode_data("auto").unicode_version == "4.1.0"

        dec_hits = 0

        def _get_fake_decodevalue(_self: object) -> typing.Callable[[object], str]:
            nonlocal dec_hits
            dec_hits += 1
            return lambda _v: "8.0.0"

        with mock.patch.object(
            target_cls, "decodevalue", property(_get_fake_decodevalue), create=True
        ):
            dec_hits = 0
            assert _resolve_version("auto") == "8.0.0"
            assert dec_hits == 1
            assert unicode_data._get_env_version() == "8.0.0"
            assert load_unicode_data("auto").unicode_version == "8.0.0"

    # 2. Stealth None-returning and AttributeError-raising data descriptors on os._Environ & Mapping
    for target_cls in (env_cls, Mapping):
        stealth_data = _StealthNoneDescriptor({raw_key: raw_800})
        with mock.patch.object(target_cls, "_data", stealth_data, create=True):
            assert _resolve_version("auto") == "8.0.0"
            assert stealth_data.calls == 1
            assert unicode_data._get_env_version() == "8.0.0"

        stealth_enc = _StealthNoneDescriptor(
            lambda k: raw_alt_key if k == "UNICODE_VERSION" else raw_key
        )
        with mock.patch.object(target_cls, "encodekey", stealth_enc, create=True):
            assert _resolve_version("auto") == "4.1.0"
            assert stealth_enc.calls == 1
            assert unicode_data._get_env_version() == "4.1.0"

        stealth_dec = _StealthNoneDescriptor(lambda _v: "5.2.0")
        with mock.patch.object(target_cls, "decodevalue", stealth_dec, create=True):
            assert _resolve_version("auto") == "5.2.0"
            assert stealth_dec.calls == 1
            assert unicode_data._get_env_version() == "5.2.0"

    attr_err_data = _StealthAttrErrorDescriptor({raw_key: raw_520})
    with mock.patch.object(env_cls, "_data", attr_err_data, create=True):
        assert _resolve_version("auto") == "5.2.0"
        assert attr_err_data.calls == 1
        assert unicode_data._get_env_version() == "5.2.0"

    # 3. Pre-import _configure_fast_environ rejects class descriptors on _data/encodekey/decodevalue
    try:
        for attr in ("_data", "encodekey", "decodevalue"):
            with mock.patch.object(
                Mapping, attr, _StealthNoneDescriptor({}), create=True
            ):
                assert unicode_data._configure_fast_environ(orig_environ) is False
    finally:
        assert unicode_data._configure_fast_environ(orig_environ) is True

    # 4. Deleting Mapping.get when os._Environ.__getattr__ supplies get never crashes with AttributeError
    orig_mapping_get = Mapping.get

    def _fallback_getattr(_self: object, name: str) -> object:
        if name == "get":
            return lambda key, default=None: (
                "5.2.0" if key == "UNICODE_VERSION" else default
            )
        raise AttributeError(name)

    with mock.patch.object(env_cls, "__getattr__", _fallback_getattr, create=True):
        try:
            delattr(Mapping, "get")
            assert os.environ.get("UNICODE_VERSION", "17.0.0") == "5.2.0"
            assert _resolve_version("auto") == "5.2.0"
            assert unicode_data._get_env_version() == "5.2.0"
            assert load_unicode_data("auto").unicode_version == "5.2.0"
            assert cell_len("🇺🇸\u200d🇬🇧") == 3
        finally:
            setattr(Mapping, "get", orig_mapping_get)


def test_unicode_version_env_canonicalize_false_latest_and_full_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_read_env_version(False) returns 'latest' when UNICODE_VERSION='latest' and matches fallback for all values."""
    env_cls = _require_cpython_environ_class()
    orig_environ = os.environ

    # 1. Explicit regression check for UNICODE_VERSION="latest"
    monkeypatch.setenv("UNICODE_VERSION", "latest")
    assert unicode_data._read_env_version(False) == "latest"
    assert unicode_data._get_env_version() == "latest"
    assert unicode_data._read_env_version(True) == "17.0.0"
    assert _resolve_version("auto") == "17.0.0"
    assert load_unicode_data("auto").unicode_version == "17.0.0"

    # 2. Full parity sweep on live os.environ
    test_values: tuple[str | None, ...] = (
        None,
        "",
        "latest",
        *UNICODE_VERSIONS,
        "15.0",
        "15.0.0 ",
        " 8.0.0",
        "auto",
        "invalid",
        "99.0.0",
    )
    for env_value in test_values:
        if env_value is None:
            monkeypatch.delenv("UNICODE_VERSION", raising=False)
        else:
            monkeypatch.setenv("UNICODE_VERSION", env_value)
        assert unicode_data._read_env_version(
            False
        ) == unicode_data._fallback_read_env_version(False)
        assert unicode_data._read_env_version(
            True
        ) == unicode_data._fallback_read_env_version(True)

    # 3. Full parity sweep on simulated POSIX bytes-backed _Environ
    raw_data: dict[object, object] = {}
    posix_env = _make_simulated_posix_environ(env_cls, raw_data)
    with monkeypatch.context() as mp:
        mp.setattr(os, "environ", posix_env)
        try:
            assert unicode_data._configure_fast_environ(posix_env) is True
            for env_value in test_values:
                if env_value is None:
                    raw_data.pop(b"UNICODE_VERSION", None)
                else:
                    raw_data[b"UNICODE_VERSION"] = env_value.encode(
                        "utf-8", "surrogateescape"
                    )
                assert unicode_data._read_env_version(
                    False
                ) == unicode_data._fallback_read_env_version(False)
                assert unicode_data._read_env_version(
                    True
                ) == unicode_data._fallback_read_env_version(True)
            raw_data[b"UNICODE_VERSION"] = b"latest"
            assert unicode_data._read_env_version(False) == "latest"
            assert unicode_data._read_env_version(True) == "17.0.0"
        finally:
            assert unicode_data._configure_fast_environ(orig_environ) is True


def test_unicode_data_load_invalid_flood_never_evicts_canonical_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Flooding 50,000 distinct invalid version strings never evicts hot canonical versions from _load."""
    load_unicode_data.cache_clear()
    assert load_unicode_data.cache_info().currsize == 0

    # Warm two hot canonical versions
    assert load_unicode_data("17.0.0").unicode_version == "17.0.0"
    assert load_unicode_data("8.0.0").unicode_version == "8.0.0"
    info_after_warm = load_unicode_data.cache_info()
    assert info_after_warm.currsize == 2
    misses_after_warm = info_after_warm.misses

    # Flood 50,000 distinct invalid strings across load(), _load(), and _resolve_version()
    for i in range(50_000):
        bad = f"bad_version_{i}"
        assert load_unicode_data(bad).unicode_version == "17.0.0"
        assert unicode_data._load(bad).unicode_version == "17.0.0"
        assert _resolve_version(bad) == "17.0.0"

    # Also flood via UNICODE_VERSION env var + load("auto")
    for i in range(100):
        monkeypatch.setenv("UNICODE_VERSION", f"env_invalid_{i}")
        assert load_unicode_data("auto").unicode_version == "17.0.0"

    # Hot canonical versions MUST still be cached with ZERO new misses and currsize <= 21
    assert load_unicode_data("17.0.0").unicode_version == "17.0.0"
    assert load_unicode_data("8.0.0").unicode_version == "8.0.0"
    info_after_flood = load_unicode_data.cache_info()
    assert info_after_flood.misses == misses_after_warm
    assert info_after_flood.currsize == 2
    assert info_after_flood.maxsize == 64

    # Even loading all 21 versions + uncanonical forms + invalid strings never exceeds 21 entries
    for version in UNICODE_VERSIONS:
        assert load_unicode_data(version).unicode_version == version
    for extra in ("latest", "15.0", "8.0", "5.2", "99.0.0", "0.1", "not-a-version"):
        load_unicode_data(extra)
    final_info = load_unicode_data.cache_info()
    assert final_info.currsize == len(UNICODE_VERSIONS) == 21
    assert final_info.maxsize == 64


def test_unicode_version_env_decodevalue_keyerror_returns_latest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KeyError raised by a patched os.environ.decodevalue falls back to latest on str and bytes _Environ."""
    env_cls = _require_cpython_environ_class()
    orig_environ = os.environ

    # 1. Live os.environ (str-backed on Windows, bytes-backed on POSIX): KeyError -> "17.0.0"
    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    str_only_520: dict[object, str] = {"5.2.0": "5.2.0"}
    with mock.patch.object(os.environ, "decodevalue", str_only_520.__getitem__):
        assert os.environ.get("UNICODE_VERSION", "17.0.0") == "17.0.0"
        assert unicode_data._read_env_version(True) == "17.0.0"
        assert unicode_data._read_env_version(False) == "17.0.0"
        assert _resolve_version("auto") == "17.0.0"
        assert unicode_data._get_env_version() == "17.0.0"
        assert load_unicode_data("auto").unicode_version == "17.0.0"

    raw_520 = os.environ.encodevalue("5.2.0")
    native_only_520: dict[object, str] = {raw_520: "5.2.0"}
    orig_encodekey = os.environ.encodekey
    with mock.patch.object(os.environ, "decodevalue", native_only_520.__getitem__):
        # Missing raw value -> KeyError caught -> "17.0.0"
        assert unicode_data._read_env_version(True) == "17.0.0"
        assert unicode_data._read_env_version(False) == "17.0.0"
        # Also when encodekey is patched (non-fast-data branch)
        with mock.patch.object(
            os.environ, "encodekey", lambda key: orig_encodekey(key)
        ):
            assert unicode_data._read_env_version(True) == "17.0.0"
            assert unicode_data._read_env_version(False) == "17.0.0"
        # Present raw value -> decoded normally
        monkeypatch.setenv("UNICODE_VERSION", "5.2.0")
        assert unicode_data._read_env_version(True) == "5.2.0"
        assert unicode_data._read_env_version(False) == "5.2.0"

    # 2. Simulated POSIX bytes-backed _Environ: KeyError from decodevalue -> "17.0.0"
    raw_data: dict[object, object] = {b"UNICODE_VERSION": b"8.0.0"}
    posix_env = _make_simulated_posix_environ(env_cls, raw_data)
    bytes_only_520: dict[object, str] = {b"5.2.0": "5.2.0"}
    with monkeypatch.context() as mp:
        mp.setattr(os, "environ", posix_env)
        try:
            assert unicode_data._configure_fast_environ(posix_env) is True
            with mock.patch.object(
                posix_env, "decodevalue", bytes_only_520.__getitem__
            ):
                assert os.environ.get("UNICODE_VERSION", "17.0.0") == "17.0.0"
                assert unicode_data._read_env_version(True) == "17.0.0"
                assert unicode_data._read_env_version(False) == "17.0.0"
                assert _resolve_version("auto") == "17.0.0"
                assert unicode_data._get_env_version() == "17.0.0"
                assert load_unicode_data("auto").unicode_version == "17.0.0"

                raw_data[b"UNICODE_VERSION"] = b"5.2.0"
                assert unicode_data._read_env_version(True) == "5.2.0"
                assert unicode_data._read_env_version(False) == "5.2.0"
        finally:
            assert unicode_data._configure_fast_environ(orig_environ) is True


@pytest.mark.parametrize("attr", ["_data", "encodekey", "decodevalue"])
def test_unicode_version_env_descriptor_keyerror_returns_latest(
    monkeypatch: pytest.MonkeyPatch,
    attr: str,
) -> None:
    """KeyError raised by os._Environ._data/encodekey/decodevalue property descriptors returns '17.0.0'."""
    env_cls = _require_cpython_environ_class()
    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")

    def _raise_key_error(_self: object) -> object:
        raise KeyError("boom")

    with mock.patch.object(env_cls, attr, property(_raise_key_error), create=True):
        assert os.environ.get("UNICODE_VERSION", "17.0.0") == "17.0.0"
        assert unicode_data._read_env_version(True) == "17.0.0"
        assert unicode_data._read_env_version(False) == "17.0.0"
        assert _resolve_version("auto") == "17.0.0"
        assert unicode_data._get_env_version() == "17.0.0"
        assert load_unicode_data("auto").unicode_version == "17.0.0"

    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    with mock.patch.object(env_cls, attr, property(_raise_key_error), create=True):
        assert os.environ.get("UNICODE_VERSION", "17.0.0") == "17.0.0"
        assert unicode_data._read_env_version(True) == "17.0.0"
        assert unicode_data._read_env_version(False) == "17.0.0"


def test_unicode_version_env_replaced_instance_dict_honors_patched_get(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replacing os.environ.__dict__ with a dict containing or later patched with 'get' is honored."""
    _require_cpython_environ_class()
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    orig_dict: dict[str, object] = os.environ.__dict__

    # 1. Replace __dict__ directly with a copy containing "get"
    direct_calls = 0

    def _direct_get(key: str, default: str | None = None) -> str | None:
        nonlocal direct_calls
        direct_calls += 1
        if key == "UNICODE_VERSION":
            return "5.2.0"
        return default

    try:
        os.environ.__dict__ = {**orig_dict, "get": _direct_get}
        assert _resolve_version("auto") == "5.2.0"
        assert unicode_data._get_env_version() == "5.2.0"
        assert unicode_data._read_env_version(True) == "5.2.0"
        assert unicode_data._read_env_version(False) == "5.2.0"
        assert load_unicode_data("auto").unicode_version == "5.2.0"
        assert cell_len("🇺🇸\u200d🇬🇧") == 3
        assert direct_calls >= 6
    finally:
        os.environ.__dict__ = orig_dict

    # 2. Replace __dict__ with dict(orig_dict) then mock.patch.object(os.environ, "get", ...)
    patched_calls = 0

    def _patched_get(key: str, default: str | None = None) -> str | None:
        nonlocal patched_calls
        patched_calls += 1
        if key == "UNICODE_VERSION":
            return "4.1.0"
        return default

    try:
        os.environ.__dict__ = dict(orig_dict)
        with mock.patch.object(os.environ, "get", _patched_get):
            assert _resolve_version("auto") == "4.1.0"
            assert unicode_data._get_env_version() == "4.1.0"
            assert unicode_data._read_env_version(True) == "4.1.0"
            assert unicode_data._read_env_version(False) == "4.1.0"
            assert load_unicode_data("auto").unicode_version == "4.1.0"
            assert cell_len("🚀") == 1
            assert patched_calls >= 6
    finally:
        os.environ.__dict__ = orig_dict

    assert _resolve_version("auto") == "17.0.0"


def test_unicode_version_env_get_descriptor_class_access_runtime_error_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Descriptor on os._Environ.get raising RuntimeError on class access falls back cleanly."""
    env_cls = _require_cpython_environ_class()
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")

    class _InstanceOnlyGetDescriptor:
        def __init__(self) -> None:
            self.calls = 0

        def __get__(
            self, inst: object, owner: object = None
        ) -> typing.Callable[[str, str | None], str | None]:
            if inst is None:
                raise RuntimeError("instance only")

            def _get(key: str, default: str | None = None) -> str | None:
                self.calls += 1
                if key == "UNICODE_VERSION":
                    return "5.2.0"
                return default

            return _get

    desc = _InstanceOnlyGetDescriptor()
    with mock.patch.object(env_cls, "get", desc):
        assert os.environ.get("UNICODE_VERSION", "17.0.0") == "5.2.0"
        desc.calls = 0
        assert _resolve_version("auto") == "5.2.0"
        assert unicode_data._get_env_version() == "5.2.0"
        assert unicode_data._read_env_version(True) == "5.2.0"
        assert unicode_data._read_env_version(False) == "5.2.0"
        assert load_unicode_data("auto").unicode_version == "5.2.0"
        assert cell_len("🇺🇸\u200d🇬🇧") == 3
        assert desc.calls >= 6


UNQUALIFIED_NARROW_BASE_WIDE_EMOJI_ZWJ: tuple[str, ...] = (
    "\u2764\u200d\U0001f525",  # ❤‍🔥 Heart on Fire (unqualified)
    "\u2764\u200d\U0001fa79",  # ❤‍🩹 Mending Heart (unqualified)
    "\U0001f3f3\u200d\U0001f308",  # 🏳‍🌈 Rainbow Flag (unqualified)
    "\u26d3\u200d\U0001f4a5",  # ⛓‍💥 Broken Chain (unqualified)
)


@pytest.mark.parametrize(
    "sequence",
    UNQUALIFIED_NARROW_BASE_WIDE_EMOJI_ZWJ
    + (
        "\U0001f62e\u200d\U0001f4a8",  # 😮‍💨 Face Exhaling (wide base)
        "\U0001f426\u200d\U0001f525",  # 🐦‍🔥 Phoenix (wide base)
        "\U0001f3f3\u200d\u26a7\ufe0f",  # 🏳‍⚧️ Transgender Flag (unqualified + VS16)
        "\U0001f441\u200d\U0001f5e8\ufe0f",  # 👁‍🗨️ Eye in Speech Bubble (unqualified + VS16)
        "\U0001f575\u200d\u2640\ufe0f",  # 🕵‍♀️ Woman Detective (unqualified + VS16)
    ),
)
def test_unqualified_narrow_base_wide_emoji_zwj_five_way_parity(
    sequence: str,
) -> None:
    """Unqualified narrow-base + wide-emoji ZWJ sequences measure width 2 across all cells APIs."""
    assert cell_len(sequence) == 2
    assert cached_cell_len(sequence) == 2
    assert _cell_len(sequence, "17.0.0") == 2

    # Uncached long-string _cell_len path (len >= 512)
    long_seq = sequence * 180
    assert len(long_seq) >= 512
    assert cell_len(long_seq) == 360

    assert split_graphemes(sequence) == ([(0, len(sequence), 2)], 2)
    assert split_text(sequence, 1) == (" ", " ")
    assert _split_text(sequence, 1) == (" ", " ")

    for sample, expected_width in ((sequence, 2), (f"a{sequence}b", 4)):
        spans, total = split_graphemes(sample)
        assert total == expected_width
        assert cell_len(sample) == expected_width
        _assert_contiguous_spans(sample, spans)
        for cut in range(-1, expected_width + 2):
            expected_pair = _expected_split_from_graphemes(sample, cut)
            assert split_text(sample, cut) == expected_pair
            assert _split_text(sample, cut) == expected_pair
            left, right = expected_pair
            assert cell_len(left) == min(max(0, cut), expected_width)
            assert cell_len(left) + cell_len(right) == expected_width

    assert set_cell_size(sequence, 0) == ""
    assert set_cell_size(sequence, 1) == " "
    assert set_cell_size(sequence, 2) == sequence
    assert set_cell_size(sequence, 3) == f"{sequence} "

    assert chop_cells(sequence, 1) == [sequence]
    assert chop_cells(sequence, 2) == [sequence]
    assert chop_cells(f"{sequence}{sequence}", 2) == [sequence, sequence]
    assert chop_cells(f"a{sequence}b", 2) == ["a", sequence, "b"]
    assert chop_cells(f"a{sequence}b", 3) == [f"a{sequence}", "b"]


def test_all_emoji_catalog_zwj_base_vs16_stripped_width_two() -> None:
    """Every ZWJ emoji in rich._emoji_codes.EMOJI stays width 2 even if base VS16 is omitted."""
    zwj_emojis = sorted({value for value in EMOJI.values() if "\u200d" in value})
    assert len(zwj_emojis) == 718
    for seq in zwj_emojis:
        parts = seq.split("\u200d")
        if len(parts[0]) >= 2 and parts[0][1] == "\ufe0f":
            stripped = parts[0][0] + parts[0][2:] + "\u200d" + "\u200d".join(parts[1:])
            assert cell_len(stripped) == 2
            assert _cell_len(stripped, "17.0.0") == 2
            assert split_graphemes(stripped) == ([(0, len(stripped), 2)], 2)
            assert _split_text(stripped, 1) == (" ", " ")


def test_unqualified_narrow_base_wide_emoji_zwj_all_21_unicode_versions() -> None:
    """Narrow-base + wide-emoji ZWJ sequences respect all 21 Unicode version tables consistently."""
    assert len(UNICODE_VERSIONS) == 21
    # Verify version-specific wide-emoji transition for ❤‍🔥, 🏳‍🌈, ⛓‍💥 (9.0.0+) and ❤‍🩹 (12.0.0+).
    version_cases: tuple[tuple[str, int], ...] = (
        ("\u2764\u200d\U0001f525", 9),  # ❤‍🔥 (🔥 widened in 9.0.0)
        ("\U0001f3f3\u200d\U0001f308", 9),  # 🏳‍🌈 (🌈 widened in 9.0.0)
        ("\u26d3\u200d\U0001f4a5", 9),  # ⛓‍💥 (💥 widened in 9.0.0)
        ("\u2764\u200d\U0001fa79", 12),  # ❤‍🩹 (🩹 widened in 12.0.0)
    )
    for version in UNICODE_VERSIONS:
        major = int(version.split(".")[0])
        for seq, wide_since in version_cases:
            expected = 2 if major >= wide_since else 1
            assert cell_len(seq, version) == expected
            assert _cell_len(seq, version) == expected
            assert split_graphemes(seq, version) == (
                [(0, len(seq), expected)],
                expected,
            )
            for cut in (-1, 0, 1, 2, 3):
                left, right = split_text(seq, cut, version)
                expected_pair = _expected_split_from_graphemes(seq, cut, version)
                assert (left, right) == expected_pair
                assert _split_text(seq, cut, version) == expected_pair
                assert _cell_len(left, version) == min(max(0, cut), expected)
                assert _cell_len(left, version) + _cell_len(right, version) == expected
            if expected == 2:
                assert set_cell_size(seq, 1, version) == " "
                assert set_cell_size(seq, 2, version) == seq
            else:
                assert set_cell_size(seq, 1, version) == seq
                assert set_cell_size(seq, 2, version) == f"{seq} "
            assert chop_cells(seq, 1, version) == [seq]

        # Narrow+narrow ZWJ without VS16 (🏳‍⚧, 👁‍🗨) stays width 1 across all 21 versions
        # while their trailing-VS16 forms (🏳‍⚧️, 👁‍🗨️, 🕵‍♀️) stay width 2 (matching narrow_to_wide).
        for bare_seq in ("\U0001f3f3\u200d\u26a7", "\U0001f441\u200d\U0001f5e8"):
            assert cell_len(bare_seq, version) == 1
            assert _cell_len(bare_seq, version) == 1
            assert split_graphemes(bare_seq, version) == ([(0, len(bare_seq), 1)], 1)
            assert _split_text(bare_seq, 1, version) == (bare_seq, "")
            assert set_cell_size(bare_seq, 1, version) == bare_seq
            assert chop_cells(bare_seq, 1, version) == [bare_seq]


@pytest.mark.parametrize(
    "text,expected_spans,expected_width",
    [
        # Non-emoji ASCII / keycap digits / punctuation / box-drawing + ZWJ + wide emoji stay narrow
        ("1\u200d\U0001f525", [(0, 3, 1)], 1),
        ("0\u200d\U0001f525", [(0, 3, 1)], 1),
        ("#\u200d\U0001f525", [(0, 3, 1)], 1),
        ("*\u200d\U0001f525", [(0, 3, 1)], 1),
        ("a\u200d\U0001f525", [(0, 3, 1)], 1),
        ("'a'\u200d\U0001f525", [(0, 1, 1), (1, 2, 1), (2, 5, 1)], 3),
        ("X\u200d\U0001f525", [(0, 3, 1)], 1),
        (" \u200d\U0001f525", [(0, 3, 1)], 1),
        ("─\u200d\U0001f525", [(0, 3, 1)], 1),
        # Intervening zero-width before ZWJ blocks widening
        ("\u2764\u200b\u200d\U0001f525", [(0, 4, 1)], 1),
        ("\u2764\ufe0e\u200d\U0001f525", [(0, 4, 1)], 1),
        ("\u2764\u0301\u200d\U0001f525", [(0, 4, 1)], 1),
        # No double-widening to 3 on trailing VS16, skin tone, or chained ZWJ
        ("\u2764\u200d\U0001f525\ufe0f", [(0, 4, 2)], 2),
        ("\u2764\u200d\U0001f525\U0001f3fd", [(0, 4, 2)], 2),
        ("\u2764\u200d\U0001f525\u200d\U0001f525", [(0, 5, 2)], 2),
        ("\u2764\u200d\U0001f525\u200d\u2640\ufe0f", [(0, 6, 2)], 2),
        ("\u2764\ufe0f\u200d\U0001f525", [(0, 4, 2)], 2),
        ("\u270c\U0001f3fd\u200d\U0001f525", [(0, 4, 2)], 2),
        # Chained narrow + narrow + wide widens once to 2 and never double-widens
        ("\u2764\u200d\u2640\u200d\U0001f525", [(0, 5, 2)], 2),
        ("\u2764\u200d\u2640\u200d\U0001f525\ufe0f", [(0, 6, 2)], 2),
        # Double ZWJ splits into base (1) + wide emoji (2) = 3
        ("\u2764\u200d\u200d\U0001f525", [(0, 3, 1), (3, 4, 2)], 3),
    ],
)
def test_narrow_base_wide_emoji_zwj_guards_and_no_double_widening(
    text: str,
    expected_spans: list[tuple[int, int, int]],
    expected_width: int,
) -> None:
    """Non-emoji ZWJ+wide-emoji guards stay narrow and valid sequences never double-widen to 3."""
    assert cell_len(text) == expected_width
    assert _cell_len(text, "17.0.0") == expected_width
    assert split_graphemes(text) == (expected_spans, expected_width)

    for cut in range(-1, expected_width + 2):
        expected_pair = _expected_split_from_graphemes(text, cut)
        assert split_text(text, cut) == expected_pair
        assert _split_text(text, cut) == expected_pair
        left, right = expected_pair
        assert cell_len(left) == min(max(0, cut), expected_width)
        assert cell_len(left) + cell_len(right) == expected_width


def test_unqualified_narrow_base_wide_emoji_zwj_table_and_panel_alignment() -> None:
    """Table and Panel.fit containing ❤‍🔥, ❤‍🩹, 🏳‍🌈, ⛓‍💥, 🏳‍⚧️, 👁‍🗨️ render exact rectangular borders."""

    def _render(renderable: Table | Panel, width: int = 40) -> list[str]:
        con = Console(
            file=io.StringIO(),
            width=width,
            height=30,
            record=True,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            _environ={},
        )
        con.print(renderable)
        return con.export_text(styles=False).splitlines()

    pairs: tuple[tuple[str, str], ...] = (
        ("\u2764\u200d\U0001f525", "\u2764\ufe0f\u200d\U0001f525"),  # ❤‍🔥 vs ❤️‍🔥
        ("\u2764\u200d\U0001fa79", "\u2764\ufe0f\u200d\U0001fa79"),  # ❤‍🩹 vs ❤️‍🩹
        (
            "\U0001f3f3\u200d\U0001f308",
            "\U0001f3f3\ufe0f\u200d\U0001f308",
        ),  # 🏳‍🌈 vs 🏳️‍🌈
        ("\u26d3\u200d\U0001f4a5", "\u26d3\ufe0f\u200d\U0001f4a5"),  # ⛓‍💥 vs ⛓️‍💥
        (
            "\U0001f3f3\u200d\u26a7\ufe0f",
            "\U0001f3f3\ufe0f\u200d\u26a7\ufe0f",
        ),  # 🏳‍⚧️ vs 🏳️‍⚧️
        (
            "\U0001f441\u200d\U0001f5e8\ufe0f",
            "\U0001f441\ufe0f\u200d\U0001f5e8\ufe0f",
        ),  # 👁‍🗨️ vs 👁️‍🗨️
    )

    line_text = " ".join(unq for unq, _ in pairs)
    assert cell_len(line_text) == 17  # 6 * 2 + 5 spaces
    panel_lines = _render(Panel.fit(line_text), width=40)
    assert len(panel_lines) == 3
    assert [cell_len(line) for line in panel_lines] == [21, 21, 21]
    assert line_text in panel_lines[1]

    table = Table(box=box.SQUARE, show_header=True)
    table.add_column("Unqualified")
    table.add_column("Qualified")
    for unq, qual in pairs:
        assert cell_len(unq) == cell_len(qual) == 2
        table.add_row(f"{unq} OK", f"{qual} OK")

    table_lines = _render(table, width=40)
    assert len(table_lines) == 10  # top + header + sep + 6 rows + bottom
    assert len({cell_len(line) for line in table_lines}) == 1
    expected_width = cell_len(table_lines[0])
    for row in table_lines[3:-1]:
        assert row.startswith("│") and row.endswith("│")
        assert cell_len(row) == expected_width
