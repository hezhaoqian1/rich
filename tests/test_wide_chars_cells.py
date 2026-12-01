"""Regression tests for rich.cells boundary handling, ZWJ parity, and chop_cells."""

from __future__ import annotations

import inspect
import io
import os
import pickle
import random
import typing
from collections.abc import Iterator, Mapping, Sequence
from unittest import mock

import pytest

import rich._unicode_data as unicode_data
import rich.cells as cells_module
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
    """Minimal read-only Mapping to exercise custom os.environ replacements."""

    def __init__(self, values: dict[str, str]) -> None:
        self._values = dict(values)

    def __getitem__(self, key: str) -> str:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)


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

    # On Windows, env var names are case-insensitive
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
    """Replacing os.environ with a plain dict or custom Mapping resolves live."""
    # Warm cache under 17.0.0 first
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

    # 2. Custom read-only Mapping (restore before pytest teardown writes PYTEST_CURRENT_TEST)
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
        assert load_unicode_data("auto").unicode_version == "4.1.0"
        assert cell_len("🚀") == 1
        assert cached_cell_len("🚀") == 1
        assert get_character_cell_size("🚀") == 1

    # 2. mock.patch.object(os.environ, "get", ...) including SpinnerColumn("earth")
    with mock.patch.object(os.environ, "get", return_value="4.1.0"):
        assert _resolve_version("auto") == "4.1.0"
        assert load_unicode_data("auto").unicode_version == "4.1.0"
        assert SpinnerColumn("earth").get_table_column().no_wrap is False

    assert _resolve_version("auto") == "17.0.0"
    assert SpinnerColumn("earth").get_table_column().no_wrap is True

    # 3. Also honored when UNICODE_VERSION is currently set in os.environ
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    with mock.patch.object(os.environ, "get", return_value="5.2.0"):
        assert _resolve_version("auto") == "5.2.0"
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
        assert load_unicode_data("auto").unicode_version == "8.0.0"
        assert cell_len("🚀") == 1


def test_unicode_version_env_latest_and_auto_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UNICODE_VERSION unset, 'latest', and uncanonical values canonicalize under 'auto'."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    assert _resolve_version("auto") == "17.0.0"
    assert load_unicode_data("auto").unicode_version == "17.0.0"

    monkeypatch.setenv("UNICODE_VERSION", "latest")
    assert _resolve_version("auto") == "17.0.0"
    assert load_unicode_data("auto").unicode_version == "17.0.0"

    monkeypatch.setenv("UNICODE_VERSION", "8.0")
    assert _resolve_version("auto") == "8.0.0"
    assert load_unicode_data("auto").unicode_version == "8.0.0"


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


_REF_SKIN_TONES = frozenset(
    {"\U0001f3fb", "\U0001f3fc", "\U0001f3fd", "\U0001f3fe", "\U0001f3ff"}
)
_REF_NARROW_MODIFIER_BASES = frozenset(
    {
        "\u261d",
        "\u26f9",
        "\u270c",
        "\u270d",
        "\U0001f3cb",
        "\U0001f3cc",
        "\U0001f574",
        "\U0001f575",
        "\U0001f590",
    }
)
_REF_PRE_EMOJI_WIDE = frozenset(
    {
        "4.1.0",
        "5.0.0",
        "5.1.0",
        "5.2.0",
        "6.0.0",
        "6.1.0",
        "6.2.0",
        "6.3.0",
        "7.0.0",
        "8.0.0",
    }
)
_REF_PRE_RI = frozenset({"4.1.0", "5.0.0", "5.1.0", "5.2.0"})


def _ref_char_width(character: str, widths: Sequence[tuple[int, int, int]]) -> int:
    codepoint = ord(character)
    if codepoint < 32 or 0x07F <= codepoint < 0x0A0:
        return 0
    if codepoint > widths[-1][1]:
        return 1
    lo = 0
    hi = len(widths) - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        start, end, width = widths[mid]
        if codepoint < start:
            hi = mid - 1
        elif codepoint > end:
            lo = mid + 1
        else:
            return width
    return 1


def _ref_can_zwj_join(next_character: str, pair_ri: bool) -> bool:
    codepoint = ord(next_character)
    if codepoint < 0x80:
        return next_character.isalnum()
    if codepoint < 0xA0 or next_character.isspace():
        return False
    if codepoint == 0x2026:
        return False
    if 0x2500 <= codepoint <= 0x259F:
        return False
    if (
        0x2E80 <= codepoint <= 0x9FFF
        or 0xAC00 <= codepoint <= 0xD7AF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0xFF00 <= codepoint <= 0xFFEF
        or 0x20000 <= codepoint <= 0x3FFFF
    ):
        return False
    if pair_ri and 0x1F1E6 <= codepoint <= 0x1F1FF:
        return False
    return True


def _ref_zwj_widen(
    last_measured_character: str | None,
    joined_character: str,
    narrow_to_wide: frozenset[str],
    widen_emoji: bool,
    widths: Sequence[tuple[int, int, int]],
) -> tuple[int, str | None]:
    if (
        last_measured_character is not None
        and not last_measured_character.isascii()
        and last_measured_character in narrow_to_wide
        and not joined_character.isascii()
    ):
        if widen_emoji and _ref_char_width(joined_character, widths) == 2:
            return 1, None
        if joined_character in narrow_to_wide:
            return 0, joined_character
    return 0, None


def _ref_cell_len_char_by_char(text: str, version: str) -> int:
    """Reference character-by-character cell_len implementation with no fast paths."""
    table = load_unicode_data(version)
    widths = table.widths
    narrow_to_wide = table.narrow_to_wide
    widen_emoji = version not in _REF_PRE_EMOJI_WIDE
    pair_ri = version not in _REF_PRE_RI
    total_width = 0
    last_measured_character: str | None = None
    last_character_width = 0
    index = 0
    count = len(text)
    while index < count:
        character = text[index]
        if character == "\u200d":
            if total_width and index + 1 < count:
                joined_character = text[index + 1]
                if _ref_can_zwj_join(joined_character, pair_ri):
                    index += 1
                    zwj_widen, last_measured_character = _ref_zwj_widen(
                        last_measured_character,
                        joined_character,
                        narrow_to_wide,
                        widen_emoji,
                        widths,
                    )
                    total_width += zwj_widen
                    last_character_width = 0
                else:
                    last_measured_character = None
            else:
                last_measured_character = None
        elif character == "\ufe0f":
            if last_measured_character:
                total_width += last_measured_character in narrow_to_wide
                last_measured_character = None
        else:
            character_width = _ref_char_width(character, widths)
            if character_width:
                last_measured_character = character
                last_character_width = character_width
                total_width += character_width
            else:
                if (
                    widen_emoji
                    and character in _REF_SKIN_TONES
                    and last_character_width == 1
                    and last_measured_character in _REF_NARROW_MODIFIER_BASES
                ):
                    total_width += 1
                last_measured_character = None
        index += 1
    return total_width


def _ref_split_graphemes_char_by_char(
    text: str, version: str
) -> tuple[list[tuple[int, int, int]], int]:
    """Reference character-by-character split_graphemes implementation with no fast paths."""
    table = load_unicode_data(version)
    widths = table.widths
    narrow_to_wide = table.narrow_to_wide
    widen_emoji = version not in _REF_PRE_EMOJI_WIDE
    pair_ri = version not in _REF_PRE_RI
    count = len(text)
    index = 0
    last_measured_character: str | None = None
    last_character_width = 0
    total_width = 0
    spans: list[tuple[int, int, int]] = []
    while index < count:
        character = text[index]
        if character == "\u200d" or character == "\ufe0f":
            if not spans:
                spans.append((index, index + 1, 0))
                index += 1
                continue
            if character == "\u200d":
                zwj_widen = 0
                if total_width and index < count - 1:
                    joined_character = text[index + 1]
                    if _ref_can_zwj_join(joined_character, pair_ri):
                        index += 2
                        zwj_widen, last_measured_character = _ref_zwj_widen(
                            last_measured_character,
                            joined_character,
                            narrow_to_wide,
                            widen_emoji,
                            widths,
                        )
                        last_character_width = 0
                    else:
                        index += 1
                        last_measured_character = None
                else:
                    index += 1
                    last_measured_character = None
                start, _end, cell_length = spans[-1]
                if zwj_widen:
                    cell_length += zwj_widen
                    total_width += zwj_widen
                spans[-1] = (start, index, cell_length)
            else:
                index += 1
                start, _end, cell_length = spans[-1]
                if last_measured_character:
                    if last_measured_character in narrow_to_wide:
                        cell_length += 1
                        total_width += 1
                    last_measured_character = None
                spans[-1] = (start, index, cell_length)
            continue

        if (
            "\U0001f1e6" <= character <= "\U0001f1ff"
            and pair_ri
            and index + 1 < count
            and "\U0001f1e6" <= text[index + 1] <= "\U0001f1ff"
        ):
            last_measured_character = None
            spans.append((index, index + 2, 2))
            index += 2
            total_width += 2
            continue

        character_width = _ref_char_width(character, widths)
        if character_width:
            last_measured_character = character
            last_character_width = character_width
            spans.append((index, index + 1, character_width))
            index += 1
            total_width += character_width
        else:
            if spans:
                start, _end, cell_length = spans[-1]
                if (
                    widen_emoji
                    and character in _REF_SKIN_TONES
                    and last_character_width == 1
                    and last_measured_character in _REF_NARROW_MODIFIER_BASES
                ):
                    cell_length += 1
                    total_width += 1
                spans[-1] = (start, index + 1, cell_length)
            else:
                spans.append((index, index + 1, 0))
            index += 1
            last_measured_character = None
    return spans, total_width


DIFFERENTIAL_EDGE_SEQUENCES: tuple[str, ...] = (
    "",
    "hello",
    "a" * 600,
    "\x1b",
    "\x00a\x1b",
    "\x1b\u200da",
    "a\x1b\u200db",
    "a\x1b\ufe0f",
    "\x1b\x1b\u200d\ufe0f",
    "简体中文",
    "cafe\u0301中文🚀เป็นเกม",
    "\u0301abc",
    "\u200b\u0301中\u0301",
    "\u0487a\u0487",
    "a\u200db\u200dc",
    "a\u200d\u200db",
    "a\u200d\ufe0f",
    "a\u200d\U0001f3fd",
    "\u200d",
    "\u200d\u200d",
    "\u200da",
    "\u200d\ufe0f",
    "\u200d\U0001f3fd",
    "a\u200d",
    "中\u200d",
    "\u2764\u200d",
    "\u200b\u200d😀",
    "a\u200d中",
    "a\u200d ",
    "a\u200d…",
    "a\u200d│",
    "a\u200d\n",
    "a\u200d\x85",
    "\u2764\ufe0f\u200d🔥",
    "\u2764\u200d🔥",
    "\u2764\u200d\U0001fa79",
    "\u2764\u200d\u2640\ufe0f",
    "\u2764\u200d\u2640\u200d🔥",
    "\u2764\u200d\u200d🔥",
    "\u2764\u200d\ufe0f\ufe0f",
    "\u2764\u200d\u200d\ufe0f",
    "\u2764\u200d1\ufe0f",
    "👨\u200d👩\u200d👧\u200d👦",
    "\U0001f3f3\u200d🌈",
    "\U0001f3f3\ufe0f\u200d🌈",
    "\U0001f575\u200d\u2640\ufe0f",
    "\U0001f575\U0001f3fd\u200d\u2640\ufe0f",
    "🇺🇸\u200d🇬🇧",
    "🇺🇸\u200d👩",
    "🇬\u200d🇧",
    "👩\u200d🇺🇸",
    "\ufe0f",
    "\ufe0f\ufe0f",
    "a\ufe0f",
    "中\ufe0f",
    "\u2764\ufe0f",
    "\u2764\ufe0f\ufe0f",
    "\u2764\u0301\ufe0f",
    "\u2764\x00\ufe0f",
    "1\ufe0f\u20e3",
    "#\ufe0f\u20e3",
    "\U0001f3fb",
    "\U0001f3fd",
    "\U0001f3fd\U0001f3fd",
    "\U0001f3fd\ufe0f",
    "\U0001f3fd\u200d🔥",
    "\u261d\U0001f3fd",
    "\u261d\u0301\U0001f3fd",
    "\u261d\x00\U0001f3fb",
    "\u270c\ufe0f\U0001f3fd",
    "\u270c\U0001f3fd\ufe0f",
    "👍\U0001f3fd",
    "a\U0001f3fd",
    "中\U0001f3fd",
    "\x1b\U0001f3fd",
    "\u270c\U0001f3fd\U0001f3fe",
    "\u270c\u200d\U0001f3fd",
    "\u270c\u200d\u200d\U0001f3fd",
    "\U0001f3cb\U0001f3fd\u200d\u2642\ufe0f",
    "a\u200db\ufe0fc\U0001f3fdd",
    "\u2764\ufe0f\u261d\U0001f3fd\u2764\u200d🔥",
    "abcdef\u2764\ufe0fghijkl",
    "abcdef\u200dghijkl",
    "中文测试\u2764\ufe0f简体中文",
    "abc\x1bdef\u200dxyz",
    "abc\ufe0f",
    "中文\u200d",
    "abc\U0001f3fd",
    "🇺",
    "🇺🇸",
    "🇺🇸🇺",
    "🇺🇸🇬🇧",
    "🇨🇳🇺🇸🇨",
    "🇺🇸\u0301",
    "🇺🇸\ufe0f",
    "🇺🇸\U0001f3fd",
)


def test_differential_all_21_unicode_versions_edge_and_long_sequences() -> None:
    """Chunk-jumping _cell_len and modifier-free split_graphemes match reference across all 21 Unicode versions."""
    assert len(UNICODE_VERSIONS) == 21
    long_modifier_free = "简体中文日本語한국어cafe\u0301🚀เป็นเกม\x1b " * 60
    long_mixed_complex = (
        "简体中文abc123\u2764\ufe0f\u200d🔥\u261d\u0301\U0001f3fd"
        "\u270c\U0001f3fd🇺🇸\u200d🇬🇧a\u200d\u200db\x1b\u200da "
    ) * 40
    assert len(long_modifier_free) > 1000
    assert len(long_mixed_complex) > 1000

    corpus = DIFFERENTIAL_EDGE_SEQUENCES + (long_modifier_free, long_mixed_complex)
    for version in UNICODE_VERSIONS:
        for sample in corpus:
            expected_len = _ref_cell_len_char_by_char(sample, version)
            expected_spans, expected_span_len = _ref_split_graphemes_char_by_char(
                sample, version
            )
            assert expected_len == expected_span_len
            assert cell_len(sample, version) == expected_len
            assert _cell_len(sample, version) == expected_len
            assert cached_cell_len(sample, version) == expected_len
            assert split_graphemes(sample, version) == (
                expected_spans,
                expected_span_len,
            )


def test_differential_all_21_unicode_versions_randomized_fuzz() -> None:
    """Seeded randomized edge-case alphabet matches char-by-char reference across all 21 Unicode versions."""
    rng = random.Random(20261201)
    alphabet = [
        "a",
        "1",
        " ",
        "中",
        "あ",
        "🚀",
        "🔥",
        "\u2764",
        "\u261d",
        "\u270c",
        "\u2640",
        "\u200d",
        "\ufe0f",
        "\U0001f3fb",
        "\U0001f3fd",
        "\U0001f1fa",
        "\U0001f1f8",
        "\u0301",
        "\u0487",
        "\x1b",
        "\x00",
        "\u200b",
    ]
    samples = ["".join(rng.choices(alphabet, k=rng.randint(0, 14))) for _ in range(150)]
    for version in UNICODE_VERSIONS:
        for sample in samples:
            expected_len = _ref_cell_len_char_by_char(sample, version)
            expected_spans, expected_span_len = _ref_split_graphemes_char_by_char(
                sample, version
            )
            assert cell_len(sample, version) == expected_len
            assert _cell_len(sample, version) == expected_len
            assert split_graphemes(sample, version) == (
                expected_spans,
                expected_span_len,
            )


def test_per_version_char_size_cache_bounded_and_cleared_with_public_api() -> None:
    """Per-version char-size cache stays bounded (<=21 versions x 4096 chars) and clears with get_character_cell_size."""
    get_char_size_for_version = cells_module._get_char_size_for_version
    cell_len_resolved = cells_module._cell_len_resolved

    get_character_cell_size.cache_clear()
    cached_cell_len.cache_clear()
    assert get_character_cell_size.cache_info().currsize == 0
    assert get_char_size_for_version.cache_info().currsize == 0

    # Pure double-cell CJK bypasses _get_char_size_for_version entirely via _DOUBLE_CELL_RE
    wide_5000 = "".join(chr(0x4E00 + i) for i in range(5000))
    for version in UNICODE_VERSIONS:
        assert cell_len_resolved(wide_5000, version) == 10_000
        assert cell_len(wide_5000, version) == 10_000
        spans, total = split_graphemes(wide_5000[:100], version)
        assert total == 200 and len(spans) == 100
    assert get_char_size_for_version.cache_info().currsize == 0

    # Mixed string with >4096 distinct CJK characters exercises per-version char-size caches across all 21 versions
    mixed_wide_5001 = "a" + wide_5000
    for version in UNICODE_VERSIONS:
        assert cell_len_resolved(mixed_wide_5001, version) == 10_001
        assert cell_len(mixed_wide_5001, version) == 10_001
        spans, total = split_graphemes(mixed_wide_5001[:101], version)
        assert total == 201 and len(spans) == 101

    # Flood invalid version strings through public APIs: must canonicalize and never pollute per-version cache
    for i in range(200):
        assert cell_len("中文🚀", f"invalid-ver-{i}") == 6
        assert get_character_cell_size("中", f"invalid-ver-{i}") == 2

    outer_info = get_char_size_for_version.cache_info()
    assert outer_info.maxsize == 64
    assert outer_info.currsize == len(UNICODE_VERSIONS) == 21
    for version in UNICODE_VERSIONS:
        inner_info = getattr(get_char_size_for_version(version), "cache_info")()
        assert inner_info.maxsize == 4096
        assert inner_info.currsize <= 4096

    # Public cache_clear() must clear BOTH _get_character_cell_size and _get_char_size_for_version
    get_character_cell_size.cache_clear()
    assert get_character_cell_size.cache_info().currsize == 0
    assert get_char_size_for_version.cache_info().currsize == 0

    # Public get_character_cell_size still tracks hits and bounds cleanly after clear
    assert get_character_cell_size("🚀", "17.0.0") == 2
    assert get_character_cell_size("🚀", "17.0.0") == 2
    public_info = get_character_cell_size.cache_info()
    assert public_info.maxsize == 4096
    assert public_info.currsize == 1
    assert public_info.hits >= 1


def test_canonical_unicode_version_skips_resolver_across_all_21_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Passing any canonical version in UNICODE_VERSIONS skips _resolve_unicode_version across all cell APIs."""
    get_character_cell_size.cache_clear()
    cached_cell_len.cache_clear()

    resolve_calls: list[str] = []

    def spy_resolve(version: str) -> str:
        resolve_calls.append(version)
        return _resolve_version(version)

    monkeypatch.setattr(cells_module, "_resolve_unicode_version", spy_resolve)

    rocket = "🚀"
    sample = "中文🚀"
    long_sample = sample * 200
    assert len(long_sample) == 600

    for version in UNICODE_VERSIONS:
        expected_rocket = 1 if version in cells_module._PRE_EMOJI_WIDE_VERSIONS else 2
        expected_sample = 4 + expected_rocket
        expected_long = expected_sample * 200

        # Cache miss and cache hit on get_character_cell_size
        assert get_character_cell_size(rocket, version) == expected_rocket
        assert get_character_cell_size(rocket, version) == expected_rocket
        assert cached_cell_len(sample, version) == expected_sample
        assert cell_len(sample, version) == expected_sample
        assert cell_len(long_sample, version) == expected_long
        assert _cell_len(sample, version) == expected_sample

        spans, total = split_graphemes(sample, version)
        assert total == expected_sample
        assert spans == [(0, 1, 2), (1, 2, 2), (2, 3, expected_rocket)]

        # Cropping (exercises _split_text) and padding
        assert set_cell_size(sample, 3, version) == "中 "
        assert set_cell_size(sample, expected_sample + 2, version) == sample + "  "
        assert split_text(sample, 2, version) == ("中", "文🚀")
        assert chop_cells(sample, 2, version) == ["中", "文", "🚀"]

    assert resolve_calls == []


def test_non_canonical_and_auto_versions_still_use_resolver_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """'auto', 'latest', and partial/non-canonical versions resolve via _resolve_unicode_version and reflect env."""
    get_character_cell_size.cache_clear()
    cached_cell_len.cache_clear()

    resolve_calls: list[str] = []

    def spy_resolve(version: str) -> str:
        resolve_calls.append(version)
        return _resolve_version(version)

    monkeypatch.setattr(cells_module, "_resolve_unicode_version", spy_resolve)

    rocket = "🚀"
    rockets = "🚀🚀🚀"

    # 1. Dynamic 'auto' resolution under UNICODE_VERSION=8.0.0 -> 17.0.0 without cache_clear()
    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    assert get_character_cell_size(rocket, "auto") == 1
    assert cached_cell_len(rockets, "auto") == 3
    assert cell_len(rockets, "auto") == 3
    assert split_graphemes(rockets, "auto") == ([(0, 1, 1), (1, 2, 1), (2, 3, 1)], 3)
    assert set_cell_size(rockets, 2, "auto") == "🚀🚀"
    assert chop_cells(rockets, 2, "auto") == ["🚀🚀", "🚀"]
    assert split_text(rockets, 2, "auto") == ("🚀🚀", "🚀")
    assert resolve_calls == ["auto"] * 7

    resolve_calls.clear()
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    assert get_character_cell_size(rocket, "auto") == 2
    assert cached_cell_len(rockets, "auto") == 6
    assert cell_len(rockets, "auto") == 6
    assert split_graphemes(rockets, "auto") == ([(0, 1, 2), (1, 2, 2), (2, 3, 2)], 6)
    assert set_cell_size(rockets, 2, "auto") == "🚀"
    assert chop_cells(rockets, 2, "auto") == ["🚀", "🚀", "🚀"]
    assert split_text(rockets, 2, "auto") == ("🚀", "🚀🚀")
    assert resolve_calls == ["auto"] * 7

    # 2. 'latest' and partial/non-canonical versions ('17.0', '15.0', '8.0') bypass env and call resolver
    monkeypatch.setenv("UNICODE_VERSION", "5.2.0")
    for spec, expected_rocket in (
        ("latest", 2),
        ("17.0", 2),
        ("15.0", 2),
        ("8.0", 1),
    ):
        resolve_calls.clear()
        expected_pair = expected_rocket * 2
        expected_crop = "🚀" if expected_rocket == 2 else "🚀🚀"
        expected_chop = ["🚀", "🚀"] if expected_rocket == 2 else ["🚀🚀"]

        assert get_character_cell_size(rocket, spec) == expected_rocket
        assert cached_cell_len("🚀🚀", spec) == expected_pair
        assert cell_len("🚀🚀", spec) == expected_pair
        assert split_graphemes("🚀🚀", spec) == (
            [(0, 1, expected_rocket), (1, 2, expected_rocket)],
            expected_pair,
        )
        assert set_cell_size("🚀🚀", 2, spec) == expected_crop
        assert chop_cells("🚀🚀", 2, spec) == expected_chop
        assert resolve_calls == [spec] * 6


def test_single_char_and_box_drawing_fast_path_skips_resolver_across_all_21_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-char _SINGLE_CELLS, box-drawing runs, and non-_SINGLE_CELLS chars match exact widths with 0 resolver calls."""
    resolve_calls: list[str] = []

    def spy_resolve(version: str) -> str:
        resolve_calls.append(version)
        return _resolve_version(version)

    monkeypatch.setattr(cells_module, "_resolve_unicode_version", spy_resolve)

    single_cell_chars = ("│", "─", "┌", "╭", "■", "●", "⣿", "é", "α", "Ж")
    for ch in single_cell_chars:
        assert len(ch) == 1
        assert ch in cells_module._SINGLE_CELLS
        # Even with "auto", _SINGLE_CELLS fast path returns 1 without resolving version
        assert cell_len(ch, "auto") == 1
        assert _cell_len(ch, "auto") == 1

    box_drawing_runs = ("┌──┐", "│─┼│", "╰──╯", "╔═══╗", "⠁⠂⠃⠄")
    for run in box_drawing_runs:
        assert cells_module._is_single_cell_widths(run)
        assert cell_len(run, "auto") == len(run)
        assert _cell_len(run, "auto") == len(run)

    # '★' (U+2605) is NOT in _SINGLE_CELLS, plus control/combining/wide single chars
    non_fast_single_chars = ("★", "\x00", "\u00ad", "\u0487", "中", "🚀")
    for ch in non_fast_single_chars:
        assert len(ch) == 1
        assert ch not in cells_module._SINGLE_CELLS

    for version in UNICODE_VERSIONS:
        for ch in single_cell_chars:
            assert cell_len(ch, version) == 1
            assert _cell_len(ch, version) == 1
        for run in box_drawing_runs:
            assert cell_len(run, version) == len(run)
            assert _cell_len(run, version) == len(run)
        for ch in non_fast_single_chars:
            expected = _ref_cell_len_char_by_char(ch, version)
            assert cell_len(ch, version) == expected
            assert _cell_len(ch, version) == expected

    assert resolve_calls == []


def test_double_cell_re_exhaustive_21_versions_invariant() -> None:
    """Every single codepoint matched by _DOUBLE_CELL_RE has width == 2 across all 21 Unicode versions."""
    double_cell_re = cells_module._DOUBLE_CELL_RE
    special_cell_re = cells_module._SPECIAL_CELL_RE
    complex_grapheme_re = cells_module._COMPLEX_GRAPHEME_RE

    assert double_cell_re.fullmatch("") is None

    ranges = (
        (0x3000, 0x3029),
        (0x3041, 0x3096),
        (0x309B, 0x30FF),
        (0x3400, 0x4DB5),
        (0x4E00, 0x9FBB),
        (0xAC00, 0xD7A3),
        (0xFF01, 0xFF60),
        (0xFFE0, 0xFFE6),
    )
    all_chars = [chr(cp) for lo, hi in ranges for cp in range(lo, hi + 1)]
    assert len(all_chars) == 39_010

    for ch in all_chars:
        assert double_cell_re.fullmatch(ch) is not None
        assert special_cell_re.search(ch) is None
        assert complex_grapheme_re.search(ch) is None

    for version in UNICODE_VERSIONS:
        cell_table = load_unicode_data(version)
        narrow_to_wide = cell_table.narrow_to_wide
        for ch in all_chars:
            assert (
                get_character_cell_size(ch, version) == 2
            ), f"U+{ord(ch):04X} width != 2 in Unicode {version}"
            assert (
                ch not in narrow_to_wide
            ), f"U+{ord(ch):04X} unexpectedly in narrow_to_wide in Unicode {version}"

    excluded_codepoints = (
        0x2FFF,
        *range(0x302A, 0x3030),
        0x3030,
        0x303F,
        0x3040,
        0x3097,
        0x3098,
        0x3099,
        0x309A,
        0x3100,
        0x33FF,
        0x4DB6,
        0x4DFF,
        0x9FBC,
        0x9FBD,
        0x9FFF,
        0xABFF,
        0xD7A4,
        0xFF00,
        0xFF61,
        0xFFDF,
        0xFFE7,
        0x200D,
        0xFE0F,
        0x1F3FB,
        0x1F1E6,
        0x1F680,
    )
    for cp in excluded_codepoints:
        assert (
            double_cell_re.fullmatch(chr(cp)) is None
        ), f"Excluded U+{cp:04X} unexpectedly matched _DOUBLE_CELL_RE"


def test_double_cell_fast_path_parity_all_21_versions() -> None:
    """_DOUBLE_CELL_RE fast paths in _cell_len_resolved, split_graphemes, chop_cells match references."""
    double_cell_re = cells_module._DOUBLE_CELL_RE
    cell_len_resolved = cells_module._cell_len_resolved

    pure_double_samples = (
        "中",
        "中文",
        "中文测试",
        "日本語のカタカナとひらがな。",
        "한국어테스트",
        "ＡＢＣＤＥＦＧ０１２３！＠＃￥",
        "\u3000\u3029\u3041\u3096\u309b\u30ff\u3400\u4db5\u4e00\u9fbb\uac00\ud7a3\uff01\uff60\uffe0\uffe6",
        "中文测试日本語한국어ＡＢＣ" * 60,  # > 512 chars: bypasses _cached_cell_len
    )

    for sample in pure_double_samples:
        assert double_cell_re.fullmatch(sample) is not None

    # Explicit chop_cells edge cases
    assert chop_cells("中文", -1) == []
    assert chop_cells("中文", 0) == []
    assert chop_cells("中文", 1) == ["中", "文"]
    assert chop_cells("中文测试", 2) == ["中", "文", "测", "试"]
    assert chop_cells("中文测试", 3) == ["中", "文", "测", "试"]
    assert chop_cells("中文测试", 4) == ["中文", "测试"]
    assert chop_cells("中文测试", 5) == ["中文", "测试"]
    assert chop_cells("中文测试", 6) == ["中文测", "试"]

    for version in UNICODE_VERSIONS:
        for sample in pure_double_samples:
            expected_len = len(sample) * 2
            assert cell_len_resolved(sample, version) == expected_len
            assert cell_len(sample, version) == expected_len
            assert _cell_len(sample, version) == expected_len
            if len(sample) < 512:
                assert cached_cell_len(sample, version) == expected_len
            assert expected_len == _ref_cell_len_char_by_char(sample, version)

            expected_spans = [(i, i + 1, 2) for i in range(len(sample))]
            assert split_graphemes(sample, version) == (expected_spans, expected_len)
            if len(sample) <= 64:
                assert split_graphemes(sample, version) == (
                    _ref_split_graphemes_char_by_char(sample, version)
                )

        # Differential chop_cells across widths against reference grapheme chopping
        for sample in pure_double_samples[:6]:
            ref_spans, _ = _ref_split_graphemes_char_by_char(sample, version)
            for width in (-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 20):
                if width <= 0:
                    expected_lines: list[str] = []
                else:
                    expected_lines = []
                    line_size = 0
                    line_offset = 0
                    for start, _end, cell_size in ref_spans:
                        if line_size and line_size + cell_size > width:
                            expected_lines.append(sample[line_offset:start])
                            line_offset = start
                            line_size = 0
                        line_size += cell_size
                    if line_size:
                        expected_lines.append(sample[line_offset:])
                assert chop_cells(sample, width, version) == expected_lines

    # Mixed/excluded boundary strings MUST NOT take _DOUBLE_CELL_RE fast path
    excluded_samples = (
        "\u9fbc",
        "中\u9fbc",
        "中\u3099",
        "中\u302a",
        "中\ufe0f",
        "中\u200d文",
        "中abc",
        "中🚀",
    )
    for sample in excluded_samples:
        assert double_cell_re.fullmatch(sample) is None
        for version in ("4.1.0", "5.0.0", "8.0.0", "17.0.0"):
            expected_len = _ref_cell_len_char_by_char(sample, version)
            assert cell_len_resolved(sample, version) == expected_len
            assert cell_len(sample, version) == expected_len
            assert split_graphemes(sample, version) == (
                _ref_split_graphemes_char_by_char(sample, version)
            )
    assert cell_len("\u9fbc", "4.1.0") == 1
    assert cell_len("\u9fbc", "17.0.0") == 2


def test_double_cell_prefilter_skips_mixed_and_preserves_21_version_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """O(1) prefilter skips _DOUBLE_CELL_RE on mixed/short strings while keeping pure-CJK fast path and 21-version parity."""
    fullmatch_calls: list[str] = []
    real_fullmatch = cells_module._DOUBLE_CELL_RE.fullmatch

    def spy_fullmatch(text: str) -> object:
        fullmatch_calls.append(text)
        return real_fullmatch(text)

    monkeypatch.setattr(cells_module, "_double_cell_fullmatch", spy_fullmatch)

    cell_len_resolved = cells_module._cell_len_resolved

    mixed_strings = (
        "2026-12-01 INFO 东京节点部署完成 🚀",
        "简体中文日志消息: status=200 ok",
        "中文测试 status=200 日本語测试",
        "部署成功 🚀 東京サーバー (cafe\u0301) — 🇨🇳/🇺🇸 状態: ✅",
        "中文テスト🚀cafe\u0301❤️‍🔥🇨🇳 " * 40,
        "a" * 1000 + "❤️",
        "a" * 1000 + "👩\u200d🔧",
    )
    for sample in mixed_strings:
        ref_spans, ref_len = _ref_split_graphemes_char_by_char(sample, "17.0.0")
        assert cell_len_resolved(sample, "17.0.0") == ref_len
        assert ref_len == _ref_cell_len_char_by_char(sample, "17.0.0")
        assert split_graphemes(sample, "17.0.0") == (ref_spans, ref_len)
        expected_lines: list[str] = []
        line_size = 0
        line_offset = 0
        for start, _end, cell_size in ref_spans:
            if line_size and line_size + cell_size > 10:
                expected_lines.append(sample[line_offset:start])
                line_offset = start
                line_size = 0
            line_size += cell_size
        if line_size:
            expected_lines.append(sample[line_offset:])
        assert chop_cells(sample, 10, "17.0.0") == expected_lines

    # Short pure-CJK strings (< 16 chars) also bypass regex overhead in _cell_len_resolved
    for short_cjk in ("中", "中文", "中文测试", "中" * 15):
        assert cell_len_resolved(short_cjk, "17.0.0") == len(short_cjk) * 2

    assert fullmatch_calls == []

    # Long pure-CJK strings (>= 16 chars) DO take _double_cell_fullmatch in _cell_len_resolved
    long_cjk_16 = "中文测试日本語한국어ＡＢＣ中文测"
    long_cjk_600 = ("现代终端排版系统需要精确处理简体中文繁體中文日本語한국어。" * 21)[
        :600
    ]
    assert len(long_cjk_16) == 16
    assert len(long_cjk_600) == 600
    assert cell_len_resolved(long_cjk_16, "17.0.0") == 32
    assert cell_len_resolved(long_cjk_600, "17.0.0") == 1200
    assert fullmatch_calls == [long_cjk_16, long_cjk_600]

    # Pure-CJK strings (including short ones) still take _double_cell_fullmatch in split_graphemes & chop_cells
    fullmatch_calls.clear()
    assert split_graphemes("中文测试", "17.0.0") == (
        [(0, 1, 2), (1, 2, 2), (2, 3, 2), (3, 4, 2)],
        8,
    )
    assert chop_cells("中文测试", 4, "17.0.0") == ["中文", "测试"]
    assert fullmatch_calls == ["中文测试", "中文测试"]

    # Boundary strings passing O(1) endpoint/space prefilter with interior excluded codepoints,
    # plus complex ZWJ / VS16 / skin-tone / leading-zero-width sequences across ALL 21 versions
    tricky_parity_samples = (
        *mixed_strings,
        "中" * 15,
        long_cjk_16,
        "中" * 17,
        "中" * 64,
        long_cjk_600,
        "中" * 15 + "\u9fbc",
        "中" * 8 + "\u9fbc" + "中" * 8,
        "中" * 8 + "a" + "中" * 8,
        "中" * 8 + "\u3099" + "中" * 8,
        "中" * 8 + "\u302a" + "中" * 8,
        "中" * 8 + "\u200d" + "中" * 8,
        "中" * 8 + "\ufe0f" + "中" * 8,
        "中" * 8 + "🚀" + "中" * 8,
        "\u200b\u200d😀",
        "a\u200b\u200d😀",
        "\u200b\u200c\u200d😀",
        "❤\u200d\ufe0f",
        "❤\ufe0f\u200d\ufe0f",
        "❤\u200d❤\ufe0f",
        "❤\u200d🔥",
        "❤\u200d\u200d🔥",
        "a\u200d\U0001f3fb",
        "\U0001f3fb\u200d😀",
        "\u261d\U0001f3fd\U0001f3fb",
        "👨\u200d👩\u200d👧\u200d👦",
        "👩\U0001f3fd\u200d\u2764\ufe0f\u200d💋\u200d👨\U0001f3fb",
        "😀\u200d",
        "😀\u200da\ufe0f",
        "😀\u200da\u200db",
        "😀\u200d\x00\ufe0f",
        "😀\u200d\x00\u200d😀",
        "😀\u200da\x00\u200d😀",
    )
    monkeypatch.undo()
    for version in UNICODE_VERSIONS:
        for sample in tricky_parity_samples:
            expected = _ref_cell_len_char_by_char(sample, version)
            assert (
                cell_len_resolved(sample, version) == expected
            ), f"ver={version} sample={sample!r}"
            assert cell_len(sample, version) == expected


def test_cell_len_resolved_single_pass_modifier_chains_all_21_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-pass _cell_len_resolved removes double-scan split regex and matches all 21 versions."""
    assert not hasattr(cells_module, "_SPECIAL_CELL_SPLIT_RE")
    assert not hasattr(cells_module, "_special_cell_split")

    cell_len_resolved = cells_module._cell_len_resolved

    single_chain_samples = (
        "❤\u200d☠\ufe0f",
        "☝\ufe0f\U0001f3fd",
        "☝\U0001f3fd\U0001f3fd",
        "🏳\ufe0f\u200d🌈",
        "🏴\u200d☠\ufe0f",
        "👨\u200d👩\u200d👧\u200d👦",
        "👩\U0001f3fd\u200d\u2764\ufe0f\u200d💋\u200d👨\U0001f3fb",
    )

    search_calls: list[tuple[str, int]] = []
    real_search = cells_module._SPECIAL_CELL_RE.search

    def spy_search(text: str, pos: int = 0) -> object:
        search_calls.append((text, pos))
        return real_search(text, pos)

    monkeypatch.setattr(cells_module, "_special_cell_search", spy_search)
    for sample in single_chain_samples:
        search_calls.clear()
        assert cell_len_resolved(sample, "17.0.0") == _ref_cell_len_char_by_char(
            sample, "17.0.0"
        )
        assert search_calls == [(sample, 0)], f"Extra regex calls for {sample!r}"
    monkeypatch.undo()

    adjacent_modifier_samples = (
        *single_chain_samples,
        "😀\u200d ",
        "😀\u200d🇨🇳",
        "\x00\u200d😀",
        "a\x00\u200d😀",
        "中\x00\u200d😀",
        "\x00\x00\u200d😀",
        "👨‍👩‍👧‍👦中文",
        "👨‍👩‍👧‍👦a",
        "❤\u200d☠\ufe0f 中文 ❤\u200d☠\ufe0f",
        "\ufe0f\u200d😀",
        "\u200d\ufe0f",
        "\U0001f3fb",
        "a" * 600 + "❤\u200d☠\ufe0f" + "中" * 10 + "🏳\ufe0f\u200d🌈",
        "中文テスト🚀cafe\u0301❤️‍🔥🇨🇳 " * 40,
    )

    for version in UNICODE_VERSIONS:
        for sample in adjacent_modifier_samples:
            expected = _ref_cell_len_char_by_char(sample, version)
            assert (
                cell_len_resolved(sample, version) == expected
            ), f"ver={version} sample={sample!r}"
            assert cell_len(sample, version) == expected
            assert _cell_len(sample, version) == expected
            if len(sample) <= 64:
                _, grapheme_width = split_graphemes(sample, version)
                assert grapheme_width == expected
