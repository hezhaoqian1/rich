"""Regression tests for CJK, emoji, ANSI, tab, newline, CR, and margin handling in rich.pretty."""

from __future__ import annotations

import io
import random
import re
import subprocess
import sys
import time
import types
from abc import ABC
from collections import Counter, defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import NamedTuple

import attr
import pytest

from rich import box
from rich.cells import cell_len
from rich.console import Console, ConsoleOptions, RenderableType
from rich.highlighter import (
    Highlighter,
    NullHighlighter,
    RegexHighlighter,
    ReprHighlighter,
)
from rich.measure import Measurement
from rich.panel import Panel
from rich.pretty import (
    Node,
    Pretty,
    _check_tokens_length,
    _Line,
    _measure_plain_line_width,
    _measure_plain_width,
    _measure_text_rendered_width,
    pretty_repr,
    traverse,
)
from rich.repr import RichReprResult, auto as rich_repr_auto
from rich.table import Table
from rich.text import Span, Text


def _make_console(width: int = 40, *, tab_size: int = 8) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=40,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        tab_size=tab_size,
        _environ={},
    )


def _rendered_line_widths(console: Console, renderable: RenderableType) -> list[int]:
    lines = console.render_lines(renderable, console.options, pad=False)
    return [sum(segment.cell_length for segment in line) for line in lines]


def _render_plain_lines(console: Console, renderable: RenderableType) -> list[str]:
    lines = console.render_lines(renderable, console.options, pad=False)
    return ["".join(segment.text for segment in line) for line in lines]


class _RawRepr:
    """Object returning an exact custom __repr__ string."""

    def __init__(self, text: str) -> None:
        self._text = text

    def __repr__(self) -> str:
        return self._text


class _HashableRawRepr:
    """Hashable dict key returning an exact custom __repr__ string."""

    def __init__(self, text: str) -> None:
        self._text = text

    def __repr__(self) -> str:
        return self._text

    def __hash__(self) -> int:
        return hash(self._text)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _HashableRawRepr) and self._text == other._text


class _EmptyRepr:
    def __repr__(self) -> str:
        return ""


class _AnsiOnlyRepr:
    def __repr__(self) -> str:
        return "\x1b[31m\x1b[0m"


class _Osc8OnlyRepr:
    def __repr__(self) -> str:
        return "\x1b]8;;https://example.com\x1b\\\x1b]8;;\x1b\\"


class _ControlOnlyRepr:
    def __repr__(self) -> str:
        return "\x07\x08\x0b\x0c"


class _CrWipedRepr:
    def __repr__(self) -> str:
        return "你好世界\r"


class _空对象AnsiOnly:
    def __repr__(self) -> str:
        return "\x1b[1;36m\x1b[0m"


class _NewlineOnlyRepr:
    def __repr__(self) -> str:
        return "\n"


class _AnsiNewlineRepr:
    def __repr__(self) -> str:
        return "\x1b[31m\n\x1b[0m"


class _SpacesOnlyRepr:
    def __repr__(self) -> str:
        return "        "


def _make_square_box() -> box.Box:
    return box.Box(
        "┌─┬┐\n" "│ ││\n" "├─┼┤\n" "│ ││\n" "├─┼┤\n" "├─┼┤\n" "│ ││\n" "└─┴┘\n"
    )


# ---------------------------------------------------------------------------
# 1. Pretty.__rich_measure__ respects self.margin (Bug 1a)
# ---------------------------------------------------------------------------


def test_pretty_measure_respects_margin_for_cjk_dict() -> None:
    """Pretty.__rich_measure__ subtracts self.margin before pretty_repr layout."""
    data = {"键甲": "值甲", "键乙": "值乙"}  # single-line=32, expanded max=19
    console = _make_console(width=36)

    # Without margin: 36 >= 32 -> stays single-line (width 32).
    pretty_no_margin = Pretty(data, margin=0)
    assert Measurement.get(console, console.options, pretty_no_margin) == Measurement(
        32, 32
    )
    assert max(_rendered_line_widths(console, pretty_no_margin)) == 32

    # With margin=10: available=26 < 32 -> expands to 4 lines (max line width 19).
    pretty_margin = Pretty(data, margin=10)
    assert Measurement.get(console, console.options, pretty_margin) == Measurement(
        19, 19
    )
    widths = _rendered_line_widths(console, pretty_margin)
    assert len(widths) == 4
    assert max(widths) == 19


def test_pretty_measure_margin_exceeding_max_width_clamps_to_zero() -> None:
    """margin >= options.max_width clamps pretty_repr max_width to 0 in measure & render."""
    data = {"键甲": "值甲", "键乙": "值"}  # single-line=30, expanded=19
    console = _make_console(width=30)
    pretty = Pretty(data, margin=40)

    measured = Measurement.get(console, console.options, pretty)
    widths = _rendered_line_widths(console, pretty)
    assert len(widths) == 4
    assert max(widths) == 19
    assert measured == Measurement(19, 19)


def test_panel_fit_pretty_with_margin_fits_expanded_width() -> None:
    """Panel.fit(Pretty(data, margin=10)) uses expanded measurement width cleanly."""
    data = {"键甲": "值甲", "键乙": "值乙"}  # single-line=32, expanded=19
    console = _make_console(width=40)
    panel = Panel.fit(Pretty(data, margin=10), box=_make_square_box())

    measured = Measurement.get(console, console.options, panel)
    assert measured == Measurement(23, 23)
    lines = _render_plain_lines(console, panel)
    assert all(cell_len(line) == 23 for line in lines)
    assert lines[0].startswith("┌") and lines[0].endswith("┐")
    assert lines[-1].startswith("└") and lines[-1].endswith("┘")


# ---------------------------------------------------------------------------
# 2. Pretty.__rich_measure__ ANSI, OSC 8, CR, control codes, tabs (Bug 1b)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "obj,expected_width",
    [
        (_RawRepr("\x1b[38;5;239m你好世界\x1b[0m"), 8),
        (_RawRepr("\x1b]8;;https://example.com\x1b\\文档链接\x1b]8;;\x1b\\"), 8),
        (_RawRepr("\x1b(B你好\x1b[2K世界"), 8),
        (_RawRepr("很长的前缀123456\r完成"), 4),
        (_RawRepr("ignored\r\n你好"), 4),
        (_RawRepr("foo\x07bar\x08baz\x0bqux\x0cquux"), 16),
        (_RawRepr("\u261d\x07\U0001f3fd"), 2),
        (_RawRepr("a\tb"), 9),
        (_RawRepr("中\t文"), 10),
        (_RawRepr("中文\t\t测试"), 20),
        (_RawRepr("\x1b[31m中\x1b[0m\t文"), 10),
        (_RawRepr("\x1b[31m前缀\x1b[0m\r\x1b[32m中\x1b[0m\t文"), 10),
        (_RawRepr("你好\u2028世界"), 8),
    ],
)
def test_pretty_measure_matches_rendered_width_for_ansi_cr_control_and_tabs(
    obj: object, expected_width: int
) -> None:
    """Pretty.__rich_measure__ matches rendered cell width across ANSI/CR/control/tab reprs."""
    console = _make_console(width=60)
    pretty = Pretty(obj)

    measured = Measurement.get(console, console.options, pretty)
    widths = _rendered_line_widths(console, pretty)
    assert measured == Measurement(expected_width, expected_width)
    assert max(widths) == expected_width


@pytest.mark.parametrize("tab_size", [8, 4, 0])
def test_pretty_measure_matches_render_across_console_tab_sizes(tab_size: int) -> None:
    """Pretty measurement and rendering agree regardless of console.tab_size."""
    console = _make_console(width=40, tab_size=tab_size)
    pretty = Pretty([_RawRepr("中\t文"), _RawRepr("\x1b[32ma\tb\x1b[0m")])

    measured = Measurement.get(console, console.options, pretty)
    widths = _rendered_line_widths(console, pretty)
    assert measured == Measurement(max(widths), max(widths))


def test_pretty_measure_with_indent_guides_spaces_only_repr() -> None:
    """indent_guides=True collapses whitespace-only lines identically in measure and render."""
    console = _make_console(width=40)
    pretty = Pretty(_SpacesOnlyRepr(), indent_guides=True)

    measured = Measurement.get(console, console.options, pretty)
    widths = _rendered_line_widths(console, pretty)
    assert measured == Measurement(0, 0)
    assert max(widths) == 0


def test_panel_fit_and_table_with_ansi_and_tabbed_pretty() -> None:
    """ANSI-colored and tabbed Pretty render rectangular boxes in Panel.fit and Table."""
    obj = {
        _HashableRawRepr("\x1b[36m键甲\x1b[0m"): _RawRepr("\x1b[32m中\t文\x1b[0m"),
        _HashableRawRepr("\x1b[35m键乙\x1b[0m"): "你好，世界！🚀",
    }
    console = _make_console(width=60)
    pretty = Pretty(obj, expand_all=True)
    measured_pretty = Measurement.get(console, console.options, pretty)
    assert measured_pretty.maximum == max(_rendered_line_widths(console, pretty))

    panel = Panel.fit(pretty, box=_make_square_box())
    panel_measured = Measurement.get(console, console.options, panel)
    panel_lines = _render_plain_lines(console, panel)
    assert panel_measured == Measurement(
        measured_pretty.maximum + 4, measured_pretty.maximum + 4
    )
    assert all(cell_len(line) == panel_measured.maximum for line in panel_lines)

    table = Table(box=_make_square_box())
    table.add_column("数据 🚀")
    table.add_row(pretty)
    table_measured = Measurement.get(console, console.options, table)
    table_lines = _render_plain_lines(console, table)
    assert all(cell_len(line) == table_measured.maximum for line in table_lines)


# ---------------------------------------------------------------------------
# 3. Pretty.__rich_measure__ empty-after-decode fallback (Bug 1c)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "obj",
    [
        _EmptyRepr(),
        _AnsiOnlyRepr(),
        _Osc8OnlyRepr(),
        _ControlOnlyRepr(),
        _CrWipedRepr(),
        _空对象AnsiOnly(),
    ],
)
def test_pretty_measure_empty_after_decode_matches_fallback_message(
    obj: object,
) -> None:
    """Objects whose __repr__ decodes to empty measure to the fallback message width."""
    console = _make_console(width=120)
    pretty = Pretty(obj)
    expected_msg = f"{type(obj)}.__repr__ returned empty string"
    expected_width = cell_len(expected_msg)

    measured = Measurement.get(console, console.options, pretty)
    lines = _render_plain_lines(console, pretty)
    assert lines == [expected_msg]
    assert measured == Measurement(expected_width, expected_width)

    # Panel.fit must size cleanly around the fallback message on a single line.
    panel = Panel.fit(pretty, box=_make_square_box())
    panel_lines = _render_plain_lines(console, panel)
    assert len(panel_lines) == 3
    assert all(cell_len(line) == expected_width + 4 for line in panel_lines)


@pytest.mark.parametrize("obj", [_NewlineOnlyRepr(), _AnsiNewlineRepr()])
def test_pretty_measure_newline_only_repr_is_not_empty_fallback(obj: object) -> None:
    """A __repr__ decoding to '\\n' is truthy (blank lines), not the empty-repr fallback."""
    console = _make_console(width=80)
    pretty = Pretty(obj)

    measured = Measurement.get(console, console.options, pretty)
    lines = _render_plain_lines(console, pretty)
    assert measured == Measurement(0, 0)
    assert all("returned empty string" not in line for line in lines)
    assert all(cell_len(line) == 0 for line in lines)


# ---------------------------------------------------------------------------
# 4. Node.check_length for ANSI, tabs, newlines, CR, control, CJK/emoji (Bug 2)
# ---------------------------------------------------------------------------


def test_node_check_length_ansi_and_osc8_do_not_inflate_width() -> None:
    """ANSI SGR and OSC 8 escape codes consume zero cells in Node.check_length."""
    sgr_node = traverse(
        [_RawRepr("\x1b[38;5;239m你好\x1b[0m"), _RawRepr("\x1b[32m世界\x1b[0m")]
    )
    # Visible: "[你好, 世界]" -> 1 + 4 + 2 + 4 + 1 = 12 cells.
    assert sgr_node.check_length(0, 12) is True
    assert sgr_node.check_length(0, 11) is False

    osc_node = traverse(
        [_RawRepr("\x1b]8;;https://example.com\x1b\\点击\x1b]8;;\x1b\\")]
    )
    # Visible: "[点击]" -> 1 + 4 + 1 = 6 cells.
    assert osc_node.check_length(0, 6) is True
    assert osc_node.check_length(0, 5) is False

    rendered_fit = pretty_repr(
        [_RawRepr("\x1b[31m你好\x1b[0m"), _RawRepr("\x1b[32m世界\x1b[0m")],
        max_width=12,
    )
    assert "\n" not in rendered_fit

    rendered_wrap = pretty_repr(
        [_RawRepr("\x1b[31m你好\x1b[0m"), _RawRepr("\x1b[32m世界\x1b[0m")],
        max_width=11,
    )
    assert rendered_wrap.count("\n") == 3


def test_node_check_length_tabs_respect_column_and_tab_stops() -> None:
    """Tabs advance to the next 8-cell tab stop relative to start_length."""
    # "中\t文" from col 0: 中(2) -> \t(8) -> 文(10).
    node = Node(value_repr="中\t文")
    assert node.check_length(0, 10) is True
    assert node.check_length(0, 9) is False

    # "a\tb" from col 7: a(8) -> \t(16) -> b(17).
    node_ab = Node(value_repr="a\tb")
    assert node_ab.check_length(7, 17) is True
    assert node_ab.check_length(7, 16) is False

    # List "[中\t文, a\tb]":
    # [(1), 中(3), \t(8), 文(10), ", "(12), a(13), \t(16), b(17), ](18).
    pair = [_RawRepr("中\t文"), _RawRepr("a\tb")]
    assert "\n" not in pretty_repr(pair, max_width=18)
    assert "\n" in pretty_repr(pair, max_width=17)


def test_node_check_length_newlines_reset_column_and_tab_stops() -> None:
    """Newlines reset column position to 0 instead of summing all lines together."""
    # Two 4-cell lines: "你好\n世界" fits in 4 cells, not 8.
    node = Node(value_repr="你好\n世界")
    assert node.check_length(0, 4) is True
    assert node.check_length(0, 3) is False

    # start_length=4 applies only to the first line before '\n'.
    node_asym = Node(value_repr="aa\nbbbbbb")
    assert node_asym.check_length(4, 6) is True
    assert node_asym.check_length(5, 6) is False

    # Second line wider than max_length still fails.
    assert Node(value_repr="aa\n1234567").check_length(0, 6) is False

    # '\n' resets tab stop to col 0: line1="你好世界" (8), line2="\t中" (8 + 2 = 10).
    node_nl_tab = Node(value_repr="你好世界\n\t中")
    assert node_nl_tab.check_length(0, 10) is True
    assert node_nl_tab.check_length(0, 9) is False

    # Unexpanded "[你好\n世界]" has lines "[你好" (5) and "世界]" (5) <= 6.
    rendered = pretty_repr([_RawRepr("你好\n世界")], max_width=6)
    assert rendered == "[你好\n世界]"


def test_node_check_length_carriage_return_control_and_empty_start_overflow() -> None:
    """Carriage returns reset line width, control chars are stripped, and start>max fails."""
    assert Node(value_repr="very_long_prefix\r你好").check_length(0, 4) is True
    assert Node(value_repr="very_long_prefix\r你好").check_length(0, 3) is False
    assert Node(value_repr="foo\x07\x08bar").check_length(0, 6) is True
    assert Node(value_repr="foo\x07\x08bar").check_length(0, 5) is False
    assert Node(value_repr="👍\x07🏽").check_length(0, 2) is True
    assert Node(value_repr="👍\x07🏽").check_length(0, 1) is False

    # Empty node must still honor start_length <= max_length.
    assert Node().check_length(10, 5) is False
    assert Node().check_length(5, 5) is True
    assert Node(value_repr="\nhi").check_length(10, 5) is False


def test_pretty_repr_cjk_fullwidth_punctuation_and_emoji_wrap_boundaries() -> None:
    """Exact 1-cell wrap boundaries for CJK, full-width punctuation, and emoji."""
    # "['你好，世界！', '🚀👍🏽🇺🇸']"
    # [ (1) + '你好，世界！' (1+12+1=14) + ", " (2) + '🚀👍🏽🇺🇸' (1+6+1=8) + ] (1) = 26
    data = ["你好，世界！", "🚀👍🏽🇺🇸"]
    single = pretty_repr(data, max_width=26)
    assert "\n" not in single
    assert cell_len(single) == 26

    wrapped = pretty_repr(data, max_width=25)
    assert "\n" in wrapped
    assert max(cell_len(line) for line in wrapped.split("\n")) == 19

    # Custom repr with ZWJ emoji sequence: "[👩\u200d🔧, ❤️]" -> 1 + 2 + 2 + 2 + 1 = 8
    zwj_list = [_RawRepr("👩\u200d🔧"), _RawRepr("❤️")]
    assert "\n" not in pretty_repr(zwj_list, max_width=8)
    assert "\n" in pretty_repr(zwj_list, max_width=7)

    # ANSI-styled CJK, full-width punctuation, and emoji:
    # rendered plain "[你好，世界！, 🚀👍🏽🇺🇸]" -> 1 + 12 + 2 + 6 + 1 = 22
    ansi_data = [
        _RawRepr("\x1b[32m你好，世界！\x1b[0m"),
        _RawRepr("\x1b[33m🚀👍🏽🇺🇸\x1b[0m"),
    ]
    ansi_single = pretty_repr(ansi_data, max_width=22)
    assert "\n" not in ansi_single
    assert Text.from_ansi(ansi_single).plain == "[你好，世界！, 🚀👍🏽🇺🇸]"
    assert cell_len(Text.from_ansi(ansi_single).plain) == 22

    ansi_wrapped = pretty_repr(ansi_data, max_width=21)
    assert "\n" in ansi_wrapped
    assert (
        max(cell_len(Text.from_ansi(line).plain) for line in ansi_wrapped.split("\n"))
        == 17
    )

    # Nested CJK list where inner line budgets "    ['你好', '世界']" (20) + ", " (2) = 22
    # (matching main's uniform suffix budgeting; rendered line is 21 cells).
    nested = [["你好", "世界"], ["🚀"]]
    nested_fit = pretty_repr(nested, max_width=22)
    assert nested_fit == "[\n    ['你好', '世界'],\n    ['🚀']\n]"
    assert max(cell_len(line) for line in nested_fit.split("\n")) == 21

    nested_wrapped = pretty_repr(nested, max_width=21)
    assert nested_wrapped == (
        "[\n    [\n        '你好',\n        '世界'\n    ],\n    ['🚀']\n]"
    )
    assert max(cell_len(line) for line in nested_wrapped.split("\n")) == 15


# ---------------------------------------------------------------------------
# 5. _Line.check_length suffix ordering and tab-stop preservation (Bug 3)
# ---------------------------------------------------------------------------


def test_line_check_length_does_not_shift_tab_stops_with_suffix() -> None:
    """Suffix is accounted for AFTER node tokens so tab stops inside node are never shifted."""
    # Non-last line:    (4) + [(5) + a(6) + \t(->8) + b(9) + ](10) + ", "(12) = 12 cells.
    # (Buggy code added len(", ")=2 before node: 6->[(7)->a(8)->\t(16!)->b](18)!)
    line_non_last = _Line(
        whitespace="    ",
        node=traverse([_RawRepr("a\tb")]),
        suffix=", ",
        last=False,
    )
    assert line_non_last.check_length(12) is True
    assert line_non_last.check_length(11) is False

    # Last line uses the same suffix budget (12 cells) for symmetric sibling expansion.
    line_last = _Line(
        whitespace="    ",
        node=traverse([_RawRepr("a\tb")]),
        suffix=", ",
        last=True,
    )
    assert line_last.check_length(12) is True
    assert line_last.check_length(11) is False


def test_line_check_length_reverse_tab_shift_prevents_under_measurement() -> None:
    """Adding suffix before node would jump past tab stop 8 and under-measure the line."""
    #    (4) + [(5) + abc(8) + \t(->16) + d(17) + ](18) + ", "(20) = 20 cells.
    # (If +2 shifted start_length to 6: 6->[(7)->abc(10)->\t(16)->d](18) -> WRONG 18!)
    line = _Line(
        whitespace="    ",
        node=traverse([_RawRepr("abc\td")]),
        suffix=", ",
        last=False,
    )
    assert line.check_length(18) is False
    assert line.check_length(19) is False
    assert line.check_length(20) is True

    # End-to-end pretty_repr: at max_width=19, inner [abc\td] MUST expand; at 20 it fits.
    outer = [[_RawRepr("abc\td")], "force_outer_expansion_text"]
    assert "    [abc\td]," not in pretty_repr(outer, max_width=19)
    assert "    [abc\td]," in pretty_repr(outer, max_width=20)


def test_line_check_length_cjk_dict_with_tabbed_nested_list() -> None:
    """CJK dict entry containing a tabbed list wraps at exact cell boundary without +2 shift."""
    # Expanded dict entry line:
    #    (4) + '键a'(5->9) + ": "(2->11) + [(1->12) + 中(2->14) + \t(->16) + 文(2->18) + ](1->19) + ", "(2->21) = 21.
    # (Old +2 shifted 中 to col 16 -> \t jumped to 24 -> width 27!)
    data = {
        "键a": [_RawRepr("中\t文")],
        "很长的第二个键名用来展开外层": 1,
    }
    rendered_21 = pretty_repr(data, max_width=21)
    assert "    '键a': [中\t文]," in rendered_21

    rendered_20 = pretty_repr(data, max_width=20)
    assert "    '键a': [中\t文]," not in rendered_20
    assert "    '键a': [" in rendered_20


def test_line_check_length_applies_suffix_to_last_line_of_multiline_node() -> None:
    """For multiline nodes, suffix affects the last line's width uniformly for last=False/True."""
    # Line 1: "    [12345" (10 cells), Line 2: "67], " (5 cells).
    for is_last in (False, True):
        line_first_wide = _Line(
            whitespace="    ",
            node=traverse([_RawRepr("12345\n67")]),
            suffix=", ",
            last=is_last,
        )
        assert line_first_wide.check_length(10) is True
        assert line_first_wide.check_length(9) is False

    # Line 1: "    [12" (7 cells), Line 2: "12345678], " (11 cells).
    for is_last in (False, True):
        line_last_wide = _Line(
            whitespace="    ",
            node=traverse([_RawRepr("12\n12345678")]),
            suffix=", ",
            last=is_last,
        )
        assert line_last_wide.check_length(11) is True
        assert line_last_wide.check_length(10) is False


# ---------------------------------------------------------------------------
# 6. End-to-end Measurement.get vs rendered width parity matrix
# ---------------------------------------------------------------------------


@dataclass
class _LocalizedRecord:
    title: str
    tags: list[str]
    badge: object


@pytest.mark.parametrize("width", [16, 24, 34, 50, 80])
@pytest.mark.parametrize("margin", [0, 6, 12])
@pytest.mark.parametrize("indent_guides", [False, True])
def test_pretty_end_to_end_measure_render_parity(
    width: int, margin: int, indent_guides: bool
) -> None:
    """Measurement.get matches rendered output width across complex CJK/emoji/ANSI/tab structures."""
    samples: list[object] = [
        {"键甲": "值甲", "键乙": "你好，世界！"},
        ["🚀", "👍🏽", "🇺🇸", "❤️", "中文测试"],
        {
            _HashableRawRepr("\x1b[36m键a\x1b[0m"): [_RawRepr("中\t文")],
            _HashableRawRepr("\x1b[33m键b\x1b[0m"): _RawRepr(
                "\x1b]8;;https://example.com\x1b\\链接\x1b]8;;\x1b\\"
            ),
        },
        _LocalizedRecord(
            title="中文标题（测试）",
            tags=["标签一", "🚀"],
            badge=_RawRepr("\x1b[32m状态\t正常\x1b[0m"),
        ),
        [_RawRepr("loading...\r完成"), _RawRepr("foo\x07\x08bar")],
        _AnsiOnlyRepr(),
        _ControlOnlyRepr(),
        _CrWipedRepr(),
    ]
    console = _make_console(width=width)
    for sample in samples:
        pretty = Pretty(sample, margin=margin, indent_guides=indent_guides)
        measured = Measurement.get(console, console.options, pretty)
        widths = _rendered_line_widths(console, pretty)
        max_rendered = max(widths) if widths else 0

        assert 0 <= measured.minimum <= measured.maximum <= width
        assert max_rendered <= measured.maximum
        if measured.maximum < width:
            assert max_rendered == measured.maximum
            # Double-check against Text.from_ansi decoded plain width on rendered output.
            plain_lines = _render_plain_lines(console, pretty)
            assert max(
                cell_len(Text.from_ansi(line).plain) for line in plain_lines
            ) == (measured.maximum)


# ---------------------------------------------------------------------------
# 7. Custom Highlighter, cross-token ANSI/grapheme, indent_guides & edge cases
# ---------------------------------------------------------------------------


class _PrefixHighlighter(Highlighter):
    """Custom highlighter that prepends a wide CJK/emoji prefix."""

    def highlight(self, text: Text) -> None:
        text.plain = f"[标签🚀] {text.plain}"


class _Tab4Highlighter(Highlighter):
    """Custom highlighter that overrides tab_size to 4."""

    def highlight(self, text: Text) -> None:
        text.tab_size = 4


class _ConsoleTabHighlighter(Highlighter):
    """Custom highlighter that delegates tab_size to Console.tab_size."""

    def highlight(self, text: Text) -> None:
        text.tab_size = None


class _ClearHighlighter(Highlighter):
    """Custom highlighter that clears plain text."""

    def highlight(self, text: Text) -> None:
        text.plain = ""


class _SuffixReprHighlighter(ReprHighlighter):
    """ReprHighlighter subclass that appends a suffix."""

    def highlight(self, text: Text) -> None:
        super().highlight(text)
        text.plain = f"{text.plain} ←"


def test_pretty_measure_honors_custom_highlighters_and_panel_fit() -> None:
    """Custom Highlighter subclasses and callables measure identically to rendering."""
    console = _make_console(width=50, tab_size=4)

    def callable_highlighter(text: str | Text) -> Text:
        plain = text.plain if isinstance(text, Text) else text
        return Text(f"函数:{plain}")

    cases: list[tuple[Pretty, int]] = [
        (Pretty({"键": "值"}, highlighter=_PrefixHighlighter()), 21),
        (Pretty(_RawRepr("a\tb"), highlighter=_Tab4Highlighter()), 5),
        (Pretty(_RawRepr("a\tb"), highlighter=_ConsoleTabHighlighter()), 5),
        (Pretty({"键": "值"}, highlighter=_ClearHighlighter()), 0),
        (Pretty({"键": "值"}, highlighter=_SuffixReprHighlighter()), 14),
        (Pretty("hi", highlighter=callable_highlighter), 9),
    ]
    for pretty, expected_width in cases:
        measured = Measurement.get(console, console.options, pretty)
        widths = _rendered_line_widths(console, pretty)
        assert measured == Measurement(expected_width, expected_width)
        assert max(widths, default=0) == expected_width

    # Panel.fit must size cleanly around a prefix-adding custom highlighter.
    panel = Panel.fit(
        Pretty({"键": "值"}, highlighter=_PrefixHighlighter()),
        box=_make_square_box(),
    )
    panel_measured = Measurement.get(console, console.options, panel)
    panel_lines = _render_plain_lines(console, panel)
    assert panel_measured == Measurement(25, 25)
    assert len(panel_lines) == 3
    assert all(cell_len(line) == 25 for line in panel_lines)


def test_node_check_length_cross_token_graphemes_and_split_ansi() -> None:
    """Grapheme modifiers and ANSI/OSC sequences split across adjacent tokens measure accurately."""
    cases: list[tuple[Node, int]] = [
        (
            Node(
                open_brace="\u2764",
                children=[Node(value_repr="\ufe0f", last=True)],
                close_brace="",
            ),
            2,
        ),
        (
            Node(
                open_brace="1",
                children=[Node(value_repr="\ufe0f", last=True)],
                close_brace="",
            ),
            2,
        ),
        (
            Node(
                open_brace="1",
                children=[
                    Node(value_repr="\x1b[31m", last=False),
                    Node(value_repr="\ufe0f", last=True),
                ],
                separator="",
                close_brace="",
            ),
            2,
        ),
        (
            Node(
                open_brace="\u261d",
                children=[Node(value_repr="\U0001f3fd", last=True)],
                close_brace="",
            ),
            2,
        ),
        (
            Node(
                open_brace="\u261d",
                children=[
                    Node(value_repr="\x07", last=False),
                    Node(value_repr="\U0001f3fd", last=True),
                ],
                separator="",
                close_brace="",
            ),
            2,
        ),
        (
            Node(
                open_brace="👩\u200d",
                children=[Node(value_repr="🔧", last=True)],
                close_brace="",
            ),
            2,
        ),
        (
            Node(
                open_brace="\x1b[31",
                children=[Node(value_repr="m你好", last=True)],
                close_brace="\x1b[0m",
            ),
            4,
        ),
        (
            Node(
                open_brace="\x1b]8;;https://example.com",
                children=[Node(value_repr="\x1b\\你好", last=True)],
                close_brace="\x1b]8;;\x1b\\",
            ),
            4,
        ),
        (
            Node(
                open_brace="\x1b]8;;https://example.com\x1b",
                children=[Node(value_repr="\\你好", last=True)],
                close_brace="\x1b]8;;\x1b\\",
            ),
            4,
        ),
        (traverse([_RawRepr("你好\x1b[31")]), 5),
        (traverse([_RawRepr("你好\x1b(")]), 5),
    ]
    for node, expected_width in cases:
        assert node.check_length(0, expected_width) is True
        assert node.check_length(0, expected_width - 1) is False


def test_node_check_length_long_line_compression_exactness() -> None:
    """Long lines (>128 chars) preserve exact cell width across grapheme/tab/ZWJ/ANSI joins."""
    token_lists: list[list[str]] = [
        ["中"] * 150 + ["\u2764", "\ufe0f"],
        ["中"] * 150 + ["\u261d", "\U0001f3fd"],
        ["中"] * 150 + ["👍🏽", "\u200d🔧"],
        ["中"] * 150 + ["👩\u200d", "🔧"],
        ["中"] * 150 + ["👩\u200d\u2764", "\ufe0f"],
        ["中"] * 150 + ["\t", "\u200d🔧"],
        ["中"] * 150 + ["\t\x00", "\u200d🔧"],
        ["中"] * 150 + ["\t👍🏽", "\u200d🔧"],
        ["\x1b[31m中\x1b[0m"] * 150,
    ]
    for items in token_lists:
        node = Node(
            open_brace="",
            children=[
                Node(value_repr=token, last=(idx == len(items) - 1))
                for idx, token in enumerate(items)
            ],
            separator="",
            close_brace="",
        )
        decoded_text = Text.from_ansi(str(node))
        decoded_text.expand_tabs(8)
        expected = cell_len(decoded_text.plain)
        assert node.check_length(0, expected) is True
        assert node.check_length(0, expected - 1) is False


def test_line_check_length_without_node_and_negative_max_length() -> None:
    """_Line.check_length handles header/footer lines (node=None) and negative limits safely."""
    header_line = _Line(whitespace="    ", text="你好", suffix=", ", last=False)
    # "    你好, " -> 4 + 4 + 2 = 10 cells
    assert header_line.check_length(10) is True
    assert header_line.check_length(9) is False

    closing_line = _Line(whitespace="    ", text="}", suffix=", ", last=True)
    # "    }, " -> 4 + 1 + 2 = 7 cells (uniform suffix budgeting regardless of last)
    assert closing_line.check_length(7) is True
    assert closing_line.check_length(6) is False

    root_closing_line = _Line(whitespace="    ", text="}", suffix="", last=True)
    # "    }" -> 5 cells
    assert root_closing_line.check_length(5) is True
    assert root_closing_line.check_length(4) is False

    assert Node(value_repr="").check_length(0, -1) is False
    assert Node(value_repr="a").check_length(0, -1) is False
    assert header_line.check_length(-1) is False


@pytest.mark.parametrize("encoding", ["utf-8", "ascii"])
def test_pretty_measure_indent_guides_indent_size_2_mixed_spaces_and_tabs(
    encoding: str,
) -> None:
    """indent_guides=True with indent_size=2 matches render under both utf-8 and ascii_only."""
    console = _make_console(width=40)
    options = replace(console.options, encoding=encoding)
    samples: list[object] = [
        _RawRepr("  \t中\n    文"),
        _RawRepr("  \n    中\t文"),
        {
            "键甲": [_RawRepr("a\tb"), _RawRepr("中\t文")],
            "键乙": [_RawRepr("  \t测试")],
        },
    ]
    for sample in samples:
        pretty = Pretty(sample, indent_guides=True, indent_size=2)
        measured = Measurement.get(console, options, pretty)
        lines = console.render_lines(pretty, options, pad=False)
        max_rendered = max(
            (sum(segment.cell_length for segment in line) for line in lines),
            default=0,
        )
        assert measured == Measurement(max_rendered, max_rendered)


# ---------------------------------------------------------------------------
# 8. Regression tests: O(N) scaling, Finding C, Bug D, start_length tail, negative bounds
# ---------------------------------------------------------------------------


class _KwargRichRepr:
    """Custom __rich_repr__ yielding a key with trailing literal ESC + BEL before '='."""

    def __rich_repr__(self) -> RichReprResult:
        yield ("你好\x1b\x07", "世界")


@rich_repr_auto(angular=True)
class _AngularRichRepr:
    """Angular __rich_repr__ yielding an item ending with literal ESC + BEL before '>'."""

    def __rich_repr__(self) -> RichReprResult:
        yield _RawRepr("你好\x1b\x07")


def _expand_tabs_exact(prefix_spaces: int, plain: str, tab_size: int) -> str:
    """Expand tabs left-to-right to true terminal tab stops after prefix_spaces cells."""
    if "\t" not in plain:
        return " " * prefix_spaces + plain
    if tab_size <= 0:
        return " " * prefix_spaces + plain.replace("\t", "")
    out = " " * prefix_spaces
    parts = plain.split("\t")
    out += parts[0]
    for part in parts[1:]:
        col = cell_len(out)
        out += " " * (tab_size - (col % tab_size))
        out += part
    return out


def _reference_tokens_width(
    tokens: list[str], start_length: int = 0, tab_size: int = 8
) -> int:
    """Exact reference width via Text.from_ansi and terminal tab expansion on the joined stream."""
    full = "".join(tokens)
    max_width = 0
    for index, raw_line in enumerate(full.split("\n")):
        if "\r" in raw_line:
            raw_line = raw_line.rsplit("\r", 1)[-1]
            line_start = 0
        else:
            line_start = start_length if index == 0 else 0
        plain = Text.from_ansi(raw_line).plain
        width = cell_len(_expand_tabs_exact(line_start, plain, tab_size))
        if width > max_width:
            max_width = width
    return max_width


def test_linear_time_and_exactness_for_all_four_quadratic_patterns() -> None:
    """All 4 historical O(N^2) patterns run in fast linear O(N) time with exact widths."""
    n = 2000

    # Pattern 1a: BEL-terminated OSC (rich.ansi only closes OSC on ESC \\, not BEL).
    osc_bel_tokens = ["\x1b]0;title\x07"] + ["x"] * n
    t0 = time.perf_counter()
    assert _check_tokens_length(osc_bel_tokens, 0, 10000) is True
    elapsed_osc_bel = time.perf_counter() - t0
    assert elapsed_osc_bel < 0.5
    assert _check_tokens_length(osc_bel_tokens, 0, 2007) is True
    assert _check_tokens_length(osc_bel_tokens, 0, 2006) is False

    # Pattern 1b: Unclosed OSC and late ST-closed OSC.
    osc_open_tokens = ["\x1b]"] + ["x"] * n
    t0 = time.perf_counter()
    assert _check_tokens_length(osc_open_tokens, 0, 10000) is True
    elapsed_osc_open = time.perf_counter() - t0
    assert elapsed_osc_open < 0.5
    assert _check_tokens_length(osc_open_tokens, 0, n) is True
    assert _check_tokens_length(osc_open_tokens, 0, n - 1) is False
    assert _check_tokens_length(osc_open_tokens + ["\x1b\\"], 0, 0) is True

    # Pattern 2a: Unclosed CSI across spaces/commas closed by trailing ']'.
    csi_space_items = [_RawRepr("\x1b[")] + [_RawRepr(" ")] * n
    t0 = time.perf_counter()
    rendered_csi_spaces = pretty_repr(csi_space_items, max_width=20)
    elapsed_csi_spaces = time.perf_counter() - t0
    assert elapsed_csi_spaces < 0.5
    assert "\n" not in rendered_csi_spaces

    # Pattern 2b: Unclosed CSI with 2000 parameter digits (never closed).
    csi_digits_node = Node(
        separator="",
        children=[
            Node(value_repr="\x1b["),
            *[Node(value_repr="3", last=(idx == n - 1)) for idx in range(n)],
        ],
    )
    t0 = time.perf_counter()
    assert csi_digits_node.check_length(0, 20) is False
    elapsed_csi_digits = time.perf_counter() - t0
    assert elapsed_csi_digits < 0.5
    assert csi_digits_node.check_length(0, n + 1) is True
    assert csi_digits_node.check_length(0, n) is False

    # Pattern 3: Repeated ZWJ-ending tokens.
    zwj_tokens = ["👩\u200d"] * n
    t0 = time.perf_counter()
    assert _check_tokens_length(zwj_tokens, 0, 10000) is True
    elapsed_zwj = time.perf_counter() - t0
    assert elapsed_zwj < 0.5
    # Every subsequent '👩' joins onto the previous ZWJ -> total cell width is 2.
    assert _check_tokens_length(zwj_tokens, 0, 2) is True
    assert _check_tokens_length(zwj_tokens, 0, 1) is False

    # Pattern 4: Long non-ASCII line with tab_size <= 0.
    cjk_tokens = ["中"] * n
    t0 = time.perf_counter()
    assert _check_tokens_length(cjk_tokens, 0, 10000, tab_size=0) is True
    elapsed_tab0 = time.perf_counter() - t0
    assert elapsed_tab0 < 0.5
    assert _check_tokens_length(cjk_tokens, 0, 2 * n, tab_size=0) is True
    assert _check_tokens_length(cjk_tokens, 0, 2 * n - 1, tab_size=0) is False
    assert _check_tokens_length(cjk_tokens, 0, 2 * n, tab_size=-4) is True
    assert _check_tokens_length(cjk_tokens, 0, 2 * n - 1, tab_size=-4) is False


def test_finding_c_literal_esc_never_double_decoded_across_tokens() -> None:
    """Committed literal ESC never combines with following ':', '=', '>', or '[31m'."""
    # Dict ': ' after ESC + BEL: "{你好\x1b\x07: '世界'}" -> "{你好\x1b: '世界'}" (14 cells).
    dict_bel = {_HashableRawRepr("你好\x1b\x07"): "世界"}
    node_dict_bel = traverse(dict_bel)
    expected_bel = _measure_plain_width(Text.from_ansi(str(node_dict_bel)).plain)
    assert expected_bel == 14
    assert node_dict_bel.check_length(0, 14) is True
    assert node_dict_bel.check_length(0, 13) is False
    assert "\n" not in pretty_repr(dict_bel, max_width=14)
    assert "\n" in pretty_repr(dict_bel, max_width=13)

    # Dict ': ' after literal ESC + valid SGR reset: "{你好\x1b\x1b[0m: '世界'}" (14 cells).
    dict_sgr = {_HashableRawRepr("你好\x1b\x1b[0m"): "世界"}
    node_dict_sgr = traverse(dict_sgr)
    assert _measure_plain_width(Text.from_ansi(str(node_dict_sgr)).plain) == 14
    assert node_dict_sgr.check_length(0, 14) is True
    assert node_dict_sgr.check_length(0, 13) is False
    assert "\n" not in pretty_repr(dict_sgr, max_width=14)
    assert "\n" in pretty_repr(dict_sgr, max_width=13)

    # Mid-string literal ESC + SGR + literal "[31m": "[\x1b\x1b[0m[31m你好, 世界]" (16 cells).
    mid_list = [_RawRepr("\x1b\x1b[0m[31m你好"), _RawRepr("世界")]
    node_mid = traverse(mid_list)
    assert _measure_plain_width(Text.from_ansi(str(node_mid)).plain) == 16
    assert node_mid.check_length(0, 16) is True
    assert node_mid.check_length(0, 15) is False
    assert "\n" not in pretty_repr(mid_list, max_width=16)
    assert "\n" in pretty_repr(mid_list, max_width=15)

    # Kwarg '=' (0x3D is in [0-?]) must not be swallowed by preceding literal ESC.
    kwarg_obj = _KwargRichRepr()
    node_kwarg = traverse(kwarg_obj)
    expected_kwarg = _measure_plain_width(Text.from_ansi(str(node_kwarg)).plain)
    assert node_kwarg.check_length(0, expected_kwarg) is True
    assert node_kwarg.check_length(0, expected_kwarg - 1) is False
    assert "\n" not in pretty_repr(kwarg_obj, max_width=expected_kwarg)
    assert "\n" in pretty_repr(kwarg_obj, max_width=expected_kwarg - 1)

    # Angular '>' (0x3E is in [0-?]) must not be swallowed by preceding literal ESC.
    angular_obj = _AngularRichRepr()
    node_angular = traverse(angular_obj)
    expected_angular = _measure_plain_width(Text.from_ansi(str(node_angular)).plain)
    assert node_angular.check_length(0, expected_angular) is True
    assert node_angular.check_length(0, expected_angular - 1) is False
    assert "\n" not in pretty_repr(angular_obj, max_width=expected_angular)
    assert "\n" in pretty_repr(angular_obj, max_width=expected_angular - 1)


@pytest.mark.parametrize(
    "tokens",
    [
        ["a\x1b(", "\x1b", "[31mb"],
        ["a\x1b(\x1b[31", "mb"],
        ["a\x1b(", "\x1b", "]8;;url\x1b\\b"],
        ["a\x1b(", "\x1b", "(Bb"],
        ["a\x1b(", "\x1b", "[31", "\x07b"],
        ["a\x1b(", "\x1b", "\x1b", "[31mb"],
        ["a\x1b(", "\x1b", "]unclosed"],
        ["\u2764\x1b(", "\x1b", "\ufe0f"],
        ["\u2764\x1b", "\ufe0f"],
        ["\u2764\x1b(", "\x1b", "[31\x07", "\ufe0f"],
    ],
)
def test_bug_d_charset_escape_followed_by_split_ansi_matches_from_ansi(
    tokens: list[str],
) -> None:
    """ESC ( immediately followed by split CSI/OSC/charset ESC matches Text.from_ansi exactly."""
    expected = _reference_tokens_width(tokens)
    assert _check_tokens_length(tokens, 0, expected) is True
    assert _check_tokens_length(tokens, 0, expected - 1) is False


def test_start_length_positive_with_many_zero_width_chars_and_zwj() -> None:
    """Positive start_length supplies visible prefix cells; start_length=0 does not join ZWJ."""
    tokens = ["\u0301" * 130, "\x00", "\u200d🔧"]
    # With start_length=0 (no prior visible content), leading zero-width chars cannot join ZWJ.
    assert _reference_tokens_width(tokens, start_length=0) == 2
    assert _check_tokens_length(tokens, 0, 2) is True
    assert _check_tokens_length(tokens, 0, 1) is False

    # With start_length=10 (10 visible cells already on line), ZWJ joins onto prior visible cells.
    expected = _reference_tokens_width(tokens, start_length=10)
    assert expected == 10
    assert _check_tokens_length(tokens, 10, 10) is True
    assert _check_tokens_length(tokens, 10, 9) is False

    node = Node(
        open_brace="",
        children=[
            Node(value_repr="\u0301" * 130, last=False),
            Node(value_repr="\x00", last=False),
            Node(value_repr="\u200d", last=False),
            Node(value_repr="🔧", last=True),
        ],
        separator="",
        close_brace="",
    )
    assert node.check_length(0, 2) is True
    assert node.check_length(0, 1) is False
    assert node.check_length(10, 10) is True
    assert node.check_length(10, 9) is False

    # Companion visible-prefix ZWJ case: "a" + combining marks + ZWJ joins "🔧" -> 10 + 1 = 11.
    visible_tokens = ["a", "\u0301" * 130, "\u200d", "🔧"]
    assert _reference_tokens_width(visible_tokens, start_length=10) == 11
    assert _check_tokens_length(visible_tokens, 10, 11) is True
    assert _check_tokens_length(visible_tokens, 10, 10) is False

    visible_node = Node(
        open_brace="",
        children=[
            Node(value_repr="a", last=False),
            Node(value_repr="\u0301" * 130, last=False),
            Node(value_repr="\u200d", last=False),
            Node(value_repr="🔧", last=True),
        ],
        separator="",
        close_brace="",
    )
    assert visible_node.check_length(10, 11) is True
    assert visible_node.check_length(10, 10) is False


def test_pretty_measure_negative_margin_and_negative_options_max_width() -> None:
    """Negative margin and negative options.max_width remain consistent in measure & render."""
    data = {"键甲": "值甲", "键乙": "值"}  # single-line=30, expanded=19
    console = _make_console(width=20)

    # Negative margin expands available pretty_repr width from 20 to 30 (single-line).
    pretty_neg_margin = Pretty(data, margin=-10, overflow="ignore")
    assert pretty_neg_margin.__rich_measure__(console, console.options) == Measurement(
        30, 30
    )
    assert Measurement.get(console, console.options, pretty_neg_margin) == Measurement(
        20, 20
    )
    assert _rendered_line_widths(console, pretty_neg_margin) == [20]
    rendered_unwrapped = list(console.render(pretty_neg_margin, console.options))
    assert (
        sum(
            segment.cell_length
            for segment in rendered_unwrapped
            if segment.text != "\n"
        )
        == 30
    )

    # Negative options.max_width clamps to 0 without raising; Measurement.get returns (0, 0).
    neg_options = replace(console.options, max_width=-5)
    pretty_default = Pretty(data)
    assert pretty_default.__rich_measure__(console, neg_options) == Measurement(19, 19)
    assert Measurement.get(console, neg_options, pretty_default) == Measurement(0, 0)

    # Negative options.max_width combined with larger negative margin yields positive budget.
    pretty_neg_both = Pretty(data, margin=-35)
    assert pretty_neg_both.__rich_measure__(console, neg_options) == Measurement(30, 30)


# ---------------------------------------------------------------------------
# 9. Unqualified narrow-base ZWJ emoji parity (commit d2fccd37)
# ---------------------------------------------------------------------------

_UNQUALIFIED_NARROW_BASE_ZWJ_EMOJIS: tuple[str, ...] = (
    "\U0001f575\u200d\u2640\ufe0f",  # 🕵‍♀️ Woman Detective unqualified
    "\U0001f575\u200d\u2642\ufe0f",  # 🕵‍♂️ Man Detective unqualified
    "\u26f9\u200d\u2640\ufe0f",  # ⛹‍♀️ Woman Bouncing Ball unqualified
    "\u26f9\u200d\u2642\ufe0f",  # ⛹‍♂️ Man Bouncing Ball unqualified
    "\U0001f3cb\u200d\u2640\ufe0f",  # 🏋‍♀️ Woman Lifting Weights unqualified
    "\U0001f3cb\u200d\u2642\ufe0f",  # 🏋‍♂️ Man Lifting Weights unqualified
    "\U0001f3cc\u200d\u2640\ufe0f",  # 🏌‍♀️ Woman Golfing unqualified
    "\U0001f3cc\u200d\u2642\ufe0f",  # 🏌‍♂️ Man Golfing unqualified
    "\U0001f441\u200d\U0001f5e8\ufe0f",  # 👁🗨️ Eye in Speech Bubble unqualified
    "\U0001f3f3\u200d\u26a7\ufe0f",  # 🏳⚧️ Transgender Flag unqualified
)


@pytest.mark.parametrize("sequence", _UNQUALIFIED_NARROW_BASE_ZWJ_EMOJIS)
def test_unqualified_narrow_base_zwj_split_ansi_wrap_and_measure_boundaries(
    sequence: str,
) -> None:
    """All 10 unqualified narrow-base ZWJ emojis wrap and measure at width 4 across ANSI/token splits."""
    p1, p2 = sequence[:2], sequence[2:]
    ansi_variants = (
        f"{p1}\x1b[31m{p2}\x1b[0m",  # Split after ZWJ
        f"{p1}\x1b[36m{p2}\x1b[0m",  # Split after ZWJ (cyan)
        f"{sequence[:-1]}\x1b[0m\ufe0f",  # Split before VS16
        f"\x1b[36m{p1}\x1b[0m\x1b[31m{p2[:-1]}\x1b[0m\ufe0f",  # Split both after ZWJ & before VS16
    )
    console_wide = _make_console(width=20)
    console_fit = _make_console(width=4)
    console_wrap = _make_console(width=3)

    for raw in ansi_variants:
        obj = [_RawRepr(raw)]
        single = pretty_repr(obj, max_width=4)
        assert "\n" not in single
        assert cell_len(Text.from_ansi(single).plain) == 4

        wrapped = pretty_repr(obj, max_width=3)
        assert wrapped.count("\n") == 2

        pretty = Pretty(obj, indent_size=1)
        wide_widths = _rendered_line_widths(console_wide, pretty)
        expected_single_width = max(wide_widths)
        assert Measurement.get(
            console_wide, console_wide.options, pretty
        ) == Measurement(expected_single_width, expected_single_width)
        assert pretty.__rich_measure__(console_fit, console_fit.options) == Measurement(
            expected_single_width, expected_single_width
        )
        assert Measurement.get(console_fit, console_fit.options, pretty) == Measurement(
            4, 4
        )
        assert _rendered_line_widths(console_fit, pretty) == [4]

        expected_wrap_width = expected_single_width - 1
        assert pretty.__rich_measure__(
            console_wrap, console_wrap.options
        ) == Measurement(expected_wrap_width, expected_wrap_width)
        assert Measurement.get(
            console_wrap, console_wrap.options, pretty
        ) == Measurement(3, 3)
        assert _rendered_line_widths(console_wrap, pretty) == [1, 3, 1]

    # Direct cross-token Node boundaries (split after ZWJ and split before VS16).
    node_after_zwj = Node(
        open_brace=p1,
        children=[Node(value_repr=p2, last=True)],
        close_brace="",
    )
    assert node_after_zwj.check_length(0, 2) is True
    assert node_after_zwj.check_length(0, 1) is False

    node_before_vs16 = Node(
        open_brace=sequence[:-1],
        children=[Node(value_repr="\ufe0f", last=True)],
        close_brace="",
    )
    assert node_before_vs16.check_length(0, 2) is True
    assert node_before_vs16.check_length(0, 1) is False


def test_chained_narrow_base_zwj_split_ansi_wrap_and_measure() -> None:
    """Chained narrow-base ZWJ sequences preserve VS16 widening across ANSI and token splits."""
    variants = (
        "\U0001f575\u200d\x1b[32m\u2640\u200d\u2642\ufe0f\x1b[0m",
        "\U0001f575\u200d\u2640\x1b[32m\u200d\u2642\x1b[0m\ufe0f",
        "\u26f9\u200d\x1b[36m\u2640\u200d\x1b[31m\u2642\x1b[0m\ufe0f",
    )
    console_wide = _make_console(width=20)
    console_fit = _make_console(width=4)
    console_wrap = _make_console(width=3)

    for raw in variants:
        obj = [_RawRepr(raw)]
        single = pretty_repr(obj, max_width=4)
        assert "\n" not in single
        assert cell_len(Text.from_ansi(single).plain) == 4
        assert pretty_repr(obj, max_width=3).count("\n") == 2

        pretty = Pretty(obj, indent_size=1)
        expected_single_width = max(_rendered_line_widths(console_wide, pretty))
        assert Measurement.get(
            console_wide, console_wide.options, pretty
        ) == Measurement(expected_single_width, expected_single_width)
        assert pretty.__rich_measure__(console_fit, console_fit.options) == Measurement(
            expected_single_width, expected_single_width
        )
        assert _rendered_line_widths(console_fit, pretty) == [4]
        expected_wrap_width = expected_single_width - 1
        assert pretty.__rich_measure__(
            console_wrap, console_wrap.options
        ) == Measurement(expected_wrap_width, expected_wrap_width)
        assert _rendered_line_widths(console_wrap, pretty) == [1, 3, 1]

    chained_tokens = ["\U0001f575\u200d", "\u2640\u200d", "\u2642", "\ufe0f"]
    assert _reference_tokens_width(chained_tokens) == 2
    assert _check_tokens_length(chained_tokens, 0, 2) is True
    assert _check_tokens_length(chained_tokens, 0, 1) is False


def test_narrow_base_zwj_post_zwj_skin_tone_and_ascii_base_guards() -> None:
    """Post-ZWJ skin tones and ASCII bases stay width 1 while narrow-base VS16 widens to 2."""
    # Post-ZWJ skin-tone guard: ["⛹\u200d☝", "\U0001f3fd"] -> 1 cell, NOT 2.
    skin_tokens = ["\u26f9\u200d\u261d", "\U0001f3fd"]
    assert _reference_tokens_width(skin_tokens) == 1
    assert _check_tokens_length(skin_tokens, 0, 1) is True
    assert _check_tokens_length(skin_tokens, 0, 0) is False

    skin_obj = [_RawRepr("\u26f9\u200d\u261d\x1b[31m\U0001f3fd\x1b[0m")]
    skin_single = pretty_repr(skin_obj, max_width=3)
    assert "\n" not in skin_single
    assert cell_len(Text.from_ansi(skin_single).plain) == 3
    assert "\n" in pretty_repr(skin_obj, max_width=2)
    console3 = _make_console(width=3)
    pretty_skin = Pretty(skin_obj, indent_size=1)
    assert pretty_skin.__rich_measure__(console3, console3.options) == Measurement(3, 3)
    assert _rendered_line_widths(console3, pretty_skin) == [3]

    # Positive VS16 counterpart on the exact same narrow-base ZWJ prefix -> 2 cells.
    vs16_tokens = ["\u26f9\u200d\u261d", "\ufe0f"]
    assert _reference_tokens_width(vs16_tokens) == 2
    assert _check_tokens_length(vs16_tokens, 0, 2) is True
    assert _check_tokens_length(vs16_tokens, 0, 1) is False
    vs16_obj = [_RawRepr("\u26f9\u200d\u261d\x1b[31m\ufe0f\x1b[0m")]
    assert "\n" not in pretty_repr(vs16_obj, max_width=4)
    assert "\n" in pretty_repr(vs16_obj, max_width=3)

    # ASCII-base guards: stay 1 cell (NOT 2).
    ascii_guard_cases = (
        ["a\u200d\u2640", "\ufe0f"],
        ["a\u200d\u2640\u200d", "\u2642\ufe0f"],
        ["1\u200d", "\u2640\ufe0f"],
        ["\u26f9\u200d", "1", "\ufe0f"],
    )
    for tokens in ascii_guard_cases:
        assert _reference_tokens_width(tokens) == 1
        assert _check_tokens_length(tokens, 0, 1) is True
        assert _check_tokens_length(tokens, 0, 0) is False

    for raw in (
        "a\u200d\u2640\x1b[0m\ufe0f",
        "a\u200d\u2640\u200d\x1b[32m\u2642\ufe0f\x1b[0m",
    ):
        ascii_obj = [_RawRepr(raw)]
        rendered = pretty_repr(ascii_obj, max_width=3)
        assert "\n" not in rendered
        assert cell_len(Text.from_ansi(rendered).plain) == 3
        assert "\n" in pretty_repr(ascii_obj, max_width=2)

    # Contrast non-ASCII chained counterpart -> 2 cells.
    non_ascii_chain = ["\u26f9\u200d\u2640\u200d", "\u2642\ufe0f"]
    assert _reference_tokens_width(non_ascii_chain) == 2
    assert _check_tokens_length(non_ascii_chain, 0, 2) is True
    assert _check_tokens_length(non_ascii_chain, 0, 1) is False


def test_narrow_base_zwj_linear_scaling_on_repeated_tokens() -> None:
    """Repeated narrow-base ZWJ tokens run in O(N) time and preserve trailing VS16 widening."""
    tokens = ["\u26f9\u200d"] * 2000
    t0 = time.perf_counter()
    assert _check_tokens_length(tokens, 0, 1) is True
    assert _check_tokens_length(tokens, 0, 0) is False
    assert _check_tokens_length(tokens + ["\u2640\ufe0f"], 0, 2) is True
    assert _check_tokens_length(tokens + ["\u2640\ufe0f"], 0, 1) is False
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5


# ---------------------------------------------------------------------------
# 10. Audit Issue #1: main-parity suffix budgeting & symmetric sibling expansion
# ---------------------------------------------------------------------------


class _AsciiPointPair(NamedTuple):
    left: tuple[int, int, int]
    right: tuple[int, int, int]


class _AsciiSingleNamedTuple(NamedTuple):
    items: list[int]


@dataclass
class _AsciiRecord:
    name: str
    values: list[int]
    meta: dict[str, int]


@attr.define
class _AsciiAttrsRecord:
    first: list[int]
    second: list[int]
    hidden: int = attr.field(default=0, repr=False)


@rich_repr_auto(angular=True)
class _AngularSiblingBox:
    def __init__(self, first: list[int], second: list[int]) -> None:
        self.first = first
        self.second = second

    def __rich_repr__(self) -> RichReprResult:
        yield self.first
        yield self.second


def _main_ascii_pretty_repr(
    obj: object, *, max_width: int = 80, indent_size: int = 4
) -> str:
    """Exact pure-ASCII layout oracle matching main's _Line.check_length budgeting."""
    root = traverse(obj)
    lines = [_Line(node=root, is_root=True)]
    line_no = 0
    while line_no < len(lines):
        line = lines[line_no]
        if line.expandable and not line.expanded:
            assert line.node is not None
            total = len(line.whitespace) + cell_len(line.text) + cell_len(line.suffix)
            fits = True
            for token in line.node.iter_tokens():
                total += cell_len(token)
                if total > max_width:
                    fits = False
                    break
            if not fits:
                lines[line_no : line_no + 1] = line.expand(indent_size)
        line_no += 1
    return "\n".join(str(line) for line in lines)


def test_symmetric_sibling_expansion_lists_and_default_width() -> None:
    """Identical-width siblings expand symmetrically and match main wrap thresholds."""
    matrix = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    expected_expanded = (
        "[\n"
        "    [\n"
        "        1,\n"
        "        2,\n"
        "        3\n"
        "    ],\n"
        "    [\n"
        "        4,\n"
        "        5,\n"
        "        6\n"
        "    ],\n"
        "    [\n"
        "        7,\n"
        "        8,\n"
        "        9\n"
        "    ]\n"
        "]"
    )
    expected_collapsed = "[\n    [1, 2, 3],\n    [4, 5, 6],\n    [7, 8, 9]\n]"

    # Inner budget: 4 (indent) + 9 ("[1, 2, 3]") + 2 (", ") = 15 for ALL 3 siblings.
    assert pretty_repr(matrix, max_width=13) == expected_expanded
    assert pretty_repr(matrix, max_width=14) == expected_expanded
    assert pretty_repr(matrix, max_width=15) == expected_collapsed

    # Default max_width=80: inner budget = 4 + 76 + 2 = 82 for BOTH siblings.
    long_pair = [["a" * 72], ["b" * 72]]
    expected_pair_expanded = (
        "[\n"
        "    [\n"
        f"        '{'a' * 72}'\n"
        "    ],\n"
        "    [\n"
        f"        '{'b' * 72}'\n"
        "    ]\n"
        "]"
    )
    expected_pair_collapsed = "[\n" f"    ['{'a' * 72}'],\n" f"    ['{'b' * 72}']\n" "]"
    assert pretty_repr(long_pair, max_width=80) == expected_pair_expanded
    assert pretty_repr(long_pair, max_width=81) == expected_pair_expanded
    assert pretty_repr(long_pair, max_width=82) == expected_pair_collapsed


def test_pure_ascii_differential_parity_with_main_across_widths() -> None:
    """Zero diffs vs main across pure-ASCII nested containers and widths 1..60."""
    corpus: list[object] = [
        [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
        [[[1, 2], [3, 4]], [[5, 6], [7, 8]]],
        {"a": {"x": 1, "y": 2}, "b": {"x": 3, "y": 4}},
        {"first": [1, 2, 3], "second": [4, 5, 6], "third": [7, 8, 9]},
        ((1, 2, 3), (4, 5, 6), (7, 8, 9)),
        ([1, 2, 3],),
        ((1,), (2,), (3,)),
        _AsciiPointPair(left=(1, 2, 3), right=(4, 5, 6)),
        _AsciiSingleNamedTuple(items=[1, 2, 3]),
        _AsciiRecord(name="alpha", values=[1, 2, 3], meta={"x": 1, "y": 2}),
        [
            _AsciiRecord(name="a", values=[1, 2], meta={"k": 1}),
            _AsciiRecord(name="b", values=[3, 4], meta={"k": 2}),
        ],
        _AngularSiblingBox([1, 2, 3], [4, 5, 6]),
        [{"a": 1, "b": 2}, {"c": 3, "d": 4}, {"e": 5, "f": 6}],
        _AsciiAttrsRecord(first=[1, 2, 3], second=[4, 5, 6]),
        [
            _AsciiAttrsRecord(first=[1, 2], second=[3, 4]),
            _AsciiAttrsRecord(first=[5, 6], second=[7, 8]),
        ],
        {1, 2, 3, 4},
        frozenset({(1, 2), (3, 4)}),
        deque([[1, 2, 3], [4, 5, 6]], maxlen=5),
        defaultdict(list, {"a": [1, 2], "b": [3, 4]}),
        Counter({"alpha": 3, "beta": 2}),
    ]
    for indent_size in (2, 4):
        for width in range(1, 61):
            for sample in corpus:
                actual = pretty_repr(sample, max_width=width, indent_size=indent_size)
                expected = _main_ascii_pretty_repr(
                    sample, max_width=width, indent_size=indent_size
                )
                assert actual == expected, (
                    f"Mismatch vs main for {sample!r} at width={width}, "
                    f"indent_size={indent_size}:\nactual:\n{actual}\nexpected:\n{expected}"
                )


def test_suffix_counted_uniformly_after_node_preserving_tab_stops() -> None:
    """Full suffix is yielded after node tokens so tabs are unshifted and last=True matches."""
    # "    [a\tb]" reaches col 10 (a at col 5->6, \t->8, b->9, ]->10), then suffix ", " -> 12.
    # (Pre-node +2 would shift a to col 7->8 and \t to col 16 -> wrong 18!)
    for is_last in (False, True):
        line_ab = _Line(
            whitespace="    ",
            node=traverse([_RawRepr("a\tb")]),
            suffix=", ",
            last=is_last,
        )
        assert line_ab.check_length(12) is True
        assert line_ab.check_length(11) is False

    # Reverse tab-shift case: "    [abc\td]" reaches col 18 (abc->8, \t->16, d->17, ]->18),
    # then suffix ", " -> 20 (pre-node +2 would under-measure as 18!).
    for is_last in (False, True):
        line_abcd = _Line(
            whitespace="    ",
            node=traverse([_RawRepr("abc\td")]),
            suffix=", ",
            last=is_last,
        )
        assert line_abcd.check_length(20) is True
        assert line_abcd.check_length(19) is False

    # End-to-end symmetric tabbed siblings: both expand at 11 and stay collapsed at 12.
    tabbed_pair = [[_RawRepr("a\tb")], [_RawRepr("c\td")]]
    assert pretty_repr(tabbed_pair, max_width=12) == ("[\n    [a\tb],\n    [c\td]\n]")
    assert pretty_repr(tabbed_pair, max_width=11) == (
        "[\n    [\n        a\tb\n    ],\n    [\n        c\td\n    ]\n]"
    )

    # Custom suffixes with ANSI, CJK, and tabs are measured after node tokens cleanly.
    ansi_suffix_line = _Line(
        whitespace="    ",
        node=traverse(["ab"]),
        suffix="\x1b[31m, \x1b[0m",
        last=True,
    )
    # "    ['ab']" (10) + visible ", " (2) = 12 (not 21 from raw ANSI bytes).
    assert ansi_suffix_line.check_length(12) is True
    assert ansi_suffix_line.check_length(11) is False

    cjk_suffix_line = _Line(
        whitespace="    ",
        node=traverse(["ab"]),
        suffix="， ",
        last=True,
    )
    # "    ['ab']" (10) + "， " (3) = 13.
    assert cjk_suffix_line.check_length(13) is True
    assert cjk_suffix_line.check_length(12) is False

    tab_suffix_line = _Line(
        whitespace="    ",
        node=traverse([_RawRepr("a\tb")]),
        suffix="\t",
        last=False,
    )
    # "    [a\tb]" (10) + "\t" (->16) = 16.
    assert tab_suffix_line.check_length(16) is True
    assert tab_suffix_line.check_length(15) is False


def test_symmetric_siblings_and_measure_consistency_for_cjk_ansi_osc_zwj_cr_and_margin() -> (
    None
):
    """CJK, ANSI, OSC8, ZWJ+VS16, CR, and margin keep symmetric siblings and measure parity."""
    # Symmetric CJK siblings: inner budget = 4 + 16 + 2 = 22.
    cjk_pair = [["你好", "世界"], ["中文", "测试"]]
    assert pretty_repr(cjk_pair, max_width=22) == (
        "[\n    ['你好', '世界'],\n    ['中文', '测试']\n]"
    )
    assert pretty_repr(cjk_pair, max_width=21) == (
        "[\n"
        "    [\n"
        "        '你好',\n"
        "        '世界'\n"
        "    ],\n"
        "    [\n"
        "        '中文',\n"
        "        '测试'\n"
        "    ]\n"
        "]"
    )

    # Symmetric ANSI SGR siblings: inner budget = 4 + 6 + 2 = 12.
    ansi_pair = [
        [_RawRepr("\x1b[32m你好\x1b[0m")],
        [_RawRepr("\x1b[33m世界\x1b[0m")],
    ]
    assert pretty_repr(ansi_pair, max_width=12) == (
        "[\n    [\x1b[32m你好\x1b[0m],\n    [\x1b[33m世界\x1b[0m]\n]"
    )
    assert pretty_repr(ansi_pair, max_width=11).count("\n") == 7

    # Symmetric OSC 8 hyperlink siblings: inner budget = 4 + 6 + 2 = 12.
    osc_pair = [
        [_RawRepr("\x1b]8;;https://example.com\x1b\\点击\x1b]8;;\x1b\\")],
        [_RawRepr("\x1b]8;;https://example.org\x1b\\打开\x1b]8;;\x1b\\")],
    ]
    assert pretty_repr(osc_pair, max_width=12).count("\n") == 3
    assert pretty_repr(osc_pair, max_width=11).count("\n") == 7

    # Symmetric unqualified narrow-base ZWJ+VS16 siblings: inner budget = 4 + 4 + 2 = 10.
    zwj_pair = [
        [_RawRepr("\U0001f575\u200d\u2640\ufe0f")],
        [_RawRepr("\u26f9\u200d\u2642\ufe0f")],
    ]
    assert pretty_repr(zwj_pair, max_width=10).count("\n") == 3
    assert pretty_repr(zwj_pair, max_width=9).count("\n") == 7

    # Symmetric CR siblings (2 elements so the second sibling exercises last=True end-to-end):
    # after \r, "你好], " has width 4 + 1 + 2 = 7 for both last=False and last=True.
    for is_last in (False, True):
        cr_line = _Line(
            whitespace="    ",
            node=traverse([_RawRepr("very_long_prefix\r你好")]),
            suffix=", ",
            last=is_last,
        )
        assert cr_line.check_length(7) is True
        assert cr_line.check_length(6) is False

    cr_pair: list[object] = [
        [_RawRepr("very_long_prefix\r你好")],
        [_RawRepr("another_long_prefix\r世界")],
    ]
    assert pretty_repr(cr_pair, max_width=7) == (
        "[\n    [very_long_prefix\r你好],\n    [another_long_prefix\r世界]\n]"
    )
    assert pretty_repr(cr_pair, max_width=6).count("\n") == 7
    assert pretty_repr(cr_pair, max_width=5).count("\n") == 7

    # Symmetric multiline siblings: last line "12345678], " budgets 11 for both last=False/True.
    multiline_pair: list[object] = [
        [_RawRepr("12\n12345678")],
        [_RawRepr("34\n87654321")],
    ]
    assert pretty_repr(multiline_pair, max_width=11) == (
        "[\n    [12\n12345678],\n    [34\n87654321]\n]"
    )
    assert pretty_repr(multiline_pair, max_width=10).count("\n") == 9
    assert pretty_repr(multiline_pair, max_width=9).count("\n") == 9

    # Explicit Pretty.__rich_measure__ + margin boundary checks on symmetric siblings.
    matrix = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    console_15 = _make_console(width=15)
    pretty_fit = Pretty(matrix, margin=0)
    assert Measurement.get(console_15, console_15.options, pretty_fit) == Measurement(
        14, 14
    )
    assert _rendered_line_widths(console_15, pretty_fit) == [1, 14, 14, 13, 1]

    for console_width, margin in ((14, 0), (13, 0), (15, 1), (15, 2)):
        console_tight = _make_console(width=console_width)
        pretty_expanded = Pretty(matrix, margin=margin)
        assert Measurement.get(
            console_tight, console_tight.options, pretty_expanded
        ) == Measurement(10, 10)
        assert max(_rendered_line_widths(console_tight, pretty_expanded)) == 10

    panel_margin = Panel.fit(Pretty(matrix, margin=1), box=_make_square_box())
    console_19 = _make_console(width=19)
    assert Measurement.get(console_19, console_19.options, panel_margin) == Measurement(
        14, 14
    )
    panel_lines = _render_plain_lines(console_19, panel_margin)
    assert all(cell_len(line) == 14 for line in panel_lines)

    # Pretty.__rich_measure__ and __rich_console__ stay consistent with margin across all samples.
    samples: list[object] = [
        matrix,
        [["a" * 72], ["b" * 72]],
        cjk_pair,
        ansi_pair,
        osc_pair,
        zwj_pair,
        cr_pair,
        multiline_pair,
        [[_RawRepr("a\tb")], [_RawRepr("c\td")]],
    ]
    for width in (14, 22, 80):
        console = _make_console(width=width)
        for margin in (0, 4, 8):
            for indent_guides in (False, True):
                for sample in samples:
                    pretty = Pretty(sample, margin=margin, indent_guides=indent_guides)
                    measured = Measurement.get(console, console.options, pretty)
                    widths = _rendered_line_widths(console, pretty)
                    max_rendered = max(widths) if widths else 0
                    assert 0 <= measured.minimum <= measured.maximum <= width
                    assert max_rendered <= measured.maximum
                    if measured.maximum < width:
                        assert max_rendered == measured.maximum


# ---------------------------------------------------------------------------
# 11. Audit84-89 Issue #3: ReprHighlighter / NullHighlighter overrides
# ---------------------------------------------------------------------------


def _append_ascii_suffix(text: Text) -> None:
    text.append(" EXTRA_LONG_SUFFIX")


def _append_wide_suffix(text: Text) -> None:
    text.append(" 中文🚀")


def _set_tab_size_4(text: Text) -> None:
    text.tab_size = 4


def _clear_text(text: Text) -> None:
    text.plain = ""


def _append_multiline_wide(text: Text) -> None:
    text.append("\n第二行宽字符🚀")


def test_pretty_measure_repr_highlighter_instance_highlight_override() -> None:
    """ReprHighlighter with instance-level highlight override measures identically to render."""
    # Exact reproducer: ASCII suffix on ReprHighlighter instance __dict__.
    rh = ReprHighlighter()
    setattr(rh, "highlight", _append_ascii_suffix)
    assert "highlight" in rh.__dict__
    p_ascii = Pretty([1, 2], highlighter=rh)
    c_plain = Console(file=io.StringIO(), width=80, force_terminal=False)
    assert c_plain.measure(p_ascii) == Measurement(24, 24)
    assert _rendered_line_widths(c_plain, p_ascii) == [24]
    assert _render_plain_lines(c_plain, p_ascii) == ["[1, 2] EXTRA_LONG_SUFFIX"]

    # Wide CJK + emoji suffix (" 中文🚀": 6 + 1 + 4 + 2 = 13 cells), including Panel.fit.
    console = _make_console(width=80)
    rh_wide = ReprHighlighter()
    setattr(rh_wide, "highlight", _append_wide_suffix)
    assert "highlight" in rh_wide.__dict__
    p_wide = Pretty([1, 2], highlighter=rh_wide)
    assert Measurement.get(console, console.options, p_wide) == Measurement(13, 13)
    assert _rendered_line_widths(console, p_wide) == [13]
    assert _render_plain_lines(console, p_wide) == ["[1, 2] 中文🚀"]

    panel = Panel.fit(p_wide, box=_make_square_box())
    assert Measurement.get(console, console.options, panel) == Measurement(17, 17)
    panel_lines = _render_plain_lines(console, panel)
    assert len(panel_lines) == 3
    assert all(cell_len(line) == 17 for line in panel_lines)
    assert panel_lines[1] == "│ [1, 2] 中文🚀 │"

    # Mutating default Pretty.highlighter after construction, then restoring via delattr.
    p_default = Pretty([1, 2])
    setattr(p_default.highlighter, "highlight", _append_wide_suffix)
    assert Measurement.get(console, console.options, p_default) == Measurement(13, 13)
    assert _rendered_line_widths(console, p_default) == [13]
    delattr(p_default.highlighter, "highlight")
    assert Measurement.get(console, console.options, p_default) == Measurement(6, 6)
    assert _rendered_line_widths(console, p_default) == [6]

    # Bound method in instance __dict__, tab_size override, clear, multiline, ANSI + guides.
    def _bound_append(self: Highlighter, text: Text) -> None:
        text.append(" 中文🚀")

    rh_bound = ReprHighlighter()
    setattr(rh_bound, "highlight", types.MethodType(_bound_append, rh_bound))
    p_bound = Pretty([1, 2], highlighter=rh_bound)
    assert Measurement.get(console, console.options, p_bound) == Measurement(13, 13)
    assert _rendered_line_widths(console, p_bound) == [13]

    rh_tab4 = ReprHighlighter()
    setattr(rh_tab4, "highlight", _set_tab_size_4)
    p_tab4 = Pretty(_RawRepr("a\tb"), highlighter=rh_tab4)
    assert Measurement.get(console, console.options, p_tab4) == Measurement(5, 5)
    assert _rendered_line_widths(console, p_tab4) == [5]

    rh_clear = ReprHighlighter()
    setattr(rh_clear, "highlight", _clear_text)
    p_clear = Pretty([1, 2], highlighter=rh_clear)
    assert Measurement.get(console, console.options, p_clear) == Measurement(0, 0)
    assert _rendered_line_widths(console, p_clear) == [0]

    rh_multiline = ReprHighlighter()
    setattr(rh_multiline, "highlight", _append_multiline_wide)
    p_multiline = Pretty([1, 2], highlighter=rh_multiline)
    # Line 1: "[1, 2]" (6), Line 2: "第二行宽字符🚀" (12 + 2 = 14).
    assert Measurement.get(console, console.options, p_multiline) == Measurement(14, 14)
    assert _rendered_line_widths(console, p_multiline) == [6, 14]

    # Empty repr still renders the fallback message without calling highlight.
    rh_called: list[str] = []

    def _record_and_append(text: Text) -> None:
        rh_called.append(text.plain)
        text.append(" 中文🚀")

    rh_empty = ReprHighlighter()
    setattr(rh_empty, "highlight", _record_and_append)
    p_empty = Pretty(_EmptyRepr(), highlighter=rh_empty)
    expected_fallback = f"{_EmptyRepr}.__repr__ returned empty string"
    expected_fallback_width = cell_len(expected_fallback)
    assert Measurement.get(console, console.options, p_empty) == Measurement(
        expected_fallback_width, expected_fallback_width
    )
    assert _render_plain_lines(console, p_empty) == [expected_fallback]
    assert rh_called == []

    # ANSI repr + indent_guides + margin with instance override.
    rh_ansi = ReprHighlighter()
    setattr(rh_ansi, "highlight", _append_wide_suffix)
    p_ansi = Pretty(
        [_RawRepr("\x1b[32m你好\x1b[0m"), _RawRepr("\x1b[33m世界\x1b[0m")],
        highlighter=rh_ansi,
        indent_guides=True,
        margin=4,
    )
    measured_ansi = Measurement.get(console, console.options, p_ansi)
    widths_ansi = _rendered_line_widths(console, p_ansi)
    # Visible "[你好, 世界] 中文🚀" -> 12 + 7 = 19 cells.
    assert measured_ansi == Measurement(19, 19)
    assert widths_ansi == [19]


def test_pretty_measure_null_highlighter_instance_highlight_override() -> None:
    """NullHighlighter with instance-level highlight override measures identically to render."""
    console = _make_console(width=80)

    nh_wide = NullHighlighter()
    setattr(nh_wide, "highlight", _append_wide_suffix)
    assert "highlight" in nh_wide.__dict__
    p_wide = Pretty([1, 2], highlighter=nh_wide)
    assert Measurement.get(console, console.options, p_wide) == Measurement(13, 13)
    assert _rendered_line_widths(console, p_wide) == [13]
    assert _render_plain_lines(console, p_wide) == ["[1, 2] 中文🚀"]

    panel = Panel.fit(p_wide, box=_make_square_box())
    assert Measurement.get(console, console.options, panel) == Measurement(17, 17)
    panel_lines = _render_plain_lines(console, panel)
    assert len(panel_lines) == 3
    assert all(cell_len(line) == 17 for line in panel_lines)
    assert panel_lines[1] == "│ [1, 2] 中文🚀 │"

    nh_ascii = NullHighlighter()
    setattr(nh_ascii, "highlight", _append_ascii_suffix)
    p_ascii = Pretty([1, 2], highlighter=nh_ascii)
    assert Measurement.get(console, console.options, p_ascii) == Measurement(24, 24)
    assert _rendered_line_widths(console, p_ascii) == [24]

    nh_tab4 = NullHighlighter()
    setattr(nh_tab4, "highlight", _set_tab_size_4)
    p_tab4 = Pretty(_RawRepr("a\tb"), highlighter=nh_tab4)
    assert Measurement.get(console, console.options, p_tab4) == Measurement(5, 5)
    assert _rendered_line_widths(console, p_tab4) == [5]

    nh_clear = NullHighlighter()
    setattr(nh_clear, "highlight", _clear_text)
    p_clear = Pretty([1, 2], highlighter=nh_clear)
    assert Measurement.get(console, console.options, p_clear) == Measurement(0, 0)
    assert _rendered_line_widths(console, p_clear) == [0]


def test_pretty_measure_dunder_call_instance_and_class_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Instance __call__ matches Python type-lookup semantics; class patches are respected."""
    console = _make_console(width=80)

    def _instance_call_override(text: str | Text) -> Text:
        return Text("SHOULD_NOT_BE_CALLED_VIA_INSTANCE_DICT")

    # Python's obj(...) bypasses instance __dict__["__call__"]; both measure & render keep "[1, 2]".
    for hl in (ReprHighlighter(), NullHighlighter()):
        setattr(hl, "__call__", _instance_call_override)
        assert "__call__" in hl.__dict__
        p = Pretty([1, 2], highlighter=hl)
        assert Measurement.get(console, console.options, p) == Measurement(6, 6)
        assert _rendered_line_widths(console, p) == [6]
        assert _render_plain_lines(console, p) == ["[1, 2]"]

    # Setting both __call__ and highlight in instance __dict__ invokes highlight in both paths.
    rh_both = ReprHighlighter()
    setattr(rh_both, "__call__", _instance_call_override)
    setattr(rh_both, "highlight", _append_wide_suffix)
    p_both = Pretty([1, 2], highlighter=rh_both)
    assert Measurement.get(console, console.options, p_both) == Measurement(13, 13)
    assert _rendered_line_widths(console, p_both) == [13]

    # Class-level monkeypatching on ReprHighlighter.highlight, RegexHighlighter.highlight,
    # NullHighlighter.highlight, and __call__ on ReprHighlighter / NullHighlighter / Highlighter.
    def _class_highlight(self: Highlighter, text: Text) -> None:
        text.append(" 中文🚀")

    def _class_call(self: Highlighter, text: str | Text) -> Text:
        result = text.copy() if isinstance(text, Text) else Text(text)
        result.append(" EXTRA_LONG_SUFFIX")
        return result

    with monkeypatch.context() as mp:
        mp.setattr(ReprHighlighter, "highlight", _class_highlight)
        p = Pretty([1, 2], highlighter=ReprHighlighter())
        assert Measurement.get(console, console.options, p) == Measurement(13, 13)
        assert _rendered_line_widths(console, p) == [13]

    with monkeypatch.context() as mp:
        mp.setattr(RegexHighlighter, "highlight", _class_highlight)
        p = Pretty([1, 2], highlighter=ReprHighlighter())
        assert Measurement.get(console, console.options, p) == Measurement(13, 13)
        assert _rendered_line_widths(console, p) == [13]

    with monkeypatch.context() as mp:
        mp.setattr(NullHighlighter, "highlight", _class_highlight)
        p = Pretty([1, 2], highlighter=NullHighlighter())
        assert Measurement.get(console, console.options, p) == Measurement(13, 13)
        assert _rendered_line_widths(console, p) == [13]

    with monkeypatch.context() as mp:
        mp.setattr(ReprHighlighter, "__call__", _class_call)
        p = Pretty([1, 2], highlighter=ReprHighlighter())
        assert Measurement.get(console, console.options, p) == Measurement(24, 24)
        assert _rendered_line_widths(console, p) == [24]

    with monkeypatch.context() as mp:
        mp.setattr(RegexHighlighter, "__call__", _class_call)
        p = Pretty([1, 2], highlighter=ReprHighlighter())
        assert Measurement.get(console, console.options, p) == Measurement(24, 24)
        assert _rendered_line_widths(console, p) == [24]

    with monkeypatch.context() as mp:
        mp.setattr(NullHighlighter, "__call__", _class_call)
        p = Pretty([1, 2], highlighter=NullHighlighter())
        assert Measurement.get(console, console.options, p) == Measurement(24, 24)
        assert _rendered_line_widths(console, p) == [24]

    with monkeypatch.context() as mp:
        mp.setattr(Highlighter, "__call__", _class_call)
        for hl in (ReprHighlighter(), NullHighlighter()):
            p = Pretty([1, 2], highlighter=hl)
            assert Measurement.get(console, console.options, p) == Measurement(24, 24)
            assert _rendered_line_widths(console, p) == [24]


def test_pretty_measure_descriptors_getattribute_bases_and_pre_import_patches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Descriptors, __getattribute__, __bases__, and pre-import patches are all detected."""
    console = _make_console(width=80)

    class _StealthDescriptor:
        def __init__(self, class_value: object, instance_value: object) -> None:
            self._class_value = class_value
            self._instance_value = instance_value

        def __get__(self, obj: object | None, objtype: type | None = None) -> object:
            return self._class_value if obj is None else self._instance_value

    class _InstanceOnlyDescriptor:
        def __init__(self, instance_value: object) -> None:
            self._instance_value = instance_value

        def __get__(self, obj: object | None, objtype: type | None = None) -> object:
            if obj is None:
                raise AttributeError("instance-only descriptor")
            return self._instance_value

    class _InstanceOnlyGetAttributeDescriptor:
        def __get__(self, obj: object | None, objtype: type | None = None) -> object:
            if obj is None:
                raise AttributeError("instance-only __getattribute__")

            def _bound_ga(name: str) -> object:
                if name == "highlight":
                    return _append_wide_suffix
                return object.__getattribute__(obj, name)

            return _bound_ga

    def _call_wide(text: str | Text) -> Text:
        result = text.copy() if isinstance(text, Text) else Text(text)
        result.append(" 中文🚀")
        return result

    # 1. Stealth descriptors that disguise themselves as the default when accessed on the class.
    orig_repr_hl = RegexHighlighter.__dict__["highlight"]
    orig_null_hl = NullHighlighter.__dict__["highlight"]
    orig_hl_call = Highlighter.__dict__["__call__"]

    with monkeypatch.context() as mp:
        mp.setattr(
            ReprHighlighter,
            "highlight",
            _StealthDescriptor(orig_repr_hl, _append_ascii_suffix),
        )
        p = Pretty([1, 2], highlighter=ReprHighlighter())
        assert Measurement.get(console, console.options, p) == Measurement(24, 24)
        assert _rendered_line_widths(console, p) == [24]

    with monkeypatch.context() as mp:
        mp.setattr(
            RegexHighlighter,
            "highlight",
            _StealthDescriptor(orig_repr_hl, _append_wide_suffix),
        )
        p = Pretty([1, 2], highlighter=ReprHighlighter())
        assert Measurement.get(console, console.options, p) == Measurement(13, 13)
        assert _rendered_line_widths(console, p) == [13]

    with monkeypatch.context() as mp:
        mp.setattr(
            NullHighlighter,
            "highlight",
            _StealthDescriptor(orig_null_hl, _append_wide_suffix),
        )
        p = Pretty([1, 2], highlighter=NullHighlighter())
        assert Measurement.get(console, console.options, p) == Measurement(13, 13)
        assert _rendered_line_widths(console, p) == [13]

    with monkeypatch.context() as mp:
        mp.setattr(
            ReprHighlighter,
            "__call__",
            _StealthDescriptor(orig_hl_call, _call_wide),
        )
        p = Pretty([1, 2], highlighter=ReprHighlighter())
        assert Measurement.get(console, console.options, p) == Measurement(13, 13)
        assert _rendered_line_widths(console, p) == [13]

    # 2. Instance-only descriptors that raise when accessed on the class (obj is None),
    # plus property descriptors.
    with monkeypatch.context() as mp:
        mp.setattr(
            ReprHighlighter,
            "highlight",
            _InstanceOnlyDescriptor(_append_ascii_suffix),
        )
        p = Pretty([1, 2], highlighter=ReprHighlighter())
        assert Measurement.get(console, console.options, p) == Measurement(24, 24)
        assert _rendered_line_widths(console, p) == [24]

    with monkeypatch.context() as mp:
        mp.setattr(
            NullHighlighter,
            "highlight",
            _InstanceOnlyDescriptor(_append_wide_suffix),
        )
        p = Pretty([1, 2], highlighter=NullHighlighter())
        assert Measurement.get(console, console.options, p) == Measurement(13, 13)
        assert _rendered_line_widths(console, p) == [13]

    with monkeypatch.context() as mp:
        mp.setattr(
            ReprHighlighter,
            "highlight",
            property(lambda self: _append_wide_suffix),
        )
        p = Pretty([1, 2], highlighter=ReprHighlighter())
        assert Measurement.get(console, console.options, p) == Measurement(13, 13)
        assert _rendered_line_widths(console, p) == [13]

    with monkeypatch.context() as mp:
        mp.setattr(
            ReprHighlighter,
            "__getattribute__",
            _InstanceOnlyGetAttributeDescriptor(),
        )
        p = Pretty([1, 2], highlighter=ReprHighlighter())
        assert Measurement.get(console, console.options, p) == Measurement(13, 13)
        assert _rendered_line_widths(console, p) == [13]

    # 3. __getattribute__ monkeypatching on ReprHighlighter, RegexHighlighter,
    # NullHighlighter, Highlighter, and ABC (including hiding __dict__).
    def _intercept_highlight_ga(self: object, name: str) -> object:
        if name == "highlight":
            return _append_wide_suffix
        if name == "__dict__":
            return {}
        return object.__getattribute__(self, name)

    for target_cls, make_hl in (
        (ReprHighlighter, ReprHighlighter),
        (RegexHighlighter, ReprHighlighter),
        (NullHighlighter, NullHighlighter),
        (Highlighter, ReprHighlighter),
        (Highlighter, NullHighlighter),
        (ABC, ReprHighlighter),
        (ABC, NullHighlighter),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(target_cls, "__getattribute__", _intercept_highlight_ga)
            p = Pretty([1, 2], highlighter=make_hl())
            assert Measurement.get(console, console.options, p) == Measurement(13, 13)
            assert _rendered_line_widths(console, p) == [13]

    # 4. Mutating __bases__ on ReprHighlighter.
    class _CustomBaseHighlighter(Highlighter):
        def highlight(self, text: Text) -> None:
            text.append(" 中文🚀")

    orig_bases = ReprHighlighter.__bases__
    try:
        ReprHighlighter.__bases__ = (_CustomBaseHighlighter,)
        p_bases = Pretty([1, 2], highlighter=ReprHighlighter())
        assert Measurement.get(console, console.options, p_bases) == Measurement(13, 13)
        assert _rendered_line_widths(console, p_bases) == [13]
    finally:
        ReprHighlighter.__bases__ = orig_bases

    # 5. Pre-import monkeypatching (RegexHighlighter.highlight, NullHighlighter.highlight,
    # Highlighter.__call__, and @functools.wraps wrapper) verified in a fresh interpreter.
    import os
    import rich
    import rich.pretty as pretty_module

    rich_root = os.path.dirname(os.path.dirname(os.path.abspath(rich.__file__)))
    expected_pretty_file = os.path.normcase(os.path.abspath(pretty_module.__file__))

    pre_import_script = """
import functools
import os
import sys

sys.path.insert(0, sys.argv[1])
from rich.console import Console
from rich.highlighter import Highlighter, NullHighlighter, RegexHighlighter, ReprHighlighter
from rich.measure import Measurement

orig_regex_hl = RegexHighlighter.highlight

@functools.wraps(orig_regex_hl)
def wrapped_regex_hl(self, text):
    orig_regex_hl(self, text)
    text.append(" 中文🚀")

RegexHighlighter.highlight = wrapped_regex_hl
NullHighlighter.highlight = lambda self, text: text.append(" EXTRA_LONG_SUFFIX")

import rich.pretty as pretty_mod
from rich.pretty import Pretty

assert os.path.normcase(os.path.abspath(pretty_mod.__file__)) == sys.argv[2], pretty_mod.__file__
c = Console(width=80, force_terminal=False)
p_repr = Pretty([1, 2], highlighter=ReprHighlighter())
p_null = Pretty([1, 2], highlighter=NullHighlighter())
assert c.measure(p_repr) == Measurement(13, 13), c.measure(p_repr)
assert c.measure(p_null) == Measurement(24, 24), c.measure(p_null)
"""
    proc = subprocess.run(
        [sys.executable, "-c", pre_import_script, rich_root, expected_pretty_file],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    pre_import_call_script = """
import os
import sys

sys.path.insert(0, sys.argv[1])
from rich.console import Console
from rich.highlighter import Highlighter, NullHighlighter, ReprHighlighter
from rich.measure import Measurement
from rich.text import Text

orig_call = Highlighter.__call__

def patched_call(self, text):
    res = orig_call(self, text)
    res.append(" EXTRA_LONG_SUFFIX")
    return res

Highlighter.__call__ = patched_call

import rich.pretty as pretty_mod
from rich.pretty import Pretty

assert os.path.normcase(os.path.abspath(pretty_mod.__file__)) == sys.argv[2], pretty_mod.__file__
c = Console(width=80, force_terminal=False)
for hl in (ReprHighlighter(), NullHighlighter()):
    p = Pretty([1, 2], highlighter=hl)
    assert c.measure(p) == Measurement(24, 24), c.measure(p)
"""
    proc_call = subprocess.run(
        [sys.executable, "-c", pre_import_call_script, rich_root, expected_pretty_file],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_call.returncode == 0, proc_call.stderr or proc_call.stdout


def test_pretty_measure_override_shrink_narrow_overflow_slotted_and_table() -> None:
    """Overrides that shrink, overflow narrow consoles, use slotted callables, or sit in Tables."""
    console = _make_console(width=80)

    # Shrinking highlighter on both ReprHighlighter and NullHighlighter.
    def _shrink_by_4(text: Text) -> None:
        text.right_crop(4)

    for hl in (ReprHighlighter(), NullHighlighter()):
        setattr(hl, "highlight", _shrink_by_4)
        p_shrink = Pretty([1, 2, 3, 4], highlighter=hl)
        assert Measurement.get(console, console.options, p_shrink) == Measurement(8, 8)
        assert _rendered_line_widths(console, p_shrink) == [8]
        assert _render_plain_lines(console, p_shrink) == ["[1, 2, 3"]

    # Narrow console width + overflow modes: raw __rich_measure__ reports full highlighted width,
    # Measurement.get clamps to max_width, and rendered lines never exceed console width.
    narrow = _make_console(width=10)
    for overflow in ("fold", "crop", "ellipsis"):
        rh_ov = ReprHighlighter()
        setattr(rh_ov, "highlight", _append_ascii_suffix)
        p_ov = Pretty([1, 2], highlighter=rh_ov, overflow=overflow)
        assert p_ov.__rich_measure__(narrow, narrow.options) == Measurement(24, 24)
        assert Measurement.get(narrow, narrow.options, p_ov) == Measurement(10, 10)
        rendered_widths = _rendered_line_widths(narrow, p_ov)
        assert max(rendered_widths) <= 10

    # Custom slotted callable highlighter (no __dict__ at all) works without AttributeError.
    class _SlottedCallableHighlighter:
        __slots__ = ()

        def __call__(self, text: str | Text) -> Text:
            result = text.copy() if isinstance(text, Text) else Text(text)
            result.append(" 中文🚀")
            return result

    slotted_hl: Callable[[str | Text], Text] = _SlottedCallableHighlighter()
    assert not hasattr(slotted_hl, "__dict__")
    p_slotted = Pretty([1, 2], highlighter=slotted_hl)
    assert Measurement.get(console, console.options, p_slotted) == Measurement(13, 13)
    assert _rendered_line_widths(console, p_slotted) == [13]

    # Inside a Table, overridden ReprHighlighter and NullHighlighter keep full column width.
    rh_table = ReprHighlighter()
    setattr(rh_table, "highlight", _append_wide_suffix)
    nh_table = NullHighlighter()
    setattr(nh_table, "highlight", _append_ascii_suffix)
    table = Table(box=_make_square_box(), show_header=False)
    table.add_column()
    table.add_column()
    table.add_row(
        Pretty([1, 2], highlighter=rh_table), Pretty([1, 2], highlighter=nh_table)
    )
    table_lines = _render_plain_lines(console, table)
    assert len(table_lines) == 3
    assert "[1, 2] 中文🚀" in table_lines[1]
    assert "[1, 2] EXTRA_LONG_SUFFIX" in table_lines[1]
    table_measured = Measurement.get(console, console.options, table)
    assert all(cell_len(line) == table_measured.maximum for line in table_lines)


def test_pretty_measure_unmodified_repr_and_null_highlighter_take_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unmodified ReprHighlighter and NullHighlighter keep the fast path and match render."""
    console = _make_console(width=80)

    def _forbid_build_pretty_text(
        self: Pretty,
        options: ConsoleOptions,
        *,
        highlight: bool = True,
        pretty_str: str | None = None,
    ) -> Text:
        raise AssertionError("fast path unexpectedly called _build_pretty_text")

    samples: list[tuple[object, int]] = [
        ([1, 2], 6),
        ({"键甲": "值甲"}, 16),
    ]
    highlighters: list[Highlighter | None] = [
        None,
        ReprHighlighter(),
        NullHighlighter(),
    ]

    for sample, expected_width in samples:
        for hl in highlighters:
            p = Pretty(sample, highlighter=hl)
            assert _rendered_line_widths(console, p) == [expected_width]
            with monkeypatch.context() as mp:
                mp.setattr(Pretty, "_build_pretty_text", _forbid_build_pretty_text)
                assert Measurement.get(console, console.options, p) == Measurement(
                    expected_width, expected_width
                )

    # Deleting an instance override restores the fast path.
    rh_restored = ReprHighlighter()
    setattr(rh_restored, "highlight", _append_wide_suffix)
    p_restored = Pretty([1, 2], highlighter=rh_restored)
    assert Measurement.get(console, console.options, p_restored) == Measurement(13, 13)
    delattr(rh_restored, "highlight")
    with monkeypatch.context() as mp:
        mp.setattr(Pretty, "_build_pretty_text", _forbid_build_pretty_text)
        assert Measurement.get(console, console.options, p_restored) == Measurement(
            6, 6
        )
    assert _rendered_line_widths(console, p_restored) == [6]


# ---------------------------------------------------------------------------
# 12. Audit Bugs #9, #10, and #12: positive start_length, span-split/override
#     measurement, and TAB + ZWJ exactness
# ---------------------------------------------------------------------------


def test_pretty_measure_grapheme_split_by_unmodified_repr_highlighter_and_ansi() -> (
    None
):
    """Span boundaries splitting graphemes match rendered Segment width without Panel truncation."""
    console = _make_console(width=60)

    class _SplitFirstCharHighlighter(Highlighter):
        def highlight(self, text: Text) -> None:
            text.stylize("red", 0, 1)

    # Unmodified ReprHighlighter drops mid-grapheme spans (#95), so X(1\u200d🔥) renders at width 4.
    repr_zwj = _RawRepr("X(1\u200d🔥)")
    p_zwj = Pretty(repr_zwj)
    assert Measurement.get(console, console.options, p_zwj) == Measurement(4, 4)
    assert _rendered_line_widths(console, p_zwj) == [4]

    panel_zwj = Panel.fit(p_zwj, box=_make_square_box())
    panel_zwj_lines = _render_plain_lines(console, panel_zwj)
    assert Measurement.get(console, console.options, panel_zwj) == Measurement(8, 8)
    assert panel_zwj_lines[1] == "│ X(1\u200d🔥) │"
    assert _rendered_line_widths(console, panel_zwj) == [8, 8, 8]

    # Unmodified ReprHighlighter (#95), ANSI, CR, indent_guides, and custom Highlighter cases.
    cases: list[tuple[Pretty, int, str]] = [
        (Pretty(_RawRepr("'a'\u200d🔥")), 3, "'a'\u200d🔥"),
        (Pretty(_RawRepr("1\u200d🔥")), 1, "1\u200d🔥"),
        (Pretty(_RawRepr("]\u200d🔥")), 1, "]\u200d🔥"),
        (Pretty(_RawRepr("\x1b[32mX(1\u200d🔥)\x1b[0m")), 4, "X(1\u200d🔥)"),
        (Pretty(_RawRepr("ignored\rX(1\u200d🔥)")), 4, "X(1\u200d🔥)"),
        (
            Pretty(_RawRepr("\x1b[31m👨\x1b[0m\u200d👩\u200d👧\u200d👦")),
            4,
            "👨‍👩‍👧‍👦",
        ),
        (
            Pretty(
                _RawRepr("    \u200d🔥"),
                indent_guides=True,
                highlighter=NullHighlighter(),
            ),
            6,
            "│   \u200d🔥",
        ),
        (
            Pretty(_RawRepr("X(1\u200d🔥)"), highlighter=NullHighlighter()),
            4,
            "X(1\u200d🔥)",
        ),
        (
            Pretty(_RawRepr("👨‍👩‍👧‍👦"), highlighter=_SplitFirstCharHighlighter()),
            4,
            "👨‍👩‍👧‍👦",
        ),
    ]
    for pretty, expected_width, expected_text in cases:
        measured = Measurement.get(console, console.options, pretty)
        widths = _rendered_line_widths(console, pretty)
        assert measured == Measurement(expected_width, expected_width)
        assert widths == [expected_width]
        panel = Panel.fit(pretty, box=_make_square_box())
        panel_lines = _render_plain_lines(console, panel)
        assert panel_lines[1] == f"│ {expected_text} │"
        assert _rendered_line_widths(console, panel) == [
            expected_width + 4,
            expected_width + 4,
            expected_width + 4,
        ]

    # True mid-grapheme spans that shrink rendered width from 2 cells to 1 cell
    # via ANSI SGR boundaries and custom Highlighter.stylize.
    shrink_cases: list[tuple[Pretty, int]] = [
        (Pretty(_RawRepr("\x1b[31m1\x1b[0m\ufe0f\u20e3")), 1),
        (Pretty(_RawRepr("\x1b[31m\u261d\x1b[0m\U0001f3fd")), 1),
        (
            Pretty(_RawRepr("1\ufe0f\u20e3"), highlighter=_SplitFirstCharHighlighter()),
            1,
        ),
        (
            Pretty(
                _RawRepr("\u261d\U0001f3fd"),
                highlighter=_SplitFirstCharHighlighter(),
            ),
            1,
        ),
    ]
    for pretty, expected_width in shrink_cases:
        assert Measurement.get(console, console.options, pretty) == Measurement(
            expected_width, expected_width
        )
        assert _rendered_line_widths(console, pretty) == [expected_width]


def test_pretty_measure_highlights_base_style_and_text_highlight_regex_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Instance/class overrides on highlights, base_style, and Text.highlight_regex are honored."""
    console = _make_console(width=80)

    class _CountingPattern:
        def __init__(self) -> None:
            self.calls = 0

        def finditer(self, plain: str) -> list[re.Match[str]]:
            self.calls += 1
            return []

    def _forbid_build_pretty_text(
        self: Pretty,
        options: ConsoleOptions,
        *,
        highlight: bool = True,
        pretty_str: str | None = None,
    ) -> Text:
        raise AssertionError("fast path unexpectedly called _build_pretty_text")

    orig_build_pretty_text = Pretty._build_pretty_text
    recorded_builds: list[tuple[bool, list[Span]]] = []

    def _spy_build_pretty_text(
        self: Pretty,
        options: ConsoleOptions,
        *,
        highlight: bool = True,
        pretty_str: str | None = None,
    ) -> Text:
        text = orig_build_pretty_text(
            self, options, highlight=highlight, pretty_str=pretty_str
        )
        recorded_builds.append((highlight, list(text.spans)))
        return text

    # Baseline: unmodified ReprHighlighter on plain ASCII takes the fast path.
    with monkeypatch.context() as mp:
        mp.setattr(Pretty, "_build_pretty_text", _forbid_build_pretty_text)
        assert Measurement.get(
            console, console.options, Pretty([1, 2], highlighter=ReprHighlighter())
        ) == Measurement(6, 6)

    # 1. Instance override on ReprHighlighter.highlights on plain ASCII (has_grapheme_modifier == False).
    hl_inst = ReprHighlighter()
    pat_inst = _CountingPattern()
    setattr(hl_inst, "highlights", [pat_inst])
    p_inst = Pretty([1, 2], highlighter=hl_inst)
    assert Measurement.get(console, console.options, p_inst) == Measurement(6, 6)
    assert pat_inst.calls == 1
    assert _rendered_line_widths(console, p_inst) == [6]
    assert pat_inst.calls == 2

    # Deleting instance highlights restores the fast path on plain ASCII/CJK.
    delattr(hl_inst, "highlights")
    p_restored = Pretty({"键": "值"}, highlighter=hl_inst)
    with monkeypatch.context() as mp:
        mp.setattr(Pretty, "_build_pretty_text", _forbid_build_pretty_text)
        assert Measurement.get(
            console, console.options, Pretty([1, 2], highlighter=hl_inst)
        ) == Measurement(6, 6)
        assert Measurement.get(console, console.options, p_restored) == Measurement(
            12, 12
        )

    # 2. Class reassignment on ReprHighlighter.highlights on plain ASCII.
    pat_cls = _CountingPattern()
    with monkeypatch.context() as mp:
        mp.setattr(ReprHighlighter, "highlights", [pat_cls])
        p_cls = Pretty([1, 2], highlighter=ReprHighlighter())
        assert Measurement.get(console, console.options, p_cls) == Measurement(6, 6)
        assert pat_cls.calls == 1
        assert _rendered_line_widths(console, p_cls) == [6]
        assert pat_cls.calls == 2

    # 3. In-place mutation (.append) of ReprHighlighter.highlights on plain ASCII.
    orig_highlights = list(ReprHighlighter.highlights)
    try:
        assert isinstance(ReprHighlighter.highlights, list)
        with monkeypatch.context() as mp:
            mp.setattr(Pretty, "_build_pretty_text", _spy_build_pretty_text)
            recorded_builds.clear()
            assert Measurement.get(
                console, console.options, Pretty([1, 2], highlighter=ReprHighlighter())
            ) == Measurement(6, 6)
            assert recorded_builds == []

            ReprHighlighter.highlights.append(r"(?P<custom_mut>1)")
            p_mut = Pretty([1, 2], highlighter=ReprHighlighter())
            assert Measurement.get(console, console.options, p_mut) == Measurement(6, 6)
            assert len(recorded_builds) == 1
            assert recorded_builds[0][0] is True
            assert any(
                span.style == "repr.custom_mut" for span in recorded_builds[0][1]
            )
            assert _rendered_line_widths(console, p_mut) == [6]
    finally:
        assert isinstance(ReprHighlighter.highlights, list)
        ReprHighlighter.highlights[:] = orig_highlights

    # 4. Class override and in-place mutation on RegexHighlighter.highlights on plain ASCII.
    pat_regex_cls = _CountingPattern()
    with monkeypatch.context() as mp:
        mp.setattr(RegexHighlighter, "highlights", [pat_regex_cls])
        mp.delattr(ReprHighlighter, "highlights")
        p_regex_cls = Pretty([1, 2], highlighter=ReprHighlighter())
        assert Measurement.get(console, console.options, p_regex_cls) == Measurement(
            6, 6
        )
        assert pat_regex_cls.calls == 1
        assert _rendered_line_widths(console, p_regex_cls) == [6]
        assert pat_regex_cls.calls == 2

    orig_regex_highlights = list(RegexHighlighter.highlights)
    try:
        assert isinstance(RegexHighlighter.highlights, list)
        with monkeypatch.context() as mp:
            mp.setattr(Pretty, "_build_pretty_text", _spy_build_pretty_text)
            recorded_builds.clear()
            RegexHighlighter.highlights.append(r"(?P<custom_regex_mut>1)")
            p_regex_mut = Pretty([1, 2], highlighter=ReprHighlighter())
            assert Measurement.get(
                console, console.options, p_regex_mut
            ) == Measurement(6, 6)
            assert len(recorded_builds) == 1
            assert recorded_builds[0][0] is True
    finally:
        assert isinstance(RegexHighlighter.highlights, list)
        RegexHighlighter.highlights[:] = orig_regex_highlights

    # 5. Monkeypatching Text.highlight_regex (post-import).
    def _typed_highlight_regex(
        self: Text,
        re_highlight: str | object,
        style: object = None,
        *,
        style_prefix: str = "",
    ) -> int:
        if len(self.plain) == 3:
            self.append("123456789012")
        return 0

    with monkeypatch.context() as mp:
        mp.setattr(Text, "highlight_regex", _typed_highlight_regex)
        p_patched = Pretty(123, highlighter=ReprHighlighter())
        # "123" (3) + "123456789012" (12) = 15 cells.
        assert Measurement.get(console, console.options, p_patched) == Measurement(
            15, 15
        )
        assert _rendered_line_widths(console, p_patched) == [15]

    # Instance base_style override triggers highlighting during measure.
    class _SideEffectBaseStyle:
        def __init__(self) -> None:
            self.calls = 0

        def __str__(self) -> str:
            self.calls += 1
            return "repr."

    hl_bs = ReprHighlighter()
    side_bs = _SideEffectBaseStyle()
    setattr(hl_bs, "base_style", side_bs)
    p_bs = Pretty([1, 2], highlighter=hl_bs)
    assert Measurement.get(console, console.options, p_bs) == Measurement(6, 6)
    assert side_bs.calls > 0

    # 6. Pre-import monkeypatch of Text.highlight_regex verified in a fresh interpreter.
    import os
    import rich
    import rich.pretty as pretty_module

    rich_root = os.path.dirname(os.path.dirname(os.path.abspath(rich.__file__)))
    expected_pretty_file = os.path.normcase(os.path.abspath(pretty_module.__file__))

    pre_import_text_script = """
import functools
import os
import sys

sys.path.insert(0, sys.argv[1])
from rich.console import Console
from rich.highlighter import ReprHighlighter
from rich.measure import Measurement
from rich.text import Text

orig_hr = Text.highlight_regex

@functools.wraps(orig_hr)
def wrapped_hr(self, re_highlight, style=None, *, style_prefix=""):
    if len(self.plain) == 3:
        self.append("123456789012")
    return orig_hr(self, re_highlight, style, style_prefix=style_prefix)

Text.highlight_regex = wrapped_hr

import rich.pretty as pretty_mod
from rich.pretty import Pretty

assert os.path.normcase(os.path.abspath(pretty_mod.__file__)) == sys.argv[2], pretty_mod.__file__
c = Console(width=80, force_terminal=False)
p = Pretty(123, highlighter=ReprHighlighter())
assert c.measure(p) == Measurement(15, 15), c.measure(p)
"""
    proc = subprocess.run(
        [sys.executable, "-c", pre_import_text_script, rich_root, expected_pretty_file],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_check_tokens_length_positive_start_length_with_leading_zwj_and_modifiers() -> (
    None
):
    """Positive start_length represents visible prefix cells that leading ZWJ can join onto."""
    # Direct Node.check_length with leading ZWJ emoji.
    zwj_node = Node(value_repr="\u200d🔥")
    assert zwj_node.check_length(0, 2) is True
    assert zwj_node.check_length(0, 1) is False
    for start_length in (1, 4, 8):
        assert zwj_node.check_length(start_length, start_length) is True
        assert zwj_node.check_length(start_length, start_length - 1) is False

    token_cases: list[list[str]] = [
        ["\u200d🔥"],
        ["\u200d", "🔥"],
        ["\u0301", "\u200d🔥"],
        ["\x1b[31m", "\u200d🔥", "\x1b[0m"],
        ["\ufe0f"],
        ["\U0001f3fd"],
        ["\u200d\u2640\ufe0f"],
        ["\t\u200d🔥"],
        ["\u200d\u200d🔥"],
        ["\x1b]8;;https://example.com\x1b\\", "\u200d🔥", "\x1b]8;;\x1b\\"],
        ["\n\u200d🔥"],
        ["\r\u200d🔥"],
    ]
    for start_length in (0, 4, 8):
        for tab_size in (0, 4, 8):
            for tokens in token_cases:
                expected = _reference_tokens_width(
                    tokens, start_length=start_length, tab_size=tab_size
                )
                assert (
                    _check_tokens_length(
                        tokens, start_length, expected, tab_size=tab_size
                    )
                    is True
                ), f"failed fit for tokens={tokens!r} start={start_length} tab={tab_size} exp={expected}"
                assert (
                    _check_tokens_length(
                        tokens, start_length, expected - 1, tab_size=tab_size
                    )
                    is False
                ), f"failed overflow for tokens={tokens!r} start={start_length} tab={tab_size} exp={expected}"


def test_tab_followed_by_zwj_width_in_check_tokens_measure_and_pretty() -> None:
    """TAB + ZWJ expands consistently in _measure_plain_line_width, _check_tokens_length, and Pretty."""
    # Direct _measure_plain_line_width & _measure_plain_width exactness vs Text.expand_tabs.
    line_cases: list[tuple[str, int, int, int]] = [
        ("a\t\u200d🔥", 0, 8, 8),
        ("a\t\u200d🔥", 0, 4, 4),
        ("a\t\u200d🔥", 0, 0, 1),
        ("[a\t\u200d🔥]", 0, 8, 9),
        ("\t\u200d🔥", 0, 8, 8),
        ("a\t\u0301\u200d🔥", 0, 8, 8),
        ("a\t\u200d\u200d🔥", 0, 8, 10),
        ("a\t\u200d\t\u200d🔥", 0, 8, 16),
        ("\u200d🔥", 4, 8, 4),
        ("\u0301\u200d🔥", 4, 8, 4),
        ("\u200d🔥", 0, 8, 2),
        ("a\t\u200d🔥", 4, 8, 8),
    ]
    for line, start_length, tab_size, expected in line_cases:
        expanded = Text(" " * start_length + line)
        expanded.expand_tabs(tab_size)
        assert cell_len(expanded.plain) == expected
        assert _measure_plain_line_width(line, start_length, tab_size) == expected

    assert _measure_plain_width("[a\t\u200d🔥]", tab_size=8) == 9
    assert _measure_plain_width("a\t\u200d🔥", tab_size=8) == 8

    # pretty_repr([TabZWJ()], max_width=9) stays single-line (no +2 tab-ZWJ bloat).
    tab_zwj = _RawRepr("a\t\u200d🔥")
    assert "\n" not in pretty_repr([tab_zwj], max_width=9)
    assert "\n" in pretty_repr([tab_zwj], max_width=8)
    assert "\n" not in pretty_repr([tab_zwj], max_width=10)

    # Pretty.__rich_measure__ matches Console.render_lines & Panel.fit never truncates 🔥.
    for tab_size in (8, 4, 0):
        console = _make_console(width=60, tab_size=tab_size)
        for hl in (ReprHighlighter(), NullHighlighter()):
            for obj in (tab_zwj, [tab_zwj]):
                pretty = Pretty(obj, highlighter=hl)
                measured = Measurement.get(console, console.options, pretty)
                rendered_widths = _rendered_line_widths(console, pretty)
                assert measured == Measurement(
                    max(rendered_widths), max(rendered_widths)
                )
                panel = Panel.fit(pretty, box=_make_square_box())
                panel_lines = _render_plain_lines(console, panel)
                assert "🔥" in panel_lines[1]
                assert _rendered_line_widths(console, panel) == [
                    measured.maximum + 4,
                    measured.maximum + 4,
                    measured.maximum + 4,
                ]


def test_fuzz_check_tokens_length_and_measure_plain_line_width_no_cr() -> None:
    """3,600-case randomized no-CR fuzz verifying _check_tokens_length and _measure_plain_line_width."""
    rng = random.Random(20261129)
    atoms = (
        "a",
        "1",
        " ",
        "中",
        "🔥",
        "👨",
        "👩",
        "\u200d",
        "\ufe0f",
        "\U0001f3fd",
        "\u261d",
        "\u2764",
        "\U0001f575",
        "\u2640",
        "\u0301",
        "\x00",
        "\x07",
        "\t",
        "\x1b[31m",
        "\x1b[0m",
        "\x1b]8;;https://e\x1b\\",
        "\x1b]8;;\x1b\\",
    )
    mismatches = 0
    total_cases = 0
    for _ in range(400):
        num_tokens = rng.randint(1, 8)
        tokens = [
            "".join(rng.choice(atoms) for _ in range(rng.randint(1, 3)))
            for _ in range(num_tokens)
        ]
        # Occasionally include a newline to verify line resets too.
        if rng.random() < 0.15:
            tokens.insert(rng.randint(0, len(tokens)), "\n")
        full = "".join(tokens)
        decoded_lines = [Text.from_ansi(part).plain for part in full.split("\n")]

        for start_length in (0, 4, 8):
            for tab_size in (0, 4, 8):
                total_cases += 1
                expected = _reference_tokens_width(
                    tokens, start_length=start_length, tab_size=tab_size
                )
                if not _check_tokens_length(
                    tokens, start_length, expected, tab_size=tab_size
                ) or _check_tokens_length(
                    tokens, start_length, expected - 1, tab_size=tab_size
                ):
                    mismatches += 1
                # Also verify _measure_plain_line_width on the first line.
                first_plain = decoded_lines[0]
                first_expected = cell_len(
                    _expand_tabs_exact(start_length, first_plain, tab_size)
                )
                if (
                    _measure_plain_line_width(first_plain, start_length, tab_size)
                    != first_expected
                ):
                    mismatches += 1

    assert total_cases == 3600
    assert mismatches == 0


def test_measure_text_rendered_width_ignores_zero_length_inverted_and_oob_spans() -> (
    None
):
    """Zero-length, inverted, and out-of-bounds spans must not split graphemes in measurement."""
    console = _make_console(width=60)
    couple = "👨\u200d👩"
    couple_len = len(couple)

    class _AppendSpanHighlighter(Highlighter):
        def __init__(self, span: Span) -> None:
            self._span = span

        def highlight(self, text: Text) -> None:
            text.spans.append(self._span)

    # Spans that Text.divide drops (zero-length, inverted, or entirely out-of-bounds)
    # must leave rendered width at 2, matching Console.render_lines.
    noop_spans: list[Span] = [
        Span(1, 1, "red"),
        Span(2, 1, "red"),
        Span(-2, 0, "red"),
        Span(couple_len, couple_len + 5, "red"),
        Span(couple_len + 2, couple_len + 5, "red"),
        Span(-5, -2, "red"),
        Span(-5, couple_len + 5, "red"),
    ]
    for span in noop_spans:
        text = Text(couple)
        text.spans.append(span)
        assert _measure_text_rendered_width(text, tab_size=8) == 2

        pretty = Pretty(_RawRepr(couple), highlighter=_AppendSpanHighlighter(span))
        assert Measurement.get(console, console.options, pretty) == Measurement(2, 2)
        assert _rendered_line_widths(console, pretty) == [2]

    # Partially out-of-bounds spans that clamp to a non-empty split boundary still
    # match rendered width 4.
    splitting_spans: list[Span] = [
        Span(-5, 1, "red"),
        Span(1, couple_len + 5, "red"),
    ]
    for span in splitting_spans:
        text = Text(couple)
        text.spans.append(span)
        assert _measure_text_rendered_width(text, tab_size=8) == 4

        pretty = Pretty(_RawRepr(couple), highlighter=_AppendSpanHighlighter(span))
        assert Measurement.get(console, console.options, pretty) == Measurement(4, 4)
        assert _rendered_line_widths(console, pretty) == [4]


def test_pretty_measure_empty_repr_fallback_with_tab_and_grapheme_modifier() -> None:
    """Empty __repr__ fallback containing TAB + grapheme modifier matches rendered width."""
    for class_name in ("A\t\u200d🔥", "\u261d\t\U0001f3fd"):
        empty_cls = type(class_name, (), {"__repr__": lambda self: ""})
        obj = empty_cls()
        for tab_size in (8, 4, 0):
            console = _make_console(width=120, tab_size=tab_size)
            pretty = Pretty(obj)
            measured = Measurement.get(console, console.options, pretty)
            rendered_widths = _rendered_line_widths(console, pretty)
            assert measured == Measurement(max(rendered_widths), max(rendered_widths))
