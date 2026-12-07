"""Regression tests for Console.render and Console.render_lines ASCII fast-path invariants."""

from __future__ import annotations

import io
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from types import FrameType
from typing import Any, Callable, Iterable, Literal, Sequence

import pytest

from rich import _windows, console as rich_console, jupyter as rich_jupyter
from rich._log_render import LogRender, _file_link_uri
from rich._unicode_data._versions import VERSIONS
from rich._windows import WindowsConsoleFeatures
from rich.cells import cell_len, split_graphemes
from rich.color import Color, ColorParseError, ColorType
from rich.color_triplet import ColorTriplet
from rich.columns import Columns
from rich.console import (
    Console,
    ConsoleDimensions,
    ConsoleOptions,
    ConsoleRenderable,
    HighlighterType,
    JustifyMethod,
    OverflowMethod,
    RenderHook,
    RenderResult,
    detect_legacy_windows,
)
from rich.control import Control
from rich.errors import MissingStyle, StyleSyntaxError
from rich.highlighter import Highlighter, NullHighlighter
from rich.measure import Measurement
from rich.padding import Padding
from rich.panel import Panel
from rich.rule import Rule
from rich.screen import Screen
from rich.segment import ControlCode, ControlType, Segment, Segments
from rich.style import Style, StyleType
from rich.table import Table
from rich.terminal_theme import DEFAULT_TERMINAL_THEME, MONOKAI
from rich.text import Span, Text
from rich.theme import Theme
from rich.tree import Tree


def _make_console(
    width: int = 12,
    *,
    highlight: bool = False,
    markup: bool = True,
    emoji: bool = True,
) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=highlight,
        markup=markup,
        emoji=emoji,
        _environ={},
    )


def test_str_subclasses_with_rich_protocols_not_bypassed() -> None:
    """str subclasses overriding __rich__ or __rich_console__ bypass the raw-str fast path."""

    class _RichStr(str):
        def __rich__(self) -> Text:
            return Text(f"RICH<{str(self)}>", style="bold yellow")

    class _RichConsoleStr(str):
        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            yield Segment(f"RC<{str(self)}>", Style(color="magenta"))

    console = _make_console(width=16)
    opts = console.options.update(
        width=16, height=None, justify="left", overflow="fold"
    )

    rich_str = _RichStr("hello")
    rendered_rich = list(console.render(rich_str, opts))
    assert "".join(seg.text for seg in rendered_rich).strip() == "RICH<hello>"
    lines_rich = console.render_lines(rich_str, opts, pad=False)
    assert "".join(seg.text for seg in lines_rich[0]).strip() == "RICH<hello>"

    rc_str = _RichConsoleStr("hello")
    rendered_rc = list(console.render(rc_str, opts))
    assert rendered_rc == [Segment("RC<hello>", Style(color="magenta"))]
    lines_rc = console.render_lines(rc_str, opts, pad=False)
    assert lines_rc == [[Segment("RC<hello>", Style(color="magenta"))]]


def test_console_subclass_render_methods_honored() -> None:
    """Console subclasses overriding render or render_str are never bypassed."""

    class _SubRenderConsole(Console):
        def render(
            self, renderable: Any, options: ConsoleOptions | None = None
        ) -> Iterable[Segment]:
            yield Segment("<<")
            yield from super().render(renderable, options)
            yield Segment(">>")

    class _SubRenderStrConsole(Console):
        def render_str(self, text: str, **kwargs: Any) -> Text:
            return Text(f"SUB<{text}>", style="green")

    sub_render = _SubRenderConsole(
        file=io.StringIO(),
        width=16,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        _environ={},
    )
    opts_sr = sub_render.options.update(width=16, height=None, justify="default")
    lines_sr = sub_render.render_lines("hello", opts_sr, pad=False)
    assert ["".join(seg.text for seg in line) for line in lines_sr] == [
        "<<hello",
        ">>",
    ]

    sub_rstr = _SubRenderStrConsole(
        file=io.StringIO(),
        width=16,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        _environ={},
    )
    opts_srs = sub_rstr.options.update(width=16, height=None, justify="left")
    assert (
        "".join(seg.text for seg in sub_rstr.render("hello", opts_srs)).strip()
        == "SUB<hello>"
    )
    lines_srs = sub_rstr.render_lines("hello", opts_srs, pad=False)
    assert "".join(seg.text for seg in lines_srs[0]).strip() == "SUB<hello>"


def test_render_lines_null_style_vs_none_and_padding_segments() -> None:
    """render_lines distinguishes style=Style.null() from style=None on padding segments."""
    console = _make_console(width=10)
    opts = console.options.update(
        width=8, height=None, justify="default", overflow="fold"
    )

    none_nopad = console.render_lines("hi", opts, style=None, pad=False)
    assert none_nopad == [[Segment("hi", None)]]
    assert none_nopad[0][0].style is None

    none_pad = console.render_lines("hi", opts, style=None, pad=True)
    assert none_pad == [[Segment("hi", None), Segment("      ", None)]]
    assert none_pad[0][0].style is None
    assert none_pad[0][1].style is None

    null_nopad = console.render_lines("hi", opts, style=Style.null(), pad=False)
    assert null_nopad == [[Segment("hi", None)]]
    assert null_nopad[0][0].style is None

    null_pad = console.render_lines("hi", opts, style=Style.null(), pad=True)
    assert null_pad == [[Segment("hi", None), Segment("      ", Style.null())]]
    assert null_pad[0][0].style is None
    assert null_pad[0][1].style is not None
    assert null_pad[0][1].style == Style.null()


def test_render_lines_linked_style_yields_distinct_osc8_link_ids() -> None:
    """Consecutive render_lines calls with a linked Style produce distinct OSC-8 _link_id values."""
    console = _make_console(width=12)
    opts = console.options.update(
        width=10, height=None, justify="left", overflow="fold"
    )
    linked = Style(color="cyan", link="https://example.com")

    line1 = console.render_lines("row-1", opts, style=linked, pad=True)[0]
    line2 = console.render_lines("row-2", opts, style=linked, pad=True)[0]
    line3 = console.render_lines("row-3", opts, style=linked, pad=True)[0]

    styles = [line1[0].style, line2[0].style, line3[0].style]
    assert all(sty is not None and sty.link == "https://example.com" for sty in styles)
    link_ids = [sty._link_id for sty in styles if sty is not None]
    assert all(link_ids)
    assert len(set(link_ids)) == 3


def test_render_lines_height_and_new_lines_invariants() -> None:
    """height=0 returns [], height=3 pads to 3 lines, and new_lines=True appends unstyled newlines."""
    console = _make_console(width=10)
    red = Style(color="red")

    opts_h0 = console.options.update(width=6, height=0, justify="left", overflow="fold")
    assert (
        console.render_lines("hi", opts_h0, style=red, pad=True, new_lines=True) == []
    )

    opts_h3 = console.options.update(width=6, height=3, justify="left", overflow="fold")
    lines = console.render_lines("hi", opts_h3, style=red, pad=True, new_lines=True)
    assert len(lines) == 3
    assert lines[0] == [Segment("hi    ", red), Segment("\n")]
    assert lines[1] == [Segment("      ", red), Segment("\n")]
    assert lines[2] == [Segment("      ", red), Segment("\n")]
    assert all(line[-1].style is None for line in lines)


@pytest.mark.parametrize(
    "sample,justify,overflow,expected",
    [
        # overflow="ignore" skips justification padding and rstrip()
        ("hi  ", "default", "ignore", "hi  "),
        ("hi  ", "left", "ignore", "hi  "),
        ("hi  ", "center", "ignore", "hi  "),
        ("hi  ", "right", "ignore", "hi  "),
        ("hi  ", "full", "ignore", "hi  "),
        ("", "left", "ignore", ""),
        ("", "right", "ignore", ""),
        # Normal justification with trailing spaces & empty strings
        ("hi  ", "default", "fold", "hi  "),
        ("hi  ", "left", "fold", "hi      "),
        ("hi  ", "center", "fold", "   hi   "),
        ("hi  ", "right", "fold", "      hi"),
        ("hi  ", "full", "fold", "hi  "),
        ("", "default", "fold", ""),
        ("", "left", "fold", "        "),
        ("", "center", "fold", "        "),
        ("", "right", "fold", "        "),
        ("", "full", "fold", ""),
    ],
)
def test_render_lines_justify_and_overflow_ignore_spacing(
    sample: str,
    justify: JustifyMethod,
    overflow: OverflowMethod,
    expected: str,
) -> None:
    """render_lines honors overflow='ignore' and matches exact justification spacing on ASCII strings."""
    console = _make_console(width=8)
    opts = console.options.update(
        width=8, height=None, justify=justify, overflow=overflow
    )
    lines = console.render_lines(sample, opts, pad=False, new_lines=False)
    assert len(lines) == 1
    assert "".join(seg.text for seg in lines[0]) == expected


@pytest.mark.parametrize(
    "sample",
    [
        "Key: value",
        ":smile:",
        "[bold]hi[/bold]",
        "count=42 ok=True",
    ],
)
@pytest.mark.parametrize("highlight", [False, True])
def test_render_and_render_lines_match_render_str_for_colons_markup_and_highlight(
    sample: str, highlight: bool
) -> None:
    """1-colon text, 2-colon emoji, markup, and highlight=True/False match full render_str output."""
    console = _make_console(width=20, highlight=highlight, markup=True, emoji=True)
    opts = console.options.update(
        width=20, height=None, justify="left", overflow="fold", highlight=highlight
    )
    rendered_text = console.render_str(sample, highlight=highlight)

    assert list(console.render(sample, opts)) == list(
        console.render(rendered_text, opts)
    )
    assert console.render_lines(sample, opts, pad=True) == console.render_lines(
        rendered_text, opts, pad=True
    )


def test_console_fast_path_rejects_ansi_escape_sequences() -> None:
    """Console plain-line fast path strictly rejects ANSI escape sequences and preserves cell padding."""
    console = _make_console(width=20, highlight=False, markup=False)
    sample = "\x1b[31mhi\x1b[0m"
    opts = console.options.update(
        width=20, height=None, justify="left", overflow="fold"
    )

    assert console._try_render_plain_line(sample, opts) is None
    rendered_text = console.render_str(sample, markup=False, highlight=False)
    assert list(console.render(sample, opts)) == list(
        console.render(rendered_text, opts)
    )
    lines = console.render_lines(sample, opts, pad=True)
    assert lines == console.render_lines(rendered_text, opts, pad=True)
    assert cell_len("".join(seg.text for seg in lines[0])) == 20


def test_console_fast_path_rejects_tab_characters() -> None:
    """Console plain-line fast path strictly rejects tab characters so tabs expand to tab stops."""
    console = _make_console(width=12, highlight=False)
    sample = "a\tb"
    opts = console.options.update(
        width=12, height=None, justify="left", overflow="fold"
    )

    assert console._try_render_plain_line(sample, opts) is None
    rendered_text = console.render_str(sample, highlight=False)
    assert list(console.render(sample, opts)) == list(
        console.render(rendered_text, opts)
    )
    lines = console.render_lines(sample, opts, pad=True)
    assert lines == console.render_lines(rendered_text, opts, pad=True)
    joined = "".join(seg.text for seg in lines[0])
    assert "\t" not in joined
    assert joined == "a       b   "


@pytest.mark.parametrize(
    "sample,expected_cell_len,expect_fast_path",
    [
        ("a\u200bb", 2, True),  # ZWSP (non-ASCII plain line)
        ("a\u200db", 1, True),  # ZWJ (non-ASCII plain line)
        ("e\u0301", 1, True),  # combining acute (non-ASCII plain line)
        ("a\x00b", 2, False),  # NUL (non-printable ASCII rejected)
    ],
)
def test_console_fast_path_handles_zero_width_combining_and_nul_chars(
    sample: str, expected_cell_len: int, expect_fast_path: bool
) -> None:
    """Console plain-line fast path pads zero-width/combining non-ASCII by cell_len and rejects NUL."""
    console = _make_console(width=10, highlight=False)
    opts = console.options.update(
        width=10, height=None, justify="left", overflow="fold"
    )

    expected_padded = sample + " " * (10 - expected_cell_len)
    if expect_fast_path:
        assert console._try_render_plain_line(sample, opts) == (expected_padded, 10)
    else:
        assert console._try_render_plain_line(sample, opts) is None
    rendered_text = console.render_str(sample, highlight=False)
    assert list(console.render(sample, opts)) == list(
        console.render(rendered_text, opts)
    )
    lines = console.render_lines(sample, opts, pad=True)
    assert lines == console.render_lines(rendered_text, opts, pad=True)
    joined = "".join(seg.text for seg in lines[0])
    assert cell_len(joined) == 10
    assert joined == expected_padded


def test_console_fast_path_rejects_markup_and_highlighted_strings() -> None:
    """Console plain-line fast path rejects markup strings and highlight=True strings while accepting plain ASCII."""
    # Positive control confirming the fast-path gate is active for plain fitting ASCII
    plain_console = _make_console(width=10, highlight=False, markup=True)
    plain_opts = plain_console.options.update(
        width=10, height=None, justify="left", overflow="fold"
    )
    assert plain_console._try_render_plain_line("hello", plain_opts) == (
        "hello     ",
        10,
    )

    # Markup string must be rejected by fast path and parsed into bold red style
    markup_sample = "[bold red]hello[/]"
    assert plain_console._try_render_plain_line(markup_sample, plain_opts) is None
    expected_markup = plain_console.render_str(markup_sample, highlight=False)
    assert list(plain_console.render(markup_sample, plain_opts)) == list(
        plain_console.render(expected_markup, plain_opts)
    )
    markup_lines = plain_console.render_lines(markup_sample, plain_opts, pad=True)
    assert markup_lines == plain_console.render_lines(
        expected_markup, plain_opts, pad=True
    )
    assert "[" not in "".join(seg.text for seg in markup_lines[0])
    assert markup_lines[0][0].style == Style(color="red", bold=True)

    # Highlighted string must be rejected by fast path and styled by ReprHighlighter
    hl_console = _make_console(width=12, highlight=True, markup=False)
    hl_opts = hl_console.options.update(
        width=12, height=None, justify="left", overflow="fold", highlight=True
    )
    hl_sample = "value=42"
    assert hl_console._try_render_plain_line(hl_sample, hl_opts) is None
    expected_hl = hl_console.render_str(hl_sample, markup=False, highlight=True)
    assert list(hl_console.render(hl_sample, hl_opts)) == list(
        hl_console.render(expected_hl, hl_opts)
    )
    hl_lines = hl_console.render_lines(hl_sample, hl_opts, pad=True)
    assert hl_lines == hl_console.render_lines(expected_hl, hl_opts, pad=True)
    assert any(seg.style for seg in hl_lines[0])


@pytest.mark.parametrize(
    "overflow,expected_lines",
    [
        ("fold", ["abcde", "fghij"]),
        ("crop", ["abcde"]),
        ("ellipsis", ["abcd…"]),
    ],
)
def test_console_fast_path_rejects_overflowing_strings(
    overflow: OverflowMethod, expected_lines: list[str]
) -> None:
    """Console plain-line fast path strictly rejects strings with cell_len(s) > max_width."""
    console = _make_console(width=5, highlight=False)
    sample = "abcdefghij"
    opts = console.options.update(
        width=5, height=None, justify="left", overflow=overflow
    )

    assert console._try_render_plain_line(sample, opts) is None
    rendered_text = console.render_str(sample, highlight=False)
    assert list(console.render(sample, opts)) == list(
        console.render(rendered_text, opts)
    )
    lines = console.render_lines(sample, opts, pad=False)
    assert lines == console.render_lines(rendered_text, opts, pad=False)
    assert ["".join(seg.text for seg in line) for line in lines] == expected_lines


_CLEAR_CONTROL: list[ControlCode] = [(ControlType.CLEAR,)]
_CONTROL_PAYLOADS: tuple[Sequence[ControlCode], ...] = ([], (), _CLEAR_CONTROL)


class _FalsyStyle(Style):
    """Style subclass evaluating falsy to exercise Console._render_buffer fallback branches."""

    def __bool__(self) -> bool:
        return False


@pytest.mark.parametrize(
    "color_system",
    [None, "truecolor"],
)
@pytest.mark.parametrize(
    "style_kind",
    ["none", "null_style", "falsy_subclass"],
)
@pytest.mark.parametrize("control", _CONTROL_PAYLOADS)
def test_render_buffer_control_suppression_all_branches(
    color_system: Literal["auto", "standard", "256", "truecolor", "windows"] | None,
    style_kind: str,
    control: Sequence[ControlCode],
) -> None:
    """Console._render_buffer treats [], (), and non-empty controls identically across all 6 branches."""
    style: Style | None
    if style_kind == "none":
        style = None
    elif style_kind == "null_style":
        style = Style.null()
    else:
        style = _FalsyStyle()

    ctrl_seg = Segment("\x1b[2J", style, control)
    text_seg = Segment("hello", style, None)

    # Non-terminal: all control segments are suppressed; control=None text is emitted
    non_term = Console(
        file=io.StringIO(),
        width=20,
        force_terminal=False,
        legacy_windows=False,
        color_system=color_system,
        _environ={},
    )
    assert non_term.is_terminal is False
    assert non_term._render_buffer([ctrl_seg]) == ""
    assert non_term._render_buffer([ctrl_seg, text_seg, ctrl_seg]) == "hello"

    # Terminal: both control segments and text segments emit their text
    term = Console(
        file=io.StringIO(),
        width=20,
        force_terminal=True,
        legacy_windows=False,
        color_system=color_system,
        _environ={},
    )
    assert term.is_terminal is True
    assert term._render_buffer([ctrl_seg]) == "\x1b[2J"
    assert term._render_buffer([ctrl_seg, text_seg]) == "\x1b[2Jhello"


@pytest.mark.parametrize("control", _CONTROL_PAYLOADS)
def test_render_buffer_no_color_and_styled_control_parity(
    control: Sequence[ControlCode],
) -> None:
    """no_color=True and styled controls keep exact parity across [], (), and non-empty controls."""
    red = Style(color="red")
    red_bold = Style(color="red", bold=True)
    ctrl_null = Segment("CTRL", Style.null(), control)
    oracle_null = Segment("CTRL", Style.null(), _CLEAR_CONTROL)
    ctrl_red = Segment("CTRL", red, control)
    oracle_red = Segment("CTRL", red, _CLEAR_CONTROL)
    ctrl_red_bold = Segment("CTRL", red_bold, control)
    oracle_red_bold = Segment("CTRL", red_bold, _CLEAR_CONTROL)

    # With no_color=True and color_system="truecolor", remove_color streams through Segment.remove_color:
    # - On non-terminals, ALL control segments (null, red, red+bold) are suppressed to "ok".
    no_color_non_term = Console(
        file=io.StringIO(),
        width=20,
        force_terminal=False,
        legacy_windows=False,
        color_system="truecolor",
        no_color=True,
        _environ={},
    )
    assert no_color_non_term._render_buffer([ctrl_null, Segment("ok")]) == "ok"
    assert no_color_non_term._render_buffer(
        [ctrl_null, Segment("ok")]
    ) == no_color_non_term._render_buffer([oracle_null, Segment("ok")])
    assert no_color_non_term._render_buffer([ctrl_red, Segment("ok")]) == "ok"
    assert no_color_non_term._render_buffer(
        [ctrl_red, Segment("ok")]
    ) == no_color_non_term._render_buffer([oracle_red, Segment("ok")])
    assert no_color_non_term._render_buffer([ctrl_red_bold, Segment("ok")]) == "ok"
    assert no_color_non_term._render_buffer(
        [ctrl_red_bold, Segment("ok")]
    ) == no_color_non_term._render_buffer([oracle_red_bold, Segment("ok")])

    # On terminals with no_color=True, remove_color strips color while preserving bold & control parity
    no_color_term = Console(
        file=io.StringIO(),
        width=20,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        no_color=True,
        _environ={},
    )
    assert no_color_term._render_buffer([ctrl_null, Segment("ok")]) == "CTRLok"
    assert no_color_term._render_buffer([ctrl_red, Segment("ok")]) == "CTRLok"
    assert (
        no_color_term._render_buffer([ctrl_red_bold, Segment("ok")])
        == "\x1b[1mCTRL\x1b[0mok"
    )
    assert no_color_term._render_buffer(
        [ctrl_red_bold, Segment("ok")]
    ) == no_color_term._render_buffer([oracle_red_bold, Segment("ok")])

    # Without no_color, non-null styled controls are suppressed on non-terminals across all control kinds
    color_systems: tuple[
        Literal["auto", "standard", "256", "truecolor", "windows"] | None, ...
    ] = (None, "truecolor")
    for cs in color_systems:
        con = Console(
            file=io.StringIO(),
            width=20,
            force_terminal=False,
            legacy_windows=False,
            color_system=cs,
            _environ={},
        )
        assert con._render_buffer([ctrl_red]) == ""
        assert con._render_buffer([ctrl_red]) == con._render_buffer([oracle_red])


@pytest.mark.parametrize("control", _CONTROL_PAYLOADS)
def test_export_text_excludes_all_control_segments(
    control: Sequence[ControlCode],
) -> None:
    """Console.export_text(styles=False) omits [], (), and non-empty controls while keeping control=None."""
    red = Style(color="red")
    console = Console(
        file=io.StringIO(),
        width=20,
        force_terminal=True,
        color_system="truecolor",
        record=True,
        _environ={},
    )
    console._record_buffer.extend(
        [
            Segment("CTRL_LEAD", None, control),
            Segment("hello", None, None),
            Segment("CTRL_MID", red, control),
            Segment(" world", red, None),
            Segment("CTRL_END", None, control),
        ]
    )

    assert console.export_text(styles=False, clear=False) == "hello world"
    styled_export = console.export_text(styles=True, clear=True)
    assert (
        styled_export
        == "CTRL_LEADhello\x1b[31mCTRL_MID\x1b[0m\x1b[31m world\x1b[0mCTRL_END"
    )

    # Positive control: control=None segments with the same text ARE included in plain export_text
    console._record_buffer.extend(
        [Segment("CTRL_LEAD", None, None), Segment("hello", None, None)]
    )
    assert console.export_text(styles=False, clear=True) == "CTRL_LEADhello"


@pytest.mark.parametrize("inline_styles", [False, True])
@pytest.mark.parametrize("control", _CONTROL_PAYLOADS)
def test_export_html_excludes_all_control_segments_including_leading_controls(
    inline_styles: bool, control: Sequence[ControlCode]
) -> None:
    """Console.export_html strips empty and non-empty controls even when adjacent to unstyled text."""
    red = Style(color="red")

    def _export(segs: list[Segment]) -> str:
        con = Console(
            file=io.StringIO(),
            width=20,
            force_terminal=True,
            color_system="truecolor",
            record=True,
            _environ={},
        )
        con._record_buffer.extend(segs)
        return con.export_html(inline_styles=inline_styles)

    baseline = _export([Segment("hello"), Segment("world", red)])
    with_controls = _export(
        [
            Segment("\x1b[2J", None, control),
            Segment("hello"),
            Segment("CTRL_MID", None, control),
            Segment("world", red),
            Segment("CTRL_END", red, control),
        ]
    )
    assert with_controls == baseline
    assert "\x1b[2J" not in with_controls
    assert "CTRL_MID" not in with_controls
    assert "CTRL_END" not in with_controls
    assert "hello" in with_controls
    assert "world" in with_controls

    # Positive control: control=None segments appear in HTML
    with_plain = _export([Segment("CTRL_MID", None, None), Segment("hello")])
    assert "CTRL_MID" in with_plain


@pytest.mark.parametrize("control", _CONTROL_PAYLOADS)
def test_export_svg_excludes_all_control_segments(
    control: Sequence[ControlCode],
) -> None:
    """Console.export_svg omits [], (), and non-empty controls identically to no-control baseline."""
    red = Style(color="red")

    def _export(segs: list[Segment]) -> str:
        con = Console(
            file=io.StringIO(),
            width=20,
            force_terminal=True,
            color_system="truecolor",
            record=True,
            _environ={},
        )
        con._record_buffer.extend(segs)
        return con.export_svg(title="Test", unique_id="test-id")

    baseline = _export([Segment("hello"), Segment("world", red)])
    with_controls = _export(
        [
            Segment("CTRL_LEAD", None, control),
            Segment("hello"),
            Segment("CTRL_MID\nLINE", None, control),
            Segment("world", red),
            Segment("CTRL_END", red, control),
        ]
    )
    assert with_controls == baseline
    assert "CTRL_LEAD" not in with_controls
    assert "CTRL_MID" not in with_controls
    assert "CTRL_END" not in with_controls
    assert "hello" in with_controls
    assert "world" in with_controls

    # Positive control: control=None segments appear in SVG
    with_plain = _export([Segment("CTRL_LEAD", None, None), Segment("hello")])
    assert "CTRL_LEAD" in with_plain


def test_console_control_end_to_end_exports() -> None:
    """Public Console.control() + print() exports strip empty/non-empty controls and match baseline."""

    def _make_recording_console() -> Console:
        return Console(
            file=io.StringIO(),
            width=20,
            force_terminal=True,
            color_system="truecolor",
            record=True,
            _environ={},
        )

    baseline = _make_recording_console()
    baseline.print("hello")

    with_controls = _make_recording_console()
    with_controls.control(Control.clear(), Control.move(0, 0), Control())
    with_controls.print("hello")

    assert with_controls.export_text(styles=False, clear=False) == baseline.export_text(
        styles=False, clear=False
    )
    assert with_controls.export_html(
        inline_styles=False, clear=False
    ) == baseline.export_html(inline_styles=False, clear=False)
    assert with_controls.export_html(
        inline_styles=True, clear=False
    ) == baseline.export_html(inline_styles=True, clear=False)
    # unique_id=None hashes filtered segments via adler32; empty Control.move(0, 0) must not alter it
    assert with_controls.export_svg(
        title="Test", unique_id=None, clear=True
    ) == baseline.export_svg(title="Test", unique_id=None, clear=True)


@pytest.mark.parametrize("control", _CONTROL_PAYLOADS)
def test_console_print_styled_control_segments_end_to_end(
    control: Sequence[ControlCode],
) -> None:
    """Console.print(Segments(...), style=...) strips style from all controls so non-terminals suppress them."""
    stream = Segments([Segment("CTRL", None, control), Segment("hello")])

    non_term_buf = io.StringIO()
    non_term = Console(
        file=non_term_buf,
        width=20,
        force_terminal=False,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    non_term.print(stream, style="red", end="")
    assert non_term_buf.getvalue() == "hello"

    term_buf = io.StringIO()
    term = Console(
        file=term_buf,
        width=20,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )
    term.print(stream, style="red", end="")
    assert term_buf.getvalue() == "CTRL\x1b[31mhello\x1b[0m"


_AUDIT_6A_CONTROL_PAYLOADS: tuple[Sequence[ControlCode], ...] = (
    (),
    ((ControlType.HIDE_CURSOR,),),
    [(ControlType.BELL,)],
)


@pytest.mark.parametrize("color_system", [None, "truecolor"])
@pytest.mark.parametrize("style_kind", ["bold", "red_link", "meta_only"])
@pytest.mark.parametrize("control", _AUDIT_6A_CONTROL_PAYLOADS)
def test_render_buffer_suppresses_styled_control_segments_on_non_terminal(
    color_system: Literal["auto", "standard", "256", "truecolor", "windows"] | None,
    style_kind: str,
    control: Sequence[ControlCode],
) -> None:
    """Console._render_buffer never emits styled control segments on non-terminals."""
    style: Style
    if style_kind == "bold":
        style = Style(bold=True)
    elif style_kind == "red_link":
        style = Style(color="red", link="https://example.com")
    else:
        style = Style(meta={"a": 1})

    ctrl_text = "\x1b[?25l"
    ctrl_seg = Segment(ctrl_text, style, control)
    visible_seg = Segment("visible", style, None)

    # Non-terminal: styled control segment MUST emit "" (never leak text, ANSI, or OSC-8)
    non_term = Console(
        file=io.StringIO(),
        width=40,
        force_terminal=False,
        legacy_windows=False,
        color_system=color_system,
        _environ={},
    )
    assert non_term.is_terminal is False
    assert non_term._render_buffer([ctrl_seg]) == ""

    # Mixed buffer on non-terminal: only the non-control visible segment renders
    expected_visible = non_term._render_buffer([visible_seg])
    mixed_non_term = non_term._render_buffer([ctrl_seg, visible_seg, ctrl_seg])
    assert mixed_non_term == expected_visible
    assert ctrl_text not in mixed_non_term

    # Also verify end-to-end via Console.print(Segments(...)) on non-terminal
    print_buf = io.StringIO()
    non_term_print = Console(
        file=print_buf,
        width=40,
        force_terminal=False,
        legacy_windows=False,
        color_system=color_system,
        _environ={},
    )
    non_term_print.print(Segments([ctrl_seg, visible_seg]), end="")
    assert print_buf.getvalue() == expected_visible
    assert ctrl_text not in print_buf.getvalue()

    # Terminal: control segment IS emitted with its styled representation
    term = Console(
        file=io.StringIO(),
        width=40,
        force_terminal=True,
        legacy_windows=False,
        color_system=color_system,
        _environ={},
    )
    assert term.is_terminal is True
    term_ctrl_rendered = term._render_buffer([ctrl_seg])
    expected_term_ctrl = style.render(
        ctrl_text,
        color_system=term._color_system,
        legacy_windows=False,
    )
    assert term_ctrl_rendered == expected_term_ctrl
    assert term._render_buffer([ctrl_seg, visible_seg]) == (
        expected_term_ctrl
        + style.render("visible", color_system=term._color_system, legacy_windows=False)
    )


@pytest.mark.parametrize(
    "color_system", [None, "windows", "standard", "256", "truecolor"]
)
@pytest.mark.parametrize("legacy_windows", [False, True])
@pytest.mark.parametrize("no_color", [False, True])
def test_render_buffer_legacy_windows_meta_falsy_and_capture_edge_cases(
    color_system: Literal["auto", "standard", "256", "truecolor", "windows"] | None,
    legacy_windows: bool,
    no_color: bool,
) -> None:
    """Console._render_buffer matches Style.render across legacy_windows, no_color, meta/link/null styles, empty text, and capture()."""
    falsy = _FalsyStyle()
    meta_style = Style(meta={"a": 1})
    link_style = Style(color="red", link="https://example.com")
    link_only_style = Style(link="https://example.com/plain")
    not_bold_style = Style(bold=False)
    bold_style = Style(bold=True)

    styles: tuple[Style | None, ...] = (
        None,
        Style.null(),
        bold_style,
        not_bold_style,
        meta_style,
        link_style,
        link_only_style,
        falsy,
    )
    controls: tuple[Sequence[ControlCode], ...] = (
        (),
        ((ControlType.HIDE_CURSOR,),),
        [(ControlType.BELL,)],
    )

    non_term = Console(
        file=io.StringIO(),
        width=40,
        force_terminal=False,
        legacy_windows=legacy_windows,
        color_system=color_system,
        no_color=no_color,
        _environ={},
    )
    term = Console(
        file=io.StringIO(),
        width=40,
        force_terminal=True,
        legacy_windows=legacy_windows,
        color_system=color_system,
        no_color=no_color,
        _environ={},
    )

    for style in styles:
        for control in controls:
            ctrl_seg = Segment("SECRET", style, control)
            empty_ctrl_seg = Segment("", style, control)
            assert non_term._render_buffer([ctrl_seg, empty_ctrl_seg]) == ""

        # Non-control segments render identically on terminal and non-terminal (respecting legacy_windows/no_color)
        visible_seg = Segment("ok", style, None)
        empty_visible_seg = Segment("", style, None)
        expected_non_term = non_term._render_buffer([visible_seg, empty_visible_seg])
        expected_term = term._render_buffer([visible_seg, empty_visible_seg])
        assert re.sub(r"id=\d+", "id=N", expected_non_term) == re.sub(
            r"id=\d+", "id=N", expected_term
        )
        assert "ok" in expected_non_term
        if style is not None:
            ref_style = (
                style.without_color
                if (no_color and term._color_system and style)
                else style
            )
            ref_rendered = ref_style.render(
                "ok",
                color_system=term._color_system,
                legacy_windows=legacy_windows,
            )
            assert re.sub(r"id=\d+", "id=N", expected_term) == re.sub(
                r"id=\d+", "id=N", ref_rendered
            )
        if style in (link_style, link_only_style) and legacy_windows:
            assert "\x1b]8;" not in expected_non_term
        if style in (meta_style, not_bold_style):
            assert expected_non_term == "ok"

        # Generator input (single-pass iterator) works identically on both paths
        gen_rendered = non_term._render_buffer(
            s for s in (Segment("SECRET", style, ()), visible_seg, empty_visible_seg)
        )
        assert re.sub(r"id=\d+", "id=N", gen_rendered) == re.sub(
            r"id=\d+", "id=N", expected_non_term
        )

    # Console.capture() on non-terminal routes through _render_buffer and suppresses styled controls
    with non_term.capture() as capture:
        non_term.print(
            Segments(
                [
                    Segment("\x1b[?25l", link_style, ((ControlType.HIDE_CURSOR,),)),
                    Segment("SECRET", bold_style, ()),
                    Segment("visible", meta_style, None),
                ]
            ),
            end="",
        )
    assert capture.get() == "visible"


# ---------------------------------------------------------------------------
# Audit Bug #11: Console._try_render_plain_line NullHighlighter / Console guards
# ---------------------------------------------------------------------------


def _make_hl_console(
    highlighter: HighlighterType | None,
    *,
    width: int = 20,
    highlight: bool = True,
    markup: bool = True,
    emoji: bool = True,
) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=highlight,
        markup=markup,
        emoji=emoji,
        highlighter=highlighter,
        _environ={},
    )


def _stylize_bold_red(text: Text) -> None:
    text.stylize("bold red")


def test_unmodified_null_highlighter_still_takes_ascii_fast_path() -> None:
    """Unmodified NullHighlighter, highlighter=None, and highlight=False still use _try_render_plain_line with 0 render_str calls."""
    fast_path_code = Console._try_render_plain_line.__code__
    render_str_code = Console.render_str.__code__

    def _run_and_count(
        con: Console, opts: ConsoleOptions
    ) -> tuple[int, int, list[Segment], list[list[Segment]]]:
        fast_calls = 0
        render_str_calls = 0

        def _profiler(frame: FrameType, event: str, arg: object) -> None:
            nonlocal fast_calls, render_str_calls
            if event == "call":
                code = frame.f_code
                if code is fast_path_code:
                    fast_calls += 1
                elif code is render_str_code:
                    render_str_calls += 1

        sys.setprofile(_profiler)
        try:
            rendered = list(con.render("hello", opts))
            lines = con.render_lines("hello", opts, pad=False)
        finally:
            sys.setprofile(None)
        return fast_calls, render_str_calls, rendered, lines

    # 1. Unmodified NullHighlighter() with highlight=True
    nh = NullHighlighter()
    con_nh = _make_hl_console(nh, width=20, highlight=True)
    opts_nh = con_nh.options.update(width=20, height=None, highlight=True)
    assert con_nh._try_render_plain_line("hello", opts_nh) == ("hello", 5)
    fast_n, rstr_n, rendered, lines = _run_and_count(con_nh, opts_nh)
    assert fast_n == 2
    assert rstr_n == 0
    assert rendered == [Segment("hello"), Segment("\n")]
    assert lines == [[Segment("hello", None)]]

    # 2. Console(highlighter=None) and explicit console.highlighter = None
    con_none = _make_hl_console(None, width=20, highlight=True)
    opts_none = con_none.options.update(width=20, height=None, highlight=True)
    fast_n, rstr_n, _, _ = _run_and_count(con_none, opts_none)
    assert fast_n == 2
    assert rstr_n == 0

    con_explicit_none = _make_hl_console(None, width=20, highlight=True)
    setattr(con_explicit_none, "highlighter", None)
    opts_enone = con_explicit_none.options.update(width=20, height=None, highlight=True)
    fast_n, rstr_n, _, _ = _run_and_count(con_explicit_none, opts_enone)
    assert fast_n == 2
    assert rstr_n == 0

    # 3. highlight=False still takes fast path (0 render_str calls) even with a custom highlighter
    class _MutatingHighlighter(Highlighter):
        def highlight(self, text: Text) -> None:
            text.append("!")

    con_no_hl = _make_hl_console(_MutatingHighlighter(), width=20, highlight=False)
    opts_no_hl = con_no_hl.options.update(width=20, height=None, highlight=False)
    assert con_no_hl._try_render_plain_line("hello", opts_no_hl) == ("hello", 5)
    fast_n, rstr_n, rendered, lines = _run_and_count(con_no_hl, opts_no_hl)
    assert fast_n == 2
    assert rstr_n == 0
    assert rendered == [Segment("hello"), Segment("\n")]
    assert lines == [[Segment("hello", None)]]


def test_null_highlighter_subclasses_bypass_fast_path() -> None:
    """NullHighlighter subclasses and slotted custom callables bypass the fast path cleanly."""
    bold_red = Style.parse("bold red")

    class _SubHighlight(NullHighlighter):
        def highlight(self, text: Text) -> None:
            text.stylize("bold red")
            text.append("!")

    class _SubCall(NullHighlighter):
        def __call__(self, text: str | Text) -> Text:
            res = text.copy() if isinstance(text, Text) else Text(text)
            res.stylize("bold red")
            res.append(" [SUB]")
            return res

    class _SubGetAttribute(NullHighlighter):
        def __getattribute__(self, name: str) -> object:
            if name == "highlight":
                return _stylize_bold_red
            return object.__getattribute__(self, name)

    class _SlottedHighlighter:
        __slots__ = ()

        def __call__(self, text: str | Text) -> Text:
            res = text.copy() if isinstance(text, Text) else Text(text)
            res.append("!")
            return res

    cases: list[tuple[HighlighterType, list[Segment], list[list[Segment]]]] = [
        (
            _SubHighlight(),
            [Segment("hi", bold_red), Segment("!", Style.null()), Segment("\n")],
            [[Segment("hi", bold_red), Segment("!", Style.null())]],
        ),
        (
            _SubCall(),
            [Segment("hi", bold_red), Segment(" [SUB]", Style.null()), Segment("\n")],
            [[Segment("hi", bold_red), Segment(" [SUB]", Style.null())]],
        ),
        (
            _SubGetAttribute(),
            [Segment("hi", bold_red), Segment("\n")],
            [[Segment("hi", bold_red)]],
        ),
        (
            _SlottedHighlighter(),
            [Segment("hi!"), Segment("\n")],
            [[Segment("hi!", None)]],
        ),
    ]

    for sub_hl, expected_render, expected_lines in cases:
        con = _make_hl_console(sub_hl, width=20, highlight=True)
        opts = con.options.update(width=20, height=None, highlight=True)
        assert con._try_render_plain_line("hi", opts) is None
        assert list(con.render("hi", opts)) == expected_render
        assert con.render_lines("hi", opts, pad=False) == expected_lines


_SVG_TEXT_RE = re.compile(
    r'<text[^>]* x="([0-9.]+)" y="([0-9.]+)" textLength="([0-9.]+)"[^>]*>(.*?)</text>',
    re.DOTALL,
)
_SVG_RECT_RE = re.compile(
    r'<rect fill="[^"]+" x="([0-9.]+)" y="([0-9.]+)" width="([0-9.]+)" height="([0-9.]+)"'
)


def _make_record_console(width: int = 20) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        record=True,
        _environ={},
    )


def test_export_svg_cjk_panel_text_length_matches_cell_width_and_background_rect() -> (
    None
):
    """CJK Panel title/body <text textLength> matches cell_len * char_width and background <rect>."""
    char_width = 12.2  # default char_height=20 * font_aspect_ratio=0.61
    console = _make_record_console(width=20)
    console.print(Panel("你好世界", title="中文标题", style="white on blue"))
    svg = console.export_svg(unique_id="cjk-panel")

    text_tags = _SVG_TEXT_RE.findall(svg)
    rect_tags = _SVG_RECT_RE.findall(svg)

    title_hits = [
        (float(x), float(tl), content)
        for x, _y, tl, content in text_tags
        if "中文标题" in content
    ]
    assert len(title_hits) == 1
    title_x, title_tl, title_content = title_hits[0]
    title_plain = title_content.replace("&#160;", " ")
    assert title_tl == pytest.approx(cell_len(title_plain) * char_width)

    body_hits = [
        (float(x), float(tl), content)
        for x, _y, tl, content in text_tags
        if "你好世界" in content
    ]
    assert len(body_hits) == 1
    body_x, body_tl, body_content = body_hits[0]
    body_plain = body_content.replace("&#160;", " ")
    assert body_tl == pytest.approx(cell_len(body_plain) * char_width)
    # Matching background rect at the exact same x has identical pixel width.
    assert any(
        float(rx) == pytest.approx(body_x) and float(rw) == pytest.approx(body_tl)
        for rx, _ry, rw, _rh in rect_tags
    )
    # Body right border starts cleanly at body_x + body_tl (or after padding), never overlapped.
    assert title_x + title_tl <= 20 * char_width + 1e-6


def test_export_svg_fullwidth_punct_zwj_keycap_flag_and_combining_text_length() -> None:
    """Multi-codepoint emojis, fullwidth punctuation, and combining marks never squash or overflow."""
    char_width = 12.2

    # 1. Right-justified ZWJ emoji must stay inside terminal_width (not pushed off-screen!).
    con_zwj = _make_record_console(width=20)
    con_zwj.print("👨‍👩‍👧‍👦", justify="right")
    svg_zwj = con_zwj.export_svg(unique_id="zwj-right")
    zwj_hits = [
        (float(x), float(tl), content)
        for x, _y, tl, content in _SVG_TEXT_RE.findall(svg_zwj)
        if "👨‍👩‍👧‍👦" in content
    ]
    assert len(zwj_hits) == 1
    zwj_x, zwj_tl, zwj_content = zwj_hits[0]
    zwj_plain = zwj_content.replace("&#160;", " ")
    assert zwj_tl == pytest.approx(cell_len(zwj_plain) * char_width)
    assert zwj_x + zwj_tl == pytest.approx(20 * char_width)

    # 2. Table with CJK, full-width punctuation, ZWJ, keycaps, RI flags, and combining marks.
    con_tbl = _make_record_console(width=60)
    table = Table(title="状态看板：中文🚀")
    table.add_column("模块")
    table.add_column("详情")
    table.add_row("支付", "你好，世界！1️⃣2️⃣3️⃣ 🏳️‍🌈 🇨🇳 Cafe\u0301")
    table.add_row("值班", "👨‍👩‍👧‍👦 hi 👍🏿")
    con_tbl.print(table)
    svg_tbl = con_tbl.export_svg(unique_id="cjk-table")

    for _x, _y, tl, content in _SVG_TEXT_RE.findall(svg_tbl):
        plain = content.replace("&#160;", " ")
        if plain == "\n":
            assert float(tl) == pytest.approx(char_width)
        else:
            assert float(tl) == pytest.approx(cell_len(plain) * char_width)


def test_export_svg_zero_width_non_newline_and_unicode_version_consistency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-width non-newline segments emit textLength=0 and export_svg honors UNICODE_VERSION."""
    char_width = 12.2

    con_zw = _make_record_console(width=10)
    con_zw._record_buffer.extend([Segment("\u200b"), Segment("A"), Segment("\n")])
    svg_zw = con_zw.export_svg(unique_id="zero-width")
    hits = _SVG_TEXT_RE.findall(svg_zw)
    zw_entries = [float(tl) for _x, _y, tl, content in hits if content == "\u200b"]
    nl_entries = [float(tl) for _x, _y, tl, content in hits if content == "\n"]
    assert zw_entries == [pytest.approx(0.0)]
    assert nl_entries == [pytest.approx(char_width)]

    for version in (VERSIONS[0], "8.0.0", "9.0.0", VERSIONS[-1]):
        monkeypatch.setenv("UNICODE_VERSION", version)
        con_v = _make_record_console(width=12)
        con_v.print("🚀❤‍🔥中文", style="on green")
        svg_v = con_v.export_svg(unique_id=f"u-{version}")
        expected_cells = cell_len("🚀❤‍🔥中文", unicode_version=version)
        sample_hits = [
            (float(x), float(tl))
            for x, _y, tl, content in _SVG_TEXT_RE.findall(svg_v)
            if "🚀❤‍🔥中文" in content
        ]
        assert len(sample_hits) == 1
        assert sample_hits[0][1] == pytest.approx(expected_cells * char_width)


class _EncodedStringIO(io.StringIO):
    """StringIO subclass exposing a configurable encoding for Console tests."""

    def __init__(self, encoding: str) -> None:
        super().__init__()
        self._encoding = encoding

    @property
    def encoding(self) -> str:
        return self._encoding

    @encoding.setter
    def encoding(self, value: str) -> None:
        self._encoding = value


@pytest.mark.parametrize(
    "encoding,expected_ascii_only",
    [
        ("cp65001", False),
        ("CP65001", False),
        ("Cp65001", False),
        ("utf-8", False),
        ("UTF-8", False),
        ("utf-16", False),
        ("gbk", True),
        ("GBK", True),
        ("cp936", True),
        ("CP936", True),
        ("cp1252", True),
        ("ascii", True),
        ("cp650010", True),
        ("", True),
    ],
)
def test_console_options_ascii_only_windows_cp65001_and_legacy_codepages(
    encoding: str, expected_ascii_only: bool
) -> None:
    """ConsoleOptions.ascii_only treats cp65001 (case-insensitively) as UTF-8 while keeping legacy codepages ASCII-only."""
    options = ConsoleOptions(
        size=ConsoleDimensions(80, 25),
        legacy_windows=False,
        min_width=1,
        max_width=80,
        is_terminal=True,
        encoding=encoding,
        max_height=25,
    )
    assert options.ascii_only is expected_ascii_only


@pytest.mark.parametrize("encoding", ["cp65001", "CP65001", "utf-8"])
def test_cp65001_console_renders_unicode_borders_for_cjk_panel_and_table(
    encoding: str,
) -> None:
    """Console on Windows cp65001 keeps Unicode box borders intact for Chinese Panel and Table."""
    stream = _EncodedStringIO(encoding)
    console = Console(
        file=stream,
        width=30,
        height=20,
        force_terminal=True,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    assert console.options.ascii_only is False

    console.print(Panel("你好世界", title="中文", expand=False))
    panel_out = stream.getvalue()
    assert "╭" in panel_out
    assert "─" in panel_out
    assert "╮" in panel_out
    assert "╰" in panel_out
    assert "╯" in panel_out
    assert "你好世界" in panel_out
    assert "+--" not in panel_out

    table_stream = _EncodedStringIO(encoding)
    table_console = Console(
        file=table_stream,
        width=30,
        height=20,
        force_terminal=True,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    table = Table(title="状态")
    table.add_column("模块")
    table.add_column("结果")
    table.add_row("支付", "正常")
    table_console.print(table)
    table_out = table_stream.getvalue()
    assert "┏" in table_out
    assert "━" in table_out
    assert "┓" in table_out
    assert "支付" in table_out
    assert "+--" not in table_out


@pytest.mark.parametrize("encoding", ["gbk", "cp936", "cp1252", "ascii"])
def test_non_utf_codepages_remain_ascii_only_for_panel_and_table(
    encoding: str,
) -> None:
    """Non-UTF codepages (gbk/cp936/cp1252/ascii) remain ascii_only=True and substitute ASCII borders."""
    stream = _EncodedStringIO(encoding)
    console = Console(
        file=stream,
        width=30,
        height=20,
        force_terminal=True,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    assert console.options.ascii_only is True

    console.print(Panel("hello", expand=False))
    panel_out = stream.getvalue()
    assert panel_out.isascii()
    assert "hello" in panel_out
    assert "╭" not in panel_out

    table_stream = _EncodedStringIO(encoding)
    table_console = Console(
        file=table_stream,
        width=30,
        height=20,
        force_terminal=True,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    table = Table()
    table.add_column("Name")
    table.add_row("ok")
    table_console.print(table)
    table_out = table_stream.getvalue()
    assert table_out.isascii()
    assert "Name" in table_out and "ok" in table_out
    assert "┏" not in table_out


def test_legacy_windows_size_does_not_double_subtract_width() -> None:
    """Console.size does not subtract legacy_windows twice when both width and height are known."""
    # COLUMNS + LINES: __init__ already subtracts legacy_windows from COLUMNS once (80 -> 79)
    env_both = Console(
        file=io.StringIO(),
        _environ={"COLUMNS": "80", "LINES": "25"},
        legacy_windows=True,
    )
    assert env_both.size == ConsoleDimensions(79, 25)
    assert env_both.width == 79
    assert env_both.height == 25

    # COLUMNS alone: must match COLUMNS + LINES (79)
    env_cols_only = Console(
        file=io.StringIO(),
        _environ={"COLUMNS": "80"},
        legacy_windows=True,
    )
    assert env_cols_only.width == 79

    # Explicit width + height: must preserve exact requested width (80), matching width alone
    explicit_both = Console(
        file=io.StringIO(),
        width=80,
        height=25,
        legacy_windows=True,
        _environ={},
    )
    assert explicit_both.size == ConsoleDimensions(80, 25)
    assert explicit_both.width == 80
    assert explicit_both.height == 25

    explicit_width_only = Console(
        file=io.StringIO(),
        width=80,
        legacy_windows=True,
        _environ={},
    )
    assert explicit_width_only.width == 80

    # Explicit width/height take precedence over COLUMNS/LINES without subtracting legacy_windows
    explicit_override = Console(
        file=io.StringIO(),
        width=80,
        height=25,
        legacy_windows=True,
        _environ={"COLUMNS": "120", "LINES": "40"},
    )
    assert explicit_override.size == ConsoleDimensions(80, 25)

    # Size and width setters preserve assigned dimensions on legacy_windows=True
    explicit_both.size = (50, 20)
    assert explicit_both.size == ConsoleDimensions(50, 20)
    explicit_both.width = 40
    assert explicit_both.size == ConsoleDimensions(40, 20)

    # width=1, height=1 with legacy_windows=True must NOT collapse to width=0 and drop output
    tiny_buf = io.StringIO()
    tiny_console = Console(
        file=tiny_buf,
        width=1,
        height=1,
        legacy_windows=True,
        force_terminal=False,
        color_system=None,
        _environ={},
    )
    assert tiny_console.size == ConsoleDimensions(1, 1)
    assert tiny_console.width == 1
    tiny_console.print("A")
    assert tiny_buf.getvalue() == "A\n"

    # Control: legacy_windows=False does not subtract from COLUMNS or explicit width
    modern_env = Console(
        file=io.StringIO(),
        _environ={"COLUMNS": "80", "LINES": "25"},
        legacy_windows=False,
    )
    assert modern_env.size == ConsoleDimensions(80, 25)
    modern_explicit = Console(
        file=io.StringIO(),
        width=80,
        height=25,
        legacy_windows=False,
        _environ={},
    )
    assert modern_explicit.size == ConsoleDimensions(80, 25)


# ---------------------------------------------------------------------------
# Cross-platform Windows-mocked Console stream handle & color system tests
# ---------------------------------------------------------------------------


class _FdTtyStream(io.StringIO):
    """StringIO exposing configurable fileno(), isatty(), and encoding."""

    def __init__(self, fd: int, *, tty: bool = True, encoding: str = "utf-8") -> None:
        super().__init__()
        self._fd = fd
        self._tty = tty
        self._encoding = encoding

    def fileno(self) -> int:
        return self._fd

    def isatty(self) -> bool:
        return self._tty

    @property
    def encoding(self) -> str:
        return self._encoding

    @encoding.setter
    def encoding(self, value: str) -> None:
        self._encoding = value


def test_windows_mocked_per_stream_probing_stderr_vs_redirected_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redirected stdout does not force legacy_windows onto VT stderr, StringIO, or disk fds."""
    probed: list[int] = []
    info_map: dict[int, tuple[WindowsConsoleFeatures, bool]] = {
        -11: (WindowsConsoleFeatures(vt=False, truecolor=False), False),  # piped stdout
        -12: (WindowsConsoleFeatures(vt=True, truecolor=True), True),  # VT stderr
    }

    def fake_console_info(std_handle: int = -11) -> tuple[WindowsConsoleFeatures, bool]:
        probed.append(std_handle)
        return info_map[std_handle]

    monkeypatch.setattr(rich_console, "WINDOWS", True)
    monkeypatch.setattr(_windows, "_get_windows_console_info", fake_console_info)
    monkeypatch.setattr(_windows, "_windows_supports_truecolor", lambda: True)

    stderr_tty = _FdTtyStream(2, tty=True)
    monkeypatch.setattr(sys, "stdout", _FdTtyStream(1, tty=False))
    monkeypatch.setattr(sys, "stderr", stderr_tty)

    # 1. Console(stderr=True) probes -12 -> modern VT truecolor, ROUNDED panels preserved.
    err_console = Console(stderr=True, width=28, _environ={})
    assert err_console.legacy_windows is False
    assert err_console.color_system == "truecolor"
    assert probed == [-12, -12]
    err_console.print(Panel("你好", expand=False))
    assert "╭" in stderr_tty.getvalue()
    assert "┌" not in stderr_tty.getvalue()

    # 2. Console(stderr=True) when stderr is a legacy console (-12 -> vt=False, is_console=True).
    info_map[-12] = (WindowsConsoleFeatures(vt=False, truecolor=False), True)
    legacy_err = Console(stderr=True, _environ={})
    assert legacy_err.legacy_windows is True
    assert legacy_err.color_system == "windows"

    # 3. Real legacy stdout (-11 -> is_console=True, vt=False) does not taint StringIO,
    #    non-std fd=3, or Jupyter consoles.
    info_map[-11] = (WindowsConsoleFeatures(vt=False, truecolor=False), True)
    assert Console(file=io.StringIO(), _environ={}).legacy_windows is False
    assert Console(file=_FdTtyStream(3, tty=False), _environ={}).legacy_windows is False
    jupyter_con = Console(
        file=_FdTtyStream(1, tty=True), force_jupyter=True, _environ={}
    )
    assert jupyter_con.legacy_windows is False
    assert jupyter_con.color_system == "truecolor"

    # Explicit legacy_windows=True on StringIO preserves ColorSystem.WINDOWS.
    explicit_legacy = Console(
        file=io.StringIO(),
        legacy_windows=True,
        force_terminal=True,
        _environ={},
    )
    assert explicit_legacy.legacy_windows is True
    assert explicit_legacy.color_system == "windows"

    # Positive control: fd=1 stdout on legacy console IS detected as legacy_windows=True.
    legacy_out = Console(file=_FdTtyStream(1, tty=True), _environ={})
    assert legacy_out.legacy_windows is True
    assert legacy_out.color_system == "windows"


@pytest.mark.parametrize(
    "environ,supports_truecolor,expected_color_system",
    [
        ({"FORCE_COLOR": "1", "TERM": "xterm-256color"}, True, "256"),
        ({"FORCE_COLOR": "1", "TERM": "xterm-16color"}, True, "standard"),
        ({"FORCE_COLOR": "1", "TERM": "xterm-kitty"}, True, "256"),
        (
            {"FORCE_COLOR": "1", "TERM": "xterm-16color", "COLORTERM": "truecolor"},
            False,
            "truecolor",
        ),
        (
            {"FORCE_COLOR": "1", "TERM": "xterm-256color", "COLORTERM": "24bit"},
            False,
            "truecolor",
        ),
        ({"FORCE_COLOR": "1"}, True, "truecolor"),
        ({"FORCE_COLOR": "1"}, False, "256"),
    ],
)
def test_windows_mocked_pipe_force_color_system_detection(
    monkeypatch: pytest.MonkeyPatch,
    environ: dict[str, str],
    supports_truecolor: bool,
    expected_color_system: str,
) -> None:
    """Windows pipe with FORCE_COLOR=1 respects COLORTERM, TERM, and Windows truecolor support."""
    monkeypatch.setattr(rich_console, "WINDOWS", True)
    monkeypatch.setattr(
        _windows,
        "_get_windows_console_info",
        lambda std_handle=-11: (
            WindowsConsoleFeatures(vt=False, truecolor=False),
            False,
        ),
    )
    monkeypatch.setattr(
        _windows, "_windows_supports_truecolor", lambda: supports_truecolor
    )

    pipe_stdout = _FdTtyStream(1, tty=False)
    console = Console(file=pipe_stdout, _environ=environ)
    assert console.is_terminal is True
    assert console.color_system == expected_color_system
    # Writing styled Chinese text to a piped stdout emits ANSI escapes, not Win32 console calls.
    console.print("[bold red]你好[/]", end="")
    assert "\x1b[" in pipe_stdout.getvalue()
    assert "你好" in pipe_stdout.getvalue()

    # Also verify real VT console honors windows_console_features.truecolor directly.
    monkeypatch.setattr(
        _windows,
        "_get_windows_console_info",
        lambda std_handle=-11: (
            WindowsConsoleFeatures(vt=True, truecolor=supports_truecolor),
            True,
        ),
    )
    vt_console = Console(file=_FdTtyStream(1, tty=True), _environ={})
    assert vt_console.legacy_windows is False
    assert vt_console.color_system == ("truecolor" if supports_truecolor else "256")


def test_detect_legacy_windows_cross_platform_mocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """detect_legacy_windows returns False off Windows and probes live VT state on Windows."""
    monkeypatch.setattr(rich_console, "WINDOWS", False)
    assert detect_legacy_windows() is False

    monkeypatch.setattr(rich_console, "WINDOWS", True)
    monkeypatch.setattr(
        _windows,
        "_get_windows_console_info",
        lambda std_handle=-11: (
            WindowsConsoleFeatures(vt=False, truecolor=False),
            False,
        ),
    )
    assert detect_legacy_windows() is True

    monkeypatch.setattr(
        _windows,
        "_get_windows_console_info",
        lambda std_handle=-11: (
            WindowsConsoleFeatures(vt=False, truecolor=False),
            True,
        ),
    )
    assert detect_legacy_windows() is True

    monkeypatch.setattr(
        _windows,
        "_get_windows_console_info",
        lambda std_handle=-11: (WindowsConsoleFeatures(vt=True, truecolor=True), True),
    )
    assert detect_legacy_windows() is False


def test_windows_mocked_merged_stderr_to_stdout_uses_actual_fd_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When sys.stderr = sys.stdout, Console probes fd 1 (STDOUT), not redirected fd 2."""
    probed: list[int] = []
    info_map: dict[int, tuple[WindowsConsoleFeatures, bool]] = {
        -11: (WindowsConsoleFeatures(vt=True, truecolor=True), True),  # VT stdout
        -12: (WindowsConsoleFeatures(vt=False, truecolor=False), False),  # 2>err.log
    }

    def fake_console_info(std_handle: int = -11) -> tuple[WindowsConsoleFeatures, bool]:
        probed.append(std_handle)
        return info_map[std_handle]

    monkeypatch.setattr(rich_console, "WINDOWS", True)
    monkeypatch.setattr(_windows, "_get_windows_console_info", fake_console_info)
    monkeypatch.setattr(_windows, "_windows_supports_truecolor", lambda: True)

    merged_stdout = _FdTtyStream(1, tty=True)
    monkeypatch.setattr(sys, "stdout", merged_stdout)
    monkeypatch.setattr(sys, "stderr", merged_stdout)

    # 1. VT stdout + redirected stderr: probes -11, preserves legacy_windows=False & truecolor.
    vt_console = Console(_environ={})
    assert vt_console.legacy_windows is False
    assert vt_console.color_system == "truecolor"
    assert probed == [-11, -11]

    # 2. Legacy conhost stdout + redirected stderr: probes -11, keeps ColorSystem.WINDOWS
    #    instead of emitting raw ANSI garbage from redirected err.log (-12).
    probed.clear()
    info_map[-11] = (WindowsConsoleFeatures(vt=False, truecolor=False), True)
    legacy_console = Console(_environ={})
    assert legacy_console.legacy_windows is True
    assert legacy_console.color_system == "windows"
    assert probed == [-11, -11]

    # 3. Captured streams with no fileno where sys.stderr is sys.stdout disambiguate via self.stderr.
    probed.clear()
    captured = io.StringIO()
    monkeypatch.setattr(sys, "stdout", captured)
    monkeypatch.setattr(sys, "stderr", captured)
    Console(stderr=False, _environ={})
    assert probed[-1] == -11
    Console(stderr=True, _environ={})
    assert probed[-1] == -12


@pytest.mark.parametrize(
    "environ",
    [
        {"FORCE_COLOR": "1"},
        {"FORCE_COLOR": "1", "COLUMNS": "100"},
        {"TTY_COMPATIBLE": "1"},
        {"TERM": "xterm-256color"},
        {"TERM": "xterm-256color", "COLORTERM": "truecolor"},
    ],
)
def test_windows_modern_piped_stream_avoids_split_brain_legacy_windows(
    monkeypatch: pytest.MonkeyPatch,
    environ: dict[str, str],
) -> None:
    """Windows pipes with FORCE_COLOR / TTY_COMPATIBLE / modern TERM set legacy_windows=False, keeping width, ROUNDED boxes, and OSC-8 links."""
    monkeypatch.setattr(rich_console, "WINDOWS", True)
    monkeypatch.setattr(
        _windows,
        "_get_windows_console_info",
        lambda std_handle=-11: (
            WindowsConsoleFeatures(vt=False, truecolor=False),
            False,
        ),
    )
    monkeypatch.setattr(_windows, "_windows_supports_truecolor", lambda: True)

    pipe_stdout = _FdTtyStream(1, tty=False)
    console = Console(file=pipe_stdout, _environ=environ)
    assert console.legacy_windows is False
    expected_width = int(environ["COLUMNS"]) if "COLUMNS" in environ else 80
    assert console.width == expected_width

    if console.is_terminal:
        console.print(
            Panel("[link=https://example.com]你好🚀[/link]", expand=False),
        )
        rendered = pipe_stdout.getvalue()
        assert "╭" in rendered
        assert "┌" not in rendered
        assert "\x1b]8;" in rendered
        assert "https://example.com" in rendered
        assert "你好🚀" in rendered


def test_windows_pythonw_null_file_does_not_probe_std_handle_or_set_legacy_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When sys.stdout/sys.stderr are None (pythonw.exe -> NULL_FILE), Console does not probe STDOUT or enable legacy_windows."""
    probed: list[int] = []

    def fake_info(std_handle: int = -11) -> tuple[WindowsConsoleFeatures, bool]:
        probed.append(std_handle)
        return (WindowsConsoleFeatures(vt=False, truecolor=False), False)

    monkeypatch.setattr(rich_console, "WINDOWS", True)
    monkeypatch.setattr(_windows, "_get_windows_console_info", fake_info)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    console = Console(record=True, _environ={"COLUMNS": "80"})
    assert console.legacy_windows is False
    assert console.width == 80
    assert probed == []

    console.print(Panel("你好世界", expand=False))
    exported = console.export_text(styles=False)
    assert "╭" in exported
    assert "┌" not in exported
    assert "你好世界" in exported


def test_windows_dumb_or_plain_pipe_preserves_upstream_legacy_windows_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plain or dumb-TERM non-console Windows streams keep legacy_windows=True (matching upstream Tree win32 contract), while real legacy conhost keeps legacy_windows=True even with FORCE_COLOR=1."""
    monkeypatch.setattr(rich_console, "WINDOWS", True)
    monkeypatch.setattr(
        _windows,
        "_get_windows_console_info",
        lambda std_handle=-11: (
            WindowsConsoleFeatures(vt=False, truecolor=False),
            False,
        ),
    )

    for env in ({}, {"TERM": "dumb"}, {"FORCE_COLOR": "1", "TERM": "dumb"}):
        c = Console(
            file=_FdTtyStream(1, tty=False), width=20, force_terminal=True, _environ=env
        )
        assert c.legacy_windows is True

    # Real legacy conhost (is_console=True, vt=False) stays legacy_windows=True even with FORCE_COLOR=1.
    monkeypatch.setattr(
        _windows,
        "_get_windows_console_info",
        lambda std_handle=-11: (
            WindowsConsoleFeatures(vt=False, truecolor=False),
            True,
        ),
    )
    conhost = Console(
        file=_FdTtyStream(1, tty=True),
        _environ={"FORCE_COLOR": "1", "TERM": "xterm-256color"},
    )
    assert conhost.legacy_windows is True
    assert conhost.color_system == "windows"


# ---------------------------------------------------------------------------
# Non-ASCII plain-line fast-path activation & exhaustive differential tests
# ---------------------------------------------------------------------------


class _ForcedSlowConsole(Console):
    """Exact Console subclass that bypasses ``type(self) is Console`` fast paths."""


def _make_slow_console(
    width: int = 12,
    *,
    highlight: bool = False,
    markup: bool = True,
    emoji: bool = True,
) -> _ForcedSlowConsole:
    return _ForcedSlowConsole(
        file=io.StringIO(),
        width=width,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=highlight,
        markup=markup,
        emoji=emoji,
        _environ={},
    )


_PLAIN_LINE_EDGE_SAMPLES: tuple[str, ...] = (
    "",
    "   ",
    "中文",
    "中文  ",
    "中文\u3000",
    "\u3000\u3000",
    "👨‍👩‍👧‍👦",
    "👨‍👩‍👧‍👦  ",
    "\u200d🚀",
    "\u200b\u200d🚀",
    "\u0301\u200d🚀",
    "\x1b\u200d🚀",
    "\u200b",
    "\u2028",
    "中文\u2028",
    "中文\x85",
    "\x1b[31mhi\x1b[0m",
    "\x1b[31m中\x1b[0m",
    "中文\x00",
    "a\x00b",
    "中文\x07",
    "中文\x08",
    "中文\t测试",
    "中文\n测试",
    "中文\x0b测试",
    "中文\x0c测试",
    "中文\r测试",
    "中文\x1f测试",
    "👍🏽",
    "🇨🇳",
    "1\ufe0f\u20e3",
    "cafe\u0301",
    "🚀\u200d",
    "a:b",
    "中文:测试",
    "a:b:c",
    "中文:smile:",
    "[bold]中[/]",
)


def test_non_ascii_plain_line_fast_path_activates_without_render_str() -> None:
    """Fitting non-ASCII plain lines use _try_render_plain_line with zero render_str calls."""
    fast_path_code = Console._try_render_plain_line.__code__
    render_str_code = Console.render_str.__code__
    console = _make_console(width=12, highlight=False, markup=True, emoji=True)

    fitting_samples = (
        "中文",
        "中文  ",
        "中文\u3000",
        "東京 🇯🇵",
        "👨‍👩‍👧‍👦",
        "👍🏽",
        "🇨🇳",
        "1\ufe0f\u20e3",
        "cafe\u0301",
        "\u200b",
        "中文:测试",
    )

    for justify in ("default", "left", "center", "right", "full"):
        opts = console.options.update(
            width=12, height=None, justify=justify, overflow="fold"
        )
        for sample in fitting_samples:
            assert console._try_render_plain_line(sample, opts) is not None
            fast_calls = 0
            render_str_calls = 0

            def _profiler(frame: FrameType, event: str, arg: object) -> None:
                nonlocal fast_calls, render_str_calls
                if event == "call":
                    code = frame.f_code
                    if code is fast_path_code:
                        fast_calls += 1
                    elif code is render_str_code:
                        render_str_calls += 1

            sys.setprofile(_profiler)
            try:
                list(console.render(sample, opts))
                console.render_lines(sample, opts, pad=True)
            finally:
                sys.setprofile(None)

            assert fast_calls == 2
            assert render_str_calls == 0


def test_non_ascii_plain_line_fallback_guards_exact_behavior() -> None:
    """Leading-ZWJ right/center, rstrip_end len>width trailing space, control chars, and overflow fall back safely."""
    console = _make_console(width=10, highlight=False, markup=True, emoji=True)
    slow = _make_slow_console(width=10, highlight=False, markup=True, emoji=True)

    # 1. Leading ZWJ (or zero-width prefix + ZWJ) falls back on right/center, matches slow path
    right_center: tuple[JustifyMethod, ...] = ("right", "center")
    for sample in ("\u200d🚀", "\u200b\u200d🚀", "\u0301\u200d🚀", "\x1b\u200d🚀"):
        for rc_justify in right_center:
            opts = console.options.update(
                width=6, height=None, justify=rc_justify, overflow="fold"
            )
            assert console._try_render_plain_line(sample, opts) is None
            assert list(console.render(sample, opts)) == list(slow.render(sample, opts))
            for pad in (False, True):
                assert console.render_lines(sample, opts, pad=pad) == slow.render_lines(
                    sample, opts, pad=pad
                )

    # 2. Text.rstrip_end(width) edge case: len("👨‍👩‍👧‍👦  ") == 9 > width=4, cell_len == 4
    zwj_spaces = "👨‍👩‍👧‍👦  "
    all_justifies: tuple[JustifyMethod, ...] = (
        "default",
        "left",
        "center",
        "right",
        "full",
    )
    for justify in all_justifies:
        opts_wrap = console.options.update(
            width=4, height=None, justify=justify, overflow="fold", no_wrap=False
        )
        assert console._try_render_plain_line(zwj_spaces, opts_wrap) is None
        assert list(console.render(zwj_spaces, opts_wrap)) == list(
            slow.render(zwj_spaces, opts_wrap)
        )
        assert console.render_lines(
            zwj_spaces, opts_wrap, pad=True
        ) == slow.render_lines(zwj_spaces, opts_wrap, pad=True)

        # With no_wrap=True or overflow="ignore", rstrip_end is skipped -> fast path activates
        opts_nowrap = console.options.update(
            width=4, height=None, justify=justify, overflow="fold", no_wrap=True
        )
        assert console._try_render_plain_line(zwj_spaces, opts_nowrap) is not None
        assert list(console.render(zwj_spaces, opts_nowrap)) == list(
            slow.render(zwj_spaces, opts_nowrap)
        )
        assert console.render_lines(
            zwj_spaces, opts_nowrap, pad=True
        ) == slow.render_lines(zwj_spaces, opts_nowrap, pad=True)

        opts_ignore = console.options.update(
            width=4, height=None, justify=justify, overflow="ignore", no_wrap=False
        )
        assert console._try_render_plain_line(zwj_spaces, opts_ignore) is not None
        assert list(console.render(zwj_spaces, opts_ignore)) == list(
            slow.render(zwj_spaces, opts_ignore)
        )
        assert console.render_lines(
            zwj_spaces, opts_ignore, pad=True
        ) == slow.render_lines(zwj_spaces, opts_ignore, pad=True)

    # 3. Control chars [\x07-\x0d] and overflowing non-ASCII return None
    opts6 = console.options.update(
        width=6, height=None, justify="left", overflow="fold"
    )
    for ctrl in ("\x07", "\x08", "\t", "\n", "\x0b", "\x0c", "\r"):
        assert console._try_render_plain_line(f"中{ctrl}文", opts6) is None
    assert console._try_render_plain_line("中文测试", opts6) is None  # cell_len=8 > 6


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_non_ascii_plain_line_differential_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """Fast path matches forced slow path identically across all 21 Unicode versions and justify/overflow/pad modes."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    fast = _make_console(width=12, highlight=False, markup=True, emoji=True)
    slow = _make_slow_console(width=12, highlight=False, markup=True, emoji=True)

    justifies: tuple[JustifyMethod, ...] = (
        "default",
        "left",
        "center",
        "right",
        "full",
    )
    overflows: tuple[OverflowMethod, ...] = ("fold", "crop", "ellipsis", "ignore")

    for width in (4, 8):
        for justify in justifies:
            for overflow in overflows:
                opts = fast.options.update(
                    width=width, height=None, justify=justify, overflow=overflow
                )
                for sample in _PLAIN_LINE_EDGE_SAMPLES:
                    assert list(fast.render(sample, opts)) == list(
                        slow.render(sample, opts)
                    ), (
                        f"render mismatch v={unicode_version} w={width} "
                        f"j={justify} o={overflow} s={sample!r}"
                    )
                    for pad in (False, True):
                        assert fast.render_lines(
                            sample, opts, pad=pad, new_lines=False
                        ) == slow.render_lines(
                            sample, opts, pad=pad, new_lines=False
                        ), (
                            f"render_lines mismatch v={unicode_version} w={width} "
                            f"j={justify} o={overflow} pad={pad} s={sample!r}"
                        )


@pytest.mark.parametrize(
    "style",
    [
        None,
        Style.null(),
        Style(color="cyan", bold=True),
        Style(color="cyan", link="https://example.com"),
    ],
)
@pytest.mark.parametrize("pad", [False, True])
@pytest.mark.parametrize("new_lines", [False, True])
@pytest.mark.parametrize("no_wrap", [False, True])
def test_non_ascii_plain_line_render_lines_style_pad_newlines_differential(
    style: Style | None, pad: bool, new_lines: bool, no_wrap: bool
) -> None:
    """render_lines fast path matches forced slow path across styles, pad, new_lines, and no_wrap."""
    fast = _make_console(width=10, highlight=False, markup=True, emoji=True)
    slow = _make_slow_console(width=10, highlight=False, markup=True, emoji=True)

    for justify in ("default", "left", "center", "right", "full"):
        for overflow in ("fold", "ignore"):
            opts = fast.options.update(
                width=6,
                height=None,
                justify=justify,
                overflow=overflow,
                no_wrap=no_wrap,
            )
            for sample in _PLAIN_LINE_EDGE_SAMPLES:
                fast_lines = fast.render_lines(
                    sample, opts, style=style, pad=pad, new_lines=new_lines
                )
                slow_lines = slow.render_lines(
                    sample, opts, style=style, pad=pad, new_lines=new_lines
                )
                if style is not None and style.link:
                    # Linked styles allocate distinct per-call _link_id; compare text & link URL
                    assert [
                        [
                            (seg.text, seg.style.link if seg.style else None)
                            for seg in ln
                        ]
                        for ln in fast_lines
                    ] == [
                        [
                            (seg.text, seg.style.link if seg.style else None)
                            for seg in ln
                        ]
                        for ln in slow_lines
                    ]
                else:
                    assert fast_lines == slow_lines
                    for f_line, s_line in zip(fast_lines, slow_lines):
                        for f_seg, s_seg in zip(f_line, s_line):
                            assert (f_seg.style is None) == (s_seg.style is None)


# ---------------------------------------------------------------------------
# Single-str _collect_renderables fast-path parity & guard regression tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sample",
    [
        "[bold]你好🚀[/] :smile: count=42",
        "中文测试 👨‍👩‍👧‍👦 123",
        "",
    ],
)
@pytest.mark.parametrize(
    "justify",
    [None, "default", "left", "center", "right", "full"],
)
@pytest.mark.parametrize("end", ["\n", "", "!"])
@pytest.mark.parametrize("console_style", [None, "red"])
@pytest.mark.parametrize(
    "highlight,markup,emoji",
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, True, True),
    ],
)
def test_single_str_collect_renderables_parity_vs_forced_slow_console(
    sample: str,
    justify: JustifyMethod | None,
    end: str,
    console_style: str | None,
    highlight: bool,
    markup: bool,
    emoji: bool,
) -> None:
    """Single-str Console.print matches _ForcedSlowConsole identically across justify, end, style, highlight, markup, and emoji."""
    fast_buf = io.StringIO()
    slow_buf = io.StringIO()
    fast = Console(
        file=fast_buf,
        width=20,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        style=console_style,
        highlight=highlight,
        markup=markup,
        emoji=emoji,
        _environ={},
    )
    slow = _ForcedSlowConsole(
        file=slow_buf,
        width=20,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        style=console_style,
        highlight=highlight,
        markup=markup,
        emoji=emoji,
        _environ={},
    )

    fast.print(
        sample,
        justify=justify,
        end=end,
        highlight=highlight,
        markup=markup,
        emoji=emoji,
    )
    slow.print(
        sample,
        justify=justify,
        end=end,
        highlight=highlight,
        markup=markup,
        emoji=emoji,
    )
    assert fast_buf.getvalue() == slow_buf.getvalue()


def test_single_str_fast_path_does_not_mutate_user_text_or_paint_justify_padding() -> (
    None
):
    """User-passed Text is never mutated and its base style does not paint justify padding."""
    fast_buf = io.StringIO()
    slow_buf = io.StringIO()
    fast = Console(
        file=fast_buf,
        width=16,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )
    slow = _ForcedSlowConsole(
        file=slow_buf,
        width=16,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )

    user_text = Text("你好🚀", style="on red", overflow="ellipsis", end="!")
    fast.print(user_text, justify="center")
    assert user_text.end == "!"
    assert user_text.justify is None
    assert user_text.style == "on red"
    assert user_text.overflow == "ellipsis"

    slow.print(
        Text("你好🚀", style="on red", overflow="ellipsis", end="!"),
        justify="center",
    )
    output = fast_buf.getvalue()
    assert output == slow_buf.getvalue()
    # Center padding around cell_len("你好🚀")==6 in width=16 is 5 leading spaces, unstyled.
    assert output.startswith("     \x1b[41m你好🚀\x1b[0m")
    assert not output.startswith("\x1b[41m ")


@pytest.mark.parametrize(
    "hl_style,hl_overflow,hl_no_wrap,hl_tab_size",
    [
        ("on red", None, None, None),
        ("", "crop", None, None),
        ("", None, True, None),
        ("", None, None, 4),
    ],
)
def test_single_str_custom_highlighter_configured_text_matches_text_join(
    hl_style: str,
    hl_overflow: OverflowMethod | None,
    hl_no_wrap: bool | None,
    hl_tab_size: int | None,
) -> None:
    """Custom Highlighter returning styled or configured Text falls back to Text.join identically."""

    class _ConfiguredHighlighter(Highlighter):
        def __call__(self, text: str | Text) -> Text:
            plain = text.plain if isinstance(text, Text) else text
            return Text(
                plain,
                style=hl_style,
                overflow=hl_overflow,
                no_wrap=hl_no_wrap,
                tab_size=hl_tab_size,
            )

        def highlight(self, text: Text) -> None:
            return None

    fast_buf = io.StringIO()
    slow_buf = io.StringIO()
    fast = Console(
        file=fast_buf,
        width=12,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlighter=_ConfiguredHighlighter(),
        highlight=True,
        _environ={},
    )
    slow = _ForcedSlowConsole(
        file=slow_buf,
        width=12,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlighter=_ConfiguredHighlighter(),
        highlight=True,
        _environ={},
    )

    for sample in ("你好🚀", "a\tb", "你好世界测试示例"):
        for justify in (None, "center", "right"):
            fast_buf.seek(0)
            fast_buf.truncate(0)
            slow_buf.seek(0)
            slow_buf.truncate(0)
            fast.print(sample, justify=justify)
            slow.print(sample, justify=justify)
            assert fast_buf.getvalue() == slow_buf.getvalue()
            if hl_style == "on red" and justify == "center" and sample == "你好🚀":
                # Leading justify spaces must remain unstyled, matching Text.join
                assert fast_buf.getvalue().startswith("   \x1b[41m你好🚀\x1b[0m")


def test_single_str_subclass_defining_rich_invokes_rich_cast() -> None:
    """A str subclass defining __rich__ bypasses the exact-str fast path and invokes __rich__."""

    class _RichStr(str):
        def __rich__(self) -> Text:
            return Text(f"RICH<{str(self)}>", style="bold green")

    fast_buf = io.StringIO()
    slow_buf = io.StringIO()
    fast = Console(
        file=fast_buf,
        width=20,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )
    slow = _ForcedSlowConsole(
        file=slow_buf,
        width=20,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )

    sample = _RichStr("你好🚀")
    fast.print(sample, justify="center")
    slow.print(sample, justify="center")
    assert fast_buf.getvalue() == slow_buf.getvalue()
    assert "RICH<你好🚀>" in fast_buf.getvalue()


def test_single_str_fast_path_skips_text_join_in_collect_renderables() -> None:
    """Single-str Console.print skips Text.join in _collect_renderables while fallback and slow controls call it."""
    join_code = Text.join.__code__
    collect_code = Console._collect_renderables.__code__

    def _count_collect_joins(action: Callable[[], object]) -> int:
        count = 0

        def _profiler(frame: FrameType, event: str, arg: object) -> None:
            nonlocal count
            if event == "call" and frame.f_code is join_code:
                caller = frame.f_back
                while caller is not None:
                    if caller.f_code is collect_code:
                        count += 1
                        break
                    caller = caller.f_back

        sys.setprofile(_profiler)
        try:
            action()
        finally:
            sys.setprofile(None)
        return count

    class _StyledHighlighter(Highlighter):
        def __call__(self, text: str | Text) -> Text:
            plain = text.plain if isinstance(text, Text) else text
            return Text(plain, style="on red")

        def highlight(self, text: Text) -> None:
            return None

    class _SubText(Text):
        pass

    class _SubTextHighlighter(Highlighter):
        def __call__(self, text: str | Text) -> Text:
            plain = text.plain if isinstance(text, Text) else text
            return _SubText(plain)

        def highlight(self, text: Text) -> None:
            return None

    class _SubRenderStrConsole(Console):
        def render_str(
            self,
            text: str,
            *,
            style: str | Style = "",
            justify: JustifyMethod | None = None,
            overflow: OverflowMethod | None = None,
            emoji: bool | None = None,
            markup: bool | None = None,
            highlight: bool | None = None,
            highlighter: HighlighterType | None = None,
        ) -> Text:
            return Text(f"CUSTOM<{text}>", style="cyan")

    fast = _make_console(width=20, highlight=True, markup=True, emoji=True)
    slow = _make_slow_console(width=20, highlight=True, markup=True, emoji=True)
    styled_hl_console = Console(
        file=io.StringIO(),
        width=20,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlighter=_StyledHighlighter(),
        highlight=True,
        _environ={},
    )
    subtext_hl_console = Console(
        file=io.StringIO(),
        width=20,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlighter=_SubTextHighlighter(),
        highlight=True,
        _environ={},
    )
    sub_render_str_buf = io.StringIO()
    sub_render_str_console = _SubRenderStrConsole(
        file=sub_render_str_buf,
        width=20,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )

    # Fast path: single plain str via print() and via _collect_renderables() with tuple or list
    assert _count_collect_joins(lambda: fast.print("[bold]你好🚀[/]")) == 0
    assert (
        _count_collect_joins(
            lambda: fast._collect_renderables(("[bold]你好🚀[/]",), sep=" ", end="\n")
        )
        == 0
    )
    assert (
        _count_collect_joins(
            lambda: fast._collect_renderables(["[bold]你好🚀[/]"], sep=" ", end="\n")
        )
        == 0
    )

    # Positive controls: _ForcedSlowConsole, Console subclass overriding render_str,
    # styled/subclass Text from Highlighter, multi-arg print, user Text, and generator iterable use Text.join
    assert _count_collect_joins(lambda: slow.print("[bold]你好🚀[/]")) == 1
    assert _count_collect_joins(lambda: sub_render_str_console.print("你好🚀")) == 1
    assert "CUSTOM<你好🚀>" in sub_render_str_buf.getvalue()
    assert _count_collect_joins(lambda: styled_hl_console.print("你好🚀")) == 1
    assert _count_collect_joins(lambda: subtext_hl_console.print("你好🚀")) == 1
    assert _count_collect_joins(lambda: fast.print("[bold]你好🚀[/]", "extra")) == 1
    assert _count_collect_joins(lambda: fast.print(Text("你好🚀"))) == 1
    assert (
        _count_collect_joins(
            lambda: fast._collect_renderables(
                (s for s in ("[bold]你好🚀[/]",)), sep=" ", end="\n"
            )
        )
        == 1
    )


class _AnchorCollector(HTMLParser):
    """Collect HTML tags and <a> attributes/text with character refs decoded."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[tuple[str, list[tuple[str, str | None]]]] = []
        self.anchors: list[tuple[list[tuple[str, str | None]], str]] = []
        self._in_anchor = False
        self._current_attrs: list[tuple[str, str | None]] = []
        self._current_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, list(attrs)))
        if tag == "a":
            self._in_anchor = True
            self._current_attrs = list(attrs)
            self._current_text = []

    def handle_data(self, data: str) -> None:
        if self._in_anchor:
            self._current_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_anchor:
            self.anchors.append((self._current_attrs, "".join(self._current_text)))
            self._in_anchor = False


def _parse_html(rendered: str) -> _AnchorCollector:
    collector = _AnchorCollector()
    collector.feed(rendered)
    collector.close()
    return collector


def _make_recording_console(width: int = 120) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=25,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        _environ={},
    )


@pytest.mark.parametrize("inline_styles", [False, True])
def test_export_html_escapes_link_attributes(inline_styles: bool) -> None:
    """Console.export_html escapes style.link in href attributes in both style modes."""
    query_url = "https://example.com/path?q=中文&reg_id=3&copy=1"
    console = _make_recording_console()
    console.print(f"[bold][link={query_url}]文档 🚀[/link][/bold]")
    html_query = console.export_html(inline_styles=inline_styles)
    assert (
        'href="https://example.com/path?q=中文&amp;reg_id=3&amp;copy=1"' in html_query
    )
    assert "&reg_id=3" not in html_query
    parsed_query = _parse_html(html_query)
    assert len(parsed_query.anchors) == 1
    query_attrs, query_text = parsed_query.anchors[0]
    assert dict(query_attrs)["href"] == query_url
    assert query_text == "文档 🚀"

    xss_url = 'https://example.com/a" onclick="alert(1)'
    console = _make_recording_console()
    console.print(Text("点击 🔒", style=Style(color="blue", link=xss_url)))
    html_xss = console.export_html(inline_styles=inline_styles)
    assert 'href="https://example.com/a&quot; onclick=&quot;alert(1)"' in html_xss
    parsed_xss = _parse_html(html_xss)
    assert len(parsed_xss.anchors) == 1
    xss_attrs_dict = dict(parsed_xss.anchors[0][0])
    assert xss_attrs_dict["href"] == xss_url
    assert "onclick" not in xss_attrs_dict
    assert set(xss_attrs_dict) == ({"href"} if inline_styles else {"class", "href"})
    assert parsed_xss.anchors[0][1] == "点击 🔒"

    special_url = "https://example.com/q?x='1'&y=<tag>&z=\"><img src=x>"
    console = _make_recording_console()
    console.print(Text("链接", style=Style(link=special_url)))
    html_special = console.export_html(inline_styles=inline_styles)
    assert (
        'href="https://example.com/q?x=&#x27;1&#x27;&amp;y=&lt;tag&gt;&amp;z=&quot;&gt;&lt;img src=x&gt;"'
        in html_special
    )
    parsed_special = _parse_html(html_special)
    assert len(parsed_special.anchors) == 1
    assert dict(parsed_special.anchors[0][0])["href"] == special_url
    assert parsed_special.anchors[0][1] == "链接"
    assert not any(tag == "img" for tag, _ in parsed_special.tags)

    clean_url = "https://example.org"
    console = _make_recording_console()
    console.print(f"[link={clean_url}]Clean[/link]")
    html_clean = console.export_html(inline_styles=inline_styles)
    assert 'href="https://example.org"' in html_clean
    parsed_clean = _parse_html(html_clean)
    assert len(parsed_clean.anchors) == 1
    assert dict(parsed_clean.anchors[0][0])["href"] == clean_url
    assert parsed_clean.anchors[0][1] == "Clean"


@pytest.mark.parametrize("inline_styles", [False, True])
def test_export_html_log_render_file_uri(inline_styles: bool) -> None:
    """Console.export_html preserves file:// URIs emitted by LogRender cleanly."""
    link_path = "/tmp/a&b/模块.py"
    expected_uri = _file_link_uri(link_path)
    console = _make_recording_console()
    log_render = LogRender(show_time=False, show_path=True)
    table = log_render(
        console,
        [Text("日志消息 🚀")],
        path="模块&报告.py",
        line_no=42,
        link_path=link_path,
    )
    console.print(table)
    rendered_html = console.export_html(inline_styles=inline_styles)
    assert "模块&amp;报告.py" in rendered_html
    parsed = _parse_html(rendered_html)
    assert [(dict(attrs)["href"], text) for attrs, text in parsed.anchors] == [
        (expected_uri, "模块&报告.py"),
        (f"{expected_uri}#42", "42"),
    ]


def test_jupyter_render_segments_escapes_link_attributes_and_preserves_body_quotes() -> (
    None
):
    """rich.jupyter._render_segments escapes href attributes without altering body quote behavior."""
    query_url = "https://example.com/path?q=中文&reg_id=3&copy=1"
    html_query = rich_jupyter._render_segments(
        [Segment("文档 🚀", Style(bold=True, color="red", link=query_url))]
    )
    assert (
        'href="https://example.com/path?q=中文&amp;reg_id=3&amp;copy=1" target="_blank"'
        in html_query
    )
    assert "&reg_id=3" not in html_query
    parsed_query = _parse_html(html_query)
    assert len(parsed_query.anchors) == 1
    assert dict(parsed_query.anchors[0][0]) == {
        "href": query_url,
        "target": "_blank",
    }
    assert parsed_query.anchors[0][1] == "文档 🚀"

    xss_url = 'https://example.com/a" onclick="alert(1)'
    html_xss = rich_jupyter._render_segments([Segment("点击 🔒", Style(link=xss_url))])
    assert (
        'href="https://example.com/a&quot; onclick=&quot;alert(1)" target="_blank"'
        in html_xss
    )
    parsed_xss = _parse_html(html_xss)
    assert len(parsed_xss.anchors) == 1
    xss_attrs = dict(parsed_xss.anchors[0][0])
    assert xss_attrs == {"href": xss_url, "target": "_blank"}
    assert "onclick" not in xss_attrs
    assert parsed_xss.anchors[0][1] == "点击 🔒"

    special_url = "https://example.com/q?x='1'&y=<tag>&z=\"><img src=x>"
    html_special = rich_jupyter._render_segments(
        [Segment("链接", Style(link=special_url))]
    )
    assert (
        'href="https://example.com/q?x=&#x27;1&#x27;&amp;y=&lt;tag&gt;&amp;z=&quot;&gt;&lt;img src=x&gt;" target="_blank"'
        in html_special
    )
    parsed_special = _parse_html(html_special)
    assert len(parsed_special.anchors) == 1
    assert dict(parsed_special.anchors[0][0]) == {
        "href": special_url,
        "target": "_blank",
    }
    assert not any(tag == "img" for tag, _ in parsed_special.tags)

    clean_url = "https://example.org"
    html_clean = rich_jupyter._render_segments(
        [Segment("Clean", Style(link=clean_url))]
    )
    assert 'href="https://example.org" target="_blank"' in html_clean
    parsed_clean = _parse_html(html_clean)
    assert dict(parsed_clean.anchors[0][0]) == {
        "href": clean_url,
        "target": "_blank",
    }

    quoted_url = 'https://example.com/?a=1&b="2"'
    body_text = "He said \"hi\" & 'bye' <ok>"
    html_body = rich_jupyter._render_segments(
        [Segment(body_text, Style(link=quoted_url))]
    )
    assert (
        '<a href="https://example.com/?a=1&amp;b=&quot;2&quot;" target="_blank">'
        "He said \"hi\" &amp; 'bye' &lt;ok&gt;</a>" in html_body
    )
    parsed_body = _parse_html(html_body)
    assert len(parsed_body.anchors) == 1
    assert dict(parsed_body.anchors[0][0]) == {
        "href": quoted_url,
        "target": "_blank",
    }
    assert parsed_body.anchors[0][1] == body_text


def test_jupyter_mixin_repr_mimebundle_escapes_link_attributes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JupyterMixin._repr_mimebundle_ escapes style.link without IPython installed."""
    monkeypatch.setattr(rich_jupyter, "get_console", lambda: _make_console(width=120))

    query_url = "https://example.com/path?q=中文&reg_id=3&copy=1"
    xss_url = 'https://example.com/a" onclick="alert(1)'
    text = Text()
    text.append("文档 🚀", style=Style(link=query_url))
    text.append(" quote \"and\" 'apos' ")
    text.append("点击", style=Style(color="green", link=xss_url))

    bundle = text._repr_mimebundle_(include=[], exclude=[])
    assert set(bundle) == {"text/plain", "text/html"}
    rendered_html = bundle["text/html"]
    assert (
        'href="https://example.com/path?q=中文&amp;reg_id=3&amp;copy=1" target="_blank"'
        in rendered_html
    )
    assert (
        'href="https://example.com/a&quot; onclick=&quot;alert(1)" target="_blank"'
        in rendered_html
    )
    assert " quote \"and\" 'apos' " in rendered_html

    parsed = _parse_html(rendered_html)
    assert [(dict(attrs), label) for attrs, label in parsed.anchors] == [
        ({"href": query_url, "target": "_blank"}, "文档 🚀"),
        ({"href": xss_url, "target": "_blank"}, "点击"),
    ]
    assert all("onclick" not in dict(attrs) for attrs, _ in parsed.anchors)


_OSC8_ID_RE = re.compile(r"\x1b\]8;id=([^;]+);")


def _normalize_osc8_link_ids(output: str) -> str:
    """Normalize per-render OSC-8 link ids while preserving equality/sharing pattern."""
    mapping: dict[str, int] = {}

    def _replace(match: re.Match[str]) -> str:
        raw_id = match.group(1)
        idx = mapping.setdefault(raw_id, len(mapping))
        return f"\x1b]8;id=L{idx};"

    return _OSC8_ID_RE.sub(_replace, output)


def _assert_print_parity(
    make_renderable: Callable[[], object],
    *,
    console_width: int = 20,
    console_height: int | None = 25,
    console_style: StyleType | None = None,
    theme: Theme | None = None,
    environ: dict[str, str] | None = None,
    hooks: Sequence[RenderHook] = (),
    print_kwargs: dict[str, Any] | None = None,
) -> None:
    """Assert Console.print matches _ForcedSlowConsole byte-for-byte including exports."""
    kwargs = {} if print_kwargs is None else dict(print_kwargs)
    env = {} if environ is None else dict(environ)
    fast_buf = io.StringIO()
    slow_buf = io.StringIO()
    fast = Console(
        file=fast_buf,
        width=console_width,
        height=console_height,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        style=console_style,
        theme=theme,
        _environ=env,
    )
    slow = _ForcedSlowConsole(
        file=slow_buf,
        width=console_width,
        height=console_height,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        style=console_style,
        theme=theme,
        _environ=env,
    )
    for hook in hooks:
        fast.push_render_hook(hook)
        slow.push_render_hook(hook)

    fast.print(make_renderable(), **kwargs)
    slow.print(make_renderable(), **kwargs)

    assert _normalize_osc8_link_ids(fast_buf.getvalue()) == _normalize_osc8_link_ids(
        slow_buf.getvalue()
    )
    assert fast.export_text(styles=False, clear=False) == slow.export_text(
        styles=False, clear=False
    )
    assert _normalize_osc8_link_ids(
        fast.export_text(styles=True, clear=False)
    ) == _normalize_osc8_link_ids(slow.export_text(styles=True, clear=False))
    assert fast.export_html(inline_styles=False, clear=False) == slow.export_html(
        inline_styles=False, clear=False
    )
    assert fast.export_html(inline_styles=True, clear=True) == slow.export_html(
        inline_styles=True, clear=True
    )


def test_console_print_single_text_fast_path_differential_parity() -> None:
    """Console.print single-Text fast path matches _ForcedSlowConsole across all edge cases."""
    shared_link = Style(link="https://shared.example")

    samples: list[Callable[[], object]] = [
        lambda: "hello",
        lambda: "",
        lambda: "   ",
        lambda: "北京节点 auth-api 正常",
        lambda: "🚀👩\u200d🔧🇺🇸",
        lambda: "\u200d🔥",
        lambda: "[bold green]部署完成[/] 北京节点 🚀 status=200",
        lambda: "\x1b[31mhi\x1b[0m",
        lambda: Text("hello", spans=[Span(0, 5, "[not_a_style]")]),
        lambda: Text(
            "a b c",
            spans=[
                Span(0, 1, shared_link),
                Span(2, 3, shared_link),
                Span(4, 5, "link https://str.example"),
            ],
        ),
        lambda: Text("👍🏽", spans=[Span(0, 1, "red"), Span(1, 2, "blue")]),
        lambda: Text(
            "👍🏽", spans=[Span(0, 1, "red"), Span(1, 2, "blue")], justify="left"
        ),
    ]

    # 1. Core matrix: grapheme-splitting spans, overflow='ignore', crop, soft_wrap, custom end
    for sample_fn in samples:
        for width in (3, 4, 5, 20):
            for overflow in ("fold", "crop", "ellipsis", "ignore"):
                for crop in (True, False):
                    _assert_print_parity(
                        sample_fn,
                        console_width=width,
                        print_kwargs={"overflow": overflow, "crop": crop},
                    )

    for end in ("\n", "", "!\n", "   "):
        for crop in (True, False):
            _assert_print_parity(
                lambda: Text("你好🚀", style="cyan", end=end),
                console_width=6,
                print_kwargs={"end": end, "crop": crop},
            )
            _assert_print_parity(
                lambda: "[bold]你好🚀[/]",
                console_width=6,
                print_kwargs={"end": end, "crop": crop},
            )

    # 2. soft_wrap, width=0/-1/5, height=0, new_line_start, style, Console(style=...)
    for extra_kwargs in (
        {"soft_wrap": True},
        {"width": 0},
        {"width": -1},
        {"width": 5},
        {"height": 0},
        {"new_line_start": True},
        {"style": "red"},
    ):
        _assert_print_parity(
            lambda: "[bold]北京节点 🚀[/] 正常",
            console_width=12,
            print_kwargs=extra_kwargs,
        )
        _assert_print_parity(
            lambda: Text("👍🏽", spans=[Span(0, 1, "red"), Span(1, 2, "blue")]),
            console_width=3,
            print_kwargs=extra_kwargs,
        )

    _assert_print_parity(
        lambda: "[bold]北京节点 🚀[/]",
        console_width=12,
        console_style="blue",
    )

    # 3. Console(width=100, height=None) on dumb terminal preserves is_dumb_terminal width (80)
    _assert_print_parity(
        lambda: "X" * 90,
        console_width=100,
        console_height=None,
        environ={"TERM": "dumb"},
        print_kwargs={"overflow": "ignore", "crop": True},
    )

    # 4. Custom Theme({"": ...}) parity
    for theme in (
        Theme({"": "bold"}),
        Theme({"": Style(link="https://theme.example")}),
    ):
        _assert_print_parity(
            lambda: "[cyan]你好🚀[/] ok",
            console_width=20,
            theme=theme,
        )
        _assert_print_parity(
            lambda: Text("你好🚀", style="red"),
            console_width=20,
            theme=theme,
        )

    # 5. Render hooks returning single Text (with custom justify/end/spans) or multiple renderables
    class _SingleTextHook(RenderHook):
        def process_renderables(
            self, renderables: list[ConsoleRenderable]
        ) -> list[ConsoleRenderable]:
            return [
                Text(
                    "👍🏽",
                    style="bold",
                    spans=[Span(0, 1, "red"), Span(1, 2, "blue")],
                    justify="left",
                    end="!\n",
                )
            ]

    class _MultiTextHook(RenderHook):
        def process_renderables(
            self, renderables: list[ConsoleRenderable]
        ) -> list[ConsoleRenderable]:
            return [Text("A"), Text("B")]

    _assert_print_parity(
        lambda: "ignored",
        console_width=3,
        hooks=[_SingleTextHook()],
    )
    _assert_print_parity(
        lambda: "ignored",
        console_width=10,
        hooks=[_MultiTextHook()],
    )


def test_console_print_single_text_fast_path_all_unicode_versions_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Console.print single-Text fast path matches _ForcedSlowConsole across all 21 UNICODE_VERSIONs."""
    for version in VERSIONS:
        monkeypatch.setenv("UNICODE_VERSION", version)
        for sample_fn in (
            lambda: "🚀",
            lambda: "☝\U0001f3fd",
            lambda: "☀\ufe0f",
            lambda: "🇨🇳",
            lambda: "\u200d🔥",
            lambda: Text("👍🏽", spans=[Span(0, 1, "red"), Span(1, 2, "blue")]),
        ):
            for width in (2, 3, 6):
                _assert_print_parity(
                    sample_fn,
                    console_width=width,
                    print_kwargs={"crop": True},
                )


def test_console_print_single_text_skips_split_and_crop_and_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Console.print skips Segment.split_and_crop_lines and Console.render on safe single-line Text."""
    split_calls = 0
    render_calls = 0
    real_split = Segment.split_and_crop_lines
    real_render = Console.render

    def _counting_split(
        cls: type[Segment],
        segments: Iterable[Segment],
        length: int,
        style: Style | None = None,
        pad: bool = True,
        include_new_lines: bool = True,
    ) -> Iterable[list[Segment]]:
        nonlocal split_calls
        split_calls += 1
        return real_split(
            segments,
            length,
            style=style,
            pad=pad,
            include_new_lines=include_new_lines,
        )

    def _counting_render(
        self: Console,
        renderable: Any,
        options: ConsoleOptions | None = None,
    ) -> Iterable[Segment]:
        nonlocal render_calls
        render_calls += 1
        return real_render(self, renderable, options)

    monkeypatch.setattr(Segment, "split_and_crop_lines", classmethod(_counting_split))
    monkeypatch.setattr(Console, "render", _counting_render)

    fast = _make_console(width=60, highlight=True, markup=True, emoji=True)
    fast.print("[bold green]部署完成[/] 北京节点 🚀 status=200")
    fast.print(Text("中文日志 🚀", style="cyan", spans=[Span(0, 4, "bold")]))
    assert split_calls == 0
    assert render_calls == 0

    # Unsafe crop cases MUST still run Segment.split_and_crop_lines when crop=True
    narrow = _make_console(width=3, highlight=False, markup=False, emoji=False)
    split_calls = 0
    render_calls = 0
    narrow.print(Text("👍🏽", spans=[Span(0, 1, "red"), Span(1, 2, "blue")]))
    assert split_calls == 1
    assert render_calls == 0

    split_calls = 0
    narrow.print("overflow line", overflow="ignore", crop=True)
    assert split_calls == 1

    split_calls = 0
    fast.print("hello", end="!\n", crop=True)
    assert split_calls == 1

    # Positive control: _ForcedSlowConsole uses both Console.render and split_and_crop_lines
    slow = _make_slow_console(width=60, highlight=True, markup=True, emoji=True)
    split_calls = 0
    render_calls = 0
    slow.print("[bold green]部署完成[/] 北京节点 🚀 status=200")
    assert render_calls >= 1
    assert split_calls >= 1


def test_console_render_lines_does_not_retry_try_render_plain_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Console.render_lines calls _try_render_plain_line at most once on wrapping/markup str inputs."""
    try_calls = 0
    real_try = Console._try_render_plain_line

    def _counting_try(
        self: Console,
        renderable: str,
        options: ConsoleOptions,
    ) -> tuple[str, int] | None:
        nonlocal try_calls
        try_calls += 1
        return real_try(self, renderable, options)

    monkeypatch.setattr(Console, "_try_render_plain_line", _counting_try)

    cases: list[tuple[str, int, bool]] = [
        ("hello world foo bar", 8, False),
        ("简体中文测试文本 🚀", 6, False),
        ("[bold red]hello[/]", 20, False),
        ("status :rocket:", 20, False),
        ("count=42", 20, True),
    ]
    for sample, width, highlight in cases:
        fast = _make_console(width=width, highlight=highlight, markup=True, emoji=True)
        slow = _make_slow_console(
            width=width, highlight=highlight, markup=True, emoji=True
        )
        opts_fast = fast.options.update(width=width, height=None, highlight=highlight)
        opts_slow = slow.options.update(width=width, height=None, highlight=highlight)
        try_calls = 0
        fast_lines = fast.render_lines(sample, opts_fast, pad=True)
        assert try_calls == 1
        assert fast_lines == slow.render_lines(sample, opts_slow, pad=True)

    # max_width < 1 with height=None returns [] cleanly; with height=2 pads identically
    fast_zero = _make_console(width=10)
    slow_zero = _make_slow_console(width=10)
    assert (
        fast_zero.render_lines(
            "hello", fast_zero.options.update(width=0, height=None), pad=True
        )
        == []
    )
    assert fast_zero.render_lines(
        "hello", fast_zero.options.update(width=0, height=2), pad=True
    ) == slow_zero.render_lines(
        "hello", slow_zero.options.update(width=0, height=2), pad=True
    )


def test_console_render_lazy_reset_height_skipped_for_leaf_renderables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Console.render skips ConsoleOptions.reset_height() when renderable yields only Segments."""
    reset_calls = 0
    real_reset = ConsoleOptions.reset_height

    def _counting_reset(self: ConsoleOptions) -> ConsoleOptions:
        nonlocal reset_calls
        reset_calls += 1
        return real_reset(self)

    monkeypatch.setattr(ConsoleOptions, "reset_height", _counting_reset)

    console = _make_console(width=20)
    slow = _make_slow_console(width=20)
    opts = console.options.update(width=20, height=5)

    # Leaf Text yields only Segments -> 0 reset_height calls
    reset_calls = 0
    text_segs = list(console.render(Text("line1\nline2"), opts))
    assert reset_calls == 0
    assert text_segs == list(slow.render(Text("line1\nline2"), opts))

    # Nested renderable yielding multiple non-Segment children calls reset_height lazily once
    seen_child_heights: list[int | None] = []

    class _ChildInspect:
        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            seen_child_heights.append(options.height)
            yield Segment("child")

    class _ParentNested:
        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            yield Segment("lead")
            yield _ChildInspect()
            yield _ChildInspect()

    reset_calls = 0
    nested_segs = list(console.render(_ParentNested(), opts))
    assert reset_calls == 1
    assert seen_child_heights == [None, None]
    assert nested_segs == list(slow.render(_ParentNested(), opts))


def test_style_get_html_style_reverse_resolves_theme_defaults() -> None:
    """Style.get_html_style resolves unset/default colors against theme when reverse=True."""
    # Both unset: reverse swaps theme foreground and background colors
    assert (
        Style(reverse=True).get_html_style()
        == "color: #ffffff; text-decoration-color: #ffffff; background-color: #000000"
    )
    assert (
        Style(reverse=True).get_html_style(DEFAULT_TERMINAL_THEME)
        == "color: #ffffff; text-decoration-color: #ffffff; background-color: #000000"
    )
    assert (
        Style(reverse=True).get_html_style(MONOKAI)
        == "color: #0c0c0c; text-decoration-color: #0c0c0c; background-color: #d9d9d9"
    )

    # Only foreground specified: reversed foreground becomes theme background
    assert (
        Style(color="red", reverse=True).get_html_style()
        == "color: #ffffff; text-decoration-color: #ffffff; background-color: #800000"
    )
    assert (
        Style(color="red", reverse=True).get_html_style(MONOKAI)
        == "color: #0c0c0c; text-decoration-color: #0c0c0c; background-color: #f4005f"
    )

    # Only background specified: reversed background becomes theme foreground
    assert (
        Style(bgcolor="yellow", reverse=True).get_html_style()
        == "color: #808000; text-decoration-color: #808000; background-color: #000000"
    )
    assert (
        Style(bgcolor="yellow", reverse=True).get_html_style(MONOKAI)
        == "color: #fd971f; text-decoration-color: #fd971f; background-color: #d9d9d9"
    )

    # Explicit Color.default() preserves pre-reverse polarity when swapped
    assert (
        Style(color="default", bgcolor="blue", reverse=True).get_html_style()
        == "color: #000080; text-decoration-color: #000080; background-color: #000000"
    )
    assert (
        Style(color="red", bgcolor="default", reverse=True).get_html_style()
        == "color: #ffffff; text-decoration-color: #ffffff; background-color: #800000"
    )
    assert (
        Style(color="default", bgcolor="default", reverse=True).get_html_style()
        == "color: #ffffff; text-decoration-color: #ffffff; background-color: #000000"
    )

    # Controls: explicit non-default reverse+dim unchanged; reverse=False unchanged
    assert (
        Style(color="red", bgcolor="blue", reverse=True, dim=True).get_html_style()
        == "color: #7f7fbf; text-decoration-color: #7f7fbf; background-color: #800000"
    )
    assert Style(reverse=False).get_html_style() == ""


def test_export_html_and_jupyter_reverse_theme_colors() -> None:
    """Console.export_html and rich.jupyter._render_segments emit reversed theme CSS for CJK/emoji."""
    sample = "[reverse]中文选中项 🚀[/] [yellow reverse]⚠️告警[/]"
    console = Console(
        file=io.StringIO(),
        width=40,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        record=True,
        _environ={},
    )
    console.print(sample, end="")

    expected_default_rev = (
        "color: #ffffff; text-decoration-color: #ffffff; background-color: #000000"
    )
    expected_default_yellow_rev = (
        "color: #ffffff; text-decoration-color: #ffffff; background-color: #808000"
    )

    html_inline = console.export_html(inline_styles=True, clear=False)
    assert f'<span style="{expected_default_rev}">中文选中项 🚀</span>' in html_inline
    assert f'<span style="{expected_default_yellow_rev}">⚠️告警</span>' in html_inline

    html_sheet = console.export_html(inline_styles=False, clear=False)
    assert f".r1 {{{expected_default_rev}}}" in html_sheet
    assert f".r2 {{{expected_default_yellow_rev}}}" in html_sheet
    assert (
        '<span class="r1">中文选中项 🚀</span> <span class="r2">⚠️告警</span>'
        in html_sheet
    )

    expected_monokai_rev = (
        "color: #0c0c0c; text-decoration-color: #0c0c0c; background-color: #d9d9d9"
    )
    expected_monokai_yellow_rev = (
        "color: #0c0c0c; text-decoration-color: #0c0c0c; background-color: #fd971f"
    )

    monokai_inline = console.export_html(theme=MONOKAI, inline_styles=True, clear=False)
    assert (
        f'<span style="{expected_monokai_rev}">中文选中项 🚀</span>' in monokai_inline
    )
    assert (
        f'<span style="{expected_monokai_yellow_rev}">⚠️告警</span>' in monokai_inline
    )

    monokai_sheet = console.export_html(theme=MONOKAI, inline_styles=False, clear=True)
    assert f".r1 {{{expected_monokai_rev}}}" in monokai_sheet
    assert f".r2 {{{expected_monokai_yellow_rev}}}" in monokai_sheet

    segments = console.render(sample, console.options)
    jupyter_html = rich_jupyter._render_segments(segments)
    assert f'<span style="{expected_default_rev}">中文选中项 🚀</span>' in jupyter_html
    assert f'<span style="{expected_default_yellow_rev}">⚠️告警</span>' in jupyter_html


def _parse_svg_text_styles(svg: str, unique_id: str) -> dict[str, str]:
    """Map each SVG <text> content to its resolved CSS declaration string and validate CSS syntax."""
    class_pattern = re.compile(rf"\.{re.escape(unique_id)}-(r\d+) \{{ ([^}}]*) \}}")
    class_rules = dict(class_pattern.findall(svg))
    assert class_rules, f"No CSS classes found for {unique_id!r}"

    for class_id, css in class_rules.items():
        assert ";;" not in css, f"Malformed ';;' separator in {class_id}: {css!r}"
        assert not css.startswith(";") and not css.endswith(
            ";"
        ), f"Stray leading/trailing ';' in {class_id}: {css!r}"
        declarations = css.split(";")
        properties = [decl.split(":", 1)[0].strip() for decl in declarations]
        assert all(
            ":" in decl and decl.strip() for decl in declarations
        ), f"Invalid CSS declaration in {class_id}: {css!r}"
        assert (
            properties.count("text-decoration") <= 1
        ), f"Duplicate text-decoration declaration in {class_id}: {css!r}"

    text_pattern = re.compile(
        rf'<text class="{re.escape(unique_id)}-(r\d+)"[^>]*>(.*?)</text>',
        re.DOTALL,
    )
    resolved: dict[str, str] = {}
    for class_id, raw_content in text_pattern.findall(svg):
        plain = raw_content.replace("&#160;", " ")
        if plain != "\n":
            resolved[plain] = class_rules[class_id]
    return resolved


def test_export_svg_css_text_decorations_and_clean_separators() -> None:
    """Console.export_svg merges underline/overline/strike into one text-decoration rule with no ';;'."""
    cases: list[tuple[str, str, str]] = [
        (
            "[underline strike]中文删除下划线[/]",
            "中文删除下划线",
            "fill: #c5c8c6;text-decoration: underline line-through",
        ),
        (
            "[underline overline strike]中文组合样式🚀[/]",
            "中文组合样式🚀",
            "fill: #c5c8c6;text-decoration: underline overline line-through",
        ),
        (
            "[overline]上划线[/]",
            "上划线",
            "fill: #c5c8c6;text-decoration: overline",
        ),
        (
            "[underline overline]上下划线[/]",
            "上下划线",
            "fill: #c5c8c6;text-decoration: underline overline",
        ),
        (
            "[overline strike]顶删组合[/]",
            "顶删组合",
            "fill: #c5c8c6;text-decoration: overline line-through",
        ),
        (
            "[bold italic underline strike]粗斜组合[/]",
            "粗斜组合",
            "fill: #c5c8c6;font-weight: bold;font-style: italic;text-decoration: underline line-through",
        ),
        (
            "[bold italic underline overline strike]全样式组合[/]",
            "全样式组合",
            "fill: #c5c8c6;font-weight: bold;font-style: italic;text-decoration: underline overline line-through",
        ),
        (
            "[italic]斜体单独[/]",
            "斜体单独",
            "fill: #c5c8c6;font-style: italic",
        ),
        (
            "[italic underline]斜体下划线[/]",
            "斜体下划线",
            "fill: #c5c8c6;font-style: italic;text-decoration: underline",
        ),
        (
            "[underline]单下划线[/]",
            "单下划线",
            "fill: #c5c8c6;text-decoration: underline",
        ),
        (
            "[strike]单删除线[/]",
            "单删除线",
            "fill: #c5c8c6;text-decoration: line-through",
        ),
        (
            "[bold]仅加粗[/]",
            "仅加粗",
            "fill: #c5c8c6;font-weight: bold",
        ),
    ]

    console = _make_record_console(width=60)
    for markup_sample, _label, _expected in cases:
        console.print(markup_sample, highlight=False)
    console.print(
        "[underline overline strike]开启[not overline]取消顶线[/][/]",
        highlight=False,
    )

    svg = console.export_svg(unique_id="svg-css-dec")
    assert ";;" not in svg
    resolved = _parse_svg_text_styles(svg, "svg-css-dec")

    for _markup_sample, label, expected_css in cases:
        assert resolved[label] == expected_css

    assert (
        resolved["开启"]
        == "fill: #c5c8c6;text-decoration: underline overline line-through"
    )
    assert (
        resolved["取消顶线"] == "fill: #c5c8c6;text-decoration: underline line-through"
    )


def test_export_svg_requires_record_true(tmp_path: Path) -> None:
    """Console.export_svg and save_svg enforce record=True consistently with export_text/export_html."""
    console = Console(
        file=io.StringIO(),
        width=40,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        record=False,
        _environ={},
    )
    console.print("[underline strike]未录制[/]", highlight=False)

    with pytest.raises(
        AssertionError,
        match="To export console contents set record=True in the constructor or instance",
    ):
        console.export_svg(unique_id="no-record")

    out_path = tmp_path / "should_not_exist.svg"
    with pytest.raises(
        AssertionError,
        match="To export console contents set record=True in the constructor or instance",
    ):
        console.save_svg(out_path, unique_id="no-record")
    assert not out_path.exists()

    console.record = True
    console.print("[overline]已开启录制[/]", highlight=False)
    svg = console.export_svg(unique_id="enabled-record")
    resolved = _parse_svg_text_styles(svg, "enabled-record")
    assert resolved["已开启录制"] == "fill: #c5c8c6;text-decoration: overline"


@pytest.mark.parametrize(
    "malformed",
    [
        "rgb(255,0,)",
        "rgb(255,,0)",
        "rgb(,,)",
        "rgb(1 2,3,4)",
        "rgb( , 0 , 0 )",
        "rgb(0, 1\n2, 3)",
    ],
)
def test_color_parse_malformed_rgb_raises_color_parse_error(malformed: str) -> None:
    """Color.parse raises ColorParseError (never uncaught ValueError) on malformed rgb(...)."""
    with pytest.raises(ColorParseError, match="expected three integers"):
        Color.parse(malformed)


def test_color_parse_oversized_rgb_digits_raises_color_parse_error() -> None:
    """Oversized digit strings in rgb(...) always raise ColorParseError (never ValueError)."""
    with pytest.raises(ColorParseError):
        Color.parse(f"rgb({'9' * 5000},0,0)")


@pytest.mark.parametrize(
    "raw,expected_triplet",
    [
        ("rgb(255, 0, 128)", ColorTriplet(255, 0, 128)),
        ("rgb( 0 , 128 , 255 )", ColorTriplet(0, 128, 255)),
        ("rgb(0,0,0)", ColorTriplet(0, 0, 0)),
    ],
)
def test_color_parse_valid_rgb_with_spaces_preserved(
    raw: str, expected_triplet: ColorTriplet
) -> None:
    """Valid rgb(...) strings with or without surrounding spaces parse identically."""
    parsed = Color.parse(raw)
    assert parsed == Color(raw, ColorType.TRUECOLOR, None, expected_triplet)


@pytest.mark.parametrize(
    "style_def",
    [
        "rgb(255,0,)",
        "rgb(255,,0)",
        "rgb(,,)",
        "on rgb(1,,3)",
    ],
)
def test_style_parse_malformed_rgb_raises_style_syntax_error(style_def: str) -> None:
    """Style.parse converts malformed rgb(...) ColorParseError into StyleSyntaxError."""
    with pytest.raises(StyleSyntaxError):
        Style.parse(style_def)


def test_console_print_malformed_rgb_markup_degrades_cleanly() -> None:
    """Console.print degrades malformed rgb(...) foreground/background markup cleanly without crashing."""
    buf1 = io.StringIO()
    console1 = Console(
        file=buf1,
        width=40,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        markup=True,
        _environ={},
    )
    console1.print("[rgb(255,0,)]中文🚀[/]")
    assert buf1.getvalue() == "中文🚀\n"

    buf2 = io.StringIO()
    console2 = Console(
        file=buf2,
        width=40,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        markup=True,
        _environ={},
    )
    console2.print("[on rgb(1,,3)]测试[/]")
    assert buf2.getvalue() == "测试\n"

    # Positive control: valid rgb(...) markup still emits truecolor ANSI escape sequence
    buf3 = io.StringIO()
    console3 = Console(
        file=buf3,
        width=40,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        markup=True,
        _environ={},
    )
    console3.print("[rgb(255,0,128)]中文🚀[/]")
    assert buf3.getvalue() == "\x1b[38;2;255;0;128m中文🚀\x1b[0m\n"


def test_use_theme_inherit_false_does_not_inherit_parent_or_default_styles() -> None:
    """Console.use_theme(..., inherit=False) must forward inherit=False to push_theme."""
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=40,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        markup=True,
        theme=Theme(
            {"parent_style": "italic magenta", "logging.level.info": "bold red"}
        ),
        _environ={},
    )

    with console.use_theme(Theme({"custom": "bold green"}), inherit=False):
        with pytest.raises(MissingStyle):
            console.get_style("parent_style")
        assert console.get_style("custom") == Style.parse("bold green")
        # Outer theme override of a default style must not leak through inherit=False
        assert console.get_style("logging.level.info") == Style(color="blue")
        console.print("[custom]中文🎉[/]")
        assert buf.getvalue() == "\x1b[1;32m中文🎉\x1b[0m\n"

    # Previous theme restored on normal exit
    assert console.get_style("parent_style") == Style.parse("italic magenta")
    assert console.get_style("logging.level.info") == Style.parse("bold red")
    with pytest.raises(MissingStyle):
        console.get_style("custom")

    # Non-inherited Theme(..., inherit=False) + use_theme(..., inherit=False)
    # must not inherit parent custom styles OR built-in default styles from outer theme
    buf.seek(0)
    buf.truncate(0)
    with console.use_theme(
        Theme({"custom": "bold green"}, inherit=False), inherit=False
    ):
        with pytest.raises(MissingStyle):
            console.get_style("parent_style")
        with pytest.raises(MissingStyle):
            console.get_style("logging.level.info")
        with pytest.raises(MissingStyle):
            console.get_style("inspect.attr")
        assert console.get_style("custom") == Style.parse("bold green")
        console.print("[custom]中文🎉[/]")
        assert buf.getvalue() == "\x1b[1;32m中文🎉\x1b[0m\n"

    assert console.get_style("parent_style") == Style.parse("italic magenta")
    assert console.get_style("logging.level.info") == Style.parse("bold red")
    with pytest.raises(MissingStyle):
        console.get_style("custom")

    # Previous theme restored cleanly on exception
    with pytest.raises(RuntimeError, match="theme failure"):
        with console.use_theme(
            Theme({"custom": "bold green"}, inherit=False), inherit=False
        ):
            with pytest.raises(MissingStyle):
                console.get_style("parent_style")
            raise RuntimeError("theme failure")

    assert console.get_style("parent_style") == Style.parse("italic magenta")
    assert console.get_style("logging.level.info") == Style.parse("bold red")
    with pytest.raises(MissingStyle):
        console.get_style("custom")


def test_use_theme_inherit_true_and_default_preserves_parent_styles() -> None:
    """Console.use_theme with inherit=True or omitted inherit keeps inheriting parent styles."""
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=40,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        markup=True,
        theme=Theme(
            {"parent_style": "italic magenta", "logging.level.info": "bold red"}
        ),
        _environ={},
    )

    with console.use_theme(Theme({"custom": "bold green"}), inherit=True):
        assert console.get_style("parent_style") == Style.parse("italic magenta")
        assert console.get_style("custom") == Style.parse("bold green")
        console.print("[custom]中文[/] [parent_style]🎉[/]")
        assert buf.getvalue() == "\x1b[1;32m中文\x1b[0m \x1b[3;35m🎉\x1b[0m\n"

    with pytest.raises(MissingStyle):
        console.get_style("custom")
    assert console.get_style("parent_style") == Style.parse("italic magenta")

    # Default inherit omitted behaves identically to inherit=True
    with console.use_theme(Theme({"custom": "bold green"})):
        assert console.get_style("parent_style") == Style.parse("italic magenta")
        assert console.get_style("custom") == Style.parse("bold green")

    # Theme(..., inherit=False) with use_theme(..., inherit=True) inherits outer overrides too
    with console.use_theme(
        Theme({"custom": "bold green"}, inherit=False), inherit=True
    ):
        assert console.get_style("parent_style") == Style.parse("italic magenta")
        assert console.get_style("logging.level.info") == Style.parse("bold red")
        assert console.get_style("custom") == Style.parse("bold green")

    with pytest.raises(MissingStyle):
        console.get_style("custom")
    assert console.get_style("parent_style") == Style.parse("italic magenta")
    assert console.get_style("logging.level.info") == Style.parse("bold red")


def test_use_theme_nested_inherit_false_inside_inherit_true_restores_stack() -> None:
    """Nested use_theme(inherit=False) inside use_theme(inherit=True) restores each frame."""
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=40,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        markup=True,
        theme=Theme({"base_style": "cyan"}),
        _environ={},
    )

    with console.use_theme(
        Theme({"outer_style": "yellow"}, inherit=False), inherit=True
    ):
        assert console.get_style("base_style") == Style.parse("cyan")
        assert console.get_style("outer_style") == Style.parse("yellow")
        assert console.get_style("logging.level.info") == Style(color="blue")

        with console.use_theme(
            Theme({"inner_style": "bold green"}, inherit=False), inherit=False
        ):
            assert console.get_style("inner_style") == Style.parse("bold green")
            with pytest.raises(MissingStyle):
                console.get_style("base_style")
            with pytest.raises(MissingStyle):
                console.get_style("outer_style")
            with pytest.raises(MissingStyle):
                console.get_style("logging.level.info")
            console.print("[inner_style]中文🎉[/]")
            assert buf.getvalue() == "\x1b[1;32m中文🎉\x1b[0m\n"

        # Outer frame restored after inner exits
        with pytest.raises(MissingStyle):
            console.get_style("inner_style")
        assert console.get_style("base_style") == Style.parse("cyan")
        assert console.get_style("outer_style") == Style.parse("yellow")
        assert console.get_style("logging.level.info") == Style(color="blue")

        # Exception inside inner frame unwinds cleanly to outer frame
        with pytest.raises(ValueError, match="inner boom"):
            with console.use_theme(
                Theme({"temp_style": "red"}, inherit=False), inherit=False
            ):
                with pytest.raises(MissingStyle):
                    console.get_style("outer_style")
                raise ValueError("inner boom")

        with pytest.raises(MissingStyle):
            console.get_style("temp_style")
        assert console.get_style("base_style") == Style.parse("cyan")
        assert console.get_style("outer_style") == Style.parse("yellow")

    # Base frame restored after outer exits
    with pytest.raises(MissingStyle):
        console.get_style("outer_style")
    with pytest.raises(MissingStyle):
        console.get_style("inner_style")
    assert console.get_style("base_style") == Style.parse("cyan")
    assert console.get_style("logging.level.info") == Style(color="blue")


_SVG_CLASSED_TEXT_RE = re.compile(
    r'<text class="([^"]+)" x="([0-9.]+)" y="([0-9.]+)" textLength="([0-9.]+)"[^>]*>(.*?)</text>',
    re.DOTALL,
)
_SVG_FILLED_RECT_RE = re.compile(
    r'<rect fill="([^"]+)" x="([0-9.]+)" y="([0-9.]+)" width="([0-9.]+)" height="([0-9.]+)"'
)
_SVG_CLASS_RULE_RE = re.compile(r"\.([A-Za-z0-9_-]+) \{ ([^}]+) \}")

_SPLIT_GRAPHEME_CASES: tuple[tuple[str, str, str, str, int], ...] = (
    ("zwj", "👨", "\u200d👩", "👨‍👩", 2),
    ("vs16", "☁", "\ufe0f", "☁\ufe0f", 2),
    ("skin_tone", "✌", "\U0001f3fb", "✌\U0001f3fb", 2),
    ("ri_flag", "🇨", "🇳", "🇨🇳", 2),
    ("combining", "e", "\u0301", "e\u0301", 1),
)


def _svg_classed_texts(svg: str) -> list[tuple[str, float, float, str]]:
    return [
        (m.group(1), float(m.group(2)), float(m.group(4)), m.group(5))
        for m in _SVG_CLASSED_TEXT_RE.finditer(svg)
    ]


def _svg_filled_rects(svg: str) -> list[tuple[str, float, float]]:
    return [
        (m.group(1), float(m.group(2)), float(m.group(4)))
        for m in _SVG_FILLED_RECT_RE.finditer(svg)
    ]


def _assert_svg_rects(svg: str, expected: list[tuple[str, float, float]]) -> None:
    rects = _svg_filled_rects(svg)
    assert len(rects) == len(expected)
    for (fill, x, w), (exp_fill, exp_x, exp_w) in zip(rects, expected):
        assert fill == exp_fill
        assert x == pytest.approx(exp_x)
        assert w == pytest.approx(exp_w)


def _assert_svg_xy(
    actual: list[tuple[float, float]], expected: list[tuple[float, float]]
) -> None:
    assert len(actual) == len(expected)
    for (x, tl), (exp_x, exp_tl) in zip(actual, expected):
        assert x == pytest.approx(exp_x)
        assert tl == pytest.approx(exp_tl)


@pytest.mark.parametrize(
    "case_name,part1,part2,expected_glyph,expected_cells",
    _SPLIT_GRAPHEME_CASES,
)
def test_export_svg_cross_segment_grapheme_coalescing_and_rect_width(
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    part1: str,
    part2: str,
    expected_glyph: str,
    expected_cells: int,
) -> None:
    """export_svg coalesces cross-segment graphemes onto base style with exact rect/text/x widths."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    char_width = 12.2
    red_on_green = Style(color="red", bgcolor="green")
    blue_on_yellow = Style(color="blue", bgcolor="yellow")
    line_segments = [
        Segment(part1, red_on_green),
        Segment(part2, blue_on_yellow),
        Segment("X", Style(color="white")),
        Segment("\n"),
    ]
    assert Segment.get_line_length(line_segments[:2]) == expected_cells

    console = _make_record_console(width=10)
    console._record_buffer.extend(line_segments)
    svg = console.export_svg(unique_id=f"split-{case_name}")

    texts = _svg_classed_texts(svg)
    css_rules = {m.group(1): m.group(2) for m in _SVG_CLASS_RULE_RE.finditer(svg)}

    glyph_hits = [
        (cls, x, tl) for cls, x, tl, content in texts if content == expected_glyph
    ]
    assert len(glyph_hits) == 1
    glyph_cls, glyph_x, glyph_tl = glyph_hits[0]
    assert glyph_x == pytest.approx(0.0)
    assert glyph_tl == pytest.approx(expected_cells * char_width)
    # Coalesced grapheme keeps base (red) foreground and never emits a detached second fragment.
    assert "fill: #cc555a" in css_rules[glyph_cls]
    assert not any(content == part2 for _cls, _x, _tl, content in texts)

    # Background <rect> covers the full coalesced grapheme with green fill and no stray yellow rect.
    _assert_svg_rects(svg, [("#98a84b", 0.0, expected_cells * char_width)])

    # Subsequent segment and trailing newline land at exact cell-aligned x coordinates.
    _assert_svg_xy(
        [(x, tl) for _cls, x, tl, content in texts if content == "X"],
        [(expected_cells * char_width, char_width)],
    )
    _assert_svg_xy(
        [(x, tl) for _cls, x, tl, content in texts if content == "\n"],
        [(10 * char_width, char_width)],
    )


def test_export_svg_cross_segment_mixed_prefix_suffix_swallowed_middle_and_full_width_newline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """export_svg preserves prefix/suffix styles, skips swallowed middle segments, and keeps newline separate."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    char_width = 12.2
    red_on_green = Style(color="red", bgcolor="green")
    blue_on_yellow = Style(color="blue", bgcolor="yellow")
    magenta_on_cyan = Style(color="magenta", bgcolor="cyan")

    # 1. Mixed prefix/suffix: "hello👨" (red/green) + "\u200d👩world" (blue/yellow) + "!"
    con_mix = _make_record_console(width=16)
    con_mix._record_buffer.extend(
        [
            Segment("hello👨", red_on_green),
            Segment("\u200d👩world", blue_on_yellow),
            Segment("!"),
            Segment("\n"),
        ]
    )
    svg_mix = con_mix.export_svg(unique_id="split-mix")
    mix_texts = _svg_classed_texts(svg_mix)
    mix_rules = {m.group(1): m.group(2) for m in _SVG_CLASS_RULE_RE.finditer(svg_mix)}

    by_content = {content: (cls, x, tl) for cls, x, tl, content in mix_texts}
    assert set(by_content) == {"hello👨‍👩", "world", "!", "\n"}
    hello_cls, hello_x, hello_tl = by_content["hello👨‍👩"]
    world_cls, world_x, world_tl = by_content["world"]
    bang_cls, bang_x, bang_tl = by_content["!"]
    _nl_cls, nl_x, nl_tl = by_content["\n"]

    assert hello_x == pytest.approx(0.0)
    assert hello_tl == pytest.approx(7 * char_width)
    assert world_x == pytest.approx(7 * char_width)
    assert world_tl == pytest.approx(5 * char_width)
    assert bang_x == pytest.approx(12 * char_width)
    assert bang_tl == pytest.approx(char_width)
    assert nl_x == pytest.approx(16 * char_width)
    assert nl_tl == pytest.approx(char_width)
    assert hello_cls != world_cls
    assert "fill: #cc555a" in mix_rules[hello_cls]
    assert "fill: #608ab1" in mix_rules[world_cls]
    assert bang_cls != hello_cls
    _assert_svg_rects(
        svg_mix,
        [
            ("#98a84b", 0.0, 7 * char_width),
            ("#d0b344", 7 * char_width, 5 * char_width),
        ],
    )

    # 2. 3-segment split with completely swallowed middle ZWJ segment
    con_mid = _make_record_console(width=10)
    con_mid._record_buffer.extend(
        [
            Segment("👨", red_on_green),
            Segment("\u200d", magenta_on_cyan),
            Segment("👩tail", blue_on_yellow),
            Segment("\n"),
        ]
    )
    svg_mid = con_mid.export_svg(unique_id="split-mid")
    mid_texts = _svg_classed_texts(svg_mid)
    assert [content for _cls, _x, _tl, content in mid_texts] == ["👨‍👩", "tail", "\n"]
    _assert_svg_xy(
        [(x, tl) for _cls, x, tl, _content in mid_texts],
        [
            (0.0, 2 * char_width),
            (2 * char_width, 4 * char_width),
            (10 * char_width, char_width),
        ],
    )
    _assert_svg_rects(
        svg_mid,
        [
            ("#98a84b", 0.0, 2 * char_width),
            ("#d0b344", 2 * char_width, 4 * char_width),
        ],
    )

    # 3. Full-width line with no trailing padding spaces must keep "\n" as a separate <text>
    con_full = _make_record_console(width=5)
    con_full.print("hello")
    svg_full = con_full.export_svg(unique_id="full-width-nl")
    full_texts = _svg_classed_texts(svg_full)
    assert [content for _cls, _x, _tl, content in full_texts] == ["hello", "\n"]
    _assert_svg_xy(
        [(x, tl) for _cls, x, tl, _content in full_texts],
        [(0.0, 5 * char_width), (5 * char_width, char_width)],
    )

    # 4. Dangling ZWJ followed by styled space keeps space separate with its own background rect
    con_zwj_space = _make_record_console(width=6)
    con_zwj_space._record_buffer.extend(
        [
            Segment("a\u200d", red_on_green),
            Segment(" ", blue_on_yellow),
            Segment("b"),
            Segment("\n"),
        ]
    )
    svg_zwj_space = con_zwj_space.export_svg(unique_id="zwj-space")
    zs_texts = _svg_classed_texts(svg_zwj_space)
    assert [content for _cls, _x, _tl, content in zs_texts] == ["a\u200d", "b", "\n"]
    _assert_svg_xy(
        [(x, tl) for _cls, x, tl, _content in zs_texts],
        [
            (0.0, char_width),
            (2 * char_width, char_width),
            (6 * char_width, char_width),
        ],
    )
    _assert_svg_rects(
        svg_zwj_space,
        [
            ("#98a84b", 0.0, char_width),
            ("#d0b344", char_width, char_width),
        ],
    )


@pytest.mark.parametrize(
    "case_name,part1,part2,expected_glyph,expected_cells",
    _SPLIT_GRAPHEME_CASES,
)
def test_export_svg_panel_right_border_alignment_with_split_graphemes(
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    part1: str,
    part2: str,
    expected_glyph: str,
    expected_cells: int,
) -> None:
    """Panel containing split-style graphemes aligns its right border and background rect in SVG."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    char_width = 12.2
    panel_width = 14

    text = Text(part1 + part2)
    text.stylize("red on green", 0, len(part1))
    text.stylize("blue on yellow", len(part1), len(part1) + len(part2))

    console = _make_record_console(width=panel_width)
    console.print(Panel(text, width=panel_width))
    svg = console.export_svg(unique_id=f"panel-{case_name}")

    texts = _svg_classed_texts(svg)

    # Top and bottom borders span full panel_width
    _assert_svg_xy(
        [
            (x, tl)
            for _cls, x, tl, content in texts
            if content.startswith("╭") and content.endswith("╮")
        ],
        [(0.0, panel_width * char_width)],
    )

    # Body left and right borders ("│") sit at x = 0 and x = (panel_width - 1) * char_width
    _assert_svg_xy(
        [(x, tl) for _cls, x, tl, content in texts if content == "│"],
        [(0.0, char_width), ((panel_width - 1) * char_width, char_width)],
    )

    # Coalesced body glyph sits at x = 2 cells with exact width and matching green background rect
    _assert_svg_xy(
        [(x, tl) for _cls, x, tl, content in texts if content == expected_glyph],
        [(2 * char_width, expected_cells * char_width)],
    )
    _assert_svg_rects(
        svg,
        [("#98a84b", 2 * char_width, expected_cells * char_width)],
    )

    # Every line's trailing newline lands at exact panel_width * char_width
    nl_xs = [x for _cls, x, _tl, content in texts if content == "\n"]
    assert nl_xs == [pytest.approx(panel_width * char_width)] * 3


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_export_svg_cross_segment_graphemes_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch,
    unicode_version: str,
) -> None:
    """export_svg x coordinates match Segment.get_line_length for split graphemes across all 21 Unicode versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    char_width = 12.2
    width = 12
    red = Style(color="red", bgcolor="green")
    blue = Style(color="blue", bgcolor="yellow")

    for case_name, part1, part2, _expected_glyph, _v17_cells in _SPLIT_GRAPHEME_CASES:
        pair = [Segment(part1, red), Segment(part2, blue)]
        expected_cells = Segment.get_line_length(pair)
        assert expected_cells == cell_len(
            part1 + part2, unicode_version=unicode_version
        )

        console = _make_record_console(width=width)
        console._record_buffer.extend([*pair, Segment("|"), Segment("\n")])
        svg = console.export_svg(unique_id=f"u-{unicode_version}-{case_name}")

        texts = _svg_classed_texts(svg)
        rects = _svg_filled_rects(svg)

        sentinel_xs = [x for _cls, x, _tl, content in texts if content == "|"]
        assert sentinel_xs == [pytest.approx(expected_cells * char_width)]
        nl_xs = [x for _cls, x, _tl, content in texts if content == "\n"]
        assert nl_xs == [pytest.approx(width * char_width)]
        total_rect_w = sum(w for _fill, _x, w in rects)
        assert total_rect_w == pytest.approx(expected_cells * char_width)


_HTML_SPLIT_GRAPHEME_CASES: tuple[tuple[str, str, str, str], ...] = (
    *((name, p1, p2, glyph) for name, p1, p2, glyph, _ in _SPLIT_GRAPHEME_CASES),
    ("zwj_after", "👩\u200d", "💻", "👩\u200d💻"),
    ("cjk_combining", "中", "\u0301", "中\u0301"),
    ("cjk_ivs", "葛", "\U000e0100", "葛\U000e0100"),
    ("keycap", "1", "\ufe0f\u20e3", "1\ufe0f\u20e3"),
)


@pytest.mark.parametrize("inline_styles", [False, True])
@pytest.mark.parametrize(
    "case_name,part1,part2,expected_glyph", _HTML_SPLIT_GRAPHEME_CASES
)
def test_export_html_coalesces_cross_segment_graphemes(
    monkeypatch: pytest.MonkeyPatch,
    inline_styles: bool,
    case_name: str,
    part1: str,
    part2: str,
    expected_glyph: str,
) -> None:
    """export_html coalesces cross-segment emoji/CJK graphemes onto the leading segment style."""
    del case_name
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    red = Style(color="red")
    blue = Style(color="blue")
    white = Style(color="white")
    red_css = red.get_html_style(DEFAULT_TERMINAL_THEME)
    blue_css = blue.get_html_style(DEFAULT_TERMINAL_THEME)
    white_css = white.get_html_style(DEFAULT_TERMINAL_THEME)

    console = _make_recording_console()
    console._record_buffer.extend(
        [
            Segment(part1, red),
            Segment(part2, blue),
            Segment("中文", white),
            Segment("\n"),
        ]
    )
    html = console.export_html(inline_styles=inline_styles)
    assert blue_css not in html
    if inline_styles:
        assert (
            f'<span style="{red_css}">{expected_glyph}</span>'
            f'<span style="{white_css}">中文</span>\n'
        ) in html
    else:
        assert f".r1 {{{red_css}}}" in html
        assert f".r2 {{{white_css}}}" in html
        assert ".r3" not in html
        assert (
            f'<span class="r1">{expected_glyph}</span><span class="r2">中文</span>\n'
            in html
        )


@pytest.mark.parametrize("inline_styles", [False, True])
def test_export_html_grapheme_prefix_suffix_swallow_ri_and_escape(
    monkeypatch: pytest.MonkeyPatch,
    inline_styles: bool,
) -> None:
    """export_html handles mixed prefix/suffix, swallowed middle, multi-part ZWJ, RI pairs, and HTML escaping."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    red = Style(color="red")
    blue = Style(color="blue")
    green = Style(color="green")
    yellow = Style(color="yellow")
    red_css = red.get_html_style(DEFAULT_TERMINAL_THEME)
    blue_css = blue.get_html_style(DEFAULT_TERMINAL_THEME)
    green_css = green.get_html_style(DEFAULT_TERMINAL_THEME)

    def _export_code(segments: list[Segment]) -> str:
        con = _make_recording_console()
        con._record_buffer.extend(segments)
        return con.export_html(inline_styles=inline_styles, code_format="{code}")

    # Mixed CJK prefix/suffix around split ZWJ
    mixed = _export_code([Segment("中文👨", red), Segment("\u200d👩世界", blue)])
    if inline_styles:
        assert mixed == (
            f'<span style="{red_css}">中文👨‍👩</span>'
            f'<span style="{blue_css}">世界</span>'
        )
    else:
        assert mixed == '<span class="r1">中文👨‍👩</span><span class="r2">世界</span>'

    # Swallowed middle segment allows outer Segment.simplify to merge flanking same-style segments
    swallowed = _export_code(
        [Segment("e", red), Segment("\u0301", blue), Segment("文", red)]
    )
    if inline_styles:
        assert swallowed == f'<span style="{red_css}">e\u0301文</span>'
    else:
        assert swallowed == '<span class="r1">e\u0301文</span>'

    # 5-segment ZWJ family emoji coalesces into a single span
    family = _export_code(
        [
            Segment("👨", red),
            Segment("\u200d", green),
            Segment("👩", blue),
            Segment("\u200d", yellow),
            Segment("👧", red),
        ]
    )
    if inline_styles:
        assert family == f'<span style="{red_css}">👨‍👩‍👧</span>'
    else:
        assert family == '<span class="r1">👨‍👩‍👧</span>'

    # Adjacent RI flag pairs break on even RI count (🇨🇳 red, 🇺🇸 green)
    flags = _export_code(
        [
            Segment("🇨", red),
            Segment("🇳", blue),
            Segment("🇺", green),
            Segment("🇸", yellow),
        ]
    )
    if inline_styles:
        assert flags == (
            f'<span style="{red_css}">🇨🇳</span>' f'<span style="{green_css}">🇺🇸</span>'
        )
    else:
        assert flags == '<span class="r1">🇨🇳</span><span class="r2">🇺🇸</span>'

    # HTML escaping runs after cross-segment grapheme coalescing
    escaped = _export_code([Segment("<", red), Segment("\u0301", blue)])
    if inline_styles:
        assert escaped == f'<span style="{red_css}">&lt;\u0301</span>'
    else:
        assert escaped == '<span class="r1">&lt;\u0301</span>'


@pytest.mark.parametrize("inline_styles", [False, True])
def test_export_html_newline_hard_barrier(
    monkeypatch: pytest.MonkeyPatch,
    inline_styles: bool,
) -> None:
    """Newlines are hard barriers that never join into preceding links or cross-line graphemes."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    red = Style(color="red")
    blue = Style(color="blue")
    bold = Style(bold=True)
    red_css = red.get_html_style(DEFAULT_TERMINAL_THEME)
    blue_css = blue.get_html_style(DEFAULT_TERMINAL_THEME)

    def _export_code(segments: list[Segment]) -> str:
        con = _make_recording_console()
        con._record_buffer.extend(segments)
        return con.export_html(inline_styles=inline_styles, code_format="{code}")

    # Trailing newline must NOT be pulled inside <a>Click</a>
    link_bold = Style(bold=True, link="https://example.org")
    click_html = _export_code([Segment("Click", link_bold), Segment("\n")])
    if inline_styles:
        assert (
            click_html
            == '<span style="font-weight: bold"><a href="https://example.org">Click</a></span>\n'
        )
    else:
        assert click_html == '<a class="r1" href="https://example.org">Click</a>\n'

    # ZWJ across newline never merges (separate, trailing, and leading newline placements)
    sep_nl = _export_code(
        [Segment("👩\u200d", red), Segment("\n"), Segment("💻", blue)]
    )
    lead_nl = _export_code([Segment("👩\u200d", red), Segment("\n💻", blue)])
    trail_nl = _export_code([Segment("👩\u200d\n", red), Segment("💻", blue)])
    if inline_styles:
        assert (
            sep_nl
            == f'<span style="{red_css}">👩\u200d</span>\n<span style="{blue_css}">💻</span>'
        )
        assert (
            lead_nl
            == f'<span style="{red_css}">👩\u200d</span><span style="{blue_css}">\n💻</span>'
        )
        assert (
            trail_nl
            == f'<span style="{red_css}">👩\u200d\n</span><span style="{blue_css}">💻</span>'
        )
    else:
        assert sep_nl == '<span class="r1">👩\u200d</span>\n<span class="r2">💻</span>'
        assert lead_nl == '<span class="r1">👩\u200d</span><span class="r2">\n💻</span>'
        assert (
            trail_nl == '<span class="r1">👩\u200d\n</span><span class="r2">💻</span>'
        )

    # Combining mark across newline never merges
    comb_nl = _export_code([Segment("中", red), Segment("\n"), Segment("\u0301", blue)])
    if inline_styles:
        assert (
            comb_nl
            == f'<span style="{red_css}">中</span>\n<span style="{blue_css}">\u0301</span>'
        )
    else:
        assert comb_nl == '<span class="r1">中</span>\n<span class="r2">\u0301</span>'

    # Single embedded-newline segment stays unified after Segment.simplify
    embedded = _export_code([Segment("第一行\n第二行", bold)])
    if inline_styles:
        assert embedded == '<span style="font-weight: bold">第一行\n第二行</span>'
    else:
        assert embedded == '<span class="r1">第一行\n第二行</span>'

    # Combining mark after embedded newline coalesces onto trailing line and re-simplifies
    after_nl = _export_code([Segment("甲\n乙", red), Segment("\u0301", blue)])
    if inline_styles:
        assert after_nl == f'<span style="{red_css}">甲\n乙\u0301</span>'
    else:
        assert after_nl == '<span class="r1">甲\n乙\u0301</span>'


@pytest.mark.parametrize("inline_styles", [False, True])
@pytest.mark.parametrize(
    "control",
    [[], (), [(ControlType.BELL,)]],
)
def test_export_html_filters_controls_before_simplify_and_coalesce(
    monkeypatch: pytest.MonkeyPatch,
    inline_styles: bool,
    control: Sequence[ControlCode],
) -> None:
    """Control segments are filtered before simplify/coalesce/link-grouping."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    red = Style(color="red")
    blue = Style(color="blue")
    link_pair = list(
        Segment.apply_style(
            [Segment("中文"), Segment("加粗", Style(bold=True))],
            style=Style(link="https://example.com"),
        )
    )
    assert link_pair[0].style is not None and link_pair[1].style is not None
    assert link_pair[0].style._link_id == link_pair[1].style._link_id
    ctrl = Segment("CTRL", None, control)

    def _export(segments: list[Segment]) -> str:
        con = _make_recording_console()
        con._record_buffer.extend(segments)
        return con.export_html(inline_styles=inline_styles)

    # 1. Same-style segments around a control merge into a single span
    same_base = _export([Segment("中文", red), Segment("测试", red)])
    same_ctrl = _export([Segment("中文", red), ctrl, Segment("测试", red)])
    assert same_ctrl == same_base
    assert "中文测试" in same_ctrl

    # 2. Split grapheme around a control coalesces into a single span
    graph_base = _export([Segment("👨", red), Segment("\u200d👩", blue)])
    graph_ctrl = _export([Segment("👨", red), ctrl, Segment("\u200d👩", blue)])
    assert graph_ctrl == graph_base
    assert "👨‍👩" in graph_ctrl

    # 3. Multi-styled single link around a control stays one <a>
    link_base = _export(link_pair)
    link_ctrl = _export([link_pair[0], ctrl, link_pair[1]])
    assert link_ctrl == link_base
    assert len(_parse_html(link_ctrl).anchors) == 1

    # 4. Empty non-control segment does not split same-style or grapheme runs
    assert (
        _export([Segment("中文", red), Segment("", blue), Segment("测试", red)])
        == same_base
    )
    assert (
        _export([Segment("👨", red), Segment("", blue), Segment("\u200d👩", blue)])
        == graph_base
    )


@pytest.mark.parametrize("inline_styles", [False, True])
def test_export_html_groups_multi_styled_links_and_keeps_distinct_ids_separate(
    monkeypatch: pytest.MonkeyPatch,
    inline_styles: bool,
) -> None:
    """Contiguous same-(link, _link_id) multi-segment runs share one <a>; distinct _link_ids stay separate."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    url = "https://example.com/文档?a=1&b=2"
    escaped_url = "https://example.com/文档?a=1&amp;b=2"

    # 1. Single multi-styled markup link -> one <a>, plain sub-segments omit <span>
    con = _make_recording_console()
    con.print(f"[link={url}]中文[b]加粗[/b]链接[/link]", end="")
    html = con.export_html(inline_styles=inline_styles)
    parsed = _parse_html(html)
    assert [(dict(attrs)["href"], text) for attrs, text in parsed.anchors] == [
        (url, "中文加粗链接")
    ]
    if inline_styles:
        assert (
            f'<a href="{escaped_url}">中文<span style="font-weight: bold">加粗</span>链接</a>'
            in html
        )
    else:
        assert ".r1 {font-weight: bold}" in html
        assert ".r2" not in html
        assert (
            f'<a href="{escaped_url}">中文<span class="r1">加粗</span>链接</a>' in html
        )

    # 2. Multi-styled single link containing a split ZWJ grapheme across sub-segments
    zwj_link_segs = list(
        Segment.apply_style(
            [Segment("中文👩\u200d"), Segment("💻加粗", Style(bold=True))],
            style=Style(link="https://example.com"),
        )
    )
    assert zwj_link_segs[0].style is not None and zwj_link_segs[1].style is not None
    assert zwj_link_segs[0].style._link_id == zwj_link_segs[1].style._link_id
    con_zwj = _make_recording_console()
    con_zwj._record_buffer.extend(zwj_link_segs)
    html_zwj = con_zwj.export_html(inline_styles=inline_styles, code_format="{code}")
    if inline_styles:
        assert (
            html_zwj
            == '<a href="https://example.com">中文👩‍💻<span style="font-weight: bold">加粗</span></a>'
        )
    else:
        assert (
            html_zwj
            == '<a href="https://example.com">中文👩‍💻<span class="r1">加粗</span></a>'
        )

    # 3. Adjacent multi-styled links with SAME URL but DISTINCT _link_id must NOT merge
    con_distinct = _make_recording_console()
    con_distinct.print(
        "[link=https://a.com]甲[b]乙[/b][/link][link=https://a.com]丙[i]丁[/i][/link]",
        end="",
    )
    html_distinct = con_distinct.export_html(inline_styles=inline_styles)
    parsed_distinct = _parse_html(html_distinct)
    assert [(dict(attrs)["href"], text) for attrs, text in parsed_distinct.anchors] == [
        ("https://a.com", "甲乙"),
        ("https://a.com", "丙丁"),
    ]
    if inline_styles:
        assert (
            '<a href="https://a.com">甲<span style="font-weight: bold">乙</span></a>'
            '<a href="https://a.com">丙<span style="font-style: italic">丁</span></a>'
        ) in html_distinct
    else:
        assert (
            '<a href="https://a.com">甲<span class="r1">乙</span></a>'
            '<a href="https://a.com">丙<span class="r2">丁</span></a>'
        ) in html_distinct

    # 4. Multi-segment link where every sub-segment has empty CSS rule omits all inner <span>s
    empty_css_segs = list(
        Segment.apply_style(
            [Segment("上"), Segment("下", Style(blink=True))],
            style=Style(link="https://a.com"),
        )
    )
    assert empty_css_segs[0].style is not None and empty_css_segs[1].style is not None
    assert empty_css_segs[0].style != empty_css_segs[1].style
    assert empty_css_segs[0].style._link_id == empty_css_segs[1].style._link_id
    assert empty_css_segs[1].style.get_html_style(DEFAULT_TERMINAL_THEME) == ""
    con_meta = _make_recording_console()
    con_meta._record_buffer.extend(empty_css_segs)
    html_meta = con_meta.export_html(inline_styles=inline_styles)
    assert '<a href="https://a.com">上下</a>' in html_meta
    assert "<span" not in html_meta

    # 5. Multiline multi-styled link emits one <a> per line separated by unstyled newline
    con_multi = _make_recording_console()
    con_multi.print("[link=https://a.com]中文[b]加粗\n第二行[/b]链接[/link]", end="")
    html_multi = con_multi.export_html(
        inline_styles=inline_styles, code_format="{code}"
    )
    if inline_styles:
        assert html_multi == (
            '<a href="https://a.com">中文<span style="font-weight: bold">加粗</span></a>\n'
            '<a href="https://a.com"><span style="font-weight: bold">第二行</span>链接</a>'
        )
    else:
        assert html_multi == (
            '<a href="https://a.com">中文<span class="r1">加粗</span></a>\n'
            '<a href="https://a.com"><span class="r1">第二行</span>链接</a>'
        )

    # 6. 1-segment link snapshot parity (matches tests/test_console.py:523,532)
    con_single = _make_recording_console()
    con_single.print("[b][link=https://example.org]Click[/link]")
    html_single = con_single.export_html(
        inline_styles=inline_styles, code_format="{code}"
    )
    if inline_styles:
        assert (
            html_single
            == '<span style="font-weight: bold"><a href="https://example.org">Click</a></span>\n'
        )
    else:
        assert html_single == '<a class="r1" href="https://example.org">Click</a>\n'


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_export_html_cross_segment_graphemes_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch,
    unicode_version: str,
) -> None:
    """export_html coalescing matches split_graphemes across all 21 Unicode versions (4.1.0..17.0.0)."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    red = Style(color="red")
    blue = Style(color="blue")
    red_css = red.get_html_style(DEFAULT_TERMINAL_THEME)
    blue_css = blue.get_html_style(DEFAULT_TERMINAL_THEME)

    cases = [
        *((name, p1, p2) for name, p1, p2, _, _ in _SPLIT_GRAPHEME_CASES),
        ("zwj_after", "👩\u200d", "💻"),
        ("cjk_combining", "中", "\u0301"),
    ]
    for case_name, part1, part2 in cases:
        combined = part1 + part2
        spans, _ = split_graphemes(combined, unicode_version)
        split_idx = 0
        for g_start, g_end, _ in spans:
            if g_start < len(part1):
                split_idx = g_end
            else:
                break
        exp_red = combined[:split_idx]
        exp_blue = combined[split_idx:]

        for inline_styles in (False, True):
            con = _make_recording_console()
            con._record_buffer.extend([Segment(part1, red), Segment(part2, blue)])
            code = con.export_html(inline_styles=inline_styles, code_format="{code}")
            if not exp_blue:
                expected = (
                    f'<span style="{red_css}">{exp_red}</span>'
                    if inline_styles
                    else f'<span class="r1">{exp_red}</span>'
                )
            else:
                expected = (
                    f'<span style="{red_css}">{exp_red}</span>'
                    f'<span style="{blue_css}">{exp_blue}</span>'
                    if inline_styles
                    else f'<span class="r1">{exp_red}</span><span class="r2">{exp_blue}</span>'
                )
            assert code == expected, (case_name, unicode_version, inline_styles, code)

    # Explicit sanity check: RI flag splits on pre-RI Unicode 4.1.0 and coalesces on 17.0.0
    if unicode_version in {"4.1.0", "17.0.0"}:
        con_ri = _make_recording_console()
        con_ri._record_buffer.extend([Segment("🇨", red), Segment("🇳", blue)])
        ri_code = con_ri.export_html(inline_styles=False, code_format="{code}")
        if unicode_version == "4.1.0":
            assert ri_code == '<span class="r1">🇨</span><span class="r2">🇳</span>'
        else:
            assert ri_code == '<span class="r1">🇨🇳</span>'


@pytest.mark.parametrize("inline_styles", [False, True])
def test_export_html_control_and_separator_hard_barriers(
    monkeypatch: pytest.MonkeyPatch,
    inline_styles: bool,
) -> None:
    """C0/DEL/C1 controls and Unicode line/paragraph separators stay outside preceding spans/links."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    red = Style(color="red")
    blue = Style(color="blue")
    bold = Style(bold=True)
    fail_style = Style.parse("white on red")
    red_css = red.get_html_style(DEFAULT_TERMINAL_THEME)
    blue_css = blue.get_html_style(DEFAULT_TERMINAL_THEME)
    fail_css = fail_style.get_html_style(DEFAULT_TERMINAL_THEME)

    def _export_print(markup: str, *, end: str) -> str:
        con = _make_recording_console()
        con.print(markup, end=end)
        return con.export_html(inline_styles=inline_styles, code_format="{code}")

    def _export_code(segments: list[Segment]) -> str:
        con = _make_recording_console()
        con._record_buffer.extend(segments)
        return con.export_html(inline_styles=inline_styles, code_format="{code}")

    # CRLF line endings stay intact outside </span> and </a>
    bold_crlf = _export_print("[b]Hello[/b]", end="\r\n")
    link_crlf = _export_print("[link=https://example.org]Click[/link]", end="\r\n")
    multi_link_crlf = _export_print(
        "[link=https://example.org]Cl[b]ick[/b][/link]", end="\r\n"
    )
    if inline_styles:
        assert bold_crlf == '<span style="font-weight: bold">Hello</span>\r\n'
        assert link_crlf == '<a href="https://example.org">Click</a>\r\n'
        assert (
            multi_link_crlf
            == '<a href="https://example.org">Cl<span style="font-weight: bold">ick</span></a>\r\n'
        )
    else:
        assert bold_crlf == '<span class="r1">Hello</span>\r\n'
        assert link_crlf == '<a class="r1" href="https://example.org">Click</a>\r\n'
        assert (
            multi_link_crlf
            == '<a href="https://example.org">Cl<span class="r1">ick</span></a>\r\n'
        )

    # Trailing tab stays outside </span> and </a>
    fail_tab = _export_print("[white on red]FAIL[/]", end="\t")
    link_tab = _export_print("[link=https://example.org]Click[/link]", end="\t")
    multi_link_tab = _export_print(
        "[link=https://example.org]Cl[b]ick[/b][/link]", end="\t"
    )
    if inline_styles:
        assert fail_tab == f'<span style="{fail_css}">FAIL</span>\t'
        assert link_tab == '<a href="https://example.org">Click</a>\t'
        assert (
            multi_link_tab
            == '<a href="https://example.org">Cl<span style="font-weight: bold">ick</span></a>\t'
        )
    else:
        assert fail_tab == '<span class="r1">FAIL</span>\t'
        assert link_tab == '<a class="r1" href="https://example.org">Click</a>\t'
        assert (
            multi_link_tab
            == '<a href="https://example.org">Cl<span class="r1">ick</span></a>\t'
        )

    # Split ZWJ immediately before/after a tab: tab is never stolen across style boundary,
    # while graphemes before/after tabs still coalesce cleanly.
    zwj_before_tab = _export_code([Segment("👩\u200d", red), Segment("💻\tcol2", blue)])
    zwj_after_tab = _export_code([Segment("col1\t👩\u200d", red), Segment("💻", blue)])
    zwj_across_tab = _export_code(
        [Segment("👩\u200d", red), Segment("\t"), Segment("💻", blue)]
    )
    multi_tab_single = _export_code([Segment("a\tb\tc", red)])
    multi_tab_zwj = _export_code([Segment("a\tb\t👩\u200d", red), Segment("💻", blue)])
    if inline_styles:
        assert (
            zwj_before_tab
            == f'<span style="{red_css}">👩\u200d💻</span><span style="{blue_css}">\tcol2</span>'
        )
        assert zwj_after_tab == f'<span style="{red_css}">col1\t👩\u200d💻</span>'
        assert (
            zwj_across_tab
            == f'<span style="{red_css}">👩\u200d</span>\t<span style="{blue_css}">💻</span>'
        )
        assert multi_tab_single == f'<span style="{red_css}">a\tb\tc</span>'
        assert multi_tab_zwj == f'<span style="{red_css}">a\tb\t👩\u200d💻</span>'
    else:
        assert (
            zwj_before_tab
            == '<span class="r1">👩\u200d💻</span><span class="r2">\tcol2</span>'
        )
        assert zwj_after_tab == '<span class="r1">col1\t👩\u200d💻</span>'
        assert (
            zwj_across_tab
            == '<span class="r1">👩\u200d</span>\t<span class="r2">💻</span>'
        )
        assert multi_tab_single == '<span class="r1">a\tb\tc</span>'
        assert multi_tab_zwj == '<span class="r1">a\tb\t👩\u200d💻</span>'

    # Other C0, DEL, C1 (including NEL), and Unicode Line/Paragraph Separators
    for sep in ("\x00", "\x0b", "\x0c", "\x1b", "\x7f", "\x85", "\u2028", "\u2029"):
        trailing = _export_code([Segment("Hello", bold), Segment(sep)])
        across = _export_code(
            [Segment("👩\u200d", red), Segment(sep), Segment("💻", blue)]
        )
        after_zwj = _export_code(
            [Segment("👩\u200d", red), Segment(f"💻{sep}tail", blue)]
        )
        if inline_styles:
            assert trailing == f'<span style="font-weight: bold">Hello</span>{sep}'
            assert (
                across
                == f'<span style="{red_css}">👩\u200d</span>{sep}<span style="{blue_css}">💻</span>'
            )
            assert (
                after_zwj
                == f'<span style="{red_css}">👩\u200d💻</span><span style="{blue_css}">{sep}tail</span>'
            )
        else:
            assert trailing == f'<span class="r1">Hello</span>{sep}'
            assert (
                across
                == f'<span class="r1">👩\u200d</span>{sep}<span class="r2">💻</span>'
            )
            assert (
                after_zwj
                == f'<span class="r1">👩\u200d💻</span><span class="r2">{sep}tail</span>'
            )


@pytest.mark.parametrize("inline_styles", [False, True])
def test_export_html_multi_styled_link_escapes_special_href_chars(
    inline_styles: bool,
) -> None:
    """Multi-styled link href escapes &, \", <, and > while preserving a single anchor."""
    raw_href = 'https://example.com/p?a=1&b="2"&c=<tag>'
    escaped_href = "https://example.com/p?a=1&amp;b=&quot;2&quot;&amp;c=&lt;tag&gt;"
    segs = list(
        Segment.apply_style(
            [Segment("中文"), Segment("加粗", Style(bold=True))],
            style=Style(link=raw_href),
        )
    )
    con = _make_recording_console()
    con._record_buffer.extend(segs)
    html = con.export_html(inline_styles=inline_styles)
    parsed = _parse_html(html)
    assert [(dict(attrs)["href"], text) for attrs, text in parsed.anchors] == [
        (raw_href, "中文加粗")
    ]
    if inline_styles:
        assert (
            f'<a href="{escaped_href}">中文<span style="font-weight: bold">加粗</span></a>'
            in html
        )
    else:
        assert f'<a href="{escaped_href}">中文<span class="r1">加粗</span></a>' in html


def test_console_input_inherits_markup_false_with_cjk_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Console(markup=False).input keeps bracketed CJK paths literal without MarkupError."""
    prompt = "请输入路径 [/data/中文]: "
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=80,
        force_terminal=False,
        color_system=None,
        highlight=False,
        markup=False,
        _environ={},
    )
    assert console.input(prompt, stream=io.StringIO("ok\n")) == "ok\n"
    assert buf.getvalue() == prompt

    buf_none = io.StringIO()
    console_none = Console(
        file=buf_none,
        width=80,
        force_terminal=False,
        color_system=None,
        highlight=False,
        markup=False,
        _environ={},
    )
    assert console_none.input(prompt, markup=None, stream=io.StringIO("ok\n")) == "ok\n"
    assert buf_none.getvalue() == prompt

    buf_builtin = io.StringIO()
    console_builtin = Console(
        file=buf_builtin,
        width=80,
        force_terminal=False,
        color_system=None,
        highlight=False,
        markup=False,
        _environ={},
    )
    monkeypatch.setattr("builtins.input", lambda: "ok")
    assert console_builtin.input(prompt) == "ok"
    assert buf_builtin.getvalue() == prompt


def test_console_input_inherits_markup_and_emoji_false_including_strict_streams() -> (
    None
):
    """Console.input inherits markup=False and emoji=False, avoiding GBK/ASCII crashes."""
    cjk_prompt = "[bold]提示[/bold] :rocket: "
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=80,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        markup=False,
        emoji=False,
        _environ={},
    )
    assert console.input(cjk_prompt, stream=io.StringIO("ok\n")) == "ok\n"
    assert buf.getvalue() == cjk_prompt

    # Mixed console defaults: each flag is inherited independently
    raw_gbk = io.BytesIO()
    wrapper_gbk = io.TextIOWrapper(raw_gbk, encoding="cp936", errors="strict")
    markup_only = Console(
        file=wrapper_gbk,
        width=80,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        markup=True,
        emoji=False,
        _environ={},
    )
    assert markup_only.input(cjk_prompt, stream=io.StringIO("ok\n")) == "ok\n"
    wrapper_gbk.flush()
    assert raw_gbk.getvalue().decode("cp936") == "\x1b[1m提示\x1b[0m :rocket: "

    emoji_buf = io.StringIO()
    emoji_only = Console(
        file=emoji_buf,
        width=80,
        force_terminal=False,
        color_system=None,
        highlight=False,
        markup=False,
        emoji=True,
        emoji_variant="text",
        _environ={},
    )
    assert (
        emoji_only.input("[/data/中文] :warning: ", stream=io.StringIO("ok\n"))
        == "ok\n"
    )
    assert emoji_buf.getvalue() == "[/data/中文] \u26a0\ufe0e "


@pytest.mark.parametrize(
    ("encoding", "prompt"),
    [
        ("cp936", "[bold]提示[/bold] :rocket: "),
        ("cp936", "请输入路径 [/data/中文]: "),
        ("ascii", "[bold]prompt[/bold] :rocket: "),
    ],
)
def test_console_input_strict_gbk_and_ascii_streams_no_crash(
    encoding: str, prompt: str
) -> None:
    """Console(markup=False, emoji=False).input writes literal prompts on strict GBK/ASCII streams."""
    raw = io.BytesIO()
    wrapper = io.TextIOWrapper(raw, encoding=encoding, errors="strict")
    strict_console = Console(
        file=wrapper,
        width=80,
        force_terminal=False,
        color_system=None,
        highlight=False,
        markup=False,
        emoji=False,
        _environ={},
    )
    assert strict_console.input(prompt, stream=io.StringIO("ok\n")) == "ok\n"
    wrapper.flush()
    assert raw.getvalue().decode(encoding) == prompt


def test_console_input_explicit_per_call_markup_and_emoji_overrides() -> None:
    """Explicit markup=/emoji= kwargs on Console.input override Console defaults."""
    prompt = "[bold]提示[/bold] :rocket: "

    def _make(console_markup: bool, console_emoji: bool) -> tuple[Console, io.StringIO]:
        buf = io.StringIO()
        return (
            Console(
                file=buf,
                width=80,
                force_terminal=True,
                legacy_windows=False,
                color_system="truecolor",
                highlight=False,
                markup=console_markup,
                emoji=console_emoji,
                _environ={},
            ),
            buf,
        )

    con, buf = _make(False, False)
    assert (
        con.input(prompt, markup=True, emoji=True, stream=io.StringIO("ok\n")) == "ok\n"
    )
    assert buf.getvalue() == "\x1b[1m提示\x1b[0m 🚀 "

    # Overriding only one kwarg still inherits the other from Console
    con, buf = _make(False, False)
    assert con.input(prompt, markup=True, stream=io.StringIO("ok\n")) == "ok\n"
    assert buf.getvalue() == "\x1b[1m提示\x1b[0m :rocket: "

    con, buf = _make(False, False)
    assert (
        con.input("[/data/中文] :rocket: ", emoji=True, stream=io.StringIO("ok\n"))
        == "ok\n"
    )
    assert buf.getvalue() == "[/data/中文] 🚀 "

    con, buf = _make(True, True)
    assert (
        con.input(prompt, markup=False, emoji=False, stream=io.StringIO("ok\n"))
        == "ok\n"
    )
    assert buf.getvalue() == prompt

    con, buf = _make(True, True)
    assert (
        con.input(
            "请输入路径 [/data/中文]: ",
            markup=False,
            emoji=False,
            stream=io.StringIO("ok\n"),
        )
        == "ok\n"
    )
    assert buf.getvalue() == "请输入路径 [/data/中文]: "


def test_console_input_default_console_parses_markup_emoji_and_variant() -> None:
    """Default Console() continues parsing markup, emoji, and emoji_variant in input()."""
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=80,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        _environ={},
    )
    assert (
        console.input("[bold]提示[/bold] :rocket: ", stream=io.StringIO("ok\n"))
        == "ok\n"
    )
    assert buf.getvalue() == "\x1b[1m提示\x1b[0m 🚀 "

    variant_buf = io.StringIO()
    variant_console = Console(
        file=variant_buf,
        width=80,
        force_terminal=False,
        color_system=None,
        highlight=False,
        emoji_variant="text",
        _environ={},
    )
    assert variant_console.input(":warning: ", stream=io.StringIO("ok\n")) == "ok\n"
    assert variant_buf.getvalue() == "\u26a0\ufe0e "


@pytest.mark.parametrize(
    ("markup", "emoji"),
    [(False, False), (True, True), (False, True), (True, False)],
)
def test_console_input_text_prompt_untouched_regardless_of_markup_and_emoji(
    markup: bool, emoji: bool
) -> None:
    """Text prompts are rendered verbatim without re-parsing markup or emoji."""
    raw_prompt = "[bold]提示[/bold] [/data/中文] :rocket: "
    prompt = Text(raw_prompt, style="italic")
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=80,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        markup=markup,
        emoji=emoji,
        _environ={},
    )
    assert console.input(prompt, stream=io.StringIO("ok\n")) == "ok\n"
    assert buf.getvalue() == f"\x1b[3m{raw_prompt}\x1b[0m"
    assert prompt.plain == raw_prompt
    assert prompt.spans == []


def test_console_log_markup_false_preserves_literal_brackets_in_child_renderables() -> (
    None
):
    """Per-call Console.log(..., markup=False) disables markup in nested renderables without leaking log.* tags."""
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=100,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=True,
        highlight=True,
        log_time=True,
        log_path=True,
        log_time_format="[TIME]",
        _environ={},
    )
    table = Table(
        "表头 [/tmp/中文]",
        title="标题 [/tmp/中文]",
        caption="说明 [/tmp/中文]",
    )
    table.add_row("单元格 [/tmp/中文]")
    panel = Panel(
        "内容 [/tmp/中文]",
        title="面板标题 [/tmp/中文]",
        subtitle="副标题 [/tmp/中文]",
    )
    rule = Rule("分隔 [/tmp/中文]")
    columns = Columns(["甲 [/tmp/中文]", "乙 [/var/log/测试]"])
    tree = Tree("根节点 [/data/中文] 123", highlight=True)
    tree.add("子节点 [/var/log/中文.log] 456", highlight=False)

    console.log(table, markup=False)
    console.log(panel, markup=False)
    console.log(rule, markup=False)
    console.log(columns, markup=False)
    console.log(tree, markup=False)

    plain = console.export_text(clear=False, styles=False)
    styled = buf.getvalue()

    for expected in (
        "表头 [/tmp/中文]",
        "标题 [/tmp/中文]",
        "说明 [/tmp/中文]",
        "单元格 [/tmp/中文]",
        "内容 [/tmp/中文]",
        "面板标题 [/tmp/中文]",
        "副标题 [/tmp/中文]",
        "分隔 [/tmp/中文]",
        "甲 [/tmp/中文]",
        "乙 [/var/log/测试]",
        "根节点 [/data/中文] 123",
        "子节点 [/var/log/中文.log] 456",
    ):
        assert expected in plain

    # Tree per-node highlight stays intact under markup=False.
    assert "\x1b[1;36m123\x1b[0m" in styled
    assert "\x1b[1;36m456\x1b[0m" not in styled

    # LogRender timestamp style & OSC-8 file:// path link remain intact without leaking raw tags.
    assert "\x1b[2;36m[TIME]\x1b[0m" in styled
    assert "\x1b]8;" in styled
    assert "file://" in styled
    assert "[log.time]" not in plain
    assert "[log.path]" not in plain
    assert "[log.message]" not in plain


def test_console_log_markup_true_override_parses_markup_on_markup_false_console() -> (
    None
):
    """Per-call Console.log(..., markup=True) parses markup in nested renderables when Console(markup=False)."""

    def _log_one(renderable: ConsoleRenderable) -> tuple[str, str]:
        buf = io.StringIO()
        con = Console(
            file=buf,
            width=80,
            record=True,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            markup=False,
            highlight=False,
            log_time=False,
            log_path=False,
            _environ={},
        )
        con.log(renderable, markup=True)
        return con.export_text(styles=False), buf.getvalue()

    table = Table("[bold]表头[/]", title="[bold]标题[/]")
    table.add_row("[bold]单元格[/]")
    cases: list[tuple[ConsoleRenderable, tuple[str, ...]]] = [
        (table, ("表头", "标题", "单元格")),
        (
            Panel("[bold]内容[/]", title="[bold]标题[/]", subtitle="[bold]副标题[/]"),
            ("内容", "标题", "副标题"),
        ),
        (Rule("[bold]中文[/]"), ("中文",)),
        (Columns(["[bold]甲[/]"]), ("甲",)),
    ]
    for renderable, labels in cases:
        plain, styled = _log_one(renderable)
        assert "[bold]" not in plain
        assert "[/]" not in plain
        for label in labels:
            assert label in plain
        assert "\x1b[1m" in styled or "\x1b[1;" in styled


def test_console_log_locals_panel_title_italic_under_per_call_markup_false() -> None:
    """Per-call Console.log(..., log_locals=True, markup=False) keeps italic 'locals' title and literal brackets."""

    def _make_log_console() -> tuple[Console, io.StringIO]:
        stream = io.StringIO()
        return (
            Console(
                file=stream,
                width=80,
                record=True,
                force_terminal=True,
                legacy_windows=False,
                color_system="truecolor",
                markup=True,
                log_time_format="[TIME]",
                log_path=False,
                _environ={},
            ),
            stream,
        )

    def _log_with_override(console: Console) -> None:
        item = "中文变量"
        assert item
        console.log("中文 [/tmp/中文]", log_locals=True, markup=False)

    def _log_table_with_override(console: Console) -> None:
        table = Table("表头 [/tmp/中文]")
        table.add_row("值 [/tmp/中文]")
        console.log(table, log_locals=True, markup=False)

    def _log_reference(console: Console) -> None:
        item = "中文变量"
        assert item
        console.log("中文", log_locals=True)

    con_override, stream_override = _make_log_console()
    con_table, stream_table = _make_log_console()
    con_ref, stream_ref = _make_log_console()

    _log_with_override(con_override)
    _log_table_with_override(con_table)
    _log_reference(con_ref)

    plain = con_override.export_text(styles=False)
    assert "中文 [/tmp/中文]" in plain
    assert " locals " in plain
    assert "[i]locals" not in plain

    top_override = next(
        line for line in stream_override.getvalue().splitlines() if "╭" in line
    )
    top_ref = next(line for line in stream_ref.getvalue().splitlines() if "╭" in line)
    assert "[i]locals" not in top_override
    assert "\x1b[34m \x1b[0m\x1b[3;34mlocals\x1b[0m\x1b[34m \x1b[0m" in top_override
    assert top_override == top_ref

    table_plain = con_table.export_text(styles=False)
    assert "表头 [/tmp/中文]" in table_plain
    assert "值 [/tmp/中文]" in table_plain
    assert "[i]locals" not in table_plain
    table_top = next(
        line for line in stream_table.getvalue().splitlines() if "╭" in line
    )
    assert "\x1b[34m \x1b[0m\x1b[3;34mlocals\x1b[0m\x1b[34m \x1b[0m" in table_top


@pytest.mark.parametrize("console_highlight", [True, False])
@pytest.mark.parametrize("call_highlight", [None, True, False])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(lambda: Rule("状态 100"), id="rule"),
        pytest.param(lambda: Columns(["状态 100"]), id="columns"),
        pytest.param(lambda: Padding("状态 100", 0), id="padding"),
    ],
)
def test_console_log_highlight_propagation_matches_print(
    console_highlight: bool,
    call_highlight: bool | None,
    factory: Callable[[], ConsoleRenderable],
) -> None:
    """Console.log forwards highlight override and console default into LogRender message renderables like print."""
    log_buf = io.StringIO()
    log_console = Console(
        file=log_buf,
        width=60,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=console_highlight,
        log_time=False,
        log_path=False,
        _environ={},
    )
    print_buf = io.StringIO()
    print_console = Console(
        file=print_buf,
        width=60,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=console_highlight,
        _environ={},
    )

    log_console.log(factory(), highlight=call_highlight)
    print_console.print(factory(), highlight=call_highlight)

    expected_hl = console_highlight if call_highlight is None else call_highlight
    assert ("\x1b[1;36m100\x1b[0m" in print_buf.getvalue()) is expected_hl
    assert ("\x1b[1;36m100\x1b[0m" in log_buf.getvalue()) is expected_hl


def test_console_log_highlight_respects_own_highlight_containers() -> None:
    """Containers with explicit highlight attributes (Tree, Panel, Table) keep their own highlight setting in log."""
    for call_highlight in (None, False, True):
        buf = io.StringIO()
        con = Console(
            file=buf,
            width=60,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            highlight=True,
            log_time=False,
            log_path=False,
            _environ={},
        )
        tree_on = Tree("root 100", highlight=True)
        tree_off = Tree("muted 200", highlight=False)
        panel_default = Panel("panel 300")
        table_default = Table("col")
        table_default.add_row("cell 400")

        con.log(
            tree_on,
            tree_off,
            panel_default,
            table_default,
            highlight=call_highlight,
        )
        styled = buf.getvalue()
        assert "\x1b[1;36m100\x1b[0m" in styled
        assert "\x1b[1;36m200\x1b[0m" not in styled
        assert "\x1b[1;36m300\x1b[0m" not in styled
        assert "\x1b[1;36m400\x1b[0m" not in styled


def test_console_log_forwards_options_to_probe_render_hook_and_subclass() -> None:
    """Console.log forwards markup/highlight to child probes, RenderHook outputs, and Console subclasses."""

    class _OptionProbe:
        def __init__(self) -> None:
            self.measure_opts: list[tuple[bool | None, bool | None]] = []
            self.render_opts: list[tuple[bool | None, bool | None]] = []

        def __rich_measure__(
            self, console: Console, options: ConsoleOptions
        ) -> Measurement:
            self.measure_opts.append((options.markup, options.highlight))
            return Measurement(4, 4)

        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            self.render_opts.append((options.markup, options.highlight))
            yield Segment("test")

    class _AppendProbeHook(RenderHook):
        def __init__(self, probe: _OptionProbe) -> None:
            self.probe = probe

        def process_renderables(
            self, renderables: list[ConsoleRenderable]
        ) -> list[ConsoleRenderable]:
            return [*renderables, self.probe]

    for markup_opt, highlight_opt in ((False, True), (True, False), (None, None)):
        child_probe = _OptionProbe()
        hook_probe = _OptionProbe()
        con = Console(
            file=io.StringIO(),
            width=60,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            highlight=False,
            log_time=False,
            log_path=False,
            _environ={},
        )
        con.push_render_hook(_AppendProbeHook(hook_probe))
        con.log(child_probe, markup=markup_opt, highlight=highlight_opt)

        assert hook_probe.render_opts == [(markup_opt, highlight_opt)]
        assert child_probe.measure_opts == [(markup_opt, highlight_opt)]
        expected_child_hl = False if highlight_opt is None else highlight_opt
        assert child_probe.render_opts == [(markup_opt, expected_child_hl)]

    class _SubConsole(Console):
        pass

    sub_buf = io.StringIO()
    sub = _SubConsole(
        file=sub_buf,
        width=60,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=True,
        highlight=False,
        log_time=False,
        log_path=False,
        _environ={},
    )
    sub.log(Rule("中文 [/tmp/中文] 100"), markup=False, highlight=True)
    assert "中文 [/tmp/中文] 100" in sub.export_text(styles=False)
    assert "\x1b[1;36m100\x1b[0m" in sub_buf.getvalue()


def test_export_svg_trailing_crlf_and_tab_not_swallowed_into_styled_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """export_svg keeps trailing \\r/\\t outside preceding styled <text> elements and rects."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    char_width = 12.2

    con_crlf = _make_record_console(width=20)
    con_crlf.print("[b]Hello[/b]", end="\r\n")
    svg_crlf = con_crlf.export_svg(unique_id="svg-crlf")
    texts_crlf = _svg_classed_texts(svg_crlf)
    rules_crlf = {m.group(1): m.group(2) for m in _SVG_CLASS_RULE_RE.finditer(svg_crlf)}
    assert [content for _cls, _x, _tl, content in texts_crlf] == ["Hello", "\r", "\n"]
    hello_cls, cr_cls, nl_cls = (cls for cls, _x, _tl, _content in texts_crlf)
    assert "font-weight: bold" in rules_crlf[hello_cls]
    assert cr_cls == nl_cls
    assert "font-weight: bold" not in rules_crlf[cr_cls]
    _assert_svg_xy(
        [(x, tl) for _cls, x, tl, _content in texts_crlf],
        [(0.0, 5 * char_width), (5 * char_width, 0.0), (20 * char_width, char_width)],
    )

    con_tab = _make_record_console(width=20)
    con_tab.print("[b]Hello[/b]", end="\t")
    svg_tab = con_tab.export_svg(unique_id="svg-tab")
    texts_tab = _svg_classed_texts(svg_tab)
    rules_tab = {m.group(1): m.group(2) for m in _SVG_CLASS_RULE_RE.finditer(svg_tab)}
    assert [content for _cls, _x, _tl, content in texts_tab] == ["Hello", "\t"]
    assert "font-weight: bold" in rules_tab[texts_tab[0][0]]
    assert texts_tab[1][0] != texts_tab[0][0]
    assert "font-weight: bold" not in rules_tab[texts_tab[1][0]]
    _assert_svg_xy(
        [(x, tl) for _cls, x, tl, _content in texts_tab],
        [(0.0, 5 * char_width), (5 * char_width, 0.0)],
    )

    con_bg = _make_record_console(width=20)
    con_bg.print("[bold white on red]FAIL[/]", end="\t")
    svg_bg = con_bg.export_svg(unique_id="svg-bg-tab")
    texts_bg = _svg_classed_texts(svg_bg)
    rules_bg = {m.group(1): m.group(2) for m in _SVG_CLASS_RULE_RE.finditer(svg_bg)}
    assert [content for _cls, _x, _tl, content in texts_bg] == ["FAIL", "\t"]
    assert texts_bg[0][0] != texts_bg[1][0]
    assert "font-weight: bold" in rules_bg[texts_bg[0][0]]
    assert "font-weight: bold" not in rules_bg[texts_bg[1][0]]
    _assert_svg_xy(
        [(x, tl) for _cls, x, tl, _content in texts_bg],
        [(0.0, 4 * char_width), (4 * char_width, 0.0)],
    )
    _assert_svg_rects(svg_bg, [("#cc555a", 0.0, 4 * char_width)])


def test_export_svg_multi_barrier_middle_segment_cell_widths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Middle non-barrier slices in multi-barrier segments keep exact SVG cell widths (not 0)."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    char_width = 12.2
    red = Style(color="red")
    blue = Style(color="blue")

    con = _make_record_console(width=20)
    con._record_buffer.extend(
        [Segment("中文\t测试\t结束", red), Segment("!", blue), Segment("\n")]
    )
    svg = con.export_svg(unique_id="svg-multi-cjk")
    texts = _svg_classed_texts(svg)
    assert [content for _cls, _x, _tl, content in texts] == [
        "中文",
        "\t",
        "测试",
        "\t",
        "结束",
        "!",
        "\n",
    ]
    red_cls = texts[0][0]
    assert all(cls == red_cls for cls, _x, _tl, _content in texts[:5])
    assert texts[5][0] != red_cls
    _assert_svg_xy(
        [(x, tl) for _cls, x, tl, _content in texts],
        [
            (0.0, 4 * char_width),
            (4 * char_width, 0.0),
            (4 * char_width, 4 * char_width),
            (8 * char_width, 0.0),
            (8 * char_width, 4 * char_width),
            (12 * char_width, char_width),
            (20 * char_width, char_width),
        ],
    )

    con_ascii = _make_record_console(width=10)
    con_ascii._record_buffer.extend([Segment("a\tb\tc", red), Segment("!", blue)])
    svg_ascii = con_ascii.export_svg(unique_id="svg-multi-ascii")
    texts_ascii = _svg_classed_texts(svg_ascii)
    assert [content for _cls, _x, _tl, content in texts_ascii] == [
        "a",
        "\t",
        "b",
        "\t",
        "c",
        "!",
    ]
    _assert_svg_xy(
        [(x, tl) for _cls, x, tl, _content in texts_ascii],
        [
            (0.0, char_width),
            (char_width, 0.0),
            (char_width, char_width),
            (2 * char_width, 0.0),
            (2 * char_width, char_width),
            (3 * char_width, char_width),
        ],
    )

    # Direct _iter_coalesced_runs edge cases: width is None on split pieces & controls flush runs.
    assert list(rich_console._iter_coalesced_runs([Segment("\t", red)], "17.0.0")) == [
        ("\t", red, None)
    ]
    assert list(
        rich_console._iter_coalesced_runs([Segment("\r\n", red)], "17.0.0")
    ) == [("\r\n", red, None)]
    assert list(rich_console._iter_coalesced_runs([Segment("a\t", red)], "17.0.0")) == [
        ("a", red, None),
        ("\t", red, None),
    ]
    assert list(rich_console._iter_coalesced_runs([Segment("\ta", red)], "17.0.0")) == [
        ("\t", red, None),
        ("a", red, None),
    ]
    assert list(
        rich_console._iter_coalesced_runs([Segment("中文\t测试\r\n", red)], "17.0.0")
    ) == [
        ("中文", red, None),
        ("\t", red, None),
        ("测试", red, None),
        ("\r\n", red, None),
    ]
    ctrl_empty = Segment("", None, ((ControlType.BELL,),))
    ctrl_text = Segment("\x07", None, ((ControlType.BELL,),))
    assert list(
        rich_console._iter_coalesced_runs(
            [Segment("👨", red), ctrl_empty, Segment("\u200d👩", blue)], "17.0.0"
        )
    ) == [("👨", red, None), ("\u200d👩", blue, None)]
    assert list(
        rich_console._iter_coalesced_runs(
            [Segment("👨", red), ctrl_text, Segment("\u200d👩", blue)], "17.0.0"
        )
    ) == [("👨", red, None), ("\x07", None, None), ("\u200d👩", blue, None)]


@pytest.mark.parametrize(
    "sep",
    [
        "\x00",
        "\x07",
        "\x0b",
        "\x0c",
        "\r",
        "\t",
        "\x1b",
        "\x7f",
        "\x85",
        "\x9b",
        "\u2028",
        "\u2029",
    ],
)
def test_export_svg_control_and_separator_hard_barriers(
    monkeypatch: pytest.MonkeyPatch,
    sep: str,
) -> None:
    """C0, DEL, C1, and Unicode line/paragraph separators stay separate unstyled SVG <text> nodes."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    char_width = 12.2
    bold = Style(bold=True)
    red = Style(color="red")
    blue = Style(color="blue")

    con = _make_record_console(width=12)
    con._record_buffer.extend([Segment("Hello", bold), Segment(sep), Segment("\n")])
    svg = con.export_svg(unique_id="svg-sep")
    texts = _svg_classed_texts(svg)
    rules = {m.group(1): m.group(2) for m in _SVG_CLASS_RULE_RE.finditer(svg)}
    assert [content for _cls, _x, _tl, content in texts] == ["Hello", sep, "\n"]
    assert "font-weight: bold" in rules[texts[0][0]]
    assert texts[1][0] == texts[2][0]
    assert "font-weight: bold" not in rules[texts[1][0]]
    _assert_svg_xy(
        [(x, tl) for _cls, x, tl, _content in texts],
        [(0.0, 5 * char_width), (5 * char_width, 0.0), (12 * char_width, char_width)],
    )

    con_zwj = _make_record_console(width=12)
    con_zwj._record_buffer.extend(
        [Segment("👨\u200d", red), Segment(sep), Segment("👩", blue), Segment("\n")]
    )
    svg_zwj = con_zwj.export_svg(unique_id="svg-sep-zwj")
    texts_zwj = _svg_classed_texts(svg_zwj)
    assert [content for _cls, _x, _tl, content in texts_zwj] == [
        "👨\u200d",
        sep,
        "👩",
        "\n",
    ]
    assert texts_zwj[1][0] == texts_zwj[3][0]
    assert texts_zwj[0][0] != texts_zwj[1][0]
    assert texts_zwj[2][0] != texts_zwj[1][0]


@pytest.mark.parametrize("barrier", ["\r", "\t"])
@pytest.mark.parametrize(
    "case_name,part1,part2,expected_glyph,expected_cells",
    _SPLIT_GRAPHEME_CASES,
)
def test_export_svg_cross_segment_grapheme_coalescing_adjacent_to_barriers(
    monkeypatch: pytest.MonkeyPatch,
    barrier: str,
    case_name: str,
    part1: str,
    part2: str,
    expected_glyph: str,
    expected_cells: int,
) -> None:
    """Cross-segment graphemes still coalesce right before/after barriers, never across them."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    char_width = 12.2
    red = Style(color="red")
    blue = Style(color="blue")

    # Before barrier: parts[0] joins pending run before flushing, barrier keeps blue style.
    con_before = _make_record_console(width=10)
    con_before._record_buffer.extend(
        [Segment(part1, red), Segment(f"{part2}{barrier}Z", blue), Segment("\n")]
    )
    svg_before = con_before.export_svg(unique_id=f"svg-before-{case_name}")
    texts_before = _svg_classed_texts(svg_before)
    rules_before = {
        m.group(1): m.group(2) for m in _SVG_CLASS_RULE_RE.finditer(svg_before)
    }
    assert [content for _cls, _x, _tl, content in texts_before] == [
        expected_glyph,
        barrier,
        "Z",
        "\n",
    ]
    assert "fill: #cc555a" in rules_before[texts_before[0][0]]
    assert texts_before[1][0] == texts_before[2][0]
    assert texts_before[1][0] != texts_before[0][0]
    _assert_svg_xy(
        [(x, tl) for _cls, x, tl, _content in texts_before],
        [
            (0.0, expected_cells * char_width),
            (expected_cells * char_width, 0.0),
            (expected_cells * char_width, char_width),
            (10 * char_width, char_width),
        ],
    )

    # After barrier: parts[-1] starts a new pending run and coalesces with next segment.
    con_after = _make_record_console(width=10)
    con_after._record_buffer.extend(
        [Segment(f"A{barrier}{part1}", red), Segment(part2, blue), Segment("\n")]
    )
    svg_after = con_after.export_svg(unique_id=f"svg-after-{case_name}")
    texts_after = _svg_classed_texts(svg_after)
    assert [content for _cls, _x, _tl, content in texts_after] == [
        "A",
        barrier,
        expected_glyph,
        "\n",
    ]
    assert texts_after[0][0] == texts_after[1][0] == texts_after[2][0]
    assert texts_after[0][0] != texts_after[3][0]
    _assert_svg_xy(
        [(x, tl) for _cls, x, tl, _content in texts_after],
        [
            (0.0, char_width),
            (char_width, 0.0),
            (char_width, expected_cells * char_width),
            (10 * char_width, char_width),
        ],
    )

    # Across barrier: barrier stays unstyled and prevents joining part1 with part2.
    con_across = _make_record_console(width=10)
    con_across._record_buffer.extend(
        [Segment(part1, red), Segment(barrier), Segment(part2, blue), Segment("\n")]
    )
    svg_across = con_across.export_svg(unique_id=f"svg-across-{case_name}")
    texts_across = _svg_classed_texts(svg_across)
    assert [content for _cls, _x, _tl, content in texts_across] == [
        part1,
        barrier,
        part2,
        "\n",
    ]
    assert texts_across[1][0] == texts_across[3][0]
    assert texts_across[0][0] != texts_across[1][0]
    assert texts_across[2][0] != texts_across[1][0]


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_export_svg_barriers_across_unicode_versions(
    monkeypatch: pytest.MonkeyPatch,
    unicode_version: str,
) -> None:
    """SVG barrier splitting keeps \\r/\\t detached with exact x alignment across all Unicode versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    char_width = 12.2
    red = Style(color="red")
    blue = Style(color="blue")

    con = _make_record_console(width=12)
    con._record_buffer.extend(
        [Segment("🇨", red), Segment("🇳\t", blue), Segment("X"), Segment("\n")]
    )
    svg = con.export_svg(unique_id=f"svg-v-{unicode_version}")
    texts = _svg_classed_texts(svg)
    expected_flag_cells = Segment.get_line_length(
        [Segment("🇨", red), Segment("🇳", blue)]
    )
    assert texts[-3][3] == "\t"
    assert texts[-3][0] != texts[0][0]
    assert texts[-3][1] == pytest.approx(expected_flag_cells * char_width)
    assert texts[-3][2] == pytest.approx(0.0)
    assert texts[-2][3] == "X"
    assert texts[-2][1] == pytest.approx(expected_flag_cells * char_width)
    assert texts[-2][2] == pytest.approx(char_width)
    assert texts[-1][3] == "\n"
    assert texts[-1][1] == pytest.approx(12 * char_width)


# ---------------------------------------------------------------------------
# Console.render_lines & Screen OSC-8 _link_id unification regression tests
# ---------------------------------------------------------------------------


def _collect_linked_ids(
    lines: Sequence[Sequence[Segment]],
) -> list[tuple[str, str | None, str]]:
    """Return (text, link, _link_id) for all non-control non-newline styled segments."""
    out: list[tuple[str, str | None, str]] = []
    for line in lines:
        for seg in line:
            if seg.control is None and seg.style is not None:
                out.append((seg.text, seg.style.link, seg.style._link_id))
    return out


@pytest.mark.parametrize("pad", [False, True])
@pytest.mark.parametrize("new_lines", [False, True])
@pytest.mark.parametrize("height", [None, 0, -1, 4])
def test_render_lines_osc8_unifies_content_padding_and_extra_lines(
    pad: bool, new_lines: bool, height: int | None
) -> None:
    """Linked outer style shares one fresh _link_id across content, h-pad, and vertical extra_lines."""
    console = _make_console(width=10)
    opts = console.options.update(
        width=8,
        height=None if height is None else height,
        justify="default",
        overflow="fold",
    )
    if height == -1:
        opts = opts.update_height(-1)
    linked = Style(color="cyan", link="https://example.com")
    orig_id = linked._link_id

    lines = console.render_lines(
        Text("hi\n中"), opts, style=linked, pad=pad, new_lines=new_lines
    )

    if height in (0, -1):
        assert lines == []
        assert linked._link_id == orig_id
        return

    expected_count = 4 if height == 4 else 2
    assert len(lines) == expected_count
    # Returned line lists must be distinct (no pad_line * extra_lines aliasing).
    assert len({id(line) for line in lines}) == len(lines)

    for line in lines:
        if new_lines:
            assert line[-1] == Segment("\n")
            assert line[-1].style is None
            assert line[-1].control is None
        else:
            assert all(seg.text != "\n" for seg in line)

    styled = _collect_linked_ids(lines)
    assert styled
    assert all(url == "https://example.com" for _txt, url, _lid in styled)
    link_ids = {lid for _txt, _url, lid in styled}
    assert len(link_ids) == 1
    unified_id = next(iter(link_ids))
    assert unified_id and unified_id != orig_id

    # Rendered ANSI output must emit only that single unified OSC-8 link id.
    rendered = console._render_buffer([seg for line in lines for seg in line])
    osc8_ids = set(_OSC8_ID_RE.findall(rendered))
    assert osc8_ids == {unified_id}


@pytest.mark.parametrize("pad", [False, True])
@pytest.mark.parametrize("new_lines", [False, True])
def test_render_lines_osc8_ended_false_and_newline_only_lines(
    pad: bool, new_lines: bool
) -> None:
    """ended=False lines gain no spurious newline; newline-only lines keep unstyled '\\n'."""
    console = _make_console(width=10)
    linked = Style(link="https://example.com")

    # ended=False (Text(..., end="")) with extra vertical lines.
    opts_h3 = console.options.update(width=6, height=3, justify="default")
    lines_no_end = console.render_lines(
        Text("hi", end=""), opts_h3, style=linked, pad=pad, new_lines=new_lines
    )
    assert len(lines_no_end) == 3
    assert len({id(line) for line in lines_no_end}) == 3
    # First line was not newline-terminated so even with new_lines=True it has no trailing '\n'.
    assert lines_no_end[0][-1].text != "\n"
    if pad:
        assert [seg.text for seg in lines_no_end[0]] == ["hi", "    "]
    else:
        assert [seg.text for seg in lines_no_end[0]] == ["hi"]
    # Extra vertical lines follow new_lines.
    for extra in lines_no_end[1:]:
        if new_lines:
            assert extra[-1] == Segment("\n")
            assert extra[-1].style is None
            assert [seg.text for seg in extra[:-1]] == ["      "]
        else:
            assert [seg.text for seg in extra] == ["      "]
    ids_no_end = {lid for _txt, _url, lid in _collect_linked_ids(lines_no_end)}
    assert len(ids_no_end) == 1
    assert next(iter(ids_no_end)) != linked._link_id

    # Newline-only empty line (Segments([Segment("\n")])) + content line.
    opts_none = console.options.update(width=6, height=None, justify="default")
    lines_nl = console.render_lines(
        Segments([Segment("\n"), Segment("ok\n")]),
        opts_none,
        style=linked,
        pad=pad,
        new_lines=new_lines,
    )
    assert len(lines_nl) == 2
    if not pad and new_lines:
        assert lines_nl[0] == [Segment("\n")]
        assert lines_nl[0][0].style is None
    elif not pad and not new_lines:
        assert lines_nl[0] == []
    else:
        assert lines_nl[0][0].text == "      "
        if new_lines:
            assert lines_nl[0][-1] == Segment("\n")
            assert lines_nl[0][-1].style is None
    ids_nl = {lid for _txt, _url, lid in _collect_linked_ids(lines_nl)}
    assert len(ids_nl) == 1
    assert next(iter(ids_nl)) != linked._link_id


@pytest.mark.parametrize("pad", [False, True])
@pytest.mark.parametrize("new_lines", [False, True])
def test_render_lines_osc8_width_zero_edge_cases(pad: bool, new_lines: bool) -> None:
    """width=0 returns [] for height=None and fresh unified empty lines for height=2."""
    console = _make_console(width=10)
    linked = Style(link="https://example.com")

    opts_w0_none = console.options.update(width=0, height=None)
    assert (
        console.render_lines(
            Text("hi"), opts_w0_none, style=linked, pad=pad, new_lines=new_lines
        )
        == []
    )

    opts_w0_h2 = console.options.update(width=0, height=2)
    text_w0_h2 = console.render_lines(
        Text("hi"), opts_w0_h2, style=linked, pad=pad, new_lines=new_lines
    )
    assert len(text_w0_h2) == 2
    assert text_w0_h2[0] is not text_w0_h2[1]
    for line in text_w0_h2:
        assert line[0].text == ""
        assert line[0].style is not None
        assert line[0].style.link == "https://example.com"
        if new_lines:
            assert line[-1] == Segment("\n")
            assert line[-1].style is None
        else:
            assert len(line) == 1
    ids_text = {lid for _txt, _url, lid in _collect_linked_ids(text_w0_h2)}
    assert len(ids_text) == 1
    assert next(iter(ids_text)) != linked._link_id


def test_render_lines_osc8_inner_links_win_and_inline_runs_unify() -> None:
    """Inner distinct/identical-URL links keep their own _link_id; unlinked inline runs share outer _link_id."""
    console = _make_console(width=20)
    opts = console.options.update(width=16, height=4, justify="default")
    outer = Style(color="cyan", link="https://outer.example")
    inner_distinct = Style(color="yellow", link="https://inner.example")
    inner_same_url = Style(underline=True, link="https://outer.example")

    text = Text()
    text.append("plain ")
    text.append("BOLD", style=Style(bold=True, color="red"))
    text.append("\n")
    text.append("IN1", style=inner_distinct)
    text.append(" ")
    text.append("SAME", style=inner_same_url)

    lines = console.render_lines(text, opts, style=outer, pad=True, new_lines=True)
    assert len(lines) == 4

    by_text: dict[str, Style] = {}
    outer_pad_ids: set[str] = set()
    for line in lines:
        assert line[-1] == Segment("\n")
        assert line[-1].style is None
        for seg in line[:-1]:
            assert seg.style is not None
            if seg.text.strip():
                by_text[seg.text] = seg.style
            else:
                assert seg.style.link == "https://outer.example"
                outer_pad_ids.add(seg.style._link_id)

    assert len(outer_pad_ids) == 1
    outer_unified_id = next(iter(outer_pad_ids))
    assert outer_unified_id != outer._link_id

    # Plain and unlinked bold/red runs unify with horizontal + vertical padding.
    assert by_text["plain "].link == "https://outer.example"
    assert by_text["plain "]._link_id == outer_unified_id
    assert by_text["BOLD"].bold is True
    assert by_text["BOLD"].color == Color.parse("red")
    assert by_text["BOLD"].link == "https://outer.example"
    assert by_text["BOLD"]._link_id == outer_unified_id

    # Inner links win both for distinct URL and identical URL (not overwritten by outer_unified_id).
    assert by_text["IN1"].link == "https://inner.example"
    assert by_text["IN1"]._link_id
    assert by_text["IN1"]._link_id not in {outer._link_id, outer_unified_id}

    assert by_text["SAME"].link == "https://outer.example"
    assert by_text["SAME"]._link_id
    assert by_text["SAME"]._link_id not in {
        outer._link_id,
        outer_unified_id,
        by_text["IN1"]._link_id,
    }

    # Raw inner Segments preserve exact inner _link_id verbatim across multi-line split + outer padding.
    raw_lines = console.render_lines(
        Segments(
            [
                Segment("IN1\n", inner_distinct),
                Segment("SAME", inner_same_url),
                Segment(" "),
                Segment("B\n", Style(bold=True)),
            ]
        ),
        opts,
        style=outer,
        pad=True,
        new_lines=True,
    )
    assert len(raw_lines) == 4
    assert raw_lines[0][0].style is not None
    assert raw_lines[0][0].style.link == "https://inner.example"
    assert raw_lines[0][0].style._link_id == inner_distinct._link_id
    assert raw_lines[1][0].style is not None
    assert raw_lines[1][0].style.link == "https://outer.example"
    assert raw_lines[1][0].style._link_id == inner_same_url._link_id
    raw_outer_ids = {
        seg.style._link_id
        for line in raw_lines
        for seg in line[:-1]
        if seg.text not in {"IN1", "SAME"} and seg.style is not None
    }
    assert len(raw_outer_ids) == 1
    assert next(iter(raw_outer_ids)) not in {
        outer._link_id,
        inner_distinct._link_id,
        inner_same_url._link_id,
    }

    # Multi-line wrapped inner link keeps its inner _link_id on every line while padding shares outer _link_id.
    wrap_opts = console.options.update(
        width=6, height=4, justify="default", overflow="fold"
    )
    wrapped_inner = Text("中文测试示例", style=inner_distinct)
    w_lines = console.render_lines(
        wrapped_inner, wrap_opts, style=outer, pad=True, new_lines=False
    )
    assert len(w_lines) == 4
    w_inner_ids = {
        seg.style._link_id
        for line in w_lines[:2]
        for seg in line
        if seg.text.strip() and seg.style is not None
    }
    w_outer_pad_ids = {
        seg.style._link_id
        for line in w_lines
        for seg in line
        if not seg.text.strip() and seg.style is not None
    }
    assert w_inner_ids and all(w_inner_ids)
    assert len(w_outer_pad_ids) == 1
    assert next(iter(w_outer_pad_ids)) not in (w_inner_ids | {outer._link_id})


def test_render_lines_osc8_reused_style_fresh_ids_no_mutation_and_empty_link() -> None:
    """Reused linked Style allocates fresh per-call ids without mutating Style or Style._add; link='' stays unlinked."""
    console = _make_console(width=12)
    opts = console.options.update(width=8, height=3, justify="default")
    linked = Style(color="cyan", link="https://example.com")
    bold = Style(bold=True)
    orig_id = linked._link_id
    cached_add_before = linked._add(bold)
    cached_add_id_before = cached_add_before._link_id

    per_call_ids: list[str] = []
    for label in ("a", "b", "c"):
        lines = console.render_lines(
            Text(label), opts, style=linked, pad=True, new_lines=False
        )
        ids = {lid for _txt, _url, lid in _collect_linked_ids(lines)}
        assert len(ids) == 1
        call_id = next(iter(ids))
        assert call_id != orig_id
        per_call_ids.append(call_id)

    assert len(set(per_call_ids)) == 3
    assert linked._link_id == orig_id
    assert linked._add(bold) is cached_add_before
    assert cached_add_before._link_id == cached_add_id_before

    # Style(link="") and Style(color="red", link="") have has_link=False.
    slow = _make_slow_console(width=12)
    for empty_link_style in (Style(link=""), Style(color="red", link="")):
        assert not empty_link_style._link
        for h in (None, 3):
            opts_e = console.options.update(width=8, height=h, justify="default")
            fast_lines = console.render_lines(
                "中文", opts_e, style=empty_link_style, pad=True, new_lines=True
            )
            slow_lines = slow.render_lines(
                "中文", opts_e, style=empty_link_style, pad=True, new_lines=True
            )
            assert fast_lines == slow_lines
            for line in fast_lines:
                for seg in line:
                    if seg.style is not None:
                        assert seg.style._link_id == ""


def test_render_lines_osc8_wide_cjk_fullwidth_zwj_wrap_and_crop() -> None:
    """Wide CJK, fullwidth ——/……, and ZWJ emoji wrapping and cropping unify OSC-8 _link_id with exact cell width."""
    console = _make_console(width=12)
    linked = Style(color="green", link="https://wide.example")
    sample = "中文测试——……👨‍👩‍👧‍👦🎉"

    # 1. Wrapping across narrow odd width with extra vertical lines.
    opts_wrap = console.options.update(
        width=7, height=6, justify="default", overflow="fold"
    )
    wrapped = console.render_lines(
        Text(sample, style="bold"), opts_wrap, style=linked, pad=True, new_lines=True
    )
    assert len(wrapped) == 6
    ids_wrap = {lid for _txt, _url, lid in _collect_linked_ids(wrapped)}
    assert len(ids_wrap) == 1
    assert next(iter(ids_wrap)) != linked._link_id
    for line in wrapped:
        assert line[-1] == Segment("\n")
        assert line[-1].style is None
        assert Segment.get_line_length(line[:-1]) == 7

    # 2. Hard cropping via split_and_crop_lines on raw wide/ZWJ segments (mid-glyph boundary).
    opts_crop = console.options.update(width=5, height=3, justify="default")
    raw_wide = Segments(
        [
            Segment("中文——……\n", Style(bold=True)),
            Segment("a👨‍👩‍👧‍👦中\n"),
        ]
    )
    cropped = console.render_lines(
        raw_wide, opts_crop, style=linked, pad=True, new_lines=False
    )
    assert len(cropped) == 3
    ids_crop = {lid for _txt, _url, lid in _collect_linked_ids(cropped)}
    assert len(ids_crop) == 1
    assert next(iter(ids_crop)) != linked._link_id
    for line in cropped:
        assert Segment.get_line_length(line) == 5


@pytest.mark.parametrize("application_mode", [False, True])
def test_screen_osc8_unified_link_id_and_fresh_per_render(
    application_mode: bool,
) -> None:
    """Screen with linked style unifies OSC-8 _link_id across content, h-pad, and vertical extra lines."""
    console = Console(
        file=io.StringIO(),
        width=12,
        height=4,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        _environ={},
    )
    opts = console.options
    linked = Style(color="cyan", link="https://example.com")
    orig_id = linked._link_id
    screen = Screen(Text("中文内容"), style=linked, application_mode=application_mode)

    expected_sep = Segment("\n\r") if application_mode else Segment("\n")
    per_render_ids: list[str] = []
    for _ in range(2):
        segs = list(console.render(screen, opts))
        seps = [s for s in segs if s == expected_sep]
        assert len(seps) == 3
        assert all(s.style is None for s in seps)

        styled = [s for s in segs if s != expected_sep]
        assert styled
        assert any("中文内容" in s.text for s in styled)
        assert all(
            s.style is not None and s.style.link == "https://example.com"
            for s in styled
        )
        ids = {s.style._link_id for s in styled if s.style is not None}
        assert len(ids) == 1
        uid = next(iter(ids))
        assert uid and uid != orig_id
        per_render_ids.append(uid)

        rendered = console._render_buffer(segs)
        assert set(_OSC8_ID_RE.findall(rendered)) == {uid}

    assert per_render_ids[0] != per_render_ids[1]
    assert linked._link_id == orig_id

    # String style specification ("link https://example.com") also unifies cleanly.
    screen_str = Screen(
        Text("中文内容"),
        style="link https://example.com",
        application_mode=application_mode,
    )
    segs_str = list(console.render(screen_str, opts))
    rendered_str = console._render_buffer(segs_str)
    osc8_ids_str = set(_OSC8_ID_RE.findall(rendered_str))
    assert len(osc8_ids_str) == 1


@pytest.mark.parametrize("pad", [False, True])
@pytest.mark.parametrize("new_lines", [False, True])
@pytest.mark.parametrize("ended", [False, True])
def test_render_lines_osc8_preserves_control_segments_including_newline_text(
    pad: bool, new_lines: bool, ended: bool
) -> None:
    """Control segments (even with text == '\\n') are kept with style=None and never mistaken for trailing '\\n'."""
    console = _make_console(width=10)
    opts = console.options.update(width=6, height=3, justify="default")
    linked = Style(color="magenta", link="https://ctrl.example")
    bell = ((ControlType.BELL,),)

    raw: list[Segment] = [Segment("中"), Segment("\n", Style(color="red"), bell)]
    if ended:
        raw.append(Segment("\n"))

    lines = console.render_lines(
        Segments(raw), opts, style=linked, pad=pad, new_lines=new_lines
    )
    assert len(lines) == 3

    ctrl_segs = [seg for seg in lines[0] if seg.control is not None]
    assert ctrl_segs == [Segment("\n", None, bell)]
    if not pad and not ended:
        assert lines[0][-1] == Segment("\n", None, bell)

    if ended and new_lines:
        assert lines[0][-1] == Segment("\n")
        assert lines[0][-1].control is None
        assert lines[0][-1].style is None
    else:
        assert not (lines[0][-1].text == "\n" and lines[0][-1].control is None)

    ids = {lid for _txt, _url, lid in _collect_linked_ids(lines)}
    assert len(ids) == 1
    assert next(iter(ids)) != linked._link_id


@pytest.mark.parametrize(
    "style",
    [
        None,
        Style.null(),
        Style(color="red"),
        Style(link=""),
        Style(color="blue", link=""),
    ],
)
@pytest.mark.parametrize("pad", [False, True])
@pytest.mark.parametrize("new_lines", [False, True])
@pytest.mark.parametrize("height", [None, 0, 3])
def test_render_lines_unlinked_styles_exact_segment_identity(
    style: Style | None, pad: bool, new_lines: bool, height: int | None
) -> None:
    """Unlinked styles remain segment-for-segment identical between Console and _ForcedSlowConsole."""
    fast = _make_console(width=10)
    slow = _make_slow_console(width=10)
    opts = fast.options.update(width=8, height=height, justify="default")

    for renderable in ("中文🚀", "", Text("中文\n👨‍👩‍👧‍👦"), Text("hi", end="")):
        fast_lines = fast.render_lines(
            renderable, opts, style=style, pad=pad, new_lines=new_lines
        )
        slow_lines = slow.render_lines(
            renderable, opts, style=style, pad=pad, new_lines=new_lines
        )
        assert fast_lines == slow_lines
        for fl, sl in zip(fast_lines, slow_lines):
            for fs, ss in zip(fl, sl):
                assert (fs.style is None) == (ss.style is None)


# ---------------------------------------------------------------------------
# Console.print & Console.out OSC-8 _link_id unification regression tests (#47)
# ---------------------------------------------------------------------------


def _make_print_osc8_console(
    width: int = 20,
    *,
    highlight: bool = False,
    markup: bool = True,
    force_terminal: bool = True,
    color_system: Literal["auto", "standard", "256", "truecolor", "windows"] | None = (
        "truecolor"
    ),
) -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    con = Console(
        file=buf,
        width=width,
        height=25,
        force_terminal=force_terminal,
        legacy_windows=False,
        color_system=color_system,
        highlight=highlight,
        markup=markup,
        record=True,
        _environ={},
    )
    return con, buf


def _assert_unified_print_osc8(
    console: Console,
    rendered: str,
    *,
    expected_url: str,
    min_newlines: int,
    orig_id: str | None = None,
) -> str:
    """Assert all non-newline content segments share one fresh _link_id and newlines are unstyled."""
    segs = list(console._record_buffer)
    newlines = [s for s in segs if s.control is None and s.text == "\n"]
    assert len(newlines) >= min_newlines
    assert all(s.style is None for s in newlines)

    content = [s for s in segs if s.control is None and s.text != "\n"]
    assert content
    assert all(s.style is not None and s.style.link == expected_url for s in content)
    ids = {s.style._link_id for s in content if s.style is not None}
    assert len(ids) == 1
    uid = next(iter(ids))
    assert uid
    if orig_id is not None:
        assert uid != orig_id

    assert set(_OSC8_ID_RE.findall(rendered)) == {uid}
    # Newlines must never appear inside an open OSC-8 hyperlink sequence.
    assert "\n\x1b]8;;\x1b\\" not in rendered
    return uid


def test_console_print_osc8_wrapped_cjk_emoji_unifies_link_id() -> None:
    """Wrapped CJK/emoji string in Console.print(..., style='link ...') unifies OSC-8 _link_id."""
    con, buf = _make_print_osc8_console(width=10)
    con.print("中文链接标题很长需要换行 👨‍👩‍👧‍👦", style="link https://example.com")
    rendered = buf.getvalue()

    _assert_unified_print_osc8(
        con,
        rendered,
        expected_url="https://example.com",
        min_newlines=3,
    )
    plain_lines = con.export_text(styles=False).splitlines()
    assert len(plain_lines) >= 3
    assert "".join(plain_lines) == "中文链接标题很长需要换行 👨‍👩‍👧‍👦"


@pytest.mark.parametrize(
    "crop,soft_wrap,no_wrap,overflow,text",
    [
        (True, None, None, None, "第一行\n第二行\n第三行"),
        (False, None, None, None, "第一行\n第二行\n第三行"),
        (True, True, None, None, "第一行超长内容不换行\n第二行超长内容不换行"),
        (
            True,
            None,
            True,
            "ignore",
            "第一行超长中文会被裁切\n第二行👨‍👩‍👧‍👦超长也会裁切",
        ),
    ],
)
def test_console_print_and_out_osc8_multiline_modes(
    crop: bool,
    soft_wrap: bool | None,
    no_wrap: bool | None,
    overflow: OverflowMethod | None,
    text: str,
) -> None:
    """Explicit multi-line output unifies OSC-8 _link_id across crop/soft_wrap/no_wrap and Console.out."""
    con, buf = _make_print_osc8_console(width=10)
    con.print(
        text,
        style="link https://example.com",
        crop=crop,
        soft_wrap=soft_wrap,
        no_wrap=no_wrap,
        overflow=overflow,
    )
    _assert_unified_print_osc8(
        con,
        buf.getvalue(),
        expected_url="https://example.com",
        min_newlines=2,
    )

    # Console.out delegates to Console.print(..., crop=False) and must also unify _link_id.
    out_con, out_buf = _make_print_osc8_console(width=10)
    out_con.out("第一行\n第二行", style="link https://example.com")
    _assert_unified_print_osc8(
        out_con,
        out_buf.getvalue(),
        expected_url="https://example.com",
        min_newlines=2,
    )
    assert out_con.export_text(styles=False) == "第一行\n第二行\n"


def test_console_print_osc8_multiple_objects_and_renderables() -> None:
    """Multiple objects and multiple ConsoleRenderables in one Console.print share one _link_id."""
    # Multiple string objects (wrapped across lines)
    con1, buf1 = _make_print_osc8_console(width=8)
    con1.print("第一段", "第二段", style="link https://example.com")
    _assert_unified_print_osc8(
        con1,
        buf1.getvalue(),
        expected_url="https://example.com",
        min_newlines=2,
    )

    # Multiple distinct ConsoleRenderable instances in one print() call
    con2, buf2 = _make_print_osc8_console(width=12)
    con2.print(
        Padding("第一段", 0),
        Segments([Segment("中间行\n")]),
        Padding("第二段", 0),
        style="link https://example.com",
    )
    _assert_unified_print_osc8(
        con2,
        buf2.getvalue(),
        expected_url="https://example.com",
        min_newlines=3,
    )

    # Empty and newline-only edge cases stay clean with unstyled newlines
    con3, buf3 = _make_print_osc8_console(width=10)
    con3.print(Segments([]), style="link https://example.com")
    assert con3._record_buffer == []
    assert buf3.getvalue() == ""

    con4, buf4 = _make_print_osc8_console(width=10)
    con4.print("\n\n", style="link https://example.com")
    assert all(s == Segment("\n") and s.style is None for s in con4._record_buffer)
    assert "\x1b]8;" not in buf4.getvalue()


@pytest.mark.parametrize("sample", ["第一行\n第二行", "中文链接标题很长需要换行"])
def test_console_print_osc8_new_line_start_keeps_leading_newline_unstyled(
    sample: str,
) -> None:
    """new_line_start=True prepends an unstyled '\\n' while all content lines share one _link_id."""
    con, buf = _make_print_osc8_console(width=10)
    con.print(sample, style="link https://example.com", new_line_start=True)
    rendered = buf.getvalue()

    assert con._record_buffer[0] == Segment("\n")
    assert con._record_buffer[0].style is None
    assert rendered.startswith("\n")
    _assert_unified_print_osc8(
        con,
        rendered,
        expected_url="https://example.com",
        min_newlines=3,
    )


def test_console_print_osc8_inner_links_win_including_wrapped_multiline() -> None:
    """Inner distinct/same-URL and wrapped multi-line links win; unlinked runs unify with outer _link_id."""
    outer = Style(color="cyan", link="https://outer.example")
    inner_distinct = Style(color="yellow", link="https://inner.example")
    inner_same_url = Style(underline=True, link="https://outer.example")

    text = Text()
    text.append("plain ")
    text.append("BOLD", style=Style(bold=True, color="red"))
    text.append("\n")
    text.append("IN1", style=inner_distinct)
    text.append(" ")
    text.append("SAME", style=inner_same_url)
    text.append("\n")
    text.append("中文内链测试换行", style=inner_distinct)
    text.append("\n")
    text.append("tail")

    con, _buf = _make_print_osc8_console(width=10)
    con.print(text, style=outer)

    segs = list(con._record_buffer)
    assert all(s.style is None for s in segs if s.control is None and s.text == "\n")

    outer_ids: set[str] = set()
    inner_distinct_ids: set[str] = set()
    inner_same_ids: set[str] = set()
    wrapped_inner_lines = 0
    for seg in segs:
        if seg.control is not None or seg.text == "\n":
            continue
        assert seg.style is not None
        if seg.text in {"plain ", "BOLD", " ", "tail"}:
            assert seg.style.link == "https://outer.example"
            outer_ids.add(seg.style._link_id)
            if seg.text == "BOLD":
                assert seg.style.bold is True
                assert seg.style.color == Color.parse("red")
        elif seg.text == "SAME":
            assert seg.style.link == "https://outer.example"
            inner_same_ids.add(seg.style._link_id)
        else:
            assert seg.style.link == "https://inner.example"
            inner_distinct_ids.add(seg.style._link_id)
            if seg.text != "IN1":
                wrapped_inner_lines += 1

    assert wrapped_inner_lines >= 2
    assert len(outer_ids) == 1
    outer_uid = next(iter(outer_ids))
    assert outer_uid and outer_uid != outer._link_id
    assert len(inner_same_ids) == 1
    same_uid = next(iter(inner_same_ids))
    assert same_uid not in {outer._link_id, outer_uid}
    assert inner_distinct_ids and all(inner_distinct_ids)
    assert outer_uid not in inner_distinct_ids
    assert outer._link_id not in inner_distinct_ids

    # Raw Segments inner links preserve exact _link_id verbatim across multi-line print().
    raw_con, _ = _make_print_osc8_console(width=16)
    raw_con.print(
        Segments(
            [
                Segment("A\n"),
                Segment("IN1\n", inner_distinct),
                Segment("SAME\n", inner_same_url),
                Segment("B\n", Style(bold=True)),
            ]
        ),
        style=outer,
    )
    by_text = {
        s.text: s.style
        for s in raw_con._record_buffer
        if s.control is None and s.text != "\n"
    }
    assert by_text["IN1"] is not None
    assert by_text["IN1"]._link_id == inner_distinct._link_id
    assert by_text["SAME"] is not None
    assert by_text["SAME"]._link_id == inner_same_url._link_id
    assert by_text["A"] is not None and by_text["B"] is not None
    assert by_text["A"]._link_id == by_text["B"]._link_id
    assert by_text["A"]._link_id not in {
        outer._link_id,
        inner_distinct._link_id,
        inner_same_url._link_id,
    }


def test_console_print_osc8_reused_style_fresh_ids_no_mutation_and_empty_link() -> None:
    """Reused linked Style yields distinct _link_id per call without mutating Style or Style._add; link='' stays unlinked."""
    linked = Style(color="cyan", link="https://example.com")
    bold = Style(bold=True)
    orig_id = linked._link_id
    cached_add_before = linked._add(bold)
    cached_add_id_before = cached_add_before._link_id

    con1, buf1 = _make_print_osc8_console(width=10)
    con1.print("第一行\n第二行", style=linked)
    uid1 = _assert_unified_print_osc8(
        con1,
        buf1.getvalue(),
        expected_url="https://example.com",
        min_newlines=2,
        orig_id=orig_id,
    )

    con2, buf2 = _make_print_osc8_console(width=10)
    con2.print("第三行\n第四行", style=linked)
    uid2 = _assert_unified_print_osc8(
        con2,
        buf2.getvalue(),
        expected_url="https://example.com",
        min_newlines=2,
        orig_id=orig_id,
    )

    con3, buf3 = _make_print_osc8_console(width=10)
    con3.out("第五行\n第六行", style=linked)
    uid3 = _assert_unified_print_osc8(
        con3,
        buf3.getvalue(),
        expected_url="https://example.com",
        min_newlines=2,
        orig_id=orig_id,
    )

    assert len({uid1, uid2, uid3}) == 3
    assert linked._link_id == orig_id
    assert linked._add(bold) is cached_add_before
    assert cached_add_before._link_id == cached_add_id_before

    # Style(link="") and Style(color="red", link="") emit zero OSC-8 sequences and empty _link_id.
    for empty_link in (Style(link=""), Style(color="red", link="")):
        assert not empty_link._link
        ec, eb = _make_print_osc8_console(width=10)
        ec.print("第一行\n第二行", style=empty_link)
        assert "\x1b]8;" not in eb.getvalue()
        for seg in ec._record_buffer:
            if seg.style is not None:
                assert seg.style._link_id == ""


@pytest.mark.parametrize("crop", [False, True])
def test_console_print_osc8_preserves_control_segments_including_cr_newline_text(
    crop: bool,
) -> None:
    """Control segments (including text=='\\n' with CARRIAGE_RETURN) stay style=None and do not break unification."""
    cr = ((ControlType.CARRIAGE_RETURN,),)
    linked = Style(color="magenta", link="https://ctrl.example")
    stream = Segments(
        [
            Segment("第一行"),
            Segment("\n", None, cr),
            Segment("同段\n"),
            Segment("\n", Style(color="red"), cr),
            Segment("第二行\n"),
        ]
    )

    con, buf = _make_print_osc8_console(width=20)
    con.print(stream, style=linked, crop=crop)

    ctrl_segs = [s for s in con._record_buffer if s.control is not None]
    assert ctrl_segs == [Segment("\n", None, cr), Segment("\n", None, cr)]

    _assert_unified_print_osc8(
        con,
        buf.getvalue(),
        expected_url="https://ctrl.example",
        min_newlines=2,
        orig_id=linked._link_id,
    )

    # Non-terminal suppresses control segments while preserving text output.
    non_term, nt_buf = _make_print_osc8_console(
        width=20, force_terminal=False, color_system=None
    )
    non_term.print(stream, style=linked, crop=crop)
    assert nt_buf.getvalue() == "第一行同段\n第二行\n"


@pytest.mark.parametrize("inline_styles", [False, True])
def test_console_print_osc8_export_html_unifies_line_and_keeps_newlines_outside_anchor(
    inline_styles: bool,
) -> None:
    """export_html emits <a ...>line1</a>\\n<a ...>line2</a>\\n with zero '\\n' inside <a> and unified line spans."""
    con, _ = _make_print_osc8_console(width=40)
    con.print("line1\nline2", style="link https://example.com")
    html = con.export_html(inline_styles=inline_styles, code_format="{code}")
    assert html == (
        '<a href="https://example.com">line1</a>\n'
        '<a href="https://example.com">line2</a>\n'
        if inline_styles
        else '<a class="r1" href="https://example.com">line1</a>\n'
        '<a class="r1" href="https://example.com">line2</a>\n'
    )

    # Multi-run lines and adjacent same-line renderables group into one <a> per line with zero '\n' in <a>.
    con2, _ = _make_print_osc8_console(width=40)
    con2.print(
        Segments([Segment("plain "), Segment("BOLD", Style(bold=True)), Segment("\n")]),
        Segments([Segment("A")]),
        Segments([Segment("B", Style(italic=True)), Segment("\n")]),
        style="link https://example.com",
    )
    html2 = con2.export_html(inline_styles=inline_styles, code_format="{code}")
    anchors = re.findall(r"<a\b[^>]*>.*?</a>", html2, flags=re.DOTALL)
    assert len(anchors) == 2
    assert all("\n" not in a for a in anchors)
    assert "plain " in anchors[0] and "BOLD" in anchors[0]
    assert "A" in anchors[1] and "B" in anchors[1]
    assert html2.count("\n") == 2


@pytest.mark.parametrize(
    "style_arg",
    [
        "bold red",
        Style(color="red", bold=True),
        Style(link=""),
        Style(color="blue", link=""),
        Style.null(),
        None,
    ],
)
@pytest.mark.parametrize("crop", [False, True])
@pytest.mark.parametrize("new_line_start", [False, True])
def test_console_print_unlinked_styles_exact_segment_identity(
    style_arg: StyleType | None, crop: bool, new_line_start: bool
) -> None:
    """Unlinked styles (including Style(link='')) preserve exact segment structure and emit no OSC-8."""
    con, buf = _make_print_osc8_console(width=10)
    con.print(
        "第一行中文超长\n第二行👨‍👩‍👧‍👦",
        style=style_arg,
        crop=crop,
        new_line_start=new_line_start,
    )
    assert "\x1b]8;" not in buf.getvalue()

    segs = list(con._record_buffer)
    if new_line_start:
        assert segs[0] == Segment("\n")
        assert segs[0].style is None

    expected_style = con.get_style(style_arg) if style_arg is not None else None
    for seg in segs:
        if seg.text == "\n":
            assert seg.style is None
        else:
            if expected_style is None or not expected_style:
                assert seg.style is None
            else:
                assert seg.style == expected_style
                assert seg.style._link_id == ""

    # Exact parity against direct Segment.apply_style per split line reference.
    ref_con, _ = _make_print_osc8_console(width=10)
    render_opts = ref_con.options
    renderables = ref_con._collect_renderables(
        ("第一行中文超长\n第二行👨‍👩‍👧‍👦",), " ", "\n", highlight=False
    )
    ref_segs: list[Segment] = []
    if style_arg is None:
        for r in renderables:
            ref_segs.extend(ref_con.render(r, render_opts))
    else:
        rs = ref_con.get_style(style_arg)
        for r in renderables:
            for line, add_nl in Segment.split_lines_terminator(
                ref_con.render(r, render_opts)
            ):
                ref_segs.extend(Segment.apply_style(line, rs))
                if add_nl:
                    ref_segs.append(Segment.line())
    if new_line_start and len("".join(s.text for s in ref_segs).splitlines()) > 1:
        ref_segs.insert(0, Segment.line())
    if crop:
        expected_segs = [
            s
            for line in Segment.split_and_crop_lines(ref_segs, 10, pad=False)
            for s in line
        ]
    else:
        expected_segs = ref_segs
    assert segs == expected_segs
    for actual, expected in zip(segs, expected_segs):
        assert (actual.style is None) == (expected.style is None)
