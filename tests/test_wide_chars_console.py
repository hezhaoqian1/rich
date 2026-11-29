"""Regression tests for Console.render and Console.render_lines ASCII fast-path invariants."""

from __future__ import annotations

from abc import ABC
import io
import os
import re
import subprocess
import sys
import types
from types import FrameType
from typing import Any, Iterable, Literal, Sequence

import pytest

import rich
import rich.console as console_module
from rich.box import Box
from rich.cells import cell_len
from rich.color import ColorSystem
from rich.console import (
    Console,
    ConsoleOptions,
    Group,
    HighlighterType,
    JustifyMethod,
    OverflowMethod,
    RenderableType,
    RenderResult,
)
from rich.control import Control
from rich.highlighter import Highlighter, NullHighlighter
from rich.panel import Panel
from rich.segment import ControlCode, ControlType, Segment, Segments
from rich.style import Style
from rich.table import Table
from rich.text import Text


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


def test_console_subclass_and_monkeypatched_render_methods_honored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Console subclasses and instance-monkeypatched render/render_str are never bypassed."""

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

    # Instance-monkeypatched console.render
    mp_render_con = _make_console(width=16)
    orig_render = mp_render_con.render

    def _patched_render(
        renderable: Any, options: ConsoleOptions | None = None
    ) -> Iterable[Segment]:
        yield Segment("[MP:")
        yield from orig_render(renderable, options)
        yield Segment("]")

    monkeypatch.setattr(mp_render_con, "render", _patched_render)
    opts_mpr = mp_render_con.options.update(width=16, height=None, justify="default")
    lines_mpr = mp_render_con.render_lines("hello", opts_mpr, pad=False)
    assert ["".join(seg.text for seg in line) for line in lines_mpr] == [
        "[MP:hello",
        "]",
    ]

    # Instance-monkeypatched console.render_str
    mp_rstr_con = _make_console(width=16)

    def _patched_render_str(text: str, **kwargs: Any) -> Text:
        return Text(f"MP<{text}>", style="yellow")

    monkeypatch.setattr(mp_rstr_con, "render_str", _patched_render_str)
    opts_mprs = mp_rstr_con.options.update(width=16, height=None, justify="left")
    assert (
        "".join(seg.text for seg in mp_rstr_con.render("hello", opts_mprs)).strip()
        == "MP<hello>"
    )
    lines_mprs = mp_rstr_con.render_lines("hello", opts_mprs, pad=False)
    assert "".join(seg.text for seg in lines_mprs[0]).strip() == "MP<hello>"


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
    """Console ASCII fast path strictly rejects ANSI escape sequences and preserves cell padding."""
    console = _make_console(width=20, highlight=False, markup=False)
    sample = "\x1b[31mhi\x1b[0m"
    opts = console.options.update(
        width=20, height=None, justify="left", overflow="fold"
    )

    assert console._try_render_ascii_line(sample, opts) is None
    rendered_text = console.render_str(sample, markup=False, highlight=False)
    assert list(console.render(sample, opts)) == list(
        console.render(rendered_text, opts)
    )
    lines = console.render_lines(sample, opts, pad=True)
    assert lines == console.render_lines(rendered_text, opts, pad=True)
    assert cell_len("".join(seg.text for seg in lines[0])) == 20


def test_console_fast_path_rejects_tab_characters() -> None:
    """Console ASCII fast path strictly rejects tab characters so tabs expand to tab stops."""
    console = _make_console(width=12, highlight=False)
    sample = "a\tb"
    opts = console.options.update(
        width=12, height=None, justify="left", overflow="fold"
    )

    assert console._try_render_ascii_line(sample, opts) is None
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
    "sample,expected_cell_len",
    [
        ("a\u200bb", 2),  # ZWSP
        ("a\u200db", 1),  # ZWJ
        ("e\u0301", 1),  # combining acute
        ("a\x00b", 2),  # NUL
    ],
)
def test_console_fast_path_rejects_zero_width_and_combining_chars(
    sample: str, expected_cell_len: int
) -> None:
    """Console ASCII fast path strictly rejects zero-width, combining, and NUL codepoints."""
    console = _make_console(width=10, highlight=False)
    opts = console.options.update(
        width=10, height=None, justify="left", overflow="fold"
    )

    assert console._try_render_ascii_line(sample, opts) is None
    rendered_text = console.render_str(sample, highlight=False)
    assert list(console.render(sample, opts)) == list(
        console.render(rendered_text, opts)
    )
    lines = console.render_lines(sample, opts, pad=True)
    assert lines == console.render_lines(rendered_text, opts, pad=True)
    joined = "".join(seg.text for seg in lines[0])
    assert cell_len(joined) == 10
    assert joined == sample + " " * (10 - expected_cell_len)


def test_console_fast_path_rejects_markup_and_highlighted_strings() -> None:
    """Console ASCII fast path rejects markup strings and highlight=True strings while accepting plain ASCII."""
    # Positive control confirming the fast-path gate is active for plain fitting ASCII
    plain_console = _make_console(width=10, highlight=False, markup=True)
    plain_opts = plain_console.options.update(
        width=10, height=None, justify="left", overflow="fold"
    )
    assert plain_console._try_render_ascii_line("hello", plain_opts) == "hello     "

    # Markup string must be rejected by fast path and parsed into bold red style
    markup_sample = "[bold red]hello[/]"
    assert plain_console._try_render_ascii_line(markup_sample, plain_opts) is None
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
    assert hl_console._try_render_ascii_line(hl_sample, hl_opts) is None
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
    """Console ASCII fast path strictly rejects strings with len(s) > max_width."""
    console = _make_console(width=5, highlight=False)
    sample = "abcdefghij"
    opts = console.options.update(
        width=5, height=None, justify="left", overflow=overflow
    )

    assert console._try_render_ascii_line(sample, opts) is None
    rendered_text = console.render_str(sample, highlight=False)
    assert list(console.render(sample, opts)) == list(
        console.render(rendered_text, opts)
    )
    lines = console.render_lines(sample, opts, pad=False)
    assert lines == console.render_lines(rendered_text, opts, pad=False)
    assert ["".join(seg.text for seg in line) for line in lines] == expected_lines


def test_render_lines_style_subclass_override_invokes_add() -> None:
    """Style subclass overriding __add__ must not be bypassed by OPT-6 render_lines fast path."""
    add_calls: list[Style | None] = []
    override_style = Style(color="green", bold=True)

    class _CustomStyle(Style):
        def __add__(self, style: Style | None) -> Style:
            add_calls.append(style)
            return override_style

    console = _make_console(width=12, highlight=False)
    opts = console.options.update(
        width=10, height=None, justify="default", overflow="fold"
    )
    custom = _CustomStyle(color="red")

    lines = console.render_lines("hello", opts, style=custom, pad=False)
    assert add_calls, "_CustomStyle.__add__ was bypassed by render_lines fast path"
    assert lines == [[Segment("hello", override_style)]]

    # Also verify exact parity against non-str Text renderable with pad=True
    add_calls.clear()
    padded_str_lines = console.render_lines("hello", opts, style=custom, pad=True)
    assert add_calls
    expected_text_lines = console.render_lines(
        Text("hello"), opts, style=custom, pad=True
    )
    assert padded_str_lines == expected_text_lines


def test_render_lines_non_style_argument_raises_type_error() -> None:
    """Passing a non-Style object as style raises TypeError (never AttributeError or silent bypass)."""

    class _FakeStyleWithLink:
        link: str | None = None

        def __add__(self, other: object) -> Style:
            raise TypeError("unsupported operand type for +")

    console = _make_console(width=12, highlight=False)
    opts = console.options.update(
        width=10, height=None, justify="default", overflow="fold"
    )
    render_lines_dynamic = getattr(console, "render_lines")

    with pytest.raises(TypeError):
        render_lines_dynamic("hello", opts, style="red", pad=False)

    with pytest.raises(TypeError):
        render_lines_dynamic("hello", opts, style=_FakeStyleWithLink(), pad=False)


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


class _TrackingStyle(Style):
    """Truthy Style subclass recording render() calls for _render_buffer tests."""

    def __init__(self, *, tag: str = "SUB", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tag = tag
        self.render_calls: list[str] = []

    def __bool__(self) -> bool:
        return True

    def render(
        self,
        text: str = "",
        *,
        color_system: ColorSystem | None = ColorSystem.TRUECOLOR,
        legacy_windows: bool = False,
    ) -> str:
        self.render_calls.append(text)
        return f"<{self.tag}:{text}>"


_AUDIT_6A_CONTROL_PAYLOADS: tuple[Sequence[ControlCode], ...] = (
    (),
    ((ControlType.HIDE_CURSOR,),),
    [(ControlType.BELL,)],
)


@pytest.mark.parametrize("color_system", [None, "truecolor"])
@pytest.mark.parametrize("style_kind", ["bold", "red_link", "custom_subclass"])
@pytest.mark.parametrize("control", _AUDIT_6A_CONTROL_PAYLOADS)
def test_render_buffer_suppresses_styled_control_segments_on_non_terminal(
    color_system: Literal["auto", "standard", "256", "truecolor", "windows"] | None,
    style_kind: str,
    control: Sequence[ControlCode],
) -> None:
    """Issue 6A: Console._render_buffer never emits styled control segments on non-terminals."""
    style: Style
    tracking: _TrackingStyle | None = None
    if style_kind == "bold":
        style = Style(bold=True)
    elif style_kind == "red_link":
        style = Style(color="red", link="https://example.com")
    else:
        tracking = _TrackingStyle(color="green")
        style = tracking

    ctrl_text = "\x1b[?25l"
    ctrl_seg = Segment(ctrl_text, style, control)
    visible_seg = Segment("visible", style, None)

    # Non-terminal: styled control segment MUST emit "" (never leak text, ANSI, OSC-8, or call subclass render)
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
    if tracking is not None:
        assert tracking.render_calls == []

    # Mixed buffer on non-terminal: only the non-control visible segment renders
    expected_visible = non_term._render_buffer([visible_seg])
    if tracking is not None:
        tracking.render_calls.clear()
    mixed_non_term = non_term._render_buffer([ctrl_seg, visible_seg, ctrl_seg])
    assert mixed_non_term == expected_visible
    assert ctrl_text not in mixed_non_term
    if tracking is not None:
        assert tracking.render_calls == ["visible"]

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
    if tracking is not None:
        tracking.render_calls.clear()
    term_ctrl_rendered = term._render_buffer([ctrl_seg])
    if tracking is not None:
        assert tracking.render_calls == [ctrl_text]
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
    """Issue 6A: hoisted terminal/non-terminal loops handle legacy_windows, no_color, meta-only, falsy/truthy subclasses, empty text, and capture()."""
    tracking = _TrackingStyle(color="green")
    falsy = _FalsyStyle()
    meta_style = Style(meta={"a": 1})
    link_style = Style(color="red", link="https://example.com")
    bold_style = Style(bold=True)

    styles: tuple[Style | None, ...] = (
        None,
        Style.null(),
        bold_style,
        meta_style,
        link_style,
        tracking,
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
            tracking.render_calls.clear()
            ctrl_seg = Segment("SECRET", style, control)
            empty_ctrl_seg = Segment("", style, control)
            assert non_term._render_buffer([ctrl_seg, empty_ctrl_seg]) == ""
            assert tracking.render_calls == []

        # Non-control segments render identically on terminal and non-terminal (respecting legacy_windows/no_color)
        visible_seg = Segment("ok", style, None)
        empty_visible_seg = Segment("", style, None)
        expected_non_term = non_term._render_buffer([visible_seg, empty_visible_seg])
        expected_term = term._render_buffer([visible_seg, empty_visible_seg])
        assert re.sub(r"id=\d+", "id=N", expected_non_term) == re.sub(
            r"id=\d+", "id=N", expected_term
        )
        assert "ok" in expected_non_term
        if style is link_style and legacy_windows:
            assert "\x1b]8;" not in expected_non_term
        if style is meta_style:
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
# Audit Bug #11: Console._try_render_ascii_line NullHighlighter / Console guards
# ---------------------------------------------------------------------------


def _make_local_square_box() -> Box:
    """Return a local Box instance without touching global rich.box constants."""
    return Box("┌─┬┐\n" "│ ││\n" "├─┼┤\n" "│ ││\n" "├─┼┤\n" "├─┼┤\n" "│ ││\n" "└─┴┘\n")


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


def _append_bang(text: Text) -> None:
    text.append("!")


def _stylize_bold_red(text: Text) -> None:
    text.stylize("bold red")


def _append_wide_suffix(text: Text) -> None:
    text.append(" 中文🚀")


def _clear_text(text: Text) -> None:
    text.plain = ""


def test_null_highlighter_instance_patch_render_render_lines_print_table_panel() -> (
    None
):
    """Instance-patched NullHighlighter.highlight is honored across render, render_lines, print, Table, and Panel."""
    # 1. Text-mutating instance patch on NullHighlighter
    nh_mut = NullHighlighter()
    setattr(nh_mut, "highlight", _append_bang)
    con_mut = _make_hl_console(nh_mut, width=20)
    opts_mut = con_mut.options.update(width=20, height=None)

    assert [seg.text for seg in con_mut.render("hi", opts_mut)] == ["hi!", "\n"]
    assert con_mut.render_lines("hi", opts_mut, pad=False) == [[Segment("hi!", None)]]
    assert con_mut.render_lines("hi", opts_mut, pad=True) == [
        [Segment("hi!", None), Segment(" " * 17, None)]
    ]

    # Console.print direct string & Group("hi")
    buf = io.StringIO()
    con_print = Console(
        file=buf,
        width=20,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=True,
        highlighter=nh_mut,
        _environ={},
    )
    con_print.print("hi", end="")
    assert buf.getvalue() == "hi!"
    buf.seek(0)
    buf.truncate(0)
    con_print.print(Group("hi"), end="")
    assert buf.getvalue() == "hi!\n"

    # Table with highlight=True (both table-level and column-level)
    table = Table(box=_make_local_square_box(), show_header=False, highlight=True)
    table.add_column(width=6, highlight=True)
    table.add_row("hi")
    table_lines = [
        "".join(seg.text for seg in line)
        for line in con_mut.render_lines(table, opts_mut, pad=False)
    ]
    assert any("hi!" in line for line in table_lines), table_lines

    # Panel with highlight=True
    panel = Panel("hi", box=_make_local_square_box(), highlight=True)
    panel_lines = [
        "".join(seg.text for seg in line)
        for line in con_mut.render_lines(panel, opts_mut, pad=False)
    ]
    assert any("hi!" in line for line in panel_lines), panel_lines

    # 2. Stylizing instance patch on NullHighlighter
    nh_style = NullHighlighter()
    setattr(nh_style, "highlight", _stylize_bold_red)
    con_style = _make_hl_console(nh_style, width=20)
    opts_style = con_style.options.update(width=20, height=None)
    bold_red = Style.parse("bold red")

    rendered_segs = list(con_style.render("hello world", opts_style))
    assert rendered_segs == [Segment("hello world", bold_red), Segment("\n")]
    assert con_style.render_lines("hello world", opts_style, pad=False) == [
        [Segment("hello world", bold_red)]
    ]

    # Panel & Table preserve stylized segments too
    panel_style = Panel("hello", box=_make_local_square_box(), highlight=True)
    panel_style_segs = [
        seg
        for line in con_style.render_lines(panel_style, opts_style, pad=False)
        for seg in line
    ]
    assert Segment("hello", bold_red) in panel_style_segs

    table_style = Table(box=_make_local_square_box(), show_header=False, highlight=True)
    table_style.add_column(highlight=True)
    table_style.add_row("hello")
    table_style_segs = [
        seg
        for line in con_style.render_lines(table_style, opts_style, pad=False)
        for seg in line
    ]
    assert Segment("hello", bold_red) in table_style_segs

    # 3. Bound MethodType, wide CJK/emoji suffix, and text-clearing overrides
    def _bound_append(self: Highlighter, text: Text) -> None:
        text.append(" 中文🚀")

    nh_bound = NullHighlighter()
    setattr(nh_bound, "highlight", types.MethodType(_bound_append, nh_bound))
    con_bound = _make_hl_console(nh_bound, width=20)
    assert [seg.text for seg in con_bound.render("hi")] == ["hi 中文🚀", "\n"]
    assert con_bound.render_lines("hi", pad=False) == [[Segment("hi 中文🚀", None)]]

    nh_clear = NullHighlighter()
    setattr(nh_clear, "highlight", _clear_text)
    con_clear = _make_hl_console(nh_clear, width=20)
    assert [seg.text for seg in con_clear.render("hi")] == ["", "\n"]
    assert con_clear.render_lines("hi", pad=False) == con_clear.render_lines(
        Text(""), pad=False
    )

    # 4. Instance-patching the shared _null_highlighter returned by Console(highlighter=None)
    con_none_hl = _make_hl_console(None, width=20)
    assert type(con_none_hl.highlighter) is NullHighlighter
    try:
        setattr(con_none_hl.highlighter, "highlight", _append_bang)
        assert [seg.text for seg in con_none_hl.render("hi")] == ["hi!", "\n"]
        assert con_none_hl.render_lines("hi", pad=False) == [[Segment("hi!", None)]]
    finally:
        delattr(con_none_hl.highlighter, "highlight")

    # 5. Instance __call__ in __dict__ matches Python type-lookup semantics (not invoked)
    def _unused_instance_call(text: str | Text) -> Text:
        return Text("SHOULD_NOT_BE_CALLED")

    nh_inst_call = NullHighlighter()
    setattr(nh_inst_call, "__call__", _unused_instance_call)
    con_inst_call = _make_hl_console(nh_inst_call, width=20)
    assert [seg.text for seg in con_inst_call.render("hi")] == ["hi", "\n"]
    assert con_inst_call.render_lines("hi", pad=False) == [[Segment("hi", None)]]


def test_null_highlighter_and_console_class_monkeypatches_honored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Class-patched NullHighlighter/Highlighter methods and Console.render/render_str are honored."""
    bold_red = Style.parse("bold red")

    def _cls_stylize(self: Highlighter, text: Text) -> None:
        text.stylize("bold red")

    def _cls_append(self: Highlighter, text: Text) -> None:
        text.append("!")

    def _cls_call(self: Highlighter, text: str | Text) -> Text:
        res = text.copy() if isinstance(text, Text) else Text(text)
        res.append(" [CALL]")
        res.stylize("bold red")
        return res

    # 1. NullHighlighter.highlight class patch (stylize + mutate)
    with monkeypatch.context() as mp:
        mp.setattr(NullHighlighter, "highlight", _cls_stylize)
        con = _make_hl_console(NullHighlighter(), width=20)
        assert list(con.render("hello world")) == [
            Segment("hello world", bold_red),
            Segment("\n"),
        ]
        assert con.render_lines("hello world", pad=False) == [
            [Segment("hello world", bold_red)]
        ]

    with monkeypatch.context() as mp:
        mp.setattr(NullHighlighter, "highlight", _cls_append)
        con = _make_hl_console(NullHighlighter(), width=20)
        assert [seg.text for seg in con.render("hi")] == ["hi!", "\n"]
        assert con.render_lines("hi", pad=False) == [[Segment("hi!", None)]]

    # 2. NullHighlighter.__call__ class patch
    with monkeypatch.context() as mp:
        mp.setattr(NullHighlighter, "__call__", _cls_call)
        con = _make_hl_console(NullHighlighter(), width=20)
        assert list(con.render("hi")) == [
            Segment("hi [CALL]", bold_red),
            Segment("\n"),
        ]
        assert con.render_lines("hi", pad=False) == [[Segment("hi [CALL]", bold_red)]]

    # 3. Highlighter.__call__ class patch
    with monkeypatch.context() as mp:
        mp.setattr(Highlighter, "__call__", _cls_call)
        con = _make_hl_console(NullHighlighter(), width=20)
        assert list(con.render("hi")) == [
            Segment("hi [CALL]", bold_red),
            Segment("\n"),
        ]
        assert con.render_lines("hi", pad=False) == [[Segment("hi [CALL]", bold_red)]]

    # 4. In-place __code__ replacement on NullHighlighter.highlight
    orig_code = NullHighlighter.highlight.__code__

    def _replacement_code(self: Highlighter, text: Text) -> None:
        text.append("!")

    try:
        NullHighlighter.highlight.__code__ = _replacement_code.__code__
        con = _make_hl_console(NullHighlighter(), width=20)
        assert [seg.text for seg in con.render("hi")] == ["hi!", "\n"]
        assert con.render_lines("hi", pad=False) == [[Segment("hi!", None)]]
    finally:
        NullHighlighter.highlight.__code__ = orig_code

    # 5. Class-level monkeypatch of Console.render_str and Console.render
    def _patched_cls_render_str(self: Console, text: str, **kwargs: object) -> Text:
        return Text(f"CLS_RSTR<{text}>", style="green")

    with monkeypatch.context() as mp:
        mp.setattr(Console, "render_str", _patched_cls_render_str)
        con = _make_console(width=20, highlight=False)
        opts = con.options.update(width=20, height=None)
        assert (
            "".join(seg.text for seg in con.render("hi", opts)).strip()
            == "CLS_RSTR<hi>"
        )
        lines = con.render_lines("hi", opts, pad=False)
        assert "".join(seg.text for seg in lines[0]).strip() == "CLS_RSTR<hi>"

    orig_cls_render = Console.render

    def _patched_cls_render(
        self: Console,
        renderable: RenderableType,
        options: ConsoleOptions | None = None,
    ) -> Iterable[Segment]:
        yield Segment("[CLS:")
        yield from orig_cls_render(self, renderable, options)
        yield Segment("]")

    with monkeypatch.context() as mp:
        mp.setattr(Console, "render", _patched_cls_render)
        con = _make_console(width=20, highlight=False)
        opts = con.options.update(width=20, height=None)
        lines = con.render_lines("hi", opts, pad=False)
        assert ["".join(seg.text for seg in line) for line in lines] == [
            "[CLS:hi",
            "]",
        ]


def test_null_highlighter_descriptors_getattribute_bases_slotted_and_pre_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stealth descriptors, instance-only descriptors, __getattribute__, __bases__, slotted callables, and pre-import patches are all honored."""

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
                    return _append_bang
                return object.__getattribute__(obj, name)

            return _bound_ga

    def _call_append_wide(text: str | Text) -> Text:
        result = text.copy() if isinstance(text, Text) else Text(text)
        result.append(" 中文🚀")
        return result

    orig_null_hl = NullHighlighter.__dict__["highlight"]
    orig_hl_call = Highlighter.__dict__["__call__"]

    # 1. Stealth descriptors on NullHighlighter.highlight, NullHighlighter.__call__, Highlighter.__call__
    with monkeypatch.context() as mp:
        mp.setattr(
            NullHighlighter,
            "highlight",
            _StealthDescriptor(orig_null_hl, _append_bang),
        )
        con = _make_hl_console(NullHighlighter(), width=20)
        assert [seg.text for seg in con.render("hi")] == ["hi!", "\n"]
        assert con.render_lines("hi", pad=False) == [[Segment("hi!", None)]]

    with monkeypatch.context() as mp:
        mp.setattr(
            NullHighlighter,
            "__call__",
            _StealthDescriptor(orig_hl_call, _call_append_wide),
        )
        con = _make_hl_console(NullHighlighter(), width=20)
        assert [seg.text for seg in con.render("hi")] == ["hi 中文🚀", "\n"]
        assert con.render_lines("hi", pad=False) == [[Segment("hi 中文🚀", None)]]

    with monkeypatch.context() as mp:
        mp.setattr(
            Highlighter,
            "__call__",
            _StealthDescriptor(orig_hl_call, _call_append_wide),
        )
        con = _make_hl_console(NullHighlighter(), width=20)
        assert [seg.text for seg in con.render("hi")] == ["hi 中文🚀", "\n"]
        assert con.render_lines("hi", pad=False) == [[Segment("hi 中文🚀", None)]]

    # 2. Instance-only descriptors & property on NullHighlighter
    with monkeypatch.context() as mp:
        mp.setattr(
            NullHighlighter,
            "highlight",
            _InstanceOnlyDescriptor(_append_bang),
        )
        con = _make_hl_console(NullHighlighter(), width=20)
        assert [seg.text for seg in con.render("hi")] == ["hi!", "\n"]
        assert con.render_lines("hi", pad=False) == [[Segment("hi!", None)]]

    with monkeypatch.context() as mp:
        mp.setattr(
            NullHighlighter,
            "highlight",
            property(lambda self: _append_wide_suffix),
        )
        con = _make_hl_console(NullHighlighter(), width=20)
        assert [seg.text for seg in con.render("hi")] == ["hi 中文🚀", "\n"]
        assert con.render_lines("hi", pad=False) == [[Segment("hi 中文🚀", None)]]

    with monkeypatch.context() as mp:
        mp.setattr(
            NullHighlighter,
            "__getattribute__",
            _InstanceOnlyGetAttributeDescriptor(),
        )
        con = _make_hl_console(NullHighlighter(), width=20)
        assert [seg.text for seg in con.render("hi")] == ["hi!", "\n"]
        assert con.render_lines("hi", pad=False) == [[Segment("hi!", None)]]

    # 3. __getattribute__ overrides on NullHighlighter, Highlighter, and ABC (including hiding __dict__)
    def _intercept_ga(self: object, name: str) -> object:
        if name == "highlight":
            return _append_bang
        if name == "__dict__":
            return {}
        return object.__getattribute__(self, name)

    for target_cls in (NullHighlighter, Highlighter, ABC):
        with monkeypatch.context() as mp:
            mp.setattr(target_cls, "__getattribute__", _intercept_ga)
            con = _make_hl_console(NullHighlighter(), width=20)
            assert [seg.text for seg in con.render("hi")] == ["hi!", "\n"]
            assert con.render_lines("hi", pad=False) == [[Segment("hi!", None)]]

    # 4. Mutating NullHighlighter.__bases__
    class _CustomBaseHighlighter(Highlighter):
        def __call__(self, text: str | Text) -> Text:
            res = text.copy() if isinstance(text, Text) else Text(text)
            res.append("!")
            return res

        def highlight(self, text: Text) -> None:
            text.append("!")

    orig_bases = NullHighlighter.__bases__
    try:
        NullHighlighter.__bases__ = (_CustomBaseHighlighter,)
        con = _make_hl_console(NullHighlighter(), width=20)
        assert [seg.text for seg in con.render("hi")] == ["hi!", "\n"]
        assert con.render_lines("hi", pad=False) == [[Segment("hi!", None)]]
    finally:
        NullHighlighter.__bases__ = orig_bases

    # 5. Slotted callable highlighter (no __dict__) works cleanly without AttributeError
    class _SlottedHighlighter:
        __slots__ = ()

        def __call__(self, text: str | Text) -> Text:
            res = text.copy() if isinstance(text, Text) else Text(text)
            res.append("!")
            return res

    slotted_hl: HighlighterType = _SlottedHighlighter()
    assert not hasattr(slotted_hl, "__dict__")
    con_slotted = _make_hl_console(slotted_hl, width=20)
    assert [seg.text for seg in con_slotted.render("hi")] == ["hi!", "\n"]
    assert con_slotted.render_lines("hi", pad=False) == [[Segment("hi!", None)]]

    # 6. Pre-import patches verified in fresh subprocesses before rich.console is imported
    assert rich.__file__ is not None
    assert console_module.__file__ is not None
    rich_root = os.path.dirname(os.path.dirname(os.path.abspath(rich.__file__)))
    expected_console_file = os.path.normcase(os.path.abspath(console_module.__file__))

    pre_import_scripts: list[str] = [
        # 6a. Pre-import NullHighlighter.highlight wrapped via @functools.wraps
        """
import functools, io, os, sys
sys.path.insert(0, sys.argv[1])
from rich.highlighter import NullHighlighter
assert "rich.console" not in sys.modules
orig_hl = NullHighlighter.highlight

@functools.wraps(orig_hl)
def wrapped_hl(self, text):
    orig_hl(self, text)
    text.append("!")

NullHighlighter.highlight = wrapped_hl
import rich.console as con_mod
assert os.path.normcase(os.path.abspath(con_mod.__file__)) == sys.argv[2], con_mod.__file__
c = con_mod.Console(file=io.StringIO(), width=20, force_terminal=True, color_system="truecolor", highlighter=NullHighlighter(), _environ={})
assert [s.text for s in c.render("hi")] == ["hi!", "\\n"]
assert [[s.text for s in line] for line in c.render_lines("hi", pad=False)] == [["hi!"]]
""",
        # 6b. Pre-import Highlighter.__call__ patch
        """
import io, os, sys
sys.path.insert(0, sys.argv[1])
from rich.highlighter import Highlighter, NullHighlighter
assert "rich.console" not in sys.modules
orig_call = Highlighter.__call__

def patched_call(self, text):
    res = orig_call(self, text)
    res.stylize("bold red")
    res.append("!")
    return res

Highlighter.__call__ = patched_call
import rich.console as con_mod
from rich.segment import Segment
from rich.style import Style
assert os.path.normcase(os.path.abspath(con_mod.__file__)) == sys.argv[2], con_mod.__file__
c = con_mod.Console(file=io.StringIO(), width=20, force_terminal=True, color_system="truecolor", highlighter=NullHighlighter(), _environ={})
bold_red = Style.parse("bold red")
assert list(c.render("hi")) == [Segment("hi", bold_red), Segment("!", Style.null()), Segment("\\n")]
assert c.render_lines("hi", pad=False) == [[Segment("hi", bold_red), Segment("!", Style.null())]]
""",
        # 6c. Pre-import NullHighlighter.__call__ patch
        """
import io, os, sys
sys.path.insert(0, sys.argv[1])
from rich.highlighter import NullHighlighter
from rich.text import Text
assert "rich.console" not in sys.modules
NullHighlighter.__call__ = lambda self, text: Text(f"{text}!")
import rich.console as con_mod
assert os.path.normcase(os.path.abspath(con_mod.__file__)) == sys.argv[2], con_mod.__file__
c = con_mod.Console(file=io.StringIO(), width=20, force_terminal=True, color_system="truecolor", highlighter=NullHighlighter(), _environ={})
assert [s.text for s in c.render("hi")] == ["hi!", "\\n"]
assert [[s.text for s in line] for line in c.render_lines("hi", pad=False)] == [["hi!"]]
""",
        # 6d. Pre-import stealth descriptor on NullHighlighter.highlight
        """
import io, os, sys
sys.path.insert(0, sys.argv[1])
from rich.highlighter import NullHighlighter
assert "rich.console" not in sys.modules
orig_hl = NullHighlighter.__dict__["highlight"]

class Stealth:
    def __get__(self, obj, objtype=None):
        if obj is None:
            return orig_hl
        return lambda text: text.append("!")

NullHighlighter.highlight = Stealth()
import rich.console as con_mod
assert os.path.normcase(os.path.abspath(con_mod.__file__)) == sys.argv[2], con_mod.__file__
c = con_mod.Console(file=io.StringIO(), width=20, force_terminal=True, color_system="truecolor", highlighter=NullHighlighter(), _environ={})
assert [s.text for s in c.render("hi")] == ["hi!", "\\n"]
assert [[s.text for s in line] for line in c.render_lines("hi", pad=False)] == [["hi!"]]
""",
        # 6e. Pre-import NullHighlighter.__bases__ mutation
        """
import io, os, sys
sys.path.insert(0, sys.argv[1])
from rich.highlighter import Highlighter, NullHighlighter
assert "rich.console" not in sys.modules

class CustomBase(Highlighter):
    def __call__(self, text):
        res = super().__call__(text)
        res.append("!")
        return res
    def highlight(self, text):
        pass

NullHighlighter.__bases__ = (CustomBase,)
import rich.console as con_mod
assert os.path.normcase(os.path.abspath(con_mod.__file__)) == sys.argv[2], con_mod.__file__
c = con_mod.Console(file=io.StringIO(), width=20, force_terminal=True, color_system="truecolor", highlighter=NullHighlighter(), _environ={})
assert [s.text for s in c.render("hi")] == ["hi!", "\\n"]
assert [[s.text for s in line] for line in c.render_lines("hi", pad=False)] == [["hi!"]]
""",
    ]

    for script in pre_import_scripts:
        proc = subprocess.run(
            [sys.executable, "-c", script, rich_root, expected_console_file],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout


def test_unmodified_null_highlighter_still_takes_ascii_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unmodified NullHighlighter, highlighter=None, and highlight=False still use _try_render_ascii_line with 0 render_str calls."""
    fast_path_code = Console._try_render_ascii_line.__code__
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
    assert con_nh._try_render_ascii_line("hello", opts_nh) == "hello"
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

    # 3. Deleting an instance override restores the fast path (0 render_str calls)
    setattr(nh, "highlight", _append_bang)
    assert con_nh._try_render_ascii_line("hello", opts_nh) is None
    assert con_nh.render_lines("hello", opts_nh, pad=False) == [
        [Segment("hello!", None)]
    ]
    delattr(nh, "highlight")
    assert con_nh._try_render_ascii_line("hello", opts_nh) == "hello"
    fast_n, rstr_n, rendered, lines = _run_and_count(con_nh, opts_nh)
    assert fast_n == 2
    assert rstr_n == 0
    assert rendered == [Segment("hello"), Segment("\n")]
    assert lines == [[Segment("hello", None)]]

    # 4. highlight=False still takes fast path (0 render_str calls) even if NullHighlighter is patched
    with monkeypatch.context() as mp:
        mp.setattr(NullHighlighter, "highlight", lambda self, t: t.append("!"))
        con_no_hl = _make_hl_console(NullHighlighter(), width=20, highlight=False)
        opts_no_hl = con_no_hl.options.update(width=20, height=None, highlight=False)
        assert con_no_hl._try_render_ascii_line("hello", opts_no_hl) == "hello"
        fast_n, rstr_n, rendered, lines = _run_and_count(con_no_hl, opts_no_hl)
        assert fast_n == 2
        assert rstr_n == 0
        assert rendered == [Segment("hello"), Segment("\n")]
        assert lines == [[Segment("hello", None)]]


def test_null_highlighter_pre_import_fail_closed_none_and_pyc_file() -> None:
    """_default_highlighter_method fails closed on __file__=None and .pyc paths, while normal -OO keeps fast path."""
    assert rich.__file__ is not None
    assert console_module.__file__ is not None
    rich_root = os.path.dirname(os.path.dirname(os.path.abspath(rich.__file__)))
    expected_console_file = os.path.normcase(os.path.abspath(console_module.__file__))

    file_setup_modes: list[tuple[str, str]] = [
        ("none", "hl_mod.__file__ = None"),
        (
            "pyc",
            "assert isinstance(hl_mod.__file__, str) and hl_mod.__file__.endswith('.py'); "
            "hl_mod.__file__ = hl_mod.__file__ + 'c'",
        ),
        ("missing_attr", "delattr(hl_mod, '__file__')"),
    ]

    for mode_name, file_setup in file_setup_modes:
        scripts: list[tuple[str, str]] = [
            (
                f"{mode_name}:unpatched_fail_closed",
                f"""
import io, os, sys
sys.path.insert(0, sys.argv[1])
import rich.highlighter as hl_mod
assert "rich.console" not in sys.modules
{file_setup}
import rich.console as con_mod
assert os.path.normcase(os.path.abspath(con_mod.__file__)) == sys.argv[2], con_mod.__file__
assert con_mod._DEFAULT_NULL_HIGHLIGHT is None
assert con_mod._DEFAULT_HIGHLIGHTER_CALL is None
c = con_mod.Console(file=io.StringIO(), width=20, force_terminal=True, color_system="truecolor", highlighter=hl_mod.NullHighlighter(), _environ={{}})
opts = c.options.update(width=20, height=None, highlight=True)
assert c._try_render_ascii_line("hi", opts) is None
""",
            ),
            (
                f"{mode_name}:null_highlight_code",
                f"""
import io, os, sys
sys.path.insert(0, sys.argv[1])
import rich.highlighter as hl_mod
assert "rich.console" not in sys.modules
{file_setup}
def _evil_hl(self, text):
    text.append("!")
hl_mod.NullHighlighter.highlight.__code__ = _evil_hl.__code__
import rich.console as con_mod
assert os.path.normcase(os.path.abspath(con_mod.__file__)) == sys.argv[2], con_mod.__file__
c = con_mod.Console(file=io.StringIO(), width=20, force_terminal=True, color_system="truecolor", highlighter=hl_mod.NullHighlighter(), _environ={{}})
assert [s.text for s in c.render("hi")] == ["hi!", "\\n"]
assert [[s.text for s in line] for line in c.render_lines("hi", pad=False)] == [["hi!"]]
""",
            ),
            (
                f"{mode_name}:highlighter_call_code",
                f"""
import io, os, sys
sys.path.insert(0, sys.argv[1])
import rich.highlighter as hl_mod
assert "rich.console" not in sys.modules
{file_setup}
def _evil_call(self, text):
    res = text.copy() if isinstance(text, Text) else Text(text)
    res.stylize("bold red")
    res.append("!")
    return res
hl_mod.Highlighter.__call__.__code__ = _evil_call.__code__
import rich.console as con_mod
from rich.segment import Segment
from rich.style import Style
assert os.path.normcase(os.path.abspath(con_mod.__file__)) == sys.argv[2], con_mod.__file__
c = con_mod.Console(file=io.StringIO(), width=20, force_terminal=True, color_system="truecolor", highlighter=hl_mod.NullHighlighter(), _environ={{}})
bold_red = Style.parse("bold red")
assert list(c.render("hi")) == [Segment("hi", bold_red), Segment("!", Style.null()), Segment("\\n")]
assert c.render_lines("hi", pad=False) == [[Segment("hi", bold_red), Segment("!", Style.null())]]
""",
            ),
            (
                f"{mode_name}:spoofed_null_highlight",
                f"""
import io, os, sys
sys.path.insert(0, sys.argv[1])
import rich.highlighter as hl_mod
assert "rich.console" not in sys.modules
{file_setup}
def spoofed_hl(self, text):
    text.append("!")
spoofed_hl.__module__ = hl_mod.__name__
spoofed_hl.__qualname__ = "NullHighlighter.highlight"
assert "__wrapped__" not in spoofed_hl.__dict__
hl_mod.NullHighlighter.highlight = spoofed_hl
import rich.console as con_mod
assert os.path.normcase(os.path.abspath(con_mod.__file__)) == sys.argv[2], con_mod.__file__
c = con_mod.Console(file=io.StringIO(), width=20, force_terminal=True, color_system="truecolor", highlighter=hl_mod.NullHighlighter(), _environ={{}})
assert [s.text for s in c.render("hi")] == ["hi!", "\\n"]
assert [[s.text for s in line] for line in c.render_lines("hi", pad=False)] == [["hi!"]]
""",
            ),
            (
                f"{mode_name}:spoofed_highlighter_call",
                f"""
import io, os, sys
sys.path.insert(0, sys.argv[1])
import rich.highlighter as hl_mod
from rich.text import Text
assert "rich.console" not in sys.modules
{file_setup}
def spoofed_call(self, text):
    res = text.copy() if isinstance(text, Text) else Text(text)
    res.append("!")
    return res
spoofed_call.__module__ = hl_mod.__name__
spoofed_call.__qualname__ = "Highlighter.__call__"
assert "__wrapped__" not in spoofed_call.__dict__
hl_mod.Highlighter.__call__ = spoofed_call
import rich.console as con_mod
assert os.path.normcase(os.path.abspath(con_mod.__file__)) == sys.argv[2], con_mod.__file__
c = con_mod.Console(file=io.StringIO(), width=20, force_terminal=True, color_system="truecolor", highlighter=hl_mod.NullHighlighter(), _environ={{}})
assert [s.text for s in c.render("hi")] == ["hi!", "\\n"]
assert [[s.text for s in line] for line in c.render_lines("hi", pad=False)] == [["hi!"]]
""",
            ),
        ]

        for label, script in scripts:
            proc = subprocess.run(
                [sys.executable, "-c", script, rich_root, expected_console_file],
                capture_output=True,
                text=True,
                check=False,
            )
            assert (
                proc.returncode == 0
            ), f"{label} failed:\n{proc.stderr or proc.stdout}"

    # Normal .py import under python -OO still takes the ASCII fast path with 0 render_str calls
    oo_script = """
import io, os, sys
if sys.flags.optimize != 2:
    raise RuntimeError(f"expected -OO optimize=2, got {sys.flags.optimize}")
sys.path.insert(0, sys.argv[1])
import rich.console as con_mod
from rich.highlighter import NullHighlighter
if os.path.normcase(os.path.abspath(con_mod.__file__)) != sys.argv[2]:
    raise RuntimeError(f"wrong console file: {con_mod.__file__}")
if con_mod._DEFAULT_NULL_HIGHLIGHT is None or con_mod._DEFAULT_HIGHLIGHTER_CALL is None:
    raise RuntimeError("expected unmodified highlighter defaults under -OO")
c = con_mod.Console(file=io.StringIO(), width=20, force_terminal=True, color_system="truecolor", highlighter=NullHighlighter(), _environ={})
opts = c.options.update(width=20, height=None, highlight=True)
if c._try_render_ascii_line("hello", opts) != "hello":
    raise RuntimeError("expected _try_render_ascii_line fast path under -OO")
fast_code = con_mod.Console._try_render_ascii_line.__code__
rstr_code = con_mod.Console.render_str.__code__
fast_calls = 0
rstr_calls = 0
def _prof(frame, event, arg):
    global fast_calls, rstr_calls
    if event == "call":
        if frame.f_code is fast_code:
            fast_calls += 1
        elif frame.f_code is rstr_code:
            rstr_calls += 1
sys.setprofile(_prof)
try:
    list(c.render("hello", opts))
    c.render_lines("hello", opts, pad=False)
finally:
    sys.setprofile(None)
if fast_calls != 2 or rstr_calls != 0:
    raise RuntimeError(f"unexpected call counts under -OO: fast={fast_calls}, rstr={rstr_calls}")
"""
    proc_oo = subprocess.run(
        [sys.executable, "-OO", "-c", oo_script, rich_root, expected_console_file],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_oo.returncode == 0, proc_oo.stderr or proc_oo.stdout

    # PEP 451 frozen/in-memory loader (has_location=False -> no __file__ attribute)
    frozen_script = """
import importlib.abc, importlib.machinery, io, os, sys
sys.path.insert(0, sys.argv[1])
hl_path = os.path.join(sys.argv[1], "rich", "highlighter.py")
with open(hl_path, encoding="utf-8") as fh:
    hl_src = fh.read()

class _FrozenLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None
    def exec_module(self, module):
        exec(compile(hl_src, "<frozen rich.highlighter>", "exec"), module.__dict__)

class _FrozenFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "rich.highlighter":
            return importlib.machinery.ModuleSpec(fullname, _FrozenLoader(), origin="frozen")
        return None

sys.meta_path.insert(0, _FrozenFinder())
import rich.highlighter as hl_mod
assert not hasattr(hl_mod, "__file__")
import rich.console as con_mod
assert os.path.normcase(os.path.abspath(con_mod.__file__)) == sys.argv[2], con_mod.__file__
assert con_mod._DEFAULT_NULL_HIGHLIGHT is None
assert con_mod._DEFAULT_HIGHLIGHTER_CALL is None
c = con_mod.Console(file=io.StringIO(), width=20, force_terminal=True, color_system="truecolor", highlighter=hl_mod.NullHighlighter(), _environ={})
assert [s.text for s in c.render("hi")] == ["hi", "\\n"]
assert [[s.text for s in line] for line in c.render_lines("hi", pad=False)] == [["hi"]]
"""
    proc_frozen = subprocess.run(
        [sys.executable, "-c", frozen_script, rich_root, expected_console_file],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_frozen.returncode == 0, proc_frozen.stderr or proc_frozen.stdout


def test_console_and_highlighter_inplace_code_replacement_honored() -> None:
    """In-place __code__ replacement on Console.render_str, Console.render, and Highlighter.__call__ is honored."""
    bold_red = Style.parse("bold red")

    # 1. In-place Console.render_str.__code__ replacement
    orig_render_str_code = Console.render_str.__code__

    def _patched_render_str(self: Console, text: str, **kwargs: object) -> Text:
        return Text(f"CODE_RSTR<{text}>", style="bold red")

    try:
        Console.render_str.__code__ = _patched_render_str.__code__
        for con in (
            _make_console(width=20, highlight=False),
            _make_hl_console(NullHighlighter(), width=20, highlight=True),
        ):
            opts = con.options.update(width=20, height=None)
            assert con._try_render_ascii_line("hi", opts) is None
            assert list(con.render("hi", opts)) == [
                Segment("CODE_RSTR<hi>", bold_red),
                Segment("\n"),
            ]
            assert con.render_lines("hi", opts, pad=False) == [
                [Segment("CODE_RSTR<hi>", bold_red)]
            ]
    finally:
        Console.render_str.__code__ = orig_render_str_code

    # 2. In-place Console.render.__code__ replacement
    orig_render_code = Console.render.__code__

    def _patched_render(
        self: Console,
        renderable: RenderableType,
        options: ConsoleOptions | None = None,
    ) -> Iterable[Segment]:
        yield Segment(f"CODE_RENDER<{renderable}>")
        yield Segment("\n")

    try:
        Console.render.__code__ = _patched_render.__code__
        for con in (
            _make_console(width=20, highlight=False),
            _make_hl_console(NullHighlighter(), width=20, highlight=True),
        ):
            opts = con.options.update(width=20, height=None)
            assert list(con.render("hi", opts)) == [
                Segment("CODE_RENDER<hi>"),
                Segment("\n"),
            ]
            assert con.render_lines("hi", opts, pad=False) == [
                [Segment("CODE_RENDER<hi>", None)]
            ]
    finally:
        Console.render.__code__ = orig_render_code

    # 3. In-place Highlighter.__call__.__code__ replacement
    orig_hl_call_code = Highlighter.__call__.__code__

    def _patched_hl_call(self: Highlighter, text: str | Text) -> Text:
        res = text.copy() if isinstance(text, Text) else Text(text)
        res.stylize("bold red")
        res.append("!")
        return res

    try:
        Highlighter.__call__.__code__ = _patched_hl_call.__code__
        con_hl = _make_hl_console(NullHighlighter(), width=20, highlight=True)
        opts_hl = con_hl.options.update(width=20, height=None, highlight=True)
        assert con_hl._try_render_ascii_line("hi", opts_hl) is None
        assert list(con_hl.render("hi", opts_hl)) == [
            Segment("hi", bold_red),
            Segment("!", Style.null()),
            Segment("\n"),
        ]
        assert con_hl.render_lines("hi", opts_hl, pad=False) == [
            [Segment("hi", bold_red), Segment("!", Style.null())]
        ]
    finally:
        Highlighter.__call__.__code__ = orig_hl_call_code

    # 4. Restored original __code__ objects resume taking the fast path
    con_ok = _make_hl_console(NullHighlighter(), width=20, highlight=True)
    opts_ok = con_ok.options.update(width=20, height=None, highlight=True)
    assert con_ok._try_render_ascii_line("hi", opts_ok) == "hi"


def test_null_highlighter_subclasses_bypass_fast_path() -> None:
    """NullHighlighter subclasses overriding highlight, __call__, or __getattribute__ bypass the fast path."""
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

    cases: list[tuple[NullHighlighter, list[Segment], list[list[Segment]]]] = [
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
    ]

    for sub_hl, expected_render, expected_lines in cases:
        con = _make_hl_console(sub_hl, width=20, highlight=True)
        opts = con.options.update(width=20, height=None, highlight=True)
        assert con._try_render_ascii_line("hi", opts) is None
        assert list(con.render("hi", opts)) == expected_render
        assert con.render_lines("hi", opts, pad=False) == expected_lines
