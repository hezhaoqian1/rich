"""Regression tests for Console.render and Console.render_lines ASCII fast-path invariants."""

from __future__ import annotations

import io
from typing import Any, Iterable

import pytest

from rich.cells import cell_len
from rich.console import (
    Console,
    ConsoleOptions,
    JustifyMethod,
    OverflowMethod,
    RenderResult,
)
from rich.segment import Segment
from rich.style import Style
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
