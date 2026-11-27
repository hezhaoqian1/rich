"""Regression tests for Lines.justify(justify='full') trailing whitespace & metadata preservation."""

from __future__ import annotations

import io

from rich.cells import cell_len
from rich.console import Console
from rich.containers import Lines
from rich.style import Style
from rich.text import Span, Text


def _make_console(width: int = 12) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=25,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )


def test_full_justify_cjk_trailing_spaces_flushes_to_target_width() -> None:
    """Trailing ASCII spaces on a wrapped CJK line are stripped before full justification."""
    console = _make_console(width=12)
    console.print(Text("中文 测试   下段"), justify="full")
    assert console.export_text(styles=False) == "中文    测试\n下段\n"


def test_full_justify_preserves_text_layout_metadata() -> None:
    """Full justification preserves overflow, justify, no_wrap, end, and tab_size on joined lines."""
    console = _make_console(width=12)
    first = Text(
        "foo bar   ",
        overflow="ellipsis",
        justify="full",
        no_wrap=True,
        end="",
        tab_size=4,
    )
    lines = Lines([first, Text("last")])
    lines.justify(console, 12, justify="full")

    result = lines[0]
    assert result.plain == "foo      bar"
    assert cell_len(result.plain) == 12
    assert result.overflow == "ellipsis"
    assert result.justify == "full"
    assert result.no_wrap is True
    assert result.end == ""
    assert result.tab_size == 4


def test_full_justify_styled_line_does_not_double_apply_style() -> None:
    """Joining justified tokens keeps single style without double-applying line.style."""
    console = _make_console(width=12)
    styled = Text(
        "foo bar   ",
        style="bold red",
        spans=[Span(0, 3, "not bold blue")],
    )
    lines = Lines([styled, Text("last")])
    lines.justify(console, 12, justify="full")

    justified = lines[0]
    assert justified.plain == "foo      bar"
    assert justified.style == ""
    segments = list(justified.render(console, end=""))
    assert [(seg.text, seg.style) for seg in segments] == [
        ("foo", Style.parse("not bold blue")),
        ("      ", Style.parse("bold red")),
        ("bar", Style.parse("bold red")),
    ]


def test_full_justify_trailing_fullwidth_space_flushes_cjk_line() -> None:
    """Trailing fullwidth ideographic space (U+3000) is stripped before full justification."""
    console = _make_console(width=12)
    lines = Lines([Text("你好 世界\u3000"), Text("结束")])
    lines.justify(console, 12, justify="full")

    assert lines[0].plain == "你好    世界"
    assert cell_len(lines[0].plain) == 12


def test_full_justify_whitespace_only_and_single_word_trailing_spaces() -> None:
    """Whitespace-only and single-word lines with trailing spaces justify cleanly without crashing."""
    console = _make_console(width=12)
    lines = Lines([Text("   "), Text("foo   "), Text("last")])
    lines.justify(console, 12, justify="full")
    assert [line.plain for line in lines] == ["", "foo", "last"]
