"""Regression tests for Lines.justify(justify='full') whitespace, indentation, & metadata preservation."""

from __future__ import annotations

import io

import pytest

import rich.cells as rich_cells
import rich.containers as rich_containers
import rich.text as rich_text
from rich import box
from rich._unicode_data import _resolve_version as _resolve_unicode_version
from rich._unicode_data._versions import VERSIONS as UNICODE_VERSIONS
from rich.cells import cell_len
from rich.console import Console, JustifyMethod, OverflowMethod
from rich.containers import Lines
from rich.control import STRIP_CONTROL_CODES
from rich.style import Style, StyleType
from rich.table import Table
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


def test_full_justify_indented_multi_word_cjk_and_mixed_lines() -> None:
    """Leading indentation spaces stay verbatim while extra spaces distribute only across word gaps."""
    console = _make_console(width=20)
    lines = Lines(
        [
            Text("  缩进 中文 测试"),
            Text("  alpha 中文 beta"),
            Text("下一行文本内容"),
        ]
    )
    lines.justify(console, 20, justify="full")

    assert lines[0].plain == "  缩进   中文   测试"
    assert cell_len(lines[0].plain) == 20
    assert lines[1].plain == "  alpha  中文   beta"
    assert cell_len(lines[1].plain) == 20
    assert lines[2].plain == "下一行文本内容"

    console.print(Text("  缩进 中文 测试 下一行文本内容"), justify="full")
    assert console.export_text(styles=False) == "  缩进   中文   测试\n下一行文本内容\n"

    table_console = _make_console(width=30)
    table = Table(box=box.SQUARE, show_header=False)
    table.add_column(justify="full", width=20)
    table.add_row("  缩进 中文 测试 下一行文本内容")
    table_console.print(table)
    rendered_lines = table_console.export_text(styles=False).splitlines()
    assert rendered_lines == [
        "┌──────────────────────┐",
        "│   缩进   中文   测试 │",
        "│ 下一行文本内容       │",
        "└──────────────────────┘",
    ]
    assert {cell_len(row) for row in rendered_lines} == {24}


def test_full_justify_indented_single_word_cjk_not_shoved_right() -> None:
    """An indented single-word line keeps exact leading spaces and is not shoved to the right border."""
    console = _make_console(width=20)
    lines = Lines([Text("   单个缩进词"), Text("下一行比较长的内容")])
    lines.justify(console, 20, justify="full")
    assert [line.plain for line in lines] == ["   单个缩进词", "下一行比较长的内容"]

    console.print(Text("   单个缩进词 NextLineLongEnglish"), justify="full")
    assert console.export_text(styles=False) == "   单个缩进词\nNextLineLongEnglish\n"

    table_console = _make_console(width=30)
    table = Table(box=box.SQUARE, show_header=False)
    table.add_column(justify="full", width=20)
    table.add_row("   单个缩进词 NextLineLongEnglish")
    table_console.print(table)
    rendered_lines = table_console.export_text(styles=False).splitlines()
    assert rendered_lines == [
        "┌──────────────────────┐",
        "│    单个缩进词        │",
        "│ NextLineLongEnglish  │",
        "└──────────────────────┘",
    ]
    assert {cell_len(row) for row in rendered_lines} == {24}


def test_full_justify_styled_leading_spaces_and_spans_no_style_doubling() -> None:
    """Styled leading spaces, boundary-crossing spans, and single-word indents preserve styles without doubling."""
    console = _make_console(width=20)

    multi_word = Text(
        "  缩进 中文",
        style="bold red",
        spans=[Span(0, 2, "not bold green"), Span(2, 4, "not bold blue")],
        overflow="ellipsis",
        justify="full",
        no_wrap=True,
        end="",
        tab_size=4,
    )
    crossing_span = Text(
        "  缩进 中文",
        style="bold red",
        spans=[Span(0, 4, "not bold blue")],
    )
    single_word = Text(
        "   单个缩进词",
        style="bold red",
        spans=[Span(0, 3, "not bold green"), Span(3, 8, "not bold blue")],
        overflow="ellipsis",
        justify="full",
        no_wrap=True,
        end="",
        tab_size=4,
    )
    lines = Lines([multi_word, crossing_span, single_word, Text("last")])
    lines.justify(console, 14, justify="full")

    justified_multi = lines[0]
    assert justified_multi.plain == "  缩进    中文"
    assert cell_len(justified_multi.plain) == 14
    assert justified_multi.style == ""
    assert justified_multi.overflow == "ellipsis"
    assert justified_multi.justify == "full"
    assert justified_multi.no_wrap is True
    assert justified_multi.end == ""
    assert justified_multi.tab_size == 4
    assert [
        (seg.text, seg.style) for seg in justified_multi.render(console, end="")
    ] == [
        ("  ", Style.parse("not bold green")),
        ("缩进", Style.parse("not bold blue")),
        ("    ", Style.parse("bold red")),
        ("中文", Style.parse("bold red")),
    ]

    justified_crossing = lines[1]
    assert justified_crossing.plain == "  缩进    中文"
    assert justified_crossing.style == ""
    assert [
        (seg.text, seg.style) for seg in justified_crossing.render(console, end="")
    ] == [
        ("  ", Style.parse("not bold blue")),
        ("缩进", Style.parse("not bold blue")),
        ("    ", Style.parse("bold red")),
        ("中文", Style.parse("bold red")),
    ]

    justified_single = lines[2]
    assert justified_single.plain == "   单个缩进词"
    assert justified_single.style == ""
    assert justified_single.overflow == "ellipsis"
    assert justified_single.justify == "full"
    assert justified_single.no_wrap is True
    assert justified_single.end == ""
    assert justified_single.tab_size == 4
    assert [
        (seg.text, seg.style) for seg in justified_single.render(console, end="")
    ] == [
        ("   ", Style.parse("not bold green")),
        ("单个缩进词", Style.parse("not bold blue")),
    ]


def test_full_justify_all_spaces_and_leading_plus_trailing_spaces() -> None:
    """All-spaces lines and lines combining leading and trailing spaces justify cleanly."""
    console = _make_console(width=16)
    lines = Lines(
        [
            Text("    "),
            Text("  \u3000  ", style="bold red"),
            Text("  缩进 中文   "),
            Text("  你好 世界\u3000 "),
            Text("   单个缩进词   "),
            Text("last"),
        ]
    )
    lines.justify(console, 16, justify="full")

    assert [line.plain for line in lines] == [
        "",
        "",
        "  缩进      中文",
        "  你好      世界",
        "   单个缩进词",
        "last",
    ]
    assert lines[1].style == ""
    assert lines[1].spans == [Span(0, 0, "bold red")]
    assert list(lines[1].render(console, end="")) == []
    assert cell_len(lines[2].plain) == 16
    assert cell_len(lines[3].plain) == 16


def test_full_justify_indented_emoji_cjk_fullwidth_punctuation() -> None:
    """Indented lines mixing emoji, CJK, and full-width punctuation align to exact cell width."""
    console = _make_console(width=24)
    lines = Lines(
        [
            Text("  🚀 你好，世界！ 🎉"),
            Text("   🚀你好，世界！"),
            Text("结束"),
        ]
    )
    lines.justify(console, 24, justify="full")

    assert lines[0].plain == "  🚀   你好，世界！   🎉"
    assert cell_len(lines[0].plain) == 24
    assert lines[1].plain == "   🚀你好，世界！"
    assert lines[2].plain == "结束"


@pytest.mark.parametrize("width", [0, 1, 2, 4, 10, 11, 12])
def test_full_justify_indented_narrow_widths(width: int) -> None:
    """Narrow widths never hang or inflate leading spaces on indented CJK lines."""
    console = _make_console(width=max(width, 1))
    lines = Lines([Text("  缩进 中文"), Text("   单个"), Text("last")])
    lines.justify(console, width, justify="full")

    expected_first = "  缩进  中文" if width == 12 else "  缩进 中文"
    assert lines[0].plain == expected_first
    assert lines[1].plain == "   单个"
    assert lines[2].plain == "last"


def test_full_justify_indented_wrap_narrow_console_preserves_indent() -> None:
    """Wrapping an indented CJK line at narrow widths keeps exact leading indentation."""
    console = _make_console(width=8)
    console.print(Text("  缩进 中文 测试 下一行"), justify="full")
    rendered_lines = console.export_text(styles=False).splitlines()
    assert rendered_lines[0] == "  缩进"
    assert all(cell_len(row) <= 8 for row in rendered_lines)


def test_full_justify_indented_tabs_internal_gaps_and_base_style_only() -> None:
    """Expanded tab indentation, internal multi-spaces, base-style-only single word, and trivial Lines behave cleanly."""
    tab_console = _make_console(width=22)
    tab_lines = Text("\t缩进 中文 测试 下一行文本内容").wrap(
        tab_console, 22, justify="full", tab_size=4
    )
    assert [line.plain for line in tab_lines] == [
        "    缩进   中文   测试",
        "下一行文本内容",
    ]
    assert cell_len(tab_lines[0].plain) == 22

    console = _make_console(width=20)
    lines = Lines(
        [
            Text("  缩进  中文 测试"),
            Text(" \u3000缩进 中文"),
            Text("   单个缩进词", style="bold red"),
            Text("  末行 保持原样"),
        ]
    )
    lines.justify(console, 20, justify="full")

    assert lines[0].plain == "  缩进    中文  测试"
    assert cell_len(lines[0].plain) == 20
    assert lines[1].plain == " \u3000缩进         中文"
    assert cell_len(lines[1].plain) == 20
    assert lines[2].plain == "   单个缩进词"
    assert lines[2].style == ""
    assert [(seg.text, seg.style) for seg in lines[2].render(console, end="")] == [
        ("   单个缩进词", Style.parse("bold red")),
    ]
    assert lines[3].plain == "  末行 保持原样"

    empty_lines = Lines()
    empty_lines.justify(console, 20, justify="full")
    assert list(empty_lines) == []

    single_line = Lines([Text("  缩进 中文")])
    single_line.justify(console, 20, justify="full")
    assert [line.plain for line in single_line] == ["  缩进 中文"]


def test_full_justify_styled_empty_and_whitespace_only_lines_normalize_style() -> None:
    """Empty and whitespace-only non-final lines normalize base style via Text.join and keep metadata."""
    console = _make_console(width=12)
    metadata_line = Text(
        "  \u3000  ",
        style="on red",
        spans=[Span(0, 5, "italic")],
        overflow="ellipsis",
        justify="full",
        no_wrap=True,
        end="",
        tab_size=4,
    )
    lines = Lines(
        [
            Text(""),
            Text("", style="on red"),
            Text("    "),
            Text("    ", style="on red"),
            metadata_line,
            Text("\u3000\u3000"),
            Text("\u00a0\u00a0"),
            Text("\t\t"),
            Text("c"),
        ]
    )
    lines.justify(console, 12, justify="full")

    assert [line.plain for line in lines] == ["", "", "", "", "", "", "", "", "c"]
    for idx in (0, 2, 5, 6, 7):
        assert lines[idx].style == ""
        assert lines[idx].spans == []
    for idx in (1, 3, 4):
        assert lines[idx].style == ""
        assert lines[idx].spans == [Span(0, 0, "on red")]
        assert list(lines[idx].render(console, end="")) == []

    normalized = lines[4]
    assert normalized is not metadata_line
    assert normalized.overflow == "ellipsis"
    assert normalized.justify == "full"
    assert normalized.no_wrap is True
    assert normalized.end == ""
    assert normalized.tab_size == 4


def test_full_justify_leading_spaces_followed_by_combining_mark_or_zwj() -> None:
    """Leading-space split backs off before combining marks, ZWJ, VS16, or zero-width extenders."""
    console = _make_console(width=12)
    lines = Lines(
        [
            Text(
                "  \u0301 a b",
                style="bold red",
                spans=[Span(0, 3, "not bold blue")],
            ),
            Text(
                "  \u0301 a b",
                style="bold red",
                spans=[Span(0, 1, "not bold green"), Span(1, 3, "not bold blue")],
            ),
            Text("  \u200d🔥 a b"),
            Text(
                " \u0301 a b",
                style="bold red",
                spans=[Span(0, 2, "not bold blue")],
            ),
            Text(" \u200d🔥 a b"),
            Text(
                "  \ufe0f a b",
                style="bold red",
                spans=[Span(0, 3, "not bold blue")],
            ),
            Text(
                "  \u200b a b",
                style="bold red",
                spans=[Span(0, 3, "not bold blue")],
            ),
            Text("last"),
        ]
    )
    lines.justify(console, 12, justify="full")

    assert lines[0].plain == "  \u0301    a    b"
    assert cell_len(lines[0].plain) == 12
    assert [(seg.text, seg.style) for seg in lines[0].render(console, end="")] == [
        (" ", Style.parse("not bold blue")),
        (" \u0301", Style.parse("not bold blue")),
        ("    ", Style.parse("bold red")),
        ("a", Style.parse("bold red")),
        ("    ", Style.parse("bold red")),
        ("b", Style.parse("bold red")),
    ]

    assert lines[1].plain == "  \u0301    a    b"
    assert cell_len(lines[1].plain) == 12
    assert [(seg.text, seg.style) for seg in lines[1].render(console, end="")] == [
        (" ", Style.parse("not bold green")),
        (" \u0301", Style.parse("not bold blue")),
        ("    ", Style.parse("bold red")),
        ("a", Style.parse("bold red")),
        ("    ", Style.parse("bold red")),
        ("b", Style.parse("bold red")),
    ]

    assert lines[2].plain == "  \u200d🔥    a    b"
    assert cell_len(lines[2].plain) == 12

    assert lines[3].plain == " \u0301    a     b"
    assert cell_len(lines[3].plain) == 12
    assert [(seg.text, seg.style) for seg in lines[3].render(console, end="")] == [
        (" \u0301", Style.parse("not bold blue")),
        ("    ", Style.parse("bold red")),
        ("a", Style.parse("bold red")),
        ("     ", Style.parse("bold red")),
        ("b", Style.parse("bold red")),
    ]

    assert lines[4].plain == " \u200d🔥    a     b"
    assert cell_len(lines[4].plain) == 12

    assert lines[5].plain == "  \ufe0f    a    b"
    assert cell_len(lines[5].plain) == 12
    assert [(seg.text, seg.style) for seg in lines[5].render(console, end="")] == [
        (" ", Style.parse("not bold blue")),
        (" \ufe0f", Style.parse("not bold blue")),
        ("    ", Style.parse("bold red")),
        ("a", Style.parse("bold red")),
        ("    ", Style.parse("bold red")),
        ("b", Style.parse("bold red")),
    ]

    assert lines[6].plain == "  \u200b    a    b"
    assert cell_len(lines[6].plain) == 12
    assert [(seg.text, seg.style) for seg in lines[6].render(console, end="")] == [
        (" ", Style.parse("not bold blue")),
        (" \u200b", Style.parse("not bold blue")),
        ("    ", Style.parse("bold red")),
        ("a", Style.parse("bold red")),
        ("    ", Style.parse("bold red")),
        ("b", Style.parse("bold red")),
    ]

    assert lines[7].plain == "last"


def test_full_justify_combining_or_zwj_single_word_and_internal_spaces() -> None:
    """Single-word and internal-space combining/ZWJ clusters never split mid-grapheme or lose width."""
    console = _make_console(width=12)
    lines = Lines(
        [
            Text("  \u0301ab"),
            Text("  \u200d🔥ab"),
            Text("  \u0301"),
            Text("  \u200d🔥"),
            Text("a \u200d🔥 b"),
            Text("a  \u200d🔥 b"),
            Text("last"),
        ]
    )
    lines.justify(console, 12, justify="full")

    assert lines[0].plain == "  \u0301ab"
    assert lines[1].plain == "  \u200d🔥ab"
    assert lines[2].plain == "  \u0301"
    assert lines[3].plain == "  \u200d🔥"
    assert lines[4].plain == "a \u200d🔥         b"
    assert cell_len(lines[4].plain) == 12
    assert lines[5].plain == "a     \u200d🔥     b"
    assert cell_len(lines[5].plain) == 12
    assert lines[6].plain == "last"


def test_full_justify_ascii_control_characters_preserve_space_boundaries() -> None:
    """ASCII lines with surviving C0/DEL control characters justify all space boundaries and keep indent."""
    console = _make_console(width=12)
    lines = Lines(
        [
            Text("a \tfoo"),
            Text("a \x00foo"),
            Text("a \x1bfoo"),
            Text("a \nfoo"),
            Text("a \x7ffoo"),
            Text("a \t b"),
            Text("a \x00 b"),
            Text("a  \t b"),
            Text(
                "  \t a b",
                style="bold red",
                spans=[Span(0, 2, "not bold green"), Span(2, 3, "not bold blue")],
            ),
            Text(
                "  \t a b",
                style="bold red",
                spans=[Span(0, 3, "not bold blue")],
            ),
            Text("last"),
        ]
    )
    lines.justify(console, 12, justify="full")

    assert lines[0].plain == "a        \tfoo"
    assert cell_len(lines[0].plain) == 12
    assert lines[1].plain == "a        \x00foo"
    assert cell_len(lines[1].plain) == 12
    assert lines[2].plain == "a        \x1bfoo"
    assert cell_len(lines[2].plain) == 12
    assert lines[3].plain == "a        \nfoo"
    assert cell_len(lines[3].plain) == 12
    assert lines[4].plain == "a        \x7ffoo"
    assert cell_len(lines[4].plain) == 12
    assert lines[5].plain == "a     \t     b"
    assert cell_len(lines[5].plain) == 12
    assert lines[6].plain == "a     \x00     b"
    assert cell_len(lines[6].plain) == 12
    assert lines[7].plain == "a      \t    b"
    assert cell_len(lines[7].plain) == 12

    assert lines[8].plain == "  \t    a    b"
    assert cell_len(lines[8].plain) == 12
    assert [(seg.text, seg.style) for seg in lines[8].render(console, end="")] == [
        ("  ", Style.parse("not bold green")),
        ("\t", Style.parse("not bold blue")),
        ("    ", Style.parse("bold red")),
        ("a", Style.parse("bold red")),
        ("    ", Style.parse("bold red")),
        ("b", Style.parse("bold red")),
    ]

    assert lines[9].plain == "  \t    a    b"
    assert cell_len(lines[9].plain) == 12
    assert [(seg.text, seg.style) for seg in lines[9].render(console, end="")] == [
        ("  ", Style.parse("not bold blue")),
        ("\t", Style.parse("not bold blue")),
        ("    ", Style.parse("bold red")),
        ("a", Style.parse("bold red")),
        ("    ", Style.parse("bold red")),
        ("b", Style.parse("bold red")),
    ]

    assert lines[10].plain == "last"


def test_full_justify_non_ascii_control_characters_and_zwj_hybrids() -> None:
    """Non-ASCII lines with C0/DEL/C1 controls and control+ZWJ sequences justify space boundaries accurately."""
    console = _make_console(width=18)
    lines = Lines(
        [
            Text("中文 \t测试"),
            Text("中文 \x00测试"),
            Text("中文 \x80测试"),
            Text("中文  \t 测试"),
            Text(" \x80中文"),
            Text("last"),
        ]
    )
    lines.justify(console, 16, justify="full")

    assert lines[0].plain == "中文        \t测试"
    assert cell_len(lines[0].plain) == 16
    assert lines[1].plain == "中文        \x00测试"
    assert cell_len(lines[1].plain) == 16
    assert lines[2].plain == "中文        \x80测试"
    assert cell_len(lines[2].plain) == 16
    assert lines[3].plain == "中文     \t   测试"
    assert cell_len(lines[3].plain) == 16
    assert lines[4].plain == " \x80中文"
    assert lines[5].plain == "last"

    zwj_lines = Lines(
        [
            Text("中文 \t\u200d🔥 测试"),
            Text(
                "  \t\u200d🔥 中文 测试",
                style="bold red",
                spans=[Span(0, 2, "not bold green"), Span(2, 5, "not bold blue")],
            ),
            Text(
                "  \x80 中文 测试",
                style="bold red",
                spans=[Span(0, 2, "not bold green"), Span(2, 3, "not bold blue")],
            ),
            Text("last"),
        ]
    )
    zwj_lines.justify(console, 18, justify="full")

    assert zwj_lines[0].plain == "中文     \t\u200d🔥     测试"
    assert cell_len(zwj_lines[0].plain) == 18

    assert zwj_lines[1].plain == "  \t\u200d🔥    中文    测试"
    assert cell_len(zwj_lines[1].plain) == 18
    assert [(seg.text, seg.style) for seg in zwj_lines[1].render(console, end="")] == [
        ("  ", Style.parse("not bold green")),
        ("\t\u200d🔥", Style.parse("not bold blue")),
        ("    ", Style.parse("bold red")),
        ("中文", Style.parse("bold red")),
        ("    ", Style.parse("bold red")),
        ("测试", Style.parse("bold red")),
    ]

    assert zwj_lines[2].plain == "  \x80    中文    测试"
    assert cell_len(zwj_lines[2].plain) == 18
    assert [(seg.text, seg.style) for seg in zwj_lines[2].render(console, end="")] == [
        ("  ", Style.parse("not bold green")),
        ("\x80", Style.parse("not bold blue")),
        ("    ", Style.parse("bold red")),
        ("中文", Style.parse("bold red")),
        ("    ", Style.parse("bold red")),
        ("测试", Style.parse("bold red")),
    ]

    assert zwj_lines[3].plain == "last"


def test_full_justify_all_c0_del_c1_control_codes_space_boundaries() -> None:
    """Every surviving C0/DEL and C1 control code preserves space boundaries for both ASCII and CJK lines."""
    console = _make_console(width=16)
    surviving_ascii = [
        chr(cp) for cp in (*range(0x20), 0x7F) if cp not in STRIP_CONTROL_CODES
    ]
    c1_controls = [chr(cp) for cp in range(0x80, 0xA0)]
    assert len(surviving_ascii) == 28
    assert len(c1_controls) == 32

    for ctrl in (*surviving_ascii, *c1_controls):
        ascii_lines = Lines([Text(f"a {ctrl}foo"), Text("last")])
        ascii_lines.justify(console, 12, justify="full")
        assert ascii_lines[0].plain == f"a        {ctrl}foo"
        assert cell_len(ascii_lines[0].plain) == 12

        cjk_lines = Lines([Text(f"中文 {ctrl}测试"), Text("last")])
        cjk_lines.justify(console, 16, justify="full")
        assert cjk_lines[0].plain == f"中文        {ctrl}测试"
        assert cell_len(cjk_lines[0].plain) == 16


class _RefText(Text):
    """Trivial Text subclass that bypasses exact-Text fast paths for differential parity."""


def _snapshot_justified(lines: Lines, console: Console) -> list[
    tuple[
        str,
        int,
        list[Span],
        StyleType,
        JustifyMethod | None,
        OverflowMethod | None,
        bool | None,
        str,
        int | None,
        list[tuple[str, Style | None]],
    ]
]:
    return [
        (
            line.plain,
            len(line),
            list(line.spans),
            line.style,
            line.justify,
            line.overflow,
            line.no_wrap,
            line.end,
            line.tab_size,
            [(seg.text, seg.style) for seg in line.render(console, end=line.end)],
        )
        for line in lines
    ]


def test_justify_differential_parity_all_modes_widths_and_graphemes() -> None:
    """Lines.justify on exact Text matches _RefText across all 4 justify x 4 overflow x widths and wide graphemes."""
    console = _make_console(width=20)
    justifies: tuple[JustifyMethod, ...] = ("left", "center", "right", "full")
    overflows: tuple[OverflowMethod, ...] = ("fold", "crop", "ellipsis", "ignore")
    widths = (0, 1, 2, 3, 5, 8, 12, 20)
    samples = (
        "",
        "   ",
        "hello",
        "hello world  ",
        "中文",
        "中文 测试  ",
        "🚀🔥",
        "👨\u200d👩\u200d👧\u200d👦",
        "❤\ufe0f",
        "⚠\ufe0f",
        "☝\U0001f3fd",
        "🇨🇳🇺🇸",
        "e\u0301",
        "\u3000" * 5,
        "a\x00b",
        "  a b  ",
        "  中文 测试  ",
    )

    for sample in samples:
        span_variants: list[list[Span]] = [[]]
        if sample:
            span_variants.append(
                [Span(0, len(sample), "bold"), Span(0, max(1, len(sample) // 2), "red")]
            )
        for spans in span_variants:
            for width in widths:
                for justify in justifies:
                    for overflow in overflows:
                        fast_items = [
                            Text(sample, style="cyan", spans=list(spans)),
                            Text("tail 中文", style="green"),
                        ]
                        ref_items = [
                            _RefText(sample, style="cyan", spans=list(spans)),
                            _RefText("tail 中文", style="green"),
                        ]
                        fast_lines = Lines(fast_items)
                        ref_lines = Lines(ref_items)
                        fast_lines.justify(
                            console, width, justify=justify, overflow=overflow
                        )
                        ref_lines.justify(
                            console, width, justify=justify, overflow=overflow
                        )
                        assert _snapshot_justified(
                            fast_lines, console
                        ) == _snapshot_justified(ref_lines, console)


def test_justify_leading_zwj_theorem_guard_parity() -> None:
    """Leading-ZWJ and zero-width+ZWJ strings match _RefText under center & right justification."""
    console = _make_console(width=20)
    samples = (
        "\u200dA",
        "\u0301\u200dA",
        "  \u200dA  ",
        "\u200d🔥",
        "\u200d",
        "\x00\u200dA",
    )
    justifies: tuple[JustifyMethod, ...] = ("center", "right")
    overflows: tuple[OverflowMethod, ...] = ("fold", "crop", "ellipsis", "ignore")
    widths = (0, 1, 2, 3, 5, 8, 12)

    for sample in samples:
        spans = [Span(0, len(sample), "bold magenta")]
        for width in widths:
            for justify in justifies:
                for overflow in overflows:
                    fast = Lines([Text(sample, spans=list(spans))])
                    ref = Lines([_RefText(sample, spans=list(spans))])
                    fast.justify(console, width, justify=justify, overflow=overflow)
                    ref.justify(console, width, justify=justify, overflow=overflow)
                    assert _snapshot_justified(fast, console) == _snapshot_justified(
                        ref, console
                    )


def test_justify_text_subclass_override_hooks_still_called() -> None:
    """Lines.justify still calls overridden truncate/rstrip/pad_left/pad_right on Text subclasses."""
    console = _make_console(width=12)
    calls: list[str] = []

    class _TrackedText(Text):
        def truncate(
            self,
            max_width: int,
            *,
            overflow: OverflowMethod | None = None,
            pad: bool = False,
        ) -> None:
            calls.append(f"truncate:{pad}")
            super().truncate(max_width, overflow=overflow, pad=pad)

        def rstrip(self) -> None:
            calls.append("rstrip")
            super().rstrip()

        def pad_left(self, count: int, character: str = " ") -> None:
            calls.append(f"pad_left:{count}")
            super().pad_left(count, character)

        def pad_right(self, count: int, character: str = " ") -> None:
            calls.append(f"pad_right:{count}")
            super().pad_right(count, character)

    subclass_cases: tuple[tuple[JustifyMethod, list[str]], ...] = (
        ("left", ["truncate:True"]),
        ("center", ["rstrip", "truncate:False", "pad_left:3", "pad_right:3"]),
        ("right", ["rstrip", "truncate:False", "pad_left:6"]),
        ("full", ["rstrip"]),
    )
    for justify, expected_calls in subclass_cases:
        calls.clear()
        lines = Lines([_TrackedText("中文 "), _TrackedText("last")])
        if justify != "full":
            lines = Lines([_TrackedText("中文 ")])
        lines.justify(console, 10, justify=justify, overflow="fold")
        assert calls == expected_calls


def test_justify_live_unicode_version_flips_all_21_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lines.justify tracks live UNICODE_VERSION env flips across all 21 Unicode versions."""
    console = _make_console(width=16)
    samples = ("☝\U0001f3fd", "❤\ufe0f", "⚠\ufe0f", "🇨🇳🇺🇸", "\u200d🔥", "中文 测试")
    justifies: tuple[JustifyMethod, ...] = ("left", "center", "right", "full")
    overflows: tuple[OverflowMethod, ...] = ("fold", "ellipsis", "ignore")

    for version in UNICODE_VERSIONS:
        monkeypatch.setenv("UNICODE_VERSION", version)
        for sample in samples:
            for width in (1, 2, 6, 12):
                for justify in justifies:
                    for overflow in overflows:
                        fast = Lines([Text(sample), Text("end")])
                        ref = Lines([_RefText(sample), _RefText("end")])
                        fast.justify(console, width, justify=justify, overflow=overflow)
                        ref.justify(console, width, justify=justify, overflow=overflow)
                        assert _snapshot_justified(
                            fast, console
                        ) == _snapshot_justified(ref, console)


def test_justify_single_measure_and_lazy_unicode_version_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lines.justify skips cell_len & version resolution on printable ASCII and measures/resolves once on CJK."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    console = _make_console(width=20)
    cell_len_calls = 0
    resolve_calls = 0
    real_cell_len = rich_cells.cell_len
    real_resolve = _resolve_unicode_version

    def _counting_cell_len(text: str, unicode_version: str = "auto") -> int:
        nonlocal cell_len_calls
        cell_len_calls += 1
        return real_cell_len(text, unicode_version)

    def _counting_resolve(version: str = "auto") -> str:
        nonlocal resolve_calls
        resolve_calls += 1
        return real_resolve(version)

    monkeypatch.setattr(rich_containers, "cell_len", _counting_cell_len)
    monkeypatch.setattr(rich_text, "cell_len", _counting_cell_len)
    monkeypatch.setattr(rich_cells, "_resolve_unicode_version", _counting_resolve)
    monkeypatch.setattr(rich_text, "_resolve_unicode_version", _counting_resolve)
    monkeypatch.setattr(
        rich_containers, "_resolve_unicode_version", _counting_resolve, raising=False
    )

    # Pure printable ASCII: 0 cell_len calls and 0 version resolutions across all 4 justify modes
    all_justifies: tuple[JustifyMethod, ...] = ("left", "center", "right", "full")
    for justify in all_justifies:
        cell_len_calls = 0
        resolve_calls = 0
        ascii_lines = Lines([Text("hello world"), Text("foo bar"), Text("last")])
        ascii_lines.justify(console, 20, justify=justify, overflow="fold")
        assert cell_len_calls == 0, f"expected 0 cell_len calls for ASCII {justify}"
        assert resolve_calls == 0, f"expected 0 resolve calls for ASCII {justify}"

    # Multi-line CJK: resolves UNICODE_VERSION at most once and measures each line at most once for center/right
    for justify in all_justifies:
        cell_len_calls = 0
        resolve_calls = 0
        cjk_lines = Lines(
            [
                Text("中文 测试"),
                Text("日本語 テスト"),
                Text("한국어 테스트"),
                Text("末行"),
            ]
        )
        cjk_lines.justify(console, 20, justify=justify, overflow="fold")
        assert (
            resolve_calls == 1
        ), f"expected 1 resolve call for CJK {justify}, got {resolve_calls}"
        if justify in ("center", "right"):
            assert cell_len_calls == len(
                cjk_lines
            ), f"expected 1 cell_len per line for CJK {justify}, got {cell_len_calls}"
