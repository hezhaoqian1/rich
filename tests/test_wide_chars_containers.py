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


def _capture_full_justify_osc8(
    renderable: Text | str,
    width: int,
    *,
    markup: bool = True,
) -> tuple[str, list[tuple[str, str, str]]]:
    """Print renderable with justify='full' and return (plain_text, [(id, url, body)])."""
    import re

    osc8_re = re.compile(
        r"\x1b\]8;id=([^;]*);([^\x1b]+)\x1b\\(.*?)\x1b\]8;;\x1b\\", re.DOTALL
    )
    ansi_re = re.compile(r"\x1b\[[0-9;]*m")
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=width,
        height=25,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=markup,
        highlight=False,
        _environ={},
    )
    console.print(renderable, justify="full")
    matches = [
        (link_id, url, ansi_re.sub("", body))
        for link_id, url, body in osc8_re.findall(buf.getvalue())
    ]
    return console.export_text(styles=False), matches


def test_full_justify_adjacent_distinct_same_url_links_do_not_leak_onto_gap() -> None:
    """Two distinct same-URL links separated by a space keep the expanded gap unlinked."""
    url_a = "https://a.com"
    url_ex = "https://example.com"

    # 1. console.print with markup (ASCII & CJK)
    for markup, width, first, second, expected_first_line, url in (
        (
            f"[link={url_ex}]click[/link] [link={url_ex}]here[/link] more",
            14,
            "click",
            "here",
            "click     here",
            url_ex,
        ),
        (
            f"[link={url_a}]中文[/link] [link={url_a}]文档[/link] 更多",
            12,
            "中文",
            "文档",
            "中文    文档",
            url_a,
        ),
    ):
        plain, matches = _capture_full_justify_osc8(markup, width)
        assert plain.splitlines()[0] == expected_first_line
        assert cell_len(plain.splitlines()[0]) == width
        assert len(matches) == 2
        (id1, u1, body1), (id2, u2, body2) = matches
        assert (u1, body1) == (url, first)
        assert (u2, body2) == (url, second)
        assert id1 != "" and id2 != "" and id1 != id2

        # Also inspect rendered segments directly via Console.render
        con = _make_console(width=width)
        text = Text.from_markup(markup)
        opts = con.options.update(width=width, justify="full")
        first_line_segs = [seg for seg in con.render(text, opts) if seg.text != "\n"][
            :3
        ]
        assert [seg.text for seg in first_line_segs] == [
            first,
            " " * (width - cell_len(first) - cell_len(second)),
            second,
        ]
        assert first_line_segs[0].style is not None
        assert first_line_segs[0].style.link == url
        assert first_line_segs[1].style is None or first_line_segs[1].style.link is None
        assert first_line_segs[2].style is not None
        assert first_line_segs[2].style.link == url
        assert first_line_segs[0].style._link_id != first_line_segs[2].style._link_id

    # 2. Direct Text.wrap AND console.print across raw markup, raw string spans,
    #    distinct Style instances, and a reused single Style(link=url) instance
    shared_ascii = Style(link=url_ex)
    shared_cjk = Style(link=url_a)
    variants: list[tuple[Text, int, str, str, str]] = [
        (
            Text.from_markup(
                f"[link={url_ex}]click[/link] [link={url_ex}]here[/link] more"
            ),
            14,
            "click",
            "here",
            url_ex,
        ),
        (
            Text(
                "click here more",
                spans=[
                    Span(0, 5, f"link {url_ex}"),
                    Span(6, 10, f"link {url_ex}"),
                ],
            ),
            14,
            "click",
            "here",
            url_ex,
        ),
        (
            Text(
                "click here more",
                spans=[
                    Span(0, 5, Style(link=url_ex)),
                    Span(6, 10, Style(link=url_ex)),
                ],
            ),
            14,
            "click",
            "here",
            url_ex,
        ),
        (
            Text(
                "click here more",
                spans=[
                    Span(0, 5, shared_ascii),
                    Span(6, 10, shared_ascii),
                ],
            ),
            14,
            "click",
            "here",
            url_ex,
        ),
        (
            Text.from_markup(
                f"[link={url_a}]中文[/link] [link={url_a}]文档[/link] 更多"
            ),
            12,
            "中文",
            "文档",
            url_a,
        ),
        (
            Text(
                "中文 文档 更多",
                spans=[
                    Span(0, 2, f"link {url_a}"),
                    Span(3, 5, f"link {url_a}"),
                ],
            ),
            12,
            "中文",
            "文档",
            url_a,
        ),
        (
            Text(
                "中文 文档 更多",
                spans=[
                    Span(0, 2, Style(link=url_a)),
                    Span(3, 5, Style(link=url_a)),
                ],
            ),
            12,
            "中文",
            "文档",
            url_a,
        ),
        (
            Text(
                "中文 文档 更多",
                spans=[
                    Span(0, 2, shared_cjk),
                    Span(3, 5, shared_cjk),
                ],
            ),
            12,
            "中文",
            "文档",
            url_a,
        ),
    ]
    for text, width, first, second, url in variants:
        con = _make_console(width=width)
        wrapped = text.wrap(con, width, justify="full")
        segs = list(wrapped[0].render(con, end=""))
        assert [seg.text for seg in segs] == [
            first,
            " " * (width - cell_len(first) - cell_len(second)),
            second,
        ]
        assert segs[0].style is not None and segs[0].style.link == url
        assert segs[1].style is None or segs[1].style.link is None
        assert segs[2].style is not None and segs[2].style.link == url

        _, matches = _capture_full_justify_osc8(text, width, markup=False)
        assert len(matches) == 2
        assert [m[2] for m in matches] == [first, second]
        assert matches[0][0] != "" and matches[1][0] != ""
        assert matches[0][0] != matches[1][0]

    # 3. Enclosing non-link style (e.g. [on yellow]) is preserved on the unlinked gap
    yellow_bg = Style.parse("on yellow").bgcolor
    for markup, width, first, second, url in (
        (
            f"[on yellow][link={url_ex}]click[/link] [link={url_ex}]here[/link] more[/on yellow]",
            14,
            "click",
            "here",
            url_ex,
        ),
        (
            f"[on yellow][link={url_a}]中文[/link] [link={url_a}]文档[/link] 更多[/on yellow]",
            12,
            "中文",
            "文档",
            url_a,
        ),
    ):
        text = Text.from_markup(markup)
        con = _make_console(width=width)
        wrapped = text.wrap(con, width, justify="full")
        wrapped_segs = list(wrapped[0].render(con, end=""))
        assert len(wrapped_segs) == 3
        assert wrapped_segs[1].text.strip() == "" and len(wrapped_segs[1].text) >= 4
        assert wrapped_segs[1].style is not None
        assert wrapped_segs[1].style.link is None
        assert wrapped_segs[1].style.bgcolor == yellow_bg

        opts = con.options.update(width=width, justify="full")
        rendered_segs = [seg for seg in con.render(text, opts) if seg.text != "\n"][:3]
        assert rendered_segs[0].style is not None and rendered_segs[0].style.link == url
        assert rendered_segs[0].style.bgcolor == yellow_bg
        assert rendered_segs[1].style is not None
        assert rendered_segs[1].style.link is None
        assert rendered_segs[1].style.bgcolor == yellow_bg
        assert rendered_segs[2].style is not None and rendered_segs[2].style.link == url
        assert rendered_segs[2].style.bgcolor == yellow_bg
        assert rendered_segs[0].style._link_id != rendered_segs[2].style._link_id

        _, matches = _capture_full_justify_osc8(markup, width)
        assert len(matches) == 2
        assert [m[2] for m in matches] == [first, second]
        assert matches[0][0] != matches[1][0]


def test_full_justify_single_wrapped_link_and_inline_bold_keep_link_id() -> None:
    """Single wrapped links (including inline [b]...[/b]) keep link and single _link_id on expanded gaps."""
    url_ex = "https://example.com"
    url_a = "https://a.com"

    # 1. Single wrapped link via console.print AND direct Text.wrap (raw string & pre-resolved Style)
    pre_ex = Style(link=url_ex)
    pre_a = Style(link=url_a)
    single_cases: list[tuple[Text, int, str, str | None]] = [
        (Text.from_markup(f"[link={url_ex}]click here more[/link]"), 14, url_ex, None),
        (
            Text("click here more", spans=[Span(0, 15, f"link {url_ex}")]),
            14,
            url_ex,
            None,
        ),
        (
            Text("click here more", spans=[Span(0, 15, pre_ex)]),
            14,
            url_ex,
            pre_ex._link_id,
        ),
        (Text("click here more", style=pre_ex), 14, url_ex, pre_ex._link_id),
        (Text.from_markup(f"[link={url_a}]中文 文档 更多[/link]"), 12, url_a, None),
        (
            Text("中文 文档 更多", spans=[Span(0, 8, f"link {url_a}")]),
            12,
            url_a,
            None,
        ),
        (
            Text("中文 文档 更多", spans=[Span(0, 8, pre_a)]),
            12,
            url_a,
            pre_a._link_id,
        ),
        (Text("中文 文档 更多", style=pre_a), 12, url_a, pre_a._link_id),
    ]
    for text, width, url, expected_direct_id in single_cases:
        con = _make_console(width=width)
        wrapped = text.wrap(con, width, justify="full")
        segs = list(wrapped[0].render(con, end=""))
        gap_segs = [seg for seg in segs if seg.text.strip() == "" and "  " in seg.text]
        assert gap_segs
        for seg in segs:
            assert seg.style is not None and seg.style.link == url
        if expected_direct_id is not None:
            assert all(
                isinstance(span.style, Style)
                and span.style._link_id == expected_direct_id
                for span in wrapped[0].spans
            )

        plain, matches = _capture_full_justify_osc8(text, width, markup=False)
        assert cell_len(plain.splitlines()[0]) == width
        assert len(matches) >= 2
        assert all(m[1] == url for m in matches)
        assert any("  " in m[2] for m in matches)
        assert matches[0][0] != "" and len({m[0] for m in matches}) == 1
        assert "".join(m[2] for m in matches) == plain.replace("\n", "")

    # 2. Inline [b]...[/b] inside a single link keeps expanded space unbolded with the SAME _link_id
    for markup, width, first, second, tail, url in (
        (
            f"[link={url_ex}][b]click[/b] here more[/link]",
            14,
            "click",
            "here",
            "more",
            url_ex,
        ),
        (
            f"[link={url_a}][b]中文[/b] 文档 更多[/link]",
            12,
            "中文",
            "文档",
            "更多",
            url_a,
        ),
    ):
        text = Text.from_markup(markup)
        con = _make_console(width=width)

        # Direct Text.wrap
        wrapped = text.wrap(con, width, justify="full")
        w_segs = list(wrapped[0].render(con, end=""))
        assert [seg.text for seg in w_segs] == [
            first,
            " " * (width - cell_len(first) - cell_len(second)),
            second,
        ]
        assert w_segs[0].style is not None and w_segs[0].style.bold is True
        assert w_segs[0].style.link == url
        assert w_segs[1].style is not None and not w_segs[1].style.bold
        assert w_segs[1].style.link == url
        assert w_segs[2].style is not None and not w_segs[2].style.bold
        assert w_segs[2].style.link == url

        # console.render + console.print (single unified _link_id across bold word, unbold gap, next word, next line)
        opts = con.options.update(width=width, justify="full")
        r_segs = [seg for seg in con.render(text, opts) if seg.text != "\n"]
        assert [seg.text for seg in r_segs] == [
            first,
            " " * (width - cell_len(first) - cell_len(second)),
            second,
            tail,
        ]
        assert r_segs[0].style is not None and r_segs[0].style.bold is True
        assert r_segs[1].style is not None and not r_segs[1].style.bold
        assert r_segs[2].style is not None and not r_segs[2].style.bold
        assert r_segs[3].style is not None and not r_segs[3].style.bold
        assert all(seg.style is not None and seg.style.link == url for seg in r_segs)
        link_ids = {seg.style._link_id for seg in r_segs if seg.style is not None}
        assert len(link_ids) == 1 and next(iter(link_ids)) != ""

        _, matches = _capture_full_justify_osc8(markup, width)
        assert len(matches) >= 3
        assert all(m[1] == url for m in matches)
        assert any("  " in m[2] for m in matches)
        assert len({m[0] for m in matches}) == 1 and matches[0][0] != ""


def test_full_justify_different_url_links_and_whitespace_edges() -> None:
    """Different-URL links stay unlinked across gaps; leading/consecutive spaces and non-link text stay accurate."""
    url_a = "https://a.com"
    url_b = "https://b.com"

    # 1. Two distinct different-URL links + space -> gap unlinked
    for markup, width, first, second in (
        (
            f"[link={url_a}]click[/link] [link={url_b}]here[/link] more",
            14,
            "click",
            "here",
        ),
        (
            f"[link={url_a}]中文[/link] [link={url_b}]文档[/link] 更多",
            12,
            "中文",
            "文档",
        ),
    ):
        text = Text.from_markup(markup)
        con = _make_console(width=width)
        wrapped = text.wrap(con, width, justify="full")
        segs = list(wrapped[0].render(con, end=""))
        assert len(segs) == 3
        assert segs[0].style is not None and segs[0].style.link == url_a
        assert segs[1].style is None or segs[1].style.link is None
        assert segs[2].style is not None and segs[2].style.link == url_b

        _, matches = _capture_full_justify_osc8(markup, width)
        assert len(matches) == 2
        assert [(m[1], m[2]) for m in matches] == [(url_a, first), (url_b, second)]
        assert matches[0][0] != matches[1][0]

    # 2. Leading spaces + distinct same-URL links AND single link (ASCII & CJK)
    for markup, width, expected_line, first, second in (
        (
            f"  [link={url_a}]click[/link] [link={url_a}]here[/link] more",
            16,
            "  click     here",
            "click",
            "here",
        ),
        (
            f"  [link={url_a}]中文[/link] [link={url_a}]文档[/link] 更多",
            14,
            "  中文    文档",
            "中文",
            "文档",
        ),
    ):
        plain, matches = _capture_full_justify_osc8(markup, width)
        assert plain.splitlines()[0] == expected_line
        assert cell_len(plain.splitlines()[0]) == width
        assert len(matches) == 2
        assert [m[2] for m in matches] == [first, second]
        assert matches[0][0] != matches[1][0]

    for markup, width, expected_line in (
        (f"  [link={url_a}]click here[/link] more", 16, "  click     here"),
        (f"  [link={url_a}]中文 文档[/link] 更多", 14, "  中文    文档"),
    ):
        plain, matches = _capture_full_justify_osc8(markup, width)
        assert plain.splitlines()[0] == expected_line
        assert cell_len(plain.splitlines()[0]) == width
        assert len(matches) >= 1
        assert all(m[1] == url_a for m in matches)
        assert len({m[0] for m in matches}) == 1 and matches[0][0] != ""
        assert "".join(m[2] for m in matches) == expected_line.lstrip(" ")

    # 3. Leading spaces + combining mark keeps space_offset exact for CJK links
    plain_d, matches_d = _capture_full_justify_osc8(
        f"  \u0301 [link={url_a}]中文[/link] [link={url_a}]文档[/link] 更多",
        15,
    )
    assert cell_len(plain_d.splitlines()[0]) == 15
    assert len(matches_d) == 2
    assert [m[2] for m in matches_d] == ["中文", "文档"]
    assert matches_d[0][0] != matches_d[1][0]

    plain_s, matches_s = _capture_full_justify_osc8(
        f"  \u0301 [link={url_a}]中文 文档[/link] 更多",
        15,
    )
    assert cell_len(plain_s.splitlines()[0]) == 15
    assert len(matches_s) >= 1
    assert all(m[1] == url_a for m in matches_s)
    assert len({m[0] for m in matches_s}) == 1 and matches_s[0][0] != ""
    assert any("  " in m[2] for m in matches_s)
    assert "".join(m[2] for m in matches_s).startswith("中文")

    # 4. Consecutive spaces before/between links keep space_offset synchronized
    for markup, width, expected_bodies in (
        (
            f"[link={url_a}]a[/link]  [link={url_a}]b[/link] [link={url_a}]c[/link] more",
            10,
            ["a", "b", "c"],
        ),
        (
            f"[link={url_a}]中文[/link]  [link={url_a}]文档[/link] [link={url_a}]测试[/link] 更多",
            18,
            ["中文", "文档", "测试"],
        ),
    ):
        plain, matches = _capture_full_justify_osc8(markup, width)
        assert cell_len(plain.splitlines()[0]) == width
        assert [m[2] for m in matches] == expected_bodies
        assert len({m[0] for m in matches}) == 3

    # Consecutive spaces followed by a single multi-word link must still recognize the link's gap
    for markup, width in (
        (f"a  [link={url_a}]click here[/link] more", 16),
        (f"甲  [link={url_a}]中文 文档[/link] 更多", 16),
    ):
        plain, matches = _capture_full_justify_osc8(markup, width)
        assert cell_len(plain.splitlines()[0]) == width
        assert len(matches) >= 1
        assert all(m[1] == url_a for m in matches)
        assert len({m[0] for m in matches}) == 1 and matches[0][0] != ""
        assert any("  " in m[2] for m in matches)

    # 5. Non-link styled text with leading & consecutive spaces remains unchanged
    con = _make_console(width=16)
    non_link_lines = Lines(
        [
            Text("  foo  bar", style="bold red"),
            Text("  中文  文档", style="bold red"),
            Text("last"),
        ]
    )
    non_link_lines.justify(con, 16, justify="full")
    assert non_link_lines[0].plain == "  foo        bar"
    assert non_link_lines[1].plain == "  中文      文档"
    bold_red = Style.parse("bold red")
    assert [(seg.text, seg.style) for seg in non_link_lines[0].render(con, end="")] == [
        ("  ", bold_red),
        ("foo", bold_red),
        ("    ", bold_red),
        ("    ", bold_red),
        ("bar", bold_red),
    ]
    assert [(seg.text, seg.style) for seg in non_link_lines[1].render(con, end="")] == [
        ("  ", bold_red),
        ("中文", bold_red),
        ("   ", bold_red),
        ("   ", bold_red),
        ("文档", bold_red),
    ]
