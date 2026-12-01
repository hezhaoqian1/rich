"""Regression tests for Lines.justify(justify='full') whitespace, indentation, & metadata preservation."""

from __future__ import annotations

import io

import pytest

from rich import box
from rich.cells import cell_len
from rich.console import Console
from rich.containers import Lines
from rich.control import STRIP_CONTROL_CODES
from rich.style import Style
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
