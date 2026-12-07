"""Regression tests for Syntax and Markdown CodeBlock wrapping/cropping inside Tables."""

from __future__ import annotations

import io
import linecache
import sys
from pathlib import Path
from typing import Sequence

import pytest
from pygments.token import Name, Number

from rich import box
from rich._unicode_data._versions import VERSIONS
from rich.cells import cell_len, split_graphemes
from rich.color import Color
from rich.console import Console, OverflowMethod
from rich.markdown import Markdown
from rich.measure import Measurement
from rich.padding import PaddingDimensions
from rich.panel import Panel
from rich.segment import Segment
from rich.syntax import PygmentsSyntaxTheme, Syntax
from rich.table import Table
from rich.text import _PROTECTED_GRAPHEME_RE
from rich.traceback import Traceback

SINGLE_LINE_CJK_CODE = 'msg = "简体中文测试代码片段用于验证表格内语法高亮折行效果 🚀"'
MULTI_LINE_CJK_CODE = (
    "def deploy_service():\n"
    "    # 中文注释：北京与东京节点部署校验，确保所有全角标点与字符完整保留\n"
    '    return "简体中文返回值测试（状态：正常）🚀"\n'
)


def _make_console(width: int) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=80,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )


def _extract_wide_chars(text: str) -> str:
    """Extract CJK, fullwidth punctuation, and supplementary emoji characters."""
    return "".join(ch for ch in text if ord(ch) > 0x2E80)


@pytest.mark.parametrize("width", [24, 30, 40, 60])
@pytest.mark.parametrize("line_numbers", [False, True])
@pytest.mark.parametrize("indent_guides", [False, True])
@pytest.mark.parametrize("col_no_wrap", [False, True])
@pytest.mark.parametrize(
    "code",
    [SINGLE_LINE_CJK_CODE, MULTI_LINE_CJK_CODE],
    ids=["single_line", "multi_line"],
)
def test_syntax_word_wrap_in_table_preserves_all_cjk_without_ellipsis(
    width: int,
    line_numbers: bool,
    indent_guides: bool,
    col_no_wrap: bool,
    code: str,
) -> None:
    """Syntax(word_wrap=True) inside Table wraps CJK cleanly despite column ellipsis/no_wrap."""
    console = _make_console(width=width)
    table = Table(box=box.SQUARE)
    table.add_column("ID", width=2)
    table.add_column("Code", no_wrap=col_no_wrap)
    table.add_row(
        "01",
        Syntax(
            code,
            "python",
            word_wrap=True,
            line_numbers=line_numbers,
            indent_guides=indent_guides,
        ),
    )

    console.print(table)
    lines = console.export_text(styles=False).splitlines()

    table_width = cell_len(lines[0])
    assert table_width <= width
    assert all(cell_len(line) == table_width for line in lines)

    body_text = "\n".join(lines[3:-1])
    assert "…" not in body_text
    assert _extract_wide_chars(body_text) == _extract_wide_chars(code)


def test_syntax_no_word_wrap_honors_explicit_overflow_ellipsis() -> None:
    """Regression for 9a40a825: Syntax(word_wrap=False, indent_guides=False) must honor explicit overflow='ellipsis'."""
    console = _make_console(width=16)
    console.print(
        Syntax(
            "x = 'hello world 12345'",
            "python",
            word_wrap=False,
            line_numbers=False,
            indent_guides=False,
            theme="ansi_light",
        ),
        overflow="ellipsis",
    )
    lines = console.export_text(styles=False).splitlines()
    assert lines == ["x = 'hello worl…"]


@pytest.mark.parametrize("width", [24, 30, 40])
def test_syntax_no_word_wrap_with_indent_guides_in_table_crops_cleanly(
    width: int,
) -> None:
    """Syntax(word_wrap=False, line_numbers=False, indent_guides=True) crops cleanly inside Table."""
    code = (
        'title = "你好 世界 简体中文 表格裁剪测试 代码片段"\n'
        "# 注释：东京节点 状态正常 延迟稳定 🚀"
    )
    console = _make_console(width=width)
    inner_width = width - 4

    table = Table(box=box.SQUARE)
    table.add_column("Code", width=inner_width)
    table.add_row(
        Syntax(
            code,
            "python",
            word_wrap=False,
            line_numbers=False,
            indent_guides=True,
        )
    )
    console.print(table)
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 6
    assert "…" not in "\n".join(lines[3:-1])
    assert all(cell_len(line) == width for line in lines)


@pytest.mark.parametrize("indent_guides", [False, True])
def test_syntax_soft_wrap_preserves_full_line_without_cropping(
    indent_guides: bool,
) -> None:
    """Syntax(..., word_wrap=False, line_numbers=False, theme='ansi_light') preserves full lines under soft_wrap."""
    code = '    msg = "简体中文软换行测试：完整内容不应被裁剪 🚀"'
    console = _make_console(width=20)
    console.print(
        Syntax(
            code,
            "python",
            word_wrap=False,
            line_numbers=False,
            indent_guides=indent_guides,
            theme="ansi_light",
        ),
        soft_wrap=True,
    )
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 1
    assert "…" not in lines[0]
    assert 'msg = "简体中文软换行测试：完整内容不应被裁剪 🚀"' in lines[0]
    assert cell_len(lines[0]) > 20


@pytest.mark.parametrize("width", [24, 30, 40, 60])
def test_markdown_fenced_cjk_codeblock_in_table_wraps_cleanly(width: int) -> None:
    """Markdown fenced CJK CodeBlock inside a Table cell wraps cleanly with zero ellipsis."""
    code = 'msg = "简体中文代码块内容用于验证表格内Markdown折行效果 🚀"'
    md = Markdown(f"```python\n{code}\n```")

    console = _make_console(width=width)
    table = Table(box=box.SQUARE)
    table.add_column("ID", width=2)
    table.add_column("Doc")
    table.add_row("01", md)

    console.print(table)
    lines = console.export_text(styles=False).splitlines()

    table_width = cell_len(lines[0])
    assert table_width <= width
    assert all(cell_len(line) == table_width for line in lines)

    body_text = "\n".join(lines[3:-1])
    assert "…" not in body_text
    assert _extract_wide_chars(body_text) == _extract_wide_chars(code)


@pytest.mark.parametrize(
    "code,tab_size,expected_lines,expected_col",
    [
        ("中\tx\nab\ty", 4, ["中  x", "ab  y"], 4),
        ("中文\tx\nabcd\ty", 8, ["中文    x", "abcd    y"], 8),
        ("👩\u200d🔧\tx\nab\ty", 4, ["👩\u200d🔧  x", "ab  y"], 4),
        ("e\u0301\tx\na\ty", 4, ["e\u0301   x", "a   y"], 4),
        ("中\t\tx\nab\t\ty", 4, ["中      x", "ab      y"], 8),
        ("中文\tx\nabcd\ty", 4, ["中文    x", "abcd    y"], 8),
    ],
)
def test_syntax_cell_aware_tab_expansion_visual_alignment(
    code: str, tab_size: int, expected_lines: list[str], expected_col: int
) -> None:
    """CJK, emoji, combining marks, and consecutive tabs align to identical visual columns."""
    console = _make_console(width=30)
    console.print(Syntax(code, "python", tab_size=tab_size, background_color="default"))
    lines = console.export_text(styles=False).splitlines()

    assert lines == expected_lines
    assert cell_len(lines[0].split("x")[0]) == expected_col
    assert cell_len(lines[1].split("y")[0]) == expected_col

    # Default (background-padded) Syntax also aligns both markers to expected_col
    console_default = _make_console(width=30)
    console_default.print(Syntax(code, "python", tab_size=tab_size))
    default_lines = console_default.export_text(styles=False).splitlines()
    assert [line.rstrip(" ") for line in default_lines] == expected_lines
    assert cell_len(default_lines[0].split("x")[0]) == expected_col
    assert cell_len(default_lines[1].split("y")[0]) == expected_col


def test_syntax_tab_expansion_preserves_crlf_and_resets_column_on_cr() -> None:
    """\\r\\n and bare \\r line endings are preserved by _process_code and reset tab column to 0."""
    # CRLF line endings preserved and both lines align at visual column 4
    crlf_code = "中\tx\r\n英\ty\r\n"
    syn_crlf = Syntax(crlf_code, "python", tab_size=4, background_color="default")
    assert syn_crlf._process_code(crlf_code) == (True, "中  x\r\n英  y\r\n")

    console_crlf = _make_console(width=20)
    console_crlf.print(syn_crlf)
    crlf_lines = console_crlf.export_text(styles=False).splitlines()
    assert crlf_lines == ["中  x", "英  y", ""]
    assert cell_len(crlf_lines[0].split("x")[0]) == 4
    assert cell_len(crlf_lines[1].split("y")[0]) == 4

    # CRLF without trailing newline produces exactly two aligned lines
    crlf_no_trailing = "中\tx\r\n英\ty"
    syn_crlf2 = Syntax(
        crlf_no_trailing, "python", tab_size=4, background_color="default"
    )
    assert syn_crlf2._process_code(crlf_no_trailing) == (False, "中  x\r\n英  y\n")
    console_crlf2 = _make_console(width=20)
    console_crlf2.print(syn_crlf2)
    assert console_crlf2.export_text(styles=False).splitlines() == ["中  x", "英  y"]

    # Bare CR preserves \\r and resets visual column to 0 for the following segment
    cr_code = "中\tx\r中\ty"
    syn_cr = Syntax(cr_code, "python", tab_size=4, background_color="default")
    assert syn_cr._process_code(cr_code) == (False, "中  x\r中  y\n")

    console_cr = _make_console(width=20)
    console_cr.print(syn_cr)
    cr_lines = console_cr.export_text(styles=False).splitlines()
    assert cr_lines == ["中  x", "中  y"]
    assert cell_len(cr_lines[0].split("x")[0]) == 4
    assert cell_len(cr_lines[1].split("y")[0]) == 4


def test_syntax_tab_measure_panel_fit_table_dedent_and_edge_options() -> None:
    """Syntax.__rich_measure__ reflects cell-aware tab expansion and dedent in Panel.fit and Table."""
    console = _make_console(width=40)

    # 1. CJK + tab measures expanded visual width 5 (was 3 before fix)
    syn_tab = Syntax("中\tx", "python", tab_size=4)
    assert syn_tab.__rich_measure__(console, console.options) == Measurement(0, 5)

    # Panel.fit renders "中  x" completely intact with uniform 9-cell borders (no "x" crop)
    panel_console = _make_console(width=20)
    panel_console.print(Panel.fit(Syntax("中\tx", "python", tab_size=4)))
    panel_lines = panel_console.export_text(styles=False).splitlines()
    assert panel_lines == ["╭───────╮", "│ 中  x │", "╰───────╯"]
    assert all(cell_len(line) == 9 for line in panel_lines)

    # Nested inside a Table cell renders "中  x" intact with zero ellipsis or cropping
    table = Table(box=box.SQUARE)
    table.add_column("C")
    table.add_row(Syntax("中\tx", "python", tab_size=4))
    table_console = _make_console(width=20)
    table_console.print(table)
    table_lines = table_console.export_text(styles=False).splitlines()
    assert table_lines == [
        "┌───────┐",
        "│ C     │",
        "├───────┤",
        "│ 中  x │",
        "└───────┘",
    ]
    assert all(cell_len(line) == 9 for line in table_lines)

    # 2. dedent=True runs before tab expansion (common indent removed, remaining tabs expanded)
    syn_dedent_flat = Syntax("\tfoo\n\tbar", "python", dedent=True, tab_size=4)
    assert syn_dedent_flat.__rich_measure__(console, console.options) == Measurement(
        0, 3
    )
    syn_dedent_nested = Syntax("\tfoo\n\t\tbar", "python", dedent=True, tab_size=4)
    assert syn_dedent_nested.__rich_measure__(console, console.options) == Measurement(
        0, 7
    )

    # 3. tab_size=0 strips tabs cleanly and measures width 3
    syn_zero = Syntax("中\tx", "python", tab_size=0, background_color="default")
    assert syn_zero._process_code("中\tx") == (False, "中x\n")
    assert syn_zero.__rich_measure__(console, console.options) == Measurement(0, 3)
    zero_console = _make_console(width=20)
    zero_console.print(syn_zero)
    assert zero_console.export_text(styles=False).splitlines() == ["中x"]

    # 4. Explicit code_width=20 overrides measured line width without extra gutter cell when line_numbers=False
    syn_fixed = Syntax("中\tx", "python", tab_size=4, code_width=20)
    assert syn_fixed.__rich_measure__(console, console.options) == Measurement(0, 20)
    syn_fixed_numbered = Syntax(
        "中\tx", "python", tab_size=4, code_width=20, line_numbers=True
    )
    assert syn_fixed_numbered.__rich_measure__(console, console.options) == Measurement(
        3, 24
    )


def _expand_tabs_full_prefix_oracle(line: str, tab_size: int) -> str:
    """Reference tab expansion measuring the full emitted prefix before each tab."""
    if tab_size <= 0:
        return line.replace("\t", "")
    parts = line.split("\t")
    expanded = parts[0]
    for part in parts[1:]:
        col = cell_len(expanded)
        expanded += " " * (tab_size - (col % tab_size))
        expanded += part
    return expanded


@pytest.mark.parametrize(
    "code,marker,tab_size,expected_line,expected_col",
    [
        ("a\t\u200d🔥\tb", "b", 4, "a   \u200d🔥    b", 8),
        ("\t\u200d🔥\tb", "b", 4, "    \u200d🔥    b", 8),
        ("a\t\u0301\u200d🔥\tb", "b", 4, "a   \u0301\u200d🔥    b", 8),
        ("a\t\u200d\u200d🔥\tb", "b", 4, "a   \u200d\u200d🔥  b", 8),
        ("a\t\u200d\u200d\u200d🔥\tb", "b", 4, "a   \u200d\u200d\u200d🔥    b", 8),
        ("中文\t\u200d🔥\t测试", "测试", 4, "中文    \u200d🔥    测试", 12),
        ("a\t\u200d🔥\tb", "b", 1, "a \u200d🔥 b", 3),
        ("a\t\u200d🔥\tb", "b", 8, "a       \u200d🔥        b", 16),
        ("\t\u200d🔥\tb", "b", 8, "        \u200d🔥        b", 16),
        ("中文\t\u200d🔥\t测试", "测试", 8, "中文    \u200d🔥        测试", 16),
        ("a\t\u200d\u2764\ufe0f\tb", "b", 4, "a   \u200d\u2764\ufe0f    b", 8),
        ("a\u200d\t\u200d🔥\tb", "b", 4, "a\u200d   \u200d🔥    b", 8),
        ("a\t\u200d🔥x\tb", "b", 4, "a   \u200d🔥x   b", 8),
    ],
)
def test_syntax_post_tab_zwj_alignment_exact_tab_stops(
    code: str,
    marker: str,
    tab_size: int,
    expected_line: str,
    expected_col: int,
) -> None:
    """Post-tab ZWJ sequences account for joining onto preceding tab-expanded spaces."""
    syn = Syntax(code, "text", tab_size=tab_size, background_color="default")
    assert syn._process_code(code) == (False, f"{expected_line}\n")

    console = _make_console(width=40)
    assert syn.__rich_measure__(console, console.options) == Measurement(
        0, cell_len(expected_line)
    )
    console.print(syn)
    lines = console.export_text(styles=False).splitlines()
    assert lines == [expected_line]

    col_before_marker = cell_len(lines[0].split(marker)[0])
    assert col_before_marker == expected_col
    assert col_before_marker % tab_size == 0

    # Default (background-padded) Syntax also aligns the marker to expected_col
    console_default = _make_console(width=40)
    console_default.print(Syntax(code, "text", tab_size=tab_size))
    default_lines = console_default.export_text(styles=False).splitlines()
    assert [line.rstrip(" ") for line in default_lines] == [expected_line]
    assert cell_len(default_lines[0]) == 40
    assert cell_len(default_lines[0].split(marker)[0]) == expected_col


@pytest.mark.parametrize("tab_size", [0, -1])
@pytest.mark.parametrize(
    "code,expected_line",
    [
        ("\t\u200d🔥\tb", "\u200d🔥b"),
        ("a\t\u200d🔥\tb", "a\u200d🔥b"),
        ("a\t\u0301\u200d🔥\tb", "a\u0301\u200d🔥b"),
        ("a\t\u200d\u200d🔥\tb", "a\u200d\u200d🔥b"),
        ("中文\t\u200d🔥\t测试", "中文\u200d🔥测试"),
    ],
)
def test_syntax_post_tab_zwj_non_positive_tab_size(
    tab_size: int, code: str, expected_line: str
) -> None:
    """Non-positive tab_size strips tabs without emitting spaces before ZWJ chunks."""
    syn = Syntax(code, "text", tab_size=tab_size, background_color="default")
    assert syn._process_code(code) == (False, f"{expected_line}\n")

    console = _make_console(width=40)
    assert syn.__rich_measure__(console, console.options) == Measurement(
        0, cell_len(expected_line)
    )
    console.print(syn)
    assert console.export_text(styles=False).splitlines() == [expected_line]


@pytest.mark.parametrize("unicode_version", VERSIONS)
@pytest.mark.parametrize("tab_size", [0, 1, 4, 8])
def test_syntax_post_tab_zwj_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch,
    unicode_version: str,
    tab_size: int,
) -> None:
    """Post-tab ZWJ expansion matches full-prefix cell width across all 21 Unicode versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    cases = [
        ("\t\u200d🔥\tb", "b"),
        ("a\t\u200d🔥\tb", "b"),
        ("a\t\u0301\u200d🔥\tb", "b"),
        ("a\t\u200d\u200d🔥\tb", "b"),
        ("中文\t\u200d🔥\t测试", "测试"),
        ("\u200d🔥\tb", "b"),
        ("a\t\u200d\U0001f1fa\U0001f1f8\tb", "b"),
    ]
    console = _make_console(width=40)
    for code, marker in cases:
        expected_line = _expand_tabs_full_prefix_oracle(code, tab_size)
        syn = Syntax(code, "text", tab_size=tab_size, background_color="default")
        assert syn._process_code(code) == (False, f"{expected_line}\n")
        assert syn.__rich_measure__(console, console.options) == Measurement(
            0, cell_len(expected_line)
        )

        render_console = _make_console(width=40)
        render_console.print(syn)
        rendered_lines = render_console.export_text(styles=False).splitlines()
        assert rendered_lines == [expected_line]
        if tab_size > 0:
            col_before_marker = cell_len(rendered_lines[0].split(marker)[0])
            assert col_before_marker > 0
            assert col_before_marker % tab_size == 0


def test_syntax_post_tab_zwj_multiline_and_panel_fit() -> None:
    """Multi-line ZWJ tabbed code renders aligned tab stops, line numbers, and intact Panel.fit."""
    multiline_code = (
        "\t\u200d🔥\tb\n"
        "a\t\u200d🔥\tb\r\n"
        "a\t\u0301\u200d🔥\tb\n"
        "a\t\u200d\u200d🔥\tb\n"
        "中文\t\u200d🔥\t测试"
    )
    expected_lines = [
        "    \u200d🔥    b",
        "a   \u200d🔥    b",
        "a   \u0301\u200d🔥    b",
        "a   \u200d\u200d🔥  b",
        "中文    \u200d🔥    测试",
    ]
    expected_markers_and_cols = [
        ("b", 8),
        ("b", 8),
        ("b", 8),
        ("b", 8),
        ("测试", 12),
    ]

    syn = Syntax(multiline_code, "text", tab_size=4, background_color="default")
    console = _make_console(width=40)
    console.print(syn)
    lines = console.export_text(styles=False).splitlines()
    assert lines == expected_lines
    for line, (marker, expected_col) in zip(lines, expected_markers_and_cols):
        col_before = cell_len(line.split(marker)[0])
        assert col_before == expected_col
        assert col_before % 4 == 0

    # Rendered with line numbers preserves tab-stop alignment on code portion
    numbered_console = _make_console(width=40)
    numbered_console.print(
        Syntax(multiline_code, "text", tab_size=4, line_numbers=True)
    )
    numbered_lines = numbered_console.export_text(styles=False).splitlines()
    assert len(numbered_lines) == 5
    assert all(cell_len(line) == 40 for line in numbered_lines)
    for line, expected_line in zip(numbered_lines, expected_lines):
        assert line.rstrip(" ").endswith(expected_line)

    # Panel.fit measures expanded width accurately (16 cells) and does not crop trailing markers
    panel_console = _make_console(width=40)
    panel_console.print(Panel.fit(Syntax(multiline_code, "text", tab_size=4)))
    panel_lines = panel_console.export_text(styles=False).splitlines()
    assert len(panel_lines) == 7
    assert all(cell_len(line) == 20 for line in panel_lines)
    for body_line, expected_line in zip(panel_lines[1:-1], expected_lines):
        inner = body_line[2:-2]
        assert inner.rstrip(" ") == expected_line

    # Multi-line Python comments with post-tab ZWJ align to identical visual columns
    py_comments = "# a\t\u200d🔥\tb\n# \t\u200d🔥\tb"
    py_console = _make_console(width=40)
    py_console.print(
        Syntax(py_comments, "python", tab_size=4, background_color="default")
    )
    py_lines = py_console.export_text(styles=False).splitlines()
    assert py_lines == ["# a \u200d🔥    b", "#   \u200d🔥    b"]
    assert cell_len(py_lines[0].split("b")[0]) == 8
    assert cell_len(py_lines[1].split("b")[0]) == 8


@pytest.mark.parametrize(
    "code,lexer_name,tab_size,expected_plain,expected_cols,marker",
    [
        (
            "中文\t状态\n中\t状态\n",
            "python",
            4,
            "中文    状态\n中  状态\n",
            [8, 4],
            "状态",
        ),
        (
            "中文\t状态\n中\t状态\n",
            "python",
            8,
            "中文    状态\n中      状态\n",
            [8, 8],
            "状态",
        ),
        (
            "👩\u200d🔧\t状态\nab\t状态\n",
            "python",
            4,
            "👩\u200d🔧  状态\nab  状态\n",
            [4, 4],
            "状态",
        ),
        (
            "e\u0301\t状态\na\t状态\n",
            "python",
            4,
            "e\u0301   状态\na   状态\n",
            [4, 4],
            "状态",
        ),
        (
            "a\t\u200d🔥\tb\n中文\t\u200d🔥\t测试\n",
            "text",
            4,
            "a   \u200d🔥    b\n中文    \u200d🔥    测试\n",
            [8, 12],
            None,
        ),
        (
            "中文\t状态\n中\t状态\n",
            "python",
            0,
            "中文状态\n中状态\n",
            [4, 2],
            "状态",
        ),
        (
            "中文\t状态\n中\t状态\n",
            "python",
            -1,
            "中文状态\n中状态\n",
            [4, 2],
            "状态",
        ),
    ],
    ids=[
        "cjk_tab4",
        "cjk_tab8",
        "zwj_emoji_tab4",
        "combining_mark_tab4",
        "post_tab_zwj_tab4",
        "cjk_tab0",
        "cjk_tab_neg1",
    ],
)
def test_syntax_highlight_direct_cjk_emoji_zwj_tabs_and_console_parity(
    code: str,
    lexer_name: str,
    tab_size: int,
    expected_plain: str,
    expected_cols: list[int],
    marker: str | None,
) -> None:
    """Direct Syntax.highlight() expands tabs by terminal cell width and matches console.print()."""
    syntax = Syntax(code, lexer_name, tab_size=tab_size, background_color="default")
    highlighted = syntax.highlight(code)
    assert highlighted.plain == expected_plain
    assert "\t" not in highlighted.plain

    highlighted_lines = highlighted.plain.splitlines()
    if marker is not None:
        for line, expected_col in zip(highlighted_lines, expected_cols):
            assert cell_len(line.split(marker)[0]) == expected_col
    else:
        assert cell_len(highlighted_lines[0].split("b")[0]) == expected_cols[0]
        assert cell_len(highlighted_lines[1].split("测试")[0]) == expected_cols[1]

    # Exact parity with full console.print(Syntax(...)) pipeline
    console = _make_console(width=40)
    console.print(syntax)
    rendered_lines = console.export_text(styles=False).splitlines()
    # Trailing newline in code produces an extra empty trailing line in Syntax rendering
    assert rendered_lines[: len(highlighted_lines)] == highlighted_lines


def test_syntax_highlight_direct_lexer_instance_and_line_range() -> None:
    """Direct Syntax.highlight() expands tabs cleanly with explicit Lexer instances and line_range."""
    code = "中文\t状态\n中\t状态\n"

    # Explicit Lexer instance with Pygments default tabsize=0 still honors Syntax.tab_size
    lexer_instance = Syntax("", "python", tab_size=0).lexer
    assert lexer_instance is not None
    syntax_instance = Syntax(code, lexer_instance, tab_size=4)
    assert syntax_instance.highlight(code).plain == "中文    状态\n中  状态\n"

    # line_range preserves cell-aware tab alignment on selected line
    syntax_range = Syntax(code, "python", tab_size=4)
    ranged = syntax_range.highlight(code, line_range=(2, 2))
    assert ranged.plain == "中文    状态\n中  状态\n"
    assert "\t" not in ranged.plain


@pytest.mark.parametrize("unicode_version", VERSIONS)
@pytest.mark.parametrize("tab_size", [0, 1, 4, 8])
def test_syntax_highlight_direct_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch,
    unicode_version: str,
    tab_size: int,
) -> None:
    """Direct Syntax.highlight() matches full-prefix cell oracle across all 21 Unicode versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    cases = [
        ("中文\t状态", "状态"),
        ("中\t状态", "状态"),
        ("👩\u200d🔧\t状态", "状态"),
        ("a\t\u200d🔥\tb", "b"),
        ("中文\t\u200d🔥\t测试", "测试"),
    ]
    for code, marker in cases:
        expected_line = _expand_tabs_full_prefix_oracle(code, tab_size)
        syntax = Syntax(code, "text", tab_size=tab_size, background_color="default")

        highlighted = syntax.highlight(code)
        assert highlighted.plain.splitlines() == [expected_line]
        if tab_size > 0:
            col_before = cell_len(highlighted.plain.splitlines()[0].split(marker)[0])
            assert col_before > 0
            assert col_before % tab_size == 0

        console = _make_console(width=40)
        console.print(syntax)
        assert console.export_text(styles=False).splitlines() == [expected_line]


@pytest.mark.parametrize(
    "theme,background_color,expected_bgcolor,legacy_windows,expected_pointer",
    [
        ("monokai", None, "#272822", False, "❱ "),
        ("monokai", "blue", "blue", False, "❱ "),
        ("ansi_dark", "blue", "blue", False, "❱ "),
        ("monokai", None, "#272822", True, "> "),
        ("ansi_dark", None, None, False, "❱ "),
        ("monokai", "default", None, False, "❱ "),
    ],
    ids=[
        "monokai_default_bg",
        "monokai_custom_bg",
        "ansi_dark_custom_bg",
        "monokai_legacy_windows",
        "ansi_dark_transparent",
        "monokai_transparent_override",
    ],
)
def test_syntax_highlight_lines_pointer_preserves_background_style(
    theme: str,
    background_color: str | None,
    expected_bgcolor: str | None,
    legacy_windows: bool,
    expected_pointer: str,
) -> None:
    """Highlighted line pointer carries Syntax background_style without creating a background hole."""
    code = 'a = "中文"\nb = "状态"\nc = "完成"\n'
    console = Console(
        file=io.StringIO(),
        width=40,
        height=20,
        record=True,
        force_terminal=True,
        legacy_windows=legacy_windows,
        color_system="truecolor",
        _environ={},
    )
    syntax = Syntax(
        code,
        "python",
        theme=theme,
        background_color=background_color,
        line_numbers=True,
        highlight_lines={2},
        word_wrap=True,
    )
    segments = list(console.render(syntax))
    pointer_segments = [seg for seg in segments if seg.text == expected_pointer]
    assert len(pointer_segments) == 1
    pointer_style = pointer_segments[0].style
    assert pointer_style is not None
    assert pointer_style.color == Color.parse("red")
    if expected_bgcolor is None:
        assert pointer_style.bgcolor is None
    else:
        assert pointer_style.bgcolor == Color.parse(expected_bgcolor)


@pytest.mark.parametrize("code_width", [0, 10, 20])
@pytest.mark.parametrize(
    "padding,horizontal_pad",
    [(0, 0), ((0, 2), 4), ((1, 3), 6)],
    ids=["pad0", "pad0_2", "pad1_3"],
)
@pytest.mark.parametrize("word_wrap", [False, True])
def test_syntax_measure_code_width_without_line_numbers(
    code_width: int,
    padding: PaddingDimensions,
    horizontal_pad: int,
    word_wrap: bool,
) -> None:
    """Syntax.__rich_measure__ only adds the 1-cell line-number separator when line_numbers=True."""
    console = _make_console(width=60)
    code = 'msg = "中文"\n'

    syn_no_nums = Syntax(
        code,
        "python",
        code_width=code_width,
        line_numbers=False,
        padding=padding,
        word_wrap=word_wrap,
    )
    assert syn_no_nums.__rich_measure__(console, console.options) == Measurement(
        0, code_width + horizontal_pad
    )

    syn_with_nums = Syntax(
        code,
        "python",
        code_width=code_width,
        line_numbers=True,
        padding=padding,
        word_wrap=word_wrap,
    )
    assert syn_with_nums.__rich_measure__(console, console.options) == Measurement(
        3, code_width + 3 + horizontal_pad + 1
    )


@pytest.mark.parametrize("word_wrap", [False, True])
@pytest.mark.parametrize(
    "padding,expected_inner_width",
    [(0, 20), ((0, 2), 24)],
    ids=["no_padding", "horizontal_padding"],
)
def test_syntax_code_width_panel_fit_no_unstyled_gap(
    word_wrap: bool,
    padding: PaddingDimensions,
    expected_inner_width: int,
) -> None:
    """Syntax(code_width=20, line_numbers=False) renders exact measured width inside Panel.fit with no gap."""
    syn = Syntax(
        'msg = "中文"',
        "python",
        code_width=20,
        line_numbers=False,
        padding=padding,
        word_wrap=word_wrap,
    )

    # Direct rendering without padding has exact cell width 20
    if padding == 0:
        direct_console = _make_console(width=60)
        direct_console.print(syn)
        direct_lines = direct_console.export_text(styles=False).splitlines()
        assert [cell_len(line) for line in direct_lines] == [20]

    # Panel.fit wraps Syntax tightly at expected_inner_width with zero unstyled trailing cell
    panel_console = _make_console(width=60)
    panel = Panel.fit(syn, padding=0)
    panel_segments = list(panel_console.render(panel))
    panel_console.print(panel)
    panel_lines = panel_console.export_text(styles=False).splitlines()

    assert len(panel_lines) == 3
    assert all(cell_len(line) == expected_inner_width + 2 for line in panel_lines)
    assert cell_len(panel_lines[1][1:-1]) == expected_inner_width

    # Every inner text segment on the body row must carry the monokai background color (no naked space gap)
    body_segments = []
    line_index = 0
    for seg in panel_segments:
        if seg.text == "\n":
            line_index += 1
            continue
        if line_index == 1 and seg.text != "│":
            body_segments.append(seg)
    assert body_segments
    expected_bg = Color.parse("#272822")
    assert all(
        seg.style is not None and seg.style.bgcolor == expected_bg
        for seg in body_segments
    )


NARROW_CODE_WIDTH_CJK = 'msg = "这是一个用于测试窄容器自动换行和完整中文代码片段。"'
NARROW_CODE_WIDTH_EMOJI_ZWJ = (
    'note = "工程师👩\u200d🔧状态：正常（北京，东京）；部署完成🚀！"'
)


def _extract_non_box_unicode(text: str) -> str:
    """Extract all non-ASCII characters (CJK, fullwidth punctuation, emoji, ZWJ) excluding box borders."""
    return "".join(
        ch for ch in text if ord(ch) > 0x7F and not (0x2500 <= ord(ch) <= 0x257F)
    )


@pytest.mark.parametrize("width", [44, 45])
@pytest.mark.parametrize("line_numbers", [True, False])
@pytest.mark.parametrize("padding", [1, 0])
@pytest.mark.parametrize(
    "code",
    [NARROW_CODE_WIDTH_CJK, NARROW_CODE_WIDTH_EMOJI_ZWJ],
    ids=["cjk_fullwidth", "emoji_zwj_fullwidth"],
)
def test_syntax_code_width_panel_fit_narrow_container_wraps_without_loss(
    width: int,
    line_numbers: bool,
    padding: int,
    code: str,
) -> None:
    """Syntax(code_width=60, word_wrap=True) inside narrower Panel.fit clamps code_width and preserves all characters."""
    console = _make_console(width=width)
    syntax = Syntax(
        code,
        "python",
        code_width=60,
        word_wrap=True,
        line_numbers=line_numbers,
        padding=padding,
    )
    console.print(Panel.fit(syntax))
    lines = console.export_text(styles=False).splitlines()

    assert lines[0].startswith("╭") and lines[0].endswith("╮")
    assert lines[-1].startswith("╰") and lines[-1].endswith("╯")
    assert all(cell_len(line) == width for line in lines)

    body_lines = lines[1:-1]
    assert all(line.startswith("│") and line.endswith("│") for line in body_lines)

    code_rows = body_lines[1:-1] if padding else body_lines
    assert len(code_rows) >= 2

    gutter_width = 4 if line_numbers else 0
    side_trim = 2 + padding  # panel border (1) + panel padding (1) + syntax padding
    reconstructed_parts: list[str] = []
    for row_index, row in enumerate(code_rows):
        inner = row[side_trim:-side_trim]
        if line_numbers:
            prefix = inner[:gutter_width]
            assert prefix == ("  1 " if row_index == 0 else "    ")
            reconstructed_parts.append(inner[gutter_width:].rstrip(" "))
        else:
            reconstructed_parts.append(inner.rstrip(" "))

    reconstructed = "".join(reconstructed_parts)
    assert "…" not in reconstructed
    assert reconstructed == code
    assert _extract_non_box_unicode(reconstructed) == _extract_non_box_unicode(code)


@pytest.mark.parametrize("width", [44, 45])
@pytest.mark.parametrize("line_numbers", [True, False])
@pytest.mark.parametrize("padding", [0, 1])
@pytest.mark.parametrize(
    "code",
    [NARROW_CODE_WIDTH_CJK, NARROW_CODE_WIDTH_EMOJI_ZWJ],
    ids=["cjk_fullwidth", "emoji_zwj_fullwidth"],
)
def test_syntax_code_width_table_cell_narrow_container_wraps_without_loss(
    width: int,
    line_numbers: bool,
    padding: int,
    code: str,
) -> None:
    """Syntax(code_width=60, word_wrap=True) inside narrow Table cell wraps cleanly with zero lost characters."""
    console = _make_console(width=width)
    table = Table(box=box.SQUARE)
    table.add_column("ID", width=2)
    table.add_column("Code")
    table.add_row(
        "01",
        Syntax(
            code,
            "python",
            code_width=60,
            word_wrap=True,
            line_numbers=line_numbers,
            padding=padding,
        ),
    )

    console.print(table)
    lines = console.export_text(styles=False).splitlines()

    table_width = cell_len(lines[0])
    assert table_width <= width
    assert all(cell_len(line) == table_width for line in lines)

    body_lines = lines[3:-1]
    assert len(body_lines) >= 2
    body_text = "\n".join(body_lines)
    assert "…" not in body_text
    assert _extract_non_box_unicode(body_text) == _extract_non_box_unicode(code)
    # Extract the Code column text and ensure closing quote & full code text survived
    code_col_parts: list[str] = []
    gutter_width = 4 if line_numbers else 0
    rows_to_check = body_lines[1:-1] if padding else body_lines
    for row_index, row in enumerate(rows_to_check):
        # Format: "│ 01 │ <code_cell> │"
        code_cell = row.split("│")[2]
        inner = code_cell[1 + padding : -(1 + padding)]
        if line_numbers:
            assert inner[:gutter_width] == ("  1 " if row_index == 0 else "    ")
            code_col_parts.append(inner[gutter_width:].rstrip(" "))
        else:
            code_col_parts.append(inner.rstrip(" "))
    assert "".join(code_col_parts) == code


def test_syntax_code_width_preserves_no_wrap_and_wider_container() -> None:
    """Explicit options.no_wrap/soft_wrap preserves code_width without clamping; wider containers keep exact code_width."""
    # 1. soft_wrap=True in narrow console keeps code_width=60 (1 line of 64 cells, not wrapped at 30)
    soft_console = _make_console(width=30)
    syn_numbered = Syntax(
        NARROW_CODE_WIDTH_CJK,
        "python",
        code_width=60,
        word_wrap=True,
        line_numbers=True,
    )
    soft_console.print(syn_numbered, soft_wrap=True)
    soft_lines = soft_console.export_text(styles=False).splitlines()
    assert len(soft_lines) == 1
    assert cell_len(soft_lines[0]) == 64
    assert NARROW_CODE_WIDTH_CJK in soft_lines[0]

    # 2. Direct render with options.no_wrap=True preserves code_width=60
    nowrap_console = _make_console(width=30)
    nowrap_segments = list(
        nowrap_console.render(
            syn_numbered,
            nowrap_console.options.update(no_wrap=True),
        )
    )
    nowrap_lines = "".join(seg.text for seg in nowrap_segments).splitlines()
    assert len(nowrap_lines) == 1
    assert cell_len(nowrap_lines[0]) == 64
    assert NARROW_CODE_WIDTH_CJK in nowrap_lines[0]

    # 3. word_wrap=False with options.no_wrap=True also keeps code_width=60
    syn_plain = Syntax(
        NARROW_CODE_WIDTH_CJK,
        "python",
        code_width=60,
        word_wrap=False,
        line_numbers=False,
    )
    plain_soft_console = _make_console(width=30)
    plain_soft_console.print(syn_plain, soft_wrap=True)
    plain_soft_lines = plain_soft_console.export_text(styles=False).splitlines()
    assert len(plain_soft_lines) == 1
    assert cell_len(plain_soft_lines[0]) == 60
    assert NARROW_CODE_WIDTH_CJK in plain_soft_lines[0]

    # 4. Wider container where code_width <= available_code_width wraps at code_width, not container width
    wide_console = _make_console(width=80)
    syn_wide = Syntax(
        NARROW_CODE_WIDTH_CJK,
        "python",
        code_width=30,
        word_wrap=True,
        line_numbers=True,
        padding=0,
    )
    wide_console.print(Panel.fit(syn_wide, padding=0))
    wide_lines = wide_console.export_text(styles=False).splitlines()
    # 30 (code_width) + 4 (line numbers + separator) + 2 (panel borders) = 36
    assert all(cell_len(line) == 36 for line in wide_lines)
    assert len(wide_lines) >= 4
    wide_body = "".join(line[1:-1][4:].rstrip(" ") for line in wide_lines[1:-1])
    assert wide_body == NARROW_CODE_WIDTH_CJK


@pytest.mark.parametrize("width", [44, 45])
@pytest.mark.parametrize("line_numbers", [True, False])
@pytest.mark.parametrize("padding", [0, 1])
def test_syntax_code_width_narrow_word_wrap_false_matches_available_width(
    width: int,
    line_numbers: bool,
    padding: int,
) -> None:
    """Syntax(code_width=60, word_wrap=False) in narrow containers crops identically to code_width=None."""
    # Direct console.render emits lines capped at available_code_width (not 60)
    direct_console = _make_console(width=30)
    syn_fixed = Syntax(
        NARROW_CODE_WIDTH_CJK,
        "python",
        code_width=60,
        word_wrap=False,
        line_numbers=line_numbers,
        padding=padding,
    )
    syn_auto = Syntax(
        NARROW_CODE_WIDTH_CJK,
        "python",
        code_width=None,
        word_wrap=False,
        line_numbers=line_numbers,
        padding=padding,
    )
    fixed_rendered = "".join(seg.text for seg in direct_console.render(syn_fixed))
    auto_rendered = "".join(seg.text for seg in direct_console.render(syn_auto))
    assert fixed_rendered == auto_rendered
    assert all(cell_len(line) == 30 for line in fixed_rendered.splitlines())

    # Inside Panel.fit at narrow widths, output matches code_width=None with exact borders
    panel_fixed_console = _make_console(width=width)
    panel_fixed_console.print(Panel.fit(syn_fixed))
    panel_auto_console = _make_console(width=width)
    panel_auto_console.print(Panel.fit(syn_auto))
    fixed_panel_lines = panel_fixed_console.export_text(styles=False).splitlines()
    auto_panel_lines = panel_auto_console.export_text(styles=False).splitlines()
    assert fixed_panel_lines == auto_panel_lines
    assert all(cell_len(line) == width for line in fixed_panel_lines)


@pytest.mark.parametrize("word_wrap", [False, True])
def test_syntax_code_width_extremely_narrow_clamps_to_zero_without_error(
    word_wrap: bool,
) -> None:
    """When container width is smaller than gutter + padding, code_width clamps safely to 0."""
    console = _make_console(width=4)
    syntax = Syntax(
        NARROW_CODE_WIDTH_CJK,
        "python",
        code_width=60,
        word_wrap=word_wrap,
        line_numbers=True,
        padding=1,
    )
    console.print(syntax)
    lines = console.export_text(styles=False).splitlines()
    assert all(cell_len(line) <= 4 for line in lines)


@pytest.mark.parametrize("indent_guides", [False, True])
def test_syntax_opaque_theme_soft_wrap_preserves_long_line_without_cropping(
    indent_guides: bool,
) -> None:
    """Default opaque monokai theme preserves full wide-char lines under soft_wrap=True."""
    code = 'msg = "简体中文软换行测试：完整内容不应被裁剪 🚀"'
    assert cell_len(code) == 49

    console = _make_console(width=20)
    console.print(
        Syntax(code, "python", indent_guides=indent_guides),
        soft_wrap=True,
    )
    lines = console.export_text(styles=False).splitlines()
    assert lines == [code]
    assert cell_len(lines[0]) == 49
    assert "…" not in lines[0]

    # Matches transparent ansi_light theme output
    ansi_console = _make_console(width=20)
    ansi_console.print(
        Syntax(code, "python", theme="ansi_light", indent_guides=indent_guides),
        soft_wrap=True,
    )
    assert lines == ansi_console.export_text(styles=False).splitlines()

    # Matches line_numbers=True code content without cropping
    numbered_console = _make_console(width=20)
    numbered_console.print(
        Syntax(code, "python", line_numbers=True, indent_guides=indent_guides),
        soft_wrap=True,
    )
    numbered_lines = numbered_console.export_text(styles=False).splitlines()
    assert len(numbered_lines) == 1
    assert numbered_lines[0].endswith(code)

    # Multi-line indented code with both >width and <width lines preserves long line
    # and pads short lines with opaque theme background (no transparent hole)
    multiline = '    msg = "简体中文软换行测试：完整内容不应被裁剪 🚀"\n    x = "短"\n'
    multi_console = _make_console(width=20)
    multi_syntax = Syntax(multiline, "python", indent_guides=indent_guides)
    multi_segments = list(
        multi_console.render(
            multi_syntax,
            multi_console.options.update(overflow="ignore", no_wrap=True),
        )
    )
    multi_console.print(multi_syntax, soft_wrap=True)
    multi_lines = multi_console.export_text(styles=False).splitlines()
    assert len(multi_lines) == 3
    assert code in multi_lines[0]
    assert cell_len(multi_lines[0]) == 53
    assert cell_len(multi_lines[1]) == 20
    assert 'x = "短"' in multi_lines[1]
    assert multi_lines[2] == " " * 20

    expected_bg = Color.parse("#272822")
    non_newline_segments = [seg for seg in multi_segments if seg.text != "\n"]
    assert non_newline_segments
    assert all(
        seg.style is not None and seg.style.bgcolor == expected_bg
        for seg in non_newline_segments
    )


@pytest.mark.parametrize(
    "theme,background_color,expected_bgcolor",
    [
        ("monokai", None, "#272822"),
        ("monokai", "blue", "blue"),
        ("ansi_dark", "blue", "blue"),
    ],
    ids=["monokai_default_bg", "monokai_custom_bg", "ansi_dark_custom_bg"],
)
def test_syntax_opaque_theme_soft_wrap_pads_short_line_with_background_color(
    theme: str,
    background_color: str | None,
    expected_bgcolor: str,
) -> None:
    """Short lines under overflow='ignore' / soft_wrap=True pad to code_width with theme/custom bgcolor."""
    code = 'msg = "中文"'
    assert cell_len(code) == 12
    expected_bg = Color.parse(expected_bgcolor)

    syntax = Syntax(
        code,
        "python",
        theme=theme,
        background_color=background_color,
        code_width=20,
    )
    console = _make_console(width=30)
    segments = list(
        console.render(
            syntax,
            console.options.update(overflow="ignore", no_wrap=True),
        )
    )
    console.print(syntax, soft_wrap=True)
    lines = console.export_text(styles=False).splitlines()

    assert lines == [code + " " * 8]
    assert cell_len(lines[0]) == 20

    non_newline_segments = [seg for seg in segments if seg.text != "\n"]
    assert non_newline_segments
    assert non_newline_segments[-1].text == " " * 8
    assert all(
        seg.style is not None and seg.style.bgcolor == expected_bg
        for seg in non_newline_segments
    )

    # Empty code preserves exact parity with non-ignore rendering
    empty_syntax = Syntax(
        "",
        "python",
        theme=theme,
        background_color=background_color,
        code_width=20,
    )
    empty_ignore_segs = list(
        console.render(
            empty_syntax,
            console.options.update(overflow="ignore", no_wrap=True),
        )
    )
    empty_crop_segs = list(
        console.render(
            empty_syntax,
            console.options.update(overflow="crop"),
        )
    )
    assert "".join(seg.text for seg in empty_ignore_segs) == " " * 20 + "\n"
    assert "".join(seg.text for seg in empty_ignore_segs) == "".join(
        seg.text for seg in empty_crop_segs
    )
    empty_non_nl = [seg for seg in empty_ignore_segs if seg.text != "\n"]
    assert empty_non_nl
    assert all(
        seg.style is not None and seg.style.bgcolor == expected_bg
        for seg in empty_non_nl
    )

    # code_width=0 with empty code matches non-ignore output cleanly
    zero_syntax = Syntax(
        "",
        "python",
        theme=theme,
        background_color=background_color,
        code_width=0,
    )
    zero_ignore_segs = list(
        console.render(
            zero_syntax,
            console.options.update(overflow="ignore", no_wrap=True),
        )
    )
    zero_crop_segs = list(
        console.render(
            zero_syntax,
            console.options.update(overflow="crop"),
        )
    )
    assert [seg.text for seg in zero_ignore_segs] == [
        seg.text for seg in zero_crop_segs
    ]


@pytest.mark.parametrize("overflow", ["crop", "ellipsis", "fold"])
def test_syntax_opaque_theme_non_ignore_overflow_modes_unchanged(
    overflow: OverflowMethod,
) -> None:
    """Non-ignore overflow modes and default console.print(Syntax(...)) keep existing cropping/padding."""
    long_code = 'msg = "简体中文软换行测试：完整内容不应被裁剪 🚀"'
    short_code = 'msg = "中文"'
    expected_bg = Color.parse("#272822")

    # Default console.print(Syntax(...)) crops long line to width=20 with monokai bgcolor
    default_console = _make_console(width=20)
    default_syntax = Syntax(long_code, "python")
    default_segments = list(default_console.render(default_syntax))
    default_console.print(default_syntax)
    default_lines = default_console.export_text(styles=False).splitlines()
    assert len(default_lines) == 1
    assert cell_len(default_lines[0]) == 20
    assert default_lines[0].startswith('msg = "简体中文')
    assert all(
        seg.style is not None and seg.style.bgcolor == expected_bg
        for seg in default_segments
        if seg.text != "\n"
    )

    # Explicit non-ignore overflow mode on long line
    mode_console = _make_console(width=20)
    mode_syntax = Syntax(long_code, "python")
    mode_segments = list(
        mode_console.render(
            mode_syntax,
            mode_console.options.update(overflow=overflow),
        )
    )
    mode_console.print(mode_syntax, overflow=overflow)
    mode_lines = mode_console.export_text(styles=False).splitlines()
    assert len(mode_lines) == 1
    assert cell_len(mode_lines[0]) == 20
    if overflow == "ellipsis":
        assert mode_lines[0].endswith("…")
    else:
        assert mode_lines == default_lines
    assert all(
        seg.style is not None and seg.style.bgcolor == expected_bg
        for seg in mode_segments
        if seg.text != "\n"
    )

    # Explicit non-ignore overflow mode on short line pads to code_width=20 with monokai bgcolor
    short_console = _make_console(width=30)
    short_syntax = Syntax(short_code, "python", code_width=20)
    short_segments = list(
        short_console.render(
            short_syntax,
            short_console.options.update(overflow=overflow),
        )
    )
    short_console.print(short_syntax, overflow=overflow)
    short_lines = short_console.export_text(styles=False).splitlines()
    assert short_lines == [short_code + " " * 8]
    assert cell_len(short_lines[0]) == 20
    assert all(
        seg.style is not None and seg.style.bgcolor == expected_bg
        for seg in short_segments
        if seg.text != "\n"
    )


def _assert_no_mid_grapheme_segments(
    segments: Sequence[Segment],
    expected_graphemes: Sequence[str] = (),
    unicode_version: str = "auto",
) -> None:
    """Assert no Segment boundary splits a protected multi-codepoint grapheme."""
    text_segments = [seg for seg in segments if not seg.control]
    full_plain = "".join(seg.text for seg in text_segments)
    for grapheme in expected_graphemes:
        expected_count = full_plain.count(grapheme)
        assert expected_count > 0, f"missing expected grapheme {grapheme!r}"
        intact_count = sum(seg.text.count(grapheme) for seg in text_segments)
        assert intact_count == expected_count, (
            f"grapheme {grapheme!r} split across segments: "
            f"{[seg.text for seg in text_segments]!r}"
        )

    for line_segs in Segment.split_lines(text_segments):
        line_plain = "".join(seg.text for seg in line_segs)
        if line_plain.isascii() or _PROTECTED_GRAPHEME_RE.search(line_plain) is None:
            continue
        graphemes, _ = split_graphemes(line_plain, unicode_version)
        interior: set[int] = set()
        for g_start, g_end, _ in graphemes:
            if (
                g_end - g_start > 1
                and _PROTECTED_GRAPHEME_RE.search(line_plain, g_start, g_end)
                is not None
            ):
                interior.update(range(g_start + 1, g_end))
        offset = 0
        for seg in line_segs:
            if offset in interior:
                raise AssertionError(
                    f"segment boundary at {offset} splits grapheme in "
                    f"{[s.text for s in line_segs]!r}"
                )
            offset += len(seg.text)


def _assert_no_mid_grapheme_sgr(
    ansi_output: str, plain_output: str, graphemes: Sequence[str]
) -> None:
    """Assert no ANSI SGR sequence is emitted inside any expected grapheme."""
    for grapheme in graphemes:
        expected_count = plain_output.count(grapheme)
        assert expected_count > 0, f"missing expected grapheme {grapheme!r}"
        assert (
            ansi_output.count(grapheme) == expected_count
        ), f"mid-grapheme ANSI SGR inside {grapheme!r}: {ansi_output!r}"


@pytest.mark.parametrize("theme", ["monokai", "ansi_dark"])
@pytest.mark.parametrize("line_numbers", [True, False])
def test_syntax_bash_keycap_graphemes_intact_and_panel_aligned(
    theme: str, line_numbers: bool
) -> None:
    """Bash keycap emoji stay intact in single Segments with aligned Panel.fit borders."""
    code = "echo 1\ufe0f\u20e3 安装 2\ufe0f\u20e3 启动"
    keycaps = ("1\ufe0f\u20e3", "2\ufe0f\u20e3")
    syntax = Syntax(code, "bash", theme=theme, line_numbers=line_numbers)

    console = _make_console(width=60)
    segments = list(console.render(syntax))
    _assert_no_mid_grapheme_segments(segments, keycaps)
    console.print(syntax)
    _assert_no_mid_grapheme_sgr(
        console.export_text(clear=False, styles=True),
        console.export_text(styles=False),
        keycaps,
    )

    panel = Panel.fit(syntax, padding=0)
    panel_console = _make_console(width=60)
    panel_segments = list(panel_console.render(panel))
    _assert_no_mid_grapheme_segments(panel_segments, keycaps)
    panel_console.print(panel)
    panel_ansi = panel_console.export_text(clear=False, styles=True)
    panel_plain = panel_console.export_text(styles=False)
    _assert_no_mid_grapheme_sgr(panel_ansi, panel_plain, keycaps)
    panel_lines = panel_plain.splitlines()
    assert len(panel_lines) == 3
    border_width = cell_len(panel_lines[0])
    assert all(cell_len(line) == border_width for line in panel_lines)


def test_syntax_bash_keycap_line_range_intact() -> None:
    """Syntax(line_range=...) also keeps keycap emoji intact without mid-grapheme SGR."""
    code = (
        "echo 0\ufe0f\u20e3 准备\n"
        "echo 1\ufe0f\u20e3 安装 2\ufe0f\u20e3 启动\n"
        "echo 3\ufe0f\u20e3 完成"
    )
    keycaps = ("1\ufe0f\u20e3", "2\ufe0f\u20e3")
    syntax = Syntax(code, "bash", theme="monokai", line_numbers=True, line_range=(2, 2))
    console = _make_console(width=60)
    segments = list(console.render(syntax))
    _assert_no_mid_grapheme_segments(segments, keycaps)
    console.print(syntax)
    ansi = console.export_text(clear=False, styles=True)
    plain = console.export_text(styles=False)
    assert "准备" not in plain and "完成" not in plain
    _assert_no_mid_grapheme_sgr(ansi, plain, keycaps)


@pytest.mark.parametrize(
    "theme,expected_width",
    [("monokai", 20), ("ansi_dark", 19)],
)
def test_syntax_markdown_keycap_graphemes_intact_exact_code_width(
    theme: str, expected_width: int
) -> None:
    """Markdown *️⃣ keycaps stay intact in single Segments with exact rendered width."""
    code = "*\ufe0f\u20e3 第一项 *\ufe0f\u20e3 第二项"
    keycaps = ("*\ufe0f\u20e3",)
    syntax = Syntax(code, "markdown", theme=theme, code_width=20)

    console = _make_console(width=40)
    segments = list(console.render(syntax))
    _assert_no_mid_grapheme_segments(segments, keycaps)
    console.print(syntax)
    ansi = console.export_text(clear=False, styles=True)
    plain = console.export_text(styles=False)
    _assert_no_mid_grapheme_sgr(ansi, plain, keycaps)
    lines = plain.splitlines()
    assert len(lines) == 1
    assert cell_len(lines[0]) == expected_width
    assert lines[0].count("*\ufe0f\u20e3") == 2


@pytest.mark.parametrize(
    "lexer,code,expected_graphemes",
    [
        (
            "bash",
            "echo #\ufe0f\u20e3 1\ufe0f\u20e3 9\ufe0f\u20e3 *\ufe0f\u20e3 "
            "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466 "
            "\U0001f469\u200d\U0001f4bb \U0001f44d\U0001f3fd \U0001f1e8\U0001f1f3",
            (
                "#\ufe0f\u20e3",
                "1\ufe0f\u20e3",
                "9\ufe0f\u20e3",
                "*\ufe0f\u20e3",
                "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466",
                "\U0001f469\u200d\U0001f4bb",
                "\U0001f44d\U0001f3fd",
                "\U0001f1e8\U0001f1f3",
            ),
        ),
        (
            "markdown",
            "#\ufe0f\u20e3 标题\n"
            "*\ufe0f\u20e3 第一项 *\ufe0f\u20e3 第二项\n"
            "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466 "
            "\U0001f469\u200d\U0001f4bb \U0001f44d\U0001f3fd \U0001f1e8\U0001f1f3",
            (
                "#\ufe0f\u20e3",
                "*\ufe0f\u20e3",
                "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466",
                "\U0001f469\u200d\U0001f4bb",
                "\U0001f44d\U0001f3fd",
                "\U0001f1e8\U0001f1f3",
            ),
        ),
        (
            "python",
            'msg = "1\ufe0f\u20e3 #\ufe0f\u20e3 *\ufe0f\u20e3 '
            '\U0001f469\u200d\U0001f4bb \U0001f44d\U0001f3fd \U0001f1e8\U0001f1f3" '
            "# 2\ufe0f\u20e3",
            (
                "1\ufe0f\u20e3",
                "2\ufe0f\u20e3",
                "#\ufe0f\u20e3",
                "*\ufe0f\u20e3",
                "\U0001f469\u200d\U0001f4bb",
                "\U0001f44d\U0001f3fd",
                "\U0001f1e8\U0001f1f3",
            ),
        ),
        (
            "python",
            "1\ufe0f\u20e3 + 2\ufe0f\u20e3\n"
            "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466 "
            "\U0001f469\u200d\U0001f4bb \U0001f44d\U0001f3fd \U0001f1e8\U0001f1f3",
            (
                "1\ufe0f\u20e3",
                "2\ufe0f\u20e3",
                "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466",
                "\U0001f469\u200d\U0001f4bb",
                "\U0001f44d\U0001f3fd",
                "\U0001f1e8\U0001f1f3",
            ),
        ),
        (
            "json",
            '{"step": "1\ufe0f\u20e3", "tag": "#\ufe0f\u20e3", '
            '"team": "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466", '
            '"dev": "\U0001f469\u200d\U0001f4bb", '
            '"ok": "\U0001f44d\U0001f3fd", "flag": "\U0001f1e8\U0001f1f3"}',
            (
                "1\ufe0f\u20e3",
                "#\ufe0f\u20e3",
                "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466",
                "\U0001f469\u200d\U0001f4bb",
                "\U0001f44d\U0001f3fd",
                "\U0001f1e8\U0001f1f3",
            ),
        ),
        (
            "yaml",
            "step: 1\ufe0f\u20e3\ntag: #\ufe0f\u20e3\nstar: *\ufe0f\u20e3\n"
            "flag: \U0001f1e8\U0001f1f3",
            ("1\ufe0f\u20e3", "#\ufe0f\u20e3", "*\ufe0f\u20e3", "\U0001f1e8\U0001f1f3"),
        ),
    ],
    ids=["bash", "markdown", "python_str", "python_error_tokens", "json", "yaml"],
)
def test_syntax_keycap_zwj_skintone_flag_across_lexers(
    lexer: str, code: str, expected_graphemes: tuple[str, ...]
) -> None:
    """Keycaps, ZWJ, skin-tone, and flag emoji stay intact across Pygments lexers."""
    panel = Panel.fit(
        Syntax(code, lexer, theme="monokai", line_numbers=True), padding=0
    )
    console = _make_console(width=100)
    segments = list(console.render(panel))
    _assert_no_mid_grapheme_segments(segments, expected_graphemes)
    console.print(panel)
    ansi = console.export_text(clear=False, styles=True)
    plain = console.export_text(styles=False)
    _assert_no_mid_grapheme_sgr(ansi, plain, expected_graphemes)
    lines = plain.splitlines()
    border_width = cell_len(lines[0])
    assert all(cell_len(line) == border_width for line in lines)


@pytest.mark.parametrize("width", [10, 11, 12, 14, 18])
@pytest.mark.parametrize(
    "lexer,code,expected_graphemes",
    [
        (
            "bash",
            "echo 1\ufe0f\u20e3 安装 2\ufe0f\u20e3 启动 3\ufe0f\u20e3 验证",
            ("1\ufe0f\u20e3", "2\ufe0f\u20e3", "3\ufe0f\u20e3"),
        ),
        (
            "markdown",
            "*\ufe0f\u20e3 第一项 *\ufe0f\u20e3 第二项 *\ufe0f\u20e3 第三项",
            ("*\ufe0f\u20e3",),
        ),
    ],
    ids=["bash", "markdown"],
)
def test_syntax_grapheme_word_wrap_intact(
    width: int, lexer: str, code: str, expected_graphemes: tuple[str, ...]
) -> None:
    """word_wrap=True keeps protected emoji graphemes intact with exact padded widths."""
    syntax = Syntax(code, lexer, theme="monokai", word_wrap=True)
    console = _make_console(width=width)
    segments = list(console.render(syntax))
    _assert_no_mid_grapheme_segments(segments, expected_graphemes)
    console.print(syntax)
    ansi = console.export_text(clear=False, styles=True)
    plain = console.export_text(styles=False)
    _assert_no_mid_grapheme_sgr(ansi, plain, expected_graphemes)
    lines = plain.splitlines()
    assert all(cell_len(line) == width for line in lines)


def test_syntax_grapheme_code_width_crop_and_stylized_ranges() -> None:
    """code_width cropping drops whole keycaps cleanly and stylized_ranges compose intact."""
    # Crop directly through the second *️⃣ (cells 10..12) at code_width=11
    md_syntax = Syntax(
        "*\ufe0f\u20e3 第一项 *\ufe0f\u20e3 第二项",
        "markdown",
        theme="monokai",
        code_width=11,
    )
    md_console = _make_console(width=30)
    md_segments = list(md_console.render(md_syntax))
    _assert_no_mid_grapheme_segments(md_segments, ("*\ufe0f\u20e3",))
    md_console.print(md_syntax)
    md_line = md_console.export_text(styles=False).splitlines()[0]
    assert md_line == "*\ufe0f\u20e3 第一项  "
    assert cell_len(md_line) == 11

    # Crop directly through 1️⃣ (cells 5..7) at code_width=6
    bash_crop = Syntax(
        "echo 1\ufe0f\u20e3 安装 2\ufe0f\u20e3 启动",
        "bash",
        theme="monokai",
        code_width=6,
    )
    bash_console = _make_console(width=30)
    bash_crop_segs = list(bash_console.render(bash_crop))
    _assert_no_mid_grapheme_segments(bash_crop_segs)
    bash_console.print(bash_crop)
    bash_line = bash_console.export_text(styles=False).splitlines()[0]
    assert bash_line == "echo  "
    assert cell_len(bash_line) == 6

    # stylize_range + background_color on intact keycaps
    styled_syntax = Syntax(
        "echo 1\ufe0f\u20e3 安装 2\ufe0f\u20e3 启动",
        "bash",
        theme="monokai",
        background_color="#111111",
    )
    styled_syntax.stylize_range("underline", (1, 0), (1, 4))
    styled_syntax.stylize_range("bold", (1, 5), (1, 8))
    styled_console = _make_console(width=40)
    styled_segs = list(styled_console.render(styled_syntax))
    _assert_no_mid_grapheme_segments(styled_segs, ("1\ufe0f\u20e3", "2\ufe0f\u20e3"))
    expected_bg = Color.parse("#111111")
    assert all(
        seg.style is not None and seg.style.bgcolor == expected_bg
        for seg in styled_segs
        if seg.text != "\n"
    )
    echo_segs = [seg for seg in styled_segs if seg.text == "echo"]
    assert echo_segs and echo_segs[0].style is not None and echo_segs[0].style.underline
    keycap1_segs = [seg for seg in styled_segs if "1\ufe0f\u20e3" in seg.text]
    assert (
        len(keycap1_segs) == 1
        and keycap1_segs[0].text == "1\ufe0f\u20e3"
        and keycap1_segs[0].style is not None
        and keycap1_segs[0].style.bold
    )
    keycap2_segs = [seg for seg in styled_segs if "2\ufe0f\u20e3" in seg.text]
    assert (
        len(keycap2_segs) == 1
        and keycap2_segs[0].style is not None
        and not keycap2_segs[0].style.bold
    )


def test_syntax_ascii_and_cjk_number_highlighting_unchanged() -> None:
    """Plain ASCII/CJK numbers keep Number token styling, and '12️⃣' splits before '2️⃣'."""
    theme = PygmentsSyntaxTheme("monokai")
    number_color = theme.get_style_for_token(Number).color
    builtin_color = theme.get_style_for_token(Name.Builtin).color

    console = _make_console(width=40)
    plain_segs = list(
        console.render(Syntax("echo 123 安装 456", "bash", theme="monokai"))
    )
    by_text = {seg.text: seg.style for seg in plain_segs if seg.text.strip()}
    assert by_text["echo"] is not None and by_text["echo"].color == builtin_color
    assert by_text["123"] is not None and by_text["123"].color == number_color
    assert by_text["456"] is not None and by_text["456"].color == number_color
    assert "安装" in by_text

    # Adjacent leading digit '1' stays Number while keycap '2️⃣' remains intact
    mixed_segs = list(
        console.render(Syntax("echo 12\ufe0f\u20e3", "bash", theme="monokai"))
    )
    _assert_no_mid_grapheme_segments(mixed_segs, ("2\ufe0f\u20e3",))
    one_segs = [seg for seg in mixed_segs if seg.text == "1"]
    assert (
        len(one_segs) == 1
        and one_segs[0].style is not None
        and one_segs[0].style.color == number_color
    )


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_syntax_protected_graphemes_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """Token snapping preserves protected graphemes and Panel widths across all 21 Unicode versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    major = int(unicode_version.split(".", 1)[0])
    cases: list[tuple[str, str, tuple[str, ...]]] = [
        (
            "bash",
            "echo 1\ufe0f\u20e3 安装 2\ufe0f\u20e3 启动",
            ("1\ufe0f\u20e3", "2\ufe0f\u20e3"),
        ),
        (
            "markdown",
            "*\ufe0f\u20e3 第一项 *\ufe0f\u20e3 第二项",
            ("*\ufe0f\u20e3",),
        ),
        (
            "python",
            "1\ufe0f\u20e3 + 2\ufe0f\u20e3\n"
            "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466 "
            "\U0001f469\u200d\U0001f4bb \U0001f44d\U0001f3fd \U0001f1e8\U0001f1f3",
            (
                "1\ufe0f\u20e3",
                "2\ufe0f\u20e3",
                "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466",
                "\U0001f469\u200d\U0001f4bb",
                *(("\U0001f44d\U0001f3fd",) if major >= 8 else ()),
                *(("\U0001f1e8\U0001f1f3",) if major >= 6 else ()),
            ),
        ),
    ]
    for lexer, code, expected in cases:
        panel = Panel.fit(
            Syntax(code, lexer, theme="monokai", line_numbers=True), padding=0
        )
        console = _make_console(width=60)
        segments = list(console.render(panel))
        _assert_no_mid_grapheme_segments(
            segments, expected, unicode_version=unicode_version
        )
        console.print(panel)
        ansi = console.export_text(clear=False, styles=True)
        plain = console.export_text(styles=False)
        _assert_no_mid_grapheme_sgr(ansi, plain, expected)
        lines = plain.splitlines()
        border_width = cell_len(lines[0], unicode_version)
        assert all(cell_len(line, unicode_version) == border_width for line in lines)


@pytest.mark.parametrize(
    "encoding,code",
    [
        ("gbk", "变量 = '你好'"),
        ("cp936", "变量 = '你好'"),
        ("big5", "x = '你好'"),
        ("shift_jis", "x = 'hello'"),
        ("cp949", "x = 'hello'"),
        ("cp1252", "x = 'hello'"),
        ("ascii", "x = 'hello'"),
    ],
    ids=["gbk", "cp936", "big5", "shift_jis", "cp949", "cp1252", "ascii"],
)
def test_syntax_highlight_pointer_ascii_only_non_utf_encodings(
    encoding: str, code: str
) -> None:
    """Syntax highlight_lines falls back to '> ' on non-UTF streams with ascii_only=True."""
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding)
    console = Console(
        file=stream,
        width=60,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    assert console.options.ascii_only is True

    syntax = Syntax(
        code,
        "python",
        theme="monokai",
        line_numbers=True,
        highlight_lines={1},
        indent_guides=True,
    )
    console.print(syntax)
    stream.flush()
    output = raw.getvalue().decode(encoding)
    assert "> 1 " in output
    assert code in output
    assert "\u2771" not in output

    segments = list(console.render(syntax))
    pointer_segments = [seg for seg in segments if seg.text == "> "]
    assert len(pointer_segments) == 1
    assert pointer_segments[0].style is not None
    assert pointer_segments[0].style.color == Color.parse("red")
    assert pointer_segments[0].style.bgcolor == Color.parse("#272822")


@pytest.mark.parametrize("encoding", ["utf-8", "cp65001"])
def test_syntax_highlight_pointer_utf8_keeps_unicode_chevron(encoding: str) -> None:
    """UTF-8 and cp65001 streams continue emitting the Unicode '❱ ' highlight pointer."""
    raw: io.BytesIO | None = None
    stream: io.TextIOBase
    if encoding == "cp65001" and sys.platform != "win32":

        class _CP65001StringIO(io.StringIO):
            @property
            def encoding(self) -> str:
                return "cp65001"

        stream = _CP65001StringIO()
    else:
        raw = io.BytesIO()
        stream = io.TextIOWrapper(raw, encoding=encoding)
    console = Console(
        file=stream,
        width=60,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    assert console.options.ascii_only is False

    console.print(
        Syntax("变量 = '你好'", "python", line_numbers=True, highlight_lines={1})
    )
    stream.flush()
    if raw is not None:
        output = raw.getvalue().decode("utf-8")
    else:
        assert isinstance(stream, io.StringIO)
        output = stream.getvalue()
    assert "\u2771 1 " in output
    assert "变量 = '你好'" in output


@pytest.mark.parametrize(
    "encoding,source,expected_snippet",
    [
        ("gbk", "变量 = '你好'\n结果 = 1 / 0\n", "变量 = '你好'"),
        ("cp936", "变量 = '你好'\n结果 = 1 / 0\n", "变量 = '你好'"),
        ("cp1252", "value = 'hello'\nresult = 1 / 0\n", "value = 'hello'"),
        ("ascii", "value = 'hello'\nresult = 1 / 0\n", "value = 'hello'"),
    ],
    ids=["gbk", "cp936", "cp1252", "ascii"],
)
def test_traceback_renders_on_gbk_and_non_utf_streams_without_unicode_encode_error(
    tmp_path: Path,
    encoding: str,
    source: str,
    expected_snippet: str,
) -> None:
    """Traceback rendering uses ASCII '> ' pointer on GBK/cp936/cp1252/ascii streams."""
    script_path = tmp_path / f"crash_{encoding}.py"
    script_path.write_text(source, encoding="utf-8")
    path_str = str(script_path)
    linecache.cache.pop(path_str, None)

    try:
        code_obj = compile(source, path_str, "exec")
        raw = io.BytesIO()
        stream = io.TextIOWrapper(raw, encoding=encoding)
        console = Console(
            file=stream,
            width=70,
            legacy_windows=False,
            color_system=None,
            _environ={},
        )
        assert console.options.ascii_only is True

        raw_print_exc = io.BytesIO()
        stream_print_exc = io.TextIOWrapper(raw_print_exc, encoding=encoding)
        console_print_exc = Console(
            file=stream_print_exc,
            width=70,
            legacy_windows=False,
            color_system=None,
            _environ={},
        )

        try:
            exec(code_obj, {})
        except ZeroDivisionError as exc:
            exc_tb = exc.__traceback__
            assert exc_tb is not None
            inner_tb = exc_tb.tb_next if exc_tb.tb_next is not None else exc_tb
            rich_tb = Traceback.from_exception(type(exc), exc, inner_tb, width=70)
            console.print(rich_tb)
            console_print_exc.print_exception(extra_lines=0)
        else:
            pytest.fail("Expected ZeroDivisionError")

        stream.flush()
        output = raw.getvalue().decode(encoding)
        assert "> 2 " in output
        assert expected_snippet in output
        assert "ZeroDivisionError" in output
        assert "\u2771" not in output

        stream_print_exc.flush()
        print_exc_output = raw_print_exc.getvalue().decode(encoding)
        assert "> 2 " in print_exc_output
        assert "ZeroDivisionError" in print_exc_output
        assert "\u2771" not in print_exc_output

        # UTF-8 Traceback still emits the Unicode '❱ ' highlight pointer
        utf8_raw = io.BytesIO()
        utf8_stream = io.TextIOWrapper(utf8_raw, encoding="utf-8")
        utf8_console = Console(
            file=utf8_stream,
            width=70,
            legacy_windows=False,
            color_system=None,
            _environ={},
        )
        utf8_console.print(rich_tb)
        utf8_stream.flush()
        utf8_output = utf8_raw.getvalue().decode("utf-8")
        assert "\u2771 2 " in utf8_output
    finally:
        linecache.cache.pop(path_str, None)


@pytest.mark.parametrize(
    "encoding,source,target_substring",
    [
        ("gbk", 'print("你好"，1)', "，"),
        ("cp936", 'print("你好"，1)', "，"),
        ("cp1252", "x = (1 + 2", None),
        ("ascii", "x = (1 + 2", None),
    ],
    ids=["gbk", "cp936", "cp1252", "ascii"],
)
def test_traceback_syntax_error_caret_ascii_only_and_utf8(
    encoding: str,
    source: str,
    target_substring: str | None,
) -> None:
    """SyntaxError traceback emits ASCII '^' caret on ascii_only streams and '▲' on UTF-8."""
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding)
    console = Console(
        file=stream,
        width=70,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    assert console.options.ascii_only is True

    try:
        compile(source, "<string>", "exec")
    except SyntaxError as exc:
        rich_tb = Traceback.from_exception(type(exc), exc, exc.__traceback__, width=70)
        console.print_exception(extra_lines=0)
    else:
        pytest.fail("Expected SyntaxError")

    stream.flush()
    output = raw.getvalue().decode(encoding)
    assert "SyntaxError" in output
    assert "^" in output
    assert "\u25b2" not in output
    assert "\u2771" not in output

    if target_substring is not None:
        lines = output.splitlines()
        caret_idx = next(i for i, line in enumerate(lines) if "^" in line)
        code_inner = lines[caret_idx - 1][2:-2].rstrip(" ")
        caret_inner = lines[caret_idx][2:-2].rstrip(" ")
        assert caret_inner.index("^") == cell_len(
            code_inner[: code_inner.index(target_substring)]
        )

    # UTF-8 SyntaxError traceback continues emitting Unicode '▲' caret
    utf8_raw = io.BytesIO()
    utf8_stream = io.TextIOWrapper(utf8_raw, encoding="utf-8")
    utf8_console = Console(
        file=utf8_stream,
        width=70,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    utf8_console.print(rich_tb)
    utf8_stream.flush()
    utf8_output = utf8_raw.getvalue().decode("utf-8")
    assert "\u25b2" in utf8_output
    assert "SyntaxError" in utf8_output


@pytest.mark.parametrize("pair", ["——", "……"], ids=["em_dash_pair", "ellipsis_pair"])
@pytest.mark.parametrize(
    "theme,background_color,expected_bgcolor",
    [
        ("monokai", None, "#272822"),
        ("monokai", "blue", "blue"),
        ("ansi_dark", None, None),
        ("monokai", "default", None),
    ],
    ids=[
        "monokai_opaque",
        "monokai_blue_bg",
        "ansi_dark_transparent",
        "monokai_default_transparent",
    ],
)
@pytest.mark.parametrize(
    "line_numbers,line_range",
    [
        (True, None),
        (False, (1, 1)),
        (True, (1, 1)),
    ],
    ids=["line_numbers", "line_range_only", "line_numbers_and_range"],
)
def test_syntax_no_word_wrap_crop_preserves_cjk_pairs_and_matches_simple_path(
    pair: str,
    theme: str,
    background_color: str | None,
    expected_bgcolor: str | None,
    line_numbers: bool,
    line_range: tuple[int, int] | None,
) -> None:
    """Syntax(word_wrap=False) with line_numbers or line_range does not split —— / ……."""
    code = f"中文{pair}测试"
    expected_code = "中文 " if expected_bgcolor is not None else "中文"
    expected_gutter = "  1 " if line_numbers else ""

    simple_syntax = Syntax(
        code,
        "text",
        theme=theme,
        background_color=background_color,
        line_numbers=False,
        word_wrap=False,
        code_width=5,
    )
    simple_console = _make_console(width=30)
    simple_console.print(simple_syntax)
    simple_lines = simple_console.export_text(styles=False).splitlines()
    assert simple_lines == [expected_code]

    syntax = Syntax(
        code,
        "text",
        theme=theme,
        background_color=background_color,
        line_numbers=line_numbers,
        line_range=line_range,
        word_wrap=False,
        code_width=5,
    )
    console = _make_console(width=30)
    segments = list(console.render(syntax))
    console.print(syntax)
    lines = console.export_text(styles=False).splitlines()

    assert lines == [f"{expected_gutter}{expected_code}"]
    assert pair[0] not in lines[0]
    assert lines[0][len(expected_gutter) :] == simple_lines[0]

    non_nl = [seg for seg in segments if seg.text != "\n"]
    if expected_bgcolor is not None:
        expected_bg = Color.parse(expected_bgcolor)
        assert non_nl[-1].text == " "
        assert all(
            seg.style is not None and seg.style.bgcolor == expected_bg for seg in non_nl
        )
    else:
        assert not lines[0].endswith(" ")

    # Exact-fit code_width=6 keeps the complete 2-char pair intact
    fit_syntax = Syntax(
        code,
        "text",
        theme=theme,
        background_color=background_color,
        line_numbers=line_numbers,
        line_range=line_range,
        word_wrap=False,
        code_width=6,
    )
    fit_console = _make_console(width=30)
    fit_console.print(fit_syntax)
    assert fit_console.export_text(styles=False).splitlines() == [
        f"{expected_gutter}中文{pair}"
    ]


@pytest.mark.parametrize("indent_guides", [False, True])
@pytest.mark.parametrize("theme", ["monokai", "ansi_dark"])
def test_syntax_no_word_wrap_cjk_pairs_indent_guides_highlight_and_stylize_range(
    indent_guides: bool,
    theme: str,
) -> None:
    """indent_guides, highlight_lines, stylize_range, and soft_wrap preserve CJK pair cropping parity."""
    code = "def run():\n    # 中文——测试\n    # 中文……说明\n"
    is_opaque = theme == "monokai"
    prefix = "│   " if indent_guides else "    "
    pad = " " if is_opaque else ""

    simple_console = _make_console(width=40)
    simple_syntax = Syntax(
        code,
        "python",
        theme=theme,
        line_numbers=False,
        word_wrap=False,
        indent_guides=indent_guides,
        code_width=11,
    )
    simple_console.print(simple_syntax)
    simple_lines = simple_console.export_text(styles=False).splitlines()

    numbered_console = _make_console(width=40)
    numbered_syntax = Syntax(
        code,
        "python",
        theme=theme,
        line_numbers=True,
        line_range=(2, 3),
        highlight_lines={2},
        word_wrap=False,
        indent_guides=indent_guides,
        code_width=11,
    )
    numbered_console.print(numbered_syntax)
    numbered_lines = numbered_console.export_text(styles=False).splitlines()

    assert numbered_lines == [
        f"❱ 2 {prefix}# 中文{pad}",
        f"  3 {prefix}# 中文{pad}",
    ]
    assert [line[4:] for line in numbered_lines] == simple_lines[1:3]

    # stylize_range covering the cropped pair trims style before background padding
    styled_simple = Syntax(
        "中文——测试", "text", theme=theme, line_numbers=False, code_width=5
    )
    styled_simple.stylize_range("underline", (1, 0), (1, 6))
    styled_numbered = Syntax(
        "中文——测试", "text", theme=theme, line_numbers=True, code_width=5
    )
    styled_numbered.stylize_range("underline", (1, 0), (1, 6))
    styled_console = _make_console(width=30)
    simple_segs = [
        seg for seg in styled_console.render(styled_simple) if seg.text != "\n"
    ]
    numbered_segs = [
        seg for seg in styled_console.render(styled_numbered) if seg.text != "\n"
    ]
    # Drop the two line-number gutter segments ("  ", "1 ")
    assert numbered_segs[2:] == simple_segs
    if is_opaque:
        assert numbered_segs[-1].text == " "
        assert numbered_segs[-1].style is not None
        assert not numbered_segs[-1].style.underline

    # soft_wrap=True (options.no_wrap=True) preserves full uncropped pairs
    soft_console = _make_console(width=15)
    soft_console.print(numbered_syntax, soft_wrap=True)
    soft_lines = soft_console.export_text(styles=False).splitlines()
    assert soft_lines == [
        f"❱ 2 {prefix}# 中文——测试",
        f"  3 {prefix}# 中文……说明",
    ]


@pytest.mark.parametrize("theme", ["monokai", "ansi_dark"])
@pytest.mark.parametrize(
    "line_numbers,line_range",
    [(True, None), (False, (1, 1))],
    ids=["line_numbers", "line_range"],
)
@pytest.mark.parametrize(
    "code,code_width,expected_opaque,expected_transparent",
    [
        ("中文———测试", 5, "中文—", "中文—"),
        ("中文———测试", 6, "中文——", "中文——"),
        ("中文………测试", 5, "中文…", "中文…"),
        ("中文………测试", 6, "中文……", "中文……"),
        ("中文—测试", 5, "中文—", "中文—"),
        ("中文…测试", 5, "中文…", "中文…"),
        ("——测试", 1, " ", ""),
        ("……测试", 1, " ", ""),
    ],
    ids=[
        "triple_em_dash_w5",
        "triple_em_dash_w6",
        "triple_ellipsis_w5",
        "triple_ellipsis_w6",
        "single_em_dash",
        "single_ellipsis",
        "leading_em_dash_pair",
        "leading_ellipsis_pair",
    ],
)
def test_syntax_no_word_wrap_cjk_pair_controls_and_leading_pair_parity(
    theme: str,
    line_numbers: bool,
    line_range: tuple[int, int] | None,
    code: str,
    code_width: int,
    expected_opaque: str,
    expected_transparent: str,
) -> None:
    """3+ repeated —/…, single —/…, and leading pairs match line_numbers=False exactly."""
    expected = expected_opaque if theme == "monokai" else expected_transparent
    gutter = "  1 " if line_numbers else ""

    simple_console = _make_console(width=30)
    simple_console.print(
        Syntax(code, "text", theme=theme, line_numbers=False, code_width=code_width)
    )
    simple_line = simple_console.export_text(styles=False).splitlines()[0]
    assert simple_line == expected

    console = _make_console(width=30)
    console.print(
        Syntax(
            code,
            "text",
            theme=theme,
            line_numbers=line_numbers,
            line_range=line_range,
            code_width=code_width,
        )
    )
    rendered_line = console.export_text(styles=False).splitlines()[0]
    assert rendered_line == f"{gutter}{expected}"
    assert rendered_line[len(gutter) :] == simple_line


@pytest.mark.parametrize("theme", ["monokai", "ansi_dark"])
@pytest.mark.parametrize(
    "line_numbers,line_range",
    [(True, None), (False, (1, 1))],
    ids=["line_numbers", "line_range"],
)
def test_syntax_no_word_wrap_crop_emoji_and_cjk_pair_boundary_parity(
    theme: str,
    line_numbers: bool,
    line_range: tuple[int, int] | None,
) -> None:
    """Multi-codepoint emoji at or before the crop boundary stay intact with no split pair."""
    gutter = "  1 " if line_numbers else ""
    pad = " " if theme == "monokai" else ""

    # 1. Crop directly through keycap 1️⃣ (cells 5..7) at code_width=6
    keycap_code = "echo 1\ufe0f\u20e3 安装 2\ufe0f\u20e3 启动"
    simple_keycap_console = _make_console(width=30)
    simple_keycap_console.print(
        Syntax(keycap_code, "bash", theme=theme, line_numbers=False, code_width=6)
    )
    simple_keycap_line = simple_keycap_console.export_text(styles=False).splitlines()[0]

    keycap_syntax = Syntax(
        keycap_code,
        "bash",
        theme=theme,
        line_numbers=line_numbers,
        line_range=line_range,
        code_width=6,
    )
    keycap_console = _make_console(width=30)
    _assert_no_mid_grapheme_segments(list(keycap_console.render(keycap_syntax)))
    keycap_console.print(keycap_syntax)
    keycap_line = keycap_console.export_text(styles=False).splitlines()[0]
    assert keycap_line == f"{gutter}echo  "
    assert keycap_line[len(gutter) :] == simple_keycap_line

    # 2. ZWJ family emoji immediately before paired —— / …… cropped at code_width=3
    family = "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466"
    for pair in ("——", "……"):
        emoji_pair_code = f"{family}{pair}测试"
        simple_ep_console = _make_console(width=30)
        simple_ep_console.print(
            Syntax(
                emoji_pair_code, "text", theme=theme, line_numbers=False, code_width=3
            )
        )
        simple_ep_line = simple_ep_console.export_text(styles=False).splitlines()[0]

        ep_syntax = Syntax(
            emoji_pair_code,
            "text",
            theme=theme,
            line_numbers=line_numbers,
            line_range=line_range,
            code_width=3,
        )
        ep_console = _make_console(width=30)
        _assert_no_mid_grapheme_segments(list(ep_console.render(ep_syntax)), (family,))
        ep_console.print(ep_syntax)
        ep_line = ep_console.export_text(styles=False).splitlines()[0]
        assert ep_line == f"{gutter}{family}{pad}"
        assert pair[0] not in ep_line
        assert ep_line[len(gutter) :] == simple_ep_line


@pytest.mark.parametrize(
    "tb_width,code_width",
    [(30, 18), (26, None)],
    ids=["explicit_code_width", "auto_available_code_width"],
)
def test_traceback_default_word_wrap_false_does_not_split_cjk_pairs(
    tmp_path: Path,
    tb_width: int,
    code_width: int | None,
) -> None:
    """Default Traceback(word_wrap=False) source frames do not split —— or …… at crop boundary."""
    source = "x = 1 + 2  # 中文——测试\ny = 1 / 0  # 中文……说明\n"
    script_path = tmp_path / "cjk_pair_tb.py"
    script_path.write_text(source, encoding="utf-8")
    path_str = str(script_path)
    linecache.cache.pop(path_str, None)

    try:
        code_obj = compile(source, path_str, "exec")
        try:
            exec(code_obj, {})
        except ZeroDivisionError as exc:
            exc_tb = exc.__traceback__
            assert exc_tb is not None
            inner_tb = exc_tb.tb_next if exc_tb.tb_next is not None else exc_tb
            rich_tb = Traceback.from_exception(
                type(exc),
                exc,
                inner_tb,
                width=tb_width,
                code_width=code_width,
                extra_lines=1,
            )
            assert rich_tb.word_wrap is False
        else:
            pytest.fail("Expected ZeroDivisionError")

        console = _make_console(width=tb_width)
        console.print(rich_tb)
        rendered_lines = console.export_text(styles=False).splitlines()

        source_line_1 = next(line for line in rendered_lines if "x = 1 + 2" in line)
        source_line_2 = next(line for line in rendered_lines if "y = 1 / 0" in line)

        assert "—" not in source_line_1
        assert "…" not in source_line_2
        assert "  1 x = 1 + 2  # 中文 " in source_line_1
        assert "❱ 2 y = 1 / 0  # 中文 " in source_line_2
        assert cell_len(source_line_1) == tb_width
        assert cell_len(source_line_2) == tb_width
    finally:
        linecache.cache.pop(path_str, None)


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_syntax_no_word_wrap_cjk_pairs_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch,
    unicode_version: str,
) -> None:
    """Syntax(word_wrap=False) CJK pair cropping matches line_numbers=False across all 21 Unicode versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    for pair in ("——", "……"):
        code = f"中文{pair}测试"
        for theme, expected in (("monokai", "中文 "), ("ansi_dark", "中文")):
            simple_console = _make_console(width=30)
            simple_console.print(
                Syntax(code, "text", theme=theme, line_numbers=False, code_width=5)
            )
            simple_line = simple_console.export_text(styles=False).splitlines()[0]
            assert simple_line == expected

            for line_numbers, line_range in ((True, None), (False, (1, 1))):
                gutter = "  1 " if line_numbers else ""
                console = _make_console(width=30)
                console.print(
                    Syntax(
                        code,
                        "text",
                        theme=theme,
                        line_numbers=line_numbers,
                        line_range=line_range,
                        code_width=5,
                    )
                )
                rendered_line = console.export_text(styles=False).splitlines()[0]
                assert rendered_line == f"{gutter}{expected}"
                assert pair[0] not in rendered_line
                assert rendered_line[len(gutter) :] == simple_line
