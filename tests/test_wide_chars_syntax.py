"""Regression tests for Syntax and Markdown CodeBlock wrapping/cropping inside Tables."""

from __future__ import annotations

import io

import pytest

from rich import box
from rich.cells import cell_len
from rich.console import Console
from rich.markdown import Markdown
from rich.measure import Measurement
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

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

    # 4. Explicit code_width=20 still overrides measured line width (code_width + 1 = 21)
    syn_fixed = Syntax("中\tx", "python", tab_size=4, code_width=20)
    assert syn_fixed.__rich_measure__(console, console.options) == Measurement(0, 21)
