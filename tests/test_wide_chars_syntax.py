"""Regression tests for Syntax and Markdown CodeBlock wrapping/cropping inside Tables."""

from __future__ import annotations

import io

import pytest

from rich import box
from rich.cells import cell_len
from rich.console import Console
from rich.markdown import Markdown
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


@pytest.mark.parametrize("width", [24, 30, 40])
def test_syntax_no_word_wrap_in_table_crops_cleanly_without_ellipsis_or_wrapping(
    width: int,
) -> None:
    """Syntax(word_wrap=False, line_numbers=False, indent_guides=False) crops cleanly inside Table."""
    code = (
        'title = "你好 世界 简体中文 表格裁剪测试 代码片段"\n'
        "# 注释：东京节点 状态正常 延迟稳定 🚀"
    )
    console = _make_console(width=width)
    inner_width = width - 4

    table_no_guides = Table(box=box.SQUARE)
    table_no_guides.add_column("Code", width=inner_width)
    table_no_guides.add_row(
        Syntax(
            code,
            "python",
            word_wrap=False,
            line_numbers=False,
            indent_guides=False,
        )
    )
    console.print(table_no_guides)
    lines_no_guides = console.export_text(styles=False).splitlines()

    console_guides = _make_console(width=width)
    table_guides = Table(box=box.SQUARE)
    table_guides.add_column("Code", width=inner_width)
    table_guides.add_row(
        Syntax(
            code,
            "python",
            word_wrap=False,
            line_numbers=False,
            indent_guides=True,
        )
    )
    console_guides.print(table_guides)
    lines_guides = console_guides.export_text(styles=False).splitlines()

    # Exact 2 body lines (no space-wrapping) and zero stray ellipsis
    assert len(lines_no_guides) == 6
    assert "…" not in "\n".join(lines_no_guides[3:-1])
    assert all(cell_len(line) == width for line in lines_no_guides)
    # Matches indent_guides=True crop behavior identically (no leading spaces here)
    assert lines_no_guides == lines_guides

    # Matches standalone Syntax(word_wrap=False) line content at the same inner width
    standalone_console = _make_console(width=inner_width)
    standalone_console.print(
        Syntax(
            code,
            "python",
            word_wrap=False,
            line_numbers=False,
            indent_guides=False,
        )
    )
    standalone_lines = standalone_console.export_text(styles=False).splitlines()
    cell_lines = [line[2:-2] for line in lines_no_guides[3:-1]]
    assert cell_lines == standalone_lines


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
