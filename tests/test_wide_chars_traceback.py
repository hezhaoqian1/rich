"""Regression tests for wide CJK/emoji/tab handling in rich.traceback."""

from __future__ import annotations

import io
import linecache
import sys
from pathlib import Path
from typing import Literal

import pytest

from rich._unicode_data._versions import VERSIONS
from rich.cells import cell_len
from rich.console import Console
from rich.text import Text
from rich.theme import Theme
from rich.traceback import Frame, Stack, Trace, Traceback, _SyntaxError


def _make_console(
    *,
    width: int = 100,
    tab_size: int = 8,
    color_system: (
        Literal["auto", "standard", "256", "truecolor", "windows"] | None
    ) = None,
    theme: Theme | None = None,
) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=80,
        tab_size=tab_size,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system=color_system,
        theme=theme,
        _environ={},
    )


def _extract_error_range_lines(
    source: str,
    tmp_path: Path,
    filename: str = "sample.py",
) -> list[str]:
    """Execute source from a real UTF-8 file and return per-line error_range texts."""
    script_path = tmp_path / filename
    script_path.write_text(source, encoding="utf-8")
    path_str = str(script_path)
    linecache.cache.pop(path_str, None)

    try:
        code_obj = compile(source, path_str, "exec")
        try:
            exec(code_obj, {})
        except Exception as exc:
            exc_tb = exc.__traceback__
            assert exc_tb is not None
            # Skip this helper's exec() frame so only the temp script frames render.
            inner_tb = exc_tb.tb_next if exc_tb.tb_next is not None else exc_tb
            rich_tb = Traceback.from_exception(
                type(exc),
                exc,
                inner_tb,
                width=120,
                code_width=108,
            )
        else:
            pytest.fail("Expected source snippet to raise an exception")

        console = _make_console(
            width=120,
            color_system="truecolor",
            theme=Theme({"traceback.error_range": "overline strike"}),
        )
        highlighted_lines: list[str] = []
        current_line_parts: list[str] = []
        for segment in console.render(rich_tb):
            text = segment.text
            style = segment.style
            is_error_range = bool(style is not None and style.overline and style.strike)
            if "\n" in text:
                chunks = text.split("\n")
                for idx, chunk in enumerate(chunks):
                    if is_error_range and chunk:
                        current_line_parts.append(chunk)
                    if idx < len(chunks) - 1:
                        if current_line_parts:
                            highlighted_lines.append("".join(current_line_parts))
                            current_line_parts = []
            elif is_error_range and text:
                current_line_parts.append(text)
        if current_line_parts:
            highlighted_lines.append("".join(current_line_parts))
        return highlighted_lines
    finally:
        linecache.cache.pop(path_str, None)


def _extract_syntax_error_lines(
    rich_tb: Traceback,
    *,
    tab_size: int = 8,
    width: int = 100,
) -> tuple[str, str]:
    """Render a SyntaxError Traceback and return (code_line, caret_line) inner text."""
    console = _make_console(width=width, tab_size=tab_size)
    console.print(rich_tb)
    rendered_lines = console.export_text(styles=False).splitlines()
    for index, line in enumerate(rendered_lines):
        if "▲" in line:
            assert index > 0
            code_line = rendered_lines[index - 1]
            assert code_line.startswith("│ ") and code_line.endswith(" │")
            assert line.startswith("│ ") and line.endswith(" │")
            return code_line[2:-2].rstrip(" "), line[2:-2].rstrip(" ")
    pytest.fail("Caret '▲' not found in rendered SyntaxError traceback")


def _compile_syntax_error_traceback(source: str) -> Traceback:
    try:
        compile(source, "<string>", "exec")
    except SyntaxError as exc:
        return Traceback.from_exception(type(exc), exc, exc.__traceback__)
    pytest.fail(f"Expected SyntaxError for {source!r}")


# ---------------------------------------------------------------------------
# Bug 1: Python 3.11+ co_positions() UTF-8 byte offsets -> Syntax.stylize_range
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="PEP 657 co_positions() requires Python 3.11+",
)
@pytest.mark.parametrize(
    "source,expected_highlighted",
    [
        (
            'print("前缀中文", 1 / 0, "后缀")\n',
            ["1 / 0"],
        ),
        (
            '结果 = "中文🚀👨\u200d👩\u200d👧\u200d👦" + 1\n',
            ['"中文🚀👨\u200d👩\u200d👧\u200d👦" + 1'],
        ),
        (
            '标题 = "你好世界测试" + str(1 / 0)\n',
            ["1 / 0"],
        ),
        (
            'if True:\n\tprint("前缀中文", 1 / 0)\n',
            ["1 / 0"],
        ),
        (
            'if True:\n\tprint("中\t文", 1 / 0)\n',
            ["1 / 0"],
        ),
        (
            "1 / 0\n",
            ["1 / 0"],
        ),
    ],
    ids=[
        "cjk_middle_expr",
        "emoji_zwj_type_error",
        "long_cjk_prefix",
        "tab_indented_cjk",
        "inline_tab_with_cjk",
        "column_zero_ascii",
    ],
)
def test_co_positions_single_line_cjk_emoji_and_tabs(
    tmp_path: Path,
    source: str,
    expected_highlighted: list[str],
) -> None:
    """UTF-8 byte offsets from co_positions() highlight the exact failing expression."""
    highlighted = _extract_error_range_lines(source, tmp_path)
    assert highlighted == expected_highlighted


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="PEP 657 co_positions() requires Python 3.11+",
)
def test_co_positions_multiline_cjk_and_tab_span(tmp_path: Path) -> None:
    """Multi-line error spans with CJK prefixes and tab indentation highlight cleanly."""
    source = '结果 = ("前缀中文" +\n\t"中间中文" +\n\t"后缀中文" + 1)\n'
    highlighted = _extract_error_range_lines(source, tmp_path, filename="multiline.py")
    assert highlighted == [
        '"前缀中文" +',
        '"中间中文" +',
        '"后缀中文" + 1',
    ]


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="PEP 657 co_positions() requires Python 3.11+",
)
def test_co_positions_defensive_out_of_range_and_negative_offsets(
    tmp_path: Path,
) -> None:
    """Out-of-range lines and negative/oversized byte offsets never crash rendering."""
    script_path = tmp_path / "defensive.py"
    script_path.write_text('print("前缀中文", 1 / 0)\n', encoding="utf-8")
    path_str = str(script_path)
    linecache.cache.pop(path_str, None)

    try:
        for last_instruction in (
            ((0, 0), (0, 5)),
            ((99, 0), (99, 5)),
            ((1, -5), (1, 999)),
        ):
            trace = Trace(
                stacks=[
                    Stack(
                        exc_type="ZeroDivisionError",
                        exc_value="division by zero",
                        frames=[
                            Frame(
                                filename=path_str,
                                lineno=1,
                                name="<module>",
                                last_instruction=last_instruction,
                            )
                        ],
                    )
                ]
            )
            console = _make_console(width=100, color_system="truecolor")
            console.print(Traceback(trace))
            assert "ZeroDivisionError" in console.export_text(styles=False)
    finally:
        linecache.cache.pop(path_str, None)


# ---------------------------------------------------------------------------
# Bug 2: SyntaxError caret ▲ aligned using terminal cell width (+ tab expansion)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "source,target_substring,expected_caret_col",
    [
        ('print("你好"，1)', "，", 12),
        ('x = "👨\u200d👩\u200d👧\u200d👦" 123', "123", 9),
        ('x = "1️⃣❤\u200d🔥" 123', "123", 11),
        ('print("hello" 1)', '"hello"', 6),
    ],
    ids=[
        "cjk_fullwidth_comma",
        "zwj_family_emoji",
        "keycap_and_heart_on_fire_emoji",
        "pure_ascii_unchanged",
    ],
)
def test_syntax_error_caret_alignment_cjk_emoji_and_ascii(
    source: str,
    target_substring: str,
    expected_caret_col: int,
) -> None:
    """Caret ▲ aligns directly beneath the offending token using terminal cell width."""
    rich_tb = _compile_syntax_error_traceback(source)
    code_line, caret_line = _extract_syntax_error_lines(rich_tb)

    caret_col = caret_line.index("▲")
    target_index = code_line.index(target_substring)
    expected_from_rendered = cell_len(code_line[:target_index])

    assert caret_col == expected_caret_col
    assert caret_col == expected_from_rendered


@pytest.mark.parametrize("tab_size", [0, 4, 8])
@pytest.mark.parametrize(
    "source,target_substring",
    [
        ('if True:\n\tprint("你好"，1)', "，"),
        ('a = "中\t文" 123', "123"),
        ('\tprint("你好"，1)', "print"),
    ],
    ids=[
        "leading_tab_cjk_comma",
        "inline_tab_after_cjk",
        "unexpected_indent_at_tab",
    ],
)
def test_syntax_error_caret_alignment_with_tabs(
    tab_size: int,
    source: str,
    target_substring: str,
) -> None:
    """Tab-indented and inline-tab SyntaxError lines align ▲ with console tab_size."""
    rich_tb = _compile_syntax_error_traceback(source)
    code_line, caret_line = _extract_syntax_error_lines(rich_tb, tab_size=tab_size)

    caret_col = caret_line.index("▲")
    if source.startswith("\t"):
        # IndentationError points at offset 1 (column 0, start of the leading tab).
        assert caret_col == 0
    else:
        target_index = code_line.index(target_substring)
        assert caret_col == cell_len(code_line[:target_index])


@pytest.mark.parametrize(
    "line,offset,expected_caret_col",
    [
        ('print("你好"，1)', 0, 0),
        ('print("你好"，1)', -3, 0),
        ('print("你好"，1)', 999, cell_len('print("你好"，1)')),
        ("", 0, 0),
        ("", 5, 0),
    ],
    ids=[
        "offset_zero",
        "offset_negative",
        "offset_past_end_cjk",
        "empty_line_offset_zero",
        "empty_line_offset_positive",
    ],
)
def test_syntax_error_caret_offset_clamping_edge_cases(
    line: str,
    offset: int,
    expected_caret_col: int,
) -> None:
    """offset <= 0 clamps cleanly to column 0 and offset > len(line) clamps to line width."""
    syntax_error = _SyntaxError(
        offset=offset,
        filename="<string>",
        line=line,
        lineno=1,
        msg="invalid syntax",
    )
    trace = Trace(
        stacks=[
            Stack(
                exc_type="SyntaxError",
                exc_value="invalid syntax",
                syntax_error=syntax_error,
            )
        ]
    )
    tb = Traceback(trace)
    rendered_group = tb._render_syntax_error(syntax_error)
    for renderable in rendered_group.renderables:
        if isinstance(renderable, Text):
            assert all(span.start >= 0 and span.end >= 0 for span in renderable._spans)
    code_line, caret_line = _extract_syntax_error_lines(tb)
    assert code_line == line.rstrip()
    assert caret_line.index("▲") == expected_caret_col


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_syntax_error_caret_alignment_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch,
    unicode_version: str,
) -> None:
    """Caret ▲ aligns with rendered emoji cell width across all 21 Unicode versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    cases = [
        ('x = "👨\u200d👩\u200d👧\u200d👦" 123', "123", 8),
        ('x = "1️⃣❤\u200d🔥" 123', "123", 8),
        ('x = "👩🏽\u200d💻" 123', "123", 8),
        ('if True:\n\tx = "👨\u200d👩\u200d👧\u200d👦" 123', "123", 4),
    ]
    for source, target, tab_size in cases:
        rich_tb = _compile_syntax_error_traceback(source)
        code_line, caret_line = _extract_syntax_error_lines(rich_tb, tab_size=tab_size)
        target_index = code_line.index(target)
        assert caret_line.index("▲") == cell_len(code_line[:target_index])
