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
from rich.console import Console, OverflowMethod
from rich.text import Text
from rich.theme import Theme
from rich.traceback import (
    Frame,
    PathHighlighter,
    Stack,
    Trace,
    Traceback,
    _SyntaxError,
)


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


# ---------------------------------------------------------------------------
# Bug 3: Traceback locals_* plumbing (__init__, ExceptionGroup, locals_overflow)
# ---------------------------------------------------------------------------


def _render_traceback_text(tb: Traceback, *, width: int = 100) -> str:
    """Render a Traceback to plain text via a deterministic Console."""
    console = _make_console(width=width)
    console.print(tb)
    return console.export_text(styles=False)


def _extract_last_locals_panel_text(rendered: str) -> str:
    """Extract the innermost (last) rendered locals sub-panel from traceback output."""
    lines = rendered.splitlines()
    panels: list[str] = []
    index = 0
    while index < len(lines):
        if "locals" in lines[index] and "╭" in lines[index]:
            panel_lines: list[str] = []
            while index < len(lines):
                panel_lines.append(lines[index])
                if "╰" in lines[index]:
                    break
                index += 1
            panels.append("\n".join(panel_lines))
        index += 1
    assert panels, f"locals panel not found in:\n{rendered}"
    return panels[-1]


def test_traceback_init_forwards_locals_limits_and_hide_sunder_with_chinese_vars() -> (
    None
):
    """Traceback(trace=None) forwards max_length/max_string/max_depth/hide_sunder."""

    def _raise_chinese_locals() -> None:
        中文消息 = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉"
        项目列表 = [f"甲{i}" for i in range(6)]
        嵌套配置 = {"外层": {"中层": {"内层": "深层中文值"}}}
        _内部状态 = "隐藏单下划线值"
        __双下划线__ = "隐藏双下值"
        raise RuntimeError(
            f"中文异常:{len(中文消息) + len(项目列表) + len(嵌套配置) + len(_内部状态) + len(__双下划线__)}"
        )

    try:
        _raise_chinese_locals()
    except RuntimeError:
        exc_type, exc_value, exc_tb = sys.exc_info()
        assert exc_type is not None and exc_value is not None
        tb, ref_tb = (
            Traceback(
                show_locals=True,
                locals_max_length=2,
                locals_max_string=6,
                locals_max_depth=1,
                locals_hide_dunder=True,
                locals_hide_sunder=True,
            ),
            Traceback.from_exception(
                exc_type,
                exc_value,
                exc_tb,
                show_locals=True,
                locals_max_length=2,
                locals_max_string=6,
                locals_max_depth=1,
                locals_hide_dunder=True,
                locals_hide_sunder=True,
            ),
        )
    else:
        pytest.fail("Expected RuntimeError")

    frame = tb.trace.stacks[0].frames[-1]
    ref_frame = ref_tb.trace.stacks[0].frames[-1]
    assert frame.locals is not None and ref_frame.locals is not None
    assert set(frame.locals) == set(ref_frame.locals)
    assert "_内部状态" not in frame.locals
    assert "__双下划线__" not in frame.locals
    assert (
        frame.locals["中文消息"].value_repr == ref_frame.locals["中文消息"].value_repr
    )
    assert "+14" in frame.locals["中文消息"].value_repr

    locals_panel = _extract_last_locals_panel_text(
        _render_traceback_text(tb, width=100)
    )
    assert "甲乙丙丁戊己" in locals_panel
    assert "+14" in locals_panel
    assert "子丑寅卯" not in locals_panel
    assert "甲0" in locals_panel
    assert "甲1" in locals_panel
    assert "... +4" in locals_panel
    assert "甲5" not in locals_panel
    assert "外层" in locals_panel
    assert "{...}" in locals_panel
    assert "深层中文值" not in locals_panel
    assert "_内部状态" not in locals_panel
    assert "隐藏单下划线值" not in locals_panel
    assert "__双下划线__" not in locals_panel


def test_traceback_init_forwards_hide_dunder_false_and_expanded_locals_limits() -> None:
    """Traceback(trace=None) forwards locals_hide_dunder=False and limits > defaults."""
    full_chinese = "中文内容测试数据" * 13  # 104 chars > LOCALS_MAX_STRING (80)

    def _raise_large_locals() -> None:
        长中文串 = full_chinese
        长列表 = [f"项{i}" for i in range(12)]
        _内部状态 = "保留单下划线值"
        __双下划线__ = "可见双下划线值"
        raise RuntimeError(
            f"扩容测试:{len(长中文串) + len(长列表) + len(_内部状态) + len(__双下划线__)}"
        )

    try:
        _raise_large_locals()
    except RuntimeError:
        tb = Traceback(
            show_locals=True,
            locals_max_length=12,
            locals_max_string=120,
            locals_max_depth=None,
            locals_hide_dunder=False,
            locals_hide_sunder=False,
        )
    else:
        pytest.fail("Expected RuntimeError")

    frame = tb.trace.stacks[0].frames[-1]
    assert frame.locals is not None
    assert "_内部状态" in frame.locals
    assert "__双下划线__" in frame.locals
    assert frame.locals["长中文串"].value_repr == repr(full_chinese)

    locals_panel = _extract_last_locals_panel_text(
        _render_traceback_text(tb, width=120)
    )
    assert "项11" in locals_panel
    assert "... +" not in locals_panel
    assert "_内部状态" in locals_panel
    assert "保留单下划线值" in locals_panel
    assert "__双下划线__" in locals_panel
    assert "可见双下划线值" in locals_panel


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="ExceptionGroup / BaseExceptionGroup requires Python 3.11+",
)
@pytest.mark.parametrize(
    "use_base_group", [False, True], ids=["ExceptionGroup", "BaseExceptionGroup"]
)
def test_exception_group_extract_forwards_locals_max_string_and_max_depth(
    use_base_group: bool,
) -> None:
    """Traceback.extract() forwards locals_max_string and locals_max_depth into sub-exceptions."""

    def _capture_leaf(tag: str) -> BaseException:
        子长文本 = "子异常中文测试甲乙丙丁戊己庚辛壬癸子丑寅卯"
        子嵌套字典 = {"第一层": {"第二层": {"第三层": f"子深层中文值_{tag}"}}}
        子列表 = [f"子{i}" for i in range(5)]
        _内部状态 = "子单下"
        __双下划线__ = "子双下"
        try:
            if use_base_group:
                raise KeyboardInterrupt(
                    f"基础子异常_{tag}:{len(子长文本) + len(子嵌套字典) + len(子列表) + len(_内部状态) + len(__双下划线__)}"
                )
            raise ValueError(
                f"普通子异常_{tag}:{len(子长文本) + len(子嵌套字典) + len(子列表) + len(_内部状态) + len(__双下划线__)}"
            )
        except BaseException as exc:
            return exc

    leaf_direct = _capture_leaf("直属")
    leaf_nested = _capture_leaf("嵌套")
    if use_base_group:
        nested_group: BaseException = BaseExceptionGroup("内层组", [leaf_nested])
        outer_group: BaseException = BaseExceptionGroup(
            "外层组", [leaf_direct, nested_group]
        )
    else:
        assert isinstance(leaf_direct, Exception)
        assert isinstance(leaf_nested, Exception)
        nested_group = ExceptionGroup("内层组", [leaf_nested])
        outer_group = ExceptionGroup("外层组", [leaf_direct, nested_group])

    try:
        raise outer_group
    except BaseException:
        exc_type, exc_value, exc_tb = sys.exc_info()
        assert exc_type is not None and exc_value is not None
        extracted, tb = (
            Traceback.extract(
                exc_type,
                exc_value,
                exc_tb,
                show_locals=True,
                locals_max_length=2,
                locals_max_string=6,
                locals_max_depth=1,
                locals_hide_dunder=False,
                locals_hide_sunder=False,
            ),
            Traceback(
                show_locals=True,
                locals_max_length=2,
                locals_max_string=6,
                locals_max_depth=1,
                locals_hide_dunder=False,
                locals_hide_sunder=False,
            ),
        )

    for trace in (extracted, tb.trace):
        direct_sub_frame = trace.stacks[0].exceptions[0].stacks[0].frames[-1]
        nested_sub_frame = (
            trace.stacks[0].exceptions[1].stacks[0].exceptions[0].stacks[0].frames[-1]
        )
        for sub_frame in (direct_sub_frame, nested_sub_frame):
            assert sub_frame.locals is not None
            assert "+15" in sub_frame.locals["子长文本"].value_repr
            assert "子丑寅卯" not in sub_frame.locals["子长文本"].value_repr
            assert "__双下划线__" in sub_frame.locals
            assert "_内部状态" in sub_frame.locals

    rendered = _render_traceback_text(tb, width=100)
    assert "子异常中文测" in rendered
    assert "+15" in rendered
    assert "子丑寅卯" not in rendered
    assert "第一层" in rendered
    assert "{...}" in rendered
    assert "子深层中文值_直属" not in rendered
    assert "子深层中文值_嵌套" not in rendered
    assert "... +3" in rendered
    assert "子4" not in rendered
    assert "__双下划线__" in rendered
    assert "_内部状态" in rendered


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="ExceptionGroup requires Python 3.11+",
)
def test_exception_group_extract_respects_locals_max_string_above_default() -> None:
    """Sub-exceptions in ExceptionGroup honor locals_max_string > default 80."""
    long_chinese = "子异常长文本内容" * 13  # 104 chars > LOCALS_MAX_STRING (80)

    def _capture_long_leaf() -> Exception:
        超长子串 = long_chinese
        try:
            raise ValueError(f"超长子异常:{len(超长子串)}")
        except ValueError as exc:
            return exc

    try:
        raise ExceptionGroup("超长组", [_capture_long_leaf()])
    except ExceptionGroup:
        exc_type, exc_value, exc_tb = sys.exc_info()
        assert exc_type is not None and exc_value is not None
        trace = Traceback.extract(
            exc_type,
            exc_value,
            exc_tb,
            show_locals=True,
            locals_max_string=120,
        )

    sub_frame = trace.stacks[0].exceptions[0].stacks[0].frames[-1]
    assert sub_frame.locals is not None
    assert sub_frame.locals["超长子串"].value_repr == repr(long_chinese)


@pytest.mark.parametrize("overflow", ["fold", "crop", "ellipsis"])
def test_traceback_locals_overflow_modes_with_chinese_value(
    overflow: OverflowMethod,
) -> None:
    """Traceback accepts locals_overflow and applies fold/crop/ellipsis when rendering."""
    tail_marker = "ENDMARK"
    long_value = "中文" + "A" * 32 + tail_marker

    def _raise_overflow() -> None:
        长变量 = long_value
        raise RuntimeError(f"溢出测试:{len(长变量)}")

    try:
        _raise_overflow()
    except RuntimeError:
        exc_type, exc_value, exc_tb = sys.exc_info()
        assert exc_type is not None and exc_value is not None
        tb_init, tb_from = (
            Traceback(
                show_locals=True,
                locals_overflow=overflow,
                width=44,
                code_width=36,
            ),
            Traceback.from_exception(
                exc_type,
                exc_value,
                exc_tb,
                show_locals=True,
                locals_overflow=overflow,
                width=44,
                code_width=36,
            ),
        )
    else:
        pytest.fail("Expected RuntimeError")

    assert tb_init.locals_overflow == overflow
    assert tb_from.locals_overflow == overflow

    rendered_init = _render_traceback_text(tb_init, width=44)
    rendered_from = _render_traceback_text(tb_from, width=44)
    assert rendered_init == rendered_from

    locals_panel = _extract_last_locals_panel_text(rendered_init)
    compact_panel = "".join(ch for ch in locals_panel if ch not in "│╭╮╰╯─ \n")
    assert "长变量" in compact_panel
    if overflow == "fold":
        assert f"'{long_value}'" in compact_panel
        assert "…" not in locals_panel
    elif overflow == "crop":
        assert tail_marker not in compact_panel
        assert "…" not in locals_panel
    else:
        assert overflow == "ellipsis"
        assert tail_marker not in compact_panel
        assert "…" in locals_panel


def test_traceback_locals_overlow_legacy_compatibility() -> None:
    """Legacy typo keyword locals_overlow remains supported with locals_overflow taking precedence."""
    tail_marker = "ENDMARK"
    long_value = "中文" + "A" * 32 + tail_marker

    def _raise_legacy() -> None:
        长变量 = long_value
        raise RuntimeError(f"兼容测试:{len(长变量)}")

    try:
        _raise_legacy()
    except RuntimeError:
        tb_default = Traceback(show_locals=True)
        tb_legacy = Traceback(
            show_locals=True,
            locals_overlow="ellipsis",
            width=44,
            code_width=36,
        )
        tb_precedence = Traceback(
            show_locals=True,
            locals_overflow="crop",
            locals_overlow="ellipsis",
            width=44,
            code_width=36,
        )
    else:
        pytest.fail("Expected RuntimeError")

    assert tb_default.locals_overflow is None
    assert tb_legacy.locals_overflow == "ellipsis"
    assert tb_precedence.locals_overflow == "crop"

    legacy_panel = _extract_last_locals_panel_text(
        _render_traceback_text(tb_legacy, width=44)
    )
    assert "…" in legacy_panel
    assert tail_marker not in legacy_panel

    precedence_panel = _extract_last_locals_panel_text(
        _render_traceback_text(tb_precedence, width=44)
    )
    assert "…" not in precedence_panel
    assert tail_marker not in precedence_panel


# ---------------------------------------------------------------------------
# Bug 4: PathHighlighter Windows backslash, mixed-slash, and emoji paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path,expected_dim,expected_bold",
    [
        (r"D:\项目\测试.py", "D:\\项目\\", "测试.py"),
        (r"D:/项目\测试.py", "D:/项目\\", "测试.py"),
        (r"D:\项目/测试.py", "D:\\项目/", "测试.py"),
        ("D:\\项目\\1️⃣_测试.py", "D:\\项目\\", "1️⃣_测试.py"),
        (
            "D:\\项目\\👨\u200d👩\u200d👧\u200d👦_测试.py",
            "D:\\项目\\",
            "👨\u200d👩\u200d👧\u200d👦_测试.py",
        ),
        (r"\\server\共享目录\测试.py", "\\\\server\\共享目录\\", "测试.py"),
        ("/home/用户/项目/测试.py", "/home/用户/项目/", "测试.py"),
    ],
    ids=[
        "windows_backslash_chinese",
        "mixed_posix_then_backslash",
        "mixed_backslash_then_posix",
        "windows_keycap_emoji_filename",
        "windows_zwj_emoji_filename",
        "windows_unc_chinese",
        "posix_chinese_parity",
    ],
)
def test_path_highlighter_windows_mixed_emoji_and_posix(
    path: str,
    expected_dim: str,
    expected_bold: str,
) -> None:
    """PathHighlighter dims directory prefix and bolds basename for Windows, mixed, and POSIX paths."""
    highlighter = PathHighlighter()
    highlighted = highlighter(Text(path, style="pygments.string"))

    dim_bold_spans = [
        (highlighted.plain[span.start : span.end], span.style)
        for span in highlighted._spans
        if span.style in ("dim", "bold")
    ]
    assert dim_bold_spans == [(expected_dim, "dim"), (expected_bold, "bold")]


@pytest.mark.parametrize("path", ["测试.py", "1️⃣_测试.py", "D:\\", "/"])
def test_path_highlighter_no_basename_produces_no_spans(path: str) -> None:
    """Bare filenames without separators and trailing-separator paths get no dim/bold spans."""
    highlighter = PathHighlighter()
    highlighted = highlighter(path)
    assert highlighted._spans == []


@pytest.mark.parametrize(
    "filename,expected_dir,expected_name",
    [
        (r"D:\项目\测试.py", "D:\\项目\\", "测试.py"),
        (r"D:/项目\测试.py", "D:/项目\\", "测试.py"),
        ("D:\\项目\\1️⃣_测试.py", "D:\\项目\\", "1️⃣_测试.py"),
        ("/home/用户/项目/测试.py", "/home/用户/项目/", "测试.py"),
    ],
    ids=[
        "windows_backslash",
        "mixed_slash",
        "windows_emoji",
        "posix_parity",
    ],
)
def test_render_stack_and_syntax_error_highlight_windows_and_mixed_paths(
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    expected_dir: str,
    expected_name: str,
) -> None:
    """Both _render_stack and _render_syntax_error highlight Windows, mixed, emoji, and POSIX paths."""
    monkeypatch.setattr("rich.traceback.os.path.exists", lambda _path: True)

    syntax_error = _SyntaxError(
        offset=7,
        filename=filename,
        line='print("你好"，1)',
        lineno=12,
        msg="invalid syntax",
    )
    stack = Stack(
        exc_type="SyntaxError",
        exc_value="invalid syntax",
        syntax_error=syntax_error,
        frames=[Frame(filename=filename, lineno=12, name="运行测试")],
    )
    tb = Traceback(Trace(stacks=[stack]))

    stack_group = tb._render_stack(stack)
    stack_header = stack_group.renderables[0]
    assert isinstance(stack_header, Text)
    stack_dim_bold = [
        (stack_header.plain[span.start : span.end], span.style)
        for span in stack_header._spans
        if span.style in ("dim", "bold")
    ]
    assert stack_dim_bold == [(expected_dir, "dim"), (expected_name, "bold")]

    syntax_group = tb._render_syntax_error(syntax_error)
    syntax_header = syntax_group.renderables[0]
    assert isinstance(syntax_header, Text)
    syntax_dim_bold = [
        (syntax_header.plain[span.start : span.end], span.style)
        for span in syntax_header._spans
        if span.style in ("dim", "bold")
    ]
    assert syntax_dim_bold == [
        (f" {expected_dir}", "dim"),
        (f"{expected_name}:12", "bold"),
    ]


def test_render_real_chinese_emoji_script_path_highlights_basename_cleanly(
    tmp_path: Path,
) -> None:
    """End-to-end Traceback rendering highlights a real Chinese/emoji file path without mid-grapheme splits."""
    script_dir = tmp_path / "中文目录"
    script_dir.mkdir()
    basename = "1️⃣_测试.py"
    script_path = script_dir / basename
    path_str = str(script_path)
    expected_dir = path_str[: -len(basename)]

    # 1) Runtime exception frame path in _render_stack
    runtime_source = "def 运行():\n    return 1 / 0\n运行()\n"
    script_path.write_text(runtime_source, encoding="utf-8")
    linecache.cache.pop(path_str, None)
    try:
        code_obj = compile(runtime_source, path_str, "exec")
        try:
            exec(code_obj, {})
        except ZeroDivisionError as exc:
            exc_tb = exc.__traceback__
            assert exc_tb is not None
            inner_tb = exc_tb.tb_next if exc_tb.tb_next is not None else exc_tb
            tb = Traceback.from_exception(type(exc), exc, inner_tb, width=140)
        else:
            pytest.fail("Expected ZeroDivisionError")

        stack_header = tb._render_stack(tb.trace.stacks[0]).renderables[0]
        assert isinstance(stack_header, Text)
        assert [
            (stack_header.plain[span.start : span.end], span.style)
            for span in stack_header._spans
            if span.style in ("dim", "bold")
        ] == [(expected_dir, "dim"), (basename, "bold")]

        console = _make_console(width=140, color_system="truecolor")
        bold_segments = [
            segment.text
            for segment in console.render(tb)
            if segment.style is not None and segment.style.bold
        ]
        assert any(basename in seg for seg in bold_segments)
    finally:
        linecache.cache.pop(path_str, None)

    # 2) SyntaxError path header in _render_syntax_error
    syntax_source = 'print("你好"，1)\n'
    script_path.write_text(syntax_source, encoding="utf-8")
    try:
        compile(syntax_source, path_str, "exec")
    except SyntaxError as exc:
        syntax_tb = Traceback.from_exception(
            type(exc), exc, exc.__traceback__, width=140
        )
    else:
        pytest.fail("Expected SyntaxError")

    syntax_err = syntax_tb.trace.stacks[0].syntax_error
    assert syntax_err is not None
    syntax_header = syntax_tb._render_syntax_error(syntax_err).renderables[0]
    assert isinstance(syntax_header, Text)
    assert [
        (syntax_header.plain[span.start : span.end], span.style)
        for span in syntax_header._spans
        if span.style in ("dim", "bold")
    ] == [(f" {expected_dir}", "dim"), (f"{basename}:1", "bold")]


# ---------------------------------------------------------------------------
# Bug 5: Python 3.11+ Chained Exception __notes__ isolation in Traceback.extract
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="Exception.add_note() requires Python 3.11+",
)
@pytest.mark.parametrize(
    "explicit_cause,expected_banner",
    [
        (True, "The above exception was the direct cause of the following exception:"),
        (False, "During handling of the above exception, another exception occurred:"),
    ],
    ids=["explicit_cause", "implicit_context"],
)
def test_chained_exception_notes_distinct_inner_and_outer(
    explicit_cause: bool,
    expected_banner: str,
) -> None:
    """Each exception in a __cause__ or __context__ chain keeps its own __notes__."""
    inner_note = "内层数据库超时备注 🔥"
    outer_note = "外层接口包装备注 ✅"

    try:
        try:
            inner = ValueError("内层参数错误")
            inner.add_note(inner_note)
            raise inner
        except ValueError as err:
            outer = RuntimeError("外层调用失败")
            outer.add_note(outer_note)
            if explicit_cause:
                raise outer from err
            raise outer
    except RuntimeError:
        tb = Traceback(width=100)
    else:
        pytest.fail("Expected RuntimeError")

    assert len(tb.trace.stacks) == 2
    outer_stack, inner_stack = tb.trace.stacks
    assert outer_stack.exc_type == "RuntimeError"
    assert outer_stack.notes == [outer_note]
    assert inner_stack.exc_type == "ValueError"
    assert inner_stack.notes == [inner_note]

    rendered = _render_traceback_text(tb, width=100)
    assert rendered.count("[NOTE]") == 2
    assert rendered.count(f"[NOTE] {inner_note}") == 1
    assert rendered.count(f"[NOTE] {outer_note}") == 1
    assert (
        rendered.index(f"[NOTE] {inner_note}")
        < rendered.index(expected_banner)
        < rendered.index(f"[NOTE] {outer_note}")
    )


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="Exception.add_note() requires Python 3.11+",
)
@pytest.mark.parametrize("explicit_cause", [True, False], ids=["cause", "context"])
def test_chained_exception_notes_inner_only_and_outer_only(
    explicit_cause: bool,
) -> None:
    """Inner-only notes are preserved and outer-only notes do not leak onto inner exceptions."""
    # Case 1: Inner has notes, outer has none
    inner_only_note = "仅内层有中文备注 1️⃣"
    try:
        try:
            inner = KeyError("缺失键")
            inner.add_note(inner_only_note)
            raise inner
        except KeyError as err:
            if explicit_cause:
                raise RuntimeError("外层无备注") from err
            raise RuntimeError("外层无备注")
    except RuntimeError:
        tb_inner_only = Traceback(width=100)
    else:
        pytest.fail("Expected RuntimeError")

    assert tb_inner_only.trace.stacks[0].notes == []
    assert tb_inner_only.trace.stacks[1].notes == [inner_only_note]
    rendered_inner_only = _render_traceback_text(tb_inner_only, width=100)
    assert rendered_inner_only.count("[NOTE]") == 1
    assert rendered_inner_only.count(f"[NOTE] {inner_only_note}") == 1

    # Case 2: Outer has notes, inner has none
    outer_only_note = "仅外层有中文备注 🚀"
    try:
        try:
            raise ZeroDivisionError("内层无备注")
        except ZeroDivisionError as err:
            outer = RuntimeError("外层有备注")
            outer.add_note(outer_only_note)
            if explicit_cause:
                raise outer from err
            raise outer
    except RuntimeError:
        tb_outer_only = Traceback(width=100)
    else:
        pytest.fail("Expected RuntimeError")

    assert tb_outer_only.trace.stacks[0].notes == [outer_only_note]
    assert tb_outer_only.trace.stacks[1].notes == []
    rendered_outer_only = _render_traceback_text(tb_outer_only, width=100)
    assert rendered_outer_only.count("[NOTE]") == 1
    assert rendered_outer_only.count(f"[NOTE] {outer_only_note}") == 1


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="Exception.add_note() requires Python 3.11+",
)
def test_chained_syntax_error_and_three_level_chain_notes_isolated() -> None:
    """Chained SyntaxError and multi-hop chains keep per-exception notes isolated."""
    syntax_note = "内层语法错误备注：中文全角逗号"
    middle_note = "中层上下文备注 ⚠️"
    outer_note = "外层最终备注 🎯"

    try:
        try:
            try:
                compile('print("你好"，1)', "<string>", "exec")
            except SyntaxError as syntax_exc:
                syntax_exc.add_note(syntax_note)
                raise
        except SyntaxError:
            middle_exc = KeyError("中层异常")
            middle_exc.add_note(middle_note)
            raise middle_exc
    except KeyError as mid_err:
        try:
            outer_exc = RuntimeError("外层异常")
            outer_exc.add_note(outer_note)
            raise outer_exc from mid_err
        except RuntimeError:
            tb = Traceback(width=100)
    else:
        pytest.fail("Expected RuntimeError")

    assert len(tb.trace.stacks) == 3
    outer_stack, middle_stack, syntax_stack = tb.trace.stacks
    assert outer_stack.notes == [outer_note]
    assert middle_stack.notes == [middle_note]
    assert syntax_stack.notes == [syntax_note]
    assert syntax_stack.syntax_error is not None
    assert syntax_stack.syntax_error.notes == [syntax_note]

    rendered = _render_traceback_text(tb, width=100)
    assert rendered.count("[NOTE]") == 3
    assert rendered.count(f"[NOTE] {syntax_note}") == 1
    assert rendered.count(f"[NOTE] {middle_note}") == 1
    assert rendered.count(f"[NOTE] {outer_note}") == 1
    assert (
        rendered.index(f"[NOTE] {syntax_note}")
        < rendered.index(f"[NOTE] {middle_note}")
        < rendered.index(f"[NOTE] {outer_note}")
    )


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="ExceptionGroup and Exception.add_note() require Python 3.11+",
)
def test_exception_group_nested_sub_exceptions_keep_own_notes() -> None:
    """ExceptionGroup and nested sub-exceptions each retain their own __notes__."""
    outer_group_note = "外层异常组备注 📦"
    nested_group_note = "内层异常组备注 📂"
    leaf_a_note = "子异常甲备注 1️⃣"
    leaf_b_note = "子异常乙备注 2️⃣"

    leaf_a = ValueError("子异常甲")
    leaf_a.add_note(leaf_a_note)
    leaf_b = KeyError("子异常乙")
    leaf_b.add_note(leaf_b_note)
    leaf_no_note = RuntimeError("无备注子异常")

    nested_group = ExceptionGroup("内层组", [leaf_b, leaf_no_note])
    nested_group.add_note(nested_group_note)
    outer_group = ExceptionGroup("外层组", [leaf_a, nested_group])
    outer_group.add_note(outer_group_note)

    try:
        raise outer_group
    except ExceptionGroup:
        tb = Traceback(width=100)
    else:
        pytest.fail("Expected ExceptionGroup")

    outer_stack = tb.trace.stacks[0]
    assert outer_stack.notes == [outer_group_note]
    leaf_a_stack = outer_stack.exceptions[0].stacks[0]
    nested_stack = outer_stack.exceptions[1].stacks[0]
    leaf_b_stack = nested_stack.exceptions[0].stacks[0]
    leaf_no_note_stack = nested_stack.exceptions[1].stacks[0]

    assert leaf_a_stack.notes == [leaf_a_note]
    assert nested_stack.notes == [nested_group_note]
    assert leaf_b_stack.notes == [leaf_b_note]
    assert leaf_no_note_stack.notes == []

    rendered = _render_traceback_text(tb, width=100)
    assert rendered.count("[NOTE]") == 4
    for note in (outer_group_note, nested_group_note, leaf_a_note, leaf_b_note):
        assert rendered.count(f"[NOTE] {note}") == 1
