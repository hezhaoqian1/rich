"""Regression tests for Live and LiveRender with CJK/emoji content and real-terminal edge cases."""

from __future__ import annotations

import io
import re
import sys

import pytest

from rich.cells import cell_len
from rich.console import Console, ConsoleRenderable, RenderHook
from rich.file_proxy import FileProxy
from rich.live import Live
from rich.live_render import LiveRender, VerticalOverflowMethod
from rich.panel import Panel
from rich.table import Table

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\r")


def _make_console(
    *,
    width: int = 60,
    height: int = 10,
    force_terminal: bool = True,
    soft_wrap: bool = False,
) -> Console:
    return Console(
        width=width,
        height=height,
        force_terminal=force_terminal,
        soft_wrap=soft_wrap,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )


def _make_tall_cjk_table(row_count: int = 18) -> Table:
    table = Table(title="中文状态监控表")
    table.add_column("编号")
    table.add_column("节点名称")
    table.add_column("状态")
    for idx in range(1, row_count + 1):
        table.add_row(f"{idx:02d}", f"北京节点第{idx:02d}行", "正常 🚀")
    return table


@pytest.mark.parametrize("overflow_mode", ["ellipsis", "crop"])
def test_live_transient_stop_does_not_expand_overflow_into_scrollback(
    overflow_mode: VerticalOverflowMethod,
) -> None:
    """Exiting a transient Live display must not switch vertical_overflow to 'visible'."""
    height = 10
    console = _make_console(width=60, height=height, force_terminal=True)
    table = _make_tall_cjk_table(row_count=18)

    console.begin_capture()
    with Live(
        table,
        console=console,
        auto_refresh=False,
        transient=True,
        vertical_overflow=overflow_mode,
    ) as live:
        live.refresh()
    output = console.end_capture()

    assert live.vertical_overflow == overflow_mode
    assert live._live_render.vertical_overflow == overflow_mode
    assert live._live_render.last_render_height <= height
    # Lower rows that exceed terminal height must never be flushed into scrollback on stop
    assert "北京节点第15行" not in output
    assert "北京节点第18行" not in output

    # Every rendered frame separated by carriage-return cursor positioning must fit within height
    frames = output.split("\r\x1b[2K")
    for frame in frames:
        visible_lines = [
            line for line in _ANSI_ESCAPE_RE.sub("", frame).splitlines() if line
        ]
        assert len(visible_lines) <= height


def test_live_non_transient_stop_still_expands_to_visible() -> None:
    """Non-transient Live displays must still expand to 'visible' on stop so full content remains."""
    height = 10
    console = _make_console(width=60, height=height, force_terminal=True)
    table = _make_tall_cjk_table(row_count=18)

    console.begin_capture()
    with Live(
        table,
        console=console,
        auto_refresh=False,
        transient=False,
        vertical_overflow="ellipsis",
    ) as live:
        live.refresh()
    output = console.end_capture()

    assert live.vertical_overflow == "visible"
    assert live._live_render.last_render_height > height
    assert "北京节点第15行" in output
    assert "北京节点第18行" in output


def test_live_panel_not_cropped_by_print_json() -> None:
    """console.print_json(soft_wrap=True) inside Live must not leak no_wrap into the live Panel."""
    width = 40
    console = _make_console(width=width, height=20, force_terminal=True)
    long_chinese_msg = (
        "正在同步北京节点分布式数据库快照校验信息并准备切换至上海热备集群完成最终确认"
    )
    panel = Panel(long_chinese_msg, title="同步状态")

    console.begin_capture()
    with Live(panel, console=console, auto_refresh=False):
        console.print_json(data={"状态": "成功"})
    output = console.end_capture()

    # Inspect the live frame rendered immediately after the JSON payload
    marker = '"状态": "成功"'
    assert marker in output
    after_json = output[output.index(marker) :]
    # Slice up to the cursor positioning sequence before stop()'s final refresh
    stop_reset = after_json.find("\r\x1b[2K")
    assert stop_reset != -1
    live_during_json = _ANSI_ESCAPE_RE.sub("", after_json[:stop_reset])
    panel_lines = [
        line
        for line in live_during_json.splitlines()
        if line.startswith(("╭", "│", "╰"))
    ]

    assert len(panel_lines) >= 5  # top border + >=3 wrapped CJK lines + bottom border
    assert all(cell_len(line) == width for line in panel_lines)
    joined_content = "".join(line.strip("│ ") for line in panel_lines[1:-1])
    assert joined_content == long_chinese_msg


def test_live_panel_wraps_properly_on_soft_wrap_console() -> None:
    """Console(soft_wrap=True) must not disable wrapping inside Live displays."""
    width = 40
    console = _make_console(width=width, height=20, force_terminal=True, soft_wrap=True)
    long_chinese_msg = (
        "正在同步北京节点分布式数据库快照校验信息并准备切换至上海热备集群完成最终确认"
    )
    panel = Panel(long_chinese_msg, title="任务进度")

    console.begin_capture()
    with Live(panel, console=console, auto_refresh=False) as live:
        live.refresh()
    output = console.end_capture()

    # Check every rendered panel frame
    frames = [frame for frame in output.split("\r\x1b[2K") if "╭" in frame]
    assert frames
    for frame in frames:
        panel_lines = [
            line
            for line in _ANSI_ESCAPE_RE.sub("", frame).splitlines()
            if line.startswith(("╭", "│", "╰"))
        ]
        assert len(panel_lines) >= 5
        assert all(cell_len(line) == width for line in panel_lines)
        joined_content = "".join(line.strip("│ ") for line in panel_lines[1:-1])
        assert joined_content == long_chinese_msg


def test_live_panel_wraps_properly_on_soft_wrap_file_console() -> None:
    """Non-interactive Console(soft_wrap=True) must also render wrapped final Live output."""
    width = 40
    console = _make_console(
        width=width, height=20, force_terminal=False, soft_wrap=True
    )
    long_chinese_msg = (
        "正在同步北京节点分布式数据库快照校验信息并准备切换至上海热备集群完成最终确认"
    )
    panel = Panel(long_chinese_msg)

    console.begin_capture()
    with Live(panel, console=console, auto_refresh=False):
        pass
    output = console.end_capture()

    panel_lines = [line for line in output.splitlines() if line]
    assert len(panel_lines) >= 5
    assert all(cell_len(line) == width for line in panel_lines)
    joined_content = "".join(line.strip("│ ") for line in panel_lines[1:-1])
    assert joined_content == long_chinese_msg


def test_live_panel_isolated_from_print_width_justify_and_out() -> None:
    """Explicit width/justify on console.print and console.out must not leak into Live."""
    width = 50
    console = _make_console(width=width, height=20, force_terminal=True)
    long_chinese_msg = (
        "正在校验华东区核心存储节点冗余副本并同步元数据至灾备中心完成全量核对"
    )
    panel = Panel(long_chinese_msg)

    console.begin_capture()
    with Live(panel, console=console, auto_refresh=False):
        console.print("x", width=20, justify="right")
        console.out("原始日志输出")
    output = console.end_capture()

    # Frame after console.print("x", width=20, justify="right")
    right_aligned_x = " " * 19 + "x\n"
    assert right_aligned_x in output
    after_print = output[output.index(right_aligned_x) + len(right_aligned_x) :]
    next_reset = after_print.find("\r\x1b[2K")
    assert next_reset != -1
    print_panel_lines = [
        line
        for line in _ANSI_ESCAPE_RE.sub("", after_print[:next_reset]).splitlines()
        if line.startswith(("╭", "│", "╰"))
    ]
    assert len(print_panel_lines) >= 4
    assert all(cell_len(line) == width for line in print_panel_lines)
    assert not print_panel_lines[-2].startswith("│  ")
    assert (
        "".join(line.strip("│ ") for line in print_panel_lines[1:-1])
        == long_chinese_msg
    )

    # Frame after console.out("原始日志输出")
    out_marker = "原始日志输出\n"
    assert out_marker in output
    after_out = output[output.index(out_marker) + len(out_marker) :]
    next_reset = after_out.find("\r\x1b[2K")
    assert next_reset != -1
    out_panel_lines = [
        line
        for line in _ANSI_ESCAPE_RE.sub("", after_out[:next_reset]).splitlines()
        if line.startswith(("╭", "│", "╰"))
    ]
    assert len(out_panel_lines) >= 4
    assert all(cell_len(line) == width for line in out_panel_lines)
    assert (
        "".join(line.strip("│ ") for line in out_panel_lines[1:-1]) == long_chinese_msg
    )


def test_live_render_ellipsis_respects_panel_width() -> None:
    """LiveRender vertical_overflow='ellipsis' inside a narrow Panel must center '...' in inner width."""
    console = _make_console(width=80, height=6, force_terminal=False)
    tall_chinese_text = "\n".join(
        f"中文进度条记录第{idx:02d}行🚀" for idx in range(1, 13)
    )
    live_render = LiveRender(tall_chinese_text, vertical_overflow="ellipsis")
    panel = Panel(live_render, width=30)

    console.begin_capture()
    console.print(panel)
    output = console.end_capture()

    lines = [line for line in output.splitlines() if line]
    assert all(cell_len(line) == 30 for line in lines)
    assert live_render._shape is not None
    assert live_render._shape[0] <= 30
    assert live_render._shape == (26, 6)

    # Last content row inside the Panel (before bottom border) holds the centered ellipsis.
    # Panel width=30 -> 2 border cols + 2 padding cols => 26-cell inner width: 11 spaces + "..." + 12 spaces.
    ellipsis_row = lines[-2]
    assert "..." in ellipsis_row
    assert ellipsis_row == f"│ {' ' * 11}...{' ' * 12} │"


def test_live_render_ellipsis_respects_console_print_width() -> None:
    """console.print(LiveRender(..., vertical_overflow='ellipsis'), width=30) must center '...' in 30 cells."""
    console = _make_console(width=80, height=6, force_terminal=False)
    tall_chinese_text = "\n".join(
        f"中文进度条记录第{idx:02d}行🚀" for idx in range(1, 13)
    )
    live_render = LiveRender(tall_chinese_text, vertical_overflow="ellipsis")

    console.begin_capture()
    console.print(live_render, width=30)
    output = console.end_capture()

    lines = output.splitlines()
    assert len(lines) == 6
    assert live_render._shape is not None
    assert live_render._shape[0] <= 30
    assert live_render._shape == (30, 6)
    # 30-cell width: 13 spaces + "..." + 14 spaces
    assert lines[-1] == f"{' ' * 13}...{' ' * 14}"


def _normalize_osc8_ids(text: str) -> str:
    return re.sub(r"\x1b\]8;id=\d+;", "\x1b]8;id=ID;", text)


def test_file_proxy_flush_brackets_not_parsed_as_markup() -> None:
    """FileProxy.flush() must print literal brackets without Rich markup parsing."""
    flush_buf = io.StringIO()
    flush_console = Console(
        file=flush_buf,
        width=40,
        force_terminal=False,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    flush_proxy = FileProxy(flush_console, flush_buf)
    flush_proxy.write("[/tmp/测试.txt]")
    flush_proxy.flush()
    flush_proxy.write("[bold]中文日志[/bold]")
    flush_proxy.flush()

    write_buf = io.StringIO()
    write_console = Console(
        file=write_buf,
        width=40,
        force_terminal=False,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    write_proxy = FileProxy(write_console, write_buf)
    write_proxy.write("[/tmp/测试.txt]\n[bold]中文日志[/bold]\n")

    assert flush_buf.getvalue() == "[/tmp/测试.txt]\n[bold]中文日志[/bold]\n"
    assert flush_buf.getvalue() == write_buf.getvalue()


def test_file_proxy_flush_decodes_sgr_and_osc8_chinese() -> None:
    """FileProxy.flush() must decode SGR colors and OSC-8 hyperlinks via AnsiDecoder."""
    sgr_line = "\x1b[31m红色中文\x1b[0m"
    osc8_line = "\x1b]8;;https://example.com\x1b\\中文\x1b]8;;\x1b\\"

    # Colorless narrow console: ANSI escapes stripped and visible cell width used for wrapping.
    plain_buf = io.StringIO()
    plain_console = Console(
        file=plain_buf,
        width=10,
        force_terminal=False,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    plain_proxy = FileProxy(plain_console, plain_buf)
    plain_proxy.write(sgr_line)
    plain_proxy.flush()
    plain_proxy.write(osc8_line)
    plain_proxy.flush()
    assert plain_buf.getvalue() == "红色中文\n中文\n"

    # Truecolor narrow console (width=8): 8-cell SGR line & 4-cell OSC-8 line must not wrap.
    color_flush_buf = io.StringIO()
    color_flush_console = Console(
        file=color_flush_buf,
        width=8,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )
    color_flush_proxy = FileProxy(color_flush_console, color_flush_buf)
    color_flush_proxy.write(sgr_line)
    color_flush_proxy.flush()
    color_flush_proxy.write(osc8_line)
    color_flush_proxy.flush()

    color_write_buf = io.StringIO()
    color_write_console = Console(
        file=color_write_buf,
        width=8,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )
    color_write_proxy = FileProxy(color_write_console, color_write_buf)
    color_write_proxy.write(f"{sgr_line}\n{osc8_line}\n")

    assert _normalize_osc8_ids(color_flush_buf.getvalue()) == _normalize_osc8_ids(
        color_write_buf.getvalue()
    )
    rendered_lines = color_flush_buf.getvalue().splitlines()
    assert len(rendered_lines) == 2
    assert rendered_lines[0] == "\x1b[31m红色中文\x1b[0m"
    assert re.fullmatch(
        r"\x1b\]8;id=\d+;https://example\.com\x1b\\中文\x1b\]8;;\x1b\\",
        rendered_lines[1],
    )

    # SGR state opened before flush() must persist into subsequent write() lines.
    state_buf = io.StringIO()
    state_console = Console(
        file=state_buf,
        width=20,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )
    state_proxy = FileProxy(state_console, state_buf)
    state_proxy.write("\x1b[31m红")
    state_proxy.flush()
    state_proxy.write("色\x1b[0m\n")
    assert state_buf.getvalue() == "\x1b[31m红\x1b[0m\n\x1b[31m色\x1b[0m\n"


def test_file_proxy_flush_clears_buffer_when_print_raises() -> None:
    """FileProxy.flush() must clear its buffer before console.print() so errors do not replay stale text."""

    class _FailOnceRenderHook(RenderHook):
        def __init__(self) -> None:
            self.failed = False

        def process_renderables(
            self, renderables: list[ConsoleRenderable]
        ) -> list[ConsoleRenderable]:
            if not self.failed:
                self.failed = True
                raise RuntimeError("transient print failure")
            return renderables

    buf = io.StringIO()
    console = Console(
        file=buf,
        width=40,
        force_terminal=False,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    console.push_render_hook(_FailOnceRenderHook())
    proxy = FileProxy(console, buf)

    proxy.write("待刷新中文内容")
    with pytest.raises(RuntimeError, match="transient print failure"):
        proxy.flush()
    assert buf.getvalue() == ""

    # Subsequent flush must not replay the failed line, nor leak it into later writes.
    proxy.flush()
    assert buf.getvalue() == ""
    proxy.write("后续新行\n")
    assert buf.getvalue() == "后续新行\n"


def test_live_redirect_stdout_flush_matches_newline_write() -> None:
    """Live(redirect_stdout=True) flushing a partial bracket/ANSI line must match newline-terminated write()."""
    payload = (
        "[/tmp/测试.txt] \x1b[32m状态正常\x1b[0m "
        "\x1b]8;;https://example.com\x1b\\文档\x1b]8;;\x1b\\"
    )

    def _run_live(*, use_flush: bool) -> str:
        buf = io.StringIO()
        console = Console(
            file=buf,
            width=50,
            height=10,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            _environ={},
        )
        with Live(
            Panel("中文实时面板"),
            console=console,
            auto_refresh=False,
            redirect_stdout=True,
            redirect_stderr=False,
        ):
            assert isinstance(sys.stdout, FileProxy)
            if use_flush:
                print(payload, end="", flush=True)
            else:
                print(payload)
        return buf.getvalue()

    flushed_output = _run_live(use_flush=True)
    newline_output = _run_live(use_flush=False)

    assert _normalize_osc8_ids(flushed_output) == _normalize_osc8_ids(newline_output)
    assert "[/tmp/测试.txt]" in flushed_output
    assert "\x1b[32m状态正常\x1b[0m" in flushed_output
    assert re.search(
        r"\x1b\]8;id=\d+;https://example\.com\x1b\\文档\x1b\]8;;\x1b\\",
        flushed_output,
    )
