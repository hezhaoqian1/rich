"""Regression tests for Live and LiveRender with CJK/emoji content and real-terminal edge cases."""

from __future__ import annotations

import re

import pytest

from rich.cells import cell_len
from rich.console import Console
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
