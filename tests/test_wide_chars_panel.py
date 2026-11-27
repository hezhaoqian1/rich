"""Regression tests for fixed-width Panel with long CJK and emoji titles/subtitles."""

from __future__ import annotations

import io

import pytest

from rich.align import AlignMethod
from rich.cells import cell_len
from rich.console import Console
from rich.measure import Measurement
from rich.panel import Panel

LONG_CJK_TITLE = "很长的中文标题测试用于验证固定宽度面板不会被撑宽 🚀"
LONG_CJK_SUBTITLE = "很长的中文副标题测试用于验证底部边框宽度一致 🔥"


def _make_console(width: int = 100) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=25,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )


@pytest.mark.parametrize("width", [30, 40])
@pytest.mark.parametrize("title_align", ["left", "center", "right"])
@pytest.mark.parametrize("expand", [True, False])
def test_panel_fixed_width_caps_long_cjk_title_without_expanding_to_console_width(
    width: int, title_align: AlignMethod, expand: bool
) -> None:
    """Panel(..., width=W) caps long CJK/emoji titles at W instead of expanding toward console width."""
    console = _make_console(width=100)
    panel = Panel(
        "内容",
        title=LONG_CJK_TITLE,
        title_align=title_align,
        width=width,
        expand=expand,
    )
    assert console.measure(panel) == Measurement(width, width)

    console.print(panel)
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 3
    assert [cell_len(line) for line in lines] == [width, width, width]
    assert lines[0].startswith("╭") and lines[0].endswith("╮")
    assert lines[1].startswith("│") and lines[1].endswith("│")
    assert lines[2].startswith("╰") and lines[2].endswith("╯")
    assert "内容" in lines[1]


@pytest.mark.parametrize("width", [30, 40])
@pytest.mark.parametrize("expand", [True, False])
def test_panel_fixed_width_with_long_cjk_title_and_subtitle_keeps_exact_borders(
    width: int, expand: bool
) -> None:
    """Fixed-width Panel with both long CJK title and subtitle keeps exact width and intact borders."""
    console = _make_console(width=100)
    panel = Panel(
        "主体中文内容 ✅",
        title=LONG_CJK_TITLE,
        subtitle=LONG_CJK_SUBTITLE,
        width=width,
        expand=expand,
    )
    assert console.measure(panel) == Measurement(width, width)

    console.print(panel)
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 3
    assert [cell_len(line) for line in lines] == [width, width, width]
    assert lines[0].startswith("╭") and lines[0].endswith("╮")
    assert lines[1].startswith("│") and lines[1].endswith("│")
    assert lines[2].startswith("╰") and lines[2].endswith("╯")
    assert "主体中文内容 ✅" in lines[1]


def test_panel_fit_still_expands_for_long_cjk_title_when_width_is_none() -> None:
    """Panel.fit (width=None, expand=False) still expands up to console width to fit a CJK title."""
    console = _make_console(width=100)
    title = "很长的中文标题测试 🚀"
    panel = Panel.fit("内容", title=title)

    console.print(panel)
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 3
    assert title in lines[0]
    rendered_width = cell_len(lines[0])
    assert rendered_width < 100
    assert [cell_len(line) for line in lines] == [rendered_width] * 3
    assert lines[0].startswith("╭") and lines[0].endswith("╮")
    assert lines[2].startswith("╰") and lines[2].endswith("╯")
