"""Regression tests for compact emoji/CJK SpinnerColumn width handling in Progress."""

from __future__ import annotations

import io
import os
import random
import re
from typing import Literal

import pytest

from rich._ratio import ratio_distribute
from rich._spinners import SPINNERS
from rich.cells import cell_len, split_graphemes
from rich.color import ColorSystem
from rich.console import Console, ConsoleOptions
from rich.live import Live
from rich.measure import Measurement
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
    _ProgressTable,
)
from rich.progress_bar import PULSE_SIZE, ProgressBar
from rich.segment import Segment
from rich.spinner import Spinner
from rich.style import Style
from rich.table import Column, Table
from rich.text import Text


def _render_progress(
    spinner_column: SpinnerColumn,
    description: str,
    *,
    width: int,
    finished: bool = False,
) -> str:
    """Render a single-task Progress with SpinnerColumn and default columns."""
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=width,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    progress = Progress(
        spinner_column,
        *Progress.get_default_columns(),
        console=console,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    task_id = progress.add_task(description, total=100)
    progress.update(task_id, completed=100 if finished else 50)
    console.print(progress.get_renderable())
    return buffer.getvalue().rstrip("\n")


@pytest.mark.parametrize(
    "width,description",
    [
        # Descriptions sized so total table width exceeds console width and
        # forces Table._collapse_widths to shrink wrappable columns.
        (80, "正在处理超长中文任务描述数据集下载与模型权重校验阶段任务编号一百"),
        (80, "正在处理超长中文任务描述数据集下载与模型权重校验阶段任务编号一百零二"),
        (60, "正在处理超长中文任务描述数据集下载与模型校验"),
        (60, "正在处理超长中文任务描述数据集下载与模型校验阶段"),
        (40, "正在处理中文任务描述下载"),
        (40, "正在处理中文任务描述数据下载"),
    ],
)
@pytest.mark.parametrize(
    "spinner_name,finished_text,finished,expected_glyph",
    [
        ("earth", " ", False, "🌍"),
        ("moon", " ", False, "🌑"),
        ("christmas", " ", False, "🌲"),
        ("dots", "✅", True, "✅"),
        ("dots", "[green]✅[/green]", True, "✅"),
        ("dots", "完成", True, "完成"),
        ("dots", "[bold green]完成[/bold green]", True, "完成"),
    ],
)
def test_compact_emoji_and_cjk_spinner_columns_do_not_collapse(
    width: int,
    description: str,
    spinner_name: str,
    finished_text: str,
    finished: bool,
    expected_glyph: str,
) -> None:
    """Compact emoji spinners and CJK finished_text must stay intact alongside long CJK descriptions."""
    column = SpinnerColumn(spinner_name, finished_text=finished_text)
    assert column.get_table_column().no_wrap is True

    output = _render_progress(column, description, width=width, finished=finished)
    assert output.startswith(expected_glyph)
    assert ("100%" if finished else "50%") in output
    assert not output.startswith(" …")
    assert not output.startswith("…")


def test_width_40_cjk_exact_fit_vs_one_cell_overflow() -> None:
    """At width=40 with a 30-cell CJK description, fitting compact spinners stay intact while 41-cell overflow softens cleanly."""
    description = "正在处理中文任务描述数据集下载"  # 30 cells + 1 pad = 31

    # 31 + 5 (50%/100%) = 36, leaving 4 cells: earth/moon (4), christmas/✅ (3) fit intact.
    for spinner_name, finished_text, finished, expected_glyph in [
        ("earth", " ", False, "🌍"),
        ("moon", " ", False, "🌑"),
        ("christmas", " ", False, "🌲"),
        ("dots", "✅", True, "✅"),
        ("dots", "[green]✅[/green]", True, "✅"),
    ]:
        col = SpinnerColumn(spinner_name, finished_text=finished_text)
        out = _render_progress(col, description, width=40, finished=finished)
        assert out.startswith(expected_glyph)
        assert ("100%" if finished else "50%") in out

    # '完成' needs 4 + 1 = 5 cells -> 5 + 31 + 5 = 41 > 40: softens like main so description and 100% stay intact.
    for finished_text in ("完成", "[bold green]完成[/bold green]"):
        col_overflow = SpinnerColumn("dots", finished_text=finished_text)
        out_40 = _render_progress(col_overflow, description, width=40, finished=True)
        assert description in out_40
        assert "100%" in out_40
        assert "10…" not in out_40

        # At width=41 (exact fit: 5 + 31 + 5 = 41), '完成', description, and 100% all render intact.
        out_41 = _render_progress(col_overflow, description, width=41, finished=True)
        assert out_41.startswith("完成 ")
        assert description in out_41
        assert "100%" in out_41


def test_mixed_active_and_finished_cjk_tasks_render_intact() -> None:
    """Multiple rows (active emoji spinner + finished CJK badge) both render intact."""
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=60,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    progress = Progress(
        SpinnerColumn("earth", finished_text="[green]完成[/green]"),
        *Progress.get_default_columns(),
        console=console,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    t1 = progress.add_task(
        "正在同步分布式集群索引快照文件与元数据校验任务甲", total=100
    )
    t2 = progress.add_task(
        "正在同步分布式集群索引快照文件与元数据校验任务乙", total=100
    )
    progress.update(t1, completed=50)
    progress.update(t2, completed=100)

    console.print(progress.get_renderable())
    lines = buffer.getvalue().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("🌍 ")
    assert lines[1].startswith("完成")


@pytest.mark.parametrize(
    "spinner_name",
    [
        "material",
        "shark",
        "pong",
        "bouncingBall",
        "betaWave",
        "aesthetic",
        "bouncingBar",
        "arrow3",
    ],
)
def test_wide_spinners_do_not_force_no_wrap(spinner_name: str) -> None:
    """Wide ASCII/animation spinners must keep default Column(no_wrap=False) wrapping behavior."""
    column = SpinnerColumn(spinner_name)
    table_column = column.get_table_column()
    assert table_column.no_wrap is False


def test_material_spinner_shrinks_under_narrow_console_with_long_cjk_description() -> (
    None
):
    """Wide 'material' spinner (20 cells) shrinks instead of starving the task description."""
    description = "正在处理超长中文任务描述数据集下载与模型校验"
    column = SpinnerColumn("material")
    assert column.get_table_column().no_wrap is False

    output = _render_progress(column, description, width=60, finished=False)
    assert description in output
    assert "█▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁" not in output


def _has_wide_grapheme(text: str) -> bool:
    """Return True if text contains at least one wide (cell width > 1) grapheme."""
    spans, _ = split_graphemes(text)
    return any(span_width > 1 for _, _, span_width in spans)


def test_all_builtin_spinners_match_compact_wide_glyph_threshold() -> None:
    """Every built-in spinner gets no_wrap=True iff all frames are <= 4 cells and at least one has a wide glyph."""
    narrow_spinners = {
        "dots",
        "dots2",
        "dots12",
        "dots8Bit",
        "arc",
        "line",
        "pipe",
        "star",
        "grenade",
    }
    wide_compact_spinners = {
        "hamburger",
        "toggle10",
        "arrow2",
        "smiley",
        "monkey",
        "hearts",
        "clock",
        "earth",
        "moon",
        "runner",
        "weather",
        "christmas",
    }
    actual_no_wrap: set[str] = set()
    for name in SPINNERS:
        column = SpinnerColumn(name)
        frames = column.spinner.frames
        max_frame_width = max(cell_len(frame) for frame in frames)
        has_wide = any(_has_wide_grapheme(frame) for frame in frames)
        expected = max_frame_width <= 4 and has_wide
        no_wrap = column.get_table_column().no_wrap
        assert no_wrap is expected, name
        if no_wrap:
            actual_no_wrap.add(name)

    assert actual_no_wrap == wide_compact_spinners
    assert narrow_spinners.isdisjoint(actual_no_wrap)


def test_explicit_table_column_is_respected_verbatim_and_copied_by_progress() -> None:
    """Caller-supplied table_column overrides automatic compact/wide no_wrap detection."""
    explicit_wrappable = Column(
        no_wrap=False,
        justify="right",
        style="cyan",
        width=6,
        min_width=2,
        max_width=8,
        overflow="crop",
    )
    compact_with_explicit = SpinnerColumn("earth", table_column=explicit_wrappable)
    returned = compact_with_explicit.get_table_column()
    assert returned is explicit_wrappable
    assert returned.no_wrap is False

    progress = Progress(
        compact_with_explicit,
        *Progress.get_default_columns(),
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    progress.add_task("测试任务", total=100)
    table = progress.make_tasks_table(progress.tasks)
    table_col = table.columns[0]
    assert table_col is not explicit_wrappable
    assert table_col.no_wrap is False
    assert table_col.justify == "right"
    assert table_col.style == "cyan"
    assert table_col.width == 6
    assert table_col.min_width == 2
    assert table_col.max_width == 8
    assert table_col.overflow == "crop"

    # Explicit table_column survives set_spinner switches as well.
    compact_with_explicit.set_spinner("material")
    assert compact_with_explicit.get_table_column() is explicit_wrappable
    compact_with_explicit.set_spinner("christmas")
    assert compact_with_explicit.get_table_column() is explicit_wrappable

    # Explicit no_wrap=True on a wide spinner is also preserved verbatim.
    explicit_no_wrap = Column(no_wrap=True)
    wide_with_explicit = SpinnerColumn("material", table_column=explicit_no_wrap)
    assert wide_with_explicit.get_table_column() is explicit_no_wrap
    assert wide_with_explicit.get_table_column().no_wrap is True


@pytest.mark.parametrize(
    "spinner_name,finished_text,expected_no_wrap",
    [
        # Narrow spinner + compact wide-glyph finished_text -> protected (no_wrap=True).
        ("dots", "[green]✅[/green]", True),
        ("dots", "[bold green]:white_check_mark:[/bold green]", True),
        ("dots", "[bold green]完成[/bold green]", True),
        ("dots", "[link=https://example.com/very/long/url]✅[/link]", True),
        ("dots", Text("✅", style="green"), True),
        ("dots", Text("完成", style="green"), True),
        ("dots", Text.from_ansi("\x1b[32m✅\x1b[0m"), True),
        ("dots", Text.from_ansi("\x1b[32m完成\x1b[0m"), True),
        ("dots", "👨‍👩‍👧‍👦", True),
        ("dots", "🇨🇳", True),
        ("dots", "👍🏽", True),
        ("dots", "✔️", True),
        ("dots", "✅\n完成", True),
        # Narrow spinner + narrow-only finished_text -> keeps main default (no_wrap=False).
        ("dots", r"\[x]", False),
        ("dots", "", False),
        ("dots", " ", False),
        ("dots", "abc\r\ndef", False),
        ("dots", Text("\t", tab_size=0), False),
        ("dots", Text("\t", tab_size=2), False),
        # Narrow spinner + oversized finished_text -> no_wrap=False.
        ("dots", Text("[green]✅[/green]"), False),
        ("dots", Text.from_ansi("\x1b[32mCompleted!\x1b[0m"), False),
        ("dots", "[green]Completed[/green]", False),
        ("dots", "Completed!", False),
        ("dots", "已完成", False),
        ("dots", "任务已完成", False),
        ("dots", Text("Completed!", style="green"), False),
        ("dots", r"\[bold]", False),
        ("dots", "abc\rdef", False),
        ("dots", "12345\n6", False),
        ("dots", Text("abc\u2028def"), False),
        ("dots", "\t", False),
        ("dots", Text("\t", tab_size=5), False),
        # Compact wide-glyph spinner + compact narrow finished_text -> no_wrap=True.
        ("earth", r"\[x]", True),
        ("earth", "", True),
        ("earth", " ", True),
        ("earth", "abc\r\ndef", True),
        ("earth", Text("\t", tab_size=0), True),
        ("earth", Text("\t", tab_size=2), True),
        ("earth", Text("\t", tab_size=4), True),
        ("earth", Text("a\tb", tab_size=2), True),
        ("earth", Text("🌍\t", tab_size=4), True),
        # Compact wide-glyph spinner + oversized or console-tab-dependent finished_text -> no_wrap=False.
        ("earth", "abc\rdef", False),
        ("earth", "12345\n6", False),
        ("earth", Text("abc\u2028def"), False),
        ("earth", "\t", False),
        ("earth", Text("\t", tab_size=None), False),
        ("earth", Text("🌍\t", tab_size=None), False),
        ("earth", Text("\t", tab_size=5), False),
        ("earth", Text("🌍\t", tab_size=5), False),
        ("earth", "已完成", False),
    ],
)
def test_finished_text_measured_by_rendered_cell_width(
    spinner_name: str, finished_text: str | Text, expected_no_wrap: bool
) -> None:
    """Markup tags, emoji shortcodes, ZWJ/flag clusters, tabs, and Text objects use rendered cell width."""
    column = SpinnerColumn(spinner_name, finished_text=finished_text)
    assert column.get_table_column().no_wrap is expected_no_wrap


def test_mutated_finished_text_raw_str_and_renderables() -> None:
    """Post-init raw str finished_text uses literal width (respecting markup=False/emoji=False) without raising."""
    column = SpinnerColumn("dots")
    assert column.get_table_column().no_wrap is False

    # Post-init raw str with markup/emoji is NOT parsed (Console may have markup=False or emoji=False).
    setattr(column, "finished_text", "[green]✅[/green]")
    assert column.get_table_column().no_wrap is False

    setattr(column, "finished_text", "[bold green]OK[/bold green]")
    assert column.get_table_column().no_wrap is False

    setattr(column, "finished_text", ":white_check_mark:")
    assert column.get_table_column().no_wrap is False

    setattr(column, "finished_text", "[bold green]Completed![/bold green]")
    assert column.get_table_column().no_wrap is False

    # Direct raw wide-glyph str (<= 4 literal cells) or parsed Text enables protection.
    setattr(column, "finished_text", "✅")
    assert column.get_table_column().no_wrap is True

    setattr(column, "finished_text", "完成")
    assert column.get_table_column().no_wrap is True

    setattr(column, "finished_text", Text.from_markup("[green]✅[/green]"))
    assert column.get_table_column().no_wrap is True

    # Invalid-markup-like strings never raise and use control-stripped literal width.
    earth_col = SpinnerColumn("earth")
    setattr(earth_col, "finished_text", "[/invalid]")
    assert earth_col.get_table_column().no_wrap is False

    setattr(earth_col, "finished_text", "[/x]")
    assert earth_col.get_table_column().no_wrap is True

    # Control code (\r) is stripped by Text; must not be treated as a line break.
    setattr(earth_col, "finished_text", "abc\r[/d]")
    assert earth_col.get_table_column().no_wrap is False

    setattr(earth_col, "finished_text", "[red]ok[/blue]")
    assert earth_col.get_table_column().no_wrap is False

    # Non-TextType renderable falls back safely to default Column() without raising.
    setattr(earth_col, "finished_text", Panel("hi"))
    assert earth_col.get_table_column().no_wrap is False


def test_set_spinner_switches_between_compact_and_wide() -> None:
    """Switching between compact and wide spinners via set_spinner updates get_table_column and rendering."""
    column = SpinnerColumn("earth", finished_text="[green]✅[/green]")
    assert column.get_table_column().no_wrap is True

    column.set_spinner("material")
    assert column.get_table_column().no_wrap is False

    column.set_spinner("christmas")
    assert column.get_table_column().no_wrap is True

    column.set_spinner("shark")
    assert column.get_table_column().no_wrap is False

    column.set_spinner("moon")
    assert column.get_table_column().no_wrap is True

    # Switching on a live Progress updates the rendered output cleanly.
    description = "正在处理超长中文任务描述数据集下载与模型校验阶段"
    column.set_spinner("material")
    wide_output = _render_progress(column, description, width=60, finished=False)
    assert description in wide_output
    assert "█▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁" not in wide_output

    column.set_spinner("earth")
    compact_output = _render_progress(column, description, width=60, finished=False)
    assert compact_output.startswith("🌍 ")
    assert not compact_output.startswith(" …")


def test_wide_finished_text_keeps_no_wrap_false_across_set_spinner() -> None:
    """Wide finished_text keeps no_wrap=False even after switching to a compact spinner."""
    column = SpinnerColumn("material", finished_text="Completed!")
    assert column.get_table_column().no_wrap is False

    column.set_spinner("dots")
    assert column.get_table_column().no_wrap is False


def test_spinner_frames_and_spinner_text_edge_cases() -> None:
    """Empty frames, control codes, tabs, multiline assembly, and spinner.text edge cases match Spinner.render()."""
    column = SpinnerColumn("dots")
    column.spinner.frames = []
    assert column.get_table_column().no_wrap is False

    # Empty frames with compact wide finished_text stays protected; oversized spinner.text disables it.
    wide_finished = SpinnerColumn("dots", finished_text="✅")
    wide_finished.spinner.frames = []
    assert wide_finished.get_table_column().no_wrap is True
    wide_finished.spinner.update(text="Loading data...")
    assert wide_finished.get_table_column().no_wrap is False
    wide_finished.spinner.update(text="1234")
    assert wide_finished.get_table_column().no_wrap is False
    wide_finished.spinner.update(text="ok")
    assert wide_finished.get_table_column().no_wrap is True

    # Empty frames with compact wide spinner.text -> protected; narrow spinner.text -> not protected.
    column.spinner.update(text="✅")
    assert column.get_table_column().no_wrap is True
    column.spinner.update(text="完成")
    assert column.get_table_column().no_wrap is False
    column.spinner.update(text="ok")
    assert column.get_table_column().no_wrap is False

    # Spinner.render() wraps frames with Text(frame) (no markup parsing), so literal brackets count.
    column.set_spinner("earth")
    column.spinner.frames = ["🌍", "[green]✅[/green]"]
    assert column.get_table_column().no_wrap is False

    column.spinner.frames = ["🌍", "WIDE!"]
    assert column.get_table_column().no_wrap is False

    # Control codes stripped by Text(...) must not split lines or under-report width.
    for frame_with_control in [
        "🌍bc\rdef",
        "🌍bc\x0bdef\nx",
        "🌍bc\x0cdef\nx",
        "🌍bc\rdef\nx",
    ]:
        column.set_spinner("earth")
        column.spinner.frames = [frame_with_control]
        assert column.get_table_column().no_wrap is False, repr(frame_with_control)

    column.set_spinner("earth")
    column.spinner.frames = ["🌍a\r\ndef"]
    assert column.get_table_column().no_wrap is True

    # Frame with tab depends on console.tab_size (Text tab_size=None) -> never forces no_wrap.
    column.set_spinner("earth")
    column.spinner.frames = ["\t"]
    assert column.get_table_column().no_wrap is False

    column.set_spinner("earth")
    column.spinner.frames = ["🌍\t"]
    assert column.get_table_column().no_wrap is False

    # Spinner.update(text=...) adds " " + text via Text.assemble(..., tab_size=8).
    column.set_spinner("dots")
    column.spinner.update(text="[green]✅[/green]")
    assert column.get_table_column().no_wrap is True

    column.set_spinner("dots")
    column.spinner.update(text="[green]✓[/green]")
    assert column.get_table_column().no_wrap is False

    column.set_spinner("earth")
    column.spinner.update(text="Loading data...")
    assert column.get_table_column().no_wrap is False

    # Text.assemble resets tab_size to 8 even if spinner.text had a smaller tab_size.
    column.set_spinner("earth")
    column.spinner.update(text=Text("\t", tab_size=0))
    assert column.get_table_column().no_wrap is False

    column.set_spinner("earth")
    column.spinner.update(text=Text("\t", tab_size=2))
    assert column.get_table_column().no_wrap is False

    # Multiline frame + spinner.text is measured on the actual assembled lines.
    column.set_spinner("dots")
    column.spinner.frames = ["abc\nd"]
    column.spinner.update(text="✅")
    assert column.get_table_column().no_wrap is True

    column.set_spinner("dots")
    column.spinner.frames = ["a"]
    column.spinner.update(text="b\n完成")
    assert column.get_table_column().no_wrap is True

    column.set_spinner("dots")
    column.spinner.frames = ["a"]
    column.spinner.update(text="bcde\n✅")
    assert column.get_table_column().no_wrap is False

    # Falsy spinner.text (such as None) is ignored by Spinner.render(), rendering only the frame.
    column.set_spinner("earth")
    setattr(column.spinner, "text", None)
    assert column.get_table_column().no_wrap is True

    # Truthy control-only spinner.text still appends a space in Spinner.render().
    column.set_spinner("dots")
    column.spinner.frames = ["完成"]
    column.spinner.text = "\r"
    assert column.get_table_column().no_wrap is False

    column.set_spinner("earth")
    column.spinner.update(text=Panel("x"))
    assert column.get_table_column().no_wrap is False


def test_expand_progress_and_trailing_spinner_with_cjk_description() -> None:
    """Compact spinners stay intact and wide spinners still shrink with expand=True or trailing column placement."""
    description = "正在处理超长中文任务描述数据集下载与模型校验阶段"

    for expand in (False, True):
        buffer = io.StringIO()
        console = Console(
            file=buffer,
            width=60,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        progress = Progress(
            SpinnerColumn("earth", finished_text="完成"),
            *Progress.get_default_columns(),
            console=console,
            get_time=lambda: 0.0,
            auto_refresh=False,
            expand=expand,
        )
        task_id = progress.add_task(description, total=100)
        progress.update(task_id, completed=50)
        console.print(progress.get_renderable())
        output = buffer.getvalue().rstrip("\n")
        assert output.startswith("🌍 ")
        assert not output.startswith(" …")

    # Trailing SpinnerColumn at the end of the row also stays intact.
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=60,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    progress = Progress(
        *Progress.get_default_columns(),
        SpinnerColumn("earth", finished_text="完成"),
        console=console,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    task_id = progress.add_task(description, total=100)
    progress.update(task_id, completed=50)
    console.print(progress.get_renderable())
    trailing_output = buffer.getvalue().rstrip("\n")
    assert trailing_output.rstrip().endswith("🌍")


def test_live_truecolor_progress_keeps_compact_emoji_and_cjk_spinner_intact() -> None:
    """Live truecolor refreshes keep compact emoji and CJK finished_text intact under CJK descriptions."""
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=60,
        force_terminal=True,
        color_system="truecolor",
        legacy_windows=False,
        _environ={},
    )
    progress = Progress(
        SpinnerColumn("earth", finished_text="[green]完成[/green]"),
        *Progress.get_default_columns(),
        console=console,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    task_id = progress.add_task(
        "正在处理超长中文任务描述数据集下载与模型校验", total=100
    )
    with progress:
        progress.update(task_id, completed=50)
        progress.refresh()
        progress.update(task_id, completed=100)
        progress.refresh()

    rendered = buffer.getvalue()
    assert "🌍 " in rendered
    assert "完成" in rendered
    assert "\x1b[32m …\x1b[0m" not in rendered


def test_default_get_table_column_returns_fresh_column_each_call() -> None:
    """Mutating a default-generated Column must not leak into subsequent get_table_column() calls."""
    column = SpinnerColumn("earth")
    first = column.get_table_column()
    first.no_wrap = False
    first.width = 99

    second = column.get_table_column()
    assert second is not first
    assert second.no_wrap is True
    assert second.width is None


@pytest.mark.parametrize(
    "spinner_name,expected_output",
    [
        # Repro 3a: at width=50, desc(43) + 50%(5) = 48 leaves only 2 cells;
        # forcing no_wrap on earth/christmas/grenade breaks 50% -> 5… (and earth still collapses).
        ("earth", " Downloading ubuntu-24.04-desktop-amd64.iso  50% …\n"),
        ("christmas", " Downloading ubuntu-24.04-desktop-amd64.iso   50% \n"),
        ("grenade", " Downloading ubuntu-24.04-desktop-amd64.iso   50% \n"),
        ("dots", " Downloading ubuntu-24.04-desktop-amd64.iso  50% …\n"),
    ],
)
def test_narrow_five_column_tight_overflow_preserves_percentage_like_main(
    spinner_name: str, expected_output: str
) -> None:
    """Tight 5-col layouts that cannot fit spinner + description + percentage match main and keep 50% intact."""
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=50,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    progress = Progress(
        SpinnerColumn(spinner_name),
        *Progress.get_default_columns(),
        console=console,
        get_time=lambda: 1.0,
        auto_refresh=False,
    )
    progress.add_task(
        "Downloading ubuntu-24.04-desktop-amd64.iso", total=100, completed=50
    )
    console.print(progress.get_renderable())
    assert buffer.getvalue() == expected_output

    # When width=52 (just enough for earth(4) + desc(43) + 50%(5)), earth stays intact too.
    if spinner_name == "earth":
        buf_fit = io.StringIO()
        console_fit = Console(
            file=buf_fit,
            width=52,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        progress_fit = Progress(
            SpinnerColumn("earth"),
            *Progress.get_default_columns(),
            console=console_fit,
            get_time=lambda: 1.0,
            auto_refresh=False,
        )
        progress_fit.add_task(
            "Downloading ubuntu-24.04-desktop-amd64.iso", total=100, completed=50
        )
        console_fit.print(progress_fit.get_renderable())
        fit_out = buf_fit.getvalue()
        assert fit_out.startswith("🌍 ")
        assert "50%" in fit_out


@pytest.mark.parametrize(
    "spinner_name",
    ["dots", "arc", "dots8Bit", "dots12", "line", "grenade", "earth", "christmas"],
)
def test_narrow_two_column_spinners_match_main_without_leading_space_waste(
    spinner_name: str,
) -> None:
    """Repro 3b: narrow 2-column Progress matches main without wasting leading space or breaking description."""
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=20,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    progress = Progress(
        SpinnerColumn(spinner_name),
        TextColumn("{task.description}"),
        console=console,
        get_time=lambda: 1.0,
        auto_refresh=False,
    )
    progress.add_task("A very long task description here", total=100, completed=50)
    console.print(progress.get_renderable())
    assert buffer.getvalue() == "A very long task de…\n"


def test_mutated_raw_str_finished_text_respects_console_markup_and_emoji_false() -> (
    None
):
    """Repro 3c: raw mutated str finished_text does not crush sibling columns when markup=False or emoji=False."""
    # markup=False (width=24)
    buf_markup = io.StringIO()
    console_markup = Console(
        file=buf_markup,
        width=24,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        markup=False,
        _environ={},
    )
    sc_markup = SpinnerColumn("dots")
    setattr(sc_markup, "finished_text", "[bold green]OK[/bold green]")
    p_markup = Progress(
        sc_markup,
        TextColumn("{task.description}"),
        console=console_markup,
        get_time=lambda: 1.0,
        auto_refresh=False,
    )
    tid = p_markup.add_task("Task", total=100)
    p_markup.update(tid, completed=100)
    console_markup.print(p_markup.get_renderable())
    markup_out = buf_markup.getvalue()
    assert "Task" in markup_out
    assert "T…" not in markup_out

    # emoji=False (width=20)
    buf_emoji = io.StringIO()
    console_emoji = Console(
        file=buf_emoji,
        width=20,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        emoji=False,
        _environ={},
    )
    sc_emoji = SpinnerColumn("dots")
    setattr(sc_emoji, "finished_text", ":white_check_mark:")
    p_emoji = Progress(
        sc_emoji,
        TextColumn("{task.description}"),
        console=console_emoji,
        get_time=lambda: 1.0,
        auto_refresh=False,
    )
    tid2 = p_emoji.add_task("Task", total=100)
    p_emoji.update(tid2, completed=100)
    console_emoji.print(p_emoji.get_renderable())
    assert buf_emoji.getvalue() == ":white_check_m… Task\n"


def test_unicode_version_change_invalidates_spinner_column_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switching UNICODE_VERSION at runtime must immediately invalidate SpinnerColumn's cached decision."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")

    # Wide-glyph flip: '🌍 ' is 2+1 cells (wide) in 17.0.0, 1+1 cells (narrow) in 4.1.0.
    earth_col = SpinnerColumn("earth")
    assert earth_col.get_table_column().no_wrap is True

    monkeypatch.setenv("UNICODE_VERSION", "4.1.0")
    assert earth_col.get_table_column().no_wrap is False

    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    assert earth_col.get_table_column().no_wrap is True

    # Width-threshold flip: '完🥳🥳' is 2+2+2=6 (>4) in 17.0.0, 2+1+1=4 (<=4, wide '完') in 4.1.0.
    threshold_col = SpinnerColumn("dots", finished_text="完🥳🥳")
    assert threshold_col.get_table_column().no_wrap is False

    monkeypatch.setenv("UNICODE_VERSION", "4.1.0")
    assert threshold_col.get_table_column().no_wrap is True

    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    assert threshold_col.get_table_column().no_wrap is False

    # Deleting UNICODE_VERSION (None) also invalidates cleanly back to latest.
    monkeypatch.setenv("UNICODE_VERSION", "4.1.0")
    assert earth_col.get_table_column().no_wrap is False
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    assert earth_col.get_table_column().no_wrap is True

    # Replacing os.environ wholesale must neither serve stale hits nor poison fresh instances.
    pre_cached = SpinnerColumn("earth")
    assert pre_cached.get_table_column().no_wrap is True
    with monkeypatch.context() as mp:
        mp.setattr(os, "environ", {"UNICODE_VERSION": "4.1.0"})
        assert pre_cached.get_table_column().no_wrap is False
        fresh_in_patch = SpinnerColumn("earth")
        assert fresh_in_patch.get_table_column().no_wrap is False
    assert pre_cached.get_table_column().no_wrap is True
    assert fresh_in_patch.get_table_column().no_wrap is True


def test_inplace_mutations_invalidate_spinner_column_cache() -> None:
    """In-place mutations to frames, spinner.text, finished_text, Text.plain, and Text.tab_size invalidate cache."""
    # 1. In-place list mutations on spinner.frames (append, pop, item assignment).
    col = SpinnerColumn("earth")
    assert isinstance(col.spinner.frames, list)
    assert col.get_table_column().no_wrap is True

    col.spinner.frames.append("WIDE!")
    assert col.get_table_column().no_wrap is False

    col.spinner.frames.pop()
    assert col.get_table_column().no_wrap is True

    original_frame = col.spinner.frames[0]
    col.spinner.frames[0] = "TOO_WIDE"
    assert col.get_table_column().no_wrap is False

    col.spinner.frames[0] = original_frame
    assert col.get_table_column().no_wrap is True

    # Replacing str frames on a string-backed spinner (e.g., dots8Bit / dots).
    str_col = SpinnerColumn("dots8Bit")
    assert str_col.get_table_column().no_wrap is False
    str_col.spinner.frames = ["🌍"]
    assert str_col.get_table_column().no_wrap is True
    str_col.spinner.frames[0] = "⠋"
    assert str_col.get_table_column().no_wrap is False

    # 2. In-place Text mutation on spinner.text.
    text_col = SpinnerColumn("dots")
    assert text_col.get_table_column().no_wrap is False
    spinner_text = Text("✅")
    text_col.spinner.text = spinner_text
    assert text_col.get_table_column().no_wrap is True
    spinner_text.append("WIDE!")
    assert text_col.get_table_column().no_wrap is False

    # 3. In-place Text mutation and tab_size mutation on finished_text.
    fin_text = Text("🌍\t", tab_size=4)
    fin_col = SpinnerColumn("dots", finished_text=fin_text)
    assert fin_col.get_table_column().no_wrap is True
    fin_text.tab_size = 5
    assert fin_col.get_table_column().no_wrap is False
    fin_text.tab_size = 2
    assert fin_col.get_table_column().no_wrap is True
    fin_text.tab_size = None
    assert fin_col.get_table_column().no_wrap is False

    fin_plain = Text("✅")
    fin_col2 = SpinnerColumn("dots", finished_text=fin_plain)
    assert fin_col2.get_table_column().no_wrap is True
    fin_plain.append("123")
    assert fin_col2.get_table_column().no_wrap is False

    # 4. set_spinner invalidates cached decision.
    col.set_spinner("dots")
    assert col.get_table_column().no_wrap is False
    col.set_spinner("christmas")
    assert col.get_table_column().no_wrap is True

    # 5. Tuple frames and raw str/Text/renderable transitions on finished_text invalidate cleanly.
    tuple_col = SpinnerColumn("dots")
    setattr(tuple_col.spinner, "frames", ("🌍", "🌎"))
    assert tuple_col.get_table_column().no_wrap is True
    setattr(tuple_col.spinner, "frames", ("⠋", "⠙"))
    assert tuple_col.get_table_column().no_wrap is False
    setattr(tuple_col, "finished_text", "完成")
    assert tuple_col.get_table_column().no_wrap is True
    setattr(tuple_col, "finished_text", Panel("x"))
    assert tuple_col.get_table_column().no_wrap is False
    setattr(tuple_col, "finished_text", Text("✅"))
    assert tuple_col.get_table_column().no_wrap is True

    # 6. Non-str renderables, mutable Text frames, and fresh equal str lists behave cleanly.
    col.spinner.frames = ["🌍"]
    assert col.get_table_column().no_wrap is True
    col.spinner.frames = ["".join(["\U0001f30d"])]
    assert col.get_table_column().no_wrap is True
    setattr(col.spinner, "frames", [Panel("x")])
    assert col.get_table_column().no_wrap is False
    frame_text = Text("🌍")
    setattr(col.spinner, "frames", [frame_text])
    assert col.get_table_column().no_wrap is True
    frame_text.append("WIDE!")
    assert col.get_table_column().no_wrap is False


def test_progress_table_adapts_to_runtime_render_width_and_preserves_explicit_no_wrap() -> (
    None
):
    """Progress table adapts dynamically to console.print(..., width=...) while preserving explicit Column(no_wrap=True)."""
    # Created with width=80, rendered into width=50 (tight overflow) vs width=60 (earth fits).
    buf_50 = io.StringIO()
    console_80 = Console(
        file=buf_50,
        width=80,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    progress = Progress(
        SpinnerColumn("earth"),
        *Progress.get_default_columns(),
        console=console_80,
        get_time=lambda: 1.0,
        auto_refresh=False,
    )
    progress.add_task(
        "Downloading ubuntu-24.04-desktop-amd64.iso", total=100, completed=50
    )
    console_80.print(progress.get_renderable(), width=50)
    assert buf_50.getvalue() == " Downloading ubuntu-24.04-desktop-amd64.iso  50% …\n"

    buf_60 = io.StringIO()
    console_60 = Console(
        file=buf_60,
        width=80,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    console_60.print(progress.get_renderable(), width=60)
    out_60 = buf_60.getvalue()
    assert out_60.startswith("🌍 ")
    assert "50%" in out_60

    # Explicit table_column=Column(no_wrap=True) is NOT soft-collapsed even at width=50.
    buf_explicit = io.StringIO()
    console_explicit = Console(
        file=buf_explicit,
        width=50,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    explicit_progress = Progress(
        SpinnerColumn("earth", table_column=Column(no_wrap=True)),
        *Progress.get_default_columns(),
        console=console_explicit,
        get_time=lambda: 1.0,
        auto_refresh=False,
    )
    explicit_progress.add_task(
        "Downloading ubuntu-24.04-desktop-amd64.iso", total=100, completed=50
    )
    console_explicit.print(explicit_progress.get_renderable())
    assert (
        buf_explicit.getvalue()
        == " … Downloading ubuntu-24.04-desktop-amd64.iso  5… \n"
    )


@pytest.mark.parametrize(
    "width,spinner_name,finished_text,finished,expected_output",
    [
        # Softened render must also render with no_wrap=False so '☀️ ' wraps to '☀️'
        # instead of truncating to ' …' under no_wrap=True split-brain.
        (13, "weather", " ", False, "☀️ Short desc\n"),
        (12, "dots", "a 完", True, "a Short desc\n…           \n"),
        (13, "dots", "a 完", True, "a  Short desc\n完           \n"),
        (14, "dots", "a 完", True, "a   Short desc\n完            \n"),
        (13, "dots", "完 a", True, " … Short desc\na            \n"),
        (14, "dots", "完 a", True, "完  Short desc\na             \n"),
    ],
)
def test_softened_overflow_render_matches_main_without_no_wrap_split_brain(
    width: int,
    spinner_name: str,
    finished_text: str,
    finished: bool,
    expected_output: str,
) -> None:
    """When fixed columns overflow and SpinnerColumn softens, rendering also uses no_wrap=False like main."""
    outputs: list[str] = []
    for table_column in (Column(no_wrap=False), None):
        buf = io.StringIO()
        console = Console(
            file=buf,
            width=width,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        progress = Progress(
            SpinnerColumn(
                spinner_name, finished_text=finished_text, table_column=table_column
            ),
            TextColumn("{task.description}"),
            console=console,
            get_time=lambda: 1.0,
            auto_refresh=False,
        )
        task_id = progress.add_task("Short desc", total=100)
        progress.update(task_id, completed=100 if finished else 50)
        console.print(progress.get_renderable())
        outputs.append(buf.getvalue())

    assert outputs[1] == outputs[0] == expected_output


def test_progress_table_reuse_immutability_measurement_and_metadata_preservation() -> (
    None
):
    """Reusing one Progress table across overflow and fit widths never mutates columns and preserves Table metadata."""
    base_console = Console(
        file=io.StringIO(),
        width=80,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    progress = Progress(
        SpinnerColumn("earth"),
        *Progress.get_default_columns(),
        console=base_console,
        get_time=lambda: 1.0,
        auto_refresh=False,
    )
    progress.add_task(
        "Downloading ubuntu-24.04-desktop-amd64.iso", total=100, completed=50
    )
    table = progress.make_tasks_table(progress.tasks)
    assert table.columns[0].no_wrap is True

    # Render overflowing (width=50) -> fitting (width=60) -> overflowing (width=50) on the SAME table.
    buf1 = io.StringIO()
    c1 = Console(
        file=buf1,
        width=50,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    c1.print(table)
    assert buf1.getvalue() == " Downloading ubuntu-24.04-desktop-amd64.iso  50% …\n"
    assert table.columns[0].no_wrap is True

    buf2 = io.StringIO()
    c2 = Console(
        file=buf2,
        width=60,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    c2.print(table)
    assert buf2.getvalue().startswith("🌍 ")
    assert "50%" in buf2.getvalue()
    assert table.columns[0].no_wrap is True

    buf3 = io.StringIO()
    c3 = Console(
        file=buf3,
        width=50,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    c3.print(table)
    assert buf3.getvalue() == buf1.getvalue()

    # Measurement matches explicit no_wrap=False table under overflow.
    plain_progress = Progress(
        SpinnerColumn("earth", table_column=Column(no_wrap=False)),
        *Progress.get_default_columns(),
        console=base_console,
        get_time=lambda: 1.0,
        auto_refresh=False,
    )
    plain_progress.add_task(
        "Downloading ubuntu-24.04-desktop-amd64.iso", total=100, completed=50
    )
    plain_table = plain_progress.make_tasks_table(plain_progress.tasks)
    assert Measurement.get(c1, c1.options.update_width(50), table) == Measurement.get(
        c1, c1.options.update_width(50), plain_table
    )

    # Caller-added title and caption are preserved in both fitting and overflowing renders.
    table.title = "Jobs"
    table.caption = "Done"
    for width in (50, 60):
        buf_meta = io.StringIO()
        c_meta = Console(
            file=buf_meta,
            width=width,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        c_meta.print(table)
        meta_out = buf_meta.getvalue()
        assert "Jobs" in meta_out
        assert "Done" in meta_out


def test_spinner_column_subclass_get_table_column_not_softened() -> None:
    """Custom SpinnerColumn.get_table_column overrides are respected verbatim and not soft-collapsed."""

    class ExplicitNoWrapSpinner(SpinnerColumn):
        def get_table_column(self) -> Column:
            return Column(no_wrap=True)

    class InheritedSpinner(SpinnerColumn):
        pass

    description = "Downloading ubuntu-24.04-desktop-amd64.iso"

    # Subclass overriding get_table_column -> NOT softened at width=50.
    buf_sub = io.StringIO()
    c_sub = Console(
        file=buf_sub,
        width=50,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    p_sub = Progress(
        ExplicitNoWrapSpinner("earth"),
        *Progress.get_default_columns(),
        console=c_sub,
        get_time=lambda: 1.0,
        auto_refresh=False,
    )
    p_sub.add_task(description, total=100, completed=50)
    c_sub.print(p_sub.get_renderable())
    assert buf_sub.getvalue() == " … Downloading ubuntu-24.04-desktop-amd64.iso  5… \n"

    # Subclass inheriting SpinnerColumn.get_table_column -> protected when fitting, softened on overflow.
    buf_inh_50 = io.StringIO()
    c_inh_50 = Console(
        file=buf_inh_50,
        width=50,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    p_inh = Progress(
        InheritedSpinner("earth"),
        *Progress.get_default_columns(),
        console=c_inh_50,
        get_time=lambda: 1.0,
        auto_refresh=False,
    )
    p_inh.add_task(description, total=100, completed=50)
    c_inh_50.print(p_inh.get_renderable())
    assert (
        buf_inh_50.getvalue() == " Downloading ubuntu-24.04-desktop-amd64.iso  50% …\n"
    )

    buf_inh_60 = io.StringIO()
    c_inh_60 = Console(
        file=buf_inh_60,
        width=60,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    c_inh_60.print(p_inh.get_renderable())
    assert buf_inh_60.getvalue().startswith("🌍 ")
    assert "50%" in buf_inh_60.getvalue()


def test_expand_progress_with_flexible_bar_column_fitting_and_overflow() -> None:
    """expand=True with flexible BarColumn(bar_width=None) protects compact wide spinner when fitting and softens on overflow."""
    description = "Downloading ubuntu-24.04-desktop-amd64.iso"

    for width, expect_earth in ((52, True), (50, False)):
        buf = io.StringIO()
        console = Console(
            file=buf,
            width=width,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        progress = Progress(
            SpinnerColumn("earth"),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=None),
            TaskProgressColumn(),
            TimeRemainingColumn(),
            console=console,
            get_time=lambda: 1.0,
            auto_refresh=False,
            expand=True,
        )
        progress.add_task(description, total=100, completed=50)
        console.print(progress.get_renderable())
        out = buf.getvalue()
        assert "50%" in out
        if expect_earth:
            assert out.startswith("🌍 ")
        else:
            assert "5…" not in out


@pytest.mark.parametrize(
    "width,spinner_name,finished_text,finished,expected_output",
    [
        # Sole fixed SpinnerColumn (1col) overflowing at ultra-narrow widths softens to match main.
        (2, "weather", " ", False, "☀️\n"),
        (1, "dots", "a 完", True, "a\n…\n"),
        (2, "dots", "a 完", True, "a \n完\n"),
        (3, "dots", "a 完", True, "a  \n完 \n"),
    ],
)
def test_sole_fixed_single_column_spinner_softens_at_narrow_widths(
    width: int,
    spinner_name: str,
    finished_text: str,
    finished: bool,
    expected_output: str,
) -> None:
    """Blocker #1 reproducer 1: 1-column Progress softens when its sole SpinnerColumn overflows."""
    outputs: list[str] = []
    measurements: list[Measurement] = []
    for table_column in (Column(no_wrap=False), None):
        buf = io.StringIO()
        console = Console(
            file=buf,
            width=width,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        progress = Progress(
            SpinnerColumn(
                spinner_name, finished_text=finished_text, table_column=table_column
            ),
            console=console,
            get_time=lambda: 1.0,
            auto_refresh=False,
        )
        task_id = progress.add_task("task", total=100)
        progress.update(task_id, completed=100 if finished else 50)
        table = progress.make_tasks_table(progress.tasks)
        measurements.append(Measurement.get(console, console.options, table))
        console.print(table)
        outputs.append(buf.getvalue())

    assert measurements[1] == measurements[0]
    assert outputs[1] == outputs[0] == expected_output

    # At exact natural width (3 for '☀️ ', 4 for 'a 完'), 1col stays intact without truncation.
    fit_width = 3 if spinner_name == "weather" else 4
    fit_buf = io.StringIO()
    fit_console = Console(
        file=fit_buf,
        width=fit_width,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    fit_progress = Progress(
        SpinnerColumn(spinner_name, finished_text=finished_text),
        console=fit_console,
        get_time=lambda: 1.0,
        auto_refresh=False,
    )
    fit_tid = fit_progress.add_task("task", total=100)
    fit_progress.update(fit_tid, completed=100 if finished else 50)
    fit_console.print(fit_progress.make_tasks_table(fit_progress.tasks))
    assert fit_buf.getvalue() == ("☀️ \n" if spinner_name == "weather" else "a 完\n")


@pytest.mark.parametrize(
    "width,spinner_name,finished_text,finished",
    [
        # Panel.fit borders+padding take 4 cells, leaving inner widths 1, 2, 3.
        (5, "weather", " ", False),
        (6, "weather", " ", False),
        (5, "dots", "a 完", True),
        (6, "dots", "a 完", True),
        (7, "dots", "a 完", True),
    ],
)
def test_panel_fit_single_column_spinner_softens_at_narrow_widths(
    width: int,
    spinner_name: str,
    finished_text: str,
    finished: bool,
) -> None:
    """Blocker #1 reproducer 2: Panel.fit(1col) matches main in both Measurement and render."""
    outputs: list[str] = []
    measurements: list[Measurement] = []
    for table_column in (Column(no_wrap=False), None):
        buf = io.StringIO()
        console = Console(
            file=buf,
            width=width,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        progress = Progress(
            SpinnerColumn(
                spinner_name, finished_text=finished_text, table_column=table_column
            ),
            console=console,
            get_time=lambda: 1.0,
            auto_refresh=False,
        )
        task_id = progress.add_task("task", total=100)
        progress.update(task_id, completed=100 if finished else 50)
        panel = Panel.fit(progress.make_tasks_table(progress.tasks))
        measurements.append(Measurement.get(console, console.options, panel))
        console.print(panel)
        outputs.append(buf.getvalue())

    assert measurements[1] == measurements[0]
    assert outputs[1] == outputs[0]
    if width == 6 and spinner_name == "weather":
        assert "│ ☀️ │" in outputs[1]
        assert "│  … │" not in outputs[1]


@pytest.mark.parametrize("bar_mode", ["default", "none", "ratio"])
@pytest.mark.parametrize("expand", [False, True])
@pytest.mark.parametrize(
    "spinner_name,finished_text,finished,overflow_widths,fit_width,expected_fit",
    [
        # Natural width including 1-cell inter-column right padding: weather/earth=4, 'a 完'=5.
        ("weather", " ", False, (1, 2, 3), 4, "☀️  \n"),
        ("earth", " ", False, (1, 2, 3), 4, "🌍  \n"),
        ("dots", "a 完", True, (1, 2, 3, 4), 5, "a 完 \n"),
    ],
)
def test_sole_fixed_spinner_with_bar_column_softens_on_overflow_and_fits_intact(
    bar_mode: str,
    expand: bool,
    spinner_name: str,
    finished_text: str,
    finished: bool,
    overflow_widths: tuple[int, ...],
    fit_width: int,
    expected_fit: str,
) -> None:
    """Blocker #1 reproducers 3 & 4: SpinnerColumn + BarColumn() / BarColumn(bar_width=None) (with/without ratio=1, expand=False/True)."""

    def _make_bar() -> BarColumn:
        if bar_mode == "default":
            return BarColumn()
        if bar_mode == "none":
            return BarColumn(bar_width=None)
        return BarColumn(bar_width=None, table_column=Column(ratio=1))

    for width in overflow_widths:
        outputs: list[str] = []
        measurements: list[Measurement] = []
        for table_column in (Column(no_wrap=False), None):
            buf = io.StringIO()
            console = Console(
                file=buf,
                width=width,
                force_terminal=False,
                color_system=None,
                legacy_windows=False,
                _environ={},
            )
            progress = Progress(
                SpinnerColumn(
                    spinner_name, finished_text=finished_text, table_column=table_column
                ),
                _make_bar(),
                console=console,
                get_time=lambda: 1.0,
                auto_refresh=False,
                expand=expand,
            )
            task_id = progress.add_task("task", total=100)
            progress.update(task_id, completed=100 if finished else 50)
            table = progress.make_tasks_table(progress.tasks)
            measurements.append(Measurement.get(console, console.options, table))
            console.print(table)
            outputs.append(buf.getvalue())

        assert measurements[1] == measurements[0], (bar_mode, expand, width)
        assert outputs[1] == outputs[0], (bar_mode, expand, width)

    # At fit_width, the sole fixed SpinnerColumn fits intact without truncation.
    fit_buf = io.StringIO()
    fit_console = Console(
        file=fit_buf,
        width=fit_width,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    fit_progress = Progress(
        SpinnerColumn(spinner_name, finished_text=finished_text),
        _make_bar(),
        console=fit_console,
        get_time=lambda: 1.0,
        auto_refresh=False,
        expand=expand,
    )
    fit_tid = fit_progress.add_task("task", total=100)
    fit_progress.update(fit_tid, completed=100 if finished else 50)
    fit_console.print(fit_progress.make_tasks_table(fit_progress.tasks))
    assert fit_buf.getvalue() == expected_fit


def test_zero_row_empty_progress_table_does_not_falsely_soften() -> None:
    """0-row Progress tables must not probe empty columns with max_width+1 and falsely trigger softening."""
    for columns in (
        (SpinnerColumn("earth"),),
        (SpinnerColumn("earth"), BarColumn()),
    ):
        for width in (2, 80):
            buf = io.StringIO()
            console = Console(
                file=buf,
                width=width,
                force_terminal=False,
                color_system=None,
                legacy_windows=False,
                _environ={},
            )
            progress = Progress(
                *columns,
                console=console,
                get_time=lambda: 1.0,
                auto_refresh=False,
            )
            table = progress.make_tasks_table([])

            soften_calls = 0
            orig_make_softened = getattr(table, "_make_softened_table")

            def _spy_make_softened(active_soft: frozenset[int]) -> object:
                nonlocal soften_calls
                soften_calls += 1
                return orig_make_softened(active_soft)

            setattr(table, "_make_softened_table", _spy_make_softened)
            measurement = Measurement.get(console, console.options, table)
            console.print(table)

            assert soften_calls == 0
            assert measurement == Measurement(len(columns), width)
            assert buf.getvalue() == ""

    # A 0-row table with show_header=True or show_footer=True HAS cells and softens only on overflow.
    for attr, field in (("show_header", "header"), ("show_footer", "footer")):
        for width, expect_soften in ((2, True), (10, False)):
            buf_hdr = io.StringIO()
            c_hdr = Console(
                file=buf_hdr,
                width=width,
                force_terminal=False,
                color_system=None,
                legacy_windows=False,
                _environ={},
            )
            p_hdr = Progress(
                SpinnerColumn("weather"),
                console=c_hdr,
                get_time=lambda: 1.0,
                auto_refresh=False,
            )
            t_hdr = p_hdr.make_tasks_table([])
            setattr(t_hdr, attr, True)
            setattr(t_hdr.columns[0], field, "☀️ ")
            c_hdr.print(t_hdr)
            if expect_soften:
                assert buf_hdr.getvalue() == "☀️\n"
            else:
                assert buf_hdr.getvalue() == "☀️ \n"

    # A fixed column with explicit Column(width=...) probes overflow even when another column is fixed.
    for width, expect_fit in ((9, True), (8, False)):
        outputs_fixed: list[str] = []
        for table_column in (Column(no_wrap=False), None):
            buf_f = io.StringIO()
            c_f = Console(
                file=buf_f,
                width=width,
                force_terminal=False,
                color_system=None,
                legacy_windows=False,
                _environ={},
            )
            p_f = Progress(
                SpinnerColumn("earth", table_column=table_column),
                TextColumn("x", table_column=Column(width=5)),
                console=c_f,
                get_time=lambda: 1.0,
                auto_refresh=False,
            )
            p_f.add_task("t", total=100)
            c_f.print(p_f.make_tasks_table(p_f.tasks))
            outputs_fixed.append(buf_f.getvalue())
        if expect_fit:
            assert outputs_fixed[1] == "🌍  x    \n"
        else:
            assert outputs_fixed[1] == outputs_fixed[0]


def test_fast_short_circuit_avoids_remeasure_on_fitting_fixed_only_table() -> None:
    """Fitting fixed-only tables with sum(widths) < max_width short-circuit without re-measuring columns."""
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=20,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    progress = Progress(
        SpinnerColumn("earth"),
        TextColumn("{task.description}"),
        console=console,
        get_time=lambda: 1.0,
        auto_refresh=False,
    )
    progress.add_task("short", total=100, completed=50)
    table = progress.make_tasks_table(progress.tasks)

    measure_calls = 0
    orig_measure_column = table._measure_column

    def _spy_measure_column(
        c: Console, opts: ConsoleOptions, col: Column
    ) -> Measurement:
        nonlocal measure_calls
        measure_calls += 1
        return orig_measure_column(c, opts, col)

    setattr(table, "_measure_column", _spy_measure_column)
    console.print(table)

    # Only the initial Table._calculate_column_widths pass measures the 2 columns; no re-scan in _resolve_softened_table.
    assert measure_calls == 2
    assert buf.getvalue() == "🌍  short\n"


def test_fixed_flexible_column_fitting_and_overflow_with_expand() -> None:
    """expand=True with a fixed flexible column (ratio>0, no_wrap=True) preserves spinner when fitting and softens on overflow."""
    # earth (3 + 1 pad = 4) + flexible no_wrap column (min 1 + 0 pad = 1) => exact fit at width=5, overflow at width=4.
    for width, expect_fit in ((5, True), (10, True), (4, False), (3, False)):
        outputs: list[str] = []
        measurements: list[Measurement] = []
        for table_column in (Column(no_wrap=False), None):
            buf = io.StringIO()
            console = Console(
                file=buf,
                width=width,
                force_terminal=False,
                color_system=None,
                legacy_windows=False,
                _environ={},
            )
            progress = Progress(
                SpinnerColumn("earth", table_column=table_column),
                TextColumn(
                    "{task.description}",
                    table_column=Column(ratio=1, no_wrap=True),
                ),
                console=console,
                get_time=lambda: 1.0,
                auto_refresh=False,
                expand=True,
            )
            progress.add_task("Very long flexible no_wrap description", total=100)
            table = progress.make_tasks_table(progress.tasks)
            measurements.append(Measurement.get(console, console.options, table))
            console.print(table)
            outputs.append(buf.getvalue())

        if expect_fit:
            assert outputs[1].startswith("🌍 ")
        else:
            assert measurements[1] == measurements[0]
            assert outputs[1] == outputs[0]

    # Middle fixed flexible column with padding (index=1, pad_right=1) uses column._index padding accurately:
    # earth (3+1=4) + middle flex(width=2 + pad 1 = 3) + tail TextColumn("x", width 1) => exact fit at 8, overflow at 7.
    for width, expect_fit in ((8, True), (7, False)):
        outputs_mid: list[str] = []
        for table_column in (Column(no_wrap=False), None):
            buf = io.StringIO()
            console = Console(
                file=buf,
                width=width,
                force_terminal=False,
                color_system=None,
                legacy_windows=False,
                _environ={},
            )
            progress = Progress(
                SpinnerColumn("earth", table_column=table_column),
                TextColumn(
                    "{task.description}",
                    table_column=Column(width=2, ratio=1, no_wrap=True),
                ),
                TextColumn("x"),
                console=console,
                get_time=lambda: 1.0,
                auto_refresh=False,
                expand=True,
            )
            progress.add_task("abcdefgh", total=100)
            console.print(progress.make_tasks_table(progress.tasks))
            outputs_mid.append(buf.getvalue())

        if expect_fit:
            assert outputs_mid[1].startswith("🌍 ")
        else:
            assert outputs_mid[1] == outputs_mid[0]


def test_multiple_spinner_columns_in_single_progress_fit_and_overflow() -> None:
    """Multiple auto-protected SpinnerColumns stay intact together when fitting and soften together on overflow."""
    # Fitting: earth (3+1=4) + '中文任务' (8+1=9) + christmas (2+0=2) = 15 cells; BarColumn shrinks cleanly.
    buf_fit = io.StringIO()
    c_fit = Console(
        file=buf_fit,
        width=20,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    p_fit = Progress(
        SpinnerColumn("earth"),
        TextColumn("{task.description}"),
        BarColumn(),
        SpinnerColumn("christmas"),
        console=c_fit,
        get_time=lambda: 1.0,
        auto_refresh=False,
    )
    p_fit.add_task("中文任务", total=100, completed=50)
    c_fit.print(p_fit.make_tasks_table(p_fit.tasks))
    fit_out = buf_fit.getvalue().rstrip("\n")
    assert fit_out.startswith("🌍 ")
    assert "中文任务" in fit_out
    assert fit_out.endswith("🌲")

    # Overflowing: at width=12, fixed columns (4 + 9 + 2 = 15 > 12) soften BOTH SpinnerColumns to match main.
    outputs: list[str] = []
    for table_column in (Column(no_wrap=False), None):
        buf = io.StringIO()
        console = Console(
            file=buf,
            width=12,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        progress = Progress(
            SpinnerColumn("earth", table_column=table_column),
            TextColumn("{task.description}"),
            SpinnerColumn("christmas", table_column=table_column),
            console=console,
            get_time=lambda: 1.0,
            auto_refresh=False,
        )
        progress.add_task("Long task", total=100, completed=50)
        console.print(progress.make_tasks_table(progress.tasks))
        outputs.append(buf.getvalue())

    assert outputs[1] == outputs[0]


def test_fitting_measurement_and_panel_fit_on_progress_table() -> None:
    """Fitting _ProgressTable returns exact Measurement (without softening) and renders intact inside Panel.fit."""
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=64,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    progress = Progress(
        SpinnerColumn("earth"),
        *Progress.get_default_columns(),
        console=console,
        get_time=lambda: 1.0,
        auto_refresh=False,
    )
    description = "正在处理超长中文任务描述数据集下载与模型校验"
    progress.add_task(description, total=100, completed=50)
    table = progress.make_tasks_table(progress.tasks)

    # Inner width 60 fits earth(4) + desc(45) + 50%(5) = 54 <= 60; BarColumn gets remaining width.
    inner_measurement = Measurement.get(
        console, console.options.update_width(60), table
    )
    assert inner_measurement.maximum <= 60
    assert inner_measurement.minimum >= 50

    panel = Panel.fit(table)
    panel_measurement = Measurement.get(console, console.options, panel)
    assert panel_measurement.maximum <= 64
    console.print(panel)
    rendered = buf.getvalue()
    assert "│ 🌍 " in rendered
    assert "50%" in rendered
    assert "│  …" not in rendered


def test_spinner_column_subclass_bypassing_init_does_not_raise_attribute_error() -> (
    None
):
    """Cleanup #1: SpinnerColumn subclass bypassing SpinnerColumn.__init__ still works via class-level cache default."""

    class BypassInitSpinnerColumn(SpinnerColumn):
        def __init__(self) -> None:
            ProgressColumn.__init__(self, table_column=None)
            self.spinner = Spinner("earth")
            self.finished_text = Text(" ")

    col = BypassInitSpinnerColumn()
    table_col = col.get_table_column()
    assert table_col.no_wrap is True

    # Also test object.__new__ instance (e.g. custom deserialization/unpickling).
    raw = object.__new__(SpinnerColumn)
    raw._table_column = None
    raw.spinner = Spinner("christmas")
    raw.finished_text = Text(" ")
    assert raw.get_table_column().no_wrap is True

    # Full render in Progress works cleanly as well.
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=60,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    progress = Progress(
        col,
        *Progress.get_default_columns(),
        console=console,
        get_time=lambda: 1.0,
        auto_refresh=False,
    )
    progress.add_task(
        "正在处理超长中文任务描述数据集下载与模型校验", total=100, completed=50
    )
    console.print(progress.get_renderable())
    assert buf.getvalue().startswith("🌍 ")


def _table_triggers_last_resort_reduce(
    table: Table, console: Console, options: ConsoleOptions
) -> bool:
    """Return True if Table._calculate_column_widths would trigger last-resort ratio_reduce."""
    max_width = options.max_width
    columns = table.columns
    initial_ranges = [
        table._measure_column(console, options, column) for column in columns
    ]
    widths = [_range.maximum or 1 for _range in initial_ranges]
    if table.expand:
        flexible_columns = [(col.ratio or 0) > 0 for col in columns]
        if any(flexible_columns):
            ratios = [
                col.ratio or 0
                for col, is_flexible in zip(columns, flexible_columns)
                if is_flexible
            ]
            fixed_widths = [
                0 if is_flexible else width
                for width, is_flexible in zip(widths, flexible_columns)
            ]
            flex_minimum = [
                table._get_flex_minimum(column)
                for column, is_flexible in zip(columns, flexible_columns)
                if is_flexible
            ]
            flexible_width = max_width - sum(fixed_widths)
            flex_widths = ratio_distribute(flexible_width, ratios, flex_minimum)
            iter_flex_widths = iter(flex_widths)
            for index, is_flexible in enumerate(flexible_columns):
                if is_flexible:
                    widths[index] = next(iter_flex_widths)
    if sum(widths) > max_width:
        collapsed = table._collapse_widths(
            widths,
            [(column.width is None and not column.no_wrap) for column in columns],
            max_width,
        )
        return sum(collapsed) > max_width
    return False


def test_expand_flexible_ratio_columns_soften_spinner_without_starving_explicit_width() -> (
    None
):
    """Bug A: expand=True with flexible ratio columns softens auto SpinnerColumn instead of starving explicit width."""
    # Exact reproducer: ratio_distribute clamps flexible cols up to flex_minimum, making
    # sum(pre_widths) > max_width at w=11, 12, 13 while fitting cleanly at w=14.
    for width, expect_softened in ((11, True), (12, True), (13, True), (14, False)):
        outputs: list[str] = []
        widths_list: list[list[int]] = []
        measurements: list[Measurement] = []
        for table_column in (Column(no_wrap=False), None):
            buf = io.StringIO()
            console = Console(
                file=buf,
                width=width,
                force_terminal=False,
                color_system=None,
                legacy_windows=False,
                _environ={},
            )
            progress = Progress(
                SpinnerColumn("earth", table_column=table_column),
                TextColumn("A", table_column=Column(ratio=1, no_wrap=True)),
                TextColumn("12345", table_column=Column(ratio=1, width=5)),
                console=console,
                expand=True,
                auto_refresh=False,
                get_time=lambda: 0.0,
            )
            progress.add_task("t", total=100)
            table = progress.make_tasks_table(progress.tasks)
            widths_list.append(
                table._calculate_column_widths(
                    console, console.options.update_width(width)
                )
            )
            measurements.append(Measurement.get(console, console.options, table))
            console.print(table)
            outputs.append(buf.getvalue())

        assert "12345" in outputs[1], (width, outputs[1])
        assert "123…" not in outputs[1], (width, outputs[1])
        assert widths_list[1][2] >= 5, (width, widths_list[1])
        if expect_softened:
            assert widths_list[1] == widths_list[0], (width, widths_list)
            assert measurements[1] == measurements[0], (width, measurements)
            assert outputs[1] == outputs[0], (width, outputs)
        else:
            assert widths_list[1] == [4, 5, 5]
            assert outputs[1].startswith("🌍 ")

    # Non-flexible width=0 column (fixed_widths=1, pre_widths=1) plus flexible width=2 column:
    # sum(fixed_widths) + flex_minimum == 4 + 1 + 3 == 8, so mw=7 overflows and softens to match
    # main while mw=8, 10, 14 fit without softening and match main.
    for width, expect_softened in ((7, True), (8, False), (10, False), (14, False)):
        outputs_zero: list[str] = []
        widths_zero: list[list[int]] = []
        for table_column in (Column(no_wrap=False), None):
            buf = io.StringIO()
            console = Console(
                file=buf,
                width=width,
                force_terminal=False,
                color_system=None,
                legacy_windows=False,
                _environ={},
            )
            progress = Progress(
                SpinnerColumn("earth", table_column=table_column),
                TextColumn(
                    "AB",
                    table_column=Column(
                        no_wrap=False, width=2, min_width=3, max_width=5, ratio=1
                    ),
                ),
                TextColumn(
                    "CD",
                    table_column=Column(
                        no_wrap=False, width=0, min_width=3, max_width=None, ratio=None
                    ),
                ),
                console=console,
                expand=True,
                auto_refresh=False,
                get_time=lambda: 0.0,
            )
            progress.add_task("t", total=100)
            table = progress.make_tasks_table(progress.tasks)
            calc_options = console.options.update_width(width)
            if table_column is None:
                assert isinstance(table, _ProgressTable)
                pre_widths, initial_ranges, _, _ = Table._calculate_column_widths_info(
                    table, console, calc_options
                )
                softened = table._resolve_softened_table(
                    console, calc_options, pre_widths, initial_ranges
                )
                assert (softened is not None) is expect_softened, (width, softened)
            widths_zero.append(table._calculate_column_widths(console, calc_options))
            console.print(table)
            outputs_zero.append(buf.getvalue())

        assert widths_zero[1] == widths_zero[0], (width, widths_zero)
        assert outputs_zero[1] == outputs_zero[0], (width, outputs_zero)
        if not expect_softened:
            assert widths_zero[1] == [4, width - 5, 1], (width, widths_zero)
            assert outputs_zero[1].startswith("🌍 "), (width, outputs_zero[1])

    # Wrappable non-flexible column contributes to fixed_widths when computing flexible_width:
    # at w=12, fixed_widths=[4,2,0,0] -> flex=[3,5] -> non_wrap=4+3+5=12 (fits intact);
    # at w=11, fixed_widths=[4,2,0,0] -> flex=[3,5] -> non_wrap=12 > 11 (softens to match main).
    for width, expect_fit in ((12, True), (11, False)):
        outputs_mix: list[str] = []
        widths_mix: list[list[int]] = []
        for table_column in (Column(no_wrap=False), None):
            buf = io.StringIO()
            console = Console(
                file=buf,
                width=width,
                force_terminal=False,
                color_system=None,
                legacy_windows=False,
                _environ={},
            )
            progress = Progress(
                SpinnerColumn("earth", table_column=table_column),
                TextColumn("X", table_column=Column(no_wrap=False)),
                TextColumn("A", table_column=Column(ratio=1, no_wrap=True)),
                TextColumn("12345", table_column=Column(ratio=1, width=5)),
                console=console,
                expand=True,
                auto_refresh=False,
                get_time=lambda: 0.0,
            )
            progress.add_task("t", total=100)
            table = progress.make_tasks_table(progress.tasks)
            widths_mix.append(
                table._calculate_column_widths(
                    console, console.options.update_width(width)
                )
            )
            console.print(table)
            outputs_mix.append(buf.getvalue())

        assert "12345" in outputs_mix[1], (width, outputs_mix[1])
        if expect_fit:
            assert outputs_mix[1].startswith("🌍 ")
        else:
            assert widths_mix[1] == widths_mix[0]
            assert outputs_mix[1] == outputs_mix[0]

    # 0-row expand=True table with flexible wrappable BarColumn does not falsely soften.
    buf_empty = io.StringIO()
    c_empty = Console(
        file=buf_empty,
        width=10,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    p_empty = Progress(
        SpinnerColumn("earth"),
        BarColumn(bar_width=None, table_column=Column(ratio=1)),
        console=c_empty,
        expand=True,
        auto_refresh=False,
        get_time=lambda: 0.0,
    )
    t_empty = p_empty.make_tasks_table([])
    soften_calls = 0
    orig_make_softened = getattr(t_empty, "_make_softened_table")

    def _spy_make_softened(active_soft: frozenset[int]) -> object:
        nonlocal soften_calls
        soften_calls += 1
        return orig_make_softened(active_soft)

    setattr(t_empty, "_make_softened_table", _spy_make_softened)
    assert Measurement.get(c_empty, c_empty.options, t_empty) == Measurement(2, 10)
    c_empty.print(t_empty)
    assert soften_calls == 0


def test_expand_zero_width_trailing_column_does_not_spuriously_soften_spinner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """expand=True with trailing 0-width TaskProgressColumn must not spuriously soften SpinnerColumn."""
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=80,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    progress = Progress(
        SpinnerColumn("moon"),
        TextColumn("{task.description}", table_column=Column(ratio=1, no_wrap=True)),
        TaskProgressColumn(),
        console=console,
        expand=True,
        auto_refresh=False,
        get_time=lambda: 0.0,
    )
    progress.add_task("加载数据", total=None)
    table = progress.make_tasks_table(progress.tasks)
    assert isinstance(table, _ProgressTable)

    calc_options = console.options.update_width(80 - table._extra_width)
    widths, initial_ranges, _, _ = Table._calculate_column_widths_info(
        table, console, calc_options
    )
    assert initial_ranges[2] == Measurement(0, 0)
    assert not _table_triggers_last_resort_reduce(table, console, calc_options)
    assert (
        table._resolve_softened_table(console, calc_options, widths, initial_ranges)
        is None
    )

    soften_calls = 0
    orig_make_softened = table._make_softened_table

    def _spy_make_softened(active_soft: frozenset[int]) -> Table:
        nonlocal soften_calls
        soften_calls += 1
        return orig_make_softened(active_soft)

    monkeypatch.setattr(table, "_make_softened_table", _spy_make_softened)
    console.print(table)
    assert soften_calls == 0

    lines = buf.getvalue().splitlines()
    assert len(lines) == 1
    assert lines[0].rstrip() == "🌑  加载数据"
    assert cell_len(lines[0]) <= 80


@pytest.mark.parametrize(
    "spinner_name,width,expected_glyph",
    [
        # "moon" frames include a trailing space ("🌑 ", width 3 + pad 1 = 4):
        # flex_min(2) + moon(4) + trailing_min(1) == 7 fits without last-resort reduce.
        ("moon", 7, "🌑"),
        # "christmas" frames have no trailing space ("🌲", width 2 + pad 1 = 3):
        # flex_min(2) + christmas(3) + trailing_min(1) == 6 fits without last-resort reduce.
        ("christmas", 6, "🌲"),
    ],
)
def test_expand_zero_width_trailing_column_preserves_spinner_under_narrow_ratio(
    monkeypatch: pytest.MonkeyPatch,
    spinner_name: str,
    width: int,
    expected_glyph: str,
) -> None:
    """expand=True with narrow ratio cols + 0-width TaskProgressColumn preserves spinner intact."""
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=width,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    progress = Progress(
        TextColumn("A", table_column=Column(ratio=3, no_wrap=True)),
        SpinnerColumn(spinner_name),
        TextColumn("B", table_column=Column(ratio=1)),
        TaskProgressColumn(),
        console=console,
        expand=True,
        auto_refresh=False,
        get_time=lambda: 0.0,
    )
    progress.add_task("t", total=None)
    table = progress.make_tasks_table(progress.tasks)
    assert isinstance(table, _ProgressTable)

    calc_options = console.options.update_width(width - table._extra_width)
    widths, initial_ranges, _, _ = Table._calculate_column_widths_info(
        table, console, calc_options
    )
    assert initial_ranges[3] == Measurement(0, 0)
    assert not _table_triggers_last_resort_reduce(table, console, calc_options)

    soften_calls = 0
    orig_make_softened = table._make_softened_table

    def _spy_make_softened(active_soft: frozenset[int]) -> Table:
        nonlocal soften_calls
        soften_calls += 1
        return orig_make_softened(active_soft)

    monkeypatch.setattr(table, "_make_softened_table", _spy_make_softened)
    console.print(table)
    lines = buf.getvalue().splitlines()
    assert len(lines) == 1
    assert expected_glyph in lines[0], lines[0]
    assert cell_len(lines[0]) <= width
    assert soften_calls == 0
    assert (
        table._resolve_softened_table(console, calc_options, widths, initial_ranges)
        is None
    )


def test_progress_table_softening_invariant_fuzz() -> None:
    """Randomized 500-case invariant check: zero starved fixed columns and zero false softening."""
    rng = random.Random(20261130)
    for trial in range(500):
        ncols = rng.randint(1, 4)
        spin_pos = rng.randint(0, ncols)
        spin_name = rng.choice(["earth", "weather", "christmas"])
        specs: list[tuple[str, str | int | None, Column | None]] = []
        for _ in range(ncols):
            if rng.random() < 0.2:
                bar_width = rng.choice([None, 10])
                bar_col = rng.choice([None, Column(ratio=1), Column(no_wrap=True)])
                specs.append(("bar", bar_width, bar_col))
            else:
                text = rng.choice(["", "A", "12345", "hello world", "中文测试"])
                col = Column(
                    no_wrap=rng.choice([False, True]),
                    width=rng.choice([None, None, 0, 1, 2, 5]),
                    min_width=rng.choice([None, None, 1, 3]),
                    max_width=rng.choice([None, None, 3, 5]),
                    ratio=rng.choice([None, None, 1, 2]),
                )
                specs.append(("text", text, col))
        max_width = rng.randint(1, 22)
        expand = rng.choice([False, True])
        rows = rng.choice([0, 1, 1, 1])

        def _build(
            spinner_col: Column | None,
        ) -> tuple[Console, Table, ConsoleOptions, list[int]]:
            buf = io.StringIO()
            console = Console(
                file=buf,
                width=max_width,
                force_terminal=False,
                color_system=None,
                legacy_windows=False,
                _environ={},
            )
            pcols: list[ProgressColumn] = []
            for kind, value, col_spec in specs:
                if kind == "bar":
                    assert value is None or isinstance(value, int)
                    pcols.append(
                        BarColumn(
                            bar_width=value,
                            table_column=(
                                col_spec.copy() if col_spec is not None else None
                            ),
                        )
                    )
                else:
                    assert isinstance(value, str)
                    assert col_spec is not None
                    pcols.append(TextColumn(value, table_column=col_spec.copy()))
            pcols.insert(spin_pos, SpinnerColumn(spin_name, table_column=spinner_col))
            progress = Progress(
                *pcols,
                console=console,
                expand=expand,
                auto_refresh=False,
                get_time=lambda: 0.0,
            )
            for _ in range(rows):
                progress.add_task("task", total=100, completed=50)
            table = progress.make_tasks_table(progress.tasks)
            calc_options = console.options.update_width(max_width)
            widths = table._calculate_column_widths(console, calc_options)
            return console, table, calc_options, widths

        _, _, _, widths_main = _build(Column(no_wrap=False))
        console_auto, table_auto, opts_auto, widths_auto = _build(None)

        triggers_last_resort = _table_triggers_last_resort_reduce(
            table_auto, console_auto, opts_auto
        )
        if triggers_last_resort:
            assert widths_auto == widths_main, (trial, max_width, expand, rows)

        for idx, col in enumerate(table_auto.columns):
            if idx == spin_pos:
                continue
            if col.width is not None:
                needed = col.width + table_auto._get_padding_width(col._index)
                assert widths_auto[idx] >= min(needed, widths_main[idx]), (
                    trial,
                    idx,
                    needed,
                    widths_main,
                    widths_auto,
                )
            elif col.no_wrap and not (expand and (col.ratio or 0) > 0):
                natural = table_auto._measure_column(
                    console_auto, opts_auto, col
                ).maximum
                assert widths_auto[idx] >= min(natural, widths_main[idx]), (
                    trial,
                    idx,
                    natural,
                    widths_main,
                    widths_auto,
                )

        if not triggers_last_resort and rows > 0:
            probe_opts = console_auto.options.update_width(max_width + 1)
            spin_natural = table_auto._measure_column(
                console_auto, probe_opts, table_auto.columns[spin_pos]
            ).maximum
            other_clamped = any(
                (c.width is not None or c.no_wrap)
                and not (expand and (c.ratio or 0) > 0)
                and table_auto._measure_column(console_auto, probe_opts, c).maximum
                > max_width
                for idx, c in enumerate(table_auto.columns)
                if idx != spin_pos
            )
            if spin_natural <= max_width and not other_clamped:
                assert widths_auto[spin_pos] >= spin_natural, (
                    trial,
                    max_width,
                    expand,
                    spin_natural,
                    widths_main,
                    widths_auto,
                )


def test_progress_bar_pulse_256_color_renders_smooth_gradient() -> None:
    """ProgressBar pulse on color_system='256' emits the smooth cosine gradient downgraded to 8-bit."""
    bar = ProgressBar(pulse=True, animation_time=10, width=20)

    buf_256 = io.StringIO()
    console_256 = Console(
        file=buf_256,
        width=20,
        color_system="256",
        force_terminal=True,
        legacy_windows=False,
        _environ={},
    )
    buf_tc = io.StringIO()
    console_tc = Console(
        file=buf_tc,
        width=20,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        _environ={},
    )

    segments_256 = list(console_256.render(bar, console_256.options))
    segments_tc = list(console_tc.render(bar, console_tc.options))

    assert len(segments_256) == 20
    assert segments_256 == segments_tc
    assert len({seg.style for seg in segments_256}) > 2

    console_256.print(bar, end="")
    rendered_256 = buf_256.getvalue()
    expected_256 = "".join(
        (
            seg.style.render(seg.text, color_system=ColorSystem.EIGHT_BIT)
            if seg.style is not None
            else seg.text
        )
        for seg in segments_tc
    )
    assert rendered_256 == expected_256
    assert "\x1b[38;2;" not in rendered_256

    eight_bit_shades = set(re.findall(r"\x1b\[38;5;(\d+)m", rendered_256))
    assert len(eight_bit_shades) > 2
    assert eight_bit_shades == {"59", "95", "125", "161", "197", "237"}


def test_indeterminate_progress_256_color_cjk_emoji_gradient_and_alignment() -> None:
    """Indeterminate Progress with CJK/emoji description on 256-color emits 8-bit gradient shades with exact alignment."""
    cjk_description = "正在同步订单🚀"
    ascii_description = "Sync order 001"
    assert cell_len(cjk_description) == cell_len(ascii_description) == 14

    def _render_indeterminate(color_system: Literal["256", "truecolor"]) -> str:
        buffer = io.StringIO()
        console = Console(
            file=buffer,
            width=60,
            color_system=color_system,
            force_terminal=True,
            legacy_windows=False,
            _environ={},
        )
        progress = Progress(
            console=console,
            get_time=lambda: 1.0,
            auto_refresh=False,
        )
        progress.add_task(cjk_description, total=None)
        progress.add_task(ascii_description, total=None)
        console.print(progress.get_renderable())
        return buffer.getvalue()

    rendered_256 = _render_indeterminate("256")
    rendered_tc = _render_indeterminate("truecolor")

    assert "\x1b[38;2;" not in rendered_256
    eight_bit_shades = set(re.findall(r"\x1b\[38;5;(\d+)m", rendered_256))
    assert len(eight_bit_shades) > 2

    plain_256 = Text.from_ansi(rendered_256).plain
    plain_tc = Text.from_ansi(rendered_tc).plain
    assert plain_256 == plain_tc

    lines = plain_256.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith(f"{cjk_description} ━")
    assert lines[1].startswith(f"{ascii_description} ━")
    assert cell_len(lines[0][: lines[0].index("━")]) == cell_len(
        lines[1][: lines[1].index("━")]
    )
    assert cell_len(lines[0]) == cell_len(lines[1])
    assert lines[0].count("━") == lines[1].count("━") == 40


def test_get_pulse_segments_backward_compat_and_fallbacks() -> None:
    """_get_pulse_segments preserves 'eight_bit' gradient compatibility and fallback behavior for windows/None/no_color."""
    bar = ProgressBar()
    fore_style = Style.parse("rgb(249,38,114)")
    back_style = Style.parse("grey23")

    segments_truecolor = bar._get_pulse_segments(
        fore_style, back_style, "truecolor", False
    )
    segments_256 = bar._get_pulse_segments(fore_style, back_style, "256", False)
    segments_eight_bit = bar._get_pulse_segments(
        fore_style, back_style, "eight_bit", False
    )
    segments_standard = bar._get_pulse_segments(
        fore_style, back_style, "standard", False
    )

    assert len(segments_256) == PULSE_SIZE
    assert segments_256 == segments_truecolor
    assert segments_eight_bit == segments_truecolor
    assert segments_standard == segments_truecolor
    assert len({seg.style for seg in segments_eight_bit}) > 2

    half = PULSE_SIZE // 2
    expected_flat = [Segment("━", fore_style)] * half + [Segment("━", back_style)] * (
        PULSE_SIZE - half
    )
    assert (
        bar._get_pulse_segments(fore_style, back_style, "windows", False)
        == expected_flat
    )
    assert bar._get_pulse_segments(fore_style, back_style, None, False) == expected_flat

    expected_no_color = [Segment("━", fore_style)] * half + [
        Segment(" ", back_style)
    ] * (PULSE_SIZE - half)
    for color_system in ("256", "eight_bit", "truecolor", "standard", "windows", None):
        assert (
            bar._get_pulse_segments(fore_style, back_style, color_system, True)
            == expected_no_color
        )

    expected_no_color_ascii = [Segment("-", fore_style)] * half + [
        Segment(" ", back_style)
    ] * (PULSE_SIZE - half)
    assert (
        bar._get_pulse_segments(fore_style, back_style, "256", True, ascii=True)
        == expected_no_color_ascii
    )

    # Console-level check for windows, None, and no_color=True preserves 2-style fallback.
    pulse_bar = ProgressBar(pulse=True, animation_time=10, width=20)
    fallback_cases: tuple[tuple[Literal["windows", "256"] | None, bool], ...] = (
        ("windows", False),
        (None, False),
        ("256", True),
    )
    for console_color_system, no_color in fallback_cases:
        console = Console(
            file=io.StringIO(),
            width=20,
            color_system=console_color_system,
            no_color=no_color,
            force_terminal=True,
            legacy_windows=False,
            _environ={},
        )
        rendered_segments = list(console.render(pulse_bar, console.options))
        assert len(rendered_segments) == 20
        assert len({seg.style for seg in rendered_segments}) == 2
        if no_color:
            assert "".join(seg.text for seg in rendered_segments).count(" ") == 10


@pytest.mark.parametrize("bar_width", [0, -1, -5, -10])
@pytest.mark.parametrize(
    "total,completed,pulse",
    [
        (100, 50, False),
        (100, 100, False),
        (0, 0, False),
        (100, 50, True),
        (None, 0, False),
    ],
)
@pytest.mark.parametrize(
    "color_system,no_color,ascii_only",
    [
        ("truecolor", False, False),
        ("truecolor", False, True),
        ("truecolor", True, False),
        ("truecolor", True, True),
        (None, False, False),
    ],
)
def test_progress_bar_zero_and_negative_width_render_empty_and_measure_zero(
    bar_width: int,
    total: float | None,
    completed: float,
    pulse: bool,
    color_system: Literal["truecolor"] | None,
    no_color: bool,
    ascii_only: bool,
) -> None:
    """ProgressBar with width <= 0 measures (0, 0) and renders 0 segments / empty output across all modes."""
    raw_bytes = io.BytesIO()
    stream: io.TextIOWrapper | io.StringIO = (
        io.TextIOWrapper(raw_bytes, encoding="ascii") if ascii_only else io.StringIO()
    )
    console = Console(
        file=stream,
        width=40,
        color_system=color_system,
        no_color=no_color,
        force_terminal=True,
        legacy_windows=False,
        _environ={},
    )
    assert console.options.ascii_only is ascii_only

    bar = ProgressBar(
        total=total,
        completed=completed,
        width=bar_width,
        pulse=pulse,
        animation_time=10,
    )

    assert bar.__rich_measure__(console, console.options) == Measurement(0, 0)
    assert Measurement.get(console, console.options, bar) == Measurement(0, 0)
    assert list(console.render(bar, console.options)) == []

    console.print(bar, end="")
    if isinstance(stream, io.TextIOWrapper):
        stream.flush()
        rendered = raw_bytes.getvalue().decode("ascii")
    else:
        rendered = stream.getvalue()
    assert rendered == ""


@pytest.mark.parametrize("width", [0, -1, -5, -10])
@pytest.mark.parametrize("animation_time", [0.0, 10.0, 10.5])
def test_progress_bar_render_pulse_non_positive_width_yields_empty(
    width: int, animation_time: float
) -> None:
    """Direct _render_pulse calls with non-positive width yield zero segments without negative-slice leak."""
    console = Console(
        file=io.StringIO(),
        width=40,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        _environ={},
    )
    bar = ProgressBar(pulse=True, animation_time=animation_time)
    assert list(bar._render_pulse(console, width, ascii=False)) == []
    assert list(bar._render_pulse(console, width, ascii=True)) == []


@pytest.mark.parametrize(
    "total,completed,pulse",
    [
        (100, 50, False),
        (100, 50, True),
        (None, 0, False),
    ],
)
def test_progress_bar_none_width_still_expands_to_max_width(
    total: float | None, completed: float, pulse: bool
) -> None:
    """ProgressBar(width=None) still expands to options.max_width and measures Measurement(4, options.max_width)."""
    console = Console(
        file=io.StringIO(),
        width=30,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        _environ={},
    )
    bar = ProgressBar(
        total=total, completed=completed, width=None, pulse=pulse, animation_time=10
    )

    assert bar.__rich_measure__(console, console.options) == Measurement(4, 30)
    assert Measurement.get(console, console.options, bar) == Measurement(4, 30)

    segments = list(console.render(bar, console.options))
    assert cell_len("".join(seg.text for seg in segments)) == 30

    narrow_options = console.options.update_width(12)
    assert bar.__rich_measure__(console, narrow_options) == Measurement(4, 12)
    narrow_segments = list(console.render(bar, narrow_options))
    assert cell_len("".join(seg.text for seg in narrow_segments)) == 12


def test_progress_bar_zero_width_chinese_label_live_and_table_grid_no_overflow() -> (
    None
):
    """Chinese label + Live/Table.grid budget max(0, width - cell_len(label) - 1) == 0 stays within terminal width."""
    chinese_label = "正在下载模型权重文件"
    assert cell_len(chinese_label) == 20
    width = 21
    bar_width = max(0, width - cell_len(chinese_label) - 1)
    assert bar_width == 0

    # 1. Inline label + ProgressBar(width=0) stays on a single line without overflowing width.
    inline_buf = io.StringIO()
    inline_console = Console(
        file=inline_buf,
        width=width,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        _environ={},
    )
    inline_console.print(
        chinese_label,
        ProgressBar(total=100, completed=50, width=bar_width),
    )
    inline_plain = Text.from_ansi(inline_buf.getvalue()).plain
    inline_lines = inline_plain.splitlines()
    assert len(inline_lines) == 1
    assert inline_lines[0].startswith(chinese_label)
    assert all(glyph not in inline_plain for glyph in ("━", "╸", "╺", "-"))
    assert all(cell_len(line) <= width for line in inline_lines)

    # 2. Live + Table.grid with a width=0 Chinese row sharing a wide bar column with a sibling bar row.
    live_width = 35
    long_chinese = "正在下载模型权重文件数据"
    short_chinese = "同步索引"
    assert cell_len(long_chinese) == 24
    assert cell_len(short_chinese) == 8

    # Remaining column budget for the bar column when Col 0 is 24 + 1 pad = 25 cells -> 10 cells.
    col_bar_budget = max(0, live_width - cell_len(long_chinese) - 1)
    assert col_bar_budget == 10

    grid = Table.grid(padding=(0, 1))
    grid.add_column(no_wrap=True)
    grid.add_column()
    grid.add_row(long_chinese, ProgressBar(total=100, completed=50, width=0))
    grid.add_row(
        short_chinese,
        ProgressBar(total=100, completed=50, width=col_bar_budget),
    )

    live_buf = io.StringIO()
    live_console = Console(
        file=live_buf,
        width=live_width,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        _environ={},
    )
    with Live(grid, console=live_console, auto_refresh=False) as live:
        live.refresh()

    frame_lines = [
        "".join(seg.text for seg in line)
        for line in live_console.render_lines(grid, live_console.options, pad=False)
    ]
    assert len(frame_lines) == 2
    assert all(cell_len(line) <= live_width for line in frame_lines)
    assert long_chinese in frame_lines[0]
    assert all(glyph not in frame_lines[0] for glyph in ("━", "╸", "╺"))
    assert short_chinese in frame_lines[1]
    assert "━" in frame_lines[1]
    assert (
        frame_lines[1].count("━")
        + frame_lines[1].count("╸")
        + frame_lines[1].count("╺")
        == col_bar_budget
    )

    # 3. Single-row Live + Table.grid with exact-zero budget max(0, width - cell_len(chinese_label) - 1) == 0.
    for pulse in (False, True):
        for no_wrap in (False, True):
            single_buf = io.StringIO()
            single_console = Console(
                file=single_buf,
                width=width,
                color_system="truecolor",
                force_terminal=True,
                legacy_windows=False,
                _environ={},
            )
            single_grid = Table.grid(padding=(0, 1))
            single_grid.add_column(no_wrap=no_wrap)
            single_grid.add_column()
            single_grid.add_row(
                chinese_label,
                ProgressBar(
                    total=100,
                    completed=50,
                    width=bar_width,
                    pulse=pulse,
                    animation_time=10,
                ),
            )
            with Live(single_grid, console=single_console, auto_refresh=False) as live:
                live.refresh()
            live_plain = Text.from_ansi(single_buf.getvalue()).plain
            assert all(glyph not in live_plain for glyph in ("━", "╸", "╺"))
            rendered_lines = [
                "".join(seg.text for seg in line)
                for line in single_console.render_lines(
                    single_grid, single_console.options, pad=False
                )
            ]
            if no_wrap:
                assert len(rendered_lines) == 1
                assert chinese_label in rendered_lines[0]
            assert all(cell_len(line) <= width for line in rendered_lines)
            assert all(
                glyph not in line
                for line in rendered_lines
                for glyph in ("━", "╸", "╺")
            )

    # 4. Stacked Live + Table.grid with exact-zero budget (bar receives full label width as max_width).
    stacked_buf = io.StringIO()
    stacked_console = Console(
        file=stacked_buf,
        width=width,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        _environ={},
    )
    stacked_grid = Table.grid()
    stacked_grid.add_row(chinese_label)
    stacked_grid.add_row(ProgressBar(total=100, completed=50, width=bar_width))
    with Live(stacked_grid, console=stacked_console, auto_refresh=False) as live:
        live.refresh()
    stacked_plain = Text.from_ansi(stacked_buf.getvalue()).plain
    assert chinese_label in stacked_plain
    assert all(glyph not in stacked_plain for glyph in ("━", "╸", "╺"))
    stacked_lines = [
        "".join(seg.text for seg in line)
        for line in stacked_console.render_lines(
            stacked_grid, stacked_console.options, pad=False
        )
    ]
    assert all(cell_len(line) <= width for line in stacked_lines)


def _render_truecolor_text(text: Text) -> str:
    """Render a Text renderable to a truecolor ANSI string."""
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=80,
        force_terminal=True,
        color_system="truecolor",
        legacy_windows=False,
        _environ={},
    )
    console.print(text, end="")
    return buf.getvalue()


def test_task_progress_column_markup_false_no_tag_leak() -> None:
    """TaskProgressColumn(markup=False) styles output via style= without leaking [progress.percentage]."""
    from rich.progress import Task, TaskID

    task = Task(TaskID(1), "任务", 100, 50, _get_time=lambda: 0.0)
    unknown_task = Task(TaskID(2), "未知", None, 0, _get_time=lambda: 0.0)

    default_col = TaskProgressColumn()
    no_markup_col = TaskProgressColumn(markup=False)
    assert default_col.markup is True
    assert no_markup_col.markup is False

    default_text = default_col.render(task)
    no_markup_text = no_markup_col.render(task)
    assert no_markup_text.plain == " 50%"
    assert "[progress.percentage]" not in no_markup_text.plain
    assert no_markup_text.style == "progress.percentage"
    assert _render_truecolor_text(no_markup_text) == "\x1b[35m 50%\x1b[0m"
    assert _render_truecolor_text(default_text) == "\x1b[35m 50%\x1b[0m"

    # text_format_no_percentage with closing-tag-like CJK text must not raise or leak.
    unknown_col = TaskProgressColumn(markup=False, text_format_no_percentage="[/未知]")
    unknown_text = unknown_col.render(unknown_task)
    assert unknown_text.plain == "[/未知]"
    assert unknown_text.style == "progress.percentage"

    # Explicit style= is no longer shadowed by an embedded [progress.percentage] markup tag.
    assert (
        _render_truecolor_text(TaskProgressColumn(style="cyan").render(task))
        == "\x1b[36m 50%\x1b[0m"
    )
    assert (
        _render_truecolor_text(
            TaskProgressColumn(markup=False, style="cyan").render(task)
        )
        == "\x1b[36m 50%\x1b[0m"
    )
    assert (
        _render_truecolor_text(
            TaskProgressColumn(
                text_format="[green]{task.percentage:>3.0f}%[/green]"
            ).render(task)
        )
        == "\x1b[32m 50%\x1b[0m"
    )
    assert (
        TaskProgressColumn(text_format="[{task.percentage:>3.0f}%]", markup=False)
        .render(task)
        .plain
        == "[ 50%]"
    )


def test_progress_console_markup_and_emoji_false_with_cjk_paths() -> None:
    """Progress honors Console(markup=False, emoji=False, emoji_variant=...) without leaking [progress.*]."""
    from rich.theme import Theme

    description = "[/tmp/报告.csv] :rocket:"

    # Console(markup=False) keeps brackets literal, still expands emoji (default emoji=True).
    buf_no_markup = io.StringIO()
    console_no_markup = Console(
        file=buf_no_markup,
        width=80,
        color_system=None,
        force_terminal=False,
        legacy_windows=False,
        markup=False,
        _environ={},
    )
    progress_no_markup = Progress(
        console=console_no_markup, get_time=lambda: 0.0, auto_refresh=False
    )
    progress_no_markup.add_task(description, total=100, completed=50)
    console_no_markup.print(progress_no_markup.get_renderable())
    out_no_markup = buf_no_markup.getvalue()
    assert "[/tmp/报告.csv] 🚀" in out_no_markup
    assert "50%" in out_no_markup
    assert "[progress.description]" not in out_no_markup
    assert "[progress.percentage]" not in out_no_markup

    # Console(markup=False, emoji=False) keeps both brackets and emoji shortcodes literal.
    buf_plain = io.StringIO()
    console_plain = Console(
        file=buf_plain,
        width=80,
        color_system=None,
        force_terminal=False,
        legacy_windows=False,
        markup=False,
        emoji=False,
        _environ={},
    )
    progress_plain = Progress(
        SpinnerColumn("dots", finished_text=Text("[/完成] :rocket:")),
        *Progress.get_default_columns(),
        console=console_plain,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    tid = progress_plain.add_task(description, total=100, completed=50)
    console_plain.print(progress_plain.get_renderable())
    progress_plain.update(tid, completed=100)
    console_plain.print(progress_plain.get_renderable())
    lines = buf_plain.getvalue().splitlines()
    assert len(lines) == 2
    assert description in lines[0]
    assert "50%" in lines[0]
    assert lines[1].startswith("[/完成] :rocket:")
    assert description in lines[1]
    assert "100%" in lines[1]
    assert "[progress." not in buf_plain.getvalue()

    # Console(markup=True, emoji=False) parses markup but leaves emoji shortcode literal.
    buf_no_emoji = io.StringIO()
    console_no_emoji = Console(
        file=buf_no_emoji,
        width=80,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        markup=True,
        emoji=False,
        _environ={},
    )
    progress_no_emoji = Progress(
        console=console_no_emoji, get_time=lambda: 0.0, auto_refresh=False
    )
    progress_no_emoji.add_task("[bold]报告[/bold] :rocket:", total=100, completed=50)
    console_no_emoji.print(progress_no_emoji.get_renderable())
    out_no_emoji = buf_no_emoji.getvalue()
    assert "\x1b[1m报告\x1b[0m :rocket:" in out_no_emoji
    assert "🚀" not in out_no_emoji

    # Console(emoji_variant="text") propagates emoji variant.
    buf_variant = io.StringIO()
    console_variant = Console(
        file=buf_variant,
        width=80,
        color_system=None,
        force_terminal=False,
        legacy_windows=False,
        emoji_variant="text",
        _environ={},
    )
    progress_variant = Progress(
        TextColumn("{task.description}"),
        console=console_variant,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    progress_variant.add_task(":rocket:", total=100, completed=50)
    console_variant.print(progress_variant.get_renderable())
    assert "\U0001f680\ufe0e" in buf_variant.getvalue()

    # Custom theme styles apply to both default TextColumn and TaskProgressColumn under markup=False.
    buf_themed = io.StringIO()
    console_themed = Console(
        file=buf_themed,
        width=80,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        markup=False,
        emoji=False,
        theme=Theme(
            {"progress.description": "bold blue", "progress.percentage": "green"}
        ),
        _environ={},
    )
    progress_themed = Progress(
        console=console_themed, get_time=lambda: 0.0, auto_refresh=False
    )
    progress_themed.add_task("[/tmp/报告.csv]", total=100, completed=50)
    console_themed.print(progress_themed.get_renderable())
    out_themed = buf_themed.getvalue()
    assert "\x1b[1;34m[/tmp/报告.csv]\x1b[0m" in out_themed
    assert "\x1b[32m 50%\x1b[0m" in out_themed
    assert "[progress." not in out_themed

    # TaskProgressColumn with indeterminate text_format_no_percentage also inherits Console flags.
    buf_indet = io.StringIO()
    console_indet = Console(
        file=buf_indet,
        width=80,
        color_system=None,
        force_terminal=False,
        legacy_windows=False,
        markup=False,
        emoji=False,
        _environ={},
    )
    progress_indet = Progress(
        TaskProgressColumn(text_format_no_percentage="[/未知] :hourglass:"),
        console=console_indet,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    progress_indet.add_task("t", total=None)
    console_indet.print(progress_indet.get_renderable())
    assert buf_indet.getvalue().strip() == "[/未知] :hourglass:"


def test_progress_explicit_text_column_markup_reuse_max_refresh_and_subclass() -> None:
    """Explicit markup= overrides Console, shared columns stay isolated, max_refresh and subclasses work."""
    from rich.progress import Task, TaskID

    # Explicit markup=True overrides Console(markup=False) while honoring emoji=False.
    buf_explicit_true = io.StringIO()
    c_no_markup = Console(
        file=buf_explicit_true,
        width=80,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        markup=False,
        emoji=False,
        _environ={},
    )
    p_explicit_true = Progress(
        TextColumn("[bold]{task.description}[/bold]", markup=True),
        console=c_no_markup,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    p_explicit_true.add_task("报告 :rocket:", total=100)
    c_no_markup.print(p_explicit_true.get_renderable())
    assert buf_explicit_true.getvalue() == "\x1b[1m报告 :rocket:\x1b[0m\n"

    # Explicit markup=False overrides Console(markup=True, emoji=True) and leaves emoji literal.
    buf_explicit_false = io.StringIO()
    c_markup = Console(
        file=buf_explicit_false,
        width=80,
        color_system=None,
        force_terminal=False,
        legacy_windows=False,
        markup=True,
        emoji=True,
        _environ={},
    )
    p_explicit_false = Progress(
        TextColumn("{task.description}", markup=False),
        console=c_markup,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    p_explicit_false.add_task("[/tmp/报告.csv] :rocket:", total=100)
    c_markup.print(p_explicit_false.get_renderable())
    assert buf_explicit_false.getvalue() == "[/tmp/报告.csv] :rocket:\n"

    # Shared default TextColumn has no cross-talk between consoles or standalone render().
    shared = TextColumn("{task.description}")
    assert shared.markup is True
    buf_a, buf_b = io.StringIO(), io.StringIO()
    ca = Console(
        file=buf_a,
        width=80,
        color_system=None,
        force_terminal=False,
        legacy_windows=False,
        markup=False,
        emoji=False,
        _environ={},
    )
    cb = Console(
        file=buf_b,
        width=80,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        markup=True,
        emoji=False,
        _environ={},
    )
    pa = Progress(shared, console=ca, get_time=lambda: 0.0, auto_refresh=False)
    pb = Progress(shared, console=cb, get_time=lambda: 0.0, auto_refresh=False)
    pa.add_task("[/tmp/报告.csv]", total=100)
    pb.add_task("[bold]报告[/bold]", total=100)
    ca.print(pa.get_renderable())
    cb.print(pb.get_renderable())
    assert buf_a.getvalue() == "[/tmp/报告.csv]\n"
    assert buf_b.getvalue() == "\x1b[1m报告\x1b[0m\n"
    assert shared.markup is True
    standalone = shared.render(
        Task(TaskID(1), "[bold]独立[/bold]", 100, 0, _get_time=lambda: 0.0)
    )
    assert standalone.plain == "独立"

    # Post-init mutation col.markup = False disables markup even on Console(markup=True).
    shared.markup = False
    buf_mut = io.StringIO()
    c_mut = Console(
        file=buf_mut,
        width=80,
        color_system=None,
        force_terminal=False,
        legacy_windows=False,
        markup=True,
        _environ={},
    )
    p_mut = Progress(shared, console=c_mut, get_time=lambda: 0.0, auto_refresh=False)
    p_mut.add_task("[/tmp/报告.csv]", total=100)
    c_mut.print(p_mut.get_renderable())
    assert buf_mut.getvalue() == "[/tmp/报告.csv]\n"

    # max_refresh cache is honored under Console(markup=False).
    now = 0.0

    def clock() -> float:
        return now

    throttled = TextColumn("{task.description}")
    throttled.max_refresh = 3.0
    buf_th = io.StringIO()
    c_th = Console(
        file=buf_th,
        width=80,
        color_system=None,
        force_terminal=False,
        legacy_windows=False,
        markup=False,
        _environ={},
    )
    p_th = Progress(throttled, console=c_th, get_time=clock, auto_refresh=False)
    tid = p_th.add_task("[/第0帧]", total=100)
    c_th.print(p_th.get_renderable())
    now = 1.0
    p_th.update(tid, description="[/第1帧]")
    c_th.print(p_th.get_renderable())
    now = 4.0
    p_th.update(tid, description="[/第4帧]")
    c_th.print(p_th.get_renderable())
    assert buf_th.getvalue().splitlines() == ["[/第0帧]", "[/第0帧]", "[/第4帧]"]

    # Custom TextColumn subclass overriding render() keeps its override invoked.
    class CustomTextColumn(TextColumn):
        def render(self, task: Task) -> Text:
            return Text(f"custom:{task.description}")

    buf_sub = io.StringIO()
    c_sub = Console(
        file=buf_sub,
        width=80,
        color_system=None,
        force_terminal=False,
        legacy_windows=False,
        markup=False,
        _environ={},
    )
    p_sub = Progress(
        CustomTextColumn("{task.description}"),
        console=c_sub,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    p_sub.add_task("[/tmp/报告.csv]", total=100)
    c_sub.print(p_sub.get_renderable())
    assert buf_sub.getvalue() == "custom:[/tmp/报告.csv]\n"


def test_track_wrap_file_and_open_honor_console_markup_and_emoji_false(
    tmp_path: object,
) -> None:
    """track(), wrap_file(), and rich.progress.open() honor Console(markup=False, emoji=False)."""
    from pathlib import Path

    import rich.progress as rp

    description = "[/tmp/报告.csv] :rocket:"

    def make_console() -> tuple[io.StringIO, Console]:
        buf = io.StringIO()
        return buf, Console(
            file=buf,
            width=100,
            color_system=None,
            force_terminal=False,
            legacy_windows=False,
            markup=False,
            emoji=False,
            _environ={},
        )

    buf_track, c_track = make_console()
    assert list(
        rp.track(
            [1, 2],
            description=description,
            console=c_track,
            auto_refresh=False,
            get_time=lambda: 0.0,
        )
    ) == [1, 2]
    assert description in buf_track.getvalue()
    assert "[progress." not in buf_track.getvalue()

    buf_wrap, c_wrap = make_console()
    with rp.wrap_file(
        io.BytesIO(b"hello"),
        total=5,
        description=description,
        console=c_wrap,
        auto_refresh=False,
        get_time=lambda: 0.0,
    ) as reader:
        assert reader.read() == b"hello"
    assert description in buf_wrap.getvalue()
    assert "[progress." not in buf_wrap.getvalue()

    assert isinstance(tmp_path, Path)
    sample = tmp_path / "报告.csv"
    sample.write_text("列1,列2\n1,2\n", encoding="utf-8")
    buf_open, c_open = make_console()
    with rp.open(
        sample,
        "r",
        encoding="utf-8",
        description=description,
        console=c_open,
        auto_refresh=False,
        get_time=lambda: 0.0,
    ) as text_reader:
        assert "列1,列2" in text_reader.read()
    assert description in buf_open.getvalue()
    assert "[progress." not in buf_open.getvalue()


def test_text_and_task_progress_column_post_init_markup_mutation() -> None:
    """Post-init col.markup = True / False / None works consistently across TextColumn, TaskProgressColumn, and subclasses."""
    from rich.progress import Task, TaskID

    def make_console(
        *, markup: bool, emoji: bool, color: bool = False
    ) -> tuple[io.StringIO, Console]:
        buf = io.StringIO()
        return buf, Console(
            file=buf,
            width=80,
            color_system="truecolor" if color else None,
            force_terminal=color,
            legacy_windows=False,
            markup=markup,
            emoji=emoji,
            _environ={},
        )

    # 1. Default TextColumn -> post-init col.markup = True overrides Console(markup=False) while honoring emoji=False.
    col = TextColumn("[bold]{task.description}[/bold]")
    assert col.markup is True
    col.markup = True
    assert col.markup is True
    buf1, c1 = make_console(markup=False, emoji=False, color=True)
    p1 = Progress(col, console=c1, get_time=lambda: 0.0, auto_refresh=False)
    p1.add_task("报告 :rocket:", total=100)
    c1.print(p1.get_renderable())
    assert buf1.getvalue() == "\x1b[1m报告 :rocket:\x1b[0m\n"

    # 2. Resetting col.markup = None reverts to inheriting Console(markup=False, emoji=False).
    col.markup = None
    assert col.markup is True
    buf2, c2 = make_console(markup=False, emoji=False, color=False)
    p2 = Progress(col, console=c2, get_time=lambda: 0.0, auto_refresh=False)
    p2.add_task("[/path/中文] :rocket:", total=100)
    c2.print(p2.get_renderable())
    assert buf2.getvalue() == "[bold][/path/中文] :rocket:[/bold]\n"

    # 3. TextColumn(..., markup=False) -> post-init col.markup = None inherits Console and defaults True standalone.
    col_inherit = TextColumn("{task.description}", markup=False)
    assert col_inherit.markup is False
    col_inherit.markup = None
    assert col_inherit.markup is True

    buf3a, c3a = make_console(markup=True, emoji=False, color=True)
    p3a = Progress(col_inherit, console=c3a, get_time=lambda: 0.0, auto_refresh=False)
    p3a.add_task("[bold]报告[/bold] :rocket:", total=100)
    c3a.print(p3a.get_renderable())
    assert buf3a.getvalue() == "\x1b[1m报告\x1b[0m :rocket:\n"

    buf3b, c3b = make_console(markup=False, emoji=True, color=False)
    p3b = Progress(col_inherit, console=c3b, get_time=lambda: 0.0, auto_refresh=False)
    p3b.add_task("[/path/中文] :rocket:", total=100)
    c3b.print(p3b.get_renderable())
    assert buf3b.getvalue() == "[/path/中文] 🚀\n"

    standalone_task = Task(
        TaskID(7), "[bold]独立[/bold] :rocket:", 100, 0, _get_time=lambda: 0.0
    )
    standalone_text = col_inherit.render(standalone_task)
    assert standalone_text.plain == "独立 🚀"

    # 4. Mutating default column on Progress(console=Console(markup=False)) enables markup.
    buf4, c4 = make_console(markup=False, emoji=False, color=True)
    p4 = Progress(console=c4, get_time=lambda: 0.0, auto_refresh=False)
    first_col = p4.columns[0]
    assert isinstance(first_col, TextColumn)
    first_col.markup = True
    p4.add_task("[bold]默认列报告[/bold]", total=100, completed=50)
    c4.print(p4.get_renderable())
    assert "\x1b[1m默认列报告\x1b[0m" in buf4.getvalue()

    # 5. Subclass setting self.markup = True in __init__ overrides Console(markup=False).
    class AlwaysMarkupTextColumn(TextColumn):
        def __init__(self, text_format: str) -> None:
            super().__init__(text_format)
            self.markup = True

    buf5, c5 = make_console(markup=False, emoji=False, color=True)
    p5 = Progress(
        AlwaysMarkupTextColumn("[bold]{task.description}[/bold]"),
        console=c5,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    p5.add_task("子类报告", total=100)
    c5.print(p5.get_renderable())
    assert buf5.getvalue() == "\x1b[1m子类报告\x1b[0m\n"

    # 6. TaskProgressColumn post-init markup = True / False / None.
    tpc = TaskProgressColumn(text_format_no_percentage="[bold]未知[/bold] :rocket:")
    tpc.markup = True
    buf6a, c6a = make_console(markup=False, emoji=False, color=True)
    p6a = Progress(tpc, console=c6a, get_time=lambda: 0.0, auto_refresh=False)
    p6a.add_task("t", total=None)
    c6a.print(p6a.get_renderable())
    assert buf6a.getvalue() == "\x1b[1;35m未知\x1b[0m\x1b[35m :rocket:\x1b[0m\n"

    tpc.markup = False
    buf6b, c6b = make_console(markup=True, emoji=True, color=False)
    p6b = Progress(tpc, console=c6b, get_time=lambda: 0.0, auto_refresh=False)
    p6b.add_task("t", total=None)
    c6b.print(p6b.get_renderable())
    assert buf6b.getvalue() == "[bold]未知[/bold] :rocket:\n"

    tpc.markup = None
    buf6c, c6c = make_console(markup=False, emoji=True, color=False)
    p6c = Progress(tpc, console=c6c, get_time=lambda: 0.0, auto_refresh=False)
    p6c.add_task("t", total=None)
    c6c.print(p6c.get_renderable())
    assert buf6c.getvalue() == "[bold]未知[/bold] 🚀\n"


def test_max_refresh_cache_no_crosstalk_across_console_modes_standalone_and_markup() -> (
    None
):
    """max_refresh cache isolates differing Console modes, standalone col(task), and col.markup mutations."""
    from rich.emoji import EmojiVariant
    from rich.errors import MarkupError
    from rich.progress import Task, TaskID

    def make_console(
        *,
        markup: bool = True,
        emoji: bool = True,
        emoji_variant: EmojiVariant | None = None,
        color: bool = False,
    ) -> tuple[io.StringIO, Console]:
        buf = io.StringIO()
        return buf, Console(
            file=buf,
            width=80,
            color_system="truecolor" if color else None,
            force_terminal=color,
            legacy_windows=False,
            markup=markup,
            emoji=emoji,
            emoji_variant=emoji_variant,
            _environ={},
        )

    # 1. Shared TextColumn(max_refresh=3.0) across Console(markup=False, emoji=False) and Console(markup=True, emoji=True) in both orders.
    shared = TextColumn("{task.description}")
    shared.max_refresh = 3.0
    buf_plain, c_plain = make_console(markup=False, emoji=False)
    buf_rich, c_rich = make_console(markup=True, emoji=True, color=True)
    p_plain = Progress(
        shared, console=c_plain, get_time=lambda: 0.0, auto_refresh=False
    )
    p_rich = Progress(shared, console=c_rich, get_time=lambda: 0.0, auto_refresh=False)
    p_plain.add_task("[bold]报告[/bold] :rocket:", total=100)  # TaskID(0), completed=0
    p_rich.add_task("[bold]报告[/bold] :rocket:", total=100)  # TaskID(0), completed=0

    # Plain first -> Rich second must NOT reuse unparsed literal Text.
    c_plain.print(p_plain.get_renderable())
    c_rich.print(p_rich.get_renderable())
    assert buf_plain.getvalue() == "[bold]报告[/bold] :rocket:\n"
    assert buf_rich.getvalue() == "\x1b[1m报告\x1b[0m 🚀\n"

    # Rich already cached -> Plain next must NOT reuse parsed bold/emoji Text.
    buf_plain.seek(0)
    buf_plain.truncate(0)
    c_plain.print(p_plain.get_renderable())
    assert buf_plain.getvalue() == "[bold]报告[/bold] :rocket:\n"

    # 2. Differing emoji / emoji_variant modes on shared max_refresh TextColumn.
    var_col = TextColumn("{task.description}")
    var_col.max_refresh = 3.0
    buf_v_none, c_v_none = make_console(markup=False, emoji=True, emoji_variant=None)
    buf_v_text, c_v_text = make_console(markup=False, emoji=True, emoji_variant="text")
    buf_v_emoji, c_v_emoji = make_console(
        markup=False, emoji=True, emoji_variant="emoji"
    )
    buf_v_off, c_v_off = make_console(markup=False, emoji=False, emoji_variant="text")
    for c_item, b_item, expected in [
        (c_v_none, buf_v_none, "[/path/中文] \U0001f680\n"),
        (c_v_text, buf_v_text, "[/path/中文] \U0001f680\ufe0e\n"),
        (c_v_emoji, buf_v_emoji, "[/path/中文] \U0001f680\ufe0f\n"),
        (c_v_off, buf_v_off, "[/path/中文] :rocket:\n"),
    ]:
        prog = Progress(
            var_col, console=c_item, get_time=lambda: 0.0, auto_refresh=False
        )
        prog.add_task("[/path/中文] :rocket:", total=100)
        c_item.print(prog.get_renderable())
        assert b_item.getvalue() == expected

    # 3. Same Task rendered via Progress(Console(markup=False, emoji=False)) and standalone col(task) in both directions.
    solo_col = TextColumn("{task.description}")
    solo_col.max_refresh = 3.0
    task = Task(
        TaskID(0), "[bold]中文任务[/bold] :rocket:", 100, 0, _get_time=lambda: 0.0
    )
    buf_s, c_s = make_console(markup=False, emoji=False)
    p_s = Progress(solo_col, console=c_s, get_time=lambda: 0.0, auto_refresh=False)

    c_s.print(p_s.make_tasks_table([task]))
    assert buf_s.getvalue() == "[bold]中文任务[/bold] :rocket:\n"
    standalone_after_progress = solo_col(task)
    assert isinstance(standalone_after_progress, Text)
    assert standalone_after_progress.plain == "中文任务 🚀"

    # Reverse: standalone already cached -> Progress(markup=False, emoji=False) must NOT reuse parsed Text.
    buf_s.seek(0)
    buf_s.truncate(0)
    c_s.print(p_s.make_tasks_table([task]))
    assert buf_s.getvalue() == "[bold]中文任务[/bold] :rocket:\n"

    # 4. Single Progress with max_refresh mutating col.markup while completed == 0 and t < max_refresh.
    now = 0.0

    def clock() -> float:
        return now

    mut_col = TextColumn("[bold]{task.description}[/bold]")
    mut_col.max_refresh = 3.0
    buf_m, c_m = make_console(markup=False, emoji=True, color=True)
    p_m = Progress(mut_col, console=c_m, get_time=clock, auto_refresh=False)
    tid = p_m.add_task("报告 :rocket:", total=100)

    # t=0.0, markup=None on Console(markup=False, emoji=True) -> literal brackets, expanded emoji.
    c_m.print(p_m.get_renderable())
    # t=0.5, same mode -> cache hit despite description update.
    now = 0.5
    p_m.update(tid, description="新报告 :rocket:")
    c_m.print(p_m.get_renderable())
    # t=1.0, col.markup = True -> invalidates cache, parses markup + expands emoji with updated description.
    now = 1.0
    mut_col.markup = True
    c_m.print(p_m.get_renderable())
    # t=1.5, col.markup = False -> invalidates cache, literal brackets + literal emoji.
    now = 1.5
    mut_col.markup = False
    c_m.print(p_m.get_renderable())
    # t=2.0, col.markup = None -> invalidates cache, literal brackets + expanded emoji.
    now = 2.0
    mut_col.markup = None
    c_m.print(p_m.get_renderable())

    assert buf_m.getvalue().splitlines() == [
        "[bold]报告 🚀[/bold]",
        "[bold]报告 🚀[/bold]",
        "\x1b[1m新报告 🚀\x1b[0m",
        "[bold]新报告 :rocket:[/bold]",
        "[bold]新报告 🚀[/bold]",
    ]

    # 5. Standalone col(task) with max_refresh invalidates on col.markup mutation and still caches when unchanged.
    s_now = 0.0
    s_col = TextColumn("{task.description}")
    s_col.max_refresh = 3.0
    s_task = Task(
        TaskID(3), "[bold]第0帧[/bold] :rocket:", 100, 0, _get_time=lambda: s_now
    )
    r0 = s_col(s_task)
    assert isinstance(r0, Text) and r0.plain == "第0帧 🚀"
    s_now = 1.0
    s_task.description = "[bold]第1帧[/bold] :rocket:"
    r1 = s_col(s_task)
    assert isinstance(r1, Text) and r1.plain == "第0帧 🚀"  # cache hit
    s_col.markup = False
    r2 = s_col(s_task)
    assert isinstance(r2, Text) and r2.plain == "[bold]第1帧[/bold] :rocket:"
    s_col.markup = None
    r3 = s_col(s_task)
    assert isinstance(r3, Text) and r3.plain == "第1帧 🚀"

    # 6. Shared TaskProgressColumn with max_refresh across differing Console modes.
    tpc = TaskProgressColumn(text_format_no_percentage="[bold]未知[/bold] :rocket:")
    tpc.max_refresh = 3.0
    buf_tp_plain, c_tp_plain = make_console(markup=False, emoji=False)
    buf_tp_rich, c_tp_rich = make_console(markup=True, emoji=True, color=True)
    p_tp_plain = Progress(
        tpc, console=c_tp_plain, get_time=lambda: 0.0, auto_refresh=False
    )
    p_tp_rich = Progress(
        tpc, console=c_tp_rich, get_time=lambda: 0.0, auto_refresh=False
    )
    p_tp_plain.add_task("t", total=None)
    p_tp_rich.add_task("t", total=None)
    c_tp_plain.print(p_tp_plain.get_renderable())
    c_tp_rich.print(p_tp_rich.get_renderable())
    assert buf_tp_plain.getvalue() == "[bold]未知[/bold] :rocket:\n"
    assert buf_tp_rich.getvalue() == "\x1b[1;35m未知\x1b[0m\x1b[35m 🚀\x1b[0m\n"

    # 7. Cache hygiene: _render_mode_cache stores only primitive tuples, matches _renderable_cache keys,
    #    clears when _renderable_cache is cleared, and stays clean if render raises MarkupError.
    assert set(shared._render_mode_cache.keys()) == set(shared._renderable_cache.keys())
    assert all(
        not isinstance(val, Console)
        for mode_tuple in shared._render_mode_cache.values()
        for val in mode_tuple
    )
    err_col = TextColumn("{task.description}")
    err_col.max_refresh = 3.0
    buf_ok, c_ok = make_console(markup=False, emoji=False)
    buf_err, c_err = make_console(markup=True, emoji=False)
    p_ok = Progress(err_col, console=c_ok, get_time=lambda: 0.0, auto_refresh=False)
    p_err = Progress(err_col, console=c_err, get_time=lambda: 0.0, auto_refresh=False)
    p_ok.add_task("[/非法标签]", total=100)
    p_err.add_task("[/非法标签]", total=100)
    c_ok.print(p_ok.get_renderable())
    assert buf_ok.getvalue() == "[/非法标签]\n"
    with pytest.raises(MarkupError):
        p_err.get_renderable()
    assert TaskID(0) not in err_col._renderable_cache
    assert TaskID(0) not in err_col._render_mode_cache
    err_col._renderable_cache.clear()
    c_ok.print(p_ok.get_renderable())
    assert set(err_col._render_mode_cache.keys()) == set(
        err_col._renderable_cache.keys()
    )


class _CP65001StringIO(io.StringIO):
    """Cross-platform StringIO advertising Windows UTF-8 codepage cp65001."""

    _encoding: str = "cp65001"

    @property
    def encoding(self) -> str:
        return self._encoding

    @encoding.setter
    def encoding(self, value: str) -> None:
        self._encoding = value


def test_task_progress_column_render_speed_ascii_only_and_default() -> None:
    """TaskProgressColumn.render_speed keeps Unicode by default and emits pure ASCII with ascii_only=True."""
    from rich.progress import Task, TaskID

    cases: list[tuple[float | None, str, str]] = [
        (None, "", ""),
        (0.0, "0.0 it/s", "0.0 it/s"),
        (5.0, "5.0 it/s", "5.0 it/s"),
        (999.9, "999.9 it/s", "999.9 it/s"),
        (1_000.0, "1.0×10³ it/s", "1.0x10^3 it/s"),
        (5_000.0, "5.0×10³ it/s", "5.0x10^3 it/s"),
        (5_000_000.0, "5.0×10⁶ it/s", "5.0x10^6 it/s"),
        (8_888_888.0, "8.9×10⁶ it/s", "8.9x10^6 it/s"),
        (5e9, "5.0×10⁹ it/s", "5.0x10^9 it/s"),
        (5e12, "5.0×10¹² it/s", "5.0x10^12 it/s"),
        (5e15, "5000.0×10¹² it/s", "5000.0x10^12 it/s"),
    ]
    for speed, expected_unicode, expected_ascii in cases:
        default_text = TaskProgressColumn.render_speed(speed)
        explicit_unicode = TaskProgressColumn.render_speed(speed, ascii_only=False)
        ascii_text = TaskProgressColumn.render_speed(speed, ascii_only=True)

        assert default_text.plain == expected_unicode
        assert explicit_unicode.plain == expected_unicode
        assert ascii_text.plain == expected_ascii
        assert ascii_text.plain.isascii()
        assert default_text.style == "progress.percentage"
        assert ascii_text.style == "progress.percentage"

    col = TaskProgressColumn(show_speed=True)
    task = Task(
        TaskID(1),
        "中文任务",
        total=None,
        completed=0,
        finished_speed=5_000.0,
        _get_time=lambda: 0.0,
    )
    rendered = col.render(task)
    called = col(task)
    assert rendered.plain == "5.0×10³ it/s"
    assert isinstance(called, Text) and called.plain == "5.0×10³ it/s"


@pytest.mark.parametrize(
    "encoding,description,speed,expected",
    [
        ("gbk", "正在处理中文任务", None, ""),
        ("gbk", "正在处理中文任务", 5.0, "5.0 it/s"),
        ("gbk", "正在处理中文任务", 5_000.0, "5.0x10^3 it/s"),
        ("gbk", "正在处理中文任务", 5_000_000.0, "5.0x10^6 it/s"),
        ("gbk", "正在处理中文任务", 5e9, "5.0x10^9 it/s"),
        ("gbk", "正在处理中文任务", 5e12, "5.0x10^12 it/s"),
        ("gbk", "正在处理中文任务", 5e15, "5000.0x10^12 it/s"),
        ("cp936", "中文同步", 5_000.0, "5.0x10^3 it/s"),
        ("cp936", "中文同步", 5_000_000.0, "5.0x10^6 it/s"),
        ("cp936", "中文同步", 5e9, "5.0x10^9 it/s"),
        ("cp936", "中文同步", 5e12, "5.0x10^12 it/s"),
        ("cp1252", "Processing", 5_000.0, "5.0x10^3 it/s"),
        ("cp1252", "Processing", 8_888_888.0, "8.9x10^6 it/s"),
        ("cp1252", "Processing", 5e9, "5.0x10^9 it/s"),
        ("cp1252", "Processing", 5e12, "5.0x10^12 it/s"),
        ("ascii", "Processing", 5_000.0, "5.0x10^3 it/s"),
        ("ascii", "Processing", 8_888_888.0, "8.9x10^6 it/s"),
        ("ascii", "Processing", 5e9, "5.0x10^9 it/s"),
        ("ascii", "Processing", 5e12, "5.0x10^12 it/s"),
        ("utf-8", "正在处理中文任务", 5_000.0, "5.0×10³ it/s"),
        ("utf-8", "正在处理中文任务", 8_888_888.0, "8.9×10⁶ it/s"),
        ("cp65001", "正在处理中文任务", 5_000.0, "5.0×10³ it/s"),
        ("cp65001", "正在处理中文任务", 8_888_888.0, "8.9×10⁶ it/s"),
    ],
)
def test_task_progress_column_speed_encoding_fallback(
    encoding: str, description: str, speed: float | None, expected: str
) -> None:
    """TaskProgressColumn(show_speed=True) falls back to ASCII suffixes on non-UTF-8 encodings and preserves UTF-8/cp65001."""
    now = 0.0

    def clock() -> float:
        return now

    if encoding == "cp65001":
        cp_buf = _CP65001StringIO()
        console = Console(
            file=cp_buf,
            width=80,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        raw: io.BytesIO | None = None
        wrapper: io.TextIOWrapper | None = None
    else:
        raw = io.BytesIO()
        wrapper = io.TextIOWrapper(raw, encoding=encoding, errors="strict")
        console = Console(
            file=wrapper,
            width=80,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        cp_buf = None

    progress = Progress(
        TextColumn("{task.description}"),
        TaskProgressColumn(show_speed=True),
        console=console,
        get_time=clock,
        auto_refresh=False,
    )
    task_id = progress.add_task(description, total=None)
    if speed is not None:
        now = 1.0
        progress.advance(task_id, 1)
        now = 2.0
        progress.advance(task_id, speed)
    console.print(progress.get_renderable())

    if wrapper is not None and raw is not None:
        wrapper.flush()
        output = raw.getvalue().decode(encoding)
    else:
        assert cp_buf is not None
        output = cp_buf.getvalue()

    assert description in output
    if expected:
        assert expected in output
    else:
        assert "it/s" not in output
    if encoding not in ("utf-8", "cp65001"):
        assert "×" not in output


@pytest.mark.parametrize(
    "encoding,description,step,expected",
    [
        ("gbk", "正在处理中文数据", 0.0002, "5.0x10^3 it/s"),
        ("cp936", "正在处理中文数据", 0.0002, "5.0x10^3 it/s"),
        ("cp1252", "Processing", 0.0000002, "5.0x10^6 it/s"),
        ("ascii", "Processing", 0.0002, "5.0x10^3 it/s"),
        ("utf-8", "正在处理中文数据", 0.0002, "5.0×10³ it/s"),
        ("cp65001", "正在处理中文数据", 0.0002, "5.0×10³ it/s"),
    ],
)
def test_track_unsized_generator_high_speed_encodings(
    encoding: str, description: str, step: float, expected: str
) -> None:
    """rich.progress.track() on an unsized generator never raises UnicodeEncodeError at high speeds."""
    import rich.progress as rp

    now = 0.0

    def clock() -> float:
        return now

    if encoding == "cp65001":
        cp_buf: _CP65001StringIO | None = _CP65001StringIO()
        raw: io.BytesIO | None = None
        wrapper: io.TextIOWrapper | None = None
        console = Console(
            file=cp_buf,
            width=80,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
    else:
        cp_buf = None
        raw = io.BytesIO()
        wrapper = io.TextIOWrapper(raw, encoding=encoding, errors="strict")
        console = Console(
            file=wrapper,
            width=80,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
    items: list[int] = []
    for index, value in enumerate(
        rp.track(
            (n for n in range(5)),
            description=description,
            console=console,
            auto_refresh=False,
            get_time=clock,
        ),
        start=1,
    ):
        items.append(value)
        now = index * step

    if wrapper is not None and raw is not None:
        wrapper.flush()
        output = raw.getvalue().decode(encoding)
    else:
        assert cp_buf is not None
        output = cp_buf.getvalue()

    assert items == [0, 1, 2, 3, 4]
    assert description in output
    assert expected in output
    if encoding not in ("utf-8", "cp65001"):
        assert "×" not in output


def test_task_progress_column_speed_max_refresh_cache_and_subclasses() -> None:
    """max_refresh cache isolates UTF-8, GBK, and standalone TaskProgressColumn speed renders, including markup=False."""
    from rich.progress import Task, TaskID

    now = 0.0

    def clock() -> float:
        return now

    def make_gbk_console() -> tuple[io.BytesIO, io.TextIOWrapper, Console]:
        raw = io.BytesIO()
        wrapper = io.TextIOWrapper(raw, encoding="gbk", errors="strict")
        console = Console(
            file=wrapper,
            width=80,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        return raw, wrapper, console

    def make_utf8_console() -> tuple[io.StringIO, Console]:
        buf = io.StringIO()
        console = Console(
            file=buf,
            width=80,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        return buf, console

    for markup_setting in (None, False):
        col = TaskProgressColumn(show_speed=True, markup=markup_setting)
        col.max_refresh = 60.0
        now = 0.0
        task = Task(
            TaskID(0),
            "中文任务",
            total=None,
            completed=0,
            finished_speed=5_000.0,
            _get_time=clock,
        )

        buf_utf8, c_utf8 = make_utf8_console()
        raw_gbk, wrap_gbk, c_gbk = make_gbk_console()
        p_utf8 = Progress(col, console=c_utf8, get_time=clock, auto_refresh=False)
        p_gbk = Progress(col, console=c_gbk, get_time=clock, auto_refresh=False)

        # UTF-8 first -> GBK second -> UTF-8 third -> GBK fourth -> standalone fifth -> GBK sixth.
        c_utf8.print(p_utf8.make_tasks_table([task]))
        c_gbk.print(p_gbk.make_tasks_table([task]))
        c_utf8.print(p_utf8.make_tasks_table([task]))
        c_gbk.print(p_gbk.make_tasks_table([task]))
        standalone = col(task)
        assert isinstance(standalone, Text) and standalone.plain == "5.0×10³ it/s"
        c_gbk.print(p_gbk.make_tasks_table([task]))

        # Same GBK mode within max_refresh remains a cache hit.
        now = 1.0
        task.finished_speed = 9_000.0
        c_gbk.print(p_gbk.make_tasks_table([task]))

        wrap_gbk.flush()
        assert buf_utf8.getvalue().splitlines() == ["5.0×10³ it/s", "5.0×10³ it/s"]
        assert raw_gbk.getvalue().decode("gbk").splitlines() == [
            "5.0x10^3 it/s",
            "5.0x10^3 it/s",
            "5.0x10^3 it/s",
            "5.0x10^3 it/s",
        ]
        assert set(col._render_mode_cache.keys()) == set(col._renderable_cache.keys())
        assert all(
            not isinstance(val, Console)
            for mode_tuple in col._render_mode_cache.values()
            for val in mode_tuple
        )

    # Subclass overriding legacy 1-arg render_speed still works on UTF-8, and ascii_only-aware subclass receives ascii_only=True on GBK.
    def _legacy_render_speed(
        cls: type[TaskProgressColumn], speed: float | None
    ) -> Text:
        return Text("" if speed is None else f"{speed:.0f} ops/s")

    class LegacySpeedColumn(TaskProgressColumn):
        pass

    setattr(LegacySpeedColumn, "render_speed", classmethod(_legacy_render_speed))

    class AsciiAwareSpeedColumn(TaskProgressColumn):
        @classmethod
        def render_speed(cls, speed: float | None, *, ascii_only: bool = False) -> Text:
            if speed is None:
                return Text("")
            tag = "ascii" if ascii_only else "unicode"
            return Text(f"{speed:.0f} ({tag})")

    task_sub = Task(
        TaskID(2),
        "任务",
        total=None,
        completed=1,
        finished_speed=5_000.0,
        _get_time=lambda: 0.0,
    )
    buf_legacy, c_legacy = make_utf8_console()
    p_legacy = Progress(
        LegacySpeedColumn(show_speed=True),
        console=c_legacy,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    c_legacy.print(p_legacy.make_tasks_table([task_sub]))
    assert buf_legacy.getvalue() == "5000 ops/s\n"

    raw_aware, wrap_aware, c_aware = make_gbk_console()
    p_aware = Progress(
        AsciiAwareSpeedColumn(show_speed=True),
        console=c_aware,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    c_aware.print(p_aware.make_tasks_table([task_sub]))
    wrap_aware.flush()
    assert raw_aware.getvalue().decode("gbk").splitlines() == ["5000 (ascii)"]


@pytest.mark.parametrize("encoding", ["gbk", "cp936", "cp1252", "ascii", "utf-8"])
@pytest.mark.parametrize(
    "speed,expected",
    [
        (None, ""),
        (50.0, "50 ops/s"),
        (5_000.0, "5000 ops/s"),
    ],
)
def test_task_progress_column_legacy_render_speed_encodings(
    encoding: str, speed: float | None, expected: str
) -> None:
    """Legacy 1-arg TaskProgressColumn.render_speed(cls, speed) subclasses do not raise TypeError on ascii_only consoles."""
    from rich.progress import Task, TaskID

    def _legacy_render_speed(
        cls: type[TaskProgressColumn], value: float | None
    ) -> Text:
        return Text("" if value is None else f"{value:.0f} ops/s")

    class LegacySpeedColumn(TaskProgressColumn):
        pass

    setattr(LegacySpeedColumn, "render_speed", classmethod(_legacy_render_speed))

    raw = io.BytesIO()
    wrapper = io.TextIOWrapper(raw, encoding=encoding, errors="strict")
    console = Console(
        file=wrapper,
        width=80,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    task = Task(
        TaskID(1),
        "task",
        total=None,
        completed=0,
        finished_speed=speed,
        _get_time=lambda: 0.0,
    )
    progress = Progress(
        LegacySpeedColumn(show_speed=True),
        console=console,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    console.print(progress.make_tasks_table([task]))
    wrapper.flush()
    assert [line.strip() for line in raw.getvalue().decode(encoding).splitlines()] == [
        expected
    ]


def test_task_progress_column_render_speed_override_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """render_speed dispatch handles staticmethod, instance method, kwargs, pos-or-kw, inherited, and propagates internal TypeErrors."""
    from rich.progress import Task, TaskID

    def render_on(column: TaskProgressColumn, encoding: str, task: Task) -> str:
        raw = io.BytesIO()
        wrapper = io.TextIOWrapper(raw, encoding=encoding, errors="strict")
        console = Console(
            file=wrapper,
            width=80,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        progress = Progress(
            column,
            console=console,
            get_time=lambda: 0.0,
            auto_refresh=False,
        )
        console.print(progress.make_tasks_table([task]))
        wrapper.flush()
        return raw.getvalue().decode(encoding).rstrip("\r\n")

    task = Task(
        TaskID(3),
        "任务",
        total=None,
        completed=1,
        finished_speed=5_000.0,
        _get_time=lambda: 0.0,
    )

    def _static_legacy(speed: float | None) -> Text:
        return Text("" if speed is None else f"{speed:.0f} static")

    class StaticLegacyColumn(TaskProgressColumn):
        pass

    setattr(StaticLegacyColumn, "render_speed", staticmethod(_static_legacy))

    def _instance_legacy(self: TaskProgressColumn, speed: float | None) -> Text:
        return Text("" if speed is None else f"{speed:.0f} inst")

    class InstanceLegacyColumn(TaskProgressColumn):
        pass

    setattr(InstanceLegacyColumn, "render_speed", _instance_legacy)

    def _pos_only(
        cls: type[TaskProgressColumn], speed: float | None, ascii_only: bool = False, /
    ) -> Text:
        return Text("" if speed is None else f"{speed:.0f} posonly({ascii_only})")

    class PosOnlyColumn(TaskProgressColumn):
        pass

    setattr(PosOnlyColumn, "render_speed", classmethod(_pos_only))

    def _first_arg_ascii_only(
        cls: type[TaskProgressColumn], ascii_only: float | None
    ) -> Text:
        return Text("" if ascii_only is None else f"{ascii_only:.0f} named")

    class FirstArgAsciiOnlyColumn(TaskProgressColumn):
        pass

    setattr(FirstArgAsciiOnlyColumn, "render_speed", classmethod(_first_arg_ascii_only))

    class KwargsSpeedColumn(TaskProgressColumn):
        @classmethod
        def render_speed(cls, speed: float | None, **kwargs: object) -> Text:
            if speed is None:
                return Text("")
            present = "ascii_only" in kwargs
            return Text(f"{speed:.0f} kwargs({present},{kwargs.get('ascii_only')})")

    class PosOrKwSpeedColumn(TaskProgressColumn):
        @classmethod
        def render_speed(cls, speed: float | None, ascii_only: bool = False) -> Text:
            if speed is None:
                return Text("")
            return Text(f"{speed:.0f} posorkw({ascii_only})")

    class InheritedSpeedColumn(TaskProgressColumn):
        pass

    class BuggyAsciiAwareColumn(TaskProgressColumn):
        @classmethod
        def render_speed(cls, speed: float | None, *, ascii_only: bool = False) -> Text:
            raise TypeError(f"internal user bug ({ascii_only})")

    def _buggy_legacy(cls: type[TaskProgressColumn], speed: float | None) -> Text:
        raise TypeError("legacy user bug")

    class BuggyLegacyColumn(TaskProgressColumn):
        pass

    setattr(BuggyLegacyColumn, "render_speed", classmethod(_buggy_legacy))

    assert render_on(StaticLegacyColumn(show_speed=True), "gbk", task) == "5000 static"
    assert (
        render_on(StaticLegacyColumn(show_speed=True), "utf-8", task) == "5000 static"
    )
    assert render_on(InstanceLegacyColumn(show_speed=True), "gbk", task) == "5000 inst"
    assert (
        render_on(InstanceLegacyColumn(show_speed=True), "utf-8", task) == "5000 inst"
    )

    instance_patched = TaskProgressColumn(show_speed=True)
    setattr(instance_patched, "render_speed", _static_legacy)
    assert render_on(instance_patched, "gbk", task) == "5000 static"

    assert (
        render_on(PosOnlyColumn(show_speed=True), "gbk", task) == "5000 posonly(False)"
    )
    assert (
        render_on(FirstArgAsciiOnlyColumn(show_speed=True), "gbk", task) == "5000 named"
    )
    assert (
        render_on(KwargsSpeedColumn(show_speed=True), "gbk", task)
        == "5000 kwargs(True,True)"
    )
    assert (
        render_on(KwargsSpeedColumn(show_speed=True), "utf-8", task)
        == "5000 kwargs(False,None)"
    )
    assert (
        render_on(PosOrKwSpeedColumn(show_speed=True), "gbk", task)
        == "5000 posorkw(True)"
    )
    assert (
        render_on(PosOrKwSpeedColumn(show_speed=True), "utf-8", task)
        == "5000 posorkw(False)"
    )
    assert (
        render_on(InheritedSpeedColumn(show_speed=True), "gbk", task) == "5.0x10^3 it/s"
    )
    assert (
        render_on(InheritedSpeedColumn(show_speed=True), "utf-8", task)
        == "5.0×10³ it/s"
    )

    with pytest.raises(TypeError, match=r"internal user bug \(True\)"):
        render_on(BuggyAsciiAwareColumn(show_speed=True), "gbk", task)
    with pytest.raises(TypeError, match="legacy user bug"):
        render_on(BuggyLegacyColumn(show_speed=True), "gbk", task)

    def _patched_cls_legacy(cls: type[TaskProgressColumn], speed: float | None) -> Text:
        return Text("" if speed is None else f"{speed:.0f} patched")

    monkeypatch.setattr(
        TaskProgressColumn, "render_speed", classmethod(_patched_cls_legacy)
    )
    assert render_on(TaskProgressColumn(show_speed=True), "gbk", task) == "5000 patched"


def test_task_progress_column_show_speed_toggle_and_no_options_lookup() -> None:
    """Toggling show_speed invalidates max_refresh cache on GBK, and rendering avoids console.options lookups."""
    from rich.progress import Task, TaskID

    now = 0.0

    def clock() -> float:
        return now

    raw = io.BytesIO()
    wrapper = io.TextIOWrapper(raw, encoding="gbk", errors="strict")
    console = Console(
        file=wrapper,
        width=80,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    col = TaskProgressColumn(text_format_no_percentage="--", show_speed=True)
    col.max_refresh = 60.0
    task = Task(
        TaskID(4),
        "中文任务",
        total=None,
        completed=0,
        finished_speed=5_000.0,
        _get_time=clock,
    )
    progress = Progress(col, console=console, get_time=clock, auto_refresh=False)

    console.print(progress.make_tasks_table([task]))
    now = 1.0
    col.show_speed = False
    console.print(progress.make_tasks_table([task]))
    now = 2.0
    col.show_speed = True
    console.print(progress.make_tasks_table([task]))
    now = 3.0
    task.finished_speed = 9_000.0
    console.print(progress.make_tasks_table([task]))
    now = 4.0
    col.show_speed = False
    console.print(progress.make_tasks_table([task]))
    col.show_speed = True
    console.print(progress.make_tasks_table([task]))

    wrapper.flush()
    assert raw.getvalue().decode("gbk").splitlines() == [
        "5.0x10^3 it/s",
        "--",
        "5.0x10^3 it/s",
        "5.0x10^3 it/s",
        "--",
        "9.0x10^3 it/s",
    ]
    assert set(col._render_mode_cache.keys()) == set(col._renderable_cache.keys())

    class _NoOptionsConsole(Console):
        def __init__(self, forced_encoding: str) -> None:
            self._forced_encoding = forced_encoding
            self.options_calls = 0
            super().__init__(
                file=io.StringIO(),
                width=80,
                force_terminal=False,
                color_system=None,
                legacy_windows=False,
                _environ={},
            )

        @property
        def encoding(self) -> str:
            return self._forced_encoding

        @property
        def options(self) -> ConsoleOptions:
            self.options_calls += 1
            raise AssertionError("console.options must not be accessed per task")

    for enc, expected in [
        ("GBK", "9.0x10^3 it/s"),
        ("CP936", "9.0x10^3 it/s"),
        ("UTF-8", "9.0×10³ it/s"),
        ("CP65001", "9.0×10³ it/s"),
    ]:
        no_opt_console = _NoOptionsConsole(enc)
        col_direct = TaskProgressColumn(show_speed=True)
        col_direct.max_refresh = 60.0
        rendered = col_direct._call_with_console(task, no_opt_console)
        assert isinstance(rendered, Text) and rendered.plain == expected
        assert no_opt_console.options_calls == 0


@pytest.mark.parametrize(
    "encoding,description,finished_badge,expect_ascii",
    [
        ("gbk", "正在处理中文任务", "完成", True),
        ("cp936", "正在处理中文任务", "完成", True),
        ("cp1252", "Processing task", "OK", True),
        ("ascii", "Processing task", "OK", True),
        ("utf-8", "正在处理中文任务", "完成", False),
        ("cp65001", "正在处理中文任务", "完成", False),
    ],
)
def test_spinner_column_encoding_fallback_and_standalone_unchanged(
    encoding: str,
    description: str,
    finished_badge: str,
    expect_ascii: bool,
) -> None:
    """SpinnerColumn falls back to ASCII line frames on ascii_only consoles while preserving UTF-8/cp65001 and standalone render()."""
    from rich.progress import Task, TaskID

    def make_console() -> (
        tuple[
            io.BytesIO | None, io.TextIOWrapper | None, _CP65001StringIO | None, Console
        ]
    ):
        if encoding == "cp65001":
            cp_buf = _CP65001StringIO()
            console = Console(
                file=cp_buf,
                width=80,
                force_terminal=False,
                color_system=None,
                legacy_windows=False,
                _environ={},
            )
            return None, None, cp_buf, console
        raw = io.BytesIO()
        wrapper = io.TextIOWrapper(raw, encoding=encoding, errors="strict")
        console = Console(
            file=wrapper,
            width=80,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        return raw, wrapper, None, console

    def read_output(
        raw: io.BytesIO | None,
        wrapper: io.TextIOWrapper | None,
        cp_buf: _CP65001StringIO | None,
    ) -> str:
        if wrapper is not None and raw is not None:
            wrapper.flush()
            return raw.getvalue().decode(encoding)
        assert cp_buf is not None
        return cp_buf.getvalue()

    # Default "dots" spinner across 4 frame ticks + finished task + default columns.
    now = 0.0

    def clock() -> float:
        return now

    raw, wrapper, cp_buf, console = make_console()
    dots_col = SpinnerColumn(finished_text=finished_badge)
    orig_frames = list(dots_col.spinner.frames)
    progress = Progress(
        dots_col,
        *Progress.get_default_columns(),
        console=console,
        get_time=clock,
        auto_refresh=False,
    )
    task_id = progress.add_task(description, total=100, completed=50)
    for tick in range(4):
        now = tick * 0.08 + 0.01
        console.print(progress.get_renderable())
    progress.update(task_id, completed=100)
    console.print(progress.get_renderable())

    lines = read_output(raw, wrapper, cp_buf).splitlines()
    assert len(lines) == 5
    expected_frames = ["-", "\\", "|", "/"] if expect_ascii else ["⠋", "⠙", "⠹", "⠸"]
    for line, expected_frame in zip(lines[:4], expected_frames):
        assert line.startswith(f"{expected_frame} {description}")
    assert lines[4].startswith(f"{finished_badge} {description}")
    assert list(dots_col.spinner.frames) == orig_frames

    # Default finished_text=" " also encodes cleanly.
    raw_def, wrap_def, cp_def, c_def = make_console()
    p_def = Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        console=c_def,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    tid_def = p_def.add_task(description, total=100, completed=100)
    assert p_def.tasks[0].id == tid_def
    c_def.print(p_def.get_renderable())
    assert description in read_output(raw_def, wrap_def, cp_def)

    # Wide emoji "earth" spinner falls back to "-" on ascii_only, keeps "🌍" on UTF-8/cp65001.
    raw_e, wrap_e, cp_e, c_e = make_console()
    earth_col = SpinnerColumn("earth")
    p_e = Progress(
        earth_col,
        TextColumn("{task.description}"),
        console=c_e,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    p_e.add_task(description, total=100, completed=10)
    c_e.print(p_e.get_renderable())
    earth_out = read_output(raw_e, wrap_e, cp_e).rstrip("\r\n")
    expected_earth = f"- {description}" if expect_ascii else f"🌍  {description}"
    assert earth_out == expected_earth

    # Already-ASCII "bouncingBar" keeps its own frames without substituting "line".
    raw_b, wrap_b, cp_b, c_b = make_console()
    bar_col = SpinnerColumn("bouncingBar")
    p_b = Progress(
        bar_col,
        TextColumn("{task.description}"),
        console=c_b,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    p_b.add_task(description, total=100, completed=10)
    c_b.print(p_b.get_renderable())
    assert read_output(raw_b, wrap_b, cp_b).rstrip("\r\n") == f"[    ] {description}"

    # Style and standalone SpinnerColumn.render(task) remain unchanged.
    standalone_task = Task(
        TaskID(0), description, total=100, completed=0, _get_time=lambda: 0.0
    )
    standalone_dots = SpinnerColumn().render(standalone_task)
    assert isinstance(standalone_dots, Text)
    assert standalone_dots.plain == "⠋"
    assert standalone_dots.style == "progress.spinner"
    rendered_gbk_cell = dots_col._call_with_console(standalone_task, console)
    assert isinstance(rendered_gbk_cell, Text)
    assert rendered_gbk_cell.style == "progress.spinner"
    standalone_earth = earth_col.render(standalone_task)
    assert isinstance(standalone_earth, Text) and standalone_earth.plain == "🌍 "


def test_spinner_column_legacy_windows_utf8_preserves_unicode() -> None:
    """legacy_windows=True on UTF-8 / cp65001 consoles keeps Unicode spinner frames (never gated on legacy_windows)."""
    for buf in (io.StringIO(), _CP65001StringIO()):
        console = Console(
            file=buf,
            width=80,
            force_terminal=False,
            color_system=None,
            legacy_windows=True,
            _environ={},
        )
        progress = Progress(
            SpinnerColumn("dots"),
            SpinnerColumn("earth"),
            TextColumn("{task.description}"),
            console=console,
            get_time=lambda: 0.0,
            auto_refresh=False,
        )
        progress.add_task("中文任务", total=100, completed=25)
        console.print(progress.get_renderable())
        assert buf.getvalue().rstrip("\r\n") == "⠋ 🌍  中文任务"


def test_spinner_column_compact_no_wrap_respects_ascii_only_and_cache() -> None:
    """make_tasks_table computes compact no_wrap using effective ASCII frames on GBK and caches by ascii_only."""
    raw_gbk = io.BytesIO()
    wrap_gbk = io.TextIOWrapper(raw_gbk, encoding="gbk", errors="strict")
    c_gbk = Console(
        file=wrap_gbk,
        width=60,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    buf_utf8 = io.StringIO()
    c_utf8 = Console(
        file=buf_utf8,
        width=60,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )

    # Shared "earth" column alternates UTF-8 (no_wrap=True, _ProgressTable) <-> GBK (no_wrap=False, plain Table).
    earth_col = SpinnerColumn("earth")
    p_utf8 = Progress(
        earth_col,
        TextColumn("{task.description}"),
        console=c_utf8,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    p_gbk = Progress(
        earth_col,
        TextColumn("{task.description}"),
        console=c_gbk,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    p_utf8.add_task("正在同步", total=100, completed=10)
    p_gbk.add_task("正在同步", total=100, completed=10)

    t_utf8_1 = p_utf8.make_tasks_table(p_utf8.tasks)
    assert isinstance(t_utf8_1, _ProgressTable)
    assert t_utf8_1.columns[0].no_wrap is True

    t_gbk_1 = p_gbk.make_tasks_table(p_gbk.tasks)
    assert type(t_gbk_1) is Table
    assert t_gbk_1.columns[0].no_wrap is False

    t_utf8_2 = p_utf8.make_tasks_table(p_utf8.tasks)
    assert isinstance(t_utf8_2, _ProgressTable)
    assert t_utf8_2.columns[0].no_wrap is True

    t_gbk_2 = p_gbk.make_tasks_table(p_gbk.tasks)
    assert type(t_gbk_2) is Table
    assert t_gbk_2.columns[0].no_wrap is False
    assert earth_col.get_table_column().no_wrap is True

    c_gbk.print(t_gbk_2)
    wrap_gbk.flush()
    assert raw_gbk.getvalue().decode("gbk").rstrip("\r\n") == "- 正在同步"

    # Compact wide CJK finished_text stays protected on GBK even when active spinner falls back to 1-cell ASCII.
    earth_cjk = SpinnerColumn("earth", finished_text="完成")
    p_gbk_cjk = Progress(
        earth_cjk,
        TextColumn("{task.description}"),
        console=c_gbk,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    assert p_gbk_cjk.make_tasks_table([]).columns[0].no_wrap is True

    # Wide 20-cell "material" with compact CJK finished_text becomes compact-protected on GBK (1-cell fallback).
    material_cjk = SpinnerColumn("material", finished_text="完成")
    p_utf8_mat = Progress(
        material_cjk,
        TextColumn("{task.description}"),
        console=c_utf8,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    p_gbk_mat = Progress(
        material_cjk,
        TextColumn("{task.description}"),
        console=c_gbk,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    assert p_utf8_mat.make_tasks_table([]).columns[0].no_wrap is False
    assert p_gbk_mat.make_tasks_table([]).columns[0].no_wrap is True

    # Non-str mutated frames do not raise AttributeError when ascii_only=True.
    panel_col = SpinnerColumn("earth")
    setattr(panel_col.spinner, "frames", [Panel("x")])
    p_gbk_panel = Progress(
        panel_col, console=c_gbk, get_time=lambda: 0.0, auto_refresh=False
    )
    assert p_gbk_panel.make_tasks_table([]).columns[0].no_wrap is False


def test_spinner_column_max_refresh_cache_isolation_and_hygiene() -> None:
    """max_refresh cache isolates UTF-8, GBK, and standalone SpinnerColumn renders without leaking Console refs or stale keys."""
    from rich.progress import Task, TaskID

    now = 0.0

    def clock() -> float:
        return now

    raw_gbk = io.BytesIO()
    wrap_gbk = io.TextIOWrapper(raw_gbk, encoding="gbk", errors="strict")
    c_gbk = Console(
        file=wrap_gbk,
        width=80,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    buf_utf8 = io.StringIO()
    c_utf8 = Console(
        file=buf_utf8,
        width=80,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )

    col = SpinnerColumn("dots")
    col.max_refresh = 60.0
    task = Task(TaskID(0), "中文任务", total=100, completed=0, _get_time=clock)
    p_utf8 = Progress(col, console=c_utf8, get_time=clock, auto_refresh=False)
    p_gbk = Progress(col, console=c_gbk, get_time=clock, auto_refresh=False)

    # UTF-8 -> GBK -> UTF-8 -> GBK -> standalone -> GBK all within max_refresh.
    c_utf8.print(p_utf8.make_tasks_table([task]))
    c_gbk.print(p_gbk.make_tasks_table([task]))
    c_utf8.print(p_utf8.make_tasks_table([task]))
    c_gbk.print(p_gbk.make_tasks_table([task]))
    standalone = col(task)
    assert isinstance(standalone, Text) and standalone.plain == "⠋"
    c_gbk.print(p_gbk.make_tasks_table([task]))

    # Same GBK mode within max_refresh is a cache hit even as clock advances to next frame.
    now = 0.09
    c_gbk.print(p_gbk.make_tasks_table([task]))

    # Advancing past max_refresh renders the fresh ASCII frame (60.09 / 0.08 = 751.125 -> 751 % 4 == 3 -> "/").
    now = 60.09
    c_gbk.print(p_gbk.make_tasks_table([task]))

    wrap_gbk.flush()
    assert buf_utf8.getvalue().splitlines() == ["⠋", "⠋"]
    gbk_lines = raw_gbk.getvalue().decode("gbk").splitlines()
    assert gbk_lines[:4] == ["-", "-", "-", "-"]
    assert gbk_lines[4] == "/"

    assert set(col._render_mode_cache.keys()) == set(col._renderable_cache.keys())
    assert col._render_mode_cache[TaskID(0)] == (True, True, None, True)
    assert all(
        not isinstance(item, Console)
        for mode_tuple in col._render_mode_cache.values()
        for item in mode_tuple
    )

    # Exception during mode switch leaves neither cache holding a stale entry.
    c_utf8.print(p_utf8.make_tasks_table([task]))
    saved_frames = list(col.spinner.frames)
    col.spinner.frames = []
    with pytest.raises(ZeroDivisionError):
        p_gbk.make_tasks_table([task])
    assert TaskID(0) not in col._renderable_cache
    assert TaskID(0) not in col._render_mode_cache

    # Clearing _renderable_cache clears _render_mode_cache on next render.
    col.spinner.frames = saved_frames
    task_other = Task(TaskID(1), "任务二", total=100, completed=0, _get_time=clock)
    p_gbk.make_tasks_table([task_other])
    assert set(col._render_mode_cache.keys()) == {TaskID(1)}
    col._renderable_cache.clear()
    p_utf8.make_tasks_table([task])
    assert set(col._render_mode_cache.keys()) == {TaskID(0)}
    assert set(col._renderable_cache.keys()) == {TaskID(0)}


def test_spinner_column_subclasses_and_no_options_lookup() -> None:
    """SpinnerColumn/Spinner render overrides are preserved, inherited subclasses fall back, and console.options is never accessed."""
    from rich.progress import Task, TaskID

    def render_gbk(column: SpinnerColumn) -> tuple[Table, str]:
        raw = io.BytesIO()
        wrapper = io.TextIOWrapper(raw, encoding="gbk", errors="strict")
        console = Console(
            file=wrapper,
            width=80,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        progress = Progress(
            column, console=console, get_time=lambda: 0.0, auto_refresh=False
        )
        progress.add_task("任务", total=100, completed=0)
        table = progress.make_tasks_table(progress.tasks)
        console.print(table)
        wrapper.flush()
        return table, raw.getvalue().decode("gbk").rstrip("\r\n")

    class CustomRenderColumn(SpinnerColumn):
        def render(self, task: Task) -> Text:
            return Text("CUSTOM_COL")

    class CustomCallColumn(SpinnerColumn):
        def __call__(self, task: Task) -> Text:
            return Text("CUSTOM_CALL")

    class InheritedSpinnerColumn(SpinnerColumn):
        pass

    class CustomRenderSpinner(Spinner):
        def render(self, time: float) -> Text:
            return Text("CUSTOM_SPINNER")

    class CustomFramesSpinner(Spinner):
        def _get_frames(self, ascii_only: bool) -> tuple[str, ...]:
            return ("*", "+") if ascii_only else ("⠋", "⠙")

    t_custom_col, out_custom_col = render_gbk(CustomRenderColumn("earth"))
    assert out_custom_col == "CUSTOM_COL"
    assert t_custom_col.columns[0].no_wrap is True

    _, out_custom_call = render_gbk(CustomCallColumn("dots"))
    assert out_custom_call == "CUSTOM_CALL"

    t_inherited, out_inherited = render_gbk(InheritedSpinnerColumn("earth"))
    assert out_inherited == "-"
    assert t_inherited.columns[0].no_wrap is False

    custom_spinner_col = SpinnerColumn("earth")
    custom_spinner_col.spinner = CustomRenderSpinner("earth")
    t_custom_sp, out_custom_sp = render_gbk(custom_spinner_col)
    assert out_custom_sp == "CUSTOM_SPINNER"
    assert t_custom_sp.columns[0].no_wrap is True

    patched_spinner_col = SpinnerColumn("dots")
    setattr(patched_spinner_col.spinner, "render", lambda _time: Text("PATCHED"))
    _, out_patched = render_gbk(patched_spinner_col)
    assert out_patched == "PATCHED"

    custom_frames_col = SpinnerColumn("dots")
    custom_frames_col.spinner = CustomFramesSpinner("dots")
    _, out_custom_frames = render_gbk(custom_frames_col)
    assert out_custom_frames == "*"

    class BypassInitColumn(SpinnerColumn):
        def __init__(self) -> None:
            ProgressColumn.__init__(self, table_column=None)
            self.spinner = Spinner("earth")
            self.finished_text = Text(" ")

    t_bypass, out_bypass = render_gbk(BypassInitColumn())
    assert out_bypass == "-"
    assert t_bypass.columns[0].no_wrap is False

    class _NoOptionsConsole(Console):
        def __init__(self, forced_encoding: str) -> None:
            self._forced_encoding = forced_encoding
            self.options_calls = 0
            super().__init__(
                file=io.StringIO(),
                width=80,
                force_terminal=False,
                color_system=None,
                legacy_windows=False,
                _environ={},
            )

        @property
        def encoding(self) -> str:
            return self._forced_encoding

        @property
        def options(self) -> ConsoleOptions:
            self.options_calls += 1
            raise AssertionError("console.options must not be accessed per task")

    task = Task(TaskID(5), "任务", total=100, completed=0, _get_time=lambda: 0.0)
    for enc, expected, expected_no_wrap in [
        ("GBK", "-", False),
        ("CP936", "-", False),
        ("UTF-8", "🌍 ", True),
        ("CP65001", "🌍 ", True),
    ]:
        no_opt_console = _NoOptionsConsole(enc)
        col_direct = SpinnerColumn("earth")
        col_direct.max_refresh = 60.0
        progress = Progress(
            col_direct,
            console=no_opt_console,
            get_time=lambda: 0.0,
            auto_refresh=False,
        )
        table = progress.make_tasks_table([task])
        assert table.columns[0].no_wrap is expected_no_wrap
        rendered = col_direct._call_with_console(task, no_opt_console)
        assert isinstance(rendered, Text) and rendered.plain == expected
        assert no_opt_console.options_calls == 0


def test_spinner_column_deferred_finished_text_markup_and_emoji_modes() -> None:
    """SpinnerColumn defers finished_text markup parsing and honors Console markup, emoji, and emoji_variant."""
    from rich.errors import MarkupError
    from rich.progress import Task, TaskID

    def make_utf8_console(
        *,
        markup: bool = True,
        emoji: bool = True,
        emoji_variant: Literal["emoji", "text"] | None = None,
        color: bool = False,
        width: int = 80,
    ) -> tuple[io.StringIO, Console]:
        buf = io.StringIO()
        console = Console(
            file=buf,
            width=width,
            force_terminal=color,
            color_system="truecolor" if color else None,
            legacy_windows=False,
            markup=markup,
            emoji=emoji,
            emoji_variant=emoji_variant,
            _environ={},
        )
        return buf, console

    # 1. Invalid closing markup "[/完成]" does not raise in __init__, make_tasks_table, or render when markup=False.
    bad_col = SpinnerColumn("dots", finished_text="[/完成]")
    buf_plain, c_plain = make_utf8_console(markup=False)
    p_plain = Progress(
        bad_col,
        TextColumn("{task.description}"),
        console=c_plain,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    tid = p_plain.add_task("中文任务", total=100, completed=50)
    c_plain.print(p_plain.make_tasks_table(p_plain.tasks))
    p_plain.update(tid, completed=100)
    c_plain.print(p_plain.make_tasks_table(p_plain.tasks))
    assert buf_plain.getvalue().splitlines() == ["⠋ 中文任务", "[/完成] 中文任务"]

    # Standalone / markup=True still raises MarkupError without corrupting deferred markup.
    _, c_rich = make_utf8_console(markup=True)
    finished_task = Task(
        TaskID(0),
        "中文任务",
        total=100,
        completed=100,
        finished_time=0.0,
        _get_time=lambda: 0.0,
    )
    with pytest.raises(MarkupError):
        Progress(bad_col, console=c_rich, get_time=lambda: 0.0, auto_refresh=False)
    with pytest.raises(MarkupError):
        bad_col.get_table_column()
    with pytest.raises(MarkupError):
        bad_col.render(finished_task)
    with pytest.raises(MarkupError):
        bad_col(finished_task)
    # Still works under markup=False after failed markup=True / standalone attempts.
    buf_plain_again, c_plain_again = make_utf8_console(markup=False)
    p_plain_again = Progress(
        bad_col, console=c_plain_again, get_time=lambda: 0.0, auto_refresh=False
    )
    c_plain_again.print(p_plain_again.make_tasks_table([finished_task]))
    assert buf_plain_again.getvalue() == "[/完成]\n"

    # 2. Unknown style tags "[ok]" and "[ok] 完成" do not collapse or raise MissingStyle under markup=False.
    for literal_badge in ("[ok]", "[ok] 完成"):
        buf_lit, c_lit = make_utf8_console(markup=False)
        p_lit = Progress(
            SpinnerColumn("dots", finished_text=literal_badge),
            TextColumn("{task.description}"),
            console=c_lit,
            get_time=lambda: 0.0,
            auto_refresh=False,
        )
        t_lit = p_lit.add_task("同步", total=100)
        p_lit.update(t_lit, completed=100)
        c_lit.print(p_lit.get_renderable())
        assert buf_lit.getvalue() == f"{literal_badge} 同步\n"

    # Styled markup renders ANSI under markup=True and literal text under markup=False.
    styled_col = SpinnerColumn("dots", finished_text="[green]完成[/green]")
    buf_ansi, c_ansi = make_utf8_console(markup=True, color=True)
    p_ansi = Progress(
        styled_col, console=c_ansi, get_time=lambda: 0.0, auto_refresh=False
    )
    c_ansi.print(p_ansi.make_tasks_table([finished_task]))
    assert buf_ansi.getvalue() == "\x1b[32m完成\x1b[0m\n"

    buf_no_mk, c_no_mk = make_utf8_console(markup=False, color=True)
    p_no_mk = Progress(
        styled_col, console=c_no_mk, get_time=lambda: 0.0, auto_refresh=False
    )
    c_no_mk.print(p_no_mk.make_tasks_table([finished_task]))
    assert buf_no_mk.getvalue() == "[green]完成[/green]\n"

    # 3. markup=False with emoji=True expands emoji while keeping invalid markup literal.
    buf_mix, c_mix = make_utf8_console(markup=False, emoji=True)
    p_mix = Progress(
        SpinnerColumn("dots", finished_text="[/完成] :rocket:"),
        console=c_mix,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    c_mix.print(p_mix.make_tasks_table([finished_task]))
    assert buf_mix.getvalue() == "[/完成] 🚀\n"

    # 4. emoji_variant="text" vs "emoji" on ":warning:" (both markup=True and markup=False).
    warn_col = SpinnerColumn("dots", finished_text=":warning:")
    variants: tuple[tuple[Literal["text", "emoji"], str], ...] = (
        ("text", "\u26a0\ufe0e"),
        ("emoji", "\u26a0\ufe0f"),
    )
    for markup_flag in (True, False):
        for variant, expected_char in variants:
            buf_v, c_v = make_utf8_console(
                markup=markup_flag, emoji=True, emoji_variant=variant
            )
            p_v = Progress(
                warn_col, console=c_v, get_time=lambda: 0.0, auto_refresh=False
            )
            c_v.print(p_v.make_tasks_table([finished_task]))
            assert buf_v.getvalue() == f"{expected_char}\n"


@pytest.mark.parametrize("encoding", ["gbk", "cp936", "ascii"])
@pytest.mark.parametrize(
    "finished_text,markup,expected",
    [
        (":rocket:", False, ":rocket:"),
        (":rocket:", True, ":rocket:"),
        ("[green]:rocket:[/green]", True, ":rocket:"),
        ("[/done] :rocket:", False, "[/done] :rocket:"),
    ],
)
def test_spinner_column_emoji_false_on_strict_non_utf8_encodings(
    encoding: str,
    finished_text: str,
    markup: bool,
    expected: str,
) -> None:
    """SpinnerColumn(finished_text=':rocket:') encodes cleanly under emoji=False on strict gbk/cp936/ascii."""
    raw = io.BytesIO()
    wrapper = io.TextIOWrapper(raw, encoding=encoding, errors="strict")
    console = Console(
        file=wrapper,
        width=80,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        markup=markup,
        emoji=False,
        _environ={},
    )
    progress = Progress(
        SpinnerColumn("dots", finished_text=finished_text),
        TextColumn("{task.description}"),
        console=console,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    tid = progress.add_task("task", total=100)
    progress.update(tid, completed=100)
    console.print(progress.get_renderable())
    wrapper.flush()
    assert raw.getvalue().decode(encoding).rstrip("\r\n") == f"{expected} task"


def test_spinner_column_compact_no_wrap_honors_console_markup_emoji_and_variant() -> (
    None
):
    """make_tasks_table computes compact no_wrap using Console markup/emoji/emoji_variant without options lookup."""
    from rich.progress import Task, TaskID

    class _NoOptionsConsole(Console):
        def __init__(
            self,
            *,
            markup: bool = True,
            emoji: bool = True,
            emoji_variant: Literal["emoji", "text"] | None = None,
            width: int = 60,
        ) -> None:
            self.options_calls = 0
            super().__init__(
                file=io.StringIO(),
                width=width,
                force_terminal=False,
                color_system=None,
                legacy_windows=False,
                markup=markup,
                emoji=emoji,
                emoji_variant=emoji_variant,
                _environ={},
            )

        @property
        def options(self) -> ConsoleOptions:
            self.options_calls += 1
            raise AssertionError("console.options must not be accessed per task")

    c_rich = _NoOptionsConsole(markup=True, emoji=True)
    c_plain = _NoOptionsConsole(markup=False, emoji=True)
    c_no_emoji = _NoOptionsConsole(markup=True, emoji=False)
    c_var_text = _NoOptionsConsole(markup=True, emoji=True, emoji_variant="text")
    c_var_emoji = _NoOptionsConsole(markup=True, emoji=True, emoji_variant="emoji")

    # "[green]完成[/green]" is 4 cells under markup=True (no_wrap=True) vs 19 cells under markup=False (no_wrap=False).
    col = SpinnerColumn("dots", finished_text="[green]完成[/green]")
    p_rich = Progress(col, console=c_rich, get_time=lambda: 0.0, auto_refresh=False)
    p_plain = Progress(col, console=c_plain, get_time=lambda: 0.0, auto_refresh=False)

    assert col.get_table_column().no_wrap is True
    t_plain_1 = p_plain.make_tasks_table([])
    assert type(t_plain_1) is Table
    assert t_plain_1.columns[0].no_wrap is False

    t_rich_1 = p_rich.make_tasks_table([])
    assert isinstance(t_rich_1, _ProgressTable)
    assert t_rich_1.columns[0].no_wrap is True

    t_plain_2 = p_plain.make_tasks_table([])
    assert type(t_plain_2) is Table
    assert t_plain_2.columns[0].no_wrap is False
    assert col.get_table_column().no_wrap is True

    # Under narrow width with markup=False, literal 19-cell badge must not force no_wrap and crush sibling text.
    buf_narrow = io.StringIO()
    c_narrow = Console(
        file=buf_narrow,
        width=26,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        markup=False,
        _environ={},
    )
    p_narrow = Progress(
        col,
        TextColumn("{task.description}"),
        console=c_narrow,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    tid = p_narrow.add_task("TaskName", total=100)
    p_narrow.update(tid, completed=100)
    c_narrow.print(p_narrow.get_renderable())
    assert "TaskName" in buf_narrow.getvalue()

    # Invalid closing markup tags use literal width under markup=False without raising MarkupError.
    assert (
        Progress(
            SpinnerColumn("earth", finished_text="[/a]"),
            console=c_plain,
            get_time=lambda: 0.0,
            auto_refresh=False,
        )
        .make_tasks_table([])
        .columns[0]
        .no_wrap
        is True
    )
    assert (
        Progress(
            SpinnerColumn("earth", finished_text="[/完成]"),
            console=c_plain,
            get_time=lambda: 0.0,
            auto_refresh=False,
        )
        .make_tasks_table([])
        .columns[0]
        .no_wrap
        is False
    )

    # ":white_check_mark:" is 18 cells under emoji=False (no_wrap=False) vs 2 cells under emoji=True (no_wrap=True).
    check_col = SpinnerColumn("dots", finished_text=":white_check_mark:")
    assert (
        Progress(
            check_col, console=c_no_emoji, get_time=lambda: 0.0, auto_refresh=False
        )
        .make_tasks_table([])
        .columns[0]
        .no_wrap
        is False
    )
    assert (
        Progress(check_col, console=c_rich, get_time=lambda: 0.0, auto_refresh=False)
        .make_tasks_table([])
        .columns[0]
        .no_wrap
        is True
    )

    # ":warning:" is 1 cell with emoji_variant="text" (no_wrap=False) vs 2 cells with emoji_variant="emoji" (no_wrap=True).
    warn_col = SpinnerColumn("dots", finished_text=":warning:")
    p_vt = Progress(
        warn_col, console=c_var_text, get_time=lambda: 0.0, auto_refresh=False
    )
    p_ve = Progress(
        warn_col, console=c_var_emoji, get_time=lambda: 0.0, auto_refresh=False
    )
    assert p_vt.make_tasks_table([]).columns[0].no_wrap is False
    assert p_ve.make_tasks_table([]).columns[0].no_wrap is True
    assert p_vt.make_tasks_table([]).columns[0].no_wrap is False

    # Single-slot compact cache contains primitive mode tuple and zero Console references.
    assert warn_col._compact_wide_cache is not None
    cached_key, cached_result = warn_col._compact_wide_cache
    assert cached_result is False
    assert cached_key[1] == (True, True, "text", False)
    assert all(not isinstance(item, Console) for item in cached_key)

    # Zero console.options lookups across all make_tasks_table and _call_with_console calls.
    fin_task = Task(
        TaskID(9), "t", total=0, completed=0, finished_time=0.0, _get_time=lambda: 0.0
    )
    for c in (c_rich, c_plain, c_no_emoji, c_var_text, c_var_emoji):
        warn_col._call_with_console(fin_task, c)
        assert c.options_calls == 0

    # Progress instance without .live falls back safely to console=None in make_tasks_table.
    bare_progress = object.__new__(Progress)
    bare_progress.columns = (SpinnerColumn("dots", finished_text="[green]✅[/green]"),)
    bare_progress.expand = False
    assert bare_progress.make_tasks_table([]).columns[0].no_wrap is True


def test_spinner_column_finished_text_shared_max_refresh_property_setter_and_hygiene() -> (
    None
):
    """Shared SpinnerColumn isolates finished_text modes under max_refresh, resolves property lazily, supports raw setter, and keeps cache clean on MarkupError."""
    from rich.errors import MarkupError
    from rich.progress import Task, TaskID

    now = 0.0

    def clock() -> float:
        return now

    def make_console(
        *,
        markup: bool = True,
        emoji: bool = True,
        emoji_variant: Literal["emoji", "text"] | None = None,
    ) -> Console:
        return Console(
            file=io.StringIO(),
            width=80,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            markup=markup,
            emoji=emoji,
            emoji_variant=emoji_variant,
            _environ={},
        )

    # 1. Shared column across modes with max_refresh=60.0 and zero-total finished task (not task.completed is True!).
    shared = SpinnerColumn("dots", finished_text="[bold]:warning:[/bold] 完成")
    shared.max_refresh = 60.0
    zero_done = Task(
        TaskID(0), "空任务", total=0, completed=0, finished_time=0.0, _get_time=clock
    )
    c_raw = make_console(markup=False, emoji=False)
    c_mk_only = make_console(markup=True, emoji=False)
    c_em_text = make_console(markup=False, emoji=True, emoji_variant="text")
    c_both_emoji = make_console(markup=True, emoji=True, emoji_variant="emoji")
    c_both_text = make_console(markup=True, emoji=True, emoji_variant="text")
    gbk_raw = io.BytesIO()
    gbk_wrap = io.TextIOWrapper(gbk_raw, encoding="gbk", errors="strict")
    c_gbk = Console(
        file=gbk_wrap,
        width=80,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        markup=True,
        emoji=False,
        _environ={},
    )

    r_raw_1 = shared._call_with_console(zero_done, c_raw)
    now = 1.0
    r_raw_2 = shared._call_with_console(zero_done, c_raw)
    assert r_raw_1 is r_raw_2  # Same mode within max_refresh -> cache hit
    assert isinstance(r_raw_1, Text) and r_raw_1.plain == "[bold]:warning:[/bold] 完成"

    r_mk = shared._call_with_console(zero_done, c_mk_only)
    assert isinstance(r_mk, Text) and r_mk.plain == ":warning: 完成"
    assert any(span.style == "bold" for span in r_mk.spans)

    r_em_text = shared._call_with_console(zero_done, c_em_text)
    assert (
        isinstance(r_em_text, Text)
        and r_em_text.plain == "[bold]\u26a0\ufe0e[/bold] 完成"
    )
    assert not r_em_text.spans

    r_both_emoji = shared._call_with_console(zero_done, c_both_emoji)
    assert isinstance(r_both_emoji, Text) and r_both_emoji.plain == "\u26a0\ufe0f 完成"
    assert any(span.style == "bold" for span in r_both_emoji.spans)

    r_both_text = shared._call_with_console(zero_done, c_both_text)
    assert isinstance(r_both_text, Text) and r_both_text.plain == "\u26a0\ufe0e 完成"

    r_gbk = shared._call_with_console(zero_done, c_gbk)
    assert isinstance(r_gbk, Text) and r_gbk.plain == ":warning: 完成"
    assert shared._render_mode_cache[TaskID(0)] == (True, False, None, True)

    r_standalone = shared(zero_done)
    assert isinstance(r_standalone, Text) and r_standalone.plain == "\u26a0 完成"
    assert any(span.style == "bold" for span in r_standalone.spans)
    assert shared._render_mode_cache[TaskID(0)] == (True, True, None, False)

    # Returning to markup=False, emoji=False still works (standalone did not mutate _finished_markup).
    r_raw_3 = shared._call_with_console(zero_done, c_raw)
    assert isinstance(r_raw_3, Text) and r_raw_3.plain == "[bold]:warning:[/bold] 完成"
    assert set(shared._render_mode_cache.keys()) == set(shared._renderable_cache.keys())
    assert all(
        not isinstance(item, Console)
        for mode_tuple in shared._render_mode_cache.values()
        for item in mode_tuple
    )

    # 2. Lazy finished_text property + .stylize() persistence + failed parse preservation.
    prop_col = SpinnerColumn("dots", finished_text="[green]完成[/green]")
    assert prop_col._finished_markup == "[green]完成[/green]"
    assert prop_col.get_table_column().no_wrap is True
    assert prop_col._finished_markup == "[green]完成[/green]"

    resolved = prop_col.finished_text
    assert isinstance(resolved, Text)
    assert resolved.plain == "完成"
    assert prop_col._finished_markup is None
    resolved.stylize("bold")
    assert prop_col.finished_text is resolved
    assert any(span.style == "bold" for span in resolved.spans)
    rendered_after_stylize = prop_col._call_with_console(zero_done, c_raw)
    assert rendered_after_stylize is resolved

    resolved.append("任务已结束")
    assert prop_col.get_table_column().no_wrap is False

    bad_prop = SpinnerColumn("dots", finished_text="[/完成]")
    with pytest.raises(MarkupError):
        _ = bad_prop.finished_text
    with pytest.raises(MarkupError):
        _ = bad_prop.finished_text
    assert bad_prop._finished_markup == "[/完成]"
    recovered = bad_prop._call_with_console(zero_done, c_raw)
    assert isinstance(recovered, Text) and recovered.plain == "[/完成]"

    # Explicit Text passed to __init__ preserves exact instance identity without parsing.
    explicit_text = Text("[/完成]")
    text_col = SpinnerColumn("dots", finished_text=explicit_text)
    assert text_col.finished_text is explicit_text
    assert text_col._call_with_console(zero_done, c_mk_only) is explicit_text

    # 3. Raw setter clears _finished_markup, invalidates compact cache on identical str, and preserves raw str semantics.
    raw_col = SpinnerColumn("dots", finished_text="[green]✅[/green]")
    assert raw_col.get_table_column().no_wrap is True
    raw_col.finished_text = "[green]✅[/green]"
    assert type(raw_col.finished_text) is str
    assert raw_col.finished_text == "[green]✅[/green]"
    assert raw_col.get_table_column().no_wrap is False

    raw_col.finished_text = "[/raw]"
    assert raw_col.finished_text == "[/raw]"
    assert raw_col.get_table_column().no_wrap is False
    assert raw_col.render(zero_done) == "[/raw]"
    buf_set = io.StringIO()
    c_set = Console(
        file=buf_set,
        width=80,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        markup=False,
        _environ={},
    )
    p_set = Progress(raw_col, console=c_set, get_time=clock, auto_refresh=False)
    c_set.print(p_set.make_tasks_table([zero_done]))
    assert buf_set.getvalue() == "[/raw]\n"

    # 4. MarkupError cache hygiene (both default table_column and explicit table_column / direct render paths).
    err_default = SpinnerColumn("dots", finished_text="[/完成]")
    err_default.max_refresh = 60.0
    c_toggle = make_console(markup=False, emoji=False)
    p_def_toggle = Progress(
        err_default, console=c_toggle, get_time=clock, auto_refresh=False
    )
    p_def_toggle.make_tasks_table([zero_done])
    assert set(err_default._render_mode_cache.keys()) == {TaskID(0)}
    c_toggle._markup = True
    with pytest.raises(MarkupError):
        p_def_toggle.make_tasks_table([zero_done])
    assert set(err_default._render_mode_cache.keys()) == set(
        err_default._renderable_cache.keys()
    )
    c_toggle._markup = False
    p_def_toggle.make_tasks_table([zero_done])
    assert err_default._finished_markup == "[/完成]"

    err_explicit = SpinnerColumn("dots", finished_text="[/完成]", table_column=Column())
    err_explicit.max_refresh = 60.0
    p_exp_plain = Progress(
        err_explicit, console=c_raw, get_time=clock, auto_refresh=False
    )
    p_exp_rich = Progress(
        err_explicit, console=c_mk_only, get_time=clock, auto_refresh=False
    )
    p_exp_plain.make_tasks_table([zero_done])
    assert TaskID(0) in err_explicit._renderable_cache
    assert TaskID(0) in err_explicit._render_mode_cache
    with pytest.raises(MarkupError):
        p_exp_rich.make_tasks_table([zero_done])
    assert TaskID(0) not in err_explicit._renderable_cache
    assert TaskID(0) not in err_explicit._render_mode_cache

    # Same cache eviction guarantee when standalone col(task) raises MarkupError after markup=False render.
    p_exp_plain.make_tasks_table([zero_done])
    with pytest.raises(MarkupError):
        err_explicit(zero_done)
    assert TaskID(0) not in err_explicit._renderable_cache
    assert TaskID(0) not in err_explicit._render_mode_cache

    # Clearing _renderable_cache clears _render_mode_cache on next render.
    other_task = Task(
        TaskID(2), "其他", total=0, completed=0, finished_time=0.0, _get_time=clock
    )
    p_exp_plain.make_tasks_table([other_task])
    assert set(err_explicit._render_mode_cache.keys()) == {TaskID(2)}
    err_explicit._renderable_cache.clear()
    p_exp_plain.make_tasks_table([zero_done])
    assert set(err_explicit._render_mode_cache.keys()) == {TaskID(0)}
    assert set(err_explicit._renderable_cache.keys()) == {TaskID(0)}


def test_spinner_column_spinner_text_deferred_markup_under_markup_false() -> None:
    """Spinner.update(text=...) respects Console(markup=False) in both default and explicit table_column paths without mutating _text_markup."""
    from rich.errors import MarkupError
    from rich.progress import Task, TaskID

    def make_console(*, markup: bool) -> tuple[io.StringIO, Console]:
        buf = io.StringIO()
        return (
            buf,
            Console(
                file=buf,
                width=80,
                force_terminal=False,
                color_system=None,
                legacy_windows=False,
                markup=markup,
                _environ={},
            ),
        )

    raw_text = "正在同步 [/data/中文]"
    active_task = Task(TaskID(0), "任务", total=100, completed=0, _get_time=lambda: 0.0)

    # 1. Default table_column: Progress.__init__ and render both succeed under markup=False.
    default_col = SpinnerColumn("dots")
    default_col.spinner.update(text=raw_text)
    buf_def, c_def = make_console(markup=False)
    p_def = Progress(
        default_col,
        TextColumn("{task.description}"),
        console=c_def,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    p_def.add_task("任务", total=100)
    c_def.print(p_def.get_renderable())
    assert buf_def.getvalue() == f"⠋ {raw_text} 任务\n"
    assert default_col.spinner._text_markup == raw_text

    # 2. Explicit table_column=Column(): render also respects Console(markup=False).
    explicit_col = SpinnerColumn("dots", table_column=Column())
    explicit_col.spinner.update(text=raw_text)
    buf_exp, c_exp = make_console(markup=False)
    p_exp = Progress(
        explicit_col,
        TextColumn("{task.description}"),
        console=c_exp,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    p_exp.add_task("任务", total=100)
    c_exp.print(p_exp.get_renderable())
    assert buf_exp.getvalue() == f"⠋ {raw_text} 任务\n"
    assert explicit_col.spinner._text_markup == raw_text

    # 3. markup=True / standalone paths still raise MarkupError without clearing _text_markup,
    #    and subsequent markup=False rendering still succeeds.
    _, c_rich = make_console(markup=True)
    with pytest.raises(MarkupError):
        Progress(default_col, console=c_rich, get_time=lambda: 0.0, auto_refresh=False)
    with pytest.raises(MarkupError):
        default_col.get_table_column()
    with pytest.raises(MarkupError):
        default_col.render(active_task)
    with pytest.raises(MarkupError):
        default_col(active_task)
    assert default_col.spinner._text_markup == raw_text

    buf_again, c_again = make_console(markup=False)
    p_again = Progress(
        default_col, console=c_again, get_time=lambda: 0.0, auto_refresh=False
    )
    c_again.print(p_again.make_tasks_table([active_task]))
    assert buf_again.getvalue() == f"⠋ {raw_text}\n"
    assert default_col.spinner._text_markup == raw_text


@pytest.mark.parametrize("encoding", ["gbk", "cp936", "ascii"])
@pytest.mark.parametrize("explicit_column", [False, True])
@pytest.mark.parametrize(
    "spinner_text,markup,expected",
    [
        (":rocket:", False, "- :rocket:"),
        (":rocket:", True, "- :rocket:"),
        ("[/sync] :rocket:", False, "- [/sync] :rocket:"),
    ],
)
def test_spinner_column_spinner_text_emoji_false_on_strict_non_utf8_encodings(
    encoding: str,
    explicit_column: bool,
    spinner_text: str,
    markup: bool,
    expected: str,
) -> None:
    """Spinner.update(text=':rocket:') renders ASCII frame + literal text under emoji=False on strict gbk/cp936/ascii."""
    raw = io.BytesIO()
    wrapper = io.TextIOWrapper(raw, encoding=encoding, errors="strict")
    console = Console(
        file=wrapper,
        width=80,
        force_terminal=False,
        color_system=None,
        legacy_windows=False,
        markup=markup,
        emoji=False,
        _environ={},
    )
    col = SpinnerColumn("dots", table_column=Column() if explicit_column else None)
    col.spinner.update(text=spinner_text)
    progress = Progress(
        col,
        TextColumn("{task.description}"),
        console=console,
        get_time=lambda: 0.0,
        auto_refresh=False,
    )
    progress.add_task("task", total=100)
    console.print(progress.get_renderable())
    wrapper.flush()
    assert raw.getvalue().decode(encoding).rstrip("\r\n") == f"{expected} task"
    assert col.spinner._text_markup == spinner_text


def test_spinner_column_spinner_text_compact_no_wrap_variant_and_raw_setter_invalidation() -> (
    None
):
    """Spinner.update(text=...) preserves _text_markup, honors markup/emoji/emoji_variant in no_wrap and render, and raw setter invalidates cache."""
    from rich.progress import Task, TaskID

    def make_console(
        *,
        markup: bool = True,
        emoji: bool = True,
        emoji_variant: Literal["emoji", "text"] | None = None,
        color: bool = False,
    ) -> tuple[io.StringIO, Console]:
        buf = io.StringIO()
        return (
            buf,
            Console(
                file=buf,
                width=80,
                force_terminal=color,
                color_system="standard" if color else None,
                legacy_windows=False,
                markup=markup,
                emoji=emoji,
                emoji_variant=emoji_variant,
                _environ={},
            ),
        )

    active_task = Task(TaskID(0), "任务", total=100, completed=0, _get_time=lambda: 0.0)

    # 1. "[green]✅[/green]" -> no_wrap=False under markup=False (19 cells), True under markup=True (4 cells), _text_markup intact.
    col = SpinnerColumn("dots")
    col.spinner.update(text="[green]✅[/green]")
    buf_plain, c_plain = make_console(markup=False, color=True)
    buf_rich, c_rich = make_console(markup=True, color=True)

    p_plain = Progress(col, console=c_plain, get_time=lambda: 0.0, auto_refresh=False)
    p_rich = Progress(col, console=c_rich, get_time=lambda: 0.0, auto_refresh=False)

    t_plain = p_plain.make_tasks_table([active_task])
    assert type(t_plain) is Table
    assert t_plain.columns[0].no_wrap is False
    assert col.spinner._text_markup == "[green]✅[/green]"
    c_plain.print(t_plain)
    assert buf_plain.getvalue() == "\x1b[32m⠋\x1b[0m [green]✅[/green]\n"

    t_rich = p_rich.make_tasks_table([active_task])
    assert isinstance(t_rich, _ProgressTable)
    assert t_rich.columns[0].no_wrap is True
    assert col.spinner._text_markup == "[green]✅[/green]"
    c_rich.print(t_rich)
    assert buf_rich.getvalue() == "\x1b[32m⠋\x1b[0m \x1b[32m✅\x1b[0m\n"

    # Switching back to markup=False still sees deferred markup intact.
    assert p_plain.make_tasks_table([]).columns[0].no_wrap is False
    assert col.spinner._text_markup == "[green]✅[/green]"

    # 2. emoji_variant="text" vs "emoji" on ":warning:" reflected in both no_wrap and rendered output.
    warn_col = SpinnerColumn("dots")
    warn_col.spinner.update(text=":warning:")
    buf_vt, c_vt = make_console(emoji=True, emoji_variant="text")
    buf_ve, c_ve = make_console(emoji=True, emoji_variant="emoji")
    p_vt = Progress(warn_col, console=c_vt, get_time=lambda: 0.0, auto_refresh=False)
    p_ve = Progress(warn_col, console=c_ve, get_time=lambda: 0.0, auto_refresh=False)

    t_vt = p_vt.make_tasks_table([active_task])
    assert t_vt.columns[0].no_wrap is False
    c_vt.print(t_vt)
    assert buf_vt.getvalue() == "⠋ \u26a0\ufe0e\n"

    t_ve = p_ve.make_tasks_table([active_task])
    assert t_ve.columns[0].no_wrap is True
    c_ve.print(t_ve)
    assert buf_ve.getvalue() == "⠋ \u26a0\ufe0f\n"

    assert p_vt.make_tasks_table([]).columns[0].no_wrap is False
    assert warn_col.spinner._text_markup == ":warning:"

    # 3. Raw spinner.text setter on identical string invalidates _compact_wide_cache cleanly.
    raw_col = SpinnerColumn("dots")
    raw_col.spinner.update(text="[green]✅[/green]")
    _, c_rich_plain = make_console(markup=True)
    p_raw = Progress(
        raw_col, console=c_rich_plain, get_time=lambda: 0.0, auto_refresh=False
    )
    assert p_raw.make_tasks_table([]).columns[0].no_wrap is True
    assert raw_col.get_table_column().no_wrap is True

    raw_col.spinner.text = "[green]✅[/green]"
    assert raw_col.spinner._text_markup is None
    assert p_raw.make_tasks_table([]).columns[0].no_wrap is False
    assert raw_col.get_table_column().no_wrap is False
    buf_raw, c_raw_out = make_console(markup=True)
    p_raw_out = Progress(
        raw_col, console=c_raw_out, get_time=lambda: 0.0, auto_refresh=False
    )
    c_raw_out.print(p_raw_out.make_tasks_table([active_task]))
    assert buf_raw.getvalue() == "⠋ [green]✅[/green]\n"


def test_spinner_column_spinner_text_shared_max_refresh_no_options_and_markup_error_hygiene() -> (
    None
):
    """Shared SpinnerColumn with spinner.update(text=...) isolates modes under max_refresh, avoids console.options and Console cache refs, and rolls back cleanly on MarkupError."""
    from rich.errors import MarkupError
    from rich.progress import Task, TaskID

    now = 0.0

    def clock() -> float:
        return now

    class _NoOptionsConsole(Console):
        def __init__(
            self,
            *,
            markup: bool = True,
            emoji: bool = True,
            emoji_variant: Literal["emoji", "text"] | None = None,
        ) -> None:
            self.options_calls = 0
            super().__init__(
                file=io.StringIO(),
                width=80,
                force_terminal=False,
                color_system=None,
                legacy_windows=False,
                markup=markup,
                emoji=emoji,
                emoji_variant=emoji_variant,
                _environ={},
            )

        @property
        def options(self) -> ConsoleOptions:
            self.options_calls += 1
            raise AssertionError("console.options must not be accessed per task")

    active_task = Task(TaskID(0), "同步", total=100, completed=0, _get_time=clock)
    c_plain = _NoOptionsConsole(markup=False, emoji=True)
    c_rich = _NoOptionsConsole(markup=True, emoji=True)

    # 1. Shared SpinnerColumn with max_refresh=60.0 switching between markup=False and markup=True.
    shared = SpinnerColumn("dots")
    shared.max_refresh = 60.0
    shared.spinner.update(text="[green]完成[/green]")
    p_plain = Progress(shared, console=c_plain, get_time=clock, auto_refresh=False)
    p_rich = Progress(shared, console=c_rich, get_time=clock, auto_refresh=False)

    assert p_plain.make_tasks_table([]).columns[0].no_wrap is False
    assert p_rich.make_tasks_table([]).columns[0].no_wrap is False  # 1+1+4=6 > 4

    r_plain_1 = shared._call_with_console(active_task, c_plain)
    now = 1.0
    r_plain_2 = shared._call_with_console(active_task, c_plain)
    assert r_plain_1 is r_plain_2
    assert isinstance(r_plain_1, Text) and r_plain_1.plain == "⠋ [green]完成[/green]"

    r_rich = shared._call_with_console(active_task, c_rich)
    assert isinstance(r_rich, Text) and r_rich.plain == "⠹ 完成"
    assert any(span.style == "green" for span in r_rich.spans)

    r_plain_3 = shared._call_with_console(active_task, c_plain)
    assert isinstance(r_plain_3, Text) and r_plain_3.plain == "⠹ [green]完成[/green]"
    assert shared.spinner._text_markup == "[green]完成[/green]"

    # Zero Console or Text refs in _compact_wide_cache and _render_mode_cache; zero console.options calls.
    assert shared._compact_wide_cache is not None
    cached_key, _ = shared._compact_wide_cache
    assert cached_key[2] == (True, "[green]完成[/green]", None)
    assert all(not isinstance(item, (Console, Text)) for item in cached_key)
    assert all(
        not isinstance(item, (Console, Text))
        for mode_tuple in shared._render_mode_cache.values()
        for item in mode_tuple
    )
    assert c_plain.options_calls == 0
    assert c_rich.options_calls == 0

    # 2. MarkupError rollback hygiene for both default and explicit table_column paths.
    err_default = SpinnerColumn("dots")
    err_default.max_refresh = 60.0
    err_default.spinner.update(text="[/完成]")
    c_toggle = _NoOptionsConsole(markup=False, emoji=False)
    p_def_toggle = Progress(
        err_default, console=c_toggle, get_time=clock, auto_refresh=False
    )
    p_def_toggle.make_tasks_table([active_task])
    assert set(err_default._render_mode_cache.keys()) == {TaskID(0)}
    c_toggle._markup = True
    with pytest.raises(MarkupError):
        p_def_toggle.make_tasks_table([active_task])
    assert set(err_default._render_mode_cache.keys()) == set(
        err_default._renderable_cache.keys()
    )
    c_toggle._markup = False
    p_def_toggle.make_tasks_table([active_task])
    assert err_default.spinner._text_markup == "[/完成]"
    assert c_toggle.options_calls == 0

    err_explicit = SpinnerColumn("dots", table_column=Column())
    err_explicit.max_refresh = 60.0
    err_explicit.spinner.update(text="[/完成]")
    p_exp_plain = Progress(
        err_explicit, console=c_plain, get_time=clock, auto_refresh=False
    )
    p_exp_rich = Progress(
        err_explicit, console=c_rich, get_time=clock, auto_refresh=False
    )
    p_exp_plain.make_tasks_table([active_task])
    assert TaskID(0) in err_explicit._renderable_cache
    assert TaskID(0) in err_explicit._render_mode_cache
    with pytest.raises(MarkupError):
        p_exp_rich.make_tasks_table([active_task])
    assert TaskID(0) not in err_explicit._renderable_cache
    assert TaskID(0) not in err_explicit._render_mode_cache
    assert err_explicit.spinner._text_markup == "[/完成]"

    # Standalone call raising MarkupError also evicts stale mode/renderable cache entries.
    p_exp_plain.make_tasks_table([active_task])
    with pytest.raises(MarkupError):
        err_explicit(active_task)
    assert TaskID(0) not in err_explicit._renderable_cache
    assert TaskID(0) not in err_explicit._render_mode_cache
    assert err_explicit.spinner._text_markup == "[/完成]"
    assert c_plain.options_calls == 0
    assert c_rich.options_calls == 0
