"""Regression tests for compact emoji/CJK SpinnerColumn width handling in Progress."""

from __future__ import annotations

import io

import pytest

from rich._spinners import SPINNERS
from rich.cells import cell_len
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn
from rich.table import Column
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
        (40, "正在处理中文任务描述数据集下载"),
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
    assert not output.startswith(" …")
    assert not output.startswith("…")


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


def test_all_builtin_spinners_match_compact_width_threshold() -> None:
    """Every built-in spinner gets no_wrap=True iff all frames are at most 4 cells wide."""
    for name in SPINNERS:
        column = SpinnerColumn(name)
        max_frame_width = max(cell_len(frame) for frame in column.spinner.frames)
        assert column.get_table_column().no_wrap is (max_frame_width <= 4), name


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
    "finished_text,expected_no_wrap",
    [
        ("[green]✅[/green]", True),
        ("[bold green]:white_check_mark:[/bold green]", True),
        ("[bold green]完成[/bold green]", True),
        ("[link=https://example.com/very/long/url]✅[/link]", True),
        (r"\[x]", True),
        (Text("✅", style="green"), True),
        (Text("完成", style="green"), True),
        (Text("[green]✅[/green]"), False),
        (Text.from_ansi("\x1b[32m✅\x1b[0m"), True),
        (Text.from_ansi("\x1b[32m完成\x1b[0m"), True),
        (Text.from_ansi("\x1b[32mCompleted!\x1b[0m"), False),
        ("👨‍👩‍👧‍👦", True),
        ("🇨🇳", True),
        ("👍🏽", True),
        ("✔️", True),
        ("", True),
        (" ", True),
        ("[green]Completed[/green]", False),
        ("Completed!", False),
        ("已完成", False),
        ("任务已完成", False),
        (Text("Completed!", style="green"), False),
        (r"\[bold]", False),
        ("✅\n完成", True),
        ("abc\r\ndef", True),
        ("abc\rdef", False),
        ("12345\n6", False),
        (Text("abc\u2028def"), False),
        ("\t", False),
        (Text("\t", tab_size=0), True),
        (Text("\t", tab_size=2), True),
        (Text("\t", tab_size=4), True),
        (Text("\t", tab_size=5), False),
        (Text("a\tb", tab_size=2), True),
    ],
)
def test_finished_text_measured_by_rendered_cell_width(
    finished_text: str | Text, expected_no_wrap: bool
) -> None:
    """Markup tags, emoji shortcodes, ZWJ/flag clusters, and Text objects use rendered cell width."""
    column = SpinnerColumn("dots", finished_text=finished_text)
    assert column.get_table_column().no_wrap is expected_no_wrap


def test_mutated_finished_text_raw_markup_invalid_markup_and_renderables() -> None:
    """Post-init mutation of finished_text handles markup str, MarkupError, control codes, and non-Text renderables."""
    column = SpinnerColumn("dots")
    assert column.get_table_column().no_wrap is True

    # Raw markup str with 17 raw chars but 2 rendered cells must stay compact.
    setattr(column, "finished_text", "[green]✅[/green]")
    assert column.get_table_column().no_wrap is True

    setattr(column, "finished_text", "[bold green]Completed![/bold green]")
    assert column.get_table_column().no_wrap is False

    # Actual MarkupError cases fall back to control-stripped literal width without raising.
    setattr(column, "finished_text", "[/invalid]")
    assert column.get_table_column().no_wrap is False

    setattr(column, "finished_text", "[/x]")
    assert column.get_table_column().no_wrap is True

    # Control code (\r) is stripped by Text; must not be treated as a line break.
    setattr(column, "finished_text", "abc\r[/d]")
    assert column.get_table_column().no_wrap is False

    setattr(column, "finished_text", "[red]ok[/blue]")
    assert column.get_table_column().no_wrap is False

    # Non-TextType renderable falls back safely to default Column() without raising.
    setattr(column, "finished_text", Panel("hi"))
    assert column.get_table_column().no_wrap is False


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
    assert column.get_table_column().no_wrap is True

    # Empty frames with wide spinner.text must not be misclassified as compact.
    column.spinner.update(text="Loading data...")
    assert column.get_table_column().no_wrap is False
    column.spinner.update(text="1234")
    assert column.get_table_column().no_wrap is False
    column.spinner.update(text="ok")
    assert column.get_table_column().no_wrap is True

    # Spinner.render() wraps frames with Text(frame) (no markup parsing), so literal brackets count.
    column.set_spinner("dots")
    column.spinner.frames = ["⠋", "[green]✓[/green]"]
    assert column.get_table_column().no_wrap is False

    column.spinner.frames = ["⠋", "WIDE!"]
    assert column.get_table_column().no_wrap is False

    # Control codes stripped by Text(...) must not split lines or under-report width.
    for frame_with_control in [
        "abc\rdef",
        "abc\x0bdef\nx",
        "abc\x0cdef\nx",
        "abc\rdef\nx",
    ]:
        column.set_spinner("dots")
        column.spinner.frames = [frame_with_control]
        assert column.get_table_column().no_wrap is False, repr(frame_with_control)

    column.set_spinner("dots")
    column.spinner.frames = ["abc\r\ndef"]
    assert column.get_table_column().no_wrap is True

    # Spinner.update(text=...) adds " " + text via Text.assemble(..., tab_size=8).
    column.set_spinner("dots")
    column.spinner.update(text="[green]✓[/green]")
    assert column.get_table_column().no_wrap is True

    column.spinner.update(text="Loading data...")
    assert column.get_table_column().no_wrap is False

    # Text.assemble resets tab_size to 8 even if spinner.text had a smaller tab_size.
    column.set_spinner("dots")
    column.spinner.update(text=Text("\t", tab_size=0))
    assert column.get_table_column().no_wrap is False

    column.set_spinner("dots")
    column.spinner.update(text=Text("\t", tab_size=2))
    assert column.get_table_column().no_wrap is False

    # Multiline frame + spinner.text is measured on the actual assembled lines.
    column.set_spinner("dots")
    column.spinner.frames = ["abc\nd"]
    column.spinner.update(text="ef")
    assert column.get_table_column().no_wrap is True

    column.set_spinner("dots")
    column.spinner.frames = ["a"]
    column.spinner.update(text="b\ncdef")
    assert column.get_table_column().no_wrap is True

    column.set_spinner("dots")
    column.spinner.frames = ["a"]
    column.spinner.update(text="bcde\nf")
    assert column.get_table_column().no_wrap is False

    # Falsy spinner.text (such as None) is ignored by Spinner.render(), rendering only the frame.
    column.set_spinner("dots")
    setattr(column.spinner, "text", None)
    assert column.get_table_column().no_wrap is True

    # Truthy control-only spinner.text still appends a space in Spinner.render().
    column.set_spinner("dots")
    column.spinner.frames = ["完成"]
    column.spinner.text = "\r"
    assert column.get_table_column().no_wrap is False

    column.set_spinner("dots")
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
