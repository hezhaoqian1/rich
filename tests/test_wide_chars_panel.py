"""Regression tests for fixed-width Panel with long CJK and emoji titles/subtitles."""

from __future__ import annotations

import io

import pytest

from rich import box
from rich.align import AlignMethod
from rich.cells import cell_len
from rich.console import Console
from rich.measure import Measurement
from rich.padding import PaddingDimensions
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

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


@pytest.mark.parametrize("subtitle_align", ["left", "center", "right"])
def test_panel_fit_expands_and_measures_for_cjk_emoji_subtitle(
    subtitle_align: AlignMethod,
) -> None:
    """Panel.fit expands and measures wide enough for a CJK/emoji subtitle without truncation."""
    console = _make_console(width=100)
    subtitle = "中英文混排副标题（全角标点）🚀"
    panel = Panel.fit("短", subtitle=subtitle, subtitle_align=subtitle_align)

    expected_width = cell_len(subtitle) + 6
    measurement = panel.__rich_measure__(console, console.options)
    assert measurement.minimum >= expected_width
    assert expected_width <= measurement.maximum < 100

    console.print(panel)
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 3
    assert subtitle in lines[2]
    assert "…" not in lines[2]
    rendered_width = cell_len(lines[0])
    assert rendered_width == expected_width
    assert [cell_len(line) for line in lines] == [rendered_width] * 3
    assert measurement.maximum >= rendered_width
    assert lines[0].startswith("╭") and lines[0].endswith("╮")
    assert lines[1].startswith("│") and lines[1].endswith("│")
    assert "短" in lines[1]
    assert lines[2].startswith("╰") and lines[2].endswith("╯")


def test_panel_fit_widens_for_subtitle_longer_than_title() -> None:
    """Panel.fit widens to fit a CJK/emoji subtitle wider than both content and title."""
    console = _make_console(width=100)
    title = "标题"
    subtitle = "比标题更长的中文副标题 👍🏽"
    panel = Panel.fit("短", title=title, subtitle=subtitle)

    expected_width = cell_len(subtitle) + 6
    measurement = panel.__rich_measure__(console, console.options)
    assert measurement.maximum >= expected_width

    console.print(panel)
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 3
    assert title in lines[0]
    assert subtitle in lines[2]
    assert "…" not in lines[0]
    assert "…" not in lines[2]
    assert [cell_len(line) for line in lines] == [expected_width] * 3
    assert lines[0].startswith("╭") and lines[0].endswith("╮")
    assert lines[1].startswith("│") and lines[1].endswith("│")
    assert lines[2].startswith("╰") and lines[2].endswith("╯")


@pytest.mark.parametrize("subtitle_align", ["left", "center", "right"])
@pytest.mark.parametrize("expand", [True, False])
def test_panel_fixed_width_caps_overflowing_cjk_subtitle_at_panel_width(
    subtitle_align: AlignMethod, expand: bool
) -> None:
    """Fixed-width Panel(..., width=16, subtitle=...) caps long CJK/emoji subtitle at width=16."""
    console = _make_console(width=80)
    panel = Panel(
        "内容",
        width=16,
        subtitle="这是一个超出面板宽度的中文副标题 🚀",
        subtitle_align=subtitle_align,
        expand=expand,
    )
    assert console.measure(panel) == Measurement(16, 16)

    console.print(panel)
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 3
    assert [cell_len(line) for line in lines] == [16, 16, 16]
    assert lines[0].startswith("╭") and lines[0].endswith("╮")
    assert lines[1].startswith("│") and lines[1].endswith("│")
    assert "内容" in lines[1]
    assert lines[2].startswith("╰") and lines[2].endswith("╯")
    assert "这是一个" in lines[2]
    assert "🚀" not in lines[2]


def test_panel_with_cjk_subtitle_nested_inside_table_cell_not_truncated() -> None:
    """Panels with CJK subtitles (custom padding and Panel.fit) nested in Table cells stay intact."""
    console = _make_console(width=80)
    sub_padded = "中英文副标题"
    sub_fit = "中文副标题"
    padded_panel = Panel("内容", padding=(0, 3), subtitle=sub_padded)
    fit_panel = Panel.fit("短", subtitle=sub_fit)

    assert (
        padded_panel.__rich_measure__(console, console.options).maximum
        >= cell_len(sub_padded) + 6
    )
    assert (
        fit_panel.__rich_measure__(console, console.options).maximum
        >= cell_len(sub_fit) + 6
    )

    table = Table(box=box.SQUARE)
    table.add_column("带边距面板")
    table.add_column("自适应面板")
    table.add_row(padded_panel, fit_panel)

    console.print(table)
    lines = console.export_text(styles=False).splitlines()

    assert lines
    assert len({cell_len(line) for line in lines}) == 1
    assert cell_len(lines[0]) <= 80
    rendered = "\n".join(lines)
    assert sub_padded in rendered
    assert sub_fit in rendered
    assert "…" not in rendered


def test_panel_subtitle_edge_cases_clamping_empty_and_expand_false() -> None:
    """Subtitle wider than console clamps cleanly, empty subtitle matches None, expand=False fits."""
    # Subtitle wider than options.max_width must clamp strictly to max_width
    huge_subtitle = "超长中文副标题用于验证绝不超过终端最大宽度限制 🚀🔥"
    for panel in (
        Panel.fit("短", subtitle=huge_subtitle),
        Panel("短", subtitle=huge_subtitle),
    ):
        narrow_console = _make_console(width=24)
        assert narrow_console.measure(panel).maximum <= 24
        narrow_console.print(panel)
        narrow_lines = narrow_console.export_text(styles=False).splitlines()
        assert len(narrow_lines) == 3
        assert [cell_len(line) for line in narrow_lines] == [24, 24, 24]
        assert narrow_lines[0].startswith("╭") and narrow_lines[0].endswith("╮")
        assert narrow_lines[2].startswith("╰") and narrow_lines[2].endswith("╯")

    # Empty subtitle="" behaves identically to subtitle=None
    con_empty = _make_console(width=60)
    con_none = _make_console(width=60)
    p_empty = Panel.fit("内容", subtitle="")
    p_none = Panel.fit("内容", subtitle=None)
    assert con_empty.measure(p_empty) == con_none.measure(p_none)
    con_empty.print(p_empty)
    con_none.print(p_none)
    assert con_empty.export_text(styles=False) == con_none.export_text(styles=False)

    # Panel(expand=False, title=..., subtitle=...) expands cleanly to fit subtitle
    con_no_expand = _make_console(width=80)
    title = "主标题"
    subtitle = "较长的中英文副标题 test 🚀"
    p_no_expand = Panel("短", expand=False, title=title, subtitle=subtitle)
    expected_width = cell_len(subtitle) + 6
    measurement = p_no_expand.__rich_measure__(con_no_expand, con_no_expand.options)
    assert expected_width <= measurement.maximum < 80
    con_no_expand.print(p_no_expand)
    no_expand_lines = con_no_expand.export_text(styles=False).splitlines()
    assert len(no_expand_lines) == 3
    assert title in no_expand_lines[0]
    assert subtitle in no_expand_lines[2]
    assert "…" not in no_expand_lines[2]
    assert [cell_len(line) for line in no_expand_lines] == [expected_width] * 3


@pytest.mark.parametrize(
    "title,subtitle,padding,expected_width",
    [
        ("中文标题长一点", None, 0, 20),
        ("中文标题", None, (0, 3), 14),
        (None, "中文副标题长一点", 0, 22),
        (None, "中文副标题", (0, 3), 16),
    ],
)
def test_panel_measure_matches_rendered_width_for_non_default_padding(
    title: str | None,
    subtitle: str | None,
    padding: PaddingDimensions,
    expected_width: int,
) -> None:
    """Title/subtitle measurement uses +4 border width independent of body padding (no truncation or phantom space)."""
    console = _make_console(width=80)
    panel = Panel.fit("OK", title=title, subtitle=subtitle, padding=padding)

    measurement = panel.__rich_measure__(console, console.options)
    assert measurement == Measurement(expected_width, expected_width)

    console.print(panel)
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 3
    assert [cell_len(line) for line in lines] == [expected_width] * 3
    if title is not None:
        assert title in lines[0]
    if subtitle is not None:
        assert subtitle in lines[2]

    # When nested in a Table cell with padding=0, neither title nor subtitle is truncated
    if padding == 0:
        table_console = _make_console(width=80)
        table = Table(box=box.SQUARE)
        table.add_column("Panel")
        table.add_row(panel)
        table_console.print(table)
        rendered_table = table_console.export_text(styles=False)
        if title is not None:
            assert title in rendered_table
        if subtitle is not None:
            assert subtitle in rendered_table


def test_panel_overflow_ignore_on_annotations_or_console_options_never_shatters_borders() -> (
    None
):
    """overflow='ignore' on Text title/subtitle or ConsoleOptions cannot overflow fixed Panel borders."""
    title_text = Text("中文长标题溢出边框测试🚀", overflow="ignore")
    subtitle_text = Text("中文长副标题溢出边框测试👍🏽", overflow="ignore")

    # 1. Text(..., overflow="ignore") directly on title and subtitle
    con_text = _make_console(width=60)
    panel_text = Panel("OK", title=title_text, subtitle=subtitle_text, width=12)
    con_text.print(panel_text)
    lines_text = con_text.export_text(styles=False).splitlines()

    assert len(lines_text) == 3
    assert [cell_len(line) for line in lines_text] == [12, 12, 12]
    assert lines_text[0].startswith("╭") and lines_text[0].endswith("╮")
    assert lines_text[1].startswith("│") and lines_text[1].endswith("│")
    assert lines_text[2].startswith("╰") and lines_text[2].endswith("╯")
    # Caller Text instances must not be mutated
    assert title_text.overflow == "ignore"
    assert subtitle_text.overflow == "ignore"

    # 2. Inherited overflow="ignore" via console.print(..., overflow="ignore")
    con_opts = _make_console(width=60)
    panel_str = Panel(
        "OK",
        title="中文长标题溢出边框测试🚀",
        subtitle="中文长副标题溢出边框测试👍🏽",
        width=12,
    )
    con_opts.print(panel_str, overflow="ignore")
    lines_opts = con_opts.export_text(styles=False).splitlines()

    assert len(lines_opts) == 3
    assert [cell_len(line) for line in lines_opts] == [12, 12, 12]
    assert lines_opts[0].startswith("╭") and lines_opts[0].endswith("╮")
    assert lines_opts[1].startswith("│") and lines_opts[1].endswith("│")
    assert lines_opts[2].startswith("╰") and lines_opts[2].endswith("╯")

    # 3. Combined Text(..., overflow="ignore") + console.print(..., overflow="ignore")
    # Pre-fix, align_text skipped truncation (negative excess_space -> untruncated Text.assemble)
    # and inherited options.overflow="ignore" shattered borders to 30+ cells wide!
    con_both = _make_console(width=60)
    con_both.print(panel_text, overflow="ignore")
    lines_both = con_both.export_text(styles=False).splitlines()

    assert len(lines_both) == 3
    assert [cell_len(line) for line in lines_both] == [12, 12, 12]
    assert lines_both[0].startswith("╭") and lines_both[0].endswith("╮")
    assert lines_both[1].startswith("│") and lines_both[1].endswith("│")
    assert lines_both[2].startswith("╰") and lines_both[2].endswith("╯")
    assert title_text.overflow == "ignore"
    assert subtitle_text.overflow == "ignore"


def test_panel_inherited_and_text_justify_right_preserves_symmetric_border_padding() -> (
    None
):
    """Inherited justify='right' (Table column, console.print, or Text) never jams Panel borders."""
    # 1. Nested inside a right-aligned Table column
    con_table = _make_console(width=40)
    table = Table(box=box.SQUARE)
    table.add_column("右对齐", justify="right")
    table.add_row(Panel.fit("OK", title="中文标题", subtitle="中文副标题"))
    con_table.print(table)
    table_lines = con_table.export_text(styles=False).splitlines()
    rendered_table = "\n".join(table_lines)

    assert table_lines
    assert len({cell_len(line) for line in table_lines}) == 1
    assert "─ 中文标题 ─" in rendered_table
    assert "─ 中文副标题 ─" in rendered_table
    assert "─  中文标题─" not in rendered_table
    assert "─  中文副标题─" not in rendered_table

    # 2. Direct console.print(..., justify="right") (both title-only and title+subtitle)
    con_print = _make_console(width=40)
    con_print.print(
        Panel.fit("OK", title="中文标题", subtitle="中文副标题"), justify="right"
    )
    print_lines = con_print.export_text(styles=False).splitlines()

    assert len(print_lines) == 3
    assert [cell_len(line) for line in print_lines] == [40, 40, 40]
    assert [cell_len(line.strip()) for line in print_lines] == [16, 16, 16]
    assert "─ 中文标题 ─" in print_lines[0]
    assert "─ 中文副标题 ─" in print_lines[2]
    assert "─  中文标题─" not in print_lines[0]
    assert "─  中文副标题─" not in print_lines[2]

    con_title_only = _make_console(width=40)
    con_title_only.print(Panel.fit("OK", title="中文标题"), justify="right")
    title_only_lines = con_title_only.export_text(styles=False).splitlines()

    assert len(title_only_lines) == 3
    assert [cell_len(line) for line in title_only_lines] == [40, 40, 40]
    assert [cell_len(line.strip()) for line in title_only_lines] == [14, 14, 14]
    assert "╭─ 中文标题 ─╮" in title_only_lines[0]
    assert "─  中文标题─" not in title_only_lines[0]

    # 3. Text(..., justify="right") passed directly as title/subtitle
    title_right = Text("中文标题", justify="right")
    subtitle_right = Text("中文副标题", justify="right")
    con_text = _make_console(width=40)
    con_text.print(Panel.fit("OK", title=title_right, subtitle=subtitle_right))
    text_lines = con_text.export_text(styles=False).splitlines()

    assert len(text_lines) == 3
    assert [cell_len(line) for line in text_lines] == [16, 16, 16]
    assert "─ 中文标题 ─" in text_lines[0]
    assert "─ 中文副标题 ─" in text_lines[2]
    assert "─  中文标题─" not in text_lines[0]
    assert "─  中文副标题─" not in text_lines[2]
    # Caller Text instances must not be mutated
    assert title_right.justify == "right"
    assert subtitle_right.justify == "right"


def test_panel_explicit_overflow_ellipsis_on_title_and_subtitle_preserved() -> None:
    """Explicit Text(..., overflow='ellipsis') on Panel title/subtitle still truncates with ellipsis."""
    title_ell = Text("超长中文标题显式省略🚀", overflow="ellipsis")
    subtitle_ell = Text("超长中文副标题显式省略👍🏽", overflow="ellipsis")
    console = _make_console(width=60)
    panel = Panel("OK", title=title_ell, subtitle=subtitle_ell, width=14)
    console.print(panel)
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 3
    assert [cell_len(line) for line in lines] == [14, 14, 14]
    assert lines[0].startswith("╭") and lines[0].endswith("╮")
    assert "…" in lines[0]
    assert "🚀" not in lines[0]
    assert lines[2].startswith("╰") and lines[2].endswith("╯")
    assert "…" in lines[2]
    assert "👍🏽" not in lines[2]
    assert title_ell.overflow == "ellipsis"
    assert subtitle_ell.overflow == "ellipsis"
