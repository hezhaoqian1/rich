"""Regression tests for fixed-width Panel with long CJK and emoji titles/subtitles."""

from __future__ import annotations

from collections.abc import Iterable
import functools
import io
import re

import pytest

from rich import box
from rich._unicode_data._versions import VERSIONS
from rich.align import AlignMethod
from rich.cells import cell_len
from rich.console import (
    Console,
    ConsoleOptions,
    OverflowMethod,
    RenderableType,
    RenderResult,
)
from rich.measure import Measurement
from rich.padding import Padding, PaddingDimensions
from rich.panel import Panel
from rich.segment import ControlType, Segment
from rich.style import Style, StyleType
from rich.table import Table
from rich.text import Span, Text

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


@pytest.mark.parametrize("box_style", [box.SQUARE, box.ROUNDED])
def test_panel_narrow_width_5_ascii_title_and_subtitle_unpad_instead_of_blank_notch(
    box_style: box.Box,
) -> None:
    """At width=5, single-cell titles/subtitles unpad to fit instead of rendering blank notches."""
    console = _make_console(width=40)
    panel = Panel("x", box=box_style, title="A", subtitle="B", width=5)
    console.print(panel)
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 3
    assert [cell_len(line) for line in lines] == [5, 5, 5]
    assert (
        lines[0]
        == f"{box_style.top_left}{box_style.top}A{box_style.top}{box_style.top_right}"
    )
    assert (
        lines[2]
        == f"{box_style.bottom_left}{box_style.bottom}B{box_style.bottom}{box_style.bottom_right}"
    )


@pytest.mark.parametrize(
    "label,expected_visible",
    [
        ("中文", "中"),
        ("，。", "，"),
        ("1️⃣", "1️⃣"),
        ("👍🏽", "👍🏽"),
        ("☝🏽", "☝🏽"),
        ("👨‍👩‍👧‍👦", "👨‍👩‍👧‍👦"),
        ("🇨🇳", "🇨🇳"),
        ("🚀", "🚀"),
    ],
)
def test_panel_narrow_width_6_wide_char_title_and_subtitle_unpad_to_visible_glyph(
    label: str, expected_visible: str
) -> None:
    """At width=6, 2-cell CJK/punctuation/emoji titles and subtitles unpad instead of blank notches."""
    console = _make_console(width=40)
    panel = Panel("x", box=box.SQUARE, title=label, subtitle=label, width=6)
    console.print(panel)
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 3
    assert [cell_len(line) for line in lines] == [6, 6, 6]
    assert lines[0] == f"┌─{expected_visible}─┐"
    assert lines[2] == f"└─{expected_visible}─┘"


@pytest.mark.parametrize("label", ["中文", "，。", "1️⃣", "👍🏽", "👨‍👩‍👧‍👦", "🚀"])
def test_panel_narrow_width_5_two_cell_title_and_subtitle_emit_solid_borders(
    label: str,
) -> None:
    """At width=5 (1 cell available), 2-cell titles/subtitles emit solid borders instead of blank notches."""
    console = _make_console(width=40)
    panel = Panel("x", box=box.SQUARE, title=label, subtitle=label, width=5)
    console.print(panel)
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 3
    assert [cell_len(line) for line in lines] == [5, 5, 5]
    assert lines[0] == "┌───┐"
    assert lines[2] == "└───┘"


def test_panel_narrow_ellipsis_title_and_subtitle_unpad_and_solid_fallback() -> None:
    """Ellipsis titles/subtitles unpad at narrow widths (e.g. w=7 -> ┌─中…─┐) and emit solid borders when no char fits."""
    title_cjk = Text("中文标题", overflow="ellipsis")
    subtitle_cjk = Text("中文副标题", overflow="ellipsis")

    # w=7 (3 cells available): unpads to "中…" instead of ghost-space "  …"
    con_7 = _make_console(width=40)
    con_7.print(
        Panel("x", box=box.SQUARE, title=title_cjk, subtitle=subtitle_cjk, width=7)
    )
    lines_7 = con_7.export_text(styles=False).splitlines()
    assert lines_7[0] == "┌─中…─┐"
    assert lines_7[2] == "└─中…─┘"
    assert [cell_len(line) for line in lines_7] == [7, 7, 7]

    # w=6 (2 cells) and w=5 (1 cell): 2-cell char + ellipsis cannot fit -> solid borders
    for width, expected_top, expected_bottom in (
        (6, "┌────┐", "└────┘"),
        (5, "┌───┐", "└───┘"),
    ):
        con_narrow = _make_console(width=40)
        con_narrow.print(
            Panel(
                "x",
                box=box.SQUARE,
                title=title_cjk,
                subtitle=subtitle_cjk,
                width=width,
            )
        )
        narrow_lines = con_narrow.export_text(styles=False).splitlines()
        assert narrow_lines[0] == expected_top
        assert narrow_lines[2] == expected_bottom
        assert [cell_len(line) for line in narrow_lines] == [width, width, width]

    # w=8 (4 cells): padded " 中…" keeps visible content -> unchanged padded behavior
    con_8 = _make_console(width=40)
    con_8.print(
        Panel("x", box=box.SQUARE, title=title_cjk, subtitle=subtitle_cjk, width=8)
    )
    lines_8 = con_8.export_text(styles=False).splitlines()
    assert lines_8[0] == "┌─ 中…─┐"
    assert lines_8[2] == "└─ 中…─┘"
    assert [cell_len(line) for line in lines_8] == [8, 8, 8]

    # Short titles that fit unpadded under overflow="ellipsis" do not get erased into "…" / " …"
    con_short = _make_console(width=40)
    con_short.print(
        Panel(
            "x",
            box=box.SQUARE,
            title=Text("A", overflow="ellipsis"),
            subtitle=Text("B", overflow="ellipsis"),
            width=5,
        )
    )
    short_lines = con_short.export_text(styles=False).splitlines()
    assert short_lines[0] == "┌─A─┐"
    assert short_lines[2] == "└─B─┘"

    con_single_cjk = _make_console(width=40)
    con_single_cjk.print(
        Panel(
            "x",
            box=box.SQUARE,
            title=Text("中", overflow="ellipsis"),
            subtitle=Text("文", overflow="ellipsis"),
            width=6,
        )
    )
    single_cjk_lines = con_single_cjk.export_text(styles=False).splitlines()
    assert single_cjk_lines[0] == "┌─中─┐"
    assert single_cjk_lines[2] == "└─文─┘"

    assert title_cjk.overflow == "ellipsis"
    assert subtitle_cjk.overflow == "ellipsis"


def test_panel_narrow_unpad_preserves_styles_spans_and_solid_border_style() -> None:
    """Unpadded narrow titles/subtitles keep Text.style, markup spans, and panel/border styles intact."""
    # 1. Text.style + panel background + border_style
    con_style = _make_console(width=40)
    panel_style = Panel(
        "x",
        box=box.SQUARE,
        style="on blue",
        border_style="yellow",
        title=Text("中文", style="red"),
        subtitle=Text("副题", style="green bold"),
        width=6,
    )
    rendered_lines = con_style.render_lines(panel_style, con_style.options, pad=False)
    expected_border = Style.parse("yellow on blue")
    assert rendered_lines[0] == [
        Segment("┌─", expected_border),
        Segment("中", Style.parse("red on blue")),
        Segment("─┐", expected_border),
    ]
    assert rendered_lines[2] == [
        Segment("└─", expected_border),
        Segment("副", Style.parse("green bold on blue")),
        Segment("─┘", expected_border),
    ]

    # 2. Inner markup spans remain aligned to index 0 after unpadding (not shifted by +1)
    con_spans = _make_console(width=40)
    panel_spans = Panel(
        "x",
        box=box.SQUARE,
        title="[bold cyan]中文[/][magenta]标题[/]",
        subtitle="[bold green]副[/][yellow]题[/]",
        width=6,
    )
    span_lines = con_spans.render_lines(panel_spans, con_spans.options, pad=False)
    title_seg = span_lines[0][1]
    subtitle_seg = span_lines[2][1]
    assert title_seg.text == "中"
    assert title_seg.style == Style.parse("bold cyan")
    assert subtitle_seg.text == "副"
    assert subtitle_seg.style == Style.parse("bold green")

    # 3. Solid fallback at width=5 carries border_style cleanly
    con_solid = _make_console(width=40)
    panel_solid = Panel(
        "x",
        box=box.SQUARE,
        style="on blue",
        border_style="yellow",
        title=Text("中文", style="red"),
        subtitle=Text("中文", style="green"),
        width=5,
    )
    solid_lines = con_solid.render_lines(panel_solid, con_solid.options, pad=False)
    assert solid_lines[0] == [Segment("┌───┐", expected_border)]
    assert solid_lines[2] == [Segment("└───┘", expected_border)]


def test_panel_narrow_edge_cases_whitespace_ellipsis_literal_ignore_and_fit() -> None:
    """Explicit whitespace, literal '…', overflow='ignore', and Panel.fit behave cleanly at narrow widths."""
    # Explicit whitespace-only title keeps its space notch at both normal and narrow widths
    con_ws_wide = _make_console(width=40)
    con_ws_wide.print(Panel("x", box=box.SQUARE, title=" ", width=10))
    ws_wide = con_ws_wide.export_text(styles=False).splitlines()
    assert ws_wide[0] == "┌──   ───┐"

    con_ws_narrow = _make_console(width=40)
    con_ws_narrow.print(Panel("x", box=box.SQUARE, title=" ", width=5))
    ws_narrow = con_ws_narrow.export_text(styles=False).splitlines()
    assert ws_narrow[0] == "┌─ ─┐"

    con_ws_ell = _make_console(width=40)
    con_ws_ell.print(
        Panel("x", box=box.SQUARE, title=Text(" ", overflow="ellipsis"), width=5)
    )
    ws_ell = con_ws_ell.export_text(styles=False).splitlines()
    assert ws_ell[0] == "┌─ ─┐"

    # Literal "…" and "……" are never erased into solid borders and preserve spans
    con_lit_5 = _make_console(width=40)
    lit_ellipsis = Text("…", overflow="ellipsis", spans=[Span(0, 1, "bold red")])
    lit_lines_5 = con_lit_5.render_lines(
        Panel("x", box=box.SQUARE, title=lit_ellipsis, width=5),
        con_lit_5.options,
        pad=False,
    )
    assert "".join(seg.text for seg in lit_lines_5[0]) == "┌─…─┐"
    assert lit_lines_5[0][1].text == "…"
    assert lit_lines_5[0][1].style == Style.parse("bold red")

    con_lit_crop_6 = _make_console(width=40)
    con_lit_crop_6.print(Panel("x", box=box.SQUARE, title="…", width=6))
    assert con_lit_crop_6.export_text(styles=False).splitlines()[0] == "┌─ …─┐"

    con_double_ell_5 = _make_console(width=40)
    con_double_ell_5.print(
        Panel("x", box=box.SQUARE, title=Text("……", overflow="ellipsis"), width=5)
    )
    assert con_double_ell_5.export_text(styles=False).splitlines()[0] == "┌─…─┐"

    con_double_ell_6 = _make_console(width=40)
    con_double_ell_6.print(
        Panel("x", box=box.SQUARE, title=Text("……", overflow="ellipsis"), width=6)
    )
    assert con_double_ell_6.export_text(styles=False).splitlines()[0] == "┌─……─┐"

    # overflow="ignore" still unpads at w=6 and falls back to solid at w=5 without mutating caller Text
    title_ign = Text("中文", overflow="ignore")
    subtitle_ign = Text("副题", overflow="ignore")
    con_ign_6 = _make_console(width=40)
    con_ign_6.print(
        Panel("x", box=box.SQUARE, title=title_ign, subtitle=subtitle_ign, width=6)
    )
    ign_6 = con_ign_6.export_text(styles=False).splitlines()
    assert ign_6[0] == "┌─中─┐"
    assert ign_6[2] == "└─副─┘"

    con_ign_5 = _make_console(width=40)
    con_ign_5.print(
        Panel("x", box=box.SQUARE, title=title_ign, subtitle=subtitle_ign, width=5)
    )
    ign_5 = con_ign_5.export_text(styles=False).splitlines()
    assert ign_5[0] == "┌───┐"
    assert ign_5[2] == "└───┘"
    assert title_ign.overflow == "ignore"
    assert subtitle_ign.overflow == "ignore"

    # Normal padded widths remain untouched (w=7 with padded visible content)
    con_norm_7 = _make_console(width=40)
    con_norm_7.print(Panel("x", box=box.SQUARE, title="A", subtitle="中文", width=7))
    norm_7 = con_norm_7.export_text(styles=False).splitlines()
    assert norm_7[0] == "┌─ A ─┐"
    assert norm_7[2] == "└─ 中─┘"

    # Panel.fit on narrow Console(width=5/6/7) also unpads / solid-falls-back cleanly
    con_fit_5 = _make_console(width=5)
    con_fit_5.print(Panel.fit("x", box=box.SQUARE, title="中文", subtitle="A"))
    fit_5 = con_fit_5.export_text(styles=False).splitlines()
    assert fit_5[0] == "┌───┐"
    assert fit_5[2] == "└─A─┘"

    con_fit_6 = _make_console(width=6)
    con_fit_6.print(Panel.fit("x", box=box.SQUARE, title="中文", subtitle="1️⃣"))
    fit_6 = con_fit_6.export_text(styles=False).splitlines()
    assert fit_6[0] == "┌─中─┐"
    assert fit_6[2] == "└─1️⃣─┘"

    # Zero-width prefix before CJK never fools surviving-content detection
    con_zwsp_6 = _make_console(width=40)
    con_zwsp_6.print(Panel("x", box=box.SQUARE, title="\u200b中文", width=6))
    assert con_zwsp_6.export_text(styles=False).splitlines()[0] == "┌─\u200b中─┐"

    con_zwsp_5 = _make_console(width=40)
    con_zwsp_5.print(Panel("x", box=box.SQUARE, title="\u200b中文", width=5))
    assert con_zwsp_5.export_text(styles=False).splitlines()[0] == "┌───┐"

    con_zwsp_ell_7 = _make_console(width=40)
    con_zwsp_ell_7.print(
        Panel(
            "x",
            box=box.SQUARE,
            title=Text("\u200b中文标题", overflow="ellipsis"),
            width=7,
        )
    )
    assert con_zwsp_ell_7.export_text(styles=False).splitlines()[0] == "┌─\u200b中…─┐"


@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize("overflow", ["crop", "ellipsis", "fold", "ignore"])
def test_panel_border_width_and_no_blank_notch_invariant_widths_1_to_20(
    align: AlignMethod, overflow: OverflowMethod
) -> None:
    """Across widths 1..20, Panel borders always have exact width and never render erased blank/ghost-ellipsis notches."""
    samples = (
        "A",
        "Hello",
        "中文",
        "中文标题",
        "，。！？",
        "1️⃣2️⃣",
        "👍🏽",
        "☝🏽",
        "👨‍👩‍👧‍👦",
        "🇺🇸\u200d🇬🇧",
    )
    for sample in samples:
        title = Text(sample, overflow=overflow)
        subtitle = Text(sample, overflow=overflow)
        for width in range(1, 21):
            console = _make_console(width=width)
            panel = Panel(
                "x",
                box=box.SQUARE,
                title=title,
                title_align=align,
                subtitle=subtitle,
                subtitle_align=align,
                padding=0,
            )
            console.print(panel)
            lines = console.export_text(styles=False).splitlines()
            assert lines
            assert all(
                cell_len(line) == width for line in lines
            ), f"width={width}, sample={sample!r}, align={align}, overflow={overflow}, lines={lines!r}"
            if width >= 5:
                for border, left_corner, edge, right_corner in (
                    (lines[0], "┌", "─", "┐"),
                    (lines[-1], "└", "─", "┘"),
                ):
                    assert border.startswith(left_corner) and border.endswith(
                        right_corner
                    )
                    inner = border[1:-1]
                    if inner != edge * (width - 2):
                        # Strip border chrome ("─") from the border interior; real content must remain
                        content = inner.strip(edge)
                        stripped = content.strip()
                        assert (
                            stripped != ""
                        ), f"Blank notch at width={width}, sample={sample!r}, border={border!r}"
                        assert (
                            stripped != "…"
                        ), f"Ghost ellipsis notch at width={width}, sample={sample!r}, border={border!r}"
        assert title.overflow == overflow
        assert subtitle.overflow == overflow


def test_panel_narrow_zero_width_trapped_spaces_do_not_mask_erasure() -> None:
    """Zero-width chars wrapping spaces (e.g. ZWSP/LRM) cannot fool surviving-content detection."""
    # w=7 (3 cells): unpadded "\u200b \u200b中文" -> "\u200b \u200b中" fits visibly instead of blank notch
    con_7 = _make_console(width=40)
    con_7.print(
        Panel(
            "x",
            box=box.SQUARE,
            title="\u200b \u200b中文",
            subtitle="\u200b \u200b中文",
            width=7,
        )
    )
    lines_7 = con_7.export_text(styles=False).splitlines()
    assert lines_7[0] == "┌─\u200b \u200b中─┐"
    assert lines_7[2] == "└─\u200b \u200b中─┘"

    # w=6 (2 cells): neither padded nor unpadded can fit "中" -> solid borders instead of blank notch
    con_6 = _make_console(width=40)
    con_6.print(
        Panel(
            "x",
            box=box.SQUARE,
            title="\u200b \u200b中文",
            subtitle="\u200b \u200b中文",
            width=6,
        )
    )
    lines_6 = con_6.export_text(styles=False).splitlines()
    assert lines_6[0] == "┌────┐"
    assert lines_6[2] == "└────┘"

    # w=8 (4 cells) with overflow="ellipsis": unpads to "\u200b \u200b中…" instead of ghost ellipsis
    con_8 = _make_console(width=40)
    con_8.print(
        Panel(
            "x",
            box=box.SQUARE,
            title=Text("\u200b \u200b中文标题", overflow="ellipsis"),
            subtitle=Text("\u200b \u200b中文副标题", overflow="ellipsis"),
            width=8,
        )
    )
    lines_8 = con_8.export_text(styles=False).splitlines()
    assert lines_8[0] == "┌─\u200b \u200b中…─┐"
    assert lines_8[2] == "└─\u200b \u200b中…─┘"

    # BiDi LTR mark wrapping space before CJK also unpads cleanly
    con_lrm = _make_console(width=40)
    con_lrm.print(Panel("x", box=box.SQUARE, title="\u200e \u200e中文", width=7))
    assert con_lrm.export_text(styles=False).splitlines()[0] == "┌─\u200e \u200e中─┐"


@pytest.mark.parametrize("raw_title", ["\u0301", "\u200b", "\u200d", "\ufe0f"])
@pytest.mark.parametrize("overflow", ["crop", "ellipsis"])
def test_panel_narrow_zero_cell_only_title_and_subtitle_emit_solid_borders(
    raw_title: str, overflow: OverflowMethod
) -> None:
    """Zero-cell-only titles/subtitles never corrupt border chrome or emit blank notches at width=5."""
    console = _make_console(width=40)
    panel = Panel(
        "x",
        box=box.SQUARE,
        title=Text(raw_title, overflow=overflow),
        subtitle=Text(raw_title, overflow=overflow),
        width=5,
    )
    console.print(panel)
    lines = console.export_text(styles=False).splitlines()
    assert lines[0] == "┌───┐"
    assert lines[2] == "└───┘"
    assert [cell_len(line) for line in lines] == [5, 5, 5]


def test_panel_narrow_empty_markup_title_and_subtitle_emit_solid_borders() -> None:
    """Markup that renders to 0 cells emits solid borders at width=5 instead of blank notches."""
    console = _make_console(width=40)
    panel = Panel(
        "x",
        box=box.SQUARE,
        title="[red][/red]",
        subtitle="[bold][/bold]",
        width=5,
    )
    console.print(panel)
    lines = console.export_text(styles=False).splitlines()
    assert lines[0] == "┌───┐"
    assert lines[2] == "└───┘"


def test_panel_narrow_leading_whitespace_literal_ellipsis_never_fakes_truncation_ellipsis() -> (
    None
):
    """Leading-whitespace literal '…' titles emit solid borders when '…' cannot fit, and keep spans when it fits."""
    # " …" at w=5 (1 cell): leading space consumes the cell -> solid border (matches crop)
    styled_space_ell = Text(" …", overflow="ellipsis", spans=[Span(1, 2, "bold red")])
    con_5 = _make_console(width=40)
    con_5.print(
        Panel(
            "x",
            box=box.SQUARE,
            title=styled_space_ell,
            subtitle=styled_space_ell,
            width=5,
        )
    )
    lines_5 = con_5.export_text(styles=False).splitlines()
    assert lines_5[0] == "┌───┐"
    assert lines_5[2] == "└───┘"

    # " … " at w=5 -> solid border; at w=6 -> keeps styled literal "…"
    styled_padded_ell = Text(" … ", overflow="ellipsis", spans=[Span(1, 2, "bold red")])
    con_pad_5 = _make_console(width=40)
    con_pad_5.print(Panel("x", box=box.SQUARE, title=styled_padded_ell, width=5))
    assert con_pad_5.export_text(styles=False).splitlines()[0] == "┌───┐"

    con_pad_6 = _make_console(width=40)
    pad_6_segs = con_pad_6.render_lines(
        Panel("x", box=box.SQUARE, title=styled_padded_ell, width=6),
        con_pad_6.options,
        pad=False,
    )[0]
    assert "".join(seg.text for seg in pad_6_segs) == "┌─ …─┐"
    assert pad_6_segs[2] == Segment("…", Style.parse("bold red"))

    # "     …" (5 leading spaces + "…") across w=5..9 -> solid borders; w=10 -> fits unpadded
    for width in range(5, 10):
        con_far = _make_console(width=40)
        con_far.print(
            Panel(
                "x",
                box=box.SQUARE,
                title=Text("     …", overflow="ellipsis"),
                width=width,
            )
        )
        assert (
            con_far.export_text(styles=False).splitlines()[0]
            == f"┌{'─' * (width - 2)}┐"
        )

    con_far_10 = _make_console(width=40)
    con_far_10.print(
        Panel("x", box=box.SQUARE, title=Text("     …", overflow="ellipsis"), width=10)
    )
    assert con_far_10.export_text(styles=False).splitlines()[0] == "┌─     …─┐"

    # Fullwidth space + "…": w=5,6 -> solid borders; w=7 -> fits unpadded
    for width in (5, 6):
        con_fw = _make_console(width=40)
        con_fw.print(
            Panel(
                "x",
                box=box.SQUARE,
                title=Text("\u3000…", overflow="ellipsis"),
                width=width,
            )
        )
        assert (
            con_fw.export_text(styles=False).splitlines()[0] == f"┌{'─' * (width - 2)}┐"
        )
    con_fw_7 = _make_console(width=40)
    con_fw_7.print(
        Panel("x", box=box.SQUARE, title=Text("\u3000…", overflow="ellipsis"), width=7)
    )
    assert con_fw_7.export_text(styles=False).splitlines()[0] == "┌─\u3000…─┐"


def test_panel_subclass_unpadded_title_and_subtitle_behave_cleanly() -> None:
    """Panel subclasses overriding _title/_subtitle without .pad(1) still truncate and fall back cleanly."""

    class _UnpaddedPanel(Panel):
        @property
        def _title(self) -> Text | None:
            if self.title is None:
                return None
            text = (
                Text.from_markup(self.title)
                if isinstance(self.title, str)
                else self.title.copy()
            )
            text.end = ""
            text.no_wrap = True
            return text

        @property
        def _subtitle(self) -> Text | None:
            if self.subtitle is None:
                return None
            text = (
                Text.from_markup(self.subtitle)
                if isinstance(self.subtitle, str)
                else self.subtitle.copy()
            )
            text.end = ""
            text.no_wrap = True
            return text

    for width, expected_top, expected_bottom in (
        (5, "┌───┐", "└───┘"),
        (6, "┌─中─┐", "└────┘"),
        (7, "┌─中 ─┐", "└─中…─┘"),
    ):
        console = _make_console(width=40)
        panel = _UnpaddedPanel(
            "x",
            box=box.SQUARE,
            title="中文",
            subtitle=Text("中文副标题", overflow="ellipsis"),
            width=width,
        )
        console.print(panel)
        lines = console.export_text(styles=False).splitlines()
        assert lines[0] == expected_top
        assert lines[2] == expected_bottom
        assert [cell_len(line) for line in lines] == [width, width, width]


@pytest.mark.parametrize("box_style", [box.ROUNDED, box.SQUARE])
@pytest.mark.parametrize(
    "raw_ws,width,expected_inner",
    [
        ("  ", 5, " "),
        ("   ", 6, "  "),
        ("\u3000", 5, " "),
        ("\u3000", 6, "  "),
        ("\u3000\u3000", 5, " "),
        ("\u3000\u3000", 6, "  "),
        ("\u3000\u3000", 7, " \u3000"),
        ("\u3000\u3000", 8, " \u3000 "),
        ("\t", 6, "  "),
        ("\n", 5, " "),
        ("\u200b  \u200b", 5, " \u200b"),
    ],
)
def test_panel_whitespace_only_ellipsis_title_and_subtitle_never_fabricate_ellipsis(
    box_style: box.Box, raw_ws: str, width: int, expected_inner: str
) -> None:
    """Whitespace-only titles/subtitles with overflow='ellipsis' never fabricate bogus '…' glyphs."""
    title_text = Text(raw_ws, overflow="ellipsis")
    subtitle_text = Text(raw_ws, overflow="ellipsis")
    console = _make_console(width=40)
    console.print(
        Panel(
            "x",
            box=box_style,
            title=title_text,
            subtitle=subtitle_text,
            width=width,
        )
    )
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 3
    assert [cell_len(line) for line in lines] == [width, width, width]
    assert "…" not in lines[0]
    assert "…" not in lines[2]
    assert (
        lines[0]
        == f"{box_style.top_left}{box_style.top}{expected_inner}{box_style.top}{box_style.top_right}"
    )
    assert (
        lines[2]
        == f"{box_style.bottom_left}{box_style.bottom}{expected_inner}{box_style.bottom}{box_style.bottom_right}"
    )
    assert title_text.overflow == "ellipsis"
    assert subtitle_text.overflow == "ellipsis"


@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize(
    "raw_ws", [" ", "  ", "   ", "\u3000", "\u3000\u3000", " \u3000 "]
)
def test_panel_whitespace_only_ellipsis_is_monotonic_and_matches_crop_widths_4_to_12(
    align: AlignMethod, raw_ws: str
) -> None:
    """Whitespace-only titles/subtitles with overflow='ellipsis' stay monotonic and match crop across widths 4..12."""
    prev_top_notch = 0
    prev_bottom_notch = 0
    for width in range(4, 13):
        title_ell = Text(raw_ws, overflow="ellipsis")
        subtitle_ell = Text(raw_ws, overflow="ellipsis")
        con_ell = _make_console(width=40)
        con_ell.print(
            Panel(
                "x",
                box=box.SQUARE,
                title=title_ell,
                title_align=align,
                subtitle=subtitle_ell,
                subtitle_align=align,
                width=width,
            )
        )
        ell_lines = con_ell.export_text(styles=False).splitlines()

        con_crop = _make_console(width=40)
        con_crop.print(
            Panel(
                "x",
                box=box.SQUARE,
                title=Text(raw_ws, overflow="crop"),
                title_align=align,
                subtitle=Text(raw_ws, overflow="crop"),
                subtitle_align=align,
                width=width,
            )
        )
        crop_lines = con_crop.export_text(styles=False).splitlines()

        assert ell_lines == crop_lines
        assert [cell_len(line) for line in ell_lines] == [width] * len(ell_lines)
        assert "…" not in ell_lines[0]
        assert "…" not in ell_lines[-1]

        if width >= 5:
            top_notch = cell_len(ell_lines[0][1:-1].strip("─"))
            bottom_notch = cell_len(ell_lines[-1][1:-1].strip("─"))
            assert top_notch >= prev_top_notch
            assert bottom_notch >= prev_bottom_notch
            prev_top_notch = top_notch
            prev_bottom_notch = bottom_notch

        assert title_ell.overflow == "ellipsis"
        assert subtitle_ell.overflow == "ellipsis"


def test_panel_styled_whitespace_only_ellipsis_preserves_style_and_matches_crop() -> (
    None
):
    """Styled whitespace-only titles/subtitles with overflow='ellipsis' preserve background styles without '…'."""
    for raw_ws, style_str in (("  ", "on red"), ("\u3000", "on blue")):
        for width in range(5, 10):
            con_ell = _make_console(width=40)
            ell_lines = con_ell.render_lines(
                Panel(
                    "x",
                    box=box.SQUARE,
                    title=Text(raw_ws, style=style_str, overflow="ellipsis"),
                    subtitle=Text(raw_ws, style=style_str, overflow="ellipsis"),
                    width=width,
                ),
                con_ell.options,
                pad=False,
            )
            con_crop = _make_console(width=40)
            crop_lines = con_crop.render_lines(
                Panel(
                    "x",
                    box=box.SQUARE,
                    title=Text(raw_ws, style=style_str, overflow="crop"),
                    subtitle=Text(raw_ws, style=style_str, overflow="crop"),
                    width=width,
                ),
                con_crop.options,
                pad=False,
            )
            assert ell_lines == crop_lines
            expected_style = Style.parse(style_str)
            for border_segs in (ell_lines[0], ell_lines[-1]):
                rendered = "".join(seg.text for seg in border_segs)
                assert "…" not in rendered
                assert cell_len(rendered) == width
                assert any(
                    seg.style == expected_style and seg.text.isspace()
                    for seg in border_segs
                )

    # Span-styled whitespace with overflow="ellipsis" also matches crop without fabricating '…'
    for width in range(5, 10):
        con_ell = _make_console(width=40)
        ell_lines = con_ell.render_lines(
            Panel(
                "x",
                box=box.SQUARE,
                title=Text("  ", spans=[Span(0, 2, "on green")], overflow="ellipsis"),
                subtitle=Text(
                    "  ", spans=[Span(0, 2, "on green")], overflow="ellipsis"
                ),
                width=width,
            ),
            con_ell.options,
            pad=False,
        )
        con_crop = _make_console(width=40)
        crop_lines = con_crop.render_lines(
            Panel(
                "x",
                box=box.SQUARE,
                title=Text("  ", spans=[Span(0, 2, "on green")], overflow="crop"),
                subtitle=Text("  ", spans=[Span(0, 2, "on green")], overflow="crop"),
                width=width,
            ),
            con_crop.options,
            pad=False,
        )
        assert ell_lines == crop_lines
        assert "…" not in "".join(seg.text for seg in ell_lines[0])
        assert "…" not in "".join(seg.text for seg in ell_lines[-1])


def test_panel_subclass_unpadded_whitespace_ellipsis_never_fabricates_ellipsis() -> (
    None
):
    """Unpadded Panel subclasses with whitespace-only overflow='ellipsis' never fabricate '…'."""

    class _UnpaddedPanel(Panel):
        @property
        def _title(self) -> Text | None:
            if self.title is None:
                return None
            text = (
                Text.from_markup(self.title)
                if isinstance(self.title, str)
                else self.title.copy()
            )
            text.end = ""
            text.no_wrap = True
            return text

        @property
        def _subtitle(self) -> Text | None:
            if self.subtitle is None:
                return None
            text = (
                Text.from_markup(self.subtitle)
                if isinstance(self.subtitle, str)
                else self.subtitle.copy()
            )
            text.end = ""
            text.no_wrap = True
            return text

    for raw_ws in (" ", "  ", "   ", "\u3000", "\u3000\u3000"):
        for width in range(5, 10):
            console = _make_console(width=40)
            console.print(
                _UnpaddedPanel(
                    "x",
                    box=box.SQUARE,
                    title=Text(raw_ws, overflow="ellipsis"),
                    subtitle=Text(raw_ws, overflow="ellipsis"),
                    width=width,
                )
            )
            lines = console.export_text(styles=False).splitlines()
            assert [cell_len(line) for line in lines] == [width] * len(lines)
            assert "…" not in lines[0]
            assert "…" not in lines[-1]


def test_panel_whitespace_only_fold_and_ignore_match_crop_without_ellipsis() -> None:
    """Whitespace-only titles/subtitles with overflow='fold' or 'ignore' match crop cleanly."""
    for raw_ws in (" ", "  ", "\u3000", "\u3000\u3000"):
        for width in range(5, 10):
            con_crop = _make_console(width=40)
            con_crop.print(
                Panel(
                    "x",
                    box=box.SQUARE,
                    title=Text(raw_ws, overflow="crop"),
                    subtitle=Text(raw_ws, overflow="crop"),
                    width=width,
                )
            )
            crop_lines = con_crop.export_text(styles=False).splitlines()
            for mode in ("fold", "ignore"):
                overflow_mode: OverflowMethod = mode
                con_mode = _make_console(width=40)
                con_mode.print(
                    Panel(
                        "x",
                        box=box.SQUARE,
                        title=Text(raw_ws, overflow=overflow_mode),
                        subtitle=Text(raw_ws, overflow=overflow_mode),
                        width=width,
                    )
                )
                assert con_mode.export_text(styles=False).splitlines() == crop_lines


def test_panel_narrow_leading_zwj_and_zero_width_space_titles() -> None:
    """Leading ZWJ and C1 zero-width whitespace titles preserve exact border widths at narrow widths."""
    # "\x85" (NEL) is zero-width whitespace; in " \x85A ", "A" fits at w=6 (2 cells available)
    con_nel = _make_console(width=40)
    nel_rendered = con_nel.render_lines(
        Panel("x", box=box.SQUARE, title="\x85A", subtitle="\x85A", width=6),
        con_nel.options,
        pad=False,
    )
    nel_lines = ["".join(seg.text for seg in line) for line in nel_rendered]
    assert [cell_len(line) for line in nel_lines] == [6, 6, 6]
    assert nel_lines[0] == "┌─ \x85A─┐"
    assert nel_lines[2] == "└─ \x85A─┘"

    # Leading ZWJ ("\u200dA", "\u200b\u200dA") maintains exact border width across narrow widths
    for sample in ("\u200dA", "\u200b\u200dA"):
        for width in range(5, 9):
            con = _make_console(width=40)
            con.print(
                Panel("x", box=box.SQUARE, title=sample, subtitle=sample, width=width)
            )
            lines = con.export_text(styles=False).splitlines()
            assert [cell_len(line) for line in lines] == [width, width, width]
            assert lines[0].startswith("┌") and lines[0].endswith("┐")
            assert lines[2].startswith("└") and lines[2].endswith("┘")


def test_panel_direct_render_fast_path_respects_overrides_and_subclasses() -> None:
    """Direct aligned-text rendering never bypasses Console.render overrides, Text subclasses, or cached titles."""
    # 1. Subclassed Console.render is invoked for Panel title and subtitle
    sub_seen: list[str] = []

    class _SpyConsole(Console):
        def render(
            self,
            renderable: RenderableType,
            options: ConsoleOptions | None = None,
        ) -> Iterable[Segment]:
            if isinstance(renderable, Text):
                sub_seen.append(renderable.plain)
            return super().render(renderable, options)

    spy_console = _SpyConsole(
        file=io.StringIO(),
        width=40,
        legacy_windows=False,
        force_terminal=True,
    )
    spy_console.print(
        Panel("x", box=box.SQUARE, title="中文标题", subtitle="中文副标题", width=6)
    )
    assert "中" in sub_seen

    # 2. Panel subclass returning a cached/shared Text from _title without copying is not mutated
    cached_title = Text(
        " 中文标题 ", style="red", overflow="ignore", no_wrap=True, end=""
    )

    class _CachedTitlePanel(Panel):
        @property
        def _title(self) -> Text | None:
            return cached_title

    con_cached = _make_console(width=40)
    con_cached.print(_CachedTitlePanel("x", box=box.SQUARE, width=6))
    con_cached.print(_CachedTitlePanel("x", box=box.SQUARE, width=16))
    assert cached_title.plain == " 中文标题 "
    assert cached_title.style == "red"
    assert cached_title.overflow == "ignore"
    lines_cached = con_cached.export_text(styles=False).splitlines()
    assert lines_cached[0] == "┌─中─┐"
    assert lines_cached[3] == "┌── 中文标题 ──┐"

    # 3. Custom Text subclass overriding __rich_console__ is never bypassed
    custom_text_calls = 0

    class _CustomText(Text):
        def blank_copy(self, plain: str = "") -> "_CustomText":
            return _CustomText(
                plain,
                style=self.style,
                justify=self.justify,
                overflow=self.overflow,
                no_wrap=self.no_wrap,
                end=self.end,
                tab_size=self.tab_size,
            )

        def copy(self) -> "_CustomText":
            copied = self.blank_copy(self.plain)
            copied.spans = list(self.spans)
            return copied

        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> Iterable[Segment]:
            nonlocal custom_text_calls
            custom_text_calls += 1
            return super().__rich_console__(console, options)

    con_sub_text = _make_console(width=40)
    con_sub_text.print(
        Panel("x", box=box.SQUARE, title=_CustomText("中文标题"), width=6)
    )
    assert custom_text_calls == 1
    assert con_sub_text.export_text(styles=False).splitlines()[0] == "┌─中─┐"


@pytest.mark.parametrize("border_char", ["#", "*"])
def test_panel_narrow_to_wide_border_chars_preserve_exact_width(
    border_char: str,
) -> None:
    """Custom '#' and '*' Box borders never bypass truncation when adjacent to VS16/keycap titles."""
    row = f"{border_char * 4}\n"
    mid = f"{border_char} {border_char}{border_char}\n"
    custom_box = box.Box(row + mid + row + mid + row + row + mid + row)

    for sample, expected_inner in (
        ("\ufe0fA", f"{border_char}\ufe0f"),
        ("\ufe0f\u20e3A", f"{border_char}\ufe0f\u20e3"),
    ):
        console = _make_console(width=40)
        console.print(
            Panel(
                "x",
                box=custom_box,
                title=Text(sample, overflow="ellipsis"),
                title_align="right",
                subtitle=Text(sample, overflow="ellipsis"),
                subtitle_align="right",
                width=6,
            )
        )
        lines = console.export_text(styles=False).splitlines()
        expected_border = f"{border_char * 2}{expected_inner}{border_char * 2}"
        assert lines[0] == expected_border
        assert lines[-1] == expected_border
        assert [cell_len(line) for line in lines] == [6, 6, 6]

    class _UnpaddedPanel(Panel):
        @property
        def _title(self) -> Text | None:
            if self.title is None:
                return None
            text = (
                Text.from_markup(self.title)
                if isinstance(self.title, str)
                else self.title.copy()
            )
            text.end = ""
            text.no_wrap = True
            return text

        @property
        def _subtitle(self) -> Text | None:
            if self.subtitle is None:
                return None
            text = (
                Text.from_markup(self.subtitle)
                if isinstance(self.subtitle, str)
                else self.subtitle.copy()
            )
            text.end = ""
            text.no_wrap = True
            return text

    unpadded_cases: tuple[tuple[AlignMethod, str, range], ...] = (
        ("center", "\ufe0f", range(6, 10)),
        ("center", "\ufe0fA", range(7, 10)),
        ("center", "\ufe0f\u20e3A", range(7, 10)),
        ("right", "\ufe0f", range(5, 10)),
        ("right", "\ufe0fA", range(6, 10)),
        ("right", "\ufe0f\u20e3A", range(6, 10)),
    )
    for align_method, sample, widths in unpadded_cases:
        for overflow in ("crop", "ellipsis"):
            overflow_mode: OverflowMethod = overflow
            for width in widths:
                con_unpadded = _make_console(width=40)
                con_unpadded.print(
                    _UnpaddedPanel(
                        "x",
                        box=custom_box,
                        title=Text(sample, overflow=overflow_mode),
                        title_align=align_method,
                        subtitle=Text(sample, overflow=overflow_mode),
                        subtitle_align=align_method,
                        width=width,
                    )
                )
                unpadded_lines = con_unpadded.export_text(styles=False).splitlines()
                assert [cell_len(line) for line in unpadded_lines] == [width] * len(
                    unpadded_lines
                )

    con_unpadded_center = _make_console(width=40)
    con_unpadded_center.print(
        _UnpaddedPanel(
            "x",
            box=custom_box,
            title="\ufe0f",
            title_align="center",
            subtitle="\ufe0f",
            subtitle_align="center",
            width=6,
        )
    )
    center_lines = con_unpadded_center.export_text(styles=False).splitlines()
    expected_center = f"{border_char * 3}\ufe0f{border_char * 2}"
    assert center_lines[0] == expected_center
    assert center_lines[-1] == expected_center


def test_panel_cached_title_and_subtitle_not_mutated_by_border_style() -> None:
    """Subclasses returning cached _title/_subtitle are never mutated even with non-empty border_style."""
    cached_title = Text(
        " 中文标题 ", style="red", overflow="ignore", no_wrap=True, end=""
    )
    cached_subtitle = Text(
        " 中文副标题 ", style="green", overflow="ignore", no_wrap=True, end=""
    )

    class _CachedPanel(Panel):
        @property
        def _title(self) -> Text | None:
            return cached_title

        @property
        def _subtitle(self) -> Text | None:
            return cached_subtitle

    console = _make_console(width=40)
    console.print(_CachedPanel("x", box=box.SQUARE, border_style="blue", width=6))
    console.print(_CachedPanel("x", box=box.SQUARE, border_style="blue", width=18))

    assert cached_title.plain == " 中文标题 "
    assert cached_title.style == "red"
    assert cached_title.overflow == "ignore"
    assert cached_title.spans == []
    assert cached_subtitle.plain == " 中文副标题 "
    assert cached_subtitle.style == "green"
    assert cached_subtitle.overflow == "ignore"
    assert cached_subtitle.spans == []

    lines = console.export_text(styles=False).splitlines()
    assert lines[0] == "┌─中─┐"
    assert lines[2] == "└─中─┘"
    assert lines[3] == "┌─── 中文标题 ───┐"
    assert lines[5] == "└── 中文副标题 ──┘"


def test_panel_fit_narrow_and_all_unicode_whitespace_match_crop_without_ellipsis() -> (
    None
):
    """Panel.fit across narrow console widths and all 29 Unicode whitespace chars matches crop without '…'."""
    all_unicode_whitespace = (
        "\x09",
        "\x0a",
        "\x0b",
        "\x0c",
        "\x0d",
        "\x1c",
        "\x1d",
        "\x1e",
        "\x1f",
        "\x20",
        "\x85",
        "\xa0",
        "\u1680",
        "\u2000",
        "\u2001",
        "\u2002",
        "\u2003",
        "\u2004",
        "\u2005",
        "\u2006",
        "\u2007",
        "\u2008",
        "\u2009",
        "\u200a",
        "\u2028",
        "\u2029",
        "\u202f",
        "\u205f",
        "\u3000",
    )
    assert len(all_unicode_whitespace) == 29
    assert all(ch.isspace() for ch in all_unicode_whitespace)

    for ws in all_unicode_whitespace:
        raw_ws = ws * 2
        for width in range(1, 10):
            con_ell = _make_console(width=width)
            ell_segs = list(
                con_ell.render(
                    Panel.fit(
                        "x",
                        box=box.SQUARE,
                        title=Text(raw_ws, overflow="ellipsis"),
                        subtitle=Text(raw_ws, overflow="ellipsis"),
                    ),
                    con_ell.options,
                )
            )
            con_crop = _make_console(width=width)
            crop_segs = list(
                con_crop.render(
                    Panel.fit(
                        "x",
                        box=box.SQUARE,
                        title=Text(raw_ws, overflow="crop"),
                        subtitle=Text(raw_ws, overflow="crop"),
                    ),
                    con_crop.options,
                )
            )
            assert ell_segs == crop_segs
            rendered = "".join(seg.text for seg in ell_segs)
            assert "…" not in rendered
            if width >= 2:
                assert all(cell_len(line) <= width for line in rendered.splitlines())


def test_panel_direct_render_respects_wrapped_and_monkeypatched_console_render() -> (
    None
):
    """Direct aligned-text fast path never bypasses Console subclasses using @functools.wraps on Console.render."""
    # Subclass overriding Console.render with @functools.wraps(Console.render)
    wrapped_sub_seen: list[str] = []

    class _WrappedConsole(Console):
        def render(
            self,
            renderable: RenderableType,
            options: ConsoleOptions | None = None,
        ) -> Iterable[Segment]:
            if isinstance(renderable, Text):
                wrapped_sub_seen.append(renderable.plain)
            return super().render(renderable, options)

        functools.update_wrapper(render, Console.render)

    assert _WrappedConsole.render.__module__ == "rich.console"
    assert _WrappedConsole.render.__qualname__ == "Console.render"
    assert getattr(_WrappedConsole.render, "__wrapped__", None) is Console.render

    wrapped_console = _WrappedConsole(
        file=io.StringIO(),
        width=40,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )
    wrapped_console.print(
        Panel("x", box=box.SQUARE, title="中文标题", subtitle="副标题", width=6)
    )
    wrapped_lines = wrapped_console.export_text(styles=False).splitlines()
    assert wrapped_lines[0] == "┌─中─┐"
    assert wrapped_lines[2] == "└─副─┘"
    assert "中" in wrapped_sub_seen
    assert "副" in wrapped_sub_seen


def test_panel_narrow_unpad_preserves_computed_spans_on_text_subclass() -> None:
    """Narrow title/subtitle unpadding reads text.spans so Text subclasses with computed spans keep styles."""

    class _ComputedSpansText(Text):
        def copy(self) -> "_ComputedSpansText":
            copied = _ComputedSpansText(
                self.plain,
                style=self.style,
                justify=self.justify,
                overflow=self.overflow,
                no_wrap=self.no_wrap,
                end=self.end,
                tab_size=self.tab_size,
            )
            copied._spans[:] = self._spans
            return copied

        @property
        def spans(self) -> list[Span]:
            computed = list(self._spans)
            plain = self.plain
            if len(plain) > 2 and plain[0] == " " and plain[-1] == " ":
                computed.append(Span(1, len(plain) - 1, "bold magenta"))
            elif plain:
                computed.append(Span(0, len(plain), "bold magenta"))
            return computed

        @spans.setter
        def spans(self, spans: list[Span]) -> None:
            self._spans = spans[:]

    # Default border_style (internal _spans is empty; only computed .spans carries style)
    con_default = _make_console(width=40)
    default_lines = con_default.render_lines(
        Panel(
            "x",
            box=box.SQUARE,
            title=_ComputedSpansText("中文标题"),
            subtitle=_ComputedSpansText("副标题"),
            width=6,
        ),
        con_default.options,
        pad=False,
    )
    assert default_lines[0][1] == Segment("中", Style.parse("bold magenta"))
    assert default_lines[2][1] == Segment("副", Style.parse("bold magenta"))

    # Non-empty border_style (internal _spans has border style; computed .spans still preserved)
    con_styled = _make_console(width=40)
    styled_lines = con_styled.render_lines(
        Panel(
            "x",
            box=box.SQUARE,
            border_style="yellow",
            title=_ComputedSpansText("中文标题"),
            subtitle=_ComputedSpansText("副标题"),
            width=6,
        ),
        con_styled.options,
        pad=False,
    )
    expected_combined = Style.parse("yellow") + Style.parse("bold magenta")
    assert styled_lines[0][1] == Segment("中", expected_combined)
    assert styled_lines[2][1] == Segment("副", expected_combined)


@pytest.mark.parametrize(
    "align,expected_top,expected_bottom",
    [
        ("left", "╭─ 已切换至…──╮", "╰─ 已切换至…──╯"),
        ("center", "╭─ 已切换至…──╮", "╰─ 已切换至…──╯"),
        ("right", "╭── 已切换至…─╮", "╰── 已切换至…─╯"),
    ],
)
def test_panel_cjk_ellipsis_no_synthetic_ghost_space_across_aligns(
    align: AlignMethod, expected_top: str, expected_bottom: str
) -> None:
    """Truncating CJK title/subtitle with overflow='ellipsis' never leaves a synthetic space before '…'."""
    title = Text("已切换至备节点", overflow="ellipsis")
    subtitle = Text("已切换至备节点", overflow="ellipsis")
    console = _make_console(width=40)
    console.print(
        Panel(
            "x",
            title=title,
            title_align=align,
            subtitle=subtitle,
            subtitle_align=align,
            width=15,
        )
    )
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 3
    assert [cell_len(line) for line in lines] == [15, 15, 15]
    assert lines[0] == expected_top
    assert lines[2] == expected_bottom
    assert " …" not in lines[0]
    assert " …" not in lines[2]
    assert title.overflow == "ellipsis"
    assert subtitle.overflow == "ellipsis"


@pytest.mark.parametrize("align", ["left", "center", "right"])
def test_panel_narrow_and_unpadded_cjk_emoji_ellipsis_no_ghost_space(
    align: AlignMethod,
) -> None:
    """Narrow standard and unpadded CJK/emoji ellipsis titles omit synthetic spaces while preserving width."""
    # Standard Panel("中文测试", width=7/8/9): w=7 unpads to "中…", w=8 keeps " 中…", w=9 strips synthetic space
    for width, expected_left, expected_right in (
        (7, "╭─中…─╮", "╭─中…─╮"),
        (8, "╭─ 中…─╮", "╭─ 中…─╮"),
        (9, "╭─ 中…──╮", "╭── 中…─╮"),
    ):
        con = _make_console(width=40)
        con.print(
            Panel(
                "x",
                title=Text("中文测试", overflow="ellipsis"),
                title_align=align,
                subtitle=Text("中文测试", overflow="ellipsis"),
                subtitle_align=align,
                width=width,
            )
        )
        lines = con.export_text(styles=False).splitlines()
        expected = expected_right if align == "right" else expected_left
        assert [cell_len(line) for line in lines] == [width, width, width]
        assert lines[0] == expected
        assert lines[2] == expected.replace("╭", "╰").replace("╮", "╯")
        assert " …" not in lines[0]
        assert " …" not in lines[2]

    # Unpadded Panel subclass at width=8 (inner=4, target_width=3) splits 2-cell second glyph
    class _UnpaddedEllipsisPanel(Panel):
        @property
        def _title(self) -> Text | None:
            if self.title is None:
                return None
            text = (
                Text.from_markup(self.title)
                if isinstance(self.title, str)
                else self.title.copy()
            )
            text.end = ""
            text.no_wrap = True
            return text

        @property
        def _subtitle(self) -> Text | None:
            if self.subtitle is None:
                return None
            text = (
                Text.from_markup(self.subtitle)
                if isinstance(self.subtitle, str)
                else self.subtitle.copy()
            )
            text.end = ""
            text.no_wrap = True
            return text

    for sample, first_glyph in (
        ("中文测试", "中"),
        ("🚀🔥✨", "🚀"),
        ("👍🏽👍🏽👍🏽", "👍🏽"),
    ):
        con_unpadded = _make_console(width=40)
        con_unpadded.print(
            _UnpaddedEllipsisPanel(
                "x",
                title=Text(sample, overflow="ellipsis"),
                title_align=align,
                subtitle=Text(sample, overflow="ellipsis"),
                subtitle_align=align,
                width=8,
            )
        )
        unpadded_lines = con_unpadded.export_text(styles=False).splitlines()
        expected_top = (
            f"╭──{first_glyph}…─╮" if align == "right" else f"╭─{first_glyph}…──╮"
        )
        expected_bottom = (
            f"╰──{first_glyph}…─╯" if align == "right" else f"╰─{first_glyph}…──╯"
        )
        assert [cell_len(line) for line in unpadded_lines] == [8, 8, 8]
        assert unpadded_lines[0] == expected_top
        assert unpadded_lines[2] == expected_bottom
        assert " …" not in unpadded_lines[0]
        assert " …" not in unpadded_lines[2]


@pytest.mark.parametrize("align", ["left", "center", "right"])
def test_panel_ellipsis_preserves_genuine_source_spaces(align: AlignMethod) -> None:
    """Genuine spaces in the source title/subtitle before truncation are preserved."""
    # Exact-fit genuine space: " a b c d " cut at target_width=5 -> " a b …"
    con_ascii = _make_console(width=40)
    con_ascii.print(
        Panel(
            "x",
            title=Text("a b c d", overflow="ellipsis"),
            title_align=align,
            subtitle=Text("a b c d", overflow="ellipsis"),
            subtitle_align=align,
            width=10,
        )
    )
    ascii_lines = con_ascii.export_text(styles=False).splitlines()
    assert [cell_len(line) for line in ascii_lines] == [10, 10, 10]
    assert ascii_lines[0] == "╭─ a b …─╮"
    assert ascii_lines[2] == "╰─ a b …─╯"

    # Exact-fit genuine space after CJK: " 中文 测 " cut at target_width=6 -> " 中文 …"
    con_cjk_exact = _make_console(width=40)
    con_cjk_exact.print(
        Panel(
            "x",
            title=Text("中文 测", overflow="ellipsis"),
            title_align=align,
            subtitle=Text("中文 测", overflow="ellipsis"),
            subtitle_align=align,
            width=11,
        )
    )
    cjk_exact_lines = con_cjk_exact.export_text(styles=False).splitlines()
    assert [cell_len(line) for line in cjk_exact_lines] == [11, 11, 11]
    assert cjk_exact_lines[0] == "╭─ 中文 …─╮"
    assert cjk_exact_lines[2] == "╰─ 中文 …─╯"

    # Genuine space followed by split 2-cell char: strips ONLY the synthetic space, keeps genuine space
    con_cjk_split = _make_console(width=40)
    con_cjk_split.print(
        Panel(
            "x",
            title=Text("中文 测", overflow="ellipsis"),
            title_align=align,
            subtitle=Text("中文 测", overflow="ellipsis"),
            subtitle_align=align,
            width=12,
        )
    )
    cjk_split_lines = con_cjk_split.export_text(styles=False).splitlines()
    expected_top = "╭── 中文 …─╮" if align == "right" else "╭─ 中文 …──╮"
    expected_bottom = "╰── 中文 …─╯" if align == "right" else "╰─ 中文 …──╯"
    assert [cell_len(line) for line in cjk_split_lines] == [12, 12, 12]
    assert cjk_split_lines[0] == expected_top
    assert cjk_split_lines[2] == expected_bottom


@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize("split_glyph", ["备", "👍🏽"])
def test_panel_ellipsis_synthetic_space_strip_preserves_span_and_border_styles(
    align: AlignMethod, split_glyph: str
) -> None:
    """Stripping a synthetic space aligns '…' onto the split glyph's span style and styles extra border with border_style."""
    title = Text.assemble(
        ("已切换至", "green"),
        (split_glyph, "red"),
        ("节点", "blue"),
        overflow="ellipsis",
    )
    subtitle = Text.assemble(
        ("已切换至", "green"),
        (split_glyph, "red"),
        ("节点", "blue"),
        overflow="ellipsis",
    )
    console = _make_console(width=40)
    panel = Panel(
        "x",
        title=title,
        title_align=align,
        subtitle=subtitle,
        subtitle_align=align,
        border_style="yellow",
        style="on black",
        width=15,
    )
    rendered_lines = console.render_lines(panel, console.options, pad=False)
    border_style = Style.parse("yellow on black")
    green_style = Style.parse("green on black")
    red_style = Style.parse("red on black")

    for line_idx, left_corner, right_corner in ((0, "╭", "╮"), (2, "╰", "╯")):
        segs = rendered_lines[line_idx]
        rendered_plain = "".join(seg.text for seg in segs)
        assert cell_len(rendered_plain) == 15
        if align == "right":
            assert rendered_plain == f"{left_corner}── 已切换至…─{right_corner}"
            assert segs == [
                Segment(f"{left_corner}─", border_style),
                Segment("─", border_style),
                Segment(" ", border_style),
                Segment("已切换至", green_style),
                Segment("…", red_style),
                Segment(f"─{right_corner}", border_style),
            ]
        else:
            assert rendered_plain == f"{left_corner}─ 已切换至…──{right_corner}"
            assert segs == [
                Segment(f"{left_corner}─", border_style),
                Segment(" ", border_style),
                Segment("已切换至", green_style),
                Segment("…", red_style),
                Segment("─", border_style),
                Segment(f"─{right_corner}", border_style),
            ]


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_panel_ellipsis_no_ghost_space_all_unicode_versions_and_direct_render_parity(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """Across all 21 Unicode versions and emoji/wide classes, ellipsis never emits ghost spaces and matches slow render."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)

    class _SlowConsole(Console):
        def render(
            self,
            renderable: RenderableType,
            options: ConsoleOptions | None = None,
        ) -> Iterable[Segment]:
            return super().render(renderable, options)

    samples = (
        "已切换至备节点",
        "ＡＢＣＤＥＦ",
        "🚀🔥🎉✨",
        "❤\u200d🔥❤\u200d🔥❤\u200d🔥",
        "👨\u200d👩\u200d👧\u200d👦👨\u200d👩\u200d👧\u200d👦👨\u200d👩\u200d👧\u200d👦",
        "1\ufe0f\u20e32\ufe0f\u20e33\ufe0f\u20e34\ufe0f\u20e3",
        "🇨🇳🇺🇸🇯🇵🇬🇧",
        "👍🏽👍🏽👍🏽",
        "☝🏽☝🏽☝🏽",
    )
    aligns: tuple[AlignMethod, ...] = ("left", "center", "right")
    fast_console = _make_console(width=40)
    slow_console = _SlowConsole(
        file=io.StringIO(),
        width=40,
        height=25,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )

    for sample in samples:
        for align in aligns:
            for width in range(5, 16):
                panel = Panel(
                    "x",
                    title=Text(sample, overflow="ellipsis"),
                    title_align=align,
                    subtitle=Text(sample, overflow="ellipsis"),
                    subtitle_align=align,
                    border_style="cyan",
                    width=width,
                )
                fast_segs = list(fast_console.render(panel, fast_console.options))
                slow_segs = list(slow_console.render(panel, slow_console.options))
                assert fast_segs == slow_segs

                lines = "".join(seg.text for seg in fast_segs).splitlines()
                assert len(lines) == 3
                assert [cell_len(line) for line in lines] == [width, width, width]
                assert " …" not in lines[0], (
                    f"Ghost space in title for version={unicode_version}, "
                    f"sample={sample!r}, align={align}, width={width}: {lines[0]!r}"
                )
                assert " …" not in lines[2], (
                    f"Ghost space in subtitle for version={unicode_version}, "
                    f"sample={sample!r}, align={align}, width={width}: {lines[2]!r}"
                )


@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize(
    "panel_style,border_style,expected_border_str,expected_base_str,expected_inline_str",
    [
        ("none", "none", None, "cyan", "bold red"),
        ("none", "blue", "blue", "cyan", "bold red"),
        ("on blue", "none", "on blue", "cyan on blue", "bold red on blue"),
        ("on blue", "yellow", "yellow on blue", "cyan on blue", "bold red on blue"),
    ],
)
def test_panel_title_and_subtitle_base_style_does_not_override_inline_spans(
    align: AlignMethod,
    panel_style: str,
    border_style: str,
    expected_border_str: str | None,
    expected_base_str: str,
    expected_inline_str: str,
) -> None:
    """Base Text.style yields to inline spans while still overriding border_style across aligns and widths."""
    title = Text.from_markup("[bold red]警告[/] 系统状态 🚀", style="cyan")
    subtitle = Text.from_markup("[bold red]警告[/] 系统状态 🚀", style="cyan")
    orig_title_spans = list(title.spans)
    orig_subtitle_spans = list(subtitle.spans)

    exact_fit_width = cell_len(title.plain) + 6  # padded (+2) + border chrome (+4)
    expected_base = Style.parse(expected_base_str)
    expected_inline = Style.parse(expected_inline_str)
    expected_border = (
        Style.null()
        if expected_border_str is None
        else Style.parse(expected_border_str)
    )

    for width in (exact_fit_width, exact_fit_width + 10):
        console = _make_console(width=60)
        panel = Panel(
            "正文内容",
            title=title,
            title_align=align,
            subtitle=subtitle,
            subtitle_align=align,
            style=panel_style,
            border_style=border_style,
            width=width,
        )
        rendered_lines = console.render_lines(panel, console.options, pad=False)
        for line_idx in (0, 2):
            segs = rendered_lines[line_idx]
            assert cell_len("".join(seg.text for seg in segs)) == width
            assert Segment("警告", expected_inline) in segs
            assert Segment(" 系统状态 🚀 ", expected_base) in segs
            assert Segment(" ", expected_base) in segs
            assert segs[0].style == expected_border
            assert segs[-1].style == expected_border

        # ANSI output for the exact repro never turns bold red into bold cyan
        ansi_console = _make_console(width=60)
        ansi_console.print(panel)
        ansi_output = ansi_console.export_text(styles=True)
        if panel_style == "none":
            assert "\x1b[1;31m警告\x1b[0m" in ansi_output
            assert "\x1b[1;36m警告\x1b[0m" not in ansi_output
        else:
            assert "\x1b[1;31;44m警告\x1b[0m" in ansi_output
            assert "\x1b[1;36;44m警告\x1b[0m" not in ansi_output

    # Caller Text instances must remain unmodified
    assert title.style == "cyan"
    assert title.spans == orig_title_spans
    assert subtitle.style == "cyan"
    assert subtitle.spans == orig_subtitle_spans


def test_panel_title_and_subtitle_base_style_precedence_across_text_builders_and_slow_console() -> (
    None
):
    """from_markup, assemble, stylize, attribute resets, and direct-vs-slow render preserve exact precedence."""

    class _SlowConsole(Console):
        def render(
            self,
            renderable: RenderableType,
            options: ConsoleOptions | None = None,
        ) -> Iterable[Segment]:
            return super().render(renderable, options)

    stylized_title = Text("警告 系统状态 🚀", style="cyan")
    stylized_title.stylize("bold red", 0, 2)
    stylized_subtitle = Text("警告 系统状态 🚀", style="cyan")
    stylized_subtitle.stylize("bold red", 0, 2)

    builders: tuple[tuple[Text, Text], ...] = (
        (
            Text.from_markup("[bold red]警告[/] 系统状态 🚀", style="cyan"),
            Text.from_markup("[bold red]警告[/] 系统状态 🚀", style="cyan"),
        ),
        (
            Text.assemble(("警告", "bold red"), " 系统状态 🚀", style="cyan"),
            Text.assemble(("警告", "bold red"), " 系统状态 🚀", style="cyan"),
        ),
        (stylized_title, stylized_subtitle),
    )

    fast_console = _make_console(width=60)
    slow_console = _SlowConsole(
        file=io.StringIO(),
        width=60,
        height=25,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )
    exact_fit_width = cell_len(stylized_title.plain) + 6

    for title_obj, subtitle_obj in builders:
        for width in (exact_fit_width, exact_fit_width + 8):
            panel = Panel(
                "正文内容",
                title=title_obj,
                subtitle=subtitle_obj,
                border_style="blue",
                width=width,
            )
            fast_segs = list(fast_console.render(panel, fast_console.options))
            slow_segs = list(slow_console.render(panel, slow_console.options))
            assert fast_segs == slow_segs

            lines = fast_console.render_lines(panel, fast_console.options, pad=False)
            for line_idx in (0, 2):
                assert Segment("警告", Style.parse("bold red")) in lines[line_idx]
                assert Segment(" 系统状态 🚀 ", Style.parse("cyan")) in lines[line_idx]

    # Inline attribute reset ('not bold') overrides base Text.style ('bold cyan') while inheriting border bg
    reset_title = Text.from_markup("[not bold red]警告[/] 状态", style="bold cyan")
    reset_subtitle = Text.from_markup("[not bold red]警告[/] 状态", style="bold cyan")
    reset_panel = Panel(
        "x",
        title=reset_title,
        subtitle=reset_subtitle,
        style="on black",
        border_style="underline yellow",
        width=24,
    )
    reset_lines = fast_console.render_lines(
        reset_panel, fast_console.options, pad=False
    )
    expected_reset_inline = Style.parse("not bold underline red on black")
    expected_reset_base = Style.parse("bold underline cyan on black")
    for line_idx in (0, 2):
        assert Segment("警告", expected_reset_inline) in reset_lines[line_idx]
        assert Segment(" 状态 ", expected_reset_base) in reset_lines[line_idx]


@pytest.mark.parametrize("align", ["left", "center", "right"])
def test_panel_truncated_and_unpadded_cjk_emoji_with_base_style_and_inline_spans(
    align: AlignMethod,
) -> None:
    """Truncated (crop/ellipsis) and unpadded narrow CJK/emoji titles keep [border, Text.style, inline] precedence."""
    console = _make_console(width=40)
    border_style = Style.parse("yellow on blue")
    base_style = Style.parse("cyan on blue")
    inline_style = Style.parse("bold red on blue")

    # 1. Padded crop truncation (width=12 -> available=8: " 警告系 ")
    crop_title = Text.from_markup("[bold red]警告[/]系统状态🚀", style="cyan")
    crop_subtitle = Text.from_markup("[bold red]警告[/]系统状态🚀", style="cyan")
    crop_lines = console.render_lines(
        Panel(
            "x",
            title=crop_title,
            title_align=align,
            subtitle=crop_subtitle,
            subtitle_align=align,
            style="on blue",
            border_style="yellow",
            width=12,
        ),
        console.options,
        pad=False,
    )
    for line_idx, left_corner, right_corner in ((0, "╭", "╮"), (2, "╰", "╯")):
        assert crop_lines[line_idx] == [
            Segment(f"{left_corner}─", border_style),
            Segment(" ", base_style),
            Segment("警告", inline_style),
            Segment("系 ", base_style),
            Segment(f"─{right_corner}", border_style),
        ]

    # 2. Ellipsis with synthetic space stripping (width=15, excess_space=1)
    ell_title = Text.assemble(
        ("已切换至", "green"),
        ("👍🏽", "red"),
        ("节点", "blue"),
        style="cyan",
        overflow="ellipsis",
    )
    ell_subtitle = Text.assemble(
        ("已切换至", "green"),
        ("👍🏽", "red"),
        ("节点", "blue"),
        style="cyan",
        overflow="ellipsis",
    )
    ell_lines = console.render_lines(
        Panel(
            "x",
            title=ell_title,
            title_align=align,
            subtitle=ell_subtitle,
            subtitle_align=align,
            style="on black",
            border_style="yellow",
            width=15,
        ),
        console.options,
        pad=False,
    )
    ell_border = Style.parse("yellow on black")
    ell_base = Style.parse("cyan on black")
    ell_green = Style.parse("green on black")
    ell_red = Style.parse("red on black")
    for line_idx, left_corner, right_corner in ((0, "╭", "╮"), (2, "╰", "╯")):
        if align == "right":
            assert ell_lines[line_idx] == [
                Segment(f"{left_corner}─", ell_border),
                Segment("─", ell_border),
                Segment(" ", ell_base),
                Segment("已切换至", ell_green),
                Segment("…", ell_red),
                Segment(f"─{right_corner}", ell_border),
            ]
        else:
            assert ell_lines[line_idx] == [
                Segment(f"{left_corner}─", ell_border),
                Segment(" ", ell_base),
                Segment("已切换至", ell_green),
                Segment("…", ell_red),
                Segment("─", ell_border),
                Segment(f"─{right_corner}", ell_border),
            ]

    # 3. Narrow unpadded CJK and multi-codepoint emoji (width=6, _unpad_text)
    for sample, expected_glyph in (
        ("[bold red]警[/]告", "警"),
        ("[bold red]👍🏽[/]状态", "👍🏽"),
    ):
        unpad_lines = console.render_lines(
            Panel(
                "x",
                title=Text.from_markup(sample, style="cyan"),
                title_align=align,
                subtitle=Text.from_markup(sample, style="cyan"),
                subtitle_align=align,
                style="on blue",
                border_style="yellow",
                width=6,
            ),
            console.options,
            pad=False,
        )
        for line_idx, left_corner, right_corner in ((0, "╭", "╮"), (2, "╰", "╯")):
            assert unpad_lines[line_idx] == [
                Segment(f"{left_corner}─", border_style),
                Segment(expected_glyph, inline_style),
                Segment(f"─{right_corner}", border_style),
            ]

    # 4. Narrow unpadded ellipsis (width=7 -> "警…": '警' inline, '…' base style)
    unpad_ell_lines = console.render_lines(
        Panel(
            "x",
            title=Text.from_markup(
                "[bold red]警[/]告状态", style="cyan", overflow="ellipsis"
            ),
            title_align=align,
            subtitle=Text.from_markup(
                "[bold red]警[/]告状态", style="cyan", overflow="ellipsis"
            ),
            subtitle_align=align,
            style="on blue",
            border_style="yellow",
            width=7,
        ),
        console.options,
        pad=False,
    )
    for line_idx, left_corner, right_corner in ((0, "╭", "╮"), (2, "╰", "╯")):
        assert unpad_ell_lines[line_idx] == [
            Segment(f"{left_corner}─", border_style),
            Segment("警", inline_style),
            Segment("…", base_style),
            Segment(f"─{right_corner}", border_style),
        ]

    # 5. Padded multi-codepoint emoji ellipsis (width=8 -> " 👍🏽…")
    emoji_ell_lines = console.render_lines(
        Panel(
            "x",
            title=Text.from_markup(
                "[bold red]👍🏽[/]状态", style="cyan", overflow="ellipsis"
            ),
            title_align=align,
            subtitle=Text.from_markup(
                "[bold red]👍🏽[/]状态", style="cyan", overflow="ellipsis"
            ),
            subtitle_align=align,
            style="on blue",
            border_style="yellow",
            width=8,
        ),
        console.options,
        pad=False,
    )
    for line_idx, left_corner, right_corner in ((0, "╭", "╮"), (2, "╰", "╯")):
        assert emoji_ell_lines[line_idx] == [
            Segment(f"{left_corner}─", border_style),
            Segment(" ", base_style),
            Segment("👍🏽", inline_style),
            Segment("…", base_style),
            Segment(f"─{right_corner}", border_style),
        ]


def test_panel_title_and_subtitle_inline_links_override_base_style_and_link() -> None:
    """Inline span links and colors override both border_style and base Text.style (including outer links)."""
    title = Text.from_markup(
        "[bold red link=https://inner.example]警告[/] 系统状态 🚀",
        style="cyan link https://outer.example",
    )
    subtitle = Text.from_markup(
        "[bold green link=https://sub.example]详情[/] 底部状态 🔥",
        style="magenta link https://outer-sub.example",
    )
    console = _make_console(width=60)

    # Normal fit with excess space
    lines = console.render_lines(
        Panel(
            "正文内容",
            title=title,
            subtitle=subtitle,
            border_style="blue",
            width=36,
        ),
        console.options,
        pad=False,
    )
    title_segs = {seg.text: seg.style for seg in lines[0]}
    assert title_segs["警告"] is not None
    assert title_segs["警告"].color == Style.parse("red").color
    assert title_segs["警告"].bold is True
    assert title_segs["警告"].link == "https://inner.example"
    assert title_segs[" 系统状态 🚀 "] is not None
    assert title_segs[" 系统状态 🚀 "].color == Style.parse("cyan").color
    assert title_segs[" 系统状态 🚀 "].link == "https://outer.example"

    subtitle_segs = {seg.text: seg.style for seg in lines[2]}
    assert subtitle_segs["详情"] is not None
    assert subtitle_segs["详情"].color == Style.parse("green").color
    assert subtitle_segs["详情"].bold is True
    assert subtitle_segs["详情"].link == "https://sub.example"
    assert subtitle_segs[" 底部状态 🔥 "] is not None
    assert subtitle_segs[" 底部状态 🔥 "].color == Style.parse("magenta").color
    assert subtitle_segs[" 底部状态 🔥 "].link == "https://outer-sub.example"

    # Narrow unpadded width preserves inline link over outer base link
    narrow_lines = console.render_lines(
        Panel(
            "x",
            title=title,
            subtitle=subtitle,
            border_style="blue",
            width=6,
        ),
        console.options,
        pad=False,
    )
    narrow_title_seg = narrow_lines[0][1]
    assert narrow_title_seg.text == "警"
    assert narrow_title_seg.style is not None
    assert narrow_title_seg.style.color == Style.parse("red").color
    assert narrow_title_seg.style.bold is True
    assert narrow_title_seg.style.link == "https://inner.example"

    narrow_subtitle_seg = narrow_lines[2][1]
    assert narrow_subtitle_seg.text == "详"
    assert narrow_subtitle_seg.style is not None
    assert narrow_subtitle_seg.style.color == Style.parse("green").color
    assert narrow_subtitle_seg.style.bold is True
    assert narrow_subtitle_seg.style.link == "https://sub.example"


@pytest.mark.parametrize(
    "align,expected_top,expected_bottom",
    [
        ("left", "╭─ 系统监控──╮", "╰─ 系统监控──╯"),
        ("center", "╭─ 系统监控──╮", "╰─ 系统监控──╯"),
        ("right", "╭── 系统监控─╮", "╰── 系统监控─╯"),
    ],
)
def test_panel_crop_does_not_tear_cjk_dash_or_ellipsis_pairs(
    align: AlignMethod, expected_top: str, expected_bottom: str
) -> None:
    """Default crop truncation backs up instead of tearing exact 2-char '——' or '……' pairs."""
    for overflow in ("crop", "fold", "ignore"):
        overflow_mode: OverflowMethod = overflow
        title = Text("系统监控——东京", overflow=overflow_mode)
        subtitle = Text("系统监控……东京", overflow=overflow_mode)
        console = _make_console(width=40)
        console.print(
            Panel(
                "内容",
                title=title,
                title_align=align,
                subtitle=subtitle,
                subtitle_align=align,
                width=14,
            )
        )
        lines = console.export_text(styles=False).splitlines()

        assert len(lines) == 3
        assert [cell_len(line) for line in lines] == [14, 14, 14]
        assert lines[0] == expected_top
        assert lines[2] == expected_bottom
        assert title.overflow == overflow_mode
        assert subtitle.overflow == overflow_mode

    # Plain string title/subtitle (default crop) matches identically
    con_str = _make_console(width=40)
    con_str.print(
        Panel(
            "内容",
            title="系统监控——东京",
            title_align=align,
            subtitle="系统监控……东京",
            subtitle_align=align,
            width=14,
        )
    )
    str_lines = con_str.export_text(styles=False).splitlines()
    assert [cell_len(line) for line in str_lines] == [14, 14, 14]
    assert str_lines[0] == expected_top
    assert str_lines[2] == expected_bottom


@pytest.mark.parametrize(
    "align,expected_top,expected_bottom",
    [
        ("left", "╭─ 系统监控…──╮", "╰─ 系统监控…──╯"),
        ("center", "╭─ 系统监控…──╮", "╰─ 系统监控…──╯"),
        ("right", "╭── 系统监控…─╮", "╰── 系统监控…─╯"),
    ],
)
def test_panel_ellipsis_does_not_tear_cjk_dash_or_ellipsis_pairs(
    align: AlignMethod, expected_top: str, expected_bottom: str
) -> None:
    """Explicit overflow='ellipsis' backs up instead of tearing exact 2-char '——' or '……' pairs."""
    title = Text("系统监控——东京", overflow="ellipsis")
    subtitle = Text("系统监控……东京", overflow="ellipsis")
    console = _make_console(width=40)
    console.print(
        Panel(
            "内容",
            title=title,
            title_align=align,
            subtitle=subtitle,
            subtitle_align=align,
            width=15,
        )
    )
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 3
    assert [cell_len(line) for line in lines] == [15, 15, 15]
    assert lines[0] == expected_top
    assert lines[2] == expected_bottom
    assert title.overflow == "ellipsis"
    assert subtitle.overflow == "ellipsis"


@pytest.mark.parametrize("align", ["left", "center", "right"])
def test_panel_narrow_unpad_fallback_preserves_leading_cjk_pairs(
    align: AlignMethod,
) -> None:
    """Narrow panels unpad leading '——' / '……' pairs cleanly instead of tearing them, and solid-fallback when too narrow."""
    # Crop at width=6: unpads to intact '——' / '……' instead of ' —' / ' …'
    con_crop_6 = _make_console(width=40)
    con_crop_6.print(
        Panel(
            "x",
            title="——东京",
            title_align=align,
            subtitle="……东京",
            subtitle_align=align,
            width=6,
        )
    )
    crop_6 = con_crop_6.export_text(styles=False).splitlines()
    assert [cell_len(line) for line in crop_6] == [6, 6, 6]
    assert crop_6[0] == "╭─——─╮"
    assert crop_6[2] == "╰─……─╯"

    # Crop at width=5: 1 cell cannot fit intact pair -> solid borders
    con_crop_5 = _make_console(width=40)
    con_crop_5.print(
        Panel(
            "x",
            title="——东京",
            title_align=align,
            subtitle="……东京",
            subtitle_align=align,
            width=5,
        )
    )
    crop_5 = con_crop_5.export_text(styles=False).splitlines()
    assert [cell_len(line) for line in crop_5] == [5, 5, 5]
    assert crop_5[0] == "╭───╮"
    assert crop_5[2] == "╰───╯"

    # Ellipsis at width=7: unpads to intact '——…' / '………' instead of ' —…' / ' ……'
    con_ell_7 = _make_console(width=40)
    con_ell_7.print(
        Panel(
            "x",
            title=Text("——东京", overflow="ellipsis"),
            title_align=align,
            subtitle=Text("……东京", overflow="ellipsis"),
            subtitle_align=align,
            width=7,
        )
    )
    ell_7 = con_ell_7.export_text(styles=False).splitlines()
    assert [cell_len(line) for line in ell_7] == [7, 7, 7]
    assert ell_7[0] == "╭─——…─╮"
    assert ell_7[2] == "╰─………─╯"

    # Ellipsis at width=6: 2 cells cannot fit intact pair + ellipsis -> solid borders
    con_ell_6 = _make_console(width=40)
    con_ell_6.print(
        Panel(
            "x",
            title=Text("——东京", overflow="ellipsis"),
            title_align=align,
            subtitle=Text("……东京", overflow="ellipsis"),
            subtitle_align=align,
            width=6,
        )
    )
    ell_6 = con_ell_6.export_text(styles=False).splitlines()
    assert [cell_len(line) for line in ell_6] == [6, 6, 6]
    assert ell_6[0] == "╭────╮"
    assert ell_6[2] == "╰────╯"

    # Zero-width prefix before '——' still unpads at width=6 and solid-falls-back at width=5
    con_zwsp_6 = _make_console(width=40)
    con_zwsp_6.print(
        Panel(
            "x",
            title="\u200b——东京",
            title_align=align,
            subtitle="\u200b……东京",
            subtitle_align=align,
            width=6,
        )
    )
    zwsp_6 = con_zwsp_6.export_text(styles=False).splitlines()
    assert [cell_len(line) for line in zwsp_6] == [6, 6, 6]
    assert zwsp_6[0] == "╭─\u200b——─╮"
    assert zwsp_6[2] == "╰─\u200b……─╯"

    con_zwsp_5 = _make_console(width=40)
    con_zwsp_5.print(
        Panel(
            "x",
            title="\u200b——东京",
            title_align=align,
            subtitle="\u200b……东京",
            subtitle_align=align,
            width=5,
        )
    )
    zwsp_5 = con_zwsp_5.export_text(styles=False).splitlines()
    assert [cell_len(line) for line in zwsp_5] == [5, 5, 5]
    assert zwsp_5[0] == "╭───╮"
    assert zwsp_5[2] == "╰───╯"

    # Leading space before pair: width=6 solid border, width=7 unpads to intact " ——" / " ……"
    con_sp_6 = _make_console(width=40)
    con_sp_6.print(
        Panel(
            "x",
            title=" ——东京",
            title_align=align,
            subtitle=" ……东京",
            subtitle_align=align,
            width=6,
        )
    )
    sp_6 = con_sp_6.export_text(styles=False).splitlines()
    assert [cell_len(line) for line in sp_6] == [6, 6, 6]
    assert sp_6[0] == "╭────╮"
    assert sp_6[2] == "╰────╯"

    con_sp_7 = _make_console(width=40)
    con_sp_7.print(
        Panel(
            "x",
            title=" ——东京",
            title_align=align,
            subtitle=" ……东京",
            subtitle_align=align,
            width=7,
        )
    )
    sp_7 = con_sp_7.export_text(styles=False).splitlines()
    assert [cell_len(line) for line in sp_7] == [7, 7, 7]
    assert sp_7[0] == "╭─ ——─╮"
    assert sp_7[2] == "╰─ ……─╯"


def test_panel_cjk_pair_edge_cases_single_intact_triple_zwj_and_unpadded_literal_ellipsis() -> (
    None
):
    """Single '—'/'…', intact pairs, 3-char runs, ZWJ-joined dashes, and unpadded literal '……' keep exact widths."""
    # 1. Single '—' and '…' are preserved (not backed up)
    con_single_crop = _make_console(width=40)
    con_single_crop.print(
        Panel("内容", title="系统监控—东京", subtitle="系统监控…东京", width=14)
    )
    single_crop = con_single_crop.export_text(styles=False).splitlines()
    assert single_crop[0] == "╭─ 系统监控—─╮"
    assert single_crop[2] == "╰─ 系统监控…─╯"

    con_single_ell = _make_console(width=40)
    con_single_ell.print(
        Panel(
            "内容",
            title=Text("系统监控—东京", overflow="ellipsis"),
            subtitle=Text("系统监控…东京", overflow="ellipsis"),
            width=15,
        )
    )
    single_ell = con_single_ell.export_text(styles=False).splitlines()
    assert single_ell[0] == "╭─ 系统监控—…─╮"
    assert single_ell[2] == "╰─ 系统监控……─╯"

    # 2. Intact 2-char pairs when width fits both chars are preserved
    con_intact_crop = _make_console(width=40)
    con_intact_crop.print(
        Panel("内容", title="系统监控——东京", subtitle="系统监控……东京", width=15)
    )
    intact_crop = con_intact_crop.export_text(styles=False).splitlines()
    assert intact_crop[0] == "╭─ 系统监控——─╮"
    assert intact_crop[2] == "╰─ 系统监控……─╯"

    con_intact_ell = _make_console(width=40)
    con_intact_ell.print(
        Panel(
            "内容",
            title=Text("系统监控——东京", overflow="ellipsis"),
            subtitle=Text("系统监控……东京", overflow="ellipsis"),
            width=16,
        )
    )
    intact_ell = con_intact_ell.export_text(styles=False).splitlines()
    assert intact_ell[0] == "╭─ 系统监控——…─╮"
    assert intact_ell[2] == "╰─ 系统监控………─╯"

    # 3. 3-char runs ('———', '………') are NOT treated as 2-char pairs
    con_triple_crop_14 = _make_console(width=40)
    con_triple_crop_14.print(
        Panel("内容", title="系统监控———东京", subtitle="系统监控………东京", width=14)
    )
    triple_crop_14 = con_triple_crop_14.export_text(styles=False).splitlines()
    assert triple_crop_14[0] == "╭─ 系统监控—─╮"
    assert triple_crop_14[2] == "╰─ 系统监控…─╯"

    con_triple_crop_15 = _make_console(width=40)
    con_triple_crop_15.print(
        Panel("内容", title="系统监控———东京", subtitle="系统监控………东京", width=15)
    )
    triple_crop_15 = con_triple_crop_15.export_text(styles=False).splitlines()
    assert triple_crop_15[0] == "╭─ 系统监控——─╮"
    assert triple_crop_15[2] == "╰─ 系统监控……─╯"

    con_triple_ell_15 = _make_console(width=40)
    con_triple_ell_15.print(
        Panel(
            "内容",
            title=Text("系统监控———东京", overflow="ellipsis"),
            subtitle=Text("系统监控………东京", overflow="ellipsis"),
            width=15,
        )
    )
    triple_ell_15 = con_triple_ell_15.export_text(styles=False).splitlines()
    assert triple_ell_15[0] == "╭─ 系统监控—…─╮"
    assert triple_ell_15[2] == "╰─ 系统监控……─╯"

    # 4. ZWJ immediately before '——' does not corrupt border width
    for sample in ("😀\u200d——东京", "\u200d——东京"):
        for overflow in ("crop", "ellipsis"):
            overflow_mode: OverflowMethod = overflow
            for width in range(5, 14):
                con_zwj = _make_console(width=40)
                con_zwj.print(
                    Panel(
                        "x",
                        title=Text(sample, overflow=overflow_mode),
                        subtitle=Text(sample, overflow=overflow_mode),
                        width=width,
                    )
                )
                zwj_lines = con_zwj.export_text(styles=False).splitlines()
                assert [cell_len(line) for line in zwj_lines] == [width, width, width]

    # 5. Literal '……' with surrounding whitespace/zero-width chars on standard & unpadded Panels keeps exact width
    class _UnpaddedPairPanel(Panel):
        @property
        def _title(self) -> Text | None:
            if self.title is None:
                return None
            text = (
                Text.from_markup(self.title)
                if isinstance(self.title, str)
                else self.title.copy()
            )
            text.end = ""
            text.no_wrap = True
            return text

        @property
        def _subtitle(self) -> Text | None:
            if self.subtitle is None:
                return None
            text = (
                Text.from_markup(self.subtitle)
                if isinstance(self.subtitle, str)
                else self.subtitle.copy()
            )
            text.end = ""
            text.no_wrap = True
            return text

    for align in ("left", "center", "right"):
        align_method: AlignMethod = align
        # Standard Panel with " ……  " at width=7 hits raw_pair_trimmed + fits_literal_ellipsis
        con_std_lit = _make_console(width=40)
        con_std_lit.print(
            Panel(
                "x",
                title=Text(" ……  ", overflow="ellipsis"),
                title_align=align_method,
                subtitle=Text(" ……  ", overflow="ellipsis"),
                subtitle_align=align_method,
                width=7,
            )
        )
        std_lit = con_std_lit.export_text(styles=False).splitlines()
        assert [cell_len(line) for line in std_lit] == [7, 7, 7]

        # Unpadded subclass with " …… \u200b" at width=7 hits padded_pair_trimmed + fits_literal_ellipsis
        con_unp_lit = _make_console(width=40)
        con_unp_lit.print(
            _UnpaddedPairPanel(
                "x",
                title=Text(" …… \u200b", overflow="ellipsis"),
                title_align=align_method,
                subtitle=Text(" …… \u200b", overflow="ellipsis"),
                subtitle_align=align_method,
                width=7,
            )
        )
        unp_lit = con_unp_lit.export_text(styles=False).splitlines()
        assert [cell_len(line) for line in unp_lit] == [7, 7, 7]


@pytest.mark.parametrize("align", ["left", "center", "right"])
def test_panel_cjk_pair_truncation_preserves_styles_and_spans(
    align: AlignMethod,
) -> None:
    """Backing up split '——'/'……' pairs preserves base Text.style, inline spans, and border_style."""
    console = _make_console(width=40)
    border_style = Style.parse("yellow on black")
    base_style = Style.parse("cyan on black")
    green_style = Style.parse("green on black")
    red_style = Style.parse("red on black")
    blue_style = Style.parse("blue on black")

    # 1. Crop backup at width=14: extra fill cell uses border_style, prefix keeps inline green span
    crop_title = Text.assemble(
        ("系统监控", "green"), ("——", "red"), ("东京", "blue"), style="cyan"
    )
    crop_subtitle = Text.assemble(
        ("系统监控", "green"), ("……", "red"), ("东京", "blue"), style="cyan"
    )
    crop_lines = console.render_lines(
        Panel(
            "x",
            title=crop_title,
            title_align=align,
            subtitle=crop_subtitle,
            subtitle_align=align,
            style="on black",
            border_style="yellow",
            width=14,
        ),
        console.options,
        pad=False,
    )
    for line_idx, left_corner, right_corner in ((0, "╭", "╮"), (2, "╰", "╯")):
        if align == "right":
            assert crop_lines[line_idx] == [
                Segment(f"{left_corner}─", border_style),
                Segment("─", border_style),
                Segment(" ", base_style),
                Segment("系统监控", green_style),
                Segment(f"─{right_corner}", border_style),
            ]
        else:
            assert crop_lines[line_idx] == [
                Segment(f"{left_corner}─", border_style),
                Segment(" ", base_style),
                Segment("系统监控", green_style),
                Segment("─", border_style),
                Segment(f"─{right_corner}", border_style),
            ]

    # 2. Ellipsis backup at width=15: '…' inherits split pair's red span, extra fill uses border_style
    ell_title = Text.assemble(
        ("系统监控", "green"),
        ("——", "red"),
        ("东京", "blue"),
        style="cyan",
        overflow="ellipsis",
    )
    ell_subtitle = Text.assemble(
        ("系统监控", "green"),
        ("……", "red"),
        ("东京", "blue"),
        style="cyan",
        overflow="ellipsis",
    )
    ell_lines = console.render_lines(
        Panel(
            "x",
            title=ell_title,
            title_align=align,
            subtitle=ell_subtitle,
            subtitle_align=align,
            style="on black",
            border_style="yellow",
            width=15,
        ),
        console.options,
        pad=False,
    )
    for line_idx, left_corner, right_corner in ((0, "╭", "╮"), (2, "╰", "╯")):
        if align == "right":
            assert ell_lines[line_idx] == [
                Segment(f"{left_corner}─", border_style),
                Segment("─", border_style),
                Segment(" ", base_style),
                Segment("系统监控", green_style),
                Segment("…", red_style),
                Segment(f"─{right_corner}", border_style),
            ]
        else:
            assert ell_lines[line_idx] == [
                Segment(f"{left_corner}─", border_style),
                Segment(" ", base_style),
                Segment("系统监控", green_style),
                Segment("…", red_style),
                Segment("─", border_style),
                Segment(f"─{right_corner}", border_style),
            ]

    # 3. Narrow unpad fallback keeps leading pair span aligned at index 0 (crop width=6 & ellipsis width=7)
    unpad_crop_lines = console.render_lines(
        Panel(
            "x",
            title=Text.assemble(("——", "red"), ("东京", "blue"), style="cyan"),
            title_align=align,
            subtitle=Text.assemble(("……", "red"), ("东京", "blue"), style="cyan"),
            subtitle_align=align,
            style="on black",
            border_style="yellow",
            width=6,
        ),
        console.options,
        pad=False,
    )
    assert unpad_crop_lines[0] == [
        Segment("╭─", border_style),
        Segment("——", red_style),
        Segment("─╮", border_style),
    ]
    assert unpad_crop_lines[2] == [
        Segment("╰─", border_style),
        Segment("……", red_style),
        Segment("─╯", border_style),
    ]

    unpad_ell_lines = console.render_lines(
        Panel(
            "x",
            title=Text.assemble(
                ("——", "red"), ("东京", "blue"), style="cyan", overflow="ellipsis"
            ),
            title_align=align,
            subtitle=Text.assemble(
                ("……", "red"), ("东京", "blue"), style="cyan", overflow="ellipsis"
            ),
            subtitle_align=align,
            style="on black",
            border_style="yellow",
            width=7,
        ),
        console.options,
        pad=False,
    )
    assert unpad_ell_lines[0] == [
        Segment("╭─", border_style),
        Segment("——", red_style),
        Segment("…", blue_style),
        Segment("─╮", border_style),
    ]
    assert unpad_ell_lines[2] == [
        Segment("╰─", border_style),
        Segment("……", red_style),
        Segment("…", blue_style),
        Segment("─╯", border_style),
    ]


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_panel_cjk_pairs_not_torn_across_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """Across all 21 Unicode versions, Panel titles/subtitles never tear exact 2-char '——'/'……' pairs."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    aligns: tuple[AlignMethod, ...] = ("left", "center", "right")
    console = _make_console(width=40)

    for align in aligns:
        # Crop at width=14 and narrow unpad at width=6
        for width, title_str, subtitle_str, expected_top, expected_bottom in (
            (
                14,
                "系统监控——东京",
                "系统监控……东京",
                "╭── 系统监控─╮" if align == "right" else "╭─ 系统监控──╮",
                "╰── 系统监控─╯" if align == "right" else "╰─ 系统监控──╯",
            ),
            (6, "——东京", "……东京", "╭─——─╮", "╰─……─╯"),
        ):
            con = _make_console(width=40)
            con.print(
                Panel(
                    "x",
                    title=title_str,
                    title_align=align,
                    subtitle=subtitle_str,
                    subtitle_align=align,
                    width=width,
                )
            )
            lines = con.export_text(styles=False).splitlines()
            assert [cell_len(line) for line in lines] == [width, width, width]
            assert lines[0] == expected_top
            assert lines[2] == expected_bottom

        # Ellipsis at width=15 and narrow unpad at width=7
        for width, title_str, subtitle_str, expected_top, expected_bottom in (
            (
                15,
                "系统监控——东京",
                "系统监控……东京",
                "╭── 系统监控…─╮" if align == "right" else "╭─ 系统监控…──╮",
                "╰── 系统监控…─╯" if align == "right" else "╰─ 系统监控…──╯",
            ),
            (7, "——东京", "……东京", "╭─——…─╮", "╰─………─╯"),
        ):
            con = _make_console(width=40)
            con.print(
                Panel(
                    "x",
                    title=Text(title_str, overflow="ellipsis"),
                    title_align=align,
                    subtitle=Text(subtitle_str, overflow="ellipsis"),
                    subtitle_align=align,
                    width=width,
                )
            )
            lines = con.export_text(styles=False).splitlines()
            assert [cell_len(line) for line in lines] == [width, width, width]
            assert lines[0] == expected_top
            assert lines[2] == expected_bottom

    # Exact width invariant across widths 5..18 for mixed pairs
    for overflow in ("crop", "ellipsis"):
        overflow_mode: OverflowMethod = overflow
        for width in range(5, 19):
            rendered_lines = console.render_lines(
                Panel(
                    "x",
                    title=Text("系统监控——东京", overflow=overflow_mode),
                    subtitle=Text("系统监控……东京", overflow=overflow_mode),
                    width=width,
                ),
                console.options,
                pad=False,
            )
            plain_lines = ["".join(seg.text for seg in line) for line in rendered_lines]
            assert [cell_len(line) for line in plain_lines] == [width, width, width]
            assert "系统监控—─" not in plain_lines[0]
            assert "系统监控—…" not in plain_lines[0]
            if overflow_mode == "crop":
                assert "系统监控…─" not in plain_lines[2]
            else:
                assert "系统监控……─" not in plain_lines[2]


@pytest.mark.parametrize(
    "title,subtitle",
    [
        ("[/var/log/中文.log]", "[/etc/配置/app.toml]"),
        ("[bold red]中文标题[/bold red]", "[italic]副标题[/italic]"),
        ("[dev/测试]", "[@张三]"),
        ("[#1]", "[a/b/中文]"),
    ],
)
def test_panel_console_markup_false_preserves_literal_brackets_and_measure(
    title: str, subtitle: str
) -> None:
    """Console(markup=False) renders and measures Panel bracket titles/subtitles verbatim without MarkupError."""
    console = Console(
        file=io.StringIO(),
        width=80,
        height=25,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        _environ={},
    )
    panel = Panel.fit("日志内容", title=title, subtitle=subtitle)
    expected_width = max(
        cell_len("日志内容") + 4, cell_len(title) + 6, cell_len(subtitle) + 6
    )

    assert console.measure(panel) == Measurement(expected_width, expected_width)
    console.print(panel)
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 3
    assert [cell_len(line) for line in lines] == [expected_width] * 3
    assert f" {title} " in lines[0]
    assert f" {subtitle} " in lines[2]

    # Fixed-width Panel also truncates cleanly without raising MarkupError
    fixed_console = Console(
        file=io.StringIO(),
        width=80,
        height=25,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        _environ={},
    )
    fixed_panel = Panel("日志内容", title=title, subtitle=subtitle, width=16)
    assert fixed_console.measure(fixed_panel) == Measurement(16, 16)
    fixed_console.print(fixed_panel)
    fixed_lines = fixed_console.export_text(styles=False).splitlines()
    assert len(fixed_lines) == 3
    assert [cell_len(line) for line in fixed_lines] == [16, 16, 16]
    assert fixed_lines[0].startswith("╭") and fixed_lines[0].endswith("╮")
    assert fixed_lines[2].startswith("╰") and fixed_lines[2].endswith("╯")


def test_panel_per_call_markup_override_and_no_highlighting() -> None:
    """Per-call markup=False/True overrides console default in print/measure, and labels are never highlighted."""
    # 1. Default Console(markup=True) overridden with markup=False
    con_default = _make_console(width=80)
    panel_literal = Panel.fit(
        "日志内容",
        title="[/var/log/中文.log]\n第二行\t列",
        subtitle="[bold]中文副标题[/bold]",
    )
    expected_title = "[/var/log/中文.log] 第二行      列"
    expected_subtitle = "[bold]中文副标题[/bold]"
    expected_width = max(cell_len(expected_title) + 6, cell_len(expected_subtitle) + 6)

    opts_no_markup = con_default.options.update(markup=False)
    assert con_default.measure(panel_literal, options=opts_no_markup) == Measurement(
        expected_width, expected_width
    )
    con_default.print(panel_literal, markup=False)
    lines = con_default.export_text(styles=False).splitlines()
    assert [cell_len(line) for line in lines] == [expected_width] * 3
    assert f" {expected_title} " in lines[0]
    assert f" {expected_subtitle} " in lines[2]

    # 2. Nested Panel inherits per-call markup=False
    con_nested = _make_console(width=80)
    outer = Panel(
        Panel.fit("内部", title="[/nested/中文.log]"),
        title="[/outer/中文.log]",
    )
    con_nested.print(outer, markup=False)
    nested_text = con_nested.export_text(styles=False)
    assert "[/outer/中文.log]" in nested_text
    assert "[/nested/中文.log]" in nested_text

    # 3. Console(markup=False) overridden with markup=True parses markup and applies style
    con_off = Console(
        file=io.StringIO(),
        width=80,
        height=25,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        _environ={},
    )
    styled_panel = Panel.fit(
        "x",
        title="[bold cyan]中文标题[/bold cyan]",
        subtitle="[green]中文副题[/green]",
        title_align="left",
        subtitle_align="right",
        border_style="yellow",
    )
    opts_markup = con_off.options.update(markup=True)
    assert con_off.measure(styled_panel, options=opts_markup) == Measurement(14, 14)
    rendered = con_off.render_lines(styled_panel, opts_markup, pad=False)
    assert "".join(seg.text for seg in rendered[0]) == "╭─ 中文标题 ─╮"
    assert "".join(seg.text for seg in rendered[2]) == "╰─ 中文副题 ─╯"
    assert any(
        seg.text == "中文标题" and seg.style == Style.parse("bold cyan")
        for seg in rendered[0]
    )
    assert any(
        seg.text == "中文副题" and seg.style == Style.parse("green")
        for seg in rendered[2]
    )

    # 4. Highlighting stays disabled on string titles/subtitles even when Console(highlight=True)
    for markup_flag in (True, False):
        con_hl = Console(
            file=io.StringIO(),
            width=80,
            height=25,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            markup=markup_flag,
            highlight=True,
            _environ={},
        )
        hl_panel = Panel.fit(
            "x",
            title="12345 /var/log/中文.log True",
            subtitle="https://example.com 404",
            border_style="blue",
        )
        hl_lines = con_hl.render_lines(hl_panel, con_hl.options, pad=False)
        blue = Style.parse("blue")
        assert all(seg.style == blue for seg in hl_lines[0])
        assert all(seg.style == blue for seg in hl_lines[2])

    # 5. Default Console(markup=True) with options.markup=None preserves styles, alignments, and measurement
    con_std = _make_console(width=24)
    default_panel = Panel(
        "x",
        title="[bold red]中文[/bold red]",
        title_align="left",
        subtitle="[cyan]副题[/cyan]",
        subtitle_align="right",
        border_style="yellow",
        width=20,
    )
    assert con_std.measure(default_panel) == Measurement(20, 20)
    std_lines = con_std.render_lines(default_panel, con_std.options, pad=False)
    assert "".join(seg.text for seg in std_lines[0]) == "╭─ 中文 ───────────╮"
    assert "".join(seg.text for seg in std_lines[2]) == "╰─────────── 副题 ─╯"
    assert any(
        seg.text == "中文" and seg.style == Style.parse("bold red")
        for seg in std_lines[0]
    )
    assert any(
        seg.text == "副题" and seg.style == Style.parse("cyan") for seg in std_lines[2]
    )


@pytest.mark.parametrize("markup_flag", [True, False])
def test_panel_console_emoji_false_and_emoji_variant_widths(
    markup_flag: bool,
) -> None:
    """Panel honors Console(emoji=False) and Console(emoji_variant=...) in both render and measure."""
    # 1. emoji=False keeps emoji codes literal
    con_no_emoji = Console(
        file=io.StringIO(),
        width=80,
        height=25,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=markup_flag,
        emoji=False,
        _environ={},
    )
    title_code = ":warning: 告警"
    subtitle_code = ":rocket: 发布"
    p_no_emoji = Panel.fit("x", title=title_code, subtitle=subtitle_code)
    expected_no_emoji_width = cell_len(title_code) + 6  # 14 + 6 = 20
    assert con_no_emoji.measure(p_no_emoji) == Measurement(
        expected_no_emoji_width, expected_no_emoji_width
    )
    con_no_emoji.print(p_no_emoji)
    no_emoji_lines = con_no_emoji.export_text(styles=False).splitlines()
    assert [cell_len(line) for line in no_emoji_lines] == [expected_no_emoji_width] * 3
    assert f" {title_code} " in no_emoji_lines[0]
    assert f" {subtitle_code} " in no_emoji_lines[2]

    # When markup=True and emoji=False, markup styles still apply while emoji codes stay literal
    if markup_flag:
        styled_no_emoji = Panel.fit("x", title="[bold]:warning: 告警[/bold]")
        rendered = con_no_emoji.render_lines(
            styled_no_emoji, con_no_emoji.options, pad=False
        )
        assert any(
            seg.text == ":warning: 告警" and seg.style == Style.parse("bold")
            for seg in rendered[0]
        )

    # 2. emoji_variant="emoji" (⚠️ width 2) vs "text" (⚠︎ width 1) vs None (⚠ width 1)
    from rich.emoji import EmojiVariant

    variants: tuple[tuple[EmojiVariant | None, str, int], ...] = (
        ("emoji", "\u26a0\ufe0f 告警", 13),  # 2 + 1 + 4 + 6
        ("text", "\u26a0\ufe0e 告警", 12),  # 1 + 1 + 4 + 6
        (None, "\u26a0 告警", 12),  # 1 + 1 + 4 + 6
    )
    for variant, expected_label, expected_width in variants:
        con_var = Console(
            file=io.StringIO(),
            width=80,
            height=25,
            record=True,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            markup=markup_flag,
            emoji=True,
            emoji_variant=variant,
            _environ={},
        )
        p_var = Panel.fit("x", title=":warning: 告警", subtitle=":warning: 告警")
        assert con_var.measure(p_var) == Measurement(expected_width, expected_width)
        con_var.print(p_var)
        var_lines = con_var.export_text(styles=False).splitlines()
        assert [cell_len(line) for line in var_lines] == [expected_width] * 3
        assert f" {expected_label} " in var_lines[0]
        assert f" {expected_label} " in var_lines[2]

        # Narrow fixed-width clipping stays exact for both width-2 and width-1 variants
        con_fixed = Console(
            file=io.StringIO(),
            width=80,
            height=25,
            record=True,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            markup=markup_flag,
            emoji=True,
            emoji_variant=variant,
            _environ={},
        )
        con_fixed.print(
            Panel("x", title=":warning: 告警", subtitle=":warning: 告警", width=11)
        )
        fixed_lines = con_fixed.export_text(styles=False).splitlines()
        assert [cell_len(line) for line in fixed_lines] == [11, 11, 11]
        assert fixed_lines[0].startswith("╭") and fixed_lines[0].endswith("╮")
        assert fixed_lines[2].startswith("╰") and fixed_lines[2].endswith("╯")


def test_panel_text_labels_not_parsed_or_mutated_and_subclass_compat() -> None:
    """Text titles/subtitles bypass markup/emoji without mutation; _title/_subtitle compat & overrides remain intact."""
    raw_title = "[/var/log/中文.log] :warning:\n换行\t制表"
    raw_subtitle = "[bold]副标题[/bold] :warning:"
    orig_title_spans = [Span(0, 5, "bold")]
    orig_subtitle_spans = [Span(0, 6, "italic")]
    title_obj = Text(raw_title, style="cyan", spans=list(orig_title_spans))
    subtitle_obj = Text(raw_subtitle, style="green", spans=list(orig_subtitle_spans))
    panel = Panel.fit("内容", title=title_obj, subtitle=subtitle_obj)

    for markup_flag, emoji_flag, print_markup in (
        (True, True, None),
        (False, False, None),
        (True, True, False),
    ):
        con = Console(
            file=io.StringIO(),
            width=100,
            height=25,
            record=True,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            markup=markup_flag,
            emoji=emoji_flag,
            emoji_variant="emoji",
            _environ={},
        )
        con.print(panel, markup=print_markup)
        lines = con.export_text(styles=False).splitlines()
        expected_title = "[/var/log/中文.log] :warning: 换行      制表"
        assert f" {expected_title} " in lines[0]
        assert f" {raw_subtitle} " in lines[2]
        assert "\u26a0" not in lines[0]
        assert "\u26a0" not in lines[2]
        assert title_obj.plain == raw_title
        assert title_obj.style == "cyan"
        assert title_obj.spans == orig_title_spans
        assert title_obj.end == "\n"
        assert title_obj.no_wrap is None
        assert subtitle_obj.plain == raw_subtitle
        assert subtitle_obj.style == "green"
        assert subtitle_obj.spans == orig_subtitle_spans
        assert subtitle_obj.end == "\n"
        assert subtitle_obj.no_wrap is None

    # Direct _title / _subtitle properties stay backwards compatible
    prop_panel = Panel("x", title="[bold]中文[/bold]", subtitle="[red]副题[/red]")
    prop_title = prop_panel._title
    prop_subtitle = prop_panel._subtitle
    assert prop_title is not None and prop_title.plain == " 中文 "
    assert prop_title.spans == [Span(1, 3, "bold")]
    assert prop_subtitle is not None and prop_subtitle.plain == " 副题 "
    assert prop_subtitle.spans == [Span(1, 3, "red")]
    for empty in (None, "", Text("")):
        empty_panel = Panel("x", title=empty, subtitle=empty)
        assert empty_panel._title is None
        assert empty_panel._subtitle is None

    # Empty labels under Console(markup=False) produce identical solid borders
    con_empty = Console(
        file=io.StringIO(),
        width=40,
        record=True,
        legacy_windows=False,
        markup=False,
        _environ={},
    )
    con_none = Console(
        file=io.StringIO(),
        width=40,
        record=True,
        legacy_windows=False,
        markup=False,
        _environ={},
    )
    con_empty.print(Panel.fit("x", title="", subtitle=Text("")))
    con_none.print(Panel.fit("x", title=None, subtitle=None))
    assert con_empty.export_text(styles=False) == con_none.export_text(styles=False)

    # Subclass overriding only _title or only _subtitle still dispatches the override
    # while honoring markup=False on the non-overridden label
    class _TitleOnlyOverridePanel(Panel):
        @property
        def _title(self) -> Text | None:
            return Text("自定义标题", end="", no_wrap=True)

    class _SubtitleOnlyOverridePanel(Panel):
        @property
        def _subtitle(self) -> Text | None:
            return Text("自定义副题", end="", no_wrap=True)

    # Plain subclass without overrides inherits console.render_str behavior for both
    class _PlainSubPanel(Panel):
        pass

    con_sub = Console(
        file=io.StringIO(),
        width=60,
        record=True,
        legacy_windows=False,
        markup=False,
        _environ={},
    )
    override_panel = _TitleOnlyOverridePanel("x", subtitle="[/var/log/中文.log]")
    expected_sub_w = cell_len("[/var/log/中文.log]") + 6
    assert con_sub.measure(override_panel) == Measurement(
        expected_sub_w, expected_sub_w
    )
    con_sub.print(override_panel)
    sub_lines = con_sub.export_text(styles=False).splitlines()
    assert "─自定义标题─" in sub_lines[0]
    assert " [/var/log/中文.log] " in sub_lines[2]

    con_sub2 = Console(
        file=io.StringIO(),
        width=60,
        record=True,
        legacy_windows=False,
        markup=False,
        _environ={},
    )
    override_sub_panel = _SubtitleOnlyOverridePanel("x", title="[/var/log/中文.log]")
    assert con_sub2.measure(override_sub_panel) == Measurement(
        expected_sub_w, expected_sub_w
    )
    con_sub2.print(override_sub_panel)
    sub2_lines = con_sub2.export_text(styles=False).splitlines()
    assert " [/var/log/中文.log] " in sub2_lines[0]
    assert "─自定义副题─" in sub2_lines[2]

    con_plain_sub = Console(
        file=io.StringIO(),
        width=60,
        record=True,
        legacy_windows=False,
        markup=False,
        _environ={},
    )
    con_plain_sub.print(
        _PlainSubPanel.fit("x", title="[/a/中文.log]", subtitle="[/b/中文.log]")
    )
    plain_sub_lines = con_plain_sub.export_text(styles=False).splitlines()
    assert " [/a/中文.log] " in plain_sub_lines[0]
    assert " [/b/中文.log] " in plain_sub_lines[2]


def test_traceback_panel_title_renders_styled_when_markup_disabled() -> None:
    """Traceback's internal Panel title stays styled when markup is disabled."""
    from rich.traceback import Traceback

    def _boom() -> None:
        raise ValueError("boom")

    def _make_tb_console(*, markup: bool) -> Console:
        return Console(
            file=io.StringIO(),
            width=80,
            record=True,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            markup=markup,
            _environ={},
        )

    con_ref = _make_tb_console(markup=True)
    con_no_markup = _make_tb_console(markup=False)
    con_print_no_markup = _make_tb_console(markup=True)

    try:
        _boom()
    except ValueError:
        con_ref.print_exception()
        con_no_markup.print_exception()
        con_print_no_markup.print(Traceback(), markup=False)

    expected_styled_top = con_ref.export_text(styles=True).splitlines()[0]
    for con in (con_no_markup, con_print_no_markup):
        plain_top = con.export_text(clear=False, styles=False).splitlines()[0]
        styled_top = con.export_text(clear=False, styles=True).splitlines()[0]
        assert " Traceback (most recent call last) " in plain_top
        assert "[traceback.title]" not in plain_top
        assert "[dim]" not in plain_top
        assert styled_top == expected_styled_top
        assert "\x1b[" in styled_top


def test_console_log_locals_panel_title_renders_italic_when_markup_disabled() -> None:
    """Console(markup=False).log(..., log_locals=True) renders italic 'locals' with un-italicized pad spaces."""

    def _make_log_console(*, markup: bool) -> tuple[Console, io.StringIO]:
        stream = io.StringIO()
        console = Console(
            file=stream,
            width=80,
            record=True,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            log_time_format="[TIME]",
            log_path=False,
            markup=markup,
            _environ={},
        )
        return console, stream

    def _log_literal(console: Console) -> None:
        item = "中文变量"
        assert item
        console.log("中文日志 [/tmp/a]", log_locals=True)

    def _log_reference(console: Console) -> None:
        item = "中文变量"
        assert item
        console.log("中文日志", log_locals=True)

    con_no_markup, stream_no_markup = _make_log_console(markup=False)
    con_ref, stream_ref = _make_log_console(markup=True)

    _log_literal(con_no_markup)
    _log_reference(con_ref)

    plain_no_markup = con_no_markup.export_text(styles=False)
    assert "中文日志 [/tmp/a]" in plain_no_markup
    assert " locals " in plain_no_markup
    assert "[i]locals" not in plain_no_markup

    styled_lines_no_markup = stream_no_markup.getvalue().splitlines()
    styled_lines_ref = stream_ref.getvalue().splitlines()
    top_no_markup = next(line for line in styled_lines_no_markup if "╭" in line)
    top_ref = next(line for line in styled_lines_ref if "╭" in line)

    assert "[i]locals" not in top_no_markup
    assert "\x1b[34m \x1b[0m\x1b[3;34mlocals\x1b[0m\x1b[34m \x1b[0m" in top_no_markup
    assert top_no_markup == top_ref


_OSC8_RE = re.compile(
    r"\x1b\]8;id=([^;]+);([^\x1b]+)\x1b\\(.*?)\x1b\]8;;\x1b\\",
    re.DOTALL,
)
_HTML_A_RE = re.compile(r'<a href="([^"]+)">(.*?)</a>', re.DOTALL)


def _make_osc8_console(
    *,
    width: int = 36,
    height: int = 25,
    no_color: bool = False,
    markup: bool = True,
) -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=width,
        height=height,
        record=True,
        no_color=no_color,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=markup,
        highlight=False,
        _environ={},
    )
    return console, buf


def _raw_panel_segments(
    panel: Panel, console: Console, options: ConsoleOptions | None = None
) -> list[Segment]:
    items = list(panel.__rich_console__(console, options or console.options))
    segments: list[Segment] = []
    for item in items:
        assert isinstance(item, Segment)
        segments.append(item)
    return segments


def _render_panel_osc8(
    panel: Panel,
    *,
    width: int = 36,
    height: int = 25,
    no_color: bool = False,
    crop: bool = True,
    markup: bool = True,
) -> tuple[str, list[tuple[str, str, str]], Console]:
    console, buf = _make_osc8_console(
        width=width, height=height, no_color=no_color, markup=markup
    )
    console.print(panel, crop=crop)
    raw = buf.getvalue()
    return raw, _OSC8_RE.findall(raw), console


@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize("expand", [True, False])
@pytest.mark.parametrize("padding", [(0, 0), (1, 2)])
def test_panel_linked_style_single_osc8_link_id_across_borders_labels_padding_and_body(
    align: AlignMethod,
    expand: bool,
    padding: PaddingDimensions,
) -> None:
    """Panel(..., style='link ...') unifies OSC-8 _link_id across borders, labels, padding, and body."""
    panel = Panel(
        Text.from_markup("内容第一行[b]高亮[/b]\n第二行"),
        title="中文标题",
        title_align=align,
        subtitle="中文副标题",
        subtitle_align=align,
        expand=expand,
        padding=padding,
        style="link https://example.com",
    )
    _, links, console = _render_panel_osc8(panel, width=32)
    assert len(links) >= 3
    assert all(url == "https://example.com" for _, url, _ in links)
    ids = {lid for lid, _, _ in links}
    assert len(ids) == 1 and next(iter(ids)) != ""

    top, _, bottom, _ = Padding.unpack(padding)
    expected_lines = 2 + top + 2 + bottom
    html = console.export_html(inline_styles=True)
    anchors = _HTML_A_RE.findall(html)
    assert all(url == "https://example.com" for url, _ in anchors)
    assert all("\n" not in payload for _, payload in anchors)
    assert len(anchors) >= expected_lines


@pytest.mark.parametrize("no_color", [False, True])
def test_panel_linked_style_fit_cjk_fullwidth_zwj_emoji_and_no_color(
    no_color: bool,
) -> None:
    """Panel.fit with CJK, fullwidth ——/……, and ZWJ emoji shares one _link_id with intact cell widths."""
    panel = Panel.fit(
        Text.from_markup("👨‍👩‍👧‍👦中文——内容……\n👩🏽‍💻[bold]第二行[/bold]"),
        title="🚀 标题——测试……",
        subtitle="👨‍👩‍👧‍👦 副题……完成",
        padding=(1, 2),
        style="red on blue link https://example.com",
    )
    _, links, console = _render_panel_osc8(panel, width=44, no_color=no_color)
    assert len(links) >= 5
    assert all(url == "https://example.com" for _, url, _ in links)
    ids = {lid for lid, _, _ in links}
    assert len(ids) == 1 and next(iter(ids)) != ""

    plain_lines = console.export_text(styles=False).splitlines()
    assert len(plain_lines) == 6
    line_width = cell_len(plain_lines[0])
    assert line_width < 44
    assert [cell_len(line) for line in plain_lines] == [line_width] * 6
    assert "🚀 标题——测试……" in plain_lines[0]
    assert "👨‍👩‍👧‍👦中文——内容……" in plain_lines[2]
    assert "👩🏽‍💻第二行" in plain_lines[3]
    assert "👨‍👩‍👧‍👦 副题……完成" in plain_lines[5]


def test_panel_linked_style_preserves_border_style_and_label_precedence() -> None:
    """border_style color/bgcolor/not-bold and title/subtitle styles win over Panel style while unifying _link_id."""
    panel = Panel(
        Text.from_markup("正文[not bold]细体[/not bold]"),
        title=Text("标题", style="red"),
        subtitle=Text("副题", style="italic"),
        width=24,
        padding=(0, 1),
        style="bold green on blue link https://outer.example",
        border_style="not bold yellow",
    )
    console, _ = _make_osc8_console(width=32)
    segments = _raw_panel_segments(panel, console)

    non_newline = [seg for seg in segments if seg.control is None and seg.text != "\n"]
    link_ids = {seg.style._link_id for seg in non_newline if seg.style is not None}
    assert len(link_ids) == 1 and next(iter(link_ids)) != ""
    assert all(
        seg.style is not None and seg.style._link == "https://outer.example"
        for seg in non_newline
    )

    by_text = {seg.text: seg.style for seg in non_newline}
    border_seg = by_text["╭─"]
    assert border_seg is not None
    assert border_seg == Style.parse(
        "not bold yellow on blue link https://outer.example"
    )
    assert by_text["│"] == border_seg
    assert by_text["─╮"] == border_seg
    assert by_text["╰─"] == border_seg
    assert by_text["─╯"] == border_seg

    title_seg = by_text[" 标题 "]
    assert title_seg == Style.parse("not bold red on blue link https://outer.example")
    subtitle_seg = by_text[" 副题 "]
    assert subtitle_seg == Style.parse(
        "not bold italic yellow on blue link https://outer.example"
    )
    assert by_text["正文"] == Style.parse(
        "bold green on blue link https://outer.example"
    )
    assert by_text["细体"] == Style.parse(
        "not bold green on blue link https://outer.example"
    )


def test_panel_linked_style_preserves_inner_title_subtitle_and_body_links() -> None:
    """Inner links in title, subtitle, and body keep distinct _link_ids for both distinct and same URLs."""
    # 1. Distinct URLs in title, subtitle, and body
    diff_panel = Panel(
        Text.from_markup("外体[link=https://body.example]体[b]链[/b][/link]尾"),
        title="头[link=https://title.example]标[b]题[/b][/link]",
        subtitle="底[link=https://sub.example]副[i]题[/i][/link]",
        width=36,
        style="on blue link https://outer.example",
        border_style="yellow",
    )
    _, diff_links, _ = _render_panel_osc8(diff_panel, width=40)
    outer_ids = {lid for lid, url, _ in diff_links if url == "https://outer.example"}
    title_ids = {lid for lid, url, _ in diff_links if url == "https://title.example"}
    sub_ids = {lid for lid, url, _ in diff_links if url == "https://sub.example"}
    body_ids = {lid for lid, url, _ in diff_links if url == "https://body.example"}
    assert len(outer_ids) == 1
    assert len(title_ids) == 1
    assert len(sub_ids) == 1
    assert len(body_ids) == 1
    assert len(outer_ids | title_ids | sub_ids | body_ids) == 4

    # 2. Identical URL as outer Panel style in title, subtitle, and body
    same_url = "https://same.example"
    same_panel = Panel(
        Text.from_markup(f"外[link={same_url}]体[b]链[/b][/link]尾"),
        title=f"头[link={same_url}]标[b]签[/b][/link]",
        subtitle=f"底[link={same_url}]副[i]注[/i][/link]",
        width=36,
        style=f"link {same_url}",
    )
    console, _ = _make_osc8_console(width=40)
    segs = [
        seg
        for seg in _raw_panel_segments(same_panel, console)
        if seg.control is None and seg.text != "\n"
    ]
    title_inner_ids = {
        seg.style._link_id
        for seg in segs
        if seg.text in ("标", "签") and seg.style is not None
    }
    sub_inner_ids = {
        seg.style._link_id
        for seg in segs
        if seg.text in ("副", "注") and seg.style is not None
    }
    body_inner_ids = {
        seg.style._link_id
        for seg in segs
        if seg.text in ("体", "链") and seg.style is not None
    }
    outer_seg_ids = {
        seg.style._link_id
        for seg in segs
        if seg.text in ("╭─", "─╮", "│", "╰─", "─╯", "外", "尾")
        and seg.style is not None
    }
    assert len(outer_seg_ids) == 1
    assert len(title_inner_ids) == 1
    assert len(sub_inner_ids) == 1
    assert len(body_inner_ids) == 1
    assert len(outer_seg_ids | title_inner_ids | sub_inner_ids | body_inner_ids) == 4


def test_panel_linked_border_style_only_unifies_border_chrome_and_preserves_inner_links() -> (
    None
):
    """border_style='link ...' alone unifies border + label chrome on one _link_id without linking body."""
    panel = Panel(
        Text("主体中文内容"),
        title=Text.from_markup("前[link=https://inner.example]内[b]链[/b][/link]后"),
        subtitle=Text("副标题", style="magenta"),
        width=34,
        padding=(1, 2),
        style="on blue",
        border_style="yellow link https://border.example",
    )
    console, _ = _make_osc8_console(width=40)
    segments = _raw_panel_segments(panel, console)

    border_ids: set[str] = set()
    inner_ids: set[str] = set()
    body_checked = 0
    for seg in segments:
        if seg.control is not None or seg.text == "\n":
            continue
        assert seg.style is not None
        if seg.text in ("内", "链"):
            assert seg.style._link == "https://inner.example"
            assert seg.style == Style.parse(
                "yellow on blue link https://inner.example"
            ) or seg.style == Style.parse(
                "bold yellow on blue link https://inner.example"
            )
            inner_ids.add(seg.style._link_id)
        elif seg.text == "主体中文内容":
            assert seg.style._link is None
            assert seg.style == Style.parse("on blue")
            body_checked += 1
        elif seg.style._link == "https://border.example":
            border_ids.add(seg.style._link_id)
        else:
            # Body padding spaces are unlinked with panel style
            assert seg.text.strip() == ""
            assert seg.style._link is None
            assert seg.style == Style.parse("on blue")

    assert body_checked == 1
    assert len(border_ids) == 1 and next(iter(border_ids)) != ""
    assert len(inner_ids) == 1 and inner_ids != border_ids

    # Check magenta subtitle inherited border_link_id and magenta on blue style
    sub_segs = [seg for seg in segments if seg.text == " 副标题 "]
    assert len(sub_segs) == 1
    assert sub_segs[0].style == Style.parse(
        "magenta on blue link https://border.example"
    )
    assert sub_segs[0].style is not None
    assert sub_segs[0].style._link_id in border_ids

    # Also verify same-URL inner link inside linked border_style stays distinct
    same_url = "https://border.example"
    same_border_panel = Panel(
        "内容",
        title=f"前[link={same_url}]内[/link]后",
        width=28,
        border_style=f"yellow link {same_url}",
    )
    same_segs = _raw_panel_segments(same_border_panel, console)
    same_inner = [seg for seg in same_segs if seg.text == "内"]
    same_chrome = [
        seg for seg in same_segs if seg.text in ("╭─", "─╮", "│", "╰─", "─╯")
    ]
    assert len(same_inner) == 1 and same_inner[0].style is not None
    chrome_ids = {seg.style._link_id for seg in same_chrome if seg.style is not None}
    assert len(chrome_ids) == 1
    assert same_inner[0].style._link_id not in chrome_ids


def test_panel_linked_style_and_linked_border_style_both_unified_separately() -> None:
    """When both style and border_style carry links, border chrome and body+padding each unify on one fresh _link_id."""
    panel = Panel(
        Text.from_markup("正文[link=https://body-inner.example]体链[/link]尾"),
        title="头[link=https://title-inner.example]标链[/link]",
        subtitle="中文副标题",
        width=36,
        height=6,
        padding=(1, 2),
        style="bold green on blue link https://panel.example",
        border_style="not bold yellow link https://border.example",
    )
    _, links, console = _render_panel_osc8(panel, width=40, crop=False)
    assert all("\n" not in payload for _, _, payload in links)

    border_ids = {lid for lid, url, _ in links if url == "https://border.example"}
    panel_ids = {lid for lid, url, _ in links if url == "https://panel.example"}
    title_inner_ids = {
        lid for lid, url, _ in links if url == "https://title-inner.example"
    }
    body_inner_ids = {
        lid for lid, url, _ in links if url == "https://body-inner.example"
    }
    assert len(border_ids) == 1
    assert len(panel_ids) == 1
    assert len(title_inner_ids) == 1
    assert len(body_inner_ids) == 1
    assert len(border_ids | panel_ids | title_inner_ids | body_inner_ids) == 4

    # Verify visual style precedence on raw segments (border is not bold yellow on blue; body is bold green on blue)
    raw_segs = _raw_panel_segments(panel, console)
    by_text = {
        seg.text: seg.style
        for seg in raw_segs
        if seg.control is None and seg.text != "\n"
    }
    assert by_text["╭─"] == Style.parse(
        "not bold yellow on blue link https://border.example"
    )
    assert by_text[" 中文副标题 "] == Style.parse(
        "not bold yellow on blue link https://border.example"
    )
    assert by_text["正文"] == Style.parse(
        "bold green on blue link https://panel.example"
    )

    # Identical URL on both style and border_style yields 2 distinct unified IDs (border vs body)
    same_url = "https://same.example"
    same_panel = Panel(
        "内容",
        title="标题",
        subtitle="副题",
        padding=(1, 1),
        width=20,
        style=f"link {same_url}",
        border_style=f"yellow link {same_url}",
    )
    _, same_links, _ = _render_panel_osc8(same_panel, width=24)
    assert all(url == same_url for _, url, _ in same_links)
    assert len({lid for lid, _, _ in same_links}) == 2


def test_panel_linked_reused_style_and_panel_mint_fresh_ids_without_mutation() -> None:
    """Reusing Style(link=...) or Panel across renders mints distinct fresh _link_ids and never mutates Style."""
    shared_style = Style(bgcolor="blue", link="https://panel.example")
    shared_border = Style(color="yellow", link="https://border.example")
    orig_style_id = shared_style._link_id
    orig_border_id = shared_border._link_id

    # Case B: reused panel style
    panel_b = Panel("中文", title="标题", subtitle="副题", width=22, style=shared_style)
    _, b1_links, _ = _render_panel_osc8(panel_b, width=26)
    _, b2_links, _ = _render_panel_osc8(panel_b, width=26)
    b1_ids = {lid for lid, _, _ in b1_links}
    b2_ids = {lid for lid, _, _ in b2_links}
    assert len(b1_ids) == 1 and len(b2_ids) == 1
    assert b1_ids != b2_ids
    assert orig_style_id not in (b1_ids | b2_ids)
    assert shared_style._link_id == orig_style_id

    # Case C1: reused border style
    panel_c1 = Panel(
        "中文", title="标题", subtitle="副题", width=22, border_style=shared_border
    )
    _, c1a_links, _ = _render_panel_osc8(panel_c1, width=26)
    _, c1b_links, _ = _render_panel_osc8(panel_c1, width=26)
    c1a_ids = {lid for lid, _, _ in c1a_links}
    c1b_ids = {lid for lid, _, _ in c1b_links}
    assert len(c1a_ids) == 1 and len(c1b_ids) == 1
    assert c1a_ids != c1b_ids
    assert orig_border_id not in (c1a_ids | c1b_ids)
    assert shared_border._link_id == orig_border_id

    # Case C2: both reused
    panel_c2 = Panel(
        "中文",
        title="标题",
        subtitle="副题",
        width=22,
        style=shared_style,
        border_style=shared_border,
    )
    _, c2a_links, _ = _render_panel_osc8(panel_c2, width=26)
    _, c2b_links, _ = _render_panel_osc8(panel_c2, width=26)
    c2a_ids = {lid for lid, _, _ in c2a_links}
    c2b_ids = {lid for lid, _, _ in c2b_links}
    assert len(c2a_ids) == 2 and len(c2b_ids) == 2
    assert c2a_ids.isdisjoint(c2b_ids)
    assert orig_style_id not in (c2a_ids | c2b_ids)
    assert orig_border_id not in (c2a_ids | c2b_ids)
    assert shared_style._link_id == orig_style_id
    assert shared_border._link_id == orig_border_id

    # Console.get_style is called once per style field per render
    class _CountingConsole(Console):
        def __init__(self) -> None:
            super().__init__(
                file=io.StringIO(),
                width=26,
                force_terminal=True,
                color_system="truecolor",
                legacy_windows=False,
                _environ={},
            )
            self.style_calls = 0
            self.border_calls = 0

        def get_style(
            self, name: StyleType, *, default: StyleType | None = None
        ) -> Style:
            if name == "link https://count-panel.example":
                self.style_calls += 1
            elif name == "link https://count-border.example":
                self.border_calls += 1
            return super().get_style(name, default=default)

    counting = _CountingConsole()
    list(
        counting.render(
            Panel(
                "中文",
                title="标题",
                subtitle="副题",
                style="link https://count-panel.example",
                border_style="link https://count-border.example",
            ),
            counting.options,
        )
    )
    assert counting.style_calls == 1
    assert counting.border_calls == 1


@pytest.mark.parametrize(
    "panel_style,border_style,expected_id_count",
    [
        ("on blue link https://panel.example", "none", 1),
        ("on blue", "yellow link https://border.example", 1),
        (
            "on blue link https://panel.example",
            "yellow link https://border.example",
            2,
        ),
    ],
)
def test_panel_linked_newlines_unstyled_height_narrow_and_control_segments(
    panel_style: str,
    border_style: str,
    expected_id_count: int,
) -> None:
    """Linked Panels keep newlines unstyled under crop=False/HTML, handle height/narrow widths, and preserve control segments."""
    # 1. Multiline with height clipping & expansion + crop=False + export_html
    for height, expected_newlines in ((3, 3), (6, 6), (2, 2)):
        panel = Panel(
            "第一行\n第二行\n第三行",
            title="中文标题",
            subtitle="中文副题",
            width=22,
            height=height,
            style=panel_style,
            border_style=border_style,
        )
        console, _ = _make_osc8_console(width=26, height=10)
        raw_segs = _raw_panel_segments(panel, console)
        newlines = [seg for seg in raw_segs if seg.control is None and "\n" in seg.text]
        assert newlines == [Segment("\n", None)] * expected_newlines

        _, links, html_console = _render_panel_osc8(
            panel, width=26, height=10, crop=False
        )
        assert all("\n" not in payload for _, _, payload in links)
        expected_ids = 1 if height == 2 else expected_id_count
        assert len({lid for lid, _, _ in links}) == expected_ids

        html = html_console.export_html(inline_styles=True)
        for _, payload in _HTML_A_RE.findall(html):
            assert "\n" not in payload

    # 2. Narrow widths: width=4 (no title), width=5 (CJK solid fallback), width=6 (CJK unpad)
    for narrow_width in (4, 5, 6):
        narrow = Panel(
            "中",
            box=box.SQUARE,
            title="中文",
            subtitle="副题",
            width=narrow_width,
            padding=0,
            style=panel_style,
            border_style=border_style,
        )
        _, narrow_links, narrow_con = _render_panel_osc8(narrow, width=20, crop=False)
        assert all("\n" not in payload for _, _, payload in narrow_links)
        assert len({lid for lid, _, _ in narrow_links}) == expected_id_count
        narrow_lines = narrow_con.export_text(styles=False).splitlines()
        assert [cell_len(line) for line in narrow_lines] == [narrow_width] * 3

    # 3. Control segments inside body remain unstyled with control payload preserved
    class _WithControl:
        def __rich_console__(
            self, _console: Console, _options: ConsoleOptions
        ) -> RenderResult:
            yield Segment("中文")
            yield Segment("\x07", None, ((ControlType.BELL,),))
            yield Segment("\n", None, ((ControlType.HOME,),))

    ctrl_panel = Panel(
        _WithControl(),
        title="标题",
        width=16,
        style=panel_style,
        border_style=border_style,
    )
    ctrl_console, _ = _make_osc8_console(width=20)
    ctrl_segs = _raw_panel_segments(ctrl_panel, ctrl_console)
    control_only = [seg for seg in ctrl_segs if seg.control is not None]
    assert control_only == [
        Segment("\x07", None, ((ControlType.BELL,),)),
        Segment("\n", None, ((ControlType.HOME,),)),
    ]
    plain_newlines = [
        seg for seg in ctrl_segs if seg.control is None and "\n" in seg.text
    ]
    assert plain_newlines == [Segment("\n", None)] * 3


def test_panel_unlinked_styles_segment_for_segment_identity() -> None:
    """Unlinked Panels emit exact unchanged segments with zero OSC-8 links."""
    console, _ = _make_osc8_console(width=20)
    panel = Panel(
        "Hello",
        box=box.SQUARE,
        title=Text("Hi", style="red"),
        subtitle=Text("Lo", style="magenta bold"),
        width=14,
        style="on blue",
        border_style="yellow",
    )
    segments = _raw_panel_segments(panel, console)
    border = Style.parse("yellow on blue")
    body = Style.parse("on blue")
    expected = [
        Segment("┌─", border),
        Segment("───", border),
        Segment(" Hi ", Style.parse("red on blue")),
        Segment("───", border),
        Segment("─┐", border),
        Segment("\n"),
        Segment("│", border),
        Segment(" ", body),
        Segment("Hello", body),
        Segment("     ", body),
        Segment(" ", body),
        Segment("│", border),
        Segment("\n"),
        Segment("└─", border),
        Segment("───", border),
        Segment(" Lo ", Style.parse("magenta bold on blue")),
        Segment("───", border),
        Segment("─┘", border),
        Segment("\n"),
    ]
    assert segments == expected

    # Null/empty styles emit zero OSC-8 escapes
    null_styles: tuple[StyleType, ...] = ("", "none", Style.null())
    for null_style in null_styles:
        _, links, _ = _render_panel_osc8(
            Panel("中文", title="标题", style=null_style, border_style=null_style),
            width=20,
        )
        assert links == []
