"""Regression tests for fixed-width Panel with long CJK and emoji titles/subtitles."""

from __future__ import annotations

import io

import pytest

from rich import box
from rich.align import AlignMethod
from rich.cells import cell_len
from rich.console import Console, OverflowMethod
from rich.measure import Measurement
from rich.padding import PaddingDimensions
from rich.panel import Panel
from rich.segment import Segment
from rich.style import Style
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
