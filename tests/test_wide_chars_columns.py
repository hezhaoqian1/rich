"""Regression tests for Columns narrow-width, measurement, and layout edge cases."""

from __future__ import annotations

import io

import pytest

from rich import box
from rich.align import Align, AlignMethod
from rich.cells import cell_len
from rich.columns import Columns
from rich.console import Console, RenderableType
from rich.measure import Measurement
from rich.padding import PaddingDimensions
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


def _make_console(width: int, *, markup: bool = False) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=25,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=markup,
        highlight=False,
        _environ={},
    )


def _render_lines(renderable: RenderableType, width: int) -> list[str]:
    console = _make_console(width)
    console.print(renderable)
    return console.export_text(styles=False).splitlines()


def test_columns_width_exceeding_console_does_not_zero_divide() -> None:
    """Explicit column width > console width clamps column_count to 1 and keeps lines <= width."""
    lines = _render_lines(Columns(["a", "b"], width=20), width=15)
    assert len(lines) == 2
    assert [ln.strip() for ln in lines] == ["a", "b"]
    assert all(cell_len(ln) <= 15 for ln in lines)


def test_columns_zero_width_zero_padding_does_not_zero_divide() -> None:
    """width=0 with padding=0 clamps divisor to >= 1 instead of raising ZeroDivisionError."""
    lines = _render_lines(Columns(["a", "b"], width=0, padding=0), width=20)
    assert lines
    assert all(cell_len(ln) <= 20 for ln in lines)


def test_columns_column_first_with_width_exceeding_console() -> None:
    """column_first=True works cleanly when explicit width exceeds console width."""
    lines = _render_lines(Columns(["a", "b"], width=20, column_first=True), width=15)
    assert len(lines) == 2
    assert [ln.strip() for ln in lines] == ["a", "b"]
    assert all(cell_len(ln) <= 15 for ln in lines)


def test_columns_cjk_items_with_width_exceeding_console() -> None:
    """CJK items with explicit width > console width fit within console width cleanly."""
    lines = _render_lines(Columns(["中文标题", "日本語テスト"], width=20), width=10)
    assert len(lines) == 3
    assert all(cell_len(ln) <= 10 for ln in lines)
    assert "中文标题" in lines[0]
    assert "".join(ln.strip() for ln in lines[1:]) == "日本語テスト"


def test_columns_auto_column_narrow_wide_item_never_drops_column_count_to_zero() -> (
    None
):
    """Auto-column layout stays bounded on narrow CJK items and clamps column_count >= 1."""
    lines = _render_lines(
        Columns(["超长中文条目测试", "第二项"], padding=(0, 1)), width=4
    )
    assert lines
    assert all(cell_len(ln) <= 4 for ln in lines)
    joined = "".join(ln.strip() for ln in lines)
    assert "超" in joined
    assert "第" in joined

    # Explicitly exercise len(widths) == 1 with total_width > max_width so column_count
    # clamps to max(1, 1 - 1) == 1 instead of crashing with ZeroDivisionError.
    console = Console(
        file=io.StringIO(),
        width=10,
        height=25,
        legacy_windows=False,
        _environ={},
    )
    rendered = list(
        Columns(["中文", "テスト"]).__rich_console__(
            console, console.options.update_width(-1)
        )
    )
    assert len(rendered) == 1


def test_columns_measure_empty_returns_zero() -> None:
    """Empty Columns measures (0, 0), including when title is set or max_width <= 0."""
    console = _make_console(80)
    assert Measurement.get(console, console.options, Columns([])) == Measurement(0, 0)
    assert Measurement.get(
        console, console.options, Columns([], title="中文标题")
    ) == Measurement(0, 0)
    assert Columns(["中文", "英文"]).__rich_measure__(
        console, console.options.update_width(0)
    ) == Measurement(0, 0)
    assert Columns(["中文", "英文"]).__rich_measure__(
        console, console.options.update_width(-5)
    ) == Measurement(0, 0)


def test_columns_measure_and_panel_fit_tight_wide_chars() -> None:
    """Columns.__rich_measure__ fits CJK, full-width punctuation, and emoji tightly."""
    console = _make_console(80)
    items = ["中文", "全角，标点", "🚀 完成"]
    columns = Columns(items)

    # 4 + 1 + 10 + 1 + 7 == 23
    measurement = Measurement.get(console, console.options, columns)
    assert measurement.maximum == 23
    assert measurement.minimum <= measurement.maximum

    # Panel.fit adds 2 padding + 2 border => outer width 27 (not 80!)
    panel_lines = _render_lines(Panel.fit(columns, box=box.ROUNDED), width=80)
    assert len(panel_lines) == 3
    assert [cell_len(line) for line in panel_lines] == [27, 27, 27]
    assert "中文 全角，标点 🚀 完成" in panel_lines[1]


def test_columns_measure_align_center_and_table_cell_tight() -> None:
    """Align.center(Columns) and Table cells containing Columns measure tightly."""
    console = _make_console(60)
    columns = Columns(["中文", "英文", "🚀"])
    # 4 + 1 + 4 + 1 + 2 == 12
    assert Measurement.get(console, console.options, columns).maximum == 12
    assert (
        Measurement.get(console, console.options, Align.center(columns)).maximum == 12
    )

    # Align.center with expand=True centers the tight 12-cell columns in width 40
    centered = _render_lines(
        Align.center(Columns(["中文", "英文", "🚀"], expand=True)), width=40
    )
    assert len(centered) == 1
    assert cell_len(centered[0]) == 40
    assert centered[0].startswith(" " * 14 + "中文 英文 🚀")

    # Table cell holding Columns fits tightly instead of bloating to console.width
    table = Table(box=box.SQUARE)
    table.add_column("标签")
    table.add_column("内容")
    table.add_row("甲", Columns(["中文", "全角，标点", "🚀 完成"]))
    table_lines = _render_lines(table, width=80)
    widths = {cell_len(line) for line in table_lines}
    assert len(widths) == 1
    table_width = widths.pop()
    assert table_width < 40
    assert any("中文 全角，标点 🚀 完成" in line for line in table_lines)


def test_columns_explicit_width_padding_off_by_one_exact_fit() -> None:
    """Explicit width fits k columns in k*width + (k-1)*width_padding without off-by-one wrap."""
    items = ["中文", "英文", "🚀"]

    # 3 * 10 + 2 * 2 == 34: fits on 1 single row of 3 columns
    exact_lines = _render_lines(Columns(items, width=10, padding=(0, 2)), width=34)
    assert len(exact_lines) == 1
    assert cell_len(exact_lines[0]) == 34
    assert all(item in exact_lines[0] for item in items)

    # 1 cell narrower (33 < 34): wraps cleanly to 2 columns across 2 rows
    wrapped_lines = _render_lines(Columns(items, width=10, padding=(0, 2)), width=33)
    assert len(wrapped_lines) == 2
    assert all(cell_len(line) <= 33 for line in wrapped_lines)
    assert "中文" in wrapped_lines[0] and "英文" in wrapped_lines[0]
    assert "🚀" in wrapped_lines[1]

    # Asymmetric padding (0, 3, 0, 1) and (0, 1, 0, 3) both have width_padding == 3:
    # 3 * 10 + 2 * 3 == 36 fits on 1 row, 35 wraps to 2 rows.
    for pad in [(0, 3, 0, 1), (0, 1, 0, 3)]:
        lines_36 = _render_lines(Columns(items, width=10, padding=pad), width=36)
        assert len(lines_36) == 1
        assert cell_len(lines_36[0]) == 36
        lines_35 = _render_lines(Columns(items, width=10, padding=pad), width=35)
        assert len(lines_35) == 2
        assert all(cell_len(line) <= 35 for line in lines_35)


def test_columns_explicit_width_caps_column_count_to_item_count() -> None:
    """Explicit width caps column_count to len(renderables) with no phantom columns."""
    console = _make_console(80)
    cols = Columns(["中文", "🚀"], width=10, padding=(0, 1))
    # 2 * 10 + 1 == 21 (NOT 7 * 10 + 6 == 76)
    assert Measurement.get(console, console.options, cols) == Measurement(21, 21)

    # Panel.fit outer width == 21 + 2 (padding) + 2 (borders) == 25
    for expand in (False, True):
        panel_lines = _render_lines(
            Panel.fit(
                Columns(["中文", "🚀"], width=10, padding=(0, 1), expand=expand),
                box=box.ROUNDED,
            ),
            width=80,
        )
        assert len(panel_lines) == 3
        assert [cell_len(line) for line in panel_lines] == [25, 25, 25]
        assert "中文" in panel_lines[1] and "🚀" in panel_lines[1]

    # right_to_left=True places "🚀" in col 0 and "中文" in col 1 (no phantom left gaps!)
    rtl_lines = _render_lines(
        Columns(["中文", "🚀"], width=10, padding=(0, 1), right_to_left=True),
        width=80,
    )
    assert len(rtl_lines) == 1
    assert cell_len(rtl_lines[0]) == 21
    assert rtl_lines[0].startswith("🚀")
    assert rtl_lines[0].index("🚀") < rtl_lines[0].index("中文")

    rtl_panel = _render_lines(
        Panel.fit(
            Columns(["中文", "🚀"], width=10, padding=(0, 1), right_to_left=True),
            box=box.SQUARE,
        ),
        width=80,
    )
    assert len(rtl_panel) == 3
    assert [cell_len(line) for line in rtl_panel] == [25, 25, 25]
    assert rtl_panel[1].startswith("│ 🚀")


def test_columns_negative_width_and_non_positive_max_width_guarded() -> None:
    """Negative explicit width and non-positive max_width never crash or miscompute columns."""
    for pad in (0, (0, 2), (0, 10)):
        lines = _render_lines(
            Columns(["中文", "英文"], width=-5, padding=pad), width=20
        )
        assert lines
        assert all(cell_len(line) <= 20 for line in lines)

    console = _make_console(20)
    rendered = list(
        Columns(["中文", "英文"], width=10, padding=(0, 2)).__rich_console__(
            console, console.options.update_width(0)
        )
    )
    assert len(rendered) == 1
    rendered_neg = list(
        Columns(["中文", "英文"], width=-5, padding=(0, 10)).__rich_console__(
            console, console.options.update_width(-3)
        )
    )
    assert len(rendered_neg) == 1


def test_columns_equal_true_width_none_measurement_idempotent_in_containers() -> None:
    """equal=True + width=None stays consistent across Panel.fit, Align.center, and Table."""
    console = _make_console(80)
    items = ["中文", "英文", "🚀"]

    for pad in ((0, 1), (0, 3)):
        cols = Columns(items, padding=pad, equal=True)
        m = Measurement.get(console, console.options, cols)
        # Re-measuring at m.maximum must be idempotent (no column-count collapse).
        assert (
            Measurement.get(console, console.options.update_width(m.maximum), cols) == m
        )

        # Panel.fit keeps all 3 columns on 1 single row (no unexpected wrap to 2 rows!).
        for expand in (False, True):
            panel_lines = _render_lines(
                Panel.fit(
                    Columns(items, padding=pad, equal=True, expand=expand),
                    box=box.ROUNDED,
                ),
                width=80,
            )
            assert len(panel_lines) == 3
            assert len({cell_len(line) for line in panel_lines}) == 1
            assert all(item in panel_lines[1] for item in items)

        # Align.center keeps all 3 columns on 1 row.
        aligned = _render_lines(Align.center(cols), width=40)
        assert len(aligned) == 1
        assert cell_len(aligned[0]) == 40
        assert all(item in aligned[0] for item in items)

    # Unequal CJK widths with equal=True stay on 1 row when wide and reflow cleanly when narrow.
    cols_unequal = Columns(["a", "中文测试"], padding=(0, 2), equal=True)
    m_wide = Measurement.get(console, console.options, cols_unequal)
    assert m_wide.maximum == 18  # 2 * 8 + 2
    assert (
        Measurement.get(
            console, console.options.update_width(m_wide.maximum), cols_unequal
        )
        == m_wide
    )
    panel_wide = _render_lines(Panel.fit(cols_unequal, box=box.SQUARE), width=80)
    assert len(panel_wide) == 3
    assert [cell_len(line) for line in panel_wide] == [22, 22, 22]

    # Narrow width=12 cannot fit 2*8+2=18 => collapses cleanly to 1 column (width 8).
    m_narrow = Measurement.get(console, console.options.update_width(12), cols_unequal)
    assert m_narrow.maximum == 8
    panel_narrow = _render_lines(Panel.fit(cols_unequal, box=box.SQUARE), width=16)
    assert len(panel_narrow) == 4
    assert [cell_len(line) for line in panel_narrow] == [12, 12, 12, 12]


@pytest.mark.parametrize("column_first", [False, True])
@pytest.mark.parametrize("right_to_left", [False, True])
@pytest.mark.parametrize("align", [None, "center"])
def test_columns_wide_emoji_zwj_keycap_vs16_options_in_panel_and_table(
    column_first: bool,
    right_to_left: bool,
    align: AlignMethod | None,
) -> None:
    """CJK, full-width punctuation, and ZWJ/keycap/VS16 emoji render tightly with all options."""
    items = ["中文，标点！", "🚀", "👨‍👩‍👧‍👦", "1️⃣", "☀️"]
    cols = Columns(
        items,
        padding=(0, 1),
        column_first=column_first,
        right_to_left=right_to_left,
        align=align,
        title="中文标题",
    )

    # Panel.fit at generous width fits tightly with rectangular borders and 0 truncation.
    panel_lines = _render_lines(Panel.fit(cols, box=box.ROUNDED), width=80)
    panel_widths = {cell_len(line) for line in panel_lines}
    assert len(panel_widths) == 1
    assert panel_widths.pop() < 40
    joined = "\n".join(panel_lines)
    assert "中文标题" in joined
    for item in items:
        assert item in joined

    # Table cell holding Columns renders with rectangular borders and tight fit.
    table = Table(box=box.ROUNDED)
    table.add_column("键")
    table.add_column("值")
    table.add_row("测试", cols)
    table_lines = _render_lines(table, width=80)
    table_widths = {cell_len(line) for line in table_lines}
    assert len(table_widths) == 1
    assert table_widths.pop() < 50
    joined_table = "\n".join(table_lines)
    for item in items:
        assert item in joined_table


def test_columns_long_title_in_panel_fit_wraps_without_overflow() -> None:
    """A long CJK title wraps inside the measured column width without breaking Panel borders."""
    cols = Columns(["中文", "英文"], title="这是一个非常长的中文标题用于测试折行")
    console = _make_console(80)
    # 4 + 1 + 4 == 9 (title wraps to table_width, matching Table.__rich_measure__)
    assert Measurement.get(console, console.options, cols).maximum == 9

    panel_lines = _render_lines(Panel.fit(cols, box=box.ROUNDED), width=80)
    widths = {cell_len(line) for line in panel_lines}
    assert widths == {13}  # 9 + 2 padding + 2 border
    assert any("中文 英文" in line for line in panel_lines)


@pytest.mark.parametrize("width", range(1, 13))
def test_columns_narrow_widths_in_panel_and_table_never_overflow(width: int) -> None:
    """Narrow console widths 1..12 stay strictly bounded with wide CJK and emoji items."""
    items = ["中文，测试", "🚀", "👨‍👩‍👧‍👦", "1️⃣"]
    cols = Columns(items, padding=(0, 1))
    direct_lines = _render_lines(cols, width=width)
    assert direct_lines
    assert all(cell_len(line) <= width for line in direct_lines)

    cols_fixed = Columns(items, width=6, padding=(0, 1))
    fixed_lines = _render_lines(cols_fixed, width=width)
    assert fixed_lines
    assert all(cell_len(line) <= width for line in fixed_lines)

    if width >= 5:
        panel_lines = _render_lines(Panel.fit(cols, box=box.SQUARE), width=width)
        assert panel_lines
        assert all(cell_len(line) <= width for line in panel_lines)
        assert len({cell_len(line) for line in panel_lines}) == 1

    if width >= 7:
        table = Table(box=box.SQUARE)
        table.add_column("A")
        table.add_column("B")
        table.add_row("甲", cols)
        table_lines = _render_lines(table, width=width)
        assert table_lines
        assert all(cell_len(line) <= width for line in table_lines)
        assert len({cell_len(line) for line in table_lines}) == 1


@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize("equal", [False, True])
@pytest.mark.parametrize("expand", [False, True])
@pytest.mark.parametrize("padding", [(0, 3, 0, 1), (0, 1, 0, 3)])
@pytest.mark.parametrize("col_width", [None, 16])
def test_columns_mixed_cjk_fullwidth_punctuation_and_emoji_alignment_matrix(
    align: AlignMethod,
    equal: bool,
    expand: bool,
    padding: PaddingDimensions,
    col_width: int | None,
) -> None:
    """Mixed CJK, English, full-width punctuation, and extended emoji align cleanly."""
    items = [
        "中文，A。",
        "（测试）【标点】",
        "《标题》！？；：",
        "👍🏽🇨🇳",
        "👨‍👩‍👧‍👦1️⃣☀️",
    ]
    cols = Columns(
        items,
        padding=padding,
        width=col_width,
        equal=equal,
        expand=expand,
        align=align,
    )
    console = _make_console(80)
    m = Measurement.get(console, console.options, cols)
    assert 0 < m.minimum <= m.maximum <= 80
    assert Measurement.get(console, console.options.update_width(m.maximum), cols) == m

    # Render directly at console width 40 (forces multi-row layout) and check alignment.
    lines = _render_lines(cols, width=40)
    assert len(lines) >= 2
    assert all(cell_len(line) <= 40 for line in lines)
    joined = "\n".join(lines)
    for item in items:
        assert item in joined

    # Panel.fit stays rectangular and matches measured width.
    panel_lines = _render_lines(Panel.fit(cols, box=box.ROUNDED), width=80)
    panel_widths = {cell_len(line) for line in panel_lines}
    assert len(panel_widths) == 1
    assert panel_widths.pop() <= 80
    panel_joined = "\n".join(panel_lines)
    for item in items:
        assert item in panel_joined


def test_columns_multi_row_cell_alignment_columns_match_exactly() -> None:
    """Right- and center-aligned wide items across rows line up on exact cell boundaries."""
    items = ["🚀", "👍🏽", "中文，测试！", "🇨🇳"]
    # 2 columns of explicit width 12 with padding=(0, 2) => total width 26
    right_lines = _render_lines(
        Columns(items, width=12, padding=(0, 2), align="right"), width=26
    )
    assert len(right_lines) == 2
    assert [cell_len(line) for line in right_lines] == [26, 26]
    # Row 0: "          🚀  " (10 spaces + 2-cell rocket + 2 pad = 14) + "          👍🏽" (12)
    assert right_lines[0] == (" " * 10) + "🚀" + (" " * 2) + (" " * 10) + "👍🏽"
    # Row 1: "中文，测试！  " (12 + 2 pad = 14) + "          🇨🇳" (12)
    assert right_lines[1] == "中文，测试！" + (" " * 2) + (" " * 10) + "🇨🇳"

    center_lines = _render_lines(
        Columns(["🚀", "中文，测试！"], width=12, padding=(0, 2), align="center"),
        width=26,
    )
    assert len(center_lines) == 1
    assert cell_len(center_lines[0]) == 26
    assert center_lines[0] == (" " * 5) + "🚀" + (" " * 5) + (" " * 2) + "中文，测试！"


def test_columns_complex_renderables_panel_markup_links_empty_and_multiline() -> None:
    """Columns handles Panel, markup/link Text, empty strings, and multi-line wide text."""
    console = _make_console(80)

    # Nested Panel.fit items measure tightly and render with rectangular borders.
    panel_cols = Columns(
        [
            Panel.fit("中文，内容", box=box.ROUNDED),
            Panel.fit("🚀 完成", box=box.ROUNDED),
        ],
        padding=(0, 1),
    )
    # Left panel: 10 + 4 = 14, pad: 1, right panel: 7 + 4 = 11 => 26
    m_panels = Measurement.get(console, console.options, panel_cols)
    assert m_panels == Measurement(26, 26)
    outer_lines = _render_lines(Panel.fit(panel_cols, box=box.SQUARE), width=80)
    assert [cell_len(line) for line in outer_lines] == [30] * len(outer_lines)
    outer_joined = "\n".join(outer_lines)
    assert "中文，内容" in outer_joined
    assert "🚀 完成" in outer_joined

    # Markup and OSC-8 links measure by visible cell width, not markup tag length.
    markup_console = _make_console(80, markup=True)
    link_cols = Columns(
        [
            "[bold][link=https://example.com]中文链接[/link][/bold]",
            Text.from_markup("[green]英文，测试！[/green]"),
        ],
        padding=(0, 1),
    )
    # 8 + 1 + 12 == 21
    m_links = Measurement.get(markup_console, markup_console.options, link_cols)
    assert m_links.maximum == 21
    assert (
        Measurement.get(
            markup_console,
            markup_console.options.update_width(m_links.maximum),
            link_cols,
        )
        == m_links
    )

    # Empty strings render and measure with Table's 1-cell column floor (never under-reported).
    for empty_cols in (
        Columns(["", ""], padding=0),
        Columns(["", ""], padding=(0, 1)),
        Columns(["", ""], padding=(0, 1), equal=True),
    ):
        m_empty = Measurement.get(console, console.options, empty_cols)
        assert m_empty == Measurement(2, 2)
        assert (
            Measurement.get(
                console, console.options.update_width(m_empty.maximum), empty_cols
            )
            == m_empty
        )
        empty_lines = _render_lines(empty_cols, width=20)
        assert empty_lines
        assert all(cell_len(line) <= m_empty.maximum for line in empty_lines)

    # Multi-line CJK/emoji items measure by widest line and fit cleanly inside Panel.fit.
    multiline_cols = Columns(["中文\n第二行测试", "🚀\n完成！"])
    # 10 + 1 + 6 == 17
    m_multi = Measurement.get(console, console.options, multiline_cols)
    assert m_multi.maximum == 17
    multi_panel = _render_lines(Panel.fit(multiline_cols, box=box.ROUNDED), width=80)
    assert len(multi_panel) == 4
    assert [cell_len(line) for line in multi_panel] == [21, 21, 21, 21]
    assert "中文       🚀    " in multi_panel[1]
    assert "第二行测试 完成！" in multi_panel[2]

    # Multi-line block right-alignment in wider explicit columns shifts the whole block right.
    multiline_right = _render_lines(
        Columns(
            ["中文\n第二行测试", "🚀\n完成！"], width=12, padding=(0, 2), align="right"
        ),
        width=26,
    )
    assert len(multiline_right) == 2
    assert [cell_len(line) for line in multiline_right] == [26, 26]
    assert multiline_right[0] == "  中文        " + "      🚀    "
    assert multiline_right[1] == "  第二行测试  " + "      完成！"


def test_columns_negative_explicit_width_measurement_non_negative() -> None:
    """Negative explicit width always produces normalized non-negative measurements."""
    console = _make_console(40)
    for pad in (0, (0, 2), (0, 10)):
        cols = Columns(["中文", "英文"], width=-5, padding=pad)
        m = Measurement.get(console, console.options, cols)
        assert 0 <= m.minimum <= m.maximum <= 40


def test_columns_live_unicode_version_switching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Columns measurement and layout track live UNICODE_VERSION changes accurately."""
    console = _make_console(80)
    cols = Columns(["中文", "🚀", "🫧"], padding=(0, 1))
    cols_equal = Columns(["中文", "🚀", "🫧"], padding=(0, 1), equal=True)

    # 4.1.0: "中文"(4) + 1 + "🚀"(1) + 1 + "🫧"(1) == 8; Panel.fit == 12
    monkeypatch.setenv("UNICODE_VERSION", "4.1.0")
    assert Measurement.get(console, console.options, cols).maximum == 8
    assert Measurement.get(console, console.options, cols_equal).maximum == 14
    panel_410 = _render_lines(Panel.fit(cols, box=box.ROUNDED), width=80)
    assert [cell_len(line) for line in panel_410] == [12, 12, 12]

    # 9.0.0: "中文"(4) + 1 + "🚀"(2) + 1 + "🫧"(1) == 9; Panel.fit == 13
    monkeypatch.setenv("UNICODE_VERSION", "9.0.0")
    assert Measurement.get(console, console.options, cols).maximum == 9
    panel_900 = _render_lines(Panel.fit(cols, box=box.ROUNDED), width=80)
    assert [cell_len(line) for line in panel_900] == [13, 13, 13]

    # 17.0.0: "中文"(4) + 1 + "🚀"(2) + 1 + "🫧"(2) == 10; Panel.fit == 14
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    assert Measurement.get(console, console.options, cols).maximum == 10
    panel_170 = _render_lines(Panel.fit(cols, box=box.ROUNDED), width=80)
    assert [cell_len(line) for line in panel_170] == [14, 14, 14]

    # Flipping back to 4.1.0 immediately shrinks back without stale cache.
    monkeypatch.setenv("UNICODE_VERSION", "4.1.0")
    assert Measurement.get(console, console.options, cols).maximum == 8
    panel_back = _render_lines(Panel.fit(cols, box=box.ROUNDED), width=80)
    assert [cell_len(line) for line in panel_back] == [12, 12, 12]


@pytest.mark.parametrize(
    ("items", "padding", "expected_items", "expected_max"),
    [
        (["hello", ""], (0, 1), ["hello"], 7),
        (["中文", ""], (0, 1), ["中文"], 6),
        (["中文", "\u200b"], (0, 1), ["中文"], 6),
        (["中文", "英文", "🚀", ""], (0, 1), ["中文", "英文", "🚀"], 14),
        (["", "中文", ""], 0, ["中文"], 6),
        (["hello", ""], (0, 2), ["hello"], 8),
        (["hello", ""], (0, 3, 0, 1), ["hello"], 9),
        (["hello", ""], (0, 1, 0, 3), ["hello"], 8),
        (["", "hello"], (0, 0, 0, 2), ["hello"], 8),
    ],
)
def test_columns_zero_width_column_floor_prevents_sibling_truncation(
    items: list[str],
    padding: PaddingDimensions,
    expected_items: list[str],
    expected_max: int,
) -> None:
    """Zero-width columns respect Table's 1-cell floor so siblings are never truncated."""
    console = _make_console(80)
    cols = Columns(items, padding=padding)

    m = Measurement.get(console, console.options, cols)
    assert m == Measurement(expected_max, expected_max)
    assert Measurement.get(console, console.options.update_width(m.maximum), cols) == m

    direct_lines = _render_lines(cols, width=m.maximum)
    assert direct_lines
    assert all(cell_len(line) <= m.maximum for line in direct_lines)
    direct_joined = "\n".join(direct_lines)
    assert "…" not in direct_joined
    for expected in expected_items:
        assert expected in direct_joined

    panel_lines = _render_lines(Panel.fit(cols, box=box.SQUARE), width=80)
    assert len(panel_lines) == 3
    assert [cell_len(line) for line in panel_lines] == [expected_max + 4] * 3
    assert "…" not in panel_lines[1]
    for expected in expected_items:
        assert expected in panel_lines[1]


def test_columns_zero_width_column_floor_in_table_align_and_width_zero() -> None:
    """Zero-width columns render cleanly in Table cells, Align.center, and width=0."""
    console = _make_console(80)

    # Table cell and Align.center never truncate "hello" to "hel…".
    cols = Columns(["hello", ""])
    table = Table(box=box.SQUARE)
    table.add_column("A")
    table.add_row(cols)
    table_lines = _render_lines(table, width=80)
    table_joined = "\n".join(table_lines)
    assert "hello" in table_joined
    assert "…" not in table_joined
    assert len({cell_len(line) for line in table_lines}) == 1

    aligned = _render_lines(Align.center(cols), width=40)
    assert len(aligned) == 1
    assert cell_len(aligned[0]) == 40
    assert "hello" in aligned[0]
    assert "…" not in aligned[0]

    # Explicit width=0 with padding=0 measures 2 (1 cell per col) and does not collapse Panel.fit.
    zero_cols = Columns(["hello", "world"], width=0, padding=0)
    m_zero = Measurement.get(console, console.options.update_width(20), zero_cols)
    assert m_zero == Measurement(2, 2)
    assert (
        Measurement.get(
            console, console.options.update_width(m_zero.maximum), zero_cols
        )
        == m_zero
    )
    panel_zero = _render_lines(Panel.fit(zero_cols, box=box.SQUARE), width=20)
    assert len(panel_zero) == 3
    assert [cell_len(line) for line in panel_zero] == [6, 6, 6]

    # Explicit width=0 with padding=(0, 2) takes 2 + 1 = 3 for 2 cols, 2 + 2 + 1 = 5 for 3 cols.
    zero_pad2 = Columns(["a", "b", "c"], width=0, padding=(0, 2))
    m_pad2_w4 = Measurement.get(console, console.options.update_width(4), zero_pad2)
    assert m_pad2_w4 == Measurement(3, 3)
    lines_pad2_w4 = _render_lines(zero_pad2, width=4)
    assert len(lines_pad2_w4) == 2
    assert all(cell_len(line) <= 3 for line in lines_pad2_w4)


def test_columns_auto_layout_zero_width_floor_wraps_instead_of_truncating() -> None:
    """Auto-column layout accounts for Table's 1-cell floor on empty columns and wraps cleanly."""
    # At width=10, 3 cols need (4+1)+(4+1)+max(1,0+0) = 11 > 10, so wrap to 2 cols (width 9).
    cols = Columns(["中文", "英文", "", "测试"], padding=(0, 1))
    console = _make_console(10)
    m = Measurement.get(console, console.options, cols)
    assert m == Measurement(9, 9)
    assert Measurement.get(console, console.options.update_width(m.maximum), cols) == m

    lines = _render_lines(cols, width=10)
    assert len(lines) == 2
    assert all(cell_len(line) <= 10 for line in lines)
    joined = "\n".join(lines)
    assert "…" not in joined
    assert "中文" in lines[0] and "英文" in lines[0]
    assert "测试" in lines[1]

    # right_to_left=True reverses which column sits on the zero-padded right edge.
    rtl_cols = Columns(["", "中文"], padding=(0, 1), right_to_left=True)
    # Reversed row is ["中文", ""]: col 0 gets 4+1=5, col 1 gets max(1, 0+0)=1 => total 6.
    m_rtl = Measurement.get(console, console.options, rtl_cols)
    assert m_rtl == Measurement(6, 6)
    assert (
        Measurement.get(console, console.options.update_width(m_rtl.maximum), rtl_cols)
        == m_rtl
    )
    rtl_panel = _render_lines(Panel.fit(rtl_cols, box=box.SQUARE), width=40)
    assert len(rtl_panel) == 3
    assert [cell_len(line) for line in rtl_panel] == [10, 10, 10]
    assert "中文" in rtl_panel[1]
    assert "…" not in rtl_panel[1]


def test_columns_column_first_idempotent_and_preserves_multi_column_in_containers() -> (
    None
):
    """column_first=True decrements column_count by 1, preserving multi-column layout and idempotency."""
    console = _make_console(80)

    # ASCII reproducer: at inner width 10 (Panel.fit @ 14), 3 cols need 12 > 10, 2 cols need 7 <= 10.
    cols_ascii = Columns(["aaaa", "bbbb", "cc"], column_first=True)
    m_ascii = Measurement.get(console, console.options.update_width(10), cols_ascii)
    assert m_ascii == Measurement(7, 7)
    assert (
        Measurement.get(
            console, console.options.update_width(m_ascii.maximum), cols_ascii
        )
        == m_ascii
    )

    panel_ascii = _render_lines(Panel.fit(cols_ascii, box=box.SQUARE), width=14)
    assert len(panel_ascii) == 4  # top border + 2 body rows (2 cols) + bottom border
    assert [cell_len(line) for line in panel_ascii] == [11, 11, 11, 11]
    assert "aaaa" in panel_ascii[1] and "cc" in panel_ascii[1]
    assert "bbbb" in panel_ascii[2]

    # Align.center at width=10 keeps 2 columns across 2 rows (does not collapse to 3 rows).
    aligned_ascii = _render_lines(Align.center(cols_ascii), width=10)
    assert len(aligned_ascii) == 2
    assert [cell_len(line) for line in aligned_ascii] == [10, 10]
    assert "aaaa" in aligned_ascii[0] and "cc" in aligned_ascii[0]
    assert "bbbb" in aligned_ascii[1]

    # CJK + emoji reproducer: Panel.fit @ width=14 keeps 2 columns across 2 rows.
    cols_cjk = Columns(["中文", "英文", "🚀"], column_first=True)
    m_cjk = Measurement.get(console, console.options.update_width(10), cols_cjk)
    assert m_cjk == Measurement(7, 7)
    assert (
        Measurement.get(console, console.options.update_width(m_cjk.maximum), cols_cjk)
        == m_cjk
    )

    panel_cjk = _render_lines(Panel.fit(cols_cjk, box=box.SQUARE), width=14)
    assert len(panel_cjk) == 4
    assert [cell_len(line) for line in panel_cjk] == [11, 11, 11, 11]
    assert "中文" in panel_cjk[1] and "🚀" in panel_cjk[1]
    assert "英文" in panel_cjk[2]

    # column_first=True combined with empty string respects both 1-cell floor and idempotency.
    cols_cf_empty = Columns(["中文", "英文", ""], column_first=True)
    m_cf_empty = Measurement.get(
        console, console.options.update_width(10), cols_cf_empty
    )
    assert m_cf_empty == Measurement(6, 6)
    assert (
        Measurement.get(
            console, console.options.update_width(m_cf_empty.maximum), cols_cf_empty
        )
        == m_cf_empty
    )
    panel_cf_empty = _render_lines(Panel.fit(cols_cf_empty, box=box.SQUARE), width=14)
    assert len(panel_cf_empty) == 4
    assert [cell_len(line) for line in panel_cf_empty] == [10, 10, 10, 10]
    assert "中文" in panel_cf_empty[1] and "英文" in panel_cf_empty[2]
    assert "…" not in "\n".join(panel_cf_empty)


@pytest.mark.parametrize(
    (
        "items",
        "padding",
        "column_first",
        "right_to_left",
        "width",
        "expected",
    ),
    [
        (["a", ""], 0, False, False, 40, Measurement(2, 2)),
        (["a", "", ""], 0, False, False, 40, Measurement(3, 3)),
        (["hello", ""], (0, 1), False, False, 40, Measurement(7, 11)),
        (["中文", "\u200b"], 0, False, False, 40, Measurement(5, 8)),
        (["", "中文"], (0, 1), False, True, 40, Measurement(6, 9)),
        (["中文", ""], (0, 1), False, True, 40, Measurement(5, 9)),
        (["中文", "英文", ""], (0, 1), True, False, 12, Measurement(6, 9)),
        (["中文", "", "英文"], (0, 1), True, False, 12, Measurement(9, 9)),
        (["", "", "a"], (0, 1), True, True, 4, Measurement(3, 3)),
        (["a", "", "c", ""], 0, False, False, 2, Measurement(2, 2)),
        (["", "hello"], (0, 0, 0, 2), False, False, 40, Measurement(8, 12)),
        (["a b", ""], 0, False, False, 40, Measurement(2, 6)),
    ],
)
def test_columns_equal_true_zero_width_column_floor_measurement(
    items: list[str],
    padding: PaddingDimensions,
    column_first: bool,
    right_to_left: bool,
    width: int,
    expected: Measurement,
) -> None:
    """equal=True counts Table's 1-cell floor for actual zero-width columns when equal_width > 0."""
    console = _make_console(80)
    for expand in (False, True):
        cols = Columns(
            items,
            padding=padding,
            equal=True,
            expand=expand,
            column_first=column_first,
            right_to_left=right_to_left,
        )
        m = Measurement.get(console, console.options.update_width(width), cols)
        assert m == expected
        assert (
            Measurement.get(console, console.options.update_width(m.maximum), cols) == m
        )

    cols_default = Columns(
        items,
        padding=padding,
        equal=True,
        column_first=column_first,
        right_to_left=right_to_left,
    )
    direct_lines = _render_lines(cols_default, width=width)
    assert direct_lines
    assert all(cell_len(line) <= expected.maximum for line in direct_lines)
    assert "…" not in "\n".join(direct_lines)


def test_columns_equal_true_zero_width_column_with_align_and_panel_fit() -> None:
    """equal=True with empty items, align, and Panel.fit preserves 1-cell floor and 1-row layout."""
    console = _make_console(40)
    cols_align = Columns(["a", ""], equal=True, padding=0, align="center")
    assert Measurement.get(console, console.options, cols_align) == Measurement(2, 2)

    cols_cjk = Columns(["中文", ""], equal=True, padding=(0, 1), align="right")
    assert Measurement.get(console, console.options, cols_cjk) == Measurement(6, 9)

    panel_lines = _render_lines(Panel.fit(cols_cjk, box=box.SQUARE), width=40)
    assert len(panel_lines) == 3
    assert [cell_len(line) for line in panel_lines] == [13, 13, 13]
    assert "中文" in panel_lines[1]
    assert "…" not in panel_lines[1]
