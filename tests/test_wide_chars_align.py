"""Regression tests for Align width measurement, constrained rendering, and pad=False."""

from __future__ import annotations

import io

import pytest

from rich import box
from rich.align import Align, AlignMethod
from rich.cells import cell_len
from rich.columns import Columns
from rich.console import Console, RenderableType
from rich.measure import Measurement
from rich.panel import Panel
from rich.pretty import Pretty
from rich.segment import Segment
from rich.style import Style
from rich.table import Table

DANGLING_PREFIXES = (
    "\ufe0f",
    "\u0301",
    "\u0327",
    "\u200d",
    "\u20e3",
    "\U0001f3fb",
    "\U0001f3fc",
    "\U0001f3fd",
    "\U0001f3fe",
    "\U0001f3ff",
)


def _make_local_square_box() -> box.Box:
    """Construct an isolated square Box without referencing global box constants."""
    return box.Box(
        "┌─┬┐\n" "│ ││\n" "├─┼┤\n" "│ ││\n" "├─┼┤\n" "├─┼┤\n" "│ ││\n" "└─┴┘\n"
    )


def _make_console(width: int, height: int = 25) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=height,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )


def _render_lines(renderable: RenderableType, width: int) -> list[str]:
    console = _make_console(width)
    console.print(renderable)
    return console.export_text(styles=False).splitlines()


def _assert_no_dangling_marks(lines: list[str]) -> None:
    for line in lines:
        assert not line.startswith(DANGLING_PREFIXES), f"Dangling mark: {line!r}"
        inner = line.lstrip(" │┃")
        assert not inner.startswith(DANGLING_PREFIXES), f"Dangling mark: {line!r}"


@pytest.mark.parametrize("align", ["left", "center", "right"])
def test_align_measure_respects_width_in_panel_fit_and_table(
    align: AlignMethod,
) -> None:
    """Align.__rich_measure__ respects self.width so Panel.fit and Table stay compact."""
    local_box = _make_local_square_box()
    msg = "华东节点集群状态监控：所有核心服务运行正常，当前延迟 12ms 🚀"
    console = _make_console(80)

    aligned = Align(msg, align=align, width=20)
    assert aligned.__rich_measure__(console, console.options) == Measurement(20, 20)
    assert Measurement.get(console, console.options, aligned) == Measurement(20, 20)

    panel = Panel.fit(aligned, title="状态", box=local_box)
    assert Measurement.get(console, console.options, panel) == Measurement(24, 24)
    panel_lines = _render_lines(panel, 80)
    assert len(panel_lines) >= 3
    assert [cell_len(line) for line in panel_lines] == [24] * len(panel_lines)
    _assert_no_dangling_marks(panel_lines)
    assert "华东节点" in "\n".join(panel_lines)
    assert "🚀" in "\n".join(panel_lines)

    table = Table(box=local_box)
    table.add_column("状态")
    table.add_row(aligned)
    assert Measurement.get(console, console.options, table) == Measurement(24, 24)
    table_lines = _render_lines(table, 80)
    assert [cell_len(line) for line in table_lines] == [24] * len(table_lines)
    _assert_no_dangling_marks(table_lines)


def test_align_console_measures_width_adaptive_renderables_with_width_constraint() -> (
    None
):
    """Align measures Panel(Pretty) and Columns under self.width before constraining."""
    local_box = _make_local_square_box()
    console = _make_console(80)

    # 1. CJK dict: single-line=32 (Panel=36), wrapped=19 (Panel=23)
    data = {"键甲": "值甲", "键乙": "值乙"}
    aligned_panel = Align.center(Panel(Pretty(data), box=local_box), width=30)
    assert aligned_panel.__rich_measure__(console, console.options) == Measurement(
        23, 23
    )
    assert Measurement.get(console, console.options, aligned_panel) == Measurement(
        23, 23
    )

    lines = _render_lines(aligned_panel, 80)
    assert [cell_len(line) for line in lines] == [80] * len(lines)
    stripped = [line.strip() for line in lines]
    assert stripped == [
        "┌─────────────────────┐",
        "│ {                   │",
        "│     '键甲': '值甲', │",
        "│     '键乙': '值乙'  │",
        "│ }                   │",
        "└─────────────────────┘",
    ]
    assert [cell_len(line) for line in stripped] == [23] * 6

    # 2. Emoji + skin-tone + regional flag dict: single-line Panel=45, wrapped Panel=29
    data_emoji = {"状态 🚀": "正常 👍🏽", "地区 🇺🇸": "東京"}
    aligned_emoji = Align.center(Panel(Pretty(data_emoji), box=local_box), width=36)
    assert aligned_emoji.__rich_measure__(console, console.options) == Measurement(
        29, 29
    )
    emoji_lines = _render_lines(aligned_emoji, 80)
    emoji_stripped = [line.strip() for line in emoji_lines]
    assert [cell_len(line) for line in emoji_stripped] == [29] * len(emoji_stripped)
    _assert_no_dangling_marks(emoji_stripped)

    # 3. Width-adaptive Columns: 4 items fit in 55 cells at width=80, 2x2 grid fits in 27 at width=30
    items = [
        Panel.fit(label, box=local_box)
        for label in ("节点甲 🚀", "节点乙 ✅", "节点丙 🇺🇸", "节点丁 👍🏽")
    ]
    aligned_cols = Align.center(Columns(items, expand=True), width=30)
    assert aligned_cols.__rich_measure__(console, console.options) == Measurement(
        27, 27
    )
    col_lines = _render_lines(aligned_cols, 80)
    col_stripped = [line.strip() for line in col_lines]
    assert [cell_len(line) for line in col_stripped] == [27] * len(col_stripped)
    _assert_no_dangling_marks(col_stripped)

    fit_cols_panel = Panel.fit(Align.center(Columns(items), width=30), box=local_box)
    assert Measurement.get(console, console.options, fit_cols_panel) == Measurement(
        31, 31
    )
    fit_cols_lines = _render_lines(fit_cols_panel, 80)
    assert [cell_len(line) for line in fit_cols_lines] == [31] * len(fit_cols_lines)


def test_align_width_edge_cases_shorter_larger_zero_negative_and_nested() -> None:
    """Align handles shorter content, width > max_width, width <= 0, nested Align, and width=None."""
    msg = "华东节点集群状态监控：所有核心服务运行正常，当前延迟 12ms 🚀"
    console80 = _make_console(80)
    console20 = _make_console(20)

    # Content shorter than self.width does not inflate measurement
    short = Align.center("中文 🚀", width=20)
    assert short.__rich_measure__(console80, console80.options) == Measurement(4, 7)
    assert Measurement.get(console80, console80.options, short) == Measurement(4, 7)

    # self.width > options.max_width clamps to options.max_width even on direct __rich_measure__
    wider = Align.center(msg, width=50)
    assert wider.__rich_measure__(console20, console20.options) == Measurement(20, 20)
    assert Measurement.get(console20, console20.options, wider) == Measurement(20, 20)
    wider_lines = _render_lines(wider, 20)
    assert all(cell_len(line) == 20 for line in wider_lines)
    _assert_no_dangling_marks(wider_lines)

    # self.width <= 0 (0 and negative) safely measures (0, 0) and renders cleanly
    for non_positive in (0, -5):
        zero_align = Align.center(msg, width=non_positive)
        assert zero_align.__rich_measure__(console20, console20.options) == Measurement(
            0, 0
        )
        assert Measurement.get(console20, console20.options, zero_align) == Measurement(
            0, 0
        )
        assert _render_lines(zero_align, 20) == []

        vert_pad = Align.center(msg, width=non_positive, vertical="middle", height=3)
        vert_pad_lines = list(
            Segment.split_lines(console20.render(vert_pad, console20.options))
        )
        assert len(vert_pad_lines) == 3
        assert ["".join(seg.text for seg in line) for line in vert_pad_lines] == [
            " " * 20
        ] * 3

        vert_nopad = Align.center(
            msg, width=non_positive, vertical="middle", height=3, pad=False
        )
        vert_nopad_lines = list(
            Segment.split_lines(console20.render(vert_nopad, console20.options))
        )
        assert vert_nopad_lines == [[], [], []]

    # Nested Align chooses the tighter width bound regardless of nesting order
    nested_outer_tight = Align.center(Align.center(msg, width=28), width=18)
    nested_inner_tight = Align.center(Align.center(msg, width=18), width=28)
    assert nested_outer_tight.__rich_measure__(
        console80, console80.options
    ) == Measurement(18, 18)
    assert nested_inner_tight.__rich_measure__(
        console80, console80.options
    ) == Measurement(18, 18)

    # width=None preserves unconstrained measurement
    unconstrained = Align.center("中文测试 🚀", width=None)
    assert unconstrained.__rich_measure__(console80, console80.options) == Measurement(
        8, 11
    )


@pytest.mark.parametrize(
    "align,expected_indent",
    [
        ("left", 0),
        ("center", 7),
        ("right", 15),
    ],
)
def test_align_multiline_pad_false_has_no_trailing_spaces(
    align: AlignMethod, expected_indent: int
) -> None:
    """Align(..., pad=False) never pads shorter lines of multi-line renderables with trailing spaces."""
    sample = "中文监控面板 🚀\n正常"
    indent = " " * expected_indent

    # With excess horizontal space (width=30, content width=15)
    lines = _render_lines(Align(sample, align=align, pad=False), 30)
    assert lines == [f"{indent}中文监控面板 🚀", f"{indent}正常"]
    assert all(not line.endswith(" ") for line in lines)

    # Exact fit (excess_space == 0, width=15)
    exact_lines = _render_lines(Align(sample, align=align, pad=False), 15)
    assert exact_lines == ["中文监控面板 🚀", "正常"]
    assert all(not line.endswith(" ") for line in exact_lines)

    # Contrast with pad=True (default): preserves rectangular full-width padding and style
    console_styled = _make_console(30)
    padded = Align(sample, align=align, pad=True, style="on blue")
    seg_lines = list(
        Segment.split_lines(console_styled.render(padded, console_styled.options))
    )
    assert len(seg_lines) == 2
    assert [sum(seg.cell_length for seg in line) for line in seg_lines] == [30, 30]
    for line in seg_lines:
        assert all(seg.style == Style(bgcolor="blue") for seg in line)


def test_align_multiline_pad_false_with_width_vertical_and_graphemes() -> None:
    """Multi-line pad=False with width wrapping, vertical alignment, and ZWJ/combining/emoji."""
    sample = "华东节点监控 👨\u200d👩\u200d👧\u200d👦 cafe\u0301 👍🏽 🇺🇸\n正常"
    console = _make_console(40, height=7)
    aligned = Align(
        sample,
        align="center",
        vertical="middle",
        width=24,
        height=7,
        pad=False,
    )
    seg_lines = list(Segment.split_lines(console.render(aligned, console.options)))
    assert len(seg_lines) == 7

    text_lines = ["".join(seg.text for seg in line) for line in seg_lines]
    content_lines = [line for line in text_lines if line]
    blank_lines = [line for line in seg_lines if not line]

    raw_lines = _render_lines(sample, 24)
    assert len(content_lines) == len(raw_lines)
    assert len(blank_lines) == 7 - len(content_lines)
    # Every content line shares the same block left indent and adds zero trailing spaces
    indent = len(content_lines[0]) - len(content_lines[0].lstrip(" "))
    assert indent > 0
    assert [line[:indent] for line in content_lines] == [" " * indent] * len(
        content_lines
    )
    assert [line[indent:] for line in content_lines] == raw_lines
    assert content_lines[-2].endswith("🇺🇸")
    assert content_lines[-1].endswith("正常")
    _assert_no_dangling_marks(content_lines)
