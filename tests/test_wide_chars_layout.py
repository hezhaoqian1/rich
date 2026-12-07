"""Deterministic layout width & grapheme-boundary invariants for wide Unicode text."""

from __future__ import annotations

import io
import random
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple

import pytest

from rich import box
from rich._ratio import ratio_resolve
from rich.align import Align, AlignMethod, VerticalAlignMethod
from rich.cells import cell_len
from rich.columns import Columns
from rich.console import (
    Console,
    ConsoleOptions,
    JustifyMethod,
    OverflowMethod,
    RenderableType,
)
from rich.layout import Layout, LayoutRender, RenderMap, Splitter, _Placeholder
from rich.measure import Measurement
from rich.padding import Padding, PaddingDimensions
from rich.panel import Panel
from rich.pretty import Pretty
from rich.region import Region
from rich.rule import Rule
from rich.segment import Segment
from rich.style import Style
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

WIDTHS = (6, 10, 15, 20, 31, 40, 80)
BOX_LEFT_BORDERS = frozenset("╭╰│┌└┏┗┃┡├")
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

MIXED_SAMPLES: tuple[str, ...] = (
    "简体中文测试 Hello World",
    "日本語テキスト：折り返し処理，完了！",
    "안녕하세요 한글+English 레이아웃",
    "ＡＢＣ１２３ — fullwidth & ASCII",
    "cafe\u0301 na\u00efve a\u0301\u0327",
    "เป็นเกมที่ต้องมีความอดทน",
    "Status \u26a0\ufe0f: \u2764\ufe0f OK 🚀🔥",
    "Team: 👩\u200d🔧 👨\u200d👩\u200d👧\u200d👦 \u2764\ufe0f\u200d🔥 \U0001f3f3\ufe0f\u200d🌈",
    "Keycap 1\ufe0f\u20e3 👍\U0001f3fd \u270c\U0001f3fd 🇺🇸🇯🇵 東京サーバー",
)
SHORT_TITLES: tuple[str, ...] = (
    "中文标题",
    "🔥 Hotfix",
    "cafe\u0301 \u2764\ufe0f",
    "👩\u200d🔧 状態",
    "🇺🇸🇯🇵 \u270c\U0001f3fd 1\ufe0f\u20e3",
)
_RANDOM_TOKENS = (
    "hello width 中文 日本語 한글 ，。 ＡＢ cafe\u0301 ที่ 🚀 "
    "\u2764\ufe0f 👍\U0001f3fd \u270c\U0001f3fd 🇺🇸🇯🇵 👩\u200d🔧 "
    "\u2764\ufe0f\u200d🔥 👨\u200d👩\u200d👧\u200d👦 1\ufe0f\u20e3"
).split(" ") + [" "]
_OVERFLOWS: tuple[OverflowMethod, ...] = ("fold", "crop", "ellipsis")


def _make_console(width: int) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=25,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )


def _render_lines(renderable: Any, width: int) -> list[str]:
    console = _make_console(width)
    console.print(renderable)
    lines = console.export_text(styles=False).splitlines()
    assert lines, f"Expected non-empty rendered output at width={width}"
    return lines


def _assert_no_dangling_marks(lines: list[str]) -> None:
    for line in lines:
        assert not line.startswith(DANGLING_PREFIXES), f"Dangling mark: {line!r}"
        inner = line.lstrip(" │┃")
        assert not inner.startswith(DANGLING_PREFIXES), f"Dangling mark: {line!r}"


def _assert_rectangular_box(lines: list[str], max_width: int) -> None:
    box_lines = [ln for ln in lines if ln and ln[0] in BOX_LEFT_BORDERS]
    assert len(box_lines) >= 2
    widths = {cell_len(ln) for ln in box_lines}
    assert len(widths) == 1, f"Ragged box widths {sorted(widths)}: {box_lines!r}"
    assert next(iter(widths)) <= max_width


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("expand", [True, False])
@pytest.mark.parametrize("overflow", _OVERFLOWS)
def test_table_layout_width_and_rectangularity(
    width: int, expand: bool, overflow: OverflowMethod
) -> None:
    """Tables satisfy exact width when expanded and rectangular width <= target otherwise."""
    pad = (0, 1) if width >= 10 else (0, 0)
    table = Table(title=Text("混合表格 🚀"), box=box.SQUARE, expand=expand, padding=pad)
    table.add_column(Text("键 Key"), justify="left", overflow=overflow)
    table.add_column(Text("值 ❤️"), justify="right", overflow=overflow)
    for idx in range(3):
        table.add_row(Text(SHORT_TITLES[idx]), Text(MIXED_SAMPLES[idx * 2]))

    lines = _render_lines(table, width)
    _assert_no_dangling_marks(lines)
    if expand:
        assert all(cell_len(ln) == width for ln in lines)
    else:
        assert all(cell_len(ln) <= width for ln in lines)
        _assert_rectangular_box(lines, width)


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("expand", [True, False])
def test_panel_layout_width_and_rectangularity(width: int, expand: bool) -> None:
    """Panels with CJK/emoji titles & subtitles maintain exact or rectangular widths."""
    pad = (0, 1) if width >= 8 else (0, 0)
    for idx, sample in enumerate(MIXED_SAMPLES[:4]):
        title = Text(SHORT_TITLES[idx % len(SHORT_TITLES)])
        panel = Panel(
            Text(sample),
            title=title,
            subtitle=Text("状态 ✅"),
            expand=expand,
            padding=pad,
        )
        lines = _render_lines(panel, width)
        _assert_no_dangling_marks(lines)
        if expand:
            assert all(cell_len(ln) == width for ln in lines)
        else:
            assert all(cell_len(ln) <= width for ln in lines)
            _assert_rectangular_box(lines, width)


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("align", ["left", "center", "right"])
def test_rule_exact_width_with_cjk_emoji_titles(width: int, align: AlignMethod) -> None:
    """Rule always renders lines whose display width exactly equals target width."""
    for title in SHORT_TITLES:
        lines = _render_lines(Rule(Text(title), align=align), width)
        _assert_no_dangling_marks(lines)
        assert all(cell_len(ln) == width for ln in lines)


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("expand", [True, False])
def test_padding_width_invariants(width: int, expand: bool) -> None:
    """Padding renders exact width when expand=True and <= width when expand=False."""
    for sample in MIXED_SAMPLES[:4]:
        lines = _render_lines(Padding(Text(sample), (0, 1), expand=expand), width)
        _assert_no_dangling_marks(lines)
        assert all(
            (cell_len(ln) == width if expand else cell_len(ln) <= width) for ln in lines
        )


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("expand", [True, False])
def test_columns_never_exceeds_target_width(width: int, expand: bool) -> None:
    """Columns with mixed CJK/emoji items never overflows target console width."""
    items = [Text(s) for s in MIXED_SAMPLES[:5]]
    lines = _render_lines(Columns(items, expand=expand, padding=(0, 1)), width)
    _assert_no_dangling_marks(lines)
    assert all(cell_len(ln) <= width for ln in lines)


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("overflow", _OVERFLOWS)
@pytest.mark.parametrize("justify", ["left", "center", "right"])
def test_text_wrap_bounded_width_and_no_dangling_marks(
    width: int, overflow: OverflowMethod, justify: JustifyMethod
) -> None:
    """Text.wrap keeps every line <= target width without detaching VS16/combining marks."""
    console = _make_console(width)
    for sample in MIXED_SAMPLES:
        wrapped = Text(sample).wrap(console, width, justify=justify, overflow=overflow)
        lines = [line.plain for line in wrapped]
        _assert_no_dangling_marks(lines)
        assert all(cell_len(ln) <= width for ln in lines)


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("overflow", _OVERFLOWS)
def test_text_truncate_pad_exact_width(width: int, overflow: OverflowMethod) -> None:
    """Text.truncate(width, pad=True) always produces exact target cell width."""
    for sample in MIXED_SAMPLES:
        text = Text(sample)
        text.truncate(width, overflow=overflow, pad=True)
        assert cell_len(text.plain) == width
        _assert_no_dangling_marks([text.plain])


def test_seeded_randomized_mixed_layout_invariants() -> None:
    """Deterministic seeded randomized inputs preserve layout width invariants across widgets."""
    rng = random.Random(20261128)
    samples = [
        "".join(rng.choices(_RANDOM_TOKENS, k=rng.randint(3, 8))) for _ in range(16)
    ]
    for idx, sample in enumerate(samples):
        w = WIDTHS[idx % len(WIDTHS)]
        title = SHORT_TITLES[idx % len(SHORT_TITLES)]
        pad = (0, 1) if w >= 8 else (0, 0)
        ov = _OVERFLOWS[idx % 3]

        tbl = Table(title=Text(title), expand=True, padding=pad)
        tbl.add_column(Text("Col"), overflow=ov)
        tbl.add_row(Text(sample))
        fixed_objs = (
            Panel(Text(sample), title=Text(title), expand=True, padding=pad),
            tbl,
            Rule(Text(sample)),
            Padding(Text(sample), pad, expand=True),
        )
        for obj in fixed_objs:
            lines = _render_lines(obj, w)
            assert all(cell_len(ln) == w for ln in lines)
            _assert_no_dangling_marks(lines)

        trunc = Text(sample)
        trunc.truncate(w, overflow=ov, pad=True)
        assert cell_len(trunc.plain) == w
        _assert_no_dangling_marks([trunc.plain])

        wrapped = [
            ln.plain for ln in Text(sample).wrap(_make_console(w), w, overflow="fold")
        ]
        assert all(cell_len(ln) <= w for ln in wrapped)
        _assert_no_dangling_marks(wrapped)

        tight = _render_lines(
            Panel(Text(sample), title=Text(title), expand=False, padding=pad), w
        )
        assert all(cell_len(ln) <= w for ln in tight)
        _assert_rectangular_box(tight, w)
        _assert_no_dangling_marks(tight)


@pytest.mark.parametrize("vertical", ["top", "middle", "bottom"])
@pytest.mark.parametrize("align", ["left", "center", "right"])
def test_align_vertical_width_less_than_console_uniform_blank_lines(
    vertical: VerticalAlignMethod, align: AlignMethod
) -> None:
    """Vertical Align with width < console.width pads blank lines to full console width with style."""
    console = Console(
        file=io.StringIO(),
        width=24,
        height=5,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )
    renderable = Align(
        "中文测试 🚀",
        align=align,
        vertical=vertical,
        width=12,
        style="on blue",
    )
    seg_lines = list(
        Segment.split_lines(
            console.render(renderable, console.options.update_height(5))
        )
    )

    assert len(seg_lines) == 5
    text_lines = ["".join(seg.text for seg in line) for line in seg_lines]
    assert [cell_len(line) for line in text_lines] == [24, 24, 24, 24, 24]
    assert [sum(seg.cell_length for seg in line) for line in seg_lines] == [
        24,
        24,
        24,
        24,
        24,
    ]

    expected_content_idx = {"top": 0, "middle": 2, "bottom": 4}[vertical]
    assert "中文测试 🚀" in text_lines[expected_content_idx]

    blank_indices = [idx for idx in range(5) if idx != expected_content_idx]
    for idx in blank_indices:
        assert text_lines[idx] == " " * 24
        assert seg_lines[idx]
        assert all(seg.style == Style(bgcolor="blue") for seg in seg_lines[idx])


def test_align_vertical_width_greater_than_console_no_overflow() -> None:
    """Vertical Align with width > console.width clamps blank lines to console width without overflow."""
    console = Console(
        file=io.StringIO(),
        width=20,
        height=5,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )
    renderable = Align(
        "中文测试 🚀",
        align="center",
        vertical="middle",
        width=40,
        style="on blue",
    )
    seg_lines = list(
        Segment.split_lines(
            console.render(renderable, console.options.update_height(5))
        )
    )

    assert len(seg_lines) == 5
    text_lines = ["".join(seg.text for seg in line) for line in seg_lines]
    assert [cell_len(line) for line in text_lines] == [20, 20, 20, 20, 20]
    assert "中文测试 🚀" in text_lines[2]
    for idx in (0, 1, 3, 4):
        assert text_lines[idx] == " " * 20
        assert all(seg.style == Style(bgcolor="blue") for seg in seg_lines[idx])

    # Also verify via Align(..., height=5) printed directly to Console
    console.print(
        Align("中文测试 🚀", align="center", vertical="middle", width=40, height=5)
    )
    printed_lines = console.export_text(styles=False).splitlines()
    assert len(printed_lines) == 5
    assert [cell_len(line) for line in printed_lines] == [20, 20, 20, 20, 20]


def test_align_vertical_pad_false_preserves_empty_blank_lines() -> None:
    """Align(..., pad=False) emits empty blank lines with no trailing space padding."""
    console = Console(
        file=io.StringIO(),
        width=24,
        height=5,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )
    renderable = Align("中文", vertical="middle", width=12, pad=False)
    seg_lines = list(
        Segment.split_lines(
            console.render(renderable, console.options.update_height(5))
        )
    )
    assert len(seg_lines) == 5
    text_lines = ["".join(seg.text for seg in line) for line in seg_lines]
    assert text_lines == ["", "", "中文", "", ""]
    for idx in (0, 1, 3, 4):
        assert seg_lines[idx] == []

    centered = Align("中文", align="center", vertical="middle", width=12, pad=False)
    centered_lines = list(
        Segment.split_lines(console.render(centered, console.options.update_height(5)))
    )
    assert len(centered_lines) == 5
    for idx in (0, 1, 3, 4):
        assert centered_lines[idx] == []
    content_text = "".join(seg.text for seg in centered_lines[2])
    assert content_text.endswith("中文")
    assert not content_text.endswith(" ")


def test_tree_hide_root_long_cjk_measure_panel_fit_and_table() -> None:
    """Tree(hide_root=True) excludes hidden root width and renders compactly in Panel.fit and Table."""
    tree = Tree("一个超长的隐藏根节点中文标题🚀", hide_root=True)
    tree.add("节点甲").add("子节点乙")

    console = _make_console(60)
    assert tree.__rich_measure__(console, console.options) == Measurement(12, 12)

    tree_lines = _render_lines(tree, 60)
    assert tree_lines == ["节点甲", "└── 子节点乙"]
    assert max(cell_len(line) for line in tree_lines) == 12

    panel_lines = _render_lines(Panel.fit(tree), 60)
    assert panel_lines == [
        "╭──────────────╮",
        "│ 节点甲       │",
        "│ └── 子节点乙 │",
        "╰──────────────╯",
    ]
    assert [cell_len(line) for line in panel_lines] == [16, 16, 16, 16]

    table = Table(box=box.SQUARE)
    table.add_column("T")
    table.add_row(tree)
    table_lines = _render_lines(table, 60)
    assert table_lines == [
        "┌──────────────┐",
        "│ T            │",
        "├──────────────┤",
        "│ 节点甲       │",
        "│ └── 子节点乙 │",
        "└──────────────┘",
    ]
    assert [cell_len(line) for line in table_lines] == [16, 16, 16, 16, 16, 16]


def test_tree_hide_root_short_root_has_no_extra_indent_bloat() -> None:
    """Short hidden root measures children at (level - 1) * 4 without +4 phantom root indent."""
    tree = Tree("R", hide_root=True)
    tree.add("节点甲").add("子节点乙")

    console = _make_console(40)
    assert tree.__rich_measure__(console, console.options) == Measurement(12, 12)
    lines = _render_lines(tree, 40)
    assert lines == ["节点甲", "└── 子节点乙"]
    assert max(cell_len(line) for line in lines) == 12


def test_tree_hide_root_empty_and_collapsed_measure_zero() -> None:
    """Empty or collapsed hidden-root Tree renders nothing and measures Measurement(0, 0)."""
    console = _make_console(40)

    empty_tree = Tree("一个超长的隐藏根节点中文标题🚀", hide_root=True)
    assert empty_tree.__rich_measure__(console, console.options) == Measurement(0, 0)
    console.print(empty_tree)
    assert console.export_text(styles=False) == ""

    collapsed_tree = Tree(
        "一个超长的隐藏根节点中文标题🚀", hide_root=True, expanded=False
    )
    collapsed_tree.add("节点甲")
    assert collapsed_tree.__rich_measure__(console, console.options) == Measurement(
        0, 0
    )
    console.print(collapsed_tree)
    assert console.export_text(styles=False) == ""


def test_tree_visible_root_and_nested_hide_root_subtrees_match_rendered_widths() -> (
    None
):
    """hide_root=False, child.hide_root=True, and nested hide_root=True Tree labels match rendered widths."""
    console = _make_console(60)

    # 1. Standard hide_root=False tree
    visible_tree = Tree("根节点")
    visible_tree.add("节点甲").add("子节点乙")
    visible_lines = _render_lines(visible_tree, 60)
    assert visible_lines == ["根节点", "└── 节点甲", "    └── 子节点乙"]
    assert visible_tree.__rich_measure__(console, console.options) == Measurement(
        16, 16
    )
    assert max(cell_len(line) for line in visible_lines) == 16

    # 2. Child node in root.children with child.hide_root=True is STILL rendered at depth=1
    child_flag_tree = Tree("根")
    child = child_flag_tree.add("很长的可见子节点标题")
    child.hide_root = True
    child.add("叶")
    child_flag_lines = _render_lines(child_flag_tree, 60)
    assert child_flag_lines == [
        "根",
        "└── 很长的可见子节点标题",
        "    └── 叶",
    ]
    assert child_flag_tree.__rich_measure__(console, console.options) == Measurement(
        24, 24
    )
    assert max(cell_len(line) for line in child_flag_lines) == 24

    # 3. Nested Tree(hide_root=True) passed as a child label excludes its own hidden root
    nested_tree = Tree("根节点")
    sub = Tree("一个超长的隐藏嵌套根节点中文标题🚀", hide_root=True)
    sub.add("子叶")
    nested_tree.add(sub)
    nested_lines = _render_lines(nested_tree, 60)
    assert nested_lines == ["根节点", "└── 子叶"]
    assert nested_tree.__rich_measure__(console, console.options) == Measurement(8, 8)
    assert max(cell_len(line) for line in nested_lines) == 8


def _make_local_square_box() -> box.Box:
    """Construct an isolated Box instance without referencing global box constants."""
    return box.Box(
        "┌─┬┐\n" "│ ││\n" "├─┼┤\n" "│ ││\n" "├─┼┤\n" "├─┼┤\n" "│ ││\n" "└─┴┘\n"
    )


def test_padding_inner_measurement_subtracts_horizontal_pad_across_containers() -> None:
    """Padding subtracts horizontal pad before measuring Pretty/Panel.fit/Tree/Table."""
    local_box = _make_local_square_box()
    data = {"键甲": "值甲", "键乙": "值乙"}  # single-line=32, wrapped=19
    data_panel = {"键甲": "值甲", "键乙": "值乙a"}  # single-line=33, wrapped=19
    data_emoji = {
        "状态 🚀": "正常 👍🏽",
        "地区 🇺🇸": "東京",
    }  # single-line=41, wrapped=25

    # 1. Padding.indent(Pretty(data), 4) at width=34 (34 >= 32, inner 30 < 32)
    con_pretty = _make_console(34)
    indented_pretty = Padding.indent(Pretty(data), 4)
    assert indented_pretty.__rich_measure__(
        con_pretty, con_pretty.options
    ) == Measurement(23, 23)
    pretty_lines = _render_lines(indented_pretty, 34)
    assert len(pretty_lines) == 4
    assert [cell_len(line) for line in pretty_lines] == [23, 23, 23, 23]
    _assert_no_dangling_marks(pretty_lines)

    # 2. Symmetric Padding(..., (0, 2), expand=False) and nested Padding.indent
    sym_pretty = Padding(Pretty(data), (0, 2), expand=False)
    assert sym_pretty.__rich_measure__(con_pretty, con_pretty.options) == Measurement(
        23, 23
    )
    sym_lines = _render_lines(sym_pretty, 34)
    assert [cell_len(line) for line in sym_lines] == [23, 23, 23, 23]

    con_nested = _make_console(38)
    nested_pretty = Padding.indent(Padding.indent(Pretty(data), 4), 4)
    assert nested_pretty.__rich_measure__(
        con_nested, con_nested.options
    ) == Measurement(27, 27)
    nested_lines = _render_lines(nested_pretty, 38)
    assert [cell_len(line) for line in nested_lines] == [27, 27, 27, 27]

    # 3. Emoji + skin-tone + regional flag Pretty inside Padding.indent
    con_emoji = _make_console(42)
    emoji_indented = Padding.indent(Pretty(data_emoji), 4)
    assert emoji_indented.__rich_measure__(con_emoji, con_emoji.options) == Measurement(
        29, 29
    )
    emoji_lines = _render_lines(emoji_indented, 42)
    assert len(emoji_lines) == 4
    assert [cell_len(line) for line in emoji_lines] == [29, 29, 29, 29]
    _assert_no_dangling_marks(emoji_lines)

    # 4. Panel.fit(Pretty) directly (Panel wraps its body in Padding internally)
    con_panel = _make_console(36)
    panel_fit = Panel.fit(Pretty(data_panel), box=local_box)
    assert panel_fit.__rich_measure__(con_panel, con_panel.options) == Measurement(
        23, 23
    )
    panel_lines = _render_lines(panel_fit, 36)
    assert [cell_len(line) for line in panel_lines] == [23] * len(panel_lines)
    _assert_rectangular_box(panel_lines, 23)

    # 5. Panel.fit(Padding.indent(Pretty)) and Padding.indent(Panel.fit(Pretty))
    outer_panel = Panel.fit(Padding.indent(Pretty(data), 4), box=local_box)
    assert outer_panel.__rich_measure__(con_nested, con_nested.options) == Measurement(
        27, 27
    )
    outer_panel_lines = _render_lines(outer_panel, 38)
    assert [cell_len(line) for line in outer_panel_lines] == [27] * len(
        outer_panel_lines
    )

    indented_panel = Padding.indent(Panel.fit(Pretty(data), box=local_box), 4)
    assert indented_panel.__rich_measure__(
        con_nested, con_nested.options
    ) == Measurement(27, 27)
    indented_panel_lines = _render_lines(indented_panel, 38)
    assert [cell_len(line) for line in indented_panel_lines] == [27] * len(
        indented_panel_lines
    )

    # 6. Tree containing Pretty inside Padding.indent (visible root + hide_root=True)
    tree = Tree("根节点 🚀")
    tree.add(Pretty(data))
    indented_tree = Padding.indent(tree, 4)
    assert indented_tree.__rich_measure__(
        con_pretty, con_pretty.options
    ) == Measurement(27, 27)
    tree_lines = _render_lines(indented_tree, 34)
    assert [cell_len(line) for line in tree_lines] == [27] * len(tree_lines)
    _assert_no_dangling_marks(tree_lines)

    hidden_root_tree = Tree("隐藏根", hide_root=True)
    hidden_root_tree.add(Pretty(data))
    indented_hidden_tree = Padding.indent(hidden_root_tree, 4)
    assert indented_hidden_tree.__rich_measure__(
        con_pretty, con_pretty.options
    ) == Measurement(23, 23)
    hidden_tree_lines = _render_lines(indented_hidden_tree, 34)
    assert [cell_len(line) for line in hidden_tree_lines] == [23] * len(
        hidden_tree_lines
    )
    _assert_no_dangling_marks(hidden_tree_lines)

    # 7. Table containing Pretty inside Padding.indent, and Padding.indent inside Table
    tbl_inner = Table(box=local_box)
    tbl_inner.add_column("结构 🚀")
    tbl_inner.add_row(Pretty(data))
    con_tbl_indented = _make_console(35)
    indented_tbl = Padding.indent(tbl_inner, 4)
    assert indented_tbl.__rich_measure__(
        con_tbl_indented, con_tbl_indented.options
    ) == Measurement(27, 27)
    indented_tbl_lines = _render_lines(indented_tbl, 35)
    assert [cell_len(line) for line in indented_tbl_lines] == [27] * len(
        indented_tbl_lines
    )

    tbl_outer = Table(box=local_box)
    tbl_outer.add_column("结构 🚀")
    tbl_outer.add_row(Padding.indent(Pretty(data), 4))
    assert tbl_outer.__rich_measure__(con_panel, con_panel.options) == Measurement(
        27, 27
    )
    tbl_outer_lines = _render_lines(tbl_outer, 36)
    assert [cell_len(line) for line in tbl_outer_lines] == [27] * len(tbl_outer_lines)
    _assert_rectangular_box(tbl_outer_lines, 27)


@pytest.mark.parametrize("width", [8, 9, 12, 16, 30])
def test_padding_cjk_emoji_text_indent_measurement_matches_render(width: int) -> None:
    """CJK/emoji/ZWJ/combining Text inside Padding.indent matches __rich_measure__."""
    sample = "中文测试 🚀👍🏽 🇺🇸 👨\u200d👩\u200d👧\u200d👦 cafe\u0301 \u2764\ufe0f"
    padded = Padding.indent(Text(sample), 4)
    console = _make_console(width)
    measured = padded.__rich_measure__(console, console.options)
    assert 0 <= measured.minimum <= measured.maximum <= width

    lines = _render_lines(padded, width)
    _assert_no_dangling_marks(lines)
    assert all(cell_len(line) == measured.maximum for line in lines)
    assert all(line.startswith("    ") for line in lines)
    if width >= cell_len(sample) + 4:
        assert lines == [f"    {sample}"]


@pytest.mark.parametrize(
    "pad,expected_unpacked",
    [
        (-2, (0, 0, 0, 0)),
        ((-3,), (0, 0, 0, 0)),
        ((0, -2), (0, 0, 0, 0)),
        ((-1, -2), (0, 0, 0, 0)),
        ((-2, 3, -1, -4), (0, 3, 0, 0)),
        ((0, 3, 0, -2), (0, 3, 0, 0)),
        ((0, -2, 0, 1), (0, 0, 0, 1)),
        ((-1, -2, -3, -4), (0, 0, 0, 0)),
    ],
)
def test_padding_negative_dimensions_clamp_without_negative_measure_or_cjk_loss(
    pad: PaddingDimensions, expected_unpacked: tuple[int, int, int, int]
) -> None:
    """Negative padding clamps to 0 without negative Measurement or silently dropping CJK/emoji."""
    assert Padding.unpack(pad) == expected_unpacked

    sample = "中文测试 🚀👍🏽"
    expected_right = expected_unpacked[1]
    expected_left = expected_unpacked[3]
    expected_extra = expected_left + expected_right

    console = _make_console(20)
    padded_fit = Padding(sample, pad, expand=False)
    measured = padded_fit.__rich_measure__(console, console.options)
    assert measured == Measurement(8 + expected_extra, 13 + expected_extra)
    assert measured.minimum >= 0

    lines_fit = _render_lines(padded_fit, 20)
    assert lines_fit == [f"{' ' * expected_left}{sample}{' ' * expected_right}"]
    assert all(cell_len(line) == measured.maximum for line in lines_fit)
    _assert_no_dangling_marks(lines_fit)


def test_padding_negative_indent_expand_panel_fit_and_post_init_mutation() -> None:
    """Negative indent, narrow expand=True, containers, and mutated attributes never lose CJK."""
    local_box = _make_local_square_box()

    # 1. Negative indent clamps cleanly to 0
    neg_indent = Padding.indent("中文测试 🚀", -4)
    assert neg_indent.left == 0
    con20 = _make_console(20)
    assert neg_indent.__rich_measure__(con20, con20.options) == Measurement(8, 11)
    assert _render_lines(neg_indent, 20) == ["中文测试 🚀"]

    # 2. expand=True with negative horizontal pad at width=4 must wrap cleanly, never drop "测"
    con4 = _make_console(4)
    narrow_neg = Padding("中文测试", (0, -1), expand=True)
    narrow_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(con4.render(narrow_neg, con4.options))
    ]
    assert narrow_lines == ["中文", "测试"]
    assert [cell_len(line) for line in narrow_lines] == [4, 4]

    # 3. Panel.fit(Padding("中文", (0, -2))), Panel.fit(..., padding=(0, -2)), and Table(padding=...)
    panel_neg = Panel.fit(Padding("中文", (0, -2)), box=local_box)
    assert panel_neg.__rich_measure__(con20, con20.options) == Measurement(8, 8)
    panel_lines = _render_lines(panel_neg, 20)
    assert panel_lines == [
        "┌──────┐",
        "│ 中文 │",
        "└──────┘",
    ]

    direct_panel_neg = Panel.fit("中文测试 🚀", box=local_box, padding=(0, -2))
    assert direct_panel_neg.__rich_measure__(con20, con20.options) == Measurement(
        13, 13
    )
    direct_panel_lines = _render_lines(direct_panel_neg, 20)
    assert direct_panel_lines == [
        "┌───────────┐",
        "│中文测试 🚀│",
        "└───────────┘",
    ]

    tbl_neg = Table(box=local_box, padding=(-1, -2))
    tbl_neg.add_column("键")
    tbl_neg.add_row("中文测试 🚀")
    assert tbl_neg.__rich_measure__(con20, con20.options) == Measurement(10, 13)
    tbl_neg_lines = _render_lines(tbl_neg, 20)
    assert [cell_len(line) for line in tbl_neg_lines] == [13] * len(tbl_neg_lines)
    assert "中文测试 🚀" in "\n".join(tbl_neg_lines)

    # 4. Direct post-init mutation on left and right independently (expand=False and expand=True)
    mutated_left_fit = Padding("中文测试 🚀", (1, 2), expand=False)
    mutated_left_fit.top = 1
    mutated_left_fit.right = 2
    mutated_left_fit.bottom = 1
    mutated_left_fit.left = -3
    assert mutated_left_fit.__rich_measure__(con20, con20.options) == Measurement(
        10, 13
    )
    mutated_left_fit_lines = _render_lines(mutated_left_fit, 20)
    assert mutated_left_fit_lines == [" " * 13, "中文测试 🚀  ", " " * 13]
    assert [cell_len(line) for line in mutated_left_fit_lines] == [13, 13, 13]

    mutated_right_fit = Padding("中文", (0, 1), expand=False)
    mutated_right_fit.left = 0
    mutated_right_fit.right = -6
    assert mutated_right_fit.__rich_measure__(con20, con20.options) == Measurement(4, 4)
    assert _render_lines(mutated_right_fit, 20) == ["中文"]

    for attr in ("left", "right"):
        mutated_expand = Padding("中文测试", (0, 0), expand=True)
        setattr(mutated_expand, attr, -2)
        assert mutated_expand.__rich_measure__(con4, con4.options) == Measurement(4, 4)
        exp_lines = [
            "".join(seg.text for seg in line)
            for line in Segment.split_lines(con4.render(mutated_expand, con4.options))
        ]
        assert exp_lines == ["中文", "测试"]
        assert [cell_len(line) for line in exp_lines] == [4, 4]


@pytest.mark.parametrize("expand", [True, False])
@pytest.mark.parametrize("width", [3, 6, 8])
def test_padding_narrow_width_at_or_below_horizontal_pad(
    expand: bool, width: int
) -> None:
    """When options.max_width <= left + right, Padding never overflows width with or without height."""
    padded = Padding("中文🚀", (1, 4), style="on blue", expand=expand)
    console = _make_console(width)
    assert padded.__rich_measure__(console, console.options) == Measurement(
        width, width
    )

    # Without height: top and bottom blank lines match exact width
    no_height_lines = list(Segment.split_lines(console.render(padded, console.options)))
    assert len(no_height_lines) == 2
    for line in no_height_lines:
        assert "".join(seg.text for seg in line) == " " * width
        assert all(seg.style == Style(bgcolor="blue") for seg in line)

    # With height=3 (middle content row has inner_width=0): must NOT overflow width (was 8 > 6)
    with_height_lines = list(
        Segment.split_lines(console.render(padded, console.options.update_height(3)))
    )
    assert len(with_height_lines) == 3
    for line in with_height_lines:
        assert "".join(seg.text for seg in line) == " " * width
        assert sum(seg.cell_length for seg in line) == width
        assert all(seg.style == Style(bgcolor="blue") for seg in line)

    # Zero-width and negative-width direct __rich_console__ and __rich_measure__
    for bad_width in (0, -3):
        bad_options = console.options.update(min_width=bad_width, max_width=bad_width)
        assert padded.__rich_measure__(console, bad_options) == Measurement(0, 0)
        assert list(padded.__rich_console__(console, bad_options)) == []

    # When max_width <= left + right, expand=False short-circuits without measuring inner renderable
    if not expand:
        measure_calls = 0

        class _CountingRenderable:
            def __rich_console__(
                self, console: Console, options: ConsoleOptions
            ) -> list[Segment]:
                return []

            def __rich_measure__(
                self, console: Console, options: ConsoleOptions
            ) -> Measurement:
                nonlocal measure_calls
                measure_calls += 1
                return Measurement(1, 1)

        counting_padded = Padding(_CountingRenderable(), (1, 4), expand=False)
        assert counting_padded.__rich_measure__(
            console, console.options
        ) == Measurement(width, width)
        list(counting_padded.__rich_console__(console, console.options))
        assert measure_calls == 0


def test_padding_vertical_height_underflow_and_negative_vertical_pad() -> None:
    """Padding never passes negative height to render_lines and never exceeds options.height."""

    class _HeightRecordingConsole(Console):
        def __init__(self, width: int, height: int) -> None:
            super().__init__(
                file=io.StringIO(),
                width=width,
                height=height,
                force_terminal=True,
                legacy_windows=False,
                color_system="truecolor",
                markup=False,
                highlight=False,
                _environ={},
            )
            self.recorded_heights: list[tuple[int | None, int]] = []

        def render_lines(
            self,
            renderable: RenderableType,
            options: ConsoleOptions | None = None,
            *,
            style: Style | None = None,
            pad: bool = True,
            new_lines: bool = False,
        ) -> list[list[Segment]]:
            opts = options or self.options
            self.recorded_heights.append((opts.height, opts.max_height))
            return super().render_lines(
                renderable, options, style=style, pad=pad, new_lines=new_lines
            )

    # 1. top + bottom >= options.height (symmetric, asymmetric, height=0, negative height)
    vertical_cases: list[tuple[PaddingDimensions, int, int]] = [
        ((2, 0), 3, 3),
        ((1, 0), 1, 1),
        ((2, 0), 0, 0),
        ((2, 0), -2, 0),
        ((0, 0, 5, 0), 3, 3),
        ((5, 0, 0, 0), 3, 3),
    ]
    for pad_spec, target_h, expected_lines in vertical_cases:
        rec = _HeightRecordingConsole(width=10, height=5)
        padded = Padding("中文测试", pad_spec, style="on blue")
        seg_lines = list(
            Segment.split_lines(rec.render(padded, rec.options.update_height(target_h)))
        )
        assert rec.recorded_heights == [(0, 0)]
        assert len(seg_lines) == expected_lines
        for line in seg_lines:
            assert "".join(seg.text for seg in line) == " " * 10
            assert all(seg.style == Style(bgcolor="blue") for seg in line)

    # 2. Negative vertical pad (both constructor and post-init mutation) must not inflate height
    for use_mutation in (False, True):
        rec = _HeightRecordingConsole(width=10, height=5)
        if use_mutation:
            padded = Padding("中文测试", (1, 0))
            padded.top = -2
            padded.bottom = -2
        else:
            padded = Padding("中文测试", (-2, 0))
        seg_lines = list(
            Segment.split_lines(rec.render(padded, rec.options.update_height(3)))
        )
        assert rec.recorded_heights == [(3, 3)]
        assert len(seg_lines) == 3
        text_lines = ["".join(seg.text for seg in line) for line in seg_lines]
        assert text_lines == ["中文测试  ", "          ", "          "]
        assert [cell_len(line) for line in text_lines] == [10, 10, 10]


def test_layout_horizontal_gap_when_left_column_shorter_than_right_pane() -> None:
    """Hiding a flexible left child keeps the adjacent right pane aligned at region.x without shearing."""
    console = _make_console(60)
    layout = Layout()
    layout.split_row(
        Layout(name="sidebar", size=20),
        Layout(Panel("主监控面板 🚀", title="仪表盘"), name="main"),
    )
    layout["sidebar"].split_column(
        Layout(Panel("状态 ✅"), name="status", size=4),
        Layout(Panel("日志"), name="logs"),
    )
    layout["logs"].visible = False

    seg_lines = list(
        Segment.split_lines(
            console.render(layout, console.options.update_dimensions(60, 10))
        )
    )
    text_lines = ["".join(seg.text for seg in line) for line in seg_lines]

    assert len(text_lines) == 10
    assert [cell_len(line) for line in text_lines] == [60] * 10
    _assert_no_dangling_marks(text_lines)

    # Rows 0..3 have the 20-cell status panel on the left; rows 4..9 must have 20 leading spaces
    assert text_lines[0].startswith("╭")
    assert text_lines[3].startswith("╰")
    for row_idx in range(4, 10):
        assert text_lines[row_idx].startswith(" " * 20)
        right_slice = text_lines[row_idx][20:]
        assert cell_len(right_slice) == 40
        expected_left_edge = "╰" if row_idx == 9 else "│"
        expected_right_edge = "╯" if row_idx == 9 else "│"
        assert right_slice.startswith(expected_left_edge)
        assert right_slice.endswith(expected_right_edge)

    assert "主监控面板 🚀" in text_lines[1]
    assert "状态 ✅" in text_lines[1]

    # Multi-column staircase: col1 height=3 (x=0..15), col2 height=6 (x=15..30), col3 height=10 (x=30..60)
    stair = Layout()
    stair.split_row(
        Layout(name="col1", size=15),
        Layout(name="col2", size=15),
        Layout(Panel("右列监控 🚀"), name="col3"),
    )
    stair["col1"].split_column(
        Layout(Panel("左"), name="c1_top", size=3),
        Layout(name="c1_rest", visible=False),
    )
    stair["col2"].split_column(
        Layout(Panel("中"), name="c2_top", size=6),
        Layout(name="c2_rest", visible=False),
    )
    stair_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            console.render(stair, console.options.update_dimensions(60, 10))
        )
    ]
    assert len(stair_lines) == 10
    assert [cell_len(line) for line in stair_lines] == [60] * 10
    for row_idx in range(3, 6):
        assert stair_lines[row_idx].startswith(" " * 15)
        assert stair_lines[row_idx][15] in ("│", "╰")
    for row_idx in range(6, 10):
        assert stair_lines[row_idx].startswith(" " * 30)
        assert stair_lines[row_idx][30] in ("│", "╰")


def test_layout_nested_split_row_fixed_left_pane_and_edge_regions() -> None:
    """Nested fixed-width split_row gaps, out-of-order render_map, and y<0 regions align cleanly."""
    console = _make_console(60)

    # 1. Nested split_row where left_group (size=20) only has a visible child of size=12
    layout = Layout()
    layout.split_row(
        Layout(name="left_group", size=20),
        Layout(Panel("主监控面板 🚀"), name="right"),
    )
    layout["left_group"].split_row(
        Layout(Panel("导航"), name="nav", size=12),
        Layout(Panel("详情"), name="detail"),
    )
    layout["detail"].visible = False

    text_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            console.render(layout, console.options.update_dimensions(60, 6))
        )
    ]
    assert len(text_lines) == 6
    assert [cell_len(line) for line in text_lines] == [60] * 6
    for row_idx, line in enumerate(text_lines):
        # First 12 cells are nav panel, next 8 cells are spaces, remaining 40 cells are right panel
        prefix_cells = 0
        split_at_12 = 0
        for idx, ch in enumerate(line):
            prefix_cells += cell_len(ch)
            if prefix_cells == 12:
                split_at_12 = idx + 1
                break
        assert line[split_at_12 : split_at_12 + 8] == " " * 8
        right_part = line[split_at_12 + 8 :]
        assert cell_len(right_part) == 40
        expected_left = "╭" if row_idx == 0 else ("╰" if row_idx == 5 else "│")
        expected_right = "╮" if row_idx == 0 else ("╯" if row_idx == 5 else "│")
        assert right_part.startswith(expected_left)
        assert right_part.endswith(expected_right)

    # 2. Out-of-order RenderMap (right pane emitted before left pane) still renders left-to-right
    class _OutOfOrderLayout(Layout):
        def render(self, console: Console, options: ConsoleOptions) -> RenderMap:
            left_leaf = Layout(name="left_leaf")
            right_leaf = Layout(name="right_leaf")
            left_lines = [[Segment("L" * 10)] for _ in range(2)]
            right_lines = [[Segment("R" * 10)] for _ in range(4)]
            return {
                right_leaf: LayoutRender(Region(20, 0, 10, 4), right_lines),
                left_leaf: LayoutRender(Region(0, 0, 10, 2), left_lines),
            }

    out_of_order_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            console.render(
                _OutOfOrderLayout(), console.options.update_dimensions(30, 4)
            )
        )
    ]
    assert out_of_order_lines == [
        "L" * 10 + " " * 10 + "R" * 10,
        "L" * 10 + " " * 10 + "R" * 10,
        " " * 20 + "R" * 10,
        " " * 20 + "R" * 10,
    ]

    # 3. Regions with y < 0 (partially clipped at top), y >= height (offscreen), or width == 0
    class _ClippedRegionLayout(Layout):
        def render(self, console: Console, options: ConsoleOptions) -> RenderMap:
            top_clipped = Layout(name="top_clipped")
            bottom_offscreen = Layout(name="bottom_offscreen")
            zero_width = Layout(name="zero_width")
            return {
                top_clipped: LayoutRender(
                    Region(4, -1, 6, 3),
                    [[Segment("AAAAAA")], [Segment("BBBBBB")], [Segment("CCCCCC")]],
                ),
                bottom_offscreen: LayoutRender(
                    Region(0, 10, 6, 2),
                    [[Segment("ZZZZZZ")], [Segment("ZZZZZZ")]],
                ),
                zero_width: LayoutRender(
                    Region(10, 2, 0, 2),
                    [[Segment("")], [Segment("")]],
                ),
            }

    clipped_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            console.render(
                _ClippedRegionLayout(), console.options.update_dimensions(20, 4)
            )
        )
    ]
    assert clipped_lines == ["    BBBBBB", "    CCCCCC", "", ""]


def test_layout_all_children_hidden_renders_fallback_without_recursion() -> None:
    """Hiding all children of a split Layout renders its fallback renderable without RecursionError."""
    console = _make_console(60)

    # 1. Root split Layout with explicit Chinese fallback Panel
    fallback_panel = Panel("全部隐藏占位 🚀")
    root = Layout(fallback_panel, name="root")
    root.split_column(Layout(Panel("甲"), name="a"), Layout(Panel("乙"), name="b"))
    root["a"].visible = False
    root["b"].visible = False

    assert root.children == []
    root_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            console.render(root, console.options.update_dimensions(40, 5))
        )
    ]
    hidden_renderable: RenderableType = root.renderable
    assert hidden_renderable is fallback_panel
    assert len(root_lines) == 5
    assert [cell_len(line) for line in root_lines] == [40] * 5
    assert "全部隐藏占位 🚀" in "\n".join(root_lines)

    # Re-enabling a child restores split rendering
    root["a"].visible = True
    restored_renderable: RenderableType = root.renderable
    assert restored_renderable is root
    restored_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            console.render(root, console.options.update_dimensions(40, 5))
        )
    ]
    assert "甲" in "\n".join(restored_lines)
    assert "全部隐藏占位 🚀" not in "\n".join(restored_lines)

    # 2. Root split Layout with default _Placeholder renderable
    placeholder_root = Layout(name="root")
    placeholder_root.split_row(Layout(name="left"), Layout(name="right"))
    placeholder_root["left"].visible = False
    placeholder_root["right"].visible = False

    placeholder_renderable: RenderableType = placeholder_root.renderable
    assert placeholder_renderable is placeholder_root._renderable
    placeholder_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            console.render(placeholder_root, console.options.update_dimensions(40, 6))
        )
    ]
    assert len(placeholder_lines) == 6
    assert [cell_len(line) for line in placeholder_lines] == [40] * 6
    assert "'root' (40 x 6)" in placeholder_lines[0]

    # 3. Nested split pane with all children hidden beside a visible sibling pane
    dashboard = Layout(name="dashboard")
    dashboard.split_row(
        Layout(Panel("侧边栏空 📋"), name="sidebar", size=20),
        Layout(Panel("主监控面板 🚀"), name="main"),
    )
    dashboard["sidebar"].split_column(
        Layout(Panel("状态"), name="status"),
        Layout(Panel("日志"), name="logs"),
    )
    dashboard["status"].visible = False
    dashboard["logs"].visible = False

    dash_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            console.render(dashboard, console.options.update_dimensions(60, 6))
        )
    ]
    assert len(dash_lines) == 6
    assert [cell_len(line) for line in dash_lines] == [60] * 6
    assert "侧边栏空 📋" in dash_lines[1]
    assert "主监控面板 🚀" in dash_lines[1]


def test_layout_gap_free_tiling_zero_extra_space_segments() -> None:
    """Normal gap-free layouts emit exact upstream segments with zero extra padding segments."""
    console = _make_console(60)
    layout = Layout(name="root")
    layout.split_column(
        Layout(Panel("顶部标题 🚀"), name="header", size=3),
        Layout(name="body"),
        Layout(Panel("底部状态 ✅"), name="footer", size=3),
    )
    layout["body"].split_row(
        Layout(Panel("左侧栏"), name="left", size=20),
        Layout(Panel("主内容区"), name="right"),
    )

    options = console.options.update_dimensions(60, 10)
    raw_outputs = list(layout.__rich_console__(console, options))
    emitted_segments = [item for item in raw_outputs if isinstance(item, Segment)]
    assert len(emitted_segments) == len(raw_outputs)
    emitted_rows = list(Segment.split_lines(emitted_segments))

    # Build expected rows by directly concatenating render_map lines (upstream gap-free semantics)
    expected_rows: list[list[Segment]] = [[] for _ in range(10)]
    for region, lines in layout.map.values():
        _x, y, _w, h = region
        for row_idx, line in zip(range(y, y + h), lines):
            expected_rows[row_idx].extend(line)

    assert emitted_rows == expected_rows
    assert [sum(seg.cell_length for seg in row) for row in emitted_rows] == [60] * 10

    # Also verify exact text parity with upstream test_render layout on all platforms
    plain_console = Console(
        file=io.StringIO(),
        width=60,
        height=10,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    upstream_layout = Layout(name="root")
    upstream_layout.split_column(Layout(name="top"), Layout(name="bottom"))
    upstream_layout["top"].update(Panel("foo"))
    upstream_layout["bottom"].split_row(Layout(name="left"), Layout(name="right"))
    upstream_layout["left"].update("foobar")
    with plain_console.capture() as capture:
        plain_console.print(upstream_layout, height=10)
    expected = (
        "╭──────────────────────────────────────────────────────────╮\n"
        "│ foo                                                      │\n"
        "│                                                          │\n"
        "│                                                          │\n"
        "╰──────────────────────────────────────────────────────────╯\n"
        "foobar                        ╭───── 'right' (30 x 5) ─────╮\n"
        "                              │                            │\n"
        "                              │    Layout(name='right')    │\n"
        "                              │                            │\n"
        "                              ╰────────────────────────────╯\n"
    )
    assert capture.get() == expected


def _slice_after_cells(line: str, target_cells: int) -> tuple[str, str]:
    """Split a rendered plain line at an exact display cell offset."""
    cells = 0
    for idx, ch in enumerate(line):
        cells += cell_len(ch)
        if cells == target_cells:
            return line[: idx + 1], line[idx + 1 :]
        if cells > target_cells:
            raise AssertionError(
                f"Wide character straddled cell boundary {target_cells} in {line!r}"
            )
    raise AssertionError(
        f"Line {line!r} has width {cells}, shorter than {target_cells}"
    )


def test_layout_nested_vertical_overflow_does_not_spill_into_sibling_footer() -> None:
    """Nested split_column overflow clips to parent Region and never shifts sibling footer."""
    console = _make_console(60)

    # 1. Dashboard layout (same geometry as python -m rich.layout at height=14):
    # header=3, main=1, footer=10; side splits into left1 + left2 (each min=1 -> sum 2 > 1).
    layout = Layout(name="root")
    layout.split_column(
        Layout(Panel("顶部标题 🚀"), name="header", size=3),
        Layout(ratio=1, name="main"),
        Layout(Panel("底部状态 ✅", title="页脚"), name="footer", size=10),
    )
    layout["main"].split_row(
        Layout(name="side"),
        Layout(Panel("主内容区"), name="body", ratio=2),
    )
    layout["side"].split_column(
        Layout(Panel("左一"), name="left1"),
        Layout(Panel("左二"), name="left2"),
    )

    lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            console.render(layout, console.options.update_dimensions(60, 14))
        )
    ]
    assert len(lines) == 14
    assert [cell_len(line) for line in lines] == [60] * 14
    _assert_no_dangling_marks(lines)

    # Footer starts at row 4, col 0 with intact full-width borders (not pushed right by left2)
    assert lines[4].startswith("╭")
    assert lines[4].endswith("╮")
    assert "页脚" in lines[4]
    assert "底部状态 ✅" in lines[5]
    assert lines[13].startswith("╰")
    assert lines[13].endswith("╯")
    assert layout.map[layout["left2"]].region == Region(0, 4, 20, 0)
    assert layout.map[layout["left2"]].render == []

    # Same dashboard at non-overflowing height=24 matches raw regions identically (fast path)
    tall_console = _make_console(60)
    tall_options = tall_console.options.update_dimensions(60, 24)
    tall_segments = [
        item
        for item in layout.__rich_console__(tall_console, tall_options)
        if isinstance(item, Segment)
    ]
    tall_rows = list(Segment.split_lines(tall_segments))
    assert len(tall_rows) == 24
    assert [sum(seg.cell_length for seg in row) for row in tall_rows] == [60] * 24
    tall_raw = layout._make_region_map(60, 24)
    for leaf_name in ("header", "left1", "left2", "body", "footer"):
        leaf = layout[leaf_name]
        assert layout.map[leaf].region == tall_raw[leaf]

    # 2. Partial vertical spillover: side height=3, s_top=2 + s_bot=4 -> s_bot clipped to 1 row
    partial = Layout(name="root")
    partial.split_column(
        Layout(Panel("顶"), name="header", size=2),
        Layout(name="main", size=3),
        Layout(Panel("页脚完整", title="底栏"), name="footer", size=3),
    )
    partial["main"].split_row(
        Layout(name="side", size=20),
        Layout(Panel("正文内容"), name="body"),
    )
    partial["side"].split_column(
        Layout(Panel("上甲"), name="s_top", size=2),
        Layout(Panel("下乙"), name="s_bot", size=4),
    )

    partial_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            console.render(partial, console.options.update_dimensions(50, 8))
        )
    ]
    assert len(partial_lines) == 8
    assert [cell_len(line) for line in partial_lines] == [50] * 8
    _assert_no_dangling_marks(partial_lines)
    assert partial.map[partial["s_bot"]].region == Region(0, 4, 20, 1)
    assert len(partial.map[partial["s_bot"]].render) == 1
    assert partial_lines[5].startswith("╭")
    assert partial_lines[5].endswith("╮")
    assert "底栏" in partial_lines[5]
    assert "页脚完整" in partial_lines[6]
    assert partial_lines[7].startswith("╰")
    assert partial_lines[7].endswith("╯")


@pytest.mark.parametrize(
    "sidebar_size,second_content", [(12, "乙"), (11, "乙"), (11, "🚀")]
)
def test_layout_nested_horizontal_overflow_clips_wide_chars_without_shearing_sibling(
    sidebar_size: int, second_content: str
) -> None:
    """Nested split_row overflow clips wide chars cleanly and never shears the right sibling pane."""
    console = _make_console(50)
    layout = Layout(name="root")
    layout.split_row(
        Layout(name="sidebar", size=sidebar_size),
        Layout(Panel("主监控面板 🚀", title="中文标题"), name="main"),
    )
    layout["sidebar"].split_row(
        Layout(Panel("甲"), name="s1", minimum_size=8),
        Layout(Panel(second_content), name="s2", minimum_size=8),
        Layout(Panel("丙"), name="s3", minimum_size=8),
    )

    lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            console.render(layout, console.options.update_dimensions(50, 6))
        )
    ]
    assert len(lines) == 6
    assert [cell_len(line) for line in lines] == [50] * 6
    _assert_no_dangling_marks(lines)

    expected_main_width = 50 - sidebar_size
    for row_idx, line in enumerate(lines):
        left_part, right_part = _slice_after_cells(line, sidebar_size)
        assert cell_len(left_part) == sidebar_size
        assert cell_len(right_part) == expected_main_width
        expected_left = "╭" if row_idx == 0 else ("╰" if row_idx == 5 else "│")
        expected_right = "╮" if row_idx == 0 else ("╯" if row_idx == 5 else "│")
        assert right_part.startswith(expected_left)
        assert right_part.endswith(expected_right)

    assert "中文标题" in lines[0]
    assert "主监控面板 🚀" in lines[1]
    assert layout.map[layout["s2"]].region == Region(8, 0, sidebar_size - 8, 6)
    assert layout.map[layout["s3"]].region == Region(16, 0, 0, 6)
    assert layout.map[layout["s3"]].render == []

    # Grandchild overflow under already-clipped s2 still respects grandparent sidebar bounds
    layout["s2"].split_row(
        Layout(Panel(second_content), name="g1", minimum_size=4),
        Layout(Panel("丁"), name="g2", minimum_size=4),
    )
    deep_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            console.render(layout, console.options.update_dimensions(50, 6))
        )
    ]
    assert len(deep_lines) == 6
    assert [cell_len(line) for line in deep_lines] == [50] * 6
    _assert_no_dangling_marks(deep_lines)
    for row_idx, line in enumerate(deep_lines):
        _, right_part = _slice_after_cells(line, sidebar_size)
        expected_left = "╭" if row_idx == 0 else ("╰" if row_idx == 5 else "│")
        expected_right = "╮" if row_idx == 0 else ("╯" if row_idx == 5 else "│")
        assert right_part.startswith(expected_left)
        assert right_part.endswith(expected_right)
    assert layout.map[layout["g1"]].region == Region(8, 0, sidebar_size - 8, 6)
    assert layout.map[layout["g2"]].region == Region(12, 0, 0, 6)
    assert layout.map[layout["g2"]].render == []


def test_layout_top_level_overflow_soft_wrap_crop_false_and_edge_clipping() -> None:
    """Top-level overflow, soft_wrap/crop=False, negative x left-crop, and refresh_screen stay bounded."""
    # 1. Top-level horizontal overflow under soft_wrap=True and crop=False
    layout = Layout(name="root")
    layout.split_row(
        Layout(Panel("左栏中文"), name="left", size=20),
        Layout(Panel("右栏内容 🚀"), name="right", size=20),
        Layout(Panel("溢出栏"), name="extra", size=10),
    )
    soft_console = Console(
        file=io.StringIO(),
        width=30,
        height=5,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system=None,
        soft_wrap=True,
        _environ={},
    )
    soft_console.print(layout, crop=False)
    printed_lines = soft_console.export_text(styles=False).splitlines()
    assert len(printed_lines) == 5
    assert [cell_len(line) for line in printed_lines] == [30] * 5
    _assert_no_dangling_marks(printed_lines)
    assert layout.map[layout["right"]].region == Region(20, 0, 10, 5)
    assert layout.map[layout["extra"]].region == Region(40, 0, 0, 5)
    assert layout.map[layout["extra"]].render == []

    # _make_region_map remains intact and returns unclipped RegionMap
    raw_region_map = layout._make_region_map(30, 5)
    assert raw_region_map[layout["right"]] == Region(20, 0, 20, 5)
    assert raw_region_map[layout["extra"]] == Region(40, 0, 10, 5)

    # 2. Top-level vertical overflow clips to console height
    v_layout = Layout(name="v_root")
    v_layout.split_column(
        Layout(Panel("上"), name="top", size=3),
        Layout(Panel("下"), name="bottom", size=4),
    )
    v_console = _make_console(30)
    v_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            v_console.render(v_layout, v_console.options.update_dimensions(30, 4))
        )
    ]
    assert len(v_lines) == 4
    assert [cell_len(line) for line in v_lines] == [30] * 4
    assert v_layout.map[v_layout["bottom"]].region == Region(0, 3, 30, 1)

    # 3. Custom splitter producing negative x (clip.x > region.x) with CJK straddling cuts
    class _OffsetSplitter(Splitter):
        name = "offset"

        def get_tree_icon(self) -> str:
            return ">"

        def divide(
            self, children: Sequence[Layout], region: Region
        ) -> Iterable[tuple[Layout, Region]]:
            for child in children:
                yield child, Region(region.x - 2, region.y, 10, region.height)

    offset_layout = Layout(name="offset_root")
    offset_layout.split(
        Layout(Text("A中文测试B"), name="shifted"),
        splitter=_OffsetSplitter(),
    )
    o_console = _make_console(6)
    o_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            o_console.render(offset_layout, o_console.options.update_dimensions(6, 2))
        )
    ]
    assert o_lines == [" 文测 ", "      "]
    assert [cell_len(line) for line in o_lines] == [6, 6]
    _assert_no_dangling_marks(o_lines)

    # 4. refresh_screen handles completely-clipped and partially-clipped leaves safely
    screen_console = Console(
        file=io.StringIO(),
        width=30,
        height=5,
        force_terminal=True,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    with screen_console.capture():
        screen_console.print(layout)
    with screen_console.screen():
        with screen_console.capture() as empty_capture:
            layout.refresh_screen(screen_console, "extra")
        assert empty_capture.get() == ""
        with screen_console.capture() as clipped_capture:
            layout.refresh_screen(screen_console, "right")
        refreshed = clipped_capture.get()
        assert "\x1b[1;21H" in refreshed
        assert len(layout.map[layout["right"]].render) == 5
        assert all(
            sum(seg.cell_length for seg in line) == 10
            for line in layout.map[layout["right"]].render
        )


class _RatioEdge(NamedTuple):
    size: int | None = None
    ratio: int = 1
    minimum_size: int = 1


def test_ratio_resolve_falsy_zero_size_minimum_and_ratio() -> None:
    """ratio_resolve and Layout splitters preserve size=0, minimum_size=0, and ratio=0."""
    # 1. size=0 stays fixed at 0 instead of turning into flexible None
    assert ratio_resolve(6, [_RatioEdge(size=0), _RatioEdge(ratio=1)]) == [0, 6]
    assert ratio_resolve(6, [_RatioEdge(size=-2), _RatioEdge(ratio=1)]) == [0, 6]

    console = _make_console(20)
    col_layout = Layout(name="root")
    col_layout.split_column(
        Layout("标题栏", name="header", size=0),
        Layout("主体内容", name="body"),
    )
    col_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            console.render(col_layout, console.options.update_dimensions(20, 6))
        )
    ]
    assert len(col_lines) == 6
    assert [cell_len(line) for line in col_lines] == [20] * 6
    assert col_layout.map[col_layout["header"]].region == Region(0, 0, 20, 0)
    assert col_layout.map[col_layout["header"]].render == []
    assert col_layout.map[col_layout["body"]].region == Region(0, 0, 20, 6)
    assert col_lines[0] == "主体内容" + " " * 12
    assert "标题栏" not in "\n".join(col_lines)

    row_layout = Layout(name="row_root")
    row_layout.split_row(
        Layout("侧栏", name="side", size=0),
        Layout("主体内容", name="body"),
    )
    row_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            console.render(row_layout, console.options.update_dimensions(20, 3))
        )
    ]
    assert len(row_lines) == 3
    assert [cell_len(line) for line in row_lines] == [20] * 3
    assert row_layout.map[row_layout["side"]].region == Region(0, 0, 0, 3)
    assert row_layout.map[row_layout["body"]].region == Region(0, 0, 20, 3)
    assert row_lines[0] == "主体内容" + " " * 12
    assert "侧栏" not in "\n".join(row_lines)

    # 2. minimum_size=0 does not inject a 1-row ghost pane or clip the footer
    assert ratio_resolve(
        15,
        [
            _RatioEdge(size=10),
            _RatioEdge(ratio=1, minimum_size=0),
            _RatioEdge(size=5),
        ],
    ) == [10, 0, 5]
    assert ratio_resolve(
        10, [_RatioEdge(size=10), _RatioEdge(ratio=1, minimum_size=-3)]
    ) == [10, 0]

    footer_console = _make_console(24)
    stacked = Layout(name="stacked")
    stacked.split_column(
        Layout("顶部区域", name="header", size=10),
        Layout("可折叠区", name="middle", ratio=1, minimum_size=0),
        Layout(Panel("底部状态", title="页脚"), name="footer", size=5),
    )
    stacked_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            footer_console.render(
                stacked, footer_console.options.update_dimensions(24, 15)
            )
        )
    ]
    assert len(stacked_lines) == 15
    assert [cell_len(line) for line in stacked_lines] == [24] * 15
    assert stacked.map[stacked["middle"]].region == Region(0, 10, 24, 0)
    assert stacked.map[stacked["middle"]].render == []
    assert stacked.map[stacked["footer"]].region == Region(0, 10, 24, 5)
    assert stacked_lines[10].startswith("╭")
    assert "页脚" in stacked_lines[10]
    assert stacked_lines[14].startswith("╰")
    assert "可折叠区" not in "\n".join(stacked_lines)

    # 3. ratio=0 is order-independent and all-ratio=0 resolves to minimum sizes
    assert ratio_resolve(
        18,
        [_RatioEdge(ratio=1, minimum_size=10), _RatioEdge(ratio=0, minimum_size=1)],
    ) == [17, 1]
    assert ratio_resolve(
        18,
        [_RatioEdge(ratio=0, minimum_size=1), _RatioEdge(ratio=1, minimum_size=10)],
    ) == [1, 17]
    assert ratio_resolve(
        18,
        [_RatioEdge(ratio=1, minimum_size=10), _RatioEdge(ratio=0, minimum_size=0)],
    ) == [18, 0]
    assert ratio_resolve(
        18,
        [_RatioEdge(ratio=0, minimum_size=0), _RatioEdge(ratio=1, minimum_size=10)],
    ) == [0, 18]
    assert ratio_resolve(
        18,
        [_RatioEdge(ratio=1, minimum_size=10), _RatioEdge(ratio=-2, minimum_size=1)],
    ) == [17, 1]
    assert ratio_resolve(
        18,
        [
            _RatioEdge(ratio=0, minimum_size=3),
            _RatioEdge(ratio=0, minimum_size=0),
            _RatioEdge(size=4),
        ],
    ) == [3, 0, 4]
    assert ratio_resolve(18, [_RatioEdge(ratio=0), _RatioEdge(ratio=0)]) == [1, 1]

    ratio_console = _make_console(18)
    fwd = Layout(name="fwd")
    fwd.split_row(
        Layout("主栏中文", name="main", ratio=1, minimum_size=10),
        Layout("A", name="side", ratio=0, minimum_size=1),
    )
    fwd_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            ratio_console.render(fwd, ratio_console.options.update_dimensions(18, 3))
        )
    ]
    assert [cell_len(line) for line in fwd_lines] == [18, 18, 18]
    assert fwd.map[fwd["main"]].region == Region(0, 0, 17, 3)
    assert fwd.map[fwd["side"]].region == Region(17, 0, 1, 3)

    rev = Layout(name="rev")
    rev.split_row(
        Layout("A", name="side", ratio=0, minimum_size=1),
        Layout("主栏中文", name="main", ratio=1, minimum_size=10),
    )
    rev_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            ratio_console.render(rev, ratio_console.options.update_dimensions(18, 3))
        )
    ]
    assert [cell_len(line) for line in rev_lines] == [18, 18, 18]
    assert rev.map[rev["side"]].region == Region(0, 0, 1, 3)
    assert rev.map[rev["main"]].region == Region(1, 0, 17, 3)

    all_zero = Layout(name="all_zero")
    all_zero.split_row(
        Layout("甲", name="a", ratio=0, minimum_size=4),
        Layout("乙", name="b", ratio=0, minimum_size=0),
    )
    all_zero_map = all_zero.render(
        ratio_console, ratio_console.options.update_dimensions(18, 3)
    )
    assert all_zero_map[all_zero["a"]].region == Region(0, 0, 4, 3)
    assert all_zero_map[all_zero["b"]].region == Region(4, 0, 0, 3)


def test_layout_zero_height_and_zero_max_width() -> None:
    """Layout and _Placeholder respect explicit height=0 and max_width=0 without fallback."""
    console = _make_console(20)
    leaf = Layout("你好世界", name="leaf")

    console.print(leaf, height=0)
    assert console.export_text(styles=False) == ""
    assert leaf.map[leaf].region == Region(0, 0, 20, 0)
    assert leaf.map[leaf].render == []

    rendered_zero_h = leaf.render(console, console.options.update_height(0))
    assert rendered_zero_h[leaf].region == Region(0, 0, 20, 0)
    assert rendered_zero_h[leaf].render == []

    rendered_neg_h = leaf.render(console, console.options.update_height(-2))
    assert rendered_neg_h[leaf].region == Region(0, 0, 20, 0)
    assert rendered_neg_h[leaf].render == []

    placeholder_layout = Layout(name="主区")
    placeholder = _Placeholder(placeholder_layout)
    assert (
        list(placeholder.__rich_console__(console, console.options.update_height(0)))
        == []
    )
    assert (
        list(placeholder.__rich_console__(console, console.options.update_width(0)))
        == []
    )
    ph_console = _make_console(20)
    ph_console.print(placeholder_layout, height=0)
    assert ph_console.export_text(styles=False) == ""

    # Direct __rich_console__ and render with max_width=0 must not fall back to console.width
    assert list(leaf.__rich_console__(console, console.options.update_width(0))) == []
    assert leaf.map[leaf].region == Region(0, 0, 0, 25)
    assert leaf.map[leaf].render == []

    rendered_zero_w = leaf.render(console, console.options.update_width(0))
    assert rendered_zero_w[leaf].region == Region(0, 0, 0, 25)
    assert rendered_zero_w[leaf].render == []

    w_console = _make_console(20)
    w_console.print(leaf, width=0)
    assert w_console.export_text(styles=False) == ""


def test_layout_empty_renderable_renders_blank_pane_not_placeholder() -> None:
    """Layout('') and Layout(Text('')) render blank panes while Layout()/None keep _Placeholder."""
    console = _make_console(20)
    options = console.options.update_dimensions(20, 3)

    empty_str = Layout("")
    assert not isinstance(empty_str.renderable, _Placeholder)
    empty_str_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(console.render(empty_str, options))
    ]
    assert empty_str_lines == [" " * 20] * 3

    updated_empty = Layout()
    updated_empty.update("")
    updated_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(console.render(updated_empty, options))
    ]
    assert empty_str_lines == updated_lines

    empty_text = Layout(Text(""))
    assert not isinstance(empty_text.renderable, _Placeholder)
    empty_text_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(console.render(empty_text, options))
    ]
    assert empty_text_lines == [" " * 20] * 3

    split_layout = Layout(name="split")
    split_layout.split_row("左栏内容", "")
    assert not isinstance(split_layout.children[1].renderable, _Placeholder)
    split_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(console.render(split_layout, options))
    ]
    assert split_lines == ["左栏内容" + " " * 12, " " * 20, " " * 20]
    assert [cell_len(line) for line in split_lines] == [20, 20, 20]

    split_layout.add_split("")
    assert not isinstance(split_layout.children[2].renderable, _Placeholder)

    # Default None renderable still renders _Placeholder
    default_layout = Layout()
    assert isinstance(default_layout.renderable, _Placeholder)
    named_layout = Layout(name="主区")
    assert isinstance(named_layout.renderable, _Placeholder)
    ph_lines = [
        "".join(seg.text for seg in line)
        for line in Segment.split_lines(
            console.render(named_layout, console.options.update_dimensions(24, 5))
        )
    ]
    assert ph_lines[0].startswith("╭")
    assert "'主区'" in ph_lines[0]
    assert "Layout(" in "\n".join(ph_lines)


def test_ratio_distribute_respects_right_hand_and_cascading_minimums() -> None:
    """ratio_distribute preserves exact total and every slot minimum when space is sufficient."""
    from rich._ratio import ratio_distribute

    assert ratio_distribute(27, [2, 1], [3, 18]) == [9, 18]
    assert ratio_distribute(10, [1, 2], [5, 1]) == [5, 5]
    assert ratio_distribute(24, [2, 2, 2], [1, 7, 13]) == [4, 7, 13]
    assert ratio_distribute(13, [1, 1, 1, 7], [1, 1, 1, 9]) == [2, 1, 1, 9]
    assert ratio_distribute(13, [1, 1, 7, 1], [1, 1, 9, 1]) == [2, 1, 9, 1]
    assert ratio_distribute(13, [7, 1, 1, 1], [9, 1, 1, 1]) == [10, 1, 1, 1]

    # Single-slot edge cases (above, equal to, and below minimum, plus total == 0)
    assert ratio_distribute(10, [1], [3]) == [10]
    assert ratio_distribute(3, [1], [3]) == [3]
    assert ratio_distribute(2, [1], [3]) == [3]
    assert ratio_distribute(0, [1], [3]) == [3]
    assert ratio_distribute(10, [1]) == [10]

    # Zero-minimum ratio guard keeps zero-minimum slots at 0
    assert ratio_distribute(27, [1, 1, 1], [3, 0, 18]) == [9, 0, 18]
    assert ratio_distribute(10, [1, 1], [5, 0]) == [10, 0]
    assert ratio_distribute(10, [1, 1], [0, 5]) == [0, 10]
    assert ratio_distribute(0, [1, 1], [1, 0]) == [1, 0]

    # Zero-ratio slots with positive minimums retain their minimum
    assert ratio_distribute(10, [1, 0], [2, 5]) == [5, 5]
    assert ratio_distribute(10, [0, 1], [5, 2]) == [5, 5]

    # Exact total returns minimums; insufficient total preserves max(minimum, ...) without negatives
    assert ratio_distribute(21, [2, 1], [3, 18]) == [3, 18]
    assert ratio_distribute(5, [1, 1], [2, 5]) == [3, 5]
    assert ratio_distribute(20, [2, 1], [3, 18]) == [14, 18]
    assert ratio_distribute(0, [1, 3], [1, 1]) == [1, 1]
    assert ratio_distribute(-5, [1, 1], [3, 5]) == [3, 5]
    assert ratio_distribute(3, [1, 1], [5, 0]) == [5, 0]
    assert ratio_distribute(3, [1, 0], [5, 2]) == [5, 2]

    # Empty and mismatched-length minimums match existing truncation semantics
    assert ratio_distribute(10, [1], []) == []
    assert ratio_distribute(10, [1, 2], [4]) == [10]
    assert ratio_distribute(10, [1], [4, 5]) == [10]

    # Caller minimums list is never mutated or aliased
    mins_fit = [3, 18]
    res_fit = ratio_distribute(27, [2, 1], mins_fit)
    assert res_fit == [9, 18]
    assert mins_fit == [3, 18]

    mins_exact = [3, 18]
    res_exact = ratio_distribute(21, [2, 1], mins_exact)
    assert res_exact == [3, 18]
    assert res_exact is not mins_exact

    with pytest.raises(AssertionError):
        ratio_distribute(10, [1, 1], [0, 0])
    with pytest.raises(AssertionError):
        ratio_distribute(10, [0, 1], [5, 0])

    # minimums=None retains existing behavior
    assert ratio_distribute(10, [1, 1, 1]) == [4, 3, 3]
    assert ratio_distribute(0, [1, 3]) == [0, 0]
    assert ratio_distribute(-5, [1, 1]) == [0, 0]
    assert ratio_distribute(-5, [1, 0]) == [0, 0]
    assert ratio_distribute(10, [1, 0]) == [10, 0]

    # Exact integer ceiling avoids float precision drift on large totals
    big = 10**20
    assert ratio_distribute(big + 1, [1, 1], [1, big]) == [1, big]
    assert ratio_distribute(big + 2, [1, 1], [1, big]) == [2, big]


def test_ratio_distribute_seeded_property_sum_and_minimums() -> None:
    """For all totals >= sum(minimums), ratio_distribute sums to total and honors all minimums."""
    from rich._ratio import ratio_distribute

    rng = random.Random(20261206)
    for _ in range(500):
        n = rng.randint(1, 6)
        ratios = [rng.randint(0, 10) for _ in range(n)]
        minimums = [rng.randint(0, 20) for _ in range(n)]
        if not any(r > 0 and m > 0 for r, m in zip(ratios, minimums)):
            idx = rng.randrange(n)
            ratios[idx] = rng.randint(1, 10)
            minimums[idx] = rng.randint(1, 20)
        min_sum = sum(minimums)
        for total in (
            min_sum - rng.randint(1, 10),
            min_sum,
            min_sum + 1,
            min_sum + 2,
            min_sum + rng.randint(3, 40),
        ):
            result = ratio_distribute(total, ratios, minimums)
            assert len(result) == n
            assert all(r >= m for r, m in zip(result, minimums))
            assert all(r == 0 for r, m in zip(result, minimums) if m == 0)
            if total >= min_sum:
                assert sum(result) == total, (total, ratios, minimums, result)
            else:
                assert sum(result) >= min_sum, (total, ratios, minimums, result)


def test_table_expand_ratio_honors_right_hand_min_width_with_cjk() -> None:
    """Expanded Chinese Table with ratio= preserves right-hand column min_width when space suffices."""
    local_box = _make_local_square_box()
    table = Table(box=local_box, expand=True)
    table.add_column("任务说明", ratio=2)
    table.add_column("更新时间", ratio=1, min_width=16)
    table.add_row("部署中文日志服务", "2026-12-06 23:00")

    console = _make_console(30)
    assert table._calculate_column_widths(
        console, console.options.update_width(27)
    ) == [9, 18]
    lines = _render_lines(table, 30)
    assert all(cell_len(line) == 30 for line in lines)
    _assert_no_dangling_marks(lines)
    assert any("2026-12-06 23:00" in line for line in lines), lines

    cascade_table = Table(box=local_box, expand=True)
    cascade_table.add_column("摘要", ratio=2)
    cascade_table.add_column("节点", ratio=2, min_width=8)
    cascade_table.add_column("时间戳", ratio=2, min_width=12)
    cascade_table.add_row("中文同步", "北京节点", "12-06 23:00!")

    # Width 34 -> 4 borders leave 30 cells; flex minimums are [3, 10, 14] (sum 27 < 30)
    cascade_console = _make_console(34)
    assert cascade_table._calculate_column_widths(
        cascade_console, cascade_console.options.update_width(30)
    ) == [6, 10, 14]
    cascade_lines = _render_lines(cascade_table, 34)
    assert all(cell_len(line) == 34 for line in cascade_lines)
    _assert_no_dangling_marks(cascade_lines)
    assert any("北京节点" in line and "12-06 23:00!" in line for line in cascade_lines)


def _build_sample_tree_layout(root_name: str = "root") -> Layout:
    layout = Layout(name=root_name)
    layout.split(
        Layout("foo", size=2),
        Layout("hidden", name="hid", visible=False),
        Layout("bar", name="bar"),
    )
    layout["bar"].split_row(Layout(), Layout())
    return layout


@pytest.mark.parametrize("encoding", ["gbk", "cp936", "cp1252", "ascii"])
def test_layout_tree_ascii_only_encodings_no_crash(encoding: str) -> None:
    """Layout.tree falls back from '⬌'/'⬍' to '-'/'|' on non-UTF encodings without UnicodeEncodeError."""
    root_name = "主面板[/a/b]" if encoding in ("gbk", "cp936") else "root[/a/b]"
    layout = _build_sample_tree_layout(root_name)
    tree = layout.tree

    buf = io.BytesIO()
    wrapper = io.TextIOWrapper(buf, encoding=encoding, newline="\n")
    console = Console(file=wrapper, width=60, color_system=None, _environ={})
    console.print(tree)
    wrapper.flush()
    rendered = buf.getvalue().decode(encoding)

    expected = (
        f"| Layout(name={root_name!r})\n"
        "+-- | Layout(size=2)\n"
        "+-- | Layout(name='hid')\n"
        "`-- - Layout(name='bar')\n"
        "    +-- | Layout()\n"
        "    `-- | Layout()\n"
    )
    assert rendered == expected
    assert "⬌" not in rendered and "⬍" not in rendered
    assert "[layout.tree." not in rendered

    lines = rendered.splitlines()
    measured = tree.__rich_measure__(console, console.options)
    assert measured.maximum == max(cell_len(line) for line in lines)


def test_layout_tree_markup_false_no_tag_leak_and_preserves_ansi_styles() -> None:
    """Layout.tree parses icon markup under markup=False and preserves theme ANSI styles."""
    from rich.theme import Theme

    layout = _build_sample_tree_layout("主面板[/a/b]")

    def _capture_utf8(
        *,
        console_markup: bool,
        call_markup: bool | None = None,
        theme: Theme | None = None,
    ) -> tuple[str, Measurement]:
        stream = io.StringIO()
        console = Console(
            file=stream,
            width=60,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            markup=console_markup,
            theme=theme,
            _environ={},
        )
        tree = layout.tree
        measured = tree.__rich_measure__(console, console.options)
        console.print(tree, markup=call_markup)
        return stream.getvalue(), measured

    baseline_ansi, baseline_measure = _capture_utf8(console_markup=True)
    console_false_ansi, console_false_measure = _capture_utf8(console_markup=False)
    call_false_ansi, _ = _capture_utf8(console_markup=True, call_markup=False)

    assert console_false_ansi == baseline_ansi
    assert call_false_ansi == baseline_ansi
    assert console_false_measure == baseline_measure
    assert "[layout.tree." not in console_false_ansi
    assert "\x1b[34m⬍\x1b[0m" in baseline_ansi
    assert "\x1b[31m⬌\x1b[0m" in baseline_ansi

    # Plain UTF-8 preserves '⬌'/'⬍' and literal CJK/bracket layout name
    plain_stream = io.StringIO()
    plain_console = Console(
        file=plain_stream, width=60, color_system=None, markup=False, _environ={}
    )
    plain_console.print(layout.tree)
    plain_out = plain_stream.getvalue()
    assert "⬍ Layout(name='主面板[/a/b]')" in plain_out
    assert "└── ⬌ Layout(name='bar')" in plain_out
    assert "[layout.tree." not in plain_out

    # Custom theme styles survive on both UTF-8 and GBK (with markup=False)
    custom_theme = Theme(
        {"layout.tree.row": "bold yellow", "layout.tree.column": "italic cyan"}
    )
    themed_utf8, _ = _capture_utf8(console_markup=False, theme=custom_theme)
    assert "\x1b[3;36m⬍\x1b[0m" in themed_utf8
    assert "\x1b[1;33m⬌\x1b[0m" in themed_utf8

    gbk_buf = io.BytesIO()
    gbk_wrapper = io.TextIOWrapper(gbk_buf, encoding="gbk")
    gbk_console = Console(
        file=gbk_wrapper,
        width=60,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        theme=custom_theme,
        _environ={},
    )
    gbk_console.print(layout.tree)
    gbk_wrapper.flush()
    themed_gbk = gbk_buf.getvalue().decode("gbk")
    assert "\x1b[3;36m|\x1b[0m" in themed_gbk
    assert "\x1b[1;33m-\x1b[0m" in themed_gbk
    assert "[layout.tree." not in themed_gbk


def test_layout_tree_reusable_across_ascii_and_utf8_consoles() -> None:
    """Rendering the same Layout.tree to GBK then UTF-8 then GBK preserves each target's glyphs."""
    tree = _build_sample_tree_layout("主面板").tree

    def _render_gbk() -> str:
        buf = io.BytesIO()
        wrapper = io.TextIOWrapper(buf, encoding="gbk")
        Console(file=wrapper, width=60, color_system=None, _environ={}).print(tree)
        wrapper.flush()
        return buf.getvalue().decode("gbk")

    def _render_utf8() -> str:
        stream = io.StringIO()
        Console(file=stream, width=60, color_system=None, _environ={}).print(tree)
        return stream.getvalue()

    first_gbk = _render_gbk()
    utf8_out = _render_utf8()
    second_gbk = _render_gbk()

    assert first_gbk == second_gbk
    assert "| Layout(name='主面板')" in first_gbk
    assert "`-- - Layout(name='bar')" in first_gbk
    assert "⬍ Layout(name='主面板')" in utf8_out
    assert "└── ⬌ Layout(name='bar')" in utf8_out


def test_layout_tree_custom_splitter_backwards_compatible() -> None:
    """Built-in and custom Splitter.get_tree_icon() contracts remain backwards-compatible."""
    from rich.layout import ColumnSplitter, RowSplitter

    assert RowSplitter().get_tree_icon() == "[layout.tree.row]⬌"
    assert ColumnSplitter().get_tree_icon() == "[layout.tree.column]⬍"

    class _StarSplitter(RowSplitter):
        def get_tree_icon(self) -> str:
            return "[bold green]*[/bold green]"

    class _DualArrowSplitter(Splitter):
        name = "row"

        def get_tree_icon(self) -> str:
            return "[bold red]⬌[/bold red][italic blue]⬍[/italic blue]"

        def divide(
            self, children: Sequence[Layout], region: Region
        ) -> Iterable[tuple[Layout, Region]]:
            return RowSplitter().divide(children, region)

    class _NumericSplitter(RowSplitter):
        def get_tree_icon(self) -> str:
            return "1"

    class _EmojiSplitter(RowSplitter):
        def get_tree_icon(self) -> str:
            return "[green]:rocket:[/green]"

    # Custom markup icon parses under default Console(markup=True) and GBK
    star_layout = Layout(name="主面板")
    star_layout.split(Layout(name="a"), splitter=_StarSplitter())
    star_buf = io.BytesIO()
    star_wrapper = io.TextIOWrapper(star_buf, encoding="gbk")
    Console(
        file=star_wrapper,
        width=60,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=True,
        _environ={},
    ).print(star_layout.tree)
    star_wrapper.flush()
    star_out = star_buf.getvalue().decode("gbk")
    assert "\x1b[1;32m*\x1b[0m " in star_out
    assert "[bold green]" not in star_out

    # Multi-span custom icon preserves distinct span styles after ASCII replacement
    dual_layout = Layout(name="dual")
    dual_layout.split(Layout(name="a"), splitter=_DualArrowSplitter())
    dual_utf8 = io.StringIO()
    Console(
        file=dual_utf8,
        width=60,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=True,
        _environ={},
    ).print(dual_layout.tree)
    assert "\x1b[1;31m⬌\x1b[0m\x1b[3;34m⬍\x1b[0m " in dual_utf8.getvalue()

    dual_buf = io.BytesIO()
    dual_wrapper = io.TextIOWrapper(dual_buf, encoding="gbk")
    dual_gbk_console = Console(
        file=dual_wrapper,
        width=60,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=True,
        _environ={},
    )
    dual_tree = dual_layout.tree
    dual_gbk_console.print(dual_tree)
    dual_wrapper.flush()
    assert "\x1b[1;31m-\x1b[0m\x1b[3;34m|\x1b[0m " in dual_buf.getvalue().decode("gbk")
    assert dual_tree.__rich_measure__(
        dual_gbk_console, dual_gbk_console.options
    ) == Measurement(22, 22)

    # Plain numeric icon stays un-highlighted (matching Table.grid default)
    num_layout = Layout(name="num")
    num_layout.split(Layout(name="a"), splitter=_NumericSplitter())
    num_stream = io.StringIO()
    Console(
        file=num_stream,
        width=60,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    ).print(num_layout.tree)
    assert num_stream.getvalue().startswith("1 \x1b[")

    # Emoji shortcode icon honors Console(emoji=False) on GBK and emoji=True on UTF-8
    emoji_layout = Layout(name="em")
    emoji_layout.split(Layout(name="a"), splitter=_EmojiSplitter())
    em_gbk_buf = io.BytesIO()
    em_gbk_wrapper = io.TextIOWrapper(em_gbk_buf, encoding="gbk")
    Console(
        file=em_gbk_wrapper,
        width=60,
        color_system=None,
        emoji=False,
        markup=True,
        _environ={},
    ).print(emoji_layout.tree)
    em_gbk_wrapper.flush()
    assert em_gbk_buf.getvalue().decode("gbk").startswith(":rocket: Layout(name='em')")

    em_utf8 = io.StringIO()
    Console(
        file=em_utf8,
        width=60,
        color_system=None,
        emoji=True,
        markup=True,
        _environ={},
    ).print(emoji_layout.tree)
    assert em_utf8.getvalue().startswith("🚀 Layout(name='em')")


@pytest.mark.parametrize("raw_icon", ["[/中文]", "[row] X"])
@pytest.mark.parametrize(
    ("console_markup", "call_markup"),
    [(False, None), (True, False)],
)
def test_layout_tree_custom_splitter_literal_under_markup_false(
    raw_icon: str, console_markup: bool, call_markup: bool | None
) -> None:
    """Custom Splitter.get_tree_icon() stays literal without MarkupError/MissingStyle when markup=False."""
    from rich.layout import RowSplitter

    class _LiteralIconSplitter(RowSplitter):
        def get_tree_icon(self) -> str:
            return raw_icon

    layout = Layout(name="主面板")
    child_row = Layout(name="bar")
    child_row.split_row(Layout(name="leaf"))
    layout.split(child_row, splitter=_LiteralIconSplitter())
    tree = layout.tree

    ansi_stream = io.StringIO()
    ansi_console = Console(
        file=ansi_stream,
        width=80,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=console_markup,
        _environ={},
    )
    ansi_console.print(tree, markup=call_markup)
    ansi_out = ansi_stream.getvalue()
    assert ansi_out.startswith(f"{raw_icon} ")
    # Built-in child splitters still parse their theme markup even when markup=False
    assert "\x1b[31m⬌\x1b[0m" in ansi_out
    assert "\x1b[34m⬍\x1b[0m" in ansi_out
    assert "[layout.tree." not in ansi_out

    plain_stream = io.StringIO()
    plain_console = Console(
        file=plain_stream,
        width=80,
        color_system=None,
        markup=console_markup,
        _environ={},
    )
    plain_console.print(tree, markup=call_markup)
    plain_lines = plain_stream.getvalue().splitlines()
    assert plain_lines[0] == f"{raw_icon} Layout(name='主面板')"
    measure_options = (
        plain_console.options
        if call_markup is None
        else plain_console.options.update(markup=call_markup)
    )
    measured = tree.__rich_measure__(plain_console, measure_options)
    assert measured.maximum == max(cell_len(line) for line in plain_lines)


def test_layout_tree_custom_splitter_markup_toggling() -> None:
    """Custom Splitter.get_tree_icon() honors Console(markup=...) and per-call markup overrides."""
    from rich.layout import RowSplitter

    class _RedXSplitter(RowSplitter):
        def get_tree_icon(self) -> str:
            return "[red]X[/red]"

    layout = Layout(name="root")
    layout.split(Layout(name="a"), splitter=_RedXSplitter())
    tree = layout.tree

    def _render(console_markup: bool, call_markup: bool | None = None) -> str:
        stream = io.StringIO()
        Console(
            file=stream,
            width=60,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            markup=console_markup,
            _environ={},
        ).print(tree, markup=call_markup)
        return stream.getvalue()

    default_true = _render(True)
    assert default_true.startswith("\x1b[31mX\x1b[0m ")
    assert "[red]" not in default_true

    console_false = _render(False)
    assert console_false.startswith("[red]X[/red] ")
    assert "\x1b[31mX\x1b[0m" not in console_false
    assert "\x1b[34m⬍\x1b[0m" in console_false

    call_false = _render(True, False)
    assert call_false.startswith("[red]X[/red] ")
    assert "\x1b[31mX\x1b[0m" not in call_false
    assert "\x1b[34m⬍\x1b[0m" in call_false

    call_true = _render(False, True)
    assert call_true.startswith("\x1b[31mX\x1b[0m ")
    assert "[red]" not in call_true
