"""Deterministic layout width & grapheme-boundary invariants for wide Unicode text."""

from __future__ import annotations

import io
import random
from typing import Any

import pytest

from rich import box
from rich.align import Align, AlignMethod, VerticalAlignMethod
from rich.cells import cell_len
from rich.columns import Columns
from rich.console import Console, JustifyMethod, OverflowMethod
from rich.measure import Measurement
from rich.padding import Padding
from rich.panel import Panel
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
