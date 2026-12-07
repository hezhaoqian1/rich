"""Regression & randomized layout invariant tests for Rich Table (wide CJK/emoji + edge options)."""

from __future__ import annotations

import hashlib
import io
import random
import re
import sys
from collections.abc import Callable, Iterable
from itertools import islice
from types import FrameType, FunctionType, MethodType
from typing import cast

import pytest

from rich import _emoji_replace as emoji_replace_module
from rich import box
from rich import console as console_module
from rich import table as table_module
from rich._unicode_data import _resolve_version as _orig_resolve_unicode_version
from rich._unicode_data._versions import VERSIONS
from rich.align import Align, VerticalAlignMethod
from rich.cells import cell_len, split_graphemes
from rich.columns import Columns
from rich.console import (
    Console,
    ConsoleOptions,
    HighlighterType,
    JustifyMethod,
    OverflowMethod,
    RenderableType,
    RenderResult,
)
from rich.emoji import EmojiVariant
from rich.errors import MarkupError, NotRenderableError
from rich.highlighter import NullHighlighter, ReprHighlighter
from rich.measure import Measurement
from rich.padding import Padding, PaddingDimensions
from rich.panel import Panel
from rich.pretty import Pretty
from rich.segment import ControlType, Segment
from rich.style import Style, StyleType
from rich.table import Column, Table, _Cell
from rich.text import Span, Text
from rich.theme import Theme
from rich.tree import Tree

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

FULL_BOX_DIVIDERS: dict[box.Box, tuple[str, str]] = {
    box.SQUARE: ("│", "┌┬┐├┼┤└┴┘"),
    box.ROUNDED: ("│", "╭┬╮├┼┤╰┴╯"),
    box.HEAVY_HEAD: ("│┃", "┏┳┓┡╇┩├┼┤└┴┘"),
    box.DOUBLE: ("║", "╔╦╗╠╬╣╚╩╝"),
}

_TOKENS = (
    "你好 世界 中文 测试 表格对齐 繁體中文 東京 サーバー 折り返し 안녕하세요 한글 "
    "Hello World status OK 200 v2.1 longwordXYZ "
    "， 。 ！ ？ （ ） 【 】 《 》 ： ； \u201c \u201d ＡＢＣ １２３ \u3000 "
    "🚀 🔥 😀 \u2764\ufe0f \u26a0\ufe0f 👩\u200d🔧 👨\u200d👩\u200d👧\u200d👦 "
    "\u2764\ufe0f\u200d🔥 👍\U0001f3fd \u270c\U0001f3fd 🇨🇳 🇺🇸 🇯🇵 🇺🇸🇬🇧 "
    "1\ufe0f\u20e3 cafe\u0301 เป็นเกม"
).split(" ") + [" "]


def _make_console(width: int) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=60,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )


def _render_lines(table: Table, width: int) -> list[str]:
    console = _make_console(width)
    console.print(table)
    return console.export_text(styles=False).splitlines()


def _divider_columns(line: str, chars: str) -> list[int]:
    positions: list[int] = []
    col = 0
    spans, _ = split_graphemes(line)
    for start, end, width in spans:
        if end - start == 1 and line[start] in chars:
            positions.append(col)
        col += width
    return positions


def test_d1_zero_collapsed_widths_does_not_crash_ratio_distribute() -> None:
    """D-1: Narrow table whose collapsed column widths reach 0 never raises AssertionError."""
    table = Table(width=4, min_width=5, expand=True, box=box.MINIMAL, padding=(0, 0))
    table.add_column("A", min_width=8)
    table.add_column("B", min_width=6, ratio=4)
    table.add_column("C")
    table.add_row("1", "2", "3")

    lines = _render_lines(table, width=5)
    assert lines
    assert all(cell_len(ln) <= 5 for ln in lines)


def test_d2_column_min_width_exceeding_console_preserves_right_border() -> None:
    """D-2: col.min_width >= console.width still clamps to available width and keeps right border."""
    table = Table(box=box.SQUARE, padding=(0, 0), show_header=False)
    table.add_column("A", min_width=8)
    table.add_row("中文")

    lines = _render_lines(table, width=8)
    assert lines == ["┌──────┐", "│中文  │", "└──────┘"]
    assert all(cell_len(ln) == 8 for ln in lines)


def test_d3_stale_table_width_after_remeasure_expands_accurately() -> None:
    """D-3: Re-measured widths after collapse update table_width before expansion distribution."""
    table = Table(
        box=box.SQUARE,
        expand=True,
        padding=(0, 0),
        show_header=False,
    )
    table.add_column("A")
    table.add_column("B")
    table.add_row("", "简体中文表格测试数据")

    lines = _render_lines(table, width=12)
    assert lines
    assert all(cell_len(ln) == 12 for ln in lines)
    assert all(ln.startswith(("┌", "│", "├", "└")) for ln in lines)
    assert all(ln.endswith(("┐", "│", "┤", "┘")) for ln in lines)


@pytest.mark.parametrize("leading", [1, 2, 3])
def test_d4_leading_rows_emit_separate_lines_with_intact_borders(leading: int) -> None:
    """D-4: leading=1/2/3 yields one box row per line rather than concatenating borders inline."""
    table = Table(box=box.SQUARE, padding=(0, 1), leading=leading)
    table.add_column("A")
    table.add_row("中")
    table.add_row("文")

    lines = _render_lines(table, width=10)
    expected = (
        ["┌────┐", "│ A  │", "├────┤", "│ 中 │"]
        + ["│    │"] * leading
        + ["│ 文 │", "└────┘"]
    )
    assert lines == expected
    assert all(cell_len(ln) == 6 for ln in lines)


@pytest.mark.parametrize(
    "padding",
    [(0, 1), (0, 2), (0, 3, 0, 1), (0, 1, 0, 3)],
)
@pytest.mark.parametrize("pad_edge", [True, False])
def test_d5_collapse_padding_symmetric_and_asymmetric_alignment(
    padding: PaddingDimensions, pad_edge: bool
) -> None:
    """D-5: collapse_padding preserves fixed column widths without truncating CJK content."""
    table = Table(
        Column("A", width=4),
        Column("B", width=4),
        box=box.SQUARE,
        padding=padding,
        collapse_padding=True,
        pad_edge=pad_edge,
    )
    table.add_row("中文", "世界")

    lines = _render_lines(table, width=40)
    assert len({cell_len(ln) for ln in lines}) == 1
    top_dividers = _divider_columns(lines[0], "┌┬┐")
    for line in lines[1:]:
        chars = "┌┬┐├┼┤└┴┘" if line[0] in "┌├└" else "│"
        assert _divider_columns(line, chars) == top_dividers
    rendered_text = "\n".join(lines)
    assert "中文" in rendered_text
    assert "世界" in rendered_text
    assert "…" not in rendered_text


def test_d_new_5_expand_true_with_smaller_min_width_expands_to_console_width() -> None:
    """D-NEW-5: expand=True expands to console width even when min_width < console width."""
    table = Table(
        title=Text("【表格对齐東京。】"),
        box=box.DOUBLE,
        expand=True,
        min_width=7,
        show_header=False,
        show_edge=False,
        padding=(0, 0),
    )
    table.add_column("A", no_wrap=True)
    table.add_row("🇺🇸🇬🇧")
    table.add_row("サーバー👨\u200d👩\u200d👧\u200d👦")

    lines = _render_lines(table, width=12)
    assert lines
    assert all(cell_len(ln) == 12 for ln in lines)


def test_t_new_1_title_and_caption_text_end_and_overflow_ignore_without_mutation() -> (
    None
):
    """T-NEW-1: Text(end='', overflow='ignore') title/caption render cleanly without mutating caller Text."""
    title = Text("超长中文标题🚀🇺🇸🇬🇧测试", end="", overflow="ignore")
    caption = Text("超长中文说明👩\u200d🔧测试", end="", overflow="ignore")
    table = Table(title=title, caption=caption, box=box.SQUARE, expand=True)
    table.add_column("列")
    table.add_row("你好")

    lines = _render_lines(table, width=12)
    assert lines
    assert all(cell_len(ln) == 12 for ln in lines)
    # Border starts on its own line (title ended with newline internally)
    assert any(ln.startswith("┌") and ln.endswith("┐") for ln in lines)
    # Caller's Text objects must remain unmutated
    assert title.end == ""
    assert title.overflow == "ignore"
    assert caption.end == ""
    assert caption.overflow == "ignore"


@pytest.mark.parametrize("end", [" ", " \n", "中文"])
def test_title_and_caption_non_newline_end_does_not_overflow_table_width(
    end: str,
) -> None:
    """Regression for 1c248935: non-newline Text.end must not push title/caption past table_width."""
    title = Text("中文标题测试", end=end)
    caption = Text("中文脚注测试", end=end)
    table = Table(
        Column("列", width=10),
        title=title,
        caption=caption,
        box=box.SQUARE,
        width=12,
    )
    table.add_row("ok")

    lines = _render_lines(table, width=20)
    assert lines
    assert all(cell_len(ln) == 12 for ln in lines)
    assert title.end == end
    assert caption.end == end


def test_title_double_newline_end_preserved() -> None:
    """Pure-newline Text.end like '\\n\\n' preserves blank-line spacing without overflowing."""
    table = Table(
        Column("A", width=10),
        title=Text("Title", end="\n\n"),
        box=box.SQUARE,
        width=12,
    )
    table.add_row("ok")
    lines = _render_lines(table, width=20)
    assert "" in lines
    assert all(cell_len(ln) <= 12 for ln in lines)


def test_t_new_3_empty_table_measure_and_render() -> None:
    """T-NEW-3: Empty Table() measures to Measurement(0, 0) and renders cleanly."""
    console = _make_console(width=20)
    table = Table()
    assert table.__rich_measure__(console, console.options) == Measurement(0, 0)
    console.print(table)
    assert console.export_text(styles=False).strip() == ""


@pytest.mark.parametrize("bad_ratio", [-1, -2, -5])
def test_t_new_4_negative_column_ratio_renders_safely(bad_ratio: int) -> None:
    """T-NEW-4: Negative Column(ratio=...) with expand=True renders cleanly without crashing."""
    table = Table(
        Column("列一", ratio=bad_ratio),
        Column("列二", ratio=2),
        box=box.SQUARE,
        expand=True,
    )
    table.add_row("你好世界", "🚀 English")

    lines = _render_lines(table, width=24)
    assert lines
    assert all(cell_len(ln) == 24 for ln in lines)


@pytest.mark.parametrize(
    ("ratios", "expected_ratios"),
    [
        ((2, -1), (2, None)),
        ((2, 0), (2, None)),
        ((-1, 2), (None, 2)),
        ((0, 2), (None, 2)),
        ((-1, 0), (None, None)),
    ],
)
def test_non_positive_ratio_column_preserves_content_regardless_of_order(
    ratios: tuple[int, int],
    expected_ratios: tuple[int | None, int | None],
) -> None:
    """Regression for ae8f00d7: ratio <= 0 column must not be erased when ordered after ratio > 0."""

    def _build(r0: int | None, r1: int | None) -> list[str]:
        table = Table(
            Column("ColA", ratio=r0),
            Column("ColB", ratio=r1),
            box=box.SQUARE,
            expand=True,
        )
        table.add_row("Alpha", "Beta中文")
        return _render_lines(table, width=40)

    actual = _build(*ratios)
    expected = _build(*expected_ratios)
    assert actual == expected
    assert all(cell_len(ln) == 40 for ln in actual)
    joined = "\n".join(actual)
    assert "ColA" in joined and "ColB" in joined
    assert "Alpha" in joined and "Beta中文" in joined


def test_randomized_cjk_english_punctuation_emoji_table_invariants() -> None:
    """150 deterministic multi-option tables verify width, borders, dividers & grapheme integrity."""
    rng = random.Random(20261128)
    widths = (6, 8, 10, 12, 15, 20, 28, 40, 60)
    box_choices: tuple[box.Box | None, ...] = (
        box.SQUARE,
        box.ROUNDED,
        box.HEAVY_HEAD,
        box.DOUBLE,
        box.SIMPLE,
        box.MINIMAL,
        None,
    )
    paddings: tuple[tuple[int, int] | tuple[int, int, int, int], ...] = (
        (0, 1),
        (0, 0),
        (0, 2),
        (0, 3, 0, 1),
        (0, 1, 0, 3),
    )
    justifies: tuple[JustifyMethod, ...] = ("left", "center", "right", "full")
    overflows: tuple[OverflowMethod, ...] = ("ellipsis", "fold", "crop")

    for _ in range(150):
        width = rng.choice(widths)
        ncols = rng.randint(1, 4)
        bx = rng.choice(box_choices)
        expand = rng.choice((True, False))
        show_edge = rng.choice((True, True, False))
        title = (
            Text(
                "".join(rng.choices(_TOKENS, k=rng.randint(1, 4))),
                end="" if rng.random() < 0.3 else "\n",
                overflow="ignore" if rng.random() < 0.3 else None,
            )
            if rng.random() < 0.35
            else None
        )
        table = Table(
            title=title,
            min_width=rng.choice((None, None, rng.randint(4, min(width, 16)))),
            box=bx,
            padding=rng.choice(paddings),
            collapse_padding=rng.choice((False, True)),
            pad_edge=rng.choice((True, False)),
            expand=expand,
            show_header=rng.choice((True, True, False)),
            show_footer=rng.choice((False, False, True)),
            show_edge=show_edge,
            show_lines=rng.choice((False, True)),
            leading=rng.choice((0, 0, 1, 2, 3)),
        )
        for _ in range(ncols):
            table.add_column(
                Text("".join(rng.choices(_TOKENS, k=rng.randint(1, 3)))),
                footer=Text("尾") if table.show_footer else "",
                justify=rng.choice(justifies),
                overflow=rng.choice(overflows),
                width=rng.choice((None, None, rng.randint(2, 10))),
                min_width=rng.choice((None, None, rng.randint(1, 8))),
                max_width=rng.choice((None, None, rng.randint(2, 12))),
                ratio=rng.choice((None, None, -1, 0, 1, 2, 3)),
                no_wrap=rng.choice((False, True)),
            )
        for _ in range(rng.randint(1, 3)):
            table.add_row(
                *[
                    Text("".join(rng.choices(_TOKENS, k=rng.randint(1, 5))))
                    for _ in range(ncols)
                ]
            )

        lines = _render_lines(table, width)
        assert lines

        # Width & no-dangling-mark invariants on every rendered line
        for line in lines:
            w_line = cell_len(line)
            if expand:
                assert (
                    w_line == width
                ), f"Expected width {width}, got {w_line}: {line!r}"
            else:
                assert w_line <= width, f"Overflowed width {width} ({w_line}): {line!r}"
            assert not line.startswith(DANGLING_PREFIXES), f"Dangling mark: {line!r}"
            for cell_slice in line.replace("┃", "│").replace("║", "│").split("│"):
                inner = cell_slice.lstrip(" ")
                assert not inner.startswith(
                    DANGLING_PREFIXES
                ), f"Dangling mark in cell: {cell_slice!r}"

        # Rectangular box borders & vertical divider column alignment
        if bx in FULL_BOX_DIVIDERS and show_edge:
            vchars, jchars = FULL_BOX_DIVIDERS[bx]
            all_edge = set(vchars + jchars)
            body = [ln for ln in lines if ln and ln[0] in all_edge]
            if len(body) >= 2:
                assert len({cell_len(ln) for ln in body}) == 1
                top_chars = jchars if body[0][0] in jchars else vchars
                top_cols = _divider_columns(body[0], top_chars)
                for row_line in body[1:]:
                    chars = jchars if row_line[0] in jchars else vchars
                    assert _divider_columns(row_line, chars) == top_cols


@pytest.mark.parametrize("show_footer", [False, True])
def test_unused_row_styles_not_eagerly_resolved(show_footer: bool) -> None:
    """Unused row_styles entries (0-row or short tables) must not raise MissingStyle."""
    empty_table = Table(
        box=box.SQUARE,
        row_styles=["NOT_A_STYLE"],
        show_footer=show_footer,
    )
    empty_table.add_column("A", footer="F")
    empty_lines = _render_lines(empty_table, 24)
    assert empty_lines
    assert len({cell_len(line) for line in empty_lines}) == 1

    one_row_table = Table(
        box=box.SQUARE,
        row_styles=["red", "NOT_A_STYLE"],
        show_footer=show_footer,
    )
    one_row_table.add_column("A", footer="F")
    one_row_table.add_row("中文")
    one_row_lines = _render_lines(one_row_table, 24)
    assert any("中文" in line for line in one_row_lines)
    assert len({cell_len(line) for line in one_row_lines}) == 1


def test_linked_column_style_yields_distinct_osc8_link_ids_per_row() -> None:
    """Linked column.style without row_styles produces distinct OSC-8 _link_id per data row."""
    table = Table(box=box.SQUARE, row_styles=[])
    table.add_column("URL", style=Style(color="cyan", link="https://example.com"))
    table.add_row("row-1")
    table.add_row("row-2")
    table.add_row("row-3")

    console = _make_console(40)
    segments = list(console.render(table))
    link_ids_by_row: dict[str, str] = {}
    for seg in segments:
        for label in ("row-1", "row-2", "row-3"):
            if label in seg.text:
                assert seg.style is not None
                assert seg.style.link == "https://example.com"
                assert seg.style._link_id
                link_ids_by_row[label] = seg.style._link_id

    assert set(link_ids_by_row) == {"row-1", "row-2", "row-3"}
    assert len(set(link_ids_by_row.values())) == 3


def test_zero_height_renderable_in_styled_row_has_no_background_bleed() -> None:
    """A 0-line renderable padded to max_height=1 uses style=None with zero background bleed."""

    class _ZeroLineRenderable:
        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            if False:
                yield Segment("")

        def __rich_measure__(
            self, console: Console, options: ConsoleOptions
        ) -> Measurement:
            return Measurement(0, 0)

    table = Table(box=box.SQUARE, padding=0, row_styles=["on green"])
    table.add_column("Empty", style="on red", width=4)
    table.add_column("Also", style="on blue", width=4)
    table.add_row(_ZeroLineRenderable(), _ZeroLineRenderable())

    console = _make_console(20)
    rendered_lines = list(Segment.split_lines(console.render(table)))
    # Line 3 is the single data row with row_height == 0 padded to max_height == 1
    data_row = rendered_lines[3]
    blank_segments = [seg for seg in data_row if seg.text == "    "]
    assert len(blank_segments) == 2
    assert all(seg.style is None for seg in blank_segments)

    plain_lines = _render_lines(table, 20)
    assert len({cell_len(line) for line in plain_lines}) == 1


@pytest.mark.parametrize("nrows", [1, 2])
def test_asymmetric_collapse_padding_and_negative_padding_layout(nrows: int) -> None:
    """Asymmetric collapse_padding+pad_edge=False and negative padding render aligned without crashing."""
    asym_table = Table(
        box=box.SQUARE,
        padding=(2, 2, 1, 3),
        collapse_padding=True,
        pad_edge=False,
    )
    asym_table.add_column("头1")
    asym_table.add_column("头2")
    for idx in range(nrows):
        asym_table.add_row(f"中文{idx}", "🚀")

    asym_lines = _render_lines(asym_table, 40)
    assert cell_len(asym_lines[0]) == 14
    assert len(asym_lines) == (8 if nrows == 1 else 12)
    assert all(cell_len(line) == 14 for line in asym_lines)
    assert any("中文0" in line and "🚀" in line for line in asym_lines)

    neg_table = Table(box=box.SQUARE, padding=(-1, 0))
    neg_table.add_column("键")
    neg_table.add_column("值")
    for idx in range(nrows):
        neg_table.add_row(f"中文{idx}", "ok")

    neg_lines = _render_lines(neg_table, 30)
    assert neg_lines
    assert all(cell_len(line) == cell_len(neg_lines[0]) <= 30 for line in neg_lines)
    assert any("中文0" in line and "ok" in line for line in neg_lines)


def test_console_subclass_render_str_override_measures_and_renders_intact() -> None:
    """Console subclass overriding render_str must not be bypassed by Table ASCII measurement."""

    class _PrefixConsole(Console):
        def render_str(
            self,
            text: str,
            *,
            style: str | Style = "",
            justify: JustifyMethod | None = None,
            overflow: OverflowMethod | None = None,
            emoji: bool | None = None,
            markup: bool | None = None,
            highlight: bool | None = None,
            highlighter: HighlighterType | None = None,
        ) -> Text:
            return Text(
                f"PREFIX:{text}",
                style=style,
                justify=justify,
                overflow=overflow,
            )

    console = _PrefixConsole(
        file=io.StringIO(),
        width=40,
        height=25,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )
    table = Table(box=box.SQUARE)
    table.add_column("H")
    table.add_column("V")
    table.add_row("hi", "ok")

    measurement = table.__rich_measure__(console, console.options)
    console.print(table)
    lines = console.export_text(styles=False).splitlines()
    rendered = "\n".join(lines)

    assert "PREFIX:H" in rendered
    assert "PREFIX:hi" in rendered
    assert "PREFIX:ok" in rendered
    assert "…" not in rendered
    assert lines
    assert all(cell_len(line) == measurement.maximum for line in lines)


@pytest.mark.parametrize(
    "outer_no_wrap,outer_overflow",
    [
        (True, "ellipsis"),
        (False, "ellipsis"),
        (True, "fold"),
    ],
)
def test_nested_table_cjk_title_and_caption_wrap_intact_in_outer_table_column(
    outer_no_wrap: bool, outer_overflow: OverflowMethod
) -> None:
    """Nested Table CJK/emoji title and caption wrap intact instead of inheriting outer ellipsis/no_wrap."""
    title = "中英文混排监控表（北京节点）🚀"
    caption = "数据来源：生产集群日志 👍🏽"
    inner = Table(title=title, caption=caption, box=box.SQUARE)
    inner.add_column("项", width=6)
    inner.add_row("值")

    outer = Table(box=box.SQUARE)
    outer.add_column("子表", no_wrap=outer_no_wrap, overflow=outer_overflow)
    outer.add_row(inner)

    console = _make_console(width=40)
    console.print(outer)
    lines = console.export_text(styles=False).splitlines()

    assert lines
    assert len({cell_len(line) for line in lines}) == 1
    assert cell_len(lines[0]) <= 40
    full_rendered = "\n".join(lines)
    assert "…" not in full_rendered

    # Extract inner cell lines (outer body lines between outer header divider and outer bottom border)
    outer_div_idx = next(i for i, ln in enumerate(lines) if ln.startswith("├"))
    inner_cell_lines = [ln[1:-1] for ln in lines[outer_div_idx + 1 : -1]]
    inner_top_idx = next(i for i, ln in enumerate(inner_cell_lines) if "┌" in ln)
    inner_bot_idx = next(i for i, ln in enumerate(inner_cell_lines) if "└" in ln)

    title_lines = inner_cell_lines[:inner_top_idx]
    caption_lines = inner_cell_lines[inner_bot_idx + 1 :]
    assert len(title_lines) >= 2
    assert len(caption_lines) >= 2
    assert "".join(ln.strip() for ln in title_lines) == title
    assert "".join(ln.strip() for ln in caption_lines).replace(
        " ", ""
    ) == caption.replace(" ", "")


@pytest.mark.parametrize("use_text", [False, True])
def test_table_direct_options_ellipsis_and_no_wrap_wrap_default_cjk_annotations(
    use_text: bool,
) -> None:
    """Direct ConsoleOptions(overflow='ellipsis', no_wrap=True) still wraps default str/Text annotations."""
    title_raw = "中英文混排监控表（北京节点）🚀"
    caption_raw = "数据来源：生产集群日志 👍🏽"
    table = Table(
        title=Text(title_raw) if use_text else title_raw,
        caption=Text(caption_raw) if use_text else caption_raw,
        box=box.SQUARE,
    )
    table.add_column("项", width=6)
    table.add_row("值")

    console = _make_console(width=30)
    opts = console.options.update(width=30, overflow="ellipsis", no_wrap=True)
    lines = [
        "".join(seg.text for seg in seg_line)
        for seg_line in Segment.split_lines(console.render(table, opts))
    ]

    assert lines
    assert "…" not in "\n".join(lines)
    top_idx = next(i for i, ln in enumerate(lines) if ln.startswith("┌"))
    bot_idx = next(i for i, ln in enumerate(lines) if ln.startswith("└"))
    table_width = cell_len(lines[top_idx])
    assert all(cell_len(ln) == table_width for ln in lines)

    title_lines = lines[:top_idx]
    caption_lines = lines[bot_idx + 1 :]
    assert len(title_lines) >= 2
    assert len(caption_lines) >= 2
    assert "".join(ln.strip() for ln in title_lines) == title_raw
    assert "".join(ln.strip() for ln in caption_lines).replace(
        " ", ""
    ) == caption_raw.replace(" ", "")


def test_table_explicit_text_annotation_ellipsis_and_no_wrap_preserved() -> None:
    """Explicit Text(overflow='ellipsis', no_wrap=True) title/caption still honors caller opt-out."""
    explicit_title = Text("超长中文标题显式省略🚀", overflow="ellipsis", no_wrap=True)
    explicit_caption = Text(
        "超长中文脚注显式省略👍🏽", overflow="ellipsis", no_wrap=True
    )
    table = Table(title=explicit_title, caption=explicit_caption, box=box.SQUARE)
    table.add_column("项", width=8)
    table.add_row("值")

    console = _make_console(width=40)
    console.print(table)
    lines = console.export_text(styles=False).splitlines()

    top_idx = next(i for i, ln in enumerate(lines) if ln.startswith("┌"))
    bot_idx = next(i for i, ln in enumerate(lines) if ln.startswith("└"))
    table_width = cell_len(lines[top_idx])
    assert all(cell_len(ln) == table_width for ln in lines)

    title_lines = lines[:top_idx]
    caption_lines = lines[bot_idx + 1 :]
    assert len(title_lines) == 1
    assert len(caption_lines) == 1
    assert "…" in title_lines[0]
    assert "🚀" not in title_lines[0]
    assert "…" in caption_lines[0]
    assert "👍🏽" not in caption_lines[0]
    # Caller Text objects remain unmutated
    assert explicit_title.overflow == "ellipsis"
    assert explicit_title.no_wrap is True
    assert explicit_caption.overflow == "ellipsis"
    assert explicit_caption.no_wrap is True


class _SlowPathTable(Table):
    """Table subclass forcing _get_cells + get_row_style slow path as exact oracle."""

    def _get_cells(
        self, console: Console, column_index: int, column: Column
    ) -> Iterable[_Cell]:
        return super()._get_cells(console, column_index, column)

    def get_row_style(self, console: Console, index: int) -> StyleType:
        return super().get_row_style(console, index)


_OSC8_LINK_ID_RE = re.compile(r"\x1b\]8;id=([^;]+);")


def _canonicalize_osc8_ids(ansi: str) -> str:
    """Replace OSC-8 link IDs with deterministic order-of-first-appearance tokens."""
    seen: dict[str, str] = {}

    def _replace(match: re.Match[str]) -> str:
        raw_id = match.group(1)
        token = seen.get(raw_id)
        if token is None:
            token = f"L{len(seen)}"
            seen[raw_id] = token
        return f"\x1b]8;id={token};"

    return _OSC8_LINK_ID_RE.sub(_replace, ansi)


def _canonical_segment_link_ids(segments: list[Segment]) -> list[str | None]:
    """Map segment Style._link_id values to deterministic order-of-first-appearance tokens."""
    seen: dict[str, str] = {}
    tokens: list[str | None] = []
    for seg in segments:
        style = seg.style
        if style is None or not style.link:
            tokens.append(None)
            continue
        raw_id = style._link_id
        token = seen.get(raw_id)
        if token is None:
            token = f"L{len(seen)}"
            seen[raw_id] = token
        tokens.append(token)
    return tokens


def _assert_fast_matches_slow_segments_and_ansi(
    fast: Table, slow: _SlowPathTable, width: int = 30
) -> tuple[list[Segment], str]:
    fast_console = _make_console(width)
    slow_console = _make_console(width)
    fast_segs = list(fast_console.render(fast))
    slow_segs = list(slow_console.render(slow))

    assert fast_segs == slow_segs
    assert [type(seg.style) for seg in fast_segs] == [
        type(seg.style) for seg in slow_segs
    ]
    assert _canonical_segment_link_ids(fast_segs) == _canonical_segment_link_ids(
        slow_segs
    )

    fast_ansi = fast_console._render_buffer(fast_segs)
    slow_ansi = slow_console._render_buffer(slow_segs)
    assert _canonicalize_osc8_ids(fast_ansi) == _canonicalize_osc8_ids(slow_ansi)
    return fast_segs, fast_ansi


def _build_pair_for_style_slot(
    style_slot: str,
    style: Style,
    *,
    padding: tuple[int, int],
    vertical: VerticalAlignMethod,
    table_box: box.Box | None,
) -> tuple[Table, _SlowPathTable]:
    table_header_style: StyleType = (
        style if style_slot == "table.header_style" else "bold"
    )
    table_footer_style: StyleType = (
        style if style_slot == "table.footer_style" else "bold"
    )
    row_styles: list[StyleType] = [style] if style_slot == "table.row_styles" else []
    col_style: StyleType = style if style_slot == "column.style" else ""
    col_header_style: StyleType = style if style_slot == "column.header_style" else ""
    col_footer_style: StyleType = style if style_slot == "column.footer_style" else ""
    row_style: StyleType | None = style if style_slot == "row.style" else None

    fast = Table(
        box=table_box,
        padding=padding,
        show_header=True,
        show_footer=True,
        header_style=table_header_style,
        footer_style=table_footer_style,
        row_styles=row_styles,
    )
    slow = _SlowPathTable(
        box=table_box,
        padding=padding,
        show_header=True,
        show_footer=True,
        header_style=table_header_style,
        footer_style=table_footer_style,
        row_styles=row_styles,
    )
    for tbl in (fast, slow):
        tbl.add_column(
            "H1",
            footer="F1",
            width=4,
            justify="default",
            style=col_style,
            header_style=col_header_style,
            footer_style=col_footer_style,
            vertical=vertical,
        )
        tbl.add_column("H2a\nH2b", footer="F2a\nF2b")
        tbl.add_row("D1", "D2a\nD2b\nD2c", style=row_style)
    return fast, slow


@pytest.mark.parametrize(
    "style_slot",
    [
        "column.style",
        "table.header_style",
        "table.footer_style",
        "column.header_style",
        "column.footer_style",
        "table.row_styles",
        "row.style",
    ],
)
@pytest.mark.parametrize("padding", [(0, 0), (0, 1)])
@pytest.mark.parametrize("vertical", ["top", "middle", "bottom"])
@pytest.mark.parametrize("table_box", [box.SQUARE, box.SIMPLE, box.MINIMAL, None])
def test_table_vertical_align_exact_linked_style_matches_slow_path_and_fresh_link_id(
    style_slot: str,
    padding: tuple[int, int],
    vertical: VerticalAlignMethod,
    table_box: box.Box | None,
) -> None:
    """Exact Style(link=...) vertical-alignment fill lines keep fresh _link_id matching slow path."""
    exact_style = Style(color="cyan", link="https://example.com/exact")
    fast, slow = _build_pair_for_style_slot(
        style_slot,
        exact_style,
        padding=padding,
        vertical=vertical,
        table_box=table_box,
    )
    fast_segs, _ = _assert_fast_matches_slow_segments_and_ansi(fast, slow)

    expected_width = 4 + 2 * padding[1]
    expected_fill_count = 1 if "header" in style_slot or "footer" in style_slot else 2
    fill_segs = [
        seg
        for seg in fast_segs
        if seg.text == " " * expected_width
        and seg.style is not None
        and seg.style.link == "https://example.com/exact"
    ]
    non_fill_segs = [
        seg
        for seg in fast_segs
        if seg.text != " " * expected_width
        and seg.style is not None
        and seg.style.link == "https://example.com/exact"
    ]
    assert len(fill_segs) == expected_fill_count
    assert non_fill_segs
    assert all(type(seg.style) is Style for seg in fill_segs)
    fill_ids = {seg.style._link_id for seg in fill_segs if seg.style is not None}
    non_fill_ids = {
        seg.style._link_id for seg in non_fill_segs if seg.style is not None
    }
    assert len(fill_ids) == 1
    assert "" not in fill_ids
    assert exact_style._link_id not in non_fill_ids
    if style_slot.startswith("column."):
        assert non_fill_ids == fill_ids
    else:
        assert fill_ids < non_fill_ids
        assert len(non_fill_ids) == 2


def test_table_vertical_align_link_style_mixed_operands_and_overrides() -> None:
    """Custom renderable .vertical overrides and Table.get_row_style with linked Style match slow path."""

    class _VerticalOverrideRenderable:
        def __init__(self, text: str, vertical: VerticalAlignMethod) -> None:
            self._text = text
            self.vertical = vertical

        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            yield Segment(self._text)

        def __rich_measure__(
            self, console: Console, options: ConsoleOptions
        ) -> Measurement:
            return Measurement(len(self._text), len(self._text))

    class _CustomRowStyleFast(Table):
        def __init__(self, row_style: Style) -> None:
            super().__init__(box=box.SQUARE, padding=(0, 1))
            self._custom_row_style = row_style

        def get_row_style(self, console: Console, index: int) -> StyleType:
            return self._custom_row_style

    class _CustomRowStyleSlow(_SlowPathTable):
        def __init__(self, row_style: Style) -> None:
            super().__init__(box=box.SQUARE, padding=(0, 1))
            self._custom_row_style = row_style

        def get_row_style(self, console: Console, index: int) -> StyleType:
            return self._custom_row_style

    exact_link = Style(color="cyan", link="https://example.com/mixed")

    # 1. Custom renderable .vertical override with exact linked Style
    for vert in ("top", "middle", "bottom"):
        for pad in ((0, 0), (0, 1), (1, 1)):
            fast_v = Table(box=box.SQUARE, padding=pad)
            slow_v = _SlowPathTable(box=box.SQUARE, padding=pad)
            for tbl in (fast_v, slow_v):
                tbl.add_column("H1", style=exact_link, vertical="top")
                tbl.add_column("H2")
                tbl.add_row(_VerticalOverrideRenderable("X", vert), "A\nB\nC")
            _assert_fast_matches_slow_segments_and_ansi(fast_v, slow_v)

    # 2. Custom Table.get_row_style returning exact linked Style
    fast_g = _CustomRowStyleFast(exact_link)
    slow_g = _CustomRowStyleSlow(exact_link)
    for tbl in (fast_g, slow_g):
        tbl.add_column("H1", vertical="bottom")
        tbl.add_column("H2")
        tbl.add_row("D1", "A\nB\nC")
    segs_g, _ = _assert_fast_matches_slow_segments_and_ansi(fast_g, slow_g)
    fill_g = [
        seg
        for seg in segs_g
        if seg.text == "    "
        and seg.style is not None
        and seg.style.link == exact_link.link
    ]
    assert len(fill_g) == 2
    assert all(type(seg.style) is Style for seg in fill_g)


def _assert_fast_matches_slow_measure_and_render(
    fast: Table, slow: _SlowPathTable, width: int
) -> tuple[Measurement, list[str]]:
    """Assert fast Table and _SlowPathTable match on measure, direct column measure, and render."""
    con = _make_console(width)
    for fcol, scol in zip(fast.columns, slow.columns):
        assert fast._measure_column(con, con.options, fcol) == slow._measure_column(
            con, con.options, scol
        )
    fast_raw = fast.__rich_measure__(con, con.options)
    slow_raw = slow.__rich_measure__(con, con.options)
    assert fast_raw == slow_raw

    fast_measured = Measurement.get(con, con.options, fast)
    slow_measured = Measurement.get(con, con.options, slow)
    assert fast_measured == slow_measured

    if width >= 1:
        _assert_fast_matches_slow_segments_and_ansi(fast, slow, width=width)
        lines = _render_lines(fast, width)
    else:
        lines = []
    return fast_measured, lines


def test_table_measure_column_subtracts_padding_for_cjk_width_sensitive_renderables() -> (
    None
):
    """Fast-path _measure_column subtracts padding_width and matches _SlowPathTable without bloat."""
    data = {"键甲": "值甲", "键乙": "值乙"}  # single-line=32, wrapped=19
    data_emoji = {
        "状态 🚀": "正常 👍🏽",
        "地区 🇺🇸": "東京",
    }  # single-line=41, wrapped=25

    # 1. Direct Pretty in Table at exact padding boundary (w=34, 35 wrap to 19+2+2=23; w=36 fits 32+2+2=36)
    for width, expected_w in ((34, 23), (35, 23), (36, 36)):
        fast = Table(box=box.SQUARE)
        slow = _SlowPathTable(box=box.SQUARE)
        for tbl in (fast, slow):
            tbl.add_column("结构")
            tbl.add_row(Pretty(data))
        measured, lines = _assert_fast_matches_slow_measure_and_render(
            fast, slow, width
        )
        assert measured == Measurement(expected_w, expected_w)
        assert lines
        assert all(cell_len(line) == expected_w for line in lines)

    # 2. Emoji/skin-tone/flag Pretty at exact padding boundary (single-line=41 -> w=43,44 wrap to 25+4=29; w=45 fits)
    for width, expected_w in ((43, 29), (44, 29), (45, 45)):
        fast_e = Table(box=box.SQUARE)
        slow_e = _SlowPathTable(box=box.SQUARE)
        for tbl in (fast_e, slow_e):
            tbl.add_column("节点 🚀")
            tbl.add_row(Pretty(data_emoji))
        measured_e, lines_e = _assert_fast_matches_slow_measure_and_render(
            fast_e, slow_e, width
        )
        assert measured_e == Measurement(expected_w, expected_w)
        assert all(cell_len(line) == expected_w for line in lines_e)
        for line in lines_e:
            assert not line.startswith(DANGLING_PREFIXES)

    # 3. Padding.indent(Pretty), Align(Pretty), Panel.fit(Pretty), Tree(Pretty), Nested Table(Pretty)
    def _make_tree() -> Tree:
        tree = Tree("根节点 🚀")
        tree.add(Pretty(data))
        return tree

    def _make_inner_table(slow_mode: bool) -> Table:
        inner = _SlowPathTable(box=box.SQUARE) if slow_mode else Table(box=box.SQUARE)
        inner.add_column("项")
        inner.add_row(Pretty(data))
        return inner

    # Width chosen so full options.max_width fits single-line, but subtracting table padding (2) forces wrap
    cases: list[
        tuple[
            Callable[[], RenderableType],
            Callable[[], RenderableType],
            int,
            int,
        ]
    ] = [
        # Padding.indent(Pretty, 4): single=36, wrapped=23; table borders+pad=4 -> w=39 wraps to 27, w=40 fits
        (
            lambda: Padding.indent(Pretty(data), 4),
            lambda: Padding.indent(Pretty(data), 4),
            39,
            27,
        ),
        # Align.center(Pretty): single=32, wrapped=19; table borders+pad=4 -> w=35 wraps to 23
        (
            lambda: Align.center(Pretty(data)),
            lambda: Align.center(Pretty(data)),
            35,
            23,
        ),
        # Panel.fit(Pretty): single=36, wrapped=23; table borders+pad=4 -> w=39 wraps to 27
        (
            lambda: Panel.fit(Pretty(data), box=box.SQUARE),
            lambda: Panel.fit(Pretty(data), box=box.SQUARE),
            39,
            27,
        ),
        # Tree(Pretty): Tree measures child at inner width; w=35 -> inner=31<32 wraps to 19+4+4=27 (not 35)
        (_make_tree, _make_tree, 35, 27),
        # Nested Table(Pretty): inner single=36, wrapped=23; outer borders+pad=4 -> w=39 wraps to 27
        (
            lambda: _make_inner_table(False),
            lambda: _make_inner_table(True),
            39,
            27,
        ),
    ]
    for make_fast_cell, make_slow_cell, width, expected_w in cases:
        fast_c = Table(box=box.SQUARE)
        slow_c = _SlowPathTable(box=box.SQUARE)
        fast_c.add_column("容器")
        slow_c.add_column("容器")
        fast_c.add_row(make_fast_cell())
        slow_c.add_row(make_slow_cell())
        measured_c, lines_c = _assert_fast_matches_slow_measure_and_render(
            fast_c, slow_c, width
        )
        assert measured_c == Measurement(expected_w, expected_w)
        assert all(cell_len(line) == expected_w for line in lines_c)


def test_table_measure_column_respects_column_max_width_fast_and_slow() -> None:
    """Both fast and slow _measure_column clamp measurement width to column.max_width without bloat."""
    data_short = {"键甲": "值甲", "键乙": "值乙"}  # single-line=32, wrapped=19
    data_long = {
        "城市": "北京",
        "状态": "运行中",
        "版本": "v2.1",
    }  # single-line=45, wrapped=21

    # 1. Column(max_width=24) with Pretty: wraps inside 24 to 19 (+2 pad = 21), NOT clamped to 24+2=26
    for payload, expected_col_w, expected_total in (
        (data_short, 21, 32),  # 8 ("节点一"+2) + 21 + 3 borders = 32 (not 37)
        (data_long, 23, 34),  # 8 + 23 + 3 borders = 34 (not 37)
    ):
        fast = Table(box=box.SQUARE)
        slow = _SlowPathTable(box=box.SQUARE)
        for tbl in (fast, slow):
            tbl.add_column("名称")
            tbl.add_column("配置", max_width=24)
            tbl.add_row("节点一", Pretty(payload))
        measured, lines = _assert_fast_matches_slow_measure_and_render(fast, slow, 80)
        assert measured == Measurement(expected_total, expected_total)
        assert all(cell_len(line) == expected_total for line in lines)
        con = _make_console(80)
        assert fast._measure_column(con, con.options, fast.columns[1]) == Measurement(
            expected_col_w, expected_col_w
        )
        assert slow._measure_column(con, con.options, slow.columns[1]) == Measurement(
            expected_col_w, expected_col_w
        )

    # 2. Column(max_width=28) with Padding/Align/Panel.fit/Tree/Nested Table
    def _make_nested(is_slow: bool) -> Table:
        inner = _SlowPathTable(box=box.SQUARE) if is_slow else Table(box=box.SQUARE)
        inner.add_column("项")
        inner.add_row(Pretty(data_short))
        return inner

    def _make_tree() -> Tree:
        tree = Tree("根")
        tree.add(Pretty(data_short))
        return tree

    wrapped_cases: list[
        tuple[Callable[[], RenderableType], Callable[[], RenderableType], int]
    ] = [
        (
            lambda: Padding.indent(Pretty(data_short), 4),
            lambda: Padding.indent(Pretty(data_short), 4),
            27,  # wrapped 19 + 4 indent + 2 pad + 2 borders = 27 (not 32)
        ),
        (
            lambda: Align.right(Pretty(data_short)),
            lambda: Align.right(Pretty(data_short)),
            23,  # wrapped 19 + 2 pad + 2 borders = 23 (not 32)
        ),
        (
            lambda: Panel.fit(Pretty(data_short), box=box.SQUARE),
            lambda: Panel.fit(Pretty(data_short), box=box.SQUARE),
            27,  # wrapped 19 + 4 panel + 2 pad + 2 borders = 27 (not 32)
        ),
        (_make_tree, _make_tree, 27),
        (lambda: _make_nested(False), lambda: _make_nested(True), 27),
    ]
    for make_f, make_s, expected_w in wrapped_cases:
        fast_w = Table(box=box.SQUARE)
        slow_w = _SlowPathTable(box=box.SQUARE)
        fast_w.add_column("内容", max_width=28)
        slow_w.add_column("内容", max_width=28)
        fast_w.add_row(make_f())
        slow_w.add_row(make_s())
        measured_w, lines_w = _assert_fast_matches_slow_measure_and_render(
            fast_w, slow_w, 80
        )
        assert measured_w == Measurement(expected_w, expected_w)
        assert all(cell_len(line) == expected_w for line in lines_w)

    # 3. Edge constraints: max_width=0, min_width > max_width, fixed column.width, padding >= max_width
    for padding in ((0, 1), (0, 0), (1, 0), (0, 2)):
        for col_width, col_min_w, col_max_w in (
            (None, None, 0),
            (None, 15, 10),
            (8, None, 4),
        ):
            for width in (0, 1, 2, 3, 4, 5, 20, 50):
                fast_e = Table(box=box.SQUARE, padding=padding)
                slow_e = _SlowPathTable(box=box.SQUARE, padding=padding)
                for tbl in (fast_e, slow_e):
                    tbl.add_column(
                        "列",
                        width=col_width,
                        min_width=col_min_w,
                        max_width=col_max_w,
                    )
                    tbl.add_row(Pretty(data_short))
                _assert_fast_matches_slow_measure_and_render(fast_e, slow_e, width)


def test_table_rich_measure_nested_pretty_matches_upstream_parity() -> None:
    """Table.__rich_measure__ with nested Pretty matches upstream sum(widths) semantics and fast/slow parity."""
    data = {"键甲": "值甲", "键乙": "值乙"}  # single-line=32, wrapped=19

    def _build_inner(slow_mode: bool = False) -> Table:
        inner = _SlowPathTable(box=box.SQUARE) if slow_mode else Table(box=box.SQUARE)
        inner.add_column("节点名称说明")
        inner.add_column("配置详情")
        inner.add_row(
            "北京生产集群主力节点", Pretty(data)
        )  # col0=22, col1=21 (wrapped) or 34
        return inner

    # 1. Panel.fit(2-col CJK + Pretty Table) across w=50..63 matches upstream Table.__rich_measure__
    for console_w, expected_inner_w, expected_panel_w in (
        (50, 46, 50),
        (54, 50, 54),
        (56, 52, 56),
        (58, 54, 58),
        (60, 56, 60),
        (62, 58, 62),
        (63, 59, 63),
    ):
        inner = _build_inner(False)
        inner_slow = _build_inner(True)
        inner_con = _make_console(console_w - 4)
        assert Measurement.get(inner_con, inner_con.options, inner) == Measurement(
            expected_inner_w, expected_inner_w
        )
        assert Measurement.get(inner_con, inner_con.options, inner_slow) == Measurement(
            expected_inner_w, expected_inner_w
        )

        panel = Panel.fit(inner, box=box.SQUARE)
        panel_con = _make_console(console_w)
        panel_m = Measurement.get(panel_con, panel_con.options, panel)
        assert panel_m == Measurement(expected_panel_w, expected_panel_w)

        panel_con.print(panel)
        panel_lines = panel_con.export_text(styles=False).splitlines()
        assert panel_lines
        assert all(cell_len(line) == expected_panel_w for line in panel_lines)

    # 2. Nested 2-col CJK + Pretty Table inside outer Table matches upstream parity and fast-vs-slow parity
    for outer_w, expected_outer_w in (
        (58, 58),
        (64, 64),
        (68, 68),
        (72, 70),  # col0=6 + col1=(59+2=61) + 3 borders = 70
    ):
        outer_fast = Table(box=box.SQUARE)
        outer_slow = _SlowPathTable(box=box.SQUARE)
        outer_fast.add_column("分组")
        outer_fast.add_column("子表")
        outer_fast.add_row("华北", _build_inner(False))
        outer_slow.add_column("分组")
        outer_slow.add_column("子表")
        outer_slow.add_row("华北", _build_inner(True))

        measured_o, lines_o = _assert_fast_matches_slow_measure_and_render(
            outer_fast, outer_slow, outer_w
        )
        assert measured_o == Measurement(expected_outer_w, expected_outer_w)
        assert all(cell_len(line) == expected_outer_w for line in lines_o)

    # 3. Table(min_width=...), Table(width=...), and Table(expand=True) contracts match upstream parity
    for min_w, fixed_w, expand, width, expected_m, expected_render_w in (
        (52, None, False, 58, Measurement(58, 58), 52),
        (None, 52, False, 58, Measurement(52, 52), 52),
        (None, None, True, 54, Measurement(54, 54), 54),
    ):
        fast_opt = Table(box=box.SQUARE, min_width=min_w, width=fixed_w, expand=expand)
        slow_opt = _SlowPathTable(
            box=box.SQUARE, min_width=min_w, width=fixed_w, expand=expand
        )
        for tbl in (fast_opt, slow_opt):
            tbl.add_column("节点名称说明")
            tbl.add_column("配置详情")
            tbl.add_row("北京生产集群主力节点", Pretty(data))
        measured_opt, lines_opt = _assert_fast_matches_slow_measure_and_render(
            fast_opt, slow_opt, width
        )
        assert measured_opt == expected_m
        assert all(cell_len(line) == expected_render_w for line in lines_opt)


@pytest.mark.parametrize(
    "padding", [(0, 0), (0, 1), (0, 2), (0, 3, 0, 1), (0, 1, 0, 3)]
)
@pytest.mark.parametrize("collapse_padding", [False, True])
@pytest.mark.parametrize("pad_edge", [True, False])
def test_table_fast_vs_slow_measure_and_render_parity_across_options(
    padding: PaddingDimensions,
    collapse_padding: bool,
    pad_edge: bool,
) -> None:
    """Zero fast-vs-slow measurement or render diffs across renderables, options, and narrow widths."""
    data = {"键甲": "值甲", "键乙": "值乙"}

    class _NoMeasureRenderable:
        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            yield Segment("x" * min(4, options.max_width))

    class _OptionsSensitiveRenderable:
        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            yield Segment("o" * min(3, options.max_width))

        def __rich_measure__(
            self, console: Console, options: ConsoleOptions
        ) -> Measurement:
            w = max(0, options.max_width)
            return Measurement(min(w, options.min_width, 3), min(w, 6))

    def _build_pair(
        cell_factory: Callable[[bool], RenderableType],
        *,
        col_max_width: int | None = None,
        col_width: int | None = None,
    ) -> tuple[Table, _SlowPathTable]:
        fast = Table(
            box=box.SQUARE,
            padding=padding,
            collapse_padding=collapse_padding,
            pad_edge=pad_edge,
        )
        slow = _SlowPathTable(
            box=box.SQUARE,
            padding=padding,
            collapse_padding=collapse_padding,
            pad_edge=pad_edge,
        )
        for is_slow, tbl in ((False, fast), (True, slow)):
            tbl.add_column("键", width=col_width)
            tbl.add_column("值", max_width=col_max_width)
            tbl.add_row("中文", cell_factory(is_slow))
        return fast, slow

    def _make_nested(is_slow: bool) -> Table:
        inner = _SlowPathTable(box=box.SQUARE) if is_slow else Table(box=box.SQUARE)
        inner.add_column("子")
        inner.add_row(Pretty(data))
        return inner

    def _make_tree(_is_slow: bool) -> Tree:
        tree = Tree("根 🚀")
        tree.add(Pretty(data))
        return tree

    factories: tuple[Callable[[bool], RenderableType], ...] = (
        lambda _s: Pretty(data),
        _make_nested,
        lambda _s: Padding(Pretty(data), (0, 2), expand=False),
        lambda _s: Align.center(Pretty(data)),
        lambda _s: Panel.fit(Pretty(data), box=box.SQUARE),
        _make_tree,
        lambda _s: _NoMeasureRenderable(),
        lambda _s: _OptionsSensitiveRenderable(),
    )

    for factory in factories:
        for col_max_width, col_width in ((None, None), (24, None), (None, 6)):
            for width in (1, 2, 3, 4, 12, 34, 42, 58):
                fast, slow = _build_pair(
                    factory, col_max_width=col_max_width, col_width=col_width
                )
                _assert_fast_matches_slow_measure_and_render(fast, slow, width)


def test_table_ascii_measure_avoids_options_update_width_overhead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plain ASCII Table column measurement avoids ConsoleOptions.update_width allocations."""
    console = _make_console(width=120)
    table = Table(box=box.SQUARE)
    table.add_column("ID", justify="right", no_wrap=True)
    table.add_column("Service")
    table.add_column("Message")
    for idx in range(50):
        table.add_row(str(idx), "auth-api", f"request={idx:04d} status=200 ok")

    opts = console.options.update_width(120 - table._extra_width)
    update_calls = 0
    orig_update_width = ConsoleOptions.update_width

    def _counted_update_width(self: ConsoleOptions, width: int) -> ConsoleOptions:
        nonlocal update_calls
        update_calls += 1
        return orig_update_width(self, width)

    monkeypatch.setattr(ConsoleOptions, "update_width", _counted_update_width)
    widths = table._calculate_column_widths(console, opts)
    assert widths == [4, 10, 28]
    assert update_calls == 0


def test_table_rich_measure_expand_ratio_preserves_unclamped_width() -> None:
    """Table(expand=True) with column ratio preserves true content width instead of clamping to ratio share."""
    # 1. t1: unequal ratio=1,3 at w=40 -> main Measurement(29, 29), Panel.fit(t1) -> 33
    t1_fast = Table(box=box.SQUARE, expand=True)
    t1_slow = _SlowPathTable(box=box.SQUARE, expand=True)
    for tbl in (t1_fast, t1_slow):
        tbl.add_column("A", ratio=1)
        tbl.add_column("B", ratio=3)
        tbl.add_row("A" * 20, "BB")

    t1_m, t1_lines = _assert_fast_matches_slow_measure_and_render(t1_fast, t1_slow, 40)
    assert t1_m == Measurement(29, 29)
    assert t1_lines and all(cell_len(line) == 40 for line in t1_lines)

    panel_con = _make_console(40)
    panel = Panel.fit(t1_fast, box=box.SQUARE)
    assert Measurement.get(panel_con, panel_con.options, panel) == Measurement(33, 33)
    panel_con.print(panel)
    panel_lines = panel_con.export_text(styles=False).splitlines()
    assert panel_lines and all(cell_len(line) == 33 for line in panel_lines)

    # 2. Equal ratio=1,1 (t_eq1 & t_eq2): symmetric Measurement(33, 33), not shrunk to 26/25
    for row in (("A" * 24, "BB"), ("BB", "B" * 24)):
        eq_fast = Table(box=box.SQUARE, expand=True)
        eq_slow = _SlowPathTable(box=box.SQUARE, expand=True)
        for tbl in (eq_fast, eq_slow):
            tbl.add_column("A", ratio=1)
            tbl.add_column("B", ratio=1)
            tbl.add_row(*row)
        eq_m, eq_lines = _assert_fast_matches_slow_measure_and_render(
            eq_fast, eq_slow, 40
        )
        assert eq_m == Measurement(33, 33)
        assert eq_lines and all(cell_len(line) == 40 for line in eq_lines)

    # 3. CJK + emoji with ratio=1,3 inside Panel.fit and nested outer Table
    def _populate_cjk_ratio(tbl: Table) -> None:
        tbl.add_column("节点", ratio=1)
        tbl.add_column("状态", ratio=3)
        tbl.add_row("北京生产集群主力节点🚀", "正常 👍🏽")

    # col0=(24, 24), col1=(6, 9) (space-separated "正常"+"👍🏽"), borders=3 -> Measurement(33, 36)
    cjk_fast = Table(box=box.SQUARE, expand=True)
    cjk_slow = _SlowPathTable(box=box.SQUARE, expand=True)
    _populate_cjk_ratio(cjk_fast)
    _populate_cjk_ratio(cjk_slow)
    cjk_m, cjk_lines = _assert_fast_matches_slow_measure_and_render(
        cjk_fast, cjk_slow, 44
    )
    assert cjk_m == Measurement(33, 36)
    assert cjk_lines and all(cell_len(line) == 44 for line in cjk_lines)

    cjk_panel_con = _make_console(44)
    cjk_panel_inner = Table(box=box.SQUARE, expand=True)
    _populate_cjk_ratio(cjk_panel_inner)
    cjk_panel = Panel.fit(cjk_panel_inner, box=box.SQUARE)
    assert Measurement.get(
        cjk_panel_con, cjk_panel_con.options, cjk_panel
    ) == Measurement(40, 40)
    cjk_panel_con.print(cjk_panel)
    cjk_panel_lines = cjk_panel_con.export_text(styles=False).splitlines()
    assert cjk_panel_lines and all(cell_len(line) == 40 for line in cjk_panel_lines)
    assert all(not line.startswith(DANGLING_PREFIXES) for line in cjk_panel_lines)

    outer_fast = Table(box=box.SQUARE)
    outer_slow = _SlowPathTable(box=box.SQUARE)
    for is_slow, outer in ((False, outer_fast), (True, outer_slow)):
        inner_tbl: Table = (
            _SlowPathTable(box=box.SQUARE, expand=True)
            if is_slow
            else Table(box=box.SQUARE, expand=True)
        )
        _populate_cjk_ratio(inner_tbl)
        outer.add_column("区域")
        outer.add_column("详情")
        outer.add_row("华北", inner_tbl)
    # outer col0=(6, 6), outer col1=(33+2, 36+2)=(35, 38), outer borders=3 -> Measurement(44, 47)
    outer_m, outer_lines = _assert_fast_matches_slow_measure_and_render(
        outer_fast, outer_slow, 52
    )
    assert outer_m == Measurement(44, 47)
    assert outer_lines and all(cell_len(line) == 47 for line in outer_lines)

    # 4. CJK + Pretty with expand=True and ratio=1,3 across w=40..70 maintains fast-vs-slow parity
    data = {"键甲": "值甲", "键乙": "值乙"}
    for width in (40, 46, 50, 54, 58, 62, 66, 70):
        pf = Table(box=box.SQUARE, expand=True)
        ps = _SlowPathTable(box=box.SQUARE, expand=True)
        for tbl in (pf, ps):
            tbl.add_column("节点名称说明", ratio=1)
            tbl.add_column("配置详情", ratio=3)
            tbl.add_row("北京生产集群主力节点", Pretty(data))
        pm, plines = _assert_fast_matches_slow_measure_and_render(pf, ps, width)
        assert pm == Measurement(min(59, width), min(59, width))
        assert plines and all(cell_len(line) == width for line in plines)


def test_table_rich_measure_collapsed_preserves_true_minimum_and_table_width() -> None:
    """Collapsed Table.__rich_measure__ preserves true word minimum without artificial column clamping."""
    # 1. t2: plain collapsed table at w=40 -> raw (28, 58), clamped (28, 40)
    t2_fast = Table(box=box.SQUARE)
    t2_slow = _SlowPathTable(box=box.SQUARE)
    for tbl in (t2_fast, t2_slow):
        tbl.add_column("A")
        tbl.add_column("B")
        tbl.add_row("Supercalifragilistic", "a b c d e f g h i j k l m n o p")

    con40 = _make_console(40)
    assert t2_fast.__rich_measure__(con40, con40.options) == Measurement(28, 58)
    t2_m, t2_lines = _assert_fast_matches_slow_measure_and_render(t2_fast, t2_slow, 40)
    assert t2_m == Measurement(28, 40)
    assert t2_lines and all(cell_len(line) == 40 for line in t2_lines)

    # 2. t3: collapsed table at w=15 -> raw (15, 24), clamped (15, 15)
    t3_fast = Table(box=box.SQUARE)
    t3_slow = _SlowPathTable(box=box.SQUARE)
    for tbl in (t3_fast, t3_slow):
        tbl.add_column("A")
        tbl.add_column("B")
        tbl.add_row("Hello World", "Foo Bar")

    con15 = _make_console(15)
    assert t3_fast.__rich_measure__(con15, con15.options) == Measurement(15, 24)
    t3_m, t3_lines = _assert_fast_matches_slow_measure_and_render(t3_fast, t3_slow, 15)
    assert t3_m == Measurement(15, 15)
    assert t3_lines and all(cell_len(line) == 15 for line in t3_lines)

    # 3. CJK + emoji mixed collapsed minimum (col0 unbreakable CJK=20+2=22, col1 min word=2+2=4, borders=3 -> 29)
    cjk_fast = Table(box=box.SQUARE)
    cjk_slow = _SlowPathTable(box=box.SQUARE)
    for tbl in (cjk_fast, cjk_slow):
        tbl.add_column("名")
        tbl.add_column("项")
        tbl.add_row("北京生产集群主力节点", "中 文 测 试 表 格 对 齐 🚀 👍🏽 🇺🇸")

    cjk_m, cjk_lines = _assert_fast_matches_slow_measure_and_render(
        cjk_fast, cjk_slow, 36
    )
    assert cjk_m == Measurement(29, 36)
    assert cjk_lines and all(cell_len(line) == 36 for line in cjk_lines)

    # 4. Table(width=W) collapsed minimum (both plain and with column ratio)
    tw_fast = Table(box=box.SQUARE, width=32)
    tw_slow = _SlowPathTable(box=box.SQUARE, width=32)
    for tbl in (tw_fast, tw_slow):
        tbl.add_column("A")
        tbl.add_column("B")
        tbl.add_row("Supercalifragilistic", "a b c d e f g h i j k l m n o p")

    tw_m, tw_lines = _assert_fast_matches_slow_measure_and_render(tw_fast, tw_slow, 50)
    assert tw_m == Measurement(28, 32)
    assert tw_lines and all(cell_len(line) == 32 for line in tw_lines)

    twr_fast = Table(box=box.SQUARE, width=40)
    twr_slow = _SlowPathTable(box=box.SQUARE, width=40)
    for tbl in (twr_fast, twr_slow):
        tbl.add_column("A", ratio=1)
        tbl.add_column("B", ratio=3)
        tbl.add_row("A" * 20, "BB")

    twr_m, twr_lines = _assert_fast_matches_slow_measure_and_render(
        twr_fast, twr_slow, 50
    )
    assert twr_m == Measurement(29, 40)
    assert twr_lines and all(cell_len(line) == 40 for line in twr_lines)

    # 5. Negative padding (fixed & flexible columns, collapsed & non-collapsed) maintains parity
    for pad in ((0, -3), (-1, -2)):
        for width in (8, 30):
            nf = Table(box=box.SQUARE, padding=pad)
            ns = _SlowPathTable(box=box.SQUARE, padding=pad)
            for tbl in (nf, ns):
                tbl.add_column("A", width=2)
                tbl.add_column("B")
                tbl.add_row("hi", "hello world")
            _assert_fast_matches_slow_measure_and_render(nf, ns, width)

    # 6. available_width == 0 with ratio+expand (final_total_width > available_width) still probes zero-collapsed columns
    za_fast = Table(box=box.SQUARE, width=0, expand=True, padding=(1, 1))
    za_slow = _SlowPathTable(box=box.SQUARE, width=0, expand=True, padding=(1, 1))
    for tbl in (za_fast, za_slow):
        tbl.add_column("A", width=12, ratio=1)
        tbl.add_column("B", width=6, ratio=2)
        tbl.add_row("hello", "world")
    za_con = _make_console(20)
    assert za_fast.__rich_measure__(za_con, za_con.options) == Measurement(9, 0)
    _assert_fast_matches_slow_measure_and_render(za_fast, za_slow, 20)


def test_table_rich_measure_honors_calculate_column_widths_override() -> None:
    """Subclass override of _calculate_column_widths is still invoked by __rich_measure__."""

    class _CustomWidthsTable(Table):
        def __init__(self, custom_widths: list[int]) -> None:
            super().__init__(box=box.SQUARE)
            self._custom_widths = custom_widths
            self.calc_calls = 0

        def _calculate_column_widths(
            self, console: Console, options: ConsoleOptions
        ) -> list[int]:
            self.calc_calls += 1
            return list(self._custom_widths)

    con = _make_console(50)
    sub = _CustomWidthsTable([4, 4])
    sub.add_column("A")
    sub.add_column("B")
    sub.add_row("1234567890", "abcdefghij")

    sub_m = sub.__rich_measure__(con, con.options)
    assert sub.calc_calls == 1
    # sum([4, 4]) = 8 -> each column measured at 8 -> (8, 8) + (8, 8) + 3 borders = (19, 19)
    assert sub_m == Measurement(19, 19)


def test_table_rich_measure_width_dependent_uncollapsed_zero_collapse_and_mixed_column() -> (
    None
):
    """Uncollapsed width-dependent cells, zero-collapsed nested tables, mixed Pretty+text, and _measure_column overrides."""
    # 1. Uncollapsed Pretty(margin=10): re-measures at final_total_width (32) -> wraps to 11 (+2 borders = 13)
    data_ascii = {"a": 1, "b": 2, "c": 3, "d": 4}
    pm_fast = Table(box=box.SQUARE, padding=(0, 0), show_header=False)
    pm_slow = _SlowPathTable(box=box.SQUARE, padding=(0, 0), show_header=False)
    for tbl in (pm_fast, pm_slow):
        tbl.add_column()
        tbl.add_row(Pretty(data_ascii, margin=10))
    pm_m, _ = _assert_fast_matches_slow_measure_and_render(pm_fast, pm_slow, 60)
    assert pm_m == Measurement(13, 13)

    panel_con = _make_console(60)
    panel = Panel.fit(pm_fast, box=box.SQUARE)
    assert Measurement.get(panel_con, panel_con.options, panel) == Measurement(17, 17)
    panel_con.print(panel)
    panel_lines = panel_con.export_text(styles=False).splitlines()
    assert panel_lines and all(cell_len(line) == 17 for line in panel_lines)

    # 2. Uncollapsed nested borderless table with leading empty col re-measures at final_total_width
    def _make_leading_empty_nested(is_slow: bool) -> Table:
        inner = (
            _SlowPathTable(box=None, padding=0, show_header=False)
            if is_slow
            else Table(box=None, padding=0, show_header=False)
        )
        inner.add_column()
        inner.add_column()
        inner.add_row("", "hello")
        return inner

    ec_fast = Table(box=box.SQUARE, padding=(0, 0), show_header=False)
    ec_slow = _SlowPathTable(box=box.SQUARE, padding=(0, 0), show_header=False)
    ec_fast.add_column()
    ec_fast.add_row(_make_leading_empty_nested(False))
    ec_slow.add_column()
    ec_slow.add_row(_make_leading_empty_nested(True))
    ec_m, _ = _assert_fast_matches_slow_measure_and_render(ec_fast, ec_slow, 40)
    assert ec_m == Measurement(6, 6)

    # 3. Collapsed eff_w == 0 column containing nested table that returns (0, 0) at w=1 must not drop col 1
    zc_fast = Table(box=box.SQUARE, padding=(0, 0), show_header=False)
    zc_slow = _SlowPathTable(box=box.SQUARE, padding=(0, 0), show_header=False)
    for is_slow, tbl in ((False, zc_fast), (True, zc_slow)):
        tbl.add_column(no_wrap=True)
        tbl.add_column(no_wrap=False)
        tbl.add_row("a b c d e f g h i j", _make_leading_empty_nested(is_slow))
    con22 = _make_console(22)
    assert zc_fast.__rich_measure__(con22, con22.options) == Measurement(9, 27)
    zc_m, _ = _assert_fast_matches_slow_measure_and_render(zc_fast, zc_slow, 22)
    assert zc_m == Measurement(9, 22)

    # 4. Mixed Pretty + wrappable text in same collapsed column matches upstream Table.__rich_measure__
    data_cjk = {"键甲": "值甲", "键乙": "值乙"}
    mix_fast = Table(box=box.SQUARE)
    mix_slow = _SlowPathTable(box=box.SQUARE)
    for tbl in (mix_fast, mix_slow):
        tbl.add_column("节点名称说明")
        tbl.add_column("配置详情")
        tbl.add_row("北京生产集群主力节点", Pretty(data_cjk))
        tbl.add_row("短", "a b c d e f g h i j k l m n o")
    for width, expected_m in (
        (50, Measurement(50, 50)),
        (52, Measurement(52, 52)),
        (54, Measurement(54, 54)),
        (56, Measurement(56, 56)),
        (58, Measurement(58, 58)),
        (60, Measurement(59, 59)),
    ):
        got_m, _ = _assert_fast_matches_slow_measure_and_render(
            mix_fast, mix_slow, width
        )
        assert got_m == expected_m

    # 5. Subclass overriding _measure_column is honored both at final_total_width < 1 and uncollapsed
    class _CustomMeasureColumnTable(Table):
        def __init__(self, *, width: int | None = None) -> None:
            super().__init__(box=box.SQUARE, padding=(0, 0), width=width)
            self.seen_widths: list[int] = []

        def _measure_column(
            self, console: Console, options: ConsoleOptions, column: Column
        ) -> Measurement:
            self.seen_widths.append(options.max_width)
            if options.max_width == 0:
                return Measurement(1, 1)
            return Measurement(min(options.max_width, 7), min(options.max_width, 7))

    con20 = _make_console(20)
    cmc_zero = _CustomMeasureColumnTable(width=0)
    cmc_zero.add_column("A")
    cmc_zero.add_row("x")
    assert cmc_zero.__rich_measure__(con20, con20.options) == Measurement(3, 0)
    assert 0 in cmc_zero.seen_widths

    cmc_uncoll = _CustomMeasureColumnTable()
    cmc_uncoll.add_column("A")
    cmc_uncoll.add_row("x")
    assert cmc_uncoll.__rich_measure__(con20, con20.options) == Measurement(9, 9)
    assert cmc_uncoll.seen_widths == [18, 7]


@pytest.mark.parametrize("padding", [(0, 0), (0, 1), (1, 1)])
def test_table_custom_console_render_lines_override_shapes_cells_and_borders(
    padding: PaddingDimensions,
) -> None:
    """Overridden Console.render_lines falls back to set_shape so borders stay intact."""

    def _make_pair(
        *, show_header: bool = False, show_footer: bool = False
    ) -> tuple[Table, _SlowPathTable]:
        fast = Table(
            box=box.SQUARE,
            padding=padding,
            show_header=show_header,
            show_footer=show_footer,
        )
        slow = _SlowPathTable(
            box=box.SQUARE,
            padding=padding,
            show_header=show_header,
            show_footer=show_footer,
        )
        for tbl in (fast, slow):
            tbl.add_column("A", footer="FA", width=7, vertical="middle")
            tbl.add_column("B", footer="FB", width=4, vertical="bottom")
            tbl.add_row("x", "ok")
        return fast, slow

    def _assert_same_console_cls(
        console_cls: type[Console],
        *,
        show_header: bool = False,
        show_footer: bool = False,
    ) -> list[str]:
        fast, slow = _make_pair(show_header=show_header, show_footer=show_footer)
        con_fast = console_cls(
            file=io.StringIO(),
            width=40,
            height=40,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            markup=False,
            highlight=False,
            _environ={},
        )
        con_slow = console_cls(
            file=io.StringIO(),
            width=40,
            height=40,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            markup=False,
            highlight=False,
            _environ={},
        )
        fast_segs = list(con_fast.render(fast))
        slow_segs = list(con_slow.render(slow))
        assert fast_segs == slow_segs
        rendered_lines = [
            "".join(seg.text for seg in line) for line in Segment.split_lines(fast_segs)
        ]
        assert rendered_lines
        expected_width = cell_len(rendered_lines[0])
        assert all(cell_len(line) == expected_width for line in rendered_lines)
        return rendered_lines

    class _OversizedAsciiConsole(Console):
        def render_lines(
            self,
            renderable: RenderableType,
            options: ConsoleOptions | None = None,
            *,
            style: Style | None = None,
            pad: bool = True,
            new_lines: bool = False,
        ) -> list[list[Segment]]:
            return [[Segment("BLOWOUT_WAY_TOO_LONG_1234567890", style)]]

    class _OversizedWideCJKConsole(Console):
        def render_lines(
            self,
            renderable: RenderableType,
            options: ConsoleOptions | None = None,
            *,
            style: Style | None = None,
            pad: bool = True,
            new_lines: bool = False,
        ) -> list[list[Segment]]:
            return [[Segment("中文测试超长内容🚀", style)]]

    class _UndersizedMultiLineConsole(Console):
        def render_lines(
            self,
            renderable: RenderableType,
            options: ConsoleOptions | None = None,
            *,
            style: Style | None = None,
            pad: bool = True,
            new_lines: bool = False,
        ) -> list[list[Segment]]:
            if isinstance(renderable, Padding) and renderable.renderable == "x":
                return [[Segment("hi", style)], [Segment("中", style)]]
            if renderable == "x":
                return [[Segment("hi", style)], [Segment("中", style)]]
            return [[Segment("a", style)]]

    ascii_lines = _assert_same_console_cls(_OversizedAsciiConsole)
    assert "BLOWOUT_WAY_TOO_LONG" not in "\n".join(ascii_lines)
    cjk_lines = _assert_same_console_cls(
        _OversizedWideCJKConsole, show_header=True, show_footer=True
    )
    assert all(not line.startswith(DANGLING_PREFIXES) for line in cjk_lines)
    _assert_same_console_cls(_UndersizedMultiLineConsole, show_header=True)


def test_table_custom_console_render_and_get_style_overrides_bypass_direct_render() -> (
    None
):
    """Overridden Console.render and Console.get_style match slow-path Table._render."""

    # 1. Subclass overriding Console.render inspecting Padding wrapper
    class _InspectPaddingRenderConsole(Console):
        def render(
            self,
            renderable: RenderableType,
            options: ConsoleOptions | None = None,
        ) -> Iterable[Segment]:
            if isinstance(renderable, Padding):
                yield Segment("SAW_PADDING")
                return
            yield from super().render(renderable, options)

    fast_p = Table(box=box.SQUARE, padding=(0, 1), show_header=False)
    slow_p = _SlowPathTable(box=box.SQUARE, padding=(0, 1), show_header=False)
    for tbl in (fast_p, slow_p):
        tbl.add_column("A", width=7)
        tbl.add_column("B", width=4)
        tbl.add_row("x", "ok")

    con_p1 = _InspectPaddingRenderConsole(
        file=io.StringIO(),
        width=40,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )
    con_p2 = _InspectPaddingRenderConsole(
        file=io.StringIO(),
        width=40,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )
    segs_p1 = list(con_p1.render(fast_p))
    segs_p2 = list(con_p2.render(slow_p))
    assert segs_p1 == segs_p2
    assert "SAW_PADDI" in "".join(seg.text for seg in segs_p1)

    # 2. Subclass overriding Console.render that yields even when options.max_width < 1
    class _AlwaysYieldRenderConsole(Console):
        def render(
            self,
            renderable: RenderableType,
            options: ConsoleOptions | None = None,
        ) -> Iterable[Segment]:
            if renderable == "TRIGGER":
                yield Segment("XYZ")
                return
            yield from super().render(renderable, options)

    fast_z = Table(box=box.SQUARE, padding=(0, 1), show_header=False)
    slow_z = _SlowPathTable(box=box.SQUARE, padding=(0, 1), show_header=False)
    for tbl in (fast_z, slow_z):
        tbl.add_column("A")
        tbl.add_column("B")
        tbl.add_row("TRIGGER", "ok")

    con_z1 = _AlwaysYieldRenderConsole(
        file=io.StringIO(),
        width=5,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )
    con_z2 = _AlwaysYieldRenderConsole(
        file=io.StringIO(),
        width=5,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )
    assert list(con_z1.render(fast_z)) == list(con_z2.render(slow_z))

    # 3. Subclass Console.get_style (row_styles + cell styles)
    class _AlternatingStyleConsole(Console):
        def __init__(self) -> None:
            super().__init__(
                file=io.StringIO(),
                width=40,
                force_terminal=True,
                legacy_windows=False,
                color_system="truecolor",
                markup=False,
                highlight=False,
                _environ={},
            )
            self._tick = 0

        def get_style(
            self, name: StyleType, *, default: StyleType | None = None
        ) -> Style:
            if name == "row_tok":
                self._tick += 1
                return Style(bgcolor="red" if self._tick % 2 else "blue")
            return super().get_style(name, default=default)

    fast_gs = Table(
        box=box.SQUARE, padding=(0, 1), row_styles=["row_tok"], show_header=False
    )
    slow_gs = _SlowPathTable(
        box=box.SQUARE, padding=(0, 1), row_styles=["row_tok"], show_header=False
    )
    for tbl in (fast_gs, slow_gs):
        tbl.add_column("A", width=6)
        tbl.add_row("r0")
        tbl.add_row("r1")

    con_gs1 = _AlternatingStyleConsole()
    con_gs2 = _AlternatingStyleConsole()
    segs_gs1 = [
        seg
        for seg in fast_gs._render(con_gs1, con_gs1.options, [8])
        if isinstance(seg, Segment)
    ]
    segs_gs2 = [
        seg
        for seg in slow_gs._render(con_gs2, con_gs2.options, [8])
        if isinstance(seg, Segment)
    ]
    assert segs_gs1 == segs_gs2
    assert con_gs1._tick == 2
    assert con_gs2._tick == 2
    assert next(seg for seg in segs_gs1 if "r0" in seg.text).style == Style(
        bgcolor="red"
    )
    assert next(seg for seg in segs_gs1 if "r1" in seg.text).style == Style(
        bgcolor="blue"
    )


def test_table_direct_render_overflow_ignore_custom_renderables_and_narrow_widths_parity() -> (
    None
):
    """Unmodified Console direct-render matches slow path for overflow='ignore', custom oversized cells, links, and narrow widths."""

    class _OversizedRenderable:
        def __init__(self, text: str) -> None:
            self._text = text

        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            yield Segment(self._text)

        def __rich_measure__(
            self, console: Console, options: ConsoleOptions
        ) -> Measurement:
            return Measurement(1, 3)

    class _ControlOversizedRenderable:
        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            yield Segment("", control=[(ControlType.BELL,)])
            yield Segment("中文测试超长内容🚀")
            yield Segment("", control=[(ControlType.BELL,)])
            yield Segment("\n")
            yield Segment("AB")
            yield Segment("", control=[(ControlType.BELL,)])

        def __rich_measure__(
            self, console: Console, options: ConsoleOptions
        ) -> Measurement:
            return Measurement(2, 5)

    def _norm_segments(
        segments: list[Segment],
    ) -> list[tuple[str, object, object]]:
        seen_links: dict[str, int] = {}
        normalized: list[tuple[str, object, object]] = []
        for seg in segments:
            st = seg.style
            if st is not None and st.link:
                lid = seen_links.setdefault(st._link_id, len(seen_links))
                st_key: object = (
                    type(st),
                    st.color,
                    st.bgcolor,
                    st.bold,
                    st.italic,
                    st.link,
                    lid,
                )
            else:
                st_key = (type(st) if st is not None else None, st)
            normalized.append((seg.text, st_key, seg.control))
        return normalized

    # 1. overflow="ignore" (str, Text, CJK/emoji straddling clip boundary, padded & unpadded)
    for padding in ((0, 0), (0, 1), (1, 1)):
        for pad_edge in (True, False):
            for collapse_padding in (False, True):
                for cell_a in (
                    "X" * 30,
                    "中文测试超长内容🚀",
                    Text("X" * 30, overflow="ignore"),
                    Text("中文测试超长内容🚀", overflow="ignore", no_wrap=True),
                    _OversizedRenderable("X" * 30),
                    _OversizedRenderable("中文测试超长内容🚀"),
                    _ControlOversizedRenderable(),
                ):
                    fast = Table(
                        box=box.SQUARE,
                        padding=padding,
                        pad_edge=pad_edge,
                        collapse_padding=collapse_padding,
                        show_header=True,
                        show_footer=True,
                    )
                    slow = _SlowPathTable(
                        box=box.SQUARE,
                        padding=padding,
                        pad_edge=pad_edge,
                        collapse_padding=collapse_padding,
                        show_header=True,
                        show_footer=True,
                    )
                    for tbl in (fast, slow):
                        tbl.add_column(
                            "A",
                            footer="FA",
                            width=7,
                            overflow="ignore",
                            no_wrap=True,
                        )
                        tbl.add_column("B", footer="FB", vertical="bottom")
                        tbl.add_row(cell_a, "ok")

                    con1 = _make_console(40)
                    con2 = _make_console(40)
                    s1 = list(con1.render(fast))
                    s2 = list(con2.render(slow))
                    assert _norm_segments(s1) == _norm_segments(s2)
                    lines = [
                        "".join(seg.text for seg in line)
                        for line in Segment.split_lines(s1)
                    ]
                    assert lines
                    expected_w = cell_len(lines[0])
                    assert all(cell_len(line) == expected_w for line in lines)

    # 2. Direct _render across width=0, inner_width=0 (pad_left+pad_right >= width), links, Style objects
    for col_style in (
        "",
        "red",
        Style(color="cyan", link="https://example.com"),
        Style(color="green"),
    ):
        for padding in ((0, 0), (0, 1), (1, 1), (0, 2)):
            for widths in ([0, 5], [1, 5], [2, 5], [1, 1], [0, 0]):
                fast_n = Table(box=box.SQUARE, padding=padding, show_header=False)
                slow_n = _SlowPathTable(
                    box=box.SQUARE, padding=padding, show_header=False
                )
                for tbl in (fast_n, slow_n):
                    tbl.add_column("A", style=col_style, overflow="ignore")
                    tbl.add_column("B", style="blue")
                    tbl.add_row(_OversizedRenderable("中文测试超长内容🚀"), "ok")
                con_n1 = _make_console(30)
                con_n2 = _make_console(30)
                sn1 = [
                    seg
                    for seg in fast_n._render(con_n1, con_n1.options, widths)
                    if isinstance(seg, Segment)
                ]
                sn2 = [
                    seg
                    for seg in slow_n._render(con_n2, con_n2.options, widths)
                    if isinstance(seg, Segment)
                ]
                assert _norm_segments(sn1) == _norm_segments(sn2)

    # 3. pad_edge=False zeroing all 4 pads on a linked multi-line cell keeps exact OSC-8 link_id parity
    link_style = Style(color="cyan", link="https://example.com")
    fast_lp = Table(
        box=box.SQUARE,
        padding=(0, 1),
        pad_edge=False,
        show_header=False,
        show_edge=False,
    )
    slow_lp = _SlowPathTable(
        box=box.SQUARE,
        padding=(0, 1),
        pad_edge=False,
        show_header=False,
        show_edge=False,
    )
    for tbl in (fast_lp, slow_lp):
        tbl.add_column("A", width=5, style=link_style, overflow="fold")
        tbl.add_row("X" * 12)
    con_lp1 = _make_console(20)
    con_lp2 = _make_console(20)
    assert _norm_segments(list(con_lp1.render(fast_lp))) == _norm_segments(
        list(con_lp2.render(slow_lp))
    )


def _upstream_table_measure(
    table: Table, console: Console, options: ConsoleOptions
) -> Measurement:
    """Reference implementation of upstream Table.__rich_measure__."""
    if not table.columns:
        return Measurement(0, 0)
    max_width = options.max_width
    if table.width is not None:
        max_width = table.width
    if max_width < 0:
        return Measurement(0, 0)

    extra_width = table._extra_width
    max_width_sum = sum(
        table._calculate_column_widths(
            console, options.update_width(max_width - extra_width)
        )
    )
    measurements = [
        table._measure_column(console, options.update_width(max_width_sum), column)
        for column in table.columns
    ]
    minimum_width = (
        sum(measurement.minimum for measurement in measurements) + extra_width
    )
    maximum_width = (
        sum(measurement.maximum for measurement in measurements) + extra_width
        if table.width is None
        else table.width
    )
    measurement = Measurement(minimum_width, maximum_width)
    return measurement.clamp(table.min_width)


def test_table_rich_measure_collapsed_nested_columns_expand_true() -> None:
    """Collapsed Table(expand=True) with nested CJK Columns matches upstream width and Panel.fit size."""
    for table_box in (box.HEAVY_HEAD, box.SQUARE):
        table = Table("模块", "标签", expand=True, box=table_box)
        table.add_row("一二三四五", Columns(["中文一", "中文二", "中文三", "中文四"]))
        slow = _SlowPathTable("模块", "标签", expand=True, box=table_box)
        slow.add_row("一二三四五", Columns(["中文一", "中文二", "中文三", "中文四"]))

        con38 = _make_console(38)
        opts34 = con38.options.update_width(34)
        expected_raw = _upstream_table_measure(table, con38, opts34)
        assert expected_raw == Measurement(44, 44)
        assert table.__rich_measure__(con38, opts34) == expected_raw
        assert slow.__rich_measure__(con38, opts34) == expected_raw
        assert Measurement.get(con38, opts34, table) == Measurement(34, 34)
        assert Measurement.get(con38, opts34, slow) == Measurement(34, 34)

        panel = Panel.fit(table, box=box.SQUARE)
        assert Measurement.get(con38, con38.options, panel) == Measurement(38, 38)
        con38.print(panel)
        panel_lines = con38.export_text(styles=False).splitlines()
        assert panel_lines
        assert all(cell_len(line) == 38 for line in panel_lines)

    # Full width sweep 10..60 matches upstream and fast/slow parity
    for width in range(10, 61):
        fast_w = Table("模块", "标签", expand=True, box=box.SQUARE)
        fast_w.add_row("一二三四五", Columns(["中文一", "中文二", "中文三", "中文四"]))
        slow_w = _SlowPathTable("模块", "标签", expand=True, box=box.SQUARE)
        slow_w.add_row("一二三四五", Columns(["中文一", "中文二", "中文三", "中文四"]))
        con = _make_console(width)
        assert fast_w.__rich_measure__(con, con.options) == _upstream_table_measure(
            fast_w, con, con.options
        )
        assert slow_w.__rich_measure__(con, con.options) == _upstream_table_measure(
            slow_w, con, con.options
        )


def test_table_rich_measure_collapsed_nested_columns_expand_false() -> None:
    """Collapsed Table(expand=False) with nested CJK Columns re-measures at final_total_width like upstream."""
    table = Table("模块", "标签", expand=False, box=box.SQUARE)
    table.add_row("一二三四五", Columns(["中文一", "中文二", "中文三", "中文四"]))
    slow = _SlowPathTable("模块", "标签", expand=False, box=box.SQUARE)
    slow.add_row("一二三四五", Columns(["中文一", "中文二", "中文三", "中文四"]))

    # At max_width=34 (available_width=31), eff_w=19 (2 cols=15) < final_total_width=27 (3 cols=22)
    con38 = _make_console(38)
    opts34 = con38.options.update_width(34)
    expected_raw = _upstream_table_measure(table, con38, opts34)
    assert expected_raw == Measurement(37, 37)
    assert table.__rich_measure__(con38, opts34) == expected_raw
    assert slow.__rich_measure__(con38, opts34) == expected_raw
    assert Measurement.get(con38, opts34, table) == Measurement(34, 34)
    assert Measurement.get(con38, opts34, slow) == Measurement(34, 34)

    for width in range(10, 61):
        con = _make_console(width)
        expected = _upstream_table_measure(table, con, con.options)
        assert table.__rich_measure__(con, con.options) == expected
        assert slow.__rich_measure__(con, con.options) == expected
        assert Measurement.get(con, con.options, table) == Measurement.get(
            con, con.options, slow
        )


def test_table_rich_measure_collapsed_step_function_and_nested_renderables_upstream_parity() -> (
    None
):
    """Step-function renderables, nested Table/Panel/Columns, and column constraints match upstream across widths 10..60."""

    class _StepRenderable:
        """Renderable whose measured width jumps in discrete steps without hitting eff_w."""

        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            width = self.__rich_measure__(console, options).maximum
            yield Segment("中" * (width // 2) + ("a" if width % 2 else ""))

        def __rich_measure__(
            self, console: Console, options: ConsoleOptions
        ) -> Measurement:
            avail = options.max_width
            if avail < 12:
                return Measurement(6, 6)
            if avail < 20:
                return Measurement(11, 11)
            if avail < 28:
                return Measurement(19, 19)
            return Measurement(27, 27)

    def _make_nested_table() -> Table:
        inner = Table(box=box.SQUARE)
        inner.add_column("键")
        inner.add_column("值")
        inner.add_row("项一", Columns(["甲一", "乙二", "丙三"]))
        return inner

    def _make_nested_panel() -> Panel:
        return Panel.fit(
            Columns(["中文一", "中文二", "中文三", "中文四"]), box=box.SQUARE
        )

    cell_factories: tuple[Callable[[], RenderableType], ...] = (
        _StepRenderable,
        _make_nested_table,
        _make_nested_panel,
        lambda: Columns(["中文一", "中文二", "中文三", "中文四"]),
    )

    for factory in cell_factories:
        for expand in (False, True):
            fast = Table(box=box.SQUARE, expand=expand)
            slow = _SlowPathTable(box=box.SQUARE, expand=expand)
            for tbl in (fast, slow):
                tbl.add_column("模块")
                tbl.add_column("内容")
                tbl.add_row("一二三四五", factory())
            for width in range(10, 61):
                con = _make_console(width)
                expected = _upstream_table_measure(fast, con, con.options)
                assert fast.__rich_measure__(con, con.options) == expected
                assert slow.__rich_measure__(con, con.options) == expected

    # Column constraints (fixed width, min_width, max_width, ratio, empty col, negative padding)
    constraint_cases: tuple[
        tuple[bool, int | None, int | None, PaddingDimensions], ...
    ] = (
        (False, None, None, (0, 1)),
        (True, None, None, (0, 1)),
        (False, 28, None, (0, 1)),
        (False, None, 26, (0, 1)),
        (True, None, 26, (0, 0)),
        (False, None, None, (0, -2)),
    )
    for expand, table_w, table_min_w, pad in constraint_cases:
        tbl_c = Table(
            box=box.SQUARE,
            expand=expand,
            width=table_w,
            min_width=table_min_w,
            padding=pad,
        )
        tbl_c.add_column("定宽", width=8, ratio=1)
        tbl_c.add_column("限制", min_width=4, max_width=24, ratio=2)
        tbl_c.add_column("步骤")
        tbl_c.add_row("一二三", "中文 测试 文本", _StepRenderable())
        for width in (0, 1, 5, 12, 20, 28, 34, 42, 55):
            con = _make_console(width)
            assert tbl_c.__rich_measure__(con, con.options) == _upstream_table_measure(
                tbl_c, con, con.options
            )

    # Empty columns (show_header=False, show_footer=False, 0 rows) match upstream across widths
    for expand in (False, True):
        for col_min_w, col_max_w in ((None, None), (6, None), (None, 8), (10, 6)):
            empty_tbl = Table(
                box=box.SQUARE,
                expand=expand,
                show_header=False,
                show_footer=False,
            )
            empty_tbl.add_column(min_width=col_min_w, max_width=col_max_w)
            empty_tbl.add_column(width=4)
            for width in (1, 4, 8, 12, 24):
                con = _make_console(width)
                assert empty_tbl.__rich_measure__(
                    con, con.options
                ) == _upstream_table_measure(empty_tbl, con, con.options)


def test_table_rich_measure_plain_text_and_fixed_width_avoids_redundant_remeasure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plain-text CJK/ASCII and fixed-width columns avoid redundant re-measurement after width calculation."""
    orig_get = Measurement.get
    orig_update_width = ConsoleOptions.update_width
    get_calls = 0
    update_calls = 0

    def _counted_get(
        console: Console, options: ConsoleOptions, renderable: RenderableType
    ) -> Measurement:
        nonlocal get_calls
        get_calls += 1
        return orig_get(console, options, renderable)

    def _counted_update_width(self: ConsoleOptions, width: int) -> ConsoleOptions:
        nonlocal update_calls
        update_calls += 1
        return orig_update_width(self, width)

    monkeypatch.setattr(Measurement, "get", staticmethod(_counted_get))
    monkeypatch.setattr(ConsoleOptions, "update_width", _counted_update_width)

    def _measure_and_count(
        table: Table, width: int
    ) -> tuple[Measurement, int, int, int, int]:
        nonlocal get_calls, update_calls
        con = _make_console(width)
        avail_opts = orig_update_width(con.options, width - table._extra_width)

        get_calls = 0
        update_calls = 0
        table._calculate_column_widths(con, avail_opts)
        calc_get, calc_upd = get_calls, update_calls

        get_calls = 0
        update_calls = 0
        measured = table.__rich_measure__(con, con.options)
        meas_get, meas_upd = get_calls, update_calls
        return measured, calc_get, meas_get, calc_upd, meas_upd

    # 1. Plain CJK + ASCII tables: uncollapsed (w=60), collapsed expand=False (w=24), collapsed expand=True (w=24)
    for expand, width in ((False, 60), (False, 24), (True, 24)):
        plain_tbl = Table(box=box.SQUARE, expand=expand)
        plain_tbl.add_column("模块名称")
        plain_tbl.add_column("说明详情")
        plain_tbl.add_column("编号", width=6)
        plain_tbl.add_row("北京生产集群", "中文 英文 mixed status ok 🚀", "001")
        plain_tbl.add_row(Text("上海节点"), Text("hello world wide chars"), Text("002"))

        measured, calc_get, meas_get, calc_upd, meas_upd = _measure_and_count(
            plain_tbl, width
        )
        con = _make_console(width)
        assert measured == _upstream_table_measure(plain_tbl, con, con.options)
        assert meas_get == calc_get
        assert meas_upd == calc_upd + 1

    # 2. Collapsed expand=True with nested Columns restores available_width -> reuses initial_ranges (0 extra calls)
    exp_cols = Table("模块", "标签", expand=True, box=box.SQUARE)
    exp_cols.add_row("一二三四五", Columns(["中文一", "中文二", "中文三", "中文四"]))
    measured_ec, calc_get_ec, meas_get_ec, calc_upd_ec, meas_upd_ec = (
        _measure_and_count(exp_cols, 34)
    )
    con34 = _make_console(34)
    assert measured_ec == _upstream_table_measure(exp_cols, con34, con34.options)
    assert measured_ec == Measurement(44, 44)
    assert meas_get_ec == calc_get_ec
    assert meas_upd_ec == calc_upd_ec + 1


def test_ratio_column_respects_min_width_with_cjk_and_emoji_when_fixed_exceeds_max() -> (
    None
):
    """Table(expand=True) ratio column honors min_width instead of starving CJK/emoji to 1 cell."""
    message = "你好世界🚀中文日志👍🏽"

    # 1. Grid layout (like LogRender) where wrapable fixed columns exceed console width
    grid = Table.grid(padding=(0, 1))
    grid.expand = True
    grid.add_column()
    grid.add_column(ratio=1, min_width=6, overflow="fold")
    grid.add_column()
    grid.add_row("[12/01/26 08:29:58]", message, "<string>:78")

    con = _make_console(32)
    widths = grid._calculate_column_widths(con, con.options)
    inner_widths = [
        width - grid._get_padding_width(col._index)
        for width, col in zip(widths, grid.columns)
    ]
    assert sum(widths) <= 32
    assert inner_widths[1] >= 6

    lines = _render_lines(grid, 32)
    assert lines
    assert all(cell_len(ln) == 32 for ln in lines)
    joined = "".join(lines)
    for ch in ("你", "好", "世", "界", "🚀", "中", "文", "日", "志", "👍🏽"):
        assert ch in joined

    # 2. Boxed table with borders where wrapable fixed columns exceed console width
    boxed = Table(box=box.SQUARE, expand=True, padding=(0, 1))
    boxed.add_column("时间戳")
    boxed.add_column("消息内容", ratio=1, min_width=6, overflow="fold")
    boxed.add_column("来源文件")
    boxed.add_row("2026-12-01 08:29:58", message, "service.py:42")

    con_box = _make_console(36)
    avail = con_box.options.update_width(36 - boxed._extra_width)
    box_widths = boxed._calculate_column_widths(con_box, avail)
    box_inner = [
        width - boxed._get_padding_width(col._index)
        for width, col in zip(box_widths, boxed.columns)
    ]
    assert sum(box_widths) <= 36 - boxed._extra_width
    assert box_inner[1] >= 6

    box_lines = _render_lines(boxed, 36)
    assert box_lines
    assert all(cell_len(ln) == 36 for ln in box_lines)
    box_joined = "".join(box_lines)
    for ch in ("你", "好", "世", "界", "🚀", "中", "文", "日", "志", "👍🏽"):
        assert ch in box_joined


def test_ratio_column_min_width_clamped_by_max_width() -> None:
    """ratio=1 with min_width > max_width clamps flex_minimum to max_width."""
    table = Table(box=None, expand=True, padding=(0, 0), show_header=False)
    table.add_column()
    table.add_column(ratio=1, min_width=10, max_width=4, overflow="fold")
    table.add_row("A" * 20, "中文测试🚀")

    con = _make_console(16)
    widths = table._calculate_column_widths(con, con.options)
    assert widths == [12, 4]

    lines = _render_lines(table, 16)
    assert lines
    assert all(cell_len(ln) == 16 for ln in lines)
    joined = "".join(lines)
    for ch in ("中", "文", "测", "试", "🚀"):
        assert ch in joined


@pytest.mark.parametrize("min_width", [2, 12])
def test_ratio_column_explicit_width_takes_precedence_over_min_width(
    min_width: int,
) -> None:
    """ratio=1 with explicit width=8 uses width=8 regardless of smaller or larger min_width."""
    table = Table(box=None, expand=True, padding=(0, 0), show_header=False)
    table.add_column()
    table.add_column(ratio=1, width=8, min_width=min_width, overflow="fold")
    table.add_row("A" * 20, "中文测试🚀")

    con = _make_console(20)
    widths = table._calculate_column_widths(con, con.options)
    assert widths == [12, 8]

    lines = _render_lines(table, 20)
    assert lines
    assert all(cell_len(ln) == 20 for ln in lines)
    joined = "".join(lines)
    for ch in ("中", "文", "测", "试", "🚀"):
        assert ch in joined


@pytest.mark.parametrize(
    ("width_arg", "min_width", "max_width"),
    [
        (None, 0, None),
        (None, -3, None),
        (None, 6, 0),
        (0, 6, None),
    ],
)
def test_ratio_column_non_positive_min_or_width_floors_at_one(
    width_arg: int | None,
    min_width: int | None,
    max_width: int | None,
) -> None:
    """Zero/negative min_width, max_width, or width on a ratio column floors flex_minimum at 1."""
    table = Table(box=None, expand=True, padding=(0, 0), show_header=False)
    table.add_column()
    table.add_column(
        ratio=1,
        width=width_arg,
        min_width=min_width,
        max_width=max_width,
        overflow="fold",
    )
    table.add_row("A" * 20, "ok")

    con = _make_console(16)
    widths = table._calculate_column_widths(con, con.options)
    assert sum(widths) <= 16
    if width_arg is None and max_width is None:
        assert widths == [15, 1]

    lines = _render_lines(table, 16)
    assert lines
    assert all(cell_len(ln) == 16 for ln in lines)


@pytest.mark.parametrize("console_width", [15, 8, 4])
def test_ratio_column_min_width_ultra_narrow_table_never_crashes(
    console_width: int,
) -> None:
    """Degenerate ultra-narrow widths with ratio+min_width never crash or overflow console_width."""
    table = Table(box=box.SQUARE, expand=True, padding=(0, 1))
    table.add_column("时间")
    table.add_column("消息", ratio=1, min_width=6, overflow="fold")
    table.add_column("文件")
    table.add_row("[12/01/26 08:29:58]", "你好世界🚀中文👍🏽", "order_service.py:142")

    con = _make_console(console_width)
    avail = con.options.update_width(max(0, console_width - table._extra_width))
    widths = table._calculate_column_widths(con, avail)
    assert sum(widths) <= max(0, console_width - table._extra_width)

    lines = _render_lines(table, console_width)
    assert lines
    assert all(cell_len(ln) <= console_width for ln in lines)


# ---------------------------------------------------------------------------
# Non-ASCII Table._measure_column fast-path activation & differential tests
# ---------------------------------------------------------------------------


class _ForcedSlowTableConsole(Console):
    """Exact Console subclass that disables ``type(console) is Console`` fast paths."""


def _make_table_console(
    width: int, *, markup: bool = True, emoji: bool = True
) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=60,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=markup,
        emoji=emoji,
        highlight=False,
        _environ={},
    )


def _make_slow_table_console(
    width: int, *, markup: bool = True, emoji: bool = True
) -> _ForcedSlowTableConsole:
    return _ForcedSlowTableConsole(
        file=io.StringIO(),
        width=width,
        height=60,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=markup,
        emoji=emoji,
        highlight=False,
        _environ={},
    )


_MEASURE_EDGE_SAMPLES: tuple[str, ...] = (
    "",
    "   ",
    "中文",
    "中文 世界",
    "中文\u3000世界",
    "  中文  ",
    "\u3000\u3000",
    "\u200b",
    "\u200b \u200b",
    "\u200b\x00",
    " \u200d🚀",
    " \u200d🚀 ",
    "\u200d🚀",
    "\u200b\u200d🚀",
    "👨‍👩‍👧‍👦  ",
    "👍🏽",
    "🇨🇳",
    "1\ufe0f\u20e3",
    "cafe\u0301",
    "中文\n世界",
    "中文\t世界",
    "中文\r世界",
    "中文\x07世界",
    "中文\x08世界",
    "中文\x0b世界",
    "中文\x0c世界",
    "中文\x1c世界",
    "中文\x1d世界",
    "中文\x1e世界",
    "中文\x1f世界",
    "中文\x85世界",
    "中文\u2028世界",
    "中文\u2029世界",
    "中文\x1b[31m",
    "a:b",
    "中文:测试",
    "a:b:c",
    "中文:smile:",
    "[bold]中[/]",
)


def test_table_measure_column_non_ascii_fast_path_skips_measurement_get() -> None:
    """Table._measure_column measures plain non-ASCII strings without calling Measurement.get."""
    bound_get = Measurement.get
    assert isinstance(bound_get, MethodType)
    assert isinstance(bound_get.__func__, FunctionType)
    measurement_get_code = bound_get.__func__.__code__
    console = _make_table_console(width=80, markup=True, emoji=True)

    table = Table(box=box.SQUARE, padding=(0, 1))
    table.add_column("中文列")
    table.add_column("状态 🚀")
    plain_non_ascii = (
        ("简体中文测试", "東京 🇯🇵"),
        ("中文\u3000间距", "👨‍👩‍👧‍👦"),
        ("cafe\u0301 咖啡", "👍🏽 正常"),
        ("中文:状态", "1\ufe0f\u20e3 🇨🇳"),
        ("\u200b", " \u200d🚀"),
    )
    for col_a, col_b in plain_non_ascii:
        table.add_row(col_a, col_b)

    get_calls = 0

    def _profiler(frame: FrameType, event: str, arg: object) -> None:
        nonlocal get_calls
        if event == "call" and frame.f_code is measurement_get_code:
            get_calls += 1

    sys.setprofile(_profiler)
    try:
        for col in table.columns:
            table._measure_column(console, console.options, col)
    finally:
        sys.setprofile(None)

    assert get_calls == 0


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_table_measure_column_non_ascii_differential_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """Table._measure_column fast path matches forced slow path across all 21 Unicode versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    fast = _make_table_console(width=40, markup=True, emoji=True)
    slow = _make_slow_table_console(width=40, markup=True, emoji=True)

    for padding in ((0, 0), (0, 1)):
        for max_width in (0, 1, 4, 20):
            opts = fast.options.update_width(max_width)
            for sample in _MEASURE_EDGE_SAMPLES:
                table = Table(box=box.SQUARE, padding=padding, show_header=False)
                table.add_column("H")
                table.add_row(sample)
                col = table.columns[0]
                fast_m = table._measure_column(fast, opts, col)
                slow_m = table._measure_column(slow, opts, col)
                assert fast_m == slow_m, (
                    f"measure mismatch v={unicode_version} pad={padding} "
                    f"max_w={max_width} s={sample!r}: {fast_m} != {slow_m}"
                )


def test_table_measure_column_non_ascii_clamps_and_options_differential() -> None:
    """Table._measure_column matches slow path across column clamps, header/footer, markup, and emoji flags."""
    for markup in (False, True):
        for emoji in (False, True):
            fast = _make_table_console(width=30, markup=markup, emoji=emoji)
            slow = _make_slow_table_console(width=30, markup=markup, emoji=emoji)
            for min_w, max_w in ((None, None), (2, None), (None, 6), (4, 8), (10, 4)):
                table = Table(
                    box=box.SQUARE,
                    padding=(0, 1),
                    show_header=True,
                    show_footer=True,
                )
                table.add_column(
                    "标题 🚀",
                    footer="尾注:ok",
                    min_width=min_w,
                    max_width=max_w,
                )
                for sample in _MEASURE_EDGE_SAMPLES:
                    table.add_row(sample)
                col = table.columns[0]
                for avail in (0, 2, 5, 12, 30):
                    opts = fast.options.update_width(avail)
                    assert table._measure_column(
                        fast, opts, col
                    ) == table._measure_column(slow, opts, col)


@pytest.mark.parametrize("justify", ["left", "center", "right", "full"])
@pytest.mark.parametrize("overflow", ["fold", "crop", "ellipsis"])
@pytest.mark.parametrize("no_wrap", [False, True])
def test_table_end_to_end_cjk_emoji_fast_vs_slow_console_identical(
    justify: JustifyMethod, overflow: OverflowMethod, no_wrap: bool
) -> None:
    """Full Table rendering with CJK/emoji/ZWJ/control/markup cells is byte-identical on fast vs slow Console."""
    table = Table(title="混合表格 🚀", box=box.ROUNDED, padding=(0, 1))
    table.add_column("编号", justify="right", style="cyan", no_wrap=True)
    table.add_column("内容", justify=justify, overflow=overflow, no_wrap=no_wrap)
    table.add_column("备注", justify="center", style="magenta", overflow=overflow)

    for idx, sample in enumerate(_MEASURE_EDGE_SAMPLES):
        table.add_row(
            f"#{idx:02d}",
            sample,
            _MEASURE_EDGE_SAMPLES[(idx * 5 + 3) % len(_MEASURE_EDGE_SAMPLES)],
        )

    for width in (24, 60):
        fast_buf = io.StringIO()
        slow_buf = io.StringIO()
        fast_con = Console(
            file=fast_buf,
            width=width,
            height=120,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            markup=True,
            emoji=True,
            highlight=False,
            _environ={},
        )
        slow_con = _ForcedSlowTableConsole(
            file=slow_buf,
            width=width,
            height=120,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            markup=True,
            emoji=True,
            highlight=False,
            _environ={},
        )
        fast_con.print(table)
        slow_con.print(table)
        assert fast_buf.getvalue() == slow_buf.getvalue()


# ---------------------------------------------------------------------------
# Direct plain-str Table._render, _measure_column skip, & add_row parity tests
# ---------------------------------------------------------------------------


def _assert_console_fast_vs_slow_sha256_parity(
    table: Table,
    *,
    width: int,
    highlight: bool = False,
    markup: bool = True,
    emoji: bool = True,
    emoji_variant: EmojiVariant | None = None,
    theme: Theme | None = None,
    highlighter: HighlighterType | None = ReprHighlighter(),
    canonicalize_links: bool = False,
) -> tuple[list[Segment], str]:
    """Assert exact Segment + SHA-256 ANSI parity between Console and _ForcedSlowTableConsole."""
    fast_buf = io.StringIO()
    slow_buf = io.StringIO()
    fast_con = Console(
        file=fast_buf,
        width=width,
        height=120,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=markup,
        emoji=emoji,
        emoji_variant=emoji_variant,
        highlight=highlight,
        highlighter=highlighter,
        theme=theme,
        _environ={},
    )
    slow_con = _ForcedSlowTableConsole(
        file=slow_buf,
        width=width,
        height=120,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=markup,
        emoji=emoji,
        emoji_variant=emoji_variant,
        highlight=highlight,
        highlighter=highlighter,
        theme=theme,
        _environ={},
    )

    fast_segs = list(fast_con.render(table))
    slow_segs = list(slow_con.render(table))
    assert fast_segs == slow_segs
    assert [type(seg.style) for seg in fast_segs] == [
        type(seg.style) for seg in slow_segs
    ]
    if canonicalize_links:
        assert _canonical_segment_link_ids(fast_segs) == _canonical_segment_link_ids(
            slow_segs
        )

    fast_con.print(table)
    slow_con.print(table)
    fast_ansi = fast_buf.getvalue()
    slow_ansi = slow_buf.getvalue()
    if canonicalize_links:
        fast_norm = _canonicalize_osc8_ids(fast_ansi)
        slow_norm = _canonicalize_osc8_ids(slow_ansi)
        assert (
            hashlib.sha256(fast_norm.encode("utf-8")).hexdigest()
            == hashlib.sha256(slow_norm.encode("utf-8")).hexdigest()
        )
        assert fast_norm == slow_norm
    else:
        assert (
            hashlib.sha256(fast_ansi.encode("utf-8")).hexdigest()
            == hashlib.sha256(slow_ansi.encode("utf-8")).hexdigest()
        )
        assert fast_ansi == slow_ansi
    return fast_segs, fast_ansi


def test_table_direct_plain_str_bypasses_render_lines_and_resolves_unicode_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Table._render bypasses Console.render_lines on fitting plain strings and resolves Unicode once."""
    render_lines_code = Console.render_lines.__code__

    resolve_calls = 0

    def _counted_resolve(version: str = "auto") -> str:
        nonlocal resolve_calls
        resolve_calls += 1
        return _orig_resolve_unicode_version(version)

    monkeypatch.setattr(table_module, "_resolve_unicode_version", _counted_resolve)
    monkeypatch.setattr(console_module, "_resolve_unicode_version", _counted_resolve)

    for padding in ((0, 0), (0, 1), (1, 2)):
        # 1. Pure ASCII fitting table: 0 render_lines calls and 0 unicode resolutions during _render
        ascii_table = Table(
            box=box.ROUNDED,
            padding=padding,
            show_header=True,
            show_footer=True,
            row_styles=["", "dim"],
        )
        ascii_table.add_column("ID", footer="Total", justify="right", style="cyan")
        ascii_table.add_column("Service", footer="5", justify="left", style="magenta")
        ascii_table.add_column("Status", footer="OK", justify="center")
        for i in range(8):
            ascii_table.add_row(f"#{i}", f"svc-{i}", "ok")

        con = _make_table_console(width=80, markup=True, emoji=True)
        extra_width = ascii_table._extra_width
        widths = ascii_table._calculate_column_widths(
            con, con.options.update_width(80 - extra_width)
        )
        render_opts = con.options.update(
            width=sum(widths) + extra_width,
            highlight=ascii_table.highlight,
            height=None,
        )

        render_lines_calls = 0
        resolve_calls = 0

        def _profiler(frame: FrameType, event: str, arg: object) -> None:
            nonlocal render_lines_calls
            if event == "call" and frame.f_code is render_lines_code:
                render_lines_calls += 1

        sys.setprofile(_profiler)
        try:
            list(ascii_table._render(con, render_opts, widths))
        finally:
            sys.setprofile(None)

        assert render_lines_calls == 0
        assert resolve_calls == 0
        _assert_console_fast_vs_slow_sha256_parity(ascii_table, width=80)

        # 2. Multi-row CJK/emoji fitting table: 0 render_lines calls and at most 1 unicode resolution
        cjk_table = Table(
            box=box.SQUARE,
            padding=padding,
            show_header=True,
            show_footer=True,
            row_styles=["", "dim"],
        )
        cjk_table.add_column("编号", footer="总计", justify="right", style="cyan")
        cjk_table.add_column("状态", footer="正常", justify="center", style="green")
        cjk_table.add_column("说明", footer="完成", justify="left")
        for i in range(10):
            cjk_table.add_row(f"#{i:02d}", "运行中 🚀", f"中文节点 {i} 👍🏽 🇨🇳")

        con_cjk = _make_table_console(width=80, markup=True, emoji=True)
        extra_cjk = cjk_table._extra_width
        cjk_widths = cjk_table._calculate_column_widths(
            con_cjk, con_cjk.options.update_width(80 - extra_cjk)
        )
        cjk_render_opts = con_cjk.options.update(
            width=sum(cjk_widths) + extra_cjk,
            highlight=cjk_table.highlight,
            height=None,
        )

        render_lines_calls = 0
        resolve_calls = 0
        sys.setprofile(_profiler)
        try:
            list(cjk_table._render(con_cjk, cjk_render_opts, cjk_widths))
        finally:
            sys.setprofile(None)

        assert render_lines_calls == 0
        assert resolve_calls == 1
        _assert_console_fast_vs_slow_sha256_parity(cjk_table, width=80)


def test_table_measure_column_skips_word_splitting_when_max_le_min_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_measure_column skips split() and per-word cell_len when _max <= min_width for ASCII and non-ASCII."""
    # 1. Non-ASCII: 1 long single-token cell raises min_width; 12 shorter multi-word cells skip word cell_len
    orig_cell_len = cell_len
    cell_len_calls = 0

    def _counted_cell_len(text: str, unicode_version: str = "auto") -> int:
        nonlocal cell_len_calls
        cell_len_calls += 1
        return orig_cell_len(text, unicode_version)

    monkeypatch.setattr(table_module, "cell_len", _counted_cell_len)

    cjk_table = Table(box=box.SQUARE, padding=(0, 1), show_header=False)
    cjk_table.add_column("内容")
    cjk_table.add_row("超级无敌长单字素测试内容🚀")  # width 26 -> min_width = 26
    shorter_cjk = (
        "中文 测试 🚀",
        "東京 サーバー 👍🏽",
        "你好 世界 表格",
        "中文\u3000间距 🇨🇳",
        "cafe\u0301 咖啡",
        "  中文  ",
        "  ",
        "",
        "\u200b",
        "测试一 测试二 测试三",
        "한국어 테스트 🔥",
        "全角，标点。测试",
    )
    for item in shorter_cjk:
        cjk_table.add_row(item)

    fast_con = _make_table_console(width=80, markup=True, emoji=True)
    slow_con = _make_slow_table_console(width=80, markup=True, emoji=True)
    col = cjk_table.columns[0]
    cell_len_calls = 0
    fast_m = cjk_table._measure_column(fast_con, fast_con.options, col)
    slow_m = cjk_table._measure_column(slow_con, slow_con.options, col)
    assert fast_m == slow_m
    # Only non-ASCII cells call cell_len once each (1 header-less long row + 10 non-ASCII rows = 11)
    non_ascii_count = 1 + sum(1 for item in shorter_cjk if not item.isascii())
    assert cell_len_calls == non_ascii_count

    # 2. ASCII: 1 long single-word cell raises min_width; shorter multi-word ASCII cells skip str.split()
    ascii_table = Table(box=box.SQUARE, padding=(0, 1), show_header=False)
    ascii_table.add_column("Msg")
    ascii_table.add_row("superlongsinglewordtokenXYZ")  # len 27 -> min_width = 27
    for item in ("foo bar baz", "one two three four", "  spaces  ", "a b c", ""):
        ascii_table.add_row(item)

    split_calls = 0

    def _split_profiler(frame: FrameType, event: str, arg: object) -> None:
        nonlocal split_calls
        if event == "c_call" and getattr(arg, "__name__", None) == "split":
            split_calls += 1

    ascii_col = ascii_table.columns[0]
    sys.setprofile(_split_profiler)
    try:
        fast_ascii_m = ascii_table._measure_column(
            fast_con, fast_con.options, ascii_col
        )
    finally:
        sys.setprofile(None)

    slow_ascii_m = ascii_table._measure_column(slow_con, slow_con.options, ascii_col)
    assert fast_ascii_m == slow_ascii_m
    assert split_calls == 0


@pytest.mark.parametrize(
    "table_box", [box.ROUNDED, box.SQUARE, box.SIMPLE, box.HEAVY, None]
)
@pytest.mark.parametrize("padding", [(0, 0), (0, 1), (1, 2)])
@pytest.mark.parametrize("justify", ["default", "left", "center", "right", "full"])
@pytest.mark.parametrize("overflow", ["ellipsis", "crop", "fold", "ignore"])
def test_table_render_plain_str_sha256_parity_boxes_paddings_justifies_overflows(
    table_box: box.Box | None,
    padding: tuple[int, int],
    justify: JustifyMethod,
    overflow: OverflowMethod,
) -> None:
    """SHA-256 ANSI & Segment parity across box styles, paddings, justify, overflow, ASCII & CJK/emoji."""
    table = Table(
        box=table_box,
        padding=padding,
        show_header=True,
        show_footer=True,
        row_styles=["", "dim"],
    )
    table.add_column(
        "ID", footer="Sum", justify=justify, overflow=overflow, style="cyan"
    )
    table.add_column(
        "ASCII",
        footer="end",
        justify=justify,
        overflow=overflow,
        style="",
    )
    table.add_column(
        "宽字符 🚀",
        footer="尾注",
        justify=justify,
        overflow=overflow,
        style="magenta",
    )
    table.add_row("1", "hello", "中文，测试。")
    table.add_row("2", "", "🚀 👍🏽 🇨🇳")
    table.add_row("3", "abc   ", "ＡＢＣ１２３　！")
    table.add_row(
        "4",
        "long ascii payload exceeding narrow column",
        "超长简体中文表格折り返し👨\u200d👩\u200d👧\u200d👦",
    )

    for width in (32, 80):
        _assert_console_fast_vs_slow_sha256_parity(table, width=width)


def test_table_render_plain_str_parity_links_themes_highlight_markup_emoji_vertical_and_subclasses() -> (
    None
):
    """Differential SHA-256 parity for links, empty Theme key, highlight, markup, emoji, vertical align, and str subclasses."""

    class _RichStr(str):
        def __rich__(self) -> Text:
            return Text(f"RICH:{self}", style="bold green")

    class _RichConsoleStr(str):
        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            yield Segment(f"CONSOLE:{self}", Style(italic=True))

    class _VerticalBox:
        vertical: VerticalAlignMethod = "bottom"

        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            yield Segment("V-BOT")

    # 1. Linked styles (column, header, footer, row_styles, row.style) with padding & mismatched heights
    link_a = Style(color="cyan", link="https://example.com/a")
    link_b = Style(color="yellow", link="https://example.com/b")
    vertical_methods: tuple[VerticalAlignMethod, ...] = ("top", "middle", "bottom")
    for pad in ((0, 0), (0, 1), (1, 2)):
        for v_align in vertical_methods:
            linked_table = Table(
                box=box.SQUARE,
                padding=pad,
                show_header=True,
                show_footer=True,
                header_style=link_a,
                footer_style=link_b,
                row_styles=["", link_b],
            )
            linked_table.add_column(
                "H1\nH2", footer="F1", style=link_a, vertical=v_align
            )
            linked_table.add_column(
                "H3", footer="F2\nF3", style="magenta", vertical=v_align
            )
            linked_table.add_row("short", "line1\nline2\nline3")
            linked_table.add_row("中文", "多行\n内容", style=link_a)
            linked_table.add_row(_VerticalBox(), "a\nb\nc")
            _assert_console_fast_vs_slow_sha256_parity(
                linked_table, width=40, canonicalize_links=True
            )

    # 2. Theme({"": "bold"}) with empty, "none", and explicit column styles
    empty_theme = Theme({"": "bold"})
    theme_table = Table(
        box=box.ROUNDED,
        padding=(0, 1),
        show_header=True,
        show_footer=True,
        row_styles=["", "dim"],
    )
    theme_table.add_column("DefaultStyle", footer="F", style="")
    theme_table.add_column("NoneStyle", footer="F", style="none")
    theme_table.add_column("CyanStyle", footer="F", style="cyan")
    theme_table.add_row("ascii", "abc   ", "中文 🚀")
    theme_table.add_row("", "   ", "👍🏽")
    _assert_console_fast_vs_slow_sha256_parity(theme_table, width=60, theme=empty_theme)

    # 3. highlight=True/False across Console, Table, Column & highlighter variants
    for con_hl in (False, True):
        for col_hl in (False, True):
            for hl_obj in (ReprHighlighter(), NullHighlighter(), None):
                hl_table = Table(box=box.SQUARE, highlight=col_hl)
                hl_table.add_column("Num", highlight=col_hl)
                hl_table.add_column("Mix", highlight=not col_hl)
                hl_table.add_row("status=200 ok 12345", "中文 42 True 'abc'")
                hl_table.add_row("plain text", "🚀 99.5")
                _assert_console_fast_vs_slow_sha256_parity(
                    hl_table,
                    width=60,
                    highlight=con_hl,
                    highlighter=hl_obj,
                )

    # 4. markup=True/False, emoji=True/False, emoji_variant="emoji"|"text"|None
    variants: tuple[EmojiVariant | None, ...] = (None, "emoji", "text")
    for markup in (False, True):
        for emoji in (False, True):
            for variant in variants:
                me_table = Table(box=box.SIMPLE, show_header=True, show_footer=True)
                me_table.add_column("Markup", footer="[bold]F[/]")
                me_table.add_column("Emoji", footer=":warning:")
                me_table.add_column("Plain", footer="a:b")
                me_table.add_row("[bold red]hi[/]", ":smile:", "a:b")
                me_table.add_row("[unclosed", ":warning: :rocket:", "中文:测试")
                me_table.add_row("plain", "中文:smile:", "abc   ")
                _assert_console_fast_vs_slow_sha256_parity(
                    me_table,
                    width=60,
                    markup=markup,
                    emoji=emoji,
                    emoji_variant=variant,
                )

    # 5. str subclasses (__rich__ and __rich_console__), control chars, empty/trailing spaces
    sub_table = Table(
        box=box.SQUARE,
        padding=(0, 1),
        show_header=True,
        show_footer=True,
        row_styles=["", "dim"],
    )
    sub_table.add_column(
        _RichStr("Hdr"), footer=_RichConsoleStr("Ftr"), justify="right"
    )
    sub_table.add_column("Body", justify="center")
    sub_table.add_column("Ctrl", justify="left")
    sub_table.add_row(_RichStr("cell1"), _RichConsoleStr("cell2"), "a\tb")
    sub_table.add_row("", "   ", "abc   ")
    sub_table.add_row("中文   ", "line1\nline2", "\x1b[31mred")
    _assert_console_fast_vs_slow_sha256_parity(sub_table, width=60)


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_table_render_plain_str_parity_all_21_unicode_versions(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """Direct plain-str Table._render matches _ForcedSlowTableConsole across all 21 Unicode versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    table = Table(
        box=box.ROUNDED,
        padding=(0, 1),
        show_header=True,
        show_footer=True,
        row_styles=["", "dim"],
    )
    table.add_column("编号", footer="总", justify="right", style="cyan")
    table.add_column("左对齐", footer="左", justify="left", overflow="ellipsis")
    table.add_column("居中", footer="中", justify="center", overflow="crop")
    table.add_column("右对齐", footer="右", justify="right", overflow="fold")

    samples = (
        ("#1", "简体中文，测试！", "🚀 🔥 😀", "👍🏽 🇨🇳"),
        ("#2", "東京 サーバー", "👨\u200d👩\u200d👧\u200d👦", "1\ufe0f\u20e3"),
        ("#3", "cafe\u0301 เป็นเกม", "\u2764\ufe0f\u200d🔥", " \u200d🚀 "),
        ("#4", "ＡＢＣ　１２３", "", "abc   "),
    )
    for row in samples:
        table.add_row(*row)

    _assert_console_fast_vs_slow_sha256_parity(table, width=70)


def test_table_add_row_edge_cases() -> None:
    """Table.add_row preserves exact behavior for exact, short, over-long, None, str subclass, and invalid rows."""

    class _CustomStr(str):
        def __rich__(self) -> str:
            return f"<{self}>"

    # 1. Exact column count including str, Text, None, str subclass, style, end_section
    table = Table(highlight=True)
    table.add_column("A")
    table.add_column("B")
    table.add_column("C")
    custom = _CustomStr("sub")
    table.add_row("plain", None, custom, style="bold", end_section=True)
    assert table.columns[0]._cells == ["plain"]
    assert table.columns[1]._cells == [""]
    assert table.columns[2]._cells == [custom]
    assert type(table.columns[2]._cells[0]) is _CustomStr
    assert table.rows[0].style == "bold"
    assert table.rows[0].end_section is True

    # 2. Fewer renderables than columns (auto-pad "") including 0 renderables
    table.add_row("only-one")
    table.add_row()
    assert table.columns[0]._cells == ["plain", "only-one", ""]
    assert table.columns[1]._cells == ["", "", ""]
    assert table.columns[2]._cells == [custom, "", ""]

    # 3. More renderables than columns (auto-adds Column with distinct Text("") backfill)
    table.add_row("r3a", "r3b", "r3c", "r3d", None)
    assert len(table.columns) == 5
    for idx in (3, 4):
        col = table.columns[idx]
        assert col._index == idx
        assert col.highlight is True
        assert len(col._cells) == 4
        assert all(isinstance(c, Text) and c.plain == "" for c in col._cells[:3])
        # Distinct Text instances for each backfilled row
        assert col._cells[0] is not col._cells[1]
        assert col._cells[1] is not col._cells[2]
    assert table.columns[3]._cells[3] == "r3d"
    assert table.columns[4]._cells[3] == ""

    # 4. Starting from a 0-column Table()
    empty_table = Table()
    empty_table.add_row("x", None, Text("y"))
    assert len(empty_table.columns) == 3
    assert [col._cells for col in empty_table.columns] == [["x"], [""], [Text("y")]]

    # 5. Non-renderable raises NotRenderableError in exact, short, and over-long paths
    bad_exact = Table("A", "B")
    with pytest.raises(NotRenderableError):
        bad_exact.add_row("ok", cast(RenderableType, 123))

    bad_short = Table("A", "B", "C")
    with pytest.raises(NotRenderableError):
        bad_short.add_row(cast(RenderableType, object()))

    bad_long = Table("A")
    with pytest.raises(NotRenderableError):
        bad_long.add_row("ok", cast(RenderableType, 456))


# ---------------------------------------------------------------------------
# Proposal #3 Commit B: Wrapped & multiline plain-str Table._render parity
# ---------------------------------------------------------------------------


def test_table_wrapped_and_multiline_plain_str_bypasses_render_lines_and_resolves_unicode_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Table._render handles wrapped & multiline plain str cells with 0 render_lines calls and <=1 Unicode resolve."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    render_lines_code = Console.render_lines.__code__
    resolve_calls = 0

    def _counted_resolve(version: str = "auto") -> str:
        nonlocal resolve_calls
        resolve_calls += 1
        return _orig_resolve_unicode_version(version)

    monkeypatch.setattr(table_module, "_resolve_unicode_version", _counted_resolve)
    monkeypatch.setattr(console_module, "_resolve_unicode_version", _counted_resolve)

    for padding in ((0, 0), (0, 1), (1, 2)):
        # 1. Wrapped + multiline ASCII table: 0 render_lines calls, 0 unicode resolutions
        ascii_table = Table(
            box=box.ROUNDED,
            padding=padding,
            show_header=True,
            show_footer=True,
            row_styles=["", "dim"],
        )
        ascii_table.add_column(
            "ID", footer="Sum", width=6, justify="right", style="cyan"
        )
        ascii_table.add_column(
            "Left", footer="L", width=10, justify="left", overflow="fold"
        )
        ascii_table.add_column(
            "Center", footer="C", width=10, justify="center", overflow="crop"
        )
        ascii_table.add_column(
            "Default", footer="D", width=10, justify="default", overflow="ellipsis"
        )
        for i in range(6):
            ascii_table.add_row(
                f"#{i:02d}",
                f"long wrapping ascii sentence number {i}",
                f"line1\n\nline3-{i}",
                f"supercalifragilistic\nshort {i}",
            )

        con_ascii = _make_table_console(width=60, markup=True, emoji=True)
        extra_ascii = ascii_table._extra_width
        widths_ascii = ascii_table._calculate_column_widths(
            con_ascii, con_ascii.options.update_width(60 - extra_ascii)
        )
        opts_ascii = con_ascii.options.update(
            width=sum(widths_ascii) + extra_ascii,
            highlight=ascii_table.highlight,
            height=None,
        )

        render_lines_calls = 0
        resolve_calls = 0

        def _profiler(frame: FrameType, event: str, arg: object) -> None:
            nonlocal render_lines_calls
            if event == "call" and frame.f_code is render_lines_code:
                render_lines_calls += 1

        sys.setprofile(_profiler)
        try:
            list(ascii_table._render(con_ascii, opts_ascii, widths_ascii))
        finally:
            sys.setprofile(None)

        assert render_lines_calls == 0
        assert resolve_calls == 0
        _assert_console_fast_vs_slow_sha256_parity(ascii_table, width=60)

        # 2. Wrapped + multiline CJK/emoji table: 0 render_lines calls, <=1 unicode resolution
        cjk_table = Table(
            box=box.SQUARE,
            padding=padding,
            show_header=True,
            show_footer=True,
            row_styles=["", "dim"],
        )
        cjk_table.add_column(
            "编号", footer="总计", width=6, justify="right", style="cyan"
        )
        cjk_table.add_column(
            "状态",
            footer="正常",
            width=8,
            justify="center",
            style="green",
            overflow="fold",
        )
        cjk_table.add_column(
            "说明", footer="完成", width=12, justify="left", overflow="fold"
        )
        cjk_table.add_column(
            "备注", footer="尾", width=10, justify="default", overflow="ellipsis"
        )
        for i in range(6):
            cjk_table.add_row(
                f"#{i:02d}",
                "运行中 🚀🔥\n状态正常",
                f"简体中文表格自动换行测试 {i} 👍🏽 🇨🇳 日本語テスト",
                "第一行中文\n\n第三行 👨\u200d👩\u200d👧\u200d👦",
            )

        con_cjk = _make_table_console(width=60, markup=True, emoji=True)
        extra_cjk = cjk_table._extra_width
        widths_cjk = cjk_table._calculate_column_widths(
            con_cjk, con_cjk.options.update_width(60 - extra_cjk)
        )
        opts_cjk = con_cjk.options.update(
            width=sum(widths_cjk) + extra_cjk,
            highlight=cjk_table.highlight,
            height=None,
        )

        render_lines_calls = 0
        resolve_calls = 0
        sys.setprofile(_profiler)
        try:
            list(cjk_table._render(con_cjk, opts_cjk, widths_cjk))
        finally:
            sys.setprofile(None)

        assert render_lines_calls == 0
        assert resolve_calls == 1
        _assert_console_fast_vs_slow_sha256_parity(cjk_table, width=60)


@pytest.mark.parametrize(
    "padding", [(0, 0), (0, 1), (1, 2), (0, 2, 0, 0), (0, 0, 0, 2)]
)
@pytest.mark.parametrize("justify", ["default", "left", "center", "right", "full"])
@pytest.mark.parametrize("overflow", ["fold", "crop", "ellipsis", "ignore"])
def test_table_wrapped_multiline_plain_str_and_markup_segment_and_sha256_parity(
    padding: PaddingDimensions,
    justify: JustifyMethod,
    overflow: OverflowMethod,
) -> None:
    """Segment-for-segment & SHA-256 parity for wrapped/multiline plain str, markup, ZWJ & Text cells in Table."""
    table = Table(
        box=box.ROUNDED,
        padding=padding,
        show_header=True,
        show_footer=True,
        row_styles=["", "dim"],
    )
    table.add_column(
        "Plain", footer="F1", width=8, justify=justify, overflow=overflow, style=""
    )
    table.add_column(
        "CJK 🚀",
        footer="尾注",
        width=10,
        justify=justify,
        overflow=overflow,
        style="magenta",
    )
    table.add_column(
        "Markup/Text",
        footer="[bold]F3[/]",
        width=10,
        justify=justify,
        overflow=overflow,
        style="cyan",
    )
    table.add_row(
        "a\n\nb",
        "简体中文自动换行测试 🚀",
        "[1️⃣/2️⃣] 状态 12:30",
    )
    table.add_row(
        "\na",
        "\u200d😀",
        "[red]❤[/red]\ufe0f [blue]👨[/blue]\u200d👩",
    )
    table.add_row(
        "a\n",
        "\u0301\u200d😀",
        Text("第一行中文\n\n第三行", style="yellow", spans=[Span(0, 5, "bold")]),
    )
    table.add_row(
        "long ascii words wrapping across multiple lines",
        "東京 サーバー 折り返し 👍🏽 🇨🇳",
        Text("no end newline", end=""),
    )
    table.add_row(
        "",
        "\n",
        Text("none style", style="none"),
    )

    _assert_console_fast_vs_slow_sha256_parity(table, width=50)
    _assert_console_fast_vs_slow_sha256_parity(
        table, width=50, theme=Theme({"": "bold"})
    )


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_table_wrapped_plain_str_parity_all_21_unicode_versions(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """Wrapped & multiline CJK/emoji/ZWJ/VS16/RI tables match _ForcedSlowTableConsole across all 21 versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    table = Table(
        box=box.SQUARE,
        padding=(0, 1),
        show_header=True,
        show_footer=True,
        row_styles=["", "dim"],
    )
    table.add_column("左", footer="L", width=6, justify="left", overflow="fold")
    table.add_column("中", footer="C", width=6, justify="center", overflow="crop")
    table.add_column("右", footer="R", width=6, justify="right", overflow="ellipsis")
    table.add_column("默", footer="D", width=6, justify="default", overflow="fold")

    table.add_row(
        "☝\U0001f3fd ❤\ufe0f ⚠\ufe0f 🇨🇳🇺🇸",
        "\u200d😀\n\u0301\u200d🔥",
        "简体中文自动换行🚀",
        "第一行\n\n👨\u200d👩\u200d👧\u200d👦",
    )
    table.add_row(
        "[red]❤[/red]\ufe0f 测试",
        "[blue]👨[/blue]\u200d👩 12:30",
        "cafe\u0301 เป็นเกม",
        "ＡＢＣ　１２３",
    )

    _assert_console_fast_vs_slow_sha256_parity(table, width=48)


@pytest.mark.parametrize(
    ("console_width", "expected_widths"),
    [
        (40, [1, 10, 29]),
        (80, [1, 20, 59]),
    ],
)
def test_expand_ratio_with_empty_fixed_column_preserves_ratio(
    console_width: int, expected_widths: list[int]
) -> None:
    """Empty non-flexible column reserves its 1-cell width so ratio columns do not invert."""

    def _build_grid(prefix_cell: str) -> Table:
        tbl = Table.grid(expand=True)
        tbl.add_column()
        tbl.add_column(ratio=1)
        tbl.add_column(ratio=3)
        tbl.add_row(prefix_cell, "北京生产环境核心订单处理服务", "正常")
        return tbl

    empty_grid = _build_grid("")
    space_grid = _build_grid(" ")

    con = _make_console(console_width)
    empty_widths = empty_grid._calculate_column_widths(con, con.options)
    space_widths = space_grid._calculate_column_widths(con, con.options)
    assert empty_widths == expected_widths
    assert empty_widths == space_widths

    empty_lines = _render_lines(empty_grid, console_width)
    space_lines = _render_lines(space_grid, console_width)
    assert empty_lines == space_lines
    assert empty_lines
    assert all(cell_len(ln) == console_width for ln in empty_lines)
    assert all(not ln.startswith(DANGLING_PREFIXES) for ln in empty_lines)

    # Bordered table with padding=0 and show_header=True with empty column 0 also preserves ratio
    def _build_bordered(prefix_cell: str) -> Table:
        tbl = Table(box=box.SQUARE, padding=0, show_header=True, expand=True)
        tbl.add_column(prefix_cell)
        tbl.add_column("服务", ratio=1)
        tbl.add_column("状态", ratio=3)
        tbl.add_row(prefix_cell, "北京生产环境核心订单处理服务", "正常")
        return tbl

    bordered_empty = _build_bordered("")
    bordered_space = _build_bordered(" ")
    bordered_w = console_width + bordered_empty._extra_width
    con_b = _make_console(bordered_w)
    avail_b = con_b.options.update_width(bordered_w - bordered_empty._extra_width)
    assert bordered_empty._calculate_column_widths(con_b, avail_b) == expected_widths
    assert bordered_space._calculate_column_widths(con_b, avail_b) == expected_widths

    b_empty_lines = _render_lines(bordered_empty, bordered_w)
    b_space_lines = _render_lines(bordered_space, bordered_w)
    assert b_empty_lines == b_space_lines
    assert all(cell_len(ln) == bordered_w for ln in b_empty_lines)
    top_divs = _divider_columns(b_empty_lines[0], "┌┬┐")
    for ln in b_empty_lines[1:]:
        chars = "┌┬┐├┼┤└┴┘" if ln[0] in "┌├└" else "│"
        assert _divider_columns(ln, chars) == top_divs

    # expand=False leaves natural column widths untouched
    non_expand = Table.grid(expand=False)
    non_expand.add_column()
    non_expand.add_column(ratio=1)
    non_expand.add_column(ratio=3)
    non_expand.add_row("", "北京生产环境核心订单处理服务", "正常")
    con80 = _make_console(80)
    assert non_expand._calculate_column_widths(con80, con80.options) == [1, 28, 4]


@pytest.mark.parametrize(
    ("console_width", "expected_widths"),
    [
        (48, [1, 15, 1, 30, 1]),
        (90, [1, 29, 1, 58, 1]),
    ],
)
def test_expand_ratio_with_empty_fixed_columns_multiple_mixed_cjk_emoji(
    console_width: int, expected_widths: list[int]
) -> None:
    """Multiple empty non-flexible columns reserve all 1-cell slots across CJK/English/emoji ratio columns."""

    def _populate(tbl: Table, prefix: str) -> None:
        tbl.add_column()
        tbl.add_column(ratio=1)
        tbl.add_column()
        tbl.add_column(ratio=2)
        tbl.add_column()
        tbl.add_row(prefix, "北京生产环境OrderService🚀", prefix, "正常 OK", prefix)
        tbl.add_row(prefix, "上海节点API网关👍🏽", prefix, "运行中 🇨🇳", prefix)

    fast = Table.grid(expand=True)
    slow = _SlowPathTable(
        box=None,
        padding=0,
        collapse_padding=True,
        show_header=False,
        show_footer=False,
        show_edge=False,
        pad_edge=False,
        expand=True,
    )
    space_ref = Table.grid(expand=True)
    _populate(fast, "")
    _populate(slow, "")
    _populate(space_ref, " ")

    con = _make_console(console_width)
    assert fast._calculate_column_widths(con, con.options) == expected_widths
    assert space_ref._calculate_column_widths(con, con.options) == expected_widths

    _, lines = _assert_fast_matches_slow_measure_and_render(fast, slow, console_width)
    assert lines == _render_lines(space_ref, console_width)
    assert all(cell_len(ln) == console_width for ln in lines)
    assert all(not ln.startswith(DANGLING_PREFIXES) for ln in lines)

    # Bordered rounded table with two empty fixed columns + ratio=1, ratio=3
    rounded_empty = Table(box=box.ROUNDED, padding=0, show_header=False, expand=True)
    rounded_space = Table(box=box.ROUNDED, padding=0, show_header=False, expand=True)
    for tbl, fill in ((rounded_empty, ""), (rounded_space, " ")):
        tbl.add_column()
        tbl.add_column(ratio=1)
        tbl.add_column()
        tbl.add_column(ratio=3)
        tbl.add_row(fill, "北京生产环境OrderService🚀", fill, "正常 👍🏽")

    # _extra_width = 5 -> avail = 42, fixed = 2 -> flex = 40 -> [1, 10, 1, 30]
    con47 = _make_console(47)
    avail42 = con47.options.update_width(47 - rounded_empty._extra_width)
    assert rounded_empty._calculate_column_widths(con47, avail42) == [1, 10, 1, 30]
    assert _render_lines(rounded_empty, 47) == _render_lines(rounded_space, 47)
    rounded_lines = _render_lines(rounded_empty, 47)
    assert all(cell_len(ln) == 47 for ln in rounded_lines)
    top_divs = _divider_columns(rounded_lines[0], "╭┬╮")
    for ln in rounded_lines[1:]:
        chars = "╭┬╮├┼┤╰┴╯" if ln[0] in "╭├╰" else "│"
        assert _divider_columns(ln, chars) == top_divs


@pytest.mark.parametrize("console_width", [1, 2, 3, 4, 5, 6])
def test_expand_ratio_with_empty_fixed_columns_tight_terminal_collapses_cleanly(
    console_width: int,
) -> None:
    """Tight max_width <= sum(fixed_widths) with empty non-flexible + ratio columns collapses without crash."""
    grid = Table.grid(expand=True)
    slow_grid = _SlowPathTable(
        box=None,
        padding=0,
        collapse_padding=True,
        show_header=False,
        show_footer=False,
        show_edge=False,
        pad_edge=False,
        expand=True,
    )
    for tbl in (grid, slow_grid):
        tbl.add_column()
        tbl.add_column()
        tbl.add_column()
        tbl.add_column(ratio=1)
        tbl.add_column(ratio=3)
        tbl.add_row("", "", "", "北京生产环境核心订单处理服务🚀", "正常 👍🏽")

    con = _make_console(console_width)
    widths = grid._calculate_column_widths(con, con.options)
    assert sum(widths) <= console_width
    assert all(w >= 0 for w in widths)

    _, grid_lines = _assert_fast_matches_slow_measure_and_render(
        grid, slow_grid, console_width
    )
    assert grid_lines
    assert all(cell_len(ln) == console_width for ln in grid_lines)
    assert all(not ln.startswith(DANGLING_PREFIXES) for ln in grid_lines)

    # Tight bordered table where avail_width = width - extra_width (extra_width = 5) is <= sum(fixed_widths)
    bordered = Table(box=box.SQUARE, padding=0, show_header=False, expand=True)
    bordered.add_column()
    bordered.add_column()
    bordered.add_column(ratio=1)
    bordered.add_column(ratio=3)
    bordered.add_row("", "", "北京生产环境核心订单处理服务🚀", "正常 👍🏽")

    bordered_w = console_width + 3  # 4..9 -> avail = -1..4 against fixed_widths sum 2
    con_b = _make_console(bordered_w)
    avail_b = con_b.options.update_width(bordered_w - bordered._extra_width)
    b_widths = bordered._calculate_column_widths(con_b, avail_b)
    assert sum(b_widths) <= max(0, bordered_w - bordered._extra_width)
    assert all(w >= 0 for w in b_widths)

    b_lines = _render_lines(bordered, bordered_w)
    assert b_lines
    if bordered_w >= bordered._extra_width:
        assert all(cell_len(ln) == bordered_w for ln in b_lines)
    else:
        assert all(cell_len(ln) <= bordered._extra_width for ln in b_lines)
    assert all(not ln.startswith(DANGLING_PREFIXES) for ln in b_lines)


# ---------------------------------------------------------------------------
# Proposal #4B: Collapse reuse, exact non-markup/inline emoji, & flat row_buf
# ---------------------------------------------------------------------------


def test_table_collapse_pass_reuses_initial_measurements_and_preserves_subclasses() -> (
    None
):
    """Collapse pass reuses initial measurements for plain str/Text columns and preserves subclasses/mixed cols."""
    measure_col_code = Table._measure_column.__code__

    def _count_measure_column_calls(table: Table, width: int) -> tuple[list[int], int]:
        con = _make_table_console(width=width, markup=True, emoji=True)
        avail = con.options.update_width(width - table._extra_width)
        calls = 0

        def _profiler(frame: FrameType, event: str, arg: object) -> None:
            nonlocal calls
            if event == "call" and frame.f_code is measure_col_code:
                calls += 1

        sys.setprofile(_profiler)
        try:
            widths = table._calculate_column_widths(con, avail)
        finally:
            sys.setprofile(None)
        return widths, calls

    # 1. Collapsing 4-col CJK + emoji plain str/Text table measures each column ONLY once (4 calls, not 8)
    plain_table = Table(box=box.HEAVY_HEAD, padding=(0, 1))
    plain_table.add_column("编号", justify="right", style="cyan", no_wrap=True)
    plain_table.add_column("状态", justify="center", style="green")
    plain_table.add_column("内容", style="white", overflow="fold")
    plain_table.add_column(
        "备注", justify="right", style="magenta", overflow="ellipsis"
    )
    for idx in range(12):
        plain_table.add_row(
            f"#{idx:04d}",
            "東京 🇯🇵",
            "部署成功 🚀 東京サーバー (cafe\u0301) — 🇨🇳/🇺🇸 状態: ✅ 额外超长内容触发折行",
            Text("❤️‍🔥 紧急", style="bold"),
        )
    widths, calls = _count_measure_column_calls(plain_table, width=60)
    assert sum(widths) + plain_table._extra_width <= 60
    assert calls == 4
    _assert_console_fast_vs_slow_sha256_parity(plain_table, width=60)

    # 2. Mixed table (1 plain col + 1 Pretty col) reuses plain col and still re-measures Pretty col (3 calls)
    mixed_table = Table(box=box.SQUARE, padding=(0, 1))
    mixed_table.add_column("名称")
    mixed_table.add_column("配置")
    mixed_table.add_row(
        "北京生产环境核心主力节点名称",
        Pretty({"键甲": "值甲", "键乙": "值乙", "键丙": "值丙"}),
    )
    mixed_widths, mixed_calls = _count_measure_column_calls(mixed_table, width=44)
    assert sum(mixed_widths) + mixed_table._extra_width <= 44
    assert mixed_calls == 3
    _assert_console_fast_vs_slow_sha256_parity(mixed_table, width=44)

    # 3. Subclass overriding _measure_column is still called on BOTH initial and collapse passes (4 calls)
    override_calls = 0

    class _OverrideMeasureTable(Table):
        def _measure_column(
            self, console: Console, options: ConsoleOptions, column: Column
        ) -> Measurement:
            nonlocal override_calls
            override_calls += 1
            return super()._measure_column(console, options, column)

    sub_table = _OverrideMeasureTable(box=box.SQUARE, padding=(0, 1))
    sub_table.add_column("A")
    sub_table.add_column("B")
    sub_table.add_row("superlongcolumnvalueA" * 2, "superlongcolumnvalueB" * 2)
    con_sub = _make_table_console(width=30, markup=True, emoji=True)
    sub_table._calculate_column_widths(
        con_sub, con_sub.options.update_width(30 - sub_table._extra_width)
    )
    assert override_calls == 4

    # 4. Edge-case collapse parity vs _SlowPathTable (padding_overflows, negative padding, ratio, width=0, empty)
    edge_configs: list[tuple[PaddingDimensions, bool, int | None, int]] = [
        ((0, 2), False, None, 10),
        ((0, 2), True, None, 10),
        ((0, -3), False, None, 14),
        ((0, 1), True, 0, 20),
        ((0, 0), False, None, 6),
    ]
    for pad, expand, fixed_w, console_w in edge_configs:
        fast = Table(
            box=box.SQUARE,
            padding=pad,
            expand=expand,
            width=fixed_w,
            show_header=True,
            show_footer=True,
        )
        slow = _SlowPathTable(
            box=box.SQUARE,
            padding=pad,
            expand=expand,
            width=fixed_w,
            show_header=True,
            show_footer=True,
        )
        for tbl in (fast, slow):
            tbl.add_column("甲", footer="底", min_width=4, max_width=12, ratio=1)
            tbl.add_column("乙", footer="尾", width=6, ratio=2)
            tbl.add_column("丙", footer="", min_width=10, max_width=5)
            tbl.add_column("丁", footer="", max_width=0)
            tbl.add_row(
                "简体中文长字符串测试 🚀",
                "[bold]标[/]",
                ":smile: 12:30",
                "",
            )
            tbl.add_row("hello\tworld", "a\nb", "", "x")
        _assert_fast_matches_slow_measure_and_render(fast, slow, console_w)

    # 5. Empty column (show_header=False, show_footer=False, 0 rows) collapsing parity
    empty_fast = Table(box=box.SQUARE, show_header=False, show_footer=False)
    empty_slow = _SlowPathTable(box=box.SQUARE, show_header=False, show_footer=False)
    for tbl in (empty_fast, empty_slow):
        tbl.add_column(min_width=8)
        tbl.add_column(min_width=8)
    _assert_fast_matches_slow_measure_and_render(empty_fast, empty_slow, 12)


def test_table_exact_non_markup_and_inline_emoji_fast_path_and_parity() -> None:
    """Non-markup brackets, colon timestamps, and valid emoji shortcodes stay on fast path with exact parity."""
    render_lines_code = Console.render_lines.__code__
    render_str_code = Console.render_str.__code__

    # 1. Fast-path verification: 0 render_str and 0 render_lines calls for non-markup brackets + colons + emoji codes
    fast_table = Table(box=box.ROUNDED, padding=(0, 1))
    fast_table.add_column("Tag", style="cyan")
    fast_table.add_column("Content", overflow="fold")
    fast_table.add_column("Time", justify="right", style="magenta")
    fast_rows = (
        (
            "[1️⃣/2️⃣]",
            "用户👨‍👩‍👧‍👦登录: เป็นเกมที่ต้องมีความอดทน [1\ufe0f\u20e3/2\ufe0f\u20e3]",
            "12:30",
        ),
        (
            "[中文标签]",
            "Cafe\u0301 메뉴: ラーメン🍜 ¥1,200 \u23f0\ufe0e12:30 👩\u200d🔧",
            "16:00:05",
        ),
        ("[2026-12-02]", "prefix :rocket: and :smile: suffix", "a::b"),
        ("[INFO]", ":warning: :warning-text: :warning-emoji:", "https://a:8080/b"),
        ("[0] [] [ bold]", "[unclosed bracket and [bold[1] text", "key: value :ok:"),
    )
    for row in fast_rows:
        fast_table.add_row(*row)

    for variant in (None, "emoji", "text"):
        con = Console(
            file=io.StringIO(),
            width=72,
            height=120,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            markup=True,
            emoji=True,
            emoji_variant=variant,
            highlight=False,
            _environ={},
        )
        render_lines_calls = 0
        render_str_calls = 0

        def _profiler(frame: FrameType, event: str, arg: object) -> None:
            nonlocal render_lines_calls, render_str_calls
            if event == "call":
                code = frame.f_code
                if code is render_lines_code:
                    render_lines_calls += 1
                elif code is render_str_code:
                    render_str_calls += 1

        sys.setprofile(_profiler)
        try:
            list(con.render(fast_table))
        finally:
            sys.setprofile(None)

        assert render_str_calls == 0
        assert render_lines_calls == 0
        _assert_console_fast_vs_slow_sha256_parity(
            fast_table, width=72, markup=True, emoji=True, emoji_variant=variant
        )

    # 2. Comprehensive parity matrix: escaped brackets, valid markup, non-markup, emoji + control fallback
    mixed_table = Table(
        box=box.HEAVY_HEAD,
        padding=(0, 1),
        show_header=True,
        show_footer=True,
        row_styles=["", "dim"],
    )
    mixed_table.add_column("Esc/Tag", footer="\\[F1]", width=16, overflow="fold")
    mixed_table.add_column("Emoji", footer=":warning-text:", width=18, overflow="fold")
    mixed_table.add_column("Mixed", footer="[1️⃣/2️⃣]", width=20, overflow="ellipsis")
    mixed_table.add_row("\\[123]", ":smile:", "[1️⃣/2️⃣] 12:30")
    mixed_table.add_row("\\[bold]x", ":rocket: ASCII", "[中文标签] :smile:")
    mixed_table.add_row("\\\\[123]", ":warning:", "[2026-12-02] 16:00:05")
    mixed_table.add_row("\\[", ":warning-emoji:", "foo :rocket:\tbar")
    mixed_table.add_row("[bold]hi[/]", ":warning-text:", "foo :rocket:\rbar")
    mixed_table.add_row("[#ff0000]r[/]", ":warning-EMOJI:", "[bold[red]hi[/]")
    mixed_table.add_row("[@click=x]y[/]", ":o\u212a:", "[1][bold]x[/]")
    mixed_table.add_row("[link=https://a.b]L[/]", "a:b:smile:", "[not bold]n[/]")
    mixed_table.add_row("[on red]bg[/]", "메뉴: 12:30", "[bold\nred]nl[/]")
    mixed_table.add_row("[INFO] [A]", "a::b", "[bold[1] unclosed")

    variants: tuple[EmojiVariant | None, ...] = (None, "emoji", "text")
    for markup_flag in (True, False):
        for emoji_flag in (True, False):
            for variant in variants:
                _assert_console_fast_vs_slow_sha256_parity(
                    mixed_table,
                    width=66,
                    markup=markup_flag,
                    emoji=emoji_flag,
                    emoji_variant=variant,
                    canonicalize_links=True,
                )

    # 3. Invalid closing tag MUST still raise MarkupError when markup=True
    bad_table = Table(box=box.SQUARE)
    bad_table.add_column("Bad")
    bad_table.add_row("[/]")
    bad_con = _make_table_console(width=40, markup=True, emoji=True)
    with pytest.raises(MarkupError):
        list(bad_con.render(bad_table))


def test_emoji_replace_fast_short_circuit_and_reference_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_emoji_replace space/empty short-circuit avoids _load_emoji and matches reference regex on all inputs."""
    emoji_replace = emoji_replace_module._emoji_replace
    emoji_re = emoji_replace_module._EMOJI_RE

    # 1. 2-colon strings with space or empty inner return immediately without loading _EMOJI_STATE
    load_calls = 0
    orig_load = emoji_replace_module._load_emoji

    def _counted_load() -> (
        tuple[Callable[[str], str | None], Callable[[re.Match[str]], str]]
    ):
        nonlocal load_calls
        load_calls += 1
        return orig_load()

    monkeypatch.setattr(emoji_replace_module, "_EMOJI_STATE", None)
    monkeypatch.setattr(emoji_replace_module, "_load_emoji", _counted_load)

    for no_load_sample in (
        "no colons at all",
        "single: colon",
        "12:30",
        "Cafe\u0301 메뉴: ラーメン🍜 ¥1,200 \u23f0\ufe0e12:30 👩\u200d🔧",
        "key: value, 12:30",
        "a: b:c",
        "a::b",
        "::",
        ": :",
    ):
        for variant in (None, "emoji", "text"):
            assert (
                emoji_replace(no_load_sample, default_variant=variant) == no_load_sample
            )
    assert load_calls == 0

    # 2. Differential parity against unshortcircuited regex sub across wide edge-case matrix
    def _ref_sub(repl: Callable[[re.Match[str]], str], text: str) -> str:
        return emoji_re.sub(repl, text)

    samples = (
        "",
        "plain text",
        "12:30",
        "16:00:05",
        "https://example.com:8080/path",
        "https://a:8080/b:c",
        "a::b",
        "::",
        ": :",
        "메뉴: ラーメン 12:30",
        "key: value, time: 12:30",
        ":smile:",
        ":SMILE:",
        "prefix :rocket: suffix",
        ":warning:",
        ":warning-text:",
        ":warning-emoji:",
        ":warning-EMOJI:",
        ":warning-foo:",
        ":-emoji:",
        ":-text:",
        ":o\u212a:",
        ":ok:",
        ":côte_d’ivoire:",
        ":keycap_1:",
        ":keycap_1-text:",
        ":keycap_1-emoji:",
        ":man_mechanic:",
        ":thumbs_up_medium_skin_tone:",
        "a:b:smile:",
        ":smile: :rocket: 12:30",
        "a:[1]-emoji:b",
        "a:smile:[1]:rocket:",
        ":smile[1]:",
        "a:b[1]:smile:",
    )
    for sample in samples:
        for variant in (None, "emoji", "text", "invalid"):
            got = emoji_replace(sample, default_variant=variant)
            expected = emoji_replace(
                sample, default_variant=variant, _emoji_sub=_ref_sub
            )
            assert got == expected, (sample, variant, got, expected)


@pytest.mark.parametrize(
    "table_box",
    [
        box.HEAVY_HEAD,
        box.ROUNDED,
        box.SQUARE,
        box.SIMPLE,
        box.MINIMAL,
        box.ASCII,
        None,
    ],
)
@pytest.mark.parametrize("show_edge", [True, False])
def test_table_flat_single_line_row_buf_parity_and_bailouts(
    table_box: box.Box | None,
    show_edge: bool,
) -> None:
    """Flat single-line row_buf fast path and all mid-row/col-0/0-line bailouts match slow path identically."""
    # 1. Pure single-line multi-column & single-column tables across show_lines, leading, end_section, row_styles
    for show_lines, leading in ((False, 0), (True, 0), (False, 1)):
        for single_col in (False, True):
            tbl = Table(
                box=table_box,
                show_edge=show_edge,
                show_header=True,
                show_footer=True,
                show_lines=show_lines,
                leading=leading,
                row_styles=["on blue", "on red"],
            )
            tbl.add_column("ID", footer="Tot", justify="right", style="cyan")
            if not single_col:
                tbl.add_column("Msg", footer="End", justify="left", style="")
                tbl.add_column("Tag", footer="Ok", justify="center", style="green")
            for idx in range(3):
                if single_col:
                    tbl.add_row(f"#{idx}", end_section=(idx == 1))
                else:
                    tbl.add_row(
                        f"#{idx}",
                        f"[1️⃣/2️⃣] row {idx} 12:30",
                        "[bold]ok[/]" if idx == 1 else Text("plain", style="yellow"),
                        end_section=(idx == 1),
                    )
            _assert_console_fast_vs_slow_sha256_parity(tbl, width=70)

    # 2. Single-row tables (first == last): header-only, footer-only, single data row
    for sh, sf, add_data in (
        (True, False, False),
        (False, True, False),
        (False, False, True),
    ):
        one_tbl = Table(
            box=table_box,
            show_edge=show_edge,
            show_header=sh,
            show_footer=sf,
            row_styles=["dim"],
        )
        one_tbl.add_column("H1", footer="F1", style="cyan")
        one_tbl.add_column("H2", footer="F2", style="magenta")
        if add_data:
            one_tbl.add_row("A", "B")
        _assert_console_fast_vs_slow_sha256_parity(one_tbl, width=40)

    # 3. Bailout scenarios: mid-row wrap, col-0 wrap, vertical align, padding variants, linked style
    for vertical in ("top", "middle", "bottom"):
        for pad in ((0, 0), (0, 1), (1, 1), (0, 2, 0, 0), (0, 0, 0, 2)):
            bail_tbl = Table(
                box=table_box,
                show_edge=show_edge,
                padding=pad,
                show_header=True,
                show_footer=True,
                row_styles=["", "on black"],
            )
            link_style = Style(color="cyan", link="https://example.com/flat")
            bail_tbl.add_column(
                "C0", footer="F0", width=6, vertical=vertical, style=link_style
            )
            bail_tbl.add_column(
                "C1", footer="F1", width=8, vertical=vertical, overflow="fold"
            )
            bail_tbl.add_column(
                "C2", footer="F2", width=6, vertical=vertical, style="green"
            )
            # Row 0: pure single-line
            bail_tbl.add_row("a", "ok", "z")
            # Row 1: mid-row bailout (col 0 = 1 line, col 1 = wraps to 3 lines, col 2 = 1 line)
            bail_tbl.add_row("b", "简体中文折行测试内容 🚀", "y")
            # Row 2: col-0 bailout (col 0 = 2 lines, col 1 = 1 line, col 2 = 1 line)
            bail_tbl.add_row("x1\nx2", "short", "w")
            _assert_console_fast_vs_slow_sha256_parity(
                bail_tbl, width=50, canonicalize_links=True
            )

    # 4. Zero-line column bailouts (width=0 / inner_width=0 on col 0, col 1, and ALL columns -> row_height==0)
    for col_widths in ((0, 4), (4, 0), (0, 0), (2, 2)):
        zero_tbl = Table(
            box=table_box,
            show_edge=show_edge,
            padding=(0, 1),
            show_header=True,
            show_footer=True,
        )
        zero_tbl.add_column("A", footer="FA")
        zero_tbl.add_column("B", footer="FB")
        zero_tbl.add_row("hello", "world")
        con_fast = _make_table_console(width=20, markup=True, emoji=True)
        con_slow = _make_slow_table_console(width=20, markup=True, emoji=True)
        opts = con_fast.options.update(width=20, highlight=False, height=None)
        assert list(zero_tbl._render(con_fast, opts, list(col_widths))) == list(
            zero_tbl._render(con_slow, opts, list(col_widths))
        )

    # 5. Partial generator consumption via islice matches exact prefix of full render
    part_tbl = Table(box=table_box, show_edge=show_edge, padding=(0, 1))
    part_tbl.add_column("A", style="cyan")
    part_tbl.add_column("B", style="magenta")
    for idx in range(5):
        part_tbl.add_row(f"r{idx}", f"v{idx}")
    con_p = _make_table_console(width=40, markup=True, emoji=True)
    full_segs = list(con_p.render(part_tbl))
    partial_segs = list(islice(con_p.render(part_tbl), 12))
    assert partial_segs == full_segs[:12]


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_table_4b_cjk_emoji_non_markup_and_flat_parity_all_21_unicode_versions(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """Proposal #4B collapse reuse, non-markup/inline emoji, & flat row_buf match slow path on all 21 versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)

    # 1. Collapsing wrapped CJK + emoji + non-markup + colon + shortcode table
    wrap_tbl = Table(
        box=box.HEAVY_HEAD,
        padding=(0, 1),
        show_header=True,
        show_footer=True,
        row_styles=["", "dim"],
    )
    wrap_tbl.add_column(
        "编号", footer="总", justify="right", style="cyan", no_wrap=True
    )
    wrap_tbl.add_column("状态", footer="态", justify="center", style="green")
    wrap_tbl.add_column("内容", footer="尾", style="white", overflow="fold")
    wrap_tbl.add_column(
        "备注", footer="注", justify="right", style="magenta", overflow="ellipsis"
    )
    wrap_tbl.add_row(
        "#0001",
        "東京 🇯🇵",
        "用户👨‍👩‍👧‍👦登录: เป็นเกมที่ต้องมีความอดทน [1\ufe0f\u20e3/2\ufe0f\u20e3]",
        ":smile: 12:30",
    )
    wrap_tbl.add_row(
        "#0002",
        "❤\ufe0f\u200d🔥 紧急",
        "Cafe\u0301 메뉴: ラーメン🍜 ¥1,200 \u23f0\ufe0e12:30 👩\u200d🔧",
        ":warning-text:",
    )
    wrap_tbl.add_row(
        "#0003",
        "👍\U0001f3fd 🇨🇳",
        "\\[123] [bold]高亮[/] [中文标签] :warning-emoji:",
        "16:00:05",
    )
    _assert_console_fast_vs_slow_sha256_parity(wrap_tbl, width=76)

    # 2. Flat single-line CJK + emoji + ASCII table
    flat_tbl = Table(
        box=box.ROUNDED,
        padding=(0, 1),
        show_header=True,
        show_footer=True,
        row_styles=["", "dim"],
    )
    flat_tbl.add_column("ID", footer="Sum", justify="right", style="cyan")
    flat_tbl.add_column("Tag", footer="T", justify="left", style="green")
    flat_tbl.add_column("Val", footer="V", justify="center", style="magenta")
    flat_tbl.add_row("#1", "[1️⃣/2️⃣]", "中文 🚀 12:30")
    flat_tbl.add_row("#2", "[INFO]", ":warning: 👍\U0001f3fd")
    flat_tbl.add_row("#3", "ASCII", "cafe\u0301 🇺🇸")
    _assert_console_fast_vs_slow_sha256_parity(flat_tbl, width=80)


def _make_markup_console(
    width: int,
    *,
    markup: bool = True,
    highlight: bool = True,
    emoji: bool = True,
) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=25,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=markup,
        highlight=highlight,
        emoji=emoji,
        _environ={},
    )


def test_table_title_and_caption_honor_options_markup() -> None:
    """Table title/caption forward options.markup while preserving highlight=False and emoji default."""
    bad_path = "[/var/log/中文.log]"

    # 1. Per-call markup=False overrides Console(markup=True) for title, caption, and cells.
    tbl_literal = Table(
        title=f"状态 12345 {bad_path}",
        caption=f"[bold red]脚注[/bold red] {bad_path}",
        box=box.SQUARE,
        show_footer=True,
        expand=True,
    )
    tbl_literal.add_column(bad_path, footer=bad_path)
    tbl_literal.add_row(bad_path)

    con_on = _make_markup_console(60, markup=True, highlight=True)
    con_on.print(tbl_literal, markup=False, highlight=True)
    plain = con_on.export_text(clear=False, styles=False)
    styled = con_on.export_text(styles=True)
    assert f"状态 12345 {bad_path}" in plain
    assert f"[bold red]脚注[/bold red] {bad_path}" in plain
    assert plain.count(bad_path) == 5
    assert "\x1b[1;31m" not in styled
    # Table annotations keep highlight=False even when console.print(..., highlight=True).
    assert f"状态 12345 {bad_path}" in styled

    # 2. Console(markup=False) default works when options.markup is None.
    con_off = _make_markup_console(60, markup=False)
    con_off.print(tbl_literal)
    plain_off = con_off.export_text(styles=False)
    assert f"状态 12345 {bad_path}" in plain_off
    assert f"[bold red]脚注[/bold red] {bad_path}" in plain_off

    # 3. Per-call markup=True overrides Console(markup=False) for title and caption.
    tbl_markup = Table(
        title="[bold red]中文标题[/bold red]",
        caption="[bold green]中文脚注[/bold green]",
        box=box.SQUARE,
        expand=True,
    )
    tbl_markup.add_column("列")
    tbl_markup.add_row("值")
    con_override = _make_markup_console(40, markup=False)
    con_override.print(tbl_markup, markup=True)
    plain_ov = con_override.export_text(clear=False, styles=False)
    styled_ov = con_override.export_text(styles=True)
    assert "中文标题" in plain_ov
    assert "中文脚注" in plain_ov
    assert "[bold red]" not in plain_ov
    assert "[bold green]" not in plain_ov
    assert "\x1b[1;3;31m中文标题\x1b[0m" in styled_ov
    assert "\x1b[1;2;3;32m中文脚注\x1b[0m" in styled_ov

    for err_tbl in (
        Table(title=bad_path, box=box.SQUARE),
        Table(caption=bad_path, box=box.SQUARE),
    ):
        err_tbl.add_column("列")
        err_tbl.add_row("值")
        with pytest.raises(MarkupError):
            _make_markup_console(40, markup=False).print(err_tbl, markup=True)

    # 4. Console(emoji=False) stays honored when markup=False.
    tbl_emoji = Table(
        title=f":smile: {bad_path}",
        caption=f":rocket: {bad_path}",
        box=box.SQUARE,
        expand=True,
    )
    tbl_emoji.add_column("列")
    tbl_emoji.add_row("值")
    con_no_emoji = _make_markup_console(60, markup=True, emoji=False)
    con_no_emoji.print(tbl_emoji, markup=False)
    plain_ne = con_no_emoji.export_text(styles=False)
    assert f":smile: {bad_path}" in plain_ne
    assert f":rocket: {bad_path}" in plain_ne

    # 5. Pre-built Text title/caption remain literal regardless of markup=True.
    tbl_text = Table(
        title=Text(bad_path), caption=Text(bad_path), box=box.SQUARE, expand=True
    )
    tbl_text.add_column("列")
    tbl_text.add_row("值")
    con_text = _make_markup_console(60, markup=True)
    con_text.print(tbl_text, markup=True)
    assert con_text.export_text(styles=False).count(bad_path) == 2


def test_rule_title_honors_options_markup_and_highlight() -> None:
    """Rule title forwards options.markup and options.highlight while preserving defaults."""
    from rich.align import AlignMethod
    from rich.rule import Rule

    bad_path = "[/var/log/中文.log]"

    # 1. Per-call markup=False overrides Console(markup=True) for all alignments.
    alignments: tuple[AlignMethod, ...] = ("left", "center", "right")
    for align in alignments:
        con_on = _make_markup_console(40, markup=True)
        con_on.print(Rule(bad_path, align=align), markup=False)
        line = con_on.export_text(styles=False).splitlines()[0]
        assert bad_path in line
        assert cell_len(line) == 40

    # 2. Console(markup=False) default works when options.markup is None.
    con_off = _make_markup_console(40, markup=False)
    con_off.print(Rule(bad_path))
    assert bad_path in con_off.export_text(styles=False)

    # 3. Per-call markup=True overrides Console(markup=False).
    con_ov = _make_markup_console(40, markup=False, highlight=False)
    con_ov.print(Rule("[bold green]中文[/bold green]"), markup=True)
    plain_ov = con_ov.export_text(clear=False, styles=False)
    styled_ov = con_ov.export_text(styles=True)
    assert "中文" in plain_ov
    assert "[bold green]" not in plain_ov
    assert "\x1b[1;32m中文\x1b[0m" in styled_ov

    with pytest.raises(MarkupError):
        _make_markup_console(40, markup=False).print(Rule(bad_path), markup=True)

    # 4. options.highlight overrides Console._highlight and None preserves Console default.
    con_hl_default = _make_markup_console(40, highlight=True)
    con_hl_default.print(Rule("状态 12345"))
    assert "\x1b[1;36m12345\x1b[0m" in con_hl_default.export_text(styles=True)

    con_hl_off = _make_markup_console(40, highlight=True)
    con_hl_off.print(Rule("状态 12345"), highlight=False)
    styled_hl_off = con_hl_off.export_text(styles=True)
    assert "状态 12345" in styled_hl_off
    assert "\x1b[1;36m12345\x1b[0m" not in styled_hl_off

    con_hl_on = _make_markup_console(40, highlight=False)
    con_hl_on.print(Rule("状态 12345"), highlight=True)
    assert "\x1b[1;36m12345\x1b[0m" in con_hl_on.export_text(styles=True)

    # 5. Console(emoji=False) stays honored when markup=False.
    con_no_emoji = _make_markup_console(40, markup=True, emoji=False)
    con_no_emoji.print(Rule(f":smile: {bad_path}"), markup=False)
    assert f":smile: {bad_path}" in con_no_emoji.export_text(styles=False)


def test_columns_items_and_title_honor_options_markup_and_highlight() -> None:
    """Columns string items (render + measure) and title forward options.markup and options.highlight."""
    bad_path = "[/var/log/中文.log]"

    # 1. Per-call markup=False overrides Console(markup=True) on render and measure.
    cols_literal = Columns([bad_path, "[bold]条目[/bold]"], title=bad_path)
    con_on = _make_markup_console(60, markup=True, highlight=False)
    con_on.print(cols_literal, markup=False)
    plain = con_on.export_text(clear=False, styles=False)
    styled = con_on.export_text(styles=True)
    assert plain.count(bad_path) == 2
    assert "[bold]条目[/bold]" in plain
    assert "\x1b[1m条目\x1b[0m" not in styled

    measured_off = Measurement.get(
        con_on, con_on.options.update(markup=False), Columns([bad_path])
    )
    assert measured_off == Measurement(cell_len(bad_path), cell_len(bad_path))

    # 2. Console(markup=False) default works when options.markup is None.
    con_off = _make_markup_console(60, markup=False, highlight=False)
    con_off.print(cols_literal)
    assert con_off.export_text(styles=False).count(bad_path) == 2

    # 3. Per-call markup=True overrides Console(markup=False) on render and measure.
    cols_markup = Columns(
        ["[bold red]中文[/bold red]"], title="[bold green]标题[/bold green]"
    )
    con_ov = _make_markup_console(40, markup=False, highlight=False)
    con_ov.print(cols_markup, markup=True)
    plain_ov = con_ov.export_text(clear=False, styles=False)
    styled_ov = con_ov.export_text(styles=True)
    assert "中文" in plain_ov
    assert "标题" in plain_ov
    assert "[bold red]" not in plain_ov
    assert "[bold green]" not in plain_ov
    assert "\x1b[1;31m中文\x1b[0m" in styled_ov
    assert "\x1b[1;3;32m标题\x1b[0m" in styled_ov

    measured_on = Measurement.get(
        con_ov,
        con_ov.options.update(markup=True),
        Columns(["[bold red]中文[/bold red]"]),
    )
    assert measured_on == Measurement(4, 4)

    with pytest.raises(MarkupError):
        _make_markup_console(40, markup=False).print(Columns([bad_path]), markup=True)

    # 4. options.highlight overrides Console._highlight and None preserves Console default.
    con_hl_default = _make_markup_console(40, highlight=True)
    con_hl_default.print(Columns(["状态 12345"]))
    assert "\x1b[1;36m12345\x1b[0m" in con_hl_default.export_text(styles=True)

    con_hl_off = _make_markup_console(40, highlight=True)
    con_hl_off.print(Columns(["状态 12345"]), highlight=False)
    styled_hl_off = con_hl_off.export_text(styles=True)
    assert "状态 12345" in styled_hl_off
    assert "\x1b[1;36m12345\x1b[0m" not in styled_hl_off

    con_hl_on = _make_markup_console(40, highlight=False)
    con_hl_on.print(Columns(["状态 12345"]), highlight=True)
    assert "\x1b[1;36m12345\x1b[0m" in con_hl_on.export_text(styles=True)

    # 5. Console(emoji=False) stays honored when markup=False.
    con_no_emoji = _make_markup_console(40, markup=True, emoji=False)
    con_no_emoji.print(Columns([f":smile: {bad_path}"]), markup=False)
    assert f":smile: {bad_path}" in con_no_emoji.export_text(styles=False)


_OSC8_SPAN_RE = re.compile(
    r"\x1b\]8;id=([^;]+);([^\x1b]+)\x1b\\(.*?)\x1b\]8;;\x1b\\",
    re.DOTALL,
)


def _split_table_row_cells(
    segments: list[Segment], border_char: str = "│"
) -> list[list[list[Segment]]]:
    """Extract cell segment slices per rendered content row for a bordered table."""
    rows: list[list[list[Segment]]] = []
    for line in Segment.split_lines(segments):
        if not line or line[0].text != border_char:
            continue
        cells: list[list[Segment]] = []
        current: list[Segment] = []
        for seg in line[1:]:
            if seg.text == border_char:
                cells.append(current)
                current = []
            else:
                current.append(seg)
        rows.append(cells)
    return rows


@pytest.mark.parametrize("vertical", ["top", "middle", "bottom"])
@pytest.mark.parametrize("padding", [(0, 0), (0, 1), (1, 2)])
def test_table_osc8_linked_cell_unifies_content_padding_and_vertical_align_cjk(
    vertical: VerticalAlignMethod,
    padding: tuple[int, int],
) -> None:
    """Linked column cells unify one _link_id across content, padding, and vertical filler lines."""
    url = "https://example.com/cjk-cell"
    col_style = Style(color="cyan", link=url)
    orig_id = col_style._link_id

    def _populate(tbl: Table) -> None:
        tbl.add_column("名称", style=col_style, vertical=vertical, width=10)
        tbl.add_column("中文说明", width=12, overflow="fold")
        tbl.add_row("状态OK", "北京节点部署成功：中英文混排超长描述自动折行测试🚀")
        tbl.add_row(
            Text.assemble(("热", "bold"), " 节点"),
            "上海集群高可用同步状态监控报告：多行中文内容展示",
        )
        tbl.add_row(
            Panel.fit("徽章", box=box.DOUBLE, padding=(0, 0)),
            "广州节点多行说明第一段第二段第三段第四段第五段第六段",
        )
        tbl.add_row(
            Padding("内距", (0, 1)),
            "深圳节点多行中文描述确保触发垂直对齐补齐空行逻辑",
        )

    fast_tbl = Table(box=box.SQUARE, padding=padding, show_header=True)
    slow_tbl = _SlowPathTable(box=box.SQUARE, padding=padding, show_header=True)
    _populate(fast_tbl)
    _populate(slow_tbl)

    # 1. Exact Console fast path matches _SlowPathTable AND _ForcedSlowTableConsole fallback
    con_fast = _make_console(width=34)
    con_slow = _make_slow_table_console(width=34, markup=False, emoji=True)
    fast_segs = list(con_fast.render(fast_tbl))
    slow_con_segs = list(con_slow.render(fast_tbl))
    _assert_fast_matches_slow_segments_and_ansi(fast_tbl, slow_tbl, width=34)
    assert fast_segs == slow_con_segs
    assert _canonical_segment_link_ids(fast_segs) == _canonical_segment_link_ids(
        slow_con_segs
    )

    # 2. Borders and newlines never carry any OSC-8 link
    for seg in fast_segs:
        if seg.text in ("│", "┌", "┬", "┐", "├", "┼", "┤", "└", "┴", "┘", "\n") or (
            seg.text and set(seg.text) <= set("┌┬┐├┼┤└┴┘─")
        ):
            assert seg.style is None or seg.style.link is None

    # 3. Group body lines per logical data row and verify ONE fresh _link_id per linked cell
    all_rows = _split_table_row_cells(fast_segs)
    # Header row is lines until the separator; verify every body line has col0 linked & col1 unlinked
    # Header has 1 content line + top/bottom padding lines = 1 + 2 * padding[0]
    header_height = 1 + 2 * padding[0]
    body_rows = all_rows[header_height:]
    assert len(body_rows) >= 8

    # Col 1 is never linked on any body line; col 0 is linked on EVERY segment of EVERY body line
    for row_cells in body_rows:
        assert len(row_cells) == 2
        assert all(seg.style is None or seg.style.link is None for seg in row_cells[1])
        assert row_cells[0]
        for seg in row_cells[0]:
            assert seg.style is not None
            assert seg.style.link == url
            assert seg.style._link_id != ""
            assert seg.style._link_id != orig_id

    # Partition body lines into contiguous runs by col0 _link_id: must be exactly 4 cells (one ID each!)
    run_ids: list[str] = []
    for row_cells in body_rows:
        line_ids = {
            seg.style._link_id
            for seg in row_cells[0]
            if seg.style is not None and seg.style.link == url
        }
        assert len(line_ids) == 1
        lid = next(iter(line_ids))
        if not run_ids or run_ids[-1] != lid:
            run_ids.append(lid)
    assert len(run_ids) == 4
    assert len(set(run_ids)) == 4
    assert col_style._link_id == orig_id


@pytest.mark.parametrize("table_box", [box.SQUARE, box.SIMPLE, None])
@pytest.mark.parametrize("vertical", ["top", "middle", "bottom"])
@pytest.mark.parametrize("padding", [(0, 0), (0, 1)])
def test_table_osc8_linked_header_footer_and_row_styles_unify_per_cell_without_bleed(
    table_box: box.Box | None,
    vertical: VerticalAlignMethod,
    padding: tuple[int, int],
) -> None:
    """Linked header/footer/row_styles/row.style unify one _link_id per cell without border bleed."""
    hdr_link = Style(color="cyan", link="https://example.com/header")
    ftr_link = Style(color="magenta", link="https://example.com/footer")
    row_link = Style(color="yellow", bgcolor="black", link="https://example.com/row")
    row_override_link = Style(color="green", link="https://example.com/row-override")

    table = Table(
        box=table_box,
        padding=padding,
        show_header=True,
        show_footer=True,
        header_style=hdr_link,
        footer_style=ftr_link,
        row_styles=[row_link, ""],
    )
    table.add_column(
        "标题",
        footer="页脚",
        vertical=vertical,
        width=8,
        header_style=Style(bold=True),
        footer_style=Style(italic=True),
    )
    table.add_column(
        "详细\n说明",
        footer="汇总\n两行",
        vertical=vertical,
        width=10,
        overflow="fold",
    )
    table.add_row("短格", "中文长文本自动换行到多行测试")
    table.add_row("次行", "第二行中文多行内容覆盖行样式", style=row_override_link)

    # Fast vs _ForcedSlowTableConsole exact parity
    fast_segs, _ = _assert_console_fast_vs_slow_sha256_parity(
        table, width=32, markup=False, canonicalize_links=True
    )

    # Verify exact number of distinct _link_ids per URL:
    # header: 2 cells -> 2 IDs; row 0: 2 cells -> 2 IDs; row 1: 2 cells -> 2 IDs; footer: 2 cells -> 2 IDs
    ids_by_url: dict[str, set[str]] = {}
    for seg in fast_segs:
        if seg.text == "\n":
            assert seg.style is None
            continue
        if seg.text in ("│", "┌", "┬", "┐", "├", "┼", "┤", "└", "┴", "┘") or (
            seg.text and set(seg.text) <= set("┌┬┐├┼┤└┴┘─")
        ):
            assert seg.style is None or seg.style.link is None
            continue
        if seg.style is not None and seg.style.link:
            ids_by_url.setdefault(seg.style.link, set()).add(seg.style._link_id)

    assert len(ids_by_url["https://example.com/header"]) == 2
    assert len(ids_by_url["https://example.com/row"]) == 2
    assert len(ids_by_url["https://example.com/row-override"]) == 2
    assert len(ids_by_url["https://example.com/footer"]) == 2
    all_ids = set().union(*ids_by_url.values())
    assert len(all_ids) == 8

    # For box.SIMPLE, column divider spaces must NOT carry any row/header/footer link
    if table_box is box.SIMPLE:
        for line in Segment.split_lines(fast_segs):
            # In box.SIMPLE with 2 columns, a single unlinked space separates col0 and col1
            if any(seg.style and seg.style.link for seg in line):
                unlinked_spaces = [
                    seg
                    for seg in line
                    if seg.text == " " and (seg.style is None or seg.style.link is None)
                ]
                assert len(unlinked_spaces) >= 1


@pytest.mark.parametrize("padding", [(0, 0), (0, 1), (1, 1)])
@pytest.mark.parametrize("vertical", ["top", "middle", "bottom"])
def test_table_osc8_inner_links_distinct_and_same_url_preserved_in_linked_cell(
    padding: tuple[int, int],
    vertical: VerticalAlignMethod,
) -> None:
    """Inner distinct/same-URL links and control segments stay intact inside a unified linked cell."""
    outer_url = "https://example.com/outer"
    inner_url = "https://example.com/inner"
    outer_style = Style(color="cyan", link=outer_url)

    class _ControlAndVerticalCell:
        vertical: VerticalAlignMethod = "bottom"

        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            yield Segment("前")
            yield Segment("", control=[(ControlType.BELL,)])
            yield Segment("后")

        def __rich_measure__(
            self, console: Console, options: ConsoleOptions
        ) -> Measurement:
            return Measurement(4, 4)

    inner_distinct_style = Style(bold=True, link=inner_url)
    inner_same_style = Style(bold=True, link=outer_url)
    distinct_text = Text.assemble("外", ("内链", inner_distinct_style), "尾")
    distinct_text.stylize(
        "italic", 2, 3
    )  # splits inner link into 2 segments: "内", "链"
    same_url_text = Text.assemble("外", ("同链", inner_same_style), "尾")
    same_url_text.stylize("italic", 2, 3)  # splits same-URL inner link into 2 segments

    table = Table(box=box.SQUARE, padding=padding, show_header=False)
    table.add_column("A", style=outer_style, vertical=vertical, width=12)
    table.add_column("B", width=8, overflow="fold")
    table.add_row(distinct_text, "中文多行描述撑高本行")
    table.add_row(same_url_text, "中文多行描述撑高本行")
    table.add_row(
        f"[bold]粗[/bold][link={inner_url}]标[/link]尾",
        "中文多行描述撑高本行",
    )
    table.add_row(_ControlAndVerticalCell(), "中文多行描述撑高本行")

    fast_segs, _ = _assert_console_fast_vs_slow_sha256_parity(
        table, width=30, markup=True, canonicalize_links=True
    )

    body_rows = _split_table_row_cells(fast_segs)
    # 4 logical rows; each row has height = len(col1 wrapped lines) + 2 * padding[0]
    row_h = len(body_rows) // 4
    assert len(body_rows) == 4 * row_h
    assert row_h >= 3

    # Row 0: distinct inner URL keeps ONE inner _link_id across its 2 styled segments,
    # while all outer segments + padding + align fill unify under ONE distinct outer _link_id
    r0_segs = [seg for row in body_rows[0:row_h] for seg in row[0]]
    r0_inner = [seg for seg in r0_segs if seg.style and seg.style.link == inner_url]
    r0_outer = [seg for seg in r0_segs if seg.style and seg.style.link == outer_url]
    assert len(r0_inner) == 2
    assert "".join(seg.text for seg in r0_inner) == "内链"
    r0_inner_ids = {seg.style._link_id for seg in r0_inner if seg.style}
    assert len(r0_inner_ids) == 1 and "" not in r0_inner_ids
    r0_outer_ids = {seg.style._link_id for seg in r0_outer if seg.style}
    assert len(r0_outer_ids) == 1 and "" not in r0_outer_ids
    assert r0_outer_ids != r0_inner_ids
    assert outer_style._link_id not in r0_outer_ids

    # Row 1: same-URL inner link keeps ONE inner _link_id across its 2 styled segments,
    # distinct from the unified outer cell _link_id across outer content + padding + align fill
    r1_segs = [seg for row in body_rows[row_h : 2 * row_h] for seg in row[0]]
    r1_same = [seg for seg in r1_segs if seg.text in ("同", "链")]
    r1_other = [seg for seg in r1_segs if seg.text not in ("同", "链")]
    assert len(r1_same) == 2
    assert "".join(seg.text for seg in r1_same) == "同链"
    r1_same_ids = {
        seg.style._link_id
        for seg in r1_same
        if seg.style is not None and seg.style.link == outer_url
    }
    assert len(r1_same_ids) == 1 and "" not in r1_same_ids
    r1_other_ids = {
        seg.style._link_id
        for seg in r1_other
        if seg.style is not None and seg.style.link == outer_url
    }
    assert len(r1_other_ids) == 1 and "" not in r1_other_ids
    assert r1_other_ids != r1_same_ids

    # Row 2: markup styled-but-unlinked [bold]粗[/bold] unifies with outer pad/fill; inner markup link is distinct
    r2_segs = [seg for row in body_rows[2 * row_h : 3 * row_h] for seg in row[0]]
    r2_inner = [seg for seg in r2_segs if seg.style and seg.style.link == inner_url]
    r2_outer = [seg for seg in r2_segs if seg.style and seg.style.link == outer_url]
    assert "".join(seg.text for seg in r2_inner) == "标"
    assert len({seg.style._link_id for seg in r2_inner if seg.style}) == 1
    r2_outer_ids = {seg.style._link_id for seg in r2_outer if seg.style}
    assert len(r2_outer_ids) == 1
    assert any("粗" in seg.text and seg.style and seg.style.bold for seg in r2_outer)

    # Row 3: control segment stays unstyled with control intact; all text + padding + align fill unify
    r3_segs = [seg for row in body_rows[3 * row_h : 4 * row_h] for seg in row[0]]
    ctrl_segs = [seg for seg in r3_segs if seg.control is not None]
    assert ctrl_segs == [Segment("", None, [(ControlType.BELL,)])]
    r3_non_ctrl = [seg for seg in r3_segs if seg.control is None]
    r3_ids = {
        seg.style._link_id
        for seg in r3_non_ctrl
        if seg.style is not None and seg.style.link == outer_url
    }
    assert len(r3_ids) == 1


def test_table_osc8_reused_style_repeated_print_export_html_and_unlinked_parity() -> (
    None
):
    """Reused Style(link=...) mints fresh IDs across prints, groups export_html cleanly, and keeps unlinked parity."""
    url = "https://example.com/reused"
    shared = Style(color="cyan", link=url)
    orig_id = shared._link_id
    # Prime Style._add cache before rendering to ensure cache entries are never mutated
    cached_combo = shared._add(Style(bold=True))
    orig_cached_id = cached_combo._link_id

    for pad in ((0, 0), (0, 1)):
        tbl = Table(box=box.SQUARE, padding=pad, show_header=False)
        tbl.add_column("A", style=shared, vertical="middle", width=10)
        tbl.add_column("B", width=8, overflow="fold")
        tbl.add_row(Text.assemble(("中", "bold"), "文"), "超长中文描述触发多行换行")
        tbl.add_row("OK", "第二行中文折行触发垂直填充")

        con1 = _make_console(width=28)
        con2 = _make_console(width=28)
        con1.print(tbl)
        con2.print(tbl)

        raw1 = cast(io.StringIO, con1.file).getvalue()
        raw2 = cast(io.StringIO, con2.file).getvalue()
        links1 = _OSC8_SPAN_RE.findall(raw1)
        links2 = _OSC8_SPAN_RE.findall(raw2)
        ids1 = {lid for lid, u, _ in links1 if u == url}
        ids2 = {lid for lid, u, _ in links2 if u == url}
        assert len(ids1) == 2
        assert len(ids2) == 2
        assert ids1.isdisjoint(ids2)
        assert orig_id not in ids1 and orig_id not in ids2

        # export_html groups content + padding on each cell line into ONE <a> tag; borders stay outside <a>
        html = con1.export_html(inline_styles=True)
        body_row_count = len(
            _split_table_row_cells(list(_make_console(28).render(tbl)))
        )
        assert html.count(f'<a href="{url}">') == body_row_count
        assert f'<a href="{url}">│' not in html
        assert "│</a>" not in html

    assert shared._link_id == orig_id
    assert cached_combo._link_id == orig_cached_id

    # Exact segment identity & parity for unlinked cells (plain str, Text, wrapped CJK, vertical align)
    unlinked = Table(
        box=box.SQUARE,
        padding=(0, 1),
        show_header=True,
        show_footer=True,
        row_styles=["", "dim"],
    )
    unlinked.add_column("名称", footer="合计", style="cyan", vertical="middle", width=8)
    unlinked.add_column("说明", footer="结束", style="white", width=10, overflow="fold")
    unlinked.add_row("节点A", "中文长说明自动换行验证未链接单元格零回归")
    unlinked.add_row(Text("节点B", style="bold"), "第二行中文折行测试")
    unlinked_segs, _ = _assert_console_fast_vs_slow_sha256_parity(
        unlinked, width=28, markup=False, canonicalize_links=False
    )
    assert all(seg.style is None or seg.style.link is None for seg in unlinked_segs)

    # Zero-height renderable across all columns in a linked row still yields unstyled blank (no link bleed)
    class _ZeroLine:
        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            if False:
                yield Segment("")

        def __rich_measure__(
            self, console: Console, options: ConsoleOptions
        ) -> Measurement:
            return Measurement(0, 0)

    zero_fast = Table(box=box.SQUARE, padding=0, row_styles=[shared], show_header=False)
    zero_slow = _SlowPathTable(
        box=box.SQUARE, padding=0, row_styles=[shared], show_header=False
    )
    for zt in (zero_fast, zero_slow):
        zt.add_column("A", style=shared, width=4)
        zt.add_column("B", width=4)
        zt.add_row(_ZeroLine(), _ZeroLine())
    zero_segs, _ = _assert_fast_matches_slow_segments_and_ansi(
        zero_fast, zero_slow, width=20
    )
    assert all(seg.style is None or seg.style.link is None for seg in zero_segs)
