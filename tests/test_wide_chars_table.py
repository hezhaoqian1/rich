"""Regression & randomized layout invariant tests for Rich Table (wide CJK/emoji + edge options)."""

from __future__ import annotations

import functools
import io
import os
import random
import re
import subprocess
import sys
from collections.abc import Callable, Iterable
from types import FunctionType, SimpleNamespace
from typing import cast

import pytest

import rich
from rich import box
from rich.align import Align, VerticalAlignMethod
from rich.cells import cell_len, split_graphemes
from rich.color import ColorSystem
from rich.console import (
    Console,
    ConsoleOptions,
    HighlighterType,
    JustifyMethod,
    OverflowMethod,
    RenderableType,
    RenderResult,
)
from rich.measure import Measurement
from rich.padding import Padding, PaddingDimensions
from rich.panel import Panel
from rich.pretty import Pretty
from rich.segment import ControlType, Segment
from rich.style import Style, StyleType
from rich.table import Column, Table, _Cell
from rich.text import Text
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


def test_console_instance_render_str_monkeypatch_measures_and_renders_intact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Instance-monkeypatched console.render_str must apply to both Table measurement and rendering."""
    console = _make_console(width=40)

    def _inst_render_str(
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
        return Text(f"INST:{text}", style=style, justify=justify, overflow=overflow)

    monkeypatch.setattr(console, "render_str", _inst_render_str)
    assert "render_str" in console.__dict__

    table = Table(box=box.SQUARE)
    table.add_column("A")
    table.add_row("hi")

    measurement = table.__rich_measure__(console, console.options)
    console.print(table)
    lines = console.export_text(styles=False).splitlines()
    rendered = "\n".join(lines)

    assert "INST:A" in rendered
    assert "INST:hi" in rendered
    assert "…" not in rendered
    assert lines
    assert all(cell_len(line) == measurement.maximum for line in lines)


def test_table_instance_get_cells_and_get_row_style_hooks_bypass_fast_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Instance-monkeypatched table._get_cells and table.get_row_style must bypass OPT-2/OPT-3 fast paths."""
    console = _make_console(width=50)

    # Part A: instance-monkeypatched table._get_cells affects both _measure_column and _render
    table = Table(box=box.SQUARE, padding=(0, 1))
    table.add_column("A")
    table.add_row("hi")

    get_cells_calls: list[int] = []
    orig_get_cells = Table._get_cells

    def _hooked_get_cells(
        con: Console, column_index: int, column: Column
    ) -> Iterable[_Cell]:
        get_cells_calls.append(column_index)
        for idx, cell in enumerate(orig_get_cells(table, con, column_index, column)):
            yield _Cell(
                cell.style,
                Text(f"HOOKED_CELL_{idx}"),
                cell.vertical,
            )

    monkeypatch.setattr(table, "_get_cells", _hooked_get_cells)
    assert "_get_cells" in table.__dict__

    measurement = table.__rich_measure__(console, console.options)
    assert get_cells_calls and set(get_cells_calls) == {0}
    assert measurement.maximum >= len("HOOKED_CELL_1") + 2

    get_cells_calls.clear()
    console.print(table)
    assert get_cells_calls and set(get_cells_calls) == {0}
    lines = console.export_text(styles=False).splitlines()
    rendered = "\n".join(lines)
    assert "HOOKED_CELL_0" in rendered
    assert "HOOKED_CELL_1" in rendered
    assert "…" not in rendered
    assert all(cell_len(line) == measurement.maximum for line in lines)

    # Part B: instance-monkeypatched table.get_row_style takes effect during _render
    styled_table = Table(box=box.SQUARE, row_styles=["green"])
    styled_table.add_column("K")
    styled_table.add_column("V")
    styled_table.add_row("r0", "v0")
    styled_table.add_row("r1", "v1")

    row_style_calls: list[int] = []

    def _hooked_get_row_style(con: Console, index: int) -> StyleType:
        row_style_calls.append(index)
        return Style(bgcolor="magenta") if index == 0 else Style(bgcolor="yellow")

    monkeypatch.setattr(styled_table, "get_row_style", _hooked_get_row_style)
    assert "get_row_style" in styled_table.__dict__

    segments = list(console.render(styled_table))
    assert row_style_calls == [0, 1]

    r0_bg = [
        seg.style.bgcolor.name
        for seg in segments
        if "r0" in seg.text and seg.style is not None and seg.style.bgcolor is not None
    ]
    r1_bg = [
        seg.style.bgcolor.name
        for seg in segments
        if "r1" in seg.text and seg.style is not None and seg.style.bgcolor is not None
    ]
    assert r0_bg == ["magenta"]
    assert r1_bg == ["yellow"]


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


def _render_segments(table: Table, width: int = 30) -> list[Segment]:
    console = _make_console(width)
    return list(console.render(table))


def test_table_column_style_subclass_add_hook_with_padding() -> None:
    """LHS Style subclass __add__ on column.style styles content and all padding spaces."""

    class _BgHookStyle(Style):
        def __add__(self, style: Style | None) -> Style:
            return Style(bgcolor="red")

    # Truthy Style subclass so `column.style or ""` retains the subclass instance
    col_style = _BgHookStyle(color="green")
    assert bool(col_style) is True

    fast = Table(box=box.SQUARE, padding=(1, 1), show_header=False)
    slow = _SlowPathTable(box=box.SQUARE, padding=(1, 1), show_header=False)
    for tbl in (fast, slow):
        tbl.add_column(style=col_style)
        tbl.add_row("x")

    fast_segs = _render_segments(fast)
    slow_segs = _render_segments(slow)
    assert fast_segs == slow_segs

    border_chars = set("┌─┐│└┘\n")
    interior_segs = [
        seg for seg in fast_segs if seg.text and not set(seg.text) <= border_chars
    ]
    assert [seg.text for seg in interior_segs] == ["   ", " ", "x", " ", "   "]
    assert all(seg.style == Style(bgcolor="red") for seg in interior_segs)


def test_table_row_style_subclass_radd_and_combined_hooks() -> None:
    """RHS null-like Style subclass __radd__ in row_styles/row.style matches slow-path Table."""

    class _RaddStyle(Style):
        def __radd__(self, style: Style | None) -> Style:
            return Style(color="cyan")

    class _SubRowAChained(Style):
        def __add__(self, style: Style | None) -> Style:
            if style is not None and style.bold:
                return Style(color="green", bold=True)
            return super().__add__(style)

    class _SubRowA(Style):
        def __radd__(self, style: Style | None) -> Style:
            return _SubRowAChained()

    class _PersistentNullCellRadd(Style):
        def __init__(self, *, stage: int = 0) -> None:
            super().__init__()
            self._stage = stage

        def __radd__(self, style: Style | None) -> Style:
            if self._stage == 0:
                return _PersistentNullCellRadd(stage=1)
            return Style(color="yellow")

    assert bool(_RaddStyle()) is False
    assert bool(_SubRowA()) is False
    assert bool(_PersistentNullCellRadd()) is False

    # Case 1: Table(row_styles=[_RaddStyle()])
    fast_rs = Table(
        box=box.SQUARE, padding=(0, 1), show_header=False, row_styles=[_RaddStyle()]
    )
    slow_rs = _SlowPathTable(
        box=box.SQUARE, padding=(0, 1), show_header=False, row_styles=[_RaddStyle()]
    )
    for tbl in (fast_rs, slow_rs):
        tbl.add_column()
        tbl.add_row("x")
    fast_rs_segs = _render_segments(fast_rs)
    assert fast_rs_segs == _render_segments(slow_rs)
    assert any(
        seg.text == "x" and seg.style == Style(color="cyan") for seg in fast_rs_segs
    )

    # Case 2: table.add_row("x", style=_RaddStyle())
    fast_row = Table(box=box.SQUARE, padding=(0, 1), show_header=False)
    slow_row = _SlowPathTable(box=box.SQUARE, padding=(0, 1), show_header=False)
    for tbl in (fast_row, slow_row):
        tbl.add_column()
        tbl.add_row("x", style=_RaddStyle())
    fast_row_segs = _render_segments(fast_row)
    assert fast_row_segs == _render_segments(slow_row)
    assert any(
        seg.text == "x" and seg.style == Style(color="cyan") for seg in fast_row_segs
    )

    # Case 3: Combined row_styles=[_SubRowA()] + row.style=Style(bold=True)
    fast_comb = Table(
        box=box.SQUARE, padding=(0, 1), show_header=False, row_styles=[_SubRowA()]
    )
    slow_comb = _SlowPathTable(
        box=box.SQUARE, padding=(0, 1), show_header=False, row_styles=[_SubRowA()]
    )
    for tbl in (fast_comb, slow_comb):
        tbl.add_column()
        tbl.add_row("x", style=Style(bold=True))
    fast_comb_segs = _render_segments(fast_comb)
    assert fast_comb_segs == _render_segments(slow_comb)
    assert any(
        seg.text == "x" and seg.style == Style(color="green", bold=True)
        for seg in fast_comb_segs
    )

    # Case 4: Row style stays null-like subclass after get_row_style, hooking base_style + row_style
    fast_null_rhs = Table(box=box.SQUARE, padding=(0, 1), show_header=False)
    slow_null_rhs = _SlowPathTable(box=box.SQUARE, padding=(0, 1), show_header=False)
    for tbl in (fast_null_rhs, slow_null_rhs):
        tbl.add_column()
        tbl.add_row("x", style=_PersistentNullCellRadd())
    fast_null_rhs_segs = _render_segments(fast_null_rhs)
    assert fast_null_rhs_segs == _render_segments(slow_null_rhs)
    assert any(
        seg.text == "x" and seg.style == Style(color="yellow")
        for seg in fast_null_rhs_segs
    )


def test_table_whitespace_divider_style_subclass_row_and_border_hooks() -> None:
    """box.SIMPLE whitespace divider honors Style subclass row_style and border_style hooks."""

    class _NullBgRowStyle(Style):
        @property
        def background_style(self) -> Style:
            return Style(bgcolor="yellow")

        def __radd__(self, style: Style | None) -> Style:
            return self

    class _DividerRaddBorderStyle(Style):
        def __init__(self, *, stage: int = 0) -> None:
            # Truthy so `self.border_style or ""` retains the subclass instance
            super().__init__(color="white")
            self._stage = stage

        def __radd__(self, style: Style | None) -> Style:
            if self._stage == 0:
                return _DividerRaddBorderStyle(stage=1)
            return Style(bgcolor="magenta")

    assert bool(_NullBgRowStyle()) is False
    assert bool(_DividerRaddBorderStyle()) is True

    def _divider_between_a_and_b(segs: list[Segment]) -> Segment:
        for idx in range(1, len(segs) - 1):
            if segs[idx - 1].text == "a" and segs[idx + 1].text == "b":
                return segs[idx]
        raise AssertionError(f"Divider between 'a' and 'b' not found in {segs!r}")

    # Subcase A: null-like Style subclass row_style overriding background_style
    fast_row_bg = Table(
        box=box.SIMPLE,
        padding=(0, 0),
        show_header=False,
        row_styles=[_NullBgRowStyle()],
    )
    slow_row_bg = _SlowPathTable(
        box=box.SIMPLE,
        padding=(0, 0),
        show_header=False,
        row_styles=[_NullBgRowStyle()],
    )
    for tbl in (fast_row_bg, slow_row_bg):
        tbl.add_column()
        tbl.add_column()
        tbl.add_row("a", "b")
    segs_a = _render_segments(fast_row_bg)
    assert segs_a == _render_segments(slow_row_bg)
    assert _divider_between_a_and_b(segs_a) == Segment(" ", Style(bgcolor="yellow"))

    # Subcase B: Style subclass border_style hooking row_style.background_style + _divider.style
    fast_border = Table(
        box=box.SIMPLE,
        padding=(0, 0),
        show_header=False,
        border_style=_DividerRaddBorderStyle(),
    )
    slow_border = _SlowPathTable(
        box=box.SIMPLE,
        padding=(0, 0),
        show_header=False,
        border_style=_DividerRaddBorderStyle(),
    )
    for tbl in (fast_border, slow_border):
        tbl.add_column()
        tbl.add_column()
        tbl.add_row("a", "b")
    segs_b = _render_segments(fast_border)
    assert segs_b == _render_segments(slow_border)
    assert _divider_between_a_and_b(segs_b) == Segment(" ", Style(bgcolor="magenta"))

    # Subcase C: null-like Style subclass row_style combined with colored border_style
    fast_both = Table(
        box=box.SIMPLE,
        padding=(0, 0),
        show_header=False,
        row_styles=[_NullBgRowStyle()],
        border_style=Style(color="cyan"),
    )
    slow_both = _SlowPathTable(
        box=box.SIMPLE,
        padding=(0, 0),
        show_header=False,
        row_styles=[_NullBgRowStyle()],
        border_style=Style(color="cyan"),
    )
    for tbl in (fast_both, slow_both):
        tbl.add_column()
        tbl.add_column()
        tbl.add_row("a", "b")
    segs_c = _render_segments(fast_both)
    assert segs_c == _render_segments(slow_both)
    assert _divider_between_a_and_b(segs_c) == Segment(
        " ", Style(color="cyan", bgcolor="yellow")
    )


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


class _SelfLinkStyle(Style):
    """Link-bearing Style subclass preserving itself through + without overriding copy()."""

    def __init__(
        self,
        tag: str,
        *,
        color: str = "cyan",
        link: str = "https://example.com/self",
    ) -> None:
        super().__init__(color=color, link=link)
        self._tag = tag

    def __add__(self, style: Style | None) -> Style:
        return self

    def __radd__(self, style: Style | None) -> Style:
        return self

    def render(
        self,
        text: str = "",
        *,
        color_system: ColorSystem | None = ColorSystem.TRUECOLOR,
        legacy_windows: bool = False,
    ) -> str:
        inner = super().render(
            text, color_system=color_system, legacy_windows=legacy_windows
        )
        return f"<{self._tag}:{inner}>"


class _FreshAddLinkStyle(Style):
    """Link-bearing Style subclass whose __add__/__radd__ returns a fresh subclass instance."""

    def __init__(
        self,
        tag: str,
        *,
        color: str = "green",
        link: str = "https://example.com/fresh",
    ) -> None:
        super().__init__(color=color, link=link)
        self._tag = tag

    def __add__(self, style: Style | None) -> Style:
        return _FreshAddLinkStyle(
            self._tag,
            color="green",
            link=self.link or "https://example.com/fresh",
        )

    def __radd__(self, style: Style | None) -> Style:
        return _FreshAddLinkStyle(
            self._tag,
            color="green",
            link=self.link or "https://example.com/fresh",
        )

    def render(
        self,
        text: str = "",
        *,
        color_system: ColorSystem | None = ColorSystem.TRUECOLOR,
        legacy_windows: bool = False,
    ) -> str:
        inner = super().render(
            text, color_system=color_system, legacy_windows=legacy_windows
        )
        return f"<{self._tag}:{inner}>"


class _CopyPreservingLinkStyle(Style):
    """Link-bearing Style subclass overriding copy() and render() (not __add__)."""

    def copy(self) -> Style:
        copied = super().copy()
        clone = _CopyPreservingLinkStyle.__new__(_CopyPreservingLinkStyle)
        for slot in Style.__slots__:
            setattr(clone, slot, getattr(copied, slot))
        return clone

    def render(
        self,
        text: str = "",
        *,
        color_system: ColorSystem | None = ColorSystem.TRUECOLOR,
        legacy_windows: bool = False,
    ) -> str:
        inner = super().render(
            text, color_system=color_system, legacy_windows=legacy_windows
        )
        return f"<COPY:{inner}>"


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
def test_table_vertical_align_link_style_subclass_preserves_type_and_render_hook(
    style_slot: str,
    padding: tuple[int, int],
    vertical: VerticalAlignMethod,
    table_box: box.Box | None,
) -> None:
    """Vertical-alignment fill lines preserve link-bearing Style subclasses and render() hooks."""
    sub_style = _SelfLinkStyle("SUB")
    fast, slow = _build_pair_for_style_slot(
        style_slot,
        sub_style,
        padding=padding,
        vertical=vertical,
        table_box=table_box,
    )
    fast_segs, fast_ansi = _assert_fast_matches_slow_segments_and_ansi(fast, slow)

    expected_width = 4 + 2 * padding[1]
    expected_fill_count = 1 if "header" in style_slot or "footer" in style_slot else 2
    fill_segs = [
        seg
        for seg in fast_segs
        if seg.text == " " * expected_width
        and seg.style is not None
        and seg.style.link == "https://example.com/self"
    ]
    assert len(fill_segs) == expected_fill_count
    assert all(type(seg.style) is _SelfLinkStyle for seg in fill_segs)
    check_console = _make_console(30)
    assert all(
        check_console._render_buffer([seg]).startswith("<SUB:") for seg in fill_segs
    )
    assert "<SUB:" in fast_ansi


@pytest.mark.parametrize("padding", [(0, 0), (0, 1)])
@pytest.mark.parametrize("vertical", ["top", "middle", "bottom"])
@pytest.mark.parametrize("table_box", [box.SQUARE, box.SIMPLE, box.MINIMAL, None])
def test_table_vertical_align_link_style_fresh_add_and_copy_subclasses(
    padding: tuple[int, int],
    vertical: VerticalAlignMethod,
    table_box: box.Box | None,
) -> None:
    """Subclasses creating fresh instances in __add__/__radd__ or copy() keep fresh link IDs on fill lines."""
    check_console = _make_console(30)
    expected_width = 4 + 2 * padding[1]

    # Case 1: __add__/__radd__ returns fresh subclass instance (distinct _link_id per call)
    for style_slot in (
        "column.style",
        "table.header_style",
        "table.footer_style",
        "column.header_style",
        "column.footer_style",
        "table.row_styles",
        "row.style",
    ):
        fast, slow = _build_pair_for_style_slot(
            style_slot,
            _FreshAddLinkStyle("FRESH"),
            padding=padding,
            vertical=vertical,
            table_box=table_box,
        )
        fast_segs, _ = _assert_fast_matches_slow_segments_and_ansi(fast, slow)
        expected_fill_count = (
            1 if "header" in style_slot or "footer" in style_slot else 2
        )
        fill_segs = [
            seg
            for seg in fast_segs
            if seg.text == " " * expected_width
            and seg.style is not None
            and seg.style.link == "https://example.com/fresh"
        ]
        non_fill_segs = [
            seg
            for seg in fast_segs
            if seg.text != " " * expected_width
            and seg.style is not None
            and seg.style.link == "https://example.com/fresh"
        ]
        assert len(fill_segs) == expected_fill_count
        assert non_fill_segs
        assert all(type(seg.style) is _FreshAddLinkStyle for seg in fill_segs)
        assert all(
            check_console._render_buffer([seg]).startswith("<FRESH:")
            for seg in fill_segs
        )
        fill_ids = {seg.style._link_id for seg in fill_segs if seg.style is not None}
        non_fill_ids = {
            seg.style._link_id for seg in non_fill_segs if seg.style is not None
        }
        assert fill_ids.isdisjoint(non_fill_ids)

    # Case 2: subclass overrides copy() (not __add__) with null base styles
    copy_style = _CopyPreservingLinkStyle(
        color="magenta", link="https://example.com/copy"
    )
    for slot in (
        "column.style",
        "table.header_style",
        "table.footer_style",
        "column.header_style",
        "column.footer_style",
        "table.row_styles",
        "row.style",
    ):
        fast_copy = Table(
            box=table_box,
            padding=padding,
            show_header=True,
            show_footer=True,
            header_style=copy_style if slot == "table.header_style" else "",
            footer_style=copy_style if slot == "table.footer_style" else "",
            row_styles=[copy_style] if slot == "table.row_styles" else [],
        )
        slow_copy = _SlowPathTable(
            box=table_box,
            padding=padding,
            show_header=True,
            show_footer=True,
            header_style=copy_style if slot == "table.header_style" else "",
            footer_style=copy_style if slot == "table.footer_style" else "",
            row_styles=[copy_style] if slot == "table.row_styles" else [],
        )
        for tbl in (fast_copy, slow_copy):
            tbl.add_column(
                "H1",
                footer="F1",
                width=4,
                justify="default",
                style=copy_style if slot == "column.style" else "",
                header_style=copy_style if slot == "column.header_style" else "",
                footer_style=copy_style if slot == "column.footer_style" else "",
                vertical=vertical,
            )
            tbl.add_column("H2a\nH2b", footer="F2a\nF2b")
            tbl.add_row(
                "D1",
                "D2a\nD2b\nD2c",
                style=copy_style if slot == "row.style" else None,
            )
        copy_segs, _ = _assert_fast_matches_slow_segments_and_ansi(fast_copy, slow_copy)
        expected_fill_count = 1 if "header" in slot or "footer" in slot else 2
        fill_segs = [
            seg
            for seg in copy_segs
            if seg.text == " " * expected_width
            and seg.style is not None
            and seg.style.link == "https://example.com/copy"
        ]
        non_fill_segs = [
            seg
            for seg in copy_segs
            if seg.text != " " * expected_width
            and seg.style is not None
            and seg.style.link == "https://example.com/copy"
        ]
        assert len(fill_segs) == expected_fill_count
        assert non_fill_segs
        assert all(type(seg.style) is _CopyPreservingLinkStyle for seg in fill_segs)
        assert all(
            check_console._render_buffer([seg]).startswith("<COPY:")
            for seg in fill_segs
        )
        fill_ids = {seg.style._link_id for seg in fill_segs if seg.style is not None}
        non_fill_ids = {
            seg.style._link_id for seg in non_fill_segs if seg.style is not None
        }
        assert fill_ids.isdisjoint(non_fill_ids)


@pytest.mark.parametrize("padding", [(0, 0), (0, 1)])
def test_table_vertical_align_link_style_subclass_zero_line_and_null_row_radd(
    padding: tuple[int, int],
) -> None:
    """Zero-line neighbor cells and null-like row.style __radd__ keep link-bearing Style subclasses."""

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

    class _NullToLinkRaddStyle(Style):
        def __init__(self, *, stage: int = 0) -> None:
            super().__init__()
            self._stage = stage

        def __radd__(self, style: Style | None) -> Style:
            if self._stage == 0:
                return _NullToLinkRaddStyle(stage=1)
            return _SelfLinkStyle("NULL_RADD")

    assert bool(_NullToLinkRaddStyle()) is False
    check_console = _make_console(30)

    # Case 1: 0-line renderable in column with link-bearing Style subclass next to 2-line neighbor
    fast_zero = Table(box=box.SQUARE, padding=padding, show_header=False)
    slow_zero = _SlowPathTable(box=box.SQUARE, padding=padding, show_header=False)
    for tbl in (fast_zero, slow_zero):
        tbl.add_column(width=3, style=_SelfLinkStyle("ZERO"))
        tbl.add_column()
        tbl.add_row(_ZeroLine(), "L1\nL2")
    zero_segs, _ = _assert_fast_matches_slow_segments_and_ansi(fast_zero, slow_zero)
    zero_width = 3 + 2 * padding[1]
    zero_fills = [
        seg
        for seg in zero_segs
        if seg.text == " " * zero_width
        and seg.style is not None
        and seg.style.link == "https://example.com/self"
    ]
    assert len(zero_fills) == 2
    assert all(type(seg.style) is _SelfLinkStyle for seg in zero_fills)
    assert all(
        check_console._render_buffer([seg]).startswith("<ZERO:") for seg in zero_fills
    )

    # Case 2: null-like row.style __radd__ stays null-like after get_row_style, emits link subclass per cell
    fast_null = Table(box=box.SIMPLE, padding=padding, show_header=False)
    slow_null = _SlowPathTable(box=box.SIMPLE, padding=padding, show_header=False)
    for tbl in (fast_null, slow_null):
        tbl.add_column()
        tbl.add_column()
        tbl.add_row("D1", "D2a\nD2b\nD2c", style=_NullToLinkRaddStyle())
    null_segs, _ = _assert_fast_matches_slow_segments_and_ansi(fast_null, slow_null)
    null_width = 2 + 2 * padding[1]
    null_fills = [
        seg
        for seg in null_segs
        if seg.text == " " * null_width
        and seg.style is not None
        and seg.style.link == "https://example.com/self"
    ]
    assert len(null_fills) == 2
    assert all(type(seg.style) is _SelfLinkStyle for seg in null_fills)
    assert all(
        check_console._render_buffer([seg]).startswith("<NULL_RADD:")
        for seg in null_fills
    )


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
    assert all(fill_ids)
    assert fill_ids.isdisjoint(non_fill_ids)


def test_table_vertical_align_link_style_mixed_operands_and_overrides() -> None:
    """Mixed exact/subclass operands, .vertical overrides, vertical padding, get_row_style, falsy & themed link subclasses."""

    class _MergeLinkStyle(Style):
        def __init__(
            self,
            tag: str = "MERGE",
            *,
            color: str = "yellow",
            link: str | None = None,
        ) -> None:
            super().__init__(color=color, link=link)
            self._tag = tag

        def __add__(self, style: Style | None) -> Style:
            merged_link = (style.link if style is not None else None) or self.link
            return _MergeLinkStyle(self._tag, color="yellow", link=merged_link)

        def __radd__(self, style: Style | None) -> Style:
            merged_link = (style.link if style is not None else None) or self.link
            return _MergeLinkStyle(self._tag, color="yellow", link=merged_link)

        def render(
            self,
            text: str = "",
            *,
            color_system: ColorSystem | None = ColorSystem.TRUECOLOR,
            legacy_windows: bool = False,
        ) -> str:
            inner = super().render(
                text, color_system=color_system, legacy_windows=legacy_windows
            )
            return f"<{self._tag}:{inner}>"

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
        def __init__(self, row_style: Style, **kwargs: object) -> None:
            super().__init__(box=box.SQUARE, padding=(0, 1))
            self._custom_row_style = row_style

        def get_row_style(self, console: Console, index: int) -> StyleType:
            return self._custom_row_style

    class _CustomRowStyleSlow(_SlowPathTable):
        def __init__(self, row_style: Style, **kwargs: object) -> None:
            super().__init__(box=box.SQUARE, padding=(0, 1))
            self._custom_row_style = row_style

        def get_row_style(self, console: Console, index: int) -> StyleType:
            return self._custom_row_style

    class _FalsyLinkStyle(Style):
        def __bool__(self) -> bool:
            return False

        def __add__(self, style: Style | None) -> Style:
            return self

        def __radd__(self, style: Style | None) -> Style:
            return self

        def render(
            self,
            text: str = "",
            *,
            color_system: ColorSystem | None = ColorSystem.TRUECOLOR,
            legacy_windows: bool = False,
        ) -> str:
            inner = super().render(
                text, color_system=color_system, legacy_windows=legacy_windows
            )
            return f"<FALSY:{inner}>"

    class _PlainRenderOnlyStyle(Style):
        def render(
            self,
            text: str = "",
            *,
            color_system: ColorSystem | None = ColorSystem.TRUECOLOR,
            legacy_windows: bool = False,
        ) -> str:
            inner = super().render(
                text, color_system=color_system, legacy_windows=legacy_windows
            )
            return f"<PLAIN:{inner}>"

    exact_link = Style(color="cyan", link="https://example.com/mixed")
    merge_no_link = _MergeLinkStyle("MIX", link=None)
    check_console = _make_console(30)

    # 1. Mixed operands: exact linked LHS + non-link subclass RHS, and non-link subclass LHS + exact linked RHS
    for pad in ((0, 0), (0, 1), (1, 1)):
        for lhs_is_exact in (True, False):
            fast = Table(
                box=box.SQUARE,
                padding=pad,
                show_header=True,
                show_footer=True,
                header_style=exact_link if lhs_is_exact else merge_no_link,
                footer_style=exact_link if lhs_is_exact else merge_no_link,
            )
            slow = _SlowPathTable(
                box=box.SQUARE,
                padding=pad,
                show_header=True,
                show_footer=True,
                header_style=exact_link if lhs_is_exact else merge_no_link,
                footer_style=exact_link if lhs_is_exact else merge_no_link,
            )
            for tbl in (fast, slow):
                tbl.add_column(
                    "H1",
                    footer="F1",
                    style=exact_link if lhs_is_exact else merge_no_link,
                    header_style=merge_no_link if lhs_is_exact else exact_link,
                    footer_style=merge_no_link if lhs_is_exact else exact_link,
                    vertical="middle",
                )
                tbl.add_column("H2a\nH2b", footer="F2a\nF2b")
                tbl.add_row(
                    "D1",
                    "D2a\nD2b\nD2c",
                    style=merge_no_link if lhs_is_exact else exact_link,
                )
            segs, ansi = _assert_fast_matches_slow_segments_and_ansi(fast, slow)
            expected_width = 2 + 2 * pad[1]
            fill_segs = [
                seg
                for seg in segs
                if seg.text == " " * expected_width
                and seg.style is not None
                and seg.style.link == "https://example.com/mixed"
            ]
            assert len(fill_segs) >= 4
            assert all(type(seg.style) is _MergeLinkStyle for seg in fill_segs)
            assert all(
                check_console._render_buffer([seg]).startswith("<MIX:")
                for seg in fill_segs
            )
            assert "<MIX:" in ansi

    # 2. Custom renderable .vertical override with link-bearing Style subclasses & exact linked Style
    for vert in ("top", "middle", "bottom"):
        for pad in ((0, 0), (0, 1), (1, 1)):
            for st in (
                _SelfLinkStyle("VERT"),
                _FreshAddLinkStyle("VERT"),
                _CopyPreservingLinkStyle(color="magenta", link="https://example.com/v"),
                exact_link,
            ):
                fast_v = Table(box=box.SQUARE, padding=pad)
                slow_v = _SlowPathTable(box=box.SQUARE, padding=pad)
                for tbl in (fast_v, slow_v):
                    tbl.add_column("H1", style=st, vertical="top")
                    tbl.add_column("H2")
                    tbl.add_row(_VerticalOverrideRenderable("X", vert), "A\nB\nC")
                _assert_fast_matches_slow_segments_and_ansi(fast_v, slow_v)

    # 3. Custom Table.get_row_style returning link-bearing Style subclasses & exact linked Style
    for st in (
        _SelfLinkStyle("GRS"),
        _FreshAddLinkStyle("GRS"),
        exact_link,
    ):
        fast_g = _CustomRowStyleFast(st)
        slow_g = _CustomRowStyleSlow(st)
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
            and seg.style.link == st.link
        ]
        assert len(fill_g) == 2
        assert all(type(seg.style) is type(st) for seg in fill_g)

    # 4. Falsy link-bearing Style subclass & render-only subclasses (with and without link)
    falsy_link = _FalsyLinkStyle(color="cyan", link="https://example.com/falsy")
    assert bool(falsy_link) is False
    fast_f = Table(
        box=box.SIMPLE,
        padding=(0, 1),
        show_header=True,
        show_footer=True,
        row_styles=[falsy_link],
    )
    slow_f = _SlowPathTable(
        box=box.SIMPLE,
        padding=(0, 1),
        show_header=True,
        show_footer=True,
        row_styles=[falsy_link],
    )
    for tbl in (fast_f, slow_f):
        tbl.add_column(
            "H1",
            footer="F1",
            header_style=falsy_link,
            footer_style=falsy_link,
            vertical="middle",
        )
        tbl.add_column("H2a\nH2b", footer="F2a\nF2b")
        tbl.add_row("D1", "A\nB\nC")
    segs_f, _ = _assert_fast_matches_slow_segments_and_ansi(fast_f, slow_f)
    falsy_fills = [
        seg
        for seg in segs_f
        if seg.text == "    "
        and seg.style is not None
        and type(seg.style) is _FalsyLinkStyle
        and seg.style.link == "https://example.com/falsy"
    ]
    assert len(falsy_fills) == 2

    for plain_st in (
        _PlainRenderOnlyStyle(color="cyan", link="https://example.com/plain"),
        _PlainRenderOnlyStyle(color="cyan"),
    ):
        fast_p = Table(box=box.SQUARE, padding=(0, 1), show_footer=True)
        slow_p = _SlowPathTable(box=box.SQUARE, padding=(0, 1), show_footer=True)
        for tbl in (fast_p, slow_p):
            tbl.add_column("H1", footer="F1", style=plain_st)
            tbl.add_column("H2a\nH2b", footer="F2a\nF2b")
            tbl.add_row("D1", "A\nB\nC")
        _assert_fast_matches_slow_segments_and_ansi(fast_p, slow_p)

    # 5. Theme-resolved copy-preserving link Style subclass
    theme = Theme(
        {
            "sublink": _CopyPreservingLinkStyle(
                color="magenta", link="https://example.com/t"
            )
        }
    )
    fast_th = Table(
        box=box.SQUARE,
        padding=(0, 1),
        show_header=True,
        show_footer=True,
        header_style="sublink",
        footer_style="sublink",
    )
    slow_th = _SlowPathTable(
        box=box.SQUARE,
        padding=(0, 1),
        show_header=True,
        show_footer=True,
        header_style="sublink",
        footer_style="sublink",
    )
    for tbl in (fast_th, slow_th):
        tbl.add_column("H1", footer="F1", style="sublink", vertical="middle")
        tbl.add_column("H2a\nH2b", footer="F2a\nF2b")
        tbl.add_row("D1", "A\nB\nC")
    fc_th = Console(
        file=io.StringIO(),
        width=30,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        theme=theme,
        _environ={},
    )
    sc_th = Console(
        file=io.StringIO(),
        width=30,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        theme=theme,
        _environ={},
    )
    fast_th_segs = list(fc_th.render(fast_th))
    slow_th_segs = list(sc_th.render(slow_th))
    assert fast_th_segs == slow_th_segs
    assert [type(seg.style) for seg in fast_th_segs] == [
        type(seg.style) for seg in slow_th_segs
    ]
    assert _canonical_segment_link_ids(fast_th_segs) == _canonical_segment_link_ids(
        slow_th_segs
    )
    assert _canonicalize_osc8_ids(
        fc_th._render_buffer(fast_th_segs)
    ) == _canonicalize_osc8_ids(sc_th._render_buffer(slow_th_segs))
    assert any(
        seg.text == "    " and type(seg.style) is _CopyPreservingLinkStyle
        for seg in fast_th_segs
    )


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


def test_table_rich_measure_uses_per_column_widths_no_phantom_bloat() -> None:
    """Table.__rich_measure__ re-measures each column with its own calculated width, not sum(widths)."""
    data = {"键甲": "值甲", "键乙": "值乙"}  # single-line=32, wrapped=19

    def _build_inner(slow_mode: bool = False) -> Table:
        inner = _SlowPathTable(box=box.SQUARE) if slow_mode else Table(box=box.SQUARE)
        inner.add_column("节点名称说明")
        inner.add_column("配置详情")
        inner.add_row(
            "北京生产集群主力节点", Pretty(data)
        )  # col0=22, col1=21 (wrapped) or 34
        return inner

    # 1. Panel.fit(2-col CJK + Pretty Table): w=54,56,58,60,62 stay snug at 50 (inner=46), w=63 fits 63 (inner=59)
    for console_w, expected_inner_w, expected_panel_w in (
        (50, 46, 50),
        (54, 46, 50),
        (56, 46, 50),
        (58, 46, 50),
        (60, 46, 50),
        (62, 46, 50),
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
        # Inner table top border spans exact expected_inner_w with zero phantom blank columns
        inner_top = next(line for line in panel_lines[1:-1] if "┌" in line)
        assert inner_top == f"│ ┌{'─' * 22}┬{'─' * (expected_inner_w - 25)}┐ │"

    # 2. Nested 2-col CJK + Pretty Table inside outer Table: snug width and fast-vs-slow parity
    for outer_w, expected_outer_w in (
        (58, 57),  # col0=6 ("华北"+2) + col1=(46+2=48) + 3 borders = 57
        (64, 57),
        (68, 57),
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

    # 3. Table(min_width=...), Table(width=...), and Table(expand=True) contracts stay intact
    for min_w, fixed_w, expand, width, expected_m, expected_render_w in (
        (52, None, False, 58, Measurement(52, 52), 52),
        (None, 52, False, 58, Measurement(46, 52), 52),
        (None, None, True, 54, Measurement(46, 46), 54),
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


def test_table_rich_measure_honors_calculate_column_widths_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Subclass and instance overrides of _calculate_column_widths are still invoked by __rich_measure__."""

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

    inst = Table(box=box.SQUARE)
    inst.add_column("A")
    inst.add_column("B")
    inst.add_row("1234567890", "abcdefghij")
    inst_calls = 0

    def _custom_calc(console: Console, options: ConsoleOptions) -> list[int]:
        nonlocal inst_calls
        inst_calls += 1
        return [5, 5]

    monkeypatch.setattr(inst, "_calculate_column_widths", _custom_calc)
    assert "_calculate_column_widths" in inst.__dict__
    inst_m = inst.__rich_measure__(con, con.options)
    assert inst_calls == 1
    # sum([5, 5]) = 10 -> each column measured at 10 -> (10, 10) + (10, 10) + 3 borders = (23, 23)
    assert inst_m == Measurement(23, 23)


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

    # 4. Mixed Pretty + wrappable text in same collapsed column preserves monotonic minimum without bloat
    data_cjk = {"键甲": "值甲", "键乙": "值乙"}
    mix_fast = Table(box=box.SQUARE)
    mix_slow = _SlowPathTable(box=box.SQUARE)
    for tbl in (mix_fast, mix_slow):
        tbl.add_column("节点名称说明")
        tbl.add_column("配置详情")
        tbl.add_row("北京生产集群主力节点", Pretty(data_cjk))
        tbl.add_row("短", "a b c d e f g h i j k l m n o")
    for width, expected_m in (
        (50, Measurement(46, 50)),
        (52, Measurement(46, 52)),
        (54, Measurement(46, 54)),
        (56, Measurement(46, 56)),
        (58, Measurement(46, 56)),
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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overridden or monkeypatched Console.render_lines falls back to set_shape so borders stay intact."""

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

    # Instance-monkeypatched console.render_lines
    con_mp_fast = _make_console(40)
    con_mp_slow = _make_console(40)

    def _mp_render_lines(
        renderable: RenderableType,
        options: ConsoleOptions | None = None,
        *,
        style: Style | None = None,
        pad: bool = True,
        new_lines: bool = False,
    ) -> list[list[Segment]]:
        return [[Segment("MONKEYPATCH_BLOWOUT_中文🚀999999", style)]]

    monkeypatch.setattr(con_mp_fast, "render_lines", _mp_render_lines)
    monkeypatch.setattr(con_mp_slow, "render_lines", _mp_render_lines)
    assert "render_lines" in con_mp_fast.__dict__

    fast_mp, slow_mp = _make_pair()
    mp_fast_segs = list(con_mp_fast.render(fast_mp))
    mp_slow_segs = list(con_mp_slow.render(slow_mp))
    assert mp_fast_segs == mp_slow_segs
    mp_lines = [
        "".join(seg.text for seg in line) for line in Segment.split_lines(mp_fast_segs)
    ]
    assert mp_lines
    assert len({cell_len(line) for line in mp_lines}) == 1


def test_table_custom_console_render_and_get_style_overrides_bypass_direct_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overridden or monkeypatched Console.render and Console.get_style match slow-path Table._render."""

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

    # 3. Instance-monkeypatched console.render
    con_mr1 = _make_console(40)
    con_mr2 = _make_console(40)
    orig_render = Console.render

    def _make_mp_render(
        con: Console,
    ) -> Callable[[RenderableType, ConsoleOptions | None], Iterable[Segment]]:
        def _mp_render(
            renderable: RenderableType,
            options: ConsoleOptions | None = None,
        ) -> Iterable[Segment]:
            if isinstance(renderable, Padding):
                yield Segment("INST_PAD")
                return
            yield from orig_render(con, renderable, options)

        return _mp_render

    monkeypatch.setattr(con_mr1, "render", _make_mp_render(con_mr1))
    monkeypatch.setattr(con_mr2, "render", _make_mp_render(con_mr2))
    assert list(con_mr1.render(fast_p)) == list(con_mr2.render(slow_p))

    # 4. Subclass and instance-monkeypatched Console.get_style (row_styles + cell styles)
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

    con_mgs1 = _make_console(40)
    con_mgs2 = _make_console(40)
    orig_get_style = Console.get_style

    def _make_mp_get_style(
        con: Console,
    ) -> tuple[Callable[..., Style], list[int]]:
        calls = [0]

        def _mp_get_style(
            name: StyleType, *, default: StyleType | None = None
        ) -> Style:
            if name == "row_tok":
                calls[0] += 1
                return Style(bgcolor="green" if calls[0] % 2 else "magenta")
            return orig_get_style(con, name, default=default)

        return _mp_get_style, calls

    mp_gs1, calls_mgs1 = _make_mp_get_style(con_mgs1)
    mp_gs2, calls_mgs2 = _make_mp_get_style(con_mgs2)
    monkeypatch.setattr(con_mgs1, "get_style", mp_gs1)
    monkeypatch.setattr(con_mgs2, "get_style", mp_gs2)
    segs_mgs1 = [
        seg
        for seg in fast_gs._render(con_mgs1, con_mgs1.options, [8])
        if isinstance(seg, Segment)
    ]
    segs_mgs2 = [
        seg
        for seg in slow_gs._render(con_mgs2, con_mgs2.options, [8])
        if isinstance(seg, Segment)
    ]
    assert segs_mgs1 == segs_mgs2
    assert calls_mgs1[0] == 2
    assert calls_mgs2[0] == 2
    assert next(seg for seg in segs_mgs1 if "r0" in seg.text).style == Style(
        bgcolor="green"
    )
    assert next(seg for seg in segs_mgs1 if "r1" in seg.text).style == Style(
        bgcolor="magenta"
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

    class _CustomStyle(Style):
        pass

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

    # 2. Direct _render across width=0, inner_width=0 (pad_left+pad_right >= width), links, Style subclasses
    for col_style in (
        "",
        "red",
        Style(color="cyan", link="https://example.com"),
        _CustomStyle(color="green"),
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


def test_table_class_level_and_pre_import_console_monkeypatch_bypass_direct_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Class-level and pre-import monkeypatching of Console methods (incl. @functools.wraps) disables fast paths."""
    orig_render_lines = Console.render_lines
    orig_render = Console.render
    orig_get_style = Console.get_style
    orig_render_str = Console.render_str

    # 1. Class-level monkeypatch of Console.render_lines (plain + @functools.wraps)
    for use_wraps in (False, True):
        for padding in ((0, 0), (0, 1), (1, 1)):

            def _cls_render_lines(
                self: Console,
                renderable: RenderableType,
                options: ConsoleOptions | None = None,
                *,
                style: Style | None = None,
                pad: bool = True,
                new_lines: bool = False,
            ) -> list[list[Segment]]:
                return [[Segment("CLASS_BLOWOUT_中文🚀1234567890", style)]]

            patched_rl = (
                functools.wraps(orig_render_lines)(_cls_render_lines)
                if use_wraps
                else _cls_render_lines
            )
            with monkeypatch.context() as mp:
                mp.setattr(Console, "render_lines", patched_rl)
                fast = Table(box=box.SQUARE, padding=padding, show_header=False)
                slow = _SlowPathTable(
                    box=box.SQUARE, padding=padding, show_header=False
                )
                for tbl in (fast, slow):
                    tbl.add_column("A", width=6)
                    tbl.add_column("B", width=4)
                    tbl.add_row("x", "ok")
                con1 = _make_console(40)
                con2 = _make_console(40)
                s1 = list(con1.render(fast))
                s2 = list(con2.render(slow))
                assert s1 == s2
                rendered_lines = [
                    "".join(seg.text for seg in line)
                    for line in Segment.split_lines(s1)
                ]
                assert rendered_lines
                assert "CLASS_BLOWOUT_中文🚀1234567890" not in "\n".join(rendered_lines)
                assert len({cell_len(line) for line in rendered_lines}) == 1

    # 2. Class-level monkeypatch of Console.render (plain + @functools.wraps)
    for use_wraps in (False, True):

        def _cls_render(
            self: Console,
            renderable: RenderableType,
            options: ConsoleOptions | None = None,
        ) -> Iterable[Segment]:
            if isinstance(renderable, Padding):
                yield Segment("CLS_SAW_PADDING")
                return
            yield from orig_render(self, renderable, options)

        patched_r = (
            functools.wraps(orig_render)(_cls_render) if use_wraps else _cls_render
        )
        with monkeypatch.context() as mp:
            mp.setattr(Console, "render", patched_r)
            fast_r = Table(box=box.SQUARE, padding=(0, 1), show_header=False)
            slow_r = _SlowPathTable(box=box.SQUARE, padding=(0, 1), show_header=False)
            for tbl in (fast_r, slow_r):
                tbl.add_column("A", width=10)
                tbl.add_row("x")
            con_r1 = _make_console(40)
            con_r2 = _make_console(40)
            sr1 = list(con_r1.render(fast_r))
            sr2 = list(con_r2.render(slow_r))
            assert sr1 == sr2
            assert "CLS_SAW_PA" in "".join(seg.text for seg in sr1)

    # 3. Class-level monkeypatch of Console.get_style (plain + @functools.wraps)
    for use_wraps in (False, True):
        calls = [0]

        def _cls_get_style(
            self: Console,
            name: StyleType,
            *,
            default: StyleType | None = None,
        ) -> Style:
            if name == "row_tok":
                calls[0] += 1
                return Style(bgcolor="red" if calls[0] % 2 else "blue")
            return orig_get_style(self, name, default=default)

        patched_gs = (
            functools.wraps(orig_get_style)(_cls_get_style)
            if use_wraps
            else _cls_get_style
        )
        with monkeypatch.context() as mp:
            mp.setattr(Console, "get_style", patched_gs)
            fast_gs = Table(
                box=box.SQUARE,
                padding=(0, 1),
                row_styles=["row_tok"],
                show_header=False,
            )
            slow_gs = _SlowPathTable(
                box=box.SQUARE,
                padding=(0, 1),
                row_styles=["row_tok"],
                show_header=False,
            )
            for tbl in (fast_gs, slow_gs):
                tbl.add_column("A", width=6)
                tbl.add_row("r0")
                tbl.add_row("r1")
            con_g1 = _make_console(40)
            con_g2 = _make_console(40)
            calls[0] = 0
            sg1 = [
                seg
                for seg in fast_gs._render(con_g1, con_g1.options, [8])
                if isinstance(seg, Segment)
            ]
            fast_ticks = calls[0]
            calls[0] = 0
            sg2 = [
                seg
                for seg in slow_gs._render(con_g2, con_g2.options, [8])
                if isinstance(seg, Segment)
            ]
            slow_ticks = calls[0]
            assert sg1 == sg2
            assert fast_ticks == 2
            assert slow_ticks == 2
            assert next(seg for seg in sg1 if "r0" in seg.text).style == Style(
                bgcolor="red"
            )
            assert next(seg for seg in sg1 if "r1" in seg.text).style == Style(
                bgcolor="blue"
            )

    # 4. Class-level monkeypatch of Console.render_str disables str measurement fast path
    def _cls_render_str(
        self: Console,
        text: str,
        *,
        style: StyleType = "",
        justify: JustifyMethod | None = None,
        overflow: OverflowMethod | None = None,
        emoji: bool | None = None,
        markup: bool | None = None,
        highlight: bool | None = None,
        highlighter: HighlighterType | None = None,
    ) -> Text:
        if text == "x":
            return Text("EXPANDED_WIDE_TEXT", justify=justify, overflow=overflow)
        return orig_render_str(
            self,
            text,
            style=style,
            justify=justify,
            overflow=overflow,
            emoji=emoji,
            markup=markup,
            highlight=highlight,
            highlighter=highlighter,
        )

    with monkeypatch.context() as mp:
        mp.setattr(
            Console, "render_str", functools.wraps(orig_render_str)(_cls_render_str)
        )
        fast_rs = Table(box=box.SQUARE, padding=(0, 1), show_header=False)
        slow_rs = _SlowPathTable(box=box.SQUARE, padding=(0, 1), show_header=False)
        for tbl in (fast_rs, slow_rs):
            tbl.add_column("A")
            tbl.add_row("x")
        con_rs = _make_console(40)
        m_fast = fast_rs.__rich_measure__(con_rs, con_rs.options)
        m_slow = slow_rs.__rich_measure__(con_rs, con_rs.options)
        assert m_fast == m_slow
        assert m_fast == Measurement(22, 22)

    # 5. Subclass overriding __getattribute__ to intercept render_lines
    class _CustomGetAttributeConsole(Console):
        def __getattribute__(self, name: str) -> object:
            if name == "render_lines":

                def _intercept(
                    renderable: RenderableType,
                    options: ConsoleOptions | None = None,
                    *,
                    style: Style | None = None,
                    pad: bool = True,
                    new_lines: bool = False,
                ) -> list[list[Segment]]:
                    return [[Segment("GETATTR_BLOWOUT_9999999999", style)]]

                return _intercept
            return object.__getattribute__(self, name)

    fast_ga = Table(box=box.SQUARE, padding=(0, 1), show_header=False)
    slow_ga = _SlowPathTable(box=box.SQUARE, padding=(0, 1), show_header=False)
    for tbl in (fast_ga, slow_ga):
        tbl.add_column("A", width=6)
        tbl.add_row("x")
    con_ga1 = _CustomGetAttributeConsole(
        file=io.StringIO(),
        width=40,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )
    con_ga2 = _CustomGetAttributeConsole(
        file=io.StringIO(),
        width=40,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )
    s_ga1 = list(con_ga1.render(fast_ga))
    s_ga2 = list(con_ga2.render(slow_ga))
    assert s_ga1 == s_ga2
    ga_lines = [
        "".join(seg.text for seg in line) for line in Segment.split_lines(s_ga1)
    ]
    assert ga_lines
    assert len({cell_len(line) for line in ga_lines}) == 1

    # 6. Pre-import monkeypatching with @functools.wraps in a fresh Python subprocess
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(rich.__file__)))
    pre_import_script = """
import functools, io, sys
sys.path.insert(0, sys.argv[1])
from rich import box
from rich.cells import cell_len
from rich.console import Console
from rich.padding import Padding
from rich.segment import Segment
from rich.style import Style

assert "rich.table" not in sys.modules

orig_rl = Console.render_lines
orig_r = Console.render
orig_gs = Console.get_style

mode = {"rl_blowout": True, "r_pad": False, "gs_tick": 0}

@functools.wraps(orig_rl)
def patched_rl(self, renderable, options=None, *, style=None, pad=True, new_lines=False):
    if mode["rl_blowout"]:
        return [[Segment("PREIMPORT_BLOWOUT_中文🚀1234567890", style)]]
    return orig_rl(self, renderable, options, style=style, pad=pad, new_lines=new_lines)

@functools.wraps(orig_r)
def patched_r(self, renderable, options=None):
    if mode["r_pad"] and isinstance(renderable, Padding):
        yield Segment("PRE_SAW_PAD")
        return
    yield from orig_r(self, renderable, options)

@functools.wraps(orig_gs)
def patched_gs(self, name, *, default=None):
    if name == "row_tok":
        mode["gs_tick"] += 1
        return Style(bgcolor="red" if mode["gs_tick"] % 2 else "blue")
    return orig_gs(self, name, default=default)

Console.render_lines = patched_rl
Console.render = patched_r
Console.get_style = patched_gs

from rich.table import Table

def mk():
    return Console(
        file=io.StringIO(),
        width=40,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )

# (a) Pre-import Console.render_lines blowout must be shaped
t1 = Table(box=box.SQUARE, padding=(0, 1), show_header=False)
t1.add_column("A", width=6)
t1.add_column("B", width=4)
t1.add_row("x", "ok")
c1 = mk()
segs1 = list(c1.render(t1))
lines1 = ["".join(s.text for s in line) for line in Segment.split_lines(segs1)]
assert lines1 and len({cell_len(l) for l in lines1}) == 1, lines1
assert "PREIMPORT_BLOWOUT_中文🚀1234567890" not in "\\n".join(lines1)

# (b) Pre-import Console.render must see Padding wrapper
mode["rl_blowout"] = False
mode["r_pad"] = True
t2 = Table(box=box.SQUARE, padding=(0, 1), show_header=False)
t2.add_column("A", width=11)
t2.add_row("x")
c2 = mk()
segs2 = list(c2.render(t2))
assert "PRE_SAW_PAD" in "".join(s.text for s in segs2)

# (c) Pre-import Console.get_style must not cache row styles
mode["r_pad"] = False
mode["gs_tick"] = 0
t3 = Table(box=box.SQUARE, padding=(0, 1), row_styles=["row_tok"], show_header=False)
t3.add_column("A", width=6)
t3.add_row("r0")
t3.add_row("r1")
c3 = mk()
segs3 = [s for s in t3._render(c3, c3.options, [8]) if isinstance(s, Segment)]
assert mode["gs_tick"] == 2, mode["gs_tick"]
assert next(s for s in segs3 if "r0" in s.text).style == Style(bgcolor="red")
assert next(s for s in segs3 if "r1" in s.text).style == Style(bgcolor="blue")
"""
    proc = subprocess.run(
        [sys.executable, "-c", pre_import_script, repo_root],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_table_duck_typed_console_proxies_measure_and_render_without_attribute_error() -> (
    None
):
    """Duck-typed Console proxies (SimpleNamespace, __getattr__, __slots__) measure and render identically."""
    real_con = _make_console(40)

    ns_proxy = SimpleNamespace(
        get_style=real_con.get_style,
        render_lines=real_con.render_lines,
        render=real_con.render,
        render_str=real_con.render_str,
        safe_box=real_con.safe_box,
        tab_size=real_con.tab_size,
        options=real_con.options,
    )

    class _GetAttrConsoleProxy:
        def __init__(self, inner: Console) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

    class _SlotsConsoleProxy:
        __slots__ = ("_inner",)

        def __init__(self, inner: Console) -> None:
            self._inner = inner

        @property
        def safe_box(self) -> bool:
            return self._inner.safe_box

        @property
        def tab_size(self) -> int:
            return self._inner.tab_size

        @property
        def options(self) -> ConsoleOptions:
            return self._inner.options

        def get_style(
            self, name: StyleType, *, default: StyleType | None = None
        ) -> Style:
            return self._inner.get_style(name, default=default)

        def render_lines(
            self,
            renderable: RenderableType,
            options: ConsoleOptions | None = None,
            *,
            style: Style | None = None,
            pad: bool = True,
            new_lines: bool = False,
        ) -> list[list[Segment]]:
            return self._inner.render_lines(
                renderable, options, style=style, pad=pad, new_lines=new_lines
            )

        def render(
            self,
            renderable: RenderableType,
            options: ConsoleOptions | None = None,
        ) -> Iterable[Segment]:
            return self._inner.render(renderable, options)

        def render_str(
            self,
            text: str,
            *,
            style: StyleType = "",
            justify: JustifyMethod | None = None,
            overflow: OverflowMethod | None = None,
            emoji: bool | None = None,
            markup: bool | None = None,
            highlight: bool | None = None,
            highlighter: HighlighterType | None = None,
        ) -> Text:
            return self._inner.render_str(
                text,
                style=style,
                justify=justify,
                overflow=overflow,
                emoji=emoji,
                markup=markup,
                highlight=highlight,
                highlighter=highlighter,
            )

    getattr_proxy = _GetAttrConsoleProxy(real_con)
    slots_proxy = _SlotsConsoleProxy(real_con)
    assert not hasattr(slots_proxy, "__dict__")

    table = Table(
        box=box.SQUARE,
        padding=(0, 1),
        row_styles=["dim"],
        show_header=True,
        show_footer=True,
    )
    table.add_column("A", footer="FA")
    table.add_column("B", footer="FB", width=6)
    table.add_row("hello", "world")
    table.add_row("中文🚀", "ok")

    expected_measure = table.__rich_measure__(real_con, real_con.options)
    expected_console = list(table.__rich_console__(real_con, real_con.options))
    expected_render = list(table._render(real_con, real_con.options, [10, 8]))

    for proxy in (ns_proxy, getattr_proxy, slots_proxy):
        typed_proxy = cast(Console, proxy)
        assert table.__rich_measure__(typed_proxy, real_con.options) == expected_measure
        assert (
            list(table.__rich_console__(typed_proxy, real_con.options))
            == expected_console
        )
        assert (
            list(table._render(typed_proxy, real_con.options, [10, 8]))
            == expected_render
        )

    # Stateful duck-typed SimpleNamespace proxy with alternating get_style must not cache row_styles
    tick = [0]

    def _stateful_get_style(
        name: StyleType, *, default: StyleType | None = None
    ) -> Style:
        if name == "row_tok":
            tick[0] += 1
            return Style(bgcolor="red" if tick[0] % 2 else "blue")
        return real_con.get_style(name, default=default)

    stateful_ns = SimpleNamespace(
        get_style=_stateful_get_style,
        render_lines=real_con.render_lines,
        render=real_con.render,
        render_str=real_con.render_str,
        safe_box=real_con.safe_box,
        tab_size=real_con.tab_size,
        options=real_con.options,
    )
    tbl_stateful = Table(
        box=box.SQUARE, padding=(0, 1), row_styles=["row_tok"], show_header=False
    )
    tbl_stateful.add_column("A", width=6)
    tbl_stateful.add_row("r0")
    tbl_stateful.add_row("r1")
    segs_stateful = [
        seg
        for seg in tbl_stateful._render(
            cast(Console, stateful_ns), real_con.options, [8]
        )
        if isinstance(seg, Segment)
    ]
    assert tick[0] == 2
    assert next(seg for seg in segs_stateful if "r0" in seg.text).style == Style(
        bgcolor="red"
    )
    assert next(seg for seg in segs_stateful if "r1" in seg.text).style == Style(
        bgcolor="blue"
    )


def test_table_theme_none_override_parity_with_and_without_padding() -> None:
    """Theme overriding 'none' applies through Padding when padded and matches slow path across all paddings."""

    class _CustomNullStyle(Style):
        pass

    def _norm_segments(
        segments: list[Segment],
    ) -> list[tuple[str, object, object]]:
        seen_links: dict[str, int] = {}
        normalized: list[tuple[str, object, object]] = []
        for seg in segments:
            st = seg.style
            if st is not None and (st.link or st._meta):
                lid = seen_links.setdefault(st._link_id, len(seen_links))
                st_key: object = (
                    type(st),
                    st.color,
                    st.bgcolor,
                    st.bold,
                    st.italic,
                    st.link,
                    st._meta,
                    lid,
                )
            else:
                st_key = (type(st) if st is not None else None, st)
            normalized.append((seg.text, st_key, seg.control))
        return normalized

    def _make_themed_console(theme: Theme) -> Console:
        return Console(
            file=io.StringIO(),
            width=40,
            height=40,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            markup=False,
            highlight=False,
            theme=theme,
            _environ={},
        )

    themes: list[Theme] = [
        Theme({"none": "bold red"}),
        Theme(
            {"none": Style(color="yellow", bgcolor="blue", link="https://example.com")}
        ),
        Theme({"none": Style(meta={"tag": "pad"})}),
        Theme({"none": _CustomNullStyle()}),
    ]

    for theme in themes:
        for padding, pad_edge, two_cols in (
            ((0, 1), True, True),
            ((1, 1), True, True),
            ((0, 1), False, False),
            ((0, 0), True, True),
        ):
            fast = Table(
                box=box.SQUARE,
                padding=padding,
                pad_edge=pad_edge,
                show_header=False,
            )
            slow = _SlowPathTable(
                box=box.SQUARE,
                padding=padding,
                pad_edge=pad_edge,
                show_header=False,
            )
            for tbl in (fast, slow):
                tbl.add_column("A", width=6)
                if two_cols:
                    tbl.add_column("B", width=4)
                    tbl.add_row("hello", "ok")
                else:
                    tbl.add_row("hello")

            con1 = _make_themed_console(theme)
            con2 = _make_themed_console(theme)
            s1 = list(con1.render(fast))
            s2 = list(con2.render(slow))
            assert _norm_segments(s1) == _norm_segments(s2)

    # Concrete style verification for Theme({"none": "bold red"}) with padding=(0, 1) vs (0, 0)
    bold_red_theme = Theme({"none": "bold red"})
    expected_bold_red = Style.parse("bold red")

    t_padded = Table(box=box.SQUARE, padding=(0, 1), show_header=False)
    t_padded.add_column("A", width=6)
    t_padded.add_row("hello")
    segs_padded = list(_make_themed_console(bold_red_theme).render(t_padded))
    hello_seg_padded = next(seg for seg in segs_padded if "hello" in seg.text)
    assert hello_seg_padded.style == expected_bold_red

    # Non-default table.style (not "none") still checks Theme({"none": ...}) for Padding
    t_blue_fast = Table(box=box.SQUARE, padding=(0, 1), style="blue", show_header=False)
    t_blue_slow = _SlowPathTable(
        box=box.SQUARE, padding=(0, 1), style="blue", show_header=False
    )
    for tbl in (t_blue_fast, t_blue_slow):
        tbl.add_column("A", width=6)
        tbl.add_row("hello")
    segs_blue_fast = list(_make_themed_console(bold_red_theme).render(t_blue_fast))
    segs_blue_slow = list(_make_themed_console(bold_red_theme).render(t_blue_slow))
    assert segs_blue_fast == segs_blue_slow
    assert (
        next(seg for seg in segs_blue_fast if "hello" in seg.text).style
        == expected_bold_red
    )

    t_unpadded = Table(box=box.SQUARE, padding=(0, 0), show_header=False)
    t_unpadded.add_column("A", width=6)
    t_unpadded.add_row("hello")
    segs_unpadded = list(_make_themed_console(bold_red_theme).render(t_unpadded))
    hello_seg_unpadded = next(seg for seg in segs_unpadded if "hello" in seg.text)
    assert hello_seg_unpadded.style is None or not hello_seg_unpadded.style

    # Concrete style verification for bg + link theme with padding=(0, 1)
    bg_link_theme = Theme(
        {"none": Style(color="yellow", bgcolor="blue", link="https://example.com")}
    )
    segs_link = list(_make_themed_console(bg_link_theme).render(t_padded))
    hello_seg_link = next(seg for seg in segs_link if "hello" in seg.text)
    assert hello_seg_link.style is not None
    assert hello_seg_link.style.bgcolor == Style.parse("on blue").bgcolor
    assert hello_seg_link.style.link == "https://example.com"

    # Concrete style verification for push_theme dynamically overriding "none"
    con_dyn1 = _make_console(40)
    con_dyn2 = _make_console(40)
    t_dyn_fast = Table(box=box.SQUARE, padding=(0, 1), show_header=False)
    t_dyn_slow = _SlowPathTable(box=box.SQUARE, padding=(0, 1), show_header=False)
    for tbl in (t_dyn_fast, t_dyn_slow):
        tbl.add_column("A", width=6)
        tbl.add_row("dyn")
    # Warm up before push_theme
    assert list(con_dyn1.render(t_dyn_fast)) == list(con_dyn2.render(t_dyn_slow))
    con_dyn1.push_theme(Theme({"none": "bold green"}))
    con_dyn2.push_theme(Theme({"none": "bold green"}))
    segs_dyn1 = list(con_dyn1.render(t_dyn_fast))
    segs_dyn2 = list(con_dyn2.render(t_dyn_slow))
    assert segs_dyn1 == segs_dyn2
    assert next(seg for seg in segs_dyn1 if "dyn" in seg.text).style == Style.parse(
        "bold green"
    )


@pytest.mark.parametrize(
    "method_name",
    ["render_lines", "render", "get_style", "render_str"],
)
def test_table_post_warmup_console_code_swap_bypasses_fast_paths(
    method_name: str,
) -> None:
    """Post-warmup in-place Console.<method>.__code__ swap disables Table fast paths."""
    # Warm up all Table Console method caches with an unmodified Console.
    warm_table = Table(
        box=box.SQUARE, padding=(0, 1), row_styles=["dim"], show_header=False
    )
    warm_table.add_column("A")
    warm_table.add_row("warm")
    warm_con = _make_console(40)
    _ = warm_table.__rich_measure__(warm_con, warm_con.options)
    _ = list(warm_con.render(warm_table))

    def _swap_render_lines(
        self: Console,
        renderable: RenderableType,
        options: ConsoleOptions | None = None,
        *,
        style: Style | None = None,
        pad: bool = True,
        new_lines: bool = False,
    ) -> list[list[Segment]]:
        from rich.segment import Segment as _Seg

        return [[_Seg("CODESWAP_BLOWOUT_中文🚀1234567890", style)]]

    def _swap_render(
        self: Console,
        renderable: RenderableType,
        options: ConsoleOptions | None = None,
    ) -> Iterable[Segment]:
        from rich.padding import Padding as _Pad
        from rich.segment import Segment as _Seg

        _options = options or self.options
        if isinstance(renderable, _Pad):
            yield _Seg("CODESWAP_SAW_PAD")
            return
        rich_console = getattr(renderable, "__rich_console__", None)
        if rich_console is not None:
            for item in rich_console(self, _options):
                if isinstance(item, _Seg):
                    yield item
                else:
                    yield from self.render(item, _options)
            return
        if isinstance(renderable, str):
            yield _Seg(renderable)

    def _swap_get_style(
        self: Console,
        name: StyleType,
        *,
        default: StyleType | None = None,
    ) -> Style:
        from rich.style import Style as _Style

        if isinstance(name, _Style):
            return name
        if name == "row_tok":
            tick = int(getattr(self, "_code_swap_tick", 0)) + 1
            setattr(self, "_code_swap_tick", tick)
            return _Style(bgcolor="red" if tick % 2 else "blue")
        if not name or name == "none":
            return _Style.null()
        return self._theme_stack.get(name) or _Style.parse(name)

    def _swap_render_str(
        self: Console,
        text: str,
        *,
        style: StyleType = "",
        justify: JustifyMethod | None = None,
        overflow: OverflowMethod | None = None,
        emoji: bool | None = None,
        markup: bool | None = None,
        highlight: bool | None = None,
        highlighter: HighlighterType | None = None,
    ) -> Text:
        from rich.text import Text as _Text

        if text == "x":
            return _Text("CODESWAP_WIDE_TEXT", justify=justify, overflow=overflow)
        return _Text(text, justify=justify, overflow=overflow)

    replacements: dict[str, object] = {
        "render_lines": _swap_render_lines,
        "render": _swap_render,
        "get_style": _swap_get_style,
        "render_str": _swap_render_str,
    }
    target_fn: object = Console.__dict__[method_name]
    replacement_fn = replacements[method_name]
    assert isinstance(target_fn, FunctionType)
    assert isinstance(replacement_fn, FunctionType)
    orig_code = target_fn.__code__
    try:
        target_fn.__code__ = replacement_fn.__code__

        if method_name == "render_lines":
            fast = Table(box=box.SQUARE, padding=(0, 1), show_header=False)
            slow = _SlowPathTable(box=box.SQUARE, padding=(0, 1), show_header=False)
            for tbl in (fast, slow):
                tbl.add_column("A", width=6)
                tbl.add_column("B", width=4)
                tbl.add_row("x", "ok")
            con1 = _make_console(40)
            con2 = _make_console(40)
            s1 = list(con1.render(fast))
            s2 = list(con2.render(slow))
            assert s1 == s2
            rendered_lines = [
                "".join(seg.text for seg in line) for line in Segment.split_lines(s1)
            ]
            assert rendered_lines
            assert "CODESWAP_BLOWOUT_中文🚀1234567890" not in "\n".join(rendered_lines)
            assert len({cell_len(line) for line in rendered_lines}) == 1
        elif method_name == "render":
            fast_r = Table(box=box.SQUARE, padding=(0, 1), show_header=False)
            slow_r = _SlowPathTable(box=box.SQUARE, padding=(0, 1), show_header=False)
            for tbl in (fast_r, slow_r):
                tbl.add_column("A", width=16)
                tbl.add_row("x")
            con_r1 = _make_console(40)
            con_r2 = _make_console(40)
            sr1 = list(con_r1.render(fast_r))
            sr2 = list(con_r2.render(slow_r))
            assert sr1 == sr2
            assert "CODESWAP_SAW_PAD" in "".join(seg.text for seg in sr1)
        elif method_name == "get_style":
            fast_gs = Table(
                box=box.SQUARE,
                padding=(0, 1),
                row_styles=["row_tok"],
                show_header=False,
            )
            slow_gs = _SlowPathTable(
                box=box.SQUARE,
                padding=(0, 1),
                row_styles=["row_tok"],
                show_header=False,
            )
            for tbl in (fast_gs, slow_gs):
                tbl.add_column("A", width=6)
                tbl.add_row("r0")
                tbl.add_row("r1")
            con_g1 = _make_console(40)
            con_g2 = _make_console(40)
            sg1 = [
                seg
                for seg in fast_gs._render(con_g1, con_g1.options, [8])
                if isinstance(seg, Segment)
            ]
            sg2 = [
                seg
                for seg in slow_gs._render(con_g2, con_g2.options, [8])
                if isinstance(seg, Segment)
            ]
            assert sg1 == sg2
            assert getattr(con_g1, "_code_swap_tick", 0) == 2
            assert getattr(con_g2, "_code_swap_tick", 0) == 2
            assert next(seg for seg in sg1 if "r0" in seg.text).style == Style(
                bgcolor="red"
            )
            assert next(seg for seg in sg1 if "r1" in seg.text).style == Style(
                bgcolor="blue"
            )
        else:
            fast_rs = Table(box=box.SQUARE, padding=(0, 1), show_header=False)
            slow_rs = _SlowPathTable(box=box.SQUARE, padding=(0, 1), show_header=False)
            for tbl in (fast_rs, slow_rs):
                tbl.add_column("A")
                tbl.add_row("x")
            con_rs1 = _make_console(40)
            con_rs2 = _make_console(40)
            m_fast = fast_rs.__rich_measure__(con_rs1, con_rs1.options)
            m_slow = slow_rs.__rich_measure__(con_rs2, con_rs2.options)
            assert m_fast == m_slow
            assert m_fast == Measurement(22, 22)
            w_fast = fast_rs._calculate_column_widths(con_rs1, con_rs1.options)
            w_slow = slow_rs._calculate_column_widths(con_rs2, con_rs2.options)
            assert w_fast == w_slow == [20]
            srs1 = list(con_rs1.render(fast_rs))
            srs2 = list(con_rs2.render(slow_rs))
            assert srs1 == srs2
            rs_lines = [
                "".join(seg.text for seg in line) for line in Segment.split_lines(srs1)
            ]
            assert rs_lines and cell_len(rs_lines[0]) == 22
    finally:
        target_fn.__code__ = orig_code


@pytest.mark.parametrize(
    ("case_name", "none_style"),
    [
        ("meta_empty", Style(meta={})),
        ("from_meta_empty", Style.from_meta({})),
        ("on_empty", Style.on()),
        ("link_empty", Style(link="")),
    ],
)
def test_table_theme_none_falsy_non_null_styles_parity(
    case_name: str,
    none_style: Style,
) -> None:
    """Falsy non-null Style overrides for Theme('none') preserve exact _meta/_link/_link_id on padding segments."""
    assert not none_style
    assert type(none_style) is Style

    def _segment_signature(
        segments: list[Segment],
    ) -> list[
        tuple[
            str,
            object,
            type[Style] | None,
            bytes | None,
            str | None,
            str | None,
        ]
    ]:
        return [
            (
                seg.text,
                seg.control,
                type(seg.style) if seg.style is not None else None,
                seg.style._meta if seg.style is not None else None,
                seg.style._link if seg.style is not None else None,
                seg.style._link_id if seg.style is not None else None,
            )
            for seg in segments
        ]

    theme = Theme({"none": none_style})
    for table_style in ("none", "", "blue"):
        for padding in ((0, 1), (1, 1)):
            fast = Table(
                box=box.SQUARE,
                padding=padding,
                style=table_style,
                show_header=False,
            )
            slow = _SlowPathTable(
                box=box.SQUARE,
                padding=padding,
                style=table_style,
                show_header=False,
            )
            for tbl in (fast, slow):
                tbl.add_column("A", width=6)
                tbl.add_column("B", width=4)
                tbl.add_row("hello", "ok")

            con1 = Console(
                file=io.StringIO(),
                width=40,
                height=40,
                force_terminal=True,
                legacy_windows=False,
                color_system="truecolor",
                markup=False,
                highlight=False,
                theme=theme,
                _environ={},
            )
            con2 = Console(
                file=io.StringIO(),
                width=40,
                height=40,
                force_terminal=True,
                legacy_windows=False,
                color_system="truecolor",
                markup=False,
                highlight=False,
                theme=theme,
                _environ={},
            )
            s1 = list(con1.render(fast))
            s2 = list(con2.render(slow))
            assert s1 == s2, case_name
            assert _segment_signature(s1) == _segment_signature(s2), case_name

            pad_segs = [
                seg
                for seg in s1
                if seg.text
                and set(seg.text) <= {" "}
                and seg.style is not None
                and seg.style._meta == none_style._meta
                and seg.style._link == none_style._link
                and seg.style._link_id == none_style._link_id
            ]
            assert pad_segs, (case_name, table_style, padding)
