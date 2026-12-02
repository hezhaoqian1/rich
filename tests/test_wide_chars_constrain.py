"""Regression tests for Constrain.__rich_measure__ and Measurement.get RichCast->str."""

from __future__ import annotations

import io

import pytest

from rich import box
from rich.cells import cell_len
from rich.columns import Columns
from rich.console import Console, RenderableType
from rich.constrain import Constrain
from rich.measure import Measurement
from rich.padding import Padding
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

CJK_ITEMS = ["中文一", "中文二", "中文三", "中文四"]
CJK_EMOJI_ITEMS = ["中文一", "🚀状态", "中文三", "🚀告警"]


def _make_local_square_box() -> box.Box:
    """Construct an isolated square Box without referencing global box constants."""
    return box.Box(
        "┌─┬┐\n" "│ ││\n" "├─┼┤\n" "│ ││\n" "├─┼┤\n" "├─┼┤\n" "│ ││\n" "└─┴┘\n"
    )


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


def _render_lines(renderable: RenderableType, width: int) -> list[str]:
    console = _make_console(width)
    console.print(renderable)
    return console.export_text(styles=False).splitlines()


def test_panel_fit_constrain_columns_snug_on_narrow_console() -> None:
    """Panel.fit(Constrain(Columns(...))) matches Panel.fit(Columns(...)) on narrow width."""
    constrained = Panel.fit(Constrain(Columns(CJK_ITEMS)))
    plain = Panel.fit(Columns(CJK_ITEMS))

    constrained_lines = _render_lines(constrained, width=20)
    plain_lines = _render_lines(plain, width=20)

    assert constrained_lines == plain_lines
    assert [cell_len(line) for line in constrained_lines] == [17] * len(
        constrained_lines
    )
    rendered = "\n".join(constrained_lines)
    for item in CJK_ITEMS:
        assert item in rendered


def test_constrain_measure_never_inflates_options_max_width() -> None:
    """Constrain.__rich_measure__ clamps self.width to options.max_width."""
    console = _make_console(width=19)
    constrained = Constrain(Columns(CJK_ITEMS))

    assert console.measure(constrained) == Measurement(13, 13)
    assert constrained.__rich_measure__(
        console, console.options.update_width(16)
    ) == Measurement(13, 13)
    assert Measurement.get(
        console, console.options.update_width(16), constrained
    ) == Measurement(13, 13)


def test_nested_constrain_measure_respects_outer_width() -> None:
    """Inner Constrain(width=80) cannot inflate outer Constrain(width=16)."""
    console = _make_console(width=80)
    nested = Constrain(Constrain(Columns(CJK_ITEMS), width=80), width=16)

    assert console.measure(nested) == Measurement(13, 13)
    assert nested.__rich_measure__(console, console.options) == Measurement(13, 13)

    panel_lines = _render_lines(Panel.fit(nested), width=80)
    expected_lines = _render_lines(
        Panel.fit(Constrain(Columns(CJK_ITEMS), width=16)), width=80
    )
    assert panel_lines == expected_lines
    assert [cell_len(line) for line in panel_lines] == [17] * len(panel_lines)


def test_constrain_in_narrow_table_column_does_not_squeeze_sibling() -> None:
    """Constrain(Columns(...)) in a Table cell does not bloat or squeeze sibling columns."""
    local_box = _make_local_square_box()

    # 1. Narrow console (width=25): Col 1 fits 1 column (6 cells + 2 padding = 8),
    #    keeping the table compact at outer width 21 instead of bloating to 25.
    table_constrained = Table(box=local_box)
    table_constrained.add_column("项")
    table_constrained.add_column("注")
    table_constrained.add_row(Constrain(Columns(CJK_EMOJI_ITEMS)), "状态🚀OK")

    table_plain = Table(box=local_box)
    table_plain.add_column("项")
    table_plain.add_column("注")
    table_plain.add_row(Columns(CJK_EMOJI_ITEMS), "状态🚀OK")

    constrained_lines = _render_lines(table_constrained, width=25)
    plain_lines = _render_lines(table_plain, width=25)
    assert constrained_lines == plain_lines
    assert [cell_len(line) for line in constrained_lines] == [21] * len(
        constrained_lines
    )
    assert any("状态🚀OK" in line for line in constrained_lines)

    # 2. Capped column (max_width=11) on width=24: Constrain must not bloat Col 1
    #    and squeeze the sibling column "状态正常 🚀" onto wrapped/truncated lines.
    table_squeezed = Table(box=local_box)
    table_squeezed.add_column("项", max_width=11)
    table_squeezed.add_column("说明")
    table_squeezed.add_row(Constrain(Columns(CJK_EMOJI_ITEMS)), "状态正常 🚀")

    table_squeezed_plain = Table(box=local_box)
    table_squeezed_plain.add_column("项", max_width=11)
    table_squeezed_plain.add_column("说明")
    table_squeezed_plain.add_row(Columns(CJK_EMOJI_ITEMS), "状态正常 🚀")

    squeezed_lines = _render_lines(table_squeezed, width=24)
    squeezed_plain_lines = _render_lines(table_squeezed_plain, width=24)
    assert squeezed_lines == squeezed_plain_lines
    assert [cell_len(line) for line in squeezed_lines] == [24] * len(squeezed_lines)
    assert any("状态正常 🚀" in line for line in squeezed_lines)


def test_constrain_controls_narrower_width_and_none() -> None:
    """Controls: self.width < options.max_width and self.width is None behave unchanged."""
    console = _make_console(width=40)

    text = Text("中文 节点 状态 🚀 正常")
    narrow = Constrain(text, width=10)
    assert console.measure(narrow) == Measurement(4, 10)
    assert narrow.__rich_measure__(console, console.options) == Measurement(4, 10)
    narrow_lines = _render_lines(narrow, width=40)
    assert all(cell_len(line) <= 10 for line in narrow_lines)
    assert " ".join(line.strip() for line in narrow_lines) == text.plain

    narrow_cols = Constrain(Columns(CJK_ITEMS), width=16)
    assert console.measure(narrow_cols) == Measurement(13, 13)

    unconstrained_text = Constrain(Text("中文 宽度 测试"), width=None)
    assert console.measure(unconstrained_text) == Measurement(4, 14)
    assert unconstrained_text.__rich_measure__(console, console.options) == Measurement(
        4, 14
    )

    unconstrained_cols = Constrain(Columns(CJK_ITEMS), width=None)
    assert console.measure(unconstrained_cols) == Measurement(27, 27)
    narrow_console = _make_console(width=19)
    assert narrow_console.measure(unconstrained_cols) == Measurement(13, 13)


class _StatusBadge:
    """RichCast object whose __rich__() returns a markup string."""

    def __init__(self, content: str = "[bold green]正常 🚀[/bold green]") -> None:
        self.content = content

    def __rich__(self) -> str:
        return self.content


class _ChainedOuter:
    """Chained RichCast object whose __rich__() returns another RichCast."""

    def __init__(self, inner: _StatusBadge) -> None:
        self.inner = inner

    def __rich__(self) -> _StatusBadge:
        return self.inner


class _RichStrSubclass(str):
    """str subclass implementing __rich__() returning a markup string."""

    def __rich__(self) -> str:
        return "[bold green]正常 🚀[/bold green]"


class _PlainStrSubclass(str):
    """str subclass without __rich__()."""


def _make_rich_cast_console(
    width: int, *, markup: bool = True, emoji: bool = True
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
        emoji=emoji,
        highlight=False,
        _environ={},
    )


def _render_rich_cast_lines(
    renderable: RenderableType,
    width: int,
    *,
    markup: bool = True,
    emoji: bool = True,
) -> list[str]:
    console = _make_rich_cast_console(width, markup=markup, emoji=emoji)
    console.print(renderable)
    return console.export_text(styles=False).splitlines()


def test_measure_rich_cast_returning_str_and_containers() -> None:
    """Measurement.get measures RichCast->str accurately for direct & container layouts."""
    raw = "[bold green]正常 🚀[/bold green]"
    badge = _StatusBadge(raw)
    console = _make_rich_cast_console(width=40)

    # Direct measurement matches raw markup string
    assert console.measure(badge) == Measurement(4, 7)
    assert Measurement.get(console, console.options, badge) == Measurement(4, 7)
    assert console.measure(badge) == console.measure(raw)

    # Panel.fit(badge, padding=0) fits snugly at 9 cells (not full console width 40)
    panel_badge_lines = _render_rich_cast_lines(Panel.fit(badge, padding=0), width=40)
    panel_raw_lines = _render_rich_cast_lines(Panel.fit(raw, padding=0), width=40)
    assert panel_badge_lines == panel_raw_lines
    assert [cell_len(line) for line in panel_badge_lines] == [9, 9, 9]
    assert "正常 🚀" in panel_badge_lines[1]

    # Table column fits cleanly alongside Chinese sibling column without starving it
    local_box = _make_local_square_box()
    table_badge = Table(box=local_box)
    table_badge.add_column("状态")
    table_badge.add_column("节点说明")
    table_badge.add_row(badge, "核心节点运行正常")

    table_raw = Table(box=local_box)
    table_raw.add_column("状态")
    table_raw.add_column("节点说明")
    table_raw.add_row(raw, "核心节点运行正常")

    table_badge_lines = _render_rich_cast_lines(table_badge, width=32)
    table_raw_lines = _render_rich_cast_lines(table_raw, width=32)
    assert table_badge_lines == table_raw_lines
    assert [cell_len(line) for line in table_badge_lines] == [30] * len(
        table_badge_lines
    )
    assert any("核心节点运行正常" in line for line in table_badge_lines)

    # Columns([badge, badge]) renders side-by-side on a single line
    cols_badge_lines = _render_rich_cast_lines(Columns([badge, badge]), width=40)
    cols_raw_lines = _render_rich_cast_lines(Columns([raw, raw]), width=40)
    assert cols_badge_lines == cols_raw_lines
    assert len(cols_badge_lines) == 1
    assert cols_badge_lines[0].count("正常 🚀") == 2

    # Padding(badge, 1, expand=False) fits cleanly at 9 cells (not full console width 40)
    padded_badge = Padding(badge, 1, expand=False)
    padded_raw = Padding(raw, 1, expand=False)
    assert console.measure(padded_badge) == Measurement(6, 9)
    pad_badge_lines = _render_rich_cast_lines(padded_badge, width=40)
    pad_raw_lines = _render_rich_cast_lines(padded_raw, width=40)
    assert pad_badge_lines == pad_raw_lines
    assert [cell_len(line) for line in pad_badge_lines] == [9, 9, 9]
    assert "正常 🚀" in pad_badge_lines[1]


def test_measure_chained_rich_cast_and_str_subclass() -> None:
    """Chained RichCast -> RichCast -> str and str subclasses with __rich__ measure accurately."""
    console = _make_rich_cast_console(width=40)
    badge = _StatusBadge()
    outer = _ChainedOuter(badge)

    assert console.measure(outer) == Measurement(4, 7)
    outer_panel_lines = _render_rich_cast_lines(Panel.fit(outer, padding=0), width=40)
    badge_panel_lines = _render_rich_cast_lines(Panel.fit(badge, padding=0), width=40)
    assert outer_panel_lines == badge_panel_lines
    assert [cell_len(line) for line in outer_panel_lines] == [9, 9, 9]

    # str subclass defining __rich__() must be cast before render_str
    rich_str = _RichStrSubclass("placeholder with very long unformatted content")
    assert console.measure(rich_str) == Measurement(4, 7)
    rich_str_panel_lines = _render_rich_cast_lines(
        Panel.fit(rich_str, padding=0), width=40
    )
    assert rich_str_panel_lines == badge_panel_lines
    assert [cell_len(line) for line in rich_str_panel_lines] == [9, 9, 9]

    # Plain str subclass without __rich__() continues to measure as str
    plain_sub = _PlainStrSubclass("[bold green]正常 🚀[/bold green]")
    assert console.measure(plain_sub) == Measurement(4, 7)


def test_measure_rich_cast_str_respects_markup_and_emoji_options() -> None:
    """Measurement.get passes options.markup and respects Console(markup=False, emoji=False)."""
    raw = "[bold green]正常 🚀[/bold green]"
    badge = _StatusBadge(raw)

    console_no_markup = _make_rich_cast_console(width=60, markup=False)
    assert console_no_markup.measure(badge) == Measurement(10, 32)
    assert console_no_markup.measure(badge) == console_no_markup.measure(raw)

    console_markup = _make_rich_cast_console(width=60, markup=True)
    assert console_markup.measure(
        badge, options=console_markup.options.update(markup=False)
    ) == Measurement(10, 32)
    assert console_no_markup.measure(
        badge, options=console_no_markup.options.update(markup=True)
    ) == Measurement(4, 7)

    emoji_raw = "[bold]:rocket: 正常[/bold]"
    emoji_badge = _StatusBadge(emoji_raw)
    console_emoji_on = _make_rich_cast_console(width=40, markup=True, emoji=True)
    console_emoji_off = _make_rich_cast_console(width=40, markup=True, emoji=False)

    assert console_emoji_on.measure(emoji_badge) == Measurement(4, 7)
    assert console_emoji_on.measure(emoji_badge) == console_emoji_on.measure(emoji_raw)
    assert console_emoji_off.measure(emoji_badge) == Measurement(8, 13)
    assert console_emoji_off.measure(emoji_badge) == console_emoji_off.measure(
        emoji_raw
    )


def test_measure_rich_cast_str_live_unicode_version_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live UNICODE_VERSION switching updates RichCast->str measurements with VS16/skin-tone/CJK."""
    badge = _StatusBadge("[bold]中文 \u270c\U0001f3fd \u2764\ufe0f 🚀[/bold]")
    console = _make_rich_cast_console(width=40)

    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    assert console.measure(badge) == Measurement(4, 13)
    lines_17 = _render_rich_cast_lines(Panel.fit(badge, padding=0), width=40)
    assert [cell_len(line) for line in lines_17] == [15, 15, 15]

    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    assert console.measure(badge) == Measurement(4, 11)
    lines_8 = _render_rich_cast_lines(Panel.fit(badge, padding=0), width=40)
    assert [cell_len(line) for line in lines_8] == [13, 13, 13]

    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    assert console.measure(badge) == Measurement(4, 13)
    lines_17_again = _render_rich_cast_lines(Panel.fit(badge, padding=0), width=40)
    assert [cell_len(line) for line in lines_17_again] == [15, 15, 15]
