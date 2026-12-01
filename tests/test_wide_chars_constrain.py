"""Regression tests for Constrain.__rich_measure__ respecting options.max_width."""

from __future__ import annotations

import io

from rich import box
from rich.cells import cell_len
from rich.columns import Columns
from rich.console import Console, RenderableType
from rich.constrain import Constrain
from rich.measure import Measurement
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
