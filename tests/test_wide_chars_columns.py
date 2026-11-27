"""Regression tests for Columns narrow-width and zero-divisor clamping."""

from __future__ import annotations

import io

from rich.cells import cell_len
from rich.columns import Columns
from rich.console import Console


def _render_lines(columns: Columns, width: int) -> list[str]:
    console = Console(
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
    console.print(columns)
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
    assert len(lines) == 2
    assert all(cell_len(ln) <= 10 for ln in lines)
    assert "中文标题" in lines[0]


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
