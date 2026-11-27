"""Regression tests for Rule with wide and multi-cell fill characters."""

from __future__ import annotations

import io

import pytest

from rich.align import AlignMethod
from rich.cells import cell_len
from rich.console import Console
from rich.rule import Rule


def _make_console(width: int) -> Console:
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


@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize("characters", ["🔥", "中", "❤️", "👍🏽", "+*", "─═"])
@pytest.mark.parametrize("title", ["部署状态 🚀", "中文标题"])
@pytest.mark.parametrize("width", [20, 30, 40, 41, 60])
def test_rule_wide_characters_preserve_title_and_exact_width(
    align: AlignMethod, characters: str, title: str, width: int
) -> None:
    """Rule with wide or multi-cell fill preserves the full title and exact cell width across alignments."""
    console = _make_console(width=width)
    console.print(Rule(title, characters=characters, align=align))
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 1
    line = lines[0]
    assert cell_len(line) == width
    assert title in line
    if align == "left":
        assert line.startswith(f"{title} ")
        assert characters[0] in line[len(title) + 1 :]
    elif align == "center":
        assert f" {title} " in line
        left_part, right_part = line.split(f" {title} ", 1)
        assert characters[0] in left_part
        assert characters[0] in right_part
    else:
        assert line.endswith(f" {title}")
        assert characters[0] in line[: -len(title) - 1]


@pytest.mark.parametrize("width", [30, 41])
def test_rule_right_aligned_styled_cjk_title_with_emoji_characters(width: int) -> None:
    """Markup-styled CJK/emoji titles stay intact and styled in right-aligned wide-char Rules."""
    console = _make_console(width=width)
    console.print(Rule("[bold cyan]部署状态 🚀[/]", characters="🔥", align="right"))
    lines = console.export_text(clear=False, styles=False).splitlines()
    styled = console.export_text(styles=True)

    assert len(lines) == 1
    assert cell_len(lines[0]) == width
    assert lines[0].endswith(" 部署状态 🚀")
    assert "\x1b[" in styled
