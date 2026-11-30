"""Regression tests for Rule with wide and multi-cell fill characters."""

from __future__ import annotations

import dataclasses
import io

import pytest

from rich._unicode_data._versions import VERSIONS
from rich.align import AlignMethod
from rich.cells import cell_len
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Span, Text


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


@pytest.mark.parametrize("align", ["left", "center", "right"])
def test_rule_does_not_mutate_text_title_across_narrow_and_wide_renders(
    align: AlignMethod,
) -> None:
    """Rendering Rule(Text(...)) at a narrow width does not truncate or mutate the caller's Text."""
    raw_title = "中英文混排标题测试 🚀"
    orig_spans = [Span(0, 4, "underline")]
    title = Text(raw_title, style="bold cyan", spans=list(orig_spans))
    rule = Rule(title, align=align)

    # 1. Narrow render truncates internally without mutating title
    narrow_console = _make_console(width=12)
    narrow_console.print(rule)
    narrow_lines = narrow_console.export_text(styles=False).splitlines()
    assert len(narrow_lines) == 1
    assert cell_len(narrow_lines[0]) == 12
    assert "…" in narrow_lines[0]
    assert title.plain == raw_title
    assert title.spans == orig_spans

    # 2. Re-rendering the same Rule at width=40 matches a fresh Rule byte-for-byte
    wide_console = _make_console(width=40)
    wide_console.print(rule)
    wide_plain = wide_console.export_text(clear=False, styles=False)
    wide_styled = wide_console.export_text(styles=True)

    fresh_console = _make_console(width=40)
    fresh_console.print(
        Rule(Text(raw_title, style="bold cyan", spans=list(orig_spans)), align=align)
    )
    fresh_plain = fresh_console.export_text(clear=False, styles=False)
    fresh_styled = fresh_console.export_text(styles=True)

    assert wide_plain == fresh_plain
    assert wide_styled == fresh_styled
    wide_lines = wide_plain.splitlines()
    assert len(wide_lines) == 1
    assert cell_len(wide_lines[0]) == 40
    assert raw_title in wide_lines[0]
    assert title.plain == raw_title
    assert title.spans == orig_spans


def test_rule_does_not_mutate_text_title_newlines_or_tabs() -> None:
    """Rule(Text(...)) does not mutate caller Text when normalizing newlines or expanding tabs."""
    raw_title = "中文\n换行\t制表"
    orig_spans = [Span(0, 2, "bold"), Span(3, 5, "italic")]
    title = Text(raw_title, spans=list(orig_spans))

    console = _make_console(width=40)
    console.print(Rule(title))
    lines = console.export_text(styles=False).splitlines()

    assert len(lines) == 1
    assert cell_len(lines[0]) == 40
    assert "\t" not in lines[0]
    assert title.plain == raw_title
    assert title.spans == orig_spans


@pytest.mark.parametrize("characters", ["─", "中", "🔥"])
def test_rule_untitled_honors_ascii_only_options(characters: str) -> None:
    """Untitled Rule with non-ASCII characters falls back to '-' under encoding='ascii'."""
    console = _make_console(width=10)
    ascii_options = dataclasses.replace(console.options, encoding="ascii", max_width=10)
    assert ascii_options.ascii_only is True

    rule = Rule(characters=characters)
    rendered = "".join(seg.text for seg in console.render(rule, ascii_options))
    lines = rendered.splitlines()
    assert lines == ["----------"]
    assert len(lines[0]) == 10
    assert lines[0].isascii()

    # ASCII characters remain intact under ascii_only=True
    ascii_rule = Rule(characters="=")
    ascii_rendered = "".join(
        seg.text for seg in console.render(ascii_rule, ascii_options)
    )
    assert ascii_rendered.splitlines() == ["=========="]


@pytest.mark.parametrize(
    "align,width",
    [
        ("center", 4),
        ("left", 2),
        ("right", 2),
    ],
)
def test_rule_narrow_fallback_honors_ascii_only_options(
    align: AlignMethod, width: int
) -> None:
    """Titled Rule falling back to a plain rule line when truncate_width <= 0 honors ascii_only."""
    console = _make_console(width=width)
    ascii_options = dataclasses.replace(
        console.options, encoding="ascii", max_width=width
    )
    assert ascii_options.ascii_only is True

    rule = Rule("中文标题", characters="中", align=align)
    rendered = "".join(seg.text for seg in console.render(rule, ascii_options))
    lines = rendered.splitlines()
    assert lines == ["-" * width]
    assert len(lines[0]) == width
    assert lines[0].isascii()


def test_rule_line_backward_compatible_two_arg_call() -> None:
    """Direct Rule._rule_line(chars_len, width) 2-arg call stays backward compatible."""
    rule_line = Rule(characters="=")._rule_line(1, 5)
    assert rule_line.plain == "====="
    assert cell_len(rule_line.plain) == 5


def _render_rule_plain(rule: Rule, width: int) -> str:
    console = _make_console(width=width)
    options = dataclasses.replace(console.options, max_width=width)
    return "".join(seg.text for seg in console.render(rule, options))


def test_rule_zwj_title_wide_chars_preserves_trailing_fill_space() -> None:
    """Multi-codepoint titles with trailing fill space are not shrunk by Text.rstrip_end."""
    # Exact Spot-Check Defect 6 reproducer: len('👨‍👩‍👧‍👦 中 ') == 10 > width == 6 == cell_len
    rendered_left = _render_rule_plain(
        Rule("👨‍👩‍👧‍👦", characters="中文", align="left"), width=6
    )
    assert rendered_left == "👨‍👩‍👧‍👦 中 \n"
    assert cell_len(rendered_left.rstrip("\n")) == 6

    rendered_center = _render_rule_plain(
        Rule("👨‍👩‍👧‍👦", characters="中文", align="center"), width=6
    )
    assert rendered_center == "  👨‍👩‍👧‍👦  \n"
    assert cell_len(rendered_center.rstrip("\n")) == 6

    rendered_right = _render_rule_plain(
        Rule("👨‍👩‍👧‍👦 ", characters="─", align="right"), width=8
    )
    assert rendered_right == "──── 👨‍👩‍👧‍👦 \n"
    assert cell_len(rendered_right.rstrip("\n")) == 8

    # end="" also preserves exact 6 cells without trailing newline
    rendered_no_end = _render_rule_plain(
        Rule("👨‍👩‍👧‍👦", characters="中文", align="left", end=""), width=6
    )
    assert rendered_no_end == "👨‍👩‍👧‍👦 中 "
    assert cell_len(rendered_no_end) == 6

    # Untitled _rule_line path with multi-codepoint wide characters at odd widths
    rendered_untitled = _render_rule_plain(Rule("", characters="👨‍👩‍👧‍👦"), width=3)
    assert rendered_untitled == "👨‍👩‍👧‍👦 \n"
    assert cell_len(rendered_untitled.rstrip("\n")) == 3


@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize(
    "title",
    [
        "",
        "👨‍👩‍👧‍👦",
        "1️⃣",
        "☀️",
        "☝🏽",
        "🇨🇳",
        "e\u0301",
        "\u200d🔥",
        "👨‍👩‍👧‍👦\n换行",
    ],
)
@pytest.mark.parametrize("characters", ["中文", "🚀", "—", "─", " ", "👨‍👩‍👧‍👦"])
def test_rule_multi_codepoint_graphemes_exact_width_1_to_12(
    align: AlignMethod, title: str, characters: str
) -> None:
    """Rule keeps exact single-line cell width 1..12 across multi-codepoint graphemes and wide fills."""
    console = _make_console(width=12)
    rule = Rule(title, characters=characters, align=align)
    for width in range(1, 13):
        options = dataclasses.replace(console.options, max_width=width)
        rendered = "".join(seg.text for seg in console.render(rule, options))
        lines = rendered.splitlines()
        assert len(lines) == 1
        assert cell_len(lines[0]) == width


def test_rule_in_panel_and_table_preserves_styled_trailing_fill() -> None:
    """Rule inside Panel, Panel.fit, and Table preserves full width and styled trailing fill cells."""
    rule = Rule("👨‍👩‍👧‍👦", characters="中文", align="left", style="red on blue")

    panel_console = _make_console(width=20)
    panel_console.print(Panel(rule, width=10))
    panel_plain_lines = panel_console.export_text(
        clear=False, styles=False
    ).splitlines()
    panel_styled = panel_console.export_text(styles=True)
    assert len(panel_plain_lines) == 3
    assert all(cell_len(line) == 10 for line in panel_plain_lines)
    assert "👨‍👩‍👧‍👦 中 " in panel_plain_lines[1]
    assert "\x1b[31;44m中 \x1b[0m" in panel_styled

    fit_console = _make_console(width=20)
    fit_console.print(Panel.fit(rule))
    fit_lines = fit_console.export_text(styles=False).splitlines()
    assert len(fit_lines) == 3
    assert len({cell_len(line) for line in fit_lines}) == 1

    table = Table(width=10)
    table.add_column("A", width=6)
    table.add_row(rule)
    table_console = _make_console(width=20)
    table_console.print(table)
    table_plain_lines = table_console.export_text(
        clear=False, styles=False
    ).splitlines()
    table_styled = table_console.export_text(styles=True)
    assert all(cell_len(line) == 10 for line in table_plain_lines)
    assert any("👨‍👩‍👧‍👦 中 " in line for line in table_plain_lines)
    assert "\x1b[31;44m中 \x1b[0m" in table_styled


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_rule_exact_width_across_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """Rule renders exact cell width across widths 1..12 for all 21 supported Unicode versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    console = _make_console(width=12)
    titles = ("", "👨‍👩‍👧‍👦", "1️⃣", "☀️", "☝🏽", "🇨🇳", "e\u0301")
    char_sets = (" ", "─", "中文", "🚀", "—", "👨‍👩‍👧‍👦")
    alignments: tuple[AlignMethod, ...] = ("left", "center", "right")

    for title in titles:
        for characters in char_sets:
            for align in alignments:
                rule = Rule(title, characters=characters, align=align)
                for width in range(1, 13):
                    options = dataclasses.replace(console.options, max_width=width)
                    rendered = "".join(
                        seg.text for seg in console.render(rule, options)
                    )
                    lines = rendered.splitlines()
                    assert len(lines) == 1
                    assert cell_len(lines[0], unicode_version=unicode_version) == width
