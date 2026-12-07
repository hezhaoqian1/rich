"""Regression tests for Rule with wide and multi-cell fill characters."""

from __future__ import annotations

import dataclasses
import io
import re

import pytest

from rich._unicode_data._versions import VERSIONS
from rich.align import AlignMethod
from rich.cells import cell_len
from rich.console import Console, JustifyMethod
from rich.panel import Panel
from rich.rule import Rule
from rich.segment import Segment
from rich.style import Style
from rich.table import Table
from rich.text import Span, Text
from rich.theme import Theme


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

    rendered_center_fallback = _render_rule_plain(
        Rule("👨‍👩‍👧‍👦", characters="中文", align="center"), width=6
    )
    assert rendered_center_fallback == "中文中\n"
    assert cell_len(rendered_center_fallback.rstrip("\n")) == 6

    rendered_center = _render_rule_plain(
        Rule("👨‍👩‍👧‍👦", characters="中文", align="center"), width=9
    )
    assert rendered_center == "中 👨‍👩‍👧‍👦 中 \n"
    assert cell_len(rendered_center.rstrip("\n")) == 9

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


@pytest.mark.parametrize("characters", ["⭐", "✨", "＝", "🔥", "👨‍👩‍👧‍👦"])
@pytest.mark.parametrize("width", [20, 80])
def test_rule_wide_characters_exact_single_space_gap_and_symmetric_margins(
    characters: str, width: int
) -> None:
    """Wide-char Rules shift split-glyph padding to the outer left edge, avoiding double spaces before title."""
    title = "中文标题"  # 8 cells

    center_console = _make_console(width=width)
    center_console.print(
        Rule(title, characters=characters, align="center", style="red on blue")
    )
    center_line = center_console.export_text(clear=False, styles=False).splitlines()[0]
    center_styled = center_console.export_text(styles=True)
    side_count = ((width - 8) // 2 - 1) // 2
    expected_center = f" {characters * side_count} {title} {characters * side_count} "
    assert center_line == expected_center
    assert cell_len(center_line) == width
    assert f"  {title}" not in center_line
    assert f"{title}  " not in center_line
    assert f"\x1b[31;44m {characters * side_count} \x1b[0m" in center_styled

    right_console = _make_console(width=width)
    right_console.print(
        Rule(title, characters=characters, align="right", style="red on blue")
    )
    right_line = right_console.export_text(clear=False, styles=False).splitlines()[0]
    right_styled = right_console.export_text(styles=True)
    right_count = (width - 8 - 1) // 2
    expected_right = f" {characters * right_count} {title}"
    assert right_line == expected_right
    assert cell_len(right_line) == width
    assert f"  {title}" not in right_line
    assert f"\x1b[31;44m {characters * right_count}\x1b[0m " in right_styled

    left_line = _render_rule_plain(
        Rule(title, characters=characters, align="left"), width=width
    ).rstrip("\n")
    expected_left = f"{title} {characters * right_count} "
    assert left_line == expected_left
    assert cell_len(left_line) == width
    assert f"{title}  " not in left_line


def test_rule_mixed_width_and_space_patterns_preserve_legitimate_spaces() -> None:
    """Mixed-width patterns shift only synthetic split spaces while preserving legitimate pattern spaces."""
    # Wide + narrow pattern: split space shifts to outer left edge
    center_mixed = _render_rule_plain(
        Rule("中文", characters="⭐-", align="center"), width=14
    ).rstrip("\n")
    assert center_mixed == " ⭐- 中文 ⭐- "
    assert cell_len(center_mixed) == 14

    right_mixed = _render_rule_plain(
        Rule("中文", characters="⭐-", align="right"), width=9
    ).rstrip("\n")
    assert right_mixed == " ⭐- 中文"
    assert cell_len(right_mixed) == 9

    # Narrow + wide pattern: split space shifts cleanly to outer left edge
    center_narrow_wide = _render_rule_plain(
        Rule("A", characters="-⭐", align="center"), width=7
    ).rstrip("\n")
    assert center_narrow_wide == " - A - "
    assert cell_len(center_narrow_wide) == 7

    # Pattern with legitimate trailing space ("⭐ "):
    # At left_length=3, "⭐ " is an exact prefix -> legitimate trailing space stays
    right_legit = _render_rule_plain(
        Rule("中文", characters="⭐ ", align="right"), width=8
    ).rstrip("\n")
    assert right_legit == "⭐  中文"
    assert cell_len(right_legit) == 8

    # At left_length=4, "⭐  " has a synthetic split space -> only the synthetic space shifts left
    right_split = _render_rule_plain(
        Rule("中文", characters="⭐ ", align="right"), width=9
    ).rstrip("\n")
    assert right_split == " ⭐  中文"
    assert cell_len(right_split) == 9

    # Leading ZWJ in characters never collapses width during left-shift
    for align in ("left", "center", "right"):
        for width in range(1, 16):
            line = _render_rule_plain(
                Rule("中文", characters="\u200d🔥", align=align), width=width
            ).rstrip("\n")
            assert cell_len(line) == width


@pytest.mark.parametrize(
    "width,expected",
    [
        (4, "⭐⭐"),
        (5, "⭐⭐ "),
        (6, "⭐⭐⭐"),
        (7, "⭐ … ⭐"),
        (8, "⭐ … ⭐ "),
        (9, "⭐ 中… ⭐"),
        (10, "⭐ 中文 ⭐"),
        (11, "⭐ 中文 ⭐ "),
        (12, " ⭐ 中文 ⭐ "),
    ],
)
def test_rule_wide_characters_narrow_center_preserves_both_sides(
    width: int, expected: str
) -> None:
    """Narrow center-aligned wide-char Rules never erase rule glyphs or become lopsided."""
    line = _render_rule_plain(
        Rule("中文", characters="⭐", align="center"), width=width
    ).rstrip("\n")
    assert line == expected
    assert cell_len(line) == width


@pytest.mark.parametrize(
    "align,width,expected",
    [
        ("left", 3, "⭐ "),
        ("left", 4, "… ⭐"),
        ("left", 6, "中… ⭐"),
        ("left", 7, "中文 ⭐"),
        ("left", 8, "中文 ⭐ "),
        ("right", 3, "⭐ "),
        ("right", 4, "⭐ …"),
        ("right", 6, "⭐ 中…"),
        ("right", 7, "⭐ 中文"),
        ("right", 8, " ⭐ 中文"),
    ],
)
def test_rule_wide_characters_narrow_left_right_preserves_rule_glyphs(
    align: AlignMethod, width: int, expected: str
) -> None:
    """Narrow left/right wide-char Rules fall back cleanly or keep at least one full rule glyph."""
    line = _render_rule_plain(
        Rule("中文", characters="⭐", align=align), width=width
    ).rstrip("\n")
    assert line == expected
    assert cell_len(line) == width


@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize(
    "characters,first_glyph",
    [("⭐", "⭐"), ("🔥", "🔥"), ("⭐-", "⭐"), ("👨‍👩‍👧‍👦", "👨‍👩‍👧‍👦")],
)
@pytest.mark.parametrize("title", ["中文", "中文标题", "🚀", "A"])
@pytest.mark.parametrize("width", range(4, 13))
def test_rule_wide_characters_narrow_widths_visible_glyph_invariant(
    align: AlignMethod, characters: str, first_glyph: str, title: str, width: int
) -> None:
    """Whenever width > required_space, wide-char Rules show the first glyph on every rule side."""
    line = _render_rule_plain(
        Rule(title, characters=characters, align=align), width=width
    ).rstrip("\n")
    assert cell_len(line) == width
    required_space = 6 if align == "center" else 3
    if width > required_space:
        if align == "center":
            assert line.count(first_glyph) >= 2
        else:
            assert first_glyph in line


def test_rule_wide_characters_dynamic_unicode_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule adapts first-grapheme required space and split-space shifting dynamically to UNICODE_VERSION."""
    rule_center = Rule("A", characters="🚀", align="center")
    rule_right = Rule("中文", characters="🚀", align="right")

    # Unicode 8.0.0: 🚀 is 1 cell -> required_space=4 (center), no split-space shift
    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    center_v8 = _render_rule_plain(rule_center, width=5).rstrip("\n")
    assert center_v8 == "🚀 A 🚀"
    assert cell_len(center_v8, unicode_version="8.0.0") == 5

    right_v8 = _render_rule_plain(rule_right, width=10).rstrip("\n")
    assert right_v8 == "🚀🚀🚀🚀🚀 中文"
    assert cell_len(right_v8, unicode_version="8.0.0") == 10

    # Unicode 17.0.0: 🚀 is 2 cells -> required_space=6 (center), split-space shifts left
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    center_v17_narrow = _render_rule_plain(rule_center, width=5).rstrip("\n")
    assert center_v17_narrow == "🚀🚀 "
    assert cell_len(center_v17_narrow, unicode_version="17.0.0") == 5

    center_v17_fit = _render_rule_plain(rule_center, width=7).rstrip("\n")
    assert center_v17_fit == "🚀 A 🚀"
    assert cell_len(center_v17_fit, unicode_version="17.0.0") == 7

    right_v17 = _render_rule_plain(rule_right, width=10).rstrip("\n")
    assert right_v17 == " 🚀🚀 中文"
    assert cell_len(right_v17, unicode_version="17.0.0") == 10


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_rule_wide_characters_no_double_space_across_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """Wide-char Rules keep exact cell width and single-space title gaps across all 21 Unicode versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    title = "中文标题"
    for characters in ("⭐", "🚀", "👨‍👩‍👧‍👦"):
        for align in ("left", "center", "right"):
            line = _render_rule_plain(
                Rule(title, characters=characters, align=align), width=20
            ).rstrip("\n")
            assert cell_len(line, unicode_version=unicode_version) == 20
            assert f"  {title}" not in line
            assert f"{title}  " not in line


@pytest.mark.parametrize(
    "characters,align,width,expected",
    [
        ("─", "center", 4, "────"),
        ("─", "center", 5, "─ … ─"),
        ("─", "center", 16, "───── foo ──────"),
        ("─", "left", 2, "──"),
        ("─", "left", 3, "… ─"),
        ("─", "right", 2, "──"),
        ("─", "right", 3, "─ …"),
        ("═", "center", 16, "═════ foo ══════"),
        ("+*", "center", 16, "+*+*+ foo +*+*+*"),
        (".,", "right", 16, ".,.,.,.,.,., foo"),
    ],
)
def test_rule_single_cell_characters_unchanged(
    characters: str, align: AlignMethod, width: int, expected: str
) -> None:
    """Single-cell fill characters keep identical rendering across alignments and widths."""
    title = "ABCD" if width <= 5 else "foo"
    line = _render_rule_plain(
        Rule(title, characters=characters, align=align), width=width
    ).rstrip("\n")
    assert line == expected
    assert cell_len(line) == width


@pytest.mark.parametrize(
    "width,expected",
    [
        (6, "＝＝＝"),
        (7, "＝＝＝ "),
    ],
)
def test_rule_untitled_wide_chars_honors_empty_end(width: int, expected: str) -> None:
    """Untitled Rule with wide characters honors end='' without emitting a trailing newline."""
    rendered = _render_rule_plain(Rule("", characters="＝", end=""), width=width)
    assert rendered == expected
    assert "\n" not in rendered
    assert cell_len(rendered) == width

    console = _make_console(width=width)
    console.print(Rule("", characters="＝", end=""))
    assert console.export_text(styles=False) == expected


@pytest.mark.parametrize(
    "characters,width,expected",
    [
        ("─", 6, "──────\n\n"),
        ("＝", 6, "＝＝＝\n\n"),
        ("＝", 7, "＝＝＝ \n\n"),
    ],
)
def test_rule_untitled_honors_custom_multiline_end(
    characters: str, width: int, expected: str
) -> None:
    """Untitled Rule honors custom multi-character end values for narrow and wide fills."""
    rendered = _render_rule_plain(
        Rule("", characters=characters, end="\n\n"), width=width
    )
    assert rendered == expected
    assert rendered.endswith("\n\n")
    assert cell_len(rendered[:-2]) == width


@pytest.mark.parametrize(
    "width,expected",
    [
        (7, "＝ … ＝"),
        (6, "＝＝＝"),
    ],
)
def test_rule_wide_chars_center_fallback_boundary_honors_empty_end(
    width: int, expected: str
) -> None:
    """Titled center Rule honors end='' consistently on both sides of the narrow fallback boundary."""
    rendered = _render_rule_plain(
        Rule("中文", characters="＝", align="center", end=""), width=width
    )
    assert rendered == expected
    assert "\n" not in rendered
    assert cell_len(rendered) == width


def test_rule_wide_chars_narrow_left_fallback_honors_crlf_end() -> None:
    """Narrow left-aligned wide-char Rule fallback honors custom CRLF end."""
    rendered = _render_rule_plain(
        Rule("中文", characters="🔥", align="left", end="\r\n"), width=3
    )
    assert rendered == "🔥 \r\n"
    assert rendered.endswith("\r\n")
    assert cell_len(rendered[:-2]) == 3


@pytest.mark.parametrize(
    "title,characters,align,width,expected",
    [
        ("系统监控——东京", "─", "center", 6, "─ … ──"),
        ("⚠️告警🇨🇳👨‍👩‍👧‍👦", "─", "center", 6, "─ … ──"),
        ("中英文API", "─", "center", 6, "─ … ──"),
        ("系统监控日志报告", "─", "center", 10, "─ 系统… ──"),
        ("系统监控日志报告", "─", "left", 10, "系统监… ──"),
        ("系统监控日志报告", "─", "right", 10, "── 系统监…"),
        ("中文", "⭐", "center", 8, "⭐ … ⭐ "),
        ("中文", "⭐", "left", 5, "… ⭐ "),
        ("中文", "⭐", "right", 5, " ⭐ …"),
        ("Hello World", "─", "center", 10, "─ Hello… ─"),
        ("Hello World", "─", "left", 8, "Hello… ─"),
        ("Hello World", "─", "right", 8, "─ Hello…"),
    ],
)
def test_rule_truncation_avoids_synthetic_split_space(
    title: str,
    characters: str,
    align: AlignMethod,
    width: int,
    expected: str,
) -> None:
    """Truncating wide CJK/emoji titles in Rule never emits a synthetic space before '…'."""
    line = _render_rule_plain(
        Rule(title, characters=characters, align=align), width=width
    ).rstrip("\n")
    assert line == expected
    assert cell_len(line) == width


@pytest.mark.parametrize(
    "title,align,width,expected",
    [
        # Exact 2-char Chinese em-dash and ellipsis pairs are not split right before "…"
        ("系统监控——东京", "center", 14, "─ 系统监控… ──"),
        ("系统监控——东京", "left", 12, "系统监控… ──"),
        ("系统监控——东京", "right", 12, "── 系统监控…"),
        ("系统监控……东京", "center", 14, "─ 系统监控… ──"),
        ("——东京", "center", 6, "─ … ──"),
        ("……东京", "center", 6, "─ … ──"),
        # Intact 2-char pair that fits before "…" is preserved
        ("系统监控——东京", "center", 15, "─ 系统监控——… ─"),
        # 3-char runs are not exact 2-char pairs and are not backed up
        ("———测试", "center", 6, "─ —… ─"),
        ("———测试", "center", 7, "─ ——… ─"),
        ("………测试", "center", 6, "─ …… ─"),
        # Genuine space right before the truncation point is preserved
        ("中文 测试", "center", 10, "─ 中文 … ─"),
        ("中文 测试", "left", 8, "中文 … ─"),
        ("中文 测试", "right", 8, "─ 中文 …"),
    ],
)
def test_rule_truncation_preserves_cjk_pairs_and_genuine_spaces(
    title: str, align: AlignMethod, width: int, expected: str
) -> None:
    """Rule truncation backs up exact 2-char '——'/'……' pairs while preserving 3-char runs and real spaces."""
    line = _render_rule_plain(Rule(title, align=align), width=width).rstrip("\n")
    assert line == expected
    assert cell_len(line) == width


def test_rule_truncation_preserves_title_styles_and_spans() -> None:
    """Truncated Rule titles trim and preserve styles/spans without mutating caller Text."""
    raw_pair_title = "系统监控——东京"
    pair_spans = [Span(0, 4, "underline"), Span(4, 8, "red")]
    pair_text = Text(raw_pair_title, style="bold cyan", spans=list(pair_spans))

    pair_console = _make_console(width=14)
    pair_console.print(Rule(pair_text, align="center"))
    pair_plain = pair_console.export_text(clear=False, styles=False).splitlines()[0]
    pair_styled = pair_console.export_text(styles=True)

    assert pair_plain == "─ 系统监控… ──"
    assert cell_len(pair_plain) == 14
    assert "—" not in pair_plain
    assert "\x1b[1;4;36m系统监控\x1b[0m\x1b[1;31m…\x1b[0m" in pair_styled
    assert pair_text.plain == raw_pair_title
    assert pair_text.spans == pair_spans

    raw_cjk_title = "系统监控日志报告"
    cjk_spans = [Span(0, 2, "italic"), Span(2, 6, "yellow")]
    cjk_text = Text(raw_cjk_title, style="bold magenta", spans=list(cjk_spans))

    cjk_console = _make_console(width=10)
    cjk_console.print(Rule(cjk_text, align="center"))
    cjk_plain = cjk_console.export_text(clear=False, styles=False).splitlines()[0]
    cjk_styled = cjk_console.export_text(styles=True)

    assert cjk_plain == "─ 系统… ──"
    assert cell_len(cjk_plain) == 10
    assert "\x1b[1;3;35m系统\x1b[0m\x1b[1;33m…\x1b[0m" in cjk_styled
    assert cjk_text.plain == raw_cjk_title
    assert cjk_text.spans == cjk_spans

    markup_console = _make_console(width=8)
    markup_console.print(Rule("[bold green]中文[/]", characters="⭐", align="center"))
    markup_plain = markup_console.export_text(clear=False, styles=False).splitlines()[0]
    markup_styled = markup_console.export_text(styles=True)

    assert markup_plain == "⭐ … ⭐ "
    assert cell_len(markup_plain) == 8
    assert "\x1b[1;32m…\x1b[0m" in markup_styled


def test_rule_truncation_dynamic_unicode_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule title truncation respects live UNICODE_VERSION width changes."""
    rule = Rule("🚀告警", align="center")

    # Unicode 8.0.0: 🚀 is 1 cell -> fits before '…' at width=6 (truncate_width=2)
    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    line_v8 = _render_rule_plain(rule, width=6).rstrip("\n")
    assert line_v8 == "─ 🚀… ─"
    assert cell_len(line_v8, unicode_version="8.0.0") == 6

    # Unicode 17.0.0: 🚀 is 2 cells -> split space removed -> '…' only
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    line_v17 = _render_rule_plain(rule, width=6).rstrip("\n")
    assert line_v17 == "─ … ──"
    assert cell_len(line_v17, unicode_version="17.0.0") == 6


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_rule_truncation_parity_across_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """Truncated CJK/emoji Rules keep exact width, no ghost space, and intact pairs across all 21 Unicode versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    spaceless_titles = (
        "系统监控——东京",
        "系统监控……东京",
        "⚠️告警🇨🇳👨‍👩‍👧‍👦",
        "中英文API",
    )
    alignments: tuple[AlignMethod, ...] = ("left", "center", "right")

    for title in spaceless_titles:
        for align in alignments:
            rule = Rule(title, align=align)
            for width in range(1, 18):
                line = _render_rule_plain(rule, width=width).rstrip("\n")
                assert cell_len(line, unicode_version=unicode_version) == width
                if " " not in line:
                    continue
                if align == "center":
                    title_part = line.lstrip("─").rstrip("─")[1:-1]
                elif align == "left":
                    title_part = line.rstrip("─")[:-1]
                else:
                    title_part = line.lstrip("─")[1:]
                assert not title_part.endswith(" …")
                if title == "系统监控——东京":
                    assert not (
                        title_part.endswith("—…") and not title_part.endswith("——…")
                    )
                elif title == "系统监控……东京":
                    assert not (
                        title_part.endswith("……") and not title_part.endswith("………")
                    )

    # Also verify exact cell width with wide fill characters and spaced/3-dash titles
    for title in ("中文 测试", "———测试", "系统监控——东京"):
        for align in alignments:
            rule = Rule(title, characters="⭐", align=align)
            for width in range(1, 16):
                line = _render_rule_plain(rule, width=width).rstrip("\n")
                assert cell_len(line, unicode_version=unicode_version) == width


@pytest.mark.parametrize("characters", ["🌟", "🇨🇳", "中", "＝", "─"])
@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize("justify", ["left", "center", "right", "full"])
@pytest.mark.parametrize("width", [11, 12])
def test_rule_wide_characters_preserve_alignment_and_style_under_options_justify(
    characters: str,
    align: AlignMethod,
    justify: JustifyMethod,
    width: int,
) -> None:
    """Pre-aligned Rule preserves alignment and trailing style under any ConsoleOptions.justify."""
    rule = Rule("中文", characters=characters, align=align, style="on blue")
    console = _make_console(width=width)
    baseline_options = dataclasses.replace(
        console.options, max_width=width, justify=None
    )
    justified_options = dataclasses.replace(
        console.options, max_width=width, justify=justify
    )

    baseline_segments = list(console.render(rule, baseline_options))
    justified_segments = list(console.render(rule, justified_options))
    assert justified_segments == baseline_segments

    plain_line = "".join(seg.text for seg in justified_segments).rstrip("\n")
    assert cell_len(plain_line) == width

    expected_bg = Style.parse("on blue")
    content_segments = [seg for seg in justified_segments if seg.text != "\n"]
    if plain_line.endswith(" "):
        assert content_segments[-1].style == expected_bg

    if width == 12 and characters == "🌟":
        expected_by_align = {
            "left": "中文 🌟🌟🌟 ",
            "center": " 🌟 中文 🌟 ",
            "right": " 🌟🌟🌟 中文",
        }
        assert plain_line == expected_by_align[align]
    elif width == 12 and characters == "─":
        expected_single_cell = {
            "left": "中文 ───────",
            "center": "─── 中文 ───",
            "right": "─────── 中文",
        }
        assert plain_line == expected_single_cell[align]


@pytest.mark.parametrize("characters", ["🌟", "🇨🇳", "中", "─"])
@pytest.mark.parametrize("justify", ["left", "center", "right", "full"])
@pytest.mark.parametrize("width", [1, 2, 3, 11, 12])
def test_rule_untitled_and_narrow_fallback_preserve_alignment_and_style_under_options_justify(
    characters: str,
    justify: JustifyMethod,
    width: int,
) -> None:
    """Untitled Rules and narrow (<4) titled fallbacks stay aligned and styled under options.justify."""
    console = _make_console(width=width)
    baseline_options = dataclasses.replace(
        console.options, max_width=width, justify=None
    )
    justified_options = dataclasses.replace(
        console.options, max_width=width, justify=justify
    )
    expected_bg = Style.parse("on blue")

    rules: list[Rule] = [Rule(characters=characters, style="on blue")]
    if width < 4:
        for align in ("left", "center", "right"):
            rules.append(
                Rule("中文", characters=characters, align=align, style="on blue")
            )

    for rule in rules:
        baseline_segments = list(console.render(rule, baseline_options))
        justified_segments = list(console.render(rule, justified_options))
        assert justified_segments == baseline_segments

        plain_line = "".join(seg.text for seg in justified_segments).rstrip("\n")
        assert cell_len(plain_line) == width
        content_segments = [seg for seg in justified_segments if seg.text != "\n"]
        if not rule.title or characters != "─" or width < 3 or rule.align == "center":
            assert all(seg.style == expected_bg for seg in content_segments)

        if characters == "🌟" and width == 11:
            assert plain_line == "🌟🌟🌟🌟🌟 "
        elif characters == "🌟" and width == 3:
            assert plain_line == "🌟 "


def test_rule_line_uses_default_justify_and_print_full_justify() -> None:
    """Rule._rule_line sets justify='default' and console.print(..., justify='full') keeps trailing style."""
    assert Rule(characters="🌟")._rule_line(2, 5).justify == "default"

    console = _make_console(width=12)
    console.print(
        Rule("中文", characters="🌟", align="left", style="on blue"), justify="full"
    )
    plain = console.export_text(clear=False, styles=False).splitlines()[0]
    styled = console.export_text(styles=True)
    assert plain == "中文 🌟🌟🌟 "
    assert cell_len(plain) == 12
    assert "\x1b[44m🌟🌟🌟 \x1b[0m" in styled


@pytest.mark.parametrize("col_justify", ["left", "center", "right", "full"])
def test_rule_in_justified_table_columns_and_panel_preserves_alignment_and_style(
    col_justify: JustifyMethod,
) -> None:
    """Wide-char Rules inside right/center/full-justified Table columns and Panels keep alignment and bg style."""
    table = Table()
    table.add_column("A", width=12, justify=col_justify)
    table.add_row(Rule("中文", characters="🌟", align="left", style="on blue"))
    table.add_row(Rule("中文", characters="🌟", align="center", style="on blue"))
    table.add_row(Rule("中文", characters="🌟", align="right", style="on blue"))
    table.add_row(Rule("中文", characters="🇨🇳", align="left", style="on blue"))
    table.add_row(Rule("中文", characters="中", align="left", style="on blue"))
    table.add_row(Rule("中文", characters="─", align="left", style="on blue"))

    console = _make_console(width=40)
    console.print(table)
    plain_lines = console.export_text(clear=False, styles=False).splitlines()
    styled = console.export_text(styles=True)

    assert "│ 中文 🌟🌟🌟  │" in plain_lines
    assert "│  🌟 中文 🌟  │" in plain_lines
    assert "│  🌟🌟🌟 中文 │" in plain_lines
    assert "│ 中文 🇨🇳🇨🇳🇨🇳  │" in plain_lines
    assert "│ 中文 中中中  │" in plain_lines
    assert "│ 中文 ─────── │" in plain_lines
    assert "\x1b[44m🌟🌟🌟 \x1b[0m" in styled
    assert "\x1b[44m 🌟 \x1b[0m中文\x1b[44m 🌟 \x1b[0m" in styled
    assert "\x1b[44m🇨🇳🇨🇳🇨🇳 \x1b[0m" in styled
    assert "\x1b[44m中中中 \x1b[0m" in styled

    odd_table = Table()
    odd_table.add_column("Odd", width=11, justify=col_justify)
    odd_table.add_column("Min", width=3, justify=col_justify)
    odd_table.add_row(
        Rule(characters="🌟", style="on blue"),
        Rule("中文", characters="🌟", align="center", style="on blue"),
    )
    odd_console = _make_console(width=40)
    odd_console.print(odd_table)
    odd_plain = odd_console.export_text(clear=False, styles=False).splitlines()
    odd_styled = odd_console.export_text(styles=True)
    assert any("│ 🌟🌟🌟🌟🌟  │ 🌟  │" == line for line in odd_plain)
    assert "\x1b[44m🌟🌟🌟🌟🌟 \x1b[0m" in odd_styled
    assert "\x1b[44m🌟 \x1b[0m" in odd_styled

    panel_console = _make_console(width=16)
    panel_console.print(
        Panel(Rule("中文", characters="🌟", align="left", style="on blue"), width=16),
        justify=col_justify,
    )
    panel_plain = panel_console.export_text(clear=False, styles=False).splitlines()
    panel_styled = panel_console.export_text(styles=True)
    assert panel_plain[1] == "│ 中文 🌟🌟🌟  │"
    assert "\x1b[44m🌟🌟🌟 \x1b[0m" in panel_styled


_OSC8_RE = re.compile(r"\x1b\]8;id=([^;]*);([^\x1b]*)\x1b\\")


def _linked_segments(segments: list[Segment], url: str | None = None) -> list[Segment]:
    return [
        seg
        for seg in segments
        if seg.text
        and seg.style is not None
        and seg.style._link
        and (url is None or seg.style._link == url)
    ]


@pytest.mark.parametrize(
    "style",
    [
        "link https://example.com",
        "bold cyan link https://example.com",
        Style(color="cyan", bold=True, link="https://example.com"),
    ],
)
def test_rule_center_linked_unifies_link_id_and_fresh_across_renders(
    style: str | Style,
) -> None:
    """Center-aligned linked Rule unifies OSC-8 _link_id across both halves and mints fresh IDs per render."""
    url = "https://example.com"
    original_id = style._link_id if isinstance(style, Style) else None
    rule = Rule("中文标题", style=style, align="center")

    console = _make_console(width=24)
    first_segments = list(console.render(rule, console.options))
    second_segments = list(console.render(rule, console.options))

    for segments in (first_segments, second_segments):
        plain_line = "".join(seg.text for seg in segments).rstrip("\n")
        assert plain_line == "─────── 中文标题 ───────"
        assert cell_len(plain_line) == 24

        linked = _linked_segments(segments, url)
        assert len(linked) == 2
        assert linked[0].text == "─────── "
        assert linked[1].text == " ───────"
        assert linked[0].style is not None and linked[1].style is not None
        assert linked[0].style._link_id != ""
        assert linked[0].style._link_id == linked[1].style._link_id

        title_segs = [seg for seg in segments if "中文标题" in seg.text]
        assert len(title_segs) == 1
        assert title_segs[0].style is None or not title_segs[0].style._link

    first_id = _linked_segments(first_segments, url)[0].style
    second_id = _linked_segments(second_segments, url)[0].style
    assert first_id is not None and second_id is not None
    assert first_id._link_id != second_id._link_id
    if isinstance(style, Style):
        assert style._link_id == original_id
        assert first_id._link_id != original_id

    ansi_console = _make_console(width=24)
    ansi_console.print(rule)
    styled = ansi_console.export_text(styles=True)
    matches = _OSC8_RE.findall(styled)
    assert len(matches) == 2
    assert matches[0] == matches[1]
    assert matches[0][1] == url
    assert matches[0][0] != ""


def test_rule_center_linked_theme_styles_and_rule_text_default() -> None:
    """Theme-defined linked rule.line unifies both halves while title keeps theme rule.text style."""
    url = "https://docs.example.com"
    theme = Theme({"rule.line": f"cyan link {url}", "rule.text": "bold yellow"})
    for highlight in (False, True):
        console = Console(
            file=io.StringIO(),
            width=24,
            height=25,
            record=True,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            theme=theme,
            highlight=highlight,
            _environ={},
        )
        segments = list(
            console.render(Rule("中文标题", align="center"), console.options)
        )
        linked = _linked_segments(segments, url)
        assert len(linked) == 2
        assert linked[0].style is not None and linked[1].style is not None
        assert linked[0].style._link_id == linked[1].style._link_id
        assert linked[0].style.color == Style.parse("cyan").color

        title_segs = [seg for seg in segments if seg.text == "中文标题"]
        assert len(title_segs) == 1
        if not highlight:
            assert title_segs[0].style == Style.parse("bold yellow")
            assert not title_segs[0].style._link
        else:
            assert title_segs[0].style is None or not title_segs[0].style._link


@pytest.mark.parametrize(
    "inner_url",
    [
        "https://inner.example.com",
        "https://outer.example.com",
    ],
)
def test_rule_center_linked_keeps_title_inner_link_independent(
    inner_url: str,
) -> None:
    """Title links stay independent from the unified outer rule link, even when URLs match."""
    outer_url = "https://outer.example.com"
    console = _make_console(width=28)

    markup_rule = Rule(
        f"[bold]前[/][link={inner_url}]中文[/link][italic]后[/]",
        style=f"link {outer_url}",
        align="center",
    )
    markup_segs = list(console.render(markup_rule, console.options))
    outer_segs = [
        seg
        for seg in markup_segs
        if seg.text.strip() and set(seg.text.strip()) == {"─"}
    ]
    assert len(outer_segs) == 2
    assert outer_segs[0].style is not None and outer_segs[1].style is not None
    outer_id = outer_segs[0].style._link_id
    assert outer_id != ""
    assert outer_segs[1].style._link_id == outer_id
    assert outer_segs[0].style._link == outer_url
    assert outer_segs[1].style._link == outer_url

    inner_segs = [seg for seg in markup_segs if seg.text == "中文"]
    assert len(inner_segs) == 1
    assert inner_segs[0].style is not None
    assert inner_segs[0].style._link == inner_url
    assert inner_segs[0].style._link_id != ""
    assert inner_segs[0].style._link_id != outer_id

    for plain_piece in ("前", "后"):
        piece_segs = [seg for seg in markup_segs if seg.text == plain_piece]
        assert len(piece_segs) == 1
        assert piece_segs[0].style is not None
        assert not piece_segs[0].style._link

    # Text title carrying a direct Style(link=...) also stays independent
    text_rule = Rule(
        Text("中文", style=Style(link=inner_url)),
        style=Style(link=outer_url),
        align="center",
    )
    text_segs = list(console.render(text_rule, console.options))
    text_outer = [
        seg for seg in text_segs if seg.text.strip() and set(seg.text.strip()) == {"─"}
    ]
    text_inner = [seg for seg in text_segs if seg.text == "中文"]
    assert len(text_outer) == 2 and len(text_inner) == 1
    assert text_outer[0].style is not None and text_outer[1].style is not None
    assert text_inner[0].style is not None
    assert text_outer[0].style._link_id == text_outer[1].style._link_id
    assert text_inner[0].style._link_id != text_outer[0].style._link_id


def test_rule_center_linked_cjk_pairs_zwj_and_zero_width_titles() -> None:
    """Linked center Rule handles inline CJK/pairs/ZWJ emoji, truncation, and zero-width titles."""
    url = "https://example.com"
    console = _make_console(width=30)

    rich_title = (
        "[bold red]系统——[/][link=https://inner]中文👨‍👩‍👧‍👦[/link][italic]……告警[/]"
    )
    segs = list(
        console.render(
            Rule(rich_title, style=f"cyan link {url}", align="center"),
            console.options,
        )
    )
    plain_line = "".join(seg.text for seg in segs).rstrip("\n")
    assert cell_len(plain_line) == 30
    outer_segs = _linked_segments(segs, url)
    assert len(outer_segs) == 2
    assert outer_segs[0].style is not None and outer_segs[1].style is not None
    assert outer_segs[0].style._link_id == outer_segs[1].style._link_id
    inner_segs = _linked_segments(segs, "https://inner")
    assert len(inner_segs) == 1
    assert inner_segs[0].style is not None
    assert inner_segs[0].style._link_id != outer_segs[0].style._link_id

    # Truncated CJK em-dash pair stays intact with unified outer link
    trunc_console = _make_console(width=14)
    trunc_segs = list(
        trunc_console.render(
            Rule("系统监控——东京", style=f"link {url}", align="center"),
            trunc_console.options,
        )
    )
    trunc_plain = "".join(seg.text for seg in trunc_segs).rstrip("\n")
    assert trunc_plain == "─ 系统监控… ──"
    assert cell_len(trunc_plain) == 14
    trunc_linked = _linked_segments(trunc_segs, url)
    assert len(trunc_linked) == 2
    assert trunc_linked[0].style is not None and trunc_linked[1].style is not None
    assert trunc_linked[0].style._link_id == trunc_linked[1].style._link_id

    # Zero-width / empty-markup titles do not break width or link unification
    for empty_title in ("[bold][/bold]", "\u200d"):
        z_console = _make_console(width=12)
        z_segs = list(
            z_console.render(
                Rule(empty_title, style=f"link {url}", align="center"),
                z_console.options,
            )
        )
        z_plain = "".join(seg.text for seg in z_segs).rstrip("\n")
        assert cell_len(z_plain) == 12
        z_linked = _linked_segments(z_segs, url)
        assert len(z_linked) == 2
        assert z_linked[0].style is not None and z_linked[1].style is not None
        assert z_linked[0].style._link_id == z_linked[1].style._link_id


@pytest.mark.parametrize("characters", ["🌟", "🇨🇳", "—", "─"])
@pytest.mark.parametrize("justify", ["left", "center", "right", "full"])
def test_rule_center_linked_wide_chars_under_options_justify_and_table(
    characters: str, justify: JustifyMethod
) -> None:
    """Linked center Rule with wide fill chars keeps exact alignment and unified _link_id under justify and Table."""
    url = "https://example.com"
    rule = Rule(
        "中文", characters=characters, style=f"on blue link {url}", align="center"
    )
    console = _make_console(width=12)
    base_opts = dataclasses.replace(console.options, max_width=12, justify=None)
    just_opts = dataclasses.replace(console.options, max_width=12, justify=justify)

    base_segs = list(console.render(rule, base_opts))
    just_segs = list(console.render(rule, just_opts))

    base_plain = "".join(seg.text for seg in base_segs)
    just_plain = "".join(seg.text for seg in just_segs)
    assert just_plain == base_plain
    assert cell_len(just_plain.rstrip("\n")) == 12

    linked = _linked_segments(just_segs, url)
    assert len(linked) == 2
    assert linked[0].style is not None and linked[1].style is not None
    assert linked[0].style._link_id == linked[1].style._link_id

    table = Table()
    table.add_column("Col", width=12, justify=justify)
    table.add_row(rule)
    table_console = _make_console(width=20)
    table_segs = list(table_console.render(table, table_console.options))
    table_linked = _linked_segments(table_segs, url)
    assert len(table_linked) == 2
    assert table_linked[0].style is not None and table_linked[1].style is not None
    assert table_linked[0].style._link_id == table_linked[1].style._link_id

    panel_console = _make_console(width=16)
    panel_segs = list(
        panel_console.render(
            Panel(rule, width=16, style="on black"),
            dataclasses.replace(panel_console.options, justify=justify),
        )
    )
    panel_linked = _linked_segments(panel_segs, url)
    assert len(panel_linked) == 2
    assert panel_linked[0].style is not None and panel_linked[1].style is not None
    assert panel_linked[0].style._link_id == panel_linked[1].style._link_id


def test_rule_center_linked_end_crop_html_ascii_and_fallbacks() -> None:
    """Linked center Rule handles end='', crop=False, export_html, ascii_only, empty/invalid style, and narrow widths."""
    url = "https://example.com"

    # end="" vs end="\n" and crop=False keep end unstyled
    for end in ("", "\n", "\n\n"):
        for crop in (True, False):
            c = _make_console(width=20)
            c.print(
                Rule("中文", style=f"link {url}", align="center", end=end),
                crop=crop,
            )
            plain = c.export_text(clear=False, styles=False)
            styled = c.export_text(styles=True)
            assert plain == f"─────── 中文 ───────{end}"
            matches = _OSC8_RE.findall(styled)
            assert len(matches) == 2
            assert matches[0] == matches[1] == (matches[0][0], url)
            if end:
                assert styled.endswith(f"\x1b]8;;\x1b\\{end}")
            else:
                assert styled.endswith("\x1b]8;;\x1b\\")

    # export_html emits valid anchor tags for both halves without wrapping title
    html_console = _make_console(width=20)
    html_console.print(
        Rule(
            "[link=https://inner.example]中文[/link]",
            style=f"link {url}",
            align="center",
        )
    )
    html = html_console.export_html()
    assert html.count(f'href="{url}"') == 2
    assert html.count('href="https://inner.example"') == 1

    # options.ascii_only falls back to '-' with unified link_id
    ascii_console = _make_console(width=16)
    ascii_opts = dataclasses.replace(
        ascii_console.options, encoding="ascii", max_width=16
    )
    ascii_segs = list(
        ascii_console.render(
            Rule("中文", characters="🌟", style=f"link {url}", align="center"),
            ascii_opts,
        )
    )
    ascii_plain = "".join(seg.text for seg in ascii_segs).rstrip("\n")
    assert ascii_plain == "----- 中文 -----"
    ascii_linked = _linked_segments(ascii_segs, url)
    assert len(ascii_linked) == 2
    assert ascii_linked[0].style is not None and ascii_linked[1].style is not None
    assert ascii_linked[0].style._link_id == ascii_linked[1].style._link_id

    # Style(link="") takes the non-link path with no OSC-8 codes
    empty_link_console = _make_console(width=16)
    empty_link_console.print(Rule("中文", style=Style(link=""), align="center"))
    empty_link_plain = empty_link_console.export_text(clear=False, styles=False)
    empty_link_styled = empty_link_console.export_text(styles=True)
    assert empty_link_plain == "───── 中文 ─────\n"
    assert "\x1b]8;" not in empty_link_styled

    # Invalid style string falls back to Style.null() without raising MissingStyle
    invalid_console = _make_console(width=16)
    invalid_console.print(Rule("中文", style="not_a_style", align="center"))
    invalid_plain = invalid_console.export_text(clear=False, styles=False)
    invalid_styled = invalid_console.export_text(styles=True)
    assert invalid_plain == "───── 中文 ─────\n"
    assert invalid_styled == "───── 中文 ─────\n"

    # Narrow widths: < 4 and 4 fall back to single linked _rule_line; 5 and 6 unify both halves
    for width in (1, 2, 3, 4):
        nw_console = _make_console(width=width)
        nw_segs = list(
            nw_console.render(
                Rule("中文标题", style=f"link {url}", align="center"),
                nw_console.options,
            )
        )
        assert "".join(seg.text for seg in nw_segs) == f"{'─' * width}\n"
        nw_linked = _linked_segments(nw_segs, url)
        assert len(nw_linked) == 1
        assert nw_linked[0].style is not None and nw_linked[0].style._link_id != ""

    for width, expected in ((5, "─ … ─"), (6, "─ … ──")):
        nw_console = _make_console(width=width)
        nw_segs = list(
            nw_console.render(
                Rule("中文标题", style=f"link {url}", align="center"),
                nw_console.options,
            )
        )
        assert "".join(seg.text for seg in nw_segs).rstrip("\n") == expected
        nw_linked = _linked_segments(nw_segs, url)
        assert len(nw_linked) == 2
        assert nw_linked[0].style is not None and nw_linked[1].style is not None
        assert nw_linked[0].style._link_id == nw_linked[1].style._link_id


@pytest.mark.parametrize("align", ["left", "right"])
def test_rule_left_right_linked_stays_single_unified_link(
    align: AlignMethod,
) -> None:
    """Left- and right-aligned linked Rules emit a single unified link segment distinct from title links."""
    outer_url = "https://outer.example.com"
    inner_url = "https://inner.example.com"
    rule = Rule(
        f"[link={inner_url}]中文[/link]",
        style=f"link {outer_url}",
        align=align,
    )
    console = _make_console(width=20)
    first_segs = list(console.render(rule, console.options))
    second_segs = list(console.render(rule, console.options))

    first_outer = _linked_segments(first_segs, outer_url)
    first_inner = _linked_segments(first_segs, inner_url)
    second_outer = _linked_segments(second_segs, outer_url)
    assert len(first_outer) == 1
    assert len(first_inner) == 1
    assert len(second_outer) == 1
    assert first_outer[0].style is not None
    assert first_inner[0].style is not None
    assert second_outer[0].style is not None
    assert first_outer[0].style._link_id != first_inner[0].style._link_id
    assert first_outer[0].style._link_id != second_outer[0].style._link_id
    assert cell_len("".join(seg.text for seg in first_segs).rstrip("\n")) == 20


def test_rule_center_non_link_output_unchanged() -> None:
    """Non-linked center Rule preserves exact segment and ANSI output."""
    console = _make_console(width=20)
    console.print(Rule("中文标题", style="bold cyan", align="center"))
    plain = console.export_text(clear=False, styles=False)
    styled = console.export_text(styles=True)
    assert plain == "───── 中文标题 ─────\n"
    assert styled == "\x1b[1;36m───── \x1b[0m中文标题\x1b[1;36m ─────\x1b[0m\n"
    assert "\x1b]8;" not in styled
