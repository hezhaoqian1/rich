"""Regression tests for markup backslash ReDoS, escaping parity, and wide chars."""

from __future__ import annotations

import io
import time

import pytest

from rich.cells import cell_len
from rich.console import Console
from rich.emoji import EmojiVariant
from rich.markup import RE_TAGS, _parse, _ReSubCallable, escape, render
from rich.table import Table
from rich.text import Span, Text


def test_markup_backslash_redos_linear_time() -> None:
    """Long backslash runs before non-tag brackets run in linear time (no O(N^2) ReDoS)."""
    n = 20_000
    payload = "\\" * n + "[1]"

    start_escape = time.perf_counter()
    escaped = escape(payload)
    elapsed_escape = time.perf_counter() - start_escape

    assert elapsed_escape < 0.5
    assert escaped == payload

    start_parse = time.perf_counter()
    parsed = list(_parse(payload))
    elapsed_parse = time.perf_counter() - start_parse

    assert elapsed_parse < 0.5
    assert parsed == [(0, payload, None)]

    start_render = time.perf_counter()
    rendered = render(payload)
    elapsed_render = time.perf_counter() - start_render

    assert elapsed_render < 0.5
    # render() unescapes a literal "\[" in plain text when "[" does not start a tag
    assert rendered.plain == "\\" * (n - 1) + "[1]"
    assert rendered.spans == []


@pytest.mark.parametrize(
    "payload,expected_escaped,expected_rendered",
    [
        ("\\" * 20_000 + "[a", "\\" * 20_000 + "[a", "\\" * 19_999 + "[a"),
        ("\\" * 20_000 + "[a\nb", "\\" * 20_000 + "[a\nb", "\\" * 19_999 + "[a\nb"),
        ("\\" * 20_000, "\\" * 20_000, "\\" * 20_000),
        ("\\" * 20_001, "\\" * 20_001, "\\" * 20_001),
        ("\\" * 20_000 + "a[1]", "\\" * 20_000 + "a[1]", "\\" * 20_000 + "a[1]"),
    ],
)
def test_markup_backslash_redos_additional_variants(
    payload: str, expected_escaped: str, expected_rendered: str
) -> None:
    """Unclosed tag candidates (single/multiline) and pure backslash runs stay linear time in escape, _parse, and render."""
    start = time.perf_counter()
    escaped = escape(payload)
    parsed = list(_parse(payload))
    rendered = render(payload)
    rendered_escaped = render(escaped)
    elapsed = time.perf_counter() - start

    assert elapsed < 0.5
    assert escaped == expected_escaped
    assert parsed == [(0, payload, None)]
    assert rendered.plain == expected_rendered
    assert rendered.spans == []
    assert rendered_escaped.plain == expected_rendered
    assert rendered_escaped.spans == []


def test_escape_single_trailing_backslash_closes_tags_cleanly() -> None:
    """Single trailing backslash rule (issue #2987): only a lone trailing '\\' is doubled so following tags close cleanly."""
    raw = "中文\\"
    escaped = escape(raw)
    assert escaped == "中文\\\\"
    # Standalone render does not halve backslashes unless immediately before a tag
    assert render(escaped).plain == "中文\\\\"
    assert render(escaped).spans == []

    rendered = render(f"[red]{escaped}[/red]")
    assert "[/red]" not in rendered.plain
    assert rendered.plain == raw
    assert rendered.spans == [Span(0, 3, "red")]

    with_suffix = render(f"[red]{escaped}[/red]后续")
    assert "[/red]" not in with_suffix.plain
    assert with_suffix.plain == "中文\\后续"
    assert with_suffix.spans == [Span(0, 3, "red")]

    implicit_close = render(f"[red]{escaped}[/]后续")
    assert "[/]" not in implicit_close.plain
    assert implicit_close.plain == "中文\\后续"
    assert implicit_close.spans == [Span(0, 3, "red")]

    before_open = render(f"{escaped}[bold]后续[/bold]")
    assert "[bold]" not in before_open.plain
    assert before_open.plain == "中文\\后续"
    assert before_open.spans == [Span(3, 5, "bold")]

    # Text.markup invokes escape() before emitting span tags; single trailing '\\' round-trips cleanly
    text = Text("中文\\后续")
    text.stylize("bold", 3, 5)
    round_tripped = Text.from_markup(text.markup)
    assert round_tripped.plain == "中文\\后续"
    assert round_tripped.spans == [Span(3, 5, "bold")]


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 7])
def test_escape_trailing_backslash_standalone_round_trip_parity(k: int) -> None:
    r"""Trailing backslash parity matches upstream Rich's single-trailing-'\' rule.

    Because render() only halves backslashes immediately before a tag (locked by
    tests/test_markup.py:test_escape_escape), only a single trailing backslash
    (endswith("\\") and not endswith("\\\\")) is doubled. Any trailing run of
    length >= 2 is left untouched so standalone render(escape(s)).plain == s holds
    for all k >= 2 (both even and odd), across both the no-'[' fast path and the
    full _parse()/render() loop.
    """
    for prefix, expected_prefix in (
        ("", ""),
        ("a", "a"),
        ("C:", "C:"),
        ("中文", "中文"),
        ("[1]", "[1]"),
        ("[bold]中文", r"\[bold]中文"),
    ):
        raw = prefix + "\\" * k
        escaped = escape(raw)
        standalone = render(escaped)
        assert standalone.spans == []
        if k == 1:
            assert escaped == expected_prefix + "\\\\"
            assert standalone.plain == prefix + "\\\\"
            wrapped = render(f"[red]{escaped}[/red]")
            assert wrapped.plain == raw
            assert wrapped.spans == [Span(0, len(raw), "red")]
        else:
            assert escaped == expected_prefix + "\\" * k
            assert standalone.plain == raw


@pytest.mark.parametrize("k", [2, 4, 6])
def test_escape_even_trailing_backslashes_not_doubled(k: int) -> None:
    """Even trailing backslash runs stay un-doubled while still closing following tags cleanly."""
    raw = "C:" + "\\" * k
    escaped = escape(raw)
    assert escaped == raw
    assert render(escaped).plain == raw

    wrapped = render(f"[red]{escaped}[/red]after")
    assert "[/red]" not in wrapped.plain
    assert wrapped.plain == "C:" + "\\" * (k // 2) + "after"
    assert wrapped.spans == [Span(0, 2 + k // 2, "red")]


def test_escape_pure_backslashes_empty_and_tag_with_trailing_backslashes() -> None:
    """Empty strings, pure backslash runs, Windows paths, and tags with trailing backslashes follow the single-trailing-'\\' rule."""
    assert escape("") == ""
    assert escape("C:\\") == "C:\\\\"
    assert escape("C:\\\\") == "C:\\\\"
    assert escape("C:\\\\\\") == "C:\\\\\\"
    assert escape("C:\\\\\\\\\\") == "C:\\\\\\\\\\"

    assert escape("\\") == "\\\\"
    for k in (2, 3, 4, 5, 6, 7):
        pure = "\\" * k
        assert escape(pure) == pure
        assert render(escape(pure)).plain == pure

    # Single trailing backslash after an escaped tag is doubled so wrapped closing tags still work
    mixed_single = "[bold]中文\\"
    escaped_single = escape(mixed_single)
    assert escaped_single == r"\[bold]中文\\"
    wrapped_single = render(f"[red]{escaped_single}[/red]x")
    assert wrapped_single.plain == "[bold]中文\\x"
    assert wrapped_single.spans == [Span(0, 9, "red")]

    # Odd trailing runs >= 3 after an escaped tag stay untouched and round-trip cleanly standalone
    mixed_odd = "[bold]中文" + "\\" * 3
    escaped_odd = escape(mixed_odd)
    assert escaped_odd == r"\[bold]中文" + "\\" * 3
    standalone_odd = render(escaped_odd)
    assert standalone_odd.plain == mixed_odd
    assert standalone_odd.spans == []


def test_escape_custom_escape_callable_preserves_trailing_rule() -> None:
    """Passing a custom _escape callable preserves the public signature and applies the single-trailing-'\\' rule."""
    seen: list[str] = []

    def custom_sub(repl: _ReSubCallable, string: str) -> str:
        seen.append(string)
        return string

    assert escape("", _escape=custom_sub) == ""
    assert escape("\\", _escape=custom_sub) == "\\\\"
    assert escape("x\\", _escape=custom_sub) == "x\\\\"
    assert escape("x" + "\\" * 2, _escape=custom_sub) == "x" + "\\" * 2
    assert escape("x" + "\\" * 3, _escape=custom_sub) == "x" + "\\" * 3
    assert seen == ["", "\\", "x\\", "x\\\\", "x\\\\\\"]


@pytest.mark.parametrize(
    "raw,expected_escaped",
    [
        (r"[bold]", r"\[bold]"),
        (r"\[bold]", r"\\\[bold]"),
        (r"\\[bold]", r"\\\\\[bold]"),
        (r"\\\[bold]", r"\\\\\\\[bold]"),
        ("中文[bold]测试[/bold]", r"中文\[bold]测试\[/bold]"),
        ("中文\\[bold]测试\\[/bold]", r"中文\\\[bold]测试\\\[/bold]"),
        (
            "🚀[#ff00ff]彩色[/#ff00ff]和[@click]事件[/@click]",
            r"🚀\[#ff00ff]彩色\[/#ff00ff]和\[@click]事件\[/@click]",
        ),
    ],
)
def test_escape_tag_parity_round_trip(raw: str, expected_escaped: str) -> None:
    """Escaped tags with arbitrary leading backslashes and wide characters round-trip through render()."""
    escaped = escape(raw)
    assert escaped == expected_escaped

    standalone = render(escaped)
    assert standalone.plain == raw
    assert standalone.spans == []

    wrapped = render(f"[cyan]{escaped}[/cyan]")
    assert wrapped.plain == raw
    assert wrapped.spans == [Span(0, len(raw), "cyan")]


def test_re_tags_preserves_capture_groups_and_adjacent_tags() -> None:
    """Negative lookbehind preserves RE_TAGS's 3 capture groups and adjacent tag matching."""
    match = RE_TAGS.match(r"\\\[bold]")
    assert match is not None
    assert match.groups() == (r"\\\[bold]", "\\\\\\", "bold")

    markup = r"[red]中\\[/red][blue]文\\\[green][/blue]"
    matches = [m.groups() for m in RE_TAGS.finditer(markup)]
    assert matches == [
        ("[red]", "", "red"),
        (r"\\[/red]", r"\\", "/red"),
        ("[blue]", "", "blue"),
        (r"\\\[green]", "\\\\\\", "green"),
        ("[/blue]", "", "/blue"),
    ]

    rendered = render(markup)
    assert rendered.plain == r"中\文\[green]"
    assert rendered.spans == [Span(0, 2, "red"), Span(2, 11, "blue")]

    # A tag whose inner content ends with "\" still ends with "]", so adjacent escaped tags match cleanly
    backslash_inside = r"[bold\]\[italic]"
    assert [m.groups() for m in RE_TAGS.finditer(backslash_inside)] == [
        (r"[bold\]", "", "bold\\"),
        (r"\[italic]", "\\", "italic"),
    ]
    assert escape(backslash_inside) == r"\[bold\]\\\[italic]"
    assert render(escape(backslash_inside)).plain == backslash_inside


@pytest.mark.parametrize(
    ("variant", "expected_emoji", "expected_cell_width"),
    [
        ("emoji", "\u2139\ufe0f", 2),
        ("text", "\u2139\ufe0e", 1),
        (None, "\u2139", 1),
    ],
)
def test_render_preserves_emoji_variant_with_brackets(
    variant: EmojiVariant | None,
    expected_emoji: str,
    expected_cell_width: int,
) -> None:
    """render() applies emoji_variant identically when '[' is present (styled, literal, or escaped)."""
    fast_path = render(":information: 服务正常", emoji_variant=variant)
    styled = render("[bold yellow]:information: 服务告警[/]", emoji_variant=variant)
    literal_bracket = render("节点[1]: :information: 同步中", emoji_variant=variant)
    escaped_bracket = render(r"\[bold]:information: 中文", emoji_variant=variant)

    assert fast_path.plain == f"{expected_emoji} 服务正常"
    assert styled.plain == f"{expected_emoji} 服务告警"
    assert styled.spans == [Span(0, len(styled.plain), "bold yellow")]
    assert literal_bracket.plain == f"节点[1]: {expected_emoji} 同步中"
    assert literal_bracket.spans == []
    assert escaped_bracket.plain == f"[bold]{expected_emoji} 中文"
    assert escaped_bracket.spans == []

    fast_emoji = fast_path.plain.split(" ")[0]
    assert styled.plain.split(" ")[0] == fast_emoji
    assert literal_bracket.plain.split(" ")[1] == fast_emoji
    assert cell_len(fast_emoji) == expected_cell_width


def test_render_explicit_emoji_variant_suffix_overrides_default_with_brackets() -> None:
    """Explicit -text / -emoji suffix still overrides default emoji_variant when '[' is present."""
    assert (
        render("[bold]:information-text: 中文[/]", emoji_variant="emoji").plain
        == "\u2139\ufe0e 中文"
    )
    assert (
        render("[bold]:information-emoji: 中文[/]", emoji_variant="text").plain
        == "\u2139\ufe0f 中文"
    )
    assert (
        render("节点[1]: :information-text:", emoji_variant="emoji").plain
        == "节点[1]: \u2139\ufe0e"
    )


def test_render_emoji_false_leaves_codes_literal_with_emoji_variant() -> None:
    """emoji=False leaves :information: literal even when emoji_variant='emoji'."""
    fast = render(":information: 服务正常", emoji=False, emoji_variant="emoji")
    styled = render(
        "[bold yellow]:information: 服务告警[/]",
        emoji=False,
        emoji_variant="emoji",
    )
    literal_bracket = render(
        "节点[1]: :information: 同步中", emoji=False, emoji_variant="emoji"
    )
    from_markup = Text.from_markup(
        "[green]:warning: 中文[/]", emoji=False, emoji_variant="emoji"
    )

    assert fast.plain == ":information: 服务正常"
    assert styled.plain == ":information: 服务告警"
    assert styled.spans == [Span(0, len(":information: 服务告警"), "bold yellow")]
    assert literal_bracket.plain == "节点[1]: :information: 同步中"
    assert literal_bracket.spans == []
    assert from_markup.plain == ":warning: 中文"
    assert from_markup.spans == [Span(0, len(":warning: 中文"), "green")]


def test_text_from_markup_preserves_emoji_variant() -> None:
    """Text.from_markup() forwards emoji_variant to styled markup identically to plain text."""
    as_emoji = Text.from_markup("[green]:warning: 中文[/]", emoji_variant="emoji")
    as_text = Text.from_markup("[green]:warning: 中文[/]", emoji_variant="text")
    as_default = Text.from_markup("[green]:warning: 中文[/]")

    plain_emoji = Text.from_markup(":warning: 中文", emoji_variant="emoji")
    plain_text = Text.from_markup(":warning: 中文", emoji_variant="text")

    assert as_emoji.plain == "\u26a0\ufe0f 中文"
    assert as_text.plain == "\u26a0\ufe0e 中文"
    assert as_default.plain == "\u26a0 中文"
    assert as_emoji.plain == plain_emoji.plain
    assert as_text.plain == plain_text.plain
    assert cell_len(as_emoji.plain.split(" ")[0]) == 2
    assert cell_len(as_text.plain.split(" ")[0]) == 1
    assert as_emoji.spans == [Span(0, len(as_emoji.plain), "green")]
    assert as_text.spans == [Span(0, len(as_text.plain), "green")]


def test_table_console_emoji_variant_aligns_chinese_rows() -> None:
    """Table on Console(width=40, emoji_variant='emoji') renders 2-cell emoji and aligns Chinese columns."""
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=40,
        force_terminal=False,
        legacy_windows=False,
        color_system=None,
        emoji_variant="emoji",
        _environ={},
    )
    table = Table("状态", "说明")
    table.add_row(":information: 服务正常", "中文说明")
    table.add_row("[bold yellow]:information: 服务告警[/]", "中文说明")
    table.add_row("节点[1]: :information: 同步中", "中文说明")

    console.print(table)
    lines = buf.getvalue().splitlines()
    assert lines

    # Exact rectangular borders within console width
    line_widths = {cell_len(line) for line in lines}
    assert len(line_widths) == 1
    assert next(iter(line_widths)) <= 40

    data_rows = [line for line in lines if "中文说明" in line]
    assert len(data_rows) == 3

    # Every row must render the 2-cell emoji-presentation U+2139 U+FE0F, never bare U+2139
    assert cell_len("\u2139\ufe0f") == 2
    for row in data_rows:
        assert "\u2139\ufe0f" in row
        assert "\u2139" not in row.replace("\u2139\ufe0f", "")

    # Chinese text in column 1 (plain vs styled) starts at the exact same display column
    col_row0 = cell_len(data_rows[0][: data_rows[0].index("服务正常")])
    col_row1 = cell_len(data_rows[1][: data_rows[1].index("服务告警")])
    assert col_row0 == col_row1

    # Row 2's literal-bracket prefix followed by 2-cell emoji + space aligns "同步中" accurately
    emoji_col_row2 = cell_len(data_rows[2][: data_rows[2].index("\u2139\ufe0f")])
    sync_col_row2 = cell_len(data_rows[2][: data_rows[2].index("同步中")])
    assert sync_col_row2 == emoji_col_row2 + 3

    # Chinese text in column 2 and all vertical borders align at the exact same display columns across all 3 rows
    col2_starts = {cell_len(row[: row.index("中文说明")]) for row in data_rows}
    assert len(col2_starts) == 1

    border_positions = [
        [cell_len(row[:idx]) for idx, ch in enumerate(row) if ch == "│"]
        for row in data_rows
    ]
    assert border_positions[0] == border_positions[1] == border_positions[2]
    assert len(border_positions[0]) == 3
