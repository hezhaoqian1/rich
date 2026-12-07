"""Regression tests for markup backslash ReDoS, escaping parity, and wide chars."""

from __future__ import annotations

from ast import literal_eval
import io
from operator import attrgetter
import re
import time

import pytest

import rich.markup as markup_module
from rich._emoji_replace import _emoji_replace
from rich.cells import cell_len
from rich.console import Console
from rich.emoji import EmojiVariant
from rich.errors import MarkupError
from rich.markup import RE_HANDLER, RE_TAGS, Tag, _parse, _ReSubCallable, escape, render
from rich.style import Style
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
    # render() preserves a literal "\[" in plain text when "[" does not start a tag
    assert rendered.plain == payload
    assert rendered.spans == []


@pytest.mark.parametrize(
    "payload,expected_escaped,expected_rendered",
    [
        ("\\" * 20_000 + "[a", "\\" * 20_000 + "[a", "\\" * 20_000 + "[a"),
        ("\\" * 20_000 + "[a\nb", "\\" * 20_000 + "[a\nb", "\\" * 20_000 + "[a\nb"),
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


def _reference_render(
    markup: str,
    style: str | Style = "",
    emoji: bool = True,
    emoji_variant: EmojiVariant | None = None,
) -> Text:
    """Reference _parse()-based render implementation for differential parity tests."""
    if "[" not in markup:
        return Text(
            _emoji_replace(markup, default_variant=emoji_variant) if emoji else markup,
            style=style,
        )
    text = Text(style=style)
    append = text.append
    normalize = Style.normalize
    style_stack: list[tuple[int, Tag]] = []
    spans: list[Span] = []

    def pop_style(style_name: str) -> tuple[int, Tag]:
        for index, (_, tag) in enumerate(reversed(style_stack), 1):
            if tag.name == style_name:
                return style_stack.pop(-index)
        raise KeyError(style_name)

    for position, plain_text, tag in _parse(markup):
        if plain_text is not None:
            append(
                _emoji_replace(plain_text, default_variant=emoji_variant)
                if emoji
                else plain_text
            )
        elif tag is not None:
            if tag.name.startswith("/"):
                style_name = tag.name[1:].strip()
                if style_name:
                    style_name = normalize(style_name)
                    try:
                        start, open_tag = pop_style(style_name)
                    except KeyError:
                        raise MarkupError(
                            f"closing tag '{tag.markup}' at position {position} doesn't match any open tag"
                        ) from None
                else:
                    try:
                        start, open_tag = style_stack.pop()
                    except IndexError:
                        raise MarkupError(
                            f"closing tag '[/]' at position {position} has nothing to close"
                        ) from None

                if open_tag.name.startswith("@"):
                    meta_params: object
                    if open_tag.parameters:
                        handler_name = ""
                        parameters = open_tag.parameters.strip()
                        handler_match = RE_HANDLER.match(parameters)
                        if handler_match is not None:
                            handler_name, match_parameters = handler_match.groups()
                            parameters = (
                                "()" if match_parameters is None else match_parameters
                            )
                        try:
                            meta_params = literal_eval(parameters)
                        except SyntaxError as error:
                            raise MarkupError(
                                f"error parsing {parameters!r} in {open_tag.parameters!r}; {error.msg}"
                            )
                        except Exception as error:
                            raise MarkupError(
                                f"error parsing {open_tag.parameters!r}; {error}"
                            ) from None
                        if handler_name:
                            meta_params = (
                                handler_name,
                                (
                                    meta_params
                                    if isinstance(meta_params, tuple)
                                    else (meta_params,)
                                ),
                            )
                    else:
                        meta_params = ()
                    spans.append(
                        Span(start, len(text), Style(meta={open_tag.name: meta_params}))
                    )
                else:
                    spans.append(Span(start, len(text), str(open_tag)))
            else:
                style_stack.append(
                    (len(text), Tag(normalize(tag.name), tag.parameters))
                )

    text_length = len(text)
    while style_stack:
        start, tag = style_stack.pop()
        unclosed_style = str(tag)
        if unclosed_style:
            spans.append(Span(start, text_length, unclosed_style))

    text.spans = sorted(spans[::-1], key=attrgetter("start"))
    return text


def test_render_inlines_tag_scan_without_calling_parse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """render() uses an inline RE_TAGS.finditer loop while keeping _parse() intact."""
    # _parse() remains publicly intact and functional
    assert list(_parse("[bold]hi[/bold]")) == [
        (0, None, Tag("bold", None)),
        (8, "hi", None),
        (8, None, Tag("/bold", None)),
    ]

    def fail_parse(_markup: str) -> list[tuple[int, str | None, Tag | None]]:
        raise AssertionError("render() should not invoke _parse()")

    monkeypatch.setattr(markup_module, "_parse", fail_parse)
    rendered = render("[bold]16:00:05[/] [green]INFO[/] 节点[cyan](東京 🚀)[/]")
    assert rendered.plain == "16:00:05 INFO 节点(東京 🚀)"
    assert rendered.spans == [
        Span(0, 8, "bold"),
        Span(9, 13, "green"),
        Span(16, 22, "cyan"),
    ]


def test_render_unclosed_tag_preserves_base_style() -> None:
    """Trap #1: unclosed tags must not shadow or clobber render()'s base style parameter."""
    with_str_style = render("[bold]hello", style="red")
    assert with_str_style.style == "red"
    assert with_str_style.plain == "hello"
    assert len(with_str_style) == 5
    assert with_str_style.spans == [Span(0, 5, "bold")]

    base_style = Style(color="red", italic=True)
    with_obj_style = render("[bold]hello", style=base_style)
    assert with_obj_style.style == base_style
    assert with_obj_style.plain == "hello"
    assert with_obj_style.spans == [Span(0, 5, "bold")]

    multi_unclosed = render("[red][bold]hello", style="green")
    assert multi_unclosed.style == "green"
    assert multi_unclosed.spans == [Span(0, 5, "red"), Span(0, 5, "bold")]

    unclosed_meta = render("[@click=close]hello", style="red")
    assert unclosed_meta.style == "red"
    assert unclosed_meta.spans == [Span(0, 5, "@click close")]


def test_render_escaped_tags_emoji_control_codes_and_backslashes() -> None:
    """Traps #2, #3, #4: escaped tags run emoji + control stripping while preserving backslash parity."""
    # Escaped tags containing emoji codes
    smile = render(r"\[a:smile:]")
    assert smile.plain == "[a\U0001f604]"
    assert smile.spans == []

    warn_emoji = render(r"\[a:warning-emoji:]")
    assert warn_emoji.plain == "[a\u26a0\ufe0f]"
    assert warn_emoji.spans == []

    warn_variant = render(r"\[a:warning:]", emoji_variant="emoji")
    assert warn_variant.plain == "[a\u26a0\ufe0f]"
    assert render(r"\[a:warning:]", emoji=False).plain == "[a:warning:]"

    # Control codes stripped in plain and escaped chunks, while \t and \n are preserved
    escaped_ctrl = render("\\[a\rb]")
    assert escaped_ctrl.plain == "[ab]"
    assert len(escaped_ctrl) == 4
    assert escaped_ctrl.spans == []

    all_stripped_ctrl = render("\\[a\x07\x08\x0b\x0c\rb]")
    assert all_stripped_ctrl.plain == "[ab]"

    styled_ctrl = render("[bold]a\rb[/bold]")
    assert styled_ctrl.plain == "ab"
    assert len(styled_ctrl) == 2
    assert styled_ctrl.spans == [Span(0, 2, "bold")]

    only_ctrl = render("[bold]\r[/bold]")
    assert only_ctrl.plain == ""
    assert len(only_ctrl) == 0
    assert only_ctrl.spans == [Span(0, 0, "bold")]

    kept_ws = render("[bold]a\tb\nc[/bold]")
    assert kept_ws.plain == "a\tb\nc"
    assert len(kept_ws) == 5
    assert kept_ws.spans == [Span(0, 5, "bold")]

    # Triple backslashes keep "\" separate from escaped tag so "\[" is not collapsed
    triple = render(r"\\\[bold]")
    assert triple.plain == r"\[bold]"
    assert triple.spans == []

    triple_emoji = render(r"\\\[a:smile:]")
    assert triple_emoji.plain == "\\[a\U0001f604]"
    assert triple_emoji.spans == []

    triple_ctrl = render("\\\\\\[a\rb]")
    assert triple_ctrl.plain == r"\[ab]"
    assert triple_ctrl.spans == []


@pytest.mark.parametrize(
    ("markup", "expected_message"),
    [
        ("a\r[/]", "closing tag '[/]' at position 2 has nothing to close"),
        ("a\x07[/]", "closing tag '[/]' at position 2 has nothing to close"),
        (r"\\[/]", "closing tag '[/]' at position 2 has nothing to close"),
        (
            r"foo\\[/bar]",
            "closing tag '[/bar]' at position 5 doesn't match any open tag",
        ),
        (
            "[/bar=baz]",
            "closing tag '[/bar=baz]' at position 0 doesn't match any open tag",
        ),
        (
            "[bold]x[/bar=]",
            "closing tag '[/bar=]' at position 7 doesn't match any open tag",
        ),
        ("a\r[/ ]", "closing tag '[/]' at position 2 has nothing to close"),
        ("a\r[/=foo]", "closing tag '[/]' at position 2 has nothing to close"),
    ],
)
def test_render_markup_error_exact_messages_and_positions(
    markup: str, expected_message: str
) -> None:
    """Traps #2, #3, #5: exact MarkupError messages and raw source positions."""
    with pytest.raises(MarkupError) as exc_info:
        render(markup)
    assert str(exc_info.value) == expected_message


def test_render_meta_handler_error_chaining_parity() -> None:
    """SyntaxError in @ meta parameters preserves context; other exceptions suppress context."""
    with pytest.raises(MarkupError) as syntax_exc:
        render("[@click='view.toggle]foo[/]")
    assert isinstance(syntax_exc.value.__context__, SyntaxError)
    assert syntax_exc.value.__suppress_context__ is False
    assert 'in "\'view.toggle"' in str(syntax_exc.value)

    with pytest.raises(MarkupError) as value_exc:
        render("[@click=sdfwer(sfs)]foo[/]")
    assert value_exc.value.__suppress_context__ is True
    assert str(value_exc.value).startswith("error parsing 'sdfwer(sfs)'; ")


def test_render_implicit_closes_with_whitespace_and_params() -> None:
    """Trap #5: closing tags with empty name after '/' (e.g. '[/ ]', '[/=foo]') perform implicit close."""
    space_close = render("[bold]hi[/ ]")
    assert space_close.plain == "hi"
    assert space_close.spans == [Span(0, 2, "bold")]

    param_close = render("[bold]hi[/=foo]")
    assert param_close.plain == "hi"
    assert param_close.spans == [Span(0, 2, "bold")]

    nested = render("[green]a[bold]b[/ ]c[/=x]")
    assert nested.plain == "abc"
    assert nested.spans == [Span(0, 3, "green"), Span(1, 2, "bold")]


def test_render_empty_equals_parameters() -> None:
    """Trap #6: empty '=' parameters distinguish '' from None."""
    closed_link = render("[link=]foo[/link]")
    assert closed_link.plain == "foo"
    assert closed_link.spans == [Span(0, 3, "link ")]

    unclosed_link = render("[link=]foo", style="cyan")
    assert unclosed_link.style == "cyan"
    assert unclosed_link.plain == "foo"
    assert unclosed_link.spans == [Span(0, 3, "link ")]

    meta_empty = render("[@click=]foo[/]")
    assert meta_empty.plain == "foo"
    assert len(meta_empty.spans) == 1
    assert isinstance(meta_empty.spans[0].style, Style)
    assert meta_empty.spans[0].style.meta == {"@click": ()}

    meta_spaces = render("[@click=   ]foo[/]")
    assert meta_spaces.plain == "foo"
    assert len(meta_spaces.spans) == 1
    assert isinstance(meta_spaces.spans[0].style, Style)
    assert meta_spaces.spans[0].style.meta == {"@click": ()}


def test_render_span_ordering_zero_length_nested_adjacent_and_unclosed() -> None:
    """Trap #7: zero-length, nested, adjacent, overlapping, and unclosed span ordering."""
    zero_len = render("[red][/red][blue]B[/blue]")
    assert zero_len.plain == "B"
    assert zero_len.spans == [Span(0, 1, "blue"), Span(0, 0, "red")]

    unclosed_nested = render("[red][blue]AB")
    assert unclosed_nested.plain == "AB"
    assert unclosed_nested.spans == [Span(0, 2, "red"), Span(0, 2, "blue")]

    nested_adj = render("[red][blue]A[/blue][green]B[/green][/red]")
    assert nested_adj.plain == "AB"
    assert nested_adj.spans == [
        Span(0, 2, "red"),
        Span(0, 1, "blue"),
        Span(1, 2, "green"),
    ]

    overlapping = render("[red]a[bold]b[/red]c[/bold]")
    assert overlapping.plain == "abc"
    assert overlapping.spans == [Span(0, 2, "red"), Span(1, 3, "bold")]

    lifo = render("[red]a[red]b[/red]c[/red]")
    assert lifo.plain == "abc"
    assert lifo.spans == [Span(0, 3, "red"), Span(1, 2, "red")]


def test_render_chinese_emoji_markup_log() -> None:
    """Chinese + emoji + markup log line renders exact text, spans, and emoji variants."""
    line = (
        "[bold]16:00:05[/] [green]INFO[/] "
        "节点[cyan](東京 🚀)[/]: 状态:正常:white_check_mark:"
    )
    rendered = render(line)
    assert rendered.plain == "16:00:05 INFO 节点(東京 🚀): 状态:正常\u2705"
    assert len(rendered) == len(rendered.plain)
    assert rendered.spans == [
        Span(0, 8, "bold"),
        Span(9, 13, "green"),
        Span(16, 22, "cyan"),
    ]

    no_emoji = render(line, emoji=False)
    assert no_emoji.plain == "16:00:05 INFO 节点(東京 🚀): 状态:正常:white_check_mark:"
    assert no_emoji.spans == rendered.spans


def test_render_differential_parity_against_reference_parse() -> None:
    """Differential parity check of render() against _parse()-based reference across tricky cases."""
    cases = [
        "",
        "plain ascii",
        "plain:smile:no-brackets",
        "single:colon no-brackets",
        "a\rb\x07c\td\ne",
        "[bold]hello",
        "[red][blue]AB",
        "[red][/red][blue]B[/blue]",
        "[bold]a\rb[/bold]",
        "[bold]\r[/bold]",
        "[bold]a\tb\nc[/bold]",
        r"\[a:smile:]",
        r"\[a:warning-emoji:]",
        r"\[a:warning:]",
        "\\[a\rb]",
        r"\\\[bold]",
        r"\\\[a:smile:]",
        "\\\\\\[a\rb]",
        r"\\[bold]FOO",
        r"\\[bold]some text[/]",
        r"\\\[bold]some text\[/]",
        r"prefix \[1] and \[not a tag] suffix",
        "[bold]hi[/ ]",
        "[bold]hi[/=foo]",
        "[link=]foo[/link]",
        "[link=]foo",
        "[link=https://example.com?a=1&b=2]click[/link]",
        "[@click]Hello[/@click] [@click='view.toggle', 'left']World[/]",
        "[@click=]foo[/]",
        "[@click=close]bar[/]",
        "[@click=close('dialog', 3)]bar[/]",
        "[@click=(1, 2, 3)]bar[/]",
        "[@click=close]unclosed",
        ":foo[bold]bar:",
        "[bold]16:00:05[/] [green]INFO[/] 节点[cyan](東京 🚀)[/]: 状态:正常:white_check_mark:",
        r"[red]中\\[/red][blue]文\\\[green][/blue]",
        "[bold]X[italic]Y[/bold]Z[/italic]",
        "[red]a[red]b[/red]c[/red]",
        "节点[1]: :information: 同步中",
        "a\r[/]",
        r"\\[/]",
        r"foo\\[/bar]",
        "[/bar=baz]",
        "[@click='view.toggle]foo[/]",
        "[@click=sdfwer(sfs)]foo[/]",
        "[",
        "[[",
        "[[bold]hi[/bold]",
        "[a[bold]hi[/bold]",
        "[dim white][url=[/]",
        "[]",
        "[1]",
        "[True]",
        "[unclosed",
        "[a\nb]hi[/a\nb]",
        "[é]hi",
        "[:smile:]",
        "foo:bar[1]:smile:",
        ":foo[1]bar:smile:",
        "a\\b[bold]hi[/bold]",
        "[bold][/bold]",
        "[red]a[/red][blue]b[/blue]",
        "[red]a[blue]b[/blue]c[/red]",
        "[red][blue]ab[/blue][/red]",
        "[bold]a[/bold]\r",
        "foo[/bar]",
        "[a]bc[/d]",
        "[[/d]",
        "a\r[/=foo]",
        "a\r[/ ]",
        "[bold]x[/bar=]",
        "[bold]16:00:05[/] [green]16:100:05[/] 中文 :white_check_mark:",
        "[link https://zh.wikipedia.org/wiki/中文?oldid=123]中文维基[/link https://zh.wikipedia.org/wiki/中文?oldid=123]",
        "[bold link https://example.com/search?q=中文&lang=zh]搜索🚀[/]",
        r"\[tag][link https://a?x=1]中文[/link https://a?x=1]",
        "[link https://a?x=2]hi[/link https://a?x=1]",
        r"\[tag][link https://a?x=2]hi[/link https://a?x=1]",
        "[bold link=https://a?x=1]hi[/bold link]",
        "[link = https://example.com]Click[/link]",
        "[link = https://example.com]Click[/]",
        "[link =https://example.com]Click[/link]",
        "[link =https://example.com]Click[/]",
        "[bold link = https://example.com?a=1]Click[/bold link]",
        "[link =]hi[/link]",
        r"\[tag][link = https://example.com]Click[/link]",
        r"\[tag][bold link = https://example.com?a=1]Click[/bold link]",
    ]
    configs: list[tuple[str | Style, bool, EmojiVariant | None]] = [
        ("", True, None),
        ("red", True, "emoji"),
        (Style(color="green", bold=True), True, "text"),
        ("blue", False, "emoji"),
    ]
    for markup in cases:
        for base_style, emoji_flag, variant in configs:
            ref_error: MarkupError | None = None
            ref_result: Text | None = None
            try:
                ref_result = _reference_render(
                    markup, style=base_style, emoji=emoji_flag, emoji_variant=variant
                )
            except MarkupError as err:
                ref_error = err

            if ref_error is not None:
                with pytest.raises(MarkupError) as actual_exc:
                    render(
                        markup,
                        style=base_style,
                        emoji=emoji_flag,
                        emoji_variant=variant,
                    )
                assert re.sub(
                    r"0x[0-9a-fA-F]+", "0xADDR", str(actual_exc.value)
                ) == re.sub(r"0x[0-9a-fA-F]+", "0xADDR", str(ref_error))
                assert (
                    actual_exc.value.__suppress_context__
                    is ref_error.__suppress_context__
                )
                if not ref_error.__suppress_context__:
                    assert type(actual_exc.value.__context__) is type(
                        ref_error.__context__
                    )
            else:
                assert ref_result is not None
                actual = render(
                    markup, style=base_style, emoji=emoji_flag, emoji_variant=variant
                )
                assert actual.plain == ref_result.plain
                assert len(actual) == len(ref_result)
                assert actual.spans == ref_result.spans
                assert actual.style == ref_result.style
                assert actual._text == ref_result._text
                assert actual.justify is ref_result.justify
                assert actual.overflow is ref_result.overflow
                assert actual.no_wrap is ref_result.no_wrap
                assert actual.end == ref_result.end
                assert actual.tab_size is ref_result.tab_size


def test_render_backslash_free_fast_path_skips_re_tags_and_preserves_escape_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backslash-free markup uses split('[') without RE_TAGS.finditer; '\\[' still uses RE_TAGS."""

    class _FailRegex:
        def finditer(self, _text: str) -> list[re.Match[str]]:
            raise AssertionError(
                "RE_TAGS.finditer should not run on backslash-free markup"
            )

    monkeypatch.setattr(markup_module, "RE_TAGS", _FailRegex())

    # Backslash-free cases (including backslash NOT preceding '[')
    backslash_not_before_bracket = render("a\\b[bold]hi[/bold]")
    assert backslash_not_before_bracket.plain == "a\\bhi"
    assert backslash_not_before_bracket.spans == [Span(3, 5, "bold")]

    increasing = render("[red]a[/red][blue]b[/blue]")
    assert increasing.plain == "ab"
    assert increasing.spans == [Span(0, 1, "red"), Span(1, 2, "blue")]

    nested = render("[red]a[blue]b[/blue]c[/red]")
    assert nested.plain == "abc"
    assert nested.spans == [Span(0, 3, "red"), Span(1, 2, "blue")]

    equal_start = render("[red][blue]ab[/blue][/red]")
    assert equal_start.plain == "ab"
    assert equal_start.spans == [Span(0, 2, "red"), Span(0, 2, "blue")]

    timestamp_and_emoji = render(
        "[bold]16:00:05[/] [green]16:100:05[/] 中文 :white_check_mark:"
    )
    assert timestamp_and_emoji.plain == "16:00:05 16💯05 中文 ✅"
    assert timestamp_and_emoji.spans == [Span(0, 8, "bold"), Span(9, 14, "green")]

    # Non-ASCII lowercase, non-tags, double brackets, multiline tags, emojis with brackets
    assert render("[é]hi").plain == "[é]hi"
    assert render("[[bold]hi[/bold]").plain == "[hi"
    assert render("[[bold]hi[/bold]").spans == [Span(1, 3, "bold")]
    assert render("foo:bar[1]:smile:").plain == "foo:bar[1]😄"
    assert render("[:smile:]").plain == "[😄]"
    assert render("[a\nb]hi[/a\nb]").spans == [Span(0, 2, "a\nb")]

    # Exact MarkupError positions on the backslash-free fast path
    for bad_markup, expected_msg in (
        ("foo[/bar]", "closing tag '[/bar]' at position 3 doesn't match any open tag"),
        ("[a]bc[/d]", "closing tag '[/d]' at position 5 doesn't match any open tag"),
        ("[[/d]", "closing tag '[/d]' at position 1 doesn't match any open tag"),
        ("a\r[/]", "closing tag '[/]' at position 2 has nothing to close"),
        ("a\r[/=foo]", "closing tag '[/]' at position 2 has nothing to close"),
        ("a\r[/ ]", "closing tag '[/]' at position 2 has nothing to close"),
    ):
        with pytest.raises(MarkupError) as exc_info:
            render(bad_markup)
        assert str(exc_info.value) == expected_msg

    # Restore RE_TAGS and verify escaped-bracket path still runs cleanly via RE_TAGS.finditer
    monkeypatch.undo()
    finditer_calls: list[str] = []
    real_re_tags = markup_module.RE_TAGS

    class _SpyRegex:
        def finditer(self, text: str) -> object:
            finditer_calls.append(text)
            return real_re_tags.finditer(text)

    monkeypatch.setattr(markup_module, "RE_TAGS", _SpyRegex())
    escaped = render(r"\[bold]hi[/bold]"[:7] + "hi")
    assert escaped.plain == "[bold]hi"
    assert escaped.spans == []
    assert finditer_calls == [r"\[bold]hi"]


def test_render_direct_text_slots_and_empty_text_invariant() -> None:
    """Direct Text.__new__ construction matches all 9 Text slots including empty plain output."""
    for empty_markup in ("[bold][/bold]", "[bold]\r[/bold]", "[red]\x07\x08[/red]"):
        rendered = render(empty_markup, style="cyan")
        assert rendered._text == [""]
        assert rendered._length == 0
        assert rendered.plain == ""
        assert rendered.style == "cyan"
        assert rendered.justify is None
        assert rendered.overflow is None
        assert rendered.no_wrap is None
        assert rendered.end == "\n"
        assert rendered.tab_size is None
        assert len(rendered.spans) == 1
        assert rendered.spans[0].start == 0
        assert rendered.spans[0].end == 0


def test_render_skips_emoji_replace_for_single_colon_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-colon text and single-colon chunks skip _emoji_replace calls."""
    seen: list[str] = []

    def spy_emoji_replace(
        text: str,
        default_variant: str | None = None,
    ) -> str:
        seen.append(text)
        return _emoji_replace(text, default_variant=default_variant)

    monkeypatch.setattr(markup_module, "_emoji_replace", spy_emoji_replace)

    assert render("状态:正常").plain == "状态:正常"
    assert seen == []

    rendered = render("[bold]16:00:05[/]: jobs=4 [green]:smile:[/]")
    assert rendered.plain == "16:00:05: jobs=4 😄"
    assert seen == ["16:00:05", ":smile:"]


def test_space_separated_link_text_markup_round_trip() -> None:
    """Text.markup round-trips hyperlinks with '=' query parameters without corruption."""
    console = Console(force_terminal=True, color_system="truecolor")
    url = "https://zh.wikipedia.org/wiki/中文?oldid=123"

    original = Text.from_markup(f"[link={url}]中文维基[/link]")
    assert original.plain == "中文维基"
    assert original.spans == [Span(0, 4, f"link {url}")]
    assert original.markup == f"[link {url}]中文维基[/link {url}]"

    round_tripped = Text.from_markup(original.markup)
    assert round_tripped.plain == "中文维基"
    assert round_tripped.spans == [Span(0, 4, f"link {url}")]
    resolved = round_tripped.get_style_at_offset(console, 0)
    assert resolved.link == url

    # Styled Text with bold + link serialized via Style.__str__ round-trips cleanly
    styled_text = Text("中文维基", style=Style(bold=True, link=url))
    styled_rt = Text.from_markup(styled_text.markup)
    assert styled_rt.plain == "中文维基"
    assert styled_rt.spans == [Span(0, 4, f"bold link {url}")]
    styled_resolved = styled_rt.get_style_at_offset(console, 0)
    assert styled_resolved.bold is True
    assert styled_resolved.link == url

    # Case-sensitive and repeated '=' query parameters survive Text.markup round-trip
    url_case = "https://example.com/item?ID=AbC&sig=x=y"
    case_rt = Text.from_markup(Text.from_markup(f"[link={url_case}]链接[/link]").markup)
    assert case_rt.plain == "链接"
    assert case_rt.spans == [Span(0, 2, f"link {url_case}")]
    assert case_rt.get_style_at_offset(console, 0).link == url_case


def test_space_separated_link_preserves_co_occurring_styles_and_wide_chars() -> None:
    """Space-separated [bold link <url>] preserves both bold and exact URL containing '='."""
    console = Console(force_terminal=True, color_system="truecolor")
    url = "https://example.com/search?q=中文&lang=zh"

    rendered = render(f"[bold link {url}]搜索🚀[/]")
    assert rendered.plain == "搜索🚀"
    assert rendered.spans == [Span(0, 3, f"bold link {url}")]
    resolved = rendered.get_style_at_offset(console, 0)
    assert resolved.bold is True
    assert resolved.link == url

    # Trailing style after space-separated link URL and uppercase LINK keyword
    after_style = render(f"[link {url} bold]搜索🚀[/]")
    after_resolved = after_style.get_style_at_offset(console, 0)
    assert after_resolved.bold is True
    assert after_resolved.link == url

    upper_link = render(f"[bold LINK {url}]搜索🚀[/]")
    upper_resolved = upper_link.get_style_at_offset(console, 0)
    assert upper_resolved.bold is True
    assert upper_resolved.link == url

    # Unclosed space-separated link tag preserves exact style and URL
    unclosed = render(f"[bold link {url}]搜索🚀")
    assert unclosed.plain == "搜索🚀"
    assert unclosed.spans == [Span(0, 3, f"bold link {url}")]


@pytest.mark.parametrize(
    "markup,expected_tokens,expected_plain,expected_style,expect_bold,expected_link",
    [
        (
            "[link = https://example.com]Click[/link]",
            [
                (0, None, Tag("link ", " https://example.com")),
                (33, "Click", None),
                (33, None, Tag("/link", None)),
            ],
            "Click",
            "link  https://example.com",
            False,
            "https://example.com",
        ),
        (
            "[link = https://example.com]Click[/]",
            [
                (0, None, Tag("link ", " https://example.com")),
                (33, "Click", None),
                (33, None, Tag("/", None)),
            ],
            "Click",
            "link  https://example.com",
            False,
            "https://example.com",
        ),
        (
            "[link =https://example.com]Click[/link]",
            [
                (0, None, Tag("link ", "https://example.com")),
                (32, "Click", None),
                (32, None, Tag("/link", None)),
            ],
            "Click",
            "link https://example.com",
            False,
            "https://example.com",
        ),
        (
            "[link =https://example.com]Click[/]",
            [
                (0, None, Tag("link ", "https://example.com")),
                (32, "Click", None),
                (32, None, Tag("/", None)),
            ],
            "Click",
            "link https://example.com",
            False,
            "https://example.com",
        ),
        (
            "[bold link = https://example.com?a=1]Click[/bold link]",
            [
                (0, None, Tag("bold link ", " https://example.com?a=1")),
                (42, "Click", None),
                (42, None, Tag("/bold link", None)),
            ],
            "Click",
            "bold link  https://example.com?a=1",
            True,
            "https://example.com?a=1",
        ),
        (
            "[link =]hi[/link]",
            [
                (0, None, Tag("link ", "")),
                (10, "hi", None),
                (10, None, Tag("/link", None)),
            ],
            "hi",
            "link ",
            False,
            None,
        ),
    ],
)
def test_link_spaces_before_equals_preserves_upstream_split(
    markup: str,
    expected_tokens: list[tuple[int, str | None, Tag | None]],
    expected_plain: str,
    expected_style: str,
    expect_bold: bool,
    expected_link: str | None,
) -> None:
    """Spaces before '=' in [link = ...] tags preserve upstream split-on-'=' across _parse() and both render() paths."""
    console = Console(force_terminal=True, color_system="truecolor")

    assert list(_parse(markup)) == expected_tokens

    plain_rendered = render(markup)
    assert plain_rendered.plain == expected_plain
    assert plain_rendered.spans == [Span(0, len(expected_plain), expected_style)]
    assert plain_rendered.spans == _reference_render(markup).spans

    escaped_markup = r"\[x]" + markup
    escaped_rendered = render(escaped_markup)
    assert escaped_rendered.plain == "[x]" + expected_plain
    assert escaped_rendered.spans == [Span(3, 3 + len(expected_plain), expected_style)]
    assert escaped_rendered.spans == _reference_render(escaped_markup).spans

    if expected_link is not None:
        plain_resolved = plain_rendered.get_style_at_offset(console, 0)
        escaped_resolved = escaped_rendered.get_style_at_offset(console, 3)
        assert plain_resolved.link == expected_link
        assert escaped_resolved.link == expected_link
        if expect_bold:
            assert plain_resolved.bold is True
            assert escaped_resolved.bold is True


def test_space_separated_link_both_render_paths_and_parse_parity() -> None:
    """Backslash-free render(), escaped-bracket render(), and _parse() handle space-separated link URLs identically."""
    console = Console(force_terminal=True, color_system="truecolor")
    markup_plain = "[link https://a?x=1]中文[/link https://a?x=1]"
    markup_escaped = r"\[tag][link https://a?x=1]中文[/link https://a?x=1]"

    assert list(_parse(markup_plain)) == [
        (0, None, Tag("link https://a?x=1", None)),
        (22, "中文", None),
        (22, None, Tag("/link https://a?x=1", None)),
    ]
    assert list(_parse(markup_escaped)) == [
        (0, "[tag]", None),
        (6, None, Tag("link https://a?x=1", None)),
        (28, "中文", None),
        (28, None, Tag("/link https://a?x=1", None)),
    ]

    plain_rendered = render(markup_plain)
    plain_ref = _reference_render(markup_plain)
    assert plain_rendered.plain == "中文"
    assert plain_rendered.spans == [Span(0, 2, "link https://a?x=1")]
    assert plain_rendered.spans == plain_ref.spans
    assert plain_rendered.get_style_at_offset(console, 0).link == "https://a?x=1"

    escaped_rendered = render(markup_escaped)
    escaped_ref = _reference_render(markup_escaped)
    assert escaped_rendered.plain == "[tag]中文"
    assert escaped_rendered.spans == [Span(5, 7, "link https://a?x=1")]
    assert escaped_rendered.spans == escaped_ref.spans
    assert escaped_rendered.get_style_at_offset(console, 5).link == "https://a?x=1"

    escaped_bold = render(
        r"\[x][bold link https://example.com/search?q=中文&lang=zh]搜索🚀[/bold link https://example.com/search?q=中文&lang=zh]"
    )
    assert escaped_bold.plain == "[x]搜索🚀"
    assert escaped_bold.spans == [
        Span(3, 6, "bold link https://example.com/search?q=中文&lang=zh")
    ]
    bold_style = escaped_bold.get_style_at_offset(console, 3)
    assert bold_style.bold is True
    assert bold_style.link == "https://example.com/search?q=中文&lang=zh"


def test_space_separated_link_mismatched_closing_tag_raises_markup_error() -> None:
    """Closing tag [/link https://a?x=1] must not falsely match open [link https://a?x=2]."""
    with pytest.raises(MarkupError) as exc_plain:
        render("[link https://a?x=2]hi[/link https://a?x=1]")
    assert (
        str(exc_plain.value)
        == "closing tag '[/link https://a?x=1]' at position 22 doesn't match any open tag"
    )

    with pytest.raises(MarkupError) as exc_escaped:
        render(r"\[tag][link https://a?x=2]hi[/link https://a?x=1]")
    assert (
        str(exc_escaped.value)
        == "closing tag '[/link https://a?x=1]' at position 28 doesn't match any open tag"
    )

    with pytest.raises(MarkupError) as exc_ref:
        _reference_render("[link https://a?x=2]hi[/link https://a?x=1]")
    assert str(exc_ref.value) == str(exc_plain.value)


def test_equals_tag_syntax_preserved_alongside_space_separated_links() -> None:
    """[link=...], [bold link=...], [@click=...], [link=], [/bar=baz], and [/=foo] preserve exact behavior."""
    console = Console(force_terminal=True, color_system="truecolor")

    # [link=...] with multiple '=' in query string
    eq_link_markup = "[link=https://a?x=1&y=2]hi[/link]"
    assert list(_parse(eq_link_markup)) == [
        (0, None, Tag("link", "https://a?x=1&y=2")),
        (26, "hi", None),
        (26, None, Tag("/link", None)),
    ]
    eq_link = render(eq_link_markup)
    assert eq_link.plain == "hi"
    assert eq_link.spans == [Span(0, 2, "link https://a?x=1&y=2")]
    assert eq_link.get_style_at_offset(console, 0).link == "https://a?x=1&y=2"

    # [bold link=...] with implicit [/] and explicit [/bold link]
    bold_eq_markup = "[bold link=https://a?x=1]hi[/bold link]"
    assert list(_parse(bold_eq_markup)) == [
        (0, None, Tag("bold link", "https://a?x=1")),
        (27, "hi", None),
        (27, None, Tag("/bold link", None)),
    ]
    for markup in (bold_eq_markup, "[bold link=https://a?x=1]hi[/]"):
        bold_eq = render(markup)
        assert bold_eq.plain == "hi"
        assert bold_eq.spans == [Span(0, 2, "bold link https://a?x=1")]
        bold_eq_style = bold_eq.get_style_at_offset(console, 0)
        assert bold_eq_style.bold is True
        assert bold_eq_style.link == "https://a?x=1"

    # [@click=...] including arguments containing 'link' and '='
    meta_text = render("[@click=close('link x=1')]hi[/@click]")
    assert meta_text.plain == "hi"
    assert meta_text.get_style_at_offset(console, 0).meta == {
        "@click": ("close", ("link x=1",))
    }
    meta_escaped = render(r"\[x][@click=close('link x=1')]hi[/]")
    assert meta_escaped.plain == "[x]hi"
    assert meta_escaped.get_style_at_offset(console, 3).meta == {
        "@click": ("close", ("link x=1",))
    }

    # [link=] empty parameter preserved on both render paths and _parse()
    assert list(_parse("[link=]hi[/link]")) == [
        (0, None, Tag("link", "")),
        (9, "hi", None),
        (9, None, Tag("/link", None)),
    ]
    assert render("[link=]hi[/link]").spans == [Span(0, 2, "link ")]
    assert render(r"\[x][link=]hi[/link]").spans == [Span(3, 5, "link ")]

    # [/bar=baz] error and [/=foo] implicit close remain preserved
    with pytest.raises(MarkupError) as bar_exc:
        render("[/bar=baz]")
    assert (
        str(bar_exc.value)
        == "closing tag '[/bar=baz]' at position 0 doesn't match any open tag"
    )
    assert render("[bold]hi[/=foo]").spans == [Span(0, 2, "bold")]


@pytest.mark.parametrize(
    "raw",
    [
        r"C:\项目\[中文]",
        r"C:\资料\[2026]报告.pdf",
        r"C:\build\[Release]\app.exe",
        r"C:\项目\[V1]",
        r"C:\项目\[unclosed",
        r"\[5]",
        r"\\[5]",
        r"\\\[5]",
        r"C:\项目\[",
    ],
)
def test_render_preserves_backslash_before_non_tag_bracket(raw: str) -> None:
    """Backslashes before non-tag '[' survive render(), render(escape()), and Text.markup round-trips."""
    assert escape(raw) == raw

    direct = render(raw)
    assert direct.plain == raw
    assert direct.spans == []

    escaped_rendered = render(escape(raw))
    assert escaped_rendered.plain == raw
    assert escaped_rendered.spans == []

    wrapped = render(f"[cyan]{escape(raw)}[/cyan]")
    assert wrapped.plain == raw
    assert wrapped.spans == [Span(0, len(raw), "cyan")]

    round_tripped = Text.from_markup(Text(raw).markup)
    assert round_tripped.plain == raw
    assert round_tripped.spans == []

    styled_rt = Text.from_markup(Text(raw, style="green").markup)
    assert styled_rt.plain == raw
    assert styled_rt.spans == [Span(0, len(raw), "green")]


def test_render_non_tag_backslash_preserves_valid_tag_escape_controls() -> None:
    """Valid tag escape rules remain intact alongside literal non-tag '\\[' handling."""
    assert render(r"\[red]").plain == "[red]"
    assert render(r"\[red]").spans == []

    double_open = render(r"\\[red]")
    assert double_open.plain == "\\"
    assert double_open.spans == [Span(1, 1, "red")]

    double_wrapped = render(r"\\[red]中文[/red]")
    assert double_wrapped.plain == r"\中文"
    assert double_wrapped.spans == [Span(1, 3, "red")]

    triple_open = render(r"\\\[red]")
    assert triple_open.plain == r"\[red]"
    assert triple_open.spans == []

    # Lowercase '[v1]' and '[/data/中文]' match RE_TAGS and are escaped/unescaped as tags
    win_tag_path = r"C:\项目\[v1]"
    assert escape(win_tag_path) == r"C:\项目\\\[v1]"
    assert render(escape(win_tag_path)).plain == win_tag_path
    assert render(escape(win_tag_path)).spans == []
    assert render(win_tag_path).plain == r"C:\项目[v1]"

    slash_path = "[/data/中文]"
    assert escape(slash_path) == r"\[/data/中文]"
    assert render(escape(slash_path)).plain == slash_path
    assert render(escape(slash_path)).spans == []

    win_slash_path = r"C:\项目\[/data/中文]"
    assert escape(win_slash_path) == r"C:\项目\\\[/data/中文]"
    assert render(escape(win_slash_path)).plain == win_slash_path
    assert render(escape(win_slash_path)).spans == []


def test_render_mixed_escaped_tags_and_non_tag_backslashes() -> None:
    """Mixed escaped tags, non-tag '\\[', unclosed brackets, emoji, control stripping, and Console.print."""
    mixed = r"[red]C:\项目\[中文]\dir\[5][/red]"
    assert render(escape(mixed)).plain == mixed
    assert render(escape(mixed)).spans == []
    assert render(r"\[red]C:\项目\[中文]\dir\[5]\[/red]").plain == mixed

    unclosed_before_tag = r"C:\项目\[a[bold]hi[/bold]"
    direct_unclosed = render(unclosed_before_tag)
    assert direct_unclosed.plain == r"C:\项目\[ahi"
    assert direct_unclosed.spans == [Span(8, 10, "bold")]
    assert render(escape(unclosed_before_tag)).plain == unclosed_before_tag

    assert render(r"C:\项目\[中文] :smile:").plain == "C:\\项目\\[中文] \U0001f604"
    assert render("C:\\项目\\[中文]\r").plain == r"C:\项目\[中文]"

    console = Console(width=80, color_system=None)
    console.begin_capture()
    console.print(escape(r"C:\项目\[中文]"), highlight=False)
    assert console.end_capture() == r"C:\项目\[中文]" + "\n"
