"""Regression tests for markup backslash ReDoS, escaping parity, and wide chars."""

from __future__ import annotations

import time

import pytest

from rich.markup import RE_TAGS, _parse, _ReSubCallable, escape, render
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
