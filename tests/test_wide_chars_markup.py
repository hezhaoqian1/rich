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
        ("\\" * 20_001, "\\" * 20_002, "\\" * 20_001),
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
    elapsed = time.perf_counter() - start

    assert elapsed < 0.5
    assert escaped == expected_escaped
    assert parsed == [(0, payload, None)]
    assert rendered.plain == expected_rendered
    assert rendered.spans == []


@pytest.mark.parametrize("k", [1, 3, 5, 7])
def test_escape_odd_trailing_backslashes_close_tags_cleanly(k: int) -> None:
    """Odd trailing backslash runs of any length get padded to even so closing tags are not swallowed."""
    raw = "中文" + "\\" * k
    escaped = escape(raw)
    assert escaped == "中文" + "\\" * (k + 1)

    expected_bs = (k + 1) // 2
    rendered = render(f"[red]{escaped}[/red]")
    assert "[/red]" not in rendered.plain
    assert rendered.plain == "中文" + "\\" * expected_bs
    assert rendered.spans == [Span(0, 2 + expected_bs, "red")]

    with_suffix = render(f"[red]{escaped}[/red]后续")
    assert "[/red]" not in with_suffix.plain
    assert with_suffix.plain == "中文" + "\\" * expected_bs + "后续"
    assert with_suffix.spans == [Span(0, 2 + expected_bs, "red")]

    implicit_close = render(f"[red]{escaped}[/]后续")
    assert "[/]" not in implicit_close.plain
    assert implicit_close.plain == "中文" + "\\" * expected_bs + "后续"
    assert implicit_close.spans == [Span(0, 2 + expected_bs, "red")]

    # Odd trailing backslashes before an opening tag must not swallow [bold] (which would raise MarkupError)
    before_open = render(f"{escaped}[bold]后续[/bold]")
    assert "[bold]" not in before_open.plain
    assert before_open.plain == "中文" + "\\" * expected_bs + "后续"
    assert before_open.spans == [Span(2 + expected_bs, 2 + expected_bs + 2, "bold")]

    # Text.markup invokes escape() before emitting span tags; round-tripping must not raise MarkupError
    text = Text("中文" + "\\" * k + "后续")
    text.stylize("bold", 2 + k, 2 + k + 2)
    round_tripped = Text.from_markup(text.markup)
    assert round_tripped.plain == "中文" + "\\" * expected_bs + "后续"
    assert round_tripped.spans == [Span(2 + expected_bs, 2 + expected_bs + 2, "bold")]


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
    """Empty strings, pure backslash runs, Windows paths, and tags followed by odd backslashes follow even parity."""
    assert escape("") == ""
    assert escape("C:\\") == "C:\\\\"
    assert escape("C:\\\\") == "C:\\\\"
    assert escape("C:\\\\\\") == "C:\\\\\\\\"
    assert escape("C:\\\\\\\\\\") == "C:\\\\\\\\\\\\"

    for k in (1, 3, 5):
        assert escape("\\" * k) == "\\" * (k + 1)
    for k in (2, 4, 6):
        assert escape("\\" * k) == "\\" * k

    mixed = "[bold]中文" + "\\" * 3
    escaped = escape(mixed)
    assert escaped == r"\[bold]中文" + "\\" * 4
    rendered = render(f"[red]{escaped}[/red]x")
    assert rendered.plain == "[bold]中文\\\\x"
    assert rendered.spans == [Span(0, 10, "red")]


def test_escape_custom_escape_callable_preserves_trailing_parity() -> None:
    """Passing a custom _escape callable preserves the public signature and still enforces trailing backslash parity."""
    seen: list[str] = []

    def custom_sub(repl: _ReSubCallable, string: str) -> str:
        seen.append(string)
        return string

    assert escape("x" + "\\" * 3, _escape=custom_sub) == "x" + "\\" * 4
    assert escape("x" + "\\" * 2, _escape=custom_sub) == "x" + "\\" * 2
    assert seen == ["x\\\\\\", "x\\\\"]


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
