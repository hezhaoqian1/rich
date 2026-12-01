"""Regression tests for Unicode keycap and emoji highlighting without mid-grapheme splits."""

from __future__ import annotations

import io
import json
import re
import time
from typing import ClassVar, Sequence

import pytest

import rich.text as text_module
from rich import box
from rich._emoji_codes import EMOJI
from rich.cells import cell_len, split_graphemes
from rich.console import Console
from rich.highlighter import (
    Highlighter,
    ISO8601Highlighter,
    JSONHighlighter,
    RegexHighlighter,
    ReprHighlighter,
)
from rich.panel import Panel
from rich.pretty import Pretty
from rich.table import Table
from rich.text import Span, Text
from rich.theme import Theme

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")

KEYCAP_BASES: tuple[str, ...] = tuple("0123456789#*")
QUALIFIED_KEYCAPS: tuple[str, ...] = tuple(
    f"{base}\ufe0f\u20e3" for base in KEYCAP_BASES
)
UNQUALIFIED_KEYCAPS: tuple[str, ...] = tuple(f"{base}\u20e3" for base in KEYCAP_BASES)
ALL_KEYCAPS: tuple[str, ...] = QUALIFIED_KEYCAPS + UNQUALIFIED_KEYCAPS
DIGIT_KEYCAPS: tuple[str, ...] = tuple(
    f"{d}\ufe0f\u20e3" for d in "0123456789"
) + tuple(f"{d}\u20e3" for d in "0123456789")
INFO_VARIANTS: tuple[str, ...] = ("\u2139\ufe0f", "\u2139\ufe0e")


def _render_raw_lines(
    renderable: object, width: int = 80, theme: Theme | None = None
) -> list[str]:
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        theme=theme,
        width=width,
        height=40,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )
    console.print(renderable)
    return buffer.getvalue().splitlines()


def _grapheme_boundaries(text: str) -> set[int]:
    graphemes, _ = split_graphemes(text)
    boundaries: set[int] = {0, len(text)}
    for start, end, _ in graphemes:
        boundaries.add(start)
        boundaries.add(end)
    return boundaries


def _assert_no_mid_grapheme_spans(text: Text) -> None:
    boundaries = _grapheme_boundaries(text.plain)
    for span in text.spans:
        assert span.start in boundaries, (
            f"Span {span!r} starts mid-grapheme in {text.plain!r} "
            f"(boundaries={sorted(boundaries)})"
        )
        assert span.end in boundaries, (
            f"Span {span!r} ends mid-grapheme in {text.plain!r} "
            f"(boundaries={sorted(boundaries)})"
        )


def _assert_no_mid_grapheme_ansi(raw_line: str) -> None:
    """Verify no ANSI escape code is injected inside a multi-codepoint grapheme."""
    plain = ANSI_ESCAPE_RE.sub("", raw_line)
    boundaries = _grapheme_boundaries(plain)
    plain_offset = 0
    cursor = 0
    for match in ANSI_ESCAPE_RE.finditer(raw_line):
        plain_offset += match.start() - cursor
        assert plain_offset in boundaries, (
            f"ANSI escape {match.group(0)!r} injected mid-grapheme at plain offset "
            f"{plain_offset} in {plain!r} (raw={raw_line!r})"
        )
        cursor = match.end()


def test_panel_keycap_emoji_highlight_preserves_border_width_and_graphemes() -> None:
    """Reproducer: Panel with :one:/:two:/:three: and highlight=True keeps exact border width."""
    panel = Panel(
        ":one: 登录  :two: 验证  :three: 完成",
        title="流程",
        highlight=True,
        width=32,
        box=box.SQUARE,
    )
    raw_lines = _render_raw_lines(panel, width=80)
    plain_lines = [ANSI_ESCAPE_RE.sub("", line) for line in raw_lines]

    assert len(raw_lines) == 3
    assert [cell_len(line) for line in plain_lines] == [32, 32, 32]
    assert plain_lines[0].startswith("┌") and plain_lines[0].endswith("┐")
    assert plain_lines[1].startswith("│") and plain_lines[1].endswith("│")
    assert plain_lines[2].startswith("└") and plain_lines[2].endswith("┘")
    for raw_line in raw_lines:
        _assert_no_mid_grapheme_ansi(raw_line)
    assert "1\ufe0f\u20e3" in raw_lines[1]
    assert "2\ufe0f\u20e3" in raw_lines[1]
    assert "3\ufe0f\u20e3" in raw_lines[1]


def test_panel_keycap_in_title_subtitle_and_unqualified_variants() -> None:
    """Panel with keycap emoji in title, subtitle, and body preserves alignment."""
    panel = Panel(
        "0\u20e3 1\ufe0f\u20e3 #\ufe0f\u20e3 *\ufe0f\u20e3 \u2139\ufe0f 测试",
        title=":one: 标题",
        subtitle=":two: 副标题",
        highlight=True,
        width=34,
        box=box.SQUARE,
    )
    raw_lines = _render_raw_lines(panel, width=80)
    plain_lines = [ANSI_ESCAPE_RE.sub("", line) for line in raw_lines]

    assert len(raw_lines) == 3
    assert [cell_len(line) for line in plain_lines] == [34, 34, 34]
    for raw_line in raw_lines:
        _assert_no_mid_grapheme_ansi(raw_line)


def test_panel_narrow_wrapping_with_keycap_emoji_keeps_aligned_borders() -> None:
    """Narrow Panel wrapping keycap emoji across multiple lines keeps exact border width."""
    panel = Panel(
        ":one: 登录 :two: 验证 :three: 完成",
        title="流程",
        highlight=True,
        width=16,
        box=box.SQUARE,
    )
    raw_lines = _render_raw_lines(panel, width=80)
    plain_lines = [ANSI_ESCAPE_RE.sub("", line) for line in raw_lines]

    assert len(raw_lines) > 3
    assert [cell_len(line) for line in plain_lines] == [16] * len(plain_lines)
    assert plain_lines[0].startswith("┌") and plain_lines[0].endswith("┐")
    assert plain_lines[-1].startswith("└") and plain_lines[-1].endswith("┘")
    for body_line in plain_lines[1:-1]:
        assert body_line.startswith("│") and body_line.endswith("│")
    for raw_line in raw_lines:
        _assert_no_mid_grapheme_ansi(raw_line)


def test_table_highlight_keycap_and_contextual_patterns_keep_aligned_borders() -> None:
    """Table(highlight=True) rows with keycaps across all contextual regexes keep straight borders."""
    table = Table(box=box.SQUARE, highlight=True)
    table.add_column("步骤")
    table.add_column("内容")
    table.add_row(
        ":one: 登录",
        "https://example.com/1\ufe0f\u20e3 https://example.com/#\ufe0f\u20e3",
    )
    table.add_row(
        ":two: 验证", 'step="2\ufe0f\u20e3" step=3\ufe0f\u20e3 /path/4\ufe0f\u20e3'
    )
    table.add_row(
        ":three: 网络", "1.2.3.4\ufe0f\u20e3 fe80::5\ufe0f\u20e3 0x6\ufe0f\u20e3"
    )
    table.add_row(":four: 标签", "<7\ufe0f\u20e3> <\u2139\ufe0f> 8\u20e3 9\ufe0f\u20e3")

    raw_lines = _render_raw_lines(table, width=100)
    plain_lines = [ANSI_ESCAPE_RE.sub("", line) for line in raw_lines]

    expected_width = cell_len(plain_lines[0])
    assert expected_width > 0
    assert [cell_len(line) for line in plain_lines] == [expected_width] * len(
        plain_lines
    )
    assert plain_lines[0].startswith("┌") and plain_lines[0].endswith("┐")
    assert plain_lines[-1].startswith("└") and plain_lines[-1].endswith("┘")
    for raw_line in raw_lines:
        _assert_no_mid_grapheme_ansi(raw_line)


def test_console_print_and_print_json_preserve_keycap_graphemes() -> None:
    """Console.print and Console.print_json never inject ANSI resets inside keycap graphemes."""
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=100,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )
    console.print(
        ":zero: :one: :two: :three: :four: :five: :six: :seven: :eight: :nine: :keycap_#: :keycap_*:",
        highlight=True,
    )
    console.print_json(
        json.dumps(
            {
                "1\ufe0f\u20e3": "步骤 2\ufe0f\u20e3",
                "count": 42,
                "tag": "#\ufe0f\u20e3",
            },
            ensure_ascii=False,
        )
    )
    output_lines = buf.getvalue().splitlines()
    assert len(output_lines) >= 2
    for raw_line in output_lines:
        _assert_no_mid_grapheme_ansi(raw_line)


@pytest.mark.parametrize("keycap", DIGIT_KEYCAPS)
def test_repr_and_json_highlighters_do_not_match_standalone_keycaps(
    keycap: str,
) -> None:
    """Standalone qualified and unqualified digit keycaps are not highlighted as numbers."""
    repr_hl = ReprHighlighter()
    json_hl = JSONHighlighter()

    repr_text = repr_hl(keycap)
    json_text = json_hl(keycap)
    assert repr_text.spans == []
    assert json_text.spans == []


@pytest.mark.parametrize(
    "sample",
    [f"0x{kc}" for kc in DIGIT_KEYCAPS] + [f"0x1a{kc}" for kc in DIGIT_KEYCAPS],
)
def test_hex_number_does_not_backtrack_to_bare_0x_before_keycap(sample: str) -> None:
    """Hex pattern 0x[0-9a-fA-F]* must not backtrack to match bare '0x' on 0x1️⃣ / 0x1⃣."""
    for highlighter in (ReprHighlighter(), JSONHighlighter()):
        highlighted = highlighter(sample)
        assert (
            highlighted.spans == []
        ), f"{type(highlighter).__name__} matched {highlighted.spans!r} on {sample!r}"


@pytest.mark.parametrize(
    "sample",
    [
        # repr.number variants
        "1\ufe0f\u20e3",
        "1\u20e3",
        "-1\ufe0f\u20e3",
        "-1\u20e3",
        "1.2\ufe0f\u20e3",
        "1.23\ufe0f\u20e3",
        "1e2\ufe0f\u20e3",
        "1e-2\ufe0f\u20e3",
        "1e+2\ufe0f\u20e3",
        "0x1\ufe0f\u20e3",
        "0x1\u20e3",
        "0x0\ufe0f\u20e3",
        "1+2\ufe0f\u20e3j",
        "1\ufe0f\u20e3j",
        "1\ufe0e",
        # repr.tag_name / tag_end
        "<1\ufe0f\u20e3>",
        "<1\u20e3>",
        "<foo1\ufe0f\u20e3>",
        "<foo:1\ufe0f\u20e3>",
        "<1\ufe0f\u20e3 foo>",
        "<\u2139\ufe0f>",
        "<\u2139\ufe0e>",
        "<foo>\ufe0f",
        # repr.attrib_value (quoted & unquoted)
        'step="1\ufe0f\u20e3"',
        'step="1\u20e3"',
        'step="12\ufe0f\u20e3"',
        'step="a1\ufe0f\u20e3"',
        'step="1\ufe0f\u20e3 foo"',
        'foo="1\ufe0f\u20e3"',
        "step=1\ufe0f\u20e3",
        'step=1\ufe0f\u20e3"',
        "step=1\u20e3",
        "step=a1\ufe0f\u20e3",
        "step=123\ufe0f\u20e3",
        'step="\u2139\ufe0f"',
        "step=\u2139\ufe0f",
        "1\ufe0f\u20e3=2",
        # repr.ipv4 / ipv6 / eui64 / eui48 / uuid
        "1.2.3.4\ufe0f\u20e3",
        "1.2.3.4\u20e3",
        "1.2.3.44\ufe0f\u20e3",
        "a:1\ufe0f\u20e3",
        "fe80::1\ufe0f\u20e3",
        "2001:db8::1\ufe0f\u20e3",
        "01-23-45-67-89-1\ufe0f\u20e3",
        "01-23-45-67-89-A1\ufe0f\u20e3",
        "01-23-45-FF-FE-67-89-1\ufe0f\u20e3",
        "01-23-45-FF-FE-67-89-A1\ufe0f\u20e3",
        "0123.4567.89A1\ufe0f\u20e3",
        "0123.45FF.FE67.89A1\ufe0f\u20e3",
        "78351748-9b32-4e08-ad3e-7e9ff124d541\ufe0f\u20e3",
        # repr.path / filename
        "/path/1\ufe0f\u20e3",
        "/path/1\u20e3",
        "/path/file1\ufe0f\u20e3",
        "/1\ufe0f\u20e3/bar",
        "/path/\u2139\ufe0f",
        "/\ufe0f",
        # repr.url
        "https://example.com/1\ufe0f\u20e3",
        "https://example.com/1\u20e3",
        "https://example.com/#\ufe0f\u20e3",
        "https://example.com/#\u20e3",
        "https://example.com/*\ufe0f\u20e3",
        "https://example.com/a1\ufe0f\u20e3",
        "https://example.com/?a=1\ufe0f\u20e3",
        "https://example.com/foo#1\ufe0f\u20e3",
        "ws://localhost:8080/1\ufe0f\u20e3",
        "file:///tmp/1\ufe0f\u20e3",
    ],
)
def test_repr_and_json_contextual_patterns_never_split_graphemes(sample: str) -> None:
    """Every contextual pattern in ReprHighlighter and JSONHighlighter preserves grapheme boundaries."""
    for highlighter in (ReprHighlighter(), JSONHighlighter()):
        highlighted = highlighter(sample)
        _assert_no_mid_grapheme_spans(highlighted)


def test_repr_attrib_value_quoted_keycap_stays_balanced() -> None:
    """step=\"1️⃣\" highlights attrib_name and whole repr.str, never an unclosed '\"1' attrib_value."""
    sample = 'step="1\ufe0f\u20e3"'
    text = ReprHighlighter()(sample)
    assert text.spans == [
        Span(0, 4, "repr.attrib_name"),
        Span(5, len(sample), "repr.str"),
    ]
    _assert_no_mid_grapheme_spans(text)


@pytest.mark.parametrize(
    "sample, expected_spans",
    [
        (
            'foo="bar baz"',
            [
                Span(0, 3, "repr.attrib_name"),
                Span(4, 8, "repr.attrib_value"),
                Span(4, 13, "repr.str"),
            ],
        ),
        (
            '<div class="foo bar">',
            [
                Span(0, 1, "repr.tag_start"),
                Span(1, 4, "repr.tag_name"),
                Span(4, 20, "repr.tag_contents"),
                Span(20, 21, "repr.tag_end"),
                Span(5, 10, "repr.attrib_name"),
                Span(11, 15, "repr.attrib_value"),
                Span(11, 20, "repr.str"),
            ],
        ),
        (
            'a="1.5"',
            [
                Span(0, 1, "repr.attrib_name"),
                Span(2, 4, "repr.attrib_value"),
                Span(2, 7, "repr.str"),
            ],
        ),
        (
            'a="hello-world"',
            [
                Span(0, 1, "repr.attrib_name"),
                Span(2, 8, "repr.attrib_value"),
                Span(2, 15, "repr.str"),
            ],
        ),
        (
            'foo=bar"',
            [
                Span(0, 3, "repr.attrib_name"),
                Span(4, 8, "repr.attrib_value"),
            ],
        ),
        (
            'step="1a"',
            [
                Span(0, 4, "repr.attrib_name"),
                Span(5, 9, "repr.attrib_value"),
                Span(5, 9, "repr.str"),
            ],
        ),
    ],
)
def test_repr_attrib_value_pure_ascii_matches_upstream_main(
    sample: str, expected_spans: list[Span]
) -> None:
    """Pure-ASCII repr.attrib_value spans match upstream main 100%."""
    text = ReprHighlighter()(sample)
    assert text.spans == expected_spans


@pytest.mark.parametrize(
    "sample, expected_default_ansi, expected_custom_ansi",
    [
        (
            'foo="bar baz"',
            '\x1b[33mfoo\x1b[0m=\x1b[32m"bar\x1b[0m\x1b[32m baz"\x1b[0m',
            '\x1b[33mfoo\x1b[0m=\x1b[1;32;43m"bar\x1b[0m\x1b[32m baz"\x1b[0m',
        ),
        (
            '<div class="foo bar">',
            '\x1b[1m<\x1b[0m\x1b[1;95mdiv\x1b[0m\x1b[39m \x1b[0m\x1b[33mclass\x1b[0m\x1b[39m=\x1b[0m\x1b[32m"foo\x1b[0m\x1b[32m bar"\x1b[0m\x1b[1m>\x1b[0m',
            '\x1b[1m<\x1b[0m\x1b[1;95mdiv\x1b[0m\x1b[39m \x1b[0m\x1b[33mclass\x1b[0m\x1b[39m=\x1b[0m\x1b[1;32;43m"foo\x1b[0m\x1b[32m bar"\x1b[0m\x1b[1m>\x1b[0m',
        ),
        (
            'a="1.5"',
            '\x1b[33ma\x1b[0m=\x1b[32m"1\x1b[0m\x1b[32m.5"\x1b[0m',
            '\x1b[33ma\x1b[0m=\x1b[1;32;43m"1\x1b[0m\x1b[32m.5"\x1b[0m',
        ),
        (
            'a="hello-world"',
            '\x1b[33ma\x1b[0m=\x1b[32m"hello\x1b[0m\x1b[32m-world"\x1b[0m',
            '\x1b[33ma\x1b[0m=\x1b[1;32;43m"hello\x1b[0m\x1b[32m-world"\x1b[0m',
        ),
        (
            'foo=bar"',
            '\x1b[33mfoo\x1b[0m=\x1b[35mbar"\x1b[0m',
            '\x1b[33mfoo\x1b[0m=\x1b[1;35;43mbar"\x1b[0m',
        ),
    ],
)
def test_repr_attrib_value_pure_ascii_ansi_custom_and_default_theme(
    sample: str, expected_default_ansi: str, expected_custom_ansi: str
) -> None:
    """Default and custom theme ANSI output for pure-ASCII attributes matches upstream main."""
    default_buf = io.StringIO()
    default_console = Console(
        file=default_buf,
        width=80,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )
    default_console.print(ReprHighlighter()(sample), end="")
    assert default_buf.getvalue() == expected_default_ansi

    custom_theme = Theme(
        {"repr.attrib_value": "bold magenta on yellow", "repr.str": "green"}
    )
    custom_buf = io.StringIO()
    custom_console = Console(
        file=custom_buf,
        theme=custom_theme,
        width=80,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )
    custom_console.print(ReprHighlighter()(sample), end="")
    assert custom_buf.getvalue() == expected_custom_ansi


@pytest.mark.parametrize(
    "sample, expected_spans",
    [
        (
            'step="12\ufe0f\u20e3"',
            [
                Span(0, 4, "repr.attrib_name"),
                Span(5, 11, "repr.str"),
            ],
        ),
        (
            'step="12\u20e3"',
            [
                Span(0, 4, "repr.attrib_name"),
                Span(5, 10, "repr.str"),
            ],
        ),
        (
            'step="abc1\ufe0f\u20e3"',
            [
                Span(0, 4, "repr.attrib_name"),
                Span(5, 13, "repr.str"),
            ],
        ),
        (
            'step="1\u20e3"',
            [
                Span(0, 4, "repr.attrib_name"),
                Span(5, 9, "repr.str"),
            ],
        ),
        (
            'step=1\ufe0f\u20e3"',
            [
                Span(0, 4, "repr.attrib_name"),
            ],
        ),
        (
            'step=12\ufe0f\u20e3"',
            [
                Span(0, 4, "repr.attrib_name"),
            ],
        ),
        (
            'step="1\ufe0f\u20e3 foo"',
            [
                Span(0, 4, "repr.attrib_name"),
                Span(5, 14, "repr.str"),
            ],
        ),
        (
            "step=1\ufe0f\u20e3",
            [
                Span(0, 4, "repr.attrib_name"),
            ],
        ),
        (
            'foo="1\ufe0f\u20e3"',
            [
                Span(0, 3, "repr.attrib_name"),
                Span(4, 9, "repr.str"),
            ],
        ),
        (
            'step="1\ufe0f"',
            [
                Span(0, 4, "repr.attrib_name"),
                Span(5, 9, "repr.str"),
            ],
        ),
        (
            'step="1\ufe0e"',
            [
                Span(0, 4, "repr.attrib_name"),
                Span(5, 9, "repr.str"),
            ],
        ),
        (
            'step="\u2139\ufe0f"',
            [
                Span(0, 4, "repr.attrib_name"),
                Span(5, 9, "repr.str"),
            ],
        ),
        (
            'step="\u2139\ufe0e"',
            [
                Span(0, 4, "repr.attrib_name"),
                Span(5, 9, "repr.str"),
            ],
        ),
    ],
)
def test_repr_attrib_value_keycap_edge_cases_never_split_graphemes(
    sample: str, expected_spans: list[Span]
) -> None:
    """Keycap and VS15/VS16 attrib_value edge cases produce 0 mid-grapheme span or ANSI splits."""
    text = ReprHighlighter()(sample)
    assert text.spans == expected_spans
    _assert_no_mid_grapheme_spans(text)
    custom_theme = Theme(
        {"repr.attrib_value": "bold magenta on yellow", "repr.str": "green"}
    )
    for theme in (None, custom_theme):
        for raw_line in _render_raw_lines(text, width=80, theme=theme):
            _assert_no_mid_grapheme_ansi(raw_line)


def test_panel_custom_theme_attrib_value_with_keycap_keeps_aligned_borders() -> None:
    """Custom repr.attrib_value styling next to a keycap keeps Panel borders aligned with 0 splits."""
    custom_theme = Theme(
        {"repr.attrib_value": "bold magenta on yellow", "repr.str": "green"}
    )
    panel = Panel(
        'step="12\ufe0f\u20e3" foo="bar baz"',
        highlight=True,
        width=36,
        box=box.SQUARE,
    )
    raw_lines = _render_raw_lines(panel, width=80, theme=custom_theme)
    plain_lines = [ANSI_ESCAPE_RE.sub("", line) for line in raw_lines]

    assert len(raw_lines) == 3
    assert [cell_len(line) for line in plain_lines] == [36, 36, 36]
    assert plain_lines[1].startswith("│") and plain_lines[1].endswith("│")
    for raw_line in raw_lines:
        _assert_no_mid_grapheme_ansi(raw_line)
    assert "2\ufe0f\u20e3" in raw_lines[1]


def test_repr_tag_and_url_and_path_expected_spans_with_keycap() -> None:
    """Exact span verification for tag, url, and path rules adjacent to keycap emoji."""
    rh = ReprHighlighter()

    tag_text = rh("<1\ufe0f\u20e3>")
    assert tag_text.spans == [
        Span(0, 1, "repr.tag_start"),
        Span(4, 5, "repr.tag_end"),
    ]

    url_digit = rh("https://example.com/1\ufe0f\u20e3")
    assert url_digit.spans == []

    url_hash = rh("https://example.com/#\ufe0f\u20e3")
    assert url_hash.spans == []

    path_text = rh("/path/1\ufe0f\u20e3")
    assert path_text.spans == [Span(0, 6, "repr.path")]


def test_iso8601_highlighter_never_splits_keycaps_and_keeps_valid_dates() -> None:
    """ISO8601Highlighter never splits keycap digits and still highlights valid ISO8601 strings."""
    iso_hl = ISO8601Highlighter()

    for sample in (
        "1\ufe0f\u20e3",
        "1\u20e3",
        "2008-08-31\ufe0f\u20e3",
        "2008-01\ufe0f\u20e3",
        "17:21\ufe0f\u20e3",
        "17:21:51\ufe0f\u20e3",
        "2008-08-30T01:45:31\ufe0f\u20e3",
        "2008-08-30 17:21:51\ufe0f\u20e3",
        "+07:00\ufe0f\u20e3",
    ):
        highlighted = iso_hl(sample)
        assert highlighted.spans == []
        _assert_no_mid_grapheme_spans(highlighted)

    valid = iso_hl("2008-08-30T01:45:36.123Z")
    assert Span(0, 10, "iso8601.date") in valid.spans
    assert Span(11, 23, "iso8601.time") in valid.spans
    assert Span(23, 24, "iso8601.timezone") in valid.spans


def test_all_3608_emoji_entries_have_zero_mid_grapheme_splits() -> None:
    """Sweep all 3,608 entries in rich._emoji_codes.EMOJI across all highlighters and contexts."""
    assert len(EMOJI) == 3608

    unique_emojis = list(dict.fromkeys(EMOJI.values()))
    all_candidates = unique_emojis + list(ALL_KEYCAPS) + list(INFO_VARIANTS)

    repr_hl = ReprHighlighter()
    json_hl = JSONHighlighter()
    iso_hl = ISO8601Highlighter()
    highlighters: tuple[Highlighter, ...] = (repr_hl, json_hl, iso_hl)

    # 1. Standalone sweep across all 3,608 EMOJI entries + synthetic keycap/info variants
    for emoji in all_candidates:
        for hl in highlighters:
            highlighted = hl(emoji)
            _assert_no_mid_grapheme_spans(highlighted)

    # 2. Contextual sweep across every emoji value
    contextual_templates = (
        (" ", " "),
        ("<", ">"),
        ("step=", ""),
        ("step=", '"'),
        ('step="', '"'),
        ('step="', ' foo"'),
        ('step="1', '"'),
        ("0x", ""),
        ("1.2.3.", ""),
        ("fe80::", ""),
        ("01-23-45-67-89-", ""),
        ("01-23-45-FF-FE-67-89-", ""),
        ("78351748-9b32-4e08-ad3e-7e9ff124d54", ""),
        ("/path/", ""),
        ("https://example.com/", ""),
        ('{"k": "', '"}'),
    )
    for emoji in all_candidates:
        is_non_zero_width = cell_len(emoji) > 0
        for prefix, suffix in contextual_templates:
            sample = f"{prefix}{emoji}{suffix}"
            emoji_start = len(prefix)
            emoji_end = emoji_start + len(emoji)
            for hl in (repr_hl, json_hl):
                highlighted = hl(sample)
                for span in highlighted.spans:
                    assert not (
                        emoji_start < span.start < emoji_end
                    ), f"{type(hl).__name__} split inside {emoji!r} on {sample!r}: {span!r}"
                    assert not (
                        emoji_start < span.end < emoji_end
                    ), f"{type(hl).__name__} split inside {emoji!r} on {sample!r}: {span!r}"
                if is_non_zero_width:
                    _assert_no_mid_grapheme_spans(highlighted)


def test_normal_highlighting_preserved_alongside_keycaps() -> None:
    """Regular repr/json tokens remain highlighted properly next to keycap emoji."""
    rh = ReprHighlighter()
    sample = (
        "1\ufe0f\u20e3 count=42 hex=0xff ip=127.0.0.1 url=https://example.com/123#sec"
    )
    text = rh(sample)
    _assert_no_mid_grapheme_spans(text)

    highlighted_substrings = {
        (text.plain[s.start : s.end], s.style) for s in text.spans
    }
    assert ("42", "repr.number") in highlighted_substrings
    assert ("0xff", "repr.number") in highlighted_substrings
    assert ("127.0.0.1", "repr.ipv4") in highlighted_substrings
    assert ("https://example.com/123#sec", "repr.url") in highlighted_substrings
    assert ("1", "repr.number") not in highlighted_substrings

    jh = JSONHighlighter()
    json_sample = '{"step": 1, "badge": "1\ufe0f\u20e3", "hex": 0x1a}'
    jtext = jh(json_sample)
    _assert_no_mid_grapheme_spans(jtext)
    j_substrings = {(jtext.plain[s.start : s.end], s.style) for s in jtext.spans}
    assert ("1", "json.number") in j_substrings
    assert ('"1\ufe0f\u20e3"', "json.str") in j_substrings
    assert ("0x1a", "json.number") in j_substrings


@pytest.mark.parametrize(
    "payload",
    [
        "a" * 5000,
        "1" * 5000 + "\ufe0f\u20e3",
        "0x" + "f" * 5000,
        "0x" + "f" * 5000 + "1\ufe0f\u20e3",
        'step="' + "a" * 5000,
        'step="' + "a" * 5000 + "1\ufe0f\u20e3",
        'step="' + "a" * 5000 + '1\ufe0f\u20e3"',
        'step="12\ufe0f\u20e3" ' * 500,
        "step=" + "a" * 5000 + "1\ufe0f\u20e3",
        "<" + "a" * 5000 + "1\ufe0f\u20e3>",
        "https://example.com/" + "a" * 5000 + "1\ufe0f\u20e3",
        "https://example.com/" + "a" * 5000 + "#\ufe0f\u20e3",
        "/" + "a/" * 2500 + "1\ufe0f\u20e3",
        "/" + "a" * 5000 + "1\ufe0f\u20e3",
        "aaaa:" * 1000 + "1\ufe0f\u20e3",
        "1" * 5000 + "+" + "1" * 5000,
    ],
)
def test_no_catastrophic_backtracking_on_long_inputs(payload: str) -> None:
    """Highlighter regexes must complete promptly without catastrophic backtracking (ReDoS)."""
    repr_hl = ReprHighlighter()
    json_hl = JSONHighlighter()

    t0 = time.perf_counter()
    repr_text = repr_hl(payload)
    repr_elapsed = time.perf_counter() - t0

    t1 = time.perf_counter()
    json_text = json_hl(payload)
    json_elapsed = time.perf_counter() - t1

    assert repr_elapsed < 5.0, f"ReprHighlighter too slow ({repr_elapsed:.2f}s)"
    assert json_elapsed < 2.0, f"JSONHighlighter too slow ({json_elapsed:.2f}s)"
    _assert_no_mid_grapheme_spans(repr_text)
    _assert_no_mid_grapheme_spans(json_text)


@pytest.mark.parametrize(
    "sample, expected_repr_spans",
    [
        ("1.2\ufe0f\u20e3", []),
        ("1.23\ufe0f\u20e3", []),
        ("1.2e3\ufe0f\u20e3", []),
        ("1.2\u0301\u200d\U0001f525", []),
        ("1.2\u200d\U0001f525", []),
        ("1.2.3.4\ufe0f\u20e3", []),
        ("1.2.3.12\ufe0f\u20e3", []),
        ("1.2.3.123\ufe0f\u20e3", []),
        ("1.2.3.4\u0301\u200d\U0001f525", []),
        ("1.2.3.4\u200d\U0001f525", []),
        ("2001:db8::1\ufe0f\u20e3", []),
        ("2001:db8::12\ufe0f\u20e3", []),
        ("fe80::1234\ufe0f\u20e3", []),
        ("01-23-45-67-89-1\ufe0f\u20e3", []),
        ("01-23-45-67-89-12\ufe0f\u20e3", []),
        ("01-23-45-FF-FE-67-89-12\ufe0f\u20e3", []),
        ("78351748-9b32-4e08-ad3e-7e9ff124d541\ufe0f\u20e3", []),
        ("x=12\ufe0f\u20e3", [Span(0, 1, "repr.attrib_name")]),
        (
            "<foo\ufe0f>",
            [Span(0, 1, "repr.tag_start"), Span(5, 6, "repr.tag_end")],
        ),
        ("/a/\ufe0f", []),
        ("/path/file1\ufe0f\u20e3", [Span(0, 6, "repr.path")]),
        ("https://example.com/a1\ufe0f\u20e3", []),
    ],
)
def test_repr_no_partial_token_backtracking_before_extenders(
    sample: str, expected_repr_spans: list[Span]
) -> None:
    """Issue #4B: ReprHighlighter never backtracks into broken partial tokens."""
    rh = ReprHighlighter()
    highlighted = rh(sample)
    assert highlighted.spans == expected_repr_spans
    _assert_no_mid_grapheme_spans(highlighted)


@pytest.mark.parametrize(
    "sample",
    [
        "1.2\ufe0f\u20e3",
        "1.23\ufe0f\u20e3",
        "1.2e3\ufe0f\u20e3",
        "1.2\u0301\u200d\U0001f525",
        "1.2\u200d\U0001f525",
    ],
)
def test_json_no_partial_number_backtracking_before_extenders(sample: str) -> None:
    """Issue #4B: JSONHighlighter never backtracks '1.2️⃣' into trailing-dot '1.'."""
    jh = JSONHighlighter()
    highlighted = jh(sample)
    assert highlighted.spans == []
    _assert_no_mid_grapheme_spans(highlighted)


def test_panel_fit_and_pretty_zwj_sequence_never_split_or_crop() -> None:
    """Issue #4C: ZWJ sequences like '1\\u200d🔥' stay intact in Panel.fit and Pretty."""
    zwj = "1\u200d\U0001f525"
    rh = ReprHighlighter()
    jh = JSONHighlighter()
    assert rh(zwj).spans == []
    assert jh(zwj).spans == []

    panel = Panel.fit(zwj, highlight=True, box=box.SQUARE)
    raw_lines = _render_raw_lines(panel, width=40)
    plain_lines = [ANSI_ESCAPE_RE.sub("", line) for line in raw_lines]

    assert len(raw_lines) == 3
    expected_width = cell_len(plain_lines[0])
    assert [cell_len(line) for line in plain_lines] == [expected_width] * 3
    assert zwj in plain_lines[1]
    assert zwj in raw_lines[1]
    for raw_line in raw_lines:
        _assert_no_mid_grapheme_ansi(raw_line)

    class _ReprZWJ:
        def __repr__(self) -> str:
            return f"X({zwj})"

    pretty_panel = Panel.fit(Pretty(_ReprZWJ()), box=box.SQUARE)
    p_raw_lines = _render_raw_lines(pretty_panel, width=40)
    p_plain_lines = [ANSI_ESCAPE_RE.sub("", line) for line in p_raw_lines]

    assert len(p_raw_lines) == 3
    p_width = cell_len(p_plain_lines[0])
    assert [cell_len(line) for line in p_plain_lines] == [p_width] * 3
    assert zwj in p_plain_lines[1]
    assert zwj in p_raw_lines[1]
    for raw_line in p_raw_lines:
        _assert_no_mid_grapheme_ansi(raw_line)


@pytest.mark.parametrize(
    "sample",
    [
        # ZWJ joiners before and after tokens
        "1\u200d\U0001f525",
        "a\u200d1",
        "1\u200d2",
        "a\u200dTrue",
        "a\u200df(",
        "0x1\u200d\U0001f525",
        "a=1\u200d\U0001f525",
        'a\u200db"k": 1',
        "1j\u200d\U0001f525",
        "(\u200d\U0001f525)",
        # Combining marks inside protected ZWJ / VS16 / keycap clusters
        "1\u0301\u200d\U0001f525",
        "a\u0301\u200d\U0001f525",
        "1\u0301\ufe0f",
        "1\u0301\u20e3",
        "a=1\u0301\u200d\U0001f525",
        "<foo\u0301\ufe0f>",
        # Skin-tone modifiers, Regional Indicator pairs, and Emoji Tag sequences
        "\u261d\U0001f3fd",
        "\U0001f44d\U0001f3fd",
        "<\u261d\U0001f3fd>",
        "x=\u261d\U0001f3fd",
        "\U0001f1fa\U0001f1f8",
        "\U0001f1e8\U0001f1f3",
        "<\U0001f1fa\U0001f1f8>",
        "\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f",
        "<\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f>",
    ],
)
def test_protected_emoji_sequences_never_split_graphemes_or_ansi(sample: str) -> None:
    """ZWJ, combined mark+emoji, skin-tone, RI, and tag sequences never split graphemes or ANSI."""
    for hl in (ReprHighlighter(), JSONHighlighter()):
        highlighted = hl(sample)
        _assert_no_mid_grapheme_spans(highlighted)
        for raw_line in _render_raw_lines(highlighted, width=80):
            _assert_no_mid_grapheme_ansi(raw_line)


def test_multiline_non_ascii_preserves_highlighting_across_control_chars() -> None:
    """Newlines and tabs remain valid highlight boundaries in non-ASCII multiline text."""
    json_payload = json.dumps(
        {"k": "你好", "badge": "1\ufe0f\u20e3", "n": 42},
        indent=4,
        ensure_ascii=False,
    )
    jtext = JSONHighlighter()(json_payload)
    j_pairs = {(jtext.plain[s.start : s.end], s.style) for s in jtext.spans}
    assert ("{", "json.brace") in j_pairs
    assert ("}", "json.brace") in j_pairs
    assert ('"k"', "json.key") in j_pairs
    assert ('"你好"', "json.str") in j_pairs
    assert ('"badge"', "json.key") in j_pairs
    assert ('"1\ufe0f\u20e3"', "json.str") in j_pairs
    assert ("42", "json.number") in j_pairs
    for line in json_payload.splitlines():
        line_text = JSONHighlighter()(line)
        _assert_no_mid_grapheme_spans(line_text)

    multiline = "你好\n1\n2\u0301\n3\t4\ufe0f\u20e3\n5\u200d\U0001f525\n"
    rtext = ReprHighlighter()(multiline)
    r_pairs = [(rtext.plain[s.start : s.end], s.style) for s in rtext.spans]
    assert r_pairs == [
        ("1", "repr.number"),
        ("2", "repr.number"),
        ("3", "repr.number"),
    ]


def test_regex_highlighter_preserves_existing_spans_and_protects_subclasses() -> None:
    """RegexHighlighter keeps pre-existing spans untouched and protects custom subclasses."""

    class _DigitHighlighter(RegexHighlighter):
        base_style: ClassVar[str] = "custom."
        highlights: ClassVar[Sequence[str]] = [r"(?P<digit>\d+)"]

    hl = _DigitHighlighter()
    assert hl("a 123 b").spans == [Span(2, 5, "custom.digit")]
    assert hl("1\u0301 2\ufe0f\u20e3 3\u200d\U0001f525 42").spans == [
        Span(0, 1, "custom.digit"),
        Span(11, 13, "custom.digit"),
    ]

    # Pre-existing span is preserved even if it was manually added before highlight().
    existing = Span(0, 1, "manual")
    text = Text("1\ufe0f\u20e3 99", spans=[existing])
    hl.highlight(text)
    assert text.spans == [existing, Span(4, 6, "custom.digit")]


@pytest.mark.parametrize(
    "sample, expected_spans",
    [
        (
            "foo=cafe\u0301",
            [
                Span(0, 3, "repr.attrib_name"),
                Span(4, 8, "repr.attrib_value"),
            ],
        ),
        (
            "/tmp/re\u0301sume\u0301.pdf",
            [
                Span(0, 5, "repr.path"),
                Span(5, 7, "repr.filename"),
            ],
        ),
        (
            "<cafe\u0301 x=1>",
            [
                Span(0, 1, "repr.tag_start"),
                Span(1, 5, "repr.tag_name"),
                Span(5, 10, "repr.tag_contents"),
                Span(10, 11, "repr.tag_end"),
                Span(7, 8, "repr.attrib_name"),
                Span(9, 10, "repr.attrib_value"),
                Span(9, 10, "repr.number"),
            ],
        ),
        (
            "https://example.com/e\u0301",
            [Span(0, 21, "repr.url")],
        ),
        (
            "name=\u0928\u092e\u0938\u094d\u0924\u0947",
            [
                Span(0, 4, "repr.attrib_name"),
                Span(5, 8, "repr.attrib_value"),
            ],
        ),
        (
            "name=\u0627\u0644\u0639\u0631\u0628\u064a\u0629\u064e",
            [
                Span(0, 4, "repr.attrib_name"),
                Span(5, 12, "repr.attrib_value"),
            ],
        ),
        (
            "name=\u0e01\u0e34\u0e49",
            [
                Span(0, 4, "repr.attrib_name"),
                Span(5, 6, "repr.attrib_value"),
            ],
        ),
        (
            "1.2\u0301",
            [Span(0, 3, "repr.number")],
        ),
        (
            "1.2.3.4\u0301",
            [Span(0, 7, "repr.ipv4")],
        ),
    ],
)
def test_repr_highlighter_preserves_nfd_indic_arabic_thai_combining_marks(
    sample: str, expected_spans: list[Span]
) -> None:
    """Ordinary combining marks (NFD Latin, Devanagari, Arabic, Thai) keep upstream main spans."""
    text = ReprHighlighter()(sample)
    assert text.spans == expected_spans


def test_custom_word_and_symbol_highlighters_distinguish_combining_marks_and_emoji(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom RegexHighlighter subclasses keep combining-mark matches and protect emoji clusters."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)

    class _WordHighlighter(RegexHighlighter):
        base_style: ClassVar[str] = "w."
        highlights: ClassVar[Sequence[str]] = [r"(?P<word>\w+)"]

    word_hl = _WordHighlighter()
    assert word_hl("cafe\u0301").spans == [Span(0, 4, "w.word")]
    assert word_hl("cafe\u0301 1\ufe0f\u20e3 a\u0301\u200d\U0001f525").spans == [
        Span(0, 4, "w.word")
    ]
    assert word_hl("a\u0301\ufe0f").spans == []

    class _SymbolHighlighter(RegexHighlighter):
        base_style: ClassVar[str] = "sym."
        highlights: ClassVar[Sequence[str]] = [
            r"(?P<hit>[\u261d\U0001f1fa\U0001f3f4])",
        ]

    sym_hl = _SymbolHighlighter()
    # Protected multi-codepoint emoji clusters drop mid-cluster spans under default Unicode version:
    assert sym_hl("\u261d\U0001f3fd").spans == []
    assert sym_hl("\U0001f1fa\U0001f1f8").spans == []
    assert (
        sym_hl(
            "\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f"
        ).spans
        == []
    )
    # Standalone single-codepoint symbols (not part of a multi-codepoint cluster) stay highlighted:
    assert sym_hl("\u261d \U0001f1fa \U0001f3f4").spans == [
        Span(0, 1, "sym.hit"),
        Span(2, 3, "sym.hit"),
        Span(4, 5, "sym.hit"),
    ]


@pytest.mark.parametrize(
    "unicode_version, skin_tone_spans, ri_spans",
    [
        ("4.1.0", [Span(0, 1, "sym.hit")], [Span(0, 1, "sym.hit")]),
        ("6.0.0", [Span(0, 1, "sym.hit")], []),
        ("7.0.0", [Span(0, 1, "sym.hit")], []),
        ("8.0.0", [], []),
        ("17.0.0", [], []),
    ],
)
def test_symbol_highlighter_respects_unicode_version_cluster_rules(
    monkeypatch: pytest.MonkeyPatch,
    unicode_version: str,
    skin_tone_spans: list[Span],
    ri_spans: list[Span],
) -> None:
    """Mid-grapheme filtering tracks version-gated skin-tone (8.0+) and RI (6.0+) clusters."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)

    class _SymbolHighlighter(RegexHighlighter):
        base_style: ClassVar[str] = "sym."
        highlights: ClassVar[Sequence[str]] = [
            r"(?P<hit>[\u261d\U0001f1fa\U0001f3f4])",
        ]

    sym_hl = _SymbolHighlighter()
    skin_text = sym_hl("\u261d\U0001f3fd")
    ri_text = sym_hl("\U0001f1fa\U0001f1f8")
    tag_text = sym_hl(
        "\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f"
    )
    assert skin_text.spans == skin_tone_spans
    assert ri_text.spans == ri_spans
    assert tag_text.spans == []
    _assert_no_mid_grapheme_spans(skin_text)
    _assert_no_mid_grapheme_spans(ri_text)
    _assert_no_mid_grapheme_spans(tag_text)
    assert sym_hl("\u261d \U0001f1fa \U0001f3f4").spans == [
        Span(0, 1, "sym.hit"),
        Span(2, 3, "sym.hit"),
        Span(4, 5, "sym.hit"),
    ]


def test_mixed_line_nfd_and_protected_emoji_per_cluster_filtering() -> None:
    """On a single line with both NFD/Indic text and protected emoji, filtering applies per cluster."""
    rh = ReprHighlighter()

    mixed_keycap = rh("foo=cafe\u0301 key=1\ufe0f\u20e3")
    assert mixed_keycap.spans == [
        Span(0, 3, "repr.attrib_name"),
        Span(4, 8, "repr.attrib_value"),
        Span(10, 13, "repr.attrib_name"),
    ]
    rendered_keycap = _render_raw_lines(mixed_keycap, width=80)[0]
    assert "1\ufe0f\u20e3" in rendered_keycap

    mixed_zwj = rh("foo=cafe\u0301 zwj=1\u200d\U0001f525")
    assert mixed_zwj.spans == [
        Span(0, 3, "repr.attrib_name"),
        Span(4, 8, "repr.attrib_value"),
        Span(10, 13, "repr.attrib_name"),
    ]
    rendered_zwj = _render_raw_lines(mixed_zwj, width=80)[0]
    assert "1\u200d\U0001f525" in rendered_zwj

    mixed_indic = rh("name=\u0928\u092e\u0938\u094d\u0924\u0947 step=2\ufe0f\u20e3")
    assert mixed_indic.spans == [
        Span(0, 4, "repr.attrib_name"),
        Span(5, 8, "repr.attrib_value"),
        Span(12, 16, "repr.attrib_name"),
    ]


def test_json_highlighter_nfd_indic_arabic_thai_vs_protected_emoji() -> None:
    """JSONHighlighter preserves NFD/Indic/Arabic/Thai keys/values/numbers while protecting emoji."""
    jh = JSONHighlighter()
    payload = (
        '{"cafe\u0301": "re\u0301sume\u0301", '
        '"\u0928\u092e\u0938\u094d\u0924\u0947": "\u0627\u0644\u0639\u0631\u0628\u064a\u0629\u064e", '
        '"th": "\u0e01\u0e34\u0e49", '
        '"n": 1\u0301, '
        '"kc": 2\ufe0f\u20e3, '
        '"zwj": 3\u200d\U0001f525}'
    )
    jtext = jh(payload)
    pairs = {(jtext.plain[s.start : s.end], s.style) for s in jtext.spans}
    assert ('"cafe\u0301"', "json.key") in pairs
    assert ('"re\u0301sume\u0301"', "json.str") in pairs
    assert ('"\u0928\u092e\u0938\u094d\u0924\u0947"', "json.key") in pairs
    assert ('"\u0627\u0644\u0639\u0631\u0628\u064a\u0629\u064e"', "json.str") in pairs
    assert ('"\u0e01\u0e34\u0e49"', "json.str") in pairs
    assert ("1", "json.number") in pairs
    assert ("2", "json.number") not in pairs
    assert ("3", "json.number") not in pairs

    rendered = _render_raw_lines(jtext, width=120)[0]
    assert "2\ufe0f\u20e3" in rendered
    assert "3\u200d\U0001f525" in rendered


@pytest.mark.parametrize(
    "sample, protected_token",
    [
        ("foo=cafe\u0301", None),
        ("/tmp/re\u0301sume\u0301.pdf", None),
        ("<cafe\u0301 x=1>", None),
        ("https://example.com/e\u0301", None),
        ("name=\u0928\u092e\u0938\u094d\u0924\u0947", None),
        ("name=\u0627\u0644\u0639\u0631\u0628\u064a\u0629\u064e", None),
        ("name=\u0e01\u0e34\u0e49", None),
        ("foo=cafe\u0301 key=1\ufe0f\u20e3", "1\ufe0f\u20e3"),
        ("foo=cafe\u0301 zwj=1\u200d\U0001f525", "1\u200d\U0001f525"),
    ],
)
def test_panel_fit_width_parity_on_nfd_indic_arabic_thai_and_emoji(
    sample: str, protected_token: str | None
) -> None:
    """Panel.fit with highlight=True matches highlight=False width on NFD/Indic/Arabic/Thai + emoji."""
    hl_raw = _render_raw_lines(
        Panel.fit(sample, highlight=True, box=box.SQUARE), width=80
    )
    plain_raw = _render_raw_lines(
        Panel.fit(sample, highlight=False, box=box.SQUARE), width=80
    )

    hl_plain = [ANSI_ESCAPE_RE.sub("", line) for line in hl_raw]
    unhl_plain = [ANSI_ESCAPE_RE.sub("", line) for line in plain_raw]

    assert len(hl_plain) == 3
    expected_width = cell_len(unhl_plain[0])
    assert [cell_len(line) for line in hl_plain] == [expected_width] * 3
    assert hl_plain == unhl_plain
    assert hl_raw[1] != plain_raw[1]
    if protected_token is not None:
        assert protected_token in hl_raw[1]


def test_panel_fit_nul_before_zwj_never_splits_or_crops() -> None:
    """Non-layout control chars like NUL before ZWJ keep the protected grapheme intact."""
    sample = "1\x00\u200d\U0001f525"
    assert ReprHighlighter()(sample).spans == []
    assert JSONHighlighter()(sample).spans == []

    hl_raw = _render_raw_lines(
        Panel.fit(sample, highlight=True, box=box.SQUARE), width=40
    )
    plain_raw = _render_raw_lines(
        Panel.fit(sample, highlight=False, box=box.SQUARE), width=40
    )
    assert hl_raw == plain_raw
    assert hl_raw[1] == f"│ {sample} │"


@pytest.mark.parametrize("indent", [None, 2])
def test_large_json_with_quoted_emoji_skips_split_graphemes(
    monkeypatch: pytest.MonkeyPatch, indent: int | None
) -> None:
    """Lazy O(1) boundary gating avoids calling split_graphemes when no span can split a grapheme."""
    calls = 0
    real_split_graphemes = split_graphemes

    def _counting_split_graphemes(
        text: str, unicode_version: str = "auto"
    ) -> tuple[list[tuple[int, int, int]], int]:
        nonlocal calls
        calls += 1
        return real_split_graphemes(text, unicode_version)

    monkeypatch.setattr(text_module, "split_graphemes", _counting_split_graphemes)

    data: dict[str, object] = {"badge": "1\ufe0f\u20e3", "zwj": "a\u200d\U0001f525"}
    for i in range(500):
        data[f"k_{i:05d}"] = i
    payload = json.dumps(data, ensure_ascii=False, indent=indent)

    highlighted = JSONHighlighter()(payload)
    assert calls == 0
    assert any(
        highlighted.plain[s.start : s.end] == '"1\ufe0f\u20e3"'
        and s.style == "json.str"
        for s in highlighted.spans
    )

    # When a span boundary actually touches a protected grapheme, split_graphemes runs and drops it.
    unquoted = JSONHighlighter()('{"kc": 1\ufe0f\u20e3}')
    assert calls > 0
    assert not any(
        unquoted.plain[s.start : s.end] == "1" and s.style == "json.number"
        for s in unquoted.spans
    )


@pytest.mark.parametrize(
    "sample, expected_spans",
    [
        (
            repr("D:\\项目\\"),
            [Span(0, 10, "repr.str")],
        ),
        (
            repr({"dir": "D:\\项目\\", "file": "配置.yaml"}),
            [
                Span(0, 1, "repr.brace"),
                Span(37, 38, "repr.brace"),
                Span(1, 6, "repr.str"),
                Span(8, 18, "repr.str"),
                Span(20, 26, "repr.str"),
                Span(28, 37, "repr.str"),
            ],
        ),
        (
            r'dir="D:\\项目\\" status="正常"',
            [
                Span(0, 3, "repr.attrib_name"),
                Span(4, 6, "repr.attrib_value"),
                Span(15, 21, "repr.attrib_name"),
                Span(22, 26, "repr.attrib_value"),
                Span(4, 14, "repr.str"),
                Span(22, 26, "repr.str"),
            ],
        ),
        (
            r"'''D:\\项目\\'''",
            [Span(0, 14, "repr.str")],
        ),
        (
            r'"""中文\\\\"""',
            [Span(0, 12, "repr.str")],
        ),
        (
            "'''a''b'''",
            [Span(0, 10, "repr.str")],
        ),
        (
            "'''a''''",
            [Span(0, 7, "repr.str")],
        ),
        (
            r"'''a\'b'''",
            [Span(0, 10, "repr.str")],
        ),
        (
            r"'''a\'''",
            [Span(0, 2, "repr.str"), Span(2, 7, "repr.str")],
        ),
        (
            r"b'D:\\'",
            [Span(0, 7, "repr.str")],
        ),
        (
            r'b"D:\\"',
            [Span(0, 7, "repr.str")],
        ),
        (
            r"b'''D:\\'''",
            [Span(0, 11, "repr.str")],
        ),
        (
            r'b"""D:\\"""',
            [Span(0, 11, "repr.str")],
        ),
        (
            r"\'foo'",
            [],
        ),
        (
            "it's no 'string'",
            [Span(8, 16, "repr.str")],
        ),
        (
            r"'D:\'",
            [],
        ),
        (
            r"'D:\\\'",
            [],
        ),
        (
            r"'D:\\\\'",
            [Span(0, 8, "repr.str")],
        ),
    ],
)
def test_repr_highlighter_escaped_backslash_strings(
    sample: str, expected_spans: list[Span]
) -> None:
    """ReprHighlighter handles strings ending in escaped backslashes without bleed or drop."""
    text = ReprHighlighter()(sample)
    assert text.spans == expected_spans


@pytest.mark.parametrize(
    "sample",
    [
        "'" + "a" * 100_000 + "'",
        '"' + "中" * 100_000 + '"',
        "'" + "\\\\" * 25_000 + "'",
        "'''" + "a" * 100_000 + "'''",
        "'''" + "'a" * 5_000 + "'''",
    ],
)
def test_repr_highlighter_large_string_stack_safe_and_fast(sample: str) -> None:
    """Unrolled string regex handles 100 KB strings in linear time without SRE stack blowup."""
    rh = ReprHighlighter()
    t0 = time.perf_counter()
    text = rh(sample)
    elapsed = time.perf_counter() - t0

    assert text.spans == [Span(0, len(sample), "repr.str")]
    assert elapsed < 0.5, f"ReprHighlighter too slow on large string ({elapsed:.3f}s)"


@pytest.mark.parametrize(
    "sample, expected_spans",
    [
        (
            "<foo>",
            [
                Span(0, 1, "repr.tag_start"),
                Span(1, 4, "repr.tag_name"),
                Span(4, 5, "repr.tag_end"),
            ],
        ),
        (
            "<foo: <bar: 23>>",
            [
                Span(0, 1, "repr.tag_start"),
                Span(1, 5, "repr.tag_name"),
                Span(5, 15, "repr.tag_contents"),
                Span(15, 16, "repr.tag_end"),
                Span(12, 14, "repr.number"),
            ],
        ),
        (
            "<a>b>",
            [
                Span(0, 1, "repr.tag_start"),
                Span(1, 2, "repr.tag_name"),
                Span(2, 4, "repr.tag_contents"),
                Span(4, 5, "repr.tag_end"),
            ],
        ),
        (
            "<>",
            [
                Span(0, 1, "repr.tag_start"),
                Span(1, 2, "repr.tag_end"),
            ],
        ),
        (
            "<1\ufe0f\u20e3>",
            [
                Span(0, 1, "repr.tag_start"),
                Span(4, 5, "repr.tag_end"),
            ],
        ),
        (
            "foo.bar(1)",
            [
                Span(7, 8, "repr.brace"),
                Span(9, 10, "repr.brace"),
                Span(0, 7, "repr.call"),
                Span(8, 9, "repr.number"),
            ],
        ),
        (
            "中文函数(参数)",
            [
                Span(4, 5, "repr.brace"),
                Span(7, 8, "repr.brace"),
                Span(0, 4, "repr.call"),
            ],
        ),
        (
            "(1, 2)",
            [
                Span(0, 1, "repr.brace"),
                Span(5, 6, "repr.brace"),
                Span(1, 2, "repr.number"),
                Span(4, 5, "repr.number"),
            ],
        ),
        (
            "foo((bar))",
            [
                Span(3, 4, "repr.brace"),
                Span(4, 5, "repr.brace"),
                Span(8, 9, "repr.brace"),
                Span(9, 10, "repr.brace"),
                Span(0, 3, "repr.call"),
            ],
        ),
        (
            "...()",
            [
                Span(3, 4, "repr.brace"),
                Span(4, 5, "repr.brace"),
                Span(0, 3, "repr.call"),
            ],
        ),
    ],
)
def test_repr_highlighter_tag_and_call_exact_spans(
    sample: str, expected_spans: list[Span]
) -> None:
    """Non-backtracking tag and call patterns preserve exact match spans."""
    text = ReprHighlighter()(sample)
    assert text.spans == expected_spans
    _assert_no_mid_grapheme_spans(text)


@pytest.mark.parametrize(
    "case_id, payload",
    [
        ("cjk_40k", "中" * 40_000),
        ("hex_40k", "deadbeef" * 5_000),
        ("tag_40k", "<" + "中" * 40_000),
        ("unclosed_triple_5k", "'''" + "'a" * 5_000),
    ],
)
def test_repr_highlighter_linear_time_no_redos(case_id: str, payload: str) -> None:
    """ReprHighlighter tag, call, and string regexes scale linearly without quadratic ReDoS."""
    rh = ReprHighlighter()
    t0 = time.perf_counter()
    text = rh(payload)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.5, f"{case_id} took {elapsed:.3f}s (expected < 0.5s)"
    _assert_no_mid_grapheme_spans(text)
