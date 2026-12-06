"""Regression tests for Text truncation, wrapping, padding, cropping, and tab expansion."""

from __future__ import annotations

import io
import re
from collections.abc import Iterable, Iterator, Mapping
from typing import cast

import pytest

import rich._wrap as rich_wrap
import rich.cells as rich_cells
import rich.console as rich_console
import rich.containers as rich_containers
import rich.control as rich_control
import rich.text as rich_text
from rich import box
from rich._unicode_data import _resolve_version as _resolve_unicode_version
from rich._unicode_data._versions import VERSIONS as UNICODE_VERSIONS
from rich._wrap import divide_line
from rich.align import AlignMethod
from rich.cells import cell_len, split_graphemes
from rich.console import Console, ConsoleOptions, JustifyMethod, OverflowMethod
from rich.containers import Lines
from rich.control import _CONTROL_STRIP_TRANSLATE, strip_control_codes
from rich.highlighter import ISO8601Highlighter, NullHighlighter, ReprHighlighter
from rich.measure import Measurement
from rich.panel import Panel
from rich.pretty import Pretty
from rich.segment import Segment
from rich.style import Style, StyleType
from rich.styled import Styled
from rich.table import Table
from rich.text import Span, Text, _compile_named_groups
from rich.theme import Theme


def _make_console(width: int = 20, *, tab_size: int = 8) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=25,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        tab_size=tab_size,
        _environ={},
    )


@pytest.mark.parametrize("sample", ["hello", "你好世界", "🚀👩\u200d🔧🇺🇸"])
@pytest.mark.parametrize("max_width", [0, -1, -5])
@pytest.mark.parametrize("overflow", ["crop", "fold", "ellipsis"])
@pytest.mark.parametrize("pad", [True, False])
def test_truncate_non_positive_width_clears_text_and_spans(
    sample: str, max_width: int, overflow: OverflowMethod, pad: bool
) -> None:
    """truncate(max_width <= 0) clears both plain text and spans for crop/fold/ellipsis."""
    text = Text(sample, spans=[Span(0, len(sample), "bold red")])
    text.truncate(max_width, overflow=overflow, pad=pad)
    assert text.plain == ""
    assert len(text) == 0
    assert text.spans == []


@pytest.mark.parametrize("sample", ["hello", "你好世界", "🚀👩\u200d🔧🇺🇸"])
@pytest.mark.parametrize("max_width", [0, -1, -5])
@pytest.mark.parametrize("pad", [True, False])
def test_truncate_ignore_overflow_preserves_text_and_spans(
    sample: str, max_width: int, pad: bool
) -> None:
    """truncate with overflow='ignore' leaves text and spans untouched even for max_width <= 0."""
    orig_span = Span(0, len(sample), "cyan")
    text = Text(sample, spans=[orig_span], overflow="ignore")
    text.truncate(max_width, pad=pad)
    assert text.plain == sample
    assert len(text) == len(sample)
    assert text.spans == [orig_span]


@pytest.mark.parametrize(
    "sample",
    [
        "hello world foo bar",
        "简体中文测试 日本語テキスト 🚀👩\u200d🔧",
        "第一行 中文\n第二行 English 🔥",
    ],
)
def test_wrap_honors_instance_overflow_ignore(sample: str) -> None:
    """Text(..., overflow='ignore').wrap(console, width) keeps lines unwrapped & untruncated."""
    console = _make_console(width=6)
    text = Text(sample, overflow="ignore")
    lines = text.wrap(console, 6)
    assert [line.plain for line in lines] == sample.split("\n")


@pytest.mark.parametrize("count", [0, -1, -5])
def test_pad_methods_non_positive_count_are_noops(count: int) -> None:
    """pad, pad_left, and pad_right with count <= 0 never modify text or shift spans negative."""
    orig_spans = [Span(0, 2, "bold"), Span(2, 4, "green")]
    for method_name in ("pad", "pad_left", "pad_right"):
        text = Text("你好ab", spans=list(orig_spans))
        getattr(text, method_name)(count)
        assert text.plain == "你好ab"
        assert len(text) == 4
        assert text.spans == orig_spans
        assert all(span.start >= 0 and span.end >= span.start for span in text.spans)


@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize("target_width", [0, 1, 2, 4])
def test_align_overflow_ignore_smaller_width_preserves_non_negative_spans(
    align: AlignMethod, target_width: int
) -> None:
    """align() on overflow='ignore' text wider than target width never shifts spans negative."""
    orig_spans = [Span(0, 2, "bold"), Span(2, 5, "magenta")]
    text = Text("你好🚀ab", spans=list(orig_spans), overflow="ignore")
    text.align(align, target_width)
    assert text.plain == "你好🚀ab"
    assert len(text) == len(text.plain)
    assert text.spans == orig_spans
    assert all(span.start >= 0 for span in text.spans)


@pytest.mark.parametrize("amount", [0, -1, -5])
def test_right_crop_non_positive_amount_is_noop(amount: int) -> None:
    """right_crop with amount <= 0 leaves text, length, and spans unchanged."""
    orig_spans = [Span(0, 2, "red"), Span(1, 4, "bold")]
    text = Text("中文ab", spans=list(orig_spans))
    text.right_crop(amount)
    assert text.plain == "中文ab"
    assert len(text) == len(text.plain) == 4
    assert text.spans == orig_spans


@pytest.mark.parametrize("amount", [1, 2, 4, 5, 20])
def test_right_crop_trims_and_overcrops_safely(amount: int) -> None:
    """right_crop preserves len(text) == len(text.plain) and trims/drops spans cleanly."""
    text = Text(
        "中文a🚀", spans=[Span(0, 2, "red"), Span(1, 4, "bold"), Span(3, 4, "blue")]
    )
    expected_len = max(0, 4 - amount)
    text.right_crop(amount)
    assert text.plain == "中文a🚀"[:expected_len]
    assert len(text) == len(text.plain) == expected_len
    for span in text.spans:
        assert 0 <= span.start < span.end <= expected_len


@pytest.mark.parametrize("tab_size", [0, -1, -4])
def test_expand_tabs_non_positive_tab_size_strips_tabs_preserving_spans(
    tab_size: int,
) -> None:
    """expand_tabs(tab_size <= 0) strips tabs without ZeroDivisionError and preserves styling."""
    text = Text(
        "中文\tテスト\tOK",
        spans=[Span(0, 2, "bold"), Span(3, 6, "cyan"), Span(7, 9, "green")],
    )
    text.expand_tabs(tab_size)
    assert "\t" not in text.plain
    assert text.plain == "中文テストOK"
    assert len(text) == len(text.plain)
    # Styled slices stay attached to the exact original tokens
    styled_slices = [(text.plain[s.start : s.end], s.style) for s in text.spans]
    assert ("中文", "bold") in styled_slices
    assert ("テスト", "cyan") in styled_slices
    assert ("OK", "green") in styled_slices


@pytest.mark.parametrize("text", ["hello", "中文", "あいうえ 123"])
@pytest.mark.parametrize("width", [0, -1, -5])
@pytest.mark.parametrize("fold", [True, False])
def test_divide_line_non_positive_width_returns_empty(
    text: str, width: int, fold: bool
) -> None:
    """divide_line with width <= 0 returns [] cleanly for both fold=True and fold=False."""
    assert divide_line(text, width, fold=fold) == []


def test_wrap_zero_width_returns_single_empty_line() -> None:
    """Text.wrap at width=0 returns a single empty Text line without crashing."""
    console = _make_console(width=10)
    lines = Text("hello").wrap(console, 0)
    assert [line.plain for line in lines] == [""]


@pytest.mark.parametrize(
    "sample,width,expected",
    [
        ("あいうえ 123", 4, ["あい", "うえ", "123"]),
        ("あいうえ   1234", 4, ["あい", "うえ", "1234"]),
        ("あいうえ\u3000123", 4, ["あい", "うえ", "123"]),
        ("12345678   1234", 4, ["1234", "5678", "1234"]),
        ("123456 78", 4, ["1234", "56 ", "78"]),
        ("あいう\u3000a", 4, ["あい", "う\u3000", "a"]),
    ],
)
def test_wrap_folded_word_with_trailing_whitespace_no_leading_space_or_blank_line(
    sample: str, width: int, expected: list[str]
) -> None:
    """Folding a long word followed by ASCII or fullwidth whitespace avoids leading spaces & blank lines."""
    console = _make_console(width=width)
    lines = Text(sample).wrap(console, width, overflow="fold")
    assert [line.plain for line in lines] == expected


@pytest.mark.parametrize(
    "sample,expected_min,expected_max",
    [
        ("中文\t测试", 4, 12),
        ("中\t文", 2, 10),
        ("\t中文", 4, 12),
        ("简体中文\t测试", 8, 20),
        ("🚀\t测试", 4, 12),
        ("短行\n北京节点\tauth-api\t正常", 8, 36),
    ],
)
def test_measure_expands_tabs_with_cell_widths(
    sample: str, expected_min: int, expected_max: int
) -> None:
    """Text.__rich_measure__ accounts for cell-aware tab stops rather than treating '\\t' as width 0."""
    console = _make_console(width=60)
    text = Text(sample)
    measurement = console.measure(text)
    assert measurement == Measurement(expected_min, expected_max)

    expanded = text.copy()
    expanded.expand_tabs(console.tab_size)
    expanded_max = max(cell_len(line) for line in expanded.plain.splitlines())
    assert measurement.maximum == expanded_max


@pytest.mark.parametrize(
    "sample,text_tab_size,console_tab_size,expected_max",
    [
        ("你好\t世界", 4, 8, 12),
        ("中\t文", 4, 8, 6),
        ("中\t文", None, 4, 6),
        ("中\t文", None, 8, 10),
        ("a\t测试", 4, 8, 8),
        ("a\t测试", None, 8, 12),
    ],
)
def test_measure_respects_custom_and_console_tab_size(
    sample: str,
    text_tab_size: int | None,
    console_tab_size: int,
    expected_max: int,
) -> None:
    """Text.__rich_measure__ honors Text.tab_size over Console.tab_size and matches expand_tabs."""
    console = _make_console(width=60, tab_size=console_tab_size)
    text = Text(sample, tab_size=text_tab_size)
    measurement = console.measure(text)
    assert measurement.maximum == expected_max

    effective_tab_size = console.tab_size if text_tab_size is None else text_tab_size
    expanded = text.copy()
    expanded.expand_tabs(effective_tab_size)
    assert measurement.maximum == cell_len(expanded.plain)


def test_table_with_cjk_tab_cells_renders_single_line_aligned_rows() -> None:
    """Normal-width Table allocates tab-expanded column widths so CJK+tab rows do not shatter."""
    console = _make_console(width=60)
    table = Table(box=box.SQUARE, expand=False)
    table.add_column("项目")
    table.add_column("说明")
    table.add_row("A", "状态\t正常")
    table.add_row("B", "北京节点\tauth-api\t正常")

    console.print(table)
    lines = console.export_text(styles=False).splitlines()

    # top + header + divider + row A + row B + bottom (strictly single-line rows)
    assert len(lines) == 6
    assert "状态    正常" in lines[3]
    assert "北京节点        auth-api        正常" in lines[4]

    table_width = cell_len(lines[0])
    assert table_width <= 60
    assert all(cell_len(line) == table_width for line in lines)


@pytest.mark.parametrize(
    "sample,expected_plain,expected_width",
    [
        ("a\tb", "ab", 2),
        ("中文\t测试", "中文测试", 8),
        ("\u2764\t\ufe0f", "\u2764\ufe0f", 2),
        ("\u261d\t\U0001f3fd", "\u261d\U0001f3fd", 2),
        ("👩\u200d\t🔧", "👩\u200d🔧", 2),
    ],
)
def test_text_tab_size_zero_measure_and_render_parity(
    sample: str, expected_plain: str, expected_width: int
) -> None:
    """Text(..., tab_size=0) strips tabs in both __rich_measure__ and __rich_console__ (not or 8)."""
    text = Text(sample, tab_size=0)

    console = _make_console(width=40)
    assert console.measure(text) == Measurement(expected_width, expected_width)
    rendered = "".join(segment.text for segment in console.render(text)).splitlines()
    assert rendered == [expected_plain]

    table_console = _make_console(width=40)
    table = Table(box=box.SQUARE, expand=False)
    table.add_column("Col")
    table.add_row(Text(sample, tab_size=0))
    table_console.print(table)
    lines = table_console.export_text(styles=False).splitlines()
    assert len(lines) == 5
    expected_inner = max(cell_len("Col"), expected_width)
    assert cell_len(lines[0]) == expected_inner + 4
    assert lines[3].strip("│ ") == expected_plain
    assert all(cell_len(line) == cell_len(lines[0]) for line in lines)


def test_console_tab_size_zero_with_text_tab_size_none() -> None:
    """Console(tab_size=0) with Text(..., tab_size=None) measures and renders stripped tabs."""
    console = _make_console(width=40, tab_size=0)
    text = Text("中文\t测试", tab_size=None)

    assert console.measure(text) == Measurement(8, 8)
    console.print(text)
    assert console.export_text(styles=False).splitlines() == ["中文测试"]


@pytest.mark.parametrize(
    "sample,text_tab_size,expected_plain,expected_max",
    [
        ("中文\t测试", 4, "中文    测试", 12),
        ("中文\t测试", None, "中文    测试", 12),
        ("中\t测试", 4, "中  测试", 8),
        ("中\t测试", None, "中      测试", 12),
    ],
)
def test_text_positive_and_default_tab_size_non_regression(
    sample: str,
    text_tab_size: int | None,
    expected_plain: str,
    expected_max: int,
) -> None:
    """Positive Text.tab_size and default Console(tab_size=8) continue expanding tabs consistently."""
    console = _make_console(width=40, tab_size=8)
    text = Text(sample, tab_size=text_tab_size)

    assert console.measure(text).maximum == expected_max
    rendered = "".join(segment.text for segment in console.render(text)).splitlines()
    assert rendered == [expected_plain]


def _render_via_full_wrap_path(
    text: Text,
    console: Console,
    width: int,
    *,
    justify: JustifyMethod = "left",
    overflow: OverflowMethod = "fold",
) -> list[Segment]:
    """Reference output via Text.wrap() + Text.render() bypassing any __rich_console__ fast path."""
    tab_size = console.tab_size if text.tab_size is None else text.tab_size
    lines = text.wrap(
        console,
        width,
        justify=justify,
        overflow=overflow,
        tab_size=tab_size,
    )
    return list(Text("\n").join(lines).render(console, end=text.end))


def test_text_fast_path_rejects_ansi_escape_sequences() -> None:
    """Text.__rich_console__ rejects ANSI escape codes from the printable-ASCII fast path."""
    console = _make_console(width=20)
    text = Text("\x1b[31mhi\x1b[0m", end="")
    opts = console.options.update(width=20, justify="left", overflow="fold")

    rendered = list(console.render(text, opts))
    expected = _render_via_full_wrap_path(text, console, 20, justify="left")
    assert rendered == expected
    # '\x1b' has cell_len 0, so full path pads to exact cell_len 20 (11 spaces, not 9)
    assert cell_len("".join(seg.text for seg in rendered)) == 20
    assert rendered[0].text.endswith(" " * 11)


def test_text_fast_path_rejects_tab_characters() -> None:
    """Text.__rich_console__ rejects tabs from the printable-ASCII fast path and expands them."""
    console = _make_console(width=12, tab_size=8)
    text = Text("a\tb", end="")
    opts = console.options.update(width=12, justify="left", overflow="fold")

    rendered = list(console.render(text, opts))
    expected = _render_via_full_wrap_path(text, console, 12, justify="left")
    assert rendered == expected
    joined = "".join(seg.text for seg in rendered)
    assert "\t" not in joined
    assert joined == "a       b   "
    assert cell_len(joined) == 12


@pytest.mark.parametrize(
    "sample,expected_cell_len",
    [
        ("a\u200bb", 2),  # ZWSP
        ("a\u200db", 1),  # ZWJ
        ("e\u0301", 1),  # combining acute
        ("a\x00b", 2),  # NUL
    ],
)
def test_text_fast_path_rejects_zero_width_and_combining_chars(
    sample: str, expected_cell_len: int
) -> None:
    """Text.__rich_console__ rejects zero-width/combining/NUL chars so padding uses cell_len."""
    console = _make_console(width=10)
    text = Text(sample, end="")
    opts = console.options.update(width=10, justify="left", overflow="fold")

    rendered = list(console.render(text, opts))
    expected = _render_via_full_wrap_path(text, console, 10, justify="left")
    assert rendered == expected
    joined = "".join(seg.text for seg in rendered)
    assert cell_len(joined) == 10
    assert joined == sample + " " * (10 - expected_cell_len)


def test_text_fast_path_rejects_styled_and_spanned_text() -> None:
    """Text.__rich_console__ rejects styled or spanned ASCII Text from the unstyled fast path."""
    console = _make_console(width=10)
    opts = console.options.update(width=10, justify="left", overflow="fold")

    styled = Text("hello", style="red", end="")
    rendered_styled = list(console.render(styled, opts))
    assert rendered_styled == _render_via_full_wrap_path(styled, console, 10)
    assert rendered_styled == [Segment("hello     ", Style(color="red"))]

    spanned = Text("hello", spans=[Span(0, 2, "bold")], end="")
    rendered_spanned = list(console.render(spanned, opts))
    assert rendered_spanned == _render_via_full_wrap_path(spanned, console, 10)
    assert rendered_spanned == [
        Segment("he", Style(bold=True)),
        Segment("llo     ", Style.null()),
    ]


@pytest.mark.parametrize(
    "overflow,expected_lines",
    [
        ("fold", ["abcde", "fghij"]),
        ("crop", ["abcde"]),
        ("ellipsis", ["abcd…"]),
    ],
)
def test_text_fast_path_rejects_overflowing_text(
    overflow: OverflowMethod, expected_lines: list[str]
) -> None:
    """Text.__rich_console__ rejects strings with len(plain) > max_width and applies overflow."""
    console = _make_console(width=5)
    text = Text("abcdefghij", end="")
    opts = console.options.update(width=5, justify="left", overflow=overflow)

    rendered = list(console.render(text, opts))
    expected = _render_via_full_wrap_path(
        text, console, 5, justify="left", overflow=overflow
    )
    assert rendered == expected
    assert "".join(seg.text for seg in rendered).splitlines() == expected_lines


class _DuckMatch:
    """Minimal duck-typed match implementing .span() and .groupdict()."""

    def __init__(self, wrapped: re.Match[str]) -> None:
        self._wrapped = wrapped

    def span(self, group: int | str = 0) -> tuple[int, int]:
        return self._wrapped.span(group)

    def groupdict(self) -> dict[str, str | None]:
        return self._wrapped.groupdict()


class _UnhashableDuckRegex:
    """Unhashable custom regex WITHOUT .groupindex, implementing only .finditer()."""

    def __init__(self, pattern: str) -> None:
        self._compiled = re.compile(pattern)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _UnhashableDuckRegex) and (
            self._compiled.pattern == other._compiled.pattern
        )

    def finditer(self, string: str) -> Iterator[_DuckMatch]:
        for match in self._compiled.finditer(string):
            yield _DuckMatch(match)


class _UnhashableDuckRegexWithGroupindex(_UnhashableDuckRegex):
    """Unhashable custom regex WITH .groupindex mapping."""

    @property
    def groupindex(self) -> dict[str, int]:
        return dict(self._compiled.groupindex)


def _reference_highlight_regex_spans(
    plain: str,
    pattern: re.Pattern[str],
    *,
    style_prefix: str = "",
) -> tuple[int, list[Span]]:
    """Reference pre-OPT-5c highlight_regex groupdict() logic for parity assertions."""
    count = 0
    spans: list[Span] = []
    for match in pattern.finditer(plain):
        count += 1
        for name in match.groupdict().keys():
            start, end = match.span(name)
            if start != -1 and end > start:
                spans.append(Span(start, end, f"{style_prefix}{name}"))
    return count, spans


def test_highlight_regex_groupless_patterns_do_not_pollute_or_evict_cache() -> None:
    """Group-less str / re.Pattern calls neither pollute nor evict _compile_named_groups."""
    _compile_named_groups.cache_clear()
    assert _compile_named_groups.cache_info().currsize == 0

    named_pattern = re.compile(r"(?P<key>\w+)=(?P<val>\d+)")
    t1 = Text("alpha=42 beta=99")
    assert t1.highlight_regex(named_pattern, style_prefix="kv.") == 2
    assert t1.spans == [
        Span(0, 5, "kv.key"),
        Span(6, 8, "kv.val"),
        Span(9, 13, "kv.key"),
        Span(14, 16, "kv.val"),
    ]

    info_after_named = _compile_named_groups.cache_info()
    assert info_after_named.currsize == 1
    assert info_after_named.misses == 1

    # 300 (> maxsize=256) distinct group-less str and re.Pattern calls
    for i in range(300):
        word = f"word{i}"
        groupless: str | re.Pattern[str] = (
            rf"\b{word}\b" if i % 2 == 0 else re.compile(rf"\b{word}\b")
        )
        sample = Text(f"pre {word} post")
        assert sample.highlight_regex(groupless, "bold") == 1
        assert sample.spans == [Span(4, 4 + len(word), "bold")]

    info_after_groupless = _compile_named_groups.cache_info()
    assert info_after_groupless.currsize == 1
    assert info_after_groupless.misses == info_after_named.misses

    # Re-highlighting the named-group pattern must be a cache HIT (0 new misses)
    t2 = Text("gamma=7")
    assert t2.highlight_regex(named_pattern, style_prefix="kv.") == 1
    assert t2.spans == [Span(0, 5, "kv.key"), Span(6, 7, "kv.val")]
    info_after_rehit = _compile_named_groups.cache_info()
    assert info_after_rehit.currsize == 1
    assert info_after_rehit.misses == info_after_named.misses
    assert info_after_rehit.hits == info_after_named.hits + 1


def test_highlight_regex_unhashable_duck_typed_regex_without_groupindex() -> None:
    """Unhashable custom regexes without (or with) .groupindex highlight cleanly via groupdict()."""
    pattern_src = r"(?P<empty>)(?P<key>\w+)=(?P<val>\d+)(?P<opt>!\w+)?"
    duck_no_gi = _UnhashableDuckRegex(pattern_src)
    duck_with_gi = _UnhashableDuckRegexWithGroupindex(pattern_src)

    assert _UnhashableDuckRegex.__hash__ is None
    assert not hasattr(duck_no_gi, "groupindex")
    with pytest.raises(TypeError):
        hash(duck_no_gi)
    with pytest.raises(TypeError):
        hash(duck_with_gi)

    for duck in (duck_no_gi, duck_with_gi):
        text = Text("a=1 b=22!ok")
        count = text.highlight_regex(
            cast("re.Pattern[str]", duck),
            style="underline",
            style_prefix="duck.",
        )
        assert count == 2
        assert text.spans == [
            Span(0, 3, "underline"),
            Span(0, 1, "duck.key"),
            Span(2, 3, "duck.val"),
            Span(4, 11, "underline"),
            Span(4, 5, "duck.key"),
            Span(6, 8, "duck.val"),
            Span(8, 11, "duck.opt"),
        ]


def test_highlight_regex_multi_group_ordering_and_nested_groups_parity() -> None:
    """Multi-group ordering and nested/overlapping highlighter groups match groupdict() parity."""
    # Multi-group ordering with interleaved unnamed group, optional group, and CJK text
    multi_pattern = re.compile(
        r"(?P<first>[a-z]+)-(\d+)-(?P<opt>[A-Z]+)?(?P<second>[\u4e00-\u9fff]+)"
    )
    sample_plain = "abc-12-中文 def-34-OK世界"
    expected_count, expected_spans = _reference_highlight_regex_spans(
        sample_plain, multi_pattern, style_prefix="m."
    )
    t_multi = Text(sample_plain)
    assert t_multi.highlight_regex(multi_pattern, style_prefix="m.") == expected_count
    assert t_multi.spans == expected_spans
    assert t_multi.spans == [
        Span(0, 3, "m.first"),
        Span(7, 9, "m.second"),
        Span(10, 13, "m.first"),
        Span(17, 19, "m.opt"),
        Span(19, 21, "m.second"),
    ]

    # ISO8601Highlighter nested/overlapping named groups parity (anchored full-line patterns)
    iso_hl = ISO8601Highlighter()
    for iso_plain in (
        "2026-11-28T02:30:39+08:00",
        "2026-11-28 02:30:39",
        "2026-W48-6",
    ):
        iso_actual = Text(iso_plain)
        iso_hl.highlight(iso_actual)
        iso_expected_spans: list[Span] = []
        for raw_re in iso_hl.highlights:
            _, pat_spans = _reference_highlight_regex_spans(
                iso_plain, re.compile(raw_re), style_prefix=iso_hl.base_style
            )
            iso_expected_spans.extend(pat_spans)
        assert iso_actual.spans == iso_expected_spans
        assert any(s.style == "iso8601.date" for s in iso_actual.spans)
        assert any(s.style == "iso8601.year" for s in iso_actual.spans)

    # Specifically verify nested date/time/timezone overlap on full timestamp
    ts_text = Text("2026-11-28T02:30:39+08:00")
    iso_hl.highlight(ts_text)
    assert any(s.style == "iso8601.time" for s in ts_text.spans)
    assert any(s.style == "iso8601.timezone" for s in ts_text.spans)

    # ReprHighlighter nested/overlapping named groups parity (incl. wide CJK/emoji)
    repr_hl = ReprHighlighter()
    repr_plain = (
        "User(id=42, ok=True, ip='192.168.1.1', "
        "url='https://example.com/path', "
        "uuid=123e4567-e89b-12d3-a456-426614174000, label='简体中文🚀')"
    )
    repr_actual = Text(repr_plain)
    repr_hl.highlight(repr_actual)
    repr_expected_spans: list[Span] = []
    for raw_re in repr_hl.highlights:
        _, pat_spans = _reference_highlight_regex_spans(
            repr_plain, re.compile(raw_re), style_prefix=repr_hl.base_style
        )
        repr_expected_spans.extend(pat_spans)
    assert repr_actual.spans == repr_expected_spans
    assert len(repr_actual.spans) > 0


def test_highlight_regex_zero_named_group_count_callable_style_and_empty_groups() -> (
    None
):
    """Zero-named-group count with style=None, callable style hooks, and empty-match groups stay exact."""
    # 1. Zero named groups with style=None must still return exact match count
    t_count_str = Text("one 11 two 222 three 3333")
    assert t_count_str.highlight_regex(r"\d+", style=None) == 3
    assert t_count_str.spans == []

    t_count_pat = Text("one 11 two 222 three 3333")
    assert t_count_pat.highlight_regex(re.compile(r"(\d+)"), style=None) == 3
    assert t_count_pat.spans == []

    t_no_match = Text("no digits here")
    assert t_no_match.highlight_regex(r"\d+", style=None) == 0
    assert t_no_match.spans == []

    # 2. Callable style returning Style | None (both group-less and named-group patterns)
    seen: list[str] = []

    def style_fn(matched: str) -> Style | None:
        seen.append(matched)
        if matched.startswith("ERR"):
            return Style(color="red", bold=True)
        return None

    t_call_plain = Text("ERR:500 OK:200 ERR:404")
    assert t_call_plain.highlight_regex(r"(?:ERR|OK):\d+", style=style_fn) == 3
    assert seen == ["ERR:500", "OK:200", "ERR:404"]
    assert t_call_plain.spans == [
        Span(0, 7, Style(color="red", bold=True)),
        Span(15, 22, Style(color="red", bold=True)),
    ]

    seen.clear()
    t_call_named = Text("ERR:500 OK:200")
    assert (
        t_call_named.highlight_regex(
            r"(?P<level>ERR|OK):(?P<code>\d+)", style=style_fn, style_prefix="log."
        )
        == 2
    )
    assert seen == ["ERR:500", "OK:200"]
    assert t_call_named.spans == [
        Span(0, 7, Style(color="red", bold=True)),
        Span(0, 3, "log.level"),
        Span(4, 7, "log.code"),
        Span(8, 10, "log.level"),
        Span(11, 14, "log.code"),
    ]

    # 3. Empty-match named groups (?P<empty>) emit zero spans
    t_empty_only = Text("abc")
    assert t_empty_only.highlight_regex(r"(?P<empty>)", style="red") == 4
    assert t_empty_only.spans == []

    t_empty_with_word = Text("hello world")
    assert (
        t_empty_with_word.highlight_regex(
            r"(?P<empty>)(?P<word>\w+)", style_prefix="p."
        )
        == 2
    )
    assert t_empty_with_word.spans == [
        Span(0, 5, "p.word"),
        Span(6, 11, "p.word"),
    ]

    t_maybe_empty = Text("abc 12def")
    assert t_maybe_empty.highlight_regex(r"(?P<maybe>\d*)(?P<letter>[a-z]+)") == 2
    assert t_maybe_empty.spans == [
        Span(0, 3, "letter"),
        Span(4, 6, "maybe"),
        Span(6, 9, "letter"),
    ]


class _UnmatchedSentinelDuckMatch:
    """Duck-typed match returning caller-specified (start, end) spans per group."""

    def __init__(
        self,
        group_spans: dict[str, tuple[int, int]],
        whole_span: tuple[int, int],
    ) -> None:
        self._group_spans = group_spans
        self._ordered_spans = tuple(group_spans.values())
        self._whole_span = whole_span

    def span(self, group: int | str = 0) -> tuple[int, int]:
        if isinstance(group, str):
            return self._group_spans[group]
        if group == 0:
            return self._whole_span
        return self._ordered_spans[group - 1]

    def groupdict(self) -> dict[str, str | None]:
        return {
            name: None if start == -1 else ""
            for name, (start, _end) in self._group_spans.items()
        }


class _UnmatchedSentinelDuckRegex:
    """Duck-typed regex WITHOUT .groupindex returning synthetic group spans."""

    def __init__(
        self,
        group_spans: dict[str, tuple[int, int]],
        whole_span: tuple[int, int] = (0, 5),
    ) -> None:
        self._group_spans = group_spans
        self._whole_span = whole_span

    def finditer(self, string: str) -> Iterator[_UnmatchedSentinelDuckMatch]:
        if string:
            yield _UnmatchedSentinelDuckMatch(self._group_spans, self._whole_span)


class _UnmatchedSentinelDuckRegexWithGroupindex(_UnmatchedSentinelDuckRegex):
    """Duck-typed regex WITH .groupindex returning synthetic group spans."""

    @property
    def groupindex(self) -> dict[str, int]:
        return {name: idx for idx, name in enumerate(self._group_spans, 1)}


@pytest.mark.parametrize("unmatched_span", [(-1, 0), (-1, 2), (-1, -1)])
@pytest.mark.parametrize("has_groupindex", [False, True])
@pytest.mark.parametrize("group_name", ["red", "opt"])
def test_highlight_regex_duck_typed_unmatched_negative_one_sentinel_ignored(
    unmatched_span: tuple[int, int],
    has_groupindex: bool,
    group_name: str,
) -> None:
    """Duck-typed regexes returning (-1, 0), (-1, 2), or (-1, -1) emit no spans or corrupted segments."""
    cls: type[_UnmatchedSentinelDuckRegex] = (
        _UnmatchedSentinelDuckRegexWithGroupindex
        if has_groupindex
        else _UnmatchedSentinelDuckRegex
    )
    duck = cls({group_name: unmatched_span}, whole_span=(0, 5))
    assert hasattr(duck, "groupindex") is has_groupindex

    console = _make_console(width=20)
    text = Text("hello")
    count = text.highlight_regex(cast("re.Pattern[str]", duck))
    assert count == 1
    assert text.spans == []
    assert list(text.render(console)) == [Segment("hello")]


@pytest.mark.parametrize("has_groupindex", [False, True])
def test_highlight_regex_duck_typed_unmatched_sentinel_mixed_with_valid_groups(
    has_groupindex: bool,
) -> None:
    """Unmatched (-1, end) groups are skipped while valid sibling groups render cleanly."""
    cls: type[_UnmatchedSentinelDuckRegex] = (
        _UnmatchedSentinelDuckRegexWithGroupindex
        if has_groupindex
        else _UnmatchedSentinelDuckRegex
    )
    console = _make_console(width=20)

    duck = cls(
        {
            "unmatched_zero": (-1, 0),
            "unmatched_pos": (-1, 2),
            "unmatched_neg": (-1, -1),
            "empty": (2, 2),
            "inverted": (4, 2),
            "bold": (1, 4),
        },
        whole_span=(0, 5),
    )
    text = Text("hello")
    assert text.highlight_regex(cast("re.Pattern[str]", duck)) == 1
    assert text.spans == [Span(1, 4, "bold")]
    assert list(text.render(console)) == [
        Segment("h", Style.null()),
        Segment("ell", Style(bold=True)),
        Segment("o", Style.null()),
    ]

    cjk_duck = cls(
        {"red": (-1, 2), "cyan": (-1, 0), "bold": (2, 4)},
        whole_span=(0, 4),
    )
    cjk_text = Text("你好世界")
    assert cjk_text.highlight_regex(cast("re.Pattern[str]", cjk_duck)) == 1
    assert cjk_text.spans == [Span(2, 4, "bold")]
    assert list(cjk_text.render(console)) == [
        Segment("你好", Style.null()),
        Segment("世界", Style(bold=True)),
    ]


class _KeysOnlyGroupDict:
    """Minimal mapping-like object implementing only .keys() (matching main's contract)."""

    def __init__(self, names: tuple[str, ...]) -> None:
        self._names = names

    def keys(self) -> tuple[str, ...]:
        return self._names


class _EmptyIterKeysGroupDict(_KeysOnlyGroupDict):
    """MagicMock-like object whose .keys() yields group names while __iter__ yields nothing."""

    def __iter__(self) -> Iterator[str]:
        return iter(())


class _KeysOnlyDuckMatch:
    """Duck-typed match whose groupdict() exposes .keys() as called by upstream main."""

    def __init__(
        self,
        group_spans: dict[str, tuple[int, int]],
        whole_span: tuple[int, int],
        *,
        empty_iter: bool = False,
    ) -> None:
        self._group_spans = group_spans
        self._whole_span = whole_span
        self._empty_iter = empty_iter

    def span(self, group: int | str = 0) -> tuple[int, int]:
        if isinstance(group, str):
            return self._group_spans[group]
        return self._whole_span

    def groupdict(self) -> _KeysOnlyGroupDict:
        names = tuple(self._group_spans.keys())
        if self._empty_iter:
            return _EmptyIterKeysGroupDict(names)
        return _KeysOnlyGroupDict(names)


class _MultiMatchDuckRegex:
    """Duck-typed regex yielding an explicit sequence of synthetic matches (even on empty text)."""

    def __init__(
        self,
        matches: tuple[_UnmatchedSentinelDuckMatch | _KeysOnlyDuckMatch, ...],
    ) -> None:
        self._matches = matches

    def finditer(
        self, string: str
    ) -> Iterator[_UnmatchedSentinelDuckMatch | _KeysOnlyDuckMatch]:
        del string
        yield from self._matches


@pytest.mark.parametrize("empty_iter", [False, True])
def test_highlight_regex_duck_typed_groupdict_keys_contract(empty_iter: bool) -> None:
    """Duck-typed fallback iterates match.groupdict().keys() (matching main) and skips (-1, end)."""
    match = _KeysOnlyDuckMatch(
        {"unmatched_zero": (-1, 0), "unmatched_pos": (-1, 2), "bold": (1, 4)},
        whole_span=(0, 5),
        empty_iter=empty_iter,
    )
    duck = _MultiMatchDuckRegex((match,))
    console = _make_console(width=20)

    text = Text("hello")
    assert text.highlight_regex(cast("re.Pattern[str]", duck)) == 1
    assert text.spans == [Span(1, 4, "bold")]
    assert list(text.render(console)) == [
        Segment("h", Style.null()),
        Segment("ell", Style(bold=True)),
        Segment("o", Style.null()),
    ]

    prefixed = Text("hello")
    assert (
        prefixed.highlight_regex(cast("re.Pattern[str]", duck), style_prefix="m.") == 1
    )
    assert prefixed.spans == [Span(1, 4, "m.bold")]


@pytest.mark.parametrize(
    ("raw_span", "expected_emitted"),
    [
        ((-1, -1), False),
        ((-1, 0), False),
        ((-1, 2), False),
        ((-2, 2), True),
        ((0, 0), False),
        ((0, 2), True),
        ((3, 1), False),
    ],
)
@pytest.mark.parametrize("path", ["duck_no_groupindex", "duck_groupindex", "compiled"])
def test_highlight_regex_sentinel_main_parity_all_branches(
    monkeypatch: pytest.MonkeyPatch,
    raw_span: tuple[int, int],
    expected_emitted: bool,
    path: str,
) -> None:
    """Both compiled named_groups fast path and duck-typed fallback match main's start != -1 and end > start."""
    console = _make_console(width=20)
    text = Text("hello")

    if path == "duck_no_groupindex":
        duck: _UnmatchedSentinelDuckRegex = _UnmatchedSentinelDuckRegex(
            {"red": raw_span}, whole_span=(0, 5)
        )
        count = text.highlight_regex(cast("re.Pattern[str]", duck), style_prefix="p.")
    elif path == "duck_groupindex":
        duck = _UnmatchedSentinelDuckRegexWithGroupindex(
            {"red": raw_span}, whole_span=(0, 5)
        )
        count = text.highlight_regex(cast("re.Pattern[str]", duck), style_prefix="p.")
    else:

        class _ProxyReModule:
            Pattern = _UnmatchedSentinelDuckRegexWithGroupindex
            compile = staticmethod(re.compile)

        duck = _UnmatchedSentinelDuckRegexWithGroupindex(
            {"red": raw_span}, whole_span=(0, 5)
        )
        _compile_named_groups.cache_clear()
        monkeypatch.setattr(rich_text, "re", _ProxyReModule)
        try:
            count = text.highlight_regex(
                cast("re.Pattern[str]", duck), style_prefix="p."
            )
            assert _compile_named_groups.cache_info().currsize == 1
        finally:
            _compile_named_groups.cache_clear()

    assert count == 1
    expected_spans = (
        [Span(raw_span[0], raw_span[1], "p.red")] if expected_emitted else []
    )
    assert text.spans == expected_spans
    if not expected_emitted:
        assert list(text.render(console)) == [Segment("hello")]


@pytest.mark.parametrize("has_groupindex", [False, True])
def test_highlight_regex_duck_typed_unmatched_sentinel_with_style_prefix_empty_and_multi_match(
    has_groupindex: bool,
) -> None:
    """Unmatched (-1, end) groups work cleanly with style, callable style, style_prefix, empty text, and multi-match."""
    cls: type[_UnmatchedSentinelDuckRegex] = (
        _UnmatchedSentinelDuckRegexWithGroupindex
        if has_groupindex
        else _UnmatchedSentinelDuckRegex
    )
    console = _make_console(width=20)

    # 1. Whole-match StyleType + style_prefix + unmatched (-1, 0) / (-1, 2) + valid group
    duck = cls(
        {"opt0": (-1, 0), "opt2": (-1, 2), "word": (1, 4)},
        whole_span=(0, 5),
    )
    t_style = Text("hello")
    assert (
        t_style.highlight_regex(
            cast("re.Pattern[str]", duck),
            style="underline",
            style_prefix="repr.",
        )
        == 1
    )
    assert t_style.spans == [Span(0, 5, "underline"), Span(1, 4, "repr.word")]

    # 2. Callable style + style_prefix + unmatched (-1, 0) / (-1, 2)
    seen: list[str] = []

    def whole_style(matched: str) -> Style | None:
        seen.append(matched)
        return Style(color="green") if matched == "hello" else None

    t_call = Text("hello")
    assert (
        t_call.highlight_regex(
            cast("re.Pattern[str]", duck),
            style=whole_style,
            style_prefix="repr.",
        )
        == 1
    )
    assert seen == ["hello"]
    assert t_call.spans == [Span(0, 5, Style(color="green")), Span(1, 4, "repr.word")]

    # 3. Empty Text("") with duck match returning (-1, 0) and (-1, 2)
    empty_duck = _MultiMatchDuckRegex(
        (_UnmatchedSentinelDuckMatch({"a": (-1, 0), "b": (-1, 2)}, whole_span=(0, 0)),)
    )
    t_empty = Text("")
    assert t_empty.highlight_regex(cast("re.Pattern[str]", empty_duck)) == 1
    assert t_empty.spans == []
    assert list(t_empty.render(console)) == [Segment("")]

    # 4. Multi-match finditer: match 1 has only unmatched (-1, end), match 2 has valid span
    multi_duck = _MultiMatchDuckRegex(
        (
            _UnmatchedSentinelDuckMatch(
                {"a": (-1, 0), "b": (-1, 2)}, whole_span=(0, 2)
            ),
            _UnmatchedSentinelDuckMatch(
                {"a": (-1, 2), "bold": (3, 5)}, whole_span=(3, 5)
            ),
        )
    )
    t_multi = Text("hello")
    assert t_multi.highlight_regex(cast("re.Pattern[str]", multi_duck)) == 2
    assert t_multi.spans == [Span(3, 5, "bold")]
    assert list(t_multi.render(console)) == [
        Segment("hel", Style.null()),
        Segment("lo", Style(bold=True)),
    ]


def _reference_divide(
    plain: str, spans: list[Span], offsets: list[int]
) -> list[tuple[str, list[Span]]]:
    """Independent slice-semantics reference oracle for Text.divide(offsets)."""
    n = len(plain)
    divide_offsets = [0, *offsets, n]
    result: list[tuple[str, list[Span]]] = []
    for raw_start, raw_end in zip(divide_offsets, divide_offsets[1:]):
        line_plain = plain[raw_start:raw_end]
        line_start, line_end, _ = slice(raw_start, raw_end).indices(n)
        line_spans: list[Span] = []
        if line_end > line_start:
            for span_start, span_end, style in spans:
                clamped_start = max(0, span_start)
                clamped_end = min(n, span_end)
                if clamped_start >= clamped_end:
                    continue
                if clamped_start < line_end and clamped_end > line_start:
                    new_start = max(0, clamped_start - line_start)
                    new_end = min(line_end - line_start, clamped_end - line_start)
                    if new_end > new_start:
                        line_spans.append(Span(new_start, new_end, style))
        result.append((line_plain, line_spans))
    return result


def test_divide_negative_spans_and_stylize_public_api() -> None:
    """Negative spans (direct or via public Text.stylize) clamp cleanly without infinite looping."""
    orig_spans = [
        Span(-2, 5, "red"),
        Span(-10, -5, "blue"),
        Span(-100, 100, Style(bold=True)),
    ]
    text = Text("abcdef", spans=list(orig_spans))
    lines = text.divide([2, 4])
    assert [(line.plain, line.spans) for line in lines] == [
        ("ab", [Span(0, 2, "red"), Span(0, 2, Style(bold=True))]),
        ("cd", [Span(0, 2, "red"), Span(0, 2, Style(bold=True))]),
        ("ef", [Span(0, 1, "red"), Span(0, 2, Style(bold=True))]),
    ]
    assert text.spans == orig_spans

    # Public API repro: stylize() with negative start exceeding -len(text)
    t_pub = Text("abcdef")
    t_pub.stylize("red", -10, 4)
    pub_orig = list(t_pub.spans)
    pub_lines = t_pub.divide([2, 4])
    assert [(line.plain, line.spans) for line in pub_lines] == [
        ("ab", [Span(0, 2, "red")]),
        ("cd", [Span(0, 2, "red")]),
        ("ef", []),
    ]
    assert t_pub.spans == pub_orig

    t_short = Text("abc")
    t_short.stylize("red", -10, 2)
    short_orig = list(t_short.spans)
    short_lines = t_short.divide([1])
    assert [(line.plain, line.spans) for line in short_lines] == [
        ("a", [Span(0, 1, "red")]),
        ("bc", [Span(0, 1, "red")]),
    ]
    assert t_short.spans == short_orig


def test_divide_out_of_bounds_and_inverted_or_empty_spans() -> None:
    """Out-of-bounds positive spans and inverted/empty spans clip or skip without IndexError."""
    orig_spans = [
        Span(2, 100, "red"),
        Span(50, 100, "green"),
        Span(6, 10, "magenta"),
        Span(-5, 0, "cyan"),
        Span(5, 2, "blue"),
        Span(3, 3, "yellow"),
        Span(0, 1, "dim"),
        Span(5, 6, "italic"),
    ]
    text = Text("abcdef", spans=list(orig_spans))
    lines = text.divide([2, 4])
    assert [(line.plain, line.spans) for line in lines] == [
        ("ab", [Span(0, 1, "dim")]),
        ("cd", [Span(0, 2, "red")]),
        ("ef", [Span(0, 2, "red"), Span(1, 2, "italic")]),
    ]
    assert text.spans == orig_spans


def test_divide_duplicate_boundary_empty_offsets_and_empty_text() -> None:
    """Duplicate/boundary offsets, empty offsets, and empty Text with spans work cleanly."""
    abc_spans = [Span(0, 3, "red"), Span(1, 2, "bold")]
    t_abc = Text("abc", spans=list(abc_spans))
    assert [(line.plain, line.spans) for line in t_abc.divide([0, 3])] == [
        ("", []),
        ("abc", [Span(0, 3, "red"), Span(1, 2, "bold")]),
        ("", []),
    ]
    assert [(line.plain, line.spans) for line in t_abc.divide([0, 0])] == [
        ("", []),
        ("", []),
        ("abc", [Span(0, 3, "red"), Span(1, 2, "bold")]),
    ]
    assert [(line.plain, line.spans) for line in t_abc.divide([3, 3])] == [
        ("abc", [Span(0, 3, "red"), Span(1, 2, "bold")]),
        ("", []),
        ("", []),
    ]
    abc_empty_lines = t_abc.divide([])
    assert [(line.plain, line.spans) for line in abc_empty_lines] == [
        ("abc", [Span(0, 3, "red"), Span(1, 2, "bold")]),
    ]
    # Valid-span divide([]) must still isolate returned line.spans from self.spans
    abc_empty_lines[0].spans.clear()
    assert t_abc.spans == abc_spans

    abcd_spans = [Span(0, 4, "red"), Span(0, 2, "green"), Span(2, 4, "blue")]
    t_abcd = Text("abcd", spans=list(abcd_spans))
    assert [(line.plain, line.spans) for line in t_abcd.divide([2, 2])] == [
        ("ab", [Span(0, 2, "red"), Span(0, 2, "green")]),
        ("", []),
        ("cd", [Span(0, 2, "red"), Span(0, 2, "blue")]),
    ]
    assert t_abcd.spans == abcd_spans

    # Empty Text("") with out-of-bounds, negative, and empty spans
    empty_spans = [Span(0, 5, "red"), Span(-2, 2, "blue"), Span(0, 0, "green")]
    t_empty = Text("", spans=list(empty_spans))
    for offsets in ([], [0], [0, 0], [5], [-2, 2]):
        empty_lines = t_empty.divide(offsets)
        assert len(empty_lines) == len(offsets) + 1
        assert all(line.plain == "" and line.spans == [] for line in empty_lines)
    assert t_empty.spans == empty_spans


def test_divide_empty_offsets_clamps_invalid_spans_and_preserves_metadata() -> None:
    """divide([]) clamps invalid spans without mutating self and preserves Text metadata."""
    orig_spans = [
        Span(-10, -5, "cyan"),
        Span(-2, 2, "red"),
        Span(1, 100, "bold"),
        Span(5, 2, "blue"),
        Span(2, 2, "yellow"),
    ]
    text = Text(
        "abcdef",
        style="dim",
        justify="center",
        overflow="ellipsis",
        no_wrap=True,
        end="",
        tab_size=4,
        spans=list(orig_spans),
    )

    lines = text.divide([])
    assert len(lines) == 1
    line = lines[0]
    assert line.plain == "abcdef"
    assert line.spans == [Span(0, 2, "red"), Span(1, 6, "bold")]
    assert line.style == "dim"
    assert line.justify == "center"
    assert line.overflow == "ellipsis"
    assert line.no_wrap is True
    assert line.end == ""
    assert line.tab_size == 4
    # Must not mutate original spans
    assert text.spans == orig_spans

    # Empty generator behaves identically to []
    empty_iter: Iterator[int] = iter(())
    gen_lines = text.divide(empty_iter)
    assert [(item.plain, item.spans) for item in gen_lines] == [
        ("abcdef", [Span(0, 2, "red"), Span(1, 6, "bold")])
    ]

    # Rendered output must neither crash on inverted spans nor duplicate chars on negative spans
    console = _make_console(width=20)
    rendered = "".join(segment.text for segment in line.render(console))
    assert rendered == "abcdef"

    # Public API stylize() + divide([]) clamps negative start cleanly
    t_pub = Text("abc")
    t_pub.stylize("red", -10, 2)
    pub_orig = list(t_pub.spans)
    pub_lines = t_pub.divide([])
    assert [(item.plain, item.spans) for item in pub_lines] == [
        ("abc", [Span(0, 2, "red")])
    ]
    assert t_pub.spans == pub_orig

    # Isolate each invalid-span condition individually in divide([]) so no clause masks another
    isolated_cases: list[tuple[str, list[Span], list[Span]]] = [
        (
            "abcdef",
            [Span(0, 2, "ok"), Span(-1, 3, "neg")],
            [Span(0, 2, "ok"), Span(0, 3, "neg")],
        ),
        (
            "abcdef",
            [Span(0, 2, "ok"), Span(2, 7, "oob")],
            [Span(0, 2, "ok"), Span(2, 6, "oob")],
        ),
        (
            "abcdef",
            [Span(0, 2, "ok"), Span(2, 2, "empty")],
            [Span(0, 2, "ok")],
        ),
        (
            "abcdef",
            [Span(0, 2, "ok"), Span(4, 2, "inverted")],
            [Span(0, 2, "ok")],
        ),
        (
            "",
            [Span(0, 0, "empty")],
            [],
        ),
    ]
    for case_plain, case_spans, expected_spans in isolated_cases:
        case_text = Text(case_plain, spans=list(case_spans))
        case_lines = case_text.divide([])
        assert [(item.plain, item.spans) for item in case_lines] == [
            (case_plain, expected_spans)
        ]
        assert case_text.spans == case_spans

    # Multi-chunk Text (via append) keeps _length synchronized on divide([])
    chunked = Text()
    chunked.append("abc", style="red")
    chunked.append("def", style="blue")
    chunked._spans.append(Span(4, 10, "bold"))
    chunked_orig = list(chunked.spans)
    chunked_lines = chunked.divide([])
    assert [(item.plain, item.spans) for item in chunked_lines] == [
        ("abcdef", [Span(0, 3, "red"), Span(3, 6, "blue"), Span(4, 6, "bold")])
    ]
    assert chunked.spans == chunked_orig


@pytest.mark.parametrize(
    "offsets",
    [
        [],
        [4, 2],
        [100],
        [-2, 2],
        [-10, -2],
        [10, 2],
        [5, 1, 4, 2],
        [-5, 100, -1, 3],
        [0, 3, 3, 6],
        [1, 1, 4, 4],
        [4, 0, 4],
        [-(10**30), 3, 10**30],
    ],
)
def test_divide_non_monotonic_and_out_of_range_offsets_match_slice_semantics(
    offsets: list[int],
) -> None:
    """Non-monotonic, negative, and >len offsets emit valid spans matching text[s:e] slices."""
    plain = "abcdef"
    spans = [
        Span(0, 6, "red"),
        Span(1, 5, "bold"),
        Span(2, 4, "green"),
        Span(-3, 3, "cyan"),
        Span(4, 20, "magenta"),
        Span(5, 2, "yellow"),
        Span(3, 3, "dim"),
        Span(-(10**30), 10**30, "italic"),
    ]
    text = Text(plain, spans=list(spans))
    lines = text.divide(offsets)
    actual = [(line.plain, line.spans) for line in lines]
    expected = _reference_divide(plain, spans, offsets)
    assert actual == expected
    assert text.spans == spans
    for line in lines:
        for span in line.spans:
            assert 0 <= span.start < span.end <= len(line.plain)


def test_divide_non_monotonic_explicit_expected_and_inverted_slice() -> None:
    """Explicit span expectations for divide([4, 2]), divide([100]), divide([-2, 2]), and slicing."""
    orig_spans = [Span(1, 5, "red")]
    base = Text("abcdef", spans=list(orig_spans))

    assert [(line.plain, line.spans) for line in base.divide([4, 2])] == [
        ("abcd", [Span(1, 4, "red")]),
        ("", []),
        ("cdef", [Span(0, 3, "red")]),
    ]
    assert [(line.plain, line.spans) for line in base.divide([100])] == [
        ("abcdef", [Span(1, 5, "red")]),
        ("", []),
    ]
    assert [(line.plain, line.spans) for line in base.divide([-2, 2])] == [
        ("abcd", [Span(1, 4, "red")]),
        ("", []),
        ("cdef", [Span(0, 3, "red")]),
    ]
    # Single-use generator iterator
    assert [(line.plain, line.spans) for line in base.divide(x for x in (2, 4))] == [
        ("ab", [Span(1, 2, "red")]),
        ("cd", [Span(0, 2, "red")]),
        ("ef", [Span(0, 1, "red")]),
    ]
    assert base.spans == orig_spans

    # Inverted Python slice delegates to divide([5, 2])
    sliced = base[5:2]
    assert sliced.plain == ""
    assert sliced.spans == []

    # Public API negative stylize + Python slices
    t_neg = Text("abcdef")
    t_neg.stylize("red", -10, 4)
    assert t_neg[1:4] == Text("bcd", spans=[Span(0, 3, "red")])
    assert t_neg[5:2] == Text("")
    assert t_neg[0:0] == Text("")
    assert t_neg[:] == Text("abcdef", spans=[Span(0, 4, "red")])


def test_divide_non_monotonic_preserves_span_priority_order() -> None:
    """Overlapping spans covering both line starts and interior points keep exact original order."""
    spans = [
        Span(2, 5, "red"),
        Span(0, 6, Style(bold=True)),
        Span(1, 4, "italic"),
        Span(1, 4, Style(underline=True, color="green")),
        Span(0, 3, "cyan"),
        Span(3, 6, "magenta"),
    ]
    text = Text("abcdef", spans=list(spans))
    for offsets in ([4, 0, 4], [5, 1, 6, 0], [-2, 3, -5]):
        lines = text.divide(offsets)
        assert [(line.plain, line.spans) for line in lines] == _reference_divide(
            "abcdef", spans, offsets
        )
        assert text.spans == spans


def test_divide_non_monotonic_pure_case_b_multi_span_order() -> None:
    """Pure Case B lines (0 Case A spans, >=2 out-of-order interior spans) preserve original order."""
    spans = [Span(3, 5, "a"), Span(1, 2, "b")]
    text = Text("abcdef", spans=list(spans))
    lines = text.divide([5, 1])
    assert [(line.plain, line.spans) for line in lines] == [
        ("abcde", [Span(3, 5, "a"), Span(1, 2, "b")]),
        ("", []),
        ("bcdef", [Span(2, 4, "a"), Span(0, 1, "b")]),
    ]
    assert [(line.plain, line.spans) for line in lines] == _reference_divide(
        "abcdef", spans, [5, 1]
    )
    assert text.spans == spans

    overlap_spans = [
        Span(3, 5, Style(color="red")),
        Span(1, 4, "bold"),
        Span(2, 5, "italic"),
    ]
    overlap_text = Text("abcdef", spans=list(overlap_spans))
    overlap_lines = overlap_text.divide([5, 1])
    assert [(line.plain, line.spans) for line in overlap_lines] == [
        (
            "abcde",
            [
                Span(3, 5, Style(color="red")),
                Span(1, 4, "bold"),
                Span(2, 5, "italic"),
            ],
        ),
        ("", []),
        (
            "bcdef",
            [
                Span(2, 4, Style(color="red")),
                Span(0, 3, "bold"),
                Span(1, 4, "italic"),
            ],
        ),
    ]
    assert [(line.plain, line.spans) for line in overlap_lines] == _reference_divide(
        "abcdef", overlap_spans, [5, 1]
    )
    assert overlap_text.spans == overlap_spans


def test_divide_non_monotonic_non_empty_text_only_invalid_spans() -> None:
    """Non-monotonic divide on non-empty text with only invalid/empty spans exits cleanly."""
    spans = [
        Span(5, 2, "red"),
        Span(-5, -1, "blue"),
        Span(10, 20, "green"),
        Span(3, 3, "yellow"),
        Span(6, 6, Style(dim=True)),
    ]
    text = Text("abcdef", spans=list(spans))
    assert [(line.plain, line.spans) for line in text.divide([4, 2])] == [
        ("abcd", []),
        ("", []),
        ("cdef", []),
    ]
    assert text.spans == spans

    for offsets in ([4, 2], [100], [-2, 2], [5, 1, 4, 2], [2, 4], [2, 2], []):
        lines = text.divide(offsets)
        assert [(line.plain, line.spans) for line in lines] == _reference_divide(
            "abcdef", spans, offsets
        )
        assert all(line.spans == [] for line in lines)
        assert text.spans == spans


def test_divide_pathological_duplicate_and_non_monotonic_no_quadratic_blowup() -> None:
    """Duplicate monotonic offsets and large non-monotonic divides scale cleanly without DoS."""
    count = 2000

    # Monotonic with thousands of duplicate empty lines
    dup_spans = [Span(0, 6, "red")] * count
    t_dup = Text("abcdef", spans=list(dup_spans))
    dup_lines = t_dup.divide([2] * count)
    assert len(dup_lines) == count + 1
    assert dup_lines[0].plain == "ab"
    assert dup_lines[0].spans == [Span(0, 2, "red")] * count
    assert all(line.plain == "" and line.spans == [] for line in dup_lines[1:-1])
    assert dup_lines[-1].plain == "cdef"
    assert dup_lines[-1].spans == [Span(0, 4, "red")] * count
    assert t_dup.spans == dup_spans

    # Non-monotonic with thousands of out-of-range empty slices
    oob_lines = t_dup.divide([100] * count)
    assert len(oob_lines) == count + 1
    assert oob_lines[0].plain == "abcdef"
    assert oob_lines[0].spans == [Span(0, 6, "red")] * count
    assert all(line.plain == "" and line.spans == [] for line in oob_lines[1:])
    assert t_dup.spans == dup_spans

    # Non-monotonic with many disjoint 1-char spans and lines
    plain_long = "a" * count
    disjoint_spans = [Span(i, i + 1, "green") for i in range(count)]
    t_disjoint = Text(plain_long, spans=list(disjoint_spans))
    nm_lines = t_disjoint.divide([count - 1, *range(1, count)])
    assert len(nm_lines) == count + 1
    assert nm_lines[0].plain == "a" * (count - 1)
    assert nm_lines[0].spans == [Span(i, i + 1, "green") for i in range(count - 1)]
    assert nm_lines[1].plain == ""
    assert nm_lines[1].spans == []
    for idx in range(2, count + 1):
        assert nm_lines[idx].plain == "a"
        assert nm_lines[idx].spans == [Span(0, 1, "green")]
    assert t_disjoint.spans == disjoint_spans


def test_divide_and_wrap_cjk_and_emoji_with_spans() -> None:
    """CJK and emoji Text with spans preserves exact styled substrings across divide() and wrap()."""
    sample = "简体中文测试🚀日本語"
    spans = [
        Span(-4, 4, "red"),
        Span(2, 7, "bold"),
        Span(6, 20, "cyan"),
        Span(8, 3, "dim"),
    ]
    text = Text(sample, spans=list(spans))

    # Monotonic, duplicate, empty, and non-monotonic divides all match slice semantics
    for offsets in ([], [2, 6, 7], [0, 4, 4, len(sample)], [7, 2], [-3, 5]):
        lines = text.divide(offsets)
        assert [(line.plain, line.spans) for line in lines] == _reference_divide(
            sample, spans, offsets
        )
        assert text.spans == spans
        for line in lines:
            for span in line.spans:
                assert 0 <= span.start < span.end <= len(line.plain)

    # Wrap CJK text containing public-API negative stylize span and OOB span
    cjk_wrap = Text("简体中文测试 日本語テキスト")
    cjk_wrap.stylize("bold red", -50, 6)
    cjk_wrap._spans.append(Span(7, 99, "cyan"))
    console = _make_console(width=6)

    for width in (4, 6, 8, 40):
        wrapped = cjk_wrap.wrap(console, width, overflow="fold")
        assert len(wrapped) >= (1 if width == 40 else 2)
        for line in wrapped:
            for span in line.spans:
                assert 0 <= span.start < span.end <= len(line.plain)
            assert "".join(seg.text for seg in line.render(console)) == line.plain

    wrapped_w6 = cjk_wrap.wrap(console, 6, overflow="fold")
    assert [line.plain for line in wrapped_w6] == [
        "简体中",
        "文测试",
        "日本語",
        "テキス",
        "ト",
    ]
    assert [line.spans for line in wrapped_w6] == [
        [Span(0, 3, "bold red")],
        [Span(0, 3, "bold red")],
        [Span(0, 3, "cyan")],
        [Span(0, 3, "cyan")],
        [Span(0, 1, "cyan")],
    ]


class _RawRepr:
    """Object returning an exact custom __repr__ string for Pretty tests."""

    def __init__(self, text: str) -> None:
        self._text = text

    def __repr__(self) -> str:
        return self._text


def _expand_tabs_reference(plain: str, tab_size: int) -> str:
    """Left-to-right reference terminal tab expansion using full-prefix cell_len."""
    if "\t" not in plain:
        return plain
    if tab_size <= 0:
        return plain.replace("\t", "")
    lines_out: list[str] = []
    for line in plain.split("\n"):
        parts = line.split("\t")
        out = parts[0]
        for part in parts[1:]:
            col = cell_len(out)
            out += " " * (tab_size - (col % tab_size))
            out += part
        lines_out.append(out)
    return "\n".join(lines_out)


def test_expand_tabs_preserves_base_style_without_spurious_spans_and_pretty_tab_zwj() -> (
    None
):
    """expand_tabs keeps self.style directly without fabricating per-chunk spans at tabs."""
    console = _make_console(width=40)

    # Defect 2 core repro: base style="pretty" must not fabricate Span cuts at '\t'.
    pretty_text = Text("[a\t\u200d🔥]", style="pretty", end="")
    pretty_text.expand_tabs(8)
    assert pretty_text.plain == "[a      \u200d🔥]"
    assert pretty_text.style == "pretty"
    assert pretty_text.spans == []
    pretty_segs = list(console.render(pretty_text))
    assert pretty_segs == [Segment("[a      \u200d🔥]", console.get_style("pretty"))]
    assert pretty_segs[0].cell_length == 9

    # Styled text without explicit spans renders as a single clean segment.
    red_text = Text("a\tb", style="red", end="")
    red_text.expand_tabs(4)
    assert red_text.plain == "a   b"
    assert red_text.style == "red"
    assert red_text.spans == []
    assert list(console.render(red_text)) == [Segment("a   b", Style.parse("red"))]

    # Styled text WITH explicit spans preserves explicit spans AND base style cleanly.
    red_spanned = Text("a\tb", style="red", spans=[Span(0, 1, "bold")], end="")
    red_spanned.expand_tabs(4)
    assert red_spanned.plain == "a   b"
    assert red_spanned.style == "red"
    assert red_spanned.spans == [Span(0, 1, "bold")]
    assert list(console.render(red_spanned)) == [
        Segment("a", Style(color="red", bold=True)),
        Segment("   b", Style(color="red")),
    ]

    # Multiline Style-instance base style must not fabricate spans on untabbed or tabbed lines.
    multiline = Text("hello\na\tb", style=Style(color="green"), end="")
    multiline.expand_tabs(4)
    assert multiline.plain == "hello\na   b"
    assert multiline.style == Style(color="green")
    assert multiline.spans == []

    # Non-positive tab_size with base style strips tabs without fabricating spans.
    stripped = Text("a\t\u200d🔥\tb", style="red", end="")
    stripped.expand_tabs(0)
    assert stripped.plain == "a\u200d🔥b"
    assert stripped.style == "red"
    assert stripped.spans == []

    # End-to-end Pretty([Raw("a\t\u200d🔥")]) stays single-line with Null & Repr highlighters.
    for width in (9, 10, 11, 12):
        console_w = _make_console(width=width)
        for hl in (NullHighlighter(), ReprHighlighter()):
            pretty = Pretty([_RawRepr("a\t\u200d🔥")], highlighter=hl)
            assert Measurement.get(console_w, console_w.options, pretty) == Measurement(
                9, 9
            )
            rendered_lines = console_w.render_lines(
                pretty, console_w.options, pad=False
            )
            seg_ws = [sum(seg.cell_length for seg in line) for line in rendered_lines]
            assert len(rendered_lines) == 1
            assert seg_ws == [9]
            assert "".join(seg.text for seg in rendered_lines[0]) == "[a      \u200d🔥]"
            if isinstance(hl, NullHighlighter):
                assert [seg.text for seg in rendered_lines[0]] == ["[a      \u200d🔥]"]


def test_expand_tabs_and_measure_tab_zwj_alignment_and_panel_fit() -> None:
    """TAB + ZWJ keeps exact terminal tab stops in expand_tabs, __rich_measure__, and Panel.fit."""
    # Exact Defect 4 repros.
    t_align = Text("a\t\u200d🔥\tb")
    t_align.expand_tabs(4)
    assert t_align.plain == "a   \u200d🔥    b"
    assert cell_len(t_align.plain[: t_align.plain.index("b")]) == 8
    assert cell_len(t_align.plain) == 9

    console = _make_console(width=40, tab_size=8)
    t_measure = Text("a\t\u200d🔥")
    assert t_measure.__rich_measure__(console, console.options) == Measurement(2, 8)
    assert console.measure(t_measure) == Measurement(2, 8)

    for style in ("", "red"):
        panel = Panel.fit(Text("a\t\u200d🔥", style=style))
        assert console.measure(panel) == Measurement(12, 12)
        panel_lines = [
            "".join(seg.text for seg in line)
            for line in console.render_lines(panel, console.options, pad=False)
        ]
        assert len(panel_lines) == 3
        assert panel_lines[1] == "│ a       \u200d🔥 │"
        assert all(cell_len(line) == 12 for line in panel_lines)

    # Matrix across tab_size in (0, 1, 4, 8) and tricky TAB + ZWJ sequences.
    samples = (
        "a\t\u200d🔥\tb",
        "\t\u200d🔥\tb",
        "a\t\u0301\u200d🔥\tb",
        "a\t\u200d\u200d🔥\tb",
        "a\t\u200d\t\u200d🔥",
        "\u200d🔥\tb",
        "a\t\u200d🔥",
        "\t\u200d🔥",
    )
    for tab_size in (0, 1, 4, 8):
        c = _make_console(width=60, tab_size=tab_size)
        for sample in samples:
            expected_plain = _expand_tabs_reference(sample, tab_size)
            expected_width = cell_len(expected_plain)

            expanded = Text(sample)
            expanded.expand_tabs(tab_size)
            assert expanded.plain == expected_plain
            assert cell_len(expanded.plain) == expected_width

            measured = Text(sample, tab_size=tab_size).__rich_measure__(c, c.options)
            assert measured.maximum == expected_width

            rendered_lines = c.render_lines(
                Text(sample, tab_size=tab_size, end=""), c.options, pad=False
            )
            assert len(rendered_lines) == 1
            assert "".join(seg.text for seg in rendered_lines[0]) == expected_plain
            assert sum(seg.cell_length for seg in rendered_lines[0]) == expected_width


def test_expand_tabs_and_measure_tab_zwj_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TAB + ZWJ tab stops and measurements stay exact across all 21 Unicode versions."""
    assert len(UNICODE_VERSIONS) == 21
    samples = (
        "a\t\u200d🔥\tb",
        "\t\u200d🔥\tb",
        "a\t\u0301\u200d🔥\tb",
        "a\t\u200d\u200d🔥\tb",
        "a\t\u200d\u261d\U0001f3fd\tb",
    )
    for version in UNICODE_VERSIONS:
        monkeypatch.setenv("UNICODE_VERSION", version)
        for tab_size in (0, 1, 4, 8):
            c = _make_console(width=60, tab_size=tab_size)
            for sample in samples:
                expected_plain = _expand_tabs_reference(sample, tab_size)
                expected_width = cell_len(expected_plain, version)

                expanded = Text(sample)
                expanded.expand_tabs(tab_size)
                assert expanded.plain == expected_plain, (version, tab_size, sample)
                assert cell_len(expanded.plain, version) == expected_width

                measured = Text(sample, tab_size=tab_size).__rich_measure__(
                    c, c.options
                )
                assert measured.maximum == expected_width, (version, tab_size, sample)


def test_text_fit_cjk_emoji_combining_and_graphemes() -> None:
    """Text.fit crops and pads by terminal cell width without splitting graphemes."""
    # Core CJK + ASCII repro
    cjk_lines = Text("中文测试\nHello").fit(4)
    assert [line.plain for line in cjk_lines] == ["中文", "Hell"]
    assert [cell_len(line.plain) for line in cjk_lines] == [4, 4]

    # Multi-codepoint ZWJ emoji & regional indicator flag must not be sliced in half
    emoji_lines = Text("👩\u200d🔧\n🇨🇳").fit(2)
    assert [line.plain for line in emoji_lines] == ["👩\u200d🔧", "🇨🇳"]
    assert [cell_len(line.plain) for line in emoji_lines] == [2, 2]

    # Padding short wide/emoji/combining lines uses cell width, not codepoint count
    padded_cjk = Text("中文\nHi").fit(6)
    assert [line.plain for line in padded_cjk] == ["中文  ", "Hi    "]
    assert [cell_len(line.plain) for line in padded_cjk] == [6, 6]

    padded_emoji = Text("👩\u200d🔧\n🇨🇳").fit(4)
    assert [line.plain for line in padded_emoji] == ["👩\u200d🔧  ", "🇨🇳  "]
    assert [cell_len(line.plain) for line in padded_emoji] == [4, 4]

    padded_combining = Text("e\u0301\na").fit(3)
    assert [line.plain for line in padded_combining] == ["e\u0301  ", "a  "]
    assert [cell_len(line.plain) for line in padded_combining] == [3, 3]

    exact_combining = Text("e\u0301").fit(1)
    assert [line.plain for line in exact_combining] == ["e\u0301"]
    assert [cell_len(line.plain) for line in exact_combining] == [1]

    # Odd widths replace split wide CJK/emoji graphemes with space (no dangling ZWJ)
    assert [line.plain for line in Text("中文测试").fit(3)] == ["中 "]
    assert [cell_len(line.plain) for line in Text("中文测试").fit(3)] == [3]
    assert [line.plain for line in Text("中文测试").fit(1)] == [" "]
    assert [line.plain for line in Text("👩\u200d🔧\n🇨🇳").fit(1)] == [" ", " "]
    assert "\u200d" not in Text("👩\u200d🔧\n🇨🇳").fit(1)[0].plain
    assert [line.plain for line in Text("a👩\u200d🔧b").fit(2)] == ["a "]
    assert [line.plain for line in Text("a👩\u200d🔧b").fit(3)] == ["a👩\u200d🔧"]

    # Empty text pads cleanly to requested width
    empty_fitted = Text("").fit(4)
    assert [line.plain for line in empty_fitted] == ["    "]
    assert [cell_len(line.plain) for line in empty_fitted] == [4]


def test_text_fit_spans_overflow_non_positive_and_unicode_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text.fit preserves/trims spans, honors width<=0, ignores instance overflow, and tracks UNICODE_VERSION."""
    # Spans preserved when padded and trimmed cleanly when cropped
    spanned = Text(
        "中文测试\n👩\u200d🔧ok",
        spans=[Span(0, 4, "bold red"), Span(5, 8, "cyan"), Span(8, 10, "green")],
    )
    fit4 = spanned.fit(4)
    assert [(line.plain, line.spans) for line in fit4] == [
        ("中文", [Span(0, 2, "bold red")]),
        ("👩\u200d🔧ok", [Span(0, 3, "cyan"), Span(3, 5, "green")]),
    ]
    assert all(len(line) == len(line.plain) and line.cell_len == 4 for line in fit4)

    fit3 = spanned.fit(3)
    assert [(line.plain, line.spans) for line in fit3] == [
        ("中 ", [Span(0, 2, "bold red")]),
        ("👩\u200d🔧o", [Span(0, 3, "cyan"), Span(3, 4, "green")]),
    ]
    assert all(len(line) == len(line.plain) and line.cell_len == 3 for line in fit3)

    fit6 = spanned.fit(6)
    assert [(line.plain, line.spans) for line in fit6] == [
        ("中文测", [Span(0, 3, "bold red")]),
        ("👩\u200d🔧ok  ", [Span(0, 3, "cyan"), Span(3, 5, "green")]),
    ]
    assert all(len(line) == len(line.plain) and line.cell_len == 6 for line in fit6)

    # Non-positive widths clear text and spans cleanly for all lines
    for width in (0, -1, -5):
        cleared = spanned.fit(width)
        assert len(cleared) == 2
        for line in cleared:
            assert line.plain == ""
            assert len(line) == 0
            assert line.cell_len == 0
            assert line.spans == []

        empty_cleared = Text("").fit(width)
        assert [line.plain for line in empty_cleared] == [""]
        assert [line.spans for line in empty_cleared] == [[]]

    # Instance overflow="ignore" or "ellipsis" must not prevent fit() from cropping/padding
    for inst_overflow in ("ignore", "ellipsis", "fold", "crop"):
        ov: OverflowMethod = inst_overflow
        fitted = Text("中文测试\nHi", overflow=ov).fit(4)
        assert [line.plain for line in fitted] == ["中文", "Hi  "]
        assert [line.cell_len for line in fitted] == [4, 4]

    # Dynamic UNICODE_VERSION tracking (U+1F680 width 1 in 8.0.0 vs width 2 in 17.0.0)
    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    fit_v8_single = Text("🚀").fit(2)
    assert [line.plain for line in fit_v8_single] == ["🚀 "]
    assert cell_len(fit_v8_single[0].plain, "8.0.0") == 2
    fit_v8_pair = Text("🚀🚀").fit(2)
    assert [line.plain for line in fit_v8_pair] == ["🚀🚀"]
    assert cell_len(fit_v8_pair[0].plain, "8.0.0") == 2

    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    fit_v17_single = Text("🚀").fit(2)
    assert [line.plain for line in fit_v17_single] == ["🚀"]
    assert cell_len(fit_v17_single[0].plain, "17.0.0") == 2
    fit_v17_pair = Text("🚀🚀").fit(2)
    assert [line.plain for line in fit_v17_pair] == ["🚀"]
    assert cell_len(fit_v17_pair[0].plain, "17.0.0") == 2


@pytest.mark.parametrize(
    "align,width,expected",
    [
        ("left", 10, "中文＝＝＝"),
        ("left", 9, "中文＝＝ "),
        ("left", 5, "中文 "),
        ("left", 4, "中文"),
        ("right", 10, "＝＝＝中文"),
        ("right", 9, " ＝＝中文"),
        ("right", 5, " 中文"),
        ("right", 4, "中文"),
        ("center", 10, " ＝中文＝ "),
        ("center", 9, "＝中文＝ "),
        ("center", 8, "＝中文＝"),
        ("center", 7, " 中文＝"),
        ("center", 6, " 中文 "),
        ("center", 5, "中文 "),
        ("center", 4, "中文"),
    ],
)
def test_text_align_wide_fill_character_exact_outputs(
    align: AlignMethod, width: int, expected: str
) -> None:
    """Text.align with 2-cell fill characters hits exact cell width with outer-edge remainder spaces."""
    text = Text("中文")
    text.align(align, width, character="＝")
    assert text.plain == expected
    assert cell_len(text.plain) == width
    assert len(text) == len(text.plain)


@pytest.mark.parametrize("character", ["＝", "\u3000", "⭐"])
@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize("sample", ["", "a", "Hi", "中文", "👩\u200d🔧", "e\u0301"])
def test_text_align_wide_fill_matrix_and_span_shifts(
    character: str, align: AlignMethod, sample: str
) -> None:
    """Wide fill alignment holds exact cell width, outer-edge remainder, and accurate span shifts."""
    sample_width = cell_len(sample)
    for width in range(sample_width, sample_width + 9):
        spans = [Span(0, len(sample), "bold green")] if sample else []
        text = Text(sample, style="on blue", spans=list(spans))
        text.align(align, width, character=character)

        assert cell_len(text.plain) == width
        assert len(text) == len(text.plain)
        assert text.style == "on blue"

        excess = width - sample_width
        if align == "left":
            cnt, rem = divmod(excess, 2)
            expected_left = ""
            expected_right = character * cnt + " " * rem
        elif align == "right":
            cnt, rem = divmod(excess, 2)
            expected_left = " " * rem + character * cnt
            expected_right = ""
        else:
            left_cells = excess // 2
            right_cells = excess - left_cells
            lcnt, lrem = divmod(left_cells, 2)
            rcnt, rrem = divmod(right_cells, 2)
            expected_left = " " * lrem + character * lcnt
            expected_right = character * rcnt + " " * rrem

        assert text.plain == f"{expected_left}{sample}{expected_right}"
        if sample:
            shift = len(expected_left)
            assert text.spans == [Span(shift, shift + len(sample), "bold green")]
            assert text.plain[text.spans[0].start : text.spans[0].end] == sample
        else:
            assert text.spans == []


def test_text_align_styled_spans_edge_cases_and_unicode_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text.align handles multi-span shifts, fast-path chars, invalid chars, and dynamic UNICODE_VERSION."""
    # Multi-span styled CJK text shifted across double pad_left (count + outer remainder space)
    styled = Text(
        "中文",
        style="on blue",
        spans=[Span(0, 1, "red"), Span(1, 2, "bold")],
    )
    styled.align("center", 10, character="＝")
    assert styled.plain == " ＝中文＝ "
    assert cell_len(styled.plain) == 10
    assert styled.spans == [Span(2, 3, "red"), Span(3, 4, "bold")]
    assert styled.plain[2:3] == "中"
    assert styled.plain[3:4] == "文"

    console = _make_console(width=20)
    rendered_segs = list(console.render(styled, console.options.update(width=20)))
    rendered_line = "".join(seg.text for seg in rendered_segs).rstrip("\n")
    assert rendered_line == " ＝中文＝ "
    assert cell_len(rendered_line) == 10

    # Styled ZWJ emoji with wide fill character
    zwj_w7 = Text("👩\u200d🔧", spans=[Span(0, 3, "cyan")])
    zwj_w7.align("center", 7, character="⭐")
    assert zwj_w7.plain == "⭐👩\u200d🔧⭐ "
    assert cell_len(zwj_w7.plain) == 7
    assert zwj_w7.spans == [Span(1, 4, "cyan")]
    assert zwj_w7.plain[1:4] == "👩\u200d🔧"

    zwj_w8 = Text("👩\u200d🔧", spans=[Span(0, 3, "cyan")])
    zwj_w8.align("center", 8, character="⭐")
    assert zwj_w8.plain == " ⭐👩\u200d🔧⭐ "
    assert cell_len(zwj_w8.plain) == 8
    assert zwj_w8.spans == [Span(2, 5, "cyan")]
    assert zwj_w8.plain[2:5] == "👩\u200d🔧"

    # Single-cell fill characters (default space & ASCII '-') match upstream behavior
    for fill in (" ", "-"):
        t_left = Text("中文", spans=[Span(0, 2, "red")])
        t_left.align("left", 7, character=fill)
        assert t_left.plain == f"中文{fill * 3}"
        assert t_left.spans == [Span(0, 2, "red")]

        t_center = Text("中文", spans=[Span(0, 2, "red")])
        t_center.align("center", 7, character=fill)
        assert t_center.plain == f"{fill}中文{fill * 2}"
        assert t_center.spans == [Span(1, 3, "red")]

        t_right = Text("中文", spans=[Span(0, 2, "red")])
        t_right.align("right", 7, character=fill)
        assert t_right.plain == f"{fill * 3}中文"
        assert t_right.spans == [Span(3, 5, "red")]

    # Non-positive and truncating widths with wide fill character
    t_zero = Text("中文测试", spans=[Span(0, 4, "bold")])
    t_zero.align("center", 0, character="＝")
    assert t_zero.plain == ""
    assert t_zero.spans == []

    t_crop = Text("中文测试", spans=[Span(0, 4, "bold")])
    t_crop.align("center", 3, character="＝")
    assert t_crop.plain == "中 "
    assert cell_len(t_crop.plain) == 3
    assert t_crop.spans == [Span(0, 2, "bold")]

    # Invalid multi-codepoint / empty fill character raises AssertionError when padding is needed
    for bad_char in ("", "==", "👩\u200d🔧"):
        with pytest.raises(AssertionError, match="length 1"):
            Text("中文").align("left", 5, character=bad_char)

    # Dynamic UNICODE_VERSION: U+1F680 is width 1 in 8.0.0 and width 2 in 17.0.0
    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    t_v8_center = Text("中文", spans=[Span(0, 2, "yellow")])
    t_v8_center.align("center", 10, character="🚀")
    assert t_v8_center.plain == "🚀🚀🚀中文🚀🚀🚀"
    assert cell_len(t_v8_center.plain, "8.0.0") == 10
    assert t_v8_center.spans == [Span(3, 5, "yellow")]

    t_v8_left = Text("中文")
    t_v8_left.align("left", 7, character="🚀")
    assert t_v8_left.plain == "中文🚀🚀🚀"
    assert cell_len(t_v8_left.plain, "8.0.0") == 7

    t_v8_right = Text("中文")
    t_v8_right.align("right", 7, character="🚀")
    assert t_v8_right.plain == "🚀🚀🚀中文"
    assert cell_len(t_v8_right.plain, "8.0.0") == 7

    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    t_v17_center = Text("中文", spans=[Span(0, 2, "yellow")])
    t_v17_center.align("center", 10, character="🚀")
    assert t_v17_center.plain == " 🚀中文🚀 "
    assert cell_len(t_v17_center.plain, "17.0.0") == 10
    assert t_v17_center.spans == [Span(2, 4, "yellow")]

    t_v17_left = Text("中文")
    t_v17_left.align("left", 7, character="🚀")
    assert t_v17_left.plain == "中文🚀 "
    assert cell_len(t_v17_left.plain, "17.0.0") == 7

    t_v17_right = Text("中文")
    t_v17_right.align("right", 7, character="🚀")
    assert t_v17_right.plain == " 🚀中文"
    assert cell_len(t_v17_right.plain, "17.0.0") == 7


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")


def _render_raw_ansi_lines(renderable: object, width: int = 80) -> list[str]:
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=width,
        height=40,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )
    console.print(renderable)
    return buffer.getvalue().splitlines()


def _assert_no_mid_grapheme_ansi_line(
    raw_line: str, unicode_version: str = "auto"
) -> None:
    plain = _ANSI_ESCAPE_RE.sub("", raw_line)
    graphemes, _ = split_graphemes(plain, unicode_version)
    boundaries: set[int] = {0, len(plain)}
    for g_start, g_end, _ in graphemes:
        boundaries.add(g_start)
        boundaries.add(g_end)
    plain_offset = 0
    cursor = 0
    for match in _ANSI_ESCAPE_RE.finditer(raw_line):
        plain_offset += match.start() - cursor
        assert plain_offset in boundaries, (
            f"ANSI escape {match.group(0)!r} split grapheme at offset {plain_offset} "
            f"in {plain!r} (raw={raw_line!r})"
        )
        cursor = match.end()


def test_highlight_keycap_and_zwj_panel_fit_alignment_and_no_truncation() -> None:
    """highlight_regex and highlight_words never split keycap/ZWJ graphemes or corrupt Panel.fit."""
    # Bug 1: keycap 1️⃣ with highlight_regex(r"\d+") and highlight_words(["1"])
    keycap_plain = "步骤 1\ufe0f\u20e3 完成"
    baseline_keycap = [
        _ANSI_ESCAPE_RE.sub("", line)
        for line in _render_raw_ansi_lines(
            Panel.fit(Text(keycap_plain), box=box.SQUARE), width=40
        )
    ]
    expected_kc_width = cell_len(baseline_keycap[0])
    assert [cell_len(line) for line in baseline_keycap] == [expected_kc_width] * 3

    t_kc_regex = Text(keycap_plain)
    assert t_kc_regex.highlight_regex(r"\d+", "cyan") == 0
    assert t_kc_regex.spans == []

    t_kc_words = Text(keycap_plain)
    assert t_kc_words.highlight_words(["1"], "cyan") == 0
    assert t_kc_words.spans == []

    for candidate in (t_kc_regex, t_kc_words):
        raw_lines = _render_raw_ansi_lines(
            Panel.fit(candidate, box=box.SQUARE), width=40
        )
        plain_lines = [_ANSI_ESCAPE_RE.sub("", line) for line in raw_lines]
        assert len(raw_lines) == 3
        assert plain_lines == baseline_keycap
        assert [cell_len(line) for line in plain_lines] == [expected_kc_width] * 3
        assert "1\ufe0f\u20e3" in raw_lines[1]
        for raw_line in raw_lines:
            _assert_no_mid_grapheme_ansi_line(raw_line)

    # Bug 2: ZWJ 👩‍🔧 with highlight_words(["👩"]) / highlight_regex("👩") keeps trailing "师" intact
    zwj_plain = "团队 👩\u200d🔧 工程师"
    baseline_zwj = [
        _ANSI_ESCAPE_RE.sub("", line)
        for line in _render_raw_ansi_lines(
            Panel.fit(Text(zwj_plain), box=box.SQUARE), width=40
        )
    ]
    expected_zwj_width = cell_len(baseline_zwj[0])
    assert [cell_len(line) for line in baseline_zwj] == [expected_zwj_width] * 3

    t_zwj_words = Text(zwj_plain)
    assert t_zwj_words.highlight_words(["👩"], "bold") == 0
    assert t_zwj_words.spans == []

    t_zwj_regex = Text(zwj_plain)
    assert t_zwj_regex.highlight_regex("👩", "bold") == 0
    assert t_zwj_regex.spans == []

    for candidate in (t_zwj_words, t_zwj_regex):
        raw_lines = _render_raw_ansi_lines(
            Panel.fit(candidate, box=box.SQUARE), width=40
        )
        plain_lines = [_ANSI_ESCAPE_RE.sub("", line) for line in raw_lines]
        assert len(raw_lines) == 3
        assert plain_lines == baseline_zwj
        assert "工程师" in plain_lines[1]
        assert "👩\u200d🔧" in raw_lines[1]
        assert [cell_len(line) for line in plain_lines] == [expected_zwj_width] * 3
        for raw_line in raw_lines:
            _assert_no_mid_grapheme_ansi_line(raw_line)


@pytest.mark.parametrize(
    "sample,partial,whole",
    [
        ("步骤 1\ufe0f\u20e3 完成", "1", "1\ufe0f\u20e3"),
        ("步骤 1\u20e3 完成", "1", "1\u20e3"),
        ("团队 👩\u200d🔧 工程师", "👩", "👩\u200d🔧"),
        ("团队 👩\u200d🔧 工程师", "🔧", "👩\u200d🔧"),
        ("天气 ☀\ufe0f 晴朗", "☀", "☀\ufe0f"),
        ("喜欢 ❤\ufe0f 你", "❤", "❤\ufe0f"),
        ("指示 ☝\U0001f3fd 方向", "☝", "☝\U0001f3fd"),
        ("点赞 👍\U0001f3fd 完成", "👍", "👍\U0001f3fd"),
        ("国旗 🇨🇳 欢迎", "🇨", "🇨🇳"),
        ("国旗 🇨🇳 欢迎", "🇳", "🇨🇳"),
        (
            "旗帜 🏴\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f 好",
            "🏴",
            "🏴\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f",
        ),
    ],
)
def test_highlight_regex_and_words_protect_all_emoji_grapheme_categories(
    sample: str, partial: str, whole: str
) -> None:
    """Partial mid-grapheme matches are skipped while whole-grapheme matches succeed cleanly."""
    whole_start = sample.index(whole)
    whole_end = whole_start + len(whole)

    # Partial matches must be rejected by both highlight_regex and highlight_words
    t_partial_regex = Text(sample)
    assert t_partial_regex.highlight_regex(re.escape(partial), "cyan") == 0
    assert t_partial_regex.spans == []

    t_partial_words = Text(sample)
    assert t_partial_words.highlight_words([partial], "cyan") == 0
    assert t_partial_words.spans == []

    # Whole-grapheme matches must succeed and render with aligned borders and 0 splits
    t_whole_regex = Text(sample)
    assert t_whole_regex.highlight_regex(re.escape(whole), "cyan") == 1
    assert t_whole_regex.spans == [Span(whole_start, whole_end, "cyan")]

    t_whole_words = Text(sample)
    assert t_whole_words.highlight_words([whole], "cyan") == 1
    assert t_whole_words.spans == [Span(whole_start, whole_end, "cyan")]

    baseline_width = cell_len(sample) + 4
    for candidate in (t_whole_regex, t_whole_words):
        raw_lines = _render_raw_ansi_lines(
            Panel.fit(candidate, box=box.SQUARE), width=60
        )
        plain_lines = [_ANSI_ESCAPE_RE.sub("", line) for line in raw_lines]
        assert len(raw_lines) == 3
        assert [cell_len(line) for line in plain_lines] == [baseline_width] * 3
        assert whole in raw_lines[1]
        for raw_line in raw_lines:
            _assert_no_mid_grapheme_ansi_line(raw_line)


def test_highlight_mixed_protected_and_standalone_matches() -> None:
    """Mid-grapheme matches are skipped while standalone and adjacent whole graphemes still match."""
    sample = "步骤 1\ufe0f\u20e3 和 1"
    t_regex = Text(sample)
    assert t_regex.highlight_regex(r"\d+", "cyan") == 1
    assert t_regex.spans == [Span(9, 10, "cyan")]

    t_words = Text(sample)
    assert t_words.highlight_words(["1"], "cyan") == 1
    assert t_words.spans == [Span(9, 10, "cyan")]

    # Case-insensitive highlight_words skips mid-grapheme "A" in ZWJ and highlights standalone "a"
    t_ci = Text("A\u200d🔥 a")
    assert t_ci.highlight_words(["a"], "bold", case_sensitive=False) == 1
    assert t_ci.spans == [Span(4, 5, "bold")]

    # Whole grapheme directly adjacent to CJK (no ASCII space separator) still matches cleanly
    t_adj = Text("步骤1\ufe0f\u20e3完成")
    assert t_adj.highlight_words(["1\ufe0f\u20e3"], "cyan") == 1
    assert t_adj.spans == [Span(2, 5, "cyan")]

    t_adj_regex = Text("步骤1\ufe0f\u20e3完成")
    assert t_adj_regex.highlight_regex(r"1\ufe0f\u20e3", "cyan") == 1
    assert t_adj_regex.spans == [Span(2, 5, "cyan")]


def test_highlight_regex_callable_style_named_groups_and_count_semantics() -> None:
    """Callable style, named groups, style=None, and duck regexes preserve exact count semantics."""
    # 1. Callable style is NOT called on skipped mid-grapheme match, IS called on valid match
    #    and preserves count += 1 even when returning None.
    seen: list[str] = []

    def return_none(matched: str) -> Style | None:
        seen.append(matched)
        return None

    t_call = Text("步骤 1\ufe0f\u20e3 和 1")
    assert t_call.highlight_regex(r"\d+", return_none) == 1
    assert seen == ["1"]
    assert t_call.spans == []

    seen.clear()
    t_call_skip_all = Text("步骤 1\ufe0f\u20e3 完成")
    assert t_call_skip_all.highlight_regex(r"\d+", return_none) == 0
    assert seen == []
    assert t_call_skip_all.spans == []

    # 2. Named-group partial survival matching ReprHighlighter: x=1️⃣ keeps attrib_name, drops attrib_value
    t_named = Text("x=1\ufe0f\u20e3")
    assert (
        t_named.highlight_regex(
            r"(?P<attrib_name>x)=(?P<attrib_value>\d+)", style_prefix="repr."
        )
        == 1
    )
    assert t_named.spans == [Span(0, 1, "repr.attrib_name")]

    # 3. Named-group where every group splits protected grapheme -> count == 0, spans == []
    t_named_all_split = Text("步骤 1\ufe0f\u20e3 完成")
    assert t_named_all_split.highlight_regex(r"(?P<num>\d+)") == 0
    assert t_named_all_split.spans == []

    # 4. Whole-match callable + named groups: whole match splits (callable skipped), valid group survives
    seen.clear()
    t_mixed_call = Text("x=1\ufe0f\u20e3")
    assert (
        t_mixed_call.highlight_regex(
            r"(?P<attrib_name>x)=(?P<attrib_value>\d+)", style=return_none
        )
        == 1
    )
    assert seen == []
    assert t_mixed_call.spans == [Span(0, 1, "attrib_name")]

    # 5. style=None with no named groups skips mid-grapheme match and counts standalone match
    t_none_style = Text("步骤 1\ufe0f\u20e3 和 1")
    assert t_none_style.highlight_regex(r"\d+", style=None) == 1
    assert t_none_style.spans == []

    # 6. Unhashable duck-typed regex (groupdict() path) protects mid-grapheme groups
    duck = _UnhashableDuckRegex(r"(?P<attrib_name>x)=(?P<attrib_value>\d+)")
    t_duck = Text("x=1\ufe0f\u20e3")
    assert (
        t_duck.highlight_regex(cast("re.Pattern[str]", duck), style_prefix="repr.") == 1
    )
    assert t_duck.spans == [Span(0, 1, "repr.attrib_name")]


def test_highlight_regex_and_words_unicode_version_nfd_and_lazy_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dynamic UNICODE_VERSION, NFD/ASCII/CJK invariance, and lazy O(1) fast path all hold."""
    # 1. Dynamic UNICODE_VERSION: RI flags ("17.0.0" merges pair vs "5.2.0" splits pair)
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    t_ri_17_words = Text("🇨🇳")
    assert t_ri_17_words.highlight_words(["🇨"], "cyan") == 0
    assert t_ri_17_words.spans == []
    t_ri_17_regex = Text("🇨🇳")
    assert t_ri_17_regex.highlight_regex("🇨", "cyan") == 0
    assert t_ri_17_regex.spans == []
    t_ri_17_whole = Text("🇨🇳")
    assert t_ri_17_whole.highlight_words(["🇨🇳"], "cyan") == 1
    assert t_ri_17_whole.spans == [Span(0, 2, "cyan")]

    monkeypatch.setenv("UNICODE_VERSION", "5.2.0")
    t_ri_52_words = Text("🇨🇳")
    assert t_ri_52_words.highlight_words(["🇨"], "cyan") == 1
    assert t_ri_52_words.spans == [Span(0, 1, "cyan")]
    t_ri_52_regex = Text("🇨🇳")
    assert t_ri_52_regex.highlight_regex("🇨", "cyan") == 1
    assert t_ri_52_regex.spans == [Span(0, 1, "cyan")]

    # 2. Dynamic UNICODE_VERSION: skin-tone (7.0.0 unmerged vs 8.0.0 width-1 merged vs 9.0.0 width-2 merged) & VS16
    monkeypatch.setenv("UNICODE_VERSION", "7.0.0")
    t_skin_7 = Text("☝\U0001f3fd")
    assert t_skin_7.highlight_words(["☝"], "cyan") == 1
    assert t_skin_7.spans == [Span(0, 1, "cyan")]

    for version, expected_skin_w in (("8.0.0", 1), ("9.0.0", 2)):
        monkeypatch.setenv("UNICODE_VERSION", version)
        for sample, partial in (
            ("☝\U0001f3fd", "☝"),
            ("👍\U0001f3fd", "👍"),
            ("☀\ufe0f", "☀"),
        ):
            tw = Text(sample)
            assert tw.highlight_words([partial], "cyan") == 0
            assert tw.spans == []
            tr = Text(sample)
            assert tr.highlight_regex(re.escape(partial), "cyan") == 0
            assert tr.spans == []
            t_whole = Text(sample)
            assert t_whole.highlight_words([sample], "cyan") == 1
            assert t_whole.spans == [Span(0, len(sample), "cyan")]
            raw_lines = _render_raw_ansi_lines(
                Panel.fit(t_whole, box=box.SQUARE), width=40
            )
            plain_lines = [_ANSI_ESCAPE_RE.sub("", line) for line in raw_lines]
            expected_panel_w = (2 if sample == "☀\ufe0f" else expected_skin_w) + 4
            assert [cell_len(line, version) for line in plain_lines] == [
                expected_panel_w
            ] * 3
            for raw_line in raw_lines:
                _assert_no_mid_grapheme_ansi_line(raw_line, unicode_version=version)

    monkeypatch.delenv("UNICODE_VERSION", raising=False)

    # 3. Ordinary NFD combining marks, pure ASCII, pure CJK, single-codepoint emoji stay invariant
    t_nfd_regex = Text("cafe\u0301")
    assert t_nfd_regex.highlight_regex(r"\w+", "cyan") == 1
    assert t_nfd_regex.spans == [Span(0, 4, "cyan")]

    t_nfd_words = Text("cafe\u0301")
    assert t_nfd_words.highlight_words(["cafe"], "cyan") == 1
    assert t_nfd_words.spans == [Span(0, 4, "cyan")]

    t_plain_mix = Text("你好 🚀 hello")
    assert t_plain_mix.highlight_words(["你好", "🚀", "hello"], "bold") == 3
    assert t_plain_mix.spans == [
        Span(0, 2, "bold"),
        Span(3, 4, "bold"),
        Span(5, 10, "bold"),
    ]

    # 4. O(1) lazy fast path: split_graphemes is NOT called for ASCII/CJK/NFD/single-emoji
    #    or when match boundaries do not touch protected graphemes.
    calls = 0
    real_split_graphemes = split_graphemes

    def _counting_split_graphemes(
        text: str, unicode_version: str = "auto"
    ) -> tuple[list[tuple[int, int, int]], int]:
        nonlocal calls
        calls += 1
        return real_split_graphemes(text, unicode_version)

    monkeypatch.setattr(rich_text, "split_graphemes", _counting_split_graphemes)

    for fast_sample, pattern, word in (
        ("hello 123 world", r"\d+", "123"),
        ("简体中文 456 测试", r"\d+", "456"),
        ("cafe\u0301 789", r"\w+", "cafe"),
        ("rocket 🚀 launch", r"🚀", "🚀"),
        ("hello 1\ufe0f\u20e3 world", r"hello|world", "hello"),
    ):
        assert Text(fast_sample).highlight_regex(pattern, "cyan") >= 1
        assert Text(fast_sample).highlight_words([word], "cyan") >= 1
    assert calls == 0

    # Touching a protected grapheme boundary invokes split_graphemes lazily and skips the split
    assert Text("步骤 1\ufe0f\u20e3 完成").highlight_words(["1"], "cyan") == 0
    assert calls > 0


class _ForcedSlowText(Text):
    """Text subclass bypassing ``type(self) is Text`` fast paths for differential parity."""


def _link_id_pattern(
    segments: list[Segment], input_link_ids: dict[str, int]
) -> list[tuple[str, int] | str | None]:
    """Canonicalize per-segment ``_link_id`` identity & sharing relationships."""
    fresh_map: dict[str, int] = {}
    pattern: list[tuple[str, int] | str | None] = []
    for seg in segments:
        style = seg.style
        if style is None:
            pattern.append(None)
        elif not style._link_id:
            pattern.append("")
        elif style._link_id in input_link_ids:
            pattern.append(("input", input_link_ids[style._link_id]))
        else:
            fresh_idx = fresh_map.get(style._link_id)
            if fresh_idx is None:
                fresh_idx = len(fresh_map)
                fresh_map[style._link_id] = fresh_idx
            pattern.append(("fresh", fresh_idx))
    return pattern


def _assert_segments_exact_parity(
    fast_segments: list[Segment],
    slow_segments: list[Segment],
    input_link_ids: dict[str, int],
) -> None:
    assert fast_segments == slow_segments
    assert [seg.style is None for seg in fast_segments] == [
        seg.style is None for seg in slow_segments
    ]
    assert _link_id_pattern(fast_segments, input_link_ids) == _link_id_pattern(
        slow_segments, input_link_ids
    )


def _reference_text_render(
    text: Text, console: Console, end: str = ""
) -> list[Segment]:
    """Independent reference implementation of ``Text.render`` sweep semantics."""
    plain = text.plain
    if not text._spans:
        out = [Segment(plain)]
        if end:
            out.append(Segment(end))
        return out

    null_style = Style.null()
    enumerated_spans = list(enumerate(text._spans, 1))
    style_map = {
        index: console.get_style(span.style, default=null_style)
        for index, span in enumerated_spans
    }
    style_map[0] = console.get_style(text.style, default=null_style)
    events = [
        (0, False, 0),
        *((span.start, False, index) for index, span in enumerated_spans),
        *((span.end, True, index) for index, span in enumerated_spans),
        (len(plain), True, 0),
    ]
    events.sort(key=lambda item: (item[0], item[1]))

    stack: list[int] = []
    style_cache: dict[tuple[int, ...], Style] = {}
    span_link_ids: dict[int, str] = {}
    if style_map[0]._link:
        span_link_ids[0] = style_map[0]._link_id
    out = []
    for (offset, leaving, style_id), (next_offset, _, _) in zip(events, events[1:]):
        if leaving:
            stack.remove(style_id)
        else:
            stack.append(style_id)
        if next_offset > offset:
            key = tuple(sorted(stack))
            cached = style_cache.get(key)
            if cached is None:
                cached = Style.combine(style_map[sid] for sid in key)
                if len(key) > 1 and cached._link:
                    for sid in reversed(key):
                        if style_map[sid]._link:
                            link_id = span_link_ids.get(sid)
                            if link_id is None:
                                span_link_ids[sid] = cached._link_id
                            else:
                                cached._link_id = link_id
                            break
                style_cache[key] = cached
            out.append(Segment(plain[offset:next_offset], cached))
    if end:
        out.append(Segment(end))
    return out


def _make_themed_console(
    width: int = 20, *, theme: Theme | None = None, tab_size: int = 8
) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=25,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        tab_size=tab_size,
        theme=theme,
        _environ={},
    )


def _build_span_variants(
    plain: str, linked_style: Style
) -> list[tuple[str, list[Span]]]:
    n = len(plain)
    variants: list[tuple[str, list[Span]]] = [("empty", [])]
    if n >= 1:
        mid = max(1, n // 2)
        disjoint: list[Span] = [Span(0, mid, "green")]
        if mid < n:
            disjoint.append(Span(mid, n, "cyan"))
        variants.append(("disjoint", disjoint))

        overlapping: list[Span] = [Span(0, n, "bold"), Span(0, mid, "italic")]
        if mid < n:
            overlapping.append(Span(max(0, mid - 1), n, "underline"))
        variants.append(("overlapping", overlapping))

        repeated_link: list[Span] = [Span(0, 1, linked_style)]
        if n >= 3:
            repeated_link.append(Span(n - 1, n, linked_style))
        if n >= 2:
            repeated_link.append(Span(1, min(2, n), "none"))
        variants.append(("repeated_linked", repeated_link))

        variants.append(
            (
                "repeated_link_str",
                [Span(0, 1, "link https://b")]
                + ([Span(n - 1, n, "link https://b")] if n >= 3 else []),
            )
        )
        variants.append(("empty_span", [Span(0, 0, "red")]))
        variants.append(("negative_oob", [Span(-2, n + 3, "magenta")]))
        if n >= 2:
            variants.append(("inverted", [Span(n, 0, "yellow")]))
    else:
        variants.append(("empty_span", [Span(0, 0, "red")]))
        variants.append(("oob_on_empty", [Span(0, 2, "red")]))
    return variants


def _render_or_exc(
    console: Console, text: Text, opts: ConsoleOptions
) -> tuple[list[Segment] | None, type[BaseException] | None]:
    try:
        return list(console.render(text, opts)), None
    except Exception as exc:
        return None, type(exc)


def _assert_render_exact_parity(
    console: Console,
    opts: ConsoleOptions,
    fast_text: Text,
    slow_text: Text,
    input_link_ids: dict[str, int],
) -> None:
    fast_segs, fast_exc = _render_or_exc(console, fast_text, opts)
    slow_segs, slow_exc = _render_or_exc(console, slow_text, opts)
    assert fast_exc is slow_exc
    if fast_segs is not None and slow_segs is not None:
        _assert_segments_exact_parity(fast_segs, slow_segs, input_link_ids)


@pytest.mark.parametrize(
    "plain",
    [
        "",
        "ascii",
        "   ",
        "東京 🚀",
        "中文测试   ",
        "e\u0301   ",
        "\x1b[31mhi\x1b[0m",
        "\u200d🔥",
        "a\tb",
        "a\nb",
    ],
)
def test_text_console_fast_path_differential_parity(plain: str) -> None:
    """Text fast paths match _ForcedSlowText byte-for-byte including style-is-None and _link_id sharing."""
    link_style = Style(link="https://a")
    span_link_style = Style(link="https://span")
    meta_style = Style.from_meta({"action": plain})
    input_link_ids = {
        s._link_id: idx
        for idx, s in enumerate((link_style, span_link_style, meta_style))
        if s._link_id
    }

    styles: tuple[StyleType, ...] = (
        "",
        "red",
        "none",
        link_style,
        Style.null(),
        meta_style,
    )
    justifies: tuple[JustifyMethod, ...] = (
        "default",
        "left",
        "center",
        "right",
        "full",
    )
    overflows: tuple[OverflowMethod, ...] = ("fold", "crop", "ellipsis", "ignore")
    span_variants = _build_span_variants(plain, span_link_style)
    console = _make_themed_console(width=12)

    case_idx = 0
    for width in (6, 12):
        for style in styles:
            for _, spans in span_variants:
                for justify in justifies:
                    for overflow in overflows:
                        for no_wrap in (False, True):
                            end = "" if (case_idx & 1) == 0 else "\n"
                            case_idx += 1
                            opts = console.options.update(
                                width=width,
                                justify=justify,
                                overflow=overflow,
                                no_wrap=no_wrap,
                            )
                            fast_text = Text(
                                plain, style=style, spans=list(spans), end=end
                            )
                            slow_text = _ForcedSlowText(
                                plain, style=style, spans=list(spans), end=end
                            )
                            _assert_render_exact_parity(
                                console, opts, fast_text, slow_text, input_link_ids
                            )


@pytest.mark.parametrize("theme_kind", ["default", "empty_bold", "empty_link"])
def test_text_console_fast_path_themes_and_end_parity(theme_kind: str) -> None:
    """Custom Theme({'': ...}) and both end='' / end='\\n' preserve exact Segment & _link_id parity."""
    link_style = Style(link="https://a")
    span_link_style = Style(link="https://span")
    theme_link_style = Style(link="https://theme")
    theme: Theme | None
    if theme_kind == "default":
        theme = None
    elif theme_kind == "empty_bold":
        theme = Theme({"": "bold"})
    else:
        theme = Theme({"": theme_link_style})

    input_link_ids = {
        s._link_id: idx
        for idx, s in enumerate((link_style, span_link_style, theme_link_style))
        if s._link_id
    }
    styles: tuple[StyleType, ...] = ("", "red", "none", link_style, Style.null())
    justifies: tuple[JustifyMethod, ...] = (
        "default",
        "left",
        "center",
        "right",
        "full",
    )
    overflows: tuple[OverflowMethod, ...] = ("fold", "crop", "ellipsis", "ignore")
    console = _make_themed_console(width=12, theme=theme)

    for plain in ("", "ascii", "   ", "東京 🚀", "中文测试   ", "a\nb"):
        for _, spans in _build_span_variants(plain, span_link_style)[:5]:
            for style in styles:
                for justify in justifies:
                    for overflow in overflows:
                        for end in ("", "\n"):
                            opts = console.options.update(
                                width=12, justify=justify, overflow=overflow
                            )
                            fast_text = Text(
                                plain, style=style, spans=list(spans), end=end
                            )
                            slow_text = _ForcedSlowText(
                                plain, style=style, spans=list(spans), end=end
                            )
                            _assert_render_exact_parity(
                                console, opts, fast_text, slow_text, input_link_ids
                            )


def test_text_console_fast_path_all_unicode_versions_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fast path matches _ForcedSlowText across all 21 UNICODE_VERSIONs."""
    samples = ("🚀", "☝\U0001f3fd", "☀\ufe0f", "🇨🇳", "\u200d🔥")
    justifies: tuple[JustifyMethod, ...] = (
        "default",
        "left",
        "center",
        "right",
        "full",
    )
    overflows: tuple[OverflowMethod, ...] = ("fold", "crop", "ellipsis", "ignore")
    link_style = Style(link="https://u")
    input_link_ids = {link_style._link_id: 0}
    console = _make_themed_console(width=6)

    for version in UNICODE_VERSIONS:
        monkeypatch.setenv("UNICODE_VERSION", version)
        for sample in samples:
            span_sets: tuple[list[Span], ...] = (
                [],
                [Span(0, len(sample), "cyan")],
                [Span(0, len(sample), link_style)],
            )
            for style in ("", "red", link_style):
                for spans in span_sets:
                    for width in (1, 2, 6):
                        for justify in justifies:
                            for overflow in overflows:
                                opts = console.options.update(
                                    width=width, justify=justify, overflow=overflow
                                )
                                fast_text = Text(
                                    sample,
                                    style=style,
                                    spans=list(spans),
                                    end="",
                                )
                                slow_text = _ForcedSlowText(
                                    sample,
                                    style=style,
                                    spans=list(spans),
                                    end="",
                                )
                                _assert_render_exact_parity(
                                    console, opts, fast_text, slow_text, input_link_ids
                                )


def test_text_render_direct_parity_disjoint_overlapping_and_links() -> None:
    """Direct Text.render matches reference sweep on disjoint, overlapping, linked, and edge spans."""
    base_link = Style(link="https://base")
    span_link = Style(link="https://span")
    input_link_ids = {base_link._link_id: 0, span_link._link_id: 1}

    cases: list[tuple[str, StyleType, list[Span]]] = [
        ("hello", "", []),
        ("hello", "red", []),
        ("hello world", "", [Span(0, 5, "bold"), Span(6, 11, "cyan")]),
        ("hello world", "red", [Span(0, 5, "bold"), Span(6, 11, "none")]),
        ("hello world", base_link, [Span(0, 5, "bold"), Span(6, 11, "none")]),
        (
            "a b c",
            "",
            [Span(0, 1, span_link), Span(2, 3, span_link), Span(4, 5, "red")],
        ),
        (
            "a b c",
            base_link,
            [Span(0, 1, "red"), Span(2, 3, "red"), Span(4, 5, "blue")],
        ),
        (
            "abcdef",
            "red",
            [Span(0, 4, "bold"), Span(2, 6, "italic"), Span(1, 5, span_link)],
        ),
        (
            "abcdef",
            base_link,
            [Span(0, 4, "bold"), Span(2, 6, "italic"), Span(1, 3, "none")],
        ),
        ("abcdef", "", [Span(3, 6, "red"), Span(0, 2, "blue")]),
        ("abc", "red", [Span(1, 1, "blue")]),
        ("abc", "red", [Span(-2, 2, "blue")]),
        ("abc", "red", [Span(1, 10, "blue")]),
        ("", "red", [Span(0, 0, "blue")]),
    ]

    for theme in (None, Theme({"": "bold"}), Theme({"": Style(link="https://t")})):
        console = _make_themed_console(width=20, theme=theme)
        for plain, style, spans in cases:
            for end in ("", "\n"):
                text = Text(plain, style=style, spans=list(spans), end=end)
                actual = list(text.render(console, end=end))
                expected = _reference_text_render(text, console, end=end)
                _assert_segments_exact_parity(actual, expected, input_link_ids)


def test_text_fast_paths_bypass_wrap_join_and_default_justify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-line styled/span Text bypasses wrap & join; 1-line wrapped bypasses join; default justify skips Lines._justify_resolved."""
    console = _make_themed_console(width=20)
    wrap_calls = 0
    join_calls = 0
    justify_calls = 0

    real_wrap_resolved = Text._wrap_resolved
    real_join = Text.join
    real_justify_resolved = Lines._justify_resolved

    def _counting_wrap_resolved(
        self: Text,
        console: Console,
        width: int,
        *,
        justify: JustifyMethod | None = None,
        overflow: OverflowMethod | None = None,
        tab_size: int = 8,
        no_wrap: bool | None = None,
        resolved_version: str | None = None,
    ) -> tuple[Lines, str | None]:
        nonlocal wrap_calls
        wrap_calls += 1
        return real_wrap_resolved(
            self,
            console,
            width,
            justify=justify,
            overflow=overflow,
            tab_size=tab_size,
            no_wrap=no_wrap,
            resolved_version=resolved_version,
        )

    def _counting_join(self: Text, lines: list[Text] | Lines) -> Text:
        nonlocal join_calls
        join_calls += 1
        return real_join(self, lines)

    def _counting_justify_resolved(
        self: Lines,
        console: Console,
        width: int,
        justify: JustifyMethod = "left",
        overflow: OverflowMethod = "fold",
        resolved_version: str | None = None,
    ) -> str | None:
        nonlocal justify_calls
        justify_calls += 1
        return real_justify_resolved(
            self, console, width, justify, overflow, resolved_version
        )

    monkeypatch.setattr(Text, "_wrap_resolved", _counting_wrap_resolved)
    monkeypatch.setattr(Text, "join", _counting_join)
    monkeypatch.setattr(Lines, "_justify_resolved", _counting_justify_resolved)

    # 1. Pre-wrap fast path handles styled ASCII, CJK/emoji, disjoint & overlapping spans without wrap/join
    for sample_text in (
        Text("hello", style="bold red"),
        Text("東京 🚀", style="green"),
        Text(
            "hello world", style="blue", spans=[Span(0, 5, "bold"), Span(6, 11, "cyan")]
        ),
        Text("東京 🚀", spans=[Span(0, 2, "bold"), Span(1, 4, "italic")]),
        Text("overflowing line", style="red", overflow="ignore"),
    ):
        for justify in ("default", "left", "center", "right", "full"):
            opts = console.options.update(width=20, justify=justify)
            list(console.render(sample_text, opts))
    assert wrap_calls == 0
    assert join_calls == 0

    # 2. Post-wrap 1-line join bypass: 1-line text forced through _wrap_resolved() skips Text("\n").join(lines)
    cropped_text = Text(
        "hello world",
        style="red",
        spans=[Span(0, 5, "bold")],
        overflow="crop",
        no_wrap=True,
    )
    list(
        console.render(cropped_text, console.options.update(width=5, justify="default"))
    )
    assert wrap_calls == 1
    assert join_calls == 0
    assert justify_calls == 0

    # Multi-line wrapped styled text still joins lines (sanity check on instrumentation)
    multiline_text = Text("hello world", style="red", overflow="fold")
    list(
        console.render(
            multiline_text, console.options.update(width=5, justify="default")
        )
    )
    assert wrap_calls == 2
    assert join_calls == 1
    assert justify_calls == 0

    # 3. Text.wrap with justify="default" skips Lines._justify_resolved, while justify="left" calls it
    justify_calls = 0
    Text("line1\nline2", style="cyan").wrap(console, 20, justify="default")
    assert justify_calls == 0
    Text("line1\nline2", style="cyan").wrap(console, 20, justify="left")
    assert justify_calls > 0


def test_text_rich_console_and_render_return_iterators_and_skip_cell_len_on_double_len_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text.__rich_console__/render return iterators and skip cell_len when plain_len * 2 <= width."""
    console = _make_themed_console(width=20)
    opts = console.options.update(width=20, justify="default", overflow="fold")

    # Direct next() on both __rich_console__ and render must work without iter()
    spanned = Text("中文 🚀", style="bold", spans=[Span(0, 2, "cyan")], end="\n")
    it_console = spanned.__rich_console__(console, opts)
    assert isinstance(it_console, Iterator)
    first_console_seg = next(it_console)
    rest_console_segs = [first_console_seg, *it_console]
    assert rest_console_segs == list(
        _ForcedSlowText(
            "中文 🚀", style="bold", spans=[Span(0, 2, "cyan")], end="\n"
        ).__rich_console__(console, opts)
    )

    it_render = spanned.render(console, end="\n")
    assert isinstance(it_render, Iterator)
    first_render_seg = next(it_render)
    assert [first_render_seg, *it_render] == _reference_text_render(
        spanned, console, end="\n"
    )

    cell_len_calls = 0
    resolve_calls = 0
    real_cell_len = cell_len
    real_resolve = _resolve_unicode_version

    def _counting_cell_len(text: str, unicode_version: str = "auto") -> int:
        nonlocal cell_len_calls
        cell_len_calls += 1
        return real_cell_len(text, unicode_version)

    def _counting_resolve(version: str = "auto") -> str:
        nonlocal resolve_calls
        resolve_calls += 1
        return real_resolve(version)

    monkeypatch.setattr(rich_text, "cell_len", _counting_cell_len)
    monkeypatch.setattr(rich_text, "_resolve_unicode_version", _counting_resolve)

    # plain_len * 2 <= width with justify in ("default", "full") skips cell_len & version resolution
    fast_justifies: tuple[JustifyMethod, ...] = ("default", "full")
    for plain, width in (("", 1), ("中文🚀", 6), ("北京节点 🚀", 14)):
        for justify in fast_justifies:
            cell_len_calls = 0
            resolve_calls = 0
            case_opts = console.options.update(
                width=width, justify=justify, overflow="fold"
            )
            fast = Text(
                plain,
                style="green",
                spans=[Span(0, len(plain), "bold")] if plain else [],
            )
            slow = _ForcedSlowText(
                plain,
                style="green",
                spans=[Span(0, len(plain), "bold")] if plain else [],
            )
            fast_segs = list(fast.__rich_console__(console, case_opts))
            assert cell_len_calls == 0
            assert resolve_calls == 0
            slow_segs = list(slow.__rich_console__(console, case_opts))
            assert fast_segs == slow_segs

    # Positive control: plain_len * 2 > width or justify="left" still measures via cell_len
    cell_len_calls = 0
    resolve_calls = 0
    list(
        Text("中文🚀").__rich_console__(
            console, console.options.update(width=5, justify="default")
        )
    )
    assert cell_len_calls >= 1
    assert resolve_calls >= 1

    cell_len_calls = 0
    resolve_calls = 0
    list(
        Text("中文🚀").__rich_console__(
            console, console.options.update(width=10, justify="left")
        )
    )
    assert cell_len_calls >= 1
    assert resolve_calls >= 1


def test_text_rich_measure_resolves_unicode_version_at_most_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text.__rich_measure__ resolves Unicode version at most once per call on multi-line CJK text."""
    console = _make_themed_console(width=60)
    opts = console.options
    resolve_calls = 0
    real_resolve = _resolve_unicode_version

    def _counting_resolve(version: str = "auto") -> str:
        nonlocal resolve_calls
        resolve_calls += 1
        return real_resolve(version)

    monkeypatch.setattr(rich_text, "_resolve_unicode_version", _counting_resolve)
    monkeypatch.setattr(rich_cells, "_resolve_unicode_version", _counting_resolve)

    # Pure printable ASCII multi-line resolves version 0 times
    resolve_calls = 0
    assert Text("hello world\nfoo bar\nbaz").__rich_measure__(
        console, opts
    ) == Measurement(5, 11)
    assert resolve_calls == 0

    # Multi-line CJK/emoji with and without tabs resolves version at most once
    samples = (
        "第一行 中文 测试\n第二行 日本語 🚀\n第三行 👩\u200d🔧 正常",
        "北京节点\tauth-api\t正常\n上海节点\tweb-api\t异常\n深圳节点\t\u200d🔥",
    )
    for sample in samples:
        resolve_calls = 0
        measured = Text(sample).__rich_measure__(console, opts)
        assert resolve_calls == 1
        expanded = Text(sample)
        expanded.expand_tabs(console.tab_size)
        expected_max = max(cell_len(line) for line in expanded.plain.splitlines())
        expected_min = max(cell_len(word) for word in sample.split())
        assert measured == Measurement(expected_min, expected_max)

    # Parity across all 21 UNICODE_VERSIONS
    for version in UNICODE_VERSIONS:
        monkeypatch.setenv("UNICODE_VERSION", version)
        sample = "🚀 ☝\U0001f3fd\n☀\ufe0f 🇨🇳\n\u200d🔥 中文"
        resolve_calls = 0
        measured = Text(sample).__rich_measure__(console, opts)
        assert resolve_calls == 1
        expected_max = max(cell_len(line, version) for line in sample.splitlines())
        expected_min = max(cell_len(word, version) for word in sample.split())
        assert measured == Measurement(expected_min, expected_max)


def test_text_wrap_skips_redundant_truncate_for_left_center_right_justify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text.wrap skips the redundant second line.truncate() for left/center/right justify on exact Text."""
    console = _make_themed_console(width=12)
    truncate_calls = 0
    resolved_calls = 0
    real_truncate = Text.truncate
    real_truncate_resolved = Text._truncate_resolved

    def _counting_truncate(
        self: Text,
        max_width: int,
        *,
        overflow: OverflowMethod | None = None,
        pad: bool = False,
    ) -> None:
        nonlocal truncate_calls
        truncate_calls += 1
        real_truncate(self, max_width, overflow=overflow, pad=pad)

    def _counting_truncate_resolved(
        self: Text,
        max_width: int,
        overflow: OverflowMethod | None,
        pad: bool,
        resolved_version: str | None,
    ) -> str | None:
        nonlocal resolved_calls
        resolved_calls += 1
        return real_truncate_resolved(self, max_width, overflow, pad, resolved_version)

    monkeypatch.setattr(Text, "truncate", _counting_truncate)
    monkeypatch.setattr(Text, "_truncate_resolved", _counting_truncate_resolved)

    all_justifies: tuple[JustifyMethod, ...] = (
        "left",
        "center",
        "right",
        "default",
        "full",
    )
    for justify in all_justifies:
        truncate_calls = 0
        resolved_calls = 0
        Text("第一行\n第二行", style="cyan").wrap(console, 10, justify=justify)
        # Never calls public truncate() on exact Text; skips redundant second truncate!
        assert truncate_calls == 0
        if justify in ("left", "full"):
            assert resolved_calls == 2
        else:
            # center/right inline single-measure justify; default skips via already_fits
            assert resolved_calls == 0

    # Text subclass still runs the trailing truncate loop in Text.wrap (2 in justify + 2 trailing)
    truncate_calls = 0
    resolved_calls = 0
    _ForcedSlowText("line1\nline2").wrap(console, 10, justify="left")
    assert truncate_calls == 2
    assert resolved_calls == 4

    # Parity across edge inputs, widths, justifies, and overflows
    monkeypatch.setattr(Text, "truncate", real_truncate)
    monkeypatch.setattr(Text, "_truncate_resolved", real_truncate_resolved)
    samples = (
        "hello world",
        "你好世界测试",
        "🚀👩\u200d🔧 正常",
        "\u200d🔥",
        "a  \nb  ",
    )
    all_overflows: tuple[OverflowMethod, ...] = ("fold", "crop", "ellipsis", "ignore")
    for sample in samples:
        for width in (0, -1, 4, 10):
            for justify in all_justifies:
                for overflow in all_overflows:
                    fast_lines = Text(sample, style="red").wrap(
                        console, width, justify=justify, overflow=overflow
                    )
                    slow_lines = _ForcedSlowText(sample, style="red").wrap(
                        console, width, justify=justify, overflow=overflow
                    )
                    assert [
                        (line.plain, line.style, line.spans) for line in fast_lines
                    ] == [(line.plain, line.style, line.spans) for line in slow_lines]


def test_text_theme_get_fast_path_parity_and_subclass_get_style() -> None:
    """theme_get style resolution matches Console.get_style on themes, invalid styles, links, and subclasses."""
    link_obj = Style(link="https://obj")
    input_link_ids = {link_obj._link_id: 0}

    themes: tuple[Theme | None, ...] = (
        None,
        Theme({"": "bold"}),
        Theme({"": Style(link="https://theme")}),
    )
    span_sets: tuple[list[Span], ...] = (
        [],
        [Span(0, 2, "[not_a_style]"), Span(2, 4, "bold red")],
        [Span(0, 2, "link https://str"), Span(2, 4, "link https://str")],
        [Span(0, 2, link_obj), Span(2, 4, link_obj)],
        [
            Span(0, 4, "bold"),
            Span(1, 3, "[bad_overlap]"),
            Span(2, 4, "link https://ov"),
        ],
    )
    for theme in themes:
        console = _make_themed_console(width=12, theme=theme)
        opts = console.options.update(width=12, justify="default", overflow="fold")
        for base_style in ("", "[not_a_style]", "bold", "link https://base", link_obj):
            for spans in span_sets:
                fast = Text("中文ab", style=base_style, spans=list(spans), end="\n")
                slow = _ForcedSlowText(
                    "中文ab", style=base_style, spans=list(spans), end="\n"
                )
                _assert_render_exact_parity(console, opts, fast, slow, input_link_ids)
                _assert_segments_exact_parity(
                    list(fast.render(console, end="\n")),
                    _reference_text_render(fast, console, end="\n"),
                    input_link_ids,
                )

    # Console subclass overriding get_style MUST invoke the subclass override
    seen_styles: list[str | Style] = []

    class _CustomGetStyleConsole(Console):
        def get_style(
            self, name: str | Style, *, default: Style | str | None = None
        ) -> Style:
            seen_styles.append(name)
            if name == "magic":
                return Style(color="magenta", bold=True)
            return super().get_style(name, default=default)

    sub_console = _CustomGetStyleConsole(
        file=io.StringIO(),
        width=20,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )
    text = Text("你好", style="magic", spans=[Span(0, 2, "magic")], end="")
    segs = list(text.__rich_console__(sub_console, sub_console.options))
    assert "magic" in seen_styles
    assert segs == [Segment("你好", Style(color="magenta", bold=True))]


def _snapshot_lines(lines: Lines) -> list[
    tuple[
        type[Text],
        str,
        int,
        list[Span],
        StyleType,
        JustifyMethod | None,
        OverflowMethod | None,
        bool | None,
        str,
        int | None,
    ]
]:
    return [
        (
            type(line),
            line.plain,
            len(line),
            list(line.spans),
            line.style,
            line.justify,
            line.overflow,
            line.no_wrap,
            line.end,
            line.tab_size,
        )
        for line in lines
    ]


def test_strip_control_codes_fast_regex_parity_and_identity() -> None:
    """strip_control_codes preserves exact parity, returns clean non-ASCII str by identity, and respects subclasses/tables."""
    clean_samples = (
        "",
        "hello world",
        "ascii\twith\nnewlines",
        "a\x00b\x1b[31mhi\x1b[0m",
        "".join(["简", "体", "中", "文", "测", "试"]),
        "".join(["日", "本", "語", "\n", "テ", "キ", "ス", "ト", "\t", "OK"]),
        "".join(["🚀", "🔥", "❤", "\ufe0f", "\u200d", "🔥", "🇨🇳"]),
    )
    for sample in clean_samples:
        result = strip_control_codes(sample)
        assert result == sample.translate(_CONTROL_STRIP_TRANSLATE)
        assert result is sample

    dirty_samples = (
        "\x07",
        "\x08",
        "\x0b",
        "\x0c",
        "\r",
        "\x07\x08\x0b\x0c\r",
        "foo\rbar\nbaz\tqux",
        "简体\x07中文\x08测试\x0b日本語\x0c🚀\r\n结束",
        "🚀\r\n👩\u200d🔧\x07\t\n",
    )
    for sample in dirty_samples:
        assert strip_control_codes(sample) == sample.translate(_CONTROL_STRIP_TRANSLATE)

    # Custom str subclass must NOT bypass translate()
    translate_calls = 0

    class _TrackedStr(str):
        def translate(self, table: Mapping[int, int | str | None]) -> str:
            nonlocal translate_calls
            translate_calls += 1
            return super().translate(table)

    for raw in ("hello", "简体中文", "🚀\r"):
        translate_calls = 0
        sub = _TrackedStr(raw)
        assert strip_control_codes(sub) == raw.translate(_CONTROL_STRIP_TRANSLATE)
        assert translate_calls == 1

    # Custom _translate_table must NOT bypass translate()
    custom_table: dict[int, None] = {ord("a"): None, ord("中"): None}
    assert strip_control_codes("abc中文", custom_table) == "bc文"
    assert strip_control_codes("hello", {ord("l"): None}) == "heo"


def test_text_split_and_divide_differential_parity_and_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text.split & Text.divide match _ForcedSlowText across all flags, spans, overlaps, CJK/emoji, and mutated control codes."""
    samples_and_seps: tuple[tuple[str, str], ...] = (
        ("", "\n"),
        ("\n", "\n"),
        ("\n\n", "\n"),
        ("a\n", "\n"),
        ("\na", "\n"),
        ("a\nb\n", "\n"),
        ("a\nb", "\n"),
        ("aaa", "aa"),
        ("aaaa", "aa"),
        ("aaaaa", "aa"),
        ("baaa", "aa"),
        ("简体中文\n日本語\n🚀👩\u200d🔧\n", "\n"),
        ("中文--测试--🚀--", "--"),
        ("a\tb\tc\t", "\t"),
    )
    flags = ((False, False), (False, True), (True, False), (True, True))

    for plain, sep in samples_and_seps:
        span_variants: list[list[Span]] = [[]]
        if plain:
            span_variants.extend(
                [
                    [Span(0, len(plain), "bold")],
                    [
                        Span(0, max(1, len(plain) // 2), "red"),
                        Span(max(0, len(plain) // 2 - 1), len(plain), "cyan"),
                    ],
                    [Span(-2, len(plain) + 5, "magenta"), Span(1, 1, "yellow")],
                ]
            )
        for spans in span_variants:
            for include_separator, allow_blank in flags:
                fast = Text(
                    plain,
                    style="green",
                    justify="right",
                    overflow="ellipsis",
                    no_wrap=True,
                    end="",
                    tab_size=4,
                    spans=list(spans),
                )
                slow = _ForcedSlowText(
                    plain,
                    style="green",
                    justify="right",
                    overflow="ellipsis",
                    no_wrap=True,
                    end="",
                    tab_size=4,
                    spans=list(spans),
                )
                fast_lines = fast.split(
                    sep, include_separator=include_separator, allow_blank=allow_blank
                )
                slow_lines = slow.split(
                    sep, include_separator=include_separator, allow_blank=allow_blank
                )
                assert _snapshot_lines(fast_lines) == _snapshot_lines(slow_lines)

    # Mutated _text containing raw control codes (including separator="\r")
    for raw_mutated, sep in (
        ("中\r文\n🚀\x07测试\n", "\n"),
        ("a\rb\rc", "\r"),
        ("a\r\nb\r\n", "\r\n"),
    ):
        for spans in ([], [Span(0, len(raw_mutated), "bold")]):
            for include_separator, allow_blank in flags:
                fast = Text("", style="cyan", justify="center", overflow="crop")
                fast._text = [raw_mutated]
                fast._length = len(raw_mutated)
                fast._spans = list(spans)
                slow = _ForcedSlowText(
                    "", style="cyan", justify="center", overflow="crop"
                )
                slow._text = [raw_mutated]
                slow._length = len(raw_mutated)
                slow._spans = list(spans)
                assert _snapshot_lines(
                    fast.split(
                        sep,
                        include_separator=include_separator,
                        allow_blank=allow_blank,
                    )
                ) == _snapshot_lines(
                    slow.split(
                        sep,
                        include_separator=include_separator,
                        allow_blank=allow_blank,
                    )
                )

    # Text.divide differential parity: empty, monotonic, empty-line, non-monotonic, OOB, mutated _text
    divide_cases: tuple[tuple[str, list[int]], ...] = (
        ("中文🚀ab", []),
        ("中文🚀ab", [2, 3]),
        ("中文🚀ab", [0, 2, 2, 5]),
        ("中文🚀ab", [4, 1]),
        ("中文🚀ab", [-1, 2, 20]),
        ("", []),
        ("", [0, 0]),
    )
    for plain, offsets in divide_cases:
        for spans in (
            [],
            [Span(0, len(plain), "bold"), Span(-1, len(plain) + 2, "red")],
        ):
            fast = Text(
                plain,
                style="blue",
                justify="left",
                overflow="fold",
                no_wrap=True,
                end="",
                tab_size=4,
                spans=list(spans),
            )
            slow = _ForcedSlowText(
                plain,
                style="blue",
                justify="left",
                overflow="fold",
                no_wrap=True,
                end="",
                tab_size=4,
                spans=list(spans),
            )
            assert _snapshot_lines(fast.divide(offsets)) == _snapshot_lines(
                slow.divide(offsets)
            )

    # Spanless exact Text.split bypasses divide() while a subclass overriding divide() still calls it
    divide_calls = 0
    real_divide = Text.divide

    def _counting_divide(self: Text, offsets: Iterable[int]) -> Lines:
        nonlocal divide_calls
        divide_calls += 1
        return real_divide(self, offsets)

    monkeypatch.setattr(Text, "divide", _counting_divide)
    split_res = Text("第一行\n第二行\n第三行", style="red").split("\n")
    assert [line.plain for line in split_res] == ["第一行", "第二行", "第三行"]
    assert divide_calls == 0

    subclass_divide_calls = 0

    class _CustomDivideText(Text):
        def divide(self, offsets: Iterable[int]) -> Lines:
            nonlocal subclass_divide_calls
            subclass_divide_calls += 1
            return super().divide(offsets)

    sub_res = _CustomDivideText("第一行\n第二行", style="red").split("\n")
    assert [line.plain for line in sub_res] == ["第一行", "第二行"]
    assert subclass_divide_calls == 1


def test_text_rstrip_end_parity() -> None:
    """Text.rstrip_end matches regex r'\\s+$' semantics across ASCII, CJK, fullwidth space, newlines, empty, and negative sizes."""
    ref_re = re.compile(r"\s+$")
    samples = (
        "",
        "abc",
        "abc   ",
        "   ",
        "中文🚀",
        "中文\u3000\u3000",
        "中文 \t\u3000 ",
        "abc\n",
        "abc  \n",
        "\n",
        "a \n\n",
        "a b c",
    )
    sizes = (-5, -1, 0, 1, 2, 3, 5, 10, 20)
    for sample in samples:
        for size in sizes:
            spans = [Span(0, len(sample), "bold")] if sample else []
            actual = Text(sample, spans=list(spans))
            expected = Text(sample, spans=list(spans))

            actual.rstrip_end(size)

            # Reference pre-optimization logic
            text_length = len(expected)
            if text_length > size:
                excess = text_length - size
                m = ref_re.search(expected.plain)
                if m is not None:
                    expected.right_crop(min(len(m.group(0)), excess))

            assert actual.plain == expected.plain
            assert len(actual) == len(expected) == len(actual.plain)
            assert actual.spans == expected.spans


def test_text_pad_left_and_pad_right_parity_and_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text.pad_left and Text.pad_right preserve exact parity for ASCII, CJK, control chars, and spans, skipping strip_control_codes for printable ASCII."""
    chars = (" ", "*", "中", "\r", "\x07")
    counts = (-2, 0, 1, 3, 5)
    for sample in ("", "abc", "中文🚀"):
        spans = [Span(0, 1, "bold"), Span(0, len(sample), "cyan")] if sample else []
        for char in chars:
            for count in counts:
                for method_name in ("pad_left", "pad_right"):
                    fast = Text(sample, spans=list(spans))
                    slow = _ForcedSlowText(sample, spans=list(spans))
                    getattr(fast, method_name)(count, char)
                    getattr(slow, method_name)(count, char)
                    assert fast.plain == slow.plain
                    assert len(fast) == len(slow) == len(fast.plain)
                    assert fast.spans == slow.spans

    # Verify printable ASCII pad_left/pad_right on exact Text skips strip_control_codes
    strip_calls = 0
    real_strip = rich_control.strip_control_codes

    def _counting_strip(
        text: str, _translate_table: dict[int, None] = _CONTROL_STRIP_TRANSLATE
    ) -> str:
        nonlocal strip_calls
        strip_calls += 1
        return real_strip(text, _translate_table)

    monkeypatch.setattr(rich_text, "strip_control_codes", _counting_strip)
    t = Text("中文🚀", spans=[Span(0, 2, "bold")])
    strip_calls = 0
    t.pad_left(3, " ")
    t.pad_right(2, "*")
    assert strip_calls == 0
    assert t.plain == "   中文🚀**"
    assert len(t) == len(t.plain)
    assert t.spans == [Span(3, 5, "bold")]


def test_text_truncate_and_wrap_fast_paths_and_unicode_versions_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text.truncate and Text.wrap match _ForcedSlowText across all 21 UNICODE_VERSIONS, width=1 wide char, 10 CJK+space, and lazy version resolution."""
    console = _make_themed_console(width=20)
    all_overflows: tuple[OverflowMethod, ...] = ("fold", "crop", "ellipsis", "ignore")
    all_justifies: tuple[JustifyMethod, ...] = (
        "default",
        "left",
        "center",
        "right",
        "full",
    )

    # 1. Edge cases: width=1 wide char "中", 10 CJK + trailing space at width=20, spans, pad
    edge_cases: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("中", (0, 1, 2, 3)),
        ("一二三四五六七八九十 ", (18, 19, 20, 21, 22)),
        ("一二三四五六七八九十", (19, 20, 21)),
        ("一二三四五六七八九  ", (19, 20, 21)),
        ("hello world  ", (0, 1, 5, 11, 13, 25)),
        ("cafe\u0301 🚀\n第二行 中文  ", (1, 4, 8, 20)),
        ("a\tb\t中文", (4, 10, 20)),
    )
    for sample, widths in edge_cases:
        spans = (
            [Span(0, len(sample), "bold"), Span(-1, len(sample) + 2, "red")]
            if sample
            else []
        )
        for width in widths:
            for overflow in all_overflows:
                for pad in (False, True):
                    fast = Text(sample, spans=list(spans))
                    slow = _ForcedSlowText(sample, spans=list(spans))
                    fast.truncate(width, overflow=overflow, pad=pad)
                    slow.truncate(width, overflow=overflow, pad=pad)
                    assert fast.plain == slow.plain
                    assert len(fast) == len(slow) == len(fast.plain)
                    assert fast.spans == slow.spans
                for justify in all_justifies:
                    for no_wrap in (False, True):
                        fast_wrap = Text(sample, style="cyan", spans=list(spans)).wrap(
                            console,
                            width,
                            justify=justify,
                            overflow=overflow,
                            no_wrap=no_wrap,
                        )
                        slow_wrap = _ForcedSlowText(
                            sample, style="cyan", spans=list(spans)
                        ).wrap(
                            console,
                            width,
                            justify=justify,
                            overflow=overflow,
                            no_wrap=no_wrap,
                        )
                        assert _snapshot_lines(fast_wrap) == _snapshot_lines(slow_wrap)

    # 2. All 21 UNICODE_VERSIONS parity for truncate & wrap
    version_samples = (
        "中",
        "🚀",
        "☝\U0001f3fd",
        "☀\ufe0f",
        "🇨🇳",
        "\u200d🔥",
        "一二三四五六七八九十 ",
    )
    for version in UNICODE_VERSIONS:
        monkeypatch.setenv("UNICODE_VERSION", version)
        for sample in version_samples:
            for width in (1, 2, 20):
                for overflow in all_overflows:
                    for pad in (False, True):
                        fast = Text(sample, spans=[Span(0, len(sample), "green")])
                        slow = _ForcedSlowText(
                            sample, spans=[Span(0, len(sample), "green")]
                        )
                        fast.truncate(width, overflow=overflow, pad=pad)
                        slow.truncate(width, overflow=overflow, pad=pad)
                        assert fast.plain == slow.plain
                        assert fast.spans == slow.spans
                    fast_lines = Text(sample).wrap(console, width, overflow=overflow)
                    slow_lines = _ForcedSlowText(sample).wrap(
                        console, width, overflow=overflow
                    )
                    assert _snapshot_lines(fast_lines) == _snapshot_lines(slow_lines)

    # 3. Verify fast guards: len(plain) * 2 <= width skips cell_len & _resolve_unicode_version,
    #    and Text.wrap resolves UNICODE_VERSION lazily (0 on ASCII, <=1 on multi-line CJK).
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    cell_len_calls = 0
    text_resolve_calls = 0
    cells_resolve_calls = 0
    real_cell_len = cell_len
    real_resolve = _resolve_unicode_version

    def _counting_cell_len(text: str, unicode_version: str = "auto") -> int:
        nonlocal cell_len_calls
        cell_len_calls += 1
        return real_cell_len(text, unicode_version)

    def _counting_text_resolve(version: str = "auto") -> str:
        nonlocal text_resolve_calls
        text_resolve_calls += 1
        return real_resolve(version)

    def _counting_cells_resolve(version: str = "auto") -> str:
        nonlocal cells_resolve_calls
        cells_resolve_calls += 1
        return real_resolve(version)

    monkeypatch.setattr(rich_text, "cell_len", _counting_cell_len)
    monkeypatch.setattr(rich_text, "_resolve_unicode_version", _counting_text_resolve)
    monkeypatch.setattr(rich_cells, "_resolve_unicode_version", _counting_cells_resolve)

    # truncate(not pad) with len(plain) * 2 <= max_width skips cell_len & version resolution
    cell_len_calls = 0
    text_resolve_calls = 0
    cells_resolve_calls = 0
    t_short = Text("中文🚀")
    t_short.truncate(6, overflow="ellipsis", pad=False)
    assert t_short.plain == "中文🚀"
    assert cell_len_calls == 0
    assert text_resolve_calls == 0
    assert cells_resolve_calls == 0

    # truncate on non-ASCII that actually truncates resolves version once (for both cell_len & set_cell_size)
    cell_len_calls = 0
    text_resolve_calls = 0
    cells_resolve_calls = 0
    t_trunc = Text("简体中文测试")
    t_trunc.truncate(5, overflow="ellipsis", pad=False)
    assert t_trunc.plain == "简体…"
    assert text_resolve_calls == 1
    assert cells_resolve_calls == 0

    # wrap on pure printable ASCII resolves version 0 times and skips cell_len
    cell_len_calls = 0
    text_resolve_calls = 0
    cells_resolve_calls = 0
    ascii_wrapped = Text("hello world\nshort\nthis is a longer ascii line").wrap(
        console, 10, overflow="fold"
    )
    assert [line.plain for line in ascii_wrapped] == [
        "hello ",
        "world",
        "short",
        "this is a ",
        "longer ",
        "ascii line",
    ]
    assert text_resolve_calls == 0
    assert cells_resolve_calls == 0
    assert cell_len_calls == 0

    # wrap on multi-line CJK resolves version at most once across all lines (both wrap and no_wrap)
    cjk_doc = "第一行简体中文很长需要换行测试\n第二行日本語テスト\n第三行🚀"
    text_resolve_calls = 0
    Text(cjk_doc).wrap(console, 10, overflow="fold")
    assert text_resolve_calls == 1

    text_resolve_calls = 0
    cells_resolve_calls = 0
    Text(cjk_doc).wrap(console, 10, overflow="ellipsis", no_wrap=True)
    assert text_resolve_calls == 1
    assert cells_resolve_calls == 0

    # wrap on short CJK lines (len(plain) * 2 <= width) resolves version 0 times and calls cell_len 0 times
    cell_len_calls = 0
    text_resolve_calls = 0
    cells_resolve_calls = 0
    Text("中文\n日本語\n🚀").wrap(console, 10, overflow="fold")
    assert text_resolve_calls == 0
    assert cells_resolve_calls == 0
    assert cell_len_calls == 0

    # wrap reusing freshly split line still clamps invalid spans without mutating source Text._spans
    orig_spans = [Span(-2, 10, "bold"), Span(2, 2, "red"), Span(3, 1, "cyan")]
    src = Text("中文", spans=list(orig_spans))
    wrapped = src.wrap(console, 10, overflow="fold")
    assert len(wrapped) == 1
    assert wrapped[0].spans == [Span(0, 2, "bold")]
    assert src.spans == orig_spans


def test_wrap_and_render_wrapped_console_differential_parity_full_matrix() -> None:
    """Text.wrap and __rich_console__ match _ForcedSlowText across all justify/overflow/width/grapheme combinations."""
    console = _make_themed_console(width=20)
    justifies: tuple[JustifyMethod, ...] = (
        "default",
        "left",
        "center",
        "right",
        "full",
    )
    overflows: tuple[OverflowMethod, ...] = ("fold", "crop", "ellipsis", "ignore")
    widths = (0, 1, 2, 3, 5, 8, 12, 20)
    samples = (
        "",
        "hello world foo bar",
        "supercalifragilistic",
        "中",
        "中文  ",
        "一二三四五六七八九十",
        "中文 测试\n日本語 テスト\n第三行 🚀",
        "👨\u200d👩\u200d👧\u200d👦 ❤\ufe0f ⚠\ufe0f ☝\U0001f3fd 🇨🇳🇺🇸 e\u0301",
        "\u3000" * 5,
        "\u200dA",
        "\u0301\u200dA",
        "  \u200dA  ",
        "a b c\nd e f\ng h",
    )

    for sample in samples:
        for style, spans in (
            ("", []),
            ("cyan", []),
            ("", [Span(0, len(sample), "bold")] if sample else []),
        ):
            for end in ("\n", ""):
                for width in widths:
                    options = console.options.update(width=max(width, 1))
                    if width == 0:
                        options = options.update(max_width=0)
                    for justify in justifies:
                        for overflow in overflows:
                            for no_wrap in (False, True):
                                fast = Text(
                                    sample,
                                    style=style,
                                    spans=list(spans),
                                    end=end,
                                )
                                slow = _ForcedSlowText(
                                    sample,
                                    style=style,
                                    spans=list(spans),
                                    end=end,
                                )
                                fast_lines = fast.wrap(
                                    console,
                                    width,
                                    justify=justify,
                                    overflow=overflow,
                                    no_wrap=no_wrap,
                                )
                                slow_lines = slow.wrap(
                                    console,
                                    width,
                                    justify=justify,
                                    overflow=overflow,
                                    no_wrap=no_wrap,
                                )
                                assert _snapshot_lines(fast_lines) == _snapshot_lines(
                                    slow_lines
                                )

                                render_opts = options.update(
                                    justify=justify,
                                    overflow=overflow,
                                    no_wrap=no_wrap,
                                )
                                fast_segs = list(
                                    fast.__rich_console__(console, render_opts)
                                )
                                slow_segs = list(
                                    slow.__rich_console__(console, render_opts)
                                )
                                assert fast_segs == slow_segs


def test_wrap_already_fits_guard_single_long_word_and_width_one_cjk() -> None:
    """Single long words with fold=False and width=1 wide CJK still truncate when divide_line returns []."""
    console = _make_console(width=10)

    # Single long ASCII word with overflow=crop / ellipsis (divide_line returns [])
    assert divide_line("supercalifragilistic", 5, fold=False) == []
    ascii_long_cases: tuple[tuple[OverflowMethod, str], ...] = (
        ("crop", "super"),
        ("ellipsis", "supe…"),
    )
    for overflow, expected in ascii_long_cases:
        wrapped = Text("supercalifragilistic").wrap(console, 5, overflow=overflow)
        assert [line.plain for line in wrapped] == [expected]

    # Single long wide-emoji word with overflow=crop / ellipsis (divide_line returns [])
    assert divide_line("🚀🚀🚀🚀🚀", 5, fold=False) == []
    emoji_long_cases: tuple[tuple[OverflowMethod, str], ...] = (
        ("crop", "🚀🚀 "),
        ("ellipsis", "🚀🚀…"),
    )
    for overflow, expected in emoji_long_cases:
        wrapped = Text("🚀🚀🚀🚀🚀").wrap(console, 5, overflow=overflow)
        assert [line.plain for line in wrapped] == [expected]

    # width=1 wide CJK "中" with fold/crop/ellipsis (divide_line returns [])
    assert divide_line("中", 1, fold=True) == []
    width_one_cases: tuple[tuple[OverflowMethod, str], ...] = (
        ("fold", " "),
        ("crop", " "),
        ("ellipsis", "…"),
    )
    for overflow, expected in width_one_cases:
        wrapped = Text("中").wrap(console, 1, overflow=overflow)
        assert [line.plain for line in wrapped] == [expected]

    # CJK with trailing spaces where codepoint len <= width but cell_len > width
    assert divide_line("中文  ", 5, fold=False) == []
    trailing_cjk_cases: tuple[tuple[OverflowMethod, str], ...] = (
        ("crop", "中文 "),
        ("ellipsis", "中文…"),
    )
    for overflow, expected in trailing_cjk_cases:
        wrapped = Text("中文  ").wrap(console, 5, overflow=overflow)
        assert [line.plain for line in wrapped] == [expected]


def test_wrap_and_console_render_subclass_override_hooks() -> None:
    """Text subclasses overriding wrap/truncate/rstrip/pad_left/pad_right keep exact dispatch."""
    console = _make_console(width=8)
    wrap_calls = 0

    class _CustomWrapText(Text):
        def wrap(
            self,
            console: Console,
            width: int,
            *,
            justify: JustifyMethod | None = None,
            overflow: OverflowMethod | None = None,
            tab_size: int = 8,
            no_wrap: bool | None = None,
        ) -> Lines:
            nonlocal wrap_calls
            wrap_calls += 1
            return super().wrap(
                console,
                width,
                justify=justify,
                overflow=overflow,
                tab_size=tab_size,
                no_wrap=no_wrap,
            )

    sub = _CustomWrapText("first line\nsecond line\nthird line")
    segs = list(sub.__rich_console__(console, console.options))
    assert wrap_calls == 1
    assert segs == [
        Segment("first \nline\nsecond \nline\nthird \nline"),
        Segment("\n"),
    ]


def test_wrap_live_unicode_version_flips_all_21_versions_all_justifies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text.wrap and __rich_console__ match _ForcedSlowText across all 21 live UNICODE_VERSION env flips."""
    console = _make_themed_console(width=12)
    justifies: tuple[JustifyMethod, ...] = (
        "default",
        "left",
        "center",
        "right",
        "full",
    )
    overflows: tuple[OverflowMethod, ...] = ("fold", "crop", "ellipsis", "ignore")
    sample = "☝\U0001f3fd ❤\ufe0f ⚠\ufe0f 🇨🇳🇺🇸\n\u200d🔥 简体中文 测试"

    for version in UNICODE_VERSIONS:
        monkeypatch.setenv("UNICODE_VERSION", version)
        for width in (1, 4, 8):
            for justify in justifies:
                for overflow in overflows:
                    fast = Text(sample)
                    slow = _ForcedSlowText(sample)
                    assert _snapshot_lines(
                        fast.wrap(console, width, justify=justify, overflow=overflow)
                    ) == _snapshot_lines(
                        slow.wrap(console, width, justify=justify, overflow=overflow)
                    )
                    opts = console.options.update(
                        width=width, justify=justify, overflow=overflow
                    )
                    assert list(fast.__rich_console__(console, opts)) == list(
                        slow.__rich_console__(console, opts)
                    )


def test_wrap_resolves_unicode_version_at_most_once_across_divide_line_and_justify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text.wrap resolves UNICODE_VERSION at most once across multi-line CJK, divide_line, and Lines._justify_resolved."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    console = _make_console(width=12)
    resolve_calls = 0
    real_resolve = _resolve_unicode_version

    def _counting_resolve(version: str = "auto") -> str:
        nonlocal resolve_calls
        resolve_calls += 1
        return real_resolve(version)

    monkeypatch.setattr(rich_text, "_resolve_unicode_version", _counting_resolve)
    monkeypatch.setattr(rich_wrap, "_resolve_version", _counting_resolve)
    monkeypatch.setattr(rich_cells, "_resolve_unicode_version", _counting_resolve)
    monkeypatch.setattr(
        rich_containers, "_resolve_unicode_version", _counting_resolve, raising=False
    )

    cjk_doc = (
        "第一行 简体中文 很长需要自动换行测试 🚀\n"
        "第二行 日本語 テスト 文字列 换行 🇨🇳\n"
        "第三行 한국어 테스트 문장 ❤\ufe0f\n"
        "末行"
    )
    justifies: tuple[JustifyMethod, ...] = (
        "default",
        "left",
        "center",
        "right",
        "full",
    )
    for justify in justifies:
        for overflow in ("fold", "crop", "ellipsis"):
            resolve_calls = 0
            wrapped = Text(cjk_doc).wrap(
                console, 10, justify=justify, overflow=overflow
            )
            assert len(wrapped) >= 4
            assert (
                resolve_calls <= 1
            ), f"expected <=1 _resolve_version call for justify={justify} overflow={overflow}, got {resolve_calls}"

    # Pure printable ASCII across all justify modes resolves UNICODE_VERSION 0 times
    ascii_doc = "the quick brown fox jumps over the lazy dog\nsecond line of ascii text"
    for justify in justifies:
        resolve_calls = 0
        Text(ascii_doc).wrap(console, 12, justify=justify, overflow="fold")
        assert (
            resolve_calls == 0
        ), f"expected 0 _resolve_version calls for ASCII justify={justify}, got {resolve_calls}"


def test_render_wrapped_console_spanless_multiline_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spanless unstyled multi-line Text skips Text.join for non-full justify while styled/spanned/full still join."""
    console = _make_console(width=10)
    join_calls = 0
    real_join = Text.join

    def _counting_join(self: Text, lines: Iterable[Text]) -> Text:
        nonlocal join_calls
        join_calls += 1
        return real_join(self, lines)

    monkeypatch.setattr(Text, "join", _counting_join)

    doc = "hello world this wraps across lines"
    for justify in ("default", "left", "center", "right"):
        for end in ("\n", ""):
            join_calls = 0
            opts = console.options.update(width=10, justify=justify)
            fast_segs = list(Text(doc, end=end).__rich_console__(console, opts))
            assert join_calls == 0, f"expected 0 Text.join calls for justify={justify}"
            slow_segs = list(
                _ForcedSlowText(doc, end=end).__rich_console__(console, opts)
            )
            assert fast_segs == slow_segs

    # Styled, spanned, or full-justified multi-line Text still uses Text.join path and matches _ForcedSlowText
    fallback_cases: tuple[tuple[Text, JustifyMethod], ...] = (
        (Text(doc, style="cyan"), "left"),
        (Text(doc, spans=[Span(0, 5, "bold")]), "left"),
        (Text(doc), "full"),
    )
    for case_text, justify in fallback_cases:
        join_calls = 0
        opts = console.options.update(width=10, justify=justify)
        fast_segs = list(case_text.__rich_console__(console, opts))
        assert join_calls >= 1
        slow_text = _ForcedSlowText(
            case_text.plain, style=case_text.style, spans=list(case_text.spans)
        )
        assert fast_segs == list(slow_text.__rich_console__(console, opts))


# ---------------------------------------------------------------------------
# Proposal #3 Commit B: Console.render_lines + Text._render_lines_fast parity
# ---------------------------------------------------------------------------


class _ForcedSlowLinesConsole(Console):
    """Console subclass bypassing Console.render_lines fast paths as exact oracle."""


def _canonical_line_link_ids(
    lines: list[list[Segment]],
) -> list[list[str | None]]:
    """Map Style._link_id values across rendered lines to deterministic tokens."""
    seen: dict[str, str] = {}
    out: list[list[str | None]] = []
    for line in lines:
        line_tokens: list[str | None] = []
        for seg in line:
            style = seg.style
            if style is None or not style.link:
                line_tokens.append(None)
                continue
            raw_id = style._link_id
            token = seen.get(raw_id)
            if token is None:
                token = f"L{len(seen)}"
                seen[raw_id] = token
            line_tokens.append(token)
        out.append(line_tokens)
    return out


def _assert_render_lines_exact_parity(
    fast_con: Console,
    slow_con: _ForcedSlowLinesConsole,
    renderable: str | Text,
    options: ConsoleOptions,
    *,
    style: Style | None = None,
    pad: bool = True,
    new_lines: bool = False,
    check_links: bool = False,
) -> list[list[Segment]]:
    fast_lines = fast_con.render_lines(
        renderable, options, style=style, pad=pad, new_lines=new_lines
    )
    slow_lines = slow_con.render_lines(
        renderable, options, style=style, pad=pad, new_lines=new_lines
    )
    assert fast_lines == slow_lines
    assert [[type(seg.style) for seg in ln] for ln in fast_lines] == [
        [type(seg.style) for seg in ln] for ln in slow_lines
    ]
    if check_links:
        assert _canonical_line_link_ids(fast_lines) == _canonical_line_link_ids(
            slow_lines
        )
    return fast_lines


def test_render_lines_fast_plain_str_and_text_bypasses_join_apply_style_and_split_crop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Commit B fast paths bypass Text.join, Segment.apply_style, and split_and_crop_lines with lazy Unicode resolution."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    assert hasattr(rich_console, "_wrap_plain_str_lines")
    assert hasattr(Text, "_render_lines_fast")

    join_calls = 0
    apply_style_calls = 0
    split_crop_calls = 0
    resolve_calls = 0

    real_join = Text.join
    real_apply_style = Segment.apply_style
    real_split_crop = Segment.split_and_crop_lines
    real_resolve = _resolve_unicode_version

    def _counting_join(self: Text, lines: Iterable[Text]) -> Text:
        nonlocal join_calls
        join_calls += 1
        return real_join(self, lines)

    def _counting_apply_style(
        cls: type[Segment],
        segments: Iterable[Segment],
        style: Style | None = None,
        post_style: Style | None = None,
    ) -> Iterable[Segment]:
        nonlocal apply_style_calls
        apply_style_calls += 1
        return real_apply_style(segments, style=style, post_style=post_style)

    def _counting_split_crop(
        cls: type[Segment],
        segments: Iterable[Segment],
        length: int,
        style: Style | None = None,
        pad: bool = True,
        include_new_lines: bool = True,
    ) -> Iterable[list[Segment]]:
        nonlocal split_crop_calls
        split_crop_calls += 1
        return real_split_crop(
            segments,
            length,
            style=style,
            pad=pad,
            include_new_lines=include_new_lines,
        )

    def _counting_resolve(version: str = "auto") -> str:
        nonlocal resolve_calls
        resolve_calls += 1
        return real_resolve(version)

    monkeypatch.setattr(Text, "join", _counting_join)
    monkeypatch.setattr(Segment, "apply_style", classmethod(_counting_apply_style))
    monkeypatch.setattr(
        Segment, "split_and_crop_lines", classmethod(_counting_split_crop)
    )
    monkeypatch.setattr(rich_console, "_resolve_unicode_version", _counting_resolve)
    monkeypatch.setattr(rich_text, "_resolve_unicode_version", _counting_resolve)
    monkeypatch.setattr(rich_wrap, "_resolve_version", _counting_resolve)
    monkeypatch.setattr(rich_cells, "_resolve_unicode_version", _counting_resolve)
    monkeypatch.setattr(
        rich_containers, "_resolve_unicode_version", _counting_resolve, raising=False
    )

    con = Console(
        file=io.StringIO(),
        width=20,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        _environ={},
    )
    outer = Style(color="cyan")

    # 1. Wrapped + multiline plain ASCII str: 0 join, 0 apply_style, 0 split_crop, 0 unicode resolutions
    opts_ascii = con.options.update(width=10, justify="left", overflow="fold")
    lines_ascii = con.render_lines(
        "hello world this wraps\nsecond line here", opts_ascii, style=outer, pad=True
    )
    assert len(lines_ascii) >= 4
    assert join_calls == 0
    assert apply_style_calls == 0
    assert split_crop_calls == 0
    assert resolve_calls == 0

    # 2. Wrapped + multiline CJK/emoji plain str: 0 join, 0 apply_style, 0 split_crop, <=1 unicode resolution
    opts_cjk = con.options.update(width=10, justify="center", overflow="fold")
    lines_cjk = con.render_lines(
        "简体中文自动换行测试🚀\n第二行日本語テスト🇨🇳",
        opts_cjk,
        style=outer,
        pad=True,
    )
    assert len(lines_cjk) >= 4
    assert join_calls == 0
    assert apply_style_calls == 0
    assert split_crop_calls == 0
    assert resolve_calls == 1

    # 3. Markup str (hits render_str -> Text._render_lines_fast): 0 join, 0 apply_style, 0 split_crop
    resolve_calls = 0
    lines_markup = con.render_lines(
        "[bold red]简体中文[/] [green]自动换行🚀[/] 12:30",
        con.options.update(width=12, justify="left", overflow="fold"),
        style=outer,
        pad=True,
    )
    assert len(lines_markup) >= 2
    assert join_calls == 0
    assert apply_style_calls == 0
    assert split_crop_calls == 0
    assert resolve_calls <= 1

    # 4. Wrapped spanned Text: 0 join, 0 apply_style, 0 split_crop
    resolve_calls = 0
    spanned = Text("第一行 简体中文 测试 🚀\n第二行 English words", style="yellow")
    spanned.stylize("bold", 0, 8)
    lines_text = con.render_lines(
        spanned,
        con.options.update(width=10, justify="default", overflow="fold"),
        style=outer,
        pad=True,
        new_lines=True,
    )
    assert len(lines_text) >= 4
    assert join_calls == 0
    assert apply_style_calls == 0
    assert split_crop_calls == 0
    assert resolve_calls <= 1


def test_render_lines_fast_differential_parity_str_and_text_full_matrix() -> None:
    """Segment-for-segment parity across str/Text, justifies, overflows, styles, themes, empty lines, ZWJ & spans."""
    justifies: tuple[JustifyMethod, ...] = (
        "default",
        "left",
        "center",
        "right",
        "full",
    )
    overflows: tuple[OverflowMethod, ...] = ("fold", "crop", "ellipsis", "ignore")

    def _make_pair(
        *,
        theme: Theme | None = None,
        markup: bool = True,
        emoji: bool = True,
        highlight: bool = False,
        tab_size: int = 8,
    ) -> tuple[Console, _ForcedSlowLinesConsole]:
        return (
            Console(
                file=io.StringIO(),
                width=20,
                height=25,
                force_terminal=True,
                legacy_windows=False,
                color_system="truecolor",
                markup=markup,
                emoji=emoji,
                highlight=highlight,
                theme=theme,
                tab_size=tab_size,
                _environ={},
            ),
            _ForcedSlowLinesConsole(
                file=io.StringIO(),
                width=20,
                height=25,
                force_terminal=True,
                legacy_windows=False,
                color_system="truecolor",
                markup=markup,
                emoji=emoji,
                highlight=highlight,
                theme=theme,
                tab_size=tab_size,
                _environ={},
            ),
        )

    fast_con, slow_con = _make_pair()

    # 1. Plain & markup strings across justifies, overflows, no_wrap, pad, new_lines, styles, widths
    str_samples = (
        "",
        "\n",
        "a\n\nb",
        "\na",
        "a\n",
        "hello world foo bar",
        "supercalifragilistic",
        "中文 测试",
        "简体中文自动换行测试 🚀 🔥 👍🏽 🇨🇳",
        "第一行中文\n\n第三行 English\n第四行 👨\u200d👩\u200d👧\u200d👦",
        "\u200d😀",
        "\u0301\u200d😀",
        "\x00\u200d😀",
        "ab\u200b  ",
        "中文   ",
        "a\tb\nc\rd\x07\x08\x0b\x0c",
        "\x1b[31mhi\x1b[0m",
        "[1️⃣/2️⃣] 测试 12:30",
        "[red]❤[/red]\ufe0f",
        "[red]👨[/red]\u200d👩",
        "[bold]hello[/] world\n[cyan]简体中文[/] 测试",
    )
    outer_styles: tuple[Style | None, ...] = (
        None,
        Style.null(),
        Style(bgcolor="blue"),
    )
    for sample in str_samples:
        for width in (0, 1, 4, 8):
            for justify in justifies:
                for overflow in overflows:
                    for no_wrap in (False, True):
                        opts = fast_con.options.update(
                            width=width,
                            justify=justify,
                            overflow=overflow,
                            no_wrap=no_wrap,
                        )
                        for style in outer_styles:
                            for pad in (True, False):
                                for new_lines in (False, True):
                                    _assert_render_lines_exact_parity(
                                        fast_con,
                                        slow_con,
                                        sample,
                                        opts,
                                        style=style,
                                        pad=pad,
                                        new_lines=new_lines,
                                    )

    # 2. Text instances: styles, spans (mid-grapheme, overlapping, malformed), custom end, tab_size, height
    text_cases: tuple[Text, ...] = (
        Text(""),
        Text("", style="none"),
        Text("", style="red"),
        Text("", style=Style.null()),
        Text("\n", style="cyan"),
        Text("a\n\nb", style="red"),
        Text("a\n\nb", style="none"),
        Text("a\n\nb", style=Style.null()),
        Text("hello\nworld", spans=[Span(0, 5, "bold")]),
        Text(
            "hello world foo bar",
            style="cyan",
            spans=[Span(0, 5, "bold"), Span(3, 11, "italic")],
        ),
        Text("❤\ufe0f", spans=[Span(0, 1, "red")]),
        Text("👨\u200d👩", spans=[Span(0, 1, "red")]),
        Text("☝\U0001f3fd", spans=[Span(0, 1, "red")]),
        Text("🇨🇳", spans=[Span(0, 1, "red")]),
        Text("abc", spans=[Span(0, 0, "red")], no_wrap=True),
        Text("", spans=[Span(0, 0, "red")], no_wrap=True),
        Text("abc", spans=[Span(-2, 10, "red")], no_wrap=True),
        Text("hello world", end=""),
        Text("hello\n", end=""),
        Text("hello", end="!\n"),
        Text("hello", end="\n\n"),
        Text("a\tb\t中文", tab_size=4),
        Text("a\tb\t中文", tab_size=0),
        Text("invalid", style="not_a_real_style"),
        Text("\u200d😀", spans=[Span(0, 2, "bold")]),
        _ForcedSlowText("subclass\nwrapped text", style="green"),
    )
    for text_case in text_cases:
        for width in (0, 1, 2, 6, 12):
            for justify in justifies:
                for overflow in overflows:
                    opts = fast_con.options.update(
                        width=width, justify=justify, overflow=overflow
                    )
                    for style in outer_styles:
                        for pad in (True, False):
                            for new_lines in (False, True):
                                _assert_render_lines_exact_parity(
                                    fast_con,
                                    slow_con,
                                    text_case,
                                    opts,
                                    style=style,
                                    pad=pad,
                                    new_lines=new_lines,
                                )

    # 3. height is not None (0, 1, 4) with str & Text
    for height in (0, 1, 4):
        for width in (0, 6):
            opts_h = fast_con.options.update(width=width, height=height)
            for item in ("a\nb", "中文测试换行", Text("x\ny", style="cyan")):
                for new_lines in (False, True):
                    _assert_render_lines_exact_parity(
                        fast_con,
                        slow_con,
                        item,
                        opts_h,
                        style=Style(bgcolor="blue"),
                        pad=True,
                        new_lines=new_lines,
                    )

    # 4. Themes (empty key "" with regular style and linked style) & linked outer/inner/span styles
    link_outer = Style(color="cyan", link="https://example.com/outer")
    link_inner = Style(color="yellow", link="https://example.com/inner")
    for theme in (
        Theme({"": "bold"}),
        Theme({"": "bold link https://example.com/theme"}),
    ):
        t_fast, t_slow = _make_pair(theme=theme)
        for item in (
            "plain text\nsecond line",
            "hello world foo bar",
            Text("plain text\nsecond line", style=""),
            Text("plain text\nsecond line", style="none"),
            Text("hello\nworld", spans=[Span(0, 5, "red")]),
            Text("a b c\nd e f", style=link_inner, spans=[Span(2, 3, "bold")]),
            Text(
                "a b c\nd e f", spans=[Span(0, 5, link_inner), Span(6, 11, link_inner)]
            ),
            Text(
                "a b c\nd e f",
                spans=[Span(0, 5, "link https://x"), Span(6, 11, "link https://x")],
            ),
        ):
            for justify in justifies:
                opts = t_fast.options.update(width=8, justify=justify)
                for outer_style in (
                    None,
                    Style.null(),
                    Style(color="green"),
                    link_outer,
                ):
                    _assert_render_lines_exact_parity(
                        t_fast,
                        t_slow,
                        item,
                        opts,
                        style=outer_style,
                        pad=True,
                        new_lines=False,
                        check_links=True,
                    )

    # 5. Custom highlighter returning a Text subclass must not be bypassed
    class _SubTextHighlighter(NullHighlighter):
        def __call__(self, text: str | Text) -> Text:
            plain = text if isinstance(text, str) else text.plain
            return _ForcedSlowText(f"HL:{plain}", style="magenta")

    hl_fast = Console(
        file=io.StringIO(),
        width=20,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=True,
        highlighter=_SubTextHighlighter(),
        _environ={},
    )
    hl_slow = _ForcedSlowLinesConsole(
        file=io.StringIO(),
        width=20,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=True,
        highlighter=_SubTextHighlighter(),
        _environ={},
    )
    _assert_render_lines_exact_parity(
        hl_fast,
        hl_slow,
        "plain",
        hl_fast.options.update(width=12, justify="left"),
        style=Style(color="cyan"),
    )


@pytest.mark.parametrize("unicode_version", UNICODE_VERSIONS)
def test_render_lines_fast_parity_all_21_unicode_versions(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """Console.render_lines fast paths match _ForcedSlowLinesConsole across all 21 UNICODE_VERSION flips."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    fast_con = Console(
        file=io.StringIO(),
        width=12,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        _environ={},
    )
    slow_con = _ForcedSlowLinesConsole(
        file=io.StringIO(),
        width=12,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        _environ={},
    )
    justifies: tuple[JustifyMethod, ...] = (
        "default",
        "left",
        "center",
        "right",
        "full",
    )
    overflows: tuple[OverflowMethod, ...] = ("fold", "crop", "ellipsis", "ignore")
    items: tuple[str | Text, ...] = (
        "☝\U0001f3fd ❤\ufe0f ⚠\ufe0f 🇨🇳🇺🇸\n\u200d🔥 简体中文 测试",
        "\u200d😀",
        "[red]❤[/red]\ufe0f [blue]👨[/blue]\u200d👩",
        Text("☝\U0001f3fd ❤\ufe0f 🇨🇳", spans=[Span(0, 1, "red"), Span(3, 4, "cyan")]),
    )
    for item in items:
        for width in (1, 4, 8):
            for justify in justifies:
                for overflow in overflows:
                    opts = fast_con.options.update(
                        width=width, justify=justify, overflow=overflow
                    )
                    for pad in (True, False):
                        _assert_render_lines_exact_parity(
                            fast_con,
                            slow_con,
                            item,
                            opts,
                            style=Style(color="magenta"),
                            pad=pad,
                            new_lines=not pad,
                        )


# ---------------------------------------------------------------------------
# OSC-8 _link_id cache-key collision & winning-link identity regressions
# ---------------------------------------------------------------------------

_OSC8_LINK_RE = re.compile(
    r"\x1b\]8;id=([^;]*);([^\x1b]+)\x1b\\(.*?)\x1b\]8;;\x1b\\", re.DOTALL
)


def _capture_ansi(
    renderable: Text | str,
    *,
    width: int = 80,
    highlight: bool = False,
) -> str:
    buf = io.StringIO()
    con = Console(
        file=buf,
        width=width,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=highlight,
        _environ={},
    )
    con.print(renderable, end="")
    return buf.getvalue()


@pytest.mark.parametrize(
    "markup,first_label,second_label",
    [
        (
            "[link=https://example.com]One[/link] [link=https://example.com]Two[/link]",
            "One",
            "Two",
        ),
        (
            "[link=https://example.com]文档一[/link] [link=https://example.com]文档二[/link]",
            "文档一",
            "文档二",
        ),
    ],
)
def test_osc8_disjoint_same_url_links_have_distinct_link_ids(
    markup: str, first_label: str, second_label: str
) -> None:
    """Disjoint hyperlinks to the same URL emit distinct non-empty OSC-8 _link_ids."""
    console = _make_console(width=40)
    text = Text.from_markup(markup)

    for segs in (
        list(text.render(console)),
        list(console.render(text, console.options.update(width=40))),
    ):
        link_segs = [
            seg for seg in segs if seg.style is not None and seg.style.link is not None
        ]
        assert [seg.text for seg in link_segs] == [first_label, second_label]
        first_style = link_segs[0].style
        second_style = link_segs[1].style
        assert first_style is not None and second_style is not None
        assert first_style.link == "https://example.com"
        assert second_style.link == "https://example.com"
        assert first_style._link_id != ""
        assert second_style._link_id != ""
        assert first_style._link_id != second_style._link_id

    ansi = _capture_ansi(text, width=40)
    matches = _OSC8_LINK_RE.findall(ansi)
    assert len(matches) == 2
    (id1, url1, body1), (id2, url2, body2) = matches
    assert url1 == url2 == "https://example.com"
    assert body1 == first_label
    assert body2 == second_label
    assert id1 != "" and id2 != "" and id1 != id2


def test_osc8_overlapping_outer_style_same_url_links_have_distinct_link_ids() -> None:
    """Overlapping outer style with two same-URL links keeps distinct _link_ids and outer style."""
    console = _make_console(width=40)
    markup = (
        "[bold][link=https://example.com]One[/link] "
        "[link=https://example.com]Two[/link][/bold]"
    )
    text = Text.from_markup(markup)

    for segs in (
        list(text.render(console)),
        list(console.render(text, console.options.update(width=40))),
    ):
        content_segs = [seg for seg in segs if seg.text != "\n"]
        assert [seg.text for seg in content_segs] == ["One", " ", "Two"]
        s_one, s_space, s_two = (seg.style for seg in content_segs)
        assert s_one is not None and s_space is not None and s_two is not None
        assert s_one.bold is True
        assert s_space.bold is True
        assert s_two.bold is True
        assert s_space.link is None
        assert s_one.link == s_two.link == "https://example.com"
        assert s_one._link_id != "" and s_two._link_id != ""
        assert s_one._link_id != s_two._link_id

    ansi = _capture_ansi(text, width=40)
    matches = _OSC8_LINK_RE.findall(ansi)
    assert len(matches) == 2
    (id1, url1, body1), (id2, url2, body2) = matches
    assert url1 == url2 == "https://example.com"
    assert "\x1b[1mOne\x1b[0m" == body1
    assert "\x1b[1mTwo\x1b[0m" == body2
    assert id1 != "" and id2 != "" and id1 != id2


@pytest.mark.parametrize(
    "markup,expect_italic",
    [
        ("[link=https://example.com]A[bold]B[/bold]C[/link]", None),
        (
            "[italic][link=https://example.com]A[bold]B[/bold]C[/link][/italic]",
            True,
        ),
    ],
)
def test_osc8_single_link_wrapping_inner_style_preserves_link_id(
    markup: str, expect_italic: bool | None
) -> None:
    """A single link wrapping an inner style emits one shared _link_id across A, B, C."""
    console = _make_console(width=40)
    text = Text.from_markup(markup)

    for segs in (
        list(text.render(console)),
        list(console.render(text, console.options.update(width=40))),
    ):
        content_segs = [seg for seg in segs if seg.text != "\n"]
        assert [seg.text for seg in content_segs] == ["A", "B", "C"]
        styles = [seg.style for seg in content_segs]
        assert all(st is not None for st in styles)
        sa, sb, sc = (st for st in styles if st is not None)
        assert sa.link == sb.link == sc.link == "https://example.com"
        assert sa.italic is expect_italic
        assert sb.italic is expect_italic
        assert sc.italic is expect_italic
        assert sa.bold is None and sb.bold is True and sc.bold is None
        assert sa._link_id != ""
        assert sa._link_id == sb._link_id == sc._link_id

    ansi = _capture_ansi(text, width=40)
    matches = _OSC8_LINK_RE.findall(ansi)
    assert len(matches) == 3
    ids = [m[0] for m in matches]
    urls = [m[1] for m in matches]
    assert urls == ["https://example.com"] * 3
    assert ids[0] != "" and ids[0] == ids[1] == ids[2]


def test_osc8_nested_links_and_unsorted_stack_precedence() -> None:
    """Nested links and out-of-order overlapping spans follow Style.combine precedence."""
    console = _make_console(width=40)

    # Nested outer/inner links (both different URL and same URL)
    for inner_url in ("https://inner.example", "https://outer.example"):
        nested = Text.from_markup(
            f"[link=https://outer.example]A[link={inner_url}]B[/link]C[/link]"
        )
        segs = [seg for seg in nested.render(console)]
        assert [seg.text for seg in segs] == ["A", "B", "C"]
        sa, sb, sc = (seg.style for seg in segs)
        assert sa is not None and sb is not None and sc is not None
        assert sa.link == sc.link == "https://outer.example"
        assert sb.link == inner_url
        assert sa._link_id != "" and sb._link_id != ""
        assert sa._link_id == sc._link_id
        assert sb._link_id != sa._link_id

    # Manually constructed out-of-order overlapping spans where stack is unsorted:
    # Span 1 (0..5, red + outer link), Span 2 (2..6, blue + inner link), Span 3 (0..3, green + bold)
    # At offset 2..3, stack insertion order is [0, 1, 3, 2], sorted span order is (0, 1, 2, 3),
    # so Span 3's color ("green") overrides Span 2's color ("blue"), while Span 2's link wins.
    unsorted_text = Text(
        "012345",
        spans=[
            Span(0, 5, "red link https://outer.example"),
            Span(2, 6, "blue link https://inner.example"),
            Span(0, 3, "green bold"),
        ],
    )
    segs = list(unsorted_text.render(console))
    assert [seg.text for seg in segs] == ["01", "2", "34", "5"]
    s01, s2, s34, s5 = (seg.style for seg in segs)
    assert s01 is not None and s2 is not None and s34 is not None and s5 is not None
    # Precedence check: Span 3 (green, bold) beats Span 2 (blue) on color at "2"
    assert s01 == Style.parse("green bold link https://outer.example")
    assert s2 == Style.parse("green bold link https://inner.example")
    assert s34 == Style.parse("blue link https://inner.example")
    assert s5 == Style.parse("blue link https://inner.example")
    # Link identity check: Span 1 governs "01"; Span 2 governs "2", "34", "5"
    assert s01._link_id != "" and s2._link_id != ""
    assert s01._link_id != s2._link_id
    assert s2._link_id == s34._link_id == s5._link_id


def test_osc8_base_style_link_with_disjoint_overlapping_and_nested_links() -> None:
    """Text(..., style=Style(link=...)) preserves/separates link IDs across disjoint, overlapping, and nested spans."""
    console = _make_console(width=40)
    base_link = Style(link="https://base.example")

    # 1. Disjoint non-link spans over linked base_style
    disjoint_non_link = Text(
        "one two three",
        style=base_link,
        spans=[Span(0, 3, "bold"), Span(8, 13, "cyan")],
    )
    segs = list(disjoint_non_link.render(console))
    assert [seg.text for seg in segs] == ["one", " two ", "three"]
    s0, s1, s2 = (seg.style for seg in segs)
    assert s0 is not None and s1 is not None and s2 is not None
    assert s0 == base_link + Style(bold=True)
    assert s1 == base_link
    assert s2 == base_link + Style(color="cyan")
    assert s0._link_id == s1._link_id == s2._link_id == base_link._link_id

    # 2. Overlapping non-link spans over linked base_style
    overlapping_non_link = Text(
        "abcdef",
        style=base_link,
        spans=[Span(0, 4, "bold"), Span(2, 6, "italic")],
    )
    segs = list(overlapping_non_link.render(console))
    assert [seg.text for seg in segs] == ["ab", "cd", "ef"]
    styles = [seg.style for seg in segs]
    assert all(st is not None for st in styles)
    sa, sb, sc = (st for st in styles if st is not None)
    assert sa == Style.combine((base_link, Style(bold=True)))
    assert sb == Style.combine((base_link, Style(bold=True), Style(italic=True)))
    assert sc == Style.combine((base_link, Style(italic=True)))
    assert sa._link_id == sb._link_id == sc._link_id == base_link._link_id

    # 3. Disjoint nested link spans (including same URL as base)
    disjoint_nested = Text(
        "AA BB CC",
        style=base_link,
        spans=[
            Span(0, 2, "bold link https://base.example"),
            Span(6, 8, "italic link https://base.example"),
        ],
    )
    segs = list(disjoint_nested.render(console))
    assert [seg.text for seg in segs] == ["AA", " BB ", "CC"]
    s_aa, s_mid, s_cc = (seg.style for seg in segs)
    assert s_aa is not None and s_mid is not None and s_cc is not None
    assert s_aa.bold is True and s_cc.italic is True
    assert s_mid._link_id == base_link._link_id
    assert len({s_aa._link_id, s_mid._link_id, s_cc._link_id}) == 3

    # 4. Overlapping nested link span with inner bold over linked base_style
    overlapping_nested = Text(
        "abcde",
        style=base_link,
        spans=[
            Span(0, 5, "italic"),
            Span(1, 4, "link https://inner.example"),
            Span(2, 3, "bold"),
        ],
    )
    segs = list(overlapping_nested.render(console))
    assert [seg.text for seg in segs] == ["a", "b", "c", "d", "e"]
    s_a, s_b, s_c, s_d, s_e = (seg.style for seg in segs)
    assert (
        s_a is not None
        and s_b is not None
        and s_c is not None
        and s_d is not None
        and s_e is not None
    )
    assert s_a.link == s_e.link == "https://base.example"
    assert s_b.link == s_c.link == s_d.link == "https://inner.example"
    assert s_c.bold is True and s_c.italic is True
    assert s_a._link_id == s_e._link_id == base_link._link_id
    assert s_b._link_id == s_c._link_id == s_d._link_id
    assert s_b._link_id != base_link._link_id


def test_osc8_wrapped_cropped_multiline_render_lines_preserve_distinct_link_ids() -> (
    None
):
    """Wrapped, cropped, ellipsis, and multiline Console.render_lines / Text.render preserve distinct OSC-8 link IDs."""
    console = _make_console(width=20)

    # 1. Single-line render_lines fast path (disjoint + overlapping)
    for markup in (
        "[link=https://example.com]One[/link] [link=https://example.com]Two[/link]",
        "[bold][link=https://example.com]One[/link] [link=https://example.com]Two[/link][/bold]",
    ):
        for outer_style in (None, Style(bgcolor="blue")):
            lines = console.render_lines(
                Text.from_markup(markup),
                console.options.update(width=20),
                style=outer_style,
                pad=True,
            )
            assert len(lines) == 1
            link_segs = [
                seg
                for seg in lines[0]
                if seg.style is not None and seg.style.link is not None
            ]
            assert [seg.text for seg in link_segs] == ["One", "Two"]
            assert link_segs[0].style is not None and link_segs[1].style is not None
            assert link_segs[0].style._link_id != ""
            assert link_segs[1].style._link_id != ""
            assert link_segs[0].style._link_id != link_segs[1].style._link_id

    # 2. Wrapped across lines via Console.render_lines (width=6 wraps "One Two" into 2 lines)
    wrapped_text = Text.from_markup(
        "[bold][link=https://example.com]One[/link] "
        "[link=https://example.com]Two[/link][/bold]"
    )
    wrapped_lines = console.render_lines(
        wrapped_text,
        console.options.update(width=5, overflow="fold"),
        pad=True,
    )
    assert len(wrapped_lines) == 2
    wrapped_links = [
        seg
        for line in wrapped_lines
        for seg in line
        if seg.style is not None and seg.style.link is not None
    ]
    assert [seg.text for seg in wrapped_links] == ["One", "Two"]
    assert wrapped_links[0].style is not None and wrapped_links[1].style is not None
    assert wrapped_links[0].style._link_id != wrapped_links[1].style._link_id

    # 3. Cropped / ellipsis paths keeping two distinct links visible
    crop_cases: tuple[tuple[OverflowMethod, list[str]], ...] = (
        ("crop", ["One", "TwoT"]),
        ("ellipsis", ["One", "Two…"]),
    )
    for overflow, expected_texts in crop_cases:
        crop_text = Text.from_markup(
            "[link=https://example.com]One[/link] "
            "[link=https://example.com]TwoThree[/link]"
        )
        crop_lines = console.render_lines(
            crop_text,
            console.options.update(width=8, overflow=overflow, no_wrap=True),
            pad=False,
        )
        assert len(crop_lines) == 1
        crop_links = [
            seg
            for seg in crop_lines[0]
            if seg.style is not None and seg.style.link is not None
        ]
        assert [seg.text for seg in crop_links] == expected_texts
        assert crop_links[0].style is not None and crop_links[1].style is not None
        assert crop_links[0].style._link_id != ""
        assert crop_links[1].style._link_id != ""
        assert crop_links[0].style._link_id != crop_links[1].style._link_id

    # 4. Multiline Text with same-URL links on separate lines (both Text.render and render_lines)
    multi = Text.from_markup(
        "[link=https://example.com]第一行[/link]\n"
        "[link=https://example.com]第二行[/link]"
    )
    render_links = [
        seg
        for seg in multi.render(console)
        if seg.style is not None and seg.style.link is not None
    ]
    assert [seg.text for seg in render_links] == ["第一行", "第二行"]
    assert render_links[0].style is not None and render_links[1].style is not None
    assert render_links[0].style._link_id != render_links[1].style._link_id

    multi_lines = console.render_lines(
        multi, console.options.update(width=20), pad=True
    )
    assert len(multi_lines) == 2
    multi_line_links = [
        seg
        for line in multi_lines
        for seg in line
        if seg.style is not None and seg.style.link is not None
    ]
    assert [seg.text for seg in multi_line_links] == ["第一行", "第二行"]
    assert (
        multi_line_links[0].style is not None and multi_line_links[1].style is not None
    )
    assert multi_line_links[0].style._link_id != multi_line_links[1].style._link_id


@pytest.mark.parametrize("unicode_version", UNICODE_VERSIONS)
def test_render_lines_fast_cross_segment_graphemes_exact_parity_and_width(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """Text._render_lines_fast matches Segment.split_and_crop_lines on mid-grapheme spans with true visual widths."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    fast_con = Console(
        file=io.StringIO(),
        width=16,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        _environ={},
    )
    slow_con = _ForcedSlowLinesConsole(
        file=io.StringIO(),
        width=16,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        _environ={},
    )
    items: tuple[Text, ...] = (
        Text.from_markup("[red]⚠[/red]\ufe0f 警告"),
        Text.assemble("👨\u200d", ("👧", "green"), " 家庭"),
        Text.assemble(("✌", "yellow"), "\U0001f3fd 胜利"),
        Text.assemble(("🇨", "red"), ("🇳", "blue"), " 国旗"),
        Text.assemble(("e", "red"), ("\u0301", "blue"), "x"),
        Text("\u200d😀", spans=[Span(0, 2, "bold")]),
        Text.from_markup("[red]👨[/red]\u200d👩"),
    )
    justifies: tuple[JustifyMethod, ...] = ("default", "left", "center", "right")
    for item in items:
        for width in (1, 2, 4, 7, 10):
            for justify in justifies:
                opts = fast_con.options.update(width=width, justify=justify)
                for pad in (True, False):
                    fast_lines = fast_con.render_lines(
                        item, opts, pad=pad, new_lines=False
                    )
                    slow_lines = slow_con.render_lines(
                        item, opts, pad=pad, new_lines=False
                    )
                    assert fast_lines == slow_lines
                    if pad:
                        for line in fast_lines:
                            assert Segment.get_line_length(line) == width
                            if not item.plain.startswith("\u200d"):
                                assert (
                                    cell_len(
                                        "".join(s.text for s in line), unicode_version
                                    )
                                    == width
                                )


class _SlowBaselineText(Text):
    """Exact Text subclass used to force the un-accelerated Text._wrap_resolved path."""


def _clone_as_slow_text(source: Text) -> _SlowBaselineText:
    clone = _SlowBaselineText.__new__(_SlowBaselineText)
    clone._text = source._text[:]
    clone.style = source.style
    clone.justify = source.justify
    clone.overflow = source.overflow
    clone.no_wrap = source.no_wrap
    clone.end = source.end
    clone.tab_size = source.tab_size
    clone._spans = source._spans[:]
    clone._length = source._length
    return clone


def _line_snapshot(
    lines: Lines,
) -> list[
    tuple[
        str,
        list[Span],
        int,
        StyleType,
        JustifyMethod | None,
        OverflowMethod | None,
        bool | None,
        str,
        int | None,
    ]
]:
    return [
        (
            line.plain,
            list(line._spans),
            line._length,
            line.style,
            line.justify,
            line.overflow,
            line.no_wrap,
            line.end,
            line.tab_size,
        )
        for line in lines
    ]


def test_wrap_resolved_spanless_full_matrix_parity() -> None:
    """Direct spanless Text._wrap_resolved matches un-accelerated subclass path across the full matrix."""
    console = _make_console(width=20)
    samples = (
        "",
        " ",
        "   ",
        "hello",
        "hello   ",
        "hello world",
        " a  b ",
        "ab   cd",
        "abc  ",
        "abc   ",
        "a\nb",
        "a\n",
        "\n",
        "a\u0301b\u0301c\u0301 ",
        "中文",
        "中文 ",
        "中文   ",
        "中文中文 ",
        "\u3000\u3000\u3000",
        "中\u0300\u0301\u0302文   ",
        "中\u0300\u0301\u0302 ",
        "abc\u3000",
        "abcd\u3000",
        "😀😀😀",
        "a\tb",
        "a\x1bb",
        "a\x00b",
    )
    widths = (-1, 0, 1, 2, 3, 4, 5, 8)
    overflows: tuple[OverflowMethod, ...] = ("fold", "crop", "ellipsis", "ignore")
    justifies: tuple[JustifyMethod, ...] = (
        "default",
        "left",
        "center",
        "right",
        "full",
    )

    for sample in samples:
        src = Text(sample, style="green", end="", tab_size=4)
        for width in widths:
            for overflow in overflows:
                for no_wrap in (False, True):
                    for justify in justifies:
                        fast_lines = src.wrap(
                            console,
                            width,
                            justify=justify,
                            overflow=overflow,
                            no_wrap=no_wrap,
                        )
                        slow_lines = _clone_as_slow_text(src).wrap(
                            console,
                            width,
                            justify=justify,
                            overflow=overflow,
                            no_wrap=no_wrap,
                        )
                        assert _line_snapshot(fast_lines) == _line_snapshot(
                            slow_lines
                        ), (
                            f"Mismatch for {sample!r}, w={width}, overflow={overflow}, "
                            f"no_wrap={no_wrap}, justify={justify}"
                        )

    # Explicit checks for pre-audit pitfalls #1, #2, and #4.
    assert [ln.plain for ln in Text("hello").wrap(console, 0, overflow="ellipsis")] == [
        ""
    ]
    assert [ln.plain for ln in Text("hello").wrap(console, -1, overflow="crop")] == [""]
    assert [ln.plain for ln in Text("hello").wrap(console, 0, overflow="ignore")] == [
        "hello"
    ]
    assert [
        ln.plain
        for ln in Text("hello   ").wrap(console, 5, no_wrap=True, overflow="ellipsis")
    ] == ["hell…"]
    assert [
        ln.plain
        for ln in Text("hello   ").wrap(console, 5, no_wrap=False, overflow="ellipsis")
    ] == ["hello"]
    assert [
        ln.plain
        for ln in Text("a\u0301b\u0301c\u0301 ").wrap(console, 4, no_wrap=False)
    ] == ["a\u0301b\u0301c\u0301"]
    assert [
        ln.plain for ln in Text("a\u0301b\u0301c\u0301 ").wrap(console, 4, no_wrap=True)
    ] == ["a\u0301b\u0301c\u0301 "]
    assert [ln.plain for ln in Text("abc  ").wrap(console, 5, no_wrap=False)] == [
        "abc  "
    ]
    assert [ln.plain for ln in Text("abc   ").wrap(console, 5, no_wrap=False)] == [
        "abc  "
    ]


def test_wrap_resolved_metadata_links_raw_text_and_subclass() -> None:
    """Spanless _wrap_resolved preserves metadata, linked Style identity, raw control fallback, and subclass hooks."""
    console = _make_console(width=20)
    link_style = Style(color="cyan", link="https://example.com")

    meta_cases: tuple[tuple[str, int, bool, OverflowMethod, bool], ...] = (
        ("", 5, False, "fold", True),
        ("hi", 10, False, "fold", True),
        ("hi", 4, False, "fold", True),
        ("hello world", 5, True, "crop", True),
        ("hello world", 5, False, "ignore", True),
        ("hello", 0, False, "ellipsis", True),
        ("hello world", 5, False, "fold", False),
        ("中文", 4, False, "fold", True),
        ("😀😀😀", 4, False, "crop", True),
        ("中文中文", 4, False, "fold", False),
        ("a\nb", 10, False, "fold", False),
        ("a\nb", 10, True, "crop", False),
        ("a\nb", 0, False, "ignore", False),
        ("a\n", 10, False, "fold", False),
        ("\n", 10, False, "fold", False),
    )
    for sample, width, no_wrap, overflow, expect_preserved in meta_cases:
        src = Text(
            sample,
            style=link_style,
            justify="default",
            overflow="ellipsis",
            no_wrap=False,
            end="",
            tab_size=4,
        )
        fast_lines = src.wrap(console, width, no_wrap=no_wrap, overflow=overflow)
        slow_lines = _clone_as_slow_text(src).wrap(
            console, width, no_wrap=no_wrap, overflow=overflow
        )
        assert _line_snapshot(fast_lines) == _line_snapshot(slow_lines)
        for line in fast_lines:
            assert line.style is link_style
            assert line.justify == "default"
            assert line.overflow == "ellipsis"
            if expect_preserved:
                assert (line.no_wrap, line.end, line.tab_size) == (False, "", 4)
            else:
                assert (line.no_wrap, line.end, line.tab_size) == (None, "\n", None)

    # Raw mutated _text containing stripped control codes (\r), empty _text list, and tabs.
    raw_crlf = Text("")
    raw_crlf._text = ["a\r\nb"]
    assert _line_snapshot(raw_crlf.wrap(console, 10)) == _line_snapshot(
        _clone_as_slow_text(raw_crlf).wrap(console, 10)
    )
    assert [ln.plain for ln in raw_crlf.wrap(console, 10)] == ["a", "b"]

    raw_empty = Text("placeholder")
    raw_empty._text = []
    assert _line_snapshot(raw_empty.wrap(console, 10)) == _line_snapshot(
        _clone_as_slow_text(raw_empty).wrap(console, 10)
    )
    assert [ln.plain for ln in raw_empty.wrap(console, 10)] == [""]

    tabbed = Text("a\tb\tc", style="magenta", end="", tab_size=4)
    assert _line_snapshot(tabbed.wrap(console, 6, tab_size=4)) == _line_snapshot(
        _clone_as_slow_text(tabbed).wrap(console, 6, tab_size=4)
    )

    # Incoming non-None resolved_version is preserved unchanged.
    for sample, width in (
        ("", 4),
        ("hello world", 5),
        ("中文", 0),
        ("中", 2),
        ("中文", 2),
    ):
        _, ver = Text(sample)._wrap_resolved(console, width, resolved_version="9.0.0")
        assert ver == "9.0.0"

    # Subclass overriding plain/split must NOT have plain evaluated before split().
    events: list[str] = []

    class _TrackingText(Text):
        @property
        def plain(self) -> str:
            events.append("plain")
            return super().plain

        def split(
            self,
            separator: str = "\n",
            *,
            include_separator: bool = False,
            allow_blank: bool = False,
        ) -> Lines:
            events.append("split")
            return super().split(
                separator,
                include_separator=include_separator,
                allow_blank=allow_blank,
            )

    tracked = _TrackingText("hello world")
    wrapped = tracked.wrap(console, 5)
    assert [ln.plain for ln in wrapped] == ["hello", "world"]
    assert events[0] == "split"


@pytest.mark.parametrize("unicode_version", UNICODE_VERSIONS)
def test_wrap_resolved_non_ascii_all_21_unicode_versions(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """Spanless _wrap_resolved matches un-accelerated baseline across all 21 Unicode versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    console = _make_console(width=16)
    samples = (
        "中文测试文本",
        "中文——测试……结束",
        '他说：“你好”，检查".env"配置',
        "1\ufe0f\u20e32\ufe0f\u20e33\ufe0f\u20e3",
        "👨\u200d👩\u200d👧\u200d👦❤️\u200d🔥测试",
        "👍🏽✌🏽测试",
        "🇨🇳🇺🇸🇯🇵测试",
        "中文中文 ",
        "中\u0300\u0301\u0302文   ",
        "a\u0301b\u0301c\u0301 d\u0301",
        "a \u200d👩 b",
        "  \u200d👩中",
    )
    overflows: tuple[OverflowMethod, ...] = ("fold", "crop", "ellipsis", "ignore")
    for sample in samples:
        src = Text(sample, style="yellow", end="", tab_size=4)
        for width in (1, 2, 3, 4):
            for overflow in overflows:
                for no_wrap in (False, True):
                    fast_lines, fast_ver = src._wrap_resolved(
                        console, width, overflow=overflow, no_wrap=no_wrap
                    )
                    slow_lines = _clone_as_slow_text(src).wrap(
                        console, width, overflow=overflow, no_wrap=no_wrap
                    )
                    assert _line_snapshot(fast_lines) == _line_snapshot(slow_lines)
                    if fast_ver is not None:
                        assert fast_ver == unicode_version


def test_wrap_resolved_direct_fast_path_skips_split_divide_and_folded_cell_len(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct spanless fast path skips split/divide/rstrip_end/_truncate_resolved and redundant cell_len."""
    console = _make_console(width=20)

    def _fail(*_args: object, **_kwargs: object) -> object:
        raise AssertionError(
            "un-accelerated helper must not run on spanless default wrap"
        )

    monkeypatch.setattr(Text, "split", _fail)
    monkeypatch.setattr(Text, "divide", _fail)
    monkeypatch.setattr(Text, "rstrip_end", _fail)
    monkeypatch.setattr(Text, "_truncate_resolved", _fail)

    ascii_doc = Text("the quick brown fox jumps over the lazy dog\n\nsecond line here")
    ascii_lines = ascii_doc.wrap(console, 12, overflow="fold")
    assert [ln.plain for ln in ascii_lines] == [
        "the quick ",
        "brown fox ",
        "jumps over ",
        "the lazy dog",
        "",
        "second line ",
        "here",
    ]

    orig_cell_len = rich_text.cell_len
    cell_len_calls: list[str] = []

    def _counting_cell_len(value: str, unicode_version: str = "auto") -> int:
        cell_len_calls.append(value)
        return orig_cell_len(value, unicode_version)

    monkeypatch.setattr(rich_text, "cell_len", _counting_cell_len)

    # Folded CJK chunks without trailing spaces skip per-chunk cell_len (width >= 2).
    cjk_text = Text("现代终端排版系统需要精确处理简体中文")
    cjk_lines = cjk_text.wrap(console, 8, overflow="fold")
    assert [ln.plain for ln in cjk_lines] == [
        "现代终端",
        "排版系统",
        "需要精确",
        "处理简体",
        "中文",
    ]
    assert cell_len_calls == ["现代终端排版系统需要精确处理简体中文"]

    # Folded chunk ending in whitespace MUST still run cell_len + truncation.
    cell_len_calls.clear()
    trailing_space_lines = Text("中文中文 ").wrap(console, 4, overflow="fold")
    assert [ln.plain for ln in trailing_space_lines] == ["中文", "中文"]
    assert "中文 " in cell_len_calls

    # width=1 MUST NOT skip cell_len on folded wide chunks.
    cell_len_calls.clear()
    width_one_lines = Text("中文").wrap(console, 1, overflow="fold")
    assert [ln.plain for ln in width_one_lines] == [" ", " "]
    assert len(cell_len_calls) >= 2

    # Unwrapped non-ASCII overflow (not offsets, not stripped) reuses para_width > width.
    cell_len_calls.clear()
    cropped_emoji = Text("😀😀😀").wrap(console, 4, overflow="crop", no_wrap=False)
    assert [ln.plain for ln in cropped_emoji] == ["😀😀"]
    assert cell_len_calls == ["😀😀😀"]

    # _resolve_unicode_version must NOT be called on ASCII, empty, width <= 0, or len * 2 <= width.
    def _fail_resolve(_version: str) -> str:
        raise AssertionError("_resolve_unicode_version should not have been called")

    monkeypatch.setattr(rich_text, "_resolve_unicode_version", _fail_resolve)
    assert Text("")._wrap_resolved(console, 4)[1] is None
    assert Text("hello world")._wrap_resolved(console, 5)[1] is None
    assert Text("中文")._wrap_resolved(console, 0)[1] is None
    assert Text("中文")._wrap_resolved(console, -1, no_wrap=True)[1] is None
    assert Text("中")._wrap_resolved(console, 2)[1] is None
    assert Text("中")._wrap_resolved(console, 2, no_wrap=True)[1] is None
    assert Text("中文")._wrap_resolved(console, 2, overflow="ignore")[1] is None


_ANSI_SGR_RE = re.compile(r"\x1b\[[0-9;]*m")


def _capture_osc8_matches(
    renderable: Text | Table | Panel | Styled | str,
    *,
    width: int,
    style: StyleType | None = None,
    theme: Theme | None = None,
    justify: JustifyMethod | None = None,
) -> list[tuple[str, str, str]]:
    buf = io.StringIO()
    con = Console(
        file=buf,
        width=width,
        height=40,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        theme=theme,
        _environ={},
    )
    con.print(renderable, style=style, justify=justify, end="")
    return [
        (link_id, url, _ANSI_SGR_RE.sub("", body))
        for link_id, url, body in _OSC8_LINK_RE.findall(buf.getvalue())
    ]


def test_osc8_crossline_single_link_preserves_link_id_across_containers() -> None:
    """A single wrapped/multiline/tabbed CJK link keeps one OSC-8 _link_id across containers."""
    url = "https://example.com"
    plain_long = "很长的中文文档超链接在窄表格里折行"
    long_markup = f"[link={url}]{plain_long}[/link]"
    long_text = Text.from_markup(long_markup)

    def _make_table(cell: Text | str, *, header: Text | str = "标题") -> Table:
        tbl = Table(header_style="bold", row_styles=["on grey15", "on black"])
        tbl.add_column(header, style="cyan")
        tbl.add_row(cell)
        return tbl

    # 1. Single wrapped CJK link across Console.print (Text & markup str), style=, Table, Panel, Styled
    cases: list[tuple[Text | Table | Panel | Styled | str, int, StyleType | None]] = [
        (long_text, 12, None),
        (long_markup, 12, None),
        (long_text, 12, "italic"),
        (_make_table(long_text), 16, None),
        (_make_table(long_markup), 16, None),
        (Panel(long_text, style="on black"), 16, None),
        (Styled(long_text, "italic"), 12, None),
    ]
    for renderable, width, print_style in cases:
        matches = _capture_osc8_matches(renderable, width=width, style=print_style)
        assert len(matches) >= 2
        ids = [m[0] for m in matches]
        assert all(m[1] == url for m in matches)
        assert ids[0] != "" and len(set(ids)) == 1
        assert "".join(m[2] for m in matches) == plain_long

    # Wrapped hyperlink inside Table header_style="bold"
    hdr_table = _make_table("内容", header=long_markup)
    hdr_matches = _capture_osc8_matches(hdr_table, width=16)
    assert len(hdr_matches) >= 2
    assert hdr_matches[0][0] != "" and len({m[0] for m in hdr_matches}) == 1
    assert "".join(m[2] for m in hdr_matches) == plain_long

    # 2. Wrapped CJK link with inner [bold] across all containers
    inner_bold = Text.from_markup(f"[link={url}]中文[bold]加粗[/bold]折行文档[/link]")
    for renderable, width, print_style in (
        (inner_bold, 8, None),
        (inner_bold, 8, "italic"),
        (_make_table(inner_bold), 12, None),
        (Panel(inner_bold, style="on black"), 12, None),
        (Styled(inner_bold, "italic"), 8, None),
    ):
        matches = _capture_osc8_matches(renderable, width=width, style=print_style)
        assert len(matches) >= 3
        assert all(m[1] == url for m in matches)
        assert matches[0][0] != "" and len({m[0] for m in matches}) == 1
        assert "".join(m[2] for m in matches) == "中文加粗折行文档"

    # 3. Single link spanning an explicit newline
    multiline = Text.from_markup(f"[link={url}]第一行\n第二行[/link]")
    for renderable, width, print_style in (
        (multiline, 20, None),
        (multiline, 20, "italic"),
        (_make_table(multiline), 20, None),
        (Panel(multiline, style="on black"), 20, None),
        (Styled(multiline, "italic"), 20, None),
    ):
        matches = _capture_osc8_matches(renderable, width=width, style=print_style)
        assert len(matches) == 2
        assert [m[2] for m in matches] == ["第一行", "第二行"]
        assert matches[0][0] != "" and matches[0][0] == matches[1][0]

    # 4. Linked base Text.style wrapping across lines keeps one fresh _link_id
    base_link = Style(link="https://base.example")
    base_text = Text(plain_long, style=base_link)
    base_matches = _capture_osc8_matches(base_text, width=12)
    assert len(base_matches) >= 2
    assert len({m[0] for m in base_matches}) == 1
    assert base_matches[0][0] not in ("", base_link._link_id)
    assert "".join(m[2] for m in base_matches) == plain_long

    # 5. Single-line tabbed link keeps one _link_id via Console.print and Console.render_lines
    tabbed = Text.from_markup(f"[link={url}]中文\t文档[/link]")
    tab_matches = _capture_osc8_matches(tabbed, width=30)
    assert len(tab_matches) >= 1
    assert tab_matches[0][0] != "" and len({m[0] for m in tab_matches}) == 1
    con = _make_console(width=30)
    tab_lines = con.render_lines(tabbed, con.options.update(width=30), pad=False)
    assert len(tab_lines) == 1
    tab_link_ids = {
        seg.style._link_id
        for seg in tab_lines[0]
        if seg.style is not None and seg.style.link == url
    }
    assert len(tab_link_ids) == 1 and "" not in tab_link_ids

    # 6. Themed link style (without "link" in name) wrapping across lines
    theme = Theme({"doc_ref": "link https://themed.example"})
    for themed_text in (
        Text(plain_long, style="doc_ref"),
        Text.from_markup(f"[doc_ref]{plain_long}[/doc_ref]"),
    ):
        themed_matches = _capture_osc8_matches(themed_text, width=12, theme=theme)
        assert len(themed_matches) >= 2
        assert all(m[1] == "https://themed.example" for m in themed_matches)
        assert themed_matches[0][0] != "" and len({m[0] for m in themed_matches}) == 1

    # 7. Nested links wrapping across lines keep distinct outer and inner _link_ids
    nested = Text.from_markup(
        "[link=https://outer.example]前文很长"
        "[link=https://inner.example]中间很长折行[/link]"
        "后文很长[/link]"
    )
    nested_matches = _capture_osc8_matches(nested, width=8)
    outer_ids = {m[0] for m in nested_matches if m[1] == "https://outer.example"}
    inner_ids = {m[0] for m in nested_matches if m[1] == "https://inner.example"}
    assert len(outer_ids) == 1 and len(inner_ids) == 1
    assert outer_ids != inner_ids

    # 8. Text subclass also preserves cross-line _link_id continuity
    sub_text = _ForcedSlowText(
        plain_long, spans=[Span(0, len(plain_long), f"link {url}")]
    )
    sub_matches = _capture_osc8_matches(sub_text, width=12)
    assert len(sub_matches) >= 2
    assert sub_matches[0][0] != "" and len({m[0] for m in sub_matches}) == 1


def test_osc8_crossline_separate_prints_and_distinct_same_url_links() -> None:
    """Separate console.print calls emit fresh IDs and distinct same-URL spans stay distinct."""
    url = "https://example.com"
    wrapped = Text.from_markup(f"[link={url}]很长的中文文档超链接在窄表格里折行[/link]")
    orig_style = wrapped.style
    orig_spans = list(wrapped._spans)

    first_matches = _capture_osc8_matches(wrapped, width=12)
    second_matches = _capture_osc8_matches(wrapped, width=12)
    assert len(first_matches) >= 2 and len(second_matches) >= 2
    first_ids = {m[0] for m in first_matches}
    second_ids = {m[0] for m in second_matches}
    assert len(first_ids) == 1 and len(second_ids) == 1
    assert first_ids != second_ids
    assert wrapped.style == orig_style
    assert wrapped._spans == orig_spans

    # Separate prints of a single-line link also emit fresh distinct IDs
    single = Text.from_markup(f"[link={url}]文档[/link]")
    s1 = _capture_osc8_matches(single, width=20)
    s2 = _capture_osc8_matches(single, width=20)
    assert len(s1) == 1 and len(s2) == 1 and s1[0][0] != s2[0][0]

    # Distinct same-URL links remain distinct (adjacent, multiline, and inside styled containers)
    for markup in (
        f"[link={url}]文档一[/link] [link={url}]文档二[/link]",
        f"[link={url}]第一行[/link]\n[link={url}]第二行[/link]",
    ):
        txt = Text.from_markup(markup)
        tbl = Table(header_style="bold")
        tbl.add_column("列", style="cyan")
        tbl.add_row(txt)
        for renderable, width, print_style in (
            (txt, 20, None),
            (txt, 8, "italic"),
            (Panel(txt, style="on black"), 20, None),
            (tbl, 20, None),
        ):
            matches = _capture_osc8_matches(renderable, width=width, style=print_style)
            assert len(matches) == 2
            assert matches[0][0] != "" and matches[1][0] != ""
            assert matches[0][0] != matches[1][0]

    # Reusing the same Style(link=url) instance across two separate spans
    shared = Style(link=url)
    assembled_short = Text.assemble(("文档一", shared), " ", ("文档二", shared))
    short_matches = _capture_osc8_matches(assembled_short, width=30)
    assert [m[2] for m in short_matches] == ["文档一", "文档二"]
    assert len({short_matches[0][0], short_matches[1][0], shared._link_id}) == 3

    # Wrapped reused Style(link=url): each span stays internally continuous yet distinct from the other
    assembled_long = Text.assemble(
        ("第一篇很长的中文文档", shared), "\n", ("第二篇很长的中文文档", shared)
    )
    long_matches = _capture_osc8_matches(assembled_long, width=10)
    assert len(long_matches) >= 4
    doc1_ids: list[str] = []
    doc2_ids: list[str] = []
    seen_doc1 = ""
    for link_id, _, body in long_matches:
        if len(seen_doc1) < len("第一篇很长的中文文档"):
            seen_doc1 += body
            doc1_ids.append(link_id)
        else:
            doc2_ids.append(link_id)
    assert seen_doc1 == "第一篇很长的中文文档"
    assert len(set(doc1_ids)) == 1 and len(set(doc2_ids)) == 1
    assert len({doc1_ids[0], doc2_ids[0], shared._link_id}) == 3

    # Direct Text.render(console) preserves default preserve_link_ids=False semantics
    con = _make_console(width=30)
    direct_segs = [
        seg
        for seg in assembled_short.render(con)
        if seg.style is not None and seg.style.link == url
    ]
    assert [seg.text for seg in direct_segs] == ["文档一", "文档二"]
    assert direct_segs[0].style is not None and direct_segs[1].style is not None
    assert direct_segs[0].style._link_id != direct_segs[1].style._link_id


def test_osc8_slotted_text_subclass_and_grandchild_preserve_slots_and_link_id() -> None:
    """Slotted Text subclasses (and dict grandchildren) render links without AttributeError."""
    url = "https://example.com"
    recorded: list[tuple[str, str, int, str | None]] = []

    class _SlottedTaggedText(Text):
        __slots__ = ("tag", "optional_slot")

        def __init__(
            self,
            text: str = "",
            *,
            tag: str,
            style: StyleType = "",
            spans: list[Span] | None = None,
        ) -> None:
            super().__init__(text, style=style, spans=spans)
            self.tag = tag
            # Leave optional_slot unset to ensure sparse slots copy cleanly.

        def wrap(
            self,
            console: Console,
            width: int,
            *,
            justify: JustifyMethod | None = None,
            overflow: OverflowMethod | None = None,
            tab_size: int = 8,
            no_wrap: bool | None = None,
        ) -> Lines:
            recorded.append(
                (self.tag, getattr(self, "optional_slot", "<unset>"), len(self), None)
            )
            return super().wrap(
                console,
                width,
                justify=justify,
                overflow=overflow,
                tab_size=tab_size,
                no_wrap=no_wrap,
            )

    class _GrandchildTaggedText(_SlottedTaggedText):
        def __init__(
            self,
            text: str = "",
            *,
            tag: str,
            extra: str,
            style: StyleType = "",
            spans: list[Span] | None = None,
        ) -> None:
            super().__init__(text, tag=tag, style=style, spans=spans)
            self.extra = extra

        def wrap(
            self,
            console: Console,
            width: int,
            *,
            justify: JustifyMethod | None = None,
            overflow: OverflowMethod | None = None,
            tab_size: int = 8,
            no_wrap: bool | None = None,
        ) -> Lines:
            recorded.append(
                (
                    self.tag,
                    getattr(self, "optional_slot", "<unset>"),
                    len(self),
                    self.extra,
                )
            )
            return Text.wrap(
                self,
                console,
                width,
                justify=justify,
                overflow=overflow,
                tab_size=tab_size,
                no_wrap=no_wrap,
            )

    def _render_link_segments(obj: Text, width: int) -> list[Segment]:
        con = _make_console(width=width)
        return [
            seg
            for seg in con.render(obj, con.options.update(width=width))
            if seg.style is not None and seg.style.link == url
        ]

    # 1. Pure slotted subclass: single-line and wrapped link (span + base style + Panel)
    plain_long = "很长的中文文档超链接在窄表格里折行"
    slotted_single = _SlottedTaggedText(
        "文档", tag="single", spans=[Span(0, 2, f"link {url}")]
    )
    assert not hasattr(slotted_single, "__dict__")
    single_segs = _render_link_segments(slotted_single, width=20)
    assert len(single_segs) == 1
    assert single_segs[0].style is not None and single_segs[0].style._link_id != ""
    assert single_segs[0].text == "文档"

    slotted_wrapped = _SlottedTaggedText(
        plain_long, tag="wrapped", spans=[Span(0, len(plain_long), f"link {url}")]
    )
    orig_spans = list(slotted_wrapped._spans)
    wrapped_segs = _render_link_segments(slotted_wrapped, width=12)
    assert len(wrapped_segs) >= 2
    wrapped_ids = {seg.style._link_id for seg in wrapped_segs if seg.style is not None}
    assert len(wrapped_ids) == 1 and "" not in wrapped_ids
    assert "".join(seg.text for seg in wrapped_segs) == plain_long
    assert slotted_wrapped._spans == orig_spans

    panel_matches = _capture_osc8_matches(Panel(slotted_wrapped), width=16)
    assert len(panel_matches) >= 2
    assert all(m[1] == url for m in panel_matches)
    assert panel_matches[0][0] != "" and len({m[0] for m in panel_matches}) == 1
    assert "".join(m[2] for m in panel_matches) == plain_long

    # Also verify initialized optional_slot survives copy.copy(self)
    base_link = Style(link=url)
    slotted_base = _SlottedTaggedText(plain_long, tag="base", style=base_link)
    slotted_base.optional_slot = "present"
    base_segs = _render_link_segments(slotted_base, width=12)
    assert len(base_segs) >= 2
    base_ids = {seg.style._link_id for seg in base_segs if seg.style is not None}
    assert len(base_ids) == 1 and base_ids != {""} and base_ids != {base_link._link_id}
    assert slotted_base.optional_slot == "present"

    # 2. Grandchild with inherited __slots__ AND its own __dict__
    grandchild = _GrandchildTaggedText(
        plain_long,
        tag="inherited",
        extra="dict-value",
        spans=[Span(0, len(plain_long), f"link {url}")],
    )
    assert hasattr(grandchild, "__dict__")
    gc_segs = _render_link_segments(grandchild, width=12)
    assert len(gc_segs) >= 2
    gc_ids = {seg.style._link_id for seg in gc_segs if seg.style is not None}
    assert len(gc_ids) == 1 and "" not in gc_ids
    assert "".join(seg.text for seg in gc_segs) == plain_long

    assert recorded == [
        ("single", "<unset>", 2, None),
        ("wrapped", "<unset>", len(plain_long), None),
        ("wrapped", "<unset>", len(plain_long), None),
        ("base", "present", len(plain_long), None),
        ("inherited", "<unset>", len(plain_long), "dict-value"),
    ]


def test_osc8_full_justify_preserves_link_id_on_expanded_spaces() -> None:
    """justify='full' keeps one OSC-8 _link_id across words and expanded inter-word spaces."""
    url = "https://example.com"
    base_url = "https://base.example"
    base_link = Style(link=base_url)

    cases: list[tuple[Text, int, str, str | None]] = [
        (
            Text.from_markup(
                f"[link={url}]one two three four five[/link]", justify="full"
            ),
            12,
            url,
            None,
        ),
        (
            Text("one two three four five", style=base_link, justify="full"),
            12,
            base_url,
            base_link._link_id,
        ),
        (
            Text(
                "one two three four five",
                style=base_link,
                spans=[Span(0, 23, "bold")],
                justify="full",
            ),
            12,
            base_url,
            base_link._link_id,
        ),
        (
            Text.from_markup(f"[link={url}]中文 文档 折行 测试[/link]", justify="full"),
            12,
            url,
            None,
        ),
    ]

    for text, width, expected_url, forbidden_id in cases:
        con = _make_console(width=width)
        opts = con.options.update(width=width, justify="full")
        link_segs = [
            seg
            for seg in con.render(text, opts)
            if seg.style is not None and seg.style.link == expected_url
        ]
        assert len(link_segs) >= 3
        assert any("  " in seg.text for seg in link_segs)
        seg_ids = {seg.style._link_id for seg in link_segs if seg.style is not None}
        assert len(seg_ids) == 1
        only_id = next(iter(seg_ids))
        assert only_id != ""
        if forbidden_id is not None:
            assert only_id != forbidden_id

        for ansi_matches in (
            _capture_osc8_matches(text, width=width, justify="full"),
            _capture_osc8_matches(Panel(text), width=width + 4),
        ):
            assert len(ansi_matches) >= 2
            assert all(m[1] == expected_url for m in ansi_matches)
            assert any("  " in m[2] for m in ansi_matches)
            assert ansi_matches[0][0] != "" and len({m[0] for m in ansi_matches}) == 1
            if forbidden_id is not None:
                assert ansi_matches[0][0] != forbidden_id

    # Direct get_style_at_offset preserves pre-resolved _link_id on base, bold overlay, and inner link
    con = _make_console(width=20)
    inner_link = Style(link="https://inner.example")
    styled_text = Text(
        "abcdef",
        style=base_link,
        spans=[Span(1, 5, "bold"), Span(3, 5, inner_link)],
    )
    at_base = styled_text.get_style_at_offset(con, 0)
    at_bold = styled_text.get_style_at_offset(con, 2)
    at_inner = styled_text.get_style_at_offset(con, 4)
    assert at_base is not base_link and at_base._link_id == base_link._link_id
    assert at_bold.bold is True and at_bold._link_id == base_link._link_id
    assert at_inner is not inner_link and at_inner._link_id == inner_link._link_id


def test_truncate_preserves_exact_cjk_pairs_ellipsis_and_crop() -> None:
    """Text.truncate backs up instead of splitting exact 2-char '——'/'……' pairs."""
    cases: list[tuple[str, int, OverflowMethod, str, str]] = [
        # (source, max_width, overflow, expected_unpadded, expected_padded)
        ("中文——说明", 6, "ellipsis", "中文…", "中文… "),
        ("中文……说明", 6, "ellipsis", "中文…", "中文… "),
        ("中文……", 6, "ellipsis", "中文……", "中文……"),
        ("中文——", 6, "ellipsis", "中文——", "中文——"),
        ("中文——说明", 7, "ellipsis", "中文——…", "中文——…"),
        ("中文……说明", 7, "ellipsis", "中文………", "中文………"),
        ("中文——说明", 5, "crop", "中文", "中文 "),
        ("中文……说明", 5, "crop", "中文", "中文 "),
        ("中文——说明", 5, "fold", "中文", "中文 "),
        ("中文——说明", 6, "crop", "中文——", "中文——"),
        ("中文……说明", 6, "crop", "中文……", "中文……"),
        ("中文——", 5, "crop", "中文", "中文 "),
        ("中文……", 5, "crop", "中文", "中文 "),
        # Adjacent distinct pairs
        ("a——……b", 2, "crop", "a", "a "),
        ("a——……b", 3, "ellipsis", "a…", "a… "),
        ("a——……b", 3, "crop", "a——", "a——"),
        ("a——……b", 4, "ellipsis", "a——…", "a——…"),
        ("a——……b", 4, "crop", "a——", "a—— "),
        ("a——……b", 5, "ellipsis", "a——…", "a——… "),
        # Single chars and 3-/4-char runs are NOT exact 2-char pairs
        ("中文—说明", 6, "ellipsis", "中文—…", "中文—…"),
        ("中文…说明", 6, "ellipsis", "中文……", "中文……"),
        ("中文———说明", 6, "ellipsis", "中文—…", "中文—…"),
        ("中文———说明", 7, "ellipsis", "中文——…", "中文——…"),
        ("中文————说明", 6, "ellipsis", "中文—…", "中文—…"),
        ("中文————说明", 7, "ellipsis", "中文——…", "中文——…"),
        ("中文………说明", 6, "ellipsis", "中文……", "中文……"),
        ("中文………说明", 7, "ellipsis", "中文………", "中文………"),
        ("中文…………说明", 6, "ellipsis", "中文……", "中文……"),
        ("中文———说明", 5, "crop", "中文—", "中文—"),
        ("中文————说明", 5, "crop", "中文—", "中文—"),
        ("中文………说明", 5, "crop", "中文…", "中文…"),
        # Narrow widths 1 and 2
        ("——说明", 1, "crop", "", " "),
        ("……说明", 1, "crop", "", " "),
        ("——说明", 1, "ellipsis", "…", "…"),
        ("……说明", 1, "ellipsis", "…", "…"),
        ("——说明", 2, "crop", "——", "——"),
        ("……说明", 2, "crop", "……", "……"),
        ("——说明", 2, "ellipsis", "…", "… "),
        ("……说明", 2, "ellipsis", "…", "… "),
        ("——", 1, "crop", "", " "),
        ("……", 1, "crop", "", " "),
        ("——", 1, "ellipsis", "…", "…"),
        # Zero-width prefix, real space, and combining mark cases
        ("\u200b——说明", 1, "crop", "\u200b", "\u200b "),
        ("\u200b——说明", 2, "ellipsis", "\u200b…", "\u200b… "),
        ("中 ——说明", 5, "ellipsis", "中 …", "中 … "),
        ("a—\u0301—b", 2, "crop", "a—\u0301", "a—\u0301"),
        ("a——\u0301b", 2, "crop", "a", "a "),
        ("a——\u0301b", 3, "ellipsis", "a…", "a… "),
        # Existing synthetic ghost space on split wide char remains untouched
        ("中——说明", 2, "ellipsis", " …", " …"),
        # Ignore overflow leaves text untouched
        ("中文——说明", 6, "ignore", "中文——说明", "中文——说明"),
    ]
    for source, width, overflow, exp_unpadded, exp_padded in cases:
        t_unpadded = Text(source)
        t_unpadded.truncate(width, overflow=overflow, pad=False)
        assert t_unpadded.plain == exp_unpadded, (source, width, overflow, False)
        if overflow != "ignore":
            assert cell_len(t_unpadded.plain) <= width

        t_padded = Text(source)
        t_padded.truncate(width, overflow=overflow, pad=True)
        assert t_padded.plain == exp_padded, (source, width, overflow, True)
        if overflow != "ignore":
            assert cell_len(t_padded.plain) == width

    # ZWJ-preceded dashes must not be stripped (no dangling trailing ZWJ, exact padded width)
    for sample in ("😀\u200d——说明", "\u200d——说明", "a\u200d——b", "—\u200d——b"):
        for width in range(1, cell_len(sample) + 1):
            for overflow in ("crop", "ellipsis"):
                overflow_mode: OverflowMethod = overflow
                t_unpad = Text(sample)
                t_unpad.truncate(width, overflow=overflow_mode, pad=False)
                assert not t_unpad.plain.endswith("\u200d")
                assert not t_unpad.plain.endswith("\u200d…")
                t_pad = Text(sample)
                t_pad.truncate(width, overflow=overflow_mode, pad=True)
                assert cell_len(t_pad.plain) == width


def test_truncate_cjk_pair_styled_spans_and_justify_padding() -> None:
    """Trimmed CJK pairs clamp spans before padding and preserve left/center/right widths."""
    spans = [Span(0, 6, "red"), Span(2, 4, "bold"), Span(4, 6, "blue")]

    ell = Text("中文——说明", spans=list(spans))
    ell.truncate(6, overflow="ellipsis", pad=True)
    assert ell.plain == "中文… "
    assert cell_len(ell.plain) == 6
    assert ell.spans == [Span(0, 3, "red"), Span(2, 3, "bold")]

    crop = Text("中文……说明", spans=list(spans))
    crop.truncate(5, overflow="crop", pad=True)
    assert crop.plain == "中文 "
    assert cell_len(crop.plain) == 5
    assert crop.spans == [Span(0, 2, "red")]

    console = _make_console(width=20)
    expected_justify: dict[
        tuple[JustifyMethod, OverflowMethod, int], tuple[str, list[Span]]
    ] = {
        ("left", "ellipsis", 6): ("中文… ", [Span(0, 3, "red"), Span(2, 3, "bold")]),
        ("center", "ellipsis", 6): ("中文… ", [Span(0, 3, "red"), Span(2, 3, "bold")]),
        ("right", "ellipsis", 6): (" 中文…", [Span(1, 4, "red"), Span(3, 4, "bold")]),
        ("left", "crop", 5): ("中文 ", [Span(0, 2, "red")]),
        ("center", "crop", 5): ("中文 ", [Span(0, 2, "red")]),
        ("right", "crop", 5): (" 中文", [Span(1, 3, "red")]),
    }
    for sample in ("中文——说明", "中文……说明"):
        for (justify, overflow, width), (
            exp_plain,
            exp_spans,
        ) in expected_justify.items():
            fast_lines = Lines([Text(sample, spans=list(spans))])
            fast_lines.justify(console, width, justify=justify, overflow=overflow)
            slow_lines = Lines([_clone_as_slow_text(Text(sample, spans=list(spans)))])
            slow_lines.justify(console, width, justify=justify, overflow=overflow)
            assert fast_lines[0].plain == exp_plain
            assert fast_lines[0].spans == exp_spans
            assert cell_len(fast_lines[0].plain) == width
            assert slow_lines[0].plain == fast_lines[0].plain
            assert slow_lines[0].spans == fast_lines[0].spans

    for sample in ("——说明", "……说明"):
        for width, overflow in ((1, "crop"), (2, "ellipsis")):
            overflow_mode: OverflowMethod = overflow
            for justify in ("left", "center", "right"):
                justify_mode: JustifyMethod = justify
                fast_lines = Lines([Text(sample, spans=[Span(0, 4, "green")])])
                fast_lines.justify(
                    console, width, justify=justify_mode, overflow=overflow_mode
                )
                slow_lines = Lines(
                    [_clone_as_slow_text(Text(sample, spans=[Span(0, 4, "green")]))]
                )
                slow_lines.justify(
                    console, width, justify=justify_mode, overflow=overflow_mode
                )
                assert cell_len(fast_lines[0].plain) == width
                assert fast_lines[0].plain == slow_lines[0].plain
                assert fast_lines[0].spans == slow_lines[0].spans


def test_table_and_console_render_lines_cjk_pair_truncation_parity() -> None:
    """Table direct/template/slow paths and Console.render_lines match byte-for-byte."""
    from rich.table import Column, _Cell

    class _SlowTable(Table):
        def _get_cells(
            self, console: Console, column_index: int, column: Column
        ) -> Iterable[_Cell]:
            return super()._get_cells(console, column_index, column)

    def _render_table(
        rows: list[str],
        *,
        width: int,
        justify: JustifyMethod,
        overflow: OverflowMethod,
        as_text: bool,
        slow_subclass: bool = False,
    ) -> list[str]:
        table_cls = _SlowTable if slow_subclass else Table
        table = table_cls(box=box.SQUARE, show_header=False)
        table.add_column(width=width, justify=justify, overflow=overflow, no_wrap=True)
        for row in rows:
            table.add_row(Text(row) if as_text else row)
        con = _make_console(width=40)
        con.print(table)
        return con.export_text(styles=False).splitlines()

    sample_rows = [
        "中文——说明",  # first row (non-template)
        "中文……说明",  # middle row (template row fast path)
        "中文——说明",  # middle row (template row fast path)
        "中文……",  # exact fit untruncated (must differ from "中文……说明"!)
        "中文———说明",  # 3-char run (not an exact pair)
        "中文……说明",  # last row (non-template)
    ]
    for justify in ("left", "center", "right"):
        justify_mode: JustifyMethod = justify
        fast_out = _render_table(
            sample_rows,
            width=6,
            justify=justify_mode,
            overflow="ellipsis",
            as_text=False,
        )
        slow_out = _render_table(
            sample_rows,
            width=6,
            justify=justify_mode,
            overflow="ellipsis",
            as_text=True,
        )
        sub_out = _render_table(
            sample_rows,
            width=6,
            justify=justify_mode,
            overflow="ellipsis",
            as_text=False,
            slow_subclass=True,
        )
        assert fast_out == slow_out == sub_out
        assert len({cell_len(line) for line in fast_out}) == 1
        expected_trunc = "│  中文… │" if justify_mode == "right" else "│ 中文…  │"
        assert fast_out[1] == expected_trunc
        assert fast_out[2] == expected_trunc
        assert fast_out[3] == expected_trunc
        assert fast_out[4] == "│ 中文…… │"
        assert fast_out[5] == "│ 中文—… │"
        assert fast_out[6] == expected_trunc

        crop_fast = _render_table(
            ["中文——说明", "中文……说明", "中文——说明"],
            width=5,
            justify=justify_mode,
            overflow="crop",
            as_text=False,
        )
        crop_slow = _render_table(
            ["中文——说明", "中文……说明", "中文——说明"],
            width=5,
            justify=justify_mode,
            overflow="crop",
            as_text=True,
        )
        assert crop_fast == crop_slow
        exp_crop = "│  中文 │" if justify_mode == "right" else "│ 中文  │"
        assert crop_fast[1:4] == [exp_crop, exp_crop, exp_crop]

    # Narrow Table cells (width=1, 2) for leading pairs
    narrow_specs: tuple[tuple[int, OverflowMethod], ...] = (
        (1, "crop"),
        (1, "ellipsis"),
        (2, "crop"),
        (2, "ellipsis"),
    )
    table_justifies: tuple[JustifyMethod, ...] = ("left", "center", "right")
    for width, overflow_mode in narrow_specs:
        for justify_mode in table_justifies:
            rows = ["——说明", "……说明", "——"]
            fast_out = _render_table(
                rows,
                width=width,
                justify=justify_mode,
                overflow=overflow_mode,
                as_text=False,
            )
            slow_out = _render_table(
                rows,
                width=width,
                justify=justify_mode,
                overflow=overflow_mode,
                as_text=True,
            )
            assert fast_out == slow_out
            assert len({cell_len(line) for line in fast_out}) == 1

    # Console.render_lines exact segment-for-segment parity (plain str vs Text)
    con = _make_console(width=20)
    cell_style = Style(color="cyan")
    samples = (
        "中文——说明",
        "中文……说明",
        "中文———说明",
        "——",
        "……",
        "——\n……",
        "中文——说明\n中文……说明",
        "\u200d👩——b",
    )
    all_justifies: tuple[JustifyMethod, ...] = (
        "default",
        "left",
        "center",
        "right",
        "full",
    )
    all_overflows: tuple[OverflowMethod, ...] = ("ellipsis", "crop", "fold")
    for sample in samples:
        for width in (1, 2, 3, 5, 6, 7):
            for j_mode in all_justifies:
                for o_mode in all_overflows:
                    for no_wrap in (True, False):
                        opts = con.options.update(
                            width=width,
                            justify=j_mode,
                            overflow=o_mode,
                            no_wrap=no_wrap,
                        )
                        for pad in (True, False):
                            for new_lines in (False, True):
                                str_lines = con.render_lines(
                                    sample,
                                    opts,
                                    style=cell_style,
                                    pad=pad,
                                    new_lines=new_lines,
                                )
                                txt_lines = con.render_lines(
                                    Text(sample),
                                    opts,
                                    style=cell_style,
                                    pad=pad,
                                    new_lines=new_lines,
                                )
                                assert str_lines == txt_lines, (
                                    sample,
                                    width,
                                    j_mode,
                                    o_mode,
                                    no_wrap,
                                    pad,
                                    new_lines,
                                )


def test_rule_reuses_shared_is_split_cjk_pair_and_preserves_zwj_dash() -> None:
    """Rule title truncation delegates to rich.cells._is_split_cjk_pair including ZWJ guard."""
    from rich.rule import Rule, _truncate_title

    assert rich_cells._is_split_cjk_pair("中文——说明", "中文—") is True
    assert rich_cells._is_split_cjk_pair("😀\u200d——说明", "😀\u200d—") is False

    con = _make_console(width=10)
    con.print(Rule("中文——说明"))
    assert con.export_text(styles=False).splitlines() == ["─ 中文… ──"]

    for width in range(4, 14):
        con_zwj = _make_console(width=width)
        con_zwj.print(Rule("😀\u200d——东京"))
        line = con_zwj.export_text(styles=False).splitlines()[0]
        assert cell_len(line) == width
        assert "\u200d…" not in line

        con_lead = _make_console(width=width)
        con_lead.print(Rule("\u200d——东京", align="left"))
        lead_line = con_lead.export_text(styles=False).splitlines()[0]
        assert cell_len(lead_line) == width
        assert "\u200d…" not in lead_line

    zwj_title = Text("\u200d——东京")
    _truncate_title(zwj_title, 2)
    assert zwj_title.plain == "\u200d—…"
    assert cell_len(zwj_title.plain) == 2


@pytest.mark.parametrize("unicode_version", UNICODE_VERSIONS)
def test_cjk_pair_truncation_all_21_unicode_versions(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """CJK pair truncation stays consistent across all 21 Unicode versions (4.1.0..17.0.0)."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    con = _make_console(width=20)

    for sample in ("中文——说明", "中文……说明"):
        t_ell = Text(sample)
        t_ell.truncate(6, overflow="ellipsis", pad=True)
        assert t_ell.plain == "中文… "
        t_crop = Text(sample)
        t_crop.truncate(5, overflow="crop", pad=True)
        assert t_crop.plain == "中文 "

    samples = (
        "中文——说明",
        "中文……说明",
        "中文———说明",
        "中文————说明",
        "中文………说明",
        "😀\u200d——说明",
        "\u200d👩——说明",
        "——说明",
    )
    for sample in samples:
        for width in (1, 2, 5, 6, 7):
            for overflow in ("ellipsis", "crop"):
                o_mode: OverflowMethod = overflow
                src = Text(sample)
                fast_wrapped, _ = src._wrap_resolved(
                    con, width, overflow=o_mode, no_wrap=True
                )
                slow_wrapped = _clone_as_slow_text(src).wrap(
                    con, width, overflow=o_mode, no_wrap=True
                )
                assert [ln.plain for ln in fast_wrapped] == [
                    ln.plain for ln in slow_wrapped
                ]
                for justify in ("left", "center", "right"):
                    j_mode: JustifyMethod = justify
                    opts = con.options.update(
                        width=width, justify=j_mode, overflow=o_mode, no_wrap=True
                    )
                    assert con.render_lines(sample, opts) == con.render_lines(
                        Text(sample), opts
                    )


def test_rule_dash_and_ellipsis_fill_preserved_without_unstyled_space() -> None:
    """Rule preserves em-dash/ellipsis fill characters and styling instead of trimming synthetic pairs."""
    from rich.rule import Rule

    rule_style = Style(color="red")

    def _render_rule(rule: Rule, width: int) -> tuple[str, list[Segment]]:
        con = _make_console(width=width)
        segments = [seg for seg in con.render(rule) if seg.text != "\n"]
        return "".join(seg.text for seg in segments), segments

    for ch in ("—", "…"):
        # Exact-fit centered width=9 (right_length=1 -> repeated fill synthesizes pair)
        plain, segments = _render_rule(Rule("Title", characters=ch, style="red"), 9)
        assert plain == f"{ch} Title {ch}"
        assert segments[-1] == Segment(f" {ch}", rule_style)

        # Overflowing centered width=16 (truncate_width=12, right_length=1)
        plain, segments = _render_rule(
            Rule("A very long rule title", characters=ch, style="red"), 16
        )
        assert plain == f"{ch} A very long… {ch}"
        assert cell_len(plain) == 16
        assert segments[-1] == Segment(f" {ch}", rule_style)

        # Exact-fit align="left" (right_length=1)
        plain, segments = _render_rule(
            Rule("Title", characters=ch, align="left", style="red"), 7
        )
        assert plain == f"Title {ch}"
        assert segments[-1] == Segment(ch, rule_style)

        # Overflowing align="left" (truncate_width=8, right_length=1)
        plain, segments = _render_rule(
            Rule("A very long rule title", characters=ch, align="left", style="red"), 10
        )
        assert plain == f"A very … {ch}"
        assert cell_len(plain) == 10
        assert segments[-1] == Segment(ch, rule_style)

        # Title-less width=1 and non-positive _rule_line widths
        bare_rule = Rule(characters=ch, style="red")
        plain, segments = _render_rule(bare_rule, 1)
        assert plain == ch
        assert segments == [Segment(ch, rule_style)]
        assert bare_rule._rule_line(1, 0, ch).plain == ""
        assert bare_rule._rule_line(1, -1, ch).plain == ""

    # Paired characters="——" at width=6 (centered, left, title-less) and width=1
    plain, segments = _render_rule(Rule("AB", characters="——", style="red"), 6)
    assert plain == "— AB —"
    assert segments[-1] == Segment(" —", rule_style)

    plain, segments = _render_rule(
        Rule("ABCD", characters="——", align="left", style="red"), 6
    )
    assert plain == "ABCD —"
    assert segments[-1] == Segment("—", rule_style)

    plain, segments = _render_rule(Rule(characters="——", style="red"), 6)
    assert plain == "——————"
    assert segments == [Segment("——————", rule_style)]

    plain, segments = _render_rule(Rule(characters="——", style="red"), 1)
    assert plain == "—"
    assert segments == [Segment("—", rule_style)]

    # Multi-char characters="·——" at width=8 (width % 3 == 2) and aligned right_length=8
    plain, segments = _render_rule(Rule(characters="·——", style="red"), 8)
    assert plain == "·——·——·—"
    assert segments == [Segment("·——·——·—", rule_style)]

    plain, segments = _render_rule(
        Rule("A", characters="·——", align="left", style="red"), 10
    )
    assert plain == "A ·——·——·—"
    assert segments[-1] == Segment("·——·——·—", rule_style)

    plain, segments = _render_rule(
        Rule("A", characters="·——", align="center", style="red"), 19
    )
    assert plain == "·——·——·— A ·——·——·—"
    assert segments[-1] == Segment(" ·——·——·—", rule_style)

    # Control codes in characters remain stripped before cropping
    plain, segments = _render_rule(Rule("Title", characters="\r—", style="red"), 9)
    assert plain == "— Title —"
    assert segments[-1] == Segment(" —", rule_style)
