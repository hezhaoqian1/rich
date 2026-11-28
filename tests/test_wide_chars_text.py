"""Regression tests for Text truncation, wrapping, padding, cropping, and tab expansion."""

from __future__ import annotations

import io
import re
from typing import Iterator, cast

import pytest

from rich import box
from rich._wrap import divide_line
from rich.align import AlignMethod
from rich.cells import cell_len
from rich.console import Console, JustifyMethod, OverflowMethod
from rich.highlighter import ISO8601Highlighter, ReprHighlighter
from rich.measure import Measurement
from rich.segment import Segment
from rich.style import Style
from rich.table import Table
from rich.text import Span, Text, _compile_named_groups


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
