"""Regression tests for Text truncation, wrapping, padding, cropping, and tab expansion."""

from __future__ import annotations

import io

import pytest

from rich._wrap import divide_line
from rich.align import AlignMethod
from rich.console import Console, OverflowMethod
from rich.text import Span, Text


def _make_console(width: int = 20) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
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
