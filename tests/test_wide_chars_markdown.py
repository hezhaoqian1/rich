"""Regression tests for Markdown <kbd> style isolation, table wrapping, and measurement."""

from __future__ import annotations

from collections import Counter
import io
import re
import sys

import pytest

from rich.cells import cell_len
from rich.color import Color
from rich.console import Console, ConsoleOptions, RenderableType, RenderResult
from rich.markdown import ImageItem, Markdown, MarkdownContext
from rich.measure import Measurement
from rich.panel import Panel
from rich.segment import Segment
from rich.style import Style
from rich.table import Table
from rich.text import Text
from rich.theme import Theme


def _make_console(width: int = 80, theme: Theme | None = None) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        color_system="truecolor",
        legacy_windows=False,
        theme=theme,
        _environ={},
    )


def _render_segments(
    markdown: Markdown,
    *,
    width: int = 80,
    theme: Theme | None = None,
) -> list[Segment]:
    console = _make_console(width=width, theme=theme)
    return list(console.render(markdown, console.options))


def _find_segments(segments: list[Segment], needle: str) -> list[Segment]:
    return [segment for segment in segments if needle in segment.text]


def test_orphan_closing_kbd_renders_without_index_error() -> None:
    """Orphan </kbd> tokens must not underflow StyleStack with IndexError."""
    segments = _render_segments(Markdown("foo </kbd> bar"))
    rendered_text = "".join(segment.text for segment in segments)
    assert "foo" in rendered_text
    assert "bar" in rendered_text

    foo_segments = _find_segments(segments, "foo")
    bar_segments = _find_segments(segments, "bar")
    assert foo_segments
    assert bar_segments
    assert all(
        segment.style is None or segment.style == Style()
        for segment in foo_segments + bar_segments
    )

    styled_segments = _render_segments(Markdown("foo </kbd> bar", style="italic green"))
    styled_bar = _find_segments(styled_segments, "bar")
    assert styled_bar
    assert all(
        segment.style == Style(italic=True, color="green") for segment in styled_bar
    )


def test_repeated_orphan_closing_kbd_renders_without_index_error() -> None:
    """Multiple consecutive orphan </kbd> tags must render cleanly without leaking text or styles."""
    segments = _render_segments(Markdown("</kbd></kbd>"))
    rendered_text = "".join(segment.text for segment in segments)
    assert "</kbd>" not in rendered_text

    followed_segments = _render_segments(Markdown("</kbd></kbd>\n\n后续正文"))
    assert "</kbd>" not in "".join(segment.text for segment in followed_segments)
    followed_para = _find_segments(followed_segments, "后续正文")
    assert followed_para
    assert all(
        segment.style is None or segment.style == Style() for segment in followed_para
    )

    styled_segments = _render_segments(
        Markdown("前 </kbd></kbd> 后", style="italic green")
    )
    assert "</kbd>" not in "".join(segment.text for segment in styled_segments)
    before = _find_segments(styled_segments, "前")
    after = _find_segments(styled_segments, "后")
    assert before and after
    assert all(
        segment.style == Style(italic=True, color="green") for segment in before + after
    )


def test_orphan_closing_kbd_inside_bold_preserves_bold_style() -> None:
    """Orphan </kbd> inside **...**, *...*, or ~~...~~ must not pop or strip enclosing inline styles."""
    theme = Theme({"markdown.paragraph": "italic cyan"})
    segments = _render_segments(Markdown("**foo </kbd> bar**\n\n下一段"), theme=theme)
    assert "</kbd>" not in "".join(segment.text for segment in segments)

    foo_segments = _find_segments(segments, "foo")
    bar_segments = _find_segments(segments, "bar")
    next_segments = _find_segments(segments, "下一段")
    assert foo_segments and bar_segments and next_segments
    assert all(
        segment.style is not None and segment.style.bold is True
        for segment in foo_segments + bar_segments
    )
    assert all(
        segment.style == Style(italic=True, color="cyan") for segment in next_segments
    )

    italic_segments = _render_segments(Markdown("*foo </kbd> bar*"))
    italic_bar = _find_segments(italic_segments, "bar")
    assert italic_bar
    assert all(
        segment.style is not None and segment.style.italic is True
        for segment in italic_bar
    )

    strike_segments = _render_segments(Markdown("~~foo </kbd> bar~~"))
    strike_bar = _find_segments(strike_segments, "bar")
    assert strike_bar
    assert all(
        segment.style is not None and segment.style.strike is True
        for segment in strike_bar
    )


def test_extra_closing_kbd_after_matched_pair_preserves_enclosing_style() -> None:
    """An extra </kbd> right after a matched <kbd>...</kbd> must be ignored."""
    theme = Theme({"markdown.kbd": "yellow on blue"})
    segments = _render_segments(
        Markdown("**<kbd>Ctrl</kbd></kbd> 后文**"),
        theme=theme,
    )

    ctrl_segments = _find_segments(segments, "Ctrl")
    after_segments = _find_segments(segments, "后文")
    assert ctrl_segments
    assert after_segments
    assert all(
        segment.style is not None
        and segment.style.bold is True
        and segment.style.color == Color.parse("yellow")
        and segment.style.bgcolor == Color.parse("blue")
        for segment in ctrl_segments
    )
    assert all(
        segment.style is not None
        and segment.style.bold is True
        and segment.style.color is None
        and segment.style.bgcolor is None
        for segment in after_segments
    )


def test_kbd_with_attribute_followed_by_closing_kbd_does_not_crash() -> None:
    """Unmatched </kbd> after an ignored <kbd ...> attribute tag must not crash or strip styles."""
    segments = _render_segments(Markdown('<kbd class="key">Ctrl</kbd> bar'))
    rendered_text = "".join(segment.text for segment in segments)
    assert "</kbd>" not in rendered_text
    ctrl_segments = _find_segments(segments, "Ctrl")
    bar_segments = _find_segments(segments, "bar")
    assert ctrl_segments and bar_segments
    assert all(
        segment.style is None or segment.style == Style()
        for segment in ctrl_segments + bar_segments
    )

    bold_segments = _render_segments(Markdown('**<kbd class="key">Ctrl</kbd> bar**'))
    bold_bar = _find_segments(bold_segments, "bar")
    assert bold_bar
    assert all(
        segment.style is not None and segment.style.bold is True for segment in bold_bar
    )


@pytest.mark.parametrize("hyperlinks", [True, False])
def test_orphan_closing_kbd_inside_link_preserves_link_rendering(
    hyperlinks: bool,
) -> None:
    """Orphan </kbd> inside a Markdown link must not crash or break link styles."""
    segments = _render_segments(
        Markdown("[foo </kbd> bar](https://example.com)", hyperlinks=hyperlinks)
    )
    rendered_text = "".join(segment.text for segment in segments)
    assert "</kbd>" not in rendered_text
    assert "foo" in rendered_text
    assert "bar" in rendered_text
    if hyperlinks:
        bar_segments = _find_segments(segments, "bar")
        assert bar_segments
        assert all(
            segment.style is not None and segment.style.link == "https://example.com"
            for segment in bar_segments
        )
    else:
        bar_segments = _find_segments(segments, "bar")
        url_segments = _find_segments(segments, "https://example.com")
        assert bar_segments and url_segments
        assert all(
            segment.style is not None
            and segment.style.color == Color.parse("bright_blue")
            for segment in bar_segments
        )
        assert all(
            segment.style is not None
            and segment.style.color == Color.parse("blue")
            and segment.style.underline is True
            for segment in url_segments
        )


def test_unclosed_kbd_in_heading_does_not_leak_to_next_paragraph() -> None:
    """Unclosed <kbd> in a CJK heading must not leak h1 or kbd style to the next paragraph."""
    segments = _render_segments(Markdown("# <kbd>中文标题\n\n下一段正文"))

    heading_segments = _find_segments(segments, "中文标题")
    paragraph_segments = _find_segments(segments, "下一段正文")
    assert heading_segments
    assert paragraph_segments

    assert all(
        segment.style is not None
        and segment.style.bold is True
        and segment.style.underline is True
        and segment.style.color == Color.parse("bright_yellow")
        for segment in heading_segments
    )
    assert all(
        segment.style is None or segment.style == Style()
        for segment in paragraph_segments
    )


def test_nested_unclosed_kbd_does_not_leak_to_next_paragraph() -> None:
    """Multiple nested unclosed <kbd><kbd> tags must all unwind at paragraph end."""
    segments = _render_segments(Markdown("<kbd><kbd>Ctrl\n\n下一段"))

    ctrl_segments = _find_segments(segments, "Ctrl")
    next_segments = _find_segments(segments, "下一段")
    assert ctrl_segments
    assert next_segments

    assert all(
        segment.style is not None
        and segment.style.bold is True
        and segment.style.color == Color.parse("bright_yellow")
        for segment in ctrl_segments
    )
    assert all(
        segment.style is None or segment.style == Style() for segment in next_segments
    )


def test_unclosed_kbd_with_themed_paragraph_does_not_leak_to_next_heading() -> None:
    """Unclosed <kbd> in a styled paragraph must not leak paragraph style into the next heading."""
    theme = Theme(
        {
            "markdown.paragraph": "italic cyan",
            "markdown.kbd": "bold red",
        }
    )
    segments = _render_segments(Markdown("<kbd>Ctrl\n\n# 下一标题"), theme=theme)

    ctrl_segments = _find_segments(segments, "Ctrl")
    heading_segments = _find_segments(segments, "下一标题")
    assert ctrl_segments
    assert heading_segments

    assert all(
        segment.style is not None
        and segment.style.bold is True
        and segment.style.italic is True
        and segment.style.color == Color.parse("red")
        for segment in ctrl_segments
    )
    assert all(
        segment.style is not None
        and segment.style.bold is True
        and segment.style.underline is True
        and not segment.style.italic
        and segment.style.color is None
        for segment in heading_segments
    )


def test_unclosed_kbd_in_table_cells_does_not_leak_across_cells_or_blocks() -> None:
    """Unclosed <kbd> inside table header/body cells must not leak to sibling cells, rows, or text."""
    theme = Theme({"markdown.kbd": "bold red on black"})
    markup = (
        "| <kbd>表头甲 | 表头乙 |\n"
        "|---|---|\n"
        "| <kbd>Ctrl | 普通内容 |\n\n"
        "表格后正文\n"
    )
    segments = _render_segments(Markdown(markup), theme=theme)

    header_kbd = _find_segments(segments, "表头甲")
    header_plain = _find_segments(segments, "表头乙")
    cell_kbd = _find_segments(segments, "Ctrl")
    cell_plain = _find_segments(segments, "普通内容")
    after_table = _find_segments(segments, "表格后正文")

    assert header_kbd and header_plain
    assert cell_kbd and cell_plain
    assert after_table

    assert all(
        segment.style is not None and segment.style.bgcolor == Color.parse("black")
        for segment in header_kbd
    )
    assert all(
        segment.style == Style(color="cyan", bold=False) for segment in header_plain
    )
    assert all(
        segment.style is not None
        and segment.style.color == Color.parse("red")
        and segment.style.bgcolor == Color.parse("black")
        for segment in cell_kbd
    )
    assert all(
        segment.style is None or segment.style == Style() for segment in cell_plain
    )
    assert all(
        segment.style is None or segment.style == Style() for segment in after_table
    )

    trailing_cell_markup = (
        "| 表头一 | <kbd>表头二 |\n"
        "|---|---|\n"
        "| 第一格 | <kbd>第二格 |\n"
        "| 第三格 | 第四格 |\n"
    )
    trailing_segments = _render_segments(Markdown(trailing_cell_markup), theme=theme)
    first_body = _find_segments(trailing_segments, "第一格")
    third_body = _find_segments(trailing_segments, "第三格")
    fourth_body = _find_segments(trailing_segments, "第四格")
    assert first_body and third_body and fourth_body
    assert all(
        segment.style is None or segment.style == Style()
        for segment in first_body + third_body + fourth_body
    )


def test_unclosed_kbd_in_blockquote_and_list_does_not_leak() -> None:
    """Unclosed <kbd> inside blockquotes, lists, and pre-fence paragraphs unwinds cleanly."""
    theme = Theme({"markdown.kbd": "bold red"})
    markup = (
        "> <kbd>引用一\n>\n> 引用二\n\n"
        "- <kbd>条目一\n  - 子条目\n- 条目二\n\n"
        "1. <kbd>有序一\n2. 有序二\n\n"
        "<kbd>代码块前\n```python\nx = 1\n```\n最终正文"
    )
    segments = _render_segments(Markdown(markup), theme=theme)

    quote_one = _find_segments(segments, "引用一")
    quote_two = _find_segments(segments, "引用二")
    item_one = _find_segments(segments, "条目一")
    sub_item = _find_segments(segments, "子条目")
    item_two = _find_segments(segments, "条目二")
    ordered_two = _find_segments(segments, "有序二")
    final_para = _find_segments(segments, "最终正文")
    assert (
        quote_one
        and quote_two
        and item_one
        and sub_item
        and item_two
        and ordered_two
        and final_para
    )

    assert all(
        segment.style is not None
        and segment.style.color == Color.parse("red")
        and segment.style.bold is True
        for segment in quote_one + item_one
    )
    assert all(
        segment.style is not None
        and segment.style.color == Color.parse("magenta")
        and not segment.style.bold
        for segment in quote_two
    )
    assert all(
        segment.style is None or segment.style == Style()
        for segment in sub_item + item_two + ordered_two + final_para
    )


def test_misnested_inline_and_unclosed_kbd_does_not_crash_or_leak() -> None:
    """Misnested inline + unclosed <kbd> must not leak enclosing block styles to subsequent blocks."""
    theme = Theme(
        {
            "markdown.paragraph": "italic cyan",
            "markdown.kbd": "red",
        }
    )

    para_to_heading = _render_segments(
        Markdown("**<kbd>加粗** 后续\n\n# 下一标题"), theme=theme
    )
    next_heading = _find_segments(para_to_heading, "下一标题")
    assert next_heading
    assert all(
        segment.style is not None
        and segment.style.bold is True
        and segment.style.underline is True
        and not segment.style.italic
        and segment.style.color is None
        for segment in next_heading
    )

    heading_to_para = _render_segments(
        Markdown("# **<kbd>加粗** 后续\n\n下一段"), theme=theme
    )
    next_para = _find_segments(heading_to_para, "下一段")
    assert next_para
    assert all(
        segment.style == Style(italic=True, color="cyan") for segment in next_para
    )

    for hyperlinks in (True, False):
        link_to_heading = _render_segments(
            Markdown(
                "[<kbd>链接](https://example.com) 后续\n\n# 下一标题",
                hyperlinks=hyperlinks,
            ),
            theme=theme,
        )
        link_next_heading = _find_segments(link_to_heading, "下一标题")
        assert link_next_heading
        assert all(
            segment.style is not None
            and segment.style.bold is True
            and segment.style.underline is True
            and not segment.style.italic
            and segment.style.color is None
            and segment.style.link is None
            for segment in link_next_heading
        )

    cross_para_close = _render_segments(
        Markdown("<kbd>首段\n\n</kbd>\n\n# 下一标题"), theme=theme
    )
    cross_heading = _find_segments(cross_para_close, "下一标题")
    assert cross_heading
    assert all(
        segment.style is not None
        and segment.style.bold is True
        and segment.style.underline is True
        and not segment.style.italic
        and segment.style.color is None
        for segment in cross_heading
    )


def test_valid_kbd_span_applies_style_only_inside_kbd() -> None:
    """Valid <kbd>Ctrl</kbd> applies markdown.kbd only to the enclosed key text."""
    theme = Theme({"markdown.kbd": "yellow on blue"})
    segments = _render_segments(Markdown("Press <kbd>Ctrl</kbd> now"), theme=theme)

    before_segments = _find_segments(segments, "Press")
    ctrl_segments = _find_segments(segments, "Ctrl")
    after_segments = _find_segments(segments, "now")
    assert before_segments and ctrl_segments and after_segments

    assert all(
        segment.style is None or segment.style == Style() for segment in before_segments
    )
    assert all(
        segment.style == Style(color="yellow", bgcolor="blue")
        for segment in ctrl_segments
    )
    assert all(
        segment.style is None or segment.style == Style() for segment in after_segments
    )


def test_valid_kbd_with_nested_strong_preserves_kbd_across_full_span() -> None:
    """<kbd>**Ctrl** + C</kbd> keeps markdown.kbd active after strong_close."""
    theme = Theme({"markdown.kbd": "yellow on blue"})
    segments = _render_segments(Markdown("<kbd>**Ctrl** + C</kbd> 后文"), theme=theme)

    ctrl_segments = _find_segments(segments, "Ctrl")
    plus_c_segments = _find_segments(segments, "+ C")
    after_segments = _find_segments(segments, "后文")
    assert ctrl_segments and plus_c_segments and after_segments

    assert all(
        segment.style == Style(color="yellow", bgcolor="blue", bold=True)
        for segment in ctrl_segments
    )
    assert all(
        segment.style == Style(color="yellow", bgcolor="blue")
        for segment in plus_c_segments
    )
    assert all(
        segment.style is None or segment.style == Style() for segment in after_segments
    )


@pytest.mark.parametrize("hyperlinks", [True, False])
def test_valid_kbd_with_nested_link_preserves_kbd_across_full_span(
    hyperlinks: bool,
) -> None:
    """<kbd>[link](url) + C</kbd> keeps markdown.kbd active after link_close."""
    theme = Theme({"markdown.kbd": "yellow on blue"})
    segments = _render_segments(
        Markdown(
            "<kbd>[链接](https://example.com) + C</kbd> 后文", hyperlinks=hyperlinks
        ),
        theme=theme,
    )

    plus_c_segments = _find_segments(segments, "+ C")
    after_segments = _find_segments(segments, "后文")
    assert plus_c_segments and after_segments

    assert all(
        segment.style == Style(color="yellow", bgcolor="blue")
        for segment in plus_c_segments
    )
    assert all(
        segment.style is None or segment.style == Style() for segment in after_segments
    )


def test_valid_nested_kbd_and_partially_closed_nested_kbd() -> None:
    """Nested <kbd> tracks integer depth (not a bool) and unwinds remaining depth at block exit."""
    theme = Theme(
        {
            "markdown.kbd": "yellow on blue",
            "markdown.paragraph": "italic cyan",
        }
    )
    segments = _render_segments(
        Markdown("<kbd>Ctrl + <kbd>Shift</kbd> + P</kbd> 后文"), theme=theme
    )
    ctrl_segments = _find_segments(segments, "Ctrl +")
    shift_segments = _find_segments(segments, "Shift")
    plus_p_segments = _find_segments(segments, "+ P")
    after_segments = _find_segments(segments, "后文")
    assert ctrl_segments and shift_segments and plus_p_segments and after_segments

    expected_kbd = Style(color="yellow", bgcolor="blue", italic=True)
    assert all(
        segment.style == expected_kbd
        for segment in ctrl_segments + shift_segments + plus_p_segments
    )
    assert all(
        segment.style == Style(color="cyan", italic=True) for segment in after_segments
    )

    partial = _render_segments(
        Markdown("<kbd><kbd><kbd>Ctrl</kbd>\n\n# 下一标题"), theme=theme
    )
    heading_segments = _find_segments(partial, "下一标题")
    assert heading_segments
    assert all(
        segment.style is not None
        and segment.style.bold is True
        and segment.style.underline is True
        and not segment.style.italic
        and segment.style.color is None
        and segment.style.bgcolor is None
        for segment in heading_segments
    )


def test_valid_kbd_with_nested_em_and_strike_preserves_kbd_across_full_span() -> None:
    """<kbd>*Ctrl* + ~~Alt~~ + Del</kbd> keeps markdown.kbd active after em_close and s_close."""
    theme = Theme({"markdown.kbd": "yellow on blue"})
    segments = _render_segments(
        Markdown("<kbd>*Ctrl* + ~~Alt~~ + Del</kbd> 后文"), theme=theme
    )

    ctrl_segments = _find_segments(segments, "Ctrl")
    alt_segments = _find_segments(segments, "Alt")
    del_segments = _find_segments(segments, "+ Del")
    after_segments = _find_segments(segments, "后文")
    assert ctrl_segments and alt_segments and del_segments and after_segments

    assert all(
        segment.style == Style(color="yellow", bgcolor="blue", italic=True)
        for segment in ctrl_segments
    )
    assert all(
        segment.style == Style(color="yellow", bgcolor="blue", strike=True)
        for segment in alt_segments
    )
    assert all(
        segment.style == Style(color="yellow", bgcolor="blue")
        for segment in del_segments
    )
    assert all(
        segment.style is None or segment.style == Style() for segment in after_segments
    )


def test_valid_kbd_with_inline_image_preserves_kbd_across_self_closing_image() -> None:
    """<kbd>press ![icon](x.png) now</kbd> preserves kbd across image and still unwinds if unclosed."""
    theme = Theme(
        {
            "markdown.kbd": "yellow on blue",
            "markdown.paragraph": "italic cyan",
        }
    )
    segments = _render_segments(
        Markdown("<kbd>press ![icon](x.png) now</kbd> after"), theme=theme
    )

    icon_segments = _find_segments(segments, "icon")
    press_segments = _find_segments(segments, "press")
    now_segments = _find_segments(segments, "now")
    after_segments = _find_segments(segments, "after")
    assert icon_segments and press_segments and now_segments and after_segments

    assert all(
        segment.style
        == Style(color="yellow", bgcolor="blue", italic=True, link="x.png")
        for segment in icon_segments
    )
    assert all(
        segment.style == Style(color="yellow", bgcolor="blue", italic=True)
        for segment in press_segments + now_segments
    )
    assert all(
        segment.style == Style(color="cyan", italic=True) for segment in after_segments
    )

    unclosed_with_img = _render_segments(
        Markdown("<kbd>press ![icon](x.png) now\n\n# 下一标题"), theme=theme
    )
    unclosed_now = _find_segments(unclosed_with_img, "now")
    next_heading = _find_segments(unclosed_with_img, "下一标题")
    assert unclosed_now and next_heading
    assert all(
        segment.style == Style(color="yellow", bgcolor="blue", italic=True)
        for segment in unclosed_now
    )
    assert all(
        segment.style is not None
        and segment.style.bold is True
        and segment.style.underline is True
        and not segment.style.italic
        and segment.style.color is None
        and segment.style.bgcolor is None
        for segment in next_heading
    )


def test_valid_kbd_with_inline_code_and_rerender_consistency() -> None:
    """<kbd> with inline code (plain or lexer-highlighted) keeps kbd intact and rerenders identically."""
    theme = Theme({"markdown.kbd": "yellow on blue"})
    markdown = Markdown("<kbd>按 `Esc` 退出</kbd> 后文")

    first = _render_segments(markdown, theme=theme)
    second = _render_segments(markdown, theme=theme)
    assert first == second

    prefix_segments = _find_segments(first, "按")
    suffix_segments = _find_segments(first, "退出")
    after_segments = _find_segments(first, "后文")
    assert prefix_segments and suffix_segments and after_segments

    assert all(
        segment.style == Style(color="yellow", bgcolor="blue")
        for segment in prefix_segments + suffix_segments
    )
    assert all(
        segment.style is None or segment.style == Style() for segment in after_segments
    )

    lexed = _render_segments(
        Markdown("<kbd>按 `x = 1` 退出</kbd> 后文", inline_code_lexer="python"),
        theme=theme,
    )
    lexed_suffix = _find_segments(lexed, "退出")
    lexed_after = _find_segments(lexed, "后文")
    assert lexed_suffix and lexed_after
    assert all(
        segment.style == Style(color="yellow", bgcolor="blue")
        for segment in lexed_suffix
    )
    assert all(
        segment.style is None or segment.style == Style() for segment in lexed_after
    )


def test_unclosed_kbd_narrow_cjk_wrapping_does_not_leak() -> None:
    """Narrow-width wrapping of wide CJK text in an unclosed <kbd> heading must not leak styles."""
    theme = Theme({"markdown.kbd": "yellow on blue"})
    segments = _render_segments(
        Markdown("# <kbd>快捷键标题甲乙丙丁\n\n后续普通段落一二三四"),
        width=16,
        theme=theme,
    )
    heading_chars = [
        segment
        for segment in segments
        if any(ch in segment.text for ch in "快捷键标题甲乙丙丁")
    ]
    body_chars = [
        segment
        for segment in segments
        if any(ch in segment.text for ch in "后续普通段落一二三四")
    ]
    assert len(heading_chars) >= 2
    assert body_chars
    assert "\n" in "".join(segment.text for segment in body_chars)
    assert all(
        segment.style is not None
        and segment.style.bold is True
        and segment.style.underline is True
        and segment.style.color == Color.parse("yellow")
        and segment.style.bgcolor == Color.parse("blue")
        for segment in heading_chars
    )
    assert all(
        segment.style is None or segment.style == Style() for segment in body_chars
    )


@pytest.mark.parametrize(
    "markup,hyperlinks",
    [
        ("foo </kbd> bar", True),
        ("</kbd></kbd>", True),
        ("**foo </kbd> bar**", True),
        ("# <kbd>中文标题\n\n下一段正文", True),
        ("<kbd><kbd>Ctrl\n\n下一段", True),
        ("<kbd>Ctrl\n\n# 下一标题", True),
        ("| <kbd>A | <kbd>B |\n|---|---|\n| <kbd>C | D |", True),
        ("> <kbd>一\n>\n> 二\n\n- <kbd>三\n  - 四", True),
        ("**<kbd>加粗** 后续\n\n# 下一标题", True),
        ("<kbd>**加粗</kbd> 后续**\n\n# 下一标题", True),
        ("[<kbd>链接](https://example.com) 后续\n\n# 下一标题", True),
        ("[<kbd>链接](https://example.com) 后续\n\n# 下一标题", False),
        ("<kbd>press ![icon](x.png) now</kbd> after", True),
        ("<kbd>press ![icon](x.png) now\n\nnext", True),
        ("<kbd>Ctrl + <kbd>Shift</kbd> + P</kbd> after", True),
    ],
)
def test_markdown_context_style_stack_invariant(
    monkeypatch: pytest.MonkeyPatch,
    markup: str,
    hyperlinks: bool,
) -> None:
    """MarkdownContext.style_stack must never underflow and must end balanced at depth 1."""
    created_contexts: list[MarkdownContext] = []

    class TrackedMarkdownContext(MarkdownContext):
        def __init__(
            self,
            console: Console,
            options: ConsoleOptions,
            style: Style,
            inline_code_lexer: str | None = None,
            inline_code_theme: str = "monokai",
        ) -> None:
            super().__init__(
                console,
                options,
                style,
                inline_code_lexer=inline_code_lexer,
                inline_code_theme=inline_code_theme,
            )
            created_contexts.append(self)

        def leave_style(self) -> Style:
            assert len(self.style_stack._stack) > 1
            return super().leave_style()

    monkeypatch.setattr("rich.markdown.MarkdownContext", TrackedMarkdownContext)
    theme = Theme(
        {
            "markdown.paragraph": "italic cyan",
            "markdown.kbd": "bold red on black",
        }
    )
    _render_segments(
        Markdown(markup, hyperlinks=hyperlinks, style="green"),
        theme=theme,
    )
    assert len(created_contexts) == 1
    ctx = created_contexts[0]
    assert len(ctx.stack) == 0
    assert len(ctx.style_stack._stack) == 1
    assert ctx.style_stack.current == Style(color="green")


def _render_plain(renderable: RenderableType, *, width: int = 80) -> str:
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=width,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    console.print(renderable)
    return buffer.getvalue()


def _measure_markdown(markdown: Markdown, *, width: int = 80) -> Measurement:
    console = _make_console(width=width)
    return Measurement.get(console, console.options, markdown)


def test_markdown_table_wide_cjk_emoji_wraps_without_ellipsis() -> None:
    """CJK, mixed CJK+English, full-width punctuation, and emoji Markdown tables soft-wrap without truncation."""
    cells = (
        "编号",
        "服务名称",
        "状态",
        "详细说明（含全角标点与组合表情）",
        "1️⃣",
        "订单中心服务名称超长测试",
        "❤‍🔥异常状态",
        (
            "用户下单后自动扣减库存，涉及👨‍👩‍👧‍👦家庭共享账户并发锁竞争，"
            "状态正常，已切换至华东主备节点，请核查！"
        ),
        "2️⃣",
        "支付网关",
        "✅ 正常",
        "支持中英API混排与跨境结算回调，均已完成幂等校验。",
    )
    markup = (
        f"| {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |\n"
        "|---|---|---|---|\n"
        f"| {cells[4]} | {cells[5]} | {cells[6]} | {cells[7]} |\n"
        f"| {cells[8]} | {cells[9]} | {cells[10]} | {cells[11]} |\n"
    )
    expected_chars = Counter(ch for cell in cells for ch in cell if not ch.isspace())

    for width in (80, 50, 40):
        rendered = _render_plain(Markdown(markup), width=width)
        assert "…" not in rendered

        non_empty_lines = [line for line in rendered.splitlines() if line]
        assert len(non_empty_lines) >= 8
        assert {cell_len(line) for line in non_empty_lines} == {width}

        rendered_chars = Counter(
            ch for ch in rendered if not ch.isspace() and ch != "─"
        )
        assert rendered_chars == expected_chars

        # Multi-codepoint emoji clusters must remain intact on a single line (never split mid-grapheme).
        for emoji_cluster in ("1️⃣", "2️⃣", "❤‍🔥", "👨‍👩‍👧‍👦", "✅"):
            assert emoji_cluster in rendered

    # At width=80 only the description column wraps, so every cell token stays contiguous.
    compact_80 = "".join(
        ch
        for ch in _render_plain(Markdown(markup), width=80)
        if not ch.isspace() and ch != "─"
    )
    for cell in cells:
        assert "".join(cell.split()) in compact_80

    # Narrow Panel(Markdown(...)) wrapping must also preserve every CJK/emoji character.
    panel_cells = (
        "服务",
        "详情",
        "华东节点",
        "状态正常，已切换至华东主备节点，请核查！",
        "支付网关",
        "支持中英mixed混排、API调用与🚀状态同步，无丢字。",
    )
    panel_markup = (
        f"| {panel_cells[0]} | {panel_cells[1]} |\n"
        "|---|---|\n"
        f"| {panel_cells[2]} | {panel_cells[3]} |\n"
        f"| {panel_cells[4]} | {panel_cells[5]} |\n"
    )
    panel_rendered = _render_plain(Panel(Markdown(panel_markup)), width=40)
    assert "…" not in panel_rendered
    panel_lines = panel_rendered.splitlines()
    assert {cell_len(line) for line in panel_lines} == {40}
    panel_compact = "".join(
        ch for ch in panel_rendered if not ch.isspace() and ch not in "╭╮╰╯│─"
    )
    assert Counter(panel_compact) == Counter(
        ch for cell in panel_cells for ch in cell if not ch.isspace()
    )
    for cell in panel_cells:
        assert "".join(cell.split()) in panel_compact


def test_markdown_table_ascii_unbreakable_tokens_preserve_ellipsis_parity() -> None:
    """Pure-ASCII unbreakable URL/identifier tokens in Markdown tables preserve upstream ellipsis overflow."""
    url_markdown = Markdown(
        "| Service | Endpoint |\n"
        "|---|---|\n"
        "| api | https://api.example.com/v1/deployments/status |"
    )
    url_rendered = _render_plain(url_markdown, width=40)
    expected_url = (
        "\n"
        "                                        \n"
        " Service  Endpoint                      \n"
        " ────────────────────────────────────── \n"
        " api      https://api.example.com/v1/d… \n"
        "                                        \n"
    )
    assert url_rendered == expected_url

    ident_markdown = Markdown(
        "| Key | Identifier |\n"
        "|---|---|\n"
        "| k1 | order_center_payment_gateway_idempotency_check_v2 |"
    )
    ident_rendered = _render_plain(ident_markdown, width=36)
    expected_ident = (
        "\n"
        "                                    \n"
        " Key  Identifier                    \n"
        " ────────────────────────────────── \n"
        " k1   order_center_payment_gateway… \n"
        "                                    \n"
    )
    assert ident_rendered == expected_ident

    justified_markdown = Markdown(
        "| Left | Center | Right |\n"
        "|:---|:---:|---:|\n"
        "| a | https://api.example.com/v1/deployments/status | 100 |"
    )
    justified_rendered = _render_plain(justified_markdown, width=40)
    expected_justified = (
        "\n"
        "                                        \n"
        " Left           Center            Right \n"
        " ────────────────────────────────────── \n"
        " a     https://api.example.com/…    100 \n"
        "                                        \n"
    )
    assert justified_rendered == expected_justified

    # When CJK prose and an unbreakable ASCII URL share a cell, CJK wraps intact while the URL truncates.
    mixed_markdown = Markdown(
        "| 服务 | 详情 |\n"
        "|---|---|\n"
        "| api | 状态正常，详情见 https://api.example.com/v1/deployments/status 请核查！ |"
    )
    mixed_rendered = _render_plain(mixed_markdown, width=40)
    mixed_lines = [line for line in mixed_rendered.splitlines() if line]
    assert {cell_len(line) for line in mixed_lines} == {40}
    assert "状态正常，详情见" in mixed_rendered
    assert "请核查！" in mixed_rendered
    assert "https://api.example.com/v1/depl…" in mixed_rendered


@pytest.mark.parametrize(
    "markup,expected_measure,expected_substrings",
    [
        ("状态：**正常** ✅", Measurement(10, 13), ("状态：正常 ✅",)),
        (
            "# 🚀 发布说明\n\n- 订单中心：正常 ✅\n- 告警服务：❤‍🔥",
            Measurement(17, 20),
            ("🚀 发布说明", " • 订单中心：正常 ✅", " • 告警服务：❤‍🔥"),
        ),
        ("> 中文引用", Measurement(12, 12), ("▌ 中文引用",)),
        ("> > 嵌套引用", Measurement(16, 16), ("▌ ▌ 嵌套引用",)),
        ("```python\nx = '中文'\n```", Measurement(0, 12), ("x = '中文'",)),
        (
            "| 列1 | 列2 |\n|---|---|\n| 1️⃣ | 正常 |",
            Measurement(11, 11),
            ("列1", "列2", "1️⃣", "正常"),
        ),
        ("", Measurement(0, 0), ()),
        (
            "状态：正常\n\n---\n\nOK",
            Measurement(10, 10),
            ("状态：正常", "----------", "OK"),
        ),
        ("1. 第一项\n2. 第二项", Measurement(9, 9), (" 1 第一项", " 2 第二项")),
        ("press ![icon](x.png) now", Measurement(5, 18), ("press 🌆 icon  now",)),
        ("hello\n\n<!-- comment -->", Measurement(5, 5), ("hello",)),
    ],
)
def test_panel_fit_markdown_fits_tightly_without_80_col_bloat(
    markup: str,
    expected_measure: Measurement,
    expected_substrings: tuple[str, ...],
) -> None:
    """Panel.fit(Markdown(...)) must size tightly to measured Markdown width with zero unexpected wrapping."""
    markdown = Markdown(markup)
    measurement = _measure_markdown(markdown, width=80)
    assert measurement == expected_measure

    rendered = _render_plain(Panel.fit(markdown), width=80)
    lines = rendered.splitlines()
    assert len(lines) >= 2
    expected_outer_width = expected_measure.maximum + 4
    assert expected_outer_width < 80
    assert {cell_len(line) for line in lines} == {expected_outer_width}

    for substring in expected_substrings:
        assert any(
            substring in line for line in lines
        ), f"Expected {substring!r} intact on a single line, got:\n{rendered}"


def test_panel_fit_markdown_ordered_list_two_digit_prefix_and_hyperlinks() -> None:
    """Ordered lists with >=9 items and hyperlinks=False measure accurately without wrapping."""
    items = "\n".join(f"{index}. 条目{index}" for index in range(1, 11))
    ordered_md = Markdown(items)
    # last_number = 1 + 10 = 11 -> prefix width = len("11") + 2 = 4; max item "条目10" = 6 cells.
    ordered_measure = _measure_markdown(ordered_md, width=80)
    assert ordered_measure == Measurement(10, 10)
    ordered_rendered = _render_plain(Panel.fit(ordered_md), width=80)
    ordered_lines = ordered_rendered.splitlines()
    assert {cell_len(line) for line in ordered_lines} == {14}
    assert any(" 10 条目10" in line for line in ordered_lines)

    link_true = Markdown("点击 [文档](https://example.com)", hyperlinks=True)
    link_false = Markdown("点击 [文档](https://example.com)", hyperlinks=False)
    assert _measure_markdown(link_true, width=80) == Measurement(4, 9)
    assert _measure_markdown(link_false, width=80) == Measurement(21, 31)
    assert {
        cell_len(line)
        for line in _render_plain(Panel.fit(link_true), width=80).splitlines()
    } == {13}
    assert {
        cell_len(line)
        for line in _render_plain(Panel.fit(link_false), width=80).splitlines()
    } == {35}


def test_table_with_markdown_cell_does_not_crush_sibling_chinese_column() -> None:
    """A compact Markdown cell inside a Table must not bloat and crush a sibling 50-cell CJK column."""
    description = "用户下单后自动扣减库存并生成支付流水记录，状态正常"
    assert cell_len(description) == 50

    table = Table()
    table.add_column("服务")
    table.add_column("状态")
    table.add_column("说明")
    table.add_row("订单中心", Markdown("**正常** ✅"), description)

    rendered = _render_plain(table, width=80)
    lines = rendered.splitlines()
    assert "…" not in rendered
    # Widths: 4 borders + (8+2) + (7+2) + (50+2) = 75 <= 80.
    assert {cell_len(line) for line in lines} == {75}
    # The full 50-cell description stays intact on a single data row line.
    assert any(
        description in line and "订单中心" in line and "正常 ✅" in line
        for line in lines
    )


@pytest.mark.parametrize("width", [1, 2, 4, 8, 12, 20, 80])
@pytest.mark.parametrize(
    "markup",
    [
        "状态：**正常** ✅",
        "# 🚀 发布说明\n\n- 订单中心：正常 ✅\n- 告警服务：❤‍🔥",
        "> 中文引用",
        "```python\nx = '中文'\n```",
        "| 列1 | 列2 |\n|---|---|\n| 1️⃣ | 正常 |",
        "1. 第一项\n2. 第二项",
        "---",
        "press ![icon](x.png) now",
        "",
    ],
)
def test_markdown_measure_narrow_widths_and_idempotency(
    width: int, markup: str
) -> None:
    """Markdown.__rich_measure__ is bounded, idempotent, and matches Panel.fit outer width."""
    markdown = Markdown(markup)
    console = _make_console(width=width)

    first = Measurement.get(console, console.options, markdown)
    second = Measurement.get(console, console.options, markdown)
    assert first == second
    assert 0 <= first.minimum <= first.maximum <= width

    # Direct rendering and Panel.fit rendering must succeed without crashing at any width.
    direct_first = _render_plain(markdown, width=width)
    direct_second = _render_plain(markdown, width=width)
    assert direct_first == direct_second

    panel_rendered = _render_plain(Panel.fit(markdown), width=width)
    panel_lines = panel_rendered.splitlines()
    assert len(panel_lines) >= 2

    if width >= 4 and first.maximum + 4 <= width:
        expected_outer = first.maximum + 4
        assert {cell_len(line) for line in panel_lines} == {expected_outer}


def test_markdown_direct_print_and_default_panel_expand_unchanged() -> None:
    """Default Panel(Markdown(...)) (expand=True) and direct console.print still span full width."""
    markdown = Markdown("状态：**正常** ✅")
    expanded_panel = _render_plain(Panel(markdown), width=80).splitlines()
    assert {cell_len(line) for line in expanded_panel} == {80}

    direct = _render_plain(markdown, width=80).splitlines()
    assert {cell_len(line) for line in direct} == {80}


def test_markdown_inline_image_stays_inside_table_cell_and_measures() -> None:
    """Inline images in Markdown table cells must render inside the cell and contribute to width."""
    markup = (
        "| 服务 | 状态 |\n|---|---|\n| 订单中心 | ![正常](https://example.com/ok.svg) |"
    )
    markdown = Markdown(markup)
    rendered = _render_plain(markdown, width=40)
    non_empty_lines = [line for line in rendered.splitlines() if line.strip()]

    # Badge must NOT escape above the table header; it must appear on the data row with 订单中心.
    assert "服务" in non_empty_lines[0] and "状态" in non_empty_lines[0]
    assert "🌆" not in non_empty_lines[0]
    assert any(
        "订单中心" in line and "🌆 正常 " in line for line in non_empty_lines
    ), rendered

    all_non_empty = [line for line in rendered.splitlines() if line]
    assert {cell_len(line) for line in all_non_empty} == {20}

    # Measurement must include the badge cell width ("🌆 正常 " = 8 cells, not just "状态" = 4).
    # Columns: 1 + 8 + 2 + 8 + 1 = 20 cells (vs 16 if the badge escaped out of the cell).
    measurement = _measure_markdown(markdown, width=80)
    assert measurement.maximum == 20
    panel_lines = _render_plain(Panel.fit(markdown), width=80).splitlines()
    assert {cell_len(line) for line in panel_lines} == {24}

    # Hyperlink metadata must remain attached to the image alt text inside the cell.
    segments = _render_segments(markdown, width=40)
    alt_segments = _find_segments(segments, "正常")
    assert alt_segments
    assert all(
        segment.style is not None and segment.style.link == "https://example.com/ok.svg"
        for segment in alt_segments
    )

    # Empty alt text must fall back to the URL filename inside the table cell.
    empty_alt_md = Markdown(
        "| 服务 | 状态 |\n|---|---|\n| 订单中心 | ![](https://example.com/ok.svg) |"
    )
    empty_alt_rendered = _render_plain(empty_alt_md, width=40)
    empty_alt_lines = [line for line in empty_alt_rendered.splitlines() if line.strip()]
    assert "🌆" not in empty_alt_lines[0]
    assert any(
        "订单中心" in line and "🌆 ok.svg " in line for line in empty_alt_lines
    ), empty_alt_rendered


def test_markdown_inline_image_stays_inside_bullet_and_ordered_lists() -> None:
    """Inline images inside bullet and ordered list items must stay on their owning item."""
    bullet_rendered = _render_plain(
        Markdown("- 订单服务\n- 支付网关 ![正常](ok.svg)\n- 告警服务"), width=40
    )
    bullet_lines = [line for line in bullet_rendered.splitlines() if line]
    assert len(bullet_lines) == 3
    assert bullet_lines[0].startswith(" • 订单服务")
    assert "🌆" not in bullet_lines[0]
    assert bullet_lines[1].startswith(" • 支付网关 🌆 正常 ")
    assert bullet_lines[2].startswith(" • 告警服务")

    ordered_rendered = _render_plain(
        Markdown("1. 订单服务\n2. 支付网关 ![正常](ok.svg)\n3. 告警服务"), width=40
    )
    ordered_lines = [line for line in ordered_rendered.splitlines() if line]
    assert len(ordered_lines) == 3
    assert ordered_lines[0].startswith(" 1 订单服务")
    assert "🌆" not in ordered_lines[0]
    assert ordered_lines[1].startswith(" 2 支付网关 🌆 正常 ")
    assert ordered_lines[2].startswith(" 3 告警服务")


def test_markdown_inline_image_stays_inside_blockquote() -> None:
    """Inline images inside a blockquote paragraph must stay inside the quote bar on that paragraph."""
    rendered = _render_plain(
        Markdown("> 第一段\n>\n> 第二段 ![正常](ok.svg)"), width=40
    )
    lines = [line for line in rendered.splitlines() if line]
    assert len(lines) == 2
    assert all(line.startswith("▌ ") for line in lines)
    assert "第一段" in lines[0] and "🌆" not in lines[0]
    assert lines[1].startswith("▌ 第二段 🌆 正常 ")


def test_markdown_inline_image_narrow_cjk_paragraph_preserves_order_and_all_chars() -> (
    None
):
    """Narrow wrapping of CJK text + inline image must preserve order and never drop characters."""
    markup = "点击 ![图标](a.png) 查看中文说明并自动换行"
    expected_compact = "点击🌆图标查看中文说明并自动换行"

    direct = _render_plain(Markdown(markup), width=20)
    direct_lines = direct.splitlines()
    assert {cell_len(line) for line in direct_lines} == {20}
    direct_compact = "".join(ch for ch in direct if not ch.isspace())
    assert direct_compact == expected_compact
    assert "说明并自" in direct_compact

    panel_rendered = _render_plain(Panel(Markdown(markup), width=24), width=24)
    panel_lines = panel_rendered.splitlines()
    assert {cell_len(line) for line in panel_lines} == {24}
    panel_compact = "".join(
        ch for ch in panel_rendered if not ch.isspace() and ch not in "╭╮╰╯│─"
    )
    assert panel_compact == expected_compact
    assert "说明并自" in panel_compact


def test_markdown_inline_image_stays_inside_h1_heading() -> None:
    """Inline images in H1 headings must stay inside the heading without losing characters."""
    markup = "# 中文标题 ![徽章](badge.svg)"
    rendered_20 = _render_plain(Markdown(markup), width=20)
    lines_20 = rendered_20.splitlines()
    assert len(lines_20) == 1
    assert cell_len(lines_20[0]) == 20
    assert "中文标题 🌆 徽章 " in lines_20[0]

    rendered_12 = _render_plain(Markdown(markup), width=12)
    lines_12 = rendered_12.splitlines()
    assert {cell_len(line) for line in lines_12} == {12}
    compact_12 = "".join(ch for ch in rendered_12 if not ch.isspace())
    assert compact_12 == "中文标题🌆徽章"


@pytest.mark.parametrize("hyperlinks", [True, False])
def test_markdown_linked_image_badge_in_paragraph_and_table(hyperlinks: bool) -> None:
    """Linked image badges must remain inline with link target preserved in both hyperlink modes."""
    para_markup = "构建：[![构建通过](ok.svg)](https://ci.example.com) 完成"
    para_md = Markdown(para_markup, hyperlinks=hyperlinks)
    para_rendered = _render_plain(para_md, width=80)
    para_lines = para_rendered.splitlines()
    assert len(para_lines) == 1
    assert "构建：🌆 构建通过 " in para_lines[0]
    assert "完成" in para_lines[0]
    if hyperlinks:
        segments = _render_segments(para_md, width=80)
        badge_segments = _find_segments(segments, "构建通过")
        assert badge_segments
        assert all(
            segment.style is not None and segment.style.link == "https://ci.example.com"
            for segment in badge_segments
        )
    else:
        assert "(https://ci.example.com)" in para_lines[0]
        assert para_lines[0].index("构建：") < para_lines[0].index("🌆 构建通过")
        assert para_lines[0].index("🌆 构建通过") < para_lines[0].index(
            "(https://ci.example.com)"
        )
        assert para_lines[0].index("(https://ci.example.com)") < para_lines[0].index(
            "完成"
        )

    table_markup = (
        "| 项目 | CI |\n"
        "|---|---|\n"
        "| rich | [![构建通过](ok.svg)](https://ci.example.com) |"
    )
    table_md = Markdown(table_markup, hyperlinks=hyperlinks)
    table_rendered = _render_plain(table_md, width=80)
    table_lines = [line for line in table_rendered.splitlines() if line.strip()]
    assert "项目" in table_lines[0] and "🌆" not in table_lines[0]
    if hyperlinks:
        assert any(
            "rich" in line and "🌆 构建通过 " in line for line in table_lines
        ), table_rendered
        table_segments = _render_segments(table_md, width=80)
        table_badge = _find_segments(table_segments, "构建通过")
        assert table_badge
        assert all(
            segment.style is not None and segment.style.link == "https://ci.example.com"
            for segment in table_badge
        )
    else:
        assert any(
            "rich" in line
            and "🌆 构建通过 " in line
            and "(https://ci.example.com)" in line
            for line in table_lines
        ), table_rendered


def test_markdown_custom_image_item_subclass_not_absorbed() -> None:
    """Custom ImageItem subclasses overriding __rich_console__ must still be yielded directly."""
    render_calls: list[str] = []

    class CustomImageItem(ImageItem):
        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            render_calls.append(self.destination)
            yield Text(f"[GFX:{self.destination}]", end="")

    class CustomMarkdown(Markdown):
        elements = {**Markdown.elements, "image": CustomImageItem}

    para_rendered = _render_plain(
        CustomMarkdown("before ![alt](pic.png) after"), width=40
    )
    assert "[GFX:pic.png]" in para_rendered
    assert "🌆" not in para_rendered
    assert render_calls == ["pic.png"]

    table_rendered = _render_plain(
        CustomMarkdown("| A |\n|---|\n| ![alt](cell.png) |"), width=40
    )
    assert "[GFX:cell.png]" in table_rendered
    assert "🌆" not in table_rendered
    assert render_calls == ["pic.png", "cell.png"]


def test_markdown_absorbed_new_line_false_children_preserve_preceding_blank_line() -> (
    None
):
    """Absorbed HorizontalRule and ImageItem children must not clobber blank lines before their block."""
    quote_rendered = _render_plain(
        Markdown("前置段落\n\n> 引用内容\n>\n> ---"), width=40
    )
    quote_lines = quote_rendered.splitlines()
    assert quote_lines[0].strip() == "前置段落"
    assert quote_lines[1] == ""
    assert quote_lines[2].startswith("▌ 引用内容")

    list_rendered = _render_plain(Markdown("前置段落\n\n- 条目说明\n\n  ---"), width=40)
    list_lines = list_rendered.splitlines()
    assert list_lines[0].strip() == "前置段落"
    assert list_lines[1] == ""
    assert list_lines[2].startswith(" • 条目说明")

    image_rendered = _render_plain(
        Markdown("前置段落\n\n![状态](ok.svg)\n\n后置段落"), width=40
    )
    image_lines = image_rendered.splitlines()
    assert image_lines[0].strip() == "前置段落"
    assert image_lines[1] == ""
    assert image_lines[2].strip() == "🌆 状态"
    assert image_lines[3] == ""
    assert image_lines[4].strip() == "后置段落"

    # Top-level HorizontalRule must still keep single blank lines before and after.
    hr_rendered = _render_plain(Markdown("前置段落\n\n---\n\n后置段落"), width=40)
    hr_lines = hr_rendered.splitlines()
    assert hr_lines[0].strip() == "前置段落"
    assert hr_lines[1] == ""
    assert set(hr_lines[2]) == {"-"}
    assert hr_lines[3] == ""
    assert hr_lines[4].strip() == "后置段落"


_OSC8_OPEN_RE = re.compile(r"\x1b\]8;id=([^;]+);([^\x1b]+)\x1b\\")


def _render_ansi(
    markdown: Markdown,
    *,
    width: int = 80,
    theme: Theme | None = None,
) -> str:
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=width,
        color_system="truecolor",
        legacy_windows=False,
        theme=theme,
        _environ={},
    )
    console.print(markdown)
    return buffer.getvalue()


def _link_ids_for_url(segments: list[Segment], url: str) -> set[str]:
    return {
        segment.style._link_id
        for segment in segments
        if segment.style is not None and segment.style.link == url
    }


def _osc8_ids_for_url(ansi: str, url: str) -> set[str]:
    return {link_id for link_id, target in _OSC8_OPEN_RE.findall(ansi) if target == url}


@pytest.mark.parametrize(
    "markup,inline_code_lexer,width,expected_tokens",
    [
        (
            "[点击这里\n查看文档](https://example.com)",
            None,
            80,
            ("点击这里", "查看文档"),
        ),
        (
            "[点击这里  \n查看文档](https://example.com)",
            None,
            80,
            ("点击这里", "查看文档"),
        ),
        (
            "[点击 **这里** 查看](https://example.com)",
            None,
            80,
            ("点击", "这里", "查看"),
        ),
        (
            "[点击 *斜体* 查看](https://example.com)",
            None,
            80,
            ("点击", "斜体", "查看"),
        ),
        (
            "[点击 ~~删除~~ 查看](https://example.com)",
            None,
            80,
            ("点击", "删除", "查看"),
        ),
        (
            "[查看 `config.yml` 文档](https://example.com)",
            None,
            80,
            ("查看", "config.yml", "文档"),
        ),
        (
            "[运行 `import this` 示例](https://example.com)",
            "python",
            80,
            ("运行", "import", "this", "示例"),
        ),
        (
            "[按 <kbd>Ctrl</kbd> 查看](https://example.com)",
            None,
            80,
            ("按", "Ctrl", "查看"),
        ),
        (
            "[点击这里 **加粗重点** 查看完整文档](https://example.com)",
            None,
            12,
            ("点击", "重点", "文档"),
        ),
    ],
)
def test_markdown_multi_token_links_share_single_osc8_link_id(
    markup: str,
    inline_code_lexer: str | None,
    width: int,
    expected_tokens: tuple[str, ...],
) -> None:
    """Multi-token Markdown hyperlinks must render with one unified OSC-8 _link_id."""
    url = "https://example.com"
    markdown = Markdown(markup, inline_code_lexer=inline_code_lexer)

    segments = _render_segments(markdown, width=width)
    for token in expected_tokens:
        token_segments = _find_segments(segments, token)
        assert token_segments, f"Missing token {token!r} in {segments!r}"
        assert all(
            segment.style is not None and segment.style.link == url
            for segment in token_segments
        )

    link_ids = _link_ids_for_url(segments, url)
    assert len(link_ids) == 1
    assert next(iter(link_ids)) != ""

    ansi = _render_ansi(markdown, width=width)
    osc8_ids = _osc8_ids_for_url(ansi, url)
    assert len(osc8_ids) == 1


def test_markdown_multi_token_link_preserves_inline_sgr_styles() -> None:
    """Unifying OSC-8 _link_id across a multi-token link must preserve bold/italic/strike/code SGR styles."""
    url = "https://example.com"
    markup = "[前 **粗** *斜* ~~删~~ `代码` 后](https://example.com)"
    segments = _render_segments(Markdown(markup), width=80)

    assert len(_link_ids_for_url(segments, url)) == 1

    bold_segs = _find_segments(segments, "粗")
    italic_segs = _find_segments(segments, "斜")
    strike_segs = _find_segments(segments, "删")
    code_segs = _find_segments(segments, "代码")
    plain_segs = _find_segments(segments, "前")
    assert bold_segs and italic_segs and strike_segs and code_segs and plain_segs

    assert all(
        seg.style is not None
        and seg.style.bold is True
        and seg.style.underline is True
        and seg.style.color == Color.parse("blue")
        for seg in bold_segs
    )
    assert all(
        seg.style is not None and seg.style.italic is True for seg in italic_segs
    )
    assert all(
        seg.style is not None and seg.style.strike is True for seg in strike_segs
    )
    assert all(
        seg.style is not None
        and seg.style.color == Color.parse("cyan")
        and seg.style.bgcolor == Color.parse("black")
        for seg in code_segs
    )
    assert all(
        seg.style is not None
        and not seg.style.bold
        and not seg.style.italic
        and not seg.style.strike
        and seg.style.underline is True
        and seg.style.color == Color.parse("blue")
        for seg in plain_segs
    )

    lexed = _render_segments(
        Markdown(
            "[运行 `import this` 示例](https://example.com)", inline_code_lexer="python"
        ),
        width=80,
    )
    assert len(_link_ids_for_url(lexed, url)) == 1
    import_segs = _find_segments(lexed, "import")
    this_segs = _find_segments(lexed, "this")
    assert import_segs and this_segs
    assert import_segs[0].style is not None and this_segs[0].style is not None
    assert import_segs[0].style.color != this_segs[0].style.color


def test_markdown_multi_token_links_in_blocks_tables_and_images_share_link_id() -> None:
    """Multi-token links in headings, blockquotes, lists, table headers/cells, and linked images share one _link_id."""
    markup = (
        "# [中文 **标题** 链接](https://example.com/h1)\n\n"
        "> [引用 **重点** 文档](https://example.com/quote)\n\n"
        "- [无序 **列表** 文档](https://example.com/ul)\n\n"
        "1. [有序 *列表* 文档](https://example.com/ol)\n\n"
        "| [表头 **链接**](https://example.com/th) | 说明 |\n"
        "|---|---|\n"
        "| [单元格 **重点** 文档](https://example.com/td) | 普通 |\n\n"
        "[构建 ![通过](ok.svg) 详情](https://example.com/img)\n"
    )
    markdown = Markdown(markup)
    urls = (
        "https://example.com/h1",
        "https://example.com/quote",
        "https://example.com/ul",
        "https://example.com/ol",
        "https://example.com/th",
        "https://example.com/td",
        "https://example.com/img",
    )

    for width in (80, 24):
        segments = _render_segments(markdown, width=width)
        ansi = _render_ansi(markdown, width=width)
        seen_ids: set[str] = set()
        for url in urls:
            seg_ids = _link_ids_for_url(segments, url)
            osc_ids = _osc8_ids_for_url(ansi, url)
            assert len(seg_ids) == 1, f"width={width} url={url} seg_ids={seg_ids}"
            assert len(osc_ids) == 1, f"width={width} url={url} osc_ids={osc_ids}"
            seen_ids.update(seg_ids)
        assert len(seen_ids) == len(urls)

    # Custom ImageItem subclass inside a link must still render without error.
    class CustomImageItem(ImageItem):
        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            yield Text(f"[IMG:{self.destination}]", end="")

    class CustomMarkdown(Markdown):
        elements = {**Markdown.elements, "image": CustomImageItem}

    custom_rendered = _render_plain(
        CustomMarkdown("[![alt](pic.png)](https://example.com/custom)"), width=40
    )
    assert "[IMG:pic.png]" in custom_rendered


def test_markdown_adjacent_same_url_links_and_edge_cases_keep_distinct_link_ids() -> (
    None
):
    """Distinct adjacent same-URL links keep distinct _link_ids; empty/no-hyperlink links stay safe."""
    url = "https://a.com"

    # Two single-token links to the same URL must keep 2 distinct _link_ids.
    single_segs = _render_segments(
        Markdown("[文档一](https://a.com) [文档二](https://a.com)"), width=80
    )
    assert len(_link_ids_for_url(single_segs, url)) == 2
    assert (
        len(
            _osc8_ids_for_url(
                _render_ansi(
                    Markdown("[文档一](https://a.com) [文档二](https://a.com)"),
                    width=80,
                ),
                url,
            )
        )
        == 2
    )

    # Two multi-token links to the same URL (separated by space or directly adjacent)
    # must each unify internally while staying distinct from each other.
    for sep in (" ", ""):
        markup = f"[文档 **一**](https://a.com){sep}[文档 **二**](https://a.com)"
        segs = _render_segments(Markdown(markup), width=80)
        one_ids = {
            seg.style._link_id
            for seg in _find_segments(segs, "一")
            if seg.style is not None and seg.style.link == url
        }
        two_ids = {
            seg.style._link_id
            for seg in _find_segments(segs, "二")
            if seg.style is not None and seg.style.link == url
        }
        assert len(one_ids) == 1
        assert len(two_ids) == 1
        assert one_ids != two_ids
        assert _link_ids_for_url(segs, url) == one_ids | two_ids

    # hyperlinks=False emits zero OSC-8 sequences and preserves (url) text.
    no_hl = Markdown("[点击 **这里** 查看](https://a.com)", hyperlinks=False)
    no_hl_ansi = _render_ansi(no_hl, width=80)
    assert "\x1b]8;" not in no_hl_ansi
    assert "(https://a.com)" in _render_plain(no_hl, width=80)

    # Empty href and empty link text must not crash or emit broken OSC-8 sequences.
    edge_ansi = _render_ansi(
        Markdown("[点击 **这里**]() 与 [](https://a.com) 结尾"), width=80
    )
    assert "\x1b]8;" not in edge_ansi
    edge_plain = _render_plain(
        Markdown("[点击 **这里**]() 与 [](https://a.com) 结尾"), width=80
    )
    assert "点击 这里" in edge_plain and "结尾" in edge_plain


def _make_encoded_console(
    encoding: str,
    *,
    width: int = 80,
) -> tuple[Console, io.BytesIO, io.TextIOWrapper]:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, newline="\n")
    console = Console(
        file=stream,
        width=width,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    return console, raw, stream


def _render_encoded(
    renderable: RenderableType,
    *,
    encoding: str,
    width: int = 80,
) -> str:
    console, raw, stream = _make_encoded_console(encoding, width=width)
    console.print(renderable)
    stream.flush()
    return raw.getvalue().decode(encoding)


@pytest.mark.parametrize("encoding", ["gbk", "cp936"])
def test_markdown_gbk_chinese_elements_render_without_unicode_encode_error(
    encoding: str,
) -> None:
    """Chinese Markdown elements must respect options.ascii_only on GBK/cp936 streams."""
    markup = (
        "# 中文主标题\n\n"
        "## 二级标题\n\n"
        "- 第一项\n"
        "  - 嵌套子项\n"
        "- 这是一段用于验证多行自动换行缩进对齐效果的中文无序列表条目\n\n"
        "1. 有序一\n"
        "2. 有序二\n\n"
        "> 中文引用段落\n"
        ">\n"
        "> > 嵌套中文引用\n\n"
        "---\n\n"
        "![中文图片](https://example.com/chart.png)\n\n"
        "![](https://example.com/ok.svg)\n\n"
        "![]()\n\n"
        "点击 ![图标](a.png) 查看详情\n\n"
        "| 服务 | 状态 |\n"
        "|---|---|\n"
        "| 订单中心 | ![正常](https://example.com/ok.svg) |\n"
        "| 支付网关 | ![](https://example.com/pay.svg) |\n\n"
        "```python\n"
        "msg = '你好'\n"
        "```\n"
    )
    rendered = _render_encoded(Markdown(markup), encoding=encoding, width=40)

    # Non-ASCII markdown chrome must never appear when options.ascii_only is True.
    assert "•" not in rendered
    assert "▌" not in rendered
    assert "🌆" not in rendered

    lines = rendered.splitlines()
    assert any("中文主标题" in line for line in lines)
    assert any("二级标题" in line for line in lines)
    assert any(line.startswith(" * 第一项") for line in lines)
    assert any(line.startswith("    * 嵌套子项") for line in lines)

    wrapped_idx = next(
        idx for idx, line in enumerate(lines) if line.startswith(" * 这是一段")
    )
    assert lines[wrapped_idx + 1].startswith("   ")
    assert not lines[wrapped_idx + 1].startswith(" * ")

    assert any(line.startswith("| 中文引用段落") for line in lines)
    assert any(line.startswith("| | 嵌套中文引用") for line in lines)
    assert any("[image] 中文图片" in line for line in lines)
    assert any("[image] ok.svg" in line for line in lines)
    assert any("点击 [image] 图标  查看详情" in line for line in lines)
    assert any("订单中心" in line and "[image] 正常" in line for line in lines)
    assert any("支付网关" in line and "[image] pay.svg" in line for line in lines)
    assert any("msg = '你好'" in line for line in lines)

    # Linked image in both hyperlink modes must also encode cleanly on GBK/cp936.
    for hyperlinks in (True, False):
        linked_rendered = _render_encoded(
            Markdown(
                "构建：[![构建通过](ok.svg)](https://ci.example.com) 完成",
                hyperlinks=hyperlinks,
            ),
            encoding=encoding,
            width=80,
        )
        assert "🌆" not in linked_rendered
        assert "构建：[image] 构建通过 " in linked_rendered
        assert "完成" in linked_rendered
        if not hyperlinks:
            assert "(https://ci.example.com)" in linked_rendered


@pytest.mark.parametrize("encoding", ["cp1252", "ascii"])
def test_markdown_cp1252_and_ascii_render_without_unicode_encode_error(
    encoding: str,
) -> None:
    """BlockQuote, ListItem bullets, and ImageItem must emit pure ASCII on cp1252 and ascii."""
    markup = (
        "# Heading\n\n"
        "- item one\n"
        "  - nested item\n"
        "- image item ![badge](ok.svg)\n\n"
        "1. first\n"
        "2. second\n\n"
        "> quoted line\n"
        ">\n"
        "> > nested quote ![pic](q.png)\n\n"
        "---\n\n"
        "![standalone](https://example.com/a.png)\n\n"
        "![](https://example.com/empty_alt.png)\n\n"
        "![]()\n\n"
        "inline ![icon](i.png) text\n\n"
        "| Name | Status |\n"
        "|---|---|\n"
        "| api | ![ok](https://example.com/ok.svg) |\n"
        "| web | ![](https://example.com/web.svg) |\n\n"
        "[![build](b.svg)](https://ci.example.com)\n"
    )
    rendered = _render_encoded(Markdown(markup), encoding=encoding, width=60)
    assert rendered.isascii()
    assert "•" not in rendered
    assert "▌" not in rendered
    assert "🌆" not in rendered

    lines = rendered.splitlines()
    assert any(line.startswith(" * item one") for line in lines)
    assert any(line.startswith("    * nested item") for line in lines)
    assert any(line.startswith(" * image item [image] badge ") for line in lines)
    assert any(line.startswith("| quoted line") for line in lines)
    assert any(line.startswith("| | nested quote [image] pic ") for line in lines)
    assert any("[image] standalone" in line for line in lines)
    assert any("[image] empty_alt.png" in line for line in lines)
    assert any("inline [image] icon  text" in line for line in lines)
    assert any("api" in line and "[image] ok" in line for line in lines)
    assert any("web" in line and "[image] web.svg" in line for line in lines)
    assert any("[image] build" in line for line in lines)

    # Standalone ImageItem rendered directly must also honor options.ascii_only.
    standalone_image = ImageItem("https://example.com/direct.png", hyperlinks=False)
    standalone_image.text = Text("direct")
    direct_out = _render_encoded(standalone_image, encoding=encoding, width=40)
    assert direct_out.isascii()
    assert "[image] direct " in direct_out


def test_markdown_ascii_only_measure_matches_render_and_panel_fit() -> None:
    """Markdown and ImageItem measurements must agree with ASCII fallback rendering."""
    # Inline image: "press [image] icon  now" -> 23 cells (min word "[image]" = 7 cells).
    inline_img_md = Markdown("press ![icon](x.png) now")
    ascii_console, _, _ = _make_encoded_console("ascii", width=80)
    assert ascii_console.options.ascii_only is True
    assert Measurement.get(
        ascii_console, ascii_console.options, inline_img_md
    ) == Measurement(7, 23)

    fitted_img = _render_encoded(Panel.fit(inline_img_md), encoding="ascii", width=80)
    fitted_img_lines = fitted_img.splitlines()
    assert {cell_len(line) for line in fitted_img_lines} == {27}
    assert any("press [image] icon  now" in line for line in fitted_img_lines)

    # BlockQuote and bullet list retain exact 2-cell and 3-cell prefix widths on GBK.
    gbk_console, _, _ = _make_encoded_console("gbk", width=80)
    assert gbk_console.options.ascii_only is True

    quote_md = Markdown("> 中文引用")
    assert Measurement.get(gbk_console, gbk_console.options, quote_md) == Measurement(
        12, 12
    )
    fitted_quote = _render_encoded(Panel.fit(quote_md), encoding="gbk", width=80)
    assert {cell_len(line) for line in fitted_quote.splitlines()} == {16}
    assert "| 中文引用" in fitted_quote

    bullet_md = Markdown("- 第一项\n- 第二项")
    assert Measurement.get(gbk_console, gbk_console.options, bullet_md) == Measurement(
        9, 9
    )
    fitted_bullet = _render_encoded(Panel.fit(bullet_md), encoding="gbk", width=80)
    assert {cell_len(line) for line in fitted_bullet.splitlines()} == {13}
    assert " * 第一项" in fitted_bullet and " * 第二项" in fitted_bullet

    # Table cell image on GBK: measurement must account for "[image] 正常 " (13 cells).
    table_md = Markdown(
        "| 服务 | 状态 |\n|---|---|\n| 订单中心 | ![正常](https://example.com/ok.svg) |"
    )
    table_measure = Measurement.get(gbk_console, gbk_console.options, table_md)
    table_rendered = _render_encoded(table_md, encoding="gbk", width=80)
    table_non_empty = [line for line in table_rendered.splitlines() if line]
    assert {cell_len(line) for line in table_non_empty} == {table_measure.maximum}
    assert any(
        "订单中心" in line and "[image] 正常 " in line for line in table_non_empty
    )

    fitted_table = _render_encoded(Panel.fit(table_md), encoding="gbk", width=80)
    assert {cell_len(line) for line in fitted_table.splitlines()} == {
        table_measure.maximum + 4
    }

    # Chinese alt text, empty alt text, and empty image must agree between measure and render.
    for img_markup, expected_measure in (
        ("![中文图片](https://example.com/chart.png)", Measurement(8, 17)),
        ("![](https://example.com/ok.svg)", Measurement(7, 15)),
        ("![]()", Measurement(7, 9)),
    ):
        img_md = Markdown(img_markup)
        assert (
            Measurement.get(gbk_console, gbk_console.options, img_md)
            == expected_measure
        )
        fitted = _render_encoded(Panel.fit(img_md), encoding="gbk", width=80)
        assert {cell_len(line) for line in fitted.splitlines()} == {
            expected_measure.maximum + 4
        }

    # Heading image, table header image, and cross-encoding reuse on one Markdown instance.
    reusable_md = Markdown(
        "# ![图标](h.png) 中文\n\n> 引用\n\n- 条目\n\n| ![头图](t.svg) |\n|---|\n| 内容 |\n"
    )
    utf8_first = _render_encoded(reusable_md, encoding="utf-8", width=60)
    gbk_second = _render_encoded(reusable_md, encoding="gbk", width=60)
    utf8_third = _render_encoded(reusable_md, encoding="utf-8", width=60)
    assert utf8_first == utf8_third
    assert "🌆 图标" in utf8_first and "🌆 头图" in utf8_first
    assert "[image] 图标" in gbk_second and "[image] 头图" in gbk_second
    assert "•" not in gbk_second and "▌" not in gbk_second and "🌆" not in gbk_second

    # Direct ImageItem.__rich_measure__ must agree with ImageItem.__rich_console__.
    direct_img = ImageItem("https://example.com/pic.png", hyperlinks=True)
    direct_img.text = Text("pic")
    assert Measurement.get(ascii_console, ascii_console.options, direct_img) == (
        Measurement(7, 12)
    )
    utf8_console, _, _ = _make_encoded_console("utf-8", width=80)
    assert Measurement.get(utf8_console, utf8_console.options, direct_img) == (
        Measurement(3, 7)
    )
    # Default _build_text() with no arguments remains backwards-compatible (UTF-8 prefix).
    assert direct_img._build_text().plain == "🌆 pic "
    ascii_text = direct_img._build_text(ascii_only=True)
    assert ascii_text.plain == "[image] pic "
    assert ascii_text.get_style_at_offset(ascii_console, 0).link is None
    assert (
        ascii_text.get_style_at_offset(ascii_console, 8).link
        == "https://example.com/pic.png"
    )

    # Fallback chrome keeps markdown.block_quote and markdown.item.bullet styles.
    styled_stream = io.TextIOWrapper(io.BytesIO(), encoding="gbk", newline="\n")
    styled_console = Console(
        file=styled_stream,
        width=40,
        color_system="truecolor",
        legacy_windows=False,
        theme=Theme(
            {
                "markdown.block_quote": "cyan",
                "markdown.item.bullet": "bold yellow",
            }
        ),
        _environ={},
    )
    quote_segs = list(styled_console.render(Markdown("> 引用"), styled_console.options))
    assert any(
        seg.text == "| " and seg.style == Style(color="cyan") for seg in quote_segs
    )
    bullet_segs = list(
        styled_console.render(Markdown("- 条目"), styled_console.options)
    )
    assert any(
        seg.text == " * " and seg.style == Style(bold=True, color="yellow")
        for seg in bullet_segs
    )


class _CP65001StringIO(io.StringIO):
    """Cross-platform StringIO advertising encoding='cp65001' for non-Windows runners."""

    @property
    def encoding(self) -> str:
        return "cp65001"

    @encoding.setter
    def encoding(self, value: str) -> None:
        del value


@pytest.mark.parametrize("encoding", ["utf-8", "cp65001"])
def test_markdown_utf8_preserves_unicode_glyphs_unchanged(encoding: str) -> None:
    """UTF-8 and cp65001 streams (options.ascii_only=False) must keep Unicode glyphs intact."""
    markup = (
        "- 列表项\n\n"
        "> 引用段落\n\n"
        "![图片](https://example.com/a.png)\n\n"
        "| 列 |\n|---|\n| ![徽章](ok.svg) |\n"
    )
    if encoding == "cp65001" and sys.platform != "win32":
        buf = _CP65001StringIO()
        console = Console(
            file=buf,
            width=40,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        assert console.options.ascii_only is False
        console.print(Markdown(markup))
        rendered = buf.getvalue()
    else:
        rendered = _render_encoded(Markdown(markup), encoding=encoding, width=40)
    assert " • 列表项" in rendered
    assert "▌ 引用段落" in rendered
    assert "🌆 图片" in rendered
    assert "🌆 徽章" in rendered
    assert "[image]" not in rendered

    if encoding == "cp65001":
        # Exercise the cross-platform stream wrapper on Windows as well.
        portable_buf = _CP65001StringIO()
        portable_console = Console(
            file=portable_buf,
            width=40,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        assert portable_console.options.ascii_only is False
        portable_console.print(Markdown(markup))
        assert portable_buf.getvalue() == rendered
