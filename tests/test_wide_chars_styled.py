"""Regression tests for Styled OSC-8 linked styles keeping newlines unstyled."""

from __future__ import annotations

import io
import itertools
import re

import pytest

from rich import box
from rich.console import Console, ConsoleOptions, RenderableType, RenderResult
from rich.panel import Panel
from rich.segment import ControlType, Segment
from rich.style import Style, StyleType
from rich.styled import Styled
from rich.text import Text
from rich.tree import Tree

_OSC8_RE = re.compile(
    r"\x1b\]8;id=([^;]+);([^\x1b]+)\x1b\\(.*?)\x1b\]8;;\x1b\\",
    re.DOTALL,
)
_HTML_A_RE = re.compile(r"<a\b[^>]*>(.*?)</a>", re.DOTALL)


def _make_local_square_box() -> box.Box:
    """Construct an isolated square Box without referencing global box constants."""
    return box.Box(
        "┌─┬┐\n" "│ ││\n" "├─┼┤\n" "│ ││\n" "├─┼┤\n" "├─┼┤\n" "│ ││\n" "└─┴┘\n"
    )


def _make_console(
    *,
    width: int = 40,
    height: int = 25,
    style: StyleType | None = None,
    soft_wrap: bool = False,
    no_color: bool = False,
    markup: bool = False,
) -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=width,
        height=height,
        style=style,
        soft_wrap=soft_wrap,
        record=True,
        no_color=no_color,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=markup,
        highlight=False,
        _environ={},
    )
    return console, buf


def _raw_segments(
    renderable: RenderableType,
    console: Console,
    options: ConsoleOptions | None = None,
) -> list[Segment]:
    return list(console.render(renderable, options or console.options))


class _RawSegmentsRenderable:
    """Custom renderable yielding pre-built segments verbatim (including embedded newlines)."""

    def __init__(self, segments: list[Segment]) -> None:
        self._segments = segments

    def __rich_console__(
        self, _console: Console, _options: ConsoleOptions
    ) -> RenderResult:
        yield from self._segments


@pytest.mark.parametrize(
    ("crop", "soft_wrap"),
    [
        (False, False),
        (False, True),
        (True, False),
    ],
)
@pytest.mark.parametrize("inline_styles", [True, False])
def test_styled_linked_multiline_osc8_and_html_keep_newlines_unstyled(
    crop: bool,
    soft_wrap: bool,
    inline_styles: bool,
) -> None:
    """Styled('第一行\\n第二行', 'link ...') keeps newlines outside OSC-8 and HTML <a> tags."""
    styled = Styled("第一行\n第二行", "link https://example.com")
    console, buf = _make_console(width=20)
    console.print(styled, crop=crop, soft_wrap=soft_wrap)

    raw = buf.getvalue()
    links = _OSC8_RE.findall(raw)
    assert len(links) == 2
    assert all(url == "https://example.com" for _, url, _ in links)
    assert all("\n" not in payload for _, _, payload in links)
    assert [payload for _, _, payload in links] == ["第一行", "第二行"]
    ids = {lid for lid, _, _ in links}
    assert len(ids) == 1 and next(iter(ids)) != ""

    html = console.export_html(inline_styles=inline_styles)
    anchors = _HTML_A_RE.findall(html)
    assert anchors == ["第一行", "第二行"]
    assert all("\n" not in anchor for anchor in anchors)


def test_styled_direct_console_render_splits_standalone_and_embedded_newlines() -> None:
    """Direct console.render(Styled(...)) splits embedded and standalone newlines as unstyled."""
    console, _ = _make_console(width=40)
    embedded = _RawSegmentsRenderable(
        [
            Segment("第一行\n第二行"),
            Segment("\n"),
            Segment("第三行"),
        ]
    )
    segments = _raw_segments(Styled(embedded, "link https://example.com"), console)

    assert [seg.text for seg in segments] == ["第一行", "\n", "第二行", "\n", "第三行"]
    text_segs = [seg for seg in segments if seg.text != "\n"]
    nl_segs = [seg for seg in segments if seg.text == "\n"]

    assert nl_segs == [Segment("\n", None), Segment("\n", None)]
    assert all(seg.style is not None for seg in text_segs)
    assert all(
        seg.style is not None and seg.style._link == "https://example.com"
        for seg in text_segs
    )
    ids = {seg.style._link_id for seg in text_segs if seg.style is not None}
    assert len(ids) == 1 and next(iter(ids)) != ""

    # Direct console.render on Styled(Text(...)) with no_wrap/ignore keeps embedded \n unstyled
    no_wrap_opts = console.options.update(no_wrap=True, overflow="ignore")
    text_render = _raw_segments(
        Styled(Text("第一行\n第二行"), "link https://example.com"),
        console,
        no_wrap_opts,
    )
    for seg in text_render:
        if "\n" in seg.text:
            assert seg == Segment("\n", None)
        else:
            assert seg.style is not None
            assert seg.style._link == "https://example.com"
    text_ids = {
        seg.style._link_id
        for seg in text_render
        if seg.text != "\n" and seg.style is not None
    }
    assert len(text_ids) == 1 and next(iter(text_ids)) != ""


@pytest.mark.parametrize("inline_styles", [True, False])
def test_console_style_link_soft_wrap_single_and_multi_renderables(
    inline_styles: bool,
) -> None:
    """Console(style='link ...', soft_wrap=True) leaves newlines unstyled in OSC-8 and HTML."""
    console, buf = _make_console(
        width=40,
        style="link https://example.com",
        soft_wrap=True,
    )
    console.print("中文第一行\n第二行 👨‍👩‍👧‍👦")

    raw = buf.getvalue()
    links = _OSC8_RE.findall(raw)
    assert len(links) == 2
    assert all(url == "https://example.com" for _, url, _ in links)
    assert all("\n" not in payload for _, _, payload in links)
    assert [payload for _, _, payload in links] == ["中文第一行", "第二行 👨‍👩‍👧‍👦"]
    ids = {lid for lid, _, _ in links}
    assert len(ids) == 1 and next(iter(ids)) != ""

    html = console.export_html(inline_styles=inline_styles)
    anchors = _HTML_A_RE.findall(html)
    assert anchors == ["中文第一行", "第二行 👨‍👩‍👧‍👦"]
    assert all("\n" not in anchor for anchor in anchors)

    # Multi-renderable path (Console._collect_renderables wraps each renderable in Styled)
    local_box = _make_local_square_box()
    multi_console, multi_buf = _make_console(
        width=40,
        style="link https://example.com",
        soft_wrap=True,
    )
    multi_console.print(
        "第一行\n第二行",
        Panel.fit("框内一\n框内二", box=local_box),
    )
    multi_raw = multi_buf.getvalue()
    multi_links = _OSC8_RE.findall(multi_raw)
    assert len(multi_links) >= 4
    assert all(url == "https://example.com" for _, url, _ in multi_links)
    assert all("\n" not in payload for _, _, payload in multi_links)

    multi_html = multi_console.export_html(inline_styles=inline_styles)
    multi_anchors = _HTML_A_RE.findall(multi_html)
    assert len(multi_anchors) >= 4
    assert all("\n" not in anchor for anchor in multi_anchors)


def test_styled_linked_newline_edge_cases_and_streaming() -> None:
    """Trailing, consecutive, leading, empty-line, no-newline Text, and streaming stay exact."""
    console, _ = _make_console(width=40)

    # Trailing newline & consecutive empty line
    trailing_and_empty = _RawSegmentsRenderable([Segment("甲\n\n乙\n")])
    segs = _raw_segments(
        Styled(trailing_and_empty, "link https://example.com"), console
    )
    assert [seg.text for seg in segs] == ["甲", "\n", "\n", "乙", "\n"]
    assert [seg for seg in segs if seg.text == "\n"] == [
        Segment("\n", None),
        Segment("\n", None),
        Segment("\n", None),
    ]
    text_ids = {
        seg.style._link_id for seg in segs if seg.text != "\n" and seg.style is not None
    }
    assert len(text_ids) == 1 and next(iter(text_ids)) != ""

    # Leading newline
    leading = _RawSegmentsRenderable([Segment("\n第一行")])
    lead_segs = _raw_segments(Styled(leading, "link https://example.com"), console)
    assert [seg.text for seg in lead_segs] == ["\n", "第一行"]
    assert lead_segs[0] == Segment("\n", None)
    assert lead_segs[1].style is not None
    assert lead_segs[1].style._link == "https://example.com"

    # Only newlines
    only_nl = _RawSegmentsRenderable([Segment("\n\n")])
    assert _raw_segments(Styled(only_nl, "link https://example.com"), console) == [
        Segment("\n", None),
        Segment("\n", None),
    ]

    # Empty renderable
    assert (
        _raw_segments(
            Styled(_RawSegmentsRenderable([]), "link https://example.com"), console
        )
        == []
    )

    # Text(..., end="") emits no spurious newline
    no_nl_segs = _raw_segments(
        Styled(Text("无换行", end=""), "link https://example.com"), console
    )
    assert len(no_nl_segs) == 1
    assert no_nl_segs[0].text == "无换行"
    assert no_nl_segs[0].style is not None
    assert no_nl_segs[0].style._link == "https://example.com"
    assert no_nl_segs[0].style._link_id != ""

    # Streaming generator does not materialize unbounded renderables
    class _InfiniteLines:
        def __rich_console__(
            self, _console: Console, _options: ConsoleOptions
        ) -> RenderResult:
            for index in itertools.count():
                yield Segment(f"line-{index}\n")

    stream = console.render(
        Styled(_InfiniteLines(), "link https://example.com"), console.options
    )
    first_four = list(itertools.islice(stream, 4))
    assert [seg.text for seg in first_four] == ["line-0", "\n", "line-1", "\n"]
    assert first_four[1] == Segment("\n", None)
    assert first_four[3] == Segment("\n", None)
    assert first_four[0].style is not None and first_four[2].style is not None
    assert first_four[0].style._link_id == first_four[2].style._link_id


def test_styled_linked_preserves_inner_winning_links_distinct_and_same_url() -> None:
    """Inner links retain their winning _link_id across single-line and multi-line content."""
    # 1. Distinct URL, single-line and multi-line (soft_wrap and wrapped)
    distinct_single = Styled(
        Text.from_markup("外[link=https://inner.example]内[/link]尾", end=""),
        "link https://outer.example",
    )
    console, buf = _make_console(width=40)
    console.print(distinct_single, soft_wrap=True)
    single_links = _OSC8_RE.findall(buf.getvalue())
    outer_single_ids = {
        lid for lid, url, _ in single_links if url == "https://outer.example"
    }
    inner_single_ids = {
        lid for lid, url, _ in single_links if url == "https://inner.example"
    }
    assert len(outer_single_ids) == 1 and len(inner_single_ids) == 1
    assert outer_single_ids != inner_single_ids
    assert all("\n" not in payload for _, _, payload in single_links)

    distinct_multi = Styled(
        Text.from_markup("外一\n[link=https://inner.example]内一\n内二[/link]\n外二"),
        "link https://outer.example",
    )
    for width, crop, soft_wrap in ((40, False, True), (6, True, False)):
        c, b = _make_console(width=width)
        c.print(distinct_multi, crop=crop, soft_wrap=soft_wrap)
        links = _OSC8_RE.findall(b.getvalue())
        assert all("\n" not in payload for _, _, payload in links)
        outer_ids = {lid for lid, url, _ in links if url == "https://outer.example"}
        inner_ids = {lid for lid, url, _ in links if url == "https://inner.example"}
        assert len(outer_ids) == 1 and len(inner_ids) == 1
        assert outer_ids != inner_ids
        anchors = _HTML_A_RE.findall(c.export_html(inline_styles=True))
        assert all("\n" not in anchor for anchor in anchors)

    # 2. Identical URL, single-line and multi-line with inline bold
    same_url = "https://example.com"
    same_single = Styled(
        Text.from_markup(f"外[link={same_url}]内[bold]粗[/bold][/link]尾", end=""),
        f"link {same_url}",
    )
    c_same, _ = _make_console(width=40)
    single_segs = _raw_segments(same_single, c_same)
    inner_segs = [seg for seg in single_segs if seg.text in ("内", "粗")]
    outer_segs = [seg for seg in single_segs if seg.text in ("外", "尾")]
    assert len(inner_segs) == 2 and len(outer_segs) == 2
    inner_ids_same = {seg.style._link_id for seg in inner_segs if seg.style is not None}
    outer_ids_same = {seg.style._link_id for seg in outer_segs if seg.style is not None}
    assert len(inner_ids_same) == 1 and len(outer_ids_same) == 1
    assert inner_ids_same != outer_ids_same

    same_multi = Styled(
        Text.from_markup(
            f"外一\n[link={same_url}]内一\n内[bold]粗[/bold][/link]\n外二"
        ),
        f"link {same_url}",
    )
    no_wrap_opts = c_same.options.update(no_wrap=True, overflow="ignore")
    multi_segs = _raw_segments(same_multi, c_same, no_wrap_opts)
    for seg in multi_segs:
        if "\n" in seg.text:
            assert seg == Segment("\n", None)
    inner_multi = [seg for seg in multi_segs if seg.text in ("内一", "内", "粗")]
    outer_multi = [seg for seg in multi_segs if seg.text in ("外一", "外二")]
    assert len(inner_multi) == 3 and len(outer_multi) == 2
    inner_multi_ids = {
        seg.style._link_id for seg in inner_multi if seg.style is not None
    }
    outer_multi_ids = {
        seg.style._link_id for seg in outer_multi if seg.style is not None
    }
    assert len(inner_multi_ids) == 1 and len(outer_multi_ids) == 1
    assert inner_multi_ids != outer_multi_ids

    # 3. Nested Styled with identical URL keeps inner link unified and newlines unstyled
    nested = Styled(
        Styled("第一行\n第二行", f"link {same_url}"),
        f"link {same_url}",
    )
    c_nest, b_nest = _make_console(width=40)
    c_nest.print(nested, soft_wrap=True)
    nest_links = _OSC8_RE.findall(b_nest.getvalue())
    assert [payload for _, _, payload in nest_links] == ["第一行", "第二行"]
    assert all(url == same_url for _, url, _ in nest_links)
    assert len({lid for lid, _, _ in nest_links}) == 1


def test_styled_linked_reused_style_and_instance_fresh_ids_no_mutation() -> None:
    """Reusing Style(link=...) and Styled mints fresh _link_ids without mutating Style or _add cache."""
    shared = Style(link="https://example.com", bgcolor="blue")
    orig_id = shared._link_id
    bold = Style(bold=True)
    cached_before = shared._add(bold)
    orig_cached_id = cached_before._link_id

    styled_a = Styled(Text("第一行\n第二行", style=bold), shared)
    styled_b = Styled(Text("第一行\n第二行", style=bold), shared)

    ids_per_render: list[set[str]] = []
    for target in (styled_a, styled_a, styled_b):
        console, buf = _make_console(width=40)
        console.print(target, soft_wrap=True)
        links = _OSC8_RE.findall(buf.getvalue())
        assert len(links) == 2
        assert all("\n" not in payload for _, _, payload in links)
        render_ids = {lid for lid, _, _ in links}
        assert len(render_ids) == 1
        ids_per_render.append(render_ids)

    all_ids = ids_per_render[0] | ids_per_render[1] | ids_per_render[2]
    assert len(all_ids) == 3
    assert "" not in all_ids
    assert orig_id not in all_ids
    assert orig_cached_id not in all_ids
    assert shared._link_id == orig_id
    assert shared._add(bold)._link_id == orig_cached_id


def test_styled_linked_preserves_control_segments_including_newline_text() -> None:
    """Control segments (even with text='\\n') stay intact while non-control newlines stay unstyled."""
    console, _ = _make_console(width=40)
    cr_ctrl = Segment("\n", None, ((ControlType.CARRIAGE_RETURN,),))
    styled_cr_ctrl = Segment(
        "\n", Style(color="red"), ((ControlType.CARRIAGE_RETURN,),)
    )
    bell_ctrl = Segment("\x07", None, ((ControlType.BELL,),))

    renderable = _RawSegmentsRenderable(
        [
            Segment("甲\n乙"),
            cr_ctrl,
            Segment("\n"),
            styled_cr_ctrl,
            bell_ctrl,
            Segment("丙"),
        ]
    )
    segs = _raw_segments(Styled(renderable, "link https://example.com"), console)

    assert len(segs) == 8
    assert segs[0].text == "甲" and segs[0].control is None
    assert segs[1] == Segment("\n", None)
    assert segs[2].text == "乙" and segs[2].control is None
    assert segs[3] == cr_ctrl
    assert segs[4] == Segment("\n", None)
    assert segs[5] == cr_ctrl  # Segment.apply_style strips style from control segments
    assert segs[6] == bell_ctrl
    assert segs[7].text == "丙" and segs[7].control is None

    text_segs = [segs[0], segs[2], segs[7]]
    text_ids = {seg.style._link_id for seg in text_segs if seg.style is not None}
    assert len(text_ids) == 1 and next(iter(text_ids)) != ""
    assert all(
        seg.style is not None and seg.style._link == "https://example.com"
        for seg in text_segs
    )


def test_tree_with_linked_style_delegates_to_styled_cleanly() -> None:
    """Tree(..., style='link ...') keeps newlines unstyled and preserves wide CJK/emoji labels."""
    tree = Tree("🌳 根\n第二行", style="link https://example.com")
    tree.add("子项一\n续行 👨‍👩‍👧‍👦")
    tree.add("独立链接", style="link https://child.example")

    for crop, soft_wrap in ((True, False), (False, True)):
        console, buf = _make_console(width=40)
        console.print(tree, crop=crop, soft_wrap=soft_wrap)
        raw = buf.getvalue()
        links = _OSC8_RE.findall(raw)
        assert len(links) >= 5
        assert all("\n" not in payload for _, _, payload in links)

        child_ids = {lid for lid, url, _ in links if url == "https://child.example"}
        assert len(child_ids) == 1

        plain = console.export_text(clear=False, styles=False)
        assert "🌳 根" in plain
        assert "第二行" in plain
        assert "子项一" in plain
        assert "续行 👨‍👩‍👧‍👦" in plain
        assert "独立链接" in plain

        html = console.export_html(inline_styles=True)
        anchors = _HTML_A_RE.findall(html)
        assert len(anchors) >= 5
        assert all("\n" not in anchor for anchor in anchors)


@pytest.mark.parametrize(
    "unlinked_style",
    [
        "",
        "none",
        Style.null(),
        Style(link=""),
        Style(color="red", link=""),
        "bold red on blue",
    ],
)
def test_styled_unlinked_styles_segment_for_segment_identical(
    unlinked_style: StyleType,
) -> None:
    """Unlinked styles keep exact segment-for-segment output from Segment.apply_style."""
    console, _ = _make_console(width=40)
    raw_input = [
        Segment("第一行\n第二行"),
        Segment("\n"),
        Segment("中文", Style(italic=True)),
        Segment("\n", None, ((ControlType.CARRIAGE_RETURN,),)),
    ]
    resolved = console.get_style(unlinked_style)
    expected = list(Segment.apply_style(raw_input, resolved))
    actual = _raw_segments(
        Styled(_RawSegmentsRenderable(raw_input), unlinked_style), console
    )
    assert actual == expected

    # Also verify Console(style=...) with soft_wrap=True emits zero OSC-8 links
    c_out, buf = _make_console(width=40, style=unlinked_style, soft_wrap=True)
    c_out.print("第一行\n第二行")
    assert _OSC8_RE.findall(buf.getvalue()) == []


def test_console_style_none_soft_wrap_unchanged() -> None:
    """Console(style=None, soft_wrap=True) produces identical plain output with zero OSC-8 links."""
    console, buf = _make_console(width=40, style=None, soft_wrap=True)
    console.print("第一行\n第二行")
    assert buf.getvalue() == "第一行\n第二行\n"
    assert _OSC8_RE.findall(buf.getvalue()) == []
