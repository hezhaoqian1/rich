"""Regression tests for Padding OSC-8 _link_id unification with wide chars and emoji."""

from __future__ import annotations

import io
import re

import pytest

from rich.cells import cell_len
from rich.console import Console, ConsoleOptions, RenderResult
from rich.padding import Padding, PaddingDimensions
from rich.segment import ControlType, Segment
from rich.style import Style, StyleType
from rich.text import Text

_OSC8_RE = re.compile(
    r"\x1b\]8;id=([^;]+);([^\x1b]+)\x1b\\(.*?)\x1b\]8;;\x1b\\",
    re.DOTALL,
)


def _make_console(
    *,
    width: int = 20,
    height: int = 25,
    no_color: bool = False,
    markup: bool = False,
) -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=width,
        height=height,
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
    padding: Padding, console: Console, options: ConsoleOptions | None = None
) -> list[Segment]:
    items = list(padding.__rich_console__(console, options or console.options))
    segments: list[Segment] = []
    for item in items:
        assert isinstance(item, Segment)
        segments.append(item)
    return segments


def _render_padding_osc8(
    padding: Padding,
    *,
    width: int = 20,
    height: int = 25,
    no_color: bool = False,
    crop: bool = True,
) -> tuple[str, list[tuple[str, str, str]], Console]:
    console, buf = _make_console(width=width, height=height, no_color=no_color)
    console.print(padding, crop=crop)
    raw = buf.getvalue()
    return raw, _OSC8_RE.findall(raw), console


@pytest.mark.parametrize("expand", [True, False])
@pytest.mark.parametrize("pad", [(0, 0), (1, 2), (1, 2, 3, 4)])
def test_padding_linked_style_single_osc8_link_id_across_padding_and_content(
    expand: bool, pad: PaddingDimensions
) -> None:
    """Padding(..., style='link ...') emits one OSC-8 _link_id across all padding and content."""
    padding = Padding(
        Text.from_markup("中文[b]按钮[/b]\n第二行"),
        pad,
        style="link https://example.com",
        expand=expand,
    )
    _, links, console = _render_padding_osc8(padding, width=20)
    assert len(links) >= 2
    assert all(url == "https://example.com" for _, url, _ in links)
    ids = {lid for lid, _, _ in links}
    assert len(ids) == 1 and next(iter(ids)) != ""

    top, _, bottom, _ = Padding.unpack(pad)
    html = console.export_html(inline_styles=True)
    assert html.count('<a href="https://example.com">') == top + 2 + bottom


@pytest.mark.parametrize("expand", [True, False])
@pytest.mark.parametrize("pad", [(0, 0), (1, 2)])
def test_padding_linked_style_newlines_stay_unstyled(
    expand: bool, pad: PaddingDimensions
) -> None:
    """Newline segments emitted by linked Padding stay unstyled even with crop=False."""
    padding = Padding(
        Text.from_markup("中文[b]按钮[/b]\n第二行"),
        pad,
        style="link https://example.com",
        expand=expand,
    )
    console, _ = _make_console(width=20)
    segments = _raw_segments(padding, console)
    link_ids: set[str] = set()
    newline_count = 0
    for seg in segments:
        if seg.control is not None:
            continue
        if "\n" in seg.text:
            assert seg == Segment("\n", None)
            newline_count += 1
        else:
            assert seg.style is not None
            assert seg.style._link == "https://example.com"
            assert seg.style._link_id != ""
            link_ids.add(seg.style._link_id)

    top, _, bottom, _ = Padding.unpack(pad)
    assert newline_count == top + 2 + bottom
    assert len(link_ids) == 1

    _, links, _ = _render_padding_osc8(padding, width=20, crop=False)
    assert all("\n" not in payload for _, _, payload in links)
    assert len({lid for lid, _, _ in links}) == 1


@pytest.mark.parametrize("pad", [(0, 0), (1, 1)])
def test_padding_linked_style_reused_style_distinct_ids_no_mutation(
    pad: PaddingDimensions,
) -> None:
    """Reusing Style(link=...) across renders mints distinct fresh _link_ids without mutation."""
    shared = Style(link="https://example.com", bgcolor="blue")
    orig_id = shared._link_id

    padding_a = Padding(Text("中文\n第二行"), pad, style=shared)
    padding_b = Padding(Text("中文\n第二行"), pad, style=shared)

    _, r1_links, _ = _render_padding_osc8(padding_a, width=16)
    _, r2_links, _ = _render_padding_osc8(padding_a, width=16)
    _, r3_links, _ = _render_padding_osc8(padding_b, width=16)

    r1_ids = {lid for lid, _, _ in r1_links}
    r2_ids = {lid for lid, _, _ in r2_links}
    r3_ids = {lid for lid, _, _ in r3_links}

    assert len(r1_ids) == 1
    assert len(r2_ids) == 1
    assert len(r3_ids) == 1
    all_ids = r1_ids | r2_ids | r3_ids
    assert len(all_ids) == 3
    assert orig_id not in all_ids
    assert "" not in all_ids
    assert shared._link_id == orig_id

    console, _ = _make_console(width=16)
    for seg in _raw_segments(padding_a, console):
        if seg.text != "\n" and seg.control is None:
            assert seg.style is not None
            assert seg.style.bgcolor == shared.bgcolor


def test_padding_linked_style_preserves_inner_link_distinct_and_same_url() -> None:
    """Inner links retain their winning _link_id for both distinct and identical URLs."""
    # Distinct inner URL
    diff_pad = Padding(
        Text.from_markup("外层[link=https://inner.example]内层[/link]尾"),
        (1, 2),
        style="link https://outer.example",
    )
    _, diff_links, _ = _render_padding_osc8(diff_pad, width=20)
    outer_ids = {lid for lid, url, _ in diff_links if url == "https://outer.example"}
    inner_ids = {lid for lid, url, _ in diff_links if url == "https://inner.example"}
    assert len(outer_ids) == 1 and len(inner_ids) == 1
    assert outer_ids != inner_ids

    # Identical inner URL with inline bold formatting
    same_url = "https://example.com"
    same_pad = Padding(
        Text.from_markup(f"外[link={same_url}]内[bold]粗[/bold][/link]尾"),
        (1, 2),
        style=f"link {same_url}",
    )
    console, _ = _make_console(width=18)
    segs = [
        seg
        for seg in _raw_segments(same_pad, console)
        if seg.text != "\n" and seg.control is None
    ]
    inner_segs = [seg for seg in segs if seg.text in ("内", "粗")]
    outer_segs = [seg for seg in segs if seg.text not in ("内", "粗")]
    assert len(inner_segs) == 2
    assert len(outer_segs) >= 6
    same_inner_ids = {seg.style._link_id for seg in inner_segs if seg.style is not None}
    same_outer_ids = {seg.style._link_id for seg in outer_segs if seg.style is not None}
    assert len(same_inner_ids) == 1
    assert len(same_outer_ids) == 1
    assert same_inner_ids != same_outer_ids

    # Nested Padding with identical URL
    nested = Padding(
        Padding(Text("内"), (1, 1), style=f"link {same_url}", expand=False),
        (1, 1),
        style=f"link {same_url}",
        expand=True,
    )
    _, nested_links, _ = _render_padding_osc8(nested, width=12)
    assert all(url == same_url for _, url, _ in nested_links)
    assert len({lid for lid, _, _ in nested_links}) == 2


@pytest.mark.parametrize("no_color", [False, True])
def test_padding_linked_style_wide_cjk_zwj_emoji_and_no_color(no_color: bool) -> None:
    """Wide CJK and ZWJ emoji content share one unified _link_id with intact cell widths."""
    content = Text.from_markup("👨‍👩‍👧‍👦中文\n👩🏽‍💻[bold]测试[/bold]")
    padding = Padding(
        content,
        (1, 2),
        style="red on blue link https://example.com",
    )
    _, links, console = _render_padding_osc8(padding, width=18, no_color=no_color)
    assert all(url == "https://example.com" for _, url, _ in links)
    ids = {lid for lid, _, _ in links}
    assert len(ids) == 1 and next(iter(ids)) != ""

    plain_lines = console.export_text().splitlines()
    assert len(plain_lines) == 4
    assert all(cell_len(line) == 18 for line in plain_lines)
    assert "👨‍👩‍👧‍👦中文" in plain_lines[1]
    assert "👩🏽‍💻测试" in plain_lines[2]

    # Narrow width forces wrapping of wide CJK + ZWJ emoji inside padding
    narrow = Padding(content, (1, 1), style="link https://example.com")
    _, narrow_links, narrow_console = _render_padding_osc8(
        narrow, width=7, no_color=no_color
    )
    assert len({lid for lid, _, _ in narrow_links}) == 1
    assert all(
        cell_len(line) == 7 for line in narrow_console.export_text().splitlines()
    )


def test_padding_linked_style_edge_dimensions_and_control_segments() -> None:
    """Height constraints, tight widths, zero-width blanks, and control segments stay valid."""
    shared = Style(link="https://example.com")
    console, _ = _make_console(width=10)

    # height=0 yields nothing
    assert (
        _raw_segments(
            Padding("中文", (1, 1), style=shared),
            console,
            console.options.update_height(0),
        )
        == []
    )

    # height=1 with top=2 emits 1 blank line with fresh id and unstyled newline
    h1_segs = _raw_segments(
        Padding("中文", (2, 1), style=shared),
        console,
        console.options.update_height(1),
    )
    assert len(h1_segs) == 2
    assert h1_segs[0].text == " " * 10
    assert h1_segs[0].style is not None
    assert h1_segs[0].style._link == "https://example.com"
    assert h1_segs[0].style._link_id not in ("", shared._link_id)
    assert h1_segs[1] == Segment("\n", None)

    # max_width <= extra_width: top and bottom blanks share one fresh id
    tight_console, _ = _make_console(width=4)
    tight_segs = _raw_segments(Padding("中文", (1, 2), style=shared), tight_console)
    tight_blanks = [seg for seg in tight_segs if seg.text != "\n"]
    assert [seg.text for seg in tight_blanks] == ["    ", "    "]
    tight_ids = {seg.style._link_id for seg in tight_blanks if seg.style is not None}
    assert len(tight_ids) == 1
    assert next(iter(tight_ids)) not in ("", shared._link_id)
    assert [seg for seg in tight_segs if seg.text == "\n"] == [
        Segment("\n", None),
        Segment("\n", None),
    ]

    # expand=False with empty text and pad=(1, 0) -> width == 0, no empty linked segments
    zero_segs = _raw_segments(Padding("", (1, 0), style=shared, expand=False), console)
    assert all(seg == Segment("\n", None) for seg in zero_segs)

    # Control segments remain unstyled with control payload preserved
    class _WithControl:
        def __rich_console__(
            self, _console: Console, _options: ConsoleOptions
        ) -> RenderResult:
            yield Segment("hi")
            yield Segment("\x07", None, ((ControlType.BELL,),))

    ctrl_segs = _raw_segments(Padding(_WithControl(), (0, 1), style=shared), console)
    bell_segs = [seg for seg in ctrl_segs if seg.control is not None]
    assert bell_segs == [Segment("\x07", None, ((ControlType.BELL,),))]
    text_ids = {
        seg.style._link_id
        for seg in ctrl_segs
        if seg.control is None and seg.text != "\n" and seg.style is not None
    }
    assert len(text_ids) == 1


def test_padding_linked_style_resolves_style_once() -> None:
    """Padding.__rich_console__ resolves self.style via console.get_style once."""

    class _CountingConsole(Console):
        def __init__(self) -> None:
            super().__init__(
                file=io.StringIO(),
                width=20,
                force_terminal=True,
                color_system="truecolor",
                legacy_windows=False,
                _environ={},
            )
            self.padding_style_calls = 0

        def get_style(
            self, name: StyleType, *, default: StyleType | None = None
        ) -> Style:
            if name == "link https://count.example":
                self.padding_style_calls += 1
            return super().get_style(name, default=default)

    counting = _CountingConsole()
    list(
        counting.render(
            Padding(Text("中文"), (1, 2), style="link https://count.example"),
            counting.options,
        )
    )
    assert counting.padding_style_calls == 1


@pytest.mark.parametrize(
    "unlinked_style",
    ["on blue", "none", "", Style.null(), Style(color="red")],
)
def test_padding_unlinked_styles_unchanged(unlinked_style: str | Style) -> None:
    """Unlinked styles emit zero OSC-8 links and keep exact original segment layout."""
    padding = Padding(Text("中文"), (1, 2), style=unlinked_style)
    _, links, _ = _render_padding_osc8(padding, width=10)
    assert links == []

    console, _ = _make_console(width=10)
    resolved = console.get_style(unlinked_style)
    content_style = resolved if resolved else None
    segs = _raw_segments(padding, console)
    assert segs == [
        Segment(" " * 10 + "\n", resolved),
        Segment("  ", resolved),
        Segment("中文", content_style),
        Segment("  ", resolved),
        Segment("  ", resolved),
        Segment("\n", None),
        Segment(" " * 10 + "\n", resolved),
    ]
