"""Regression tests for Align width measurement, constrained rendering, and pad=False."""

from __future__ import annotations

import io
import re

import pytest

from rich import box
from rich.align import Align, AlignMethod, VerticalAlignMethod, VerticalCenter
from rich.cells import cell_len
from rich.columns import Columns
from rich.console import Console, ConsoleOptions, RenderableType, RenderResult
from rich.measure import Measurement
from rich.panel import Panel
from rich.pretty import Pretty
from rich.segment import ControlType, Segment
from rich.style import Style, StyleType
from rich.table import Table
from rich.text import Text

DANGLING_PREFIXES = (
    "\ufe0f",
    "\u0301",
    "\u0327",
    "\u200d",
    "\u20e3",
    "\U0001f3fb",
    "\U0001f3fc",
    "\U0001f3fd",
    "\U0001f3fe",
    "\U0001f3ff",
)


def _make_local_square_box() -> box.Box:
    """Construct an isolated square Box without referencing global box constants."""
    return box.Box(
        "┌─┬┐\n" "│ ││\n" "├─┼┤\n" "│ ││\n" "├─┼┤\n" "├─┼┤\n" "│ ││\n" "└─┴┘\n"
    )


def _make_console(width: int, height: int = 25) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=height,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )


def _render_lines(renderable: RenderableType, width: int) -> list[str]:
    console = _make_console(width)
    console.print(renderable)
    return console.export_text(styles=False).splitlines()


def _assert_no_dangling_marks(lines: list[str]) -> None:
    for line in lines:
        assert not line.startswith(DANGLING_PREFIXES), f"Dangling mark: {line!r}"
        inner = line.lstrip(" │┃")
        assert not inner.startswith(DANGLING_PREFIXES), f"Dangling mark: {line!r}"


@pytest.mark.parametrize("align", ["left", "center", "right"])
def test_align_measure_respects_width_in_panel_fit_and_table(
    align: AlignMethod,
) -> None:
    """Align.__rich_measure__ respects self.width so Panel.fit and Table stay compact."""
    local_box = _make_local_square_box()
    msg = "华东节点集群状态监控：所有核心服务运行正常，当前延迟 12ms 🚀"
    console = _make_console(80)

    aligned = Align(msg, align=align, width=20)
    assert aligned.__rich_measure__(console, console.options) == Measurement(20, 20)
    assert Measurement.get(console, console.options, aligned) == Measurement(20, 20)

    panel = Panel.fit(aligned, title="状态", box=local_box)
    assert Measurement.get(console, console.options, panel) == Measurement(24, 24)
    panel_lines = _render_lines(panel, 80)
    assert len(panel_lines) >= 3
    assert [cell_len(line) for line in panel_lines] == [24] * len(panel_lines)
    _assert_no_dangling_marks(panel_lines)
    assert "华东节点" in "\n".join(panel_lines)
    assert "🚀" in "\n".join(panel_lines)

    table = Table(box=local_box)
    table.add_column("状态")
    table.add_row(aligned)
    assert Measurement.get(console, console.options, table) == Measurement(24, 24)
    table_lines = _render_lines(table, 80)
    assert [cell_len(line) for line in table_lines] == [24] * len(table_lines)
    _assert_no_dangling_marks(table_lines)


def test_align_console_measures_width_adaptive_renderables_with_width_constraint() -> (
    None
):
    """Align measures Panel(Pretty) and Columns under self.width before constraining."""
    local_box = _make_local_square_box()
    console = _make_console(80)

    # 1. CJK dict: single-line=32 (Panel=36), wrapped=19 (Panel=23)
    data = {"键甲": "值甲", "键乙": "值乙"}
    aligned_panel = Align.center(Panel(Pretty(data), box=local_box), width=30)
    assert aligned_panel.__rich_measure__(console, console.options) == Measurement(
        23, 23
    )
    assert Measurement.get(console, console.options, aligned_panel) == Measurement(
        23, 23
    )

    lines = _render_lines(aligned_panel, 80)
    assert [cell_len(line) for line in lines] == [80] * len(lines)
    stripped = [line.strip() for line in lines]
    assert stripped == [
        "┌─────────────────────┐",
        "│ {                   │",
        "│     '键甲': '值甲', │",
        "│     '键乙': '值乙'  │",
        "│ }                   │",
        "└─────────────────────┘",
    ]
    assert [cell_len(line) for line in stripped] == [23] * 6

    # 2. Emoji + skin-tone + regional flag dict: single-line Panel=45, wrapped Panel=29
    data_emoji = {"状态 🚀": "正常 👍🏽", "地区 🇺🇸": "東京"}
    aligned_emoji = Align.center(Panel(Pretty(data_emoji), box=local_box), width=36)
    assert aligned_emoji.__rich_measure__(console, console.options) == Measurement(
        29, 29
    )
    emoji_lines = _render_lines(aligned_emoji, 80)
    emoji_stripped = [line.strip() for line in emoji_lines]
    assert [cell_len(line) for line in emoji_stripped] == [29] * len(emoji_stripped)
    _assert_no_dangling_marks(emoji_stripped)

    # 3. Width-adaptive Columns: 4 items fit in 55 cells at width=80, 2x2 grid fits in 27 at width=30
    items = [
        Panel.fit(label, box=local_box)
        for label in ("节点甲 🚀", "节点乙 ✅", "节点丙 🇺🇸", "节点丁 👍🏽")
    ]
    aligned_cols = Align.center(Columns(items, expand=True), width=30)
    assert aligned_cols.__rich_measure__(console, console.options) == Measurement(
        27, 27
    )
    col_lines = _render_lines(aligned_cols, 80)
    col_stripped = [line.strip() for line in col_lines]
    assert [cell_len(line) for line in col_stripped] == [27] * len(col_stripped)
    _assert_no_dangling_marks(col_stripped)

    fit_cols_panel = Panel.fit(Align.center(Columns(items), width=30), box=local_box)
    assert Measurement.get(console, console.options, fit_cols_panel) == Measurement(
        31, 31
    )
    fit_cols_lines = _render_lines(fit_cols_panel, 80)
    assert [cell_len(line) for line in fit_cols_lines] == [31] * len(fit_cols_lines)


def test_align_width_edge_cases_shorter_larger_zero_negative_and_nested() -> None:
    """Align handles shorter content, width > max_width, width <= 0, nested Align, and width=None."""
    msg = "华东节点集群状态监控：所有核心服务运行正常，当前延迟 12ms 🚀"
    console80 = _make_console(80)
    console20 = _make_console(20)

    # Content shorter than self.width does not inflate measurement
    short = Align.center("中文 🚀", width=20)
    assert short.__rich_measure__(console80, console80.options) == Measurement(4, 7)
    assert Measurement.get(console80, console80.options, short) == Measurement(4, 7)

    # self.width > options.max_width clamps to options.max_width even on direct __rich_measure__
    wider = Align.center(msg, width=50)
    assert wider.__rich_measure__(console20, console20.options) == Measurement(20, 20)
    assert Measurement.get(console20, console20.options, wider) == Measurement(20, 20)
    wider_lines = _render_lines(wider, 20)
    assert all(cell_len(line) == 20 for line in wider_lines)
    _assert_no_dangling_marks(wider_lines)

    # self.width <= 0 (0 and negative) safely measures (0, 0) and renders cleanly
    for non_positive in (0, -5):
        zero_align = Align.center(msg, width=non_positive)
        assert zero_align.__rich_measure__(console20, console20.options) == Measurement(
            0, 0
        )
        assert Measurement.get(console20, console20.options, zero_align) == Measurement(
            0, 0
        )
        assert _render_lines(zero_align, 20) == []

        vert_pad = Align.center(msg, width=non_positive, vertical="middle", height=3)
        vert_pad_lines = list(
            Segment.split_lines(console20.render(vert_pad, console20.options))
        )
        assert len(vert_pad_lines) == 3
        assert ["".join(seg.text for seg in line) for line in vert_pad_lines] == [
            " " * 20
        ] * 3

        vert_nopad = Align.center(
            msg, width=non_positive, vertical="middle", height=3, pad=False
        )
        vert_nopad_lines = list(
            Segment.split_lines(console20.render(vert_nopad, console20.options))
        )
        assert vert_nopad_lines == [[], [], []]

    # Nested Align chooses the tighter width bound regardless of nesting order
    nested_outer_tight = Align.center(Align.center(msg, width=28), width=18)
    nested_inner_tight = Align.center(Align.center(msg, width=18), width=28)
    assert nested_outer_tight.__rich_measure__(
        console80, console80.options
    ) == Measurement(18, 18)
    assert nested_inner_tight.__rich_measure__(
        console80, console80.options
    ) == Measurement(18, 18)

    # width=None preserves unconstrained measurement
    unconstrained = Align.center("中文测试 🚀", width=None)
    assert unconstrained.__rich_measure__(console80, console80.options) == Measurement(
        8, 11
    )


@pytest.mark.parametrize(
    "align,expected_indent",
    [
        ("left", 0),
        ("center", 7),
        ("right", 15),
    ],
)
def test_align_multiline_pad_false_has_no_trailing_spaces(
    align: AlignMethod, expected_indent: int
) -> None:
    """Align(..., pad=False) never pads shorter lines of multi-line renderables with trailing spaces."""
    sample = "中文监控面板 🚀\n正常"
    indent = " " * expected_indent

    # With excess horizontal space (width=30, content width=15)
    lines = _render_lines(Align(sample, align=align, pad=False), 30)
    assert lines == [f"{indent}中文监控面板 🚀", f"{indent}正常"]
    assert all(not line.endswith(" ") for line in lines)

    # Exact fit (excess_space == 0, width=15)
    exact_lines = _render_lines(Align(sample, align=align, pad=False), 15)
    assert exact_lines == ["中文监控面板 🚀", "正常"]
    assert all(not line.endswith(" ") for line in exact_lines)

    # Contrast with pad=True (default): preserves rectangular full-width padding and style
    console_styled = _make_console(30)
    padded = Align(sample, align=align, pad=True, style="on blue")
    seg_lines = list(
        Segment.split_lines(console_styled.render(padded, console_styled.options))
    )
    assert len(seg_lines) == 2
    assert [sum(seg.cell_length for seg in line) for line in seg_lines] == [30, 30]
    for line in seg_lines:
        assert all(seg.style == Style(bgcolor="blue") for seg in line)


def test_align_multiline_pad_false_with_width_vertical_and_graphemes() -> None:
    """Multi-line pad=False with width wrapping, vertical alignment, and ZWJ/combining/emoji."""
    sample = "华东节点监控 👨\u200d👩\u200d👧\u200d👦 cafe\u0301 👍🏽 🇺🇸\n正常"
    console = _make_console(40, height=7)
    aligned = Align(
        sample,
        align="center",
        vertical="middle",
        width=24,
        height=7,
        pad=False,
    )
    seg_lines = list(Segment.split_lines(console.render(aligned, console.options)))
    assert len(seg_lines) == 7

    text_lines = ["".join(seg.text for seg in line) for line in seg_lines]
    content_lines = [line for line in text_lines if line]
    blank_lines = [line for line in seg_lines if not line]

    raw_lines = _render_lines(sample, 24)
    assert len(content_lines) == len(raw_lines)
    assert len(blank_lines) == 7 - len(content_lines)
    # Every content line shares the same block left indent and adds zero trailing spaces
    indent = len(content_lines[0]) - len(content_lines[0].lstrip(" "))
    assert indent > 0
    assert [line[:indent] for line in content_lines] == [" " * indent] * len(
        content_lines
    )
    assert [line[indent:] for line in content_lines] == raw_lines
    assert content_lines[-2].endswith("🇺🇸")
    assert content_lines[-1].endswith("正常")
    _assert_no_dangling_marks(content_lines)


@pytest.mark.parametrize("vertical", ["top", "middle", "bottom"])
@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize("pad", [True, False])
def test_align_height_zero_does_not_fallback_to_options_height(
    vertical: VerticalAlignMethod,
    align: AlignMethod,
    pad: bool,
) -> None:
    """Explicit height=0 must not be treated as falsy and fall back to options.height."""
    label = "中文标题🎉"
    console = _make_console(20, height=10)
    expected_style = Style.parse("bold cyan on blue")
    aligned = Align(
        label,
        align=align,
        vertical=vertical,
        height=0,
        pad=pad,
        style="bold cyan on blue",
    )

    # 1. Via Console.render with options.height=10
    seg_lines = list(
        Segment.split_lines(console.render(aligned, console.options.update_height(10)))
    )
    assert len(seg_lines) == 1
    rendered_text = "".join(seg.text for seg in seg_lines[0])
    if align == "left":
        expected_text = f"{label}{' ' * 10}" if pad else label
    elif align == "center":
        expected_text = f"{' ' * 5}{label}{' ' * 5}" if pad else f"{' ' * 5}{label}"
    else:
        expected_text = f"{' ' * 10}{label}"
    assert rendered_text == expected_text
    assert all(seg.style == expected_style for seg in seg_lines[0])

    # 2. Via Console.print(..., height=10)
    print_console = _make_console(20, height=10)
    print_console.print(aligned, height=10)
    printed_lines = print_console.export_text(styles=False).splitlines()
    assert printed_lines == [expected_text]

    # 3. Combined width=0 and height=0 emits zero lines instead of options.height blank lines
    empty_aligned = Align(
        label,
        align=align,
        vertical=vertical,
        width=0,
        height=0,
        pad=pad,
    )
    empty_lines = list(
        Segment.split_lines(
            console.render(empty_aligned, console.options.update_height(10))
        )
    )
    assert empty_lines == []

    # 4. Negative height also suppresses vertical blank padding
    neg_aligned = Align(label, align=align, vertical=vertical, height=-3, pad=pad)
    neg_lines = list(
        Segment.split_lines(
            console.render(neg_aligned, console.options.update_height(10))
        )
    )
    assert len(neg_lines) == 1
    assert "".join(seg.text for seg in neg_lines[0]) == expected_text


@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize("vertical", ["top", "middle", "bottom"])
@pytest.mark.parametrize("explicit_height", [0, 1, 3, None])
@pytest.mark.parametrize("pad", [True, False])
def test_align_vertical_heights_cjk_emoji_styled_matrix(
    align: AlignMethod,
    vertical: VerticalAlignMethod,
    explicit_height: int | None,
    pad: bool,
) -> None:
    """Align handles CJK+emoji+style across left/center/right, top/middle/bottom, heights, and pad."""
    label = "中文标题🎉"  # cell_len == 10
    width = 15  # odd excess_space == 5 -> center splits 2 left, 3 right
    console = _make_console(width, height=5)
    bg_style = Style.parse("on blue")
    aligned = Align(
        label,
        align=align,
        vertical=vertical,
        height=explicit_height,
        pad=pad,
        style="on blue",
    )

    seg_lines = list(
        Segment.split_lines(console.render(aligned, console.options.update_height(5)))
    )
    target_height = 5 if explicit_height is None else explicit_height
    expected_total_lines = max(1, target_height)
    assert len(seg_lines) == expected_total_lines

    if align == "left":
        expected_content = f"{label}{' ' * 5}" if pad else label
    elif align == "center":
        expected_content = f"{' ' * 2}{label}{' ' * 3}" if pad else f"{' ' * 2}{label}"
    else:
        expected_content = f"{' ' * 5}{label}"

    if target_height <= 1:
        content_row = 0
    elif vertical == "top":
        content_row = 0
    elif vertical == "middle":
        content_row = (target_height - 1) // 2
    else:
        content_row = target_height - 1

    expected_blank = " " * width if pad else ""
    text_lines = ["".join(seg.text for seg in line) for line in seg_lines]
    for row_idx, (seg_line, text_line) in enumerate(zip(seg_lines, text_lines)):
        if row_idx == content_row:
            assert text_line == expected_content
            assert cell_len(text_line) == (width if pad else cell_len(expected_content))
            assert all(seg.style == bg_style for seg in seg_line)
        else:
            assert text_line == expected_blank
            if pad:
                assert cell_len(text_line) == width
                assert all(seg.style == bg_style for seg in seg_line)
            else:
                assert seg_line == []

    # When both self.height and options.height are None, no vertical blank lines are added
    if explicit_height is None:
        unbounded_lines = list(
            Segment.split_lines(console.render(aligned, console.options))
        )
        assert len(unbounded_lines) == 1
        assert "".join(seg.text for seg in unbounded_lines[0]) == expected_content


def test_vertical_center_height_zero_does_not_fallback_to_console_height() -> None:
    """VerticalCenter respects explicit options.height=0 instead of falling back to options.size.height."""
    label = "中文标题🎉"
    console = _make_console(20, height=8)
    vc = VerticalCenter(label, style="on blue")

    # Explicit options.height=0 must emit only the content line, not 8 lines
    zero_lines = list(
        Segment.split_lines(console.render(vc, console.options.update_height(0)))
    )
    assert len(zero_lines) == 1
    assert "".join(seg.text for seg in zero_lines[0]) == label

    print_console = _make_console(20, height=8)
    print_console.print(vc, height=0)
    assert print_console.export_text(styles=False).splitlines() == [label]

    # Explicit options.height=4 centers within 4 lines
    four_lines = list(
        Segment.split_lines(console.render(vc, console.options.update_height(4)))
    )
    assert len(four_lines) == 4
    assert ["".join(seg.text for seg in line) for line in four_lines] == [
        " " * 10,
        label,
        " " * 10,
        " " * 10,
    ]

    # options.height=None still falls back to options.size.height (8)
    default_lines = list(Segment.split_lines(console.render(vc, console.options)))
    assert len(default_lines) == 8
    assert ["".join(seg.text for seg in line) for line in default_lines] == [
        " " * 10,
        " " * 10,
        " " * 10,
        label,
        " " * 10,
        " " * 10,
        " " * 10,
        " " * 10,
    ]


_OSC8_RE = re.compile(
    r"\x1b\]8;id=([^;]+);([^\x1b]+)\x1b\\(.*?)\x1b\]8;;\x1b\\",
    re.DOTALL,
)


def _raw_align_segments(
    aligned: Align,
    console: Console,
    options: ConsoleOptions | None = None,
) -> list[Segment]:
    items = list(aligned.__rich_console__(console, options or console.options))
    segments: list[Segment] = []
    for item in items:
        assert isinstance(item, Segment)
        segments.append(item)
    return segments


def _render_align_osc8(
    aligned: Align,
    *,
    width: int = 20,
    height: int = 25,
    no_color: bool = False,
    crop: bool = True,
) -> tuple[str, list[tuple[str, str, str]], Console]:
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
        markup=False,
        highlight=False,
        _environ={},
    )
    console.print(aligned, crop=crop)
    raw = buf.getvalue()
    return raw, _OSC8_RE.findall(raw), console


@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize("pad", [True, False])
def test_align_linked_style_single_osc8_link_id_across_lines_and_padding(
    align: AlignMethod, pad: bool
) -> None:
    """Align(..., style='link ...') emits one shared OSC-8 _link_id across lines and padding."""
    aligned = Align(
        Text("第一行\n第二行"),
        align=align,
        pad=pad,
        style="link https://example.com",
    )
    _, links, console = _render_align_osc8(aligned, width=20)
    assert len(links) >= 2
    assert all(url == "https://example.com" for _, url, _ in links)
    ids = {lid for lid, _, _ in links}
    assert len(ids) == 1 and next(iter(ids)) != ""

    # export_html simplifies contiguous same-style same-id padding+text into one <a> per line
    if pad:
        html = console.export_html(inline_styles=True)
        assert html.count('<a href="https://example.com">') == 2


@pytest.mark.parametrize("vertical", ["top", "middle", "bottom"])
def test_align_linked_style_vertical_bold_nested_and_separate_renders(
    vertical: VerticalAlignMethod,
) -> None:
    """Align keeps one fresh _link_id across vertical blanks/bold, yields to inner links, and resolves style once."""
    # 1. Vertical blank lines + horizontal padding + content share one OSC-8 _link_id
    vert_aligned = Align(
        Text("标题"),
        align="center",
        vertical=vertical,
        height=3,
        style="link https://example.com",
    )
    _, vert_links, _ = _render_align_osc8(vert_aligned, width=20, height=3)
    assert len(vert_links) == 5
    assert all(url == "https://example.com" for _, url, _ in vert_links)
    vert_ids = {lid for lid, _, _ in vert_links}
    assert len(vert_ids) == 1 and next(iter(vert_ids)) != ""

    # 2. Inline bold formatting + padding share one _link_id (including under no_color=True)
    bold_aligned = Align(
        Text.from_markup("点击[bold]查看[/bold]文档"),
        align="center",
        style="red link https://example.com",
    )
    for no_color in (False, True):
        _, bold_links, _ = _render_align_osc8(bold_aligned, width=20, no_color=no_color)
        assert len(bold_links) == 5
        assert all(url == "https://example.com" for _, url, _ in bold_links)
        bold_ids = {lid for lid, _, _ in bold_links}
        assert len(bold_ids) == 1 and next(iter(bold_ids)) != ""

    # 3. Inner link preserves its own _link_id while outer padding + text share one outer id
    nested_aligned = Align(
        Text.from_markup("外层[link=https://inner.example]内层[/link]尾"),
        align="center",
        style="link https://outer.example",
    )
    _, nested_links, _ = _render_align_osc8(nested_aligned, width=20)
    outer_ids = {lid for lid, url, _ in nested_links if url == "https://outer.example"}
    inner_ids = {lid for lid, url, _ in nested_links if url == "https://inner.example"}
    assert len(outer_ids) == 1 and len(inner_ids) == 1
    assert outer_ids != inner_ids

    # 4. Separate renders with reused Style(link=...) mint distinct fresh ids and never mutate Style
    reused_style = Style(link="https://example.com")
    orig_id = reused_style._link_id
    reused_aligned = Align(Text("第一行\n第二行"), align="center", style=reused_style)
    _, r1_links, _ = _render_align_osc8(reused_aligned, width=20)
    _, r2_links, _ = _render_align_osc8(reused_aligned, width=20)
    r1_ids = {lid for lid, _, _ in r1_links}
    r2_ids = {lid for lid, _, _ in r2_links}
    assert len(r1_ids) == 1 and len(r2_ids) == 1
    assert r1_ids != r2_ids
    assert next(iter(r1_ids)) not in ("", orig_id)
    assert next(iter(r2_ids)) not in ("", orig_id)
    assert reused_style._link_id == orig_id

    # 5. Null/empty styles keep identical unlinked padding behavior
    null_styles: tuple[StyleType | None, ...] = (None, "", "none", Style.null())
    for null_style in null_styles:
        null_aligned = Align(Text("中文"), align="center", style=null_style)
        _, null_links, _ = _render_align_osc8(null_aligned, width=10)
        assert null_links == []

    # 6. Align.__rich_console__ resolves self.style via console.get_style at most once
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
            self.align_style_calls = 0

        def get_style(
            self, name: StyleType, *, default: StyleType | None = None
        ) -> Style:
            if name == "link https://count.example":
                self.align_style_calls += 1
            return super().get_style(name, default=default)

    counting = _CountingConsole()
    list(
        counting.render(
            Align(Text("中文"), align="center", style="link https://count.example"),
            counting.options,
        )
    )
    assert counting.align_style_calls == 1


_HTML_A_RE = re.compile(r'<a href="([^"]+)">(.*?)</a>', re.DOTALL)


@pytest.mark.parametrize("align", ["left", "center", "right"])
@pytest.mark.parametrize("vertical", [None, "top", "middle", "bottom"])
@pytest.mark.parametrize("pad", [True, False])
def test_align_linked_style_newlines_stay_unstyled_matrix(
    align: AlignMethod,
    vertical: VerticalAlignMethod | None,
    pad: bool,
) -> None:
    """Newline segments emitted by linked Align stay unstyled across align/vertical/pad/crop=False/HTML."""
    content = Text.from_markup("👨‍👩‍👧‍👦中文[bold]按钮[/bold]\n👩🏽‍💻第二行")
    aligned = Align(
        content,
        align=align,
        vertical=vertical,
        height=5 if vertical is not None else None,
        pad=pad,
        style="red on blue link https://example.com",
    )

    # 1. Direct __rich_console__ and console.render emit unstyled Segment("\n", None)
    console = _make_console(width=20, height=5)
    for segments in (
        _raw_align_segments(aligned, console),
        list(console.render(aligned, console.options)),
    ):
        link_ids: set[str] = set()
        newline_count = 0
        for seg in segments:
            if seg.control is not None:
                continue
            if "\n" in seg.text:
                assert seg == Segment("\n", None)
                newline_count += 1
            else:
                assert seg.text != ""
                assert seg.style is not None
                assert seg.style._link == "https://example.com"
                assert seg.style._link_id != ""
                link_ids.add(seg.style._link_id)
        assert newline_count == (5 if vertical is not None else 2)
        assert len(link_ids) == 1

    # 2. console.print(..., crop=False) keeps "\n" outside OSC-8 escapes and HTML <a> tags
    _, links, html_console = _render_align_osc8(aligned, width=20, height=5, crop=False)
    assert len(links) >= 2
    assert all(url == "https://example.com" for _, url, _ in links)
    assert all("\n" not in payload for _, _, payload in links)
    assert len({lid for lid, _, _ in links}) == 1

    html = html_console.export_html(inline_styles=True)
    anchors = _HTML_A_RE.findall(html)
    assert len(anchors) >= 2
    assert all(href == "https://example.com" for href, _ in anchors)
    assert all("\n" not in inner for _, inner in anchors)


def test_align_linked_style_zero_and_narrow_widths_and_html_blanks() -> None:
    """Zero max_width, width=0, narrow wrapping with CJK+ZWJ emoji, and HTML blank lines stay valid."""
    shared = Style(link="https://example.com")
    console = _make_console(width=12, height=5)

    # 1. options.max_width == 0 skips empty linked blank segment for both pad=True and pad=False
    for pad in (True, False):
        zero_max_aligned = Align(
            Text("中文"),
            align="center",
            vertical="middle",
            height=3,
            pad=pad,
            style=shared,
        )
        zero_max_segs = _raw_align_segments(
            zero_max_aligned, console, console.options.update_width(0)
        )
        assert zero_max_segs == [Segment("\n", None)] * 3

    # 2. width=0 with options.max_width=12 emits padded linked blanks (pad=True) or bare newlines (pad=False)
    w0_pad = Align(
        Text("中文"),
        align="center",
        vertical="middle",
        width=0,
        height=3,
        pad=True,
        style=shared,
    )
    w0_pad_segs = _raw_align_segments(w0_pad, console)
    assert len(w0_pad_segs) == 6
    assert [seg for seg in w0_pad_segs[1::2]] == [Segment("\n", None)] * 3
    w0_space_segs = w0_pad_segs[0::2]
    assert [seg.text for seg in w0_space_segs] == [" " * 12] * 3
    w0_ids = {seg.style._link_id for seg in w0_space_segs if seg.style is not None}
    assert len(w0_ids) == 1
    assert next(iter(w0_ids)) not in ("", shared._link_id)

    w0_nopad = Align(
        Text("中文"),
        align="center",
        vertical="middle",
        width=0,
        height=3,
        pad=False,
        style=shared,
    )
    assert _raw_align_segments(w0_nopad, console) == [Segment("\n", None)] * 3

    # 3. Narrow width wrapping CJK + ZWJ emoji with top/bottom blank lines, crop=False, and HTML
    narrow_aligned = Align(
        Text("👨‍👩‍👧‍👦中文测试\n👩🏽‍💻示例"),
        align="center",
        vertical="middle",
        width=6,
        height=6,
        pad=True,
        style="link https://example.com",
    )
    _, narrow_links, narrow_console = _render_align_osc8(
        narrow_aligned, width=8, height=6, crop=False
    )
    assert all(url == "https://example.com" for _, url, _ in narrow_links)
    assert all("\n" not in payload for _, _, payload in narrow_links)
    assert len({lid for lid, _, _ in narrow_links}) == 1
    plain_lines = narrow_console.export_text(clear=False).splitlines()
    assert len(plain_lines) == 6
    assert all(cell_len(line) == 8 for line in plain_lines)
    narrow_html = narrow_console.export_html(inline_styles=True)
    narrow_anchors = _HTML_A_RE.findall(narrow_html)
    assert len(narrow_anchors) == 6
    assert all(href == "https://example.com" for href, _ in narrow_anchors)
    assert all("\n" not in inner for _, inner in narrow_anchors)


def test_align_linked_style_inner_links_reused_style_and_control_segments() -> None:
    """Linked Align preserves inner links (distinct/same URL), reused Style, and control segments."""
    # 1. Distinct inner URL under crop=False with vertical blank lines
    diff_aligned = Align(
        Text.from_markup("外层[link=https://inner.example]内层[/link]尾"),
        align="center",
        vertical="middle",
        height=4,
        style="link https://outer.example",
    )
    _, diff_links, _ = _render_align_osc8(diff_aligned, width=20, height=4, crop=False)
    assert all("\n" not in payload for _, _, payload in diff_links)
    outer_ids = {lid for lid, url, _ in diff_links if url == "https://outer.example"}
    inner_ids = {lid for lid, url, _ in diff_links if url == "https://inner.example"}
    assert len(outer_ids) == 1 and len(inner_ids) == 1
    assert outer_ids != inner_ids

    # 2. Identical inner URL retains distinct inner _link_id while outer blanks/padding/text share one id
    same_url = "https://example.com"
    same_aligned = Align(
        Text.from_markup(f"外[link={same_url}]内[bold]粗[/bold][/link]尾"),
        align="center",
        vertical="middle",
        height=3,
        style=f"link {same_url}",
    )
    console = _make_console(width=18, height=3)
    same_raw = _raw_align_segments(same_aligned, console)
    assert [seg for seg in same_raw if "\n" in seg.text] == [Segment("\n", None)] * 3
    same_non_nl = [seg for seg in same_raw if seg.text != "\n" and seg.control is None]
    inner_segs = [seg for seg in same_non_nl if seg.text in ("内", "粗")]
    outer_segs = [seg for seg in same_non_nl if seg.text not in ("内", "粗")]
    assert len(inner_segs) == 2
    assert len(outer_segs) >= 6
    same_inner_ids = {seg.style._link_id for seg in inner_segs if seg.style is not None}
    same_outer_ids = {seg.style._link_id for seg in outer_segs if seg.style is not None}
    assert len(same_inner_ids) == 1 and len(same_outer_ids) == 1
    assert same_inner_ids != same_outer_ids

    # 3. Reused Style(link=...) under crop=False mints fresh ids per render without mutation
    reused = Style(link="https://example.com", bgcolor="blue")
    orig_id = reused._link_id
    reused_aligned = Align(
        Text("中文\n第二行"),
        align="center",
        vertical="middle",
        height=4,
        style=reused,
    )
    _, r1_links, _ = _render_align_osc8(reused_aligned, width=16, height=4, crop=False)
    _, r2_links, _ = _render_align_osc8(reused_aligned, width=16, height=4, crop=False)
    assert all("\n" not in payload for _, _, payload in r1_links)
    assert all("\n" not in payload for _, _, payload in r2_links)
    r1_ids = {lid for lid, _, _ in r1_links}
    r2_ids = {lid for lid, _, _ in r2_links}
    assert len(r1_ids) == 1 and len(r2_ids) == 1
    assert r1_ids != r2_ids
    assert orig_id not in (r1_ids | r2_ids)
    assert reused._link_id == orig_id

    # 4. Control segments (including one with text == "\n") stay intact while real newlines stay unstyled
    class _WithControls:
        def __rich_console__(
            self, _console: Console, _options: ConsoleOptions
        ) -> RenderResult:
            yield Segment("中文")
            yield Segment("\x07", None, ((ControlType.BELL,),))
            yield Segment("\n", None, ((ControlType.CARRIAGE_RETURN,),))

    ctrl_aligned = Align(
        _WithControls(),
        align="center",
        vertical="middle",
        height=3,
        style=reused,
    )
    ctrl_segs = _raw_align_segments(ctrl_aligned, console)
    control_segs = [seg for seg in ctrl_segs if seg.control is not None]
    assert control_segs == [
        Segment("\x07", None, ((ControlType.BELL,),)),
        Segment("\n", None, ((ControlType.CARRIAGE_RETURN,),)),
    ]
    plain_newlines = [
        seg for seg in ctrl_segs if seg.control is None and "\n" in seg.text
    ]
    assert plain_newlines == [Segment("\n", None)] * 3
    text_ids = {
        seg.style._link_id
        for seg in ctrl_segs
        if seg.control is None and seg.text != "\n" and seg.style is not None
    }
    assert len(text_ids) == 1
    assert next(iter(text_ids)) not in ("", orig_id)


@pytest.mark.parametrize(
    "unlinked_style",
    [None, "", "none", Style.null(), "on blue", Style(color="red")],
)
@pytest.mark.parametrize("vertical", [None, "middle"])
@pytest.mark.parametrize("pad", [True, False])
def test_align_unlinked_styles_segment_identity_unchanged(
    unlinked_style: StyleType | None,
    vertical: VerticalAlignMethod | None,
    pad: bool,
) -> None:
    """Unlinked styles keep exact segment-for-segment output identical to upstream."""
    aligned = Align(
        Text("中文"),
        align="center",
        vertical=vertical,
        height=3 if vertical is not None else None,
        pad=pad,
        style=unlinked_style,
    )
    console = _make_console(width=10, height=3)
    resolved = console.get_style(unlinked_style) if unlinked_style is not None else None
    expected_nl = Segment("\n", resolved) if resolved else Segment("\n", None)
    expected_blank = Segment(" " * 10 + "\n", resolved) if pad else expected_nl
    expected_content: list[Segment] = [
        Segment("   ", resolved),
        Segment("中文", resolved if resolved else None),
    ]
    if pad:
        expected_content.append(Segment("   ", resolved))
    expected_content.append(expected_nl)

    expected: list[Segment] = (
        [expected_blank, *expected_content, expected_blank]
        if vertical is not None
        else expected_content
    )
    assert _raw_align_segments(aligned, console) == expected

    _, links, _ = _render_align_osc8(aligned, width=10, height=3, crop=False)
    assert links == []
