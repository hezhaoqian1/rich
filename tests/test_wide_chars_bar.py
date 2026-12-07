"""Regression tests for Bar ASCII/legacy_windows fallback and width invariants."""

from __future__ import annotations

import io

import pytest

from rich import bar as bar_module
from rich.bar import BEGIN_BLOCK_ELEMENTS, END_BLOCK_ELEMENTS, FULL_BLOCK, Bar
from rich.cells import cell_len
from rich.console import Console
from rich.table import Table

UNICODE_BLOCK_CHARS = frozenset(
    ch
    for ch in (*BEGIN_BLOCK_ELEMENTS, *END_BLOCK_ELEMENTS, FULL_BLOCK)
    if not ch.isascii()
)


def _render_bar_encoded(
    bar: Bar,
    *,
    encoding: str,
    width: int = 60,
    legacy_windows: bool = False,
) -> str:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, newline="\n")
    console = Console(
        file=stream,
        width=width,
        legacy_windows=legacy_windows,
        color_system=None,
        _environ={},
    )
    console.print(bar)
    stream.flush()
    return raw.getvalue().decode(encoding)


def _render_bar_str(
    bar: Bar,
    *,
    width: int = 60,
    legacy_windows: bool = False,
) -> str:
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=width,
        legacy_windows=legacy_windows,
        color_system=None,
        _environ={},
    )
    console.print(bar)
    return buf.getvalue()


@pytest.mark.parametrize("encoding", ["gbk", "cp936", "cp1252", "cp437", "ascii"])
@pytest.mark.parametrize(
    "size,begin,end,width",
    [
        (100, 11, 62, 50),  # hits BEGIN_BLOCK_ELEMENTS[4] ('▐' U+2590 fails on GBK)
        (80, 6, 80, 10),  # hits BEGIN_BLOCK_ELEMENTS[6] ('▕' U+2595 fails on GBK/cp437)
        (100, 12, 57, 50),  # hits END_BLOCK_ELEMENTS[4] ('▌' U+258C fails on cp1252)
        (100, 0, 100, 20),  # full block ('█' U+2588 fails on cp1252/ascii)
        (100, 1, 99, 10),  # fractional begin + fractional end
        (100, 7, 9, 10),  # begin and end inside the same cell
        (100, 60, 40, 20),  # begin > end (empty bar)
        (100, 50, 50, 20),  # begin == end (empty bar)
        (0, 0, 0, 20),  # zero size
    ],
    ids=[
        "fractional_begin_gbk_u2590",
        "fractional_begin_u2595",
        "fractional_end",
        "full_bar",
        "fractional_both",
        "same_cell_fractional",
        "begin_gt_end",
        "begin_eq_end",
        "zero_size",
    ],
)
def test_bar_ascii_only_encodings_never_raise_and_preserve_width(
    encoding: str,
    size: float,
    begin: float,
    end: float,
    width: int,
) -> None:
    """Bar on GBK/cp936/cp1252/cp437/ascii streams emits pure ASCII with exact cell width."""
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, newline="\n")
    console = Console(
        file=stream,
        width=max(width, 20),
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    assert console.options.ascii_only is True

    bar = Bar(size=size, begin=begin, end=end, width=width)
    console.print(bar)
    stream.flush()

    output = raw.getvalue().decode(encoding)
    assert output.endswith("\n")
    line = output[:-1]
    assert line.isascii()
    assert set(line) <= {"#", " "}
    assert not (UNICODE_BLOCK_CHARS & set(line))
    assert len(line) == width
    assert cell_len(line) == width


def test_bar_legacy_windows_utf8_uses_ascii_and_preserves_style() -> None:
    """legacy_windows=True renders ASCII blocks even on UTF-8 streams and preserves style."""
    console = Console(
        file=io.StringIO(),
        width=60,
        legacy_windows=True,
        color_system="standard",
        _environ={},
    )
    assert console.options.ascii_only is False
    assert console.options.legacy_windows is True

    bar_begin = Bar(
        size=100, begin=11, end=62, width=50, color="green", bgcolor="black"
    )
    segments = list(console.render(bar_begin, console.options))
    assert len(segments) == 2
    assert segments[0].text == " " * 5 + "#" * 26 + " " * 19
    assert segments[0].style == bar_begin.style
    assert segments[1].text == "\n"

    bar_end = Bar(size=100, begin=12, end=57, width=50)
    line_end = _render_bar_str(bar_end, width=60, legacy_windows=True)[:-1]
    assert line_end == " " * 6 + "#" * 23 + " " * 21
    assert cell_len(line_end) == 50

    # Measurement is unaffected by legacy_windows or ascii_only
    utf8_console = Console(file=io.StringIO(), width=60, legacy_windows=False)
    gbk_stream = io.TextIOWrapper(io.BytesIO(), encoding="gbk", newline="\n")
    gbk_console = Console(file=gbk_stream, width=60, legacy_windows=False)
    for sample_bar, expected_measure in [
        (Bar(size=100, begin=11, end=62, width=50), (50, 50)),
        (Bar(size=100, begin=11, end=62, width=None), (4, 60)),
    ]:
        for c in (console, utf8_console, gbk_console):
            m = sample_bar.__rich_measure__(c, c.options)
            assert (m.minimum, m.maximum) == expected_measure

    # Direct ConsoleOptions override (encoding / legacy_windows) is honored
    gbk_opts = utf8_console.options.copy()
    gbk_opts.encoding = "gbk"
    assert gbk_opts.ascii_only is True
    gbk_segs = list(utf8_console.render(bar_begin, gbk_opts))
    assert gbk_segs[0].text == " " * 5 + "#" * 26 + " " * 19
    assert gbk_segs[0].style == bar_begin.style

    cp65001_opts = utf8_console.options.copy()
    cp65001_opts.encoding = "cp65001"
    assert cp65001_opts.ascii_only is False
    cp65001_segs = list(utf8_console.render(bar_begin, cp65001_opts))
    assert cp65001_segs[0].text == "     ▐" + "█" * 25 + " " * 19

    cp65001_legacy_opts = cp65001_opts.copy()
    cp65001_legacy_opts.legacy_windows = True
    cp65001_legacy_segs = list(utf8_console.render(bar_begin, cp65001_legacy_opts))
    assert cp65001_legacy_segs[0].text == " " * 5 + "#" * 26 + " " * 19


def test_bar_utf8_non_legacy_unchanged() -> None:
    """UTF-8 non-legacy consoles continue emitting full Unicode block elements."""
    out1 = _render_bar_encoded(
        Bar(size=100, begin=11, end=62, width=50),
        encoding="utf-8",
        width=60,
        legacy_windows=False,
    )
    assert out1 == "     ▐" + "█" * 25 + " " * 19 + "\n"

    out2 = _render_bar_encoded(
        Bar(size=100, begin=12, end=57, width=50),
        encoding="utf-8",
        width=60,
        legacy_windows=False,
    )
    assert out2 == "      " + "█" * 22 + "▌" + " " * 21 + "\n"

    assert BEGIN_BLOCK_ELEMENTS == ["█", "█", "█", "▐", "▐", "▐", "▕", "▕"]
    assert END_BLOCK_ELEMENTS == [" ", "▏", "▎", "▍", "▌", "▋", "▊", "▉"]
    assert FULL_BLOCK == "█"


def test_bar_ascii_subcell_rounding_symmetry_and_monotonicity() -> None:
    """ASCII fallback rounds half-filled cells (>= 4/8 -> '#', < 4/8 -> ' ') symmetrically and monotonically."""
    assert bar_module.ASCII_FULL_BLOCK == "#"
    assert len(bar_module.ASCII_BEGIN_BLOCK_ELEMENTS) == 8
    assert len(bar_module.ASCII_END_BLOCK_ELEMENTS) == 8
    for ch in (
        *bar_module.ASCII_BEGIN_BLOCK_ELEMENTS,
        *bar_module.ASCII_END_BLOCK_ELEMENTS,
        bar_module.ASCII_FULL_BLOCK,
    ):
        assert len(ch) == 1
        assert ch.isascii()
        assert cell_len(ch) == 1

    # Check every eighth at the start edge (k eighths empty => 8-k eighths filled)
    for k in range(8):
        line = _render_bar_encoded(
            Bar(size=80, begin=k, end=80, width=10),
            encoding="gbk",
            width=20,
        )[:-1]
        expected_first = "#" if k <= 4 else " "
        assert line == expected_first + "#" * 9

    # Check every eighth at the end edge (k eighths filled)
    for k in range(8):
        line = _render_bar_encoded(
            Bar(size=80, begin=0, end=8 + k, width=10),
            encoding="gbk",
            width=20,
        )[:-1]
        expected_second = "#" if k >= 4 else " "
        assert line == "#" + expected_second + " " * 8

    # Exact left/right mirror symmetry and monotonic fill counts across all 81 positions
    from_left_counts: list[int] = []
    from_right_counts: list[int] = []
    for k in range(81):
        left_line = _render_bar_encoded(
            Bar(size=80, begin=0, end=k, width=10),
            encoding="gbk",
            width=20,
        )[:-1]
        right_line = _render_bar_encoded(
            Bar(size=80, begin=80 - k, end=80, width=10),
            encoding="gbk",
            width=20,
        )[:-1]
        assert left_line == right_line[::-1]
        from_left_counts.append(left_line.count("#"))
        from_right_counts.append(right_line.count("#"))

    assert from_left_counts == sorted(from_left_counts)
    assert from_right_counts == sorted(from_right_counts)
    assert from_left_counts[0] == 0
    assert from_left_counts[-1] == 10


@pytest.mark.parametrize(
    "encoding,legacy_windows",
    [
        ("gbk", False),
        ("cp1252", False),
        ("ascii", False),
        ("utf-8", True),
        ("utf-8", False),
    ],
    ids=["gbk", "cp1252", "ascii", "utf8_legacy", "utf8"],
)
def test_bar_exact_width_invariant_across_widths_and_edge_cases(
    encoding: str,
    legacy_windows: bool,
) -> None:
    """Rendered bar always satisfies len(line) == cell_len(line) == width across widths 0..50 and edge cases."""
    is_ascii_mode = legacy_windows or encoding != "utf-8"

    # Sweep widths 0..50 with fractional begin/end pairs including same-cell, full, empty
    sample_ranges = [
        (0.0, 0.0),
        (0.0, 100.0),
        (0.0, 1.0),
        (99.0, 100.0),
        (11.0, 62.0),
        (12.0, 57.0),
        (33.3, 66.7),
        (49.1, 49.9),
        (-10.0, 120.0),
        (70.0, 30.0),
    ]
    for width in range(0, 51):
        for begin, end in sample_ranges:
            output = _render_bar_encoded(
                Bar(size=100, begin=begin, end=end, width=width),
                encoding=encoding,
                width=max(width, 10),
                legacy_windows=legacy_windows,
            )
            assert output.endswith("\n")
            line = output[:-1]
            assert len(line) == width
            assert cell_len(line) == width
            if is_ascii_mode:
                assert line.isascii()
                assert set(line) <= {"#", " "}

    # width=0, width=1 fractional edges, size=0, width=None, and width > max_width
    for bar, console_width, expected_width in [
        (Bar(size=100, begin=10, end=90, width=0), 20, 0),
        (Bar(size=100, begin=0, end=0, width=0), 20, 0),
        (Bar(size=1, begin=0.0, end=0.5, width=1), 20, 1),
        (Bar(size=1, begin=0.25, end=0.75, width=1), 20, 1),
        (Bar(size=1, begin=0.5, end=1.0, width=1), 20, 1),
        (Bar(size=0, begin=0, end=0, width=10), 20, 10),
        (Bar(size=0, begin=-5, end=5, width=10), 20, 10),
        (Bar(size=100, begin=11, end=62, width=None), 17, 17),
        (Bar(size=100, begin=11, end=62, width=40), 15, 15),
    ]:
        output = _render_bar_encoded(
            bar,
            encoding=encoding,
            width=console_width,
            legacy_windows=legacy_windows,
        )
        assert output.endswith("\n")
        line = output[:-1]
        assert len(line) == expected_width
        assert cell_len(line) == expected_width
        if is_ascii_mode:
            assert line.isascii()


@pytest.mark.parametrize(
    "encoding,legacy_windows",
    [
        ("gbk", False),
        ("cp936", False),
        ("utf-8", True),
        ("utf-8", False),
    ],
    ids=["gbk", "cp936", "utf8_legacy", "utf8"],
)
def test_bar_inside_chinese_table(encoding: str, legacy_windows: bool) -> None:
    """Bar inside a Chinese Table renders without UnicodeEncodeError and maintains exact row alignment."""
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, newline="\n")
    console = Console(
        file=stream,
        width=60,
        legacy_windows=legacy_windows,
        color_system=None,
        _environ={},
    )

    table = Table(title="系统资源监控")
    table.add_column("服务名称")
    table.add_column("负载区间")
    table.add_column("状态")
    table.add_row("网关服务", Bar(size=100, begin=11, end=62, width=20), "正常")
    table.add_row("推理引擎", Bar(size=100, begin=12, end=57, width=20), "繁忙")
    table.add_row("日志归档", Bar(size=100, begin=0, end=100), "满载")

    console.print(table)
    stream.flush()

    output = raw.getvalue().decode(encoding)
    for expected_label in (
        "系统资源监控",
        "网关服务",
        "推理引擎",
        "日志归档",
        "正常",
        "繁忙",
        "满载",
    ):
        assert expected_label in output

    lines = output.splitlines()
    assert lines[0].strip() == "系统资源监控"
    # Skip centered title line; verify all table border/content rows share exact cell width <= 60
    table_lines = lines[1:]
    assert len(table_lines) >= 5
    table_width = cell_len(table_lines[0])
    assert table_width <= 60
    assert all(cell_len(line) == table_width for line in table_lines)

    if encoding == "utf-8" and not legacy_windows:
        assert "█" in output
        assert "▐" in output
    else:
        assert "#" in output
        assert not (UNICODE_BLOCK_CHARS & set(output))
