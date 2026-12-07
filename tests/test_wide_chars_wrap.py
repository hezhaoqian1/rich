"""Regression tests for CJK soft-wrapping and full-width punctuation kinsoku (Design 2-Hybrid)."""

from __future__ import annotations

import io
import os
import re
import time
from typing import Literal

import pytest

import rich._wrap as rich_wrap
from rich import box
from rich._loop import loop_last
from rich._unicode_data._versions import VERSIONS
from rich._wrap import divide_line
from rich.cells import cell_len, chop_cells
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.segment import ControlType, Segment
from rich.style import Style
from rich.syntax import Syntax
from rich.table import Column, Table
from rich.text import Text

_FORBIDDEN_LINE_START = frozenset("，。！？；：、）】》」』〕〗〉｝］")
_FORBIDDEN_LINE_END = frozenset("（【《「『〔〖〈｛［")


def _make_console(width: int = 80) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=40,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system=None,
        markup=False,
        highlight=False,
        _environ={},
    )


def _slice_by_breaks(text: str, breaks: list[int]) -> list[str]:
    offsets = [0, *breaks, len(text)]
    return [text[start:end] for start, end in zip(offsets, offsets[1:])]


def _assert_strictly_monotonic(breaks: list[int], text_len: int) -> None:
    prev = 0
    for offset in breaks:
        assert prev < offset < text_len, f"Non-monotonic break {offset} after {prev}"
        prev = offset


def test_table_80col_wraps_spaceless_cjk_rows_without_truncation() -> None:
    """Default Table (no_wrap=False, overflow='ellipsis') wraps space-less CJK rows cleanly."""
    rows = [
        (
            "01",
            "OrderService",
            "RETRY",
            "状态=ℹ️，正在重试（含中文：已切换至备节点，请核查！）",
        ),
        (
            "02",
            "BillingSync",
            "SYNC",
            "账单校验已完成，正在同步北京主备节点（编号#09），请稍候！",
        ),
        (
            "03",
            "CanaryDeploy",
            "OK",
            "灰度发布v2.1已完成全量流量切换至华东A区，监控指标均正常！",
        ),
    ]
    console = _make_console(width=80)
    table = Table(box=box.SQUARE, expand=True)
    table.add_column("ID", no_wrap=True)
    table.add_column("服务名称", no_wrap=True)
    table.add_column("状态", no_wrap=True)
    table.add_column("详情说明")
    for row in rows:
        table.add_row(*row)

    console.print(table)
    output = console.export_text(styles=False)
    rendered_lines = output.splitlines()

    # Exact 80-column rectangular border alignment.
    assert {cell_len(line) for line in rendered_lines} == {80}
    # Zero ellipsis truncation in wrapped CJK rows.
    assert "…" not in output

    # Extract content lines (between header divider and bottom border).
    content_lines = rendered_lines[3:-1]
    assert len(content_lines) > len(rows)

    # Reconstruct each row's wrapped 4th column and check kinsoku & completeness.
    grouped_details: list[list[str]] = []
    for line in content_lines:
        parts = line.split("│")
        row_id = parts[1].strip()
        detail_piece = parts[4].strip()
        if row_id:
            grouped_details.append([detail_piece])
        else:
            grouped_details[-1].append(detail_piece)

    assert len(grouped_details) == len(rows)
    for (_row_id, _svc, _st, expected_detail), pieces in zip(rows, grouped_details):
        assert len(pieces) >= 2
        assert "".join(pieces) == expected_detail
        for piece in pieces:
            assert piece[0] not in _FORBIDDEN_LINE_START
            assert piece[-1] not in _FORBIDDEN_LINE_END


def test_table_explicit_no_wrap_still_truncates_with_ellipsis() -> None:
    """Explicit no_wrap=True columns still truncate to a single line with an ellipsis."""
    console = _make_console(width=40)
    table = Table(box=box.SQUARE, expand=True)
    table.add_column("ID", no_wrap=True)
    table.add_column("详情", no_wrap=True)
    table.add_row("01", "状态=ℹ️，正在重试（含中文：已切换至备节点，请核查！）")

    console.print(table)
    output = console.export_text(styles=False)
    rendered_lines = output.splitlines()

    assert {cell_len(line) for line in rendered_lines} == {40}
    # Header (top, header, divider) + 1 single body row + bottom border = 5 lines.
    assert len(rendered_lines) == 5
    body_detail = rendered_lines[3].split("│")[2].strip()
    assert body_detail.endswith("…")


@pytest.mark.parametrize(
    "sample",
    [
        "状态=ℹ️，正在重试（含中文：已切换至备节点，请核查！）",
        "账单校验已完成，正在同步北京主备节点（编号#09），请稍候！",
        "灰度发布v2.1已完成全量流量切换至华东A区，监控指标均正常！",
        "【公告】系统将于今日维护，详情见《运维手册》「第三章」；如有疑问，请联系客服！",
    ],
)
@pytest.mark.parametrize("width", [10, 12, 16, 19, 20, 22, 25, 26, 30, 34])
def test_console_print_and_panel_kinsoku_no_forbidden_edges(
    sample: str, width: int
) -> None:
    """Console.print and Panel (fold=True) enforce kinsoku with zero data loss."""
    console = _make_console(width=width)
    console.print(sample)
    lines = console.export_text(styles=False).splitlines()

    assert "".join(lines) == sample
    for line in lines:
        assert cell_len(line) <= width
        assert line[0] not in _FORBIDDEN_LINE_START
        assert line[-1] not in _FORBIDDEN_LINE_END

    panel_width = width + 4
    panel_console = _make_console(width=panel_width)
    panel_console.print(Panel(sample, box=box.SQUARE))
    panel_lines = panel_console.export_text(styles=False).splitlines()
    assert {cell_len(line) for line in panel_lines} == {panel_width}
    inner_lines = [line[2:-2].rstrip() for line in panel_lines[1:-1]]
    assert "".join(inner_lines) == sample
    for inner in inner_lines:
        assert inner[0] not in _FORBIDDEN_LINE_START
        assert inner[-1] not in _FORBIDDEN_LINE_END


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_mixed_cjk_english_keeps_ascii_identifiers_intact(
    overflow: str,
) -> None:
    """Mixed CJK+English keeps OrderService, 12ms, and QPS3200 intact at widths 16 and 26."""
    sample = "订单中心OrderService延迟12ms，QPS3200！"
    console = _make_console(width=40)

    lines_16 = [
        line.plain
        for line in Text(sample).wrap(
            console,
            16,
            overflow="fold" if overflow == "fold" else "ellipsis",
        )
    ]
    assert lines_16 == [
        "订单中心",
        "OrderService延迟",
        "12ms，QPS3200！",
    ]
    for line in lines_16:
        assert cell_len(line) <= 16

    lines_26 = [
        line.plain
        for line in Text(sample).wrap(
            console,
            26,
            overflow="fold" if overflow == "fold" else "ellipsis",
        )
    ]
    assert lines_26 == [
        "订单中心OrderService延迟",
        "12ms，QPS3200！",
    ]
    for line in lines_26:
        assert cell_len(line) <= 26


def test_space_delimited_cjk_tokens_that_fit_preserve_word_boundaries() -> None:
    """Space-delimited CJK/Korean tokens fitting within width stay unbroken at spaces."""
    console = _make_console(width=20)
    korean = "한국어 어절 단위 줄바꿈 테스트"
    lines = [line.plain for line in Text(korean).wrap(console, 14)]
    assert lines == ["한국어 어절 ", "단위 줄바꿈 ", "테스트"]

    # Long CJK token preceded/followed by ASCII words packs naturally across boundaries.
    mixed = "Err: 中文测试很长的一句话 ok"
    mixed_lines = [
        line.plain for line in Text(mixed).wrap(console, 12, overflow="ellipsis")
    ]
    assert mixed_lines == ["Err: 中文测", "试很长的一句", "话 ok"]


@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("width", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "sample",
    [
        "。。。。。。",
        "（（（（（（",
        "（中文）",
        "状态=ℹ️，正在重试",
    ],
)
def test_degenerate_narrow_widths_and_repeated_punctuation(
    sample: str, width: int, fold: bool
) -> None:
    """Narrow widths and repeated punctuation wrap monotonically with zero hangs or crashes."""
    breaks = divide_line(sample, width, fold=fold)
    _assert_strictly_monotonic(breaks, len(sample))
    slices = _slice_by_breaks(sample, breaks)
    assert "".join(slices) == sample
    assert all(len(part) > 0 for part in slices)
    if fold and width >= 2:
        assert all(cell_len(part) <= width for part in slices)
    if sample in ("。。。。。。", "（（（（（（") and width >= 2:
        assert all(cell_len(part) <= width for part in slices)


def test_zero_and_negative_width_guard() -> None:
    """Non-positive widths return no breaks cleanly without crashing."""
    assert divide_line("中文测试很长的一句话", 0, fold=True) == []
    assert divide_line("中文测试很长的一句话", 0, fold=False) == []
    assert divide_line("中文测试很长的一句话", -5, fold=True) == []
    assert divide_line("中文测试很长的一句话", -5, fold=False) == []


def test_oversized_english_with_cjk_punctuation_fold_vs_ellipsis() -> None:
    """Oversized mixed units relax kinsoku when pieces fit, or ellipsize like English otherwise."""
    console = _make_console(width=20)

    # "OrderService，" at width=12: OrderService(12) + ，(2) both fit when relaxing kinsoku.
    assert [
        line.plain
        for line in Text("OrderService，").wrap(console, 12, overflow="ellipsis")
    ] == ["OrderService", "，"]
    assert [
        line.plain for line in Text("OrderService，").wrap(console, 12, overflow="fold")
    ] == ["OrderService", "，"]

    # "（OrderService）" at width=12 under fold=False relaxes cleanly to 3 fitting pieces.
    assert [
        line.plain
        for line in Text("（OrderService）").wrap(console, 12, overflow="ellipsis")
    ] == ["（", "OrderService", "）"]

    # "VeryLongEnglishIdentifier，" at width=12: English piece > 12 -> ellipsizes identically to English.
    assert [
        line.plain
        for line in Text("VeryLongEnglishIdentifier，").wrap(
            console, 12, overflow="ellipsis"
        )
    ] == ["VeryLongEng…"]
    assert [
        line.plain
        for line in Text("VeryLongEnglishIdentifier，").wrap(
            console, 12, overflow="fold"
        )
    ] == ["VeryLongEngl", "ishIdentifie", "r，"]

    # Oversized English embedded in CJK ellipsizes on its own line while surrounding CJK wraps.
    assert [
        line.plain
        for line in Text("中文VeryLongEnglishIdentifier，中文").wrap(
            console, 12, overflow="ellipsis"
        )
    ] == ["中文", "VeryLongEng…", "中文"]


@pytest.mark.parametrize("fold", [False, True])
def test_leading_indentation_preserved_on_long_cjk_lines(fold: bool) -> None:
    """Leading indentation on token 0 is preserved without overflowing line 0."""
    sample = "  状态=ℹ️，正在重试（含中文：已切换至备节点，请核查！）"
    console = _make_console(width=24)
    lines = [
        line.plain
        for line in Text(sample).wrap(
            console, 16, overflow="fold" if fold else "ellipsis"
        )
    ]
    assert lines[0].startswith("  ")
    assert "".join(lines) == sample
    assert all(cell_len(line) <= 16 for line in lines)
    for line in lines:
        stripped = line.lstrip()
        assert stripped[0] not in _FORBIDDEN_LINE_START
        assert stripped[-1] not in _FORBIDDEN_LINE_END

    # Wide leading spaces exceeding width under fold=True must not overflow line 0.
    wide_indent = "      中文测试很长"
    wide_breaks = divide_line(wide_indent, 4, fold=True)
    _assert_strictly_monotonic(wide_breaks, len(wide_indent))
    wide_slices = _slice_by_breaks(wide_indent, wide_breaks)
    assert "".join(wide_slices) == wide_indent
    assert all(cell_len(part) <= 4 for part in wide_slices)

    # Fullwidth space indentation and leading zero-width joiner never break invariants.
    fw_indent = "\u3000中文测试很长"
    fw_breaks = divide_line(fw_indent, 6, fold=fold)
    _assert_strictly_monotonic(fw_breaks, len(fw_indent))
    fw_slices = _slice_by_breaks(fw_indent, fw_breaks)
    assert fw_slices[0].startswith("\u3000")
    assert "".join(fw_slices) == fw_indent

    zwj_leading = "\u200d中文测试很长"
    zwj_breaks = divide_line(zwj_leading, 4, fold=fold)
    _assert_strictly_monotonic(zwj_breaks, len(zwj_leading))
    zwj_slices = _slice_by_breaks(zwj_leading, zwj_breaks)
    assert zwj_slices[0].startswith("\u200d中")
    assert "".join(zwj_slices) == zwj_leading


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_emoji_zwj_vs16_skintone_ri_graphemes_preserved_all_versions(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """ZWJ, VS16, skin-tone, regional-indicator, and keycap graphemes never split across all 21 Unicode versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    sample = "热度❤\u200d🔥，团队👨\u200d👩\u200d👧\u200d👦，地区🇨🇳，点赞👍🏽，编号1\ufe0f\u20e3！"
    atomic_clusters = (
        "❤\u200d🔥",
        "👨\u200d👩\u200d👧\u200d👦",
        "🇨🇳",
        "👍🏽",
        "1\ufe0f\u20e3",
    )

    for width in (8, 12, 16, 20):
        for fold in (False, True):
            breaks = divide_line(sample, width, fold=fold)
            _assert_strictly_monotonic(breaks, len(sample))
            slices = _slice_by_breaks(sample, breaks)
            assert len(slices) >= 2
            assert "".join(slices) == sample
            for cluster in atomic_clusters:
                assert any(
                    cluster in piece for piece in slices
                ), f"Split {cluster!r} at width={width}, fold={fold}, unicode={unicode_version}: {slices!r}"
            for piece in slices:
                assert cell_len(piece) <= width
                assert piece[0] not in _FORBIDDEN_LINE_START
                assert piece[-1] not in _FORBIDDEN_LINE_END


def test_cjk_extensions_hangul_kana_and_sip_wrap_cleanly() -> None:
    """Hangul, Kana, and SIP CJK Ext-B ideographs soft-wrap with kinsoku."""
    samples = [
        "한국어텍스트줄바꿈테스트입니다，확인하세요！",
        "アプリケーションは1670万色を使用できます。",
        "𠀀𠀁𠀂𠀃𠀄，𠀅𠀆（𠀇𠀈）！",
    ]
    for sample in samples:
        for fold in (False, True):
            breaks = divide_line(sample, 10, fold=fold)
            _assert_strictly_monotonic(breaks, len(sample))
            slices = _slice_by_breaks(sample, breaks)
            assert "".join(slices) == sample
            for piece in slices:
                assert cell_len(piece) <= 10
                assert piece[0] not in _FORBIDDEN_LINE_START
                assert piece[-1] not in _FORBIDDEN_LINE_END


def test_pure_ascii_divide_line_parity() -> None:
    """Pure-ASCII strings preserve exact existing divide_line behavior."""
    paragraph = "The quick brown fox jumps over the lazy dog."
    assert divide_line(paragraph, 15, fold=True) == [16, 31]
    assert divide_line(paragraph, 15, fold=False) == [16, 31]

    oversized = "XX 12345678912"
    assert divide_line(oversized, 4, fold=True) == [3, 7, 11]
    assert divide_line(oversized, 4, fold=False) == [3]

    url = "see https://example.com/very/long/path/segment?a=1&b=2 now"
    assert divide_line(url, 12, fold=True) == [4, 16, 28, 40, 52]
    assert divide_line(url, 12, fold=False) == [4, 55]

    indented = "  hello world"
    assert divide_line(indented, 8, fold=True) == [8]
    assert divide_line(indented, 8, fold=False) == [8]

    bigword = "bigword" * 5
    assert divide_line(bigword, 10, fold=True) == [10, 20, 30]
    assert divide_line(bigword, 10, fold=False) == []


@pytest.mark.parametrize("overflow", ["ellipsis", "fold"])
def test_cjk_closing_punct_bridge_breaks_before_ascii_and_emoji(
    overflow: Literal["ellipsis", "fold"],
) -> None:
    """CJK + non-CJK closing punctuation breaks cleanly before following ASCII/emoji."""
    console = _make_console(width=40)

    assert [
        line.plain
        for line in Text("服务状态:OrderService，正在重试").wrap(
            console, 14, overflow=overflow
        )
    ] == ["服务状态:", "OrderService，", "正在重试"]

    assert [
        line.plain
        for line in Text("节点异常,OrderService重启").wrap(
            console, 16, overflow=overflow
        )
    ] == ["节点异常,", "OrderService重启"]

    assert [
        line.plain
        for line in Text("节点“北京”OrderService超时").wrap(
            console, 16, overflow=overflow
        )
    ] == ["节点“北京”", "OrderService超时"]
    assert [
        line.plain
        for line in Text("节点“北京”OrderService超时").wrap(
            console, 14, overflow=overflow
        )
    ] == ["节点“北京”", "OrderService超", "时"]

    assert [
        line.plain
        for line in Text("中文——OrderService同步中").wrap(
            console, 16, overflow=overflow
        )
    ] == ["中文——", "OrderService同步", "中"]
    assert [
        line.plain
        for line in Text("中文——OrderService同步中").wrap(
            console, 14, overflow=overflow
        )
    ] == ["中文——", "OrderService同", "步中"]

    assert [
        line.plain
        for line in Text("请稍候……OrderService重启中").wrap(
            console, 16, overflow=overflow
        )
    ] == ["请稍候……", "OrderService重启", "中"]
    assert [
        line.plain
        for line in Text("请稍候……OrderService重启中").wrap(
            console, 14, overflow=overflow
        )
    ] == ["请稍候……", "OrderService重", "启中"]

    assert [
        line.plain
        for line in Text("服务状态:ℹ️，正在重试").wrap(console, 12, overflow=overflow)
    ] == ["服务状态:", "ℹ️，正在重试"]
    assert [
        line.plain
        for line in Text("服务状态:ℹ️，正在重试").wrap(console, 10, overflow=overflow)
    ] == ["服务状态:", "ℹ️，正在重", "试"]

    # Adjacent Chinese smart quotes and middle-dot / single-quote closing punct.
    assert [
        line.plain
        for line in Text("节点“北京”“上海”超时").wrap(console, 12, overflow=overflow)
    ] == ["节点“北京”", "“上海”超时"]
    assert [
        line.plain
        for line in Text("节点‘北京’OrderService超时").wrap(
            console, 16, overflow=overflow
        )
    ] == ["节点‘北京’", "OrderService超时"]
    assert [
        line.plain
        for line in Text("模块·OrderService重启").wrap(console, 14, overflow=overflow)
    ] == ["模块·", "OrderService重", "启"]


@pytest.mark.parametrize("overflow", ["ellipsis", "fold"])
def test_ascii_before_opening_punct_and_cjk_breaks_before_opening_punct(
    overflow: Literal["ellipsis", "fold"],
) -> None:
    """ASCII token + non-CJK opening punct + CJK breaks cleanly before the opening punct."""
    console = _make_console(width=40)

    assert [
        line.plain
        for line in Text("调用OrderService“中文说明”").wrap(
            console, 14, overflow=overflow
        )
    ] == ["调用", "OrderService", "“中文说明”"]

    assert [
        line.plain
        for line in Text("调用OrderService(中文说明)").wrap(
            console, 14, overflow=overflow
        )
    ] == ["调用", "OrderService", "(中文说明)"]

    assert [
        line.plain
        for line in Text("调用OrderService‘中文说明’").wrap(
            console, 14, overflow=overflow
        )
    ] == ["调用", "OrderService", "‘中文说明’"]
    assert [
        line.plain
        for line in Text("调用OrderService[中文说明]").wrap(
            console, 14, overflow=overflow
        )
    ] == ["调用", "OrderService", "[中文说明]"]
    assert [
        line.plain
        for line in Text("调用OrderService{中文说明}").wrap(
            console, 14, overflow=overflow
        )
    ] == ["调用", "OrderService", "{中文说明}"]

    # Nested opening punctuation before CJK stays grouped with the CJK span.
    assert [
        line.plain
        for line in Text("调用OrderService(“中文说明”)").wrap(
            console, 14, overflow=overflow
        )
    ] == ["调用", "OrderService", "(“中文说明”)"]
    assert [
        line.plain
        for line in Text("调用OrderService((中文说明))").wrap(
            console, 14, overflow=overflow
        )
    ] == ["调用", "OrderService", "((中文说明))"]
    assert [
        line.plain
        for line in Text("调用OrderService(【English】)").wrap(
            console, 14, overflow=overflow
        )
    ] == ["调用", "OrderService", "(【English】)"]

    # ASCII + closing punct + opening punct + CJK keeps closing punct on ASCII and opening on CJK.
    assert [
        line.plain
        for line in Text("调用OrderService:(中文说明)").wrap(
            console, 14, overflow=overflow
        )
    ] == ["调用", "OrderService:", "(中文说明)"]

    # Both opening and closing bridges around parenthesized CJK between ASCII tokens.
    assert [
        line.plain
        for line in Text("OrderService(中文)MoreAscii").wrap(
            console, 14, overflow=overflow
        )
    ] == ["OrderService", "(中文)", "MoreAscii"]


@pytest.mark.parametrize("overflow", ["ellipsis", "fold"])
def test_ascii_punctuation_tokens_remain_unbroken_in_cjk_context(
    overflow: Literal["ellipsis", "fold"],
) -> None:
    """Version numbers, timestamps, URLs, function calls, and comma pairs stay intact."""
    console = _make_console(width=40)

    assert [
        line.plain
        for line in Text("灰度发布v2.1已完成").wrap(console, 10, overflow=overflow)
    ] == ["灰度发布", "v2.1已完成"]

    assert [
        line.plain
        for line in Text("会议将于12:30开始").wrap(console, 10, overflow=overflow)
    ] == ["会议将于", "12:30开始"]

    assert [
        line.plain
        for line in Text("详情见https://example.com文档").wrap(
            console, 20, overflow=overflow
        )
    ] == ["详情见", "https://example.com", "文档"]

    assert [
        line.plain
        for line in Text("调用func(x)返回结果").wrap(console, 10, overflow=overflow)
    ] == ["调用", "func(x)返", "回结果"]

    assert [
        line.plain
        for line in Text("调用foo(bar)完成").wrap(console, 10, overflow=overflow)
    ] == ["调用", "foo(bar)完", "成"]

    assert [
        line.plain
        for line in Text("参数a,b校验通过").wrap(console, 6, overflow=overflow)
    ] == ["参数", "a,b校", "验通过"]

    assert [
        line.plain
        for line in Text("调用foo((x))完成").wrap(console, 10, overflow=overflow)
    ] == ["调用", "foo((x))完", "成"]

    assert [
        line.plain for line in Text("调用foo()完成").wrap(console, 8, overflow=overflow)
    ] == ["调用", "foo()完", "成"]


def test_relaxed_cjk_pieces_and_narrow_closing_punct_consistency() -> None:
    """Oversized CJK-attached non-CJK closing punctuation wraps consistently under fold=False."""
    console = _make_console(width=20)

    assert [
        line.plain
        for line in Text("OrderService，”””").wrap(console, 12, overflow="ellipsis")
    ] == ["OrderService", "，”””"]

    assert [
        line.plain for line in Text("“中””””").wrap(console, 3, overflow="ellipsis")
    ] == ["“中", "”””", "”"]

    assert [
        line.plain for line in Text("中…………").wrap(console, 3, overflow="ellipsis")
    ] == ["中…", "………"]

    assert [
        line.plain for line in Text("中……………").wrap(console, 3, overflow="ellipsis")
    ] == ["中…", "………", "…"]

    assert [
        line.plain for line in Text("态:").wrap(console, 2, overflow="ellipsis")
    ] == ["态", ":"]

    # Repeated opening punctuation before CJK vs ASCII stays linear and monotonic.
    cjk_open_run = "OrderService" + "(" * 500 + "中文"
    cjk_breaks = divide_line(cjk_open_run, 14, fold=True)
    _assert_strictly_monotonic(cjk_breaks, len(cjk_open_run))
    assert cjk_breaks[0] == len("OrderService")

    ascii_open_run = "OrderService" + "(" * 500 + "abc中文"
    ascii_breaks = divide_line(ascii_open_run, 14, fold=False)
    _assert_strictly_monotonic(ascii_breaks, len(ascii_open_run))
    assert ascii_breaks == [len("OrderService" + "(" * 500 + "abc")]


@pytest.mark.parametrize(
    ("overflow", "expected_cell"),
    [
        ("ellipsis", " … "),
        ("crop", "   "),
    ],
)
def test_table_60col_collapsed_width_1_cjk_column_stays_single_line(
    overflow: Literal["ellipsis", "crop"],
    expected_cell: str,
) -> None:
    """A 60-col Table column collapsing to inner_width==1 must not explode CJK into vertical lines."""
    console = _make_console(width=60)
    table = Table(box=box.SQUARE, expand=True)
    table.add_column("服务名称", no_wrap=True)
    table.add_column("实例节点", no_wrap=True)
    table.add_column("当前状态", no_wrap=True)
    table.add_column("备注说明", overflow=overflow)
    table.add_row(
        "order-gateway1",
        "prod-cn-east-01.internal",
        "READY",
        "主节点承载全部实时交易流量",
    )

    console.print(table)
    rendered_lines = console.export_text(styles=False).splitlines()

    assert {cell_len(line) for line in rendered_lines} == {60}
    # Top border + 1-line header + divider + 1-line body row + bottom border = 5 lines
    # (NOT 4 header lines + 12 body lines).
    assert len(rendered_lines) == 5
    header_col4 = rendered_lines[1].split("│")[4]
    body_col4 = rendered_lines[3].split("│")[4]
    assert header_col4 == expected_cell
    assert body_col4 == expected_cell

    # Parity with ASCII and pure-emoji cells in the same width-1 collapsed column.
    if overflow == "ellipsis":
        for sample in ("HandlesAllRealtimeTraffic", "🚀🔥✨"):
            parity_console = _make_console(width=60)
            parity_table = Table(box=box.SQUARE, expand=True)
            parity_table.add_column("服务名称", no_wrap=True)
            parity_table.add_column("实例节点", no_wrap=True)
            parity_table.add_column("当前状态", no_wrap=True)
            parity_table.add_column("备注说明")
            parity_table.add_row(
                "order-gateway1",
                "prod-cn-east-01.internal",
                "READY",
                sample,
            )
            parity_console.print(parity_table)
            parity_lines = parity_console.export_text(styles=False).splitlines()
            assert len(parity_lines) == 5
            assert parity_lines[1].split("│")[4] == " … "
            assert parity_lines[3].split("│")[4] == " … "


def test_progress_80col_collapsed_width_1_cjk_description_stays_single_line() -> None:
    """An 80-col Progress bar whose CJK TextColumn collapses to width 1 stays on 1 single line."""
    console = _make_console(width=80)
    progress = Progress(
        SpinnerColumn("earth"),
        TextColumn(
            "[progress.description]{task.description}",
            table_column=Column(ratio=1),
        ),
        BarColumn(),
        TaskProgressColumn(),
        DownloadColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        expand=True,
        get_time=lambda: 0.0,
    )
    progress.add_task(
        "正在下载大模型权重文件",
        total=100 * 1024 * 1024,
        completed=50 * 1024 * 1024,
    )

    console.print(progress.get_renderable())
    rendered_lines = console.export_text(styles=False).splitlines()

    # Stays on 1 single line with a single ellipsis (NOT 11 vertical lines of "…").
    assert len(rendered_lines) == 1
    assert cell_len(rendered_lines[0]) == 80
    assert rendered_lines[0].count("…") == 1


def test_width_1_cjk_divide_line_and_wrap_parity_fold_vs_no_fold() -> None:
    """At width=1, fold=False stays single-line like ASCII/emoji while fold=True folds cleanly."""
    console = _make_console(width=20)
    cjk = "主节点承载全部实时交易流量"
    ascii_word = "HandlesAllRealtimeTraffic"
    emoji_word = "🚀🔥✨"

    # Pure CJK, ASCII, and pure emoji all stay on 1 line at width=1 with fold=False.
    assert divide_line(cjk, 1, fold=False) == []
    assert divide_line(ascii_word, 1, fold=False) == []
    assert divide_line(emoji_word, 1, fold=False) == []

    for sample in (cjk, ascii_word, emoji_word):
        assert [
            line.plain for line in Text(sample).wrap(console, 1, overflow="ellipsis")
        ] == ["…"]
    assert [line.plain for line in Text(cjk).wrap(console, 1, overflow="crop")] == [" "]
    assert [
        line.plain for line in Text(emoji_word).wrap(console, 1, overflow="crop")
    ] == [" "]

    # fold=True at width=1 still folds each grapheme cleanly.
    assert divide_line(cjk, 1, fold=True) == list(range(1, len(cjk)))
    assert [line.plain for line in Text(cjk).wrap(console, 1, overflow="fold")] == [
        " "
    ] * len(cjk)
    assert [
        line.plain for line in Text(emoji_word).wrap(console, 1, overflow="fold")
    ] == [" "] * len(emoji_word)

    # Single-word mixed CJK+ASCII stays single-line under fold=False, matching ASCII.
    assert divide_line("服务abc123", 1, fold=False) == []
    assert [
        line.plain for line in Text("服务abc123").wrap(console, 1, overflow="ellipsis")
    ] == ["…"]
    assert [
        line.plain for line in Text("服务abc123").wrap(console, 1, overflow="crop")
    ] == [" "]

    assert divide_line("a服务", 1, fold=False) == []
    assert [
        line.plain for line in Text("a服务").wrap(console, 1, overflow="ellipsis")
    ] == ["…"]
    assert [line.plain for line in Text("a服务").wrap(console, 1, overflow="crop")] == [
        "a"
    ]
    assert [
        line.plain for line in Text("abcdef").wrap(console, 1, overflow="ellipsis")
    ] == ["…"]
    assert [
        line.plain for line in Text("abcdef").wrap(console, 1, overflow="crop")
    ] == ["a"]
    assert divide_line("a服务", 1, fold=True) == [1, 2]
    assert [line.plain for line in Text("a服务").wrap(console, 1, overflow="fold")] == [
        "a",
        " ",
        " ",
    ]

    # Multi-word CJK matches ASCII and emoji word-boundary behavior at width=1.
    assert divide_line("a 中文", 1, fold=False) == [2]
    assert divide_line("a abc", 1, fold=False) == [2]
    assert divide_line("a 🚀🔥", 1, fold=False) == [2]
    assert [
        line.plain for line in Text("a 中文").wrap(console, 1, overflow="ellipsis")
    ] == ["a", "…"]
    assert [
        line.plain for line in Text("a 中文").wrap(console, 1, overflow="crop")
    ] == ["a", " "]
    assert [
        line.plain for line in Text("a abc").wrap(console, 1, overflow="ellipsis")
    ] == ["a", "…"]
    assert [
        line.plain for line in Text("a 🚀🔥").wrap(console, 1, overflow="ellipsis")
    ] == ["a", "…"]
    assert divide_line("a 中文", 1, fold=True) == [2, 3]
    assert [
        line.plain for line in Text("a 中文").wrap(console, 1, overflow="fold")
    ] == ["a", " ", " "]

    assert divide_line("中文 a", 1, fold=False) == [3]
    assert [
        line.plain for line in Text("中文 a").wrap(console, 1, overflow="ellipsis")
    ] == ["…", "a"]
    assert [
        line.plain for line in Text("abc a").wrap(console, 1, overflow="ellipsis")
    ] == ["…", "a"]

    assert divide_line("中文 测试", 1, fold=False) == [3]
    assert [
        line.plain for line in Text("中文 测试").wrap(console, 1, overflow="ellipsis")
    ] == ["…", "…"]
    assert [
        line.plain for line in Text("abc def").wrap(console, 1, overflow="ellipsis")
    ] == ["…", "…"]

    # Leading spaces on oversized CJK word stay single-line under fold=False, matching ASCII.
    assert divide_line("  中文", 1, fold=False) == []
    assert [
        line.plain for line in Text("  中文").wrap(console, 1, overflow="ellipsis")
    ] == ["…"]
    assert [
        line.plain for line in Text("  abcdef").wrap(console, 1, overflow="ellipsis")
    ] == ["…"]

    # Contrast: at width=2, 2-cell CJK glyphs DO fit and still soft-wrap cleanly with fold=False.
    assert [
        line.plain for line in Text("主节点").wrap(console, 2, overflow="ellipsis")
    ] == ["主", "节", "点"]


def test_indented_mixed_cjk_lines_preserve_leading_indent_without_blank_first_line() -> (
    None
):
    """Indented mixed CJK/ASCII lines keep leading indent attached to line 0 without a blank line."""
    console = _make_console(width=40)

    # Core reproductions: leading indent + English + fullwidth punctuation + CJK.
    assert [
        line.plain
        for line in Text("    OrderService，状态正常").wrap(
            console, 16, overflow="fold"
        )
    ] == ["    OrderService", "，状态正常"]
    assert [
        line.plain
        for line in Text("    OrderService，状态正常").wrap(
            console, 16, overflow="ellipsis"
        )
    ] == ["    OrderService", "，状态正常"]
    assert [
        line.plain
        for line in Text("    OrderService，状态正常").wrap(
            console, 15, overflow="fold"
        )
    ] == ["    OrderServic", "e，状态正常"]
    assert [
        line.plain
        for line in Text("    OrderService，状态正常").wrap(
            console, 15, overflow="ellipsis"
        )
    ] == ["    OrderServi…", "状态正常"]

    # Core reproductions: leading indent + oversized URL + CJK.
    assert [
        line.plain
        for line in Text("  https://example.com/docs/中文说明").wrap(
            console, 20, overflow="fold"
        )
    ] == ["  https://example.co", "m/docs/中文说明"]
    assert [
        line.plain
        for line in Text("  https://example.com/docs/中文说明").wrap(
            console, 20, overflow="ellipsis"
        )
    ] == ["  https://example.c…", "中文说明"]

    # Relaxed kinsoku with leading indent + opening fullwidth bracket + English.
    assert [
        line.plain
        for line in Text("  （OrderService）中文").wrap(
            console, 14, overflow="ellipsis"
        )
    ] == ["  （", "OrderService）", "中文"]

    # Full-width ideographic space (\u3000\u3000) indentation stays intact on line 0.
    assert [
        line.plain
        for line in Text("\u3000\u3000OrderService，状态正常").wrap(
            console, 16, overflow="fold"
        )
    ] == ["\u3000\u3000OrderService", "，状态正常"]
    assert [
        line.plain
        for line in Text("\u3000\u3000OrderService，状态正常").wrap(
            console, 16, overflow="ellipsis"
        )
    ] == ["\u3000\u3000OrderService", "，状态正常"]

    for fold in (False, True):
        fw_narrow = "\u3000\u3000中文测试"
        fw_breaks = divide_line(fw_narrow, 3, fold=fold)
        _assert_strictly_monotonic(fw_breaks, len(fw_narrow))
        fw_slices = _slice_by_breaks(fw_narrow, fw_breaks)
        assert "".join(fw_slices) == fw_narrow
        assert all(cell_len(part) <= 3 for part in fw_slices)

    # Leading indent wider than width stays bounded and preserves alignment with ASCII folding.
    wide_mixed = "       OrderService，状态正常"
    wide_mixed_lines = [
        line.plain for line in Text(wide_mixed).wrap(console, 4, overflow="fold")
    ]
    assert wide_mixed_lines == [
        "    ",
        "   O",
        "rder",
        "Serv",
        "ice",
        "，状",
        "态正",
        "常",
    ]
    assert all(cell_len(line) <= 4 for line in wide_mixed_lines)

    for ov in ("fold", "ellipsis"):
        wide_cjk_lines = [
            line.plain
            for line in Text("      中文").wrap(
                console, 4, overflow="fold" if ov == "fold" else "ellipsis"
            )
        ]
        assert wide_cjk_lines == ["    ", "  中", "文"]
        assert all(cell_len(line) <= 4 for line in wide_cjk_lines)

    assert [
        line.plain
        for line in Text("      OrderService，中文").wrap(
            console, 4, overflow="ellipsis"
        )
    ] == ["   …", "中文"]

    # Prior visible content before an oversized CJK/mixed word still breaks between words.
    assert [
        line.plain
        for line in Text("  a OrderService，中文").wrap(
            console, 16, overflow="ellipsis"
        )
    ] == ["  a ", "OrderService，中", "文"]


@pytest.mark.parametrize("overflow", ["ellipsis", "fold"])
def test_wide_emoji_graphemes_soft_wrap_without_premature_ellipsis(
    overflow: Literal["ellipsis", "fold"],
) -> None:
    """Wide (2-cell) emoji graphemes inside CJK prose soft-wrap cleanly under ellipsis and fold."""
    console = _make_console(width=40)

    # Core reproductions (inner width 12).
    assert [
        line.plain
        for line in Text("告警🔥OrderService延迟过高").wrap(
            console, 12, overflow=overflow
        )
    ] == ["告警🔥", "OrderService", "延迟过高"]
    assert [
        line.plain
        for line in Text("发布成功🚀🎉✅🔥💡🌟✨").wrap(console, 12, overflow=overflow)
    ] == ["发布成功🚀🎉", "✅🔥💡🌟✨"]
    assert [
        line.plain
        for line in Text("状态：🚀🎉✅🔥💡🌟✨🎯").wrap(console, 12, overflow=overflow)
    ] == ["状态：🚀🎉✅", "🔥💡🌟✨🎯"]

    # Emoji + kinsoku punctuation + ASCII boundaries.
    assert [
        line.plain
        for line in Text("告警🔥，OrderService恢复").wrap(
            console, 12, overflow=overflow
        )
    ] == ["告警🔥，", "OrderService", "恢复"]
    assert [
        line.plain
        for line in Text("OrderService(🔥告警)").wrap(console, 12, overflow=overflow)
    ] == ["OrderService", "(🔥告警)"]
    assert [
        line.plain
        for line in Text("告警🔥:OrderService").wrap(console, 12, overflow=overflow)
    ] == ["告警🔥:", "OrderService"]

    # Indented mixed emoji + ASCII + CJK (Bug A + Bug B interaction).
    assert [
        line.plain
        for line in Text("  🔥OrderService，状态正常").wrap(
            console, 14, overflow=overflow
        )
    ] == ["  🔥", "OrderService，", "状态正常"]
    assert [
        line.plain
        for line in Text("    OrderService🔥状态").wrap(console, 16, overflow=overflow)
    ] == ["    OrderService", "🔥状态"]


def test_wide_emoji_complex_clusters_table_and_non_wide_unicode_preservation() -> None:
    """CJK+complex 2-cell emoji wrap in Table without ellipsis while pure non-CJK emoji & 1-cell scripts keep upstream ellipsis."""
    console = _make_console(width=40)

    # Multi-codepoint 2-cell emoji inside CJK prose where cell_len(core) <= len(core).
    complex_samples: list[tuple[str, list[str]]] = [
        ("值班：" + "👩\u200d🔧" * 5, ["值班：" + "👩\u200d🔧" * 2, "👩\u200d🔧" * 3]),
        ("点赞：" + "👍🏽" * 5, ["点赞：" + "👍🏽" * 2, "👍🏽" * 3]),
        ("地区：🇨🇳🇺🇸🇯🇵🇬🇧🇫🇷🇩🇪", ["地区：🇨🇳🇺🇸", "🇯🇵🇬🇧🇫🇷🇩🇪"]),
        (
            "步骤：1\ufe0f\u20e32\ufe0f\u20e33\ufe0f\u20e34\ufe0f\u20e35\ufe0f\u20e36\ufe0f\u20e3",
            [
                "步骤：1\ufe0f\u20e32\ufe0f\u20e3",
                "3\ufe0f\u20e34\ufe0f\u20e35\ufe0f\u20e36\ufe0f\u20e3",
            ],
        ),
        ("红心：" + "❤\ufe0f" * 5, ["红心：" + "❤\ufe0f" * 2, "❤\ufe0f" * 3]),
    ]
    for sample, expected in complex_samples:
        for ov in ("ellipsis", "fold"):
            wrapped = [
                line.plain
                for line in Text(sample).wrap(
                    console, 10, overflow="ellipsis" if ov == "ellipsis" else "fold"
                )
            ]
            assert wrapped == expected
            assert all(cell_len(line) <= 10 for line in wrapped)

    # Real Table with default overflow='ellipsis' at inner width 12 wraps all 3 CJK+emoji rows cleanly.
    table_rows = [
        ("01", "告警🔥OrderService延迟过高"),
        ("02", "发布成功🚀🎉✅🔥💡🌟✨"),
        ("03", "状态：🚀🎉✅🔥💡🌟✨🎯"),
    ]
    # 1 (left border) + 4 (col1: " 01 ") + 1 (mid) + 14 (col2: 1+12+1) + 1 (right) = 21
    table_console = _make_console(width=21)
    table = Table(box=box.SQUARE, expand=True)
    table.add_column("ID", no_wrap=True, width=2)
    table.add_column("详情")
    for row_id, detail in table_rows:
        table.add_row(row_id, detail)

    table_console.print(table)
    table_output = table_console.export_text(styles=False)
    table_lines = table_output.splitlines()
    assert {cell_len(line) for line in table_lines} == {21}
    assert "…" not in table_output

    grouped: list[list[str]] = []
    for line in table_lines[3:-1]:
        parts = line.split("│")
        if parts[1].strip():
            grouped.append([parts[2].strip()])
        else:
            grouped[-1].append(parts[2].strip())
    assert ["".join(pieces) for pieces in grouped] == [d for _, d in table_rows]

    # Pure non-CJK emoji strings MUST preserve upstream fold=False / Table(overflow='ellipsis')
    # 1-line ellipsis behavior while still wrapping cleanly under fold=True.
    pure_emoji_cases: list[tuple[str, int, str, list[str]]] = [
        ("🇺🇸\u200d🇬🇧", 3, "🇺🇸\u200d…", ["🇺🇸\u200d", "🇬🇧"]),
        ("🚀🎉✅🔥💡🌟✨🎯", 12, "🚀🎉✅🔥💡 …", ["🚀🎉✅🔥💡🌟", "✨🎯"]),
        ("⭐⭐⭐⭐⭐", 6, "⭐⭐ …", ["⭐⭐⭐", "⭐⭐"]),
    ]
    for sample, width, expected_ellipsis, expected_fold in pure_emoji_cases:
        assert divide_line(sample, width, fold=False) == []
        assert [
            line.plain
            for line in Text(sample).wrap(console, width, overflow="ellipsis")
        ] == [expected_ellipsis]
        assert [
            line.plain for line in Text(sample).wrap(console, width, overflow="fold")
        ] == expected_fold

        bare_console = _make_console(width=20)
        bare_table = Table(
            width=width,
            show_header=False,
            show_edge=False,
            pad_edge=False,
            padding=(0, 0),
        )
        bare_table.add_column()
        bare_table.add_row(sample)
        bare_console.print(bare_table)
        assert bare_console.export_text(styles=False).splitlines() == [
            expected_ellipsis
        ]

    # 1-cell non-ASCII Unicode words MUST stay single-line ellipsized under fold=False.
    for narrow_word in (
        "cafécafécafécafé",
        "Приветмиртест",
        "αβγδεζηθικλμν",
        "เป็นเกมทดสอบยาว",
    ):
        assert divide_line(narrow_word, 8, fold=False) == []
        narrow_lines = [
            line.plain
            for line in Text(narrow_word).wrap(console, 8, overflow="ellipsis")
        ]
        assert len(narrow_lines) == 1
        assert narrow_lines[0].endswith("…")

    # Width=1 guard stays intact for pure wide emoji under fold=False.
    assert divide_line("🚀🎉✅🔥💡🌟✨🎯", 1, fold=False) == []
    assert [
        line.plain
        for line in Text("🚀🎉✅🔥💡🌟✨🎯").wrap(console, 1, overflow="ellipsis")
    ] == ["…"]


def test_oversized_bracketed_word_no_orphan_opening_bracket_under_ellipsis() -> None:
    """Oversized bracketed ASCII words avoid stranding orphan fullwidth opening brackets under fold=False."""
    console = _make_console(width=40)

    # Primary repro: flushing before '（' cannot keep '（' attached to 'PostgreSQL' at width=10,
    # so '（' stays with '使用' instead of sitting alone on its own orphan line.
    assert [
        line.plain
        for line in Text("使用（PostgreSQL）").wrap(console, 10, overflow="ellipsis")
    ] == ["使用（", "PostgreSQL", "）"]
    # Under fold=True, '（PostgreS' fits on the next line, so folding behavior stays unchanged.
    assert [
        line.plain
        for line in Text("使用（PostgreSQL）").wrap(console, 10, overflow="fold")
    ] == ["使用", "（PostgreS", "QL）"]

    # Control cases: when flushing DOES keep the opening bracket(s) attached to the following
    # word on the fresh line, kinsoku MUST still break before the opening bracket.
    assert [
        line.plain
        for line in Text("使用（TypeScript）").wrap(console, 12, overflow="ellipsis")
    ] == ["使用", "（TypeScript", "）"]
    assert [
        line.plain
        for line in Text("中文（《ABC》）").wrap(console, 10, overflow="ellipsis")
    ] == ["中文", "（《ABC》", "）"]
    assert [
        line.plain
        for line in Text("中文（《ABC》）").wrap(console, 7, overflow="ellipsis")
    ] == ["中文", "（《ABC", "》）"]

    # Book-title brackets with trailing CJK text.
    assert [
        line.plain
        for line in Text("中文《TypeScript》测试").wrap(
            console, 10, overflow="ellipsis"
        )
    ] == ["中文《", "TypeScript", "》测试"]
    assert [
        line.plain
        for line in Text("中文《TypeScript》测试").wrap(
            console, 12, overflow="ellipsis"
        )
    ] == ["中文", "《TypeScript", "》测试"]

    # Nested opening brackets across widths 10/11/12/14.
    assert [
        line.plain
        for line in Text("使用（《PostgreSQL》）").wrap(
            console, 10, overflow="ellipsis"
        )
    ] == ["使用（《", "PostgreSQL", "》）"]
    assert [
        line.plain
        for line in Text("使用（《PostgreSQL》）").wrap(
            console, 11, overflow="ellipsis"
        )
    ] == ["使用（《", "PostgreSQL", "》）"]
    assert [
        line.plain
        for line in Text("使用（《PostgreSQL》）").wrap(
            console, 12, overflow="ellipsis"
        )
    ] == ["使用（《", "PostgreSQL》", "）"]
    assert [
        line.plain
        for line in Text("使用（《PostgreSQL》）").wrap(
            console, 14, overflow="ellipsis"
        )
    ] == ["使用", "（《PostgreSQL", "》）"]

    # When only part of a nested opening-bracket run fits on line 0, flush the full run together
    # rather than tearing '（' away from '《' while still stranding '《'.
    assert [
        line.plain
        for line in Text("使用测试（《PostgreSQL》）").wrap(
            console, 10, overflow="ellipsis"
        )
    ] == ["使用测试", "（《", "PostgreSQL", "》）"]
    assert [
        line.plain
        for line in Text("使用测试（《PostgreSQL》）").wrap(
            console, 12, overflow="ellipsis"
        )
    ] == ["使用测试（《", "PostgreSQL》", "）"]
    assert [
        line.plain
        for line in Text("使用测试（PostgreSQL）").wrap(
            console, 10, overflow="ellipsis"
        )
    ] == ["使用测试（", "PostgreSQL", "）"]
    assert [
        line.plain
        for line in Text("使用测试测（PostgreSQL）").wrap(
            console, 10, overflow="ellipsis"
        )
    ] == ["使用测试测", "（", "PostgreSQL", "）"]

    # Preceding space-delimited word and consecutive bracketed words.
    assert [
        line.plain
        for line in Text("abc （PostgreSQL）").wrap(console, 10, overflow="ellipsis")
    ] == ["abc （", "PostgreSQL", "）"]
    assert [
        line.plain
        for line in Text("abc （TypeScript）").wrap(console, 12, overflow="ellipsis")
    ] == ["abc ", "（TypeScript", "）"]
    assert [
        line.plain
        for line in Text("使用（PostgreSQL）（TypeScript）").wrap(
            console, 10, overflow="ellipsis"
        )
    ] == ["使用（", "PostgreSQL", "）（", "TypeScript", "）"]

    # Non-opening-only piece starting with narrow '(' and oversized unrelaxable inner words
    # preserve existing flush/ellipsis behavior; all-opening mixed pieces avoid stranding '（'.
    assert [
        line.plain for line in Text("使(abc））").wrap(console, 7, overflow="ellipsis")
    ] == ["使", "(abc）", "）"]
    assert [
        line.plain
        for line in Text("中OrderService，").wrap(console, 12, overflow="ellipsis")
    ] == ["中", "OrderService", "，"]
    assert [
        line.plain
        for line in Text("使用（VeryLongEnglishIdentifier）").wrap(
            console, 10, overflow="ellipsis"
        )
    ] == ["使用", "（VeryLon…"]
    assert [
        line.plain for line in Text("使用（(((((").wrap(console, 6, overflow="ellipsis")
    ] == ["使用（", "((((("]
    assert [
        line.plain
        for line in Text("使用((（PostgreSQL）").wrap(console, 10, overflow="ellipsis")
    ] == ["使用((（", "PostgreSQL", "）"]
    assert [
        line.plain
        for line in Text("使用（PostgreSQL").wrap(console, 10, overflow="ellipsis")
    ] == ["使用（", "PostgreSQL"]
    assert [
        line.plain for line in Text("a（ab）").wrap(console, 3, overflow="ellipsis")
    ] == ["a（", "ab", "）"]
    assert [
        line.plain for line in Text("a（b）").wrap(console, 3, overflow="ellipsis")
    ] == ["a", "（b", "）"]

    # Strict monotonicity and exact round-trip across all samples and widths.
    samples = (
        "使用（PostgreSQL）",
        "使用（TypeScript）",
        "中文《TypeScript》测试",
        "使用（《PostgreSQL》）",
        "使用测试（《PostgreSQL》）",
        "中文（《ABC》）",
        "abc （PostgreSQL）",
        "使用（PostgreSQL）（TypeScript）",
        "使(abc））",
        "使用（(((((",
    )
    for sample in samples:
        for width in (6, 7, 10, 11, 12, 14):
            for fold in (False, True):
                breaks = divide_line(sample, width, fold=fold)
                _assert_strictly_monotonic(breaks, len(sample))
                slices = _slice_by_breaks(sample, breaks)
                assert "".join(slices) == sample
                assert all(len(part) > 0 for part in slices)


def test_table_single_column_ellipsis_no_orphan_opening_bracket() -> None:
    """1-column Table (default overflow='ellipsis') wraps bracketed ASCII cleanly with exact borders."""
    # 1 (left border) + 1 (left pad) + 10 (inner content) + 1 (right pad) + 1 (right border) = 14.
    console = _make_console(width=14)
    table = Table(box=box.SQUARE, expand=True, show_lines=True)
    table.add_column("内容")
    expected_rows = [
        ("使用（PostgreSQL）", ["使用（", "PostgreSQL", "）"]),
        ("中文《TypeScript》测试", ["中文《", "TypeScript", "》测试"]),
        ("使用（《PostgreSQL》）", ["使用（《", "PostgreSQL", "》）"]),
    ]
    for text, _expected_lines in expected_rows:
        table.add_row(text)

    console.print(table)
    output = console.export_text(styles=False)
    rendered_lines = output.splitlines()

    assert {cell_len(line) for line in rendered_lines} == {14}
    assert "…" not in output

    # Extract each body row between horizontal dividers (skip top border, header, header divider, bottom border).
    actual_rows: list[list[str]] = [[]]
    for line in rendered_lines[3:-1]:
        if line.startswith("├"):
            actual_rows.append([])
        else:
            inner = line.split("│")[1].strip()
            assert inner not in {"（", "《", "（《"}
            actual_rows[-1].append(inner)

    assert actual_rows == [expected_lines for _text, expected_lines in expected_rows]
    assert ["".join(lines) for lines in actual_rows] == [
        text for text, _expected_lines in expected_rows
    ]


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_space_preceded_non_hangul_cjk_packs_without_large_gaps(
    overflow: Literal["fold", "ellipsis"],
) -> None:
    """Space-preceded non-Hangul CJK words pack into remaining_space >= 4 without huge gaps."""
    console = _make_console(width=80)

    # 80-col Chinese prose with pangu spacing around English word ("Rich").
    prose = "通过 Rich 可以在命令行终端中快速构建精美的表格、面板、进度条、树形结构和语法高亮输出。"
    prose_lines = [
        line.plain for line in Text(prose).wrap(console, 80, overflow=overflow)
    ]
    assert prose_lines == [
        "通过 Rich 可以在命令行终端中快速构建精美的表格、面板、进度条、树形结构和语法高亮",
        "输出。",
    ]
    assert all(cell_len(line) <= 80 for line in prose_lines)
    for line in prose_lines:
        assert line[0] not in _FORBIDDEN_LINE_START
        assert line[-1] not in _FORBIDDEN_LINE_END

    # Same 80-col prose rendered via Markdown fills line 0 instead of leaving a 70-col gap.
    md_console = _make_console(width=80)
    md_console.print(Markdown(prose))
    md_lines = [
        line.rstrip() for line in md_console.export_text(styles=False).splitlines()
    ]
    assert md_lines == prose_lines

    # Mixed English + space + Chinese (word_length=24 <= width=26).
    mixed = "OrderService 已切换至备节点，请核查！"
    mixed_lines = [
        line.plain for line in Text(mixed).wrap(console, 26, overflow=overflow)
    ]
    assert mixed_lines == [
        "OrderService 已切换至备节",
        "点，请核查！",
    ]
    assert all(cell_len(line) <= 26 for line in mixed_lines)

    # When unit 0 of a mixed CJK token still does not fit remaining_space, break cleanly at space.
    ascii_led = "OrderService PostgreSQL中文"
    assert [
        line.plain for line in Text(ascii_led).wrap(console, 22, overflow=overflow)
    ] == ["OrderService ", "PostgreSQL中文"]

    # Numbered and labeled prefixes keep Chinese content attached on line 0.
    numbered = "1. 订单中心已切换至备节点，请核查！"
    assert [
        line.plain for line in Text(numbered).wrap(console, 32, overflow=overflow)
    ] == ["1. 订单中心已切换至备节点，请核", "查！"]

    labeled = "状态: 已切换至备节点（主库），延迟正常"
    assert [
        line.plain for line in Text(labeled).wrap(console, 34, overflow=overflow)
    ] == ["状态: 已切换至备节点（主库），延迟", "正常"]


def test_syntax_word_wrap_cjk_comments_and_straight_quote_attachment() -> None:
    """Syntax(word_wrap=True) packs Chinese comments/strings without orphaned prefixes or lone quotes."""
    comment = "# 很长的中文注释：OrderService 已切换至备节点（PostgreSQL），请及时核查！👨‍👩‍👧‍👦"
    for width in (36, 48):
        for line_numbers in (False, True):
            console = _make_console(width=width)
            console.print(
                Syntax(
                    comment,
                    "python",
                    word_wrap=True,
                    line_numbers=line_numbers,
                    theme="ansi_light",
                )
            )
            rendered = console.export_text(styles=False).splitlines()
            assert all(cell_len(line) <= width for line in rendered)
            code_lines = [
                (line[4:] if line_numbers else line).rstrip() for line in rendered
            ]
            assert "…" not in "\n".join(code_lines)
            assert "".join(code_lines).replace(" ", "") == comment.replace(" ", "")
            assert any("👨‍👩‍👧‍👦" in part for part in code_lines)
            if width == 48:
                # Line 0 continues Chinese text right after "OrderService " instead of leaving a gap.
                assert "OrderService 已切换" in code_lines[0]

    # Quoted string assignment: never orphans "状态 =" and never strands a lone closing/opening quote.
    assign = '状态 = "正常✅，延迟=12ms，地区=🇨🇳🇺🇸"'
    for width in (36, 48):
        for line_numbers in (False, True):
            console = _make_console(width=width)
            console.print(
                Syntax(
                    assign,
                    "python",
                    word_wrap=True,
                    line_numbers=line_numbers,
                    theme="ansi_light",
                )
            )
            rendered = console.export_text(styles=False).splitlines()
            assert all(cell_len(line) <= width for line in rendered)
            code_lines = [
                (line[4:] if line_numbers else line).rstrip() for line in rendered
            ]
            assert "".join(code_lines) == assign
            assert code_lines[0].strip() != "状态 ="
            assert all(
                part.strip() not in {'"', "'", '"""', "'''"} for part in code_lines
            )
            assert not code_lines[0].endswith('"') or len(code_lines) == 1

    # Indented string assignment at w=48 (code_width=44, total cell width 45 -> exact 1-cell boundary).
    indented_assign = '        状态 = "正常✅，延迟=12ms，地区=🇨🇳🇺🇸"'
    console_48 = _make_console(width=48)
    console_48.print(
        Syntax(
            indented_assign,
            "python",
            word_wrap=True,
            line_numbers=True,
            theme="ansi_light",
        )
    )
    rendered_48 = console_48.export_text(styles=False).splitlines()
    code_48 = [line[4:].rstrip() for line in rendered_48]
    assert code_48 == [
        '        状态 = "正常✅，延迟=12ms，地区=🇨🇳',
        '🇺🇸"',
    ]

    # Direct Text.wrap straight-quote attachment (single, double, triple quotes + mid-word control).
    wrap_console = _make_console(width=48)
    assert [
        line.plain for line in Text(assign).wrap(wrap_console, 36, overflow="fold")
    ] == ['状态 = "正常✅，延迟=12ms，地区=🇨🇳', '🇺🇸"']
    assert [
        line.plain for line in Text(assign).wrap(wrap_console, 36, overflow="ellipsis")
    ] == ['状态 = "正常✅，延迟=12ms，地区=🇨🇳', '🇺🇸"']

    # Opening quote stays attached to first CJK char instead of stranding '"' at end of line 0.
    assert [
        line.plain
        for line in Text('状态 = "正常测试"').wrap(wrap_console, 9, overflow="fold")
    ] == ["状态 = ", '"正常测', '试"']
    assert [
        line.plain
        for line in Text('状态 = "正常测试"').wrap(wrap_console, 11, overflow="fold")
    ] == ['状态 = "正', '常测试"']
    for w in range(8, 17):
        wrapped = [
            line.plain for line in Text('状态 = "正常测试"').wrap(wrap_console, w)
        ]
        assert all(
            not part.rstrip().endswith('"') or part.count('"') >= 2
            for part in wrapped[:-1]
        )
        assert all(part.strip() != '"' for part in wrapped)

    # Triple-quoted string assignment never strands lone '"""' or '"' at start or end.
    triple_assign = '状态 = """正常✅，延迟=12ms，地区=🇨🇳🇺🇸"""'
    for w in (11, 12, 36, 38, 39, 40, 41):
        wrapped_triple = [
            line.plain for line in Text(triple_assign).wrap(wrap_console, w)
        ]
        assert "".join(wrapped_triple) == triple_assign
        assert all(cell_len(part) <= w for part in wrapped_triple)
        assert all(part.strip() not in {'"', '""', '"""'} for part in wrapped_triple)
        if len(wrapped_triple) > 1:
            assert not wrapped_triple[0].rstrip().endswith('"""')

    # Mid-word straight quote before ASCII identifier still breaks cleanly before '"PostgreSQL"'.
    for ov in ("fold", "ellipsis"):
        assert [
            line.plain
            for line in Text('用"PostgreSQL"').wrap(
                wrap_console, 12, overflow="fold" if ov == "fold" else "ellipsis"
            )
        ] == ["用", '"PostgreSQL"']
        assert [
            line.plain
            for line in Text('使用"""PostgreSQL"""').wrap(
                wrap_console, 16, overflow="fold" if ov == "fold" else "ellipsis"
            )
        ] == ["使用", '"""PostgreSQL"""']

    # Narrow widths and adversarial straight-quote runs stay monotonic with zero hangs.
    for sample in ('"正常"', '"""正常"""', '正常",测试', "状态 = '正常'"):
        for w in (2, 3, 4):
            for fold in (False, True):
                breaks = divide_line(sample, w, fold=fold)
                _assert_strictly_monotonic(breaks, len(sample))
                slices = _slice_by_breaks(sample, breaks)
                assert "".join(slices) == sample
                assert all(len(part) > 0 for part in slices)

    for adv in ("中文" + '"' * 500, "中文" + '"' * 500 + "abc"):
        adv_breaks = divide_line(adv, 10, fold=True)
        _assert_strictly_monotonic(adv_breaks, len(adv))
        assert "".join(_slice_by_breaks(adv, adv_breaks)) == adv


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_short_two_char_cjk_words_preserved_intact(
    overflow: Literal["fold", "ellipsis"],
) -> None:
    """Short 2-char CJK words are never split because remaining_space < 4 triggers a clean break."""
    console = _make_console(width=20)

    for w in (6, 7, 8):
        assert [
            line.plain for line in Text("北京 上海").wrap(console, w, overflow=overflow)
        ] == ["北京 ", "上海"]

    for w in (10, 11):
        assert [
            line.plain
            for line in Text("Status: 正常").wrap(console, w, overflow=overflow)
        ] == ["Status: ", "正常"]

    assert [
        line.plain for line in Text("确认 取消").wrap(console, 7, overflow=overflow)
    ] == ["确认 ", "取消"]


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_korean_eojeol_preserved_while_oversized_korean_still_wraps(
    overflow: Literal["fold", "ellipsis"],
) -> None:
    """Space-delimited Korean eojeols never split mid-word, while oversized spaceless Korean wraps."""
    console = _make_console(width=30)

    # Pure Korean sentence at w=24 preserves eojeol word boundaries.
    korean_sentence = "안녕하세요 서울 날씨 맑음 테스트 문장입니다"
    assert [
        line.plain
        for line in Text(korean_sentence).wrap(console, 24, overflow=overflow)
    ] == ["안녕하세요 서울 날씨 ", "맑음 테스트 문장입니다"]

    # Pure Hangul token with remaining_space >= 4 (w=18, remaining=7) stays unbroken.
    assert [
        line.plain
        for line in Text("안녕하세요 문장입니다").wrap(console, 18, overflow=overflow)
    ] == ["안녕하세요 ", "문장입니다"]

    # Mixed Hangul + fullwidth comma never splits Hangul mid-word at any width.
    mixed_korean = "안녕하세요 한국어，테스트"
    for w in (19, 20):
        assert [
            line.plain
            for line in Text(mixed_korean).wrap(console, w, overflow=overflow)
        ] == ["안녕하세요 한국어，", "테스트"]
    for w in (16, 17, 18):
        lines = [
            line.plain
            for line in Text(mixed_korean).wrap(console, w, overflow=overflow)
        ]
        assert lines == ["안녕하세요 ", "한국어，테스트"]

    # Hangul Compatibility Jamo (0x3130..0x318F) stays unbroken both alone and with fullwidth comma.
    assert [
        line.plain
        for line in Text("테스트 ㄱㄴㄷㄹㅁ").wrap(console, 14, overflow=overflow)
    ] == ["테스트 ", "ㄱㄴㄷㄹㅁ"]
    jamo_mixed = "테스트 ㄱㄴㄷㄹㅁ，ㅂㅅ"
    assert [
        line.plain for line in Text(jamo_mixed).wrap(console, 16, overflow=overflow)
    ] == ["테스트 ", "ㄱㄴㄷㄹㅁ，ㅂㅅ"]
    assert [
        line.plain for line in Text(jamo_mixed).wrap(console, 19, overflow=overflow)
    ] == ["테스트 ㄱㄴㄷㄹㅁ，", "ㅂㅅ"]

    # Oversized spaceless Korean (word_length > width) STILL wraps cleanly without truncation.
    oversized_korean = "한국어텍스트줄바꿈테스트입니다"
    oversized_lines = [
        line.plain
        for line in Text(oversized_korean).wrap(console, 10, overflow=overflow)
    ]
    assert "".join(oversized_lines) == oversized_korean
    assert len(oversized_lines) == 3
    assert all(cell_len(line) <= 10 for line in oversized_lines)
    assert all("…" not in line for line in oversized_lines)


def test_smooth_monotonic_wrapping_across_word_length_boundary() -> None:
    """Widening width across word_length == width has no wrap cliff and stays strictly monotonic."""
    samples = [
        ("OrderService 已切换至备节点，请核查！", range(18, 38)),
        (
            "通过 Rich 可以在命令行终端中快速构建精美的表格、面板、进度条、树形结构和语法高亮输出。",
            range(68, 88),
        ),
    ]
    for sample, widths in samples:
        for fold in (False, True):
            prev_first_line_width = 0
            for width in widths:
                breaks = divide_line(sample, width, fold=fold)
                _assert_strictly_monotonic(breaks, len(sample))
                slices = _slice_by_breaks(sample, breaks)
                assert "".join(slices) == sample
                assert all(len(part) > 0 for part in slices)
                first_width = cell_len(slices[0].rstrip())
                assert first_width <= width
                # First-line fill progresses smoothly without dropping at word_length == width.
                assert first_width >= prev_first_line_width
                prev_first_line_width = first_width
                for part in slices:
                    stripped = part.strip()
                    if stripped:
                        assert stripped[0] not in _FORBIDDEN_LINE_START
                        assert stripped[-1] not in _FORBIDDEN_LINE_END


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_mid_word_straight_quote_pairing_and_closing_attachment(
    overflow: Literal["fold", "ellipsis"],
) -> None:
    """Mid-word straight quotes pair cleanly and attach closing quotes to the quoted CJK text."""
    console = _make_console(width=40)

    # Defect 1 reproducers 1-7: closing quotes stay glued to the quoted word, never following text.
    assert [
        line.plain
        for line in Text('节点"北京"超时了').wrap(console, 10, overflow=overflow)
    ] == ['节点"北京"', "超时了"]

    assert [
        line.plain
        for line in Text('错误："文件未找到"请检查路径').wrap(
            console, 18, overflow=overflow
        )
    ] == ['错误："文件未找到"', "请检查路径"]

    assert [
        line.plain
        for line in Text("请点击'确定'按钮继续").wrap(console, 12, overflow=overflow)
    ] == ["请点击'确定'", "按钮继续"]

    assert [
        line.plain
        for line in Text('参数"超时时间"（单位秒）无效').wrap(
            console, 14, overflow=overflow
        )
    ] == ['参数"超时时间"', "（单位秒）无效"]

    assert [
        line.plain
        for line in Text('状态 = "正常"和"异常"').wrap(console, 13, overflow=overflow)
    ] == ['状态 = "正常"', '和"异常"']

    assert [
        line.plain
        for line in Text('节点"北京""上海"超时').wrap(console, 12, overflow=overflow)
    ] == ['节点"北京"', '"上海"超时']

    assert [
        line.plain
        for line in Text('节点"北京"OrderService超时').wrap(
            console, 12, overflow=overflow
        )
    ] == ['节点"北京"', "OrderService", "超时"]

    # Syntax comment with multiple quoted Chinese strings wraps cleanly after first closing quote.
    syntax_console = _make_console(width=15)
    syntax_console.print(
        Syntax(
            '# 状态 = "正常"和"异常"',
            "python",
            word_wrap=True,
            theme="ansi_light",
        )
    )
    assert [
        line.rstrip() for line in syntax_console.export_text(styles=False).splitlines()
    ] == ['# 状态 = "正常"', '和"异常"']

    # Quoted ASCII followed by quoted CJK keeps quote balance accurate across ASCII spans.
    assert [
        line.plain
        for line in Text('用"PostgreSQL"中文"测试"').wrap(
            console, 19, overflow=overflow
        )
    ] == ['用"PostgreSQL"中文', '"测试"']
    assert [
        line.plain
        for line in Text('用"PostgreSQL"中文"测试"完成').wrap(
            console, 24, overflow=overflow
        )
    ] == ['用"PostgreSQL"中文"测试"', "完成"]

    # Opening quote after non-breakable ASCII punctuation still closes accurately on CJK end.
    assert [
        line.plain
        for line in Text('key="中文"测试').wrap(console, 10, overflow=overflow)
    ] == ['key="中文"', "测试"]

    # ASCII-internal apostrophes (e.g. don't) never flip single-quote open state.
    assert [
        line.plain for line in Text("don't中文").wrap(console, 6, overflow=overflow)
    ] == ["don't", "中文"]
    assert [
        line.plain
        for line in Text("don't中文'测试'结束").wrap(console, 10, overflow=overflow)
    ] == ["don't中文", "'测试'结束"]
    assert [
        line.plain
        for line in Text("don't中文'测试'结束").wrap(console, 15, overflow=overflow)
    ] == ["don't中文'测试'", "结束"]

    # Even empty quote pairs do not swallow following CJK characters.
    assert [
        line.plain for line in Text('""中文').wrap(console, 3, overflow=overflow)
    ] == ['""', "中", "文"]
    assert [
        line.plain for line in Text('前""中文').wrap(console, 4, overflow=overflow)
    ] == ['前""', "中文"]

    # Nested single/double quotes and closing punctuation before closing quote stay grouped.
    assert [
        line.plain
        for line in Text("节点\"北京'朝阳'\"超时").wrap(console, 16, overflow=overflow)
    ] == ["节点\"北京'朝阳'\"", "超时"]
    assert [
        line.plain
        for line in Text('他说："你好！"然后走了').wrap(console, 14, overflow=overflow)
    ] == ['他说："你好！"', "然后走了"]


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_opening_bracket_straight_quote_before_cjk_and_linear_complexity(
    overflow: Literal["fold", "ellipsis"],
) -> None:
    """Opening bracket + straight quote before CJK breaks cleanly before the bracket in O(N)."""
    console = _make_console(width=40)

    # Defect 2 reproducer 1: parity with smart quotes for ASCII call + ("中文说明").
    assert [
        line.plain
        for line in Text('调用OrderService("中文说明")').wrap(
            console, 14, overflow=overflow
        )
    ] == ["调用", "OrderService", '("中文说明")']
    assert [
        line.plain
        for line in Text("调用OrderService(“中文说明”)").wrap(
            console, 14, overflow=overflow
        )
    ] == ["调用", "OrderService", "(“中文说明”)"]

    # Opening straight quote followed by opening bracket keeps both attached to following CJK.
    assert [
        line.plain for line in Text('"(中文)"').wrap(console, 5, overflow=overflow)
    ] == ['"(中', '文)"']

    # Defect 2 reproducer 2: Syntax call with indented logger.info("正常测试") never strands '('.
    syntax_console = _make_console(width=18)
    syntax_console.print(
        Syntax(
            '    logger.info("正常测试")',
            "python",
            word_wrap=True,
            theme="ansi_light",
        )
    )
    rendered_lines = [
        line.rstrip() for line in syntax_console.export_text(styles=False).splitlines()
    ]
    assert rendered_lines == ["    logger.info", '("正常测试")']
    assert not rendered_lines[0].endswith('("')

    # Defect 2 control: pure ASCII foo("bar") and mixed CJK+ASCII foo("bar") stay untouched.
    assert divide_line('foo("bar")', 6, fold=False) == []
    assert divide_line('foo("bar")', 6, fold=True) == [6]
    assert [
        line.plain for line in Text('foo("bar")').wrap(console, 10, overflow=overflow)
    ] == ['foo("bar")']
    assert [
        line.plain
        for line in Text('中文foo("bar")').wrap(console, 12, overflow=overflow)
    ] == ["中文", 'foo("bar")']

    # Adversarial O(N) quote/bracket sequences complete in linear time without hangs.
    adversarial_cases = (
        '("' * 5000 + "abc中文",
        '("' * 5000 + "中文",
        '="' * 5000 + "abc中文",
        '="' * 5000 + "中文",
        "中文" + '"' * 5000 + "abc",
        '"' * 5000 + "abc",
        "中文" + "\"'" * 2500 + "，",
        'a "' * 5000 + "中文",
    )
    for sample in adversarial_cases:
        start = time.perf_counter()
        breaks = divide_line(sample, 20, fold=(overflow == "fold"))
        elapsed = time.perf_counter() - start
        _assert_strictly_monotonic(breaks, len(sample))
        assert "".join(_slice_by_breaks(sample, breaks)) == sample
        assert (
            elapsed < 0.5
        ), f"Non-linear wrap time {elapsed:.3f}s for len={len(sample)}"


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_multiword_straight_quote_parity_across_whitespace(
    overflow: Literal["fold", "ellipsis"],
) -> None:
    """Line-level straight-quote parity persists across whitespace without stranding quotes or ellipsizing."""
    console = _make_console(width=40)

    # Multi-word / pangu-spaced double-quoted Chinese strings keep closing quote attached.
    assert [
        line.plain
        for line in Text('提示："请使用 Rich 工具"进行开发').wrap(
            console, 24, overflow=overflow
        )
    ] == ['提示："请使用 Rich 工具"', "进行开发"]

    assert [
        line.plain
        for line in Text('错误："OrderService 超时"请检查日志').wrap(
            console, 25, overflow=overflow
        )
    ] == ['错误："OrderService 超时"', "请检查日志"]

    # At width=24 (1 cell narrower), closing '"' stays attached to '时' of '超时"', never '"请检查日志'.
    assert [
        line.plain
        for line in Text('错误："OrderService 超时"请检查日志').wrap(
            console, 24, overflow=overflow
        )
    ] == ['错误："OrderService 超', '时"请检查日志']

    # Multi-word quoted Chinese followed immediately by ASCII identifier causes zero ellipsis loss.
    assert [
        line.plain
        for line in Text('节点"北京 机房"OrderService超时').wrap(
            console, 12, overflow=overflow
        )
    ] == ['节点"北京 机', '房"', "OrderService", "超时"]

    # Single-quote and triple-quote multi-word analogs.
    assert [
        line.plain
        for line in Text("提示：'请使用 Rich 工具'进行开发").wrap(
            console, 24, overflow=overflow
        )
    ] == ["提示：'请使用 Rich 工具'", "进行开发"]
    assert [
        line.plain
        for line in Text('提示："""请使用 Rich 工具"""进行开发').wrap(
            console, 28, overflow=overflow
        )
    ] == ['提示："""请使用 Rich 工具"""', "进行开发"]

    # ASCII contraction before CJK across space never flips open_single state.
    assert [
        line.plain
        for line in Text("It's 中文'测试'结束").wrap(console, 14, overflow=overflow)
    ] == ["It's 中文'测", "试'结束"]
    assert [
        line.plain
        for line in Text("It's 中文'测试'结束").wrap(console, 15, overflow=overflow)
    ] == ["It's 中文'测试'", "结束"]

    # Zero-width characters adjacent to ASCII contractions also preserve quote parity.
    assert [
        line.plain
        for line in Text("It\u200b's 中文'测试'结束").wrap(
            console, 15, overflow=overflow
        )
    ] == ["It\u200b's 中文'测试'", "结束"]

    # Multiple CJK words separated by quoted ASCII words keep line-level parity across resumes:
    # word 1 packs (1->0), word 2 fits and re-opens (0->1), word 3 packs and closes (1->0).
    assert [
        line.plain
        for line in Text('节点"北京 机房状态" "Rich 工具"进行开发').wrap(
            console, 16, overflow=overflow
        )
    ] == ['节点"北京 机房状', '态" "Rich 工具"', "进行开发"]


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_opening_straight_quote_after_ascii_punctuation_before_cjk(
    overflow: Literal["fold", "ellipsis"],
) -> None:
    """Opening straight quotes after '=', ':', ',' before CJK break before the quote while controls stay intact."""
    console = _make_console(width=40)

    # Compact JSON matches smart-quote parity at both w=12 and w=13.
    for w in (12, 13):
        assert [
            line.plain
            for line in Text('{"message":"正常测试"}').wrap(
                console, w, overflow=overflow
            )
        ] == ['{"message":', '"正常测试"}']
        assert [
            line.plain
            for line in Text('{"message":“正常测试”}').wrap(
                console, w, overflow=overflow
            )
        ] == ['{"message":', "“正常测试”}"]

    # Python kwargs and Syntax(word_wrap=True) never strand opening '"' after '='.
    assert [
        line.plain
        for line in Text('logger.info(msg="正常测试")').wrap(
            console, 18, overflow=overflow
        )
    ] == ["logger.info(msg=", '"正常测试")']

    syntax_console = _make_console(width=10)
    syntax_console.print(
        Syntax(
            '    msg="正常测试"',
            "python",
            word_wrap=True,
            theme="ansi_light",
        )
    )
    assert [
        line.rstrip() for line in syntax_console.export_text(styles=False).splitlines()
    ] == ["    msg=", '"正常测试"']

    assert [
        line.plain
        for line in Text('key="中文"测试').wrap(console, 6, overflow=overflow)
    ] == ["key=", '"中文"', "测试"]
    assert [
        line.plain
        for line in Text("key='中文'测试").wrap(console, 6, overflow=overflow)
    ] == ["key=", "'中文'", "测试"]
    assert [
        line.plain for line in Text("a=\"'中文'\"").wrap(console, 5, overflow=overflow)
    ] == ["a=", "\"'中", "文'\""]
    assert [
        line.plain for line in Text("a=\"'中文'\"").wrap(console, 6, overflow=overflow)
    ] == ["a=\"'中", "文'\""]

    # 状态= (5 cells) + "正 (3 cells) = 8 > 7 -> breaks before '"', never stranding '状态="'.
    assert [
        line.plain
        for line in Text('状态="正常测试"').wrap(console, 7, overflow=overflow)
    ] == ["状态=", '"正常测', '试"']
    assert [
        line.plain for line in Text('状态="中文"').wrap(console, 7, overflow=overflow)
    ] == ["状态=", '"中文"']

    # Compact multi-arg call breaks cleanly before the Chinese string argument.
    assert [
        line.plain
        for line in Text('foo("bar","中文说明")').wrap(console, 12, overflow=overflow)
    ] == ['foo("bar",', '"中文说明")']

    # Triple quotes after '=' break cleanly before '"""' when '"""正' doesn't fit, never stranding '"""'.
    assert [
        line.plain
        for line in Text('msg="""正常测试"""').wrap(console, 8, overflow=overflow)
    ] == ["msg=", '"""正常', '测试"""']
    assert [
        line.plain
        for line in Text('msg="""正常测试"""').wrap(console, 10, overflow=overflow)
    ] == ['msg="""正', '常测试"""']
    assert [
        line.plain
        for line in Text('message="""正常测试"""').wrap(console, 10, overflow=overflow)
    ] == ["message=", '"""正常测', '试"""']

    # Controls: Python string prefixes stay attached to '"' and never split f | "中文 or strand f".
    assert [
        line.plain
        for line in Text('前缀 f"中文测试"').wrap(console, 10, overflow=overflow)
    ] == ['前缀 f"中', '文测试"']
    assert [
        line.plain
        for line in Text('前缀 f"中文测试"').wrap(console, 8, overflow=overflow)
    ] == ["前缀 ", 'f"中文测', '试"']
    assert [
        line.plain
        for line in Text('前缀 r"中文测试"').wrap(console, 10, overflow=overflow)
    ] == ['前缀 r"中', '文测试"']
    assert [
        line.plain
        for line in Text('前缀 r"中文测试"').wrap(console, 8, overflow=overflow)
    ] == ["前缀 ", 'r"中文测', '试"']
    assert [
        line.plain for line in Text('前缀 b"abc"').wrap(console, 10, overflow=overflow)
    ] == ["前缀 ", 'b"abc"']
    assert divide_line('b"abc"', 4, fold=False) == []

    # Control: closing quote after ASCII stays attached to '"abc"', never splits '"abc' | '"中文'.
    assert [
        line.plain for line in Text('"abc"中文测试').wrap(console, 8, overflow=overflow)
    ] == ['"abc"中', "文测试"]
    assert [
        line.plain for line in Text('"abc"中文测试').wrap(console, 5, overflow=overflow)
    ] == ['"abc"', "中文", "测试"]

    # Control: empty quotes 'key=""' stay unbroken, never splitting 'key=' | '""中文'.
    assert [
        line.plain
        for line in Text('key=""中文测试').wrap(console, 8, overflow=overflow)
    ] == ['key=""中', "文测试"]
    assert [
        line.plain
        for line in Text('key=""中文测试').wrap(console, 6, overflow=overflow)
    ] == ['key=""', "中文测", "试"]

    # Control: pure ASCII key-value / JSON / calls stay 100% untouched.
    assert divide_line('key="val"', 6, fold=False) == []
    assert divide_line('key="val"', 6, fold=True) == [6]
    assert divide_line('{"a":"b"}', 6, fold=False) == []
    assert divide_line('{"a":"b"}', 6, fold=True) == [6]
    assert divide_line('foo("bar")', 6, fold=False) == []
    assert divide_line('foo("bar")', 6, fold=True) == [6]

    # Control: quoted ASCII + CJK stays intact.
    assert [
        line.plain
        for line in Text('用"PostgreSQL"中文"测试"').wrap(
            console, 19, overflow=overflow
        )
    ] == ['用"PostgreSQL"中文', '"测试"']
    assert [
        line.plain
        for line in Text('状态 = "正常"和"异常"').wrap(console, 13, overflow=overflow)
    ] == ['状态 = "正常"', '和"异常"']


@pytest.mark.parametrize("unicode_version", ["4.1.0", "8.0.0", "17.0.0"])
def test_divide_line_trailing_whitespace_equivalence_across_versions(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """Trailing whitespace widths match full-word cell_len across Unicode versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)

    tokens = [
        "中文 ",
        "中文  ",
        "中文\u3000",
        "中文\t",
        "abc\t",
        "abc  ",
        "❤\u200d ",
        "❤\u200d\u3000",
        "ℹ\ufe0f ",
        "ℹ\ufe0f  ",
        "ℹ\ufe0f\u3000",
        "👍🏽 ",
        "☝\U0001f3fd ",
        "🇨🇳 ",
        "状态=ℹ\ufe0f，正在重试 ",
        "状态=ℹ\ufe0f，正在重试\u3000",
        "状态=ℹ\ufe0f，正在重试\t",
    ]
    for token in tokens:
        stripped = token.rstrip()
        trailing = token[len(stripped) :]
        assert cell_len(token) == cell_len(stripped) + cell_len(trailing)

    # Tab has 0 cell width so next word still fits on the same line; fullwidth space has width 2.
    assert divide_line("中文\t甲乙", 8, fold=True) == []
    assert divide_line("中文\t甲乙", 8, fold=False) == []
    assert divide_line("中文\u3000甲乙", 8, fold=True) == [3]
    assert divide_line("中文\u3000甲乙", 8, fold=False) == [3]

    # Single and double ASCII spaces, fullwidth space, ZWJ/VS16 + space wrap cleanly.
    samples = [
        "中文  下一段测试文本 ",
        "中文\u3000下一段测试文本\u3000尾",
        "abc\t中文测试很长的一句话\t结束",
        "❤\u200d 中文测试很长的一句话 ℹ\ufe0f 结束",
        "ℹ\ufe0f  状态=ℹ\ufe0f，正在重试  后续内容",
        "prefix  中文测试很长的一句话   suffix",
    ]
    for sample in samples:
        for width in (6, 8, 10, 14):
            for fold in (False, True):
                breaks = divide_line(sample, width, fold=fold)
                _assert_strictly_monotonic(breaks, len(sample))
                slices = _slice_by_breaks(sample, breaks)
                assert "".join(slices) == sample
                if fold:
                    for part in slices:
                        assert cell_len(part.rstrip()) <= width


@pytest.mark.parametrize("unicode_version", ["4.1.0", "17.0.0"])
def test_segment_adjust_line_length_ascii_and_wide_unicode_versions(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """Segment.adjust_line_length handles ASCII, mixed CJK/ZWJ/emoji, and controls across versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    bold = Style(bold=True)
    red = Style(color="red")
    pad_style = Style(bgcolor="blue")
    ctrl_home = Segment("", None, [(ControlType.HOME,)])
    ctrl_empty = Segment("ignored", None, ())

    # Pure printable ASCII line (pad, exact, crop, crop to 0, with controls).
    ascii_line = [
        ctrl_home,
        Segment("hello", bold),
        ctrl_empty,
        Segment(" world", red),
    ]
    assert Segment.adjust_line_length(ascii_line, 15, style=pad_style, pad=True) == [
        *ascii_line,
        Segment("    ", pad_style),
    ]
    assert (
        Segment.adjust_line_length(ascii_line, 15, style=pad_style, pad=False)
        == ascii_line
    )
    assert Segment.adjust_line_length(ascii_line, 11) == ascii_line
    assert Segment.adjust_line_length(ascii_line, 8) == [
        ctrl_home,
        Segment("hello", bold),
        ctrl_empty,
        Segment(" wo", red),
    ]
    assert Segment.adjust_line_length(ascii_line, 0) == [
        ctrl_home,
        Segment("", bold),
    ]

    # Mixed ASCII + CJK + ZWJ + VS16 + skin-tone + regional indicator + control.
    wide_line = [
        ctrl_home,
        Segment("ab", bold),
        Segment("中文", red),
        ctrl_empty,
        Segment("❤\u200d🔥", bold),
        Segment("🚀", red),
        Segment("ℹ\ufe0f", bold),
        Segment("☝\U0001f3fd", red),
        Segment("🇨🇳", bold),
        Segment("ok"),
    ]
    total = sum(seg.cell_length for seg in wide_line)
    # Version-specific widths: 🚀 and ❤\u200d🔥 widen in Unicode 17.0.0 vs 4.1.0.
    if unicode_version == "4.1.0":
        assert cell_len("🚀") == 1
        assert cell_len("❤\u200d🔥") == 1
    else:
        assert cell_len("🚀") == 2
        assert cell_len("❤\u200d🔥") == 2

    for target_length in range(0, total + 4):
        for pad in (False, True):
            adjusted = Segment.adjust_line_length(
                wide_line, target_length, style=pad_style, pad=pad
            )
            adjusted_width = sum(seg.cell_length for seg in adjusted)
            if target_length < total or pad:
                assert adjusted_width == target_length
            else:
                assert adjusted_width == total
            # Leading control segment is always preserved.
            assert adjusted[0] == ctrl_home

    # Cropping in the middle of a 2-cell CJK character replaces it with a space.
    assert Segment.adjust_line_length(
        [Segment("ab", bold), Segment("中文", red)], 3
    ) == [
        Segment("ab", bold),
        Segment(" ", red),
    ]
    # Cropping a version-dependent emoji ("🚀") at width 1 behaves per UNICODE_VERSION.
    rocket_crop = Segment.adjust_line_length([Segment("🚀", red), Segment("z")], 1)
    if unicode_version == "4.1.0":
        assert rocket_crop == [Segment("🚀", red)]
    else:
        assert rocket_crop == [Segment(" ", red)]


@pytest.mark.parametrize("fold", [False, True])
def test_unquoted_vs_quoted_cjk_word_wrapping_parity(fold: bool) -> None:
    """Unquoted CJK fast path matches quoted CJK behavior and preserves cross-word quote state."""
    console = _make_console(width=40)
    overflow: Literal["fold", "ellipsis"] = "fold" if fold else "ellipsis"

    # Unquoted CJK with smart quotes, brackets, ellipsis, and ASCII identifiers.
    assert [
        line.plain
        for line in Text("调用OrderService(“中文说明”)结束").wrap(
            console, 14, overflow=overflow
        )
    ] == ["调用", "OrderService", "(“中文说明”)结", "束"]
    assert [
        line.plain
        for line in Text("节点“北京”OrderService超时").wrap(
            console, 16, overflow=overflow
        )
    ] == ["节点“北京”", "OrderService超时"]

    # Non-Hangul packing branch (remaining_space >= 4, word fits on next line):
    # Han/Kana packs into remaining space, while pure Hangul moves intact to next line.
    assert [
        line.plain for line in Text("ab 中文测试").wrap(console, 8, overflow=overflow)
    ] == ["ab 中文", "测试"]
    assert [
        line.plain
        for line in Text("ab 한국어테스트").wrap(console, 14, overflow=overflow)
    ] == ["ab ", "한국어테스트"]
    assert [
        line.plain
        for line in Text("ab 한국어中文").wrap(console, 12, overflow=overflow)
    ] == ["ab 한국어中", "文"]
    assert [
        line.plain
        for line in Text("abcd 한국어中文").wrap(console, 10, overflow=overflow)
    ] == ["abcd ", "한국어中文"]

    # Open straight quote carried across an unquoted CJK word still closes properly on the later word.
    assert [
        line.plain
        for line in Text('节点"北京 中间无引号测试 机房"OrderService').wrap(
            console, 14, overflow=overflow
        )
    ] == ['节点"北京 中间', "无引号测试 机", '房"', "OrderService"]
    assert [
        line.plain
        for line in Text("提示：'开端 毫无引号的一段长中文 结尾'结束").wrap(
            console, 14, overflow=overflow
        )
    ] == ["提示：'开端 毫", "无引号的一段长", "中文 结尾'结束"]


def test_lazy_single_unicode_version_resolution_in_wrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """divide_line does 0 UNICODE_VERSION lookups on ASCII and 1 on multi-word CJK/emoji."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    real_get = os.environ.get
    lookups = 0

    def counting_get(key: str, default: str | None = None) -> str | None:
        nonlocal lookups
        if key == "UNICODE_VERSION":
            lookups += 1
        return real_get(key, default)

    monkeypatch.setattr(os.environ, "get", counting_get)

    # Pure ASCII divide_line (fits, wraps, folds) performs 0 UNICODE_VERSION lookups.
    lookups = 0
    divide_line(
        "the quick brown fox jumps over the lazy dog superlongasciiword", 12, fold=True
    )
    divide_line(
        "the quick brown fox jumps over the lazy dog superlongasciiword", 12, fold=False
    )
    assert lookups == 0

    # Multi-word CJK + emoji + ZWJ + quoted divide_line resolves UNICODE_VERSION exactly once.
    lookups = 0
    divide_line(
        'Err: 状态=ℹ\ufe0f，正在重试 "北京 机房状态" 中文测试很长的一句话 ab 中文测试 🚀🔥',
        12,
        fold=True,
    )
    assert lookups == 1


def test_lazy_single_unicode_version_resolution_in_adjust_line_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Segment.adjust_line_length does 0 lookups on ASCII and 1 per non-ASCII line."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    real_get = os.environ.get
    lookups = 0

    def counting_get(key: str, default: str | None = None) -> str | None:
        nonlocal lookups
        if key == "UNICODE_VERSION":
            lookups += 1
        return real_get(key, default)

    monkeypatch.setattr(os.environ, "get", counting_get)

    # Pure ASCII Segment.adjust_line_length (pad, exact, crop) performs 0 lookups.
    ascii_line = [Segment("hello "), Segment("world "), Segment("rich")]
    lookups = 0
    Segment.adjust_line_length(ascii_line, 24, pad=True)
    Segment.adjust_line_length(ascii_line, 16, pad=True)
    Segment.adjust_line_length(ascii_line, 9, pad=True)
    assert lookups == 0

    # Multi-segment CJK/ZWJ/emoji Segment.adjust_line_length resolves once per call.
    wide_line = [
        Segment("中文"),
        Segment("テスト"),
        Segment("❤\u200d🔥"),
        Segment("🚀"),
        Segment("你好"),
    ]
    for target in (20, 14, 7):
        lookups = 0
        Segment.adjust_line_length(wide_line, target, pad=True)
        assert lookups == 1


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_extended_cjk_fullwidth_punctuation_and_currency_kinsoku(
    overflow: Literal["fold", "ellipsis"],
) -> None:
    """Fullwidth ・ー〜％ stay attached to preceding char and ￥＄ stay attached to following char."""
    console = _make_console(width=40)

    assert [
        line.plain
        for line in Text("内存使用率95％").wrap(console, 12, overflow=overflow)
    ] == ["内存使用率", "95％"]
    assert [
        line.plain
        for line in Text("商品总价￥128").wrap(console, 10, overflow=overflow)
    ] == ["商品总价", "￥128"]
    assert [
        line.plain for line in Text("价格＄99").wrap(console, 6, overflow=overflow)
    ] == ["价格", "＄99"]
    assert [
        line.plain for line in Text("约翰・史密斯").wrap(console, 4, overflow=overflow)
    ] == ["约", "翰・", "史密", "斯"]
    assert [
        line.plain
        for line in Text("时间10点〜12点").wrap(console, 8, overflow=overflow)
    ] == ["时间10", "点〜12点"]
    assert [
        line.plain
        for line in Text("アプリケーション").wrap(console, 8, overflow=overflow)
    ] == ["アプリ", "ケーショ", "ン"]

    # Boundary widths stay monotonic and lossless without crashes or hangs.
    for sample in (
        "内存使用率95％",
        "商品总价￥128",
        "价格＄99",
        "约翰・史密斯",
        "时间10点〜12点",
        "アプリケーション",
    ):
        for width in (1, 2, 3, 4):
            breaks = divide_line(sample, width, fold=(overflow == "fold"))
            _assert_strictly_monotonic(breaks, len(sample))
            assert "".join(_slice_by_breaks(sample, breaks)) == sample

    # End-to-end narrow Panel rendering preserves kinsoku and exact borders.
    panel_console = _make_console(width=14)
    panel_console.print(Panel("商品总价￥128", box=box.SQUARE))
    panel_lines = panel_console.export_text(styles=False).splitlines()
    assert {cell_len(line) for line in panel_lines} == {14}
    inner_lines = [line[2:-2].rstrip() for line in panel_lines[1:-1]]
    assert inner_lines == ["商品总价", "￥128"]


def test_cjk_smart_quotes_around_ascii_identifiers_relax_under_ellipsis() -> None:
    """Chinese smart quotes “”‘’ around ASCII identifiers relax cleanly without ellipsis truncation."""
    console = _make_console(width=40)

    assert [
        line.plain
        for line in Text("使用“PostgreSQL”文档").wrap(console, 10, overflow="ellipsis")
    ] == ["使用“", "PostgreSQL", "”文档"]
    assert [
        line.plain
        for line in Text("使用“PostgreSQL”文档").wrap(console, 11, overflow="ellipsis")
    ] == ["使用", "“PostgreSQL", "”文档"]
    assert [
        line.plain
        for line in Text("节点“OrderService”异常").wrap(
            console, 12, overflow="ellipsis"
        )
    ] == ["节点“", "OrderService", "”异常"]
    assert [
        line.plain
        for line in Text("使用‘TypeScript’开发").wrap(console, 10, overflow="ellipsis")
    ] == ["使用‘", "TypeScript", "’开发"]
    assert [
        line.plain
        for line in Text("使用‘TypeScript’开发").wrap(console, 11, overflow="ellipsis")
    ] == ["使用", "‘TypeScript", "’开发"]

    # Opening quotes/brackets followed by tokens starting with . / : / ! stay intact.
    assert [
        line.plain
        for line in Text("使用“.gitignore”文档").wrap(console, 10, overflow="ellipsis")
    ] == ["使用“", ".gitignore", "”文档"]
    assert [
        line.plain
        for line in Text("编辑“./config.yml”文件").wrap(
            console, 12, overflow="ellipsis"
        )
    ] == ["编辑“", "./config.yml", "”文件"]
    assert [
        line.plain
        for line in Text("配置“:8080/health”接口").wrap(
            console, 12, overflow="ellipsis"
        )
    ] == ["配置“", ":8080/health", "”接口"]
    assert [
        line.plain
        for line in Text("添加“!important”标记").wrap(console, 10, overflow="ellipsis")
    ] == ["添加“", "!important", "”标记"]
    assert [
        line.plain
        for line in Text("使用（.gitignore）文档").wrap(
            console, 10, overflow="ellipsis"
        )
    ] == ["使用（", ".gitignore", "）文档"]

    # Boundary widths 1 and 2 stay monotonic and lossless.
    for width in (1, 2):
        for fold in (False, True):
            breaks = divide_line("使用“PostgreSQL”文档", width, fold=fold)
            _assert_strictly_monotonic(breaks, len("使用“PostgreSQL”文档"))
            assert "".join(_slice_by_breaks("使用“PostgreSQL”文档", breaks)) == (
                "使用“PostgreSQL”文档"
            )

    # Controls: pure non-CJK smart quotes and ASCII parentheses stay upstream-identical.
    assert [
        line.plain
        for line in Text("“PostgreSQL”").wrap(console, 10, overflow="ellipsis")
    ] == ["“PostgreS…"]
    assert [
        line.plain
        for line in Text("使用(PostgreSQL)文档").wrap(console, 10, overflow="ellipsis")
    ] == ["使用", "(PostgreS…", "文档"]

    # End-to-end narrow Table rendering wraps smart-quoted ASCII identifiers with zero truncation.
    table_console = _make_console(width=16)
    table = Table(box=box.SQUARE, expand=True)
    table.add_column("详情")
    table.add_row("节点“OrderService”异常")
    table_console.print(table)
    rendered = table_console.export_text(styles=False).splitlines()
    assert {cell_len(line) for line in rendered} == {16}
    body_cells = [line.split("│")[1].strip() for line in rendered[3:-1]]
    assert body_cells == ["节点“", "OrderService", "”异常"]
    assert "…" not in "".join(body_cells)


def test_exact_two_char_cjk_dash_and_ellipsis_pairs_stay_intact() -> None:
    """Exact 2-char —— and …… pairs stay unbroken under fold and ellipsis without tearing."""
    console = _make_console(width=40)

    # Break allowed after exact 2-char pair even between ASCII identifiers.
    for overflow in ("ellipsis", "fold"):
        assert [
            line.plain
            for line in Text("说明：OrderService——BillingSync切换").wrap(
                console, 16, overflow=overflow
            )
        ] == ["说明：", "OrderService——", "BillingSync切换"]

    # Ellipsis relaxation keeps —— and …… as atomic 2-cell pieces.
    assert [
        line.plain
        for line in Text("OrderService——订单核心服务").wrap(
            console, 12, overflow="ellipsis"
        )
    ] == ["OrderService", "——订单核心服", "务"]
    assert [
        line.plain
        for line in Text("OrderService——订单核心服务").wrap(
            console, 13, overflow="ellipsis"
        )
    ] == ["OrderService", "——订单核心服", "务"]
    assert [
        line.plain
        for line in Text("OrderService……订单核心服务").wrap(
            console, 12, overflow="ellipsis"
        )
    ] == ["OrderService", "……订单核心服", "务"]

    # Fold mode keeps exact 2-char —— and …… atomic at odd width boundaries.
    assert [
        line.plain
        for line in Text("OrderService——订单核心服务").wrap(
            console, 13, overflow="fold"
        )
    ] == ["OrderService", "——订单核心服", "务"]
    assert [
        line.plain
        for line in Text("Connecting……正在连接节点").wrap(console, 11, overflow="fold")
    ] == ["Connecting", "……正在连接", "节点"]
    assert [
        line.plain
        for line in Text("https://example.com——文档").wrap(console, 20, overflow="fold")
    ] == ["https://example.com", "——文档"]
    for overflow in ("fold", "ellipsis"):
        assert [
            line.plain
            for line in Text("（含《配置》）——说明").wrap(console, 7, overflow=overflow)
        ] == ["（含", "《配", "置》）", "——说明"]
        assert [
            line.plain
            for line in Text("  OrderService——说明").wrap(
                console, 15, overflow=overflow
            )
        ] == ["  OrderService", "——说明"]

    # Quoted CJK segmentation path also allows breaking after exact 2-char pairs.
    assert [
        line.plain
        for line in Text('说明："OrderService"——BillingSync切换').wrap(
            console, 18, overflow="ellipsis"
        )
    ] == ["说明：", '"OrderService"——', "BillingSync切换"]
    assert [
        line.plain
        for line in Text('说明：OrderService——"BillingSync"切换').wrap(
            console, 16, overflow="ellipsis"
        )
    ] == ["说明：", "OrderService——", '"BillingSync"切', "换"]

    # Boundary widths 1 and 2 never hang and keep pairs intact at width=2.
    for overflow in ("fold", "ellipsis"):
        assert [
            line.plain for line in Text("中——文").wrap(console, 2, overflow=overflow)
        ] == ["中", "——", "文"]
    assert [
        line.plain for line in Text("中——文").wrap(console, 1, overflow="ellipsis")
    ] == ["…"]
    assert [
        line.plain for line in Text("中——文").wrap(console, 1, overflow="fold")
    ] == [" ", "—", "—", " "]

    # 3+ consecutive — / … runs are NOT treated as exact 2-char pairs (existing parity).
    assert [
        line.plain for line in Text("中———").wrap(console, 3, overflow="ellipsis")
    ] == ["中—", "——"]
    assert [
        line.plain for line in Text("中…………").wrap(console, 3, overflow="ellipsis")
    ] == ["中…", "………"]
    assert [
        line.plain for line in Text("中……………").wrap(console, 3, overflow="ellipsis")
    ] == ["中…", "………", "…"]

    # End-to-end narrow Table & Panel rendering keep —— intact with zero ellipsis truncation.
    table_console = _make_console(width=17)
    table = Table(box=box.SQUARE, expand=True)
    table.add_column("说明")
    table.add_row("OrderService——订单核心服务")
    table_console.print(table)
    table_lines = table_console.export_text(styles=False).splitlines()
    assert {cell_len(line) for line in table_lines} == {17}
    body_cells = [line.split("│")[1].strip() for line in table_lines[3:-1]]
    assert body_cells == ["OrderService", "——订单核心服", "务"]
    assert "…" not in "".join(body_cells)

    panel_console = _make_console(width=11)
    panel_console.print(Panel("（含《配置》）——说明", box=box.SQUARE))
    panel_lines = panel_console.export_text(styles=False).splitlines()
    assert {cell_len(line) for line in panel_lines} == {11}
    panel_inner = [line[2:-2].rstrip() for line in panel_lines[1:-1]]
    assert panel_inner == ["（含", "《配", "置》）", "——说明"]


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_adjacent_straight_quotes_from_ascii_to_cjk_split_cleanly(
    overflow: Literal["fold", "ellipsis"],
) -> None:
    """Adjacent straight quotes closing ASCII and opening CJK break between the quotes."""
    console = _make_console(width=40)

    assert [
        line.plain
        for line in Text('节点"BJ""上海"超时').wrap(console, 9, overflow=overflow)
    ] == ['节点"BJ"', '"上海"超', "时"]
    assert [
        line.plain
        for line in Text('状态："OK""中文"').wrap(console, 11, overflow=overflow)
    ] == ['状态："OK"', '"中文"']
    assert [
        line.plain
        for line in Text("节点'BJ''上海'超时").wrap(console, 9, overflow=overflow)
    ] == ["节点'BJ'", "'上海'超", "时"]
    assert [
        line.plain
        for line in Text("状态：'OK''中文'").wrap(console, 11, overflow=overflow)
    ] == ["状态：'OK'", "'中文'"]

    # Multi-quote closing run followed by an opening quote keeps closing run intact.
    assert [
        line.plain
        for line in Text('节点"""BJ""""上海"超时').wrap(console, 13, overflow=overflow)
    ] == ['节点"""BJ"""', '"上海"超时']

    # Controls: ASCII-to-ASCII adjacent quotes, triple quotes, and Korean eojeols stay intact.
    assert [
        line.plain
        for line in Text('node"BJ""SH"中文').wrap(console, 12, overflow=overflow)
    ] == ['node"BJ""SH"', "中文"]
    assert [
        line.plain
        for line in Text('hello "world""again"').wrap(console, 14, overflow=overflow)
    ] == ["hello ", '"world""again"']
    assert [
        line.plain
        for line in Text("한국어 'AB''CD' 테스트").wrap(console, 14, overflow=overflow)
    ] == ["한국어 ", "'AB''CD' ", "테스트"]

    # End-to-end narrow Panel rendering keeps opening quote attached to CJK.
    panel_console = _make_console(width=13)
    panel_console.print(Panel('节点"BJ""上海"超时', box=box.SQUARE))
    panel_lines = panel_console.export_text(styles=False).splitlines()
    assert {cell_len(line) for line in panel_lines} == {13}
    panel_inner = [line[2:-2].rstrip() for line in panel_lines[1:-1]]
    assert panel_inner == ['节点"BJ"', '"上海"超', "时"]


def test_cjk_compiled_regexes_match_predicates_exhaustively() -> None:
    """_CJK_CHAR_RE, _CJK_NON_HANGUL_RE, and _DOUBLE_CELL_NON_HANGUL_RE match predicate functions identically."""
    import rich._wrap as wrap_module
    from rich.cells import _DOUBLE_CELL_RE

    cjk_char_re = wrap_module._CJK_CHAR_RE
    cjk_non_hangul_re = wrap_module._CJK_NON_HANGUL_RE
    double_cell_non_hangul_re = wrap_module._DOUBLE_CELL_NON_HANGUL_RE
    is_cjk_char = wrap_module._is_cjk_char
    is_cjk_non_hangul = wrap_module._is_cjk_non_hangul
    is_hangul_char = wrap_module._is_hangul_char

    # Exhaustive check across all 65,536 BMP codepoints + astral boundaries
    codepoints = list(range(0x10000)) + [
        0x10000,
        0x1F600,
        0x1FFFF,
        0x20000,
        0x20001,
        0x2A6DF,
        0x2F800,
        0x2FFFF,
        0x30000,
        0x3134A,
        0x3FFFF,
        0x40000,
        0x10FFFF,
    ]
    for cp in codepoints:
        ch = chr(cp)
        assert (cjk_char_re.search(ch) is not None) == is_cjk_char(
            ch
        ), f"Mismatch in _CJK_CHAR_RE at U+{cp:04X}"
        assert (cjk_non_hangul_re.search(ch) is not None) == is_cjk_non_hangul(
            ch
        ), f"Mismatch in _CJK_NON_HANGUL_RE at U+{cp:04X}"
        assert (double_cell_non_hangul_re.fullmatch(ch) is not None) == (
            _DOUBLE_CELL_RE.fullmatch(ch) is not None and not is_hangul_char(ch)
        ), f"Mismatch in _DOUBLE_CELL_NON_HANGUL_RE at U+{cp:04X}"


def test_pack_cjk_word_single_pass_fast_path_differential_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-pass pure-CJK fast path in _pack_cjk_word matches general path bit-for-bit."""
    import rich._wrap as wrap_module

    pack_cjk_word = wrap_module._pack_cjk_word
    is_cjk_char = wrap_module._is_cjk_char
    is_cjk_non_hangul = wrap_module._is_cjk_non_hangul

    # Verify the fast path truly skips split_graphemes for pure double-cell CJK
    def fail_split_graphemes(*args: object, **kwargs: object) -> object:
        raise AssertionError("split_graphemes should be bypassed by pure-CJK fast path")

    with monkeypatch.context() as ctx:
        ctx.setattr(wrap_module, "split_graphemes", fail_split_graphemes)
        fast_only_breaks: list[int] = []
        assert pack_cjk_word(
            "中文测试，标点处理。",
            "中文测试，标点处理。",
            0,
            0,
            6,
            True,
            0,
            fast_only_breaks,
            is_cjk=is_cjk_char,
            unicode_version="17.0.0",
        ) == (4, 0, 0)
        assert fast_only_breaks == [3, 6, 8]
        fast_non_hangul_breaks: list[int] = []
        assert pack_cjk_word(
            "中文测试，标点处理。",
            "中文测试，标点处理。",
            0,
            0,
            6,
            True,
            0,
            fast_non_hangul_breaks,
            is_cjk=is_cjk_non_hangul,
            unicode_version="17.0.0",
        ) == (4, 0, 0)
        assert fast_non_hangul_breaks == [3, 6, 8]

    # Wrapper lambdas fail `is _is_cjk_char` / `is _is_cjk_non_hangul` identity checks,
    # forcing execution of the general split_graphemes + _segment_cjk_units path.
    def general_is_cjk(ch: str) -> bool:
        return is_cjk_char(ch)

    def general_is_cjk_non_hangul(ch: str) -> bool:
        return is_cjk_non_hangul(ch)

    cores = (
        "中",
        "中文",
        "中文测试字符串，包含标点！",
        "现代终端排版系统需要精确处理简体中文、繁體中文、日本語、한국어。",
        "アプリケーション開発フレームワークです",
        "현대터미널조판시스템한글테스트",
        "ＡＢＣＤＥＦＧ０１２３４５６７８９",
        "中。。。。",
        "（（（中）））",
        "中、。！？；：）】》」』",
        "（【《「『中）",
        "（）",
        "中）（文",
        "（中）（文）",
        "中。。。。（（（文）））。。。。",
        "（中）文（测）试，标点：处理！",
    )

    for core in cores:
        for width in (1, 2, 3, 4, 5, 6, 7, 10, 20):
            for fold in (True, False):
                for start, cell_offset, trailing_width in (
                    (0, 0, 0),
                    (0, 0, 1),
                    (5, 2, 0),
                    (5, 4, 1),
                    (12, 3, 2),
                ):
                    for fast_fn, ref_fn in (
                        (is_cjk_char, general_is_cjk),
                        (is_cjk_non_hangul, general_is_cjk_non_hangul),
                    ):
                        fast_breaks: list[int] = []
                        ref_breaks: list[int] = []
                        fast_res = pack_cjk_word(
                            core,
                            core,
                            trailing_width,
                            start,
                            width,
                            fold,
                            cell_offset,
                            fast_breaks,
                            is_cjk=fast_fn,
                            open_double=1,
                            open_single=1,
                            unicode_version="17.0.0",
                        )
                        ref_res = pack_cjk_word(
                            core,
                            core,
                            trailing_width,
                            start,
                            width,
                            fold,
                            cell_offset,
                            ref_breaks,
                            is_cjk=ref_fn,
                            open_double=1,
                            open_single=1,
                            unicode_version="17.0.0",
                        )
                        assert fast_res == ref_res, (
                            f"Result mismatch core={core!r} w={width} fold={fold} "
                            f"start={start} off={cell_offset} fn={fast_fn.__name__}: "
                            f"{fast_res} != {ref_res}"
                        )
                        assert fast_breaks == ref_breaks, (
                            f"Breaks mismatch core={core!r} w={width} fold={fold} "
                            f"start={start} off={cell_offset} fn={fast_fn.__name__}: "
                            f"{fast_breaks} != {ref_breaks}"
                        )

    # Also test end-to-end divide_line on mixed spaces + pure CJK, Hangul, kinsoku runs
    sentences = (
        "中文测试 现代终端排版系统需要精确处理简体中文。",
        "hello 中文测试，标点处理！ world",
        "한국어 테스트 현대터미널조판시스템한글테스트",
        "prefix 中。。。。 （（（文））） suffix",
        "  leading  中文测试  ",
        "",
        "   ",
    )
    for sentence in sentences:
        for width in (1, 2, 3, 4, 5, 6, 10, 20):
            for fold in (True, False):
                breaks = divide_line(sentence, width, fold=fold)
                _assert_strictly_monotonic(breaks, len(sentence))


def test_divide_line_unicode_version_parameter_and_env_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """divide_line(..., unicode_version=canonical) skips _resolve_version while 'auto' tracks UNICODE_VERSION."""
    import rich._wrap as wrap_module
    from rich._unicode_data import _resolve_version

    resolve_calls: list[str] = []

    def spy_resolve(version: str) -> str:
        resolve_calls.append(version)
        return _resolve_version(version)

    monkeypatch.setattr(wrap_module, "_resolve_version", spy_resolve)

    # Canonical version skips _resolve_version completely
    assert divide_line("中文测试，标点处理。", 6, unicode_version="17.0.0") == [
        3,
        6,
        8,
    ]
    assert divide_line("中文测试，标点处理。", 6, unicode_version="4.1.0") == [
        3,
        6,
        8,
    ]
    assert resolve_calls == []

    # Pure ASCII with default "auto" also skips _resolve_version completely
    assert divide_line("hello world foo bar", 6, unicode_version="auto") == [6, 12, 16]
    assert resolve_calls == []

    # Live env changes are reflected when unicode_version="auto"
    rockets = "🚀" * 4
    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    assert divide_line(rockets, 4, unicode_version="auto") == []
    assert resolve_calls == ["auto"]

    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    assert divide_line(rockets, 4, unicode_version="auto") == [2]
    assert resolve_calls == ["auto", "auto"]

    # Explicit canonical unicode_version ignores UNICODE_VERSION env and skips _resolve_version
    resolve_calls.clear()
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    assert divide_line(rockets, 4, unicode_version="8.0.0") == []
    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    assert divide_line(rockets, 4, unicode_version="17.0.0") == [2]
    assert resolve_calls == []

    # re_word.finditer matches words() across tricky whitespace cases
    for sample in ("", "   ", "  hello  world  ", "\u3000中文\u3000测试\u3000"):
        from_finditer = [
            (m.start(), m.end(), m.group(0))
            for m in wrap_module.re_word.finditer(sample)
        ]
        assert from_finditer == list(wrap_module.words(sample))


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_cjk_smart_quotes_between_ascii_tokens_wrap_cleanly(
    overflow: Literal["fold", "ellipsis"],
) -> None:
    """Chinese smart quotes “”‘’ around ASCII tokens break before opening and after closing quotes."""
    console = _make_console(width=40)

    # Opening double smart quote after ASCII before ASCII breaks cleanly before “.
    assert [
        line.plain
        for line in Text("调用API“v2.0”文档").wrap(console, 8, overflow=overflow)
    ] == ["调用API", "“v2.0”文", "档"]

    # Closing double smart quote after ASCII before ASCII breaks cleanly after ”.
    assert [
        line.plain
        for line in Text("节点“API”OrderService超时").wrap(
            console, 16, overflow=overflow
        )
    ] == ["节点“API”", "OrderService超时"]

    # ASCII opening bracket wrapping smart-quoted ASCII breaks before ( without stranding ).
    assert [
        line.plain
        for line in Text("调用API(“v2.0”)文档").wrap(console, 10, overflow=overflow)
    ] == ["调用API", "(“v2.0”)文", "档"]

    # Single smart quotes ‘ ’ break before opening ‘, propagate through (, and break after
    # closing ’ when not an ASCII-internal apostrophe (alnum + ’ + alnum stays intact).
    assert [
        line.plain
        for line in Text("调用API‘v2.0’文档").wrap(console, 8, overflow=overflow)
    ] == ["调用API", "‘v2.0’文", "档"]
    assert [
        line.plain
        for line in Text("节点‘API’ OrderService超时").wrap(
            console, 16, overflow=overflow
        )
    ] == ["节点‘API’ ", "OrderService超时"]
    assert [
        line.plain
        for line in Text("节点‘API’OrderService超时").wrap(
            console, 17, overflow=overflow
        )
    ] == ["节点", "‘API’OrderService", "超时"]
    assert [
        line.plain
        for line in Text("调用API(‘v2.0’)文档").wrap(console, 10, overflow=overflow)
    ] == ["调用API", "(‘v2.0’)文", "档"]
    assert [
        line.plain
        for line in Text("‘API’OrderService超时").wrap(console, 17, overflow=overflow)
    ] == ["‘API’OrderService", "超时"]

    # Quoted segmentation path (containing straight quotes + smart quotes) maintains full parity.
    assert [
        line.plain
        for line in Text('"v1"调用API“v2.0”文档').wrap(console, 11, overflow=overflow)
    ] == ['"v1"调用API', "“v2.0”文档"]
    assert [
        line.plain
        for line in Text('"v1"节点“API”OrderService超时').wrap(
            console, 16, overflow=overflow
        )
    ] == ['"v1"节点“API”', "OrderService超时"]
    assert [
        line.plain
        for line in Text('"v1"调用API(“v2.0”)文档').wrap(console, 11, overflow=overflow)
    ] == ['"v1"调用API', "(“v2.0”)文", "档"]
    assert [
        line.plain
        for line in Text('"v1"节点‘API’测试').wrap(console, 12, overflow=overflow)
    ] == ['"v1"节点', "‘API’测试"]
    assert [
        line.plain
        for line in Text('"v1"节点‘API’OrderService超时').wrap(
            console, 17, overflow=overflow
        )
    ] == ['"v1"节点', "‘API’OrderService", "超时"]

    # Empty smart quotes break cleanly before following ASCII and clear single-quote state.
    assert [
        line.plain
        for line in Text("节点“”OrderService超时").wrap(console, 16, overflow=overflow)
    ] == ["节点“”", "OrderService超时"]
    assert [
        line.plain
        for line in Text("节点‘’OrderService超时").wrap(console, 16, overflow=overflow)
    ] == ["节点‘’", "OrderService超时"]
    assert [
        line.plain
        for line in Text("节点‘’don’t测试").wrap(console, 10, overflow=overflow)
    ] == ["节点‘’", "don’t测试"]

    # Controls: English smart apostrophes stay completely intact in both unquoted and quoted paths.
    assert [
        line.plain for line in Text("中文don’t测试").wrap(console, 8, overflow=overflow)
    ] == ["中文", "don’t测", "试"]
    assert [
        line.plain for line in Text("中文don’t测试").wrap(console, 5, overflow=overflow)
    ] == ["中文", "don’t", "测试"]
    assert [
        line.plain
        for line in Text("节点‘北京’don’t测试").wrap(console, 14, overflow=overflow)
    ] == ["节点‘北京’", "don’t测试"]
    assert [
        line.plain
        for line in Text('"v1"中文don’t测试').wrap(console, 12, overflow=overflow)
    ] == ['"v1"中文', "don’t测试"]
    assert [
        line.plain
        for line in Text("使用(’90s)文档").wrap(console, 7, overflow=overflow)
    ] == ["使用", "(’90s)", "文档"]
    assert [
        line.plain
        for line in Text("使用“’90s”文档").wrap(console, 7, overflow=overflow)
    ] == ["使用", "“’90s”", "文档"]

    # Controls: dot-files in smart quotes stay intact without splitting . or “ from .gitignore.
    assert [
        line.plain
        for line in Text("使用“.gitignore”文档").wrap(console, 12, overflow=overflow)
    ] == ["使用", "“.gitignore”", "文档"]
    assert [
        line.plain
        for line in Text("调用API“.gitignore”文档").wrap(console, 12, overflow=overflow)
    ] == ["调用API", "“.gitignore”", "文档"]

    # Narrow boundary widths stay strictly monotonic and lossless.
    for sample in (
        "调用API“v2.0”文档",
        "节点“API”OrderService超时",
        "调用API(“v2.0”)文档",
        "调用API‘v2.0’文档",
        "节点‘API’OrderService超时",
        "中文don’t测试",
        "使用“.gitignore”文档",
    ):
        for width in (1, 2, 3, 4):
            breaks = divide_line(sample, width, fold=(overflow == "fold"))
            _assert_strictly_monotonic(breaks, len(sample))
            assert "".join(_slice_by_breaks(sample, breaks)) == sample


def test_cjk_smart_quotes_between_ascii_tokens_controls_and_containers() -> None:
    """Ellipsis/pure-non-CJK controls and narrow Table/Panel rendering stay exact."""
    console = _make_console(width=40)

    # Apostrophe stays unbroken even under ellipsis relaxation at narrower widths.
    assert [
        line.plain
        for line in Text("中文don’t测试").wrap(console, 4, overflow="ellipsis")
    ] == ["中文", "don…", "测试"]

    # Pure non-CJK smart quotes never enter _pack_cjk_word and remain upstream-identical.
    assert [
        line.plain
        for line in Text("“PostgreSQL”").wrap(console, 10, overflow="ellipsis")
    ] == ["“PostgreS…"]
    assert [
        line.plain for line in Text("“PostgreSQL”").wrap(console, 10, overflow="fold")
    ] == ["“PostgreSQ", "L”"]

    # a“ non-orphan relaxation at width=2 stays preserved under ellipsis.
    assert [
        line.plain for line in Text("a“中").wrap(console, 2, overflow="ellipsis")
    ] == ["a“", "中"]

    # Narrow Panel end-to-end rendering preserves exact border widths.
    panel_console_1 = _make_console(width=12)
    panel_console_1.print(Panel("调用API“v2.0”文档", box=box.SQUARE))
    panel_lines_1 = panel_console_1.export_text(styles=False).splitlines()
    assert {cell_len(line) for line in panel_lines_1} == {12}
    assert [line[2:-2].rstrip() for line in panel_lines_1[1:-1]] == [
        "调用API",
        "“v2.0”文",
        "档",
    ]

    panel_console_2 = _make_console(width=20)
    panel_console_2.print(Panel("节点“API”OrderService超时", box=box.SQUARE))
    panel_lines_2 = panel_console_2.export_text(styles=False).splitlines()
    assert {cell_len(line) for line in panel_lines_2} == {20}
    assert [line[2:-2].rstrip() for line in panel_lines_2[1:-1]] == [
        "节点“API”",
        "OrderService超时",
    ]

    # Narrow Table end-to-end rendering preserves exact border widths with zero ellipsis.
    table_console_1 = _make_console(width=12)
    table_1 = Table(box=box.SQUARE, expand=True)
    table_1.add_column("详情")
    table_1.add_row("调用API“v2.0”文档")
    table_console_1.print(table_1)
    rendered_1 = table_console_1.export_text(styles=False).splitlines()
    assert {cell_len(line) for line in rendered_1} == {12}
    body_1 = [line.split("│")[1].strip() for line in rendered_1[3:-1]]
    assert body_1 == ["调用API", "“v2.0”文", "档"]
    assert "…" not in "".join(body_1)

    table_console_2 = _make_console(width=20)
    table_2 = Table(box=box.SQUARE, expand=True)
    table_2.add_column("详情")
    table_2.add_row("节点“API”OrderService超时")
    table_console_2.print(table_2)
    rendered_2 = table_console_2.export_text(styles=False).splitlines()
    assert {cell_len(line) for line in rendered_2} == {20}
    body_2 = [line.split("│")[1].strip() for line in rendered_2[3:-1]]
    assert body_2 == ["节点“API”", "OrderService超时"]
    assert "…" not in "".join(body_2)


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_single_smart_quoted_english_contractions_stay_intact(
    overflow: Literal["fold", "ellipsis"],
) -> None:
    """English contractions inside single smart quotes ‘...’ stay intact while real closing ’ still breaks."""
    console = _make_console(width=40)

    # Single-word and multi-word contractions inside single smart quotes.
    assert [
        line.plain
        for line in Text("中文‘don’t’测试").wrap(console, 9, overflow=overflow)
    ] == ["中文", "‘don’t’测", "试"]
    assert [
        line.plain for line in Text("中文‘don’t’").wrap(console, 9, overflow=overflow)
    ] == ["中文", "‘don’t’"]
    assert [
        line.plain
        for line in Text("报错‘doesn’t exist’异常").wrap(console, 11, overflow=overflow)
    ] == ["报错", "‘doesn’t ", "exist’异常"]
    assert [
        line.plain
        for line in Text("她说‘I’m fine’测试").wrap(console, 7, overflow=overflow)
    ] == ["她说", "‘I’m ", "fine’测", "试"]
    assert [
        line.plain
        for line in Text("节点‘don’t’测试").wrap(console, 11, overflow=overflow)
    ] == ["节点‘don’t’", "测试"]
    assert [
        line.plain
        for line in Text('"v1"中文‘don’t’测试').wrap(console, 13, overflow=overflow)
    ] == ['"v1"中文', "‘don’t’测试"]
    assert [
        line.plain
        for line in Text("中文‘o’clock’测试").wrap(console, 10, overflow=overflow)
    ] == ["中文", "‘o’clock’", "测试"]
    assert [
        line.plain
        for line in Text("中文‘O’Brien’测试").wrap(console, 10, overflow=overflow)
    ] == ["中文", "‘O’Brien’", "测试"]
    assert [
        line.plain
        for line in Text("中文‘rock’n’roll’测试").wrap(console, 14, overflow=overflow)
    ] == ["中文", "‘rock’n’roll’", "测试"]

    # Multi-word quote entering _pack_cjk_word via remaining-space packing and multiple contractions.
    assert [
        line.plain
        for line in Text("中文 报错‘doesn’t exist’异常").wrap(
            console, 14, overflow=overflow
        )
    ] == ["中文 报错", "‘doesn’t ", "exist’异常"]
    assert [
        line.plain
        for line in Text("她说‘I’m sure he’s fine’测试").wrap(
            console, 7, overflow=overflow
        )
    ] == ["她说", "‘I’m ", "sure ", "he’s ", "fine’测", "试"]
    assert [
        line.plain
        for line in Text("节点‘don’t和中文’测试").wrap(console, 9, overflow=overflow)
    ] == ["节点", "‘don’t和", "中文’测试"]

    # Multiline and unclosed single smart quotes keep contractions intact.
    assert [
        line.plain
        for line in Text(
            "他说：‘don’t worry about it,\neverything will be fine.’"
        ).wrap(console, 11, overflow=overflow)
    ] == [
        "他说：",
        "‘don’t ",
        "worry about",
        "it,",
        "everything ",
        "will be ",
        "fine.’",
    ]
    assert [
        line.plain
        for line in Text("她说‘I’m sorry").wrap(console, 7, overflow=overflow)
    ] == ["她说", "‘I’m ", "sorry"]

    # Nested straight quotes inside single smart quotes keep contractions intact and break after ’.
    assert [
        line.plain
        for line in Text('节点‘don’t"hi"’OrderService超时').wrap(
            console, 12, overflow=overflow
        )
    ] == ["节点", '‘don’t"hi"’', "OrderService", "超时"]
    assert [
        line.plain
        for line in Text('他说‘don’t say "hi"’OrderService测试').wrap(
            console, 9, overflow=overflow
        )
    ][:3] == ["他说", "‘don’t ", 'say "hi"’']
    assert [
        line.plain
        for line in Text('他说‘don’t say "hi"’OrderService测试').wrap(
            console, 16, overflow=overflow
        )
    ] == ["他说‘don’t say ", '"hi"’', "OrderService测试"]

    # Closing ’ followed by possessive/contraction or ASCII alnum never splits mid-token.
    assert [
        line.plain
        for line in Text("节点‘API’OrderService’s测试").wrap(
            console, 22, overflow=overflow
        )
    ] == ["节点", "‘API’OrderService’s测", "试"]
    assert [
        line.plain
        for line in Text("节点‘API’OrderService’s测试").wrap(
            console, 20, overflow=overflow
        )
    ] == ["节点", "‘API’OrderService’s", "测试"]
    assert [
        line.plain
        for line in Text("节点‘API’don’t测试").wrap(console, 13, overflow=overflow)
    ] == ["节点", "‘API’don’t测", "试"]
    assert [
        line.plain
        for line in Text("节点‘API’don’t测试").wrap(console, 10, overflow=overflow)
    ] == ["节点", "‘API’don’t", "测试"]
    assert [
        line.plain for line in Text("中文‘a’b").wrap(console, 7, overflow=overflow)
    ] == ["中文", "‘a’b"]

    # Contrasts: closing ’ before CJK, space, or punctuation still breaks cleanly.
    assert [
        line.plain for line in Text("中文‘abc’测试").wrap(console, 8, overflow=overflow)
    ] == ["中文", "‘abc’测", "试"]
    assert [
        line.plain for line in Text("中文‘abc’测试").wrap(console, 9, overflow=overflow)
    ] == ["中文‘abc’", "测试"]
    assert [
        line.plain
        for line in Text("节点‘API’“v2.0”测试").wrap(console, 10, overflow=overflow)
    ] == ["节点‘API’", "“v2.0”测试"]
    assert [
        line.plain
        for line in Text("节点‘API’。OrderService").wrap(console, 12, overflow=overflow)
    ] == ["节点‘API’。", "OrderService"]

    if overflow == "ellipsis":
        assert [
            line.plain
            for line in Text("中文‘don’t’测试").wrap(console, 5, overflow="ellipsis")
        ] == ["中文‘", "don’t", "’测试"]

    # Pathological repeated internal apostrophes stay linear, monotonic, and lossless.
    long_unclosed = "中‘" + "a’b" * 1000 + "测试"
    unclosed_breaks = divide_line(long_unclosed, 10, fold=(overflow == "fold"))
    _assert_strictly_monotonic(unclosed_breaks, len(long_unclosed))
    assert "".join(_slice_by_breaks(long_unclosed, unclosed_breaks)) == long_unclosed

    long_words = "中‘a’b " * 1000
    words_breaks = divide_line(long_words, 6, fold=(overflow == "fold"))
    _assert_strictly_monotonic(words_breaks, len(long_words))
    assert "".join(_slice_by_breaks(long_words, words_breaks)) == long_words


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_leading_smart_apostrophe_after_opening_straight_quote_stays_intact(
    overflow: Literal["fold", "ellipsis"],
) -> None:
    """Leading smart apostrophe after an opening straight quote stays attached to the word."""
    console = _make_console(width=40)

    assert [
        line.plain
        for line in Text('使用 "’90s"文档').wrap(console, 7, overflow=overflow)
    ] == ["使用 ", '"’90s"', "文档"]
    assert [
        line.plain
        for line in Text('使用 "’90s"文档').wrap(console, 10, overflow=overflow)
    ] == ["使用 ", '"’90s"文档']
    assert [
        line.plain
        for line in Text("使用 '’90s'文档").wrap(console, 7, overflow=overflow)
    ] == ["使用 ", "'’90s'", "文档"]
    assert [
        line.plain
        for line in Text('测试 "’tis"文档').wrap(console, 7, overflow=overflow)
    ] == ["测试 ", '"’tis"', "文档"]
    assert [
        line.plain
        for line in Text('调用API"’90s"文档').wrap(console, 9, overflow=overflow)
    ] == ["调用", 'API"’90s"', "文档"]
    assert [
        line.plain
        for line in Text('使用"’90s"文档').wrap(console, 7, overflow=overflow)
    ] == ["使用", '"’90s"', "文档"]
    assert [
        line.plain
        for line in Text('中文“引用”"’90s"文档').wrap(console, 10, overflow=overflow)
    ] == ["中文“引用”", '"’90s"文档']
    assert [
        line.plain
        for line in Text('节点‘"’90s"’OrderService超时').wrap(
            console, 14, overflow=overflow
        )
    ] == ['节点‘"’90s"’', "OrderService超", "时"]

    # Contrasts: straight quotes after closing smart quotes keep their existing behavior.
    assert [
        line.plain
        for line in Text('中文“引用”"后缀"').wrap(console, 10, overflow=overflow)
    ] == ["中文“引用”", '"后缀"']
    assert [
        line.plain
        for line in Text('"中文“引用”"后缀').wrap(console, 12, overflow=overflow)
    ] == ['"中文“引用”"', "后缀"]
    assert [
        line.plain
        for line in Text('中文‘引用’"后缀"').wrap(console, 10, overflow=overflow)
    ] == ["中文‘引用’", '"后缀"']

    if overflow == "ellipsis":
        assert [
            line.plain
            for line in Text('使用 "’90s"文档').wrap(console, 5, overflow="ellipsis")
        ] == ["使用 ", '"’90…', "文档"]
        assert [
            line.plain
            for line in Text("使用“’90s”文档").wrap(console, 4, overflow="ellipsis")
        ] == ["使用", "“", "’90s", "”文", "档"]


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_keycap_emojis_adjacent_to_single_quotes_wrap_cleanly(
    overflow: Literal["fold", "ellipsis"],
) -> None:
    """Keycap emojis adjacent to single quotes do not invert quote parity or rip quotes."""
    console = _make_console(width=40)

    # Real-user spaceless Chinese + keycap emoji + single-quoted ASCII tokens.
    sample_spaceless = "1️⃣'OrderService'正常，2️⃣'PaymentService'异常"
    assert [
        line.plain
        for line in Text(sample_spaceless).wrap(console, 20, overflow=overflow)
    ] == ["1️⃣'OrderService'正", "常，2️⃣", "'PaymentService'异常"]
    assert [
        line.plain
        for line in Text(sample_spaceless).wrap(console, 18, overflow=overflow)
    ] == ["1️⃣'OrderService'正", "常，2️⃣", "'PaymentService'异", "常"]
    assert [
        line.plain
        for line in Text(sample_spaceless).wrap(console, 16, overflow=overflow)
    ] == ["1️⃣'OrderService'", "正常，2️⃣", "'PaymentService'", "异常"]
    assert [
        line.plain
        for line in Text(sample_spaceless).wrap(console, 22, overflow=overflow)
    ] == ["1️⃣'OrderService'正常，", "2️⃣'PaymentService'异常"]

    # Space-separated words exercise _scan_quote_state across prior keycap-quoted words.
    sample_spaced = "1️⃣'OrderService' 2️⃣'PaymentService'异常"
    assert [
        line.plain for line in Text(sample_spaced).wrap(console, 20, overflow=overflow)
    ] == ["1️⃣'OrderService' 2️⃣", "'PaymentService'异常"]
    assert [
        line.plain for line in Text(sample_spaced).wrap(console, 18, overflow=overflow)
    ] == ["1️⃣'OrderService' ", "2️⃣'PaymentService'", "异常"]
    assert [
        line.plain for line in Text(sample_spaced).wrap(console, 16, overflow=overflow)
    ] == ["1️⃣'OrderService'", "2️⃣", "'PaymentService'", "异常"]

    # Smart single quotes match straight single-quote wrapping parity.
    sample_smart = "1️⃣‘OrderService’正常，2️⃣‘PaymentService’异常"
    assert [
        line.plain for line in Text(sample_smart).wrap(console, 20, overflow=overflow)
    ] == ["1️⃣‘OrderService’正", "常，2️⃣", "‘PaymentService’异常"]
    assert [
        line.plain for line in Text(sample_smart).wrap(console, 16, overflow=overflow)
    ] == ["1️⃣‘OrderService’", "正常，2️⃣", "‘PaymentService’", "异常"]

    # Every keycap digit 0️⃣..9️⃣ preserves quote parity without ripping '.
    for digit in range(10):
        next_digit = (digit + 1) % 10
        text = (
            f"{digit}\ufe0f\u20e3'Alpha'正常，{next_digit}\ufe0f\u20e3'BetaService'异常"
        )
        assert [
            line.plain for line in Text(text).wrap(console, 18, overflow=overflow)
        ] == [
            f"{digit}\ufe0f\u20e3'Alpha'正常，{next_digit}\ufe0f\u20e3",
            "'BetaService'异常",
        ]

    assert [
        line.plain
        for line in Text("0️⃣'Zero' 9️⃣'Nine'异常").wrap(console, 16, overflow=overflow)
    ] == ["0️⃣'Zero' 9️⃣", "'Nine'异常"]
    assert [
        line.plain
        for line in Text("0️⃣'Zero' 9️⃣'Nine'异常").wrap(console, 18, overflow=overflow)
    ] == ["0️⃣'Zero' 9️⃣'Nine'", "异常"]
    assert [
        line.plain
        for line in Text("#️⃣'TagA'正常，*️⃣'TagB'异常").wrap(
            console, 16, overflow=overflow
        )
    ] == ["#️⃣'TagA'正常，*️⃣", "'TagB'异常"]

    # Bare keycap emojis without VS16 (digit + U+20E3) also preserve quote parity.
    assert [
        line.plain
        for line in Text("1\u20e3'OrderService'正常，2\u20e3'PaymentService'异常").wrap(
            console, 15, overflow=overflow
        )
    ][:2] == ["1\u20e3'OrderService'", "正常，"]
    assert [
        line.plain
        for line in Text("1\u20e3'OrderService' 2️⃣'PaymentService'异常").wrap(
            console, 20, overflow=overflow
        )
    ] == ["1\u20e3'OrderService' 2️⃣", "'PaymentService'异常"]
    assert [
        line.plain
        for line in Text("1\u20e3'中'测试").wrap(console, 4, overflow=overflow)
    ] == ["1\u20e3", "'中'", "测试"]

    # Keycap emojis following straight ' or adjacent to smart ’ stay consistent.
    assert [
        line.plain
        for line in Text("中文a'1️⃣'测试").wrap(console, 5, overflow=overflow)
    ] == ["中文", "a'1️⃣'", "测试"]
    assert [
        line.plain
        for line in Text("中文a'1️⃣' 2️⃣'PaymentService'异常").wrap(
            console, 18, overflow=overflow
        )
    ] == ["中文a'1️⃣' 2️⃣", "'PaymentService'异", "常"]
    assert [
        line.plain
        for line in Text("中文‘1\u20e3’OrderService测试").wrap(
            console, 12, overflow=overflow
        )
    ] == ["中文‘1\u20e3’", "OrderService", "测试"]
    assert [
        line.plain
        for line in Text("中文‘API’1\u20e3测试").wrap(console, 9, overflow=overflow)
    ] == ["中文‘API’", "1\u20e3测试"]

    # Contractions inside single quotes right after keycap emojis stay intact.
    assert [
        line.plain
        for line in Text("1️⃣'don't'正常，2️⃣'can't'异常").wrap(
            console, 17, overflow=overflow
        )
    ] == ["1️⃣'don't'正常，2️⃣", "'can't'异常"]


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_keycap_emojis_preserve_ascii_and_nfd_apostrophes(
    overflow: Literal["fold", "ellipsis"],
) -> None:
    """NFD accented ASCII letters, plain ASCII digits, and English contractions stay intact."""
    console = _make_console(width=40)

    # NFD accented ASCII letters (combining mark, width=1) still treat '/’ as internal apostrophe.
    assert [
        line.plain
        for line in Text("中文cafe\u0301's测试").wrap(console, 7, overflow=overflow)
    ] == ["中文", "cafe\u0301's", "测试"]
    assert [
        line.plain
        for line in Text("中文cafe\u0301’s测试").wrap(console, 7, overflow=overflow)
    ] == ["中文", "cafe\u0301’s", "测试"]
    assert [
        line.plain
        for line in Text("中文re\u0301sume\u0301's测试").wrap(
            console, 9, overflow=overflow
        )
    ] == ["中文", "re\u0301sume\u0301's", "测试"]
    assert [
        line.plain
        for line in Text("中文re\u0301sume\u0301’s测试").wrap(
            console, 9, overflow=overflow
        )
    ] == ["中文", "re\u0301sume\u0301’s", "测试"]
    assert [
        line.plain
        for line in Text("cafe\u0301's 2️⃣'PaymentService'异常").wrap(
            console, 18, overflow=overflow
        )
    ] == ["cafe\u0301's 2️⃣", "'PaymentService'异", "常"]

    # Ordinary ASCII digits and contractions still treat '/’ as internal apostrophe.
    assert [
        line.plain for line in Text("中文90's测试").wrap(console, 4, overflow=overflow)
    ] == ["中文", "90's", "测试"]
    assert [
        line.plain for line in Text("中文80’s测试").wrap(console, 4, overflow=overflow)
    ] == ["中文", "80’s", "测试"]
    assert [
        line.plain
        for line in Text("中文User1's测试").wrap(console, 8, overflow=overflow)
    ] == ["中文", "User1's", "测试"]
    assert [
        line.plain
        for line in Text("90's 2️⃣'PaymentService'异常").wrap(
            console, 18, overflow=overflow
        )
    ] == ["90's 2️⃣", "'PaymentService'异", "常"]
    assert [
        line.plain
        for line in Text("User1's 2️⃣'PaymentService'异常").wrap(
            console, 18, overflow=overflow
        )
    ] == ["User1's 2️⃣", "'PaymentService'异", "常"]
    assert [
        line.plain for line in Text("中文don't测试").wrap(console, 5, overflow=overflow)
    ] == ["中文", "don't", "测试"]
    assert [
        line.plain for line in Text("中文don’t测试").wrap(console, 5, overflow=overflow)
    ] == ["中文", "don’t", "测试"]
    assert [
        line.plain
        for line in Text("中文OrderService’s测试").wrap(console, 14, overflow=overflow)
    ] == ["中文", "OrderService’s", "测试"]


def test_keycap_single_quotes_containers_and_unicode_versions() -> None:
    """Table, Panel, ellipsis overflow, and all 21 Unicode versions stay exact and bounded."""
    console = _make_console(width=40)

    # Narrow ellipsis truncates quoted tokens without stranding ' on 2️⃣ or swallowing 正.
    assert [
        line.plain
        for line in Text("1️⃣'OrderService'正常，2️⃣'PaymentService'异常").wrap(
            console, 12, overflow="ellipsis"
        )
    ] == ["1️⃣", "'OrderServi…", "正常，2️⃣", "'PaymentSer…", "异常"]

    # Panel end-to-end rendering preserves exact border width and quote integrity.
    panel_console = _make_console(width=24)
    panel_console.print(
        Panel("1️⃣'OrderService'正常，2️⃣'PaymentService'异常", box=box.SQUARE)
    )
    panel_lines = panel_console.export_text(styles=False).splitlines()
    assert {cell_len(line) for line in panel_lines} == {24}
    assert [line[2:-2].rstrip() for line in panel_lines[1:-1]] == [
        "1️⃣'OrderService'正",
        "常，2️⃣",
        "'PaymentService'异常",
    ]

    # Table end-to-end rendering preserves exact border width with zero ellipsis.
    table_console = _make_console(width=24)
    table = Table(box=box.SQUARE, expand=True)
    table.add_column("详情")
    table.add_row("1️⃣'OrderService' 2️⃣'PaymentService'异常")
    table_console.print(table)
    table_lines = table_console.export_text(styles=False).splitlines()
    assert {cell_len(line) for line in table_lines} == {24}
    body = [line.split("│")[1].strip() for line in table_lines[3:-1]]
    assert body == ["1️⃣'OrderService' 2️⃣", "'PaymentService'异常"]
    assert "…" not in "".join(body)

    # All 21 Unicode versions stay strictly monotonic, lossless, and width-bounded.
    version_samples = (
        "1️⃣'OrderService'正常，2️⃣'PaymentService'异常",
        "1️⃣'OrderService' 2️⃣'PaymentService'异常",
        "1️⃣‘OrderService’正常，2️⃣‘PaymentService’异常",
        "1\u20e3'OrderService'正常，2\u20e3'PaymentService'异常",
        "中文cafe\u0301's测试",
    )
    for unicode_version in VERSIONS:
        for sample in version_samples:
            for width in (1, 2, 4, 8, 12, 16, 20):
                for fold in (True, False):
                    breaks = divide_line(
                        sample, width, fold=fold, unicode_version=unicode_version
                    )
                    _assert_strictly_monotonic(breaks, len(sample))
                    chunks = _slice_by_breaks(sample, breaks)
                    assert "".join(chunks) == sample
                    if fold and width >= 2:
                        for chunk in chunks:
                            assert cell_len(chunk.rstrip(), unicode_version) <= width


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_balanced_straight_quotes_before_no_break_punct_wrap_cleanly(
    overflow: Literal["fold", "ellipsis"],
) -> None:
    """Balanced straight-quoted punctuation, dotfiles, ports, JSON, and pairs never trigger closing fallback."""
    console = _make_console(width=40)

    # Double-quoted CJK punctuation, dotfiles, JSON values, ports, ellipses, and em-dashes.
    assert [
        line.plain
        for line in Text('分隔符使用"，"或"；"均可').wrap(
            console, 14, overflow=overflow
        )
    ] == ['分隔符使用"，"', '或"；"均可']
    assert [
        line.plain
        for line in Text('检查：".env"配置').wrap(console, 12, overflow=overflow)
    ] == ['检查：".env"', "配置"]
    assert [
        line.plain
        for line in Text('响应:{"键":".env"}').wrap(console, 12, overflow=overflow)
    ] == ['响应:{"键":', '".env"}']
    assert [
        line.plain
        for line in Text('监听：":8080"端口').wrap(console, 12, overflow=overflow)
    ] == ["监听：", '":8080"端口']
    assert [
        line.plain
        for line in Text('他说："……算了吧"然后走了').wrap(
            console, 15, overflow=overflow
        )
    ] == ['他说："……算了', '吧"然后走了']
    assert [
        line.plain
        for line in Text('标题："——序言"正文').wrap(console, 13, overflow=overflow)
    ] == ['标题："——序', '言"正文']
    assert [
        line.plain for line in Text('"，"和"；"').wrap(console, 6, overflow=overflow)
    ] == ['"，"和', '"；"']
    assert [
        line.plain for line in Text('中文"……"').wrap(console, 6, overflow=overflow)
    ] == ["中文", '"……"']
    assert [
        line.plain
        for line in Text('中文"""，"""测试').wrap(console, 8, overflow=overflow)
    ] == ["中文", '"""，"""', "测试"]
    assert [
        line.plain
        for line in Text('节点"北京""，"测试').wrap(console, 12, overflow=overflow)
    ] == ['节点"北京"', '"，"测试']
    assert [
        line.plain
        for line in Text('节点"北京""""，"""测试').wrap(console, 12, overflow=overflow)
    ] == ['节点"北京"', '"""，"""测试']

    # Single-quote equivalents, contractions, NFD accented apostrophes, and keycap emojis.
    assert [
        line.plain
        for line in Text("检查：'.env'配置").wrap(console, 12, overflow=overflow)
    ] == ["检查：'.env'", "配置"]
    assert [
        line.plain
        for line in Text("分隔符使用'，'或'；'均可").wrap(
            console, 14, overflow=overflow
        )
    ] == ["分隔符使用'，'", "或'；'均可"]
    assert [
        line.plain
        for line in Text("测试'.env'和don't").wrap(console, 10, overflow=overflow)
    ] == ["测试'.env'", "和don't"]
    assert [
        line.plain
        for line in Text("测试'.env'和don't").wrap(console, 12, overflow=overflow)
    ] == ["测试'.env'和", "don't"]
    assert [
        line.plain
        for line in Text("测试'.env'和don't和'配置'").wrap(
            console, 10, overflow=overflow
        )
    ] == ["测试'.env'", "和don't和", "'配置'"]
    assert [
        line.plain
        for line in Text("测试'.env'和cafe\u0301's配置").wrap(
            console, 10, overflow=overflow
        )
    ] == ["测试'.env'", "和cafe\u0301's配", "置"]
    assert [
        line.plain
        for line in Text("测试'.env'和1\u20e3'a'配置").wrap(
            console, 10, overflow=overflow
        )
    ] == ["测试'.env'", "和1\u20e3'a'配置"]
    assert [
        line.plain
        for line in Text("1️⃣'.env'正常，2️⃣':8080'异常").wrap(
            console, 12, overflow=overflow
        )
    ] == ["1️⃣'.env'正", "常，2️⃣", "':8080'异常"]
    assert [
        line.plain
        for line in Text("1️⃣'.env'正常，2️⃣':8080'异常").wrap(
            console, 14, overflow=overflow
        )
    ] == ["1️⃣'.env'正常，", "2️⃣':8080'异常"]
    assert [
        line.plain
        for line in Text("1️⃣'.env'正常，2️⃣':8080'异常").wrap(
            console, 16, overflow=overflow
        )
    ] == ["1️⃣'.env'正常，2️⃣", "':8080'异常"]
    assert [
        line.plain
        for line in Text("1\u20e3'.env'正常，2\u20e3':8080'异常").wrap(
            console, 13, overflow=overflow
        )
    ] == ["1\u20e3'.env'正常，", "2\u20e3':8080'异常"]

    # Narrow ellipsis overflow keeps quoted tokens and trailing CJK intact without tearing.
    if overflow == "ellipsis":
        assert [
            line.plain
            for line in Text('检查：".env"配置').wrap(console, 4, overflow="ellipsis")
        ] == ["检", "查：", '".e…', "配置"]
        assert [
            line.plain
            for line in Text('响应:{"键":".env"}').wrap(console, 6, overflow="ellipsis")
        ] == ["响应:", '{"键":', '".env…']
        assert [
            line.plain
            for line in Text('监听：":8080"端口').wrap(console, 6, overflow="ellipsis")
        ] == ["监听：", '":808…', "端口"]
        assert [
            line.plain
            for line in Text('分隔符使用"，"或"；"均可').wrap(
                console, 3, overflow="ellipsis"
            )
        ] == ["分", "隔", "符", "使", "用", '"，', '"或', '"；', '"均', "可"]


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_unpaired_closing_straight_quote_controls_and_fallback_parity(
    overflow: Literal["fold", "ellipsis"],
) -> None:
    """Genuine unpaired closing quotes stay attached and chained fallback never overrides parity."""
    console = _make_console(width=40)

    # Positive controls: genuine unpaired closing quotes remain closing quotes.
    assert [
        line.plain for line in Text('中文"。').wrap(console, 5, overflow=overflow)
    ] == ["中", '文"。']
    assert [
        line.plain for line in Text('中文"').wrap(console, 4, overflow=overflow)
    ] == ["中", '文"']
    assert [
        line.plain for line in Text('中文"，"你好"').wrap(console, 8, overflow=overflow)
    ] == ['中文"，', '"你好"']
    assert [
        line.plain for line in Text('中文"，"你好"').wrap(console, 6, overflow=overflow)
    ] == ["中", '文"，', '"你好"']
    assert [
        line.plain for line in Text('中文"，".env"').wrap(console, 8, overflow=overflow)
    ] == ['中文"，', '".env"']
    assert [
        line.plain for line in Text('甲"。 乙"。').wrap(console, 8, overflow=overflow)
    ] == ['甲"。 ', '乙"。']
    assert [
        line.plain for line in Text('甲"。 乙"。').wrap(console, 10, overflow=overflow)
    ] == ['甲"。 ', '乙"。']
    assert [
        line.plain for line in Text('你好"…… 后来').wrap(console, 8, overflow=overflow)
    ] == ['你好"…… ', "后来"]
    assert [
        line.plain for line in Text('你好"…… 后来').wrap(console, 6, overflow=overflow)
    ] == ["你", '好"…… ', "后来"]
    assert [
        line.plain for line in Text('中文""。').wrap(console, 6, overflow=overflow)
    ] == ["中", '文""。']
    assert [
        line.plain for line in Text('中文"""。').wrap(console, 7, overflow=overflow)
    ] == ["中", '文"""。']
    assert [
        line.plain for line in Text('中文"a"，"b"').wrap(console, 10, overflow=overflow)
    ] == ['中文"a"，', '"b"']
    assert [
        line.plain for line in Text('中文"a"，"b"').wrap(console, 8, overflow=overflow)
    ] == ["中文", '"a"，"b"']

    # Even quote runs cannot open a quote, so they stay closing even with odd trailing quotes.
    assert [
        line.plain
        for line in Text('中文""。"你好 世界"').wrap(console, 6, overflow=overflow)
    ] == ["中", '文""。', '"你好 ', '世界"']
    assert [
        line.plain
        for line in Text("中文''。'你好 世界'").wrap(console, 6, overflow=overflow)
    ] == ["中", "文''。", "'你好 ", "世界'"]
    assert [
        line.plain
        for line in Text("中文\"''。'你好").wrap(console, 7, overflow=overflow)
    ] == ["中", "文\"''。", "'你好"]
    assert [
        line.plain
        for line in Text('节点"北京"""，"""测试').wrap(console, 12, overflow=overflow)
    ] == ['节点"北', '京"""，"""测', "试"]

    # Chained/mixed consecutive quotes: fallback_closing_end never overrides parity.
    assert [
        line.plain for line in Text("中文\"'，'a").wrap(console, 6, overflow=overflow)
    ] == ['中文"', "'，'a"]
    assert [
        line.plain for line in Text('中文"\'"，"').wrap(console, 6, overflow=overflow)
    ] == ["中文\"'", '"，"']
    assert [
        line.plain for line in Text('中文"\'"。').wrap(console, 6, overflow=overflow)
    ] == ["中文", '"\'"。']
    assert [
        line.plain for line in Text("中文\"'。").wrap(console, 6, overflow=overflow)
    ] == ["中", "文\"'。"]


def test_balanced_straight_quotes_containers_complexity_and_unicode_versions() -> None:
    """Panel, Table, O(N) adversarial runs, and all 21 Unicode versions stay exact and bounded."""
    # Panel end-to-end rendering preserves exact border width and quote balance.
    panel_console = _make_console(width=18)
    panel_console.print(Panel('分隔符使用"，"或"；"均可', box=box.SQUARE))
    panel_lines = panel_console.export_text(styles=False).splitlines()
    assert {cell_len(line) for line in panel_lines} == {18}
    assert [line[2:-2].rstrip() for line in panel_lines[1:-1]] == [
        '分隔符使用"，"',
        '或"；"均可',
    ]

    # Table end-to-end rendering preserves exact border width with zero ellipsis.
    table_console = _make_console(width=16)
    table = Table(box=box.SQUARE, expand=True)
    table.add_column("配置")
    table.add_row('检查：".env"配置')
    table.add_row('响应:{"键":".env"}')
    table.add_row('监听：":8080"端口')
    table_console.print(table)
    table_lines = table_console.export_text(styles=False).splitlines()
    assert {cell_len(line) for line in table_lines} == {16}
    body = [line.split("│")[1].strip() for line in table_lines[3:-1]]
    assert body == [
        '检查：".env"',
        "配置",
        '响应:{"键":',
        '".env"}',
        "监听：",
        '":8080"端口',
    ]
    assert "…" not in "".join(body)

    # Adversarial repeated fallback-triggering quote runs stay strictly O(N).
    adversarial_cases = (
        "中文" + '"，"' * 2500,
        "中文" + "'，'" * 2500,
        "中文" + "\"'" * 2501 + "，",
    )
    for sample in adversarial_cases:
        for fold in (False, True):
            start = time.perf_counter()
            breaks = divide_line(sample, 20, fold=fold)
            elapsed = time.perf_counter() - start
            _assert_strictly_monotonic(breaks, len(sample))
            assert "".join(_slice_by_breaks(sample, breaks)) == sample
            assert (
                elapsed < 0.5
            ), f"Non-linear wrap time {elapsed:.3f}s for len={len(sample)}"

    # All 21 Unicode versions stay strictly monotonic, lossless, and width-bounded.
    version_samples = (
        '分隔符使用"，"或"；"均可',
        '检查：".env"配置',
        '响应:{"键":".env"}',
        '监听：":8080"端口',
        '他说："……算了吧"然后走了',
        '标题："——序言"正文',
        "测试'.env'和don't",
        "1️⃣'.env'正常，2️⃣':8080'异常",
        '中文"，"你好"',
        '中文""。',
    )
    for unicode_version in VERSIONS:
        for sample in version_samples:
            for width in (1, 2, 4, 8, 12, 14, 15):
                for fold in (True, False):
                    breaks = divide_line(
                        sample, width, fold=fold, unicode_version=unicode_version
                    )
                    _assert_strictly_monotonic(breaks, len(sample))
                    chunks = _slice_by_breaks(sample, breaks)
                    assert "".join(chunks) == sample
                    if fold and width >= 2:
                        for chunk in chunks:
                            assert cell_len(chunk.rstrip(), unicode_version) <= width


def _regex_divide_line_ascii_baseline(
    text: str, width: int, fold: bool = True, unicode_version: str = "auto"
) -> list[int]:
    """Reference regex implementation matching pre-4A divide_line for ASCII strings."""
    if width <= 0:
        return []
    re_word = re.compile(r"\s*\S+\s*")
    breaks: list[int] = []
    cell_offset = 0
    for match in re_word.finditer(text):
        start = match.start()
        word = match.group(0)
        stripped = word.rstrip()
        word_length = (
            len(stripped)
            if stripped.isascii() and stripped.isprintable()
            else cell_len(stripped, unicode_version)
        )
        trailing = word[len(stripped) :]
        trailing_width = (
            len(trailing)
            if trailing.isascii() and trailing.isprintable()
            else cell_len(trailing, unicode_version)
        )
        word_full_length = word_length + trailing_width
        if width - cell_offset >= word_length:
            cell_offset += word_full_length
        elif word_length > width:
            if fold:
                for last, chunk in loop_last(
                    chop_cells(stripped, width, unicode_version)
                ):
                    if start:
                        breaks.append(start)
                    if last:
                        cell_offset = cell_len(chunk, unicode_version) + trailing_width
                    else:
                        start += len(chunk)
            else:
                if start:
                    breaks.append(start)
                cell_offset = word_full_length
        elif cell_offset and start:
            breaks.append(start)
            cell_offset = word_full_length
    return breaks


def test_divide_line_ascii_differential_and_trace_invariants() -> None:
    """Zero-regex ASCII divide_line matches regex baseline across spaces, folds, controls, and versions."""
    samples = (
        "",
        " ",
        "   ",
        "     ",
        "x",
        "x ",
        " x",
        " a  b ",
        "  a  b  ",
        "   a",
        "abcdef",
        "abcdefg",
        "abc ",
        "abc   ",
        "ab   cd",
        "a bcdef ",
        "a bcdefg ",
        "a b c d e",
        "a b c ",
        "hello world",
        "a  b   c    d",
        "     abcdef     ",
        "ab cdefgh ij ",
        "a\tb",
        "a\nb",
        "a\rb",
        "a\vb",
        "a\fb",
        "a\x00b",
        "a\x1bb",
        "a\x1cb",
        "a\x1fb",
        "a\x7fb",
        "   \t   ",
        "ab\x1fcd ef",
    )
    widths = (-2, 0, 1, 2, 3, 4, 5, 6, 10)
    for sample in samples:
        for width in widths:
            for fold in (True, False):
                expected = _regex_divide_line_ascii_baseline(sample, width, fold=fold)
                actual = divide_line(sample, width, fold=fold)
                assert actual == expected, (
                    f"Mismatch for {sample!r}, width={width}, fold={fold}: "
                    f"{actual!r} != {expected!r}"
                )
                if width > 0:
                    _assert_strictly_monotonic(actual, len(sample))
                    assert "".join(_slice_by_breaks(sample, actual)) == sample

    # Explicit trace invariants from Proposal #4A verified spec.
    for width in (1, 2, 3):
        for fold in (True, False):
            assert divide_line("   ", width, fold=fold) == []
    assert divide_line(" a  b ", 1, fold=True) == [1, 4]
    assert divide_line(" a  b ", 1, fold=False) == [4]
    for width in (2, 3, 4):
        for fold in (True, False):
            assert divide_line(" a  b ", width, fold=fold) == [4]
    for width in (5, 6, 10):
        for fold in (True, False):
            assert divide_line(" a  b ", width, fold=fold) == []
    assert divide_line("abcdef", 3, fold=True) == [3]
    assert divide_line("abcdef", 3, fold=False) == []
    for fold in (True, False):
        assert divide_line("ab   cd", 4, fold=fold) == [5]
        assert divide_line("abc ", 3, fold=fold) == []

    # Identical results across all 21 Unicode versions for ASCII printable inputs.
    ascii_samples = ("   ", " a  b ", "abcdef", "abc ", "ab   cd", "a bcdefg ")
    for unicode_version in VERSIONS:
        for sample in ascii_samples:
            for width in (1, 2, 3, 4, 5):
                for fold in (True, False):
                    assert divide_line(
                        sample, width, fold=fold, unicode_version=unicode_version
                    ) == _regex_divide_line_ascii_baseline(
                        sample, width, fold=fold, unicode_version=unicode_version
                    )


def test_divide_line_ascii_fast_path_bypasses_regex_and_version_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ASCII printable divide_line executes zero-regex path without calling _resolve_version or chop_cells."""

    class _FailRegex:
        def finditer(self, _text: str) -> list[re.Match[str]]:
            raise AssertionError(
                "re_word.finditer must not run on ASCII printable text"
            )

    def _fail_resolve(_version: str) -> str:
        raise AssertionError("_resolve_version must not run on ASCII printable text")

    def _fail_chop(_text: str, _width: int, _version: str = "auto") -> list[str]:
        raise AssertionError("chop_cells must not run on ASCII printable text")

    monkeypatch.setattr(rich_wrap, "re_word", _FailRegex())
    monkeypatch.setattr(rich_wrap, "_resolve_version", _fail_resolve)
    monkeypatch.setattr(rich_wrap, "chop_cells", _fail_chop)

    cases = (
        "",
        "hello",
        "   ",
        "abcdef",
        "abcdefg",
        "abc ",
        "the quick brown fox ",
        " a  b ",
        "  a  b  ",
        "ab   cd",
        "a bcdef ",
        "a bcdefg ",
    )
    for sample in cases:
        for width in (-1, 0, 1, 2, 3, 4, 5, 10):
            for fold in (True, False):
                assert divide_line(sample, width, fold=fold) == (
                    _regex_divide_line_ascii_baseline(sample, width, fold=fold)
                )

    # Non-printable ASCII characters must NOT enter the ASCII printable fast path.
    for non_printable in ("a\tb", "a\x1bb", "a\x7fb", "a\nb"):
        with pytest.raises(AssertionError, match="re_word.finditer"):
            divide_line(non_printable, 2, fold=True)


def test_divide_line_fold_keeps_cjk_pairs_on_non_cjk_tokens() -> None:
    """Folding non-CJK tokens keeps exact 2-char ——/…… pairs intact without changing runs or width=1."""
    console = _make_console(width=40)

    # Exact regression cases without adjacent CJK ideographs in the folded token.
    for text, width, expected in (
        ("2020——2026", 5, ["2020", "——202", "6"]),
        ("2020——2026", 6, ["2020——", "2026"]),
        ("2020……2026", 5, ["2020", "……202", "6"]),
        ("Python——Rust", 7, ["Python", "——Rust"]),
        ("Python……Rust", 7, ["Python", "……Rust"]),
        ("结果： loading……", 8, ["结果： ", "loading", "……"]),
        ("结果： loading——", 8, ["结果： ", "loading", "——"]),
        ("abc—— d", 4, ["abc", "—— d"]),
        ("ab—— c", 3, ["ab", "—— ", "c"]),
        ("a——……b", 2, ["a", "——", "……", "b"]),
        ("a——……b", 4, ["a——", "……b"]),
    ):
        breaks = divide_line(text, width, fold=True)
        _assert_strictly_monotonic(breaks, len(text))
        assert _slice_by_breaks(text, breaks) == expected
        # Both unstyled (can_fold_skip fast path) and styled Text.wrap match and fit within width.
        unstyled_lines = [
            line.plain for line in Text(text).wrap(console, width, overflow="fold")
        ]
        styled_lines = [
            line.plain
            for line in Text(text, style=Style(bold=True)).wrap(
                console, width, overflow="fold"
            )
        ]
        assert unstyled_lines == expected
        assert styled_lines == expected
        assert all(cell_len(line.rstrip()) <= width for line in unstyled_lines)

    # Panel default folding keeps "Python——Rust" and "Python……Rust" pairs unbroken.
    for content, expected_second in (
        ("Python——Rust", "│ ——Rust  │"),
        ("Python……Rust", "│ ……Rust  │"),
    ):
        panel_console = _make_console(width=11)
        panel_console.print(Panel(content))
        rendered = panel_console.export_text(styles=False).splitlines()
        assert rendered == [
            "╭─────────╮",
            "│ Python  │",
            expected_second,
            "╰─────────╯",
        ]
        assert {cell_len(line) for line in rendered} == {11}

    # Emoji + —— / …… (tested under Unicode 17.0.0 where emoji are double-width).
    for emoji_text, width, expected in (
        ("🚀——🔥", 3, ["🚀", "——", "🔥"]),
        ("🚀……🔥", 3, ["🚀", "……", "🔥"]),
        ("🚀a——🔥", 4, ["🚀a", "——🔥"]),
        ("🚀a……🔥", 4, ["🚀a", "……🔥"]),
        ("👨‍👩‍👧‍👦a——b", 4, ["👨‍👩‍👧‍👦a", "——b"]),
        ("🇺🇸a……b", 4, ["🇺🇸a", "……b"]),
    ):
        breaks = divide_line(emoji_text, width, fold=True, unicode_version="17.0.0")
        _assert_strictly_monotonic(breaks, len(emoji_text))
        assert _slice_by_breaks(emoji_text, breaks) == expected

    # Triple and quadruple runs are NOT exact 2-char pairs; they chop identically to chop_cells.
    for run_text, width, expected in (
        ("2020———2026", 5, ["2020—", "——202", "6"]),
        ("2020————2026", 5, ["2020—", "———20", "26"]),
        ("loading………", 8, ["loading…", "……"]),
        ("loading…………", 8, ["loading…", "………"]),
    ):
        breaks = divide_line(run_text, width, fold=True)
        _assert_strictly_monotonic(breaks, len(run_text))
        assert _slice_by_breaks(run_text, breaks) == expected
        assert expected == chop_cells(run_text, width)

    # fold=False never folds oversized non-CJK tokens.
    assert divide_line("2020——2026", 5, fold=False) == []
    assert divide_line("结果： loading……", 8, fold=False) == [4]

    # width=0, width=1, and width=2 boundary cases.
    assert divide_line("2020——2026", 0, fold=True) == []
    for sample in ("a——b", "a……b", "2020——2026", "🚀——🔥"):
        breaks_w1 = divide_line(sample, 1, fold=True)
        _assert_strictly_monotonic(breaks_w1, len(sample))
        assert _slice_by_breaks(sample, breaks_w1) == chop_cells(sample, 1)
    assert [line.plain for line in Text("a——b").wrap(console, 1, overflow="fold")] == [
        "a",
        "—",
        "—",
        "b",
    ]
    for sample, expected in (
        ("a——b", ["a", "——", "b"]),
        ("a……b", ["a", "……", "b"]),
        ("2020——2026", ["20", "20", "——", "20", "26"]),
        ("  ——", ["  ", "——"]),
        ("   ——", ["  ", " ", "——"]),
        ("\u200b——a", ["\u200b——", "a"]),
        ("a\u200b——", ["a\u200b", "——"]),
    ):
        breaks_w2 = divide_line(sample, 2, fold=True)
        _assert_strictly_monotonic(breaks_w2, len(sample))
        assert _slice_by_breaks(sample, breaks_w2) == expected
    assert [line.plain for line in Text("a——b").wrap(console, 2, overflow="fold")] == [
        "a",
        "——",
        "b",
    ]


def test_divide_line_fold_cjk_pairs_all_unicode_versions_and_can_fold_skip() -> None:
    """Across all 21 Unicode versions, pair folding keeps exact pairs intact and upholds can_fold_skip."""
    assert len(VERSIONS) == 21
    assert set(VERSIONS) >= {"4.1.0", "17.0.0"}

    exact_pair_samples = (
        "2020——2026",
        "Python——Rust",
        "loading……",
        "结果： loading……",
        "🚀——🔥",
        "🚀……🔥",
        "🚀a——🔥",
        "👨‍👩‍👧‍👦a——b",
        "🇺🇸a……b",
        "a——……b",
        "\u200b——a",
        "a\u200b——",
        "  ——",
    )
    all_samples = (
        *exact_pair_samples,
        "2020———2026",
        "2020————2026",
        "loading………",
        "loading…………",
        "a——\u0301b",
        "a—\u200d——b",
    )
    pair_midpoints = {
        sample: {
            match.start() + 1
            for match in re.finditer(r"(?<!—)——(?!—)|(?<!…)……(?!…)", sample)
        }
        for sample in exact_pair_samples
    }

    for unicode_version in VERSIONS:
        assert _slice_by_breaks(
            "2020——2026",
            divide_line("2020——2026", 5, fold=True, unicode_version=unicode_version),
        ) == ["2020", "——202", "6"]
        assert _slice_by_breaks(
            "Python——Rust",
            divide_line("Python——Rust", 7, fold=True, unicode_version=unicode_version),
        ) == ["Python", "——Rust"]
        assert _slice_by_breaks(
            "结果： loading……",
            divide_line(
                "结果： loading……", 8, fold=True, unicode_version=unicode_version
            ),
        ) == ["结果： ", "loading", "……"]
        assert _slice_by_breaks(
            "2020———2026",
            divide_line("2020———2026", 5, fold=True, unicode_version=unicode_version),
        ) == ["2020—", "——202", "6"]
        assert _slice_by_breaks(
            "2020————2026",
            divide_line("2020————2026", 5, fold=True, unicode_version=unicode_version),
        ) == ["2020—", "———20", "26"]
        assert _slice_by_breaks(
            "loading………",
            divide_line("loading………", 8, fold=True, unicode_version=unicode_version),
        ) == ["loading…", "……"]

        for sample in all_samples:
            assert rich_wrap._chop_keeping_cjk_pairs(
                sample, 1, unicode_version
            ) == chop_cells(sample, 1, unicode_version)
            for width in (2, 3, 4, 5, 6, 7, 8, 9):
                chunks = rich_wrap._chop_keeping_cjk_pairs(
                    sample, width, unicode_version
                )
                assert all(chunks)
                assert "".join(chunks) == sample
                assert all(
                    cell_len(chunk, unicode_version) <= width for chunk in chunks
                )

                breaks = divide_line(
                    sample, width, fold=True, unicode_version=unicode_version
                )
                _assert_strictly_monotonic(breaks, len(sample))
                parts = _slice_by_breaks(sample, breaks)
                assert "".join(parts) == sample
                assert all(
                    cell_len(part.rstrip(), unicode_version) <= width for part in parts
                )
                if sample in pair_midpoints:
                    assert pair_midpoints[sample].isdisjoint(breaks), (
                        f"Split pair in {sample!r} at width={width} "
                        f"version={unicode_version}: breaks={breaks!r}"
                    )

    # Verify Text.wrap fast path (can_fold_skip) and styled path both satisfy cell_len <= width.
    console = _make_console(width=40)
    for sample in all_samples:
        for width in (2, 3, 4, 5, 7, 8):
            for text_obj in (Text(sample), Text(sample, style=Style(italic=True))):
                wrapped = text_obj.wrap(console, width, overflow="fold")
                assert all(cell_len(line.plain.rstrip()) <= width for line in wrapped)


@pytest.mark.parametrize("overflow", ["fold", "ellipsis"])
def test_clreq_fullwidth_full_stop_and_middle_dot_kinsoku(
    overflow: Literal["fold", "ellipsis"],
) -> None:
    """CLREQ kinsoku forbids line-start U+FF0E (．) and U+2027 (‧)."""
    console = _make_console(width=40)

    # Fullwidth full stop (U+FF0E) in pure-CJK fast path (_DOUBLE_CELL_RE).
    assert [
        line.plain
        for line in Text("中文测试．后续").wrap(console, 8, overflow=overflow)
    ] == ["中文测", "试．后续"]
    assert [
        line.plain
        for line in Text("圆周率３．１４").wrap(console, 8, overflow=overflow)
    ] == ["圆周率", "３．１４"]
    assert [
        line.plain for line in Text("第一．准备").wrap(console, 4, overflow=overflow)
    ] == ["第", "一．", "准备"]
    # Non-oversized spaced word fast path (_DOUBLE_CELL_NON_HANGUL_RE).
    assert [
        line.plain
        for line in Text("abcde 测试．后").wrap(console, 10, overflow=overflow)
    ] == ["abcde 测", "试．后"]

    # Traditional Chinese middle dot (U+2027) matches U+00B7 (·) and U+30FB (・).
    assert [
        line.plain for line in Text("史蒂夫‧喬布斯").wrap(console, 6, overflow=overflow)
    ] == ["史蒂", "夫‧喬", "布斯"]
    assert [
        line.plain for line in Text("史蒂夫·喬布斯").wrap(console, 6, overflow=overflow)
    ] == ["史蒂", "夫·喬", "布斯"]
    assert [
        line.plain
        for line in Text("史蒂夫・喬布斯").wrap(console, 6, overflow=overflow)
    ] == ["史蒂", "夫・喬", "布斯"]
    assert [
        line.plain
        for line in Text("模組‧OrderService重啟").wrap(console, 14, overflow=overflow)
    ] == ["模組‧", "OrderService重", "啟"]

    # Straight-quote pairing (matched and unmatched fallback closing lookahead).
    assert [
        line.plain
        for line in Text('中文"你好"．后续').wrap(console, 10, overflow=overflow)
    ] == ['中文"你', '好"．后续']
    assert [
        line.plain
        for line in Text('中文"你好"‧后续').wrap(console, 10, overflow=overflow)
    ] == ['中文"你', '好"‧后续']
    assert [
        line.plain
        for line in Text('中文你好"．后续').wrap(console, 9, overflow=overflow)
    ] == ["中文你", '好"．后续']
    assert [
        line.plain
        for line in Text('中文你好"‧后续').wrap(console, 9, overflow=overflow)
    ] == ["中文你", '好"‧后续']

    # Bracket pairing (unit fits vs. relaxed/folded oversized unit).
    assert [
        line.plain
        for line in Text("中文（abcdef）‧后续").wrap(console, 14, overflow=overflow)
    ] == ["中文", "（abcdef）‧后", "续"]
    assert [
        line.plain
        for line in Text("中文（abcdef）．后续").wrap(console, 14, overflow=overflow)
    ] == ["中文", "（abcdef）．后", "续"]
    assert [
        line.plain
        for line in Text("（abcdef）‧后续").wrap(console, 11, overflow=overflow)
    ] == ["（abcdef）‧", "后续"]
    assert [
        line.plain
        for line in Text("（abcdef）‧后续").wrap(console, 10, overflow=overflow)
    ] == ["（abcdef）", "‧后续"]


def test_clreq_fullwidth_full_stop_and_middle_dot_table_and_panel() -> None:
    """Narrow Panel and Table cells never start a wrapped line with ． or ‧."""
    panel_stop = _make_console(width=12)
    panel_stop.print(Panel("中文测试．后续", box=box.SQUARE))
    stop_lines = panel_stop.export_text(styles=False).splitlines()
    assert {cell_len(line) for line in stop_lines} == {12}
    assert [line[2:-2].rstrip() for line in stop_lines[1:-1]] == [
        "中文测",
        "试．后续",
    ]

    panel_dot = _make_console(width=10)
    panel_dot.print(Panel("史蒂夫‧喬布斯", box=box.SQUARE))
    dot_lines = panel_dot.export_text(styles=False).splitlines()
    assert {cell_len(line) for line in dot_lines} == {10}
    assert [line[2:-2].rstrip() for line in dot_lines[1:-1]] == [
        "史蒂",
        "夫‧喬",
        "布斯",
    ]

    table_console = _make_console(width=23)
    table = Table(box=box.SQUARE, padding=(0, 1))
    table.add_column("中文", width=8)
    table.add_column("姓名", width=6)
    table.add_row("中文测试．后续", "史蒂夫‧喬布斯")
    table.add_row("圆周率３．１４", "史蒂夫‧喬布斯")
    table_console.print(table)
    table_lines = table_console.export_text(styles=False).splitlines()
    assert len({cell_len(line) for line in table_lines}) == 1
    data_rows = [line for line in table_lines if line.startswith("│")][1:]
    col_a = [row.split("│")[1].strip() for row in data_rows]
    col_b = [row.split("│")[2].strip() for row in data_rows]
    assert col_a == ["中文测", "试．后续", "", "圆周率", "３．１４", ""]
    assert col_b == ["史蒂", "夫‧喬", "布斯", "史蒂", "夫‧喬", "布斯"]
    assert all(not cell.startswith(("．", "‧")) for cell in (*col_a, *col_b))


def test_clreq_fullwidth_full_stop_and_middle_dot_edges_versions_and_ascii() -> None:
    """Narrow widths, leading/consecutive marks, all 21 Unicode versions, and ASCII stay sound."""
    assert len(VERSIONS) == 21
    assert {"4.1.0", "17.0.0"} <= set(VERSIONS)

    samples = (
        "中文测试．后续",
        "圆周率３．１４",
        "第一．准备",
        "史蒂夫‧喬布斯",
        "．后续",
        "‧後續",
        "中文．．后续",
        "中文‧‧後續",
        "．．．",
        "‧‧‧",
        '中文"你好"．后续',
        "（abcdef）‧后续",
    )
    for fold in (True, False):
        for sample in samples:
            for width in (1, 2, 3, 4):
                breaks = divide_line(sample, width, fold=fold)
                _assert_strictly_monotonic(breaks, len(sample))
                parts = _slice_by_breaks(sample, breaks)
                assert all(parts)
                assert "".join(parts) == sample
                if fold and width >= 2:
                    assert all(cell_len(part.rstrip()) <= width for part in parts)

        for unicode_version in VERSIONS:
            assert _slice_by_breaks(
                "中文测试．后续",
                divide_line(
                    "中文测试．后续", 8, fold=fold, unicode_version=unicode_version
                ),
            ) == ["中文测", "试．后续"]
            assert _slice_by_breaks(
                "圆周率３．１４",
                divide_line(
                    "圆周率３．１４", 8, fold=fold, unicode_version=unicode_version
                ),
            ) == ["圆周率", "３．１４"]
            assert _slice_by_breaks(
                "第一．准备",
                divide_line(
                    "第一．准备", 4, fold=fold, unicode_version=unicode_version
                ),
            ) == ["第", "一．", "准备"]
            assert _slice_by_breaks(
                "史蒂夫‧喬布斯",
                divide_line(
                    "史蒂夫‧喬布斯", 6, fold=fold, unicode_version=unicode_version
                ),
            ) == ["史蒂", "夫‧喬", "布斯"]
            assert _slice_by_breaks(
                '中文"你好"．后续',
                divide_line(
                    '中文"你好"．后续', 10, fold=fold, unicode_version=unicode_version
                ),
            ) == ['中文"你', '好"．后续']
            assert _slice_by_breaks(
                "（abcdef）‧后续",
                divide_line(
                    "（abcdef）‧后续", 10, fold=fold, unicode_version=unicode_version
                ),
            ) == ["（abcdef）", "‧后续"]

    # Pure ASCII/English wrapping is untouched.
    ascii_sample = "The quick brown fox. Jumps over, the lazy dog."
    assert _slice_by_breaks(ascii_sample, divide_line(ascii_sample, 12, fold=True)) == [
        "The quick ",
        "brown fox. ",
        "Jumps over, ",
        "the lazy ",
        "dog.",
    ]
    assert _slice_by_breaks(
        ascii_sample, divide_line(ascii_sample, 12, fold=False)
    ) == [
        "The quick ",
        "brown fox. ",
        "Jumps over, ",
        "the lazy ",
        "dog.",
    ]
    console = _make_console(width=40)
    assert [
        line.plain
        for line in Text("hello.world foo.bar").wrap(console, 8, overflow="fold")
    ] == ["hello.wo", "rld ", "foo.bar"]
    assert [
        line.plain
        for line in Text("hello.world foo.bar").wrap(console, 8, overflow="ellipsis")
    ] == ["hello.w…", "foo.bar"]
