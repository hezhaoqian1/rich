"""Regression tests for CJK soft-wrapping and full-width punctuation kinsoku (Design 2-Hybrid)."""

from __future__ import annotations

import io
from typing import Literal

import pytest

from rich import box
from rich._unicode_data._versions import VERSIONS
from rich._wrap import divide_line
from rich.cells import cell_len
from rich.console import Console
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
