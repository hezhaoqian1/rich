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
