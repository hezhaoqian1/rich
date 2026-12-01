from __future__ import annotations

import io
import logging
import os
import re
from datetime import datetime

import pytest

from rich._log_render import LogRender
from rich._unicode_data._versions import VERSIONS
from rich.cells import cell_len
from rich.console import Console
from rich.emoji import EmojiVariant
from rich.logging import RichHandler
from rich.style import Style
from rich.table import Table
from rich.text import Span, Text


def _message_column(line: str, marker: str, unicode_version: str = "auto") -> int:
    """Return the 0-based terminal cell column where *marker* starts on *line*."""
    index = line.index(marker)
    return cell_len(line[:index], unicode_version=unicode_version)


def _make_record(
    levelname: str,
    message: str,
    created: float,
    *,
    levelno: int = logging.INFO,
) -> logging.LogRecord:
    record = logging.LogRecord(
        name="wide_chars_logging_test",
        level=levelno,
        pathname="app.py",
        lineno=42,
        msg=message,
        args=(),
        exc_info=None,
    )
    record.levelname = levelname
    record.created = created
    return record


def test_console_log_cjk_repeated_timestamp_alignment() -> None:
    """Repeated CJK timestamps must pad using cell width, not codepoint length."""
    fixed_dt = datetime(2026, 1, 2, 12, 34, 56)
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=80,
        color_system=None,
        log_time_format="[%H时%M分%S秒]",
        get_datetime=lambda: fixed_dt,
    )

    console.log("MSG_ROW_1")
    console.log("MSG_ROW_2")

    lines = buffer.getvalue().splitlines()
    assert len(lines) == 2

    expected_time = "[12时34分56秒]"
    assert lines[0].startswith(expected_time)
    assert lines[1].startswith(" " * cell_len(expected_time))

    col_1 = _message_column(lines[0], "MSG_ROW_1")
    col_2 = _message_column(lines[1], "MSG_ROW_2")
    assert col_1 == cell_len(expected_time) + 1
    assert col_2 == col_1


@pytest.mark.parametrize("time_format", ["[🕒 %X]", "[1️⃣ %X]"])
def test_console_log_emoji_repeated_and_new_second_alignment(
    time_format: str,
) -> None:
    """Emoji timestamps must align across repeated seconds and new seconds."""
    timestamps = iter(
        [
            datetime(2026, 1, 2, 12, 34, 56),
            datetime(2026, 1, 2, 12, 34, 56),
            datetime(2026, 1, 2, 12, 34, 57),
            datetime(2026, 1, 2, 12, 34, 57),
        ]
    )
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=80,
        color_system=None,
        log_time_format=time_format,
        get_datetime=lambda: next(timestamps),
    )

    markers = ["MSG_1", "MSG_2", "MSG_3", "MSG_4"]
    for marker in markers:
        console.log(marker)

    lines = buffer.getvalue().splitlines()
    assert len(lines) == 4

    t1 = datetime(2026, 1, 2, 12, 34, 56).strftime(time_format)
    t2 = datetime(2026, 1, 2, 12, 34, 57).strftime(time_format)
    expected_col = cell_len(t1) + 1
    assert cell_len(t2) == cell_len(t1)

    assert lines[0].startswith(t1)
    assert lines[1].startswith(" " * cell_len(t1))
    assert lines[2].startswith(t2)
    assert lines[3].startswith(" " * cell_len(t2))

    cols = [_message_column(line, marker) for line, marker in zip(lines, markers)]
    assert cols == [expected_col] * 4


def test_console_log_callable_time_format_cjk_repeated_alignment() -> None:
    """FormatTimeCallable returning styled Text aligns on repeated timestamps."""
    fixed_dt = datetime(2026, 1, 2, 12, 34, 56)

    def format_time(dt: datetime) -> Text:
        return Text(dt.strftime("[%H时%M分%S秒]"), style="bold cyan")

    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=80,
        color_system=None,
        log_time_format=format_time,
        get_datetime=lambda: fixed_dt,
    )

    console.log("CALLABLE_1")
    console.log("CALLABLE_2")

    lines = buffer.getvalue().splitlines()
    assert len(lines) == 2
    assert _message_column(lines[0], "CALLABLE_1") == _message_column(
        lines[1], "CALLABLE_2"
    )


def test_rich_handler_get_level_text_ascii_and_wide_chars() -> None:
    """RichHandler.get_level_text pads to 8 terminal cells without truncating long names."""
    handler = RichHandler(
        console=Console(file=io.StringIO(), width=80, color_system=None),
        enable_link_path=False,
    )
    created = datetime(2026, 1, 2, 12, 34, 56).timestamp()

    for ascii_level in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        level_text = handler.get_level_text(_make_record(ascii_level, "msg", created))
        assert level_text.plain == ascii_level.ljust(8)
        assert level_text.cell_len == 8
        assert level_text.spans == [
            Span(0, len(level_text.plain), f"logging.level.{ascii_level.lower()}")
        ]

    for wide_level in ("信息", "警告", "严重错误", "🚀", "❤\u200d🔥", "❤️\u200d🔥"):
        level_text = handler.get_level_text(_make_record(wide_level, "msg", created))
        assert level_text.cell_len == 8
        assert level_text.plain.startswith(wide_level)
        trailing = level_text.plain[len(wide_level) :]
        assert trailing == " " * len(trailing)
        assert level_text.spans == [
            Span(0, len(level_text.plain), f"logging.level.{wide_level.lower()}")
        ]

    long_cjk = "超长中文级别"
    long_text = handler.get_level_text(_make_record(long_cjk, "msg", created))
    assert long_text.plain == long_cjk
    assert long_text.cell_len == cell_len(long_cjk) == 12

    long_ascii = "SUPERLONGLEVEL"
    long_ascii_text = handler.get_level_text(_make_record(long_ascii, "msg", created))
    assert long_ascii_text.plain == long_ascii
    assert long_ascii_text.cell_len == len(long_ascii)


def test_rich_handler_mixed_levels_vertical_alignment() -> None:
    """Chinese, emoji, and ASCII levels <= 8 cells align messages at the same column."""
    created = datetime(2026, 1, 2, 12, 34, 56).timestamp()
    buffer = io.StringIO()
    console = Console(file=buffer, width=80, color_system=None)
    handler = RichHandler(
        console=console,
        log_time_format="[%H时%M分%S秒]",
        omit_repeated_times=True,
        enable_link_path=False,
    )

    levels = [
        "DEBUG",
        "信息",
        "警告",
        "严重错误",
        "WARNING",
        "🚀",
        "❤\u200d🔥",
        "❤️\u200d🔥",
    ]
    for index, level_name in enumerate(levels):
        handler.emit(_make_record(level_name, f"ENTRY_{index}", created))

    lines = buffer.getvalue().splitlines()
    assert len(lines) == len(levels)

    expected_col = cell_len("[12时34分56秒]") + 1 + 8 + 1
    actual_cols = [
        _message_column(line, f"ENTRY_{index}") for index, line in enumerate(lines)
    ]
    assert actual_cols == [expected_col] * len(levels)

    # Longer >8-cell name must not be truncated and must not gain bogus ljust spaces.
    long_buffer = io.StringIO()
    long_handler = RichHandler(
        console=Console(file=long_buffer, width=80, color_system=None),
        log_time_format="[%H:%M:%S]",
        enable_link_path=False,
    )
    long_name = "超长中文级别"
    long_handler.emit(_make_record(long_name, "LONG_MSG", created))
    long_line = long_buffer.getvalue().splitlines()[0]
    assert long_name in long_line
    assert _message_column(long_line, "LONG_MSG") == (
        cell_len("[12:34:56]") + 1 + cell_len(long_name) + 1
    )


def test_rich_handler_with_add_level_name_restores_global_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end logging.addLevelName test cleanly restores global logging levels."""
    custom_levels: dict[int, str] = {
        logging.INFO: "信息",
        logging.WARNING: "警告",
        logging.ERROR: "严重错误",
    }

    buffer = io.StringIO()
    console = Console(file=buffer, width=80, color_system=None)
    handler = RichHandler(
        console=console,
        log_time_format="[%H时%M分%S秒]",
        omit_repeated_times=True,
        enable_link_path=False,
    )
    fixed_ts = datetime(2026, 1, 2, 12, 34, 56).timestamp()

    class _FixedTimeFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            record.created = fixed_ts
            return True

    handler.addFilter(_FixedTimeFilter())
    logger = logging.getLogger("test_wide_chars_logging_add_level_name")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(handler)

    try:
        with monkeypatch.context() as mp:
            mp.setattr(logging, "_levelToName", logging._levelToName.copy())
            mp.setattr(logging, "_nameToLevel", logging._nameToLevel.copy())
            for level, custom_name in custom_levels.items():
                logging.addLevelName(level, custom_name)

            logger.debug("LOG_0")
            logger.info("LOG_1")
            logger.warning("LOG_2")
            logger.error("LOG_3")
            logger.critical("LOG_4")
    finally:
        logger.removeHandler(handler)

    # Confirm both forward and reverse global logging level tables are cleanly restored.
    assert logging.getLevelName(logging.INFO) == "INFO"
    assert logging.getLevelName(logging.WARNING) == "WARNING"
    assert logging.getLevelName(logging.ERROR) == "ERROR"
    for custom_name in custom_levels.values():
        assert logging.getLevelName(custom_name) == f"Level {custom_name}"

    lines = buffer.getvalue().splitlines()
    assert len(lines) == 5
    expected_col = cell_len("[12时34分56秒]") + 1 + 8 + 1
    cols = [_message_column(line, f"LOG_{i}") for i, line in enumerate(lines)]
    assert cols == [expected_col] * 5


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_logging_alignment_across_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch, unicode_version: str
) -> None:
    """Timestamp and level padding align across all 21 bundled Unicode versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    fixed_dt = datetime(2026, 1, 2, 12, 34, 56)
    created = fixed_dt.timestamp()

    # 1. Repeated timestamp alignment across CJK & emoji formats
    for time_format in ("[%H时%M分%S秒]", "[🕒 %X]", "[1️⃣ %X]"):
        buf = io.StringIO()
        console = Console(
            file=buf,
            width=80,
            color_system=None,
            log_time_format=time_format,
            get_datetime=lambda: fixed_dt,
        )
        console.log("T1")
        console.log("T2")
        lines = buf.getvalue().splitlines()
        assert len(lines) == 2
        expected_time_col = (
            cell_len(fixed_dt.strftime(time_format), unicode_version=unicode_version)
            + 1
        )
        assert _message_column(lines[0], "T1", unicode_version) == expected_time_col
        assert _message_column(lines[1], "T2", unicode_version) == expected_time_col

    # 2. RichHandler emoji & CJK level alignment + long name non-truncation
    handler_buf = io.StringIO()
    handler = RichHandler(
        console=Console(file=handler_buf, width=80, color_system=None),
        log_time_format="[🕒 %X]",
        omit_repeated_times=True,
        enable_link_path=False,
    )
    levels = ["DEBUG", "信息", "严重错误", "🚀", "❤\u200d🔥", "❤️\u200d🔥"]
    for idx, level_name in enumerate(levels):
        record = _make_record(level_name, f"L{idx}", created)
        assert handler.get_level_text(record).cell_len == 8
        handler.emit(record)

    rendered = handler_buf.getvalue().splitlines()
    assert len(rendered) == len(levels)
    expected_msg_col = (
        cell_len(fixed_dt.strftime("[🕒 %X]"), unicode_version=unicode_version)
        + 1
        + 8
        + 1
    )
    cols = [
        _message_column(line, f"L{idx}", unicode_version)
        for idx, line in enumerate(rendered)
    ]
    assert cols == [expected_msg_col] * len(levels)

    long_record = _make_record("超长中文级别", "LONG", created)
    long_level_text = handler.get_level_text(long_record)
    assert long_level_text.plain == "超长中文级别"
    assert long_level_text.cell_len == 12


_REPRO_TIME = datetime(2026, 12, 1, 8, 29, 58)
_REPRO_TIME_FMT = "[%m/%d/%y %H:%M:%S]"
_REPRO_MESSAGE = "你好世界🚀中文日志消息👍🏽"
_REPRO_EXPECTED_TOKENS = (
    "你",
    "好",
    "世",
    "界",
    "🚀",
    "中",
    "文",
    "日",
    "志",
    "消",
    "息",
    "👍🏽",
)


def _make_narrow_console(width: int) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=60,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system=None,
        markup=False,
        highlight=False,
        _environ={},
    )


def _make_narrow_record(
    message: str,
    *,
    pathname: str = "<string>",
    lineno: int = 78,
    level: int = logging.INFO,
    created: float | None = None,
) -> logging.LogRecord:
    record = logging.LogRecord(
        name="test.wide_chars",
        level=level,
        pathname=pathname,
        lineno=lineno,
        msg=message,
        args=(),
        exc_info=None,
    )
    record.created = _REPRO_TIME.timestamp() if created is None else created
    return record


def _inner_column_widths(
    console: Console,
    log_render: LogRender,
    *,
    message: str,
    path: str,
    line_no: int,
    level: Text = Text("INFO    "),
) -> list[int]:
    table = log_render(
        console,
        [Text(message)],
        log_time=_REPRO_TIME,
        time_format=_REPRO_TIME_FMT,
        level=level,
        path=path,
        line_no=line_no,
    )
    widths = table._calculate_column_widths(console, console.options)
    assert sum(widths) <= console.width
    return [
        width - table._get_padding_width(column._index)
        for width, column in zip(widths, table.columns)
    ]


@pytest.mark.parametrize(
    ("console_width", "expected_inner"),
    [
        (36, [12, 8, 2, 11]),
        (40, [16, 8, 2, 11]),
        (42, [18, 8, 2, 11]),
        (48, [19, 8, 7, 11]),
        (60, [19, 8, 19, 11]),
        (80, [19, 8, 39, 11]),
    ],
)
def test_log_render_and_rich_handler_repro_column_widths_and_cjk_preservation(
    console_width: int,
    expected_inner: list[int],
) -> None:
    """Repro case keeps message inner width >= 2 at w=36..80 and preserves all CJK & emoji."""
    console = _make_narrow_console(console_width)
    log_render = LogRender(
        show_time=True,
        show_level=True,
        show_path=True,
        time_format=_REPRO_TIME_FMT,
        omit_repeated_times=True,
        level_width=None,
    )
    inner = _inner_column_widths(
        console,
        log_render,
        message=_REPRO_MESSAGE,
        path="<string>",
        line_no=78,
    )
    assert inner == expected_inner

    handler_console = _make_narrow_console(console_width)
    handler = RichHandler(
        console=handler_console,
        show_time=True,
        show_level=True,
        show_path=True,
        enable_link_path=False,
        omit_repeated_times=True,
        log_time_format=_REPRO_TIME_FMT,
    )
    handler.emit(_make_narrow_record(_REPRO_MESSAGE, pathname="<string>", lineno=78))
    lines = handler_console.export_text(styles=False).splitlines()

    assert lines
    assert all(cell_len(line) == console_width for line in lines)
    joined = "".join(lines)
    for token in _REPRO_EXPECTED_TOKENS:
        assert token in joined

    if console_width == 36:
        # Date portion stays intact on line 0 without splitting "[12/01/26", 1 wide char/line
        assert "[12/01/26" in lines[0]
        assert "08:29:58]" in lines[1]
        assert "你" in lines[0]
        assert "好" in lines[1]
    if console_width >= 36:
        # "<string>:78" remains unbroken on the first line
        assert "<string>:78" in lines[0]
    if console_width >= 48:
        # Full timestamp stays on a single line
        assert "[12/01/26 08:29:58]" in lines[0]


@pytest.mark.parametrize("console_width", [36, 40, 42, 48])
def test_rich_handler_omit_repeated_times_vertical_alignment_and_cjk_intact(
    console_width: int,
) -> None:
    """Record 1 and Record 2 with omit_repeated_times=True stay vertically aligned without CJK loss."""
    msg1 = "第一条中文🚀"
    msg2 = "第二条中文👍🏽"
    rec1 = _make_narrow_record(msg1, pathname="<string>", lineno=78)
    rec2 = _make_narrow_record(msg2, pathname="<string>", lineno=78)

    console_render = _make_narrow_console(console_width)
    handler_render = RichHandler(
        console=console_render,
        show_time=True,
        show_level=True,
        show_path=True,
        enable_link_path=False,
        omit_repeated_times=True,
        log_time_format=_REPRO_TIME_FMT,
    )
    table1 = handler_render.render(
        record=rec1,
        traceback=None,
        message_renderable=handler_render.render_message(rec1, msg1),
    )
    table2 = handler_render.render(
        record=rec2,
        traceback=None,
        message_renderable=handler_render.render_message(rec2, msg2),
    )
    assert isinstance(table1, Table)
    assert isinstance(table2, Table)
    assert table1._calculate_column_widths(
        console_render, console_render.options
    ) == table2._calculate_column_widths(console_render, console_render.options)

    console = _make_narrow_console(console_width)
    handler = RichHandler(
        console=console,
        show_time=True,
        show_level=True,
        show_path=True,
        enable_link_path=False,
        omit_repeated_times=True,
        log_time_format=_REPRO_TIME_FMT,
    )
    handler.emit(rec1)
    lines1 = console.export_text(styles=False, clear=True).splitlines()
    handler.emit(rec2)
    lines2 = console.export_text(styles=False, clear=True).splitlines()

    assert lines1
    assert lines2
    assert all(cell_len(line) == console_width for line in lines1 + lines2)

    # Exact vertical alignment: INFO and message start at the exact same cell column on both records
    info_col1 = cell_len(lines1[0].split("INFO", 1)[0])
    info_col2 = cell_len(lines2[0].split("INFO", 1)[0])
    assert info_col1 == info_col2

    msg_col1 = cell_len(lines1[0].split("第", 1)[0])
    msg_col2 = cell_len(lines2[0].split("第", 1)[0])
    assert msg_col1 == msg_col2

    # Repeated timestamp on Record 2 is omitted (spaces only before INFO)
    assert lines2[0][:info_col2].strip() == ""
    if console_width >= 36:
        path_col1 = cell_len(lines1[0].split("<string>:78", 1)[0])
        path_col2 = cell_len(lines2[0].split("<string>:78", 1)[0])
        assert path_col1 == path_col2

    joined1 = "".join(lines1)
    joined2 = "".join(lines2)
    for token in ("第", "一", "条", "中", "文", "🚀"):
        assert token in joined1
    for token in ("第", "二", "条", "中", "文", "👍🏽"):
        assert token in joined2


@pytest.mark.parametrize("console_width", [36, 40, 48, 60, 80])
def test_rich_handler_realistic_filename_preserves_cjk_and_emoji(
    console_width: int,
) -> None:
    """Realistic path 'order_service.py:142' keeps message inner_width >= 2 and preserves CJK/emoji."""
    console = _make_narrow_console(console_width)
    log_render = LogRender(
        show_time=True,
        show_level=True,
        show_path=True,
        time_format=_REPRO_TIME_FMT,
        omit_repeated_times=True,
        level_width=None,
    )
    inner = _inner_column_widths(
        console,
        log_render,
        message=_REPRO_MESSAGE,
        path="order_service.py",
        line_no=142,
    )
    assert inner[2] >= 2
    if console_width == 60:
        assert inner == [19, 8, 10, 20]
    elif console_width == 80:
        assert inner == [19, 8, 30, 20]

    handler_console = _make_narrow_console(console_width)
    handler = RichHandler(
        console=handler_console,
        show_time=True,
        show_level=True,
        show_path=True,
        enable_link_path=False,
        omit_repeated_times=True,
        log_time_format=_REPRO_TIME_FMT,
    )
    handler.emit(
        _make_narrow_record(
            _REPRO_MESSAGE,
            pathname="/srv/app/order_service.py",
            lineno=142,
        )
    )
    lines = handler_console.export_text(styles=False).splitlines()
    assert lines
    assert all(cell_len(line) == console_width for line in lines)
    joined = "".join(lines)
    for token in _REPRO_EXPECTED_TOKENS:
        assert token in joined


def test_log_render_default_console_log_layout_narrow_cjk() -> None:
    """LogRender with show_level=False (Console.log layout) preserves CJK/emoji on narrow widths."""
    console = _make_narrow_console(36)
    log_render = LogRender(
        show_time=True,
        show_level=False,
        show_path=True,
        time_format=_REPRO_TIME_FMT,
        omit_repeated_times=True,
    )
    table = log_render(
        console,
        [Text(_REPRO_MESSAGE)],
        log_time=_REPRO_TIME,
        path="order_service.py",
        line_no=142,
    )
    widths = table._calculate_column_widths(console, console.options)
    inner = [
        width - table._get_padding_width(col._index)
        for width, col in zip(widths, table.columns)
    ]
    assert sum(widths) <= 36
    assert inner[1] >= 2

    console.print(table)
    lines = console.export_text(styles=False).splitlines()
    assert lines
    assert all(cell_len(line) == 36 for line in lines)
    joined = "".join(lines)
    for token in _REPRO_EXPECTED_TOKENS:
        assert token in joined


@pytest.mark.parametrize("console_width", [15, 10])
def test_rich_handler_ultra_narrow_terminal_never_crashes_or_overflows(
    console_width: int,
) -> None:
    """Degenerate ultra-narrow widths (w=15, 10) never crash and keep every line <= width."""
    console = _make_narrow_console(console_width)
    handler = RichHandler(
        console=console,
        show_time=True,
        show_level=True,
        show_path=True,
        enable_link_path=False,
        omit_repeated_times=True,
        log_time_format=_REPRO_TIME_FMT,
    )
    handler.emit(
        _make_narrow_record(
            _REPRO_MESSAGE,
            pathname="/srv/app/order_service.py",
            lineno=142,
        )
    )
    lines = console.export_text(styles=False).splitlines()
    assert lines
    assert all(cell_len(line) <= console_width for line in lines)


def test_log_render_min_width_preserves_upstream_single_line_and_path_lineno() -> None:
    """min_width=2 avoids CJK erasure without truncating path:lineno or wrapping timestamps where upstream fits."""
    # 1. Console.log() layout at w=36 with time_format="[%X]" (10+1=11), path="order_service.py:142" (20):
    #    Remaining width is 5 (inner 4 >= 2) — must stay single-line with ":142" intact.
    console_36 = _make_narrow_console(36)
    log_render_console = LogRender(
        show_time=True,
        show_level=False,
        show_path=True,
        time_format="[%H:%M:%S]",
        omit_repeated_times=True,
    )
    table_36 = log_render_console(
        console_36,
        [Text("ok")],
        log_time=_REPRO_TIME,
        path="order_service.py",
        line_no=142,
    )
    console_36.print(table_36)
    lines_36 = console_36.export_text(styles=False).splitlines()
    assert lines_36 == ["[08:29:58] ok   order_service.py:142"]

    # 2. RichHandler at w=54 and w=55 with order_service.py:142 (fixed_sum=49, remaining=5..6):
    #    Must keep timestamp on 1 line and preserve full "order_service.py:142" without ellipsis.
    for width, msg, single_line in (
        (54, "Done", True),
        (54, "你好", True),
        (55, "Hello world", False),
    ):
        hc = _make_narrow_console(width)
        handler = RichHandler(
            console=hc,
            show_time=True,
            show_level=True,
            show_path=True,
            enable_link_path=False,
            omit_repeated_times=True,
            log_time_format=_REPRO_TIME_FMT,
        )
        handler.emit(
            _make_narrow_record(msg, pathname="/srv/app/order_service.py", lineno=142)
        )
        rendered = hc.export_text(styles=False).splitlines()
        assert "[12/01/26 08:29:58]" in rendered[0]
        assert "order_service.py:142" in rendered[0]
        assert "…" not in rendered[0]
        if single_line:
            assert len(rendered) == 1
            assert msg in rendered[0]

    # 3. RichHandler at w=36 with "<string>:78" keeps "<string>:78" unbroken while preserving CJK/emoji.
    hc_36 = _make_narrow_console(36)
    handler_36 = RichHandler(
        console=hc_36,
        show_time=True,
        show_level=True,
        show_path=True,
        enable_link_path=False,
        omit_repeated_times=True,
        log_time_format=_REPRO_TIME_FMT,
    )
    handler_36.emit(_make_narrow_record(_REPRO_MESSAGE, pathname="<string>", lineno=78))
    rendered_36 = hc_36.export_text(styles=False).splitlines()
    assert "<string>:78" in rendered_36[0]
    assert "…" not in rendered_36[0]
    joined_36 = "".join(rendered_36)
    for token in _REPRO_EXPECTED_TOKENS:
        assert token in joined_36


_OSC8_LINK_RE = re.compile(r"\x1b\]8;id=[^;]*;([^\x1b]*)\x1b\\(.*?)\x1b\]8;;\x1b\\")


def _make_osc8_console(width: int = 120) -> tuple[Console, io.StringIO]:
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=width,
        force_terminal=True,
        color_system="truecolor",
        legacy_windows=False,
        markup=False,
        highlight=False,
        _environ={},
    )
    return console, buffer


def test_rich_handler_osc8_links_windows_spaces_and_cjk() -> None:
    """Windows paths with spaces and CJK emit valid percent-encoded OSC-8 file:// URIs."""
    console, buffer = _make_osc8_console()
    handler = RichHandler(
        console=console,
        show_time=True,
        show_level=True,
        show_path=True,
        enable_link_path=True,
        log_time_format=_REPRO_TIME_FMT,
    )
    record = _make_narrow_record(
        "订单创建成功",
        pathname=r"D:\My Projects\订单服务.py",
        lineno=128,
    )
    handler.emit(record)

    rendered = buffer.getvalue()
    assert "\x1b]8;" in rendered

    links = _OSC8_LINK_RE.findall(rendered)
    assert len(links) == 2

    path_uri, path_label = links[0]
    line_uri, line_label = links[1]

    assert "订单服务.py" in path_label
    assert "128" in line_label

    assert path_uri.startswith("file://")
    assert "My%20Projects" in path_uri
    assert "%E8%AE%A2%E5%8D%95%E6%9C%8D%E5%8A%A1.py" in path_uri
    assert " " not in path_uri
    assert "\\" not in path_uri
    assert line_uri == f"{path_uri}#128"
    if os.name == "nt":
        assert (
            path_uri
            == "file:///D:/My%20Projects/%E8%AE%A2%E5%8D%95%E6%9C%8D%E5%8A%A1.py"
        )


@pytest.mark.parametrize(
    ("pathname", "lineno", "expected_basename", "expected_uri"),
    [
        (
            "/home/dev/项目\u3000文档/订单服务.py",
            42,
            "订单服务.py",
            "file:///home/dev/%E9%A1%B9%E7%9B%AE%E3%80%80%E6%96%87%E6%A1%A3/%E8%AE%A2%E5%8D%95%E6%9C%8D%E5%8A%A1.py",
        ),
        (
            "/home/dev/订单#1.py",
            99,
            "订单#1.py",
            "file:///home/dev/%E8%AE%A2%E5%8D%95%231.py",
        ),
    ],
)
def test_rich_handler_osc8_links_fullwidth_space_and_hash(
    pathname: str,
    lineno: int,
    expected_basename: str,
    expected_uri: str,
) -> None:
    """Paths with fullwidth spaces (U+3000) or '#' emit valid OSC-8 links without losing fragments."""
    console, buffer = _make_osc8_console()
    handler = RichHandler(
        console=console,
        show_time=True,
        show_level=True,
        show_path=True,
        enable_link_path=True,
        log_time_format=_REPRO_TIME_FMT,
    )
    handler.emit(
        _make_narrow_record(
            "处理请求",
            pathname=pathname,
            lineno=lineno,
        )
    )

    rendered = buffer.getvalue()
    assert "\x1b]8;" in rendered

    links = _OSC8_LINK_RE.findall(rendered)
    assert len(links) == 2

    path_uri, path_label = links[0]
    line_uri, line_label = links[1]

    assert expected_basename in path_label
    assert str(lineno) in line_label
    assert path_uri == expected_uri
    assert line_uri == f"{expected_uri}#{lineno}"
    assert "#" not in path_uri
    assert line_uri.count("#") == 1
    assert " " not in path_uri
    assert "\u3000" not in path_uri


@pytest.mark.parametrize("link_path", [None, ""])
def test_log_render_no_link_path_emits_no_osc8(link_path: str | None) -> None:
    """LogRender with link_path=None or '' emits plain path:lineno without OSC-8 hyperlinks."""
    console, buffer = _make_osc8_console()
    log_render = LogRender(
        show_time=True,
        show_level=False,
        show_path=True,
        time_format=_REPRO_TIME_FMT,
    )
    table = log_render(
        console,
        [Text("无超链接日志")],
        log_time=_REPRO_TIME,
        path="订单服务.py",
        line_no=128,
        link_path=link_path,
    )
    console.print(table)

    rendered = buffer.getvalue()
    assert "\x1b]8;" not in rendered
    assert "订单服务.py" in rendered
    assert "128" in rendered


def test_log_render_does_not_pollute_style_parse_cache() -> None:
    """Rendering distinct link_path#line_no entries must not grow Style.parse's LRU cache."""
    console, _ = _make_osc8_console()
    log_render = LogRender(
        show_time=True,
        show_level=False,
        show_path=True,
        time_format=_REPRO_TIME_FMT,
    )

    # Warm up static theme styles (log.time, log.message, log.path).
    warmup_table = log_render(
        console,
        [Text("warmup")],
        log_time=_REPRO_TIME,
        path="warmup.py",
        line_no=1,
        link_path="/srv/app/warmup.py",
    )
    console.print(warmup_table)

    cache_before = Style.parse.cache_info()

    for idx in range(50):
        table = log_render(
            console,
            [Text(f"msg {idx}")],
            log_time=_REPRO_TIME,
            path=f"service_{idx}.py",
            line_no=100 + idx,
            link_path=f"/srv/app/module_{idx}/service_{idx}.py",
        )
        console.print(table)

    cache_after = Style.parse.cache_info()
    assert cache_after.misses == cache_before.misses
    assert cache_after.currsize == cache_before.currsize


@pytest.mark.parametrize(
    ("message", "expected_plain", "expected_emoji", "bare_char"),
    [
        (":warning: 请检查配置", "\u26a0\ufe0f 请检查配置", "\u26a0\ufe0f", "\u26a0"),
        (
            "[bold yellow]:information: 同步中[/]",
            "\u2139\ufe0f 同步中",
            "\u2139\ufe0f",
            "\u2139",
        ),
    ],
)
def test_rich_handler_markup_respects_console_emoji_variant_emoji(
    message: str,
    expected_plain: str,
    expected_emoji: str,
    bare_char: str,
) -> None:
    """RichHandler(markup=True) honors Console(emoji_variant='emoji'), matching console.print."""
    handler_buf = io.StringIO()
    handler_console = Console(
        file=handler_buf,
        width=80,
        color_system=None,
        emoji_variant="emoji",
    )
    handler = RichHandler(
        console=handler_console,
        markup=True,
        enable_link_path=False,
        log_time_format=_REPRO_TIME_FMT,
    )
    record = _make_narrow_record(message, pathname="config.py", lineno=12)

    rendered_message = handler.render_message(record, message)
    assert isinstance(rendered_message, Text)
    assert rendered_message.plain == expected_plain
    assert cell_len(expected_emoji) == 2

    handler.emit(record)
    emitted = handler_buf.getvalue()
    assert expected_plain in emitted
    assert f"{bare_char} " not in emitted

    print_buf = io.StringIO()
    print_console = Console(
        file=print_buf,
        width=80,
        color_system=None,
        emoji_variant="emoji",
    )
    print_console.print(message)
    assert print_buf.getvalue().strip() == expected_plain


def test_rich_handler_markup_respects_console_emoji_variant_text() -> None:
    """RichHandler(markup=True) honors Console(emoji_variant='text') (width-1 text presentation)."""
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=80,
        color_system=None,
        emoji_variant="text",
    )
    handler = RichHandler(
        console=console,
        markup=True,
        enable_link_path=False,
        log_time_format=_REPRO_TIME_FMT,
    )
    message = ":warning: 告警"
    record = _make_narrow_record(message, pathname="alert.py", lineno=7)

    rendered_message = handler.render_message(record, message)
    assert isinstance(rendered_message, Text)
    assert rendered_message.plain == "\u26a0\ufe0e 告警"
    assert cell_len("\u26a0\ufe0e") == 1

    handler.emit(record)
    emitted = buffer.getvalue()
    assert "\u26a0\ufe0e 告警" in emitted
    assert "\u26a0\ufe0f" not in emitted


def test_rich_handler_markup_respects_console_emoji_disabled() -> None:
    """RichHandler(markup=True) leaves emoji shortcodes literal when Console(emoji=False)."""
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=80,
        color_system=None,
        emoji=False,
    )
    handler = RichHandler(
        console=console,
        markup=True,
        enable_link_path=False,
        log_time_format=_REPRO_TIME_FMT,
    )
    message = "[bold]状态[/bold] :ok: :100:"
    record = _make_narrow_record(message, pathname="status.py", lineno=19)

    rendered_message = handler.render_message(record, message)
    assert isinstance(rendered_message, Text)
    assert rendered_message.plain == "状态 :ok: :100:"
    assert Span(0, 2, "bold") in rendered_message.spans

    handler.emit(record)
    emitted = buffer.getvalue()
    assert "状态 :ok: :100:" in emitted
    assert "[bold]" not in emitted
    assert "🆗" not in emitted
    assert "💯" not in emitted


@pytest.mark.parametrize(
    ("emoji", "emoji_variant", "message", "expected_plain"),
    [
        (True, "emoji", ":warning: 请检查配置", "\u26a0\ufe0f 请检查配置"),
        (
            True,
            "emoji",
            "[bold yellow]:information: 同步中[/]",
            "\u2139\ufe0f 同步中",
        ),
        (True, "text", ":warning: 告警", "\u26a0\ufe0e 告警"),
        (False, None, "[bold]状态[/bold] :ok: :100:", "状态 :ok: :100:"),
    ],
)
def test_rich_handler_record_markup_override_respects_console_emoji_settings(
    emoji: bool,
    emoji_variant: EmojiVariant | None,
    message: str,
    expected_plain: str,
) -> None:
    """record.markup=True on a markup=False handler still honors Console._emoji/_emoji_variant."""
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=80,
        color_system=None,
        emoji=emoji,
        emoji_variant=emoji_variant,
    )
    handler = RichHandler(
        console=console,
        markup=False,
        enable_link_path=False,
        log_time_format=_REPRO_TIME_FMT,
    )
    record = _make_narrow_record(message, pathname="override.py", lineno=23)
    setattr(record, "markup", True)

    rendered_message = handler.render_message(record, message)
    assert isinstance(rendered_message, Text)
    assert rendered_message.plain == expected_plain

    handler.emit(record)
    assert expected_plain in buffer.getvalue()


@pytest.mark.parametrize(
    "pathname",
    [
        "<string>",
        "<stdin>",
        "<frozen importlib._bootstrap>",
    ],
)
def test_rich_handler_synthetic_pathname_emits_no_osc8_hyperlink(
    pathname: str,
) -> None:
    """Synthetic '<...>' pathnames emit plain path:lineno with zero OSC-8 hyperlinks."""
    console, buffer = _make_osc8_console(width=120)
    handler = RichHandler(
        console=console,
        show_time=True,
        show_level=True,
        show_path=True,
        enable_link_path=True,
        log_time_format=_REPRO_TIME_FMT,
    )
    record = _make_narrow_record("来自合成源码的日志", pathname=pathname, lineno=1)
    handler.emit(record)

    rendered = buffer.getvalue()
    assert "\x1b]8;" not in rendered
    assert _OSC8_LINK_RE.findall(rendered) == []
    assert f"{pathname}:1" in rendered


def test_rich_handler_real_cjk_posix_and_windows_paths_emit_osc8_hyperlinks() -> None:
    """Real CJK POSIX and Windows paths still emit valid OSC-8 file:// hyperlinks."""
    posix_console, posix_buf = _make_osc8_console(width=120)
    posix_handler = RichHandler(
        console=posix_console,
        show_time=True,
        show_level=True,
        show_path=True,
        enable_link_path=True,
        log_time_format=_REPRO_TIME_FMT,
    )
    posix_handler.emit(
        _make_narrow_record("POSIX 路径日志", pathname="/home/dev/订单#1.py", lineno=15)
    )
    posix_rendered = posix_buf.getvalue()
    assert "\x1b]8;" in posix_rendered
    posix_links = _OSC8_LINK_RE.findall(posix_rendered)
    assert len(posix_links) == 2
    assert posix_links[0][0] == "file:///home/dev/%E8%AE%A2%E5%8D%95%231.py"
    assert "订单#1.py" in posix_links[0][1]
    assert posix_links[1][0] == "file:///home/dev/%E8%AE%A2%E5%8D%95%231.py#15"
    assert "15" in posix_links[1][1]

    win_console, win_buf = _make_osc8_console(width=120)
    win_handler = RichHandler(
        console=win_console,
        show_time=True,
        show_level=True,
        show_path=True,
        enable_link_path=True,
        log_time_format=_REPRO_TIME_FMT,
    )
    win_handler.emit(
        _make_narrow_record("Windows 路径日志", pathname=r"D:\项目\订单.py", lineno=27)
    )
    win_rendered = win_buf.getvalue()
    assert "\x1b]8;" in win_rendered
    win_links = _OSC8_LINK_RE.findall(win_rendered)
    assert len(win_links) == 2
    win_path_uri, win_path_label = win_links[0]
    win_line_uri, win_line_label = win_links[1]
    assert "订单.py" in win_path_label
    assert "27" in win_line_label
    assert win_path_uri.startswith("file://")
    assert "%E9%A1%B9%E7%9B%AE" in win_path_uri
    assert "%E8%AE%A2%E5%8D%95.py" in win_path_uri
    assert "\\" not in win_path_uri
    assert win_line_uri == f"{win_path_uri}#27"
    if os.name == "nt":
        assert win_path_uri == "file:///D:/%E9%A1%B9%E7%9B%AE/%E8%AE%A2%E5%8D%95.py"
