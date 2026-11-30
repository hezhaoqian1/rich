from __future__ import annotations

import io
import logging
from datetime import datetime

import pytest

from rich._unicode_data._versions import VERSIONS
from rich.cells import cell_len
from rich.console import Console
from rich.logging import RichHandler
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
