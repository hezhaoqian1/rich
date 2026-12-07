"""Regression tests for FileProxy CRLF and flush handling with CJK/emoji and ANSI output."""

from __future__ import annotations

import io
import re
import sys
from collections.abc import Callable
from typing import Literal, cast

import pytest

from rich.ansi import AnsiDecoder
from rich.console import Console, ConsoleRenderable, RenderHook
from rich.file_proxy import FileProxy
from rich.live import Live
from rich.panel import Panel
from rich.progress import Progress
from rich.text import Text

_OSC8_ID_RE = re.compile(r"\x1b\]8;id=\d+;")


def _normalize_osc8_ids(output: str) -> str:
    return _OSC8_ID_RE.sub("\x1b]8;id=ID;", output)


def _make_proxy(
    *,
    width: int = 60,
    markup: bool = True,
    color_system: Literal["truecolor"] | None = None,
    force_terminal: bool = False,
) -> tuple[io.StringIO, FileProxy]:
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=width,
        markup=markup,
        force_terminal=force_terminal,
        legacy_windows=False,
        color_system=color_system,
        _environ={},
    )
    return buf, FileProxy(console, buf)


def test_file_proxy_single_write_crlf_cjk_and_emoji() -> None:
    """Single-write Windows CRLF line with CJK and emoji must not be erased."""
    buf, proxy = _make_proxy()
    proxy.write("你好世界 🚀\r\n")
    assert buf.getvalue() == "你好世界 🚀\n"


@pytest.mark.parametrize(
    "chunks",
    [
        ("你好世界\r", "\n"),
        ("你好", "世界\r", "\n"),
        ("你好", "世界", "\r", "\n"),
    ],
)
def test_file_proxy_split_write_crlf(chunks: tuple[str, ...]) -> None:
    """CRLF split across separate write() calls must strip the buffered trailing CR."""
    buf, proxy = _make_proxy()
    for chunk in chunks[:-1]:
        proxy.write(chunk)
        assert buf.getvalue() == ""
    proxy.write(chunks[-1])
    assert buf.getvalue() == "你好世界\n"


def test_file_proxy_multiple_and_mixed_crlf_lines() -> None:
    """Multiple CRLF and mixed LF/CRLF lines in one write() preserve every line."""
    buf, proxy = _make_proxy()
    proxy.write("第一行\r\n第二行\n第三行\r\n待续\r")
    assert buf.getvalue() == "第一行\n第二行\n第三行\n"
    proxy.write("\n")
    assert buf.getvalue() == "第一行\n第二行\n第三行\n待续\n"


def test_file_proxy_blank_crlf_lines() -> None:
    """Blank CRLF lines (single and split) emit empty lines without erasing neighbors."""
    buf, proxy = _make_proxy()
    proxy.write("\r\n")
    assert buf.getvalue() == "\n"

    proxy.write("第一行\r\n\r\n第二行\r\n")
    assert buf.getvalue() == "\n第一行\n\n第二行\n"

    proxy.write("\r")
    proxy.write("\n")
    assert buf.getvalue() == "\n第一行\n\n第二行\n\n"


@pytest.mark.parametrize(
    ("chunks", "raw"),
    [
        (("foo\r\r\n",), "foo\r\r\n"),
        (("你好\r\r\n",), "你好\r\r\n"),
        (("你好\r", "\r\n"), "你好\r\r\n"),
        (("你好\r\r", "\n"), "你好\r\r\n"),
    ],
)
def test_file_proxy_double_cr_before_lf_matches_ansi_decoder(
    chunks: tuple[str, ...], raw: str
) -> None:
    """Double CR (\\r\\r\\n) strips only the CRLF terminator, matching AnsiDecoder.decode."""
    decoded = list(AnsiDecoder().decode(raw))
    assert decoded[0] == Text("")

    buf, proxy = _make_proxy()
    for chunk in chunks:
        proxy.write(chunk)
    assert buf.getvalue() == "\n"


def test_file_proxy_intraline_cr_overwrite_with_crlf() -> None:
    """Intra-line CR progress overwrites still clear earlier text while keeping final CRLF text."""
    buf, proxy = _make_proxy()
    proxy.write("下载 50%\r下载 100%\r\n")
    assert buf.getvalue() == "下载 100%\n"

    buf_split, proxy_split = _make_proxy()
    proxy_split.write("下载 50%\r")
    proxy_split.write("下载 100%\r")
    proxy_split.write("\n")
    assert buf_split.getvalue() == "下载 100%\n"


def test_file_proxy_sgr_colored_chinese_crlf() -> None:
    """SGR-styled Chinese CRLF lines match LF output for single, split, and multi-line writes."""
    buf_lf, proxy_lf = _make_proxy(color_system="truecolor", force_terminal=True)
    buf_crlf, proxy_crlf = _make_proxy(color_system="truecolor", force_terminal=True)
    buf_split, proxy_split = _make_proxy(color_system="truecolor", force_terminal=True)

    proxy_lf.write("\x1b[32m状态正常\x1b[0m\n\x1b[1;33m第一行\n第二行\x1b[0m\n")
    proxy_crlf.write("\x1b[32m状态正常\x1b[0m\r\n\x1b[1;33m第一行\r\n第二行\x1b[0m\r\n")
    proxy_split.write("\x1b[32m状态正常\x1b[0m\r")
    proxy_split.write("\n\x1b[1;33m第一行\r")
    proxy_split.write("\n第二行\x1b[0m\r")
    proxy_split.write("\n")

    assert buf_crlf.getvalue() == buf_lf.getvalue()
    assert buf_split.getvalue() == buf_lf.getvalue()
    assert "\x1b[32m状态正常\x1b[0m" in buf_crlf.getvalue()
    assert "第一行" in buf_crlf.getvalue()
    assert "第二行" in buf_crlf.getvalue()


@pytest.mark.parametrize(
    "terminator",
    ["\x1b\\", "\x07"],
)
def test_file_proxy_osc8_linked_chinese_crlf(terminator: str) -> None:
    """OSC-8 linked Chinese CRLF lines preserve link text and link metadata."""
    payload = f"\x1b]8;;https://example.com{terminator}中文文档\x1b]8;;{terminator}"
    buf_lf, proxy_lf = _make_proxy(color_system="truecolor", force_terminal=True)
    buf_crlf, proxy_crlf = _make_proxy(color_system="truecolor", force_terminal=True)
    buf_split, proxy_split = _make_proxy(color_system="truecolor", force_terminal=True)

    proxy_lf.write(f"{payload}\n")
    proxy_crlf.write(f"{payload}\r\n")
    proxy_split.write(f"{payload}\r")
    proxy_split.write("\n")

    assert _normalize_osc8_ids(buf_crlf.getvalue()) == _normalize_osc8_ids(
        buf_lf.getvalue()
    )
    assert _normalize_osc8_ids(buf_split.getvalue()) == _normalize_osc8_ids(
        buf_lf.getvalue()
    )
    assert re.search(
        r"\x1b\]8;id=\d+;https://example\.com\x1b\\中文文档\x1b\]8;;\x1b\\",
        buf_crlf.getvalue(),
    )


@pytest.mark.parametrize("markup", [False, True])
def test_file_proxy_chinese_brackets_crlf_under_markup_modes(markup: bool) -> None:
    """Chinese closing-tag-like brackets in CRLF output stay literal regardless of markup mode."""
    buf, proxy = _make_proxy(markup=markup)
    proxy.write("[/tmp/中文]\r\n")
    proxy.write("[/var/log/中文.log]\r")
    proxy.write("\n")
    assert buf.getvalue() == "[/tmp/中文]\n[/var/log/中文.log]\n"


def test_file_proxy_matches_ansi_decoder_decode_on_mixed_crlf() -> None:
    """FileProxy.write matches AnsiDecoder.decode on mixed CRLF/LF/CR inputs."""
    raw = "标题\r\n旧内容\r新内容\r\n被清空\r\r\n\r\n尾行\n"
    expected_lines = [line.plain for line in list(AnsiDecoder().decode(raw))[:-1]]

    buf, proxy = _make_proxy()
    proxy.write(raw)
    assert buf.getvalue() == "\n".join(expected_lines) + "\n"


def test_live_redirect_stdout_preserves_crlf_lines() -> None:
    """Live(redirect_stdout=True) must not erase Windows CRLF stdout lines."""

    def _run_live(mode: str) -> str:
        buf = io.StringIO()
        console = Console(
            file=buf,
            width=60,
            height=10,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            _environ={},
        )
        with Live(
            Panel("中文实时面板"),
            console=console,
            auto_refresh=False,
            redirect_stdout=True,
            redirect_stderr=False,
        ):
            assert isinstance(sys.stdout, FileProxy)
            line1 = "[/tmp/中文] \x1b[32m完成\x1b[0m"
            line2 = "\x1b]8;;https://example.com\x1b\\日志\x1b]8;;\x1b\\"
            if mode == "lf":
                sys.stdout.write(f"{line1}\n{line2}\n")
            elif mode == "crlf":
                sys.stdout.write(f"{line1}\r\n{line2}\r\n")
            elif mode == "lf_two":
                sys.stdout.write(f"{line1}\n")
                sys.stdout.write(f"{line2}\n")
            else:
                sys.stdout.write(f"{line1}\r")
                sys.stdout.write(f"\n{line2}\r")
                sys.stdout.write("\n")
        return buf.getvalue()

    lf_output = _run_live("lf")
    crlf_output = _run_live("crlf")
    lf_two_output = _run_live("lf_two")
    split_output = _run_live("split")

    assert _normalize_osc8_ids(crlf_output) == _normalize_osc8_ids(lf_output)
    assert _normalize_osc8_ids(split_output) == _normalize_osc8_ids(lf_two_output)
    assert "[/tmp/中文]" in crlf_output
    assert "\x1b[32m完成\x1b[0m" in crlf_output
    assert "日志" in crlf_output


def test_progress_redirect_stdout_preserves_crlf_lines() -> None:
    """Progress(redirect_stdout=True) preserves CRLF stdout lines during progress updates."""
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=60,
        height=10,
        force_terminal=True,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    with Progress(
        console=console,
        auto_refresh=False,
        redirect_stdout=True,
        redirect_stderr=False,
    ) as progress:
        task = progress.add_task("同步中", total=2)
        sys.stdout.write("阶段 1/2\r\n")
        progress.advance(task)
        sys.stdout.write("阶段 2/2\r")
        sys.stdout.write("\n")
        progress.advance(task)

    output = buf.getvalue()
    assert "阶段 1/2" in output
    assert "阶段 2/2" in output


@pytest.mark.parametrize(
    ("first", "second", "expected_url"),
    [
        (
            "\x1b]8;;https://example.com",
            "\x1b\\中文\x1b]8;;\x1b\\\n",
            "https://example.com",
        ),
        (
            "\x1b]8;;https://example.com",
            "\x07中文\x1b]8;;\x07\n",
            "https://example.com",
        ),
        (
            "\x1b]8;id=doc1;https://example.com/cn",
            "\x1b\\中文\x1b]8;;\x1b\\\n",
            "https://example.com/cn",
        ),
        (
            "\x1b]",
            "8;;https://example.com\x1b\\中文\x1b]8;;\x1b\\\n",
            "https://example.com",
        ),
    ],
)
def test_file_proxy_flush_retains_split_osc8_before_terminator(
    first: str, second: str, expected_url: str
) -> None:
    """Incomplete trailing OSC-8 sequences must stay buffered across flush()."""
    buf, proxy = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy.write(first)
    proxy.flush()
    assert buf.getvalue() == ""

    proxy.write(second)
    output = buf.getvalue()
    assert re.fullmatch(
        rf"\x1b\]8;id=\d+;{re.escape(expected_url)}\x1b\\中文\x1b\]8;;\x1b\\\n",
        output,
    )


def test_file_proxy_flush_retains_split_osc0_title() -> None:
    """Non-hyperlink OSC sequences (e.g. OSC-0 window title) must not leak across flush()."""
    buf, proxy = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy.write("\x1b]0;窗口标题")
    proxy.flush()
    assert buf.getvalue() == ""
    proxy.write("\x07正文\n")
    assert buf.getvalue() == "正文\n"

    buf_st, proxy_st = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy_st.write("\x1b]0;窗口标题\x1b")
    proxy_st.flush()
    assert buf_st.getvalue() == ""
    proxy_st.write("\\正文\n")
    assert buf_st.getvalue() == "正文\n"


def test_file_proxy_flush_retains_split_osc8_mid_st_escape() -> None:
    """OSC-8 ending on the first byte of ST (\\x1b) retains the entire OSC sequence."""
    buf, proxy = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy.write("\x1b]8;;https://example.com\x1b")
    proxy.flush()
    assert buf.getvalue() == ""
    proxy.write("\\中文\x1b]8;;\x1b\\\n")
    assert re.fullmatch(
        r"\x1b\]8;id=\d+;https://example\.com\x1b\\中文\x1b\]8;;\x1b\\\n",
        buf.getvalue(),
    )

    # Prefix before OSC ending in ESC is printed while the entire OSC stays buffered.
    buf_pref, proxy_pref = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy_pref.write("前缀\x1b]8;;https://example.com\x1b")
    proxy_pref.flush()
    assert buf_pref.getvalue() == "前缀\n"
    proxy_pref.write("\\中文\x1b]8;;\x1b\\\n")
    assert re.fullmatch(
        r"前缀\n\x1b\]8;id=\d+;https://example\.com\x1b\\中文\x1b\]8;;\x1b\\\n",
        buf_pref.getvalue(),
    )

    # Closing OSC-8 split mid-ST prints linked text immediately and closes cleanly later.
    buf_close, proxy_close = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy_close.write("\x1b]8;;https://example.com\x1b\\中文\x1b]8;;\x1b")
    proxy_close.flush()
    assert re.fullmatch(
        r"\x1b\]8;id=\d+;https://example\.com\x1b\\中文\x1b\]8;;\x1b\\\n",
        buf_close.getvalue(),
    )
    proxy_close.write("\\后续\n")
    assert buf_close.getvalue().endswith("\n后续\n")

    # Incremental multi-flush OSC-8 sequence across ESC boundaries.
    buf_inc, proxy_inc = _make_proxy(color_system="truecolor", force_terminal=True)
    for chunk in ("\x1b", "]8;;https://example.com", "\x1b"):
        proxy_inc.write(chunk)
        proxy_inc.flush()
        assert buf_inc.getvalue() == ""
    proxy_inc.write("\\中文\x1b]8;;\x1b\\\n")
    assert re.fullmatch(
        r"\x1b\]8;id=\d+;https://example\.com\x1b\\中文\x1b\]8;;\x1b\\\n",
        buf_inc.getvalue(),
    )


@pytest.mark.parametrize("terminator", ["\x07", "\x1b\\"])
def test_file_proxy_flush_complete_osc8_followed_by_bare_escape(
    terminator: str,
) -> None:
    """A completed OSC-8 followed by a bare trailing ESC flushes the link and retains only ESC."""
    buf, proxy = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy.write(f"\x1b]8;;https://example.com{terminator}中文\x1b")
    proxy.flush()
    assert re.fullmatch(
        r"\x1b\]8;id=\d+;https://example\.com\x1b\\中文\x1b\]8;;\x1b\\\n",
        buf.getvalue(),
    )
    proxy.write(f"]8;;{terminator}普通\n")
    assert buf.getvalue().endswith("\n普通\n")


@pytest.mark.parametrize(
    ("first", "expected_after_flush", "second", "expected_final"),
    [
        (
            "状态:\x1b[3",
            "状态:\n",
            "1m错误\x1b[0m\n",
            "状态:\n\x1b[31m错误\x1b[0m\n",
        ),
        (
            "前缀\x1b",
            "前缀\n",
            "[32m绿色\x1b[0m\n",
            "前缀\n\x1b[32m绿色\x1b[0m\n",
        ),
        (
            "前缀\x1b[",
            "前缀\n",
            "32m绿色\x1b[0m\n",
            "前缀\n\x1b[32m绿色\x1b[0m\n",
        ),
        (
            "颜色:\x1b[38;2;255;0;",
            "颜色:\n",
            "0m红\x1b[0m\n",
            "颜色:\n\x1b[38;2;255;0;0m红\x1b[0m\n",
        ),
        (
            "文本\x1b[0 ",
            "文本\n",
            "q尾\n",
            "文本\n尾\n",
        ),
        (
            "文本\x1b",
            "文本\n",
            "7后续\n",
            "文本\n后续\n",
        ),
    ],
)
def test_file_proxy_flush_retains_split_csi_and_bare_escape(
    first: str,
    expected_after_flush: str,
    second: str,
    expected_final: str,
) -> None:
    """Incomplete CSI and bare ESC sequences stay buffered across flush()."""
    buf, proxy = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy.write(first)
    proxy.flush()
    assert buf.getvalue() == expected_after_flush
    proxy.write(second)
    assert buf.getvalue() == expected_final


def test_file_proxy_flush_retains_split_charset_designation() -> None:
    """Incomplete G0 charset designation (\\x1b() stays buffered across flush()."""
    buf, proxy = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy.write("文本\x1b(")
    proxy.flush()
    assert buf.getvalue() == "文本\n"
    proxy.write("B结束\n")
    assert buf.getvalue() == "文本\n结束\n"

    # Complete charset designation flushed alone produces no spurious blank line.
    buf_only, proxy_only = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy_only.write("\x1b(B")
    proxy_only.flush()
    assert buf_only.getvalue() == ""


@pytest.mark.parametrize("terminator", ["\x07", "\x1b\\"])
def test_file_proxy_flush_prints_complete_osc8_immediately(terminator: str) -> None:
    """Completed OSC-8 links terminated by BEL or ST flush immediately."""
    buf, proxy = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy.write(f"\x1b]8;;https://example.com{terminator}中文\x1b]8;;{terminator}")
    proxy.flush()
    assert re.fullmatch(
        r"\x1b\]8;id=\d+;https://example\.com\x1b\\中文\x1b\]8;;\x1b\\\n",
        buf.getvalue(),
    )


def test_file_proxy_flush_does_not_hold_invalid_escape_sequences() -> None:
    """Malformed escapes that can never become valid sequences are flushed immediately."""
    buf_csi, proxy_csi = _make_proxy()
    proxy_csi.write("\x1b[31中")
    proxy_csi.flush()
    assert "中" in buf_csi.getvalue()

    buf_osc, proxy_osc = _make_proxy()
    proxy_osc.write("\x1b]8;;https://example.com\x1bX中文")
    proxy_osc.flush()
    assert "中文" in buf_osc.getvalue()


def test_file_proxy_flush_skips_spurious_blank_line_for_pure_ansi() -> None:
    """Flushing pure ANSI/OSC control codes updates decoder state without printing a blank line."""
    buf, proxy = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy.write("\x1b[31m")
    proxy.flush()
    assert buf.getvalue() == ""
    proxy.write("中文\x1b[0m\n")
    assert buf.getvalue() == "\x1b[31m中文\x1b[0m\n"

    # Pure non-SGR CSI flush produces no blank line.
    buf_csi, proxy_csi = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy_csi.write("\x1b[2K")
    proxy_csi.flush()
    assert buf_csi.getvalue() == ""

    # Completed opening/closing OSC-8 flushed alone updates link state with no blank line.
    for terminator in ("\x1b\\", "\x07"):
        buf_osc, proxy_osc = _make_proxy(color_system="truecolor", force_terminal=True)
        proxy_osc.write(f"\x1b]8;;https://example.com{terminator}")
        proxy_osc.flush()
        assert buf_osc.getvalue() == ""
        proxy_osc.write("中文")
        proxy_osc.flush()
        assert re.fullmatch(
            r"\x1b\]8;id=\d+;https://example\.com\x1b\\中文\x1b\]8;;\x1b\\\n",
            buf_osc.getvalue(),
        )
        proxy_osc.write(f"\x1b]8;;{terminator}")
        proxy_osc.flush()
        assert buf_osc.getvalue().count("\n") == 1
        proxy_osc.write("普通\n")
        assert buf_osc.getvalue().endswith("\n普通\n")


def test_file_proxy_flush_trailing_cr_progress_and_erase() -> None:
    """Single trailing CR is stripped on flush(), while intra-line CR and CR+EL still erase."""
    buf, proxy = _make_proxy()
    proxy.write("进度 50%\r")
    proxy.flush()
    assert buf.getvalue() == "进度 50%\n"

    buf_color, proxy_color = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy_color.write("\x1b[32m进度 50%\x1b[0m\r")
    proxy_color.flush()
    assert buf_color.getvalue() == "\x1b[32m进度 50%\x1b[0m\n"

    buf_multi, proxy_multi = _make_proxy()
    proxy_multi.write("进度 20%\r进度 50%\r")
    proxy_multi.flush()
    assert buf_multi.getvalue() == "进度 50%\n"

    # Single trailing CR stripped AFTER retaining incomplete trailing escape.
    buf_split, proxy_split = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy_split.write("进度 50%\r\x1b[3")
    proxy_split.flush()
    assert buf_split.getvalue() == "进度 50%\n"
    proxy_split.write("2m完成\x1b[0m\n")
    assert buf_split.getvalue() == "进度 50%\n\x1b[32m完成\x1b[0m\n"

    # Does not end with CR: decode_line erases text, and empty decoded prints nothing.
    buf_erase, proxy_erase = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy_erase.write("旧内容\r\x1b[K")
    proxy_erase.flush()
    assert buf_erase.getvalue() == ""

    # Double trailing CR strips only one CR; remaining CR wipes to empty with no blank line.
    buf_double, proxy_double = _make_proxy()
    proxy_double.write("旧内容\r\r")
    proxy_double.flush()
    assert buf_double.getvalue() == ""

    # Lone CR produces no blank line.
    buf_lone, proxy_lone = _make_proxy()
    proxy_lone.write("\r")
    proxy_lone.flush()
    assert buf_lone.getvalue() == ""

    # Whitespace-only flush is non-empty and still printed.
    buf_ws, proxy_ws = _make_proxy()
    proxy_ws.write("   ")
    proxy_ws.flush()
    assert buf_ws.getvalue() == "   \n"


@pytest.mark.parametrize("markup", [False, True])
def test_file_proxy_flush_chinese_brackets_under_markup_modes(markup: bool) -> None:
    """Chinese brackets stay literal on flush() regardless of Console markup setting."""
    buf, proxy = _make_proxy(markup=markup)
    proxy.write("[/tmp/中文]")
    proxy.flush()
    proxy.write("[/var/log/中文.log]\r")
    proxy.flush()
    assert buf.getvalue() == "[/tmp/中文]\n[/var/log/中文.log]\n"


def test_file_proxy_flush_retains_incomplete_escape_when_print_raises() -> None:
    """If console.print() raises, flushed text is discarded while incomplete escape stays buffered."""

    class _FailOnceRenderHook(RenderHook):
        def __init__(self) -> None:
            self.failed = False

        def process_renderables(
            self, renderables: list[ConsoleRenderable]
        ) -> list[ConsoleRenderable]:
            if not self.failed:
                self.failed = True
                raise RuntimeError("transient flush failure")
            return renderables

    buf = io.StringIO()
    console = Console(
        file=buf,
        width=60,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )
    console.push_render_hook(_FailOnceRenderHook())
    proxy = FileProxy(console, buf)

    proxy.write("状态:\x1b[3")
    with pytest.raises(RuntimeError, match="transient flush failure"):
        proxy.flush()
    assert buf.getvalue() == ""

    proxy.write("1m错误\x1b[0m\n")
    assert buf.getvalue() == "\x1b[31m错误\x1b[0m\n"


def test_live_redirect_stdout_flush_progress_cr_and_split_osc8() -> None:
    """Live(redirect_stdout=True) preserves CR progress flushes and split OSC-8 links."""
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=60,
        height=10,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )
    with Live(
        Panel("中文实时面板"),
        console=console,
        auto_refresh=False,
        redirect_stdout=True,
        redirect_stderr=False,
    ):
        assert isinstance(sys.stdout, FileProxy)
        print("进度 50%", end="\r", flush=True)
        sys.stdout.write("\x1b]8;;https://example.com\x1b")
        sys.stdout.flush()
        sys.stdout.write("\\日志\x1b]8;;\x1b\\\n")

    output = buf.getvalue()
    assert "进度 50%" in output
    assert "8;;https://example.com\x1b" not in output
    assert re.search(
        r"\x1b\]8;id=\d+;https://example\.com\x1b\\日志\x1b\]8;;\x1b\\",
        output,
    )


def test_file_proxy_flush_linear_on_long_escape_payloads() -> None:
    """Large complete-escape runs and long incomplete CSI/OSC payloads flush cleanly without backtracking."""
    buf_csi, proxy_csi = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy_csi.write("\x1b[31m" * 20_000 + "\x1b[" + "0;" * 10_000)
    proxy_csi.flush()
    assert buf_csi.getvalue() == ""
    proxy_csi.write("31m完成\x1b[0m\n")
    assert buf_csi.getvalue() == "\x1b[31m完成\x1b[0m\n"

    buf_non_sgr, proxy_non_sgr = _make_proxy(
        color_system="truecolor", force_terminal=True
    )
    proxy_non_sgr.write("\x1b[" + "3" * 20_000)
    proxy_non_sgr.flush()
    assert buf_non_sgr.getvalue() == ""
    proxy_non_sgr.write("q完成\n")
    assert buf_non_sgr.getvalue() == "完成\n"

    long_url = "https://example.com/" + "a" * 50_000
    buf_osc, proxy_osc = _make_proxy(color_system="truecolor", force_terminal=True)
    proxy_osc.write(f"\x1b]8;;{long_url}\x1b")
    proxy_osc.flush()
    assert buf_osc.getvalue() == ""
    proxy_osc.write("\\文档\x1b]8;;\x1b\\\n")
    assert f"{long_url}\x1b\\文档\x1b]8;;\x1b\\" in buf_osc.getvalue()


@pytest.mark.parametrize(
    ("payload", "expected_len", "expected_output"),
    [
        ("", 0, ""),
        ("你好", 2, ""),
        ("你好世界\n", 5, "你好世界\n"),
        ("\n", 1, "\n"),
        ("你好\r\n", 4, "你好\n"),
        ("\r\n", 2, "\n"),
        (
            "第一行\r\n第二行\n第三行\r\n待续",
            16,
            "第一行\n第二行\n第三行\n",
        ),
        ("下载 50%\r下载 100%\r\n", 16, "下载 100%\n"),
        ("🚀", 1, ""),
        ("👨‍👩‍👧‍👦", 7, ""),
        ("🇨🇳", 2, ""),
        ("你好 👨‍👩‍👧‍👦 🇨🇳 e\u0301\n", 17, "你好 👨‍👩‍👧‍👦 🇨🇳 e\u0301\n"),
    ],
)
def test_file_proxy_write_returns_original_length(
    payload: str, expected_len: int, expected_output: str
) -> None:
    """FileProxy.write returns original len(text) matching io.TextIOBase.write."""
    buf, proxy = _make_proxy()
    written = proxy.write(payload)
    assert written == expected_len
    assert written == len(payload)
    assert written == io.StringIO().write(payload)
    assert buf.getvalue() == expected_output


@pytest.mark.parametrize(
    ("payload", "expected_output"),
    [
        ("\x1b[31m", ""),
        ("\x1b[32m状态正常\x1b[0m\n", "\x1b[32m状态正常\x1b[0m\n"),
        ("\x1b[32m状态正常\x1b[0m\r\n", "\x1b[32m状态正常\x1b[0m\n"),
        ("\x1b]8;;https://example.com\x1b", ""),
        (
            "\x1b]8;;https://example.com\x1b\\中文\x1b]8;;\x1b\\\n",
            "\x1b]8;id=ID;https://example.com\x1b\\中文\x1b]8;;\x1b\\\n",
        ),
    ],
)
def test_file_proxy_write_returns_original_length_for_ansi_payloads(
    payload: str, expected_output: str
) -> None:
    """FileProxy.write returns full str codepoint length including ANSI/OSC-8 escapes."""
    buf, proxy = _make_proxy(color_system="truecolor", force_terminal=True)
    written = proxy.write(payload)
    assert written == len(payload)
    assert _normalize_osc8_ids(buf.getvalue()) == expected_output


def test_file_proxy_write_returns_chunk_lengths_for_split_crlf_and_live() -> None:
    """Split writes and Live(redirect_stdout=True) each report exact consumed lengths."""
    buf, proxy = _make_proxy()
    chunks = ("你好", "世界\r", "\n")
    counts = [proxy.write(chunk) for chunk in chunks]
    assert counts == [2, 3, 1]
    assert buf.getvalue() == "你好世界\n"

    live_buf = io.StringIO()
    console = Console(
        file=live_buf,
        width=60,
        height=10,
        force_terminal=True,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    with Live(
        Panel("中文实时面板"),
        console=console,
        auto_refresh=False,
        redirect_stdout=True,
        redirect_stderr=False,
    ):
        assert isinstance(sys.stdout, FileProxy)
        assert sys.stdout.write("你好世界\n") == 5
        assert sys.stdout.write("完成\r\n") == 4
        assert sys.stdout.write("待续") == 2
        assert sys.stdout.write("") == 0

    output = live_buf.getvalue()
    assert "你好世界" in output
    assert "完成" in output
    assert "待续" in output


def test_file_proxy_write_count_loop_and_writelines() -> None:
    """Callers checking write() return counts advance cleanly and writelines() succeeds."""
    for payload in (
        "你好世界\n",
        "第一行\r\n第二行",
        "家庭: 👨‍👩‍👧‍👦\n",
        "\x1b[32m状态\x1b[0m\r\n",
    ):
        buf, proxy = _make_proxy(color_system="truecolor", force_terminal=True)
        offset = 0
        iterations = 0
        while offset < len(payload):
            n = proxy.write(payload[offset:])
            assert n > 0
            offset += n
            iterations += 1
            assert iterations <= len(payload)
        assert offset == len(payload)
        assert iterations == 1
        proxy.flush()
        assert buf.getvalue() != ""

    buf_lines, proxy_lines = _make_proxy()
    assert isinstance(proxy_lines, io.TextIOBase)
    proxy_lines.writelines(["第一行\n", "第二行\r\n", "👨‍👩‍👧‍👦", "\n", "待续"])
    assert buf_lines.getvalue() == "第一行\n第二行\n👨‍👩‍👧‍👦\n"
    proxy_lines.flush()
    assert buf_lines.getvalue() == "第一行\n第二行\n👨‍👩‍👧‍👦\n待续\n"


@pytest.mark.parametrize("bad_value", [b"", b"foo", 123, None])
def test_file_proxy_write_rejects_non_str(bad_value: object) -> None:
    """Non-str arguments still raise TypeError before length computation."""
    buf, proxy = _make_proxy()
    raw_write = cast(Callable[[object], int], proxy.write)
    with pytest.raises(TypeError, match=r"write\(\) argument must be str"):
        raw_write(bad_value)
    assert buf.getvalue() == ""
