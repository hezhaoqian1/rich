"""Regression tests for FileProxy CRLF handling with CJK/emoji and ANSI output."""

from __future__ import annotations

import io
import re
import sys
from typing import Literal

import pytest

from rich.ansi import AnsiDecoder
from rich.console import Console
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
