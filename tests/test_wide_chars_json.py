"""Regression tests for rich.json UTF-8 CLI reading and wide-char rendering."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

import rich
from rich.cells import cell_len
from rich.console import Console
from rich.highlighter import JSONHighlighter
from rich.json import JSON
from rich.measure import Measurement
from rich.panel import Panel
from rich.table import Table
from rich.text import Span

WIDE_CHAR_PAYLOAD: dict[str, str] = {
    "状态": "正常🚀",
    "地区": "🇨🇳🇺🇸",
    "步骤": "1️⃣2️⃣",
    "值班": "👨‍👩‍👧‍👦，你好！",
}


def _make_console(width: int = 80) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=25,
        force_terminal=False,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )


def _render_lines(renderable: object, width: int = 80) -> list[str]:
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=width,
        height=25,
        force_terminal=False,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    console.print(renderable)
    return buf.getvalue().splitlines()


def _cli_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"
    env["NO_COLOR"] = "1"
    env.pop("FORCE_COLOR", None)
    repo_root = str(Path(rich.__file__).resolve().parent.parent)
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else repo_root
    )
    return env


def test_cli_subprocess_reads_utf8_file_under_non_utf8_locale(
    tmp_path: Path,
) -> None:
    """`python -m rich.json <path>` decodes UTF-8 files even with PYTHONUTF8=0."""
    json_path = tmp_path / "wide_chars.json"
    json_path.write_text(
        json.dumps(WIDE_CHAR_PAYLOAD, ensure_ascii=False),
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, "-m", "rich.json", str(json_path)],
        capture_output=True,
        encoding="utf-8",
        env=_cli_subprocess_env(),
        check=False,
    )

    assert result.returncode == 0, f"stderr: {result.stderr!r}"
    assert result.stderr == ""
    assert json.loads(result.stdout) == WIDE_CHAR_PAYLOAD
    for key, value in WIDE_CHAR_PAYLOAD.items():
        assert key in result.stdout
        assert value in result.stdout


def test_cli_read_text_explicit_utf8_encoding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`rich.json` CLI explicitly passes encoding='utf-8' to Path.read_text."""
    json_path = tmp_path / "payload.json"
    json_path.write_text(
        json.dumps(WIDE_CHAR_PAYLOAD, ensure_ascii=False),
        encoding="utf-8",
    )

    original_read_text = Path.read_text
    recorded_encodings: list[str | None] = []

    def tracking_read_text(
        self: Path,
        encoding: str | None = None,
        errors: str | None = None,
    ) -> str:
        if self == json_path:
            recorded_encodings.append(encoding)
            if encoding is None:
                # Simulate a non-UTF-8 default locale (e.g. Windows cp1252)
                # so this regression test fails before the fix on all OSes.
                return original_read_text(self, encoding="cp1252", errors=errors)
        return original_read_text(self, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", tracking_read_text)
    monkeypatch.setattr(sys, "argv", ["rich.json", str(json_path), "-i", "4"])
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delitem(sys.modules, "rich.json", raising=False)

    runpy.run_module("rich.json", run_name="__main__")

    captured = capsys.readouterr()
    assert recorded_encodings == ["utf-8"]
    assert captured.err == ""
    assert json.loads(captured.out) == WIDE_CHAR_PAYLOAD
    assert '    "状态": "正常🚀",' in captured.out
    assert '    "地区": "🇨🇳🇺🇸",' in captured.out
    assert '    "步骤": "1️⃣2️⃣",' in captured.out
    assert '    "值班": "👨‍👩‍👧‍👦，你好！"' in captured.out


def test_cli_stdin_wide_chars(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`python -m rich.json -` reads UTF-8 wide-char JSON from stdin."""
    raw_json = json.dumps(WIDE_CHAR_PAYLOAD, ensure_ascii=False)
    monkeypatch.setattr(sys, "stdin", io.StringIO(raw_json))
    monkeypatch.setattr(sys, "argv", ["rich.json", "-"])
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delitem(sys.modules, "rich.json", raising=False)

    runpy.run_module("rich.json", run_name="__main__")

    captured = capsys.readouterr()
    assert captured.err == ""
    assert json.loads(captured.out) == WIDE_CHAR_PAYLOAD
    for key, value in WIDE_CHAR_PAYLOAD.items():
        assert key in captured.out
        assert value in captured.out


def test_cli_subprocess_stdin_wide_chars() -> None:
    """Subprocess `python -m rich.json -` handles CJK and emoji over piped stdin."""
    raw_json = json.dumps(WIDE_CHAR_PAYLOAD, ensure_ascii=False)
    result = subprocess.run(
        [sys.executable, "-m", "rich.json", "-"],
        input=raw_json,
        capture_output=True,
        encoding="utf-8",
        env=_cli_subprocess_env(),
        check=False,
    )

    assert result.returncode == 0, f"stderr: {result.stderr!r}"
    assert result.stderr == ""
    assert json.loads(result.stdout) == WIDE_CHAR_PAYLOAD


def test_cli_missing_file_exits_minus_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing file path reports an error on stderr and exits with -1."""
    missing_path = tmp_path / "missing.json"
    monkeypatch.setattr(sys, "argv", ["rich.json", str(missing_path)])
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delitem(sys.modules, "rich.json", raising=False)

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("rich.json", run_name="__main__")

    assert exc_info.value.code == -1
    captured = capsys.readouterr()
    assert captured.out == ""
    err_flat = captured.err.replace("\n", "")
    assert "Unable to read" in err_flat
    assert "missing.json" in err_flat


def test_cli_invalid_utf8_bytes_exits_minus_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Invalid UTF-8 bytes fail decoding as UTF-8 and exit with -1."""
    bad_path = tmp_path / "invalid_utf8.json"
    # Valid cp1252 ("ÿþ") but invalid UTF-8 so non-UTF-8 reading would miss it.
    bad_path.write_bytes(b'{"key": "\xff\xfe"}')

    original_read_text = Path.read_text

    def non_utf8_default_read_text(
        self: Path,
        encoding: str | None = None,
        errors: str | None = None,
    ) -> str:
        if self == bad_path and encoding is None:
            return original_read_text(self, encoding="cp1252", errors=errors)
        return original_read_text(self, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", non_utf8_default_read_text)
    monkeypatch.setattr(sys, "argv", ["rich.json", str(bad_path)])
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delitem(sys.modules, "rich.json", raising=False)

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("rich.json", run_name="__main__")

    assert exc_info.value.code == -1
    captured = capsys.readouterr()
    assert captured.out == ""
    err_flat = captured.err.replace("\n", "")
    assert "Unable to read" in err_flat
    assert "utf-8" in err_flat.lower()


def test_cli_subprocess_invalid_utf8_bytes_reports_utf8_error(
    tmp_path: Path,
) -> None:
    """Subprocess CLI rejects invalid UTF-8 bytes with UTF-8 decode error."""
    bad_path = tmp_path / "bad_bytes.json"
    bad_path.write_bytes(b'{"key": "\xff\xfe"}')

    result = subprocess.run(
        [sys.executable, "-m", "rich.json", str(bad_path)],
        capture_output=True,
        encoding="utf-8",
        env=_cli_subprocess_env(),
        check=False,
    )

    assert result.returncode != 0
    assert result.stdout == ""
    err_flat = result.stderr.replace("\n", "")
    assert "Unable to read" in err_flat
    assert "utf-8" in err_flat.lower()


def test_json_and_from_data_console_render_exact_cell_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JSON and JSON.from_data preserve CJK/emoji and report exact cell widths."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    raw = json.dumps(WIDE_CHAR_PAYLOAD, ensure_ascii=False)

    from_str = JSON(raw)
    from_data = JSON.from_data(WIDE_CHAR_PAYLOAD)
    unhighlighted = JSON.from_data(WIDE_CHAR_PAYLOAD, highlight=False)

    assert from_str.text.plain == from_data.text.plain
    assert from_str.text.spans == from_data.text.spans
    assert len(from_str.text.spans) > 0
    assert unhighlighted.text.spans == []

    expected_lines = [
        "{",
        '  "状态": "正常🚀",',
        '  "地区": "🇨🇳🇺🇸",',
        '  "步骤": "1️⃣2️⃣",',
        '  "值班": "👨‍👩‍👧‍👦，你好！"',
        "}",
    ]
    expected_widths = [1, 19, 17, 17, 22, 1]

    console = _make_console(width=80)
    assert Measurement.get(console, console.options, from_str).maximum == 22
    assert Measurement.get(console, console.options, from_data).maximum == 22

    for renderable in (from_str, from_data):
        lines = _render_lines(renderable, width=80)
        assert lines == expected_lines
        assert [cell_len(line) for line in lines] == expected_widths


def test_json_in_panel_exact_cell_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JSON / JSON.from_data inside Panel.fit and fixed Panel align borders."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)

    fit_panel = Panel.fit(JSON.from_data(WIDE_CHAR_PAYLOAD), title="数据🚀")
    fit_lines = _render_lines(fit_panel, width=80)

    # 22 content cells + 2 padding cells + 2 border cells = 26
    assert len(fit_lines) == 8
    assert [cell_len(line) for line in fit_lines] == [26] * 8
    assert fit_lines[0].startswith("╭") and fit_lines[0].endswith("╮")
    assert "数据🚀" in fit_lines[0]
    for middle in fit_lines[1:-1]:
        assert middle.startswith("│") and middle.endswith("│")
    assert fit_lines[-1].startswith("╰") and fit_lines[-1].endswith("╯")

    rendered_fit = "\n".join(fit_lines)
    for key, value in WIDE_CHAR_PAYLOAD.items():
        assert key in rendered_fit
        assert value in rendered_fit

    raw = json.dumps(WIDE_CHAR_PAYLOAD, ensure_ascii=False)
    fixed_panel = Panel(JSON(raw), width=32, title="日志👨‍👩‍👧‍👦")
    fixed_lines = _render_lines(fixed_panel, width=80)
    assert len(fixed_lines) == 8
    assert [cell_len(line) for line in fixed_lines] == [32] * 8
    for middle in fixed_lines[1:-1]:
        assert middle.startswith("│") and middle.endswith("│")


def test_json_in_table_exact_cell_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JSON / JSON.from_data inside Table aligns columns to exact cell widths."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)

    table = Table(title="接口响应🚀")
    table.add_column("模块")
    table.add_column("内容")
    table.add_row("状态", JSON.from_data(WIDE_CHAR_PAYLOAD))
    table.add_row("简要", JSON('{"标志": "🇨🇳1️⃣", "提示": "完成！"}'))

    lines = _render_lines(table, width=80)
    assert "接口响应🚀" in lines[0]

    box_lines = lines[1:]
    # Col 0: width 4 + 2 padding = 6; Col 1: width 22 + 2 padding = 24; 3 borders = 33
    assert len(box_lines) > 8
    assert all(cell_len(line) == 33 for line in box_lines)

    pipe_lines = [line for line in box_lines if line.startswith("│")]
    assert len(pipe_lines) > 0
    for line in pipe_lines:
        parts = line.split("│")
        assert len(parts) == 4
        assert parts[0] == ""
        assert parts[3] == ""
        assert cell_len(parts[1]) == 6
        assert cell_len(parts[2]) == 24

    rendered = "\n".join(box_lines)
    for expected in (
        "状态",
        "正常🚀",
        "🇨🇳🇺🇸",
        "1️⃣2️⃣",
        "👨‍👩‍👧‍👦，你好！",
        "标志",
        "🇨🇳1️⃣",
        "完成！",
    ):
        assert expected in rendered


def test_json_highlight_indented_trailing_backslash_path() -> None:
    """Indented JSON strings ending with an escaped backslash keep exact key/str spans."""
    renderable = JSON.from_data({"路径": "D:\\项目\\", "状态": "正常✅"})
    text = renderable.text
    expected_plain = '{\n  "路径": "D:\\\\项目\\\\",\n  "状态": "正常✅"\n}'
    assert text.plain == expected_plain
    assert text.spans == [
        Span(0, 1, "json.brace"),
        Span(4, 8, "json.str"),
        Span(10, 20, "json.str"),
        Span(24, 28, "json.str"),
        Span(30, 35, "json.str"),
        Span(36, 37, "json.brace"),
        Span(4, 8, "json.key"),
        Span(24, 28, "json.key"),
    ]
    assert text.plain[4:8] == '"路径"'
    assert text.plain[10:20] == r'"D:\\项目\\"'
    assert text.plain[24:28] == '"状态"'
    assert text.plain[30:35] == '"正常✅"'


def test_json_highlight_compact_trailing_backslash_path() -> None:
    """Compact JSON (indent=None) with trailing escaped backslash does not corrupt the line."""
    renderable = JSON.from_data({"路径": "D:\\项目\\", "状态": "正常✅"}, indent=None)
    text = renderable.text
    expected_plain = r'{"路径": "D:\\项目\\", "状态": "正常✅"}'
    assert text.plain == expected_plain
    assert text.spans == [
        Span(0, 1, "json.brace"),
        Span(1, 5, "json.str"),
        Span(7, 17, "json.str"),
        Span(19, 23, "json.str"),
        Span(25, 30, "json.str"),
        Span(30, 31, "json.brace"),
        Span(1, 5, "json.key"),
        Span(19, 23, "json.key"),
    ]
    assert text.plain[1:5] == '"路径"'
    assert text.plain[7:17] == r'"D:\\项目\\"'
    assert text.plain[19:23] == '"状态"'
    assert text.plain[25:30] == '"正常✅"'


@pytest.mark.parametrize("indent", [2, None])
def test_json_highlight_trailing_backslash_string_shields_inner_tokens(
    indent: int | None,
) -> None:
    """Brackets, numbers, and booleans inside a trailing-backslash JSON string stay json.str."""
    payload = {"路径": "D:\\项目\\[1]\\true\\", "数量": 42}
    text = JSON.from_data(payload, indent=indent).text
    plain = text.plain

    key_path = '"路径"'
    path_token = r'"D:\\项目\\[1]\\true\\"'
    key_count = '"数量"'

    key_path_start = plain.index(key_path)
    path_start = plain.index(path_token)
    key_count_start = plain.index(key_count)
    num_start = plain.index("42")

    assert text.spans == [
        Span(0, 1, "json.brace"),
        Span(key_path_start, key_path_start + len(key_path), "json.str"),
        Span(path_start, path_start + len(path_token), "json.str"),
        Span(key_count_start, key_count_start + len(key_count), "json.str"),
        Span(num_start, num_start + 2, "json.number"),
        Span(len(plain) - 1, len(plain), "json.brace"),
        Span(key_path_start, key_path_start + len(key_path), "json.key"),
        Span(key_count_start, key_count_start + len(key_count), "json.key"),
    ]


@pytest.mark.parametrize("indent", [2, None])
def test_json_highlight_escaped_quotes_and_odd_even_backslashes(
    indent: int | None,
) -> None:
    """Escaped quotes, odd/even backslashes, and backslash-terminated keys highlight cleanly."""
    payload = {
        "q": '"',
        "bs1": "\\",
        "a": '\\"',
        "b": "\\\\",
        "c": '\\\\\\"',
        "键\\": "值\\\\",
    }
    text = JSON.from_data(payload, indent=indent).text
    plain = text.plain

    str_tokens = [
        plain[span.start : span.end] for span in text.spans if span.style == "json.str"
    ]
    key_tokens = [
        plain[span.start : span.end] for span in text.spans if span.style == "json.key"
    ]
    brace_tokens = [
        plain[span.start : span.end]
        for span in text.spans
        if span.style == "json.brace"
    ]

    expected_keys = ['"q"', '"bs1"', '"a"', '"b"', '"c"', r'"键\\"']
    expected_values = [
        r'"\""',
        r'"\\"',
        r'"\\\""',
        r'"\\\\"',
        r'"\\\\\\\""',
        r'"值\\\\"',
    ]
    expected_all_strs = [
        token for pair in zip(expected_keys, expected_values) for token in pair
    ]

    assert brace_tokens == ["{", "}"]
    assert key_tokens == expected_keys
    assert str_tokens == expected_all_strs
    assert len(text.spans) == (
        len(brace_tokens) + len(expected_all_strs) + len(expected_keys)
    )


@pytest.mark.parametrize(
    "bad_line",
    [
        '"unterminated',
        '"unterminated\\',
        '"unterminated\\\\',
        r'\"escaped_open"',
    ],
)
def test_json_highlight_multiline_and_unterminated_string_safety(
    bad_line: str,
) -> None:
    """Unterminated or escaped-opening strings do not cross newlines or corrupt later lines."""
    highlighter = JSONHighlighter()
    second_line = r'{"键\\": "值\\\\"}'
    sample = f"{bad_line}\n{second_line}"
    text = highlighter(sample)

    line2_offset = len(bad_line) + 1
    assert text.spans == [
        Span(line2_offset, line2_offset + 1, "json.brace"),
        Span(line2_offset + 1, line2_offset + 6, "json.str"),
        Span(line2_offset + 8, line2_offset + 15, "json.str"),
        Span(line2_offset + 15, line2_offset + 16, "json.brace"),
        Span(line2_offset + 1, line2_offset + 6, "json.key"),
    ]


def test_json_highlight_unterminated_eof_and_escaped_only_strings() -> None:
    """Unterminated EOF strings stay empty; empty and escape-only JSON strings match cleanly."""
    highlighter = JSONHighlighter()

    for unterminated in (
        '"unterminated\\',
        '"unterminated\\\\',
        '"' + "\\\\" * 2000,
        '"' + '\\"' * 2000,
    ):
        assert highlighter(unterminated).spans == []

    for token in ('""', r'"\\"', r'"\""', r'"\\\""', r'"\\\\"'):
        assert highlighter(token).spans == [Span(0, len(token), "json.str")]


def test_json_highlight_large_string_uses_unrolled_linear_scan() -> None:
    """Large JSON string payloads (~200 KB) highlight accurately without SRE stack blowup."""
    payload = "A" * 200_000 + "中文\\\\"
    sample = f'{{"路径": "{payload}", "状态": "正常✅"}}'
    highlighter = JSONHighlighter()
    text = highlighter(sample)

    value_start = sample.index(f'"{payload}"')
    value_end = value_start + len(payload) + 2
    assert Span(value_start, value_end, "json.str") in text.spans
    status_key_start = sample.index('"状态"')
    assert Span(status_key_start, status_key_start + 4, "json.key") in text.spans
