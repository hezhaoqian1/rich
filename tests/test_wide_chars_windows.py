from __future__ import annotations

import ctypes
import io
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import cast

import pytest

if sys.platform != "win32":
    pytest.skip("windows only", allow_module_level=True)

from ctypes import wintypes

from rich import _win32_console, _windows
from rich._win32_console import (
    COORD,
    ENABLE_VIRTUAL_TERMINAL_PROCESSING,
    STDERR,
    STDOUT,
    FillConsoleOutputCharacter,
    LegacyWindowsError,
    LegacyWindowsTerm,
    WindowsCoordinates,
)
from rich._windows import WindowsConsoleFeatures, get_windows_console_features
from rich._windows_renderer import legacy_windows_render
from rich.console import Console, detect_legacy_windows
from rich.control import Control
from rich.panel import Panel
from rich.segment import ControlCode, ControlType, Segment
from rich.style import Style

DEFAULT_ATTR = 7


@dataclass
class _StubScreenBufferInfo:
    dwCursorPosition: COORD
    dwSize: COORD
    wAttributes: int = DEFAULT_ATTR


class _FakeConsoleState:
    """In-memory fake for Win32 console screen buffer state."""

    def __init__(
        self,
        *,
        row: int = 0,
        col: int = 0,
        height: int = 25,
        width: int = 80,
        default_attr: int = DEFAULT_ATTR,
    ) -> None:
        self.row = row
        self.col = col
        self.height = height
        self.width = width
        self.default_attr = default_attr
        self.handle_requests: list[int] = []
        self.attribute_calls: list[tuple[wintypes.HANDLE, int]] = []
        self.cursor_moves: list[WindowsCoordinates] = []

    def get_std_handle(self, handle: int = STDOUT) -> wintypes.HANDLE:
        self.handle_requests.append(handle)
        return wintypes.HANDLE(1000 - handle)

    def get_screen_buffer_info(
        self, std_handle: wintypes.HANDLE
    ) -> _StubScreenBufferInfo:
        return _StubScreenBufferInfo(
            dwCursorPosition=COORD(self.col, self.row),
            dwSize=COORD(self.width, self.height),
            wAttributes=self.default_attr,
        )

    def set_text_attribute(
        self, std_handle: wintypes.HANDLE, attributes: wintypes.WORD | int
    ) -> bool:
        attr_value = (
            attributes.value if isinstance(attributes, ctypes.c_ushort) else attributes
        )
        self.attribute_calls.append((std_handle, int(attr_value)))
        return True

    def set_cursor_position(
        self, std_handle: wintypes.HANDLE, coords: WindowsCoordinates
    ) -> bool:
        self.row = coords.row
        self.col = coords.col
        self.cursor_moves.append(coords)
        return True


def _install_fake_console(
    monkeypatch: pytest.MonkeyPatch, state: _FakeConsoleState
) -> None:
    monkeypatch.setattr(_win32_console, "GetStdHandle", state.get_std_handle)
    monkeypatch.setattr(
        _win32_console, "GetConsoleScreenBufferInfo", state.get_screen_buffer_info
    )
    monkeypatch.setattr(
        _win32_console, "SetConsoleTextAttribute", state.set_text_attribute
    )
    monkeypatch.setattr(
        _win32_console, "SetConsoleCursorPosition", state.set_cursor_position
    )


class _FdStringIO(io.StringIO):
    def __init__(self, fd: int) -> None:
        super().__init__()
        self._fd = fd

    def fileno(self) -> int:
        return self._fd


class _RaisingFilenoStringIO(io.StringIO):
    def __init__(self, exc: Exception) -> None:
        super().__init__()
        self._exc = exc

    def fileno(self) -> int:
        raise self._exc


class _RaisingWriteStream(io.StringIO):
    def __init__(self, exc: BaseException) -> None:
        super().__init__()
        self._exc = exc

    def write(self, s: str) -> int:
        raise self._exc


class _RaisingFlushStream(io.StringIO):
    def __init__(self, exc: BaseException) -> None:
        super().__init__()
        self._exc = exc

    def flush(self) -> None:
        raise self._exc


class _CountingLegacyTerm(LegacyWindowsTerm):
    def __init__(self, file: io.StringIO) -> None:
        super().__init__(file)
        self.calls: list[str] = []

    def move_cursor_up(self) -> None:
        self.calls.append("move_cursor_up")
        super().move_cursor_up()

    def move_cursor_down(self) -> None:
        self.calls.append("move_cursor_down")
        super().move_cursor_down()

    def move_cursor_forward(self) -> None:
        self.calls.append("move_cursor_forward")
        super().move_cursor_forward()

    def move_cursor_backward(self) -> None:
        self.calls.append("move_cursor_backward")
        super().move_cursor_backward()


# --- Bug 1: LegacyWindowsTerm STDERR vs STDOUT handle selection ---


def test_stderr_constant_defined() -> None:
    assert _win32_console.STDOUT == -11
    assert _win32_console.STDERR == -12


def test_legacy_windows_term_uses_stderr_handle_for_sys_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _FakeConsoleState()
    _install_fake_console(monkeypatch, state)

    LegacyWindowsTerm(sys.stderr)

    assert state.handle_requests == [-12]


def test_legacy_windows_term_uses_stderr_handle_for_captured_sys_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _FakeConsoleState()
    _install_fake_console(monkeypatch, state)

    # Simulate redirected/captured sys.stderr whose fileno() raises UnsupportedOperation.
    captured_stderr = io.StringIO()
    monkeypatch.setattr(sys, "stderr", captured_stderr)

    LegacyWindowsTerm(sys.stderr)

    assert state.handle_requests == [-12]


def test_legacy_windows_term_uses_stderr_handle_for_fd_2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _FakeConsoleState()
    _install_fake_console(monkeypatch, state)

    stderr_dup = _FdStringIO(2)
    assert stderr_dup is not sys.stderr

    LegacyWindowsTerm(stderr_dup)

    assert state.handle_requests == [-12]


def test_legacy_windows_term_uses_stdout_handle_for_stdout_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _FakeConsoleState()
    _install_fake_console(monkeypatch, state)

    LegacyWindowsTerm(sys.stdout)
    LegacyWindowsTerm(_FdStringIO(1))
    LegacyWindowsTerm(io.StringIO())
    LegacyWindowsTerm(_RaisingFilenoStringIO(AttributeError("no fileno")))
    LegacyWindowsTerm(_RaisingFilenoStringIO(OSError("bad fd")))
    LegacyWindowsTerm(_RaisingFilenoStringIO(ValueError("closed")))
    LegacyWindowsTerm(_RaisingFilenoStringIO(io.UnsupportedOperation("no fileno")))

    assert state.handle_requests == [-11, -11, -11, -11, -11, -11, -11]


# --- Bug 2: LegacyWindowsTerm.write_styled restores attributes on exception ---


def test_write_styled_restores_attributes_on_unicode_encode_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _FakeConsoleState(default_attr=DEFAULT_ATTR)
    _install_fake_console(monkeypatch, state)

    raw = io.BytesIO()
    gbk_stream = io.TextIOWrapper(raw, encoding="gbk", errors="strict")
    term = LegacyWindowsTerm(gbk_stream)

    with pytest.raises(UnicodeEncodeError):
        term.write_styled("你好🚀", Style.parse("bold red on blue"))

    assert len(state.attribute_calls) == 2
    assert state.attribute_calls[0][1] == (12 | (1 << 4))
    assert state.attribute_calls[1][1] == DEFAULT_ATTR


def test_write_styled_restores_attributes_on_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _FakeConsoleState(default_attr=DEFAULT_ATTR)
    _install_fake_console(monkeypatch, state)

    stream = _RaisingWriteStream(KeyboardInterrupt())
    term = LegacyWindowsTerm(stream)

    with pytest.raises(KeyboardInterrupt):
        term.write_styled("中文测试", Style.parse("yellow"))

    assert len(state.attribute_calls) == 2
    assert state.attribute_calls[1][1] == DEFAULT_ATTR


def test_write_styled_restores_attributes_on_flush_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _FakeConsoleState(default_attr=DEFAULT_ATTR)
    _install_fake_console(monkeypatch, state)

    stream = _RaisingFlushStream(OSError("broken pipe"))
    term = LegacyWindowsTerm(stream)

    with pytest.raises(OSError, match="broken pipe"):
        term.write_styled("中文输出", Style.parse("green"))

    assert len(state.attribute_calls) == 2
    assert state.attribute_calls[1][1] == DEFAULT_ATTR


def test_write_styled_chinese_and_emoji_utf8_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _FakeConsoleState(default_attr=DEFAULT_ATTR)
    _install_fake_console(monkeypatch, state)

    raw = io.BytesIO()
    utf8_stream = io.TextIOWrapper(raw, encoding="utf-8", errors="strict")
    term = LegacyWindowsTerm(utf8_stream)

    term.write_styled("你好世界 🚀🎉", Style.parse("bright_green"))

    assert raw.getvalue().decode("utf-8") == "你好世界 🚀🎉"
    assert len(state.attribute_calls) == 2
    assert state.attribute_calls[0][1] == 10
    assert state.attribute_calls[1][1] == DEFAULT_ATTR


# --- Bug 3: _FillConsoleOutputCharacterW binds WCHAR as ctypes.c_wchar ---


def test_fill_console_output_character_argtypes_uses_c_wchar() -> None:
    assert _win32_console._FillConsoleOutputCharacterW.argtypes[1] is ctypes.c_wchar


@pytest.mark.parametrize("char", [" ", "─", "中", "全"])
def test_fill_console_output_character_passes_c_wchar(
    monkeypatch: pytest.MonkeyPatch, char: str
) -> None:
    recorded_chars: list[object] = []

    def fake_fill(
        std_handle: wintypes.HANDLE,
        character: object,
        num_characters: wintypes.DWORD,
        start: WindowsCoordinates,
        written_ptr: object,
    ) -> int:
        recorded_chars.append(character)
        return 1

    monkeypatch.setattr(_win32_console, "_FillConsoleOutputCharacterW", fake_fill)

    FillConsoleOutputCharacter(
        wintypes.HANDLE(1),
        char,
        length=5,
        start=WindowsCoordinates(row=2, col=3),
    )

    assert len(recorded_chars) == 1
    passed = recorded_chars[0]
    assert isinstance(passed, ctypes.c_wchar)
    assert passed.value == char


def test_fill_console_output_character_winfunctype_wide_char(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, int, int, int]] = []
    callback_type = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HANDLE,
        ctypes.c_wchar,
        wintypes.DWORD,
        COORD,
        ctypes.POINTER(wintypes.DWORD),
    )

    def native_stub(
        handle: int,
        ch: str,
        length: int,
        coord: COORD,
        written_ptr: ctypes._Pointer[wintypes.DWORD],
    ) -> int:
        seen.append((ch, length, coord.X, coord.Y))
        written_ptr[0] = length
        return 1

    c_func = callback_type(native_stub)
    c_func.argtypes = [
        wintypes.HANDLE,
        ctypes.c_wchar,
        wintypes.DWORD,
        cast(type[COORD], WindowsCoordinates),
        ctypes.POINTER(wintypes.DWORD),
    ]
    c_func.restype = wintypes.BOOL

    monkeypatch.setattr(_win32_console, "_FillConsoleOutputCharacterW", c_func)

    written = FillConsoleOutputCharacter(
        wintypes.HANDLE(1),
        "中",
        length=4,
        start=WindowsCoordinates(row=3, col=6),
    )

    assert written == 4
    assert seen == [("中", 4, 6, 3)]


# --- Bug 4: legacy_windows_render respects cursor movement counts ---


@pytest.mark.parametrize(
    ("control_type", "method_name"),
    [
        (ControlType.CURSOR_UP, "move_cursor_up"),
        (ControlType.CURSOR_DOWN, "move_cursor_down"),
        (ControlType.CURSOR_FORWARD, "move_cursor_forward"),
        (ControlType.CURSOR_BACKWARD, "move_cursor_backward"),
    ],
)
@pytest.mark.parametrize(
    ("code_arg", "expected_count"),
    [
        (None, 1),
        (-2, 0),
        (0, 0),
        (1, 1),
        (4, 4),
    ],
)
def test_legacy_windows_render_cursor_movement_counts(
    monkeypatch: pytest.MonkeyPatch,
    control_type: ControlType,
    method_name: str,
    code_arg: int | None,
    expected_count: int,
) -> None:
    state = _FakeConsoleState(row=10, col=10, height=30, width=80)
    _install_fake_console(monkeypatch, state)
    term = _CountingLegacyTerm(io.StringIO())

    control_code: ControlCode = (
        (control_type,) if code_arg is None else (control_type, code_arg)
    )
    legacy_windows_render([Segment("", None, [control_code])], term)

    assert term.calls == [method_name] * expected_count


def test_legacy_windows_render_control_move_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _FakeConsoleState(row=5, col=3, height=25, width=80)
    _install_fake_console(monkeypatch, state)
    stream = io.StringIO()
    term = LegacyWindowsTerm(stream)

    buffer = [
        Control.move(x=4, y=-2).segment,
        Segment("你好世界 🚀", Style.parse("bold cyan")),
        Control.move(x=-2, y=3).segment,
    ]
    legacy_windows_render(buffer, term)

    assert stream.getvalue() == "你好世界 🚀"
    assert term.cursor_position == WindowsCoordinates(row=6, col=5)
    assert len(state.attribute_calls) == 2
    assert state.attribute_calls[1][1] == DEFAULT_ATTR


def test_legacy_windows_render_cursor_wrap_multi_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _FakeConsoleState(row=2, col=8, height=10, width=10)
    _install_fake_console(monkeypatch, state)
    term = LegacyWindowsTerm(io.StringIO())

    legacy_windows_render([Control.move(x=4).segment], term)
    assert term.cursor_position == WindowsCoordinates(row=3, col=2)

    legacy_windows_render([Control.move(x=-4).segment], term)
    assert term.cursor_position == WindowsCoordinates(row=2, col=8)


def test_legacy_windows_render_move_to_column_with_row_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _FakeConsoleState(row=5, col=1, height=20, width=40)
    _install_fake_console(monkeypatch, state)
    term = LegacyWindowsTerm(io.StringIO())

    legacy_windows_render([Control.move_to_column(x=6, y=-2).segment], term)
    # Upstream convention: CURSOR_MOVE_TO_COLUMN subtracts 1 from column (6 -> 5),
    # then CURSOR_UP moves up 2 rows (5 -> 3).
    assert term.cursor_position == WindowsCoordinates(row=3, col=5)


def test_legacy_windows_render_restores_attributes_on_encode_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _FakeConsoleState(default_attr=DEFAULT_ATTR)
    _install_fake_console(monkeypatch, state)

    gbk_stream = io.TextIOWrapper(io.BytesIO(), encoding="gbk", errors="strict")
    term = LegacyWindowsTerm(gbk_stream)

    with pytest.raises(UnicodeEncodeError):
        legacy_windows_render(
            [Segment("错误🔥", Style.parse("bold red"))],
            term,
        )

    assert len(state.attribute_calls) == 2
    assert state.attribute_calls[1][1] == DEFAULT_ATTR


# --- Windows per-stream handle probing, pipe ANSI output, color_system=None & hint ---


class _FdTtyStringIO(io.StringIO):
    def __init__(self, fd: int, *, tty: bool = True, encoding: str = "utf-8") -> None:
        super().__init__()
        self._fd = fd
        self._tty = tty
        self._encoding = encoding

    def fileno(self) -> int:
        return self._fd

    def isatty(self) -> bool:
        return self._tty

    @property
    def encoding(self) -> str:
        return self._encoding

    @encoding.setter
    def encoding(self, value: str) -> None:
        self._encoding = value


class _FdTextIOWrapper(io.TextIOWrapper):
    def __init__(self, raw: io.BytesIO, fd: int, encoding: str = "gbk") -> None:
        super().__init__(raw, encoding=encoding, errors="strict")
        self._fd = fd

    def fileno(self) -> int:
        return self._fd


def _install_fake_console_modes(
    monkeypatch: pytest.MonkeyPatch,
    modes_by_std_handle: dict[int, int | None],
) -> list[int]:
    """Patch rich._windows GetStdHandle/GetConsoleMode by std_handle (-11/-12).

    A value of None simulates a non-console handle (pipe/file -> LegacyWindowsError).
    """
    probed: list[int] = []
    handle_to_std: dict[int, int] = {}

    def fake_get_std_handle(std_handle: int = STDOUT) -> wintypes.HANDLE:
        probed.append(std_handle)
        raw_handle = 2000 - std_handle
        handle_to_std[raw_handle] = std_handle
        return wintypes.HANDLE(raw_handle)

    def fake_get_console_mode(handle: wintypes.HANDLE) -> int:
        raw = handle.value
        assert raw is not None
        std_handle = handle_to_std[raw]
        mode = modes_by_std_handle.get(std_handle)
        if mode is None:
            raise LegacyWindowsError("Not a console")
        return mode

    monkeypatch.setattr(_windows, "GetStdHandle", fake_get_std_handle)
    monkeypatch.setattr(_windows, "GetConsoleMode", fake_get_console_mode)
    return probed


def test_windows_console_features_public_api_and_repr_unchanged() -> None:
    default_features = WindowsConsoleFeatures()
    assert default_features.vt is False
    assert default_features.truecolor is False
    assert repr(default_features) == "WindowsConsoleFeatures(vt=False, truecolor=False)"

    vt_features = WindowsConsoleFeatures(vt=True, truecolor=True)
    assert repr(vt_features) == "WindowsConsoleFeatures(vt=True, truecolor=True)"

    probed = get_windows_console_features()
    assert isinstance(probed, WindowsConsoleFeatures)


def test_get_windows_console_info_probes_requested_handle_and_distinguishes_pipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rich._windows import _get_windows_console_info, _windows_supports_truecolor

    probed = _install_fake_console_modes(
        monkeypatch,
        {
            STDOUT: None,  # redirected pipe/file
            STDERR: ENABLE_VIRTUAL_TERMINAL_PROCESSING,  # real VT console
        },
    )

    stdout_features, stdout_is_console = _get_windows_console_info(STDOUT)
    assert stdout_is_console is False
    assert stdout_features == WindowsConsoleFeatures(vt=False, truecolor=False)

    stderr_features, stderr_is_console = _get_windows_console_info(STDERR)
    assert stderr_is_console is True
    assert stderr_features == WindowsConsoleFeatures(
        vt=True, truecolor=_windows_supports_truecolor()
    )

    assert probed == [STDOUT, STDERR]
    assert get_windows_console_features() == WindowsConsoleFeatures(
        vt=False, truecolor=False
    )


def test_detect_legacy_windows_live_console_vs_pipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Live probe without stale module-level cache: VT-disabled pipe/legacy returns True,
    # and enabling VT immediately returns False.
    _install_fake_console_modes(monkeypatch, {STDOUT: None})
    assert detect_legacy_windows() is True

    _install_fake_console_modes(monkeypatch, {STDOUT: 0})
    assert detect_legacy_windows() is True

    _install_fake_console_modes(
        monkeypatch, {STDOUT: ENABLE_VIRTUAL_TERMINAL_PROCESSING}
    )
    assert detect_legacy_windows() is False


def test_subprocess_piped_stdout_force_color_emits_ansi_truecolor_for_cjk_emoji() -> (
    None
):
    """Real Windows piped subprocess with FORCE_COLOR=1 emits truecolor ANSI without split-brain legacy_windows."""
    script = (
        "from rich.console import Console\n"
        "from rich.panel import Panel\n"
        "c = Console()\n"
        "assert c.is_terminal is True, f'is_terminal={c.is_terminal}'\n"
        "assert c.legacy_windows is False, f'legacy_windows={c.legacy_windows}'\n"
        "assert c.width == 80, f'width={c.width}'\n"
        "assert c.color_system == 'truecolor', f'color_system={c.color_system}'\n"
        "c.print(Panel('[bold rgb(255,100,0)][link=https://example.com]你好🚀[/link][/]', expand=False))\n"
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("NO_COLOR", "TERM", "COLORTERM", "TTY_COMPATIBLE", "FORCE_COLOR")
    }
    env["FORCE_COLOR"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    output = proc.stdout.decode("utf-8")
    assert "\x1b[" in output
    assert "38;2;255;100;0" in output
    assert "\x1b]8;" in output
    assert "https://example.com" in output
    assert "╭" in output
    assert "╮" in output
    assert "┌" not in output
    assert "你好🚀" in output


def test_redirected_stdout_with_vt_stderr_keeps_truecolor_and_rounded_panels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probed = _install_fake_console_modes(
        monkeypatch,
        {
            STDOUT: None,
            STDERR: ENABLE_VIRTUAL_TERMINAL_PROCESSING,
        },
    )
    stdout_pipe = _FdTtyStringIO(1, tty=False)
    stderr_tty = _FdTtyStringIO(2, tty=True)
    monkeypatch.setattr(sys, "stdout", stdout_pipe)
    monkeypatch.setattr(sys, "stderr", stderr_tty)

    console = Console(stderr=True, width=30, _environ={})
    assert console.legacy_windows is False
    assert console.color_system == "truecolor"
    assert STDERR in probed
    assert STDOUT not in probed

    console.print(Panel("你好世界", expand=False))
    rendered = stderr_tty.getvalue()
    assert "╭" in rendered
    assert "╮" in rendered
    assert "╰" in rendered
    assert "╯" in rendered
    assert "┌" not in rendered
    assert "你好世界" in rendered


def test_redirected_stdout_with_legacy_stderr_detects_legacy_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probed = _install_fake_console_modes(
        monkeypatch,
        {
            STDOUT: None,
            STDERR: 0,
        },
    )
    monkeypatch.setattr(sys, "stdout", _FdTtyStringIO(1, tty=False))
    monkeypatch.setattr(sys, "stderr", _FdTtyStringIO(2, tty=True))

    console = Console(stderr=True, _environ={})
    assert console.legacy_windows is True
    assert console.color_system == "windows"
    assert STDERR in probed
    assert STDOUT not in probed


def test_legacy_stdout_does_not_mark_stringio_or_non_std_fd_as_legacy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_console_modes(monkeypatch, {STDOUT: 0, STDERR: 0})

    string_console = Console(file=io.StringIO(), _environ={})
    assert string_console.legacy_windows is False

    file_fd_console = Console(file=_FdStringIO(3), _environ={})
    assert file_fd_console.legacy_windows is False

    # Control: an actual stdout fd=1 stream on a legacy console IS legacy_windows=True.
    stdout_console = Console(file=_FdTtyStringIO(1, tty=True), _environ={})
    assert stdout_console.legacy_windows is True
    assert stdout_console.color_system == "windows"


@pytest.mark.parametrize("no_color", [False, True])
def test_legacy_windows_color_system_none_strips_styles_without_win32_color_calls(
    monkeypatch: pytest.MonkeyPatch,
    no_color: bool,
) -> None:
    state = _FakeConsoleState(default_attr=DEFAULT_ATTR)
    _install_fake_console(monkeypatch, state)
    _install_fake_console_modes(monkeypatch, {STDOUT: 0})

    stream = _FdTtyStringIO(1, tty=True)
    console = Console(
        file=stream,
        width=40,
        legacy_windows=True,
        force_terminal=True,
        color_system=None,
        no_color=no_color,
        _environ={},
    )
    console.print("[bold red on blue]你好世界🚀[/]", end="")

    assert stream.getvalue() == "你好世界🚀"
    assert state.attribute_calls == []


def test_legacy_windows_no_color_removes_fg_bg_colors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _FakeConsoleState(default_attr=DEFAULT_ATTR)
    _install_fake_console(monkeypatch, state)
    _install_fake_console_modes(monkeypatch, {STDOUT: 0})

    stream = _FdTtyStringIO(1, tty=True)
    console = Console(
        file=stream,
        width=40,
        legacy_windows=True,
        force_terminal=True,
        color_system="windows",
        no_color=True,
        _environ={},
    )
    # no_color=True strips fg/bg color so Win32 attributes stay at DEFAULT_ATTR.
    console.print("[red on blue]纯色中文[/][bold red on blue]加粗中文[/]", end="")
    assert stream.getvalue() == "纯色中文加粗中文"
    assert all(attr == DEFAULT_ATTR for _handle, attr in state.attribute_calls)

    # Positive control: no_color=False applies red fg + blue bg Win32 attributes (12 | (1 << 4) = 28).
    color_state = _FakeConsoleState(default_attr=DEFAULT_ATTR)
    _install_fake_console(monkeypatch, color_state)
    color_stream = _FdTtyStringIO(1, tty=True)
    color_console = Console(
        file=color_stream,
        width=40,
        legacy_windows=True,
        force_terminal=True,
        color_system="windows",
        no_color=False,
        _environ={},
    )
    color_console.print("[bold red on blue]彩色中文[/]", end="")
    assert color_stream.getvalue() == "彩色中文"
    assert color_state.attribute_calls[0][1] == (12 | (1 << 4))
    assert color_state.attribute_calls[1][1] == DEFAULT_ATTR


def test_legacy_windows_unicode_encode_error_adds_hint_and_restores_attributes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _FakeConsoleState(default_attr=DEFAULT_ATTR)
    _install_fake_console(monkeypatch, state)
    _install_fake_console_modes(monkeypatch, {STDOUT: 0})

    gbk_fd1 = _FdTextIOWrapper(io.BytesIO(), fd=1, encoding="gbk")
    console = Console(
        file=gbk_fd1,
        width=40,
        legacy_windows=True,
        force_terminal=True,
        color_system="windows",
        _environ={},
    )

    with pytest.raises(UnicodeEncodeError) as exc_info:
        console.print("[bold red]你好🚀[/]", end="")

    assert "PYTHONIOENCODING=utf-8" in exc_info.value.reason
    assert len(state.attribute_calls) == 2
    assert state.attribute_calls[1][1] == DEFAULT_ATTR


def test_piped_stdout_skips_legacy_windows_render_and_emits_ansi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _FakeConsoleState(default_attr=DEFAULT_ATTR)
    _install_fake_console(monkeypatch, state)
    _install_fake_console_modes(monkeypatch, {STDOUT: None})

    pipe_fd1 = _FdTtyStringIO(1, tty=False)
    console = Console(
        file=pipe_fd1,
        width=40,
        _environ={"FORCE_COLOR": "1"},
    )
    assert console.color_system == "truecolor"
    console.print("[bold rgb(255,100,0)]你好🚀[/]", end="")

    rendered = pipe_fd1.getvalue()
    assert "\x1b[" in rendered
    assert "38;2;255;100;0" in rendered
    assert "你好🚀" in rendered
    # LegacyWindowsTerm must NOT be called when stdout is a pipe.
    assert state.handle_requests == []
    assert state.attribute_calls == []


def test_reassigned_vt_stderr_skips_legacy_windows_render_in_write_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reassigning console.file from piped stdout to a real VT stderr keeps truecolor ANSI."""
    state = _FakeConsoleState(default_attr=DEFAULT_ATTR)
    _install_fake_console(monkeypatch, state)
    _install_fake_console_modes(
        monkeypatch,
        {
            STDOUT: None,
            STDERR: ENABLE_VIRTUAL_TERMINAL_PROCESSING,
        },
    )

    pipe_fd1 = _FdTtyStringIO(1, tty=False)
    vt_fd2 = _FdTtyStringIO(2, tty=True)
    console = Console(file=pipe_fd1, width=40, _environ={"FORCE_COLOR": "1"})
    assert console.color_system == "truecolor"

    console.file = vt_fd2
    console.print("[bold rgb(255,100,0)]切换至VT标准错误🚀[/]", end="")

    rendered = vt_fd2.getvalue()
    assert "\x1b[" in rendered
    assert "38;2;255;100;0" in rendered
    assert "切换至VT标准错误🚀" in rendered
    assert state.handle_requests == []
    assert state.attribute_calls == []


def test_merged_stderr_to_stdout_legacy_conhost_renders_to_stdout_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When sys.stderr = sys.stdout on legacy conhost (2>err.log), LegacyWindowsTerm uses STDOUT (-11)."""
    state = _FakeConsoleState(default_attr=DEFAULT_ATTR)
    _install_fake_console(monkeypatch, state)
    probed = _install_fake_console_modes(
        monkeypatch,
        {
            STDOUT: 0,  # real legacy conhost on fd 1
            STDERR: None,  # redirected err.log on fd 2
        },
    )

    merged_stdout = _FdTtyStringIO(1, tty=True)
    monkeypatch.setattr(sys, "stdout", merged_stdout)
    monkeypatch.setattr(sys, "stderr", merged_stdout)

    console = Console(width=40, _environ={})
    assert console.legacy_windows is True
    assert console.color_system == "windows"

    console.print("[bold red]合并标准错误输出🚀[/]", end="")

    assert merged_stdout.getvalue() == "合并标准错误输出🚀"
    assert probed == [STDOUT, STDOUT, STDOUT]
    assert state.handle_requests == [STDOUT]
    assert len(state.attribute_calls) == 2
    assert state.attribute_calls[0][0].value == 1000 - STDOUT
    assert state.attribute_calls[0][1] == 12
    assert state.attribute_calls[1][1] == DEFAULT_ATTR
