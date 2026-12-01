from __future__ import annotations

import ctypes
import io
import sys
from dataclasses import dataclass
from typing import cast

import pytest

if sys.platform != "win32":
    pytest.skip("windows only", allow_module_level=True)

from ctypes import wintypes

from rich import _win32_console
from rich._win32_console import (
    COORD,
    STDOUT,
    FillConsoleOutputCharacter,
    LegacyWindowsTerm,
    WindowsCoordinates,
)
from rich._windows_renderer import legacy_windows_render
from rich.control import Control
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
