import sys
from dataclasses import dataclass


@dataclass
class WindowsConsoleFeatures:
    """Windows features available."""

    vt: bool = False
    """The console supports VT codes."""
    truecolor: bool = False
    """The console supports truecolor."""


try:
    import ctypes
    from ctypes import LibraryLoader

    if sys.platform == "win32":
        windll = LibraryLoader(ctypes.WinDLL)
    else:
        windll = None
        raise ImportError("Not windows")

    from rich._win32_console import (
        ENABLE_VIRTUAL_TERMINAL_PROCESSING,
        STDOUT,
        GetConsoleMode,
        GetStdHandle,
        LegacyWindowsError,
    )

except (AttributeError, ImportError, ValueError):
    # Fallback if we can't load the Windows DLL
    def _windows_supports_truecolor() -> bool:
        return False

    def _get_windows_console_info(
        std_handle: int = -11,
    ) -> tuple[WindowsConsoleFeatures, bool]:
        return (WindowsConsoleFeatures(), False)

else:

    def _windows_supports_truecolor() -> bool:
        """Check whether this Windows version supports truecolor VT sequences."""
        win_version = sys.getwindowsversion()
        return win_version.major > 10 or (
            win_version.major == 10 and win_version.build >= 15063
        )

    def _get_windows_console_info(
        std_handle: int = STDOUT,
    ) -> tuple[WindowsConsoleFeatures, bool]:
        """Get Windows console features and whether the handle is a console.

        Args:
            std_handle (int): Win32 standard device handle ID (defaults to STDOUT, -11).

        Returns:
            tuple[WindowsConsoleFeatures, bool]: Features and True if attached to a console.
        """
        handle = GetStdHandle(std_handle)
        try:
            console_mode = GetConsoleMode(handle)
            is_console = True
        except LegacyWindowsError:
            console_mode = 0
            is_console = False
        vt = is_console and bool(console_mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING)
        truecolor = vt and _windows_supports_truecolor()
        return (WindowsConsoleFeatures(vt=vt, truecolor=truecolor), is_console)


def get_windows_console_features() -> WindowsConsoleFeatures:
    """Get windows console features.

    Returns:
        WindowsConsoleFeatures: An instance of WindowsConsoleFeatures.
    """
    return _get_windows_console_info()[0]


if __name__ == "__main__":
    import platform

    features = get_windows_console_features()
    from rich import print

    print(f'platform="{platform.system()}"')
    print(repr(features))
