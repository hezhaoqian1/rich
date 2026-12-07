import io
import re
from typing import IO, TYPE_CHECKING, Any

from .ansi import AnsiDecoder
from .text import Text

if TYPE_CHECKING:
    from .console import Console

_INCOMPLETE_CSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*")


def _split_incomplete_ansi(text: str) -> tuple[str, str]:
    """Split off a trailing incomplete ANSI/OSC/charset escape sequence."""
    esc_index = text.rfind("\x1b")
    if esc_index == -1:
        return text, ""
    if esc_index == len(text) - 1:
        prev_esc = text.rfind("\x1b", 0, esc_index)
        if (
            prev_esc != -1
            and text.startswith("\x1b]", prev_esc)
            and text.find("\x07", prev_esc + 2, esc_index) == -1
        ):
            return text[:prev_esc], text[prev_esc:]
        return text[:esc_index], text[esc_index:]
    next_char = text[esc_index + 1]
    if next_char == "]":
        if text.find("\x07", esc_index + 2) == -1:
            return text[:esc_index], text[esc_index:]
    elif next_char == "[":
        if _INCOMPLETE_CSI_RE.fullmatch(text, esc_index) is not None:
            return text[:esc_index], text[esc_index:]
    elif next_char == "(" and esc_index + 2 == len(text):
        return text[:esc_index], text[esc_index:]
    return text, ""


class FileProxy(io.TextIOBase):
    """Wraps a file (e.g. sys.stdout) and redirects writes to a console."""

    def __init__(self, console: "Console", file: IO[str]) -> None:
        self.__console = console
        self.__file = file
        self.__buffer: list[str] = []
        self.__ansi_decoder = AnsiDecoder()

    @property
    def rich_proxied_file(self) -> IO[str]:
        """Get proxied file."""
        return self.__file

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__file, name)

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        length = len(text)
        buffer = self.__buffer
        lines: list[str] = []
        while text:
            line, new_line, text = text.partition("\n")
            if new_line:
                full_line = "".join(buffer) + line
                if full_line.endswith("\r"):
                    full_line = full_line[:-1]
                lines.append(full_line)
                buffer.clear()
            else:
                buffer.append(line)
                break
        if lines:
            console = self.__console
            with console:
                output = Text("\n").join(
                    self.__ansi_decoder.decode_line(line) for line in lines
                )
                console.print(output)
        return length

    def flush(self) -> None:
        output = "".join(self.__buffer)
        del self.__buffer[:]
        if not output:
            return
        if "\x1b" in output:
            output, remainder = _split_incomplete_ansi(output)
            if remainder:
                self.__buffer.append(remainder)
        if output.endswith("\r"):
            output = output[:-1]
        if output:
            decoded = self.__ansi_decoder.decode_line(output)
            if decoded:
                self.__console.print(decoded)

    def fileno(self) -> int:
        return self.__file.fileno()

    def isatty(self) -> bool:
        return self.__file.isatty()
