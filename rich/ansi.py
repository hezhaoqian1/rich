import re
import sys
from contextlib import suppress
from typing import Iterable, Iterator, NamedTuple

from .color import Color
from .style import Style
from .text import Span, Text

re_ansi = re.compile(
    r"""
(?:\x1b[0-?])|
(?:\x1b\]([^\x07\x1b]*)(?:\x1b\\|\x07))|
(?:\x1b([(@-Z\\-_]|\[[0-?]*[ -/]*[@-~]))
""",
    re.VERBOSE,
)


class _AnsiToken(NamedTuple):
    """Result of ansi tokenized string."""

    plain: str = ""
    sgr: str | None = ""
    osc: str | None = ""


def _ansi_tokenize(ansi_text: str) -> Iterable[_AnsiToken]:
    """Tokenize a string in to plain text and ANSI codes.

    Args:
        ansi_text (str): A String containing ANSI codes.

    Yields:
        AnsiToken: A named tuple of (plain, sgr, osc)
    """

    position = 0
    sgr: str | None
    osc: str | None
    for match in re_ansi.finditer(ansi_text):
        start, end = match.span(0)
        osc, sgr = match.groups()
        if start > position:
            yield _AnsiToken(ansi_text[position:start])
        if sgr:
            if sgr == "(":
                position = end + 1
                continue
            if sgr.endswith("m"):
                params = sgr[1:-1]
                if not params.strip("0123456789;:"):
                    yield _AnsiToken("", params, osc)
        else:
            yield _AnsiToken("", sgr, osc)
        position = end
    if position < len(ansi_text):
        yield _AnsiToken(ansi_text[position:])


SGR_STYLE_MAP = {
    1: "bold",
    2: "dim",
    3: "italic",
    4: "underline",
    5: "blink",
    6: "blink2",
    7: "reverse",
    8: "conceal",
    9: "strike",
    21: "underline2",
    22: "not dim not bold",
    23: "not italic",
    24: "not underline not underline2",
    25: "not blink",
    26: "not blink2",
    27: "not reverse",
    28: "not conceal",
    29: "not strike",
    30: "color(0)",
    31: "color(1)",
    32: "color(2)",
    33: "color(3)",
    34: "color(4)",
    35: "color(5)",
    36: "color(6)",
    37: "color(7)",
    39: "default",
    40: "on color(0)",
    41: "on color(1)",
    42: "on color(2)",
    43: "on color(3)",
    44: "on color(4)",
    45: "on color(5)",
    46: "on color(6)",
    47: "on color(7)",
    49: "on default",
    51: "frame",
    52: "encircle",
    53: "overline",
    54: "not frame not encircle",
    55: "not overline",
    90: "color(8)",
    91: "color(9)",
    92: "color(10)",
    93: "color(11)",
    94: "color(12)",
    95: "color(13)",
    96: "color(14)",
    97: "color(15)",
    100: "on color(8)",
    101: "on color(9)",
    102: "on color(10)",
    103: "on color(11)",
    104: "on color(12)",
    105: "on color(13)",
    106: "on color(14)",
    107: "on color(15)",
}


def _next_sgr_code(iter_tokens: Iterator[str]) -> int:
    """Read the next numeric SGR parameter from a token iterator."""
    token = next(iter_tokens)
    if not token:
        return 0
    if token.isdigit():
        return min(255, int(token))
    raise ValueError


def _parse_colon_sgr(token: str) -> Style | None:
    """Parse an ITU T.416 colon-separated SGR token into a Style, if supported."""
    parts = token.split(":")
    if not all(part.isdigit() or not part for part in parts):
        return None
    head = min(255, int(parts[0]) if parts[0] else 0)
    if head in (38, 48):
        if len(parts) < 2:
            return None
        color_type = int(parts[1]) if parts[1] else 0
        color: Color | None = None
        if color_type == 5 and len(parts) >= 3 and parts[2]:
            color = Color.from_ansi(min(255, int(parts[2])))
        elif color_type == 2:
            if len(parts) >= 6:
                rgb_parts = parts[3:6]
            elif len(parts) == 5 and parts[2]:
                rgb_parts = parts[2:5]
            else:
                return None
            color = Color.from_rgb(
                min(255, int(rgb_parts[0]) if rgb_parts[0] else 0),
                min(255, int(rgb_parts[1]) if rgb_parts[1] else 0),
                min(255, int(rgb_parts[2]) if rgb_parts[2] else 0),
            )
        if color is not None:
            return (
                Style.from_color(color) if head == 38 else Style.from_color(None, color)
            )
    elif head == 4:
        sub = int(parts[1]) if len(parts) >= 2 and parts[1] else 1
        if sub == 0:
            return Style.parse("not underline not underline2")
        if sub == 2:
            return Style.parse("underline2")
        if sub in (1, 3, 4, 5):
            return Style.parse("underline")
    return None


_MAX_LINK_IDS = 256


class AnsiDecoder:
    """Translate ANSI code in to styled Text."""

    def __init__(self) -> None:
        self.style = Style.null()
        self._link_ids: dict[tuple[str, str], str] = {}

    def decode(self, terminal_text: str) -> Iterable[Text]:
        """Decode ANSI codes in an iterable of lines.

        Args:
            terminal_text: Output potentially containing ANSI escape sequences.

        Yields:
            Text: Marked up Text.
        """
        for line in re.split(r"(?<=\n)", terminal_text):
            if line.endswith("\r\n"):
                line = line[:-2]
            elif line.endswith("\n"):
                line = line[:-1]
            yield self.decode_line(line)

    def decode_line(self, line: str) -> Text:
        """Decode a line containing ansi codes.

        Args:
            line (str): A line of terminal output.

        Returns:
            Text: A Text instance marked up according to ansi codes.
        """
        from_ansi = Color.from_ansi
        from_rgb = Color.from_rgb
        _Span = Span
        _Style = Style
        text = Text()
        append = text.append
        spans = text.spans
        for plain_text, sgr, osc in _ansi_tokenize(line):
            if plain_text:
                if "\r" in plain_text:
                    text = Text()
                    append = text.append
                    spans = text.spans
                    plain_text = plain_text.rsplit("\r", 1)[-1]
                if plain_text:
                    style = self.style or None
                    if style is not None and spans:
                        prev = spans[-1]
                        if (
                            prev.end == len(text)
                            and isinstance(prev.style, _Style)
                            and prev.style == style
                            and prev.style._link_id == style._link_id
                        ):
                            append(plain_text)
                            spans[-1] = _Span(prev.start, len(text), prev.style)
                            continue
                    append(plain_text, style)
            elif osc is not None:
                if osc.startswith("8;"):
                    params, semicolon, link = osc[2:].partition(";")
                    if semicolon:
                        self.style = self.style.update_link(link or None)
                        if link and params:
                            osc_id = ""
                            for param in params.split(":"):
                                if param.startswith("id="):
                                    osc_id = param[3:]
                            if osc_id:
                                key = (osc_id, link)
                                link_ids = self._link_ids
                                mapped_id = link_ids.pop(key, None)
                                if mapped_id is None:
                                    if len(link_ids) >= _MAX_LINK_IDS:
                                        link_ids.pop(next(iter(link_ids)))
                                    mapped_id = self.style._link_id
                                else:
                                    self.style._link_id = mapped_id
                                link_ids[key] = mapped_id
            elif sgr is not None:
                # Translate semi-colon and colon separated SGR codes
                # Ignore invalid codes, because we want to be lenient
                prev_link_id = self.style._link_id if self.style._link else ""
                iter_tokens = iter(sgr.split(";"))
                for token in iter_tokens:
                    if ":" in token:
                        colon_style = _parse_colon_sgr(token)
                        if colon_style is not None:
                            self.style += colon_style
                    elif token.isdigit() or token == "":
                        code = min(255, int(token) if token else 0)
                        if code == 0:
                            # reset
                            self.style = (
                                _Style(link=self.style._link)
                                if self.style._link
                                else _Style.null()
                            )
                        elif code in SGR_STYLE_MAP:
                            # styles
                            self.style += _Style.parse(SGR_STYLE_MAP[code])
                        elif code == 38:
                            # Foreground
                            with suppress(StopIteration, ValueError):
                                color_type = _next_sgr_code(iter_tokens)
                                if color_type == 5:
                                    self.style += _Style.from_color(
                                        from_ansi(_next_sgr_code(iter_tokens))
                                    )
                                elif color_type == 2:
                                    self.style += _Style.from_color(
                                        from_rgb(
                                            _next_sgr_code(iter_tokens),
                                            _next_sgr_code(iter_tokens),
                                            _next_sgr_code(iter_tokens),
                                        )
                                    )
                        elif code == 48:
                            # Background
                            with suppress(StopIteration, ValueError):
                                color_type = _next_sgr_code(iter_tokens)
                                if color_type == 5:
                                    self.style += _Style.from_color(
                                        None,
                                        from_ansi(_next_sgr_code(iter_tokens)),
                                    )
                                elif color_type == 2:
                                    self.style += _Style.from_color(
                                        None,
                                        from_rgb(
                                            _next_sgr_code(iter_tokens),
                                            _next_sgr_code(iter_tokens),
                                            _next_sgr_code(iter_tokens),
                                        ),
                                    )
                        elif code == 58:
                            # Underline color (consume parameters without leaking)
                            with suppress(StopIteration, ValueError):
                                color_type = _next_sgr_code(iter_tokens)
                                if color_type == 5:
                                    _next_sgr_code(iter_tokens)
                                elif color_type == 2:
                                    _next_sgr_code(iter_tokens)
                                    _next_sgr_code(iter_tokens)
                                    _next_sgr_code(iter_tokens)
                if prev_link_id and self.style._link:
                    if self.style._link_id != prev_link_id:
                        self.style._link_id = prev_link_id

        return text


if sys.platform != "win32" and __name__ == "__main__":  # pragma: no cover
    import io
    import os
    import pty
    import sys

    decoder = AnsiDecoder()

    stdout = io.BytesIO()

    def read(fd: int) -> bytes:
        data = os.read(fd, 1024)
        stdout.write(data)
        return data

    pty.spawn(sys.argv[1:], read)

    from .console import Console

    console = Console(record=True)

    stdout_result = stdout.getvalue().decode("utf-8")
    print(stdout_result)

    for line in decoder.decode(stdout_result):
        console.print(line)

    console.save_html("stdout.html")
