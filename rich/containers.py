from typing import TYPE_CHECKING, Iterable, Iterator, TypeVar, overload

if TYPE_CHECKING:
    from .console import (
        Console,
        ConsoleOptions,
        JustifyMethod,
        OverflowMethod,
        RenderResult,
        RenderableType,
    )
    from .text import Span, Text

from ._unicode_data import _resolve_version as _resolve_unicode_version
from .cells import cell_len, get_character_cell_size, set_cell_size, split_graphemes
from .measure import Measurement

T = TypeVar("T")

_TEXT_TYPES: "tuple[type[Text], type[Span]] | None" = None


def _get_text_types() -> "tuple[type[Text], type[Span]]":
    global _TEXT_TYPES
    if _TEXT_TYPES is None:
        from .text import Span, Text

        _TEXT_TYPES = (Text, Span)
    return _TEXT_TYPES


def _is_control_char(character: str) -> bool:
    codepoint = ord(character)
    return codepoint < 0x20 or 0x7F <= codepoint < 0xA0


class Renderables:
    """A list subclass which renders its contents to the console."""

    def __init__(self, renderables: Iterable["RenderableType"] | None = None) -> None:
        self._renderables: list["RenderableType"] = (
            list(renderables) if renderables is not None else []
        )

    def __rich_console__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> "RenderResult":
        """Console render method to insert line-breaks."""
        yield from self._renderables

    def __rich_measure__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> "Measurement":
        dimensions = [
            Measurement.get(console, options, renderable)
            for renderable in self._renderables
        ]
        if not dimensions:
            return Measurement(1, 1)
        _min = max(dimension.minimum for dimension in dimensions)
        _max = max(dimension.maximum for dimension in dimensions)
        return Measurement(_min, _max)

    def append(self, renderable: "RenderableType") -> None:
        self._renderables.append(renderable)

    def __iter__(self) -> Iterable["RenderableType"]:
        return iter(self._renderables)


class Lines:
    """A list subclass which can render to the console."""

    def __init__(self, lines: Iterable["Text"] = ()) -> None:
        self._lines: list["Text"] = list(lines)

    def __repr__(self) -> str:
        return f"Lines({self._lines!r})"

    def __iter__(self) -> Iterator["Text"]:
        return iter(self._lines)

    @overload
    def __getitem__(self, index: int) -> "Text": ...

    @overload
    def __getitem__(self, index: slice) -> list["Text"]: ...

    def __getitem__(self, index: slice | int) -> "Text | list[Text]":
        return self._lines[index]

    def __setitem__(self, index: int, value: "Text") -> "Lines":
        self._lines[index] = value
        return self

    def __len__(self) -> int:
        return self._lines.__len__()

    def __rich_console__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> "RenderResult":
        """Console render method to insert line-breaks."""
        yield from self._lines

    def append(self, line: "Text") -> None:
        self._lines.append(line)

    def extend(self, lines: Iterable["Text"]) -> None:
        self._lines.extend(lines)

    def pop(self, index: int = -1) -> "Text":
        return self._lines.pop(index)

    def justify(
        self,
        console: "Console",
        width: int,
        justify: "JustifyMethod" = "left",
        overflow: "OverflowMethod" = "fold",
    ) -> None:
        """Justify and overflow text to a given width.

        Args:
            console (Console): Console instance.
            width (int): Number of cells available per line.
            justify (str, optional): Default justify method for text: "left", "center", "full" or "right". Defaults to "left".
            overflow (str, optional): Default overflow for text: "crop", "fold", or "ellipsis". Defaults to "fold".

        """
        self._justify_resolved(console, width, justify, overflow, None)

    def _justify_resolved(
        self,
        console: "Console",
        width: int,
        justify: "JustifyMethod" = "left",
        overflow: "OverflowMethod" = "fold",
        resolved_version: str | None = None,
    ) -> str | None:
        _Text, _Span = _get_text_types()
        if justify == "left":
            for line in self._lines:
                if type(line) is _Text:
                    resolved_version = line._truncate_resolved(
                        width, overflow, True, resolved_version
                    )
                else:
                    line.truncate(width, overflow=overflow, pad=True)
        elif justify == "center" or justify == "right":
            is_center = justify == "center"
            for line in self._lines:
                if type(line) is not _Text:
                    line.rstrip()
                    line.truncate(width, overflow=overflow)
                    if is_center:
                        line.pad_left((width - cell_len(line.plain)) // 2)
                        line.pad_right(width - cell_len(line.plain))
                    else:
                        line.pad_left(width - cell_len(line.plain))
                    continue
                plain = line.plain
                if plain and plain[-1].isspace():
                    line.rstrip()
                    plain = line.plain
                _overflow = overflow or line.overflow or "fold"
                if width <= 0:
                    if _overflow != "ignore":
                        line.plain = ""
                    continue
                if plain.isascii() and plain.isprintable():
                    length = len(plain)
                    if _overflow != "ignore" and length > width:
                        if _overflow == "ellipsis":
                            line.plain = f"{plain[: width - 1]}…"
                        else:
                            line.plain = plain[:width]
                        continue
                    excess = width - length
                    if excess > 0:
                        if is_center:
                            left = excess // 2
                            right = excess - left
                            if left:
                                padded = f"{' ' * left}{plain}{' ' * right}"
                                line._text = [padded]
                                line._length = len(padded)
                                if line._spans:
                                    line._spans[:] = [
                                        _Span(start + left, end + left, style)
                                        for start, end, style in line._spans
                                    ]
                            else:
                                line.pad_right(right)
                        else:
                            line.pad_left(excess)
                else:
                    if resolved_version is None:
                        resolved_version = _resolve_unicode_version("auto")
                    length = cell_len(plain, resolved_version)
                    if _overflow != "ignore" and length > width:
                        if _overflow == "ellipsis":
                            line.plain = (
                                set_cell_size(plain, width - 1, resolved_version) + "…"
                            )
                        else:
                            line.plain = set_cell_size(plain, width, resolved_version)
                        continue
                    excess = width - length
                    if excess > 0:
                        if is_center:
                            left = excess // 2
                            if (
                                left > 0
                                and plain
                                and "\u200d" in plain
                                and get_character_cell_size(plain[0], resolved_version)
                                == 0
                            ):
                                line.pad_left(left)
                                line.pad_right(
                                    width - cell_len(line.plain, resolved_version)
                                )
                            else:
                                right = excess - left
                                if left:
                                    padded = f"{' ' * left}{plain}{' ' * right}"
                                    line._text = [padded]
                                    line._length = len(padded)
                                    if line._spans:
                                        line._spans[:] = [
                                            _Span(start + left, end + left, style)
                                            for start, end, style in line._spans
                                        ]
                                else:
                                    line.pad_right(right)
                        else:
                            line.pad_left(excess)
        elif justify == "full":
            for line_index, line in enumerate(self._lines):
                if line_index == len(self._lines) - 1:
                    break
                line.rstrip()
                plain = line.plain
                tokens: "list[Text]" = []
                words: "list[Text] | None" = None
                words_size = 0
                if " " in plain:
                    if plain.isascii():
                        leading_len = len(plain) - len(plain.lstrip(" "))
                        if " " in plain[leading_len:]:
                            if leading_len:
                                leading, body = line.divide([leading_len])
                                tokens.append(leading)
                            else:
                                body = line
                            words = list(body.split(" "))
                            if plain.isprintable():
                                words_size = leading_len + sum(
                                    len(word.plain) for word in words
                                )
                            else:
                                if resolved_version is None:
                                    resolved_version = _resolve_unicode_version("auto")
                                words_size = leading_len + sum(
                                    cell_len(word.plain, resolved_version)
                                    for word in words
                                )
                    else:
                        if resolved_version is None:
                            resolved_version = _resolve_unicode_version("auto")
                        grapheme_spans, total_width = split_graphemes(
                            plain, resolved_version
                        )
                        leading_len = 0
                        for start, end, _ in grapheme_spans:
                            if plain[start] == " ":
                                if end - start == 1:
                                    leading_len += 1
                                    continue
                                if _is_control_char(plain[start + 1]):
                                    leading_len = start + 1
                            break
                        space_offsets = [
                            start
                            for start, end, _ in grapheme_spans[leading_len:]
                            if plain[start] == " "
                            and (end - start == 1 or _is_control_char(plain[start + 1]))
                        ]
                        if space_offsets:
                            divide_offsets: list[int] = (
                                [leading_len] if leading_len else []
                            )
                            for offset in space_offsets:
                                divide_offsets.append(offset)
                                divide_offsets.append(offset + 1)
                            parts = line.divide(divide_offsets)
                            if leading_len:
                                tokens.append(parts[0])
                                words = parts[1::2]
                            else:
                                words = parts[0::2]
                            words_size = total_width - len(space_offsets)
                if words is None:
                    tokens.append(line)
                else:
                    num_spaces = len(words) - 1
                    spaces = [1 for _ in range(num_spaces)]
                    index = 0
                    if spaces:
                        while words_size + num_spaces < width:
                            spaces[len(spaces) - index - 1] += 1
                            num_spaces += 1
                            index = (index + 1) % len(spaces)
                    for index, word in enumerate(words):
                        tokens.append(word)
                        if index < len(spaces):
                            style = word.get_style_at_offset(console, -1)
                            next_style = words[index + 1].get_style_at_offset(
                                console, 0
                            )
                            space_style = style if style == next_style else line.style
                            tokens.append(_Text(" " * spaces[index], style=space_style))
                self[line_index] = _Text(
                    justify=line.justify,
                    overflow=line.overflow,
                    no_wrap=line.no_wrap,
                    end=line.end,
                    tab_size=line.tab_size,
                ).join(tokens)
        return resolved_version
