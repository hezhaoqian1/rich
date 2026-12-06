import re
from bisect import bisect_left, bisect_right
from functools import lru_cache, reduce
from math import gcd
from operator import itemgetter
from typing import TYPE_CHECKING, Any, Callable, Iterable, NamedTuple, Pattern, Union

from ._loop import loop_last
from ._pick import pick_bool
from ._unicode_data import _resolve_version as _resolve_unicode_version
from ._wrap import divide_line
from .align import AlignMethod
from .cells import (
    cell_len,
    get_character_cell_size,
    set_cell_size,
    split_graphemes,
)
from .containers import Lines
from .control import _CONTROL_STRIP_RE, strip_control_codes
from .emoji import EmojiVariant
from .errors import StyleSyntaxError
from .jupyter import JupyterMixin
from .measure import Measurement
from .segment import Segment
from .style import Style, StyleType

if TYPE_CHECKING:  # pragma: no cover
    from .console import Console, ConsoleOptions, JustifyMethod, OverflowMethod

DEFAULT_JUSTIFY: "JustifyMethod" = "default"
DEFAULT_OVERFLOW: "OverflowMethod" = "fold"

_LAYOUT_CONTROL_CHARS = frozenset("\n\t\r\x07\x08\x0b\x0c")
_CONTROL_CHARS_RE = re.compile(r"[\n\t\r\x07\x08\x0b\x0c]+")
_PROTECTED_GRAPHEME_RE = re.compile(
    r"[\u200d\u20e3\ufe0e\ufe0f\U0001f1e6-\U0001f1ff\U0001f3fb-\U0001f3ff\U000e0020-\U000e007f]"
)


def _may_split_grapheme(plain: str, index: int, plain_len: int) -> bool:
    """Fast O(1) check whether a span boundary at ``index`` may fall mid-grapheme."""
    if index <= 0 or index >= plain_len:
        return False
    char = plain[index]
    if " " <= char <= "~":
        return plain[index - 1] == "\u200d"
    return (
        char not in _LAYOUT_CONTROL_CHARS
        and plain[index - 1] not in _LAYOUT_CONTROL_CHARS
    )


def _add_protected_interior_offsets(
    interior: set[int], chunk: str, chunk_start: int
) -> None:
    """Add interior offsets of protected multi-codepoint graphemes in ``chunk``."""
    if chunk.isascii() or _PROTECTED_GRAPHEME_RE.search(chunk) is None:
        return
    graphemes, _ = split_graphemes(chunk)
    search_protected = _PROTECTED_GRAPHEME_RE.search
    for g_start, g_end, _ in graphemes:
        if g_end - g_start > 1 and search_protected(chunk, g_start, g_end) is not None:
            interior.update(range(chunk_start + g_start + 1, chunk_start + g_end))


def _interior_grapheme_offsets(plain: str) -> set[int]:
    """Return string indices strictly inside protected multi-codepoint graphemes.

    Only graphemes containing emoji presentation, joining, keycap, skin-tone,
    Regional Indicator, or tag codepoints are protected; ordinary width-additive
    combining marks (NFD Latin, Indic, Arabic, Thai, etc.) remain split-safe.

    Layout and stripped control characters (such as newlines, tabs, and
    carriage returns) are treated as hard boundaries so multiline text is not
    merged across line breaks.
    """
    interior: set[int] = set()
    chunk_start = 0
    for match in _CONTROL_CHARS_RE.finditer(plain):
        chunk_end = match.start()
        if chunk_end > chunk_start:
            _add_protected_interior_offsets(
                interior, plain[chunk_start:chunk_end], chunk_start
            )
        chunk_start = match.end()
    if chunk_start < len(plain):
        chunk = plain[chunk_start:] if chunk_start else plain
        _add_protected_interior_offsets(interior, chunk, chunk_start)
    return interior


def _remove_mid_grapheme_spans(text: "Text", start_index: int) -> None:
    """Drop newly added spans whose start or end falls inside a protected grapheme."""
    spans = text.spans
    if len(spans) <= start_index:
        return
    plain = text.plain
    if plain.isascii() or _PROTECTED_GRAPHEME_RE.search(plain) is None:
        return
    plain_len = len(plain)
    may_split = _may_split_grapheme
    interior: set[int] | None = None
    filtered: list[Span] | None = None
    for offset in range(start_index, len(spans)):
        span = spans[offset]
        if interior is None:
            if not (
                may_split(plain, span.start, plain_len)
                or may_split(plain, span.end, plain_len)
            ):
                continue
            interior = _interior_grapheme_offsets(plain)
            if not interior:
                return
        if span.start in interior or span.end in interior:
            if filtered is None:
                filtered = spans[start_index:offset]
            continue
        if filtered is not None:
            filtered.append(span)
    if filtered is not None:
        spans[start_index:] = filtered


@lru_cache(maxsize=256)
def _compile_named_groups(
    re_highlight: Pattern[str], style_prefix: str
) -> tuple[tuple[int, str], ...]:
    return tuple(
        (group_index, f"{style_prefix}{name}")
        for name, group_index in re_highlight.groupindex.items()
    )


TextType = Union[str, "Text"]
"""A plain string or a :class:`Text` instance."""

GetStyleCallable = Callable[[str], StyleType | None]


class Span(NamedTuple):
    """A marked up region in some text."""

    start: int
    """Span start index."""
    end: int
    """Span end index."""
    style: str | Style
    """Style associated with the span."""

    def __repr__(self) -> str:
        return f"Span({self.start}, {self.end}, {self.style!r})"

    def __bool__(self) -> bool:
        return self.end > self.start

    def split(self, offset: int) -> "tuple[Span, Span | None]":
        """Split a span in to 2 from a given offset."""

        if offset < self.start:
            return self, None
        if offset >= self.end:
            return self, None

        start, end, style = self
        span1 = Span(start, min(end, offset), style)
        span2 = Span(span1.end, end, style)
        return span1, span2

    def move(self, offset: int) -> "Span":
        """Move start and end by a given offset.

        Args:
            offset (int): Number of characters to add to start and end.

        Returns:
            TextSpan: A new TextSpan with adjusted position.
        """
        start, end, style = self
        return Span(start + offset, end + offset, style)

    def right_crop(self, offset: int) -> "Span":
        """Crop the span at the given offset.

        Args:
            offset (int): A value between start and end.

        Returns:
            Span: A new (possibly smaller) span.
        """
        start, end, style = self
        if offset >= end:
            return self
        return Span(start, min(offset, end), style)

    def extend(self, cells: int) -> "Span":
        """Extend the span by the given number of cells.

        Args:
            cells (int): Additional space to add to end of span.

        Returns:
            Span: A span.
        """
        if cells:
            start, end, style = self
            return Span(start, end + cells, style)
        else:
            return self


_EVENT_KEY = itemgetter(0, 1)
_NULL_STYLE = Style.null()
_CONSOLE_TYPE: "type[Console] | None" = None


def _get_console_theme_get(
    console: "Console",
) -> Callable[[str], Style | None] | None:
    """Return ``console._theme_stack.get`` only for exact ``Console`` instances."""
    global _CONSOLE_TYPE
    console_type = _CONSOLE_TYPE
    if console_type is None:
        from .console import Console as _Console

        _CONSOLE_TYPE = console_type = _Console
    return console._theme_stack.get if type(console) is console_type else None


def _resolve_style_with_theme(
    console: "Console",
    style: StyleType,
    theme_get: Callable[[str], Style | None],
) -> Style:
    """Resolve a style matching ``Console.get_style(style, default=_NULL_STYLE)``."""
    if isinstance(style, str):
        resolved = theme_get(style)
        if resolved is None:
            try:
                resolved = Style.parse(style)
            except StyleSyntaxError:
                return _NULL_STYLE
        return resolved.copy() if resolved._link else resolved
    if isinstance(style, Style):
        return style
    return console.get_style(style, default=_NULL_STYLE)


def _resolve_joined_base_style(
    console: "Console",
    style: StyleType,
    theme_get: Callable[[str], Style | None] | None = None,
) -> Style:
    """Resolve effective base style matching ``Text("\\n").join([line]).render(console)``."""
    if theme_get is not None:
        empty_style = theme_get("")
        if empty_style is None:
            empty_style = _NULL_STYLE
        elif empty_style._link:
            empty_style = empty_style.copy()
        if not style:
            return empty_style
        line_style = _resolve_style_with_theme(console, style, theme_get)
    else:
        empty_style = console.get_style("", default=_NULL_STYLE)
        if not style:
            return empty_style
        line_style = console.get_style(style, default=_NULL_STYLE)
    if line_style._null and not empty_style._link:
        return empty_style
    if empty_style._null and not line_style._link:
        return line_style
    return empty_style + line_style


def _render_spans(
    console: "Console",
    text: str,
    raw_spans: list[Span],
    base_style: Style,
    end: str,
    *,
    is_disjoint: bool | None = None,
    theme_get: Callable[[str], Style | None] | None = None,
) -> list[Segment]:
    """Render non-empty spans over ``text`` with ``base_style``."""
    _Segment = Segment
    text_len = len(text)
    if is_disjoint is None:
        is_disjoint = True
        prev_end = 0
        for start, span_end, _ in raw_spans:
            if start < prev_end or start >= span_end or span_end > text_len:
                is_disjoint = False
                break
            prev_end = span_end

    get_style = console.get_style
    parse_style = Style.parse
    null_style = _NULL_STYLE
    segments: list[Segment] = []
    append = segments.append

    if is_disjoint:
        base_is_null = base_style._null
        base_has_link = bool(base_style._link)
        combined_cache: dict[Style, Style] | None = None
        cursor = 0
        for start, span_end, style in raw_spans:
            if start > cursor:
                append(_Segment(text[cursor:start], base_style))
            if theme_get is not None:
                if isinstance(style, str):
                    resolved_style = theme_get(style)
                    if resolved_style is None:
                        try:
                            resolved_style = parse_style(style)
                        except StyleSyntaxError:
                            resolved_style = null_style
                    span_style = (
                        resolved_style.copy()
                        if resolved_style._link
                        else resolved_style
                    )
                elif isinstance(style, Style):
                    span_style = style
                else:
                    span_style = get_style(style, default=null_style)
            else:
                span_style = get_style(style, default=null_style)
            if span_style._null:
                seg_style = base_style
            elif base_is_null and not span_style._link:
                seg_style = span_style
            elif base_has_link or span_style._link:
                seg_style = base_style + span_style
                if base_has_link and not span_style._link:
                    seg_style._link_id = base_style._link_id
            else:
                if combined_cache is None:
                    combined_cache = {}
                cached_style = combined_cache.get(span_style)
                if cached_style is None:
                    cached_style = base_style + span_style
                    combined_cache[span_style] = cached_style
                seg_style = cached_style
            append(_Segment(text[start:span_end], seg_style))
            cursor = span_end
        if cursor < text_len:
            append(_Segment(text[cursor:], base_style))
        if end:
            append(_Segment(end))
        return segments

    style_map: list[Style] = [base_style]
    has_link = bool(base_style._link)
    style_map_append = style_map.append
    if theme_get is not None:
        for span in raw_spans:
            span_raw_style = span.style
            if isinstance(span_raw_style, str):
                resolved_style = theme_get(span_raw_style)
                if resolved_style is None:
                    try:
                        resolved_style = parse_style(span_raw_style)
                    except StyleSyntaxError:
                        resolved_style = null_style
                if resolved_style._link:
                    has_link = True
                    style_map_append(resolved_style.copy())
                else:
                    style_map_append(resolved_style)
            elif isinstance(span_raw_style, Style):
                if span_raw_style._link:
                    has_link = True
                style_map_append(span_raw_style)
            else:
                resolved_style = get_style(span_raw_style, default=null_style)
                if resolved_style._link:
                    has_link = True
                style_map_append(resolved_style)
    else:
        for span in raw_spans:
            resolved_style = get_style(span.style, default=null_style)
            if resolved_style._link:
                has_link = True
            style_map_append(resolved_style)

    spans: list[tuple[int, bool, int]] = [(0, False, 0)]
    append_event = spans.append
    for index, (start, span_end, _) in enumerate(raw_spans, 1):
        append_event((start, False, index))
        append_event((span_end, True, index))
    append_event((text_len, True, 0))
    spans.sort(key=_EVENT_KEY)

    stack: list[int] = []
    stack_append = stack.append
    stack_pop = stack.remove

    combine = Style.combine
    get_current_style: Callable[[], Style]

    if has_link:
        id_style_cache: dict[tuple[int, ...], Style] = {}
        id_style_cache_get = id_style_cache.get
        span_link_ids: dict[int, str] = {}
        if base_style._link:
            span_link_ids[0] = base_style._link_id

        def _apply_winning_link_id(
            sorted_ids: tuple[int, ...], combined: Style
        ) -> Style:
            if combined._link:
                for sid in reversed(sorted_ids):
                    if style_map[sid]._link:
                        link_id = span_link_ids.get(sid)
                        if link_id is None:
                            span_link_ids[sid] = combined._link_id
                        else:
                            combined._link_id = link_id
                        break
            return combined

        def _get_linked_style() -> Style:
            """Construct current style from stack, preserving per-span link identity."""
            stack_len = len(stack)
            if stack_len == 1:
                return style_map[stack[0]]
            if stack_len == 2:
                s0, s1 = stack
                if s0 < s1:
                    key: tuple[int, ...] = (s0, s1)
                    sa, sb = style_map[s0], style_map[s1]
                else:
                    key = (s1, s0)
                    sa, sb = style_map[s1], style_map[s0]
                cached_style = id_style_cache_get(key)
                if cached_style is not None:
                    return cached_style
                if sb._null and not sa._link:
                    current_style = sa
                elif sa._null and not sb._link:
                    current_style = sb
                else:
                    current_style = _apply_winning_link_id(key, sa + sb)
                id_style_cache[key] = current_style
                return current_style
            key = tuple(sorted(stack))
            cached_style = id_style_cache_get(key)
            if cached_style is not None:
                return cached_style
            current_style = _apply_winning_link_id(
                key, combine(style_map[sid] for sid in key)
            )
            id_style_cache[key] = current_style
            return current_style

        get_current_style = _get_linked_style
    else:
        style_cache: dict[tuple[Style, ...], Style] = {}
        style_cache_get = style_cache.get

        def _get_plain_style() -> Style:
            """Construct current style from stack."""
            stack_len = len(stack)
            if stack_len == 1:
                return style_map[stack[0]]
            if stack_len == 2:
                s0, s1 = stack
                if s0 < s1:
                    sa, sb = style_map[s0], style_map[s1]
                else:
                    sa, sb = style_map[s1], style_map[s0]
                if sb._null:
                    return sa
                if sa._null:
                    return sb
                pair: tuple[Style, ...] = (sa, sb)
                cached_style = style_cache_get(pair)
                if cached_style is not None:
                    return cached_style
                current_style = sa + sb
                style_cache[pair] = current_style
                return current_style
            styles = tuple(style_map[_style_id] for _style_id in sorted(stack))
            cached_style = style_cache_get(styles)
            if cached_style is not None:
                return cached_style
            current_style = combine(styles)
            style_cache[styles] = current_style
            return current_style

        get_current_style = _get_plain_style

    events = iter(spans)
    offset, leaving, style_id = next(events)
    for next_offset, next_leaving, next_style_id in events:
        if leaving:
            stack_pop(style_id)
        else:
            stack_append(style_id)
        if next_offset > offset:
            append(_Segment(text[offset:next_offset], get_current_style()))
        offset = next_offset
        leaving = next_leaving
        style_id = next_style_id
    if end:
        append(_Segment(end))
    return segments


def _make_divided_lines(
    text: str,
    chunks: list[str],
    style: StyleType,
    justify: "JustifyMethod | None",
    overflow: "OverflowMethod | None",
    *,
    _text_is_clean: bool = False,
) -> Lines:
    """Create ``Lines`` of ``Text`` chunks without per-chunk control-code scans."""
    if _text_is_clean or (
        type(text) is str
        and (
            (text.isascii() and text.isprintable())
            or _CONTROL_STRIP_RE.search(text) is None
        )
    ):
        _new_text = Text.__new__
        _Text = Text
        lines_list: list[Text] = []
        append = lines_list.append
        for chunk in chunks:
            line = _new_text(_Text)
            line._text = [chunk]
            line.style = style
            line.justify = justify
            line.overflow = overflow
            line.no_wrap = None
            line.end = "\n"
            line.tab_size = None
            line._spans = []
            line._length = len(chunk)
            append(line)
        result = Lines.__new__(Lines)
        result._lines = lines_list
        return result
    return Lines(
        Text(
            chunk,
            style=style,
            justify=justify,
            overflow=overflow,
        )
        for chunk in chunks
    )


class Text(JupyterMixin):
    """Text with color / style.

    Args:
        text (str, optional): Default unstyled text. Defaults to "".
        style (str | Style, optional): Base style for text. Defaults to "".
        justify (str, optional): Justify method: "left", "center", "full", "right". Defaults to None.
        overflow (str, optional): Overflow method: "crop", "fold", "ellipsis". Defaults to None.
        no_wrap (bool, optional): Disable text wrapping, or None for default. Defaults to None.
        end (str, optional): Character to end text with. Defaults to "\\\\n".
        tab_size (int): Number of spaces per tab, or ``None`` to use ``console.tab_size``. Defaults to None.
        spans (list[Span], optional). A list of predefined style spans. Defaults to None.
    """

    __slots__ = [
        "_text",
        "style",
        "justify",
        "overflow",
        "no_wrap",
        "end",
        "tab_size",
        "_spans",
        "_length",
    ]

    def __init__(
        self,
        text: str = "",
        style: str | Style = "",
        *,
        justify: "JustifyMethod | None" = None,
        overflow: "OverflowMethod | None" = None,
        no_wrap: bool | None = None,
        end: str = "\n",
        tab_size: int | None = None,
        spans: list[Span] | None = None,
    ) -> None:
        sanitized_text = strip_control_codes(text)
        self._text = [sanitized_text]
        self.style = style
        self.justify: "JustifyMethod | None" = justify
        self.overflow: "OverflowMethod | None" = overflow
        self.no_wrap = no_wrap
        self.end = end
        self.tab_size = tab_size
        self._spans: list[Span] = spans or []
        self._length: int = len(sanitized_text)

    def __len__(self) -> int:
        return self._length

    def __bool__(self) -> bool:
        return bool(self._length)

    def __str__(self) -> str:
        return self.plain

    def __repr__(self) -> str:
        return f"<text {self.plain!r} {self._spans!r} {self.style!r}>"

    def __add__(self, other: Any) -> "Text":
        if isinstance(other, (str, Text)):
            result = self.copy()
            result.append(other)
            return result
        return NotImplemented

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Text):
            return NotImplemented
        return self.plain == other.plain and self._spans == other._spans

    def __contains__(self, other: object) -> bool:
        if isinstance(other, str):
            return other in self.plain
        elif isinstance(other, Text):
            return other.plain in self.plain
        return False

    def __getitem__(self, slice: int | slice) -> "Text":
        def get_text_at(offset: int) -> "Text":
            _Span = Span
            text = Text(
                self.plain[offset],
                spans=[
                    _Span(0, 1, style)
                    for start, end, style in self._spans
                    if end > offset >= start
                ],
                end="",
            )
            return text

        if isinstance(slice, int):
            return get_text_at(slice)
        else:
            start, stop, step = slice.indices(len(self.plain))
            if step == 1:
                lines = self.divide([start, stop])
                return lines[1]
            else:
                # This would be a bit of work to implement efficiently
                # For now, its not required
                raise TypeError("slices with step!=1 are not supported")

    @property
    def cell_len(self) -> int:
        """Get the number of cells required to render this text."""
        return cell_len(self.plain)

    @property
    def markup(self) -> str:
        """Get console markup to render this Text.

        Returns:
            str: A string potentially creating markup tags.
        """
        from .markup import escape

        output: list[str] = []

        plain = self.plain
        markup_spans = [
            (0, False, self.style),
            *((span.start, False, span.style) for span in self._spans),
            *((span.end, True, span.style) for span in self._spans),
            (len(plain), True, self.style),
        ]
        markup_spans.sort(key=itemgetter(0, 1))
        position = 0
        append = output.append
        for offset, closing, style in markup_spans:
            if offset > position:
                append(escape(plain[position:offset]))
                position = offset
            if style:
                append(f"[/{style}]" if closing else f"[{style}]")
        markup = "".join(output)
        return markup

    @classmethod
    def from_markup(
        cls,
        text: str,
        *,
        style: str | Style = "",
        emoji: bool = True,
        emoji_variant: EmojiVariant | None = None,
        justify: "JustifyMethod | None" = None,
        overflow: "OverflowMethod | None" = None,
        end: str = "\n",
    ) -> "Text":
        """Create Text instance from markup.

        Args:
            text (str): A string containing console markup.
            style (str | Style, optional): Base style for text. Defaults to "".
            emoji (bool, optional): Also render emoji code. Defaults to True.
            emoji_variant (str, optional): Optional emoji variant, either "text" or "emoji". Defaults to None.
            justify (str, optional): Justify method: "left", "center", "full", "right". Defaults to None.
            overflow (str, optional): Overflow method: "crop", "fold", "ellipsis". Defaults to None.
            end (str, optional): Character to end text with. Defaults to "\\\\n".

        Returns:
            Text: A Text instance with markup rendered.
        """
        from .markup import render

        rendered_text = render(text, style, emoji=emoji, emoji_variant=emoji_variant)
        rendered_text.justify = justify
        rendered_text.overflow = overflow
        rendered_text.end = end
        return rendered_text

    @classmethod
    def from_ansi(
        cls,
        text: str,
        *,
        style: str | Style = "",
        justify: "JustifyMethod | None" = None,
        overflow: "OverflowMethod | None" = None,
        no_wrap: bool | None = None,
        end: str = "\n",
        tab_size: int | None = 8,
    ) -> "Text":
        """Create a Text object from a string containing ANSI escape codes.

        Args:
            text (str): A string containing escape codes.
            style (str | Style, optional): Base style for text. Defaults to "".
            justify (str, optional): Justify method: "left", "center", "full", "right". Defaults to None.
            overflow (str, optional): Overflow method: "crop", "fold", "ellipsis". Defaults to None.
            no_wrap (bool, optional): Disable text wrapping, or None for default. Defaults to None.
            end (str, optional): Character to end text with. Defaults to "\\\\n".
            tab_size (int): Number of spaces per tab, or ``None`` to use ``console.tab_size``. Defaults to None.
        """
        from .ansi import AnsiDecoder

        joiner = Text(
            "\n",
            justify=justify,
            overflow=overflow,
            no_wrap=no_wrap,
            end=end,
            tab_size=tab_size,
            style=style,
        )
        decoder = AnsiDecoder()
        result = joiner.join(line for line in decoder.decode(text))
        return result

    @classmethod
    def styled(
        cls,
        text: str,
        style: StyleType = "",
        *,
        justify: "JustifyMethod | None" = None,
        overflow: "OverflowMethod | None" = None,
    ) -> "Text":
        """Construct a Text instance with a pre-applied styled. A style applied in this way won't be used
        to pad the text when it is justified.

        Args:
            text (str): A string containing console markup.
            style (str | Style): Style to apply to the text. Defaults to "".
            justify (str, optional): Justify method: "left", "center", "full", "right". Defaults to None.
            overflow (str, optional): Overflow method: "crop", "fold", "ellipsis". Defaults to None.

        Returns:
            Text: A text instance with a style applied to the entire string.
        """
        styled_text = cls(text, justify=justify, overflow=overflow)
        styled_text.stylize(style)
        return styled_text

    @classmethod
    def assemble(
        cls,
        *parts: "str | Text | tuple[str, StyleType]",
        style: str | Style = "",
        justify: "JustifyMethod | None" = None,
        overflow: "OverflowMethod | None" = None,
        no_wrap: bool | None = None,
        end: str = "\n",
        tab_size: int = 8,
        meta: dict[str, Any] | None = None,
    ) -> "Text":
        """Construct a text instance by combining a sequence of strings with optional styles.
        The positional arguments should be either strings, or a tuple of string + style.

        Args:
            style (str | Style, optional): Base style for text. Defaults to "".
            justify (str, optional): Justify method: "left", "center", "full", "right". Defaults to None.
            overflow (str, optional): Overflow method: "crop", "fold", "ellipsis". Defaults to None.
            no_wrap (bool, optional): Disable text wrapping, or None for default. Defaults to None.
            end (str, optional): Character to end text with. Defaults to "\\\\n".
            tab_size (int): Number of spaces per tab, or ``None`` to use ``console.tab_size``. Defaults to None.
            meta (dict[str, Any], optional). Meta data to apply to text, or None for no meta data. Default to None

        Returns:
            Text: A new text instance.
        """
        text = cls(
            style=style,
            justify=justify,
            overflow=overflow,
            no_wrap=no_wrap,
            end=end,
            tab_size=tab_size,
        )
        append = text.append
        _Text = Text
        for part in parts:
            if isinstance(part, (_Text, str)):
                append(part)
            else:
                append(*part)
        if meta:
            text.apply_meta(meta)
        return text

    @property
    def plain(self) -> str:
        """Get the text as a single string."""
        if len(self._text) != 1:
            self._text[:] = ["".join(self._text)]
        return self._text[0]

    @plain.setter
    def plain(self, new_text: str) -> None:
        """Set the text to a new value."""
        if new_text != self.plain:
            sanitized_text = strip_control_codes(new_text)
            self._text[:] = [sanitized_text]
            old_length = self._length
            self._length = len(sanitized_text)
            if old_length > self._length:
                self._trim_spans()

    @property
    def spans(self) -> list[Span]:
        """Get a reference to the internal list of spans."""
        return self._spans

    @spans.setter
    def spans(self, spans: list[Span]) -> None:
        """Set spans."""
        self._spans = spans[:]

    def blank_copy(self, plain: str = "") -> "Text":
        """Return a new Text instance with copied metadata (but not the string or spans)."""
        copy_self = Text(
            plain,
            style=self.style,
            justify=self.justify,
            overflow=self.overflow,
            no_wrap=self.no_wrap,
            end=self.end,
            tab_size=self.tab_size,
        )
        return copy_self

    def copy(self) -> "Text":
        """Return a copy of this instance."""
        copy_self = Text(
            self.plain,
            style=self.style,
            justify=self.justify,
            overflow=self.overflow,
            no_wrap=self.no_wrap,
            end=self.end,
            tab_size=self.tab_size,
        )
        copy_self._spans[:] = self._spans
        return copy_self

    def stylize(
        self,
        style: str | Style,
        start: int = 0,
        end: int | None = None,
    ) -> None:
        """Apply a style to the text, or a portion of the text.

        Args:
            style (str | Style): Style instance or style definition to apply.
            start (int): Start offset (negative indexing is supported). Defaults to 0.
            end (int | None, optional): End offset (negative indexing is supported), or None for end of text. Defaults to None.
        """
        if style:
            length = len(self)
            if start < 0:
                start = length + start
            if end is None:
                end = length
            if end < 0:
                end = length + end
            if start >= length or end <= start:
                # Span not in text or not valid
                return
            self._spans.append(Span(start, min(length, end), style))

    def stylize_before(
        self,
        style: str | Style,
        start: int = 0,
        end: int | None = None,
    ) -> None:
        """Apply a style to the text, or a portion of the text. Styles will be applied before other styles already present.

        Args:
            style (str | Style): Style instance or style definition to apply.
            start (int): Start offset (negative indexing is supported). Defaults to 0.
            end (int | None, optional): End offset (negative indexing is supported), or None for end of text. Defaults to None.
        """
        if style:
            length = len(self)
            if start < 0:
                start = length + start
            if end is None:
                end = length
            if end < 0:
                end = length + end
            if start >= length or end <= start:
                # Span not in text or not valid
                return
            self._spans.insert(0, Span(start, min(length, end), style))

    def apply_meta(
        self, meta: dict[str, Any], start: int = 0, end: int | None = None
    ) -> None:
        """Apply metadata to the text, or a portion of the text.

        Args:
            meta (dict[str, Any]): A dict of meta information.
            start (int): Start offset (negative indexing is supported). Defaults to 0.
            end (int | None, optional): End offset (negative indexing is supported), or None for end of text. Defaults to None.

        """
        style = Style.from_meta(meta)
        self.stylize(style, start=start, end=end)

    def on(self, meta: dict[str, Any] | None = None, **handlers: Any) -> "Text":
        """Apply event handlers (used by Textual project).

        Example:
            >>> from rich.text import Text
            >>> text = Text("hello world")
            >>> text.on(click="view.toggle('world')")

        Args:
            meta (dict[str, Any]): Mapping of meta information.
            **handlers: Keyword args are prefixed with "@" to defined handlers.

        Returns:
            Text: Self is returned to method may be chained.
        """
        meta = {} if meta is None else meta
        meta.update({f"@{key}": value for key, value in handlers.items()})
        self.stylize(Style.from_meta(meta))
        return self

    def remove_suffix(self, suffix: str) -> None:
        """Remove a suffix if it exists.

        Args:
            suffix (str): Suffix to remove.
        """
        if self.plain.endswith(suffix):
            self.right_crop(len(suffix))

    def get_style_at_offset(self, console: "Console", offset: int) -> Style:
        """Get the style of a character at give offset.

        Args:
            console (~Console): Console where text will be rendered.
            offset (int): Offset in to text (negative indexing supported)

        Returns:
            Style: A Style instance.
        """
        # TODO: This is a little inefficient, it is only used by full justify
        if offset < 0:
            offset = len(self) + offset
        get_style = console.get_style
        style = get_style(self.style).copy()
        for start, end, span_style in self._spans:
            if end > offset >= start:
                style += get_style(span_style, default="")
        return style

    def extend_style(self, spaces: int) -> None:
        """Extend the Text given number of spaces where the spaces have the same style as the last character.

        Args:
            spaces (int): Number of spaces to add to the Text.
        """
        if spaces <= 0:
            return
        spans = self.spans
        new_spaces = " " * spaces
        if spans:
            end_offset = len(self)
            self._spans[:] = [
                span.extend(spaces) if span.end >= end_offset else span
                for span in spans
            ]
            self._text.append(new_spaces)
            self._length += spaces
        else:
            self.plain += new_spaces

    def highlight_regex(
        self,
        re_highlight: Pattern[str] | str,
        style: GetStyleCallable | StyleType | None = None,
        *,
        style_prefix: str = "",
    ) -> int:
        """Highlight text with a regular expression, where group names are
        translated to styles.

        Args:
            re_highlight (re.Pattern | str): A regular expression object or string.
            style (GetStyleCallable | StyleType): Optional style to apply to whole match, or a callable
                which accepts the matched text and returns a style. Defaults to None.
            style_prefix (str, optional): Optional prefix to add to style group names.

        Returns:
            int: Number of regex matches
        """
        count = 0
        append_span = self._spans.append
        _Span = Span
        plain = self.plain
        if isinstance(re_highlight, str):
            re_highlight = re.compile(re_highlight)
        named_groups: tuple[tuple[int, str], ...] | None
        if type(re_highlight) is re.Pattern:
            named_groups = (
                _compile_named_groups(re_highlight, style_prefix)
                if re_highlight.groupindex
                else ()
            )
        else:
            named_groups = None

        if plain.isascii() or _PROTECTED_GRAPHEME_RE.search(plain) is None:
            for match in re_highlight.finditer(plain):
                get_span = match.span
                if style:
                    start, end = get_span()
                    match_style = style(plain[start:end]) if callable(style) else style
                    if match_style is not None and end > start:
                        append_span(_Span(start, end, match_style))

                count += 1
                if named_groups:
                    for group_index, group_style in named_groups:
                        start, end = get_span(group_index)
                        if start != -1 and end > start:
                            append_span(_Span(start, end, group_style))
                elif named_groups is None:
                    for name in match.groupdict().keys():
                        start, end = get_span(name)
                        if start != -1 and end > start:
                            append_span(_Span(start, end, f"{style_prefix}{name}"))
            return count

        plain_len = len(plain)
        may_split = _may_split_grapheme
        interior: set[int] | None = None

        def _splits_protected(start: int, end: int) -> bool:
            nonlocal interior
            if interior is None:
                if not (
                    may_split(plain, start, plain_len)
                    or may_split(plain, end, plain_len)
                ):
                    return False
                interior = _interior_grapheme_offsets(plain)
            return bool(interior) and (start in interior or end in interior)

        for match in re_highlight.finditer(plain):
            get_span = match.span
            attempted = False
            kept = False
            if style:
                attempted = True
                start, end = get_span()
                if not _splits_protected(start, end):
                    kept = True
                    match_style = style(plain[start:end]) if callable(style) else style
                    if match_style is not None and end > start:
                        append_span(_Span(start, end, match_style))

            if named_groups:
                for group_index, group_style in named_groups:
                    start, end = get_span(group_index)
                    if start != -1 and end > start:
                        attempted = True
                        if not _splits_protected(start, end):
                            kept = True
                            append_span(_Span(start, end, group_style))
            elif named_groups is None:
                for name in match.groupdict().keys():
                    start, end = get_span(name)
                    if start != -1 and end > start:
                        attempted = True
                        if not _splits_protected(start, end):
                            kept = True
                            append_span(_Span(start, end, f"{style_prefix}{name}"))

            if kept or (not attempted and not _splits_protected(*get_span())):
                count += 1
        return count

    def highlight_words(
        self,
        words: Iterable[str],
        style: str | Style,
        *,
        case_sensitive: bool = True,
    ) -> int:
        """Highlight words with a style.

        Args:
            words (Iterable[str]): Words to highlight.
            style (str | Style): Style to apply.
            case_sensitive (bool, optional): Enable case sensitive matching. Defaults to True.

        Returns:
            int: Number of words highlighted.
        """
        re_words = "|".join(re.escape(word) for word in words)
        add_span = self._spans.append
        count = 0
        _Span = Span
        plain = self.plain
        flags = 0 if case_sensitive else re.IGNORECASE
        if plain.isascii() or _PROTECTED_GRAPHEME_RE.search(plain) is None:
            for match in re.finditer(re_words, plain, flags=flags):
                start, end = match.span(0)
                add_span(_Span(start, end, style))
                count += 1
            return count

        plain_len = len(plain)
        may_split = _may_split_grapheme
        interior: set[int] | None = None
        for match in re.finditer(re_words, plain, flags=flags):
            start, end = match.span(0)
            if interior is None:
                if may_split(plain, start, plain_len) or may_split(
                    plain, end, plain_len
                ):
                    interior = _interior_grapheme_offsets(plain)
            if interior and (start in interior or end in interior):
                continue
            add_span(_Span(start, end, style))
            count += 1
        return count

    def rstrip(self) -> None:
        """Strip whitespace from end of text."""
        self.plain = self.plain.rstrip()

    def rstrip_end(self, size: int) -> None:
        """Remove whitespace beyond a certain width at the end of the text.

        Args:
            size (int): The desired size of the text.
        """
        text_length = len(self)
        if text_length > size:
            plain = self.plain
            if plain and plain[-1].isspace():
                whitespace_count = len(plain) - len(plain.rstrip())
                self.right_crop(min(whitespace_count, text_length - size))

    def set_length(self, new_length: int) -> None:
        """Set new length of the text, clipping or padding is required."""
        length = len(self)
        if length != new_length:
            if length < new_length:
                self.pad_right(new_length - length)
            else:
                self.right_crop(length - new_length)

    def _render_single_line(
        self,
        console: "Console",
        max_width: int,
        *,
        justify: "JustifyMethod",
        overflow: "OverflowMethod",
        no_wrap: bool,
        theme_get: Callable[[str], Style | None] | None = None,
    ) -> tuple[list[Segment], bool] | None:
        plain = self.plain
        if "\n" in plain or "\t" in plain:
            return None
        raw_spans = self._spans
        plain_len = len(plain)
        is_disjoint = True
        if raw_spans:
            prev_end = 0
            for start, span_end, _ in raw_spans:
                if start < 0 or start >= span_end or span_end > plain_len:
                    return None
                if start < prev_end:
                    is_disjoint = False
                prev_end = span_end
        width = max_width
        can_fast = False
        out = plain
        out_spans = raw_spans
        out_is_ascii_printable = False
        if overflow == "ignore":
            can_fast = True
        elif (justify == "default" or justify == "full") and plain_len * 2 <= width:
            can_fast = True
        else:
            if plain.isascii() and plain.isprintable():
                plain_width = plain_len
                resolved_version = ""
                out_is_ascii_printable = True
            else:
                resolved_version = _resolve_unicode_version("auto")
                plain_width = cell_len(plain, resolved_version)
            if plain_width <= width and (
                no_wrap or plain_len <= width or not plain[-1].isspace()
            ):
                if justify == "default" or justify == "full":
                    can_fast = True
                elif justify == "left":
                    if plain_width < width:
                        out = plain + " " * (width - plain_width)
                    can_fast = True
                elif justify == "right" or justify == "center":
                    stripped = plain.rstrip()
                    if not raw_spans or len(stripped) == plain_len:
                        if not (
                            resolved_version
                            and stripped
                            and "\u200d" in stripped
                            and get_character_cell_size(stripped[0], resolved_version)
                            == 0
                        ):
                            stripped_width = (
                                plain_width
                                if len(stripped) == plain_len
                                else (
                                    len(stripped)
                                    if not resolved_version
                                    else cell_len(stripped, resolved_version)
                                )
                            )
                            if justify == "right":
                                left = width - stripped_width
                                out = " " * left + stripped if left else stripped
                            else:
                                excess = width - stripped_width
                                left = excess // 2
                                out = (
                                    " " * left + stripped + " " * (excess - left)
                                    if excess
                                    else stripped
                                )
                            if raw_spans and left:
                                _Span = Span
                                out_spans = [
                                    _Span(s + left, e + left, st)
                                    for s, e, st in raw_spans
                                ]
                            can_fast = True
                else:
                    can_fast = True

        if not can_fast:
            return None

        crop_safe = (
            overflow != "ignore"
            and (self.end == "\n" or self.end == "")
            and (out_is_ascii_printable or len(out) * 2 <= width or not out_spans)
        )
        if not out_spans:
            segments: list[Segment] = []
            if not self.style:
                segments.append(Segment(out))
            elif out:
                segments.append(
                    Segment(
                        out,
                        _resolve_joined_base_style(console, self.style, theme_get),
                    )
                )
            if self.end:
                segments.append(Segment(self.end))
            return segments, crop_safe
        return (
            _render_spans(
                console,
                out,
                out_spans,
                _resolve_joined_base_style(console, self.style, theme_get),
                self.end,
                is_disjoint=is_disjoint,
                theme_get=theme_get,
            ),
            crop_safe,
        )

    def _render_wrapped_console(
        self,
        console: "Console",
        options: "ConsoleOptions",
        *,
        justify: "JustifyMethod",
        overflow: "OverflowMethod",
        no_wrap: bool,
    ) -> Iterable[Segment]:
        tab_size: int = console.tab_size if self.tab_size is None else self.tab_size
        is_exact_text = type(self) is Text
        if is_exact_text:
            lines, _ = self._wrap_resolved(
                console,
                options.max_width,
                justify=justify,
                overflow=overflow,
                tab_size=tab_size,
                no_wrap=no_wrap,
            )
        else:
            lines = self.wrap(
                console,
                options.max_width,
                justify=justify,
                overflow=overflow,
                tab_size=tab_size,
                no_wrap=no_wrap,
            )
        if is_exact_text:
            if len(lines) == 1:
                line = lines[0]
                line_spans = line._spans
                theme_get = _get_console_theme_get(console)
                if not line_spans:
                    segments: list[Segment] = []
                    if not line.style:
                        segments.append(Segment(line.plain))
                    elif line.plain:
                        segments.append(
                            Segment(
                                line.plain,
                                _resolve_joined_base_style(
                                    console, line.style, theme_get
                                ),
                            )
                        )
                    if self.end:
                        segments.append(Segment(self.end))
                    return iter(segments)
                return iter(
                    _render_spans(
                        console,
                        line.plain,
                        line_spans,
                        _resolve_joined_base_style(console, line.style, theme_get),
                        self.end,
                        theme_get=theme_get,
                    )
                )
            if not self._spans and not self.style and justify != "full":
                joined = "\n".join(line.plain for line in lines._lines)
                return iter(
                    (Segment(joined), Segment(self.end))
                    if self.end
                    else (Segment(joined),)
                )
        all_lines = Text("\n").join(lines)
        return all_lines.render(console, end=self.end)

    def _render_lines_fast(
        self,
        console: "Console",
        options: "ConsoleOptions",
        *,
        style: Style | None = None,
        pad: bool = True,
        new_lines: bool = False,
        resolved_version: str | None = None,
    ) -> list[list[Segment]] | None:
        """Render lines of Segments directly without join/apply_style/split_and_crop_lines."""
        width = options.max_width
        if width < 1:
            return []
        if self.end != "\n" or (style is not None and style._link):
            return None
        justify = self.justify or options.justify or DEFAULT_JUSTIFY
        overflow = self.overflow or options.overflow or DEFAULT_OVERFLOW
        if overflow == "ignore":
            return None
        no_wrap = pick_bool(self.no_wrap, options.no_wrap, False)
        tab_size = console.tab_size if self.tab_size is None else self.tab_size
        wrapped_lines, resolved_version = self._wrap_resolved(
            console,
            width,
            justify=justify,
            overflow=overflow,
            tab_size=tab_size,
            no_wrap=no_wrap,
            resolved_version=resolved_version,
        )
        raw_lines = wrapped_lines._lines
        line_count = len(raw_lines)
        outer_style = style if style else None
        has_any_spans = any(line.style or line._spans for line in raw_lines)

        theme_get: Callable[[str], Style | None] | None = None
        default_line_style: StyleType = self.style
        default_effective_base: Style = _NULL_STYLE
        if has_any_spans:
            theme_get = _get_console_theme_get(console)
            default_joined_base = _resolve_joined_base_style(
                console, default_line_style, theme_get
            )
            if default_joined_base._link:
                return None
            default_effective_base = (
                outer_style + default_joined_base
                if outer_style is not None
                else default_joined_base
            )

        _Segment = Segment
        _cell_len = cell_len
        new_line_seg = _Segment("\n") if new_lines else None
        exact_justified = justify == "left" or justify == "center"
        is_right_justify = justify == "right"
        result: list[list[Segment]] = []
        append_line = result.append

        for line in raw_lines:
            line_plain = line.plain
            line_spans = line._spans
            if not line_spans:
                if not has_any_spans:
                    line_segs = (
                        [_Segment(line_plain, outer_style)]
                        if (line_plain or line_count == 1)
                        else []
                    )
                else:
                    if (
                        line.style is default_line_style
                        or line.style == default_line_style
                    ):
                        effective_base = default_effective_base
                    else:
                        line_joined_base = _resolve_joined_base_style(
                            console, line.style, theme_get
                        )
                        if line_joined_base._link:
                            return None
                        effective_base = (
                            outer_style + line_joined_base
                            if outer_style is not None
                            else line_joined_base
                        )
                    line_segs = (
                        [_Segment(line_plain, effective_base)] if line_plain else []
                    )
                if pad and not exact_justified:
                    if not (is_right_justify and "\u200d" not in line_plain):
                        if line_plain.isascii() and line_plain.isprintable():
                            line_width = len(line_plain)
                        else:
                            if resolved_version is None:
                                resolved_version = _resolve_unicode_version("auto")
                            line_width = _cell_len(line_plain, resolved_version)
                        if line_width < width:
                            line_segs.append(
                                _Segment(" " * (width - line_width), style)
                            )
            else:
                if no_wrap and any(
                    s < 0 or e > len(line_plain) for s, e, _ in line_spans
                ):
                    return None
                if line.style is default_line_style or line.style == default_line_style:
                    effective_base = default_effective_base
                else:
                    line_joined_base = _resolve_joined_base_style(
                        console, line.style, theme_get
                    )
                    if line_joined_base._link:
                        return None
                    effective_base = (
                        outer_style + line_joined_base
                        if outer_style is not None
                        else line_joined_base
                    )
                line_segs = _render_spans(
                    console,
                    line_plain,
                    line_spans,
                    effective_base,
                    "",
                    theme_get=theme_get,
                )
                if (outer_style is not None or line_count > 1) and any(
                    seg.style is not None and seg.style._link for seg in line_segs
                ):
                    return None
                if len(line_segs) > 1 and "\u200d" in line_plain:
                    if resolved_version is None:
                        resolved_version = _resolve_unicode_version("auto")
                    line_width = _Segment._get_line_length_resolved(
                        line_segs, resolved_version
                    )
                    if line_width > width:
                        line_segs, resolved_version = _Segment._crop_line(
                            line_segs, width, resolved_version
                        )
                    elif line_width < width and pad:
                        line_segs.append(_Segment(" " * (width - line_width), style))
                elif pad and not exact_justified:
                    if not (is_right_justify and "\u200d" not in line_plain):
                        if line_plain.isascii() and line_plain.isprintable():
                            line_width = len(line_plain)
                        else:
                            if resolved_version is None:
                                resolved_version = _resolve_unicode_version("auto")
                            line_width = _cell_len(line_plain, resolved_version)
                        if line_width < width:
                            line_segs.append(
                                _Segment(" " * (width - line_width), style)
                            )

            if new_line_seg is not None:
                line_segs.append(new_line_seg)
            append_line(line_segs)

        return result

    def __rich_console__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> Iterable[Segment]:
        justify = self.justify or options.justify or DEFAULT_JUSTIFY
        overflow = self.overflow or options.overflow or DEFAULT_OVERFLOW
        no_wrap = pick_bool(self.no_wrap, options.no_wrap, False)
        if type(self) is Text and options.max_width > 0:
            fast_result = self._render_single_line(
                console,
                options.max_width,
                justify=justify,
                overflow=overflow,
                no_wrap=no_wrap,
                theme_get=_get_console_theme_get(console),
            )
            if fast_result is not None:
                return iter(fast_result[0])
        return self._render_wrapped_console(
            console,
            options,
            justify=justify,
            overflow=overflow,
            no_wrap=no_wrap,
        )

    def __rich_measure__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> Measurement:
        text = self.plain
        tab_size = console.tab_size if self.tab_size is None else self.tab_size
        has_tabs = "\t" in text
        if has_tabs and tab_size <= 0:
            text = text.replace("\t", "")
            has_tabs = False
        lines = text.splitlines()
        _cell_len = cell_len
        unicode_version: str | None = None

        def _measure_str(value: str) -> int:
            nonlocal unicode_version
            if value.isascii() and value.isprintable():
                return len(value)
            if unicode_version is None:
                unicode_version = _resolve_unicode_version("auto")
            return _cell_len(value, unicode_version)

        if has_tabs:

            def _line_width(line: str) -> int:
                if "\t" not in line:
                    return _measure_str(line)
                parts = line.split("\t")
                cell_position = _measure_str(parts[0]) if parts[0] else 0
                for part in parts[1:]:
                    cell_position += tab_size - (cell_position % tab_size)
                    if part:
                        if "\u200d" in part:
                            cell_position += _measure_str(f" {part}") - 1
                        else:
                            cell_position += _measure_str(part)
                return cell_position

            max_text_width = max(_line_width(line) for line in lines) if lines else 0
        else:
            max_text_width = max(_measure_str(line) for line in lines) if lines else 0
        words = text.split()
        min_text_width = (
            max(_measure_str(word) for word in words) if words else max_text_width
        )
        return Measurement(min_text_width, max_text_width)

    def render(self, console: "Console", end: str = "") -> Iterable["Segment"]:
        """Render the text as Segments.

        Args:
            console (Console): Console instance.
            end (str | None, optional): Optional end character.

        Returns:
            Iterable[Segment]: Result of render that may be written to the console.
        """
        _Segment = Segment
        text = self.plain
        if not self._spans:
            return iter((_Segment(text), _Segment(end)) if end else (_Segment(text),))
        theme_get = _get_console_theme_get(console)
        base_style = (
            _resolve_style_with_theme(console, self.style, theme_get)
            if theme_get is not None
            else console.get_style(self.style, default=_NULL_STYLE)
        )
        return iter(
            _render_spans(
                console,
                text,
                self._spans,
                base_style,
                end,
                theme_get=theme_get,
            )
        )

    def join(self, lines: Iterable["Text"]) -> "Text":
        """Join text together with this instance as the separator.

        Args:
            lines (Iterable[Text]): An iterable of Text instances to join.

        Returns:
            Text: A new text instance containing join text.
        """

        new_text = self.blank_copy()

        def iter_text() -> Iterable["Text"]:
            if self.plain:
                for last, line in loop_last(lines):
                    yield line
                    if not last:
                        yield self
            else:
                yield from lines

        extend_text = new_text._text.extend
        append_span = new_text._spans.append
        extend_spans = new_text._spans.extend
        offset = 0
        _Span = Span

        for text in iter_text():
            extend_text(text._text)
            if text.style:
                append_span(_Span(offset, offset + len(text), text.style))
            extend_spans(
                _Span(offset + start, offset + end, style)
                for start, end, style in text._spans
            )
            offset += len(text)
        new_text._length = offset
        return new_text

    def expand_tabs(self, tab_size: int | None = None) -> None:
        """Converts tabs to spaces.

        Args:
            tab_size (int, optional): Size of tabs. Defaults to 8.

        """
        if "\t" not in self.plain:
            return
        if tab_size is None:
            tab_size = self.tab_size
        if tab_size is None:
            tab_size = 8

        new_text: list[Text] = []
        append = new_text.append

        for line in self.split("\n", include_separator=True):
            line.style = ""
            if "\t" not in line.plain:
                append(line)
            else:
                cell_position = 0
                parts = line.split("\t", include_separator=True)
                for part_index, part in enumerate(parts):
                    if part.plain.endswith("\t"):
                        if tab_size <= 0:
                            part.right_crop(1)
                        else:
                            part._text[-1] = part._text[-1][:-1] + " "
                            part_plain = part.plain
                            if part_index and "\u200d" in part_plain:
                                cell_position += cell_len(f" {part_plain}") - 1
                            else:
                                cell_position += cell_len(part_plain)
                            tab_remainder = cell_position % tab_size
                            if tab_remainder:
                                spaces = tab_size - tab_remainder
                                part.extend_style(spaces)
                                cell_position += spaces
                    append(part)

        result = Text("").join(new_text)

        self._text = [result.plain]
        self._length = len(self.plain)
        self._spans[:] = result._spans

    def _truncate_resolved(
        self,
        max_width: int,
        overflow: "OverflowMethod | None",
        pad: bool,
        resolved_version: str | None,
    ) -> str | None:
        _overflow = overflow or self.overflow or DEFAULT_OVERFLOW
        if _overflow != "ignore":
            if max_width <= 0:
                self.plain = ""
                return resolved_version
            plain = self.plain
            if not pad and len(plain) * 2 <= max_width:
                return resolved_version
            if plain.isascii() and plain.isprintable():
                length = len(plain)
                if length > max_width:
                    if _overflow == "ellipsis":
                        self.plain = f"{plain[: max_width - 1]}…"
                    else:
                        self.plain = plain[:max_width]
                elif pad and length < max_width:
                    padded = f"{plain}{' ' * (max_width - length)}"
                    self._text = [padded]
                    self._length = len(padded)
                return resolved_version
            if resolved_version is None:
                resolved_version = _resolve_unicode_version("auto")
            length = cell_len(plain, resolved_version)
            if length > max_width:
                if _overflow == "ellipsis":
                    self.plain = (
                        set_cell_size(plain, max_width - 1, resolved_version) + "…"
                    )
                else:
                    self.plain = set_cell_size(plain, max_width, resolved_version)
            elif pad and length < max_width:
                padded = f"{plain}{' ' * (max_width - length)}"
                self._text = [padded]
                self._length = len(padded)
        return resolved_version

    def truncate(
        self,
        max_width: int,
        *,
        overflow: "OverflowMethod | None" = None,
        pad: bool = False,
    ) -> None:
        """Truncate text if it is longer that a given width.

        Args:
            max_width (int): Maximum number of characters in text.
            overflow (str, optional): Overflow method: "crop", "fold", or "ellipsis". Defaults to None, to use self.overflow.
            pad (bool, optional): Pad with spaces if the length is less than max_width. Defaults to False.
        """
        self._truncate_resolved(max_width, overflow, pad, None)

    def _trim_spans(self) -> None:
        """Remove or modify any spans that are over the end of the text."""
        max_offset = len(self.plain)
        _Span = Span
        self._spans[:] = [
            (
                span
                if span.end < max_offset
                else _Span(span.start, min(max_offset, span.end), span.style)
            )
            for span in self._spans
            if span.start < max_offset
        ]

    def pad(self, count: int, character: str = " ") -> None:
        """Pad left and right with a given number of characters.

        Args:
            count (int): Width of padding.
            character (str): The character to pad with. Must be a string of length 1.
        """
        assert len(character) == 1, "Character must be a string of length 1"
        if count > 0:
            pad_characters = character * count
            self.plain = f"{pad_characters}{self.plain}{pad_characters}"
            _Span = Span
            self._spans[:] = [
                _Span(start + count, end + count, style)
                for start, end, style in self._spans
            ]

    def pad_left(self, count: int, character: str = " ") -> None:
        """Pad the left with a given character.

        Args:
            count (int): Number of characters to pad.
            character (str, optional): Character to pad with. Defaults to " ".
        """
        assert len(character) == 1, "Character must be a string of length 1"
        if count > 0:
            if type(self) is Text and character.isascii() and character.isprintable():
                padded = f"{character * count}{self.plain}"
                self._text = [padded]
                self._length = len(padded)
            else:
                self.plain = f"{character * count}{self.plain}"
            if self._spans:
                _Span = Span
                self._spans[:] = [
                    _Span(start + count, end + count, style)
                    for start, end, style in self._spans
                ]

    def pad_right(self, count: int, character: str = " ") -> None:
        """Pad the right with a given character.

        Args:
            count (int): Number of characters to pad.
            character (str, optional): Character to pad with. Defaults to " ".
        """
        assert len(character) == 1, "Character must be a string of length 1"
        if count > 0:
            if type(self) is Text and character.isascii() and character.isprintable():
                padded = f"{self.plain}{character * count}"
                self._text = [padded]
                self._length = len(padded)
            else:
                self.plain = f"{self.plain}{character * count}"

    def align(self, align: AlignMethod, width: int, character: str = " ") -> None:
        """Align text to a given width.

        Args:
            align (AlignMethod): One of "left", "center", or "right".
            width (int): Desired width.
            character (str, optional): Character to pad with. Defaults to " ".
        """
        self.truncate(width)
        excess_space = width - cell_len(self.plain)
        if excess_space > 0:
            if character == " ":
                char_width = 1
            else:
                assert len(character) == 1, "Character must be a string of length 1"
                char_width = get_character_cell_size(character)
            if char_width <= 1:
                if align == "left":
                    self.pad_right(excess_space, character)
                elif align == "center":
                    left = excess_space // 2
                    self.pad_left(left, character)
                    self.pad_right(excess_space - left, character)
                else:
                    self.pad_left(excess_space, character)
            else:
                if align == "left":
                    count, remainder = divmod(excess_space, char_width)
                    if count:
                        self.pad_right(count, character)
                    if remainder:
                        self.pad_right(remainder, " ")
                elif align == "center":
                    left_cells = excess_space // 2
                    right_cells = excess_space - left_cells
                    left_count, left_remainder = divmod(left_cells, char_width)
                    if left_count:
                        self.pad_left(left_count, character)
                    if left_remainder:
                        self.pad_left(left_remainder, " ")
                    right_count, right_remainder = divmod(right_cells, char_width)
                    if right_count:
                        self.pad_right(right_count, character)
                    if right_remainder:
                        self.pad_right(right_remainder, " ")
                else:
                    count, remainder = divmod(excess_space, char_width)
                    if count:
                        self.pad_left(count, character)
                    if remainder:
                        self.pad_left(remainder, " ")

    def append(self, text: "Text | str", style: "str | Style | None" = None) -> "Text":
        """Add text with an optional style.

        Args:
            text (Text | str): A str or Text to append.
            style (str, optional): A style name. Defaults to None.

        Returns:
            Text: Returns self for chaining.
        """

        if not isinstance(text, (str, Text)):
            raise TypeError("Only str or Text can be appended to Text")

        if len(text):
            if isinstance(text, str):
                sanitized_text = strip_control_codes(text)
                self._text.append(sanitized_text)
                offset = len(self)
                text_length = len(sanitized_text)
                if style:
                    self._spans.append(Span(offset, offset + text_length, style))
                self._length += text_length
            elif isinstance(text, Text):
                _Span = Span
                if style is not None:
                    raise ValueError(
                        "style must not be set when appending Text instance"
                    )
                text_length = self._length
                if text.style:
                    self._spans.append(
                        _Span(text_length, text_length + len(text), text.style)
                    )
                self._text.append(text.plain)
                self._spans.extend(
                    _Span(start + text_length, end + text_length, style)
                    for start, end, style in text._spans.copy()
                )
                self._length += len(text)
        return self

    def append_text(self, text: "Text") -> "Text":
        """Append another Text instance. This method is more performant than Text.append, but
        only works for Text.

        Args:
            text (Text): The Text instance to append to this instance.

        Returns:
            Text: Returns self for chaining.
        """
        _Span = Span
        text_length = self._length
        if text.style:
            self._spans.append(_Span(text_length, text_length + len(text), text.style))
        self._text.append(text.plain)
        self._spans.extend(
            _Span(start + text_length, end + text_length, style)
            for start, end, style in text._spans.copy()
        )
        self._length += len(text)
        return self

    def append_tokens(self, tokens: Iterable[tuple[str, StyleType | None]]) -> "Text":
        """Append iterable of str and style. Style may be a Style instance or a str style definition.

        Args:
            tokens (Iterable[tuple[str, StyleType | None]]): An iterable of tuples containing str content and style.

        Returns:
            Text: Returns self for chaining.
        """
        append_text = self._text.append
        append_span = self._spans.append
        _Span = Span
        offset = len(self)
        for content, style in tokens:
            content = strip_control_codes(content)
            append_text(content)
            if style:
                append_span(_Span(offset, offset + len(content), style))
            offset += len(content)
        self._length = offset
        return self

    def copy_styles(self, text: "Text") -> None:
        """Copy styles from another Text instance.

        Args:
            text (Text): A Text instance to copy styles from, must be the same length.
        """
        self._spans.extend(text._spans)

    def split(
        self,
        separator: str = "\n",
        *,
        include_separator: bool = False,
        allow_blank: bool = False,
    ) -> Lines:
        """Split rich text in to lines, preserving styles.

        Args:
            separator (str, optional): String to split on. Defaults to "\\\\n".
            include_separator (bool, optional): Include the separator in the lines. Defaults to False.
            allow_blank (bool, optional): Return a blank line if the text ends with a separator. Defaults to False.

        Returns:
            list[RichText]: A list of rich text, one per line of the original.
        """
        assert separator, "separator must not be empty"

        text = self.plain
        if separator not in text:
            return Lines([self.copy()])

        if (
            type(self) is Text
            and not self._spans
            and type(text) is str
            and _CONTROL_STRIP_RE.search(text) is None
        ):
            parts = text.split(separator)
            if include_separator:
                chunks = [f"{part}{separator}" for part in parts[:-1]]
                if allow_blank or not text.endswith(separator):
                    chunks.append(parts[-1])
            else:
                chunks = parts
                if not allow_blank and text.endswith(separator):
                    chunks.pop()
            return _make_divided_lines(
                text,
                chunks,
                self.style,
                self.justify,
                self.overflow,
                _text_is_clean=True,
            )

        sep_len = len(separator)
        find = text.find
        offsets: list[int] = []
        append_offset = offsets.append
        if include_separator:
            pos = find(separator)
            while pos != -1:
                pos += sep_len
                append_offset(pos)
                pos = find(separator, pos)
            lines = self.divide(offsets)
        else:
            pos = find(separator)
            while pos != -1:
                append_offset(pos)
                pos += sep_len
                append_offset(pos)
                pos = find(separator, pos)
            lines = Lines(
                line for line in self.divide(offsets) if line.plain != separator
            )

        if not allow_blank and text.endswith(separator):
            lines.pop()

        return lines

    def divide(self, offsets: Iterable[int]) -> Lines:
        """Divide text into a number of lines at given offsets.

        Args:
            offsets (Iterable[int]): Offsets used to divide text.

        Returns:
            Lines: New RichText instances between offsets.
        """
        _offsets = list(offsets)

        if not _offsets:
            line = self.copy()
            if line._spans:
                text_length = line._length
                for start, end, _ in line._spans:
                    if start < 0 or end > text_length or start >= end:
                        _Span = Span
                        clamped_spans: list[Span] = []
                        append_span = clamped_spans.append
                        for span_start, span_end, span_style in line._spans:
                            if span_start < 0:
                                span_start = 0
                            if span_end > text_length:
                                span_end = text_length
                            if span_start < span_end:
                                append_span(_Span(span_start, span_end, span_style))
                        line._spans = clamped_spans
                        break
            return Lines([line])

        text = self.plain
        text_length = len(text)
        divide_offsets = [0, *_offsets, text_length]
        line_ranges = list(zip(divide_offsets, divide_offsets[1:]))

        style = self.style
        justify = self.justify
        overflow = self.overflow
        if type(self) is Text:
            new_lines = _make_divided_lines(
                text,
                [text[start:end] for start, end in line_ranges],
                style,
                justify,
                overflow,
            )
        else:
            _Text = Text
            new_lines = Lines(
                _Text(
                    text[start:end],
                    style=style,
                    justify=justify,
                    overflow=overflow,
                )
                for start, end in line_ranges
            )
        if not self._spans:
            return new_lines

        _Span = Span
        _bisect_left = bisect_left
        _bisect_right = bisect_right
        is_monotonic = True
        has_empty_line = False
        for line_start, line_end in line_ranges:
            if line_start > line_end:
                is_monotonic = False
                break
            if line_start == line_end:
                has_empty_line = True

        if is_monotonic:
            if not has_empty_line:
                _line_appends = [line._spans.append for line in new_lines._lines]
                for span_start, span_end, span_style in self._spans:
                    if span_start < 0:
                        span_start = 0
                    if span_end > text_length:
                        span_end = text_length
                    if span_start >= span_end:
                        continue

                    start_line_no = _bisect_right(divide_offsets, span_start) - 1
                    end_line_no = _bisect_left(divide_offsets, span_end) - 1

                    for line_no in range(start_line_no, end_line_no + 1):
                        line_start, line_end = line_ranges[line_no]
                        new_start = max(0, span_start - line_start)
                        new_end = min(span_end - line_start, line_end - line_start)
                        _line_appends[line_no](_Span(new_start, new_end, span_style))
            else:
                active_monotonic = [
                    (line._spans.append, line_start, line_end)
                    for line, (line_start, line_end) in zip(
                        new_lines._lines, line_ranges
                    )
                    if line_start < line_end
                ]
                if not active_monotonic:
                    return new_lines
                active_offsets = [0, *(line_end for _, _, line_end in active_monotonic)]
                for span_start, span_end, span_style in self._spans:
                    if span_start < 0:
                        span_start = 0
                    if span_end > text_length:
                        span_end = text_length
                    if span_start >= span_end:
                        continue

                    start_idx = _bisect_right(active_offsets, span_start) - 1
                    end_idx = _bisect_left(active_offsets, span_end) - 1

                    for idx in range(start_idx, end_idx + 1):
                        append_span, line_start, line_end = active_monotonic[idx]
                        new_start = max(0, span_start - line_start)
                        new_end = min(span_end - line_start, line_end - line_start)
                        append_span(_Span(new_start, new_end, span_style))
        else:
            active_lines = [
                (line_start, line_end, line_no)
                for line_no, (raw_start, raw_end) in enumerate(line_ranges)
                for line_start, line_end in (
                    slice(raw_start, raw_end).indices(text_length)[:2],
                )
                if line_end > line_start
            ]
            if not active_lines:
                return new_lines

            indexed_spans: list[tuple[int, int, int, str | Style]] = []
            for span_idx, (span_start, span_end, span_style) in enumerate(self._spans):
                if span_start < 0:
                    span_start = 0
                if span_end > text_length:
                    span_end = text_length
                if span_start < span_end:
                    indexed_spans.append((span_start, span_end, span_idx, span_style))

            if not indexed_spans:
                return new_lines

            lines_by_start = sorted(active_lines)
            line_starts = [line_start for line_start, _, _ in lines_by_start]
            line_entries: list[list[tuple[int, Span]]] = [
                [] for _ in range(len(line_ranges))
            ]

            # Case A: span_start <= line_start < span_end
            for span_start, span_end, span_idx, span_style in indexed_spans:
                lo = _bisect_left(line_starts, span_start)
                hi = _bisect_left(line_starts, span_end)
                for idx in range(lo, hi):
                    line_start, line_end, line_no = lines_by_start[idx]
                    new_end = (
                        span_end - line_start
                        if span_end < line_end
                        else line_end - line_start
                    )
                    line_entries[line_no].append(
                        (span_idx, _Span(0, new_end, span_style))
                    )

            # Case B: line_start < span_start < line_end
            spans_by_start = sorted(indexed_spans, key=itemgetter(0))
            span_starts = [span_start for span_start, _, _, _ in spans_by_start]
            needs_sort: set[int] = set()
            for line_start, line_end, line_no in active_lines:
                lo = _bisect_right(span_starts, line_start)
                hi = _bisect_left(span_starts, line_end)
                if lo < hi:
                    entries = line_entries[line_no]
                    if entries or hi - lo > 1:
                        needs_sort.add(line_no)
                    for idx in range(lo, hi):
                        span_start, span_end, span_idx, span_style = spans_by_start[idx]
                        new_start = span_start - line_start
                        new_end = (
                            span_end - line_start
                            if span_end < line_end
                            else line_end - line_start
                        )
                        entries.append(
                            (span_idx, _Span(new_start, new_end, span_style))
                        )

            for line_no, entries in enumerate(line_entries):
                if entries:
                    if line_no in needs_sort:
                        entries.sort(key=itemgetter(0))
                    new_lines._lines[line_no]._spans = [span for _, span in entries]

        return new_lines

    def right_crop(self, amount: int = 1) -> None:
        """Remove a number of characters from the end of the text."""
        if amount <= 0:
            return
        max_offset = max(0, len(self.plain) - amount)
        _Span = Span
        self._spans[:] = [
            (
                span
                if span.end < max_offset
                else _Span(span.start, min(max_offset, span.end), span.style)
            )
            for span in self._spans
            if span.start < max_offset
        ]
        self._text = [self.plain[:max_offset]]
        self._length = max_offset

    def _wrap_resolved(
        self,
        console: "Console",
        width: int,
        *,
        justify: "JustifyMethod | None" = None,
        overflow: "OverflowMethod | None" = None,
        tab_size: int = 8,
        no_wrap: bool | None = None,
        resolved_version: str | None = None,
    ) -> tuple[Lines, str | None]:
        wrap_justify = justify or self.justify or DEFAULT_JUSTIFY
        wrap_overflow = overflow or self.overflow or DEFAULT_OVERFLOW

        no_wrap = pick_bool(no_wrap, self.no_wrap, False) or wrap_overflow == "ignore"

        is_exact_text = type(self) is Text
        fold = wrap_overflow == "fold"
        if is_exact_text and not self._spans and wrap_justify == "default":
            plain = self.plain
            if type(plain) is str and "\t" not in plain:
                is_ascii_printable = plain.isascii() and plain.isprintable()
                if is_ascii_printable or _CONTROL_STRIP_RE.search(plain) is None:
                    has_newline = False if is_ascii_printable else "\n" in plain
                    paragraphs: Iterable[str] = (
                        plain.split("\n") if has_newline else (plain,)
                    )
                    _new_text = Text.__new__
                    _Text = Text
                    _cell_len = cell_len
                    _set_cell_size = set_cell_size
                    _divide_line = divide_line
                    style = self.style
                    self_justify = self.justify
                    self_overflow = self.overflow
                    meta_no_wrap = None if has_newline else self.no_wrap
                    meta_end = "\n" if has_newline else self.end
                    meta_tab_size = None if has_newline else self.tab_size
                    is_ignore = wrap_overflow == "ignore"
                    is_ellipsis = wrap_overflow == "ellipsis"
                    can_fold_skip = not no_wrap and fold and width >= 2
                    lines_list: list[Text] = []
                    append_line = lines_list.append

                    for line_plain in paragraphs:
                        if is_ignore:
                            chunk = line_plain
                        elif width <= 0:
                            chunk = ""
                        elif no_wrap:
                            if len(line_plain) * 2 <= width:
                                chunk = line_plain
                            elif is_ascii_printable or (
                                line_plain.isascii() and line_plain.isprintable()
                            ):
                                if len(line_plain) > width:
                                    chunk = (
                                        f"{line_plain[: width - 1]}…"
                                        if is_ellipsis
                                        else line_plain[:width]
                                    )
                                else:
                                    chunk = line_plain
                            else:
                                if resolved_version is None:
                                    resolved_version = _resolve_unicode_version("auto")
                                if _cell_len(line_plain, resolved_version) > width:
                                    chunk = (
                                        f"{_set_cell_size(line_plain, width - 1, resolved_version)}…"
                                        if is_ellipsis
                                        else _set_cell_size(
                                            line_plain, width, resolved_version
                                        )
                                    )
                                else:
                                    chunk = line_plain
                        elif len(line_plain) * 2 <= width:
                            chunk = line_plain
                        elif is_ascii_printable or (
                            line_plain.isascii() and line_plain.isprintable()
                        ):
                            if len(line_plain) <= width:
                                chunk = line_plain
                            else:
                                fast_offsets = _divide_line(
                                    line_plain, width, fold=fold
                                )
                                if not fast_offsets:
                                    chunk = line_plain
                                    chunk_len = len(chunk)
                                    if chunk and chunk_len > width and chunk[-1] == " ":
                                        crop = min(
                                            chunk_len - len(chunk.rstrip(" ")),
                                            chunk_len - width,
                                        )
                                        chunk = chunk[: chunk_len - crop]
                                        chunk_len -= crop
                                    if chunk_len > width:
                                        chunk = (
                                            f"{chunk[: width - 1]}…"
                                            if is_ellipsis
                                            else chunk[:width]
                                        )
                                else:
                                    prev = 0
                                    for off in (*fast_offsets, len(line_plain)):
                                        part = line_plain[prev:off]
                                        prev = off
                                        part_len = len(part)
                                        if (
                                            part
                                            and part_len > width
                                            and part[-1] == " "
                                        ):
                                            crop = min(
                                                part_len - len(part.rstrip(" ")),
                                                part_len - width,
                                            )
                                            part = part[: part_len - crop]
                                            part_len -= crop
                                        if part_len > width:
                                            part = (
                                                f"{part[: width - 1]}…"
                                                if is_ellipsis
                                                else part[:width]
                                            )
                                        line_obj = _new_text(_Text)
                                        line_obj._text = [part]
                                        line_obj.style = style
                                        line_obj.justify = self_justify
                                        line_obj.overflow = self_overflow
                                        line_obj.no_wrap = None
                                        line_obj.end = "\n"
                                        line_obj.tab_size = None
                                        line_obj._spans = []
                                        line_obj._length = len(part)
                                        append_line(line_obj)
                                    continue
                        else:
                            if resolved_version is None:
                                resolved_version = _resolve_unicode_version("auto")
                            para_width = _cell_len(line_plain, resolved_version)
                            if para_width <= width:
                                chunk = line_plain
                                chunk_len = len(chunk)
                                if chunk and chunk_len > width and chunk[-1].isspace():
                                    crop = min(
                                        chunk_len - len(chunk.rstrip()),
                                        chunk_len - width,
                                    )
                                    chunk = chunk[: chunk_len - crop]
                            else:
                                fast_offsets = _divide_line(
                                    line_plain,
                                    width,
                                    fold=fold,
                                    unicode_version=resolved_version,
                                )
                                if not fast_offsets:
                                    chunk = line_plain
                                    chunk_len = len(chunk)
                                    stripped = False
                                    if (
                                        chunk
                                        and chunk_len > width
                                        and chunk[-1].isspace()
                                    ):
                                        crop = min(
                                            chunk_len - len(chunk.rstrip()),
                                            chunk_len - width,
                                        )
                                        chunk = chunk[: chunk_len - crop]
                                        chunk_len -= crop
                                        stripped = True
                                    if not stripped or (
                                        chunk_len * 2 > width
                                        and _cell_len(chunk, resolved_version) > width
                                    ):
                                        chunk = (
                                            f"{_set_cell_size(chunk, width - 1, resolved_version)}…"
                                            if is_ellipsis
                                            else _set_cell_size(
                                                chunk, width, resolved_version
                                            )
                                        )
                                else:
                                    prev = 0
                                    for off in (*fast_offsets, len(line_plain)):
                                        raw_chunk = line_plain[prev:off]
                                        prev = off
                                        part = raw_chunk
                                        part_len = len(part)
                                        ends_with_space = (
                                            bool(raw_chunk) and raw_chunk[-1].isspace()
                                        )
                                        if ends_with_space and part_len > width:
                                            crop = min(
                                                part_len - len(part.rstrip()),
                                                part_len - width,
                                            )
                                            part = part[: part_len - crop]
                                            part_len -= crop
                                        if (
                                            not (can_fold_skip and not ends_with_space)
                                            and part_len * 2 > width
                                        ):
                                            if part.isascii() and part.isprintable():
                                                if part_len > width:
                                                    part = (
                                                        f"{part[: width - 1]}…"
                                                        if is_ellipsis
                                                        else part[:width]
                                                    )
                                            elif (
                                                _cell_len(part, resolved_version)
                                                > width
                                            ):
                                                part = (
                                                    f"{_set_cell_size(part, width - 1, resolved_version)}…"
                                                    if is_ellipsis
                                                    else _set_cell_size(
                                                        part, width, resolved_version
                                                    )
                                                )
                                        line_obj = _new_text(_Text)
                                        line_obj._text = [part]
                                        line_obj.style = style
                                        line_obj.justify = self_justify
                                        line_obj.overflow = self_overflow
                                        line_obj.no_wrap = None
                                        line_obj.end = "\n"
                                        line_obj.tab_size = None
                                        line_obj._spans = []
                                        line_obj._length = len(part)
                                        append_line(line_obj)
                                    continue

                        line_obj = _new_text(_Text)
                        line_obj._text = [chunk]
                        line_obj.style = style
                        line_obj.justify = self_justify
                        line_obj.overflow = self_overflow
                        line_obj.no_wrap = meta_no_wrap
                        line_obj.end = meta_end
                        line_obj.tab_size = meta_tab_size
                        line_obj._spans = []
                        line_obj._length = len(chunk)
                        append_line(line_obj)

                    result = Lines.__new__(Lines)
                    result._lines = lines_list
                    return result, resolved_version

        lines = Lines()
        for line in self.split(allow_blank=True):
            line_plain = line.plain
            if "\t" in line_plain:
                line.expand_tabs(tab_size)
                line_plain = line.plain
            if no_wrap:
                if wrap_overflow == "ignore":
                    lines.append(line)
                    continue
                if is_exact_text and wrap_justify == "default":
                    resolved_version = line._truncate_resolved(
                        width, wrap_overflow, False, resolved_version
                    )
                    lines.append(line)
                    continue
                new_lines = Lines([line])
            else:
                already_fits = False
                if width <= 0:
                    offsets: list[int] = []
                elif len(line_plain) * 2 <= width:
                    offsets = []
                    already_fits = True
                elif line_plain.isascii() and line_plain.isprintable():
                    if len(line_plain) <= width:
                        offsets = []
                        already_fits = True
                    else:
                        offsets = divide_line(line_plain, width, fold=fold)
                else:
                    if resolved_version is None:
                        resolved_version = _resolve_unicode_version("auto")
                    if cell_len(line_plain, resolved_version) <= width:
                        offsets = []
                        already_fits = True
                    else:
                        offsets = divide_line(
                            line_plain,
                            width,
                            fold=fold,
                            unicode_version=resolved_version,
                        )
                if is_exact_text and not offsets:
                    if line._spans:
                        text_length = line._length
                        for start, end, _ in line._spans:
                            if start < 0 or end > text_length or start >= end:
                                _Span = Span
                                clamped_spans: list[Span] = []
                                append_span = clamped_spans.append
                                for span_start, span_end, span_style in line._spans:
                                    if span_start < 0:
                                        span_start = 0
                                    if span_end > text_length:
                                        span_end = text_length
                                    if span_start < span_end:
                                        append_span(
                                            _Span(span_start, span_end, span_style)
                                        )
                                line._spans = clamped_spans
                                break
                    line.rstrip_end(width)
                    if wrap_justify == "default":
                        if not already_fits:
                            resolved_version = line._truncate_resolved(
                                width, wrap_overflow, False, resolved_version
                            )
                        lines.append(line)
                        continue
                    new_lines = Lines([line])
                else:
                    new_lines = line.divide(offsets)
                    for wrapped_line in new_lines:
                        wrapped_line.rstrip_end(width)
            if wrap_justify != "default":
                if is_exact_text:
                    resolved_version = new_lines._justify_resolved(
                        console,
                        width,
                        justify=wrap_justify,
                        overflow=wrap_overflow,
                        resolved_version=resolved_version,
                    )
                else:
                    new_lines.justify(
                        console, width, justify=wrap_justify, overflow=wrap_overflow
                    )
            if not (is_exact_text and wrap_justify in ("left", "center", "right")):
                if is_exact_text:
                    for wrapped_line in new_lines:
                        resolved_version = wrapped_line._truncate_resolved(
                            width, wrap_overflow, False, resolved_version
                        )
                else:
                    for wrapped_line in new_lines:
                        wrapped_line.truncate(width, overflow=wrap_overflow)
            lines.extend(new_lines)
        return lines, resolved_version

    def wrap(
        self,
        console: "Console",
        width: int,
        *,
        justify: "JustifyMethod | None" = None,
        overflow: "OverflowMethod | None" = None,
        tab_size: int = 8,
        no_wrap: bool | None = None,
    ) -> Lines:
        """Word wrap the text.

        Args:
            console (Console): Console instance.
            width (int): Number of cells available per line.
            justify (str, optional): Justify method: "default", "left", "center", "full", "right". Defaults to "default".
            overflow (str, optional): Overflow method: "crop", "fold", or "ellipsis". Defaults to None.
            tab_size (int, optional): Default tab size. Defaults to 8.
            no_wrap (bool, optional): Disable wrapping, Defaults to False.

        Returns:
            Lines: Number of lines.
        """
        return self._wrap_resolved(
            console,
            width,
            justify=justify,
            overflow=overflow,
            tab_size=tab_size,
            no_wrap=no_wrap,
        )[0]

    def fit(self, width: int) -> Lines:
        """Fit the text in to given width by chopping in to lines.

        Args:
            width (int): Maximum characters in a line.

        Returns:
            Lines: Lines container.
        """
        lines: Lines = Lines()
        append = lines.append
        for line in self.split():
            line.truncate(width, overflow="crop", pad=True)
            append(line)
        return lines

    def detect_indentation(self) -> int:
        """Auto-detect indentation of code.

        Returns:
            int: Number of spaces used to indent code.
        """

        _indentations = {
            len(match.group(1))
            for match in re.finditer(r"^( *)(.*)$", self.plain, flags=re.MULTILINE)
        }

        try:
            indentation = (
                reduce(gcd, [indent for indent in _indentations if not indent % 2]) or 1
            )
        except TypeError:
            indentation = 1

        return indentation

    def with_indent_guides(
        self,
        indent_size: int | None = None,
        *,
        character: str = "│",
        style: StyleType = "dim green",
    ) -> "Text":
        """Adds indent guide lines to text.

        Args:
            indent_size (int | None): Size of indentation, or None to auto detect. Defaults to None.
            character (str, optional): Character to use for indentation. Defaults to "│".
            style (Style | str, optional): Style of indent guides.

        Returns:
            Text: New text with indentation guides.
        """

        _indent_size = self.detect_indentation() if indent_size is None else indent_size

        text = self.copy()
        text.expand_tabs()
        indent_line = f"{character}{' ' * (_indent_size - 1)}"

        re_indent = re.compile(r"^( *)(.*)$")
        new_lines: list[Text] = []
        add_line = new_lines.append
        blank_lines = 0
        for line in text.split(allow_blank=True):
            match = re_indent.match(line.plain)
            if not match or not match.group(2):
                blank_lines += 1
                continue
            indent = match.group(1)
            full_indents, remaining_space = divmod(len(indent), _indent_size)
            new_indent = f"{indent_line * full_indents}{' ' * remaining_space}"
            line.plain = new_indent + line.plain[len(new_indent) :]
            line.stylize(style, 0, len(new_indent))
            if blank_lines:
                new_lines.extend([Text(new_indent, style=style)] * blank_lines)
                blank_lines = 0
            add_line(line)
        if blank_lines:
            new_lines.extend([Text("", style=style)] * blank_lines)

        new_text = text.blank_copy("\n").join(new_lines)
        return new_text


if __name__ == "__main__":  # pragma: no cover
    from rich.console import Console

    text = Text(
        """\nLorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.\n"""
    )
    text.highlight_words(["Lorem"], "bold")
    text.highlight_words(["ipsum"], "italic")

    console = Console()

    console.rule("justify='left'")
    console.print(text, style="red")
    console.print()

    console.rule("justify='center'")
    console.print(text, style="green", justify="center")
    console.print()

    console.rule("justify='right'")
    console.print(text, style="blue", justify="right")
    console.print()

    console.rule("justify='full'")
    console.print(text, style="magenta", justify="full")
    console.print()
