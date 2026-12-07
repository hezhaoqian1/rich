from enum import IntEnum
from functools import lru_cache
from typing import TYPE_CHECKING, Iterable, NamedTuple, Sequence

from ._unicode_data import _resolve_version
from .cells import (
    _PRE_RI_VERSIONS,
    _SINGLE_CELLS,
    _is_single_cell_widths,
    _split_text,
    cached_cell_len,
    cell_len,
    get_character_cell_size,
    set_cell_size,
    split_graphemes,
)
from .repr import Result, rich_repr
from .style import Style

if TYPE_CHECKING:
    from .console import Console, ConsoleOptions, RenderResult


class ControlType(IntEnum):
    """Non-printable control codes which typically translate to ANSI codes."""

    BELL = 1
    CARRIAGE_RETURN = 2
    HOME = 3
    CLEAR = 4
    SHOW_CURSOR = 5
    HIDE_CURSOR = 6
    ENABLE_ALT_SCREEN = 7
    DISABLE_ALT_SCREEN = 8
    CURSOR_UP = 9
    CURSOR_DOWN = 10
    CURSOR_FORWARD = 11
    CURSOR_BACKWARD = 12
    CURSOR_MOVE_TO_COLUMN = 13
    CURSOR_MOVE_TO = 14
    ERASE_IN_LINE = 15
    SET_WINDOW_TITLE = 16


ControlCode = (
    tuple[ControlType] | tuple[ControlType, int | str] | tuple[ControlType, int, int]
)


@lru_cache(4096)
def _split_text_cached(text: str, cut: int, unicode_version: str) -> tuple[str, str]:
    return _split_text(text, cut, unicode_version)


def _boundary_joins(
    prev_text: str,
    next_text: str,
    unicode_version: str | None,
    prev_run: list["Segment"] | None = None,
) -> tuple[bool, str | None]:
    """Return ``(joins, unicode_version)`` if ``next_text`` may share a grapheme with ``prev_text``."""
    prev_char = prev_text[-1]
    if prev_char == "\u200d":
        return True, unicode_version
    next_char = next_text[0]
    if (
        prev_char.isspace()
        or "\u2500" <= prev_char <= "\u259f"
        or (next_char.isascii() and next_char.isprintable())
        or next_char in _SINGLE_CELLS
    ):
        return False, unicode_version
    unicode_version = unicode_version or _resolve_version("auto")
    if "\U0001f1e6" <= next_char <= "\U0001f1ff":
        if not (
            "\U0001f1e6" <= prev_char <= "\U0001f1ff"
            and unicode_version not in _PRE_RI_VERSIONS
        ):
            return False, unicode_version
        ri_count = 0
        for text in (
            (prev_text,) if prev_run is None else (s.text for s in reversed(prev_run))
        ):
            idx = len(text) - 1
            while idx >= 0 and "\U0001f1e6" <= text[idx] <= "\U0001f1ff":
                ri_count += 1
                idx -= 1
            if idx >= 0:
                break
        return bool(ri_count & 1), unicode_version
    return get_character_cell_size(next_char, unicode_version) == 0, unicode_version


def _iter_segment_runs(
    segments: Iterable["Segment"],
    unicode_version: str | None = None,
    *,
    keep_empty: bool = False,
) -> Iterable[tuple["Segment | list[Segment]", str | None]]:
    """Yield single Segments or multi-segment grapheme runs, keeping controls as barriers."""
    run: list[Segment] = []
    pending_empty: list[Segment] = []
    for segment in segments:
        text, _style, control = segment
        if control is None and not text:
            if keep_empty:
                pending_empty.append(segment)
            continue
        if control is None and run:
            joins, unicode_version = _boundary_joins(
                run[-1].text, text, unicode_version, run
            )
            if joins:
                if pending_empty:
                    run.extend(pending_empty)
                    pending_empty.clear()
                run.append(segment)
                continue
        if run:
            yield (run[0] if len(run) == 1 else run), unicode_version
            run = []
        if pending_empty:
            yield from ((empty, unicode_version) for empty in pending_empty)
            pending_empty.clear()
        if control is None:
            run = [segment]
        elif keep_empty or text:
            yield segment, unicode_version
    if run:
        yield (run[0] if len(run) == 1 else run), unicode_version
    yield from ((empty, unicode_version) for empty in pending_empty)


def _measure_line_runs(line: list["Segment"], unicode_version: str) -> int:
    """Measure the visual cell width of a line, joining only cross-segment graphemes."""
    return sum(
        cell_len(
            item.text if isinstance(item, Segment) else "".join(s.text for s in item),
            unicode_version,
        )
        for item, _ in _iter_segment_runs(line, unicode_version)
        if not isinstance(item, Segment) or item.control is None
    )


def _measure_line(
    line: list["Segment"], unicode_version: str | None = None
) -> tuple[int, str | None, bool]:
    """Return ``(cell_length, unicode_version, has_cross_segment)`` for a line."""
    _cell_len = cell_len
    _single_cells = _SINGLE_CELLS
    _is_single_cell = _is_single_cell_widths
    line_length, prev_text, prev_ends_zwj = 0, "", False
    for text, _style, control in line:
        if control is not None:
            prev_text, prev_ends_zwj = "", False
            continue
        if not text:
            continue
        if (text.isascii() and text.isprintable()) or (
            text in _single_cells if len(text) == 1 else _is_single_cell(text)
        ):
            if not prev_ends_zwj:
                line_length += len(text)
                prev_text = text
                continue
        else:
            joins = False
            if prev_text:
                joins, unicode_version = _boundary_joins(
                    prev_text, text, unicode_version
                )
            if not joins:
                unicode_version = unicode_version or _resolve_version("auto")
                line_length += _cell_len(text, unicode_version)
                prev_text, prev_ends_zwj = text, text[-1] == "\u200d"
                continue
        unicode_version = unicode_version or _resolve_version("auto")
        return _measure_line_runs(line, unicode_version), unicode_version, True
    return line_length, unicode_version, False


def _segment_at_offset(
    seg_ranges: list[tuple[int, int, "Segment"]], cp_index: int
) -> "Segment":
    """Return the non-empty segment covering codepoint offset ``cp_index``."""
    for seg_start, seg_end, seg in seg_ranges:
        if seg_start <= cp_index < seg_end:
            return seg
    return seg_ranges[-1][2]


def _run_seg_ranges(run: list["Segment"]) -> list[tuple[int, int, "Segment"]]:
    """Map codepoint ranges to segments in a non-empty run."""
    seg_ranges: list[tuple[int, int, Segment]] = []
    offset = 0
    for seg in run:
        seg_end = offset + len(seg.text)
        seg_ranges.append((offset, seg_end, seg))
        offset = seg_end
    return seg_ranges


def _take_run_cells(
    spans: list[tuple[int, int, int]],
    span_idx: int,
    seg_ranges: list[tuple[int, int, "Segment"]],
    target: int,
    *,
    leading_space: tuple["Segment", "Segment"] | None = None,
    segment_cls: type["Segment"] | None = None,
    stop_on_exact: bool = True,
) -> tuple[list["Segment"], int, tuple["Segment", "Segment"] | None]:
    """Consume ``target`` cells from grapheme ``spans`` starting at ``span_idx``."""
    consumed = 1 if leading_space is not None else 0
    span_count = len(spans)
    slice_start = spans[span_idx][0] if span_idx < span_count else seg_ranges[-1][1]
    slice_end = slice_start
    trailing_space: Segment | None = None
    next_leading: tuple[Segment, Segment] | None = None

    while span_idx < span_count:
        g_start, g_end, g_width = spans[span_idx]
        if consumed + g_width <= target:
            consumed += g_width
            slice_end = g_end
            span_idx += 1
            if stop_on_exact and consumed == target:
                break
        else:
            if consumed < target:
                trailing_space = _segment_at_offset(seg_ranges, g_start)
                make_cls = segment_cls or type(trailing_space)
                next_leading = (make_cls(" ", trailing_space.style), trailing_space)
                span_idx += 1
            break

    out: list[Segment] = [leading_space[0]] if leading_space else []
    last_source: Segment | None = leading_space[1] if leading_space else None
    if slice_start < slice_end:
        for seg_start, seg_end, seg in seg_ranges:
            if seg_start >= slice_end:
                break
            if seg_end < slice_start or seg_start < seg_end == slice_start:
                continue
            local_start = max(0, slice_start - seg_start)
            local_end = min(len(seg.text), slice_end - seg_start)
            part_text = seg.text[local_start:local_end]
            if leading_space is not None and len(out) == 1 and last_source is seg:
                out[0] = (segment_cls or type(seg))(" " + part_text, seg.style)
                leading_space = None
                continue
            out.append(
                seg
                if len(part_text) == len(seg.text)
                else (segment_cls or type(seg))(part_text, seg.style)
            )
            last_source = seg

    if trailing_space is not None:
        make_cls = segment_cls or type(trailing_space)
        if out and last_source is trailing_space:
            out[-1] = make_cls(out[-1].text + " ", trailing_space.style)
        else:
            out.append(make_cls(" ", trailing_space.style))
    return out, span_idx, next_leading


@rich_repr()
class Segment(NamedTuple):
    """A piece of text with associated style. Segments are produced by the Console render process and
    are ultimately converted in to strings to be written to the terminal.

    Args:
        text (str): A piece of text.
        style (:class:`~rich.style.Style`, optional): An optional style to apply to the text.
        control (tuple[ControlCode], optional): Optional sequence of control codes.

    Attributes:
        cell_length (int): The cell length of this Segment.
    """

    text: str
    style: Style | None = None
    control: Sequence[ControlCode] | None = None

    @property
    def cell_length(self) -> int:
        """The number of terminal cells required to display self.text.

        Returns:
            int: A number of cells.
        """
        text, _style, control = self
        return 0 if control is not None else cell_len(text)

    def __rich_repr__(self) -> Result:
        yield self.text
        if self.control is None:
            if self.style is not None:
                yield self.style
        else:
            yield self.style
            yield None, self.control

    def __bool__(self) -> bool:
        """Check if the segment contains text."""
        return bool(self.text)

    @property
    def is_control(self) -> bool:
        """Check if the segment contains control codes."""
        return self.control is not None

    @classmethod
    def _split_cells(cls, segment: "Segment", cut: int) -> tuple["Segment", "Segment"]:
        """Split a segment in to two at a given cell position."""
        text, style, control = segment
        if cut <= 0:
            return cls("", style), segment
        if control is not None:
            return segment, cls("", style)
        unicode_version = _resolve_version("auto")
        left, right = (
            _split_text_cached(text, cut, unicode_version)
            if len(text) < 512
            else _split_text(text, cut, unicode_version)
        )
        if not right:
            return segment, cls("", style)
        return cls(left, style), cls(right, style)

    def split_cells(self, cut: int) -> tuple["Segment", "Segment"]:
        """Split segment in to two segments at the specified column.

        If the cut point falls in the middle of a 2-cell wide character then it is replaced
        by two spaces, to preserve the display width of the parent segment.

        Args:
            cut (int): Offset within the segment to cut.

        Returns:
            tuple[Segment, Segment]: Two segments.
        """
        cls = type(self)
        text, style, control = self
        if cut <= 0:
            return cls("", style), self
        if control is not None:
            return self, cls("", style)

        if _is_single_cell_widths(text):
            if cut >= len(text):
                return self, cls("", style)
            return cls(text[:cut], style), cls(text[cut:], style)
        return self._split_cells(self, cut)

    @classmethod
    def line(cls) -> "Segment":
        """Make a new line segment."""
        return cls("\n")

    @classmethod
    def apply_style(
        cls,
        segments: Iterable["Segment"],
        style: Style | None = None,
        post_style: Style | None = None,
    ) -> Iterable["Segment"]:
        """Apply style(s) to an iterable of segments.

        Returns an iterable of segments where the style is replaced by ``style + segment.style + post_style``.

        Args:
            segments (Iterable[Segment]): Segments to process.
            style (Style, optional): Base style. Defaults to None.
            post_style (Style, optional): Style to apply on top of segment style. Defaults to None.

        Returns:
            Iterable[Segments]: A new iterable of segments (possibly the same iterable).
        """
        if not style and not post_style:
            return segments
        apply = style.__add__ if style else None
        style_link_id = style.copy()._link_id if style and style._link else ""
        post = post_style.copy() if post_style and post_style._link else post_style
        post_link_id = post._link_id if post and post._link else ""

        def _apply() -> Iterable["Segment"]:
            for text, _style, control in segments:
                if control is not None:
                    yield cls(text, None, control)
                    continue
                if apply is not None:
                    prev, _style = _style, apply(_style)
                    if prev is not None and prev._link:
                        _style._link_id = prev._link_id
                    elif style_link_id:
                        _style._link_id = style_link_id
                if post:
                    prev = _style
                    _style = prev + post if prev else post
                    if post_link_id:
                        _style._link_id = post_link_id
                    elif prev and prev._link:
                        _style._link_id = prev._link_id
                yield cls(text, _style, None)

        return _apply()

    @classmethod
    def _apply_linked_style(
        cls, segments: Iterable["Segment"], style: Style
    ) -> Iterable["Segment"]:
        """Apply a linked style using its ``_link_id``, leaving newlines unstyled."""
        link_id, apply, new_line = style._link_id, style.__add__, cls("\n")
        for text, seg_style, control in segments:
            if control is not None:
                yield cls(text, None, control)
            elif text == "\n":
                yield new_line
            else:
                applied = apply(seg_style)
                applied._link_id = (
                    seg_style._link_id if seg_style and seg_style._link else link_id
                )
                if "\n" not in text:
                    yield cls(text, applied, None)
                else:
                    for idx, part in enumerate(text.split("\n")):
                        if idx:
                            yield new_line
                        if part:
                            yield cls(part, applied, None)

    @classmethod
    def filter_control(
        cls, segments: Iterable["Segment"], is_control: bool = False
    ) -> Iterable["Segment"]:
        """Filter segments by ``is_control`` attribute.

        Args:
            segments (Iterable[Segment]): An iterable of Segment instances.
            is_control (bool, optional): is_control flag to match in search.

        Returns:
            Iterable[Segment]: And iterable of Segment instances.
        """
        if is_control:
            return (segment for segment in segments if segment.control is not None)
        return (segment for segment in segments if segment.control is None)

    @classmethod
    def split_lines(cls, segments: Iterable["Segment"]) -> Iterable[list["Segment"]]:
        """Split a sequence of segments in to a list of lines.

        Args:
            segments (Iterable[Segment]): Segments potentially containing line feeds.

        Yields:
            Iterable[list[Segment]]: Iterable of segment lists, one per line.
        """
        for line, _ in cls.split_lines_terminator(segments):
            yield line

    @classmethod
    def split_lines_terminator(
        cls, segments: Iterable["Segment"]
    ) -> Iterable[tuple[list["Segment"], bool]]:
        """Split a sequence of segments in to a list of lines and a boolean to indicate if there was a new line.

        Args:
            segments (Iterable[Segment]): Segments potentially containing line feeds.

        Yields:
            Iterable[list[Segment]]: Iterable of segment lists, one per line.
        """
        line: list[Segment] = []
        append = line.append
        for segment in segments:
            text, style, control = segment
            if "\n" in text and control is None:
                if text == "\n":
                    yield (line, True)
                    line = []
                    append = line.append
                else:
                    while text:
                        _text, new_line, text = text.partition("\n")
                        if _text:
                            append(cls(_text, style))
                        if new_line:
                            yield (line, True)
                            line = []
                            append = line.append
            else:
                append(segment)
        if line:
            yield (line, False)

    @classmethod
    def _crop_line(
        cls,
        line: list["Segment"],
        length: int,
        unicode_version: str | None,
        _cross_segment: bool | None = None,
    ) -> tuple[list["Segment"], str | None]:
        """Crop a line of segments to a given cell length."""
        if length <= 0:
            zero_line: list[Segment] = []
            for segment in line:
                if segment.control is not None:
                    zero_line.append(segment)
                else:
                    zero_line.append(cls("", segment.style))
                    break
            return zero_line, unicode_version

        if _cross_segment is None and len(line) > 1:
            _, unicode_version, _cross_segment = _measure_line(line, unicode_version)
        new_line: list[Segment] = []
        line_length = 0
        if _cross_segment:
            unicode_version = unicode_version or _resolve_version("auto")
            for item, _ in _iter_segment_runs(line, unicode_version, keep_empty=True):
                if isinstance(item, Segment):
                    if item.control is not None or not item.text:
                        new_line.append(item)
                        continue
                    run, run_text = [item], item.text
                else:
                    run, run_text = item, "".join(s.text for s in item)
                spans, run_width = split_graphemes(run_text, unicode_version)
                if line_length + run_width <= length:
                    new_line.extend(run)
                    line_length += run_width
                    if line_length == length:
                        break
                    continue
                new_line.extend(
                    _take_run_cells(
                        spans,
                        0,
                        _run_seg_ranges(run),
                        length - line_length,
                        segment_cls=cls,
                        stop_on_exact=False,
                    )[0]
                )
                break
            return new_line, unicode_version

        _cell_len = cell_len
        _single_cells = _SINGLE_CELLS
        _is_single_cell = _is_single_cell_widths
        append = new_line.append
        for segment in line:
            text, segment_style, control = segment
            if control is not None:
                append(segment)
                continue
            if (text.isascii() and text.isprintable()) or (
                text in _single_cells if len(text) == 1 else _is_single_cell(text)
            ):
                if line_length + len(text) < length:
                    append(segment)
                    line_length += len(text)
                    continue
                append(cls(text[: max(0, length - line_length)], segment_style))
                break
            unicode_version = unicode_version or _resolve_version("auto")
            segment_length = _cell_len(text, unicode_version)
            if line_length + segment_length < length:
                append(segment)
                line_length += segment_length
                continue
            append(
                cls(
                    set_cell_size(text, length - line_length, unicode_version),
                    segment_style,
                )
            )
            break
        return new_line, unicode_version

    @classmethod
    def _adjust_line(
        cls,
        line: list["Segment"],
        length: int,
        style: Style | None,
        pad: bool,
        unicode_version: str | None,
        *,
        copy: bool = True,
    ) -> tuple[list["Segment"], str | None]:
        line_length, unicode_version, has_cross = _measure_line(line, unicode_version)
        if line_length > length:
            return cls._crop_line(line, length, unicode_version, has_cross)
        new_line = line[:] if copy else line
        if line_length < length and pad:
            new_line.append(cls(" " * (length - line_length), style))
        return new_line, unicode_version

    @classmethod
    def split_and_crop_lines(
        cls,
        segments: Iterable["Segment"],
        length: int,
        style: Style | None = None,
        pad: bool = True,
        include_new_lines: bool = True,
    ) -> Iterable[list["Segment"]]:
        """Split segments in to lines, and crop lines greater than a given length.

        Args:
            segments (Iterable[Segment]): An iterable of segments, probably
                generated from console.render.
            length (int): Desired line length.
            style (Style, optional): Style to use for any padding.
            pad (bool): Enable padding of lines that are less than `length`.

        Returns:
            Iterable[list[Segment]]: An iterable of lines of segments.
        """
        new_line_segment = cls("\n")
        custom_adjust = (
            cls is not Segment
            or Segment.__dict__["adjust_line_length"] is not _SEGMENT_ADJUST_LINE_LENGTH
        ) and (
            next(
                b.__dict__["adjust_line_length"]
                for b in cls.__mro__
                if "adjust_line_length" in b.__dict__
            )
            is not _SEGMENT_ADJUST_LINE_LENGTH
        )
        unicode_version: str | None = None
        adjust_line_length = cls.adjust_line_length
        adjust_line = cls._adjust_line
        for line, ended in cls.split_lines_terminator(segments):
            if custom_adjust:
                line = adjust_line_length(line, length, style=style, pad=pad)
            else:
                line, unicode_version = adjust_line(
                    line, length, style, pad, unicode_version, copy=False
                )
            if ended and include_new_lines:
                line.append(new_line_segment)
            yield line

    @classmethod
    def adjust_line_length(
        cls,
        line: list["Segment"],
        length: int,
        style: Style | None = None,
        pad: bool = True,
    ) -> list["Segment"]:
        """Adjust a line to a given width (cropping or padding as required).

        Args:
            segments (Iterable[Segment]): A list of segments in a single line.
            length (int): The desired width of the line.
            style (Style, optional): The style of padding if used (space on the end). Defaults to None.
            pad (bool, optional): Pad lines with spaces if they are shorter than `length`. Defaults to True.

        Returns:
            list[Segment]: A line of segments with the desired length.
        """
        return cls._adjust_line(line, length, style, pad, None)[0]

    @classmethod
    def _get_line_length_resolved(
        cls, line: list["Segment"], unicode_version: str
    ) -> int:
        """Get the visual cell length of a line using a pre-resolved Unicode version."""
        return _measure_line_runs(line, unicode_version)

    @classmethod
    def get_line_length(cls, line: list["Segment"]) -> int:
        """Get the length of list of segments.

        Args:
            line (list[Segment]): A line encoded as a list of Segments (assumes no '\\\\n' characters),

        Returns:
            int: The length of the line.
        """
        return _measure_line(line)[0]

    @classmethod
    def get_shape(cls, lines: list[list["Segment"]]) -> tuple[int, int]:
        """Get the shape (enclosing rectangle) of a list of lines.

        Args:
            lines (list[list[Segment]]): A list of lines (no '\\\\n' characters).

        Returns:
            tuple[int, int]: Width and height in characters.
        """
        get_line_length = cls.get_line_length
        max_width = max(get_line_length(line) for line in lines) if lines else 0
        return (max_width, len(lines))

    @classmethod
    def set_shape(
        cls,
        lines: list[list["Segment"]],
        width: int,
        height: int | None = None,
        style: Style | None = None,
        new_lines: bool = False,
    ) -> list[list["Segment"]]:
        """Set the shape of a list of lines (enclosing rectangle).

        Args:
            lines (list[list[Segment]]): A list of lines.
            width (int): Desired width.
            height (int, optional): Desired height or None for no change.
            style (Style, optional): Style of any padding added.
            new_lines (bool, optional): Padded lines should include "\n". Defaults to False.

        Returns:
            list[list[Segment]]: New list of lines.
        """
        _height = len(lines) if height is None else max(0, height)
        adjust_line_length = cls.adjust_line_length
        shaped_lines = [
            adjust_line_length(line, width, style=style) for line in lines[:_height]
        ]
        if len(shaped_lines) < _height:
            blank = [cls(" " * width + ("\n" if new_lines else ""), style)]
            shaped_lines.extend([blank] * (_height - len(shaped_lines)))
        return shaped_lines

    @classmethod
    def align_top(
        cls: type["Segment"],
        lines: list[list["Segment"]],
        width: int,
        height: int,
        style: Style,
        new_lines: bool = False,
    ) -> list[list["Segment"]]:
        """Aligns lines to top (adds extra lines to bottom as required).

        Args:
            lines (list[list[Segment]]): A list of lines.
            width (int): Desired width.
            height (int, optional): Desired height or None for no change.
            style (Style): Style of any padding added.
            new_lines (bool, optional): Padded lines should include "\n". Defaults to False.

        Returns:
            list[list[Segment]]: New list of lines.
        """
        extra_lines = height - len(lines)
        if not extra_lines:
            return lines[:]
        blank = cls(" " * width + ("\n" if new_lines else ""), style)
        return lines[:height] + [[blank]] * extra_lines

    @classmethod
    def align_bottom(
        cls: type["Segment"],
        lines: list[list["Segment"]],
        width: int,
        height: int,
        style: Style,
        new_lines: bool = False,
    ) -> list[list["Segment"]]:
        """Aligns render to bottom (adds extra lines above as required).

        Args:
            lines (list[list[Segment]]): A list of lines.
            width (int): Desired width.
            height (int, optional): Desired height or None for no change.
            style (Style): Style of any padding added. Defaults to None.
            new_lines (bool, optional): Padded lines should include "\n". Defaults to False.

        Returns:
            list[list[Segment]]: New list of lines.
        """
        extra_lines = height - len(lines)
        if not extra_lines:
            return lines[:]
        blank = cls(" " * width + ("\n" if new_lines else ""), style)
        return [[blank]] * extra_lines + lines[:height]

    @classmethod
    def align_middle(
        cls: type["Segment"],
        lines: list[list["Segment"]],
        width: int,
        height: int,
        style: Style,
        new_lines: bool = False,
    ) -> list[list["Segment"]]:
        """Aligns lines to middle (adds extra lines to above and below as required).

        Args:
            lines (list[list[Segment]]): A list of lines.
            width (int): Desired width.
            height (int, optional): Desired height or None for no change.
            style (Style): Style of any padding added.
            new_lines (bool, optional): Padded lines should include "\n". Defaults to False.

        Returns:
            list[list[Segment]]: New list of lines.
        """
        extra_lines = height - len(lines)
        if not extra_lines:
            return lines[:]
        blank = cls(" " * width + ("\n" if new_lines else ""), style)
        top_lines = extra_lines // 2
        return (
            [[blank]] * top_lines
            + lines[:height]
            + [[blank]] * (extra_lines - top_lines)
        )

    @classmethod
    def simplify(cls, segments: Iterable["Segment"]) -> Iterable["Segment"]:
        """Simplify an iterable of segments by combining contiguous segments with the same style.

        Args:
            segments (Iterable[Segment]): An iterable of segments.

        Returns:
            Iterable[Segment]: A possibly smaller iterable of segments that will render the same way.
        """
        iter_segments = iter(segments)
        try:
            last_segment = next(iter_segments)
        except StopIteration:
            return
        _Segment = Segment
        for segment in iter_segments:
            last_style, style = last_segment.style, segment.style
            if (
                last_style == style
                and last_segment.control is None
                and segment.control is None
                and (
                    not (isinstance(last_style, Style) and isinstance(style, Style))
                    or last_style._link_id == style._link_id
                )
            ):
                last_segment = _Segment(last_segment.text + segment.text, last_style)
            else:
                yield last_segment
                last_segment = segment
        yield last_segment

    @classmethod
    def strip_links(cls, segments: Iterable["Segment"]) -> Iterable["Segment"]:
        """Remove all links from an iterable of styles.

        Args:
            segments (Iterable[Segment]): An iterable segments.

        Yields:
            Segment: Segments with link removed.
        """
        for segment in segments:
            if segment.control is not None or segment.style is None:
                yield segment
            else:
                text, style, _ = segment
                yield cls(text, style.update_link(None) if style else None)

    @classmethod
    def strip_styles(cls, segments: Iterable["Segment"]) -> Iterable["Segment"]:
        """Remove all styles from an iterable of segments.

        Args:
            segments (Iterable[Segment]): An iterable segments.

        Yields:
            Segment: Segments with styles replace with None
        """
        for text, _style, control in segments:
            yield cls(text, None, control)

    @classmethod
    def remove_color(cls, segments: Iterable["Segment"]) -> Iterable["Segment"]:
        """Remove all color from an iterable of segments.

        Args:
            segments (Iterable[Segment]): An iterable segments.

        Yields:
            Segment: Segments with colorless style.
        """
        cache: dict[Style | tuple[Style, str], Style] = {}
        for text, style, control in segments:
            if style:
                if style._link:
                    key = (style, style._link_id)
                    if (colorless_style := cache.get(key)) is None:
                        colorless_style = style.without_color
                        colorless_style._link_id = style._link_id
                        cache[key] = colorless_style
                elif (colorless_style := cache.get(style)) is None:
                    colorless_style = cache[style] = style.without_color
                yield cls(text, colorless_style, control)
            else:
                yield cls(text, None, control)

    @classmethod
    def divide(
        cls, segments: Iterable["Segment"], cuts: Iterable[int]
    ) -> Iterable[list["Segment"]]:
        """Divides an iterable of segments in to portions.

        Args:
            cuts (Iterable[int]): Cell positions where to divide.

        Yields:
            [Iterable[list[Segment]]]: An iterable of Segments in List.
        """
        split_segments: list[Segment] = []
        add_segment = split_segments.append
        segments_clear = split_segments.clear
        segments_copy = split_segments.copy

        iter_cuts = iter(cuts)
        while (cut := next(iter_cuts, -1)) == 0:
            yield []
        if cut == -1:
            return

        pos = 0
        _cell_len = cached_cell_len
        for item, unicode_version in _iter_segment_runs(segments):
            if isinstance(item, Segment):
                segment = item
                text, _style, control = segment
                while text:
                    end_pos = pos if control is not None else pos + _cell_len(text)
                    if end_pos < cut:
                        add_segment(segment)
                        pos = end_pos
                        break
                    if end_pos == cut:
                        add_segment(segment)
                        pos, text = end_pos, ""
                    else:
                        before, segment = segment.split_cells(cut - pos)
                        text, _style, control = segment
                        add_segment(before)
                        pos = cut
                    yield segments_copy()
                    segments_clear()
                    if (cut := next(iter_cuts, -1)) == -1:
                        return
            else:
                unicode_version = unicode_version or _resolve_version("auto")
                spans, remaining_width = split_graphemes(
                    "".join(s.text for s in item), unicode_version
                )
                seg_ranges = _run_seg_ranges(item)
                span_idx, span_count = 0, len(spans)
                leading_space: tuple[Segment, Segment] | None = None
                while span_idx < span_count or leading_space is not None:
                    end_pos = pos + remaining_width
                    if end_pos <= cut and span_idx == 0 and leading_space is None:
                        split_segments.extend(item)
                        pos, span_idx = end_pos, span_count
                        if end_pos < cut:
                            break
                    elif end_pos > cut and (target := cut - pos) <= 0:
                        ref_seg = (
                            leading_space[1]
                            if leading_space is not None
                            else _segment_at_offset(seg_ranges, spans[span_idx][0])
                        )
                        add_segment(type(ref_seg)("", ref_seg.style))
                        pos = cut
                    else:
                        take_all = end_pos <= cut
                        take_target = remaining_width if take_all else cut - pos
                        part, span_idx, leading_space = _take_run_cells(
                            spans,
                            span_idx,
                            seg_ranges,
                            take_target,
                            leading_space=leading_space,
                            stop_on_exact=not take_all,
                        )
                        split_segments.extend(part)
                        if take_all:
                            pos = end_pos
                            if end_pos < cut:
                                break
                        else:
                            pos = cut
                            remaining_width -= take_target
                    yield segments_copy()
                    segments_clear()
                    if (cut := next(iter_cuts, -1)) == -1:
                        return

        yield segments_copy()


_SEGMENT_ADJUST_LINE_LENGTH: object = Segment.__dict__["adjust_line_length"]


class Segments:
    """A simple renderable to render an iterable of segments. This class may be useful if
    you want to print segments outside of a __rich_console__ method.

    Args:
        segments (Iterable[Segment]): An iterable of segments.
        new_lines (bool, optional): Add new lines between segments. Defaults to False.
    """

    def __init__(self, segments: Iterable[Segment], new_lines: bool = False) -> None:
        self.segments = list(segments)
        self.new_lines = new_lines

    def __rich_console__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> "RenderResult":
        if self.new_lines:
            line = Segment.line()
            for segment in self.segments:
                yield segment
                yield line
        else:
            yield from self.segments


class SegmentLines:
    def __init__(self, lines: Iterable[list[Segment]], new_lines: bool = False) -> None:
        """A simple renderable containing a number of lines of segments. May be used as an intermediate
        in rendering process.

        Args:
            lines (Iterable[list[Segment]]): Lists of segments forming lines.
            new_lines (bool, optional): Insert new lines after each line. Defaults to False.
        """
        self.lines = list(lines)
        self.new_lines = new_lines

    def __rich_console__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> "RenderResult":
        if self.new_lines:
            new_line = Segment.line()
            for line in self.lines:
                yield from line
                yield new_line
        else:
            for line in self.lines:
                yield from line


if __name__ == "__main__":  # pragma: no cover
    from rich.console import Console
    from rich.syntax import Syntax
    from rich.text import Text

    code = """from rich.console import Console
console = Console()
text = Text.from_markup("Hello, [bold magenta]World[/]!")
console.print(text)"""

    text = Text.from_markup("Hello, [bold magenta]World[/]!")

    console = Console()

    console.rule("rich.Segment")
    console.print(
        "A Segment is the last step in the Rich render process before generating text with ANSI codes."
    )
    console.print("\nConsider the following code:\n")
    console.print(Syntax(code, "python", line_numbers=True))
    console.print()
    console.print(
        "When you call [b]print()[/b], Rich [i]renders[/i] the object in to the following:\n"
    )
    fragments = list(console.render(text))
    console.print(fragments)
    console.print()
    console.print("The Segments are then processed to produce the following output:\n")
    console.print(text)
    console.print(
        "\nYou will only need to know this if you are implementing your own Rich renderables."
    )
