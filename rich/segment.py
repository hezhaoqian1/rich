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


def _trailing_ri_count(text: str) -> int:
    """Return the count of consecutive Regional Indicator codepoints at the end of ``text``."""
    count = 0
    index = len(text) - 1
    while index >= 0 and "\U0001f1e6" <= text[index] <= "\U0001f1ff":
        count += 1
        index -= 1
    return count


def _has_cross_segment_grapheme(
    prev_text: str, next_text: str, unicode_version: str
) -> bool:
    """Return True if two contiguous non-empty, non-control segments may share a grapheme."""
    prev_char = prev_text[-1]
    if prev_char == "\u200d":
        return True
    next_char = next_text[0]
    if (next_char.isascii() and next_char.isprintable()) or next_char in _SINGLE_CELLS:
        return False
    if "\U0001f1e6" <= next_char <= "\U0001f1ff":
        return (
            "\U0001f1e6" <= prev_char <= "\U0001f1ff"
            and unicode_version not in _PRE_RI_VERSIONS
            and bool(_trailing_ri_count(prev_text) & 1)
        )
    if prev_char.isspace() or "\u2500" <= prev_char <= "\u259f":
        return False
    return get_character_cell_size(next_char, unicode_version) == 0


def _run_has_cross_segment_grapheme(
    run: list["Segment"], next_text: str, unicode_version: str
) -> bool:
    """Return True if ``next_text`` may share a grapheme with the end of non-control ``run``."""
    prev_text = run[-1].text
    prev_char = prev_text[-1]
    if prev_char == "\u200d":
        return True
    next_char = next_text[0]
    if (next_char.isascii() and next_char.isprintable()) or next_char in _SINGLE_CELLS:
        return False
    if "\U0001f1e6" <= next_char <= "\U0001f1ff":
        if (
            "\U0001f1e6" <= prev_char <= "\U0001f1ff"
            and unicode_version not in _PRE_RI_VERSIONS
        ):
            ri_count = 0
            for seg in reversed(run):
                text = seg.text
                trailing = _trailing_ri_count(text)
                ri_count += trailing
                if trailing < len(text):
                    break
            return bool(ri_count & 1)
        return False
    if prev_char.isspace() or "\u2500" <= prev_char <= "\u259f":
        return False
    return get_character_cell_size(next_char, unicode_version) == 0


def _measure_line_runs(line: list["Segment"], unicode_version: str) -> int:
    """Measure the visual cell width of a line, joining only segments that share a grapheme."""
    _cell_len = cell_len
    total = 0
    run: list[Segment] = []
    for seg in line:
        text, _style, control = seg
        if control is not None:
            if run:
                total += _cell_len(
                    run[0].text if len(run) == 1 else "".join(s.text for s in run),
                    unicode_version,
                )
                run.clear()
            continue
        if not text:
            continue
        if run and _run_has_cross_segment_grapheme(run, text, unicode_version):
            run.append(seg)
        else:
            if run:
                total += _cell_len(
                    run[0].text if len(run) == 1 else "".join(s.text for s in run),
                    unicode_version,
                )
                run.clear()
            run.append(seg)
    if run:
        total += _cell_len(
            run[0].text if len(run) == 1 else "".join(s.text for s in run),
            unicode_version,
        )
    return total


def _line_has_cross_segment_grapheme(
    line: list["Segment"], unicode_version: str | None
) -> tuple[bool, str | None]:
    """Return ``(has_cross, unicode_version)`` without resolving Unicode on pure ASCII / single-cell lines."""
    prev_text = ""
    prev_ends_zwj = False
    _single_cells = _SINGLE_CELLS
    for text, _style, control in line:
        if control is not None:
            prev_text = ""
            prev_ends_zwj = False
            continue
        if not text:
            continue
        if prev_ends_zwj:
            return True, unicode_version
        first = text[0]
        if (first.isascii() and first.isprintable()) or first in _single_cells:
            prev_text = text
            prev_ends_zwj = text[-1] == "\u200d"
        else:
            if prev_text:
                if unicode_version is None:
                    unicode_version = _resolve_version("auto")
                if _has_cross_segment_grapheme(prev_text, text, unicode_version):
                    return True, unicode_version
            prev_text = text
            prev_ends_zwj = text[-1] == "\u200d"
    return False, unicode_version


def _segment_at_offset(
    seg_ranges: list[tuple[int, int, "Segment"]], cp_index: int
) -> "Segment":
    """Return the non-empty segment covering codepoint offset ``cp_index``."""
    for seg_start, seg_end, seg in seg_ranges:
        if seg_start <= cp_index < seg_end:
            return seg
    return seg_ranges[-1][2]


def _slice_run_segments(
    seg_ranges: list[tuple[int, int, "Segment"]],
    slice_start: int,
    slice_end: int,
    *,
    leading_space: tuple["Segment", "Segment"] | None = None,
    trailing_space: "Segment | None" = None,
    segment_cls: type["Segment"] | None = None,
) -> list["Segment"]:
    """Slice a non-control run to codepoint range ``[slice_start, slice_end)``."""
    out: list[Segment] = []
    out_sources: list[Segment] = []

    if leading_space is not None:
        space_seg, space_source = leading_space
        out.append(space_seg)
        out_sources.append(space_source)

    if slice_start < slice_end:
        for seg_start, seg_end, seg in seg_ranges:
            if seg_start == seg_end:
                if slice_start <= seg_start < slice_end:
                    out.append(seg)
                    out_sources.append(seg)
                continue
            if seg_end <= slice_start:
                continue
            if seg_start >= slice_end:
                break
            local_start = 0 if seg_start >= slice_start else slice_start - seg_start
            local_end = len(seg.text) if seg_end <= slice_end else slice_end - seg_start
            if (
                out
                and leading_space is not None
                and len(out) == 1
                and out_sources[0] is seg
            ):
                make_cls = segment_cls or type(seg)
                out[0] = make_cls(" " + seg.text[local_start:local_end], seg.style)
            elif local_start == 0 and local_end == len(seg.text):
                out.append(seg)
                out_sources.append(seg)
            else:
                make_cls = segment_cls or type(seg)
                out.append(make_cls(seg.text[local_start:local_end], seg.style))
                out_sources.append(seg)
    elif trailing_space is not None and leading_space is None and slice_start == 0:
        for seg_start, seg_end, seg in seg_ranges:
            if seg_start == seg_end == 0:
                out.append(seg)
                out_sources.append(seg)
            elif seg_end > 0:
                break

    if trailing_space is not None:
        make_cls = segment_cls or type(trailing_space)
        if out and out_sources[-1] is trailing_space:
            out[-1] = make_cls(out[-1].text + " ", trailing_space.style)
        else:
            out.append(make_cls(" ", trailing_space.style))

    return out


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
        """Split a segment in to two at a given cell position.

        Note that splitting a double-width character, may result in that character turning
        into two spaces.

        Args:
            segment (Segment): A segment to split.
            cut (int): A cell position to cut on.

        Returns:
            A tuple of two segments.
        """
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
            # Fast path with all 1 cell characters
            if cut >= len(text):
                return self, cls("", style)
            return (
                cls(text[:cut], style),
                cls(text[cut:], style),
            )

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
        result_segments = segments
        if style:
            apply = style.__add__
            result_segments = (
                cls(text, None if control is not None else apply(_style), control)
                for text, _style, control in result_segments
            )
        if post_style:
            result_segments = (
                cls(
                    text,
                    (
                        None
                        if control is not None
                        else (_style + post_style if _style else post_style)
                    ),
                    control,
                )
                for text, _style, control in result_segments
            )
        return result_segments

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
        else:
            return (segment for segment in segments if segment.control is None)

    @classmethod
    def split_lines(cls, segments: Iterable["Segment"]) -> Iterable[list["Segment"]]:
        """Split a sequence of segments in to a list of lines.

        Args:
            segments (Iterable[Segment]): Segments potentially containing line feeds.

        Yields:
            Iterable[list[Segment]]: Iterable of segment lists, one per line.
        """
        line: list[Segment] = []
        append = line.append

        for segment in segments:
            if "\n" in segment.text and segment.control is None:
                text, style, _ = segment
                while text:
                    _text, new_line, text = text.partition("\n")
                    if _text:
                        append(cls(_text, style))
                    if new_line:
                        yield line
                        line = []
                        append = line.append
            else:
                append(segment)
        if line:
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
            if "\n" in segment.text and segment.control is None:
                text, style, _ = segment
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
    def _crop_line_cross_segment(
        cls,
        line: list["Segment"],
        length: int,
        unicode_version: str,
    ) -> list["Segment"]:
        """Crop a line containing cross-segment graphemes to ``length`` cells (``length > 0``)."""
        new_line: list[Segment] = []
        line_length = 0
        run: list[Segment] = []
        non_empty_run: list[Segment] = []
        pending_empty: list[Segment] = []

        def _flush_run() -> bool:
            nonlocal line_length
            if not run:
                return False
            run_text = (
                run[0].text if len(run) == 1 else "".join(seg.text for seg in run)
            )
            spans, run_width = split_graphemes(run_text, unicode_version)
            if line_length + run_width < length:
                new_line.extend(run)
                line_length += run_width
                run.clear()
                non_empty_run.clear()
                return False
            if line_length + run_width == length:
                new_line.extend(run)
                run.clear()
                non_empty_run.clear()
                return True

            remaining = length - line_length
            consumed = 0
            cut_end = 0
            straddle_offset: int | None = None
            for g_start, g_end, g_width in spans:
                if consumed + g_width <= remaining:
                    consumed += g_width
                    cut_end = g_end
                else:
                    if consumed < remaining:
                        straddle_offset = g_start
                    break

            seg_ranges: list[tuple[int, int, Segment]] = []
            offset = 0
            for seg in run:
                seg_end = offset + len(seg.text)
                seg_ranges.append((offset, seg_end, seg))
                offset = seg_end

            trailing_source = (
                _segment_at_offset(seg_ranges, straddle_offset)
                if straddle_offset is not None
                else None
            )
            new_line.extend(
                _slice_run_segments(
                    seg_ranges,
                    0,
                    cut_end,
                    trailing_space=trailing_source,
                    segment_cls=cls,
                )
            )
            run.clear()
            non_empty_run.clear()
            return True

        for segment in line:
            text, _style, control = segment
            if control is not None:
                if _flush_run():
                    return new_line
                if pending_empty:
                    new_line.extend(pending_empty)
                    pending_empty.clear()
                new_line.append(segment)
            elif not text:
                pending_empty.append(segment)
            elif non_empty_run and _run_has_cross_segment_grapheme(
                non_empty_run, text, unicode_version
            ):
                if pending_empty:
                    run.extend(pending_empty)
                    pending_empty.clear()
                run.append(segment)
                non_empty_run.append(segment)
            else:
                if _flush_run():
                    return new_line
                if pending_empty:
                    new_line.extend(pending_empty)
                    pending_empty.clear()
                run.append(segment)
                non_empty_run.append(segment)

        if not _flush_run() and pending_empty:
            new_line.extend(pending_empty)
        return new_line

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
            _cross_segment, unicode_version = _line_has_cross_segment_grapheme(
                line, unicode_version
            )
        if _cross_segment:
            if unicode_version is None:
                unicode_version = _resolve_version("auto")
            return (
                cls._crop_line_cross_segment(line, length, unicode_version),
                unicode_version,
            )

        _cell_len = cell_len
        _single_cells = _SINGLE_CELLS
        _is_single_cell = _is_single_cell_widths
        new_line: list[Segment] = []
        append = new_line.append
        line_length = 0
        for segment in line:
            text, segment_style, control = segment
            if control is not None:
                append(segment)
                continue
            if text.isascii() and text.isprintable():
                segment_length = len(text)
                if line_length + segment_length < length:
                    append(segment)
                    line_length += segment_length
                else:
                    remaining = length - line_length
                    append(
                        cls(
                            text[:remaining] if remaining > 0 else "",
                            segment_style,
                        )
                    )
                    break
            elif len(text) == 1 and text in _single_cells:
                if line_length + 1 < length:
                    append(segment)
                    line_length += 1
                else:
                    append(
                        cls(
                            text if length - line_length > 0 else "",
                            segment_style,
                        )
                    )
                    break
            elif _is_single_cell(text):
                segment_length = len(text)
                if line_length + segment_length < length:
                    append(segment)
                    line_length += segment_length
                else:
                    remaining = length - line_length
                    append(
                        cls(
                            text[:remaining] if remaining > 0 else "",
                            segment_style,
                        )
                    )
                    break
            else:
                if unicode_version is None:
                    unicode_version = _resolve_version("auto")
                segment_length = _cell_len(text, unicode_version)
                if line_length + segment_length < length:
                    append(segment)
                    line_length += segment_length
                else:
                    append(
                        cls(
                            set_cell_size(text, length - line_length, unicode_version),
                            segment_style,
                        )
                    )
                    break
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
        line: list[Segment] = []
        append = line.append
        new_line_segment = cls("\n")

        if (
            cls is not Segment
            or Segment.__dict__["adjust_line_length"] is not _SEGMENT_ADJUST_LINE_LENGTH
        ):
            for base in cls.__mro__:
                if "adjust_line_length" in base.__dict__:
                    if (
                        base.__dict__["adjust_line_length"]
                        is not _SEGMENT_ADJUST_LINE_LENGTH
                    ):
                        adjust_line_length = cls.adjust_line_length
                        for segment in segments:
                            if "\n" in segment.text and segment.control is None:
                                text, segment_style, _ = segment
                                while text:
                                    _text, new_line, text = text.partition("\n")
                                    if _text:
                                        append(cls(_text, segment_style))
                                    if new_line:
                                        cropped_line = adjust_line_length(
                                            line, length, style=style, pad=pad
                                        )
                                        if include_new_lines:
                                            cropped_line.append(new_line_segment)
                                        yield cropped_line
                                        line.clear()
                            else:
                                append(segment)
                        if line:
                            yield adjust_line_length(line, length, style=style, pad=pad)
                        return
                    break

        _cell_len = cell_len
        _single_cells = _SINGLE_CELLS
        _is_single_cell = _is_single_cell_widths
        unicode_version: str | None = None
        line_length = 0
        prev_text = ""
        prev_ends_zwj = False
        has_cross_segment = False

        for segment in segments:
            text, segment_style, control = segment
            if control is not None:
                append(segment)
                prev_text = ""
                prev_ends_zwj = False
            elif text.isascii() and text.isprintable():
                append(segment)
                if text:
                    if prev_ends_zwj:
                        has_cross_segment = True
                        prev_ends_zwj = False
                    prev_text = text
                    if not has_cross_segment:
                        line_length += len(text)
            elif text == "\n":
                if has_cross_segment:
                    if unicode_version is None:
                        unicode_version = _resolve_version("auto")
                    line_length = _measure_line_runs(line, unicode_version)
                if line_length < length:
                    if pad:
                        append(cls(" " * (length - line_length), style))
                elif line_length > length:
                    line, unicode_version = cls._crop_line(
                        line,
                        length,
                        unicode_version,
                        True if has_cross_segment else None,
                    )
                if include_new_lines:
                    line.append(new_line_segment)
                yield line
                line = []
                append = line.append
                line_length = 0
                prev_text = ""
                prev_ends_zwj = False
                has_cross_segment = False
            elif len(text) == 1 and text in _single_cells:
                append(segment)
                if prev_ends_zwj:
                    has_cross_segment = True
                    prev_ends_zwj = False
                prev_text = text
                if not has_cross_segment:
                    line_length += 1
            elif "\n" in text:
                while text:
                    _text, new_line, text = text.partition("\n")
                    if _text:
                        append(cls(_text, segment_style))
                        if not has_cross_segment and line_length <= length:
                            if _text.isascii() and _text.isprintable():
                                if prev_ends_zwj:
                                    has_cross_segment = True
                                    prev_ends_zwj = False
                                else:
                                    line_length += len(_text)
                                prev_text = _text
                            elif len(_text) == 1 and _text in _single_cells:
                                if prev_ends_zwj:
                                    has_cross_segment = True
                                    prev_ends_zwj = False
                                else:
                                    line_length += 1
                                prev_text = _text
                            elif _is_single_cell(_text):
                                if prev_ends_zwj:
                                    has_cross_segment = True
                                    prev_ends_zwj = False
                                else:
                                    line_length += len(_text)
                                prev_text = _text
                            else:
                                if unicode_version is None:
                                    unicode_version = _resolve_version("auto")
                                if prev_text and _has_cross_segment_grapheme(
                                    prev_text, _text, unicode_version
                                ):
                                    has_cross_segment = True
                                else:
                                    line_length += _cell_len(_text, unicode_version)
                                prev_text = _text
                                prev_ends_zwj = _text[-1] == "\u200d"
                    if new_line:
                        if has_cross_segment:
                            if unicode_version is None:
                                unicode_version = _resolve_version("auto")
                            line_length = _measure_line_runs(line, unicode_version)
                        if line_length < length:
                            if pad:
                                append(cls(" " * (length - line_length), style))
                        elif line_length > length:
                            line, unicode_version = cls._crop_line(
                                line,
                                length,
                                unicode_version,
                                True if has_cross_segment else None,
                            )
                        if include_new_lines:
                            line.append(new_line_segment)
                        yield line
                        line = []
                        append = line.append
                        line_length = 0
                        prev_text = ""
                        prev_ends_zwj = False
                        has_cross_segment = False
            else:
                append(segment)
                if not has_cross_segment and line_length <= length:
                    if _is_single_cell(text):
                        if prev_ends_zwj:
                            has_cross_segment = True
                            prev_ends_zwj = False
                        else:
                            line_length += len(text)
                        prev_text = text
                    else:
                        if unicode_version is None:
                            unicode_version = _resolve_version("auto")
                        if prev_text and _has_cross_segment_grapheme(
                            prev_text, text, unicode_version
                        ):
                            has_cross_segment = True
                        else:
                            line_length += _cell_len(text, unicode_version)
                        prev_text = text
                        prev_ends_zwj = text[-1] == "\u200d"
        if line:
            if has_cross_segment:
                if unicode_version is None:
                    unicode_version = _resolve_version("auto")
                line_length = _measure_line_runs(line, unicode_version)
            if line_length < length:
                if pad:
                    append(cls(" " * (length - line_length), style))
            elif line_length > length:
                line, unicode_version = cls._crop_line(
                    line,
                    length,
                    unicode_version,
                    True if has_cross_segment else None,
                )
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
        _cell_len = cell_len
        _single_cells = _SINGLE_CELLS
        _is_single_cell = _is_single_cell_widths
        unicode_version: str | None = None
        line_length = 0
        prev_text = ""
        prev_ends_zwj = False
        has_cross_segment = False
        for text, _style, control in line:
            if control is not None:
                prev_text = ""
                prev_ends_zwj = False
                continue
            if not text:
                continue
            if text.isascii() and text.isprintable():
                if prev_ends_zwj:
                    has_cross_segment = True
                    break
                line_length += len(text)
                prev_text = text
            elif len(text) == 1 and text in _single_cells:
                if prev_ends_zwj:
                    has_cross_segment = True
                    break
                line_length += 1
                prev_text = text
            elif _is_single_cell(text):
                if prev_ends_zwj:
                    has_cross_segment = True
                    break
                line_length += len(text)
                prev_text = text
            else:
                if unicode_version is None:
                    unicode_version = _resolve_version("auto")
                if prev_text and _has_cross_segment_grapheme(
                    prev_text, text, unicode_version
                ):
                    has_cross_segment = True
                    break
                line_length += _cell_len(text, unicode_version)
                prev_text = text
                prev_ends_zwj = text[-1] == "\u200d"

        if has_cross_segment:
            if unicode_version is None:
                unicode_version = _resolve_version("auto")
            line_length = _measure_line_runs(line, unicode_version)

        new_line: list[Segment]

        if line_length < length:
            if pad:
                new_line = line + [cls(" " * (length - line_length), style)]
            else:
                new_line = line[:]
        elif line_length > length:
            new_line, _ = cls._crop_line(
                line, length, unicode_version, has_cross_segment
            )
        else:
            new_line = line[:]
        return new_line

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
        _cell_len = cell_len
        _single_cells = _SINGLE_CELLS
        _is_single_cell = _is_single_cell_widths
        unicode_version: str | None = None
        line_length = 0
        prev_text = ""
        prev_ends_zwj = False
        for text, _style, control in line:
            if control is not None:
                prev_text = ""
                prev_ends_zwj = False
                continue
            if not text:
                continue
            if text.isascii() and text.isprintable():
                if prev_ends_zwj:
                    if unicode_version is None:
                        unicode_version = _resolve_version("auto")
                    return _measure_line_runs(line, unicode_version)
                line_length += len(text)
                prev_text = text
            elif len(text) == 1 and text in _single_cells:
                if prev_ends_zwj:
                    if unicode_version is None:
                        unicode_version = _resolve_version("auto")
                    return _measure_line_runs(line, unicode_version)
                line_length += 1
                prev_text = text
            elif _is_single_cell(text):
                if prev_ends_zwj:
                    if unicode_version is None:
                        unicode_version = _resolve_version("auto")
                    return _measure_line_runs(line, unicode_version)
                line_length += len(text)
                prev_text = text
            else:
                if unicode_version is None:
                    unicode_version = _resolve_version("auto")
                if prev_text and _has_cross_segment_grapheme(
                    prev_text, text, unicode_version
                ):
                    return _measure_line_runs(line, unicode_version)
                line_length += _cell_len(text, unicode_version)
                prev_text = text
                prev_ends_zwj = text[-1] == "\u200d"
        return line_length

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
            blank = (
                [cls(" " * width + "\n", style)]
                if new_lines
                else [cls(" " * width, style)]
            )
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
        lines = lines[:height]
        blank = cls(" " * width + "\n", style) if new_lines else cls(" " * width, style)
        lines = lines + [[blank]] * extra_lines
        return lines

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
        lines = lines[:height]
        blank = cls(" " * width + "\n", style) if new_lines else cls(" " * width, style)
        lines = [[blank]] * extra_lines + lines
        return lines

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
        lines = lines[:height]
        blank = cls(" " * width + "\n", style) if new_lines else cls(" " * width, style)
        top_lines = extra_lines // 2
        bottom_lines = extra_lines - top_lines
        lines = [[blank]] * top_lines + lines + [[blank]] * bottom_lines
        return lines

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
            if (
                last_segment.style == segment.style
                and last_segment.control is None
                and segment.control is None
            ):
                last_segment = _Segment(
                    last_segment.text + segment.text, last_segment.style
                )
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
                text, style, _control = segment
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

        cache: dict[Style, Style] = {}
        for text, style, control in segments:
            if style:
                colorless_style = cache.get(style)
                if colorless_style is None:
                    colorless_style = style.without_color
                    cache[style] = colorless_style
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
        split_segments: list["Segment"] = []
        add_segment = split_segments.append

        iter_cuts = iter(cuts)

        while True:
            cut = next(iter_cuts, -1)
            if cut == -1:
                return
            if cut != 0:
                break
            yield []
        pos = 0

        segments_clear = split_segments.clear
        segments_copy = split_segments.copy

        _cell_len = cached_cell_len
        _single_cells = _SINGLE_CELLS
        iter_segments = iter(segments)
        pending: Segment | None = None
        unicode_version: str | None = None

        while True:
            if pending is not None:
                segment = pending
                pending = None
            else:
                try:
                    segment = next(iter_segments)
                except StopIteration:
                    break

            text, _style, control = segment
            if not text:
                continue

            run: list[Segment] | None = None
            if control is None:
                while True:
                    try:
                        next_segment = next(iter_segments)
                    except StopIteration:
                        break
                    next_text, _next_style, next_control = next_segment
                    if next_control is not None:
                        if next_text:
                            pending = next_segment
                        break
                    if not next_text:
                        continue
                    prev_text = run[-1].text if run is not None else text
                    if prev_text[-1] == "\u200d":
                        attaches = True
                    else:
                        next_first = next_text[0]
                        if (
                            next_first.isascii() and next_first.isprintable()
                        ) or next_first in _single_cells:
                            attaches = False
                        else:
                            if unicode_version is None:
                                unicode_version = _resolve_version("auto")
                            if run is None:
                                attaches = _has_cross_segment_grapheme(
                                    prev_text, next_text, unicode_version
                                )
                            else:
                                attaches = _run_has_cross_segment_grapheme(
                                    run, next_text, unicode_version
                                )
                    if attaches:
                        if run is None:
                            run = [segment, next_segment]
                        else:
                            run.append(next_segment)
                    else:
                        pending = next_segment
                        break

            if run is None:
                while text:
                    end_pos = pos if control is not None else pos + _cell_len(text)
                    if end_pos < cut:
                        add_segment(segment)
                        pos = end_pos
                        break

                    if end_pos == cut:
                        add_segment(segment)
                        yield segments_copy()
                        segments_clear()
                        pos = end_pos

                        cut = next(iter_cuts, -1)
                        if cut == -1:
                            if split_segments:
                                yield segments_copy()
                            return

                        break

                    else:
                        before, segment = segment.split_cells(cut - pos)
                        text, _style, control = segment
                        add_segment(before)
                        yield segments_copy()
                        segments_clear()
                        pos = cut

                    cut = next(iter_cuts, -1)
                    if cut == -1:
                        if split_segments:
                            yield segments_copy()
                        return
            else:
                if unicode_version is None:
                    unicode_version = _resolve_version("auto")
                run_text = "".join(seg.text for seg in run)
                spans, remaining_width = split_graphemes(run_text, unicode_version)
                seg_ranges: list[tuple[int, int, Segment]] = []
                offset = 0
                for seg in run:
                    seg_end = offset + len(seg.text)
                    seg_ranges.append((offset, seg_end, seg))
                    offset = seg_end

                span_idx = 0
                span_count = len(spans)
                leading_space: tuple[Segment, Segment] | None = None

                while span_idx < span_count or leading_space is not None:
                    end_pos = pos + remaining_width
                    if end_pos < cut:
                        if span_idx == 0 and leading_space is None:
                            split_segments.extend(run)
                        else:
                            slice_start = (
                                spans[span_idx][0] if span_idx < span_count else offset
                            )
                            split_segments.extend(
                                _slice_run_segments(
                                    seg_ranges,
                                    slice_start,
                                    offset,
                                    leading_space=leading_space,
                                )
                            )
                        pos = end_pos
                        break

                    if end_pos == cut:
                        if span_idx == 0 and leading_space is None:
                            split_segments.extend(run)
                        else:
                            slice_start = (
                                spans[span_idx][0] if span_idx < span_count else offset
                            )
                            split_segments.extend(
                                _slice_run_segments(
                                    seg_ranges,
                                    slice_start,
                                    offset,
                                    leading_space=leading_space,
                                )
                            )
                        yield segments_copy()
                        segments_clear()
                        pos = end_pos

                        cut = next(iter_cuts, -1)
                        if cut == -1:
                            if split_segments:
                                yield segments_copy()
                            return

                        break

                    target = cut - pos
                    if target <= 0:
                        if leading_space is not None:
                            ref_seg = leading_space[1]
                        else:
                            ref_seg = _segment_at_offset(seg_ranges, spans[span_idx][0])
                        add_segment(type(ref_seg)("", ref_seg.style))
                        yield segments_copy()
                        segments_clear()
                        pos = cut
                    else:
                        consumed = 0
                        next_leading_space: tuple[Segment, Segment] | None = None
                        trailing_source: Segment | None = None
                        cur_leading = leading_space
                        if cur_leading is not None:
                            consumed = 1
                            leading_space = None

                        slice_start = (
                            spans[span_idx][0] if span_idx < span_count else offset
                        )
                        slice_end = slice_start

                        while span_idx < span_count:
                            g_start, g_end, g_width = spans[span_idx]
                            if consumed + g_width <= target:
                                consumed += g_width
                                slice_end = g_end
                                span_idx += 1
                                if consumed == target:
                                    break
                            else:
                                if consumed < target:
                                    straddle_seg = _segment_at_offset(
                                        seg_ranges, g_start
                                    )
                                    trailing_source = straddle_seg
                                    next_leading_space = (
                                        type(straddle_seg)(" ", straddle_seg.style),
                                        straddle_seg,
                                    )
                                    span_idx += 1
                                break

                        split_segments.extend(
                            _slice_run_segments(
                                seg_ranges,
                                slice_start,
                                slice_end,
                                leading_space=cur_leading,
                                trailing_space=trailing_source,
                            )
                        )
                        yield segments_copy()
                        segments_clear()
                        pos = cut
                        remaining_width -= target
                        leading_space = next_leading_space

                    cut = next(iter_cuts, -1)
                    if cut == -1:
                        if split_segments:
                            yield segments_copy()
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
