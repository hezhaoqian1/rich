from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .console import (
        Console,
        ConsoleOptions,
        RenderableType,
        RenderResult,
    )

from .jupyter import JupyterMixin
from .measure import Measurement
from .segment import Segment
from .style import Style

PaddingDimensions = int | tuple[int] | tuple[int, int] | tuple[int, int, int, int]


class Padding(JupyterMixin):
    """Draw space around content.

    Example:
        >>> print(Padding("Hello", (2, 4), style="on blue"))

    Args:
        renderable (RenderableType): String or other renderable.
        pad (int | tuple[int]): Padding for top, right, bottom, and left borders.
            May be specified with 1, 2, or 4 integers (CSS style).
        style (str | Style, optional): Style for padding characters. Defaults to "none".
        expand (bool, optional): Expand padding to fit available width. Defaults to True.
    """

    def __init__(
        self,
        renderable: "RenderableType",
        pad: "PaddingDimensions" = (0, 0, 0, 0),
        *,
        style: str | Style = "none",
        expand: bool = True,
    ):
        self.renderable = renderable
        self.top, self.right, self.bottom, self.left = self.unpack(pad)
        self.style = style
        self.expand = expand

    @classmethod
    def indent(cls, renderable: "RenderableType", level: int) -> "Padding":
        """Make padding instance to render an indent.

        Args:
            renderable (RenderableType): String or other renderable.
            level (int): Number of characters to indent.

        Returns:
            Padding: A Padding instance.
        """

        return Padding(renderable, pad=(0, 0, 0, level), expand=False)

    @staticmethod
    def unpack(pad: "PaddingDimensions") -> tuple[int, int, int, int]:
        """Unpack padding specified in CSS style."""
        if isinstance(pad, int):
            _pad = max(0, pad)
            return (_pad, _pad, _pad, _pad)
        if len(pad) == 1:
            _pad = max(0, pad[0])
            return (_pad, _pad, _pad, _pad)
        if len(pad) == 2:
            pad_top, pad_right = pad
            pad_top = max(0, pad_top)
            pad_right = max(0, pad_right)
            return (pad_top, pad_right, pad_top, pad_right)
        if len(pad) == 4:
            top, right, bottom, left = pad
            return (max(0, top), max(0, right), max(0, bottom), max(0, left))
        raise ValueError(f"1, 2 or 4 integers required for padding; {len(pad)} given")

    def __repr__(self) -> str:
        return f"Padding({self.renderable!r}, ({self.top},{self.right},{self.bottom},{self.left}))"

    def __rich_console__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> "RenderResult":
        max_width = options.max_width
        if max_width < 1:
            return
        style = console.get_style(self.style)
        top = max(0, self.top)
        right = max(0, self.right)
        bottom = max(0, self.bottom)
        left = max(0, self.left)
        extra_width = left + right
        if self.expand or max_width <= extra_width:
            width = max_width
        else:
            width = min(
                Measurement.get(
                    console,
                    options.update_width(max_width - extra_width),
                    self.renderable,
                ).maximum
                + extra_width,
                max_width,
            )
        render_options = options.update_width(max(0, width - extra_width))
        if render_options.height is not None:
            target_height = max(0, render_options.height)
            render_options = render_options.update_height(
                height=max(0, target_height - top - bottom)
            )
            top_pad = min(top, target_height)
            bottom_pad = min(bottom, target_height - top_pad)
        else:
            top_pad = top
            bottom_pad = bottom
        has_link = bool(style and style._link)
        pad_style = None if has_link else style
        lines = console.render_lines(
            self.renderable, render_options, style=pad_style, pad=True
        )
        _Segment = Segment

        left_pad = min(left, width)
        right_pad = min(right, width - left_pad)
        left_segment = _Segment(" " * left_pad, pad_style) if left_pad else None
        new_line = _Segment.line()
        right_segments = (
            [_Segment(" " * right_pad, pad_style), new_line]
            if right_pad
            else [new_line]
        )
        if has_link:

            def _iter_linked() -> "Iterable[Segment]":
                linked_blank = (
                    ([_Segment(" " * width), new_line] if width else [new_line])
                    if top_pad or bottom_pad
                    else []
                )
                if top_pad:
                    yield from linked_blank * top_pad
                if left_segment:
                    for line in lines:
                        yield left_segment
                        yield from line
                        yield from right_segments
                else:
                    for line in lines:
                        yield from line
                        yield from right_segments
                if bottom_pad:
                    yield from linked_blank * bottom_pad

            for segment in _Segment.apply_style(_iter_linked(), style):
                yield (
                    new_line
                    if segment.text == "\n" and segment.control is None
                    else segment
                )
            return

        blank_line: list[Segment] | None = None
        if top_pad:
            blank_line = [_Segment(f'{" " * width}\n', style)]
            yield from blank_line * top_pad
        if left_segment:
            for line in lines:
                yield left_segment
                yield from line
                yield from right_segments
        else:
            for line in lines:
                yield from line
                yield from right_segments
        if bottom_pad:
            blank_line = blank_line or [_Segment(f'{" " * width}\n', style)]
            yield from blank_line * bottom_pad

    def __rich_measure__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> "Measurement":
        max_width = max(0, options.max_width)
        extra_width = max(0, self.left) + max(0, self.right)
        if max_width - extra_width < 1:
            return Measurement(max_width, max_width)
        measure_min, measure_max = Measurement.get(
            console,
            options.update_width(max_width - extra_width),
            self.renderable,
        )
        measurement = Measurement(measure_min + extra_width, measure_max + extra_width)
        measurement = measurement.with_maximum(max_width)
        return measurement


if __name__ == "__main__":  #  pragma: no cover
    from rich import print

    print(Padding("Hello, World", (2, 4), style="on blue"))
