from typing import TYPE_CHECKING

from .measure import Measurement
from .segment import Segment
from .style import StyleType

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .console import Console, ConsoleOptions, RenderResult, RenderableType


class Styled:
    """Apply a style to a renderable.

    Args:
        renderable (RenderableType): Any renderable.
        style (StyleType): A style to apply across the entire renderable.
    """

    def __init__(self, renderable: "RenderableType", style: "StyleType") -> None:
        self.renderable = renderable
        self.style = style

    def __rich_console__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> "RenderResult":
        style = console.get_style(self.style)
        rendered_segments = console.render(self.renderable, options)
        if not style._link:
            return Segment.apply_style(rendered_segments, style)
        new_line = Segment.line()

        def _iter_lines() -> "Iterable[Segment]":
            for line, add_new_line in Segment.split_lines_terminator(rendered_segments):
                yield from line
                if add_new_line:
                    yield new_line

        return (
            new_line if segment.text == "\n" and segment.control is None else segment
            for segment in Segment.apply_style(_iter_lines(), style)
        )

    def __rich_measure__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> Measurement:
        return Measurement.get(console, options, self.renderable)


if __name__ == "__main__":  # pragma: no cover
    from rich import print
    from rich.panel import Panel

    panel = Styled(Panel("hello"), "on blue")
    print(panel)
