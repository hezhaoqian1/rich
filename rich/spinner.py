from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from ._spinners import SPINNERS
from .cells import _is_single_cell_widths, cell_len
from .measure import Measurement
from .table import Table
from .text import Text

if TYPE_CHECKING:
    from .console import Console, ConsoleOptions, RenderableType, RenderResult
    from .style import StyleType

_ASCII_FRAMES: tuple[str, ...] = tuple(cast(list[str], SPINNERS["line"]["frames"]))


class Spinner:
    """A spinner animation.

    Args:
        name (str): Name of spinner (run python -m rich.spinner).
        text (RenderableType, optional): A renderable to display at the right of the spinner (str or Text typically). Defaults to "".
        style (StyleType, optional): Style for spinner animation. Defaults to None.
        speed (float, optional): Speed factor for animation. Defaults to 1.0.

    Raises:
        KeyError: If name isn't one of the supported spinner animations.
    """

    def __init__(
        self,
        name: str,
        text: "RenderableType" = "",
        *,
        style: "StyleType | None" = None,
        speed: float = 1.0,
    ) -> None:
        try:
            spinner = SPINNERS[name]
        except KeyError:
            raise KeyError(f"no spinner called {name!r}")
        self.text: "RenderableType | Text" = (
            Text.from_markup(text) if isinstance(text, str) else text
        )
        self.name = name
        self.frames = cast(list[str] | str, spinner["frames"])[:]
        self.interval = cast(float, spinner["interval"])
        self.start_time: float | None = None
        self.style = style
        self.speed = speed
        self.frame_no_offset: float = 0.0
        self._update_speed: float | None = None

    def _get_frames(self, ascii_only: bool) -> Sequence[str]:
        if ascii_only:
            frames = self.frames
            if (
                not frames.isascii()
                if isinstance(frames, str)
                else not all(frame.isascii() for frame in frames)
            ):
                return _ASCII_FRAMES
        return self.frames

    def __rich_console__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> "RenderResult":
        frames = self._get_frames(options.ascii_only)
        if frames is self.frames:
            yield self.render(console.get_time())
        else:
            yield self._render(console.get_time(), frames)

    def __rich_measure__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> Measurement:
        frames = self._get_frames(options.ascii_only)
        if not frames:
            frame_text = ""
        elif isinstance(frames, str) and _is_single_cell_widths(frames):
            frame_text = frames[0]
        else:
            frame_text = max(frames, key=cell_len)
        return Measurement.get(console, options, self._compose_frame(frame_text))

    def _compose_frame(self, frame_text: str) -> "RenderableType":
        """Compose a spinner frame with any configured text."""
        frame = Text(frame_text, style=self.style or "")
        if not self.text:
            return frame
        elif isinstance(self.text, Text):
            return Text.assemble(
                frame,
                " ",
                self.text,
                justify=self.text.justify,
                overflow=self.text.overflow,
                no_wrap=self.text.no_wrap,
                tab_size=8 if self.text.tab_size is None else self.text.tab_size,
            )
        elif isinstance(self.text, str):
            return Text.assemble(frame, " ", self.text)
        else:
            table = Table.grid(padding=1)
            table.add_row(frame, self.text)
            return table

    def _render(self, time: float, frames: Sequence[str]) -> "RenderableType":
        if self.start_time is None:
            self.start_time = time

        frame_no = ((time - self.start_time) * self.speed) / (
            self.interval / 1000.0
        ) + self.frame_no_offset
        frame_text = frames[int(frame_no) % len(frames)]

        if self._update_speed is not None:
            self.frame_no_offset = frame_no
            self.start_time = time
            self.speed = self._update_speed
            self._update_speed = None

        return self._compose_frame(frame_text)

    def render(self, time: float) -> "RenderableType":
        """Render the spinner for a given time.

        Args:
            time (float): Time in seconds.

        Returns:
            RenderableType: A renderable containing animation frame.
        """
        return self._render(time, self.frames)

    def update(
        self,
        *,
        text: "RenderableType | None" = None,
        style: "StyleType | None" = None,
        speed: float | None = None,
    ) -> None:
        """Updates attributes of a spinner after it has been started.

        Args:
            text (RenderableType | None, optional): A renderable to display at the right of the spinner (str or Text typically), or None for no change. Defaults to None.
            style (StyleType | None, optional): Style for spinner animation, or None for no change. Defaults to None.
            speed (float | None, optional): Speed factor for animation, or None for no change. Defaults to None.
        """
        if text is not None:
            self.text = Text.from_markup(text) if isinstance(text, str) else text
        if style is not None:
            self.style = style
        if speed is not None:
            self._update_speed = speed


if __name__ == "__main__":  # pragma: no cover
    from time import sleep

    from .console import Group
    from .live import Live

    all_spinners = Group(
        *[
            Spinner(spinner_name, text=Text(repr(spinner_name), style="green"))
            for spinner_name in sorted(SPINNERS.keys())
        ]
    )

    with Live(all_spinners, refresh_per_second=20) as live:
        while True:
            sleep(0.1)
