from itertools import chain
from operator import itemgetter
from typing import Iterable

from .align import Align, AlignMethod
from .console import Console, ConsoleOptions, RenderableType, RenderResult
from .constrain import Constrain
from .jupyter import JupyterMixin
from .measure import Measurement
from .padding import Padding, PaddingDimensions
from .table import Table
from .text import TextType


class Columns(JupyterMixin):
    """Display renderables in neat columns.

    Args:
        renderables (Iterable[RenderableType]): Any number of Rich renderables (including str).
        width (int, optional): The desired width of the columns, or None to auto detect. Defaults to None.
        padding (PaddingDimensions, optional): Optional padding around cells. Defaults to (0, 1).
        expand (bool, optional): Expand columns to full width. Defaults to False.
        equal (bool, optional): Arrange in to equal sized columns. Defaults to False.
        column_first (bool, optional): Align items from top to bottom (rather than left to right). Defaults to False.
        right_to_left (bool, optional): Start column from right hand side. Defaults to False.
        align (str, optional): Align value ("left", "right", or "center") or None for default. Defaults to None.
        title (TextType, optional): Optional title for Columns.
    """

    def __init__(
        self,
        renderables: Iterable[RenderableType] | None = None,
        padding: PaddingDimensions = (0, 1),
        *,
        width: int | None = None,
        expand: bool = False,
        equal: bool = False,
        column_first: bool = False,
        right_to_left: bool = False,
        align: AlignMethod | None = None,
        title: TextType | None = None,
    ) -> None:
        self.renderables = list(renderables or [])
        self.width = width
        self.padding = padding
        self.expand = expand
        self.equal = equal
        self.column_first = column_first
        self.right_to_left = right_to_left
        self.align: AlignMethod | None = align
        self.title = title

    def add_renderable(self, renderable: RenderableType) -> None:
        """Add a renderable to the columns.

        Args:
            renderable (RenderableType): Any renderable object.
        """
        self.renderables.append(renderable)

    def _build_table(
        self, console: Console, options: ConsoleOptions
    ) -> tuple[Table, int, int] | None:
        render_str = console.render_str
        renderables: list[RenderableType] = [
            (
                render_str(
                    renderable, markup=options.markup, highlight=options.highlight
                )
                if isinstance(renderable, str)
                else renderable
            )
            for renderable in self.renderables
        ]
        if not renderables:
            return None
        _top, right, _bottom, left = Padding.unpack(self.padding)
        pad_right = max(0, right)
        pad_left = max(0, left)
        first_pad = pad_right
        mid_pad = max(pad_left, pad_right)
        last_pad = max(0, pad_left - pad_right)
        max_width = options.max_width
        item_count = len(renderables)
        column_count = item_count
        right_to_left = self.right_to_left

        get_measurement = Measurement.get
        renderable_widths = [
            get_measurement(console, options, renderable).maximum
            for renderable in renderables
        ]
        equal_width = max(renderable_widths) if self.equal else 0

        def uniform_total_width(num_cols: int, col_width: int) -> int:
            if num_cols <= 1:
                return max(1, col_width)
            return (
                max(1, col_width + first_pad)
                + max(1, col_width + last_pad)
                + (num_cols - 2) * max(1, col_width + mid_pad)
            )

        def max_uniform_columns(col_width: int) -> int:
            if max_width <= 0:
                return 1
            first_w = max(1, col_width + first_pad)
            last_w = max(1, col_width + last_pad)
            if max_width < first_w + last_w:
                return 1
            mid_w = max(1, col_width + mid_pad)
            return 2 + (max_width - first_w - last_w) // mid_w

        def column_pads(num_cols: int) -> list[int]:
            if num_cols <= 1:
                return [0]
            if right_to_left:
                return [last_pad] + [mid_pad] * (num_cols - 2) + [first_pad]
            return [first_pad] + [mid_pad] * (num_cols - 2) + [last_pad]

        def iter_renderables(
            column_count: int,
        ) -> Iterable[tuple[int, RenderableType | None]]:
            if self.column_first:
                width_renderables = list(zip(renderable_widths, renderables))

                column_lengths: list[int] = [item_count // column_count] * column_count
                for col_no in range(item_count % column_count):
                    column_lengths[col_no] += 1

                row_count = (item_count + column_count - 1) // column_count
                cells = [[-1] * column_count for _ in range(row_count)]
                row = col = 0
                for index in range(item_count):
                    cells[row][col] = index
                    column_lengths[col] -= 1
                    if column_lengths[col]:
                        row += 1
                    else:
                        col += 1
                        row = 0
                for index in chain.from_iterable(cells):
                    if index == -1:
                        break
                    yield width_renderables[index]
            else:
                yield from zip(renderable_widths, renderables)
            # Pad odd elements with spaces
            if item_count % column_count:
                for _ in range(column_count - (item_count % column_count)):
                    yield 0, None

        table = Table.grid(padding=self.padding, collapse_padding=True, pad_edge=False)
        table.expand = self.expand
        table.title = self.title

        floor_total = 0
        zero_cols = 0
        if self.width is not None:
            col_width = max(0, self.width)
            column_count = min(item_count, max_uniform_columns(col_width))
            for _ in range(column_count):
                table.add_column(width=col_width)
            floor_total = uniform_total_width(column_count, col_width)
            if col_width == 0:
                zero_cols = sum(1 for pad in column_pads(column_count) if pad == 0)
        elif self.equal:
            column_count = min(item_count, max_uniform_columns(equal_width))
            floor_total = uniform_total_width(column_count, equal_width)
            col_pads = column_pads(column_count)
            if column_count == 1:
                zero_cols = 1 if equal_width == 0 else 0
            elif equal_width == 0:
                zero_cols = sum(1 for pad in col_pads if pad == 0)
            elif any(pad == 0 for pad in col_pads) and not all(renderable_widths):
                col_widths = [0] * column_count
                column_no = 0
                for renderable_width, _ in iter_renderables(column_count):
                    if renderable_width > col_widths[column_no]:
                        col_widths[column_no] = renderable_width
                    column_no = (column_no + 1) % column_count
                zero_cols = sum(
                    1
                    for width_val, pad in zip(col_widths, col_pads)
                    if width_val + pad == 0
                )
        else:
            if max_width <= 0:
                column_count = 1
            else:
                column_count = min(item_count, max_uniform_columns(0))
                if not self.column_first and column_count > 1:
                    row0_sum = 0
                    for idx in range(column_count):
                        row0_sum += renderable_widths[idx]
                        if max(idx + 1, row0_sum + mid_pad * idx) > max_width:
                            column_count = max(1, idx)
                            break
                while column_count > 1:
                    col_pads = column_pads(column_count)
                    col_widths = [0] * column_count
                    total_width = sum(max(1, pad) for pad in col_pads)
                    column_no = 0
                    for renderable_width, _ in iter_renderables(column_count):
                        prev_w = col_widths[column_no]
                        if renderable_width > prev_w:
                            pad = col_pads[column_no]
                            total_width += max(1, renderable_width + pad) - max(
                                1, prev_w + pad
                            )
                            col_widths[column_no] = renderable_width
                            if total_width > max_width:
                                column_count -= 1
                                break
                        column_no = (column_no + 1) % column_count
                    else:
                        floor_total = total_width
                        zero_cols = sum(
                            1
                            for width_val, pad in zip(col_widths, col_pads)
                            if width_val + pad == 0
                        )
                        break
            if column_count == 1:
                max_item_width = max(renderable_widths)
                floor_total = max(1, max_item_width)
                zero_cols = 1 if max_item_width == 0 else 0

        get_renderable = itemgetter(1)
        _renderables: list[RenderableType | None] = [
            get_renderable(_renderable)
            for _renderable in iter_renderables(column_count)
        ]
        if self.equal:
            _renderables = [
                (None if renderable is None else Constrain(renderable, equal_width))
                for renderable in _renderables
            ]
        if self.align:
            align = self.align
            _Align = Align
            _renderables = [
                None if renderable is None else _Align(renderable, align)
                for renderable in _renderables
            ]

        add_row = table.add_row
        for start in range(0, len(_renderables), column_count):
            row = _renderables[start : start + column_count]
            if right_to_left:
                row = row[::-1]
            add_row(*row)
        return table, floor_total, zero_cols

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        built = self._build_table(console, options)
        if built is not None:
            table, _, _ = built
            yield table

    def __rich_measure__(
        self, console: Console, options: ConsoleOptions
    ) -> Measurement:
        if not self.renderables or options.max_width <= 0:
            return Measurement(0, 0)
        built = self._build_table(console, options)
        if built is None:
            return Measurement(0, 0)
        table, floor_total, zero_cols = built
        measurement = Measurement.get(console, options, table)
        maximum = min(
            options.max_width,
            max(measurement.maximum + zero_cols, floor_total),
        )
        minimum = min(maximum, measurement.minimum + zero_cols)
        return Measurement(minimum, maximum)


if __name__ == "__main__":  # pragma: no cover
    import os

    console = Console()

    files = [f"{i} {s}" for i, s in enumerate(sorted(os.listdir()))]
    columns = Columns(files, padding=(0, 1), expand=False, equal=False)
    console.print(columns)
    console.rule()
    columns.column_first = True
    console.print(columns)
    columns.right_to_left = True
    console.rule()
    console.print(columns)
