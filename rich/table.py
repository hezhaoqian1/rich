import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Iterable, NamedTuple, Sequence

from . import box, errors
from ._emoji_replace import _emoji_replace
from ._loop import loop_first_last
from ._pick import pick_bool
from ._ratio import ratio_distribute, ratio_reduce
from ._unicode_data import _resolve_version as _resolve_unicode_version
from .align import VerticalAlignMethod
from .cells import cell_len
from .highlighter import NullHighlighter
from .jupyter import JupyterMixin
from .measure import Measurement
from .padding import Padding, PaddingDimensions
from .protocol import is_renderable
from .segment import Segment
from .style import Style, StyleType
from .text import Text, TextType

if TYPE_CHECKING:
    from .console import (
        Console,
        ConsoleOptions,
        HighlighterType,
        JustifyMethod,
        OverflowMethod,
        RenderableType,
        RenderResult,
    )

_PLAIN_MEASURE_EXCLUDE_RE = re.compile(r"[\x07-\x0d\x1c-\x1e\x85\u2028\u2029]")
_POSSIBLE_MARKUP_RE = re.compile(r"\\\[|\[[a-z#/@][^[\]]*]")


@dataclass
class Column:
    """Defines a column within a ~Table.

    Args:
        title (str | Text, optional): The title of the table rendered at the top. Defaults to None.
        caption (str | Text, optional): The table caption rendered below. Defaults to None.
        width (int, optional): The width in characters of the table, or ``None`` to automatically fit. Defaults to None.
        min_width (int | None, optional): The minimum width of the table, or ``None`` for no minimum. Defaults to None.
        box (box.Box, optional): One of the constants in box.py used to draw the edges (see :ref:`appendix_box`), or ``None`` for no box lines. Defaults to box.HEAVY_HEAD.
        safe_box (bool | None, optional): Disable box characters that don't display on windows legacy terminal with *raster* fonts. Defaults to True.
        padding (PaddingDimensions, optional): Padding for cells (top, right, bottom, left). Defaults to (0, 1).
        collapse_padding (bool, optional): Enable collapsing of padding around cells. Defaults to False.
        pad_edge (bool, optional): Enable padding of edge cells. Defaults to True.
        show_header (bool, optional): Show a header row. Defaults to True.
        show_footer (bool, optional): Show a footer row. Defaults to False.
        show_edge (bool, optional): Draw a box around the outside of the table. Defaults to True.
        show_lines (bool, optional): Draw lines between every row. Defaults to False.
        leading (int, optional): Number of blank lines between rows (precludes ``show_lines``). Defaults to 0.
        style (str | Style, optional): Default style for the table. Defaults to "none".
        row_styles (list[Union, str], optional): Optional list of row styles, if more than one style is given then the styles will alternate. Defaults to None.
        header_style (str | Style, optional): Style of the header. Defaults to "table.header".
        footer_style (str | Style, optional): Style of the footer. Defaults to "table.footer".
        border_style (str | Style, optional): Style of the border. Defaults to None.
        title_style (str | Style, optional): Style of the title. Defaults to None.
        caption_style (str | Style, optional): Style of the caption. Defaults to None.
        title_justify (str, optional): Justify method for title. Defaults to "center".
        caption_justify (str, optional): Justify method for caption. Defaults to "center".
        highlight (bool, optional): Highlight cell contents (if str). Defaults to False.
    """

    header: "RenderableType" = ""
    """RenderableType: Renderable for the header (typically a string)"""

    footer: "RenderableType" = ""
    """RenderableType: Renderable for the footer (typically a string)"""

    header_style: StyleType = ""
    """StyleType: The style of the header."""

    footer_style: StyleType = ""
    """StyleType: The style of the footer."""

    style: StyleType = ""
    """StyleType: The style of the column."""

    justify: "JustifyMethod" = "left"
    """str: How to justify text within the column ("left", "center", "right", or "full")"""

    vertical: "VerticalAlignMethod" = "top"
    """str: How to vertically align content ("top", "middle", or "bottom")"""

    overflow: "OverflowMethod" = "ellipsis"
    """str: Overflow method."""

    width: int | None = None
    """int | None: Width of the column, or ``None`` (default) to auto calculate width."""

    min_width: int | None = None
    """int | None: Minimum width of column, or ``None`` for no minimum. Defaults to None."""

    max_width: int | None = None
    """int | None: Maximum width of column, or ``None`` for no maximum. Defaults to None."""

    ratio: int | None = None
    """int | None: Ratio to use when calculating column width, or ``None`` (default) to adapt to column contents."""

    no_wrap: bool = False
    """bool: Prevent wrapping of text within the column. Defaults to ``False``."""

    highlight: bool = False
    """bool: Apply highlighter to column. Defaults to ``False``."""

    _index: int = 0
    """Index of column."""

    _cells: list["RenderableType"] = field(default_factory=list)

    def copy(self) -> "Column":
        """Return a copy of this Column."""
        return replace(self, _cells=[])

    @property
    def cells(self) -> Iterable["RenderableType"]:
        """Get all cells in the column, not including header."""
        yield from self._cells

    @property
    def flexible(self) -> bool:
        """Check if this column is flexible."""
        return self.ratio is not None


@dataclass
class Row:
    """Information regarding a row."""

    style: StyleType | None = None
    """Style to apply to row."""

    end_section: bool = False
    """Indicated end of section, which will force a line beneath the row."""


class _Cell(NamedTuple):
    """A single cell in a table."""

    style: StyleType
    """Style to apply to cell."""
    renderable: "RenderableType"
    """Cell renderable."""
    vertical: VerticalAlignMethod
    """Cell vertical alignment."""


class _ColumnRenderSpec(NamedTuple):
    """Precomputed per-column rendering parameters for Table._render."""

    width: int
    column: Column
    cells: list["RenderableType"]
    options: "ConsoleOptions"
    header_style: Style
    cell_style: Style
    footer_style: Style
    pad_left: int
    pad_right: int
    inner_width: int
    left_spaces: str
    right_spaces: str
    width_spaces: str
    left_seg: Segment | None
    right_seg: Segment | None
    blank_line: list[Segment]
    can_plain_str: bool
    plain_justify: "JustifyMethod"
    col_justify: "JustifyMethod"
    col_overflow: "OverflowMethod"
    col_no_wrap: bool


class Table(JupyterMixin):
    """A console renderable to draw a table.

    Args:
        *headers (Column | str): Column headers, either as a string, or :class:`~rich.table.Column` instance.
        title (str | Text, optional): The title of the table rendered at the top. Defaults to None.
        caption (str | Text, optional): The table caption rendered below. Defaults to None.
        width (int, optional): The width in characters of the table, or ``None`` to automatically fit. Defaults to None.
        min_width (int | None, optional): The minimum width of the table, or ``None`` for no minimum. Defaults to None.
        box (box.Box, optional): One of the constants in box.py used to draw the edges (see :ref:`appendix_box`), or ``None`` for no box lines. Defaults to box.HEAVY_HEAD.
        safe_box (bool | None, optional): Disable box characters that don't display on windows legacy terminal with *raster* fonts. Defaults to True.
        padding (PaddingDimensions, optional): Padding for cells (top, right, bottom, left). Defaults to (0, 1).
        collapse_padding (bool, optional): Enable collapsing of padding around cells. Defaults to False.
        pad_edge (bool, optional): Enable padding of edge cells. Defaults to True.
        expand (bool, optional): Expand the table to fit the available space if ``True``, otherwise the table width will be auto-calculated. Defaults to False.
        show_header (bool, optional): Show a header row. Defaults to True.
        show_footer (bool, optional): Show a footer row. Defaults to False.
        show_edge (bool, optional): Draw a box around the outside of the table. Defaults to True.
        show_lines (bool, optional): Draw lines between every row. Defaults to False.
        leading (int, optional): Number of blank lines between rows (precludes ``show_lines``). Defaults to 0.
        style (str | Style, optional): Default style for the table. Defaults to "none".
        row_styles (list[Union, str], optional): Optional list of row styles, if more than one style is given then the styles will alternate. Defaults to None.
        header_style (str | Style, optional): Style of the header. Defaults to "table.header".
        footer_style (str | Style, optional): Style of the footer. Defaults to "table.footer".
        border_style (str | Style, optional): Style of the border. Defaults to None.
        title_style (str | Style, optional): Style of the title. Defaults to None.
        caption_style (str | Style, optional): Style of the caption. Defaults to None.
        title_justify (str, optional): Justify method for title. Defaults to "center".
        caption_justify (str, optional): Justify method for caption. Defaults to "center".
        highlight (bool, optional): Highlight cell contents (if str). Defaults to False.
    """

    columns: list[Column]
    rows: list[Row]

    def __init__(
        self,
        *headers: Column | str,
        title: TextType | None = None,
        caption: TextType | None = None,
        width: int | None = None,
        min_width: int | None = None,
        box: box.Box | None = box.HEAVY_HEAD,
        safe_box: bool | None = None,
        padding: PaddingDimensions = (0, 1),
        collapse_padding: bool = False,
        pad_edge: bool = True,
        expand: bool = False,
        show_header: bool = True,
        show_footer: bool = False,
        show_edge: bool = True,
        show_lines: bool = False,
        leading: int = 0,
        style: StyleType = "none",
        row_styles: Iterable[StyleType] | None = None,
        header_style: StyleType | None = "table.header",
        footer_style: StyleType | None = "table.footer",
        border_style: StyleType | None = None,
        title_style: StyleType | None = None,
        caption_style: StyleType | None = None,
        title_justify: "JustifyMethod" = "center",
        caption_justify: "JustifyMethod" = "center",
        highlight: bool = False,
    ) -> None:
        self.columns: list[Column] = []
        self.rows: list[Row] = []
        self.title = title
        self.caption = caption
        self.width = width
        self.min_width = min_width
        self.box = box
        self.safe_box = safe_box
        self._padding = Padding.unpack(padding)
        self.pad_edge = pad_edge
        self._expand = expand
        self.show_header = show_header
        self.show_footer = show_footer
        self.show_edge = show_edge
        self.show_lines = show_lines
        self.leading = leading
        self.collapse_padding = collapse_padding
        self.style = style
        self.header_style = header_style or ""
        self.footer_style = footer_style or ""
        self.border_style = border_style
        self.title_style = title_style
        self.caption_style = caption_style
        self.title_justify: "JustifyMethod" = title_justify
        self.caption_justify: "JustifyMethod" = caption_justify
        self.highlight = highlight
        self.row_styles: Sequence[StyleType] = list(row_styles or [])
        append_column = self.columns.append
        for header in headers:
            if isinstance(header, str):
                self.add_column(header=header)
            else:
                header._index = len(self.columns)
                append_column(header)

    @classmethod
    def grid(
        cls,
        *headers: Column | str,
        padding: PaddingDimensions = 0,
        collapse_padding: bool = True,
        pad_edge: bool = False,
        expand: bool = False,
    ) -> "Table":
        """Get a table with no lines, headers, or footer.

        Args:
            *headers (Column | str): Column headers, either as a string, or :class:`~rich.table.Column` instance.
            padding (PaddingDimensions, optional): Get padding around cells. Defaults to 0.
            collapse_padding (bool, optional): Enable collapsing of padding around cells. Defaults to True.
            pad_edge (bool, optional): Enable padding around edges of table. Defaults to False.
            expand (bool, optional): Expand the table to fit the available space if ``True``, otherwise the table width will be auto-calculated. Defaults to False.

        Returns:
            Table: A table instance.
        """
        return cls(
            *headers,
            box=None,
            padding=padding,
            collapse_padding=collapse_padding,
            show_header=False,
            show_footer=False,
            show_edge=False,
            pad_edge=pad_edge,
            expand=expand,
        )

    @property
    def expand(self) -> bool:
        """Setting a non-None self.width implies expand."""
        return self._expand or self.width is not None

    @expand.setter
    def expand(self, expand: bool) -> None:
        """Set expand."""
        self._expand = expand

    @property
    def _extra_width(self) -> int:
        """Get extra width to add to cell content."""
        width = 0
        if self.box and self.show_edge:
            width += 2
        if self.box:
            width += len(self.columns) - 1
        return width

    @property
    def row_count(self) -> int:
        """Get the current number of rows."""
        return len(self.rows)

    def get_row_style(self, console: "Console", index: int) -> StyleType:
        """Get the current row style."""
        style = Style.null()
        if self.row_styles:
            style += console.get_style(self.row_styles[index % len(self.row_styles)])
        row_style = self.rows[index].style
        if row_style is not None:
            style += console.get_style(row_style)
        return style

    def _is_plain_text_column(self, column: Column) -> bool:
        """Return True if every measured cell in column is a plain str or Text."""
        if self.show_header:
            header_type = type(column.header)
            if header_type is not str and header_type is not Text:
                return False
        for cell in column._cells:
            cell_type = type(cell)
            if cell_type is not str and cell_type is not Text:
                return False
        if self.show_footer:
            footer_type = type(column.footer)
            if footer_type is not str and footer_type is not Text:
                return False
        return True

    def __rich_measure__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> Measurement:
        if not self.columns:
            return Measurement(0, 0)
        max_width = options.max_width
        if self.width is not None:
            max_width = self.width
        if max_width < 0:
            return Measurement(0, 0)

        extra_width = self._extra_width
        avail_options = options.update_width(max_width - extra_width)
        _measure_column = self._measure_column
        columns = self.columns

        if type(self)._calculate_column_widths is not Table._calculate_column_widths:
            max_width_sum = sum(self._calculate_column_widths(console, avail_options))
            final_options = options.update_width(max_width_sum)
            measurements = [
                _measure_column(console, final_options, column) for column in columns
            ]
        else:
            (
                widths,
                initial_ranges,
                collapsed_widths,
                collapsed_ranges,
            ) = self._calculate_column_widths_info(console, avail_options)
            final_total_width = sum(widths)
            available_width = avail_options.max_width
            default_measure_col = type(self)._measure_column is Table._measure_column

            if not default_measure_col:
                final_options = options.update_width(final_total_width)
                measurements = [
                    _measure_column(console, final_options, column)
                    for column in columns
                ]
            elif final_total_width < 1:
                measurements = [Measurement(0, 0)] * len(columns)
            elif final_total_width == available_width:
                measurements = initial_ranges
            elif final_total_width > available_width:
                final_options = options.update_width(final_total_width)
                measurements = [
                    _measure_column(console, final_options, column)
                    for column in columns
                ]
            else:
                from .console import Console

                default_fast_env = (
                    type(self)._get_cells is Table._get_cells
                    and type(console) is Console
                )
                final_options_lazy: "ConsoleOptions | None" = None
                measurements = []
                append_measurement = measurements.append
                for index, (column, init_r) in enumerate(zip(columns, initial_ranges)):
                    if (
                        collapsed_widths is not None
                        and collapsed_ranges is not None
                        and max(0, collapsed_widths[index]) == final_total_width
                    ):
                        append_measurement(collapsed_ranges[index])
                    elif column.width is not None or (
                        default_fast_env
                        and type(column) is Column
                        and self._is_plain_text_column(column)
                    ):
                        append_measurement(
                            init_r
                            if (
                                init_r.maximum <= final_total_width
                                and init_r.minimum <= final_total_width
                            )
                            else init_r.with_maximum(final_total_width)
                        )
                    else:
                        if final_options_lazy is None:
                            final_options_lazy = options.update_width(final_total_width)
                        append_measurement(
                            _measure_column(console, final_options_lazy, column)
                        )

        minimum_width = (
            sum(measurement.minimum for measurement in measurements) + extra_width
        )
        maximum_width = (
            sum(measurement.maximum for measurement in measurements) + extra_width
            if (self.width is None)
            else self.width
        )
        measurement = Measurement(minimum_width, maximum_width)
        measurement = measurement.clamp(self.min_width)
        return measurement

    @property
    def padding(self) -> tuple[int, int, int, int]:
        """Get cell padding."""
        return self._padding

    @padding.setter
    def padding(self, padding: PaddingDimensions) -> "Table":
        """Set cell padding."""
        self._padding = Padding.unpack(padding)
        return self

    def add_column(
        self,
        header: "RenderableType" = "",
        footer: "RenderableType" = "",
        *,
        header_style: StyleType | None = None,
        highlight: bool | None = None,
        footer_style: StyleType | None = None,
        style: StyleType | None = None,
        justify: "JustifyMethod" = "left",
        vertical: "VerticalAlignMethod" = "top",
        overflow: "OverflowMethod" = "ellipsis",
        width: int | None = None,
        min_width: int | None = None,
        max_width: int | None = None,
        ratio: int | None = None,
        no_wrap: bool = False,
    ) -> None:
        """Add a column to the table.

        Args:
            header (RenderableType, optional): Text or renderable for the header.
                Defaults to "".
            footer (RenderableType, optional): Text or renderable for the footer.
                Defaults to "".
            header_style (str | Style, optional): Style for the header, or None for default. Defaults to None.
            highlight (bool, optional): Whether to highlight the text. The default of None uses the value of the table (self) object.
            footer_style (str | Style, optional): Style for the footer, or None for default. Defaults to None.
            style (str | Style, optional): Style for the column cells, or None for default. Defaults to None.
            justify (JustifyMethod, optional): Alignment for cells. Defaults to "left".
            vertical (VerticalAlignMethod, optional): Vertical alignment, one of "top", "middle", or "bottom". Defaults to "top".
            overflow (OverflowMethod): Overflow method: "crop", "fold", "ellipsis". Defaults to "ellipsis".
            width (int, optional): Desired width of column in characters, or None to fit to contents. Defaults to None.
            min_width (int | None, optional): Minimum width of column, or ``None`` for no minimum. Defaults to None.
            max_width (int | None, optional): Maximum width of column, or ``None`` for no maximum. Defaults to None.
            ratio (int, optional): Flexible ratio for the column (requires ``Table.expand`` or ``Table.width``). Defaults to None.
            no_wrap (bool, optional): Set to ``True`` to disable wrapping of this column.
        """

        column = Column(
            _index=len(self.columns),
            header=header,
            footer=footer,
            header_style=header_style or "",
            highlight=highlight if highlight is not None else self.highlight,
            footer_style=footer_style or "",
            style=style or "",
            justify=justify,
            vertical=vertical,
            overflow=overflow,
            width=width,
            min_width=min_width,
            max_width=max_width,
            ratio=ratio,
            no_wrap=no_wrap,
        )
        self.columns.append(column)

    def add_row(
        self,
        *renderables: "RenderableType | None",
        style: StyleType | None = None,
        end_section: bool = False,
    ) -> None:
        """Add a row of renderables.

        Args:
            *renderables (None or renderable): Each cell in a row must be a renderable object (including str),
                or ``None`` for a blank cell.
            style (StyleType, optional): An optional style to apply to the entire row. Defaults to None.
            end_section (bool, optional): End a section and draw a line. Defaults to False.

        Raises:
            errors.NotRenderableError: If you add something that can't be rendered.
        """

        columns = self.columns
        num_columns = len(columns)
        num_renderables = len(renderables)
        for column, renderable in zip(columns, renderables):
            if type(renderable) is str:
                column._cells.append(renderable)
            elif renderable is None:
                column._cells.append("")
            elif is_renderable(renderable):
                column._cells.append(renderable)
            else:
                raise errors.NotRenderableError(
                    f"unable to render {type(renderable).__name__}; a string or other renderable object is required"
                )
        if num_renderables != num_columns:
            if num_renderables < num_columns:
                for index in range(num_renderables, num_columns):
                    columns[index]._cells.append("")
            else:
                num_rows = len(self.rows)
                for index in range(num_columns, num_renderables):
                    renderable = renderables[index]
                    column = Column(_index=index, highlight=self.highlight)
                    if num_rows:
                        column._cells = [Text("") for _ in range(num_rows)]
                    columns.append(column)
                    if type(renderable) is str:
                        column._cells.append(renderable)
                    elif renderable is None:
                        column._cells.append("")
                    elif is_renderable(renderable):
                        column._cells.append(renderable)
                    else:
                        raise errors.NotRenderableError(
                            f"unable to render {type(renderable).__name__}; a string or other renderable object is required"
                        )
        self.rows.append(Row(style=style, end_section=end_section))

    def add_section(self) -> None:
        """Add a new section (draw a line after current row)."""

        if self.rows:
            self.rows[-1].end_section = True

    def __rich_console__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> "RenderResult":
        if not self.columns:
            yield Segment("\n")
            return

        max_width = options.max_width
        if self.width is not None:
            max_width = self.width

        extra_width = self._extra_width

        widths = self._calculate_column_widths(
            console, options.update_width(max_width - extra_width)
        )
        table_width = sum(widths) + extra_width

        render_options = options.update(
            width=table_width, highlight=self.highlight, height=None
        )

        def render_annotation(
            text: TextType, style: StyleType, justify: "JustifyMethod" = "center"
        ) -> "RenderResult":
            if isinstance(text, str):
                render_text = console.render_str(text, style=style, highlight=False)
            else:
                render_text = text.copy()
                if not render_text.end or render_text.end.strip("\n"):
                    render_text.end = "\n"
                if render_text.overflow == "ignore":
                    render_text.overflow = "fold"
            return console.render(
                render_text,
                options=render_options.update(
                    justify=justify, overflow="fold", no_wrap=False
                ),
            )

        if self.title:
            yield from render_annotation(
                self.title,
                style=Style.pick_first(self.title_style, "table.title"),
                justify=self.title_justify,
            )
        yield from self._render(console, render_options, widths)
        if self.caption:
            yield from render_annotation(
                self.caption,
                style=Style.pick_first(self.caption_style, "table.caption"),
                justify=self.caption_justify,
            )

    def _calculate_column_widths_info(
        self, console: "Console", options: "ConsoleOptions"
    ) -> tuple[
        list[int],
        list[Measurement],
        list[int] | None,
        list[Measurement] | None,
    ]:
        """Calculate column widths along with initial and optional collapsed measurements."""
        max_width = options.max_width
        columns = self.columns
        initial_ranges = [
            self._measure_column(console, options, column) for column in columns
        ]
        widths = [_range.maximum or 1 for _range in initial_ranges]

        extra_width = self._extra_width
        if self.expand:
            flexible_columns = [(col.ratio or 0) > 0 for col in columns]
            if any(flexible_columns):
                ratios = [
                    col.ratio or 0
                    for col, is_flexible in zip(columns, flexible_columns)
                    if is_flexible
                ]
                fixed_widths = [
                    0 if is_flexible else width
                    for width, is_flexible in zip(widths, flexible_columns)
                ]
                flex_minimum = [
                    self._get_flex_minimum(column)
                    for column, is_flexible in zip(columns, flexible_columns)
                    if is_flexible
                ]
                flexible_width = max_width - sum(fixed_widths)
                flex_widths = ratio_distribute(flexible_width, ratios, flex_minimum)
                iter_flex_widths = iter(flex_widths)
                for index, is_flexible in enumerate(flexible_columns):
                    if is_flexible:
                        widths[index] = fixed_widths[index] + next(iter_flex_widths)
        table_width = sum(widths)

        collapsed_widths: list[int] | None = None
        collapsed_ranges: list[Measurement] | None = None
        if table_width > max_width:
            widths = self._collapse_widths(
                widths,
                [(column.width is None and not column.no_wrap) for column in columns],
                max_width,
            )
            table_width = sum(widths)
            # last resort, reduce columns evenly
            if table_width > max_width:
                excess_width = table_width - max_width
                widths = ratio_reduce(excess_width, [1] * len(widths), widths, widths)

            collapsed_widths = widths
            if type(self)._measure_column is Table._measure_column:
                from .console import Console

                default_fast_env = (
                    type(self)._get_cells is Table._get_cells
                    and type(console) is Console
                )
                collapsed_ranges = []
                append_collapsed = collapsed_ranges.append
                for width, column, init_r in zip(
                    collapsed_widths, columns, initial_ranges
                ):
                    clamped_w = width if width > 0 else 0
                    if clamped_w < 1:
                        append_collapsed(Measurement(0, 0))
                    elif clamped_w <= max_width and (
                        column.width is not None
                        or (
                            default_fast_env
                            and type(column) is Column
                            and self._is_plain_text_column(column)
                        )
                    ):
                        append_collapsed(
                            init_r
                            if (
                                init_r.maximum <= clamped_w
                                and init_r.minimum <= clamped_w
                            )
                            else init_r.with_maximum(clamped_w)
                        )
                    else:
                        append_collapsed(
                            self._measure_column(
                                console, options.update_width(width), column
                            )
                        )
            else:
                collapsed_ranges = [
                    self._measure_column(console, options.update_width(width), column)
                    for width, column in zip(collapsed_widths, columns)
                ]
            widths = [_range.maximum or 0 for _range in collapsed_ranges]
            table_width = sum(widths)

        if (table_width < max_width and self.expand) or (
            self.min_width is not None and table_width < (self.min_width - extra_width)
        ):
            _max_width = (
                max_width
                if self.expand or self.min_width is None
                else min(self.min_width - extra_width, max_width)
            )
            if _max_width > table_width and widths:
                ratios = widths if any(widths) else [1] * len(widths)
                pad_widths = ratio_distribute(_max_width - table_width, ratios)
                widths = [_width + pad for _width, pad in zip(widths, pad_widths)]

        return widths, initial_ranges, collapsed_widths, collapsed_ranges

    def _calculate_column_widths(
        self, console: "Console", options: "ConsoleOptions"
    ) -> list[int]:
        """Calculate the widths of each column, including padding, not including borders."""
        return self._calculate_column_widths_info(console, options)[0]

    @classmethod
    def _collapse_widths(
        cls, widths: list[int], wrapable: list[bool], max_width: int
    ) -> list[int]:
        """Reduce widths so that the total is under max_width.

        Args:
            widths (list[int]): List of widths.
            wrapable (list[bool]): List of booleans that indicate if a column may shrink.
            max_width (int): Maximum width to reduce to.

        Returns:
            list[int]: A new list of widths.
        """
        total_width = sum(widths)
        excess_width = total_width - max_width
        if any(wrapable):
            while total_width and excess_width > 0:
                max_column = max(
                    width for width, allow_wrap in zip(widths, wrapable) if allow_wrap
                )
                second_max_column = max(
                    width if allow_wrap and width != max_column else 0
                    for width, allow_wrap in zip(widths, wrapable)
                )
                column_difference = max_column - second_max_column
                ratios = [
                    (1 if (width == max_column and allow_wrap) else 0)
                    for width, allow_wrap in zip(widths, wrapable)
                ]
                if not any(ratios) or not column_difference:
                    break
                max_reduce = [min(excess_width, column_difference)] * len(widths)
                widths = ratio_reduce(excess_width, ratios, max_reduce, widths)

                total_width = sum(widths)
                excess_width = total_width - max_width
        return widths

    def _get_cells(
        self, console: "Console", column_index: int, column: Column
    ) -> Iterable[_Cell]:
        """Get all the cells with padding and optional header."""

        collapse_padding = self.collapse_padding
        pad_edge = self.pad_edge
        padding = self.padding
        any_padding = any(padding)

        first_column = column_index == 0
        last_column = column_index == len(self.columns) - 1

        _padding_cache: dict[tuple[bool, bool], tuple[int, int, int, int]] = {}

        def get_padding(first_row: bool, last_row: bool) -> tuple[int, int, int, int]:
            cached = _padding_cache.get((first_row, last_row))
            if cached:
                return cached
            top, right, bottom, left = padding

            if collapse_padding:
                if not first_column:
                    left = max(0, left - right)
                if not last_row:
                    bottom = max(0, top - bottom)

            if not pad_edge:
                if first_column:
                    left = 0
                if last_column:
                    right = 0
                if first_row:
                    top = 0
                if last_row:
                    bottom = 0
            _padding = (top, right, bottom, left)
            _padding_cache[(first_row, last_row)] = _padding
            return _padding

        raw_cells: list[tuple[StyleType, "RenderableType"]] = []
        _append = raw_cells.append
        get_style = console.get_style
        if self.show_header:
            header_style = get_style(self.header_style or "") + get_style(
                column.header_style
            )
            _append((header_style, column.header))
        cell_style = get_style(column.style or "")
        for cell in column.cells:
            _append((cell_style, cell))
        if self.show_footer:
            footer_style = get_style(self.footer_style or "") + get_style(
                column.footer_style
            )
            _append((footer_style, column.footer))

        if any_padding:
            _Padding = Padding
            for first, last, (style, renderable) in loop_first_last(raw_cells):
                yield _Cell(
                    style,
                    _Padding(renderable, get_padding(first, last)),
                    getattr(renderable, "vertical", None) or column.vertical,
                )
        else:
            for style, renderable in raw_cells:
                yield _Cell(
                    style,
                    renderable,
                    getattr(renderable, "vertical", None) or column.vertical,
                )

    def _get_padding_width(self, column_index: int) -> int:
        """Get extra width from padding."""
        _, pad_right, _, pad_left = self.padding

        if self.collapse_padding and column_index != 0:
            pad_left = max(0, pad_left - pad_right)

        if not self.pad_edge:
            if column_index == 0:
                pad_left = 0
            if column_index == len(self.columns) - 1:
                pad_right = 0

        return pad_left + pad_right

    def _get_flex_minimum(self, column: Column) -> int:
        """Get minimum width (including padding) for a flexible column."""
        if column.width is not None:
            content_min = max(1, column.width)
        else:
            content_min = column.min_width or 1
            if column.max_width is not None:
                content_min = min(content_min, column.max_width)
            content_min = max(1, content_min)
        return content_min + self._get_padding_width(column._index)

    def _measure_column(
        self,
        console: "Console",
        options: "ConsoleOptions",
        column: Column,
    ) -> Measurement:
        """Get the minimum and maximum width of the column."""

        max_width = options.max_width
        if max_width < 1:
            return Measurement(0, 0)

        padding_width = self._get_padding_width(column._index)
        if column.width is not None:
            # Fixed width column
            return Measurement(
                column.width + padding_width, column.width + padding_width
            ).with_maximum(max_width)
        # Flexible column, we need to measure contents
        get_render_width = Measurement.get
        clamp_min = (
            None if column.min_width is None else column.min_width + padding_width
        )
        clamp_max = (
            None if column.max_width is None else column.max_width + padding_width
        )
        effective_max = max_width if clamp_max is None else min(max_width, clamp_max)
        if type(self)._get_cells is not Table._get_cells or type(column) is not Column:
            measure_options = (
                options
                if effective_max == max_width
                else options.update_width(max(0, effective_max))
            )
            min_widths: list[int] = []
            max_widths: list[int] = []
            append_min = min_widths.append
            append_max = max_widths.append
            for cell in self._get_cells(console, column._index, column):
                _min, _max = get_render_width(console, measure_options, cell.renderable)
                append_min(_min)
                append_max(_max)

            measurement = Measurement(
                max(min_widths) if min_widths else 1,
                max(max_widths) if max_widths else max_width,
            )
            measurement = measurement.clamp(clamp_min, clamp_max)
            return measurement.with_maximum(max_width)

        any_padding = any(self.padding)
        raw_effective_max = effective_max - padding_width
        padding_overflows = any_padding and raw_effective_max < 1

        cell_groups: list[Iterable["RenderableType"]] = []
        if self.show_header:
            cell_groups.append((column.header,))
        cell_groups.append(column._cells)
        if self.show_footer:
            cell_groups.append((column.footer,))

        from .console import Console

        use_str_fast_path = type(console) is Console
        markup_enabled = (
            (options.markup or (options.markup is None and console._markup))
            if use_str_fast_path
            else False
        )
        emoji_enabled = console._emoji if use_str_fast_path else False
        emoji_variant = console._emoji_variant if emoji_enabled else None
        emoji_replace = _emoji_replace
        possible_markup_search = _POSSIBLE_MARKUP_RE.search
        resolved_version: str | None = None
        cell_options: "ConsoleOptions | None" = None
        min_width = 0
        max_width_found = 0
        has_cells = False
        _cell_len = cell_len
        _exclude_search = _PLAIN_MEASURE_EXCLUDE_RE.search

        for group in cell_groups:
            for renderable in group:
                if not has_cells:
                    has_cells = True
                    if padding_overflows:
                        min_width = max(0, effective_max)
                        max_width_found = min_width
                        break
                measured = False
                if (
                    use_str_fast_path
                    and type(renderable) is str
                    and (
                        not markup_enabled
                        or "[" not in renderable
                        or possible_markup_search(renderable) is None
                    )
                ):
                    plain_text = renderable
                    if emoji_enabled and ":" in plain_text:
                        first_colon = plain_text.find(":")
                        if plain_text.find(":", first_colon + 1) != -1:
                            plain_text = emoji_replace(
                                plain_text, default_variant=emoji_variant
                            )
                    if plain_text.isascii():
                        if plain_text.isprintable():
                            _max = len(plain_text)
                            if _max <= min_width or " " not in plain_text:
                                _min = _max
                            else:
                                words = plain_text.split()
                                _min = max(map(len, words)) if words else _max
                            measured = True
                    elif _exclude_search(plain_text) is None:
                        if resolved_version is None:
                            resolved_version = _resolve_unicode_version("auto")
                        _max = _cell_len(plain_text, resolved_version)
                        if _max < 1:
                            _min = 0
                            _max = 0
                        elif _max <= min_width:
                            _min = _max
                        else:
                            words = plain_text.split()
                            if not words or (
                                len(words) == 1 and len(words[0]) == len(plain_text)
                            ):
                                _min = _max
                            else:
                                best_min = min_width
                                for word in words:
                                    if len(word) * 2 > best_min:
                                        w_len = (
                                            len(word)
                                            if (word.isascii() and word.isprintable())
                                            else _cell_len(word, resolved_version)
                                        )
                                        if w_len > best_min:
                                            if w_len >= _max:
                                                best_min = _max
                                                break
                                            best_min = w_len
                                _min = best_min
                        measured = True
                if not measured:
                    if cell_options is None:
                        cell_options = (
                            options
                            if raw_effective_max == max_width and not any_padding
                            else options.update_width(max(0, raw_effective_max))
                        )
                    _min, _max = get_render_width(console, cell_options, renderable)

                if _min > min_width:
                    min_width = _min
                if _max > max_width_found:
                    max_width_found = _max
                if (
                    min_width >= raw_effective_max
                    and max_width_found >= raw_effective_max
                ):
                    break
            if has_cells and (
                padding_overflows
                or (
                    min_width >= raw_effective_max
                    and max_width_found >= raw_effective_max
                )
            ):
                break

        if has_cells and not padding_overflows and padding_width:
            min_width += padding_width
            max_width_found += padding_width

        measurement = Measurement(
            min_width if has_cells else 1,
            max_width_found if has_cells else max_width,
        )
        measurement = measurement.clamp(clamp_min, clamp_max)
        return measurement.with_maximum(max_width)

    def _build_column_render_specs(
        self,
        console: "Console",
        options: "ConsoleOptions",
        widths: list[int],
        col_cells_lists: list[list["RenderableType"]],
        any_padding: bool,
    ) -> list[_ColumnRenderSpec]:
        """Precompute per-column styles, options, and default padding segments."""
        get_style = console.get_style
        null_style = Style.null()
        _Segment = Segment

        columns = self.columns
        last_col_index = len(columns) - 1
        collapse_padding = self.collapse_padding
        pad_edge = self.pad_edge
        _, pad_right_base, _, pad_left_base = self.padding
        show_header = self.show_header
        show_footer = self.show_footer

        table_header_style = (
            get_style(self.header_style or "") if show_header else null_style
        )
        table_footer_style = (
            get_style(self.footer_style or "") if show_footer else null_style
        )
        has_empty_theme = console._theme_stack.get("") is not None
        highlighter: "HighlighterType | None" = console.highlighter
        highlighter_is_null = (
            highlighter is None or type(highlighter) is NullHighlighter
        )

        specs: list[_ColumnRenderSpec] = []
        for col_index, (width, column, col_cells) in enumerate(
            zip(widths, columns, col_cells_lists)
        ):
            if any_padding:
                pad_left = pad_left_base
                pad_right = pad_right_base
                if collapse_padding and col_index != 0:
                    pad_left = max(0, pad_left - pad_right)
                if not pad_edge:
                    if col_index == 0:
                        pad_left = 0
                    if col_index == last_col_index:
                        pad_right = 0
            else:
                pad_left = 0
                pad_right = 0

            col_width = width if width > 0 else 0
            inner_width = col_width - pad_left - pad_right
            if inner_width < 0:
                inner_width = 0

            col_options = options.update(
                width=inner_width,
                justify=column.justify,
                no_wrap=column.no_wrap,
                overflow=column.overflow,
                height=None,
                highlight=column.highlight,
            )
            col_overflow: "OverflowMethod" = col_options.overflow or "fold"
            col_justify: "JustifyMethod" = col_options.justify or "default"
            col_no_wrap = bool(col_options.no_wrap)
            plain_justify: "JustifyMethod" = (
                "default"
                if (
                    col_overflow == "ignore"
                    or col_justify == "default"
                    or col_justify == "full"
                )
                else col_justify
            )
            can_plain_str = (
                inner_width >= 1
                and not has_empty_theme
                and col_options.height is None
                and (
                    not (
                        col_options.highlight
                        or (col_options.highlight is None and console._highlight)
                    )
                    or highlighter_is_null
                )
            )
            header_style = (
                table_header_style + get_style(column.header_style)
                if show_header
                else null_style
            )
            cell_style = get_style(column.style or "")
            footer_style = (
                table_footer_style + get_style(column.footer_style)
                if show_footer
                else null_style
            )
            left_spaces = " " * pad_left
            right_spaces = " " * pad_right
            width_spaces = " " * width
            specs.append(
                _ColumnRenderSpec(
                    width=width,
                    column=column,
                    cells=col_cells,
                    options=col_options,
                    header_style=header_style,
                    cell_style=cell_style,
                    footer_style=footer_style,
                    pad_left=pad_left,
                    pad_right=pad_right,
                    inner_width=inner_width,
                    left_spaces=left_spaces,
                    right_spaces=right_spaces,
                    width_spaces=width_spaces,
                    left_seg=_Segment(left_spaces, cell_style) if pad_left else None,
                    right_seg=_Segment(right_spaces, cell_style) if pad_right else None,
                    blank_line=[_Segment(width_spaces, cell_style)] if width else [],
                    can_plain_str=can_plain_str,
                    plain_justify=plain_justify,
                    col_justify=col_justify,
                    col_overflow=col_overflow,
                    col_no_wrap=col_no_wrap,
                )
            )
        return specs

    def _render(
        self, console: "Console", options: "ConsoleOptions", widths: list[int]
    ) -> "RenderResult":
        columns = self.columns
        num_columns = len(columns)
        show_header = self.show_header
        show_footer = self.show_footer
        show_edge = self.show_edge
        show_lines = self.show_lines
        leading = self.leading

        get_style = console.get_style
        table_style = get_style(self.style or "")
        border_style = table_style + get_style(self.border_style or "")

        _box = (
            self.box.substitute(
                options, safe=pick_bool(self.safe_box, console.safe_box)
            )
            if self.box
            else None
        )
        _box = _box.get_plain_headed_box() if _box and not show_header else _box

        _Segment = Segment
        new_line = _Segment.line()

        if _box:
            box_segments = [
                (
                    _Segment(_box.head_left, border_style),
                    _Segment(_box.head_right, border_style),
                    _Segment(_box.head_vertical, border_style),
                    bool(_box.head_vertical.strip()),
                ),
                (
                    _Segment(_box.mid_left, border_style),
                    _Segment(_box.mid_right, border_style),
                    _Segment(_box.mid_vertical, border_style),
                    bool(_box.mid_vertical.strip()),
                ),
                (
                    _Segment(_box.foot_left, border_style),
                    _Segment(_box.foot_right, border_style),
                    _Segment(_box.foot_vertical, border_style),
                    bool(_box.foot_vertical.strip()),
                ),
            ]
            if show_edge:
                yield _Segment(_box.get_top(widths), border_style)
                yield new_line
        else:
            box_segments = []

        from .console import Console, _wrap_plain_str_lines

        pad_top_base, pad_right_base, pad_bottom_base, pad_left_base = self.padding
        any_padding = bool(
            pad_top_base or pad_right_base or pad_bottom_base or pad_left_base
        )

        is_exact_console = type(console) is Console
        use_direct_render = (
            is_exact_console and type(self)._get_cells is Table._get_cells
        )

        null_style = Style.null()
        col_cells_lists: list[list["RenderableType"]] = []
        row_cells: list[tuple[_Cell, ...]] = []
        if use_direct_render:
            col_cells_lists = [
                column._cells if type(column) is Column else list(column.cells)
                for column in columns
            ]
            num_data_rows = (
                min(len(cells_list) for cells_list in col_cells_lists)
                if num_columns
                else 0
            )
            total_rows = (
                num_data_rows + int(show_header) + int(show_footer)
                if num_columns
                else 0
            )
        else:
            _column_cells = (
                self._get_cells(console, column_index, column)
                for column_index, column in enumerate(columns)
            )
            row_cells = list(zip(*_column_cells))
            total_rows = len(row_cells)
            num_data_rows = max(0, total_rows - int(show_header) - int(show_footer))

        if total_rows == 0:
            if _box and show_edge:
                yield _Segment(_box.get_bottom(widths), border_style)
                yield new_line
            return

        collapse_padding = self.collapse_padding
        pad_edge = self.pad_edge

        col_specs = (
            self._build_column_render_specs(
                console, options, widths, col_cells_lists, any_padding
            )
            if use_direct_render
            else []
        )

        custom_get_row_style = (
            not is_exact_console or type(self).get_row_style is not Table.get_row_style
        )
        resolved_row_styles = (
            []
            if (custom_get_row_style or num_data_rows == 0)
            else [get_style(s) for s in self.row_styles[:num_data_rows]]
        )
        num_row_styles = len(resolved_row_styles)

        render_lines = console.render_lines
        wrap_plain_str_lines = _wrap_plain_str_lines
        markup_enabled = (
            bool(options.markup or (options.markup is None and console._markup))
            if use_direct_render
            else False
        )
        emoji_enabled = console._emoji if use_direct_render else False
        emoji_variant = console._emoji_variant if emoji_enabled else None
        emoji_replace = _emoji_replace
        possible_markup_search = _POSSIBLE_MARKUP_RE.search
        unicode_version: str | None = None
        align_top = _Segment.align_top
        align_middle = _Segment.align_middle
        align_bottom = _Segment.align_bottom
        set_shape = _Segment.set_shape

        rows = self.rows
        last_col_index = num_columns - 1
        last_row_index = total_rows - 1
        single_column = num_columns == 1
        mid_row_segment: Segment | None = None
        row_separator_segment: Segment | None = None
        row_buf: list[Segment] = []
        row_buf_append = row_buf.append
        row_buf_extend = row_buf.extend
        col_starts = [0] * num_columns
        col_ends = [0] * num_columns

        can_template_row = (
            use_direct_render
            and pad_top_base == 0
            and pad_bottom_base == 0
            and all(
                spec.width >= 1 and spec.can_plain_str and not spec.cell_style._link
                for spec in col_specs
            )
            and (
                not _box
                or box_segments[1][3]
                or not (box_segments[1][2].style and box_segments[1][2].style._link)
            )
        )
        template_buf: list[Segment] = []
        template_col_slices: tuple[tuple[int, int], ...] = ()
        template_cols: tuple[
            tuple[
                int,
                list["RenderableType"],
                int,
                "JustifyMethod",
                "JustifyMethod",
                "OverflowMethod",
                bool,
                Style | None,
                int,
            ],
            ...,
        ] = ()
        if can_template_row:
            if _box and show_edge:
                template_buf.append(box_segments[1][0])
            template_col_slices_list: list[tuple[int, int]] = []
            template_col_list: list[
                tuple[
                    int,
                    list["RenderableType"],
                    int,
                    "JustifyMethod",
                    "JustifyMethod",
                    "OverflowMethod",
                    bool,
                    Style | None,
                    int,
                ]
            ] = []
            for col_index, spec in enumerate(col_specs):
                if col_index and _box:
                    template_buf.append(box_segments[1][2])
                col_start = len(template_buf)
                if spec.left_seg is not None:
                    template_buf.append(spec.left_seg)
                body_slot = len(template_buf)
                template_buf.append(new_line)
                if spec.right_seg is not None:
                    template_buf.append(spec.right_seg)
                template_col_slices_list.append((col_start, len(template_buf)))
                template_col_list.append(
                    (
                        col_index,
                        spec.cells,
                        spec.inner_width,
                        spec.plain_justify,
                        spec.col_justify,
                        spec.col_overflow,
                        spec.col_no_wrap,
                        None if spec.cell_style._null else spec.cell_style,
                        body_slot,
                    )
                )
            if _box and show_edge:
                template_buf.append(box_segments[1][1])
            template_buf.append(new_line)
            template_col_slices = tuple(template_col_slices_list)
            template_cols = tuple(template_col_list)

        for index in range(total_rows):
            first = index == 0
            last = index == last_row_index
            header_row = first and show_header
            footer_row = last and show_footer

            if header_row or footer_row:
                row = None
                row_style = null_style
                data_index = -1
            else:
                data_index = index - 1 if show_header else index
                row = rows[data_index]
                if custom_get_row_style:
                    row_style = get_style(self.get_row_style(console, data_index))
                elif num_row_styles:
                    row_style = resolved_row_styles[data_index % num_row_styles]
                    if row.style is not None:
                        row_style = row_style + get_style(row.style)
                    elif row_style._link:
                        row_style = row_style.copy()
                elif row.style is not None:
                    row_style = get_style(row.style)
                    if row_style._link:
                        row_style = row_style.copy()
                else:
                    row_style = null_style

            has_row_style = not row_style._null
            tpl_failed_col = -1
            tpl_plain_lines: list[tuple[str, int]] | None = None

            if can_template_row and not first and not last and not has_row_style:
                template_ok = True
                for (
                    tpl_col_index,
                    col_cells,
                    inner_width,
                    justify,
                    col_justify,
                    col_overflow,
                    col_no_wrap,
                    seg_style,
                    body_slot,
                ) in template_cols:
                    renderable = col_cells[data_index]
                    if type(renderable) is str and (
                        not markup_enabled
                        or "[" not in renderable
                        or possible_markup_search(renderable) is None
                    ):
                        plain_text = renderable
                        if emoji_enabled and ":" in plain_text:
                            first_colon = plain_text.find(":")
                            if plain_text.find(":", first_colon + 1) != -1:
                                plain_text = emoji_replace(
                                    plain_text, default_variant=emoji_variant
                                )
                        if (
                            plain_text.isascii()
                            and plain_text.isprintable()
                            and len(plain_text) <= inner_width
                        ):
                            if justify == "left":
                                r_len = len(plain_text)
                                out = (
                                    plain_text
                                    if r_len == inner_width
                                    else plain_text + " " * (inner_width - r_len)
                                )
                            elif justify == "right":
                                stripped = plain_text.rstrip()
                                s_len = len(stripped)
                                out = (
                                    stripped
                                    if s_len == inner_width
                                    else " " * (inner_width - s_len) + stripped
                                )
                            elif justify == "center":
                                stripped = plain_text.rstrip()
                                excess = inner_width - len(stripped)
                                if excess:
                                    left_pad = excess // 2
                                    out = (
                                        " " * left_pad
                                        + stripped
                                        + " " * (excess - left_pad)
                                    )
                                else:
                                    out = stripped
                            elif len(plain_text) == inner_width:
                                out = plain_text
                            else:
                                tpl_failed_col = tpl_col_index
                                template_ok = False
                                break
                            template_buf[body_slot] = _Segment(out, seg_style)
                            continue
                        wrap_result = wrap_plain_str_lines(
                            plain_text,
                            inner_width,
                            col_justify,
                            col_overflow,
                            col_no_wrap,
                            unicode_version,
                        )
                        if wrap_result is not None:
                            plain_lines, unicode_version = wrap_result
                            if (
                                len(plain_lines) == 1
                                and plain_lines[0][1] == inner_width
                            ):
                                template_buf[body_slot] = _Segment(
                                    plain_lines[0][0], seg_style
                                )
                                continue
                            tpl_plain_lines = plain_lines
                    tpl_failed_col = tpl_col_index
                    template_ok = False
                    break
                if template_ok:
                    yield from template_buf
                    end_section = row and row.end_section
                    if _box and (show_lines or leading or end_section):
                        if not (show_footer and index >= total_rows - 2):
                            if leading:
                                if mid_row_segment is None:
                                    mid_row_segment = _Segment(
                                        _box.get_row(widths, "mid", edge=show_edge),
                                        border_style,
                                    )
                                for _ in range(leading):
                                    yield mid_row_segment
                                    yield new_line
                            else:
                                if row_separator_segment is None:
                                    row_separator_segment = _Segment(
                                        _box.get_row(widths, "row", edge=show_edge),
                                        border_style,
                                    )
                                yield row_separator_segment
                                yield new_line
                    continue

            max_height = 1
            row_left: Segment | None = None
            row_right: Segment | None = None
            row_divider: Segment | None = None
            if _box:
                row_left, row_right, _divider, divider_has_text = box_segments[
                    0 if first else (2 if last else 1)
                ]
                # If the column divider is whitespace also style it with the row background
                if divider_has_text or (
                    not has_row_style and not (_divider.style and _divider.style._link)
                ):
                    row_divider = _divider
                else:
                    row_divider = _Segment(
                        _divider.text, row_style.background_style + _divider.style
                    )

            cells: list[list[list[Segment]]] | None
            if use_direct_render:
                if any_padding:
                    pad_top = pad_top_base
                    pad_bottom = pad_bottom_base
                    if collapse_padding and not last:
                        pad_bottom = max(0, pad_top - pad_bottom)
                    if not pad_edge:
                        if first:
                            pad_top = 0
                        if last:
                            pad_bottom = 0
                else:
                    pad_top = 0
                    pad_bottom = 0

                has_vpad = pad_top > 0 or pad_bottom > 0
                is_data_row = not header_row and not footer_row
                use_default_segs = is_data_row and not has_row_style

                if tpl_failed_col >= 0:
                    start_col = tpl_failed_col
                    cells = [
                        [template_buf[col_s:col_e]]
                        for col_s, col_e in template_col_slices[:tpl_failed_col]
                    ]
                    row_height = 1 if tpl_failed_col > 0 else 0
                elif not has_vpad:
                    start_col = 0
                    row_height = 0
                    cells = None
                    row_buf.clear()
                    if _box and show_edge and row_left is not None:
                        row_buf_append(row_left)
                else:
                    start_col = 0
                    row_height = 0
                    cells = []

                for col_index in range(start_col, num_columns):
                    spec = col_specs[col_index]
                    if is_data_row:
                        renderable = spec.cells[data_index]
                        base_style = spec.cell_style
                    elif header_row:
                        renderable = spec.column.header
                        base_style = spec.header_style
                    else:
                        renderable = spec.column.footer
                        base_style = spec.footer_style

                    combined_style = (
                        base_style + row_style
                        if (has_row_style or base_style._link)
                        else base_style
                    )

                    width = spec.width
                    pad_left = spec.pad_left
                    pad_right = spec.pad_right
                    if width < 1:
                        lines: list[list[Segment]] = []
                    elif combined_style._link and any_padding:
                        lines = render_lines(
                            Padding(
                                renderable,
                                (pad_top, pad_right, pad_bottom, pad_left),
                            ),
                            spec.options.update_width(width),
                            style=combined_style,
                        )
                        if cells is None and len(lines) == 1:
                            if col_index and row_divider is not None:
                                row_buf_append(row_divider)
                            col_starts[col_index] = len(row_buf)
                            row_buf_extend(lines[0])
                            col_ends[col_index] = len(row_buf)
                            continue
                    else:
                        use_spec_segs = (
                            use_default_segs and combined_style is base_style
                        )
                        plain_ok = False
                        plain_multiline = False
                        out = ""
                        out_width = 0
                        wrap_lines: list[tuple[str, int]] | None = None
                        inner_width = spec.inner_width
                        if tpl_plain_lines is not None:
                            wrap_lines = tpl_plain_lines
                            tpl_plain_lines = None
                        elif (
                            type(renderable) is str
                            and spec.can_plain_str
                            and not combined_style._link
                            and (
                                not markup_enabled
                                or "[" not in renderable
                                or possible_markup_search(renderable) is None
                            )
                        ):
                            plain_text = renderable
                            if emoji_enabled and ":" in plain_text:
                                first_colon = plain_text.find(":")
                                if plain_text.find(":", first_colon + 1) != -1:
                                    plain_text = emoji_replace(
                                        plain_text, default_variant=emoji_variant
                                    )
                            if (
                                plain_text.isascii()
                                and plain_text.isprintable()
                                and len(plain_text) <= inner_width
                            ):
                                justify = spec.plain_justify
                                if justify == "left":
                                    r_len = len(plain_text)
                                    out = (
                                        plain_text
                                        if r_len == inner_width
                                        else plain_text + " " * (inner_width - r_len)
                                    )
                                    out_width = inner_width
                                elif justify == "right":
                                    stripped = plain_text.rstrip()
                                    s_len = len(stripped)
                                    out = (
                                        stripped
                                        if s_len == inner_width
                                        else " " * (inner_width - s_len) + stripped
                                    )
                                    out_width = inner_width
                                elif justify == "center":
                                    stripped = plain_text.rstrip()
                                    excess = inner_width - len(stripped)
                                    if excess:
                                        left_pad = excess // 2
                                        out = (
                                            " " * left_pad
                                            + stripped
                                            + " " * (excess - left_pad)
                                        )
                                    else:
                                        out = stripped
                                    out_width = inner_width
                                else:
                                    out = plain_text
                                    out_width = len(plain_text)
                                plain_ok = True
                            else:
                                wrap_result = wrap_plain_str_lines(
                                    plain_text,
                                    inner_width,
                                    spec.col_justify,
                                    spec.col_overflow,
                                    spec.col_no_wrap,
                                    unicode_version,
                                )
                                if wrap_result is not None:
                                    wrap_lines, unicode_version = wrap_result

                        if wrap_lines is not None:
                            if len(wrap_lines) == 1:
                                out, out_width = wrap_lines[0]
                                plain_ok = True
                            else:
                                seg_style = (
                                    None if combined_style._null else combined_style
                                )
                                if pad_left or pad_right:
                                    if use_spec_segs:
                                        left_seg = spec.left_seg
                                        right_seg = spec.right_seg
                                    else:
                                        left_seg = (
                                            _Segment(
                                                spec.left_spaces,
                                                combined_style,
                                            )
                                            if pad_left
                                            else None
                                        )
                                        right_seg = (
                                            _Segment(
                                                spec.right_spaces,
                                                combined_style,
                                            )
                                            if pad_right
                                            else None
                                        )
                                else:
                                    left_seg = None
                                    right_seg = None
                                lines = []
                                append_cell_line = lines.append
                                for line_text, line_width in wrap_lines:
                                    if line_text:
                                        body_seg = _Segment(line_text, seg_style)
                                        if line_width < inner_width:
                                            pad_seg = _Segment(
                                                " " * (inner_width - line_width),
                                                combined_style,
                                            )
                                            if (
                                                left_seg is not None
                                                and right_seg is not None
                                            ):
                                                append_cell_line(
                                                    [
                                                        left_seg,
                                                        body_seg,
                                                        pad_seg,
                                                        right_seg,
                                                    ]
                                                )
                                            elif left_seg is not None:
                                                append_cell_line(
                                                    [
                                                        left_seg,
                                                        body_seg,
                                                        pad_seg,
                                                    ]
                                                )
                                            elif right_seg is not None:
                                                append_cell_line(
                                                    [
                                                        body_seg,
                                                        pad_seg,
                                                        right_seg,
                                                    ]
                                                )
                                            else:
                                                append_cell_line([body_seg, pad_seg])
                                        elif (
                                            left_seg is not None
                                            and right_seg is not None
                                        ):
                                            append_cell_line(
                                                [left_seg, body_seg, right_seg]
                                            )
                                        elif left_seg is not None:
                                            append_cell_line([left_seg, body_seg])
                                        elif right_seg is not None:
                                            append_cell_line([body_seg, right_seg])
                                        else:
                                            append_cell_line([body_seg])
                                    else:
                                        pad_seg = _Segment(
                                            " " * inner_width,
                                            combined_style,
                                        )
                                        if (
                                            left_seg is not None
                                            and right_seg is not None
                                        ):
                                            append_cell_line(
                                                [left_seg, pad_seg, right_seg]
                                            )
                                        elif left_seg is not None:
                                            append_cell_line([left_seg, pad_seg])
                                        elif right_seg is not None:
                                            append_cell_line([pad_seg, right_seg])
                                        else:
                                            append_cell_line([pad_seg])
                                plain_multiline = True

                        if plain_ok:
                            seg_style = None if combined_style._null else combined_style
                            body_seg = _Segment(out, seg_style)
                            inner_width = spec.inner_width
                            if cells is None:
                                if col_index and row_divider is not None:
                                    row_buf_append(row_divider)
                                col_starts[col_index] = len(row_buf)
                                if pad_left or pad_right:
                                    if use_spec_segs:
                                        left_seg = spec.left_seg
                                        right_seg = spec.right_seg
                                    else:
                                        left_seg = (
                                            _Segment(spec.left_spaces, combined_style)
                                            if pad_left
                                            else None
                                        )
                                        right_seg = (
                                            _Segment(spec.right_spaces, combined_style)
                                            if pad_right
                                            else None
                                        )
                                    if left_seg is not None:
                                        row_buf_append(left_seg)
                                    row_buf_append(body_seg)
                                    if out_width < inner_width:
                                        row_buf_append(
                                            _Segment(
                                                " " * (inner_width - out_width),
                                                combined_style,
                                            )
                                        )
                                    if right_seg is not None:
                                        row_buf_append(right_seg)
                                else:
                                    row_buf_append(body_seg)
                                    if out_width < inner_width:
                                        row_buf_append(
                                            _Segment(
                                                " " * (inner_width - out_width),
                                                combined_style,
                                            )
                                        )
                                col_ends[col_index] = len(row_buf)
                                continue
                            if pad_left or pad_right:
                                if use_spec_segs:
                                    left_seg = spec.left_seg
                                    right_seg = spec.right_seg
                                else:
                                    left_seg = (
                                        _Segment(spec.left_spaces, combined_style)
                                        if pad_left
                                        else None
                                    )
                                    right_seg = (
                                        _Segment(spec.right_spaces, combined_style)
                                        if pad_right
                                        else None
                                    )
                                if out_width < inner_width:
                                    pad_seg = _Segment(
                                        " " * (inner_width - out_width), combined_style
                                    )
                                    if left_seg is not None and right_seg is not None:
                                        row_segs = [
                                            left_seg,
                                            body_seg,
                                            pad_seg,
                                            right_seg,
                                        ]
                                    elif left_seg is not None:
                                        row_segs = [left_seg, body_seg, pad_seg]
                                    elif right_seg is not None:
                                        row_segs = [body_seg, pad_seg, right_seg]
                                    else:
                                        row_segs = [body_seg, pad_seg]
                                else:
                                    if left_seg is not None and right_seg is not None:
                                        row_segs = [left_seg, body_seg, right_seg]
                                    elif left_seg is not None:
                                        row_segs = [left_seg, body_seg]
                                    elif right_seg is not None:
                                        row_segs = [body_seg, right_seg]
                                    else:
                                        row_segs = [body_seg]
                            elif out_width < inner_width:
                                row_segs = [
                                    body_seg,
                                    _Segment(
                                        " " * (inner_width - out_width), combined_style
                                    ),
                                ]
                            else:
                                row_segs = [body_seg]

                            if not has_vpad:
                                if row_height == 0:
                                    row_height = 1
                                cells.append([row_segs])
                                continue
                            lines = [row_segs]
                        elif not plain_multiline:
                            lines = (
                                render_lines(
                                    renderable,
                                    spec.options,
                                    style=combined_style,
                                    pad=True,
                                )
                                if spec.inner_width > 0
                                else []
                            )

                            if cells is None and len(lines) == 1:
                                if col_index and row_divider is not None:
                                    row_buf_append(row_divider)
                                col_starts[col_index] = len(row_buf)
                                if pad_left or pad_right:
                                    if use_spec_segs:
                                        left_seg = spec.left_seg
                                        right_seg = spec.right_seg
                                    else:
                                        left_seg = (
                                            _Segment(spec.left_spaces, combined_style)
                                            if pad_left
                                            else None
                                        )
                                        right_seg = (
                                            _Segment(spec.right_spaces, combined_style)
                                            if pad_right
                                            else None
                                        )
                                    if left_seg is not None:
                                        row_buf_append(left_seg)
                                    row_buf_extend(lines[0])
                                    if right_seg is not None:
                                        row_buf_append(right_seg)
                                else:
                                    row_buf_extend(lines[0])
                                col_ends[col_index] = len(row_buf)
                                continue

                            if lines and (pad_left or pad_right):
                                if use_spec_segs:
                                    left_seg = spec.left_seg
                                    right_seg = spec.right_seg
                                else:
                                    left_seg = (
                                        _Segment(spec.left_spaces, combined_style)
                                        if pad_left
                                        else None
                                    )
                                    right_seg = (
                                        _Segment(spec.right_spaces, combined_style)
                                        if pad_right
                                        else None
                                    )
                                if left_seg is not None and right_seg is not None:
                                    lines = [
                                        [left_seg, *line, right_seg] for line in lines
                                    ]
                                elif left_seg is not None:
                                    lines = [[left_seg, *line] for line in lines]
                                elif right_seg is not None:
                                    lines = [[*line, right_seg] for line in lines]

                        if has_vpad:
                            blank_line = (
                                spec.blank_line
                                if use_spec_segs
                                else [_Segment(spec.width_spaces, combined_style)]
                            )
                            if pad_top > 0:
                                lines = [blank_line] * pad_top + lines
                            if pad_bottom > 0:
                                lines = lines + [blank_line] * pad_bottom

                    if cells is None:
                        cells = [
                            [row_buf[col_starts[j] : col_ends[j]]]
                            for j in range(col_index)
                        ]
                        row_height = 1 if col_index > 0 else 0

                    line_count = len(lines)
                    if line_count > row_height:
                        row_height = line_count
                    if line_count > max_height:
                        max_height = line_count

                    cells.append(lines)

                if cells is not None:
                    if row_height == 0:
                        cells = [[[_Segment(spec.width_spaces)]] for spec in col_specs]
                    else:
                        for col_index in range(num_columns):
                            cell = cells[col_index]
                            if len(cell) != row_height:
                                spec = col_specs[col_index]
                                if header_row:
                                    vertical: VerticalAlignMethod = "bottom"
                                    align_base = spec.header_style
                                elif footer_row:
                                    vertical = "top"
                                    align_base = spec.footer_style
                                else:
                                    vertical = (
                                        getattr(
                                            spec.cells[data_index], "vertical", None
                                        )
                                        or spec.column.vertical
                                    )
                                    align_base = spec.cell_style
                                align_style = (
                                    align_base + row_style
                                    if (has_row_style or align_base._link)
                                    else align_base
                                )
                                if vertical == "top":
                                    cells[col_index] = align_top(
                                        cell, spec.width, row_height, align_style
                                    )
                                elif vertical == "middle":
                                    cells[col_index] = align_middle(
                                        cell, spec.width, row_height, align_style
                                    )
                                else:
                                    cells[col_index] = align_bottom(
                                        cell, spec.width, row_height, align_style
                                    )
            else:
                cells = []
                row_cell = row_cells[index]
                for width, _cell, column in zip(widths, row_cell, columns):
                    render_options = options.update(
                        width=width,
                        justify=column.justify,
                        no_wrap=column.no_wrap,
                        overflow=column.overflow,
                        height=None,
                        highlight=column.highlight,
                    )
                    lines = render_lines(
                        _cell.renderable,
                        render_options,
                        style=get_style(_cell.style) + row_style,
                    )
                    max_height = max(max_height, len(lines))
                    cells.append(lines)

                row_height = max(len(cell) for cell in cells)
                for col_index, (width, _cell, cell) in enumerate(
                    zip(widths, row_cell, cells)
                ):
                    vertical = (
                        "bottom"
                        if header_row
                        else ("top" if footer_row else _cell.vertical)
                    )
                    align_style = get_style(_cell.style) + row_style
                    if vertical == "top":
                        aligned = align_top(cell, width, row_height, align_style)
                    elif vertical == "middle":
                        aligned = align_middle(cell, width, row_height, align_style)
                    else:
                        aligned = align_bottom(cell, width, row_height, align_style)
                    cells[col_index] = set_shape(aligned, width, max_height)

            if cells is None:
                if _box:
                    if last and show_footer:
                        yield _Segment(
                            _box.get_row(widths, "foot", edge=show_edge), border_style
                        )
                        yield new_line
                    if show_edge and row_right is not None:
                        row_buf_append(row_right)
                row_buf_append(new_line)
                yield from row_buf
            elif (
                _box
                and row_left is not None
                and row_right is not None
                and row_divider is not None
            ):
                if last and show_footer:
                    yield _Segment(
                        _box.get_row(widths, "foot", edge=show_edge), border_style
                    )
                    yield new_line
                for line_no in range(max_height):
                    if show_edge:
                        yield row_left
                    if single_column:
                        yield from cells[0][line_no]
                    else:
                        for col_index in range(last_col_index):
                            yield from cells[col_index][line_no]
                            yield row_divider
                        yield from cells[last_col_index][line_no]
                    if show_edge:
                        yield row_right
                    yield new_line
            else:
                for line_no in range(max_height):
                    for rendered_cell in cells:
                        yield from rendered_cell[line_no]
                    yield new_line

            if _box and first and show_header:
                yield _Segment(
                    _box.get_row(widths, "head", edge=show_edge), border_style
                )
                yield new_line

            end_section = row and row.end_section
            if _box and (show_lines or leading or end_section):
                if (
                    not last
                    and not (show_footer and index >= total_rows - 2)
                    and not (show_header and header_row)
                ):
                    if leading:
                        if mid_row_segment is None:
                            mid_row_segment = _Segment(
                                _box.get_row(widths, "mid", edge=show_edge),
                                border_style,
                            )
                        for _ in range(leading):
                            yield mid_row_segment
                            yield new_line
                    else:
                        if row_separator_segment is None:
                            row_separator_segment = _Segment(
                                _box.get_row(widths, "row", edge=show_edge),
                                border_style,
                            )
                        yield row_separator_segment
                        yield new_line

        if _box and show_edge:
            yield _Segment(_box.get_bottom(widths), border_style)
            yield new_line


if __name__ == "__main__":  # pragma: no cover
    from rich.console import Console
    from rich.highlighter import ReprHighlighter

    from ._timer import timer

    with timer("Table render"):
        table = Table(
            title="Star Wars Movies",
            caption="Rich example table",
            caption_justify="right",
        )

        table.add_column(
            "Released", header_style="bright_cyan", style="cyan", no_wrap=True
        )
        table.add_column("Title", style="magenta")
        table.add_column("Box Office", justify="right", style="green")

        table.add_row(
            "Dec 20, 2019",
            "Star Wars: The Rise of Skywalker",
            "$952,110,690",
        )
        table.add_row("May 25, 2018", "Solo: A Star Wars Story", "$393,151,347")
        table.add_row(
            "Dec 15, 2017",
            "Star Wars Ep. V111: The Last Jedi",
            "$1,332,539,889",
            style="on black",
            end_section=True,
        )
        table.add_row(
            "Dec 16, 2016",
            "Rogue One: A Star Wars Story",
            "$1,332,439,889",
        )

        def header(text: str) -> None:
            console.print()
            console.rule(highlight(text))
            console.print()

        console = Console()
        highlight = ReprHighlighter()
        header("Example Table")
        console.print(table, justify="center")

        table.expand = True
        header("expand=True")
        console.print(table)

        table.width = 50
        header("width=50")

        console.print(table, justify="center")

        table.width = None
        table.expand = False
        table.row_styles = ["dim", "none"]
        header("row_styles=['dim', 'none']")

        console.print(table, justify="center")

        table.width = None
        table.expand = False
        table.row_styles = ["dim", "none"]
        table.leading = 1
        header("leading=1, row_styles=['dim', 'none']")
        console.print(table, justify="center")

        table.width = None
        table.expand = False
        table.row_styles = ["dim", "none"]
        table.show_lines = True
        table.leading = 0
        header("show_lines=True, row_styles=['dim', 'none']")
        console.print(table, justify="center")
