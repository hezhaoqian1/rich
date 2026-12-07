from abc import ABC, abstractmethod
from itertools import islice
from operator import itemgetter
from threading import RLock
from typing import TYPE_CHECKING, Iterable, NamedTuple, Sequence

from ._ratio import ratio_resolve
from .align import Align
from .console import Console, ConsoleOptions, RenderableType, RenderResult
from .highlighter import ReprHighlighter
from .measure import Measurement
from .panel import Panel
from .pretty import Pretty
from .region import Region
from .repr import Result, rich_repr
from .segment import Segment
from .style import StyleType
from .text import Text

if TYPE_CHECKING:
    from rich.tree import Tree


class LayoutRender(NamedTuple):
    """An individual layout render."""

    region: Region
    render: list[list[Segment]]


RegionMap = dict["Layout", Region]
RenderMap = dict["Layout", LayoutRender]


def _intersect_region(a: Region, b: Region) -> Region:
    """Return the intersection of two regions."""
    x = max(a.x, b.x)
    y = max(a.y, b.y)
    width = max(0, min(a.x + a.width, b.x + b.width) - x)
    height = max(0, min(a.y + a.height, b.y + b.height) - y)
    return Region(x, y, width, height)


class LayoutError(Exception):
    """Layout related error."""


class NoSplitter(LayoutError):
    """Requested splitter does not exist."""


class _Placeholder:
    """An internal renderable used as a Layout placeholder."""

    highlighter = ReprHighlighter()

    def __init__(self, layout: "Layout", style: StyleType = "") -> None:
        self.layout = layout
        self.style = style

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        width = max(0, options.max_width)
        height = (
            options.size.height if options.height is None else max(0, options.height)
        )
        if width <= 0 or height <= 0:
            return
        layout = self.layout
        title = (
            f"{layout.name!r} ({width} x {height})"
            if layout.name
            else f"({width} x {height})"
        )
        yield Panel(
            Align.center(Pretty(layout), vertical="middle"),
            style=self.style,
            title=self.highlighter(title),
            border_style="blue",
            height=height,
        )


_ASCII_TREE_ICONS = str.maketrans({"⬌": "-", "⬍": "|"})
_ROW_TREE_ICON = "[layout.tree.row]⬌"
_COLUMN_TREE_ICON = "[layout.tree.column]⬍"
_BUILTIN_TREE_ICONS: frozenset[str] = frozenset((_ROW_TREE_ICON, _COLUMN_TREE_ICON))


class _TreeIcon:
    """An internal renderable for a Layout.tree splitter icon."""

    __slots__ = ("_icon",)

    def __init__(self, icon: str) -> None:
        self._icon = icon

    def _resolve(self, console: Console, options: ConsoleOptions) -> Text:
        markup = True if self._icon in _BUILTIN_TREE_ICONS else options.markup
        text = console.render_str(self._icon, markup=markup, highlight=False)
        if options.ascii_only:
            plain = text.plain
            ascii_plain = plain.translate(_ASCII_TREE_ICONS)
            if ascii_plain != plain:
                text.plain = ascii_plain
        return text

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        yield self._resolve(console, options)

    def __rich_measure__(
        self, console: Console, options: ConsoleOptions
    ) -> Measurement:
        return self._resolve(console, options).__rich_measure__(console, options)


class Splitter(ABC):
    """Base class for a splitter."""

    name: str = ""

    @abstractmethod
    def get_tree_icon(self) -> str:
        """Get the icon (emoji) used in layout.tree"""

    @abstractmethod
    def divide(
        self, children: Sequence["Layout"], region: Region
    ) -> Iterable[tuple["Layout", Region]]:
        """Divide a region amongst several child layouts.

        Args:
            children (Sequence(Layout)): A number of child layouts.
            region (Region): A rectangular region to divide.
        """


class RowSplitter(Splitter):
    """Split a layout region in to rows."""

    name = "row"

    def get_tree_icon(self) -> str:
        return _ROW_TREE_ICON

    def divide(
        self, children: Sequence["Layout"], region: Region
    ) -> Iterable[tuple["Layout", Region]]:
        x, y, width, height = region
        render_widths = ratio_resolve(width, children)
        offset = 0
        _Region = Region
        for child, child_width in zip(children, render_widths):
            yield child, _Region(x + offset, y, child_width, height)
            offset += child_width


class ColumnSplitter(Splitter):
    """Split a layout region in to columns."""

    name = "column"

    def get_tree_icon(self) -> str:
        return _COLUMN_TREE_ICON

    def divide(
        self, children: Sequence["Layout"], region: Region
    ) -> Iterable[tuple["Layout", Region]]:
        x, y, width, height = region
        render_heights = ratio_resolve(height, children)
        offset = 0
        _Region = Region
        for child, child_height in zip(children, render_heights):
            yield child, _Region(x, y + offset, width, child_height)
            offset += child_height


@rich_repr
class Layout:
    """A renderable to divide a fixed height in to rows or columns.

    Args:
        renderable (RenderableType, optional): Renderable content, or None for placeholder. Defaults to None.
        name (str, optional): Optional identifier for Layout. Defaults to None.
        size (int, optional): Optional fixed size of layout. Defaults to None.
        minimum_size (int, optional): Minimum size of layout. Defaults to 1.
        ratio (int, optional): Optional ratio for flexible layout. Defaults to 1.
        visible (bool, optional): Visibility of layout. Defaults to True.
    """

    splitters = {"row": RowSplitter, "column": ColumnSplitter}

    def __init__(
        self,
        renderable: RenderableType | None = None,
        *,
        name: str | None = None,
        size: int | None = None,
        minimum_size: int = 1,
        ratio: int = 1,
        visible: bool = True,
    ) -> None:
        self._renderable: RenderableType = (
            _Placeholder(self) if renderable is None else renderable
        )
        self.size = size
        self.minimum_size = minimum_size
        self.ratio = ratio
        self.name = name
        self.visible = visible
        self.splitter: Splitter = self.splitters["column"]()
        self._children: list[Layout] = []
        self._render_map: RenderMap = {}
        self._lock = RLock()

    def __rich_repr__(self) -> Result:
        yield "name", self.name, None
        yield "size", self.size, None
        yield "minimum_size", self.minimum_size, 1
        yield "ratio", self.ratio, 1

    @property
    def renderable(self) -> RenderableType:
        """Layout renderable."""
        return self if self.children else self._renderable

    @property
    def children(self) -> list["Layout"]:
        """Gets (visible) layout children."""
        return [child for child in self._children if child.visible]

    @property
    def map(self) -> RenderMap:
        """Get a map of the last render."""
        return self._render_map

    def get(self, name: str) -> "Layout | None":
        """Get a named layout, or None if it doesn't exist.

        Args:
            name (str): Name of layout.

        Returns:
            Layout | None: Layout instance or None if no layout was found.
        """
        if self.name == name:
            return self
        else:
            for child in self._children:
                named_layout = child.get(name)
                if named_layout is not None:
                    return named_layout
        return None

    def __getitem__(self, name: str) -> "Layout":
        layout = self.get(name)
        if layout is None:
            raise KeyError(f"No layout with name {name!r}")
        return layout

    @property
    def tree(self) -> "Tree":
        """Get a tree renderable to show layout structure."""
        from rich.styled import Styled
        from rich.table import Table
        from rich.tree import Tree

        def summary(layout: "Layout") -> Table:
            icon = _TreeIcon(layout.splitter.get_tree_icon())

            table = Table.grid(padding=(0, 1, 0, 0))

            text: RenderableType = (
                Pretty(layout) if layout.visible else Styled(Pretty(layout), "dim")
            )
            table.add_row(icon, text)
            _summary = table
            return _summary

        layout = self
        tree = Tree(
            summary(layout),
            guide_style=f"layout.tree.{layout.splitter.name}",
            highlight=True,
        )

        def recurse(tree: "Tree", layout: "Layout") -> None:
            for child in layout._children:
                recurse(
                    tree.add(
                        summary(child),
                        guide_style=f"layout.tree.{child.splitter.name}",
                    ),
                    child,
                )

        recurse(tree, self)
        return tree

    def split(
        self,
        *layouts: "Layout | RenderableType",
        splitter: Splitter | str = "column",
    ) -> None:
        """Split the layout in to multiple sub-layouts.

        Args:
            *layouts (Layout): Positional arguments should be (sub) Layout instances.
            splitter (Splitter | str): Splitter instance or name of splitter.
        """
        _layouts = [
            layout if isinstance(layout, Layout) else Layout(layout)
            for layout in layouts
        ]
        try:
            self.splitter = (
                splitter
                if isinstance(splitter, Splitter)
                else self.splitters[splitter]()
            )
        except KeyError:
            raise NoSplitter(f"No splitter called {splitter!r}")
        self._children[:] = _layouts

    def add_split(self, *layouts: "Layout | RenderableType") -> None:
        """Add a new layout(s) to existing split.

        Args:
            *layouts (Layout | RenderableType): Positional arguments should be renderables or (sub) Layout instances.

        """
        _layouts = (
            layout if isinstance(layout, Layout) else Layout(layout)
            for layout in layouts
        )
        self._children.extend(_layouts)

    def split_row(self, *layouts: "Layout | RenderableType") -> None:
        """Split the layout in to a row (layouts side by side).

        Args:
            *layouts (Layout): Positional arguments should be (sub) Layout instances.
        """
        self.split(*layouts, splitter="row")

    def split_column(self, *layouts: "Layout | RenderableType") -> None:
        """Split the layout in to a column (layouts stacked on top of each other).

        Args:
            *layouts (Layout): Positional arguments should be (sub) Layout instances.
        """
        self.split(*layouts, splitter="column")

    def unsplit(self) -> None:
        """Reset splits to initial state."""
        del self._children[:]

    def update(self, renderable: RenderableType) -> None:
        """Update renderable.

        Args:
            renderable (RenderableType): New renderable object.
        """
        with self._lock:
            self._renderable = renderable

    def refresh_screen(self, console: "Console", layout_name: str) -> None:
        """Refresh a sub-layout.

        Args:
            console (Console): Console instance where Layout is to be rendered.
            layout_name (str): Name of layout.
        """
        with self._lock:
            layout = self[layout_name]
            region, _lines = self._render_map[layout]
            x, y, width, height = region
            if width <= 0 or height <= 0:
                lines: list[list[Segment]] = []
            else:
                lines = console.render_lines(
                    layout, console.options.update_dimensions(width, height)
                )
            self._render_map[layout] = LayoutRender(region, lines)
            console.update_screen_lines(lines, x, y)

    def _make_clipped_region_map(
        self, width: int, height: int
    ) -> dict["Layout", tuple[Region, Region]]:
        """Create a dict that maps each layout to its (region, clipped_region)."""
        root_region = Region(0, 0, width, height)
        root_clip = Region(0, 0, max(0, width), max(0, height))
        stack: list[tuple[Layout, Region, Region]] = [(self, root_region, root_clip)]
        push = stack.append
        pop = stack.pop
        layout_regions: list[tuple[Layout, Region, Region]] = []
        append_layout_region = layout_regions.append
        intersect = _intersect_region
        while stack:
            layout, region, clip = pop()
            append_layout_region((layout, region, clip))
            children = layout.children
            if children:
                for child, child_region in layout.splitter.divide(children, region):
                    push((child, child_region, intersect(clip, child_region)))

        return {
            layout: (region, clip)
            for layout, region, clip in sorted(layout_regions, key=itemgetter(2))
        }

    def _make_region_map(self, width: int, height: int) -> RegionMap:
        """Create a dict that maps layout on to Region."""
        return {
            layout: region
            for layout, (region, _clip) in sorted(
                self._make_clipped_region_map(width, height).items(),
                key=lambda item: item[1][0],
            )
        }

    def render(self, console: Console, options: ConsoleOptions) -> RenderMap:
        """Render the sub_layouts.

        Args:
            console (Console): Console instance.
            options (ConsoleOptions): Console options.

        Returns:
            RenderMap: A dict that maps Layout on to a tuple of Region, lines
        """
        render_width = max(0, options.max_width)
        render_height = (
            console.height if options.height is None else max(0, options.height)
        )
        clipped_map = self._make_clipped_region_map(render_width, render_height)
        render_map: dict["Layout", "LayoutRender"] = {}
        render_lines = console.render_lines
        update_dimensions = options.update_dimensions
        adjust_line_length = Segment.adjust_line_length
        divide_segments = Segment.divide

        for layout, (region, clip) in clipped_map.items():
            if layout.children:
                continue
            if clip.width <= 0 or clip.height <= 0:
                render_map[layout] = LayoutRender(clip, [])
                continue
            lines = render_lines(
                layout.renderable, update_dimensions(region.width, region.height)
            )
            if clip == region:
                render_map[layout] = LayoutRender(region, lines)
                continue
            top_crop = clip.y - region.y
            lines = lines[top_crop : top_crop + clip.height]
            left_crop = clip.x - region.x
            if left_crop > 0:
                right_cut = left_crop + clip.width
                clipped_lines: list[list[Segment]] = []
                for line in lines:
                    parts = list(divide_segments(line, (left_crop, right_cut)))
                    sliced = parts[1] if len(parts) > 1 else []
                    clipped_lines.append(
                        adjust_line_length(sliced, clip.width, pad=True)
                    )
                lines = clipped_lines
            elif clip.width != region.width:
                lines = [
                    adjust_line_length(line, clip.width, pad=True) for line in lines
                ]
            render_map[layout] = LayoutRender(clip, lines)
        return render_map

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        with self._lock:
            width = max(0, options.max_width)
            height = (
                console.height if options.height is None else max(0, options.height)
            )
            render_map = self.render(console, options.update_dimensions(width, height))
            self._render_map = render_map
            if width <= 0 or height <= 0:
                return
            layout_lines: list[list[Segment]] = [[] for _ in range(height)]
            row_widths = [0] * height
            _islice = islice
            _Segment = Segment
            for region, lines in sorted(render_map.values(), key=itemgetter(0)):
                x, y, layout_width, layout_height = region
                start_y = max(0, y)
                end_y = min(height, y + layout_height)
                if start_y >= end_y:
                    continue
                line_iter: Iterable[list[Segment]] = (
                    _islice(lines, start_y - y, None) if y < 0 else lines
                )
                effective_width = max(0, layout_width)
                for row_index, line in zip(range(start_y, end_y), line_iter):
                    row = layout_lines[row_index]
                    row_width = row_widths[row_index]
                    gap = x - row_width
                    if gap > 0 and effective_width > 0:
                        row.append(_Segment(" " * gap))
                        row_width = x
                    row.extend(line)
                    row_widths[row_index] = row_width + effective_width

            new_line = _Segment.line()
            for layout_row in layout_lines:
                yield from layout_row
                yield new_line


if __name__ == "__main__":
    from rich.console import Console

    console = Console()
    layout = Layout()

    layout.split_column(
        Layout(name="header", size=3),
        Layout(ratio=1, name="main"),
        Layout(size=10, name="footer"),
    )

    layout["main"].split_row(Layout(name="side"), Layout(name="body", ratio=2))

    layout["body"].split_row(Layout(name="content", ratio=2), Layout(name="s2"))

    layout["s2"].split_column(
        Layout(name="top"), Layout(name="middle"), Layout(name="bottom")
    )

    layout["side"].split_column(Layout(layout.tree, name="left1"), Layout(name="left2"))

    layout["content"].update("foo")

    console.print(layout)
