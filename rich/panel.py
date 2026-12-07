from typing import TYPE_CHECKING

from .align import AlignMethod
from .box import ROUNDED, Box
from .cells import _is_split_cjk_pair, cell_len, split_text
from .jupyter import JupyterMixin
from .measure import Measurement, measure_renderables
from .padding import Padding, PaddingDimensions
from .segment import Segment
from .style import Style, StyleType
from .text import Span, Text, TextType

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from .console import Console, ConsoleOptions, RenderableType, RenderResult


def _unpad_text(text: Text, plain: str) -> Text:
    """Return a copy of text with one leading and one trailing pad space removed."""
    max_offset = len(plain)
    spans: list[Span] = []
    if max_offset > 0:
        for start, end, span_style in text.spans:
            new_start = max(0, start - 1)
            new_end = min(max_offset, end - 1)
            if new_start < new_end:
                spans.append(Span(new_start, new_end, span_style))
    unpadded = text.blank_copy(plain)
    unpadded.justify = None
    if unpadded.overflow == "ignore":
        unpadded.overflow = "crop"
    unpadded.spans = spans
    return unpadded


def _has_visible_content(text: str, known_cell_len: int | None = None) -> bool:
    """Return True if text contains at least one non-whitespace visible cell."""
    if not text or text.isspace():
        return False
    if text.isascii() and text.isprintable():
        return True
    parts = text.split()
    if not parts:
        return False
    stripped = parts[0] if len(parts) == 1 else "".join(parts)
    if known_cell_len is not None:
        removed = len(text) - len(stripped)
        if removed == 0:
            return known_cell_len > 0
        if removed < known_cell_len and text.count(" ") == removed:
            return True
    if stripped.isascii() and stripped.isprintable():
        return True
    return cell_len(stripped) > 0


def _apply_linked_style(
    segments: "Iterable[Segment]", base_style: Style
) -> "Iterable[Segment]":
    """Apply a linked base style using its pre-minted ``_link_id`` while preserving inner links."""
    link_id = base_style._link_id
    for text, seg_style, control in segments:
        if control is not None:
            yield Segment(text, None, control)
        else:
            applied = base_style + seg_style
            applied._link_id = (
                seg_style._link_id
                if seg_style is not None and seg_style._link
                else link_id
            )
            yield Segment(text, applied, None)


class Panel(JupyterMixin):
    """A console renderable that draws a border around its contents.

    Example:
        >>> console.print(Panel("Hello, World!"))

    Args:
        renderable (RenderableType): A console renderable object.
        box (Box): A Box instance that defines the look of the border (see :ref:`appendix_box`. Defaults to box.ROUNDED.
        title (TextType | None, optional): Optional title displayed in panel header. Defaults to None.
        title_align (AlignMethod, optional): Alignment of title. Defaults to "center".
        subtitle (TextType | None, optional): Optional subtitle displayed in panel footer. Defaults to None.
        subtitle_align (AlignMethod, optional): Alignment of subtitle. Defaults to "center".
        safe_box (bool, optional): Disable box characters that don't display on windows legacy terminal with *raster* fonts. Defaults to True.
        expand (bool, optional): If True the panel will stretch to fill the console width, otherwise it will be sized to fit the contents. Defaults to True.
        style (str, optional): The style of the panel (border and contents). Defaults to "none".
        border_style (str, optional): The style of the border. Defaults to "none".
        width (int | None, optional): Optional width of panel. Defaults to None to auto-detect.
        height (int | None, optional): Optional height of panel. Defaults to None to auto-detect.
        padding (PaddingDimensions | None): Optional padding around renderable. Defaults to 0.
        highlight (bool, optional): Enable automatic highlighting of panel title (if str). Defaults to False.
    """

    def __init__(
        self,
        renderable: "RenderableType",
        box: Box = ROUNDED,
        *,
        title: TextType | None = None,
        title_align: AlignMethod = "center",
        subtitle: TextType | None = None,
        subtitle_align: AlignMethod = "center",
        safe_box: bool | None = None,
        expand: bool = True,
        style: StyleType = "none",
        border_style: StyleType = "none",
        width: int | None = None,
        height: int | None = None,
        padding: PaddingDimensions = (0, 1),
        highlight: bool = False,
    ) -> None:
        self.renderable = renderable
        self.box = box
        self.title = title
        self.title_align: AlignMethod = title_align
        self.subtitle = subtitle
        self.subtitle_align = subtitle_align
        self.safe_box = safe_box
        self.expand = expand
        self.style = style
        self.border_style = border_style
        self.width = width
        self.height = height
        self.padding = padding
        self.highlight = highlight

    @classmethod
    def fit(
        cls,
        renderable: "RenderableType",
        box: Box = ROUNDED,
        *,
        title: TextType | None = None,
        title_align: AlignMethod = "center",
        subtitle: TextType | None = None,
        subtitle_align: AlignMethod = "center",
        safe_box: bool | None = None,
        style: StyleType = "none",
        border_style: StyleType = "none",
        width: int | None = None,
        height: int | None = None,
        padding: PaddingDimensions = (0, 1),
        highlight: bool = False,
    ) -> "Panel":
        """An alternative constructor that sets expand=False."""
        return cls(
            renderable,
            box,
            title=title,
            title_align=title_align,
            subtitle=subtitle,
            subtitle_align=subtitle_align,
            safe_box=safe_box,
            style=style,
            border_style=border_style,
            width=width,
            height=height,
            padding=padding,
            highlight=highlight,
            expand=False,
        )

    @staticmethod
    def _format_label(
        label: TextType | None,
        console: "Console | None" = None,
        markup: bool | None = None,
    ) -> Text | None:
        if not label:
            return None
        if isinstance(label, str):
            text = (
                console.render_str(label, markup=markup, highlight=False)
                if console is not None
                else Text.from_markup(label)
            )
        else:
            text = label.copy()
        text.end = ""
        text.plain = text.plain.replace("\n", " ")
        text.no_wrap = True
        text.expand_tabs()
        text.pad(1)
        return text

    def _resolve_labels(
        self, console: "Console", options: "ConsoleOptions"
    ) -> tuple[Text | None, Text | None]:
        cls = type(self)
        title = (
            self._format_label(self.title, console, options.markup)
            if cls._title is Panel._title
            else self._title
        )
        subtitle = (
            self._format_label(self.subtitle, console, options.markup)
            if cls._subtitle is Panel._subtitle
            else self._subtitle
        )
        return title, subtitle

    @property
    def _title(self) -> Text | None:
        return self._format_label(self.title)

    @property
    def _subtitle(self) -> Text | None:
        return self._format_label(self.subtitle)

    def __rich_console__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> "RenderResult":
        _padding = Padding.unpack(self.padding)
        renderable = (
            Padding(self.renderable, _padding) if any(_padding) else self.renderable
        )
        style = console.get_style(self.style)
        raw_border_style = console.get_style(self.border_style)
        border_style = style + raw_border_style
        has_style_link = bool(style._link)
        has_border_link = bool(border_style._link)
        width = (
            options.max_width
            if self.width is None
            else min(options.max_width, self.width)
        )

        safe_box: bool = console.safe_box if self.safe_box is None else self.safe_box
        box = self.box.substitute(options, safe=safe_box)

        def align_text(
            text: Text,
            width: int,
            align: str,
            character: str,
            style: Style,
            padded_length: int | None = None,
        ) -> Text | None:
            """Gets new aligned text.

            Args:
                text (Text): Title or subtitle text.
                width (int): Desired width.
                align (str): Alignment.
                character (str): Character for alignment.
                style (Style): Border style
                padded_length (int | None, optional): Precomputed cell length of text.plain.

            Returns:
                Text | None: New text instance, or None if no visible text fits.
            """
            text = text.copy()
            padded_plain = text.plain
            if padded_length is None:
                padded_length = cell_len(padded_plain)
            if padded_length <= width:
                excess_space = width - padded_length
            else:
                can_unpad = (
                    len(padded_plain) >= 2
                    and padded_plain[0] == " "
                    and padded_plain[-1] == " "
                )
                raw_plain = padded_plain[1:-1] if can_unpad else padded_plain
                if not raw_plain:
                    return None

                if can_unpad and "\u200d" in raw_plain:
                    raw_length = cell_len(raw_plain)
                else:
                    raw_length = padded_length - 2 if can_unpad else padded_length
                if raw_length == 0:
                    return None

                if not _has_visible_content(raw_plain, raw_length):
                    # Whitespace-only title/subtitle: crop without fabricating an ellipsis.
                    text.plain = split_text(padded_plain, width)[0]
                    text.overflow = "crop"
                    excess_space = 0
                else:
                    is_ellipsis = text.overflow == "ellipsis"
                    target_width = width - 1 if is_ellipsis else width

                    def _crop_prefix(source: str) -> tuple[str, bool, bool]:
                        if target_width <= 0:
                            return "", False, False
                        prefix = split_text(source, target_width)[0]
                        trimmed = _is_split_cjk_pair(source, prefix)
                        if trimmed:
                            prefix = prefix[:-1]
                        survives = _has_visible_content(
                            prefix, target_width - 1 if trimmed else target_width
                        )
                        return prefix, trimmed, survives

                    def _finalize_prefix(
                        source: str, prefix: str, trimmed: bool
                    ) -> tuple[str, int]:
                        if (
                            not trimmed
                            and is_ellipsis
                            and prefix.endswith(" ")
                            and not source.startswith(prefix)
                        ):
                            return f"{prefix[:-1]}…", 1
                        return (f"{prefix}…" if is_ellipsis else prefix), int(trimmed)

                    def fits_literal_ellipsis() -> bool:
                        return (
                            is_ellipsis
                            and "…" in raw_plain
                            and not _has_visible_content(raw_plain.replace("…", ""))
                            and _has_visible_content(
                                split_text(raw_plain, width)[0], width
                            )
                        )

                    prefix, trimmed, survives = _crop_prefix(padded_plain)
                    if survives:
                        text.plain, excess_space = _finalize_prefix(
                            padded_plain, prefix, trimmed
                        )
                    elif can_unpad:
                        if raw_length <= width:
                            text = _unpad_text(text, raw_plain)
                            excess_space = width - raw_length
                        else:
                            prefix, trimmed, survives = _crop_prefix(raw_plain)
                            if not survives and not fits_literal_ellipsis():
                                return None
                            final_plain, excess_space = _finalize_prefix(
                                raw_plain, prefix, trimmed
                            )
                            text = _unpad_text(text, final_plain)
                    elif not fits_literal_ellipsis():
                        return None
                    else:
                        text.plain = f"{prefix}…"
                        excess_space = 1 if trimmed else 0

            if text.overflow == "ignore":
                text.overflow = "crop"
            text.justify = None

            if text.style:
                resolved_style = console.get_style(text.style)
                if resolved_style:
                    text.stylize_before(resolved_style)
                    text.style = ""
            if style:
                text.stylize_before(style)

            if excess_space:
                if align == "left":
                    return Text.assemble(
                        text,
                        (character * excess_space, style),
                        no_wrap=True,
                        end="",
                    )
                elif align == "center":
                    left = excess_space // 2
                    return Text.assemble(
                        (character * left, style),
                        text,
                        (character * (excess_space - left), style),
                        no_wrap=True,
                        end="",
                    )
                else:
                    return Text.assemble(
                        (character * excess_space, style),
                        text,
                        no_wrap=True,
                        end="",
                    )
            return text

        title_text, subtitle_text = self._resolve_labels(console, options)

        child_width = (
            width - 2
            if self.expand
            else console.measure(
                renderable, options=options.update_width(width - 2)
            ).maximum
        )
        child_height = self.height or options.height or None
        if child_height:
            child_height -= 2
        title_length: int | None = None
        if title_text is not None and child_width < width - 2:
            title_length = cell_len(title_text.plain)
            child_width = min(width - 2, max(child_width, title_length + 2))
        subtitle_length: int | None = None
        if subtitle_text is not None and child_width < width - 2:
            subtitle_length = cell_len(subtitle_text.plain)
            child_width = min(width - 2, max(child_width, subtitle_length + 2))

        width = child_width + 2
        child_options = options.update(
            width=child_width, height=child_height, highlight=self.highlight
        )
        lines = console.render_lines(
            renderable, child_options, style=None if has_style_link else style
        )

        label_style = (
            border_style.update_link(None) if has_border_link else border_style
        )
        body_style: Style | None = None
        if has_style_link:
            body_style = style.copy()
            if not raw_border_style._link:
                body_style._link_id = border_style._link_id

        line_start = Segment(box.mid_left, border_style)
        line_end = Segment(f"{box.mid_right}", border_style)
        new_line = Segment.line()

        def _render_label_bar(
            label: Text | None,
            label_align: str,
            label_length: int | None,
            get_solid: "Callable[[Iterable[int]], str]",
            left_cap: str,
            fill_char: str,
            right_cap: str,
        ) -> "Iterable[Segment]":
            if label is None or width <= 4:
                yield Segment(get_solid([width - 2]), border_style)
                return
            aligned = align_text(
                label, width - 4, label_align, fill_char, label_style, label_length
            )
            if aligned is None:
                yield Segment(get_solid([width - 2]), border_style)
                return
            yield Segment(left_cap, border_style)
            rendered = console.render(
                aligned,
                child_options.update(
                    width=width - 4, justify="default", overflow="crop"
                ),
            )
            if has_border_link:
                yield from _apply_linked_style(rendered, border_style)
            else:
                yield from rendered
            yield Segment(right_cap, border_style)

        yield from _render_label_bar(
            title_text,
            self.title_align,
            title_length,
            box.get_top,
            box.top_left + box.top,
            box.top,
            box.top + box.top_right,
        )
        yield new_line
        for line in lines:
            yield line_start
            if body_style is not None:
                yield from _apply_linked_style(line, body_style)
            else:
                yield from line
            yield line_end
            yield new_line
        yield from _render_label_bar(
            subtitle_text,
            self.subtitle_align,
            subtitle_length,
            box.get_bottom,
            box.bottom_left + box.bottom,
            box.bottom,
            box.bottom + box.bottom_right,
        )
        yield new_line

    def __rich_measure__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> "Measurement":
        if self.width is not None:
            return Measurement(self.width, self.width)

        _title, _subtitle = self._resolve_labels(console, options)
        _, right, _, left = Padding.unpack(self.padding)
        padding = left + right

        width = (
            measure_renderables(
                console,
                options.update_width(options.max_width - padding - 2),
                [self.renderable],
            ).maximum
            + padding
            + 2
        )
        if _title is not None:
            width = max(width, min(options.max_width, _title.cell_len + 4))
        if _subtitle is not None:
            width = max(width, min(options.max_width, _subtitle.cell_len + 4))
        return Measurement(width, width)


if __name__ == "__main__":  # pragma: no cover
    from .console import Console

    c = Console()

    from .box import DOUBLE, ROUNDED
    from .padding import Padding

    p = Panel(
        "Hello, World!",
        title="rich.Panel",
        style="white on blue",
        box=DOUBLE,
        padding=1,
    )

    c.print()
    c.print(p)
