from typing import TYPE_CHECKING

from .align import AlignMethod
from .box import ROUNDED, Box
from .cells import cell_len, get_character_cell_size, split_text
from .jupyter import JupyterMixin
from .measure import Measurement, measure_renderables
from .padding import Padding, PaddingDimensions
from .segment import Segment
from .style import Style, StyleType
from .text import Span, Text, TextType

if TYPE_CHECKING:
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


def _is_split_cjk_pair(source: str, prefix: str) -> bool:
    """Return True if prefix splits an exact 2-char '——' or '……' pair in source."""
    if not prefix:
        return False
    ch = prefix[-1]
    if ch not in ("—", "…"):
        return False
    prefix_len = len(prefix)
    return (
        prefix_len < len(source)
        and source.startswith(prefix)
        and source[prefix_len] == ch
        and (prefix_len < 2 or (prefix[-2] != ch and prefix[-2] != "\u200d"))
        and (prefix_len + 1 >= len(source) or source[prefix_len + 1] != ch)
    )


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

    @property
    def _title(self) -> Text | None:
        if self.title:
            title_text = (
                Text.from_markup(self.title)
                if isinstance(self.title, str)
                else self.title.copy()
            )
            title_text.end = ""
            title_text.plain = title_text.plain.replace("\n", " ")
            title_text.no_wrap = True
            title_text.expand_tabs()
            title_text.pad(1)
            return title_text
        return None

    @property
    def _subtitle(self) -> Text | None:
        if self.subtitle:
            subtitle_text = (
                Text.from_markup(self.subtitle)
                if isinstance(self.subtitle, str)
                else self.subtitle.copy()
            )
            subtitle_text.end = ""
            subtitle_text.plain = subtitle_text.plain.replace("\n", " ")
            subtitle_text.no_wrap = True
            subtitle_text.expand_tabs()
            subtitle_text.pad(1)
            return subtitle_text
        return None

    def __rich_console__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> "RenderResult":
        _padding = Padding.unpack(self.padding)
        renderable = (
            Padding(self.renderable, _padding) if any(_padding) else self.renderable
        )
        style = console.get_style(self.style)
        border_style = style + console.get_style(self.border_style)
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
                if text.overflow == "ignore":
                    text.overflow = "crop"
                text.justify = None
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

                has_zwj = "\u200d" in raw_plain
                if can_unpad:
                    raw_length = cell_len(raw_plain) if has_zwj else padded_length - 2
                else:
                    raw_length = padded_length
                if raw_length == 0:
                    return None

                if not _has_visible_content(raw_plain, raw_length):
                    # Whitespace-only title/subtitle: crop without fabricating an ellipsis.
                    text.plain = split_text(padded_plain, width)[0]
                    text.overflow = "crop"
                    text.justify = None
                    excess_space = 0
                else:
                    is_ellipsis = text.overflow == "ellipsis"
                    target_width = width - 1 if is_ellipsis else width

                    skip_padded = False
                    if can_unpad and not has_zwj:
                        if target_width <= 1:
                            skip_padded = True
                        elif target_width == 2:
                            first_char = raw_plain[0]
                            if first_char == " " or (
                                not first_char.isascii()
                                and get_character_cell_size(first_char) > 1
                            ):
                                skip_padded = True

                    padded_prefix = ""
                    padded_pair_trimmed = False
                    padded_survives = False
                    if not skip_padded and target_width > 0:
                        padded_prefix = split_text(padded_plain, target_width)[0]
                        if _is_split_cjk_pair(padded_plain, padded_prefix):
                            padded_prefix = padded_prefix[:-1]
                            padded_pair_trimmed = True
                        padded_survives = _has_visible_content(
                            padded_prefix,
                            target_width - 1 if padded_pair_trimmed else target_width,
                        )

                    def fits_literal_ellipsis() -> bool:
                        return (
                            is_ellipsis
                            and "…" in raw_plain
                            and not _has_visible_content(raw_plain.replace("…", ""))
                            and _has_visible_content(
                                split_text(raw_plain, width)[0], width
                            )
                        )

                    if padded_survives:
                        if padded_pair_trimmed:
                            excess_space = 1
                        elif (
                            is_ellipsis
                            and padded_prefix.endswith(" ")
                            and not padded_plain.startswith(padded_prefix)
                        ):
                            padded_prefix = padded_prefix[:-1]
                            excess_space = 1
                        else:
                            excess_space = 0
                        text.plain = (
                            f"{padded_prefix}…" if is_ellipsis else padded_prefix
                        )
                        if text.overflow == "ignore":
                            text.overflow = "crop"
                        text.justify = None
                    elif can_unpad:
                        if raw_length <= width:
                            text = _unpad_text(text, raw_plain)
                            excess_space = width - raw_length
                        else:
                            raw_prefix = (
                                split_text(raw_plain, target_width)[0]
                                if target_width > 0
                                else ""
                            )
                            raw_pair_trimmed = _is_split_cjk_pair(raw_plain, raw_prefix)
                            if raw_pair_trimmed:
                                raw_prefix = raw_prefix[:-1]
                            raw_survives = target_width > 0 and _has_visible_content(
                                raw_prefix,
                                target_width - 1 if raw_pair_trimmed else target_width,
                            )
                            if not raw_survives and not fits_literal_ellipsis():
                                return None
                            if raw_pair_trimmed:
                                excess_space = 1
                            elif (
                                is_ellipsis
                                and raw_prefix.endswith(" ")
                                and not raw_plain.startswith(raw_prefix)
                            ):
                                raw_prefix = raw_prefix[:-1]
                                excess_space = 1
                            else:
                                excess_space = 0
                            final_plain = (
                                f"{raw_prefix}…" if is_ellipsis else raw_prefix
                            )
                            text = _unpad_text(text, final_plain)
                    elif not fits_literal_ellipsis():
                        return None
                    else:
                        text.plain = f"{padded_prefix}…"
                        text.justify = None
                        excess_space = 1 if padded_pair_trimmed else 0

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

        title_text = self._title
        subtitle_text = self._subtitle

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
        lines = console.render_lines(renderable, child_options, style=style)

        line_start = Segment(box.mid_left, border_style)
        line_end = Segment(f"{box.mid_right}", border_style)
        new_line = Segment.line()
        if title_text is None or width <= 4:
            yield Segment(box.get_top([width - 2]), border_style)
        else:
            aligned_title = align_text(
                title_text,
                width - 4,
                self.title_align,
                box.top,
                border_style,
                title_length,
            )
            if aligned_title is None:
                yield Segment(box.get_top([width - 2]), border_style)
            else:
                yield Segment(box.top_left + box.top, border_style)
                yield from console.render(
                    aligned_title,
                    child_options.update(
                        width=width - 4, justify="default", overflow="crop"
                    ),
                )
                yield Segment(box.top + box.top_right, border_style)

        yield new_line
        for line in lines:
            yield line_start
            yield from line
            yield line_end
            yield new_line

        if subtitle_text is None or width <= 4:
            yield Segment(box.get_bottom([width - 2]), border_style)
        else:
            aligned_subtitle = align_text(
                subtitle_text,
                width - 4,
                self.subtitle_align,
                box.bottom,
                border_style,
                subtitle_length,
            )
            if aligned_subtitle is None:
                yield Segment(box.get_bottom([width - 2]), border_style)
            else:
                yield Segment(box.bottom_left + box.bottom, border_style)
                yield from console.render(
                    aligned_subtitle,
                    child_options.update(
                        width=width - 4, justify="default", overflow="crop"
                    ),
                )
                yield Segment(box.bottom + box.bottom_right, border_style)

        yield new_line

    def __rich_measure__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> "Measurement":
        if self.width is not None:
            return Measurement(self.width, self.width)

        _title = self._title
        _subtitle = self._subtitle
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
