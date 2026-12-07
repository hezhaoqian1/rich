from .align import AlignMethod
from .cells import (
    _is_single_cell_widths,
    _is_split_cjk_pair,
    cell_len,
    set_cell_size,
    split_graphemes,
)
from .console import Console, ConsoleOptions, RenderResult
from .jupyter import JupyterMixin
from .measure import Measurement
from .segment import Segment
from .style import Style
from .text import Text


def _first_grapheme_width(characters: str) -> int:
    """Return the cell width of the first visible grapheme in ``characters``."""
    if _is_single_cell_widths(characters):
        return 1
    spans, _ = split_graphemes(characters)
    for _, _, span_width in spans:
        if span_width:
            return span_width
    return 1


def _left_rule_chars(characters: str, chars_len: int, width: int) -> str:
    """Build a left-side rule fill of ``width`` cells.

    If truncating a repeated multi-cell character introduces a synthetic trailing space
    at the split boundary, shift that padding space to the outer left edge so the
    title remains separated by a single space.
    """
    left_chars = characters * (width // chars_len + 1)
    left_plain = set_cell_size(left_chars, width)
    if left_plain.endswith(" ") and not left_chars.startswith(left_plain):
        shifted = " " + left_plain[:-1]
        if "\u200d" not in left_plain or cell_len(shifted) == width:
            return shifted
    return left_plain


def _truncate_title(title_text: Text, max_width: int) -> None:
    """Truncate ``title_text`` with an ellipsis without synthetic split spaces or broken CJK pairs."""
    plain = title_text.plain
    if cell_len(plain) <= max_width:
        return
    if max_width <= 0:
        title_text.plain = ""
        return
    prefix = set_cell_size(plain, max_width - 1)
    if prefix.endswith(" ") and not plain.startswith(prefix):
        prefix = prefix[:-1]
    elif _is_split_cjk_pair(plain, prefix):
        prefix = prefix[:-1]
    title_text.plain = f"{prefix}…"


class Rule(JupyterMixin):
    """A console renderable to draw a horizontal rule (line).

    Args:
        title (str | Text, optional): Text to render in the rule. Defaults to "".
        characters (str, optional): Character(s) used to draw the line. Defaults to "─".
        style (StyleType, optional): Style of Rule. Defaults to "rule.line".
        end (str, optional): Character at end of Rule. defaults to "\\\\n"
        align (str, optional): How to align the title, one of "left", "center", or "right". Defaults to "center".
    """

    def __init__(
        self,
        title: str | Text = "",
        *,
        characters: str = "─",
        style: str | Style = "rule.line",
        end: str = "\n",
        align: AlignMethod = "center",
    ) -> None:
        if cell_len(characters) < 1:
            raise ValueError(
                "'characters' argument must have a cell width of at least 1"
            )
        if align not in ("left", "center", "right"):
            raise ValueError(
                f'invalid value for align, expected "left", "center", "right" (not {align!r})'
            )
        self.title = title
        self.characters = characters
        self.style = style
        self.end = end
        self.align = align

    def __repr__(self) -> str:
        return f"Rule({self.title!r}, {self.characters!r})"

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        width = options.max_width

        characters = (
            "-"
            if (options.ascii_only and not self.characters.isascii())
            else self.characters
        )

        chars_len = cell_len(characters)
        if not self.title:
            yield self._rule_line(chars_len, width, characters)
            return

        if isinstance(self.title, Text):
            title_text = self.title.copy()
        else:
            title_text = console.render_str(
                self.title,
                style="rule.text",
                markup=options.markup,
                highlight=options.highlight,
            )

        title_text.plain = title_text.plain.replace("\n", " ")
        title_text.expand_tabs()

        first_char_width = _first_grapheme_width(characters)
        required_space = (
            (first_char_width + 1) * 2
            if self.align == "center"
            else first_char_width + 1
        )
        truncate_width = max(0, width - required_space)
        if not truncate_width:
            yield self._rule_line(chars_len, width, characters)
            return

        rule_text = Text(end=self.end, justify="default", no_wrap=True)
        if self.align == "center":
            _truncate_title(title_text, truncate_width)
            side_width = (width - cell_len(title_text.plain)) // 2
            left_plain = _left_rule_chars(characters, chars_len, side_width - 1)
            right_length = width - cell_len(left_plain) - cell_len(title_text.plain) - 2
            right = Text(characters * (right_length // chars_len + 1))
            right.plain = set_cell_size(right.plain, right_length)
            line_style = console.get_style(self.style, default=Style.null())
            if line_style._link:
                line_style = line_style.copy()
                title_text.end = ""
                title_text.justify = "default"
                title_text.overflow = "ignore"
                title_text.no_wrap = True
                yield Segment(left_plain + " ", line_style)
                yield from console.render(title_text, options)
                yield Segment(" " + right.plain, line_style)
                if self.end:
                    yield Segment(self.end)
                return
            rule_text.append(left_plain + " ", self.style)
            rule_text.append(title_text)
            rule_text.append(" " + right.plain, self.style)
        elif self.align == "left":
            _truncate_title(title_text, truncate_width)
            rule_text.append(title_text)
            rule_text.append(" ")
            right_length = width - rule_text.cell_len
            right = Text(characters * (right_length // chars_len + 1))
            right.plain = set_cell_size(right.plain, right_length)
            rule_text.append(right.plain, self.style)
        elif self.align == "right":
            _truncate_title(title_text, truncate_width)
            left_length = width - title_text.cell_len - 1
            left_plain = _left_rule_chars(characters, chars_len, left_length)
            rule_text.append(left_plain, self.style)
            rule_text.append(" ")
            rule_text.append(title_text)

        rule_text.plain = set_cell_size(rule_text.plain, width)
        yield rule_text

    def _rule_line(
        self, chars_len: int, width: int, characters: str | None = None
    ) -> Text:
        chars = self.characters if characters is None else characters
        rule_text = Text(
            chars * ((width // chars_len) + 1),
            self.style,
            justify="default",
            no_wrap=True,
            end=self.end,
        )
        rule_text.plain = set_cell_size(rule_text.plain, width)
        return rule_text

    def __rich_measure__(
        self, console: Console, options: ConsoleOptions
    ) -> Measurement:
        return Measurement(1, 1)


if __name__ == "__main__":  # pragma: no cover
    import sys

    from rich.console import Console

    try:
        text = sys.argv[1]
    except IndexError:
        text = "Hello, World"
    console = Console()
    console.print(Rule(title=text))

    console = Console()
    console.print(Rule("foo"), width=4)
