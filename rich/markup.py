import re
from ast import literal_eval
from operator import itemgetter
from typing import Callable, Iterable, Match, NamedTuple

from ._emoji_replace import _emoji_replace
from .control import _CONTROL_STRIP_TRANSLATE
from .emoji import EmojiVariant
from .errors import MarkupError
from .style import Style
from .text import Span, Text

RE_TAGS = re.compile(
    r"""((?<!\\)(\\*)\[([a-z#/@][^[]*?)])""",
    re.VERBOSE,
)

RE_HANDLER = re.compile(r"^([\w.]*?)(\(.*?\))?$")

_CONTROL_STRIP_RE = re.compile(r"[\x07\x08\x0b\x0c\x0d]")
_SPAN_START = itemgetter(0)
_TAG_FIRST_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz#/@")


class Tag(NamedTuple):
    """A tag in console markup."""

    name: str
    """The tag name. e.g. 'bold'."""
    parameters: str | None
    """Any additional parameters after the name."""

    def __str__(self) -> str:
        return (
            self.name if self.parameters is None else f"{self.name} {self.parameters}"
        )

    @property
    def markup(self) -> str:
        """Get the string representation of this tag."""
        return (
            f"[{self.name}]"
            if self.parameters is None
            else f"[{self.name}={self.parameters}]"
        )


_ReStringMatch = Match[str]  # regex match object
_ReSubCallable = Callable[[_ReStringMatch], str]  # Callable invoked by re.sub
_EscapeSubMethod = Callable[[_ReSubCallable, str], str]  # Sub method of a compiled re


def escape(
    markup: str,
    _escape: _EscapeSubMethod = re.compile(r"(?<!\\)(\\*)(\[[a-z#/@][^[]*?])").sub,
) -> str:
    """Escapes text so that it won't be interpreted as markup.

    Args:
        markup (str): Content to be inserted in to markup.

    Returns:
        str: Markup with square brackets escaped.
    """

    def escape_backslashes(match: Match[str]) -> str:
        """Called by re.sub replace matches."""
        backslashes, text = match.groups()
        return f"{backslashes}{backslashes}\\{text}"

    markup = _escape(escape_backslashes, markup)
    if markup.endswith("\\") and not markup.endswith("\\\\"):
        return markup + "\\"

    return markup


def _split_tag_text(tag_text: str) -> tuple[str, str | None]:
    """Split markup tag text into ``(name, parameters)``.

    Preserves ``=`` inside space-separated ``link <url>`` tags (such as
    ``[link https://example.com?a=1]`` and ``Text.markup`` round-trips) while
    continuing to split ``[link=...]``, ``[bold link=...]``, and ``[@...]`` on
    the first ``=``.
    """
    if "=" not in tag_text:
        return tag_text, None
    raw_name, _, params = tag_text.partition("=")
    prefix = raw_name[1:].lstrip() if raw_name.startswith("/") else raw_name
    if prefix and not prefix.startswith("@") and not prefix[-1].isspace():
        tokens = prefix.split()
        if len(tokens) >= 2 and tokens[-2].lower() == "link":
            return tag_text, None
    return raw_name, params


def _parse(markup: str) -> Iterable[tuple[int, str | None, Tag | None]]:
    """Parse markup in to an iterable of tuples of (position, text, tag).

    Args:
        markup (str): A string containing console markup

    """
    position = 0
    _divmod = divmod
    _Tag = Tag
    split_tag_text = _split_tag_text
    for match in RE_TAGS.finditer(markup):
        full_text, escapes, tag_text = match.groups()
        start, end = match.span()
        if start > position:
            yield start, markup[position:start], None
        if escapes:
            backslashes, escaped = _divmod(len(escapes), 2)
            if backslashes:
                # Literal backslashes
                yield start, "\\" * backslashes, None
                start += backslashes * 2
            if escaped:
                # Escape of tag
                yield start, full_text[len(escapes) :], None
                position = end
                continue
        text, parameters = split_tag_text(tag_text)
        yield start, None, _Tag(text, parameters)
        position = end
    if position < len(markup):
        yield position, markup[position:], None


def _parse_meta_params(open_params: str | None) -> object:
    """Parse handler parameters from an ``@`` meta tag."""
    if not open_params:
        return ()

    handler_name = ""
    parameters = open_params.strip()
    handler_match = RE_HANDLER.match(parameters)
    if handler_match is not None:
        handler_name, match_parameters = handler_match.groups()
        parameters = "()" if match_parameters is None else match_parameters

    try:
        meta_params: object = literal_eval(parameters)
    except SyntaxError as error:
        raise MarkupError(
            f"error parsing {parameters!r} in {open_params!r}; {error.msg}"
        )
    except Exception as error:
        raise MarkupError(f"error parsing {open_params!r}; {error}") from None

    if handler_name:
        meta_params = (
            handler_name,
            meta_params if isinstance(meta_params, tuple) else (meta_params,),
        )
    return meta_params


def render(
    markup: str,
    style: str | Style = "",
    emoji: bool = True,
    emoji_variant: EmojiVariant | None = None,
) -> Text:
    """Render console markup in to a Text instance.

    Args:
        markup (str): A string containing console markup.
        style: (str | Style): The style to use.
        emoji (bool, optional): Also render emoji code. Defaults to True.
        emoji_variant (str, optional): Optional emoji variant, either "text" or "emoji". Defaults to None.


    Raises:
        MarkupError: If there is a syntax error in the markup.

    Returns:
        Text: A test instance.
    """
    emoji_replace = _emoji_replace
    if "[" not in markup:
        if emoji:
            first_colon = markup.find(":")
            if first_colon != -1 and markup.find(":", first_colon + 1) != -1:
                markup = emoji_replace(markup, default_variant=emoji_variant)
        return Text(markup, style=style)

    first_colon = markup.find(":") if emoji else -1
    has_colon = first_colon != -1 and markup.find(":", first_colon + 1) != -1
    has_escaped_bracket = "\\[" in markup
    needs_strip = (
        not (markup.isascii() and markup.isprintable())
        and _CONTROL_STRIP_RE.search(markup) is not None
    )

    normalize = Style.normalize
    _Span = Span
    strip_table = _CONTROL_STRIP_TRANSLATE
    split_tag_text = _split_tag_text

    plain_chunks: list[str] = []
    append_chunk = plain_chunks.append
    text_length = 0

    style_stack: list[tuple[int, str, str | None]] = []
    append_style = style_stack.append
    pop = style_stack.pop

    spans: list[Span] = []
    append_span = spans.append
    last_span_start = -1
    needs_sort = False
    params: str | None

    if not has_escaped_bracket:
        tag_first_chars = _TAG_FIRST_CHARS
        parts = markup.split("[")
        chunk = parts[0]
        if chunk:
            if has_colon and ":" in chunk and chunk.count(":") > 1:
                chunk = emoji_replace(chunk, default_variant=emoji_variant)
            if needs_strip:
                chunk = chunk.translate(strip_table)
            if chunk:
                append_chunk(chunk)
                text_length += len(chunk)

        for part_idx in range(1, len(parts)):
            part = parts[part_idx]
            if part and part[0] in tag_first_chars:
                tag_text, close, after_chunk = part.partition("]")
                if close:
                    if tag_text[0] == "/":
                        if tag_text == "/":
                            try:
                                open_start, open_name, open_params = pop()
                            except IndexError:
                                error_pos = (
                                    sum(len(parts[i]) for i in range(part_idx))
                                    + part_idx
                                    - 1
                                )
                                raise MarkupError(
                                    f"closing tag '[/]' at position {error_pos} has nothing to close"
                                ) from None
                        else:
                            tag_name = (
                                split_tag_text(tag_text)[0]
                                if "=" in tag_text
                                else tag_text
                            )
                            style_name = tag_name[1:].strip()
                            if style_name:
                                style_name = normalize(style_name)
                                for idx in range(len(style_stack) - 1, -1, -1):
                                    if style_stack[idx][1] == style_name:
                                        open_start, open_name, open_params = pop(idx)
                                        break
                                else:
                                    error_pos = (
                                        sum(len(parts[i]) for i in range(part_idx))
                                        + part_idx
                                        - 1
                                    )
                                    raise MarkupError(
                                        f"closing tag '[{tag_text}]' at position {error_pos} doesn't match any open tag"
                                    ) from None
                            else:
                                try:
                                    open_start, open_name, open_params = pop()
                                except IndexError:
                                    error_pos = (
                                        sum(len(parts[i]) for i in range(part_idx))
                                        + part_idx
                                        - 1
                                    )
                                    raise MarkupError(
                                        f"closing tag '[/]' at position {error_pos} has nothing to close"
                                    ) from None

                        if open_name and open_name[0] == "@":
                            append_span(
                                _Span(
                                    open_start,
                                    text_length,
                                    Style(
                                        meta={
                                            open_name: _parse_meta_params(open_params)
                                        }
                                    ),
                                )
                            )
                        else:
                            append_span(
                                _Span(
                                    open_start,
                                    text_length,
                                    (
                                        open_name
                                        if open_params is None
                                        else f"{open_name} {open_params}"
                                    ),
                                )
                            )
                        if open_start <= last_span_start:
                            needs_sort = True
                        else:
                            last_span_start = open_start
                    else:
                        if "=" in tag_text:
                            raw_name, params = split_tag_text(tag_text)
                        else:
                            raw_name = tag_text
                            params = None
                        append_style((text_length, normalize(raw_name), params))

                    if after_chunk:
                        if (
                            has_colon
                            and ":" in after_chunk
                            and after_chunk.count(":") > 1
                        ):
                            after_chunk = emoji_replace(
                                after_chunk, default_variant=emoji_variant
                            )
                        if needs_strip:
                            after_chunk = after_chunk.translate(strip_table)
                        if after_chunk:
                            append_chunk(after_chunk)
                            text_length += len(after_chunk)
                    continue

            chunk = "[" + part
            if has_colon and ":" in chunk and chunk.count(":") > 1:
                chunk = emoji_replace(chunk, default_variant=emoji_variant)
            if needs_strip:
                chunk = chunk.translate(strip_table)
            if chunk:
                append_chunk(chunk)
                text_length += len(chunk)
    else:
        _divmod = divmod
        position = 0
        for match in RE_TAGS.finditer(markup):
            full_text, escapes, tag_text = match.groups()
            start, end = match.span()
            if start > position:
                chunk = markup[position:start]
                if "\\[" in chunk:
                    chunk = chunk.replace("\\[", "[")
                if has_colon and ":" in chunk and chunk.count(":") > 1:
                    chunk = emoji_replace(chunk, default_variant=emoji_variant)
                if needs_strip:
                    chunk = chunk.translate(strip_table)
                if chunk:
                    append_chunk(chunk)
                    text_length += len(chunk)

            if escapes:
                backslashes, escaped = _divmod(len(escapes), 2)
                if backslashes:
                    append_chunk("\\" * backslashes)
                    text_length += backslashes
                    start += backslashes * 2
                if escaped:
                    chunk = full_text[len(escapes) :]
                    if has_colon and ":" in chunk and chunk.count(":") > 1:
                        chunk = emoji_replace(chunk, default_variant=emoji_variant)
                    if needs_strip:
                        chunk = chunk.translate(strip_table)
                    if chunk:
                        append_chunk(chunk)
                        text_length += len(chunk)
                    position = end
                    continue

            if tag_text[0] == "/":
                if tag_text == "/":
                    try:
                        open_start, open_name, open_params = pop()
                    except IndexError:
                        raise MarkupError(
                            f"closing tag '[/]' at position {start} has nothing to close"
                        ) from None
                else:
                    tag_name = (
                        split_tag_text(tag_text)[0] if "=" in tag_text else tag_text
                    )
                    style_name = tag_name[1:].strip()
                    if style_name:
                        style_name = normalize(style_name)
                        for idx in range(len(style_stack) - 1, -1, -1):
                            if style_stack[idx][1] == style_name:
                                open_start, open_name, open_params = pop(idx)
                                break
                        else:
                            raise MarkupError(
                                f"closing tag '[{tag_text}]' at position {start} doesn't match any open tag"
                            ) from None
                    else:
                        try:
                            open_start, open_name, open_params = pop()
                        except IndexError:
                            raise MarkupError(
                                f"closing tag '[/]' at position {start} has nothing to close"
                            ) from None

                if open_name and open_name[0] == "@":
                    append_span(
                        _Span(
                            open_start,
                            text_length,
                            Style(meta={open_name: _parse_meta_params(open_params)}),
                        )
                    )
                else:
                    append_span(
                        _Span(
                            open_start,
                            text_length,
                            (
                                open_name
                                if open_params is None
                                else f"{open_name} {open_params}"
                            ),
                        )
                    )
                if open_start <= last_span_start:
                    needs_sort = True
                else:
                    last_span_start = open_start
            else:
                if "=" in tag_text:
                    raw_name, params = split_tag_text(tag_text)
                else:
                    raw_name = tag_text
                    params = None
                append_style((text_length, normalize(raw_name), params))
            position = end

        if position < len(markup):
            chunk = markup[position:]
            if "\\[" in chunk:
                chunk = chunk.replace("\\[", "[")
            if has_colon and ":" in chunk and chunk.count(":") > 1:
                chunk = emoji_replace(chunk, default_variant=emoji_variant)
            if needs_strip:
                chunk = chunk.translate(strip_table)
            if chunk:
                append_chunk(chunk)
                text_length += len(chunk)

    while style_stack:
        open_start, open_name, open_params = pop()
        span_style = open_name if open_params is None else f"{open_name} {open_params}"
        if span_style:
            append_span(_Span(open_start, text_length, span_style))
            if open_start <= last_span_start:
                needs_sort = True
            else:
                last_span_start = open_start

    if needs_sort and len(spans) > 1:
        spans.reverse()
        spans.sort(key=_SPAN_START)

    text = Text.__new__(Text)
    text._text = (
        [""]
        if not plain_chunks
        else (plain_chunks if len(plain_chunks) == 1 else ["".join(plain_chunks)])
    )
    text.style = style
    text.justify = None
    text.overflow = None
    text.no_wrap = None
    text.end = "\n"
    text.tab_size = None
    text._spans = spans
    text._length = text_length
    return text


if __name__ == "__main__":  # pragma: no cover
    MARKUP = [
        "[red]Hello World[/red]",
        "[magenta]Hello [b]World[/b]",
        "[bold]Bold[italic] bold and italic [/bold]italic[/italic]",
        "Click [link=https://www.willmcgugan.com]here[/link] to visit my Blog",
        ":warning-emoji: [bold red blink] DANGER![/]",
    ]

    from rich import print
    from rich.table import Table

    grid = Table("Markup", "Result", padding=(0, 1))

    for markup in MARKUP:
        grid.add_row(Text(markup), markup)

    print(grid)
