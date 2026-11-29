import builtins
import collections
import dataclasses
import inspect
import os
import re
import reprlib
import sys
from abc import ABC
from array import array
from collections import Counter, UserDict, UserList, defaultdict, deque
from dataclasses import dataclass, fields, is_dataclass
from inspect import isclass
from itertools import islice
from types import FunctionType, MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

from rich.repr import RichReprResult

try:
    import attr as _attr_module

    _has_attrs = hasattr(_attr_module, "ib")
except ImportError:  # pragma: no cover
    _has_attrs = False

from . import get_console
from . import highlighter as _highlighter_module
from . import text as _text_module
from ._loop import loop_last
from ._pick import pick_bool
from .abc import RichRenderable
from .cells import cell_len
from .control import strip_control_codes
from .highlighter import Highlighter, NullHighlighter, RegexHighlighter, ReprHighlighter
from .jupyter import JupyterMixin, JupyterRenderable
from .measure import Measurement
from .text import Text

if TYPE_CHECKING:
    from .console import (
        Console,
        ConsoleOptions,
        HighlighterType,
        JustifyMethod,
        OverflowMethod,
        RenderResult,
    )


def _is_attr_object(obj: Any) -> bool:
    """Check if an object was created with attrs module."""
    return _has_attrs and _attr_module.has(type(obj))


def _get_attr_fields(obj: Any) -> Sequence["_attr_module.Attribute[Any]"]:
    """Get fields for an attrs object."""
    return _attr_module.fields(type(obj)) if _has_attrs else []


def _is_dataclass_repr(obj: object) -> bool:
    """Check if an instance of a dataclass contains the default repr.

    Args:
        obj (object): A dataclass instance.

    Returns:
        bool: True if the default repr is used, False if there is a custom repr.
    """
    # Digging in to a lot of internals here
    # Catching all exceptions in case something is missing on a non CPython implementation
    try:
        return obj.__repr__.__code__.co_filename in (
            dataclasses.__file__,
            reprlib.__file__,
        )
    except Exception:  # pragma: no coverage
        return False


_dummy_namedtuple = collections.namedtuple("_dummy_namedtuple", [])


def _has_default_namedtuple_repr(obj: object) -> bool:
    """Check if an instance of namedtuple contains the default repr

    Args:
        obj (object): A namedtuple

    Returns:
        bool: True if the default repr is used, False if there's a custom repr.
    """
    obj_file = None
    try:
        obj_file = inspect.getfile(obj.__repr__)
    except (OSError, TypeError):
        # OSError handles case where object is defined in __main__ scope, e.g. REPL - no filename available.
        # TypeError trapped defensively, in case of object without filename slips through.
        pass
    default_repr_file = inspect.getfile(_dummy_namedtuple.__repr__)
    return obj_file == default_repr_file


def _ipy_display_hook(
    value: Any,
    console: "Console | None" = None,
    overflow: "OverflowMethod" = "ignore",
    crop: bool = False,
    indent_guides: bool = False,
    max_length: int | None = None,
    max_string: int | None = None,
    max_depth: int | None = None,
    expand_all: bool = False,
) -> str | None:
    # needed here to prevent circular import:
    from .console import ConsoleRenderable

    # always skip rich generated jupyter renderables or None values
    if _safe_isinstance(value, JupyterRenderable) or value is None:
        return None

    console = console or get_console()

    with console.capture() as capture:
        # certain renderables should start on a new line
        if _safe_isinstance(value, ConsoleRenderable):
            console.line()
        console.print(
            (
                value
                if _safe_isinstance(value, RichRenderable)
                else Pretty(
                    value,
                    overflow=overflow,
                    indent_guides=indent_guides,
                    max_length=max_length,
                    max_string=max_string,
                    max_depth=max_depth,
                    expand_all=expand_all,
                    margin=12,
                )
            ),
            crop=crop,
            new_line_start=True,
            end="",
        )
    # strip trailing newline, not usually part of a text repr
    # I'm not sure if this should be prevented at a lower level
    return capture.get().rstrip("\n")


def _safe_isinstance(obj: object, class_or_tuple: type | tuple[type, ...]) -> bool:
    """isinstance can fail in rare cases, for example types with no __class__"""
    try:
        return isinstance(obj, class_or_tuple)
    except Exception:
        return False


def install(
    console: "Console | None" = None,
    overflow: "OverflowMethod" = "ignore",
    crop: bool = False,
    indent_guides: bool = False,
    max_length: int | None = None,
    max_string: int | None = None,
    max_depth: int | None = None,
    expand_all: bool = False,
) -> None:
    """Install automatic pretty printing in the Python REPL.

    Args:
        console (Console, optional): Console instance or ``None`` to use global console. Defaults to None.
        overflow (OverflowMethod | None, optional): Overflow method. Defaults to "ignore".
        crop (bool | None, optional): Enable cropping of long lines. Defaults to False.
        indent_guides (bool, optional): Enable indentation guides. Defaults to False.
        max_length (int, optional): Maximum length of containers before abbreviating, or None for no abbreviation.
            Defaults to None.
        max_string (int, optional): Maximum length of string before truncating, or None to disable. Defaults to None.
        max_depth (int, optional): Maximum depth of nested data structures, or None for no maximum. Defaults to None.
        expand_all (bool, optional): Expand all containers. Defaults to False.
        max_frames (int): Maximum number of frames to show in a traceback, 0 for no maximum. Defaults to 100.
    """
    from rich import get_console

    console = console or get_console()
    assert console is not None

    def display_hook(value: Any) -> None:
        """Replacement sys.displayhook which prettifies objects with Rich."""
        if value is not None:
            assert console is not None
            builtins._ = None  # type: ignore[attr-defined]
            console.print(
                (
                    value
                    if _safe_isinstance(value, RichRenderable)
                    else Pretty(
                        value,
                        overflow=overflow,
                        indent_guides=indent_guides,
                        max_length=max_length,
                        max_string=max_string,
                        max_depth=max_depth,
                        expand_all=expand_all,
                    )
                ),
                crop=crop,
            )
            builtins._ = value  # type: ignore[attr-defined]

    try:
        ip = get_ipython()  # type: ignore[name-defined]
    except NameError:
        sys.displayhook = display_hook
    else:
        from IPython.core.formatters import BaseFormatter

        class RichFormatter(BaseFormatter):  # type: ignore[misc]
            pprint: bool = True

            def __call__(self, value: Any) -> Any:
                if self.pprint:
                    return _ipy_display_hook(
                        value,
                        console=console,
                        overflow=overflow,
                        indent_guides=indent_guides,
                        max_length=max_length,
                        max_string=max_string,
                        max_depth=max_depth,
                        expand_all=expand_all,
                    )
                else:
                    return repr(value)

        # replace plain text formatter with rich formatter
        rich_formatter = RichFormatter()
        ip.display_formatter.formatters["text/plain"] = rich_formatter


def _default_module_method(
    module: ModuleType, cls: type, attr: str, qualname: str
) -> object:
    """Return the unmodified method function from module, or a sentinel."""
    fn = cls.__dict__.get(attr)
    module_file: str | None = module.__file__
    if (
        isinstance(fn, FunctionType)
        and fn.__module__ == module.__name__
        and fn.__qualname__ == qualname
        and "__wrapped__" not in fn.__dict__
        and (
            module_file is None
            or not module_file.endswith(".py")
            or os.path.normcase(fn.__code__.co_filename)
            == os.path.normcase(module_file)
        )
    ):
        return fn
    return object()


def _snapshot_str_list(
    value: object, *, require_empty: bool = False
) -> tuple[object, list[str] | None]:
    """Return (value, snapshot) if value is a plain list of str, else (sentinel, None)."""
    if isinstance(value, list) and type(value) is list:
        if require_empty and value:
            return object(), None
        snapshot: list[str] = []
        for item in value:
            if type(item) is not str:
                return object(), None
            snapshot.append(item)
        return value, snapshot
    return object(), None


_DEFAULT_HIGHLIGHTER_CALL = _default_module_method(
    _highlighter_module, Highlighter, "__call__", "Highlighter.__call__"
)
_DEFAULT_NULL_HIGHLIGHT = _default_module_method(
    _highlighter_module, NullHighlighter, "highlight", "NullHighlighter.highlight"
)
_DEFAULT_REPR_HIGHLIGHT = _default_module_method(
    _highlighter_module, RegexHighlighter, "highlight", "RegexHighlighter.highlight"
)
_DEFAULT_TEXT_HIGHLIGHT_REGEX = _default_module_method(
    _text_module, Text, "highlight_regex", "Text.highlight_regex"
)
_DEFAULT_REPR_MRO: tuple[type, ...] = (
    ReprHighlighter,
    RegexHighlighter,
    Highlighter,
    ABC,
    object,
)
_DEFAULT_NULL_MRO: tuple[type, ...] = (
    NullHighlighter,
    Highlighter,
    ABC,
    object,
)
_DEFAULT_TEXT_MRO: tuple[type, ...] = (
    Text,
    JupyterMixin,
    object,
)
_REPR_HIGHLIGHTER_DICT = ReprHighlighter.__dict__
_REGEX_HIGHLIGHTER_DICT = RegexHighlighter.__dict__
_NULL_HIGHLIGHTER_DICT = NullHighlighter.__dict__
_HIGHLIGHTER_DICT = Highlighter.__dict__
_ABC_DICT = ABC.__dict__
_TEXT_DICT = Text.__dict__
_JUPYTER_MIXIN_DICT = JupyterMixin.__dict__

_DEFAULT_REPR_HIGHLIGHTS, _DEFAULT_REPR_HIGHLIGHTS_SNAPSHOT = _snapshot_str_list(
    _REPR_HIGHLIGHTER_DICT.get("highlights")
)
_DEFAULT_REGEX_HIGHLIGHTS, _DEFAULT_REGEX_HIGHLIGHTS_SNAPSHOT = _snapshot_str_list(
    _REGEX_HIGHLIGHTER_DICT.get("highlights"), require_empty=True
)
_raw_repr_base_style = _REPR_HIGHLIGHTER_DICT.get("base_style")
_DEFAULT_REPR_BASE_STYLE: object = (
    _raw_repr_base_style if type(_raw_repr_base_style) is str else object()
)
_raw_regex_base_style = _REGEX_HIGHLIGHTER_DICT.get("base_style")
_DEFAULT_REGEX_BASE_STYLE: object = (
    _raw_regex_base_style if type(_raw_regex_base_style) is str else object()
)


def _needs_measure_highlight(highlighter: object) -> bool:
    """Return True unless highlighter is an unmodified ReprHighlighter or NullHighlighter."""
    if type(highlighter) is ReprHighlighter:
        repr_highlights = _REPR_HIGHLIGHTER_DICT.get("highlights")
        regex_highlights = _REGEX_HIGHLIGHTER_DICT.get("highlights")
        return (
            ReprHighlighter.__mro__ != _DEFAULT_REPR_MRO
            or "highlight" in _REPR_HIGHLIGHTER_DICT
            or "__call__" in _REPR_HIGHLIGHTER_DICT
            or "__getattribute__" in _REPR_HIGHLIGHTER_DICT
            or repr_highlights is not _DEFAULT_REPR_HIGHLIGHTS
            or (
                _DEFAULT_REPR_HIGHLIGHTS_SNAPSHOT is not None
                and repr_highlights != _DEFAULT_REPR_HIGHLIGHTS_SNAPSHOT
            )
            or _REPR_HIGHLIGHTER_DICT.get("base_style") is not _DEFAULT_REPR_BASE_STYLE
            or _REGEX_HIGHLIGHTER_DICT.get("highlight") is not _DEFAULT_REPR_HIGHLIGHT
            or "__call__" in _REGEX_HIGHLIGHTER_DICT
            or "__getattribute__" in _REGEX_HIGHLIGHTER_DICT
            or regex_highlights is not _DEFAULT_REGEX_HIGHLIGHTS
            or (
                _DEFAULT_REGEX_HIGHLIGHTS_SNAPSHOT is not None
                and regex_highlights != _DEFAULT_REGEX_HIGHLIGHTS_SNAPSHOT
            )
            or _REGEX_HIGHLIGHTER_DICT.get("base_style")
            is not _DEFAULT_REGEX_BASE_STYLE
            or _HIGHLIGHTER_DICT.get("__call__") is not _DEFAULT_HIGHLIGHTER_CALL
            or "__getattribute__" in _HIGHLIGHTER_DICT
            or "__getattribute__" in _ABC_DICT
            or Text.__mro__ != _DEFAULT_TEXT_MRO
            or _TEXT_DICT.get("highlight_regex") is not _DEFAULT_TEXT_HIGHLIGHT_REGEX
            or "__getattribute__" in _TEXT_DICT
            or "__getattribute__" in _JUPYTER_MIXIN_DICT
            or "highlight" in highlighter.__dict__
            or "highlights" in highlighter.__dict__
            or "base_style" in highlighter.__dict__
        )
    if type(highlighter) is NullHighlighter:
        return (
            NullHighlighter.__mro__ != _DEFAULT_NULL_MRO
            or _NULL_HIGHLIGHTER_DICT.get("highlight") is not _DEFAULT_NULL_HIGHLIGHT
            or "__call__" in _NULL_HIGHLIGHTER_DICT
            or "__getattribute__" in _NULL_HIGHLIGHTER_DICT
            or _HIGHLIGHTER_DICT.get("__call__") is not _DEFAULT_HIGHLIGHTER_CALL
            or "__getattribute__" in _HIGHLIGHTER_DICT
            or "__getattribute__" in _ABC_DICT
            or "highlight" in highlighter.__dict__
        )
    return True


class Pretty(JupyterMixin):
    """A rich renderable that pretty prints an object.

    Args:
        _object (Any): An object to pretty print.
        highlighter (HighlighterType, optional): Highlighter object to apply to result, or None for ReprHighlighter. Defaults to None.
        indent_size (int, optional): Number of spaces in indent. Defaults to 4.
        justify (JustifyMethod, optional): Justify method, or None for default. Defaults to None.
        overflow (OverflowMethod, optional): Overflow method, or None for default. Defaults to None.
        no_wrap (bool | None, optional): Disable word wrapping. Defaults to False.
        indent_guides (bool, optional): Enable indentation guides. Defaults to False.
        max_length (int, optional): Maximum length of containers before abbreviating, or None for no abbreviation.
            Defaults to None.
        max_string (int, optional): Maximum length of string before truncating, or None to disable. Defaults to None.
        max_depth (int, optional): Maximum depth of nested data structures, or None for no maximum. Defaults to None.
        expand_all (bool, optional): Expand all containers. Defaults to False.
        margin (int, optional): Subtrace a margin from width to force containers to expand earlier. Defaults to 0.
        insert_line (bool, optional): Insert a new line if the output has multiple new lines. Defaults to False.
    """

    def __init__(
        self,
        _object: Any,
        highlighter: "HighlighterType | None" = None,
        *,
        indent_size: int = 4,
        justify: "JustifyMethod | None" = None,
        overflow: "OverflowMethod | None" = None,
        no_wrap: bool | None = False,
        indent_guides: bool = False,
        max_length: int | None = None,
        max_string: int | None = None,
        max_depth: int | None = None,
        expand_all: bool = False,
        margin: int = 0,
        insert_line: bool = False,
    ) -> None:
        self._object = _object
        self.highlighter = highlighter or ReprHighlighter()
        self.indent_size = indent_size
        self.justify: "JustifyMethod | None" = justify
        self.overflow: "OverflowMethod | None" = overflow
        self.no_wrap = no_wrap
        self.indent_guides = indent_guides
        self.max_length = max_length
        self.max_string = max_string
        self.max_depth = max_depth
        self.expand_all = expand_all
        self.margin = margin
        self.insert_line = insert_line

    def _build_pretty_text(
        self,
        options: "ConsoleOptions",
        *,
        highlight: bool = True,
        pretty_str: str | None = None,
    ) -> Text:
        if pretty_str is None:
            pretty_str = pretty_repr(
                self._object,
                max_width=max(0, options.max_width - self.margin),
                indent_size=self.indent_size,
                max_length=self.max_length,
                max_string=self.max_string,
                max_depth=self.max_depth,
                expand_all=self.expand_all,
            )
        pretty_text = Text.from_ansi(
            pretty_str,
            justify=self.justify or options.justify,
            overflow=self.overflow or options.overflow,
            no_wrap=pick_bool(self.no_wrap, options.no_wrap),
            style="pretty",
        )
        if pretty_text:
            if highlight:
                pretty_text = self.highlighter(pretty_text)
        else:
            pretty_text = Text(
                f"{type(self._object)}.__repr__ returned empty string",
                style="dim italic",
            )
        if self.indent_guides and not options.ascii_only:
            pretty_text = pretty_text.with_indent_guides(
                self.indent_size, style="repr.indent"
            )
        return pretty_text

    def __rich_console__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> "RenderResult":
        pretty_text = self._build_pretty_text(options, highlight=True)
        if self.insert_line and "\n" in pretty_text:
            yield ""
        yield pretty_text

    def __rich_measure__(
        self, console: "Console", options: "ConsoleOptions"
    ) -> "Measurement":
        highlight = _needs_measure_highlight(self.highlighter)
        use_indent_guides = self.indent_guides and not options.ascii_only
        pretty_str = pretty_repr(
            self._object,
            max_width=max(0, options.max_width - self.margin),
            indent_size=self.indent_size,
            max_length=self.max_length,
            max_string=self.max_string,
            max_depth=self.max_depth,
            expand_all=self.expand_all,
        )
        has_grapheme_modifier = (
            not pretty_str.isascii()
            and _RE_GRAPHEME_MODIFIER.search(pretty_str) is not None
        )
        if (
            not highlight
            and not use_indent_guides
            and "\x1b" not in pretty_str
            and "\r" not in pretty_str
            and (
                not has_grapheme_modifier
                or (
                    type(self.highlighter) is NullHighlighter and "\t" not in pretty_str
                )
            )
        ):
            if (
                "\x07" in pretty_str
                or "\x08" in pretty_str
                or "\x0b" in pretty_str
                or "\x0c" in pretty_str
            ):
                plain = strip_control_codes(pretty_str)
            else:
                plain = pretty_str
            if plain:
                text_width = _measure_plain_width(plain, tab_size=8)
            else:
                fallback = strip_control_codes(
                    f"{type(self._object)}.__repr__ returned empty string"
                )
                if (
                    "\t" in fallback
                    and not fallback.isascii()
                    and _RE_GRAPHEME_MODIFIER.search(fallback) is not None
                ):
                    text_width = _measure_text_rendered_width(
                        Text(fallback, style="dim italic"),
                        tab_size=console.tab_size,
                    )
                else:
                    text_width = _measure_plain_width(
                        fallback, tab_size=console.tab_size
                    )
            return Measurement(text_width, text_width)
        pretty_text = self._build_pretty_text(
            options,
            highlight=highlight
            or (
                has_grapheme_modifier and type(self.highlighter) is not NullHighlighter
            ),
            pretty_str=pretty_str,
        )
        tab_size = (
            console.tab_size if pretty_text.tab_size is None else pretty_text.tab_size
        )
        text_width = _measure_text_rendered_width(pretty_text, tab_size=tab_size)
        return Measurement(text_width, text_width)


_ANSI_NORMAL = 0
_ANSI_SKIP_NEXT = 1
_ANSI_ESC = 2
_ANSI_CSI_PARAM = 3
_ANSI_CSI_INTERM = 4

_RE_GRAPHEME_MODIFIER = re.compile(r"[\u200d\ufe0f\U0001f3fb-\U0001f3ff]")
_RE_PLAIN_SPECIAL = re.compile(
    r"[\x07\x08\x09\x0a\x0b\x0c\x0d\x1b\u200d\ufe0f\U0001f3fb-\U0001f3ff]"
)
_RE_NON_PRINTABLE_ASCII_OR_NL = re.compile(r"[^\x20-\x7e\n]")
_RE_CSI_PARAM = re.compile(r"[0-?]*")
_RE_CSI_INTERM = re.compile(r"[ -/]*")
_STRIP_WITH_TAB_TRANSLATE: dict[int, None] = {
    7: None,
    8: None,
    9: None,
    11: None,
    12: None,
    13: None,
}


def _measure_plain_line_width(
    line: str, start_length: int = 0, tab_size: int = 8
) -> int:
    """Measure terminal cell width of a single decoded plain line starting at start_length."""
    if not line:
        return start_length
    if "\t" not in line:
        if start_length > 0 and "\u200d" in line:
            return start_length + cell_len(f" {line}") - 1
        return start_length + cell_len(line)
    if tab_size <= 0:
        cleaned = line.replace("\t", "")
        if not cleaned:
            return start_length
        if start_length > 0 and "\u200d" in cleaned:
            return start_length + cell_len(f" {cleaned}") - 1
        return start_length + cell_len(cleaned)
    cell_position = start_length
    parts = line.split("\t")
    first = parts[0]
    if first:
        if cell_position > 0 and "\u200d" in first:
            cell_position += cell_len(f" {first}") - 1
        else:
            cell_position += cell_len(first)
    for part in parts[1:]:
        cell_position += tab_size - (cell_position % tab_size)
        if part:
            if "\u200d" in part:
                cell_position += cell_len(f" {part}") - 1
            else:
                cell_position += cell_len(part)
    return cell_position


def _measure_plain_width(plain: str, tab_size: int = 8) -> int:
    """Measure the maximum line width in terminal cells of decoded plain text."""
    if not plain:
        return 0
    if _RE_NON_PRINTABLE_ASCII_OR_NL.search(plain) is None:
        if "\n" not in plain:
            return len(plain)
        return max(map(len, plain.split("\n")))
    if "\t" not in plain:
        if "\n" not in plain:
            return cell_len(plain)
        return max(map(cell_len, plain.split("\n")))
    if tab_size <= 0:
        plain_no_tabs = plain.replace("\t", "")
        if "\n" not in plain_no_tabs:
            return cell_len(plain_no_tabs)
        return max(map(cell_len, plain_no_tabs.split("\n")))
    max_width = 0
    for line in plain.split("\n"):
        width = _measure_plain_line_width(line, 0, tab_size)
        if width > max_width:
            max_width = width
    return max_width


def _measure_text_rendered_width(text: Text, tab_size: int) -> int:
    """Measure max rendered line width in terminal cells, matching Text.render segments."""
    plain = text.plain
    if not plain:
        return 0
    if plain.isascii() or _RE_GRAPHEME_MODIFIER.search(plain) is None:
        return _measure_plain_width(plain, tab_size=tab_size)
    if not text._spans and "\t" not in plain:
        return _measure_plain_width(plain, tab_size=tab_size)

    max_width = 0
    for line in text.split(allow_blank=True):
        if "\t" in line.plain:
            line.expand_tabs(tab_size)
        line_plain = line.plain
        if not line_plain:
            continue
        spans = line._spans
        if (
            not spans
            or line_plain.isascii()
            or _RE_GRAPHEME_MODIFIER.search(line_plain) is None
        ):
            width = cell_len(line_plain)
        else:
            line_len = len(line_plain)
            offsets: set[int] = {0, line_len}
            for span_start, span_end, _ in spans:
                start = max(0, span_start)
                end = min(line_len, span_end)
                if start >= end:
                    continue
                if 0 < start < line_len:
                    offsets.add(start)
                if 0 < end < line_len:
                    offsets.add(end)
            if len(offsets) == 2:
                width = cell_len(line_plain)
            else:
                sorted_offsets = sorted(offsets)
                width = sum(
                    cell_len(line_plain[start:end])
                    for start, end in zip(sorted_offsets, sorted_offsets[1:])
                )
        if width > max_width:
            max_width = width
    return max_width


def _advance_plain_segment(
    part: str,
    width: int,
    has_visible: bool,
    last_char: str,
    pending_zwj: bool,
) -> tuple[int, bool, str, bool]:
    """Advance incremental cell-width and grapheme state by a tab-free plain segment."""
    if not part:
        return width, has_visible, last_char, pending_zwj

    if not pending_zwj:
        if part.isascii() and part.isprintable():
            return width + len(part), True, part[-1], False
        if (
            "\u200d" not in part
            and "\ufe0f" not in part
            and "\U0001f3fb" not in part
            and "\U0001f3fc" not in part
            and "\U0001f3fd" not in part
            and "\U0001f3fe" not in part
            and "\U0001f3ff" not in part
        ):
            part_width = cell_len(part)
            if part_width:
                last = part[-1]
                new_last = (
                    last
                    if (last.isascii() and last.isprintable()) or cell_len(last)
                    else ""
                )
                return width + part_width, True, new_last, False
            return width, has_visible, "", False

    if pending_zwj:
        prefix = "\u2764\u200d" if last_char else "a\u200d"
        prefix_width = 1
    elif last_char:
        prefix = last_char
        prefix_width = (
            1
            if last_char.isascii() and last_char.isprintable()
            else cell_len(last_char)
        )
    elif has_visible:
        prefix = "a"
        prefix_width = 1
    else:
        prefix = ""
        prefix_width = 0

    combined = f"{prefix}{part}" if prefix else part
    combined_width = cell_len(combined)
    new_width = width + (combined_width - prefix_width)
    if combined_width == 0:
        return new_width, False, "", False

    last = part[-1]
    if last == "\u200d":
        trailing_zwj = len(combined) - len(combined.rstrip("\u200d"))
        if trailing_zwj & 1:
            zwj_last = (
                "\u2764"
                if trailing_zwj == 1
                and len(combined) >= 2
                and not combined[-2].isascii()
                and cell_len(f"{combined}\u2640\ufe0f") > combined_width
                else ""
            )
            return new_width, True, zwj_last, True
        return new_width, True, "", False

    if last.isascii() and last.isprintable():
        last_width = 1
    else:
        last_width = cell_len(last)
    if last_width == 0:
        return new_width, True, "", False
    if len(combined) >= 2 and combined[-2] == "\u200d":
        if cell_len(combined[:-1]) == combined_width:
            zwj_last = (
                "\u2764"
                if not last.isascii() and cell_len(f"{combined}\ufe0f") > combined_width
                else ""
            )
            return new_width, True, zwj_last, False
    return new_width, True, last, False


def _advance_plain_text(
    text: str,
    width: int,
    has_visible: bool,
    last_char: str,
    pending_zwj: bool,
    tab_size: int,
) -> tuple[int, bool, str, bool]:
    """Advance incremental width/grapheme state by a plain (ANSI/CR/LF-free) chunk."""
    if not text:
        return width, has_visible, last_char, pending_zwj
    if not pending_zwj and text.isascii() and text.isprintable():
        return width + len(text), True, text[-1], False

    if tab_size <= 0:
        if (
            "\t" in text
            or "\x07" in text
            or "\x08" in text
            or "\x0b" in text
            or "\x0c" in text
        ):
            text = text.translate(_STRIP_WITH_TAB_TRANSLATE)
        if not text:
            return width, has_visible, last_char, pending_zwj
        return _advance_plain_segment(text, width, has_visible, last_char, pending_zwj)

    if "\x07" in text or "\x08" in text or "\x0b" in text or "\x0c" in text:
        text = strip_control_codes(text)
    if not text:
        return width, has_visible, last_char, pending_zwj

    if "\t" not in text:
        return _advance_plain_segment(text, width, has_visible, last_char, pending_zwj)

    parts = text.split("\t")
    if parts[0]:
        width, has_visible, last_char, pending_zwj = _advance_plain_segment(
            parts[0], width, has_visible, last_char, pending_zwj
        )
    for part in parts[1:]:
        width += tab_size - (width % tab_size)
        has_visible = True
        last_char = " "
        pending_zwj = False
        if part:
            width, has_visible, last_char, pending_zwj = _advance_plain_segment(
                part, width, has_visible, last_char, pending_zwj
            )
    return width, has_visible, last_char, pending_zwj


class _LineLengthState:
    """Incremental O(1)-memory ANSI, CR, tab, and grapheme width tracker."""

    __slots__ = (
        "width",
        "has_visible",
        "last_char",
        "pending_zwj",
        "ansi_state",
        "after_paren",
        "csi_len",
        "csi_last",
        "in_osc",
        "osc_saved",
        "osc_prev_esc",
        "tab_size",
    )

    def __init__(
        self,
        width: int,
        has_visible: bool,
        last_char: str,
        pending_zwj: bool,
        tab_size: int,
    ) -> None:
        self.width = width
        self.has_visible = has_visible
        self.last_char = last_char
        self.pending_zwj = pending_zwj
        self.ansi_state = _ANSI_NORMAL
        self.after_paren = False
        self.csi_len = 0
        self.csi_last = ""
        self.in_osc = False
        self.osc_saved: tuple[int, bool, str, bool] = (0, False, "", False)
        self.osc_prev_esc = False
        self.tab_size = tab_size

    def reset_line(self) -> None:
        self.width = 0
        self.has_visible = False
        self.last_char = ""
        self.pending_zwj = False
        self.ansi_state = _ANSI_NORMAL
        self.after_paren = False
        self.csi_len = 0
        self.csi_last = ""
        self.in_osc = False
        self.osc_prev_esc = False

    def finish_line(self, max_length: int) -> bool:
        if self.ansi_state == _ANSI_CSI_PARAM or self.ansi_state == _ANSI_CSI_INTERM:
            self.width += self.csi_len
            self.ansi_state = _ANSI_NORMAL
        return self.width <= max_length

    def feed_subline(self, subline: str) -> None:
        if not subline:
            return
        pos = 0
        length = len(subline)
        if self.in_osc:
            if self.osc_prev_esc and subline[0] == "\\":
                self.width, self.has_visible, self.last_char, self.pending_zwj = (
                    self.osc_saved
                )
                self.in_osc = False
                self.osc_prev_esc = False
                self.ansi_state = _ANSI_NORMAL
                self.after_paren = False
                pos = 1
            else:
                st_idx = subline.find("\x1b\\")
                if st_idx != -1:
                    self.width, self.has_visible, self.last_char, self.pending_zwj = (
                        self.osc_saved
                    )
                    self.in_osc = False
                    self.osc_prev_esc = False
                    self.ansi_state = _ANSI_NORMAL
                    self.after_paren = False
                    pos = st_idx + 2
                else:
                    self.osc_prev_esc = subline[-1] == "\x1b"

        while pos < length:
            ansi_state = self.ansi_state
            if ansi_state == _ANSI_NORMAL:
                esc_idx = subline.find("\x1b", pos)
                if esc_idx == -1:
                    self.width, self.has_visible, self.last_char, self.pending_zwj = (
                        _advance_plain_text(
                            subline[pos:] if pos else subline,
                            self.width,
                            self.has_visible,
                            self.last_char,
                            self.pending_zwj,
                            self.tab_size,
                        )
                    )
                    return
                if esc_idx > pos:
                    self.width, self.has_visible, self.last_char, self.pending_zwj = (
                        _advance_plain_text(
                            subline[pos:esc_idx],
                            self.width,
                            self.has_visible,
                            self.last_char,
                            self.pending_zwj,
                            self.tab_size,
                        )
                    )
                self.ansi_state = _ANSI_ESC
                self.after_paren = False
                pos = esc_idx + 1
            elif ansi_state == _ANSI_SKIP_NEXT:
                if subline[pos] == "\x1b":
                    self.ansi_state = _ANSI_ESC
                    self.after_paren = True
                else:
                    self.ansi_state = _ANSI_NORMAL
                pos += 1
            elif ansi_state == _ANSI_ESC:
                ch = subline[pos]
                if ch == "[":
                    self.ansi_state = _ANSI_CSI_PARAM
                    self.csi_len = 1
                    self.csi_last = "["
                    pos += 1
                elif ch == "]":
                    self.ansi_state = _ANSI_NORMAL
                    self.after_paren = False
                    pos += 1
                    if not self.in_osc:
                        st_idx = subline.find("\x1b\\", pos)
                        if st_idx != -1:
                            pos = st_idx + 2
                        else:
                            self.osc_saved = (
                                self.width,
                                self.has_visible,
                                self.last_char,
                                self.pending_zwj,
                            )
                            self.in_osc = True
                            self.osc_prev_esc = pos < length and subline[-1] == "\x1b"
                elif ch == "(":
                    self.ansi_state = _ANSI_SKIP_NEXT
                    self.after_paren = False
                    pos += 1
                else:
                    code = ord(ch)
                    if (
                        0x30 <= code <= 0x3F
                        or 0x40 <= code <= 0x5A
                        or 0x5C <= code <= 0x5F
                    ):
                        self.ansi_state = _ANSI_NORMAL
                        self.after_paren = False
                        pos += 1
                    else:
                        if not self.after_paren:
                            self.last_char = ""
                            self.pending_zwj = False
                        self.ansi_state = _ANSI_NORMAL
                        self.after_paren = False
            elif ansi_state == _ANSI_CSI_PARAM:
                match = _RE_CSI_PARAM.match(subline, pos)
                assert match is not None
                end = match.end()
                if end > pos:
                    self.csi_len += end - pos
                    self.csi_last = subline[end - 1]
                    pos = end
                if pos < length:
                    code = ord(subline[pos])
                    if 0x20 <= code <= 0x2F:
                        self.ansi_state = _ANSI_CSI_INTERM
                    elif 0x40 <= code <= 0x7E:
                        self.ansi_state = _ANSI_NORMAL
                        self.after_paren = False
                        pos += 1
                    else:
                        self.width += self.csi_len
                        self.has_visible = True
                        self.last_char = self.csi_last
                        self.pending_zwj = False
                        self.ansi_state = _ANSI_NORMAL
                        self.after_paren = False
            else:
                match = _RE_CSI_INTERM.match(subline, pos)
                assert match is not None
                end = match.end()
                if end > pos:
                    self.csi_len += end - pos
                    self.csi_last = subline[end - 1]
                    pos = end
                if pos < length:
                    code = ord(subline[pos])
                    if 0x40 <= code <= 0x7E:
                        self.ansi_state = _ANSI_NORMAL
                        self.after_paren = False
                        pos += 1
                    else:
                        self.width += self.csi_len
                        self.has_visible = True
                        self.last_char = self.csi_last
                        self.pending_zwj = False
                        self.ansi_state = _ANSI_NORMAL
                        self.after_paren = False

    def feed_token(self, token: str, max_length: int) -> bool:
        if self.ansi_state == _ANSI_NORMAL and not self.in_osc and not self.pending_zwj:
            if token.isascii() and token.isprintable():
                self.width += len(token)
                if self.width > max_length:
                    return False
                self.has_visible = True
                self.last_char = token[-1]
                return True
            if _RE_PLAIN_SPECIAL.search(token) is None:
                token_width = cell_len(token)
                if token_width:
                    self.width += token_width
                    if self.width > max_length:
                        return False
                    self.has_visible = True
                    last = token[-1]
                    self.last_char = (
                        last
                        if len(token) == 1
                        or (last.isascii() and last.isprintable())
                        or cell_len(last)
                        else ""
                    )
                else:
                    self.last_char = ""
                    if self.width > max_length:
                        return False
                return True

        if "\n" in token:
            sublines = token.split("\n")
            first = sublines[0]
            if "\r" in first:
                self.reset_line()
                first = first.rsplit("\r", 1)[-1]
            self.feed_subline(first)
            if not self.finish_line(max_length):
                return False
            for middle in sublines[1:-1]:
                self.reset_line()
                if "\r" in middle:
                    middle = middle.rsplit("\r", 1)[-1]
                self.feed_subline(middle)
                if not self.finish_line(max_length):
                    return False
            self.reset_line()
            tail = sublines[-1]
            if "\r" in tail:
                tail = tail.rsplit("\r", 1)[-1]
            self.feed_subline(tail)
        elif "\r" in token:
            self.reset_line()
            self.feed_subline(token.rsplit("\r", 1)[-1])
        else:
            self.feed_subline(token)

        # Early-exit once a line overflows without buffering for a later token's \r.
        return self.in_osc or self.width <= max_length


def _check_tokens_length(
    tokens: Iterable[str],
    start_length: int,
    max_length: int,
    tab_size: int = 8,
) -> bool:
    """Check whether streamed tokens fit within max_length terminal cells on every line."""
    width = start_length
    has_visible = start_length > 0
    last_char = " " if start_length > 0 else ""
    state: _LineLengthState | None = None
    _cell_len = cell_len
    _special_search = _RE_PLAIN_SPECIAL.search

    for token in tokens:
        if not token:
            continue
        if state is None:
            if token.isascii() and token.isprintable():
                width += len(token)
                if width > max_length:
                    return False
                has_visible = True
                last_char = token[-1]
                continue
            if _special_search(token) is None:
                token_width = _cell_len(token)
                if token_width:
                    width += token_width
                    if width > max_length:
                        return False
                    has_visible = True
                    last = token[-1]
                    last_char = (
                        last
                        if len(token) == 1
                        or (last.isascii() and last.isprintable())
                        or _cell_len(last)
                        else ""
                    )
                else:
                    last_char = ""
                    if width > max_length:
                        return False
                continue
            state = _LineLengthState(width, has_visible, last_char, False, tab_size)

        if not state.feed_token(token, max_length):
            return False

    if state is None:
        return width <= max_length
    return state.finish_line(max_length)


def _get_braces_for_defaultdict(_object: defaultdict[Any, Any]) -> tuple[str, str, str]:
    return (
        f"defaultdict({_object.default_factory!r}, {{",
        "})",
        f"defaultdict({_object.default_factory!r}, {{}})",
    )


def _get_braces_for_deque(_object: deque[Any]) -> tuple[str, str, str]:
    if _object.maxlen is None:
        return ("deque([", "])", "deque()")
    return (
        "deque([",
        f"], maxlen={_object.maxlen})",
        f"deque(maxlen={_object.maxlen})",
    )


def _get_braces_for_array(_object: "array[Any]") -> tuple[str, str, str]:
    return (f"array({_object.typecode!r}, [", "])", f"array({_object.typecode!r})")


_BRACES: dict[type, Callable[[Any], tuple[str, str, str]]] = {
    os._Environ: lambda _object: ("environ({", "})", "environ({})"),
    array: _get_braces_for_array,
    defaultdict: _get_braces_for_defaultdict,
    Counter: lambda _object: ("Counter({", "})", "Counter()"),
    deque: _get_braces_for_deque,
    dict: lambda _object: ("{", "}", "{}"),
    UserDict: lambda _object: ("{", "}", "{}"),
    frozenset: lambda _object: ("frozenset({", "})", "frozenset()"),
    list: lambda _object: ("[", "]", "[]"),
    UserList: lambda _object: ("[", "]", "[]"),
    set: lambda _object: ("{", "}", "set()"),
    tuple: lambda _object: ("(", ")", "()"),
    MappingProxyType: lambda _object: ("mappingproxy({", "})", "mappingproxy({})"),
}
_CONTAINERS = tuple(_BRACES.keys())
_MAPPING_CONTAINERS = (dict, os._Environ, MappingProxyType, UserDict)


def is_expandable(obj: Any) -> bool:
    """Check if an object may be expanded by pretty print."""
    return (
        _safe_isinstance(obj, _CONTAINERS)
        or (is_dataclass(obj))
        or (hasattr(obj, "__rich_repr__"))
        or _is_attr_object(obj)
    ) and not isclass(obj)


@dataclass
class Node:
    """A node in a repr tree. May be atomic or a container."""

    key_repr: str = ""
    value_repr: str = ""
    open_brace: str = ""
    close_brace: str = ""
    empty: str = ""
    last: bool = False
    is_tuple: bool = False
    is_namedtuple: bool = False
    children: list["Node"] | None = None
    key_separator: str = ": "
    separator: str = ", "

    def iter_tokens(self) -> Iterable[str]:
        """Generate tokens for this node."""
        if self.key_repr:
            yield self.key_repr
            yield self.key_separator
        if self.value_repr:
            yield self.value_repr
        elif self.children is not None:
            if self.children:
                yield self.open_brace
                if self.is_tuple and not self.is_namedtuple and len(self.children) == 1:
                    yield from self.children[0].iter_tokens()
                    yield ","
                else:
                    for child in self.children:
                        yield from child.iter_tokens()
                        if not child.last:
                            yield self.separator
                yield self.close_brace
            else:
                yield self.empty

    def check_length(self, start_length: int, max_length: int) -> bool:
        """Check the length fits within a limit.

        Args:
            start_length (int): Starting length of the line (indent, prefix, suffix).
            max_length (int): Maximum length.

        Returns:
            bool: True if the node can be rendered within max length, otherwise False.
        """
        return _check_tokens_length(self.iter_tokens(), start_length, max_length)

    def __str__(self) -> str:
        repr_text = "".join(self.iter_tokens())
        return repr_text

    def render(
        self, max_width: int = 80, indent_size: int = 4, expand_all: bool = False
    ) -> str:
        """Render the node to a pretty repr.

        Args:
            max_width (int, optional): Maximum width of the repr. Defaults to 80.
            indent_size (int, optional): Size of indents. Defaults to 4.
            expand_all (bool, optional): Expand all levels. Defaults to False.

        Returns:
            str: A repr string of the original object.
        """
        lines = [_Line(node=self, is_root=True)]
        line_no = 0
        while line_no < len(lines):
            line = lines[line_no]
            if line.expandable and not line.expanded:
                if expand_all or not line.check_length(max_width):
                    lines[line_no : line_no + 1] = line.expand(indent_size)
            line_no += 1

        repr_str = "\n".join(str(line) for line in lines)
        return repr_str


@dataclass
class _Line:
    """A line in repr output."""

    parent: "_Line | None" = None
    is_root: bool = False
    node: Node | None = None
    text: str = ""
    suffix: str = ""
    whitespace: str = ""
    expanded: bool = False
    last: bool = False

    @property
    def expandable(self) -> bool:
        """Check if the line may be expanded."""
        return bool(self.node is not None and self.node.children)

    def _iter_tokens(self) -> Iterable[str]:
        """Generate tokens for length checking in output order, keeping full suffix."""
        if self.whitespace:
            yield self.whitespace
        if self.text:
            yield self.text
        if self.node is not None:
            yield from self.node.iter_tokens()
        if self.suffix:
            yield self.suffix

    def check_length(self, max_length: int) -> bool:
        """Check this line fits within a given number of cells."""
        return _check_tokens_length(self._iter_tokens(), 0, max_length)

    def expand(self, indent_size: int) -> Iterable["_Line"]:
        """Expand this line by adding children on their own line."""
        node = self.node
        assert node is not None
        whitespace = self.whitespace
        assert node.children
        if node.key_repr:
            new_line = yield _Line(
                text=f"{node.key_repr}{node.key_separator}{node.open_brace}",
                whitespace=whitespace,
            )
        else:
            new_line = yield _Line(text=node.open_brace, whitespace=whitespace)
        child_whitespace = self.whitespace + " " * indent_size
        tuple_of_one = node.is_tuple and len(node.children) == 1
        for last, child in loop_last(node.children):
            separator = "," if tuple_of_one else node.separator
            line = _Line(
                parent=new_line,
                node=child,
                whitespace=child_whitespace,
                suffix=separator,
                last=last and not tuple_of_one,
            )
            yield line

        yield _Line(
            text=node.close_brace,
            whitespace=whitespace,
            suffix=self.suffix,
            last=self.last,
        )

    def __str__(self) -> str:
        if self.last:
            return f"{self.whitespace}{self.text}{self.node or ''}"
        else:
            return (
                f"{self.whitespace}{self.text}{self.node or ''}{self.suffix.rstrip()}"
            )


def _is_namedtuple(obj: Any) -> bool:
    """Checks if an object is most likely a namedtuple. It is possible
    to craft an object that passes this check and isn't a namedtuple, but
    there is only a minuscule chance of this happening unintentionally.

    Args:
        obj (Any): The object to test

    Returns:
        bool: True if the object is a namedtuple. False otherwise.
    """
    try:
        fields = getattr(obj, "_fields", None)
    except Exception:
        # Being very defensive - if we cannot get the attr then its not a namedtuple
        return False
    return isinstance(obj, tuple) and isinstance(fields, tuple)


def traverse(
    _object: Any,
    max_length: int | None = None,
    max_string: int | None = None,
    max_depth: int | None = None,
) -> Node:
    """Traverse object and generate a tree.

    Args:
        _object (Any): Object to be traversed.
        max_length (int, optional): Maximum length of containers before abbreviating, or None for no abbreviation.
            Defaults to None.
        max_string (int, optional): Maximum length of string before truncating, or None to disable truncating.
            Defaults to None.
        max_depth (int, optional): Maximum depth of data structures, or None for no maximum.
            Defaults to None.

    Returns:
        Node: The root of a tree structure which can be used to render a pretty repr.
    """

    def to_repr(obj: Any) -> str:
        """Get repr string for an object, but catch errors."""
        if (
            max_string is not None
            and _safe_isinstance(obj, (bytes, str))
            and len(obj) > max_string
        ):
            truncated = len(obj) - max_string
            obj_repr = f"{obj[:max_string]!r}+{truncated}"
        else:
            try:
                obj_repr = repr(obj)
            except Exception as error:
                obj_repr = f"<repr-error {str(error)!r}>"
        return obj_repr

    visited_ids: set[int] = set()
    push_visited = visited_ids.add
    pop_visited = visited_ids.remove

    def _traverse(obj: Any, root: bool = False, depth: int = 0) -> Node:
        """Walk the object depth first."""

        obj_id = id(obj)
        if obj_id in visited_ids:
            # Recursion detected
            return Node(value_repr="...")

        obj_type = type(obj)
        children: list[Node]
        reached_max_depth = max_depth is not None and depth >= max_depth

        def iter_rich_args(rich_args: Any) -> Iterable[Any | tuple[str, Any]]:
            for arg in rich_args:
                if _safe_isinstance(arg, tuple):
                    if len(arg) == 3:
                        key, child, default = arg
                        if default == child:
                            continue
                        yield key, child
                    elif len(arg) == 2:
                        key, child = arg
                        yield key, child
                    elif len(arg) == 1:
                        yield arg[0]
                else:
                    yield arg

        try:
            fake_attributes = hasattr(
                obj, "awehoi234_wdfjwljet234_234wdfoijsdfmmnxpi492"
            )
        except Exception:
            fake_attributes = False

        rich_repr_result: RichReprResult | None = None
        if not fake_attributes:
            try:
                if hasattr(obj, "__rich_repr__") and not isclass(obj):
                    rich_repr_result = obj.__rich_repr__()
            except Exception:
                pass

        if rich_repr_result is not None:
            push_visited(obj_id)
            angular = getattr(obj.__rich_repr__, "angular", False)
            args = list(iter_rich_args(rich_repr_result))
            class_name = obj.__class__.__name__

            if args:
                children = []
                append = children.append

                if reached_max_depth:
                    if angular:
                        node = Node(value_repr=f"<{class_name}...>")
                    else:
                        node = Node(value_repr=f"{class_name}(...)")
                else:
                    if angular:
                        node = Node(
                            open_brace=f"<{class_name} ",
                            close_brace=">",
                            children=children,
                            last=root,
                            separator=" ",
                        )
                    else:
                        node = Node(
                            open_brace=f"{class_name}(",
                            close_brace=")",
                            children=children,
                            last=root,
                        )
                    for last, arg in loop_last(args):
                        if _safe_isinstance(arg, tuple):
                            key, child = arg
                            child_node = _traverse(child, depth=depth + 1)
                            child_node.last = last
                            child_node.key_repr = key
                            child_node.key_separator = "="
                            append(child_node)
                        else:
                            child_node = _traverse(arg, depth=depth + 1)
                            child_node.last = last
                            append(child_node)
            else:
                node = Node(
                    value_repr=f"<{class_name}>" if angular else f"{class_name}()",
                    children=[],
                    last=root,
                )
            pop_visited(obj_id)
        elif _is_attr_object(obj) and not fake_attributes:
            push_visited(obj_id)
            children = []
            append = children.append

            attr_fields = _get_attr_fields(obj)
            if attr_fields:
                if reached_max_depth:
                    node = Node(value_repr=f"{obj.__class__.__name__}(...)")
                else:
                    node = Node(
                        open_brace=f"{obj.__class__.__name__}(",
                        close_brace=")",
                        children=children,
                        last=root,
                    )

                    def iter_attrs() -> (
                        Iterable[tuple[str, Any, Callable[[Any], str] | None]]
                    ):
                        """Iterate over attr fields and values."""
                        for attr in attr_fields:
                            if attr.repr:
                                try:
                                    value = getattr(obj, attr.name)
                                except Exception as error:
                                    # Can happen, albeit rarely
                                    yield (attr.name, error, None)
                                else:
                                    yield (
                                        attr.name,
                                        value,
                                        attr.repr if callable(attr.repr) else None,
                                    )

                    for last, (name, value, repr_callable) in loop_last(iter_attrs()):
                        if repr_callable:
                            child_node = Node(value_repr=str(repr_callable(value)))
                        else:
                            child_node = _traverse(value, depth=depth + 1)
                        child_node.last = last
                        child_node.key_repr = name
                        child_node.key_separator = "="
                        append(child_node)
            else:
                node = Node(
                    value_repr=f"{obj.__class__.__name__}()", children=[], last=root
                )
            pop_visited(obj_id)
        elif (
            is_dataclass(obj)
            and not _safe_isinstance(obj, type)
            and not fake_attributes
            and _is_dataclass_repr(obj)
        ):
            push_visited(obj_id)
            children = []
            append = children.append
            if reached_max_depth:
                node = Node(value_repr=f"{obj.__class__.__name__}(...)")
            else:
                node = Node(
                    open_brace=f"{obj.__class__.__name__}(",
                    close_brace=")",
                    children=children,
                    last=root,
                    empty=f"{obj.__class__.__name__}()",
                )

                for last, field in loop_last(
                    field
                    for field in fields(obj)
                    if field.repr and hasattr(obj, field.name)
                ):
                    child_node = _traverse(getattr(obj, field.name), depth=depth + 1)
                    child_node.key_repr = field.name
                    child_node.last = last
                    child_node.key_separator = "="
                    append(child_node)

            pop_visited(obj_id)
        elif _is_namedtuple(obj) and _has_default_namedtuple_repr(obj):
            push_visited(obj_id)
            class_name = obj.__class__.__name__
            if reached_max_depth:
                # If we've reached the max depth, we still show the class name, but not its contents
                node = Node(
                    value_repr=f"{class_name}(...)",
                )
            else:
                children = []
                append = children.append
                node = Node(
                    open_brace=f"{class_name}(",
                    close_brace=")",
                    children=children,
                    empty=f"{class_name}()",
                )
                for last, (key, value) in loop_last(obj._asdict().items()):
                    child_node = _traverse(value, depth=depth + 1)
                    child_node.key_repr = key
                    child_node.last = last
                    child_node.key_separator = "="
                    append(child_node)
            pop_visited(obj_id)
        elif _safe_isinstance(obj, _CONTAINERS):
            for container_type in _CONTAINERS:
                if _safe_isinstance(obj, container_type):
                    obj_type = container_type
                    break

            push_visited(obj_id)

            open_brace, close_brace, empty = _BRACES[obj_type](obj)

            if reached_max_depth:
                node = Node(value_repr=f"{open_brace}...{close_brace}")
            elif obj_type.__repr__ != type(obj).__repr__:
                node = Node(value_repr=to_repr(obj), last=root)
            elif obj:
                children = []
                node = Node(
                    open_brace=open_brace,
                    close_brace=close_brace,
                    children=children,
                    last=root,
                )
                append = children.append
                num_items = len(obj)
                last_item_index = num_items - 1

                if _safe_isinstance(obj, _MAPPING_CONTAINERS):
                    iter_items = iter(obj.items())
                    if max_length is not None:
                        iter_items = islice(iter_items, max_length)
                    for index, (key, child) in enumerate(iter_items):
                        child_node = _traverse(child, depth=depth + 1)
                        child_node.key_repr = to_repr(key)
                        child_node.last = index == last_item_index
                        append(child_node)
                else:
                    iter_values = iter(obj)
                    if max_length is not None:
                        iter_values = islice(iter_values, max_length)
                    for index, child in enumerate(iter_values):
                        child_node = _traverse(child, depth=depth + 1)
                        child_node.last = index == last_item_index
                        append(child_node)
                if max_length is not None and num_items > max_length:
                    append(Node(value_repr=f"... +{num_items - max_length}", last=True))
            else:
                node = Node(empty=empty, children=[], last=root)

            pop_visited(obj_id)
        else:
            node = Node(value_repr=to_repr(obj), last=root)
        node.is_tuple = type(obj) == tuple
        node.is_namedtuple = _is_namedtuple(obj)
        return node

    node = _traverse(_object, root=True)
    return node


def pretty_repr(
    _object: Any,
    *,
    max_width: int = 80,
    indent_size: int = 4,
    max_length: int | None = None,
    max_string: int | None = None,
    max_depth: int | None = None,
    expand_all: bool = False,
) -> str:
    """Prettify repr string by expanding on to new lines to fit within a given width.

    Args:
        _object (Any): Object to repr.
        max_width (int, optional): Desired maximum width of repr string. Defaults to 80.
        indent_size (int, optional): Number of spaces to indent. Defaults to 4.
        max_length (int, optional): Maximum length of containers before abbreviating, or None for no abbreviation.
            Defaults to None.
        max_string (int, optional): Maximum length of string before truncating, or None to disable truncating.
            Defaults to None.
        max_depth (int, optional): Maximum depth of nested data structure, or None for no depth.
            Defaults to None.
        expand_all (bool, optional): Expand all containers regardless of available width. Defaults to False.

    Returns:
        str: A possibly multi-line representation of the object.
    """

    if _safe_isinstance(_object, Node):
        node = _object
    else:
        node = traverse(
            _object, max_length=max_length, max_string=max_string, max_depth=max_depth
        )
    repr_str: str = node.render(
        max_width=max_width, indent_size=indent_size, expand_all=expand_all
    )
    return repr_str


def pprint(
    _object: Any,
    *,
    console: "Console | None" = None,
    indent_guides: bool = True,
    max_length: int | None = None,
    max_string: int | None = None,
    max_depth: int | None = None,
    expand_all: bool = False,
) -> None:
    """A convenience function for pretty printing.

    Args:
        _object (Any): Object to pretty print.
        console (Console, optional): Console instance, or None to use default. Defaults to None.
        max_length (int, optional): Maximum length of containers before abbreviating, or None for no abbreviation.
            Defaults to None.
        max_string (int, optional): Maximum length of strings before truncating, or None to disable. Defaults to None.
        max_depth (int, optional): Maximum depth for nested data structures, or None for unlimited depth. Defaults to None.
        indent_guides (bool, optional): Enable indentation guides. Defaults to True.
        expand_all (bool, optional): Expand all containers. Defaults to False.
    """
    _console = get_console() if console is None else console
    _console.print(
        Pretty(
            _object,
            max_length=max_length,
            max_string=max_string,
            max_depth=max_depth,
            indent_guides=indent_guides,
            expand_all=expand_all,
            overflow="ignore",
        ),
        soft_wrap=True,
    )


if __name__ == "__main__":  # pragma: no cover

    class BrokenRepr:
        def __repr__(self) -> str:
            1 / 0
            return "this will fail"

    from typing import NamedTuple

    class StockKeepingUnit(NamedTuple):
        name: str
        description: str
        price: float
        category: str
        reviews: list[str]

    d = defaultdict(int)
    d["foo"] = 5
    data = {
        "foo": [
            1,
            "Hello World!",
            100.123,
            323.232,
            432324.0,
            {5, 6, 7, (1, 2, 3, 4), 8},
        ],
        "bar": frozenset({1, 2, 3}),
        "defaultdict": defaultdict(
            list, {"crumble": ["apple", "rhubarb", "butter", "sugar", "flour"]}
        ),
        "counter": Counter(
            [
                "apple",
                "orange",
                "pear",
                "kumquat",
                "kumquat",
                "durian" * 100,
            ]
        ),
        "atomic": (False, True, None),
        "namedtuple": StockKeepingUnit(
            "Sparkling British Spring Water",
            "Carbonated spring water",
            0.9,
            "water",
            ["its amazing!", "its terrible!"],
        ),
        "Broken": BrokenRepr(),
    }
    data["foo"].append(data)  # type: ignore[attr-defined]

    from rich import print

    print(Pretty(data, indent_guides=True, max_string=20))

    class Thing:
        def __repr__(self) -> str:
            return "Hello\x1b[38;5;239m World!"

    print(Pretty(Thing()))
