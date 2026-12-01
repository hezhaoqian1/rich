from __future__ import annotations

import re
from functools import lru_cache
from typing import TYPE_CHECKING, Callable, NamedTuple, Sequence

from rich._unicode_data import VERSION_SET as _UNICODE_VERSION_SET
from rich._unicode_data import _load as _load_cell_table
from rich._unicode_data import _resolve_version as _resolve_unicode_version

if TYPE_CHECKING:
    from functools import _CacheInfo, _CacheParameters
    from typing import Protocol

    class _CachedCharacterCellSize(Protocol):
        def __call__(self, character: str, unicode_version: str = "auto") -> int: ...
        def cache_info(self) -> _CacheInfo: ...
        def cache_clear(self) -> None: ...
        def cache_parameters(self) -> _CacheParameters: ...

    class _CachedCellLen(Protocol):
        def __call__(self, text: str, unicode_version: str = "auto") -> int: ...
        def cache_info(self) -> _CacheInfo: ...
        def cache_clear(self) -> None: ...
        def cache_parameters(self) -> _CacheParameters: ...


CellSpan = tuple[int, int, int]

# Ranges of unicode ordinals that produce a 1-cell wide character
# This is non-exhaustive, but covers most common Western characters
_SINGLE_CELL_UNICODE_RANGES: list[tuple[int, int]] = [
    (0x20, 0x7E),  # Latin (excluding non-printable)
    (0xA0, 0xAC),
    (0xAE, 0x002FF),
    (0x00370, 0x00482),  # Greek / Cyrillic
    (0x02500, 0x025FC),  # Box drawing, box elements, geometric shapes
    (0x02800, 0x028FF),  # Braille
]

# A frozen set of characters that are a single cell wide
_SINGLE_CELLS = frozenset(
    [
        character
        for _start, _end in _SINGLE_CELL_UNICODE_RANGES
        for character in map(chr, range(_start, _end + 1))
    ]
)

# When called with a string this will return True if all
# characters are single-cell, otherwise False
_is_single_cell_widths: Callable[[str], bool] = _SINGLE_CELLS.issuperset

# Fitzpatrick skin tone modifiers (U+1F3FB..U+1F3FF)
_SKIN_TONE_MODIFIERS = frozenset(
    {"\U0001f3fb", "\U0001f3fc", "\U0001f3fd", "\U0001f3fe", "\U0001f3ff"}
)

# Narrow (width-1) Emoji_Modifier_Base codepoints that widen to 2 cells
# when followed by a Fitzpatrick skin tone modifier per UTS #51
_NARROW_EMOJI_MODIFIER_BASES = frozenset(
    {
        "\u261d",  # ☝ WHITE UP POINTING INDEX
        "\u26f9",  # ⛹ PERSON WITH BALL
        "\u270c",  # ✌ VICTORY HAND
        "\u270d",  # ✍ WRITING HAND
        "\U0001f3cb",  # 🏋 WEIGHT LIFTER
        "\U0001f3cc",  # 🏌 GOLFER
        "\U0001f574",  # 🕴 MAN IN BUSINESS SUIT LEVITATING
        "\U0001f575",  # 🕵 SLEUTH OR SPY
        "\U0001f590",  # 🖐 RAISED HAND WITH FINGERS SPLAYED
    }
)

# Unicode versions prior to 9.0.0 (wide emoji presentation) and 6.0.0 (Regional Indicators)
_PRE_EMOJI_WIDE_VERSIONS = frozenset(
    {
        "4.1.0",
        "5.0.0",
        "5.1.0",
        "5.2.0",
        "6.0.0",
        "6.1.0",
        "6.2.0",
        "6.3.0",
        "7.0.0",
        "8.0.0",
    }
)
_PRE_RI_VERSIONS = frozenset({"4.1.0", "5.0.0", "5.1.0", "5.2.0"})

# Modifiers that can change cell_len beyond summing individual character widths
_SPECIAL_CELL_RE = re.compile(r"[\u200d\ufe0f\U0001f3fb-\U0001f3ff]")
_SPECIAL_CELL_SPLIT_RE = re.compile(r"([\u200d\ufe0f\U0001f3fb-\U0001f3ff])")
_special_cell_search = _SPECIAL_CELL_RE.search
_special_cell_split = _SPECIAL_CELL_SPLIT_RE.split

# Codepoints that require stateful grapheme clustering in split_graphemes
_COMPLEX_GRAPHEME_RE = re.compile(
    r"[\u200d\ufe0f\U0001f1e6-\U0001f1ff\U0001f3fb-\U0001f3ff]"
)
_complex_grapheme_search = _COMPLEX_GRAPHEME_RE.search

# Provably width == 2 across ALL 21 Unicode versions (4.1.0..17.0.0), disjoint from
# zero-width, combining, ZWJ, VS16, RI, skin-tone, and narrow_to_wide codepoints:
# - 0x3000..0x3029 (excludes 0x302A..0x302F width-0 tone marks)
# - 0x3041..0x3096, 0x309B..0x30FF (excludes 0x3099..0x309A combining dakuten)
# - 0x3400..0x4DB5 (CJK Ext-A)
# - 0x4E00..0x9FBB (excludes 0x9FBC..0x9FFF which is width-1 in Unicode 4.1.0!)
# - 0xAC00..0xD7A3 (Hangul syllables)
# - 0xFF01..0xFF60, 0xFFE0..0xFFE6 (Fullwidth forms)
_DOUBLE_CELL_RE = re.compile(
    r"[\u3000-\u3029\u3041-\u3096\u309b-\u30ff\u3400-\u4db5\u4e00-\u9fbb\uac00-\ud7a3\uff01-\uff60\uffe0-\uffe6]+"
)
_double_cell_fullmatch = _DOUBLE_CELL_RE.fullmatch


class CellTable(NamedTuple):
    """Contains unicode data required to measure the cell widths of glyphs."""

    unicode_version: str
    widths: Sequence[tuple[int, int, int]]
    narrow_to_wide: frozenset[str]


@lru_cache(maxsize=64)
def _get_char_size_for_version(resolved_version: str) -> Callable[[str], int]:
    table = _load_cell_table(resolved_version).widths
    last_end = table[-1][1]
    table_upper_bound = len(table) - 1

    @lru_cache(maxsize=4096)
    def _character_cell_size(character: str) -> int:
        codepoint = ord(character)
        if codepoint < 32 or 0x07F <= codepoint < 0x0A0:
            return 0
        if codepoint < 0x07F or codepoint > last_end:
            return 1

        lower_bound = 0
        upper_bound = table_upper_bound

        while lower_bound <= upper_bound:
            index = (lower_bound + upper_bound) >> 1
            start, end, width = table[index]
            if codepoint < start:
                upper_bound = index - 1
            elif codepoint > end:
                lower_bound = index + 1
            else:
                return width
        return 1

    return _character_cell_size


@lru_cache(maxsize=4096)
def _get_character_cell_size(character: str, unicode_version: str) -> int:
    resolved_version = (
        unicode_version
        if unicode_version in _UNICODE_VERSION_SET
        else _resolve_unicode_version(unicode_version)
    )
    return _get_char_size_for_version(resolved_version)(character)


def _clear_character_cell_size_cache() -> None:
    _get_character_cell_size.cache_clear()
    _get_char_size_for_version.cache_clear()


if TYPE_CHECKING:

    def _with_character_cell_size_cache(
        fn: Callable[[str, str], int],
    ) -> _CachedCharacterCellSize: ...

else:

    def _with_character_cell_size_cache(fn):
        setattr(fn, "cache_info", _get_character_cell_size.cache_info)
        setattr(fn, "cache_clear", _clear_character_cell_size_cache)
        setattr(fn, "cache_parameters", _get_character_cell_size.cache_parameters)
        return fn


@_with_character_cell_size_cache
def get_character_cell_size(character: str, unicode_version: str = "auto") -> int:
    """Get the cell size of a character.

    Args:
        character (str): A single character.
        unicode_version: Unicode version, `"auto"` to auto detect, `"latest"` for the latest unicode version.

    Returns:
        int: Number of cells (0, 1 or 2) occupied by that character.
    """
    resolved_version = (
        unicode_version
        if unicode_version in _UNICODE_VERSION_SET
        else _resolve_unicode_version(unicode_version)
    )
    return _get_character_cell_size(character, resolved_version)


@lru_cache(4096)
def _cached_cell_len(text: str, unicode_version: str) -> int:
    if text.isascii() and text.isprintable():
        return len(text)
    return _cell_len_resolved(text, unicode_version)


if TYPE_CHECKING:

    def _with_cell_len_cache(fn: Callable[[str, str], int]) -> _CachedCellLen: ...

else:

    def _with_cell_len_cache(fn):
        setattr(fn, "cache_info", _cached_cell_len.cache_info)
        setattr(fn, "cache_clear", _cached_cell_len.cache_clear)
        setattr(fn, "cache_parameters", _cached_cell_len.cache_parameters)
        return fn


@_with_cell_len_cache
def cached_cell_len(text: str, unicode_version: str = "auto") -> int:
    """Get the number of cells required to display text.

    This method always caches, which may use up a lot of memory. It is recommended to use
    `cell_len` over this method.

    Args:
        text (str): Text to display.
        unicode_version: Unicode version, `"auto"` to auto detect, `"latest"` for the latest unicode version.

    Returns:
        int: Get the number of cells required to display text.
    """
    resolved_version = (
        unicode_version
        if unicode_version in _UNICODE_VERSION_SET
        else _resolve_unicode_version(unicode_version)
    )
    return _cached_cell_len(text, resolved_version)


def cell_len(text: str, unicode_version: str = "auto") -> int:
    """Get the cell length of a string (length as it appears in the terminal).

    Args:
        text: String to measure.
        unicode_version: Unicode version, `"auto"` to auto detect, `"latest"` for the latest unicode version.

    Returns:
        Length of string in terminal cells.
    """
    if text.isascii():
        if text.isprintable():
            return len(text)
    elif (text in _SINGLE_CELLS) if len(text) == 1 else _is_single_cell_widths(text):
        return len(text)
    resolved_version = (
        unicode_version
        if unicode_version in _UNICODE_VERSION_SET
        else _resolve_unicode_version(unicode_version)
    )
    if len(text) < 512:
        return _cached_cell_len(text, resolved_version)
    return _cell_len_resolved(text, resolved_version)


def _can_zwj_join(next_character: str, pair_regional_indicators: bool) -> bool:
    """Return True if a zero width joiner can join with ``next_character``."""
    codepoint = ord(next_character)
    if 0x1F200 <= codepoint <= 0x1FFFF or 0x2600 <= codepoint < 0x2E80:
        return True
    if codepoint < 0x80:
        return next_character.isalnum()
    if codepoint < 0xA0 or next_character.isspace():
        return False
    if codepoint == 0x2026:  # HORIZONTAL ELLIPSIS "…"
        return False
    if 0x2500 <= codepoint <= 0x259F:  # Box Drawing & Block Elements
        return False
    if (
        0x2E80 <= codepoint <= 0x9FFF  # CJK Radicals/Symbols/Kana/Ideographs
        or 0xAC00 <= codepoint <= 0xD7AF  # Hangul Syllables
        or 0xF900 <= codepoint <= 0xFAFF  # CJK Compatibility Ideographs
        or 0xFF00 <= codepoint <= 0xFFEF  # Halfwidth & Fullwidth Forms
        or 0x20000 <= codepoint <= 0x3FFFF  # SIP/TIP CJK Ideographs
    ):
        return False
    if pair_regional_indicators and 0x1F1E6 <= codepoint <= 0x1F1FF:
        return False
    return True


def _zwj_widen_and_vs16_character(
    last_measured_character: str,
    joined_character: str,
    narrow_to_wide: frozenset[str],
    widen_emoji: bool,
    get_char_size: Callable[[str], int],
) -> tuple[int, str | None]:
    """Return ``(width_delta, next_vs16_character)`` for a ZWJ-joined character."""
    if (
        not last_measured_character.isascii()
        and last_measured_character in narrow_to_wide
        and not joined_character.isascii()
    ):
        if widen_emoji and get_char_size(joined_character) == 2:
            return 1, None
        if joined_character in narrow_to_wide:
            return 0, joined_character
    return 0, None


def _cell_len_resolved(text: str, resolved_version: str) -> int:
    """Measure cell length for a resolved Unicode version, chunk-jumping between special modifiers."""
    if (
        len(text) >= 16
        and "\u3000" <= text[-1] <= "\uffe6"
        and "\u3000" <= text[0] <= "\uffe6"
        and " " not in text
        and _double_cell_fullmatch(text) is not None
    ):
        return len(text) * 2
    get_char_size = _get_char_size_for_version(resolved_version)
    if _special_cell_search(text) is None:
        return sum(map(get_char_size, text))

    parts = _special_cell_split(text)
    part_count = len(parts)
    cell_table = _load_cell_table(resolved_version)
    narrow_to_wide = cell_table.narrow_to_wide
    widen_emoji = resolved_version not in _PRE_EMOJI_WIDE_VERSIONS
    pair_regional_indicators = resolved_version not in _PRE_RI_VERSIONS
    can_zwj_join = _can_zwj_join
    zwj_widen_fn = _zwj_widen_and_vs16_character
    narrow_modifier_bases = _NARROW_EMOJI_MODIFIER_BASES
    total_width = 0
    has_visible = False
    last_measured_character: str | None = None
    last_character_width = 0
    pending_chunks: list[str] = []
    append_chunk = pending_chunks.append

    idx = 0
    skip_first = False
    while idx < part_count:
        chunk: str = parts[idx]
        start = 1 if skip_first else 0
        skip_first = False
        chunk_len = len(chunk) - start

        if idx + 1 >= part_count:
            if chunk_len > 0:
                tail = chunk[start:] if start else chunk
                if tail.isascii() and tail.isprintable():
                    total_width += chunk_len
                else:
                    append_chunk(tail)
            break

        if chunk_len > 0:
            if chunk_len == 1:
                prev_character = chunk[start]
                if prev_width := get_char_size(prev_character):
                    total_width += prev_width
                    has_visible = True
                    last_measured_character = prev_character
                    last_character_width = prev_width
                else:
                    last_measured_character = None
                    last_character_width = 0
            else:
                prev_character = chunk[-1]
                prefix = chunk[start:-1]
                if prev_width := get_char_size(prev_character):
                    total_width += prev_width
                    has_visible = True
                    last_measured_character = prev_character
                    last_character_width = prev_width
                    if prefix.isascii() and prefix.isprintable():
                        total_width += chunk_len - 1
                    else:
                        append_chunk(prefix)
                else:
                    last_measured_character = None
                    last_character_width = 0
                    if prefix.isascii() and prefix.isprintable():
                        total_width += chunk_len - 1
                        has_visible = True
                    elif not has_visible:
                        prefix_width = sum(map(get_char_size, prefix))
                        total_width += prefix_width
                        if prefix_width:
                            has_visible = True
                    else:
                        append_chunk(prefix)

        character: str = parts[idx + 1]
        if character == "\u200d":
            if has_visible:
                next_chunk: str = parts[idx + 2]
                if next_chunk:
                    joined_character = next_chunk[0]
                    if (
                        "\U0001f200" <= joined_character <= "\U0001ffff"
                        or "\u2600" <= joined_character < "\u2e80"
                        or can_zwj_join(joined_character, pair_regional_indicators)
                    ):
                        if last_measured_character is not None:
                            zwj_widen, last_measured_character = zwj_widen_fn(
                                last_measured_character,
                                joined_character,
                                narrow_to_wide,
                                widen_emoji,
                                get_char_size,
                            )
                            total_width += zwj_widen
                        last_character_width = 0
                        skip_first = True
                        idx += 2
                        continue
                elif idx + 3 < part_count:
                    joined_character = parts[idx + 3]
                    if (
                        "\U0001f200" <= joined_character <= "\U0001ffff"
                        or "\u2600" <= joined_character < "\u2e80"
                        or can_zwj_join(joined_character, pair_regional_indicators)
                    ):
                        if last_measured_character is not None:
                            zwj_widen, last_measured_character = zwj_widen_fn(
                                last_measured_character,
                                joined_character,
                                narrow_to_wide,
                                widen_emoji,
                                get_char_size,
                            )
                            total_width += zwj_widen
                        last_character_width = 0
                        idx += 4
                        continue
            last_measured_character = None
            idx += 2
        elif character == "\ufe0f":
            if last_measured_character:
                total_width += last_measured_character in narrow_to_wide
                last_measured_character = None
            idx += 2
        else:
            if character_width := get_char_size(character):
                last_measured_character = character
                last_character_width = character_width
                total_width += character_width
                has_visible = True
            else:
                if (
                    widen_emoji
                    and last_character_width == 1
                    and last_measured_character in narrow_modifier_bases
                ):
                    total_width += 1
                last_measured_character = None
            idx += 2

    if pending_chunks:
        total_width += sum(
            map(
                get_char_size,
                (
                    pending_chunks[0]
                    if len(pending_chunks) == 1
                    else "".join(pending_chunks)
                ),
            )
        )

    return total_width


def _cell_len(text: str, unicode_version: str) -> int:
    """Get the cell length of a string (length as it appears in the terminal).

    Args:
        text: String to measure.
        unicode_version: Unicode version, `"auto"` to auto detect, `"latest"` for the latest unicode version.

    Returns:
        Length of string in terminal cells.
    """
    if text.isascii():
        if text.isprintable():
            return len(text)
    elif (text in _SINGLE_CELLS) if len(text) == 1 else _is_single_cell_widths(text):
        return len(text)
    resolved_version = (
        unicode_version
        if unicode_version in _UNICODE_VERSION_SET
        else _resolve_unicode_version(unicode_version)
    )
    return _cell_len_resolved(text, resolved_version)


def split_graphemes(
    text: str, unicode_version: str = "auto"
) -> "tuple[list[CellSpan], int]":
    """Divide text into spans that define a single grapheme, and additionally return the cell length of the whole string.

    The returned spans will cover every index in the string, with no gaps. It is possible for some graphemes to have a cell length of zero.
    This can occur for nonsense strings like two zero width joiners, or for control codes that don't contribute to the grapheme size.

    Args:
        text: String to split.
        unicode_version: Unicode version, `"auto"` to auto detect, `"latest"` for the latest unicode version.

    Returns:
        A tuple of a list of *spans* and the cell length of the entire string. A span is a list of tuples
            of three values consisting of (<START>, <END>, <CELL LENGTH>), where START and END are string indices,
            and CELL LENGTH is the cell length of the single grapheme.
    """
    if not text:
        return ([], 0)
    if text.isascii() and text.isprintable():
        length = len(text)
        return ([(index, index + 1, 1) for index in range(length)], length)
    if (
        "\u3000" <= text[-1] <= "\uffe6"
        and "\u3000" <= text[0] <= "\uffe6"
        and " " not in text
        and _double_cell_fullmatch(text) is not None
    ):
        length = len(text)
        return ([(index, index + 1, 2) for index in range(length)], length * 2)

    resolved_version = (
        unicode_version
        if unicode_version in _UNICODE_VERSION_SET
        else _resolve_unicode_version(unicode_version)
    )
    get_char_size = _get_char_size_for_version(resolved_version)
    spans: list[CellSpan] = []
    append = spans.append
    total_width = 0

    if _complex_grapheme_search(text) is None:
        for index, character in enumerate(text):
            if character_width := get_char_size(character):
                append((index, index + 1, character_width))
                total_width += character_width
            elif spans:
                start, _end, cell_length = spans[-1]
                spans[-1] = (start, index + 1, cell_length)
            else:
                append((index, index + 1, 0))
        return (spans, total_width)

    cell_table = _load_cell_table(resolved_version)
    narrow_to_wide = cell_table.narrow_to_wide
    widen_emoji = resolved_version not in _PRE_EMOJI_WIDE_VERSIONS
    pair_regional_indicators = resolved_version not in _PRE_RI_VERSIONS
    codepoint_count = len(text)
    index = 0
    last_measured_character: str | None = None
    last_character_width = 0

    while index < codepoint_count:
        character = text[index]
        if character == "\u200d" or character == "\ufe0f":
            if not spans:
                # ZWJ or variation selector at the beginning of the string doesn't really make sense.
                # But handle it, we must.
                append((index, index := index + 1, 0))
                continue
            if character == "\u200d":
                # zero width joiner
                # Only join with the following character if preceded by a visible character.
                # Also handles the case where a ZWJ is at the end of the string, and has nothing to join.
                zwj_widen = 0
                if total_width and index < (codepoint_count - 1):
                    joined_character = text[index + 1]
                    if _can_zwj_join(joined_character, pair_regional_indicators):
                        index += 2
                        if last_measured_character is not None:
                            zwj_widen, last_measured_character = (
                                _zwj_widen_and_vs16_character(
                                    last_measured_character,
                                    joined_character,
                                    narrow_to_wide,
                                    widen_emoji,
                                    get_char_size,
                                )
                            )
                        last_character_width = 0
                    else:
                        index += 1
                        last_measured_character = None
                else:
                    index += 1
                    last_measured_character = None
                start, _end, cell_length = spans[-1]
                if zwj_widen:
                    cell_length += zwj_widen
                    total_width += zwj_widen
                spans[-1] = (start, index, cell_length)
            else:
                # variation selector 16
                index += 1
                if last_measured_character:
                    start, _end, cell_length = spans[-1]
                    if last_measured_character in narrow_to_wide:
                        cell_length += 1
                        total_width += 1
                    last_measured_character = None
                    spans[-1] = (start, index, cell_length)
                else:
                    # No previous character to change the size of.
                    # Shouldn't occur in practice.
                    # But handle it, we must.
                    start, _end, cell_length = spans[-1]
                    spans[-1] = (start, index, cell_length)
            continue

        if (
            "\U0001f1e6" <= character <= "\U0001f1ff"
            and pair_regional_indicators
            and index + 1 < codepoint_count
            and "\U0001f1e6" <= text[index + 1] <= "\U0001f1ff"
        ):
            # Regional Indicator pair (flag emoji) is an atomic 2-cell grapheme
            last_measured_character = None
            append((index, index := index + 2, 2))
            total_width += 2
            continue

        if character_width := get_char_size(character):
            last_measured_character = character
            last_character_width = character_width
            append((index, index := index + 1, character_width))
            total_width += character_width
        else:
            # Character has zero width
            if spans:
                # zero width characters are associated with the previous character
                start, _end, cell_length = spans[-1]
                if (
                    widen_emoji
                    and character in _SKIN_TONE_MODIFIERS
                    and last_character_width == 1
                    and last_measured_character in _NARROW_EMOJI_MODIFIER_BASES
                ):
                    cell_length += 1
                    total_width += 1
                spans[-1] = (start, index := index + 1, cell_length)
            else:
                # A zero width character with no prior spans
                append((index, index := index + 1, 0))
            last_measured_character = None

    return (spans, total_width)


def _split_text(
    text: str, cell_position: int, unicode_version: str = "auto"
) -> tuple[str, str]:
    """Split text by cell position.

    If the cell position falls within a double width character, it is converted to two spaces.

    Args:
        text: Text to split.
        cell_position Offset in cells.
        unicode_version: Unicode version, `"auto"` to auto detect, `"latest"` for the latest unicode version.

    Returns:
        Tuple to two split strings.
    """
    if cell_position <= 0:
        return "", text

    resolved_version = (
        unicode_version
        if unicode_version in _UNICODE_VERSION_SET
        else _resolve_unicode_version(unicode_version)
    )
    cell_table = _load_cell_table(resolved_version)
    narrow_to_wide = cell_table.narrow_to_wide
    widen_emoji = resolved_version not in _PRE_EMOJI_WIDE_VERSIONS
    pair_regional_indicators = resolved_version not in _PRE_RI_VERSIONS
    get_char_size = _get_char_size_for_version(resolved_version)

    codepoint_count = len(text)
    index = 0
    total_width = 0
    last_measured_character: str | None = None
    last_character_width = 0
    has_span = False
    span_start = 0
    span_end = 0

    while index < codepoint_count:
        character = text[index]
        if character == "\u200d" or character == "\ufe0f":
            if not has_span:
                has_span = True
                span_start = index
                index += 1
                span_end = index
                continue
            if character == "\u200d":
                if total_width and index < (codepoint_count - 1):
                    joined_character = text[index + 1]
                    if _can_zwj_join(joined_character, pair_regional_indicators):
                        index += 2
                        if last_measured_character is not None:
                            zwj_widen, last_measured_character = (
                                _zwj_widen_and_vs16_character(
                                    last_measured_character,
                                    joined_character,
                                    narrow_to_wide,
                                    widen_emoji,
                                    get_char_size,
                                )
                            )
                            total_width += zwj_widen
                        last_character_width = 0
                    else:
                        index += 1
                        last_measured_character = None
                else:
                    index += 1
                    last_measured_character = None
                span_end = index
            else:
                index += 1
                if last_measured_character:
                    if last_measured_character in narrow_to_wide:
                        total_width += 1
                    last_measured_character = None
                span_end = index
            continue

        if (
            "\U0001f1e6" <= character <= "\U0001f1ff"
            and pair_regional_indicators
            and index + 1 < codepoint_count
            and "\U0001f1e6" <= text[index + 1] <= "\U0001f1ff"
        ):
            if has_span:
                if total_width == cell_position:
                    return text[:span_end], text[span_end:]
                if total_width > cell_position:
                    return text[:span_start] + " ", " " + text[span_end:]
            has_span = True
            span_start = index
            index += 2
            span_end = index
            total_width += 2
            last_measured_character = None
            continue

        if character_width := get_char_size(character):
            if has_span:
                if total_width == cell_position:
                    return text[:span_end], text[span_end:]
                if total_width > cell_position:
                    return text[:span_start] + " ", " " + text[span_end:]
            has_span = True
            span_start = index
            index += 1
            span_end = index
            total_width += character_width
            last_measured_character = character
            last_character_width = character_width
        else:
            if has_span:
                if (
                    widen_emoji
                    and character in _SKIN_TONE_MODIFIERS
                    and last_character_width == 1
                    and last_measured_character in _NARROW_EMOJI_MODIFIER_BASES
                ):
                    total_width += 1
                index += 1
                span_end = index
            else:
                has_span = True
                span_start = index
                index += 1
                span_end = index
            last_measured_character = None

    if total_width > cell_position:
        return text[:span_start] + " ", " " + text[span_end:]
    return text, ""


def split_text(
    text: str, cell_position: int, unicode_version: str = "auto"
) -> tuple[str, str]:
    """Split text by cell position.

    If the cell position falls within a double width character, it is converted to two spaces.

    Args:
        text: Text to split.
        cell_position Offset in cells.
        unicode_version: Unicode version, `"auto"` to auto detect, `"latest"` for the latest unicode version.

    Returns:
        Tuple to two split strings.
    """
    if cell_position <= 0:
        return "", text
    if (text.isascii() and text.isprintable()) or _is_single_cell_widths(text):
        return text[:cell_position], text[cell_position:]
    return _split_text(text, cell_position, unicode_version)


def set_cell_size(text: str, total: int, unicode_version: str = "auto") -> str:
    """Adjust a string by cropping or padding with spaces such that it fits within the given number of cells.

    Args:
        text: String to adjust.
        total: Desired size in cells.
        unicode_version: Unicode version.

    Returns:
        A string with cell size equal to total.
    """
    if total <= 0:
        return ""
    if (text.isascii() and text.isprintable()) or _is_single_cell_widths(text):
        size = len(text)
        if size < total:
            return text + " " * (total - size)
        return text[:total]
    resolved_version = (
        unicode_version
        if unicode_version in _UNICODE_VERSION_SET
        else _resolve_unicode_version(unicode_version)
    )
    cell_size = (
        _cached_cell_len(text, resolved_version)
        if len(text) < 512
        else _cell_len_resolved(text, resolved_version)
    )
    if cell_size == total:
        return text
    if cell_size < total:
        return text + " " * (total - cell_size)
    text, _ = _split_text(text, total, resolved_version)
    return text


def chop_cells(text: str, width: int, unicode_version: str = "auto") -> list[str]:
    """Split text into lines such that each line fits within the available (cell) width.

    Args:
        text: The text to fold such that it fits in the given width.
        width: The width available (number of cells).

    Returns:
        A list of strings such that each string in the list has cell width
        less than or equal to the available width.
    """
    if width <= 0:
        return []
    if text.isascii():
        if text.isprintable():
            return [text[index : index + width] for index in range(0, len(text), width)]
    elif _is_single_cell_widths(text):
        return [text[index : index + width] for index in range(0, len(text), width)]
    if (
        "\u3000" <= text[-1] <= "\uffe6"
        and "\u3000" <= text[0] <= "\uffe6"
        and " " not in text
        and _double_cell_fullmatch(text) is not None
    ):
        step = (width >> 1) or 1
        return [text[index : index + step] for index in range(0, len(text), step)]
    spans, _ = split_graphemes(text, unicode_version)
    line_size = 0  # Size of line in cells
    lines: list[str] = []
    line_offset = 0  # Offset (in codepoints) of start of line
    for start, end, cell_size in spans:
        if line_size and line_size + cell_size > width:
            lines.append(text[line_offset:start])
            line_offset = start
            line_size = 0
        line_size += cell_size
    if line_size:
        lines.append(text[line_offset:])

    return lines
