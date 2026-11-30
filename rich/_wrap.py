from __future__ import annotations

import re
from typing import Iterable

from ._loop import loop_last
from .cells import CellSpan, cell_len, chop_cells, split_graphemes

re_word = re.compile(r"\s*\S+\s*")

_NO_BREAK_BEFORE = frozenset("，。、；：！？）】》」』〕〗〉｝］”’…—～·.,!?;:)]}")
_NO_BREAK_AFTER = frozenset("（【《「『〔〖〈｛［“‘([{")


def _is_cjk_char(character: str) -> bool:
    """Return True if character is a CJK ideograph, kana, hangul, or fullwidth form."""
    codepoint = ord(character)
    return (
        0x2E80 <= codepoint <= 0x9FFF
        or 0xAC00 <= codepoint <= 0xD7AF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0xFE10 <= codepoint <= 0xFE1F
        or 0xFE30 <= codepoint <= 0xFE4F
        or 0xFF01 <= codepoint <= 0xFF60
        or 0xFFE0 <= codepoint <= 0xFFE6
        or 0x20000 <= codepoint <= 0x3FFFF
    )


def _segment_cjk_units(
    core: str, spans: list[CellSpan]
) -> list[tuple[int, int, int, bool, int, int]]:
    """Merge grapheme spans into atomic CJK/wide-emoji/kinsoku wrap units.

    Each unit is ``(start, end, cell_width, is_all_breakable, span_start, span_end)``.
    """
    units: list[tuple[int, int, int, bool, int, int]] = []
    if not spans:
        return units

    is_cjk = _is_cjk_char
    no_break_before = _NO_BREAK_BEFORE
    no_break_after = _NO_BREAK_AFTER
    span_count = len(spans)

    u_start, u_end, u_width = spans[0]
    prev_ch = core[u_start]
    prev_w = u_width
    prev_is_breakable = u_width >= 2 or is_cjk(prev_ch)
    u_all_breakable = prev_w == 0 or prev_is_breakable
    span_start = 0

    for idx in range(1, span_count):
        g_start, g_end, g_width = spans[idx]
        curr_ch = core[g_start]
        curr_is_breakable = g_width >= 2 or is_cjk(curr_ch)

        should_break = False
        if prev_w > 0 and prev_ch not in no_break_after:
            if (
                prev_is_breakable or curr_is_breakable
            ) and curr_ch not in no_break_before:
                should_break = True
            elif (
                not prev_is_breakable
                and not curr_is_breakable
                and curr_ch in no_break_after
            ):
                look = idx + 1
                while look < span_count:
                    look_start, _look_end, look_w = spans[look]
                    if look_w == 0:
                        look += 1
                        continue
                    look_ch = core[look_start]
                    if look_w >= 2 or is_cjk(look_ch):
                        should_break = True
                        break
                    if look_ch in no_break_after:
                        look += 1
                        continue
                    break

        if should_break:
            units.append((u_start, u_end, u_width, u_all_breakable, span_start, idx))
            u_start = g_start
            u_end = g_end
            u_width = g_width
            u_all_breakable = g_width == 0 or curr_is_breakable
            span_start = idx
        else:
            if prev_is_breakable and curr_ch in no_break_before:
                curr_is_breakable = True
            u_end = g_end
            u_width += g_width
            if g_width > 0 and not curr_is_breakable:
                u_all_breakable = False

        prev_ch = curr_ch
        prev_w = g_width
        prev_is_breakable = curr_is_breakable

    units.append((u_start, u_end, u_width, u_all_breakable, span_start, span_count))
    return units


def _relaxed_cjk_pieces(
    core: str,
    spans: list[CellSpan],
    span_start: int,
    span_end: int,
    width: int,
) -> list[tuple[int, int]] | None:
    """Split an oversized unit on CJK/wide-emoji boundaries without kinsoku restrictions.

    Returns ``(start_offset, cell_width)`` pieces if every piece fits within
    ``width``, or ``None`` if any piece still exceeds ``width``.
    """
    is_cjk = _is_cjk_char
    no_break_before = _NO_BREAK_BEFORE
    pieces: list[tuple[int, int]] = []

    p_start, _p_end, p_width = spans[span_start]
    prev_w = p_width
    prev_is_breakable = p_width >= 2 or is_cjk(core[p_start])

    for idx in range(span_start + 1, span_end):
        g_start, _g_end, g_width = spans[idx]
        curr_ch = core[g_start]
        curr_is_breakable = g_width >= 2 or is_cjk(curr_ch)
        if prev_w > 0 and (prev_is_breakable or curr_is_breakable):
            if p_width > width:
                return None
            pieces.append((p_start, p_width))
            p_start = g_start
            p_width = g_width
            if prev_is_breakable and curr_ch in no_break_before:
                curr_is_breakable = True
        else:
            p_width += g_width
        prev_w = g_width
        prev_is_breakable = curr_is_breakable

    if p_width > width:
        return None
    pieces.append((p_start, p_width))
    return pieces


def _is_opening_piece(core: str, start: int, end: int) -> bool:
    """Return True if a relaxed piece consists only of opening punctuation."""
    no_break_after = _NO_BREAK_AFTER
    if core[start] not in no_break_after:
        return False
    for idx in range(start + 1, end):
        character = core[idx]
        if character not in no_break_after and cell_len(character) > 0:
            return False
    return True


def _should_flush_before_relaxed(
    core: str,
    u_end: int,
    relaxed: list[tuple[int, int]],
    cell_offset: int,
    width: int,
) -> bool:
    """Return True if flushing before a relaxed unit is needed or keeps opening brackets attached."""
    piece_count = len(relaxed)
    open_count = 0
    opening_width = 0
    while open_count < piece_count:
        p_start, p_width = relaxed[open_count]
        p_end = relaxed[open_count + 1][0] if open_count + 1 < piece_count else u_end
        if _is_opening_piece(core, p_start, p_end):
            opening_width += p_width
            open_count += 1
        else:
            break
    if open_count == piece_count:
        open_count -= 1
        opening_width -= relaxed[open_count][1]
    if open_count == 0:
        return True
    prefix_with_word_width = opening_width + relaxed[open_count][1]
    return cell_offset + opening_width > width or prefix_with_word_width <= width


def _pack_cjk_word(
    word: str,
    stripped_word: str,
    core: str,
    word_length: int,
    start: int,
    width: int,
    fold: bool,
    cell_offset: int,
    break_positions: list[int],
) -> int:
    """Pack an oversized CJK/mixed word into lines, returning updated cell_offset."""
    _cell_len = cell_len
    append = break_positions.append

    def emit_break(offset: int) -> None:
        if offset > 0 and (not break_positions or break_positions[-1] < offset):
            append(offset)

    has_content = cell_offset > 0
    leading_len = len(stripped_word) - len(core)
    ws_offset = start
    if leading_len:
        leading_ws = stripped_word[:leading_len]
        leading_ws_width = _cell_len(leading_ws)
        if leading_ws_width <= width:
            cell_offset += leading_ws_width
        elif fold:
            for last, chunk in loop_last(chop_cells(leading_ws, width=width)):
                if last:
                    cell_offset = _cell_len(chunk)
                else:
                    ws_offset += len(chunk)
                    emit_break(ws_offset)
        else:
            cell_offset += leading_ws_width

    base_offset = start + leading_len
    spans, _ = split_graphemes(core)
    units = _segment_cjk_units(core, spans)

    for u_start, u_end, u_width, is_all_breakable, span_start, span_end in units:
        abs_start = base_offset + u_start
        if cell_offset + u_width <= width:
            cell_offset += u_width
        elif not has_content and cell_offset > 0:
            if fold or is_all_breakable:
                chunk_offset = ws_offset
                for last, chunk in loop_last(
                    chop_cells(
                        stripped_word[ws_offset - start : leading_len + u_end],
                        width=width,
                    )
                ):
                    if last:
                        cell_offset = _cell_len(chunk)
                    else:
                        chunk_offset += len(chunk)
                        emit_break(chunk_offset)
            else:
                relaxed = _relaxed_cjk_pieces(core, spans, span_start, span_end, width)
                if relaxed is not None and cell_offset + relaxed[0][1] <= width:
                    for p_start, p_width in relaxed:
                        if cell_offset + p_width <= width:
                            cell_offset += p_width
                        else:
                            emit_break(base_offset + p_start)
                            cell_offset = p_width
                else:
                    cell_offset += u_width
        elif u_width <= width:
            emit_break(abs_start)
            cell_offset = u_width
        else:
            if fold or is_all_breakable:
                if cell_offset > 0:
                    emit_break(abs_start)
                    cell_offset = 0
                chunk_offset = abs_start
                for last, chunk in loop_last(
                    chop_cells(core[u_start:u_end], width=width)
                ):
                    if last:
                        cell_offset = _cell_len(chunk)
                    else:
                        chunk_offset += len(chunk)
                        emit_break(chunk_offset)
            else:
                relaxed = _relaxed_cjk_pieces(core, spans, span_start, span_end, width)
                if relaxed is not None:
                    if cell_offset > 0 and _should_flush_before_relaxed(
                        core, u_end, relaxed, cell_offset, width
                    ):
                        emit_break(abs_start)
                        cell_offset = 0
                    for p_start, p_width in relaxed:
                        if cell_offset + p_width <= width:
                            cell_offset += p_width
                        else:
                            emit_break(base_offset + p_start)
                            cell_offset = p_width
                else:
                    if cell_offset > 0:
                        emit_break(abs_start)
                    cell_offset = u_width
        has_content = True

    trailing_ws_width = _cell_len(word) - word_length
    return cell_offset + trailing_ws_width


def words(text: str) -> Iterable[tuple[int, int, str]]:
    """Yields each word from the text as a tuple
    containing (start_index, end_index, word). A "word" in this context may
    include the actual word and any whitespace to the right.
    """
    position = 0
    word_match = re_word.match(text, position)
    while word_match is not None:
        start, end = word_match.span()
        word = word_match.group(0)
        yield start, end, word
        word_match = re_word.match(text, end)


def divide_line(text: str, width: int, fold: bool = True) -> list[int]:
    """Given a string of text, and a width (measured in cells), return a list
    of cell offsets which the string should be split at in order for it to fit
    within the given width.

    Args:
        text: The text to examine.
        width: The available cell width.
        fold: If True, words longer than `width` will be folded onto a new line.

    Returns:
        A list of indices to break the line at.
    """
    if width <= 0:
        return []
    break_positions: list[int] = []  # offsets to insert the breaks at
    append = break_positions.append
    cell_offset = 0
    _cell_len = cell_len

    for start, _end, word in words(text):
        stripped_word = word.rstrip()
        word_length = _cell_len(stripped_word)
        remaining_space = width - cell_offset
        word_fits_remaining_space = remaining_space >= word_length

        if word_fits_remaining_space:
            # Simplest case - the word fits within the remaining width for this line.
            cell_offset += _cell_len(word)
        else:
            # Not enough space remaining for this word on the current line.
            if word_length > width:
                # The word doesn't fit on any line, so we can't simply
                # place it on the next line...
                if width >= 2 and not word.isascii():
                    core = stripped_word.lstrip()
                    if not core.isascii() and any(map(_is_cjk_char, core)):
                        cell_offset = _pack_cjk_word(
                            word,
                            stripped_word,
                            core,
                            word_length,
                            start,
                            width,
                            fold,
                            cell_offset,
                            break_positions,
                        )
                        continue
                if fold:
                    # Fold the word across multiple lines.
                    folded_word = chop_cells(stripped_word, width=width)
                    trailing_whitespace = _cell_len(word) - word_length
                    for last, line in loop_last(folded_word):
                        if start:
                            append(start)
                        if last:
                            cell_offset = _cell_len(line) + trailing_whitespace
                        else:
                            start += len(line)
                else:
                    # Folding isn't allowed, so crop the word.
                    if start:
                        append(start)
                    cell_offset = _cell_len(word)
            elif cell_offset and start:
                # The word doesn't fit within the remaining space on the current
                # line, but it *can* fit on to the next (empty) line.
                append(start)
                cell_offset = _cell_len(word)

    return break_positions


if __name__ == "__main__":  # pragma: no cover
    from .console import Console

    console = Console(width=10)
    console.print("12345 abcdefghijklmnopqrstuvwyxzABCDEFGHIJKLMNOPQRSTUVWXYZ 12345")
    print(chop_cells("abcdefghijklmnopqrstuvwxyz", 10))

    console = Console(width=20)
    console.rule()
    console.print("TextualはPythonの高速アプリケーション開発フレームワークです")

    console.rule()
    console.print("アプリケーションは1670万色を使用でき")
