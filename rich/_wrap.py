from __future__ import annotations

import re
from typing import Callable, Iterable

from ._loop import loop_last
from ._unicode_data import VERSION_SET as _UNICODE_VERSION_SET
from ._unicode_data import _resolve_version
from .cells import _DOUBLE_CELL_RE, CellSpan, cell_len, chop_cells, split_graphemes

re_word = re.compile(r"\s*\S+\s*")

_NO_BREAK_BEFORE = frozenset(
    "，。、；：！？）】》」』〕〗〉｝］”’…—～·・ー〜％.,!?;:)]}"
)
_NO_BREAK_AFTER = frozenset("（【《「『〔〖〈｛［“‘￥＄([{")
_STRAIGHT_QUOTES = frozenset("\"'")
_OPENING_CJK_SMART_QUOTES = frozenset("“‘")
_RELAXABLE_CJK_PUNCT = frozenset("“”‘’")
_CJK_PAIR_CHARS = frozenset("—…")
_NON_WORD_SPAN_MODIFIERS = frozenset("\u200d\u20e3\ufe0f")

_CJK_CHAR_RE = re.compile(
    r"[\u1100-\u115f\u2e80-\u9fff\ua960-\ua97c\uac00-\ud7af"
    r"\uf900-\ufaff\ufe10-\ufe1f\ufe30-\ufe4f\uff01-\uff60\uffe0-\uffe6"
    r"\U00020000-\U0003ffff]"
)
_CJK_NON_HANGUL_RE = re.compile(
    r"[\u2e80-\u312f\u3190-\u9fff\uf900-\ufaff\ufe10-\ufe1f"
    r"\ufe30-\ufe4f\uff01-\uff60\uffe0-\uffe6\U00020000-\U0003ffff]"
)
_DOUBLE_CELL_NON_HANGUL_RE = re.compile(
    r"[\u3000-\u3029\u3041-\u3096\u309b-\u30ff\u3400-\u4db5\u4e00-\u9fbb\uff01-\uff60\uffe0-\uffe6]+"
)


def _is_hangul_char(character: str) -> bool:
    """Return True if character is a Hangul syllable or Hangul jamo."""
    codepoint = ord(character)
    return (
        0xAC00 <= codepoint <= 0xD7AF
        or 0x3130 <= codepoint <= 0x318F
        or 0x1100 <= codepoint <= 0x115F
        or 0xA960 <= codepoint <= 0xA97C
    )


def _is_cjk_non_hangul(character: str) -> bool:
    """Return True if character is a non-Hangul CJK ideograph, kana, or fullwidth form."""
    codepoint = ord(character)
    return (
        0x2E80 <= codepoint <= 0x312F
        or 0x3190 <= codepoint <= 0x9FFF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0xFE10 <= codepoint <= 0xFE1F
        or 0xFE30 <= codepoint <= 0xFE4F
        or 0xFF01 <= codepoint <= 0xFF60
        or 0xFFE0 <= codepoint <= 0xFFE6
        or 0x20000 <= codepoint <= 0x3FFFF
    )


def _is_cjk_char(character: str) -> bool:
    """Return True if character is a CJK ideograph, kana, hangul, or fullwidth form."""
    return _is_cjk_non_hangul(character) or _is_hangul_char(character)


def _is_breakable_span(
    character: str, span_width: int, is_cjk: Callable[[str], bool]
) -> bool:
    """Return True if a grapheme span can serve as a soft-wrap break boundary."""
    if span_width >= 2:
        if is_cjk is _is_cjk_char or character < "\u1100":
            return True
        if is_cjk is _is_cjk_non_hangul:
            return not _is_hangul_char(character)
        return not _is_hangul_char(character) or is_cjk(character)
    if character < "\u1100":
        return False
    return is_cjk(character)


def _is_cjk_pair_start(core: str, spans: list[CellSpan], idx: int) -> bool:
    """Return True if ``spans[idx:idx+2]`` is an exact 2-span ``——`` or ``……`` pair."""
    span_count = len(spans)
    if idx + 1 >= span_count:
        return False
    s0, e0, w0 = spans[idx]
    if w0 != 1 or e0 - s0 != 1:
        return False
    ch = core[s0]
    if ch not in _CJK_PAIR_CHARS:
        return False
    s1, e1, w1 = spans[idx + 1]
    if w1 != 1 or e1 - s1 != 1 or core[s1] != ch:
        return False
    if idx > 0:
        ps, _pe, pw = spans[idx - 1]
        if pw > 0 and core[ps] == ch:
            return False
    if idx + 2 < span_count:
        ns, _ne, nw = spans[idx + 2]
        if nw > 0 and core[ns] == ch:
            return False
    return True


def _is_ascii_word_span(core: str, start: int, end: int, width: int) -> bool:
    """Return True if ``core[start:end]`` is a 1-cell ASCII alphanumeric grapheme."""
    if width != 1:
        return False
    ch = core[start]
    if not (ch.isascii() and ch.isalnum()):
        return False
    if end - start == 1:
        return True
    span = core[start + 1 : end]
    return "\u20e3" not in span and "\ufe0f" not in span and "\u200d" not in span


def _has_non_word_span_modifier_after(
    text: str, char_idx: int, limit: int, unicode_version: str
) -> bool:
    """Return True if ``text[char_idx]`` is followed by a keycap/emoji modifier in its grapheme."""
    _cell_len = cell_len
    non_word_modifiers = _NON_WORD_SPAN_MODIFIERS
    pos = char_idx + 1
    while pos < limit:
        ch = text[pos]
        if ch.isascii():
            if (ch >= " " and ch != "\x7f") or ch.isspace():
                return False
        elif ch in non_word_modifiers:
            return True
        elif _cell_len(ch, unicode_version) > 0 or ch.isspace():
            return False
        pos += 1
    return False


def _is_ascii_apostrophe_span(
    core: str,
    spans: list[CellSpan],
    idx: int,
    prev_nz_idx: int,
    span_end: int,
    allow_leading: bool = False,
) -> bool:
    """Return True if ``spans[idx]`` is an internal (or optional leading) ASCII apostrophe."""
    if prev_nz_idx >= 0:
        prev_start, prev_end, prev_w = spans[prev_nz_idx]
        prev_ch = core[prev_start]
        prev_is_word = _is_ascii_word_span(core, prev_start, prev_end, prev_w)
    else:
        prev_ch = ""
        prev_is_word = False
    if not prev_is_word and not (
        allow_leading
        and (
            not prev_ch
            or (prev_ch in _NO_BREAK_AFTER and prev_ch != "‘")
            or prev_ch in _STRAIGHT_QUOTES
        )
    ):
        return False
    look = idx + 1
    while look < span_end:
        look_start, look_end, look_w = spans[look]
        if look_w == 0:
            look += 1
            continue
        return _is_ascii_word_span(core, look_start, look_end, look_w)
    return False


def _scan_quote_state(
    text: str,
    scan_start: int,
    scan_end: int,
    open_double: int,
    open_single: int,
    unicode_version: str = "auto",
) -> tuple[int, int]:
    """Advance straight-quote open counts across ``text[scan_start:scan_end]``."""
    next_dq = text.find('"', scan_start, scan_end)
    next_sq = text.find("'", scan_start, scan_end)
    if next_dq == -1 and next_sq == -1:
        return open_double, open_single

    _cell_len = cell_len
    non_word_modifiers = _NON_WORD_SPAN_MODIFIERS
    while next_dq != -1 or next_sq != -1:
        if next_dq != -1 and (next_sq == -1 or next_dq < next_sq):
            idx = next_dq
            quote_ch = '"'
        else:
            idx = next_sq
            quote_ch = "'"

        run_len = 1
        look = idx + 1
        next_ch = ""
        while look < scan_end:
            look_ch = text[look]
            if look_ch == quote_ch:
                run_len += 1
                look += 1
                continue
            if look_ch.isascii():
                if (look_ch >= " " and look_ch != "\x7f") or look_ch.isspace():
                    next_ch = look_ch
                    break
            elif _cell_len(look_ch, unicode_version) > 0 or look_ch.isspace():
                next_ch = look_ch
                break
            look += 1

        is_apostrophe = False
        if (
            quote_ch == "'"
            and run_len == 1
            and next_ch.isascii()
            and next_ch.isalnum()
            and not _has_non_word_span_modifier_after(
                text, look, scan_end, unicode_version
            )
        ):
            prev_idx = idx - 1
            while prev_idx >= 0:
                candidate = text[prev_idx]
                if candidate.isascii():
                    if (
                        candidate >= " " and candidate != "\x7f"
                    ) or candidate.isspace():
                        is_apostrophe = candidate.isalnum() and not (
                            prev_idx > 0 and text[prev_idx - 1] == "\u200d"
                        )
                        break
                elif (
                    candidate in non_word_modifiers
                    or _cell_len(candidate, unicode_version) > 0
                    or candidate.isspace()
                ):
                    break
                prev_idx -= 1

        if not is_apostrophe:
            open_q = open_double if quote_ch == '"' else open_single
            if open_q == 0:
                new_open_q = run_len if run_len % 2 == 1 else 0
            else:
                matched = open_q if open_q < run_len else run_len
                new_open_q = open_q - matched
                leftover = run_len - matched
                if new_open_q == 0 and leftover % 2 == 1:
                    new_open_q = leftover
            if quote_ch == '"':
                open_double = new_open_q
            else:
                open_single = new_open_q

        if quote_ch == '"':
            next_dq = text.find('"', look, scan_end)
        else:
            next_sq = text.find("'", look, scan_end)

    return open_double, open_single


def _segment_cjk_units_unquoted(
    core: str,
    spans: list[CellSpan],
    is_cjk: Callable[[str], bool],
) -> list[tuple[int, int, int, bool, int, int]]:
    """Fast path for ``_segment_cjk_units`` when ``core`` contains no straight quotes."""
    units: list[tuple[int, int, int, bool, int, int]] = []
    append = units.append
    no_break_before = _NO_BREAK_BEFORE
    no_break_after = _NO_BREAK_AFTER
    opening_cjk_smart_quotes = _OPENING_CJK_SMART_QUOTES
    cjk_pair_chars = _CJK_PAIR_CHARS
    span_count = len(spans)
    all_wide_breakable = is_cjk is _is_cjk_char
    is_non_hangul = is_cjk is _is_cjk_non_hangul
    is_hangul = _is_hangul_char

    open_look_end = -1
    open_look_breakable = False

    u_start, u_end, u_width = spans[0]
    prev_ch = core[u_start]
    prev_w = u_width
    prev_is_breakable = _is_breakable_span(prev_ch, u_width, is_cjk)
    u_all_breakable = prev_w == 0 or prev_is_breakable
    prev_nz_ch = prev_ch if prev_w > 0 else ""
    prev_nz_idx = 0 if prev_w > 0 else -1
    span_start = 0

    for idx in range(1, span_count):
        g_start, g_end, g_width = spans[idx]
        curr_ch = core[g_start]
        if g_width >= 2:
            if all_wide_breakable or curr_ch < "\u1100":
                curr_is_breakable = True
            elif is_non_hangul:
                curr_is_breakable = not is_hangul(curr_ch)
            else:
                curr_is_breakable = not is_hangul(curr_ch) or is_cjk(curr_ch)
        elif curr_ch < "\u1100":
            curr_is_breakable = False
        else:
            curr_is_breakable = is_cjk(curr_ch)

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
                if curr_ch in opening_cjk_smart_quotes:
                    should_break = True
                elif idx < open_look_end:
                    should_break = open_look_breakable
                else:
                    look = idx + 1
                    open_look_breakable = False
                    while look < span_count:
                        look_start, _look_end, look_w = spans[look]
                        if look_w == 0:
                            look += 1
                            continue
                        look_ch = core[look_start]
                        if (
                            _is_breakable_span(look_ch, look_w, is_cjk)
                            or look_ch in opening_cjk_smart_quotes
                        ):
                            open_look_breakable = True
                            break
                        if look_ch in no_break_after:
                            look += 1
                            continue
                        break
                    open_look_end = look
                    should_break = open_look_breakable

        if should_break:
            append((u_start, u_end, u_width, u_all_breakable, span_start, idx))
            u_start = g_start
            u_end = g_end
            u_width = g_width
            u_all_breakable = g_width == 0 or curr_is_breakable
            span_start = idx
        else:
            if (
                prev_is_breakable
                and prev_ch not in no_break_after
                and curr_ch in no_break_before
            ):
                curr_is_breakable = True
            elif (
                prev_ch == curr_ch
                and curr_ch in cjk_pair_chars
                and _is_cjk_pair_start(core, spans, idx - 1)
            ):
                curr_is_breakable = True
            elif (
                curr_ch == "”"
                and prev_nz_ch
                and (prev_nz_ch not in no_break_after or prev_nz_ch == "“")
            ):
                curr_is_breakable = True
            elif (
                curr_ch == "’"
                and prev_nz_ch
                and (prev_nz_ch not in no_break_after or prev_nz_ch == "‘")
                and not _is_ascii_apostrophe_span(
                    core, spans, idx, prev_nz_idx, span_count
                )
            ):
                curr_is_breakable = True
            u_end = g_end
            u_width += g_width
            if g_width > 0 and not curr_is_breakable:
                u_all_breakable = False

        if g_width > 0:
            prev_nz_ch = curr_ch
            prev_nz_idx = idx
        prev_ch = curr_ch
        prev_w = g_width
        prev_is_breakable = curr_is_breakable

    append((u_start, u_end, u_width, u_all_breakable, span_start, span_count))
    return units


def _segment_cjk_units(
    core: str,
    spans: list[CellSpan],
    is_cjk: Callable[[str], bool] = _is_cjk_char,
    open_double: int = 0,
    open_single: int = 0,
) -> tuple[list[tuple[int, int, int, bool, int, int]], int, int]:
    """Merge grapheme spans into atomic CJK/wide-emoji/kinsoku wrap units.

    Returns ``(units, open_double, open_single)`` where each unit is
    ``(start, end, cell_width, is_all_breakable, span_start, span_end)``.
    """
    if not spans:
        return [], open_double, open_single
    if '"' not in core and "'" not in core:
        return (
            _segment_cjk_units_unquoted(core, spans, is_cjk),
            open_double,
            open_single,
        )

    units: list[tuple[int, int, int, bool, int, int]] = []
    append = units.append
    no_break_before = _NO_BREAK_BEFORE
    no_break_after = _NO_BREAK_AFTER
    straight_quotes = _STRAIGHT_QUOTES
    opening_cjk_smart_quotes = _OPENING_CJK_SMART_QUOTES
    cjk_pair_chars = _CJK_PAIR_CHARS
    span_count = len(spans)
    all_wide_breakable = is_cjk is _is_cjk_char
    is_non_hangul = is_cjk is _is_cjk_non_hangul
    is_hangul = _is_hangul_char

    closing_quote_end = -1
    fallback_closing_end = -1
    fallback_non_closing_end = -1
    quote_run_end = -1
    quote_run_ch = ""
    quote_run_len = 0
    quote_run_next_nz = 0
    quote_run_consumed_end = -1
    quote_run_is_opening = False
    open_look_end = -1
    open_look_breakable = False
    rem_dq_pos = -1
    rem_dq_count = 0
    rem_sq_pos = -1
    rem_sq_count = 0
    rem_sq_prev_nz = -1
    prev_nz_ch = ""
    prev_nz_idx = -1

    def _remaining_quotes_after(pos: int, quote_ch: str) -> int:
        nonlocal rem_dq_pos, rem_dq_count
        nonlocal rem_sq_pos, rem_sq_count, rem_sq_prev_nz
        if pos >= span_count:
            return 0
        if quote_ch == '"':
            if rem_dq_pos == -1:
                count = 0
                for scan_idx in range(pos, span_count):
                    s_start, _s_end, s_w = spans[scan_idx]
                    if s_w > 0 and core[s_start] == '"':
                        count += 1
                rem_dq_pos = pos
                rem_dq_count = count
                return count
            for scan_idx in range(rem_dq_pos, pos):
                s_start, _s_end, s_w = spans[scan_idx]
                if s_w > 0 and core[s_start] == '"':
                    rem_dq_count -= 1
            rem_dq_pos = pos
            return rem_dq_count

        if rem_sq_pos == -1:
            prev_nz = pos - 1
            while prev_nz >= 0 and spans[prev_nz][2] == 0:
                prev_nz -= 1
            rem_sq_prev_nz = prev_nz
            scan_prev_nz = prev_nz
            count = 0
            for scan_idx in range(pos, span_count):
                s_start, _s_end, s_w = spans[scan_idx]
                if s_w == 0:
                    continue
                if core[s_start] == "'" and not _is_ascii_apostrophe_span(
                    core, spans, scan_idx, scan_prev_nz, span_count
                ):
                    count += 1
                scan_prev_nz = scan_idx
            rem_sq_pos = pos
            rem_sq_count = count
            return count

        scan_prev_nz = rem_sq_prev_nz
        for scan_idx in range(rem_sq_pos, pos):
            s_start, _s_end, s_w = spans[scan_idx]
            if s_w == 0:
                continue
            if core[s_start] == "'" and not _is_ascii_apostrophe_span(
                core, spans, scan_idx, scan_prev_nz, span_count
            ):
                rem_sq_count -= 1
            scan_prev_nz = scan_idx
        rem_sq_prev_nz = scan_prev_nz
        rem_sq_pos = pos
        return rem_sq_count

    def _ensure_quote_run(start_idx: int, quote_ch: str) -> None:
        nonlocal quote_run_end, quote_run_ch, quote_run_len, quote_run_next_nz
        if start_idx < quote_run_end and quote_ch == quote_run_ch:
            return
        run_len = 0
        look = start_idx
        last_q_end = start_idx
        while look < span_count:
            look_start, _look_end, look_w = spans[look]
            if look_w == 0:
                look += 1
                continue
            if core[look_start] == quote_ch:
                run_len += 1
                look += 1
                last_q_end = look
                continue
            break
        quote_run_end = last_q_end
        quote_run_ch = quote_ch
        quote_run_len = run_len
        quote_run_next_nz = look

    def _is_ascii_apostrophe(quote_ch: str) -> bool:
        if quote_ch != "'" or quote_run_len != 1 or prev_nz_idx < 0:
            return False
        prev_start, prev_end, prev_span_w = spans[prev_nz_idx]
        if not _is_ascii_word_span(core, prev_start, prev_end, prev_span_w):
            return False
        if quote_run_next_nz >= span_count:
            return False
        next_start, next_end, next_w = spans[quote_run_next_nz]
        return _is_ascii_word_span(core, next_start, next_end, next_w)

    def _apply_non_closing_quote(start_idx: int, quote_ch: str) -> bool:
        nonlocal open_double, open_single, quote_run_len
        nonlocal quote_run_consumed_end, quote_run_is_opening
        if start_idx < quote_run_consumed_end and quote_ch == quote_run_ch:
            return quote_run_is_opening
        _ensure_quote_run(start_idx, quote_ch)
        if _is_ascii_apostrophe(quote_ch):
            quote_run_consumed_end = quote_run_end
            quote_run_is_opening = False
            return False
        open_q = open_double if quote_ch == '"' else open_single
        if open_q == 0:
            quote_run_consumed_end = quote_run_end
            if quote_run_len % 2 == 1:
                new_open_q = quote_run_len
                quote_run_is_opening = True
            else:
                new_open_q = 0
                quote_run_is_opening = False
        else:
            matched = open_q if open_q < quote_run_len else quote_run_len
            if matched == quote_run_len:
                quote_run_consumed_end = quote_run_end
            else:
                close_end = start_idx
                remaining = matched
                while remaining > 0:
                    if spans[close_end][2] > 0:
                        remaining -= 1
                    close_end += 1
                quote_run_consumed_end = close_end
                quote_run_len -= matched
            new_open_q = open_q - matched
            quote_run_is_opening = False
        if quote_ch == '"':
            open_double = new_open_q
        else:
            open_single = new_open_q
        return quote_run_is_opening

    u_start, u_end, u_width = spans[0]
    prev_ch = core[u_start]
    prev_w = u_width
    prev_is_breakable = _is_breakable_span(prev_ch, u_width, is_cjk)
    u_all_breakable = prev_w == 0 or prev_is_breakable
    if prev_w > 0 and prev_ch in straight_quotes:
        prev_is_opening_quote = _apply_non_closing_quote(0, prev_ch)
    else:
        prev_is_opening_quote = False
    if prev_w > 0:
        prev_nz_ch = prev_ch
        prev_nz_idx = 0
    span_start = 0

    for idx in range(1, span_count):
        g_start, g_end, g_width = spans[idx]
        curr_ch = core[g_start]
        if g_width >= 2:
            if all_wide_breakable or curr_ch < "\u1100":
                curr_is_breakable = True
            elif is_non_hangul:
                curr_is_breakable = not is_hangul(curr_ch)
            else:
                curr_is_breakable = not is_hangul(curr_ch) or is_cjk(curr_ch)
        elif curr_ch < "\u1100":
            curr_is_breakable = False
        else:
            curr_is_breakable = is_cjk(curr_ch)

        is_closing_quote = False
        if (
            prev_w > 0
            and prev_ch not in no_break_after
            and prev_is_breakable
            and curr_ch in straight_quotes
        ):
            if idx < closing_quote_end:
                is_closing_quote = True
            else:
                _ensure_quote_run(idx, curr_ch)
                open_q = open_double if curr_ch == '"' else open_single
                if open_q > 0:
                    matched = open_q if open_q < quote_run_len else quote_run_len
                    if matched == quote_run_len:
                        close_end = quote_run_end
                    else:
                        close_end = idx
                        remaining = matched
                        while remaining > 0:
                            if spans[close_end][2] > 0:
                                remaining -= 1
                            close_end += 1
                    closing_quote_end = close_end
                    quote_run_consumed_end = close_end
                    quote_run_is_opening = False
                    quote_run_len -= matched
                    if curr_ch == '"':
                        open_double -= matched
                    else:
                        open_single -= matched
                    is_closing_quote = True
                elif idx < fallback_closing_end:
                    if (
                        quote_run_len % 2 == 0
                        or _remaining_quotes_after(quote_run_end, curr_ch) % 2 == 0
                    ):
                        is_closing_quote = True
                        closing_quote_end = quote_run_end
                        quote_run_consumed_end = quote_run_end
                        quote_run_is_opening = False
                elif idx >= fallback_non_closing_end:
                    look = quote_run_next_nz
                    look_is_closing = False
                    while look < span_count:
                        look_start, _look_end, look_w = spans[look]
                        if look_w == 0:
                            look += 1
                            continue
                        look_ch = core[look_start]
                        if look_ch in straight_quotes:
                            look += 1
                            continue
                        if look_ch in no_break_before and not (
                            look_ch == "’"
                            and _is_ascii_apostrophe_span(
                                core,
                                spans,
                                look,
                                idx,
                                span_count,
                                allow_leading=True,
                            )
                        ):
                            look_is_closing = True
                        break
                    else:
                        look_is_closing = True
                    if look_is_closing:
                        fallback_closing_end = look
                        if (
                            quote_run_len % 2 == 0
                            or _remaining_quotes_after(quote_run_end, curr_ch) % 2 == 0
                        ):
                            is_closing_quote = True
                            closing_quote_end = quote_run_end
                            quote_run_consumed_end = quote_run_end
                            quote_run_is_opening = False
                    else:
                        fallback_non_closing_end = look

        should_break = False
        if prev_w > 0 and prev_ch not in no_break_after:
            if (
                (prev_is_breakable or curr_is_breakable)
                and curr_ch not in no_break_before
                and not is_closing_quote
                and not (prev_is_opening_quote and curr_is_breakable)
            ):
                should_break = True
            elif (
                not prev_is_breakable
                and not curr_is_breakable
                and not prev_is_opening_quote
                and (
                    curr_ch in no_break_after
                    or (
                        curr_ch in straight_quotes
                        and idx >= quote_run_consumed_end
                        and not _is_ascii_word_span(core, *spans[idx - 1])
                        and (open_double if curr_ch == '"' else open_single) == 0
                    )
                )
            ):
                if curr_ch in opening_cjk_smart_quotes:
                    should_break = True
                    can_open_break = False
                elif curr_ch in straight_quotes:
                    _ensure_quote_run(idx, curr_ch)
                    can_open_break = quote_run_len % 2 == 1
                else:
                    can_open_break = True
                if can_open_break:
                    if idx < open_look_end:
                        should_break = open_look_breakable
                    else:
                        look = idx + 1
                        open_look_breakable = False
                        while look < span_count:
                            look_start, _look_end, look_w = spans[look]
                            if look_w == 0:
                                look += 1
                                continue
                            look_ch = core[look_start]
                            if (
                                _is_breakable_span(look_ch, look_w, is_cjk)
                                or look_ch in opening_cjk_smart_quotes
                            ):
                                open_look_breakable = True
                                break
                            if look_ch in no_break_after or look_ch in straight_quotes:
                                look += 1
                                continue
                            break
                        open_look_end = look
                        should_break = open_look_breakable

        if should_break:
            append((u_start, u_end, u_width, u_all_breakable, span_start, idx))
            u_start = g_start
            u_end = g_end
            u_width = g_width
            u_all_breakable = g_width == 0 or curr_is_breakable
            if g_width > 0 and curr_ch in straight_quotes:
                prev_is_opening_quote = _apply_non_closing_quote(idx, curr_ch)
            else:
                prev_is_opening_quote = False
            span_start = idx
        else:
            if (
                prev_is_breakable
                and prev_ch not in no_break_after
                and (curr_ch in no_break_before or is_closing_quote)
            ):
                curr_is_breakable = True
            elif (
                prev_ch == curr_ch
                and curr_ch in cjk_pair_chars
                and _is_cjk_pair_start(core, spans, idx - 1)
            ):
                curr_is_breakable = True
            elif (
                curr_ch == "”"
                and prev_nz_ch
                and not prev_is_opening_quote
                and (prev_nz_ch not in no_break_after or prev_nz_ch == "“")
            ):
                curr_is_breakable = True
            elif (
                curr_ch == "’"
                and prev_nz_ch
                and not prev_is_opening_quote
                and (prev_nz_ch not in no_break_after or prev_nz_ch == "‘")
                and not _is_ascii_apostrophe_span(
                    core, spans, idx, prev_nz_idx, span_count
                )
            ):
                curr_is_breakable = True
            u_end = g_end
            u_width += g_width
            if g_width > 0 and not curr_is_breakable:
                u_all_breakable = False
            if g_width > 0:
                if curr_ch in straight_quotes:
                    if is_closing_quote:
                        prev_is_opening_quote = False
                    else:
                        prev_is_opening_quote = _apply_non_closing_quote(idx, curr_ch)
                else:
                    prev_is_opening_quote = False

        prev_ch = curr_ch
        prev_w = g_width
        prev_is_breakable = curr_is_breakable
        if g_width > 0:
            prev_nz_ch = curr_ch
            prev_nz_idx = idx

    append((u_start, u_end, u_width, u_all_breakable, span_start, span_count))
    return units, open_double, open_single


def _relaxed_cjk_pieces(
    core: str,
    spans: list[CellSpan],
    span_start: int,
    span_end: int,
    width: int,
    is_cjk: Callable[[str], bool] = _is_cjk_char,
) -> list[tuple[int, int]] | None:
    """Split an oversized unit on CJK/wide-emoji boundaries without kinsoku restrictions.

    Returns ``(start_offset, cell_width)`` pieces if every piece fits within
    ``width``, or ``None`` if any piece still exceeds ``width``.
    """
    no_break_before = _NO_BREAK_BEFORE
    no_break_after = _NO_BREAK_AFTER
    relaxable_punct = _RELAXABLE_CJK_PUNCT
    cjk_pair_chars = _CJK_PAIR_CHARS
    pieces: list[tuple[int, int]] = []

    idx = span_start
    p_start, _p_end, p_width = spans[idx]
    first_ch = core[p_start]
    prev_ch = first_ch
    if (
        first_ch in cjk_pair_chars
        and idx + 1 < span_end
        and _is_cjk_pair_start(core, spans, idx)
    ):
        p_width = 2
        prev_w = 2
        prev_nz_idx = idx
        prev_is_breakable = True
        idx += 2
    else:
        prev_w = p_width
        prev_nz_idx = idx if p_width > 0 else -1
        prev_is_breakable = _is_breakable_span(first_ch, p_width, is_cjk) or (
            p_width > 0
            and first_ch in relaxable_punct
            and not (
                first_ch == "’"
                and _is_ascii_apostrophe_span(
                    core, spans, idx, -1, span_end, allow_leading=True
                )
            )
        )
        idx += 1

    while idx < span_end:
        g_start, _g_end, g_width = spans[idx]
        curr_ch = core[g_start]
        if (
            curr_ch in cjk_pair_chars
            and idx + 1 < span_end
            and _is_cjk_pair_start(core, spans, idx)
        ):
            g_width = 2
            curr_is_breakable = True
            step = 2
        else:
            curr_is_breakable = _is_breakable_span(curr_ch, g_width, is_cjk) or (
                g_width > 0
                and curr_ch in relaxable_punct
                and not (
                    curr_ch == "’"
                    and _is_ascii_apostrophe_span(
                        core, spans, idx, prev_nz_idx, span_end, allow_leading=True
                    )
                )
            )
            step = 1

        if prev_w > 0 and (prev_is_breakable or curr_is_breakable):
            if p_width > width:
                return None
            pieces.append((p_start, p_width))
            p_start = g_start
            p_width = g_width
            if (
                prev_is_breakable
                and prev_ch not in no_break_after
                and curr_ch in no_break_before
            ):
                curr_is_breakable = True
        else:
            p_width += g_width
        if g_width > 0:
            prev_nz_idx = idx
        prev_ch = curr_ch
        prev_w = g_width
        prev_is_breakable = curr_is_breakable
        idx += step

    if p_width > width:
        return None
    pieces.append((p_start, p_width))
    return pieces


def _is_opening_piece(
    core: str,
    start: int,
    end: int,
    unicode_version: str = "auto",
) -> bool:
    """Return True if a relaxed piece consists only of opening punctuation."""
    no_break_after = _NO_BREAK_AFTER
    if core[start] not in no_break_after:
        return False
    for idx in range(start + 1, end):
        character = core[idx]
        if character not in no_break_after and cell_len(character, unicode_version) > 0:
            return False
    return True


def _should_flush_before_relaxed(
    core: str,
    u_end: int,
    relaxed: list[tuple[int, int]],
    cell_offset: int,
    width: int,
    unicode_version: str = "auto",
) -> bool:
    """Return True if flushing before a relaxed unit is needed or keeps opening brackets attached."""
    piece_count = len(relaxed)
    open_count = 0
    opening_width = 0
    while open_count < piece_count:
        p_start, p_width = relaxed[open_count]
        p_end = relaxed[open_count + 1][0] if open_count + 1 < piece_count else u_end
        if _is_opening_piece(core, p_start, p_end, unicode_version):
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


def _chop_keeping_cjk_pairs(text: str, width: int, unicode_version: str) -> list[str]:
    """Fold ``text`` to ``width`` cells without tearing exact 2-char ``——``/``……`` pairs."""
    if width < 2 or ("——" not in text and "……" not in text):
        return chop_cells(text, width, unicode_version)
    spans, _ = split_graphemes(text, unicode_version)
    lines: list[str] = []
    line_size = 0
    line_offset = 0
    span_count = len(spans)
    cjk_pair_chars = _CJK_PAIR_CHARS
    idx = 0
    while idx < span_count:
        start, _end, cell_size = spans[idx]
        if text[start] in cjk_pair_chars and _is_cjk_pair_start(text, spans, idx):
            cell_size = 2
            idx += 2
        else:
            idx += 1
        if line_size and line_size + cell_size > width:
            lines.append(text[line_offset:start])
            line_offset = start
            line_size = 0
        line_size += cell_size
    if line_size:
        lines.append(text[line_offset:])
    return lines


def _pack_cjk_word(
    stripped_word: str,
    core: str,
    trailing_width: int,
    start: int,
    width: int,
    fold: bool,
    cell_offset: int,
    break_positions: list[int],
    is_cjk: Callable[[str], bool] = _is_cjk_char,
    open_double: int = 0,
    open_single: int = 0,
    unicode_version: str = "auto",
) -> tuple[int, int, int]:
    """Pack a CJK/mixed word into lines, returning ``(cell_offset, open_double, open_single)``."""
    _cell_len = cell_len
    append = break_positions.append

    def emit_break(offset: int) -> None:
        if offset > 0 and (not break_positions or break_positions[-1] < offset):
            append(offset)

    has_content = cell_offset > 0
    leading_len = len(stripped_word) - len(core)
    if (
        not leading_len
        and width >= 2
        and (
            (is_cjk is _is_cjk_char and _DOUBLE_CELL_RE.fullmatch(core) is not None)
            or (
                is_cjk is _is_cjk_non_hangul
                and _DOUBLE_CELL_NON_HANGUL_RE.fullmatch(core) is not None
            )
        )
    ):
        no_break_before = _NO_BREAK_BEFORE
        no_break_after = _NO_BREAK_AFTER
        chars_per_line = width >> 1
        u_start = 0
        prev_ch = core[0]
        core_len = len(core)
        for idx in range(1, core_len):
            curr_ch = core[idx]
            if prev_ch not in no_break_after and curr_ch not in no_break_before:
                u_width = (idx - u_start) * 2
                if cell_offset + u_width <= width:
                    cell_offset += u_width
                elif u_width <= width:
                    emit_break(start + u_start)
                    cell_offset = u_width
                else:
                    if cell_offset > 0:
                        emit_break(start + u_start)
                    for pos in range(u_start + chars_per_line, idx, chars_per_line):
                        emit_break(start + pos)
                    cell_offset = (
                        (idx - u_start) % chars_per_line or chars_per_line
                    ) * 2
                u_start = idx
            prev_ch = curr_ch
        u_width = (core_len - u_start) * 2
        if cell_offset + u_width <= width:
            cell_offset += u_width
        elif u_width <= width:
            emit_break(start + u_start)
            cell_offset = u_width
        else:
            if cell_offset > 0:
                emit_break(start + u_start)
            for pos in range(u_start + chars_per_line, core_len, chars_per_line):
                emit_break(start + pos)
            cell_offset = ((core_len - u_start) % chars_per_line or chars_per_line) * 2
        return cell_offset + trailing_width, open_double, open_single

    ws_offset = start
    if leading_len:
        leading_ws = stripped_word[:leading_len]
        leading_ws_width = (
            leading_len
            if leading_ws.isascii() and leading_ws.isprintable()
            else _cell_len(leading_ws, unicode_version)
        )
        if leading_ws_width <= width:
            cell_offset += leading_ws_width
        elif fold:
            for last, chunk in loop_last(
                chop_cells(leading_ws, width, unicode_version)
            ):
                if last:
                    cell_offset = _cell_len(chunk, unicode_version)
                else:
                    ws_offset += len(chunk)
                    emit_break(ws_offset)
        else:
            cell_offset += leading_ws_width

    base_offset = start + leading_len
    spans, _ = split_graphemes(core, unicode_version)
    units, open_double, open_single = _segment_cjk_units(
        core,
        spans,
        is_cjk=is_cjk,
        open_double=open_double,
        open_single=open_single,
    )

    for u_start, u_end, u_width, is_all_breakable, span_start, span_end in units:
        abs_start = base_offset + u_start
        if cell_offset + u_width <= width:
            cell_offset += u_width
        elif not has_content and cell_offset > 0:
            if fold or is_all_breakable:
                chunk_offset = ws_offset
                for last, chunk in loop_last(
                    _chop_keeping_cjk_pairs(
                        stripped_word[ws_offset - start : leading_len + u_end],
                        width,
                        unicode_version,
                    )
                ):
                    if last:
                        cell_offset = _cell_len(chunk, unicode_version)
                    else:
                        chunk_offset += len(chunk)
                        emit_break(chunk_offset)
            else:
                relaxed = _relaxed_cjk_pieces(
                    core, spans, span_start, span_end, width, is_cjk=is_cjk
                )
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
                    _chop_keeping_cjk_pairs(core[u_start:u_end], width, unicode_version)
                ):
                    if last:
                        cell_offset = _cell_len(chunk, unicode_version)
                    else:
                        chunk_offset += len(chunk)
                        emit_break(chunk_offset)
            else:
                relaxed = _relaxed_cjk_pieces(
                    core, spans, span_start, span_end, width, is_cjk=is_cjk
                )
                if relaxed is not None:
                    if cell_offset > 0 and _should_flush_before_relaxed(
                        core, u_end, relaxed, cell_offset, width, unicode_version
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

    return cell_offset + trailing_width, open_double, open_single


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


def divide_line(
    text: str, width: int, fold: bool = True, unicode_version: str = "auto"
) -> list[int]:
    """Given a string of text, and a width (measured in cells), return a list
    of cell offsets which the string should be split at in order for it to fit
    within the given width.

    Args:
        text: The text to examine.
        width: The available cell width.
        fold: If True, words longer than `width` will be folded onto a new line.
        unicode_version: Unicode version, `"auto"` to auto detect, `"latest"` for the latest unicode version.

    Returns:
        A list of indices to break the line at.
    """
    if width <= 0:
        return []
    if text.isascii() and text.isprintable():
        text_len = len(text)
        if text_len <= width:
            return []
        if " " not in text:
            return list(range(width, text_len, width)) if fold else []
        ascii_breaks: list[int] = []
        ascii_append = ascii_breaks.append
        ascii_extend = ascii_breaks.extend
        cell_offset = 0
        pos = 0
        if text[0] != " " and "  " not in text:
            trimmed = text[:-1] if text[-1] == " " else text
            for word_len in map(len, trimmed.split(" ")):
                if width - cell_offset >= word_len:
                    cell_offset += word_len + 1
                elif word_len > width:
                    if fold:
                        ascii_extend(
                            range(pos if pos else width, pos + word_len, width)
                        )
                        cell_offset = (word_len % width or width) + 1
                    else:
                        if pos:
                            ascii_append(pos)
                        cell_offset = word_len + 1
                elif cell_offset and pos:
                    ascii_append(pos)
                    cell_offset = word_len + 1
                pos += word_len + 1
            return ascii_breaks
        parts = text.split(" ")
        part_count = len(parts)
        idx = 0
        while idx < part_count and not parts[idx]:
            idx += 1
        if idx == part_count:
            return []
        word_len = idx + len(parts[idx])
        while True:
            next_idx = idx + 1
            while next_idx < part_count and not parts[next_idx]:
                next_idx += 1
            trail = next_idx - idx if next_idx < part_count else 0
            if width - cell_offset >= word_len:
                cell_offset += word_len + trail
            elif word_len > width:
                if fold:
                    ascii_extend(range(pos if pos else width, pos + word_len, width))
                    cell_offset = (word_len % width or width) + trail
                else:
                    if pos:
                        ascii_append(pos)
                    cell_offset = word_len + trail
            elif cell_offset and pos:
                ascii_append(pos)
                cell_offset = word_len + trail
            if next_idx == part_count:
                break
            pos += word_len + trail
            idx = next_idx
            word_len = len(parts[idx])
        return ascii_breaks
    break_positions: list[int] = []  # offsets to insert the breaks at
    append = break_positions.append
    cell_offset = 0
    _cell_len = cell_len
    resolved_version: str | None = (
        unicode_version if unicode_version in _UNICODE_VERSION_SET else None
    )
    quote_scan_pos = 0
    open_double = 0
    open_single = 0

    for word_match in re_word.finditer(text):
        start = word_match.start()
        word = word_match.group(0)
        stripped_word = word.rstrip()
        word_is_ascii = word.isascii()
        if word_is_ascii and word.isprintable():
            word_length = len(stripped_word)
            trailing_width = len(word) - word_length
            version = unicode_version
        else:
            if resolved_version is None:
                resolved_version = _resolve_version(unicode_version)
            version = resolved_version
            word_length = (
                len(stripped_word)
                if stripped_word.isascii() and stripped_word.isprintable()
                else _cell_len(stripped_word, version)
            )
            trailing_len = len(word) - len(stripped_word)
            if not trailing_len:
                trailing_width = 0
            elif trailing_len == 1 and word[-1] == " ":
                trailing_width = 1
            else:
                trailing = word[len(stripped_word) :]
                trailing_width = (
                    trailing_len
                    if trailing.isascii() and trailing.isprintable()
                    else _cell_len(trailing, version)
                )
        word_full_length = word_length + trailing_width
        remaining_space = width - cell_offset
        word_fits_remaining_space = remaining_space >= word_length

        if word_fits_remaining_space:
            # Simplest case - the word fits within the remaining width for this line.
            cell_offset += word_full_length
        else:
            # Not enough space remaining for this word on the current line.
            if word_length > width:
                # The word doesn't fit on any line, so we can't simply
                # place it on the next line...
                if width >= 2 and not word_is_ascii:
                    core = stripped_word.lstrip()
                    if not core.isascii() and _CJK_CHAR_RE.search(core) is not None:
                        if quote_scan_pos < start:
                            open_double, open_single = _scan_quote_state(
                                text,
                                quote_scan_pos,
                                start,
                                open_double,
                                open_single,
                                version,
                            )
                        cell_offset, open_double, open_single = _pack_cjk_word(
                            stripped_word,
                            core,
                            trailing_width,
                            start,
                            width,
                            fold,
                            cell_offset,
                            break_positions,
                            open_double=open_double,
                            open_single=open_single,
                            unicode_version=version,
                        )
                        quote_scan_pos = word_match.end()
                        continue
                if fold:
                    # Fold the word across multiple lines.
                    folded_word = chop_cells(stripped_word, width, version)
                    for last, line in loop_last(folded_word):
                        if start:
                            append(start)
                        if last:
                            cell_offset = (
                                len(line)
                                if word_is_ascii and word.isprintable()
                                else _cell_len(line, version)
                            ) + trailing_width
                        else:
                            start += len(line)
                else:
                    # Folding isn't allowed, so crop the word.
                    if start:
                        append(start)
                    cell_offset = word_full_length
            elif cell_offset and start:
                # The word doesn't fit within the remaining space on the current
                # line, but it *can* fit on to the next (empty) line.
                if width >= 2 and remaining_space >= 4 and not word_is_ascii:
                    core = stripped_word.lstrip()
                    if (
                        not core.isascii()
                        and _CJK_NON_HANGUL_RE.search(core) is not None
                    ):
                        if quote_scan_pos < start:
                            open_double, open_single = _scan_quote_state(
                                text,
                                quote_scan_pos,
                                start,
                                open_double,
                                open_single,
                                version,
                            )
                        cell_offset, open_double, open_single = _pack_cjk_word(
                            stripped_word,
                            core,
                            trailing_width,
                            start,
                            width,
                            fold,
                            cell_offset,
                            break_positions,
                            is_cjk=_is_cjk_non_hangul,
                            open_double=open_double,
                            open_single=open_single,
                            unicode_version=version,
                        )
                        quote_scan_pos = word_match.end()
                        continue
                append(start)
                cell_offset = word_full_length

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
