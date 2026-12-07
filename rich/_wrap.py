from __future__ import annotations

import re
from typing import Callable, Iterable

from ._loop import loop_last
from ._unicode_data import VERSION_SET as _UNICODE_VERSION_SET
from ._unicode_data import _resolve_version
from .cells import _DOUBLE_CELL_RE, CellSpan, cell_len, chop_cells, split_graphemes

re_word = re.compile(r"\s*\S+\s*")

_NO_BREAK_BEFORE = frozenset(
    "，。．、；：！？）】》」』〕〗〉｝］”’…—～·‧・ー〜％.,!?;:)]}"
)
_NO_BREAK_AFTER = frozenset("（【《「『〔〖〈｛［“‘￥＄([{")
_STRAIGHT_QUOTES = frozenset("\"'")
_OPENING_CJK_SMART_QUOTES = frozenset("“‘")
_CLOSING_CJK_SMART_QUOTES = frozenset("”’")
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
    s1, e1, w1 = spans[idx + 1]
    if w0 != 1 or e0 - s0 != 1 or w1 != 1 or e1 - s1 != 1:
        return False
    ch = core[s0]
    if ch not in _CJK_PAIR_CHARS or core[s1] != ch:
        return False
    if idx > 0 and spans[idx - 1][2] > 0 and core[spans[idx - 1][0]] == ch:
        return False
    return not (
        idx + 2 < span_count and spans[idx + 2][2] > 0 and core[spans[idx + 2][0]] == ch
    )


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


def _is_visible_or_space(character: str, unicode_version: str) -> bool:
    """Return True if ``character`` is a visible (non-zero-width) or whitespace char."""
    if character.isascii():
        return (character >= " " and character != "\x7f") or character.isspace()
    return cell_len(character, unicode_version) > 0 or character.isspace()


def _has_non_word_span_modifier_after(
    text: str, char_idx: int, limit: int, unicode_version: str
) -> bool:
    """Return True if ``text[char_idx]`` is followed by a keycap/emoji modifier in its grapheme."""
    non_word_modifiers = _NON_WORD_SPAN_MODIFIERS
    pos = char_idx + 1
    while pos < limit:
        ch = text[pos]
        if ch in non_word_modifiers:
            return True
        if _is_visible_or_space(ch, unicode_version):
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

    non_word_modifiers = _NON_WORD_SPAN_MODIFIERS
    open_q_map = {'"': open_double, "'": open_single}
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
            if _is_visible_or_space(look_ch, unicode_version):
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
                if candidate in non_word_modifiers:
                    break
                if _is_visible_or_space(candidate, unicode_version):
                    is_apostrophe = (
                        candidate.isascii()
                        and candidate.isalnum()
                        and not (prev_idx > 0 and text[prev_idx - 1] == "\u200d")
                    )
                    break
                prev_idx -= 1

        if not is_apostrophe:
            open_q = open_q_map[quote_ch]
            matched = open_q if open_q < run_len else run_len
            new_open_q = open_q - matched
            leftover = run_len - matched
            open_q_map[quote_ch] = (
                leftover if new_open_q == 0 and leftover % 2 == 1 else new_open_q
            )

        if quote_ch == '"':
            next_dq = text.find('"', look, scan_end)
        else:
            next_sq = text.find("'", look, scan_end)

    return open_q_map['"'], open_q_map["'"]


class _QuoteState:
    """Per-word straight-quote state tracker for ``_segment_cjk_units``."""

    def __init__(
        self, core: str, spans: list[CellSpan], open_double: int, open_single: int
    ) -> None:
        self.core = core
        self.spans = spans
        self.open_q = {'"': open_double, "'": open_single}
        self.closing_quote_end = self.fallback_closing_end = -1
        self.fallback_non_closing_end = self.run_end = self.run_consumed_end = -1
        self.run_len = self.run_next_nz = 0
        self.run_ch = ""
        self.run_is_opening = False
        self.quote_prefixes: dict[str, list[int]] | None = None

    def ensure_run(self, start_idx: int, quote_ch: str) -> None:
        if start_idx < self.run_end and quote_ch == self.run_ch:
            return
        run_len = 0
        look = last_q_end = start_idx
        spans, core = self.spans, self.core
        span_count = len(spans)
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
        self.run_end = last_q_end
        self.run_ch = quote_ch
        self.run_len = run_len
        self.run_next_nz = look

    def _consume_open(self, start_idx: int, quote_ch: str, open_q: int) -> int:
        matched = open_q if open_q < self.run_len else self.run_len
        if matched == self.run_len:
            close_end = self.run_end
        else:
            close_end = start_idx
            rem = matched
            while rem > 0:
                if self.spans[close_end][2] > 0:
                    rem -= 1
                close_end += 1
        self.run_consumed_end = close_end
        self.run_len -= matched
        self.run_is_opening = False
        self.open_q[quote_ch] -= matched
        return close_end

    def apply_non_closing(
        self, start_idx: int, quote_ch: str, prev_nz_idx: int
    ) -> bool:
        if start_idx < self.run_consumed_end and quote_ch == self.run_ch:
            return self.run_is_opening
        self.ensure_run(start_idx, quote_ch)
        if (
            quote_ch == "'"
            and self.run_len == 1
            and _is_ascii_apostrophe_span(
                self.core, self.spans, start_idx, prev_nz_idx, len(self.spans)
            )
        ):
            self.run_consumed_end = self.run_end
            self.run_is_opening = False
            return False
        open_q = self.open_q[quote_ch]
        if open_q > 0:
            self._consume_open(start_idx, quote_ch, open_q)
            return False
        self.run_consumed_end = self.run_end
        if self.run_len % 2 == 1:
            self.open_q[quote_ch] = self.run_len
            self.run_is_opening = True
        else:
            self.run_is_opening = False
        return self.run_is_opening

    def _remaining_even(self, quote_ch: str) -> bool:
        if self.run_len % 2 == 0 or self.run_end >= len(self.spans):
            return True
        if self.quote_prefixes is None:
            self.quote_prefixes = {}
        prefix = self.quote_prefixes.get(quote_ch)
        if prefix is None:
            spans, core = self.spans, self.core
            span_count = len(spans)
            prefix = [0] * (span_count + 1)
            count = 0
            prev_nz = -1
            for i, (s_start, _s_end, s_w) in enumerate(spans):
                if s_w > 0:
                    if core[s_start] == quote_ch and (
                        quote_ch == '"'
                        or not _is_ascii_apostrophe_span(
                            core, spans, i, prev_nz, span_count
                        )
                    ):
                        count += 1
                    prev_nz = i
                prefix[i + 1] = count
            self.quote_prefixes[quote_ch] = prefix
        return (prefix[-1] - prefix[self.run_end]) % 2 == 0

    def is_closing(self, idx: int, curr_ch: str) -> bool:
        if idx < self.closing_quote_end:
            return True
        self.ensure_run(idx, curr_ch)
        open_q = self.open_q[curr_ch]
        if open_q > 0:
            self.closing_quote_end = self._consume_open(idx, curr_ch, open_q)
            return True
        if idx >= self.fallback_closing_end and idx >= self.fallback_non_closing_end:
            look = self.run_next_nz
            look_is_closing = False
            spans, core = self.spans, self.core
            span_count = len(spans)
            while look < span_count:
                look_start, _look_end, look_w = spans[look]
                if look_w == 0:
                    look += 1
                    continue
                look_ch = core[look_start]
                if look_ch in _STRAIGHT_QUOTES:
                    look += 1
                    continue
                if look_ch in _NO_BREAK_BEFORE and not (
                    look_ch == "’"
                    and _is_ascii_apostrophe_span(
                        core, spans, look, idx, span_count, allow_leading=True
                    )
                ):
                    look_is_closing = True
                break
            else:
                look_is_closing = True
            if look_is_closing:
                self.fallback_closing_end = look
            else:
                self.fallback_non_closing_end = look
        if idx < self.fallback_closing_end and self._remaining_even(curr_ch):
            self.closing_quote_end = self.run_consumed_end = self.run_end
            self.run_is_opening = False
            return True
        return False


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

    units: list[tuple[int, int, int, bool, int, int]] = []
    append = units.append
    no_break_before = _NO_BREAK_BEFORE
    no_break_after = _NO_BREAK_AFTER
    straight_quotes = _STRAIGHT_QUOTES
    opening_cjk_smart_quotes = _OPENING_CJK_SMART_QUOTES
    closing_cjk_smart_quotes = _CLOSING_CJK_SMART_QUOTES
    cjk_pair_chars = _CJK_PAIR_CHARS
    span_count = len(spans)
    all_wide_breakable = is_cjk is _is_cjk_char
    is_non_hangul = is_cjk is _is_cjk_non_hangul
    is_hangul = _is_hangul_char
    qs: _QuoteState | None = (
        _QuoteState(core, spans, open_double, open_single)
        if '"' in core or "'" in core
        else None
    )

    open_look_end = -1
    open_look_breakable = False
    prev_nz_ch = ""
    prev_nz_idx = -1

    u_start, u_end, u_width = spans[0]
    prev_ch = core[u_start]
    prev_w = u_width
    prev_is_breakable = _is_breakable_span(prev_ch, u_width, is_cjk)
    u_all_breakable = prev_w == 0 or prev_is_breakable
    prev_is_opening_quote = (
        qs.apply_non_closing(0, prev_ch, -1)
        if qs is not None and prev_w > 0 and prev_ch in straight_quotes
        else False
    )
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

        is_closing_quote = (
            qs.is_closing(idx, curr_ch)
            if qs is not None
            and prev_w > 0
            and prev_ch not in no_break_after
            and prev_is_breakable
            and curr_ch in straight_quotes
            else False
        )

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
                        qs is not None
                        and curr_ch in straight_quotes
                        and idx >= qs.run_consumed_end
                        and not _is_ascii_word_span(core, *spans[idx - 1])
                        and qs.open_q[curr_ch] == 0
                    )
                )
            ):
                if curr_ch in opening_cjk_smart_quotes:
                    should_break = True
                    can_open_break = False
                elif qs is not None and curr_ch in straight_quotes:
                    qs.ensure_run(idx, curr_ch)
                    can_open_break = qs.run_len % 2 == 1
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
                            if look_ch in no_break_after or (
                                qs is not None and look_ch in straight_quotes
                            ):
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
                curr_ch in closing_cjk_smart_quotes
                and prev_nz_ch
                and not prev_is_opening_quote
                and (
                    prev_nz_ch not in no_break_after
                    or prev_nz_ch == ("“" if curr_ch == "”" else "‘")
                )
                and (
                    curr_ch == "”"
                    or not _is_ascii_apostrophe_span(
                        core, spans, idx, prev_nz_idx, span_count
                    )
                )
            ):
                curr_is_breakable = True
            u_end = g_end
            u_width += g_width
            if g_width > 0 and not curr_is_breakable:
                u_all_breakable = False

        if qs is not None:
            if g_width > 0 and curr_ch in straight_quotes and not is_closing_quote:
                prev_is_opening_quote = qs.apply_non_closing(idx, curr_ch, prev_nz_idx)
            elif should_break or g_width > 0:
                prev_is_opening_quote = False

        prev_ch = curr_ch
        prev_w = g_width
        prev_is_breakable = curr_is_breakable
        if g_width > 0:
            prev_nz_ch = curr_ch
            prev_nz_idx = idx

    append((u_start, u_end, u_width, u_all_breakable, span_start, span_count))
    if qs is not None:
        return units, qs.open_q['"'], qs.open_q["'"]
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
    p_start = spans[idx][0]
    p_width = 0
    prev_ch = ""
    prev_w = 0
    prev_nz_idx = -1
    prev_is_breakable = False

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


def _should_flush_before_relaxed(
    core: str,
    u_end: int,
    relaxed: list[tuple[int, int]],
    cell_offset: int,
    width: int,
    unicode_version: str = "auto",
) -> bool:
    """Return True if flushing before a relaxed unit is needed or keeps opening brackets attached."""
    no_break_after = _NO_BREAK_AFTER
    piece_count = len(relaxed)
    open_count = 0
    opening_width = 0
    while open_count < piece_count:
        p_start, p_width = relaxed[open_count]
        p_end = relaxed[open_count + 1][0] if open_count + 1 < piece_count else u_end
        if core[p_start] not in no_break_after or any(
            core[i] not in no_break_after and cell_len(core[i], unicode_version) > 0
            for i in range(p_start + 1, p_end)
        ):
            break
        opening_width += p_width
        open_count += 1
    if open_count == piece_count:
        open_count -= 1
        opening_width -= relaxed[open_count][1]
    if open_count == 0:
        return True
    return cell_offset + opening_width > width or (
        opening_width + relaxed[open_count][1] <= width
    )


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


def _emit_break(breaks: list[int], offset: int) -> None:
    if offset > 0 and (not breaks or breaks[-1] < offset):
        breaks.append(offset)


def _emit_chunks(
    chunks: list[str], offset: int, ver: str, breaks: list[int]
) -> tuple[int, int]:
    for last, chunk in loop_last(chunks):
        if last:
            return cell_len(chunk, ver), offset
        offset += len(chunk)
        _emit_break(breaks, offset)
    return 0, offset


def _pack_relaxed(
    relaxed: list[tuple[int, int]],
    offset: int,
    width: int,
    base: int,
    breaks: list[int],
) -> int:
    for p_start, p_width in relaxed:
        if offset + p_width <= width:
            offset += p_width
        else:
            _emit_break(breaks, base + p_start)
            offset = p_width
    return offset


def _place_pure_cjk_overflow(
    start: int, u_start: int, idx: int, width: int, cell_offset: int, breaks: list[int]
) -> int:
    u_width = (idx - u_start) * 2
    if u_width <= width:
        _emit_break(breaks, start + u_start)
        return u_width
    if cell_offset > 0:
        _emit_break(breaks, start + u_start)
    step = width >> 1
    for pos in range(u_start + step, idx, step):
        _emit_break(breaks, start + pos)
    return ((idx - u_start) % step or step) * 2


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
        u_start = 0
        prev_ch = core[0]
        core_len = len(core)
        for idx in range(1, core_len):
            curr_ch = core[idx]
            if prev_ch not in no_break_after and curr_ch not in no_break_before:
                u_width = (idx - u_start) * 2
                if cell_offset + u_width <= width:
                    cell_offset += u_width
                else:
                    cell_offset = _place_pure_cjk_overflow(
                        start, u_start, idx, width, cell_offset, break_positions
                    )
                u_start = idx
            prev_ch = curr_ch
        u_width = (core_len - u_start) * 2
        if cell_offset + u_width <= width:
            cell_offset += u_width
        else:
            cell_offset = _place_pure_cjk_overflow(
                start, u_start, core_len, width, cell_offset, break_positions
            )
        return cell_offset + trailing_width, open_double, open_single

    ws_offset = start
    if leading_len:
        leading_ws = stripped_word[:leading_len]
        leading_ws_width = (
            leading_len
            if leading_ws.isascii() and leading_ws.isprintable()
            else cell_len(leading_ws, unicode_version)
        )
        if leading_ws_width > width and fold:
            cell_offset, ws_offset = _emit_chunks(
                chop_cells(leading_ws, width, unicode_version),
                ws_offset,
                unicode_version,
                break_positions,
            )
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
        leading_ws_only = not has_content and cell_offset > 0
        if cell_offset + u_width <= width:
            cell_offset += u_width
        elif not leading_ws_only and u_width <= width:
            _emit_break(break_positions, abs_start)
            cell_offset = u_width
        elif fold or is_all_breakable:
            if leading_ws_only:
                chunk_text = stripped_word[ws_offset - start : leading_len + u_end]
                chunk_start = ws_offset
            else:
                if cell_offset > 0:
                    _emit_break(break_positions, abs_start)
                chunk_text = core[u_start:u_end]
                chunk_start = abs_start
            cell_offset, _ = _emit_chunks(
                _chop_keeping_cjk_pairs(chunk_text, width, unicode_version),
                chunk_start,
                unicode_version,
                break_positions,
            )
        else:
            relaxed = _relaxed_cjk_pieces(
                core, spans, span_start, span_end, width, is_cjk=is_cjk
            )
            if leading_ws_only:
                if relaxed is not None and cell_offset + relaxed[0][1] <= width:
                    cell_offset = _pack_relaxed(
                        relaxed, cell_offset, width, base_offset, break_positions
                    )
                else:
                    cell_offset += u_width
            elif relaxed is not None:
                if cell_offset > 0 and _should_flush_before_relaxed(
                    core, u_end, relaxed, cell_offset, width, unicode_version
                ):
                    _emit_break(break_positions, abs_start)
                    cell_offset = 0
                cell_offset = _pack_relaxed(
                    relaxed, cell_offset, width, base_offset, break_positions
                )
            else:
                if cell_offset > 0:
                    _emit_break(break_positions, abs_start)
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
        leading = 0
        for part_len in map(len, text.split(" ")):
            if not part_len:
                if pos:
                    cell_offset += 1
                    pos += 1
                else:
                    leading += 1
                continue
            if leading:
                part_len += leading
                leading = 0
            if width - cell_offset >= part_len:
                cell_offset += part_len + 1
            elif part_len > width:
                if fold:
                    ascii_extend(range(pos if pos else width, pos + part_len, width))
                    cell_offset = (part_len % width or width) + 1
                else:
                    if pos:
                        ascii_append(pos)
                    cell_offset = part_len + 1
            else:
                ascii_append(pos)
                cell_offset = part_len + 1
            pos += part_len + 1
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
            oversized = word_length > width
            if (
                width >= 2
                and not word_is_ascii
                and (oversized or (cell_offset and start and remaining_space >= 4))
            ):
                core = stripped_word.lstrip()
                cjk_re = _CJK_CHAR_RE if oversized else _CJK_NON_HANGUL_RE
                if not core.isascii() and cjk_re.search(core) is not None:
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
                        is_cjk=_is_cjk_char if oversized else _is_cjk_non_hangul,
                        open_double=open_double,
                        open_single=open_single,
                        unicode_version=version,
                    )
                    quote_scan_pos = word_match.end()
                    continue
            if oversized and fold:
                # Fold the word across multiple lines.
                folded_word = _chop_keeping_cjk_pairs(stripped_word, width, version)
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
            elif oversized or (cell_offset and start):
                if start:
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
