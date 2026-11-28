"""Regression tests for grapheme-safe Segment.split_cells and Segment.divide."""

from __future__ import annotations

from typing import Sequence

import pytest

from rich._unicode_data import load as load_cell_table
from rich.cells import (
    cached_cell_len,
    cell_len,
    get_character_cell_size,
    set_cell_size,
    split_graphemes,
)
from rich.control import Control
from rich.segment import ControlCode, ControlType, Segment
from rich.style import Style

ENGLAND_FLAG = "\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f"


class SubSegment(Segment):
    """Subclass of Segment used to verify return-type preservation."""


@pytest.mark.parametrize(
    "text,cut,expected_left,expected_right",
    [
        # VS16 narrow-to-wide emoji
        ("\u2b07\ufe0f", 1, " ", " "),
        ("a\u2764\ufe0fb", 1, "a", "\u2764\ufe0fb"),
        ("a\u2764\ufe0fb", 2, "a ", " b"),
        ("a\u2764\ufe0fb", 3, "a\u2764\ufe0f", "b"),
        # Keycap sequence
        ("1\ufe0f\u20e3", 1, " ", " "),
        # ZWJ sequences
        ("👩\u200d🔧", 1, " ", " "),
        ("👨\u200d👩\u200d👧\u200d👦", 1, " ", " "),
        ("\u2764\ufe0f\u200d🔥", 1, " ", " "),
        # Skin tone modifier
        ("👍\U0001f3fd", 1, " ", " "),
        # Combining marks (Latin & Thai)
        ("e\u0301x", 1, "e\u0301", "x"),
        ("เป็นเกม", 2, "เป็", "นเกม"),
        ("เป็นเกม", 3, "เป็น", "เกม"),
        # Subdivision tag flag
        (ENGLAND_FLAG, 1, " ", " "),
        # ASCII + ZWJ + emoji + ASCII
        ("a\u200d💩b", 1, "a\u200d💩", "b"),
    ],
)
def test_split_cells_grapheme_safety_and_width_conservation(
    text: str, cut: int, expected_left: str, expected_right: str
) -> None:
    """Splitting at or inside multi-codepoint graphemes preserves width and never leaks fragments."""
    style = Style(color="cyan")
    seg = Segment(text, style)
    total = seg.cell_length

    left, right = seg.split_cells(cut)
    assert left == Segment(expected_left, style)
    assert right == Segment(expected_right, style)
    assert left.cell_length == cut
    assert left.cell_length + right.cell_length == total


@pytest.mark.parametrize(
    "text",
    [
        "\u2b07\ufe0f",
        "a\u2764\ufe0fb",
        "1\ufe0f\u20e3",
        "👩\u200d🔧",
        "👨\u200d👩\u200d👧\u200d👦",
        "\u2764\ufe0f\u200d🔥",
        "👍\U0001f3fd",
        "e\u0301x",
        "เป็นเกม",
        ENGLAND_FLAG,
        "a\u200d💩b",
    ],
)
def test_segment_divide_grapheme_width_conservation(text: str) -> None:
    """Segment.divide conserves exact cell widths across every cut position."""
    seg = Segment(text, Style(bold=True))
    width = seg.cell_length

    # Cut at every single cell column
    cuts = list(range(1, width + 1))
    slices = list(Segment.divide([seg], cuts))
    assert len(slices) == len(cuts)
    for col_segments in slices:
        assert sum(s.cell_length for s in col_segments) == 1
        assert cell_len("".join(s.text for s in col_segments)) == 1
    assert sum(sum(s.cell_length for s in col) for col in slices) == width


def test_split_cells_control_home_no_type_error() -> None:
    """Control segments with list control payloads never raise TypeError or duplicate control."""
    seg = Control.home().segment
    assert isinstance(seg.control, list)

    left0, right0 = seg.split_cells(0)
    assert left0 == Segment("")
    assert left0.control is None
    assert right0 is seg

    left1, right1 = seg.split_cells(1)
    assert left1 is seg
    assert right1 == Segment("")
    assert right1.control is None


def test_split_cells_ascii_control_segment_not_split_or_duplicated() -> None:
    """Control segments with single-cell ASCII text are treated as atomic zero-width controls."""
    style = Style(color="red")
    seg = Segment("abc", style, [(ControlType.HOME,)])

    left1, right1 = seg.split_cells(1)
    assert left1 is seg
    assert right1 == Segment("", style)
    assert right1.control is None

    left0, right0 = seg.split_cells(0)
    assert left0 == Segment("", style)
    assert left0.control is None
    assert right0 is seg


def test_split_cells_empty_list_control_unhashable_safe() -> None:
    """A Segment with an empty list control payload stays atomic without unhashable TypeError."""
    seg = Segment("💩", None, [])
    assert seg.is_control is True
    left, right = seg.split_cells(1)
    assert left is seg
    assert right == Segment("")
    assert right.control is None


@pytest.mark.parametrize(
    "text,cut",
    [
        ("💩", -1),
        ("💩", -5),
        ("hello", -2),
        ("a\u2764\ufe0fb", -3),
        ("👩\u200d🔧", -1),
    ],
)
def test_split_cells_negative_cut_returns_empty_left(text: str, cut: int) -> None:
    """Negative cut positions return (empty, original) cleanly via both split_cells and _split_cells."""
    style = Style(italic=True)
    seg = Segment(text, style)

    left, right = seg.split_cells(cut)
    assert left == Segment("", style)
    assert right is seg

    left_priv, right_priv = Segment._split_cells(seg, cut)
    assert left_priv == Segment("", style)
    assert right_priv is seg


def test_split_cells_preserves_distinct_link_style_identity_across_cache() -> None:
    """Distinct Style(link=...) instances keep their own style object & _link_id across cache hits."""
    style1 = Style(link="https://example.com")
    style2 = Style(link="https://example.com")
    assert style1 == style2
    assert style1._link_id != style2._link_id

    text = "a\u2764\ufe0fb"
    left1, right1 = Segment(text, style1).split_cells(2)
    left2, right2 = Segment(text, style2).split_cells(2)

    assert left1.style is style1
    assert right1.style is style1
    assert left2.style is style2
    assert right2.style is style2
    assert left1.style._link_id == style1._link_id
    assert left2.style._link_id == style2._link_id
    assert left1.style._link_id != left2.style._link_id


def test_split_cells_long_text_bypasses_cache_accurately() -> None:
    """Strings with len >= 512 bypass the text cache and still split wide graphemes accurately."""
    prefix = "a" * 510
    text = f"{prefix}\u2764\ufe0f👩\u200d🔧z"
    assert len(text) >= 512
    seg = Segment(text)

    # Cut in the middle of the VS16 heart (cells 510..512)
    left, right = seg.split_cells(511)
    assert left.text == f"{prefix} "
    assert right.text == " 👩\u200d🔧z"
    assert left.cell_length == 511
    assert right.cell_length == 4
    assert left.cell_length + right.cell_length == seg.cell_length

    # Cut in the middle of the ZWJ emoji (cells 512..514)
    left2, right2 = seg.split_cells(513)
    assert left2.text == f"{prefix}\u2764\ufe0f "
    assert right2.text == " z"
    assert left2.cell_length == 513
    assert right2.cell_length == 2


def test_split_cells_preserves_segment_subclass() -> None:
    """Segment subclasses returned from _split_cells / split_cells preserve subclass type."""
    style = Style(color="green")
    sub = SubSegment("a\u2764\ufe0fb", style)

    left, right = sub.split_cells(2)
    assert type(left) is SubSegment
    assert type(right) is SubSegment
    assert left == SubSegment("a ", style)
    assert right == SubSegment(" b", style)

    left_end, right_end = sub.split_cells(10)
    assert left_end is sub
    assert type(right_end) is SubSegment
    assert right_end == SubSegment("", style)

    left_neg, right_neg = SubSegment._split_cells(sub, -1)
    assert type(left_neg) is SubSegment
    assert right_neg is sub


@pytest.mark.parametrize("control", [(), []])
def test_split_cells_empty_sequence_control_segments_not_split_or_duplicated(
    control: Sequence[ControlCode],
) -> None:
    """Empty-sequence control segments (is_control=True) are atomic and never fabricate control copies."""
    seg = Segment("abc", None, control)
    assert seg.is_control is True

    left1, right1 = seg.split_cells(1)
    assert left1 is seg
    assert right1 == Segment("")
    assert right1.control is None

    left0, right0 = seg.split_cells(0)
    assert left0 == Segment("")
    assert left0.control is None
    assert right0 is seg


def test_split_cells_respects_unicode_version_env_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing UNICODE_VERSION does not serve stale _split_text_cached results."""
    try:
        monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
        assert Segment("🚀").split_cells(1) == (Segment(" "), Segment(" "))

        monkeypatch.setenv("UNICODE_VERSION", "4.1.0")
        assert Segment("🚀").split_cells(1) == (Segment("🚀"), Segment(""))

        monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
        assert Segment("🚀").split_cells(1) == (Segment(" "), Segment(" "))
    finally:
        load_cell_table.cache_clear()
        get_character_cell_size.cache_clear()
        cached_cell_len.cache_clear()


def test_split_cells_preserves_subclass_across_all_branches() -> None:
    """Segment.split_cells returns subclass instances consistently across every branch."""

    class _SubSegment(Segment):
        pass

    # ASCII fast path
    left_ascii, right_ascii = _SubSegment("hello").split_cells(2)
    assert type(left_ascii) is _SubSegment
    assert type(right_ascii) is _SubSegment
    assert left_ascii == _SubSegment("he")
    assert right_ascii == _SubSegment("llo")

    # Grapheme path
    left_cjk, right_cjk = _SubSegment("你好").split_cells(2)
    assert type(left_cjk) is _SubSegment
    assert type(right_cjk) is _SubSegment
    assert left_cjk == _SubSegment("你")
    assert right_cjk == _SubSegment("好")

    # cut <= 0 path
    seg_zero = _SubSegment("你好")
    left_zero, right_zero = seg_zero.split_cells(0)
    assert type(left_zero) is _SubSegment
    assert type(right_zero) is _SubSegment
    assert left_zero == _SubSegment("")
    assert right_zero is seg_zero

    # Control path (empty-sequence control)
    seg_ctrl = _SubSegment("abc", None, ())
    left_ctrl, right_ctrl = seg_ctrl.split_cells(1)
    assert type(left_ctrl) is _SubSegment
    assert type(right_ctrl) is _SubSegment
    assert left_ctrl is seg_ctrl
    assert right_ctrl == _SubSegment("")
    assert right_ctrl.control is None

    # cut >= len path
    seg_over = _SubSegment("abc")
    left_over, right_over = seg_over.split_cells(10)
    assert type(left_over) is _SubSegment
    assert type(right_over) is _SubSegment
    assert left_over is seg_over
    assert right_over == _SubSegment("")


def test_segment_cell_length_and_split_cells_live_unicode_version_flip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Segment.cell_length, split_cells, and divide stay in sync across live UNICODE_VERSION flips."""
    rocket = "🚀"
    victory_skin = "\u270c\U0001f3fd"  # ✌🏽
    zwj_flags = "🇺🇸\u200d🇬🇧"

    # 1. Warm "auto" caches under Unicode 17.0.0 (no cache_clear() anywhere in this test)
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    assert cell_len(rocket) == 2
    assert cell_len(victory_skin) == 2
    assert cell_len(zwj_flags) == 4
    assert Segment(rocket).cell_length == 2
    assert Segment(rocket).split_cells(1) == (Segment(" "), Segment(" "))
    assert Segment(victory_skin).cell_length == 2
    assert Segment(victory_skin).split_cells(1) == (Segment(" "), Segment(" "))
    assert Segment(zwj_flags).cell_length == 4
    assert Segment(zwj_flags).split_cells(2) == (Segment("🇺🇸\u200d"), Segment("🇬🇧"))

    # 2. Flip to Unicode 8.0.0 WITHOUT cache_clear(): no split-brain on ✌🏽 or 🚀
    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    seg_victory = Segment(victory_skin)
    assert seg_victory.cell_length == 1
    left_v, right_v = seg_victory.split_cells(1)
    assert (left_v, right_v) == (Segment(victory_skin), Segment(""))
    assert left_v.cell_length <= 1
    assert left_v.cell_length + right_v.cell_length == seg_victory.cell_length == 1
    assert set_cell_size(victory_skin, 1) == victory_skin

    seg_rocket_8 = Segment(rocket)
    assert get_character_cell_size(rocket) == 1
    assert seg_rocket_8.cell_length == 1
    assert seg_rocket_8.split_cells(1) == (Segment(rocket), Segment(""))

    # 3. Flip to Unicode 5.2.0 WITHOUT cache_clear(): no split-brain on 🚀 or 🇺🇸\u200d🇬🇧
    monkeypatch.setenv("UNICODE_VERSION", "5.2.0")
    seg_rocket_5 = Segment(rocket)
    assert cell_len(rocket) == 1
    assert get_character_cell_size(rocket) == 1
    assert seg_rocket_5.cell_length == 1
    assert seg_rocket_5.split_cells(1) == (Segment(rocket), Segment(""))

    seg_flags_5 = Segment(zwj_flags)
    assert cell_len(zwj_flags) == 3
    assert seg_flags_5.cell_length == 3
    left_5, right_5 = seg_flags_5.split_cells(2)
    assert left_5.cell_length <= 2
    assert left_5.cell_length + right_5.cell_length == 3
    assert (left_5, right_5) == (Segment("🇺🇸\u200d🇬"), Segment("🇧"))
    assert list(Segment.divide([seg_flags_5], [2, 3])) == [[left_5], [right_5]]

    # 4. Flip back to Unicode 17.0.0 WITHOUT cache_clear(): flags stay intact at cut=2
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    assert cell_len(rocket) == 2
    assert cell_len(victory_skin) == 2
    assert cell_len(zwj_flags) == 4
    seg_flags_17 = Segment(zwj_flags)
    assert seg_flags_17.cell_length == 4
    left_17, right_17 = seg_flags_17.split_cells(2)
    assert (left_17, right_17) == (Segment("🇺🇸\u200d"), Segment("🇬🇧"))
    assert left_17.cell_length == 2
    assert right_17.cell_length == 2
    assert list(Segment.divide([seg_flags_17], [2, 4])) == [[left_17], [right_17]]


def test_segment_split_cells_invalid_unicode_version_env_consistent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid UNICODE_VERSION env value falls back consistently to latest (17.0.0) across Segment & cells."""
    rocket = "🚀"
    victory_skin = "\u270c\U0001f3fd"
    zwj_flags = "🇺🇸\u200d🇬🇧"

    # Warm "auto" under 5.2.0 first so stale caches cannot pass by accident
    monkeypatch.setenv("UNICODE_VERSION", "5.2.0")
    assert Segment(rocket).cell_length == 1
    assert Segment(zwj_flags).cell_length == 3

    monkeypatch.setenv("UNICODE_VERSION", "invalid-999")
    assert load_cell_table("auto").unicode_version == "17.0.0"
    assert get_character_cell_size(rocket) == 2
    assert cell_len(rocket) == 2
    assert split_graphemes(zwj_flags) == ([(0, 3, 2), (3, 5, 2)], 4)

    assert Segment(rocket).cell_length == 2
    assert Segment(rocket).split_cells(1) == (Segment(" "), Segment(" "))
    assert Segment(victory_skin).cell_length == 2
    assert Segment(victory_skin).split_cells(1) == (Segment(" "), Segment(" "))

    seg_flags = Segment(zwj_flags)
    assert seg_flags.cell_length == 4
    left, right = seg_flags.split_cells(2)
    assert (left, right) == (Segment("🇺🇸\u200d"), Segment("🇬🇧"))
    assert left.cell_length == 2
    assert right.cell_length == 2
    assert list(Segment.divide([seg_flags], [2, 4])) == [[left], [right]]
