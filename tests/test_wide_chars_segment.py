"""Regression tests for grapheme-safe Segment.split_cells and Segment.divide."""

from __future__ import annotations

import io
import sys
import types
from typing import IO, Iterable, NamedTuple, Sequence, overload

import pytest

import rich.jupyter
import rich.segment
from rich._unicode_data import _resolve_version as _real_resolve_version
from rich._unicode_data import load as load_cell_table
from rich._unicode_data._versions import VERSIONS
from rich.cells import (
    cached_cell_len,
    cell_len,
    get_character_cell_size,
    set_cell_size,
    split_graphemes,
)
from rich.console import (
    Console,
    ConsoleDimensions,
    ConsoleOptions,
    RenderableType,
    RenderResult,
)
from rich.control import Control
from rich.jupyter import (
    JUPYTER_HTML_FORMAT,
    JupyterMixin,
    JupyterRenderable,
    _render_segments,
)
from rich.panel import Panel
from rich.pretty import Pretty, pretty_repr
from rich.screen import Screen
from rich.segment import ControlCode, ControlType, Segment, Segments
from rich.style import Style
from rich.styled import Styled
from rich.table import Table
from rich.text import Text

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


_BELL_CONTROL: list[ControlCode] = [(ControlType.BELL,)]
_EMPTY_CONTROL_TEXTS = ("hello", "你好世界", "🚀👩\u200d🔧", "\u2764\ufe0f")


def _replace_control(
    segments: list[Segment], replacement: Sequence[ControlCode]
) -> list[Segment]:
    return [
        Segment(seg.text, seg.style, replacement) if seg.control is not None else seg
        for seg in segments
    ]


@pytest.mark.parametrize("control", [[], ()])
@pytest.mark.parametrize("text", (*_EMPTY_CONTROL_TEXTS, ""))
def test_empty_sequence_control_cell_length_is_zero(
    control: Sequence[ControlCode], text: str
) -> None:
    """Empty-sequence control segments report cell_length == 0 matching non-empty controls."""
    style = Style(color="cyan")
    seg = Segment(text, style, control)
    oracle = Segment(text, style, _BELL_CONTROL)

    assert seg.is_control is True
    assert seg.control is control
    assert seg.cell_length == 0
    assert seg.cell_length == oracle.cell_length

    unstyled = Segment(text, None, control)
    assert unstyled.is_control is True
    assert unstyled.cell_length == 0


@pytest.mark.parametrize("control", [[], ()])
@pytest.mark.parametrize("text", _EMPTY_CONTROL_TEXTS)
def test_empty_sequence_control_get_line_length_and_get_shape(
    control: Sequence[ControlCode], text: str
) -> None:
    """get_line_length and get_shape treat empty-sequence controls as zero-width."""
    style = Style(bold=True)
    ctrl_seg = Segment(text, style, control)
    bell_seg = Segment(text, style, _BELL_CONTROL)

    # Control-only line
    assert Segment.get_line_length([ctrl_seg]) == 0
    assert Segment.get_line_length([ctrl_seg]) == Segment.get_line_length([bell_seg])

    # Mixed ASCII + CJK + emoji + empty-sequence control segments
    mixed_line = [
        ctrl_seg,
        Segment("a"),
        ctrl_seg,
        Segment("你好"),
        ctrl_seg,
        Segment("🚀"),
        ctrl_seg,
    ]
    mixed_oracle = [
        bell_seg,
        Segment("a"),
        bell_seg,
        Segment("你好"),
        bell_seg,
        Segment("🚀"),
        bell_seg,
    ]
    assert Segment.get_line_length(mixed_line) == 7
    assert Segment.get_line_length(mixed_line) == Segment.get_line_length(mixed_oracle)

    # get_shape across control-only and mixed lines
    assert Segment.get_shape([[ctrl_seg]]) == (0, 1)
    assert Segment.get_shape([[ctrl_seg]]) == Segment.get_shape([[bell_seg]])

    lines = [
        [ctrl_seg],
        [Segment("ab"), ctrl_seg],
        [ctrl_seg, Segment("你好")],
    ]
    oracle_lines = [
        [bell_seg],
        [Segment("ab"), bell_seg],
        [bell_seg, Segment("你好")],
    ]
    assert Segment.get_shape(lines) == (4, 3)
    assert Segment.get_shape(lines) == Segment.get_shape(oracle_lines)


@pytest.mark.parametrize("control", [[], ()])
@pytest.mark.parametrize("text", _EMPTY_CONTROL_TEXTS)
def test_empty_sequence_control_adjust_line_length(
    control: Sequence[ControlCode], text: str
) -> None:
    """adjust_line_length preserves empty-sequence controls untouched across pad, crop, and length=0."""
    ctrl_style = Style(color="magenta")
    pad_style = Style(bgcolor="blue")
    ctrl_seg = Segment(text, ctrl_style, control)
    bell_seg = Segment(text, ctrl_style, _BELL_CONTROL)

    # 1. Control-only line at length == 0 stays untouched
    exact_zero = Segment.adjust_line_length([ctrl_seg], 0)
    assert exact_zero == [ctrl_seg]
    assert exact_zero[0] is ctrl_seg
    assert exact_zero[0].control is control
    assert Segment.get_line_length(exact_zero) == 0

    # 2. Control-only line padded to length == 2 (and unpadded with pad=False)
    padded = Segment.adjust_line_length([ctrl_seg], 2, style=pad_style, pad=True)
    padded_oracle = Segment.adjust_line_length([bell_seg], 2, style=pad_style, pad=True)
    assert padded == [ctrl_seg, Segment("  ", pad_style)]
    assert padded == _replace_control(padded_oracle, control)
    assert padded[0] is ctrl_seg
    assert padded[0].control is control
    assert Segment.get_line_length(padded) == 2

    unpadded = Segment.adjust_line_length([ctrl_seg], 2, style=pad_style, pad=False)
    assert unpadded == [ctrl_seg]
    assert unpadded[0] is ctrl_seg
    assert unpadded[0].control is control
    assert Segment.get_line_length(unpadded) == 0

    # 3. Mixed line cropped to length == 0 (kills revert of adjust_line_length control check)
    leading_mixed = [ctrl_seg, Segment("world")]
    leading_oracle = [bell_seg, Segment("world")]
    cropped_zero = Segment.adjust_line_length(leading_mixed, 0)
    cropped_zero_oracle = Segment.adjust_line_length(leading_oracle, 0)
    assert cropped_zero == [ctrl_seg, Segment("")]
    assert cropped_zero == _replace_control(cropped_zero_oracle, control)
    assert cropped_zero[0] is ctrl_seg
    assert cropped_zero[0].control is control
    assert Segment.get_line_length(cropped_zero) == 0

    # Multiple leading empty-sequence controls cropped to length == 0
    second_ctrl = Segment("x", None, control)
    multi_zero = Segment.adjust_line_length(
        [ctrl_seg, second_ctrl, Segment("你好🚀")], 0
    )
    assert multi_zero == [ctrl_seg, second_ctrl, Segment("")]
    assert multi_zero[0] is ctrl_seg
    assert multi_zero[1] is second_ctrl
    assert multi_zero[0].control is control
    assert multi_zero[1].control is control
    assert Segment.get_line_length(multi_zero) == 0

    # 4. Mixed line cropping and padding across ASCII, CJK, and emoji text
    mixed = [ctrl_seg, Segment("ab"), ctrl_seg, Segment("你好🚀")]
    mixed_oracle = [bell_seg, Segment("ab"), bell_seg, Segment("你好🚀")]

    for target_len in (0, 1, 2, 3, 4, 5, 6, 7, 8, 10):
        adjusted = Segment.adjust_line_length(mixed, target_len, style=pad_style)
        oracle_adjusted = Segment.adjust_line_length(
            mixed_oracle, target_len, style=pad_style
        )
        assert adjusted == _replace_control(oracle_adjusted, control)
        assert Segment.get_line_length(adjusted) == target_len
        assert sum(seg.cell_length for seg in adjusted) == target_len
        for seg in adjusted:
            if seg.is_control:
                assert seg is ctrl_seg
                assert seg.control is control

    # 5. set_shape delegates to adjust_line_length and preserves control untouched
    shaped = Segment.set_shape([[ctrl_seg, Segment("你好")]], width=2)
    assert shaped == [[ctrl_seg, Segment("你")]]
    assert shaped[0][0] is ctrl_seg
    assert shaped[0][0].control is control

    # 6. Mixed line with pad=False preserves controls untouched without padding
    unpadded_mixed = Segment.adjust_line_length(mixed, 10, style=pad_style, pad=False)
    assert unpadded_mixed == mixed
    assert unpadded_mixed is not mixed
    assert unpadded_mixed[0] is ctrl_seg
    assert unpadded_mixed[2] is ctrl_seg

    # 7. Trailing empty-sequence control across exact width, padding, and cropping
    trailing_mixed = [Segment("ab"), ctrl_seg]
    trailing_oracle = [Segment("ab"), bell_seg]
    exact_trailing = Segment.adjust_line_length(trailing_mixed, 2)
    assert exact_trailing == [Segment("ab"), ctrl_seg]
    assert exact_trailing[1] is ctrl_seg
    assert exact_trailing[1].control is control
    assert exact_trailing == _replace_control(
        Segment.adjust_line_length(trailing_oracle, 2), control
    )

    padded_trailing = Segment.adjust_line_length(
        trailing_mixed, 4, style=pad_style, pad=True
    )
    assert padded_trailing == [Segment("ab"), ctrl_seg, Segment("  ", pad_style)]
    assert padded_trailing[1] is ctrl_seg
    assert padded_trailing[1].control is control
    assert padded_trailing == _replace_control(
        Segment.adjust_line_length(trailing_oracle, 4, style=pad_style, pad=True),
        control,
    )

    unpadded_trailing = Segment.adjust_line_length(
        trailing_mixed, 4, style=pad_style, pad=False
    )
    assert unpadded_trailing == [Segment("ab"), ctrl_seg]
    assert unpadded_trailing[1] is ctrl_seg

    for crop_len in (0, 1):
        cropped_trailing = Segment.adjust_line_length(trailing_mixed, crop_len)
        assert cropped_trailing == _replace_control(
            Segment.adjust_line_length(trailing_oracle, crop_len), control
        )
        assert Segment.get_line_length(cropped_trailing) == crop_len

    # 8. Negative target lengths preserve empty-sequence controls identically to non-empty controls
    for neg_len in (-1, -5):
        neg_only = Segment.adjust_line_length([ctrl_seg], neg_len)
        neg_only_oracle = Segment.adjust_line_length([bell_seg], neg_len)
        assert neg_only == [ctrl_seg]
        assert neg_only == _replace_control(neg_only_oracle, control)
        assert neg_only[0] is ctrl_seg
        assert neg_only[0].control is control

        neg_mixed = Segment.adjust_line_length([ctrl_seg, Segment("world")], neg_len)
        neg_mixed_oracle = Segment.adjust_line_length(
            [bell_seg, Segment("world")], neg_len
        )
        assert neg_mixed == [ctrl_seg, Segment("")]
        assert neg_mixed == _replace_control(neg_mixed_oracle, control)
        assert neg_mixed[0] is ctrl_seg
        assert neg_mixed[0].control is control


@pytest.mark.parametrize("control", [[], ()])
@pytest.mark.parametrize("ctrl_text", _EMPTY_CONTROL_TEXTS)
@pytest.mark.parametrize(
    "body_kind,cuts",
    [
        # Leading control with ASCII, CJK, emoji, and ZWJ/VS16 graphemes
        pytest.param("leading_ascii", [2, 4], id="leading_ascii_partial"),
        pytest.param("leading_ascii", [2, 5], id="leading_ascii_exact"),
        pytest.param(
            "leading_cjk_emoji", [1, 2, 3, 4, 5, 6], id="leading_cjk_emoji_every_col"
        ),
        pytest.param("leading_vs16", [1, 2, 3, 4], id="leading_vs16"),
        # Interior control before, at, and after cuts (including duplicate cut on control)
        pytest.param("interior_ascii", [2, 4, 6], id="interior_ascii_boundary"),
        pytest.param("interior_ascii", [1, 3, 6], id="interior_ascii_mid_chunk"),
        pytest.param("interior_ascii", [2, 2, 4], id="interior_ascii_dup_cut"),
        pytest.param(
            "interior_cjk_emoji",
            [1, 2, 3, 4, 5, 6],
            id="interior_cjk_emoji_every_col",
        ),
        pytest.param("interior_zwj_ascii", [1, 3, 7], id="interior_zwj_ascii"),
        # Trailing control: exact width, duplicate cut on control, wider final cut, extra cut
        pytest.param("trailing_ascii", [2, 5], id="trailing_ascii_exact"),
        pytest.param("trailing_ascii", [2, 5, 5], id="trailing_ascii_dup_cut"),
        pytest.param("trailing_ascii", [2, 8], id="trailing_ascii_wider"),
        pytest.param("trailing_ascii", [2, 5, 8], id="trailing_ascii_extra_cut"),
        pytest.param("trailing_cjk_emoji", [2, 4, 6], id="trailing_cjk_emoji_exact"),
        pytest.param(
            "trailing_cjk_emoji", [2, 4, 6, 6], id="trailing_cjk_emoji_dup_cut"
        ),
        pytest.param("trailing_cjk_emoji", [2, 4, 8], id="trailing_cjk_emoji_wider"),
        pytest.param(
            "trailing_cjk_emoji", [2, 4, 6, 8], id="trailing_cjk_emoji_extra_cut"
        ),
        # Control-only and multi-control mixed streams with leading 0 cut
        pytest.param("control_only", [2], id="control_only"),
        pytest.param("control_only", [0, 2], id="control_only_leading_zero"),
        pytest.param("multi_mixed", [0, 1, 3, 6, 8], id="multi_mixed"),
    ],
)
def test_empty_sequence_control_divide_matches_non_empty_control(
    control: Sequence[ControlCode],
    ctrl_text: str,
    body_kind: str,
    cuts: list[int],
) -> None:
    """Segment.divide handles empty-sequence controls identically to non-empty controls."""

    def build_segments(ctrl: Sequence[ControlCode]) -> list[Segment]:
        c = Segment(ctrl_text, None, ctrl)
        c2 = Segment("ctrl", Style(dim=True), ctrl)
        if body_kind == "leading_ascii":
            return [c, Segment("world")]
        if body_kind == "leading_cjk_emoji":
            return [c, Segment("你好🚀")]
        if body_kind == "leading_vs16":
            return [c, Segment("a\u2764\ufe0fb")]
        if body_kind == "interior_ascii":
            return [Segment("ab"), c, Segment("cdef")]
        if body_kind == "interior_cjk_emoji":
            return [Segment("你"), c, Segment("好🚀")]
        if body_kind == "interior_zwj_ascii":
            return [Segment("👩\u200d🔧"), c, Segment("world")]
        if body_kind == "trailing_ascii":
            return [Segment("world"), c]
        if body_kind == "trailing_cjk_emoji":
            return [Segment("你好🚀"), c]
        if body_kind == "control_only":
            return [c]
        if body_kind == "multi_mixed":
            return [c, c2, Segment("ab"), c, Segment("你好"), c2]
        raise AssertionError(f"Unknown body_kind: {body_kind}")

    segments = build_segments(control)
    oracle_segments = build_segments(_BELL_CONTROL)
    orig_controls = [seg for seg in segments if seg.is_control]

    chunks = list(Segment.divide(segments, cuts))
    oracle_chunks = list(Segment.divide(oracle_segments, cuts))

    assert chunks == [_replace_control(chunk, control) for chunk in oracle_chunks]
    assert len(chunks) == len(cuts)

    total_width = Segment.get_line_length(segments)
    prev_cut = 0
    for cut, chunk in zip(cuts, chunks):
        expected_width = min(cut, total_width) - min(prev_cut, total_width)
        assert Segment.get_line_length(chunk) == expected_width
        assert sum(seg.cell_length for seg in chunk) == expected_width
        for seg in chunk:
            if seg.is_control:
                assert any(seg is orig for orig in orig_controls)
                assert seg.control is control
        prev_cut = cut


@pytest.mark.parametrize("control", [[], ()])
@pytest.mark.parametrize("ctrl_text", _EMPTY_CONTROL_TEXTS)
def test_empty_sequence_control_divide_explicit_chunks_and_edge_cuts(
    control: Sequence[ControlCode], ctrl_text: str
) -> None:
    """Segment.divide yields exact expected chunks and preserves parity on edge cuts."""
    c = Segment(ctrl_text, None, control)
    b = Segment(ctrl_text, None, _BELL_CONTROL)

    # Concrete literal expected chunks (guards against shared bugs hidden by oracle-only checks)
    leading = list(Segment.divide([c, Segment("world")], [2, 4]))
    assert leading == [[c, Segment("wo")], [Segment("rl")]]
    assert leading[0][0] is c

    leading_wide = list(Segment.divide([c, Segment("你好🚀")], [1, 3, 6]))
    assert leading_wide == [[c, Segment(" ")], [Segment("  ")], [Segment(" 🚀")]]
    assert leading_wide[0][0] is c

    interior = list(Segment.divide([Segment("ab"), c, Segment("cdef")], [2, 4, 6]))
    assert interior == [[Segment("ab")], [c, Segment("cd")], [Segment("ef")]]
    assert interior[1][0] is c

    interior_dup = list(Segment.divide([Segment("ab"), c, Segment("cdef")], [2, 2, 4]))
    assert interior_dup == [[Segment("ab")], [c], [Segment("cd")]]
    assert interior_dup[1][0] is c

    trailing_wider = list(Segment.divide([Segment("world"), c], [2, 8]))
    assert trailing_wider == [[Segment("wo")], [Segment("rld"), c]]
    assert trailing_wider[1][1] is c

    trailing_dup = list(Segment.divide([Segment("world"), c], [2, 5, 5]))
    assert trailing_dup == [[Segment("wo")], [Segment("rld")], [c]]
    assert trailing_dup[2][0] is c

    # Edge cuts: empty, zero, negative, and non-monotonic cuts match non-empty control
    for segs, oracle_segs in (
        ([c, Segment("world")], [b, Segment("world")]),
        ([Segment("ab"), c, Segment("cdef")], [Segment("ab"), b, Segment("cdef")]),
    ):
        for cuts in ([], [0], [-2], [-2, 2], [5, 2], [5, 2, 10]):
            got = list(Segment.divide(segs, cuts))
            expected = [
                _replace_control(chunk, control)
                for chunk in Segment.divide(oracle_segs, cuts)
            ]
            assert got == expected
            for chunk in got:
                for seg in chunk:
                    if seg.is_control:
                        assert seg is c
                        assert seg.control is control


@pytest.mark.parametrize("control", [[], ()])
def test_empty_sequence_control_subclass_width_and_splitting(
    control: Sequence[ControlCode],
) -> None:
    """Segment subclasses with empty-sequence controls keep zero width and subclass type."""
    sub_ctrl = SubSegment("你好🚀", Style(color="green"), control)
    assert sub_ctrl.is_control is True
    assert sub_ctrl.cell_length == 0
    assert SubSegment.get_line_length([sub_ctrl, SubSegment("ab")]) == 2
    assert SubSegment.get_shape([[sub_ctrl, SubSegment("ab")]]) == (2, 1)

    adj_zero = SubSegment.adjust_line_length([sub_ctrl, SubSegment("ab")], 0)
    assert adj_zero == [sub_ctrl, SubSegment("")]
    assert adj_zero[0] is sub_ctrl
    assert type(adj_zero[1]) is SubSegment

    divided = list(SubSegment.divide([sub_ctrl, SubSegment("world")], [2, 4]))
    assert divided == [[sub_ctrl, SubSegment("wo")], [SubSegment("rl")]]
    assert divided[0][0] is sub_ctrl
    assert type(divided[0][1]) is SubSegment
    assert type(divided[1][0]) is SubSegment


@pytest.mark.parametrize("control", [[], ()])
def test_empty_sequence_control_with_empty_text_parity(
    control: Sequence[ControlCode],
) -> None:
    """Empty-text segments with empty-sequence control match non-empty control across Segment ops."""
    seg = Segment("", None, control)
    bell = Segment("", None, _BELL_CONTROL)

    assert seg.is_control is True
    assert seg.cell_length == 0
    assert Segment.get_line_length([seg]) == 0
    assert Segment.get_shape([[seg]]) == (0, 1)

    adj_zero = Segment.adjust_line_length([seg, Segment("hi")], 0)
    adj_zero_oracle = Segment.adjust_line_length([bell, Segment("hi")], 0)
    assert adj_zero == _replace_control(adj_zero_oracle, control)
    assert adj_zero[0] is seg
    assert adj_zero[0].control is control

    divided = list(Segment.divide([seg, Segment("hi")], [1, 2]))
    divided_oracle = list(Segment.divide([bell, Segment("hi")], [1, 2]))
    assert divided == [_replace_control(chunk, control) for chunk in divided_oracle]


_CLEAR_CONTROL: list[ControlCode] = [(ControlType.CLEAR,)]
_ALL_CONTROLS: tuple[Sequence[ControlCode], ...] = ([], (), _CLEAR_CONTROL)


@pytest.mark.parametrize("control", _ALL_CONTROLS)
@pytest.mark.parametrize("initial_style", [None, Style(color="blue")])
def test_control_alignment_apply_style(
    control: Sequence[ControlCode], initial_style: Style | None
) -> None:
    """Segment.apply_style strips style from all control segments (empty or non-empty) and styles non-controls."""
    base = Style(color="red")
    post = Style(bold=True)
    ctrl_seg = Segment("ctrl", initial_style, control)
    text_seg = Segment("text", initial_style, None)

    # 1. style only (tests apply_style first pass)
    styled = list(Segment.apply_style([ctrl_seg, text_seg], style=base))
    assert styled[0] == Segment("ctrl", None, control)
    assert styled[0].style is None
    assert styled[0].control is control
    assert styled[1] == Segment("text", base + initial_style, None)
    assert styled[1].control is None

    # 2. post_style only (tests apply_style second pass)
    post_styled = list(Segment.apply_style([ctrl_seg, text_seg], post_style=post))
    expected_text_post = initial_style + post if initial_style else post
    assert post_styled[0] == Segment("ctrl", None, control)
    assert post_styled[0].style is None
    assert post_styled[0].control is control
    assert post_styled[1] == Segment("text", expected_text_post, None)
    assert post_styled[1].control is None

    # 3. Both style and post_style
    both_styled = list(
        Segment.apply_style([ctrl_seg, text_seg], style=base, post_style=post)
    )
    assert both_styled[0] == Segment("ctrl", None, control)
    assert both_styled[0].style is None
    assert both_styled[0].control is control
    assert both_styled[1] == Segment("text", (base + initial_style) + post, None)

    # 4. Neither style nor post_style returns input iterable unchanged
    segs = [ctrl_seg, text_seg]
    assert Segment.apply_style(segs) is segs

    # 5. Subclass preservation
    sub_ctrl = SubSegment("ctrl", initial_style, control)
    sub_out = list(SubSegment.apply_style([sub_ctrl], style=base, post_style=post))
    assert type(sub_out[0]) is SubSegment
    assert sub_out[0] == SubSegment("ctrl", None, control)
    assert sub_out[0].control is control


def test_control_alignment_filter_control() -> None:
    """Segment.filter_control filters by is_control (control is not None) for empty and non-empty controls."""
    text_plain = Segment("plain", None, None)
    text_styled = Segment("styled", Style(color="green"), None)
    ctrl_list = Segment("empty_list", None, [])
    ctrl_tuple = Segment("empty_tuple", Style(bold=True), ())
    ctrl_empty_obj = Control().segment
    ctrl_clear = Segment("\x1b[2J", None, _CLEAR_CONTROL)
    segments = [
        text_plain,
        ctrl_list,
        text_styled,
        ctrl_tuple,
        ctrl_empty_obj,
        ctrl_clear,
    ]

    # Default / is_control=False keeps only control is None
    assert list(Segment.filter_control(segments)) == [text_plain, text_styled]
    assert list(Segment.filter_control(segments, is_control=False)) == [
        text_plain,
        text_styled,
    ]

    # is_control=True keeps [], (), Control().segment, and [(ControlType.CLEAR,)]
    controls = list(Segment.filter_control(segments, is_control=True))
    assert controls == [ctrl_list, ctrl_tuple, ctrl_empty_obj, ctrl_clear]
    assert controls[0] is ctrl_list
    assert controls[1] is ctrl_tuple
    assert controls[2] is ctrl_empty_obj
    assert controls[3] is ctrl_clear

    # Empty iterable returns empty for both flags
    assert list(Segment.filter_control([], is_control=False)) == []
    assert list(Segment.filter_control([], is_control=True)) == []

    # True laziness check: constructing filter_control does not consume input prematurely
    for is_ctrl, expected_first, expected_pulled in (
        (False, text_plain, 1),
        (True, ctrl_list, 2),
    ):
        pulled = 0

        def _counting_stream() -> Iterable[Segment]:
            nonlocal pulled
            for seg in segments:
                pulled += 1
                yield seg

        filtered = iter(Segment.filter_control(_counting_stream(), is_control=is_ctrl))
        assert pulled == 0
        assert next(filtered) is expected_first
        assert pulled == expected_pulled

    # Works lazily on one-shot iterators
    assert list(Segment.filter_control((seg for seg in segments), is_control=True)) == [
        ctrl_list,
        ctrl_tuple,
        ctrl_empty_obj,
        ctrl_clear,
    ]
    assert list(
        Segment.filter_control((seg for seg in segments), is_control=False)
    ) == [text_plain, text_styled]


@pytest.mark.parametrize("control", _ALL_CONTROLS)
@pytest.mark.parametrize("ctrl_text", ["\n", "a\nb", "你好\n🚀"])
def test_control_alignment_split_lines_and_terminator(
    control: Sequence[ControlCode], ctrl_text: str
) -> None:
    """split_lines and split_lines_terminator never split control segments containing newlines."""
    ctrl_seg = Segment(ctrl_text, Style(color="cyan"), control)
    clear_seg = Segment(ctrl_text, Style(color="cyan"), _CLEAR_CONTROL)
    text_nl = Segment("x\ny", Style(bold=True), None)

    # split_lines: control with embedded newline stays intact on one line
    assert list(Segment.split_lines([ctrl_seg])) == [[ctrl_seg]]
    split_single = list(Segment.split_lines([ctrl_seg]))
    assert split_single[0][0] is ctrl_seg
    assert split_single[0][0].control is control

    mixed = [Segment("pre\n"), ctrl_seg, text_nl]
    mixed_oracle = [Segment("pre\n"), clear_seg, text_nl]
    lines = list(Segment.split_lines(mixed))
    oracle_lines = list(Segment.split_lines(mixed_oracle))
    assert lines == [
        [Segment("pre")],
        [ctrl_seg, Segment("x", Style(bold=True))],
        [Segment("y", Style(bold=True))],
    ]
    assert lines == [_replace_control(line, control) for line in oracle_lines]
    assert lines[1][0] is ctrl_seg

    # split_lines_terminator: control with embedded newline does not trigger terminator=True
    term_single = list(Segment.split_lines_terminator([ctrl_seg]))
    assert term_single == [([ctrl_seg], False)]
    assert term_single[0][0][0] is ctrl_seg
    assert term_single[0][0][0].control is control

    term_mixed = list(Segment.split_lines_terminator(mixed))
    term_oracle = list(Segment.split_lines_terminator(mixed_oracle))
    assert term_mixed == [
        ([Segment("pre")], True),
        ([ctrl_seg, Segment("x", Style(bold=True))], True),
        ([Segment("y", Style(bold=True))], False),
    ]
    assert term_mixed == [
        (_replace_control(line, control), ended) for line, ended in term_oracle
    ]
    assert term_mixed[1][0][0] is ctrl_seg


@pytest.mark.parametrize("control", _ALL_CONTROLS)
@pytest.mark.parametrize("ctrl_text", ["\n", "a\nb", "你好\n🚀"])
def test_control_alignment_split_and_crop_lines(
    control: Sequence[ControlCode], ctrl_text: str
) -> None:
    """split_and_crop_lines keeps control segments with newlines intact and zero-width."""
    ctrl_seg = Segment(ctrl_text, Style(color="yellow"), control)
    clear_seg = Segment(ctrl_text, Style(color="yellow"), _CLEAR_CONTROL)
    pad_style = Style(bgcolor="blue")

    # Control-only stream stays on a single line and gets full width padding
    padded = list(
        Segment.split_and_crop_lines(
            [ctrl_seg], length=4, style=pad_style, pad=True, include_new_lines=True
        )
    )
    assert padded == [[ctrl_seg, Segment("    ", pad_style)]]
    assert padded[0][0] is ctrl_seg
    assert padded[0][0].control is control

    unpadded = list(
        Segment.split_and_crop_lines(
            [ctrl_seg], length=4, style=pad_style, pad=False, include_new_lines=False
        )
    )
    assert unpadded == [[ctrl_seg]]
    assert unpadded[0][0] is ctrl_seg

    # Mixed stream with non-control newlines and wide text matches non-empty control oracle
    stream = [ctrl_seg, Segment("你好世界\n"), ctrl_seg, Segment("ab")]
    oracle_stream = [clear_seg, Segment("你好世界\n"), clear_seg, Segment("ab")]
    cropped = list(
        Segment.split_and_crop_lines(
            stream, length=4, style=pad_style, pad=True, include_new_lines=True
        )
    )
    oracle_cropped = list(
        Segment.split_and_crop_lines(
            oracle_stream, length=4, style=pad_style, pad=True, include_new_lines=True
        )
    )
    assert cropped == [
        [ctrl_seg, Segment("你好"), Segment("\n")],
        [ctrl_seg, Segment("ab"), Segment("  ", pad_style)],
    ]
    assert cropped == [_replace_control(line, control) for line in oracle_cropped]
    assert cropped[0][0] is ctrl_seg
    assert cropped[1][0] is ctrl_seg


@pytest.mark.parametrize("control", _ALL_CONTROLS)
@pytest.mark.parametrize("seg_style", [None, Style(color="red")])
def test_control_alignment_simplify(
    control: Sequence[ControlCode], seg_style: Style | None
) -> None:
    """Segment.simplify never merges control segments (leading, trailing, or adjacent) with anything."""
    ctrl1 = Segment("\x1b[2J", seg_style, control)
    ctrl2 = Segment("\x1b[H", seg_style, control)
    text_a = Segment("hello", seg_style, None)
    text_b = Segment(" world", seg_style, None)

    # 1. Leading control followed by text of same style MUST NOT merge
    lead = list(Segment.simplify([ctrl1, text_a]))
    assert lead == [ctrl1, text_a]
    assert lead[0] is ctrl1
    assert lead[0].control is control
    assert lead[1] is text_a

    # 2. Leading text followed by control of same style MUST NOT merge
    trail = list(Segment.simplify([text_a, ctrl1]))
    assert trail == [text_a, ctrl1]
    assert trail[0] is text_a
    assert trail[1] is ctrl1
    assert trail[1].control is control

    # 3. Two consecutive control segments of same style MUST NOT merge
    pair = list(Segment.simplify([ctrl1, ctrl2]))
    assert pair == [ctrl1, ctrl2]
    assert pair[0] is ctrl1
    assert pair[1] is ctrl2

    # 4. Text segments around a control still merge while control stays isolated
    surrounded = list(
        Segment.simplify(
            [
                text_a,
                text_b,
                ctrl1,
                Segment("foo", seg_style),
                Segment("bar", seg_style),
            ]
        )
    )
    assert surrounded == [
        Segment("hello world", seg_style, None),
        ctrl1,
        Segment("foobar", seg_style, None),
    ]
    assert surrounded[1] is ctrl1
    assert surrounded[1].control is control

    # 5. Single control and empty iterable edge cases
    assert list(Segment.simplify([ctrl1])) == [ctrl1]
    assert list(Segment.simplify([])) == []


def test_control_alignment_simplify_mixed_control_kinds() -> None:
    """Segment.simplify keeps distinct control kinds (non-empty and empty) separate from each other and text."""
    c_clear = Segment("\x1b[2J", None, _CLEAR_CONTROL)
    c_list = Segment("c_list", None, [])
    c_tuple = Segment("c_tuple", None, ())
    t1 = Segment("a")
    t2 = Segment("b")

    result = list(Segment.simplify([c_clear, c_list, t1, t2, c_tuple, c_clear]))
    assert result == [c_clear, c_list, Segment("ab"), c_tuple, c_clear]
    assert result[0] is c_clear
    assert result[1] is c_list
    assert result[3] is c_tuple
    assert result[4] is c_clear


@pytest.mark.parametrize("control", _ALL_CONTROLS)
def test_control_alignment_strip_links(control: Sequence[ControlCode]) -> None:
    """Segment.strip_links preserves all control segments untouched while stripping links on non-controls."""
    linked_style = Style(color="red", link="https://x.com")
    ctrl_linked = Segment("ctrl_link", linked_style, control)
    ctrl_null = Segment("ctrl_null", Style.null(), control)
    ctrl_plain = Segment("ctrl_plain", None, control)
    text_linked = Segment("click", linked_style, None)
    text_plain = Segment("plain", None, None)
    text_null = Segment("null", Style.null(), None)

    result = list(
        Segment.strip_links(
            [ctrl_linked, ctrl_null, ctrl_plain, text_linked, text_plain, text_null]
        )
    )
    assert result == [
        ctrl_linked,
        ctrl_null,
        ctrl_plain,
        Segment("click", Style(color="red"), None),
        text_plain,
        Segment("null", None, None),
    ]
    assert result[0] is ctrl_linked
    assert result[0].style is linked_style
    assert result[0].style.link == "https://x.com"
    assert result[0].control is control
    assert result[1] is ctrl_null
    assert result[1].style == Style.null()
    assert result[1].control is control
    assert result[2] is ctrl_plain
    assert result[2].control is control
    assert result[3].style == Style(color="red")
    assert result[3].style.link is None
    assert result[3].control is None
    assert result[4] is text_plain
    assert result[5].style is None


class _FalsyControlSequence(Sequence[ControlCode]):
    """Custom Sequence[ControlCode] whose __bool__ is always False."""

    def __init__(self, codes: Sequence[ControlCode]) -> None:
        self._codes: tuple[ControlCode, ...] = tuple(codes)

    def __bool__(self) -> bool:
        return False

    def __len__(self) -> int:
        return len(self._codes)

    @overload
    def __getitem__(self, index: int) -> ControlCode: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[ControlCode]: ...

    def __getitem__(self, index: int | slice) -> ControlCode | Sequence[ControlCode]:
        return self._codes[index]


_FALSY_EMPTY_CONTROL: Sequence[ControlCode] = _FalsyControlSequence(())
_FALSY_HOME_CONTROL: Sequence[ControlCode] = _FalsyControlSequence(
    [(ControlType.HOME,)]
)


if sys.platform == "win32":
    import rich._win32_console
    from rich._win32_console import LegacyWindowsTerm, WindowsCoordinates
    from rich._windows_renderer import legacy_windows_render

    class _StdoutStringIO(io.StringIO):
        """StringIO reporting stdout fileno so Console._write_buffer uses legacy_windows_render."""

        def fileno(self) -> int:
            return 1

    class _RecordingLegacyTerm(LegacyWindowsTerm):
        """Strictly-typed LegacyWindowsTerm recorder with zero Win32 side effects."""

        def __init__(self) -> None:
            self.calls: list[tuple[object, ...]] = []

        def write_text(self, text: str) -> None:
            self.calls.append(("write_text", text))

        def write_styled(self, text: str, style: Style) -> None:
            self.calls.append(("write_styled", text, style))

        def move_cursor_to(self, new_position: WindowsCoordinates) -> None:
            self.calls.append(("move_cursor_to", new_position))

        def erase_line(self) -> None:
            self.calls.append(("erase_line",))

        def erase_end_of_line(self) -> None:
            self.calls.append(("erase_end_of_line",))

        def erase_start_of_line(self) -> None:
            self.calls.append(("erase_start_of_line",))

        def move_cursor_up(self) -> None:
            self.calls.append(("move_cursor_up",))

        def move_cursor_down(self) -> None:
            self.calls.append(("move_cursor_down",))

        def move_cursor_forward(self) -> None:
            self.calls.append(("move_cursor_forward",))

        def move_cursor_to_column(self, column: int) -> None:
            self.calls.append(("move_cursor_to_column", column))

        def move_cursor_backward(self) -> None:
            self.calls.append(("move_cursor_backward",))

        def hide_cursor(self) -> None:
            self.calls.append(("hide_cursor",))

        def show_cursor(self) -> None:
            self.calls.append(("show_cursor",))

        def set_title(self, title: str) -> None:
            self.calls.append(("set_title", title))


@pytest.mark.skipif(sys.platform != "win32", reason="windows only")
@pytest.mark.parametrize("control", (*_ALL_CONTROLS, _FALSY_EMPTY_CONTROL))
@pytest.mark.parametrize("style", [None, Style.null(), Style(color="red", bold=True)])
@pytest.mark.parametrize("text", ["SECRET", "你好🚀", ""])
def test_legacy_windows_render_control_segments_do_not_leak_text(
    control: Sequence[ControlCode], style: Style | None, text: str
) -> None:
    """legacy_windows_render never calls write_text or write_styled for empty-sequence controls."""
    if sys.platform == "win32":
        term = _RecordingLegacyTerm()
        seg = Segment(text, style, control)
        assert seg.is_control is True

        legacy_windows_render([seg], term)
        assert term.calls == []

        # Single-use generator iterable also emits zero Win32 calls
        legacy_windows_render((s for s in (seg,)), term)
        assert term.calls == []

        # Public Control() / Control.move(0, 0) empty-sequence controls are also silent no-ops
        legacy_windows_render([Control().segment, Control.move(0, 0).segment], term)
        assert term.calls == []


@pytest.mark.skipif(sys.platform != "win32", reason="windows only")
@pytest.mark.parametrize("control", [(), [], _FALSY_EMPTY_CONTROL])
def test_legacy_windows_render_mixed_controls_and_normal_segments(
    control: Sequence[ControlCode],
) -> None:
    """legacy_windows_render skips empty-sequence controls while executing ControlTypes and rendering text."""
    if sys.platform == "win32":
        cyan_bold = Style(color="cyan", bold=True)
        red = Style(color="red")
        term = _RecordingLegacyTerm()

        buffer = [
            Segment("SECRET_LEAD", None, control),
            Segment("hello", None, None),
            Segment("SECRET_STYLED", red, control),
            Segment("你好🚀👩\u200d🔧", cyan_bold, None),
            Segment("SECRET_FALSY_NONEMPTY", red, _FALSY_HOME_CONTROL),
            Segment(
                "SECRET_CTRL_TEXT",
                red,
                [
                    (ControlType.HOME,),
                    (ControlType.CURSOR_MOVE_TO, 5, 3),
                    (ControlType.CURSOR_UP, 1),
                    (ControlType.CURSOR_DOWN, 1),
                    (ControlType.CURSOR_FORWARD, 1),
                    (ControlType.CURSOR_BACKWARD, 1),
                    (ControlType.CURSOR_MOVE_TO_COLUMN, 4),
                    (ControlType.HIDE_CURSOR,),
                    (ControlType.SHOW_CURSOR,),
                    (ControlType.CARRIAGE_RETURN,),
                    (ControlType.ERASE_IN_LINE, 0),
                    (ControlType.ERASE_IN_LINE, 1),
                    (ControlType.ERASE_IN_LINE, 2),
                    (ControlType.SET_WINDOW_TITLE, "Rich Test"),
                ],
            ),
            Segment("world", Style.null(), None),
            Segment("SECRET_END", cyan_bold, control),
        ]
        legacy_windows_render(buffer, term)

        assert term.calls == [
            ("write_text", "hello"),
            ("write_styled", "你好🚀👩\u200d🔧", cyan_bold),
            ("move_cursor_to", WindowsCoordinates(row=0, col=0)),
            ("move_cursor_to", WindowsCoordinates(row=0, col=0)),
            ("move_cursor_to", WindowsCoordinates(row=2, col=4)),
            ("move_cursor_up",),
            ("move_cursor_down",),
            ("move_cursor_forward",),
            ("move_cursor_backward",),
            ("move_cursor_to_column", 3),
            ("hide_cursor",),
            ("show_cursor",),
            ("write_text", "\r"),
            ("erase_end_of_line",),
            ("erase_start_of_line",),
            ("erase_line",),
            ("set_title", "Rich Test"),
            ("write_text", "world"),
        ]

        # Positive control: identical text with control=None IS rendered normally
        positive_term = _RecordingLegacyTerm()
        legacy_windows_render(
            [Segment("SECRET", None, None), Segment("SECRET", red, None)], positive_term
        )
        assert positive_term.calls == [
            ("write_text", "SECRET"),
            ("write_styled", "SECRET", red),
        ]


@pytest.mark.skipif(sys.platform != "win32", reason="windows only")
@pytest.mark.parametrize("no_color", [False, True])
def test_legacy_windows_console_end_to_end(
    monkeypatch: pytest.MonkeyPatch, no_color: bool
) -> None:
    """Console(legacy_windows=True) never leaks empty-sequence controls through _write_buffer / remove_color."""
    if sys.platform == "win32":
        created_terms: list[_RecordingLegacyTerm] = []

        def _make_term(file: IO[str]) -> _RecordingLegacyTerm:
            del file
            term = _RecordingLegacyTerm()
            created_terms.append(term)
            return term

        monkeypatch.setattr(rich._win32_console, "LegacyWindowsTerm", _make_term)

        stream = _StdoutStringIO()
        console = Console(
            file=stream,
            width=40,
            legacy_windows=True,
            force_terminal=True,
            force_jupyter=False,
            color_system="windows",
            no_color=no_color,
            _environ={},
        )
        assert console.legacy_windows is True

        red_bold = Style(color="red", bold=True)
        console.print(
            Segments(
                [
                    Segment("SECRET_TUPLE", None, ()),
                    Segment("SECRET_LIST", red_bold, []),
                    Segment("SECRET_FALSY", red_bold, _FALSY_EMPTY_CONTROL),
                    Control().segment,
                    Control.home().segment,
                    Segment("visible 你好🚀", red_bold, None),
                ]
            ),
            end="",
        )
        assert stream.getvalue() == ""
        assert len(created_terms) == 1
        expected_style = red_bold.without_color if no_color else red_bold
        assert created_terms[0].calls == [
            ("move_cursor_to", WindowsCoordinates(row=0, col=0)),
            ("write_styled", "visible 你好🚀", expected_style),
        ]

        # Real production path: Console.control(Control()) (e.g. LiveRender.restore_cursor) is a silent no-op
        console.control(Control())
        assert stream.getvalue() == ""
        assert len(created_terms) == 2
        assert created_terms[1].calls == []


@pytest.mark.parametrize(
    "control", (*_ALL_CONTROLS, _FALSY_EMPTY_CONTROL, _FALSY_HOME_CONTROL)
)
@pytest.mark.parametrize(
    "style",
    [
        None,
        Style.null(),
        Style(link="https://evil.example"),
        Style(color="red", bold=True, link="https://evil.example"),
    ],
)
@pytest.mark.parametrize("text", ["SECRET", "<script>SECRET</script>", "你好🚀", ""])
def test_jupyter_render_segments_control_segments_do_not_leak(
    control: Sequence[ControlCode], style: Style | None, text: str
) -> None:
    """rich.jupyter._render_segments skips empty-sequence and non-empty control segments."""
    seg = Segment(text, style, control)
    assert seg.is_control is True

    html = _render_segments([seg])
    assert html == JUPYTER_HTML_FORMAT.format(code="")
    assert "SECRET" not in html
    assert "https://evil.example" not in html

    # Single-use generator iterable also produces empty HTML
    assert _render_segments((s for s in (seg,))) == JUPYTER_HTML_FORMAT.format(code="")

    # Public Control() / Control.move(0, 0) also produce empty HTML
    assert _render_segments(
        [Control().segment, Control.move(0, 0).segment]
    ) == JUPYTER_HTML_FORMAT.format(code="")


@pytest.mark.parametrize(
    "control", (*_ALL_CONTROLS, _FALSY_EMPTY_CONTROL, _FALSY_HOME_CONTROL)
)
def test_jupyter_render_segments_mixed_controls_and_normal_segments(
    control: Sequence[ControlCode],
) -> None:
    """_render_segments skips all control segments while rendering escaped, styled, CJK, emoji, and linked text."""
    cyan_bold = Style(color="cyan", bold=True)
    linked_green = Style(color="green", link="https://example.com")
    evil_style = Style(color="red", link="https://evil.example")

    normal_segments = [
        Segment("a < b & c > d", None, None),
        Segment("你好🚀👩\u200d🔧", cyan_bold, None),
        Segment("click", linked_green, None),
    ]
    mixed_segments = [
        Segment("SECRET_LEAD", None, control),
        normal_segments[0],
        Segment("SECRET_MID", evil_style, control),
        normal_segments[1],
        Segment("SECRET_CTRL", None, _CLEAR_CONTROL),
        normal_segments[2],
        Segment("SECRET_END", cyan_bold, control),
    ]

    baseline = _render_segments(normal_segments)
    html = _render_segments(mixed_segments)
    assert html == baseline
    assert "SECRET_LEAD" not in html
    assert "SECRET_MID" not in html
    assert "SECRET_CTRL" not in html
    assert "SECRET_END" not in html
    assert "https://evil.example" not in html
    assert "a &lt; b &amp; c &gt; d" in html
    assert "你好🚀👩\u200d🔧" in html
    assert 'href="https://example.com"' in html
    assert "click" in html

    # Consecutive controls and leading control before same-style plain text never merge or leak
    red = Style(color="red")
    consecutive = _render_segments(
        [
            Segment("SECRET_1", None, ()),
            Segment("SECRET_2", None, []),
            Segment("SECRET_3", red, control),
            Segment("visible", None, None),
        ]
    )
    assert consecutive == _render_segments([Segment("visible", None, None)])
    assert "SECRET_" not in consecutive

    # Adjacent same-style text around empty-sequence control matches non-empty control oracle
    surrounded = _render_segments(
        [Segment("foo", red), Segment("SECRET", red, control), Segment("bar", red)]
    )
    surrounded_oracle = _render_segments(
        [
            Segment("foo", red),
            Segment("SECRET", red, _CLEAR_CONTROL),
            Segment("bar", red),
        ]
    )
    assert surrounded == surrounded_oracle
    assert "SECRET" not in surrounded
    assert "foo" in surrounded
    assert "bar" in surrounded

    # Positive control: control=None text IS rendered in Jupyter HTML
    assert "SECRET" in _render_segments([Segment("SECRET", None, None)])


def test_jupyter_mixin_and_console_force_jupyter_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JupyterMixin._repr_mimebundle_ and Console(force_jupyter=True) never leak empty-sequence control text."""
    green = Style(color="green")
    red = Style(color="red")

    class _MixedControlRenderable(JupyterMixin):
        def __init__(self, segments: Sequence[Segment]) -> None:
            self._segments = list(segments)

        def __rich_console__(
            self, console: Console, options: ConsoleOptions
        ) -> RenderResult:
            yield from self._segments

    jupyter_console = Console(
        file=io.StringIO(),
        width=40,
        force_jupyter=True,
        _environ={},
    )
    assert jupyter_console.is_jupyter is True
    assert jupyter_console.is_terminal is False
    monkeypatch.setattr(rich.jupyter, "get_console", lambda: jupyter_console)

    visible_seg = Segment("visible 你好🚀", green, None)
    control_and_visible = [
        Segment("SECRET_TUPLE", None, ()),
        Segment("SECRET_LIST", None, []),
        Segment("SECRET_FALSY", None, _FALSY_EMPTY_CONTROL),
        Segment("SECRET_NULL_STYLE", Style.null(), ()),
        Control().segment,
        Segment("SECRET_CLEAR", None, _CLEAR_CONTROL),
        visible_seg,
    ]

    # 1. JupyterMixin._repr_mimebundle_ end-to-end (HTML, plain text, and include/exclude filters)
    renderable = _MixedControlRenderable(control_and_visible)
    bundle = renderable._repr_mimebundle_(include=[], exclude=[])
    baseline_bundle = _MixedControlRenderable([visible_seg])._repr_mimebundle_(
        include=[], exclude=[]
    )
    assert bundle["text/html"] == baseline_bundle["text/html"]
    assert bundle["text/plain"] == baseline_bundle["text/plain"]
    assert renderable._repr_mimebundle_(include=["text/html"], exclude=[]) == {
        "text/html": baseline_bundle["text/html"]
    }
    for secret in (
        "SECRET_TUPLE",
        "SECRET_LIST",
        "SECRET_FALSY",
        "SECRET_NULL_STYLE",
        "SECRET_CLEAR",
    ):
        assert secret not in bundle["text/html"]
        assert secret not in bundle["text/plain"]
    assert "visible 你好🚀" in bundle["text/html"]
    assert "visible 你好🚀" in bundle["text/plain"]

    # Styled empty-sequence control also never leaks into text/html or text/plain
    styled_ctrl_bundle = _MixedControlRenderable(
        [Segment("SECRET_STYLED", red, ()), visible_seg]
    )._repr_mimebundle_(include=[], exclude=[])
    styled_oracle_bundle = _MixedControlRenderable(
        [Segment("SECRET_STYLED", red, _CLEAR_CONTROL), visible_seg]
    )._repr_mimebundle_(include=[], exclude=[])
    assert styled_ctrl_bundle["text/html"] == baseline_bundle["text/html"]
    assert "SECRET_STYLED" not in styled_ctrl_bundle["text/html"]
    assert styled_ctrl_bundle["text/plain"] == baseline_bundle["text/plain"]
    assert styled_ctrl_bundle["text/plain"] == styled_oracle_bundle["text/plain"]
    assert "SECRET_STYLED" not in styled_ctrl_bundle["text/plain"]

    # 2. Console(force_jupyter=True).print(...) and .control(Control()) end-to-end through rich.jupyter.display
    captured: list[JupyterRenderable] = []

    def _capture_display(renderable: JupyterRenderable) -> None:
        captured.append(renderable)

    fake_ipython = types.ModuleType("IPython")
    fake_display = types.ModuleType("IPython.display")
    setattr(fake_display, "display", _capture_display)
    setattr(fake_ipython, "display", fake_display)
    monkeypatch.setitem(sys.modules, "IPython", fake_ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", fake_display)

    jupyter_console.print(Segments(control_and_visible), end="")
    jupyter_console.print(Segments([visible_seg]), end="")
    jupyter_console.print(
        Segments([Segment("SECRET_STYLED", red, []), visible_seg]), end=""
    )
    jupyter_console.control(Control())

    assert len(captured) == 4
    got_controls, got_baseline, got_styled_ctrl, got_empty_control = captured
    assert got_controls.html == got_baseline.html
    assert got_controls.text == got_baseline.text
    assert got_controls._repr_mimebundle_(include=["text/html"], exclude=[]) == {
        "text/html": got_baseline.html
    }
    for secret in (
        "SECRET_TUPLE",
        "SECRET_LIST",
        "SECRET_FALSY",
        "SECRET_NULL_STYLE",
        "SECRET_CLEAR",
    ):
        assert secret not in got_controls.html
        assert secret not in got_controls.text
    assert "visible 你好🚀" in got_controls.html
    assert got_styled_ctrl.html == got_baseline.html
    assert got_styled_ctrl.text == got_baseline.text
    assert "SECRET_STYLED" not in got_styled_ctrl.html
    assert "SECRET_STYLED" not in got_styled_ctrl.text
    assert got_empty_control.html == JUPYTER_HTML_FORMAT.format(code="")
    assert got_empty_control.text == ""


_AUDIT_6B_CONTROL_CASES: tuple[tuple[Sequence[ControlCode], str], ...] = (
    ((), "()"),
    (((ControlType.HOME,),), "((<ControlType.HOME: 3>,),)"),
    (
        ((ControlType.HOME,), (ControlType.CLEAR,)),
        "((<ControlType.HOME: 3>,), (<ControlType.CLEAR: 4>,))",
    ),
    (
        ((ControlType.HOME,), (ControlType.CLEAR,), (ControlType.BELL,)),
        "((<ControlType.HOME: 3>,), (<ControlType.CLEAR: 4>,), (<ControlType.BELL: 1>,))",
    ),
    (
        ((ControlType.HOME,), (ControlType.CLEAR,), (ControlType.CLEAR,)),
        "((<ControlType.HOME: 3>,), (<ControlType.CLEAR: 4>,), (<ControlType.CLEAR: 4>,))",
    ),
    (
        (
            (ControlType.HOME,),
            (ControlType.CLEAR,),
            (ControlType.BELL,),
            (ControlType.SHOW_CURSOR,),
        ),
        "((<ControlType.HOME: 3>,), (<ControlType.CLEAR: 4>,), (<ControlType.BELL: 1>,), (<ControlType.SHOW_CURSOR: 5>,))",
    ),
    ([], "[]"),
    ([(ControlType.HOME,)], "[(<ControlType.HOME: 3>,)]"),
)


@pytest.mark.parametrize("style", [None, Style(bold=True)])
@pytest.mark.parametrize("control,expected_control_repr", _AUDIT_6B_CONTROL_CASES)
def test_segment_repr_and_pretty_repr_all_control_sequences(
    style: Style | None,
    control: Sequence[ControlCode],
    expected_control_repr: str,
) -> None:
    """Issue 6B: repr() and pretty_repr() handle tuple/list control payloads of every length without crashing or mangling."""
    seg = Segment("x", style, control)
    expected = f"Segment('x', {style!r}, {expected_control_repr})"

    assert repr(seg) == expected
    assert pretty_repr(seg, max_width=240) == expected

    # Multi-line wrapped pretty_repr and Console.print must also succeed without crashing or leaking '='
    wrapped = pretty_repr(seg, max_width=20)
    assert "None=" not in wrapped
    assert "=<" not in wrapped
    assert "<ControlType." in wrapped if control else expected_control_repr in wrapped

    expanded = pretty_repr(seg, expand_all=True)
    assert "None=" not in expanded
    assert "=<" not in expanded

    out = io.StringIO()
    console = Console(
        file=out,
        width=240,
        force_terminal=False,
        color_system=None,
        _environ={},
    )
    console.print(seg)
    assert out.getvalue() == f"{expected}\n"


def test_segment_repr_and_pretty_repr_without_control() -> None:
    """Non-control Segment repr() and pretty_repr() remain concise and unchanged."""
    plain = Segment("x")
    assert repr(plain) == "Segment('x')"
    assert pretty_repr(plain) == "Segment('x')"

    styled = Segment("x", Style(bold=True))
    assert repr(styled) == "Segment('x', Style(bold=True))"
    assert pretty_repr(styled) == "Segment('x', Style(bold=True))"


class _ControlTupleSubclass(tuple[ControlCode, ...]):
    """Tuple subclass for testing Segment repr()/pretty_repr() with custom tuple controls."""


class _ControlNamedTuple(NamedTuple):
    first: ControlCode
    second: ControlCode


def test_segment_repr_and_pretty_repr_parameterized_depth_and_subclasses() -> None:
    """Issue 6B: parameterized ControlCode tuples, depth/length limits, indent guides, tuple/Segment subclasses."""
    # Parameterized ControlCode tuples (2-tuple and 3-tuple codes inside 1-tuple and 2-tuple control payloads)
    move_1 = Segment("x", None, ((ControlType.CURSOR_MOVE_TO, 1, 2),))
    expected_move_1 = "Segment('x', None, ((<ControlType.CURSOR_MOVE_TO: 14>, 1, 2),))"
    assert repr(move_1) == expected_move_1
    assert pretty_repr(move_1, max_width=240) == expected_move_1

    title_2 = Segment(
        "x",
        Style(bold=True),
        ((ControlType.SET_WINDOW_TITLE, "hi"), (ControlType.HOME,)),
    )
    expected_title_2 = (
        "Segment('x', Style(bold=True), "
        "((<ControlType.SET_WINDOW_TITLE: 16>, 'hi'), (<ControlType.HOME: 3>,)))"
    )
    assert repr(title_2) == expected_title_2
    assert pretty_repr(title_2, max_width=240) == expected_title_2

    # Exact multi-line expand_all formatting for 1-tuple control preserves trailing commas without key=val mangling
    one_tuple_seg = Segment("x", None, ((ControlType.HOME,),))
    assert pretty_repr(one_tuple_seg, expand_all=True) == (
        "Segment(\n"
        "    'x',\n"
        "    None,\n"
        "    (\n"
        "        (\n"
        "            <ControlType.HOME: 3>,\n"
        "        ),\n"
        "    )\n"
        ")"
    )

    # max_depth, max_length, max_string, and Pretty(..., indent_guides=True) never crash or emit None=
    three_seg = Segment(
        "hello",
        Style(bold=True),
        ((ControlType.HOME,), (ControlType.CLEAR,), (ControlType.BELL,)),
    )
    assert pretty_repr(three_seg, max_depth=0) == "Segment(...)"
    assert pretty_repr(three_seg, max_depth=1) == "Segment('hello', Style(...), (...))"
    assert (
        pretty_repr(three_seg, max_depth=2, max_width=240)
        == "Segment('hello', Style(bold=True), ((...), (...), (...)))"
    )
    assert (
        pretty_repr(three_seg, max_length=1, max_width=240)
        == "Segment('hello', Style(bold=True), ((<ControlType.HOME: 3>,), ... +2))"
    )
    assert (
        pretty_repr(Segment("hello", None, ()), max_string=2)
        == "Segment('he'+3, None, ())"
    )

    guide_buf = io.StringIO()
    guide_con = Console(
        file=guide_buf,
        width=20,
        force_terminal=False,
        color_system=None,
        _environ={},
    )
    guide_con.print(Pretty(three_seg, indent_guides=True))
    guide_out = guide_buf.getvalue()
    assert "None=" not in guide_out
    assert "=<" not in guide_out
    assert "│" in guide_out

    # Custom tuple subclasses and Segment subclasses
    empty_sub_tuple = Segment("x", None, _ControlTupleSubclass())
    assert repr(empty_sub_tuple) == "Segment('x', None, ())"
    assert pretty_repr(empty_sub_tuple) == "Segment('x', None, ())"

    nt_ctrl = Segment(
        "x",
        None,
        _ControlNamedTuple((ControlType.HOME,), (ControlType.CLEAR,)),
    )
    expected_nt = (
        "Segment('x', None, "
        "_ControlNamedTuple(first=(<ControlType.HOME: 3>,), second=(<ControlType.CLEAR: 4>,)))"
    )
    assert repr(nt_ctrl) == expected_nt
    assert pretty_repr(nt_ctrl, max_width=240) == expected_nt

    sub_seg = SubSegment("x", Style(bold=True), ())
    assert repr(sub_seg) == "SubSegment('x', Style(bold=True), ())"
    assert pretty_repr(sub_seg) == "SubSegment('x', Style(bold=True), ())"


def test_set_shape_crops_height_ascii_cjk_and_emoji() -> None:
    """Segment.set_shape crops lines to height and adjusts only the retained lines."""
    pad_style = Style(bgcolor="blue")
    lines: list[list[Segment]] = [
        [Segment("a")],
        [Segment("你好世界")],
        [Segment("a\u2764\ufe0fb")],
        [Segment("👩\u200d🔧x")],
        [Segment("hello world")],
    ]
    snapshot = [line[:] for line in lines]

    cropped = Segment.set_shape(lines, width=4, height=2, style=pad_style)
    assert cropped == [
        [Segment("a"), Segment("   ", pad_style)],
        [Segment("你好")],
    ]
    assert Segment.get_shape(cropped) == (4, 2)
    assert lines == snapshot

    # Cropping mid-wide-grapheme on retained lines while dropping trailing lines
    odd_width = Segment.set_shape(
        [
            [Segment("你好")],
            [Segment("ab\u2764\ufe0fc")],
            [Segment("👩\u200d🔧")],
            [Segment("dropped")],
        ],
        width=3,
        height=2,
    )
    assert odd_width == [
        [Segment("你 ")],
        [Segment("ab ")],
    ]
    assert Segment.get_shape(odd_width) == (3, 2)

    # Single-line height crop with new_lines=True adds no blank lines
    cropped_one = Segment.set_shape(
        lines, width=3, height=1, style=pad_style, new_lines=True
    )
    assert cropped_one == [[Segment("a"), Segment("  ", pad_style)]]

    # height=None keeps all lines and adjusts each to width
    unchanged_height = Segment.set_shape(lines, width=4, height=None, style=pad_style)
    assert len(unchanged_height) == 5
    assert Segment.get_shape(unchanged_height) == (4, 5)
    assert unchanged_height == [
        [Segment("a"), Segment("   ", pad_style)],
        [Segment("你好")],
        [Segment("a\u2764\ufe0fb")],
        [Segment("👩\u200d🔧x"), Segment(" ", pad_style)],
        [Segment("hell")],
    ]


@pytest.mark.parametrize("height", [0, -1, -5])
@pytest.mark.parametrize("new_lines", [False, True])
def test_set_shape_zero_and_negative_height_returns_empty(
    height: int, new_lines: bool
) -> None:
    """Explicit height <= 0 returns an empty list rather than keeping lines or slicing from the end."""
    style = Style(bgcolor="green")
    lines: list[list[Segment]] = [
        [Segment("你好")],
        [Segment("👩\u200d🔧")],
        [Segment("ascii")],
        [Control.home().segment, Segment("ctrl")],
    ]
    result = Segment.set_shape(
        lines, width=4, height=height, style=style, new_lines=new_lines
    )
    assert result == []
    assert Segment.get_shape(result) == (0, 0)

    # Empty input with height <= 0 also returns []
    assert (
        Segment.set_shape([], width=4, height=height, style=style, new_lines=new_lines)
        == []
    )


def test_set_shape_padding_style_new_lines_and_zero_width() -> None:
    """Segment.set_shape handles height padding, new_lines, empty input, and width <= 0 cleanly."""
    pad_style = Style(color="white", bgcolor="blue")

    # Height padding with new_lines=True and style
    padded = Segment.set_shape(
        [[Segment("你")]], width=4, height=3, style=pad_style, new_lines=True
    )
    assert padded == [
        [Segment("你"), Segment("  ", pad_style)],
        [Segment("    \n", pad_style)],
        [Segment("    \n", pad_style)],
    ]

    # Empty input padded to positive height
    from_empty = Segment.set_shape([], width=3, height=2, style=pad_style)
    assert from_empty == [
        [Segment("   ", pad_style)],
        [Segment("   ", pad_style)],
    ]
    assert Segment.get_shape(from_empty) == (3, 2)

    # width=0 with height cropping matches adjust_line_length(..., 0)
    zero_w_cropped = Segment.set_shape(
        [[Segment("你好")], [Segment("🚀")], [Segment("abc")]], width=0, height=2
    )
    assert zero_w_cropped == [
        Segment.adjust_line_length([Segment("你好")], 0),
        Segment.adjust_line_length([Segment("🚀")], 0),
    ]
    assert zero_w_cropped == [[Segment("")], [Segment("")]]
    assert Segment.get_shape(zero_w_cropped) == (0, 2)

    # width=0 with height padding (new_lines=False and new_lines=True)
    zero_w_padded = Segment.set_shape(
        [[Segment("你好")]], width=0, height=3, style=pad_style
    )
    assert zero_w_padded == [
        [Segment("")],
        [Segment("", pad_style)],
        [Segment("", pad_style)],
    ]
    assert Segment.get_shape(zero_w_padded) == (0, 3)

    zero_w_padded_nl = Segment.set_shape(
        [[Segment("你好")]], width=0, height=3, style=pad_style, new_lines=True
    )
    assert zero_w_padded_nl == [
        [Segment("")],
        [Segment("\n", pad_style)],
        [Segment("\n", pad_style)],
    ]

    assert Segment.set_shape([[Segment("你好")]], width=0, height=0) == []


def test_set_shape_control_segments_and_subclass() -> None:
    """Segment.set_shape preserves controls on retained lines, drops cropped lines, and keeps SubSegment."""
    home = Control.home().segment
    empty_ctrl = Segment("ignored", None, ())
    style = Style(color="yellow")

    lines: list[list[Segment]] = [
        [home, Segment("你好世界")],
        [empty_ctrl, Segment("ab")],
        [home, Segment("dropped")],
    ]
    cropped = Segment.set_shape(lines, width=4, height=2, style=style)
    assert cropped == [
        [home, Segment("你好")],
        [empty_ctrl, Segment("ab"), Segment("  ", style)],
    ]
    assert cropped[0][0] is home
    assert cropped[1][0] is empty_ctrl
    assert Segment.get_shape(cropped) == (4, 2)

    # Control-only lines with height=0 return []
    assert Segment.set_shape([[home], [empty_ctrl]], width=4, height=0) == []

    # SubSegment preservation across cropping and padding
    sub_cropped = SubSegment.set_shape(
        [[SubSegment("你好世界")], [SubSegment("a")], [SubSegment("drop")]],
        width=4,
        height=2,
        style=style,
    )
    assert sub_cropped == [
        [SubSegment("你好")],
        [SubSegment("a"), SubSegment("   ", style)],
    ]
    assert all(type(seg) is SubSegment for line in sub_cropped for seg in line)

    sub_padded = SubSegment.set_shape(
        [[SubSegment("a")]], width=3, height=2, style=style
    )
    assert sub_padded == [
        [SubSegment("a"), SubSegment("  ", style)],
        [SubSegment("   ", style)],
    ]
    assert all(type(seg) is SubSegment for line in sub_padded for seg in line)


def test_screen_crops_excess_height_via_set_shape() -> None:
    """Screen enforces width x height cropping via Segment.set_shape even when render_lines does not crop."""

    class _UncroppedLinesConsole(Console):
        def render_lines(
            self,
            renderable: RenderableType,
            options: ConsoleOptions | None = None,
            *,
            style: Style | None = None,
            pad: bool = True,
            new_lines: bool = False,
        ) -> list[list[Segment]]:
            render_options = (options or self.options).update(height=None)
            return super().render_lines(
                renderable,
                render_options,
                style=style,
                pad=pad,
                new_lines=new_lines,
            )

    content = "你好\n👩\u200d🔧x\nline3\nline4\nline5"
    screen = Screen(content, style="on blue")

    # Standard Console with CJK/emoji content crops to height=2 and pads/crops width=4
    std_console = Console(
        file=io.StringIO(),
        width=4,
        height=2,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    std_segments = list(std_console.render(screen, std_console.options))
    assert "".join(seg.text for seg in std_segments) == "你好\n👩\u200d🔧x "

    # Console subclass whose render_lines ignores options.height relies on Segment.set_shape
    uncropped_console = _UncroppedLinesConsole(
        file=io.StringIO(),
        width=4,
        height=2,
        color_system=None,
        legacy_windows=False,
        _environ={},
    )
    cropped_segments = list(uncropped_console.render(screen, uncropped_console.options))
    assert "".join(seg.text for seg in cropped_segments) == "你好\n👩\u200d🔧x "

    # Screen with height=0 produces no segments even when render_lines returns all lines
    zero_height_options = uncropped_console.options.copy()
    zero_height_options.size = ConsoleDimensions(4, 0)
    zero_segments = list(uncropped_console.render(screen, zero_height_options))
    assert zero_segments == []


class _ForcedSlowSegment(Segment):
    """Segment subclass overriding adjust_line_length to force legacy delegation."""

    @classmethod
    def adjust_line_length(
        cls,
        line: list[Segment],
        length: int,
        style: Style | None = None,
        pad: bool = True,
    ) -> list[Segment]:
        return super().adjust_line_length(line, length, style=style, pad=pad)


def _segments_as_tuples(
    lines: Iterable[list[Segment]],
) -> list[list[tuple[str, Style | None, Sequence[ControlCode] | None]]]:
    return [[(seg.text, seg.style, seg.control) for seg in line] for line in lines]


def _make_split_and_crop_streams() -> list[list[Segment]]:
    red = Style(color="red")
    cyan = Style(color="cyan")
    dim = Style(dim=True)
    link_style = Style(link="https://example.com")
    ctrl_nl = Segment("\n", None, [(ControlType.HOME,)])
    ctrl_empty_nl = Segment("a\nb", dim, ())
    return [
        [],
        [Segment("")],
        [Segment("", red)],
        [Segment("\n", red)],
        [Segment("\n\n", red)],
        [Segment("a\n\nb\n", cyan)],
        [
            Segment("│", cyan),
            Segment("hello", link_style),
            Segment("│", cyan),
            Segment("\n"),
            Segment("┏━━┳━━┓", red),
            Segment("\n", red),
            Segment("你好", cyan),
            Segment("🚀"),
            Segment("👩\u200d🔧"),
            Segment("\n"),
            Segment("a\u2764\ufe0fb"),
            Segment("e\u0301x"),
            Segment("เป็นเกม"),
        ],
        [
            ctrl_nl,
            Segment("中文\n🚀\n│", cyan),
            ctrl_empty_nl,
            Segment("┏━━┓\n\nend", red),
        ],
        [
            Segment("a\x00b"),
            Segment("\x00"),
            Segment("\t"),
            Segment("\n"),
            ctrl_nl,
            Segment("│"),
            Segment("x"),
        ],
    ]


@pytest.mark.parametrize("length", (-2, 0, 1, 2, 3, 5, 10))
@pytest.mark.parametrize("pad", (False, True))
@pytest.mark.parametrize("include_new_lines", (False, True))
@pytest.mark.parametrize("style", (None, Style(bgcolor="blue")))
def test_split_and_crop_lines_single_pass_parity_with_legacy_path(
    length: int,
    pad: bool,
    include_new_lines: bool,
    style: Style | None,
) -> None:
    """Single-pass Segment.split_and_crop_lines matches legacy adjust_line_length delegation."""
    for stream in _make_split_and_crop_streams():
        fast_lines = list(
            Segment.split_and_crop_lines(
                stream,
                length,
                style=style,
                pad=pad,
                include_new_lines=include_new_lines,
            )
        )
        slow_stream: list[Segment] = [
            _ForcedSlowSegment(s.text, s.style, s.control) for s in stream
        ]
        slow_lines = list(
            _ForcedSlowSegment.split_and_crop_lines(
                slow_stream,
                length,
                style=style,
                pad=pad,
                include_new_lines=include_new_lines,
            )
        )
        sub_stream: list[Segment] = [
            SubSegment(s.text, s.style, s.control) for s in stream
        ]
        sub_lines = list(
            SubSegment.split_and_crop_lines(
                sub_stream,
                length,
                style=style,
                pad=pad,
                include_new_lines=include_new_lines,
            )
        )

        assert _segments_as_tuples(fast_lines) == _segments_as_tuples(slow_lines)
        assert _segments_as_tuples(sub_lines) == _segments_as_tuples(slow_lines)
        assert all(type(seg) is Segment for line in fast_lines for seg in line)
        assert all(type(seg) is SubSegment for line in sub_lines for seg in line)


def test_split_and_crop_lines_caller_mutation_does_not_corrupt_subsequent_lines() -> (
    None
):
    """Mutating yielded line lists in-place never affects subsequent lines."""
    stream = [
        Segment("│"),
        Segment("abc"),
        Segment("\n"),
        Segment("de\nfghij\n"),
        Segment("│"),
        Segment("你好"),
        Segment("\n"),
        Segment("tail"),
    ]
    baseline = list(Segment.split_and_crop_lines(stream, 5, pad=True))

    observed: list[list[Segment]] = []
    for yielded_line in Segment.split_and_crop_lines(stream, 5, pad=True):
        observed.append(list(yielded_line))
        yielded_line.append(Segment("MUTATED"))
        yielded_line.clear()

    assert observed == baseline
    assert all(seg.text != "MUTATED" for line in observed for seg in line)


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_split_and_crop_lines_and_adjust_line_length_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch,
    unicode_version: str,
) -> None:
    """All 21 Unicode versions stay 100% consistent across split_and_crop_lines and adjust_line_length."""
    assert len(VERSIONS) == 21
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)

    stream = [
        Segment("│"),
        Segment("🚀"),
        Segment("\u261d\U0001f3fd"),
        Segment("\n"),
        Segment("\u2600\ufe0f"),
        Segment("🇨🇳"),
        Segment("│"),
        Segment("\n"),
        Segment("🚀\n\u261d\U0001f3fd\n\u2600\ufe0f\n🇨🇳\n│\n┏━━┓"),
    ]
    slow_stream: list[Segment] = [
        _ForcedSlowSegment(s.text, s.style, s.control) for s in stream
    ]
    pad_style = Style(bgcolor="blue")

    for length in (0, 1, 2, 3, 4):
        for pad in (False, True):
            for include_new_lines in (False, True):
                fast_lines = list(
                    Segment.split_and_crop_lines(
                        stream,
                        length,
                        style=pad_style,
                        pad=pad,
                        include_new_lines=include_new_lines,
                    )
                )
                slow_lines = list(
                    _ForcedSlowSegment.split_and_crop_lines(
                        slow_stream,
                        length,
                        style=pad_style,
                        pad=pad,
                        include_new_lines=include_new_lines,
                    )
                )
                assert _segments_as_tuples(fast_lines) == _segments_as_tuples(
                    slow_lines
                )
                if pad and not include_new_lines:
                    for line in fast_lines:
                        assert Segment.get_line_length(line) == length

        for sample_line in (
            [Segment("🚀"), Segment("\u261d\U0001f3fd")],
            [Segment("\u2600\ufe0f"), Segment("🇨🇳"), Segment("│")],
            [Segment("┏━━┓"), Segment("🚀")],
        ):
            adjusted = Segment.adjust_line_length(
                sample_line, length, style=pad_style, pad=True
            )
            assert Segment.get_line_length(adjusted) == length
            assert (
                sum(cell_len(seg.text, unicode_version) for seg in adjusted) == length
            )


def test_pure_ascii_and_box_drawing_skip_resolve_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure ASCII and box-drawing lines never call _resolve_version; non-ASCII resolves once per call."""
    calls: list[str] = []

    def spy_resolve(version: str) -> str:
        calls.append(version)
        return _real_resolve_version(version)

    monkeypatch.setattr(rich.segment, "_resolve_version", spy_resolve)

    box_stream = [
        Segment("┏━━┳━━┓"),
        Segment("\n"),
        Segment("│"),
        Segment("hello"),
        Segment("│"),
        Segment("\n"),
        Segment("│\n┏━━┳━━┓\nabc\n"),
        Segment("\n", None, [(ControlType.HOME,)]),
        Segment("│"),
        Segment("tail"),
    ]
    for length in (-1, 0, 1, 3, 5, 10, 20):
        for pad in (False, True):
            list(Segment.split_and_crop_lines(box_stream, length, pad=pad))
        Segment.adjust_line_length(
            [Segment("│"), Segment("hello"), Segment("│")], length
        )
        Segment.adjust_line_length([Segment("┏━━┳━━┓")], length)

    assert calls == []

    # Multi-line non-ASCII stream resolves unicode_version at most once per split_and_crop_lines call
    wide_stream = [
        Segment("🚀你好"),
        Segment("\n"),
        Segment("👩\u200d🔧世界"),
        Segment("\n"),
        Segment("中文\n🚀"),
    ]
    list(Segment.split_and_crop_lines(wide_stream, 3, pad=True))
    assert len(calls) == 1


def test_split_and_crop_lines_invokes_subclass_adjust_line_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Subclasses overriding adjust_line_length (and monkeypatches) continue to be invoked."""
    recorded_calls: list[tuple[list[Segment], int, Style | None, bool]] = []

    class _CustomAdjustSegment(Segment):
        @classmethod
        def adjust_line_length(
            cls,
            line: list[Segment],
            length: int,
            style: Style | None = None,
            pad: bool = True,
        ) -> list[Segment]:
            recorded_calls.append((list(line), length, style, pad))
            return [cls("CUSTOM")]

    class _GrandChildSegment(_CustomAdjustSegment):
        pass

    class _StaticAdjustSegment(Segment):
        @staticmethod
        def adjust_line_length(
            line: list[Segment],
            length: int,
            style: Style | None = None,
            pad: bool = True,
        ) -> list[Segment]:
            recorded_calls.append((list(line), length, style, pad))
            return [Segment("STATIC")]

    stream = [Segment("abc"), Segment("\n"), Segment("d\ne")]
    result = list(
        _CustomAdjustSegment.split_and_crop_lines(
            stream, 4, style=Style(bold=True), pad=False, include_new_lines=True
        )
    )
    assert len(recorded_calls) == 3
    assert result == [
        [_CustomAdjustSegment("CUSTOM"), _CustomAdjustSegment("\n")],
        [_CustomAdjustSegment("CUSTOM"), _CustomAdjustSegment("\n")],
        [_CustomAdjustSegment("CUSTOM")],
    ]

    recorded_calls.clear()
    grand_result = list(
        _GrandChildSegment.split_and_crop_lines(stream, 4, include_new_lines=False)
    )
    assert len(recorded_calls) == 3
    assert grand_result == [
        [_GrandChildSegment("CUSTOM")],
        [_GrandChildSegment("CUSTOM")],
        [_GrandChildSegment("CUSTOM")],
    ]

    recorded_calls.clear()
    static_result = list(
        _StaticAdjustSegment.split_and_crop_lines(stream, 4, include_new_lines=False)
    )
    assert len(recorded_calls) == 3
    assert static_result == [
        [Segment("STATIC")],
        [Segment("STATIC")],
        [Segment("STATIC")],
    ]

    # Direct monkeypatch on Segment.adjust_line_length is also respected
    patched_calls = 0

    def fake_adjust(
        line: list[Segment],
        length: int,
        style: Style | None = None,
        pad: bool = True,
    ) -> list[Segment]:
        nonlocal patched_calls
        patched_calls += 1
        return [Segment("PATCHED")]

    monkeypatch.setattr(Segment, "adjust_line_length", staticmethod(fake_adjust))
    patched_result = list(
        Segment.split_and_crop_lines(stream, 4, include_new_lines=False)
    )
    assert patched_calls == 3
    assert patched_result == [
        [Segment("PATCHED")],
        [Segment("PATCHED")],
        [Segment("PATCHED")],
    ]


def test_cross_segment_grapheme_get_line_length_and_control_barrier() -> None:
    """Cross-segment graphemes measure joined width across non-controls while controls act as barriers."""
    red = Style(color="red")
    blue = Style(color="blue")
    green = Style(color="green")
    yellow = Style(color="yellow")
    bold = Style(bold=True)

    # Repro 4 & core cross-segment grapheme cases
    assert Segment.get_line_length([Segment("⚠", red), Segment("\ufe0f")]) == 2
    assert Segment.get_line_length([Segment("👨\u200d"), Segment("👧", blue)]) == 2
    assert (
        Segment.get_line_length(
            [Segment("👨\u200d"), Segment("👧", green), Segment(" 家庭")]
        )
        == 7
    )
    assert (
        Segment.get_line_length([Segment("✌", yellow), Segment("\U0001f3fd 胜利")]) == 7
    )
    assert (
        Segment.get_line_length(
            [Segment("e", red), Segment("\u0301", blue), Segment("x")]
        )
        == 2
    )
    assert Segment.get_line_length([Segment("🇨", red), Segment("🇳", blue)]) == 2
    assert Segment.get_line_length([Segment("1", red), Segment("\ufe0f\u20e3")]) == 2
    # Padding space and box-drawing borders do NOT swallow a leading ZWJ emoji
    assert Segment.get_line_length([Segment("  "), Segment("\u200d😀", bold)]) == 4
    assert Segment.get_line_length([Segment("│"), Segment("\u200d🚀")]) == 3
    assert (
        Segment.get_line_length(
            [
                Segment("│"),
                Segment(" "),
                Segment("\u200d😀"),
                Segment(" "),
                Segment("⚠", red),
                Segment("\ufe0f"),
                Segment(" "),
                Segment("│"),
            ]
        )
        == 9
    )

    # Empty non-control segment between halves does NOT break the grapheme
    assert (
        Segment.get_line_length(
            [Segment("⚠", red), Segment("", green), Segment("\ufe0f")]
        )
        == 2
    )
    assert (
        Segment.get_line_length(
            [Segment("👨\u200d"), Segment("", green), Segment("👧", blue)]
        )
        == 2
    )

    # get_shape matches cross-segment line lengths
    assert Segment.get_shape(
        [
            [Segment("⚠", red), Segment("\ufe0f")],
            [Segment("👨\u200d"), Segment("👧", green), Segment(" 家庭")],
            [Segment("✌", yellow), Segment("\U0001f3fd 胜利")],
        ]
    ) == (7, 3)

    # Control segments (non-empty and empty sequences, empty and non-empty text) are hard barriers
    controls: tuple[Segment, ...] = (
        Control.home().segment,
        Segment("", None, [(ControlType.HOME,)]),
        Segment("ctrl", None, ()),
        Segment("", None, []),
    )
    for ctrl in controls:
        assert (
            Segment.get_line_length([Segment("⚠", red), ctrl, Segment("\ufe0f")]) == 1
        )
        assert (
            Segment.get_line_length([Segment("👨\u200d"), ctrl, Segment("👧", blue)])
            == 4
        )
        assert (
            Segment.get_line_length([Segment("✌", yellow), ctrl, Segment("\U0001f3fd")])
            == 1
        )


def test_cross_segment_grapheme_adjust_line_length_and_crop() -> None:
    """adjust_line_length and _crop_line preserve grapheme integrity and visual width across styles."""
    red = Style(color="red")
    blue = Style(color="blue")
    green = Style(color="green")
    yellow = Style(color="yellow")
    pad_style = Style(bgcolor="blue")
    ctrl = Control.home().segment

    # Repro 5: VS16 split cropped to 1 cell -> single space with base style
    vs16_line = [Segment("⚠", red), Segment("\ufe0f")]
    assert Segment.adjust_line_length(vs16_line, 1) == [Segment(" ", red)]
    assert Segment.get_line_length(Segment.adjust_line_length(vs16_line, 1)) == 1
    assert Segment.adjust_line_length(vs16_line, 2) == vs16_line
    assert Segment.adjust_line_length(vs16_line, 3, style=pad_style) == [
        Segment("⚠", red),
        Segment("\ufe0f"),
        Segment(" ", pad_style),
    ]

    # Repro 5: combining mark split cropped to 1 cell keeps "\u0301"
    combining_line = [Segment("e", red), Segment("\u0301", blue), Segment("x")]
    assert Segment.adjust_line_length(combining_line, 1) == [
        Segment("e", red),
        Segment("\u0301", blue),
    ]
    assert Segment.adjust_line_length(combining_line, 2) == combining_line

    # Repro 2: ZWJ split with CJK keeps full text at width 7 and crops accurately below 7
    zwj_line = [Segment("👨\u200d"), Segment("👧", green), Segment(" 家庭")]
    assert Segment.adjust_line_length(zwj_line, 7) == zwj_line
    assert Segment.adjust_line_length(zwj_line, 5) == [
        Segment("👨\u200d"),
        Segment("👧", green),
        Segment(" 家"),
    ]
    assert Segment.adjust_line_length(zwj_line, 4) == [
        Segment("👨\u200d"),
        Segment("👧", green),
        Segment("  "),
    ]
    assert Segment.adjust_line_length(zwj_line, 2) == [
        Segment("👨\u200d"),
        Segment("👧", green),
    ]
    assert Segment.adjust_line_length(zwj_line, 1) == [Segment(" ")]

    # Repro 3: skin-tone modifier split
    skin_line = [Segment("✌", yellow), Segment("\U0001f3fd 胜利")]
    assert Segment.adjust_line_length(skin_line, 7) == skin_line
    assert Segment.adjust_line_length(skin_line, 2) == [
        Segment("✌", yellow),
        Segment("\U0001f3fd"),
    ]
    assert Segment.adjust_line_length(skin_line, 1) == [Segment(" ", yellow)]

    # Regional Indicator pair split across styles
    ri_line = [Segment("🇨", red), Segment("🇳", blue)]
    assert Segment.adjust_line_length(ri_line, 2) == ri_line
    assert Segment.adjust_line_length(ri_line, 1) == [Segment(" ", red)]

    # Multi-segment Regional Indicator chain (1 + 2 + 1 = 4 RIs -> 2 flag pairs)
    ri_chain = [Segment("🇨", red), Segment("🇺🇸", green), Segment("🇬", blue)]
    assert Segment.get_line_length(ri_chain) == 4
    assert Segment.adjust_line_length(ri_chain, 3) == [
        Segment("🇨", red),
        Segment("🇺 ", green),
    ]

    # length <= 0 preserves existing behavior (leading controls + empty segment with first non-control style)
    for zero_or_neg in (0, -2):
        assert Segment.adjust_line_length([ctrl, *vs16_line], zero_or_neg) == [
            ctrl,
            Segment("", red),
        ]
        assert Segment.adjust_line_length(combining_line, zero_or_neg) == [
            Segment("", red)
        ]

    # Control barrier prevents cross-segment merging during crop
    assert Segment.adjust_line_length(
        [Segment("🇨", red), ctrl, Segment("🇳", blue)], 1
    ) == [Segment("🇨", red)]
    assert Segment.adjust_line_length(
        [Segment("⚠", red), ctrl, Segment("\ufe0f")], 1
    ) == [Segment("⚠", red), ctrl, Segment("\ufe0f")]

    # SubSegment subclass preservation
    sub_vs16 = [SubSegment("⚠", red), SubSegment("\ufe0f")]
    sub_cropped = SubSegment.adjust_line_length(sub_vs16, 1)
    assert sub_cropped == [SubSegment(" ", red)]
    assert all(type(seg) is SubSegment for seg in sub_cropped)


def test_cross_segment_grapheme_divide() -> None:
    """Segment.divide keeps cross-segment graphemes intact and conserves cell widths."""
    red = Style(color="red")
    blue = Style(color="blue")
    green = Style(color="green")
    yellow = Style(color="yellow")
    ctrl = Control.home().segment

    # Repro 6: VS16 split
    assert list(
        Segment.divide([Segment("⚠", red), Segment("\ufe0f 警告")], [2, 7])
    ) == [
        [Segment("⚠", red), Segment("\ufe0f")],
        [Segment(" 警告")],
    ]

    # Repro 6: combining mark split (both 3-segment and 2-segment forms)
    assert list(
        Segment.divide(
            [Segment("e", red), Segment("\u0301", blue), Segment("x")], [1, 2]
        )
    ) == [
        [Segment("e", red), Segment("\u0301", blue)],
        [Segment("x")],
    ]
    assert list(
        Segment.divide([Segment("e", red), Segment("\u0301x", blue)], [1, 2])
    ) == [
        [Segment("e", red), Segment("\u0301", blue)],
        [Segment("x", blue)],
    ]

    # Straddling cuts across VS16, ZWJ, skin-tone, and Regional Indicator splits
    assert list(Segment.divide([Segment("⚠", red), Segment("\ufe0f")], [1, 2])) == [
        [Segment(" ", red)],
        [Segment(" ", red)],
    ]
    assert list(
        Segment.divide(
            [Segment("👨\u200d"), Segment("👧", green), Segment(" 家庭")],
            [1, 2, 3, 5, 7],
        )
    ) == [
        [Segment(" ")],
        [Segment(" ")],
        [Segment(" ")],
        [Segment("家")],
        [Segment("庭")],
    ]
    assert list(
        Segment.divide([Segment("✌", yellow), Segment("\U0001f3fd 胜利")], [1, 2, 7])
    ) == [
        [Segment(" ", yellow)],
        [Segment(" ", yellow)],
        [Segment(" 胜利")],
    ]
    assert list(Segment.divide([Segment("🇨", red), Segment("🇳", blue)], [1, 2])) == [
        [Segment(" ", red)],
        [Segment(" ", red)],
    ]

    # Multi-segment RI chain (1 + 2 + 1 RIs) splits on flag pair boundaries
    ri_chain = [Segment("🇨", red), Segment("🇺🇸", green), Segment("🇬", blue)]
    assert list(Segment.divide(ri_chain, [2, 4])) == [
        [Segment("🇨", red), Segment("🇺", green)],
        [Segment("🇸", green), Segment("🇬", blue)],
    ]
    assert list(Segment.divide(ri_chain, [1, 2, 3, 4])) == [
        [Segment(" ", red)],
        [Segment(" ", red)],
        [Segment(" ", green)],
        [Segment(" ", green)],
    ]

    # Control barrier blocks cross-segment merging in divide
    assert list(
        Segment.divide([Segment("🇨", red), ctrl, Segment("🇳", blue)], [1, 2])
    ) == [
        [Segment("🇨", red)],
        [ctrl, Segment("🇳", blue)],
    ]
    assert list(
        Segment.divide([Segment("⚠", red), ctrl, Segment("\ufe0f")], [1, 1])
    ) == [
        [Segment("⚠", red)],
        [ctrl],
    ]

    # Empty non-control segment does NOT block cross-segment grapheme in divide
    assert list(
        Segment.divide(
            [Segment("⚠", red), Segment("", green), Segment("\ufe0f 警告")], [2, 7]
        )
    ) == [
        [Segment("⚠", red), Segment("\ufe0f")],
        [Segment(" 警告")],
    ]

    # SubSegment preservation in divide
    sub_divided = list(
        SubSegment.divide([SubSegment("⚠", red), SubSegment("\ufe0f x")], [2, 4])
    )
    assert sub_divided == [
        [SubSegment("⚠", red), SubSegment("\ufe0f")],
        [SubSegment(" x")],
    ]
    assert all(type(seg) is SubSegment for chunk in sub_divided for seg in chunk)

    # Every single-column cut conserves exact cell width across all cross-segment streams
    streams: tuple[list[Segment], ...] = (
        [Segment("⚠", red), Segment("\ufe0f 警告")],
        [Segment("👨\u200d"), Segment("👧", green), Segment(" 家庭")],
        [Segment("✌", yellow), Segment("\U0001f3fd 胜利")],
        [Segment("e", red), Segment("\u0301", blue), Segment("x")],
        [Segment("🇨", red), Segment("🇳", blue)],
        ri_chain,
        [Segment("a⚠", red), Segment("\ufe0f💩", blue)],
    )
    for segs in streams:
        total = Segment.get_line_length(segs)
        chunks = list(Segment.divide(segs, range(1, total + 1)))
        assert len(chunks) == total
        for chunk in chunks:
            assert Segment.get_line_length(chunk) == 1
            assert cell_len("".join(s.text for s in chunk)) == 1


def test_cross_segment_grapheme_panel_fit_and_table_border_alignment() -> None:
    """Repros 1, 2, 3: Panel.fit and Table maintain exact border alignment with mid-grapheme styles."""
    samples: tuple[tuple[Text, str], ...] = (
        (Text.from_markup("[red]⚠[/red]\ufe0f 警告"), "警告"),
        (Text.assemble("👨\u200d", ("👧", "green"), " 家庭"), "家庭"),
        (Text.assemble(("✌", "yellow"), "\U0001f3fd 胜利"), "胜利"),
        (Text.assemble(("🇨", "red"), ("🇳", "blue"), " 国旗"), "国旗"),
        (Text.assemble(("e", "red"), ("\u0301", "blue"), " cafe"), "cafe"),
    )

    for text, expected_substr in samples:
        buf = io.StringIO()
        con = Console(
            file=buf,
            width=40,
            force_terminal=False,
            color_system=None,
            legacy_windows=False,
            _environ={},
        )
        con.print(Panel.fit(text))
        rendered_lines = buf.getvalue().splitlines()
        assert len(rendered_lines) == 3
        widths = [cell_len(line) for line in rendered_lines]
        assert (
            len(set(widths)) == 1
        ), f"Misaligned Panel.fit for {text!r}: {widths} -> {rendered_lines!r}"
        assert expected_substr in rendered_lines[1]

        # Also check full ANSI terminal rendering (forces actual style split segments)
        ansi_con = Console(
            file=io.StringIO(),
            width=40,
            force_terminal=True,
            color_system="truecolor",
            legacy_windows=False,
            _environ={},
        )
        panel_lines = ansi_con.render_lines(Panel.fit(text), pad=False)
        assert len(panel_lines) == 3
        panel_widths = [Segment.get_line_length(line) for line in panel_lines]
        plain_widths = [
            cell_len("".join(seg.text for seg in line if seg.control is None))
            for line in panel_lines
        ]
        assert len(set(panel_widths)) == 1
        assert panel_widths == plain_widths
        assert expected_substr in "".join(seg.text for seg in panel_lines[1])

    # Table with all cross-segment grapheme cases aligns every border line identically
    for table_width in (40, 18):
        table = Table(title="Cross-Segment Graphemes")
        table.add_column("Case")
        table.add_column("Content")
        for idx, (text, _substr) in enumerate(samples):
            table.add_row(f"#{idx + 1}", text)

        table_con = Console(
            file=io.StringIO(),
            width=table_width,
            force_terminal=True,
            color_system="truecolor",
            legacy_windows=False,
            _environ={},
        )
        rendered_table_lines = table_con.render_lines(table, pad=False)
        assert rendered_table_lines
        seg_widths = [Segment.get_line_length(line) for line in rendered_table_lines]
        vis_widths = [
            cell_len("".join(seg.text for seg in line if seg.control is None))
            for line in rendered_table_lines
        ]
        assert (
            len(set(vis_widths)) == 1
        ), f"Misaligned Table at width={table_width}: {vis_widths}"
        assert seg_widths == vis_widths


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_cross_segment_grapheme_all_21_unicode_versions(
    monkeypatch: pytest.MonkeyPatch,
    unicode_version: str,
) -> None:
    """Cross-segment get_line_length, adjust_line_length, split_and_crop_lines, and divide stay exact across all 21 versions."""
    assert len(VERSIONS) == 21
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)

    red = Style(color="red")
    blue = Style(color="blue")
    green = Style(color="green")
    yellow = Style(color="yellow")
    bold = Style(bold=True)
    pad_style = Style(bgcolor="blue")

    lines: tuple[list[Segment], ...] = (
        [Segment("⚠", red), Segment("\ufe0f")],
        [Segment("👨\u200d"), Segment("👧", green), Segment(" 家庭")],
        [Segment("✌", yellow), Segment("\U0001f3fd")],
        [Segment("🇨", red), Segment("🇳", blue)],
        [Segment("e", red), Segment("\u0301", blue), Segment("x")],
        [Segment("a", bold), Segment("\u200d😀", bold)],
    )

    for sample_line in lines:
        joined = "".join(seg.text for seg in sample_line)
        expected_width = cell_len(joined, unicode_version)
        assert Segment.get_line_length(sample_line) == expected_width

        for target in (0, 1, 2, 3, 5, 7):
            adjusted = Segment.adjust_line_length(
                sample_line, target, style=pad_style, pad=True
            )
            assert Segment.get_line_length(adjusted) == target
            assert (
                cell_len("".join(seg.text for seg in adjusted), unicode_version)
                == target
            )

        # Single-column divide conserves exact cell width
        if expected_width > 0:
            chunks = list(Segment.divide(sample_line, range(1, expected_width + 1)))
            assert len(chunks) == expected_width
            for chunk in chunks:
                assert Segment.get_line_length(chunk) == 1
                assert (
                    cell_len("".join(seg.text for seg in chunk), unicode_version) == 1
                )

    # Multi-line stream split_and_crop_lines parity with _ForcedSlowSegment
    stream: list[Segment] = [
        Segment("⚠", red),
        Segment("\ufe0f 警告\n"),
        Segment("👨\u200d"),
        Segment("👧", green),
        Segment(" 家庭\n"),
        Segment("✌", yellow),
        Segment("\U0001f3fd 胜利\n"),
        Segment("🇨", red),
        Segment("🇳", blue),
        Segment("\n"),
        Segment("e", red),
        Segment("\u0301", blue),
        Segment("x"),
    ]
    slow_stream: list[Segment] = [
        _ForcedSlowSegment(s.text, s.style, s.control) for s in stream
    ]
    for length in (0, 1, 2, 3, 5, 7):
        for pad in (False, True):
            for include_new_lines in (False, True):
                fast_out = list(
                    Segment.split_and_crop_lines(
                        stream,
                        length,
                        style=pad_style,
                        pad=pad,
                        include_new_lines=include_new_lines,
                    )
                )
                slow_out = list(
                    _ForcedSlowSegment.split_and_crop_lines(
                        slow_stream,
                        length,
                        style=pad_style,
                        pad=pad,
                        include_new_lines=include_new_lines,
                    )
                )
                assert _segments_as_tuples(fast_out) == _segments_as_tuples(slow_out)
                if pad and not include_new_lines:
                    for out_line in fast_out:
                        assert Segment.get_line_length(out_line) == length
                        assert (
                            cell_len(
                                "".join(seg.text for seg in out_line), unicode_version
                            )
                            == length
                        )


def test_apply_style_preserves_winning_osc8_link_id() -> None:
    """Segment.apply_style preserves winning segment OSC-8 _link_id across pre/post styles."""
    shared_link = Style(link="https://example.com")
    original_id = shared_link._link_id
    other_link = Style(link="https://example.com")
    assert original_id != "" and other_link._link_id != ""
    assert original_id != other_link._link_id

    # Identity shortcut when neither style nor post_style is active
    base_segs = [Segment("中文", shared_link)]
    assert Segment.apply_style(base_segs, None, None) is base_segs
    assert Segment.apply_style(base_segs, Style.null(), Style.null()) is base_segs

    # Pre-style without link preserves shared _link_id across multiple segments
    pre_out = list(
        Segment.apply_style(
            [Segment("第一行", shared_link), Segment("第二行", shared_link)],
            style=Style(bold=True),
        )
    )
    assert [seg.text for seg in pre_out] == ["第一行", "第二行"]
    for seg in pre_out:
        assert seg.style is not None
        assert seg.style.bold is True
        assert seg.style.link == "https://example.com"
        assert seg.style._link_id == original_id
    assert shared_link._link_id == original_id
    assert shared_link.bold is None

    # Pre-style preserves distinct _link_ids for distinct same-URL links
    distinct_pre = list(
        Segment.apply_style(
            [Segment("文档一", shared_link), Segment("文档二", other_link)],
            style=Style(color="cyan"),
        )
    )
    assert distinct_pre[0].style is not None and distinct_pre[1].style is not None
    assert distinct_pre[0].style._link_id == original_id
    assert distinct_pre[1].style._link_id == other_link._link_id

    # Pre-style WITH link: mints one shared fresh _link_id per call, yields to inner links
    outer_link = Style(link="https://outer.example")
    outer_orig_id = outer_link._link_id
    same_url_inner = Style(link="https://outer.example")
    mixed_pre = list(
        Segment.apply_style(
            [
                Segment("plain", None),
                Segment("null", Style.null()),
                Segment("bold", Style(bold=True)),
                Segment("inner", shared_link),
                Segment("same_inner", same_url_inner),
            ],
            style=outer_link,
        )
    )
    s_plain, s_null, s_bold, s_inner, s_same_inner = (seg.style for seg in mixed_pre)
    assert (
        s_plain is not None
        and s_null is not None
        and s_bold is not None
        and s_inner is not None
        and s_same_inner is not None
    )
    assert s_plain.link == s_null.link == s_bold.link == "https://outer.example"
    assert s_bold.bold is True
    assert s_plain._link_id == s_null._link_id == s_bold._link_id
    assert s_plain._link_id not in ("", outer_orig_id, original_id)
    assert s_inner.link == "https://example.com"
    assert s_inner._link_id == original_id
    assert s_same_inner.link == "https://outer.example"
    assert s_same_inner._link_id == same_url_inner._link_id
    assert s_same_inner._link_id != s_plain._link_id
    assert outer_link._link_id == outer_orig_id

    # A separate apply_style call with the same outer_link mints a distinct fresh _link_id
    second_pre = list(
        Segment.apply_style(
            [Segment("plain2", None), Segment("bold2", Style(bold=True))],
            style=outer_link,
        )
    )
    assert second_pre[0].style is not None and second_pre[1].style is not None
    assert second_pre[0].style._link_id == second_pre[1].style._link_id
    assert second_pre[0].style._link_id not in ("", outer_orig_id, s_plain._link_id)
    assert outer_link._link_id == outer_orig_id

    # Post-style without link preserves segment _link_id and styles None/null segments
    post_italic = Style(italic=True)
    post_out = list(
        Segment.apply_style(
            [
                Segment("第一行", shared_link),
                Segment("第二行", shared_link),
                Segment("文档二", other_link),
                Segment("none", None),
                Segment("null", Style.null()),
            ],
            post_style=post_italic,
        )
    )
    assert post_out[0].style is not None and post_out[1].style is not None
    assert post_out[2].style is not None
    assert post_out[0].style.italic is True and post_out[1].style.italic is True
    assert post_out[0].style._link_id == original_id
    assert post_out[1].style._link_id == original_id
    assert post_out[2].style._link_id == other_link._link_id
    assert post_out[3].style == post_italic
    assert post_out[4].style == post_italic

    # Post-style WITH link overrides all segments with one shared fresh _link_id per call
    post_link = Style.parse("link https://post.example")
    post_orig_id = post_link._link_id
    override_out = list(
        Segment.apply_style(
            [
                Segment("none", None),
                Segment("null", Style.null()),
                Segment("bold", Style(bold=True)),
                Segment("中文", shared_link),
            ],
            post_style=post_link,
        )
    )
    override_styles = [seg.style for seg in override_out]
    assert all(s is not None for s in override_styles)
    assert all(s is not post_link for s in override_styles)
    assert all(
        s is not None and s.link == "https://post.example" for s in override_styles
    )
    override_ids = {s._link_id for s in override_styles if s is not None}
    assert len(override_ids) == 1
    post_call1_id = next(iter(override_ids))
    assert post_call1_id not in ("", post_orig_id, original_id)
    assert post_link._link_id == post_orig_id
    assert Style.parse("link https://post.example") is post_link

    # A separate post_style call mints a distinct fresh _link_id
    override_out2 = list(
        Segment.apply_style(
            [Segment("none2", None), Segment("中文2", shared_link)],
            post_style=post_link,
        )
    )
    assert override_out2[0].style is not None and override_out2[1].style is not None
    assert override_out2[0].style._link_id == override_out2[1].style._link_id
    assert override_out2[0].style._link_id not in (
        "",
        post_orig_id,
        post_call1_id,
        original_id,
    )
    assert post_link._link_id == post_orig_id

    # Combined linked pre-style + unlinked post-style keeps one outer _link_id and preserves inner
    ctrl: list[ControlCode] = [(ControlType.HOME,)]
    linked_pre_unlinked_post = list(
        Segment.apply_style(
            [
                Segment("plain", None),
                Segment("bold", Style(bold=True)),
                Segment("inner", shared_link),
                Segment("", shared_link, ctrl),
            ],
            style=outer_link,
            post_style=Style(underline=True),
        )
    )
    lp_plain, lp_bold, lp_inner = (seg.style for seg in linked_pre_unlinked_post[:3])
    assert lp_plain is not None and lp_bold is not None and lp_inner is not None
    assert (
        lp_plain.underline is True
        and lp_bold.underline is True
        and lp_bold.bold is True
    )
    assert lp_plain.link == lp_bold.link == "https://outer.example"
    assert lp_plain._link_id == lp_bold._link_id
    assert lp_plain._link_id not in ("", outer_orig_id, original_id, s_plain._link_id)
    assert lp_inner.link == "https://example.com"
    assert lp_inner.underline is True
    assert lp_inner._link_id == original_id
    assert linked_pre_unlinked_post[3] == Segment("", None, ctrl)

    # Combined linked pre-style + linked post-style yields one shared post _link_id across all
    both_linked = list(
        Segment.apply_style(
            [
                Segment("plain", None),
                Segment("bold", Style(bold=True)),
                Segment("inner", shared_link),
                Segment("", shared_link, ctrl),
            ],
            style=outer_link,
            post_style=post_link,
        )
    )
    bl_styles = [seg.style for seg in both_linked[:3]]
    assert all(s is not None and s.link == "https://post.example" for s in bl_styles)
    bl_ids = {s._link_id for s in bl_styles if s is not None}
    assert len(bl_ids) == 1
    assert next(iter(bl_ids)) not in (
        "",
        outer_orig_id,
        post_orig_id,
        post_call1_id,
        original_id,
    )
    assert both_linked[3] == Segment("", None, ctrl)

    # Combined unlinked pre-style + unlinked post-style preserves _link_id and control segments
    both_out = list(
        Segment.apply_style(
            [
                Segment("第一行", shared_link),
                Segment("第二行", shared_link),
                Segment("", shared_link, ctrl),
            ],
            style=Style(bold=True),
            post_style=Style(underline=True),
        )
    )
    for seg in both_out[:2]:
        assert seg.style is not None
        assert seg.style.bold is True and seg.style.underline is True
        assert seg.style._link_id == original_id
    assert both_out[2] == Segment("", None, ctrl)

    # Remains lazy on generator inputs
    consumed = 0

    def _gen() -> Iterable[Segment]:
        nonlocal consumed
        for label in ("a", "b", "c"):
            consumed += 1
            yield Segment(label, shared_link)

    lazy_iter = iter(Segment.apply_style(_gen(), style=Style(bold=True)))
    first = next(lazy_iter)
    assert consumed == 1
    assert first.style is not None and first.style._link_id == original_id


def test_outer_linked_style_preserves_shared_osc8_link_id_in_styled_and_console() -> (
    None
):
    """Styled and single-line Console.print(..., style='link ...') keep one OSC-8 _link_id."""

    def _render_osc8(
        renderable: RenderableType,
        *,
        width: int = 30,
        style: str | Style | None = None,
    ) -> list[tuple[str, str, str]]:
        buf = io.StringIO()
        console = Console(
            file=buf,
            width=width,
            force_terminal=True,
            color_system="truecolor",
            legacy_windows=False,
            _environ={},
        )
        console.print(renderable, style=style)
        return _extract_osc8_links(buf.getvalue())

    # Styled with inline bold formatting keeps one shared OSC-8 id across runs
    styled_bold = Styled(
        Text.from_markup("点击[bold]查看[/bold]文档"), "link https://example.com"
    )
    bold_links = _render_osc8(styled_bold)
    assert len(bold_links) == 3
    assert all(url == "https://example.com" for _, url, _ in bold_links)
    bold_ids = {lid for lid, _, _ in bold_links}
    assert len(bold_ids) == 1 and next(iter(bold_ids)) != ""

    # Styled with wrapped CJK lines keeps one shared OSC-8 id across lines
    wrapped_style = Style(link="https://example.com")
    wrapped_orig_id = wrapped_style._link_id
    styled_wrapped = Styled(Text("很长的中文文档超链接在窄终端里折行"), wrapped_style)
    wrap1 = _render_osc8(styled_wrapped, width=12)
    wrap2 = _render_osc8(styled_wrapped, width=12)
    assert len(wrap1) >= 2 and len(wrap2) >= 2
    wrap1_ids = {lid for lid, _, _ in wrap1}
    wrap2_ids = {lid for lid, _, _ in wrap2}
    assert len(wrap1_ids) == 1 and len(wrap2_ids) == 1
    assert wrap1_ids != wrap2_ids
    assert next(iter(wrap1_ids)) not in ("", wrapped_orig_id)
    assert next(iter(wrap2_ids)) not in ("", wrapped_orig_id)
    assert wrapped_style._link_id == wrapped_orig_id

    # Styled outer link yields to inner link while outer fragments share one id
    styled_nested = Styled(
        Text.from_markup("外层[link=https://inner.example]内层[/link]尾"),
        "link https://outer.example",
    )
    nested_links = _render_osc8(styled_nested)
    outer_ids = {lid for lid, url, _ in nested_links if url == "https://outer.example"}
    inner_ids = {lid for lid, url, _ in nested_links if url == "https://inner.example"}
    assert len(outer_ids) == 1 and len(inner_ids) == 1
    assert outer_ids != inner_ids

    # Single-line Console.print(..., style="link ...") keeps one shared id across bold runs
    print_links = _render_osc8(
        Text.from_markup("点击[bold]查看[/bold]文档"),
        style="link https://example.com",
    )
    assert len(print_links) == 3
    print_ids = {lid for lid, _, _ in print_links}
    assert len(print_ids) == 1 and next(iter(print_ids)) != ""


def _extract_osc8_links(rendered: str) -> list[tuple[str, str, str]]:
    import re

    return re.findall(
        r"\x1b\]8;id=([^;]+);([^\x1b]+)\x1b\\(.*?)\x1b\]8;;\x1b\\", rendered
    )


def _render_no_color(markup: str, *, width: int = 40, use_env: bool = False) -> str:
    buf = io.StringIO()
    if use_env:
        console = Console(
            file=buf,
            width=width,
            force_terminal=True,
            color_system="truecolor",
            legacy_windows=False,
            _environ={"NO_COLOR": "1"},
        )
    else:
        console = Console(
            file=buf,
            width=width,
            no_color=True,
            force_terminal=True,
            color_system="truecolor",
            legacy_windows=False,
            _environ={},
        )
    console.print(markup)
    return buf.getvalue()


@pytest.mark.parametrize("use_env", [False, True])
@pytest.mark.parametrize(
    "markup,expected_texts",
    [
        (
            "[link=https://a.com]Doc1[/link] [link=https://a.com]Doc2[/link]",
            ["Doc1", "Doc2"],
        ),
        (
            "[link=https://a.com]文档一[/link] [link=https://a.com]文档二[/link]",
            ["文档一", "文档二"],
        ),
        (
            "[bold red link=https://a.com]文档一[/bold red link] "
            "[bold red link=https://a.com]文档二[/bold red link]",
            ["\x1b[1m文档一\x1b[0m", "\x1b[1m文档二\x1b[0m"],
        ),
    ],
)
def test_console_no_color_preserves_distinct_same_url_osc8_link_ids(
    use_env: bool, markup: str, expected_texts: list[str]
) -> None:
    """Console(no_color=True) / NO_COLOR=1 keeps distinct OSC-8 ids for separate same-URL links."""
    rendered = _render_no_color(markup, use_env=use_env)
    links = _extract_osc8_links(rendered)
    assert len(links) == 2
    assert [url for _, url, _ in links] == ["https://a.com", "https://a.com"]
    assert [text for _, _, text in links] == expected_texts
    assert links[0][0] != "" and links[1][0] != ""
    assert links[0][0] != links[1][0]


@pytest.mark.parametrize("use_env", [False, True])
@pytest.mark.parametrize(
    "markup,expected_texts",
    [
        (
            "[link=https://a.com][red]点击[/red][blue]查看[/blue][/link]",
            ["点击", "查看"],
        ),
        (
            "[link=https://a.com][bold red]点击[/bold red][italic blue]查看[/italic blue][/link]",
            ["\x1b[1m点击\x1b[0m", "\x1b[3m查看\x1b[0m"],
        ),
        (
            "[link=https://a.com][green]Click[/green] [yellow]Here[/yellow][/link]",
            ["Click", " ", "Here"],
        ),
    ],
)
def test_console_no_color_preserves_shared_osc8_link_id_on_multicolor_link(
    use_env: bool, markup: str, expected_texts: list[str]
) -> None:
    """Console(no_color=True) / NO_COLOR=1 keeps a single shared OSC-8 id on a multi-colored link."""
    rendered = _render_no_color(markup, use_env=use_env)
    links = _extract_osc8_links(rendered)
    assert len(links) == len(expected_texts)
    assert [url for _, url, _ in links] == ["https://a.com"] * len(expected_texts)
    assert [text for _, _, text in links] == expected_texts
    link_ids = {link_id for link_id, _, _ in links}
    assert len(link_ids) == 1
    assert next(iter(link_ids)) != ""


@pytest.mark.parametrize("use_env", [False, True])
def test_console_no_color_wrapped_multiline_link_preserves_shared_osc8_link_id(
    use_env: bool,
) -> None:
    """Console(no_color=True) keeps a single shared OSC-8 id across wrapped lines of one link."""
    # Plain wrapped CJK link
    plain_rendered = _render_no_color(
        "[link=https://a.com]中文长链接文本自动换行展示[/link]",
        width=10,
        use_env=use_env,
    )
    assert plain_rendered.count("\n") >= 2
    plain_links = _extract_osc8_links(plain_rendered)
    assert len(plain_links) >= 2
    assert all(url == "https://a.com" for _, url, _ in plain_links)
    assert "".join(text for _, _, text in plain_links) == "中文长链接文本自动换行展示"
    plain_ids = {link_id for link_id, _, _ in plain_links}
    assert len(plain_ids) == 1 and next(iter(plain_ids)) != ""

    # Multi-colored wrapped CJK link
    colored_rendered = _render_no_color(
        "[link=https://a.com][red]中文长链接[/red][blue]自动换行展示[/blue][/link]",
        width=10,
        use_env=use_env,
    )
    assert colored_rendered.count("\n") >= 2
    colored_links = _extract_osc8_links(colored_rendered)
    assert len(colored_links) >= 2
    assert all(url == "https://a.com" for _, url, _ in colored_links)
    assert "".join(text for _, _, text in colored_links) == "中文长链接自动换行展示"
    colored_ids = {link_id for link_id, _, _ in colored_links}
    assert len(colored_ids) == 1 and next(iter(colored_ids)) != ""

    # Wrapped link followed by a separate same-URL link keeps distinct ids per link
    two_rendered = _render_no_color(
        "[link=https://a.com][red]中文长链接[/red][blue]继续[/blue][/link]\n"
        "[link=https://a.com]文档二[/link]",
        width=10,
        use_env=use_env,
    )
    two_links = _extract_osc8_links(two_rendered)
    assert len(two_links) >= 3
    first_ids = {link_id for link_id, _, text in two_links if text != "文档二"}
    second_ids = {link_id for link_id, _, text in two_links if text == "文档二"}
    assert len(first_ids) == 1
    assert len(second_ids) == 1
    assert first_ids != second_ids


def test_segment_remove_color_preserves_osc8_link_id_without_mutating_styles() -> None:
    """Segment.remove_color preserves _link_id without colliding or mutating cached Style objects."""
    # Distinct same-URL Style objects keep distinct _link_ids
    style1 = Style(color="red", bold=True, link="https://a.com")
    style2 = Style(color="red", bold=True, link="https://a.com")
    assert style1 == style2
    assert style1._link_id != style2._link_id

    distinct_out = list(
        Segment.remove_color([Segment("文档一", style1), Segment("文档二", style2)])
    )
    out1, out2 = distinct_out
    assert out1.style is not None and out2.style is not None
    assert out1.style.color is None and out2.style.color is None
    assert out1.style.bold is True and out2.style.bold is True
    assert out1.style.link == "https://a.com" and out2.style.link == "https://a.com"
    assert out1.style._link_id == style1._link_id
    assert out2.style._link_id == style2._link_id
    assert out1.style._link_id != out2.style._link_id
    assert style1.color is not None and style2.color is not None

    # Differently colored styles sharing one _link_id preserve their shared _link_id
    console = Console(
        file=io.StringIO(),
        width=40,
        force_terminal=True,
        color_system="truecolor",
        legacy_windows=False,
        _environ={},
    )
    rich_text = Text.from_markup(
        "[link=https://a.com][bold red]点击[/bold red][italic blue]查看[/italic blue][/link]"
    )
    raw_segs = [
        seg for seg in console.render(rich_text) if seg.text in ("点击", "查看")
    ]
    assert len(raw_segs) == 2
    assert raw_segs[0].style is not None and raw_segs[1].style is not None
    shared_id = raw_segs[0].style._link_id
    assert shared_id != "" and raw_segs[1].style._link_id == shared_id

    colorless_shared = list(Segment.remove_color(raw_segs))
    assert (
        colorless_shared[0].style is not None and colorless_shared[1].style is not None
    )
    assert colorless_shared[0].style.color is None
    assert colorless_shared[1].style.color is None
    assert colorless_shared[0].style.bold is True
    assert colorless_shared[1].style.italic is True
    assert colorless_shared[0].style._link_id == shared_id
    assert colorless_shared[1].style._link_id == shared_id

    # Reused cached Style.parse() instance and style.without_color are never mutated
    parsed = Style.parse("bold red link https://a.com")
    parsed_id = parsed._link_id
    before_without = parsed.without_color
    before_without_id = before_without._link_id
    assert parsed_id != "" and before_without_id != parsed_id

    reused_out = list(
        Segment.remove_color([Segment("a", parsed), Segment("b", parsed)])
    )
    assert reused_out[0].style is not None and reused_out[1].style is not None
    assert reused_out[0].style is not parsed
    assert reused_out[0].style is reused_out[1].style
    assert reused_out[0].style.color is None and reused_out[0].style.bold is True
    assert reused_out[0].style._link_id == parsed_id
    # Original cached Style and prior/subsequent style.without_color remain untouched
    assert Style.parse("bold red link https://a.com") is parsed
    assert parsed.color is not None and parsed._link_id == parsed_id
    assert before_without._link_id == before_without_id
    after_without = parsed.without_color
    assert after_without is not reused_out[0].style
    assert after_without._link_id not in ("", parsed_id, before_without_id)

    # Unlinked, null, None, meta-only, link+meta, control, and lazy generator behavior
    unlinked = Style(color="green", underline=True)
    meta_only = Style(color="yellow", meta={"k": "v"})
    link_meta = Style(color="cyan", link="https://b.com", meta={"k": "v"})
    ctrl: list[ControlCode] = [(ControlType.HOME,)]
    mixed_out = list(
        Segment.remove_color(
            [
                Segment("u1", unlinked),
                Segment("u2", unlinked),
                Segment("n", None),
                Segment("null", Style.null()),
                Segment("m", meta_only),
                Segment("lm", link_meta),
                Segment("", style1, ctrl),
            ]
        )
    )
    assert mixed_out[0].style is not None and mixed_out[0].style is mixed_out[1].style
    assert mixed_out[0].style.color is None and mixed_out[0].style.underline is True
    assert mixed_out[0].style._link_id == ""
    assert mixed_out[2] == Segment("n", None)
    assert mixed_out[3] == Segment("null", None)
    assert mixed_out[4].style is not None and mixed_out[4].style._link_id == ""
    assert mixed_out[5].style is not None
    assert mixed_out[5].style.color is None
    assert mixed_out[5].style.link == "https://b.com"
    assert mixed_out[5].style._link_id == link_meta._link_id
    assert mixed_out[6].control == ctrl
    assert mixed_out[6].style is not None
    assert mixed_out[6].style._link_id == style1._link_id

    consumed = 0

    def _gen() -> Iterable[Segment]:
        nonlocal consumed
        for label in ("a", "b"):
            consumed += 1
            yield Segment(label, style1)

    lazy_iter = iter(Segment.remove_color(_gen()))
    first = next(lazy_iter)
    assert consumed == 1
    assert first.style is not None and first.style._link_id == style1._link_id


def test_simplify_preserves_distinct_same_url_osc8_links() -> None:
    """Segment.simplify keeps distinct adjacent same-URL OSC-8 hyperlinks separate."""
    cases: tuple[tuple[str, str, bool | None, str | None], ...] = (
        ("上一页", "下一页", None, None),
        ("上一页", "下一页", True, "cyan"),
        ("prev", "next", None, None),
    )
    for first_text, second_text, bold, color in cases:
        style1 = Style(link="https://a.com", bold=bold, color=color)
        style2 = Style(link="https://a.com", bold=bold, color=color)
        assert style1 == style2
        assert style1._link_id != style2._link_id

        simplified = list(
            Segment.simplify(
                [Segment(first_text, style1), Segment(second_text, style2)]
            )
        )
        assert len(simplified) == 2
        assert [seg.text for seg in simplified] == [first_text, second_text]
        assert simplified[0].style is not None and simplified[1].style is not None
        assert simplified[0].style._link_id == style1._link_id
        assert simplified[1].style._link_id == style2._link_id
        assert simplified[0].style._link_id != simplified[1].style._link_id

    # Adjacent runs sharing a _link_id still coalesce within each link without crossing links
    link1 = Style(link="https://a.com")
    link2 = Style(link="https://a.com")
    assert link1._link_id != link2._link_id
    grouped = list(
        Segment.simplify(
            [
                Segment("上一", link1),
                Segment("页", link1),
                Segment("下一", link2),
                Segment("页", link2),
            ]
        )
    )
    assert [seg.text for seg in grouped] == ["上一页", "下一页"]
    assert grouped[0].style is not None and grouped[1].style is not None
    assert grouped[0].style._link_id == link1._link_id
    assert grouped[1].style._link_id == link2._link_id


def test_simplify_merges_shared_link_id_unlinked_null_none_and_keeps_controls() -> None:
    """Segment.simplify still merges equal styles with matching _link_id and leaves controls separate."""
    shared = Style(color="blue", link="https://a.com")
    left, right = Segment("上一页", shared).split_cells(4)
    assert left.text == "上一" and right.text == "页"
    merged_same_instance = list(Segment.simplify([left, right]))
    assert len(merged_same_instance) == 1
    assert merged_same_instance[0].text == "上一页"
    assert merged_same_instance[0].style is not None
    assert merged_same_instance[0].style._link_id == shared._link_id

    # Distinct Style instances with equal attributes and the exact same _link_id still merge
    cloned = shared.copy()
    cloned._link_id = shared._link_id
    assert cloned is not shared and cloned == shared
    merged_same_id = list(
        Segment.simplify([Segment("prev", shared), Segment("ious", cloned)])
    )
    assert len(merged_same_id) == 1
    assert merged_same_id[0].text == "previous"
    assert merged_same_id[0].style is not None
    assert merged_same_id[0].style._link_id == shared._link_id

    # Unlinked equal styles (distinct instances), None styles, and Style.null() / Style()
    unlinked1 = Style(color="red", bold=True)
    unlinked2 = Style(color="red", bold=True)
    assert unlinked1 is not unlinked2 and unlinked1 == unlinked2
    assert list(
        Segment.simplify([Segment("中文", unlinked1), Segment("文本", unlinked2)])
    ) == [Segment("中文文本", unlinked1)]
    assert list(Segment.simplify([Segment("你"), Segment("好")])) == [Segment("你好")]
    assert list(
        Segment.simplify(
            [
                Segment("a", Style.null()),
                Segment("b", Style.null()),
                Segment("c", Style()),
            ]
        )
    ) == [Segment("abc", Style.null())]
    assert list(Segment.simplify([Segment("a", None), Segment("b", Style.null())])) == [
        Segment("a", None),
        Segment("b", Style.null()),
    ]

    # Control segments (non-empty and empty-sequence) remain unmerged barriers
    controls: tuple[Sequence[ControlCode], ...] = ([(ControlType.HOME,)], [], ())
    for ctrl in controls:
        ctrl_seg = Segment("", shared, ctrl)
        result = list(
            Segment.simplify([Segment("上一", shared), ctrl_seg, Segment("页", shared)])
        )
        assert result == [Segment("上一", shared), ctrl_seg, Segment("页", shared)]
        assert result[1] is ctrl_seg


def test_export_html_and_jupyter_preserve_adjacent_same_url_links() -> None:
    """Console.export_html and Jupyter segment rendering emit two <a> tags for distinct same-URL links."""
    markup = "[link=https://a.com]上一页[/link][link=https://a.com]下一页[/link]"
    console = Console(
        file=io.StringIO(),
        record=True,
        width=80,
        force_terminal=True,
        color_system="truecolor",
        legacy_windows=False,
        _environ={},
    )
    console.print(markup)

    html = console.export_html(clear=False)
    assert (
        '<a class="r1" href="https://a.com">上一页</a>'
        '<a class="r1" href="https://a.com">下一页</a>'
    ) in html
    assert "上一页下一页" not in html

    html_inline = console.export_html(inline_styles=True)
    assert (
        '<a href="https://a.com">上一页</a><a href="https://a.com">下一页</a>'
        in html_inline
    )
    assert "上一页下一页" not in html_inline

    # Single link split across two adjacent recorded segments still merges into one <a> tag
    single_link = Style(link="https://a.com")
    console_single = Console(
        file=io.StringIO(),
        record=True,
        width=80,
        force_terminal=True,
        color_system="truecolor",
        legacy_windows=False,
        _environ={},
    )
    console_single.print(
        Segments([Segment("上一", single_link), Segment("页", single_link)])
    )
    assert (
        '<a class="r1" href="https://a.com">上一页</a>' in console_single.export_html()
    )

    # Jupyter HTML rendering delegates to Segment.simplify and also keeps links distinct
    j_style1 = Style(link="https://a.com")
    j_style2 = Style(link="https://a.com")
    jupyter_html = _render_segments(
        [Segment("上一页", j_style1), Segment("下一页", j_style2)]
    )
    assert (
        '<a href="https://a.com" target="_blank">上一页</a>'
        '<a href="https://a.com" target="_blank">下一页</a>'
    ) in jupyter_html
    assert "上一页下一页" not in jupyter_html
