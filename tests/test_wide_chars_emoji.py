"""Regression tests for Emoji.__rich_measure__ and wide-char layout integration."""

from __future__ import annotations

import io
import re

import pytest

from rich import markup
import rich._emoji_replace as emoji_replace_module
from rich._emoji_codes import EMOJI
from rich._emoji_replace import _apply_emoji_variant, _emoji_replace, _ReSubCallable
from rich._unicode_data._versions import VERSIONS
from rich.align import Align
from rich.cells import cell_len
from rich.columns import Columns
from rich.console import Console
from rich.emoji import Emoji, EmojiVariant
from rich.measure import Measurement
from rich.panel import Panel
from rich.table import Table


def _make_console(width: int = 80) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=25,
        force_terminal=False,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )


def _render_lines(renderable: object, width: int = 80) -> list[str]:
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=width,
        height=25,
        force_terminal=False,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )
    console.print(renderable)
    return buf.getvalue().splitlines()


@pytest.mark.parametrize(
    ("name", "variant", "expected_width"),
    [
        ("rocket", None, 2),
        ("rainbow_flag", None, 2),
        ("family_man_woman_girl_boy", None, 2),
        ("flag_for_china", None, 2),
        ("keycap_1", None, 2),
        ("warning", None, 1),
        ("warning", "text", 1),
        ("warning", "emoji", 2),
        ("information", None, 1),
        ("information", "text", 1),
        ("information", "emoji", 2),
    ],
)
def test_emoji_measurement_exact_cell_width(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    variant: EmojiVariant | None,
    expected_width: int,
) -> None:
    """Emoji.__rich_measure__ returns exact terminal cell width, never (0, max_width)."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    console = _make_console(width=80)
    emoji = Emoji(name, variant=variant)

    measured = Measurement.get(console, console.options, emoji)
    assert measured == Measurement(expected_width, expected_width)
    assert measured == Measurement(cell_len(str(emoji)), cell_len(str(emoji)))


def test_emoji_measurement_clamped_by_console_max_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Measurement.get clamps Emoji width when console max_width is smaller."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    console = _make_console(width=80)
    emoji = Emoji("rainbow_flag")

    assert Measurement.get(console, console.options.update_width(1), emoji) == (
        Measurement(1, 1)
    )
    assert Measurement.get(console, console.options.update_width(0), emoji) == (
        Measurement(0, 0)
    )


def test_panel_fit_emoji_renders_snug_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Panel.fit(Emoji(...)) fits tightly around the emoji instead of bloating to 80 cols."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)

    rainbow = Emoji("rainbow_flag")
    lines = _render_lines(Panel.fit(rainbow), width=80)
    assert [cell_len(line) for line in lines] == [6, 6, 6]
    assert str(rainbow) in lines[1]

    warning_text = Emoji("warning", variant="text")
    text_lines = _render_lines(Panel.fit(warning_text), width=80)
    assert [cell_len(line) for line in text_lines] == [5, 5, 5]

    warning_emoji = Emoji("warning", variant="emoji")
    emoji_lines = _render_lines(Panel.fit(warning_emoji), width=80)
    assert [cell_len(line) for line in emoji_lines] == [6, 6, 6]


def test_align_center_emoji_measurement_and_panel_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Align.center(Emoji(...)) preserves exact measurement and centers accurately."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    console = _make_console(width=80)
    rainbow = Emoji("rainbow_flag")
    aligned = Align.center(rainbow)

    assert Measurement.get(console, console.options, aligned) == Measurement(2, 2)

    panel_lines = _render_lines(Panel.fit(aligned), width=80)
    assert [cell_len(line) for line in panel_lines] == [6, 6, 6]

    centered_lines = _render_lines(aligned, width=20)
    assert centered_lines == [f"{' ' * 9}{rainbow}{' ' * 9}"]
    assert cell_len(centered_lines[0]) == 20


def test_table_emoji_cell_does_not_crush_sibling_chinese_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An Emoji cell in a Table fits tightly and never crushes a 50-cell Chinese column."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    desc = "中文测试内容说明" * 3 + "完"
    assert cell_len(desc) == 50

    table = Table()
    table.add_column("Icon")
    table.add_column("描述")
    table.add_row(Emoji("rainbow_flag"), desc)

    lines = _render_lines(table, width=80)
    # 5 lines total: top border, header, divider, single unwrapped data row, bottom border.
    assert len(lines) == 5
    assert desc in lines[3]
    widths = [cell_len(line) for line in lines]
    assert len(set(widths)) == 1
    assert widths[0] == 61


def test_columns_with_emoji_and_chinese_inside_panel_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Columns([Emoji, CJK, Emoji]) inside Panel.fit renders on a single snug line."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    rocket = Emoji("rocket")
    rainbow = Emoji("rainbow_flag")
    columns = Columns([rocket, "中文模块", rainbow])

    lines = _render_lines(Panel.fit(columns), width=80)
    # Fits on a single content line inside the panel (top, content, bottom).
    assert len(lines) == 3
    assert str(rocket) in lines[1]
    assert "中文模块" in lines[1]
    assert str(rainbow) in lines[1]
    widths = [cell_len(line) for line in lines]
    assert widths == [18, 18, 18]


@pytest.mark.parametrize("version", VERSIONS)
def test_emoji_measure_matches_cell_len_across_all_21_unicode_versions(
    monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    """Emoji.__rich_measure__ matches cell_len(str(emoji), unicode_version=v) for all 21 versions."""
    assert len(VERSIONS) == 21
    monkeypatch.setenv("UNICODE_VERSION", version)
    console = _make_console(width=80)

    samples: tuple[Emoji, ...] = (
        Emoji("rocket"),
        Emoji("rainbow_flag"),
        Emoji("family_man_woman_girl_boy"),
        Emoji("flag_for_china"),
        Emoji("keycap_1"),
        Emoji("warning"),
        Emoji("warning", variant="text"),
        Emoji("warning", variant="emoji"),
        Emoji("information"),
        Emoji("information", variant="text"),
        Emoji("information", variant="emoji"),
    )
    for emoji in samples:
        expected = cell_len(str(emoji), unicode_version=version)
        measured = Measurement.get(console, console.options, emoji)
        assert measured == Measurement(expected, expected)


def test_emoji_measure_reflects_unicode_version_changes_without_stale_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reusing one Emoji instance reflects active UNICODE_VERSION changes dynamically."""
    console = _make_console(width=80)
    rocket = Emoji("rocket")

    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    assert Measurement.get(console, console.options, rocket) == Measurement(1, 1)

    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    assert Measurement.get(console, console.options, rocket) == Measurement(2, 2)


def _make_variant_console(emoji_variant: EmojiVariant) -> Console:
    return Console(
        file=io.StringIO(),
        width=80,
        height=25,
        force_terminal=False,
        legacy_windows=False,
        color_system=None,
        emoji_variant=emoji_variant,
        _environ={},
    )


def test_emoji_variant_keycap_inserts_vs_before_combining_keycap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Variant selectors on keycaps are placed before U+20E3, never after it."""
    monkeypatch.delenv("UNICODE_VERSION", raising=False)
    console = _make_console(width=80)

    digit_one_emoji = Emoji("keycap_digit_one", variant="emoji")
    assert str(digit_one_emoji) == "1\ufe0f\u20e3"
    assert cell_len(str(digit_one_emoji)) == 2
    assert Measurement.get(console, console.options, digit_one_emoji) == Measurement(
        2, 2
    )
    assert Emoji.replace(":keycap_digit_one-emoji:") == "1\ufe0f\u20e3"
    assert (
        _make_variant_console("emoji").render_str(":keycap_digit_one:").plain
        == "1\ufe0f\u20e3"
    )

    keycap_1_emoji = Emoji("keycap_1", variant="emoji")
    assert str(keycap_1_emoji) == "1\ufe0f\u20e3"
    assert Emoji.replace(":keycap_1-emoji:") == "1\ufe0f\u20e3"
    assert cell_len(str(keycap_1_emoji)) == 2
    assert Measurement.get(console, console.options, keycap_1_emoji) == Measurement(
        2, 2
    )

    keycap_1_text = Emoji("keycap_1", variant="text")
    assert str(keycap_1_text) == "1\ufe0e\u20e3"
    assert cell_len(str(keycap_1_text)) == 1
    assert Measurement.get(console, console.options, keycap_1_text) == Measurement(1, 1)
    assert Emoji.replace(":one-text:") == "1\ufe0e\u20e3"
    assert (
        _make_variant_console("text").render_str(":keycap_1:").plain == "1\ufe0e\u20e3"
    )

    digit_one_text = Emoji("keycap_digit_one", variant="text")
    assert str(digit_one_text) == "1\ufe0e\u20e3"
    assert cell_len(str(digit_one_text)) == 1
    assert Measurement.get(console, console.options, digit_one_text) == Measurement(
        1, 1
    )

    assert str(Emoji("keycap_number_sign", variant="emoji")) == "#\ufe0f\u20e3"
    assert str(Emoji("keycap_asterisk", variant="emoji")) == "*\ufe0f\u20e3"


def test_emoji_variant_replaces_trailing_vs_without_stacking() -> None:
    """Non-ZWJ trailing variation selectors are replaced instead of stacked."""
    assert _apply_emoji_variant("\u26a0\ufe0f", "\ufe0f") == "\u26a0\ufe0f"
    assert _apply_emoji_variant("\u26a0\ufe0f", "\ufe0e") == "\u26a0\ufe0e"
    assert _apply_emoji_variant("\u26a0\ufe0e", "\ufe0f") == "\u26a0\ufe0f"

    warning_text = Emoji("warning", variant="text")
    assert str(warning_text) == "\u26a0\ufe0e"
    assert Emoji.replace(":warning-text:") == "\u26a0\ufe0e"
    assert _make_variant_console("text").render_str(":warning:").plain == "\u26a0\ufe0e"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("rainbow_flag", "🏳\ufe0f\u200d🌈"),
        ("woman_technologist", "👩\u200d💻"),
        ("family_man_woman_girl_boy", "👨\u200d👩\u200d👧\u200d👦"),
        ("woman_biking", "🚴\u200d♀\ufe0f"),
        ("pirate_flag", "🏴\u200d☠\ufe0f"),
        ("man_detective", "🕵\ufe0f\u200d♂\ufe0f"),
        ("eye_in_speech_bubble", "👁\ufe0f\u200d🗨\ufe0f"),
        ("flag_for_china", "🇨🇳"),
        ("england", "🏴\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f"),
        ("scotland", "🏴\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f"),
        ("wales", "🏴\U000e0067\U000e0062\U000e0077\U000e006c\U000e0073\U000e007f"),
        ("thumbs_up_dark_skin_tone", "👍🏿"),
        ("victory_hand_dark_skin_tone", "✌🏿"),
    ],
)
@pytest.mark.parametrize("variant", ["emoji", "text"])
def test_emoji_variant_preserves_emoji_only_multi_codepoint_sequences(
    name: str,
    expected: str,
    variant: EmojiVariant,
) -> None:
    """ZWJ, tag-flag, RI-flag, and skin-tone sequences stay unchanged under variants."""
    assert str(Emoji(name, variant=variant)) == expected
    assert Emoji.replace(f":{name}-{variant}:") == expected
    assert _make_variant_console(variant).render_str(f":{name}:").plain == expected


@pytest.mark.parametrize(
    ("name", "variant", "expected"),
    [
        ("vampire", "text", "🧛\ufe0e"),
        ("vampire", "emoji", "🧛\ufe0f"),
        ("information", "emoji", "\u2139\ufe0f"),
        ("information", "text", "\u2139\ufe0e"),
        ("rocket", "text", "🚀\ufe0e"),
        ("rocket", "emoji", "🚀\ufe0f"),
    ],
)
def test_emoji_variant_preserves_single_codepoint_behavior(
    name: str,
    variant: EmojiVariant,
    expected: str,
) -> None:
    """Single-codepoint emojis preserve exact upstream VS15/VS16 appending behavior."""
    assert str(Emoji(name, variant=variant)) == expected
    assert Emoji.replace(f":{name}-{variant}:") == expected
    assert _make_variant_console(variant).render_str(f":{name}:").plain == expected


@pytest.mark.parametrize("variant", ["emoji", "text"])
def test_all_emoji_entries_variants_never_produce_invalid_sequences(
    variant: EmojiVariant,
) -> None:
    """Every EMOJI entry with emoji/text variant avoids invalid UTS #51 sequences."""
    forbidden = (
        "\ufe0f\ufe0f",
        "\ufe0f\ufe0e",
        "\ufe0e\ufe0f",
        "\ufe0e\ufe0e",
        "\u20e3\ufe0f",
        "\u20e3\ufe0e",
        "\U000e007f\ufe0f",
        "\U000e007f\ufe0e",
    )
    for name, raw in EMOJI.items():
        from_init = str(Emoji(name, variant=variant))
        from_replace = Emoji.replace(f":{name}-{variant}:")
        assert from_init == from_replace, f"Mismatch for {name!r} ({variant})"
        for bad in forbidden:
            assert (
                bad not in from_init
            ), f"Invalid sequence {bad!r} in {name!r} ({variant}): {from_init!r}"
        if "\u200d" in raw:
            assert (
                from_init == raw
            ), f"ZWJ altered for {name!r} ({variant}): {from_init!r}"
            assert "\ufe0e" not in from_init, f"VS15 in ZWJ {name!r}: {from_init!r}"
        if len(raw) > 1 and "\U0001f3fb" <= raw[-1] <= "\U0001f3ff":
            assert (
                from_init == raw
            ), f"Skin-tone modifier altered for {name!r} ({variant}): {from_init!r}"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("状态:正常:white_check_mark:", "状态:正常✅"),
        ("状态:正常，节点:rocket:", "状态:正常，节点🚀"),
        ("状态:正常:warning-emoji:", "状态:正常\u26a0\ufe0f"),
        ("状态:正常:warning-text:", "状态:正常\u26a0\ufe0e"),
        ("进度:100%:white_check_mark:", "进度:100%✅"),
        (r"D:\项目:rocket:", "D:\\项目🚀"),
        ("[12:34]:rocket:", "[12:34]🚀"),
        ("https://example.com:rocket:", "https://example.com🚀"),
    ],
)
def test_emoji_replace_cjk_and_delimited_text_after_ascii_colon(
    source: str,
    expected: str,
) -> None:
    """ASCII colons before CJK, URLs, paths, percents, or brackets never swallow emojis."""
    assert Emoji.replace(source) == expected


def test_emoji_replace_markup_and_default_variant_after_cjk_colon() -> None:
    """Markup rendering and default_variant work when an ASCII colon precedes CJK text."""
    rendered = markup.render("[bold]状态:正常:white_check_mark:[/]")
    assert rendered.plain == "状态:正常✅"
    assert len(rendered.spans) == 1
    assert rendered.spans[0].start == 0
    assert rendered.spans[0].end == len("状态:正常✅")

    assert (
        _emoji_replace("状态:正常:warning:", default_variant="emoji")
        == "状态:正常\u26a0\ufe0f"
    )
    assert (
        _emoji_replace("状态:正常:warning:", default_variant="text")
        == "状态:正常\u26a0\ufe0e"
    )
    assert (
        _emoji_replace("状态:正常:warning-text:", default_variant="emoji")
        == "状态:正常\u26a0\ufe0e"
    )
    assert (
        _emoji_replace("状态:正常:warning-emoji:", default_variant="text")
        == "状态:正常\u26a0\ufe0f"
    )
    assert (
        _emoji_replace("状态:正常:warning:", default_variant="unknown")
        == "状态:正常\u26a0"
    )


@pytest.mark.parametrize(
    "text",
    [
        "user:profile:id:123",
        "MyClass::new: invalid",
        "16:00:05",
        "状态:正常",
        "plain text without colons",
    ],
)
def test_emoji_replace_no_false_positives(text: str) -> None:
    """Non-emoji colon sequences, scope operators, and timestamps remain unchanged."""
    assert Emoji.replace(text) == text
    assert _emoji_replace(text, default_variant="emoji") == text


def test_emoji_replace_exhaustive_all_keys_and_uppercase() -> None:
    """Every single one of the 3,608 EMOJI keys and its uppercase form resolves identically."""
    assert len(EMOJI) == 3608
    for name, char in EMOJI.items():
        assert Emoji.replace(f":{name}:") == char, f"Failed lowercase key {name!r}"
        assert (
            Emoji.replace(f":{name.upper()}:") == char
        ), f"Failed uppercase key {name.upper()!r}"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (":e-mail-emoji:", f"{EMOJI['e-mail']}\ufe0f"),
        (":t-rex-text:", f"{EMOJI['t-rex']}\ufe0e"),
        (":-1:", EMOJI["-1"]),
        (":-1-emoji:", f"{EMOJI['-1']}\ufe0f"),
        (":warning-foo:", ":warning-foo:"),
        (":-emoji:", ":-emoji:"),
    ],
)
def test_emoji_replace_hyphenated_names_and_variants(
    source: str,
    expected: str,
) -> None:
    """Hyphenated emoji names and explicit/invalid variant suffixes parse accurately."""
    assert Emoji.replace(source) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (":côte_d’ivoire:", EMOJI["côte_d’ivoire"]),
        (":CÔTE_D’IVOIRE:", EMOJI["côte_d’ivoire"]),
        (":åland_islands:", EMOJI["åland_islands"]),
        (":ÅLAND_ISLANDS:", EMOJI["åland_islands"]),
        (":são_tomé_&_príncipe:", EMOJI["são_tomé_&_príncipe"]),
        (":SÃO_TOMÉ_&_PRÍNCIPE:", EMOJI["são_tomé_&_príncipe"]),
        (":curaçao:", EMOJI["curaçao"]),
        (":réunion:", EMOJI["réunion"]),
        (":eight_o’clock:", EMOJI["eight_o’clock"]),
    ],
)
def test_emoji_replace_non_ascii_keys_and_uppercase(
    source: str,
    expected: str,
) -> None:
    """Non-ASCII accented and curly-apostrophe emoji keys match in lower and upper case."""
    assert Emoji.replace(source) == expected


def test_emoji_replace_custom_emoji_sub_compatibility() -> None:
    """Custom _emoji_sub parameter remains supported for default and explicit variants."""
    custom_pattern = re.compile(r"(:([a-z_]+)(?:(?:\-)(emoji|text))?:)")
    calls: list[str] = []

    def spy_sub(repl: _ReSubCallable, text: str) -> str:
        calls.append(text)
        return custom_pattern.sub(repl, text)

    assert _emoji_replace("状态:正常:rocket:", _emoji_sub=spy_sub) == "状态:正常🚀"
    assert (
        _emoji_replace(
            "状态:正常:warning:",
            default_variant="emoji",
            _emoji_sub=spy_sub,
        )
        == "状态:正常\u26a0\ufe0f"
    )
    assert (
        _emoji_replace(
            "状态:正常:warning-text:",
            default_variant="emoji",
            _emoji_sub=spy_sub,
        )
        == "状态:正常\u26a0\ufe0e"
    )
    assert calls == [
        "状态:正常:rocket:",
        "状态:正常:warning:",
        "状态:正常:warning-text:",
    ]


@pytest.mark.parametrize("default_variant", [None, "emoji", "text"])
def test_emoji_replace_two_colon_fast_miss_guard_returns_same_str_without_regex(
    monkeypatch: pytest.MonkeyPatch,
    default_variant: str | None,
) -> None:
    """2-colon non-emoji strings return the exact same str object without invoking regex substitution."""
    samples = [
        "".join(["16", ":00:05"]),
        "".join(["23", ":59:59"]),
        "".join(["foo", ":unknown_code:bar"]),
        "".join([":warning", "-EMOJI:"]),
        "".join([":", ":"]),
    ]

    # Ensure lazy state is loaded, then guard replace_default against invocation
    emoji_replace_module._load_emoji()
    state = emoji_replace_module._EMOJI_STATE
    assert state is not None
    real_get, _real_replace_default = state

    def fail_replace_default(_match: re.Match[str]) -> str:
        raise AssertionError(
            "2-colon fast miss guard should return before invoking _EMOJI_RE.sub"
        )

    monkeypatch.setattr(
        emoji_replace_module, "_EMOJI_STATE", (real_get, fail_replace_default)
    )

    for sample in samples:
        result = _emoji_replace(sample, default_variant=default_variant)
        assert result is sample


def test_emoji_replace_two_colon_hits_variants_and_three_plus_colons() -> None:
    """Valid 2-colon numeric/uppercase/variant emojis and 3+ colon strings still replace accurately."""
    # Numeric emojis inside timestamp-like strings
    assert _emoji_replace("16:100:05") == "16💯05"
    assert _emoji_replace("16:100:05", default_variant="emoji") == "16💯\ufe0f05"
    assert _emoji_replace("16:100:05", default_variant="text") == "16💯\ufe0e05"
    assert _emoji_replace("a:1234:b") == "a🔢b"
    assert _emoji_replace("a:1234:b", default_variant="emoji") == "a🔢\ufe0f" + "b"

    # Uppercase emoji codes
    assert _emoji_replace(":SMILE:") == EMOJI["smile"]
    assert (
        _emoji_replace(":SMILE:", default_variant="emoji") == f"{EMOJI['smile']}\ufe0f"
    )

    # Explicit variant suffixes (2 colons)
    assert _emoji_replace(":warning-text:") == "\u26a0\ufe0e"
    assert _emoji_replace(":warning-text:", default_variant="emoji") == "\u26a0\ufe0e"
    assert _emoji_replace(":warning-emoji:") == "\u26a0\ufe0f"
    assert _emoji_replace(":warning-emoji:", default_variant="text") == "\u26a0\ufe0f"
    assert _emoji_replace(":information-emoji:") == "\u2139\ufe0f"
    assert _emoji_replace(":unknown-emoji:") == ":unknown-emoji:"

    # 3+ colons fall through cleanly to _EMOJI_RE.sub
    assert _emoji_replace("a:00:smile:b") == "a:00:smile:b"
    assert _emoji_replace("a:00:b:smile:") == f"a:00:b{EMOJI['smile']}"
    assert _emoji_replace("状态:正常:white_check_mark:") == "状态:正常✅"


@pytest.mark.parametrize("default_variant", [None, "emoji", "text"])
def test_emoji_replace_custom_emoji_sub_still_called_on_two_colon_miss(
    default_variant: str | None,
) -> None:
    """Passing a custom _emoji_sub bypasses the default-regex 2-colon miss guard."""
    seen: list[str] = []

    def custom_sub(repl: _ReSubCallable, text: str) -> str:
        seen.append(text)
        return emoji_replace_module._EMOJI_RE.sub(repl, text)

    for sample in ("16:00:05", "23:59:59", "foo:unknown_code:bar"):
        assert (
            _emoji_replace(
                sample, default_variant=default_variant, _emoji_sub=custom_sub
            )
            == sample
        )

    assert seen == ["16:00:05", "23:59:59", "foo:unknown_code:bar"]
