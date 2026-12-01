"""Regression tests for wide-char / CJK / emoji handling in rich.prompt."""

from __future__ import annotations

import io
from typing import TextIO

import pytest

from rich.cells import cell_len
from rich.console import Console
from rich.emoji import EmojiVariant
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.text import Text


class _BoundedByteBuffer(io.BytesIO):
    """BytesIO that raises EOFError past allowed EOF reads."""

    def __init__(self, payload: bytes, *, max_eof: int = 0) -> None:
        super().__init__(payload)
        self._remaining_eof = max_eof

    def read(self, size: int | None = -1) -> bytes:
        chunk = super().read(size)
        if chunk == b"":
            if self._remaining_eof > 0:
                self._remaining_eof -= 1
                return b""
            raise EOFError("Prompt exhausted test input without accepting a response")
        return chunk

    def read1(self, size: int | None = -1) -> bytes:
        return self.read(size)


def _bounded_stream(initial_value: str = "", *, max_eof: int = 0) -> TextIO:
    """Return a TextIO stream that raises EOFError instead of looping forever at EOF."""
    buf = _BoundedByteBuffer(initial_value.encode("utf-8"), max_eof=max_eof)
    return io.TextIOWrapper(buf, encoding="utf-8")


def _make_console(
    *,
    emoji_variant: EmojiVariant | None = None,
    markup: bool = True,
) -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=80,
        height=25,
        force_terminal=False,
        legacy_windows=False,
        color_system=None,
        emoji_variant=emoji_variant,
        markup=markup,
        _environ={},
    )
    return console, buf


@pytest.mark.parametrize(
    ("emoji_variant", "prompt_text", "expected_emoji", "expected_width"),
    [
        ("emoji", ":warning: 请选择环境", "\u26a0\ufe0f", 2),
        ("text", ":warning: 请选择环境", "\u26a0\ufe0e", 1),
        (None, ":warning: 请选择环境", "\u26a0", 1),
        ("emoji", ":keycap_1: 请输入数量", "1\ufe0f\u20e3", 2),
        ("text", ":keycap_1: 请输入数量", "1\ufe0e\u20e3", 1),
        (None, ":keycap_1: 请输入数量", "1\ufe0f\u20e3", 2),
    ],
)
def test_prompt_ask_respects_console_emoji_variant(
    emoji_variant: EmojiVariant | None,
    prompt_text: str,
    expected_emoji: str,
    expected_width: int,
) -> None:
    console, buf = _make_console(emoji_variant=emoji_variant)
    suffix_label = prompt_text.split(" ", 1)[1]

    result = Prompt.ask(
        prompt_text,
        console=console,
        stream=_bounded_stream("prod\n"),
    )

    assert result == "prod"
    assert cell_len(expected_emoji) == expected_width
    assert buf.getvalue() == f"{expected_emoji} {suffix_label}: "

    # Output prefix must match console.print() for the same prompt string.
    ref_console, ref_buf = _make_console(emoji_variant=emoji_variant)
    ref_console.print(prompt_text, end=": ")
    assert buf.getvalue() == ref_buf.getvalue()


@pytest.mark.parametrize(
    ("emoji_variant", "expected_emoji"),
    [
        ("emoji", "\u26a0\ufe0f"),
        ("text", "\u26a0\ufe0e"),
        (None, "\u26a0"),
    ],
)
def test_confirm_ask_respects_console_emoji_variant(
    emoji_variant: EmojiVariant | None,
    expected_emoji: str,
) -> None:
    console, buf = _make_console(emoji_variant=emoji_variant)

    result = Confirm.ask(
        ":warning: 请选择环境",
        console=console,
        stream=_bounded_stream("y\n"),
    )

    assert result is True
    assert buf.getvalue() == f"{expected_emoji} 请选择环境 [y/n]: "


@pytest.mark.parametrize(
    ("emoji_variant", "prompt_text", "expected_emoji"),
    [
        ("emoji", ":keycap_1: 请输入数量", "1\ufe0f\u20e3"),
        ("text", ":keycap_1: 请输入数量", "1\ufe0e\u20e3"),
        (None, ":keycap_1: 请输入数量", "1\ufe0f\u20e3"),
        ("emoji", ":warning: 请输入数量", "\u26a0\ufe0f"),
        ("text", ":warning: 请输入数量", "\u26a0\ufe0e"),
        (None, ":warning: 请输入数量", "\u26a0"),
    ],
)
def test_int_prompt_ask_respects_console_emoji_variant(
    emoji_variant: EmojiVariant | None,
    prompt_text: str,
    expected_emoji: str,
) -> None:
    console, buf = _make_console(emoji_variant=emoji_variant)

    result = IntPrompt.ask(
        prompt_text,
        console=console,
        stream=_bounded_stream("42\n"),
    )

    assert result == 42
    assert buf.getvalue() == f"{expected_emoji} 请输入数量: "


def test_prompt_preserves_text_instance_untouched() -> None:
    console, buf = _make_console(emoji_variant="emoji")
    original = Text(":warning: 请选择环境", style="bold cyan")

    prompt_obj = Prompt(original, console=console)
    assert prompt_obj.prompt is original

    result = prompt_obj(stream=_bounded_stream("staging\n"))
    assert result == "staging"
    assert original.plain == ":warning: 请选择环境"
    assert original.style == "bold cyan"
    assert buf.getvalue() == ":warning: 请选择环境: "


def test_confirm_console_markup_false_keeps_prompt_markup_and_emoji_variant() -> None:
    console, buf = _make_console(emoji_variant="emoji", markup=False)

    answer = Confirm.ask(
        "[bold]:warning: 请选择环境[/bold]",
        console=console,
        default=True,
        stream=_bounded_stream("foo\nNO\ny\n"),
    )

    assert answer is True
    expected_prompt = "\u26a0\ufe0f 请选择环境 [y/n] (y): "
    expected = (
        f"{expected_prompt}Please enter Y or N\n"
        f"{expected_prompt}Please enter Y or N\n"
        f"{expected_prompt}"
    )
    assert buf.getvalue() == expected


@pytest.mark.parametrize(
    ("choices", "user_input", "expected"),
    [
        (["是(Y)", "否(N)"], "是(Y)\n", True),
        (["是(Y)", "否(N)"], "是(y)\n", True),
        (["是(Y)", "否(N)"], "  是(Y)  \n", True),
        (["是(Y)", "否(N)"], "否(N)\n", False),
        (["是(Y)", "否(N)"], "否(n)\n", False),
        (["是(Y)", "否(N)"], "  否(n)  \n", False),
        (["Y", "N"], "Y\n", True),
        (["Y", "N"], "y\n", True),
        (["Y", "N"], "N\n", False),
        (["Y", "N"], "n\n", False),
        (["Yes", "No"], "Yes\n", True),
        (["Yes", "No"], "yes\n", True),
        (["Yes", "No"], "YES\n", True),
        (["Yes", "No"], "No\n", False),
        (["Yes", "No"], "no\n", False),
        (["Yes", "No"], "NO\n", False),
    ],
)
def test_confirm_bilingual_and_uppercase_choices_accept_all_cases(
    choices: list[str],
    user_input: str,
    expected: bool,
) -> None:
    console, buf = _make_console()

    answer = Confirm.ask(
        "确认发布到生产（主库）？",
        console=console,
        choices=choices,
        stream=_bounded_stream(user_input),
    )

    assert answer is expected
    assert buf.getvalue() == (f"确认发布到生产（主库）？ [{choices[0]}/{choices[1]}]: ")


@pytest.mark.parametrize(
    ("choices", "invalid_and_valid", "expected"),
    [
        (["是(Y)", "否(N)"], "y\n是(Y)\n", True),
        (["是(Y)", "否(N)"], "无效\n否(n)\n", False),
        (["Y", "N"], "yes\nN\n", False),
        (["Yes", "No"], "maybe\nyes\n", True),
    ],
)
def test_confirm_bilingual_and_uppercase_choices_reject_invalid_then_accept(
    choices: list[str],
    invalid_and_valid: str,
    expected: bool,
) -> None:
    console, buf = _make_console()

    answer = Confirm.ask(
        "确认发布到生产（主库）？",
        console=console,
        choices=choices,
        stream=_bounded_stream(invalid_and_valid),
    )

    assert answer is expected
    prompt_str = f"确认发布到生产（主库）？ [{choices[0]}/{choices[1]}]: "
    assert buf.getvalue() == f"{prompt_str}Please enter Y or N\n{prompt_str}"


@pytest.mark.parametrize(
    ("choices", "default", "expected_default_display"),
    [
        (["是(Y)", "否(N)"], True, "(是(Y))"),
        (["是(Y)", "否(N)"], False, "(否(N))"),
        (["Y", "N"], True, "(Y)"),
        (["Y", "N"], False, "(N)"),
        (["Yes", "No"], True, "(Yes)"),
        (["Yes", "No"], False, "(No)"),
    ],
)
def test_confirm_bilingual_and_uppercase_choices_default_and_render_default(
    choices: list[str],
    default: bool,
    expected_default_display: str,
) -> None:
    console, buf = _make_console()

    answer = Confirm.ask(
        "确认发布到生产（主库）？",
        console=console,
        choices=choices,
        default=default,
        stream=_bounded_stream("", max_eof=1),
    )

    assert answer is default
    assert buf.getvalue() == (
        f"确认发布到生产（主库）？ [{choices[0]}/{choices[1]}] "
        f"{expected_default_display}: "
    )


def test_confirm_bilingual_choices_non_empty_input_overrides_default() -> None:
    console, buf = _make_console()

    answer = Confirm.ask(
        "确认发布到生产（主库）？",
        console=console,
        choices=["是(Y)", "否(N)"],
        default=True,
        stream=_bounded_stream("否(n)\n"),
    )

    assert answer is False
    assert buf.getvalue() == "确认发布到生产（主库）？ [是(Y)/否(N)] (是(Y)): "


@pytest.mark.parametrize(
    ("user_input", "expected"),
    [
        ("生产（主库）\n", "生产（主库）"),
        ("测试(Staging)\n", "测试(Staging)"),
        ("测试(staging)\n", "测试(Staging)"),
        ("测试(STAGING)\n", "测试(Staging)"),
        ("未知\n测试(staging)\n", "测试(Staging)"),
    ],
)
def test_prompt_chinese_choices_case_insensitive_returns_canonical_casing(
    user_input: str,
    expected: str,
) -> None:
    console, buf = _make_console()
    choices = ["生产（主库）", "测试(Staging)"]

    result = Prompt.ask(
        "请选择环境",
        console=console,
        choices=choices,
        case_sensitive=False,
        stream=_bounded_stream(user_input),
    )

    assert result == expected
    prompt_str = "请选择环境 [生产（主库）/测试(Staging)]: "
    if user_input.startswith("未知"):
        assert buf.getvalue() == (
            f"{prompt_str}Please select one of the available options\n{prompt_str}"
        )
    else:
        assert buf.getvalue() == prompt_str
