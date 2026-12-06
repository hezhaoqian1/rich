"""Regression tests for wide-char / CJK / emoji handling in rich.prompt."""

from __future__ import annotations

import io
from typing import TextIO

import pytest

from rich.cells import cell_len
from rich.console import Console
from rich.emoji import EmojiVariant
from rich.errors import MarkupError
from rich.prompt import (
    Confirm,
    FloatPrompt,
    IntPrompt,
    InvalidResponse,
    Prompt,
    PromptBase,
)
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
    emoji: bool = True,
    emoji_variant: EmojiVariant | None = None,
    markup: bool = True,
    width: int = 80,
) -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=width,
        height=25,
        force_terminal=False,
        legacy_windows=False,
        color_system=None,
        emoji=emoji,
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


def test_confirm_console_markup_false_keeps_literal_tags_and_emoji_variant() -> None:
    console, buf = _make_console(emoji_variant="emoji", markup=False)

    answer = Confirm.ask(
        "[bold]:warning: 请选择环境[/bold]",
        console=console,
        default=True,
        stream=_bounded_stream("foo\nNO\ny\n"),
    )

    assert answer is True
    expected_prompt = "[bold]\u26a0\ufe0f 请选择环境[/bold] [y/n] (y): "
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


@pytest.mark.parametrize(
    ("prompt_text", "expected_plain", "emoji_variant"),
    [
        (
            "请输入 Redis 键名 (示例 app:id:100)",
            "请输入 Redis 键名 (示例 app:id:100)",
            None,
        ),
        (
            "[bold]请输入键名[/bold] (app:id:100 :ok: :100: :warning:)",
            "请输入键名 (app:id:100 :ok: :100: :warning:)",
            None,
        ),
        (
            "[cyan]确认键名[/cyan] :id: :ok: :100: :warning:",
            "确认键名 :id: :ok: :100: :warning:",
            "emoji",
        ),
        (
            "[cyan]确认键名[/cyan] :id: :ok: :100: :warning:",
            "确认键名 :id: :ok: :100: :warning:",
            "text",
        ),
    ],
)
def test_prompt_ask_console_emoji_false_preserves_shortcodes(
    prompt_text: str,
    expected_plain: str,
    emoji_variant: EmojiVariant | None,
) -> None:
    console, buf = _make_console(emoji=False, emoji_variant=emoji_variant)

    result = Prompt.ask(
        prompt_text,
        console=console,
        default="app:id:100",
        stream=_bounded_stream("app:id:200\n"),
    )

    assert result == "app:id:200"
    assert buf.getvalue() == f"{expected_plain} (app:id:100): "

    # Output prefix must match console.print() for the same prompt string.
    ref_console, ref_buf = _make_console(emoji=False, emoji_variant=emoji_variant)
    ref_console.print(prompt_text, end=" (app:id:100): ")
    assert buf.getvalue() == ref_buf.getvalue()


def test_prompt_console_emoji_false_still_applies_markup_spans() -> None:
    console, _buf = _make_console(emoji=False)
    prompt_obj = Prompt(
        "[bold]请输入 Redis 键名[/bold] (示例 app:id:100 :ok: :100: :warning:)",
        console=console,
    )

    assert (
        prompt_obj.prompt.plain
        == "请输入 Redis 键名 (示例 app:id:100 :ok: :100: :warning:)"
    )
    assert len(prompt_obj.prompt.spans) == 1
    assert prompt_obj.prompt.spans[0].style == "bold"


@pytest.mark.parametrize("markup", [True, False])
@pytest.mark.parametrize("emoji_variant", [None, "emoji", "text"])
def test_confirm_ask_console_emoji_false_preserves_shortcodes(
    markup: bool,
    emoji_variant: EmojiVariant | None,
) -> None:
    console, buf = _make_console(
        emoji=False,
        emoji_variant=emoji_variant,
        markup=markup,
        width=100,
    )

    answer = Confirm.ask(
        "[bold]确认清理 Redis 键[/bold] (示例 app:id:100 :ok: :100: :warning:)",
        console=console,
        default=True,
        stream=_bounded_stream("invalid\ny\n"),
    )

    assert answer is True
    expected_label = "确认清理 Redis 键" if markup else "[bold]确认清理 Redis 键[/bold]"
    expected_prompt = (
        f"{expected_label} (示例 app:id:100 :ok: :100: :warning:) [y/n] (y): "
    )
    assert buf.getvalue() == (
        f"{expected_prompt}Please enter Y or N\n{expected_prompt}"
    )


@pytest.mark.parametrize("emoji_variant", [None, "emoji", "text"])
def test_int_prompt_ask_console_emoji_false_preserves_shortcodes(
    emoji_variant: EmojiVariant | None,
) -> None:
    console, buf = _make_console(emoji=False, emoji_variant=emoji_variant)

    result = IntPrompt.ask(
        "[bold]请输入缓存 TTL[/bold] (键 app:id:100 / :ok: / :100: / :warning:)",
        console=console,
        default=60,
        stream=_bounded_stream("bad\n120\n"),
    )

    assert result == 120
    expected_prompt = "请输入缓存 TTL (键 app:id:100 / :ok: / :100: / :warning:) (60): "
    assert buf.getvalue() == (
        f"{expected_prompt}Please enter a valid integer number\n{expected_prompt}"
    )


@pytest.mark.parametrize("emoji_variant", [None, "emoji", "text"])
def test_float_prompt_ask_console_emoji_false_preserves_shortcodes(
    emoji_variant: EmojiVariant | None,
) -> None:
    console, buf = _make_console(emoji=False, emoji_variant=emoji_variant)

    result = FloatPrompt.ask(
        "[bold]请输入采样阈值[/bold] (指标 app:id:100 / :ok: / :100: / :warning:)",
        console=console,
        default=0.5,
        stream=_bounded_stream("bad\n0.75\n"),
    )

    assert result == 0.75
    expected_prompt = (
        "请输入采样阈值 (指标 app:id:100 / :ok: / :100: / :warning:) (0.5): "
    )
    assert buf.getvalue() == (
        f"{expected_prompt}Please enter a number\n{expected_prompt}"
    )


@pytest.mark.parametrize(
    ("emoji_variant", "id_emoji", "ok_emoji", "hundred_emoji", "warn_emoji"),
    [
        (None, "\U0001f194", "\U0001f197", "\U0001f4af", "\u26a0"),
        (
            "emoji",
            "\U0001f194\ufe0f",
            "\U0001f197\ufe0f",
            "\U0001f4af\ufe0f",
            "\u26a0\ufe0f",
        ),
        (
            "text",
            "\U0001f194\ufe0e",
            "\U0001f197\ufe0e",
            "\U0001f4af\ufe0e",
            "\u26a0\ufe0e",
        ),
    ],
)
def test_prompt_subclasses_console_emoji_true_renders_emoji_and_variant(
    emoji_variant: EmojiVariant | None,
    id_emoji: str,
    ok_emoji: str,
    hundred_emoji: str,
    warn_emoji: str,
) -> None:
    prompt_text = "[bold]检查[/bold] app:id:100 :ok: :100: :warning:"
    expected_rendered = f"检查 app{id_emoji}100 {ok_emoji} {hundred_emoji} {warn_emoji}"

    p_console, p_buf = _make_console(emoji=True, emoji_variant=emoji_variant)
    assert (
        Prompt.ask(
            prompt_text,
            console=p_console,
            stream=_bounded_stream("done\n"),
        )
        == "done"
    )
    assert p_buf.getvalue() == f"{expected_rendered}: "

    c_console, c_buf = _make_console(emoji=True, emoji_variant=emoji_variant)
    assert (
        Confirm.ask(
            prompt_text,
            console=c_console,
            stream=_bounded_stream("y\n"),
        )
        is True
    )
    assert c_buf.getvalue() == f"{expected_rendered} [y/n]: "

    i_console, i_buf = _make_console(emoji=True, emoji_variant=emoji_variant)
    assert (
        IntPrompt.ask(
            prompt_text,
            console=i_console,
            stream=_bounded_stream("7\n"),
        )
        == 7
    )
    assert i_buf.getvalue() == f"{expected_rendered}: "

    f_console, f_buf = _make_console(emoji=True, emoji_variant=emoji_variant)
    assert (
        FloatPrompt.ask(
            prompt_text,
            console=f_console,
            stream=_bounded_stream("3.5\n"),
        )
        == 3.5
    )
    assert f_buf.getvalue() == f"{expected_rendered}: "

    # Must match console.print() for the same prompt string and emoji_variant.
    ref_console, ref_buf = _make_console(emoji=True, emoji_variant=emoji_variant)
    ref_console.print(prompt_text, end=": ")
    assert p_buf.getvalue() == ref_buf.getvalue()


def test_prompt_on_validate_error_consistent_with_console_emoji_false() -> None:
    class _RedisKeyIntPrompt(PromptBase[int]):
        response_type = int
        validate_error_message = (
            "[prompt.invalid]格式错误 (示例 app:id:100 :ok: :100: :warning:)"
        )

    console, buf = _make_console(emoji=False)
    result = _RedisKeyIntPrompt.ask(
        "[bold]请输入数字[/bold] (示例 app:id:100 :ok: :100: :warning:)",
        console=console,
        stream=_bounded_stream("bad\n42\n"),
    )

    assert result == 42
    expected_prompt = "请输入数字 (示例 app:id:100 :ok: :100: :warning:): "
    expected_error = "格式错误 (示例 app:id:100 :ok: :100: :warning:)\n"
    assert buf.getvalue() == f"{expected_prompt}{expected_error}{expected_prompt}"


@pytest.mark.parametrize(
    "prompt_text",
    [
        "删除文件 [/tmp/测试.txt]",
        "请选择环境 [dev/测试]",
        "[@张三] 请输入备注 [#1]",
        "覆盖 [/etc/hosts]",
        r"转义 \[escaped] 路径 [/var/log/应用.log]",
    ],
)
def test_prompt_ask_console_markup_false_preserves_brackets(
    prompt_text: str,
) -> None:
    console, buf = _make_console(markup=False)
    prompt_obj = Prompt(prompt_text, console=console)
    assert prompt_obj.prompt.plain == prompt_text
    assert prompt_obj.prompt.style == "prompt"
    assert prompt_obj.prompt.spans == []

    result = Prompt.ask(
        prompt_text,
        console=console,
        stream=_bounded_stream("ok\n"),
    )

    assert result == "ok"
    assert buf.getvalue() == f"{prompt_text}: "

    # Output prefix must match console.print(..., highlight=False) for the same prompt.
    ref_console, ref_buf = _make_console(markup=False)
    ref_console.print(prompt_text, highlight=False, end=": ")
    assert buf.getvalue() == ref_buf.getvalue()


def test_prompt_subclasses_console_markup_false_preserve_brackets_and_errors() -> None:
    c_console, c_buf = _make_console(markup=False)
    assert (
        Confirm.ask(
            "覆盖 [/etc/hosts]",
            console=c_console,
            stream=_bounded_stream("bad\ny\n"),
        )
        is True
    )
    c_prompt = "覆盖 [/etc/hosts] [y/n]: "
    assert c_buf.getvalue() == f"{c_prompt}Please enter Y or N\n{c_prompt}"

    i_console, i_buf = _make_console(markup=False)
    assert (
        IntPrompt.ask(
            "删除文件 [/tmp/测试.txt] 重试次数 [#1]",
            console=i_console,
            stream=_bounded_stream("nope\n3\n"),
        )
        == 3
    )
    i_prompt = "删除文件 [/tmp/测试.txt] 重试次数 [#1]: "
    assert (
        i_buf.getvalue() == f"{i_prompt}Please enter a valid integer number\n{i_prompt}"
    )

    f_console, f_buf = _make_console(markup=False)
    assert (
        FloatPrompt.ask(
            "[@张三] 请选择环境 [dev/测试] 阈值",
            console=f_console,
            stream=_bounded_stream("nope\n0.5\n"),
        )
        == 0.5
    )
    f_prompt = "[@张三] 请选择环境 [dev/测试] 阈值: "
    assert f_buf.getvalue() == f"{f_prompt}Please enter a number\n{f_prompt}"


@pytest.mark.parametrize(
    ("emoji_variant", "expected_warning"),
    [
        (None, "\u26a0"),
        ("emoji", "\u26a0\ufe0f"),
        ("text", "\u26a0\ufe0e"),
    ],
)
def test_prompt_console_markup_false_emoji_true_keeps_brackets_replaces_emoji(
    emoji_variant: EmojiVariant | None,
    expected_warning: str,
) -> None:
    console, buf = _make_console(
        markup=False,
        emoji=True,
        emoji_variant=emoji_variant,
    )
    prompt_text = (
        r":warning: 删除文件 [/tmp/测试.txt] [dev/测试] [@张三] [#1] \[escaped] :smile:"
    )
    expected_smile = (
        "\U0001f604\ufe0f"
        if emoji_variant == "emoji"
        else "\U0001f604\ufe0e" if emoji_variant == "text" else "\U0001f604"
    )
    expected_plain = (
        f"{expected_warning} 删除文件 [/tmp/测试.txt] [dev/测试] "
        f"[@张三] [#1] \\[escaped] {expected_smile}"
    )

    prompt_obj = Prompt(prompt_text, console=console)
    assert prompt_obj.prompt.plain == expected_plain
    assert prompt_obj.prompt.style == "prompt"
    assert prompt_obj.prompt.spans == []

    result = prompt_obj(stream=_bounded_stream("yes\n"))
    assert result == "yes"
    assert buf.getvalue() == f"{expected_plain}: "


@pytest.mark.parametrize("emoji_variant", [None, "emoji", "text"])
def test_prompt_console_markup_false_emoji_false_preserves_brackets_and_shortcodes(
    emoji_variant: EmojiVariant | None,
) -> None:
    console, buf = _make_console(
        markup=False,
        emoji=False,
        emoji_variant=emoji_variant,
    )
    prompt_text = (
        "删除文件 [/tmp/测试.txt] [dev/测试] [@张三] [#1] app:id:100 :ok: :smile:"
    )

    prompt_obj = Prompt(prompt_text, console=console)
    assert prompt_obj.prompt.plain == prompt_text
    assert prompt_obj.prompt.style == "prompt"
    assert prompt_obj.prompt.spans == []

    result = prompt_obj(stream=_bounded_stream("done\n"))
    assert result == "done"
    assert buf.getvalue() == f"{prompt_text}: "


def test_prompt_console_markup_true_positive_control() -> None:
    console, buf = _make_console(markup=True, emoji=True)

    prompt_obj = Prompt("[bold]删除[/bold] :smile:", console=console)
    assert prompt_obj.prompt.plain == "删除 \U0001f604"
    assert prompt_obj.prompt.style == "prompt"
    assert len(prompt_obj.prompt.spans) == 1
    assert prompt_obj.prompt.spans[0].style == "bold"

    assert prompt_obj(stream=_bounded_stream("ok\n")) == "ok"
    assert buf.getvalue() == "删除 \U0001f604: "

    with pytest.raises(MarkupError):
        Prompt("删除文件 [/tmp/测试.txt]", console=console)


def test_prompt_console_markup_false_preserves_text_instance_untouched() -> None:
    console, buf = _make_console(markup=False, emoji=True)
    original = Text("删除文件 [/tmp/测试.txt] :smile:", style="bold cyan")

    prompt_obj = Prompt(original, console=console)
    assert prompt_obj.prompt is original
    assert prompt_obj(stream=_bounded_stream("ok\n")) == "ok"
    assert original.plain == "删除文件 [/tmp/测试.txt] :smile:"
    assert original.style == "bold cyan"
    assert buf.getvalue() == "删除文件 [/tmp/测试.txt] :smile:: "


@pytest.mark.parametrize(
    ("markup", "emoji", "prompt_text", "expected_output"),
    [
        (
            False,
            True,
            "删除 [/tmp/测试.txt] :warning: : ",
            "删除 [/tmp/测试.txt] \u26a0\ufe0f : ",
        ),
        (
            False,
            False,
            "删除 [/tmp/测试.txt] [dev/测试] app:id:100 :ok: : ",
            "删除 [/tmp/测试.txt] [dev/测试] app:id:100 :ok: : ",
        ),
        (
            True,
            False,
            "[bold]删除[/bold] app:id:100 :ok: : ",
            "删除 app:id:100 :ok: : ",
        ),
        (
            True,
            True,
            "[bold]删除[/bold] :warning: : ",
            "删除 \u26a0\ufe0f : ",
        ),
    ],
)
def test_prompt_base_get_input_respects_console_markup_and_emoji(
    markup: bool,
    emoji: bool,
    prompt_text: str,
    expected_output: str,
) -> None:
    console, buf = _make_console(
        markup=markup,
        emoji=emoji,
        emoji_variant="emoji",
    )

    result = PromptBase.get_input(
        console,
        prompt_text,
        False,
        stream=_bounded_stream("answer\n"),
    )

    assert result == "answer\n"
    assert buf.getvalue() == expected_output


def test_prompt_base_get_input_text_object_with_markup_false() -> None:
    console, buf = _make_console(markup=False, emoji=False)
    prompt_text = Text("覆盖 [/etc/hosts] : ", style="prompt")

    result = PromptBase.get_input(
        console,
        prompt_text,
        False,
        stream=_bounded_stream("y\n"),
    )

    assert result == "y\n"
    assert buf.getvalue() == "覆盖 [/etc/hosts] : "


def test_prompt_on_validate_error_keeps_styled_markup_when_console_markup_false() -> (
    None
):
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=80,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        _environ={},
    )

    answer = Confirm.ask(
        "覆盖 [/etc/hosts]",
        console=console,
        stream=_bounded_stream("bad\ny\n"),
    )

    assert answer is True
    output = buf.getvalue()
    assert "覆盖 [/etc/hosts]" in output
    assert "[prompt.invalid]" not in output
    assert "\x1b[31mPlease enter Y or N\x1b[0m\n" in output


def test_prompt_on_validate_error_custom_invalid_response_respects_markup_false() -> (
    None
):
    class _PathPrompt(Prompt):
        def process_response(self, value: str) -> str:
            value = value.strip()
            if value != "/tmp/ok.txt":
                raise InvalidResponse(f"路径不存在: [{value}]")
            return value

    console, buf = _make_console(markup=False)
    result = _PathPrompt.ask(
        "请输入文件路径 [/tmp/默认.txt]",
        console=console,
        stream=_bounded_stream("/tmp/测试.txt\n/tmp/ok.txt\n"),
    )

    assert result == "/tmp/ok.txt"
    expected_prompt = "请输入文件路径 [/tmp/默认.txt]: "
    assert (
        buf.getvalue()
        == f"{expected_prompt}路径不存在: [/tmp/测试.txt]\n{expected_prompt}"
    )

    class _TextErrorPrompt(Prompt):
        def process_response(self, value: str) -> str:
            value = value.strip()
            if value != "ok":
                raise InvalidResponse(
                    Text(f"路径不存在: [{value}]", style="red"),
                )
            return value

    styled_buf = io.StringIO()
    styled_console = Console(
        file=styled_buf,
        width=80,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        _environ={},
    )
    assert (
        _TextErrorPrompt.ask(
            "请输入路径",
            console=styled_console,
            stream=_bounded_stream("/tmp/测试.txt\nok\n"),
        )
        == "ok"
    )
    assert "\x1b[31m路径不存在: [/tmp/测试.txt]\x1b[0m\n" in styled_buf.getvalue()


def test_prompt_on_validate_error_custom_class_messages_respect_markup_false() -> None:
    class _CustomMessagesIntPrompt(PromptBase[int]):
        response_type = int
        validate_error_message = "格式错误: [/tmp/示例]"
        illegal_choice_message = "非法选项: [bold]"

    console, buf = _make_console(markup=False)
    result = _CustomMessagesIntPrompt.ask(
        "请选择编号 [1/2]",
        console=console,
        choices=["1", "2"],
        stream=_bounded_stream("bad\n99\n1\n"),
    )

    assert result == 1
    expected_prompt = "请选择编号 [1/2] [1/2]: "
    assert buf.getvalue() == (
        f"{expected_prompt}格式错误: [/tmp/示例]\n"
        f"{expected_prompt}非法选项: [bold]\n"
        f"{expected_prompt}"
    )

    styled_buf = io.StringIO()
    styled_console = Console(
        file=styled_buf,
        width=80,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=False,
        highlight=False,
        _environ={},
    )
    assert (
        _CustomMessagesIntPrompt.ask(
            "请选择编号",
            console=styled_console,
            choices=["1", "2"],
            stream=_bounded_stream("bad\n99\n2\n"),
        )
        == 2
    )
    styled_output = styled_buf.getvalue()
    assert "格式错误: [/tmp/示例]\n" in styled_output
    assert "非法选项: [bold]\n" in styled_output
    styled_lines = styled_output.splitlines()
    assert any(line.endswith("格式错误: [/tmp/示例]") for line in styled_lines)
    assert any(line.endswith("非法选项: [bold]") for line in styled_lines)


def test_prompt_on_validate_error_all_builtin_messages_styled_when_markup_false() -> (
    None
):
    def _make_styled_markup_false_console() -> tuple[Console, io.StringIO]:
        buf = io.StringIO()
        console = Console(
            file=buf,
            width=80,
            height=25,
            force_terminal=True,
            legacy_windows=False,
            color_system="truecolor",
            markup=False,
            _environ={},
        )
        return console, buf

    class _BaseValidatePrompt(PromptBase[int]):
        response_type = int

    # 1. PromptBase.validate_error_message
    base_console, base_buf = _make_styled_markup_false_console()
    assert (
        _BaseValidatePrompt.ask(
            "请输入数字 [/tmp/a]",
            console=base_console,
            stream=_bounded_stream("bad\n7\n"),
        )
        == 7
    )
    base_out = base_buf.getvalue()
    assert "[prompt.invalid]" not in base_out
    assert "\x1b[31mPlease enter a valid value\x1b[0m\n" in base_out

    # 2. PromptBase.illegal_choice_message
    choice_console, choice_buf = _make_styled_markup_false_console()
    assert (
        Prompt.ask(
            "请选择环境 [/tmp/a]",
            console=choice_console,
            choices=["开发", "生产"],
            stream=_bounded_stream("未知\n生产\n"),
        )
        == "生产"
    )
    choice_out = choice_buf.getvalue()
    assert "[prompt.invalid.choice]" not in choice_out
    assert "\x1b[31mPlease select one of the available options\x1b[0m\n" in choice_out

    # 3. IntPrompt.validate_error_message
    int_console, int_buf = _make_styled_markup_false_console()
    assert (
        IntPrompt.ask(
            "请输入整数 [/tmp/a]",
            console=int_console,
            stream=_bounded_stream("nope\n42\n"),
        )
        == 42
    )
    int_out = int_buf.getvalue()
    assert "[prompt.invalid]" not in int_out
    assert "\x1b[31mPlease enter a valid integer number\x1b[0m\n" in int_out

    # 4. FloatPrompt.validate_error_message
    float_console, float_buf = _make_styled_markup_false_console()
    assert (
        FloatPrompt.ask(
            "请输入小数 [/tmp/a]",
            console=float_console,
            stream=_bounded_stream("nope\n3.5\n"),
        )
        == 3.5
    )
    float_out = float_buf.getvalue()
    assert "[prompt.invalid]" not in float_out
    assert "\x1b[31mPlease enter a number\x1b[0m\n" in float_out

    # 5. Confirm.validate_error_message
    confirm_console, confirm_buf = _make_styled_markup_false_console()
    assert (
        Confirm.ask(
            "确认覆盖 [/tmp/a]",
            console=confirm_console,
            stream=_bounded_stream("bad\ny\n"),
        )
        is True
    )
    confirm_out = confirm_buf.getvalue()
    assert "[prompt.invalid]" not in confirm_out
    assert "\x1b[31mPlease enter Y or N\x1b[0m\n" in confirm_out


def test_prompt_on_validate_error_custom_invalid_response_parses_markup_when_markup_true() -> (
    None
):
    class _MarkupErrorPrompt(Prompt):
        def process_response(self, value: str) -> str:
            value = value.strip()
            if value != "ok":
                raise InvalidResponse("[red]自定义错误[/red]")
            return value

    buf = io.StringIO()
    console = Console(
        file=buf,
        width=80,
        height=25,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        markup=True,
        _environ={},
    )
    result = _MarkupErrorPrompt.ask(
        "请输入内容",
        console=console,
        stream=_bounded_stream("bad\nok\n"),
    )

    assert result == "ok"
    output = buf.getvalue()
    assert "[red]" not in output
    assert "[/red]" not in output
    assert "\x1b[31m自定义错误\x1b[0m\n" in output
