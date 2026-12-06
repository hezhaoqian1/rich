import re
from typing import Callable, Match

_ReStringMatch = Match[str]  # regex match object
_ReSubCallable = Callable[[_ReStringMatch], str]  # Callable invoked by re.sub
_EmojiSubMethod = Callable[[_ReSubCallable, str], str]  # Sub method of a compiled re


_VARIANTS = {"text": "\ufe0e", "emoji": "\ufe0f"}

_EMOJI_RE = re.compile(
    r"(:([a-zA-Z0-9!#&()*+._ãåçéíôÃÅÇÉÍÔ’\-]*?)(?:(?:\-)(emoji|text))?:)"
)
_DEFAULT_EMOJI_SUB: _EmojiSubMethod = _EMOJI_RE.sub

_EMOJI_STATE: tuple[Callable[[str], str | None], _ReSubCallable] | None = None


def _apply_emoji_variant(char: str, variant_code: str) -> str:
    """Apply a variation selector (VS15/VS16) to an emoji sequence."""
    if not variant_code:
        return char
    if char.endswith("\u20e3"):
        base = char[:-1].rstrip("\ufe0e\ufe0f")
        return f"{base}{variant_code}\u20e3"
    if (
        "\u200d" in char
        or char.endswith("\U000e007f")
        or (len(char) > 1 and "\U0001f3fb" <= char[-1] <= "\U0001f3ff")
        or (
            len(char) == 2
            and "\U0001f1e6" <= char[0] <= "\U0001f1ff"
            and "\U0001f1e6" <= char[1] <= "\U0001f1ff"
        )
    ):
        return char
    if char.endswith(("\ufe0f", "\ufe0e")):
        return f"{char[:-1]}{variant_code}"
    return f"{char}{variant_code}"


def _load_emoji() -> tuple[Callable[[str], str | None], _ReSubCallable]:
    """Lazily load emoji lookup state and the default-variant callback."""
    global _EMOJI_STATE
    state = _EMOJI_STATE
    if state is None:
        from ._emoji_codes import EMOJI

        get_emoji = EMOJI.get
        get_variant = _VARIANTS.get
        apply_variant = _apply_emoji_variant

        def replace_default(match: Match[str]) -> str:
            emoji_code, emoji_name, variant = match.groups()
            emoji = get_emoji(emoji_name.lower())
            if emoji is None:
                return emoji_code
            if variant is None:
                return emoji
            return apply_variant(emoji, get_variant(variant, ""))

        state = (get_emoji, replace_default)
        _EMOJI_STATE = state
    return state


def _emoji_replace(
    text: str,
    default_variant: str | None = None,
    _emoji_sub: _EmojiSubMethod = _DEFAULT_EMOJI_SUB,
) -> str:
    """Replace emoji code in text."""
    first = text.find(":")
    if first == -1:
        return text
    second = text.find(":", first + 1)
    if second == -1:
        return text
    if _emoji_sub is _DEFAULT_EMOJI_SUB and text.find(":", second + 1) == -1:
        inner = text[first + 1 : second]
        if not inner or " " in inner:
            return text
        state = _EMOJI_STATE
        if state is None:
            state = _load_emoji()
        get_emoji, replace_default = state
        if not inner.endswith(("-emoji", "-text")) and get_emoji(inner.lower()) is None:
            return text
    else:
        state = _EMOJI_STATE
        if state is None:
            state = _load_emoji()
        get_emoji, replace_default = state
    default_variant_code = _VARIANTS.get(default_variant, "") if default_variant else ""
    if not default_variant_code:
        return _emoji_sub(replace_default, text)

    get_variant = _VARIANTS.get
    apply_variant = _apply_emoji_variant

    def do_replace(match: Match[str]) -> str:
        emoji_code, emoji_name, variant = match.groups()
        emoji = get_emoji(emoji_name.lower())
        if emoji is None:
            return emoji_code
        variant_code = (
            default_variant_code
            if variant is None
            else get_variant(variant, default_variant_code)
        )
        return apply_variant(emoji, variant_code)

    return _emoji_sub(do_replace, text)
