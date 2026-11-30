import re
from typing import Callable, Match

_ReStringMatch = Match[str]  # regex match object
_ReSubCallable = Callable[[_ReStringMatch], str]  # Callable invoked by re.sub
_EmojiSubMethod = Callable[[_ReSubCallable, str], str]  # Sub method of a compiled re


_VARIANTS = {"text": "\ufe0e", "emoji": "\ufe0f"}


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


def _emoji_replace(
    text: str,
    default_variant: str | None = None,
    _emoji_sub: _EmojiSubMethod = re.compile(r"(:(\S*?)(?:(?:\-)(emoji|text))?:)").sub,
) -> str:
    """Replace emoji code in text."""
    if ":" not in text or text.count(":") < 2:
        return text
    from ._emoji_codes import EMOJI

    get_emoji = EMOJI.__getitem__
    get_variant = _VARIANTS.get
    default_variant_code = _VARIANTS.get(default_variant, "") if default_variant else ""
    apply_variant = _apply_emoji_variant

    def do_replace(match: Match[str]) -> str:
        emoji_code, emoji_name, variant = match.groups()
        try:
            emoji = get_emoji(emoji_name.lower())
        except KeyError:
            return emoji_code
        variant_code = get_variant(variant, default_variant_code)
        if not variant_code:
            return emoji
        return apply_variant(emoji, variant_code)

    return _emoji_sub(do_replace, text)
