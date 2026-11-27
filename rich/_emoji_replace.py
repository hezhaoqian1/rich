import re
from typing import Callable, Match

_ReStringMatch = Match[str]  # regex match object
_ReSubCallable = Callable[[_ReStringMatch], str]  # Callable invoked by re.sub
_EmojiSubMethod = Callable[[_ReSubCallable, str], str]  # Sub method of a compiled re


_VARIANTS = {"text": "\ufe0e", "emoji": "\ufe0f"}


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

    def do_replace(match: Match[str]) -> str:
        emoji_code, emoji_name, variant = match.groups()
        try:
            return get_emoji(emoji_name.lower()) + get_variant(
                variant, default_variant_code
            )
        except KeyError:
            return emoji_code

    return _emoji_sub(do_replace, text)
