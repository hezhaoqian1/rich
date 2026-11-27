"""Concise categorized Unicode & wide-character test corpus for Rich."""

from __future__ import annotations

# category -> list of (label, text)
CORPUS: dict[str, list[tuple[str, str]]] = {
    "cjk_ideographs": [
        ("zh_hans", "简体中文测试"),
        ("zh_hant", "繁體中文測試"),
        ("cjk_ext_b", "𠮷𠀀𠮟る𪚲"),
        ("ja_hiragana", "あいうえおこんにちは"),
        ("ja_katakana", "アイウエオターミナル"),
        ("ja_mixed", "日本語テキストの折り返し"),
        ("ko_hangul", "안녕하세요 한글 너비 계산"),
        ("cjk_single", "中"),
    ],
    "cjk_width_forms": [
        ("fullwidth_punct", "，。！？；：「」【】（）"),
        ("fullwidth_ascii", "ＡＢＣ１２３！＠＃"),
        ("ideographic_space", "中文\u3000间距"),
        ("halfwidth_kana", "ｱｲｳｴｵｶｷｸｹｺ"),
        ("halfwidth_voiced", "ｶﾞｷﾞｸﾞﾊﾟﾋﾟ"),
        ("halfwidth_punct", "｡｢｣､･"),
        ("eaw_ambiguous", "—…※★☆●○◆◇"),
    ],
    "combining_scripts": [
        ("latin_decomposed", "cafe\u0301"),
        ("latin_precomposed", "caf\u00e9"),
        ("latin_stacked_mn", "a\u0301\u0327\u0308"),
        ("standalone_mn", "\u0301"),
        ("leading_mn", "\u0301abc"),
        ("combining_me", "a\u20dd"),
        ("thai_sentence", "เป็นเกมที่ต้องมีความอดทน"),
        ("thai_sara_am", "น้ำแข็งใส"),
        ("devanagari_namaste", "नमस्ते"),
        ("devanagari_ki", "कि"),
        ("devanagari_ksha_zwj", "क्\u200dष"),
        ("hangul_jamo_lvt", "\u1100\u1161\u11a8"),
        ("hangul_jamo_v", "\u1161"),
        ("arabic_diacritics", "مَرْحَبًا"),
        ("hebrew_niqqud", "שָׁלוֹם"),
    ],
    "zero_width_format": [
        ("zwsp", "\u200b"),
        ("zwsp_embedded", "foo\u200bbar"),
        ("zwnj", "می\u200cخواهم"),
        ("zwj_standalone", "\u200d"),
        ("bom_leading", "\ufeffhello"),
        ("soft_hyphen", "auto\u00admatic"),
        ("word_joiner", "word\u2060join"),
        ("only_zero_width", "\u200b\u200c\u200d\ufeff"),
    ],
    "emoji_vs": [
        ("wide_emoji", "😀🚀🎉🔥🐍"),
        ("heart_plain", "\u2764"),
        ("heart_vs15", "\u2764\ufe0e"),
        ("heart_vs16", "\u2764\ufe0f"),
        ("warning_vs16", "\u26a0\ufe0f"),
        ("copyright_vs16", "\u00a9\ufe0f"),
        ("umbrella_vs15", "\u2614\ufe0e"),
        ("clock_vs15", "\u23f0\ufe0e"),
        ("check_vs15", "\u2705\ufe0e"),
        ("standalone_vs16", "\ufe0f"),
        ("double_vs16", "\u2764\ufe0f\ufe0f"),
    ],
    "emoji_skin_tones": [
        ("tone_standalone", "\U0001f3fd"),
        ("thumbs_up_med", "👍\U0001f3fd"),
        ("raised_hand_med", "✋\U0001f3fd"),
        ("narrow_base_tone", "\u261d\U0001f3fd"),
        ("ascii_tone", "a\U0001f3fd"),
    ],
    "emoji_zwj": [
        ("woman_mechanic", "👩\u200d🔧"),
        ("heart_on_fire", "\u2764\ufe0f\u200d🔥"),
        ("rainbow_flag", "\U0001f3f3\ufe0f\u200d🌈"),
        ("pirate_flag", "\U0001f3f4\u200d\u2620\ufe0f"),
        ("family_4part", "👨\u200d👩\u200d👧\u200d👦"),
        ("kiss_dual_tones", "👩\U0001f3fd\u200d\u2764\ufe0f\u200d💋\u200d👨\U0001f3fb"),
        ("trailing_zwj", "😀\u200d"),
        ("leading_zwj", "\u200d😀"),
        ("double_zwj", "😀\u200d\u200d😀"),
        ("ascii_zwj", "a\u200db"),
    ],
    "flags_keycaps_tags": [
        ("flag_cn", "🇨🇳"),
        ("flag_us_jp", "🇺🇸🇯🇵"),
        ("ri_single", "🇨"),
        ("ri_odd_five", "🇨🇳🇺🇸🇨"),
        ("ri_interleaved", "🇺a🇸"),
        ("keycap_1", "1\ufe0f\u20e3"),
        ("keycap_hash", "#\ufe0f\u20e3"),
        ("keycap_star", "*\ufe0f\u20e3"),
        (
            "tag_england",
            "\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f",
        ),
        (
            "tag_scotland",
            "\U0001f3f4\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f",
        ),
    ],
    "control_chars": [
        ("c0_nul", "\x00"),
        ("c0_bel", "\x07"),
        ("c0_tab", "\x09"),
        ("c0_lf", "\x0a"),
        ("c0_esc", "\x1b"),
        ("del", "\x7f"),
        ("c1_pad", "\x80"),
        ("c1_csi", "\x9b"),
        ("embedded_ctrl", "中文\x07测试\x1b!"),
    ],
    "mixed_realistic": [
        ("deploy_status", "部署成功 🚀 東京サーバー (cafe\u0301) — 🇨🇳/🇺🇸 状態: ✅"),
        (
            "thai_family_keycap",
            "用户👨‍👩‍👧‍👦登录: เป็นเกมที่ต้องมีความอดทน [1\ufe0f\u20e3/2\ufe0f\u20e3]",
        ),
        (
            "hotfix_heart_tag",
            "🔥 Hotfix: 修复中文表格对齐 \u2764\ufe0f\u200d🔥 (\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f)",
        ),
        (
            "menu_vs15_zwj",
            "Cafe\u0301 메뉴: ラーメン🍜 ¥1,200 \u23f0\ufe0e12:30 👩\u200d🔧",
        ),
        (
            "polyglot_dense",
            "한글+日本語+中文+English+\U0001f3f3\ufe0f\u200d🌈+👍\U0001f3fd+e\u0301",
        ),
        (
            "devanagari_pirate",
            "ID#\ufe0f\u20e342: नमस्ते (कि) \U0001f3f4\u200d\u2620\ufe0f ｱｲｳ ＡＢＣ",
        ),
        ("cell_tokyo", "東京 🇯🇵"),
        ("cell_urgent", "\u2764\ufe0f\u200d🔥 紧急"),
        ("cell_thai_vs15", "เป็นเกม \u2614\ufe0e"),
        ("cell_tone_jamo", "\U0001f3fd \u1100\u1161\u11a8"),
    ],
}

ALL_CASES: list[tuple[str, str, str]] = [
    (cat, label, text) for cat, items in CORPUS.items() for label, text in items
]
ALL_STRINGS: list[str] = [text for _, _, text in ALL_CASES]
MIXED_SENTENCES: list[str] = [text for _, text in CORPUS["mixed_realistic"][:6]]
_CELL_CATS = (
    "cjk_ideographs",
    "cjk_width_forms",
    "combining_scripts",
    "emoji_vs",
    "emoji_skin_tones",
    "emoji_zwj",
    "flags_keycaps_tags",
)
TABLE_CELL_SAMPLES: list[str] = [
    *[t for _, t in CORPUS["mixed_realistic"][6:]],
    *[t for c in _CELL_CATS for _, t in CORPUS[c][:2]],
]
