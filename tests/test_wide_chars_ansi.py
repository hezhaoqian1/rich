import io

import pytest

from rich.ansi import AnsiDecoder
from rich.color import Color
from rich.console import Console
from rich.control import Control
from rich.style import Style
from rich.text import Span, Text


def test_from_ansi_crlf_preserves_chinese_emoji_and_styles() -> None:
    text = Text.from_ansi("\x1b[32m订单中心🚀\x1b[0m\r\n状态：正常✅\r\n")
    assert text.plain == "订单中心🚀\n状态：正常✅\n"
    assert text.spans == [Span(0, 5, Style.parse("color(2)"))]


@pytest.mark.parametrize(
    ("ansi_text", "expected_plain"),
    [
        ("\r\n", "\n"),
        ("\r\n\r\n", "\n\n"),
        ("你好\r\n世界", "你好\n世界"),
        ("你好\r\n\r\n世界\r\n", "你好\n\n世界\n"),
        ("\r\n你好\r\n世界\r\n\r\n", "\n你好\n世界\n\n"),
        ("混合\r\n换行\n测试\r\n", "混合\n换行\n测试\n"),
        ("旧进度\r\r\n下一行", "\n下一行"),
    ],
)
def test_from_ansi_crlf_newline_matrix(ansi_text: str, expected_plain: str) -> None:
    assert Text.from_ansi(ansi_text).plain == expected_plain


def test_from_ansi_crlf_style_spanning_multiple_lines() -> None:
    text = Text.from_ansi("\x1b[1;34m第一行中文\r\n第二行🚀\x1b[0m\r\n第三行普通")
    expected_style = Style.parse("bold color(4)")
    assert text.plain == "第一行中文\n第二行🚀\n第三行普通"
    assert text.spans == [
        Span(0, 5, expected_style),
        Span(6, 10, expected_style),
    ]


def test_decode_line_midline_cr_preserves_sgr_style() -> None:
    text = Text.from_ansi("\x1b[32m正在同步订单 50%\r同步完成 🚀\x1b[0m")
    assert text.plain == "同步完成 🚀"
    assert text.spans == [Span(0, 6, Style.parse("color(2)"))]


def test_decode_line_midline_cr_applies_sgr_reset_before_cr() -> None:
    text = Text.from_ansi("\x1b[31m错误：超时\n\x1b[0m重试中...\r重试成功✅")
    assert text.plain == "错误：超时\n重试成功✅"
    assert text.spans == [Span(0, 5, Style.parse("color(1)"))]


def test_decode_line_midline_cr_style_after_cr() -> None:
    text = Text.from_ansi("进度 50%\r\x1b[32m进度 100%\x1b[0m")
    assert text.plain == "进度 100%"
    assert text.spans == [Span(0, 7, Style.parse("color(2)"))]


def test_decode_line_trailing_cr_yields_empty_and_keeps_style_state() -> None:
    assert Text.from_ansi("进度 100%\r") == Text("")
    decoder = AnsiDecoder()
    first_line = decoder.decode_line("\x1b[32m进度 100%\r")
    assert first_line == Text("")
    second_line = decoder.decode_line("继续绿色\x1b[0m")
    assert second_line.plain == "继续绿色"
    assert second_line.spans == [Span(0, 4, Style.parse("color(2)"))]


def test_decode_line_midline_cr_preserves_and_closes_osc8_state() -> None:
    opened = Text.from_ansi(
        "\x1b]8;;https://example.com/文档\x07旧链接\r新链接🚀\x1b]8;;\x07"
    )
    assert opened.plain == "新链接🚀"
    assert opened.spans == [Span(0, 4, Style(link="https://example.com/文档"))]

    closed = Text.from_ansi(
        "\x1b]8;;https://example.com/文档\x07旧链接\x1b]8;;\x07\r纯文本"
    )
    assert closed.plain == "纯文本"
    assert closed.spans == []


def test_from_ansi_osc8_bel_terminated_chinese_hyperlink() -> None:
    text = Text.from_ansi("\x1b]8;;https://example.com/中文\x07中文链接🚀\x1b]8;;\x07")
    assert text.plain == "中文链接🚀"
    assert text.spans == [Span(0, 5, Style(link="https://example.com/中文"))]


def test_from_ansi_osc8_st_terminated_chinese_hyperlink() -> None:
    text = Text.from_ansi(
        "\x1b]8;;https://example.com/中文\x1b\\中文链接🚀\x1b]8;;\x1b\\"
    )
    assert text.plain == "中文链接🚀"
    assert text.spans == [Span(0, 5, Style(link="https://example.com/中文"))]


def test_from_ansi_osc8_with_params_and_mixed_terminators() -> None:
    text = Text.from_ansi(
        "\x1b]8;id=cn1;https://example.com/报告\x07查看报告\x1b]8;;\x1b\\ 结束"
    )
    assert text.plain == "查看报告 结束"
    assert text.spans == [Span(0, 4, Style(link="https://example.com/报告"))]


def test_from_ansi_strips_control_title_bel_osc() -> None:
    title_seq = str(Control.title("终端标题🚀"))
    plain_text = Text.from_ansi(f"{title_seq}欢迎使用 Rich 中文")
    assert plain_text.plain == "欢迎使用 Rich 中文"
    assert plain_text.spans == []

    styled_text = Text.from_ansi(f"\x1b[32m{title_seq}状态正常\x1b[0m")
    assert styled_text.plain == "状态正常"
    assert styled_text.spans == [Span(0, 4, Style.parse("color(2)"))]


def test_from_ansi_unclosed_osc_does_not_hang() -> None:
    text = Text.from_ansi("\x1b]" * 500 + "正常中文")
    assert text.plain == "正常中文"


@pytest.mark.parametrize("terminator", ["\x07", "\x1b\\"])
def test_from_ansi_osc8_close_leaves_no_bogus_empty_spans(terminator: str) -> None:
    text = Text.from_ansi(
        f"\x1b]8;;https://example.com/a{terminator}链接"
        f"\x1b]8;;{terminator}普通中文文本"
    )
    assert text.plain == "链接普通中文文本"
    assert text.spans == [Span(0, 2, Style(link="https://example.com/a"))]
    assert (
        text.markup
        == "[link https://example.com/a]链接[/link https://example.com/a]普通中文文本"
    )


def test_from_ansi_osc8_close_preserves_outer_sgr_color() -> None:
    text = Text.from_ansi(
        "\x1b[31m前缀\x1b]8;;https://example.com/a\x07链接\x1b]8;;\x07后缀\x1b[0m无样式"
    )
    assert text.plain == "前缀链接后缀无样式"
    assert text.spans == [
        Span(0, 2, Style.parse("color(1)")),
        Span(2, 4, Style.parse("color(1) link https://example.com/a")),
        Span(4, 6, Style.parse("color(1)")),
    ]


def test_style_update_link_none_returns_null_style_when_otherwise_empty() -> None:
    cleared = Style(link="https://a").update_link(None)
    assert cleared is Style.null()
    assert bool(cleared) is False
    assert cleared._null is True
    assert cleared == Style()
    assert cleared.link is None
    assert cleared.link_id == ""
    assert str(cleared) == "none"

    assert Style(link="https://a").update_link("") is Style.null()
    assert Style.null().update_link(None) is Style.null()


def test_style_update_link_clears_stale_style_definition() -> None:
    original = Style(color="red", link="https://a")
    assert str(original) == "red link https://a"

    cleared = original.update_link(None)
    assert bool(cleared) is True
    assert cleared._null is False
    assert cleared.color == Color.parse("red")
    assert cleared.link is None
    assert cleared.link_id == ""
    assert str(cleared) == "red"
    assert cleared == Style(color="red")

    updated = original.update_link("https://b")
    assert bool(updated) is True
    assert updated._null is False
    assert updated.color == Color.parse("red")
    assert updated.link == "https://b"
    assert updated.link_id != ""
    assert str(updated) == "red link https://b"


def test_style_update_link_preserves_meta_attributes_and_bgcolor() -> None:
    with_meta = Style(link="https://a", meta={"tag": "文档"})
    cleared_meta = with_meta.update_link(None)
    assert bool(cleared_meta) is True
    assert cleared_meta._null is False
    assert cleared_meta.link is None
    assert cleared_meta.meta == {"tag": "文档"}

    with_attr = Style(bold=False, link="https://a")
    assert str(with_attr) == "not bold link https://a"
    cleared_attr = with_attr.update_link(None)
    assert bool(cleared_attr) is True
    assert cleared_attr._null is False
    assert cleared_attr.bold is False
    assert str(cleared_attr) == "not bold"

    with_bg = Style(bgcolor="blue", link="https://a")
    assert str(with_bg) == "on blue link https://a"
    cleared_bg = with_bg.update_link(None)
    assert bool(cleared_bg) is True
    assert cleared_bg._null is False
    assert str(cleared_bg) == "on blue"


def test_from_ansi_sgr_reset_preserves_st_osc8_hyperlink() -> None:
    text = Text.from_ansi(
        "\x1b]8;;https://example.com/文档\x1b\\\x1b[1;34m中文报告\x1b[0m 🚀\x1b]8;;\x1b\\"
    )
    assert text.plain == "中文报告 🚀"
    assert text.spans == [
        Span(0, 4, Style.parse("bold color(4) link https://example.com/文档")),
        Span(4, 6, Style(link="https://example.com/文档")),
    ]
    for span in text.spans:
        assert isinstance(span.style, Style)
        assert span.style.link == "https://example.com/文档"
        assert span.style.link_id != ""


def test_from_ansi_compound_sgr_reset_preserves_bel_osc8_hyperlink() -> None:
    text = Text.from_ansi(
        "\x1b]8;;file:///tmp/中文报告.txt\x07\x1b[1;34m中文报告\x1b[0;32m.txt\x1b[0m\x1b]8;;\x07"
    )
    assert text.plain == "中文报告.txt"
    assert text.spans == [
        Span(0, 4, Style.parse("bold color(4) link file:///tmp/中文报告.txt")),
        Span(4, 8, Style.parse("color(2) link file:///tmp/中文报告.txt")),
    ]
    suffix_style = text.spans[1].style
    assert isinstance(suffix_style, Style)
    assert suffix_style.bold is None
    assert suffix_style.color == Color.parse("color(2)")
    assert suffix_style.link == "file:///tmp/中文报告.txt"


def test_from_ansi_bare_sgr_reset_preserves_osc8_hyperlink() -> None:
    text = Text.from_ansi(
        "\x1b]8;;https://example.com/文档\x1b\\\x1b[31m标题\x1b[m 正文\x1b]8;;\x1b\\"
    )
    assert text.plain == "标题 正文"
    assert text.spans == [
        Span(0, 2, Style.parse("color(1) link https://example.com/文档")),
        Span(2, 5, Style(link="https://example.com/文档")),
    ]


@pytest.mark.parametrize("terminator", ["\x1b\\", "\x07"])
def test_from_ansi_osc8_close_after_sgr_reset_terminates_link(
    terminator: str,
) -> None:
    decoder = AnsiDecoder()
    line = decoder.decode_line(
        f"\x1b]8;;https://example.com/文档{terminator}"
        f"\x1b[1;34m中文\x1b[0m链接\x1b]8;;{terminator}普通文本"
    )
    assert line.plain == "中文链接普通文本"
    assert line.spans == [
        Span(0, 2, Style.parse("bold color(4) link https://example.com/文档")),
        Span(2, 4, Style(link="https://example.com/文档")),
    ]
    assert decoder.style is Style.null()
    assert line.get_style_at_offset(Console(), 4).link is None

    compound = Text.from_ansi(
        f"\x1b]8;;https://example.com/文档{terminator}"
        f"\x1b[1;34mA\x1b[0;32mB\x1b]8;;{terminator}C\x1b[0mD"
    )
    assert compound.plain == "ABCD"
    assert compound.spans == [
        Span(0, 1, Style.parse("bold color(4) link https://example.com/文档")),
        Span(1, 2, Style.parse("color(2) link https://example.com/文档")),
        Span(2, 3, Style.parse("color(2)")),
    ]
    assert compound.get_style_at_offset(Console(), 2).link is None
    assert compound.get_style_at_offset(Console(), 3) == Style.null()


def test_ansi_decoder_multiline_osc8_hyperlink_survives_sgr_reset() -> None:
    decoder = AnsiDecoder()
    lines = list(
        decoder.decode(
            "\x1b]8;;https://example.com/文档\x1b\\\x1b[1;34m第一行\x1b[0m续\n"
            "第二行🚀\x1b]8;;\x1b\\结束"
        )
    )
    assert lines == [
        Text(
            "第一行续",
            spans=[
                Span(0, 3, Style.parse("bold color(4) link https://example.com/文档")),
                Span(3, 4, Style(link="https://example.com/文档")),
            ],
        ),
        Text(
            "第二行🚀结束",
            spans=[Span(0, 4, Style(link="https://example.com/文档"))],
        ),
    ]
    assert decoder.style is Style.null()


def test_ansi_decoder_sgr_reset_without_osc8_returns_null_style() -> None:
    decoder = AnsiDecoder()
    line1 = decoder.decode_line("\x1b[1;31m红字\x1b[0m普通")
    assert decoder.style is Style.null()
    assert line1.plain == "红字普通"
    assert line1.spans == [Span(0, 2, Style.parse("bold color(1)"))]

    line2 = decoder.decode_line("\x1b[32m绿字\x1b[m普通")
    assert decoder.style is Style.null()
    assert line2.plain == "绿字普通"
    assert line2.spans == [Span(0, 2, Style.parse("color(2)"))]


def test_from_ansi_sgr_reset_inside_osc8_renders_valid_console_and_html() -> None:
    text = Text.from_ansi(
        "\x1b]8;;https://example.com/文档\x1b\\\x1b[1;34m中文报告\x1b[0m 🚀\x1b]8;;\x1b\\"
    )
    buf = io.StringIO()
    console = Console(
        file=buf,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        record=True,
    )
    console.print(text, end="")
    rendered = buf.getvalue()
    assert rendered.count(";https://example.com/文档\x1b\\") == 2
    assert rendered.count("\x1b]8;;\x1b\\") == 2

    roundtripped = Text.from_ansi(rendered)
    assert roundtripped.plain == "中文报告 🚀"
    assert roundtripped.spans == text.spans

    html = console.export_html()
    assert 'href="https://example.com/文档">中文报告</a>' in html
    assert 'href="https://example.com/文档"> 🚀</a>' in html


def test_from_ansi_sgr_58_semicolon_does_not_leak_parameters() -> None:
    indexed = Text.from_ansi("\x1b[58;5;8m中文警告\x1b[0m")
    assert indexed.plain == "中文警告"
    assert indexed.spans == []

    rgb = Text.from_ansi("\x1b[58;2;255;31;42m中文警告\x1b[0m")
    assert rgb.plain == "中文警告"
    assert rgb.spans == []

    combined_indexed = Text.from_ansi("\x1b[4;58;5;8;31m波浪警告🚀\x1b[59;24;39m正常")
    assert combined_indexed.plain == "波浪警告🚀正常"
    assert combined_indexed.spans[0] == Span(0, 5, Style.parse("underline color(1)"))
    trailing_style = combined_indexed.spans[1].style
    assert isinstance(trailing_style, Style)
    assert trailing_style.underline is False
    assert trailing_style.blink is None
    assert trailing_style.conceal is None

    combined_rgb = Text.from_ansi("\x1b[58;2;255;31;42;1;32m重要通知\x1b[0m")
    assert combined_rgb.plain == "重要通知"
    assert combined_rgb.spans == [Span(0, 4, Style.parse("bold color(2)"))]


@pytest.mark.parametrize(
    "ansi_text",
    [
        "\x1b[58m中文",
        "\x1b[58;5m中文",
        "\x1b[58;2;255m中文",
        "\x1b[58;2;255;31m中文",
        "\x1b[38;5m中文",
        "\x1b[38;2;1;2m中文",
        "\x1b[48;2;1m中文",
        "\x1b[38:2::10:20m中文",
        "\x1b[38:2:10:20m中文",
        "\x1b[38:5:m中文",
        "\x1b[58;2;255;4:3m中文",
    ],
)
def test_from_ansi_truncated_extended_color_sequences_are_safe(
    ansi_text: str,
) -> None:
    text = Text.from_ansi(ansi_text)
    assert text.plain == "中文"
    assert text.spans == []


def test_from_ansi_itu_t416_colon_colors() -> None:
    standard = Text.from_ansi("\x1b[38:2::255:128:0;48:5:236m中文🚀\x1b[0m")
    assert standard.plain == "中文🚀"
    assert standard.spans == [
        Span(
            0,
            3,
            Style(
                color=Color.from_rgb(255, 128, 0),
                bgcolor=Color.from_ansi(236),
            ),
        )
    ]

    with_colorspace = Text.from_ansi("\x1b[38:2:0:12:34:56;48:2::78:90:123m配色\x1b[0m")
    assert with_colorspace.plain == "配色"
    assert with_colorspace.spans == [
        Span(
            0,
            2,
            Style(
                color=Color.from_rgb(12, 34, 56),
                bgcolor=Color.from_rgb(78, 90, 123),
            ),
        )
    ]

    shorthand = Text.from_ansi("\x1b[38:2:10:20:30m测试\x1b[0m")
    assert shorthand.plain == "测试"
    assert shorthand.spans == [Span(0, 2, Style(color=Color.from_rgb(10, 20, 30)))]

    shorthand_bg = Text.from_ansi("\x1b[48:2:0:20:30m背景\x1b[0m")
    assert shorthand_bg.plain == "背景"
    assert shorthand_bg.spans == [Span(0, 2, Style(bgcolor=Color.from_rgb(0, 20, 30)))]

    indexed_fg = Text.from_ansi("\x1b[38:5:196;48:5:236m标签\x1b[0m")
    assert indexed_fg.plain == "标签"
    assert indexed_fg.spans == [Span(0, 2, Style.parse("color(196) on color(236)"))]

    clamped_and_default_zero = Text.from_ansi("\x1b[38:2::300::m红\x1b[0m")
    assert clamped_and_default_zero.plain == "红"
    assert clamped_and_default_zero.spans == [
        Span(0, 1, Style(color=Color.from_rgb(255, 0, 0)))
    ]

    colon_underline_color = Text.from_ansi(
        "\x1b[4:3;58:2::255:31:42m波浪\x1b[0m\x1b[58:5:8m普通\x1b[0m"
    )
    assert colon_underline_color.plain == "波浪普通"
    assert colon_underline_color.spans == [Span(0, 2, Style.parse("underline"))]


def test_from_ansi_colon_rgb_does_not_pollute_style_parse_cache() -> None:
    before = Style.parse.cache_info().currsize
    text = Text.from_ansi(
        "\x1b[38:2::11:22:33;48:2::44:55:66m甲\x1b[38:2:77:88:99m乙\x1b[0m"
    )
    after = Style.parse.cache_info().currsize
    assert text.plain == "甲乙"
    assert text.spans == [
        Span(
            0,
            1,
            Style(
                color=Color.from_rgb(11, 22, 33),
                bgcolor=Color.from_rgb(44, 55, 66),
            ),
        ),
        Span(
            1,
            2,
            Style(
                color=Color.from_rgb(77, 88, 99),
                bgcolor=Color.from_rgb(44, 55, 66),
            ),
        ),
    ]
    assert after == before


@pytest.mark.parametrize("code", ["4:", "4:1", "4:3", "4:4", "4:5"])
def test_from_ansi_colon_underline_variants(code: str) -> None:
    text = Text.from_ansi(f"\x1b[{code}m下划线\x1b[0m")
    assert text.plain == "下划线"
    assert text.spans == [Span(0, 3, Style.parse("underline"))]


def test_from_ansi_colon_underline_transitions_and_reset() -> None:
    text = Text.from_ansi("\x1b[4:3m波浪线\x1b[4:2m双线\x1b[4:0m正常")
    assert text.plain == "波浪线双线正常"
    console = Console()

    curly_style = text.get_style_at_offset(console, 0)
    assert curly_style.underline is True
    assert curly_style.underline2 is None

    double_style = text.get_style_at_offset(console, 3)
    assert double_style.underline2 is True

    normal_style = text.get_style_at_offset(console, 5)
    assert normal_style.underline is False
    assert normal_style.underline2 is False

    standalone_double = Text.from_ansi("\x1b[4:2m双线\x1b[4:0m正常")
    assert standalone_double.spans == [
        Span(0, 2, Style.parse("underline2")),
        Span(2, 4, Style.parse("not underline not underline2")),
    ]


def test_from_ansi_mixed_semicolon_colon_and_osc8_hyperlink() -> None:
    text = Text.from_ansi(
        "\x1b]8;;https://example.com/文档\x1b\\"
        "\x1b[1;38:2::255:128:0;4:3;48:5:236m中文🚀"
        "\x1b[0;38:5:42m续"
        "\x1b]8;;\x1b\\\x1b[0m普通"
    )
    assert text.plain == "中文🚀续普通"
    assert text.spans == [
        Span(
            0,
            3,
            Style(
                bold=True,
                underline=True,
                color=Color.from_rgb(255, 128, 0),
                bgcolor=Color.from_ansi(236),
                link="https://example.com/文档",
            ),
        ),
        Span(
            3,
            4,
            Style(
                color=Color.from_ansi(42),
                link="https://example.com/文档",
            ),
        ),
    ]


def test_from_ansi_ignores_private_and_intermediate_csi_m_sequences() -> None:
    modify_other_keys = Text.from_ansi("\x1b[32m\x1b[>4;2m中文\x1b[>4;0m继续\x1b[0m")
    assert modify_other_keys.plain == "中文继续"
    assert modify_other_keys.spans == [Span(0, 4, Style.parse("color(2)"))]

    private_prefixes = Text.from_ansi("\x1b[31m\x1b[?4m甲\x1b[=1;2m乙\x1b[<0m丙\x1b[0m")
    assert private_prefixes.plain == "甲乙丙"
    assert private_prefixes.spans == [Span(0, 3, Style.parse("color(1)"))]

    intermediate_bytes = Text.from_ansi("\x1b[34m\x1b[1 m中文\x1b[0!m继续\x1b[0m")
    assert intermediate_bytes.plain == "中文继续"
    assert intermediate_bytes.spans == [Span(0, 4, Style.parse("color(4)"))]


@pytest.mark.parametrize(
    ("ansi_text", "expected_plain", "expected_style", "expected_rendered"),
    [
        (
            "\x1b[31m1\x1b[K\ufe0f\u20e3\x1b[0m",
            "1\ufe0f\u20e3",
            "color(1)",
            "\x1b[31m1\ufe0f\u20e3\x1b[0m",
        ),
        (
            "\x1b[31m👨\x1b(B\u200d👩\x1b[0m",
            "👨\u200d👩",
            "color(1)",
            "\x1b[31m👨\u200d👩\x1b[0m",
        ),
        (
            "\x1b[31m1\x1b[31m\ufe0f\u20e3\x1b[0m",
            "1\ufe0f\u20e3",
            "color(1)",
            "\x1b[31m1\ufe0f\u20e3\x1b[0m",
        ),
        (
            "\x1b[32m你好\x1b[K世界\x1b(B测试\x1b[32m完成\x1b[0m",
            "你好世界测试完成",
            "color(2)",
            "\x1b[32m你好世界测试完成\x1b[0m",
        ),
        (
            "\x1b[32m旧文本\r新\x1b[K文本\x1b[0m",
            "新文本",
            "color(2)",
            "\x1b[32m新文本\x1b[0m",
        ),
    ],
)
def test_from_ansi_coalesces_adjacent_identical_spans(
    ansi_text: str,
    expected_plain: str,
    expected_style: str,
    expected_rendered: str,
) -> None:
    text = Text.from_ansi(ansi_text)
    assert text.plain == expected_plain
    assert text.spans == [Span(0, len(expected_plain), Style.parse(expected_style))]

    buf = io.StringIO()
    console = Console(
        file=buf,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
    )
    console.print(text, end="")
    rendered = buf.getvalue()
    assert rendered == expected_rendered
    assert rendered.count("\x1b[0m") == 1


def test_from_ansi_does_not_merge_separated_or_distinct_styles() -> None:
    separated = Text.from_ansi("\x1b[31m甲\x1b[0m乙\x1b[31m丙\x1b[0m")
    assert separated.plain == "甲乙丙"
    assert separated.spans == [
        Span(0, 1, Style.parse("color(1)")),
        Span(2, 3, Style.parse("color(1)")),
    ]

    split_reset = Text.from_ansi("\x1b[31m1\x1b[0m\ufe0f\u20e3")
    assert split_reset.plain == "1\ufe0f\u20e3"
    assert split_reset.spans == [Span(0, 1, Style.parse("color(1)"))]

    split_color = Text.from_ansi("\x1b[31m1\x1b[32m\ufe0f\u20e3\x1b[0m")
    assert split_color.plain == "1\ufe0f\u20e3"
    assert split_color.spans == [
        Span(0, 1, Style.parse("color(1)")),
        Span(1, 3, Style.parse("color(2)")),
    ]


def test_from_ansi_osc8_coalesces_single_link_and_preserves_distinct_same_url() -> None:
    interrupted = Text.from_ansi(
        "\x1b]8;;https://example.com\x1b\\你好\x1b[K世界\x1b]8;;\x1b\\"
    )
    assert interrupted.plain == "你好世界"
    assert interrupted.spans == [Span(0, 4, Style(link="https://example.com"))]

    buf = io.StringIO()
    console = Console(
        file=buf,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
    )
    console.print(interrupted, end="")
    rendered_single = buf.getvalue()
    assert rendered_single.count(";https://example.com\x1b\\") == 1
    assert rendered_single.count("\x1b]8;;\x1b\\") == 1

    for ansi_text in (
        "\x1b]8;;https://example.com\x1b\\文档一\x1b]8;;\x1b\\"
        "\x1b]8;;https://example.com\x1b\\文档二\x1b]8;;\x1b\\",
        "\x1b[31m\x1b]8;;https://example.com\x1b\\文档一\x1b]8;;\x1b\\"
        "\x1b]8;;https://example.com\x1b\\文档二\x1b]8;;\x1b\\\x1b[0m",
        "\x1b]8;;https://example.com\x1b\\文档一"
        "\x1b]8;;https://example.com\x1b\\文档二\x1b]8;;\x1b\\",
    ):
        distinct = Text.from_ansi(ansi_text)
        assert distinct.plain == "文档一文档二"
        assert len(distinct.spans) == 2
        first, second = distinct.spans
        assert (first.start, first.end) == (0, 3)
        assert (second.start, second.end) == (3, 6)
        assert isinstance(first.style, Style)
        assert isinstance(second.style, Style)
        assert first.style.link == "https://example.com"
        assert second.style.link == "https://example.com"
        assert first.style._link_id != ""
        assert second.style._link_id != ""
        assert first.style._link_id != second.style._link_id


@pytest.mark.parametrize(
    ("open_seq", "expected_open_style"),
    [
        ("\x1b[4m", "underline"),
        ("\x1b[21m", "underline2"),
        ("\x1b[4:2m", "underline2"),
    ],
)
def test_from_ansi_sgr_24_clears_single_and_double_underline(
    open_seq: str, expected_open_style: str
) -> None:
    text = Text.from_ansi(f"{open_seq}标题\x1b[24m正文\x1b[0m")
    assert text.plain == "标题正文"
    assert text.spans == [
        Span(0, 2, Style.parse(expected_open_style)),
        Span(2, 4, Style.parse("not underline not underline2")),
    ]
    trailing_style = text.spans[1].style
    assert isinstance(trailing_style, Style)
    assert trailing_style.underline is False
    assert trailing_style.underline2 is False


@pytest.mark.parametrize("open_seq", ["\x1b[1;31;21m", "\x1b[1;31;4:2m"])
def test_from_ansi_sgr_24_preserves_other_active_attributes(open_seq: str) -> None:
    text = Text.from_ansi(f"{open_seq}标题\x1b[24m正文\x1b[0m")
    assert text.plain == "标题正文"
    assert len(text.spans) == 2
    assert text.spans[0] == Span(0, 2, Style.parse("bold underline2 color(1)"))
    trailing_style = text.spans[1].style
    assert isinstance(trailing_style, Style)
    assert trailing_style.bold is True
    assert trailing_style.color == Color.parse("color(1)")
    assert trailing_style.underline is False
    assert trailing_style.underline2 is False


def test_from_ansi_sgr_inside_osc8_preserves_shared_link_id() -> None:
    bold_before = Style.parse("bold")
    bold_id_before = bold_before._link_id
    text = Text.from_ansi(
        "\x1b]8;;https://example.com/文档\x1b\\点击\x1b[1m查看\x1b[0m文档\x1b]8;;\x1b\\"
    )
    assert text.plain == "点击查看文档"
    assert text.spans == [
        Span(0, 2, Style(link="https://example.com/文档")),
        Span(2, 4, Style(bold=True, link="https://example.com/文档")),
        Span(4, 6, Style(link="https://example.com/文档")),
    ]
    link_ids = [
        span.style._link_id for span in text.spans if isinstance(span.style, Style)
    ]
    assert len(link_ids) == 3
    assert link_ids[0] != ""
    assert len(set(link_ids)) == 1
    assert Style.parse("bold")._link_id == bold_id_before == ""

    decoder = AnsiDecoder()
    multiline = list(
        decoder.decode(
            "\x1b]8;;https://example.com/文档\x1b\\"
            "\x1b[38;5;42m第一行\x1b[38:2::255:128:0;4:3m彩色\n"
            "\x1b[0;32m第二行🚀\x1b[0m续\x1b]8;;\x1b\\"
        )
    )
    multiline_ids = [
        span.style._link_id
        for line in multiline
        for span in line.spans
        if isinstance(span.style, Style)
    ]
    assert len(multiline_ids) == 4
    assert multiline_ids[0] != ""
    assert len(set(multiline_ids)) == 1
    assert multiline_ids[0] != link_ids[0]


def test_from_ansi_sgr_inside_osc8_coalesces_zwj_emoji_span() -> None:
    text = Text.from_ansi(
        "\x1b]8;;https://example.com\x1b\\👨\x1b[0m\u200d👩\x1b]8;;\x1b\\"
    )
    assert text.plain == "👨\u200d👩"
    assert text.spans == [Span(0, 3, Style(link="https://example.com"))]

    buf = io.StringIO()
    console = Console(
        file=buf,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
    )
    console.print(text, end="")
    rendered = buf.getvalue()
    assert rendered.count(";https://example.com\x1b\\") == 1
    assert rendered.count("\x1b]8;;\x1b\\") == 1
    assert "👨\u200d👩" in rendered

    styled_idempotent = Text.from_ansi(
        "\x1b]8;;https://example.com\x1b\\\x1b[31m👨\x1b[31m\u200d👩\x1b[0m\x1b]8;;\x1b\\"
    )
    assert styled_idempotent.plain == "👨\u200d👩"
    assert styled_idempotent.spans == [
        Span(0, 3, Style.parse("color(1) link https://example.com"))
    ]


def test_from_ansi_osc8_explicit_id_preserves_continuity_and_sanitizes_raw_id() -> None:
    raw_id = "untrusted_raw_42"
    text = Text.from_ansi(
        f"\x1b]8;id={raw_id};https://example.com/文档\x1b\\上半段\x1b[1m加粗\x1b[0m\x1b]8;;\x1b\\ "
        f"\x1b]8;foo=bar:id={raw_id}:baz=1;https://example.com/文档\x1b\\下半段\x1b]8;;\x1b\\"
    )
    assert text.plain == "上半段加粗 下半段"
    assert len(text.spans) == 3
    span_ids = [
        span.style._link_id for span in text.spans if isinstance(span.style, Style)
    ]
    assert len(span_ids) == 3
    assert span_ids[0] != ""
    assert len(set(span_ids)) == 1
    assert raw_id not in span_ids[0]

    buf = io.StringIO()
    console = Console(
        file=buf,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
    )
    console.print(text, end="")
    rendered = buf.getvalue()
    assert raw_id not in rendered
    assert rendered.count(";https://example.com/文档\x1b\\") == 3

    coalesced_zwj = Text.from_ansi(
        "\x1b]8;id=zwj1;https://example.com/文档\x1b\\👨"
        "\x1b]8;id=zwj1;https://example.com/文档\x1b\\\u200d👩\x1b]8;;\x1b\\"
    )
    assert coalesced_zwj.plain == "👨\u200d👩"
    assert coalesced_zwj.spans == [Span(0, 3, Style(link="https://example.com/文档"))]

    diff_url = Text.from_ansi(
        "\x1b]8;id=42;https://example.com/a\x1b\\甲\x1b]8;;\x1b\\ "
        "\x1b]8;id=42;https://example.com/b\x1b\\乙\x1b]8;;\x1b\\"
    )
    assert isinstance(diff_url.spans[0].style, Style)
    assert isinstance(diff_url.spans[1].style, Style)
    assert diff_url.spans[0].style._link_id != diff_url.spans[1].style._link_id

    diff_id = Text.from_ansi(
        "\x1b]8;id=42;https://example.com/a\x1b\\甲\x1b]8;;\x1b\\ "
        "\x1b]8;id=43;https://example.com/a\x1b\\乙\x1b]8;;\x1b\\"
    )
    assert isinstance(diff_id.spans[0].style, Style)
    assert isinstance(diff_id.spans[1].style, Style)
    assert diff_id.spans[0].style._link_id != diff_id.spans[1].style._link_id

    multi_id = Text.from_ansi(
        "\x1b]8;id=old:id=new;https://example.com/a\x1b\\甲\x1b]8;;\x1b\\ "
        "\x1b]8;id=new;https://example.com/a\x1b\\乙\x1b]8;;\x1b\\"
    )
    assert isinstance(multi_id.spans[0].style, Style)
    assert isinstance(multi_id.spans[1].style, Style)
    assert multi_id.spans[0].style._link_id == multi_id.spans[1].style._link_id

    decoder = AnsiDecoder()
    empty_id = decoder.decode_line(
        "\x1b]8;id=;https://example.com/a\x1b\\甲\x1b]8;;\x1b\\ "
        "\x1b]8;id=x:id=;https://example.com/a\x1b\\乙\x1b]8;id=close;\x1b\\"
    )
    assert isinstance(empty_id.spans[0].style, Style)
    assert isinstance(empty_id.spans[1].style, Style)
    assert empty_id.spans[0].style._link_id != empty_id.spans[1].style._link_id
    assert decoder.style is Style.null()
    assert len(decoder._link_ids) == 0


def test_ansi_decoder_osc8_id_cache_is_strictly_bounded_lru() -> None:
    decoder = AnsiDecoder()
    first_ids: dict[int, str] = {}
    for index in range(256):
        line = decoder.decode_line(
            f"\x1b]8;id=k{index};https://example.com/{index}\x1b\\项{index}\x1b]8;;\x1b\\"
        )
        style = line.spans[0].style
        assert isinstance(style, Style)
        first_ids[index] = style._link_id
        assert len(decoder._link_ids) <= 256
    assert len(decoder._link_ids) == 256

    # Touch k0 so it becomes most-recently-used while k1 is least-recently-used
    touched = decoder.decode_line(
        "\x1b]8;id=k0;https://example.com/0\x1b\\项0\x1b]8;;\x1b\\"
    )
    assert isinstance(touched.spans[0].style, Style)
    assert touched.spans[0].style._link_id == first_ids[0]

    # Insert 44 more distinct keys (300 total); cache size stays capped at 256
    for index in range(256, 300):
        decoder.decode_line(
            f"\x1b]8;id=k{index};https://example.com/{index}\x1b\\项{index}\x1b]8;;\x1b\\"
        )
        assert len(decoder._link_ids) <= 256
    assert len(decoder._link_ids) == 256

    # k0 survived eviction via LRU refresh, while k1 was evicted and mints a fresh id
    rechecked_k0 = decoder.decode_line(
        "\x1b]8;id=k0;https://example.com/0\x1b\\项0\x1b]8;;\x1b\\"
    )
    assert isinstance(rechecked_k0.spans[0].style, Style)
    assert rechecked_k0.spans[0].style._link_id == first_ids[0]

    evicted_k1 = decoder.decode_line(
        "\x1b]8;id=k1;https://example.com/1\x1b\\项1\x1b]8;;\x1b\\"
    )
    assert isinstance(evicted_k1.spans[0].style, Style)
    assert evicted_k1.spans[0].style._link_id != first_ids[1]
    assert len(decoder._link_ids) == 256
