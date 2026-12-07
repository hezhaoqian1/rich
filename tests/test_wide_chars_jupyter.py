from __future__ import annotations

import io
import os
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable

import pytest

import rich.jupyter as rich_jupyter
from rich.cells import split_graphemes
from rich._unicode_data._versions import VERSIONS
from rich.console import Console
from rich.control import Control
from rich.jupyter import JUPYTER_HTML_FORMAT, _render_segments
from rich.segment import ControlType, Segment
from rich.style import Style
from rich.terminal_theme import DEFAULT_TERMINAL_THEME
from rich.text import Text

_PREFIX, _SUFFIX = JUPYTER_HTML_FORMAT.split("{code}")
_REPO_ROOT = Path(__file__).resolve().parent.parent

_SPLIT_GRAPHEME_CASES: tuple[tuple[str, str, str], ...] = (
    ("zwj_family", "👨", "\u200d👩\u200d👧"),
    ("zwj_after", "👩\u200d", "💻"),
    ("vs16_heart", "❤", "\ufe0f"),
    ("skin_tone", "👍", "🏽"),
    ("ri_flag_cn", "🇨", "🇳"),
    ("latin_combining", "e", "\u0301"),
    ("cjk_combining", "中", "\u0301"),
    ("keycap_1", "1", "\ufe0f\u20e3"),
)


class _AnchorParser(HTMLParser):
    """Collect ``<a>`` tag attributes and concatenated inner text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.anchors: list[tuple[dict[str, str], str]] = []
        self._active_attrs: dict[str, str] | None = None
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self._active_attrs = {k: "" if v is None else v for k, v in attrs}
            self._chunks = []

    def handle_data(self, data: str) -> None:
        if self._active_attrs is not None:
            self._chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._active_attrs is not None:
            self.anchors.append((self._active_attrs, "".join(self._chunks)))
            self._active_attrs = None
            self._chunks = []


def _parse_anchors(html: str) -> list[tuple[dict[str, str], str]]:
    parser = _AnchorParser()
    parser.feed(html)
    parser.close()
    return parser.anchors


def _render_code(segments: Iterable[Segment]) -> str:
    html = _render_segments(segments)
    assert html.startswith(_PREFIX) and html.endswith(_SUFFIX)
    return html[len(_PREFIX) : len(html) - len(_SUFFIX)]


def _make_console(*, width: int = 80, record: bool = False) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        highlight=False,
        record=record,
        _environ={},
    )


def _record_segments(markup: str, *, end: str = "\n") -> list[Segment]:
    console = _make_console(record=True)
    console.print(markup, end=end)
    return list(console._record_buffer)


@pytest.mark.parametrize(("case_name", "part1", "part2"), _SPLIT_GRAPHEME_CASES)
def test_jupyter_coalesces_cross_segment_graphemes(
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    part1: str,
    part2: str,
) -> None:
    """Cross-segment ZWJ/VS16/skin-tone/RI/combining/keycap graphemes stay in base style span."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    red = Style(color="red")
    blue = Style(color="blue")
    red_css = red.get_html_style(DEFAULT_TERMINAL_THEME)
    blue_css = blue.get_html_style(DEFAULT_TERMINAL_THEME)
    combined = part1 + part2

    code = _render_code([Segment(part1, red), Segment(part2, blue)])
    assert code == f'<span style="{red_css}">{combined}</span>', case_name

    # Trailing characters in the second segment keep the second style
    trailing = _render_code([Segment(part1, red), Segment(f"{part2}中文", blue)])
    assert (
        trailing
        == f'<span style="{red_css}">{combined}</span><span style="{blue_css}">中文</span>'
    ), case_name

    # Unstyled base + styled continuation stays unstyled
    unstyled_base = _render_code([Segment(part1), Segment(f"{part2}尾", blue)])
    assert unstyled_base == f'{combined}<span style="{blue_css}">尾</span>', case_name


def test_jupyter_coalesces_multi_part_graphemes_and_generators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three-way split ZWJ family and keycap coalesce cleanly, including single-use generators."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    red = Style(color="red")
    green = Style(color="green")
    blue = Style(color="blue")
    red_css = red.get_html_style(DEFAULT_TERMINAL_THEME)

    zwj_parts = [
        Segment("👨", red),
        Segment("\u200d👩", green),
        Segment("\u200d👧", blue),
    ]
    assert _render_code(seg for seg in zwj_parts) == (
        f'<span style="{red_css}">👨\u200d👩\u200d👧</span>'
    )

    keycap_parts = [
        Segment("1", red),
        Segment("\ufe0f", green),
        Segment("\u20e3", blue),
    ]
    assert _render_code(seg for seg in keycap_parts) == (
        f'<span style="{red_css}">1\ufe0f\u20e3</span>'
    )


@pytest.mark.parametrize(
    "control",
    [
        Control.bell().segment,
        Segment("CTRL", None, ()),
        Segment("CTRL", None, []),
        Segment("CTRL", Style(color="green"), [(ControlType.BELL,)]),
    ],
)
def test_jupyter_filters_controls_before_simplify_and_skips_empty_segments(
    monkeypatch: pytest.MonkeyPatch,
    control: Segment,
) -> None:
    """Controls are stripped before simplify/coalesce/link grouping; empty segments are omitted."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    red = Style(color="red")
    blue = Style(color="blue")
    red_css = red.get_html_style(DEFAULT_TERMINAL_THEME)

    # Same-style segments around a control merge into one <span>
    assert _render_code([Segment("中文", red), control, Segment("测试", red)]) == (
        f'<span style="{red_css}">中文测试</span>'
    )

    # Split ZWJ around a control coalesces into one <span>
    assert (
        _render_code([Segment("👨", red), control, Segment("\u200d👩\u200d👧", blue)])
        == f'<span style="{red_css}">👨\u200d👩\u200d👧</span>'
    )

    # Multi-styled single link around a control stays one <a>
    link_pair = list(
        Segment.apply_style(
            [Segment("中文"), Segment("加粗", Style(bold=True))],
            style=Style(link="https://example.com"),
        )
    )
    assert link_pair[0].style is not None and link_pair[1].style is not None
    assert link_pair[0].style._link_id == link_pair[1].style._link_id
    expected_link = (
        '<a href="https://example.com" target="_blank">'
        '中文<span style="font-weight: bold">加粗</span></a>'
    )
    assert _render_code([link_pair[0], control, link_pair[1]]) == expected_link

    # Empty non-control segments (linked and styled) are omitted completely
    assert _render_code([Segment("", Style(link="https://example.com"))]) == ""
    assert _render_code([Segment("", red)]) == ""
    assert _render_code([Segment("")]) == ""

    # Empty non-control segments do not break same-style merging, coalescing, or link grouping
    assert (
        _render_code([Segment("中文", red), Segment("", blue), Segment("测试", red)])
        == f'<span style="{red_css}">中文测试</span>'
    )
    assert (
        _render_code(
            [Segment("👨", red), Segment("", blue), Segment("\u200d👩\u200d👧", blue)]
        )
        == f'<span style="{red_css}">👨\u200d👩\u200d👧</span>'
    )
    assert (
        _render_code([link_pair[0], Segment("", blue), link_pair[1]]) == expected_link
    )


def test_jupyter_groups_multi_styled_links_and_keeps_distinct_ids_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-styled OSC-8 links share one <a>; distinct same-URL _link_ids remain separate."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    url = "https://example.com"

    # 1. Single multi-styled markup link -> one <a> with styled inner <span>
    html = _render_segments(
        _record_segments(f"[link={url}]中文[b]加粗[/b]链接[/link]", end="")
    )
    assert _parse_anchors(html) == [({"href": url, "target": "_blank"}, "中文加粗链接")]
    assert html == JUPYTER_HTML_FORMAT.format(
        code=(
            '<a href="https://example.com" target="_blank">'
            '中文<span style="font-weight: bold">加粗</span>链接</a>'
        )
    )

    # 2. Single-segment link formats match upstream (<a ...><span ...>...</span></a> and <a ...>...</a>)
    bold_link = Style(bold=True, link=url)
    assert _render_code([Segment("单段", bold_link)]) == (
        '<a href="https://example.com" target="_blank">'
        '<span style="font-weight: bold">单段</span></a>'
    )
    assert _render_code([Segment("纯链", Style(link=url))]) == (
        '<a href="https://example.com" target="_blank">纯链</a>'
    )

    # 3. Multi-styled link containing a split ZWJ grapheme across sub-segments
    zwj_link = list(
        Segment.apply_style(
            [Segment("中文👩\u200d"), Segment("💻加粗", Style(bold=True))],
            style=Style(link=url),
        )
    )
    assert _render_code(zwj_link) == (
        '<a href="https://example.com" target="_blank">'
        '中文👩\u200d💻<span style="font-weight: bold">加粗</span></a>'
    )

    # 4. Multi-segment link whose sub-segments all have empty CSS rules emits zero inner <span>
    empty_css_link = list(
        Segment.apply_style(
            [Segment("上"), Segment("下", Style(blink=True))],
            style=Style(link=url),
        )
    )
    assert empty_css_link[1].style is not None
    assert empty_css_link[1].style.get_html_style(DEFAULT_TERMINAL_THEME) == ""
    assert _render_code(empty_css_link) == (
        '<a href="https://example.com" target="_blank">上下</a>'
    )

    # 5. Distinct _link_ids with identical URL stay separate <a> tags (single & multi-styled)
    distinct_single = _render_segments(
        [
            Segment("上一页", Style(link="https://a.com")),
            Segment("下一页", Style(link="https://a.com")),
        ]
    )
    assert _parse_anchors(distinct_single) == [
        ({"href": "https://a.com", "target": "_blank"}, "上一页"),
        ({"href": "https://a.com", "target": "_blank"}, "下一页"),
    ]
    assert (
        '<a href="https://a.com" target="_blank">上一页</a>'
        '<a href="https://a.com" target="_blank">下一页</a>'
    ) in distinct_single

    distinct_multi = _render_segments(
        _record_segments(
            "[link=https://a.com]甲[b]乙[/b][/link][link=https://a.com]丙[i]丁[/i][/link]",
            end="",
        )
    )
    assert _parse_anchors(distinct_multi) == [
        ({"href": "https://a.com", "target": "_blank"}, "甲乙"),
        ({"href": "https://a.com", "target": "_blank"}, "丙丁"),
    ]
    assert (
        '<a href="https://a.com" target="_blank">甲<span style="font-weight: bold">乙</span></a>'
        '<a href="https://a.com" target="_blank">丙<span style="font-style: italic">丁</span></a>'
    ) in distinct_multi

    # 6. href escaping (&, ", ', <, >) while preserving literal quotes in body text
    special_url = "https://example.com/文档?a=1&b=\"2\"&c='3'&d=<tag>"
    escaped_href = "https://example.com/文档?a=1&amp;b=&quot;2&quot;&amp;c=&#x27;3&#x27;&amp;d=&lt;tag&gt;"
    escaped_link_segs = list(
        Segment.apply_style(
            [
                Segment('He said "hi" & '),
                Segment("'bye' <ok>", Style(bold=True)),
            ],
            style=Style(link=special_url),
        )
    )
    escaped_html = _render_segments(escaped_link_segs)
    assert escaped_html == JUPYTER_HTML_FORMAT.format(
        code=(
            f'<a href="{escaped_href}" target="_blank">'
            'He said "hi" &amp; <span style="font-weight: bold">\'bye\' &lt;ok&gt;</span></a>'
        )
    )
    assert _parse_anchors(escaped_html) == [
        ({"href": special_url, "target": "_blank"}, "He said \"hi\" & 'bye' <ok>")
    ]

    # 7. Multiline multi-styled link produces one <a> per line around unstyled newline
    multiline_code = _render_code(
        _record_segments(
            "[link=https://a.com]中文[b]加粗\n第二行[/b]链接[/link]", end=""
        )
    )
    assert multiline_code == (
        '<a href="https://a.com" target="_blank">'
        '中文<span style="font-weight: bold">加粗</span></a>\n'
        '<a href="https://a.com" target="_blank">'
        '<span style="font-weight: bold">第二行</span>链接</a>'
    )


def test_jupyter_preserves_crlf_tab_and_newline_hard_barriers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """\\r\\n, \\t, and \\n stay outside preceding <span>/<a> and block cross-barrier coalescing."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    red = Style(color="red")
    blue = Style(color="blue")
    fail_style = Style.parse("white on red")
    red_css = red.get_html_style(DEFAULT_TERMINAL_THEME)
    blue_css = blue.get_html_style(DEFAULT_TERMINAL_THEME)
    fail_css = fail_style.get_html_style(DEFAULT_TERMINAL_THEME)

    # CRLF stays outside </span> and </a>
    assert _render_code(_record_segments("[b]中文Hello[/b]", end="\r\n")) == (
        '<span style="font-weight: bold">中文Hello</span>\r\n'
    )
    assert (
        _render_code(
            _record_segments("[link=https://example.org]Click[/link]", end="\r\n")
        )
        == '<a href="https://example.org" target="_blank">Click</a>\r\n'
    )
    assert _render_code(
        _record_segments("[link=https://example.org]Cl[b]ick[/b][/link]", end="\r\n")
    ) == (
        '<a href="https://example.org" target="_blank">'
        'Cl<span style="font-weight: bold">ick</span></a>\r\n'
    )

    # Tab stays outside </span> and </a>
    assert _render_code(_record_segments("[white on red]FAIL[/]", end="\t")) == (
        f'<span style="{fail_css}">FAIL</span>\t'
    )
    assert (
        _render_code(
            _record_segments("[link=https://example.org]Click[/link]", end="\t")
        )
        == '<a href="https://example.org" target="_blank">Click</a>\t'
    )
    assert _render_code(
        _record_segments("[link=https://example.org]Cl[b]ick[/b][/link]", end="\t")
    ) == (
        '<a href="https://example.org" target="_blank">'
        'Cl<span style="font-weight: bold">ick</span></a>\t'
    )

    # Newline stays outside </a>
    assert _render_code(
        [Segment("Click", Style(bold=True, link="https://example.org")), Segment("\n")]
    ) == (
        '<a href="https://example.org" target="_blank">'
        '<span style="font-weight: bold">Click</span></a>\n'
    )

    # Graphemes never coalesce across \n, \r\n, \t, \u2028, or \u2029
    for barrier in ("\n", "\r\n", "\r", "\t", "\u2028", "\u2029"):
        assert _render_code(
            [Segment("👩\u200d", red), Segment(barrier), Segment("💻", blue)]
        ) == (
            f'<span style="{red_css}">👩\u200d</span>'
            f"{barrier}"
            f'<span style="{blue_css}">💻</span>'
        )
        assert _render_code(
            [Segment("中", red), Segment(barrier), Segment("\u0301", blue)]
        ) == (
            f'<span style="{red_css}">中</span>'
            f"{barrier}"
            f'<span style="{blue_css}">\u0301</span>'
        )

    # Split ZWJ right before/after a tab coalesces while leaving tab in its own styled segment
    assert _render_code([Segment("👩\u200d", red), Segment("💻\tcol2", blue)]) == (
        f'<span style="{red_css}">👩\u200d💻</span>'
        f'<span style="{blue_css}">\tcol2</span>'
    )
    assert _render_code([Segment("col1\t👩\u200d", red), Segment("💻", blue)]) == (
        f'<span style="{red_css}">col1\t👩\u200d💻</span>'
    )


def test_jupyter_mixin_repr_mimebundle_coalesces_and_groups_links(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JupyterMixin._repr_mimebundle_ uses updated _render_segments end-to-end."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    monkeypatch.setattr(rich_jupyter, "get_console", lambda: _make_console(width=80))

    text = Text.from_markup(
        "[link=https://example.com?q=中文&x=1]文档[b]加粗[/b][/link] "
    )
    text.append("👨", style="red")
    text.append("\u200d👩\u200d👧", style="blue")

    bundle = text._repr_mimebundle_(include=[], exclude=[])
    html = bundle["text/html"]
    red_css = Style(color="red").get_html_style(DEFAULT_TERMINAL_THEME)
    assert _parse_anchors(html) == [
        ({"href": "https://example.com?q=中文&x=1", "target": "_blank"}, "文档加粗")
    ]
    assert (
        '<a href="https://example.com?q=中文&amp;x=1" target="_blank">'
        '文档<span style="font-weight: bold">加粗</span></a> '
        f'<span style="{red_css}">👨\u200d👩\u200d👧</span>'
    ) in html


def test_jupyter_import_has_no_circular_import_in_fresh_subprocess() -> None:
    """Importing rich.jupyter directly in a fresh Python process triggers no circular import."""
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{_REPO_ROOT}{os.pathsep}{existing}" if existing else str(_REPO_ROOT)
    )
    env["PYTHONUTF8"] = "1"

    probe = (
        "import rich.jupyter as rj; "
        "from rich.segment import Segment; "
        "from rich.style import Style; "
        "out = rj._render_segments(["
        "Segment('👨', Style(color='red')), "
        "Segment('\\u200d👩', Style(color='blue'))]); "
        "assert '👨\\u200d👩' in out; "
        "print(rj.__file__)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    assert (
        Path(completed.stdout.strip()).resolve()
        == (_REPO_ROOT / "rich" / "jupyter.py").resolve()
    )

    bare = subprocess.run(
        [sys.executable, "-c", "import rich.jupyter"],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert bare.returncode == 0, bare.stderr
    assert bare.stderr == ""


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_jupyter_cross_segment_graphemes_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch,
    unicode_version: str,
) -> None:
    """Jupyter HTML coalescing matches split_graphemes across all 21 Unicode versions."""
    assert len(VERSIONS) == 21
    assert VERSIONS[0] == "4.1.0" and VERSIONS[-1] == "17.0.0"
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)
    red = Style(color="red")
    blue = Style(color="blue")
    red_css = red.get_html_style(DEFAULT_TERMINAL_THEME)
    blue_css = blue.get_html_style(DEFAULT_TERMINAL_THEME)

    for case_name, part1, part2 in _SPLIT_GRAPHEME_CASES:
        combined = part1 + part2
        spans, _ = split_graphemes(combined, unicode_version)
        split_idx = 0
        for g_start, g_end, _ in spans:
            if g_start < len(part1):
                split_idx = g_end
            else:
                break
        exp_red = combined[:split_idx]
        exp_blue = combined[split_idx:]
        code = _render_code([Segment(part1, red), Segment(part2, blue)])
        if not exp_blue:
            expected = f'<span style="{red_css}">{exp_red}</span>'
        else:
            expected = (
                f'<span style="{red_css}">{exp_red}</span>'
                f'<span style="{blue_css}">{exp_blue}</span>'
            )
        assert code == expected, (case_name, unicode_version, code)

    if unicode_version == "4.1.0":
        assert _render_code([Segment("🇨", red), Segment("🇳", blue)]) == (
            f'<span style="{red_css}">🇨</span><span style="{blue_css}">🇳</span>'
        )
    elif unicode_version == "17.0.0":
        assert _render_code([Segment("🇨", red), Segment("🇳", blue)]) == (
            f'<span style="{red_css}">🇨🇳</span>'
        )
