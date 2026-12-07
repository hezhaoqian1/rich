"""Regression tests for Spinner.__rich_measure__ state immutability and wide-frame measurement."""

from __future__ import annotations

import io
from collections.abc import Callable
from typing import Literal

import pytest

from rich import box
from rich._spinners import SPINNERS
from rich._unicode_data._versions import VERSIONS
from rich.align import Align
from rich.cells import cell_len
from rich.console import Console, RenderableType
from rich.errors import MarkupError
from rich.measure import Measurement
from rich.padding import Padding
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.rule import Rule
from rich.spinner import Spinner
from rich.status import Status
from rich.style import Style
from rich.table import Table
from rich.text import Text


def _make_console(
    *,
    width: int = 40,
    time_value: float = 0.0,
    color_system: (
        Literal["auto", "standard", "256", "truecolor", "windows"] | None
    ) = None,
) -> tuple[Console, io.StringIO]:
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=width,
        color_system=color_system,
        force_terminal=True,
        legacy_windows=False,
        _environ={},
        get_time=lambda: time_value,
    )
    return console, buffer


def test_repro_a_weather_spinner_panel_fit_and_table_no_wrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repro A: weather spinner after prior render stays single-line in Panel.fit, Table, Align, Padding."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    label = "正在同步主备节点"
    expected_content = f"☀️  {label}"  # 3-cell frame + 1 space + 16-cell CJK = 20 cells

    # 1. Panel.fit: prior render(1.0) sets start_time=1.0; render(0) used to pick 2-cell "⛈ ".
    spinner = Spinner("weather", text=label)
    spinner.render(1.0)
    console, buf = _make_console(width=40, time_value=1.0)

    measurement = Measurement.get(console, console.options, spinner)
    assert measurement == Measurement(16, 20)
    assert spinner.start_time == 1.0

    console.print(Panel.fit(spinner))
    panel_lines = buf.getvalue().splitlines()
    assert len(panel_lines) == 3
    assert expected_content in panel_lines[1]
    assert all(cell_len(line) == 24 for line in panel_lines)

    # 2. Table(no_wrap=True): must not truncate CJK label with "…".
    spinner_table = Spinner("weather", text=label)
    spinner_table.render(1.0)
    table = Table(box=None)
    table.add_column("status", no_wrap=True)
    table.add_row(spinner_table)
    console_t, buf_t = _make_console(width=40, time_value=1.0)
    console_t.print(table)
    table_output = buf_t.getvalue()
    assert expected_content in table_output
    assert "…" not in table_output

    # 3. Align.center: stays single-line.
    spinner_align = Spinner("weather", text=label)
    spinner_align.render(1.0)
    console_a, buf_a = _make_console(width=40, time_value=1.0)
    console_a.print(Align.center(spinner_align))
    align_lines = buf_a.getvalue().splitlines()
    assert len(align_lines) == 1
    assert expected_content in align_lines[0]
    assert cell_len(align_lines[0]) == 40

    # 4. Padding(expand=False): stays single-line with exact width (20 + 2 = 22).
    spinner_pad = Spinner("weather", text=label)
    spinner_pad.render(1.0)
    console_p, buf_p = _make_console(width=40, time_value=1.0)
    console_p.print(Padding(spinner_pad, (0, 1), expand=False))
    pad_lines = buf_p.getvalue().splitlines()
    assert len(pad_lines) == 1
    assert expected_content in pad_lines[0]
    assert cell_len(pad_lines[0]) == 22


def test_repro_b_hearts_spinner_unicode_8_widest_frame_and_no_state_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repro B: fresh hearts spinner under UNICODE_VERSION=8.0.0 measures 3-cell ❤️ and keeps start_time=None."""
    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    label = "正在同步主备节点"

    # Under 8.0.0, frame 0 "💛 " is 2 cells while frame 4 "❤️ " is 3 cells.
    assert cell_len("💛 ") == 2
    assert cell_len("❤️ ") == 3

    spinner = Spinner("hearts", text=label)
    current_time = 0.4
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=40,
        color_system=None,
        force_terminal=True,
        legacy_windows=False,
        _environ={},
        get_time=lambda: current_time,
    )

    measurement = Measurement.get(console, console.options, spinner)
    assert measurement == Measurement(16, 20)
    assert spinner.start_time is None

    # First render inside Panel.fit at t=0.4 must start at frame 0 ("💛 "), not jump to frame 4 ("❤️ ").
    console.print(Panel.fit(spinner))
    first_lines = buf.getvalue().splitlines()
    assert spinner.start_time == 0.4
    assert len(first_lines) == 3
    assert f"💛  {label}" in first_lines[1]
    assert all(cell_len(line) == 24 for line in first_lines)

    # Advance 400ms (4 frames at 100ms interval) to reach widest frame 4 ("❤️ ").
    buf.seek(0)
    buf.truncate(0)
    current_time = 0.8
    console.print(Panel.fit(spinner))
    later_lines = buf.getvalue().splitlines()
    assert len(later_lines) == 3
    assert f"❤️  {label}" in later_lines[1]
    assert all(cell_len(line) == 24 for line in later_lines)


def test_measure_does_not_mutate_spinner_state_or_consume_pending_speed() -> None:
    """Measurement.get must never mutate start_time, speed, frame_no_offset, or pending _update_speed."""
    # 1. Fresh spinner: first render after Panel.fit starts at frame 0 even when get_time() > 0.
    fresh = Spinner("dots", text="loading")
    console, buf = _make_console(width=40, time_value=5.24)
    assert Measurement.get(console, console.options, fresh) == Measurement(7, 9)
    assert fresh.start_time is None
    assert fresh.speed == 1.0
    assert fresh.frame_no_offset == 0.0
    assert fresh._update_speed is None

    console.print(Panel.fit(fresh))
    lines = buf.getvalue().splitlines()
    assert len(lines) == 3
    assert "⠋ loading" in lines[1]
    assert fresh.start_time == 5.24

    # 2. Running spinner with pending update(speed=2.0): measurement must not consume _update_speed.
    running = Spinner("dots", text="sync")
    running.render(1.0)
    running.update(speed=2.0)
    assert running.start_time == 1.0
    assert running.speed == 1.0
    assert running.frame_no_offset == 0.0
    assert running._update_speed == 2.0

    m = Measurement.get(console, console.options, running)
    assert m == Measurement(4, 6)
    assert running.start_time == 1.0
    assert running.speed == 1.0
    assert running.frame_no_offset == 0.0
    assert running._update_speed == 2.0

    # Subsequent render applies the pending speed change cleanly without glitching.
    rendered = running.render(
        1.2
    )  # +200ms at speed=1.0 -> frame_no=2.5 -> frame 2 ("⠹")
    assert isinstance(rendered, Text)
    assert rendered.plain == "⠹ sync"
    assert running.start_time == 1.2
    assert running.speed == 2.0
    assert running.frame_no_offset == pytest.approx(2.5)
    assert running._update_speed is None

    # Next render advances at speed=2.0 (+40ms -> +1.0 frame -> frame_no=3.5 -> frame 3 "⠸").
    rendered_next = running.render(1.24)
    assert isinstance(rendered_next, Text)
    assert rendered_next.plain == "⠸ sync"


@pytest.mark.parametrize(
    "spinner_name", ["weather", "hearts", "earth", "grenade", "christmas"]
)
def test_dynamic_unicode_versions_on_single_reused_spinner(
    monkeypatch: pytest.MonkeyPatch,
    spinner_name: str,
) -> None:
    """A single reused Spinner dynamically tracks active UNICODE_VERSION across all 21 versions."""
    label = "正在同步主备节点"
    label_width = cell_len(label)
    spinner_with_text = Spinner(spinner_name, text=label)
    spinner_bare = Spinner(spinner_name)

    for version in VERSIONS:
        monkeypatch.setenv("UNICODE_VERSION", version)
        expected_frame_width = max(cell_len(frame) for frame in spinner_bare.frames)
        console, _ = _make_console(width=60, time_value=0.0)

        bare_m = Measurement.get(console, console.options, spinner_bare)
        assert bare_m.maximum == expected_frame_width
        assert spinner_bare.start_time is None

        text_m = Measurement.get(console, console.options, spinner_with_text)
        assert text_m.maximum == expected_frame_width + 1 + label_width
        assert spinner_with_text.start_time is None

        # Spot-check every distinct frame fits on a single line inside Panel.fit.
        frame_count = len(spinner_with_text.frames)
        interval_s = spinner_with_text.interval / 1000.0
        for idx in range(frame_count):
            panel_console, panel_buf = _make_console(
                width=60, time_value=idx * interval_s
            )
            frame_spinner = Spinner(spinner_name, text=label)
            frame_spinner.render(0.0)
            panel_console.print(Panel.fit(frame_spinner))
            lines = panel_buf.getvalue().splitlines()
            assert (
                len(lines) == 3
            ), f"{spinner_name} wrapped at version={version}, frame={idx}"
            assert label in lines[1]

    # Switching back and forth on the same instance must immediately reflect new version widths.
    monkeypatch.setenv("UNICODE_VERSION", "8.0.0")
    c_toggle, _ = _make_console(width=60)
    width_v8 = Measurement.get(c_toggle, c_toggle.options, spinner_bare).maximum
    assert width_v8 == max(cell_len(frame) for frame in spinner_bare.frames)

    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    width_v17 = Measurement.get(c_toggle, c_toggle.options, spinner_bare).maximum
    assert width_v17 == max(cell_len(frame) for frame in spinner_bare.frames)

    monkeypatch.setenv("UNICODE_VERSION", "4.1.0")
    width_v4 = Measurement.get(c_toggle, c_toggle.options, spinner_bare).maximum
    assert width_v4 == max(cell_len(frame) for frame in spinner_bare.frames)


def test_custom_str_and_list_frames_wide_emoji_zwj_keycap_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom str and list[str] frames (CJK, ZWJ, keycap, flag, skin tone, single-cell, empty) measure accurately."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    console, _ = _make_console(width=60)

    # 1. str frames with mixed narrow ASCII and wide CJK: must pick wide CJK (width 2).
    cjk_str_spinner = Spinner("dots", text="任务")
    cjk_str_spinner.frames = "a中b文"
    assert Measurement.get(console, console.options, cjk_str_spinner) == Measurement(
        4, 2 + 1 + 4
    )
    assert cjk_str_spinner.start_time is None

    # 2. Single-cell str fast path (ASCII/Braille).
    ascii_spinner = Spinner("dots", text="ok")
    ascii_spinner.frames = "-\\|/"
    assert Measurement.get(console, console.options, ascii_spinner) == Measurement(2, 4)
    assert ascii_spinner.start_time is None

    # 3. list[str] frames with ZWJ, keycap, flag, Fitzpatrick skin tone, and wider combo.
    emoji_spinner = Spinner("dots", text="部署")
    emoji_spinner.frames = [
        "*",
        "👨‍👩‍👧‍👦",
        "1️⃣",
        "🇨🇳",
        "👍🏽",
        "🚀✅",  # 4 cells widest
    ]
    assert Measurement.get(console, console.options, emoji_spinner) == Measurement(
        4, 4 + 1 + 4
    )
    assert emoji_spinner.start_time is None

    # 4. Regional-indicator flag dynamically reflects UNICODE_VERSION (pre-RI 5.2.0 vs 17.0.0).
    flag_spinner = Spinner("dots")
    flag_spinner.frames = ["*", "🇨🇳"]
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    assert Measurement.get(console, console.options, flag_spinner).maximum == cell_len(
        "🇨🇳"
    )
    monkeypatch.setenv("UNICODE_VERSION", "5.2.0")
    assert Measurement.get(console, console.options, flag_spinner).maximum == cell_len(
        "🇨🇳"
    )

    # 5. Empty frames (both list and str) do not raise and do not mutate state.
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    empty_cases: tuple[list[str] | str, ...] = ([], "")
    for empty_frames in empty_cases:
        empty_bare = Spinner("dots")
        empty_bare.frames = empty_frames
        assert Measurement.get(console, console.options, empty_bare) == Measurement(
            0, 0
        )
        assert empty_bare.start_time is None

        empty_with_text = Spinner("dots", text="中文")
        empty_with_text.frames = empty_frames
        assert Measurement.get(
            console, console.options, empty_with_text
        ) == Measurement(4, 5)
        assert empty_with_text.start_time is None


def test_compose_variants_style_empty_markup_text_and_renderables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Measurement and rendering agree across style=None/set, empty text, markup, Text, raw str, and RenderableType."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    console, _ = _make_console(width=60, color_system="truecolor")

    # 1. Empty text ("" and Text("")) with and without style.
    for style in (None, "bold green", Style(color="cyan")):
        for text_arg in ("", Text("")):
            sp = Spinner("weather", text=text_arg, style=style)
            assert Measurement.get(console, console.options, sp) == Measurement(2, 3)
            assert sp.start_time is None

    # 2. Markup string: markup tags do not inflate width, styles preserved in ANSI output.
    markup_sp = Spinner(
        "weather", text="[bold magenta]正在同步主备节点[/bold magenta]", style="green"
    )
    markup_sp.render(1.0)
    c_markup, buf_markup = _make_console(
        width=40, time_value=1.0, color_system="truecolor"
    )
    assert Measurement.get(c_markup, c_markup.options, markup_sp) == Measurement(16, 20)
    c_markup.print(Panel.fit(markup_sp))
    styled_out = buf_markup.getvalue()
    assert "\x1b[" in styled_out
    plain_lines = Text.from_ansi(styled_out).plain.splitlines()
    assert len(plain_lines) == 3
    assert "☀️  正在同步主备节点" in plain_lines[1]
    assert all(cell_len(line) == 24 for line in plain_lines)

    # 3. Pre-built Text object and directly assigned raw str attribute.
    text_obj_sp = Spinner("weather", text=Text("正在同步主备节点", style="cyan"))
    assert Measurement.get(console, console.options, text_obj_sp) == Measurement(16, 20)

    raw_str_sp = Spinner("weather")
    raw_str_sp.text = "正在同步主备节点"
    assert Measurement.get(console, console.options, raw_str_sp) == Measurement(16, 20)
    assert raw_str_sp.start_time is None

    # 4. General RenderableType (Panel, Table, Rule) composed via Table.grid.
    panel_text = Panel.fit("中文面板")  # width = 8 + 4 = 12
    panel_sp = Spinner("weather", text=panel_text)
    panel_sp.render(1.0)
    c_panel, buf_panel = _make_console(width=40, time_value=1.0)
    # 3 (widest frame "☀️ ") + 1 (grid padding) + 12 (Panel.fit) = 16
    assert Measurement.get(c_panel, c_panel.options, panel_sp).maximum == 16
    c_panel.print(Panel.fit(panel_sp))
    outer_lines = buf_panel.getvalue().splitlines()
    assert len(outer_lines) == 5  # 3 lines inner Panel + 2 outer border lines
    assert "中文面板" in buf_panel.getvalue()
    assert all(cell_len(line) == 20 for line in outer_lines)

    inner_table = Table(box=None, show_header=False)
    inner_table.add_row("同步状态", "正常")
    table_sp = Spinner("weather", text=inner_table)
    table_m = Measurement.get(console, console.options, table_sp)
    inner_m = Measurement.get(console, console.options, inner_table)
    assert table_m.maximum == 3 + 1 + inner_m.maximum
    assert table_sp.start_time is None

    rule_sp = Spinner("weather", text=Rule("标题"))
    rule_m = Measurement.get(console, console.options, rule_sp)
    assert rule_m.minimum >= 3 + 1
    assert rule_sp.start_time is None


def test_all_builtin_spinners_measure_without_mutating_state_and_cover_widest_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every built-in spinner in SPINNERS measures cleanly without mutating start_time and covers every frame width."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    console, _ = _make_console(width=80)

    for name in SPINNERS:
        sp = Spinner(name, text="ok")
        m = Measurement.get(console, console.options, sp)
        assert sp.start_time is None
        expected_max = max(cell_len(f) for f in sp.frames) + 1 + cell_len("ok")
        assert m.maximum == expected_max


@pytest.mark.parametrize("unicode_version", ["17.0.0", "15.1.0", "13.0.0", "9.0.0"])
def test_weather_and_emoji_spinners_have_uniform_frame_widths(
    monkeypatch: pytest.MonkeyPatch,
    unicode_version: str,
) -> None:
    """Every frame of SPINNERS['weather'] carries VS16 and measures 3 cells; all emoji spinners are uniform."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)

    weather_frames = SPINNERS["weather"]["frames"]
    assert isinstance(weather_frames, list)
    for idx, frame in enumerate(weather_frames):
        assert "\ufe0f" in frame, f"weather frame {idx} ({frame!r}) missing U+FE0F"
        assert cell_len(frame) == 3, (
            f"weather frame {idx} ({frame!r}) measured {cell_len(frame)} cells "
            f"under UNICODE_VERSION={unicode_version}"
        )

    emoji_spinners = (
        "arrow2",
        "smiley",
        "monkey",
        "hearts",
        "clock",
        "earth",
        "moon",
        "runner",
        "weather",
        "christmas",
    )
    for name in emoji_spinners:
        frames = SPINNERS[name]["frames"]
        assert isinstance(frames, (list, str))
        widths = {cell_len(frame) for frame in frames}
        assert len(widths) == 1, (
            f"emoji spinner {name!r} has inconsistent frame widths {sorted(widths)} "
            f"under UNICODE_VERSION={unicode_version}"
        )


def test_weather_spinner_progress_column_width_and_bar_alignment_stable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Progress(SpinnerColumn('weather'), ...) keeps exact spinner width and bar alignment across all frames."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    frames = SPINNERS["weather"]["frames"]
    interval = SPINNERS["weather"]["interval"]
    assert isinstance(frames, list)
    assert isinstance(interval, int)
    interval_s = interval / 1000.0

    current_time = 0.0
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=40,
        color_system=None,
        force_terminal=True,
        legacy_windows=False,
        _environ={},
        get_time=lambda: current_time,
    )
    progress = Progress(
        SpinnerColumn("weather"),
        TextColumn("{task.description}"),
        BarColumn(bar_width=10),
        console=console,
        get_time=lambda: current_time,
        auto_refresh=False,
    )
    progress.add_task("Sync", total=100, completed=50)

    seen_frames: list[str] = []
    desc_offsets: list[int] = []
    bar_offsets: list[int] = []
    for idx, expected_frame in enumerate(frames):
        current_time = 0.0 if idx == 0 else (idx + 0.1) * interval_s
        buf.seek(0)
        buf.truncate(0)
        console.print(progress.make_tasks_table(progress.tasks))
        lines = buf.getvalue().splitlines()
        assert len(lines) == 1
        line = lines[0]
        assert line.startswith(
            expected_frame
        ), f"frame {idx}: expected prefix {expected_frame!r}, got {line!r}"
        seen_frames.append(expected_frame)
        desc_index = line.index("Sync")
        bar_index = line.index("━")
        desc_offsets.append(cell_len(line[:desc_index]))
        bar_offsets.append(cell_len(line[:bar_index]))

    assert len(seen_frames) == len(frames)
    assert set(desc_offsets) == {4}
    assert len(set(bar_offsets)) == 1


def test_weather_spinner_status_line_count_stable_at_width_22(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Status('正在同步天气数据...', spinner='weather') keeps stable line count without 1<->2 height bouncing."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    label = "正在同步天气数据..."
    assert cell_len(label) == 19  # 8 CJK chars (16) + '...' (3)
    frames = SPINNERS["weather"]["frames"]
    interval = SPINNERS["weather"]["interval"]
    assert isinstance(frames, list)
    assert isinstance(interval, int)
    interval_s = interval / 1000.0

    # At width=22: 3-cell frame + 1 space + 19-cell label = 23 > 22 -> always 2 lines (never bounces 1<->2).
    for console_width, expected_lines in ((22, 2), (23, 1)):
        current_time = 0.0
        buf = io.StringIO()
        console = Console(
            file=buf,
            width=console_width,
            color_system=None,
            force_terminal=True,
            legacy_windows=False,
            _environ={},
            get_time=lambda: current_time,
        )
        status = Status(label, spinner="weather", console=console)

        line_counts: list[int] = []
        for idx, expected_frame in enumerate(frames):
            current_time = 0.0 if idx == 0 else (idx + 0.1) * interval_s
            buf.seek(0)
            buf.truncate(0)
            console.print(status)
            lines = buf.getvalue().splitlines()
            assert lines[0].startswith(
                f"{expected_frame} "
            ), f"width={console_width}, frame {idx}: expected {expected_frame!r}, got {lines[0]!r}"
            line_counts.append(len(lines))
            if expected_lines == 1:
                assert cell_len(lines[0]) == 23

        assert set(line_counts) == {
            expected_lines
        }, f"width={console_width}: unstable line counts {line_counts}"


def test_status_update_falsy_values_match_spinner_recreation() -> None:
    """Status.update(status='', spinner_style='', speed=0.0) clears text/style and freezes frame."""
    current_time = 0.0
    buf_inplace = io.StringIO()
    console_inplace = Console(
        file=buf_inplace,
        width=40,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        _environ={},
        get_time=lambda: current_time,
    )
    buf_recreate = io.StringIO()
    console_recreate = Console(
        file=buf_recreate,
        width=40,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        _environ={},
        get_time=lambda: current_time,
    )

    status_inplace = Status(
        "加载中…🚀", console=console_inplace, spinner_style="red", speed=1.0
    )
    status_recreate = Status(
        "加载中…🚀", console=console_recreate, spinner_style="red", speed=1.0
    )
    prev_spinner = status_inplace.renderable

    console_inplace.print(status_inplace)
    assert buf_inplace.getvalue() == "\x1b[31m⠋\x1b[0m 加载中…🚀\n"
    assert Measurement.get(
        console_inplace, console_inplace.options, status_inplace.renderable
    ) == Measurement(9, 11)

    status_inplace.update(status="", spinner_style="", speed=0.0)
    status_recreate.update(status="", spinner="dots", spinner_style="", speed=0.0)

    assert status_inplace.renderable is prev_spinner
    assert status_inplace.status == status_recreate.status == ""
    assert status_inplace.spinner_style == status_recreate.spinner_style == ""
    assert status_inplace.speed == status_recreate.speed == 0.0
    assert Measurement.get(
        console_inplace, console_inplace.options, status_inplace.renderable
    ) == Measurement(1, 1)

    for t in (0.0, 0.24, 1.60):
        current_time = t
        buf_inplace.seek(0)
        buf_inplace.truncate(0)
        buf_recreate.seek(0)
        buf_recreate.truncate(0)
        console_inplace.print(status_inplace)
        console_recreate.print(status_recreate)
        assert buf_inplace.getvalue() == "⠋\n"
        assert buf_inplace.getvalue() == buf_recreate.getvalue()

    status_inplace.update(status="完成✅")
    buf_inplace.seek(0)
    buf_inplace.truncate(0)
    console_inplace.print(status_inplace)
    assert buf_inplace.getvalue() == "⠋ 完成✅\n"
    assert Measurement.get(
        console_inplace, console_inplace.options, status_inplace.renderable
    ) == Measurement(6, 8)


def test_status_update_speed_only_preserves_text_and_style_and_resumes_smoothly() -> (
    None
):
    """Status.update(speed=...) freezes and resumes smoothly without clearing text or style."""
    current_time = 0.0
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=40,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        _environ={},
        get_time=lambda: current_time,
    )
    status = Status("加载中…🚀", console=console, spinner_style="red", speed=1.0)

    def _render_at(t: float) -> str:
        nonlocal current_time
        current_time = t
        buf.seek(0)
        buf.truncate(0)
        console.print(status)
        return buf.getvalue()

    assert _render_at(0.0) == "\x1b[31m⠋\x1b[0m 加载中…🚀\n"

    # Freeze after 2 frames (+160ms at speed=1.0 -> frame 2 '⠹').
    status.update(speed=0.0)
    assert _render_at(0.16) == "\x1b[31m⠹\x1b[0m 加载中…🚀\n"
    assert status.renderable.speed == 0.0
    assert status.renderable.frame_no_offset == pytest.approx(2.0)
    assert status.renderable._update_speed is None

    # Remains frozen across large time advance.
    assert _render_at(1.60) == "\x1b[31m⠹\x1b[0m 加载中…🚀\n"

    # Resume at 2x speed without clearing Chinese/emoji text or red style.
    # At 2x (40ms/frame): +30ms stays frame 2 ('⠹'), +50ms reaches frame 3 ('⠸').
    status.update(speed=2.0)
    assert _render_at(1.60) == "\x1b[31m⠹\x1b[0m 加载中…🚀\n"
    assert status.renderable.speed == 2.0
    assert _render_at(1.63) == "\x1b[31m⠹\x1b[0m 加载中…🚀\n"
    assert _render_at(1.65) == "\x1b[31m⠸\x1b[0m 加载中…🚀\n"

    # Updating text only must not set a spurious pending speed update or clobber one.
    status.update(status="完成✅")
    assert status.renderable._update_speed is None
    status.update(speed=3.0)
    status.update(status="加载中…🚀")
    assert status.renderable._update_speed == 3.0


def test_status_and_spinner_update_empty_text_object_and_null_style() -> None:
    """Text('') and Style.null() clear existing text and style on both Status and Spinner."""
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=40,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        _environ={},
        get_time=lambda: 0.0,
    )
    status = Status("加载中…🚀", console=console, spinner_style="red", speed=1.0)
    empty_text = Text("")
    null_style = Style.null()
    status.update(status=empty_text, spinner_style=null_style)
    assert status.status is empty_text
    assert status.renderable.text is empty_text
    assert status.spinner_style == null_style
    assert status.renderable.style == null_style
    console.print(status)
    assert buf.getvalue() == "⠋\n"

    spinner = Spinner("dots", text="加载中…🚀", style="red", speed=1.0)
    spinner.update(text=empty_text, style=null_style)
    assert spinner.text is empty_text
    assert spinner.style == null_style
    buf.seek(0)
    buf.truncate(0)
    console.print(spinner)
    assert buf.getvalue() == "⠋\n"


def test_spinner_update_omitted_text_keeps_cjk_and_falsy_updates_work() -> None:
    """Spinner.update preserves text when omitted and honors text='', style='', speed=0.0."""
    current_time = 0.0
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=40,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        _environ={},
        get_time=lambda: current_time,
    )
    spinner = Spinner("dots", text="加载中…🚀", style="red", speed=1.0)

    def _render_at(t: float) -> str:
        nonlocal current_time
        current_time = t
        buf.seek(0)
        buf.truncate(0)
        console.print(spinner)
        return buf.getvalue()

    # Omitting text keeps existing Chinese/emoji text intact.
    spinner.update(style="blue")
    assert _render_at(0.0) == "\x1b[34m⠋\x1b[0m 加载中…🚀\n"

    # Explicit None arguments are no-ops.
    spinner.update(text=None, style=None, speed=None)
    assert _render_at(0.0) == "\x1b[34m⠋\x1b[0m 加载中…🚀\n"
    assert spinner._update_speed is None

    # Explicit empty string clears text cleanly with no trailing space.
    spinner.update(text="")
    assert _render_at(0.0) == "\x1b[34m⠋\x1b[0m\n"

    # Explicit empty style clears blue styling.
    spinner.update(style="")
    assert _render_at(0.0) == "⠋\n"

    # Overwriting pending speed=2.0 with speed=0.0 before render honors 0.0; measure leaves it pending.
    spinner.update(speed=2.0)
    spinner.update(speed=0.0)
    assert spinner._update_speed == 0.0
    assert Measurement.get(console, console.options, spinner) == Measurement(1, 1)
    assert spinner._update_speed == 0.0

    # Render at +240ms (+3 frames at old speed=1.0 -> frame 3 '⠸'), then freeze across time advances.
    assert _render_at(0.24) == "⠸\n"
    assert spinner.speed == 0.0
    assert spinner._update_speed is None
    assert _render_at(2.00) == "⠸\n"
    assert _render_at(10.00) == "⠸\n"

    # Resume at speed=1.0 cleanly with no frame jump or division by zero (80ms/frame).
    spinner.update(speed=1.0)
    assert _render_at(10.00) == "⠸\n"
    assert spinner.speed == 1.0
    assert _render_at(10.07) == "⠸\n"
    assert _render_at(10.09) == "⠼\n"

    # Fresh spinner initialized with speed=0.0 or frozen before first render stays on frame 0.
    init_frozen = Spinner("dots", text="", style="", speed=0.0)
    for t in (5.0, 15.0):
        rendered = init_frozen.render(t)
        assert isinstance(rendered, Text)
        assert rendered.plain == "⠋"

    pre_frozen = Spinner("dots", speed=1.0)
    pre_frozen.update(speed=0.0)
    for t in (5.0, 15.0):
        rendered = pre_frozen.render(t)
        assert isinstance(rendered, Text)
        assert rendered.plain == "⠋"


def test_status_honors_console_markup_false_for_cjk_paths_and_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Status init, update, and spinner swap honor Console(markup=False) without MarkupError."""
    import rich

    buf = io.StringIO()
    console = Console(
        file=buf,
        width=60,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        markup=False,
        _environ={},
        get_time=lambda: 0.0,
    )
    status = console.status("正在同步 [/data/中文]", spinner_style="")
    assert status.status == "正在同步 [/data/中文]"
    console.print(status)
    assert buf.getvalue() == "⠋ 正在同步 [/data/中文]\n"

    buf.seek(0)
    buf.truncate(0)
    status.update("处理 [/tmp/日志.txt]")
    assert status.status == "处理 [/tmp/日志.txt]"
    console.print(status)
    assert buf.getvalue() == "⠋ 处理 [/tmp/日志.txt]\n"

    # Swapping spinner rebuilds Spinner from self.status and must keep markup=False.
    buf.seek(0)
    buf.truncate(0)
    status.update(spinner="line")
    assert status.status == "处理 [/tmp/日志.txt]"
    console.print(status)
    assert buf.getvalue() == "- 处理 [/tmp/日志.txt]\n"

    # Valid-looking markup tags stay literal when markup=False.
    buf.seek(0)
    buf.truncate(0)
    status.update("[bold]纯文本[/bold]")
    assert status.status == "[bold]纯文本[/bold]"
    console.print(status)
    assert buf.getvalue() == "- [bold]纯文本[/bold]\n"

    # markup=False with emoji=True keeps brackets literal while still expanding emoji.
    buf.seek(0)
    buf.truncate(0)
    mixed = console.status("正在同步 [/data/中文] :rocket:", spinner_style="")
    console.print(mixed)
    assert buf.getvalue() == "⠋ 正在同步 [/data/中文] 🚀\n"

    # markup=False with emoji=False keeps both brackets and emoji shortcodes literal.
    buf_plain = io.StringIO()
    console_plain = Console(
        file=buf_plain,
        width=60,
        color_system=None,
        force_terminal=True,
        legacy_windows=False,
        markup=False,
        emoji=False,
        _environ={},
        get_time=lambda: 0.0,
    )
    plain_status = console_plain.status("正在同步 [/data/中文] :rocket:")
    console_plain.print(plain_status)
    assert buf_plain.getvalue() == "⠋ 正在同步 [/data/中文] :rocket:\n"

    # console=None resolves the global console (e.g. after rich.reconfigure(markup=False)).
    buf_global = io.StringIO()
    global_console = Console(
        file=buf_global,
        width=60,
        color_system=None,
        force_terminal=True,
        legacy_windows=False,
        markup=False,
        emoji=False,
        _environ={},
        get_time=lambda: 0.0,
    )
    monkeypatch.setattr(rich, "_console", global_console)
    global_status = Status("正在同步 [/data/中文] :rocket:")
    assert global_status.console is global_console
    global_console.print(global_status)
    assert buf_global.getvalue() == "⠋ 正在同步 [/data/中文] :rocket:\n"


def test_status_honors_console_emoji_false_and_preserves_markup() -> None:
    """Status honors Console(emoji=False) while still parsing markup when markup=True."""
    buf = io.StringIO()
    console = Console(
        file=buf,
        width=60,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        emoji=False,
        _environ={},
        get_time=lambda: 0.0,
    )
    status = console.status(":rocket: 同步中", spinner_style="")
    assert status.status == ":rocket: 同步中"
    console.print(status)
    assert buf.getvalue() == "⠋ :rocket: 同步中\n"

    buf.seek(0)
    buf.truncate(0)
    status.update("[bold]:rocket: 完成[/bold]")
    assert status.status == "[bold]:rocket: 完成[/bold]"
    console.print(status)
    assert buf.getvalue() == "⠋ \x1b[1m:rocket: 完成\x1b[0m\n"

    buf.seek(0)
    buf.truncate(0)
    status.update(spinner="line")
    console.print(status)
    assert buf.getvalue() == "- \x1b[1m:rocket: 完成\x1b[0m\n"


def test_status_honors_console_emoji_variant_widths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Status honors Console(emoji_variant='text' vs 'emoji') in rendered output and measurement."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")

    variant_cases: tuple[tuple[Literal["text", "emoji"], str, int], ...] = (
        ("text", "\u26a0\ufe0e", 1),
        ("emoji", "\u26a0\ufe0f", 2),
    )
    for emoji_variant, expected_glyph, expected_glyph_width in variant_cases:
        buf = io.StringIO()
        console = Console(
            file=buf,
            width=40,
            color_system=None,
            force_terminal=True,
            legacy_windows=False,
            emoji_variant=emoji_variant,
            _environ={},
            get_time=lambda: 0.0,
        )
        status = console.status(":warning: 告警")
        assert status.status == ":warning: 告警"
        assert isinstance(status.renderable.text, Text)
        assert status.renderable.text.plain == f"{expected_glyph} 告警"
        assert cell_len(expected_glyph) == expected_glyph_width
        expected_max = 1 + 1 + expected_glyph_width + 1 + 4
        assert Measurement.get(
            console, console.options, status.renderable
        ) == Measurement(4, expected_max)

        console.print(status)
        line = buf.getvalue().rstrip("\n")
        assert line == f"⠋ {expected_glyph} 告警"
        assert cell_len(line) == expected_max

        # Updating status string and swapping spinner both keep emoji_variant.
        buf.seek(0)
        buf.truncate(0)
        status.update(":warning: 重试")
        console.print(status)
        assert buf.getvalue() == f"⠋ {expected_glyph} 重试\n"

        buf.seek(0)
        buf.truncate(0)
        status.update(spinner="line")
        console.print(status)
        assert buf.getvalue() == f"- {expected_glyph} 重试\n"

    # markup=False also forwards emoji_variant during emoji replacement.
    buf_nomarkup = io.StringIO()
    console_nomarkup = Console(
        file=buf_nomarkup,
        width=40,
        color_system=None,
        force_terminal=True,
        legacy_windows=False,
        markup=False,
        emoji_variant="emoji",
        _environ={},
        get_time=lambda: 0.0,
    )
    status_nomarkup = console_nomarkup.status(":warning: [/data/中文]")
    console_nomarkup.print(status_nomarkup)
    assert buf_nomarkup.getvalue() == "⠋ \u26a0\ufe0f [/data/中文]\n"


def test_status_empty_string_text_passthrough_and_default_markup() -> None:
    """Empty strings stay bare frames, Text passes through unmutated, and default markup still works."""
    buf_plain = io.StringIO()
    console_plain = Console(
        file=buf_plain,
        width=40,
        color_system=None,
        force_terminal=True,
        legacy_windows=False,
        markup=False,
        emoji=False,
        _environ={},
        get_time=lambda: 0.0,
    )
    empty_status = console_plain.status("")
    assert empty_status.status == ""
    assert Measurement.get(
        console_plain, console_plain.options, empty_status.renderable
    ) == Measurement(1, 1)
    console_plain.print(empty_status)
    assert buf_plain.getvalue() == "⠋\n"

    empty_status.update("处理 [/tmp/日志.txt]")
    empty_status.update("")
    assert empty_status.status == ""
    buf_plain.seek(0)
    buf_plain.truncate(0)
    console_plain.print(empty_status)
    assert buf_plain.getvalue() == "⠋\n"

    # Pre-built Text object passes through untouched with identity preserved (no re-parsing).
    buf_default = io.StringIO()
    console_default = Console(
        file=buf_default,
        width=60,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        _environ={},
        get_time=lambda: 0.0,
    )
    raw_text = Text("[bold]原始[/bold] [/bad] :rocket:", style="cyan")
    original_spans = list(raw_text.spans)
    text_status = console_default.status(raw_text, spinner_style="")
    assert text_status.status is raw_text
    assert text_status.renderable.text is raw_text
    assert raw_text.plain == "[bold]原始[/bold] [/bad] :rocket:"
    assert raw_text.spans == original_spans
    text_status.update(spinner="line")
    assert text_status.renderable.text is raw_text
    updated_text = Text("更新 [/path/中文] :warning:", style="green")
    text_status.update(updated_text)
    assert text_status.status is updated_text
    assert text_status.renderable.text is updated_text
    assert updated_text.plain == "更新 [/path/中文] :warning:"

    # Default Console() keeps markup + emoji parsing active without auto-highlighting numbers.
    buf_default.seek(0)
    buf_default.truncate(0)
    markup_status = console_default.status(
        "[bold]同步 123[/bold] :rocket:", spinner_style=""
    )
    assert markup_status.status == "[bold]同步 123[/bold] :rocket:"
    assert isinstance(markup_status.renderable.text, Text)
    assert len(markup_status.renderable.text.spans) == 1
    console_default.print(markup_status)
    assert buf_default.getvalue() == "⠋ \x1b[1m同步 123\x1b[0m 🚀\n"


def _make_encoded_console(
    encoding: str,
    *,
    width: int = 60,
    color_system: (
        Literal["auto", "standard", "256", "truecolor", "windows"] | None
    ) = None,
    legacy_windows: bool = False,
    get_time: Callable[[], float] | None = None,
) -> tuple[Console, io.BytesIO, io.TextIOWrapper]:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, newline="\n")
    console = Console(
        file=stream,
        width=width,
        color_system=color_system,
        force_terminal=True,
        legacy_windows=legacy_windows,
        _environ={},
        get_time=get_time if get_time is not None else (lambda: 0.0),
    )
    return console, raw, stream


def _read_encoded(raw: io.BytesIO, stream: io.TextIOWrapper, encoding: str) -> str:
    stream.flush()
    text = raw.getvalue().decode(encoding)
    raw.seek(0)
    raw.truncate(0)
    return text


@pytest.mark.parametrize(
    "encoding,label",
    [
        ("gbk", "正在加载..."),
        ("cp936", "正在同步中文数据..."),
        ("cp1252", "Loading café..."),
        ("ascii", "Loading..."),
    ],
)
def test_spinner_ascii_only_streams_render_line_frames_without_encode_error(
    encoding: str,
    label: str,
) -> None:
    """Default 'dots' Spinner falls back to ASCII 'line' frames on GBK/cp936/cp1252/ascii."""
    current_time = 0.0
    console, raw, stream = _make_encoded_console(
        encoding, width=60, get_time=lambda: current_time
    )
    assert console.options.ascii_only is True

    spinner = Spinner("dots", label)
    original_frames = spinner.frames

    # Measurement matches 1-cell ASCII fallback width without mutating start_time.
    measurement = Measurement.get(console, console.options, spinner)
    expected_max = 1 + 1 + cell_len(label)
    assert measurement.maximum == expected_max
    assert spinner.start_time is None

    # Cycles through SPINNERS["line"]["frames"] ("-", "\\", "|", "/") at spinner.interval.
    expected_frames = ("-", "\\", "|", "/", "-")
    for idx, expected_frame in enumerate(expected_frames):
        current_time = idx * (spinner.interval / 1000.0)
        console.print(spinner)
        rendered = _read_encoded(raw, stream, encoding)
        assert rendered == f"{expected_frame} {label}\n"
        assert cell_len(rendered.rstrip("\n")) == expected_max

    # self.frames is never mutated and direct render(time) preserves Unicode frames.
    assert spinner.frames == original_frames
    direct = spinner.render(0.0)
    assert isinstance(direct, Text)
    assert direct.plain == f"⠋ {label}"


def test_status_ascii_only_gbk_chinese_and_spinner_swaps() -> None:
    """Status with Chinese text renders cleanly on GBK across default, emoji, and ASCII spinners."""
    current_time = 0.0
    console, raw, stream = _make_encoded_console(
        "gbk", width=60, get_time=lambda: current_time
    )
    assert console.options.ascii_only is True

    status = Status("正在加载...", console=console)
    for idx, expected_frame in enumerate(("-", "\\", "|", "/")):
        current_time = idx * (status.renderable.interval / 1000.0)
        console.print(status)
        assert _read_encoded(raw, stream, "gbk") == f"{expected_frame} 正在加载...\n"

    # In-place status text update keeps ASCII fallback without recreating spinner.
    prev_spinner = status.renderable
    status.update(status="正在处理中文...")
    assert status.renderable is prev_spinner
    console.print(status)
    assert _read_encoded(raw, stream, "gbk") == "/ 正在处理中文...\n"

    # Swapping to an emoji spinner falls back cleanly to ASCII line frames & 1-cell measurement.
    status.update(status="正在同步中文...", spinner="earth")
    earth_m = Measurement.get(console, console.options, status.renderable)
    assert earth_m.maximum == 1 + 1 + cell_len("正在同步中文...")
    assert status.renderable.start_time is None

    current_time = 0.0
    console.print(status)
    assert _read_encoded(raw, stream, "gbk") == "- 正在同步中文...\n"
    current_time = status.renderable.interval / 1000.0
    console.print(status)
    assert _read_encoded(raw, stream, "gbk") == "\\ 正在同步中文...\n"

    # Swapping to an already-ASCII spinner keeps its own frames and width.
    status.update(spinner="bouncingBar")
    bar_m = Measurement.get(console, console.options, status.renderable)
    assert bar_m.maximum == cell_len("[    ]") + 1 + cell_len("正在同步中文...")
    current_time = 0.0
    console.print(status)
    assert _read_encoded(raw, stream, "gbk") == "[    ] 正在同步中文...\n"


def test_spinner_ascii_only_all_builtin_spinners_and_panel_fit_parity() -> None:
    """Every built-in spinner renders cleanly on GBK; ASCII spinners stay intact and Panel.fit matches."""
    console, raw, stream = _make_encoded_console("gbk", width=80)
    assert console.options.ascii_only is True

    for name in SPINNERS:
        spinner = Spinner(name, text="任务")
        is_ascii = (
            spinner.frames.isascii()
            if isinstance(spinner.frames, str)
            else all(frame.isascii() for frame in spinner.frames)
        )
        expected_frame = spinner.frames[0] if is_ascii else "-"
        expected_width = (
            max(cell_len(frame) for frame in spinner.frames) if is_ascii else 1
        )
        expected_total = expected_width + 1 + cell_len("任务")

        measurement = Measurement.get(console, console.options, spinner)
        assert measurement.maximum == expected_total
        assert spinner.start_time is None

        console.print(spinner)
        rendered = _read_encoded(raw, stream, "gbk")
        assert rendered == f"{expected_frame} 任务\n"

    # Panel.fit on wide emoji spinner ("earth" / "weather") matches 1-cell fallback width tightly.
    # Use a local ASCII Box so upstream tests/test_table.py mutating global box.ASCII cannot interfere.
    local_ascii_box = box.Box(
        "+--+\n| ||\n|-+|\n| ||\n|-+|\n|-+|\n| ||\n+--+\n",
        ascii=True,
    )
    for wide_name in ("earth", "weather", "material"):
        wide_spinner = Spinner(wide_name, text="正在加载...")
        expected_inner = 1 + 1 + cell_len("正在加载...")
        assert (
            Measurement.get(console, console.options, wide_spinner).maximum
            == expected_inner
        )
        console.print(Panel.fit(wide_spinner, box=local_ascii_box))
        lines = _read_encoded(raw, stream, "gbk").splitlines()
        assert len(lines) == 3
        assert lines[1] == "| - 正在加载... |"
        assert all(cell_len(line) == expected_inner + 4 for line in lines)

    # Already-ASCII spinners preserve their full frames inside Panel.fit on GBK.
    for ascii_name, expected_first in (
        ("line", "-"),
        ("bouncingBar", "[    ]"),
        ("simpleDots", ".  "),
    ):
        ascii_spinner = Spinner(ascii_name, text="正在加载...")
        expected_inner = cell_len(expected_first) + 1 + cell_len("正在加载...")
        assert (
            Measurement.get(console, console.options, ascii_spinner).maximum
            == expected_inner
        )
        console.print(Panel.fit(ascii_spinner, box=local_ascii_box))
        lines = _read_encoded(raw, stream, "gbk").splitlines()
        assert len(lines) == 3
        assert lines[1] == f"| {expected_first} 正在加载... |"
        assert all(cell_len(line) == expected_inner + 4 for line in lines)


def test_spinner_ascii_only_timing_speed_style_custom_frames_and_renderable() -> None:
    """Speed updates, styles, custom mutated frames, empty frames, and renderable text work under ascii_only."""
    current_time = 0.0
    console, raw, stream = _make_encoded_console(
        "gbk",
        width=60,
        color_system="truecolor",
        get_time=lambda: current_time,
    )

    # 1. Style, speed updates, and freeze continuity across ASCII fallback frames.
    spinner = Spinner("dots", text="正在加载...", style="green", speed=1.0)
    console.print(spinner)
    assert _read_encoded(raw, stream, "gbk") == "\x1b[32m-\x1b[0m 正在加载...\n"
    assert spinner.start_time == 0.0

    spinner.update(speed=2.0)
    assert Measurement.get(console, console.options, spinner).maximum == 13
    assert spinner._update_speed == 2.0

    # +80ms at old speed=1.0 -> frame 1 ("\\"), applies speed=2.0.
    current_time = 0.08
    console.print(spinner)
    assert _read_encoded(raw, stream, "gbk") == "\x1b[32m\\\x1b[0m 正在加载...\n"
    assert spinner.speed == 2.0
    assert spinner.frame_no_offset == pytest.approx(1.0)
    assert spinner.start_time == 0.08
    assert spinner._update_speed is None

    # At 2x speed (40ms/frame): +30ms stays frame 1 ("\\"), +50ms reaches frame 2 ("|").
    current_time = 0.11
    console.print(spinner)
    assert _read_encoded(raw, stream, "gbk") == "\x1b[32m\\\x1b[0m 正在加载...\n"
    current_time = 0.13
    console.print(spinner)
    assert _read_encoded(raw, stream, "gbk") == "\x1b[32m|\x1b[0m 正在加载...\n"

    # Freeze via speed=0.0 at +90ms -> frame 3 ("/"), stays frozen at t=5.0.
    spinner.update(speed=0.0)
    current_time = 0.17
    console.print(spinner)
    assert _read_encoded(raw, stream, "gbk") == "\x1b[32m/\x1b[0m 正在加载...\n"
    current_time = 5.0
    console.print(spinner)
    assert _read_encoded(raw, stream, "gbk") == "\x1b[32m/\x1b[0m 正在加载...\n"

    # Update text and style without breaking ASCII fallback.
    spinner.update(text="完成", style="bold")
    console.print(spinner)
    assert _read_encoded(raw, stream, "gbk") == "\x1b[1m/\x1b[0m 完成\n"

    # 2. Dynamic self.frames mutation (custom ASCII vs non-ASCII vs empty).
    plain_console, plain_raw, plain_stream = _make_encoded_console("gbk", width=60)
    custom = Spinner("dots", text="状态")
    custom.frames = ["*", "+"]
    assert Measurement.get(plain_console, plain_console.options, custom).maximum == 6
    plain_console.print(custom)
    assert _read_encoded(plain_raw, plain_stream, "gbk") == "* 状态\n"

    custom.frames = ["*", "中"]
    assert Measurement.get(plain_console, plain_console.options, custom).maximum == 6
    plain_console.print(custom)
    assert _read_encoded(plain_raw, plain_stream, "gbk") == "- 状态\n"

    empty_cases: tuple[list[str] | str, ...] = ([], "")
    for empty_frames in empty_cases:
        empty_sp = Spinner("dots", text="中文")
        empty_sp.frames = empty_frames
        assert Measurement.get(
            plain_console, plain_console.options, empty_sp
        ) == Measurement(4, 5)

    # 3. Non-Text RenderableType text (Panel) renders cleanly on GBK with matching measurement.
    panel_spinner = Spinner("earth", text=Panel.fit("中文面板"))
    panel_m = Measurement.get(plain_console, plain_console.options, panel_spinner)
    plain_console.print(panel_spinner)
    panel_lines = _read_encoded(plain_raw, plain_stream, "gbk").splitlines()
    assert any("中文面板" in line for line in panel_lines)
    assert any(line.startswith("- ") for line in panel_lines)
    assert max(cell_len(line) for line in panel_lines) == panel_m.maximum


def test_spinner_utf8_and_legacy_windows_utf8_preserve_unicode_frames() -> None:
    """UTF-8 (including cp65001 and legacy_windows=True) keeps Unicode frames; explicit options override works."""
    # 1. UTF-8 with legacy_windows=True must NOT fall back (matches test_spinner.py).
    buf_legacy = io.StringIO()
    legacy_utf8_console = Console(
        file=buf_legacy,
        width=60,
        color_system=None,
        force_terminal=True,
        legacy_windows=True,
        _environ={},
        get_time=lambda: 0.0,
    )
    assert legacy_utf8_console.options.ascii_only is False
    dots_spinner = Spinner("dots", "正在加载...")
    legacy_utf8_console.print(dots_spinner)
    assert buf_legacy.getvalue() == "⠋ 正在加载...\n"

    # 2. cp65001 stream has ascii_only=False and keeps emoji spinner frames & width
    # (use a StringIO subclass so the test also passes on Linux/macOS lacking the cp65001 codec).
    class _CP65001StringIO(io.StringIO):
        @property
        def encoding(self) -> str:
            return "cp65001"

        @encoding.setter
        def encoding(self, value: str) -> None:
            del value

    cp_buf = _CP65001StringIO()
    cp65001_console = Console(
        file=cp_buf,
        width=60,
        color_system=None,
        force_terminal=True,
        legacy_windows=False,
        _environ={},
        get_time=lambda: 0.0,
    )
    assert cp65001_console.options.ascii_only is False
    earth_spinner = Spinner("earth", "正在加载...")
    assert Measurement.get(
        cp65001_console, cp65001_console.options, earth_spinner
    ).maximum == 3 + 1 + cell_len("正在加载...")
    cp65001_console.print(earth_spinner)
    assert cp_buf.getvalue() == "🌍  正在加载...\n"

    # 3. Explicit ConsoleOptions(encoding="gbk") triggers ASCII fallback on a UTF-8 console.
    gbk_options = legacy_utf8_console.options.copy()
    gbk_options.encoding = "gbk"
    assert gbk_options.ascii_only is True
    assert Measurement.get(
        legacy_utf8_console, gbk_options, earth_spinner
    ).maximum == 1 + 1 + cell_len("正在加载...")
    segments = list(legacy_utf8_console.render(earth_spinner, gbk_options))
    rendered_text = "".join(seg.text for seg in segments)
    assert rendered_text == "- 正在加载...\n"

    # 4. GBK with legacy_windows=True still has ascii_only=True and falls back to ASCII.
    legacy_gbk_console, lg_raw, lg_stream = _make_encoded_console(
        "gbk", width=60, legacy_windows=True
    )
    assert legacy_gbk_console.options.ascii_only is True
    legacy_gbk_console.print(Spinner("dots", "正在加载..."))
    assert _read_encoded(lg_raw, lg_stream, "gbk") == "- 正在加载...\n"


def test_spinner_and_status_preserve_text_no_wrap_and_overflow_truncation() -> None:
    """Spinner and Status preserve Text no_wrap/overflow across CJK, pairs, ZWJ emoji, and styles."""
    long_cjk = "正在下载超长的中文模型权重文件"

    # 1. Status with no_wrap=True, overflow="ellipsis" truncates cleanly to 1 line at width 15.
    console, buf = _make_console(width=15)
    status = Status(
        Text(long_cjk, no_wrap=True, overflow="ellipsis"),
        console=console,
    )
    console.print(status)
    assert buf.getvalue() == "⠋ 正在下载超长…\n"
    assert cell_len(buf.getvalue().rstrip("\n")) == 15
    rendered_lines = console.render_lines(status, console.options, pad=False)
    assert len(rendered_lines) == 1
    assert "".join(seg.text for seg in rendered_lines[0]) == "⠋ 正在下载超长…"

    # 2. status.update preserves overflow="crop" and survives spinner swap.
    buf.seek(0)
    buf.truncate(0)
    status.update(status=Text(long_cjk, no_wrap=True, overflow="crop"))
    console.print(status)
    assert buf.getvalue() == "⠋ 正在下载超长 \n"
    assert cell_len(buf.getvalue().rstrip("\n")) == 15

    buf.seek(0)
    buf.truncate(0)
    status.update(spinner="line")
    console.print(status)
    assert buf.getvalue() == "- 正在下载超长 \n"

    # 3. Mixed CJK/English, indivisible "——" / "……" pairs, and ZWJ emoji truncation.
    cases: tuple[tuple[str, int, Literal["ellipsis", "crop"], str], ...] = (
        ("API接口同步Model权重v2.0", 16, "ellipsis", "⠋ API接口同步Mo…\n"),
        ("API接口同步Model权重v2.0", 16, "crop", "⠋ API接口同步Mod\n"),
        ("中文——说明文字", 8, "ellipsis", "⠋ 中文…\n"),
        ("中文——说明文字", 9, "ellipsis", "⠋ 中文——…\n"),
        ("中文——说明文字", 9, "crop", "⠋ 中文—— \n"),
        ("中文……说明文字", 8, "ellipsis", "⠋ 中文…\n"),
        ("中文……说明文字", 9, "ellipsis", "⠋ 中文………\n"),
        ("中文……说明文字", 9, "crop", "⠋ 中文…… \n"),
        ("同步👨‍👩‍👧‍👦家庭相册", 10, "ellipsis", "⠋ 同步👨‍👩‍👧‍👦 …\n"),
        ("同步👨‍👩‍👧‍👦家庭相册", 9, "ellipsis", "⠋ 同步👨‍👩‍👧‍👦…\n"),
        ("同步👨‍👩‍👧‍👦家庭相册", 8, "ellipsis", "⠋ 同步 …\n"),
        ("同步👨‍👩‍👧‍👦家庭相册", 9, "crop", "⠋ 同步👨‍👩‍👧‍👦 \n"),
        ("同步👨‍👩‍👧‍👦家庭相册", 7, "crop", "⠋ 同步 \n"),
    )
    for label, width, overflow, expected in cases:
        case_console, case_buf = _make_console(width=width)
        spinner = Spinner("dots", Text(label, no_wrap=True, overflow=overflow))
        case_console.print(spinner)
        out = case_buf.getvalue()
        assert out == expected, (label, width, overflow, out)
        assert out.count("\n") == 1
        assert cell_len(out.rstrip("\n")) <= width

    # 4. Base style on Text does not leak onto spinner frame/separator and inline spans survive.
    styled_text = Text(long_cjk, style="cyan", no_wrap=True, overflow="ellipsis")
    styled_text.stylize("bold red", 0, 2)
    styled_spinner = Spinner("dots", styled_text, style="green")
    composed = styled_spinner.render(0.0)
    assert isinstance(composed, Text)
    assert composed.style == ""
    assert composed.no_wrap is True
    assert composed.overflow == "ellipsis"
    color_console, color_buf = _make_console(width=15, color_system="truecolor")
    color_console.print(styled_spinner)
    assert (
        color_buf.getvalue()
        == "\x1b[32m⠋\x1b[0m \x1b[1;31m正在\x1b[0m\x1b[36m下载超长…\x1b[0m\n"
    )

    # 5. Explicit no_wrap=False overrides console.print(..., no_wrap=True).
    wrap_console, wrap_buf = _make_console(width=10)
    wrap_spinner = Spinner("dots", Text("正在 下载 中文", no_wrap=False))
    wrap_console.print(wrap_spinner, no_wrap=True)
    assert wrap_buf.getvalue().count("\n") > 1


def test_spinner_preserves_text_truncation_under_gbk_ascii_only() -> None:
    """GBK (ascii_only=True) Status/Spinner combine ASCII fallback frames with Text truncation."""
    long_cjk = "正在下载超长的中文模型权重文件"
    console, raw, stream = _make_encoded_console("gbk", width=15)
    assert console.options.ascii_only is True

    status = Status(
        Text(long_cjk, no_wrap=True, overflow="ellipsis"),
        console=console,
    )
    console.print(status)
    out = _read_encoded(raw, stream, "gbk")
    assert out == "- 正在下载超长…\n"
    assert cell_len(out.rstrip("\n")) == 15

    status.update(status=Text(long_cjk, no_wrap=True, overflow="crop"))
    console.print(status)
    out_crop = _read_encoded(raw, stream, "gbk")
    assert out_crop == "- 正在下载超长 \n"
    assert cell_len(out_crop.rstrip("\n")) == 15

    # Wide emoji spinner falls back to 1-cell "-" on GBK before truncating.
    earth = Spinner("earth", Text(long_cjk, no_wrap=True, overflow="ellipsis"))
    console.print(earth)
    assert _read_encoded(raw, stream, "gbk") == "- 正在下载超长…\n"

    # Indivisible "——" / "……" pairs also truncate cleanly on GBK without splitting or errors.
    for label, width, expected in (
        ("中文——说明文字", 8, "- 中文…\n"),
        ("中文——说明文字", 9, "- 中文——…\n"),
        ("中文……说明文字", 8, "- 中文…\n"),
        ("中文……说明文字", 9, "- 中文………\n"),
    ):
        pair_console, pair_raw, pair_stream = _make_encoded_console("gbk", width=width)
        pair_console.print(
            Spinner("dots", Text(label, no_wrap=True, overflow="ellipsis"))
        )
        assert _read_encoded(pair_raw, pair_stream, "gbk") == expected


def test_spinner_preserves_text_justify_methods() -> None:
    """Spinner preserves Text justify ('right', 'center', 'left', 'full') on UTF-8 and GBK."""
    console, buf = _make_console(width=15)

    console.print(Spinner("dots", Text("正在加载", justify="right")))
    assert buf.getvalue() == "     ⠋ 正在加载\n"
    assert cell_len(buf.getvalue().rstrip("\n")) == 15

    buf.seek(0)
    buf.truncate(0)
    console.print(Spinner("dots", Text("正在加载", justify="center")))
    expected_center = "".join(
        seg.text
        for seg in console.render(Text("⠋ 正在加载", justify="center"), console.options)
    )
    assert buf.getvalue() == expected_center
    assert buf.getvalue().startswith("  ⠋ 正在加载")

    # Explicit justify="left" overrides ConsoleOptions(justify="right") during render().
    right_options = console.options.update(justify="right")
    left_spinner = Spinner("dots", Text("正在加载", justify="left"))
    left_rendered = "".join(
        seg.text for seg in console.render(left_spinner, right_options)
    )
    expected_left = "".join(
        seg.text
        for seg in console.render(Text("⠋ 正在加载", justify="left"), right_options)
    )
    assert left_rendered == expected_left
    assert left_rendered == "⠋ 正在加载     \n"

    # justify="full" matches Text("⠋ ...", justify="full") on wrapped lines.
    full_console, full_buf = _make_console(width=10)
    full_console.print(Spinner("dots", Text("正在 加载 中文", justify="full")))
    expected_full = "".join(
        seg.text
        for seg in full_console.render(
            Text("⠋ 正在 加载 中文", justify="full"), full_console.options
        )
    )
    assert full_buf.getvalue() == expected_full

    # justify="right" combined with no_wrap=True, overflow="ellipsis" stays 1 line matching Text.
    narrow_console, narrow_buf = _make_console(width=14)
    narrow_console.print(
        Spinner(
            "dots",
            Text("正在下载超长的", justify="right", no_wrap=True, overflow="ellipsis"),
        )
    )
    assert narrow_buf.getvalue() == "⠋ 正在下载超 …\n"
    assert cell_len(narrow_buf.getvalue().rstrip("\n")) == 14

    pair_right_console, pair_right_buf = _make_console(width=8)
    pair_right_console.print(
        Spinner(
            "dots",
            Text("中文——说明文字", justify="right", no_wrap=True, overflow="ellipsis"),
        )
    )
    assert pair_right_buf.getvalue() == " ⠋ 中文…\n"
    assert cell_len(pair_right_buf.getvalue().rstrip("\n")) == 8

    # GBK ascii_only preserves justify="right" with ASCII fallback frame.
    gbk_console, gbk_raw, gbk_stream = _make_encoded_console("gbk", width=15)
    gbk_console.print(Spinner("dots", Text("正在加载", justify="right")))
    assert _read_encoded(gbk_raw, gbk_stream, "gbk") == "     - 正在加载\n"


def test_spinner_preserves_text_tab_size_and_measurement_parity() -> None:
    """Spinner preserves explicit Text tab_size (including 0) and keeps __rich_measure__ exact."""
    console, buf = _make_console(width=40)
    tab_cases: tuple[tuple[str, int, str, int], ...] = (
        ("a\tb", 0, "⠋ ab\n", 4),
        ("a\tb", 2, "⠋ a b\n", 5),
        ("a\tb", 4, "⠋ a b\n", 5),
        ("a\tb", 8, "⠋ a     b\n", 9),
        ("中\t结", 0, "⠋ 中结\n", 6),
        ("中\t结", 2, "⠋ 中  结\n", 8),
        ("中\t结", 4, "⠋ 中    结\n", 10),
    )
    for label, tab_size, expected_render, expected_width in tab_cases:
        spinner = Spinner("dots", Text(label, tab_size=tab_size))
        composed = spinner.render(0.0)
        assert isinstance(composed, Text)
        assert composed.tab_size == tab_size

        measurement = Measurement.get(console, console.options, spinner)
        assert measurement.maximum == expected_width, (label, tab_size, measurement)

        buf.seek(0)
        buf.truncate(0)
        console.print(spinner)
        rendered = buf.getvalue()
        assert rendered == expected_render, (label, tab_size, rendered)
        assert cell_len(rendered.rstrip("\n")) == measurement.maximum

    # Panel.fit sizes directly to the tab_size=2 composed width.
    local_ascii_box = box.Box("+--+\n| ||\n|-+|\n| ||\n|-+|\n|-+|\n| ||\n+--+\n")
    buf.seek(0)
    buf.truncate(0)
    console.print(
        Panel.fit(Spinner("dots", Text("a\tb", tab_size=2)), box=local_ascii_box)
    )
    panel_lines = buf.getvalue().splitlines()
    assert panel_lines[1] == "| ⠋ a b |"
    assert all(cell_len(line) == 9 for line in panel_lines)

    # no_wrap=True measurement matches directly constructed Text.
    nowrap_spinner = Spinner(
        "dots", Text("正在 加载", no_wrap=True, overflow="ellipsis")
    )
    assert Measurement.get(console, console.options, nowrap_spinner) == Measurement.get(
        console,
        console.options,
        Text("⠋ 正在 加载", no_wrap=True, overflow="ellipsis"),
    )

    # GBK ascii_only measurement matches rendered width with tab_size=2 on wide emoji spinner.
    gbk_console, gbk_raw, gbk_stream = _make_encoded_console("gbk", width=40)
    gbk_spinner = Spinner("earth", Text("a\tb", tab_size=2))
    assert Measurement.get(gbk_console, gbk_console.options, gbk_spinner).maximum == 5
    gbk_console.print(gbk_spinner)
    assert _read_encoded(gbk_raw, gbk_stream, "gbk") == "- a b\n"


def test_spinner_default_text_end_and_raw_str_parity() -> None:
    """Default Text attributes, end='\\n', raw str self.text, and empty Text remain unchanged."""
    default_composed = Spinner("dots", Text("hello")).render(0.0)
    assert isinstance(default_composed, Text)
    assert default_composed.plain == "⠋ hello"
    assert default_composed.style == ""
    assert default_composed.justify is None
    assert default_composed.overflow is None
    assert default_composed.no_wrap is None
    assert default_composed.tab_size == 8
    assert default_composed.end == "\n"

    # end="" / custom end on self.text must NOT override assembled end="\n".
    for custom_end in ("", "!"):
        spinner = Spinner(
            "dots",
            Text("hello", end=custom_end, no_wrap=True, overflow="ellipsis"),
        )
        composed = spinner.render(0.0)
        assert isinstance(composed, Text)
        assert composed.end == "\n"
        assert composed.no_wrap is True
        assert composed.overflow == "ellipsis"
        console, buf = _make_console(width=20)
        console.print(spinner)
        assert buf.getvalue() == "⠋ hello\n"

    # Directly assigned raw str keeps Text.assemble(frame, " ", self.text) parity.
    raw_spinner = Spinner("dots")
    raw_spinner.text = "hello"
    raw_composed = raw_spinner.render(0.0)
    assert isinstance(raw_composed, Text)
    assert raw_composed.plain == "⠋ hello"
    assert raw_composed.justify is None
    assert raw_composed.overflow is None
    assert raw_composed.no_wrap is None
    assert raw_composed.tab_size == 8
    assert raw_composed.end == "\n"

    # Empty Text still renders bare frame without trailing space.
    empty_spinner = Spinner(
        "dots", Text("", justify="right", no_wrap=True, overflow="ellipsis")
    )
    empty_composed = empty_spinner.render(0.0)
    assert isinstance(empty_composed, Text)
    assert empty_composed.plain == "⠋"

    # Default Text (no_wrap=None) still honors console.print(..., no_wrap=True, overflow="ellipsis").
    opt_console, opt_buf = _make_console(width=15)
    opt_console.print(
        Spinner("dots", Text("正在下载超长的中文模型权重文件")),
        no_wrap=True,
        overflow="ellipsis",
    )
    assert opt_buf.getvalue() == "⠋ 正在下载超长…\n"


def test_spinner_defers_markup_for_cjk_paths_and_per_call_override() -> None:
    """Spinner init and update defer markup so CJK paths work under markup=False and per-call overrides."""
    path_label = "正在同步 [/data/中文]"
    spinner = Spinner("dots", path_label)

    buf_off = io.StringIO()
    console_off = Console(
        file=buf_off,
        width=60,
        color_system=None,
        force_terminal=True,
        legacy_windows=False,
        markup=False,
        _environ={},
        get_time=lambda: 0.0,
    )
    expected_width = 1 + 1 + cell_len(path_label)
    assert (
        Measurement.get(console_off, console_off.options, spinner).maximum
        == expected_width
    )
    assert spinner.start_time is None

    console_off.print(spinner)
    assert buf_off.getvalue() == f"⠋ {path_label}\n"

    local_ascii_box = box.Box(
        "+--+\n| ||\n|-+|\n| ||\n|-+|\n|-+|\n| ||\n+--+\n",
        ascii=True,
    )
    buf_off.seek(0)
    buf_off.truncate(0)
    console_off.print(Panel.fit(spinner, box=local_ascii_box))
    panel_lines = buf_off.getvalue().splitlines()
    assert panel_lines[1] == f"| ⠋ {path_label} |"
    assert all(cell_len(line) == expected_width + 4 for line in panel_lines)

    # Default markup=True console with per-call markup=False renders and measures literally.
    console_on, buf_on = _make_console(width=60, color_system="truecolor")
    no_markup_opts = console_on.options.update(markup=False)
    assert (
        Measurement.get(console_on, no_markup_opts, spinner).maximum == expected_width
    )
    console_on.print(spinner, markup=False)
    assert buf_on.getvalue() == f"⠋ {path_label}\n"

    buf_on.seek(0)
    buf_on.truncate(0)
    console_on.print(Panel.fit(spinner, box=local_ascii_box), markup=False)
    assert buf_on.getvalue().splitlines()[1] == f"| ⠋ {path_label} |"

    # Spinner.update(text=...) also defers parsing; style-only update preserves deferred text.
    updated_label = "处理 [/tmp/日志.txt]"
    spinner.update(text=updated_label)
    spinner.update(style="green")
    buf_on.seek(0)
    buf_on.truncate(0)
    console_on.print(spinner, markup=False)
    assert buf_on.getvalue() == f"\x1b[32m⠋\x1b[0m {updated_label}\n"

    buf_off.seek(0)
    buf_off.truncate(0)
    console_off.print(spinner)
    assert buf_off.getvalue() == f"⠋ {updated_label}\n"

    # Empty update clears back to bare frame without trailing space.
    spinner.update(text="", style="")
    assert Measurement.get(console_off, console_off.options, spinner) == Measurement(
        1, 1
    )
    buf_off.seek(0)
    buf_off.truncate(0)
    console_off.print(spinner)
    assert buf_off.getvalue() == "⠋\n"

    # Tag-only markup is bare under markup=True and literal under markup=False.
    tag_only = Spinner("dots", "[bold][/bold]")
    buf_on.seek(0)
    buf_on.truncate(0)
    console_on.print(tag_only)
    assert buf_on.getvalue() == "⠋\n"
    buf_off.seek(0)
    buf_off.truncate(0)
    console_off.print(tag_only)
    assert buf_off.getvalue() == "⠋ [bold][/bold]\n"

    # MarkupError on markup=True print, standalone render, or .text leaves deferred state intact.
    bad = Spinner("dots", path_label)
    with pytest.raises(MarkupError):
        console_on.print(bad)
    assert bad.start_time is None
    with pytest.raises(MarkupError):
        bad.render(1.0)
    assert bad.start_time is None
    with pytest.raises(MarkupError):
        _ = bad.text
    buf_off.seek(0)
    buf_off.truncate(0)
    console_off.print(bad)
    assert buf_off.getvalue() == f"⠋ {path_label}\n"

    # Markup parsing still disables auto-highlighting of numbers (matching Text.from_markup).
    buf_on.seek(0)
    buf_on.truncate(0)
    console_on.print(Spinner("dots", "[bold]同步 123[/bold]"))
    assert buf_on.getvalue() == "⠋ \x1b[1m同步 123\x1b[0m\n"


@pytest.mark.parametrize(
    "encoding,label,updated",
    [
        ("gbk", "[bold]同步中[/bold] :rocket:", "路径 [/data/中文] :warning:"),
        ("cp936", "[bold]同步中[/bold] :rocket:", "路径 [/data/中文] :warning:"),
        ("ascii", "[bold]syncing[/bold] :rocket:", "path [/data/log] :warning:"),
    ],
)
def test_spinner_honors_markup_false_emoji_false_on_strict_encodings(
    encoding: str,
    label: str,
    updated: str,
) -> None:
    """Strict GBK/cp936/ascii streams render markup=False, emoji=False Spinner with zero encode errors."""
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, newline="\n")
    console = Console(
        file=stream,
        width=60,
        color_system=None,
        force_terminal=True,
        legacy_windows=False,
        markup=False,
        emoji=False,
        _environ={},
        get_time=lambda: 0.0,
    )
    spinner = Spinner("dots", label)
    expected_width = 1 + 1 + cell_len(label)
    assert Measurement.get(console, console.options, spinner).maximum == expected_width
    console.print(spinner)
    assert _read_encoded(raw, stream, encoding) == f"- {label}\n"

    spinner.update(text=updated)
    assert Measurement.get(
        console, console.options, spinner
    ).maximum == 1 + 1 + cell_len(updated)
    console.print(spinner)
    assert _read_encoded(raw, stream, encoding) == f"- {updated}\n"

    # markup=True with emoji=False parses markup while keeping emoji shortcodes ASCII-safe.
    raw_styled = io.BytesIO()
    stream_styled = io.TextIOWrapper(raw_styled, encoding=encoding, newline="\n")
    console_styled = Console(
        file=stream_styled,
        width=60,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        markup=True,
        emoji=False,
        _environ={},
        get_time=lambda: 0.0,
    )
    styled_spinner = Spinner("dots", label)
    inner_word = "同步中" if encoding != "ascii" else "syncing"
    console_styled.print(styled_spinner)
    assert (
        _read_encoded(raw_styled, stream_styled, encoding)
        == f"- \x1b[1m{inner_word}\x1b[0m :rocket:\n"
    )


def test_spinner_honors_console_emoji_variant_render_and_measure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shared Spinner honors Console(emoji_variant='text' vs 'emoji') in render and measurement."""
    monkeypatch.setenv("UNICODE_VERSION", "17.0.0")
    shared = Spinner("dots", ":warning: 警告")
    local_ascii_box = box.Box(
        "+--+\n| ||\n|-+|\n| ||\n|-+|\n|-+|\n| ||\n+--+\n",
        ascii=True,
    )

    variant_cases: tuple[tuple[Literal["text", "emoji"], str, int], ...] = (
        ("text", "\u26a0\ufe0e", 1),
        ("emoji", "\u26a0\ufe0f", 2),
    )
    for emoji_variant, expected_glyph, glyph_width in variant_cases:
        buf = io.StringIO()
        console = Console(
            file=buf,
            width=40,
            color_system=None,
            force_terminal=True,
            legacy_windows=False,
            emoji_variant=emoji_variant,
            _environ={},
            get_time=lambda: 0.0,
        )
        assert cell_len(expected_glyph) == glyph_width
        expected_max = 1 + 1 + glyph_width + 1 + 4
        assert Measurement.get(console, console.options, shared) == Measurement(
            4, expected_max
        )
        console.print(shared)
        line = buf.getvalue().rstrip("\n")
        assert line == f"⠋ {expected_glyph} 警告"
        assert cell_len(line) == expected_max

        buf.seek(0)
        buf.truncate(0)
        console.print(Panel.fit(shared, box=local_ascii_box))
        panel_lines = buf.getvalue().splitlines()
        assert panel_lines[1] == f"| ⠋ {expected_glyph} 警告 |"
        assert all(
            cell_len(panel_line) == expected_max + 4 for panel_line in panel_lines
        )

    # markup=False still expands emoji according to Console.emoji_variant.
    buf_mixed = io.StringIO()
    console_mixed = Console(
        file=buf_mixed,
        width=40,
        color_system=None,
        force_terminal=True,
        legacy_windows=False,
        markup=False,
        emoji_variant="emoji",
        _environ={},
        get_time=lambda: 0.0,
    )
    mixed = Spinner("dots", ":warning: [/data/中文]")
    console_mixed.print(mixed)
    assert buf_mixed.getvalue() == "⠋ \u26a0\ufe0f [/data/中文]\n"


def test_spinner_shared_instance_reused_across_markup_modes_and_standalone_render() -> (
    None
):
    """Rendering a shared Spinner across consoles and standalone render() never mutates deferred markup."""
    spinner = Spinner("dots", "[bold]同步[/bold] :rocket:")

    buf_plain = io.StringIO()
    console_plain = Console(
        file=buf_plain,
        width=60,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        markup=False,
        emoji=False,
        _environ={},
        get_time=lambda: 0.0,
    )
    buf_off_emoji_on = io.StringIO()
    console_off_emoji_on = Console(
        file=buf_off_emoji_on,
        width=60,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
        markup=False,
        emoji=True,
        _environ={},
        get_time=lambda: 0.0,
    )
    console_rich, buf_rich = _make_console(width=60, color_system="truecolor")

    # 1. markup=False, emoji=False
    assert Measurement.get(console_plain, console_plain.options, spinner).maximum == (
        1 + 1 + cell_len("[bold]同步[/bold] :rocket:")
    )
    console_plain.print(spinner)
    assert buf_plain.getvalue() == "⠋ [bold]同步[/bold] :rocket:\n"

    # 2. markup=True, emoji=True
    assert Measurement.get(console_rich, console_rich.options, spinner).maximum == (
        1 + 1 + cell_len("同步 🚀")
    )
    console_rich.print(spinner)
    assert buf_rich.getvalue() == "⠋ \x1b[1m同步\x1b[0m 🚀\n"

    # 3. markup=True console with per-call markup=False
    buf_rich.seek(0)
    buf_rich.truncate(0)
    assert Measurement.get(
        console_rich, console_rich.options.update(markup=False), spinner
    ).maximum == (1 + 1 + cell_len("[bold]同步[/bold] 🚀"))
    console_rich.print(spinner, markup=False)
    assert buf_rich.getvalue() == "⠋ [bold]同步[/bold] 🚀\n"

    # 4. markup=False console with per-call markup=True
    assert Measurement.get(
        console_off_emoji_on, console_off_emoji_on.options.update(markup=True), spinner
    ).maximum == (1 + 1 + cell_len("同步 🚀"))
    console_off_emoji_on.print(spinner, markup=True)
    assert buf_off_emoji_on.getvalue() == "⠋ \x1b[1m同步\x1b[0m 🚀\n"

    # 5. Standalone render(0.0) parses markup without latching _text_markup
    standalone = spinner.render(0.0)
    assert isinstance(standalone, Text)
    assert standalone.plain == "⠋ 同步 🚀"
    assert any(str(span.style) == "bold" for span in standalone.spans)

    # 6. Back to markup=False, emoji=False: still literal!
    buf_plain.seek(0)
    buf_plain.truncate(0)
    console_plain.print(spinner)
    assert buf_plain.getvalue() == "⠋ [bold]同步[/bold] :rocket:\n"


def test_spinner_text_property_lazy_materialization_setter_and_subclass_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct .text lazily materializes Text with persistent mutations; setter stays raw; subclasses still fire."""
    console_rich, buf_rich = _make_console(width=60, color_system="truecolor")
    buf_off = io.StringIO()
    console_off = Console(
        file=buf_off,
        width=60,
        color_system=None,
        force_terminal=True,
        legacy_windows=False,
        markup=False,
        _environ={},
        get_time=lambda: 0.0,
    )

    # 1. Lazy materialization and persistent in-place stylize() mutation.
    spinner = Spinner("dots", "[bold]同步中[/bold]")
    materialized = spinner.text
    assert isinstance(materialized, Text)
    assert str(materialized) == "同步中"
    materialized.stylize("red")
    assert spinner.text is materialized
    console_rich.print(spinner)
    assert buf_rich.getvalue() == "⠋ \x1b[1;31m同步中\x1b[0m\n"

    # 2. Empty default text also materializes as falsy Text("").
    empty_spinner = Spinner("dots")
    assert isinstance(empty_spinner.text, Text)
    assert str(empty_spinner.text) == ""
    assert not empty_spinner.text

    # 3. Direct spinner.text = "[/raw]" stays unparsed raw str even on markup=True console.
    spinner.text = "[/raw]"
    assert isinstance(spinner.text, str)
    assert spinner.text == "[/raw]"
    assert Measurement.get(console_rich, console_rich.options, spinner).maximum == (
        1 + 1 + len("[/raw]")
    )
    buf_rich.seek(0)
    buf_rich.truncate(0)
    console_rich.print(spinner)
    assert buf_rich.getvalue() == "⠋ [/raw]\n"

    # 4. update(text=...) restores deferred markup mode after direct raw assignment.
    spinner.update(text="[/updated]")
    console_off.print(spinner)
    assert buf_off.getvalue() == "⠋ [/updated]\n"
    with pytest.raises(MarkupError):
        console_rich.print(spinner)

    # 5. Subclass overriding render() still fires when initialized with str text.
    class CustomSpinner(Spinner):
        def __init__(self, name: str, text: RenderableType = "") -> None:
            super().__init__(name, text)
            self.calls: list[float] = []

        def render(self, time: float) -> RenderableType:
            self.calls.append(time)
            return Text(f"custom:{time:.1f}")

    sub = CustomSpinner("dots", "hello")
    buf_rich.seek(0)
    buf_rich.truncate(0)
    console_rich.print(sub)
    assert sub.calls == [0.0]
    assert buf_rich.getvalue() == "custom:0.0\n"

    # Instance-patched render() also still fires on normal Spinner with deferred str text.
    patched = Spinner("dots", "hello")
    patched_calls: list[float] = []

    def _custom_render(time: float) -> RenderableType:
        patched_calls.append(time)
        return Text(f"patched:{time:.1f}")

    monkeypatch.setattr(patched, "render", _custom_render)
    buf_rich.seek(0)
    buf_rich.truncate(0)
    console_rich.print(patched)
    assert patched_calls == [0.0]
    assert buf_rich.getvalue() == "patched:0.0\n"

    # 6. Progress(SpinnerColumn()) default spinner.text access stays healthy.
    progress = Progress(SpinnerColumn(), console=console_off, auto_refresh=False)
    progress.add_task("sync", total=10)
    col = progress.columns[0]
    assert isinstance(col, SpinnerColumn)
    assert col.get_table_column().no_wrap is False
