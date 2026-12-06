"""Regression tests for Spinner.__rich_measure__ state immutability and wide-frame measurement."""

from __future__ import annotations

import io
from typing import Literal

import pytest

from rich._spinners import SPINNERS
from rich._unicode_data._versions import VERSIONS
from rich.align import Align
from rich.cells import cell_len
from rich.console import Console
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
