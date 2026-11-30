"""Regression tests for Tree.__rich_measure__ guide cell width measurement."""

from __future__ import annotations

import io

import pytest

from rich._unicode_data._versions import VERSIONS
from rich.cells import cell_len
from rich.columns import Columns
from rich.console import Console, RenderableType
from rich.measure import Measurement
from rich.panel import Panel
from rich.table import Table
from rich.tree import GuideType, Tree


def _make_console(
    width: int = 80,
    *,
    legacy_windows: bool = False,
) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=40,
        record=True,
        force_terminal=True,
        legacy_windows=legacy_windows,
        color_system="truecolor",
        _environ={},
    )


class _AsciiConsole(Console):
    @property
    def encoding(self) -> str:
        return "ascii"


def _make_ascii_console(width: int = 80) -> Console:
    return _AsciiConsole(
        file=io.StringIO(),
        width=width,
        height=40,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system=None,
        _environ={},
    )


def _render_lines(console: Console, renderable: RenderableType) -> list[str]:
    console.print(renderable)
    return console.export_text(styles=False).splitlines()


class WideSixCellTree(Tree):
    TREE_GUIDES: list[GuideType] = [
        ("      ", "│     ", "├───> ", "└───> "),
        ("      ", "┃     ", "┣━━━> ", "┗━━━> "),
        ("      ", "║     ", "╠═══> ", "╚═══> "),
    ]


class CompactTwoCellTree(Tree):
    TREE_GUIDES: list[GuideType] = [
        ("  ", "│ ", "├─", "└─"),
        ("  ", "┃ ", "┣━", "┗━"),
        ("  ", "║ ", "╠═", "╚═"),
    ]


class EmojiGuideTree(Tree):
    TREE_GUIDES: list[GuideType] = [
        ("    ", "│   ", "├─🚀 ", "└─🚀 "),
        ("    ", "┃   ", "┣━🚀 ", "┗━🚀 "),
        ("    ", "║   ", "╠═🚀 ", "╚═🚀 "),
    ]


class AsymmetricGuideTree(Tree):
    # SPACE=2, CONTINUE=4, FORK=6, END=3
    TREE_GUIDES: list[GuideType] = [
        ("  ", "│   ", "├──── ", "└─ "),
        ("  ", "┃   ", "┣━━━━ ", "┗━ "),
        ("  ", "║   ", "╠════ ", "╚═ "),
    ]


class MixedStyleWidthTree(Tree):
    # normal=2, bold=5, double(underline2)=7
    TREE_GUIDES: list[GuideType] = [
        ("  ", "│ ", "├─", "└─"),
        ("     ", "┃    ", "┣━━> ", "┗━━> "),
        ("       ", "║      ", "╠════> ", "╚════> "),
    ]


class WideAsciiGuideTree(Tree):
    ASCII_GUIDES: GuideType = ("      ", "|     ", "+---> ", "`---> ")


class CompactAsciiGuideTree(Tree):
    ASCII_GUIDES: GuideType = ("  ", "| ", "+-", "`-")


class SingleGuideEntryTree(Tree):
    TREE_GUIDES: list[GuideType] = [
        ("  ", "│ ", "├─", "└─"),
    ]


def test_wide_custom_guides_cjk_emoji_measure_and_panel_fit() -> None:
    """Wide 6-cell custom guides with CJK/emoji labels measure accurately for Panel.fit and Table."""
    tree = WideSixCellTree("📁 根")
    service = tree.add("📂 服务")
    service.add("1️⃣ 订单中心")
    service.add("❤‍🔥 告警")

    console = _make_console(width=80)
    measurement = Measurement.get(console, console.options, tree)
    rendered_lines = _render_lines(_make_console(width=80), tree)

    expected_max = max(cell_len(line) for line in rendered_lines)
    # Level 2 indent is 6 + 6 = 12; "1️⃣ 订单中心" has word min width = cell_len("订单中心") = 8
    # and full width = cell_len("1️⃣ 订单中心") = 11 -> total max = 23, min = 20.
    order_min, order_max = Measurement.get(console, console.options, "1️⃣ 订单中心")
    alert_min, alert_max = Measurement.get(console, console.options, "❤‍🔥 告警")
    service_min, service_max = Measurement.get(console, console.options, "📂 服务")
    root_min, root_max = Measurement.get(console, console.options, "📁 根")

    expected_min = max(
        root_min,
        service_min + 6,
        order_min + 12,
        alert_min + 12,
    )
    assert expected_max == max(
        root_max,
        service_max + 6,
        order_max + 12,
        alert_max + 12,
    )
    assert measurement == Measurement(expected_min, expected_max)

    # Panel.fit must fit all lines without wrapping
    panel_lines = _render_lines(_make_console(width=80), Panel.fit(tree))
    assert len(panel_lines) == len(rendered_lines) + 2
    assert all(cell_len(line) == expected_max + 4 for line in panel_lines)
    for tree_line, panel_line in zip(rendered_lines, panel_lines[1:-1]):
        assert tree_line in panel_line

    # Table cell must also allocate exact width without wrapping
    table = Table()
    table.add_column("Services")
    table.add_row(tree)
    table_lines = _render_lines(_make_console(width=80), table)
    table_body = "\n".join(table_lines)
    for tree_line in rendered_lines:
        assert tree_line in table_body


def test_compact_two_cell_guides_measure_and_panel_fit() -> None:
    """Compact 2-cell guides do not over-measure with hardcoded 4-cell indentation."""
    tree = CompactTwoCellTree("📁 根")
    service = tree.add("📂 服务")
    service.add("1️⃣ 订单中心")
    service.add("❤‍🔥 告警")

    console = _make_console(width=80)
    measurement = Measurement.get(console, console.options, tree)
    rendered_lines = _render_lines(_make_console(width=80), tree)

    expected_max = max(cell_len(line) for line in rendered_lines)
    order_min, order_max = Measurement.get(console, console.options, "1️⃣ 订单中心")
    assert expected_max == order_max + 4  # 2 levels * 2 cells = 4 (not 8)
    assert measurement == Measurement(order_min + 4, expected_max)

    panel_lines = _render_lines(_make_console(width=80), Panel.fit(tree))
    assert len(panel_lines) == len(rendered_lines) + 2
    assert all(cell_len(line) == expected_max + 4 for line in panel_lines)


def test_emoji_guides_measure_and_panel_fit() -> None:
    """Emoji guides measure real cell width (4 for SPACE/CONTINUE, 5 for FORK/END)."""
    tree = EmojiGuideTree("root")
    branch = tree.add("branch")
    leaf = branch.add("item")
    leaf.add("deep")

    console = _make_console(width=80)
    measurement = Measurement.get(console, console.options, tree)
    rendered_lines = _render_lines(_make_console(width=80), tree)

    # Depth 0: "root" -> 4
    # Depth 1: "└─🚀 branch" -> 5 + 6 = 11
    # Depth 2: "    └─🚀 item" -> 4 + 5 + 4 = 13
    # Depth 3: "        └─🚀 deep" -> 4 + 4 + 5 + 4 = 17
    expected_max = max(cell_len(line) for line in rendered_lines)
    assert expected_max == 17
    assert measurement == Measurement(17, 17)

    panel_lines = _render_lines(_make_console(width=80), Panel.fit(tree))
    assert len(panel_lines) == len(rendered_lines) + 2
    assert all(cell_len(line) == expected_max + 4 for line in panel_lines)
    for tree_line, panel_line in zip(rendered_lines, panel_lines[1:-1]):
        assert tree_line in panel_line


def test_asymmetric_space_continue_fork_end_guides() -> None:
    """Asymmetric SPACE/CONTINUE/FORK/END widths are tracked accurately per branch position."""
    # Case 1: non-last child + non-last grandchild -> [CONTINUE(4), FORK(6)] = 10
    tree_fork = AsymmetricGuideTree("r")
    c1 = tree_fork.add("a")
    c1.add("12345")  # indent = 4 + 6 = 10 -> total 15
    c1.add("12345")  # indent = 4 + 3 = 7 -> total 12
    c2 = tree_fork.add("b")  # indent = 3 -> total 4
    c2.add("12345")  # indent = 2 + 3 = 5 -> total 10

    console = _make_console(width=80)
    rendered_fork = _render_lines(_make_console(width=80), tree_fork)
    assert max(cell_len(line) for line in rendered_fork) == 15
    assert Measurement.get(console, console.options, tree_fork) == Measurement(15, 15)

    # Case 2: widest node is last grandchild under last child -> [SPACE(2), END(3)] = 5
    tree_space_end = AsymmetricGuideTree("r")
    tree_space_end.add("a")  # indent = 6 -> total 7
    last_child = tree_space_end.add("b")  # indent = 3 -> total 4
    last_child.add("1234567890")  # indent = 2 + 3 = 5 -> total 15

    rendered_space_end = _render_lines(_make_console(width=80), tree_space_end)
    assert max(cell_len(line) for line in rendered_space_end) == 15
    assert Measurement.get(console, console.options, tree_space_end) == Measurement(
        15, 15
    )

    # Case 3: widest node is non-last grandchild under last child -> [SPACE(2), FORK(6)] = 8
    tree_space_fork = AsymmetricGuideTree("r")
    last_branch = tree_space_fork.add("b")
    last_branch.add("12345")  # indent = 2 + 6 = 8 -> total 13
    last_branch.add("12345")  # indent = 2 + 3 = 5 -> total 10

    rendered_space_fork = _render_lines(_make_console(width=80), tree_space_fork)
    assert max(cell_len(line) for line in rendered_space_fork) == 13
    assert Measurement.get(console, console.options, tree_space_fork) == Measurement(
        13, 13
    )

    # Case 4: widest node is last grandchild under non-last child -> [CONTINUE(4), END(3)] = 7
    tree_cont_end = AsymmetricGuideTree("r")
    first_branch = tree_cont_end.add("a")
    first_branch.add("x")  # indent = 4 + 6 = 10 -> total 11
    first_branch.add("1234567")  # indent = 4 + 3 = 7 -> total 14
    tree_cont_end.add("b")

    rendered_cont_end = _render_lines(_make_console(width=80), tree_cont_end)
    assert max(cell_len(line) for line in rendered_cont_end) == 14
    assert Measurement.get(console, console.options, tree_cont_end) == Measurement(
        14, 14
    )


def test_ascii_only_custom_guides_measure_and_panel_fit() -> None:
    """options.ascii_only selects ASCII_GUIDES widths instead of TREE_GUIDES or level * 4."""
    wide_tree = WideAsciiGuideTree("root")
    wide_child = wide_tree.add("mid")
    wide_child.add("leaf")

    ascii_console = _make_ascii_console(width=80)
    utf_console = _make_console(width=80)

    # ASCII_GUIDES are 6 cells/level -> depth 2 indent = 12 -> "leaf" total = 16
    ascii_lines = _render_lines(_make_ascii_console(width=80), wide_tree)
    assert max(cell_len(line) for line in ascii_lines) == 16
    assert Measurement.get(
        ascii_console, ascii_console.options, wide_tree
    ) == Measurement(16, 16)

    # UTF-8 console uses default 4-cell TREE_GUIDES -> depth 2 indent = 8 -> "leaf" total = 12
    utf_lines = _render_lines(_make_console(width=80), wide_tree)
    assert max(cell_len(line) for line in utf_lines) == 12
    assert Measurement.get(utf_console, utf_console.options, wide_tree) == Measurement(
        12, 12
    )

    # Compact 2-cell ASCII_GUIDES -> depth 2 indent = 4 -> "leaf" total = 8
    compact_tree = CompactAsciiGuideTree("root")
    compact_tree.add("mid").add("leaf")
    compact_ascii_lines = _render_lines(_make_ascii_console(width=80), compact_tree)
    assert max(cell_len(line) for line in compact_ascii_lines) == 8
    assert Measurement.get(
        ascii_console, ascii_console.options, compact_tree
    ) == Measurement(8, 8)

    # Panel.fit with ascii_only fits tightly
    panel_lines = _render_lines(_make_ascii_console(width=80), Panel.fit(wide_tree))
    assert len(panel_lines) == len(ascii_lines) + 2
    assert all(cell_len(line) == 16 + 4 for line in panel_lines)


def test_hide_root_custom_guides() -> None:
    """hide_root=True skips root label and root guide column while measuring descendants accurately."""
    tree = WideSixCellTree("IGNORED_VERY_LONG_ROOT_" + "X" * 40, hide_root=True)
    child = tree.add("📂 服务")
    grand = child.add("1️⃣ 订单中心")
    grand.add("leaf")

    console = _make_console(width=80)
    rendered_lines = _render_lines(_make_console(width=80), tree)
    expected_max = max(cell_len(line) for line in rendered_lines)

    # child: indent 0 -> cell_len("📂 服务") = 7
    # grand: indent 6 -> 6 + 11 = 17
    # leaf: indent 12 -> 12 + 4 = 16
    assert expected_max == 17
    grand_min, grand_max = Measurement.get(console, console.options, "1️⃣ 订单中心")
    assert expected_max == grand_max + 6
    assert Measurement.get(console, console.options, tree) == Measurement(
        max(grand_min + 6, 16), expected_max
    )

    # hide_root=True with no children or expanded=False produces Measurement(0, 0)
    empty_hidden = WideSixCellTree("hidden", hide_root=True)
    assert Measurement.get(console, console.options, empty_hidden) == Measurement(0, 0)

    collapsed_hidden = WideSixCellTree("hidden", hide_root=True, expanded=False)
    collapsed_hidden.add("should not appear")
    assert Measurement.get(console, console.options, collapsed_hidden) == Measurement(
        0, 0
    )


def test_expanded_false_custom_guides() -> None:
    """Collapsed nodes exclude their descendants from measurement."""
    collapsed_root = WideSixCellTree("root", expanded=False)
    collapsed_root.add("deeply hidden very long label")

    console = _make_console(width=80)
    assert Measurement.get(console, console.options, collapsed_root) == Measurement(
        4, 4
    )

    tree = WideSixCellTree("root")
    collapsed_branch = tree.add("closed", expanded=False)
    collapsed_branch.add("should not be measured at all " + "Z" * 30)
    open_branch = tree.add("open")
    open_branch.add("leaf")

    rendered_lines = _render_lines(_make_console(width=80), tree)
    # "root"=4, "├───> closed"=12, "└───> open"=10, "      └───> leaf"=16
    expected_max = max(cell_len(line) for line in rendered_lines)
    assert expected_max == 16
    assert Measurement.get(console, console.options, tree) == Measurement(16, 16)


def test_bold_double_guide_style_inheritance_and_legacy_windows() -> None:
    """guide_style bold/underline2 inheritance and legacy_windows fallback match __rich_console__."""
    console = _make_console(width=80, legacy_windows=False)

    # 1. Inherited bold: bold parent -> "red" child keeps bold(5) for grandchildren
    inherited_tree = MixedStyleWidthTree("r")
    bold_branch = inherited_tree.add("b", guide_style="bold")
    bold_branch.add("c", guide_style="red").add("leaf")
    # [SPACE(2), SPACE(5), END(5)] + 4 = 16
    inherited_lines = _render_lines(
        _make_console(width=80, legacy_windows=False), inherited_tree
    )
    assert max(cell_len(line) for line in inherited_lines) == 16
    assert Measurement.get(console, console.options, inherited_tree) == Measurement(
        16, 16
    )

    # 2. Reset bold: bold parent -> "not bold" child resets to normal(2) for grandchildren
    reset_tree = MixedStyleWidthTree("r")
    reset_bold = reset_tree.add("b", guide_style="bold")
    reset_bold.add("c", guide_style="not bold").add("leaf")
    # [SPACE(2), SPACE(5), END(2)] + 4 = 13
    reset_lines = _render_lines(
        _make_console(width=80, legacy_windows=False), reset_tree
    )
    assert max(cell_len(line) for line in reset_lines) == 13
    assert Measurement.get(console, console.options, reset_tree) == Measurement(13, 13)

    # 3. Double (underline2 / "uu") branch uses TREE_GUIDES[2] (7 cells)
    double_only = MixedStyleWidthTree("r")
    double_only.add("d", guide_style="uu").add("leaf")
    # [SPACE(2), END(7)] + 4 = 13
    double_rendered = _render_lines(
        _make_console(width=80, legacy_windows=False), double_only
    )
    assert max(cell_len(line) for line in double_rendered) == 13
    assert Measurement.get(console, console.options, double_only) == Measurement(13, 13)

    # 4. Bold + underline2: bold takes precedence (5 cells), matching __rich_console__
    both_tree = MixedStyleWidthTree("r")
    both_tree.add("d", guide_style="bold uu").add("leaf")
    # [SPACE(2), END(5)] + 4 = 11
    both_rendered = _render_lines(
        _make_console(width=80, legacy_windows=False), both_tree
    )
    assert max(cell_len(line) for line in both_rendered) == 11
    assert Measurement.get(console, console.options, both_tree) == Measurement(11, 11)

    # 5. hide_root=True with styled child: root guide omitted, child's "uu" guide applies to grandchild
    hidden_styled = MixedStyleWidthTree("IGNORED", hide_root=True)
    hidden_styled.add("d", guide_style="uu").add("leaf")
    # [END(7)] + 4 = 11
    hidden_rendered = _render_lines(
        _make_console(width=80, legacy_windows=False), hidden_styled
    )
    assert max(cell_len(line) for line in hidden_rendered) == 11
    assert Measurement.get(console, console.options, hidden_styled) == Measurement(
        11, 11
    )

    # 6. legacy_windows=True always uses TREE_GUIDES[0] (2 cells/level)
    legacy_console = _make_console(width=80, legacy_windows=True)
    legacy_rendered = _render_lines(
        _make_console(width=80, legacy_windows=True), double_only
    )
    # [SPACE(2), END(2)] + 4 = 8
    assert max(cell_len(line) for line in legacy_rendered) == 8
    assert Measurement.get(
        legacy_console, legacy_console.options, double_only
    ) == Measurement(8, 8)

    # 7. Subclass with single TREE_GUIDES entry does not raise IndexError
    single_entry = SingleGuideEntryTree("r")
    single_entry.add("child").add("leaf")
    single_rendered = _render_lines(_make_console(width=80), single_entry)
    assert max(cell_len(line) for line in single_rendered) == 8
    assert Measurement.get(console, console.options, single_entry) == Measurement(8, 8)


@pytest.mark.parametrize("unicode_version", VERSIONS)
@pytest.mark.parametrize("hide_root", [False, True])
def test_default_tree_and_emoji_guide_parity_across_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch,
    unicode_version: str,
    hide_root: bool,
) -> None:
    """Default 4-cell Tree and emoji-guide Tree match rendered widths across all 21 Unicode versions."""
    assert len(VERSIONS) == 21
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)

    # 1. Default Tree parity (exact 4 cells per visible depth)
    default_tree = Tree("📁 根", hide_root=hide_root)
    service = default_tree.add("📂 服务")
    service.add("1️⃣ 订单中心")
    service.add("❤‍🔥 告警")

    console = _make_console(width=80)
    default_rendered = _render_lines(_make_console(width=80), default_tree)
    default_measurement = Measurement.get(console, console.options, default_tree)
    assert default_measurement.maximum == max(
        cell_len(line) for line in default_rendered
    )

    # Verify exact match with expected 4-cell indent formula for default guides
    expected_default_max = max(
        *([] if hide_root else [cell_len("📁 根")]),
        cell_len("📂 服务") + (0 if hide_root else 4),
        cell_len("1️⃣ 订单中心") + (4 if hide_root else 8),
        cell_len("❤‍🔥 告警") + (4 if hide_root else 8),
    )
    assert default_measurement.maximum == expected_default_max

    # 2. Emoji guide Tree dynamically tracks emoji guide width in every Unicode version
    emoji_tree = EmojiGuideTree("📁 根", hide_root=hide_root)
    emoji_service = emoji_tree.add("📂 服务")
    emoji_service.add("1️⃣ 订单中心")
    emoji_service.add("❤‍🔥 告警")

    emoji_rendered = _render_lines(_make_console(width=80), emoji_tree)
    emoji_measurement = Measurement.get(console, console.options, emoji_tree)
    assert emoji_measurement.maximum == max(cell_len(line) for line in emoji_rendered)


class WideForkNarrowContinueTree(Tree):
    # SPACE=1, CONTINUE=1, FORK=6, END=2
    TREE_GUIDES: list[GuideType] = [
        (" ", " ", "├─────", "└─"),
        (" ", " ", "┣━━━━━", "┗━"),
        (" ", " ", "╠═════", "╚═"),
    ]


def test_panel_fit_tree_with_columns_child_subtracts_indent() -> None:
    """Tree.__rich_measure__ subtracts guide indent when measuring Columns children."""
    tree = Tree("📁 项目模块")
    tree.add(Columns(["核心网关.py", "用户认证.py", "数据存储.py"]))

    # At width=36, Columns receives 36 - 4 = 32 -> 2 cols (width 23) + 4 indent = 27.
    console_36 = _make_console(width=36)
    rendered_tree = _render_lines(_make_console(width=36), tree)
    assert max(cell_len(line) for line in rendered_tree) == 27
    assert Measurement.get(console_36, console_36.options, tree) == Measurement(27, 27)

    # Panel.fit(tree) at width=40 must fit tightly at 31 cols with 0 trailing blank gap.
    panel_lines = _render_lines(_make_console(width=40), Panel.fit(tree))
    assert len(panel_lines) == len(rendered_tree) + 2
    assert all(cell_len(line) == 31 for line in panel_lines)
    assert "│ └── 核心网关.py 用户认证.py │" in panel_lines

    # ASCII console also fits tightly at 31 cols.
    ascii_console_36 = _make_ascii_console(width=36)
    assert Measurement.get(
        ascii_console_36, ascii_console_36.options, tree
    ) == Measurement(27, 27)
    ascii_panel_lines = _render_lines(_make_ascii_console(width=40), Panel.fit(tree))
    assert all(cell_len(line) == 31 for line in ascii_panel_lines)
    assert any(" `-- 核心网关.py 用户认证.py " in line for line in ascii_panel_lines)

    # Wide 6-cell custom guides: at width=40, available=34 < 35 -> 2 cols (23) + 6 = 29.
    wide_tree = WideSixCellTree("📁 项目模块")
    wide_tree.add(Columns(["核心网关.py", "用户认证.py", "数据存储.py"]))
    console_40 = _make_console(width=40)
    wide_rendered = _render_lines(_make_console(width=40), wide_tree)
    assert max(cell_len(line) for line in wide_rendered) == 29
    assert Measurement.get(console_40, console_40.options, wide_tree) == Measurement(
        29, 29
    )
    wide_panel = _render_lines(_make_console(width=44), Panel.fit(wide_tree))
    assert all(cell_len(line) == 33 for line in wide_panel)

    # Emoji 5-cell custom guides: at width=39, available=34 < 35 -> 2 cols (23) + 5 = 28.
    emoji_tree = EmojiGuideTree("📁 项目模块")
    emoji_tree.add(Columns(["核心网关.py", "用户认证.py", "数据存储.py"]))
    console_39 = _make_console(width=39)
    emoji_rendered = _render_lines(_make_console(width=39), emoji_tree)
    assert max(cell_len(line) for line in emoji_rendered) == 28
    assert Measurement.get(console_39, console_39.options, emoji_tree) == Measurement(
        28, 28
    )
    emoji_panel = _render_lines(_make_console(width=43), Panel.fit(emoji_tree))
    assert all(cell_len(line) == 32 for line in emoji_panel)


def test_depth_two_columns_child_and_nested_tree_subtract_indent() -> None:
    """Depth-2 Columns child and nested Tree with Columns subtract cumulative indent."""
    tree = Tree("📁 项目模块")
    service = tree.add("📂 服务")
    service.add(Columns(["核心网关.py", "用户认证.py", "数据存储.py"]))

    # Depth 2 indent = 8; at width=40, available=32 -> 2 cols (23) + 8 = 31.
    console_40 = _make_console(width=40)
    rendered_40 = _render_lines(_make_console(width=40), tree)
    assert max(cell_len(line) for line in rendered_40) == 31
    assert Measurement.get(console_40, console_40.options, tree) == Measurement(31, 31)
    panel_44 = _render_lines(_make_console(width=44), Panel.fit(tree))
    assert all(cell_len(line) == 35 for line in panel_44)
    assert "│     └── 核心网关.py 用户认证.py │" in panel_44

    # At width=30, available=22 < 23 -> 1 col (11) + 8 = 19.
    console_30 = _make_console(width=30)
    rendered_30 = _render_lines(_make_console(width=30), tree)
    assert max(cell_len(line) for line in rendered_30) == 19
    assert Measurement.get(console_30, console_30.options, tree) == Measurement(19, 19)
    panel_34 = _render_lines(_make_console(width=34), Panel.fit(tree))
    assert all(cell_len(line) == 23 for line in panel_34)

    # Nested Tree with Columns child: outer subtracts 4, inner subtracts 4 -> 23 + 8 = 31.
    inner = Tree("📂 子模块")
    inner.add(Columns(["核心网关.py", "用户认证.py", "数据存储.py"]))
    outer = Tree("📁 根")
    outer.add(inner)
    nested_rendered = _render_lines(_make_console(width=40), outer)
    assert max(cell_len(line) for line in nested_rendered) == 31
    assert Measurement.get(console_40, console_40.options, outer) == Measurement(31, 31)
    nested_panel = _render_lines(_make_console(width=44), Panel.fit(outer))
    assert all(cell_len(line) == 35 for line in nested_panel)


def test_columns_of_trees_fits_side_by_side() -> None:
    """Columns([tree1, tree2]) lays out trees side-by-side instead of stacking."""
    tree1 = Tree("📁 项目模块")
    tree1.add(Columns(["核心网关.py", "用户认证.py", "数据存储.py"]))
    tree2 = Tree("📋 状态")
    tree2.add("正常")

    # At width=38: tree1 measures 27 (38-4=34 -> 2 cols=23, +4=27), tree2 measures 8.
    # Total side-by-side = 27 + 1 + 8 = 36 <= 38 (buggy HEAD measured tree1=38 and stacked).
    cols = Columns([tree1, tree2])
    console = _make_console(width=38)
    assert Measurement.get(console, console.options, tree1) == Measurement(27, 27)
    assert Measurement.get(console, console.options, tree2) == Measurement(8, 8)
    assert Measurement.get(console, console.options, cols) == Measurement(36, 36)

    rendered = _render_lines(_make_console(width=38), cols)
    assert len(rendered) == 3
    assert "📁 项目模块" in rendered[0] and "📋 状态" in rendered[0]
    assert "└── 核心网关.py 用户认证.py" in rendered[1] and "└── 正常" in rendered[1]
    assert max(cell_len(line) for line in rendered) == 36


def test_tree_nested_table_and_panel_children_subtract_indent() -> None:
    """Nested Table and Panel.fit children receive reduced max_width during measurement."""
    table = Table()
    table.add_column("文件")
    table.add_row(Columns(["核心网关.py", "用户认证.py", "数据存储.py"]))

    tree_table = Tree("📁 项目模块")
    tree_table.add(table)

    # At width=40: table gets 36 -> inner Columns gets 32 -> 2 cols (23) -> table=27 -> tree=31.
    console_40 = _make_console(width=40)
    rendered_table_tree = _render_lines(_make_console(width=40), tree_table)
    assert max(cell_len(line) for line in rendered_table_tree) == 31
    assert Measurement.get(console_40, console_40.options, tree_table) == Measurement(
        31, 31
    )
    panel_table = _render_lines(_make_console(width=44), Panel.fit(tree_table))
    assert all(cell_len(line) == 35 for line in panel_table)

    # Panel.fit(Columns) child inside Tree: same 36 -> 32 -> 23 -> panel=27 -> tree=31.
    tree_panel = Tree("📁 项目模块")
    tree_panel.add(Panel.fit(Columns(["核心网关.py", "用户认证.py", "数据存储.py"])))
    rendered_panel_tree = _render_lines(_make_console(width=40), tree_panel)
    assert max(cell_len(line) for line in rendered_panel_tree) == 31
    assert Measurement.get(console_40, console_40.options, tree_panel) == Measurement(
        31, 31
    )
    outer_panel = _render_lines(_make_console(width=44), Panel.fit(tree_panel))
    assert all(cell_len(line) == 35 for line in outer_panel)


def test_hide_root_and_collapsed_subtract_only_visible_indent() -> None:
    """hide_root=True subtracts only visible guide levels; expanded=False skips descendants."""
    console_36 = _make_console(width=36)

    # Depth 1 under hide_root=True has indent=0 -> Columns gets full 36 -> 3 cols (35).
    hidden_d1 = Tree("IGNORED_ROOT", hide_root=True)
    hidden_d1.add(Columns(["核心网关.py", "用户认证.py", "数据存储.py"]))
    rendered_d1 = _render_lines(_make_console(width=36), hidden_d1)
    assert max(cell_len(line) for line in rendered_d1) == 35
    assert Measurement.get(console_36, console_36.options, hidden_d1) == Measurement(
        35, 35
    )

    # Depth 2 under hide_root=True has indent=4 -> Columns gets 32 -> 2 cols (23) + 4 = 27.
    hidden_d2 = Tree("IGNORED_ROOT", hide_root=True)
    hidden_d2.add("📂 服务").add(Columns(["核心网关.py", "用户认证.py", "数据存储.py"]))
    rendered_d2 = _render_lines(_make_console(width=36), hidden_d2)
    assert max(cell_len(line) for line in rendered_d2) == 27
    assert Measurement.get(console_36, console_36.options, hidden_d2) == Measurement(
        27, 27
    )
    panel_d2 = _render_lines(_make_console(width=40), Panel.fit(hidden_d2))
    assert all(cell_len(line) == 31 for line in panel_d2)

    # Collapsed branch with Columns child does not affect measurement.
    collapsed = Tree("📁 项目模块")
    branch = collapsed.add("📂 收起", expanded=False)
    branch.add(Columns(["核心网关.py", "用户认证.py", "数据存储.py"]))
    assert Measurement.get(console_36, console_36.options, collapsed) == Measurement(
        8, 11
    )


def test_deep_nesting_indent_exceeds_max_width() -> None:
    """Nodes with indent >= options.max_width render nothing and do not inflate measurement."""
    deep = Tree("r")
    deep.add("a").add("b").add("c")

    # width=8: depth 0 ('r'=1) and depth 1 ('└── a'=5) render; depth 2/3 have avail <= 0.
    console_8 = _make_console(width=8)
    rendered_8 = _render_lines(_make_console(width=8), deep)
    assert rendered_8 == ["r", "└── a"]
    assert Measurement.get(console_8, console_8.options, deep) == Measurement(5, 5)
    panel_12 = _render_lines(_make_console(width=12), Panel.fit(deep))
    assert all(cell_len(line) == 9 for line in panel_12)

    # width=4: only root ('r'=1) renders.
    console_4 = _make_console(width=4)
    rendered_4 = _render_lines(_make_console(width=4), deep)
    assert rendered_4 == ["r"]
    assert Measurement.get(console_4, console_4.options, deep) == Measurement(1, 1)

    # width=10: depths 0..2 render (max 9); depth 3 (indent 12) does not render.
    console_10 = _make_console(width=10)
    rendered_10 = _render_lines(_make_console(width=10), deep)
    assert max(cell_len(line) for line in rendered_10) == 9
    assert Measurement.get(console_10, console_10.options, deep) == Measurement(9, 9)

    # Direct __rich_measure__ call with max_width=0 returns Measurement(0, 0).
    assert deep.__rich_measure__(
        console_8, console_8.options.update_width(0)
    ) == Measurement(0, 0)

    # hide_root=True deep nesting at width=8: depth 1 ('a'=1), depth 2 ('└── b'=5), depth 3 skipped.
    deep_hidden = Tree("IGNORED", hide_root=True)
    deep_hidden.add("a").add("b").add("c")
    rendered_hidden_8 = _render_lines(_make_console(width=8), deep_hidden)
    assert rendered_hidden_8 == ["a", "└── b"]
    assert Measurement.get(console_8, console_8.options, deep_hidden) == Measurement(
        5, 5
    )

    # Asymmetric guides: parent FORK(6) >= width(6) is skipped, but grandchild CONTINUE(1)+END(2)=3 renders.
    asym = WideForkNarrowContinueTree("r")
    skipped_parent = asym.add("skip_me")
    skipped_parent.add("ok")
    asym.add("x")
    console_6 = _make_console(width=6)
    rendered_asym = _render_lines(_make_console(width=6), asym)
    assert rendered_asym == ["r", " └─ok", "└─x"]
    assert Measurement.get(console_6, console_6.options, asym) == Measurement(5, 5)


@pytest.mark.parametrize("unicode_version", VERSIONS)
def test_emoji_guide_tree_with_columns_child_across_all_unicode_versions(
    monkeypatch: pytest.MonkeyPatch,
    unicode_version: str,
) -> None:
    """EmojiGuideTree with Columns child matches rendered width across all 21 Unicode versions."""
    monkeypatch.setenv("UNICODE_VERSION", unicode_version)

    tree = EmojiGuideTree("📁 根")
    tree.add(Columns(["核心网关.py", "用户认证.py", "数据存储.py"]))

    for width in (38, 39):
        console = _make_console(width=width)
        rendered = _render_lines(_make_console(width=width), tree)
        expected_max = max(cell_len(line) for line in rendered)

        measurement = Measurement.get(console, console.options, tree)
        assert measurement.maximum == expected_max

        panel_lines = _render_lines(_make_console(width=width + 4), Panel.fit(tree))
        assert len(panel_lines) == len(rendered) + 2
        assert all(cell_len(line) == expected_max + 4 for line in panel_lines)
