"""Regression tests for wide-char, emoji, URL, and long-token folding in rich._inspect."""

from __future__ import annotations

import io

from rich import inspect
from rich.cells import cell_len
from rich.console import Console


def _make_console(width: int = 40) -> Console:
    return Console(
        file=io.StringIO(),
        width=width,
        height=40,
        record=True,
        force_terminal=True,
        legacy_windows=False,
        color_system="truecolor",
        _environ={},
    )


def _render_inspect(
    obj: object,
    *,
    width: int = 40,
    title: str | None = None,
    methods: bool = False,
    docs: bool = False,
    value: bool = False,
) -> list[str]:
    console = _make_console(width=width)
    inspect(
        obj,
        console=console,
        title=title,
        methods=methods,
        docs=docs,
        value=value,
    )
    return console.export_text(styles=False).splitlines()


def _assert_panel_borders(lines: list[str], max_width: int) -> None:
    assert len(lines) >= 3
    assert lines[0].startswith("╭") and lines[0].endswith("╮")
    assert lines[-1].startswith("╰") and lines[-1].endswith("╯")
    for line in lines[1:-1]:
        assert line.startswith("│") and line.endswith("│")
    widths = {cell_len(line) for line in lines}
    assert len(widths) == 1
    assert next(iter(widths)) <= max_width


def _extract_attr_values(body_lines: list[str]) -> dict[str, list[str]]:
    """Group panel body lines into {attr_name: [value_chunk, ...]} entries."""
    grouped: dict[str, list[str]] = {}
    current_key: str | None = None
    for line in body_lines:
        inner = line[1:-1]
        if " = " in inner:
            key_part, value_part = inner.split(" = ", 1)
            current_key = key_part.strip()
            grouped[current_key] = [value_part.strip()]
        else:
            assert current_key is not None
            grouped[current_key].append(inner.strip())
    return grouped


class OrderSubmissionRequestPayload:
    """Request payload type with a long identifier for signature folding tests."""


class OrderSubmissionResponsePayload:
    """Response payload type with a long identifier for signature folding tests."""


def test_inspect_mixed_url_and_chinese_value_folds_without_ellipsis() -> None:
    """Mixed URL + CJK attribute value folds across lines without ellipsizing the middle."""

    class DocsConfig:
        doc_url = "https://docs.example.com/zh-cn/部署指南/快速开始"

    lines = _render_inspect(DocsConfig(), width=40, title="DocsConfig")
    rendered = "\n".join(lines)

    _assert_panel_borders(lines, max_width=40)
    assert "…" not in rendered

    attrs = _extract_attr_values(lines[1:-1])
    assert list(attrs) == ["doc_url"]
    assert len(attrs["doc_url"]) >= 2
    reconstructed = "".join(attrs["doc_url"])
    assert reconstructed == "'https://docs.example.com/zh-cn/部署指南/快速开始'"
    assert "/zh-cn/" in reconstructed
    assert "部署指南/快速开始" in reconstructed


def test_inspect_pure_emoji_value_wraps_all_flags_without_ellipsis() -> None:
    """Pure multi-flag emoji attribute value wraps cleanly with all 12 flags intact."""
    flags = [
        "🇨🇳",
        "🇺🇸",
        "🇯🇵",
        "🇬🇧",
        "🇫🇷",
        "🇩🇪",
        "🇰🇷",
        "🇮🇹",
        "🇪🇸",
        "🇧🇷",
        "🇨🇦",
        "🇦🇺",
    ]
    regions_value = "".join(flags)

    class RegionConfig:
        service_name = "gateway"
        regions = regions_value

    lines = _render_inspect(RegionConfig(), width=40, title="RegionConfig")
    rendered = "\n".join(lines)

    _assert_panel_borders(lines, max_width=40)
    assert "…" not in rendered

    body_lines = lines[1:-1]
    attrs = _extract_attr_values(body_lines)
    assert set(attrs) == {"regions", "service_name"}
    assert len(attrs["regions"]) >= 2
    assert "".join(attrs["regions"]) == f"'{regions_value}'"
    # Every 2-codepoint flag grapheme cluster must remain intact on a single line.
    for flag in flags:
        assert any(flag in line for line in body_lines)


def test_inspect_method_signature_long_type_annotations_fold_without_ellipsis() -> None:
    """Method signatures with long type annotations fold cleanly without ellipsizing."""

    class OrderService:
        def submit(
            self, payload: OrderSubmissionRequestPayload
        ) -> OrderSubmissionResponsePayload:
            return OrderSubmissionResponsePayload()

    lines = _render_inspect(
        OrderService(),
        width=40,
        title="OrderService",
        methods=True,
    )
    rendered = "\n".join(lines)

    _assert_panel_borders(lines, max_width=40)
    assert "…" not in rendered

    attrs = _extract_attr_values(lines[1:-1])
    assert list(attrs) == ["submit"]
    assert len(attrs["submit"]) >= 2
    reconstructed = "".join(attrs["submit"])
    assert "OrderSubmissionRequestPayload" in reconstructed
    assert "OrderSubmissionResponsePayload" in reconstructed


def test_inspect_chinese_attribute_names_right_aligned_with_folded_values() -> None:
    """Chinese attribute names right-align evenly alongside folded values and uniform borders."""

    class 服务配置:
        名称 = "核心网关"
        部署地址 = "https://docs.example.com/zh-cn/部署指南/快速开始"
        区域列表 = "🇨🇳🇺🇸🇯🇵🇬🇧🇫🇷🇩🇪🇰🇷🇮🇹🇪🇸🇧🇷🇨🇦🇦🇺"

    lines = _render_inspect(服务配置(), width=40, title="服务配置")
    rendered = "\n".join(lines)

    _assert_panel_borders(lines, max_width=40)
    assert "…" not in rendered

    body_lines = lines[1:-1]
    equals_columns = {
        cell_len(line[: line.index("=")]) for line in body_lines if " = " in line
    }
    assert len(equals_columns) == 1

    attrs = _extract_attr_values(body_lines)
    assert set(attrs) == {"名称", "部署地址", "区域列表"}
    assert "".join(attrs["名称"]) == "'核心网关'"
    assert (
        "".join(attrs["部署地址"])
        == "'https://docs.example.com/zh-cn/部署指南/快速开始'"
    )
    assert "".join(attrs["区域列表"]) == "'🇨🇳🇺🇸🇯🇵🇬🇧🇫🇷🇩🇪🇰🇷🇮🇹🇪🇸🇧🇷🇨🇦🇦🇺'"
    assert len(attrs["部署地址"]) >= 2
    assert len(attrs["区域列表"]) >= 2


def test_inspect_property_error_message_folds_without_ellipsis() -> None:
    """Exception messages rendered in the value column fold without ellipsizing."""

    class BrokenService:
        @property
        def endpoint(self) -> str:
            raise RuntimeError("https://status.example.com/zh-cn/故障排查/超时详情")

    lines = _render_inspect(BrokenService(), width=40, title="BrokenService")
    rendered = "\n".join(lines)

    _assert_panel_borders(lines, max_width=40)
    assert "…" not in rendered

    attrs = _extract_attr_values(lines[1:-1])
    assert list(attrs) == ["endpoint"]
    reconstructed = "".join(attrs["endpoint"])
    assert "RuntimeError" in reconstructed
    assert "https://status.example.com/zh-cn/故障排查/超时详情" in reconstructed
