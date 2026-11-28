from __future__ import annotations

import bisect
import os
from functools import lru_cache
from importlib import import_module
from typing import TYPE_CHECKING, cast

from rich._unicode_data._versions import VERSIONS

if TYPE_CHECKING:
    from functools import _CacheInfo, _CacheParameters
    from typing import Callable, Protocol

    from rich.cells import CellTable

    class _CachedLoad(Protocol):
        def __call__(self, unicode_version: str = "auto") -> CellTable: ...
        def cache_info(self) -> _CacheInfo: ...
        def cache_clear(self) -> None: ...
        def cache_parameters(self) -> _CacheParameters: ...


VERSION_ORDER = sorted(
    [
        tuple(
            map(int, version.split(".")),
        )
        for version in VERSIONS
    ]
)
VERSION_SET = frozenset(VERSIONS)
_LATEST_VERSION = VERSIONS[-1]


def _parse_version(version: str) -> tuple[int, int, int]:
    """Parse a version string into a tuple of 3 integers.

    Args:
        version: A version string.

    Raises:
        ValueError: If the version string is invalid.

    Returns:
        A tuple of 3 integers.
    """
    version_integers: tuple[int, ...]
    try:
        version_integers = tuple(
            map(int, version.split(".")),
        )
    except ValueError:
        raise ValueError(
            f"unicode version string {version!r} is badly formatted"
        ) from None
    while len(version_integers) < 3:
        version_integers = version_integers + (0,)
    triple = cast("tuple[int, int, int]", version_integers[:3])
    return triple


@lru_cache(maxsize=64)
def _load(unicode_version: str) -> CellTable:
    if unicode_version == "latest":
        version = _LATEST_VERSION
    else:
        try:
            version_numbers = _parse_version(unicode_version)
        except ValueError:
            version_numbers = _parse_version(_LATEST_VERSION)
        major, minor, patch = version_numbers
        version = f"{major}.{minor}.{patch}"
        if version not in VERSION_SET:
            insert_position = bisect.bisect_left(VERSION_ORDER, version_numbers)
            version = VERSIONS[max(0, insert_position - 1)]

    version_path_component = version.replace(".", "-")
    module_name = f".unicode{version_path_component}"
    module = import_module(module_name, "rich._unicode_data")
    if TYPE_CHECKING:
        assert isinstance(module.cell_table, CellTable)
    return module.cell_table


def _resolve_version(unicode_version: str) -> str:
    """Resolve a Unicode version specifier to a canonical version string."""
    if unicode_version == "auto":
        unicode_version = os.environ.get("UNICODE_VERSION", _LATEST_VERSION)
    if unicode_version in VERSION_SET:
        return unicode_version
    if unicode_version == "latest":
        return _LATEST_VERSION
    return _load(unicode_version).unicode_version


if TYPE_CHECKING:

    def _with_load_cache(fn: Callable[[str], CellTable]) -> _CachedLoad: ...

else:

    def _with_load_cache(fn):
        setattr(fn, "cache_info", _load.cache_info)
        setattr(fn, "cache_clear", _load.cache_clear)
        setattr(fn, "cache_parameters", _load.cache_parameters)
        return fn


@_with_load_cache
def load(unicode_version: str = "auto") -> CellTable:
    """Load a cell table for the given unicode version.

    Args:
        unicode_version: Unicode version, or `"auto"` to auto-detect.

    """
    if unicode_version == "auto":
        unicode_version = os.environ.get("UNICODE_VERSION", _LATEST_VERSION)
    return _load(unicode_version)
