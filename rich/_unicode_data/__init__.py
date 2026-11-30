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

    class _CachedInternalLoad(Protocol):
        def __call__(self, unicode_version: str) -> CellTable: ...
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
_CANONICAL_VERSIONS: dict[str, str] = {
    **{version: version for version in VERSIONS},
    "latest": _LATEST_VERSION,
}
_CANONICAL_VERSIONS_GET: Callable[[str], str | None] = _CANONICAL_VERSIONS.get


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


def _canonicalize_version(unicode_version: str) -> str:
    """Resolve any non-'auto' version string to a canonical version in VERSIONS."""
    resolved = _CANONICAL_VERSIONS_GET(unicode_version)
    if resolved is not None:
        return resolved
    try:
        version_numbers = _parse_version(unicode_version)
    except ValueError:
        return _LATEST_VERSION
    major, minor, patch = version_numbers
    version = f"{major}.{minor}.{patch}"
    if version in VERSION_SET:
        return version
    insert_position = bisect.bisect_left(VERSION_ORDER, version_numbers)
    return VERSIONS[max(0, insert_position - 1)]


@lru_cache(maxsize=64)
def _load_canonical(version: str) -> CellTable:
    version_path_component = version.replace(".", "-")
    module_name = f".unicode{version_path_component}"
    module = import_module(module_name, "rich._unicode_data")
    if TYPE_CHECKING:
        assert isinstance(module.cell_table, CellTable)
    return module.cell_table


if TYPE_CHECKING:

    def _with_internal_load_cache(
        fn: Callable[[str], CellTable],
    ) -> _CachedInternalLoad: ...

    def _with_load_cache(fn: Callable[[str], CellTable]) -> _CachedLoad: ...

else:

    def _with_internal_load_cache(fn):
        setattr(fn, "cache_info", _load_canonical.cache_info)
        setattr(fn, "cache_clear", _load_canonical.cache_clear)
        setattr(fn, "cache_parameters", _load_canonical.cache_parameters)
        return fn

    _with_load_cache = _with_internal_load_cache


@_with_internal_load_cache
def _load(unicode_version: str) -> CellTable:
    resolved = _CANONICAL_VERSIONS_GET(unicode_version)
    if resolved is None:
        resolved = _canonicalize_version(unicode_version)
    return _load_canonical(resolved)


def _get_env_version() -> str:
    """Read UNICODE_VERSION from os.environ, defaulting to the latest bundled version."""
    return os.environ.get("UNICODE_VERSION", _LATEST_VERSION)


def _resolve_version(unicode_version: str) -> str:
    """Resolve a Unicode version specifier to a canonical version string."""
    if unicode_version == "auto":
        unicode_version = os.environ.get("UNICODE_VERSION", _LATEST_VERSION)
    resolved = _CANONICAL_VERSIONS_GET(unicode_version)
    if resolved is not None:
        return resolved
    return _canonicalize_version(unicode_version)


@_with_load_cache
def load(unicode_version: str = "auto") -> CellTable:
    """Load a cell table for the given unicode version.

    Args:
        unicode_version: Unicode version, or `"auto"` to auto-detect.

    """
    return _load_canonical(_resolve_version(unicode_version))
