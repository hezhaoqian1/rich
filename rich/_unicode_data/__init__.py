from __future__ import annotations

import bisect
import os
import sys
from collections.abc import Mapping
from functools import lru_cache
from importlib import import_module
from types import FunctionType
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

    class _Indexable(Protocol):
        def __getitem__(self, key: object) -> object: ...

    class _EnvironInstance(Protocol):
        __dict__: dict[str, object]
        _data: _Indexable
        encodekey: Callable[[str], object]
        decodevalue: Callable[[object], str]

    class _EnvironType(Protocol):
        get: object
        __getitem__: object

    class _EnvVersionReader(Protocol):
        def __call__(self, canonicalize: bool = True) -> str: ...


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
_ENVIRON_CLASS: object = getattr(os, "_Environ", None)
_OBJECT_GETATTRIBUTE: object = object.__getattribute__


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


def _normalized_module_files(*module_names: str) -> frozenset[str]:
    """Return normalized absolute ``__file__`` paths for loaded stdlib modules."""
    files: set[str] = set()
    for name in module_names:
        module = sys.modules.get(name)
        module_file: object = getattr(module, "__file__", None)
        if isinstance(module_file, str) and module_file:
            files.add(os.path.normcase(os.path.abspath(module_file)))
    return frozenset(files)


def _is_unmodified_stdlib_method(
    fn: object,
    *,
    allowed_modules: tuple[str, ...],
    expected_qualname: str,
    allowed_frozen: tuple[str, ...],
    allowed_file_modules: tuple[str, ...],
) -> bool:
    """Return True if ``fn`` is an unmodified stdlib Python function."""
    if not isinstance(fn, FunctionType):
        return False
    if fn.__module__ not in allowed_modules or fn.__qualname__ != expected_qualname:
        return False
    if "__wrapped__" in fn.__dict__ or fn.__closure__ is not None:
        return False
    co_filename = fn.__code__.co_filename
    if co_filename in allowed_frozen:
        return True
    if not co_filename or co_filename.startswith("<"):
        return False
    try:
        return os.path.normcase(
            os.path.abspath(co_filename)
        ) in _normalized_module_files(*allowed_file_modules)
    except Exception:
        return False


def _read_from_env(env: Mapping[str, str], canonicalize: bool) -> str:
    """Read UNICODE_VERSION via ``env.get`` and optionally canonicalize it."""
    value = env.get("UNICODE_VERSION", _LATEST_VERSION)
    if canonicalize:
        resolved = _CANONICAL_VERSIONS_GET(value)
        if resolved is not None:
            return resolved
        return _canonicalize_version(value)
    return value


def _fallback_read_env_version(canonicalize: bool = True) -> str:
    """Read UNICODE_VERSION via ``os.environ.get`` (safe fallback)."""
    return _read_from_env(os.environ, canonicalize)


_read_env_version: _EnvVersionReader = _fallback_read_env_version


def _configure_fast_environ(env: object) -> bool:
    """Bind atomic fast-path dict access for an intact CPython ``os._Environ`` instance."""
    global _read_env_version

    env_cls = _ENVIRON_CLASS
    if not isinstance(env_cls, type) or type(env) is not env_cls:
        _read_env_version = _fallback_read_env_version
        return False

    if getattr(env_cls, "__getattribute__", None) is not _OBJECT_GETATTRIBUTE:
        _read_env_version = _fallback_read_env_version
        return False

    if getattr(env_cls, "__getattr__", None) is not None:
        _read_env_version = _fallback_read_env_version
        return False

    for base in env_cls.__mro__:
        base_dict = base.__dict__
        if (
            "__getattr__" in base_dict
            or (base is not object and "__getattribute__" in base_dict)
            or "_data" in base_dict
            or "encodekey" in base_dict
            or "decodevalue" in base_dict
        ):
            _read_env_version = _fallback_read_env_version
            return False

    env_dict: object = getattr(env, "__dict__", None)
    if type(env_dict) is not dict or "get" in env_dict:
        _read_env_version = _fallback_read_env_version
        return False

    mapping_get: object = getattr(Mapping, "get", None)
    env_get: object = getattr(env_cls, "get", None)
    env_getitem: object = getattr(env_cls, "__getitem__", None)
    if (
        env_get is not mapping_get
        or not _is_unmodified_stdlib_method(
            env_get,
            allowed_modules=("collections.abc", "_collections_abc"),
            expected_qualname="Mapping.get",
            allowed_frozen=("<frozen _collections_abc>", "<frozen collections.abc>"),
            allowed_file_modules=("_collections_abc", "collections.abc"),
        )
        or not _is_unmodified_stdlib_method(
            env_getitem,
            allowed_modules=("os",),
            expected_qualname="_Environ.__getitem__",
            allowed_frozen=("<frozen os>",),
            allowed_file_modules=("os",),
        )
    ):
        _read_env_version = _fallback_read_env_version
        return False

    data: object = env_dict.get("_data")
    if type(data) is not dict or getattr(env, "_data", None) is not data:
        _read_env_version = _fallback_read_env_version
        return False

    encodekey: object = getattr(env, "encodekey", None)
    encodevalue: object = getattr(env, "encodevalue", None)
    decodevalue: object = getattr(env, "decodevalue", None)
    if (
        env_dict.get("encodekey") is not encodekey
        or env_dict.get("decodevalue") is not decodevalue
    ):
        _read_env_version = _fallback_read_env_version
        return False
    if not (callable(encodekey) and callable(encodevalue) and callable(decodevalue)):
        _read_env_version = _fallback_read_env_version
        return False

    try:
        env_key: object = encodekey("UNICODE_VERSION")
        raw_type: type[object] = type(env_key)
        if raw_type not in (str, bytes):
            _read_env_version = _fallback_read_env_version
            return False

        raw_map: dict[object, str] = {}
        for version in VERSIONS:
            encoded: object = encodevalue(version)
            if type(encoded) is not raw_type:
                _read_env_version = _fallback_read_env_version
                return False
            decoded: object = decodevalue(encoded)
            if type(decoded) is not str or decoded != version:
                _read_env_version = _fallback_read_env_version
                return False
            raw_map[encoded] = version

        encoded_latest: object = encodevalue("latest")
        if type(encoded_latest) is not raw_type:
            _read_env_version = _fallback_read_env_version
            return False
        decoded_latest: object = decodevalue(encoded_latest)
        if type(decoded_latest) is not str or decoded_latest != "latest":
            _read_env_version = _fallback_read_env_version
            return False
    except Exception:
        _read_env_version = _fallback_read_env_version
        return False

    orig_env_typed = cast("_EnvironInstance", env)
    env_cls_typed = cast("_EnvironType", env_cls)
    env_dict_typed = cast("dict[str, object]", env_dict)
    env_data = cast("dict[object, object]", data)
    orig_encodekey = cast("Callable[[str], object]", encodekey)
    orig_decode = cast("Callable[[object], str]", decodevalue)

    def _fast_read_env_version(
        canonicalize: bool = True,
        orig_env: object = env,
        orig_env_attrs: _EnvironInstance = orig_env_typed,
        env_cls_obj: type[object] = env_cls,
        env_cls_attrs: _EnvironType = env_cls_typed,
        env_dict_ref: dict[str, object] = env_dict_typed,
        env_data_ref: dict[object, object] = env_data,
        env_key_obj: object = env_key,
        encoded_latest_obj: object = encoded_latest,
        raw_type_obj: type[object] = raw_type,
        orig_encodekey_fn: Callable[[str], object] = orig_encodekey,
        orig_decode_fn: Callable[[object], str] = orig_decode,
        raw_map_ref: dict[object, str] = raw_map,
        orig_get_fn: object = env_get,
        orig_getitem_fn: object = env_getitem,
    ) -> str:
        current_env = os.environ
        if current_env is orig_env and type(current_env) is env_cls_obj:
            try:
                if (
                    env_cls_attrs.get is not orig_get_fn
                    or env_cls_attrs.__getitem__ is not orig_getitem_fn
                    or env_cls_attrs.__getattribute__ is not _OBJECT_GETATTRIBUTE
                    or orig_env_attrs.__dict__ is not env_dict_ref
                    or "get" in env_dict_ref
                ):
                    return _read_from_env(current_env, canonicalize)
            except Exception:
                return _read_from_env(current_env, canonicalize)

            try:
                data = orig_env_attrs._data
                encodekey_fn = orig_env_attrs.encodekey
                if data is env_data_ref and encodekey_fn is orig_encodekey_fn:
                    if env_key_obj not in env_data_ref:
                        return _LATEST_VERSION
                    raw = env_data_ref[env_key_obj]
                    decode_fn = orig_env_attrs.decodevalue
                    if decode_fn is orig_decode_fn and type(raw) is raw_type_obj:
                        if raw == encoded_latest_obj:
                            return _LATEST_VERSION if canonicalize else "latest"
                        try:
                            return raw_map_ref[raw]
                        except KeyError:
                            pass
                    value = decode_fn(raw)
                else:
                    raw = data[encodekey_fn("UNICODE_VERSION")]
                    value = orig_env_attrs.decodevalue(raw)
            except KeyError:
                return _LATEST_VERSION
            if canonicalize:
                resolved = _CANONICAL_VERSIONS_GET(value)
                if resolved is not None:
                    return resolved
                return _canonicalize_version(value)
            return value
        return _read_from_env(current_env, canonicalize)

    _read_env_version = _fast_read_env_version
    return True


_configure_fast_environ(os.environ)


def _get_env_version() -> str:
    """Read UNICODE_VERSION from os.environ quickly, returning canonical or raw str."""
    return _read_env_version(False)


def _resolve_version(unicode_version: str) -> str:
    """Resolve a Unicode version specifier to a canonical version string."""
    if unicode_version == "auto":
        return _read_env_version()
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
    if unicode_version == "auto":
        unicode_version = _read_env_version()
    else:
        resolved = _CANONICAL_VERSIONS_GET(unicode_version)
        unicode_version = (
            resolved if resolved is not None else _canonicalize_version(unicode_version)
        )
    return _load_canonical(unicode_version)
