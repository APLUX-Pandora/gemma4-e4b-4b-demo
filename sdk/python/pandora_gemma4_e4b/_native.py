"""Internal ctypes binding for libpandora_gemma4_e4b.so."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

STATUS_OK = 0
STATUS_INVALID_ARGUMENT = 1
STATUS_UNSUPPORTED = 2
STATUS_BUSY = 3
STATUS_CLOSED = 4
STATUS_RESOURCE = 5
STATUS_AUTHORIZATION = 6
STATUS_BACKEND = 7
STATUS_INTERNAL = 8
STATUS_CONTEXT_LENGTH_EXCEEDED = 9


class Gemma4Error(Exception):
    """Base exception for Gemma4-E4B-4B SDK errors."""

    category: str = "internal"
    code: Optional[str] = None

    def __init__(self, message: str, *, code: Optional[str] = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code


class InputError(Gemma4Error):
    category = "input"


class UnsupportedFeatureError(Gemma4Error):
    category = "unsupported"


class BusyError(Gemma4Error):
    category = "busy"


class ClosedError(Gemma4Error):
    category = "closed"


class ResourceError(Gemma4Error):
    category = "resource"


class AuthorizationError(Gemma4Error):
    category = "authorization"


class BackendError(Gemma4Error):
    category = "backend"


class InternalError(Gemma4Error):
    category = "internal"


_STATUS_TO_EXC = {
    STATUS_INVALID_ARGUMENT: InputError,
    STATUS_UNSUPPORTED: UnsupportedFeatureError,
    STATUS_BUSY: BusyError,
    STATUS_CLOSED: ClosedError,
    STATUS_RESOURCE: ResourceError,
    STATUS_AUTHORIZATION: AuthorizationError,
    STATUS_BACKEND: BackendError,
    STATUS_INTERNAL: InternalError,
}


def raise_for_status(status: int, message: str) -> None:
    if status == STATUS_OK:
        return
    if status == STATUS_CONTEXT_LENGTH_EXCEEDED:
        raise InputError(message or "context length exceeded", code="context_length_exceeded")
    exc_cls = _STATUS_TO_EXC.get(status, InternalError)
    raise exc_cls(message or f"native error (status={status})")


def _find_library() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [
        here / "_lib" / "libpandora_gemma4_e4b.so.1",
        here.parent.parent / "lib" / "libpandora_gemma4_e4b.so.1",
        here.parent.parent / "lib" / "libpandora_gemma4_e4b.so",
        here / "libpandora_gemma4_e4b.so.1",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise ResourceError(
        "could not locate libpandora_gemma4_e4b.so.1; searched: "
        + ", ".join(str(p) for p in candidates)
    )


def _preload_runtime() -> None:
    """Ensure pandora_runtime's libpandora_runtime.so.5 is loaded in process scope."""
    import pandora_runtime  # noqa: F401

    pkg_dir = Path(pandora_runtime.__file__).resolve().parent
    for candidate in sorted(pkg_dir.rglob("libpandora_runtime.so*")):
        if candidate.is_file():
            ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
            return


_LIB: Optional[ctypes.CDLL] = None


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    _preload_runtime()
    lib_path = _find_library()
    lib = ctypes.CDLL(str(lib_path))

    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_int32 = ctypes.c_int32

    lib.pandora_gemma4_e4b_version.argtypes = []
    lib.pandora_gemma4_e4b_version.restype = c_char_p

    lib.pandora_gemma4_e4b_last_error.argtypes = []
    lib.pandora_gemma4_e4b_last_error.restype = c_char_p

    lib.pandora_gemma4_e4b_free_string.argtypes = [c_void_p]
    lib.pandora_gemma4_e4b_free_string.restype = None

    lib.pandora_gemma4_e4b_free_bytes.argtypes = [c_void_p]
    lib.pandora_gemma4_e4b_free_bytes.restype = None

    lib.pandora_gemma4_e4b_inspect_video_json.argtypes = [
        c_void_p,
        c_char_p,
        ctypes.POINTER(c_void_p),
    ]
    lib.pandora_gemma4_e4b_inspect_video_json.restype = c_int32

    lib.pandora_gemma4_e4b_preprocess_video_json.argtypes = [
        c_void_p,
        c_char_p,
        ctypes.POINTER(c_void_p),
        ctypes.POINTER(c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.pandora_gemma4_e4b_preprocess_video_json.restype = c_int32

    lib.pandora_gemma4_e4b_model_open.argtypes = [
        c_char_p,
        c_void_p,
        c_int32,
        ctypes.POINTER(c_void_p),
    ]
    lib.pandora_gemma4_e4b_model_open.restype = c_int32

    lib.pandora_gemma4_e4b_model_open_json.argtypes = [
        c_char_p,
        c_void_p,
        c_char_p,
        ctypes.POINTER(c_void_p),
    ]
    lib.pandora_gemma4_e4b_model_open_json.restype = c_int32

    lib.pandora_gemma4_e4b_model_close.argtypes = [c_void_p]
    lib.pandora_gemma4_e4b_model_close.restype = c_int32

    lib.pandora_gemma4_e4b_model_capabilities_json.argtypes = [
        c_void_p,
        ctypes.POINTER(c_void_p),
    ]
    lib.pandora_gemma4_e4b_model_capabilities_json.restype = c_int32

    lib.pandora_gemma4_e4b_model_count_tokens_json.argtypes = [
        c_void_p,
        c_char_p,
        c_void_p,
        ctypes.POINTER(c_void_p),
    ]
    lib.pandora_gemma4_e4b_model_count_tokens_json.restype = c_int32

    lib.pandora_gemma4_e4b_cache_create.argtypes = [c_void_p, ctypes.POINTER(c_void_p)]
    lib.pandora_gemma4_e4b_cache_create.restype = c_int32

    lib.pandora_gemma4_e4b_cache_close.argtypes = [c_void_p]
    lib.pandora_gemma4_e4b_cache_close.restype = c_int32

    lib.pandora_gemma4_e4b_cache_query_json.argtypes = [c_void_p, ctypes.POINTER(c_void_p)]
    lib.pandora_gemma4_e4b_cache_query_json.restype = c_int32

    lib.pandora_gemma4_e4b_cache_reset.argtypes = [c_void_p]
    lib.pandora_gemma4_e4b_cache_reset.restype = c_int32

    lib.pandora_gemma4_e4b_cache_save.argtypes = [c_void_p, c_char_p]
    lib.pandora_gemma4_e4b_cache_save.restype = c_int32

    lib.pandora_gemma4_e4b_cache_load.argtypes = [c_void_p, c_char_p, ctypes.POINTER(c_void_p)]
    lib.pandora_gemma4_e4b_cache_load.restype = c_int32

    lib.pandora_gemma4_e4b_cache_rebuild_json.argtypes = [c_void_p, c_char_p]
    lib.pandora_gemma4_e4b_cache_rebuild_json.restype = c_int32

    lib.pandora_gemma4_e4b_generate_json.argtypes = [
        c_void_p,
        c_char_p,
        c_void_p,
        ctypes.POINTER(c_void_p),
    ]
    lib.pandora_gemma4_e4b_generate_json.restype = c_int32

    lib.pandora_gemma4_e4b_stream_start_json.argtypes = [
        c_void_p,
        c_char_p,
        c_void_p,
        ctypes.POINTER(c_void_p),
    ]
    lib.pandora_gemma4_e4b_stream_start_json.restype = c_int32

    lib.pandora_gemma4_e4b_stream_next_json.argtypes = [c_void_p, ctypes.POINTER(c_void_p)]
    lib.pandora_gemma4_e4b_stream_next_json.restype = c_int32

    lib.pandora_gemma4_e4b_stream_cancel.argtypes = [c_void_p]
    lib.pandora_gemma4_e4b_stream_cancel.restype = c_int32

    lib.pandora_gemma4_e4b_stream_close.argtypes = [c_void_p]
    lib.pandora_gemma4_e4b_stream_close.restype = c_int32

    _LIB = lib
    return lib


def last_error(lib: ctypes.CDLL) -> str:
    raw = lib.pandora_gemma4_e4b_last_error()
    return raw.decode("utf-8", errors="replace") if raw else ""


def take_string(lib: ctypes.CDLL, ptr: ctypes.c_void_p) -> Optional[str]:
    if not ptr.value:
        return None
    try:
        raw = ctypes.cast(ptr, ctypes.c_char_p).value
        return raw.decode("utf-8") if raw is not None else ""
    finally:
        lib.pandora_gemma4_e4b_free_string(ptr)
