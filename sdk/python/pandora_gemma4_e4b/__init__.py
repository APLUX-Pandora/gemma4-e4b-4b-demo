"""Pandora Gemma4-E4B-4B on-device NPU LanguageModel SDK."""

from __future__ import annotations

import ctypes
import json
import os
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ._native import (
    AuthorizationError,
    BackendError,
    BusyError,
    ClosedError,
    Gemma4Error,
    InputError,
    InternalError,
    ResourceError,
    UnsupportedFeatureError,
    get_lib,
    last_error,
    raise_for_status,
    take_string,
)
from ._runtime import CpuOptions, QnnOptions, Runtime, RuntimeNativeError

__version__ = "1.1.0"

__all__ = [
    "__version__",
    "LanguageModel",
    "DynamicCache",
    "GenerationResult",
    "GenerationUpdate",
    "TokenCount",
    "VideoPreprocessResult",
    "Runtime",
    "CpuOptions",
    "QnnOptions",
    "RuntimeNativeError",
    "Gemma4Error",
    "InputError",
    "UnsupportedFeatureError",
    "BusyError",
    "ClosedError",
    "ResourceError",
    "AuthorizationError",
    "BackendError",
    "InternalError",
]


@dataclass(frozen=True)
class GenerationResult:
    text: str
    thinking: str
    audio: None
    finish_reason: str
    statistics: dict[str, Any]
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class GenerationUpdate:
    delta: str
    thinking_delta: str
    audio_delta: None
    text: str
    thinking: str
    finish_reason: Optional[str]
    tool_call_deltas: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class VideoPreprocessResult:
    mode: str
    metadata: dict[str, Any]
    visual_units: int
    frame_count: int
    unique_frame_count: int
    estimated_video_tokens: int
    tokens_per_frame: int
    vit_bucket: str
    frame_width: int
    frame_height: int
    frame_indices: list[int]
    timestamps_s: list[float]
    effective_start_s: float
    effective_end_s: float
    options: dict[str, Any]
    timings: dict[str, float]
    frames: Optional[list[bytes]] = None


@dataclass(frozen=True)
class TokenCount(Mapping[str, Any]):
    fits: bool
    input_tokens: int
    cached_tokens: int
    new_prefill_tokens: int
    context_capacity: int
    context_usable_tokens: int
    reserved_output_tokens: int

    _FIELDS = (
        "fits",
        "input_tokens",
        "cached_tokens",
        "new_prefill_tokens",
        "context_capacity",
        "context_usable_tokens",
        "reserved_output_tokens",
    )

    def __getitem__(self, key: str) -> Any:
        if key in self._FIELDS:
            return getattr(self, key)
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._FIELDS)

    def __len__(self) -> int:
        return len(self._FIELDS)


class DynamicCache:
    """Cross-turn KV cache bound to a LanguageModel instance."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model: Optional[LanguageModel] = None
        self._handle: Optional[ctypes.c_void_p] = None
        self._closed: bool = False
        self._pid: int = os.getpid()

    def _bind(self, model: LanguageModel) -> ctypes.c_void_p:
        with self._lock:
            if self._closed:
                raise ClosedError("DynamicCache is closed")
            if os.getpid() != self._pid:
                raise InputError("DynamicCache cannot be used across fork()")
            if self._model is not None and self._model is not model:
                raise InputError("DynamicCache is bound to a different LanguageModel instance")
            if model._closed or model._handle is None:
                raise ClosedError("LanguageModel is closed")
            if self._handle is None:
                lib = get_lib()
                out = ctypes.c_void_p()
                st = lib.pandora_gemma4_e4b_cache_create(model._handle, ctypes.byref(out))
                raise_for_status(st, last_error(lib))
                self._model = model
                self._handle = out
            return self._handle

    def query(self) -> dict[str, Any]:
        if self._closed:
            raise ClosedError("DynamicCache is closed")
        if self._handle is None:
            return {
                "turns": 0,
                "logical_history_tokens": 0,
                "system_tokens": 0,
                "turn_tokens": [],
                "context_capacity": 0,
                "context_usable_tokens": 0,
                "remaining_tokens": 0,
                "valid": True,
            }
        lib = get_lib()
        out = ctypes.c_void_p()
        st = lib.pandora_gemma4_e4b_cache_query_json(self._handle, ctypes.byref(out))
        raise_for_status(st, last_error(lib))
        raw = take_string(lib, out)
        return json.loads(raw or "{}")

    def reset(self) -> None:
        if self._closed:
            raise ClosedError("DynamicCache is closed")
        if self._handle is None:
            return
        lib = get_lib()
        st = lib.pandora_gemma4_e4b_cache_reset(self._handle)
        raise_for_status(st, last_error(lib))

    def save(self, path: str | Path) -> dict[str, Any]:
        if self._closed:
            raise ClosedError("DynamicCache is closed")
        if self._handle is None:
            raise InputError("cannot save an empty unbound DynamicCache")
        out_path = Path(path)
        t0 = time.monotonic()
        lib = get_lib()
        st = lib.pandora_gemma4_e4b_cache_save(self._handle, os.fspath(out_path).encode("utf-8"))
        raise_for_status(st, last_error(lib))
        save_ms = round((time.monotonic() - t0) * 1000.0, 2)
        total_bytes = 0
        if out_path.is_dir():
            for entry in out_path.rglob("*"):
                if entry.is_file():
                    total_bytes += entry.stat().st_size
        elif out_path.is_file():
            total_bytes = out_path.stat().st_size
        return {"path": os.fspath(out_path), "save_ms": save_ms, "total_bytes": total_bytes}

    @classmethod
    def load(cls, path: str | Path, model: LanguageModel) -> DynamicCache:
        if not isinstance(model, LanguageModel):
            raise InputError("model must be a LanguageModel instance")
        if model._closed or model._handle is None:
            raise ClosedError("LanguageModel is closed")
        lib = get_lib()
        out = ctypes.c_void_p()
        st = lib.pandora_gemma4_e4b_cache_load(
            model._handle, os.fspath(path).encode("utf-8"), ctypes.byref(out)
        )
        raise_for_status(st, last_error(lib))
        cache = cls()
        cache._model = model
        cache._handle = out
        return cache

    def rebuild(
        self,
        *,
        system: Optional[str] = None,
        retain_from_turn: int = 0,
    ) -> DynamicCache:
        if self._closed:
            raise ClosedError("DynamicCache is closed")
        if self._handle is None:
            raise InputError("cannot rebuild an empty unbound DynamicCache")
        if isinstance(retain_from_turn, bool) or not isinstance(retain_from_turn, int):
            raise InputError("retain_from_turn must be an integer >= 0")
        payload_dict: dict[str, Any] = {"retain_from_turn": retain_from_turn}
        if system is not None:
            payload_dict["system"] = system
        payload = json.dumps(payload_dict).encode("utf-8")
        lib = get_lib()
        st = lib.pandora_gemma4_e4b_cache_rebuild_json(self._handle, payload)
        raise_for_status(st, last_error(lib))
        return self

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            handle = self._handle
            self._handle = None
            self._model = None
        if handle is not None:
            lib = get_lib()
            lib.pandora_gemma4_e4b_cache_close(handle)

    def __enter__(self) -> DynamicCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class _GenerationStream:
    """Context-managed streaming iterator returned by LanguageModel.generate_stream."""

    def __init__(
        self,
        handle: ctypes.c_void_p,
        model: Optional[LanguageModel] = None,
        cache: Optional[DynamicCache] = None,
    ) -> None:
        self._handle: Optional[ctypes.c_void_p] = handle
        self._model_ref: Optional[LanguageModel] = model
        self._cache_ref: Optional[DynamicCache] = cache
        self._closed: bool = False
        self._result: Optional[GenerationResult] = None

    @property
    def result(self) -> Optional[GenerationResult]:
        return self._result

    def __iter__(self) -> Iterator[GenerationUpdate]:
        if self._closed or self._handle is None:
            raise ClosedError("stream is closed")
        lib = get_lib()
        while True:
            out = ctypes.c_void_p()
            st = lib.pandora_gemma4_e4b_stream_next_json(self._handle, ctypes.byref(out))
            raise_for_status(st, last_error(lib))
            raw = take_string(lib, out)
            if raw is None:
                break
            evt = json.loads(raw)
            if evt.get("final"):
                res_d = evt["result"]
                self._result = GenerationResult(
                    text=res_d.get("text", ""),
                    thinking=res_d.get("thinking", ""),
                    audio=None,
                    finish_reason=res_d.get("finish_reason", "stop"),
                    statistics=dict(res_d.get("statistics", {})),
                    tool_calls=list(res_d.get("tool_calls", [])),
                )
                yield GenerationUpdate(
                    delta="",
                    thinking_delta="",
                    audio_delta=None,
                    text=self._result.text,
                    thinking=self._result.thinking,
                    finish_reason=self._result.finish_reason,
                    tool_call_deltas=[],
                )
            else:
                yield GenerationUpdate(
                    delta=evt.get("delta", ""),
                    thinking_delta=evt.get("thinking_delta", ""),
                    audio_delta=None,
                    text=evt.get("text", ""),
                    thinking=evt.get("thinking", ""),
                    finish_reason=None,
                    tool_call_deltas=list(evt.get("tool_call_deltas", [])),
                )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        handle = self._handle
        self._handle = None
        try:
            if handle is not None:
                lib = get_lib()
                lib.pandora_gemma4_e4b_stream_close(handle)
        finally:
            self._cache_ref = None
            self._model_ref = None

    def __enter__(self) -> _GenerationStream:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _extract_runtime_handle(runtime: Optional[Runtime]) -> ctypes.c_void_p:
    if runtime is None:
        return ctypes.c_void_p(0)
    if not isinstance(runtime, Runtime):
        raise InputError("runtime must be a Runtime instance or None")
    raw = getattr(runtime, "_handle", None)
    if raw is None:
        raise ClosedError("Runtime is closed")
    if isinstance(raw, ctypes.c_void_p):
        return raw
    return ctypes.c_void_p(int(raw))


def _to_plain_json(value: Any, field_name: str) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise InputError(f"{field_name} keys must be strings")
            out[k] = _to_plain_json(v, f"{field_name}.{k}")
        return out
    if isinstance(value, (list, tuple)):
        return [_to_plain_json(item, f"{field_name}[]") for item in value]
    raise InputError(f"{field_name} contains unsupported type: {type(value).__name__}")


def _build_request_payload(
    messages: Sequence[Mapping[str, Any]],
    *,
    max_new_tokens: Optional[int] = None,
    do_sample: Optional[bool] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    repetition_penalty: Optional[float] = None,
    presence_penalty: Optional[float] = None,
    frequency_penalty: Optional[float] = None,
    seed: Optional[int] = None,
    thinking: bool = False,
    return_audio: bool = False,
    video_options: Optional[Mapping[str, Any]] = None,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
    tool_choice: Optional[str | Mapping[str, Any]] = None,
    parallel_tool_calls: bool = True,
    response_format: Optional[Mapping[str, Any]] = None,
) -> bytes:
    if not isinstance(messages, (list, tuple)):
        raise InputError("messages must be a non-empty list of message dicts")
    norm_msgs: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, Mapping):
            raise InputError("each message must be a mapping")
        md = dict(m)
        if "tool_calls" in md and md["tool_calls"] is not None:
            if not isinstance(md["tool_calls"], (list, tuple)):
                raise InputError("message.tool_calls must be a list or tuple")
            md["tool_calls"] = _to_plain_json(md["tool_calls"], "message.tool_calls")
        content = md.get("content")
        if isinstance(content, (list, tuple)):
            norm_parts = []
            for part in content:
                if isinstance(part, Mapping):
                    pd = dict(part)
                    for k in ("image", "audio", "video", "path"):
                        if k in pd and isinstance(pd[k], os.PathLike):
                            pd[k] = os.fspath(pd[k])
                    norm_parts.append(pd)
                else:
                    norm_parts.append(part)
            md["content"] = norm_parts
        norm_msgs.append(md)
    payload: dict[str, Any] = {
        "messages": norm_msgs,
        "thinking": thinking,
        "return_audio": return_audio,
    }
    if max_new_tokens is not None:
        payload["max_new_tokens"] = max_new_tokens
    if do_sample is not None:
        payload["do_sample"] = do_sample
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k
    if repetition_penalty is not None:
        payload["repetition_penalty"] = repetition_penalty
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if frequency_penalty is not None:
        payload["frequency_penalty"] = frequency_penalty
    if seed is not None:
        payload["seed"] = seed
    if video_options is not None:
        if not isinstance(video_options, Mapping):
            raise InputError("video_options must be a mapping or None")
        payload["video_options"] = dict(video_options)
    if tools is not None:
        if not isinstance(tools, (list, tuple)):
            raise InputError("tools must be a list of tool definitions or None")
        payload["tools"] = _to_plain_json(tools, "tools")
    if tool_choice is not None:
        if isinstance(tool_choice, str):
            payload["tool_choice"] = tool_choice
        elif isinstance(tool_choice, Mapping):
            payload["tool_choice"] = _to_plain_json(tool_choice, "tool_choice")
        else:
            raise InputError("tool_choice must be a string, mapping, or None")
    if not isinstance(parallel_tool_calls, bool):
        raise InputError("parallel_tool_calls must be a boolean")
    payload["parallel_tool_calls"] = parallel_tool_calls
    if response_format is not None:
        if not isinstance(response_format, Mapping):
            raise InputError("response_format must be a mapping or None")
        payload["response_format"] = _to_plain_json(response_format, "response_format")
    try:
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise InputError(f"invalid request parameter: {exc}") from exc


class LanguageModel:
    """Gemma4-E4B-4B on-device NPU language model."""

    def __init__(
        self,
        handle: ctypes.c_void_p,
        runtime_ref: Optional[Runtime],
        max_concurrency: int,
    ) -> None:
        self._handle: Optional[ctypes.c_void_p] = handle
        self._runtime_ref: Optional[Runtime] = runtime_ref
        self._max_concurrency: int = max_concurrency
        self._closed: bool = False
        self._pid: int = os.getpid()

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        runtime: Optional[Runtime] = None,
        max_concurrency: int = 1,
        async_init: bool = False,
    ) -> LanguageModel:
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency <= 0:
            raise InputError("max_concurrency must be a positive integer")
        if not isinstance(async_init, bool):
            raise InputError("async_init must be a boolean")
        if not model_dir:
            raise InputError("model_dir must not be empty")
        rt_handle = _extract_runtime_handle(runtime)
        lib = get_lib()
        out = ctypes.c_void_p()
        opts = json.dumps(
            {"max_concurrency": max_concurrency, "async_init": async_init}
        ).encode("utf-8")
        st = lib.pandora_gemma4_e4b_model_open_json(
            os.fspath(model_dir).encode("utf-8"),
            rt_handle,
            opts,
            ctypes.byref(out),
        )
        raise_for_status(st, last_error(lib))
        return cls(out, runtime, max_concurrency)

    def _require_open(self) -> ctypes.c_void_p:
        if self._closed or self._handle is None:
            raise ClosedError("LanguageModel is closed")
        if os.getpid() != self._pid:
            raise InputError("LanguageModel cannot be used across fork()")
        return self._handle

    @property
    def max_concurrency(self) -> int:
        return self._max_concurrency

    @property
    def capabilities(self) -> dict[str, Any]:
        handle = self._require_open()
        lib = get_lib()
        out = ctypes.c_void_p()
        st = lib.pandora_gemma4_e4b_model_capabilities_json(handle, ctypes.byref(out))
        raise_for_status(st, last_error(lib))
        return json.loads(take_string(lib, out) or "{}")

    def inspect_video(self, path: str | Path) -> dict[str, Any]:
        """Probe video container metadata without pixel decoding (<20 ms)."""
        handle = self._require_open()
        if not path:
            raise InputError("video path must not be empty")
        lib = get_lib()
        out = ctypes.c_void_p()
        st = lib.pandora_gemma4_e4b_inspect_video_json(
            handle, os.fspath(path).encode("utf-8"), ctypes.byref(out)
        )
        raise_for_status(st, last_error(lib))
        return json.loads(take_string(lib, out) or "{}")

    def preprocess_video(
        self,
        path: str | Path,
        *,
        video_options: Optional[Mapping[str, Any]] = None,
        include_frames: bool = False,
    ) -> VideoPreprocessResult:
        """Run video probe, frame planning, and accelerated decode without ViT/LM."""
        handle = self._require_open()
        if not path:
            raise InputError("video path must not be empty")
        if not isinstance(include_frames, bool):
            raise InputError("include_frames must be a boolean")
        req: dict[str, Any] = {
            "path": os.fspath(path),
            "include_frames": include_frames,
        }
        if video_options is not None:
            if not isinstance(video_options, Mapping):
                raise InputError("video_options must be a mapping or None")
            req["video_options"] = dict(video_options)
        lib = get_lib()
        out_json = ctypes.c_void_p()
        out_frames = ctypes.c_void_p()
        out_bytes = ctypes.c_size_t(0)
        st = lib.pandora_gemma4_e4b_preprocess_video_json(
            handle,
            json.dumps(req, ensure_ascii=False).encode("utf-8"),
            ctypes.byref(out_json),
            ctypes.byref(out_frames) if include_frames else None,
            ctypes.byref(out_bytes) if include_frames else None,
        )
        try:
            raise_for_status(st, last_error(lib))
            data = json.loads(take_string(lib, out_json) or "{}")
            frames_list: Optional[list[bytes]] = None
            if include_frames:
                frame_count = int(data.get("frame_count", 0))
                fw = int(data.get("frame_width", 0))
                fh = int(data.get("frame_height", 0))
                fsize = fw * fh * 3
                total_b = int(out_bytes.value)
                if out_frames.value and total_b > 0 and fsize > 0:
                    raw = ctypes.string_at(out_frames.value, total_b)
                    frames_list = [
                        raw[i * fsize : (i + 1) * fsize]
                        for i in range(frame_count)
                    ]
                else:
                    frames_list = []
        finally:
            if out_frames.value:
                lib.pandora_gemma4_e4b_free_bytes(out_frames)
        return VideoPreprocessResult(
            mode=str(data.get("mode", "frames")),
            metadata=dict(data.get("metadata", {})),
            visual_units=int(data.get("visual_units", 0)),
            frame_count=int(data.get("frame_count", 0)),
            unique_frame_count=int(data.get("unique_frame_count", 0)),
            estimated_video_tokens=int(data.get("estimated_video_tokens", 0)),
            tokens_per_frame=int(data.get("tokens_per_frame", 0)),
            vit_bucket=str(data.get("vit_bucket", "")),
            frame_width=int(data.get("frame_width", 0)),
            frame_height=int(data.get("frame_height", 0)),
            frame_indices=list(data.get("frame_indices", [])),
            timestamps_s=list(data.get("timestamps_s", [])),
            effective_start_s=float(data.get("effective_start_s", 0.0)),
            effective_end_s=float(data.get("effective_end_s", 0.0)),
            options=dict(data.get("options", {})),
            timings=dict(data.get("timings", {})),
            frames=frames_list,
        )

    def count_tokens(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        thinking: bool = False,
        return_audio: bool = False,
        video_options: Optional[Mapping[str, Any]] = None,
        past_key_values: Optional[DynamicCache] = None,
        max_new_tokens: Optional[int] = None,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        tool_choice: Optional[str | Mapping[str, Any]] = None,
        parallel_tool_calls: bool = True,
    ) -> TokenCount:
        handle = self._require_open()
        cache_handle = ctypes.c_void_p(0)
        if past_key_values is not None:
            if not isinstance(past_key_values, DynamicCache):
                raise InputError("past_key_values must be a DynamicCache or None")
            cache_handle = past_key_values._bind(self)
        payload = _build_request_payload(
            messages,
            max_new_tokens=max_new_tokens,
            thinking=thinking,
            return_audio=return_audio,
            video_options=video_options,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
        )
        lib = get_lib()
        out = ctypes.c_void_p()
        st = lib.pandora_gemma4_e4b_model_count_tokens_json(
            handle, payload, cache_handle, ctypes.byref(out)
        )
        raise_for_status(st, last_error(lib))
        data = json.loads(take_string(lib, out) or "{}")
        return TokenCount(
            fits=bool(data["fits"]),
            input_tokens=int(data["input_tokens"]),
            cached_tokens=int(data["cached_tokens"]),
            new_prefill_tokens=int(data["new_prefill_tokens"]),
            context_capacity=int(data["context_capacity"]),
            context_usable_tokens=int(data["context_usable_tokens"]),
            reserved_output_tokens=int(data["reserved_output_tokens"]),
        )

    def generate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_new_tokens: Optional[int] = None,
        do_sample: Optional[bool] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        seed: Optional[int] = None,
        thinking: bool = False,
        return_audio: bool = False,
        video_options: Optional[Mapping[str, Any]] = None,
        past_key_values: Optional[DynamicCache] = None,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        tool_choice: Optional[str | Mapping[str, Any]] = None,
        parallel_tool_calls: bool = True,
        response_format: Optional[Mapping[str, Any]] = None,
    ) -> GenerationResult:
        handle = self._require_open()
        cache_handle = ctypes.c_void_p(0)
        if past_key_values is not None:
            if not isinstance(past_key_values, DynamicCache):
                raise InputError("past_key_values must be a DynamicCache or None")
            cache_handle = past_key_values._bind(self)
        payload = _build_request_payload(
            messages,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            seed=seed,
            thinking=thinking,
            return_audio=return_audio,
            video_options=video_options,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            response_format=response_format,
        )
        lib = get_lib()
        out = ctypes.c_void_p()
        st = lib.pandora_gemma4_e4b_generate_json(
            handle, payload, cache_handle, ctypes.byref(out)
        )
        raise_for_status(st, last_error(lib))
        data = json.loads(take_string(lib, out) or "{}")
        return GenerationResult(
            text=data.get("text", ""),
            thinking=data.get("thinking", ""),
            audio=None,
            finish_reason=data.get("finish_reason", "stop"),
            statistics=dict(data.get("statistics", {})),
            tool_calls=list(data.get("tool_calls", [])),
        )

    def generate_stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_new_tokens: Optional[int] = None,
        do_sample: Optional[bool] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        seed: Optional[int] = None,
        thinking: bool = False,
        return_audio: bool = False,
        video_options: Optional[Mapping[str, Any]] = None,
        past_key_values: Optional[DynamicCache] = None,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        tool_choice: Optional[str | Mapping[str, Any]] = None,
        parallel_tool_calls: bool = True,
        response_format: Optional[Mapping[str, Any]] = None,
    ) -> _GenerationStream:
        handle = self._require_open()
        cache_handle = ctypes.c_void_p(0)
        if past_key_values is not None:
            if not isinstance(past_key_values, DynamicCache):
                raise InputError("past_key_values must be a DynamicCache or None")
            cache_handle = past_key_values._bind(self)
        payload = _build_request_payload(
            messages,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            seed=seed,
            thinking=thinking,
            return_audio=return_audio,
            video_options=video_options,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            response_format=response_format,
        )
        lib = get_lib()
        out = ctypes.c_void_p()
        st = lib.pandora_gemma4_e4b_stream_start_json(
            handle, payload, cache_handle, ctypes.byref(out)
        )
        raise_for_status(st, last_error(lib))
        return _GenerationStream(out, model=self, cache=past_key_values)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        handle = self._handle
        self._handle = None
        if handle is not None:
            lib = get_lib()
            lib.pandora_gemma4_e4b_model_close(handle)
        self._runtime_ref = None

    def __enter__(self) -> LanguageModel:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
