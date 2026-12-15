# Python API

`pandora_gemma4_e4b` · On-device Gemma4-E4B-4B language model SDK for Qualcomm NPU.

## Quick start

```python
from pandora_gemma4_e4b import LanguageModel

with LanguageModel.from_pretrained("models") as model:
    result = model.generate(
        [{"role": "user", "content": "Explain in two sentences why on-device NPU inference improves privacy and latency."}],
        do_sample=True,
        temperature=1.0,
        top_p=0.95,
        top_k=64,
    )
    print(result.text, result.finish_reason)
```

## API overview

| Name | Signature | Returns | Purpose |
| --- | --- | --- | --- |
| `LanguageModel.from_pretrained` | `(model_dir, *, runtime=None, max_concurrency=1, async_init=True)` | `LanguageModel` | Load a model folder |
| `capabilities` | property | `dict[str, Any]` | Read-only model capabilities and defaults |
| `max_concurrency` | property | `int` | Configured maximum concurrent requests |
| `inspect_video` | `(path)` | `dict[str, Any]` | Probe local video metadata, ViT bucket, and per-frame tokens |
| `preprocess_video` | `(path, *, video_options=None, include_frames=False)` | `VideoPreprocessResult` | Plan and decode video frames without running ViT or LM |
| `count_tokens` | `(messages, *, thinking=False, return_audio=False, video_options=None, past_key_values=None, max_new_tokens=None, tools=None, tool_choice=None, parallel_tool_calls=True)` | `TokenCount` | Measure prompt tokens (including tool declarations) and context fit |
| `generate` | `(messages, *, max_new_tokens=None, do_sample=None, temperature=None, top_p=None, top_k=None, repetition_penalty=None, presence_penalty=None, frequency_penalty=None, seed=None, thinking=False, return_audio=False, video_options=None, past_key_values=None, tools=None, tool_choice=None, parallel_tool_calls=True, response_format=None)` | `GenerationResult` | Run blocking text generation (supports tool calling and structured output) |
| `generate_stream` | `(messages, *, ...)` | context manager of `GenerationUpdate` | Stream incremental text, thinking, and tool call deltas |
| `close` | `()` | `None` | Release the model; safe to call twice |
| `DynamicCache` | `()` | `DynamicCache` | Cross-turn KV cache (`query`, `reset`, `save`, `load`, `rebuild`, `close`) |

See [Runtime](RUNTIME_API.md) for `Runtime`, `CpuOptions`, and `QnnOptions`.

## Parameters

### `generate` and `generate_stream`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `messages` | `Sequence[Mapping]` | required | non-empty list | Chat messages (`system`, `user`, `assistant`, `tool`) |
| `max_new_tokens` | `int \| None` | `None` | `>= 1` or `None` | Output token cap; `None` runs up to context window |
| `do_sample` | `bool \| None` | `False` | bool | `False` uses greedy decoding; `True` enables sampling |
| `temperature` | `float \| None` | `1.0` | `> 0` | Sampling temperature; requires `do_sample=True` |
| `top_p` | `float \| None` | `1.0` | `(0, 1]` | Nucleus sampling threshold; requires `do_sample=True` |
| `top_k` | `int \| None` | `0` | `>= 0` | Top-k filter (`0` disables); requires `do_sample=True` |
| `repetition_penalty` | `float \| None` | `1.0` | `> 0` | Multiplicative repetition penalty (`1.0` disables) |
| `presence_penalty` | `float \| None` | `0.0` | `[-2.0, 2.0]` | Additive presence penalty |
| `frequency_penalty` | `float \| None` | `0.0` | `[-2.0, 2.0]` | Additive frequency penalty |
| `seed` | `int \| None` | `None` | `>= 0` | Optional RNG seed for reproducible sampling; omitted by default |
| `thinking` | `bool` | `False` | bool | Enable Gemma4 reasoning mode |
| `return_audio` | `bool` | `False` | `False` only | Audio output is unsupported; `True` raises `UnsupportedFeatureError` |
| `video_options` | `Mapping[str, Any] \| None` | `None` | dict or `None` | Default video sampling options (`sampling`, `fps`, `max_frames`, `min_frames`, `start_s`, `end_s`) |
| `past_key_values` | `DynamicCache \| None` | `None` | `DynamicCache` | Reuse KV cache across turns |
| `tools` | `Sequence[Mapping] \| None` | `None` | OpenAI function tool list | Tool declarations rendered into the prompt; activates Gemma 4 native tool calling |
| `tool_choice` | `str \| Mapping \| None` | `"auto"` | `"auto"`, `"none"`, `"required"`, or `{"type": "function", "function": {"name": "..."}}` | Controls whether and which tool the model may call |
| `parallel_tool_calls` | `bool` | `True` | bool | Allow multiple tool calls in a single assistant turn |
| `response_format` | `Mapping[str, Any] \| None` | `None` | `{"type": "text" \| "json_object" \| "json_schema", ...}` | Grammar-constrained output format (`json_schema` takes `{"type": "json_schema", "json_schema": {"name": ..., "schema": {...}}}`) |

SDK defaults when sampling arguments are omitted are uniform greedy decoding (`do_sample=False`, `max_new_tokens=None`). Recommended sampling presets (recorded in `models.json` `recommended_generation`, sourced from `google/gemma-4-E4B-it` `generation_config.json` and `README.md`):
- Non-thinking (`thinking=False`): `do_sample=True, temperature=1.0, top_p=0.95, top_k=64`
- Thinking (`thinking=True`): `thinking=True, do_sample=True, temperature=1.0, top_p=0.95, top_k=64`

Default system prompt is `"You are a helpful assistant."` (`capabilities["default_system_prompt"]`). Pass `{"role": "system", "content": "..."}` as the first message to customize, or `content=""` for an empty system prompt.

Multimodal `messages` schema: for `user` messages, `content` may be either a plain `str` or a non-empty ordered list of content part dicts:
- Text part: `{"type": "text", "text": "..."}`
- Image part: `{"type": "image", "image": "path/to/image.png"}` (accepts `str` or `pathlib.Path`; also accepts `path` key; supports PNG, JPEG, BMP, GIF)
- Tool history: assistant turns may carry `tool_calls` (either flat `[{"id", "name", "arguments"}]` or OpenAI nested `[{"id", "type": "function", "function": {"name", "arguments"}}]`), followed by `{"role": "tool", "tool_call_id": ..., "name": ..., "content": "..."}` messages
- Audio part: `{"type": "audio", "audio": "path/to/clip.wav"}` (accepts `str` or `pathlib.Path`; also accepts `path` key; supports WAV, FLAC, MP3 up to 30.0 s; clips over 30.0 s raise `InputError` and unsupported formats raise `UnsupportedFeatureError`)

Media items are inserted in list order and work identically in `generate()`, `generate_stream()`, and `count_tokens()`.

### Video input and `video_options`

Models with the Vision Encoder loaded declare `"video"` in `model.capabilities["inputs"]` and expose `model.capabilities["video_preprocessing"]` (`mode="frames"`). Pass local video files (`mp4`, `mov`, `mkv`, `avi`, `webm`, up to 2 per user message) as `{"type": "video", "video": path}` content items in `messages`.

- `model.inspect_video(path) -> dict`: fast container probe without pixel decoding (`< 20 ms`), returning `format`, `codec`, `width`, `height`, `fps`, `duration_s`, `frame_count`, `keyframe_count`, `has_audio`, `size_bytes`, `vit_bucket`, and `tokens_per_frame`.
- `model.preprocess_video(path, *, video_options=None, include_frames=False) -> VideoPreprocessResult`: runs container probe, deterministic frame planning, and accelerated FFmpeg decode/resize to the selected ViT bucket without invoking ViT or LM. Returns `visual_units`, `frame_count`, `unique_frame_count`, `estimated_video_tokens`, `timestamps_s`, `timings` (`probe_ms`, `decode_ms`, `scale_ms`, `total_ms`), and optional `frames` (`list[bytes]` of contiguous RGB8 frames when `include_frames=True`).
- `model.count_tokens(messages, *, video_options=None, ...)`: estimates video tokens via container probe and frame planning only (no pixel decoding).
- `generate()` and `generate_stream()` accept optional request-level `video_options: dict | None = None`, and individual video content parts may override it via `{"type": "video", "video": path, "video_options": {...}}`.

| Option | Type | Default | Valid range | Description |
| --- | --- | --- | --- | --- |
| `sampling` | `str` | `"fps"` | `"fps"`, `"uniform"`, `"keyframes"` | Frame sampling strategy (`"codec"` raises `UnsupportedFeatureError`) |
| `fps` | `float` | `1.0` | `0.1` .. `10.0` | Target frame rate when `sampling="fps"` |
| `max_frames` | `int` | `16` | `1` .. `32` | Maximum frames sampled from the video |
| `min_frames` | `int` | `2` | `1` .. `32` (`<= max_frames`) | Minimum frames sampled from the video |
| `start_s` | `float \| None` | `None` | `>= 0.0` | Optional slice start timestamp in seconds |
| `end_s` | `float \| None` | `None` | `> 0.0` (`> start_s`) | Optional slice end timestamp in seconds |

Passing unsupported or cross-mode keys (such as `target_canvases`, `group_size`, `images_per_group`, or `sampling="codec"`) raises `UnsupportedFeatureError` (`category == "unsupported"`). Invalid types or out-of-range values raise `InputError` (`category == "input"`).

When video input is used, `result.statistics` includes `video_preprocess_ms` (native probe + decode + scale + normalize time in milliseconds) alongside `vision_ms`.

## Results and cleanup

### `GenerationResult`

| Field | Type | Meaning |
| --- | --- | --- |
| `text` | `str` | Final assistant reply text |
| `thinking` | `str` | Reasoning text when `thinking=True`, else `""` |
| `audio` | `None` | Always `None` (audio output is not supported) |
| `finish_reason` | `str` | `"stop"`, `"tool_calls"`, `"length"`, or `"cancelled"` |
| `statistics` | `dict[str, Any]` | Token counts and timing metrics |
| `tool_calls` | `list[dict[str, Any]]` | Parsed tool calls in flat format `[{"id": str, "name": str, "arguments": str}]` (empty list if none) |

### `GenerationUpdate`

| Field | Type | Meaning |
| --- | --- | --- |
| `delta` | `str` | New reply text chunk |
| `thinking_delta` | `str` | New reasoning text chunk |
| `audio_delta` | `None` | Always `None` |
| `text` | `str` | Cumulative reply text so far |
| `thinking` | `str` | Cumulative reasoning text so far |
| `finish_reason` | `str \| None` | `None` while streaming; final reason on last update |
| `tool_call_deltas` | `list[dict[str, Any]]` | Incremental tool call chunks `[{"index": int, "id": str, "name": str, "arguments": str}]` |

### `VideoPreprocessResult`

| Field | Type | Meaning |
| --- | --- | --- |
| `mode` | `str` | Video preprocessing mode (`"frames"`) |
| `metadata` | `dict[str, Any]` | Container metadata from video probe |
| `visual_units` | `int` | Number of visual units extracted |
| `frame_count` | `int` | Total planned frame count |
| `unique_frame_count` | `int` | Number of unique decoded frames |
| `estimated_video_tokens` | `int` | Estimated total tokens for the video |
| `tokens_per_frame` | `int` | Soft visual tokens per frame for the selected bucket |
| `vit_bucket` | `str` | Selected ViT aspect-ratio bucket name |
| `frame_width` | `int` | Decoded frame width in pixels |
| `frame_height` | `int` | Decoded frame height in pixels |
| `frame_indices` | `list[int]` | Selected source frame indices |
| `timestamps_s` | `list[float]` | Selected frame timestamps in seconds |
| `effective_start_s` | `float` | Effective clip start time in seconds |
| `effective_end_s` | `float` | Effective clip end time in seconds |
| `options` | `dict[str, Any]` | Effective normalized video sampling options |
| `timings` | `dict[str, float]` | Probe, decode, scale, and total timing breakdown in ms |
| `frames` | `list[bytes] \| None` | Raw RGB24 frame bytes when `include_frames=True`, else `None` |

### `TokenCount`

| Field | Type | Meaning |
| --- | --- | --- |
| `fits` | `bool` | Whether the prompt fits within usable context |
| `input_tokens` | `int` | Total formatted prompt tokens |
| `cached_tokens` | `int` | Tokens matched from `past_key_values` |
| `new_prefill_tokens` | `int` | Tokens requiring prefill |
| `context_capacity` | `int` | Maximum model context length |
| `context_usable_tokens` | `int` | Usable context budget after reserving output tokens |
| `reserved_output_tokens` | `int` | Output tokens reserved for the check |

### `DynamicCache.query()`

| Field | Type | Meaning |
| --- | --- | --- |
| `turns` | `int` | Number of completed turns currently stored in the cache |
| `system_tokens` | `int` | Token count of the rendered system prompt segment |
| `turn_tokens` | `list[int]` | Per-turn token counts from oldest to newest (including chat template tokens); satisfies `system_tokens + sum(turn_tokens) == logical_history_tokens` |
| `logical_history_tokens` | `int` | Total cached history tokens (`system_tokens + sum(turn_tokens)`) |
| `context_capacity` | `int` | Maximum model context length |
| `context_usable_tokens` | `int` | Usable context budget for conversation tokens |
| `remaining_tokens` | `int` | Remaining usable context tokens |
| `valid` | `bool` | Whether the cache is valid for subsequent turns (`cache.reset()` restores a valid empty cache) |

### Errors

| Exception | When |
| --- | --- |
| `InputError` | Invalid arguments, sampling parameter without `do_sample=True`, or context length exceeded |
| `UnsupportedFeatureError` | Unsupported option such as `return_audio=True` |
| `BusyError` | Concurrent use of the same `DynamicCache` or exceeding `max_concurrency` |
| `ClosedError` | Calling a method on a closed model, cache, or stream |
| `ResourceError` | Missing model files or memory allocation failure |
| `AuthorizationError` | LMS license check failed |
| `BackendError` | Underlying NPU / QNN execution error |
| `InternalError` | Unexpected internal error |

All exceptions inherit from `Gemma4Error` and expose `.category`.

### Lifecycle

Use `with` blocks or close objects in order: streams first, then `DynamicCache`, then `LanguageModel`, then any external `Runtime`. Breaking out of a `generate_stream` block cancels generation cleanly and releases the slot. `close()` is safe to call twice.

```python
with LanguageModel.from_pretrained("models") as model:
    with model.generate_stream([{"role": "user", "content": "Count to 5."}]) as stream:
        for update in stream:
            print(update.delta, end="", flush=True)
```

## Advanced

- **Tool calling and structured output**: `model.capabilities` reports `tools: True`, `parallel_tool_calls: True`, `tool_format: "gemma4"`, and `response_format: ["text", "json_object", "json_schema"]`. When `finish_reason == "tool_calls"` with a `DynamicCache`, the KV state is committed so the follow-up `role="tool"` turn reuses cached prefix tokens (`cached_tokens > 0`). See [07_tool_calling.py](../examples/python/07_tool_calling.py).
- **Cross-turn KV cache and context control**: inspect `cache.query()` (`system_tokens`, `turn_tokens`, `remaining_tokens`), save/load snapshots with `cache.save(path)` / `DynamicCache.load(path, model)`, rebuild retained turns with `cache.rebuild(retain_from_turn=..., system=None)` (omitting `system` preserves the existing system prompt; passing a string replaces it), or clear KV immediately with `cache.reset()` and re-seed trimmed history on the next turn.
- **Single-instance concurrency**: open with `max_concurrency > 1` to serve concurrent requests using isolated `DynamicCache` instances.
- **Asynchronous initialization (`async_init`)**: `LanguageModel.from_pretrained(..., async_init=True)` enables asynchronous context initialization in memory by default to speed up multi-shard model startup (single-shard or unsupported platforms automatically fall back to synchronous loading). Pass `async_init=False` to disable it and use synchronous loading. Passing a non-boolean raises `InputError`. The active setting is reported in `model.capabilities["async_init"]`.
- **Hardware settings**: see [Runtime](RUNTIME_API.md) for CPU affinity, QNN performance mode, priority, and NPU device selection.
- **Runnable scripts**: see the [examples](../examples/README.md).
