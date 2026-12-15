# C ABI

`sdk/include/pandora_gemma4_e4b.h` · `sdk/lib/libpandora_gemma4_e4b.so` · On-device Gemma4-E4B-4B language model C API for Qualcomm NPU.

## Build and link

From the Demo root, compile against the shipped header and library; the library carries its QNN runtime:

```bash
runtime_dir=$(python -c "import pathlib,pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).parent)")
cc -std=c99 -I sdk/include your_app.c -L sdk/lib -L"$runtime_dir" -Wl,--no-as-needed -l:libpandora_runtime.so.5 -Wl,--as-needed -Wl,-rpath,"$runtime_dir" -lpandora_gemma4_e4b -Wl,-rpath,'$ORIGIN/sdk/lib' -o your_app
```

## Lifecycle

```text
pandora_gemma4_e4b_model_open
  -> [optional] pandora_gemma4_e4b_cache_create / cache_load
  -> pandora_gemma4_e4b_generate_json
     OR (stream_start_json -> stream_next_json ... -> stream_close)
  -> pandora_gemma4_e4b_free_string (for every returned JSON string)
  -> pandora_gemma4_e4b_cache_close
  -> pandora_gemma4_e4b_model_close
```

Failed generation calls leave the model handle usable for subsequent requests. Close all streams and caches before closing the model.

## Functions

| Function | Purpose | Returns |
| --- | --- | --- |
| `pandora_gemma4_e4b_version` | Return library version string | `const char*` |
| `pandora_gemma4_e4b_last_error` | Return thread-local last error message | `const char*` |
| `pandora_gemma4_e4b_free_string` | Free a JSON string allocated by the library | `void` |
| `pandora_gemma4_e4b_model_open` | Open a model directory with optional Runtime and concurrency limit | status code |
| `pandora_gemma4_e4b_model_open_json` | Open a model directory with JSON options (`max_concurrency`, default `1`; `async_init`, default `true`) | status code |
| `pandora_gemma4_e4b_model_close` | Close and release a model handle | status code |
| `pandora_gemma4_e4b_model_capabilities_json` | Query model capabilities as JSON | status code |
| `pandora_gemma4_e4b_model_count_tokens_json` | Count prompt tokens and check context fit | status code |
| `pandora_gemma4_e4b_cache_create` | Create an empty KV cache bound to a model | status code |
| `pandora_gemma4_e4b_cache_close` | Release a KV cache handle | status code |
| `pandora_gemma4_e4b_cache_query_json` | Inspect cache token counts and remaining budget | status code |
| `pandora_gemma4_e4b_cache_reset` | Clear KV cache state immediately | status code |
| `pandora_gemma4_e4b_cache_save` | Persist cache snapshot to disk | status code |
| `pandora_gemma4_e4b_cache_load` | Load a saved cache snapshot from disk | status code |
| `pandora_gemma4_e4b_cache_rebuild_json` | Rebuild cache with updated system prompt or retained turns | status code |
| `pandora_gemma4_e4b_generate_json` | Run blocking text generation from JSON request | status code |
| `pandora_gemma4_e4b_stream_start_json` | Start streaming generation from JSON request | status code |
| `pandora_gemma4_e4b_stream_next_json` | Fetch next streaming update JSON | status code |
| `pandora_gemma4_e4b_stream_cancel` | Cancel an active stream | status code |
| `pandora_gemma4_e4b_stream_close` | Close and release a stream handle | status code |

### Video inspection and preprocessing

- `pandora_gemma4_e4b_inspect_video_json(model, path, &out_json)`: fast container metadata probe without pixel decoding. Caller frees `out_json` with `pandora_gemma4_e4b_free_string`.
- `pandora_gemma4_e4b_preprocess_video_json(model, request_json, &out_json, &out_frames_rgb, &out_frames_bytes)`: runs probe, frame planning, and accelerated decode/resize without ViT or LM. `request_json` accepts `{"path": "...", "video_options": {...}, "include_frames": false}`. When `include_frames` is `true`, frees `*out_frames_rgb` with `pandora_gemma4_e4b_free_bytes`.
- `pandora_gemma4_e4b_free_bytes(buf)`: frees byte buffers returned by `pandora_gemma4_e4b_preprocess_video_json`.
- `pandora_gemma4_e4b_model_count_tokens_json`, `pandora_gemma4_e4b_generate_json`, and `pandora_gemma4_e4b_stream_start_json` accept `"type": "video"` content items (`{"type": "video", "video": "<path>", "video_options": {...}}`) and top-level `"video_options"` (`sampling`, `fps`, `max_frames`, `min_frames`, `start_s`, `end_s`). Cross-mode keys return `PANDORA_GEMMA4_E4B_ERR_UNSUPPORTED`; invalid types or ranges return `PANDORA_GEMMA4_E4B_ERR_INVALID_ARGUMENT`. Generation statistics include `video_preprocess_ms` when video input is processed.

### Tool calling and structured output

- `pandora_gemma4_e4b_model_capabilities_json` reports `"tools": true`, `"parallel_tool_calls": true`, `"tool_format": "gemma4"`, and `"response_format": ["text", "json_object", "json_schema"]`.
- `pandora_gemma4_e4b_generate_json`, `pandora_gemma4_e4b_stream_start_json`, and `pandora_gemma4_e4b_model_count_tokens_json` accept `"tools"`, `"tool_choice"` (`"auto"`, `"none"`, `"required"`, or `{"type":"function","function":{"name":"..."}}`), `"parallel_tool_calls"` (bool, default `true`), and `"response_format"` (a JSON object: `{"type":"text"}`, `{"type":"json_object"}`, or `{"type":"json_schema","json_schema":{"name":"...","schema":{...}}}`) in `request_json`. `messages` accepts `role: "tool"` (`tool_call_id`, `name`, `content`) and `assistant.tool_calls` (flat or OpenAI nested format).
- Generation output JSON includes `"tool_calls": [{"id", "name", "arguments"}]` and `"finish_reason": "tool_calls"` when tools are invoked. Stream event JSON includes `"tool_call_deltas": [{"index", "id", "name", "arguments"}]`. `pandora_gemma4_e4b_model_count_tokens_json` accounts for tool declaration tokens in the prompt budget.

## Error codes

| Code | Meaning | What the caller should do |
| --- | --- | --- |
| `PANDORA_GEMMA4_E4B_OK` | Operation succeeded | Read output and free allocated strings |
| `PANDORA_GEMMA4_E4B_ERR_INVALID_ARGUMENT` | Invalid input or JSON field | Check `last_error()` and fix request parameters |
| `PANDORA_GEMMA4_E4B_ERR_UNSUPPORTED` | Unsupported feature requested | Disable the unsupported option |
| `PANDORA_GEMMA4_E4B_ERR_BUSY` | Cache or concurrency slot is busy | Retry later or use a separate cache |
| `PANDORA_GEMMA4_E4B_ERR_CLOSED` | Handle is already closed | Stop using the closed handle |
| `PANDORA_GEMMA4_E4B_ERR_RESOURCE` | Missing model file or out of memory | Verify model files and available memory |
| `PANDORA_GEMMA4_E4B_ERR_AUTHORIZATION` | LMS license verification failed | Run `sudo lms check` |
| `PANDORA_GEMMA4_E4B_ERR_BACKEND` | NPU / QNN backend execution error | Inspect `last_error()` and check device state |
| `PANDORA_GEMMA4_E4B_ERR_INTERNAL` | Unexpected internal failure | Report error with `last_error()` message |
| `PANDORA_GEMMA4_E4B_ERR_CONTEXT_LENGTH_EXCEEDED` | Prompt exceeds usable context window | Trim history or reset cache and retry |

## Threads and ownership

- `pandora_gemma4_e4b_model_t` supports concurrent requests when opened with `max_concurrency > 1`.
- A `pandora_gemma4_e4b_cache_t` must not be shared concurrently by two active requests (`PANDORA_GEMMA4_E4B_ERR_BUSY`).
- Every JSON string returned via an output `char**` parameter is owned by the caller and must be freed with `pandora_gemma4_e4b_free_string`.
- `pandora_gemma4_e4b_last_error()` returns a thread-local buffer valid until the next API call on the same thread.
- C++ exceptions never cross the C ABI boundary.

## Example

```c
#include "pandora_gemma4_e4b.h"
#include <stdio.h>

int main(void) {
    pandora_gemma4_e4b_model_t* model = NULL;
    if (pandora_gemma4_e4b_model_open("models", NULL, 1, &model) != PANDORA_GEMMA4_E4B_OK) {
        fprintf(stderr, "open failed: %s\n", pandora_gemma4_e4b_last_error());
        return 1;
    }
    char* out = NULL;
    const char* req = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}]}";
    if (pandora_gemma4_e4b_generate_json(model, req, NULL, &out) == PANDORA_GEMMA4_E4B_OK) {
        printf("%s\n", out);
        pandora_gemma4_e4b_free_string(out);
    }
    pandora_gemma4_e4b_model_close(model);
    return 0;
}
```
