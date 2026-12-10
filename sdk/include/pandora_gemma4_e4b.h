#ifndef PANDORA_GEMMA4_E4B_H
#define PANDORA_GEMMA4_E4B_H

#include <stdint.h>
#include <stddef.h>
#include "pandora_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PANDORA_GEMMA4_E4B_VERSION_MAJOR 1
#define PANDORA_GEMMA4_E4B_VERSION_MINOR 0
#define PANDORA_GEMMA4_E4B_VERSION_PATCH 0
#define PANDORA_GEMMA4_E4B_VERSION_STRING "1.0.0"
#define PANDORA_GEMMA4_E4B_ABI_VERSION 1

typedef enum pandora_gemma4_e4b_status {
    PANDORA_GEMMA4_E4B_OK = 0,
    PANDORA_GEMMA4_E4B_ERR_INVALID_ARGUMENT = 1,
    PANDORA_GEMMA4_E4B_ERR_UNSUPPORTED = 2,
    PANDORA_GEMMA4_E4B_ERR_BUSY = 3,
    PANDORA_GEMMA4_E4B_ERR_CLOSED = 4,
    PANDORA_GEMMA4_E4B_ERR_RESOURCE = 5,
    PANDORA_GEMMA4_E4B_ERR_AUTHORIZATION = 6,
    PANDORA_GEMMA4_E4B_ERR_BACKEND = 7,
    PANDORA_GEMMA4_E4B_ERR_INTERNAL = 8,
    PANDORA_GEMMA4_E4B_ERR_CONTEXT_LENGTH_EXCEEDED = 9
} pandora_gemma4_e4b_status_t;

typedef struct pandora_gemma4_e4b_model pandora_gemma4_e4b_model_t;
typedef struct pandora_gemma4_e4b_cache pandora_gemma4_e4b_cache_t;
typedef struct pandora_gemma4_e4b_stream pandora_gemma4_e4b_stream_t;

/* Library version string (statically allocated, do not free). */
const char* pandora_gemma4_e4b_version(void);

/* Thread-local last error message (borrowed until next API call on this thread). */
const char* pandora_gemma4_e4b_last_error(void);

/* Free a heap-allocated JSON string returned by this library. NULL is a no-op. */
void pandora_gemma4_e4b_free_string(char* str);

/* Free a heap-allocated byte buffer returned by pandora_gemma4_e4b_preprocess_video_json. NULL is a no-op. */
void pandora_gemma4_e4b_free_bytes(uint8_t* buf);

/* Inspect video container metadata without pixel decoding (<20 ms).
 * Caller frees `*out_json`. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_inspect_video_json(
    pandora_gemma4_e4b_model_t* model,
    const char* path,
    char** out_json);

/* Run video preprocessing (probe, frame planning, accelerated decode & resize)
 * without invoking ViT or LM.
 * `request_json` accepts {"path": "...", "video_options": {...}, "include_frames": false}.
 * When include_frames is true, allocates contiguous RGB8 frame bytes in `*out_frames_rgb`
 * (`*out_frames_bytes` bytes); caller frees via pandora_gemma4_e4b_free_bytes.
 * Caller frees `*out_json`. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_preprocess_video_json(
    pandora_gemma4_e4b_model_t* model,
    const char* request_json,
    char** out_json,
    uint8_t** out_frames_rgb,
    size_t* out_frames_bytes);

/* Open a model from `model_dir`.
 * `runtime` may be NULL to use the default SDK runtime.
 * `max_concurrency` must be >= 1.
 * On failure, `*out_model` is set to NULL. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_model_open(
    const char* model_dir,
    pandora_runtime_t* runtime,
    int32_t max_concurrency,
    pandora_gemma4_e4b_model_t** out_model);

/* Open a model from `model_dir` with JSON options.
 * `runtime` may be NULL to use the default SDK runtime.
 * `options_json` may be NULL or empty (defaults: {"max_concurrency": 1, "async_init": false}).
 * Supported keys: "max_concurrency" (positive int), "async_init" (bool).
 * On failure, `*out_model` is set to NULL. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_model_open_json(
    const char* model_dir,
    pandora_runtime_t* runtime,
    const char* options_json,
    pandora_gemma4_e4b_model_t** out_model);

/* Close and free a model handle. Safe to pass NULL. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_model_close(
    pandora_gemma4_e4b_model_t* model);

/* Return JSON object describing model capabilities. Caller frees `*out_json`. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_model_capabilities_json(
    pandora_gemma4_e4b_model_t* model,
    char** out_json);

/* Count tokens for `request_json` (optional `cache`). Caller frees `*out_json`. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_model_count_tokens_json(
    pandora_gemma4_e4b_model_t* model,
    const char* request_json,
    pandora_gemma4_e4b_cache_t* cache,
    char** out_json);

/* Create an empty DynamicCache bound to `model`. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_cache_create(
    pandora_gemma4_e4b_model_t* model,
    pandora_gemma4_e4b_cache_t** out_cache);

/* Close and free a cache handle. Safe to pass NULL. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_cache_close(
    pandora_gemma4_e4b_cache_t* cache);

/* Query cache state as JSON (turns, logical_history_tokens, system_tokens,
 * turn_tokens, context_capacity, context_usable_tokens, remaining_tokens, valid).
 * Caller frees `*out_json`. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_cache_query_json(
    pandora_gemma4_e4b_cache_t* cache,
    char** out_json);

/* Reset the cache (clears system prompt and all turns immediately without touching NPU).
 * Returns ERR_BUSY if a generation is currently running on this cache. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_cache_reset(
    pandora_gemma4_e4b_cache_t* cache);

/* Save a cache snapshot to a new directory `path`. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_cache_save(
    pandora_gemma4_e4b_cache_t* cache,
    const char* path);

/* Load a cache snapshot from directory `path` into a new cache bound to `model`. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_cache_load(
    pandora_gemma4_e4b_model_t* model,
    const char* path,
    pandora_gemma4_e4b_cache_t** out_cache);

/* Rebuild a cache with optional new system prompt and retain_from_turn. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_cache_rebuild_json(
    pandora_gemma4_e4b_cache_t* cache,
    const char* request_json);

/* Run synchronous generation. `cache` may be NULL for stateless calls.
 * Caller frees `*out_json`. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_generate_json(
    pandora_gemma4_e4b_model_t* model,
    const char* request_json,
    pandora_gemma4_e4b_cache_t* cache,
    char** out_json);

/* Start asynchronous streaming generation. `cache` may be NULL. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_stream_start_json(
    pandora_gemma4_e4b_model_t* model,
    const char* request_json,
    pandora_gemma4_e4b_cache_t* cache,
    pandora_gemma4_e4b_stream_t** out_stream);

/* Pull the next stream event as JSON.
 * Returns OK with `*out_event_json != NULL` for each event.
 * Returns OK with `*out_event_json == NULL` when the stream has ended cleanly.
 * Returns non-OK on stream error. Caller frees `*out_event_json`. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_stream_next_json(
    pandora_gemma4_e4b_stream_t* stream,
    char** out_event_json);

/* Request cancellation of an in-flight stream. Thread-safe. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_stream_cancel(
    pandora_gemma4_e4b_stream_t* stream);

/* Cancel (if still running), wait for completion, and free the stream. Safe to pass NULL. */
pandora_gemma4_e4b_status_t pandora_gemma4_e4b_stream_close(
    pandora_gemma4_e4b_stream_t* stream);

#ifdef __cplusplus
}
#endif

#endif /* PANDORA_GEMMA4_E4B_H */
