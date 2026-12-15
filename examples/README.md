# Examples

## Overview

| Example | What it shows |
| --- | --- |
| [python/01_text_chat.py](python/01_text_chat.py) | Streaming text chat, optional `--thinking` reasoning mode, and `--no-async-init` |
| [python/02_image_chat.py](python/02_image_chat.py) | Single-image multimodal understanding using the Vision Encoder |
| [python/03_audio_chat.py](python/03_audio_chat.py) | Audio understanding (up to 30 s WAV/FLAC/MP3) using the Audio Encoder |
| [python/04_video_chat.py](python/04_video_chat.py) | Local video understanding with `inspect_video`, `preprocess_video`, `count_tokens`, and `video_options` slicing |
| [python/05_multi_turn.py](python/05_multi_turn.py) | Multi-turn `DynamicCache` reuse, disk snapshot save/load, context budget `query()`, and `cache.reset()` |
| [python/06_concurrency.py](python/06_concurrency.py) | Single-instance multi-stream concurrency (`max_concurrency=2`) for text and video with isolated caches |
| [python/07_tool_calling.py](python/07_tool_calling.py) | Native two-turn tool calling (`tools`, `tool_choice`, `DynamicCache` KV reuse) and JSON Schema structured output (`response_format`) |

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

## Python examples

### 01_text_chat.py

Streaming single-turn text chat with recommended sampling parameters, plus optional `--thinking` and `--no-async-init` flags (`async_init=True` by default).

```bash
python examples/python/01_text_chat.py
python examples/python/01_text_chat.py --thinking
python examples/python/01_text_chat.py --no-async-init
```

| Option | Default | Effect |
| --- | --- | --- |
| `--thinking` | off | Enables reasoning mode (`thinking=True`) and prints thinking trace + answer |
| `--no-async-init` | off | Disables asynchronous multi-shard model initialization (`async_init=False`; default is `True`) |
| `--prompt` | built-in prompt | Custom user prompt |

Output:

```text
On-device NPU (Neural Processing Unit) inference improves privacy by processing data locally without sending it to the cloud, thus protecting sensitive information from being exposed. It also reduces latency by offloading computationally intensive tasks directly on the device, enabling faster real-time processing.
finish_reason: stop
```

### 02_image_chat.py

Single-image understanding using the bundled asset `examples/assets/sample_image.png`.

```bash
python examples/python/02_image_chat.py
```

Output:

```text
Answer: The image displays a solid red circle centered on a white background.
finish_reason: stop
```

### 03_audio_chat.py

Audio speech transcription using the bundled asset `examples/assets/sample_audio.wav`.

```bash
python examples/python/03_audio_chat.py
```

Output:

```text
Answer: Hello, welcome to OnDevice AI.
finish_reason: stop
```

### 04_video_chat.py

Local video understanding on `examples/assets/sample_video.mp4`, combining container probing (`inspect_video`), frame extraction (`preprocess_video(..., include_frames=True)`), token budgeting (`count_tokens`), full-video `video_options` (`fps=1.0`, `max_frames=4`), and `[start_s, end_s]` time slicing.

```bash
python examples/python/04_video_chat.py
```

Output:

```text
inspect_video: {'codec': 'h264', 'duration_s': 4.0, 'format': 'mp4', 'fps': 10.0, 'frame_count': 40, 'has_audio': False, 'height': 240, 'keyframe_count': 4, 'path': 'examples/assets/sample_video.mp4', 'size_bytes': 8564, 'tokens_per_frame': 192, 'vit_bucket': 'landscape_4_3', 'width': 320}
preprocess_video: frames=2, bucket=landscape_4_3 (768x576), est_tokens=388, timestamps=[2.0, 3.9], ...
decoded RGB frame bytes per frame: 1327104
count_tokens (full video): {'fits': True, 'input_tokens': 811, 'cached_tokens': 0, 'new_prefill_tokens': 811, 'context_capacity': 8192, 'context_usable_tokens': 8158, 'reserved_output_tokens': 0}
Full video answer: 1. Red circle  2. Blue square  3. Green diamond  4. Yellow rectangle
finish_reason: stop
Sliced clip answer: The second half of the video clip shows a yellow rectangle on a dark blue background.
```

### 05_multi_turn.py

Multi-turn conversation reusing `DynamicCache`, saving and restoring a disk snapshot, inspecting context budget with `cache.query()`, and clearing KV state with `cache.reset()` before re-seeding trimmed history.

```bash
python examples/python/05_multi_turn.py
```

Output:

```text
Turn 1: OK.
Turn 1 cached_tokens: 1
Turn 2: ORION-42
Turn 2 cached_tokens: 41
Restored Turn 3: ORION-42
Restored cached_tokens: 71
Before reset: {'context_capacity': 8192, 'context_usable_tokens': 8158, 'logical_history_tokens': ..., 'turns': 3, 'valid': True}
After reset: {'context_capacity': 8192, 'context_usable_tokens': 8158, 'logical_history_tokens': 0, 'remaining_tokens': 8158, 'system_tokens': 0, 'turn_tokens': [], 'turns': 0, 'valid': True}
After reset + re-seed: Your secret number is 739.
```

### 06_concurrency.py

Single-instance concurrency (`max_concurrency=2`) running two concurrent streaming text sessions and two concurrent sliced video sessions with isolated `DynamicCache` instances.

```bash
python examples/python/06_concurrency.py
```

Output:

```text
=== Concurrent text sessions ===
[Alice] Turn 1 streaming started...
[Bob] Turn 1 streaming started...
[Alice] Turn 2: You said your favorite color is cobalt blue.
[Bob] Turn 2: You said your favorite city is Kyoto.
=== Concurrent video sessions ===
[Clip-FirstHalf] Turn 2: The two colors I just saw in the clip are red and blue.
[Clip-SecondHalf] Turn 2: The two colors I just saw in the clip are green and yellow.
```

### 07_tool_calling.py

Native two-turn tool calling (`tools`, `tool_choice="auto"`, `role="tool"` with `DynamicCache` KV cache reuse) and grammar-constrained JSON Schema structured output (`response_format`).

```bash
python examples/python/07_tool_calling.py
```

Output:

```text
Capabilities: {'tools': True, 'parallel_tool_calls': True, 'tool_format': 'gemma4', 'response_format': ['text', 'json_object', 'json_schema']}

[Turn 1] finish_reason=tool_calls tool_calls=[{'arguments': '{"city":"Tokyo","unit":"celsius"}', 'id': 'call_90a1b2c30001', 'name': 'get_weather'}]
[Turn 2] cached_tokens=129 finish_reason=stop
[Turn 2] answer: The current weather in Tokyo is 22 degrees Celsius and it is sunny.

[Structured Output] finish_reason=stop
{
  "city": "Tokyo",
  "country": "Japan",
  "population_millions": 14.0
}
```
