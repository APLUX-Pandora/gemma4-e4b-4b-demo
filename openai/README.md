# OpenAI API

Chat with Gemma4-E4B-4B from any OpenAI client with streaming, thinking mode, native tool calling, structured output, image/audio/video understanding, persistent multi-turn conversations, single-instance concurrency, and explicit KV context reset.
The same server also shows the Web page.

## Quick start

On the device, from the Demo root, after [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model):

```bash
sh openai/start.sh            # API + Web page (default)
sh openai/start.sh --no-web   # API only
```

Leave it running. In a second terminal on the device, enter the Demo root, activate the environment and call it with curl:

```bash
cd gemma4-e4b-4b-demo
source .venv/bin/activate
sh openai/examples/curl/text_chat.sh
```

Or with the OpenAI Python client:

```bash
pip install -r openai/requirements.txt
python openai/examples/python/01_text_chat.py
```

```text
On-device NPU (Neural Processing Unit) inference improves privacy by processing data locally without sending it to the cloud, thus protecting sensitive information from being exposed. It also reduces latency by offloading computationally intensive tasks directly on the device, enabling faster real-time processing.
```

## Examples

Each example asks the same question, with the same media, as the [SDK example](../examples/README.md) of the same name.
Run them the same way as `01_text_chat.py`.

| Example | What it does |
| --- | --- |
| [python/01_text_chat.py](examples/python/01_text_chat.py) | Streaming text chat, plus optional `--thinking` (`reasoning_effort: "medium"`) |
| [python/02_image_chat.py](examples/python/02_image_chat.py) | Image understanding with `examples/assets/sample_image.png` |
| [python/03_audio_chat.py](examples/python/03_audio_chat.py) | Audio understanding with `examples/assets/sample_audio.wav` |
| [python/04_video_chat.py](examples/python/04_video_chat.py) | Video understanding and `[start_s, end_s]` slicing with `video_options` and `timings` |
| [python/05_multi_turn.py](examples/python/05_multi_turn.py) | Multi-turn `conversation`, `previous_response_id` chaining, `/context`, and `/reset` |
| [python/06_concurrency.py](examples/python/06_concurrency.py) | Concurrent multi-client text and video conversations (start server with `--max-concurrency 2`) |
| [python/07_tool_calling.py](examples/python/07_tool_calling.py) | Native two-turn tool calling (`tools` / `tool_choice`) and JSON Schema structured output (`response_format`) |
| [curl/text_chat.sh](examples/curl/text_chat.sh) | Text with curl |

Omitting sampling fields defaults to greedy decoding with unlimited output length. Recommended sampling parameters (from `models.json` `recommended_generation`, sourced from `google/gemma-4-E4B-it` `generation_config.json` and `README.md`):

| Mode | `temperature` | `top_p` | `top_k` |
| --- | --- | --- | --- |
| Non-thinking | `1.0` | `0.95` | `64` |
| Thinking (`reasoning_effort: "medium"`) | `1.0` | `0.95` | `64` |

## Save and load a conversation

Calls are not saved by default. A request that names a conversation is: the server keeps its messages and KV cache under `run/`, and restores the KV cache by itself, also after a restart.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:7860/v1", api_key="local")
conv = client.conversations.create()
r1 = client.responses.create(model="Gemma4-E4B-4B", conversation=conv.id, input="Remember code ORION-42.", temperature=1.0, top_p=0.95, extra_body={"top_k": 64})
r2 = client.responses.create(model="Gemma4-E4B-4B", conversation=conv.id, input="What code did I give you?", temperature=1.0, top_p=0.95, extra_body={"top_k": 64})
items = client.conversations.items.list(conv.id)
client.conversations.delete(conv.id)
```

Runnable: [05_multi_turn.py](examples/python/05_multi_turn.py) runs a full multi-turn + `/reset` + `previous_response_id` demo; pass `--keep` to save the conversation and print its id, then run it again with that id to resume.

## Web page

Open the printed `https://<device-ip>:7860/?token=…` address on your computer and accept the certificate warning once.
The page supports text, image, audio, and video inputs (with built-in one-click examples for all four modalities), offline Markdown rendering, a thinking toggle, sampling controls (default recommended values `temperature=1.0, top_p=0.95, top_k=64`), a live context meter, and Reset Context (clears KV cache while preserving displayed chat history).
`--max-tokens N` sets the longest reply on the page (default `0`, unlimited); `--max-concurrency N` sets single-instance concurrent capacity (default `1`, using `hot_slots=1` DDR cold-slot swapping); asynchronous model initialization (`async_init=True`) is enabled by default and can be disabled with `--no-async-init` (`--async-init` is kept for compatibility).

## Call it from another machine

Start the server with an API key of your choice in a file:

```bash
sh openai/start.sh --api-key-file <key-file>
```

Copy `run/tls/cert.pem` from the device to the other machine, then run any example there:

```bash
export SSL_CERT_FILE=<path-to>/cert.pem
export OPENAI_BASE_URL=https://<device-ip>:7860/v1
export OPENAI_API_KEY=<your-key>
python openai/examples/python/01_text_chat.py
```

## Limits

- Context window: 8192 tokens (text, image, local video, and up to 30 s audio input; native tool calling and JSON Schema structured output are supported; speech output is not supported).
- Supported `video_options` keys (`mode="frames"`): `sampling` (`"fps"` / `"uniform"` / `"keyframes"`, default `"fps"`), `fps` (`0.1..10.0`, default `1.0`), `max_frames` (`1..32`, default `16`), `min_frames` (`1..32`, default `2`), `start_s` (`>= 0`), `end_s` (`> start_s`). Cross-mode or unsupported keys return HTTP `400` (`unsupported_parameter`). When `timings: true` is passed, `timings.video_preprocess_ms` reports native video decode/preprocessing latency.
- Default concurrency is 1 (`--max-concurrency N` enables K-way concurrent streaming); up to 16 queued requests wait in order for 300 s.

See [HTTP_API.md](HTTP_API.md) for every endpoint, field and error.
