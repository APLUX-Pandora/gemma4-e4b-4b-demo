# Gemma4-E4B-4B

<p align="center">
  <a href="https://huggingface.co/APLUX-Pandora/Gemma4-E4B-4B"><img src="https://img.shields.io/badge/Hugging%20Face-GEMMA4--E4B--4B-E3B800?style=for-the-badge&amp;logo=huggingface&amp;logoColor=FFD21E&amp;labelColor=555555" alt="Hugging Face: Gemma4-E4B-4B"></a>
  <a href="https://github.com/APLUX-Pandora/gemma4-e4b-4b-demo"><img src="https://img.shields.io/badge/GitHub-GEMMA4--E4B--4B-000000?style=for-the-badge&amp;logo=github&amp;logoColor=white&amp;labelColor=555555" alt="GitHub: Gemma4-E4B-4B"></a>
</p>

Run Gemma4-E4B-4B on Qualcomm on-device NPU with text, image, local video, and audio understanding, streaming, thinking mode, native tool calling, structured output, multi-turn KV cache, single-instance concurrency, and an OpenAI-compatible HTTP API and Web UI.

Based on [Gemma4-E4B-4B](https://huggingface.co/google/gemma-4-E4B-it).

**Demo recording:** reserved for a post-release recording.

## 1. Install

Clone the Demo and enter its root directory:

```bash
git clone https://github.com/APLUX-Pandora/gemma4-e4b-4b-demo.git
cd gemma4-e4b-4b-demo
```

### Prepare the device

Use a compatible Linux device with Aidlux LMS and the required drivers, DSP firmware and BSP/FastRPC support. The SDK includes its QNN runtime libraries; no separate QNN installation or path configuration is required.

Check the activation:

```bash
sudo lms check
```

Continue only when it returns true.

Install the system packages the Demo needs:

```bash
sudo apt install python3-venv
```

### Install the Demo and SDK

Use Python 3.10–3.12. Create and activate the Demo environment, then install:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This installs the SDK, the Web Demo and the Hugging Face CLI. To use only the SDK in your own application, see the [SDK installation](sdk/README.md#install).

## 2. Get the model

Download the shared files and one device target. The commands below use QCS8550; for another device, use the folder in the [targets table](docs/MODEL_SETUP.md#targets).

For a private model, run `hf auth login` first.

```bash
hf download APLUX-Pandora/Gemma4-E4B-4B --local-dir models --exclude "targets/*" --exclude "media/*" --exclude README.md --exclude .gitattributes
hf download APLUX-Pandora/Gemma4-E4B-4B --local-dir models --include "targets/qcs8550_qnn248/*"
```

## 3. Run the Web Demo

```bash
sh openai/start.sh
```

Open the printed `https://<device-ip>:7860/?token=…` address in your browser, accept the certificate warning once, and chat with Gemma4-E4B-4B (with optional thinking mode, sampling controls, and KV context reset). Stop it with `Ctrl+C`.

## 4. Python Usage

In the same environment, from the Demo root:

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

Omitting sampling parameters defaults to greedy decoding. Recommended sampling profiles (from `models.json`):

| Mode | `do_sample` | `temperature` | `top_p` | `top_k` |
| --- | --- | --- | --- | --- |
| Non-thinking (`thinking=False`) | `True` | `1.0` | `0.95` | `64` |
| Thinking (`thinking=True`) | `True` | `1.0` | `0.95` | `64` |

Asynchronous multi-shard initialization is enabled by default (`async_init=True`; pass `async_init=False` to disable). More in the [Python API](sdk/PYTHON_API.md) and [examples](examples/README.md).

## 5. OpenAI API

Call Gemma4-E4B-4B from any OpenAI client. Start the server on the device (the Web Demo in section 3 is the same server; if it is already running, skip this step):

```bash
sh openai/start.sh            # API + Web page (default)
sh openai/start.sh --no-web   # API only
```

In a second terminal on the device, from the Demo root:

```bash
source .venv/bin/activate
pip install -r openai/requirements.txt
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:7860/v1", api_key="local")
reply = client.chat.completions.create(
    model="Gemma4-E4B-4B",
    messages=[{"role": "user", "content": "Explain in two sentences why on-device NPU inference improves privacy and latency."}],
    temperature=1.0,
    top_p=0.95,
    extra_body={"top_k": 64},
)
print(reply.choices[0].message.content)
```

More in the [OpenAI API guide](openai/README.md): thinking mode, tool calling, structured output, single-instance concurrency (`--max-concurrency`), KV context reset, streaming, multi-turn conversations, curl, and calls from other machines.

## Documentation

- [Model setup](docs/MODEL_SETUP.md): device requirements, targets, download and folder layout
- [Python API](sdk/PYTHON_API.md): every public class, method and parameter
- [Runtime API](sdk/RUNTIME_API.md): CPU affinity, QNN performance modes, priority and device selection
- [C ABI](docs/C_ABI.md): native integration
- [Examples](examples/README.md): runnable Python examples
- [OpenAI API guide](openai/README.md): HTTP endpoints, Web UI, concurrency, and remote access

## License

See [LICENSING.md](LICENSING.md), [NOTICE](NOTICE) and [LICENSES](LICENSES/).
