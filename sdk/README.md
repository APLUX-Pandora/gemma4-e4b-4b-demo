# Gemma4-E4B-4B SDK

On-device Gemma4-E4B-4B multimodal language model SDK (text, image, audio, and local video input) that loads encrypted QNN Genie and QNN encoder models and generates streaming or batch text on Qualcomm NPU.

## What's included

| Path | Content |
| --- | --- |
| `python/pandora_gemma4_e4b/` | Python package (`from pandora_gemma4_e4b import LanguageModel`) |
| `include/` | C header |
| `lib/` | Prebuilt native library with its QNN runtime |
| `SHA256SUMS` | Checksums of the shipped files |

The bundled `pandora-runtime` wheel package is shipped under `wheels/`.

## Install

In your application's activated Python 3.10–3.12 environment, from the Demo root:

```bash
python -m pip install sdk/wheels/pandora_runtime-*.whl
python -m pip install ./sdk
```

The device must pass `sudo lms check`. The SDK does not install LMS or drivers and does not download models; see [Get the model](../README.md#2-get-the-model).

## Usage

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

## Documentation

- [Python API](PYTHON_API.md)
- [Runtime](RUNTIME_API.md)
- [C ABI](../docs/C_ABI.md)
- [Examples](../examples/README.md)
- [Licensing](../LICENSING.md)
