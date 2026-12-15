"""Streaming text chat with optional thinking mode (--thinking) and async init (default on; --no-async-init to disable)."""

from __future__ import annotations

import argparse
import time

from pandora_gemma4_e4b import LanguageModel

MODEL_DIR = "models"
DEFAULT_PROMPT = "Explain in two sentences why on-device NPU inference improves privacy and latency."
THINKING_PROMPT = "A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h?"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Streaming text chat with Gemma4-E4B-4B.")
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable reasoning mode (thinking=True) and print thinking + answer.",
    )
    parser.add_argument(
        "--async-init",
        dest="async_init",
        action="store_true",
        help="Enable asynchronous multi-shard model initialization (default: enabled).",
    )
    parser.add_argument(
        "--no-async-init",
        dest="async_init",
        action="store_false",
        help="Disable asynchronous multi-shard model initialization (async_init=False).",
    )
    parser.set_defaults(async_init=True)
    parser.add_argument("--prompt", default=None, help="Custom user prompt.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompt = args.prompt or (THINKING_PROMPT if args.thinking else DEFAULT_PROMPT)

    t0 = time.perf_counter()
    with LanguageModel.from_pretrained(MODEL_DIR, async_init=args.async_init) as model:
        print(
            f"Loaded in {time.perf_counter() - t0:.2f} s "
            f"(async_init={model.capabilities.get('async_init')})"
        )

        messages = [{"role": "user", "content": prompt}]
        with model.generate_stream(
            messages,
            thinking=args.thinking,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
        ) as stream:
            if args.thinking:
                for _ in stream:
                    pass
                result = stream.result
                print("=== Thinking ===")
                print(result.thinking)
                print("=== Answer ===")
                print(result.text)
            else:
                for update in stream:
                    if update.delta:
                        print(update.delta, end="", flush=True)
                print()
                result = stream.result

        print("finish_reason:", result.finish_reason)
        print("statistics:", result.statistics)


if __name__ == "__main__":
    main()
