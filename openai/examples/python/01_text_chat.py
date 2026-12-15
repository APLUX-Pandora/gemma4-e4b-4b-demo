"""Streaming text chat over the OpenAI-compatible HTTP API with optional --thinking.

Tip: Asynchronous model initialization is enabled by default in `sh openai/start.sh` (pass `--no-async-init` to disable).
"""

from __future__ import annotations

import argparse
import os

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:7860/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "local")
DEFAULT_PROMPT = "Explain in two sentences why on-device NPU inference improves privacy and latency."
THINKING_PROMPT = "A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h?"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Streaming text chat over the local OpenAI API.")
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable reasoning mode (reasoning_effort='medium') and print thinking + answer.",
    )
    parser.add_argument("--prompt", default=None, help="Custom user prompt.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompt = args.prompt or (THINKING_PROMPT if args.thinking else DEFAULT_PROMPT)
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

    if args.thinking:
        resp = client.chat.completions.create(
            model="Gemma4-E4B-4B",
            messages=[{"role": "user", "content": prompt}],
            temperature=1.0,
            top_p=0.95,
            reasoning_effort="medium",
            extra_body={"top_k": 64},
        )
        msg = resp.choices[0].message
        reasoning = getattr(msg, "reasoning_content", None) or ""
        print("=== Thinking ===")
        print(reasoning)
        print("=== Answer ===")
        print(msg.content)
        return

    stream = client.chat.completions.create(
        model="Gemma4-E4B-4B",
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        temperature=1.0,
        top_p=0.95,
        extra_body={"top_k": 64},
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            print(delta, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
