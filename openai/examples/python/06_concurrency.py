"""Concurrent multi-client text and video conversations over HTTP.

Start the server with: sh openai/start.sh --max-concurrency 2
"""

from __future__ import annotations

import base64
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:7860/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "local")
VIDEO_PATH = Path("examples/assets/sample_video.mp4")

TEXT_SESSIONS = [
    (
        "Alice",
        "My favorite color is cobalt blue. Reply in one short sentence.",
        "What did I say my favorite color is?",
    ),
    (
        "Bob",
        "My favorite city is Kyoto. Reply in one short sentence.",
        "What did I say my favorite city is?",
    ),
]

VIDEO_SESSIONS = [
    (
        "Clip-FirstHalf",
        {"sampling": "uniform", "max_frames": 2, "min_frames": 2, "start_s": 0.0, "end_s": 2.0},
        "Describe the shapes and colors in this clip in one short sentence.",
        "Which two colors did you just see in the clip?",
    ),
    (
        "Clip-SecondHalf",
        {"sampling": "uniform", "max_frames": 2, "min_frames": 2, "start_s": 2.0, "end_s": 4.0},
        "Describe the shapes and colors in this clip in one short sentence.",
        "Which two colors did you just see in the clip?",
    ),
]


def _stream_turn(
    client: OpenAI,
    conv_id: str,
    name: str,
    turn: int,
    prompt: str,
    print_lock: threading.Lock,
) -> tuple[str, int]:
    chunks = 0
    parts: list[str] = []
    stream = client.responses.create(
        model="Gemma4-E4B-4B",
        conversation=conv_id,
        input=prompt,
        stream=True,
        temperature=1.0,
        top_p=0.95,
        extra_body={"top_k": 64, "seed": 42},
    )
    for event in stream:
        if getattr(event, "type", None) == "response.output_text.delta":
            delta = getattr(event, "delta", "")
            if delta:
                chunks += 1
                parts.append(delta)
                if chunks == 1:
                    with print_lock:
                        print(f"[{name}] Turn {turn} streaming started...", flush=True)
    return "".join(parts), chunks


def _run_text_client(
    name: str, p1: str, p2: str, print_lock: threading.Lock
) -> tuple[str, str, int, str, int]:
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    conv = client.conversations.create()
    try:
        a1, c1 = _stream_turn(client, conv.id, name, 1, p1, print_lock)
        a2, c2 = _stream_turn(client, conv.id, name, 2, p2, print_lock)
        return name, a1, c1, a2, c2
    finally:
        client.conversations.delete(conv.id)


def _run_video_client(
    encoded: str, name: str, vopts: dict[str, object], q1: str, q2: str
) -> tuple[str, str, str]:
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    conv = client.conversations.create()
    try:
        r1 = client.responses.create(
            model="Gemma4-E4B-4B",
            conversation=conv.id,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_video", "video_url": f"data:video/mp4;base64,{encoded}"},
                        {"type": "input_text", "text": q1},
                    ],
                }
            ],
            temperature=1.0,
            top_p=0.95,
            extra_body={"top_k": 64, "seed": 42, "video_options": vopts, "timings": True},
        )
        r2 = client.responses.create(
            model="Gemma4-E4B-4B",
            conversation=conv.id,
            input=q2,
            temperature=1.0,
            top_p=0.95,
            extra_body={"top_k": 64, "seed": 42},
        )
        return name, r1.output_text, r2.output_text
    finally:
        client.conversations.delete(conv.id)


def main() -> None:
    print_lock = threading.Lock()
    print("=== Concurrent text conversations ===")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run_text_client, *s, print_lock) for s in TEXT_SESSIONS]
        for fut in futs:
            name, a1, c1, a2, c2 = fut.result()
            print(f"[{name}] Turn 1 ({c1} chunks): {a1}")
            print(f"[{name}] Turn 2 ({c2} chunks): {a2}")

    print("=== Concurrent video conversations ===")
    encoded = base64.b64encode(VIDEO_PATH.read_bytes()).decode("ascii")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run_video_client, encoded, *s) for s in VIDEO_SESSIONS]
        for fut in futs:
            name, a1, a2 = fut.result()
            print(f"[{name}] Turn 1: {a1}")
            print(f"[{name}] Turn 2: {a2}")


if __name__ == "__main__":
    main()
