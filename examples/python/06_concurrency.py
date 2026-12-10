"""Single-instance multi-stream concurrency (text + video) with isolated DynamicCache sessions."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pandora_gemma4_e4b import DynamicCache, LanguageModel

MODEL_DIR = "models"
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
    model: LanguageModel,
    cache: DynamicCache,
    name: str,
    turn: int,
    prompt: str,
    print_lock: threading.Lock,
) -> tuple[str, int]:
    chunks = 0
    parts: list[str] = []
    with model.generate_stream(
        [{"role": "user", "content": prompt}],
        past_key_values=cache,
        do_sample=True,
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        seed=42,
    ) as stream:
        for update in stream:
            if update.delta:
                chunks += 1
                parts.append(update.delta)
                if chunks == 1:
                    with print_lock:
                        print(f"[{name}] Turn {turn} streaming started...", flush=True)
        text = stream.result.text if stream.result is not None else "".join(parts)
    return text, chunks


def _run_text_session(
    model: LanguageModel,
    name: str,
    p1: str,
    p2: str,
    print_lock: threading.Lock,
) -> tuple[str, str, int, str, int]:
    with DynamicCache() as cache:
        a1, c1 = _stream_turn(model, cache, name, 1, p1, print_lock)
        a2, c2 = _stream_turn(model, cache, name, 2, p2, print_lock)
        return name, a1, c1, a2, c2


def _run_video_session(
    model: LanguageModel,
    name: str,
    vopts: dict[str, object],
    q1: str,
    q2: str,
) -> tuple[str, str, str, float]:
    with DynamicCache() as cache:
        r1 = model.generate(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": VIDEO_PATH},
                        {"type": "text", "text": q1},
                    ],
                }
            ],
            video_options=vopts,
            past_key_values=cache,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
            seed=42,
        )
        r2 = model.generate(
            [{"role": "user", "content": q2}],
            past_key_values=cache,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
            seed=42,
        )
        return name, r1.text, r2.text, float(r1.statistics.get("video_preprocess_ms", 0.0))


def main() -> None:
    print_lock = threading.Lock()
    with LanguageModel.from_pretrained(MODEL_DIR, max_concurrency=2) as model:
        print("=== Concurrent text sessions ===")
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(_run_text_session, model, *s, print_lock) for s in TEXT_SESSIONS]
            for fut in futs:
                name, a1, c1, a2, c2 = fut.result()
                print(f"[{name}] Turn 1 ({c1} chunks): {a1}")
                print(f"[{name}] Turn 2 ({c2} chunks): {a2}")

        print("=== Concurrent video sessions ===")
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(_run_video_session, model, *s) for s in VIDEO_SESSIONS]
            for fut in futs:
                name, a1, a2, vp_ms = fut.result()
                print(f"[{name}] video_preprocess_ms={vp_ms:.1f} ms")
                print(f"[{name}] Turn 1: {a1}")
                print(f"[{name}] Turn 2: {a2}")


if __name__ == "__main__":
    main()
