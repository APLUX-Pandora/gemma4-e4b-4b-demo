"""Video understanding and time-sliced video_options over the OpenAI-compatible HTTP API."""

from __future__ import annotations

import base64
import os
from pathlib import Path

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:7860/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "local")
VIDEO_PATH = Path("examples/assets/sample_video.mp4")
FULL_PROMPT = "Describe the shapes and colors shown across this video in chronological order."
SLICE_PROMPT = "What shape and color appear in the second half of this video clip?"


def main() -> None:
    encoded = base64.b64encode(VIDEO_PATH.read_bytes()).decode("ascii")
    data_url = f"data:video/mp4;base64,{encoded}"
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

    # 1. Full-video understanding via /v1/chat/completions
    full_resp = client.chat.completions.create(
        model="Gemma4-E4B-4B",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": data_url}},
                    {"type": "text", "text": FULL_PROMPT},
                ],
            }
        ],
        temperature=1.0,
        top_p=0.95,
        extra_body={
            "top_k": 64,
            "video_options": {"sampling": "fps", "fps": 1.0, "max_frames": 4},
            "timings": True,
        },
    )
    print("Full video answer:", full_resp.choices[0].message.content)
    full_timings = getattr(full_resp, "timings", None)
    if full_timings:
        print("full timings:", full_timings)

    # 2. Sliced-clip understanding ([start_s, end_s]) via /v1/responses
    slice_resp = client.responses.create(
        model="Gemma4-E4B-4B",
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_video", "video_url": data_url},
                    {"type": "input_text", "text": SLICE_PROMPT},
                ],
            }
        ],
        temperature=1.0,
        top_p=0.95,
        extra_body={
            "top_k": 64,
            "video_options": {
                "sampling": "uniform",
                "max_frames": 2,
                "min_frames": 2,
                "start_s": 2.0,
                "end_s": 4.0,
            },
            "timings": True,
        },
    )
    print("Sliced clip answer:", slice_resp.output_text)
    slice_timings = getattr(slice_resp, "timings", None)
    if slice_timings:
        print("slice timings:", slice_timings)


if __name__ == "__main__":
    main()
