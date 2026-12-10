"""Image understanding over the local OpenAI-compatible HTTP API."""

from __future__ import annotations

import base64
import os
from pathlib import Path

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:7860/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "local")
IMAGE_PATH = Path("examples/assets/sample_image.png")
PROMPT = "Describe the shape and colors in this image in one sentence."


def main() -> None:
    encoded = base64.b64encode(IMAGE_PATH.read_bytes()).decode("ascii")
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    response = client.chat.completions.create(
        model="Gemma4-E4B-4B",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ],
        temperature=1.0,
        top_p=0.95,
        extra_body={"top_k": 64},
    )
    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
