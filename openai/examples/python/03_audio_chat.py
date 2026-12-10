"""Audio understanding over the local OpenAI-compatible HTTP API."""

from __future__ import annotations

import base64
import os
from pathlib import Path

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:7860/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "local")
AUDIO_PATH = Path("examples/assets/sample_audio.wav")
PROMPT = "Transcribe the speech in this audio."


def main() -> None:
    encoded = base64.b64encode(AUDIO_PATH.read_bytes()).decode("ascii")
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    response = client.chat.completions.create(
        model="Gemma4-E4B-4B",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "input_audio", "input_audio": {"data": encoded, "format": "wav"}},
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
