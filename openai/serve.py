"""OpenAI-compatible HTTP API and Web UI server for Gemma4-E4B-4B."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pandora_gemma4_e4b import LanguageModel
from pandora_openai import WebConfig, serve


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve Gemma4-E4B-4B over an OpenAI-compatible HTTP API and Web UI."
    )
    parser.add_argument("--model-dir", default="models", help="Path to the downloaded model directory.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=7860, help="Listen port (default: 7860).")
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=1,
        help="Maximum concurrent requests served by one model instance (default: 1).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=0,
        help="Default max output tokens for the Web UI (0 = unlimited; default: 0).",
    )
    parser.add_argument("--no-web", action="store_true", help="Disable the Web UI and serve API only.")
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
        help="Disable asynchronous multi-shard model initialization and use synchronous loading.",
    )
    parser.set_defaults(async_init=True)
    parser.add_argument("--store-dir", default=None, help="Directory for conversation snapshots and TLS.")
    parser.add_argument("--api-key-file", default=None, help="Path to API key file for remote HTTPS access.")
    args = parser.parse_args(argv)
    if args.max_concurrency <= 0:
        parser.error("--max-concurrency must be a positive integer")
    if args.max_tokens < 0:
        parser.error("--max-tokens must be 0 (unlimited) or a positive integer")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model_dir = Path(args.model_dir)
    assets = Path(__file__).resolve().parent.parent / "examples" / "assets"

    web_cfg = None
    if not args.no_web:
        web_cfg = WebConfig(
            title="Gemma4-E4B-4B",
            description="On-device NPU multimodal model (text, image, video, and 30s audio) with thinking mode and KV-cache control.",
            max_tokens=None if args.max_tokens == 0 else args.max_tokens,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
            examples=[
                {
                    "title": "Explain NPU quantization",
                    "text": "Explain in three concise bullet points how INT4 weight quantization accelerates on-device LLM inference.",
                },
                {
                    "title": "Describe image",
                    "text": "Describe the shape and colors in this image in one sentence.",
                    "media": [assets / "sample_image.png"],
                },
                {
                    "title": "Transcribe audio",
                    "text": "Transcribe the speech in this audio.",
                    "media": [assets / "sample_audio.wav"],
                },
                {
                    "title": "Understand video",
                    "text": "Describe the shapes and colors shown across this video in chronological order.",
                    "media": [assets / "sample_video.mp4"],
                },
            ],
        )

    with LanguageModel.from_pretrained(model_dir, max_concurrency=args.max_concurrency, async_init=args.async_init) as model:
        serve(
            model,
            model_id="Gemma4-E4B-4B",
            host=args.host,
            port=args.port,
            web=web_cfg,
            store_dir=args.store_dir,
            api_key_file=args.api_key_file,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
