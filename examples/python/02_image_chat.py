"""Image understanding example for Gemma4-E4B-4B on Qualcomm NPU."""

from __future__ import annotations

from pathlib import Path

from pandora_gemma4_e4b import DynamicCache, LanguageModel

MODEL_DIR = "models"
IMAGE_PATH = Path("examples/assets/sample_image.png")
PROMPT = "Describe the shape and colors in this image in one sentence."


def main() -> None:
    with LanguageModel.from_pretrained(MODEL_DIR) as model, DynamicCache() as cache:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": IMAGE_PATH},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ]
        result = model.generate(
            messages,
            past_key_values=cache,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
        )
        print("Answer:", result.text)
        print("finish_reason:", result.finish_reason)
        print("statistics:", result.statistics)


if __name__ == "__main__":
    main()
