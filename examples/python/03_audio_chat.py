"""Audio understanding example for Gemma4-E4B-4B on Qualcomm NPU."""

from __future__ import annotations

from pathlib import Path

from pandora_gemma4_e4b import DynamicCache, LanguageModel

MODEL_DIR = "models"
AUDIO_PATH = Path("examples/assets/sample_audio.wav")
PROMPT = "Transcribe the speech in this audio."


def main() -> None:
    with LanguageModel.from_pretrained(MODEL_DIR) as model, DynamicCache() as cache:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": AUDIO_PATH},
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
