"""Multi-turn DynamicCache reuse, snapshot save/load, context query(), and cache.reset()."""

from __future__ import annotations

import tempfile
from pathlib import Path

from pandora_gemma4_e4b import DynamicCache, LanguageModel

MODEL_DIR = "models"


def main() -> None:
    # Part 1: Multi-turn KV reuse and disk snapshot save/load
    with LanguageModel.from_pretrained(MODEL_DIR) as model, DynamicCache() as cache:
        r1 = model.generate(
            [{"role": "user", "content": "Remember this project code: ORION-42. Reply OK."}],
            past_key_values=cache,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
        )
        print("Turn 1:", r1.text)
        print("Turn 1 cached_tokens:", r1.statistics["cached_tokens"])

        r2 = model.generate(
            [{"role": "user", "content": "What project code did I just ask you to remember?"}],
            past_key_values=cache,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
        )
        print("Turn 2:", r2.text)
        print("Turn 2 cached_tokens:", r2.statistics["cached_tokens"])

        with tempfile.TemporaryDirectory() as tmp:
            snap_dir = Path(tmp) / "session_snap"
            cache.save(snap_dir)
            with DynamicCache.load(snap_dir, model) as restored:
                r3 = model.generate(
                    [{"role": "user", "content": "Repeat the project code one more time."}],
                    past_key_values=restored,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.95,
                    top_k=64,
                )
                print("Restored Turn 3:", r3.text)
                print("Restored cached_tokens:", r3.statistics["cached_tokens"])

        # Part 2: Context budget inspection with cache.query() and explicit cache.reset()
        history = [
            {"role": "user", "content": "Remember this project code: ORION-42. Reply OK."},
            {"role": "assistant", "content": r1.text},
            {"role": "user", "content": "My secret number is 739. Acknowledge briefly."},
        ]
        r4 = model.generate(
            [history[-1]],
            past_key_values=cache,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
        )
        history.append({"role": "assistant", "content": r4.text})

        state = cache.query()
        print("Before reset:", state)
        assert state["system_tokens"] + sum(state["turn_tokens"]) == state["logical_history_tokens"]

        cache.reset()
        print("After reset:", cache.query())

        # Re-seed only the recent turn after reset
        trimmed = history[2:] + [{"role": "user", "content": "What is my secret number?"}]
        r5 = model.generate(
            trimmed,
            past_key_values=cache,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
        )
        print("After reset + re-seed:", r5.text)
        print("Final cache query:", cache.query())


if __name__ == "__main__":
    main()
