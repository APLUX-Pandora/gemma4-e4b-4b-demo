"""Video understanding with inspect_video, preprocess_video, count_tokens, and video_options."""

from __future__ import annotations

from pathlib import Path

from pandora_gemma4_e4b import DynamicCache, LanguageModel

MODEL_DIR = "models"
VIDEO_PATH = Path("examples/assets/sample_video.mp4")
FULL_PROMPT = "Describe the shapes and colors shown across this video in chronological order."
SLICE_PROMPT = "What shape and color appear in the second half of this video clip?"


def main() -> None:
    with LanguageModel.from_pretrained(MODEL_DIR) as model:
        # 1. Probe video container metadata
        info = model.inspect_video(VIDEO_PATH)
        print("inspect_video:", info)

        # 2. Preprocess a sliced range [2.0s, 4.0s] and inspect decoded frames + token budget
        slice_opts = {
            "sampling": "uniform",
            "max_frames": 2,
            "min_frames": 2,
            "start_s": 2.0,
            "end_s": 4.0,
        }
        prep = model.preprocess_video(
            VIDEO_PATH,
            video_options=slice_opts,
            include_frames=True,
        )
        print(
            f"preprocess_video: frames={prep.frame_count}, bucket={prep.vit_bucket} "
            f"({prep.frame_width}x{prep.frame_height}), est_tokens={prep.estimated_video_tokens}, "
            f"timestamps={prep.timestamps_s}, timings={prep.timings}"
        )
        assert prep.frames is not None and len(prep.frames) == prep.frame_count
        print("decoded RGB frame bytes per frame:", len(prep.frames[0]))

        full_opts = {"sampling": "fps", "fps": 1.0, "max_frames": 4}
        full_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": VIDEO_PATH},
                    {"type": "text", "text": FULL_PROMPT},
                ],
            }
        ]
        plan = model.count_tokens(full_messages, video_options=full_opts)
        print("count_tokens (full video):", dict(plan))

        # 3. Full-video understanding
        with DynamicCache() as cache:
            full_result = model.generate(
                full_messages,
                past_key_values=cache,
                video_options=full_opts,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                top_k=64,
            )
            print("Full video answer:", full_result.text)
            print("finish_reason:", full_result.finish_reason)
            print("statistics:", full_result.statistics)

        # 4. Sliced-clip understanding ([start_s, end_s])
        slice_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": VIDEO_PATH},
                    {"type": "text", "text": SLICE_PROMPT},
                ],
            }
        ]
        slice_result = model.generate(
            slice_messages,
            video_options=slice_opts,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
        )
        print("Sliced clip answer:", slice_result.text)
        print("video_preprocess_ms:", slice_result.statistics.get("video_preprocess_ms"))


if __name__ == "__main__":
    main()
