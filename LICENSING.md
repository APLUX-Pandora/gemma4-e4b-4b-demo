# Licensing

This repository contains both open-source and proprietary components:

- **Open-source components (Apache-2.0)**: Demo scripts, examples, OpenAI server integration, SDK Python bindings, `pandora-runtime` and `pandora-openai` wheels, Gemma4-E4B-4B base model weights and tokenizer, Hugging Face `tokenizers` / `tokenizers-cpp`, and statically linked OpenSSL. See [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).
- **Open-source components (MIT / MIT-0 / Public Domain)**: `nlohmann/json` (Copyright (c) 2013-2025 Niels Lohmann; [LICENSES/MIT-nlohmann-json.txt](LICENSES/MIT-nlohmann-json.txt)), `stb_image` (Copyright (c) 2017 Sean Barrett; [LICENSES/MIT-stb-image.txt](LICENSES/MIT-stb-image.txt)), and `dr_libs` (`dr_wav`, `dr_flac`, `dr_mp3`, David Reid, statically linked; [LICENSES/dr_libs-LICENSE](LICENSES/dr_libs-LICENSE)).
- **Open-source components (LGPL-2.1-or-later)**: Bundled minimal pure-LGPL FFmpeg 6.1.2 shared libraries (`libavutil.so.58`, `libswscale.so.7`, `libavcodec.so.60`, `libavformat.so.60`) under `sdk/lib/ffmpeg/`, loaded dynamically at runtime via `dlopen()` and replaceable in-place or via `PANDORA_VIDEO_FFMPEG_DIR`. See [LICENSES/LGPL-2.1.txt](LICENSES/LGPL-2.1.txt) and [sdk/lib/ffmpeg/NOTICE.txt](sdk/lib/ffmpeg/NOTICE.txt).
- **Proprietary components**: Prebuilt native SDK binaries (`sdk/lib/libpandora_gemma4_e4b.so*`) and encrypted model packages are governed by the Pandora Model SDK License. See [LICENSES/Pandora-Model-SDK.en.txt](LICENSES/Pandora-Model-SDK.en.txt).
- **Third-party runtime libraries**: Qualcomm QNN Runtime libraries under `sdk/lib/qnn248/` are subject to their accompanying notices in [sdk/lib/qnn248/QNN_NOTICE.txt](sdk/lib/qnn248/QNN_NOTICE.txt).

See [NOTICE](NOTICE) and [sdk/NOTICE](sdk/NOTICE) for full copyright and third-party license notices.
