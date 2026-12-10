# Model setup

## Device requirements

- A compatible Linux device with Aidlux LMS (`sudo lms check` returns true), drivers, DSP firmware and BSP/FastRPC support.
- Python 3.10–3.12 in the Demo environment (see [Install](../README.md#1-install)).
- The SDK includes its QNN runtime libraries. Do not install QNN separately or set QNN paths.

## Targets

Pick the folder for your device's SoC:

| SoC | Target folder |
| --- | --- |
| QCS8550 | `qcs8550_qnn248` |
| QCS9075 | `qcs9075_qnn248` |
| QCS8625 | `qcs8625_qnn248` |
| QCS8275 | `qcs8275_qnn248` |

## Download

From the Demo root, in the activated environment, download the shared resources once and then one target:

```bash
hf download APLUX-Pandora/Gemma4-E4B-4B --local-dir models --exclude "targets/*" --exclude "media/*" --exclude README.md --exclude .gitattributes
hf download APLUX-Pandora/Gemma4-E4B-4B --local-dir models --include "targets/<target-folder>/*"
```

Run `hf auth login` first if the repository is private. Keep one target per model folder: to switch devices, move the old `targets/` folder out or download into a new folder.

## Folder layout

After the download, `models/` looks like this:

```text
models/
├── models.json
├── SHA256SUMS
├── tokenizer.json
├── embedding.bin
├── perlayer_embedding.bin
├── vision_pos/
└── targets/
    └── qcs8550_qnn248/
        ├── decoder_1_of_2.bin.aidem
        ├── decoder_2_of_2.bin.aidem
        ├── vision.bin.aidem
        └── audio.bin.aidem
```

The SDK reads `models.json`, checks that the shared resources and one complete target are present, and reports what is missing. `hf download` verifies each large file's checksum.

## Troubleshooting

| Message or symptom | What to do |
| --- | --- |
| `no complete model target found for device SoC` | Download the matching target folder from the Targets table above. |
| Authorization / LMS error on load | Run `sudo lms check` and verify device activation returns `true`. |
| Port 7860 already in use | Pass `--port <free-port>` to `sh openai/start.sh`. |
