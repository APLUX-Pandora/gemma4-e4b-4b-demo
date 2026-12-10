#!/usr/bin/env sh
set -eu
curl -sS http://127.0.0.1:7860/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Gemma4-E4B-4B",
    "messages": [{"role": "user", "content": "Explain in two sentences why on-device NPU inference improves privacy and latency."}],
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64
  }'
echo
