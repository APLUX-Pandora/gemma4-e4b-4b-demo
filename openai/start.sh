#!/usr/bin/env sh
# Start the Gemma4-E4B-4B OpenAI-compatible HTTP server and Web UI.
# Usage:
#   sh openai/start.sh [--model-dir models] [--host 0.0.0.0] [--port 7860]
#                      [--max-concurrency 1] [--max-tokens 0] [--no-async-init] [--no-web]
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$SCRIPT_DIR/serve.py" "$@"
