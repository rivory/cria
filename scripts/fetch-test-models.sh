#!/usr/bin/env bash
# Download the small GGUF models used by the tests into ./models (gitignored).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
fetch() { # name url
  [ -s "models/$1" ] || curl -fsSL --retry 3 -o "models/$1" "$2"
}
# 1.2 MB Llama-architecture test model published by the llama.cpp maintainers.
fetch stories260K-f32.gguf \
  https://huggingface.co/ggml-org/test-model-stories260K/resolve/main/stories260K-f32.gguf
