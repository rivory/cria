#!/usr/bin/env bash
# Print the newest llama.cpp release tag (bNNNN). llama.cpp has no "stable" channel: every build
# is a tag, so the newest tag is the latest release.
set -euo pipefail
git ls-remote --tags --refs https://github.com/ggml-org/llama.cpp \
  | sed 's#.*/##' | grep -E '^b[0-9]+$' | sort -V | tail -1
