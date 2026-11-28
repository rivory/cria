# cria

Low-level Go bindings for [llama.cpp](https://github.com/ggml-org/llama.cpp), via cgo.

cria is **only** the C++ ↔ Go interface: loading models, tokenizing, decoding, sampling. It deliberately has no opinion on prompts, chat templates, context management or agents. Higher-level helpers will live in a separate library built on top of this one.

llama.cpp is vendored (pinned in `VERSION`, trimmed to the CPU backend) under `internal/llamacpp` and compiled by cgo, so `go get` is all you need: no cmake, no submodule, no Makefile. The first build is slow (several minutes); Go caches it afterwards.

## Install

```
go get github.com/rivory/cria
```

Requirements: Go 1.24+, CGO enabled, a C11/C++17 compiler. Supported: macOS (Intel, Apple Silicon) and Linux x86_64. x86 builds require AVX2/FMA/F16C (Haswell or newer). CPU only for now.

## Maintainers

`scripts/vendor.sh` regenerates `internal/llamacpp` from the tag in `VERSION` (fetched from upstream into `~/.cache/cria`). To bump llama.cpp, edit `VERSION`, run the script, and commit.

## Status

Early work in progress; the API is unstable.
