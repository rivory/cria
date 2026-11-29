# cria

Low-level Go bindings for [llama.cpp](https://github.com/ggml-org/llama.cpp), via cgo.

cria is **only** the C++ ↔ Go interface: loading models, tokenizing, decoding, sampling. It deliberately has no opinion on prompts, chat templates, context management or agents. Higher-level helpers will live in a separate library built on top of this one.

llama.cpp is vendored (pinned in `VERSION`, trimmed to the CPU backend) under `internal/llamacpp` and compiled by cgo, so `go get` is all you need: no cmake, no submodule, no Makefile. The first build is slow (several minutes); Go caches it afterwards.

## Install

```
go get github.com/rivory/cria
```

Requirements: Go 1.24+, CGO enabled, a C11/C++17 compiler. Supported: macOS (Intel, Apple Silicon) and Linux x86_64. x86 builds require AVX2/FMA/F16C (Haswell or newer). CPU only for now.

## Testing

Tests need a small GGUF model in `./models` (gitignored, never committed):

```
scripts/fetch-test-models.sh
go test ./...
```

Why this model: tests use [`ggml-org/test-model-stories260K`](https://huggingface.co/ggml-org/test-model-stories260K) (1.2 MB, Llama architecture). It is published by the llama.cpp maintainers for exactly this purpose, so it downloads in a second, loads fast and is stable. Its limits: f32 only (no quantized kernels) and no chat template.

Planned: a heavier integration test with [`SmolLM2-135M-Instruct` Q4_K_M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) (105 MB, Apache-2.0). It is quantized, so it exercises the AVX2 kernels, and it has a chat template. CI will cache the download.

## CI

`.github/workflows/ci.yml` runs on pushes to `main`, on pull requests (Linux only, unless the PR has the `full-ci` label) and on manual dispatch. `main` and `full-ci` runs use the full matrix: Linux x86_64, macOS Intel and macOS Apple Silicon. The compiled llama.cpp objects and the test model are cached, so the ~8 minute cold build only happens when `internal/llamacpp` changes. A separate job fails if the committed vendored tree differs from what `scripts/vendor.sh` produces.

## Maintainers

### Updating the vendored llama.cpp

The vendored copy in `internal/llamacpp` is generated. Never edit it by hand. To update it manually:

1. Pick a release tag from [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases). Every build is a tag named `bNNNN`; there is no separate "stable" channel. Newest tags: `git ls-remote --tags --refs https://github.com/ggml-org/llama.cpp | sed 's#.*/##' | grep -E '^b[0-9]+$' | sort -V | tail -3`
2. Put the tag in `VERSION` (one line, e.g. `b12826`).
3. Regenerate the vendored tree: `scripts/vendor.sh`. It shallow-fetches that tag into `~/.cache/cria/llama.cpp` (override with `CRIA_LLAMACPP_CACHE`), copies the CPU-backend allowlist, generates the version headers and the cgo stub files, and replaces `internal/llamacpp` atomically. It is idempotent: running it twice gives no diff.
4. Check the build and tests: `scripts/fetch-test-models.sh && go vet ./... && go test ./...`. The first build compiles all of llama.cpp and takes several minutes.
5. Review `git diff --stat`. If `internal/llamacpp/upstream/include/llama.h` changed, check whether any function cria binds was removed or changed, and fix the Go code. New upstream source files in the allowlisted directories are picked up automatically; new backends are not.
6. Commit `VERSION` and `internal/llamacpp` (a separate commit for the generated tree keeps reviews readable) and open a PR. Add the `full-ci` label to run the macOS Intel, macOS arm64 and Linux builds. The `vendor-drift` job fails if the committed tree differs from `scripts/vendor.sh` output.

If the build fails with a missing header or an undefined symbol, upstream probably added or moved a source file; adjust the allowlist in `scripts/vendor.sh`.

### Updating Go dependencies

```
go get -u ./...
go mod tidy
go vet ./... && go test ./...
```

Commit `go.mod` and `go.sum`. The only direct dependency today is `testify` (tests only).

## Status

Early work in progress; the API is unstable.
