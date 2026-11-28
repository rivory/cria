# cria

Low-level Go bindings for [llama.cpp](https://github.com/ggml-org/llama.cpp), via cgo.

cria is **only** the C++ ↔ Go interface: loading models, tokenizing, decoding, sampling. It deliberately has no opinion on prompts, chat templates, context management or agents. Higher-level helpers will live in a separate library built on top of this one.

llama.cpp is vendored as a git submodule (pinned), so no external installs are required.

## Build requirements

- Go 1.24+
- CGO enabled
- C++17 compiler and CMake

## Build

```
git submodule update --init --recursive
make llama   # builds the llama.cpp static libraries
make go      # builds the Go package
make test
```

## Status

Early work in progress; the API is unstable.
