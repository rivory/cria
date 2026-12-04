//go:build darwin && metal

package cria

import "runtime"

// gpuOffloadByDefault: with the Metal backend compiled in, offload all layers by default only on
// Apple Silicon. On an Intel Mac with an AMD GPU llama.cpp's own Metal build gives wrong results
// (NaN logits, verified against upstream's CMake build), so there the default stays on the CPU.
var gpuOffloadByDefault = runtime.GOARCH == "arm64"
