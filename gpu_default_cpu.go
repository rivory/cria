//go:build !(darwin && metal)

package cria

// gpuOffloadByDefault: a CPU-only build has no GPU to offload to, so llama.cpp's default is kept.
const gpuOffloadByDefault = true
