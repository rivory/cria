package cria

// #include "llama.h"
import "C"

// BackendInit initializes the llama.cpp backend (llama_backend_init). Call it once before
// using the library and pair it with BackendFree.
func BackendInit() { C.llama_backend_init() }

// BackendFree releases global backend state (llama_backend_free).
func BackendFree() { C.llama_backend_free() }

// Version returns the llama.cpp version string (llama_version).
func Version() string { return C.GoString(C.llama_version()) }

// SystemInfo describes the CPU features and backends compiled in (llama_print_system_info).
func SystemInfo() string { return C.GoString(C.llama_print_system_info()) }

// TimeUS returns the current time in microseconds (llama_time_us).
func TimeUS() int64 { return int64(C.llama_time_us()) }

// MaxDevices returns the maximum number of devices (llama_max_devices).
func MaxDevices() int { return int(C.llama_max_devices()) }

// SupportsMmap reports whether memory-mapped model files are supported (llama_supports_mmap).
func SupportsMmap() bool { return bool(C.llama_supports_mmap()) }

// SupportsMlock reports whether locking model memory is supported (llama_supports_mlock).
func SupportsMlock() bool { return bool(C.llama_supports_mlock()) }

// SupportsGPUOffload reports whether GPU offload is supported (llama_supports_gpu_offload).
func SupportsGPUOffload() bool { return bool(C.llama_supports_gpu_offload()) }

// SupportsRPC reports whether RPC backends are supported (llama_supports_rpc).
func SupportsRPC() bool { return bool(C.llama_supports_rpc()) }

// MaxParallelSequences is the maximum number of sequences a context supports (llama_max_parallel_sequences).
func MaxParallelSequences() int { return int(C.llama_max_parallel_sequences()) }

// MaxTensorBuftOverrides is the maximum number of tensor buffer type overrides (llama_max_tensor_buft_overrides).
func MaxTensorBuftOverrides() int { return int(C.llama_max_tensor_buft_overrides()) }
