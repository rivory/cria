package cria

/*
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include "llama.h"

bool cria_progress_trampoline(float progress, void *data); // cria_callbacks.c

// Fills one metadata override. The value is a union, which Go cannot write directly. Returns false
// when the key or a string value does not fit the fixed-size buffers.
static bool cria_kv_override(struct llama_model_kv_override * o, int tag, const char * key,
        int64_t i, double f, bool b, const char * str) {
    if (strlen(key) >= sizeof(o->key)) {
        return false;
    }
    strcpy(o->key, key);
    o->tag = (enum llama_model_kv_override_type) tag;
    switch (o->tag) {
        case LLAMA_KV_OVERRIDE_TYPE_INT:   o->val_i64  = i; break;
        case LLAMA_KV_OVERRIDE_TYPE_FLOAT: o->val_f64  = f; break;
        case LLAMA_KV_OVERRIDE_TYPE_BOOL:  o->val_bool = b; break;
        case LLAMA_KV_OVERRIDE_TYPE_STR:
            if (strlen(str) >= sizeof(o->val_str)) {
                return false;
            }
            strcpy(o->val_str, str);
            break;
    }
    return true;
}
*/
import "C"

import (
	"fmt"
	"runtime/cgo"
	"strconv"
	"sync"
	"sync/atomic"
	"unsafe"
)

// LoadMode selects how model weights are loaded (llama_load_mode).
type LoadMode int

const (
	LoadModeAuto      LoadMode = C.LLAMA_LOAD_MODE_AUTO
	LoadModeNone      LoadMode = C.LLAMA_LOAD_MODE_NONE
	LoadModeMmap      LoadMode = C.LLAMA_LOAD_MODE_MMAP
	LoadModeMlock     LoadMode = C.LLAMA_LOAD_MODE_MLOCK
	LoadModeMmapMlock LoadMode = C.LLAMA_LOAD_MODE_MMAP_MLOCK
	LoadModeDirectIO  LoadMode = C.LLAMA_LOAD_MODE_DIRECT_IO
)

var loadModes = []LoadMode{LoadModeAuto, LoadModeNone, LoadModeMmap, LoadModeMlock, LoadModeMmapMlock, LoadModeDirectIO}

// String returns the mode's name, e.g. "mmap" (llama_load_mode_name). llama.cpp aborts on an
// unknown value, so those are rendered as "LoadMode(n)" without calling it.
func (m LoadMode) String() string {
	for _, known := range loadModes {
		if m == known {
			return C.GoString(C.llama_load_mode_name(C.enum_llama_load_mode(m)))
		}
	}
	return "LoadMode(" + strconv.Itoa(int(m)) + ")"
}

// ParseLoadMode converts a name such as "mmap" or "mmap+mlock" to a LoadMode
// (llama_load_mode_from_str). llama.cpp aborts on an unknown name, so the name is checked first
// and an unknown one returns ErrInvalidArgument.
func ParseLoadMode(s string) (LoadMode, error) {
	for _, known := range loadModes {
		if known.String() != s {
			continue
		}
		cs := C.CString(s)
		defer C.free(unsafe.Pointer(cs))
		return LoadMode(C.llama_load_mode_from_str(cs)), nil
	}
	return LoadModeAuto, ErrInvalidArgument
}

// SplitMode selects how a model is split across GPUs (llama_split_mode).
type SplitMode int

const (
	SplitModeNone   SplitMode = C.LLAMA_SPLIT_MODE_NONE
	SplitModeLayer  SplitMode = C.LLAMA_SPLIT_MODE_LAYER
	SplitModeRow    SplitMode = C.LLAMA_SPLIT_MODE_ROW
	SplitModeTensor SplitMode = C.LLAMA_SPLIT_MODE_TENSOR
)

// ModelParams mirrors the commonly used fields of llama_model_params. Start from
// DefaultModelParams and change what you need; fields not listed here keep llama.cpp's defaults.
type ModelParams struct {
	NGPULayers    int32 // layers to offload to the GPU, negative = all
	SplitMode     SplitMode
	MainGPU       int32
	LoadMode      LoadMode
	VocabOnly     bool // load only the vocabulary, no weights
	CheckTensors  bool // validate tensor data
	UseExtraBufts bool // use extra buffer types (weight repacking)
	NoHost        bool // bypass host buffer
	NoAlloc       bool // only load metadata

	// Progress, when set, is called while the model loads with a value from 0 to 1
	// (llama_progress_callback). Return false to cancel the load, which then fails with
	// ErrAborted. It runs on the goroutine that called LoadModel; a panic in it cancels the load
	// and is re-raised from LoadModel.
	Progress func(progress float32) bool

	// KVOverrides replace values of the model's GGUF metadata while it loads (kv_overrides), for
	// example to change the context length or turn the BOS token off. Value must be an int, int64,
	// float32, float64, bool or string; a key or string longer than 127 bytes, or another type, makes
	// the load fail with ErrInvalidArgument. llama.cpp only applies an override to a key it reads, and
	// with the type it expects: a mismatch is ignored with a warning.
	KVOverrides []KVOverride

	// TensorSplit is the proportion of the model to put on each GPU (tensor_split), at most
	// MaxDevices values. It has no effect on a CPU-only build.
	TensorSplit []float32
}

// KVOverride overrides one GGUF metadata value when loading a model.
type KVOverride struct {
	Key   string
	Value any // int, int64, float32, float64, bool or string
}

// DefaultModelParams returns llama_model_default_params.
func DefaultModelParams() ModelParams {
	c := C.llama_model_default_params()
	layers := int32(c.n_gpu_layers)
	if !gpuOffloadByDefault {
		layers = 0
	}
	return ModelParams{
		NGPULayers:    layers,
		SplitMode:     SplitMode(c.split_mode),
		MainGPU:       int32(c.main_gpu),
		LoadMode:      LoadMode(c.load_mode),
		VocabOnly:     bool(c.vocab_only),
		CheckTensors:  bool(c.check_tensors),
		UseExtraBufts: bool(c.use_extra_bufts),
		NoHost:        bool(c.no_host),
		NoAlloc:       bool(c.no_alloc),
	}
}

func (p ModelParams) toC() C.struct_llama_model_params {
	c := C.llama_model_default_params()
	c.n_gpu_layers = C.int32_t(p.NGPULayers)
	c.split_mode = C.enum_llama_split_mode(p.SplitMode)
	c.main_gpu = C.int32_t(p.MainGPU)
	c.load_mode = C.enum_llama_load_mode(p.LoadMode)
	c.vocab_only = C.bool(p.VocabOnly)
	c.check_tensors = C.bool(p.CheckTensors)
	c.use_extra_bufts = C.bool(p.UseExtraBufts)
	c.no_host = C.bool(p.NoHost)
	c.no_alloc = C.bool(p.NoAlloc)
	return c
}

var (
	backendMu sync.Mutex
	backendUp bool
)

// ensureBackend initializes the llama.cpp backend once, unless the caller already did.
func ensureBackend() {
	backendMu.Lock()
	defer backendMu.Unlock()
	if !backendUp {
		C.llama_backend_init()
		backendUp = true
	}
}

// Model owns loaded model weights (llama_model). Close it when done, after its contexts.
type Model struct {
	ptr      *C.struct_llama_model
	closed   atomic.Bool
	contexts atomic.Int32 // open contexts created from this model
	adapters []*Adapter   // LoRA adapters loaded for this model, freed with it
}

// LoadModel loads a GGUF model from path (llama_model_load_from_file). It initializes the
// backend if BackendInit was not called.
func LoadModel(path string, params ModelParams) (*Model, error) {
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	return loadModel(path, params, func(cp C.struct_llama_model_params) *C.struct_llama_model {
		return C.llama_model_load_from_file(cpath, cp)
	})
}

// LoadModelFromSplits loads a model stored in several GGUF files (llama_model_load_from_splits),
// whatever their names. paths must list every split, in order. A model whose files are named
// <name>-00001-of-00003.gguf can also be loaded by giving LoadModel the first one: llama.cpp finds
// the others itself.
func LoadModelFromSplits(paths []string, params ModelParams) (*Model, error) {
	if len(paths) == 0 {
		return nil, ErrInvalidArgument
	}
	for _, p := range paths {
		if p == "" {
			return nil, ErrInvalidArgument
		}
	}
	cpaths, free := cStringArray(paths)
	defer free()
	return loadModel(paths[0], params, func(cp C.struct_llama_model_params) *C.struct_llama_model {
		return C.llama_model_load_from_splits(cpaths, C.size_t(len(paths)), cp)
	})
}

// loadModel applies params (progress callback, KV overrides, tensor split) around one of the
// llama_model_load_* calls. The C memory those need only has to live until the call returns.
func loadModel(name string, params ModelParams, load func(C.struct_llama_model_params) *C.struct_llama_model) (*Model, error) {
	ensureBackend()
	cparams := params.toC()

	if n := len(params.KVOverrides); n > 0 {
		// a zeroed array one entry longer than needed: the empty key of the last entry ends the list
		size := C.size_t(n+1) * C.size_t(unsafe.Sizeof(C.struct_llama_model_kv_override{}))
		arr := C.calloc(1, size)
		defer C.free(arr)
		entries := unsafe.Slice((*C.struct_llama_model_kv_override)(arr), n+1)
		for i, o := range params.KVOverrides {
			if err := fillKVOverride(&entries[i], o); err != nil {
				return nil, err
			}
		}
		cparams.kv_overrides = (*C.struct_llama_model_kv_override)(arr)
	}

	if n := len(params.TensorSplit); n > 0 {
		if n > MaxDevices() {
			return nil, ErrInvalidArgument
		}
		// llama.cpp reads one value per device: pad to its maximum
		split := C.calloc(C.size_t(MaxDevices()), C.size_t(unsafe.Sizeof(C.float(0))))
		defer C.free(split)
		for i, v := range params.TensorSplit {
			if v < 0 || v != v { // negative or NaN
				return nil, ErrInvalidArgument
			}
			unsafe.Slice((*C.float)(split), MaxDevices())[i] = C.float(v)
		}
		cparams.tensor_split = (*C.float)(split)
	}

	var cb *callback
	if params.Progress != nil {
		cb = &callback{progress: params.Progress}
		h := cgo.NewHandle(cb)
		cell := handleCell(h)
		defer func() {
			C.free(unsafe.Pointer(cell))
			h.Delete()
		}()
		cparams.progress_callback = C.llama_progress_callback(C.cria_progress_trampoline)
		cparams.progress_callback_user_data = unsafe.Pointer(cell)
	}

	ptr := load(cparams)
	cb.rethrow()
	if ptr == nil {
		if cb != nil && cb.stopped {
			return nil, fmt.Errorf("%w: %s", ErrAborted, name)
		}
		return nil, fmt.Errorf("%w: %s", ErrModelLoad, name)
	}
	liveModels.Add(1)
	return &Model{ptr: ptr}, nil
}

// fillKVOverride converts one override into its C form, rejecting what the fixed-size C buffers
// cannot hold.
func fillKVOverride(dst *C.struct_llama_model_kv_override, o KVOverride) error {
	if o.Key == "" {
		return ErrInvalidArgument
	}
	ckey := C.CString(o.Key)
	defer C.free(unsafe.Pointer(ckey))
	var cstr *C.char
	tag := C.int(0)
	var i C.int64_t
	var f C.double
	var b C.bool
	switch v := o.Value.(type) {
	case int:
		i = C.int64_t(v)
	case int64:
		i = C.int64_t(v)
	case float32:
		tag, f = C.int(C.LLAMA_KV_OVERRIDE_TYPE_FLOAT), C.double(v)
	case float64:
		tag, f = C.int(C.LLAMA_KV_OVERRIDE_TYPE_FLOAT), C.double(v)
	case bool:
		tag, b = C.int(C.LLAMA_KV_OVERRIDE_TYPE_BOOL), C.bool(v)
	case string:
		tag = C.int(C.LLAMA_KV_OVERRIDE_TYPE_STR)
		cstr = C.CString(v)
		defer C.free(unsafe.Pointer(cstr))
	default:
		return ErrInvalidArgument
	}
	if cstr == nil {
		cstr = ckey // unused unless the tag is STR
	}
	if !bool(C.cria_kv_override(dst, tag, ckey, i, f, b, cstr)) {
		return ErrInvalidArgument
	}
	return nil
}

// SplitPath returns the file name of one part of a split model, <prefix>-00001-of-00004.gguf
// (llama_split_path). splitNo counts from 0, although the file name counts from 1: SplitPath(p, 0, 4)
// is "p-00001-of-00004.gguf". (llama.h's own example says otherwise; llama.cpp's code is what
// this follows.)
func SplitPath(prefix string, splitNo, splitCount int) (string, error) {
	if splitCount < 1 || splitNo < 0 || splitNo >= splitCount {
		return "", ErrInvalidArgument
	}
	cprefix := C.CString(prefix)
	defer C.free(unsafe.Pointer(cprefix))
	buf := make([]byte, len(prefix)+32)
	n := int(C.llama_split_path((*C.char)(unsafe.Pointer(&buf[0])), C.size_t(len(buf)), cprefix,
		C.int32_t(splitNo), C.int32_t(splitCount)))
	if n <= 0 {
		return "", ErrInvalidArgument
	}
	return string(buf[:n]), nil
}

// SplitPrefix extracts the prefix of a split file name if, and only if, the name is part
// splitNo (from 0) of splitCount (llama_split_prefix): SplitPrefix("p-00001-of-00004.gguf", 0, 4) is
// "p". The second result is false when the name does not match.
func SplitPrefix(path string, splitNo, splitCount int) (string, bool) {
	if splitCount < 1 || splitNo < 0 || splitNo >= splitCount {
		return "", false
	}
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	buf := make([]byte, len(path)+1)
	n := int(C.llama_split_prefix((*C.char)(unsafe.Pointer(&buf[0])), C.size_t(len(buf)), cpath,
		C.int32_t(splitNo), C.int32_t(splitCount)))
	if n <= 0 {
		return "", false
	}
	return string(buf[:n]), true
}

// NumaStrategy selects how llama.cpp spreads work over NUMA nodes (ggml_numa_strategy).
type NumaStrategy int

const (
	NumaDisabled   NumaStrategy = C.GGML_NUMA_STRATEGY_DISABLED
	NumaDistribute NumaStrategy = C.GGML_NUMA_STRATEGY_DISTRIBUTE
	NumaIsolate    NumaStrategy = C.GGML_NUMA_STRATEGY_ISOLATE
	NumaNumactl    NumaStrategy = C.GGML_NUMA_STRATEGY_NUMACTL
	NumaMirror     NumaStrategy = C.GGML_NUMA_STRATEGY_MIRROR
)

// NUMAInit enables NUMA optimizations (llama_numa_init). Call it once, before loading a model; it
// only matters on a multi-node Linux machine and does nothing elsewhere. A value that is not one of
// the Numa* constants returns ErrInvalidArgument.
func NUMAInit(strategy NumaStrategy) error {
	switch strategy {
	case NumaDisabled, NumaDistribute, NumaIsolate, NumaNumactl, NumaMirror:
	default:
		return ErrInvalidArgument
	}
	C.llama_numa_init(C.enum_ggml_numa_strategy(strategy))
	return nil
}

// Close frees the model (llama_model_free). It returns ErrInUse, and frees nothing, while
// contexts created from the model are still open. Closing twice is a no-op.
func (m *Model) Close() error {
	if m == nil || m.closed.Load() {
		return nil
	}
	if m.contexts.Load() > 0 {
		return ErrInUse
	}
	if !m.closed.CompareAndSwap(false, true) {
		return nil
	}
	C.llama_model_free(m.ptr) // also frees adapters that are still loaded
	m.ptr = nil
	for _, a := range m.adapters {
		if a.closed.CompareAndSwap(false, true) {
			a.ptr = nil
			liveAdapters.Add(-1)
		}
	}
	m.adapters = nil
	liveModels.Add(-1)
	return nil
}

// live reports whether the model is open. Getters return a zero value on a closed Model instead
// of passing a freed pointer to llama.cpp.
func (m *Model) live() bool { return m != nil && !m.closed.Load() }

func (m *Model) check() error {
	if m == nil || m.closed.Load() {
		return ErrClosed
	}
	return nil
}

// NCtxTrain is the context size the model was trained with.
func (m *Model) NCtxTrain() int {
	if !m.live() {
		return 0
	}
	return int(C.llama_model_n_ctx_train(m.ptr))
}

// NEmbd is the embedding size.
func (m *Model) NEmbd() int {
	if !m.live() {
		return 0
	}
	return int(C.llama_model_n_embd(m.ptr))
}

// NLayer is the number of layers.
func (m *Model) NLayer() int {
	if !m.live() {
		return 0
	}
	return int(C.llama_model_n_layer(m.ptr))
}

// NHead is the number of attention heads.
func (m *Model) NHead() int {
	if !m.live() {
		return 0
	}
	return int(C.llama_model_n_head(m.ptr))
}

// NHeadKV is the number of key/value heads.
func (m *Model) NHeadKV() int {
	if !m.live() {
		return 0
	}
	return int(C.llama_model_n_head_kv(m.ptr))
}

// NParams is the total number of parameters.
func (m *Model) NParams() uint64 {
	if !m.live() {
		return 0
	}
	return uint64(C.llama_model_n_params(m.ptr))
}

// Size is the total size of the model tensors in bytes.
func (m *Model) Size() uint64 {
	if !m.live() {
		return 0
	}
	return uint64(C.llama_model_size(m.ptr))
}

// HasEncoder reports whether the model has an encoder.
func (m *Model) HasEncoder() bool {
	if !m.live() {
		return false
	}
	return bool(C.llama_model_has_encoder(m.ptr))
}

// HasDecoder reports whether the model has a decoder.
func (m *Model) HasDecoder() bool {
	if !m.live() {
		return false
	}
	return bool(C.llama_model_has_decoder(m.ptr))
}

// IsRecurrent reports whether the model is recurrent (e.g. Mamba, RWKV).
func (m *Model) IsRecurrent() bool {
	if !m.live() {
		return false
	}
	return bool(C.llama_model_is_recurrent(m.ptr))
}

// Desc returns a short description of the model, e.g. "llama 260K F32" (llama_model_desc).
func (m *Model) Desc() string {
	if !m.live() {
		return ""
	}
	buf := make([]byte, 256)
	n := int(C.llama_model_desc(m.ptr, (*C.char)(unsafe.Pointer(&buf[0])), C.size_t(len(buf))))
	if n < 0 {
		return ""
	}
	if n > len(buf) {
		n = len(buf)
	}
	return string(buf[:n])
}
