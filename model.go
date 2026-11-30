package cria

/*
#include <stdbool.h>
#include <stdlib.h>
#include "llama.h"

bool cria_progress_trampoline(float progress, void *data); // cria_callbacks.c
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
}

// DefaultModelParams returns llama_model_default_params.
func DefaultModelParams() ModelParams {
	c := C.llama_model_default_params()
	return ModelParams{
		NGPULayers:    int32(c.n_gpu_layers),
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
	ensureBackend()
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))

	cparams := params.toC()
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

	ptr := C.llama_model_load_from_file(cpath, cparams)
	cb.rethrow()
	if ptr == nil {
		if cb != nil && cb.stopped {
			return nil, fmt.Errorf("%w: %s", ErrAborted, path)
		}
		return nil, fmt.Errorf("%w: %s", ErrModelLoad, path)
	}
	liveModels.Add(1)
	return &Model{ptr: ptr}, nil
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
