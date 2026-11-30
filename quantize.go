package cria

/*
#include <stdbool.h>
#include <stdlib.h>
#include "llama.h"

// Exception-safe wrappers from internal/shim, and the abort trampoline from cria_callbacks.c.
int cria_model_quantize(const char * fname_inp, const char * fname_out, const llama_model_quantize_params * params);
int cria_model_save_to_file(const struct llama_model * model, const char * path_model);
bool cria_abort_trampoline(void * data);
*/
import "C"

import (
	"fmt"
	"os"
	"runtime/cgo"
	"strings"
	"unsafe"
)

// QuantizeParams controls Quantize. It exposes the commonly used options of
// llama_model_quantize_params; the importance matrix, activation statistics, per-tensor type
// overrides, layer pruning and the target-size options are not bound.
type QuantizeParams struct {
	// NThreads is the number of threads to quantize with; 0 or less uses every core.
	NThreads int
	// FType is the file type to quantize to, such as FTypeMostlyQ80 or FTypeMostlyQ4KM. It must be
	// one of the FType constants (not FTypeGuessed), even with OnlyCopy.
	FType FType
	// OutputTensorType and TokenEmbeddingType force the type of those tensors; TensorTypeDefault
	// lets llama.cpp choose from FType.
	OutputTensorType     TensorType
	TokenEmbeddingType   TensorType
	AllowRequantize      bool // quantize tensors that are not f32 or f16 already
	QuantizeOutputTensor bool // quantize output.weight too
	OnlyCopy             bool // copy the tensors unchanged: FType, AllowRequantize and QuantizeOutputTensor are ignored
	Pure                 bool // quantize every tensor to the file type's own type, without mixing in other types
	KeepSplit            bool // write the same number of split files as the input
	DryRun               bool // work out and report the size of the result without writing it
	// KVOverrides replace metadata of the output file.
	KVOverrides []KVOverride
	// Abort, when set, is polled while quantizing; returning true stops it and Quantize returns
	// ErrAborted. A panic in it stops the work and is re-raised from Quantize.
	Abort func() bool
}

// DefaultQuantizeParams returns llama_model_quantize_default_params.
func DefaultQuantizeParams() QuantizeParams {
	c := C.llama_model_quantize_default_params()
	return QuantizeParams{
		NThreads:             int(c.nthread),
		FType:                FType(c.ftype),
		OutputTensorType:     TensorType(c.output_tensor_type),
		TokenEmbeddingType:   TensorType(c.token_embedding_type),
		AllowRequantize:      bool(c.allow_requantize),
		QuantizeOutputTensor: bool(c.quantize_output_tensor),
		OnlyCopy:             bool(c.only_copy),
		Pure:                 bool(c.pure),
		KeepSplit:            bool(c.keep_split),
		DryRun:               bool(c.dry_run),
	}
}

// validFType reports whether f is a file type llama.cpp knows: its name function answers "unknown,
// may not work" for anything else, and the "guessed" flag is only ever set on loaded models.
func validFType(f FType) bool {
	return f >= 0 && f&FTypeGuessed == 0 && !strings.HasPrefix(f.String(), "unknown")
}

// Quantize converts the GGUF model at inPath into a smaller one at outPath (llama_model_quantize).
// inPath may be the first part of a split model. It returns ErrQuantize when llama.cpp fails (a
// missing or unusable input, an output it cannot write, parameters it refuses), ErrAborted when
// params.Abort stopped it, and ErrInvalidArgument for a file type or tensor type that does not
// exist. When it fails or is aborted and outPath did not exist before, the partial file llama.cpp
// leaves behind is removed; a file that already existed is never deleted. llama.cpp explains
// failures through the logger. Quantizing is CPU-heavy; for a large model
// run it on its own goroutine and use Abort to cancel.
func Quantize(inPath, outPath string, params QuantizeParams) error {
	if inPath == "" || outPath == "" {
		return ErrInvalidArgument
	}
	if !validFType(params.FType) {
		return ErrInvalidArgument
	}
	for _, tt := range []TensorType{params.OutputTensorType, params.TokenEmbeddingType} {
		if tt < 0 || tt > TensorTypeDefault {
			return ErrInvalidArgument
		}
	}
	ensureBackend()
	cp := C.llama_model_quantize_default_params()
	cp.nthread = C.int32_t(params.NThreads)
	cp.ftype = C.enum_llama_ftype(params.FType)
	cp.output_tensor_type = C.enum_ggml_type(params.OutputTensorType)
	cp.token_embedding_type = C.enum_ggml_type(params.TokenEmbeddingType)
	cp.allow_requantize = C.bool(params.AllowRequantize)
	cp.quantize_output_tensor = C.bool(params.QuantizeOutputTensor)
	cp.only_copy = C.bool(params.OnlyCopy)
	cp.pure = C.bool(params.Pure)
	cp.keep_split = C.bool(params.KeepSplit)
	cp.dry_run = C.bool(params.DryRun)

	if n := len(params.KVOverrides); n > 0 {
		size := C.size_t(n+1) * C.size_t(unsafe.Sizeof(C.struct_llama_model_kv_override{}))
		arr := C.calloc(1, size)
		defer C.free(arr)
		entries := unsafe.Slice((*C.struct_llama_model_kv_override)(arr), n+1)
		for i, o := range params.KVOverrides {
			if err := fillKVOverride(&entries[i], o); err != nil {
				return err
			}
		}
		cp.kv_overrides = (*C.struct_llama_model_kv_override)(arr)
	}

	var cb *callback
	if params.Abort != nil {
		cb = &callback{abort: params.Abort}
		h := cgo.NewHandle(cb)
		cell := handleCell(h)
		defer func() {
			C.free(unsafe.Pointer(cell))
			h.Delete()
		}()
		cp.abort_callback = C.ggml_abort_callback(C.cria_abort_trampoline)
		cp.abort_callback_data = unsafe.Pointer(cell)
	}

	cin, cout := C.CString(inPath), C.CString(outPath)
	defer C.free(unsafe.Pointer(cin))
	defer C.free(unsafe.Pointer(cout))
	_, statErr := os.Stat(outPath)
	existed := statErr == nil
	code := int(C.cria_model_quantize(cin, cout, &cp))
	if code != 0 || (cb != nil && cb.panicked) {
		// llama.cpp leaves the half-written output behind: a truncated file that looks like a model.
		// Remove it, but only when this call created it.
		if !existed {
			_ = os.Remove(outPath)
		}
	}
	cb.rethrow()
	if code != 0 {
		if cb != nil && cb.stopped {
			return fmt.Errorf("%w: %s", ErrAborted, inPath)
		}
		return fmt.Errorf("%w: %s", ErrQuantize, inPath)
	}
	return nil
}

// SaveToFile writes the loaded model, as it is in memory, to a GGUF file (llama_model_save_to_file).
// llama.cpp reports no status, so the result is checked by looking at the file: ErrSave means
// nothing usable was written.
func (m *Model) SaveToFile(path string) error {
	if err := m.check(); err != nil {
		return err
	}
	if path == "" {
		return ErrInvalidArgument
	}
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	if C.cria_model_save_to_file(m.ptr, cpath) != 0 {
		return ErrSave
	}
	if info, err := os.Stat(path); err != nil || info.Size() == 0 {
		return ErrSave
	}
	return nil
}
