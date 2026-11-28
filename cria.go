// Package cria is a thin Go binding of llama.cpp.
package cria

// #cgo CPPFLAGS: -I${SRCDIR}/internal/llamacpp/upstream/include -I${SRCDIR}/internal/llamacpp/upstream/ggml/include
// #include <stdlib.h>
// #include "llama.h"
import "C"

import (
	"errors"
	"unsafe"

	_ "github.com/rivory/cria/internal/llamacpp" // compiled llama.cpp
)

// Context owns a loaded model and its llama context. Call Close when done.
type Context struct {
	model *C.struct_llama_model
	ctx   *C.struct_llama_context
}

// Load loads the GGUF model at modelPath and creates a context.
func Load(modelPath string, threads int) (*Context, error) {
	cpath := C.CString(modelPath)
	defer C.free(unsafe.Pointer(cpath))

	C.llama_backend_init()

	model := C.llama_model_load_from_file(cpath, C.llama_model_default_params())
	if model == nil {
		return nil, errors.New("cria: failed to load model " + modelPath)
	}

	params := C.llama_context_default_params()
	params.n_threads = C.int32_t(threads)
	params.n_threads_batch = C.int32_t(threads)
	ctx := C.llama_init_from_model(model, params)
	if ctx == nil {
		C.llama_model_free(model)
		return nil, errors.New("cria: failed to create context")
	}
	return &Context{model: model, ctx: ctx}, nil
}

// Close frees the context and the model.
func (c *Context) Close() {
	if c.ctx != nil {
		C.llama_free(c.ctx)
		c.ctx = nil
	}
	if c.model != nil {
		C.llama_model_free(c.model)
		c.model = nil
	}
}
