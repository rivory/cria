package llama

// #cgo CFLAGS: -O3 -I${SRCDIR}/llama.cpp/include -I${SRCDIR}/llama.cpp/ggml/include
// #cgo CXXFLAGS: -O3 -std=c++17 -I${SRCDIR}/llama.cpp/include -I${SRCDIR}/llama.cpp/ggml/include
// #cgo LDFLAGS: ${SRCDIR}/llama.cpp/build/src/libllama.a  ${SRCDIR}/llama.cpp/build/ggml/src/libggml.a ${SRCDIR}/llama.cpp/build/ggml/src/libggml-base.a ${SRCDIR}/llama.cpp/build/ggml/src/ggml-blas/libggml-blas.a ${SRCDIR}/llama.cpp/build/ggml/src/libggml-cpu.a ${SRCDIR}/llama.cpp/build/ggml/src/ggml-metal/libggml-metal.a -lm -framework Accelerate -framework Metal -framework Foundation -framework CoreFoundation
// #include <stdlib.h>
// #include <errno.h>
// #include "wrapper.h"
import "C"

import (
	"fmt"
	"unsafe"
)

type Context struct {
	ptr *C.llama_context
}

func Load(modelPath string, threads int) (*Context, error) {
	cpath := C.CString(modelPath)
	defer C.free(unsafe.Pointer(cpath))

	ctxPtr := C.llama_wrap_new(cpath, C.int(threads))
	if ctxPtr == nil {
		return nil, fmt.Errorf("failed to init llama")
	}

	return &Context{ptr: ctxPtr}, nil
}

func (c *Context) Tokenize() error { return nil }

func (c *Context) Eval() error { return nil }

// func (c *Context) Eval(tokens []int) error {
// 	if len(tokens) == 0 {
// 		return nil
// 	}
// 	ret := C.llama_wrap_eval(c.ptr, (*C.int)(unsafe.Pointer(&tokens[0])), C.int(len(tokens)))
// 	if ret != 0 {
// 		return fmt.Errorf("eval failed")
// 	}
// 	return nil
// }

// func (c *Context) Sample(temp, topP float32) int {
// 	return int(C.llama_wrap_sample(c.ptr, C.float(temp), C.float(topP)))
// }

func (c *Context) Close() {
	if c.ptr != nil {
		C.llama_wrap_free(c.ptr)
		c.ptr = nil
	}
}
