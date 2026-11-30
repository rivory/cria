package cria

/*
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include "llama.h"

// Implemented in cria_callbacks.c; forward llama.cpp callbacks to the Go functions below.
bool cria_abort_trampoline(void *data);
bool cria_progress_trampoline(float progress, void *data);
*/
import "C"

import (
	"runtime/cgo"
	"unsafe"
)

// callback is the Go side of a llama.cpp callback. C only ever sees a pointer to a C cell holding
// the cgo.Handle of this value, so no Go pointer is stored in C memory.
type callback struct {
	abort    func() bool
	progress func(float32) bool

	stopped  bool // the callback asked llama.cpp to stop
	panicked bool
	panicVal any
}

// handleCell allocates the C cell that carries h to a trampoline; free it with C.free.
func handleCell(h cgo.Handle) *C.uintptr_t {
	cell := (*C.uintptr_t)(C.malloc(C.size_t(unsafe.Sizeof(C.uintptr_t(0)))))
	*cell = C.uintptr_t(h)
	return cell
}

// rethrow re-raises a panic that happened inside a callback, after the C call that triggered it
// has returned: a panic must not unwind through C frames, so the callback recovers it, stops
// llama.cpp, and the caller panics again with the original value.
func (cb *callback) rethrow() {
	if cb != nil && cb.panicked {
		panic(cb.panicVal)
	}
}

//export criaGoAbort
func criaGoAbort(h C.uintptr_t) (stop C.bool) {
	cb := cgo.Handle(h).Value().(*callback)
	defer func() {
		if r := recover(); r != nil {
			cb.panicked, cb.panicVal, cb.stopped = true, r, true
			stop = true
		}
	}()
	if cb.abort() {
		cb.stopped = true
		return true
	}
	return false
}

//export criaGoProgress
func criaGoProgress(progress C.float, h C.uintptr_t) (keepGoing C.bool) {
	cb := cgo.Handle(h).Value().(*callback)
	defer func() {
		if r := recover(); r != nil {
			cb.panicked, cb.panicVal, cb.stopped = true, r, true
			keepGoing = false
		}
	}()
	if cb.progress(float32(progress)) {
		return true
	}
	cb.stopped = true
	return false
}

// SetAbortCallback installs fn (llama_set_abort_callback): llama.cpp calls it during Decode and
// Encode, after every compute-graph node, and stops the computation when it returns true, making
// the call return ErrAborted. Use it for cancellation, for example
//
//	ctx.SetAbortCallback(func() bool { return goCtx.Err() != nil })
//
// fn runs on the goroutine's thread that called Decode, so it needs no locking against the
// Context, but it must be fast. A panic in fn aborts the computation and is re-raised from
// Decode. Passing nil removes the callback. llama.cpp only honors it for CPU execution. After an
// abort the tokens of the interrupted batch that were already processed stay in the KV cache:
// inspect Memory.SeqPosMax and remove what you do not want with Memory.SeqRm.
func (c *Context) SetAbortCallback(fn func() bool) error {
	if err := c.check(); err != nil {
		return err
	}
	c.releaseAbort()
	if fn == nil {
		C.llama_set_abort_callback(c.ptr, nil, nil)
		return nil
	}
	c.abort = &callback{abort: fn}
	c.abortHandle = cgo.NewHandle(c.abort)
	c.abortCell = handleCell(c.abortHandle)
	C.llama_set_abort_callback(c.ptr, C.ggml_abort_callback(C.cria_abort_trampoline), unsafe.Pointer(c.abortCell))
	return nil
}

// releaseAbort drops the Go side of the abort callback. The caller must have detached it from
// llama.cpp (or be about to free the context).
func (c *Context) releaseAbort() {
	if c.abortCell != nil {
		C.free(unsafe.Pointer(c.abortCell))
		c.abortCell = nil
		c.abortHandle.Delete()
	}
	c.abort = nil
}
