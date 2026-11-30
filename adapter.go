package cria

// #include <stdlib.h>
// #include "llama.h"
import "C"

import (
	"sync/atomic"
	"unsafe"
)

// Adapter is a LoRA adapter loaded for a Model (llama_adapter_lora). It holds low-rank weight
// updates that change the model's behavior when applied to a Context with Context.SetAdapters,
// without reloading the model. An Adapter belongs to its Model: closing the Model frees it.
type Adapter struct {
	ptr    *C.struct_llama_adapter_lora
	model  *Model
	users  atomic.Int32 // contexts the adapter is currently set on
	closed atomic.Bool
}

// LoadAdapter loads a LoRA adapter GGUF file for this model (llama_adapter_lora_init). The adapter
// must have been made for the same architecture and tensor shapes (the same base model), or it
// returns ErrAdapterLoad; llama.cpp explains why through the logger.
func (m *Model) LoadAdapter(path string) (*Adapter, error) {
	if err := m.check(); err != nil {
		return nil, err
	}
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	ptr := C.llama_adapter_lora_init(m.ptr, cpath)
	if ptr == nil {
		return nil, ErrAdapterLoad
	}
	a := &Adapter{ptr: ptr, model: m}
	m.adapters = append(m.adapters, a)
	liveAdapters.Add(1)
	return a, nil
}

// live reports whether the adapter can be used: open, and its model open.
func (a *Adapter) live() bool { return a != nil && !a.closed.Load() && a.model.live() }

// Close frees the adapter (llama_adapter_lora_free). It returns ErrInUse, and frees nothing, while
// a context still has it set: call SetAdapters(nil, nil) on those first. Closing twice is a no-op.
// Adapters still open when the model closes are freed with it.
func (a *Adapter) Close() error {
	if a == nil || a.closed.Load() {
		return nil
	}
	if a.users.Load() > 0 {
		return ErrInUse
	}
	if !a.closed.CompareAndSwap(false, true) {
		return nil
	}
	if a.model.live() { // otherwise the model already freed it
		C.llama_adapter_lora_free(a.ptr)
	}
	a.ptr = nil
	liveAdapters.Add(-1)
	return nil
}

// Meta returns a metadata value of the adapter file as a string (llama_adapter_meta_val_str).
func (a *Adapter) Meta(key string) (string, bool) {
	if !a.live() {
		return "", false
	}
	ckey := C.CString(key)
	defer C.free(unsafe.Pointer(ckey))
	return readString(func(buf *C.char, size C.size_t) C.int32_t {
		return C.llama_adapter_meta_val_str(a.ptr, ckey, buf, size)
	})
}

// MetaCount is the number of metadata pairs (llama_adapter_meta_count).
func (a *Adapter) MetaCount() int {
	if !a.live() {
		return 0
	}
	return int(C.llama_adapter_meta_count(a.ptr))
}

// MetaKeyAt returns the i-th metadata key (llama_adapter_meta_key_by_index).
func (a *Adapter) MetaKeyAt(i int) (string, bool) {
	if !a.live() {
		return "", false
	}
	return readString(func(buf *C.char, size C.size_t) C.int32_t {
		return C.llama_adapter_meta_key_by_index(a.ptr, C.int32_t(i), buf, size)
	})
}

// MetaValueAt returns the i-th metadata value (llama_adapter_meta_val_str_by_index).
func (a *Adapter) MetaValueAt(i int) (string, bool) {
	if !a.live() {
		return "", false
	}
	return readString(func(buf *C.char, size C.size_t) C.int32_t {
		return C.llama_adapter_meta_val_str_by_index(a.ptr, C.int32_t(i), buf, size)
	})
}

// InvocationTokens returns the invocation sequence of an activated LoRA (aLoRA), the tokens that
// switch the adapter on; nil for an ordinary LoRA (llama_adapter_get_alora_*).
func (a *Adapter) InvocationTokens() []Token {
	if !a.live() {
		return nil
	}
	n := int(C.llama_adapter_get_alora_n_invocation_tokens(a.ptr))
	if n <= 0 {
		return nil
	}
	p := C.llama_adapter_get_alora_invocation_tokens(a.ptr)
	if p == nil {
		return nil
	}
	out := make([]Token, n)
	copy(out, unsafe.Slice((*Token)(unsafe.Pointer(p)), n))
	return out
}

// SetAdapters applies LoRA adapters to the context with a scale for each (llama_set_adapters_lora):
// 1 is the adapter as trained, 0 switches it off, larger values exaggerate it. It replaces the
// adapters set before; nil or empty clears them. llama.cpp only changes anything when the set
// differs from the current one. Every adapter must be open and loaded for the same Model as the
// context (anything else is ErrInvalidArgument: llama.cpp does not check this and would misread
// memory). The context keeps them in use: close the context, or clear them, before Adapter.Close.
func (c *Context) SetAdapters(adapters []*Adapter, scales []float32) error {
	if err := c.check(); err != nil {
		return err
	}
	if len(adapters) != len(scales) {
		return ErrInvalidArgument
	}
	ptrs := make([]*C.struct_llama_adapter_lora, len(adapters))
	for i, a := range adapters {
		if !a.live() {
			return ErrClosed
		}
		if a.model != c.model {
			return ErrInvalidArgument
		}
		ptrs[i] = a.ptr
	}
	if len(adapters) == 0 {
		C.llama_set_adapters_lora(c.ptr, nil, 0, nil)
	} else if C.llama_set_adapters_lora(c.ptr, (**C.struct_llama_adapter_lora)(unsafe.Pointer(&ptrs[0])),
		C.size_t(len(ptrs)), (*C.float)(unsafe.Pointer(&scales[0]))) != 0 {
		return ErrAdapterSet
	}
	for _, a := range adapters {
		a.users.Add(1)
	}
	for _, old := range c.adapters {
		old.users.Add(-1)
	}
	c.adapters = append([]*Adapter(nil), adapters...)
	return nil
}

// releaseAdapters drops the context's claim on its adapters; used by Close.
func (c *Context) releaseAdapters() {
	for _, a := range c.adapters {
		a.users.Add(-1)
	}
	c.adapters = nil
}

// SetControlVector applies a control vector to the context (llama_set_adapter_cvec): a direction
// added to the hidden state of layers ilStart..ilEnd (inclusive) to steer the model. data holds
// nEmbd floats per layer for layers 1 to n-1 in order (layer 0 has none), and nEmbd must equal the
// model's embedding size. nil or empty data switches the current vector off. A vector that does not
// match the model returns ErrInvalidArgument.
func (c *Context) SetControlVector(data []float32, nEmbd, ilStart, ilEnd int) error {
	if err := c.check(); err != nil {
		return err
	}
	if len(data) == 0 {
		C.llama_set_adapter_cvec(c.ptr, nil, 0, 0, 0, 0)
		return nil
	}
	if nEmbd != c.model.NEmbd() {
		return ErrInvalidArgument
	}
	if C.llama_set_adapter_cvec(c.ptr, (*C.float)(unsafe.Pointer(&data[0])), C.size_t(len(data)),
		C.int32_t(nEmbd), C.int32_t(ilStart), C.int32_t(ilEnd)) != 0 {
		return ErrInvalidArgument
	}
	return nil
}
