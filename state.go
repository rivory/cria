package cria

// #include <stdlib.h>
// #include "llama.h"
import "C"

import "unsafe"

// StateSeqFlags selects what part of a sequence's state to read or write
// (llama_state_seq_flags).
type StateSeqFlags uint32

const (
	// StateSeqNone saves the whole sequence state.
	StateSeqNone StateSeqFlags = C.LLAMA_STATE_SEQ_FLAGS_NONE
	// StateSeqPartialOnly only handles the partial states, such as a sliding-window attention cache
	// or a recurrent cache (Mamba), leaving out the full attention cache. It is also known as
	// SWA_ONLY.
	StateSeqPartialOnly StateSeqFlags = C.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY
	// StateSeqOnDevice keeps the tensor data in the context's own device buffers instead of copying
	// it to host memory: faster, but the result is only a handle. It restores into the context that
	// produced it (and getting one invalidates earlier on-device states of that sequence); another
	// context returns ErrState. It is meant for GPU backends.
	StateSeqOnDevice StateSeqFlags = C.LLAMA_STATE_SEQ_FLAGS_ON_DEVICE
)

func (c *Context) checkSeq(seq SeqID) error {
	if err := c.check(); err != nil {
		return err
	}
	if seq < 0 || uint32(seq) >= c.NSeqMax() {
		return ErrInvalidSeq
	}
	return nil
}

// stateBytes appends the bytes written by fill (which receives a buffer of the given size) to dst.
func appendBytes(dst []byte, size int, fill func(p *C.uint8_t, n C.size_t) C.size_t) ([]byte, error) {
	if size <= 0 {
		return dst, ErrState
	}
	start := len(dst)
	for cap(dst)-start < size {
		grown := make([]byte, len(dst), start+size)
		copy(grown, dst)
		dst = grown
	}
	room := dst[start : start+size]
	n := int(fill((*C.uint8_t)(unsafe.Pointer(&room[0])), C.size_t(size)))
	if n <= 0 || n > size {
		return dst[:start], ErrState
	}
	return dst[:start+n], nil
}

// StateSize is the number of bytes State needs for the whole context state: the KV cache, the
// logits and the embeddings (llama_state_get_size). Only use it when saving; the size needed to
// restore a state is the length of the saved data.
func (c *Context) StateSize() (int, error) {
	if err := c.check(); err != nil {
		return 0, err
	}
	return int(C.llama_state_get_size(c.ptr)), nil
}

// State returns a copy of the whole context state (llama_state_get_data): the KV cache of every
// sequence, the logits and the embeddings. Restore it with SetState on a context created with the
// same model and parameters, for example to resume a conversation without decoding its prompt again.
func (c *Context) State() ([]byte, error) { return c.AppendState(nil) }

// AppendState appends the context state to dst and returns the extended slice; see State.
func (c *Context) AppendState(dst []byte) ([]byte, error) {
	size, err := c.StateSize()
	if err != nil {
		return dst, err
	}
	return appendBytes(dst, size, func(p *C.uint8_t, n C.size_t) C.size_t {
		return C.llama_state_get_data(c.ptr, p, n)
	})
}

// SetState restores a state produced by State (llama_state_set_data). It returns ErrState when
// llama.cpp refuses the data (wrong size, another model, a different context size, corrupt
// bytes). A failed restore can leave the context partly overwritten: clear its memory before
// using it again.
func (c *Context) SetState(data []byte) error {
	if err := c.check(); err != nil {
		return err
	}
	if len(data) == 0 {
		return ErrInvalidArgument
	}
	c.nOutputs = 0 // the restored logits are reachable with Logits(i), but their count is unknown
	if int(C.llama_state_set_data(c.ptr, (*C.uint8_t)(unsafe.Pointer(&data[0])), C.size_t(len(data)))) != len(data) {
		return ErrState
	}
	return nil
}

// SaveState writes the whole context state, with the tokens it was built from, to a session file
// (llama_state_save_file). tokens are stored as is, so LoadState can tell you what the saved
// context contained.
func (c *Context) SaveState(path string, tokens []Token) error {
	if err := c.check(); err != nil {
		return err
	}
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	var toks *C.llama_token
	if len(tokens) > 0 {
		toks = (*C.llama_token)(unsafe.Pointer(&tokens[0]))
	}
	if !bool(C.llama_state_save_file(c.ptr, cpath, toks, C.size_t(len(tokens)))) {
		return ErrState
	}
	return nil
}

// LoadState restores a session file written by SaveState (llama_state_load_file) and returns the
// tokens stored with it. capacity is the most tokens you accept; a file with more fails with
// ErrState.
func (c *Context) LoadState(path string, capacity int) ([]Token, error) {
	if err := c.check(); err != nil {
		return nil, err
	}
	if capacity < 0 {
		return nil, ErrInvalidArgument
	}
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	buf := make([]Token, capacity+1) // never pass an empty buffer
	var n C.size_t
	c.nOutputs = 0
	if !bool(C.llama_state_load_file(c.ptr, cpath, (*C.llama_token)(unsafe.Pointer(&buf[0])), C.size_t(capacity), &n)) {
		return nil, ErrState
	}
	if int(n) > capacity {
		return nil, ErrState
	}
	return buf[:int(n)], nil
}

// SeqStateSize is the number of bytes SeqState needs for one sequence (llama_state_seq_get_size).
func (c *Context) SeqStateSize(seq SeqID) (int, error) {
	if err := c.checkSeq(seq); err != nil {
		return 0, err
	}
	return int(C.llama_state_seq_get_size(c.ptr, C.llama_seq_id(seq))), nil
}

// SeqState returns a copy of one sequence's KV cache (llama_state_seq_get_data): its prompt cache.
// Restore it into any sequence of a compatible context with SetSeqState.
func (c *Context) SeqState(seq SeqID) ([]byte, error) { return c.AppendSeqState(nil, seq) }

// AppendSeqState appends one sequence's state to dst; see SeqState.
func (c *Context) AppendSeqState(dst []byte, seq SeqID) ([]byte, error) {
	size, err := c.SeqStateSize(seq)
	if err != nil {
		return dst, err
	}
	return appendBytes(dst, size, func(p *C.uint8_t, n C.size_t) C.size_t {
		return C.llama_state_seq_get_data(c.ptr, p, n, C.llama_seq_id(seq))
	})
}

// SetSeqState copies a sequence state into sequence seq (llama_state_seq_set_data). It returns
// ErrState when llama.cpp refuses it, for example when the context has no room for it.
func (c *Context) SetSeqState(seq SeqID, data []byte) error {
	if err := c.checkSeq(seq); err != nil {
		return err
	}
	if len(data) == 0 {
		return ErrInvalidArgument
	}
	c.nOutputs = 0
	if C.llama_state_seq_set_data(c.ptr, (*C.uint8_t)(unsafe.Pointer(&data[0])), C.size_t(len(data)), C.llama_seq_id(seq)) == 0 {
		return ErrState
	}
	return nil
}

// SeqStateSizeExt is SeqStateSize with flags (llama_state_seq_get_size_ext).
func (c *Context) SeqStateSizeExt(seq SeqID, flags StateSeqFlags) (int, error) {
	if err := c.checkSeq(seq); err != nil {
		return 0, err
	}
	return int(C.llama_state_seq_get_size_ext(c.ptr, C.llama_seq_id(seq), C.llama_state_seq_flags(flags))), nil
}

// AppendSeqStateExt is AppendSeqState with flags (llama_state_seq_get_data_ext).
func (c *Context) AppendSeqStateExt(dst []byte, seq SeqID, flags StateSeqFlags) ([]byte, error) {
	size, err := c.SeqStateSizeExt(seq, flags)
	if err != nil {
		return dst, err
	}
	return appendBytes(dst, size, func(p *C.uint8_t, n C.size_t) C.size_t {
		return C.llama_state_seq_get_data_ext(c.ptr, p, n, C.llama_seq_id(seq), C.llama_state_seq_flags(flags))
	})
}

// SetSeqStateExt is SetSeqState with flags (llama_state_seq_set_data_ext).
func (c *Context) SetSeqStateExt(seq SeqID, data []byte, flags StateSeqFlags) error {
	if err := c.checkSeq(seq); err != nil {
		return err
	}
	if len(data) == 0 {
		return ErrInvalidArgument
	}
	c.nOutputs = 0
	if C.llama_state_seq_set_data_ext(c.ptr, (*C.uint8_t)(unsafe.Pointer(&data[0])), C.size_t(len(data)),
		C.llama_seq_id(seq), C.llama_state_seq_flags(flags)) == 0 {
		return ErrState
	}
	return nil
}

// SaveSeqState writes one sequence's state, with its tokens, to a file (llama_state_seq_save_file).
func (c *Context) SaveSeqState(path string, seq SeqID, tokens []Token) error {
	if err := c.checkSeq(seq); err != nil {
		return err
	}
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	var toks *C.llama_token
	if len(tokens) > 0 {
		toks = (*C.llama_token)(unsafe.Pointer(&tokens[0]))
	}
	if C.llama_state_seq_save_file(c.ptr, cpath, C.llama_seq_id(seq), toks, C.size_t(len(tokens))) == 0 {
		return ErrState
	}
	return nil
}

// LoadSeqState restores a file written by SaveSeqState into sequence seq
// (llama_state_seq_load_file) and returns the tokens stored with it. capacity is the most tokens
// you accept.
func (c *Context) LoadSeqState(path string, seq SeqID, capacity int) ([]Token, error) {
	if err := c.checkSeq(seq); err != nil {
		return nil, err
	}
	if capacity < 0 {
		return nil, ErrInvalidArgument
	}
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	buf := make([]Token, capacity+1)
	var n C.size_t
	c.nOutputs = 0
	if C.llama_state_seq_load_file(c.ptr, cpath, C.llama_seq_id(seq), (*C.llama_token)(unsafe.Pointer(&buf[0])), C.size_t(capacity), &n) == 0 {
		return nil, ErrState
	}
	if int(n) > capacity {
		return nil, ErrState
	}
	return buf[:int(n)], nil
}
