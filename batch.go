package cria

// #include "llama.h"
import "C"

import (
	"strconv"
	"sync/atomic"
	"unsafe"
)

// Pos is a position of a token in a sequence (llama_pos).
type Pos int32

// SeqID identifies a sequence in the KV cache (llama_seq_id). Valid ids are 0 to NSeqMax-1.
type SeqID int32

// Batch is a set of tokens submitted to the model together (llama_batch_ext). Its capacity is
// the context's NBatch. A Batch belongs to a Context and must be closed before it. It is not
// safe for concurrent use.
type Batch struct {
	ptr    *C.struct_llama_batch_ext
	ctx    *Context
	nVocab int // for validating token ids before they reach C
	closed atomic.Bool
}

// NewBatch creates an empty batch for ctx (llama_batch_ext_init).
func NewBatch(ctx *Context) (*Batch, error) {
	if err := ctx.check(); err != nil {
		return nil, err
	}
	vocab, err := ctx.model.Vocab()
	if err != nil {
		return nil, err
	}
	ptr := C.llama_batch_ext_init(ctx.ptr)
	if ptr == nil {
		return nil, ErrInvalidBatch
	}
	ctx.batches.Add(1)
	liveBatches.Add(1)
	return &Batch{ptr: ptr, ctx: ctx, nVocab: vocab.NTokens()}, nil
}

// Close frees the batch (llama_batch_ext_free). Closing twice is a no-op.
func (b *Batch) Close() error {
	if b == nil || !b.closed.CompareAndSwap(false, true) {
		return nil
	}
	C.llama_batch_ext_free(b.ptr)
	b.ptr = nil
	b.ctx.batches.Add(-1)
	liveBatches.Add(-1)
	return nil
}

// live reports whether the batch is open.
func (b *Batch) live() bool { return b != nil && !b.closed.Load() }

// Clear removes all tokens so the batch can be reused (llama_batch_ext_clear).
func (b *Batch) Clear() {
	if !b.live() {
		return
	}
	C.llama_batch_ext_clear(b.ptr)
}

func addErr(idx int) error {
	switch idx {
	case -1:
		return ErrBatchFull
	case -2:
		return ErrInvalidToken
	case -3:
		return ErrInvalidSeq
	}
	return ErrInvalidBatch
}

// Add appends one token at position pos in sequence seq and returns its index in the batch.
// When logits is true the model outputs logits (and embeddings) for this token. This combines
// llama_batch_ext_add_token, llama_batch_ext_set_pos and llama_batch_ext_set_output_logits.
//
// The token id is checked here first: llama.cpp appends the batch slot before validating the
// id, so passing an invalid token to C would leave a broken entry behind.
func (b *Batch) Add(seq SeqID, tok Token, pos Pos, logits bool) (int, error) {
	if !b.live() {
		return 0, ErrClosed
	}
	if tok < 0 || int(tok) >= b.nVocab {
		return 0, ErrInvalidToken
	}
	idx := int(C.llama_batch_ext_add_token(b.ptr, C.llama_seq_id(seq), C.llama_token(tok)))
	if idx < 0 {
		return 0, addErr(idx)
	}
	if err := b.SetPos(idx, pos); err != nil {
		return 0, err
	}
	if logits {
		if err := b.SetOutputLogits(idx, true); err != nil {
			return 0, err
		}
	}
	return idx, nil
}

// AddSeq also assigns the token at idx to another sequence at the same position
// (llama_batch_ext_add_seq). Call it before the Set functions for that token. A token shared by
// several sequences needs a context created with KVUnified; otherwise Decode returns ErrNoKVSlot.
func (b *Batch) AddSeq(idx int, seq SeqID) error {
	if !b.live() {
		return ErrClosed
	}
	if !bool(C.llama_batch_ext_add_seq(b.ptr, C.int32_t(idx), C.llama_seq_id(seq))) {
		return ErrInvalidIndex
	}
	return nil
}

// SetPos sets the position of the token at idx (llama_batch_ext_set_pos).
func (b *Batch) SetPos(idx int, pos Pos) error {
	if !b.live() {
		return ErrClosed
	}
	p := C.llama_pos(pos)
	if !bool(C.llama_batch_ext_set_pos(b.ptr, C.int32_t(idx), &p)) {
		return ErrInvalidIndex
	}
	return nil
}

// SetOutputLogits chooses whether logits are computed for the token at idx
// (llama_batch_ext_set_output_logits).
func (b *Batch) SetOutputLogits(idx int, value bool) error {
	if !b.live() {
		return ErrClosed
	}
	if !bool(C.llama_batch_ext_set_output_logits(b.ptr, C.int32_t(idx), C.bool(value))) {
		return ErrInvalidIndex
	}
	return nil
}

// SetOutputEmbd chooses whether embeddings are output for the token at idx
// (llama_batch_ext_set_output_embd). For now llama.cpp treats it like SetOutputLogits.
func (b *Batch) SetOutputEmbd(idx int, value bool) error {
	if !b.live() {
		return ErrClosed
	}
	if !bool(C.llama_batch_ext_set_output_embd(b.ptr, C.int32_t(idx), C.bool(value))) {
		return ErrInvalidIndex
	}
	return nil
}

func processErr(code int) error {
	switch {
	case code == 0:
		return nil
	case code == 1:
		return ErrNoKVSlot
	case code == 2:
		return ErrAborted
	case code == -1:
		return ErrInvalidBatch
	}
	return processFailed{code}
}

type processFailed struct{ code int }

func (e processFailed) Error() string {
	return ErrProcessFailed.Error() + " (code " + strconv.Itoa(e.code) + ")"
}
func (e processFailed) Unwrap() error { return ErrProcessFailed }

// checkBatch validates the context and that b is an open batch created for this very context:
// passing another context's batch would make llama.cpp read the wrong KV cache.
func (c *Context) checkBatch(b *Batch) error {
	if err := c.check(); err != nil {
		return err
	}
	if !b.live() {
		return ErrClosed
	}
	if b.ctx != c {
		return ErrInvalidBatch
	}
	return nil
}

// Decode runs the model on the batch (llama_process with LLAMA_PROCESS_TYPE_DECODE). On
// ErrNoKVSlot, reduce the batch or increase the context size. After ErrAborted or a fatal error,
// already processed ubatches stay in the KV cache.
func (c *Context) Decode(b *Batch) error {
	if err := c.checkBatch(b); err != nil {
		return err
	}
	return processErr(int(C.llama_process(c.ptr, C.LLAMA_PROCESS_TYPE_DECODE, b.ptr)))
}

// Encode runs the encoder of an encoder-decoder model on the batch (llama_process with
// LLAMA_PROCESS_TYPE_ENCODE).
func (c *Context) Encode(b *Batch) error {
	if err := c.checkBatch(b); err != nil {
		return err
	}
	return processErr(int(C.llama_process(c.ptr, C.LLAMA_PROCESS_TYPE_ENCODE, b.ptr)))
}

// Synchronize waits for pending computation to finish (llama_synchronize).
func (c *Context) Synchronize() {
	if !c.live() {
		return
	}
	C.llama_synchronize(c.ptr)
}

// Logits returns a copy of the logits (one float per vocabulary token) of the i-th output of
// the last Decode (llama_get_logits_ith). Negative i counts from the end: -1 is the last output.
func (c *Context) Logits(i int) ([]float32, error) {
	if err := c.check(); err != nil {
		return nil, err
	}
	p := C.llama_get_logits_ith(c.ptr, C.int32_t(i))
	if p == nil {
		return nil, ErrNoOutput
	}
	v, err := c.model.Vocab()
	if err != nil {
		return nil, err
	}
	return copyFloats(p, v.NTokens()), nil
}

// Embeddings returns a copy of the embedding of the i-th output of the last Decode
// (llama_get_embeddings_ith). The context must be created with Embeddings set (or be a
// generative model with pooling none).
func (c *Context) Embeddings(i int) ([]float32, error) {
	if err := c.check(); err != nil {
		return nil, err
	}
	p := C.llama_get_embeddings_ith(c.ptr, C.int32_t(i))
	if p == nil {
		return nil, ErrNoOutput
	}
	return copyFloats(p, c.model.NEmbd()), nil
}

// EmbeddingsSeq returns a copy of the pooled embedding of a sequence (llama_get_embeddings_seq).
// It returns ErrNoOutput when pooling is none. For rank pooling the real length is the number
// of classifier outputs, not NEmbd, so this is only exact for the other pooling types.
func (c *Context) EmbeddingsSeq(seq SeqID) ([]float32, error) {
	if err := c.check(); err != nil {
		return nil, err
	}
	p := C.llama_get_embeddings_seq(c.ptr, C.llama_seq_id(seq))
	if p == nil {
		return nil, ErrNoOutput
	}
	return copyFloats(p, c.model.NEmbd()), nil
}

func copyFloats(p *C.float, n int) []float32 {
	out := make([]float32, n)
	copy(out, unsafe.Slice((*float32)(unsafe.Pointer(p)), n))
	return out
}
