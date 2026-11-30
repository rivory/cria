package cria

/*
#include "llama.h"

// Sets a token's position without a Go pointer: passing &pos to llama_batch_ext_set_pos from Go
// would heap-allocate the position on every call.
static bool cria_batch_set_pos(struct llama_batch_ext * b, int32_t idx, llama_pos pos) {
    return llama_batch_ext_set_pos(b, idx, &pos);
}

// Adds n tokens of one sequence at consecutive positions starting at pos0 in a single cgo
// call; only the last one outputs logits when logits_last is set. The result packs the number of
// tokens added (high 32 bits) with 0 or the first llama_batch_ext_add_token error (low 32 bits),
// so no Go pointer has to be passed to C (which would heap-allocate on every call).
static int64_t cria_batch_add_tokens(struct llama_batch_ext * b, llama_seq_id seq,
        const llama_token * toks, int32_t n, llama_pos pos0, bool logits_last) {
    int32_t added = 0;
    int32_t err = 0;
    for (int32_t i = 0; i < n && err == 0; i++) {
        int32_t idx = llama_batch_ext_add_token(b, seq, toks[i]);
        if (idx < 0) {
            err = idx;
            break;
        }
        added++;
        if (!llama_batch_ext_set_pos(b, idx, &(llama_pos){pos0 + i})) {
            err = -4;
        } else if (logits_last && i == n - 1 && !llama_batch_ext_set_output_logits(b, idx, true)) {
            err = -4;
        }
    }
    return ((int64_t) added << 32) | (uint32_t) err;
}
*/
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
	nVocab int    // for validating token ids before they reach C
	cap    int    // maximum number of tokens (the context's NBatch)
	outs   []bool // per token: whether it outputs logits/embeddings (llama.cpp cannot report this)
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
	return &Batch{ptr: ptr, ctx: ctx, nVocab: vocab.NTokens(), cap: int(ctx.NBatch())}, nil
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
	b.outs = b.outs[:0]
}

// Len is the number of tokens currently in the batch.
func (b *Batch) Len() int {
	if !b.live() {
		return 0
	}
	return len(b.outs)
}

// Cap is the maximum number of tokens the batch can hold (the context's NBatch).
func (b *Batch) Cap() int {
	if !b.live() {
		return 0
	}
	return b.cap
}

// Outputs is the number of tokens that will output logits (or embeddings) when decoded.
func (b *Batch) Outputs() int {
	if !b.live() {
		return 0
	}
	n := 0
	for _, o := range b.outs {
		if o {
			n++
		}
	}
	return n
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
	b.outs = append(b.outs, false)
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

// AddTokens appends toks to sequence seq at consecutive positions pos0, pos0+1, ... in one cgo
// call, which is much cheaper than calling Add per token. With logitsLast only the last token
// outputs logits. The whole slice is validated first, so on error (ErrBatchFull,
// ErrInvalidToken, ErrInvalidSeq) the batch is left unchanged.
func (b *Batch) AddTokens(seq SeqID, toks []Token, pos0 Pos, logitsLast bool) error {
	if !b.live() {
		return ErrClosed
	}
	if len(toks) == 0 {
		return nil
	}
	if seq < 0 || uint32(seq) >= b.ctx.NSeqMax() {
		return ErrInvalidSeq
	}
	if len(b.outs)+len(toks) > b.cap {
		return ErrBatchFull
	}
	for _, t := range toks {
		if t < 0 || int(t) >= b.nVocab {
			return ErrInvalidToken
		}
	}
	packed := int64(C.cria_batch_add_tokens(b.ptr, C.llama_seq_id(seq),
		(*C.llama_token)(unsafe.Pointer(&toks[0])), C.int32_t(len(toks)),
		C.llama_pos(pos0), C.bool(logitsLast)))
	added, r := int(packed>>32), int(int32(uint32(packed)))
	for i := 0; i < int(added); i++ { // appending one by one reuses the slice's capacity
		b.outs = append(b.outs, false)
	}
	if r != 0 {
		return addErr(r)
	}
	if logitsLast {
		b.outs[len(b.outs)-1] = true
	}
	return nil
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
	if !bool(C.cria_batch_set_pos(b.ptr, C.int32_t(idx), C.llama_pos(pos))) {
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
	b.outs[idx] = value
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
	b.outs[idx] = value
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

// process runs llama_process and remembers how many outputs the batch produced, which bounds
// LogitsAll and EmbeddingsAll (llama.cpp does not report the number of outputs).
func (c *Context) process(kind C.enum_llama_process_type, b *Batch) error {
	err := processErr(int(C.llama_process(c.ptr, kind, b.ptr)))
	c.abort.rethrow() // a panic in the abort callback surfaces here, outside the C frames
	if err != nil {
		c.nOutputs = 0
		return err
	}
	c.nOutputs = b.Outputs()
	return nil
}

// Decode runs the model on the batch (llama_process with LLAMA_PROCESS_TYPE_DECODE). On
// ErrNoKVSlot, reduce the batch or increase the context size. After ErrAborted or a fatal error,
// already processed ubatches stay in the KV cache.
func (c *Context) Decode(b *Batch) error {
	if err := c.checkBatch(b); err != nil {
		return err
	}
	return c.process(C.LLAMA_PROCESS_TYPE_DECODE, b)
}

// Encode runs the encoder of an encoder-decoder model on the batch (llama_process with
// LLAMA_PROCESS_TYPE_ENCODE).
func (c *Context) Encode(b *Batch) error {
	if err := c.checkBatch(b); err != nil {
		return err
	}
	return c.process(C.LLAMA_PROCESS_TYPE_ENCODE, b)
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
func (c *Context) Logits(i int) ([]float32, error) { return c.AppendLogits(nil, i) }

// AppendLogits appends the logits of the i-th output to dst and returns the extended slice, like
// strconv.AppendInt: pass dst[:0] of a reused buffer to avoid allocating per token.
func (c *Context) AppendLogits(dst []float32, i int) ([]float32, error) {
	if err := c.check(); err != nil {
		return dst, err
	}
	p := C.llama_get_logits_ith(c.ptr, C.int32_t(i))
	if p == nil {
		return dst, ErrNoOutput
	}
	return appendFloats(dst, p, c.nVocab), nil
}

// Embeddings returns a copy of the embedding of the i-th output of the last Decode
// (llama_get_embeddings_ith). The context must be created with Embeddings set (or be a
// generative model with pooling none).
func (c *Context) Embeddings(i int) ([]float32, error) { return c.AppendEmbeddings(nil, i) }

// AppendEmbeddings appends the embedding of the i-th output to dst; see AppendLogits.
func (c *Context) AppendEmbeddings(dst []float32, i int) ([]float32, error) {
	if err := c.check(); err != nil {
		return dst, err
	}
	p := C.llama_get_embeddings_ith(c.ptr, C.int32_t(i))
	if p == nil {
		return dst, ErrNoOutput
	}
	return appendFloats(dst, p, c.model.NEmbd()), nil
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
	return appendFloats(nil, p, c.model.NEmbd()), nil
}

func appendFloats(dst []float32, p *C.float, n int) []float32 {
	return append(dst, unsafe.Slice((*float32)(unsafe.Pointer(p)), n)...)
}

func copyFloats(p *C.float, n int) []float32 {
	out := make([]float32, n)
	copy(out, unsafe.Slice((*float32)(unsafe.Pointer(p)), n))
	return out
}
