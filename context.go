package cria

// #include "llama.h"
import "C"

import (
	"runtime/cgo"
	"strconv"
	"sync/atomic"
)

// PoolingType selects how embeddings are pooled per sequence (llama_pooling_type).
type PoolingType int

const (
	PoolingUnspecified PoolingType = C.LLAMA_POOLING_TYPE_UNSPECIFIED
	PoolingNone        PoolingType = C.LLAMA_POOLING_TYPE_NONE
	PoolingMean        PoolingType = C.LLAMA_POOLING_TYPE_MEAN
	PoolingCLS         PoolingType = C.LLAMA_POOLING_TYPE_CLS
	PoolingLast        PoolingType = C.LLAMA_POOLING_TYPE_LAST
	PoolingRank        PoolingType = C.LLAMA_POOLING_TYPE_RANK
)

// AttentionType selects causal or non-causal attention (llama_attention_type).
type AttentionType int

const (
	AttentionUnspecified AttentionType = C.LLAMA_ATTENTION_TYPE_UNSPECIFIED
	AttentionCausal      AttentionType = C.LLAMA_ATTENTION_TYPE_CAUSAL
	AttentionNonCausal   AttentionType = C.LLAMA_ATTENTION_TYPE_NON_CAUSAL
)

// FlashAttnType controls Flash Attention (llama_flash_attn_type).
type FlashAttnType int

const (
	FlashAttnAuto     FlashAttnType = C.LLAMA_FLASH_ATTN_TYPE_AUTO
	FlashAttnDisabled FlashAttnType = C.LLAMA_FLASH_ATTN_TYPE_DISABLED
	FlashAttnEnabled  FlashAttnType = C.LLAMA_FLASH_ATTN_TYPE_ENABLED
)

// RopeScalingType selects the RoPE scaling method (llama_rope_scaling_type).
type RopeScalingType int

const (
	RopeScalingUnspecified RopeScalingType = C.LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED
	RopeScalingNone        RopeScalingType = C.LLAMA_ROPE_SCALING_TYPE_NONE
	RopeScalingLinear      RopeScalingType = C.LLAMA_ROPE_SCALING_TYPE_LINEAR
	RopeScalingYarn        RopeScalingType = C.LLAMA_ROPE_SCALING_TYPE_YARN
	RopeScalingLongRope    RopeScalingType = C.LLAMA_ROPE_SCALING_TYPE_LONGROPE
)

// String returns the setting's name (llama_flash_attn_type_name). llama.cpp aborts on an unknown
// value, so those are rendered as "FlashAttnType(n)" without calling it.
func (t FlashAttnType) String() string {
	switch t {
	case FlashAttnAuto, FlashAttnDisabled, FlashAttnEnabled:
		return C.GoString(C.llama_flash_attn_type_name(C.enum_llama_flash_attn_type(t)))
	}
	return "FlashAttnType(" + strconv.Itoa(int(t)) + ")"
}

// ContextParams mirrors the commonly used fields of llama_context_params. Start from
// DefaultContextParams and change what you need; fields not listed here (callbacks, experimental
// options) keep llama.cpp's defaults.
type ContextParams struct {
	NCtx          uint32 // text context size, 0 = from model
	NBatch        uint32 // logical max batch size
	NUbatch       uint32 // physical max batch size
	NSeqMax       uint32 // max number of sequences
	NThreads      int32  // threads for generation
	NThreadsBatch int32  // threads for batch processing
	RopeScaling   RopeScalingType
	Pooling       PoolingType
	Attention     AttentionType
	FlashAttn     FlashAttnType
	RopeFreqBase  float32 // 0 = from model
	RopeFreqScale float32 // 0 = from model
	Embeddings    bool    // extract embeddings (together with logits)
	OffloadKQV    bool
	NoPerf        bool // do not measure performance timings
	OpOffload     bool
	SWAFull       bool
	KVUnified     bool
}

// DefaultContextParams returns llama_context_default_params.
func DefaultContextParams() ContextParams {
	c := C.llama_context_default_params()
	return ContextParams{
		NCtx:          uint32(c.n_ctx),
		NBatch:        uint32(c.n_batch),
		NUbatch:       uint32(c.n_ubatch),
		NSeqMax:       uint32(c.n_seq_max),
		NThreads:      int32(c.n_threads),
		NThreadsBatch: int32(c.n_threads_batch),
		RopeScaling:   RopeScalingType(c.rope_scaling_type),
		Pooling:       PoolingType(c.pooling_type),
		Attention:     AttentionType(c.attention_type),
		FlashAttn:     FlashAttnType(c.flash_attn_type),
		RopeFreqBase:  float32(c.rope_freq_base),
		RopeFreqScale: float32(c.rope_freq_scale),
		Embeddings:    bool(c.embeddings),
		OffloadKQV:    bool(c.offload_kqv),
		NoPerf:        bool(c.no_perf),
		OpOffload:     bool(c.op_offload),
		SWAFull:       bool(c.swa_full),
		KVUnified:     bool(c.kv_unified),
	}
}

func (p ContextParams) toC() C.struct_llama_context_params {
	c := C.llama_context_default_params()
	c.n_ctx = C.uint32_t(p.NCtx)
	c.n_batch = C.uint32_t(p.NBatch)
	c.n_ubatch = C.uint32_t(p.NUbatch)
	c.n_seq_max = C.uint32_t(p.NSeqMax)
	c.n_threads = C.int32_t(p.NThreads)
	c.n_threads_batch = C.int32_t(p.NThreadsBatch)
	c.rope_scaling_type = C.enum_llama_rope_scaling_type(p.RopeScaling)
	c.pooling_type = C.enum_llama_pooling_type(p.Pooling)
	c.attention_type = C.enum_llama_attention_type(p.Attention)
	c.flash_attn_type = C.enum_llama_flash_attn_type(p.FlashAttn)
	c.rope_freq_base = C.float(p.RopeFreqBase)
	c.rope_freq_scale = C.float(p.RopeFreqScale)
	c.embeddings = C.bool(p.Embeddings)
	c.offload_kqv = C.bool(p.OffloadKQV)
	c.no_perf = C.bool(p.NoPerf)
	c.op_offload = C.bool(p.OpOffload)
	c.swa_full = C.bool(p.SWAFull)
	c.kv_unified = C.bool(p.KVUnified)
	return c
}

// Context holds the inference state (KV cache, compute buffers) for a Model (llama_context).
// A Context is not safe for concurrent use. Close it before closing its Model.
type Context struct {
	ptr      *C.struct_llama_context
	model    *Model
	closed   atomic.Bool
	batches  atomic.Int32 // open batches created from this context
	nVocab   int          // cached vocabulary size (logits row length)
	nOutputs int          // outputs produced by the last Decode/Encode, bounds LogitsAll/EmbeddingsAll

	abort       *callback // see SetAbortCallback
	abortHandle cgo.Handle
	abortCell   *C.uintptr_t
	adapters    []*Adapter // adapters set with SetAdapters
}

// live reports whether the context is open. Getters return a zero value on a closed Context.
func (c *Context) live() bool { return c != nil && !c.closed.Load() }

func (c *Context) check() error {
	if c == nil || c.closed.Load() {
		return ErrClosed
	}
	return nil
}

// NewContext creates a context for model (llama_init_from_model).
func NewContext(model *Model, params ContextParams) (*Context, error) {
	if err := model.check(); err != nil {
		return nil, err
	}
	ptr := C.llama_init_from_model(model.ptr, params.toC())
	if ptr == nil {
		return nil, ErrContextInit
	}
	vocab, err := model.Vocab()
	if err != nil {
		C.llama_free(ptr)
		return nil, err
	}
	model.contexts.Add(1)
	liveContexts.Add(1)
	return &Context{ptr: ptr, model: model, nVocab: vocab.NTokens()}, nil
}

// Close frees the context (llama_free). It returns ErrInUse, and frees nothing, while batches
// created from the context are still open. Closing twice is a no-op.
func (c *Context) Close() error {
	if c == nil || c.closed.Load() {
		return nil
	}
	if c.batches.Load() > 0 {
		return ErrInUse
	}
	if !c.closed.CompareAndSwap(false, true) {
		return nil
	}
	C.llama_free(c.ptr)
	c.ptr = nil
	c.releaseAbort()
	c.releaseAdapters()
	c.model.contexts.Add(-1)
	liveContexts.Add(-1)
	return nil
}

// Model returns the model this context was created from.
func (c *Context) Model() *Model { return c.model }

// NVocab is the vocabulary size, i.e. the length of one row of logits.
func (c *Context) NVocab() int {
	if !c.live() {
		return 0
	}
	return c.nVocab
}

// NCtx is the context size in tokens.
func (c *Context) NCtx() uint32 {
	if !c.live() {
		return 0
	}
	return uint32(C.llama_n_ctx(c.ptr))
}

// NBatch is the logical maximum batch size.
func (c *Context) NBatch() uint32 {
	if !c.live() {
		return 0
	}
	return uint32(C.llama_n_batch(c.ptr))
}

// NUbatch is the physical maximum batch size.
func (c *Context) NUbatch() uint32 {
	if !c.live() {
		return 0
	}
	return uint32(C.llama_n_ubatch(c.ptr))
}

// NSeqMax is the maximum number of sequences.
func (c *Context) NSeqMax() uint32 {
	if !c.live() {
		return 0
	}
	return uint32(C.llama_n_seq_max(c.ptr))
}

// NThreads is the number of threads used for generation.
func (c *Context) NThreads() int {
	if !c.live() {
		return 0
	}
	return int(C.llama_n_threads(c.ptr))
}

// NThreadsBatch is the number of threads used for batch processing.
func (c *Context) NThreadsBatch() int {
	if !c.live() {
		return 0
	}
	return int(C.llama_n_threads_batch(c.ptr))
}

// SetNThreads changes the thread counts (llama_set_n_threads).
func (c *Context) SetNThreads(n, nBatch int) {
	if !c.live() {
		return
	}
	C.llama_set_n_threads(c.ptr, C.int32_t(n), C.int32_t(nBatch))
}
