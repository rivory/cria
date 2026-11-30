package cria

// #include <stdlib.h>
// #include "llama.h"
import "C"

import "unsafe"

// RopeType is the RoPE variant a model uses (llama_rope_type).
type RopeType int

const (
	RopeTypeNone   RopeType = C.LLAMA_ROPE_TYPE_NONE
	RopeTypeNorm   RopeType = C.LLAMA_ROPE_TYPE_NORM
	RopeTypeNeoX   RopeType = C.LLAMA_ROPE_TYPE_NEOX
	RopeTypeMRope  RopeType = C.LLAMA_ROPE_TYPE_MROPE
	RopeTypeIMRope RopeType = C.LLAMA_ROPE_TYPE_IMROPE
	RopeTypeVision RopeType = C.LLAMA_ROPE_TYPE_VISION
)

// MetaKey names the sampling defaults a model can recommend in its metadata
// (llama_model_meta_key). Look up the metadata key name with MetaKeyName.
type MetaKey int

const (
	MetaKeySamplingSequence       MetaKey = C.LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE
	MetaKeySamplingTopK           MetaKey = C.LLAMA_MODEL_META_KEY_SAMPLING_TOP_K
	MetaKeySamplingTopP           MetaKey = C.LLAMA_MODEL_META_KEY_SAMPLING_TOP_P
	MetaKeySamplingMinP           MetaKey = C.LLAMA_MODEL_META_KEY_SAMPLING_MIN_P
	MetaKeySamplingXTCProbability MetaKey = C.LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY
	MetaKeySamplingXTCThreshold   MetaKey = C.LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD
	MetaKeySamplingTemp           MetaKey = C.LLAMA_MODEL_META_KEY_SAMPLING_TEMP
	MetaKeySamplingPenaltyLastN   MetaKey = C.LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N
	MetaKeySamplingPenaltyRepeat  MetaKey = C.LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT
	MetaKeySamplingMirostat       MetaKey = C.LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT
	MetaKeySamplingMirostatTau    MetaKey = C.LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU
	MetaKeySamplingMirostatEta    MetaKey = C.LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA
)

// MetaKeyName returns the GGUF metadata key for a sampling default (llama_model_meta_key_str),
// or "" for an unknown key.
func MetaKeyName(key MetaKey) string {
	return C.GoString(C.llama_model_meta_key_str(C.enum_llama_model_meta_key(key)))
}

// readString runs a llama.cpp "write into buf, return the length" function, growing the buffer
// when the value does not fit. It returns false when the function reports a failure (negative).
func readString(fill func(buf *C.char, size C.size_t) C.int32_t) (string, bool) {
	n := 256
	for {
		buf := make([]byte, n)
		r := int(fill((*C.char)(unsafe.Pointer(&buf[0])), C.size_t(n)))
		switch {
		case r < 0:
			return "", false
		case r < n:
			return string(buf[:r]), true
		}
		n = r + 1
	}
}

// Meta returns the GGUF metadata value for key as a string (llama_model_meta_val_str). Array
// values are not supported.
func (m *Model) Meta(key string) (string, bool) {
	if !m.live() {
		return "", false
	}
	ckey := C.CString(key)
	defer C.free(unsafe.Pointer(ckey))
	return readString(func(buf *C.char, size C.size_t) C.int32_t {
		return C.llama_model_meta_val_str(m.ptr, ckey, buf, size)
	})
}

// MetaCount is the number of metadata key/value pairs (llama_model_meta_count).
func (m *Model) MetaCount() int {
	if !m.live() {
		return 0
	}
	return int(C.llama_model_meta_count(m.ptr))
}

// MetaKeyAt returns the i-th metadata key (llama_model_meta_key_by_index); false when i is out of range.
func (m *Model) MetaKeyAt(i int) (string, bool) {
	if !m.live() {
		return "", false
	}
	return readString(func(buf *C.char, size C.size_t) C.int32_t {
		return C.llama_model_meta_key_by_index(m.ptr, C.int32_t(i), buf, size)
	})
}

// MetaValueAt returns the i-th metadata value (llama_model_meta_val_str_by_index); false when i is out of range.
func (m *Model) MetaValueAt(i int) (string, bool) {
	if !m.live() {
		return "", false
	}
	return readString(func(buf *C.char, size C.size_t) C.int32_t {
		return C.llama_model_meta_val_str_by_index(m.ptr, C.int32_t(i), buf, size)
	})
}

// MetaArrayLen returns the length of a string-array metadata value, or -1 when there is no such
// array (llama_model_meta_arr_n). Only a few keys are kept by llama.cpp (tokenizer.tts_dict*).
func (m *Model) MetaArrayLen(key string) int {
	if !m.live() {
		return -1
	}
	ckey := C.CString(key)
	defer C.free(unsafe.Pointer(ckey))
	return int(C.llama_model_meta_arr_n(m.ptr, ckey))
}

// MetaArrayAt returns element i of a string-array metadata value (llama_model_meta_arr_str).
func (m *Model) MetaArrayAt(key string, i int) (string, bool) {
	if !m.live() {
		return "", false
	}
	ckey := C.CString(key)
	defer C.free(unsafe.Pointer(ckey))
	p := C.llama_model_meta_arr_str(m.ptr, ckey, C.int32_t(i))
	if p == nil {
		return "", false
	}
	return C.GoString(p), true
}

// ChatTemplate returns the model's chat template string (llama_model_chat_template). An empty
// name selects the default template; other names select named templates such as "tool_use".
// It returns false when the model has none. Pass the result to ChatApplyTemplate.
func (m *Model) ChatTemplate(name string) (string, bool) {
	if !m.live() {
		return "", false
	}
	var cname *C.char
	if name != "" {
		cname = C.CString(name)
		defer C.free(unsafe.Pointer(cname))
	}
	p := C.llama_model_chat_template(m.ptr, cname)
	if p == nil {
		return "", false
	}
	return C.GoString(p), true
}

// FType is the model's file type, i.e. its quantization (llama_model_ftype).
func (m *Model) FType() FType {
	if !m.live() {
		return 0
	}
	return FType(C.llama_model_ftype(m.ptr))
}

// RopeType is the RoPE variant the model uses (llama_model_rope_type).
func (m *Model) RopeType() RopeType {
	if !m.live() {
		return RopeTypeNone
	}
	return RopeType(C.llama_model_rope_type(m.ptr))
}

// RopeFreqScaleTrain is the RoPE frequency scaling factor from training (llama_model_rope_freq_scale_train).
func (m *Model) RopeFreqScaleTrain() float32 {
	if !m.live() {
		return 0
	}
	return float32(C.llama_model_rope_freq_scale_train(m.ptr))
}

// NSWA is the sliding-window attention size, 0 when the model has none (llama_model_n_swa).
func (m *Model) NSWA() int {
	if !m.live() {
		return 0
	}
	return int(C.llama_model_n_swa(m.ptr))
}

// NEmbdInp is the size of an input embedding (llama_model_n_embd_inp).
func (m *Model) NEmbdInp() int {
	if !m.live() {
		return 0
	}
	return int(C.llama_model_n_embd_inp(m.ptr))
}

// NEmbdOut is the size of an output embedding (llama_model_n_embd_out).
func (m *Model) NEmbdOut() int {
	if !m.live() {
		return 0
	}
	return int(C.llama_model_n_embd_out(m.ptr))
}

// NClsOut is the number of classifier outputs; only meaningful for classifier models
// (llama_model_n_cls_out).
func (m *Model) NClsOut() int {
	if !m.live() {
		return 0
	}
	return int(C.llama_model_n_cls_out(m.ptr))
}

// ClsLabel returns the label of classifier output i, false when the model gives none
// (llama_model_cls_label).
func (m *Model) ClsLabel(i int) (string, bool) {
	if !m.live() {
		return "", false
	}
	if i < 0 {
		return "", false
	}
	p := C.llama_model_cls_label(m.ptr, C.uint32_t(i))
	if p == nil {
		return "", false
	}
	return C.GoString(p), true
}

// IsHybrid reports whether the model mixes attention and recurrent layers (llama_model_is_hybrid).
func (m *Model) IsHybrid() bool {
	if !m.live() {
		return false
	}
	return bool(C.llama_model_is_hybrid(m.ptr))
}

// IsDiffusion reports whether the model is diffusion-based (llama_model_is_diffusion).
func (m *Model) IsDiffusion() bool {
	if !m.live() {
		return false
	}
	return bool(C.llama_model_is_diffusion(m.ptr))
}

// DecoderStartToken is the token an encoder-decoder model's decoder must start with, TokenNull
// for other models (llama_model_decoder_start_token).
func (m *Model) DecoderStartToken() Token {
	if !m.live() {
		return TokenNull
	}
	return Token(C.llama_model_decoder_start_token(m.ptr))
}

// NCtxSeq is the context size available to one sequence (llama_n_ctx_seq).
func (c *Context) NCtxSeq() uint32 {
	if !c.live() {
		return 0
	}
	return uint32(C.llama_n_ctx_seq(c.ptr))
}

// NRsSeq is the number of recurrent-state snapshots per sequence (llama_n_rs_seq).
func (c *Context) NRsSeq() uint32 {
	if !c.live() {
		return 0
	}
	return uint32(C.llama_n_rs_seq(c.ptr))
}

// PoolingType is the pooling the context uses for embeddings (llama_pooling_type).
func (c *Context) PoolingType() PoolingType {
	if !c.live() {
		return PoolingUnspecified
	}
	return PoolingType(C.llama_pooling_type(c.ptr))
}

// CausalAttn reports whether the context uses causal attention (llama_get_causal_attn).
func (c *Context) CausalAttn() bool {
	if !c.live() {
		return false
	}
	return bool(C.llama_get_causal_attn(c.ptr))
}

// SuppressTokens returns the model's suppress tokens, which should not be generated
// (llama_vocab_get_suppress_tokens), or nil when it has none.
func (v *Vocab) SuppressTokens() []Token {
	if !v.live() {
		return nil
	}
	var n C.int32_t
	p := C.llama_vocab_get_suppress_tokens(v.ptr, &n)
	if p == nil || n <= 0 {
		return nil
	}
	out := make([]Token, int(n))
	copy(out, unsafe.Slice((*Token)(unsafe.Pointer(p)), int(n)))
	return out
}
