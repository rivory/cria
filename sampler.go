package cria

/*
#include <stdlib.h>
#include "llama.h"

// Exception-safe wrappers from internal/shim: llama.cpp throws from these paths and an exception
// reaching Go would kill the process.
int cria_sampler_accept(struct llama_sampler * smpl, llama_token token);
llama_token cria_sampler_sample(struct llama_sampler * smpl, struct llama_context * ctx, int32_t idx);
int cria_sampler_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p);
struct llama_sampler * cria_sampler_init_grammar_lazy_patterns(
        const struct llama_vocab * vocab, const char * grammar_str, const char * grammar_root,
        const char ** trigger_patterns, size_t num_trigger_patterns,
        const llama_token * trigger_tokens, size_t num_trigger_tokens);
*/
import "C"

import (
	"sync/atomic"
	"unsafe"
)

// DefaultSeed asks llama.cpp to pick a random seed (LLAMA_DEFAULT_SEED).
const DefaultSeed uint32 = C.LLAMA_DEFAULT_SEED

// LogitBias adds Bias to the logit of Token (llama_logit_bias).
type LogitBias struct {
	Token Token
	Bias  float32
}

// SamplerChainParams mirrors llama_sampler_chain_params.
type SamplerChainParams struct {
	NoPerf bool // do not measure performance timings
}

// DefaultSamplerChainParams returns llama_sampler_chain_default_params.
func DefaultSamplerChainParams() SamplerChainParams {
	return SamplerChainParams{NoPerf: bool(C.llama_sampler_chain_default_params().no_perf)}
}

// Sampler turns logits into a token (llama_sampler). Build a chain with NewSamplerChain, add
// samplers to it in order, and call Sample.
//
// Ownership: Add moves a sampler into the chain, which frees it when the chain is closed. The
// added Sampler value is then spent (further use returns ErrClosed) and needs no Close.
// A Sampler is not safe for concurrent use.
type Sampler struct {
	ptr     *C.struct_llama_sampler
	chain   bool
	selects bool // can pick a token on its own (greedy, dist, mirostat) or contains one that can
	closed  atomic.Bool

	model  *Model     // set for samplers bound to a vocabulary (grammar, DRY, infill): they dangle when it closes
	kids   []kid      // for a chain: what it contains, in order
	views  []*Sampler // for a chain: borrowed views handed out by At, invalidated on Remove/Close
	parent *Sampler   // set for a borrowed view returned by At
}

// kid is what a chain remembers about each sampler added to it.
type kid struct{ chain, selects bool }

// live reports whether the sampler can be used: not closed and not moved into a chain.
func (s *Sampler) live() bool {
	return s != nil && !s.closed.Load() &&
		(s.model == nil || s.model.live()) && (s.parent == nil || s.parent.live())
}

func newSampler(ptr *C.struct_llama_sampler, chain, selects bool) (*Sampler, error) {
	if ptr == nil {
		return nil, ErrSamplerInit
	}
	liveSamplers.Add(1)
	return &Sampler{ptr: ptr, chain: chain, selects: selects}, nil
}

// NewSamplerChain creates an empty sampler chain (llama_sampler_chain_init).
func NewSamplerChain(params SamplerChainParams) (*Sampler, error) {
	p := C.llama_sampler_chain_default_params()
	p.no_perf = C.bool(params.NoPerf)
	return newSampler(C.llama_sampler_chain_init(p), true, false)
}

// Add appends child to the chain (llama_sampler_chain_add) and takes ownership of it.
func (s *Sampler) Add(child *Sampler) error {
	if !s.live() || child == nil || child.closed.Load() {
		return ErrClosed
	}
	if !s.chain || child == s {
		return ErrInvalidSampler
	}
	if !child.closed.CompareAndSwap(false, true) {
		return ErrClosed
	}
	C.llama_sampler_chain_add(s.ptr, child.ptr)
	child.ptr = nil // now owned and freed by the chain
	liveSamplers.Add(-1)
	s.selects = s.selects || child.selects
	s.kids = append(s.kids, kid{chain: child.chain, selects: child.selects})
	if s.model == nil {
		s.model = child.model
	}
	return nil
}

// N returns the number of samplers in a chain (llama_sampler_chain_n).
func (s *Sampler) N() int {
	if !s.live() {
		return 0
	}
	return int(C.llama_sampler_chain_n(s.ptr))
}

// Name returns the sampler's name (llama_sampler_name).
func (s *Sampler) Name() string {
	if !s.live() {
		return ""
	}
	return C.GoString(C.llama_sampler_name(s.ptr))
}

// Seed returns the seed of a sampler that uses one (llama_sampler_get_seed).
func (s *Sampler) Seed() uint32 {
	if !s.live() {
		return 0
	}
	return uint32(C.llama_sampler_get_seed(s.ptr))
}

// Accept informs stateful samplers (penalties, mirostat, grammar) that tok was chosen
// (llama_sampler_accept). Sample already does this for the token it returns. A grammar sampler
// rejects a token its grammar does not allow with ErrSamplerRejected (llama.cpp would throw a C++
// exception, which kills the process; cria catches it); the sampler's state is then unreliable, so
// call Reset.
func (s *Sampler) Accept(tok Token) error {
	if !s.live() {
		return ErrClosed
	}
	if C.cria_sampler_accept(s.ptr, C.llama_token(tok)) != 0 {
		return ErrSamplerRejected
	}
	return nil
}

// Reset clears the sampler's internal state (llama_sampler_reset).
func (s *Sampler) Reset() {
	if !s.live() {
		return
	}
	C.llama_sampler_reset(s.ptr)
}

// Clone returns an independent copy including its state (llama_sampler_clone).
func (s *Sampler) Clone() (*Sampler, error) {
	if !s.live() {
		return nil, ErrClosed
	}
	clone, err := newSampler(C.llama_sampler_clone(s.ptr), s.chain, s.selects)
	if err != nil {
		return nil, err
	}
	clone.model = s.model
	clone.kids = append([]kid(nil), s.kids...)
	return clone, nil
}

// Close frees the sampler and, for a chain, everything in it (llama_sampler_free). Closing
// twice, or closing a sampler that was added to a chain, is a no-op.
func (s *Sampler) Close() error {
	if s == nil || !s.closed.CompareAndSwap(false, true) {
		return nil
	}
	if s.parent != nil { // a borrowed view owns nothing
		s.ptr = nil
		return nil
	}
	for _, v := range s.views {
		v.closed.Store(true)
		v.ptr = nil
	}
	s.views = nil
	C.llama_sampler_free(s.ptr)
	s.ptr = nil
	liveSamplers.Add(-1)
	return nil
}

// Sample picks a token from the idx-th output of the last Decode and accepts it
// (llama_sampler_sample). Negative idx counts from the end. It returns ErrNoOutput when no
// logits exist for idx, and ErrNoSelectSampler when s has nothing that can choose a token:
// llama.cpp would abort the whole process in both cases.
func (s *Sampler) Sample(ctx *Context, idx int) (Token, error) {
	if !s.live() {
		return TokenNull, ErrClosed
	}
	if err := ctx.check(); err != nil {
		return TokenNull, err
	}
	if !s.selects {
		return TokenNull, ErrNoSelectSampler
	}
	if C.llama_get_logits_ith(ctx.ptr, C.int32_t(idx)) == nil {
		return TokenNull, ErrNoOutput
	}
	tok := Token(C.cria_sampler_sample(s.ptr, ctx.ptr, C.int32_t(idx)))
	switch tok {
	case -2:
		return TokenNull, ErrSamplerRejected
	case TokenNull:
		return TokenNull, ErrNoOutput
	}
	return tok, nil
}

// Samplers that pick a token.

// NewGreedySampler always picks the most likely token (llama_sampler_init_greedy).
func NewGreedySampler() (*Sampler, error) {
	return newSampler(C.llama_sampler_init_greedy(), false, true)
}

// NewDistSampler picks a token at random according to the (filtered) probabilities
// (llama_sampler_init_dist). Use DefaultSeed for a random seed.
func NewDistSampler(seed uint32) (*Sampler, error) {
	return newSampler(C.llama_sampler_init_dist(C.uint32_t(seed)), false, true)
}

// NewMirostatSampler is Mirostat 1.0 (llama_sampler_init_mirostat).
func NewMirostatSampler(nVocab int, seed uint32, tau, eta float32, m int) (*Sampler, error) {
	return newSampler(C.llama_sampler_init_mirostat(C.int32_t(nVocab), C.uint32_t(seed),
		C.float(tau), C.float(eta), C.int32_t(m)), false, true)
}

// NewMirostatV2Sampler is Mirostat 2.0 (llama_sampler_init_mirostat_v2).
func NewMirostatV2Sampler(seed uint32, tau, eta float32) (*Sampler, error) {
	return newSampler(C.llama_sampler_init_mirostat_v2(C.uint32_t(seed), C.float(tau), C.float(eta)), false, true)
}

// Samplers that filter or reshape the candidates; put them before a selecting sampler.

// NewTopKSampler keeps the k most likely tokens (llama_sampler_init_top_k).
func NewTopKSampler(k int) (*Sampler, error) {
	return newSampler(C.llama_sampler_init_top_k(C.int32_t(k)), false, false)
}

// NewTopPSampler keeps the smallest set whose probability reaches p (llama_sampler_init_top_p).
func NewTopPSampler(p float32, minKeep int) (*Sampler, error) {
	return newSampler(C.llama_sampler_init_top_p(C.float(p), C.size_t(minKeep)), false, false)
}

// NewMinPSampler drops tokens below p times the top probability (llama_sampler_init_min_p).
func NewMinPSampler(p float32, minKeep int) (*Sampler, error) {
	return newSampler(C.llama_sampler_init_min_p(C.float(p), C.size_t(minKeep)), false, false)
}

// NewTypicalSampler is locally typical sampling (llama_sampler_init_typical).
func NewTypicalSampler(p float32, minKeep int) (*Sampler, error) {
	return newSampler(C.llama_sampler_init_typical(C.float(p), C.size_t(minKeep)), false, false)
}

// NewTempSampler scales logits by 1/t (llama_sampler_init_temp).
func NewTempSampler(t float32) (*Sampler, error) {
	return newSampler(C.llama_sampler_init_temp(C.float(t)), false, false)
}

// NewTempExtSampler is dynamic temperature (llama_sampler_init_temp_ext).
func NewTempExtSampler(t, delta, exponent float32) (*Sampler, error) {
	return newSampler(C.llama_sampler_init_temp_ext(C.float(t), C.float(delta), C.float(exponent)), false, false)
}

// NewXTCSampler is exclude-top-choices sampling (llama_sampler_init_xtc).
func NewXTCSampler(p, t float32, minKeep int, seed uint32) (*Sampler, error) {
	return newSampler(C.llama_sampler_init_xtc(C.float(p), C.float(t), C.size_t(minKeep), C.uint32_t(seed)), false, false)
}

// NewTopNSigmaSampler keeps tokens within n standard deviations of the top logit
// (llama_sampler_init_top_n_sigma).
func NewTopNSigmaSampler(n float32) (*Sampler, error) {
	return newSampler(C.llama_sampler_init_top_n_sigma(C.float(n)), false, false)
}

// NewPenaltiesSampler penalizes recently seen tokens (llama_sampler_init_penalties):
// lastN is how many recent tokens count (0 disables), repeat must be > 0 (1.0 disables),
// freq and present must be finite (0 disables). Apply top-k or top-p before it on large
// vocabularies.
func NewPenaltiesSampler(nVocab, lastN int, repeat, freq, present float32) (*Sampler, error) {
	return newSampler(C.llama_sampler_init_penalties(C.int32_t(nVocab), C.int32_t(lastN),
		C.float(repeat), C.float(freq), C.float(present)), false, false)
}

// NewLogitBiasSampler adds a fixed bias to chosen tokens' logits (llama_sampler_init_logit_bias).
// Tokens outside [0, nVocab) are rejected with ErrInvalidToken.
func NewLogitBiasSampler(nVocab int, biases []LogitBias) (*Sampler, error) {
	c := make([]C.llama_logit_bias, len(biases))
	for i, b := range biases {
		if b.Token < 0 || int(b.Token) >= nVocab {
			return nil, ErrInvalidToken
		}
		c[i].token = C.llama_token(b.Token)
		c[i].bias = C.float(b.Bias)
	}
	var p *C.llama_logit_bias
	if len(c) > 0 {
		p = (*C.llama_logit_bias)(unsafe.Pointer(&c[0]))
	}
	return newSampler(C.llama_sampler_init_logit_bias(C.int32_t(nVocab), C.int32_t(len(c)), p), false, false)
}
