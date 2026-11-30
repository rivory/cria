package cria

/*
#include <stdlib.h>
#include "llama.h"

// Exception-safe wrappers from internal/shim.
int cria_sampler_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p);
struct llama_sampler * cria_sampler_init_grammar_lazy_patterns(
        const struct llama_vocab * vocab, const char * grammar_str, const char * grammar_root,
        const char ** trigger_patterns, size_t num_trigger_patterns,
        const llama_token * trigger_tokens, size_t num_trigger_tokens);
*/
import "C"

import "unsafe"

// DryMaxSeqBreakers is the maximum number of distinct DRY sequence breakers
// (LLAMA_DRY_MAX_SEQ_BREAKERS).
const DryMaxSeqBreakers = C.LLAMA_DRY_MAX_SEQ_BREAKERS

// boundSampler records the model whose vocabulary a sampler points into, so the sampler goes dead
// when the model is closed instead of reading freed memory.
func boundSampler(v *Vocab, ptr *C.struct_llama_sampler, chain, selects bool) (*Sampler, error) {
	s, err := newSampler(ptr, chain, selects)
	if err != nil {
		return nil, err
	}
	s.model = v.model
	return s, nil
}

// NewGrammarSampler constrains generation to a GBNF grammar (llama_sampler_init_grammar): tokens
// that cannot continue a string of the grammar are masked out. root names the start rule ("root"
// when empty). An empty grammar allows everything. A grammar that does not parse, or has no root
// rule, returns ErrGrammar; llama.cpp explains why through the logger. Put it before a selecting
// sampler in the chain. The sampler holds the model's vocabulary: it stops working when the model is
// closed.
//
// A grammar sampler is stateful: it follows the generated text. Sample feeds it the token it picks;
// call Reset to start a new generation.
func NewGrammarSampler(vocab *Vocab, grammar, root string) (*Sampler, error) {
	if !vocab.live() {
		return nil, ErrClosed
	}
	if root == "" {
		root = "root"
	}
	cg, cr := C.CString(grammar), C.CString(root)
	defer C.free(unsafe.Pointer(cg))
	defer C.free(unsafe.Pointer(cr))
	ptr := C.llama_sampler_init_grammar(vocab.ptr, cg, cr)
	if ptr == nil {
		return nil, ErrGrammar
	}
	return boundSampler(vocab, ptr, false, false)
}

// NewLazyGrammarSampler is a grammar that only starts constraining once the output matches a
// trigger, for example a tool-call marker (llama_sampler_init_grammar_lazy_patterns). Until then
// generation is unconstrained. triggerPatterns are regular expressions matched from the start of
// the generated text; the grammar is then fed from the first match group. triggerTokens are tokens
// that trigger it, fed from the token itself. At least one trigger is required. An invalid grammar
// or pattern returns ErrGrammar.
func NewLazyGrammarSampler(vocab *Vocab, grammar, root string, triggerPatterns []string, triggerTokens []Token) (*Sampler, error) {
	if !vocab.live() {
		return nil, ErrClosed
	}
	if len(triggerPatterns)+len(triggerTokens) == 0 {
		return nil, ErrInvalidArgument
	}
	for _, t := range triggerTokens {
		if t < 0 || int(t) >= vocab.NTokens() {
			return nil, ErrInvalidToken
		}
	}
	if root == "" {
		root = "root"
	}
	cg, cr := C.CString(grammar), C.CString(root)
	defer C.free(unsafe.Pointer(cg))
	defer C.free(unsafe.Pointer(cr))

	pats, free := cStringArray(triggerPatterns)
	defer free()
	var toks *C.llama_token
	if len(triggerTokens) > 0 {
		toks = (*C.llama_token)(unsafe.Pointer(&triggerTokens[0]))
	}
	ptr := C.cria_sampler_init_grammar_lazy_patterns(vocab.ptr, cg, cr,
		pats, C.size_t(len(triggerPatterns)), toks, C.size_t(len(triggerTokens)))
	if ptr == nil {
		return nil, ErrGrammar
	}
	return boundSampler(vocab, ptr, false, false)
}

// cStringArray copies strings into a C array of C strings; call the returned function to free it.
func cStringArray(items []string) (**C.char, func()) {
	if len(items) == 0 {
		return nil, func() {}
	}
	arr := (**C.char)(C.malloc(C.size_t(len(items)) * C.size_t(unsafe.Sizeof((*C.char)(nil)))))
	slice := unsafe.Slice(arr, len(items))
	for i, it := range items {
		slice[i] = C.CString(it)
	}
	return arr, func() {
		for _, p := range slice {
			C.free(unsafe.Pointer(p))
		}
		C.free(unsafe.Pointer(arr))
	}
}

// NewDRYSampler penalizes repeating sequences (llama_sampler_init_dry): a token that would extend
// a repetition longer than allowedLength is penalized by multiplier * base^(length-allowedLength),
// looking at the last penaltyLastN tokens. DRY is disabled (the sampler does nothing) when
// multiplier is 0, base is below 1, or penaltyLastN is 0 or negative: llama.cpp does not treat
// -1 as "the whole context". seqBreakers are strings that end a sequence, such as "\n"; empty
// ones are ignored and duplicates counted once. At most DryMaxSeqBreakers distinct breakers are
// allowed (ErrInvalidArgument otherwise). Apply top-k or top-p first on large vocabularies.
func NewDRYSampler(vocab *Vocab, multiplier, base float32, allowedLength, penaltyLastN int, seqBreakers []string) (*Sampler, error) {
	if !vocab.live() {
		return nil, ErrClosed
	}
	seen := map[string]bool{}
	var breakers []string
	for _, b := range seqBreakers {
		if b != "" && !seen[b] { // llama.cpp skips empty breakers
			seen[b] = true
			breakers = append(breakers, b)
		}
	}
	if len(breakers) > DryMaxSeqBreakers {
		return nil, ErrInvalidArgument
	}
	arr, free := cStringArray(breakers)
	defer free()
	ptr := C.llama_sampler_init_dry(vocab.ptr, C.float(multiplier), C.float(base),
		C.int32_t(allowedLength), C.int32_t(penaltyLastN), arr, C.size_t(len(breakers)))
	return boundSampler(vocab, ptr, false, false)
}

// NewAdaptivePSampler picks tokens near a target probability over time (llama_sampler_init_adaptive_p).
// target is in [0, 1] (negative disables), decay in [0, 0.99] sets how many recent tokens the
// moving average covers. It selects a token itself, so it must be last in the chain, usually after
// a min-p sampler.
func NewAdaptivePSampler(target, decay float32, seed uint32) (*Sampler, error) {
	return newSampler(C.llama_sampler_init_adaptive_p(C.float(target), C.float(decay), C.uint32_t(seed)), false, true)
}

// NewInfillSampler is for fill-in-the-middle generation (llama_sampler_init_infill): after top-k
// and top-p it picks an end-of-generation token when those are likely enough, merges tokens with
// the same prefix and discards unlikely non-EOG tokens.
func NewInfillSampler(vocab *Vocab) (*Sampler, error) {
	if !vocab.live() {
		return nil, ErrClosed
	}
	return boundSampler(vocab, C.llama_sampler_init_infill(vocab.ptr), false, false)
}

// At returns the i-th sampler of a chain as a borrowed view (llama_sampler_chain_get): you can
// inspect or reset it, but the chain still owns it. Close on a view does nothing, and views stop
// working when the chain is closed or the sampler is removed with Remove.
func (s *Sampler) At(i int) (*Sampler, error) {
	if !s.live() {
		return nil, ErrClosed
	}
	if !s.chain {
		return nil, ErrInvalidSampler
	}
	if i < 0 || i >= len(s.kids) {
		return nil, ErrInvalidArgument
	}
	ptr := C.llama_sampler_chain_get(s.ptr, C.int32_t(i))
	if ptr == nil {
		return nil, ErrInvalidArgument
	}
	view := &Sampler{ptr: ptr, chain: s.kids[i].chain, selects: s.kids[i].selects, model: s.model, parent: s}
	s.views = append(s.views, view)
	return view, nil
}

// Remove takes the i-th sampler out of a chain and returns it, owned by the caller again
// (llama_sampler_chain_remove). Views obtained with At are invalidated.
func (s *Sampler) Remove(i int) (*Sampler, error) {
	if !s.live() {
		return nil, ErrClosed
	}
	if !s.chain {
		return nil, ErrInvalidSampler
	}
	if i < 0 || i >= len(s.kids) {
		return nil, ErrInvalidArgument
	}
	ptr := C.llama_sampler_chain_remove(s.ptr, C.int32_t(i))
	if ptr == nil {
		return nil, ErrInvalidArgument
	}
	for _, v := range s.views {
		v.closed.Store(true)
		v.ptr = nil
	}
	s.views = nil
	k := s.kids[i]
	s.kids = append(s.kids[:i], s.kids[i+1:]...)
	s.selects = false
	for _, other := range s.kids {
		s.selects = s.selects || other.selects
	}
	removed, err := newSampler(ptr, k.chain, k.selects)
	if err != nil {
		return nil, err
	}
	removed.model = s.model
	return removed, nil
}

// Candidate is one token with its logit and probability (llama_token_data).
type Candidate struct {
	Token Token
	Logit float32
	P     float32
}

// Apply runs the sampler on a list of candidates (llama_sampler_apply) and returns the resulting
// candidates, which the sampler may have reordered or filtered, and the index of the token a
// selecting sampler (greedy, dist, mirostat, ...) picked in that result, or -1 when none did. It
// lets you run samplers on logits you computed yourself. A grammar sampler needs the candidates'
// tokens to be valid vocabulary ids, which is checked for samplers bound to a model. ErrSamplerRejected
// means llama.cpp threw inside the sampler.
func (s *Sampler) Apply(candidates []Candidate) ([]Candidate, int, error) {
	if !s.live() {
		return nil, -1, ErrClosed
	}
	n := len(candidates)
	if n == 0 {
		return nil, -1, ErrInvalidArgument
	}
	if s.model != nil {
		v, err := s.model.Vocab()
		if err != nil {
			return nil, -1, err
		}
		for _, c := range candidates {
			if c.Token < 0 || int(c.Token) >= v.NTokens() {
				return nil, -1, ErrInvalidToken
			}
		}
	}
	size := C.size_t(n) * C.size_t(unsafe.Sizeof(C.llama_token_data{}))
	mem := C.malloc(size)
	defer C.free(mem)
	data := unsafe.Slice((*C.llama_token_data)(mem), n)
	for i, c := range candidates {
		data[i] = C.llama_token_data{id: C.llama_token(c.Token), logit: C.float(c.Logit), p: C.float(c.P)}
	}
	arr := C.llama_token_data_array{data: (*C.llama_token_data)(mem), size: C.size_t(n), selected: -1}
	if C.cria_sampler_apply(s.ptr, &arr) != 0 {
		return nil, -1, ErrSamplerRejected
	}
	out := make([]Candidate, int(arr.size))
	for i, d := range unsafe.Slice(arr.data, int(arr.size)) {
		out[i] = Candidate{Token: Token(d.id), Logit: float32(d.logit), P: float32(d.p)}
	}
	return out, int(arr.selected), nil
}
