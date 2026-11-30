package cria

// #include "llama.h"
import "C"

// PerfContext holds a context's timing and counters (llama_perf_context_data). It is only
// filled when the context was created with ContextParams.NoPerf false (the default is true).
// llama.cpp advises doing your own measurements in applications; this is mainly for
// diagnostics.
type PerfContext struct {
	StartMS       float64 // absolute start time, ms
	LoadMS        float64 // time to load the model, ms
	PromptEvalMS  float64 // time spent processing the prompt, ms
	EvalMS        float64 // time spent generating tokens, ms
	NPromptEval   int     // prompt tokens processed
	NEval         int     // generated tokens
	NReused       int     // times a ggml compute graph was reused
	NReallocsSame int     // graph reallocations with an unchanged graph size
	NReallocsDiff int     // graph reallocations with a changed graph size
}

// Perf returns the context's counters (llama_perf_context).
func (c *Context) Perf() (PerfContext, error) {
	if err := c.check(); err != nil {
		return PerfContext{}, err
	}
	d := C.llama_perf_context(c.ptr)
	return PerfContext{
		StartMS:       float64(d.t_start_ms),
		LoadMS:        float64(d.t_load_ms),
		PromptEvalMS:  float64(d.t_p_eval_ms),
		EvalMS:        float64(d.t_eval_ms),
		NPromptEval:   int(d.n_p_eval),
		NEval:         int(d.n_eval),
		NReused:       int(d.n_reused),
		NReallocsSame: int(d.n_reallocs_same),
		NReallocsDiff: int(d.n_reallocs_diff),
	}, nil
}

// PerfPrint writes the context's timings through llama.cpp's logger (llama_perf_context_print),
// so SetLogger sees them.
func (c *Context) PerfPrint() error {
	if err := c.check(); err != nil {
		return err
	}
	C.llama_perf_context_print(c.ptr)
	return nil
}

// PerfReset zeroes the context's counters (llama_perf_context_reset).
func (c *Context) PerfReset() error {
	if err := c.check(); err != nil {
		return err
	}
	C.llama_perf_context_reset(c.ptr)
	return nil
}

// PerfSampler holds a sampler chain's timing (llama_perf_sampler_data). It is only filled when
// the chain was created with SamplerChainParams.NoPerf false (the default is true).
type PerfSampler struct {
	SampleMS float64 // time spent sampling, ms
	NSample  int     // tokens sampled
}

// Perf returns the chain's counters (llama_perf_sampler). llama.cpp only supports this on
// chains created with NewSamplerChain; any other sampler returns ErrInvalidSampler.
func (s *Sampler) Perf() (PerfSampler, error) {
	if err := s.checkChain(); err != nil {
		return PerfSampler{}, err
	}
	d := C.llama_perf_sampler(s.ptr)
	return PerfSampler{SampleMS: float64(d.t_sample_ms), NSample: int(d.n_sample)}, nil
}

// PerfPrint writes the chain's timings through llama.cpp's logger (llama_perf_sampler_print).
func (s *Sampler) PerfPrint() error {
	if err := s.checkChain(); err != nil {
		return err
	}
	C.llama_perf_sampler_print(s.ptr)
	return nil
}

// PerfReset zeroes the chain's counters (llama_perf_sampler_reset).
func (s *Sampler) PerfReset() error {
	if err := s.checkChain(); err != nil {
		return err
	}
	C.llama_perf_sampler_reset(s.ptr)
	return nil
}

func (s *Sampler) checkChain() error {
	if s == nil || s.closed.Load() {
		return ErrClosed
	}
	if !s.chain {
		return ErrInvalidSampler
	}
	return nil
}

// SetEmbeddings chooses whether the context outputs embeddings (llama_set_embeddings).
func (c *Context) SetEmbeddings(on bool) error {
	if err := c.check(); err != nil {
		return err
	}
	C.llama_set_embeddings(c.ptr, C.bool(on))
	return nil
}

// SetCausalAttn chooses between causal and non-causal attention (llama_set_causal_attn).
func (c *Context) SetCausalAttn(on bool) error {
	if err := c.check(); err != nil {
		return err
	}
	C.llama_set_causal_attn(c.ptr, C.bool(on))
	return nil
}

// LogitsAll returns a copy of the logits of the first n outputs of the last Decode, one row of
// NVocab floats per output, in the order the outputs were requested (llama_get_logits). n counts
// outputs, not batch positions, and must not exceed the number of tokens that had logits
// requested (Batch.Outputs); otherwise ErrNoOutput is returned instead of reading past the
// buffer. A batch with no output flagged reports none, even though llama.cpp may still compute
// the last token's logits: use Logits(-1) for that.
func (c *Context) LogitsAll(n int) ([]float32, error) {
	if err := c.check(); err != nil {
		return nil, err
	}
	if n < 0 {
		return nil, ErrInvalidArgument
	}
	if n > c.nOutputs {
		return nil, ErrNoOutput
	}
	if n == 0 {
		return []float32{}, nil
	}
	p := C.llama_get_logits(c.ptr)
	if p == nil {
		return nil, ErrNoOutput
	}
	return appendFloats(nil, p, n*c.nVocab), nil
}

// EmbeddingsAll returns a copy of the embeddings of the first n outputs of the last Decode, one
// row of NEmbd floats per output (llama_get_embeddings). Like LogitsAll, n counts outputs and
// is bounded by Batch.Outputs; ErrNoOutput is also returned when the context outputs no
// embeddings.
func (c *Context) EmbeddingsAll(n int) ([]float32, error) {
	if err := c.check(); err != nil {
		return nil, err
	}
	if n < 0 {
		return nil, ErrInvalidArgument
	}
	if n > c.nOutputs {
		return nil, ErrNoOutput
	}
	if n == 0 {
		return []float32{}, nil
	}
	p := C.llama_get_embeddings(c.ptr)
	if p == nil {
		return nil, ErrNoOutput
	}
	return appendFloats(nil, p, n*c.model.NEmbd()), nil
}
