package cria

import (
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"
)

// generate decodes a prompt then n single-token steps with greedy sampling.
func generateSteps(t *testing.T, c *Context, b *Batch, chain *Sampler, n int) {
	t.Helper()
	prompt := decodePrompt(t, c, b, "Once upon a time")
	for i := 0; i < n; i++ {
		tok, err := chain.Sample(c, -1)
		require.NoError(t, err)
		b.Clear()
		_, err = b.Add(0, tok, Pos(len(prompt)+i), true)
		require.NoError(t, err)
		require.NoError(t, c.Decode(b))
	}
}

func captureLogs(t *testing.T) func() string {
	t.Helper()
	var mu sync.Mutex
	var sb strings.Builder
	SetLogger(func(_ LogLevel, text string) {
		mu.Lock()
		defer mu.Unlock()
		sb.WriteString(text)
	})
	t.Cleanup(func() { SetLogger(nil) })
	return func() string {
		mu.Lock()
		defer mu.Unlock()
		return sb.String()
	}
}

func TestContextPerf(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)

	run := func(noPerf bool) PerfContext {
		p := singleThreadParams()
		p.NoPerf = noPerf
		c := newTestContext(t, m, p)
		b := newTestBatch(t, c)
		chain := chainOf(t, func() (*Sampler, error) { return NewGreedySampler() })
		generateSteps(t, c, b, chain, 3)
		perf, err := c.Perf()
		require.NoError(t, err)
		return perf
	}

	on := run(false)
	require.Equal(t, 5, on.NPromptEval, "the prompt has 5 tokens")
	require.Positive(t, on.NEval)
	require.Positive(t, on.PromptEvalMS)
	require.Positive(t, on.EvalMS)
	require.Positive(t, on.LoadMS)

	off := run(true) // the default: counters are kept, timings are not measured
	require.Equal(t, 5, off.NPromptEval)
	require.Zero(t, off.PromptEvalMS)
	require.Zero(t, off.EvalMS)
}

func TestContextPerfReset(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	p := singleThreadParams()
	p.NoPerf = false
	c := newTestContext(t, m, p)
	b := newTestBatch(t, c)
	chain := chainOf(t, func() (*Sampler, error) { return NewGreedySampler() })
	generateSteps(t, c, b, chain, 2)

	require.NoError(t, c.PerfReset())
	perf, err := c.Perf()
	require.NoError(t, err)
	require.Zero(t, perf.PromptEvalMS)
	require.Zero(t, perf.EvalMS)
	require.LessOrEqual(t, perf.NPromptEval, 1, "llama.cpp clamps the counters to at least 1 after a reset")
}

func TestContextPerfPrintGoesThroughLogger(t *testing.T) {
	LeakCheck(t)
	logs := captureLogs(t)
	m := loadTestModel(t)
	p := singleThreadParams()
	p.NoPerf = false
	c := newTestContext(t, m, p)
	b := newTestBatch(t, c)
	chain := chainOf(t, func() (*Sampler, error) { return NewGreedySampler() })
	generateSteps(t, c, b, chain, 2)

	require.NoError(t, c.PerfPrint())
	require.Contains(t, logs(), "eval time")
}

func TestSamplerPerf(t *testing.T) {
	LeakCheck(t)
	logs := captureLogs(t)
	m := loadTestModel(t)
	c := newTestContext(t, m, singleThreadParams())
	b := newTestBatch(t, c)
	chain, err := NewSamplerChain(SamplerChainParams{NoPerf: false})
	require.NoError(t, err)
	t.Cleanup(func() { _ = chain.Close() })
	g, err := NewGreedySampler()
	require.NoError(t, err)
	require.NoError(t, chain.Add(g))
	generateSteps(t, c, b, chain, 3)

	perf, err := chain.Perf()
	require.NoError(t, err)
	require.Equal(t, 3, perf.NSample, "one sample per generated step")
	require.GreaterOrEqual(t, perf.SampleMS, 0.0)

	require.NoError(t, chain.PerfPrint())
	require.Contains(t, logs(), "samplers time")

	require.NoError(t, chain.PerfReset())
	perf, err = chain.Perf()
	require.NoError(t, err)
	require.Zero(t, perf.NSample)
}

func TestSamplerPerfNeedsAChain(t *testing.T) {
	LeakCheck(t)
	g, err := NewGreedySampler()
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Close() })

	// llama.cpp only supports the perf functions on chains; elsewhere it would misread memory.
	_, err = g.Perf()
	require.ErrorIs(t, err, ErrInvalidSampler)
	require.ErrorIs(t, g.PerfPrint(), ErrInvalidSampler)
	require.ErrorIs(t, g.PerfReset(), ErrInvalidSampler)

	require.NoError(t, g.Close())
	_, err = g.Perf()
	require.ErrorIs(t, err, ErrClosed)
}

func TestPerfOnClosedContext(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	c, err := NewContext(m, singleThreadParams())
	require.NoError(t, err)
	require.NoError(t, c.Close())
	_, err = c.Perf()
	require.ErrorIs(t, err, ErrClosed)
	require.ErrorIs(t, c.PerfPrint(), ErrClosed)
	require.ErrorIs(t, c.PerfReset(), ErrClosed)
}

func TestLogitsAll(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	c := newTestContext(t, m, singleThreadParams())
	b := newTestBatch(t, c)
	v, err := m.Vocab()
	require.NoError(t, err)

	toks, err := v.Tokenize("Once upon a time", true, false)
	require.NoError(t, err)
	b.Clear()
	for i, tok := range toks {
		_, err := b.Add(0, tok, Pos(i), true) // logits for every token
		require.NoError(t, err)
	}
	require.NoError(t, c.Decode(b))

	n := len(toks)
	all, err := c.LogitsAll(n)
	require.NoError(t, err)
	require.Len(t, all, n*512)
	requireFinite(t, all)
	for i := 0; i < n; i++ {
		row, err := c.Logits(i)
		require.NoError(t, err)
		require.Equal(t, row, all[i*512:(i+1)*512], "row %d matches Logits(%d)", i, i)
	}

	first, err := c.LogitsAll(1)
	require.NoError(t, err)
	require.Equal(t, all[:512], first)

	empty, err := c.LogitsAll(0)
	require.NoError(t, err)
	require.Empty(t, empty)

	_, err = c.LogitsAll(n + 1) // more rows than outputs would read past the buffer
	require.ErrorIs(t, err, ErrNoOutput)
	_, err = c.LogitsAll(-1)
	require.ErrorIs(t, err, ErrInvalidArgument)
}

func TestEmbeddingsAllAndSetEmbeddings(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	p := singleThreadParams()
	p.Embeddings = false
	p.Pooling = PoolingNone
	c := newTestContext(t, m, p)
	b := newTestBatch(t, c)
	v, err := m.Vocab()
	require.NoError(t, err)
	toks, err := v.Tokenize("Once upon a time", true, false)
	require.NoError(t, err)
	fill := func() {
		b.Clear()
		for i, tok := range toks {
			_, err := b.Add(0, tok, Pos(i), true)
			require.NoError(t, err)
		}
	}

	require.NoError(t, c.SetEmbeddings(true))
	fill()
	require.NoError(t, c.Decode(b))
	n, dim := len(toks), m.NEmbd()
	all, err := c.EmbeddingsAll(n)
	require.NoError(t, err)
	require.Len(t, all, n*dim)
	requireFinite(t, all)
	last, err := c.Embeddings(n - 1)
	require.NoError(t, err)
	require.Equal(t, last, all[(n-1)*dim:])

	_, err = c.EmbeddingsAll(n + 1)
	require.ErrorIs(t, err, ErrNoOutput)
	_, err = c.EmbeddingsAll(-1)
	require.ErrorIs(t, err, ErrInvalidArgument)
	empty, err := c.EmbeddingsAll(0)
	require.NoError(t, err)
	require.Empty(t, empty)
}

func TestSetCausalAttn(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	c := newTestContext(t, m, singleThreadParams())
	require.True(t, c.CausalAttn())
	require.NoError(t, c.SetCausalAttn(false))
	require.False(t, c.CausalAttn())
	require.NoError(t, c.SetCausalAttn(true))
	require.True(t, c.CausalAttn())

	require.NoError(t, c.Close())
	require.ErrorIs(t, c.SetCausalAttn(true), ErrClosed)
	require.ErrorIs(t, c.SetEmbeddings(true), ErrClosed)
	_, err := c.LogitsAll(1)
	require.ErrorIs(t, err, ErrClosed)
	_, err = c.EmbeddingsAll(1)
	require.ErrorIs(t, err, ErrClosed)
}
