package cria

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// chainOf builds a chain from the given samplers (moved into it, in order) and closes it at
// the end of the test.
func chainOf(t *testing.T, build ...func() (*Sampler, error)) *Sampler {
	t.Helper()
	chain, err := NewSamplerChain(DefaultSamplerChainParams())
	require.NoError(t, err)
	t.Cleanup(func() { _ = chain.Close() })
	for _, f := range build {
		s, err := f()
		require.NoError(t, err)
		require.NoError(t, chain.Add(s))
	}
	return chain
}

// promptContext decodes a prompt and leaves logits for its last token.
func promptContext(t *testing.T, text string) (*Context, *Batch, []Token) {
	t.Helper()
	m := loadTestModel(t)
	c := newTestContext(t, m, singleThreadParams())
	b := newTestBatch(t, c)
	return c, b, decodePrompt(t, c, b, text)
}

func TestGreedySamplerPicksArgmax(t *testing.T) {
	LeakCheck(t)
	c, _, _ := promptContext(t, "Once upon a time")
	logits, err := c.Logits(-1)
	require.NoError(t, err)

	g, err := NewGreedySampler()
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Close() })
	require.Contains(t, g.Name(), "greedy")

	tok, err := g.Sample(c, -1)
	require.NoError(t, err)
	require.Equal(t, argmax(logits), tok)
}

func TestChainOwnership(t *testing.T) {
	LeakCheck(t)
	chain, err := NewSamplerChain(DefaultSamplerChainParams())
	require.NoError(t, err)
	topK, err := NewTopKSampler(10)
	require.NoError(t, err)
	greedy, err := NewGreedySampler()
	require.NoError(t, err)
	require.EqualValues(t, 3, LiveHandles()["sampler"])

	require.NoError(t, chain.Add(topK))
	require.NoError(t, chain.Add(greedy))
	require.Equal(t, 2, chain.N())
	require.EqualValues(t, 1, LiveHandles()["sampler"], "added samplers belong to the chain")

	require.NoError(t, topK.Close(), "closing a moved sampler is a no-op")
	require.ErrorIs(t, chain.Add(topK), ErrClosed)
	_, err = topK.Clone()
	require.ErrorIs(t, err, ErrClosed)

	require.NoError(t, chain.Close())
	require.NoError(t, chain.Close()) // idempotent
	require.EqualValues(t, 0, LiveHandles()["sampler"])
}

func TestSamplerAddErrors(t *testing.T) {
	LeakCheck(t)
	g, err := NewGreedySampler()
	require.NoError(t, err)
	other, err := NewTopKSampler(5)
	require.NoError(t, err)
	chain, err := NewSamplerChain(DefaultSamplerChainParams())
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Close(); _ = other.Close(); _ = chain.Close() })

	require.ErrorIs(t, g.Add(other), ErrInvalidSampler, "only chains accept samplers")
	require.ErrorIs(t, chain.Add(chain), ErrInvalidSampler, "a chain cannot contain itself")
	require.ErrorIs(t, chain.Add(nil), ErrClosed)
}

func TestSamplerWithoutSelectorDoesNotAbort(t *testing.T) {
	LeakCheck(t)
	c, _, _ := promptContext(t, "Once upon a time")

	// llama.cpp would abort the process: nothing in this chain picks a token.
	chain := chainOf(t,
		func() (*Sampler, error) { return NewTempSampler(0.8) },
		func() (*Sampler, error) { return NewTopKSampler(5) })
	_, err := chain.Sample(c, -1)
	require.ErrorIs(t, err, ErrNoSelectSampler)

	temp, err := NewTempSampler(1)
	require.NoError(t, err)
	t.Cleanup(func() { _ = temp.Close() })
	_, err = temp.Sample(c, -1)
	require.ErrorIs(t, err, ErrNoSelectSampler)
}

func TestSampleWithoutLogitsDoesNotAbort(t *testing.T) {
	LeakCheck(t)
	c, _, _ := promptContext(t, "Once upon a time") // logits only for the last token
	g := chainOf(t, func() (*Sampler, error) { return NewGreedySampler() })

	_, err := g.Sample(c, 0) // llama.cpp would abort here
	require.ErrorIs(t, err, ErrNoOutput)
}

func TestSampleOnClosedContext(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	c, err := NewContext(m, singleThreadParams())
	require.NoError(t, err)
	require.NoError(t, c.Close())
	g := chainOf(t, func() (*Sampler, error) { return NewGreedySampler() })

	_, err = g.Sample(c, -1)
	require.ErrorIs(t, err, ErrClosed)
}

func TestDistSamplerSeed(t *testing.T) {
	LeakCheck(t)
	c, _, _ := promptContext(t, "Once upon a time")

	draw := func(seed uint32) []Token {
		chain := chainOf(t,
			func() (*Sampler, error) { return NewTempSampler(2) }, // flatten: many candidates
			func() (*Sampler, error) { return NewDistSampler(seed) })
		var out []Token
		for i := 0; i < 20; i++ {
			tok, err := chain.Sample(c, -1)
			require.NoError(t, err)
			out = append(out, tok)
		}
		return out
	}
	require.Equal(t, draw(42), draw(42), "same seed, same draws")
	require.NotEqual(t, draw(42), draw(43), "different seeds should differ over 20 draws")

	d, err := NewDistSampler(1234)
	require.NoError(t, err)
	t.Cleanup(func() { _ = d.Close() })
	require.EqualValues(t, 1234, d.Seed())
}

func TestTopKOneEqualsGreedy(t *testing.T) {
	LeakCheck(t)
	c, _, _ := promptContext(t, "Once upon a time")
	logits, err := c.Logits(-1)
	require.NoError(t, err)

	chain := chainOf(t,
		func() (*Sampler, error) { return NewTopKSampler(1) },
		func() (*Sampler, error) { return NewDistSampler(DefaultSeed) })
	tok, err := chain.Sample(c, -1)
	require.NoError(t, err)
	require.Equal(t, argmax(logits), tok)
}

func TestPenaltiesChangeSelection(t *testing.T) {
	LeakCheck(t)
	c, _, _ := promptContext(t, "Once upon a time")
	chain := chainOf(t,
		func() (*Sampler, error) { return NewPenaltiesSampler(512, 64, 100, 0, 0) },
		func() (*Sampler, error) { return NewGreedySampler() })

	first, err := chain.Sample(c, -1)
	require.NoError(t, err)
	second, err := chain.Sample(c, -1) // same logits, but `first` is now penalized
	require.NoError(t, err)
	require.NotEqual(t, first, second)

	chain.Reset() // forget the history: back to the first choice
	again, err := chain.Sample(c, -1)
	require.NoError(t, err)
	require.Equal(t, first, again)
}

func TestLogitBiasForcesToken(t *testing.T) {
	LeakCheck(t)
	c, _, _ := promptContext(t, "Once upon a time")
	chain := chainOf(t,
		func() (*Sampler, error) { return NewLogitBiasSampler(512, []LogitBias{{Token: 7, Bias: 1000}}) },
		func() (*Sampler, error) { return NewGreedySampler() })
	tok, err := chain.Sample(c, -1)
	require.NoError(t, err)
	require.Equal(t, Token(7), tok)

	_, err = NewLogitBiasSampler(512, []LogitBias{{Token: 512, Bias: 1}})
	require.ErrorIs(t, err, ErrInvalidToken)
	empty, err := NewLogitBiasSampler(512, nil)
	require.NoError(t, err)
	require.NoError(t, empty.Close())
}

func TestCloneKeepsState(t *testing.T) {
	LeakCheck(t)
	c, _, _ := promptContext(t, "Once upon a time")
	chain := chainOf(t,
		func() (*Sampler, error) { return NewTempSampler(2) },
		func() (*Sampler, error) { return NewDistSampler(7) })
	clone, err := chain.Clone()
	require.NoError(t, err)
	t.Cleanup(func() { _ = clone.Close() })
	require.Equal(t, chain.N(), clone.N())

	a, err := chain.Sample(c, -1)
	require.NoError(t, err)
	b, err := clone.Sample(c, -1)
	require.NoError(t, err)
	require.Equal(t, a, b, "a clone starts from the same random state")
}

func TestAllSamplerConstructors(t *testing.T) {
	LeakCheck(t)
	c, _, _ := promptContext(t, "Once upon a time")
	for name, build := range map[string][]func() (*Sampler, error){
		"top_p":       {func() (*Sampler, error) { return NewTopPSampler(0.9, 1) }},
		"min_p":       {func() (*Sampler, error) { return NewMinPSampler(0.05, 1) }},
		"typical":     {func() (*Sampler, error) { return NewTypicalSampler(0.9, 1) }},
		"temp_ext":    {func() (*Sampler, error) { return NewTempExtSampler(0.8, 0.1, 1) }},
		"xtc":         {func() (*Sampler, error) { return NewXTCSampler(0.1, 0.1, 1, 1) }},
		"top_n_sigma": {func() (*Sampler, error) { return NewTopNSigmaSampler(2) }},
		"mirostat":    {func() (*Sampler, error) { return NewMirostatSampler(512, 1, 5, 0.1, 100) }},
		"mirostat_v2": {func() (*Sampler, error) { return NewMirostatV2Sampler(1, 5, 0.1) }},
	} {
		t.Run(name, func(t *testing.T) {
			steps := build
			// filters need a selecting sampler behind them; mirostat selects on its own
			if name != "mirostat" && name != "mirostat_v2" {
				steps = append(append([]func() (*Sampler, error){}, build...),
					func() (*Sampler, error) { return NewDistSampler(1) })
			}
			chain := chainOf(t, steps...)
			tok, err := chain.Sample(c, -1)
			require.NoError(t, err)
			require.True(t, tok >= 0 && tok < 512)
		})
	}
}

func TestGenerateText(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	v, err := m.Vocab()
	require.NoError(t, err)

	generate := func() string {
		c := newTestContext(t, m, singleThreadParams())
		b := newTestBatch(t, c)
		prompt := decodePrompt(t, c, b, "Once upon a time")
		g := chainOf(t, func() (*Sampler, error) { return NewGreedySampler() })

		out := append([]Token{}, prompt...)
		for i := 0; i < 24; i++ {
			tok, err := g.Sample(c, -1)
			require.NoError(t, err)
			if v.IsEOG(tok) {
				break
			}
			out = append(out, tok)
			b.Clear()
			_, err = b.Add(0, tok, Pos(len(out)-1), true)
			require.NoError(t, err)
			require.NoError(t, c.Decode(b))
		}
		text, err := v.Detokenize(out, true, false)
		require.NoError(t, err)
		return text
	}

	a, b := generate(), generate()
	require.Equal(t, a, b, "greedy generation is deterministic")
	require.Greater(t, len(a), len("Once upon a time"), "the model must have generated something")
	require.Contains(t, a, "Once upon a time")
	t.Logf("generated: %q", a)
}
