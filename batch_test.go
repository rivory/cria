package cria

import (
	"math"
	"testing"

	"github.com/stretchr/testify/require"
)

func singleThreadParams() ContextParams {
	p := DefaultContextParams()
	p.NThreads = 1
	p.NThreadsBatch = 1
	return p
}

func newTestContext(t *testing.T, m *Model, p ContextParams) *Context {
	t.Helper()
	c, err := NewContext(m, p)
	require.NoError(t, err)
	t.Cleanup(func() { _ = c.Close() })
	return c
}

func newTestBatch(t *testing.T, c *Context) *Batch {
	t.Helper()
	b, err := NewBatch(c)
	require.NoError(t, err)
	t.Cleanup(func() { _ = b.Close() })
	return b
}

// decodePrompt tokenizes text, decodes it in one batch with logits on the last token only.
func decodePrompt(t *testing.T, c *Context, b *Batch, text string) []Token {
	t.Helper()
	v, err := c.Model().Vocab()
	require.NoError(t, err)
	toks, err := v.Tokenize(text, true, false)
	require.NoError(t, err)
	b.Clear()
	for i, tok := range toks {
		_, err := b.Add(0, tok, Pos(i), i == len(toks)-1)
		require.NoError(t, err)
	}
	require.NoError(t, c.Decode(b))
	return toks
}

func argmax(x []float32) Token {
	best := 0
	for i, v := range x {
		if v > x[best] {
			best = i
		}
	}
	return Token(best)
}

func requireFinite(t *testing.T, x []float32) {
	t.Helper()
	for i, v := range x {
		require.Falsef(t, math.IsNaN(float64(v)) || math.IsInf(float64(v), 0), "value %d is not finite", i)
	}
}

func TestBatchAddErrors(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	p := singleThreadParams()
	p.NBatch = 8
	c := newTestContext(t, m, p)
	b := newTestBatch(t, c)

	_, err := b.Add(0, TokenNull, 0, false)
	require.ErrorIs(t, err, ErrInvalidToken)
	_, err = b.Add(0, 512, 0, false) // vocabulary has 512 tokens: ids 0..511
	require.ErrorIs(t, err, ErrInvalidToken)
	_, err = b.Add(5, 1, 0, false) // only sequence 0 exists (NSeqMax = 1)
	require.ErrorIs(t, err, ErrInvalidSeq)
	require.ErrorIs(t, b.SetPos(99, 0), ErrInvalidIndex)
	require.ErrorIs(t, b.SetOutputLogits(99, true), ErrInvalidIndex)

	for i := 0; i < 8; i++ {
		idx, err := b.Add(0, 1, Pos(i), false)
		require.NoError(t, err)
		require.Equal(t, i, idx)
	}
	_, err = b.Add(0, 1, 8, false)
	require.ErrorIs(t, err, ErrBatchFull)

	b.Clear()
	_, err = b.Add(0, 1, 0, false)
	require.NoError(t, err)
}

func TestDecodePromptProducesLogits(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	c := newTestContext(t, m, singleThreadParams())
	b := newTestBatch(t, c)

	decodePrompt(t, c, b, "Once upon a time")
	c.Synchronize()

	logits, err := c.Logits(-1)
	require.NoError(t, err)
	require.Len(t, logits, 512)
	requireFinite(t, logits)

	_, err = c.Logits(0) // logits were only requested for the last token
	require.ErrorIs(t, err, ErrNoOutput)
}

func TestGreedyGenerationIsDeterministic(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)

	generate := func() ([]float32, []Token) {
		c := newTestContext(t, m, singleThreadParams())
		b := newTestBatch(t, c)
		prompt := decodePrompt(t, c, b, "Once upon a time")
		first, err := c.Logits(-1)
		require.NoError(t, err)

		var out []Token
		logits := first
		for i := 0; i < 8; i++ {
			next := argmax(logits)
			out = append(out, next)
			b.Clear()
			_, err := b.Add(0, next, Pos(len(prompt)+i), true)
			require.NoError(t, err)
			require.NoError(t, c.Decode(b))
			logits, err = c.Logits(-1)
			require.NoError(t, err)
		}
		return first, out
	}

	logits1, gen1 := generate()
	logits2, gen2 := generate()
	require.Equal(t, logits1, logits2, "same prompt, same threads: identical logits")
	require.Equal(t, gen1, gen2)
	require.Len(t, gen1, 8)
	for _, tok := range gen1 {
		require.True(t, tok >= 0 && tok < 512, "token %d out of vocabulary", tok)
	}
}

func TestDecodeNoKVSlot(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	p := singleThreadParams()
	p.NCtx = 256
	c := newTestContext(t, m, p)
	require.EqualValues(t, 256, c.NCtx())
	b := newTestBatch(t, c)

	pos := 0
	fill := func() error {
		b.Clear()
		for i := 0; i < 100; i++ {
			_, err := b.Add(0, 5, Pos(pos), false)
			require.NoError(t, err)
			pos++
		}
		return c.Decode(b)
	}
	require.NoError(t, fill())
	require.NoError(t, fill())
	require.ErrorIs(t, fill(), ErrNoKVSlot, "300 tokens do not fit in a 256-token context")
}

func TestDecodeEmptyBatch(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	c := newTestContext(t, m, singleThreadParams())
	b := newTestBatch(t, c)
	require.ErrorIs(t, c.Decode(b), ErrInvalidBatch)
}

func TestMultipleSequences(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	p := singleThreadParams()
	p.NSeqMax = 2
	c := newTestContext(t, m, p)
	b := newTestBatch(t, c)

	_, err := b.Add(0, 1, 0, true)
	require.NoError(t, err)
	_, err = b.Add(1, 1, 0, true) // independent second sequence
	require.NoError(t, err)
	require.NoError(t, c.Decode(b))

	for i := 0; i < 2; i++ {
		l, err := c.Logits(i)
		require.NoError(t, err)
		requireFinite(t, l)
	}
}

func TestAddSeqSharesTokenAcrossSequences(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	p := singleThreadParams()
	p.NSeqMax = 2
	p.KVUnified = true // a token shared by several sequences needs a unified KV cache
	c := newTestContext(t, m, p)
	b := newTestBatch(t, c)

	idx, err := b.Add(0, 1, 0, true)
	require.NoError(t, err)
	require.NoError(t, b.AddSeq(idx, 1))
	require.ErrorIs(t, b.AddSeq(99, 1), ErrInvalidIndex)
	require.NoError(t, c.Decode(b))

	l, err := c.Logits(0)
	require.NoError(t, err)
	requireFinite(t, l)
}

func TestEmbeddings(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	p := singleThreadParams()
	p.Embeddings = true
	p.Pooling = PoolingNone
	c := newTestContext(t, m, p)
	b := newTestBatch(t, c)

	v, err := m.Vocab()
	require.NoError(t, err)
	toks, err := v.Tokenize("Once upon a time", true, false)
	require.NoError(t, err)
	for i, tok := range toks {
		_, err := b.Add(0, tok, Pos(i), true)
		require.NoError(t, err)
	}
	require.NoError(t, c.Decode(b))

	e, err := c.Embeddings(-1)
	require.NoError(t, err)
	require.Len(t, e, m.NEmbd())
	requireFinite(t, e)

	_, err = c.EmbeddingsSeq(0) // no pooled embedding when pooling is none
	require.ErrorIs(t, err, ErrNoOutput)
}

func TestContextCloseWithOpenBatch(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	c, err := NewContext(m, singleThreadParams())
	require.NoError(t, err)
	b, err := NewBatch(c)
	require.NoError(t, err)

	require.ErrorIs(t, c.Close(), ErrInUse) // frees nothing
	require.NoError(t, b.Close())
	require.NoError(t, b.Close()) // idempotent
	require.NoError(t, c.Close())

	b2, err := NewBatch(c)
	require.ErrorIs(t, err, ErrClosed)
	require.Nil(t, b2)
	require.ErrorIs(t, c.Decode(nil), ErrClosed)
}

func TestProcessErrorWrapsCode(t *testing.T) {
	err := processErr(-3)
	require.ErrorIs(t, err, ErrProcessFailed)
	require.Contains(t, err.Error(), "-3")
	require.NoError(t, processErr(0))
}
