package cria

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func tokensOf(t *testing.T, m *Model, text string) []Token {
	t.Helper()
	v, err := m.Vocab()
	require.NoError(t, err)
	toks, err := v.Tokenize(text, true, false)
	require.NoError(t, err)
	return toks
}

func TestLogitsAllCountsOutputsNotBatchPositions(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	c := newTestContext(t, m, singleThreadParams())
	b := newTestBatch(t, c)
	toks := tokensOf(t, m, "Once upon a time") // 5 tokens
	require.Len(t, toks, 5)

	// Logits only for the last token: one output (batch index 4, output row 0). Asking for more
	// rows than outputs used to be accepted and read past the buffer.
	for i, tok := range toks {
		_, err := b.Add(0, tok, Pos(i), i == len(toks)-1)
		require.NoError(t, err)
	}
	require.Equal(t, 1, b.Outputs())
	require.NoError(t, c.Decode(b))

	one, err := c.LogitsAll(1)
	require.NoError(t, err)
	last, err := c.Logits(-1)
	require.NoError(t, err)
	require.Equal(t, last, one)
	for _, n := range []int{2, 4, 5, 6} {
		_, err := c.LogitsAll(n)
		require.ErrorIs(t, err, ErrNoOutput, "n=%d exceeds the single output", n)
	}

	// Two outputs, at batch positions 1 and 3.
	b.Clear()
	for i, tok := range toks {
		_, err := b.Add(0, tok, Pos(i), i == 1 || i == 3)
		require.NoError(t, err)
	}
	require.Equal(t, 2, b.Outputs())
	require.NoError(t, mustMemory(t, c).Clear(true))
	require.NoError(t, c.Decode(b))

	two, err := c.LogitsAll(2)
	require.NoError(t, err)
	require.Len(t, two, 2*512)
	row1, err := c.Logits(1)
	require.NoError(t, err)
	row3, err := c.Logits(3)
	require.NoError(t, err)
	require.Equal(t, row1, two[:512])
	require.Equal(t, row3, two[512:])
	_, err = c.LogitsAll(3)
	require.ErrorIs(t, err, ErrNoOutput)

	// a failed decode forgets the outputs
	b.Clear()
	require.ErrorIs(t, c.Decode(b), ErrInvalidBatch)
	_, err = c.LogitsAll(1)
	require.ErrorIs(t, err, ErrNoOutput)
}

func TestBatchTracksLenCapAndOutputs(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	p := singleThreadParams()
	p.NBatch = 16
	c := newTestContext(t, m, p)
	b := newTestBatch(t, c)

	require.Equal(t, 16, b.Cap())
	require.Zero(t, b.Len())
	require.Zero(t, b.Outputs())

	idx, err := b.Add(0, 1, 0, false)
	require.NoError(t, err)
	_, err = b.Add(0, 2, 1, true)
	require.NoError(t, err)
	require.Equal(t, 2, b.Len())
	require.Equal(t, 1, b.Outputs())

	require.NoError(t, b.SetOutputLogits(idx, true))
	require.Equal(t, 2, b.Outputs())
	require.NoError(t, b.SetOutputEmbd(idx, false)) // the two flags are the same output switch
	require.Equal(t, 1, b.Outputs())

	b.Clear()
	require.Zero(t, b.Len())
	require.Zero(t, b.Outputs())

	require.NoError(t, b.Close())
	require.Zero(t, b.Len())
	require.Zero(t, b.Cap())
}

func TestAddTokens(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	toks := tokensOf(t, m, "Once upon a time")

	// the same prompt through Add and through AddTokens must give identical logits
	viaAdd := func() []float32 {
		c := newTestContext(t, m, singleThreadParams())
		b := newTestBatch(t, c)
		for i, tok := range toks {
			_, err := b.Add(0, tok, Pos(i), i == len(toks)-1)
			require.NoError(t, err)
		}
		require.NoError(t, c.Decode(b))
		l, err := c.Logits(-1)
		require.NoError(t, err)
		return l
	}()

	c := newTestContext(t, m, singleThreadParams())
	b := newTestBatch(t, c)
	require.NoError(t, b.AddTokens(0, toks, 0, true))
	require.Equal(t, len(toks), b.Len())
	require.Equal(t, 1, b.Outputs(), "only the last token outputs logits")
	require.NoError(t, c.Decode(b))
	l, err := c.Logits(-1)
	require.NoError(t, err)
	require.Equal(t, viaAdd, l)

	mem := mustMemory(t, c)
	next, err := mem.NextPos(0)
	require.NoError(t, err)
	require.Equal(t, Pos(len(toks)), next)

	// continue generating at the next position
	b.Clear()
	require.NoError(t, b.AddTokens(0, []Token{toks[0]}, next, true))
	require.NoError(t, c.Decode(b))
	hi, err := mem.SeqPosMax(0)
	require.NoError(t, err)
	require.Equal(t, next, hi)

	// without logitsLast no token outputs
	b.Clear()
	require.NoError(t, b.AddTokens(0, toks, 0, false))
	require.Zero(t, b.Outputs())
}

func TestAddTokensIsAtomic(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	p := singleThreadParams()
	p.NBatch = 8
	c := newTestContext(t, m, p)
	b := newTestBatch(t, c)
	_, err := b.Add(0, 1, 0, false)
	require.NoError(t, err)

	tooMany := make([]Token, 8) // 1 + 8 > 8
	require.ErrorIs(t, b.AddTokens(0, tooMany, 1, true), ErrBatchFull)
	require.ErrorIs(t, b.AddTokens(0, []Token{1, 2, 512}, 1, true), ErrInvalidToken, "id 512 is outside the vocabulary")
	require.ErrorIs(t, b.AddTokens(0, []Token{1, -1}, 1, true), ErrInvalidToken)
	require.ErrorIs(t, b.AddTokens(3, []Token{1}, 1, true), ErrInvalidSeq)
	require.ErrorIs(t, b.AddTokens(-1, []Token{1}, 1, true), ErrInvalidSeq)
	require.Equal(t, 1, b.Len(), "a rejected call leaves the batch unchanged")

	require.NoError(t, b.AddTokens(0, nil, 1, true), "an empty slice is a no-op")
	require.Equal(t, 1, b.Len())
	require.NoError(t, b.AddTokens(0, make([]Token, 7), 1, false), "exactly fills the batch")
	require.Equal(t, 8, b.Len())
	require.ErrorIs(t, b.AddTokens(0, []Token{1}, 8, false), ErrBatchFull)
}

func TestMemoryNextPos(t *testing.T) {
	LeakCheck(t)
	c, _, prompt := promptContext(t, "Once upon a time")
	mem := mustMemory(t, c)

	next, err := mem.NextPos(0)
	require.NoError(t, err)
	require.Equal(t, Pos(len(prompt)), next)

	ok, err := mem.SeqRm(0, 3, -1)
	require.NoError(t, err)
	require.True(t, ok)
	next, err = mem.NextPos(0)
	require.NoError(t, err)
	require.Equal(t, Pos(3), next)

	require.NoError(t, mem.Clear(true))
	next, err = mem.NextPos(0)
	require.NoError(t, err)
	require.Equal(t, Pos(0), next, "an empty sequence starts at 0")

	_, err = mem.NextPos(5)
	require.ErrorIs(t, err, ErrInvalidSeq)
}

func TestAppendLogitsAndEmbeddings(t *testing.T) {
	LeakCheck(t)
	c, _, _ := promptContext(t, "Once upon a time")
	require.Equal(t, 512, c.NVocab())
	want, err := c.Logits(-1)
	require.NoError(t, err)

	buf := make([]float32, 0, c.NVocab())
	got, err := c.AppendLogits(buf, -1)
	require.NoError(t, err)
	require.Equal(t, want, got)
	require.Same(t, &buf[:1][0], &got[0], "the caller's buffer is reused when it has capacity")

	prefix := []float32{42}
	got, err = c.AppendLogits(prefix, -1)
	require.NoError(t, err)
	require.Equal(t, float32(42), got[0], "existing content is kept")
	require.Equal(t, want, got[1:])

	_, err = c.AppendLogits(prefix, 0) // no logits for that position
	require.ErrorIs(t, err, ErrNoOutput)

	allocs := testing.AllocsPerRun(20, func() {
		_, _ = c.AppendLogits(buf[:0], -1)
	})
	require.Zero(t, allocs, "AppendLogits with a reused buffer does not allocate")
}

func TestAppendEmbeddings(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	p := singleThreadParams()
	p.Embeddings = true
	p.Pooling = PoolingNone
	c := newTestContext(t, m, p)
	b := newTestBatch(t, c)
	require.NoError(t, b.AddTokens(0, tokensOf(t, m, "Once upon a time"), 0, true))
	require.NoError(t, c.Decode(b))

	want, err := c.Embeddings(-1)
	require.NoError(t, err)
	require.Len(t, want, m.NEmbd())
	got, err := c.AppendEmbeddings([]float32{7}, -1)
	require.NoError(t, err)
	require.Equal(t, float32(7), got[0])
	require.Equal(t, want, got[1:])
}

func TestAppendPiece(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	v, err := m.Vocab()
	require.NoError(t, err)
	toks := tokensOf(t, m, "Once upon a time")

	var joined []byte
	for _, tok := range toks {
		joined = v.AppendPiece(joined, tok, 0, true)
	}
	var viaString string
	for _, tok := range toks {
		viaString += v.TokenToPiece(tok, 0, true)
	}
	require.Equal(t, viaString, string(joined), "AppendPiece appends, TokenToPiece is the string form")
	require.Contains(t, string(joined), "<s>")

	buf := make([]byte, 0, 64)
	allocs := testing.AllocsPerRun(20, func() {
		_ = v.AppendPiece(buf[:0], toks[1], 0, false)
	})
	require.Zero(t, allocs, "no allocation with a reused buffer")

	tiny := v.AppendPiece(make([]byte, 0, 1), toks[1], 0, false) // forces the buffer to grow
	require.Equal(t, v.TokenToPiece(toks[1], 0, false), string(tiny))
}

func TestErrInUseMessageIsNeutral(t *testing.T) {
	LeakCheck(t)
	m, err := LoadModel(testModel, DefaultModelParams())
	require.NoError(t, err)
	c, err := NewContext(m, singleThreadParams())
	require.NoError(t, err)
	b, err := NewBatch(c)
	require.NoError(t, err)

	require.ErrorIs(t, m.Close(), ErrInUse)
	require.ErrorIs(t, c.Close(), ErrInUse)
	require.Contains(t, ErrInUse.Error(), "contexts or batches")
	require.NotContains(t, ErrInUse.Error(), "model still")

	require.NoError(t, b.Close())
	require.NoError(t, c.Close())
	require.NoError(t, m.Close())
}
