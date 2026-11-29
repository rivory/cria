package cria

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func mustMemory(t *testing.T, c *Context) *Memory {
	t.Helper()
	mem, err := c.Memory()
	require.NoError(t, err)
	return mem
}

func posRange(t *testing.T, mem *Memory, seq SeqID) (Pos, Pos) {
	t.Helper()
	lo, err := mem.SeqPosMin(seq)
	require.NoError(t, err)
	hi, err := mem.SeqPosMax(seq)
	require.NoError(t, err)
	return lo, hi
}

// decodeAt adds tokens to seq at consecutive positions starting at pos0, logits for the last one.
func decodeAt(t *testing.T, c *Context, b *Batch, seq SeqID, toks []Token, pos0 Pos) {
	t.Helper()
	b.Clear()
	for i, tok := range toks {
		_, err := b.Add(seq, tok, pos0+Pos(i), i == len(toks)-1)
		require.NoError(t, err)
	}
	require.NoError(t, c.Decode(b))
}

func TestMemoryPositions(t *testing.T) {
	LeakCheck(t)
	c, _, prompt := promptContext(t, "Once upon a time")
	mem := mustMemory(t, c)

	lo, hi := posRange(t, mem, 0)
	require.Equal(t, Pos(0), lo)
	require.Equal(t, Pos(len(prompt)-1), hi)
	require.True(t, mem.CanShift())

	fresh := newTestContext(t, c.Model(), singleThreadParams())
	lo, hi = posRange(t, mustMemory(t, fresh), 0)
	require.Equal(t, Pos(-1), lo, "an empty sequence reports -1")
	require.Equal(t, Pos(-1), hi)
}

func TestSeqRmThenRedecodeGivesSameLogits(t *testing.T) {
	LeakCheck(t)
	c, b, prompt := promptContext(t, "Once upon a time")
	want, err := c.Logits(-1)
	require.NoError(t, err)
	mem := mustMemory(t, c)

	ok, err := mem.SeqRm(0, 3, -1) // drop the last two tokens
	require.NoError(t, err)
	require.True(t, ok)
	_, hi := posRange(t, mem, 0)
	require.Equal(t, Pos(2), hi)

	decodeAt(t, c, b, 0, prompt[3:], 3)
	got, err := c.Logits(-1)
	require.NoError(t, err)
	// Decoding 2 tokens after a removal does not use the same batch shape as the original 5, and
	// SIMD kernels (NEON on Apple Silicon) may accumulate in a different order, so the logits
	// match to rounding error, not bit for bit.
	require.InDeltaSlice(t, want, got, 1e-3, "re-decoding the removed tokens restores the same state")
	require.Equal(t, argmax(want), argmax(got))
}

func TestClearThenRedecode(t *testing.T) {
	LeakCheck(t)
	c, b, prompt := promptContext(t, "Once upon a time")
	want, err := c.Logits(-1)
	require.NoError(t, err)
	mem := mustMemory(t, c)

	require.NoError(t, mem.Clear(true))
	lo, hi := posRange(t, mem, 0)
	require.Equal(t, Pos(-1), lo)
	require.Equal(t, Pos(-1), hi)

	decodeAt(t, c, b, 0, prompt, 0)
	got, err := c.Logits(-1)
	require.NoError(t, err)
	require.Equal(t, want, got)
}

func TestSeqRmAnySequence(t *testing.T) {
	LeakCheck(t)
	c, _, _ := promptContext(t, "Once upon a time")
	mem := mustMemory(t, c)

	ok, err := mem.SeqRm(-1, -1, -1) // every sequence, every position
	require.NoError(t, err)
	require.True(t, ok)
	_, hi := posRange(t, mem, 0)
	require.Equal(t, Pos(-1), hi)
}

func TestSeqCpAndKeep(t *testing.T) {
	for _, unified := range []bool{false, true} {
		name := "separate streams"
		if unified {
			name = "unified KV"
		}
		t.Run(name, func(t *testing.T) {
			LeakCheck(t)
			m := loadTestModel(t)
			p := singleThreadParams()
			p.NSeqMax = 2
			p.KVUnified = unified
			c := newTestContext(t, m, p)
			b := newTestBatch(t, c)
			prompt := decodePrompt(t, c, b, "Once upon a time")
			mem := mustMemory(t, c)
			last := Pos(len(prompt) - 1)

			require.NoError(t, mem.SeqCp(0, 1, -1, -1))
			lo, hi := posRange(t, mem, 1)
			require.Equal(t, Pos(0), lo)
			require.Equal(t, last, hi)

			require.NoError(t, mem.SeqKeep(1))
			_, hi1 := posRange(t, mem, 1)
			require.Equal(t, last, hi1, "the kept sequence is intact")
			_, hi0 := posRange(t, mem, 0)
			if unified {
				require.Equal(t, Pos(-1), hi0, "with a unified cache the other sequence is dropped")
			} else {
				// each sequence has its own stream and SeqKeep only touches the kept one's
				t.Logf("separate streams: sequence 0 still ends at %d after SeqKeep(1)", hi0)
				require.Equal(t, last, hi0)
			}
		})
	}
}

func TestSeqAddShiftsPositions(t *testing.T) {
	LeakCheck(t)
	c, _, prompt := promptContext(t, "Once upon a time")
	mem := mustMemory(t, c)

	require.NoError(t, mem.SeqAdd(0, -1, -1, 10))
	lo, hi := posRange(t, mem, 0)
	require.Equal(t, Pos(10), lo)
	require.Equal(t, Pos(10+len(prompt)-1), hi)

	require.NoError(t, mem.SeqAdd(0, -1, -1, -10))
	lo, _ = posRange(t, mem, 0)
	require.Equal(t, Pos(0), lo)
}

func TestSeqDivCompressesPositions(t *testing.T) {
	LeakCheck(t)
	c, _, prompt := promptContext(t, "Once upon a time")
	require.Len(t, prompt, 5)
	mem := mustMemory(t, c)

	require.NoError(t, mem.SeqDiv(0, -1, -1, 2)) // positions 0..4 become 0,0,1,1,2
	_, hi := posRange(t, mem, 0)
	require.Equal(t, Pos(2), hi)
}

// The classic use of the cache operations: when the context is nearly full, drop the oldest
// tokens and slide the rest back so generation can continue.
func TestSlidingWindowContextShift(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	p := singleThreadParams()
	p.NCtx = 256
	c := newTestContext(t, m, p)
	b := newTestBatch(t, c)
	mem := mustMemory(t, c)

	toks := make([]Token, 200)
	for i := range toks {
		toks[i] = Token(5 + i%50)
	}
	decodeAt(t, c, b, 0, toks, 0)
	_, hi := posRange(t, mem, 0)
	require.Equal(t, Pos(199), hi)

	ok, err := mem.SeqRm(0, 0, 100) // forget the first 100 tokens
	require.NoError(t, err)
	require.True(t, ok)
	require.NoError(t, mem.SeqAdd(0, 100, -1, -100)) // slide the rest back to start at 0
	lo, hi := posRange(t, mem, 0)
	require.Equal(t, Pos(0), lo)
	require.Equal(t, Pos(99), hi)

	// 100 more tokens now fit even though 300 total would not have
	decodeAt(t, c, b, 0, toks[:100], 100)
	_, hi = posRange(t, mem, 0)
	require.Equal(t, Pos(199), hi)
	logits, err := c.Logits(-1)
	require.NoError(t, err)
	requireFinite(t, logits)
}

func TestMemoryGuardsDoNotAbort(t *testing.T) {
	LeakCheck(t)
	c, _, _ := promptContext(t, "Once upon a time")
	mem := mustMemory(t, c)

	// each of these would abort the whole process inside llama.cpp
	_, err := mem.SeqRm(5, -1, -1)
	require.ErrorIs(t, err, ErrInvalidSeq)
	_, err = mem.SeqRm(-2, -1, -1)
	require.ErrorIs(t, err, ErrInvalidSeq)
	require.ErrorIs(t, mem.SeqCp(0, 5, -1, -1), ErrInvalidSeq)
	require.ErrorIs(t, mem.SeqCp(5, 0, -1, -1), ErrInvalidSeq)
	require.ErrorIs(t, mem.SeqKeep(5), ErrInvalidSeq)
	require.ErrorIs(t, mem.SeqAdd(5, -1, -1, 1), ErrInvalidSeq)
	require.ErrorIs(t, mem.SeqDiv(5, -1, -1, 2), ErrInvalidSeq)
	_, err = mem.SeqPosMin(5)
	require.ErrorIs(t, err, ErrInvalidSeq)
	_, err = mem.SeqPosMax(-1) // -1 means "any" only for SeqRm
	require.ErrorIs(t, err, ErrInvalidSeq)

	require.ErrorIs(t, mem.SeqDiv(0, -1, -1, 0), ErrInvalidArgument)
	require.ErrorIs(t, mem.SeqDiv(0, -1, -1, -3), ErrInvalidArgument)
}

func TestMemoryAfterContextClosed(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	c, err := NewContext(m, singleThreadParams())
	require.NoError(t, err)
	mem := mustMemory(t, c)
	require.NoError(t, c.Close())

	require.ErrorIs(t, mem.Clear(true), ErrClosed)
	_, err = mem.SeqPosMax(0)
	require.ErrorIs(t, err, ErrClosed)
	require.False(t, mem.CanShift())
	_, err = c.Memory()
	require.ErrorIs(t, err, ErrClosed)
}
