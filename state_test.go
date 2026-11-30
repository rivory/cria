package cria

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

// greedySteps continues a context greedily from the logits of its last decode.
func greedySteps(t *testing.T, c *Context, b *Batch, n int) []Token {
	t.Helper()
	mem := mustMemory(t, c)
	var out []Token
	for i := 0; i < n; i++ {
		logits, err := c.Logits(-1)
		require.NoError(t, err)
		tok := argmax(logits)
		out = append(out, tok)
		next, err := mem.NextPos(0)
		require.NoError(t, err)
		b.Clear()
		require.NoError(t, b.AddTokens(0, []Token{tok}, next, true))
		require.NoError(t, c.Decode(b))
	}
	return out
}

// resumeAfterRestore re-decodes the last cached token: a restored state brings back the KV cache
// but not the logits, so the last token has to be evaluated again to get them.
func resumeAfterRestore(t *testing.T, c *Context, b *Batch, last Token) {
	t.Helper()
	mem := mustMemory(t, c)
	hi, err := mem.SeqPosMax(0)
	require.NoError(t, err)
	ok, err := mem.SeqRm(0, hi, -1)
	require.NoError(t, err)
	require.True(t, ok)
	b.Clear()
	require.NoError(t, b.AddTokens(0, []Token{last}, hi, true))
	require.NoError(t, c.Decode(b))
}

func TestStateRoundTripResumesGeneration(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	c1 := newTestContext(t, m, singleThreadParams())
	b1 := newTestBatch(t, c1)
	prompt := decodePrompt(t, c1, b1, "Once upon a time")

	size, err := c1.StateSize()
	require.NoError(t, err)
	state, err := c1.State()
	require.NoError(t, err)
	require.Len(t, state, size)

	c2 := newTestContext(t, m, singleThreadParams())
	b2 := newTestBatch(t, c2)
	require.NoError(t, c2.SetState(state))
	hi, err := mustMemory(t, c2).SeqPosMax(0)
	require.NoError(t, err)
	require.Equal(t, Pos(len(prompt)-1), hi, "the KV cache is back")

	// the logits are not part of what comes back
	_, err = c2.Logits(-1)
	require.ErrorIs(t, err, ErrNoOutput)
	_, err = c2.LogitsAll(1)
	require.ErrorIs(t, err, ErrNoOutput)

	resumeAfterRestore(t, c2, b2, prompt[len(prompt)-1])
	want, err := c1.Logits(-1)
	require.NoError(t, err)
	got, err := c2.Logits(-1)
	require.NoError(t, err)
	require.InDeltaSlice(t, want, got, 1e-3, "same logits as the original (a one-token batch rounds slightly differently)")

	require.Equal(t, greedySteps(t, c1, b1, 8), greedySteps(t, c2, b2, 8), "both contexts then generate the same text")
}

func TestAppendStateKeepsThePrefix(t *testing.T) {
	LeakCheck(t)
	c, _, _ := promptContext(t, "Once upon a time")
	state, err := c.State()
	require.NoError(t, err)

	prefix := []byte("header")
	buf := make([]byte, len(prefix), len(prefix)+len(state))
	copy(buf, prefix)
	out, err := c.AppendState(buf)
	require.NoError(t, err)
	require.Equal(t, prefix, out[:len(prefix)])
	require.Equal(t, state, out[len(prefix):])
	require.Same(t, &buf[0], &out[0], "a buffer with enough capacity is reused")
}

func TestSetStateRejectsBadData(t *testing.T) {
	LeakCheck(t)
	c1, _, _ := promptContext(t, "Once upon a time")
	state, err := c1.State()
	require.NoError(t, err)
	c2 := newTestContext(t, c1.Model(), singleThreadParams())

	// none of these may crash the process
	require.ErrorIs(t, c2.SetState(state[:len(state)/2]), ErrState, "truncated")
	require.ErrorIs(t, c2.SetState(state[:8]), ErrState, "just a header")
	garbage := make([]byte, len(state))
	for i := range garbage {
		garbage[i] = byte(i*31 + 7)
	}
	require.ErrorIs(t, c2.SetState(garbage), ErrState, "garbage")
	require.ErrorIs(t, c2.SetState(nil), ErrInvalidArgument)
	require.ErrorIs(t, c2.SetState([]byte{}), ErrInvalidArgument)

	// after failures a good state still restores
	require.NoError(t, mustMemory(t, c2).Clear(true))
	require.NoError(t, c2.SetState(state))
}

func TestStateOfAnotherModelIsRejected(t *testing.T) {
	LeakCheck(t)
	c1, _, _ := promptContext(t, "Once upon a time")
	state, err := c1.State()
	require.NoError(t, err)

	smol := loadSmol(t)
	other := newTestContext(t, smol, singleThreadParams())
	require.ErrorIs(t, other.SetState(state), ErrState)
}

func TestStateFileRoundTrip(t *testing.T) {
	LeakCheck(t)
	c1, _, prompt := promptContext(t, "Once upon a time")
	path := filepath.Join(t.TempDir(), "session.bin")
	require.NoError(t, c1.SaveState(path, prompt))

	c2 := newTestContext(t, c1.Model(), singleThreadParams())
	tokens, err := c2.LoadState(path, 64)
	require.NoError(t, err)
	require.Equal(t, prompt, tokens, "the tokens stored with the state come back")
	hi, err := mustMemory(t, c2).SeqPosMax(0)
	require.NoError(t, err)
	require.Equal(t, Pos(len(prompt)-1), hi)

	_, err = c2.LoadState(path, 2)
	require.ErrorIs(t, err, ErrState, "more tokens than the capacity")
	_, err = c2.LoadState(filepath.Join(t.TempDir(), "missing.bin"), 8)
	require.ErrorIs(t, err, ErrState)
	junk := filepath.Join(t.TempDir(), "junk.bin")
	require.NoError(t, os.WriteFile(junk, []byte("this is not a session file, just text"), 0o600))
	_, err = c2.LoadState(junk, 8)
	require.ErrorIs(t, err, ErrState)
	_, err = c2.LoadState(path, -1)
	require.ErrorIs(t, err, ErrInvalidArgument)

	// a state saved without tokens
	empty := filepath.Join(t.TempDir(), "empty.bin")
	require.NoError(t, c1.SaveState(empty, nil))
	tokens, err = c2.LoadState(empty, 0)
	require.NoError(t, err)
	require.Empty(t, tokens)
}

func TestSequenceStateCopiesAPrompt(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	p := singleThreadParams()
	p.NSeqMax = 2
	c := newTestContext(t, m, p)
	b := newTestBatch(t, c)
	prompt := decodePrompt(t, c, b, "Once upon a time")
	mem := mustMemory(t, c)

	size, err := c.SeqStateSize(0)
	require.NoError(t, err)
	state, err := c.SeqState(0)
	require.NoError(t, err)
	require.Len(t, state, size)

	require.NoError(t, c.SetSeqState(1, state))
	hi, err := mem.SeqPosMax(1)
	require.NoError(t, err)
	require.Equal(t, Pos(len(prompt)-1), hi, "sequence 1 now holds the prompt")

	// sequence 1 holds the same prompt: drop its last token and decode it again for the logits
	ok, err := mem.SeqRm(1, hi, -1)
	require.NoError(t, err)
	require.True(t, ok)
	b.Clear()
	require.NoError(t, b.AddTokens(1, prompt[len(prompt)-1:], hi, true))
	require.NoError(t, c.Decode(b))
	fromCopy, err := c.Logits(-1)
	require.NoError(t, err)

	b.Clear()
	_, err = mem.SeqRm(0, hi, -1)
	require.NoError(t, err)
	require.NoError(t, b.AddTokens(0, prompt[len(prompt)-1:], hi, true))
	require.NoError(t, c.Decode(b))
	original, err := c.Logits(-1)
	require.NoError(t, err)
	require.InDeltaSlice(t, original, fromCopy, 1e-3, "the copied sequence behaves like the original")

	// the sequences are independent
	ok, err = mem.SeqRm(0, -1, -1)
	require.NoError(t, err)
	require.True(t, ok)
	hi1, err := mem.SeqPosMax(1)
	require.NoError(t, err)
	require.Equal(t, hi, hi1)
}

func TestSequenceStateRejectsBadInput(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	p := singleThreadParams()
	p.NSeqMax = 2
	c := newTestContext(t, m, p)
	b := newTestBatch(t, c)
	decodePrompt(t, c, b, "Once upon a time")
	state, err := c.SeqState(0)
	require.NoError(t, err)
	path := filepath.Join(t.TempDir(), "seq.bin")

	// llama.cpp aborts the process on a sequence id outside [0, n_seq_max): checked first
	for _, seq := range []SeqID{-1, 2, 99} {
		_, err := c.SeqStateSize(seq)
		require.ErrorIs(t, err, ErrInvalidSeq)
		_, err = c.SeqState(seq)
		require.ErrorIs(t, err, ErrInvalidSeq)
		require.ErrorIs(t, c.SetSeqState(seq, state), ErrInvalidSeq)
		_, err = c.SeqStateSizeExt(seq, StateSeqNone)
		require.ErrorIs(t, err, ErrInvalidSeq)
		_, err = c.AppendSeqStateExt(nil, seq, StateSeqNone)
		require.ErrorIs(t, err, ErrInvalidSeq)
		require.ErrorIs(t, c.SetSeqStateExt(seq, state, StateSeqNone), ErrInvalidSeq)
		require.ErrorIs(t, c.SaveSeqState(path, seq, nil), ErrInvalidSeq)
		_, err = c.LoadSeqState(path, seq, 8)
		require.ErrorIs(t, err, ErrInvalidSeq)
	}

	require.ErrorIs(t, c.SetSeqState(1, nil), ErrInvalidArgument)
	require.ErrorIs(t, c.SetSeqState(1, state[:len(state)/2]), ErrState, "truncated")
	require.ErrorIs(t, c.SetSeqState(1, []byte{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}), ErrState, "garbage")
	_, err = c.LoadSeqState(filepath.Join(t.TempDir(), "missing.bin"), 1, 8)
	require.ErrorIs(t, err, ErrState)
	require.NoError(t, c.SetSeqState(1, state), "a good state still loads after failures")
}

func TestSequenceStateFileRoundTrip(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	p := singleThreadParams()
	p.NSeqMax = 2
	c := newTestContext(t, m, p)
	b := newTestBatch(t, c)
	prompt := decodePrompt(t, c, b, "Once upon a time")

	path := filepath.Join(t.TempDir(), "seq.bin")
	require.NoError(t, c.SaveSeqState(path, 0, prompt))
	tokens, err := c.LoadSeqState(path, 1, 64)
	require.NoError(t, err)
	require.Equal(t, prompt, tokens)
	hi, err := mustMemory(t, c).SeqPosMax(1)
	require.NoError(t, err)
	require.Equal(t, Pos(len(prompt)-1), hi)

	_, err = c.LoadSeqState(path, 1, 1)
	require.ErrorIs(t, err, ErrState, "more tokens than the capacity")
	_, err = c.LoadSeqState(path, 1, -1)
	require.ErrorIs(t, err, ErrInvalidArgument)
}

func TestSequenceStateFlags(t *testing.T) {
	LeakCheck(t)
	require.Equal(t, StateSeqFlags(0), StateSeqNone)
	require.Equal(t, StateSeqFlags(1), StateSeqPartialOnly)
	require.Equal(t, StateSeqFlags(2), StateSeqOnDevice)

	c, _, _ := promptContext(t, "Once upon a time")
	plain, err := c.SeqState(0)
	require.NoError(t, err)
	ext, err := c.AppendSeqStateExt(nil, 0, StateSeqNone)
	require.NoError(t, err)
	require.Equal(t, plain, ext, "the _ext functions with no flags match the plain ones")
	size, err := c.SeqStateSizeExt(0, StateSeqNone)
	require.NoError(t, err)
	require.Len(t, plain, size)
	require.NoError(t, c.SetSeqStateExt(0, ext, StateSeqNone))

	// a full-attention model has no partial state to save, but asking is fine
	_, err = c.SeqStateSizeExt(0, StateSeqPartialOnly)
	require.NoError(t, err)

	// an on-device state lives in the context that produced it: it restores there, and fails
	// cleanly (no crash) in any other context
	onDevice, err := c.AppendSeqStateExt(nil, 0, StateSeqOnDevice)
	require.NoError(t, err)
	require.NoError(t, c.SetSeqStateExt(0, onDevice, StateSeqOnDevice))
	other := newTestContext(t, c.Model(), singleThreadParams())
	require.ErrorIs(t, other.SetSeqStateExt(0, onDevice, StateSeqOnDevice), ErrState)
}

func TestSetStateForgetsTheOutputCount(t *testing.T) {
	LeakCheck(t)
	c, _, _ := promptContext(t, "Once upon a time")
	_, err := c.LogitsAll(1)
	require.NoError(t, err, "one output after the decode")

	state, err := c.State()
	require.NoError(t, err)
	require.NoError(t, c.SetState(state))
	_, err = c.LogitsAll(1)
	require.ErrorIs(t, err, ErrNoOutput, "a restore does not bring the outputs back")
}

// The prompt-cache workflow: decode a long prompt once, keep its state, and start later
// generations from it without decoding the prompt again.
func TestPromptCacheWithSmol(t *testing.T) {
	LeakCheck(t)
	m := loadSmol(t)
	v, err := m.Vocab()
	require.NoError(t, err)
	prompt, err := ChatApplyTemplate("chatml", []ChatMessage{{Role: "user", Content: "What is the capital of France?"}}, true)
	require.NoError(t, err)
	toks, err := v.Tokenize(prompt, false, true)
	require.NoError(t, err)

	params := DefaultContextParams()
	params.NCtx = 512
	params.NThreads = 1
	params.NThreadsBatch = 1

	answer := func(c *Context, b *Batch) string {
		var out []Token
		for i := 0; i < 12; i++ {
			logits, err := c.Logits(-1)
			require.NoError(t, err)
			tok := argmax(logits)
			if v.IsEOG(tok) {
				break
			}
			out = append(out, tok)
			next, err := mustMemory(t, c).NextPos(0)
			require.NoError(t, err)
			b.Clear()
			require.NoError(t, b.AddTokens(0, []Token{tok}, next, true))
			require.NoError(t, c.Decode(b))
		}
		text, err := v.Detokenize(out, false, false)
		require.NoError(t, err)
		return text
	}

	// first request: decode the prompt, answer, and keep the prompt's state in a file
	c1 := newTestContext(t, m, params)
	b1 := newTestBatch(t, c1)
	require.NoError(t, b1.AddTokens(0, toks, 0, true))
	require.NoError(t, c1.Decode(b1))
	path := filepath.Join(t.TempDir(), "prompt.cache")
	require.NoError(t, c1.SaveSeqState(path, 0, toks))
	first := answer(c1, b1)
	require.Contains(t, first, "Paris")

	// a later request: a fresh context loads the cache and skips decoding the prompt
	c2 := newTestContext(t, m, params)
	b2 := newTestBatch(t, c2)
	cached, err := c2.LoadSeqState(path, 0, 512)
	require.NoError(t, err)
	require.Equal(t, toks, cached)
	resumeAfterRestore(t, c2, b2, toks[len(toks)-1])
	require.Equal(t, first, answer(c2, b2), "the cached prompt gives the same answer")
}
