package cria

import (
	"context"
	"sort"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestProgressReportsTheLoad(t *testing.T) {
	LeakCheck(t)
	var seen []float32
	p := DefaultModelParams()
	p.Progress = func(progress float32) bool {
		seen = append(seen, progress)
		return true
	}
	m, err := LoadModel(testModel, p)
	require.NoError(t, err)
	t.Cleanup(func() { _ = m.Close() })

	require.NotEmpty(t, seen)
	require.True(t, sort.SliceIsSorted(seen, func(i, j int) bool { return seen[i] < seen[j] }), "progress never goes back: %v", seen)
	require.GreaterOrEqual(t, seen[0], float32(0))
	require.InDelta(t, 1.0, seen[len(seen)-1], 1e-6, "the load ends at 100%%")
}

func TestProgressCanCancelTheLoad(t *testing.T) {
	LeakCheck(t)
	calls := 0
	p := DefaultModelParams()
	p.Progress = func(float32) bool {
		calls++
		return false // cancel at the first report
	}
	m, err := LoadModel(testModel, p)
	require.ErrorIs(t, err, ErrAborted)
	require.NotErrorIs(t, err, ErrModelLoad)
	require.Nil(t, m)
	require.Equal(t, 1, calls)
	// LeakCheck: no model handle was created

	// a plain failure is still a load error, not an abort
	SetLogger(func(LogLevel, string) {})
	t.Cleanup(func() { SetLogger(nil) })
	_, err = LoadModel("models/does-not-exist.gguf", ModelParams{Progress: func(float32) bool { return true }})
	require.ErrorIs(t, err, ErrModelLoad)
}

func TestProgressPanicIsReraised(t *testing.T) {
	LeakCheck(t)
	p := DefaultModelParams()
	p.Progress = func(float32) bool { panic("boom") }
	require.PanicsWithValue(t, "boom", func() { _, _ = LoadModel(testModel, p) })

	// the process and the backend are fine afterwards
	m, err := LoadModel(testModel, DefaultModelParams())
	require.NoError(t, err)
	require.NoError(t, m.Close())
}

func TestAbortCallbackStopsDecode(t *testing.T) {
	LeakCheck(t)
	c, b, prompt := promptContext(t, "Once upon a time")
	var calls atomic.Int64
	require.NoError(t, c.SetAbortCallback(func() bool {
		calls.Add(1)
		return true
	}))

	b.Clear()
	require.NoError(t, b.AddTokens(0, prompt, 0, true))
	mem := mustMemory(t, c)
	require.NoError(t, mem.Clear(true))
	require.ErrorIs(t, c.Decode(b), ErrAborted)
	require.Positive(t, calls.Load())
	_, err := c.LogitsAll(1)
	require.ErrorIs(t, err, ErrNoOutput, "an aborted decode leaves no outputs")

	// remove the callback and the same batch decodes
	require.NoError(t, c.SetAbortCallback(nil))
	require.NoError(t, mem.Clear(true))
	require.NoError(t, c.Decode(b))
	logits, err := c.Logits(-1)
	require.NoError(t, err)
	requireFinite(t, logits)
}

func TestAbortCallbackIsCalledDuringADecode(t *testing.T) {
	LeakCheck(t)
	c, b, prompt := promptContext(t, "Once upon a time")
	var calls atomic.Int64
	require.NoError(t, c.SetAbortCallback(func() bool {
		calls.Add(1)
		return false
	}))
	require.NoError(t, mustMemory(t, c).Clear(true))
	b.Clear()
	require.NoError(t, b.AddTokens(0, prompt, 0, true))
	require.NoError(t, c.Decode(b))
	require.Greater(t, calls.Load(), int64(len(prompt)), "it is polled after every compute-graph node")
}

func TestAbortCallbackPanicIsReraisedAndContextSurvives(t *testing.T) {
	LeakCheck(t)
	c, b, prompt := promptContext(t, "Once upon a time")
	require.NoError(t, c.SetAbortCallback(func() bool { panic("stop!") }))
	require.NoError(t, mustMemory(t, c).Clear(true))
	b.Clear()
	require.NoError(t, b.AddTokens(0, prompt, 0, true))
	require.PanicsWithValue(t, "stop!", func() { _ = c.Decode(b) })

	require.NoError(t, c.SetAbortCallback(nil))
	require.NoError(t, mustMemory(t, c).Clear(true))
	require.NoError(t, c.Decode(b))
}

func TestAbortCallbackLifecycle(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	c, err := NewContext(m, singleThreadParams())
	require.NoError(t, err)

	for i := 0; i < 3; i++ { // replacing a callback releases the previous one
		require.NoError(t, c.SetAbortCallback(func() bool { return false }))
	}
	require.NoError(t, c.SetAbortCallback(nil))
	require.NoError(t, c.SetAbortCallback(func() bool { return false }))
	require.NoError(t, c.Close()) // closing with a callback installed frees its handle
	require.ErrorIs(t, c.SetAbortCallback(nil), ErrClosed)
}

// Cancelling a long decode from a Go context, the use case the callback exists for.
func TestAbortMidDecodeFromAContext(t *testing.T) {
	LeakCheck(t)
	m := loadSmol(t)
	p := DefaultContextParams()
	p.NCtx = 512
	p.NBatch = 512
	p.NUbatch = 512
	p.NThreads = 1
	p.NThreadsBatch = 1
	c := newTestContext(t, m, p)
	b := newTestBatch(t, c)
	toks := make([]Token, 128)
	for i := range toks {
		toks[i] = Token(100 + i%50)
	}
	require.NoError(t, b.AddTokens(0, toks, 0, true))

	start := time.Now()
	require.NoError(t, c.Decode(b))
	full := time.Since(start)
	if full < 100*time.Millisecond {
		t.Skipf("a full decode takes only %v; too fast to cancel reliably", full)
	}
	require.NoError(t, mustMemory(t, c).Clear(true))

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	require.NoError(t, c.SetAbortCallback(func() bool { return ctx.Err() != nil }))
	time.AfterFunc(full/5, cancel)

	start = time.Now()
	err := c.Decode(b)
	took := time.Since(start)
	require.ErrorIs(t, err, ErrAborted)
	require.Less(t, took, full*3/5, "the decode stopped early: %v of %v", took, full)
	t.Logf("full decode %v, cancelled after %v", full, took)
}
