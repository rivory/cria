package cria

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// Allocation counts are deterministic, unlike timings, so they are enforced in the tests: a
// generation step must not allocate in Go. (Timings are measured with scripts/bench.sh.)
func TestGenerationStepDoesNotAllocate(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	c := newTestContext(t, m, singleThreadParams())
	b := newTestBatch(t, c)
	mem := mustMemory(t, c)
	sampler := chainOf(t, func() (*Sampler, error) { return NewGreedySampler() })
	logits := make([]float32, 0, c.NVocab())
	prompt := tokensOf(t, m, "Once upon a time")

	// warm up: first use may size internal buffers
	require.NoError(t, b.AddTokens(0, prompt, 0, true))
	require.NoError(t, c.Decode(b))

	step := func() {
		_ = mem.Clear(false)
		b.Clear()
		if _, err := b.Add(0, 5, 0, true); err != nil {
			t.Fatal(err)
		}
		if err := c.Decode(b); err != nil {
			t.Fatal(err)
		}
		if _, err := c.AppendLogits(logits[:0], -1); err != nil {
			t.Fatal(err)
		}
		if _, err := sampler.Sample(c, -1); err != nil {
			t.Fatal(err)
		}
	}
	require.Zero(t, testing.AllocsPerRun(30, step), "add token, decode, read logits, sample")
}

func TestBatchFillingDoesNotAllocate(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	c := newTestContext(t, m, singleThreadParams())
	b := newTestBatch(t, c)
	prompt := tokensOf(t, m, "Once upon a time")
	require.NoError(t, b.AddTokens(0, prompt, 0, true)) // warm up the output tracking

	require.Zero(t, testing.AllocsPerRun(50, func() {
		b.Clear()
		_ = b.AddTokens(0, prompt, 0, true)
	}), "AddTokens")
	require.Zero(t, testing.AllocsPerRun(50, func() {
		b.Clear()
		for i, tok := range prompt {
			_, _ = b.Add(0, tok, Pos(i), i == len(prompt)-1)
		}
	}), "Add per token")
	require.Zero(t, testing.AllocsPerRun(50, func() { _ = b.SetPos(0, 1) }), "SetPos")
}
