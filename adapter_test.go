package cria

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

// promptLogits decodes a fixed prompt in a fresh context (prepared by setup) and returns the logits
// of its last token.
func promptLogits(t *testing.T, m *Model, setup func(*Context)) []float32 {
	t.Helper()
	c := newTestContext(t, m, singleThreadParams())
	if setup != nil {
		setup(c)
	}
	b := newTestBatch(t, c)
	decodePrompt(t, c, b, "Once upon a time")
	l, err := c.Logits(-1)
	require.NoError(t, err)
	return l
}

func maxAbsDiff(a, b []float32) float64 {
	worst := 0.0
	for i := range a {
		worst = math.Max(worst, math.Abs(float64(a[i]-b[i])))
	}
	return worst
}

func loadAdapter(t *testing.T, m *Model, spec loraSpec) *Adapter {
	t.Helper()
	a, err := m.LoadAdapter(writeLoRA(t, spec))
	require.NoError(t, err)
	t.Cleanup(func() { _ = a.Close() })
	return a
}

func TestAdapterChangesTheModel(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	a := loadAdapter(t, m, defaultLoRA())
	base := promptLogits(t, m, nil)

	apply := func(scale float32) []float32 {
		return promptLogits(t, m, func(c *Context) { require.NoError(t, c.SetAdapters([]*Adapter{a}, []float32{scale})) })
	}
	at1, at2, at0 := apply(1), apply(2), apply(0)

	require.Greater(t, maxAbsDiff(base, at1), 1e-3, "the adapter changes the logits")
	require.Greater(t, maxAbsDiff(base, at2), maxAbsDiff(base, at1), "a larger scale changes them more")
	require.Less(t, maxAbsDiff(base, at0), 1e-4, "scale 0 is the plain model")
	requireFinite(t, at1)
}

func TestSetAdaptersReplacesAndClears(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	a := loadAdapter(t, m, defaultLoRA())
	base := promptLogits(t, m, nil)

	c := newTestContext(t, m, singleThreadParams())
	b := newTestBatch(t, c)
	require.NoError(t, c.SetAdapters([]*Adapter{a}, []float32{1}))
	require.NoError(t, c.SetAdapters(nil, nil))
	decodePrompt(t, c, b, "Once upon a time")
	cleared, err := c.Logits(-1)
	require.NoError(t, err)
	require.Less(t, maxAbsDiff(base, cleared), 1e-4, "clearing returns to the plain model")

	require.ErrorIs(t, c.SetAdapters([]*Adapter{a}, nil), ErrInvalidArgument, "one scale per adapter")
	require.ErrorIs(t, c.SetAdapters(nil, []float32{1}), ErrInvalidArgument)
}

func TestAdapterLifetimeFollowsItsUsers(t *testing.T) {
	LeakCheck(t)
	m, err := LoadModel(testModel, DefaultModelParams())
	require.NoError(t, err)
	a, err := m.LoadAdapter(writeLoRA(t, defaultLoRA()))
	require.NoError(t, err)
	require.EqualValues(t, 1, LiveHandles()["adapter"])
	c, err := NewContext(m, singleThreadParams())
	require.NoError(t, err)
	require.NoError(t, c.SetAdapters([]*Adapter{a}, []float32{1}))

	require.ErrorIs(t, a.Close(), ErrInUse, "a context still has it set: freeing it would leave a dangling pointer")
	require.NoError(t, c.SetAdapters(nil, nil))
	require.NoError(t, a.Close())
	require.NoError(t, a.Close(), "idempotent")
	require.EqualValues(t, 0, LiveHandles()["adapter"])
	require.ErrorIs(t, c.SetAdapters([]*Adapter{a}, []float32{1}), ErrClosed, "a closed adapter cannot be set")

	// closing the context releases its adapters
	b, err := m.LoadAdapter(writeLoRA(t, defaultLoRA()))
	require.NoError(t, err)
	require.NoError(t, c.SetAdapters([]*Adapter{b}, []float32{1}))
	require.NoError(t, c.Close())
	require.NoError(t, b.Close())

	// the model frees adapters that are still loaded
	left, err := m.LoadAdapter(writeLoRA(t, defaultLoRA()))
	require.NoError(t, err)
	require.EqualValues(t, 1, LiveHandles()["adapter"])
	require.NoError(t, m.Close())
	require.EqualValues(t, 0, LiveHandles()["adapter"])
	callEveryMethod(t, left)
	require.NoError(t, left.Close(), "closing after the model is safe")
}

func TestAdapterFromAnotherModelIsRejected(t *testing.T) {
	LeakCheck(t)
	m1 := loadTestModel(t)
	m2, err := LoadModel(testModel, DefaultModelParams())
	require.NoError(t, err)
	t.Cleanup(func() { _ = m2.Close() })
	foreign := loadAdapter(t, m2, defaultLoRA())

	c := newTestContext(t, m1, singleThreadParams())
	// llama.cpp does not check this and would apply tensors of another model's buffers
	require.ErrorIs(t, c.SetAdapters([]*Adapter{foreign}, []float32{1}), ErrInvalidArgument)
	require.ErrorIs(t, c.SetAdapters([]*Adapter{nil}, []float32{1}), ErrClosed)
}

func TestBrokenAdaptersFailToLoadWithoutCrashing(t *testing.T) {
	LeakCheck(t)
	SetLogger(func(LogLevel, string) {})
	t.Cleanup(func() { SetLogger(nil) })
	m := loadTestModel(t)

	wrongArch := defaultLoRA()
	wrongArch.arch = "qwen2"
	wrongShape := defaultLoRA()
	wrongShape.tweak = func(string, []uint64) []uint64 { return []uint64{32, 4} } // input size is 64
	notTransposed := defaultLoRA()
	notTransposed.tweak = func(_ string, d []uint64) []uint64 { return []uint64{d[0], d[1] + 1} }
	unknownBase := defaultLoRA()
	unknownBase.rename = func(string) string { return "blk.0.no_such_tensor.weight" }

	for name, spec := range map[string]loraSpec{
		"another architecture": wrongArch, "wrong shape": wrongShape,
		"a not transposed": notTransposed, "a tensor the model lacks": unknownBase,
	} {
		a, err := m.LoadAdapter(writeLoRA(t, spec))
		require.ErrorIs(t, err, ErrAdapterLoad, name)
		require.Nil(t, a, name)
	}

	good := writeLoRA(t, defaultLoRA())
	dir := t.TempDir()
	data, err := os.ReadFile(good)
	require.NoError(t, err)
	truncated := filepath.Join(dir, "truncated.gguf")
	require.NoError(t, os.WriteFile(truncated, data[:len(data)/2], 0o600))
	junk := filepath.Join(dir, "junk.gguf")
	require.NoError(t, os.WriteFile(junk, []byte("this is not a gguf file"), 0o600))
	for name, path := range map[string]string{"truncated": truncated, "junk": junk, "missing": filepath.Join(dir, "missing.gguf")} {
		a, err := m.LoadAdapter(path)
		require.ErrorIs(t, err, ErrAdapterLoad, name)
		require.Nil(t, a, name)
	}
	require.EqualValues(t, 0, LiveHandles()["adapter"], "failed loads leave nothing behind")
}

func TestAdapterMetadata(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	spec := defaultLoRA()
	spec.extra = []ggufKV{{"adapter.test.note", ggufString, "hello adapter"}}
	a := loadAdapter(t, m, spec)

	require.Equal(t, 5, a.MetaCount())
	typ, ok := a.Meta("adapter.type")
	require.True(t, ok)
	require.Equal(t, "lora", typ)
	note, ok := a.Meta("adapter.test.note")
	require.True(t, ok)
	require.Equal(t, "hello adapter", note)
	for i := 0; i < a.MetaCount(); i++ {
		k, ok := a.MetaKeyAt(i)
		require.True(t, ok)
		v, ok := a.MetaValueAt(i)
		require.True(t, ok)
		byKey, ok := a.Meta(k)
		require.True(t, ok)
		require.Equal(t, v, byKey, k)
	}
	_, ok = a.Meta("no.such.key")
	require.False(t, ok)
	_, ok = a.MetaKeyAt(-1)
	require.False(t, ok)
	_, ok = a.MetaKeyAt(a.MetaCount())
	require.False(t, ok)
	require.Nil(t, a.InvocationTokens(), "an ordinary LoRA has no invocation sequence")
}

func TestActivatedLoRAInvocationTokens(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	spec := defaultLoRA()
	spec.extra = []ggufKV{{"adapter.alora.invocation_tokens", ggufArray, []uint32{5, 6, 7}}}
	a := loadAdapter(t, m, spec)
	require.Equal(t, []Token{5, 6, 7}, a.InvocationTokens())
}

func TestControlVector(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	base := promptLogits(t, m, nil)

	nEmbd, layers := m.NEmbd(), m.NLayer()
	vec := make([]float32, nEmbd*(layers-1)) // layers 1..n-1 (layer 0 has none)
	for i := range vec {
		vec[i] = 0.5
	}
	steered := promptLogits(t, m, func(c *Context) { require.NoError(t, c.SetControlVector(vec, nEmbd, 1, layers-1)) })
	require.Greater(t, maxAbsDiff(base, steered), 1e-3, "the control vector steers the model")

	cleared := promptLogits(t, m, func(c *Context) {
		require.NoError(t, c.SetControlVector(vec, nEmbd, 1, layers-1))
		require.NoError(t, c.SetControlVector(nil, 0, 0, 0))
	})
	require.Less(t, maxAbsDiff(base, cleared), 1e-4, "clearing switches it off")

	c := newTestContext(t, m, singleThreadParams())
	require.ErrorIs(t, c.SetControlVector(vec, nEmbd+1, 1, 2), ErrInvalidArgument, "wrong embedding size")
	require.NoError(t, c.SetControlVector(vec[:nEmbd], nEmbd, 1, 1), "a short vector is bounds checked, not misread")
	require.NoError(t, c.SetControlVector(nil, 0, 0, 0))
}

func TestAdapterEnumerationFollowsTheReflectionNet(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	a, err := m.LoadAdapter(writeLoRA(t, defaultLoRA()))
	require.NoError(t, err)
	require.NoError(t, a.Close())
	callEveryMethod(t, a) // every method of a closed adapter is safe
}
