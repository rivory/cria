package cria

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

func fileSize(t *testing.T, path string) int64 {
	t.Helper()
	st, err := os.Stat(path)
	require.NoError(t, err)
	return st.Size()
}

func quantizeTo(t *testing.T, ft FType, mutate func(*QuantizeParams)) string {
	t.Helper()
	p := DefaultQuantizeParams()
	p.FType = ft
	if mutate != nil {
		mutate(&p)
	}
	out := filepath.Join(t.TempDir(), "out.gguf")
	require.NoError(t, Quantize(testModel, out, p))
	return out
}

func loadFile(t *testing.T, path string) *Model {
	t.Helper()
	m, err := LoadModel(path, DefaultModelParams())
	require.NoError(t, err)
	t.Cleanup(func() { _ = m.Close() })
	return m
}

func TestQuantizeProducesSmallerWorkingModels(t *testing.T) {
	LeakCheck(t)
	original := fileSize(t, testModel)
	base := promptLogits(t, loadTestModel(t), nil)

	for _, tc := range []struct {
		name string
		ft   FType
		tol  float64 // largest logit difference from the f32 model; 0 = only check it runs
	}{
		{"q8_0", FTypeMostlyQ80, 0.5},
		{"f16", FTypeMostlyF16, 0.1},
		{"q4_0", FTypeMostlyQ40, 0},
		{"q4_k_m", FTypeMostlyQ4KM, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out := quantizeTo(t, tc.ft, nil)
			require.Less(t, fileSize(t, out), original, "smaller than the f32 original")
			m := loadFile(t, out)
			require.Equal(t, tc.ft, m.FType())
			logits := promptLogits(t, m, nil)
			requireFinite(t, logits)
			if tc.tol > 0 {
				require.Less(t, maxAbsDiff(base, logits), tc.tol, "close to the f32 model")
				require.Equal(t, argmax(base), argmax(logits), "predicts the same next token")
			}
		})
	}
}

func TestQuantizeOptions(t *testing.T) {
	LeakCheck(t)
	base := promptLogits(t, loadTestModel(t), nil)

	dry := filepath.Join(t.TempDir(), "dry.gguf")
	p := DefaultQuantizeParams()
	p.FType = FTypeMostlyQ80
	p.DryRun = true
	require.NoError(t, Quantize(testModel, dry, p))
	_, err := os.Stat(dry)
	require.True(t, os.IsNotExist(err), "a dry run writes nothing")

	copied := quantizeTo(t, FTypeMostlyQ80, func(p *QuantizeParams) { p.OnlyCopy = true })
	require.InDelta(t, fileSize(t, testModel), fileSize(t, copied), 4096, "tensors are copied unchanged")
	require.Equal(t, base, promptLogits(t, loadFile(t, copied), nil))

	plain := quantizeTo(t, FTypeMostlyQ40, nil)
	forced := quantizeTo(t, FTypeMostlyQ80, func(p *QuantizeParams) { p.OutputTensorType = TensorTypeQ40 })
	require.NotEqual(t, fileSize(t, plain), fileSize(t, forced))
	requireFinite(t, promptLogits(t, loadFile(t, forced), nil))

	threaded := quantizeTo(t, FTypeMostlyQ80, func(p *QuantizeParams) { p.NThreads = 2 })
	single := quantizeTo(t, FTypeMostlyQ80, func(p *QuantizeParams) { p.NThreads = 1 })
	a, err := os.ReadFile(threaded)
	require.NoError(t, err)
	b, err := os.ReadFile(single)
	require.NoError(t, err)
	require.Equal(t, a, b, "the thread count does not change the result")
}

func TestRequantizingNeedsPermission(t *testing.T) {
	LeakCheck(t)
	SetLogger(func(LogLevel, string) {})
	t.Cleanup(func() { SetLogger(nil) })
	q8 := quantizeTo(t, FTypeMostlyQ80, nil)

	p := DefaultQuantizeParams()
	p.FType = FTypeMostlyQ40
	out := filepath.Join(t.TempDir(), "re.gguf")
	require.ErrorIs(t, Quantize(q8, out, p), ErrQuantize, "q8_0 is already quantized")
	p.AllowRequantize = true
	require.NoError(t, Quantize(q8, out, p))
	requireFinite(t, promptLogits(t, loadFile(t, out), nil))
}

func TestQuantizeFailuresAreCleanAndLeaveNothingBehind(t *testing.T) {
	LeakCheck(t)
	SetLogger(func(LogLevel, string) {})
	t.Cleanup(func() { SetLogger(nil) })
	dir := t.TempDir()
	p := DefaultQuantizeParams()
	p.FType = FTypeMostlyQ80
	junk := filepath.Join(dir, "junk.gguf")
	require.NoError(t, os.WriteFile(junk, []byte("not a gguf"), 0o600))

	for name, in := range map[string]string{"missing input": filepath.Join(dir, "nope.gguf"), "junk input": junk} {
		out := filepath.Join(dir, "out-"+name+".gguf")
		require.ErrorIs(t, Quantize(in, out, p), ErrQuantize, name)
		_, err := os.Stat(out)
		require.True(t, os.IsNotExist(err), "%s: no partial output", name)
	}
	require.ErrorIs(t, Quantize(testModel, "/nonexistent-dir/x/out.gguf", p), ErrQuantize, "unwritable output")

	// a file that already existed is never deleted by a failure
	existing := filepath.Join(dir, "existing.gguf")
	require.NoError(t, os.WriteFile(existing, []byte("keep me"), 0o600))
	require.ErrorIs(t, Quantize(junk, existing, p), ErrQuantize)
	kept, err := os.ReadFile(existing)
	require.NoError(t, err)
	require.Equal(t, "keep me", string(kept))
}

func TestQuantizeRejectsInvalidArguments(t *testing.T) {
	out := filepath.Join(t.TempDir(), "x.gguf")
	good := DefaultQuantizeParams()
	good.FType = FTypeMostlyQ80
	require.ErrorIs(t, Quantize("", out, good), ErrInvalidArgument)
	require.ErrorIs(t, Quantize(testModel, "", good), ErrInvalidArgument)

	bad := good
	bad.FType = FType(999)
	require.ErrorIs(t, Quantize(testModel, out, bad), ErrInvalidArgument)
	bad.FType = FTypeGuessed
	require.ErrorIs(t, Quantize(testModel, out, bad), ErrInvalidArgument, "the guessed flag is for loaded models")
	bad = good
	bad.OutputTensorType = TensorType(-1)
	require.ErrorIs(t, Quantize(testModel, out, bad), ErrInvalidArgument)
	bad.OutputTensorType = TensorType(999)
	require.ErrorIs(t, Quantize(testModel, out, bad), ErrInvalidArgument)
	bad = good
	bad.TokenEmbeddingType = TensorType(999)
	require.ErrorIs(t, Quantize(testModel, out, bad), ErrInvalidArgument)
	bad = good
	bad.KVOverrides = []KVOverride{{Key: "", Value: 1}}
	require.ErrorIs(t, Quantize(testModel, out, bad), ErrInvalidArgument)

	onlyCopy := DefaultQuantizeParams()
	onlyCopy.OnlyCopy = true
	require.NoError(t, Quantize(testModel, out, onlyCopy), "the default file type is valid")
	onlyCopy.FType = FType(999)
	require.ErrorIs(t, Quantize(testModel, out, onlyCopy), ErrInvalidArgument, "an unknown file type is rejected even when copying")
}

func TestQuantizeAbort(t *testing.T) {
	LeakCheck(t)
	SetLogger(func(LogLevel, string) {})
	t.Cleanup(func() { SetLogger(nil) })
	p := DefaultQuantizeParams()
	p.FType = FTypeMostlyQ80

	calls := 0
	p.Abort = func() bool { calls++; return true }
	out := filepath.Join(t.TempDir(), "aborted.gguf")
	require.ErrorIs(t, Quantize(testModel, out, p), ErrAborted)
	require.NotErrorIs(t, Quantize(testModel, out, p), ErrQuantize)
	require.Positive(t, calls)
	_, err := os.Stat(out)
	require.True(t, os.IsNotExist(err), "the truncated half-written file is removed")

	p.Abort = func() bool { panic("stop quantizing") }
	require.PanicsWithValue(t, "stop quantizing", func() { _ = Quantize(testModel, out, p) })
	_, err = os.Stat(out)
	require.True(t, os.IsNotExist(err))

	p.Abort = func() bool { return false } // never aborts: the callback is polled and the job completes
	require.NoError(t, Quantize(testModel, out, p))
	require.Positive(t, fileSize(t, out))
}

func TestQuantizeKVOverridesApplyToTheOutput(t *testing.T) {
	LeakCheck(t)
	out := quantizeTo(t, FTypeMostlyQ80, func(p *QuantizeParams) {
		p.KVOverrides = []KVOverride{{Key: "llama.context_length", Value: 777}}
	})
	require.Equal(t, 777, loadFile(t, out).NCtxTrain())
}

func TestSaveToFileRoundTrip(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	path := filepath.Join(t.TempDir(), "saved.gguf")
	require.NoError(t, m.SaveToFile(path))
	require.Positive(t, fileSize(t, path))

	saved := loadFile(t, path)
	require.Equal(t, m.NLayer(), saved.NLayer())
	require.Equal(t, m.NEmbd(), saved.NEmbd())
	require.Equal(t, promptLogits(t, m, nil), promptLogits(t, saved, nil), "the saved model computes exactly the same logits")

	require.ErrorIs(t, m.SaveToFile("/nonexistent-dir/x/out.gguf"), ErrSave)
	require.ErrorIs(t, m.SaveToFile(""), ErrInvalidArgument)

	closed, err := LoadModel(testModel, DefaultModelParams())
	require.NoError(t, err)
	require.NoError(t, closed.Close())
	require.ErrorIs(t, closed.SaveToFile(path), ErrClosed)
}

func TestTensorTypeNames(t *testing.T) {
	require.Equal(t, "f32", TensorTypeF32.String())
	require.Equal(t, "q8_0", TensorTypeQ80.String())
	require.Equal(t, "q4_K", TensorTypeQ4K.String())
	require.NotEmpty(t, TensorTypeDefault.String())
	require.Equal(t, "TensorType(99)", TensorType(99).String())
	require.Equal(t, "TensorType(-1)", TensorType(-1).String())
}
