package cria

import (
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func renameCopies(t *testing.T, paths []string) []string {
	t.Helper()
	dir := t.TempDir()
	var out []string
	for i, p := range paths {
		data, err := os.ReadFile(p)
		require.NoError(t, err)
		np := filepath.Join(dir, string(rune('a'+i))+"-weights.bin")
		require.NoError(t, os.WriteFile(np, data, 0o600))
		out = append(out, np)
	}
	return out
}

func TestSplitPathHelpers(t *testing.T) {
	// the index counts from 0 although the file name counts from 1 (llama.h's own example differs)
	got, err := SplitPath("/models/ggml-model-q4_0", 0, 4)
	require.NoError(t, err)
	require.Equal(t, "/models/ggml-model-q4_0-00001-of-00004.gguf", got)
	got, err = SplitPath("m", 3, 4)
	require.NoError(t, err)
	require.Equal(t, "m-00004-of-00004.gguf", got)

	for _, c := range [][2]int{{4, 4}, {-1, 4}, {0, 0}, {0, -1}} {
		_, err := SplitPath("m", c[0], c[1])
		require.ErrorIs(t, err, ErrInvalidArgument, "%v", c)
	}

	prefix, ok := SplitPrefix("/models/ggml-model-q4_0-00002-of-00004.gguf", 1, 4)
	require.True(t, ok)
	require.Equal(t, "/models/ggml-model-q4_0", prefix)
	_, ok = SplitPrefix("/models/ggml-model-q4_0-00002-of-00004.gguf", 0, 4)
	require.False(t, ok, "the name is part 2, not part 1")
	_, ok = SplitPrefix("/models/ggml-model-q4_0-00002-of-00004.gguf", 1, 3)
	require.False(t, ok, "wrong count")
	_, ok = SplitPrefix("plain.gguf", 0, 1)
	require.False(t, ok)
	_, ok = SplitPrefix("x", 5, 4)
	require.False(t, ok)

	// the two are inverses
	for no := 0; no < 5; no++ {
		path, err := SplitPath("some/dir/model", no, 5)
		require.NoError(t, err)
		prefix, ok := SplitPrefix(path, no, 5)
		require.True(t, ok)
		require.Equal(t, "some/dir/model", prefix)
	}
}

func TestLoadModelFromSplitsGivesTheSameModel(t *testing.T) {
	LeakCheck(t)
	base := promptLogits(t, loadTestModel(t), nil)

	for _, parts := range []int{2, 3} {
		paths := renameCopies(t, splitGGUF(t, testModel, parts)) // names discovery cannot guess
		m, err := LoadModelFromSplits(paths, DefaultModelParams())
		require.NoError(t, err, "%d splits", parts)
		t.Cleanup(func() { _ = m.Close() })
		require.Equal(t, 5, m.NLayer())
		require.Equal(t, 64, m.NEmbd())
		require.Equal(t, base, promptLogits(t, m, nil), "the split model computes exactly the same logits")
	}
}

func TestLoadModelFindsTheOtherSplitsByName(t *testing.T) {
	LeakCheck(t)
	paths := splitGGUF(t, testModel, 2) // standard <name>-00001-of-00002.gguf names
	m, err := LoadModel(paths[0], DefaultModelParams())
	require.NoError(t, err)
	t.Cleanup(func() { _ = m.Close() })
	require.Equal(t, promptLogits(t, loadTestModel(t), nil), promptLogits(t, m, nil))
}

func TestBadSplitListsFailWithoutCrashing(t *testing.T) {
	LeakCheck(t)
	SetLogger(func(LogLevel, string) {})
	t.Cleanup(func() { SetLogger(nil) })
	two := renameCopies(t, splitGGUF(t, testModel, 2))
	three := renameCopies(t, splitGGUF(t, testModel, 3))

	_, err := LoadModelFromSplits(nil, DefaultModelParams())
	require.ErrorIs(t, err, ErrInvalidArgument)
	_, err = LoadModelFromSplits([]string{}, DefaultModelParams())
	require.ErrorIs(t, err, ErrInvalidArgument)
	_, err = LoadModelFromSplits([]string{two[0], ""}, DefaultModelParams())
	require.ErrorIs(t, err, ErrInvalidArgument)

	for name, paths := range map[string][]string{
		"only the first part":      two[:1],
		"parts in the wrong order": {two[1], two[0]},
		"the first part twice":     {two[0], two[0]},
		"a part that is missing":   {two[0], two[1] + ".missing"},
		"too few parts":            three[:2],
	} {
		m, err := LoadModelFromSplits(paths, DefaultModelParams())
		require.ErrorIs(t, err, ErrModelLoad, name)
		require.Nil(t, m, name)
	}
}

func TestKVOverridesChangeTheModel(t *testing.T) {
	LeakCheck(t)
	plain := loadTestModel(t)
	plainVocab, err := plain.Vocab()
	require.NoError(t, err)
	require.True(t, plainVocab.AddBOS())
	trained := plain.NCtxTrain()

	p := DefaultModelParams()
	p.KVOverrides = []KVOverride{
		{"llama.context_length", 1024},          // int
		{"tokenizer.ggml.add_bos_token", false}, // bool
		{"llama.rope.freq_base", 12345.0},       // float, accepted as a type
	}
	m, err := LoadModel(testModel, p)
	require.NoError(t, err)
	t.Cleanup(func() { _ = m.Close() })

	require.Equal(t, 1024, m.NCtxTrain())
	require.NotEqual(t, trained, m.NCtxTrain())
	v, err := m.Vocab()
	require.NoError(t, err)
	require.False(t, v.AddBOS(), "the BOS token is switched off")
}

func TestKVOverrideTypesAndMismatches(t *testing.T) {
	LeakCheck(t)
	SetLogger(func(LogLevel, string) {})
	t.Cleanup(func() { SetLogger(nil) })

	// every integer and float flavor converts
	for _, v := range []any{int(7), int64(7), float32(1.5), float64(1.5), true, "text"} {
		p := DefaultModelParams()
		p.KVOverrides = []KVOverride{{"cria.test.unused_key", v}}
		m, err := LoadModel(testModel, p)
		require.NoError(t, err, "%T: an override of a key the model never reads is harmless", v)
		require.NoError(t, m.Close())
	}

	// a wrong type is ignored by llama.cpp with a warning
	p := DefaultModelParams()
	p.KVOverrides = []KVOverride{{"llama.context_length", true}}
	m, err := LoadModel(testModel, p)
	require.NoError(t, err)
	require.Equal(t, loadTestModel(t).NCtxTrain(), m.NCtxTrain(), "a bool for an int key changes nothing")
	require.NoError(t, m.Close())
}

func TestInvalidKVOverridesAreRejectedBeforeLoading(t *testing.T) {
	LeakCheck(t)
	for name, o := range map[string]KVOverride{
		"empty key":                 {"", 1},
		"a key that is too long":    {strings.Repeat("k", 200), 1},
		"a string that is too long": {"general.name", strings.Repeat("v", 200)},
		"an unsupported type":       {"llama.context_length", []int{1}},
		"nil":                       {"llama.context_length", nil},
	} {
		p := DefaultModelParams()
		p.KVOverrides = []KVOverride{o}
		m, err := LoadModel(testModel, p)
		require.ErrorIs(t, err, ErrInvalidArgument, name)
		require.Nil(t, m, name)
	}
	// the longest key and string that fit
	p := DefaultModelParams()
	p.KVOverrides = []KVOverride{{strings.Repeat("k", 127), strings.Repeat("v", 127)}}
	m, err := LoadModel(testModel, p)
	require.NoError(t, err)
	require.NoError(t, m.Close())
}

func TestKVOverridesWorkWithSplitsToo(t *testing.T) {
	LeakCheck(t)
	paths := renameCopies(t, splitGGUF(t, testModel, 2))
	p := DefaultModelParams()
	p.KVOverrides = []KVOverride{{"llama.context_length", 512}}
	m, err := LoadModelFromSplits(paths, p)
	require.NoError(t, err)
	t.Cleanup(func() { _ = m.Close() })
	require.Equal(t, 512, m.NCtxTrain())
}

func TestTensorSplit(t *testing.T) {
	LeakCheck(t)
	for _, split := range [][]float32{{1}, {0.5, 0.5}, make([]float32, MaxDevices())} {
		p := DefaultModelParams()
		p.TensorSplit = split
		m, err := LoadModel(testModel, p)
		require.NoError(t, err, "a CPU-only build ignores the split, but it must be accepted")
		require.NoError(t, m.Close())
	}
	for name, split := range map[string][]float32{
		"more than MaxDevices": make([]float32, MaxDevices()+1),
		"negative":             {1, -1},
		"NaN":                  {float32(math.NaN())},
	} {
		p := DefaultModelParams()
		p.TensorSplit = split
		m, err := LoadModel(testModel, p)
		require.ErrorIs(t, err, ErrInvalidArgument, name)
		require.Nil(t, m, name)
	}
}

func TestNUMAInit(t *testing.T) {
	require.NoError(t, NUMAInit(NumaDisabled))
	require.NoError(t, NUMAInit(NumaDisabled), "calling it again is harmless")
	for _, bad := range []NumaStrategy{-1, 5, 99} {
		require.ErrorIs(t, NUMAInit(bad), ErrInvalidArgument, "%d", bad)
	}
	if runtime.GOOS == "darwin" {
		// macOS has no NUMA: every strategy is a no-op there. They are not tried on Linux, where a
		// strategy that needs a NUMA machine could change process-wide state for the other tests.
		for _, s := range []NumaStrategy{NumaDistribute, NumaIsolate, NumaNumactl, NumaMirror} {
			require.NoError(t, NUMAInit(s))
		}
	}
	m, err := LoadModel(testModel, DefaultModelParams())
	require.NoError(t, err, "models still load afterwards")
	require.NoError(t, m.Close())
}
