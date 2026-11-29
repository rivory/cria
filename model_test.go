package cria

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestLoadModelMetadata(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)

	require.Positive(t, m.NCtxTrain())
	require.Positive(t, m.NEmbd())
	require.Positive(t, m.NLayer())
	require.Positive(t, m.NHead())
	require.Positive(t, m.NHeadKV())
	require.Positive(t, m.NParams())
	require.Positive(t, m.Size())
	require.NotEmpty(t, m.Desc())
	require.True(t, m.HasDecoder())
	require.False(t, m.HasEncoder())
	require.False(t, m.IsRecurrent())
}

func TestLoadModelMissingFile(t *testing.T) {
	LeakCheck(t)
	SetLogger(func(LogLevel, string) {}) // keep the expected error out of the test output
	t.Cleanup(func() { SetLogger(nil) })

	m, err := LoadModel("models/does-not-exist.gguf", DefaultModelParams())
	require.ErrorIs(t, err, ErrModelLoad)
	require.Nil(t, m)
}

func TestLoadModelVocabOnly(t *testing.T) {
	LeakCheck(t)
	p := DefaultModelParams()
	p.VocabOnly = true
	m, err := LoadModel(testModel, p)
	require.NoError(t, err)
	require.NoError(t, m.Close())
}

func TestModelCloseIsIdempotent(t *testing.T) {
	LeakCheck(t)
	m, err := LoadModel(testModel, DefaultModelParams())
	require.NoError(t, err)
	require.NoError(t, m.Close())
	require.NoError(t, m.Close())
	require.NoError(t, (*Model)(nil).Close())
}

func TestDefaultParams(t *testing.T) {
	cp := DefaultContextParams()
	require.Positive(t, cp.NBatch)
	require.Positive(t, cp.NUbatch)
	require.Positive(t, cp.NThreads)
	require.Positive(t, cp.NSeqMax)
}
