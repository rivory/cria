package cria

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestNewContext(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)

	p := DefaultContextParams()
	p.NCtx = 100 // llama.cpp pads n_ctx up to a multiple of 256
	p.NBatch = 64
	p.NUbatch = 32
	p.NThreads = 2
	p.NThreadsBatch = 2
	ctx, err := NewContext(m, p)
	require.NoError(t, err)
	t.Cleanup(func() { _ = ctx.Close() })

	require.Same(t, m, ctx.Model())
	require.EqualValues(t, 256, ctx.NCtx())
	require.EqualValues(t, 64, ctx.NBatch())
	require.EqualValues(t, 32, ctx.NUbatch())
	require.Equal(t, 2, ctx.NThreads())
	require.Equal(t, 2, ctx.NThreadsBatch())

	ctx.SetNThreads(3, 4)
	require.Equal(t, 3, ctx.NThreads())
	require.Equal(t, 4, ctx.NThreadsBatch())
}

func TestManyContextsOneModel(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	var ctxs []*Context
	for i := 0; i < 3; i++ {
		c, err := NewContext(m, DefaultContextParams())
		require.NoError(t, err)
		ctxs = append(ctxs, c)
	}
	require.EqualValues(t, 3, LiveHandles()["context"])
	for _, c := range ctxs {
		require.NoError(t, c.Close())
	}
}

func TestModelCloseWithOpenContext(t *testing.T) {
	LeakCheck(t)
	m, err := LoadModel(testModel, DefaultModelParams())
	require.NoError(t, err)
	ctx, err := NewContext(m, DefaultContextParams())
	require.NoError(t, err)

	require.ErrorIs(t, m.Close(), ErrInUse) // frees nothing
	require.NoError(t, ctx.Close())
	require.NoError(t, ctx.Close()) // idempotent
	require.NoError(t, m.Close())
}

func TestNewContextOnClosedModel(t *testing.T) {
	LeakCheck(t)
	m, err := LoadModel(testModel, DefaultModelParams())
	require.NoError(t, err)
	require.NoError(t, m.Close())

	ctx, err := NewContext(m, DefaultContextParams())
	require.ErrorIs(t, err, ErrClosed)
	require.Nil(t, ctx)
}

type fakeT struct {
	cleanups []func()
	errs     []string
}

func (f *fakeT) Helper()           {}
func (f *fakeT) Cleanup(fn func()) { f.cleanups = append(f.cleanups, fn) }
func (f *fakeT) Errorf(format string, args ...any) {
	f.errs = append(f.errs, format)
}
func (f *fakeT) finish() {
	for i := len(f.cleanups) - 1; i >= 0; i-- {
		f.cleanups[i]()
	}
}

func TestLeakCheckDetectsLeaks(t *testing.T) {
	ft := &fakeT{}
	LeakCheck(ft)
	m, err := LoadModel(testModel, DefaultModelParams())
	require.NoError(t, err)
	ctx, err := NewContext(m, DefaultContextParams())
	require.NoError(t, err)

	ft.finish()
	require.Len(t, ft.errs, 1, "leaked model and context must be reported")

	require.NoError(t, ctx.Close())
	require.NoError(t, m.Close())
}

func TestLeakCheckPassesWhenClosed(t *testing.T) {
	ft := &fakeT{}
	LeakCheck(ft)
	m, err := LoadModel(testModel, DefaultModelParams())
	require.NoError(t, err)
	require.NoError(t, m.Close())

	ft.finish()
	require.Empty(t, ft.errs)
}
