package cria

import (
	"reflect"
	"testing"

	"github.com/stretchr/testify/require"
)

var errorType = reflect.TypeOf((*error)(nil)).Elem()

// callEveryMethod calls every exported method of obj except Close with zero-valued arguments. If a
// method forgot to check that the object is closed it would hand a freed pointer to llama.cpp and
// crash the test process. Methods that return an error must report ErrClosed.
func callEveryMethod(t *testing.T, obj any) {
	t.Helper()
	v := reflect.ValueOf(obj)
	typ := v.Type()
	require.Positive(t, typ.NumMethod())
	for i := 0; i < typ.NumMethod(); i++ {
		method := typ.Method(i)
		if method.Name == "Close" {
			continue
		}
		t.Run(typ.Elem().Name()+"."+method.Name, func(t *testing.T) {
			fn := v.Method(i)
			args := make([]reflect.Value, fn.Type().NumIn())
			for j := range args {
				args[j] = reflect.Zero(fn.Type().In(j))
			}
			out := fn.Call(args)
			if n := len(out); n > 0 && fn.Type().Out(n-1) == errorType {
				err, _ := out[n-1].Interface().(error)
				require.ErrorIs(t, err, ErrClosed, "%s on a closed object", method.Name)
			}
		})
	}
}

func TestClosedModelAndVocabAreSafe(t *testing.T) {
	m, err := LoadModel(testModel, DefaultModelParams())
	require.NoError(t, err)
	vocab, err := m.Vocab() // obtained while the model is open, dangles once it closes
	require.NoError(t, err)
	require.NoError(t, m.Close())

	callEveryMethod(t, m)
	callEveryMethod(t, vocab)
	require.Zero(t, m.NEmbd())
	require.Equal(t, "", m.Desc())
	require.Equal(t, TokenNull, vocab.BOS())
	require.Zero(t, vocab.NTokens())
}

func TestClosedContextBatchAndMemoryAreSafe(t *testing.T) {
	m := loadTestModel(t)
	c, err := NewContext(m, singleThreadParams())
	require.NoError(t, err)
	b, err := NewBatch(c)
	require.NoError(t, err)
	mem, err := c.Memory()
	require.NoError(t, err)

	require.NoError(t, b.Close())
	callEveryMethod(t, b)

	require.NoError(t, c.Close())
	callEveryMethod(t, c)
	callEveryMethod(t, mem)
	require.Zero(t, c.NCtx())
	require.Equal(t, PoolingUnspecified, c.PoolingType())
}

func TestClosedAndSpentSamplersAreSafe(t *testing.T) {
	single, err := NewGreedySampler()
	require.NoError(t, err)
	require.NoError(t, single.Close())
	callEveryMethod(t, single)

	chain, err := NewSamplerChain(DefaultSamplerChainParams())
	require.NoError(t, err)
	spent, err := NewTopKSampler(5)
	require.NoError(t, err)
	require.NoError(t, chain.Add(spent)) // now owned by the chain: the Go value is spent
	callEveryMethod(t, spent)
	require.NoError(t, chain.Close())
	callEveryMethod(t, chain)
	require.Equal(t, "", chain.Name())
	require.Zero(t, chain.N())
}

func TestDecodeValidatesTheBatch(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	c1 := newTestContext(t, m, singleThreadParams())
	c2 := newTestContext(t, m, singleThreadParams())
	b1 := newTestBatch(t, c1)
	_, err := b1.Add(0, 1, 0, true)
	require.NoError(t, err)

	// a batch belongs to the context that created it: another context would read the wrong cache
	require.ErrorIs(t, c2.Decode(b1), ErrInvalidBatch)
	require.ErrorIs(t, c2.Encode(b1), ErrInvalidBatch)
	require.ErrorIs(t, c1.Decode(nil), ErrClosed)

	closed := newTestBatch(t, c1)
	require.NoError(t, closed.Close())
	require.ErrorIs(t, c1.Decode(closed), ErrClosed)
	require.ErrorIs(t, c1.Encode(closed), ErrClosed)

	require.NoError(t, c1.Decode(b1), "the right context still decodes it")
}
