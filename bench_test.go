package cria

import (
	"context"
	"strconv"
	"testing"
)

// quiet keeps llama.cpp's loader logging out of benchmark results.
func quiet(b *testing.B) {
	b.Helper()
	SetLogger(func(LogLevel, string) {})
	b.Cleanup(func() { SetLogger(nil) })
}

func benchBatch(b *testing.B) (*Batch, []Token) {
	b.Helper()
	quiet(b)
	m, err := LoadModel(testModel, DefaultModelParams())
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = m.Close() })
	p := singleThreadParamsB()
	p.NBatch = 512
	p.NCtx = 512
	c, err := NewContext(m, p)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = c.Close() })
	batch, err := NewBatch(c)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = batch.Close() })
	toks := make([]Token, 512)
	for i := range toks {
		toks[i] = Token(5 + i%100)
	}
	return batch, toks
}

func singleThreadParamsB() ContextParams {
	p := DefaultContextParams()
	p.NThreads = 1
	p.NThreadsBatch = 1
	return p
}

// Filling a 512-token batch: one cgo call per token (Add, which makes three) against one call.
func BenchmarkBatchAddPerToken(b *testing.B) {
	batch, toks := benchBatch(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		batch.Clear()
		for j, tok := range toks {
			if _, err := batch.Add(0, tok, Pos(j), j == len(toks)-1); err != nil {
				b.Fatal(err)
			}
		}
	}
}

func BenchmarkBatchAddTokens(b *testing.B) {
	batch, toks := benchBatch(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		batch.Clear()
		if err := batch.AddTokens(0, toks, 0, true); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkLogitsCopyVsAppend(b *testing.B) {
	quiet(b)
	m, err := LoadModel(testModel, DefaultModelParams())
	if err != nil {
		b.Fatal(err)
	}
	defer m.Close()
	c, err := NewContext(m, singleThreadParamsB())
	if err != nil {
		b.Fatal(err)
	}
	defer c.Close()
	batch, _ := NewBatch(c)
	defer batch.Close()
	if err := batch.AddTokens(0, []Token{1, 5, 6}, 0, true); err != nil {
		b.Fatal(err)
	}
	if err := c.Decode(batch); err != nil {
		b.Fatal(err)
	}
	b.Run("Logits", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, err := c.Logits(-1); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("AppendLogits", func(b *testing.B) {
		b.ReportAllocs()
		buf := make([]float32, 0, c.NVocab())
		for i := 0; i < b.N; i++ {
			if _, err := c.AppendLogits(buf[:0], -1); err != nil {
				b.Fatal(err)
			}
		}
	})
}

// What a Go abort callback costs: llama.cpp polls it after every compute-graph node.
func BenchmarkDecodeAbortCallback(b *testing.B) {
	quiet(b)
	m, err := LoadModel(smolModel, DefaultModelParams())
	if err != nil {
		b.Skipf("%s not available: %v", smolModel, err)
	}
	defer m.Close()
	p := DefaultContextParams()
	p.NCtx = 256
	p.NBatch = 64
	p.NUbatch = 64
	p.NThreads = 4
	p.NThreadsBatch = 4
	c, err := NewContext(m, p)
	if err != nil {
		b.Fatal(err)
	}
	defer c.Close()
	batch, err := NewBatch(c)
	if err != nil {
		b.Fatal(err)
	}
	defer batch.Close()
	mem, _ := c.Memory()
	toks := make([]Token, 32)
	for i := range toks {
		toks[i] = Token(100 + i)
	}

	var polls int64
	cancelled := context.Background()
	for _, n := range []int{1, 32} { // 1 token is the generation loop, 32 a small prompt
		run := func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				batch.Clear()
				_ = mem.Clear(false)
				if err := batch.AddTokens(0, toks[:n], 0, true); err != nil {
					b.Fatal(err)
				}
				if err := c.Decode(batch); err != nil {
					b.Fatal(err)
				}
			}
		}
		name := func(s string) string { return s + "/" + strconv.Itoa(n) + "tok" }
		b.Run(name("none"), func(b *testing.B) { _ = c.SetAbortCallback(nil); run(b) })
		b.Run(name("func-false"), func(b *testing.B) {
			_ = c.SetAbortCallback(func() bool { polls++; return false })
			run(b)
		})
		b.Run(name("ctx-Err"), func(b *testing.B) {
			_ = c.SetAbortCallback(func() bool { return cancelled.Err() != nil })
			run(b)
		})
	}
	b.Logf("callback polls in total: %d", polls)
}
