package cria

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// generateWith decodes prompt, then samples up to maxTokens with sampler, stopping at an
// end-of-generation token. It returns the raw token pieces joined, and whether generation ended
// on its own (an EOG token).
func generateWith(t *testing.T, m *Model, prompt string, parseSpecial bool, sampler *Sampler, maxTokens int) (string, bool) {
	t.Helper()
	v, err := m.Vocab()
	require.NoError(t, err)
	p := DefaultContextParams()
	p.NCtx = 512
	p.NThreads = 1
	p.NThreadsBatch = 1
	c := newTestContext(t, m, p)
	b := newTestBatch(t, c)
	toks, err := v.Tokenize(prompt, v.AddBOS(), parseSpecial)
	require.NoError(t, err)
	require.NoError(t, b.AddTokens(0, toks, 0, true))

	var sb strings.Builder
	for i := 0; i < maxTokens; i++ {
		require.NoError(t, c.Decode(b))
		tok, err := sampler.Sample(c, -1)
		require.NoError(t, err)
		if v.IsEOG(tok) {
			return sb.String(), true
		}
		sb.WriteString(v.TokenToPiece(tok, 0, false))
		next, err := mustMemory(t, c).NextPos(0)
		require.NoError(t, err)
		b.Clear()
		require.NoError(t, b.AddTokens(0, []Token{tok}, next, true))
	}
	return sb.String(), false
}

func grammarChain(t *testing.T, v *Vocab, grammar string, after ...func() (*Sampler, error)) *Sampler {
	t.Helper()
	steps := []func() (*Sampler, error){func() (*Sampler, error) { return NewGrammarSampler(v, grammar, "root") }}
	steps = append(steps, after...)
	return chainOf(t, steps...)
}

func greedyStep() (*Sampler, error) { return NewGreedySampler() }

func TestGrammarConstrainsOutput(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	v, err := m.Vocab()
	require.NoError(t, err)

	// The tiny model's SPM vocabulary puts a leading space on word pieces, so the grammar spells
	// the pieces out. Without it a greedy run would produce a story.
	chain := grammarChain(t, v, `root ::= ( " a" | " b" | " c" )+`, greedyStep)
	text, ended := generateWith(t, m, "Once upon a time", false, chain, 8)
	require.False(t, ended, "the repetition never ends, so generation only stops at the token limit")
	require.Regexp(t, regexp.MustCompile(`^( [abc])+$`), text, "only the allowed words")
	require.Greater(t, len(text), 8)

	// the same prompt without the grammar says something else entirely
	free, _ := generateWith(t, m, "Once upon a time", false, chainOf(t, greedyStep), 8)
	require.NotRegexp(t, regexp.MustCompile(`^( [abc])+$`), free)
}

func TestGrammarEndsGenerationWhenComplete(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	v, err := m.Vocab()
	require.NoError(t, err)

	chain := grammarChain(t, v, `root ::= " a" " b"`, greedyStep)
	text, ended := generateWith(t, m, "Once upon a time", false, chain, 10)
	require.Equal(t, " a b", text)
	require.True(t, ended, "once the grammar is complete only an end-of-generation token is allowed")
}

func TestGrammarSamplerResetStartsOver(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	v, err := m.Vocab()
	require.NoError(t, err)
	chain := grammarChain(t, v, `root ::= " a" " b"`, greedyStep)

	first, _ := generateWith(t, m, "Once upon a time", false, chain, 10)
	chain.Reset()
	second, _ := generateWith(t, m, "Once upon a time", false, chain, 10)
	require.Equal(t, " a b", first)
	require.Equal(t, first, second)
}

func TestInvalidGrammarsReturnErrGrammar(t *testing.T) {
	LeakCheck(t)
	SetLogger(func(LogLevel, string) {})
	t.Cleanup(func() { SetLogger(nil) })
	m := loadTestModel(t)
	v, err := m.Vocab()
	require.NoError(t, err)

	for _, bad := range []string{`root ::= "a`, `root ::= [a`, `root ::= foo`, `root ::= root "a"`, `root ::= ( "a"`, `garbage here`} {
		s, err := NewGrammarSampler(v, bad, "root")
		require.ErrorIs(t, err, ErrGrammar, bad)
		require.Nil(t, s)
	}
	_, err = NewGrammarSampler(v, `root ::= "a"`, "missing")
	require.ErrorIs(t, err, ErrGrammar, "no such root rule")

	empty, err := NewGrammarSampler(v, "", "")
	require.NoError(t, err, "an empty grammar allows everything")
	require.NoError(t, empty.Close())
	defaultRoot, err := NewGrammarSampler(v, `root ::= "a"`, "")
	require.NoError(t, err, "the root rule defaults to \"root\"")
	require.NoError(t, defaultRoot.Close())
}

func TestGrammarRejectsATokenItForbids(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	v, err := m.Vocab()
	require.NoError(t, err)
	g, err := NewGrammarSampler(v, `root ::= " a"`, "root")
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Close() })

	allowed, err := v.Tokenize("a", false, false) // " a" in this vocabulary
	require.NoError(t, err)
	forbidden, err := v.Tokenize("b", false, false)
	require.NoError(t, err)

	// llama.cpp throws a C++ exception here, which would terminate the process
	require.ErrorIs(t, g.Accept(forbidden[0]), ErrSamplerRejected)
	g.Reset()
	require.NoError(t, g.Accept(allowed[0]))
}

func TestGrammarSamplerDiesWithItsModel(t *testing.T) {
	LeakCheck(t)
	m, err := LoadModel(testModel, DefaultModelParams())
	require.NoError(t, err)
	v, err := m.Vocab()
	require.NoError(t, err)
	g, err := NewGrammarSampler(v, `root ::= " a"`, "root")
	require.NoError(t, err)
	chain, err := NewSamplerChain(DefaultSamplerChainParams())
	require.NoError(t, err)
	inner, err := NewGrammarSampler(v, `root ::= " a"`, "root")
	require.NoError(t, err)
	require.NoError(t, chain.Add(inner))

	require.NoError(t, m.Close()) // the vocabulary the samplers point into is gone

	callEveryMethod(t, g)
	callEveryMethod(t, chain)
	require.NoError(t, g.Close(), "closing after the model is safe")
	require.NoError(t, chain.Close())
}

func TestLazyGrammar(t *testing.T) {
	LeakCheck(t)
	SetLogger(func(LogLevel, string) {})
	t.Cleanup(func() { SetLogger(nil) })
	m := loadTestModel(t)
	v, err := m.Vocab()
	require.NoError(t, err)

	// an invalid regex made llama.cpp throw and kill the process before the shim caught it
	_, err = NewLazyGrammarSampler(v, `root ::= " a"`, "root", []string{"(unclosed"}, nil)
	require.ErrorIs(t, err, ErrGrammar)
	_, err = NewLazyGrammarSampler(v, `root ::= " a"`, "root", nil, nil)
	require.ErrorIs(t, err, ErrInvalidArgument, "a lazy grammar needs a trigger")
	_, err = NewLazyGrammarSampler(v, `root ::= " a"`, "root", nil, []Token{512})
	require.ErrorIs(t, err, ErrInvalidToken)
	_, err = NewLazyGrammarSampler(v, `root ::=`, "missing", []string{"x"}, nil)
	require.ErrorIs(t, err, ErrGrammar)

	// a trigger that never appears leaves generation unconstrained
	lazy := grammarLazyChain(t, v, `root ::= ( " a" | " b" )+`, []string{`ZZZZ`}, nil)
	plain := chainOf(t, greedyStep)
	got, _ := generateWith(t, m, "Once upon a time", false, lazy, 8)
	want, _ := generateWith(t, m, "Once upon a time", false, plain, 8)
	require.Equal(t, want, got)

	// a trigger token that is the very first thing generated switches the grammar on
	first, err := v.Tokenize("Once", false, false)
	require.NoError(t, err)
	triggered := grammarLazyChain(t, v, `root ::= ( " a" | " b" )+`, nil, []Token{first[0]})
	_, _ = generateWith(t, m, "Once upon a time", false, triggered, 4) // must not crash
}

func grammarLazyChain(t *testing.T, v *Vocab, grammar string, patterns []string, tokens []Token) *Sampler {
	t.Helper()
	return chainOf(t,
		func() (*Sampler, error) { return NewLazyGrammarSampler(v, grammar, "root", patterns, tokens) },
		greedyStep)
}

func TestDRYSampler(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	v, err := m.Vocab()
	require.NoError(t, err)

	many := make([]string, DryMaxSeqBreakers+1)
	for i := range many {
		many[i] = fmt.Sprintf("breaker%d", i)
	}
	_, err = NewDRYSampler(v, 1, 1.75, 2, 64, many)
	require.ErrorIs(t, err, ErrInvalidArgument)
	dups := append(append([]string{}, many[:DryMaxSeqBreakers]...), many[0], many[1], "")
	ok, err := NewDRYSampler(v, 1, 1.75, 2, 64, dups)
	require.NoError(t, err, "duplicates and empty breakers do not count")
	require.NoError(t, ok.Close())

	a, b, c := Token(100), Token(101), Token(102)
	candidates := []Candidate{{Token: b, Logit: 10}, {Token: c, Logit: 9}, {Token: a, Logit: 8}}
	history := []Token{a, b, a, b, a}

	dry, err := NewDRYSampler(v, 5, 1.75, 2, 64, []string{"\n"})
	require.NoError(t, err)
	t.Cleanup(func() { _ = dry.Close() })
	out, _, err := dry.Apply(candidates)
	require.NoError(t, err)
	require.Equal(t, candidates, out, "no history, no penalty")

	for _, tok := range history {
		require.NoError(t, dry.Accept(tok))
	}
	out, _, err = dry.Apply(candidates)
	require.NoError(t, err)
	require.Less(t, out[0].Logit, float32(2), "B would extend the repeated A B A B: heavily penalized")
	require.Equal(t, float32(9), out[1].Logit, "other tokens are untouched")

	// DRY is silently disabled by a non-positive window (llama.cpp does not treat -1 as everything)
	off, err := NewDRYSampler(v, 5, 1.75, 2, -1, nil)
	require.NoError(t, err)
	t.Cleanup(func() { _ = off.Close() })
	for _, tok := range history {
		require.NoError(t, off.Accept(tok))
	}
	out, _, err = off.Apply(candidates)
	require.NoError(t, err)
	require.Equal(t, candidates, out)
}

func TestInfillSampler(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	v, err := m.Vocab()
	require.NoError(t, err)
	infill, err := NewInfillSampler(v)
	require.NoError(t, err)
	t.Cleanup(func() { _ = infill.Close() })
	eos := v.EOS()

	strong, _, err := infill.Apply([]Candidate{{eos, 5, 0}, {10, 1, 0}, {11, 1, 0}, {12, 1, 0}})
	require.NoError(t, err)
	require.Len(t, strong, 1, "an end-of-generation token that is likely enough is the only choice left")
	require.Equal(t, eos, strong[0].Token)

	weak, _, err := infill.Apply([]Candidate{{eos, -5, 0}, {10, 3, 0}, {11, 2, 0}})
	require.NoError(t, err)
	require.Equal(t, Token(10), weak[0].Token)
	require.Greater(t, weak[0].P, float32(0.99))
}

func TestAdaptivePSampler(t *testing.T) {
	LeakCheck(t)
	sample := func(seed uint32) []Token {
		a, err := NewAdaptivePSampler(0.5, 0.9, seed)
		require.NoError(t, err)
		t.Cleanup(func() { _ = a.Close() })
		var out []Token
		for i := 0; i < 8; i++ {
			cands, sel, err := a.Apply([]Candidate{{10, 3, 0}, {11, 2, 0}, {12, 1, 0}})
			require.NoError(t, err)
			require.GreaterOrEqual(t, sel, 0, "adaptive-p picks a token itself")
			out = append(out, cands[sel].Token)
			require.NoError(t, a.Accept(cands[sel].Token))
		}
		return out
	}
	require.Equal(t, sample(7), sample(7), "same seed, same choices")

	// it is a selector, so it works as the last sampler of a chain
	c, _, _ := promptContext(t, "Once upon a time")
	m := c.Model()
	chain := chainOf(t,
		func() (*Sampler, error) { return NewMinPSampler(0.05, 1) },
		func() (*Sampler, error) { return NewAdaptivePSampler(0.6, 0.9, 1) })
	tok, err := chain.Sample(c, -1)
	require.NoError(t, err)
	v, err := m.Vocab()
	require.NoError(t, err)
	require.True(t, int(tok) < v.NTokens())
}

func TestChainAtAndRemove(t *testing.T) {
	LeakCheck(t)
	chain, err := NewSamplerChain(DefaultSamplerChainParams())
	require.NoError(t, err)
	t.Cleanup(func() { _ = chain.Close() })
	for _, f := range []func() (*Sampler, error){
		func() (*Sampler, error) { return NewTopKSampler(5) },
		func() (*Sampler, error) { return NewTempSampler(0.8) },
		func() (*Sampler, error) { return NewDistSampler(1) },
	} {
		s, err := f()
		require.NoError(t, err)
		require.NoError(t, chain.Add(s))
	}
	require.Equal(t, 3, chain.N())

	view, err := chain.At(1)
	require.NoError(t, err)
	require.Contains(t, view.Name(), "temp")
	require.NoError(t, view.Close(), "closing a view does nothing")
	require.Equal(t, 3, chain.N(), "the chain still owns it")
	require.EqualValues(t, 1, LiveHandles()["sampler"], "a view is not a new handle")

	_, err = chain.At(3)
	require.ErrorIs(t, err, ErrInvalidArgument)
	_, err = chain.At(-1)
	require.ErrorIs(t, err, ErrInvalidArgument)
	g, _ := NewGreedySampler()
	t.Cleanup(func() { _ = g.Close() })
	_, err = g.At(0)
	require.ErrorIs(t, err, ErrInvalidSampler, "only chains have members")

	// removing hands ownership back
	handlesBefore := LiveHandles()["sampler"]
	view, err = chain.At(0)
	require.NoError(t, err)
	removed, err := chain.Remove(0)
	require.NoError(t, err)
	require.Contains(t, removed.Name(), "top")
	require.Equal(t, 2, chain.N())
	require.Equal(t, handlesBefore+1, LiveHandles()["sampler"], "the removed sampler is a handle of its own again")
	require.Equal(t, "", view.Name(), "views are invalidated by Remove")
	require.NoError(t, removed.Close())

	// the chain tracks whether it can still pick a token
	c, _, _ := promptContext(t, "Once upon a time")
	_, err = chain.Sample(c, -1)
	require.NoError(t, err, "temp + dist can sample")
	dist, err := chain.Remove(1)
	require.NoError(t, err)
	_, err = chain.Sample(c, -1)
	require.ErrorIs(t, err, ErrNoSelectSampler, "no selector left")
	require.NoError(t, chain.Add(dist), "put it back")
	_, err = chain.Sample(c, -1)
	require.NoError(t, err)

	_, err = chain.Remove(5)
	require.ErrorIs(t, err, ErrInvalidArgument)
}

func TestApplyOnCandidates(t *testing.T) {
	LeakCheck(t)
	greedy, err := NewGreedySampler()
	require.NoError(t, err)
	t.Cleanup(func() { _ = greedy.Close() })
	out, sel, err := greedy.Apply([]Candidate{{1, 0.1, 0}, {2, 3, 0}, {3, 2, 0}})
	require.NoError(t, err)
	require.Len(t, out, 3)
	require.Equal(t, 1, sel)
	require.Equal(t, Token(2), out[sel].Token)

	topK, err := NewTopKSampler(2)
	require.NoError(t, err)
	t.Cleanup(func() { _ = topK.Close() })
	out, sel, err = topK.Apply([]Candidate{{1, 0.1, 0}, {2, 3, 0}, {3, 2, 0}, {4, 2.5, 0}})
	require.NoError(t, err)
	require.Equal(t, []Candidate{{2, 3, 0}, {4, 2.5, 0}}, out, "filtered and sorted")
	require.Equal(t, -1, sel, "a filter selects nothing")

	_, _, err = greedy.Apply(nil)
	require.ErrorIs(t, err, ErrInvalidArgument)
}

func TestApplyWithAGrammarMasksTokens(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	v, err := m.Vocab()
	require.NoError(t, err)
	g, err := NewGrammarSampler(v, `root ::= " b"`, "root")
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Close() })
	a, _ := v.Tokenize("a", false, false)
	b, _ := v.Tokenize("b", false, false)

	out, _, err := g.Apply([]Candidate{{a[0], 5, 0}, {b[0], 1, 0}})
	require.NoError(t, err)
	require.True(t, math.IsInf(float64(out[0].Logit), -1), "a is masked out")
	require.Equal(t, float32(1), out[1].Logit, "b is allowed")

	_, _, err = g.Apply([]Candidate{{Token(v.NTokens()), 1, 0}})
	require.ErrorIs(t, err, ErrInvalidToken, "an id outside the vocabulary would be read out of bounds")
	_, _, err = g.Apply([]Candidate{{-1, 1, 0}})
	require.ErrorIs(t, err, ErrInvalidToken)
}

func TestGrammarYesNoWithSmol(t *testing.T) {
	LeakCheck(t)
	m := loadSmol(t)
	v, err := m.Vocab()
	require.NoError(t, err)
	prompt, err := ChatApplyTemplate("chatml", []ChatMessage{{Role: "user", Content: "Is Paris the capital of France? Answer yes or no."}}, true)
	require.NoError(t, err)

	chain := grammarChain(t, v, `root ::= "yes" | "no"`, greedyStep)
	text, ended := generateWith(t, m, prompt, true, chain, 8)
	require.True(t, ended, "the answer ends with an end-of-turn token")
	require.Equal(t, "yes", text, "a one-word constrained answer")
}

func TestGrammarJSONWithSmol(t *testing.T) {
	LeakCheck(t)
	m := loadSmol(t)
	v, err := m.Vocab()
	require.NoError(t, err)
	prompt, err := ChatApplyTemplate("chatml", []ChatMessage{{Role: "user", Content: `Reply with JSON of the form {"city": "..."} giving the capital of France.`}}, true)
	require.NoError(t, err)

	grammar := `root   ::= "{" ws "\"city\"" ws ":" ws string ws "}"
string ::= "\"" [a-zA-Z ]* "\""
ws     ::= [ \t\n]*`
	chain := grammarChain(t, v, grammar, greedyStep)
	text, _ := generateWith(t, m, prompt, true, chain, 40)
	t.Logf("output: %q", text)

	var got struct{ City string }
	require.NoError(t, json.Unmarshal([]byte(text), &got), "the output always parses as JSON")
	require.NotEmpty(t, got.City)
}
