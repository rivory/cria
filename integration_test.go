package cria

import (
	"os"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/require"
)

// Integration tests run against SmolLM2-135M-Instruct (Q4_K_M): a quantized model with a BPE
// tokenizer, unlike the tiny f32 SPM test model used by the unit tests. Download it with
//
//	scripts/fetch-test-models.sh --all
//
// They are skipped when the file is missing, unless CRIA_REQUIRE_INTEGRATION is set (CI sets it,
// so a failed download cannot hide as a skip).
const smolModel = "models/SmolLM2-135M-Instruct-Q4_K_M.gguf"

const chatPrompt = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"

func loadSmol(t *testing.T) *Model {
	t.Helper()
	if _, err := os.Stat(smolModel); err != nil {
		if os.Getenv("CRIA_REQUIRE_INTEGRATION") != "" {
			t.Fatalf("%s is required but missing: run scripts/fetch-test-models.sh --all", smolModel)
		}
		t.Skipf("%s not found: run scripts/fetch-test-models.sh --all", smolModel)
	}
	m, err := LoadModel(smolModel, DefaultModelParams())
	require.NoError(t, err)
	t.Cleanup(func() { _ = m.Close() })
	return m
}

// chat greedily answers prompt with up to maxTokens tokens, stopping at an end-of-generation token.
func chat(t *testing.T, m *Model, prompt string, threads int32, maxTokens int) (string, bool) {
	t.Helper()
	v, err := m.Vocab()
	require.NoError(t, err)
	p := DefaultContextParams()
	p.NCtx = 512
	p.NThreads = threads
	p.NThreadsBatch = threads
	c := newTestContext(t, m, p)
	b := newTestBatch(t, c)
	g := chainOf(t, func() (*Sampler, error) { return NewGreedySampler() })

	prompted, err := v.Tokenize(prompt, v.AddBOS(), true) // parseSpecial: <|im_start|> etc. are tokens
	require.NoError(t, err)
	for i, tok := range prompted {
		_, err := b.Add(0, tok, Pos(i), i == len(prompted)-1)
		require.NoError(t, err)
	}

	var out []Token
	stopped := false
	for len(out) < maxTokens {
		require.NoError(t, c.Decode(b))
		logits, err := c.Logits(-1)
		require.NoError(t, err)
		requireFinite(t, logits)

		tok, err := g.Sample(c, -1)
		require.NoError(t, err)
		if v.IsEOG(tok) {
			stopped = true
			break
		}
		out = append(out, tok)
		b.Clear()
		_, err = b.Add(0, tok, Pos(len(prompted)+len(out)-1), true)
		require.NoError(t, err)
	}
	text, err := v.Detokenize(out, false, false)
	require.NoError(t, err)
	return text, stopped
}

func TestSmolModelMetadata(t *testing.T) {
	LeakCheck(t)
	m := loadSmol(t)
	v, err := m.Vocab()
	require.NoError(t, err)

	require.Contains(t, m.Desc(), "Q4_K", "the weights are quantized")
	require.Equal(t, 30, m.NLayer())
	require.Equal(t, 576, m.NEmbd())
	require.Equal(t, 8192, m.NCtxTrain())
	require.True(t, m.HasDecoder())
	require.False(t, m.HasEncoder())

	require.Equal(t, VocabBPE, v.Type())
	require.Equal(t, 49152, v.NTokens())
	require.False(t, v.AddBOS(), "ChatML models do not add BOS")
	require.Equal(t, "<|im_start|>", v.Text(v.BOS()))
	require.Equal(t, "<|im_end|>", v.Text(v.EOS()))
	require.True(t, v.IsEOG(v.EOS()))
	require.True(t, v.IsControl(v.EOS()))
}

func TestSmolTokenizerRoundTrip(t *testing.T) {
	LeakCheck(t)
	v, err := loadSmol(t).Vocab()
	require.NoError(t, err)

	for _, text := range []string{
		"Hello, world!",
		"héllo 世界 😀",
		"  leading and   multiple   spaces\n\n",
		"func main() { fmt.Println(\"hi\") }",
	} {
		toks, err := v.Tokenize(text, false, false)
		require.NoError(t, err)
		got, err := v.Detokenize(toks, false, false)
		require.NoError(t, err)
		require.Equal(t, text, got)
	}
}

func TestSmolSpecialTokens(t *testing.T) {
	LeakCheck(t)
	v, err := loadSmol(t).Vocab()
	require.NoError(t, err)
	text := "<|im_start|>user\nHi<|im_end|>\n"

	plain, err := v.Tokenize(text, false, false)
	require.NoError(t, err)
	require.NotContains(t, plain, v.BOS(), "special tokens are plain text without parseSpecial")

	parsed, err := v.Tokenize(text, false, true)
	require.NoError(t, err)
	require.Equal(t, v.BOS(), parsed[0], "<|im_start|> is a single token with parseSpecial")
	require.Contains(t, parsed, v.EOS())
	require.Less(t, len(parsed), len(plain))

	hidden, err := v.Detokenize(parsed, false, false)
	require.NoError(t, err)
	require.Equal(t, "user\nHi\n", hidden, "special tokens are not rendered by default")
	shown, err := v.Detokenize(parsed, false, true)
	require.NoError(t, err)
	require.Equal(t, text, shown, "unparseSpecial renders them back")
}

func TestSmolChatAnswersParis(t *testing.T) {
	LeakCheck(t)
	m := loadSmol(t)

	first, _ := chat(t, m, chatPrompt, 1, 48)
	second, _ := chat(t, m, chatPrompt, 1, 48)
	t.Logf("answer: %q", first)

	require.Contains(t, first, "Paris", "the quantized model must answer the question")
	require.True(t, utf8.ValidString(first))
	require.Equal(t, first, second, "greedy decoding is deterministic on one platform")
}

func TestSmolChatStopsAtEndOfTurn(t *testing.T) {
	LeakCheck(t)
	m := loadSmol(t)
	answer, stopped := chat(t, m, "<|im_start|>user\nReply with exactly one word: yes or no. Is Paris in France?<|im_end|>\n<|im_start|>assistant\n", 1, 32)
	t.Logf("answer: %q", answer)

	require.True(t, stopped, "a short answer should end with an end-of-turn token")
	require.NotEmpty(t, strings.TrimSpace(answer))
}

func TestSmolMultiThreadedDecode(t *testing.T) {
	LeakCheck(t)
	m := loadSmol(t)
	// Reduction order may differ between thread counts, so only the content is checked.
	answer, _ := chat(t, m, chatPrompt, 4, 48)
	require.Contains(t, answer, "Paris")
}

func TestSmolSeededSamplingIsReproducible(t *testing.T) {
	LeakCheck(t)
	m := loadSmol(t)
	v, err := m.Vocab()
	require.NoError(t, err)

	sample := func(seed uint32) []Token {
		p := DefaultContextParams()
		p.NCtx = 512
		p.NThreads = 1
		p.NThreadsBatch = 1
		c := newTestContext(t, m, p)
		b := newTestBatch(t, c)
		chain := chainOf(t,
			func() (*Sampler, error) { return NewTopKSampler(40) },
			func() (*Sampler, error) { return NewTopPSampler(0.95, 1) },
			func() (*Sampler, error) { return NewTempSampler(0.8) },
			func() (*Sampler, error) { return NewDistSampler(seed) })

		prompt, err := v.Tokenize(chatPrompt, false, true)
		require.NoError(t, err)
		for i, tok := range prompt {
			_, err := b.Add(0, tok, Pos(i), i == len(prompt)-1)
			require.NoError(t, err)
		}
		var out []Token
		for len(out) < 24 {
			require.NoError(t, c.Decode(b))
			tok, err := chain.Sample(c, -1)
			require.NoError(t, err)
			if v.IsEOG(tok) {
				break
			}
			out = append(out, tok)
			b.Clear()
			_, err = b.Add(0, tok, Pos(len(prompt)+len(out)-1), true)
			require.NoError(t, err)
		}
		return out
	}
	require.Equal(t, sample(7), sample(7))
}
