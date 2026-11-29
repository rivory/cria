package cria

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func testVocab(t *testing.T) *Vocab {
	t.Helper()
	LeakCheck(t)
	m := loadTestModel(t)
	v, err := m.Vocab()
	require.NoError(t, err)
	return v
}

func TestVocabMetadata(t *testing.T) {
	v := testVocab(t)

	require.Equal(t, VocabSPM, v.Type())
	require.Equal(t, 512, v.NTokens())

	// special tokens of the stories260K test model
	require.Equal(t, Token(1), v.BOS())
	require.Equal(t, Token(2), v.EOS())
	require.Equal(t, TokenNull, v.EOT())
	require.Equal(t, TokenNull, v.Pad())
	require.Equal(t, Token(13), v.NL())

	require.True(t, v.AddBOS())
	require.False(t, v.AddEOS())
	require.True(t, v.IsEOG(v.EOS()))
	require.False(t, v.IsEOG(v.BOS()))
	require.True(t, v.IsControl(v.BOS()))
	require.NotZero(t, v.Attr(v.BOS())&TokenAttrControl)
	require.Equal(t, "<s>", v.Text(v.BOS()))
}

func TestTokenizeSpecialHandling(t *testing.T) {
	v := testVocab(t)

	withBOS, err := v.Tokenize("Once upon a time", true, false)
	require.NoError(t, err)
	require.Equal(t, []Token{1, 403, 407, 261, 378}, withBOS)

	plain, err := v.Tokenize("Once upon a time", false, false)
	require.NoError(t, err)
	require.Equal(t, []Token{403, 407, 261, 378}, plain)

	empty, err := v.Tokenize("", true, false)
	require.NoError(t, err)
	require.Equal(t, []Token{v.BOS()}, empty)
	none, err := v.Tokenize("", false, false)
	require.NoError(t, err)
	require.Empty(t, none)
}

func TestTokenizeParseSpecial(t *testing.T) {
	v := testVocab(t)

	asText, err := v.Tokenize("Hello <s> x", false, false)
	require.NoError(t, err)
	require.NotContains(t, asText, v.BOS(), "<s> is plain text without parseSpecial")

	parsed, err := v.Tokenize("Hello <s> x", false, true)
	require.NoError(t, err)
	require.Contains(t, parsed, v.BOS(), "<s> becomes the BOS token with parseSpecial")
}

func TestTokenizeDetokenizeRoundTrip(t *testing.T) {
	v := testVocab(t)
	for _, text := range []string{"Once upon a time", " hi", "héllo 世界", "Hello <s> x", "a"} {
		toks, err := v.Tokenize(text, false, false)
		require.NoError(t, err)
		got, err := v.Detokenize(toks, false, false)
		require.NoError(t, err)
		require.Equal(t, text, got)
	}

	// BOS is added by the model; detokenizing it renders nothing unless unparseSpecial is set.
	toks, err := v.Tokenize("Once", true, false)
	require.NoError(t, err)
	got, err := v.Detokenize(toks, false, true)
	require.NoError(t, err)
	require.True(t, strings.HasPrefix(got, "<s>"), got)

	empty, err := v.Detokenize(nil, false, false)
	require.NoError(t, err)
	require.Empty(t, empty)
}

func TestTokenizeLongTextRetriesBuffer(t *testing.T) {
	v := testVocab(t)
	text := strings.Repeat("世界", 3000) // byte-fallback tokens: roughly one token per byte

	toks, err := v.Tokenize(text, false, false)
	require.NoError(t, err)
	require.Greater(t, len(toks), len(text)/3+8, "text must exceed the first buffer guess to exercise the retry")

	got, err := v.Detokenize(toks, false, false)
	require.NoError(t, err)
	require.Equal(t, text, got)
}

func TestTokenToPiece(t *testing.T) {
	v := testVocab(t)

	require.Equal(t, "", v.TokenToPiece(v.BOS(), 0, false))
	require.Equal(t, "<s>", v.TokenToPiece(v.BOS(), 0, true))

	text := "Once upon a time"
	toks, err := v.Tokenize(text, false, false)
	require.NoError(t, err)
	// SPM prefixes the first word with a space; lstrip removes it from the first piece.
	require.Equal(t, " Once", v.TokenToPiece(toks[0], 0, false))
	var sb strings.Builder
	for i, tok := range toks {
		lstrip := 0
		if i == 0 {
			lstrip = 1
		}
		sb.WriteString(v.TokenToPiece(tok, lstrip, false))
	}
	require.Equal(t, text, sb.String())
}

func TestVocabOnClosedModel(t *testing.T) {
	LeakCheck(t)
	m, err := LoadModel(testModel, DefaultModelParams())
	require.NoError(t, err)
	require.NoError(t, m.Close())

	v, err := m.Vocab()
	require.ErrorIs(t, err, ErrClosed)
	require.Nil(t, v)
}
