package cria

// #include "llama.h"
import "C"

import (
	"errors"
	"math"
	"unsafe"
)

// Token is a vocabulary token id (llama_token).
type Token int32

// TokenNull is the "no token" value (LLAMA_TOKEN_NULL), returned for special tokens a
// vocabulary does not define.
const TokenNull Token = C.LLAMA_TOKEN_NULL

// ErrTokenizeOverflow is returned when a tokenization result does not fit in an int32.
var ErrTokenizeOverflow = errors.New("cria: tokenization result too large")

// VocabType is the tokenizer family of a vocabulary (llama_vocab_type).
type VocabType int

const (
	VocabNone   VocabType = C.LLAMA_VOCAB_TYPE_NONE
	VocabSPM    VocabType = C.LLAMA_VOCAB_TYPE_SPM
	VocabBPE    VocabType = C.LLAMA_VOCAB_TYPE_BPE
	VocabWPM    VocabType = C.LLAMA_VOCAB_TYPE_WPM
	VocabUGM    VocabType = C.LLAMA_VOCAB_TYPE_UGM
	VocabRWKV   VocabType = C.LLAMA_VOCAB_TYPE_RWKV
	VocabPLaMo2 VocabType = C.LLAMA_VOCAB_TYPE_PLAMO2
	VocabTest   VocabType = C.LLAMA_VOCAB_TYPE_TEST
	VocabPLaMo3 VocabType = C.LLAMA_VOCAB_TYPE_PLAMO3
)

// TokenAttr is a bit set of token attributes (llama_token_attr).
type TokenAttr int

const (
	TokenAttrUndefined   TokenAttr = C.LLAMA_TOKEN_ATTR_UNDEFINED
	TokenAttrUnknown     TokenAttr = C.LLAMA_TOKEN_ATTR_UNKNOWN
	TokenAttrUnused      TokenAttr = C.LLAMA_TOKEN_ATTR_UNUSED
	TokenAttrNormal      TokenAttr = C.LLAMA_TOKEN_ATTR_NORMAL
	TokenAttrControl     TokenAttr = C.LLAMA_TOKEN_ATTR_CONTROL
	TokenAttrUserDefined TokenAttr = C.LLAMA_TOKEN_ATTR_USER_DEFINED
	TokenAttrByte        TokenAttr = C.LLAMA_TOKEN_ATTR_BYTE
	TokenAttrNormalized  TokenAttr = C.LLAMA_TOKEN_ATTR_NORMALIZED
	TokenAttrLStrip      TokenAttr = C.LLAMA_TOKEN_ATTR_LSTRIP
	TokenAttrRStrip      TokenAttr = C.LLAMA_TOKEN_ATTR_RSTRIP
	TokenAttrSingleWord  TokenAttr = C.LLAMA_TOKEN_ATTR_SINGLE_WORD
)

// Vocab is a model's vocabulary (llama_vocab). It is owned by the Model: it has no Close and is
// only valid until the Model is closed. Tokenization functions are safe for concurrent use.
type Vocab struct {
	ptr   *C.struct_llama_vocab
	model *Model
}

// Vocab returns the model's vocabulary (llama_model_get_vocab).
func (m *Model) Vocab() (*Vocab, error) {
	if err := m.check(); err != nil {
		return nil, err
	}
	return &Vocab{ptr: C.llama_model_get_vocab(m.ptr), model: m}, nil
}

// live reports whether the vocabulary can still be used: it belongs to its Model and dangles
// once the Model is closed.
func (v *Vocab) live() bool { return v != nil && v.model.live() }

// Type is the tokenizer family (llama_vocab_type).
func (v *Vocab) Type() VocabType {
	if !v.live() {
		return VocabNone
	}
	return VocabType(C.llama_vocab_type(v.ptr))
}

// NTokens is the number of tokens in the vocabulary.
func (v *Vocab) NTokens() int {
	if !v.live() {
		return 0
	}
	return int(C.llama_vocab_n_tokens(v.ptr))
}

// Text returns the raw text of a token (llama_vocab_get_text).
func (v *Vocab) Text(t Token) string {
	if !v.live() {
		return ""
	}
	return C.GoString(C.llama_vocab_get_text(v.ptr, C.llama_token(t)))
}

// Score returns the token's score (llama_vocab_get_score).
func (v *Vocab) Score(t Token) float32 {
	if !v.live() {
		return 0
	}
	return float32(C.llama_vocab_get_score(v.ptr, C.llama_token(t)))
}

// Attr returns the token's attribute bits (llama_vocab_get_attr).
func (v *Vocab) Attr(t Token) TokenAttr {
	if !v.live() {
		return TokenAttrUndefined
	}
	return TokenAttr(C.llama_vocab_get_attr(v.ptr, C.llama_token(t)))
}

// IsEOG reports whether t ends generation: end-of-sentence, end-of-turn, etc. (llama_vocab_is_eog).
func (v *Vocab) IsEOG(t Token) bool {
	if !v.live() {
		return false
	}
	return bool(C.llama_vocab_is_eog(v.ptr, C.llama_token(t)))
}

// IsControl reports whether t is a control token (llama_vocab_is_control).
func (v *Vocab) IsControl(t Token) bool {
	if !v.live() {
		return false
	}
	return bool(C.llama_vocab_is_control(v.ptr, C.llama_token(t)))
}

// Special tokens. Each returns TokenNull when the vocabulary does not define it.

func (v *Vocab) BOS() Token {
	if !v.live() {
		return TokenNull
	}
	return Token(C.llama_vocab_bos(v.ptr))
}
func (v *Vocab) EOS() Token {
	if !v.live() {
		return TokenNull
	}
	return Token(C.llama_vocab_eos(v.ptr))
}
func (v *Vocab) EOT() Token {
	if !v.live() {
		return TokenNull
	}
	return Token(C.llama_vocab_eot(v.ptr))
}
func (v *Vocab) SEP() Token {
	if !v.live() {
		return TokenNull
	}
	return Token(C.llama_vocab_sep(v.ptr))
}
func (v *Vocab) NL() Token {
	if !v.live() {
		return TokenNull
	}
	return Token(C.llama_vocab_nl(v.ptr))
}
func (v *Vocab) Pad() Token {
	if !v.live() {
		return TokenNull
	}
	return Token(C.llama_vocab_pad(v.ptr))
}
func (v *Vocab) Mask() Token {
	if !v.live() {
		return TokenNull
	}
	return Token(C.llama_vocab_mask(v.ptr))
}

// Fill-in-the-middle tokens.

func (v *Vocab) FIMPre() Token {
	if !v.live() {
		return TokenNull
	}
	return Token(C.llama_vocab_fim_pre(v.ptr))
}
func (v *Vocab) FIMSuf() Token {
	if !v.live() {
		return TokenNull
	}
	return Token(C.llama_vocab_fim_suf(v.ptr))
}
func (v *Vocab) FIMMid() Token {
	if !v.live() {
		return TokenNull
	}
	return Token(C.llama_vocab_fim_mid(v.ptr))
}
func (v *Vocab) FIMPad() Token {
	if !v.live() {
		return TokenNull
	}
	return Token(C.llama_vocab_fim_pad(v.ptr))
}
func (v *Vocab) FIMRep() Token {
	if !v.live() {
		return TokenNull
	}
	return Token(C.llama_vocab_fim_rep(v.ptr))
}
func (v *Vocab) FIMSep() Token {
	if !v.live() {
		return TokenNull
	}
	return Token(C.llama_vocab_fim_sep(v.ptr))
}

// AddBOS reports whether tokenizing with addSpecial prepends BOS (llama_vocab_get_add_bos).
func (v *Vocab) AddBOS() bool {
	if !v.live() {
		return false
	}
	return bool(C.llama_vocab_get_add_bos(v.ptr))
}

// AddEOS reports whether tokenizing with addSpecial appends EOS (llama_vocab_get_add_eos).
func (v *Vocab) AddEOS() bool {
	if !v.live() {
		return false
	}
	return bool(C.llama_vocab_get_add_eos(v.ptr))
}

// AddSEP reports whether tokenizing with addSpecial appends SEP (llama_vocab_get_add_sep).
func (v *Vocab) AddSEP() bool {
	if !v.live() {
		return false
	}
	return bool(C.llama_vocab_get_add_sep(v.ptr))
}

// Tokenize converts text to tokens (llama_tokenize). addSpecial lets the model add BOS/EOS as
// configured; parseSpecial makes special/control tokens in the text (e.g. "<s>") parse as
// tokens instead of plain text.
func (v *Vocab) Tokenize(text string, addSpecial, parseSpecial bool) ([]Token, error) {
	if !v.live() {
		return nil, ErrClosed
	}
	var p *C.char
	if len(text) > 0 {
		p = (*C.char)(unsafe.Pointer(unsafe.StringData(text)))
	}
	n := len(text)/3 + 8 // first guess; llama.cpp reports the exact size on overflow
	for {
		buf := make([]Token, n)
		r := int(C.llama_tokenize(v.ptr, p, C.int32_t(len(text)),
			(*C.llama_token)(unsafe.Pointer(&buf[0])), C.int32_t(n),
			C.bool(addSpecial), C.bool(parseSpecial)))
		switch {
		case r == math.MinInt32:
			return nil, ErrTokenizeOverflow
		case r >= 0:
			return buf[:r], nil
		default:
			n = -r // retry with the exact size
		}
	}
}

// TokenToPiece renders one token as text (llama_token_to_piece). lstrip skips up to that many
// leading spaces; special renders special tokens. A piece can be a partial UTF-8 sequence, so
// concatenate pieces before decoding them as text; AppendPiece works on bytes without allocating.
func (v *Vocab) TokenToPiece(t Token, lstrip int, special bool) string {
	return string(v.AppendPiece(nil, t, lstrip, special))
}

// AppendPiece appends the text of one token to dst and returns the extended slice, like
// strconv.AppendInt. With a reused buffer (dst[:0] with enough capacity) it does not allocate.
func (v *Vocab) AppendPiece(dst []byte, t Token, lstrip int, special bool) []byte {
	if !v.live() {
		return dst
	}
	for {
		if cap(dst)-len(dst) < 32 {
			grown := make([]byte, len(dst), len(dst)+64)
			copy(grown, dst)
			dst = grown
		}
		room := dst[len(dst):cap(dst)]
		r := int(C.llama_token_to_piece(v.ptr, C.llama_token(t),
			(*C.char)(unsafe.Pointer(&room[0])), C.int32_t(len(room)), C.int32_t(lstrip), C.bool(special)))
		if r >= 0 {
			return dst[:len(dst)+r]
		}
		need := -r
		grown := make([]byte, len(dst), len(dst)+need)
		copy(grown, dst)
		dst = grown
	}
}

// Detokenize converts tokens back to text (llama_detokenize). removeSpecial drops BOS/EOS as
// the model is configured to add them; unparseSpecial renders special tokens as text.
func (v *Vocab) Detokenize(tokens []Token, removeSpecial, unparseSpecial bool) (string, error) {
	if !v.live() {
		return "", ErrClosed
	}
	if len(tokens) == 0 {
		return "", nil
	}
	n := len(tokens)*4 + 16
	for {
		buf := make([]byte, n)
		r := int(C.llama_detokenize(v.ptr,
			(*C.llama_token)(unsafe.Pointer(&tokens[0])), C.int32_t(len(tokens)),
			(*C.char)(unsafe.Pointer(&buf[0])), C.int32_t(n),
			C.bool(removeSpecial), C.bool(unparseSpecial)))
		switch {
		case r == math.MinInt32:
			return "", ErrTokenizeOverflow
		case r >= 0:
			return string(buf[:r]), nil
		default:
			n = -r
		}
	}
}
