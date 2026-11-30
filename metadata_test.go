package cria

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestModelMetadataKeysAndValues(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)

	require.Positive(t, m.MetaCount())
	arch, ok := m.Meta("general.architecture")
	require.True(t, ok)
	require.Equal(t, "llama", arch)

	for i := 0; i < m.MetaCount(); i++ {
		key, ok := m.MetaKeyAt(i)
		require.True(t, ok)
		val, ok := m.MetaValueAt(i)
		require.True(t, ok)
		byKey, ok := m.Meta(key)
		require.True(t, ok, key)
		require.Equal(t, val, byKey, "value by index and by key agree for %s", key)
	}

	_, ok = m.Meta("no.such.key")
	require.False(t, ok)
	_, ok = m.MetaKeyAt(-1)
	require.False(t, ok)
	_, ok = m.MetaKeyAt(m.MetaCount())
	require.False(t, ok)
	_, ok = m.MetaValueAt(m.MetaCount())
	require.False(t, ok)
}

func TestMetaLongValueGrowsBuffer(t *testing.T) {
	LeakCheck(t)
	m := loadSmol(t)
	// SmolLM2's chat template is longer than the first 256-byte buffer.
	tmpl, ok := m.Meta("tokenizer.chat_template")
	require.True(t, ok)
	require.Greater(t, len(tmpl), 256)
	require.Contains(t, tmpl, "<|im_start|>")
}

func TestModelMetadataArrays(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	require.Equal(t, -1, m.MetaArrayLen("tokenizer.tts_dicts"))
	_, ok := m.MetaArrayAt("tokenizer.tts_dicts", 0)
	require.False(t, ok)
}

func TestModelProperties(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)

	require.NotZero(t, m.FType()&FTypeGuessed, "the file type of this test model is guessed")
	require.Contains(t, m.FType().String(), "F32")
	require.Equal(t, RopeTypeNorm, m.RopeType())
	require.InDelta(t, 1.0, m.RopeFreqScaleTrain(), 1e-6)
	require.Zero(t, m.NSWA(), "no sliding window")
	require.Equal(t, m.NEmbd(), m.NEmbdInp())
	require.Equal(t, m.NEmbd(), m.NEmbdOut())
	require.False(t, m.IsHybrid())
	require.False(t, m.IsDiffusion())
	require.Equal(t, TokenNull, m.DecoderStartToken(), "not an encoder-decoder model")

	_, ok := m.ClsLabel(0)
	require.False(t, ok, "not a classifier")
	_, ok = m.ClsLabel(-1)
	require.False(t, ok)

	_, ok = m.ChatTemplate("")
	require.False(t, ok, "the tiny test model has no chat template")
	_, ok = m.ChatTemplate("tool_use")
	require.False(t, ok)
}

func TestContextAndVocabGetters(t *testing.T) {
	LeakCheck(t)
	m := loadTestModel(t)
	c := newTestContext(t, m, singleThreadParams())

	require.Equal(t, c.NCtx(), c.NCtxSeq(), "one sequence gets the whole context")
	require.Zero(t, c.NRsSeq())
	require.Equal(t, PoolingNone, c.PoolingType())
	require.True(t, c.CausalAttn())

	v, err := m.Vocab()
	require.NoError(t, err)
	require.Empty(t, v.SuppressTokens())
}

func TestLimits(t *testing.T) {
	require.Positive(t, MaxParallelSequences())
	require.Positive(t, MaxTensorBuftOverrides())
}

func TestEnumNamesNeverAbort(t *testing.T) {
	// llama.cpp aborts the process on unknown load modes and flash-attention types, and Go calls
	// String implicitly (fmt, logs), so unknown values must not reach it.
	for mode, name := range map[LoadMode]string{
		LoadModeAuto: "auto", LoadModeNone: "none", LoadModeMmap: "mmap",
		LoadModeMlock: "mlock", LoadModeMmapMlock: "mmap+mlock", LoadModeDirectIO: "dio",
	} {
		require.Equal(t, name, mode.String())
		parsed, err := ParseLoadMode(name)
		require.NoError(t, err)
		require.Equal(t, mode, parsed)
	}
	require.Equal(t, "LoadMode(99)", LoadMode(99).String())
	for _, bad := range []string{"", "bogus", "MMAP", "mmap "} {
		_, err := ParseLoadMode(bad)
		require.ErrorIs(t, err, ErrInvalidArgument, bad)
	}

	require.Equal(t, "auto", FlashAttnAuto.String())
	require.Equal(t, "disabled", FlashAttnDisabled.String())
	require.Equal(t, "enabled", FlashAttnEnabled.String())
	require.Equal(t, "FlashAttnType(99)", FlashAttnType(99).String())

	require.Equal(t, "all F32", FTypeAllF32.String())
	require.Equal(t, "Q4_K - Medium", FTypeMostlyQ4KM.String())
	require.Equal(t, "unknown, may not work", FType(99).String())

	require.Equal(t, "general.sampling.top_k", MetaKeyName(MetaKeySamplingTopK))
	require.Equal(t, "", MetaKeyName(MetaKey(99)))
}

func TestSmolModelProperties(t *testing.T) {
	LeakCheck(t)
	m := loadSmol(t)

	require.Equal(t, FTypeMostlyQ4KM, m.FType())
	require.Equal(t, "Q4_K - Medium", m.FType().String())
	arch, ok := m.Meta("general.architecture")
	require.True(t, ok)
	require.Equal(t, "llama", arch)

	tmpl, ok := m.ChatTemplate("")
	require.True(t, ok)
	require.Contains(t, tmpl, "<|im_start|>")
	fromMeta, ok := m.Meta("tokenizer.chat_template")
	require.True(t, ok)
	require.Equal(t, fromMeta, tmpl)
}
