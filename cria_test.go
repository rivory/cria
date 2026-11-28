package cria

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestLlamaLoad(t *testing.T) {
	ctx, err := Load("models/stories260K-f32.gguf", 1)
	require.NoError(t, err)
	ctx.Close()
}
