package llama

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestLlamaLoad(t *testing.T) {
	ctx, err := Load("models/Tiny-LLM.Q4_K_M.gguf", 1)
	require.NoError(t, err)
	ctx.Close()
}
