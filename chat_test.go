package cria

import (
	"testing"

	"github.com/stretchr/testify/require"
)

var sysUser = []ChatMessage{{Role: "system", Content: "Be brief."}, {Role: "user", Content: "Hello"}}

func TestChatApplyTemplateBuiltins(t *testing.T) {
	chatml := "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
	for _, tmpl := range []string{"chatml", ""} { // an empty template means chatml
		got, err := ChatApplyTemplate(tmpl, sysUser, true)
		require.NoError(t, err)
		require.Equal(t, chatml, got)
	}

	noAssistant, err := ChatApplyTemplate("chatml", sysUser, false)
	require.NoError(t, err)
	require.Equal(t, "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n", noAssistant)

	llama3, err := ChatApplyTemplate("llama3", sysUser, true)
	require.NoError(t, err)
	require.Equal(t, "<|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|>"+
		"<|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|>"+
		"<|start_header_id|>assistant<|end_header_id|>\n\n", llama3)

	gemma, err := ChatApplyTemplate("gemma", sysUser, true)
	require.NoError(t, err)
	require.Equal(t, "<start_of_turn>user\nBe brief.\n\nHello<end_of_turn>\n<start_of_turn>model\n", gemma)
}

func TestChatApplyTemplateGrowsBuffer(t *testing.T) {
	// The template overhead is far larger than twice a one-character message, so the first
	// buffer is too small and the call is repeated with the size llama.cpp reports.
	got, err := ChatApplyTemplate("chatml", []ChatMessage{{Role: "user", Content: "a"}}, false)
	require.NoError(t, err)
	require.Equal(t, "<|im_start|>user\na<|im_end|>\n", got)
}

func TestChatApplyTemplateEdgeCases(t *testing.T) {
	none, err := ChatApplyTemplate("chatml", nil, true)
	require.NoError(t, err)
	require.Equal(t, "<|im_start|>assistant\n", none)

	_, err = ChatApplyTemplate("not-a-template", sysUser, true)
	require.ErrorIs(t, err, ErrChatTemplate)

	text := "héllo 世界 😀\nline two <|im_end|> tag"
	got, err := ChatApplyTemplate("chatml", []ChatMessage{{Role: "user", Content: text}}, false)
	require.NoError(t, err)
	require.Equal(t, "<|im_start|>user\n"+text+"<|im_end|>\n", got, "content passes through unchanged")
}

func TestChatBuiltinTemplates(t *testing.T) {
	names := ChatBuiltinTemplates()
	require.Greater(t, len(names), 20)
	require.Contains(t, names, "chatml")
	require.Contains(t, names, "llama3")
	require.Contains(t, names, "gemma")

	seen := map[string]bool{}
	for _, name := range names {
		require.NotEmpty(t, name)
		require.False(t, seen[name], "duplicate template %s", name)
		seen[name] = true
	}
}

func TestEveryBuiltinTemplateApplies(t *testing.T) {
	msgs := []ChatMessage{{Role: "user", Content: "Hi"}}
	for _, name := range ChatBuiltinTemplates() {
		got, err := ChatApplyTemplate(name, msgs, true)
		require.NoError(t, err, name)
		require.Contains(t, got, "Hi", name)
	}
}

func TestSmolChatTemplateEndToEnd(t *testing.T) {
	LeakCheck(t)
	m := loadSmol(t)
	tmpl, ok := m.ChatTemplate("")
	require.True(t, ok)

	prompt, err := ChatApplyTemplate(tmpl, []ChatMessage{{Role: "user", Content: "What is the capital of France?"}}, true)
	require.NoError(t, err)
	require.Equal(t, chatPrompt, prompt, "the model's own template yields the ChatML prompt")
	// llama.cpp does not run Jinja: SmolLM2's template would add a default system prompt
	// ("You are a helpful AI assistant named SmolLM ..."), this does not. If upstream starts
	// matching the Jinja behavior, this assertion documents the change.
	require.NotContains(t, prompt, "SmolLM")

	answer, _ := chat(t, m, prompt, 1, 48)
	t.Logf("answer: %q", answer)
	require.Contains(t, answer, "Paris")
}
