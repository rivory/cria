package cria

// #include <stdlib.h>
// #include "llama.h"
import "C"

import (
	"errors"
	"unsafe"
)

// ErrChatTemplate is returned when llama.cpp does not support the chat template.
var ErrChatTemplate = errors.New("cria: chat template not supported")

// ChatMessage is one message of a conversation (llama_chat_message). Role is typically
// "system", "user" or "assistant".
type ChatMessage struct {
	Role    string
	Content string
}

// ChatApplyTemplate formats messages with a chat template (llama_chat_apply_template) and returns
// the prompt text. tmpl is a template string, either one of ChatBuiltinTemplates ("chatml",
// "llama3", ...) or a model's own template from Model.ChatTemplate; llama.cpp recognizes a fixed
// set of templates and does not run Jinja, so an unknown one returns ErrChatTemplate. An empty
// tmpl selects "chatml". With addAssistant the prompt ends with the tokens that start an
// assistant reply. Tokenize the result with parseSpecial set so markers like <|im_start|> become
// tokens.
//
// llama.cpp matches the template against its built-in list instead of running Jinja, so the
// output can differ from what the model's Jinja template would produce. For example SmolLM2's
// template adds a default system prompt when the first message is not a system message; this
// function does not.
func ChatApplyTemplate(tmpl string, messages []ChatMessage, addAssistant bool) (string, error) {
	var ctmpl *C.char
	if tmpl != "" {
		ctmpl = C.CString(tmpl)
		defer C.free(unsafe.Pointer(ctmpl))
	}

	// llama_chat_message holds C pointers, so the array and its strings live in C memory.
	var msgs *C.struct_llama_chat_message
	if n := len(messages); n > 0 {
		size := C.size_t(n) * C.size_t(unsafe.Sizeof(C.struct_llama_chat_message{}))
		arr := C.malloc(size)
		defer C.free(arr)
		msgs = (*C.struct_llama_chat_message)(arr)
		slice := unsafe.Slice(msgs, n)
		for i, m := range messages {
			slice[i].role = C.CString(m.Role)
			slice[i].content = C.CString(m.Content)
			defer C.free(unsafe.Pointer(slice[i].role))
			defer C.free(unsafe.Pointer(slice[i].content))
		}
	}

	total := 0
	for _, m := range messages {
		total += len(m.Role) + len(m.Content)
	}
	n := 2 * total // llama.cpp's recommended size; it reports the real size when too small
	for {
		buf := make([]byte, n+1)
		r := int(C.llama_chat_apply_template(ctmpl, msgs, C.size_t(len(messages)), C.bool(addAssistant),
			(*C.char)(unsafe.Pointer(&buf[0])), C.int32_t(n)))
		switch {
		case r < 0:
			return "", ErrChatTemplate
		case r <= n:
			return string(buf[:r]), nil
		}
		n = r
	}
}

// ChatBuiltinTemplates lists the chat templates llama.cpp knows by name
// (llama_chat_builtin_templates).
func ChatBuiltinTemplates() []string {
	n := int(C.llama_chat_builtin_templates(nil, 0))
	if n <= 0 {
		return nil
	}
	ptrs := make([]*C.char, n)
	C.llama_chat_builtin_templates((**C.char)(unsafe.Pointer(&ptrs[0])), C.size_t(n))
	out := make([]string, n)
	for i, p := range ptrs {
		out[i] = C.GoString(p)
	}
	return out
}
