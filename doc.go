// Package cria is a thin Go binding of llama.cpp: it mirrors llama.h and has no opinion on
// prompts, chat templates or context management.
//
// Native objects (Model, Context, ...) are freed with Close. Close is idempotent. A Model must
// outlive its Contexts: close every Context first. Contexts and samplers are not safe for
// concurrent use; use one goroutine per object, or add your own locking.
//
// llama.cpp itself is vendored under internal/llamacpp and compiled by cgo as part of the build.
package cria

// #cgo CPPFLAGS: -I${SRCDIR}/internal/llamacpp/upstream/include -I${SRCDIR}/internal/llamacpp/upstream/ggml/include
import "C"

import (
	_ "github.com/rivory/cria/internal/llamacpp" // compiled llama.cpp
)
