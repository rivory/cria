//go:build darwin && metal

package cria

import (
	_ "github.com/rivory/cria/internal/llamacpp/metal" // the Metal GPU backend, only with -tags metal
)
