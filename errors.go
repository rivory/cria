package cria

import "errors"

var (
	// ErrClosed is returned when an object is used after Close.
	ErrClosed = errors.New("cria: object is closed")
	// ErrModelLoad is returned when llama.cpp fails to load a model.
	ErrModelLoad = errors.New("cria: failed to load model")
	// ErrContextInit is returned when llama.cpp fails to create a context.
	ErrContextInit = errors.New("cria: failed to create context")
	// ErrInUse is returned by Model.Close while contexts created from it are still open.
	ErrInUse = errors.New("cria: model still has open contexts")
)
