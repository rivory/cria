package cria

import "errors"

var (
	// ErrClosed is returned when an object is used after Close.
	ErrClosed = errors.New("cria: object is closed")
	// ErrModelLoad is returned when llama.cpp fails to load a model.
	ErrModelLoad = errors.New("cria: failed to load model")
	// ErrContextInit is returned when llama.cpp fails to create a context.
	ErrContextInit = errors.New("cria: failed to create context")
	// ErrInUse is returned by Close while objects created from it are still open: contexts for a
	// Model, batches for a Context.
	ErrInUse = errors.New("cria: object still in use: close the contexts or batches created from it first")
)

// Errors from batches and llama_process (decode/encode).
var (
	ErrBatchFull     = errors.New("cria: batch is full")
	ErrInvalidToken  = errors.New("cria: invalid token")
	ErrInvalidSeq    = errors.New("cria: invalid sequence id")
	ErrInvalidIndex  = errors.New("cria: invalid batch index")
	ErrNoKVSlot      = errors.New("cria: could not find a KV slot for the batch (reduce its size or increase the context)")
	ErrAborted       = errors.New("cria: processing aborted")
	ErrInvalidBatch  = errors.New("cria: invalid input batch")
	ErrProcessFailed = errors.New("cria: processing failed")
	ErrNoOutput      = errors.New("cria: no output for this index (was logits requested for it?)")
)

// Errors from samplers.
var (
	ErrSamplerInit     = errors.New("cria: failed to create sampler")
	ErrInvalidSampler  = errors.New("cria: invalid sampler for this operation")
	ErrNoSelectSampler = errors.New("cria: sampler cannot select a token; add greedy, dist or mirostat to the chain")
)

// Errors from the KV cache (memory) operations.
var (
	ErrNoMemory        = errors.New("cria: context has no memory")
	ErrCannotShift     = errors.New("cria: this model's memory does not support shifting positions")
	ErrInvalidArgument = errors.New("cria: invalid argument")
)
