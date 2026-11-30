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
	ErrAborted       = errors.New("cria: aborted")
	ErrInvalidBatch  = errors.New("cria: invalid input batch")
	ErrProcessFailed = errors.New("cria: processing failed")
	ErrNoOutput      = errors.New("cria: no output for this index (was logits requested for it?)")
)

// Errors from samplers.
var (
	ErrSamplerInit    = errors.New("cria: failed to create sampler")
	ErrInvalidSampler = errors.New("cria: invalid sampler for this operation")
	// ErrSamplerRejected is returned when llama.cpp threw inside a sampler, typically a grammar
	// sampler that was given a token its grammar does not allow.
	ErrSamplerRejected = errors.New("cria: the sampler rejected the token (it does not match the grammar?); reset the sampler")
	// ErrGrammar is returned when a grammar does not parse, lacks its root rule or has an invalid
	// trigger pattern.
	ErrGrammar = errors.New("cria: invalid grammar")
	// ErrState is returned when saving or restoring a context state fails: llama.cpp refused the
	// data (another model, a different context size, truncated or corrupt bytes) or the file.
	ErrState = errors.New("cria: could not save or restore the state")
	// ErrAdapterLoad is returned when a LoRA adapter cannot be loaded: a missing or malformed file,
	// or an adapter made for another architecture or base model.
	ErrAdapterLoad = errors.New("cria: could not load the adapter")
	// ErrAdapterSet is returned when llama.cpp refuses to apply a set of adapters.
	ErrAdapterSet = errors.New("cria: could not set the adapters")
	// ErrQuantize is returned when quantizing a model file fails: a missing or unsupported input,
	// an output that cannot be written, or parameters llama.cpp refuses.
	ErrQuantize = errors.New("cria: could not quantize the model")
	// ErrSave is returned when saving a model to a file fails.
	ErrSave            = errors.New("cria: could not save the model")
	ErrNoSelectSampler = errors.New("cria: sampler cannot select a token; add greedy, dist or mirostat to the chain")
)

// Errors from the KV cache (memory) operations.
var (
	ErrNoMemory        = errors.New("cria: context has no memory")
	ErrCannotShift     = errors.New("cria: this model's memory does not support shifting positions")
	ErrInvalidArgument = errors.New("cria: invalid argument")
)
