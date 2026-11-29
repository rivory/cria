package cria

// #include "llama.h"
//
// // Implemented in cria_log.c; forwards llama.cpp log lines to the Go callback.
// void cria_log_trampoline(enum ggml_log_level level, const char *text, void *user_data);
import "C"

import (
	"sync/atomic"
	"unsafe"
)

// LogLevel is a llama.cpp log severity (ggml_log_level).
type LogLevel int

const (
	LogNone  LogLevel = C.GGML_LOG_LEVEL_NONE
	LogDebug LogLevel = C.GGML_LOG_LEVEL_DEBUG
	LogInfo  LogLevel = C.GGML_LOG_LEVEL_INFO
	LogWarn  LogLevel = C.GGML_LOG_LEVEL_WARN
	LogError LogLevel = C.GGML_LOG_LEVEL_ERROR
	// LogCont continues the previous message: llama.cpp emits one line in several pieces.
	LogCont LogLevel = C.GGML_LOG_LEVEL_CONT
)

func (l LogLevel) String() string {
	switch l {
	case LogNone:
		return "none"
	case LogDebug:
		return "debug"
	case LogInfo:
		return "info"
	case LogWarn:
		return "warn"
	case LogError:
		return "error"
	case LogCont:
		return "cont"
	}
	return "unknown"
}

var logger atomic.Pointer[func(LogLevel, string)]

// SetLogger routes llama.cpp logging to fn (llama_log_set). Passing nil restores the default,
// which writes to stderr. Set it before loading a model; the callback may be invoked from
// llama.cpp's own threads, so fn must be safe for concurrent use. Text arrives in pieces
// (see LogCont) and usually includes the trailing newline.
func SetLogger(fn func(level LogLevel, text string)) {
	if fn == nil {
		logger.Store(nil)
		C.llama_log_set(nil, nil)
		return
	}
	logger.Store(&fn)
	C.llama_log_set(C.ggml_log_callback(C.cria_log_trampoline), nil)
}

//export criaGoLog
func criaGoLog(level C.enum_ggml_log_level, text *C.char, _ unsafe.Pointer) {
	if fn := logger.Load(); fn != nil {
		(*fn)(LogLevel(level), C.GoString(text))
	}
}
