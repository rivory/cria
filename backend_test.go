package cria

import (
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestVersionAndSystemInfo(t *testing.T) {
	require.NotEmpty(t, Version())
	require.NotEmpty(t, SystemInfo())
	require.Positive(t, MaxDevices())
	require.Positive(t, TimeUS())
}

func TestCapabilities(t *testing.T) {
	require.True(t, SupportsMmap())
	// cria is built CPU-only for now: no GPU offload, no RPC backend.
	require.False(t, SupportsGPUOffload())
	require.False(t, SupportsRPC())
	_ = SupportsMlock() // platform dependent
}

func TestBackendInitFree(t *testing.T) {
	BackendInit()
	BackendFree()
}

func TestSetLoggerCapturesModelLoad(t *testing.T) {
	var mu sync.Mutex
	var lines []string
	levels := map[LogLevel]bool{}
	SetLogger(func(level LogLevel, text string) {
		mu.Lock()
		defer mu.Unlock()
		levels[level] = true
		lines = append(lines, text)
	})
	t.Cleanup(func() { SetLogger(nil) })

	m, err := LoadModel(testModel, DefaultModelParams())
	require.NoError(t, err)
	require.NoError(t, m.Close())

	mu.Lock()
	defer mu.Unlock()
	require.NotEmpty(t, lines, "expected llama.cpp to log while loading a model")
	require.Contains(t, strings.Join(lines, ""), "llama")
	for l := range levels {
		require.Contains(t, []LogLevel{LogDebug, LogInfo, LogWarn, LogError, LogCont, LogNone}, l)
	}
}

func TestSetLoggerNilRestoresDefault(t *testing.T) {
	SetLogger(func(LogLevel, string) {})
	SetLogger(nil)
	m, err := LoadModel(testModel, DefaultModelParams()) // logs to stderr again, must not crash
	require.NoError(t, err)
	require.NoError(t, m.Close())
}

func TestLogLevelString(t *testing.T) {
	require.Equal(t, "warn", LogWarn.String())
	require.Equal(t, "cont", LogCont.String())
	require.Equal(t, "unknown", LogLevel(99).String())
}
