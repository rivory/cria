package cria

import (
	"fmt"
	"os"
	"testing"
)

const testModel = "models/stories260K-f32.gguf"

// TestMain fails the whole run if any test left a native handle open.
func TestMain(m *testing.M) {
	code := m.Run()
	if code == 0 {
		for kind, n := range LiveHandles() {
			if n != 0 {
				fmt.Fprintf(os.Stderr, "cria: leaked native handles after tests: %v\n", LiveHandles())
				code = 1
				break
			}
			_ = kind
		}
	}
	os.Exit(code)
}

func loadTestModel(t *testing.T) *Model {
	t.Helper()
	m, err := LoadModel(testModel, DefaultModelParams())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })
	return m
}
