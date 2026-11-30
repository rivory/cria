package cria

import (
	"fmt"
	"sort"
	"strings"
	"sync/atomic"
)

// Live native handles by kind, so tests can detect objects that were never closed.
var (
	liveModels   atomic.Int64
	liveContexts atomic.Int64
	liveBatches  atomic.Int64
	liveSamplers atomic.Int64
	liveAdapters atomic.Int64
)

// LiveHandles returns the number of native objects created and not yet closed, by kind.
func LiveHandles() map[string]int64 {
	return map[string]int64{
		"model":   liveModels.Load(),
		"context": liveContexts.Load(),
		"batch":   liveBatches.Load(),
		"sampler": liveSamplers.Load(),
		"adapter": liveAdapters.Load(),
	}
}

// TB is the part of testing.TB that LeakCheck needs.
type TB interface {
	Helper()
	Cleanup(func())
	Errorf(format string, args ...any)
}

// LeakCheck fails the test when it finishes if objects created during the test were not closed.
// Call it at the start of the test. It is not meaningful in parallel tests, which share the
// global counters.
func LeakCheck(t TB) {
	t.Helper()
	before := LiveHandles()
	t.Cleanup(func() {
		t.Helper()
		after := LiveHandles()
		var leaks []string
		for kind, n := range after {
			if n > before[kind] {
				leaks = append(leaks, fmt.Sprintf("%d %s", n-before[kind], kind))
			}
		}
		if len(leaks) > 0 {
			sort.Strings(leaks)
			t.Errorf("cria: leaked native handles (missing Close): %s", strings.Join(leaks, ", "))
		}
	})
}
