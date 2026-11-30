// Command apicheck compares llama.h with what the cria Go package binds.
//
//	go run ./internal/tools/apicheck                       # coverage of the vendored header
//	go run ./internal/tools/apicheck -old path/to/old.h    # also report changes since a previous header
//
// It exits with status 1 when a bound function is missing or changed, a mirrored struct or enum
// value used from Go was removed or changed, a public function is neither bound nor listed in
// unbound.txt (forgotten), or an entry of unbound.txt is stale.
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

func main() {
	header := flag.String("header", "internal/llamacpp/upstream/include/llama.h", "llama.h to check")
	old := flag.String("old", "", "previous llama.h to compare against (optional)")
	goDir := flag.String("go", ".", "directory with the Go files of the binding")
	unbound := flag.Bool("unbound", false, "list every public function that is not bound")
	listFile := flag.String("unbound-file", "internal/tools/apicheck/unbound.txt", "functions intentionally not bound (name  # category); empty disables the check for forgotten functions")
	flag.Parse()

	newSrc := mustRead(*header)
	oldSrc := ""
	if *old != "" {
		oldSrc = mustRead(*old)
	}

	// Go files, the package's C files (trampolines) and the C++ exception shims all call llama functions.
	var files []string
	for _, pattern := range []string{"*.go", "*.c", "internal/shim/*.cpp"} {
		matches, err := filepath.Glob(filepath.Join(*goDir, pattern))
		if err != nil {
			fatal(err)
		}
		files = append(files, matches...)
	}
	goSources := map[string]string{}
	for _, f := range files {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		goSources[f] = mustRead(f)
	}
	if len(goSources) == 0 {
		fatal(fmt.Errorf("no Go files found in %s", *goDir))
	}

	var listed map[string]string
	if *listFile != "" {
		var err error
		if listed, err = ParseUnboundList(mustRead(*listFile)); err != nil {
			fatal(err)
		}
	}

	r := Check(newSrc, oldSrc, goSources, listed)
	fmt.Print(r.Render(*unbound))
	if r.HasErrors() {
		os.Exit(1)
	}
}

func mustRead(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		fatal(err)
	}
	return string(b)
}

func fatal(err error) {
	fmt.Fprintln(os.Stderr, "apicheck:", err)
	os.Exit(2)
}
