package main

import (
	"fmt"
	"regexp"
	"sort"
	"strings"
)

// Func is a public function declared with LLAMA_API in llama.h.
type Func struct {
	Name       string
	Sig        string // normalized declaration: return type, name and parameters
	Deprecated bool
}

var (
	blockComment = regexp.MustCompile(`(?s)/\*.*?\*/`)
	lineComment  = regexp.MustCompile(`//[^\n]*`)
	spaces       = regexp.MustCompile(`\s+`)
	ident        = regexp.MustCompile(`[A-Za-z_][A-Za-z0-9_]*`)
)

func stripComments(src string) string {
	src = blockComment.ReplaceAllString(src, " ")
	return lineComment.ReplaceAllString(src, "")
}

func normalize(s string) string {
	s = spaces.ReplaceAllString(strings.TrimSpace(s), " ")
	for _, p := range []string{"( ", " )", " ,", " ("} {
		s = strings.ReplaceAll(s, p, strings.TrimSpace(p))
	}
	return s
}

// ParseFuncs returns the LLAMA_API functions of a header, keyed by name.
func ParseFuncs(src string) map[string]Func {
	src = stripComments(src)
	out := map[string]Func{}
	for from := 0; ; {
		i := strings.Index(src[from:], "LLAMA_API")
		if i < 0 {
			break
		}
		i += from
		from = i + len("LLAMA_API")

		// skip "#define LLAMA_API ..." lines
		lineStart := strings.LastIndex(src[:i], "\n") + 1
		if strings.HasPrefix(strings.TrimSpace(src[lineStart:i]), "#") {
			continue
		}
		deprecated := strings.HasSuffix(strings.TrimSpace(src[:i]), "DEPRECATED(")

		open := strings.Index(src[from:], "(")
		if open < 0 {
			break
		}
		open += from
		names := ident.FindAllString(src[from:open], -1)
		if len(names) == 0 {
			continue
		}
		// matching ')' of the parameter list
		depth, end := 0, -1
		for j := open; j < len(src); j++ {
			switch src[j] {
			case '(':
				depth++
			case ')':
				depth--
			}
			if depth == 0 {
				end = j
				break
			}
		}
		if end < 0 {
			continue
		}
		name := names[len(names)-1]
		out[name] = Func{Name: name, Sig: normalize(src[from : end+1]), Deprecated: deprecated}
	}
	return out
}

// Struct is a C struct with its normalized field declarations.
type Struct struct {
	Name   string
	Fields []string
}

// ParseStructs returns the named structs of a header (both `struct x {...};` and
// `typedef struct x {...} x;` forms).
func ParseStructs(src string, names ...string) map[string]Struct {
	src = stripComments(src)
	out := map[string]Struct{}
	for _, name := range names {
		re := regexp.MustCompile(`struct\s+` + regexp.QuoteMeta(name) + `\s*\{([^}]*)\}`)
		m := re.FindStringSubmatch(src)
		if m == nil {
			continue
		}
		var fields []string
		for _, f := range strings.Split(m[1], ";") {
			if f = normalize(f); f != "" {
				fields = append(fields, f)
			}
		}
		out[name] = Struct{Name: name, Fields: fields}
	}
	return out
}

// ParseEnums returns every enum of a header: enum name -> value names (declaration order).
func ParseEnums(src string) map[string][]string {
	src = stripComments(src)
	re := regexp.MustCompile(`enum\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]*)\}`)
	out := map[string][]string{}
	for _, m := range re.FindAllStringSubmatch(src, -1) {
		var vals []string
		for _, v := range strings.Split(m[2], ",") {
			if id := ident.FindString(strings.TrimSpace(v)); id != "" {
				vals = append(vals, id)
			}
		}
		out[m[1]] = vals
	}
	return out
}

// TypeNames returns the struct, enum and typedef names of the form llama_* declared in a header,
// so identifiers used from Go that are types are not mistaken for missing functions.
func TypeNames(src string) map[string]bool {
	src = stripComments(src)
	out := map[string]bool{}
	for _, re := range []*regexp.Regexp{
		regexp.MustCompile(`(?:struct|enum)\s+(llama_[A-Za-z0-9_]+)`),
		regexp.MustCompile(`typedef[^;]*?\b(llama_[A-Za-z0-9_]+)\s*;`),
		regexp.MustCompile(`typedef[^;]*\(\s*\*\s*(llama_[A-Za-z0-9_]+)\s*\)`), // function pointers
		regexp.MustCompile(`\}\s*(llama_[A-Za-z0-9_]+)\s*;`),
	} {
		for _, m := range re.FindAllStringSubmatch(src, -1) {
			out[m[1]] = true
		}
	}
	return out
}

// Preamble returns the cgo preamble of a Go file: the comment immediately before `import "C"`,
// either a /* */ block or consecutive // lines. It returns "" when the file does not import "C".
func Preamble(src string) string {
	i := strings.Index(src, `import "C"`)
	if i < 0 {
		return ""
	}
	before := strings.TrimRight(src[:i], " \t\r\n")
	if strings.HasSuffix(before, "*/") {
		if start := strings.LastIndex(before, "/*"); start >= 0 {
			return before[start:]
		}
		return ""
	}
	lines := strings.Split(before, "\n")
	var comment []string
	for j := len(lines) - 1; j >= 0 && strings.HasPrefix(strings.TrimSpace(lines[j]), "//"); j-- {
		comment = append([]string{lines[j]}, comment...)
	}
	return strings.Join(comment, "\n")
}

var (
	cgoRef   = regexp.MustCompile(`\bC\.(llama_[A-Za-z0-9_]+)`)
	cCallRef = regexp.MustCompile(`\b(llama_[A-Za-z0-9_]+)\s*\(`)
)

// UsedFromGo returns the llama_* identifiers cria uses: C.llama_* in Go code, and calls
// `llama_*(` in the cgo preamble of Go files (static helpers) and in the package's .c files
// (trampolines) and C++ shims, since a function only called from there is still bound.
func UsedFromGo(sources map[string]string) map[string]bool {
	out := map[string]bool{}
	for name, src := range sources {
		if strings.HasSuffix(name, ".c") || strings.HasSuffix(name, ".cpp") {
			for _, m := range cCallRef.FindAllStringSubmatch(src, -1) {
				out[m[1]] = true
			}
			continue
		}
		for _, m := range cgoRef.FindAllStringSubmatch(src, -1) {
			out[m[1]] = true
		}
		for _, m := range cCallRef.FindAllStringSubmatch(Preamble(src), -1) {
			out[m[1]] = true
		}
	}
	return out
}

// UsedConstants returns the LLAMA_* constants referenced as C.LLAMA_* in Go source files.
func UsedConstants(sources map[string]string) map[string]bool {
	re := regexp.MustCompile(`\bC\.(LLAMA_[A-Za-z0-9_]+)`)
	out := map[string]bool{}
	for _, src := range sources {
		for _, m := range re.FindAllStringSubmatch(src, -1) {
			out[m[1]] = true
		}
	}
	return out
}

// ParseUnboundList reads unbound.txt: one `name  # category` per line, `#` lines and blank lines
// are comments. It returns name -> category.
func ParseUnboundList(text string) (map[string]string, error) {
	out := map[string]string{}
	for i, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		name, category, ok := strings.Cut(line, "#")
		name, category = strings.TrimSpace(name), strings.TrimSpace(category)
		if !ok || category == "" || !ident.MatchString(name) || strings.ContainsAny(name, " \t") {
			return nil, fmt.Errorf("unbound list line %d: want `name  # category`, got %q", i+1, line)
		}
		if _, dup := out[name]; dup {
			return nil, fmt.Errorf("unbound list line %d: %s is listed twice", i+1, name)
		}
		out[name] = category
	}
	return out, nil
}

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}
