package main

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

const headerV1 = `
#define LLAMA_API __attribute__((visibility("default")))
typedef int32_t llama_token;
typedef bool (*llama_progress_callback)(float progress, void * user_data);
struct llama_model;

enum llama_split_mode {
    LLAMA_SPLIT_MODE_NONE  = 0, // single GPU
    LLAMA_SPLIT_MODE_LAYER = 1,
};

struct llama_model_params {
    int32_t n_gpu_layers; // layers
    bool    use_mmap;
};

LLAMA_API struct llama_model_params llama_model_default_params(void);
LLAMA_API struct llama_model * llama_model_load_from_file(
        const char * path_model,   // the path
        struct llama_model_params params);
LLAMA_API void llama_model_free(struct llama_model * model);
LLAMA_API int  llama_model_n_layer (const struct llama_model * model);
LLAMA_API int32_t llama_old_thing(void);
LLAMA_API void llama_unbound_a(void);
DEPRECATED(LLAMA_API int32_t llama_decode(struct llama_context * ctx, struct llama_batch batch),
        "use llama_process instead");
`

const headerV2 = `
#define LLAMA_API __attribute__((visibility("default")))
typedef int32_t llama_token;
struct llama_model;

enum llama_split_mode {
    LLAMA_SPLIT_MODE_NONE   = 0,
    LLAMA_SPLIT_MODE_LAYER  = 1,
    LLAMA_SPLIT_MODE_TENSOR = 3,
};

struct llama_model_params {
    int32_t n_gpu_layers;
    int32_t load_mode;
};

LLAMA_API struct llama_model_params llama_model_default_params(void);
LLAMA_API struct llama_model * llama_model_load_from_file(
        const char * path_model,
        struct llama_model_params params);
DEPRECATED(LLAMA_API void llama_model_free(struct llama_model * model), "use llama_model_release");
LLAMA_API int32_t llama_model_n_layer(const struct llama_model * model);
LLAMA_API void llama_unbound_a(void);
LLAMA_API void llama_unbound_b(void);
LLAMA_API void llama_brand_new(void);
`

var goSrc = map[string]string{
	"model.go": `package cria
func f() {
	C.llama_model_load_from_file(nil, C.llama_model_default_params())
	C.llama_model_free(nil)
	C.llama_model_n_layer(nil)
	C.llama_old_thing()
	var t C.llama_token
	_ = C.LLAMA_SPLIT_MODE_NONE
	_ = C.LLAMA_SPLIT_MODE_LAYER
}`,
}

func TestParseFuncs(t *testing.T) {
	fs := ParseFuncs(headerV1)
	require.Len(t, fs, 7)
	require.Equal(t, "struct llama_model * llama_model_load_from_file(const char * path_model, struct llama_model_params params)", fs["llama_model_load_from_file"].Sig)
	require.True(t, fs["llama_decode"].Deprecated)
	require.False(t, fs["llama_model_free"].Deprecated)
	require.NotContains(t, fs, "LLAMA_API", "the #define must not count")
}

func TestSignatureNormalization(t *testing.T) {
	a := ParseFuncs("LLAMA_API int32_t f (const struct m * x);")["f"]
	b := ParseFuncs("LLAMA_API int32_t f(const struct m * x);")["f"]
	require.Equal(t, a.Sig, b.Sig, "spacing around the parenthesis is not a change")
}

func TestParseStructsAndEnums(t *testing.T) {
	st := ParseStructs(headerV1, "llama_model_params")["llama_model_params"]
	require.Equal(t, []string{"int32_t n_gpu_layers", "bool use_mmap"}, st.Fields)
	en := ParseEnums(headerV1)
	require.Equal(t, []string{"LLAMA_SPLIT_MODE_NONE", "LLAMA_SPLIT_MODE_LAYER"}, en["llama_split_mode"])
}

func TestTypeNames(t *testing.T) {
	tn := TypeNames(headerV1)
	require.True(t, tn["llama_token"])
	require.True(t, tn["llama_model"])
	require.True(t, tn["llama_model_params"])
	require.True(t, tn["llama_split_mode"])
	require.True(t, tn["llama_progress_callback"], "function-pointer typedefs are types")
}

func TestCheckWithoutBaseline(t *testing.T) {
	r := Check(headerV1, "", goSrc, nil)
	require.False(t, r.HaveBaseline)
	require.False(t, r.HasErrors())
	require.Equal(t, 5, r.Bound) // default_params, load, free, n_layer, old_thing
	require.Equal(t, 6, r.Total) // the deprecated one is not counted
	require.Equal(t, []string{"llama_unbound_a"}, r.Unbound)
	require.Empty(t, r.Missing, "type names such as llama_token are not mistaken for missing functions")
}

func TestCheckMissingFunction(t *testing.T) {
	r := Check(headerV2, "", goSrc, nil)
	require.Contains(t, r.Missing, "llama_old_thing", "bound function removed upstream")
	require.True(t, r.HasErrors())
	require.Equal(t, []string{"llama_model_free"}, r.DeprecatedBound)
}

func TestCheckDiff(t *testing.T) {
	r := Check(headerV2, headerV1, goSrc, nil)
	require.True(t, r.HaveBaseline)
	require.True(t, r.HasErrors())

	require.Len(t, r.ChangedSigs, 1)
	require.Contains(t, r.ChangedSigs[0], "llama_model_n_layer")
	require.Contains(t, r.ChangedSigs[0], "int llama_model_n_layer")
	require.Contains(t, r.ChangedSigs[0], "int32_t llama_model_n_layer")

	require.Equal(t, []string{"llama_model_params: field removed or changed: bool use_mmap"}, r.StructErrors)
	require.Equal(t, []string{"llama_model_params: int32_t load_mode"}, r.NewFields)

	require.Equal(t, []string{"enum llama_split_mode: new value LLAMA_SPLIT_MODE_TENSOR"}, r.NewEnumVals)
	require.Empty(t, r.EnumErrors)
	require.Equal(t, []string{"llama_brand_new", "llama_unbound_b"}, r.NewFuncs)
}

func TestCheckRemovedEnumValueUsedByGo(t *testing.T) {
	newer := strings.Replace(headerV2, "LLAMA_SPLIT_MODE_LAYER  = 1,", "", 1)
	r := Check(newer, headerV1, goSrc, nil)
	require.Contains(t, r.EnumErrors, "enum llama_split_mode: value LLAMA_SPLIT_MODE_LAYER was removed")
}

func TestRender(t *testing.T) {
	out := Check(headerV2, headerV1, goSrc, nil).Render(false)
	require.Contains(t, out, "ERROR: signature of a bound function changed (1)")
	require.Contains(t, out, "WARNING: bound function is now deprecated (1)")
	require.Contains(t, out, "INFO: new public functions upstream (not bound) (2)")
	require.Contains(t, out, "Needs attention")

	clean := Check(headerV1, headerV1, goSrc, nil).Render(true)
	require.Contains(t, clean, "No broken or changed binding found.")
	require.Contains(t, clean, "llama_unbound_a")
}

func TestParseUnboundList(t *testing.T) {
	got, err := ParseUnboundList("# comment\n\nllama_a  # planned: M9\nllama_b # experimental\n")
	require.NoError(t, err)
	require.Equal(t, map[string]string{"llama_a": "planned: M9", "llama_b": "experimental"}, got)

	for _, bad := range []string{"llama_a\n", "llama_a  #\n", "two words  # x\n", "llama_a # x\nllama_a # y\n"} {
		_, err := ParseUnboundList(bad)
		require.Error(t, err, bad)
	}
}

func TestCheckUnboundList(t *testing.T) {
	// headerV1: llama_unbound_a is public and unbound; Go binds the others.
	ok := Check(headerV1, "", goSrc, map[string]string{"llama_unbound_a": "planned: M9"})
	require.True(t, ok.HaveList)
	require.False(t, ok.HasErrors())
	require.Equal(t, map[string]int{"planned: M9": 1}, ok.Intentional)
	require.Contains(t, ok.Render(false), "intentionally not bound")

	forgotten := Check(headerV1, "", goSrc, map[string]string{})
	require.Equal(t, []string{"llama_unbound_a"}, forgotten.UnlistedUnbound)
	require.True(t, forgotten.HasErrors())
	require.Contains(t, forgotten.Render(false), "neither bound nor listed")

	stale := Check(headerV1, "", goSrc, map[string]string{
		"llama_unbound_a":  "planned: M9",
		"llama_model_free": "planned: M9", // bound by Go
		"llama_decode":     "planned: M9", // deprecated
		"llama_vanished":   "planned: M9", // not in the header
	})
	require.True(t, stale.HasErrors())
	require.Len(t, stale.StaleListed, 3)
	out := stale.Render(false)
	require.Contains(t, out, "llama_model_free (now bound")
	require.Contains(t, out, "llama_decode (now deprecated)")
	require.Contains(t, out, "llama_vanished (no longer in llama.h)")

	none := Check(headerV1, "", goSrc, nil)
	require.False(t, none.HaveList, "without a list, forgotten functions are not errors")
	require.Empty(t, none.UnlistedUnbound)
}

func TestPreambleAndCFilesCountAsBound(t *testing.T) {
	block := "package x\n\n/*\n#include \"llama.h\"\nstatic bool helper(void *b) { return llama_helper_only(b); }\n// not a call: llama_prose_mention\n*/\nimport \"C\"\n"
	lines := "package x\n\n// #include \"llama.h\"\n// static int h(void) { return llama_line_helper(); }\nimport \"C\"\n"
	require.Contains(t, Preamble(block), "llama_helper_only")
	require.Contains(t, Preamble(lines), "llama_line_helper")
	require.Empty(t, Preamble("package x\n\nfunc f() {}\n"))

	used := UsedFromGo(map[string]string{
		"a.go":     block,
		"b.go":     lines + "func f() { C.llama_direct() }\n",
		"tramp.c":  "bool t(void *d) { return llama_from_c(d); }\n",
		"shim.cpp": "int s(void *d) { try { return llama_from_cpp(d); } catch (...) { return 1; } }\n",
		"doc.go":   "package x\n\n// llama_only_in_a_doc_comment(\nfunc g() {}\n",
	})
	for _, name := range []string{"llama_helper_only", "llama_line_helper", "llama_direct", "llama_from_c", "llama_from_cpp"} {
		require.True(t, used[name], name)
	}
	require.False(t, used["llama_prose_mention"], "a mention without a call is not a use")
	require.False(t, used["llama_only_in_a_doc_comment"], "doc comments outside the preamble are not uses")
}
