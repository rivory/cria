package main

import (
	"fmt"
	"sort"
	"strings"
)

// structsOfInterest are the C structs cria mirrors with Go structs: a new field upstream may need
// exposing, a removed or changed one breaks the mapping.
var structsOfInterest = []string{
	"llama_model_params",
	"llama_context_params",
	"llama_sampler_chain_params",
	"llama_logit_bias",
}

// Report is the result of comparing llama.h with what cria binds.
type Report struct {
	Total, Bound int

	// Errors: the binding is broken or must be reviewed.
	Missing      []string // used from Go but not declared (removed or renamed upstream)
	ChangedSigs  []string // bound function whose signature changed since -old
	StructErrors []string // mirrored struct field removed or changed
	EnumErrors   []string // enum value used from Go removed
	// Warnings.
	DeprecatedBound []string // bound function now marked DEPRECATED
	// Info.
	NewFuncs     []string // public functions added since -old (not deprecated)
	NewFields    []string // fields added to mirrored structs since -old
	NewEnumVals  []string // values added to enums cria uses since -old
	Unbound      []string // public, non-deprecated functions cria does not bind
	HaveBaseline bool
}

// HasErrors reports whether the binding needs attention.
func (r Report) HasErrors() bool {
	return len(r.Missing)+len(r.ChangedSigs)+len(r.StructErrors)+len(r.EnumErrors) > 0
}

// Check compares header newSrc against the Go sources, and against oldSrc when it is not empty.
func Check(newSrc, oldSrc string, goSources map[string]string) Report {
	funcs := ParseFuncs(newSrc)
	types := TypeNames(newSrc)
	used := UsedFromGo(goSources)
	var r Report

	for _, f := range funcs {
		if !f.Deprecated {
			r.Total++
		}
	}
	for _, name := range sortedKeys(used) {
		f, isFunc := funcs[name]
		switch {
		case isFunc:
			r.Bound++
			if f.Deprecated {
				r.DeprecatedBound = append(r.DeprecatedBound, name)
			}
		case !types[name]:
			r.Missing = append(r.Missing, name)
		}
	}
	for _, name := range sortedKeys(funcs) {
		if !used[name] && !funcs[name].Deprecated {
			r.Unbound = append(r.Unbound, name)
		}
	}

	consts := UsedConstants(goSources)
	newEnums := ParseEnums(newSrc)
	newStructs := ParseStructs(newSrc, structsOfInterest...)

	if oldSrc == "" {
		return r
	}
	r.HaveBaseline = true
	oldFuncs := ParseFuncs(oldSrc)
	for _, name := range sortedKeys(funcs) {
		old, existed := oldFuncs[name]
		switch {
		case !existed && !funcs[name].Deprecated:
			r.NewFuncs = append(r.NewFuncs, name)
		case existed && used[name] && old.Sig != funcs[name].Sig:
			r.ChangedSigs = append(r.ChangedSigs, fmt.Sprintf("%s\n    was: %s\n    now: %s", name, old.Sig, funcs[name].Sig))
		}
	}

	oldStructs := ParseStructs(oldSrc, structsOfInterest...)
	for _, name := range structsOfInterest {
		o, n := oldStructs[name], newStructs[name]
		oldSet, newSet := toSet(o.Fields), toSet(n.Fields)
		for _, f := range o.Fields {
			if !newSet[f] {
				r.StructErrors = append(r.StructErrors, fmt.Sprintf("%s: field removed or changed: %s", name, f))
			}
		}
		for _, f := range n.Fields {
			if !oldSet[f] {
				r.NewFields = append(r.NewFields, fmt.Sprintf("%s: %s", name, f))
			}
		}
	}

	oldEnums := ParseEnums(oldSrc)
	for _, name := range sortedKeys(newEnums) {
		if !enumUsed(newEnums[name], oldEnums[name], consts) {
			continue
		}
		oldSet, newSet := toSet(oldEnums[name]), toSet(newEnums[name])
		for _, v := range oldEnums[name] {
			if !newSet[v] && consts[v] {
				r.EnumErrors = append(r.EnumErrors, fmt.Sprintf("enum %s: value %s was removed", name, v))
			}
		}
		for _, v := range newEnums[name] {
			if !oldSet[v] {
				r.NewEnumVals = append(r.NewEnumVals, fmt.Sprintf("enum %s: new value %s", name, v))
			}
		}
	}
	// enums that lost a constant cria uses entirely
	for _, name := range sortedKeys(oldEnums) {
		if _, still := newEnums[name]; still {
			continue
		}
		for _, v := range oldEnums[name] {
			if consts[v] {
				r.EnumErrors = append(r.EnumErrors, fmt.Sprintf("enum %s was removed (cria uses %s)", name, v))
				break
			}
		}
	}
	return r
}

func enumUsed(newVals, oldVals []string, consts map[string]bool) bool {
	for _, v := range append(append([]string{}, newVals...), oldVals...) {
		if consts[v] {
			return true
		}
	}
	return false
}

func toSet(xs []string) map[string]bool {
	m := make(map[string]bool, len(xs))
	for _, x := range xs {
		m[x] = true
	}
	return m
}

func section(sb *strings.Builder, title string, items []string) {
	if len(items) == 0 {
		return
	}
	fmt.Fprintf(sb, "\n### %s (%d)\n\n", title, len(items))
	for _, it := range items {
		fmt.Fprintf(sb, "- `%s`\n", strings.ReplaceAll(it, "\n", "\n  "))
	}
}

// Render formats the report as Markdown (readable in a terminal and in a PR description).
func (r Report) Render(listUnbound bool) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "## llama.h API check\n\ncria binds **%d** of **%d** public (non-deprecated) functions.", r.Bound, r.Total)
	if !r.HaveBaseline {
		sb.WriteString(" No baseline header was given, so changes since the previous version are not checked.")
	}
	sb.WriteString("\n")
	if r.HasErrors() {
		sb.WriteString("\n**Needs attention:** the binding is broken or must be reviewed.\n")
	} else {
		sb.WriteString("\nNo broken or changed binding found.\n")
	}
	section(&sb, "ERROR: used from Go but missing in llama.h", r.Missing)
	section(&sb, "ERROR: signature of a bound function changed", r.ChangedSigs)
	section(&sb, "ERROR: mirrored struct changed", r.StructErrors)
	section(&sb, "ERROR: enum value used by Go removed", r.EnumErrors)
	section(&sb, "WARNING: bound function is now deprecated", r.DeprecatedBound)
	section(&sb, "INFO: new fields in mirrored structs (not exposed in Go yet)", r.NewFields)
	section(&sb, "INFO: new values in enums cria uses", r.NewEnumVals)
	section(&sb, "INFO: new public functions upstream (not bound)", r.NewFuncs)
	if listUnbound {
		section(&sb, "Public functions not bound", r.Unbound)
	} else if len(r.Unbound) > 0 {
		fmt.Fprintf(&sb, "\n%d public functions are not bound (by prefix: %s). Use -unbound to list them.\n",
			len(r.Unbound), groupCounts(r.Unbound))
	}
	return sb.String()
}

func groupCounts(names []string) string {
	counts := map[string]int{}
	for _, n := range names {
		parts := strings.SplitN(n, "_", 3)
		key := parts[0]
		if len(parts) > 1 {
			key += "_" + parts[1]
		}
		counts[key]++
	}
	keys := sortedKeys(counts)
	sort.SliceStable(keys, func(i, j int) bool { return counts[keys[i]] > counts[keys[j]] })
	var out []string
	for _, k := range keys {
		out = append(out, fmt.Sprintf("%s_* %d", k, counts[k]))
	}
	return strings.Join(out, ", ")
}
