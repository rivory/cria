// Package shim holds the few C++ wrappers cria needs around llama.cpp.
//
// llama.cpp throws C++ exceptions from some sampler entry points (a grammar rejecting a token, an
// invalid trigger regex). An exception that reaches Go calls std::terminate and kills the process,
// so those calls go through catch-all wrappers (shim.cpp). It is a separate package so that the
// root package stays C-only: a package directory is on the C++ include path, and the repository
// root contains a file named VERSION that a case-insensitive filesystem (macOS) would pick up for
// the standard header <version>.
package shim

// #cgo CXXFLAGS: -std=c++17
// #cgo CPPFLAGS: -I${SRCDIR}/../llamacpp/upstream/include -I${SRCDIR}/../llamacpp/upstream/ggml/include
import "C"
