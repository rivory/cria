package cria

import (
	"bytes"
	"encoding/binary"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

// A minimal GGUF v3 writer, enough to generate LoRA adapter files for the tests instead of
// committing binaries. Only F32 tensors and a few value types are supported.

const (
	ggufUint32  = 4
	ggufFloat32 = 6
	ggufString  = 8
	ggufArray   = 9
	ggufAlign   = 32
)

type ggufKV struct {
	key  string
	kind uint32
	val  any // string, float32, uint32 or []uint32 (an array of uint32)
}

type ggufTensor struct {
	name string
	dims []uint64 // ggml order: dims[0] is the contiguous (input) dimension
	data []float32
}

func ggufString_(w *bytes.Buffer, s string) {
	_ = binary.Write(w, binary.LittleEndian, uint64(len(s)))
	w.WriteString(s)
}

func writeGGUF(t *testing.T, path string, kvs []ggufKV, tensors []ggufTensor) {
	t.Helper()
	var w bytes.Buffer
	w.WriteString("GGUF")
	_ = binary.Write(&w, binary.LittleEndian, uint32(3))
	_ = binary.Write(&w, binary.LittleEndian, uint64(len(tensors)))
	_ = binary.Write(&w, binary.LittleEndian, uint64(len(kvs)))
	for _, kv := range kvs {
		ggufString_(&w, kv.key)
		_ = binary.Write(&w, binary.LittleEndian, kv.kind)
		switch v := kv.val.(type) {
		case string:
			ggufString_(&w, v)
		case float32:
			_ = binary.Write(&w, binary.LittleEndian, v)
		case uint32:
			_ = binary.Write(&w, binary.LittleEndian, v)
		case []uint32:
			_ = binary.Write(&w, binary.LittleEndian, uint32(ggufUint32))
			_ = binary.Write(&w, binary.LittleEndian, uint64(len(v)))
			for _, x := range v {
				_ = binary.Write(&w, binary.LittleEndian, x)
			}
		default:
			t.Fatalf("unsupported gguf value %T", kv.val)
		}
	}
	offset := uint64(0)
	offsets := make([]uint64, len(tensors))
	for i, tn := range tensors {
		ggufString_(&w, tn.name)
		_ = binary.Write(&w, binary.LittleEndian, uint32(len(tn.dims)))
		n := uint64(1)
		for _, d := range tn.dims {
			_ = binary.Write(&w, binary.LittleEndian, d)
			n *= d
		}
		require.Equal(t, int(n), len(tn.data), "tensor %s", tn.name)
		_ = binary.Write(&w, binary.LittleEndian, uint32(0)) // GGML_TYPE_F32
		offsets[i] = offset
		_ = binary.Write(&w, binary.LittleEndian, offset)
		offset += (uint64(len(tn.data))*4 + ggufAlign - 1) / ggufAlign * ggufAlign
	}
	for w.Len()%ggufAlign != 0 {
		w.WriteByte(0)
	}
	for _, tn := range tensors {
		start := w.Len()
		for _, f := range tn.data {
			_ = binary.Write(&w, binary.LittleEndian, f)
		}
		for (w.Len()-start)%ggufAlign != 0 {
			w.WriteByte(0)
		}
	}
	require.NoError(t, os.WriteFile(path, w.Bytes(), 0o600))
}

// loraSpec describes a generated LoRA adapter for the tiny test model (architecture llama, 5
// layers, embedding size 64). It targets the attention query and output projections (64x64).
type loraSpec struct {
	arch   string  // general.architecture; "llama" matches the test model
	rank   int     // r
	alpha  float32 // adapter.lora.alpha
	scaleB float32 // magnitude of the B matrices, which sets how strongly the adapter changes the model
	layers int     // number of blocks to adapt, from 0
	extra  []ggufKV
	tweak  func(name string, dims []uint64) []uint64 // optionally corrupt a tensor's shape
	rename func(name string) string                  // optionally rename a tensor
}

func defaultLoRA() loraSpec {
	return loraSpec{arch: "llama", rank: 4, alpha: 4, scaleB: 0.5, layers: 5}
}

func writeLoRA(t *testing.T, spec loraSpec) string {
	t.Helper()
	rng := rand.New(rand.NewSource(1))
	fill := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * scale
		}
		return out
	}
	kvs := []ggufKV{
		{"general.type", ggufString, "adapter"},
		{"general.architecture", ggufString, spec.arch},
		{"adapter.type", ggufString, "lora"},
		{"adapter.lora.alpha", ggufFloat32, spec.alpha},
	}
	kvs = append(kvs, spec.extra...)
	var tensors []ggufTensor
	r := uint64(spec.rank)
	for layer := 0; layer < spec.layers; layer++ {
		for _, target := range []string{"attn_q", "attn_output"} {
			base := "blk." + itoa(layer) + "." + target + ".weight"
			aDims, bDims := []uint64{64, r}, []uint64{r, 64} // a: [in, r], b: [r, out]
			if spec.tweak != nil {
				aDims = spec.tweak(base+".lora_a", aDims)
			}
			name := base
			if spec.rename != nil {
				name = spec.rename(base)
			}
			count := func(d []uint64) int {
				n := 1
				for _, x := range d {
					n *= int(x)
				}
				return n
			}
			tensors = append(tensors,
				ggufTensor{name + ".lora_a", aDims, fill(count(aDims), 0.1)},
				ggufTensor{name + ".lora_b", bDims, fill(count(bDims), spec.scaleB)})
		}
	}
	path := filepath.Join(t.TempDir(), "adapter.gguf")
	writeGGUF(t, path, kvs, tensors)
	return path
}

func itoa(n int) string { return string(rune('0' + n)) } // layer numbers are single digits here
