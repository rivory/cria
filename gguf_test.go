package cria

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

// A minimal GGUF v3 writer, enough to generate LoRA adapter files for the tests instead of
// committing binaries. Only F32 tensors and a few value types are supported.

const (
	ggufUint16  = 2
	ggufUint32  = 4
	ggufInt32   = 5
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
	writeGGUFRaw(t, path, nil, 0, kvs, tensors)
}

// writeGGUFRaw also writes rawKV, already encoded metadata entries (rawCount of them) copied from
// another file, before the typed kvs.
func writeGGUFRaw(t *testing.T, path string, rawKV []byte, rawCount int, kvs []ggufKV, tensors []ggufTensor) {
	t.Helper()
	var w bytes.Buffer
	w.WriteString("GGUF")
	_ = binary.Write(&w, binary.LittleEndian, uint32(3))
	_ = binary.Write(&w, binary.LittleEndian, uint64(len(tensors)))
	_ = binary.Write(&w, binary.LittleEndian, uint64(len(kvs)+rawCount))
	w.Write(rawKV)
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
		case uint16:
			_ = binary.Write(&w, binary.LittleEndian, v)
		case int32:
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

// ggufReader walks a GGUF file just far enough to copy its metadata verbatim and read its tensors.
type ggufReader struct {
	t   *testing.T
	buf []byte
	pos int
}

func (r *ggufReader) u32() uint32 {
	v := binary.LittleEndian.Uint32(r.buf[r.pos:])
	r.pos += 4
	return v
}
func (r *ggufReader) u64() uint64 {
	v := binary.LittleEndian.Uint64(r.buf[r.pos:])
	r.pos += 8
	return v
}
func (r *ggufReader) str() string {
	n := int(r.u64())
	s := string(r.buf[r.pos : r.pos+n])
	r.pos += n
	return s
}

// skipValue advances over one metadata value of the given GGUF type.
func (r *ggufReader) skipValue(kind uint32) {
	switch kind {
	case 0, 1, 7:
		r.pos++
	case 2, 3:
		r.pos += 2
	case 4, 5, 6:
		r.pos += 4
	case 10, 11, 12:
		r.pos += 8
	case 8:
		r.str()
	case 9:
		elem := r.u32()
		n := r.u64()
		for i := uint64(0); i < n; i++ {
			r.skipValue(elem)
		}
	default:
		r.t.Fatalf("unsupported gguf type %d", kind)
	}
}

// splitGGUF rewrites a single-file F32 model as parts split files named <dir>/<name>-0000k-of-0000n.gguf, the
// way llama-gguf-split does: the first split carries the model metadata, every split the split.*
// keys, and the tensors are shared out in order.
func splitGGUF(t *testing.T, src string, parts int) []string {
	t.Helper()
	data, err := os.ReadFile(src)
	require.NoError(t, err)
	r := &ggufReader{t: t, buf: data}
	require.Equal(t, "GGUF", string(data[:4]))
	r.pos = 4
	require.EqualValues(t, 3, r.u32())
	nTensors, nKV := int(r.u64()), int(r.u64())

	kvStart := r.pos
	for i := 0; i < nKV; i++ {
		r.str()
		r.skipValue(r.u32())
	}
	rawKV := append([]byte(nil), data[kvStart:r.pos]...)

	type info struct {
		name   string
		dims   []uint64
		offset uint64
		n      int
	}
	infos := make([]info, nTensors)
	for i := range infos {
		infos[i].name = r.str()
		nd := int(r.u32())
		infos[i].n = 1
		for d := 0; d < nd; d++ {
			dim := r.u64()
			infos[i].dims = append(infos[i].dims, dim)
			infos[i].n *= int(dim)
		}
		require.EqualValues(t, 0, r.u32(), "only F32 tensors are supported")
		infos[i].offset = r.u64()
	}
	dataStart := (r.pos + ggufAlign - 1) / ggufAlign * ggufAlign

	dir := t.TempDir()
	var paths []string
	per := (nTensors + parts - 1) / parts
	for k := 0; k < parts; k++ {
		lo, hi := k*per, min((k+1)*per, nTensors)
		var tensors []ggufTensor
		for _, in := range infos[lo:hi] {
			off := dataStart + int(in.offset)
			vals := make([]float32, in.n)
			for i := range vals {
				vals[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[off+4*i:]))
			}
			tensors = append(tensors, ggufTensor{in.name, in.dims, vals})
		}
		splitKVs := []ggufKV{
			{"split.no", ggufUint16, uint16(k)},
			{"split.count", ggufUint16, uint16(parts)},
			{"split.tensors.count", ggufInt32, int32(nTensors)},
		}
		path := filepath.Join(dir, fmt.Sprintf("model-%05d-of-%05d.gguf", k+1, parts))
		if k == 0 {
			writeGGUFRaw(t, path, rawKV, nKV, splitKVs, tensors)
		} else {
			writeGGUF(t, path, splitKVs, tensors)
		}
		paths = append(paths, path)
	}
	return paths
}
