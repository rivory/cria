package cria

// #include "llama.h"
import "C"

// Memory is a context's KV cache (llama_memory_t). It belongs to the Context: it has no Close
// and stops working (ErrClosed) when the context is closed.
//
// Position ranges are [p0, p1): a negative p0 means "from the start", a negative p1 "to the
// end". llama.cpp aborts the whole process on an out-of-range sequence id, so every method
// checks the id first and returns ErrInvalidSeq.
type Memory struct {
	ptr C.llama_memory_t
	ctx *Context
}

// Memory returns the context's KV cache (llama_get_memory), or ErrNoMemory when the context
// has none.
func (c *Context) Memory() (*Memory, error) {
	if err := c.check(); err != nil {
		return nil, err
	}
	ptr := C.llama_get_memory(c.ptr)
	if ptr == nil {
		return nil, ErrNoMemory
	}
	return &Memory{ptr: ptr, ctx: c}, nil
}

func (m *Memory) check(seq SeqID, allowAny bool) error {
	if err := m.ctx.check(); err != nil {
		return err
	}
	if allowAny && seq == -1 {
		return nil
	}
	if seq < 0 || uint32(seq) >= m.ctx.NSeqMax() {
		return ErrInvalidSeq
	}
	return nil
}

// Clear empties the cache (llama_memory_clear). With data true the buffers are cleared too,
// not just the metadata.
func (m *Memory) Clear(data bool) error {
	if err := m.ctx.check(); err != nil {
		return err
	}
	C.llama_memory_clear(m.ptr, C.bool(data))
	return nil
}

// SeqRm removes the tokens of seq with positions in [p0, p1) (llama_memory_seq_rm). A seq of -1
// matches every sequence. It returns false when a partial sequence cannot be removed (some
// cache types only allow removing a whole sequence).
func (m *Memory) SeqRm(seq SeqID, p0, p1 Pos) (bool, error) {
	if err := m.check(seq, true); err != nil {
		return false, err
	}
	return bool(C.llama_memory_seq_rm(m.ptr, C.llama_seq_id(seq), C.llama_pos(p0), C.llama_pos(p1))), nil
}

// SeqCp copies the tokens of src with positions in [p0, p1) to dst (llama_memory_seq_cp).
// llama.cpp only supports this for full (non sliding-window) caches.
func (m *Memory) SeqCp(src, dst SeqID, p0, p1 Pos) error {
	if err := m.check(src, false); err != nil {
		return err
	}
	if err := m.check(dst, false); err != nil {
		return err
	}
	C.llama_memory_seq_cp(m.ptr, C.llama_seq_id(src), C.llama_seq_id(dst), C.llama_pos(p0), C.llama_pos(p1))
	return nil
}

// SeqKeep removes every token that does not belong to seq (llama_memory_seq_keep). With a
// unified KV cache (ContextParams.KVUnified) the other sequences are dropped; with separate
// streams, the default when NSeqMax > 1, only the kept sequence's stream is touched and the
// others are left as they were.
func (m *Memory) SeqKeep(seq SeqID) error {
	if err := m.check(seq, false); err != nil {
		return err
	}
	C.llama_memory_seq_keep(m.ptr, C.llama_seq_id(seq))
	return nil
}

// CanShift reports whether positions can be shifted or divided (llama_memory_can_shift).
func (m *Memory) CanShift() bool {
	if m.ctx.check() != nil {
		return false
	}
	return bool(C.llama_memory_can_shift(m.ptr))
}

// SeqAdd adds delta to the positions in [p0, p1) of seq (llama_memory_seq_add), e.g. to slide
// a context window. It returns ErrCannotShift when the memory does not support it.
func (m *Memory) SeqAdd(seq SeqID, p0, p1, delta Pos) error {
	if err := m.check(seq, false); err != nil {
		return err
	}
	if !m.CanShift() {
		return ErrCannotShift
	}
	C.llama_memory_seq_add(m.ptr, C.llama_seq_id(seq), C.llama_pos(p0), C.llama_pos(p1), C.llama_pos(delta))
	return nil
}

// SeqDiv integer-divides the positions in [p0, p1) of seq by d (llama_memory_seq_div). d must
// be at least 1. It returns ErrCannotShift when the memory does not support it.
func (m *Memory) SeqDiv(seq SeqID, p0, p1 Pos, d int) error {
	if err := m.check(seq, false); err != nil {
		return err
	}
	if d < 1 {
		return ErrInvalidArgument
	}
	if !m.CanShift() {
		return ErrCannotShift
	}
	C.llama_memory_seq_div(m.ptr, C.llama_seq_id(seq), C.llama_pos(p0), C.llama_pos(p1), C.int(d))
	return nil
}

// SeqPosMin returns the smallest position of seq in the cache, or -1 when the sequence is
// empty (llama_memory_seq_pos_min).
func (m *Memory) SeqPosMin(seq SeqID) (Pos, error) {
	if err := m.check(seq, false); err != nil {
		return -1, err
	}
	return Pos(C.llama_memory_seq_pos_min(m.ptr, C.llama_seq_id(seq))), nil
}

// SeqPosMax returns the largest position of seq in the cache, or -1 when the sequence is
// empty (llama_memory_seq_pos_max).
func (m *Memory) SeqPosMax(seq SeqID) (Pos, error) {
	if err := m.check(seq, false); err != nil {
		return -1, err
	}
	return Pos(C.llama_memory_seq_pos_max(m.ptr, C.llama_seq_id(seq))), nil
}

// NextPos returns the position the next token of seq should get: SeqPosMax+1, or 0 for an empty
// sequence.
func (m *Memory) NextPos(seq SeqID) (Pos, error) {
	hi, err := m.SeqPosMax(seq)
	if err != nil {
		return 0, err
	}
	return hi + 1, nil
}
