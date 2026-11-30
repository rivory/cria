package cria

// #include "ggml.h"
import "C"

import "strconv"

// TensorType is the storage type of a tensor: full precision or one of the quantization formats
// (ggml_type). internal/tools/apicheck reports removed values.
type TensorType int

// Tensor types, mirroring ggml_type.
const (
	TensorTypeF32    TensorType = C.GGML_TYPE_F32
	TensorTypeF16    TensorType = C.GGML_TYPE_F16
	TensorTypeQ40    TensorType = C.GGML_TYPE_Q4_0
	TensorTypeQ41    TensorType = C.GGML_TYPE_Q4_1
	TensorTypeQ50    TensorType = C.GGML_TYPE_Q5_0
	TensorTypeQ51    TensorType = C.GGML_TYPE_Q5_1
	TensorTypeQ80    TensorType = C.GGML_TYPE_Q8_0
	TensorTypeQ81    TensorType = C.GGML_TYPE_Q8_1
	TensorTypeQ2K    TensorType = C.GGML_TYPE_Q2_K
	TensorTypeQ3K    TensorType = C.GGML_TYPE_Q3_K
	TensorTypeQ4K    TensorType = C.GGML_TYPE_Q4_K
	TensorTypeQ5K    TensorType = C.GGML_TYPE_Q5_K
	TensorTypeQ6K    TensorType = C.GGML_TYPE_Q6_K
	TensorTypeQ8K    TensorType = C.GGML_TYPE_Q8_K
	TensorTypeIQ2Xxs TensorType = C.GGML_TYPE_IQ2_XXS
	TensorTypeIQ2Xs  TensorType = C.GGML_TYPE_IQ2_XS
	TensorTypeIQ3Xxs TensorType = C.GGML_TYPE_IQ3_XXS
	TensorTypeIQ1S   TensorType = C.GGML_TYPE_IQ1_S
	TensorTypeIQ4Nl  TensorType = C.GGML_TYPE_IQ4_NL
	TensorTypeIQ3S   TensorType = C.GGML_TYPE_IQ3_S
	TensorTypeIQ2S   TensorType = C.GGML_TYPE_IQ2_S
	TensorTypeIQ4Xs  TensorType = C.GGML_TYPE_IQ4_XS
	TensorTypeI8     TensorType = C.GGML_TYPE_I8
	TensorTypeI16    TensorType = C.GGML_TYPE_I16
	TensorTypeI32    TensorType = C.GGML_TYPE_I32
	TensorTypeI64    TensorType = C.GGML_TYPE_I64
	TensorTypeF64    TensorType = C.GGML_TYPE_F64
	TensorTypeIQ1M   TensorType = C.GGML_TYPE_IQ1_M
	TensorTypeBF16   TensorType = C.GGML_TYPE_BF16
	TensorTypeTQ10   TensorType = C.GGML_TYPE_TQ1_0
	TensorTypeTQ20   TensorType = C.GGML_TYPE_TQ2_0
	TensorTypeMXFP4  TensorType = C.GGML_TYPE_MXFP4
	TensorTypeNVFP4  TensorType = C.GGML_TYPE_NVFP4
	TensorTypeQ10    TensorType = C.GGML_TYPE_Q1_0
	TensorTypeQ20    TensorType = C.GGML_TYPE_Q2_0
	TensorTypeF8E4M3 TensorType = C.GGML_TYPE_F8_E4M3

	// TensorTypeDefault lets llama.cpp choose (GGML_TYPE_COUNT), the default of the output and
	// token embedding types of QuantizeParams.
	TensorTypeDefault TensorType = C.GGML_TYPE_COUNT
)

// String returns the type's name, such as "q8_0" (ggml_type_name). Values outside the known
// range are rendered as "TensorType(n)".
func (t TensorType) String() string {
	if t < 0 || t > TensorTypeDefault {
		return "TensorType(" + strconv.Itoa(int(t)) + ")"
	}
	return C.GoString(C.ggml_type_name(C.enum_ggml_type(t)))
}
