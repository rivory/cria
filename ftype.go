package cria

// #include "llama.h"
import "C"

// FType is a model file type, i.e. its quantization (llama_ftype). Use String for the readable
// name, for example "Q4_K - Medium" (llama_ftype_name).
type FType int

// File types, mirroring llama_ftype. internal/tools/apicheck reports removed values.
const (
	FTypeAllF32         FType = C.LLAMA_FTYPE_ALL_F32
	FTypeMostlyF16      FType = C.LLAMA_FTYPE_MOSTLY_F16
	FTypeMostlyQ40      FType = C.LLAMA_FTYPE_MOSTLY_Q4_0
	FTypeMostlyQ41      FType = C.LLAMA_FTYPE_MOSTLY_Q4_1
	FTypeMostlyQ80      FType = C.LLAMA_FTYPE_MOSTLY_Q8_0
	FTypeMostlyQ50      FType = C.LLAMA_FTYPE_MOSTLY_Q5_0
	FTypeMostlyQ51      FType = C.LLAMA_FTYPE_MOSTLY_Q5_1
	FTypeMostlyQ2K      FType = C.LLAMA_FTYPE_MOSTLY_Q2_K
	FTypeMostlyQ3KS     FType = C.LLAMA_FTYPE_MOSTLY_Q3_K_S
	FTypeMostlyQ3KM     FType = C.LLAMA_FTYPE_MOSTLY_Q3_K_M
	FTypeMostlyQ3KL     FType = C.LLAMA_FTYPE_MOSTLY_Q3_K_L
	FTypeMostlyQ4KS     FType = C.LLAMA_FTYPE_MOSTLY_Q4_K_S
	FTypeMostlyQ4KM     FType = C.LLAMA_FTYPE_MOSTLY_Q4_K_M
	FTypeMostlyQ5KS     FType = C.LLAMA_FTYPE_MOSTLY_Q5_K_S
	FTypeMostlyQ5KM     FType = C.LLAMA_FTYPE_MOSTLY_Q5_K_M
	FTypeMostlyQ6K      FType = C.LLAMA_FTYPE_MOSTLY_Q6_K
	FTypeMostlyIQ2Xxs   FType = C.LLAMA_FTYPE_MOSTLY_IQ2_XXS
	FTypeMostlyIQ2Xs    FType = C.LLAMA_FTYPE_MOSTLY_IQ2_XS
	FTypeMostlyQ2KS     FType = C.LLAMA_FTYPE_MOSTLY_Q2_K_S
	FTypeMostlyIQ3Xs    FType = C.LLAMA_FTYPE_MOSTLY_IQ3_XS
	FTypeMostlyIQ3Xxs   FType = C.LLAMA_FTYPE_MOSTLY_IQ3_XXS
	FTypeMostlyIQ1S     FType = C.LLAMA_FTYPE_MOSTLY_IQ1_S
	FTypeMostlyIQ4Nl    FType = C.LLAMA_FTYPE_MOSTLY_IQ4_NL
	FTypeMostlyIQ3S     FType = C.LLAMA_FTYPE_MOSTLY_IQ3_S
	FTypeMostlyIQ3M     FType = C.LLAMA_FTYPE_MOSTLY_IQ3_M
	FTypeMostlyIQ2S     FType = C.LLAMA_FTYPE_MOSTLY_IQ2_S
	FTypeMostlyIQ2M     FType = C.LLAMA_FTYPE_MOSTLY_IQ2_M
	FTypeMostlyIQ4Xs    FType = C.LLAMA_FTYPE_MOSTLY_IQ4_XS
	FTypeMostlyIQ1M     FType = C.LLAMA_FTYPE_MOSTLY_IQ1_M
	FTypeMostlyBF16     FType = C.LLAMA_FTYPE_MOSTLY_BF16
	FTypeMostlyTQ10     FType = C.LLAMA_FTYPE_MOSTLY_TQ1_0
	FTypeMostlyTQ20     FType = C.LLAMA_FTYPE_MOSTLY_TQ2_0
	FTypeMostlyMXFP4Moe FType = C.LLAMA_FTYPE_MOSTLY_MXFP4_MOE
	FTypeMostlyNVFP4    FType = C.LLAMA_FTYPE_MOSTLY_NVFP4
	FTypeMostlyQ10      FType = C.LLAMA_FTYPE_MOSTLY_Q1_0
	FTypeMostlyQ20      FType = C.LLAMA_FTYPE_MOSTLY_Q2_0
	FTypeMostlyF8E4M3   FType = C.LLAMA_FTYPE_MOSTLY_F8_E4M3
	FTypeGuessed        FType = C.LLAMA_FTYPE_GUESSED
)

// String returns the file type name (llama_ftype_name).
func (f FType) String() string { return C.GoString(C.llama_ftype_name(C.enum_llama_ftype(f))) }
