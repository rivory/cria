// C++ exceptions must not cross into Go: an uncaught one calls std::terminate and kills the
// process. llama.cpp throws from a few sampler entry points (a grammar rejecting a token, an
// invalid trigger regex), so those calls go through these catch-all wrappers.
#include <exception>

#include "llama.h"

extern "C" {

// Returns 0 on success, 1 when llama.cpp threw (for example a grammar rejected the token).
int cria_sampler_accept(struct llama_sampler * smpl, llama_token token) {
    try {
        llama_sampler_accept(smpl, token);
        return 0;
    } catch (...) {
        return 1;
    }
}

// Returns the sampled token, LLAMA_TOKEN_NULL when none was sampled, or -2 when llama.cpp threw.
llama_token cria_sampler_sample(struct llama_sampler * smpl, struct llama_context * ctx, int32_t idx) {
    try {
        return llama_sampler_sample(smpl, ctx, idx);
    } catch (...) {
        return -2;
    }
}

// Returns 0 on success, 1 when llama.cpp threw.
int cria_sampler_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    try {
        llama_sampler_apply(smpl, cur_p);
        return 0;
    } catch (...) {
        return 1;
    }
}

// Returns NULL when the grammar does not parse or a trigger pattern is not a valid regex.
struct llama_sampler * cria_sampler_init_grammar_lazy_patterns(
        const struct llama_vocab * vocab,
        const char * grammar_str,
        const char * grammar_root,
        const char ** trigger_patterns,
        size_t num_trigger_patterns,
        const llama_token * trigger_tokens,
        size_t num_trigger_tokens) {
    try {
        return llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str, grammar_root,
            trigger_patterns, num_trigger_patterns, trigger_tokens, num_trigger_tokens);
    } catch (...) {
        return nullptr;
    }
}

// Returns 0 on success, 1 on a quantization failure, 2 when llama.cpp threw. The result of
// llama_model_quantize is already 0 or an error code; an exception is turned into a code instead
// of terminating the process.
int cria_model_quantize(const char * fname_inp, const char * fname_out, const llama_model_quantize_params * params) {
    try {
        return llama_model_quantize(fname_inp, fname_out, params) == 0 ? 0 : 1;
    } catch (...) {
        return 2;
    }
}

// Returns 0 when the call returned and 1 when llama.cpp threw; llama_model_save_to_file itself
// reports nothing, so the caller checks the file.
int cria_model_save_to_file(const struct llama_model * model, const char * path_model) {
    try {
        llama_model_save_to_file(model, path_model);
        return 0;
    } catch (...) {
        return 1;
    }
}

}  // extern "C"
