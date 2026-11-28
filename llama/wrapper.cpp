#include "wrapper.h"
#include <llama.h>
#include <cstring>

extern "C"
{

    llama_context *llama_wrap_new(const char *model_path, int n_threads)
    {
        // load model
        llama_model_params model_params = llama_model_default_params();
        llama_model *model = llama_model_load_from_file(model_path, model_params);
        if (model == NULL)
            return nullptr;

        // create llama context
        llama_context_params context_params = llama_context_default_params();
        context_params.n_threads = n_threads;

        llama_context *ctx = llama_init_from_model(model, context_params);

        return ctx;
    }

    void llama_wrap_free(llama_context *ctx)
    {
        return llama_free(ctx);
    }

    // int llama_wrap_eval(llama_context* ctx, const int* tokens, int n_tokens) {
    // }

    // int llama_wrap_sample(llama_context* ctx, float temperature, float top_p) {
    // }

} // extern "C"