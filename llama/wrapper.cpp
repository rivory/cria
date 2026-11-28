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

    // TODO: better error handling
    // int llama_wrap_tokenize(llama_context *ctx, const char *text)
    // {
    //     if (ctx == NULL)
    //         return -1;

    //     const llama_model *model = llama_get_model(ctx); // TODO:  should have one method that returns the pointer model and store just to be cleaner
    //     if (model == NULL)
    //         return -1;

    //     const llama_vocab *vocab = llama_model_get_vocab(model);
    //     if (vocab == NULL)
    //         return -1;

    //     // get size
    //     llama_tokenize(vocab, text, strlen(text), )

    //     // get token

    //     // return llama_tokenize()
    //     // return 1;
    // }

    void llama_wrap_free(llama_context *ctx)
    {
        return llama_free(ctx);
    }

    // int llama_wrap_eval(llama_context* ctx, const int* tokens, int n_tokens) {
    // }

    // int llama_wrap_sample(llama_context* ctx, float temperature, float top_p) {
    // }

} // extern "C"