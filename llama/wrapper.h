#pragma once

#ifdef __cplusplus
extern "C"
{
#endif

    typedef struct llama_context llama_context;

    // Initialize the model and create context
    llama_context *llama_wrap_new(const char *model_path, int n_threads);

    // Free all allocated memory
    void llama_wrap_free(llama_context *ctx);

    // llama_context* llama_wrap_init(const char* model_path, int context_size, int n_threads);
    // int llama_wrap_eval(llama_context* ctx, const int* tokens, int n_tokens);
    // int llama_wrap_sample(llama_context* ctx, float temperature, float top_p);

#ifdef __cplusplus
}
#endif