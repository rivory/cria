#include "_cgo_export.h"
#include "llama.h"

void cria_log_trampoline(enum ggml_log_level level, const char *text, void *user_data) {
    criaGoLog(level, (char *)text, user_data);
}
