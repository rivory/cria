#include "llama.h"

// Implemented by the //export in log.go (declared here instead of including the generated
// _cgo_export.h so editors can parse this file).
extern void criaGoLog(enum ggml_log_level level, char *text, void *user_data);

void cria_log_trampoline(enum ggml_log_level level, const char *text, void *user_data) {
    criaGoLog(level, (char *)text, user_data);
}
