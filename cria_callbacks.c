#include <stdbool.h>
#include <stdint.h>
#include "llama.h"

// Implemented by the //export functions in callbacks.go (declared here instead of including the
// generated _cgo_export.h so editors can parse this file). The user data is a pointer to a C cell
// holding a cgo.Handle, which keeps Go pointers out of C memory.
extern bool criaGoAbort(uintptr_t handle);
extern bool criaGoProgress(float progress, uintptr_t handle);

bool cria_abort_trampoline(void *data) {
    return criaGoAbort(*(uintptr_t *)data);
}

bool cria_progress_trampoline(float progress, void *data) {
    return criaGoProgress(progress, *(uintptr_t *)data);
}
