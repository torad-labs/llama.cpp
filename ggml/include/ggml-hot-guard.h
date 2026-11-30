#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Zero-cost Clang -Wthread-safety capability macros (no-op under GCC/NVCC/MSVC).
#if defined(__clang__) && !defined(__CUDACC__) && !defined(__CUDA__) && !defined(__HIP__)
#    define GGML_TSA_ATTR(x)            __attribute__((x))
#else
#    define GGML_TSA_ATTR(x)
#endif

#define GGML_TSA_CAPABILITY(name)       GGML_TSA_ATTR(capability(name))
#define GGML_TSA_SCOPED                 GGML_TSA_ATTR(scoped_lockable)
#define GGML_TSA_REQUIRES(...)          GGML_TSA_ATTR(requires_capability(__VA_ARGS__))
#define GGML_TSA_EXCLUDES(...)          GGML_TSA_ATTR(locks_excluded(__VA_ARGS__))
#define GGML_TSA_ACQUIRE(...)           GGML_TSA_ATTR(acquire_capability(__VA_ARGS__))
#define GGML_TSA_RELEASE(...)           GGML_TSA_ATTR(release_capability(__VA_ARGS__))
#define GGML_TSA_NO_ANALYSIS            GGML_TSA_ATTR(no_thread_safety_analysis)

#ifdef __cplusplus
extern "C" {
#endif

enum ggml_hot_path_flag {
    GGML_HOT_GUARD_NONE             = 0,
    GGML_HOT_GUARD_NO_SYNC          = 1u << 0,
    GGML_HOT_GUARD_NO_ALLOC         = 1u << 1,
    GGML_HOT_GUARD_NO_GRAPH_REBUILD = 1u << 2,
    GGML_HOT_GUARD_ALL              = GGML_HOT_GUARD_NO_SYNC |
                                      GGML_HOT_GUARD_NO_ALLOC |
                                      GGML_HOT_GUARD_NO_GRAPH_REBUILD,
};

enum ggml_hot_path_exempt_flag {
    GGML_HOT_EXEMPT_NONE           = 0,
    GGML_HOT_EXEMPT_HOST_DATA_SYNC = 1u << 0,
    GGML_HOT_EXEMPT_COLD_ALLOC     = 1u << 1,
    GGML_HOT_EXEMPT_COLD_GRAPH     = 1u << 2,
};

enum ggml_hot_path_op {
    GGML_HOT_OP_SYNC              = 0,
    GGML_HOT_OP_ALLOC             = 1,
    GGML_HOT_OP_GRAPH_INSTANTIATE = 2,
};

struct ggml_hot_path_state {
    uint32_t     flags;
    uint32_t     exempt;
    int32_t      rank;
    uint64_t     step;
    const char * scope_label;
    const char * exempt_label;
};

struct ggml_hot_path_violation {
    enum ggml_hot_path_op op;
    int32_t               rank;
    uint64_t              step;
    size_t                bytes;
    const char *          site;
    const char *          file;
    int                   line;
    const char *          scope_label;
};

struct ggml_hot_path_stats {
    uint64_t sync_checks;
    uint64_t alloc_checks;
    uint64_t graph_checks;
    uint64_t sync_exempted;
    uint64_t alloc_exempted;
    uint64_t graph_exempted;
    uint64_t violations;
};

typedef void (*ggml_hot_path_violation_cb)(const struct ggml_hot_path_violation * info, void * user_data);

// Single TLS state lives in ggml-base so libllama and backend plugins share one guard per thread.
GGML_API struct ggml_hot_path_state ggml_hot_path_capture(void);
GGML_API struct ggml_hot_path_state ggml_hot_path_enter(uint32_t flags, const char * scope_label, uint64_t step, int32_t rank);
GGML_API struct ggml_hot_path_state ggml_hot_path_enter_inherited(struct ggml_hot_path_state parent, int32_t rank);
GGML_API struct ggml_hot_path_state ggml_hot_path_enter_exempt(uint32_t exempt_flags, const char * reason);
GGML_API void                       ggml_hot_path_restore(struct ggml_hot_path_state prev);
GGML_API bool                       ggml_hot_path_is_active(void);

// Before-call traps invoked immediately before the underlying CUDA or backend call.
GGML_API void ggml_hot_path_check_sync(const char * site, const char * file, int line);
GGML_API void ggml_hot_path_check_alloc(const char * site, size_t bytes, const char * file, int line);
GGML_API void ggml_hot_path_check_graph_instantiate(const char * site, size_t n_nodes, const char * file, int line);

// Strict-mode control via GGML_TEST_HOT_PATH_STRICT or programmatic test override (-1 env, 0 off, 1 on).
GGML_API bool ggml_hot_path_strict_enabled(void);
GGML_API void ggml_hot_path_set_strict(int mode);

// Test hooks: NULL handler restores default stderr diagnostic + abort.
GGML_API void                       ggml_hot_path_set_violation_handler(ggml_hot_path_violation_cb cb, void * user_data);
GGML_API void                       ggml_hot_path_reset_stats(void);
GGML_API struct ggml_hot_path_stats ggml_hot_path_get_stats(void);

#ifdef __cplusplus
} // extern "C"

// Analysis-only Clang -Wthread-safety effect capability tokens (never accessed at runtime).
struct GGML_TSA_CAPABILITY("effect") ggml_tsa_effect_cap {};

GGML_API ggml_tsa_effect_cap ggml_cap_hot_no_sync;
GGML_API ggml_tsa_effect_cap ggml_cap_hot_no_alloc;
GGML_API ggml_tsa_effect_cap ggml_cap_hot_no_graph_rebuild;
GGML_API ggml_tsa_effect_cap ggml_cap_fsm_cpu_only;
GGML_API ggml_tsa_effect_cap ggml_cap_may_sync_gpu;
GGML_API ggml_tsa_effect_cap ggml_cap_may_alloc_gpu;

struct GGML_TSA_SCOPED ggml_tsa_scope {
    explicit ggml_tsa_scope(const ggml_tsa_effect_cap & cap) noexcept GGML_TSA_ACQUIRE(cap) {
        (void) cap;
    }
    ~ggml_tsa_scope() noexcept GGML_TSA_RELEASE() {}
    ggml_tsa_scope(const ggml_tsa_scope &) = delete;
    ggml_tsa_scope & operator=(const ggml_tsa_scope &) = delete;
};

struct ggml_hot_path_guard {
    ggml_hot_path_state prev;
    bool                active;

    explicit ggml_hot_path_guard(
            uint32_t     flags       = GGML_HOT_GUARD_ALL,
            const char * scope_label = "hot",
            uint64_t     step        = 0,
            int32_t      rank        = -1) noexcept
        : prev{}, active(flags != GGML_HOT_GUARD_NONE) {
        if (active) {
            prev = ggml_hot_path_enter(flags, scope_label, step, rank);
        }
    }

    ~ggml_hot_path_guard() noexcept {
        if (active) {
            ggml_hot_path_restore(prev);
        }
    }

    ggml_hot_path_guard(const ggml_hot_path_guard &) = delete;
    ggml_hot_path_guard & operator=(const ggml_hot_path_guard &) = delete;

    static ggml_hot_path_state capture() noexcept {
        return ggml_hot_path_capture();
    }
};

struct ggml_hot_path_inherit_guard {
    ggml_hot_path_state prev;
    bool                active;

    ggml_hot_path_inherit_guard(ggml_hot_path_state parent, int32_t rank) noexcept
        : prev{}, active(parent.flags != GGML_HOT_GUARD_NONE) {
        if (active) {
            prev = ggml_hot_path_enter_inherited(parent, rank);
        }
    }

    ~ggml_hot_path_inherit_guard() noexcept {
        if (active) {
            ggml_hot_path_restore(prev);
        }
    }

    ggml_hot_path_inherit_guard(const ggml_hot_path_inherit_guard &) = delete;
    ggml_hot_path_inherit_guard & operator=(const ggml_hot_path_inherit_guard &) = delete;
};

struct ggml_hot_path_exempt_guard {
    ggml_hot_path_state prev;
    bool                active;

    ggml_hot_path_exempt_guard(uint32_t exempt_flags, const char * reason) noexcept
        : prev{}, active(ggml_hot_path_is_active()) {
        if (active) {
            prev = ggml_hot_path_enter_exempt(exempt_flags, reason);
        }
    }

    ~ggml_hot_path_exempt_guard() noexcept {
        if (active) {
            ggml_hot_path_restore(prev);
        }
    }

    ggml_hot_path_exempt_guard(const ggml_hot_path_exempt_guard &) = delete;
    ggml_hot_path_exempt_guard & operator=(const ggml_hot_path_exempt_guard &) = delete;
};

#define GGML_HOT_CONCAT_IMPL(a, b) a##b
#define GGML_HOT_CONCAT(a, b)      GGML_HOT_CONCAT_IMPL(a, b)

#define GGML_HOT_ALLOW_HOST_DATA_SYNC(reason) \
    const ggml_hot_path_exempt_guard GGML_HOT_CONCAT(_ggml_hot_allow_sync_, __LINE__)(GGML_HOT_EXEMPT_HOST_DATA_SYNC, (reason))

#define GGML_HOT_ALLOW_COLD_ALLOC(reason) \
    const ggml_hot_path_exempt_guard GGML_HOT_CONCAT(_ggml_hot_allow_alloc_, __LINE__)(GGML_HOT_EXEMPT_COLD_ALLOC, (reason))

#define GGML_HOT_ALLOW_COLD_GRAPH(reason) \
    const ggml_hot_path_exempt_guard GGML_HOT_CONCAT(_ggml_hot_allow_graph_, __LINE__)(GGML_HOT_EXEMPT_COLD_GRAPH, (reason))

#endif // __cplusplus
