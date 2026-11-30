#include "ggml-hot-guard.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if defined(__linux__) && defined(__GLIBC__)
#    include <execinfo.h>
#    include <unistd.h>
#endif

namespace {

thread_local ggml_hot_path_state g_tls_state = {
    GGML_HOT_GUARD_NONE,
    GGML_HOT_EXEMPT_NONE,
    -1,
    0,
    nullptr,
    nullptr,
};

struct hot_path_counters {
    std::atomic<uint64_t> sync_checks{0};
    std::atomic<uint64_t> alloc_checks{0};
    std::atomic<uint64_t> graph_checks{0};
    std::atomic<uint64_t> sync_exempted{0};
    std::atomic<uint64_t> alloc_exempted{0};
    std::atomic<uint64_t> graph_exempted{0};
    std::atomic<uint64_t> violations{0};
};

hot_path_counters g_counters;
std::atomic<int>  g_strict_override{-1}; // -1: follow GGML_TEST_HOT_PATH_STRICT env

std::mutex                 g_handler_mtx;
ggml_hot_path_violation_cb g_violation_cb   = nullptr;
void *                     g_violation_user = nullptr;

const char * op_name(ggml_hot_path_op op) {
    switch (op) {
        case GGML_HOT_OP_SYNC:              return "sync";
        case GGML_HOT_OP_ALLOC:             return "alloc";
        case GGML_HOT_OP_GRAPH_INSTANTIATE: return "graph_instantiate";
    }
    return "unknown";
}

bool env_truthy(const char * val) {
    if (val == nullptr || val[0] == '\0') {
        return false;
    }
    if (std::strcmp(val, "0") == 0 || std::strcmp(val, "off") == 0 ||
        std::strcmp(val, "OFF") == 0 || std::strcmp(val, "false") == 0 ||
        std::strcmp(val, "FALSE") == 0) {
        return false;
    }
    return true;
}

void report_violation(
        ggml_hot_path_op op,
        size_t           bytes,
        const char *     site,
        const char *     file,
        int              line) {
    g_counters.violations.fetch_add(1, std::memory_order_relaxed);

    const ggml_hot_path_violation info = {
        /* .op          = */ op,
        /* .rank        = */ g_tls_state.rank,
        /* .step        = */ g_tls_state.step,
        /* .bytes       = */ bytes,
        /* .site        = */ site ? site : "<unknown>",
        /* .file        = */ file ? file : "<unknown>",
        /* .line        = */ line,
        /* .scope_label = */ g_tls_state.scope_label ? g_tls_state.scope_label : "<unnamed>",
    };

    ggml_hot_path_violation_cb cb   = nullptr;
    void *                     user = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_handler_mtx);
        cb   = g_violation_cb;
        user = g_violation_user;
    }
    if (cb != nullptr) {
        cb(&info, user);
        return;
    }

    // No CUDA calls in the error path.
    std::fprintf(stderr,
        "GGML_HOT_PATH_VIOLATION: op=%s site=%s scope=%s step=%llu rank=%d bytes=%zu at %s:%d\n",
        op_name(info.op), info.site, info.scope_label,
        (unsigned long long) info.step, info.rank, info.bytes,
        info.file, info.line);
    std::fflush(stderr);

#if defined(__linux__) && defined(__GLIBC__)
    void * frames[32];
    const int n_frames = backtrace(frames, 32);
    if (n_frames > 0) {
        backtrace_symbols_fd(frames, n_frames, STDERR_FILENO);
    }
#endif
    std::abort();
}

} // namespace

// Analysis-only capability token definitions (zero runtime state).
ggml_tsa_effect_cap ggml_cap_hot_no_sync;
ggml_tsa_effect_cap ggml_cap_hot_no_alloc;
ggml_tsa_effect_cap ggml_cap_hot_no_graph_rebuild;
ggml_tsa_effect_cap ggml_cap_fsm_cpu_only;
ggml_tsa_effect_cap ggml_cap_may_sync_gpu;
ggml_tsa_effect_cap ggml_cap_may_alloc_gpu;

extern "C" {

ggml_hot_path_state ggml_hot_path_capture(void) {
    return g_tls_state;
}

ggml_hot_path_state ggml_hot_path_enter(uint32_t flags, const char * scope_label, uint64_t step, int32_t rank) {
    const ggml_hot_path_state prev = g_tls_state;
    // A nested guard cannot weaken flags already enforced by an outer guard.
    g_tls_state.flags = prev.flags | flags;
    uint32_t clear_exempt = GGML_HOT_EXEMPT_NONE;
    if (flags & GGML_HOT_GUARD_NO_SYNC)          { clear_exempt |= GGML_HOT_EXEMPT_HOST_DATA_SYNC; }
    if (flags & GGML_HOT_GUARD_NO_ALLOC)         { clear_exempt |= GGML_HOT_EXEMPT_COLD_ALLOC; }
    if (flags & GGML_HOT_GUARD_NO_GRAPH_REBUILD) { clear_exempt |= GGML_HOT_EXEMPT_COLD_GRAPH; }
    g_tls_state.exempt      = prev.exempt & ~clear_exempt;
    g_tls_state.rank        = rank >= 0 ? rank : prev.rank;
    g_tls_state.step        = step != 0 ? step : prev.step;
    g_tls_state.scope_label = scope_label ? scope_label : prev.scope_label;
    return prev;
}

ggml_hot_path_state ggml_hot_path_enter_inherited(ggml_hot_path_state parent, int32_t rank) {
    const ggml_hot_path_state prev = g_tls_state;
    g_tls_state      = parent;
    g_tls_state.rank = rank >= 0 ? rank : parent.rank;
    return prev;
}

ggml_hot_path_state ggml_hot_path_enter_exempt(uint32_t exempt_flags, const char * reason) {
    const ggml_hot_path_state prev = g_tls_state;
    g_tls_state.exempt       = prev.exempt | exempt_flags;
    g_tls_state.exempt_label = reason ? reason : prev.exempt_label;
    return prev;
}

void ggml_hot_path_restore(ggml_hot_path_state prev) {
    g_tls_state = prev;
}

bool ggml_hot_path_is_active(void) {
    return g_tls_state.flags != GGML_HOT_GUARD_NONE;
}

void ggml_hot_path_check_sync(const char * site, const char * file, int line) {
    if ((g_tls_state.flags & GGML_HOT_GUARD_NO_SYNC) == 0) {
        return;
    }
    g_counters.sync_checks.fetch_add(1, std::memory_order_relaxed);
    if (g_tls_state.exempt & GGML_HOT_EXEMPT_HOST_DATA_SYNC) {
        g_counters.sync_exempted.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    report_violation(GGML_HOT_OP_SYNC, 0, site, file, line);
}

void ggml_hot_path_check_alloc(const char * site, size_t bytes, const char * file, int line) {
    if ((g_tls_state.flags & GGML_HOT_GUARD_NO_ALLOC) == 0) {
        return;
    }
    g_counters.alloc_checks.fetch_add(1, std::memory_order_relaxed);
    if (g_tls_state.exempt & GGML_HOT_EXEMPT_COLD_ALLOC) {
        g_counters.alloc_exempted.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    report_violation(GGML_HOT_OP_ALLOC, bytes, site, file, line);
}

void ggml_hot_path_check_graph_instantiate(const char * site, size_t n_nodes, const char * file, int line) {
    if ((g_tls_state.flags & GGML_HOT_GUARD_NO_GRAPH_REBUILD) == 0) {
        return;
    }
    g_counters.graph_checks.fetch_add(1, std::memory_order_relaxed);
    if (g_tls_state.exempt & GGML_HOT_EXEMPT_COLD_GRAPH) {
        g_counters.graph_exempted.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    report_violation(GGML_HOT_OP_GRAPH_INSTANTIATE, n_nodes, site, file, line);
}

bool ggml_hot_path_strict_enabled(void) {
    const int mode = g_strict_override.load(std::memory_order_relaxed);
    if (mode >= 0) {
        return mode != 0;
    }
    return env_truthy(std::getenv("GGML_TEST_HOT_PATH_STRICT"));
}

void ggml_hot_path_set_strict(int mode) {
    g_strict_override.store(mode, std::memory_order_relaxed);
}

void ggml_hot_path_set_violation_handler(ggml_hot_path_violation_cb cb, void * user_data) {
    std::lock_guard<std::mutex> lock(g_handler_mtx);
    g_violation_cb   = cb;
    g_violation_user = user_data;
}

void ggml_hot_path_reset_stats(void) {
    g_counters.sync_checks.store(0, std::memory_order_relaxed);
    g_counters.alloc_checks.store(0, std::memory_order_relaxed);
    g_counters.graph_checks.store(0, std::memory_order_relaxed);
    g_counters.sync_exempted.store(0, std::memory_order_relaxed);
    g_counters.alloc_exempted.store(0, std::memory_order_relaxed);
    g_counters.graph_exempted.store(0, std::memory_order_relaxed);
    g_counters.violations.store(0, std::memory_order_relaxed);
}

ggml_hot_path_stats ggml_hot_path_get_stats(void) {
    ggml_hot_path_stats out;
    out.sync_checks    = g_counters.sync_checks.load(std::memory_order_relaxed);
    out.alloc_checks   = g_counters.alloc_checks.load(std::memory_order_relaxed);
    out.graph_checks   = g_counters.graph_checks.load(std::memory_order_relaxed);
    out.sync_exempted  = g_counters.sync_exempted.load(std::memory_order_relaxed);
    out.alloc_exempted = g_counters.alloc_exempted.load(std::memory_order_relaxed);
    out.graph_exempted = g_counters.graph_exempted.load(std::memory_order_relaxed);
    out.violations     = g_counters.violations.load(std::memory_order_relaxed);
    return out;
}

} // extern "C"
