#include "ggml-hot-guard.h"

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#    include <csignal>
#    include <sys/wait.h>
#    include <unistd.h>
#endif

namespace {

struct recorded_violation {
    ggml_hot_path_op op;
    int32_t          rank;
    uint64_t         step;
    size_t           bytes;
    std::string      site;
    std::string      scope_label;
};

struct test_recorder {
    std::mutex                      mtx;
    std::vector<recorded_violation> items;

    void clear() {
        std::lock_guard<std::mutex> lock(mtx);
        items.clear();
    }

    std::vector<recorded_violation> snapshot() {
        std::lock_guard<std::mutex> lock(mtx);
        return items;
    }
};

void record_cb(const ggml_hot_path_violation * info, void * user_data) {
    auto * rec = static_cast<test_recorder *>(user_data);
    std::lock_guard<std::mutex> lock(rec->mtx);
    rec->items.push_back({
        info->op,
        info->rank,
        info->step,
        info->bytes,
        info->site ? info->site : "",
        info->scope_label ? info->scope_label : "",
    });
}

// Compile-time Clang -Wthread-safety capability facade check (no-op under GCC/NVCC).
void tsa_sync_gpu() GGML_TSA_REQUIRES(ggml_cap_may_sync_gpu) GGML_TSA_EXCLUDES(ggml_cap_hot_no_sync) {}
void tsa_alloc_gpu() GGML_TSA_REQUIRES(ggml_cap_may_alloc_gpu) GGML_TSA_EXCLUDES(ggml_cap_hot_no_alloc) {}

void tsa_legal_consumer() {
    const ggml_tsa_scope allow_sync(ggml_cap_may_sync_gpu);
    tsa_sync_gpu();
}

void tsa_legal_cold_growth() {
    const ggml_tsa_scope allow_alloc(ggml_cap_may_alloc_gpu);
    tsa_alloc_gpu();
}

void test_basic_traps_and_exemptions(test_recorder & rec) {
    rec.clear();
    ggml_hot_path_reset_stats();

    // Outside any hot guard, checks are silent no-ops.
    assert(!ggml_hot_path_is_active());
    ggml_hot_path_check_sync("outside_sync", __FILE__, __LINE__);
    ggml_hot_path_check_alloc("outside_alloc", 1024, __FILE__, __LINE__);
    ggml_hot_path_check_graph_instantiate("outside_graph", 10, __FILE__, __LINE__);
    assert(rec.snapshot().empty());

    // Unannotated sync, alloc, and graph instantiate must all trap under GGML_HOT_GUARD_ALL.
    {
        const ggml_hot_path_guard guard(GGML_HOT_GUARD_ALL, "decode_submit", 42, -1);
        assert(ggml_hot_path_is_active());

        ggml_hot_path_check_sync("raw_sync", __FILE__, __LINE__);
        ggml_hot_path_check_alloc("raw_alloc", 262144, __FILE__, __LINE__);
        ggml_hot_path_check_graph_instantiate("raw_graph", 5900, __FILE__, __LINE__);

        // Explicit host-data sync exemption allows sync, but must still trap alloc and graph rebuild.
        {
            GGML_HOT_ALLOW_HOST_DATA_SYNC("logits_readback");
            ggml_hot_path_check_sync("exempt_sync", __FILE__, __LINE__);
            ggml_hot_path_check_alloc("alloc_during_sync_exempt", 4096, __FILE__, __LINE__);
            ggml_hot_path_check_graph_instantiate("graph_during_sync_exempt", 64, __FILE__, __LINE__);
        }

        // Sync trap is immediately restored after the exemption scope ends.
        ggml_hot_path_check_sync("post_exempt_sync", __FILE__, __LINE__);

        // Explicit cold alloc exemption allows alloc while keeping sync trapped.
        {
            GGML_HOT_ALLOW_COLD_ALLOC("cold_stage_grow");
            ggml_hot_path_check_alloc("exempt_alloc", 524288, __FILE__, __LINE__);
            ggml_hot_path_check_sync("sync_during_alloc_exempt", __FILE__, __LINE__);
        }

        // Explicit cold graph exemption allows graph instantiate while keeping alloc trapped.
        {
            GGML_HOT_ALLOW_COLD_GRAPH("cold_capture");
            ggml_hot_path_check_graph_instantiate("exempt_graph", 100, __FILE__, __LINE__);
        }
    }
    assert(!ggml_hot_path_is_active());

    const auto items = rec.snapshot();
    assert(items.size() == 7);
    assert(items[0].op == GGML_HOT_OP_SYNC && items[0].site == "raw_sync" && items[0].step == 42 && items[0].rank == -1);
    assert(items[1].op == GGML_HOT_OP_ALLOC && items[1].site == "raw_alloc" && items[1].bytes == 262144);
    assert(items[2].op == GGML_HOT_OP_GRAPH_INSTANTIATE && items[2].site == "raw_graph" && items[2].bytes == 5900);
    assert(items[3].op == GGML_HOT_OP_ALLOC && items[3].site == "alloc_during_sync_exempt" && items[3].bytes == 4096);
    assert(items[4].op == GGML_HOT_OP_GRAPH_INSTANTIATE && items[4].site == "graph_during_sync_exempt");
    assert(items[5].op == GGML_HOT_OP_SYNC && items[5].site == "post_exempt_sync");
    assert(items[6].op == GGML_HOT_OP_SYNC && items[6].site == "sync_during_alloc_exempt");

    const ggml_hot_path_stats st = ggml_hot_path_get_stats();
    assert(st.sync_exempted == 1);
    assert(st.alloc_exempted == 1);
    assert(st.graph_exempted == 1);
    assert(st.violations == 7);
}

void test_nested_guard_monotonicity(test_recorder & rec) {
    rec.clear();
    {
        const ggml_hot_path_guard outer(GGML_HOT_GUARD_ALL, "outer_hot", 10);
        // Inner guard with narrower mask cannot weaken outer sync enforcement.
        {
            const ggml_hot_path_guard inner(GGML_HOT_GUARD_NO_ALLOC, "inner_alloc_only");
            ggml_hot_path_check_sync("sync_in_narrow_inner", __FILE__, __LINE__);
        }
        // Inner explicit guard clears a prior exemption for the same flag.
        {
            GGML_HOT_ALLOW_HOST_DATA_SYNC("outer_exempt");
            const ggml_hot_path_guard strict_inner(GGML_HOT_GUARD_NO_SYNC, "strict_inner");
            ggml_hot_path_check_sync("sync_in_rehardened_inner", __FILE__, __LINE__);
        }
        // Zero-flag guard is a no-op and preserves outer scope metadata.
        {
            const ggml_hot_path_guard noop(GGML_HOT_GUARD_NONE, "should_not_override");
            ggml_hot_path_check_sync("sync_after_noop", __FILE__, __LINE__);
        }
    }

    const auto items = rec.snapshot();
    assert(items.size() == 3);
    assert(items[0].site == "sync_in_narrow_inner");
    assert(items[1].site == "sync_in_rehardened_inner");
    assert(items[2].site == "sync_after_noop" && items[2].scope_label == "outer_hot");
}

void test_worker_thread_propagation(test_recorder & rec) {
    rec.clear();
    ggml_hot_path_reset_stats();

    std::atomic<int> ranks_entered{0};
    {
        const ggml_hot_path_guard guard(GGML_HOT_GUARD_ALL, "meta_replay", 7);
        const ggml_hot_path_state parent = ggml_hot_path_guard::capture();

        std::thread rank0([&]() {
            assert(!ggml_hot_path_is_active());
            {
                const ggml_hot_path_inherit_guard inherited(parent, 0);
                assert(ggml_hot_path_is_active());
                ranks_entered.fetch_add(1, std::memory_order_relaxed);
            }
            assert(!ggml_hot_path_is_active());
        });

        std::thread rank1([&]() {
            assert(!ggml_hot_path_is_active());
            {
                const ggml_hot_path_inherit_guard inherited(parent, 1);
                assert(ggml_hot_path_is_active());
                ranks_entered.fetch_add(1, std::memory_order_relaxed);
                ggml_hot_path_check_sync("worker_rank1_sync", __FILE__, __LINE__);
                ggml_hot_path_check_alloc("worker_rank1_alloc", 65536, __FILE__, __LINE__);
                ggml_hot_path_check_graph_instantiate("worker_rank1_graph", 32, __FILE__, __LINE__);
            }
            assert(!ggml_hot_path_is_active());
        });

        rank0.join();
        rank1.join();

        // Worker spawned inside host-data sync exemption inherits exemption for sync only.
        {
            GGML_HOT_ALLOW_HOST_DATA_SYNC("meta_sync_fanout");
            const ggml_hot_path_state exempt_parent = ggml_hot_path_guard::capture();
            std::thread rank2([&]() {
                const ggml_hot_path_inherit_guard inherited(exempt_parent, 2);
                ggml_hot_path_check_sync("worker_rank2_exempt_sync", __FILE__, __LINE__);
                ggml_hot_path_check_alloc("worker_rank2_illegal_alloc", 128, __FILE__, __LINE__);
            });
            rank2.join();
        }
    }

    assert(ranks_entered.load() == 2);
    const auto items = rec.snapshot();
    assert(items.size() == 4);
    assert(items[0].op == GGML_HOT_OP_SYNC && items[0].rank == 1 && items[0].step == 7 && items[0].scope_label == "meta_replay");
    assert(items[1].op == GGML_HOT_OP_ALLOC && items[1].rank == 1 && items[1].bytes == 65536);
    assert(items[2].op == GGML_HOT_OP_GRAPH_INSTANTIATE && items[2].rank == 1 && items[2].bytes == 32);
    assert(items[3].op == GGML_HOT_OP_ALLOC && items[3].rank == 2 && items[3].site == "worker_rank2_illegal_alloc");
}

void test_strict_mode_toggle() {
    ggml_hot_path_set_strict(0);
    assert(!ggml_hot_path_strict_enabled());
    ggml_hot_path_set_strict(1);
    assert(ggml_hot_path_strict_enabled());
    ggml_hot_path_set_strict(-1);

#if !defined(_WIN32)
    setenv("GGML_TEST_HOT_PATH_STRICT", "1", 1);
    assert(ggml_hot_path_strict_enabled());
    setenv("GGML_TEST_HOT_PATH_STRICT", "0", 1);
    assert(!ggml_hot_path_strict_enabled());
    unsetenv("GGML_TEST_HOT_PATH_STRICT");
    assert(!ggml_hot_path_strict_enabled());
#endif
}

#if !defined(_WIN32)
void test_default_abort_handler() {
    ggml_hot_path_set_violation_handler(nullptr, nullptr);

    int pipefd[2];
    assert(pipe(pipefd) == 0);

    const pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDERR_FILENO);
        close(pipefd[1]);
        const ggml_hot_path_guard guard(GGML_HOT_GUARD_ALL, "death_scope", 99, 1);
        ggml_hot_path_check_sync("death_sync_site", __FILE__, __LINE__);
        _exit(0);
    }

    close(pipefd[1]);
    std::string output;
    char buf[512];
    for (;;) {
        const ssize_t n = read(pipefd[0], buf, sizeof(buf));
        if (n <= 0) {
            break;
        }
        output.append(buf, (size_t) n);
    }
    close(pipefd[0]);

    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
    assert(output.find("GGML_HOT_PATH_VIOLATION") != std::string::npos);
    assert(output.find("op=sync") != std::string::npos);
    assert(output.find("site=death_sync_site") != std::string::npos);
    assert(output.find("scope=death_scope") != std::string::npos);
    assert(output.find("step=99") != std::string::npos);
    assert(output.find("rank=1") != std::string::npos);
}
#endif

} // namespace

int main() {
    tsa_legal_consumer();
    tsa_legal_cold_growth();

    test_recorder rec;
    ggml_hot_path_set_violation_handler(record_cb, &rec);

    test_basic_traps_and_exemptions(rec);
    test_nested_guard_monotonicity(rec);
    test_worker_thread_propagation(rec);
    test_strict_mode_toggle();

#if !defined(_WIN32)
    test_default_abort_handler();
#endif

    std::printf("test-hot-guard: all checks passed\n");
    return 0;
}
