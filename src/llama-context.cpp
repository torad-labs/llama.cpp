#include "llama-context.h"

#include "ggml.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-impl.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-memory.h"
#include "llama-kv-cache-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"

#include <algorithm>
#include <bitset>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <mutex>
#include <string>
#include <unordered_map>

#include "ggml-ledger.h"

//
// llama_context
//

// LLAMA_TIME_DECODE=1 reports where a decode token's HOST time goes, measured with clock_gettime in-process.
// It exists because a profiler cannot answer this on this machine: nsys inflates CUPTI RUNTIME durations roughly 30-40x
// (a cudaGraphLaunch the engine times at 5.9-13.6 us reads 246-294 us in a trace), which put 66 % of a decode token's
// ~430 us device-idle gap on the graph launch when the launch is really about 3 % of it. Three fixes aimed at that
// phantom -- fusing nodes, launching the two devices' graphs from separate threads, and the scheduler's extra input
// copies -- each measured null, correctly. So the ~415 us is elsewhere in this function, and these phases say where.
// Device timestamps from a trace remain trustworthy; host attribution has to come from here.
// Off (the default) each timer is one test of a static flag.
enum llama_decode_phase {
    LLAMA_DECODE_PHASE_BATCH,
    LLAMA_DECODE_PHASE_MEMORY,
    LLAMA_DECODE_PHASE_GRAPH_SEARCH,
    LLAMA_DECODE_PHASE_GRAPH_NEW,
    LLAMA_DECODE_PHASE_BUILD_GRAPH,
    LLAMA_DECODE_PHASE_ALLOC_GRAPH,
    LLAMA_DECODE_PHASE_SET_INPUTS,
    LLAMA_DECODE_PHASE_GRAPH_COMPUTE,
    LLAMA_DECODE_PHASE_OUTPUTS,
    LLAMA_DECODE_PHASE_DECODE_TOTAL,
    LLAMA_DECODE_PHASE_COUNT,
};

static const char * llama_decode_phase_name(llama_decode_phase p) {
    switch (p) {
        case LLAMA_DECODE_PHASE_BATCH:         return "batch";         // the batch allocator's init
        case LLAMA_DECODE_PHASE_MEMORY:        return "memory";        // pending updates, the batch's cells, their apply
        case LLAMA_DECODE_PHASE_GRAPH_SEARCH:  return "graph_search";  // the graph to compute: the last one or a slot's
        case LLAMA_DECODE_PHASE_GRAPH_NEW:     return "graph_new";     // a slot made; a result and a scheduler reset to build in
        case LLAMA_DECODE_PHASE_BUILD_GRAPH:   return "build_graph";
        case LLAMA_DECODE_PHASE_ALLOC_GRAPH:   return "alloc_graph";
        case LLAMA_DECODE_PHASE_SET_INPUTS:    return "set_inputs";
        case LLAMA_DECODE_PHASE_GRAPH_COMPUTE: return "graph_compute";
        case LLAMA_DECODE_PHASE_OUTPUTS:       return "outputs";       // a ubatch's output reads queued
        case LLAMA_DECODE_PHASE_DECODE_TOTAL:  return "DECODE TOTAL";
        default:                               return "?";
    }
}

static bool llama_time_decode() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_TIME_DECODE");
        return env != nullptr && atoi(env) == 1;
    }();
    return enabled;
}

// An RAII accumulator. Nested phases are fine: each one charges only its own bracket, and DECODE_TOTAL is the
// denominator the others are read against, so whatever they do not account for is named rather than assumed.
struct llama_decode_phase_timer {
    llama_decode_phase phase;
    struct timespec    t0;
    bool               on;

    // the ledger's slot of a phase (ggml-ledger.h): every decode's phases, with no switch to set
    static int ledger_slot(llama_decode_phase p) {
        static const struct slots {
            int of[LLAMA_DECODE_PHASE_COUNT];
            slots() {
                for (int i = 0; i < LLAMA_DECODE_PHASE_COUNT; i++) {
                    of[i] = i == LLAMA_DECODE_PHASE_DECODE_TOTAL
                        ? ggml_ledger_slot("decode.total")
                        : ggml_ledger_slot_of("decode", llama_decode_phase_name((llama_decode_phase) i));
                }
            }
        } s;
        return s.of[p];
    }

    llama_decode_phase_timer(llama_decode_phase p) : phase(p), on(llama_time_decode() || ggml_ledger_on()) {
        if (on) {
            clock_gettime(CLOCK_MONOTONIC, &t0);
        }
    }

    ~llama_decode_phase_timer() {
        stop();
    }

    // ends the phase before the timer's scope does
    void stop() {
        if (!on) {
            return;
        }
        on = false;
        struct timespec t1;
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double us = (t1.tv_sec - t0.tv_sec)*1e6 + (t1.tv_nsec - t0.tv_nsec)/1e3;
        ggml_ledger_add(ledger_slot(phase), (int64_t) us);
        if (!llama_time_decode()) {
            return;
        }
        static double sum[LLAMA_DECODE_PHASE_COUNT] = {};
        static int    cnt[LLAMA_DECODE_PHASE_COUNT] = {};
        sum[phase] += us;
        cnt[phase] += 1;
        if (phase == LLAMA_DECODE_PHASE_DECODE_TOTAL && cnt[phase] % 64 == 0) {
            // straight to stderr: llama-bench installs a log callback that drops INFO and WARN
            const double tot = sum[LLAMA_DECODE_PHASE_DECODE_TOTAL] / cnt[LLAMA_DECODE_PHASE_DECODE_TOTAL];
            fprintf(stderr, "decode host phases over %d calls, mean us a call:\n", cnt[phase]);
            double named = 0;
            for (int i = 0; i < LLAMA_DECODE_PHASE_COUNT; i++) {
                if (cnt[i] == 0) {
                    continue;
                }
                const double mean = sum[i] / cnt[i];
                if (i != LLAMA_DECODE_PHASE_DECODE_TOTAL) {
                    named += mean * cnt[i] / cnt[LLAMA_DECODE_PHASE_DECODE_TOTAL];
                }
                fprintf(stderr, "    %-14s %9.1f us  %5.1f %% of decode   (%d calls)\n",
                        llama_decode_phase_name((llama_decode_phase) i), mean,
                        tot > 0 ? 100.0*mean*cnt[i]/cnt[LLAMA_DECODE_PHASE_DECODE_TOTAL]/tot : 0.0, cnt[i]);
            }
            fprintf(stderr, "    %-14s %9.1f us  %5.1f %% of decode   <-- in decode but in none of the phases above\n",
                    "unattributed", tot - named, tot > 0 ? 100.0*(tot - named)/tot : 0.0);
        }
    }
};

// The ledger's memory by owner (ggml-ledger.h): what a context holds on each device for its model's weights, for its
// own state (the KV cache and recurrent state) and for compute buffers, read on the decoding thread every five
// seconds at most. Contexts are numbered in the order they first decode: a server's target first, then its draft.
static void llama_ledger_memory(const llama_context * ctx) {
    if (!ggml_ledger_on()) {
        return;
    }
    static std::mutex mutex;
    static std::unordered_map<const llama_context *, std::pair<int, int64_t>> seen;
    const int64_t now = ggml_time_us();
    int id = 0;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        const auto it = seen.try_emplace(ctx, (int) seen.size(), now - 10'000'000).first;
        // the first eight contexts of a process: a server has a target and a draft, and a process that makes
        // contexts without end would otherwise fill the ledger with their names
        if (it->second.first >= 8 || now - it->second.second < 5'000'000) {
            return;
        }
        it->second.second = now;
        id = it->second.first;
    }
    const std::string base = "mem.ctx" + std::to_string(id) + ".";
    for (const auto & [buft, mb] : llama_get_memory_breakdown(ctx)) {
        const char * name = ggml_backend_buft_name(buft);
        ggml_ledger_set(ggml_ledger_slot_of((base + "model_mib").c_str(), name), (int64_t) (mb.model >> 20));
        ggml_ledger_set(ggml_ledger_slot_of((base + "context_mib").c_str(), name), (int64_t) (mb.context >> 20));
        ggml_ledger_set(ggml_ledger_slot_of((base + "compute_mib").c_str(), name), (int64_t) (mb.compute >> 20));
    }
}

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (const ggml_tensor * cached = moe_cache ? moe_cache->get_experts(w) : nullptr) {
            forward.emplace(cached, t);
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

// LLAMA_LOOP_DIAG=1, a diagnostic off by default: the loop graph's loop_diag_* statistics (models/inkling2.cpp), printed
// as they are computed, one line per tensor with each statistic's mean over the ubatch's rows
static bool llama_loop_diag() {
    static const bool on = ggml_env_switch("LLAMA_LOOP_DIAG");
    return on;
}

static bool llama_loop_diag_eval(ggml_tensor * t, bool ask, void *) {
    const bool ours = strncmp(t->name, "loop_diag_", 10) == 0;
    if (ask || !ours) {
        return ask ? ours : true;
    }
    std::vector<float> data(ggml_nelements(t));
    ggml_backend_tensor_get(t, data.data(), 0, data.size()*sizeof(float));
    const int64_t n = t->ne[0], rows = ggml_nrows(t);
    double mean[4] = {};
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t i = 0; i < n && i < 4; ++i) {
            mean[i] += data[r*n + i]/rows;
        }
    }
    int ctrl = 0, il = 0;
    char which = 0;
    if (sscanf(t->name, "loop_diag_gates_%d-%d", &ctrl, &il) == 2) {
        fprintf(stderr, "loop_diag gates il=%d ctrl=%d rows=%lld gain=%g forget=%g delta=%g cur=%g\n",
                il, ctrl, (long long) rows, mean[0], mean[1], mean[2], mean[3]);
    } else if (sscanf(t->name, "loop_diag_kv_%c-%d", &which, &il) == 2) {
        fprintf(stderr, "loop_diag kv il=%d t=%c rows=%lld cos_p1=%g cos_prev=%g rel_p1=%g\n",
                il, which, (long long) rows, mean[0], mean[1], mean[2]);
    }
    return true;
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_rel_pos_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_REL_POS,
    /*.name             =*/ "Flash Attention with relative position bias",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_inkling2_layer_probe = {
    /*.op               =*/ LLM_FUSED_OP_INKLING2_LAYER,
    /*.name             =*/ "fused Inkling 2 layer ops",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_inkling2_conv_probe = {
    /*.op               =*/ LLM_FUSED_OP_INKLING2_CONV,
    /*.name             =*/ "fused Inkling 2 short convolution",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_inkling2_loop_control_probe = {
    /*.op               =*/ LLM_FUSED_OP_INKLING2_LOOP_CONTROL,
    /*.name             =*/ "fused Inkling 2 Loop controller",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_lid_probe = {
    /*.op               =*/ LLM_FUSED_OP_LIGHTNING_INDEXER,
    /*.name             =*/ "Lightning Indexer",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_weights_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_WEIGHTS,
    /*.name             =*/ "fused DeepSeek V4 HC weights",
    /*.n_tokens_per_seq =*/ 1,
};

// the target's next-token hidden rows in its output device's memory (on every card under -sm tensor), where its MTP head
// reads them (llama_set_nextn_source). Two halves, so that the target writes a batch while the head still reads the one
// before; each half holds a batch by batch index, then n_carry rows for the head's carry rows
struct llama_nextn_store {
    ggml_context_ptr        ctx;
    std::vector<ggml_context_ptr> copy_ctx;
    std::vector<bool>             copy_used;
    ggml_backend_buffer_ptr buf;
    ggml_tensor *           t   = nullptr; // F32 [n_embd, 2*(n_batch + n_carry)], "mtp_h_store"
    ggml_backend_dev_t      dev = nullptr;

    int64_t  n_embd   = 0;
    int64_t  n_batch  = 0;
    int64_t  n_carry  = 0;
    int64_t  n_host   = 0;
    int32_t  n_keep   = 0;
    uint32_t n_devices = 1;
    std::vector<uint32_t> owners;
    std::vector<float> carry;
    uint32_t min_rows = 64; // env: LLAMA_MTP_DEVICE_H_MIN_ROWS

    int     half   = 1; // the half the target wrote last
    int32_t n_rows = 0; // the rows the target's last decode wrote there, 0 when it did not write the store

    // the head finished reading a half; with no events, the target synchronizes the head instead
    ggml_backend_event_t read_done[2]    = { nullptr, nullptr };
    bool                 read_pending[2] = { false, false };
    llama_context *      reader          = nullptr;

    // One event covers all retained copies; each sequence keeps its own view arena.
    ggml_backend_event_t copy_done    = nullptr;
    bool                 copy_pending = false;

    int64_t base(int h) const { return h*(n_batch + n_carry); }
    int64_t row(int h, int64_t batch_row) const {
        GGML_ASSERT(batch_row >= 0 && batch_row < n_batch);
        const uint32_t owner = n_devices > 1 ? owners[h*n_batch + batch_row] : 0;
        GGML_ASSERT(owner < n_devices);
        return owner*2*(n_batch + n_carry) + base(h) + batch_row;
    }

    int32_t ref(llama_seq_id seq, int32_t i) const {
        if (!n_keep || seq < -1 || seq >= n_host || i < 0 || i >= n_keep) { return 0; }
        return -(int32_t) (n_host + 1 + (seq < 0 ? 0 : 1 + seq*n_keep + i));
    }

    int64_t kept(int32_t ref) const {
        const int64_t c = -int64_t(ref) - 1;
        if (!n_keep || c <= n_host || c >= n_carry) { return -1; }
        const int64_t seq = (c - n_host - 1)/n_keep;
        return (seq % n_devices)*2*(n_batch + n_carry) + n_batch + c;
    }

    void wait_read(int h) {
        if (!read_pending[h]) {
            return;
        }
        read_pending[h] = false;
        if (read_done[h]) {
            ggml_backend_event_synchronize(read_done[h]);
        } else if (reader) {
            reader->synchronize();
        }
    }

    void wait_copy() {
        if (!copy_pending) {
            return;
        }
        ggml_backend_event_synchronize(copy_done);
        copy_pending = false;
        std::fill(copy_used.begin(), copy_used.end(), false);
    }

    void wait_copy(ggml_backend_t backend) const {
        if (copy_pending) {
            ggml_backend_event_wait(backend, copy_done);
        }
    }

    ~llama_nextn_store() {
        wait_copy();
        wait_read(0);
        wait_read(1);
        for (auto * e : read_done) {
            if (e) {
                ggml_backend_event_free(e);
            }
        }
        if (copy_done) {
            ggml_backend_event_free(copy_done);
        }
    }
};

namespace {

enum class graph_build_route {
    kept_slot, main_ineligible, main_shared_no_fit, main_no_slot,
    main_slot_limit, main_alloc_failed, main_private_buffer, error, count,
};

enum class graph_lane { inkling_target, dspark_feed, dspark_draft, other, count };
enum class graph_shape { prompt_single, prompt_128, prompt_other, verify_1, verify_8, verify_short, feed_full, feed_tail, count };

constexpr const char * graph_lanes[] = { "inkling_target", "dspark_feed", "dspark_draft", "other" };
constexpr const char * graph_shapes[] = {
    "prompt_single", "prompt_128", "prompt_other", "verify_1", "verify_8", "verify_short", "feed_full", "feed_tail",
};
constexpr const char * graph_routes[] = {
    "kept_slot", "main_ineligible", "main_shared_no_fit", "main_no_slot",
    "main_slot_limit", "main_alloc_failed", "main_private_buffer", "error",
};
static_assert(std::size(graph_lanes) == size_t(graph_lane::count));
static_assert(std::size(graph_shapes) == size_t(graph_shape::count));
static_assert(std::size(graph_routes) == size_t(graph_build_route::count));

graph_lane graph_get_lane(const llama_model & model, const llm_graph_params & params) {
    if (llama_model_is_inkling_draft(model)) {
        return params.n_outputs == 0 ? graph_lane::dspark_feed : graph_lane::dspark_draft;
    }
    return model.arch == LLM_ARCH_INKLING2 ? graph_lane::inkling_target : graph_lane::other;
}

graph_shape graph_get_shape(graph_lane lane, const llm_graph_params & params, uint32_t n_ubatch) {
    const auto & ub = params.ubatch;
    if (lane == graph_lane::dspark_feed) {
        return ub.n_tokens == n_ubatch ? graph_shape::feed_full : graph_shape::feed_tail;
    }
    const uint32_t width = ub.equal_seqs() ? ub.n_seq_tokens : 0;
    if (width == 1) { return graph_shape::verify_1; }
    if (width == 8 && params.n_outputs == ub.n_tokens) { return graph_shape::verify_8; }
    if (width > 1 && width <= 8 && params.n_outputs == ub.n_tokens) { return graph_shape::verify_short; }
    if (ub.n_seqs == 1) { return graph_shape::prompt_single; }
    return width == 128 ? graph_shape::prompt_128 : graph_shape::prompt_other;
}

bool graph_is_live_variant(graph_miss_reason reason) {
    switch (reason) {
        case graph_miss_reason::kv_extent_base:
        case graph_miss_reason::kv_extent_swa:
        case graph_miss_reason::mask_layout:
        case graph_miss_reason::inkling_mask_kind:
        case graph_miss_reason::kv_runs:
        case graph_miss_reason::prune_layout:
        case graph_miss_reason::tau_mode:
        case graph_miss_reason::draft_output_layout:
            return true;
        default:
            return false;
    }
}

struct graph_ledger_slots {
    struct shape_slots {
        int reason[size_t(graph_miss_reason::count)];
        int route[size_t(graph_build_route::count)];
    };
    shape_slots slots[size_t(graph_lane::count)][size_t(graph_shape::count)];
    int legacy[3];

    graph_ledger_slots() {
        legacy[0] = ggml_ledger_slot("graph.kept.miss.refused");
        legacy[1] = ggml_ledger_slot("graph.kept.miss.no_shape");
        legacy[2] = ggml_ledger_slot("graph.kept.miss.main");
        for (size_t lane = 0; lane < std::size(graph_lanes); ++lane) {
            for (size_t fam = 0; fam < std::size(graph_shapes); ++fam) {
                auto & entry = slots[lane][fam];
                const bool feed = lane == size_t(graph_lane::dspark_feed);
                if (feed != (fam >= size_t(graph_shape::feed_full))) {
                    std::fill_n(entry.reason, std::size(entry.reason), -1);
                    std::fill_n(entry.route, std::size(entry.route), -1);
                    continue;
                }
                const std::string suffix = std::string(graph_lanes[lane]) + "." + graph_shapes[fam] + ".";
                for (size_t r = 0; r < std::size(entry.reason); ++r) {
                    entry.reason[r] = ggml_ledger_slot_of("graph.kept.reason", (suffix + graph_miss_reason_name(graph_miss_reason(r))).c_str());
                }
                for (size_t r = 0; r < std::size(entry.route); ++r) {
                    entry.route[r] = ggml_ledger_slot_of("graph.build.route", (suffix + graph_routes[r]).c_str());
                }
            }
        }
    }
};

const graph_ledger_slots * graph_ledger() {
    static const std::unique_ptr<graph_ledger_slots> slots = ggml_ledger_on() ? std::make_unique<graph_ledger_slots>() : nullptr;
    return slots.get();
}

} // namespace

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(), model.n_seq_devices(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    graph_ledger();

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    cparams.n_seq_devices = model.n_seq_devices();
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    cparams.n_swa_mtp = params.n_swa_mtp;

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;
    cparams.logits_gather           = model.split_mode() == LLAMA_SPLIT_MODE_TENSOR;
    cparams.n_logits_parts          = cparams.logits_gather ? std::max<int32_t>(1, (int32_t) model.get_split_state_ud.n_devices) : 1;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev = false;
    cparams.embeddings_nextn_dev     = false;
    cparams.ctx_state_src            = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_lid = true;
    cparams.auto_flid = false;

    {
        // the fused kernel sums heads in a different order, so a near-tied top-k can differ
        const char * LLAMA_FUSED_LID_DISABLE = getenv("LLAMA_FUSED_LID_DISABLE");
        if (LLAMA_FUSED_LID_DISABLE && atoi(LLAMA_FUSED_LID_DISABLE) != 0) {
            cparams.fused_lid = false;
            cparams.auto_flid = false;
        }
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    // LLAMA_FUSED_HC_WEIGHTS_LEGACY=1: the pre and post weights as their elementwise ops and the comb as its own op
    cparams.fused_dsv4_hc_weights = !ggml_env_switch("LLAMA_FUSED_HC_WEIGHTS_LEGACY");
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;
    if (model.split_mode() == LLAMA_SPLIT_MODE_DATA && (cparams.kv_unified || !params.offload_kqv || !cparams.flash_attn)) {
        throw std::runtime_error("data parallelism requires non-unified KV, KV offload and flash attention");
    }
    cparams.attn_mask_bits = params.attn_mask_bits;

    if (cparams.attn_mask_bits && hparams.use_alibi) {
        throw std::runtime_error("attn_mask_bits: a bit-packed attention mask cannot carry ALiBi slopes");
    }

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        // Upstream's attention over each sequence's own cells of a unified cache (ggml_flash_attn_ext_rows) is opt-in
        // here, LLAMA_KV_ROWS=1: CUDA reads K/V through the row lists on its f16 kernel only, so with it the fork's
        // paths for a unified cache do not run (quantized K/V read in place, the mask's live-tile range and scan)
        if (!ggml_env_switch("LLAMA_KV_ROWS_DISABLE")) {
            cparams.auto_fkvr = cparams.kv_unified && ggml_env_switch("LLAMA_KV_ROWS");
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }

        // Inkling 2 adds its relative position bias inside the attention kernel, from the bias table and the positions of
        // the queries and the cache cells. LLAMA_INKLING2_REL_POS_LEGACY=1 builds the bias of every cell on the host graph
        // and adds it to the mask instead (the oracle the tests compare against)
        cparams.fused_rel_pos = false;
        cparams.auto_frel     = (model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP) && !ggml_env_switch("LLAMA_INKLING2_REL_POS_LEGACY");
        // a drafted step's rows of a sequence read each cell once together, and its mask is classed by its sequences;
        // LLAMA_INKLING2_REL_GROUP_LEGACY=1: each row reads its cells alone, and a drafted step's mask is dense
        cparams.rel_query_group = !ggml_env_switch("LLAMA_INKLING2_REL_GROUP_LEGACY");
        // a decode step of any row count reads only its rows' cells; LLAMA_INKLING2_DECODE_CLASS_LEGACY=1: fewer than 8
        // rows, a drafted step with a long sequence and a low mean outside LLAMA_INKLING2_MEAN_ROWS are dense
        cparams.rel_decode_rows = !ggml_env_switch("LLAMA_INKLING2_DECODE_CLASS_LEGACY");
        // its residual depth mix, norm clips and output gate run as one op each; LLAMA_INKLING2_FUSE_LEGACY=1 builds them
        // from elementwise ops
        cparams.fused_inkling2 = false;
        // and each short convolution as one op; LLAMA_INKLING2_CONV_LEGACY=1 builds it from ssm_conv and elementwise ops
        cparams.fused_inkling2_conv = false;
        cparams.auto_fconv = (model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP) && !ggml_env_switch("LLAMA_INKLING2_CONV_LEGACY");
        cparams.auto_finkling2 = (model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP) && !ggml_env_switch("LLAMA_INKLING2_FUSE_LEGACY");
        // the loop's controllers run as one op each; LLAMA_INKLING2_LOOP_CONTROL_LEGACY=1 builds them from norms, three
        // matrix products, tanh and elementwise ops
        cparams.fused_inkling2_loop_control = false;
        cparams.auto_floopctl = model.arch == LLM_ARCH_INKLING2_LOOP && !ggml_env_switch("LLAMA_INKLING2_LOOP_CONTROL_LEGACY");
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        graph_reuse_disable = ggml_env_switch("LLAMA_GRAPH_REUSE_DISABLE");

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    // LLAMA_KV_SEQ_CELLS=N: a sequence of a shared pool holds N cells at most. A shared pool's sequence may otherwise take
    // every cell, and the graph reserved at load sizes a pooled indexer's scores for that: three tensors of pools x rows
    // a layer's turn (the scores, their copy with the dump pools, the bias), 10 bytes a pool a row. At -ub 2048 that is
    // 2.5 GiB of a card's compute buffer at 524,288 cells and 28.8 GiB at 6,029,312, for the target and again for the
    // MTP head, which is why the pool 23 sessions of 262,144 need did not load on four RTX PRO 6000 (Nov 9, 2026). With
    // the limit n_ctx_seq() answers N, so a server's slots end there, and the reserve is sized for the steps such slots
    // make: sequences of N positions at most, each in a stream of pool maps of its own (llama_kpool_n_pools_reserve).
    // It is then no longer the worst case. Nothing here refuses a sequence that passes N, and a step of the packed maps
    // (a server's `n` > 1 completions share their prompt's cells) scores every sequence's pools in one stream: a graph
    // larger than the reserve is allocated when it comes, the context's kept graphs are evicted for the room, and the
    // decode returns -2 when the device has none
    if (cparams.kv_unified) {
        const int64_t val = ggml_env_int("LLAMA_KV_SEQ_CELLS");

        if (val > 0 && (uint64_t) val < cparams.n_ctx) {
            cparams.n_seq_cells = GGML_PAD((uint32_t) val, 256);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    if (cparams.n_seq_cells > 0) {
        LLAMA_LOG_INFO("%s: n_seq_cells           = %u\n", __func__, cparams.n_seq_cells);
    }
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: attn_mask_bits        = %s\n",   __func__, cparams.attn_mask_bits ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(max_nodes);
        }
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.type_s    =*/ params.type_s,
            /*.type_idx  =*/ params.type_idx,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.n_swa_mtp =*/ cparams.n_swa_mtp,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
            /*.type_k_swa =*/ params.type_k_swa == GGML_TYPE_COUNT ? params.type_k : params.type_k_swa,
            /*.type_v_swa =*/ params.type_v_swa == GGML_TYPE_COUNT ? params.type_v : params.type_v_swa,
        };

        memory.reset(model.create_memory(params_mem, cparams));

        // an async snapshot pins the cells of its source in one table the lease book and every attention cache share
        lease_book.attach_pin_table(&snapshot_pin_table);
        if (auto * kv = dynamic_cast<llama_kv_cache *>(memory.get())) {
            kv->set_snapshot_pin_table(&snapshot_pin_table);
        } else if (auto * kv_iswa = dynamic_cast<llama_kv_cache_iswa *>(memory.get())) {
            kv_iswa->get_base()->set_snapshot_pin_table(&snapshot_pin_table);
            kv_iswa->get_swa()->set_snapshot_pin_table(&snapshot_pin_table);
        } else if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
            hyb->get_mem_attn()->set_snapshot_pin_table(&snapshot_pin_table);
        } else if (auto * hyb_iswa = dynamic_cast<llama_memory_hybrid_iswa *>(memory.get())) {
            hyb_iswa->get_mem_attn()->get_base()->set_snapshot_pin_table(&snapshot_pin_table);
            hyb_iswa->get_mem_attn()->get_swa()->set_snapshot_pin_table(&snapshot_pin_table);
        }

        if (auto * hybrid = dynamic_cast<llama_memory_hybrid_iswa *>(memory.get());
                hybrid && hybrid->get_mem_attn()->get_base()->keeps_inkling_span()) {
            balloc->set_prompt_tail(cparams.n_rs_seq + 1);
        }

        if (graph_any_seqs && !ggml_env_switch("LLAMA_INKLING2_GRAPH_SLOTS_LEGACY")) {
            if (model.arch == LLM_ARCH_INKLING2 && model.hparams.n_expert != 128 &&
                    cparams.n_rs_seq > 0 && graph_prompt_shapes) {
                const size_t verify = std::min(cparams.n_seq_max, cparams.n_ubatch / (cparams.n_rs_seq + 1));
                const uint32_t tail = std::min(cparams.n_ubatch, balloc->get_prompt_tail());
                size_t chunks = 0;
                for (uint32_t rows = cparams.n_ubatch; rows > tail; rows /= 2) {
                    ++chunks;
                }
                // Verify counts, one reply, prompt chunks, and tails with or without logits.
                graph_slots_max = std::max(graph_slots_max, verify + 1 + chunks + 2*tail);
            } else if (cparams.ctx_other && llama_model_is_inkling_draft(model)) {
                const auto * target = llama_get_model(cparams.ctx_other);
                if (target->arch == LLM_ARCH_INKLING2 && target->hparams.n_expert != 128) {
                    size_t chunks = 0;
                    for (uint32_t rows = cparams.n_ubatch; rows > 0; rows /= 2) {
                        ++chunks;
                    }
                    // One block per active count, power-of-two feed chunks, and warmup.
                    graph_slots_max = std::max(graph_slots_max, size_t(cparams.n_seq_max) + chunks + 1);
                }
            }
        }

        if (params.path_kv_mean_center != nullptr) {
            // collect every standard llama_kv_cache the memory module keeps for attention
            // layers. hybrid (recurrent + attention) models keep one for their attention
            // sublayers; SWA variants keep a base/SWA pair. bias tensors are matched by
            // model layer id, so layers absent from a given cache are simply skipped.
            std::vector<llama_kv_cache *> kvs;
            if (auto * kv = dynamic_cast<llama_kv_cache *>(memory.get())) {
                kvs.push_back(kv);
            } else if (auto * kv_iswa = dynamic_cast<llama_kv_cache_iswa *>(memory.get())) {
                kvs.push_back(kv_iswa->get_base());
                kvs.push_back(kv_iswa->get_swa());
            } else if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
                kvs.push_back(hyb->get_mem_attn());
            } else if (auto * hyb_iswa = dynamic_cast<llama_memory_hybrid_iswa *>(memory.get())) {
                kvs.push_back(hyb_iswa->get_mem_attn()->get_base());
                kvs.push_back(hyb_iswa->get_mem_attn()->get_swa());
            }
            if (kvs.empty()) {
                throw std::runtime_error("path_kv_mean_center is only supported for standard KV caches "
                        "(not recurrent-only or MLA/DSA memory types)");
            }
            for (auto * kv : kvs) {
                if (!kv->load_kv_mean_center(params.path_kv_mean_center)) {
                    throw std::runtime_error("failed to load K-cache mean-centering bias file");
                }
            }
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);
        }

        sched_reserve();

        if (!cparams.flash_attn && (ggml_is_quantized(params.type_v) || (hparams.is_swa_any() &&
                params.type_v_swa != GGML_TYPE_COUNT && ggml_is_quantized(params.type_v_swa)))) {
            throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

llama_context::~llama_context() {
    release_legacy_step_handles(/*observe_compute=*/ false);

    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    if (lease_book.total_output_active_readers() != 0) {
        // A lease the context handed out reads this buffer: its owner must drop it before the context goes.
        LLAMA_LOG_WARN("%s: destroyed with %u output reader lease(s) still held, their rows are gone\n",
                __func__, lease_book.total_output_active_readers());
    }

    if (nextn_store && nextn_store->reader == this) {
        nextn_store->reader = nullptr;
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        cparams.auto_fkvr = false;
    }

    // the fallback adds the bias of every cell to the mask; it runs over the K/V row lists, which the kernel does not
    if (cparams.auto_frel) {
        cparams.fused_rel_pos = cparams.flash_attn && !cparams.fused_kv_rows;
        resolve(llm_fused_op_flash_attn_rel_pos_probe, cparams.fused_rel_pos);
        cparams.auto_frel = false;
    }

    // a layer whose fused ops land on another device than the layer is reported and built from elementwise ops
    if (cparams.auto_finkling2) {
        cparams.fused_inkling2 = true;
        resolve(llm_fused_op_inkling2_layer_probe, cparams.fused_inkling2);
        cparams.auto_finkling2 = false;
    }

    if (cparams.auto_fconv) {
        cparams.fused_inkling2_conv = true;
        resolve(llm_fused_op_inkling2_conv_probe, cparams.fused_inkling2_conv);
        cparams.auto_fconv = false;
    }

    if (cparams.auto_floopctl) {
        cparams.fused_inkling2_loop_control = true;
        resolve(llm_fused_op_inkling2_loop_control_probe, cparams.fused_inkling2_loop_control);
        cparams.auto_floopctl = false;
    }

    if (cparams.auto_flid) {
        LLAMA_LOG_INFO("%s: resolving fused Lightning Indexer support:\n", func);
        resolve(llm_fused_op_lid_probe, cparams.fused_lid);
        cparams.auto_flid = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        // first: while it is on the graph has no comb op, and once it is off the comb probe sees the comb op
        resolve(llm_fused_op_dsv4_hc_weights_probe, cparams.fused_dsv4_hc_weights);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                continue;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    sched.reset(ggml_backend_sched_new(
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload));

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    sched_params_cur = params;
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes();
    sched_max_nodes = max_nodes;

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev_active = nullptr;

    graph_slots.clear();
    graph_reserve_check_us = -1;
    sched_res = nullptr;

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        res->set_max_nodes(max_nodes);
        res->reset();
    }

    // a scheduler that holds the shared buffers (graph_shared), or is to hold them, is made again rather than reused
    if (graph_shared || (!ggml_env_switch("LLAMA_GRAPH_BUFFER_SHARED_LEGACY") && !graph_reuse_disable && !model.no_alloc() && !cparams.pipeline_parallel)) {
        sched.reset();
    }

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    // the buffers the main scheduler and the slots' place their graphs in (graph_shared), after the schedulers that
    // held the ones before are gone
    const bool shared_legacy = ggml_env_switch("LLAMA_GRAPH_BUFFER_SHARED_LEGACY");
    const auto share_buffers = [&]() {
        graph_shared.reset();
        if (!shared_legacy && !graph_reuse_disable && !model.no_alloc() && !cparams.pipeline_parallel) {
            graph_shared.reset(ggml_gallocr_shared_new());
            ggml_backend_sched_set_shared_buffers(sched.get(), graph_shared.get());
        }
        // the graph buffers moved: device rows a consumer addressed before this are stale for the banks
        ensure_step_bank();
        if (auto tok = lease_book.acquire_cold_growth_token(LLAMA_POOL_DEVICE_BANK)) {
            lease_book.bump_device_bank_epoch_cold(*tok, 0);
            lease_book.bump_device_bank_epoch_cold(*tok, 1);
        }
    };
    share_buffers();

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    resolve_fused_ops(mctx.get(), n_seqs);

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                share_buffers();
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // bound to an MTP store: the pp graph that writes it, or reads it, too, so that no read grows the buffers
    if (nextn_store && !model.no_alloc()) {
        nextn_mode = nextn_is_target ? LLM_GRAPH_NEXTN_WRITE : LLM_GRAPH_NEXTN_READ;
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
        nextn_mode = LLM_GRAPH_NEXTN_NONE;
        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers for the MTP store");
        }
    }

    if (llama_model_is_inkling_draft(model) && n_seqs > 1 && !model.no_alloc()) {
        // Single-sequence prompt feed on DSpark can exceed the equal-sequence reservation.
        auto * gf = graph_reserve(n_tokens, 1, n_outputs_pp, mctx.get());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute single-seq draft buffers");
        }
    }

    std::vector<size_t> pp_buf_size(backend_ptrs.size(), 0);
    if (!model.no_alloc()) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            pp_buf_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
        }
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    // Size the retained decode shapes over every cache stream, including the bound MTP store path.
    std::vector<size_t> slot_buf_size(backend_ptrs.size(), 0);
    if (!graph_reuse_disable && !model.no_alloc()) {
        const std::set<uint32_t> shapes = { std::min(graph_slot_max_tokens, n_tokens), std::min(graph_slot_max_rows, n_tokens) };
        for (uint32_t rows : shapes) {
            for (const bool store : {false, true}) {
                if (store && !nextn_store) { continue; }
                nextn_mode = store ? (nextn_is_target ? LLM_GRAPH_NEXTN_WRITE : LLM_GRAPH_NEXTN_READ) : LLM_GRAPH_NEXTN_NONE;
                std::vector<size_t> sizes(backend_ptrs.size(), 0);
                graph_reserve(rows, n_seqs, std::min(rows, cparams.n_outputs_max), mctx.get(), true, sizes.data());
                for (size_t i = 0; i < sizes.size(); ++i) { slot_buf_size[i] = std::max(slot_buf_size[i], sizes[i]); }
            }
        }
        nextn_mode = LLM_GRAPH_NEXTN_NONE;
        if (llama_model_is_inkling_draft(model)) {
            // DSpark feed (embd) and full-block draft shapes share the reserved main buffers, plus float embd input margin.
            const size_t embd_margin = (size_t) n_tokens * model.hparams.n_embd_inp_enc() * sizeof(float) + 65536;
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                slot_buf_size[i] = std::max(slot_buf_size[i], pp_buf_size[i] + embd_margin);
            }
        } else if (graph_shared && (graph_prompt_kept || graph_prompt_shapes || graph_slot_mtp_seq_tokens > 0)) {
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                if (ggml_backend_sched_buffer_is_shared(sched.get(), backend_ptrs[i]) || pp_buf_size[i] > 0) {
                    slot_buf_size[i] = std::max(slot_buf_size[i], pp_buf_size[i]);
                }
            }
        }
    }
    graph_slot_buf_limit = slot_buf_size;

    // a buffer type the main scheduler's plan did not fit in one piece: the slots share one as large as their limit
    if (graph_shared) {
        for (size_t i = 0; i < backend_buft.size(); ++i) {
            size_t size = 0;
            for (size_t j = 0; j < backend_buft.size(); ++j) {
                if (backend_buft[j] == backend_buft[i]) { size = std::max(size, slot_buf_size[j]); }
            }
            ggml_gallocr_shared_set_size(graph_shared.get(), backend_buft[i], size);
        }
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // bound to an MTP store, the pp graph this context runs is the one that writes the store, or reads it. The
        // scheduler keeps the plan reserved last, and places a graph of the same nodes in it: left with the plain plan,
        // it planned every store graph again on that graph's own sizes, which can come out larger than the reservation
        if (nextn_store && !model.no_alloc()) {
            nextn_mode = nextn_is_target ? LLM_GRAPH_NEXTN_WRITE : LLM_GRAPH_NEXTN_READ;
        }
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };
        nextn_mode = LLM_GRAPH_NEXTN_NONE;

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
        if (slot_buf_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s graph slot buffer size <= %8.2f MiB, %zu slots\n", __func__,
                    ggml_backend_buft_name(buft),
                    slot_buf_size[i] / 1024.0 / 1024.0, graph_slots_max);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

void llama_context::rs_relocate(const std::vector<ggml_tensor *> & states, const std::vector<int32_t> & rows) {
    // Only the rows that change are copied: each is read through one index into a tensor of the graph's and written
    // through another, and all are read before any is written, so rows may trade places. There is one graph for each of
    // a few row counts (a move is padded to its graph's count by repeating its first row), so the backends keep what
    // they made for them (a tensor-split evaluation is replayed from its second use on) and a move of two cells does not
    // copy every cell's state
    std::vector<int32_t> src;
    std::vector<int64_t> dst;
    for (size_t r = 0; r < rows.size(); ++r) {
        if (rows[r] != (int32_t) r) {
            src.push_back(rows[r]);
            dst.push_back((int64_t) r);
        }
    }
    if (src.empty()) {
        return;
    }
    const size_t n_moved = src.size();
    size_t n_rows = rows.size();
    for (const size_t count : { (size_t) 8, (size_t) 32 }) {
        if (n_moved <= count && count < rows.size()) {
            n_rows = count;
            break;
        }
    }
    src.resize(n_rows, src[0]);
    dst.resize(n_rows, dst[0]);

    auto & graph = rs_reloc[n_rows];
    if (!graph.gf) {
        const size_t n_nodes = 4*states.size() + 8;
        const ggml_init_params params = {
            /*.mem_size   =*/ n_nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(n_nodes, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        graph.ctx.reset(ggml_init(params));
        ggml_context * ctx0 = graph.ctx.get();
        graph.gf  = ggml_new_graph_custom(ctx0, n_nodes, false);
        graph.src = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rows);
        graph.dst = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_rows);
        ggml_set_input(graph.src);
        ggml_set_input(graph.dst);
        ggml_set_name(graph.src, "rs_relocate_src");
        ggml_set_name(graph.dst, "rs_relocate_dst");
        for (ggml_tensor * state : states) {
            GGML_ASSERT((size_t) state->ne[1] == rows.size());
            ggml_tensor * moved = ggml_get_rows(ctx0, state, graph.src);
            ggml_build_forward_expand(graph.gf, ggml_set_rows(ctx0, state, moved, graph.dst));
        }
        graph.sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                n_nodes, false, cparams.op_offload));
        if (!ggml_backend_sched_alloc_graph(graph.sched.get(), graph.gf)) {
            throw std::runtime_error("failed to allocate the recurrent state relocation graph");
        }
    }
    ggml_backend_tensor_set(graph.src, src.data(), 0, src.size()*sizeof(int32_t));
    ggml_backend_tensor_set(graph.dst, dst.data(), 0, dst.size()*sizeof(int64_t));
    outputs_pending = true;
    const ggml_status status = ggml_backend_sched_graph_compute_async(graph.sched.get(), graph.gf);
    if (status != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("failed to compute the recurrent state relocation graph");
    }
    static const bool trace = ggml_env_switch("GGML_GRAPH_TRACE");
    if (trace) {
        LLAMA_LOG_INFO("graph_trace layer=llama event=rs_relocate context=%p moved=%zu rows=%zu of=%zu states=%zu\n",
            (void *) this, n_moved, n_rows, rows.size(), states.size());
    }
}

void llama_context::rs_stage(const std::vector<ggml_tensor *> & states, const std::vector<ggml_tensor *> & stages, int32_t src, uint32_t stage_row) {
    GGML_ASSERT(states.size() == stages.size() && !states.empty());

    // as rs_relocate: a row is read through an index into a tensor of the graph's and written through another, here
    // into the spare tensor's one row
    auto & graph = rs_stage_graphs[stage_row];
    if (!graph.gf) {
        const size_t n_nodes = 4*states.size() + 8;
        const ggml_init_params params = {
            /*.mem_size   =*/ n_nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(n_nodes, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        graph.ctx.reset(ggml_init(params));
        ggml_context * ctx0 = graph.ctx.get();
        graph.gf  = ggml_new_graph_custom(ctx0, n_nodes, false);
        graph.src = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        graph.dst = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, 1);
        ggml_set_input(graph.src);
        ggml_set_input(graph.dst);
        ggml_set_name(graph.src, "rs_stage_src");
        ggml_set_name(graph.dst, "rs_stage_dst");
        for (size_t i = 0; i < states.size(); ++i) {
            GGML_ASSERT(stages[i] != nullptr && stages[i]->ne[0] == states[i]->ne[0] && stages[i]->ne[1] == 1);
            ggml_tensor * row = ggml_get_rows(ctx0, states[i], graph.src);
            ggml_build_forward_expand(graph.gf, ggml_set_rows(ctx0, stages[i], row, graph.dst));
        }
        graph.sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                n_nodes, false, cparams.op_offload));
        if (!ggml_backend_sched_alloc_graph(graph.sched.get(), graph.gf)) {
            throw std::runtime_error("failed to allocate the recurrent state staging graph");
        }
    }
    const int64_t dst = 0;
    ggml_backend_tensor_set(graph.src, &src, 0, sizeof(src));
    ggml_backend_tensor_set(graph.dst, &dst, 0, sizeof(dst));
    outputs_pending = true;
    const ggml_status status = ggml_backend_sched_graph_compute_async(graph.sched.get(), graph.gf);
    if (status != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("failed to compute the recurrent state staging graph");
    }
    static const bool trace = ggml_env_switch("GGML_GRAPH_TRACE");
    if (trace) {
        LLAMA_LOG_INFO("graph_trace layer=llama event=rs_stage context=%p src=%d stage=%u states=%zu\n",
            (void *) this, src, stage_row, states.size());
    }
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());
    outputs_pending = false;

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;

    settle_step_on_sync();
}

// Internal decode status of a step the executor refused to admit: nothing was issued, the caller may offer it again.
static int step_stage_refusal_code(llama_step_error err) {
    switch (err) {
        case LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY:  return -5;
        case LLAMA_STEP_ERR_RESOURCE_BUSY:        return -6;
        case LLAMA_STEP_ERR_COLD_GROWTH_REQUIRED: return -7;
        default:                                  return -2;
    }
}

bool llama_context::output_slab_busy() const noexcept {
    return output_lease_init && lease_book.output_state(/*full_vocab=*/ true, 0) != llama_output_slab_state::free;
}

llama_step_error llama_context::release_legacy_step_handles(bool observe_compute) {
    legacy_output_lease.reset();
    llama_step_error error = LLAMA_STEP_ERR_NONE;
    // Observe the outgoing handoff before dropping its future. Downstream leases still pin its bank.
    if (observe_compute && legacy_step_future && !step_inflight_q.empty() &&
            step_inflight_q.back().id == legacy_step_future->id() && step_inflight_q.back().plan.has_device_handoff) {
        error = legacy_step_future->await_compute();
    }
    legacy_step_future.reset();
    return error;
}

void llama_context::ensure_step_events(ggml_backend_t compute_backend, ggml_backend_t readback_backend) {
    auto supports_events = [](ggml_backend_t b) -> bool {
        if (!b) {
            return false;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        if (!dev) {
            return false;
        }
        ggml_backend_dev_props props = {};
        ggml_backend_dev_get_props(dev, &props);
        return props.caps.events;
    };

    if (compute_backend != step_compute_backend) {
        ev_step_compute.reset();
        step_compute_backend = nullptr;
        if (supports_events(compute_backend)) {
            ev_step_compute.reset(ggml_backend_event_new(ggml_backend_get_device(compute_backend)));
            if (ev_step_compute) {
                step_compute_backend = compute_backend;
            }
        }
    }

    if (readback_backend != step_readback_backend) {
        ev_step_readback.reset();
        step_readback_backend = nullptr;
        if (supports_events(readback_backend)) {
            ev_step_readback.reset(ggml_backend_event_new(ggml_backend_get_device(readback_backend)));
            if (ev_step_readback) {
                step_readback_backend = readback_backend;
            }
        }
    }
}

// Freezes what a reader may see of a published step. Called after the device wrote every output row, before the step is
// published: the rows, the compact verdicts and the sampling rows are copied or pointed at storage the output slab keeps.
llama_step_host_payload llama_context::build_step_host_payload(const llama_step_plan & plan, bool freeze_rows) {
    output_reorder();
    if (!nextn_order.empty()) {
        nextn_reorder();
    }

    llama_step_host_payload payload;
    payload.n_vocab = (int32_t) model.vocab.n_tokens();
    payload.n_rows  = plan.n_outputs > 0 ? plan.n_outputs : (uint32_t) plan.rows.size();
    payload.rows    = plan.rows;

    if (logits_valid && logits.data != nullptr) {
        payload.full_logits     = logits.data;
        payload.full_logits_cap = logits.size;
    }
    if (embd.data != nullptr) {
        payload.aux_embd       = embd.data;
        payload.aux_embd_width = model.hparams.n_embd_out();
    }
    if (embd_nextn.data != nullptr) {
        payload.aux_nextn       = embd_nextn.data;
        payload.aux_nextn_width = model.hparams.n_embd_out();
    }
    if (lens_valid && lens.data != nullptr) {
        payload.aux_lens       = lens.data;
        payload.aux_lens_width = (size_t) model.vocab.n_tokens();
    }
    if ((plan.aux_flags & LLAMA_STEP_AUX_EMBD_SEQ) != 0 && !embd_seq.empty()) {
        // a pooled embedding is n_embd_out floats, a rerank score n_cls_out floats, per sequence
        payload.aux_seq_width = cparams.pooling_type == LLAMA_POOLING_TYPE_RANK
                ? (size_t) model.hparams.n_cls_out
                : (size_t) model.hparams.n_embd_out();
        for (const auto & kv : embd_seq) {
            if (kv.second.size() < payload.aux_seq_width) {
                continue;
            }
            payload.aux_seq_ids.push_back(kv.first);
            payload.aux_seq_embd.insert(payload.aux_seq_embd.end(), kv.second.begin(), kv.second.begin() + payload.aux_seq_width);
        }
    }

    if (!freeze_rows) {
        return payload;
    }

    // One sampling row per logical output row, built once here. A reader never calls back into the context.
    auto frozen = std::make_shared<std::vector<llama_sampling_row>>();
    frozen->reserve(payload.rows.size());
    for (const auto & r : payload.rows) {
        llama_sampling_row srow = {};
        srow.token = LLAMA_TOKEN_NULL;
        if (r.batch_idx >= 0) {
            const int32_t i = r.batch_idx;
            if (!get_candidates_ith(i, srow)) {
                srow = {};
                srow.token            = get_sampled_token_ith(i);
                srow.sampled_logits   = get_sampled_logits_ith(i);
                srow.sampled_probs    = get_sampled_probs_ith(i);
                srow.candidates       = get_sampled_candidates_ith(i);
                srow.n_sampled_logits = get_sampled_logits_count(i);
                srow.n_sampled_probs  = get_sampled_probs_count(i);
                srow.n_candidates     = get_sampled_candidates_count(i);
                if (!srow.sampled_logits && !srow.sampled_probs && logits_valid && logits.data != nullptr) {
                    srow.logits = get_logits_ith(i);
                }
            }
        }
        frozen->push_back(srow);
    }

    if (plan.output_kind == LLAMA_STEP_OUTPUT_COMPACT_VERIFY || plan.output_kind == LLAMA_STEP_OUTPUT_MIXED) {
        payload.compact_verdicts.reserve(payload.rows.size());
        for (size_t k = 0; k < payload.rows.size(); ++k) {
            const auto & r = payload.rows[k];
            llama_compact_verdict v;
            v.seq_id      = r.seq_id;
            v.logical_row = r.logical_row;
            if (r.row_kind == LLAMA_STEP_OUTPUT_COMPACT_VERIFY || plan.output_kind == LLAMA_STEP_OUTPUT_COMPACT_VERIFY) {
                const llama_sampling_row & srow = (*frozen)[k];
                v.target_token = srow.token != LLAMA_TOKEN_NULL
                        ? srow.token
                        : (srow.n_candidates > 0 && srow.candidates != nullptr ? srow.candidates[0] : LLAMA_TOKEN_NULL);
            }
            payload.compact_verdicts.push_back(v);
        }
    } else if (plan.output_kind == LLAMA_STEP_OUTPUT_DRAFT_PROPOSALS) {
        payload.draft_proposals.reserve(payload.rows.size());
        for (size_t k = 0; k < payload.rows.size(); ++k) {
            const auto & r = payload.rows[k];
            llama_draft_proposal_row p;
            p.seq_id      = r.seq_id;
            p.logical_row = r.logical_row;
            const llama_sampling_row & srow = (*frozen)[k];
            p.token = srow.token != LLAMA_TOKEN_NULL
                    ? srow.token
                    : (srow.n_candidates > 0 && srow.candidates != nullptr ? srow.candidates[0] : LLAMA_TOKEN_NULL);
            payload.draft_proposals.push_back(p);
        }
    }

    payload.sampling_row_reader = [frozen](uint32_t row_idx, llama_sampling_row & out) -> bool {
        if (row_idx >= frozen->size()) {
            return false;
        }
        out = (*frozen)[row_idx];
        return true;
    };

    return payload;
}

// A published step is complete on every participating rank. The compute event was recorded after the latest issued step,
// so one wait on it completes all of them; a step that has a result keeps a readback event of its own unless it shares compute.
bool llama_context::step_settle(bool with_readback, bool already_drained) {
    if (step_inflight_q.empty()) {
        return true;
    }

    bool any_failed = false;
    const auto complete_folded = [&](const step_inflight & e) {
        if (step_exec.state(e.id) == LLAMA_STEP_STATE_SUBMITTED) {
            step_exec.mark_h2d_complete(e.id);
        }
        if (step_exec.state(e.id) == LLAMA_STEP_STATE_H2D_COMPLETE) {
            step_exec.mark_compute_complete(e.id, e.n_ubatches);
        }
    };
    const auto drain_if_failed = [&](step_inflight & e) {
        const llama_step_state st = step_exec.state(e.id);
        if (st == LLAMA_STEP_STATE_FAILED || st == LLAMA_STEP_STATE_CANCELLED) {
            any_failed = true;
            llama_step_error err = LLAMA_STEP_ERR_NONE;
            if (already_drained || e.failed_synced) {
                err = step_exec.mark_drained(e.id);
            } else {
                err = drain_failed_step(e.id);
                already_drained = true;
            }
            e.failed_synced = true;
            e.drain_pending = (err == LLAMA_STEP_ERR_LEASES_ACTIVE);
        }
    };

    // 0. a failed or cancelled step still has device work behind it: drain, then the storage it bound is free
    for (auto & e : step_inflight_q) {
        drain_if_failed(e);
    }

    // 1. compute
    bool need_compute = false;
    for (const auto & e : step_inflight_q) {
        const llama_step_state st = step_exec.state(e.id);
        need_compute |= st == LLAMA_STEP_STATE_SUBMITTED || st == LLAMA_STEP_STATE_H2D_COMPLETE;
    }
    bool compute_fold_valid = false;
    llama_step_id compute_fold_id = {};
    ggml_backend_meta_event_fold compute_fold = {};
    if (need_compute) {
        const step_inflight & latest = step_inflight_q.back();
        if (!already_drained && ev_step_compute_recorded && ev_step_compute && step_compute_backend != nullptr) {
            ev_step_compute_recorded = false;
            if (ggml_backend_is_meta(step_compute_backend)) {
                const bool ok = ggml_backend_meta_event_synchronize_fold(ev_step_compute.get(), &compute_fold);
                for (const auto & e : step_inflight_q) {
                    if (e.id != latest.id) {
                        complete_folded(e);
                    }
                }
                for (uint32_t r = 0; r < compute_fold.n_ranks && r < (uint32_t) LLAMA_STEP_MAX_RANKS; ++r) {
                    const uint64_t bit = uint64_t(1) << r;
                    if ((compute_fold.expected_mask & bit) == 0) {
                        continue;
                    }
                    const bool rank_ok = ok && (compute_fold.failed_mask & bit) == 0;
                    step_exec.record_rank_enqueue(latest.id, r, compute_fold.enqueue_begin_ns[r], compute_fold.enqueue_end_ns[r]);
                    step_exec.on_rank_h2d_complete(latest.id, r, rank_ok, compute_fold.complete_ns[r]);
                    step_exec.on_rank_compute_complete(latest.id, r, rank_ok, compute_fold.complete_ns[r]);
                }
                if (ok && compute_fold.failed_mask == 0) {
                    compute_fold_valid = true;
                    compute_fold_id = latest.id;
                    for (auto & e : step_inflight_q) {
                        if (e.readback_shared) {
                            e.readback_synced = true;
                        }
                    }
                }
            } else {
                ggml_backend_event_synchronize(ev_step_compute.get());
                for (auto & e : step_inflight_q) {
                    complete_folded(e);
                    if (e.readback_shared) {
                        e.readback_synced = true;
                    }
                }
            }
        } else {
            if (sched && !already_drained) {
                ggml_backend_sched_synchronize(sched.get());
                already_drained = true;
            }
            for (const auto & e : step_inflight_q) {
                complete_folded(e);
            }
        }
        for (auto & e : step_inflight_q) {
            drain_if_failed(e);
        }
    }

    // 2. the host result of the step that has one
    if (with_readback) {
        // the accessors read the buffers as they are: nothing is pending while the rows are frozen
        outputs_pending = false;
        for (auto & e : step_inflight_q) {
            if (e.plan.output_kind == LLAMA_STEP_OUTPUT_NO_HOST ||
                    step_exec.state(e.id) != LLAMA_STEP_STATE_COMPUTE_COMPLETE) {
                continue;
            }
            if (readback_hook_for_test) {
                readback_hook_for_test(e.id);
            }
            if (step_exec.state(e.id) != LLAMA_STEP_STATE_COMPUTE_COMPLETE) {
                e.readback_evt = false;
                e.readback_synced = false;
                drain_if_failed(e);
                continue;
            }
            if (e.readback_synced) {
                if (compute_fold_valid && e.id == compute_fold_id) {
                    step_exec.bind_host_payload(e.id, build_step_host_payload(e.plan, e.freeze_rows));
                    for (uint32_t r = 0; r < compute_fold.n_ranks && r < (uint32_t) LLAMA_STEP_MAX_RANKS; ++r) {
                        const uint64_t bit = uint64_t(1) << r;
                        if ((e.plan.readback_rank_mask & bit) == 0) {
                            continue;
                        }
                        step_exec.on_rank_readback_complete(e.id, r, true, compute_fold.complete_ns[r]);
                    }
                } else {
                    step_exec.mark_readback_ready(e.id, build_step_host_payload(e.plan, e.freeze_rows));
                }
            } else if (!already_drained && e.readback_evt && ev_step_readback && step_readback_backend != nullptr) {
                if (ggml_backend_is_meta(step_readback_backend)) {
                    ggml_backend_meta_event_fold rb_fold = {};
                    const bool ok = ggml_backend_meta_event_synchronize_fold(ev_step_readback.get(), &rb_fold);
                    if (ok) {
                        step_exec.bind_host_payload(e.id, build_step_host_payload(e.plan, e.freeze_rows));
                    }
                    for (uint32_t r = 0; r < rb_fold.n_ranks && r < (uint32_t) LLAMA_STEP_MAX_RANKS; ++r) {
                        const uint64_t bit = uint64_t(1) << r;
                        if ((rb_fold.expected_mask & bit) == 0) {
                            continue;
                        }
                        const bool rank_ok = ok && (rb_fold.failed_mask & bit) == 0;
                        step_exec.on_rank_readback_complete(e.id, r, rank_ok, rb_fold.complete_ns[r]);
                    }
                } else {
                    ggml_backend_event_synchronize(ev_step_readback.get());
                    step_exec.mark_readback_ready(e.id, build_step_host_payload(e.plan, e.freeze_rows));
                }
            } else {
                if (sched && !already_drained) {
                    ggml_backend_sched_synchronize(sched.get());
                    already_drained = true;
                }
                step_exec.mark_readback_ready(e.id, build_step_host_payload(e.plan, e.freeze_rows));
            }
            e.readback_evt = false;
            e.readback_synced = false;
            drain_if_failed(e);
        }
    }

    for (auto it = step_inflight_q.begin(); it != step_inflight_q.end();) {
        const llama_step_state st = step_exec.state(it->id);
        const bool done = !it->drain_pending && (
                st == LLAMA_STEP_STATE_READBACK_READY || st == LLAMA_STEP_STATE_CONSUMED ||
                st == LLAMA_STEP_STATE_RETIRED || st == LLAMA_STEP_STATE_FAILED || st == LLAMA_STEP_STATE_CANCELLED ||
                st == LLAMA_STEP_STATE_EMPTY ||
                (it->plan.output_kind == LLAMA_STEP_OUTPUT_NO_HOST && st == LLAMA_STEP_STATE_COMPUTE_COMPLETE));
        it = done ? step_inflight_q.erase(it) : std::next(it);
    }

    bool pending_host = false;
    for (const auto & e : step_inflight_q) {
        pending_host |= !e.drain_pending && e.plan.output_kind != LLAMA_STEP_OUTPUT_NO_HOST;
    }
    if (!pending_host && with_readback) {
        outputs_pending = false;
    }
    step_exec.prune_retired(64);
    return !any_failed;
}

// Called by synchronize() once every backend is drained: every issued step is complete, whatever event was recorded.
void llama_context::settle_step_on_sync() {
    ev_step_compute_recorded = false;
    for (auto & e : step_inflight_q) {
        e.readback_evt    = false;
        e.readback_shared = false;
        e.readback_synced = false;
    }
    step_settle(true, /*already_drained=*/ true);

    // Legacy C-ABI adapter: the latest result is held by one counted lease until the next decode, so raw output
    // pointers stay valid exactly as long as they used to.
    if (legacy_step_future.has_value() && legacy_step_future->valid() && !legacy_step_future->is_no_host() &&
            legacy_step_future->state() == LLAMA_STEP_STATE_READBACK_READY) {
        auto leased = legacy_step_future->await_host();
        if (leased.ok()) {
            legacy_output_lease = std::move(leased.value());
        }
        legacy_step_future.reset();
    }
}

bool llama_context::finish_step_events() {
    return step_settle(true);
}

bool llama_context::finish_step_compute() {
    return step_settle(false);
}

void llama_context::retire_drained_failed_steps() {
    for (auto it = step_inflight_q.begin(); it != step_inflight_q.end();) {
        if (it->drain_pending && it->failed_synced && step_exec.mark_drained(it->id) == LLAMA_STEP_ERR_NONE) {
            it = step_inflight_q.erase(it);
        } else {
            ++it;
        }
    }
}

// The output storage is free for the next step that writes host results, or the step is refused before it is issued.
// A result somebody still owns (a held reader, or a future that has not claimed or dropped it) is never waited for. One
// that was dropped is finished on this (execution) side, then its storage is free.
bool llama_context::reconcile_output_slab() {
    retire_drained_failed_steps();
    if (!output_lease_init) {
        return true;
    }
    if (lease_book.output_state(/*full_vocab=*/ true, 0) == llama_output_slab_state::free) {
        return true;
    }
    if (lease_book.output_has_active_readers(/*full_vocab=*/ true, 0)) {
        return false;
    }
    for (const auto & e : step_inflight_q) {
        if (step_exec.result_wanted(e.id)) {
            return false;
        }
    }
    if (!step_inflight_q.empty()) {
        step_settle(true);
    }
    return lease_book.output_state(/*full_vocab=*/ true, 0) == llama_output_slab_state::free;
}

// The output buffer was (re)allocated: the book tracks it as one full-vocabulary slab, grown at this safe boundary only.
bool llama_context::ensure_output_slab(size_t bytes, uint32_t rows, bool pinned) {
    auto tok = lease_book.acquire_cold_growth_token(LLAMA_POOL_OUTPUT);
    if (!tok) {
        return false;
    }
    const size_t   tracked_bytes = std::max<size_t>(bytes, 1);
    const uint32_t tracked_rows  = std::max<uint32_t>(rows, 1);
    output_slab_rows             = tracked_rows;
    llama_pinned_budget b = lease_book.pinned_budget();
    if (pinned && !b.can_commit(tracked_bytes)) {
        b.pin_limit_bytes = b.total_pinned_bytes() + tracked_bytes;
        lease_book.set_pinned_budget_cold(*tok, b);
    }
    if (!output_lease_init) {
        output_lease_init = lease_book.add_output_slab_cold(*tok, /*full_vocab=*/ true, tracked_bytes, tracked_rows, pinned);
        return output_lease_init;
    }
    return lease_book.resize_output_slab_cold(*tok, /*full_vocab=*/ true, 0, tracked_bytes, tracked_rows);
}

// One device bank guards the rows a device consumer (the DSpark feature ring) reads from the step that produced them.
void llama_context::ensure_step_bank() {
    if (device_bank_init) {
        return;
    }
    if (auto tok = lease_book.acquire_cold_growth_token(LLAMA_POOL_DEVICE_BANK)) {
        // two banks: the next handoff step is admitted while the consumer of the previous one still pins its bank
        device_bank_init = lease_book.add_device_bank_cold(*tok, 1, 1, 1) && lease_book.add_device_bank_cold(*tok, 1, 1, 1);
    }
}

// The step failed after (part of) it reached the devices: drain them, then the storage it bound is free again.
llama_step_error llama_context::drain_failed_step(llama_step_id id) {
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
    }
    return step_exec.mark_drained(id);
}

void llama_context::fail_step_for_test(llama_step_id id) {
    step_exec.fail_step(id, LLAMA_STEP_STAGE_READBACK, LLAMA_STEP_ERR_BACKEND_ERROR,
            LLAMA_STEP_RECOVERY_RETRYABLE, -3);
}

llama_step_result<llama_step_future> llama_context::decode_async_step(const llama_batch_ext & batch_inp, uint64_t trace_key) {
    using res_t = llama_step_result<llama_step_future>;
    llama_step_future fut;
    bool issued = false;
    const int rc = decode_impl(batch_inp, trace_key, &fut, &issued);
    if (rc == 0) {
        return res_t::success(std::move(fut));
    }
    if (issued) {
        return res_t::failure(LLAMA_STEP_ERR_BACKEND_ERROR, rc, true);
    }
    switch (rc) {
        case -5: return res_t::failure(LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY, rc, false);
        case -6:
        case  1: return res_t::failure(LLAMA_STEP_ERR_RESOURCE_BUSY, rc, false);
        case -7: return res_t::failure(LLAMA_STEP_ERR_COLD_GROWTH_REQUIRED, rc, false);
        case -1: return res_t::failure(LLAMA_STEP_ERR_INVALID_PLAN, rc, false);
        default: return res_t::failure(LLAMA_STEP_ERR_BACKEND_ERROR, rc, false);
    }
}

llama_step_result<llama_step_future> llama_context::encode_async_step(const llama_batch_ext & batch_inp, uint64_t trace_key) {
    using res_t = llama_step_result<llama_step_future>;
    llama_step_future fut;
    bool issued = false;
    const int rc = encode_impl(batch_inp, trace_key, &fut, &issued);
    if (rc == 0) {
        return res_t::success(std::move(fut));
    }
    if (issued) {
        return res_t::failure(LLAMA_STEP_ERR_BACKEND_ERROR, rc, true);
    }
    switch (rc) {
        case -5: return res_t::failure(LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY, rc, false);
        case -6: return res_t::failure(LLAMA_STEP_ERR_RESOURCE_BUSY, rc, false);
        case -7: return res_t::failure(LLAMA_STEP_ERR_COLD_GROWTH_REQUIRED, rc, false);
        case -1: return res_t::failure(LLAMA_STEP_ERR_INVALID_PLAN, rc, false);
        default: return res_t::failure(LLAMA_STEP_ERR_BACKEND_ERROR, rc, false);
    }
}

llama_step_result<llama_device_handoff_lease> llama_context::acquire_last_step_device_handoff(
        llama_seq_id seq_id,
        int32_t      first_row,
        int32_t      n_rows,
        int64_t      ring_dst_row,
        uint64_t     ring_generation) {
    if (!last_submitted_step.valid()) {
        return llama_step_result<llama_device_handoff_lease>::failure(LLAMA_STEP_ERR_NOT_FOUND);
    }
    ggml_backend_event_t dep = nullptr;
    if (ev_h_nextn_written_recorded && ev_h_nextn_written) {
        dep = ev_h_nextn_written.get();
    } else if (ev_layer_inp_written) {
        dep = ev_layer_inp_written.get();
    }
    return step_exec.acquire_device_handoff(
            last_submitted_step, seq_id, first_row, n_rows, ring_dst_row, ring_generation, dep);
}

// An accessor of a decode's outputs waits for the decode, once. Each call used to synchronize every backend: on the
// tensor split's four cards a cudaStreamSynchronize a card for every row a sampler read, about 505 a step of 23
// sessions with nothing queued (four RTX PRO 6000, Nov 11, 2026).
void llama_context::synchronize_outputs() {
    if (outputs_pending) {
        synchronize();
    }
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_seq_cells > 0 ? std::min(cparams.n_seq_cells, cparams.n_ctx_seq) : cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // an update shifts or copies rows of whichever sequences it is pending for: a save or a restore that still copies is waited for
        state_async_wait(-1);
        ++state_epoch;

        // reset the previous graph result to make sure that it won't be reused
        // TODO: change the mctx->apply() to return information if a graph reserve is needed
        //       reset the graph result only if the memory module did reset the scheduler
        graph_results_reset();

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        // the plan a context bound to an MTP store keeps is its store graph's, as in sched_reserve()
        const auto nextn_mode_prev = nextn_mode;
        if (nextn_store && !model.no_alloc()) {
            nextn_mode = nextn_is_target ? LLM_GRAPH_NEXTN_WRITE : LLM_GRAPH_NEXTN_READ;
        }
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        nextn_mode = nextn_mode_prev;
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        if ((size_t) j < cand.state.size() && cand.state[j] != candidates_info::ROW_WHOLE) {
            throw std::runtime_error("the row was read as candidates");
        }
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

void llama_context::nextn_refill() {
    if (!embd_nextn_stale) {
        return;
    }
    embd_nextn_stale = false;
    synchronize();
    const auto & st  = *nextn_store;
    const size_t row = (size_t) st.n_embd*sizeof(float);
    GGML_ASSERT((size_t) st.n_rows*st.n_embd <= embd_nextn.size);
    if (st.n_devices > 1) {
        for (int32_t i = 0; i < st.n_rows; ++i) {
            ggml_backend_tensor_get(st.t, embd_nextn.data + i*st.n_embd, st.row(st.half, i)*row, row);
        }
    } else {
        ggml_backend_tensor_get(st.t, embd_nextn.data, st.base(st.half)*row, st.n_rows*row);
    }
    n_nextn_to_host += st.n_rows;
}

float * llama_context::get_embeddings_nextn() {
    nextn_refill();
    output_reorder();
    nextn_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    nextn_refill();
    output_reorder();
    nextn_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_output_candidates(int32_t k) {
    cparams.n_out_candidates = std::max(0, std::min<int32_t>(k, model.vocab.n_tokens()));
}

void llama_context::set_seq_candidates(llama_seq_id seq_id, bool enable) {
    if (enable) {
        cand.seqs[seq_id] = candidates_info::SEQ_TOP_K;
    } else {
        cand.seqs.erase(seq_id);
    }
    cand.draw.erase(seq_id);
    cand.skip.erase(seq_id);
}

void llama_context::set_output_skip(int32_t n) {
    cparams.n_out_skip = std::max(0, std::min<int32_t>(n, model.vocab.n_tokens()));
}

void llama_context::set_seq_greedy_skip(llama_seq_id seq_id, const llama_token * ids, int32_t n_ids) {
    cand.skip[seq_id].assign(ids, ids + std::max(0, n_ids));
}

bool llama_context::cand_greedy(llama_seq_id seq_id) const {
    const auto it = cand.seqs.find(seq_id);
    if (it == cand.seqs.end() ||
            (it->second != candidates_info::SEQ_GREEDY && it->second != candidates_info::SEQ_GREEDY_TOP_K)) {
        return false;
    }
    if (cparams.n_out_skip <= 0) {
        return true;
    }
    const auto skip = cand.skip.find(seq_id);
    return skip != cand.skip.end() && skip->second.size() <= (size_t) cparams.n_out_skip;
}

bool llama_context::supports_seq_greedy_candidates() const {
    const float cap = model.hparams.f_final_logit_softcapping;
    return model.arch == LLM_ARCH_INKLING2 && cparams.n_logits_parts > 1 && !cparams.embeddings &&
            cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP && cap > 0.0f && std::isfinite(cap);
}

bool llama_context::set_seq_greedy_candidates(llama_seq_id seq_id, bool top_k_fallback) {
    if (!supports_seq_greedy_candidates()) {
        return false;
    }
    cand.seqs[seq_id] = top_k_fallback ? candidates_info::SEQ_GREEDY_TOP_K : candidates_info::SEQ_GREEDY;
    cand.draw.erase(seq_id);
    cand.skip.erase(seq_id);
    return true;
}

bool llama_context::set_seq_temp_sample(llama_seq_id seq_id, float temp, uint32_t seed) {
    static const bool legacy = ggml_env_switch("LLAMA_INKLING2_GPU_SAMPLE_LEGACY");
    if (legacy || model.arch != LLM_ARCH_INKLING2 || cparams.n_logits_parts < 1 || cparams.embeddings ||
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP || cparams.n_seq_devices > 1 ||
            !(temp >= 1e-3f && temp <= 1e3f && std::isfinite(temp))) {
        return false;
    }
    cand.seqs[seq_id] = candidates_info::SEQ_TEMP_SAMPLE;
    cand.draw[seq_id] = { 1.0f / temp, seed, 0, {} };
    cand.skip.erase(seq_id);
    return true;
}

bool llama_context::supports_seq_temp_reject() const {
    static const bool legacy = ggml_env_switch("LLAMA_SPEC_REJECT_GPU_LEGACY");
    if (legacy || model.arch != LLM_ARCH_INKLING2) {
        return false;
    }
    auto dev = model.dev_output();
    auto cuda = [](ggml_backend_dev_t d) {
        return d && strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(d)), "CUDA") == 0;
    };
    if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_META) {
        auto * backend = backend_from_dev(dev);
        if (!backend) { return false; }
        for (size_t i = 0; i < ggml_backend_meta_n_backends(backend); ++i) {
            if (!cuda(ggml_backend_get_device(ggml_backend_meta_simple_backend(backend, i)))) {
                return false;
            }
        }
        return true;
    }
    return cuda(dev);
}

void llama_context::set_seq_reject_row(llama_seq_id seq_id, llama_pos pos, llama_token draft,
        const llama_token_data * q, size_t n_q, float u_accept, float u_residual) {
    GGML_ASSERT(n_q <= (size_t) model.vocab.n_tokens() && draft >= 0 && draft < model.vocab.n_tokens());
    std::vector<llama_token_data> sorted;
    if (n_q) {
        sorted.assign(q, q + n_q);
        std::sort(sorted.begin(), sorted.end(), [](const auto & a, const auto & b) { return a.id < b.id; });
    }
    auto & desc = cand.draw.at(seq_id).proposals[pos];
    desc.resize(4 + 2*n_q);
    desc[0] = draft;
    desc[1] = (int32_t) n_q;
    memcpy(&desc[2], &u_accept, sizeof(float));
    memcpy(&desc[3], &u_residual, sizeof(float));
    for (size_t i = 0; i < n_q; ++i) {
        desc[4 + 2*i] = sorted[i].id;
        memcpy(&desc[5 + 2*i], &sorted[i].p, sizeof(float));
    }
}

void llama_context::set_seq_sample_seed(llama_seq_id seq_id, uint32_t seed) {
    const auto it = cand.draw.find(seq_id);
    if (it != cand.draw.end()) {
        it->second.proposals.clear();
        it->second.seed = seed;
        it->second.row_off = 0;
    }
}

llama_sampling_row_route llama_context::get_sampling_row_route_ith(int32_t idx) {
    output_reorder();
    const auto j = (size_t) output_resolve_row(idx);
    if (j >= cand.state.size() || cand.state[j] == candidates_info::ROW_WHOLE) {
        return logits.data ? LLAMA_SAMPLING_ROW_WHOLE : LLAMA_SAMPLING_ROW_OTHER;
    }
    switch (cand.state[j]) {
        case candidates_info::ROW_RECORDS:
        case candidates_info::ROW_CUT:
            return LLAMA_SAMPLING_ROW_TOP_K;
        case candidates_info::ROW_GREEDY_RECORDS:
        case candidates_info::ROW_CUT_GREEDY:
            return LLAMA_SAMPLING_ROW_COMPACT;
        case candidates_info::ROW_SKIP_RECORDS:
        case candidates_info::ROW_CUT_SKIP:
            return LLAMA_SAMPLING_ROW_SKIP;
        case candidates_info::ROW_REJECT_RECORDS:
        case candidates_info::ROW_CUT_REJECT:
            return LLAMA_SAMPLING_ROW_REJECT;
        case candidates_info::ROW_SAMPLE_RECORDS:
        case candidates_info::ROW_CUT_SAMPLE:
            return LLAMA_SAMPLING_ROW_SAMPLE;
        default:
            return LLAMA_SAMPLING_ROW_OTHER;
    }
}

bool llama_context::get_candidates_ith(int32_t idx, llama_sampling_row & row) {
    if (cand.state.empty()) {
        return false;
    }

    output_reorder();

    int64_t j = -1;
    try {
        j = output_resolve_row(idx);
    } catch (const std::exception &) {
        return false;
    }
    if ((size_t) j >= cand.state.size() || cand.state[j] == candidates_info::ROW_WHOLE) {
        return false;
    }

    float *       logits_row = cand.logits.data + j*cand.width;
    llama_token * ids_row    = cand.ids.data    + j*cand.width;

    if (cand.state[j] == candidates_info::ROW_SKIP_RECORDS) {
        // each part's best token outside the list, its NaN flag, then the raw logit of every listed ID it holds. The
        // chain's bias and penalties are applied to these by the sampler (llama_sampler_chain_sample_greedy_candidates)
        const uint32_t parts = (uint32_t) std::max(1, cparams.n_logits_parts);
        const uint32_t per   = cand.rec_n[j] / parts;
        const int64_t * records = cand.records.data + cand.rec_off[j];
        uint32_t n = 0;
        bool saw_nan = false;
        for (uint32_t p = 0; p < parts; ++p) {
            const int64_t * part = records + p*per;
            saw_nan |= part[1] != 0;
            for (uint32_t i = 0; i < per; ++i) {
                const uint64_t record = (uint64_t) part[i];
                if (i == 1 || (uint32_t) record == UINT32_MAX) {
                    continue;
                }
                GGML_ASSERT(n < cand.width);
                const uint32_t bits = (uint32_t) (record >> 32);
                ids_row[n] = (llama_token) (uint32_t) record;
                memcpy(&logits_row[n], &bits, sizeof(bits));
                ++n;
            }
        }
        if (saw_nan) {
            static const int nan_rows = ggml_ledger_slot("spec.compact.nan_rows");
            ggml_ledger_add(nan_rows, 1);
        }
        cand.count[j] = n;
        cand.state[j] = candidates_info::ROW_CUT_SKIP;
    }

    if (cand.state[j] == candidates_info::ROW_DSPARK_DRAW) {
        const float * draw = cand.draft_draw.data + j*(1 + 3*cand.k);
        if (draw[0] >= 0.0f) {
            // The CDF is the one the graph used to select this token.
            const float * cdf = draw + 1 + cand.k;
            for (uint32_t k = 0; k < cand.k; ++k) {
                ids_row[k] = (llama_token) draw[1 + k];
                logits_row[k] = cdf[k] - (k == 0 ? 0.0f : cdf[k - 1]);
            }
            row.token = (llama_token) draw[0];
            row.candidates = ids_row;
            row.sampled_probs = logits_row;
            row.sampled_logits = cdf + cand.k;
            row.n_candidates = row.n_sampled_probs = row.n_sampled_logits = cand.k;
            return true;
        }
        // The final proposal has no feedback consumer; it is drawn on the host.
        cand.state[j] = candidates_info::ROW_RECORDS;
    }

    if (cand.state[j] == candidates_info::ROW_RECORDS || cand.state[j] == candidates_info::ROW_DRAFT_RECORDS ||
            cand.state[j] == candidates_info::ROW_GREEDY_RECORDS || cand.state[j] == candidates_info::ROW_SAMPLE_RECORDS ||
            cand.state[j] == candidates_info::ROW_REJECT_RECORDS) {
        const bool draft  = cand.state[j] == candidates_info::ROW_DRAFT_RECORDS;
        const bool greedy = cand.state[j] == candidates_info::ROW_GREEDY_RECORDS;
        const bool reject = cand.state[j] == candidates_info::ROW_REJECT_RECORDS;
        const bool sample = reject || cand.state[j] == candidates_info::ROW_SAMPLE_RECORDS;
        // a record is a token id under its logit's bits. A key orders them as common_sampler_top_k_candidates orders a
        // whole row, by the logit and then the id: the logit's bits in the order of its value (-0 as +0, a NaN below every
        // number) over the id's complement
        bool saw_nan = false;
        auto & keys = cand.keys;
        keys.clear();

        const int64_t * records = cand.records.data + cand.rec_off[j];
        for (uint32_t i = 0; i < cand.rec_n[j]; ++i) {
            const uint64_t record = (uint64_t) records[i];
            uint32_t id = (uint32_t) record;
            if (id == UINT32_MAX) {
                continue; // no token: a device with fewer than k
            }
            if (draft) {
                GGML_ASSERT(id < model.output_draft_tokens.size());
                id = model.output_draft_tokens[id];
            }
            uint32_t bits = (uint32_t) (record >> 32);
            const bool is_nan = (bits & 0x7fffffffu) > 0x7f800000u;
            saw_nan |= is_nan;
            if (greedy && id == 0 && is_nan) {
                // Strict greedy starts on token 0 and cannot replace a NaN.
                keys.assign(1, UINT32_MAX);
                break;
            }
            if (bits == 0x80000000u) {
                bits = 0;
            }
            const uint32_t rank = is_nan ? 0 : (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
            keys.push_back((uint64_t) rank << 32 | (UINT32_MAX - id));
        }

        if (greedy && saw_nan) {
            static const int nan_rows = ggml_ledger_slot("spec.compact.nan_rows");
            ggml_ledger_add(nan_rows, 1);
        }

        if (draft) {
            // Cold tokens rank above hot NaNs and tie hot -infinity by global ID. At most k can survive.
            for (size_t i = 0; i < std::min<size_t>(cand.k, model.output_draft_cold.size()); ++i) {
                keys.push_back((uint64_t) 0x007fffffu << 32 | (UINT32_MAX - model.output_draft_cold[i]));
            }
        }

        const size_t keep = sample ? 1 : (size_t) cand.k;
        if (keys.size() > keep) {
            std::nth_element(keys.begin(), keys.begin() + keep, keys.end(), std::greater<uint64_t>());
            keys.resize(keep);
        }
        std::sort(keys.begin(), keys.end(), std::greater<uint64_t>());

        for (size_t i = 0; i < keys.size(); ++i) {
            const uint32_t rank = (uint32_t) (keys[i] >> 32);
            const uint32_t bits = rank == 0 ? 0x7fc00000u : (rank & 0x80000000u) ? rank & 0x7fffffffu : ~rank;
            ids_row[i] = (llama_token) (UINT32_MAX - (uint32_t) keys[i]);
            memcpy(&logits_row[i], &bits, sizeof(bits));
        }

        cand.count[j] = (uint32_t) keys.size();
        cand.state[j] = reject ? candidates_info::ROW_CUT_REJECT : sample ? candidates_info::ROW_CUT_SAMPLE : greedy ? candidates_info::ROW_CUT_GREEDY : candidates_info::ROW_CUT;
    }

    row.sampled_logits   = logits_row;
    row.candidates       = ids_row;
    row.n_sampled_logits = cand.count[j];
    row.n_candidates     = cand.count[j];
    row.greedy_candidates = cand.state[j] == candidates_info::ROW_CUT_GREEDY || cand.state[j] == candidates_info::ROW_CUT_SKIP;
    row.rejection_decided = cand.state[j] == candidates_info::ROW_CUT_REJECT;
    if ((row.rejection_decided || cand.state[j] == candidates_info::ROW_CUT_SAMPLE) && cand.count[j] > 0) {
        row.token = ids_row[0];
    }

    return true;
}

void llama_context::set_lens_layers(const int32_t * layers, int32_t n_layers) {
    const int32_t n_layer = (int32_t) model.hparams.n_layer();
    cparams.lens_layers.clear();
    for (int32_t k = 0; k < n_layers; ++k) {
        GGML_ASSERT(layers[k] >= 0 && layers[k] < n_layer && "lens layer out of range");
        cparams.lens_layers.push_back(layers[k]);
    }
    LLAMA_LOG_INFO("%s: %d lens layers, %u rows each (%u seqs x 1 + %u drafted)\n", __func__, n_layers, cparams.n_lens_rows(), n_seq_max(), cparams.n_rs_seq);

    // the graph gains nodes, so the worst-case reservation has to be redone
    sched_need_reserve = true;
}

void llama_context::set_lens_channels(bool enabled) {
    cparams.lens_channels = enabled;
    LLAMA_LOG_INFO("%s: lens channels %s\n", __func__, enabled ? "on (out, prev, attn, ffn per lens layer)" : "off");

    // the graph gains nodes, so the worst-case reservation has to be redone
    sched_need_reserve = true;
}

int32_t llama_context::n_lens_channels() const {
    return cparams.lens_channels ? 4 : 1;
}

float * llama_context::get_lens_ith(int32_t k, int32_t i) {
    return get_lens_channel_ith(k, 0, i);
}

float * llama_context::get_lens_channel_ith(int32_t k, int32_t channel, int32_t i) {
    output_reorder();

    if (lens.data == nullptr || !lens_valid) {
        return nullptr;
    }
    try {
        if (k < 0 || (size_t) k >= cparams.lens_layers.size()) {
            throw std::runtime_error(format("lens entry out of range [0, %zu)", cparams.lens_layers.size()));
        }
        if (channel < 0 || channel >= n_lens_channels()) {
            throw std::runtime_error(format("lens channel out of range [0, %d)", n_lens_channels()));
        }
        const int64_t j = output_resolve_row(i);
        return lens.data + (((int64_t) k * n_lens_channels() + channel) * cparams.n_lens_rows() + j) * model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid lens id %d/%d/%d, reason: %s\n", __func__, k, channel, i, err.what());
        return nullptr;
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    return model.arch == LLM_ARCH_DFLASH && layer_inp_src() != nullptr;
}

bool llama_context::supports_chunked_draft_feed() const {
    const bool ok_out = cparams.embeddings_nextn_dev ? h_nextn_dev != nullptr : !cparams.embeddings_nextn;
    const bool can_split = cparams.causal_attn ||
        (dynamic_cast<const llama_kv_cache_iswa *>(memory.get()) != nullptr &&
         llm_graph_params::is_chunked_inkling_draft_feed(model, cparams, 0, true));
    return ok_out && can_split;
}

ggml_tensor * llama_context::layer_inp_src() const {
    ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return nullptr;
    }

    // one of our backends must be able to read the buffer, e.g. not a draft on another GPU than the target output
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return src;
        }
    }

    // a target split over devices holds the rows whole on each one (llama_meta_device_get_split_state): a draft on one
    // of them reads the copy there
    for (const auto & backend : backends) {
        if (ggml_tensor * copy = ggml_backend_meta_mirrored_tensor(src, ggml_backend_get_device(backend.get()))) {
            return copy;
        }
    }

    return nullptr;
}

ggml_backend_event_t llama_context::layer_inp_read_event(ggml_backend_dev_t dev) {
    if (ev_layer_inp_read && layer_inp_read_dev == dev) {
        return ev_layer_inp_read.get();
    }
    ev_layer_inp_read_recorded = false;
    layer_inp_read_dev = dev;
    // of a split target, only the copy on dev waits for its reader
    layer_inp_read_backend = layer_inp_backend;
    if (layer_inp_backend && ggml_backend_is_meta(layer_inp_backend) && dev != layer_inp_dev_dev) {
        layer_inp_read_backend = nullptr;
        for (size_t j = 0; j < ggml_backend_meta_n_backends(layer_inp_backend); ++j) {
            ggml_backend_t simple = ggml_backend_meta_simple_backend(layer_inp_backend, j);
            if (ggml_backend_get_device(simple) == dev) {
                layer_inp_read_backend = simple;
                break;
            }
        }
    }
    ev_layer_inp_read.reset(layer_inp_read_backend ? ggml_backend_event_new(dev) : nullptr);
    return ev_layer_inp_read.get();
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();
    ++layer_inp_generation;

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();
    ev_layer_inp_read.reset();
    ev_layer_inp_read_recorded = false;
    layer_inp_read_dev     = nullptr;
    layer_inp_read_backend = nullptr;

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    auto * dev = model.dev_output();
    auto * buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = dev;

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend) {
        if (!ev_layer_inp_written) {
            ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        }
        layer_inp_read_event(layer_inp_dev_dev);
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();
    ++h_nextn_generation;

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    const int64_t n_extra_rows = model.arch == LLM_ARCH_DFLASH
            ? (int64_t) cparams.n_seq_max * (std::max<uint32_t>(1, model.hparams.dflash_block_size) + 1)
            : (int64_t) cparams.n_seq_max;
    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_out(), cparams.n_batch + n_extra_rows);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::copy_h_nextn_rows(int64_t src_row, int64_t dst_row, int64_t n_rows) {
    if (h_nextn_dev == nullptr || src_row < 0 || dst_row < 0 || n_rows < 0 ||
            src_row + n_rows > h_nextn_dev->ne[1] || dst_row + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }
    if (!ggml_backend_meta_copy_rows_async(h_nextn_backend, h_nextn_dev, h_nextn_dev, src_row, dst_row, n_rows)) {
        return false;
    }
    ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
    ev_h_nextn_written_recorded = true;
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // MTP and DSpark/DFlash graphs read state rows via llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP && model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_loop_passes(int32_t passes) {
    // the loop model validates the count against its own at the next graph build: the slots it holds, whether it was
    // trained for the count, and whether a draft is attached. A count change after cells were written leaves the later
    // slots empty (lower) or stale (higher): set it before decoding, and keep one count per sequence's life.
    if (passes < 0 || (model.arch != LLM_ARCH_INKLING2_LOOP && passes != 0)) {
        throw std::runtime_error(format("loop_passes: %d on a %s context", passes, llm_arch_name(model.arch)));
    }
    loop_passes = (uint32_t) passes;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    // a leaving sampler fits within the existing scheduler reservation; only reset graph reuse
    if (const auto it = sampling.samplers.find(seq_id); it != sampling.samplers.end() && it->second != sampler) {
        llama_sampler_backend_release(it->second);
        graph_results_reset();
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        if (graph_max_nodes() > sched_max_nodes) {
            sched_need_reserve = true;
        }

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

// whether a device the context computes on has less than graph_device_reserve free (each device of a meta backend is
// asked: one full device is enough). The answer is cached for ~100 ms across retained-slot builds/misses and
// invalidated whenever slot allocations or evictions change device memory usage.
bool llama_context::graph_devices_low() const {
    if (graph_device_reserve == 0) {
        return false;
    }
    const int64_t now = ggml_time_us();
    if (graph_reserve_check_us >= 0 && now - graph_reserve_check_us < 100000) {
        return graph_reserve_low;
    }
    const auto dev_low = [this](ggml_backend_t backend) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            return false;
        }
        size_t free  = 0;
        size_t total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        return total > 0 && free < graph_device_reserve;
    };
    bool low = false;
    for (ggml_backend_t backend : backend_ptrs) {
        if (ggml_backend_is_meta(backend)) {
            for (size_t j = 0; j < ggml_backend_meta_n_backends(backend); ++j) {
                if (dev_low(ggml_backend_meta_simple_backend(backend, j))) {
                    low = true;
                    break;
                }
            }
        } else if (dev_low(backend)) {
            low = true;
        }
        if (low) {
            break;
        }
    }
    graph_reserve_low = low;
    graph_reserve_check_us = now;
    return low;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    {
        static const int slot_rows = ggml_ledger_slot("decode.ubatch.rows");
        static const int slot_seqs = ggml_ledger_slot("decode.ubatch.seqs");
        ggml_ledger_add(slot_rows, ubatch.n_tokens);
        ggml_ledger_add(slot_seqs, ubatch.n_seqs_unq);
    }
    // Keep each ubatch's rows before its graph storage can be reused.
    mtp_index_capture();
    {
        llama_decode_phase_timer t(LLAMA_DECODE_PHASE_MEMORY);
        if (mctx && !mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
    }

    graph_clock++;
    static const bool graph_trace = ggml_env_switch("GGML_GRAPH_TRACE");

    // the graph to compute and the scheduler holding it: gf_res_prev on the context's scheduler, or a slot's
    llm_graph_result   * res      = get_gf_res_prev();
    ggml_backend_sched_t sched_gf = sched.get();
    uint64_t           * t_used   = nullptr; // the slot's last use

    llama_decode_phase_timer t_search(LLAMA_DECODE_PHASE_GRAPH_SEARCH);

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    auto gparams = graph_params(res, ubatch, mctx, gtype);

    // Custom samplers without retained input bindings can only use the graph built last.
    const auto sampling_can_retain = [this]() {
        return std::all_of(sampling.samplers.begin(), sampling.samplers.end(),
                [](const auto & entry) { return llama_sampler_backend_can_retain(entry.second); });
    };
    const bool mtp_shape = graph_slot_mtp_seq_tokens > 0 && ubatch.equal_seqs() &&
        ubatch.n_seq_tokens <= graph_slot_mtp_seq_tokens && ubatch.n_tokens <= graph_slot_max_rows;
    const bool prompt_shape = graph_prompt_shapes && ubatch.n_seqs == 1 && ubatch.n_tokens > graph_slot_max_tokens &&
        ((ubatch.n_tokens <= graph_prompt_shape_max && (ubatch.n_tokens & (ubatch.n_tokens - 1)) == 0) ||
         ubatch.n_tokens == cparams.n_ubatch);
    // Keep draft feed and block graphs in the draft context's slots, even above graph_slot_max_tokens.
    static const bool draft_slots_legacy = ggml_env_switch("LLAMA_DRAFT_GRAPH_SLOTS_LEGACY");
    const bool draft_shape = model.arch == LLM_ARCH_DFLASH && !draft_slots_legacy;
    const bool draft_feed_shape = draft_shape && gparams.is_chunked_inkling_draft_feed();

    const bool variant_target = model.arch == LLM_ARCH_INKLING2 && model.hparams.n_expert != 128;
    const bool variant_draft = llama_model_is_inkling_draft(model) && gparams.n_outputs > 0;
    const bool variant_prompt = variant_target && ubatch.n_seq_tokens == 128 && (ubatch.n_seqs == 16 || ubatch.n_seqs == 12);
    const bool variant_verify = (variant_target || variant_draft) && ubatch.n_seq_tokens == 8 &&
        (ubatch.n_seqs == 23 || ubatch.n_seqs == 22 || ubatch.n_seqs == 20) &&
        (variant_draft || gparams.n_outputs == ubatch.n_tokens);
    const bool variant_shape = graph_shared && cparams.n_seq_devices == 1 && ubatch.equal_seqs() && (variant_prompt || variant_verify);

    // a shape the slots do not take otherwise, seen before (LLAMA_GRAPH_PROMPT_KEPT): the first sighting is recorded
    bool   prompt_kept = false;
    bool   prompt_no_fit = false;
    size_t prompt_seen = 0; // its place in graph_prompt_seen
    if (graph_prompt_kept && graph_shared && !graph_reuse_disable &&
            ubatch.n_tokens > graph_slot_max_tokens && !mtp_shape && !prompt_shape && !draft_feed_shape) {
        auto seen = std::find_if(graph_prompt_seen.begin(), graph_prompt_seen.end(), [&](const graph_prompt_seen_shape & s) {
            return s.rows == ubatch.n_tokens && s.seqs == ubatch.n_seqs && s.outputs == (uint32_t) gparams.n_outputs;
        });
        if (seen != graph_prompt_seen.end()) {
            prompt_kept = !seen->no_slot;
            prompt_no_fit = seen->no_slot;
            prompt_seen = seen - graph_prompt_seen.begin();
            seen->t_seen = graph_clock;
        } else {
            const graph_prompt_seen_shape shape = { ubatch.n_tokens, ubatch.n_seqs, (uint32_t) gparams.n_outputs, graph_clock, false };
            if (graph_prompt_seen.size() < 64) {
                graph_prompt_seen.push_back(shape);
            } else {
                *std::min_element(graph_prompt_seen.begin(), graph_prompt_seen.end(),
                        [](const graph_prompt_seen_shape & a, const graph_prompt_seen_shape & b) { return a.t_seen < b.t_seen; }) = shape;
            }
        }
    }
    const bool use_slots = !graph_reuse_disable &&
        (ubatch.n_tokens <= graph_slot_max_tokens || mtp_shape || prompt_shape || prompt_kept || draft_shape) && sampling_can_retain();

    std::optional<graph_miss_reason> first_refusal;
    uint64_t refused_uid = 0;
    const auto candidate = [&](llm_graph_result * result, const llm_graph_params & params) {
        const auto refusal = result->reuse_error(params);
        if (refusal && !first_refusal) {
            first_refusal = refusal;
            if (graph_trace) {
                refused_uid = result->get_gf()->uid;
            }
        }
        return refusal;
    };
    bool reuse = false;
    size_t slot_refused = SIZE_MAX;
    size_t live_variant = SIZE_MAX;
    size_t oldest_variant = SIZE_MAX;
    size_t n_live_variants = 0;
    if (!graph_reuse_disable && gf_res_prev_active == res && res->same_shape(gparams)) {
        reuse = !candidate(res, gparams);
        if (reuse) {
            ggml_backend_sched_set_no_capture(sched_gf, res->get_gf(), false);
        }
    }
    for (size_t i = 0; !reuse && use_slots && i < graph_slots.size(); ++i) {
        auto & slot = graph_slots[i];
        if (!slot.res->same_shape(gparams)) {
            continue;
        }
        auto gparams_slot = graph_params(slot.res.get(), ubatch, mctx, gtype, slot.sched.get());
        const auto refusal = candidate(slot.res.get(), gparams_slot);
        if (!refusal) {
            res      = slot.res.get();
            sched_gf = slot.sched.get();
            t_used   = &slot.t_used;
            reuse    = true;
        } else if (variant_shape && slot.shared_variant && graph_is_live_variant(*refusal)) {
            ++n_live_variants;
            if (live_variant == SIZE_MAX || slot.t_used > graph_slots[live_variant].t_used) { live_variant = i; }
            if (oldest_variant == SIZE_MAX || slot.t_used < graph_slots[oldest_variant].t_used) { oldest_variant = i; }
        } else {
            slot_refused = i;
        }
    }
    t_search.stop();
    auto * gf = res->get_gf();

    // the parts of a build's host time, for the graph trace's build line (GGML_GRAPH_TRACE): the reserve check and
    // the slot made, the measure pass, the build, the allocation
    int64_t us_slot = 0, us_measure = 0, us_build = 0, us_alloc = 0;
    int64_t t_part = graph_trace && !reuse ? ggml_time_us() : 0;
    const auto part = [&](int64_t & us) {
        if (graph_trace) {
            const int64_t t = ggml_time_us();
            us += t - t_part;
            t_part = t;
        }
    };

    graph_lane lane = graph_lane::other;
    graph_shape family = graph_shape::prompt_other;
    graph_miss_reason miss_reason = graph_miss_reason::reuse_disabled;
    graph_build_route route = graph_build_route::main_ineligible;
    const graph_ledger_slots::shape_slots * build_slots = nullptr;
    const auto trace_build = [&](const char * event, uint64_t uid, uint64_t split_uid, double buf_mib, bool buf_shared) {
        if (graph_trace) {
            const auto * hybrid = dynamic_cast<const llama_memory_hybrid_iswa_context *>(mctx);
            const auto * kv = hybrid ? hybrid->get_attn() : dynamic_cast<const llama_kv_cache_iswa_context *>(mctx);
            LLAMA_LOG_INFO("graph_trace layer=llama event=%s context=%p result=%p uid=%" PRIu64 " parent_uid=%" PRIu64 " split_uid=%" PRIu64
                " candidate_uid=%" PRIu64 " phase=%s rows=%u seqs=%u outputs=%u rows_per_set=%u sets=%u lane=%s family=%s kv_base=%u kv_swa=%u mask_base=%d mask_swa=%d reason=%s route=%s slots=%zu slots_allowed=%d nodes=%d buf_mib=%.1f buf_shared=%d host_us=slot:%lld,measure:%lld,build:%lld,alloc:%lld\n",
                event, (void *) this, (void *) res, uid, uid, split_uid, refused_uid,
                lane == graph_lane::dspark_feed || lane == graph_lane::dspark_draft ? "dspark" :
                    cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "draft" : "target",
                ubatch.n_tokens, ubatch.n_seqs_unq, gparams.n_outputs, ubatch.n_seq_tokens, ubatch.n_seqs,
                graph_lanes[size_t(lane)], graph_shapes[size_t(family)], kv ? kv->get_base()->get_n_kv() : 0,
                kv ? kv->get_swa()->get_n_kv() : 0, res->inkling_mask[0], res->inkling_mask[1],
                reuse ? "none" : graph_miss_reason_name(miss_reason), reuse ? "none" : graph_routes[size_t(route)],
                graph_slots.size(), (int) use_slots, gf ? ggml_graph_n_nodes(gf) : 0, buf_mib, (int) buf_shared,
                (long long) us_slot, (long long) us_measure, (long long) us_build, (long long) us_alloc);
        }
    };
    const auto record_route = [&](graph_build_route actual) {
        if (build_slots) {
            ggml_ledger_add(build_slots->route[size_t(actual)], ubatch.n_tokens);
        }
    };
    const auto build_error = [&]() -> llm_graph_result * {
        route = graph_build_route::error;
        record_route(route);
        trace_build("build_error", 0, 0, 0.0, false);
        return nullptr;
    };

    if (reuse) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        // with pipeline parallelism, the previous graph_compute_async may still be running
        // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
        // that the previous compute is still reading.
        if (cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(sched_gf);
        }

        n_reused++;
    } else {
        miss_reason = first_refusal.value_or(graph_reuse_disable ? graph_miss_reason::reuse_disabled :
                use_slots ? graph_miss_reason::no_shape : graph_miss_reason::ineligible);
        const auto * ledger = graph_ledger();
        if (ledger || graph_trace) {
            lane = graph_get_lane(model, gparams);
            family = graph_get_shape(lane, gparams, cparams.n_ubatch);
        }
        if (ledger) {
            build_slots = &ledger->slots[size_t(lane)][size_t(family)];
            if (!graph_reuse_disable) {
                ggml_ledger_add(ledger->legacy[first_refusal ? 0 : use_slots ? 1 : 2], ubatch.n_tokens);
                ggml_ledger_add(build_slots->reason[size_t(miss_reason)], ubatch.n_tokens);
            }
        }
        // Each retained shape owns its scheduler and input copies. Other shapes use the main scheduler. One more is
        // retained only while the devices keep their reserve (graph_devices_low); with none retained and none to add,
        // the shape uses the main scheduler too.
        //
        // A kept prompt shape is measured before a slot is taken for it, in a result and a scheduler of its own
        // (graph_measure_res): the measure builds the graph, and built in the slot used least recently it would
        // overwrite that slot's graph, so a shape that takes no slot would cost another shape its kept graph. It is
        // held not to the slots' size but to the shared buffers as they are: the main scheduler's, where it holds them
        // (a plan they do not take would get a buffer of its own, a prompt step's memory a slot). Backends of one
        // buffer type (the CPU's and BLAS's) have one buffer, whose size a scheduler gives at the first of them only.
        bool take_slot = use_slots;
        route = take_slot ? graph_build_route::main_no_slot :
            prompt_no_fit ? graph_build_route::main_shared_no_fit : graph_build_route::main_ineligible;
        if (take_slot && prompt_kept) {
            if (!graph_measure_res) {
                graph_measure_res.reset(new llm_graph_result(sched_max_nodes));
            }
            ggml_backend_sched_ptr measure(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                    sched_max_nodes, false, cparams.op_offload));
            ggml_cgraph * gf_measure = nullptr;
            {
                llama_decode_phase_timer t(LLAMA_DECODE_PHASE_BUILD_GRAPH);
                graph_measure_res->reset();
                const auto gparams_measure = graph_params(graph_measure_res.get(), ubatch, mctx, gtype, measure.get());
                gf_measure = model.build_graph(gparams_measure);
            }
            if (gf_measure == nullptr) {
                LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
                ret = GGML_STATUS_FAILED;
                return build_error();
            }
            std::vector<size_t> sizes(backend_ptrs.size(), 0);
            ggml_backend_sched_reserve_size(measure.get(), gf_measure, sizes.data());
            for (size_t i = 0; i < sizes.size(); ++i) {
                size_t owner = i;
                for (size_t j = 0; j < i; ++j) {
                    if (backend_buft[j] == backend_buft[i]) {
                        owner = j;
                        break;
                    }
                }
                const size_t limit = ggml_backend_sched_buffer_is_shared(sched.get(), backend_ptrs[owner]) ?
                    ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[owner]) : 0;
                take_slot = take_slot && sizes[i] <= limit;
            }
            if (!take_slot) {
                route = graph_build_route::main_shared_no_fit;
                if (!variant_shape) { graph_prompt_seen[prompt_seen].no_slot = true; }
                LLAMA_LOG_WARN("process_ubatch: retained shape with %u rows uses the main scheduler (the shared buffers do "
                        "not take it)\n", ubatch.n_tokens);
            }
            part(us_measure);
        }
        bool devices_low = take_slot && graph_devices_low();
        // Compatibility checks identify live layouts; a changed binding still replaces its stale slot.
        size_t replace = slot_refused;
        if (take_slot && replace == SIZE_MAX && (n_live_variants >= 2 || devices_low)) {
            replace = oldest_variant;
        }
        if (take_slot && replace == SIZE_MAX) {
            if (graph_slots.size() < graph_slots_max && !devices_low) {
                llama_decode_phase_timer t(LLAMA_DECODE_PHASE_GRAPH_NEW);
                graph_slots.push_back({
                    llm_graph_result_ptr(new llm_graph_result(sched_max_nodes)),
                    ggml_backend_sched_ptr(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                            sched_max_nodes, false, cparams.op_offload)),
                });
                // a slot copies host experts as the main scheduler does (sched_new)
                ggml_backend_sched_set_copy_callback(graph_slots.back().sched.get(), sched_copy_experts, this);
                // a slot holds no reservation: its plan is its graph's, and the shape that takes the slot over is planned
                // again where it does not fit, the node count the same or not. GGML_SCHED_DEBUG_REALLOC's check is the
                // main scheduler's, whose worst case sched_reserve planned (upstream's test-llama-context sets it)
                ggml_backend_sched_set_debug_realloc(graph_slots.back().sched.get(), 0);
                if (graph_shared) {
                    ggml_backend_sched_set_shared_buffers(graph_slots.back().sched.get(), graph_shared.get());
                }
                ggml_backend_sched_share_staging(graph_slots.back().sched.get(), sched.get());
                graph_reserve_check_us = -1;
            }
        }
        if (take_slot && !graph_slots.empty()) {
            route = graph_build_route::kept_slot;
            if (replace == SIZE_MAX) {
                for (size_t i = 0; i < graph_slots.size(); ++i) {
                    if (i != live_variant && (replace == SIZE_MAX || graph_slots[i].t_used < graph_slots[replace].t_used)) {
                        replace = i;
                    }
                }
            }
            auto & slot = graph_slots[replace == SIZE_MAX ? live_variant : replace];
            slot.shared_variant = variant_shape;
            ggml_backend_sched_set_shared_only(slot.sched.get(), variant_shape);
            res      = slot.res.get();
            sched_gf = slot.sched.get();
            t_used   = &slot.t_used;
            gparams  = graph_params(res, ubatch, mctx, gtype, sched_gf);
        }

        const auto build = [&]() {
            llama_decode_phase_timer t_new(LLAMA_DECODE_PHASE_GRAPH_NEW);
            if (sched_gf == sched.get()) {
                gf_res_prev_active = nullptr;
            }
            ggml_backend_sched_reset(sched_gf);
            res->reset();
            if (!cparams.cb_eval && llama_loop_diag()) {
                ggml_backend_sched_set_eval_callback(sched_gf, llama_loop_diag_eval, nullptr);
            } else {
                ggml_backend_sched_set_eval_callback(sched_gf, cparams.cb_eval, cparams.cb_eval_user_data);
            }
            t_new.stop();
            llama_decode_phase_timer t(LLAMA_DECODE_PHASE_BUILD_GRAPH);
            gf = model.build_graph(gparams);
            if (gf != nullptr) {
                const bool allow_capture = (t_used != nullptr) || (graph_slots_max == 0 && !graph_reuse_disable);
                ggml_graph_set_no_capture(gf, !allow_capture);
            }
            return gf != nullptr;
        };
        const auto fallback = [&](graph_build_route destination, const char * why) {
            route = destination;
            const auto it = std::find_if(graph_slots.begin(), graph_slots.end(),
                    [&](const graph_slot & slot) { return slot.res.get() == res; });
            GGML_ASSERT(it != graph_slots.end());
            it->sched.reset();
            graph_slots.erase(it);
            graph_reserve_check_us = -1;
            res = get_gf_res_prev();
            sched_gf = sched.get();
            t_used = nullptr;
            gparams = graph_params(res, ubatch, mctx, gtype);
            LLAMA_LOG_WARN("process_ubatch: %s shape with %u rows uses the main scheduler (%s)\n",
                    prompt_shape ? "prompt" : mtp_shape ? "MTP" : "retained", ubatch.n_tokens, why);
        };
        // A device under its reserve, or with no room for the graph's buffers: the retained graph used least recently,
        // other than the one being built, gives its back. False when there is none to give back.
        const auto evict = [&](const char * why) {
            // with shared buffers (graph_shared) only a slot whose graph did not fit them has any to give back
            const auto holds_buffers = [&](const graph_slot & slot) {
                for (ggml_backend_t backend : backend_ptrs) {
                    if (!ggml_backend_sched_buffer_is_shared(slot.sched.get(), backend) &&
                            ggml_backend_sched_get_buffer_size(slot.sched.get(), backend) > 0) {
                        return true;
                    }
                }
                return false;
            };
            auto lru = graph_slots.end();
            for (auto it = graph_slots.begin(); it != graph_slots.end(); ++it) {
                if (it->res.get() != res && (lru == graph_slots.end() || it->t_used < lru->t_used) &&
                        (!graph_shared || holds_buffers(*it))) {
                    lru = it;
                }
            }
            if (lru == graph_slots.end()) {
                return false;
            }
            // its graph may still be on the devices
            for (ggml_backend_t backend : backend_ptrs) {
                ggml_backend_synchronize(backend);
            }
            if (mtp_index.tensor != nullptr && mtp_index.tensor == lru->res->t_mtp_index) {
                mtp_index.tensor = nullptr; // an earlier ubatch of this decode left its draft index in that graph
            }
            lru->sched.reset();
            graph_slots.erase(lru);
            graph_reserve_check_us = -1;
            if (t_used) {
                t_used = &std::find_if(graph_slots.begin(), graph_slots.end(),
                        [&](const graph_slot & slot) { return slot.res.get() == res; })->t_used;
            }
            if (n_graph_slots_no_memory++ == 0) {
                LLAMA_LOG_WARN("process_ubatch: a device is short of memory for a graph of %u rows (%s): the retained "
                        "graphs used least recently give their buffers back, %zu are kept now (LLAMA_GRAPH_SLOTS allows "
                        "%zu, LLAMA_GRAPH_DEVICE_RESERVE_MIB keeps %zu MiB free; logged once a context)\n", ubatch.n_tokens,
                        why, graph_slots.size(), graph_slots_max, graph_device_reserve / 1048576);
            }
            if (graph_trace) {
                LLAMA_LOG_INFO("graph_trace layer=llama event=evict context=%p reason=%s phase=%s rows=%u slots=%zu\n",
                        (void *) this, why, graph_lanes[size_t(lane)],
                        ubatch.n_tokens, graph_slots.size());
            }
            return true;
        };
        // before the graph is built: the devices get their reserve back, which the executables of this graph and
        // of those kept are made from (a device with none left cannot make one, and the graphs run without)
        while (devices_low && evict("reserve")) {
            devices_low = graph_devices_low();
        }

        // a prompt shape is not held to the slots' size: there are as many as powers of two up to
        // graph_prompt_shape_max, with and without the prompt's last row
        part(us_slot);
        ggml_backend_sched_ptr measure;
        const auto retained_sched = sched_gf;
        if (t_used && ubatch.n_tokens > graph_slot_max_tokens && !prompt_shape && !prompt_kept) {
            // A size-only reserve changes allocator state without allocating its buffers.
            measure.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                    sched_max_nodes, false, cparams.op_offload));
            sched_gf = measure.get();
            gparams = graph_params(res, ubatch, mctx, gtype, sched_gf);
        }
        if (!build()) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return build_error();
        }

        if (measure) {
            std::vector<size_t> sizes(backend_ptrs.size(), 0);
            ggml_backend_sched_reserve_size(sched_gf, gf, sizes.data());
            bool fits = true;
            for (size_t i = 0; i < sizes.size(); ++i) { fits &= sizes[i] <= graph_slot_buf_limit[i]; }
            sched_gf = retained_sched;
            gparams = graph_params(res, ubatch, mctx, gtype, sched_gf);
            if (!fits) { fallback(graph_build_route::main_slot_limit, "graph slot memory limit"); }
            part(us_measure);
            // Measurement rewrites sources to scheduler copies. Rebuild before allocation.
            if (!build()) { ret = GGML_STATUS_FAILED; return build_error(); }
        }
        part(us_build);

        // A graph that cannot be allocated is tried again while a retained graph gives its buffers back (a failed
        // allocation leaves the graph split: it is built again first). With none left a retained shape goes to the
        // main scheduler, whose buffers were reserved for the largest batch when the context was made.
        llama_decode_phase_timer t_alloc(LLAMA_DECODE_PHASE_ALLOC_GRAPH);
        bool allocated = ggml_backend_sched_alloc_graph(sched_gf, gf);
        graph_reserve_check_us = -1;
        while (!allocated && !variant_shape && evict("no_memory")) {
            if (!build()) { ret = GGML_STATUS_FAILED; return build_error(); }
            allocated = ggml_backend_sched_alloc_graph(sched_gf, gf);
            graph_reserve_check_us = -1;
        }
        if (!allocated && t_used) {
            if (variant_shape) {
                fallback(graph_build_route::main_shared_no_fit, "variant does not fit the existing shared buffers");
            } else {
                fallback(graph_build_route::main_alloc_failed, "no device memory");
            }
            if (!build()) { ret = GGML_STATUS_FAILED; return build_error(); }
            allocated = ggml_backend_sched_alloc_graph(sched_gf, gf);
            graph_reserve_check_us = -1;
        }
        // a kept prompt graph stays only in the shared buffers: with a buffer of its own a slot would hold a prompt
        // step's memory on every device, so one that got one all the same (its plan was measured to fit) goes back
        // to the main scheduler and its shape is not tried again
        if (allocated && t_used && prompt_kept && !variant_shape) {
            bool own = false;
            for (ggml_backend_t backend : backend_ptrs) {
                own = own || (!ggml_backend_sched_buffer_is_shared(sched_gf, backend) &&
                        ggml_backend_sched_get_buffer_size(sched_gf, backend) > 0);
            }
            if (own) {
                graph_prompt_seen[prompt_seen].no_slot = true;
                for (ggml_backend_t backend : backend_ptrs) {
                    ggml_backend_synchronize(backend);
                }
                fallback(graph_build_route::main_private_buffer, "a kept prompt graph did not fit the shared buffers");
                if (!build()) { ret = GGML_STATUS_FAILED; return build_error(); }
                allocated = ggml_backend_sched_alloc_graph(sched_gf, gf);
            }
        }
        if (!allocated) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return build_error();
        }
        // the main scheduler holds this graph now (a slot's scheduler holds the slot's)
        if (sched_gf == sched.get()) {
            gf_res_prev_active = res;
        }
        part(us_alloc);
        record_route(route);
    }

    if (t_used) {
        *t_used = graph_clock;
    }
    sched_res = sched_gf;

    if (graph_trace) {
        double buf_mib = 0.0;
        bool buf_shared = false;
        if (!reuse) {
            for (ggml_backend_t backend : backend_ptrs) {
                buf_mib = std::max(buf_mib, ggml_backend_sched_get_buffer_size(sched_res, backend)/1048576.0);
                buf_shared = buf_shared || ggml_backend_sched_buffer_is_shared(sched_res, backend);
            }
        } else {
            lane = graph_get_lane(model, gparams);
            family = graph_get_shape(lane, gparams, cparams.n_ubatch);
        }
        trace_build(reuse ? "reuse" : "build", gf->uid, ggml_backend_sched_get_split_uid(sched_res, 0), buf_mib, buf_shared);
    }

    // set the input data for the input tensors
    {
        llama_decode_phase_timer t(LLAMA_DECODE_PHASE_SET_INPUTS);
        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch, sched_gf);
    }

    ggml_status status;
    {
        llama_decode_phase_timer t(LLAMA_DECODE_PHASE_GRAPH_COMPUTE);
        status = graph_compute(res->get_gf(), ubatch.n_tokens > 1, sched_gf);
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        res->inputs_lost();
        ret = status;
        return nullptr;
    }

    if (gtype == LLM_GRAPH_TYPE_DECODER_MTP && model.arch == LLM_ARCH_GLM5NEXT &&
        res->t_mtp_index && ubatch.n_tokens == ubatch.n_seqs_unq) {
        auto * hybrid = static_cast<llama_memory_hybrid *>(memory.get());
        auto * draft = hybrid->get_mtp_index();
        bool eligible = draft->active();
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) eligible &= ubatch.n_seq_id[i] == 1;
        if (eligible) {
            mtp_index.tensor = res->t_mtp_index;
            mtp_index.backend = ggml_backend_sched_get_tensor_backend(sched_gf, res->t_mtp_index);
            mtp_index.generation = draft->generation();
            mtp_index.n_kv = static_cast<llama_memory_hybrid_context *>(mctx)->get_attn()->get_n_kv();
            mtp_index.seqs.resize(ubatch.n_tokens);
            mtp_index.positions.assign(ubatch.pos, ubatch.pos + ubatch.n_tokens);
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) mtp_index.seqs[i] = ubatch.seq_id[i][0];
        }
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    return encode_impl(batch_inp, 0, nullptr, nullptr);
}

int llama_context::encode_impl(const llama_batch_ext & batch_inp, uint64_t trace_key, llama_step_future * out_future, bool * issued) {
    if (issued != nullptr) {
        *issued = false;
    }
    if (const auto error = release_legacy_step_handles(/*observe_compute=*/ true); error != LLAMA_STEP_ERR_NONE) {
        LLAMA_LOG_ERROR("%s: previous legacy handoff failed: %s\n", __func__, llama_step_error_name(error));
        return -2;
    }
    ++state_epoch;

    mtp_index.tensor = nullptr;
    nextn_order.clear();

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    const bool enc_has_host = n_outputs_all > 0 || (cparams.embeddings_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE);
    if (enc_has_host && !reconcile_output_slab()) {
        LLAMA_LOG_ERROR("%s: refusing to overwrite host output buffer while a step result is held\n", __func__);
        return -5;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    ggml_backend_t primary_backend = backend_ptrs.empty() ? nullptr : backend_ptrs[0];
    const uint32_t n_ranks = (primary_backend && ggml_backend_is_meta(primary_backend))
            ? (uint32_t) ggml_backend_meta_n_backends(primary_backend) : 1u;
    const uint64_t all_ranks_mask = n_ranks >= 64 ? ~uint64_t(0) : ((uint64_t(1) << n_ranks) - 1);

    llama_step_plan plan;
    plan.trace_key          = trace_key;
    plan.n_tokens           = n_tokens;
    plan.n_outputs          = n_outputs_all;
    plan.n_vocab            = (int32_t) n_vocab;
    plan.n_ranks            = n_ranks;
    plan.h2d_rank_mask      = all_ranks_mask;
    plan.compute_rank_mask  = all_ranks_mask;
    plan.readback_rank_mask = enc_has_host ? all_ranks_mask : 0;
    plan.output_pool        = LLAMA_STEP_POOL_FULL;
    plan.output_kind        = !enc_has_host ? LLAMA_STEP_OUTPUT_NO_HOST
            : (cparams.embeddings && !graph_has_logits ? LLAMA_STEP_OUTPUT_AUX : LLAMA_STEP_OUTPUT_FULL_LOGITS);
    if (cparams.embeddings) {
        plan.aux_flags |= cparams.pooling_type == LLAMA_POOLING_TYPE_NONE ? LLAMA_STEP_AUX_EMBD : LLAMA_STEP_AUX_EMBD_SEQ;
    }
    if (cparams.embeddings_nextn) {
        plan.aux_flags |= LLAMA_STEP_AUX_NEXTN;
    }
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        llama_step_row_meta rm;
        rm.logical_row = (int32_t) i;
        rm.batch_idx   = out_ids[i];
        if ((size_t) rm.batch_idx < batch_inp.tokens.size()) {
            const auto & tok = batch_inp.tokens[rm.batch_idx];
            rm.seq_id = tok.seq_ids.empty() ? 0 : *tok.seq_ids.begin();
            rm.pos    = tok.pos[0];
        }
        rm.row_kind = plan.output_kind;
        plan.rows.push_back(rm);
    }

    retire_drained_failed_steps();
    auto staged = step_exec.stage(plan);
    if (!staged.ok()) {
        return step_stage_refusal_code(staged.error());
    }
    const llama_step_id step_id = staged.value();
    auto submitted = step_exec.submit(step_id,
            [this]() { this->finish_step_events(); },
            [this]() { this->finish_step_compute(); });
    if (!submitted.ok()) {
        step_exec.cancel_step(step_id);
        return -2;
    }
    llama_step_future step_fut = std::move(submitted.value());
    if (issued != nullptr) {
        *issued = true;
    }

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        step_exec.fail_step(step_id, LLAMA_STEP_STAGE_COMPUTE, LLAMA_STEP_ERR_BACKEND_ERROR,
                LLAMA_STEP_RECOVERY_RETRYABLE, (int32_t) status);
        drain_failed_step(step_id);
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched_res, t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
        logits_valid = true;
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_res, t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched_res, t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    // The encoder records no step events: its completion is observed by waiting for the scheduler.
    last_submitted_step      = step_id;
    ev_step_compute_recorded = false;
    step_inflight_q.push_back({ step_id, std::move(plan), 1u, /*freeze_rows=*/ out_future != nullptr, /*readback_evt=*/ false });
    outputs_pending = enc_has_host;

    if (out_future != nullptr) {
        *out_future = std::move(step_fut);
    } else {
        legacy_step_future = std::move(step_fut);
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

// LLAMA_OUTPUT_ROWS_WHOLE_LEGACY=1: a ubatch that gives candidates and holds one row read whole copies every row whole
// and reorders every row, as it did before only the rows read whole were copied (decode, output_reorder)
static bool output_rows_whole_legacy() {
    static const bool legacy = ggml_env_switch("LLAMA_OUTPUT_ROWS_WHOLE_LEGACY");
    return legacy;
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch_ext & batch_inp, bool * completed) {
    return decode_impl(batch_inp, 0, nullptr, nullptr, completed);
}

int llama_context::decode_impl(const llama_batch_ext & batch_inp, uint64_t trace_key, llama_step_future * out_future, bool * issued, bool * completed) {
    if (issued != nullptr) {
        *issued = false;
    }
    ggml_ledger_step();
    llama_ledger_memory(this);
    llama_decode_phase_timer t_decode(LLAMA_DECODE_PHASE_DECODE_TOTAL);
    {
        static const int slot_rows = ggml_ledger_slot("decode.rows");
        ggml_ledger_add(slot_rows, (int64_t) batch_inp.tokens.size());
    }
    if (const auto error = release_legacy_step_handles(/*observe_compute=*/ true); error != LLAMA_STEP_ERR_NONE) {
        LLAMA_LOG_ERROR("%s: previous legacy handoff failed: %s\n", __func__, llama_step_error_name(error));
        return -2;
    }
    ++state_epoch;

    // An unconsumed selection from an earlier decode is not a draft step.
    mtp_index.tensor = nullptr;
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode_impl(batch_inp, trace_key, out_future, issued);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    {
        llama_decode_phase_timer t(LLAMA_DECODE_PHASE_BATCH);
        if (!balloc->init(batch_inp, vocab, output_all)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return -1;
        }
    }

    // a sequence the memory dropped (llama_memory_seq_lost) is decoded no further until the caller removes it
    const auto batch_seq_lost = [&]() -> llama_seq_id {
        llama_seq_id last = -1;
        for (const auto & tok : batch_inp.tokens) {
            for (const llama_seq_id seq_id : tok.seq_ids) {
                if (seq_id != last && memory->seq_lost(seq_id)) {
                    return seq_id;
                }
                last = seq_id;
            }
        }
        return -1;
    };

    if (const llama_seq_id seq_id = batch_seq_lost(); seq_id >= 0) {
        LLAMA_LOG_ERROR("%s: the memory dropped the state of sequence %d: remove the sequence and read it again\n", __func__, seq_id);
        return -4;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    const bool chunk_feed = dynamic_cast<const llama_kv_cache_iswa *>(memory.get()) != nullptr &&
        llm_graph_params::is_chunked_inkling_draft_feed(
                model, cparams, n_outputs_all, balloc->get_batch().embd || has_embd_row);

    GGML_ASSERT((cparams.causal_attn || chunk_feed || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    const bool write_h_nextn_planned = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    const bool nextn_to_store_planned = nextn_store && nextn_is_target &&
            cparams.embeddings_nextn && !cparams.embeddings_nextn_masked &&
            cparams.pooling_type == LLAMA_POOLING_TYPE_NONE &&
            n_tokens_all >= nextn_store->min_rows && (int64_t) n_tokens_all <= nextn_store->n_batch;
    const bool need_host_nextn = cparams.embeddings_nextn && !cparams.embeddings_nextn_masked &&
            cparams.pooling_type == LLAMA_POOLING_TYPE_NONE &&
            !write_h_nextn_planned && !nextn_to_store_planned && n_tokens_all > 0;
    bool need_host_layer_inp = false;
    if (!cparams.embeddings_layer_inp_dev) {
        for (bool enabled : cparams.embeddings_layer_inp) {
            if (enabled) {
                need_host_layer_inp = true;
                break;
            }
        }
    }
    const bool has_host_output = n_outputs_all > 0 || need_host_nextn || need_host_layer_inp;
    // A step without host rows leaves a result somebody owns alone: its rows, the sampling state and the order of the
    // rows stay as the step that made them left them.
    const bool preserve_active_host = !has_host_output && output_slab_busy();
    const uint32_t saved_n_outputs = n_outputs;

    // A step with host rows needs the output storage free: a result somebody still holds is refused, one that was
    // dropped is finished on the execution side and its storage freed first.
    if (has_host_output && !reconcile_output_slab()) {
        LLAMA_LOG_ERROR("%s: refusing to overwrite host output buffer while a step result is held\n", __func__);
        return -5;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!preserve_active_host) {
        if (!embd_seq.empty()) {
            synchronize();
        }
        embd_seq.clear();
    }

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    if (!preserve_active_host) {
        output_swaps.clear();
        nextn_order.clear();
        embd_batch_idxs.clear();
    }

    sched_reserve();

    lens_valid = !cparams.lens_layers.empty();

    bool did_optimize = false;

    llama_decode_phase_timer t_memory(LLAMA_DECODE_PHASE_MEMORY);

    // handle any pending shifts/copies
    memory_update(false);

    auto * hybrid = dynamic_cast<llama_memory_hybrid_iswa *>(memory.get());
    auto * kv = hybrid ? hybrid->get_mem_attn() : dynamic_cast<llama_kv_cache_iswa *>(memory.get());
    uint32_t block = 0;
    if (!chunk_feed && !graph_reuse_disable && graph_slots_max > 0 && graph_any_seqs && cparams.n_seq_devices == 1 &&
            kv && kv->get_base()->keeps_inkling_span() && n_tokens_all <= cparams.n_ubatch && !output_all &&
            !has_samplers && n_outputs_all > 0 &&
            (hybrid ? cparams.causal_attn && cparams.n_rs_seq > 0 && hybrid->get_mem_recr()->is_fixed_rows() &&
                      n_outputs_all == n_tokens_all
                    : llama_model_is_inkling_draft(model) && !has_embd_row && !balloc->get_batch().embd)) {
        const auto & batch = balloc->get_batch();
        while (block < n_tokens_all && batch.n_seq_id[block] == 1 && batch.seq_id[block][0] == batch.seq_id[0][0]) {
            ++block;
        }
        if (block == 0 || n_tokens_all % block != 0 ||
                (hybrid && block != 1 && block != cparams.n_rs_seq + 1) ||
                (!hybrid && block > hparams.dflash_block_size) ||
                n_tokens_all / block >= cparams.n_seq_max || n_tokens_all / block <= 4 ||
                (n_tokens_all / block) % 4 == 0) {
            block = 0;
        }
        // Only split complete disjoint blocks with the same output layout. Never create dummy KV or state rows.
        std::bitset<LLAMA_MAX_SEQ> seen;
        for (uint32_t i = 0; block != 0 && i < n_tokens_all; ++i) {
            if (batch.n_seq_id[i] != 1) {
                block = 0;
                break;
            }
            const auto seq = batch.seq_id[i][0];
            if (batch.seq_id[i - i % block][0] != seq ||
                    batch.logits[i] != batch.logits[i % block] || (i % block == 0 && seen.test(seq))) {
                block = 0;
                break;
            }
            seen.set(seq);
        }
    }

    const auto init_batch = [&]() -> llama_memory_context_ptr {
        if (!chunk_feed && block == 0) {
            return memory->init_batch(*balloc, cparams.n_ubatch, embd_all);
        }

        balloc->split_reset();
        std::vector<llama_ubatch> ubatches;
        if (chunk_feed) {
            // The feed only writes K/V and nextn rows. Its buckets can split sequence blocks.
            for (uint32_t rows = graph_prompt_shape_max; balloc->get_n_used() < n_tokens_all; ) {
                const uint32_t limit = std::min(cparams.n_ubatch, n_tokens_all - balloc->get_n_used());
                while (rows > limit) {
                    rows /= 2;
                }
                ubatches.push_back(balloc->split_simple(rows));
            }
        } else {
            // Keep full concurrency intact. During a drain, use a multiple of four and one short tail.
            const uint32_t tail = ((n_tokens_all / block) % 4) * block;
            const auto split = [&](uint32_t rows) {
                auto ubatch = balloc->split_simple(rows);
                if (hybrid) {
                    // These rows were validated as whole equal blocks, including the rollback tail.
                    ubatch.b_equal_seqs = true;
                    ubatch.n_seqs = ubatch.n_seqs_unq;
                    ubatch.n_seq_tokens = block;
                }
                return ubatch;
            };
            ubatches.push_back(split(n_tokens_all - tail));
            ubatches.push_back(split(tail));
        }

        if (hybrid && !hybrid->get_mem_recr()->prepare(ubatches)) {
            return std::make_unique<llama_memory_hybrid_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        auto base = kv->get_base()->prepare(ubatches);
        auto swa = base.empty() ? decltype(base){} : kv->get_swa()->prepare(ubatches);
        if (hybrid) {
            if (swa.empty()) {
                return std::make_unique<llama_memory_hybrid_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
            }
            return std::make_unique<llama_memory_hybrid_iswa_context>(hybrid, std::move(base), std::move(swa), std::move(ubatches));
        }
        if (swa.empty()) {
            return std::make_unique<llama_kv_cache_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }
        return std::make_unique<llama_kv_cache_iswa_context>(kv, std::move(base), std::move(swa), std::move(ubatches));
    };

    llama_memory_context_ptr mctx;

    while (true) {
        mctx = init_batch();
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }
    t_memory.stop();

    // reserve output buffer (skip for NO_HOST steps when an active host reader holds a lease)
    if (!preserve_active_host) {
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            return -2;
        };
    }

    // Build and admit immutable step plan before entering GPU submission.
    ggml_backend_t primary_backend = backend_ptrs.empty() ? nullptr : backend_ptrs[0];
    const uint32_t step_n_ranks = (primary_backend && ggml_backend_is_meta(primary_backend))
            ? (uint32_t) ggml_backend_meta_n_backends(primary_backend) : 1u;
    const uint64_t all_ranks_mask = step_n_ranks >= 64 ? ~uint64_t(0) : ((uint64_t(1) << step_n_ranks) - 1);

    llama_step_plan step_plan;
    step_plan.trace_key          = trace_key;
    step_plan.n_tokens           = n_tokens_all;
    step_plan.n_outputs          = n_outputs_all;
    step_plan.n_vocab            = (int32_t) n_vocab;
    step_plan.n_ranks            = step_n_ranks;
    step_plan.h2d_rank_mask      = all_ranks_mask;
    step_plan.compute_rank_mask  = all_ranks_mask;
    step_plan.readback_rank_mask = has_host_output ? all_ranks_mask : 0;
    step_plan.has_device_handoff = (layer_inp_dev != nullptr) || write_h_nextn_planned || nextn_to_store_planned;
    step_plan.output_pool        = LLAMA_STEP_POOL_FULL; // the context keeps one output buffer

    if (cparams.embeddings && n_outputs_all > 0) {
        step_plan.aux_flags |= cparams.pooling_type == LLAMA_POOLING_TYPE_NONE ? LLAMA_STEP_AUX_EMBD : LLAMA_STEP_AUX_EMBD_SEQ;
    }
    if (need_host_nextn || (cparams.embeddings_nextn && cparams.embeddings_nextn_masked && n_outputs_all > 0)) {
        step_plan.aux_flags |= LLAMA_STEP_AUX_NEXTN;
    }
    if (need_host_layer_inp) {
        step_plan.aux_flags |= LLAMA_STEP_AUX_LAYER_INP;
    }
    if (!cparams.lens_layers.empty() && n_outputs_all > 0) {
        step_plan.aux_flags |= LLAMA_STEP_AUX_LENS;
    }
    if (has_samplers && n_outputs_all > 0) {
        step_plan.aux_flags |= LLAMA_STEP_AUX_SAMPLED;
    }

    if (!has_host_output) {
        step_plan.output_kind = LLAMA_STEP_OUTPUT_NO_HOST;
    } else if (n_outputs_all == 0) {
        step_plan.output_kind = LLAMA_STEP_OUTPUT_AUX;
    } else if (llama_model_is_inkling_draft(model) || model.arch == LLM_ARCH_DFLASH) {
        step_plan.output_kind = LLAMA_STEP_OUTPUT_DRAFT_PROPOSALS;
    } else if (cparams.embeddings && !graph_has_logits) {
        step_plan.output_kind = LLAMA_STEP_OUTPUT_AUX;
    } else {
        uint32_t n_compact = 0;
        uint32_t n_greedy  = 0;
        uint32_t n_full    = 0;
        int32_t  logical_r = 0;
        for (size_t idx = 0; idx < batch_inp.tokens.size(); ++idx) {
            const auto & tok = batch_inp.tokens[idx];
            if (!output_all && !tok.output) {
                continue;
            }
            const llama_seq_id seq_id = tok.seq_ids.empty() ? 0 : *tok.seq_ids.begin();
            bool row_compact = false;
            bool row_greedy  = false;
            if (cand.k > 0 && cand.records.has_data() && tok.seq_ids.size() == 1) {
                const auto it = cand.seqs.find(seq_id);
                if (it != cand.seqs.end()) {
                    if (cand_greedy(seq_id) && model.arch == LLM_ARCH_INKLING2) {
                        row_compact = true;
                        row_greedy  = true;
                    } else if (it->second == candidates_info::SEQ_TEMP_SAMPLE && model.arch == LLM_ARCH_INKLING2) {
                        row_compact = true;
                    } else if (it->second == candidates_info::SEQ_TOP_K || it->second == candidates_info::SEQ_GREEDY_TOP_K) {
                        row_compact = true;
                    }
                }
            }
            llama_step_row_meta rm;
            rm.logical_row = logical_r++;
            rm.batch_idx   = (int32_t) idx;
            rm.seq_id      = seq_id;
            rm.pos         = tok.pos[0];
            if (row_compact) {
                rm.row_kind = LLAMA_STEP_OUTPUT_COMPACT_VERIFY;
                n_compact++;
                if (row_greedy) {
                    n_greedy++;
                }
            } else {
                rm.row_kind = LLAMA_STEP_OUTPUT_FULL_LOGITS;
                n_full++;
            }
            step_plan.rows.push_back(rm);
        }
        if (n_compact == n_outputs_all && n_full == 0 && step_plan.aux_flags == LLAMA_STEP_AUX_NONE) {
            step_plan.output_kind  = LLAMA_STEP_OUTPUT_COMPACT_VERIFY;
            step_plan.exact_greedy = (n_greedy == n_outputs_all);
        } else if (n_compact == 0 && step_plan.aux_flags == LLAMA_STEP_AUX_NONE) {
            step_plan.output_kind = LLAMA_STEP_OUTPUT_FULL_LOGITS;
        } else {
            step_plan.output_kind = LLAMA_STEP_OUTPUT_MIXED;
        }
    }

    if (has_host_output && step_plan.rows.empty() && n_outputs_all > 0) {
        int32_t logical_r = 0;
        for (size_t idx = 0; idx < batch_inp.tokens.size(); ++idx) {
            const auto & tok = batch_inp.tokens[idx];
            if (!output_all && !tok.output) {
                continue;
            }
            llama_step_row_meta rm;
            rm.logical_row = logical_r++;
            rm.batch_idx   = (int32_t) idx;
            rm.seq_id      = tok.seq_ids.empty() ? 0 : *tok.seq_ids.begin();
            rm.pos         = tok.pos[0];
            rm.row_kind    = step_plan.output_kind;
            step_plan.rows.push_back(rm);
        }
    }

    if (step_plan.has_device_handoff) {
        ensure_step_bank();
    }

    retire_drained_failed_steps();
    auto staged_step = step_exec.stage(step_plan);
    if (!staged_step.ok()) {
        return step_stage_refusal_code(staged_step.error());
    }
    const llama_step_id step_id = staged_step.value();
    auto submitted_step = step_exec.submit(step_id,
            [this]() { this->finish_step_events(); },
            [this]() { this->finish_step_compute(); });
    if (!submitted_step.ok()) {
        step_exec.cancel_step(step_id);
        return -2;
    }
    llama_step_future step_fut = std::move(submitted_step.value());
    if (issued != nullptr) {
        *issued = true;
    }

    uint32_t       ubatch_count     = 0;
    ggml_backend_t readback_backend = nullptr;
    bool           multi_readback   = false;
    const auto note_readback_backend = [&](ggml_backend_t b) {
        if (!b) {
            return;
        }
        if (readback_backend == nullptr) {
            readback_backend = b;
        } else if (readback_backend != b) {
            multi_readback = true;
        }
    };

    // the MTP store (llama_set_nextn_source): a target batch of min_rows rows or more writes every hidden row there by
    // batch index, in place of the copy to embd_nextn; the head reads its rows there when it was given them
    struct nextn_reset {
        llama_context & ctx;
        ~nextn_reset() {
            ctx.nextn_mode    = LLM_GRAPH_NEXTN_NONE;
            ctx.nextn_src_set = false;
        }
    } nextn_guard{*this};
    if (nextn_store) {
        auto & st = *nextn_store;
        if (st.copy_pending) {
            ggml_backend_t backend = nullptr;
            for (const auto & candidate : backends) {
                if (ggml_backend_get_device(candidate.get()) == st.dev) {
                    backend = candidate.get();
                    break;
                }
            }
            if (backend) {
                st.wait_copy(backend);
            } else {
                st.wait_copy();
            }
        }
        if (nextn_is_target) {
            st.n_rows        = 0;
            embd_nextn_stale = false;
            if (cparams.embeddings_nextn && !cparams.embeddings_nextn_masked &&
                    cparams.pooling_type == LLAMA_POOLING_TYPE_NONE &&
                    n_tokens_all >= st.min_rows && (int64_t) n_tokens_all <= st.n_batch) {
                const int h = 1 - st.half;
                st.wait_read(h);
                st.half    = h;
                nextn_base = st.base(h);
                nextn_mode = LLM_GRAPH_NEXTN_WRITE;
            }
        } else if (nextn_src_set && batch_inp.tokens[0].id != LLAMA_TOKEN_NULL && !batch_inp.tokens[0].has_embd &&
                !batch_inp.tokens[0].has_state && nextn_src.size() == n_tokens_all) {
            nextn_base = st.base(st.half);
            nextn_mode = LLM_GRAPH_NEXTN_READ;
        }
    }

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // ordering for the layer input device buffer
    llama_context *      inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t       inject_backend = nullptr;
    ggml_backend_event_t inject_read    = nullptr;
    if (inject_src) {
        // the device of the rows we read: the buffer's, or of a split target the copy on ours
        const ggml_tensor * src = layer_inp_src();
        if (src && inject_src->ev_layer_inp_written) {
            const auto buft = ggml_backend_buffer_get_type(src->buffer);
            for (const auto & backend : backends) {
                if (ggml_backend_supports_buft(backend.get(), buft)) {
                    inject_backend = backend.get();
                    break;
                }
            }
            if (inject_backend) {
                inject_read = inject_src->layer_inp_read_event(ggml_backend_buft_get_device(buft));
            }
        }
        if (inject_read && ggml_backend_is_meta(inject_backend)) {
            ggml_backend_event_wait(inject_backend, inject_src->ev_layer_inp_written.get());
        } else if (inject_read) {
            // A device wait can trip the Metal command buffer timeout on long prompts.
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_read_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src != this) {
            if (state_src->ev_h_nextn_written_recorded) {
                ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
            } else {
                state_src->synchronize();
            }
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    for (auto & entry : cand.draw) {
        entry.second.row_off = 0;
    }

    do {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

        if (!res) {
            if (preserve_active_host) {
                n_outputs = saved_n_outputs;
            }
            // Invalidate rollback depth published for the failed ubatch before cleanup.
            mctx->on_fail();

            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
                    const auto seq_id = ubatch.seq_id[i][j];

                    pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
                }
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                if (!memory->seq_rm(s, pos_min[s], -1)) {
                    // Partial removal refused (e.g. recurrent rollback depth is 0); drop the
                    // full sequence so unprocessed tokens are never left marked live.
                    LLAMA_LOG_WARN("%s: partial removal failed for seq_id = %d, removing full sequence\n", __func__, s);
                    GGML_ASSERT(memory->seq_rm(s, -1, -1));
                }
            }

            step_exec.fail_step(step_id, LLAMA_STEP_STAGE_COMPUTE, LLAMA_STEP_ERR_BACKEND_ERROR,
                    status == GGML_STATUS_ABORTED ? LLAMA_STEP_RECOVERY_CANCELLED : LLAMA_STEP_RECOVERY_RETRYABLE,
                    (int32_t) status);
            drain_failed_step(step_id);

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }
        ++ubatch_count;

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        llama_decode_phase_timer t_outputs(LLAMA_DECODE_PHASE_OUTPUTS);

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // candidates in place of the rows (llama_set_output_candidates): the rows are copied only when a sequence of
        // the ubatch reads them whole
        bool rows_whole = true;
        bool rows_cand  = false; // the graph gives candidates, so only the rows named whole below are read whole
        if (ggml_tensor * t_cand = res->get_cand(); t_cand && n_outputs > 0) {
            // a skip graph gives skip records for greedy rows only, and every other row of its ubatch is read whole
            const bool skip = t_cand->op == GGML_OP_TOP_K_CANDIDATES && t_cand->src[2] != nullptr;
            // a context in skip mode cuts greedy rows only in a skip graph (the graph params above)
            const bool greedy_cut = cparams.n_out_skip <= 0 || skip;
            const uint32_t width = (uint32_t) (t_cand->ne[0]*t_cand->ne[1]);
            GGML_ASSERT(cand.records.has_data() && (skip || t_cand->ne[0] == cand.k) && width <= cand.n_record &&
                    t_cand->ne[2] == n_outputs);

            rows_whole = false;
            rows_cand  = true;
            const bool compact_only = model.arch == LLM_ARCH_INKLING2 && !t_logits;
            uint32_t n_greedy = 0;
            const bool track_mix = !skip && model.arch == LLM_ARCH_INKLING2 && ggml_ledger_on();
            bool saw_top_k = false, saw_skip_slot = false;
            uint32_t row = n_outputs_prev;
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                if (!ubatch.output[i]) {
                    continue;
                }
                const auto seq = cand.seqs.find(ubatch.seq_id[i][0]);
                const bool has_seq   = seq != cand.seqs.end();
                const bool is_greedy = greedy_cut && has_seq && cand_greedy(seq->first) &&
                    (compact_only || (model.arch == LLM_ARCH_INKLING2 && ubatch.n_seq_id[i] == 1));
                const bool is_sample = !skip && has_seq && seq->second == candidates_info::SEQ_TEMP_SAMPLE &&
                    (compact_only || (model.arch == LLM_ARCH_INKLING2 && ubatch.n_seq_id[i] == 1));
                const bool is_top_k = !skip && has_seq && !compact_only &&
                    (seq->second == candidates_info::SEQ_TOP_K || seq->second == candidates_info::SEQ_GREEDY_TOP_K);
                const bool as_cand = is_greedy || is_sample || is_top_k;
                cand.rec_off[row] = (size_t) n_outputs_prev*cand.n_record + (size_t) (row - n_outputs_prev)*width;
                cand.rec_n[row]   = width;
                cand.state[row++] = !as_cand ? candidates_info::ROW_WHOLE :
                    is_sample && cand.draw.at(seq->first).at(ubatch.pos[i]) ? candidates_info::ROW_REJECT_RECORDS :
                    is_sample ? candidates_info::ROW_SAMPLE_RECORDS :
                    is_greedy && skip ? candidates_info::ROW_SKIP_RECORDS :
                    is_greedy ? candidates_info::ROW_GREEDY_RECORDS :
                    res->t_draft_draw ? candidates_info::ROW_DSPARK_DRAW :
                    res->t_logits_draft ? candidates_info::ROW_DRAFT_RECORDS : candidates_info::ROW_RECORDS;
                rows_whole |= !as_cand;
                n_greedy += is_greedy;
                if (track_mix && has_seq) {
                    saw_top_k |= is_top_k && seq->second == candidates_info::SEQ_TOP_K;
                    saw_skip_slot |= cparams.n_out_skip > 0 && ubatch.n_seq_id[i] == 1 && cand_greedy(seq->first);
                }
            }
            if (saw_top_k && saw_skip_slot) {
                static const int mixed_top_k = ggml_ledger_slot("spec.compact.topk_mixed_ubatches");
                ggml_ledger_add(mixed_top_k, 1);
            }
            if (n_greedy > 0) {
                static const int rows = ggml_ledger_slot("spec.compact.rows");
                static const int bytes = ggml_ledger_slot("spec.compact.record_bytes");
                ggml_ledger_add(rows, n_greedy);
                ggml_ledger_add(bytes, (int64_t) n_greedy*width*sizeof(int64_t));
                if (rows_whole) {
                    static const int mixed = ggml_ledger_slot("spec.compact.mixed_ubatches");
                    ggml_ledger_add(mixed, 1);
                }
            }

            ggml_backend_t backend_cand = ggml_backend_sched_get_tensor_backend(sched_res, t_cand);
            GGML_ASSERT(backend_cand != nullptr);
            note_readback_backend(backend_cand);
            if (ggml_ledger_on() && model.arch == LLM_ARCH_INKLING2 && !llama_model_is_inkling_draft(model)) {
                static const int bytes = ggml_ledger_slot("inkling2.target.record_readback_bytes");
                ggml_ledger_add(bytes, ggml_nbytes(t_cand));
            }
            ggml_backend_tensor_get_async(backend_cand, t_cand, cand.records.data + (size_t) n_outputs_prev*cand.n_record, 0, ggml_nbytes(t_cand));
            if (auto * draw = res->t_draft_draw) {
                const size_t stride = 1 + 3*cand.k;
                GGML_ASSERT(cand.draft_draw.has_data() && draw->ne[0] == (int64_t) stride && draw->ne[1] == n_outputs);
                auto * backend_draw = ggml_backend_sched_get_tensor_backend(sched_res, draw);
                note_readback_backend(backend_draw);
                ggml_backend_tensor_get_async(backend_draw, draw, cand.draft_draw.data + n_outputs_prev*stride, 0, ggml_nbytes(draw));
            }
        }

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && rows_whole && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched_res, t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);
            note_readback_backend(backend_res);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;
            auto read_rows = [&](size_t row, size_t count) {
                const size_t bytes = count*n_vocab*sizeof(float);
                if (ggml_ledger_on() && model.arch == LLM_ARCH_INKLING2 && !llama_model_is_inkling_draft(model)) {
                    static const int slot = ggml_ledger_slot("inkling2.target.logits_readback_bytes");
                    ggml_ledger_add(slot, bytes);
                }
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out + row*n_vocab, row*n_vocab*sizeof(float), bytes);
            };


            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                // Beside candidates, only the rows of the sequences that read them whole are copied, in runs. One such
                // sequence in a ubatch copied every row: a server slot whose grammar constrains (a tool call, from its
                // start to the end of the turn) reads its rows whole, so one session of 23 inside a tool call put all
                // 69 rows of 154,880 logits (43 MB) back on every step. A row read as candidates is never read from
                // this buffer (get_logits_ith refuses it). LLAMA_OUTPUT_ROWS_WHOLE_LEGACY=1 copies every row
                if (rows_cand && !output_rows_whole_legacy()) {
                    for (int64_t r = 0; r < n_outputs; ) {
                        if (cand.state[n_outputs_prev + r] != candidates_info::ROW_WHOLE) {
                            ++r;
                            continue;
                        }
                        int64_t e = r + 1;
                        while (e < n_outputs && cand.state[n_outputs_prev + e] == candidates_info::ROW_WHOLE) {
                            ++e;
                        }
                        read_rows(r, e - r);
                        r = e;
                    }
                } else {
                    read_rows(0, n_outputs);
                }
                logits_valid = true;
            }
        }

        // extract the logit lens, row-aligned with logits; a ubatch the graph built without one
        // (more output rows than the capacity) invalidates the whole batch
        if (lens.data && n_outputs > 0) {
            const int64_t cap  = cparams.n_lens_rows();
            const int32_t n_ch = n_lens_channels();
            if (res->n_lens() == (int32_t) cparams.lens_layers.size() && res->n_lens_channels() == n_ch && n_outputs_prev + n_outputs <= cap) {
                for (int32_t k = 0; k < res->n_lens(); ++k) {
                    for (int32_t c = 0; c < n_ch; ++c) {
                        ggml_tensor * t_lens = res->get_lens_channel(k, c);
                        ggml_backend_t backend_lens = ggml_backend_sched_get_tensor_backend(sched_res, t_lens);
                        GGML_ASSERT(backend_lens != nullptr);
                        const int64_t block = (int64_t) k*n_ch + c;
                        float * lens_out = lens.data + (block*cap + n_outputs_prev)*n_vocab;
                        GGML_ASSERT((block*cap + n_outputs_prev + n_outputs)*n_vocab <= (int64_t) lens.size);
                        ggml_backend_tensor_get_async(backend_lens, t_lens, lens_out, 0, n_outputs*n_vocab*sizeof(float));
                    }
                }
            } else {
                lens_valid = false;
                if (res->n_lens() == 0 && !lens_warned) {
                    LLAMA_LOG_WARN("%s: lens layers are set but this model's graph records no lens; every lens row will be NULL\n", __func__);
                    lens_warned = true;
                }
            }
        }

        // extract embeddings
        if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_res, t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE &&
                    nextn_mode != LLM_GRAPH_NEXTN_WRITE && !write_h_nextn) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched_res, t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd = hparams.n_embd_out();
                const size_t   n_row  = (size_t) n_embd*sizeof(float);

                n_nextn_to_host += n_rows;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data + offset*n_embd, 0, n_rows*n_row);

                if (!masked) {
                    // unmasked rows belong at their batch index: record where each landed (nextn_order). A row an
                    // earlier ubatch did not read is -1, and nextn_reorder then moves nothing
                    nextn_order.resize(offset, -1);
                    for (int64_t i = 0; i < n_rows; ++i) {
                        nextn_order.push_back(ubatch.idx ? (int32_t) ubatch.idx[i] : (int32_t) (offset + i));
                    }
                }
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched_res);
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched_res, &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched_res, &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched_res, &sampling.candidates_count);
        }

        if (!cand.draw.empty() && n_outputs > 0 && ubatch.seq_id && ubatch.n_seq_id) {
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                if ((ubatch.output && !ubatch.output[i]) || ubatch.n_seq_id[i] != 1) {
                    continue;
                }
                const auto it = cand.draw.find(ubatch.seq_id[i][0]);
                if (it != cand.draw.end()) {
                    ++it->second.row_off;
                }
            }
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_read) {
            ggml_backend_event_record(inject_read, inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    if (nextn_mode == LLM_GRAPH_NEXTN_WRITE) {
        nextn_store->n_rows = n_tokens_all;
        embd_nextn_stale    = true;
    } else if (nextn_mode == LLM_GRAPH_NEXTN_READ) {
        // the target may write this half again once the head's reads of it are done
        auto & st = *nextn_store;
        ggml_backend_t backend_st = nullptr;
        for (const auto & backend : backends) {
            if (ggml_backend_get_device(backend.get()) == st.dev) {
                backend_st = backend.get();
            }
        }
        if (st.read_done[st.half] && backend_st) {
            ggml_backend_event_record(st.read_done[st.half], backend_st);
            st.read_pending[st.half] = true;
        } else if (st.read_done[st.half]) {
            // no backend of the store's device here to record on: the reads are done once this context is
            synchronize();
        } else {
            st.read_pending[st.half] = true; // the target synchronizes this context before it writes the half again
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = preserve_active_host ? saved_n_outputs : n_outputs_all;

    // set output mappings
    if (n_outputs_all > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs_all);

        for (int64_t i = 0; i < n_outputs_all; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs_all > 1) {
            GGML_ASSERT((size_t) n_outputs_all == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs_all - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs_all; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs_all; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    if (completed != nullptr) {
        *completed = true;
    }
    // a sequence of the batch the memory dropped while placing it: what was computed for it started from no state
    if (const llama_seq_id seq_id = batch_seq_lost(); seq_id >= 0) {
        LLAMA_LOG_ERROR("%s: the memory dropped the state of sequence %d during this decode: its outputs are not to be used\n", __func__, seq_id);
        step_exec.fail_step(step_id, LLAMA_STEP_STAGE_COMPUTE, LLAMA_STEP_ERR_BACKEND_ERROR,
                LLAMA_STEP_RECOVERY_RETRYABLE, -4);
        drain_failed_step(step_id);
        return -4;
    }

    // Record step-level completion markers outside graph capture.
    // No-host prefills skip readback events; same-backend readback shares the compute event.
    const bool track_readback_event = has_host_output && !multi_readback &&
            !need_host_layer_inp && !need_host_nextn && !has_samplers &&
            !cparams.embeddings && cparams.lens_layers.empty() && readback_backend != nullptr;
    const bool share_readback_event = track_readback_event &&
            readback_backend == primary_backend &&
            step_plan.readback_rank_mask == step_plan.compute_rank_mask;
    ensure_step_events(primary_backend, (track_readback_event && !share_readback_event) ? readback_backend : nullptr);

    // The compute event is recorded after the latest issued step: observing it completes every earlier one too.
    ev_step_compute_recorded = false;
    bool readback_evt        = false;
    bool readback_shared     = false;
    if (ev_step_compute && step_compute_backend != nullptr) {
        if (ggml_backend_is_meta(step_compute_backend)) {
            ggml_backend_meta_event_arm(ev_step_compute.get(), step_id.generation, step_plan.compute_rank_mask);
            ggml_backend_meta_event_record_ranks(step_compute_backend, ev_step_compute.get(), step_plan.compute_rank_mask);
        } else {
            ggml_backend_event_record(ev_step_compute.get(), step_compute_backend);
        }
        ev_step_compute_recorded   = true;
        ev_step_compute_generation = step_id.generation;
        readback_shared            = share_readback_event;
    }
    if (track_readback_event && !readback_shared && ev_step_readback && step_readback_backend != nullptr) {
        if (ggml_backend_is_meta(step_readback_backend)) {
            ggml_backend_meta_event_arm(ev_step_readback.get(), step_id.generation, step_plan.readback_rank_mask);
            ggml_backend_meta_event_record_ranks(step_readback_backend, ev_step_readback.get(), step_plan.readback_rank_mask);
        } else {
            ggml_backend_event_record(ev_step_readback.get(), step_readback_backend);
        }
        readback_evt = true;
    }

    // Completion is observed on the execution side (finish_step_events or synchronize), never marked here: H2D and
    // compute are only known done once the compute event was observed.
    last_submitted_step = step_id;
    step_inflight_q.push_back({ step_id, std::move(step_plan), std::max<uint32_t>(1u, ubatch_count),
            /*freeze_rows=*/ out_future != nullptr, readback_evt, readback_shared, /*readback_synced=*/ false,
            /*failed_synced=*/ false, /*drain_pending=*/ false });
    outputs_pending = preserve_active_host ? outputs_pending : has_host_output;

    if (out_future != nullptr) {
        *out_future = std::move(step_fut);
    } else {
        legacy_step_future = std::move(step_fut);
    }

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    // The views, sampling state and row order are laid out again: a held result must never see that.
    if (output_lease_init && lease_book.output_has_active_readers(/*full_vocab=*/ true, 0)) {
        LLAMA_LOG_ERROR("%s: cannot reserve outputs while a step result is held by a reader\n", __func__);
        return 0;
    }
    logits_valid = false;
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // lens rows are capped at n_lens_rows() per entry (llm_graph_context::lens_build views a larger ubatch down to it)
    lens.size = cparams.lens_layers.size() * (size_t) n_lens_channels() * (size_t) n_vocab * cparams.n_lens_rows();

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    // rows read as candidates: a row's records, and the k they are cut to
    const size_t cand_k      = (size_t) std::max(0, cparams.n_out_candidates);
    const size_t cand_parts  = (size_t) std::max(1, cparams.n_logits_parts);
    const size_t cand_skip   = cand_k == 0 ? 0 : (size_t) std::max(0, cparams.n_out_skip);
    const size_t cand_record = std::max(cand_k, cand_skip ? cand_skip + 2 : 0) * (size_t) cparams.n_logits_parts;
    const size_t cand_width  = std::max(cand_k, cand_skip ? cand_skip + cand_parts : 0);
    const size_t draft_draw_stride = cand_k > 1 && cparams.logits_gather && llama_model_is_inkling_draft(model) ? 1 + 3*cand_k : 0;
    const size_t cand_bytes  = cand_k == 0 ? 0 :
        sizeof(int64_t) + (cand_record*sizeof(int64_t) + (cand_width + draft_draw_stride)*sizeof(float) + cand_width*sizeof(llama_token)) * n_outputs_max;

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  = cand_bytes +
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (lens.size) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // The buffer is the output storage the lease book tracks: it is replaced only while no step holds it.
            if (output_lease_init && lease_book.output_state(/*full_vocab=*/ true, 0) != llama_output_slab_state::free) {
                LLAMA_LOG_ERROR("%s: cannot grow the output buffer while a step result is held\n", __func__);
                return 0;
            }

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            lens.data       = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
        if (!ensure_output_slab(new_size, (uint32_t) std::max<int64_t>(n_outputs_max, 1), output_dev_host_buft != nullptr)) {
            LLAMA_LOG_ERROR("%s: the lease book refused the output storage of %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
    } else if (!output_lease_init || n_outputs_max > (int64_t) output_slab_rows) {
        if (!ensure_output_slab(prev_size, (uint32_t) std::max<int64_t>(n_outputs_max, 1), false)) {
            LLAMA_LOG_ERROR("%s: the lease book refused the output storage rows\n", __func__);
            return 0;
        }
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    lens = lens.size > 0 ? buffer_view<float>{(float *) (base + offset), lens.size} : buffer_view<float>{nullptr, 0};
    offset += lens.size * sizeof(float);

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    if (cand_k > 0) {
        offset = GGML_PAD(offset, sizeof(int64_t));

        cand.records = {(int64_t *) (base + offset), cand_record*n_outputs_max};
        offset += cand.records.size * sizeof(int64_t);

        cand.logits = {(float *) (base + offset), cand_width*n_outputs_max};
        offset += cand.logits.size * sizeof(float);

        cand.ids = {(llama_token *) (base + offset), cand_width*n_outputs_max};
        offset += cand.ids.size * sizeof(llama_token);

        cand.draft_draw = draft_draw_stride ? buffer_view<float>{(float *) (base + offset), draft_draw_stride*n_outputs_max} : buffer_view<float>{nullptr, 0};
        offset += cand.draft_draw.size * sizeof(float);

        cand.k        = (uint32_t) cand_k;
        cand.n_record = (uint32_t) cand_record;
        cand.width    = (uint32_t) cand_width;
        cand.count.assign(n_outputs_max, 0);
        cand.state.assign(n_outputs_max, candidates_info::ROW_WHOLE);
        cand.rec_off.assign(n_outputs_max, 0);
        cand.rec_n.assign(n_outputs_max, 0);
    } else {
        cand.records = {nullptr, 0};
        cand.logits  = {nullptr, 0};
        cand.ids     = {nullptr, 0};
        cand.draft_draw = {nullptr, 0};
        cand.k        = 0;
        cand.n_record = 0;
        cand.width    = 0;
        cand.count.clear();
        cand.state.clear();
        cand.rec_off.clear();
        cand.rec_n.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched_res, t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    // the rows are put in order before the result is published, never under a reader
    GGML_ASSERT(output_swaps.empty() || !(output_lease_init && lease_book.output_has_active_readers(/*full_vocab=*/ true, 0)));
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        // two rows read as candidates hold nothing in the logits buffer (decode copies only the rows read whole)
        const bool rows_unread = !cand.state.empty() && !output_rows_whole_legacy() &&
            cand.state[i0] != candidates_info::ROW_WHOLE && cand.state[i1] != candidates_info::ROW_WHOLE;
        if (logits.size > 0 && logits_valid && !rows_unread) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        // only the masked nextn rows follow the outputs; the unmasked ones follow nextn_order (nextn_reorder)
        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (lens.size > 0 && lens_valid) { // valid: every row of this batch is within the capacity
            const uint64_t cap = cparams.n_lens_rows();
            for (size_t l = 0; l < cparams.lens_layers.size() * (size_t) n_lens_channels(); ++l) { // [k][channel] blocks
                float * rows = lens.data + l*cap*n_vocab;
                for (uint64_t k = 0; k < n_vocab; k++) {
                    std::swap(rows[i0*n_vocab + k], rows[i1*n_vocab + k]);
                }
            }
        }

        if (!cand.state.empty()) {
            std::swap(cand.rec_off[i0], cand.rec_off[i1]);
            std::swap(cand.rec_n[i0], cand.rec_n[i1]);
            std::swap_ranges(cand.logits.data + i0*cand.width, cand.logits.data + (i0 + 1)*cand.width, cand.logits.data + i1*cand.width);
            std::swap_ranges(cand.ids.data + i0*cand.width, cand.ids.data + (i0 + 1)*cand.width, cand.ids.data + i1*cand.width);
            if (cand.draft_draw.has_data()) {
                const size_t width = 1 + 3*cand.k;
                std::swap_ranges(cand.draft_draw.data + i0*width, cand.draft_draw.data + (i0 + 1)*width, cand.draft_draw.data + i1*width);
            }
            std::swap(cand.count[i0], cand.count[i1]);
            std::swap(cand.state[i0], cand.state[i1]);
        }
        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < std::max(sampling.logits_count[i0], sampling.logits_count[i1]); ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < std::max(sampling.probs_count[i0], sampling.probs_count[i1]); ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < std::max(sampling.candidates_count[i0], sampling.candidates_count[i1]); ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs contain all token rows, independent of logits selection. The unmasked NextN rows are put in batch
    // order by nextn_reorder (nextn_order), not here.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

void llama_context::nextn_reorder() {
    if (nextn_order.empty()) {
        return;
    }

    const int64_t n      = (int64_t) nextn_order.size();
    const int64_t n_embd = model.hparams.n_embd_out();
    GGML_ASSERT((size_t) (n*n_embd) <= embd_nextn.size);

    // a decode that reads every ubatch's rows reads each batch row once: a permutation of the rows read. A decode that
    // stopped part way, or a ubatch with no rows, leaves rows that are not valid outputs, and they stay where they are
    std::vector<uint8_t> done(n, 0);
    for (int64_t k = 0; k < n; ++k) {
        const int32_t j = nextn_order[k];
        if (j < 0 || j >= n || done[j]) {
            nextn_order.clear();
            return;
        }
        done[j] = 1;
    }
    std::fill(done.begin(), done.end(), 0);

    // row k belongs at row nextn_order[k]: follow each cycle of the permutation with one row in hand
    std::vector<float> row;
    for (int64_t k = 0; k < n; ++k) {
        if (done[k] || nextn_order[k] == k) {
            done[k] = 1;
            continue;
        }
        row.assign(embd_nextn.data + k*n_embd, embd_nextn.data + (k + 1)*n_embd);
        for (int64_t j = nextn_order[k]; ; j = nextn_order[j]) {
            std::swap_ranges(row.begin(), row.end(), embd_nextn.data + j*n_embd);
            done[j] = 1;
            if (j == k) {
                break;
            }
        }
    }

    nextn_order.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes() const {
    uint32_t res;
    if (model.arch == LLM_ARCH_GLM5NEXT) {
        // the n_tokens*40 budget below runs out by ubatch 3840: KDA costs 182 nodes + ~16/token
        // per layer, so 34 KDA layers alone need 6.2k + 31.9*n_tokens before DSA or the MoE
        // (n_tokens: the ubatch the scheduler is reserved for, as in sched_reserve)
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);
        res = std::max<uint32_t>(n_tokens * 160, 64u * model.n_tensors());
    } else {
        res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    }
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

void llama_context::graph_results_reset() {
    mtp_index.tensor = nullptr;
    ggml_backend_sched_reset(sched.get());
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;
    for (auto & slot : graph_slots) {
        ggml_backend_sched_reset(slot.sched.get());
        slot.res->reset();
    }
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static uint32_t ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        const uint32_t seq_idx = ubatch.seq_idx[seq_id];
        sampler_seqs.push_back(seq_idx);
        has_sampler[seq_idx] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    return n_outputs_set;
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    graph_results_reset();

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd(), model.n_seq_devices());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    if (llama_model_is_inkling_draft(model)) {
        // Reserve an equal output prefix for every draft sequence.
        const uint32_t rows = std::min({1 + (n_outputs - 1)/n_seqs, n_tokens/n_seqs,
                cparams.n_outputs_max_per_seq, model.hparams.dflash_block_size});
        n_outputs = rows*n_seqs;
    }

    // Sampler limits can leave fewer output rows than a fused-op probe requests.
    this->n_outputs = ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype,
                    ggml_backend_sched_t   sched_gf) const {
    if (sched_gf == nullptr) {
        sched_gf = sched.get();
    }
    llm_graph_params params = {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched_gf,
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? layer_inp_src() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(sched_gf),
        /*.res         =*/ res,
        /*.nextn       =*/ nextn_mode == LLM_GRAPH_NEXTN_NONE ? llm_graph_nextn{} : llm_graph_nextn{
            nextn_mode, nextn_store->t, &nextn_base, &nextn_src, nextn_store->n_batch, nextn_store->n_carry,
            nextn_store->n_devices, &nextn_store->owners, &nextn_store->carry, nextn_store->n_host },
        /*.loop_passes =*/ loop_passes,
    };
    params.binding_generation = {
        params.layer_inp_dev ? layer_inp_generation : 0,
        params.layer_inp_src ? cparams.ctx_other->layer_inp_generation : 0,
        params.h_nextn_dev ? h_nextn_generation : 0,
        params.h_nextn_src ? cparams.ctx_state_src->h_nextn_generation : 0,
    };
    if (graph_any_seqs && cparams.kv_unified && cparams.n_seq_devices == 1) {
        // Inkling reads and writes its fixed convolution rows through indices supplied with each batch.
        const auto * iswa = dynamic_cast<const llama_memory_hybrid_iswa *>(memory.get());
        params.any_seqs = dynamic_cast<const llama_memory_hybrid *>(memory.get()) != nullptr ||
                          (model.arch == LLM_ARCH_INKLING2 && iswa && iswa->get_mem_recr()->is_fixed_rows());
    }
    if (model.arch == LLM_ARCH_INKLING2 && cparams.n_out_candidates > 0 && sampling.samplers.empty() &&
            n_outputs > 0 && ubatch.output && ubatch.seq_id && ubatch.n_seq_id && !cand.seqs.empty()) {
        bool any_greedy = false, any_draw = false, any_top_k = false;
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            if (!ubatch.output[i]) {
                continue;
            }
            const auto seq_id = ubatch.seq_id[i][0];
            const auto seq    = cand.seqs.find(seq_id);
            if (seq == cand.seqs.end()) {
                continue;
            }
            const bool greedy = ubatch.n_seq_id[i] == 1 && cand_greedy(seq_id);
            any_greedy |= greedy;
            any_draw   |= ubatch.n_seq_id[i] == 1 && seq->second == candidates_info::SEQ_TEMP_SAMPLE;
            any_top_k  |= seq->second == candidates_info::SEQ_TOP_K ||
                          (!greedy && seq->second == candidates_info::SEQ_GREEDY_TOP_K);
        }
        // One graph produces one record format: preserve ordinary top-k and seeded draws beside greedy slots.
        const bool skip = cparams.n_out_skip > 0 && any_greedy && !any_draw && !any_top_k;
        const bool greedy_cut = cparams.n_out_skip <= 0 || skip;
        bool all_compact = true, any_sample = false, any_cand = false;
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            if (!ubatch.output[i]) {
                continue;
            }
            const auto seq = cand.seqs.find(ubatch.seq_id[i][0]);
            const bool eligible  = seq != cand.seqs.end();
            const bool is_greedy = greedy_cut && ubatch.n_seq_id[i] == 1 && eligible && cand_greedy(seq->first);
            const bool is_sample = !skip && ubatch.n_seq_id[i] == 1 && eligible && seq->second == candidates_info::SEQ_TEMP_SAMPLE;
            all_compact &= (is_greedy || is_sample);
            any_sample  |= is_sample;
            if (is_sample) {
                if (const auto * desc = cand.draw.at(seq->first).at(ubatch.pos[i])) {
                    params.reject_width = std::max(params.reject_width, (int32_t) desc->size());
                }
            }
            any_cand    |= eligible;
        }
        params.candidates_only      = all_compact;
        params.candidates_first_nan = any_greedy && greedy_cut;
        params.candidates_sample    = any_sample;
        params.cand_draw            = any_sample ? &cand.draw : nullptr;
        params.cand_skip            = skip ? &cand.skip : nullptr;
        if (!skip) {
            params.cparams.n_out_skip = 0;
        }
        if (!any_cand) {
            params.cparams.n_out_candidates = 0;
        }
        return params;
    }
    params.candidates_only = model.arch == LLM_ARCH_GLM5NEXT && model.output_draft &&
                             cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && cparams.n_out_candidates > 0 &&
                             sampling.samplers.empty() && n_outputs > 0 && ubatch.output && ubatch.seq_id;
    for (uint32_t i = 0; params.candidates_only && i < ubatch.n_tokens; ++i) {
        if (ubatch.output[i] && cand.seqs.count(ubatch.seq_id[i][0]) == 0) {
            params.candidates_only = false;
        }
    }
    return params;
}

bool llama_context::nextn_bind(llama_context & head, int32_t n_keep) {
    const auto & hparams = model.hparams;
    if (&head.model != &model || model.arch != LLM_ARCH_GLM5NEXT || hparams.n_layer_nextn != 1 ||
            head.cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP || cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ||
            !cparams.embeddings_nextn || cparams.embeddings_nextn_masked ||
            cparams.pooling_type != LLAMA_POOLING_TYPE_NONE || !memory || !head.memory || head.cparams.ctx_other == this) {
        return false;
    }

    auto st = std::make_shared<llama_nextn_store>();
    st->dev     = model.dev_output();
    st->n_embd  = hparams.n_embd_out();
    st->n_batch = cparams.n_batch;
    st->n_host  = std::max<int64_t>(1, cparams.n_seq_max);
    st->n_keep  = std::max(0, n_keep);
    st->n_carry = st->n_host + (st->n_keep ? 1 + st->n_host*st->n_keep : 0);
    st->n_devices = model.n_seq_devices();
    st->owners.resize(2*st->n_batch, st->n_devices);
    if (const char * env = getenv("LLAMA_MTP_DEVICE_H_MIN_ROWS")) {
        // above the decode steps' graph slots (graph_slot_max_tokens), which a verification keeps
        st->min_rows = std::max<uint32_t>(graph_slot_max_tokens + 1, (uint32_t) atoi(env));
    }

    if (st->n_keep) { st->min_rows = 1; }
    ggml_init_params params = { ggml_tensor_overhead(), nullptr, /*.no_alloc =*/ true };
    st->ctx.reset(ggml_init(params));
    st->t = ggml_new_tensor_2d(st->ctx.get(), GGML_TYPE_F32, st->n_embd, st->n_devices*2*(st->n_batch + st->n_carry));
    if (st->n_devices > 1) {
        const std::vector<int64_t> counts(st->n_devices, 2*(st->n_batch + st->n_carry));
        ggml_backend_meta_split_input(st->t, 1, counts.data(), counts.size());
    }
    ggml_set_name(st->t, "mtp_h_store");
    st->buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(st->ctx.get(), ggml_backend_dev_buffer_type(st->dev)));
    if (!st->buf) {
        LLAMA_LOG_ERROR("%s: failed to allocate the MTP store on %s\n", __func__, ggml_backend_dev_name(st->dev));
        return false;
    }
    ggml_backend_buffer_clear(st->buf.get(), 0);
    if (st->n_keep) {
        st->copy_ctx.resize(st->n_host);
        st->copy_used.resize(st->n_host, false);
        for (auto & ctx : st->copy_ctx) {
            ctx.reset(ggml_init({2*size_t(st->n_keep)*ggml_tensor_overhead(), nullptr, true}));
            if (!ctx) { return false; }
        }
        st->copy_done = ggml_backend_event_new(st->dev);
    }
    for (auto & e : st->read_done) {
        e = ggml_backend_event_new(st->dev);
    }
    st->reader = &head;

    nextn_store     = st;
    nextn_is_target = true;
    head.nextn_store     = st;
    head.nextn_is_target = false;
    head.nextn_src_set   = false;

    sched_need_reserve      = true;
    head.sched_need_reserve = true;
    sched_reserve();
    head.sched_reserve();

    LLAMA_LOG_INFO("%s: the MTP head reads the target's hidden rows in %s, %.2f MiB, batches of %u rows or more\n",
            __func__, ggml_backend_buffer_name(st->buf.get()), ggml_backend_buffer_get_size(st->buf.get())/1024.0/1024.0,
            st->min_rows);
    return true;
}

bool llama_context::nextn_keep_rows(llama_seq_id seq, const int32_t * rows, int32_t n, int32_t dst_offset) {
    if (!nextn_store || !nextn_is_target) { return false; }
    auto & st = *nextn_store;
    if (seq < 0 || seq >= st.n_host || n < 1 || dst_offset < 0 || dst_offset + n > st.n_keep || !st.n_rows) { return false; }
    for (int32_t i = 0; i < n; ++i) {
        if (rows[i] < 0 || rows[i] >= st.n_rows ||
                (st.n_devices > 1 && st.owners[st.half*st.n_batch + rows[i]] != uint32_t(seq)%st.n_devices)) {
            return false;
        }
    }
    if (n_queued_tokens) { synchronize(); }

    ggml_backend_t backend = nullptr;
    for (const auto & candidate : backends) {
        if (ggml_backend_get_device(candidate.get()) == st.dev) {
            backend = candidate.get();
            break;
        }
    }
    if (!backend) { return false; }

    // The copies run in the head's own order on the device, after the reads it has queued, and its next decode reads
    // the kept rows after them. Waited for here, or queued on this context, they held the host's verification behind
    // the catch-up the head had just been given: 5.5 % of a 23-session step's samples (fixture, Nov 10, 2026).
    // LLAMA_MTP_KEEP_WAIT_LEGACY=1: this context copies, once the host has waited for the head's reads
    static const bool wait_legacy = ggml_env_switch("LLAMA_MTP_KEEP_WAIT_LEGACY");
    ggml_backend_t copy_backend = nullptr;
    if (!wait_legacy && st.copy_done && st.reader && st.read_done[0] && st.read_done[1]) {
        for (const auto & candidate : st.reader->backends) {
            if (ggml_backend_get_device(candidate.get()) == st.dev) {
                copy_backend = candidate.get();
                break;
            }
        }
    }
    if (!copy_backend) {
        st.wait_read(0);
        st.wait_read(1);
        copy_backend = backend;
    }
    if (st.copy_used[seq]) { st.wait_copy(); }

    auto * copy_ctx = st.copy_ctx[seq].get();
    ggml_reset(copy_ctx);
    const size_t row = st.n_embd*sizeof(float);
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> copies;
    copies.reserve(n);
    for (int32_t i = 0; i < n; ) {
        int32_t end = i + 1;
        while (end < n && st.row(st.half, rows[end]) == st.row(st.half, rows[end - 1]) + 1) { ++end; }
        auto * src = ggml_view_1d(copy_ctx, st.t, st.n_embd*(end - i), st.row(st.half, rows[i])*row);
        auto * dst = ggml_view_1d(copy_ctx, st.t, st.n_embd*(end - i), st.kept(st.ref(seq, dst_offset + i))*row);
        if (ggml_backend_view_init(src) != GGML_STATUS_SUCCESS || ggml_backend_view_init(dst) != GGML_STATUS_SUCCESS) {
            return false;
        }
        copies.emplace_back(src, dst);
        i = end;
    }
    for (const auto & [src, dst] : copies) {
        ggml_backend_tensor_copy_async(copy_backend, copy_backend, src, dst);
    }
    if (st.copy_done) {
        ggml_backend_event_record(st.copy_done, copy_backend);
        st.copy_pending = true;
        st.copy_used[seq] = true;
    } else {
        ggml_backend_synchronize(copy_backend);
    }
    return true;
}

int32_t llama_context::nextn_kept_row(llama_seq_id seq, int32_t row) const {
    return nextn_store && nextn_is_target ? nextn_store->ref(seq, row) : 0;
}

bool llama_context::nextn_kept_get(int32_t ref, float * dst) {
    if (!nextn_store || !nextn_is_target || nextn_store->kept(ref) < 0) { return false; }
    synchronize();
    auto & st = *nextn_store;
    st.wait_copy();
    const size_t row = st.n_embd*sizeof(float);
    ggml_backend_tensor_get(st.t, dst, st.kept(ref)*row, row);
    ++n_nextn_to_host;
    return true;
}

bool llama_context::nextn_kept_set(int32_t ref, const float * src) {
    if (!nextn_store || !nextn_is_target || nextn_store->kept(ref) < 0) { return false; }
    synchronize();
    auto & st = *nextn_store;
    st.wait_copy();
    st.wait_read(0);
    st.wait_read(1);
    const size_t row = st.n_embd*sizeof(float);
    ggml_backend_tensor_set(st.t, src, st.kept(ref)*row, row);
    return true;
}

int32_t llama_context::nextn_store_rows() const {
    return nextn_store && nextn_is_target ? nextn_store->n_rows : 0;
}

void llama_context::nextn_set_h_rows(const int32_t * src, int32_t n, const float * carry, int32_t n_carry) {
    GGML_ASSERT(nextn_store && !nextn_is_target && "llama_set_nextn_h_rows: the context is not a bound MTP head");
    auto & st = *nextn_store;
    GGML_ASSERT(n_carry >= 0 && n_carry <= st.n_host);
    if (st.n_devices > 1) {
        st.carry.clear();
        if (n_carry > 0) { st.carry.assign(carry, carry + n_carry*st.n_embd); }
    } else if (n_carry > 0) {
        const size_t row = (size_t) st.n_embd*sizeof(float);
        ggml_backend_tensor_set(st.t, carry, (st.base(st.half) + st.n_batch)*row, n_carry*row);
    }
    nextn_src.assign(src, src + n);
    nextn_src_set = true;
}

bool llama_context::nextn_get_rows(const int32_t * rows, int32_t n, float * dst) {
    const int64_t n_embd = model.hparams.n_embd_out();
    const size_t  row    = (size_t) n_embd*sizeof(float);
    if (embd_nextn_stale) {
        const auto & st = *nextn_store;
        // Validate every row before queuing writes into the caller's destination.
        for (int32_t i = 0; i < n; ++i) {
            if (rows[i] < 0 || rows[i] >= st.n_rows) { return false; }
        }
        const auto backend = sched_res ? ggml_backend_sched_get_tensor_backend(sched_res, st.t) : nullptr;
        if (!backend) { synchronize(); }
        for (int32_t i0 = 0; i0 < n; ) {
            int32_t i1 = i0 + 1;
            while (i1 < n && st.row(st.half, rows[i1]) == st.row(st.half, rows[i1 - 1]) + 1) {
                ++i1;
            }
            const size_t offset = st.row(st.half, rows[i0])*row;
            const size_t size = (i1 - i0)*row;
            if (backend) {
                ggml_backend_tensor_get_async(backend, st.t, dst + (size_t) i0*n_embd, offset, size);
            } else {
                ggml_backend_tensor_get(st.t, dst + (size_t) i0*n_embd, offset, size);
            }
            i0 = i1;
        }
        if (backend) { synchronize(); }
        n_nextn_to_host += n;
        return true;
    }
    synchronize();
    if (embd_nextn.data == nullptr || cparams.embeddings_nextn_masked) {
        return false;
    }
    nextn_reorder();
    for (int32_t i = 0; i < n; ++i) {
        if (rows[i] < 0 || (size_t) (rows[i] + 1)*n_embd > embd_nextn.size) {
            return false;
        }
        std::memcpy(dst + (size_t) i*n_embd, embd_nextn.data + (size_t) rows[i]*n_embd, row);
    }
    return true;
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched,
   ggml_backend_sched_t   sched_gf) {
    ++state_epoch;
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    outputs_pending = true;
    copy_experts.reset();

    auto status = ggml_backend_sched_graph_compute_async(sched_gf ? sched_gf : sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }

        first = last + 1;
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb(ggml_backend_sched_t sched_gf) const {
    return [this, sched_gf](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched_gf, cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

    size_t n_copies() const {
        return winfos.size();
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor_immediate(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        ggml_backend_tensor_set(tensor, ptr, offset, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

    size_t n_copies() const {
        return rinfos.size();
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

void llama_context::check_state_loop_count() const {
    if (model.arch != LLM_ARCH_INKLING2_LOOP) {
        return;
    }
    const uint32_t own = model.loop_own_passes();
    const uint32_t passes = loop_passes ? loop_passes : own;
    if (passes != own) {
        throw std::runtime_error(format("inkling2_loop: state save/load with %u loop passes refuses, its cells do not restore into another slot layout (the model's own count: %u)",
                passes, own));
    }
}

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    if (memory_update(false)) {
        synchronize();
    }
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    if (memory_update(false)) {
        synchronize();
    }
    std::unique_ptr<llama_io_write_i> io;
    llama_io_write_host * io_host = nullptr;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io.reset(io_host = new llama_io_write_host(dst, size));
    }

    state_seq_copies = 0;
    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        const size_t res = state_seq_write_data(*io, seq_id, flags);
        state_seq_copies = io_host ? io_host->n_copies() : 0;
        return res;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io;
    llama_io_read_host * io_host = nullptr;
    state_seq_copies = 0;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        // create a temporary io to read the magic and the src seq_id
        io = std::make_unique<llama_io_read_host>(src, size);

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        GGML_ASSERT(mem_storage.find(seq_id_read) != mem_storage.end());

        io = std::make_unique<llama_io_read_device>(src, size, mem_storage[seq_id_read]);
    } else {
        io.reset(io_host = new llama_io_read_host(src, size));
    }

    try {
        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        const size_t res = state_seq_read_data(*io, seq_id, flags);
        state_seq_copies = io_host ? io_host->n_copies() : 0;
        return res;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    if (memory_update(false)) {
        synchronize();
    }
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    if (memory_update(false)) {
        synchronize();
    }
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0, /*host_blob=*/ false);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    check_state_loop_count();

    // the rows written are those a restore may still copy
    state_async_wait(-1);

    // A dropped sequence has cells in the other memories of a hybrid and none in the recurrent one, and a load forgets
    // that it was dropped: the context is not saved until the dropped sequences are removed. Asking settles a move the
    // memory still owes
    if (memory != nullptr && memory->seq_lost(-1)) {
        throw std::runtime_error("the memory dropped a sequence's state: remove the dropped sequences first");
    }

    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    check_state_loop_count();
    ++state_epoch;

    // the cells replaced here are those a save or a restore may still copy
    state_async_wait(-1);

    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, bool host_blob) {
    check_state_loop_count();

    // the rows written are those a restore of the sequence may still copy
    state_async_wait(seq_id);

    // a sequence the memory dropped has no state to save: the callers answer 0
    if (memory && memory->seq_lost(seq_id)) {
        throw std::runtime_error("the memory dropped this sequence's state");
    }

    if (memory) {
        io.seq_hot = host_blob && flags == LLAMA_STATE_SEQ_FLAGS_NONE;
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    check_state_loop_count();
    ++state_epoch;

    if (memory_update(false)) {
        synchronize();
    }

    // the cells removed here are those a save or a restore of the sequence may still copy
    state_async_wait(seq_id);

    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else {
        // a scheduler's own buffers, and the shared buffers (graph_shared) once for all the schedulers that use them
        std::set<ggml_backend_buffer_type_t> shared_bufts;
        const auto add = [&](ggml_backend_sched_t s, ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
            if (!ggml_backend_sched_buffer_is_shared(s, backend)) {
                ret[buft].compute += ggml_backend_sched_get_buffer_size(s, backend);
            } else if (shared_bufts.insert(buft).second) {
                ret[buft].compute += ggml_gallocr_shared_get_size(graph_shared.get(), buft);
            }
        };
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            add(sched.get(), backend, buft);
            for (const auto & slot : graph_slots) {
                add(slot.sched.get(), backend, buft);
            }
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_swa_mtp                   =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.type_s                      =*/ GGML_TYPE_F32,
        /*.type_k_swa                  =*/ GGML_TYPE_COUNT,
        /*.type_v_swa                  =*/ GGML_TYPE_COUNT,
        /*.type_idx                    =*/ GGML_TYPE_F16,
        /*.path_kv_mean_center         =*/ nullptr,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.attn_mask_bits              =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    const ggml_type k_swa = params.type_k_swa == GGML_TYPE_COUNT ? params.type_k : params.type_k_swa;
    const ggml_type v_swa = params.type_v_swa == GGML_TYPE_COUNT ? params.type_v : params.type_v_swa;
    const bool has_swa = model->hparams.is_swa_any();
    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) &&
            (params.type_k != params.type_v || (has_swa && k_swa != v_swa))) {
        LLAMA_LOG_ERROR("%s: model requires matching K and V cache types for each attention layer\n", __func__);
        return nullptr;
    }

    if (params.type_idx != GGML_TYPE_F16 && params.type_idx != GGML_TYPE_Q8_0) {
        LLAMA_LOG_ERROR("%s: unsupported indexer cache type %s (f16 or q8_0)\n", __func__, ggml_type_name(params.type_idx));
        return nullptr;
    }

    if (params.type_s != GGML_TYPE_F32 && params.type_s != GGML_TYPE_F16 && params.type_s != GGML_TYPE_BF16 && params.type_s != GGML_TYPE_Q8_0) {
        LLAMA_LOG_ERROR("%s: unsupported recurrent state cache type %s (f32, f16, bf16 or q8_0)\n", __func__, ggml_type_name(params.type_s));
        return nullptr;
    }

    const auto type_k_of = [&](uint32_t il) {
        return model->hparams.is_swa(il) ? k_swa : params.type_k;
    };
    const auto type_v_of = [&](uint32_t il) {
        return model->hparams.is_swa(il) ? v_swa : params.type_v;
    };
    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3 ||
            (has_swa && (k_swa == GGML_TYPE_F8_E4M3 || v_swa == GGML_TYPE_F8_E4M3));
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_GLM5NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { type_k_of(il) == GGML_TYPE_F8_E4M3 ? model->layers[il].k_cache_s : nullptr,
                                         type_v_of(il) == GGML_TYPE_F8_E4M3 ? model->layers[il].v_cache_s : nullptr }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    const bool quantized_v = ggml_is_quantized(params.type_v) || (has_swa && ggml_is_quantized(v_swa));
    if (quantized_v && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED) {
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            const uint32_t blck_size = ggml_blck_size(type_k_of(il));
            if (ggml_is_quantized(type_k_of(il)) && model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(type_k_of(il)), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED) {
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            const uint32_t blck_size = ggml_blck_size(type_v_of(il));
            if (ggml_is_quantized(type_v_of(il)) && model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(type_v_of(il)), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.path_kv_mean_center != nullptr && params.type_k != GGML_TYPE_Q4_0) {
        LLAMA_LOG_ERROR("%s: path_kv_mean_center requires the K cache type to be Q4_0 (got %s)\n",
                __func__, ggml_type_name(params.type_k));
        return nullptr;
    }


    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

void llama_synchronize_outputs(llama_context * ctx) {
    ctx->synchronize_outputs();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize_outputs();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize_outputs();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize_outputs();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

void llama_set_lens_layers(llama_context * ctx, const int32_t * layers, int32_t n_layers) {
    ctx->set_lens_layers(layers, n_layers);
}

int32_t llama_n_lens_layers(const llama_context * ctx) {
    return (int32_t) ctx->get_cparams().lens_layers.size();
}

int32_t llama_lens_layer(const llama_context * ctx, int32_t k) {
    const auto & layers = ctx->get_cparams().lens_layers;
    GGML_ASSERT(k >= 0 && (size_t) k < layers.size());
    return layers[k];
}

float * llama_get_lens_ith(llama_context * ctx, int32_t k, int32_t i) {
    ctx->synchronize_outputs();
    return ctx->get_lens_ith(k, i);
}

void llama_set_lens_channels(llama_context * ctx, bool enabled) {
    ctx->set_lens_channels(enabled);
}

int32_t llama_n_lens_channels(const llama_context * ctx) {
    return ctx->n_lens_channels();
}

float * llama_get_lens_channel_ith(llama_context * ctx, int32_t k, enum llama_lens_channel channel, int32_t i) {
    ctx->synchronize_outputs();
    return ctx->get_lens_channel_ith(k, (int32_t) channel, i);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_copy_embeddings_nextn_rows(llama_context * ctx, int64_t src_row, int64_t dst_row, int64_t n_rows) {
    return ctx->copy_h_nextn_rows(src_row, dst_row, n_rows);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

bool llama_supports_chunked_draft_feed(const llama_context * ctx) {
    return ctx && ctx->supports_chunked_draft_feed();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

void llama_set_loop_passes(llama_context * ctx, int32_t passes) {
    ctx->set_loop_passes(passes);
}

void llama_context::mtp_index_capture() {
    if (!mtp_index.tensor) return;
    auto * draft = static_cast<llama_memory_hybrid *>(memory.get())->get_mtp_index();
    if (mtp_index.generation == draft->generation()) {
        if (mtp_index.backend && (cparams.n_seq_devices == 1 || ggml_backend_is_meta(mtp_index.backend)) &&
                !ggml_env_switch("LLAMA_KPOOL_SELECTION_HOST_LEGACY")) {
            draft->capture_backend_rows(mtp_index.seqs.data(), mtp_index.positions.data(), mtp_index.seqs.size(),
                    mtp_index.n_kv, mtp_index.tensor, mtp_index.backend, cparams.n_seq_max, cparams.n_seq_devices);
        } else {
            const int64_t width = mtp_index.tensor->ne[0];
            std::vector<int32_t> rows(width*mtp_index.seqs.size());
            if (mtp_index.backend) {
                ggml_backend_tensor_get_async(mtp_index.backend, mtp_index.tensor, rows.data(), 0, rows.size()*sizeof(int32_t));
                synchronize();
            } else {
                synchronize();
                ggml_backend_tensor_get(mtp_index.tensor, rows.data(), 0, rows.size()*sizeof(int32_t));
            }
            std::vector<int32_t> row(width);
            for (size_t i = 0; i < mtp_index.seqs.size(); ++i) {
                std::copy_n(rows.data() + i*width, width, row.data());
                draft->capture(mtp_index.seqs[i], mtp_index.positions[i], mtp_index.n_kv, row);
            }
        }
    }
    mtp_index.tensor = nullptr;
}

bool llama_context::mtp_draft_step(int32_t step) {
    if (model.arch != LLM_ARCH_GLM5NEXT || cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP ||
        model.hparams.n_layer_nextn != 1 || !memory) return false;
    auto * draft = static_cast<llama_memory_hybrid *>(memory.get())->get_mtp_index();
    if (step > 0) mtp_index_capture();
    mtp_index.tensor = nullptr;
    draft->advance(step);
    return true;
}

bool llama_mtp_draft_step(llama_context * ctx, int32_t step) {
    return ctx && ctx->mtp_draft_step(step);
}

bool llama_context::set_mtp_graph_reuse(int32_t n_max) {
    // Allow retained graph slots for multi-token verify shapes on GLM5NEXT MTP and Inkling DSpark.
    const bool allow = (model.arch == LLM_ARCH_GLM5NEXT && model.hparams.n_layer_nextn == 1) ||
                       (model.arch == LLM_ARCH_INKLING2 && model.hparams.n_layer_nextn == 0 && cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) ||
                       llama_model_is_inkling_draft(model) || model.arch == LLM_ARCH_DFLASH;
    if (!allow || n_max < 0) { return false; }
    const uint32_t seq_tokens = n_max == 0 ? 0 : std::min<uint64_t>(uint64_t(n_max) + 1, cparams.n_ubatch);
    if (seq_tokens != graph_slot_mtp_seq_tokens) {
        graph_slot_mtp_seq_tokens = seq_tokens;
        graph_slot_max_rows = std::max<uint32_t>(graph_slot_max_tokens,
                std::min<uint64_t>(uint64_t(seq_tokens)*cparams.n_seq_max, cparams.n_ubatch));
        sched_need_reserve = true;
    }
    return true;
}

bool llama_set_mtp_graph_reuse(llama_context * ctx, int32_t n_max) {
    return ctx && ctx->set_mtp_graph_reuse(n_max);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize_outputs();

    return ctx->get_embeddings_nextn();
}

bool llama_set_nextn_source(llama_context * ctx_dft, llama_context * ctx_tgt, int32_t n_keep) {
    if (ctx_dft == nullptr || ctx_tgt == nullptr || ctx_dft == ctx_tgt) {
        return false;
    }
    return ctx_tgt->nextn_bind(*ctx_dft, n_keep);
}

bool llama_nextn_keep_rows(llama_context * ctx, llama_seq_id seq, const int32_t * rows, int32_t n) {
    return ctx->nextn_keep_rows(seq, rows, n, 0);
}

bool llama_nextn_keep_rows_at(llama_context * ctx, llama_seq_id seq, const int32_t * rows, int32_t n, int32_t dst_offset) {
    return ctx->nextn_keep_rows(seq, rows, n, dst_offset);
}

int32_t llama_nextn_kept_row(const llama_context * ctx, llama_seq_id seq, int32_t row) {
    return ctx->nextn_kept_row(seq, row);
}

bool llama_nextn_kept_get(llama_context * ctx, int32_t ref, float * dst) {
    return ctx->nextn_kept_get(ref, dst);
}

bool llama_nextn_kept_set(llama_context * ctx, int32_t ref, const float * src) {
    return ctx->nextn_kept_set(ref, src);
}

int32_t llama_get_nextn_store_rows(const llama_context * ctx_tgt) {
    return ctx_tgt->nextn_store_rows();
}

void llama_set_nextn_h_rows(llama_context * ctx_dft, const int32_t * src, int32_t n, const float * carry, int32_t n_carry) {
    ctx_dft->nextn_set_h_rows(src, n, carry, n_carry);
}

bool llama_get_embeddings_nextn_row_list(llama_context * ctx_tgt, const int32_t * rows, int32_t n, float * dst) {
    return ctx_tgt->nextn_get_rows(rows, n, dst);
}

int64_t llama_get_nextn_rows_to_host(const llama_context * ctx_tgt) {
    return ctx_tgt->nextn_rows_to_host();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize_outputs();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

void llama_set_output_candidates(llama_context * ctx, int32_t k) {
    ctx->set_output_candidates(k);
}

void llama_set_seq_candidates(llama_context * ctx, llama_seq_id seq_id, bool enable) {
    ctx->set_seq_candidates(seq_id, enable);
}

bool llama_supports_seq_greedy_candidates(const llama_context * ctx) {
    return ctx->supports_seq_greedy_candidates();
}

void llama_set_output_skip(llama_context * ctx, int32_t n) {
    ctx->set_output_skip(n);
}

void llama_set_seq_greedy_skip(llama_context * ctx, llama_seq_id seq_id, const llama_token * ids, int32_t n_ids) {
    ctx->set_seq_greedy_skip(seq_id, ids, n_ids);
}

bool llama_set_seq_greedy_candidates(llama_context * ctx, llama_seq_id seq_id) {
    return ctx->set_seq_greedy_candidates(seq_id);
}

bool llama_set_seq_greedy_skip_candidates(llama_context * ctx, llama_seq_id seq_id, bool top_k_fallback) {
    return ctx->set_seq_greedy_candidates(seq_id, top_k_fallback);
}

bool llama_set_seq_temp_sample(llama_context * ctx, llama_seq_id seq_id, float temp, uint32_t seed) {
    return ctx->set_seq_temp_sample(seq_id, temp, seed);
}

bool llama_supports_seq_temp_reject(const llama_context * ctx) {
    return ctx->supports_seq_temp_reject();
}

void llama_set_seq_reject_row(llama_context * ctx, llama_seq_id seq_id, llama_pos pos, llama_token draft,
        const llama_token_data * q, size_t n_q, float u_accept, float u_residual) {
    ctx->set_seq_reject_row(seq_id, pos, draft, q, n_q, u_accept, u_residual);
}

void llama_set_seq_sample_seed(llama_context * ctx, llama_seq_id seq_id, uint32_t seed) {
    ctx->set_seq_sample_seed(seq_id, seed);
}

llama_sampling_row llama_get_sampling_row_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    llama_sampling_row row = {};
    row.token = LLAMA_TOKEN_NULL;
    if (ctx->get_candidates_ith(i, row)) {
        return row;
    }
    row.token = ctx->get_sampled_token_ith(i);
    row.sampled_logits = ctx->get_sampled_logits_ith(i);
    row.sampled_probs = ctx->get_sampled_probs_ith(i);
    row.candidates = ctx->get_sampled_candidates_ith(i);
    row.n_sampled_logits = ctx->get_sampled_logits_count(i);
    row.n_sampled_probs = ctx->get_sampled_probs_count(i);
    row.n_candidates = ctx->get_sampled_candidates_count(i);
    if (!row.sampled_logits && !row.sampled_probs && ctx->get_logits()) {
        row.logits = ctx->get_logits_ith(i);
    }
    return row;
}

llama_sampling_row_route llama_get_sampling_row_route_ith(llama_context * ctx, int32_t i) {
    return ctx->get_sampling_row_route_ith(i);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

int64_t llama_memory_seq_free_cells(llama_memory_t mem, llama_seq_id seq_id) {
    if (auto * hybrid = dynamic_cast<llama_memory_hybrid *>(mem)) {
        mem = hybrid->get_mem_attn();
    } else if (auto * hybrid = dynamic_cast<llama_memory_hybrid_iswa *>(mem)) {
        mem = hybrid->get_mem_attn();
    }
    if (auto * swa = dynamic_cast<llama_kv_cache_iswa *>(mem)) {
        mem = swa->get_base();
    }
    auto * kv = dynamic_cast<llama_kv_cache *>(mem);
    if (!kv) {
        return -1;
    }
    const auto & cells = kv->get_cells(seq_id);
    return cells.size() - cells.get_used();
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

bool llama_memory_seq_lost(llama_memory_t mem, llama_seq_id seq_id) {
    if (!mem) {
        return false;
    }

    return mem->seq_lost(seq_id);
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_seq_size_info(const llama_context * ctx, llama_state_seq_size * info) {
    *info = {};
    const auto add_iswa = [&](const llama_kv_cache_iswa & cache) {
        cache.get_base()->add_state_seq_size(*info);
        cache.get_swa()->add_state_seq_size(*info);
    };
    const auto * memory = ctx->get_memory();
    if (const auto * kv = dynamic_cast<const llama_kv_cache *>(memory)) {
        kv->add_state_seq_size(*info);
    } else if (const auto * iswa = dynamic_cast<const llama_kv_cache_iswa *>(memory)) {
        add_iswa(*iswa);
    } else if (const auto * hybrid_iswa = dynamic_cast<const llama_memory_hybrid_iswa *>(memory)) {
        add_iswa(*hybrid_iswa->get_mem_attn());
        info->fixed_bytes_per_seq = hybrid_iswa->get_mem_recr()->state_seq_row_bytes();
    } else if (const auto * hybrid = dynamic_cast<const llama_memory_hybrid *>(memory)) {
        hybrid->get_mem_attn()->add_state_seq_size(*info);
        if (const auto * idx = hybrid->get_mem_idx()) {
            idx->add_state_seq_size(*info);
        }
        if (const auto * hybrid_idx = dynamic_cast<const llama_memory_hybrid_idx *>(hybrid)) {
            if (const auto * idx = hybrid_idx->get_mem_idx()) {
                idx->add_state_seq_size(*info);
            }
        }
        info->fixed_bytes_per_seq = hybrid->get_mem_recr()->state_seq_row_bytes();
    } else if (const auto * recurrent = dynamic_cast<const llama_memory_recurrent *>(memory)) {
        info->fixed_bytes_per_seq = recurrent->state_seq_row_bytes();
    } else {
        return false;
    }
    return true;
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    // a save or a restore of one of the batch's sequences that still copies is waited for: the decode reads the rows a restore writes, and writes state a save reads
    ctx->state_async_wait(batch);

    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    return llama_process_with_status(ctx, type, batch, nullptr);
}

int32_t llama_process_with_status(llama_context * ctx, llama_process_type type, llama_batch_ext * batch, bool * decode_completed) {
    if (decode_completed) {
        *decode_completed = false;
    }
    // a save or a restore of one of the batch's sequences that still copies is waited for, as llama_decode does
    if (ctx->state_async_pending(-1)) {
        for (const auto & tok : batch->tokens) {
            for (const llama_seq_id seq_id : tok.seq_ids) {
                ctx->state_async_wait(seq_id);
            }
        }
    }

    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch, decode_completed);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

uint64_t llama_context_step_epoch(const struct llama_context * ctx) {
    return ctx ? ctx->step_context_epoch() : 0;
}

llama_step_id llama_context_last_step_id(const struct llama_context * ctx) {
    return ctx ? ctx->last_step_id() : llama_step_id{};
}

llama_step_result<llama_step_future> llama_context_decode_async_step(
        struct llama_context * ctx,
        const struct llama_batch_ext & batch_inp,
        uint64_t trace_key) {
    if (!ctx) {
        return llama_step_result<llama_step_future>::failure(LLAMA_STEP_ERR_INVALID_PLAN);
    }
    return ctx->decode_async_step(batch_inp, trace_key);
}

llama_step_result<llama_step_future> llama_context_encode_async_step(
        struct llama_context * ctx,
        const struct llama_batch_ext & batch_inp,
        uint64_t trace_key) {
    if (!ctx) {
        return llama_step_result<llama_step_future>::failure(LLAMA_STEP_ERR_INVALID_PLAN);
    }
    return ctx->encode_async_step(batch_inp, trace_key);
}

llama_step_result<llama_device_handoff_lease> llama_context_acquire_device_handoff(
        struct llama_context * ctx,
        llama_seq_id           seq_id,
        int32_t                first_row,
        int32_t                n_rows,
        int64_t                ring_dst_row,
        uint64_t               ring_generation) {
    if (!ctx) {
        return llama_step_result<llama_device_handoff_lease>::failure(LLAMA_STEP_ERR_INVALID_PLAN);
    }
    return ctx->acquire_last_step_device_handoff(seq_id, first_row, n_rows, ring_dst_row, ring_generation);
}

bool llama_context_finish_step_events(struct llama_context * ctx) {
    return ctx ? ctx->finish_step_events() : false;
}

bool llama_context_has_active_host_readers(const struct llama_context * ctx) {
    return ctx ? ctx->has_active_host_output_readers() : false;
}

void llama_context_set_readback_hook_for_test(struct llama_context * ctx, std::function<void(llama_step_id)> hook) {
    ctx->readback_hook_for_test = std::move(hook);
}

void llama_context_fail_step_for_test(struct llama_context * ctx, llama_step_id id) {
    ctx->fail_step_for_test(id);
}
