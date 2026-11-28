// The meta backend (-sm tensor) reduces a prompt's activations across the two devices with the internal AllReduce. A
// reduction of 1 MB or more on the wire goes over the copy engines (ggml_cuda_ar_allreduce_copy_impl): each device
// copies its share to pinned host memory, copies its peer's share back from there, and adds it. Each device must end
// with the sum of both shares, whichever device reaches the reduction first, and at every reduction of a sequence that
// reuses the same staging, scratch and event slots.
//
// A stack of feed-forward layers, x = x + down(up(x)), is split over two devices with the up rows and the down columns
// cut unevenly, the first device light (32 rows) in even layers and the second in odd layers, so the device that
// reaches each reduction first changes from one reduction to the next. The late device's share is still being copied
// out when its peer's has long arrived. Three graphs take x of 256, 640 and 4,100 columns: 1 MB, 2.5 MB and 16 MB on the
// BF16 wire, and 2 MB, 5 MB and 33.6 MB on the F32 wire, which is past one pass of the 32 MB staging. They are evaluated
// A, B, C, A, B, C with a new x each time, and every output is compared with the CPU's. Four passes: the BF16 wire and
// the F32 wire (GGML_CUDA_AR_BF16_THRESHOLD=0, where each device's share is reduced in place, so a share overwritten
// before it was copied out reaches the peer already summed), each with the receives beside the sends and then after
// them (GGML_CUDA_AR_COPY_ONE_STREAM=1, the order before). The same kernels add the same bytes in both orders, so each
// output after the sends must equal the one beside them bit for bit: a race that reaches a single chunk shows there,
// though its error can stay under the CPU comparison's bar. Those passes stage through host memory
// (GGML_CUDA_AR_COPY_PEER=0). A third pass on each wire takes the default: where the two cards can map each other's
// memory (the pipeline's LL card-to-card limit is above 0), each copies its share once, straight into a receive buffer
// on its peer, and its pipeline must say its receives are card to card; where they cannot, it stages as before. Its
// outputs must equal the pass beside the sends bit for bit, since the same kernel adds the same bytes. Each pass must
// initialize the internal AllReduce pipeline in its own order. On the first two GPUs, or on the first GPU twice; with
// no GPU the test is skipped.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define TEST_HAS_NVTX 1
#else
#define TEST_HAS_NVTX 0
#endif

static constexpr int64_t n_embd  = 2048;
static constexpr int64_t n_ff    = 4096;
static constexpr int64_t n_lo    = 32; // up rows and down columns on the light device
static constexpr int     n_layer = 4;

static constexpr int     n_graphs        = 3;
static constexpr int64_t n_tok[n_graphs] = {256, 640, 4100};
static constexpr int     order[]         = {0, 1, 2, 0, 1, 2};
static constexpr int     n_evals         = sizeof(order)/sizeof(order[0]);

static ggml_backend_meta_split_state split_by_name(const ggml_tensor * tensor, void * /*userdata*/) {
    const bool up = strncmp(tensor->name, "up.", 3) == 0;
    if (up || strncmp(tensor->name, "down.", 5) == 0) {
        const int il = atoi(tensor->name + (up ? 3 : 5));
        // up: [n_embd, n_ff], its rows; down: [n_ff, n_embd], its columns
        ggml_backend_meta_split_state split_state = {
            up ? GGML_BACKEND_SPLIT_AXIS_1 : GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
        split_state.ne[0] = il % 2 == 0 ? n_lo : n_ff - n_lo;
        split_state.ne[1] = n_ff - split_state.ne[0];
        return split_state;
    }
    return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
}

static int  n_pipelines       = 0;     // "initialized AllReduce pipeline" lines logged
static bool last_one_stream   = false; // the last one's copy-engine receives run after its sends
static bool last_card_to_card = false; // the last one's copy-engine receives come card to card
// the last one's copy-engine receives through host memory at three ranks or more: 1 in rank order on one stream, 0 on a
// stream a peer, -1 where it did not say (two ranks, or card to card)
static int  last_recv_rank_order = -1;
static bool last_p2p          = false; // the last one's cards map each other's memory: its LL card-to-card limit is above 0
static bool last_gather_peer  = false;
static bool last_owner_slice  = false;
// from the last pipeline freed: its reductions on the chunked kernel that moved card to card and through host memory
static bool               last_chunked_seen = false;
static unsigned long long last_chunked_peer = 0;
static unsigned long long last_chunked_host = 0;
static bool               last_split_seen = false; // and its reductions that went to owners and were gathered from them
static unsigned long long last_split      = 0;
static uint64_t n_host_slice_gathers = 0;
static uint64_t n_copy_gathers = 0;
static uint64_t n_nccl_slice_gathers = 0;
static std::atomic<int> n_captures{0};
static std::atomic<int> n_nccl_fallbacks{0};

static void log_cb(ggml_log_level level, const char * text, void * /*user_data*/) {
    if (strstr(text, "falling back to internal AllReduce") != nullptr) { ++n_nccl_fallbacks; }
    if (strstr(text, "owner-slice-peer") != nullptr) {
        last_owner_slice = true;
    }
    if (strstr(text, "copy-engine receives in rank order on one stream") != nullptr) { last_recv_rank_order = 1; }
    if (strstr(text, "copy-engine receives on a stream a peer") != nullptr) { last_recv_rank_order = 0; }
    if (strstr(text, "initialized AllReduce pipeline") != nullptr) {
        n_pipelines++;
        last_recv_rank_order = -1;
        last_one_stream   = strstr(text, "receives after the sends") != nullptr;
        last_card_to_card = strstr(text, "receives card to card") != nullptr;
        last_gather_peer = strstr(text, "large gather card to card") != nullptr;
        last_owner_slice = strstr(text, "owner-slice-peer") != nullptr;
        const char * ll   = strstr(text, "LL card to card up to ");
        unsigned long long ll_bytes = 0;
        last_p2p = ll != nullptr && sscanf(ll, "LL card to card up to %llu", &ll_bytes) == 1 && ll_bytes > 0;
        fputs(text, stderr);
    }
    unsigned long long nccl_gathers;
    if (strstr(text, " native NCCL slice gathers scheduled") && sscanf(text, "%*s %llu", &nccl_gathers) == 1) {
        n_nccl_slice_gathers += nccl_gathers;
    }
    unsigned long long host_gathers;
    if (strstr(text, " host-sliced gathers scheduled") && sscanf(text, "ggml_cuda_ar_pipeline_free: %llu", &host_gathers) == 1) {
        n_host_slice_gathers += host_gathers;
    }
    unsigned long long copy_gathers;
    if (strstr(text, " copy-engine gathers scheduled") && sscanf(text, "ggml_cuda_ar_pipeline_free: %llu", &copy_gathers) == 1) {
        n_copy_gathers += copy_gathers;
    }
    if (const char * chunked = strstr(text, "on the chunked kernel ")) {
        last_chunked_seen = sscanf(chunked, "on the chunked kernel %llu card to card, %llu through host memory",
                                   &last_chunked_peer, &last_chunked_host) == 2;
    }
    if (const char * split = strstr(text, "ggml_cuda_ar_pipeline_free: "); split && strstr(split, " split reductions")) {
        last_split_seen = sscanf(split, "ggml_cuda_ar_pipeline_free: %llu split reductions", &last_split) == 1;
    }
    if (strstr(text, "ggml_backend_cuda_capture_end") && strstr(text, " nodes, ")) { ++n_captures; }
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

// the layers over the weights in ctx_w, on an input of n_tok columns
struct ffn_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph  * gf  = nullptr;
    ggml_tensor  * x   = nullptr;
    ggml_tensor  * out = nullptr;

    ffn_graph(const std::vector<ggml_tensor *> & up, const std::vector<ggml_tensor *> & down, int64_t n_tok) {
        const ggml_init_params params = {
            /*.mem_size   =*/ (4*n_layer + 2)*ggml_tensor_overhead() + ggml_graph_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx = ggml_init(params);
        x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tok);
        ggml_set_input(x);
        ggml_tensor * cur = x;
        for (int il = 0; il < n_layer; il++) {
            ggml_tensor * h = ggml_mul_mat(ctx, up[il], cur);
            ggml_tensor * y = ggml_mul_mat(ctx, down[il], h);
            cur = ggml_add(ctx, y, cur);
        }
        out = cur;
        ggml_set_output(out);
        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
    }

    ~ffn_graph() {
        ggml_free(ctx);
    }
};

// the weights, in a buffer of buft
struct ffn_weights {
    ggml_context *             ctx = nullptr;
    ggml_backend_buffer_t      buf = nullptr;
    std::vector<ggml_tensor *> up;
    std::vector<ggml_tensor *> down;

    ffn_weights(ggml_backend_buffer_type_t buft, const std::vector<std::vector<float>> & data) {
        const ggml_init_params params = {
            /*.mem_size   =*/ 2*n_layer*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx = ggml_init(params);
        for (int il = 0; il < n_layer; il++) {
            up.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_ff));
            ggml_format_name(up.back(), "up.%d", il);
            down.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_ff, n_embd));
            ggml_format_name(down.back(), "down.%d", il);
        }
        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        GGML_ASSERT(buf != nullptr);
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int il = 0; il < n_layer; il++) {
            ggml_backend_tensor_set(up[il],   data[2*il + 0].data(), 0, ggml_nbytes(up[il]));
            ggml_backend_tensor_set(down[il], data[2*il + 1].data(), 0, ggml_nbytes(down[il]));
        }
    }

    ~ffn_weights() {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
};

// the graphs over one set of weights, each allocated once by a scheduler of its own, as llama.cpp's graph slots are
struct ffn_stack {
    ffn_weights                             w;
    std::vector<std::unique_ptr<ffn_graph>> graphs;
    std::vector<ggml_backend_sched_t>       scheds;

    ffn_stack(ggml_backend_t * backends, int n_backends, ggml_backend_buffer_type_t buft,
              const std::vector<std::vector<float>> & w_data) : w(buft, w_data) {
        for (int k = 0; k < n_graphs; k++) {
            graphs.push_back(std::make_unique<ffn_graph>(w.up, w.down, n_tok[k]));
            scheds.push_back(ggml_backend_sched_new(backends, nullptr, n_backends, GGML_DEFAULT_GRAPH_SIZE, false, true));
            GGML_ASSERT(ggml_backend_sched_alloc_graph(scheds.back(), graphs.back()->gf));
        }
    }

    std::vector<float> compute(int k, const std::vector<float> & x) {
        ffn_graph & g = *graphs[k];
        ggml_backend_tensor_set(g.x, x.data(), 0, ggml_nbytes(g.x));
        GGML_ASSERT(ggml_backend_sched_graph_compute(scheds[k], g.gf) == GGML_STATUS_SUCCESS);
        std::vector<float> out(ggml_nelements(g.out));
        ggml_backend_tensor_get(g.out, out.data(), 0, ggml_nbytes(g.out));
        return out;
    }

    ~ffn_stack() {
        for (auto * sched : scheds) {
            ggml_backend_sched_free(sched);
        }
    }
};

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static double nmse(const std::vector<float> & ref, const std::vector<float> & v) {
    double err = 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        err += (v[i] - ref[i])*(v[i] - ref[i]);
        sum += ref[i]*ref[i];
    }
    return err/sum;
}

static ggml_backend_meta_split_state mirrored(const ggml_tensor *, void *) {
    return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
}

// The Q8 wire's block, as ggml-cuda's allreduce-q8.cuh lays it out: 32 elements in 36 bytes.
static constexpr int64_t q8_block_elems = 32;
static constexpr int64_t q8_block_bytes = 36;

// A share as the Q8 wire carries it (GGML_CUDA_AR_WIRE_Q8=1), in place, as allreduce-q8.cuh states it: by block of 32,
// the step d is the block's largest magnitude a over 127, rounded; one bit pattern up where d is subnormal and d*127
// falls short of a, one down where d*127 is infinite. An element is d times its count of steps, the nearest integer to
// x/d, ties to even, within +-127, so a count of zero gives +0. Each division and product is one F32 operation, none
// merged with another, as the kernels keep theirs. False where an element lands more than half a step from the share's.
// A block that holds a NaN or an infinity crosses as NaN in every element, and is not held to the half step.
static bool not_finite(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x7fffffffu) >= 0x7f800000u;
}

static bool q8_wire_values(std::vector<float> & x) {
    bool ok = true;
    const int64_t ne = (int64_t) x.size();
    for (int64_t begin = 0; begin < ne; begin += q8_block_elems) {
        const int64_t end = std::min(ne, begin + q8_block_elems);
        if (std::any_of(x.begin() + begin, x.begin() + end, not_finite)) {
            std::fill(x.begin() + begin, x.begin() + end, NAN);
            continue;
        }
        float a = 0.0f;
        for (int64_t j = begin; j < end; ++j) { a = std::max(a, fabsf(x[j])); }
        volatile float d_rounded = a/127.0f;
        float d = d_rounded;
        volatile float back = d*127.0f;
        if (d < FLT_MIN && back < a) {
            d = nextafterf(d, INFINITY);
            back = d*127.0f;
        }
        if (std::isinf((float) back)) {
            d = nextafterf(d, 0.0f);
        }
        for (int64_t j = begin; j < end; ++j) {
            int q = 0;
            if (d > 0.0f) {
                volatile float steps = x[j]/d;
                q = std::min(127, std::max(-127, (int) nearbyintf(steps)));
            }
            volatile float y = d*(float) q;
            ok = ok && fabs((double) y - (double) x[j]) <= 0.5001*(double) d;
            x[j] = y;
        }
    }
    return ok;
}

// Bit for bit, but a NaN equals any NaN: the host's sum keeps an operand's NaN and a card's gives its own.
static bool same_values(const std::vector<float> & a, const std::vector<float> & b) {
    if (memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0) {
        return true;
    }
    const auto is_nan = [](float v) {
        uint32_t bits;
        memcpy(&bits, &v, sizeof(bits));
        return (bits & 0x7fffffffu) > 0x7f800000u;
    };
    for (size_t j = 0; j < a.size(); ++j) {
        if (memcmp(&a[j], &b[j], sizeof(float)) != 0 && !(is_nan(a[j]) && is_nan(b[j]))) {
            return false;
        }
    }
    return true;
}

// Several gathers in one graph, followed by replay with new data, exercise the shared parity ring across captures.
static bool test_gather_graph(std::vector<ggml_backend_dev_t> devices, int64_t rows, int64_t width = 4096, bool striped = false, bool equal = false) {
    auto * meta = ggml_backend_meta_device(devices.data(), devices.size(), mirrored, nullptr);
    auto * backend = ggml_backend_dev_init(meta, nullptr);
    auto * ctx = ggml_init({64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, striped ? rows : width, striped ? width : rows);
    std::vector<int64_t> owned(devices.size(), 0);
    if (equal) {
        GGML_ASSERT(input->ne[1] % devices.size() == 0);
        std::fill(owned.begin(), owned.end(), input->ne[1]/devices.size());
    } else {
        owned.front() = striped ? width/4 : 1;
        owned.back() = input->ne[1] - owned.front();
    }
    ggml_backend_meta_split_input(input, 1, owned.data(), owned.size());
    ggml_set_input(input);
    ggml_tensor * out = input;
    for (int step = 0; step < 4; ++step) {
        out = ggml_scale(ctx, out, 2.0f);
        if (striped) { out = ggml_cont(ctx, ggml_transpose(ctx, out)); }
        out = ggml_backend_meta_gather(ctx, out);
        if (striped) { out = ggml_cont(ctx, ggml_transpose(ctx, out)); }
        if (step != 3) {
            std::rotate(owned.begin(), owned.begin() + 1, owned.end());
            out = ggml_backend_meta_scatter(ctx, out, 1, owned.data(), owned.size());
        }
    }
    ggml_set_output(out);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto * cpu = ggml_backend_cpu_init();
    ggml_backend_t backends[] = {backend, cpu};
    auto * sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    ggml_backend_sched_set_tensor_backend(sched, input, backend);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(graph, i), backend);
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));
    std::vector<float> values(ggml_nelements(input)), got(values.size());
    bool ok = true;
    const int captures_before = n_captures;
    for (int iteration = 0; iteration < 6; ++iteration) {
        for (size_t j = 0; j < values.size(); ++j) { values[j] = float(int((j + iteration*7) % 1024) - 512); }
        ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
        const bool ran = ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
        ok = ok && ran;
        if (!ran) { break; }
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        for (size_t j = 0; j < got.size(); ++j) { ok = ok && got[j] == 16.0f*values[j]; }
    }
    const bool captured = n_captures > captures_before;
    printf("%s: %zu-rank gather graph, %lld rows of %lld, rotating empty ranks, values %s, %d captures\n",
        ok && captured ? "ok" : "FAIL", devices.size(), (long long) rows, (long long) width, ok ? "equal" : "differ", n_captures.load() - captures_before);
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_free(backend);
    ggml_backend_free(cpu);
    return ok && captured;
}

// Direct collectives check every rank, including tails and inactive ranks. The graph tests below check delayed producers.
static int test_direct(const std::vector<ggml_backend_dev_t> & devices, bool require_p2p) {
    const int n = (int) devices.size();
    auto reg = ggml_backend_dev_backend_reg(devices[0]);
    auto init = (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_init");
    auto free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_free");
    auto sum  = (ggml_backend_comm_allreduce_tensor_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_tensor");
    auto gather = (ggml_backend_comm_allgather_tensor_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allgather_tensor");
    auto owned = (ggml_backend_comm_reduce_owned_tensor_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_reduce_owned_tensor");
    GGML_ASSERT(init && free && sum && gather);
    if (!owned) {
        fprintf(stderr, "FAIL: %s has no reduce to owners\n", ggml_backend_reg_name(reg));
        return 1;
    }
    std::vector<ggml_backend_t> backends(n);
    for (int rank = 0; rank < n; ++rank) {
        backends[rank] = ggml_backend_dev_init(devices[rank], nullptr);
        GGML_ASSERT(backends[rank]);
    }
    struct route {
        const char * name;
        const char * ll;
        const char * p2p;
        const char * copy;
        bool one_stream;
        bool tail_legacy; // GGML_CUDA_AR_COPY_TAIL_LEGACY=1: a payload's remainder as a chunk of its own
        bool recv_legacy; // GGML_CUDA_AR_RECV_RANK_ORDER_LEGACY=1: a rank takes its peers' shares in on one stream, in rank order
        bool recv_all;    // GGML_CUDA_AR_RECV_STREAMS_MIN_BYTES=0: on a stream a peer at every size, not from 64 KB on the wire
    };
    const route routes[] = {
        {"host LL",      "1048576", "0",       "0", false, false, false, false},
        {"host chunked", "0",       "0",       "0", false, false, false, false},
        {"peer LL",      "0",       "1048576", "0", false, false, false, false},
        {"host copy",    "0",       "0",       "1", false, false, false, false},
        // the copy engines' chunks as they were cut before the payload was cut into equal ones: 69*4096 + 3 on the BF16
        // wire is a chunk and a tail of 40,966 bytes here and one chunk on every other copy route
        {"host copy tails", "0",    "0",       "1", false, true, false, false},
        {"host serial",  "0",       "0",       "1", true,  false, false, false},
        // at three ranks or more a rank takes each peer's share in on a stream of its own, as its sender stages it; this
        // is the one stream and the rank order before, which must add the same bytes
        {"host copy rank order", "0", "0",    "1", false, false, true, false},
        // the streams from the first byte: a short reduction keeps the one stream and the rank order otherwise, so
        // "host copy" crosses from the order to the streams and back as its sizes go, and this takes every size on them
        {"host copy streams", "0", "0",       "1", false, false, false, true},
        {"peer copy",    "0",       "1048576", "1", false, false, false, false},
        {"owner-slice",  "0",       "1048576", "0", false, false, false, false},
        // past the LL and short of the copy engines, where the cards map each other's memory: a -sm dp verify's expert
        // reduce (36 to 108 rows of 4096, up to 864 KB on the BF16 wire) used to stage through host memory, crossing
        // the link twice and reading it back at about 3.5 GB/s; its shares now go card to card, through the inboxes
        // the gathers use, and the receivers add the same bytes in the same order
        {"peer chunked", "0",       "16",      "0", false, false, false, false},
        {"owner chunked", "0",      "16",      "0", false, false, false, false},
    };
    bool ok = true;
    enum { WIRE_F32, WIRE_BF16, WIRE_Q8 };
    for (const int wire : {WIRE_F32, WIRE_BF16, WIRE_Q8}) {
        const bool bf16 = wire != WIRE_F32;
        for (const auto & route : routes) {
            // GGML_CUDA_AR_WIRE_Q8=1 puts the copy engines' reductions to every rank on the Q8 wire and nothing else: the
            // reduce to owners and the gather keep theirs, and so does every other route, which the chunked one shows.
            const bool q8 = wire == WIRE_Q8 && route.copy[0] == '1';
            if (wire == WIRE_Q8 && !q8 && strcmp(route.name, "host chunked") != 0) { continue; }
            const char * wire_name = q8 ? "Q8" : wire == WIRE_Q8 ? "BF16 under the Q8 switch" : bf16 ? "BF16" : "F32";
            set_env("GGML_CUDA_AR_COPY_ENGINE_CAPTURE", "0");
            set_env("GGML_CUDA_AR_WIRE_Q8", wire == WIRE_Q8 ? "1" : nullptr);
            set_env("GGML_CUDA_AR_BF16_THRESHOLD", bf16 ? "1" : "0");
            set_env("GGML_CUDA_AR_LL_MAX_BYTES", route.ll);
            set_env("GGML_CUDA_AR_P2P_MAX_BYTES", route.p2p);
            set_env("GGML_CUDA_AR_COPY_THRESHOLD", route.copy);
            set_env("GGML_CUDA_AR_COPY_ONE_STREAM", route.one_stream ? "1" : "0");
            set_env("GGML_CUDA_AR_COPY_TAIL_LEGACY", route.tail_legacy ? "1" : nullptr);
            set_env("GGML_CUDA_AR_RECV_RANK_ORDER_LEGACY", route.recv_legacy ? "1" : nullptr);
            set_env("GGML_CUDA_AR_RECV_STREAMS_MIN_BYTES", route.recv_all ? "0" : nullptr);
            set_env("GGML_CUDA_AR_COPY_PEER", "1");
            const bool owner_requested = strcmp(route.name, "owner-slice") == 0 || strcmp(route.name, "owner chunked") == 0;
            set_env("GGML_CUDA_AR_GATHER_OWNER_SLICES", owner_requested ? "1" : "0");
            const int before = n_pipelines;
            void * comm = init(backends.data(), backends.size());
            if (!comm || n_pipelines != before + 1 || n_nccl_fallbacks != 0) {
                fprintf(stderr, "FAIL: %d-rank internal pipeline did not initialize\n", n);
                if (comm) { free(comm); }
                for (auto backend : backends) { ggml_backend_free(backend); }
                return 1;
            }
            const bool peer_requested = route.p2p[0] != '0';
            const bool peer_active = last_p2p;
            if (last_one_stream != route.one_stream || (!peer_requested && (last_p2p || last_card_to_card)) ||
                    (peer_requested && require_p2p && (!last_p2p || !last_gather_peer ||
                        (route.copy[0] == '1' && !last_card_to_card) || (owner_requested && !last_owner_slice)))) {
                fprintf(stderr, "FAIL: %d-rank %s did not select the required transport\n", n, route.name);
                free(comm);
                for (auto backend : backends) { ggml_backend_free(backend); }
                return 1;
            }
            if (n > 2 && !last_card_to_card && last_recv_rank_order != (route.one_stream || route.recv_legacy ? 1 : 0)) {
                fprintf(stderr, "FAIL: %d-rank %s: the copy-engine receives are not in the order asked for (%d)\n", n, route.name,
                        last_recv_rank_order);
                free(comm);
                for (auto backend : backends) { ggml_backend_free(backend); }
                return 1;
            }
            void * pair_comm = nullptr;
            if (n > 2) {
                const int before_pair = n_pipelines;
                pair_comm = init(backends.data(), 2);
                if (!pair_comm || n_pipelines != before_pair + 1) {
                    fprintf(stderr, "FAIL: two-rank reference pipeline did not initialize\n");
                    if (pair_comm) { free(pair_comm); }
                    free(comm);
                    for (auto backend : backends) { ggml_backend_free(backend); }
                    return 1;
                }
            }
            std::vector<int64_t> sizes = {1, 3, 17, 4097, 131079, 23*4096, 69*4096 + 3, 512*4096 + 3};
            if (q8) {
                // sizes about one block, and a last block of one element past a slice of whole blocks: the wire's 32 MB
                // hold 932,067 blocks of 36 bytes
                sizes = {1, 3, 17, 31, 32, 33, 4097, 131079, 23*4096, 69*4096 + 3, 512*4096 + 3,
                         32*1024*1024/q8_block_bytes*q8_block_elems + 1};
            } else if (route.copy[0] == '1') {
                sizes.push_back(32*1024*1024/(bf16 ? 2 : 4) + 3);
            }
            if (route.copy[0] == '1') {
                // a short reduction after the long ones: from a stream a peer back to the one stream and the rank order
                sizes.push_back(5);
            }
            for (const int64_t ne : sizes) {
                bool case_ok = true;
                std::vector<ggml_context *> contexts(n);
                std::vector<ggml_tensor *> tensors(n);
                std::vector<ggml_backend_buffer_t> buffers(n);
                for (int rank = 0; rank < n; ++rank) {
                    contexts[rank] = ggml_init({ggml_tensor_overhead(), nullptr, true});
                    tensors[rank] = ggml_new_tensor_1d(contexts[rank], GGML_TYPE_F32, ne);
                    buffers[rank] = ggml_backend_alloc_ctx_tensors(contexts[rank], backends[rank]);
                    GGML_ASSERT(buffers[rank]);
                }
                std::vector<float> input(ne), expected(ne), output(ne), first(ne), share(q8 ? ne : 0);
                const auto value = [](int rank, int64_t j, int iteration) {
                    if (iteration == 6 && rank >= 2) { return 0.0f; }
                    if (j % 17 == 0) { return rank == 0 ? 1e20f : rank == 1 ? -1e20f : (float) rank; }
                    return (float) ((j*13 + rank*7 + iteration) % 41 - 20) / 7.0f;
                };
                // The Q8 wire's shares, by block of 32: the values above over nine octaves, a block and a rank to its own, so
                // each rank's scale differs; one block in eight with the outliers, which take ranks 0 and 1's whole range
                // and cancel; one of zeros on every other rank; one with its range in a single element; one of whole
                // counts of the smallest subnormal, whose step rounds to zero before it is raised; one across the
                // smallest normal, whose step is subnormal; and one where a rank holds the largest finite value and no
                // other rank adds to it. In iterations 1 and 3 one block in three starts with a NaN or an infinity on
                // one rank, the vector's last block among them at some sizes: the block's sum is NaN on every rank and
                // the blocks beside it are as without it. Iteration 3 leaves one rank out, with what it holds.
                const auto value_q8 = [n](int rank, int64_t j, int iteration) {
                    if (iteration == 6 && rank >= 2) { return 0.0f; }
                    const int64_t block = j/q8_block_elems;
                    if ((iteration == 1 || iteration == 3) && block % 3 == 0 && j % q8_block_elems == 0 &&
                            rank == (int) (block/3 % n)) {
                        return block/3 % 2 == 0 ? NAN : block/3 % 4 == 1 ? INFINITY : -INFINITY;
                    }
                    const int     k     = (int) ((j*13 + rank*7 + iteration) % 41) - 20;
                    const float   v     = ldexpf((float) k / 7.0f, (int) ((block + rank) % 9) - 4);
                    switch ((block + iteration) % 8) {
                        case 1:  return j % 17 != 0 ? v : rank == 0 ? 1e20f : rank == 1 ? -1e20f : (float) rank;
                        case 2:  return (block + rank) % 2 == 0 ? 0.0f : v;
                        case 3:  return j % q8_block_elems == 5 ? v : 0.0f;
                        case 4:  return ldexpf((float) k, -149);
                        case 5:  return (float) k / 16.0f * FLT_MIN;
                        case 6:  return j % q8_block_elems != 3 ? v : rank == block % 2 ? (k < 0 ? -FLT_MAX : FLT_MAX) : 0.0f;
                        default: return v;
                    }
                };
                for (int iteration = 0; iteration < (pair_comm ? 7 : 6); ++iteration) {
                    std::fill(expected.begin(), expected.end(), 0.0f);
                    for (int rank = 0; rank < n; ++rank) {
                        const bool active = iteration < 2 || iteration == 6 || (iteration < 5 && rank != iteration % n);
                        tensors[rank]->flags = active ? GGML_TENSOR_FLAG_COMPUTE : 0;
                        if (q8) {
                            for (int64_t j = 0; j < ne; ++j) {
                                // a rank left out holds NaNs and infinities too, and none of it reaches the sum
                                const float v = value_q8(rank, j, iteration);
                                input[j] = active ? v : j % 5 == 0 ? NAN : j % 5 == 1 ? INFINITY : 12345.0f;
                                share[j] = active ? v : 0.0f;
                            }
                            if (!q8_wire_values(share)) {
                                fprintf(stderr, "FAIL: the Q8 reference left an element more than half a step from its share, "
                                        "ne=%lld iteration=%d rank=%d\n", (long long) ne, iteration, rank);
                                case_ok = false;
                            }
                        }
                        for (int64_t j = 0; j < ne; ++j) {
                            float v;
                            if (q8) {
                                v = share[j];
                            } else {
                                v = value(rank, j, iteration);
                                input[j] = active ? v : 12345.0f;
                                v = active ? v : 0.0f;
                                if (bf16) { v = ggml_bf16_to_fp32(ggml_fp32_to_bf16(v)); }
                            }
                            // Keep the reference's logical rank order, without regrouping partial sums.
                            volatile float reduced = rank == 0 ? v : expected[j] + v;
                            expected[j] = reduced;
                        }
                        ggml_backend_tensor_set(tensors[rank], input.data(), 0, input.size()*sizeof(float));
                    }
                    const bool ran = sum(comm, tensors.data());
                    case_ok = case_ok && ran;
                    for (auto backend : backends) { ggml_backend_synchronize(backend); }
                    for (int rank = 0; rank < n && ran; ++rank) {
                        ggml_backend_tensor_get(tensors[rank], output.data(), 0, output.size()*sizeof(float));
                        const bool same = same_values(output, expected);
                        if (!same) { fprintf(stderr, "FAIL: %s %s ne=%lld iteration=%d rank=%d vs ordered sum\n",
                                             route.name, wire_name, (long long) ne, iteration, rank); }
                        case_ok = case_ok && same;
                        if (rank == 0) { first = output; }
                        else { case_ok = case_ok && same_values(first, output); }
                    }
                    if (iteration == 6) {
                        // The same two contributions plus zero-valued ranks must retain the two-device result.
                        for (int rank = 0; rank < 2; ++rank) {
                            for (int64_t j = 0; j < ne; ++j) { input[j] = q8 ? value_q8(rank, j, iteration) : value(rank, j, iteration); }
                            ggml_backend_tensor_set(tensors[rank], input.data(), 0, input.size()*sizeof(float));
                        }
                        const bool pair_ran = sum(pair_comm, tensors.data());
                        case_ok = case_ok && pair_ran;
                        for (int rank = 0; rank < 2; ++rank) { ggml_backend_synchronize(backends[rank]); }
                        for (int rank = 0; rank < 2 && pair_ran; ++rank) {
                            ggml_backend_tensor_get(tensors[rank], output.data(), 0, output.size()*sizeof(float));
                            const bool same = memcmp(first.data(), output.data(), output.size()*sizeof(float)) == 0;
                            if (!same) { fprintf(stderr, "FAIL: %d-rank result differs from two-rank reference, %s, ne=%lld\n",
                                                 n, route.name, (long long) ne); }
                            case_ok = case_ok && same;
                        }
                    }
                }
                // Reduce to owners (-sm dp's experts: the meta backend's reduce before a scatter by rows). Each rank's own
                // elements end with the sum the AllReduce gives them, the same ordered sum, and nothing else reaches it:
                // its other elements still hold its share as the reduction took it, zero where it was inactive. The
                // owners split the tensor unevenly, one rank owns nothing, and their bounds fall off the vector widths
                // and, past one chunk, across chunks. It must take the chunked kernel's route with more than two ranks,
                // where a -sm dp verify's bytes are (36 to 108 rows of 4096 on the BF16 wire, past the LL and short of
                // the copy engines); elsewhere it may decline, and then it must have changed nothing.
                const bool chunked = strcmp(route.name, "host chunked") == 0 ||
                    (strcmp(route.name, "peer chunked") == 0 && (size_t) ne*(bf16 ? 2 : 4) > 16);
                const bool must_own = n > 2 && chunked;
                bool reduced_owned = true;
                {
                    std::vector<int64_t> begin(n), len(n);
                    int64_t at = 0;
                    for (int rank = 0; rank < n; ++rank) {
                        len[rank] = rank == n - 1 ? ne - at : rank == 1 ? 0 : std::min(ne - at, ne/(n + 1) + 3);
                        begin[rank] = at;
                        at += len[rank];
                    }
                    std::vector<std::vector<float>> sent(n, std::vector<float>(ne)), kept(n, std::vector<float>(ne));
                    for (int iteration = 0; iteration < 6; ++iteration) {
                        std::fill(expected.begin(), expected.end(), 0.0f);
                        for (int rank = 0; rank < n; ++rank) {
                            const bool active = iteration < 2 || (iteration < 5 && rank != iteration % n);
                            tensors[rank]->flags = active ? GGML_TENSOR_FLAG_COMPUTE : 0;
                            for (int64_t j = 0; j < ne; ++j) {
                                float v = active ? value(rank, j, iteration) : 0.0f;
                                sent[rank][j] = active ? v : 12345.0f;
                                kept[rank][j] = v;
                                if (bf16) { v = ggml_bf16_to_fp32(ggml_fp32_to_bf16(v)); }
                                volatile float reduced = rank == 0 ? v : expected[j] + v;
                                expected[j] = reduced;
                            }
                            ggml_backend_tensor_set(tensors[rank], sent[rank].data(), 0, ne*sizeof(float));
                        }
                        const bool ran = owned(comm, tensors.data(), begin.data(), len.data());
                        if (!ran && must_own) {
                            fprintf(stderr, "FAIL: %s %s ne=%lld iteration=%d did not reduce to owners\n",
                                    route.name, wire_name, (long long) ne, iteration);
                            case_ok = false;
                        }
                        reduced_owned = reduced_owned && ran;
                        for (auto backend : backends) { ggml_backend_synchronize(backend); }
                        for (int rank = 0; rank < n; ++rank) {
                            ggml_backend_tensor_get(tensors[rank], output.data(), 0, ne*sizeof(float));
                            int64_t n_wrong_owned = 0, n_wrong_other = 0;
                            for (int64_t j = 0; j < ne; ++j) {
                                const bool own = j >= begin[rank] && j < begin[rank] + len[rank];
                                const float want = !ran ? sent[rank][j] : own ? expected[j] : kept[rank][j];
                                if (memcmp(&output[j], &want, sizeof(float)) != 0) { (own ? n_wrong_owned : n_wrong_other)++; }
                            }
                            if (n_wrong_owned || n_wrong_other) {
                                fprintf(stderr, "FAIL: %s %s ne=%lld iteration=%d rank=%d owns [%lld, %lld): %lld of its own "
                                        "elements differ from the ordered sum, %lld others %s\n", route.name, wire_name,
                                        (long long) ne, iteration, rank, (long long) begin[rank], (long long) (begin[rank] + len[rank]),
                                        (long long) n_wrong_owned, (long long) n_wrong_other,
                                        ran ? "received something" : "changed though it declined");
                                case_ok = false;
                            }
                        }
                    }
                }
                if (ne <= 512*4096 + 3) {
                    std::vector<uint32_t> words(ne), want(ne), got(ne);
                    for (int iteration = 0; iteration < 6; ++iteration) {
                        for (int64_t j = 0; j < ne; ++j) {
                            want[j] = iteration >= 4 && j % n == iteration % n ? 0 : 0x7fc00000u | (uint32_t) (j + iteration);
                        }
                        for (int rank = 0; rank < n; ++rank) {
                            const bool active = iteration < 4 || rank != iteration % n;
                            tensors[rank]->flags = active ? GGML_TENSOR_FLAG_COMPUTE : 0;
                            for (int64_t j = 0; j < ne; ++j) { words[j] = !active ? 0xffffffffu : j % n == rank ? want[j] : 0; }
                            ggml_backend_tensor_set(tensors[rank], words.data(), 0, words.size()*sizeof(uint32_t));
                        }
                        const bool ran = gather(comm, tensors.data());
                        case_ok = case_ok && ran;
                        for (auto backend : backends) { ggml_backend_synchronize(backend); }
                        for (int rank = 0; rank < n && ran; ++rank) {
                            ggml_backend_tensor_get(tensors[rank], got.data(), 0, got.size()*sizeof(uint32_t));
                            case_ok = case_ok && got == want;
                        }
                    }
                }
                for (int rank = 0; rank < n; ++rank) {
                    ggml_backend_buffer_free(buffers[rank]);
                    ggml_free(contexts[rank]);
                }
                ok = ok && case_ok;
                printf("%s: %d ranks, %s%s, %s wire, %lld elements%s, %s\n", case_ok ? "ok" : "FAIL", n, route.name,
                       peer_requested && !peer_active ? " (host fallback)" : "", wire_name, (long long) ne,
                       pair_comm ? ", including two-rank parity" : "",
                       reduced_owned ? "reduced to owners" : "reduce to owners declined, nothing changed");
            }
            if (pair_comm) { free(pair_comm); }
            last_chunked_seen = false;
            last_split_seen = false;
            free(comm);
            // GGML_CUDA_AR_SPLIT_REDUCE=1: four ranks' reductions past the LL went to owners and were gathered from them
            // where the cards map each other's memory and gather by owner slices, so every sum above was that route's;
            // without the switch no reduction takes it
            {
                const bool split_on = ggml_env_switch("GGML_CUDA_AR_SPLIT_REDUCE");
                const bool split_route = split_on && n >= 4 && strcmp(route.name, "owner chunked") == 0 && peer_active &&
                    last_gather_peer && last_owner_slice;
                const bool split_ok = last_split_seen && (!split_route || last_split > 0) && (split_on || last_split == 0);
                if (!split_ok || split_route) {
                    fprintf(split_ok ? stdout : stderr, "%s: %d ranks, %s, %s wire, %llu split reductions%s, %s\n",
                            split_ok ? "ok" : "FAIL", n, route.name, wire_name, last_split,
                            last_split_seen ? "" : " (no count logged)",
                            split_route ? "some expected" : split_on ? "any number allowed" : "none expected");
                }
                ok = ok && split_ok;
            }
            // the pipeline's reductions on the chunked kernel moved card to card where its cards map each other's memory,
            // and through host memory where they do not
            const bool peer_chunked = strcmp(route.name, "peer chunked") == 0 && peer_active && last_gather_peer;
            if (strcmp(route.name, "host chunked") == 0 || peer_chunked) {
                const bool moved = last_chunked_seen && (peer_chunked ? last_chunked_peer > 0 && last_chunked_host == 0
                                                                      : last_chunked_host > 0 && last_chunked_peer == 0);
                if (!moved) {
                    fprintf(stderr, "FAIL: %d-rank %s %s: %s chunked reductions, %llu card to card and %llu through host memory\n",
                            n, route.name, wire_name, last_chunked_seen ? "counted" : "no count of",
                            last_chunked_peer, last_chunked_host);
                    ok = false;
                }
            }
            if (!bf16 && (strcmp(route.name, "peer copy") == 0 || strcmp(route.name, "host chunked") == 0 ||
                    strcmp(route.name, "host copy") == 0 || strcmp(route.name, "owner-slice") == 0)) {
                set_env("GGML_CUDA_GRAPH_MAX", "0");
                const uint64_t copy_before = n_copy_gathers;
                ok = test_gather_graph(devices, 512) && ok;
                ok = test_gather_graph(devices, 513) && ok;
                if (strcmp(route.name, "host copy") == 0) {
                    // Periodic axis-0 gathers (aligned and unaligned, plus rotating empty ranks): live runs use copy engines,
                    // captured runs fall back cleanly when ce_cap is off.
                    ok = test_gather_graph(devices, 23, 4608, true) && ok;
                    ok = test_gather_graph(devices, 23, 4093, true) && ok;
                    ok = test_gather_graph(devices, 513, 4608, true) && ok;
                    // Direct PAD gather covering inactive rank (zero_first), extra dim0/dim1 padding (logits_t shape),
                    // and multi-chunk (> 32 MB single-rank slice) copy-engine gather.
                    {
                        void * ce_comm = init(backends.data(), backends.size());
                        GGML_ASSERT(ce_comm);
                        auto check_pad_gather = [&](int64_t d0, int64_t d1, int pad_d0_after, int pad_d1_after, bool meta_flag, bool one_heavy) {
                            const int64_t ne0 = d0 + pad_d0_after;
                            const int64_t ne1 = d1 + pad_d1_after;
                            const int64_t ne_tot = ne0 * ne1;
                            std::vector<ggml_context *> tctx(n);
                            std::vector<ggml_tensor *> ts(n);
                            std::vector<ggml_backend_buffer_t> bufs(n);
                            std::vector<int64_t> obeg(n), olen(n);
                            int64_t pos = 0;
                            for (int r = 0; r < n; ++r) {
                                olen[r] = one_heavy ? (r == 0 ? d0 : 0) : (r == n - 1 ? d0 - pos : d0 / n);
                                obeg[r] = pos;
                                pos += olen[r];
                                tctx[r] = ggml_init({ggml_tensor_overhead(), nullptr, true});
                                ts[r] = ggml_new_tensor_2d(tctx[r], GGML_TYPE_F32, ne0, ne1);
                                ts[r]->op = GGML_OP_PAD;
                                memset(ts[r]->op_params, 0, sizeof(ts[r]->op_params));
                                ts[r]->op_params[0] = (int32_t) obeg[r];
                                ts[r]->op_params[1] = (int32_t) (ne0 - obeg[r] - olen[r]);
                                ts[r]->op_params[2] = 0;
                                ts[r]->op_params[3] = pad_d1_after;
                                bufs[r] = ggml_backend_alloc_ctx_tensors(tctx[r], backends[r]);
                                GGML_ASSERT(bufs[r]);
                            }
                            std::vector<uint32_t> host_in(ne_tot), host_want(ne_tot), host_got(ne_tot);
                            bool pad_ok = true;
                            for (int iter = 0; iter < 3; ++iter) {
                                std::fill(host_want.begin(), host_want.end(), 0u);
                                for (int r = 0; r < n; ++r) {
                                    const bool active = !(iter == 1 && r == (one_heavy ? 0 : 1));
                                    ts[r]->flags = (active ? GGML_TENSOR_FLAG_COMPUTE : 0) | (meta_flag ? GGML_TENSOR_FLAG_META : 0);
                                    std::fill(host_in.begin(), host_in.end(), active ? 0u : 0xdeadbeefu);
                                    for (int64_t row = 0; row < d1; ++row) {
                                        for (int64_t c = obeg[r]; c < obeg[r] + olen[r]; ++c) {
                                            const uint32_t val = 0x3f800000u ^ (uint32_t) (row * 131 + c * 17 + r * 7 + iter);
                                            if (active) {
                                                host_in[row * ne0 + c] = val;
                                                host_want[row * ne0 + c] = val;
                                            }
                                        }
                                    }
                                    ggml_backend_tensor_set(ts[r], host_in.data(), 0, host_in.size() * sizeof(uint32_t));
                                }
                                pad_ok = pad_ok && gather(ce_comm, ts.data());
                                for (auto b : backends) { ggml_backend_synchronize(b); }
                                for (int r = 0; r < n && pad_ok; ++r) {
                                    ggml_backend_tensor_get(ts[r], host_got.data(), 0, host_got.size() * sizeof(uint32_t));
                                    if (host_got != host_want) {
                                        fprintf(stderr, "FAIL: CE PAD gather d0=%lld d1=%lld pad=(%d,%d) iter=%d rank=%d mismatch\n",
                                                (long long) d0, (long long) d1, pad_d0_after, pad_d1_after, iter, r);
                                        pad_ok = false;
                                    }
                                }
                            }
                            for (int r = 0; r < n; ++r) {
                                ggml_backend_buffer_free(bufs[r]);
                                ggml_free(tctx[r]);
                            }
                            return pad_ok;
                        };
                        // Padded non-META logits shape (dim0 + dim1 pad) with inactive rank
                        ok = check_pad_gather(20003, 5, 29, 1, false, false) && ok;
                        // Multi-chunk 1D (> 32 MB slice on rank 0)
                        ok = check_pad_gather(9 * 1024 * 1024, 1, 0, 0, true, true) && ok;
                        // Multi-chunk 2D periodic (> 32 MB across rows on rank 0)
                        ok = check_pad_gather(200000, 44, 0, 0, true, true) && ok;
                        // Circular PAD (op_params[8] = 1) wraps non-zero values into padded regions and must fall back
                        // to generic bitwise-OR gather rather than owner-sliced copy-engine gather.
                        {
                            const int64_t ne_circ = 131072; // 512 KB (> 256 KB CE threshold)
                            std::vector<ggml_context *> cctx(n);
                            std::vector<ggml_tensor *> cts(n);
                            std::vector<ggml_backend_buffer_t> cbufs(n);
                            const int64_t slice = ne_circ / n;
                            for (int r = 0; r < n; ++r) {
                                cctx[r] = ggml_init({ggml_tensor_overhead(), nullptr, true});
                                cts[r] = ggml_new_tensor_1d(cctx[r], GGML_TYPE_F32, ne_circ);
                                cts[r]->op = GGML_OP_PAD;
                                cts[r]->flags = GGML_TENSOR_FLAG_COMPUTE;
                                memset(cts[r]->op_params, 0, sizeof(cts[r]->op_params));
                                cts[r]->op_params[0] = (int32_t) (r * slice);
                                cts[r]->op_params[1] = (int32_t) (ne_circ - (r + 1) * slice);
                                cts[r]->op_params[8] = 1; // circular
                                cbufs[r] = ggml_backend_alloc_ctx_tensors(cctx[r], backends[r]);
                                GGML_ASSERT(cbufs[r]);
                            }
                            std::vector<float> ones(ne_circ, 1.0f), zeros(ne_circ, 0.0f), got(ne_circ);
                            // Rank 0 holds 1.0f across the entire buffer (wrapped circularly); peers hold 0.
                            for (int r = 0; r < n; ++r) {
                                ggml_backend_tensor_set(cts[r], r == 0 ? ones.data() : zeros.data(), 0, ne_circ * sizeof(float));
                            }
                            bool circ_ok = gather(ce_comm, cts.data());
                            for (auto b : backends) { ggml_backend_synchronize(b); }
                            for (int r = 0; r < n && circ_ok; ++r) {
                                ggml_backend_tensor_get(cts[r], got.data(), 0, ne_circ * sizeof(float));
                                if (got != ones) {
                                    fprintf(stderr, "FAIL: circular PAD gather rank=%d corrupted wrapped region\n", r);
                                    circ_ok = false;
                                }
                            }
                            for (int r = 0; r < n; ++r) {
                                ggml_backend_buffer_free(cbufs[r]);
                                ggml_free(cctx[r]);
                            }
                            ok = circ_ok && ok;
                        }
                        free(ce_comm);
                    }
                    const bool ce_ran = n_copy_gathers > copy_before;
                    printf("%s: %d-rank host copy scheduled %llu copy-engine gathers\n",
                           ce_ran ? "ok" : "FAIL", n, (unsigned long long) (n_copy_gathers - copy_before));
                    ok = ce_ran && ok;
                    set_env("GGML_CUDA_AR_GATHER_COPY_LEGACY", "1");
                    const uint64_t legacy_before = n_copy_gathers;
                    ok = test_gather_graph(devices, 23, 4608, true) && ok;
                    ok = (n_copy_gathers == legacy_before) && ok;
                    set_env("GGML_CUDA_AR_GATHER_COPY_LEGACY", nullptr);
                }
                if (n > 2 && strcmp(route.name, "host chunked") == 0) {
                    // Default-on host_slices must schedule host-sliced gathers without setting the env var.
                    const uint64_t before = n_host_slice_gathers;
                    ok = test_gather_graph(devices, 23, 4608, true) && ok;
                    ok = test_gather_graph(devices, 513, 4608, true) && ok;
                    ok = n_host_slice_gathers > before && ok;
                    set_env("GGML_CUDA_AR_GATHER_HOST_SLICES", "0");
                    const uint64_t off_before = n_host_slice_gathers;
                    ok = test_gather_graph(devices, 23, 4608, true) && ok;
                    ok = (n_host_slice_gathers == off_before) && ok;
                    set_env("GGML_CUDA_AR_GATHER_HOST_SLICES", nullptr);
                }
                if (owner_requested) {
                    // Ownership cuts through vector lanes and chunk boundaries, including empty owners.
                    for (int64_t width : {4093, 4095, 4097}) {
                        ok = test_gather_graph(devices, 513, width) && ok;
                    }
                }
            }
        }
    }
    for (auto backend : backends) { ggml_backend_free(backend); }
    return ok ? 0 : 1;
}

// Persistent launch threads keep captured collectives concurrent, including when CUDA launch queues fill.
struct benchmark_launcher {
    std::mutex mutex;
    std::condition_variable work, done;
    std::vector<std::thread> threads;
    const std::vector<ggml_backend_t> & backends;
    ggml_backend_capture_launch_t launch;
    std::vector<void *> execs;
    size_t generation = 0, pending = 0;
    int repeats = 0;
    bool stop = false;

    benchmark_launcher(const std::vector<ggml_backend_t> & backends, ggml_backend_capture_launch_t launch) :
            backends(backends), launch(launch), execs(backends.size()) {
        for (size_t rank = 0; rank < backends.size(); ++rank) {
            threads.emplace_back([this, rank] {
                size_t seen = 0;
                std::unique_lock<std::mutex> lock(mutex);
                for (;;) {
                    work.wait(lock, [&] { return stop || generation != seen; });
                    if (stop) { return; }
                    seen = generation;
                    lock.unlock();
                    for (int i = 0; i < repeats; ++i) { this->launch(this->backends[rank], execs[rank]); }
                    ggml_backend_synchronize(this->backends[rank]);
                    lock.lock();
                    if (--pending == 0) { done.notify_one(); }
                }
            });
        }
    }
    void run(const std::vector<void *> & graphs, int count) {
        std::unique_lock<std::mutex> lock(mutex);
        execs = graphs;
        repeats = count;
        pending = threads.size();
        ++generation;
        work.notify_all();
        done.wait(lock, [&] { return pending == 0; });
    }
    ~benchmark_launcher() {
        { std::lock_guard<std::mutex> lock(mutex); stop = true; work.notify_all(); }
        for (auto & thread : threads) { thread.join(); }
    }
};

// End-to-end replay batch latency includes launch/synchronization. Nsight supplies GPU-only timings separately.
static int benchmark_collectives(const std::vector<ggml_backend_dev_t> & devices, int delay_steps) {
    const auto reg = ggml_backend_dev_backend_reg(devices.front());
    const auto proc = [&](const char * name) { return ggml_backend_reg_get_proc_address(reg, name); };
    const auto init = (ggml_backend_comm_init_t) proc("ggml_backend_comm_init");
    const auto release = (ggml_backend_comm_free_t) proc("ggml_backend_comm_free");
    const auto sum = (ggml_backend_comm_allreduce_tensor_t) proc("ggml_backend_comm_allreduce_tensor");
    const auto gather = (ggml_backend_comm_allgather_tensor_t) proc("ggml_backend_comm_allgather_tensor");
    const auto begin = (ggml_backend_capture_begin_t) proc("ggml_backend_capture_begin");
    const auto end = (ggml_backend_capture_end_t) proc("ggml_backend_capture_end");
    const auto launch = (ggml_backend_capture_launch_t) proc("ggml_backend_capture_launch");
    const auto free_graph = (ggml_backend_capture_free_t) proc("ggml_backend_capture_free");
    const auto can_sum = (ggml_backend_comm_allreduce_capturable_t) proc("ggml_backend_comm_allreduce_capturable");
    const auto can_gather = (ggml_backend_comm_allgather_capturable_t) proc("ggml_backend_comm_allgather_capturable");
    if (!init || !release || !sum || !gather || !begin || !end || !launch || !free_graph || !can_sum || !can_gather) {
        fprintf(stderr, "collective benchmark requires internal CUDA collectives and capture support\n");
        return 77;
    }
    std::vector<ggml_backend_t> backends;
    for (auto device : devices) {
        backends.push_back(ggml_backend_dev_init(device, nullptr));
        GGML_ASSERT(backends.back());
    }
    const bool ce_capture = ggml_env_switch("GGML_CUDA_AR_COPY_ENGINE_CAPTURE") &&
                           !ggml_env_switch("GGML_CUDA_AR_COPY_ENGINE_CAPTURE_LEGACY");
    const bool live_only = ggml_env_switch("GGML_TEST_COLLECTIVE_LIVE");
    const bool q8_wire = ggml_env_switch("GGML_CUDA_AR_WIRE_Q8");
    bool ok = true;
    {
        benchmark_launcher runner(backends, launch);
        for (const char * route : {"peer_ll", "host_ll", "peer_copy", "host_copy", "owner-slice", "peer_chunked"}) {
            const char * only_route = getenv("GGML_TEST_COLLECTIVE_ROUTE");
            if (only_route != nullptr && strcmp(route, only_route) != 0) { continue; }
            const bool peer = strncmp(route, "peer", 4) == 0 || strcmp(route, "owner-slice") == 0;
            const bool copy = strstr(route, "copy") != nullptr;
            set_env("GGML_CUDA_AR_LL_MAX_BYTES", peer || copy ? "0" : "1048576");
            set_env("GGML_CUDA_AR_P2P_MAX_BYTES", strcmp(route, "peer_chunked") == 0 ? "16" : peer ? "1048576" : "0");
            set_env("GGML_CUDA_AR_COPY_THRESHOLD", copy ? "1" : "0");
            set_env("GGML_CUDA_AR_COPY_PEER", peer ? "1" : "0");
            set_env("GGML_CUDA_AR_COPY_ONE_STREAM", "0");
            set_env("GGML_CUDA_AR_GATHER_OWNER_SLICES", strcmp(route, "owner-slice") == 0 || strcmp(route, "peer_chunked") == 0 ? "1" : "0");
            for (bool bf16 : {false, true}) {
                const char * wire = !bf16 ? "F32" : copy && q8_wire ? "Q8" : "BF16";
                const char * only_wire = getenv("GGML_TEST_COLLECTIVE_WIRE");
                if (only_wire != nullptr && strcmp(wire, only_wire) != 0) { continue; }
                const auto value = [q8 = strcmp(wire, "Q8") == 0](size_t rank, int iteration) {
                    // A Q8 block of 127*k has scale k and reconstructs exactly.
                    return float((q8 ? 127 : 1)*(rank + 1)*(iteration + 1));
                };
                set_env("GGML_CUDA_AR_BF16_THRESHOLD", bf16 ? "1" : "0");
                void * comm = init(backends.data(), backends.size());
                GGML_ASSERT(comm);
                if (n_nccl_fallbacks != 0) {
                    fprintf(stderr, "FAIL: requested NCCL gather fell back\n");
                    release(comm);
                    for (auto backend : backends) { ggml_backend_free(backend); }
                    return 1;
                }
                const bool peer_active = last_p2p;
                if (strcmp(route, "owner-slice") == 0 && !last_owner_slice) {
                    fprintf(stderr, "FAIL: owner-slice-peer protocol was not selected\n");
                    return 1;
                }
                const bool striped_gather = getenv("GGML_TEST_COLLECTIVE_STRIPED") != nullptr && atoi(getenv("GGML_TEST_COLLECTIVE_STRIPED")) != 0;
                const char * width_env = getenv("GGML_TEST_COLLECTIVE_WIDTH");
                const int64_t width = width_env ? std::max<int64_t>(4, atoll(width_env)) : 4096;
                for (int rows : {1, 4, 8, 23, 40, 65, 69, 108, 128, 512, 513}) {
                    const char * only_rows = getenv("GGML_TEST_COLLECTIVE_ROWS");
                    if (only_rows != nullptr && rows != atoi(only_rows)) { continue; }
                    for (int operation : {0, 1, 2}) { // reset only, reduce, gather
                        if ((bf16 && operation != 1) || (operation == 2 && !striped_gather && rows < (int) devices.size())) { continue; } // gather preserves F32 bits
                        const int64_t ne = int64_t(rows)*width;
                        std::vector<ggml_context *> contexts;
                        std::vector<ggml_backend_buffer_t> buffers;
                        std::vector<ggml_cgraph *> graphs;
                        std::vector<ggml_tensor *> inputs;
                        std::vector<ggml_tensor *> outputs;
                        for (size_t rank = 0; rank < devices.size(); ++rank) {
                            auto * ctx = ggml_init({(size_t(delay_steps) + 16)*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
                            contexts.push_back(ctx);
                            auto * graph = ggml_new_graph(ctx);
                            const int64_t split_dim = striped_gather ? width : rows;
                            const int64_t owner_begin = operation == 2 ? split_dim*rank/devices.size() : 0;
                            const int64_t owner_end = operation == 2 ? split_dim*(rank + 1)/devices.size() : split_dim;
                            auto * input = operation == 2
                                ? (striped_gather ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, owner_end - owner_begin, rows)
                                                  : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, owner_end - owner_begin))
                                : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne);
                            ggml_set_input(input);
                            ggml_set_output(input); // replay always starts from the original contribution
                            ggml_tensor * delay = nullptr;
                            if (rank == 0 && delay_steps > 0) {
                                delay = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 262144);
                                ggml_set_input(delay);
                                ggml_set_output(delay);
                                auto * current = delay;
                                for (int step = 0; step < delay_steps; ++step) { current = ggml_scale(ctx, current, 1.0f); }
                                ggml_build_forward_expand(graph, current);
                            }
                            auto * out = operation == 2
                                ? (striped_gather
                                    ? ggml_pad_ext(ctx, input, (int) owner_begin, (int) (width - owner_end), 0, 0, 0, 0, 0, 0)
                                    : ggml_pad_ext(ctx, input, 0, 0, (int) owner_begin, (int) (rows - owner_end), 0, 0, 0, 0))
                                : ggml_scale(ctx, input, 1.0f);
                            if (operation == 2) { out->flags |= GGML_TENSOR_FLAG_META; }
                            ggml_set_output(out);
                            ggml_build_forward_expand(graph, out);
                            auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backends[rank]);
                            GGML_ASSERT(buffer);
                            buffers.push_back(buffer);
                            std::vector<float> values(operation == 2 ? ggml_nelements(input) : ne, value(rank, 0));
                            ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
                            if (delay) {
                                values.assign(262144, 1.0f);
                                ggml_backend_tensor_set(delay, values.data(), 0, ggml_nbytes(delay));
                            }
                            graphs.push_back(graph);
                            inputs.push_back(input);
                            outputs.push_back(out);
                        }
                        const auto queue = [&] {
                            for (size_t rank = 0; rank < devices.size(); ++rank) {
                                GGML_ASSERT(ggml_backend_graph_compute_async(backends[rank], graphs[rank]) == GGML_STATUS_SUCCESS);
                            }
                            if (operation == 1) { GGML_ASSERT(sum(comm, outputs.data())); }
                            if (operation == 2) {
                                const bool gathered = gather(comm, outputs.data());
                                if (!gathered) {
                                    for (size_t rank = 0; rank < devices.size(); ++rank) {
                                        fprintf(stderr, "gather rejected rank=%zu rows=%d ne=[%lld,%lld] nb=[%zu,%zu] bytes=%zu contiguous=%d data=%p flags=%d\n",
                                            rank, rows, (long long) outputs[rank]->ne[0], (long long) outputs[rank]->ne[1],
                                            outputs[rank]->nb[0], outputs[rank]->nb[1], ggml_nbytes(outputs[rank]),
                                            ggml_is_contiguous(outputs[rank]), outputs[rank]->data, outputs[rank]->flags);
                                    }
                                }
                                GGML_ASSERT(gathered);
                            }
                        };
                        queue(); // allocate transport scratch outside capture
                        for (auto backend : backends) { ggml_backend_synchronize(backend); }
                        const char * counters = getenv("GGML_TEST_COUNTER_RUN");
                        const bool counter_gather = operation == 2 && counters != nullptr;
                        const bool counter_run = counter_gather || (operation == 1 && counters != nullptr && strcmp(counters, "reduce") == 0);
                        const bool capturable =
                            operation == 0 || (operation == 1 ? can_sum(comm, outputs.data()) : can_gather(comm, outputs.data()));
                        const bool captured = capturable && !counter_gather && !live_only;
                        if (copy && operation == 1 && capturable != ce_capture) {
                            fprintf(stderr, "FAIL: %s %s copy-engine capture requested=%d, capturable=%d\n",
                                    route, wire, ce_capture, capturable);
                            ok = false;
                        }
                        std::vector<void *> execs;
                        if (captured) {
                            for (auto backend : backends) { begin(backend); }
                            queue();
                            for (auto backend : backends) { execs.push_back(end(backend)); GGML_ASSERT(execs.back()); }
                        }
                        const auto run = [&](int count) {
                            if (captured) {
                                runner.run(execs, count);
                            } else {
                                // A live sample queues count evaluations before synchronizing the ranks.
                                for (int i = 0; i < count; ++i) { queue(); }
                                for (auto backend : backends) { ggml_backend_synchronize(backend); }
                            }
                        };
                        const int samples = counter_run ? 1 : 20;
                        // GGML_TEST_COLLECTIVE_REPLAYS: evaluations a sample, 96 for a decode step's reductions
                        const char * replays_env = getenv("GGML_TEST_COLLECTIVE_REPLAYS");
                        const int replays = counter_run ? 1 : replays_env ? std::max(1, atoi(replays_env)) : 16;
                        std::vector<double> us;
                        if (counter_run) {
                            const auto start = ggml_time_us();
#if TEST_HAS_NVTX
                            const nvtxRangeId_t counter_range = nvtxRangeStartA("collective-counter-replay");
#endif
                            run(1);
#if TEST_HAS_NVTX
                            nvtxRangeEnd(counter_range);
#endif
                            us.push_back(double(ggml_time_us() - start));
                        } else {
                            run(8);
                            for (int i = 0; i < samples; ++i) {
                                const auto start = ggml_time_us();
                                run(replays);
                                us.push_back(double(ggml_time_us() - start)/replays);
                            }
                        }
                        std::vector<float> actual(ne);
                        const auto check_outputs = [&](int iteration) {
                            float sum_expected = 0.0f;
                            for (size_t rank = 0; rank < devices.size(); ++rank) { sum_expected += value(rank, iteration); }
                            bool correct = true;
                            for (size_t rank = 0; rank < devices.size(); ++rank) {
                                ggml_backend_tensor_get(outputs[rank], actual.data(), 0, ggml_nbytes(outputs[rank]));
                                for (int64_t i = 0; i < ne; ++i) {
                                    const int64_t coord = striped_gather ? i % width : i / width;
                                    const int64_t split_dim = striped_gather ? width : rows;
                                    size_t owner = 0;
                                    while (owner + 1 < devices.size() && coord >= int64_t(split_dim*(owner + 1))/int64_t(devices.size())) {
                                        ++owner;
                                    }
                                    const float expected = operation == 1 ? sum_expected :
                                        operation == 2 ? value(owner, 0) : value(rank, 0);
                                    correct = correct && actual[i] == expected;
                                }
                            }
                            return correct;
                        };
                        bool correct = check_outputs(0);
                        if (copy && operation == 1 && !counter_run) {
                            // A replay must see fresh shares, and the next live call must see the counters advanced by replay.
                            for (int iteration = 1; iteration <= 4; ++iteration) {
                                for (size_t rank = 0; rank < devices.size(); ++rank) {
                                    std::fill(actual.begin(), actual.end(), value(rank, iteration));
                                    ggml_backend_tensor_set(inputs[rank], actual.data(), 0, ggml_nbytes(inputs[rank]));
                                }
                                if (captured && iteration == 4) {
                                    queue();
                                    for (auto backend : backends) { ggml_backend_synchronize(backend); }
                                } else {
                                    run(1);
                                }
                                correct = check_outputs(iteration) && correct;
                            }
                        }
                        ok = ok && correct;
                        const auto raw_us = us;
                        std::sort(us.begin(), us.end());
                        printf("{\"ranks\":%zu,\"backend\":\"%s\",\"operation\":\"%s\",\"route_requested\":\"%s\",\"peer_enabled\":%s,\"wire\":\"%s\",\"elements\":%lld,\"owner_delay_steps\":%d,\"delay_elements\":262144,\"whole_eval_capture\":%s,\"iterations_per_sample\":%d,\"samples\":%d,\"wall_us_min\":%.3f,\"wall_us_p50\":%.3f,\"wall_us_p95\":%.3f,\"correct\":%s,\"sample_wall_us\":[",
                            devices.size(), getenv("GGML_CUDA_ALLREDUCE"), operation == 0 ? "reset_only" : operation == 1 ? "reduce" : "gather", route,
                            peer_active ? "true" : "false", wire, (long long) ne, delay_steps, captured ? "true" : "false", replays, samples,
                            us.front(), us[samples/2], us[samples*95/100], correct ? "true" : "false");
                        for (size_t i = 0; i < raw_us.size(); ++i) { printf("%s%.3f", i ? "," : "", raw_us[i]); }
                        printf("]}\n");
                        fflush(stdout);
                        for (size_t rank = 0; rank < devices.size(); ++rank) {
                            if (captured) { free_graph(backends[rank], execs[rank]); }
                            ggml_backend_buffer_free(buffers[rank]);
                            ggml_free(contexts[rank]);
                        }
                    }
                }
                release(comm);
            }
        }
    }
    for (auto backend : backends) { ggml_backend_free(backend); }
    return ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    const bool select_backend = argc == 5 && strcmp(argv[3], "--backend") == 0;
    const char * backend_name = select_backend ? argv[4] : "internal";
    const bool gather_graph = select_backend && strcmp(argv[1], "--gather-graph") == 0;
    const bool logical_benchmark = (argc == 3 || argc == 5) && strcmp(argv[1], "--bench-logical") == 0;
    const bool benchmark = (argc == 3 || argc == 5) &&
        (strcmp(argv[1], "--bench") == 0 || logical_benchmark);
    const int delay_steps = benchmark && argc == 5 && strcmp(argv[3], "--delay") == 0 ? atoi(argv[4]) : 0;
    const bool logical = logical_benchmark || (argc == 3 && strcmp(argv[1], "--logical") == 0);
    const bool require_p2p = argc == 4 && strcmp(argv[3], "--require-p2p") == 0;
    const bool direct = logical || ((argc == 3 || require_p2p || select_backend) && strcmp(argv[1], "--direct") == 0);
    const int n_devices = direct || benchmark || gather_graph ? atoi(argv[2]) : 2;
    if ((argc != 1 && !direct && !benchmark && !gather_graph) || n_devices < 2 || n_devices > 4 || delay_steps < 0 || delay_steps > 64 ||
            (benchmark && argc == 5 && strcmp(argv[3], "--delay") != 0 && !select_backend) ||
            (strcmp(backend_name, "internal") != 0 && strcmp(backend_name, "internal-nccl-gather") != 0 &&
                !(gather_graph && strcmp(backend_name, "nccl") == 0))) {
        fprintf(stderr, "usage: %s [--direct 2|3|4 [--require-p2p | --backend internal|internal-nccl-gather] | --logical 2|3|4 | --bench[-logical] 2|3|4 [--delay 0..64 | --backend internal|internal-nccl-gather] | --gather-graph 2|3|4 --backend internal|nccl|internal-nccl-gather]\n", argv[0]);
        return 1;
    }
    std::vector<ggml_backend_dev_t> gpus;
    for (size_t i = 0; i < ggml_backend_dev_count() && gpus.size() < (size_t) n_devices; i++) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gpus.push_back(ggml_backend_dev_get(i));
        }
    }
    if (logical && !gpus.empty()) {
        const auto physical = gpus;
        for (size_t rank = gpus.size(); rank < (size_t) n_devices; ++rank) {
            gpus.push_back(physical[rank % physical.size()]);
        }
        printf("%d logical ranks on %zu physical GPUs; not a four-card qualification\n", n_devices, physical.size());
    }
    if ((direct || benchmark || gather_graph) && gpus.size() < (size_t) n_devices) {
        printf("need %d physical GPUs for direct collectives, found %zu, skipped\n", n_devices, gpus.size());
        return 77;
    }
    if (gpus.empty()) {
        printf("no GPU for the meta backend, skipped\n");
        return 0;
    }
    if (gpus.size() == 1) {
        gpus.push_back(gpus[0]);
    }
    if (strncmp(ggml_backend_dev_name(gpus[0]), "CUDA", 4) != 0) {
        printf("%s has no internal AllReduce, skipped\n", ggml_backend_dev_name(gpus[0]));
        return direct || benchmark || gather_graph ? 77 : 0;
    }
    fprintf(benchmark ? stderr : stdout, "meta backend over %s and %s\n", ggml_backend_dev_name(gpus[0]), ggml_backend_dev_name(gpus[1]));

    ggml_log_set(log_cb, nullptr);
    set_env("GGML_CUDA_ALLREDUCE", backend_name);
    set_env("GGML_CUDA_AR_COPY_THRESHOLD", nullptr);
    set_env("GGML_CUDA_AR_COPY_CHUNK_BYTES", nullptr);
    if (gather_graph) {
        bool ok = test_gather_graph(gpus, 40, 4093);
        ok = test_gather_graph(gpus, 108, 4096) && ok;
        ok = test_gather_graph(gpus, 513, 4097) && ok;
        const bool native = strcmp(backend_name, "nccl") == 0;
        if (native && gpus.size() == 4) {
            set_env("GGML_CUDA_NCCL_GATHER_SLICES", "1");
            const uint64_t before = n_nccl_slice_gathers;
            ok = test_gather_graph(gpus, 4608, 23, false, true) && ok;
            const uint64_t selected = n_nccl_slice_gathers - before;
            ok = test_gather_graph(gpus, 23, 4608, true, true) && ok;
            ok = test_gather_graph(gpus, 40, 4093) && ok;
            const bool slices_ok = selected > 0 && n_nccl_slice_gathers == before + selected;
            printf("%s: %llu native NCCL slice gathers, striped and uneven layouts used the fallback\n",
                   slices_ok ? "ok" : "FAIL", (unsigned long long) selected);
            ok = slices_ok && ok;
        }
        const bool transport_ok = n_nccl_fallbacks == 0 && (native ? n_pipelines == 0 : n_pipelines == 3);
        printf("%s: requested %s, %d internal pipelines, %d NCCL fallbacks\n",
            transport_ok ? "ok" : "FAIL", backend_name, n_pipelines, n_nccl_fallbacks.load());
        return ok && transport_ok ? 0 : 1;
    }
    if (benchmark) {
        set_env("GGML_CUDA_GRAPH_MEM_STATS", "0");
        return benchmark_collectives(gpus, delay_steps);
    }
    if (direct) {
        return test_direct(gpus, require_p2p);
    }

    std::mt19937 rng(42);
    std::vector<std::vector<float>> w_data(2*n_layer);
    for (int il = 0; il < n_layer; il++) {
        for (int k = 0; k < 2; k++) {
            // up is [n_embd, n_ff] and down [n_ff, n_embd]: uniform over +-1/sqrt(the row length)
            const float scale = 1.0f/std::sqrt((float) (k == 0 ? n_embd : n_ff));
            std::uniform_real_distribution<float> dist(-scale, scale);
            w_data[2*il + k].resize(n_embd*n_ff);
            for (float & v : w_data[2*il + k]) {
                v = dist(rng);
            }
        }
    }

    // the inputs and the CPU's outputs, once for every pass
    std::vector<std::vector<float>> xs(n_evals);
    std::vector<std::vector<float>> refs(n_evals);
    {
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        ggml_backend_cpu_set_n_threads(cpu, (int) std::max(1u, std::thread::hardware_concurrency()));
        ffn_stack stack_cpu(&cpu, 1, ggml_backend_get_default_buffer_type(cpu), w_data);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (int e = 0; e < n_evals; e++) {
            xs[e].resize(n_embd*n_tok[order[e]]);
            for (float & v : xs[e]) {
                v = dist(rng);
            }
            refs[e] = stack_cpu.compute(order[e], xs[e]);
        }
        ggml_backend_free(cpu);
    }

    struct pass {
        const char * name;
        const char * bf16_threshold; // GGML_CUDA_AR_BF16_THRESHOLD, nullptr for the default
        bool         one_stream;     // GGML_CUDA_AR_COPY_ONE_STREAM=1
        bool         card_to_card;   // GGML_CUDA_AR_COPY_PEER left to its default; 0 otherwise
        bool         q8;             // GGML_CUDA_AR_WIRE_Q8=1
    };
    // each wire's passes after the sends and card to card follow its pass beside them, whose outputs they must equal
    const pass passes[] = {
        {"BF16 wire, beside the sends", nullptr, false, false, false},
        {"BF16 wire, after the sends",  nullptr, true,  false, false},
        {"BF16 wire, card to card",     nullptr, false, true,  false},
        {"F32 wire, beside the sends",  "0",     false, false, false},
        {"F32 wire, after the sends",   "0",     true,  false, false},
        {"F32 wire, card to card",      "0",     false, true,  false},
        // the Q8 wire carries each share to the nearest 1/127 of its block's largest magnitude: farther from the CPU's
        // sums than the BF16 wire (an NMSE of 1.1e-5 here against 1.2e-6), and the same on every route
        {"Q8 wire, beside the sends",   nullptr, false, false, true},
        {"Q8 wire, after the sends",    nullptr, true,  false, true},
        {"Q8 wire, card to card",       nullptr, false, true,  true},
    };

    bool ok = true;
    std::vector<std::vector<float>> beside(n_evals); // the last pass beside the sends, its outputs
    ggml_backend_dev_t meta = ggml_backend_meta_device(gpus.data(), 2, split_by_name, nullptr);
    for (const pass & ps : passes) {
        set_env("GGML_CUDA_AR_COPY_ENGINE_CAPTURE", "0");
        set_env("GGML_CUDA_AR_BF16_THRESHOLD", ps.bf16_threshold);
        set_env("GGML_CUDA_AR_COPY_ONE_STREAM", ps.one_stream ? "1" : nullptr);
        set_env("GGML_CUDA_AR_COPY_PEER", ps.card_to_card ? nullptr : "0");
        set_env("GGML_CUDA_AR_WIRE_Q8", ps.q8 ? "1" : nullptr);

        const int n_pipelines_before = n_pipelines;
        ggml_backend_t cpu     = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        ggml_backend_t backend = ggml_backend_dev_init(meta, nullptr);
        {
            ggml_backend_t backends[2] = {backend, cpu};
            ffn_stack stack(backends, 2, ggml_backend_dev_buffer_type(meta), w_data);
            for (int e = 0; e < n_evals; e++) {
                const int k = order[e];
                const std::vector<float> out = stack.compute(k, xs[e]);
                const double err = nmse(refs[e], out);
                const bool ok_eval = std::isfinite(err) && err < 1e-4;
                printf("%s %s, eval %d, %lld columns: NMSE vs CPU %.3e\n", ok_eval ? "ok  " : "FAIL", ps.name, e + 1,
                       (long long) n_tok[k], err);
                ok = ok && ok_eval;
                if (!ps.one_stream && !ps.card_to_card) {
                    beside[e] = out;
                    continue;
                }
                size_t n_diff = 0;
                double max_diff = 0.0;
                for (size_t i = 0; i < out.size(); i++) {
                    if (memcmp(&out[i], &beside[e][i], sizeof(float)) != 0) {
                        n_diff++;
                        max_diff = std::max(max_diff, (double) std::fabs(out[i] - beside[e][i]));
                    }
                }
                printf("%s %s, eval %d: %zu of %zu values differ from beside the sends (largest by %.3e)\n",
                       n_diff == 0 ? "ok  " : "FAIL", ps.name, e + 1, n_diff, out.size(), max_diff);
                ok = ok && n_diff == 0;
            }
        }
        // card to card wherever the cards map each other's memory and the pass leaves the switch on, and nowhere else
        const bool want_card_to_card = ps.card_to_card && last_p2p;
        const bool ok_pipeline = n_pipelines == n_pipelines_before + 1 && last_one_stream == ps.one_stream &&
            last_card_to_card == want_card_to_card;
        printf("%s %s: %d internal AllReduce pipeline initialized (1 expected), receives %s (%s expected)%s\n",
               ok_pipeline ? "ok  " : "FAIL", ps.name, n_pipelines - n_pipelines_before,
               last_card_to_card ? "card to card" : last_one_stream ? "after the sends" : "beside the sends",
               want_card_to_card ? "card to card" : ps.one_stream ? "after the sends" : "beside the sends",
               ps.card_to_card && !last_p2p ? ", the cards cannot map each other's memory" : "");
        ok = ok && ok_pipeline;
        ggml_backend_free(backend);
        ggml_backend_free(cpu);
    }
    ggml_log_set(nullptr, nullptr);

    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
