#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/q8-layout.cuh"
#include "ggml-recurrent-arena.h"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-copy.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fp8.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/situ-fwht64.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/l2-issue.cuh"
#include "ggml-cuda/lora-rank1.cuh"
#include "ggml-cuda/f32-few.cuh"
#include "ggml-cuda/fuse-moe.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmq-few.cuh"
#include "ggml-cuda/mmq-tma-tiles.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/mmvq-pq2-mma.cuh"
#include "ggml-cuda/moe-fuse.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/nvtx.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/sleep.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/attn-res.cuh"
#include "ggml-cuda/attn-prep.cuh"
#include "ggml-cuda/loop-control.cuh"
#include "ggml-cuda/short-conv.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/chunk_gated_delta_net.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/kpool-mask.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <cfloat>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <unordered_set>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ggml-backend-dl.h"
#include <nvml.h>
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

// GGML_CUDA_TIME_LAUNCH=1 reports cudaGraphLaunch's own host duration, because a profiler cannot answer the question it
// raises. nsys inflates this call about 39x: a standalone 400-node graph that its own process times at 1.3 us with
// clock_gettime reads 50.6 us by that same clock once nsys is attached, and nsys reports 51.1 us. So every host-side
// attribution taken from a trace is unreliable at this scale -- including the one that put 66 % of a decode token's
// 444.6 us device-idle gap on this call. Off (the default) this costs one test of a static flag.
static bool ggml_cuda_time_launch() {
    static const bool enabled = ggml_env_switch("GGML_CUDA_TIME_LAUNCH");
    return enabled;
}

// a running mean a device, reported every 64 launches so the print is never itself the measurement
static void ggml_cuda_time_launch_record(int device, double us) {
    static std::mutex mtx;
    static double     sum[GGML_CUDA_MAX_DEVICES] = {};
    static int        cnt[GGML_CUDA_MAX_DEVICES] = {};
    std::lock_guard<std::mutex> lock(mtx);
    sum[device] += us;
    cnt[device] += 1;
    if (cnt[device] % 64 == 0) {
        // straight to stderr, not GGML_LOG_*: llama-bench installs a log callback that drops INFO and WARN, which cost
        // two builds to discover
        fprintf(stderr, "cudaGraphLaunch host cost: device %d, %d launches, mean %.1f us\n",
                device, cnt[device], sum[device] / cnt[device]);
    }
}

// GGML_CUDA_COUNT_INFLIGHT=1 prints, before each replay launch, the device's earlier replays not yet finished, so the last
// line before a hang tells a host that ran far ahead (many) from one launch that cannot enqueue (0 or 1).
static bool ggml_cuda_count_inflight() {
    static const bool enabled = ggml_env_switch("GGML_CUDA_COUNT_INFLIGHT");
    return enabled;
}

struct ggml_cuda_inflight_count {
    std::mutex              mtx;
    std::deque<cudaEvent_t> events[GGML_CUDA_MAX_DEVICES]; // one a replay not yet seen finished, oldest first
    int64_t                 launched[GGML_CUDA_MAX_DEVICES] = {};
};

static ggml_cuda_inflight_count & ggml_cuda_inflight() {
    static ggml_cuda_inflight_count c;
    return c;
}

// drop the replays that finished, and print launched and in flight, straight to stderr like the launch timer
static void ggml_cuda_count_inflight_before(int device) {
    ggml_cuda_inflight_count & c = ggml_cuda_inflight();
    std::lock_guard<std::mutex> lock(c.mtx);
    std::deque<cudaEvent_t> & q = c.events[device];
    while (!q.empty()) {
        const cudaError_t err = cudaEventQuery(q.front());
        if (err == cudaErrorNotReady) {
            (void) cudaGetLastError();
            break;
        }
        CUDA_CHECK(err);
        CUDA_CHECK(cudaEventDestroy(q.front()));
        q.pop_front();
    }
    fprintf(stderr, "capture launch: device %d, launched %lld, in flight %zu\n", device, (long long) c.launched[device], q.size());
}

static void ggml_cuda_count_inflight_after(int device, cudaStream_t stream) {
    ggml_cuda_inflight_count & c = ggml_cuda_inflight();
    std::lock_guard<std::mutex> lock(c.mtx);
    cudaEvent_t e;
    CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(e, stream));
    c.events[device].push_back(e);
    c.launched[device]++;
}

// The ledger (ggml-ledger.h) of a device: every graph evaluation by how it ran (a replay of a captured graph, a
// capture, a direct evaluation and why it was direct, an evaluation inside the meta backend's capture), its host
// time, and on the decodes the ledger times, how long the device had it: from an event the stream reaches when it
// begins the evaluation to one it reaches when the evaluation's last work is done. A step's wall time less those
// spans is what the device spent with none of this context's work.
enum ggml_cuda_ledger_kind {
    GGML_CUDA_LEDGER_REPLAY,
    GGML_CUDA_LEDGER_CAPTURE,
    GGML_CUDA_LEDGER_DIRECT,
    GGML_CUDA_LEDGER_OUTER,
    GGML_CUDA_LEDGER_KINDS,
};

struct ggml_cuda_ledger_span {
    cudaEvent_t begin = nullptr;
    cudaEvent_t end   = nullptr;
};

struct ggml_cuda_ledger_device {
    std::once_flag once;
    int eval_us[GGML_CUDA_LEDGER_KINDS];
    int eval_nodes   = -1;
    int span_us      = -1;
    int launch_outer = -1;
    int instantiate  = -1;
    int outer_instantiate = -1;
    int outer_recycle = -1;
    int mem_used_mib = -1;
    int graphs_held  = -1;

    std::mutex                        mtx;
    std::deque<ggml_cuda_ledger_span> pending; // spans whose end the device has not reached, oldest first
    std::vector<ggml_cuda_ledger_span> spare;
    int64_t                           mem_read_us = 0;

    void init(int device) {
        std::call_once(once, [&] {
            eval_us[GGML_CUDA_LEDGER_REPLAY]  = ggml_ledger_slot_at("cuda.eval.replay_us", device);
            eval_us[GGML_CUDA_LEDGER_CAPTURE] = ggml_ledger_slot_at("cuda.eval.capture_us", device);
            eval_us[GGML_CUDA_LEDGER_DIRECT]  = ggml_ledger_slot_at("cuda.eval.direct_us", device);
            eval_us[GGML_CUDA_LEDGER_OUTER]   = ggml_ledger_slot_at("cuda.eval.outer_us", device);
            eval_nodes   = ggml_ledger_slot_at("cuda.eval.nodes", device);
            span_us      = ggml_ledger_slot_at("cuda.span_us", device);
            launch_outer = ggml_ledger_slot_at("cuda.outer.launch", device);
            instantiate  = ggml_ledger_slot_at("cuda.graph.instantiate_us", device);
            outer_instantiate = ggml_ledger_slot_at("cuda.outer.instantiate_us", device);
            outer_recycle = ggml_ledger_slot_at("cuda.outer.recycle_us", device);
            mem_used_mib = ggml_ledger_slot_at("cuda.mem.used_mib", device);
            graphs_held  = ggml_ledger_slot_at("cuda.graph.held", device);
        });
    }
};

static ggml_cuda_ledger_device & ggml_cuda_ledger(int device) {
    static ggml_cuda_ledger_device devices[GGML_CUDA_MAX_DEVICES];
    devices[device].init(device);
    return devices[device];
}

// the spans the device finished go to the ledger; called with the device current
static void ggml_cuda_ledger_collect(ggml_cuda_ledger_device & led) {
    std::lock_guard<std::mutex> lock(led.mtx);
    while (!led.pending.empty()) {
        const ggml_cuda_ledger_span span = led.pending.front();
        const cudaError_t err = cudaEventQuery(span.end);
        if (err == cudaErrorNotReady) {
            (void) cudaGetLastError();
            break;
        }
        CUDA_CHECK(err);
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, span.begin, span.end));
        ggml_ledger_add(led.span_us, (int64_t) (ms * 1000.0f));
        led.pending.pop_front();
        led.spare.push_back(span);
    }
}

static ggml_cuda_ledger_span ggml_cuda_ledger_span_begin(ggml_cuda_ledger_device & led, cudaStream_t stream) {
    ggml_cuda_ledger_span span;
    {
        std::lock_guard<std::mutex> lock(led.mtx);
        if (!led.spare.empty()) {
            span = led.spare.back();
            led.spare.pop_back();
        }
    }
    if (span.begin == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&span.begin, cudaEventDefault));
        CUDA_CHECK(cudaEventCreateWithFlags(&span.end, cudaEventDefault));
    }
    CUDA_CHECK(cudaEventRecord(span.begin, stream));
    return span;
}

static void ggml_cuda_ledger_span_end(ggml_cuda_ledger_device & led, const ggml_cuda_ledger_span & span, cudaStream_t stream) {
    CUDA_CHECK(cudaEventRecord(span.end, stream));
    std::lock_guard<std::mutex> lock(led.mtx);
    led.pending.push_back(span);
}

// used memory of the device, once a second at most: cudaMemGetInfo is about 27 us
static void ggml_cuda_ledger_memory(ggml_cuda_ledger_device & led) {
    const int64_t now = ggml_time_us();
    {
        std::lock_guard<std::mutex> lock(led.mtx);
        if (now - led.mem_read_us < 1'000'000) {
            return;
        }
        led.mem_read_us = now;
    }
    size_t free = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    ggml_ledger_set(led.mem_used_mib, (int64_t) ((total - free) >> 20));
}

// One graph evaluation in the ledger, from its making to its end. kind and reason are set once the evaluation
// knows how it runs; in the meta backend's capture the stream is recording, so no event goes on it.
struct ggml_cuda_ledger_eval {
    ggml_cuda_ledger_device * led   = nullptr;
    cudaStream_t              stream = nullptr;
    int                       device = 0;
    int                       kind   = GGML_CUDA_LEDGER_DIRECT;
    const char *              reason = nullptr;
    bool                      timed  = false;
    ggml_cuda_ledger_span     span;
    int64_t                   t0     = 0;

    ggml_cuda_ledger_eval(int device, cudaStream_t stream, bool capturing, int n_nodes, size_t held) : stream(stream), device(device) {
        if (!ggml_ledger_on()) {
            return;
        }
        led = &ggml_cuda_ledger(device);
        ggml_cuda_ledger_collect(*led);
        ggml_cuda_ledger_memory(*led);
        ggml_ledger_add(led->eval_nodes, n_nodes);
        ggml_ledger_set(led->graphs_held, (int64_t) held);
        timed = !capturing && ggml_ledger_step_timed();
        if (timed) {
            span = ggml_cuda_ledger_span_begin(*led, stream);
        }
        t0 = ggml_time_us();
    }

    ~ggml_cuda_ledger_eval() {
        if (led == nullptr) {
            return;
        }
        ggml_ledger_add(led->eval_us[kind], ggml_time_us() - t0);
        if (kind == GGML_CUDA_LEDGER_DIRECT && reason != nullptr) {
            // why a graph the device could have replayed was run kernel by kernel
            static thread_local std::unordered_map<uint64_t, int> slots;
            const uint64_t key = ((uint64_t) (uintptr_t) reason << 6) ^ (uint64_t) device;
            auto it = slots.find(key);
            if (it == slots.end()) {
                const std::string name = std::string("cuda.eval.direct.") + reason;
                it = slots.emplace(key, ggml_ledger_slot_at(name.c_str(), device)).first;
            }
            ggml_ledger_add(it->second, 1);
        }
        if (timed) {
            ggml_cuda_ledger_span_end(*led, span, stream);
        }
    }
};

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_env_switch("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_env_switch("GGML_CUDA_NO_PINNED");
    return disabled;
}

static bool ggml_cuda_register_host_enabled() {
    static const bool enabled = ggml_env_switch("GGML_CUDA_REGISTER_HOST");
    return enabled;
}

static bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_env_switch("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = ggml_env_switch("GGML_CUDA_P2P");
    return enabled;
}

bool ggml_cuda_pool_debug_enabled() {
    static const bool enabled = ggml_env_switch("GGML_CUDA_POOL_DEBUG");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = (int) ggml_env_int("GGML_OP_OFFLOAD_MIN_BATCH");
    return min_batch;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}
#endif // defined(GGML_USE_HIP)

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static void ggml_cuda_probe_nvlink(
        ggml_cuda_device_info & info,
        decltype(&nvmlDeviceGetHandleByPciBusId_v2) get_device,
        decltype(&nvmlDeviceGetP2PStatus) get_p2p_status);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#if defined(_WIN32)
    // NVML is installed by the driver; its NVSMI directory is not added to PATH on Windows.
    dl_handle_ptr library(LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (!library) {
        const DWORD size = GetEnvironmentVariableW(L"ProgramW6432", nullptr, 0);
        if (size > 0) {
            std::wstring path(size, L'\0');
            const DWORD length = GetEnvironmentVariableW(L"ProgramW6432", &path[0], size);
            if (length > 0 && length < size) {
                path.resize(length);
                path += L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
                if (fs::path(path).is_absolute()) {
                    library.reset(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                }
            }
        }
    }
#else
    dl_handle_ptr library(dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL));
#endif // defined(_WIN32)
    const auto get_symbol = [&](const char * name) {
#if defined(_WIN32)
        return library ? GetProcAddress(library.get(), name) : nullptr;
#else
        return library ? dlsym(library.get(), name) : nullptr;
#endif // defined(_WIN32)
    };
    const auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(get_symbol("nvmlInit_v2"));
    const auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(get_symbol("nvmlShutdown"));
    const auto get_device = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(get_symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto get_brand = reinterpret_cast<decltype(&nvmlDeviceGetBrand)>(get_symbol("nvmlDeviceGetBrand"));
    const auto get_p2p_status = reinterpret_cast<decltype(&nvmlDeviceGetP2PStatus)>(get_symbol("nvmlDeviceGetP2PStatus"));
    const bool nvml_initialized = init && shutdown && get_device && get_brand && init() == NVML_SUCCESS;

    const auto should_use_fp32_acc = [&](const cudaDeviceProp & prop, const int cc) {
        if (cc == GGML_CUDA_CC_GB10) {
            return true;
        }
        if (!fast_bf16_hardware_available(cc) || !nvml_initialized) {
            return false;
        }

        // CUDA and NVML device indices can differ, e.g. with CUDA_VISIBLE_DEVICES.
        char pci_bus_id[32];
        snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0",
                 (unsigned int) prop.pciDomainID, (unsigned int) prop.pciBusID, (unsigned int) prop.pciDeviceID);
        nvmlDevice_t device = nullptr;
        nvmlBrandType_t brand = NVML_BRAND_UNKNOWN;
        bool prefer_fp32_acc = false;
        if (get_device(pci_bus_id, &device) == NVML_SUCCESS && get_brand(device, &brand) == NVML_SUCCESS) {
            prefer_fp32_acc = brand == NVML_BRAND_QUADRO ||
                              brand == NVML_BRAND_QUADRO_RTX ||
                              brand == NVML_BRAND_NVIDIA_RTX;
        }
        return prefer_fp32_acc;
    };
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        if (info.devices[id].virtual_index == 0) {
            info.devices[id].prefer_fp32_acc = should_use_fp32_acc(prop, info.devices[id].cc);
        } else {
            info.devices[id].prefer_fp32_acc = info.devices[physical_id].prefer_fp32_acc;
        }
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        {
            // the device's profile, what a roofline or a launch shape is sized from; a roofline measurement reads this
            // line. DRAM is the peak the memory clock and bus give (two transfers a clock), not a measured rate.
            enum { SM_KHZ, MEM_KHZ, BUS_BITS, REGS_SM, SMEM_SM, THREADS_SM, BLOCKS_SM, L2, L2_PERSIST, L2_WINDOW, N_ATTR };
            const cudaDeviceAttr attrs[N_ATTR] = {
                cudaDevAttrClockRate, cudaDevAttrMemoryClockRate, cudaDevAttrGlobalMemoryBusWidth,
                cudaDevAttrMaxRegistersPerMultiprocessor, cudaDevAttrMaxSharedMemoryPerMultiprocessor,
                cudaDevAttrMaxThreadsPerMultiProcessor, cudaDevAttrMaxBlocksPerMultiprocessor, cudaDevAttrL2CacheSize,
                cudaDevAttrMaxPersistingL2CacheSize, cudaDevAttrMaxAccessPolicyWindowSize,
            };
            int v[N_ATTR] = {};
            for (int a = 0; a < N_ATTR; ++a) {
                CUDA_CHECK(cudaDeviceGetAttribute(&v[a], attrs[a], physical_id));
            }
            GGML_LOG_INFO("    profile: %d SMs at %d MHz, %d regs/SM, %d KiB smem/SM (%zu KiB/block opt-in), "
                          "%d threads/SM, %d blocks/SM, L2 %d KiB (persisting %d KiB), DRAM %.0f GB/s (%d MHz x %d bit)\n",
                          prop.multiProcessorCount, v[SM_KHZ] / 1000, v[REGS_SM], v[SMEM_SM] / 1024,
                          prop.sharedMemPerBlockOptin / 1024, v[THREADS_SM], v[BLOCKS_SM], v[L2] / 1024,
                          v[L2_PERSIST] / 1024, 2.0 * v[MEM_KHZ] * v[BUS_BITS] / 8 / 1e6, v[MEM_KHZ] / 1000,
                          v[BUS_BITS]);
            info.devices[id].l2_bytes         = (size_t) v[L2];
            info.devices[id].l2_persist_bytes = (size_t) v[L2_PERSIST];
            info.devices[id].l2_window_bytes  = (size_t) v[L2_WINDOW];
            info.devices[id].dram_gbs         = 2.0 * v[MEM_KHZ] * v[BUS_BITS] / 8 / 1e6;
        }
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (nvml_initialized && get_p2p_status && info.physical_device_count >= 2) {
        ggml_cuda_probe_nvlink(info, get_device, get_p2p_status);
    }
    if (nvml_initialized) {
        (void) shutdown();
    }
    library.reset();
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (ggml_cuda_p2p_enabled()) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        ctx.capture_epoch.fetch_add(1, std::memory_order_release);
        int n_captured = 0;
        if (!ctx.cuda_graphs.empty()) {
            ggml_cuda_set_device(device);
        }
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            if (graph->instance != nullptr) {
                n_captured++;
                ctx.inner_retire_exec(graph.get(), /*detach_graph=*/ true);
            }
            ctx.cuda_graph_forget(graph.get()); // out of the context's executable totals and LRU list
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
        if (!ctx.outer_donors.empty() || !ctx.outer_retiring.empty() || !ctx.inner_retiring.empty()) {
            ggml_cuda_set_device(device);
            ctx.outer_retire_all_donors(/*drain_immediately=*/ false);
            ctx.outer_reap_retired();
            ctx.inner_reap_retired();
        }
#endif // USE_CUDA_GRAPH
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t max_size = CUDA_POOL_VMM_MAX_SIZE;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, max_size));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CUresult err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                while (err == CUDA_ERROR_OUT_OF_MEMORY && (max_size >> 1) >= reserve_size && (max_size >> 1) >= granularity) {
                    max_size >>= 1;
                    err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                }
                CU_CHECK(err);
                if (max_size < CUDA_POOL_VMM_MAX_SIZE) {
                    GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: reserved %.2f GiB of virtual memory instead of %.2f GiB\n",
                                  device, max_size / (1024.0 * 1024.0 * 1024.0), CUDA_POOL_VMM_MAX_SIZE / (1024.0 * 1024.0 * 1024.0));
                }
            }

            GGML_ASSERT(pool_size + reserve_size <= max_size);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

// Debug pool for NVIDIA compute-sanitizer, e.g.
// `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0`
// Allocations are exact-size and freed on release,
// allowing memcheck to catch out-of-bounds and use-after-free.
struct ggml_cuda_pool_debug : public ggml_cuda_pool {
    int device;
    size_t pool_size = 0;       // leak check (error if not zero at destruction)

    explicit ggml_cuda_pool_debug(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_debug() {
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr;
        CUDA_CHECK(ggml_cuda_device_malloc(&ptr, size, device));
        *actual_size = size;
        pool_size += size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
    if (ggml_cuda_pool_debug_enabled()) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_debug(device));
    }
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

ggml_backend_cuda_context::ggml_backend_cuda_context(int device) :
    device(device),
    name(GGML_CUDA_NAME + std::to_string(device)),
    concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()) {
}

#ifdef USE_CUDA_GRAPH
bool ggml_backend_cuda_context::any_cuda_graph_enabled() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && graph->is_enabled()) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_cuda_context::any_cuda_graph_has_instance() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && graph->instance != nullptr) {
            return true;
        }
    }
    return false;
}
#endif // USE_CUDA_GRAPH

#if defined(GGML_CUDA_USE_PDL)
bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    const int device = ggml_cuda_get_device();

    struct cache_key {
        int          device;
        const void * kernel;

        bool operator==(const cache_key & other) const { return device == other.device && kernel == other.kernel; }
    };

    struct cache_key_hash {
        // MurmurHash3 mixing function for better hash distribution (vs. just std::hash which in some implementations simply returns the identity)
        static size_t hash_mix(size_t x) {
            std::uint64_t       y = x;
            const std::uint64_t m = 0xe9846af9b1a615d;

            y ^= y >> 32;
            y *= m;
            y ^= y >> 32;
            y *= m;
            y ^= y >> 28;

            return static_cast<size_t>(y);
        }

        size_t operator()(const cache_key & key) const {
            // Use a nonzero seed to avoid mapping all-zero keys to zero
            size_t h = 42;
            h        = hash_mix(h + key.device);
            h        = hash_mix(h + reinterpret_cast<size_t>(key.kernel));
            return h;
        }
    };

    static std::mutex                                          cache_mutex;
    static std::unordered_map<cache_key, bool, cache_key_hash> cache;

    const cache_key             key = { device, kernel };
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto                  it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    cudaFuncAttributes attr = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    // PDL device-side primitives are emitted only for PTX versions >= 90.
    // We have to guard on a loaded kernel's PTX version so a kernel forward-JIT'ed
    // from pre-Hopper PTX to a Hopper-or-newer GPU does not opt into PDL.
    const bool can_use_pdl = attr.ptxVersion >= 90;
    cache.emplace(key, can_use_pdl);
    return can_use_pdl;
}
#endif // defined(GGML_CUDA_USE_PDL)

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

#if defined(GGML_CUDA_USE_L2_WINDOW)
static void ggml_cuda_l2_persist_release(int device);
#endif // defined(GGML_CUDA_USE_L2_WINDOW)

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    if (l2_issue_fork != nullptr) {
        CUDA_CHECK(cudaEventDestroy(l2_issue_fork));
        CUDA_CHECK(cudaEventDestroy(l2_issue_join));
    }
#ifdef USE_CUDA_GRAPH
    if (!outer_donors.empty() || !outer_retiring.empty() || !inner_retiring.empty()) {
        ggml_cuda_set_device(device);
        outer_retire_all_donors(/*drain_immediately=*/ true);
        outer_drain_retired();
        inner_drain_retired();
    }
#endif // USE_CUDA_GRAPH
#if defined(GGML_CUDA_USE_L2_WINDOW)
    if (l2_persisting) {
        ggml_cuda_l2_persist_release(device); // the last on the device returns the persisting lines and the set-aside
    }
#endif // defined(GGML_CUDA_USE_L2_WINDOW)
    if (fattn_kv_live_context.size != 0) {
        ggml_cuda_set_device(device);
        fattn_kv_live_context.release();
    }
    if (pq2_tile_counters.ptr != nullptr) {
        ggml_cuda_set_device(device);
        pq2_tile_counters.release();
    }
    if (l2_issue_stop.ptr != nullptr) {
        ggml_cuda_set_device(device);
        l2_issue_stop.release();
    }
    if (arrival_counters.ptr != nullptr) {
        ggml_cuda_set_device(device);
        arrival_counters.release();
    }
    if (ssm_conv_ab_slots.ptr != nullptr) {
        ggml_cuda_set_device(device);
        ssm_conv_ab_slots.release();
    }
    if (hc_front_tickets.ptr != nullptr) {
        ggml_cuda_set_device(device);
        hc_front_tickets.release();
    }
    if (async_batch_stage.active()) {
        ggml_cuda_set_device(device);
        async_batch_stage.release();
    }
    if (route_stats.ptr != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        unsigned long long counts[ggml_cuda_route_stats::size];
        CUDA_CHECK(cudaMemcpy(counts, route_stats.ptr, sizeof(counts), cudaMemcpyDeviceToHost));
        std::string rows, multiplicity;
        for (int i = 0; i < 8; ++i) rows += (i ? "," : "") + std::to_string(counts[4+i]);
        for (int i = 0; i < 64; ++i) multiplicity += (i ? "," : "") + std::to_string(counts[12+i]);
        GGML_LOG_INFO("GLM_ROUTE_STATS {\"device\":%d,\"calls\":%llu,\"pairs\":%llu,\"unique\":%llu,\"reused\":%llu,\"rows\":[%s],\"multiplicity\":[%s]}\n",
            device, counts[0], counts[1], counts[2], counts[3], rows.c_str(), multiplicity.c_str());
        CUDA_CHECK(cudaFree(route_stats.ptr));
    }
    if (mmq_route_log.records != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        unsigned int head[2] = {};
        CUDA_CHECK(cudaMemcpy(head, mmq_route_log.head, sizeof(head), cudaMemcpyDeviceToHost));
        const uint32_t kept = std::min<uint32_t>(head[0], mmq_route_log.capacity);
        std::vector<ggml_cuda_mmq_route_log::record> records(kept);
        if (kept > 0) {
            CUDA_CHECK(cudaMemcpy(records.data(), mmq_route_log.records, kept*sizeof(records[0]), cudaMemcpyDeviceToHost));
        }
        constexpr int hist_row = ggml_cuda_mmq_route_log::hist_bins + 1;
        std::vector<unsigned long long> hist;
        if (mmq_route_log.hist != nullptr) {
            hist.resize((size_t) ggml_cuda_mmq_route_log::hist_sites*hist_row);
            CUDA_CHECK(cudaMemcpy(hist.data(), mmq_route_log.hist, hist.size()*sizeof(hist[0]), cudaMemcpyDeviceToHost));
        }
        // a tensor's name is any bytes: as a JSON string, so that no name can end the string or the line early
        const auto quoted = [](const std::string & name) {
            std::string out = "\"";
            for (const unsigned char c : name) {
                if (c == '"' || c == '\\') {
                    out += '\\';
                    out += (char) c;
                } else if (c < 0x20) {
                    char escape[8];
                    snprintf(escape, sizeof(escape), "\\u%04x", (unsigned) c);
                    out += escape;
                } else {
                    out += (char) c;
                }
            }
            return out + "\"";
        };
        std::string text;
        char line[512];
        const int ctx = mmq_route_log.ctx;
        for (size_t i = 0; i < mmq_route_log.sites.size(); ++i) {
            const auto & site = mmq_route_log.sites[i];
            snprintf(line, sizeof(line), "MMQ_ROUTE_SITE {\"ctx\":%d,\"device\":%d,\"site\":%zu,\"name\":", ctx, device,
                     i);
            text += line + quoted(site.name);
            snprintf(line, sizeof(line), ",\"type\":\"%s\",\"experts\":%d,\"experts_total\":%d,\"paired\":%s}\n",
                     ggml_type_name((ggml_type) site.type), site.n_expert, site.n_expert_total,
                     site.paired ? "true" : "false");
            text += line;
        }
        for (size_t i = 0; !hist.empty() && i < mmq_route_log.sites.size() && i < (size_t) ggml_cuda_mmq_route_log::hist_sites; ++i) {
            const unsigned long long * h = hist.data() + i*hist_row;
            const int bins = std::min(mmq_route_log.sites[i].n_expert, ggml_cuda_mmq_route_log::hist_bins);
            snprintf(line, sizeof(line), "MMQ_ROUTE_HIST {\"ctx\":%d,\"device\":%d,\"site\":%zu,\"launches\":%llu,\"bins\":%d,\"hits\":[",
                     ctx, device, i, h[ggml_cuda_mmq_route_log::hist_bins], bins);
            text += line;
            for (int e = 0; e < bins; ++e) {
                text += (e ? "," : "") + std::to_string(h[e]);
            }
            text += "]}\n";
        }
        for (uint32_t i = 0; i < kept; ++i) {
            const auto & r = records[i];
            snprintf(line, sizeof(line), "MMQ_ROUTE {\"ctx\":%d,\"seq\":%u,\"eval\":%u,\"site\":%u,\"cols\":%u,"
                     "\"used\":%u,\"tiles8\":%u,\"tiles\":%u,\"j\":%u}\n",
                     ctx, i, r.eval, r.site, r.cols, r.used, r.tiles8, r.tiles, r.j);
            text += line;
        }
        snprintf(line, sizeof(line), "MMQ_ROUTE_END {\"ctx\":%d,\"device\":%d,\"ran\":%u,\"kept\":%u,\"capacity\":%u,"
                 "\"evals\":%u}\n", ctx, device, head[0], kept, mmq_route_log.capacity, head[1]);
        text += line;
        const char * path = getenv("GGML_CUDA_MMQ_ROUTE_LOG_FILE");
        bool filed = false;
        if (path && path[0]) {
            // A context's lines are opened, written and closed under one lock: a buffered write is not one append,
            // and contexts freed by different threads would otherwise splice their lines. The lock is the
            // process's; two processes are not to share a file.
            static std::mutex write_mutex;
            std::lock_guard<std::mutex> lock(write_mutex);
            FILE * file = fopen(path, "a");
            if (file == nullptr) {
                GGML_LOG_WARN("%s: cannot append to %s; the route log goes to the log\n", __func__, path);
            } else {
                const size_t written = fwrite(text.data(), 1, text.size(), file);
                const int    closed  = fclose(file);
                if (written != text.size() || closed != 0) {
                    GGML_LOG_WARN("%s: context %d's route log is incomplete in %s (%zu of %zu bytes)\n", __func__, ctx,
                                  path, written, text.size());
                }
                filed = true;
            }
        }
        if (!filed) {
            for (size_t at = 0; at < text.size();) {
                const size_t end = text.find('\n', at);
                GGML_LOG_INFO("%s\n", text.substr(at, end - at).c_str());
                at = end + 1;
            }
        }
        CUDA_CHECK(cudaFree(mmq_route_log.records));
        CUDA_CHECK(cudaFree(mmq_route_log.head));
        if (mmq_route_log.hist != nullptr) {
            CUDA_CHECK(cudaFree(mmq_route_log.hist));
        }
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        if (cublaslt_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasLtDestroy(cublaslt_handles[i]));
        }
#endif
    }
}


// cuda buffer

struct ggml_cuda_q8_transfer_workspace {
    static constexpr size_t capacity = 4*1024*1024;
    int device;
    void * data = nullptr;
    cudaEvent_t ready = nullptr;
    bool recorded = false;

    explicit ggml_cuda_q8_transfer_workspace(int device) : device(device) {}
    ~ggml_cuda_q8_transfer_workspace() {
        if (!data) { return; }
        ggml_cuda_set_device(device);
        if (recorded) { CUDA_CHECK(cudaEventSynchronize(ready)); }
        CUDA_CHECK(cudaEventDestroy(ready));
        CUDA_CHECK(cudaFree(data));
    }
};

struct ggml_cuda_q8_transfer_slot {
    std::mutex mutex;
    std::weak_ptr<ggml_cuda_q8_transfer_workspace> workspace;
};

static ggml_cuda_q8_transfer_slot & ggml_cuda_q8_transfer_slot_for(int device) {
    static ggml_cuda_q8_transfer_slot slots[GGML_CUDA_MAX_DEVICES];
    return slots[ggml_cuda_get_physical_device(device)];
}

struct ggml_backend_cuda_buffer_context {
    struct q8_entry {
        size_t bytes;
        uint32_t blocks_per_row;
#ifdef GGML_CUDA_Q8_TMA
        std::shared_ptr<ggml_cuda_q8_tma_descriptor> tma = {};
#endif
    };
    std::map<uintptr_t, q8_entry> q8_rows;
    std::set<uintptr_t> q8_written;
    std::mutex q8_mutex;
    const uint64_t q8_id = [] { static std::atomic<uint64_t> next{1}; return next.fetch_add(1); }();
    std::atomic<uint64_t> q8_revision{0};
    std::atomic<bool> q8_present{false};
    std::atomic<bool> q8_tracked{false};
    std::atomic<bool> q8_compute{false};
    std::shared_ptr<ggml_cuda_q8_transfer_workspace> q8_transfer;
    int device;
    void * dev_ptr = nullptr;
    void * host_ptr = nullptr;
    std::string name;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        ggml_cuda_set_device(device);
        if (q8_transfer) {
            std::lock_guard<std::mutex> lock(ggml_cuda_q8_transfer_slot_for(device).mutex);
            q8_transfer.reset();
        }
        if (host_ptr) {
            CUDA_CHECK(cudaFreeHost(host_ptr));
        } else {
            CUDA_CHECK(cudaFree(dev_ptr));
        }
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

bool ggml_cuda_buffer_is_host_mapped(const ggml_tensor * tensor) {
    while (tensor && tensor->view_src) { tensor = tensor->view_src; }
    if (tensor && tensor->buffer && ggml_backend_buft_is_meta(tensor->buffer->buft)) {
        const auto buft = tensor->buffer->buft;
        return buft == ggml_backend_dev_mapped_buffer_type(ggml_backend_buft_get_device(buft));
    }
    return tensor && tensor->buffer && ggml_backend_buffer_is_cuda(tensor->buffer) &&
        ((ggml_backend_cuda_buffer_context *) tensor->buffer->context)->host_ptr != nullptr;
}

template<bool write>
static bool ggml_cuda_mapped_transfer(const ggml_tensor * tensor, std::conditional_t<write, const void *, void *> data,
        size_t offset, size_t size, cudaStream_t stream, size_t copies = 1, size_t tensor_stride = 0, size_t host_stride = 0) {
    if (!ggml_cuda_buffer_is_host_mapped(tensor)) { return false; }
    const ggml_tensor * root = tensor;
    while (root->view_src) { root = root->view_src; }
    GGML_ASSERT(ggml_backend_buffer_is_cuda(root->buffer));
    auto * ctx = (ggml_backend_cuda_buffer_context *) root->buffer->context;
    char * host = (char *) ctx->host_ptr + ((uintptr_t) tensor->data - (uintptr_t) ctx->dev_ptr) + offset;
    // Host-to-host CUDA copies do not order host access after pending kernel writes.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < copies; ++i) {
        if constexpr (write) { memcpy(host + i*tensor_stride, (const char *) data + i*host_stride, size); }
        else { memcpy((char *) data + i*host_stride, host + i*tensor_stride, size); }
    }
    return true;
}

ggml_cuda_q8_layout ggml_cuda_q8_layout_of(const ggml_tensor * tensor, const ggml_cuda_q8_tma_descriptor ** maps) {
    if (maps) { *maps = nullptr; }
    if (tensor == nullptr || tensor->data == nullptr) { return {}; }
    const ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (!buffer || !ggml_backend_buffer_is_cuda(buffer)) { return {}; }
    auto * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    if (!ctx->q8_present.load(std::memory_order_acquire)) { return {}; }
    struct cached_layout {
        uint64_t owner = 0, revision = 0;
        ggml_cuda_q8_layout layout = {};
        const ggml_cuda_q8_tma_descriptor * maps = nullptr;
    };
    static thread_local cached_layout cache;
    const uintptr_t address = (uintptr_t) tensor->data;
    const uint64_t revision = ctx->q8_revision.load(std::memory_order_acquire);
    if (cache.owner == ctx->q8_id && cache.revision == revision && address >= (uintptr_t) cache.layout.base &&
        address - (uintptr_t) cache.layout.base < cache.layout.bytes) {
        auto layout = cache.layout;
        layout.offset = address - (uintptr_t) layout.base;
        GGML_ASSERT(ggml_nbytes(tensor) <= layout.bytes - layout.offset);
        if (maps) { *maps = cache.maps; }
        return layout;
    }
    std::lock_guard<std::mutex> lock(ctx->q8_mutex);
    auto it = ctx->q8_rows.upper_bound(address);
    if (it == ctx->q8_rows.begin()) { return {}; }
    --it;
    const size_t offset = address - it->first;
    if (offset >= it->second.bytes) { return {}; }
    GGML_ASSERT(ggml_nbytes(tensor) <= it->second.bytes - offset);
    cache.owner = ctx->q8_id;
    cache.revision = ctx->q8_revision.load(std::memory_order_relaxed);
    cache.layout = {(char *) it->first, offset, it->second.bytes, init_fastdiv_values(it->second.blocks_per_row)};
    cache.maps = nullptr;
#ifdef GGML_CUDA_Q8_TMA
    cache.maps = it->second.tma.get();
#endif
    if (maps) { *maps = cache.maps; }
    return cache.layout;
}

static void ggml_cuda_q8_register(ggml_backend_buffer_t buffer, const ggml_tensor * tensor) {
    static const bool enabled = ggml_env_switch("GGML_CUDA_Q8_SPLIT");
    if (!enabled) { return; }
    // A write through a view chooses the root's representation, exactly once.
    // A tensor first written as canonical can never be reinterpreted in place.
    while (tensor->view_src) { tensor = tensor->view_src; }
    if (tensor->type != GGML_TYPE_Q8_0) { return; }
    auto * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    if (ctx->host_ptr) { return; }
    if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        ctx->q8_compute.store(true, std::memory_order_relaxed);
        return;
    }
    if (ctx->q8_compute.load(std::memory_order_relaxed)) { return; }
    std::lock_guard<std::mutex> lock(ctx->q8_mutex);
    if (!ctx->q8_written.emplace((uintptr_t) tensor->data).second) { return; }
    ctx->q8_tracked.store(true, std::memory_order_release);
    if (tensor->type != GGML_TYPE_Q8_0 || !ggml_is_contiguous(tensor) ||
            tensor->ne[0] % 256 != 0 || tensor->ne[2] != 1 || tensor->ne[3] != 1 ||
            ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            ggml_nbytes(tensor) > UINT32_MAX) { return; }
    if (ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_BLACKWELL) { return; }
    ggml_backend_cuda_buffer_context::q8_entry entry{ggml_nbytes(tensor), (uint32_t) (tensor->ne[0] / QK8_0)};
#ifdef GGML_CUDA_Q8_TMA
    if (ggml_env_switch("GGML_CUDA_Q8_TMA")) {
        entry.tma = ggml_cuda_q8_tma_create(tensor->data, tensor->ne[0], tensor->ne[1]);
    }
#endif
    ctx->q8_rows.emplace((uintptr_t) tensor->data, std::move(entry));
    ctx->q8_revision.fetch_add(1, std::memory_order_release);
    ctx->q8_present.store(true, std::memory_order_release);
}

void ggml_cuda_q8_prepare_write(const ggml_tensor * tensor) {
    auto * root = tensor;
    while (root->view_src) { root = root->view_src; }
    if (root->buffer && ggml_backend_buffer_is_cuda(root->buffer)) {
        ggml_cuda_q8_register(root->buffer, tensor);
    }
}

// One 4 MiB scratch per physical device, shared by its packed buffers until their last release. Events order different streams.
// Allocation failure uses one host row and no extra device memory.
template<bool write>
static void ggml_cuda_q8_transfer(ggml_backend_cuda_buffer_context & ctx, const ggml_tensor * tensor,
                                  std::conditional_t<write, const void *, void *> host, size_t offset, size_t size, cudaStream_t stream,
                                  size_t copies = 1, size_t tensor_stride = 0, size_t host_stride = 0, bool async = false) {
    auto layout = ggml_cuda_q8_layout_of(tensor);
    GGML_ASSERT(layout.base != nullptr && offset <= ggml_nbytes(tensor) && size <= ggml_nbytes(tensor) - offset);
    if (size == 0 || copies == 0) { return; }
    GGML_ASSERT(!tensor_stride || copies - 1 <= (ggml_nbytes(tensor) - offset - size)/tensor_stride);
    layout.offset += offset;
    auto & slot = ggml_cuda_q8_transfer_slot_for(ctx.device);
    std::lock_guard<std::mutex> lock(slot.mutex);
    if (!ctx.q8_transfer) {
        ctx.q8_transfer = slot.workspace.lock();
        if (!ctx.q8_transfer) {
            ctx.q8_transfer = std::make_shared<ggml_cuda_q8_transfer_workspace>(ctx.device);
            slot.workspace = ctx.q8_transfer;
        }
    }
    auto & workspace = *ctx.q8_transfer;
    const size_t capacity = ggml_cuda_q8_transfer_workspace::capacity;
    cudaError_t err = cudaSuccess;
    if (!workspace.data) {
        err = cudaMalloc(&workspace.data, capacity);
        if (err == cudaSuccess) { CUDA_CHECK(cudaEventCreateWithFlags(&workspace.ready, cudaEventDisableTiming)); }
    }
    if (err != cudaSuccess) {
        workspace.data = nullptr;
        (void) cudaGetLastError();
        const size_t row_bytes = layout.blocks_per_row.z * sizeof(block_q8_0);
        const ggml_q8_0_split_layout row_layout{layout.blocks_per_row.z};
        std::vector<char> row(row_bytes);
        for (size_t copy = 0; copy < copies; ++copy) {
            for (size_t done = 0; done < size;) {
                const size_t logical = layout.offset + copy*tensor_stride + done;
                const size_t in_row = logical % row_bytes;
                const size_t count = std::min(size - done, row_bytes - in_row);
                char * device_row = layout.base + logical - in_row;
                CUDA_CHECK(cudaMemcpyAsync(row.data(), device_row, row_bytes, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                for (size_t i = 0; i < count; ++i) {
                    if constexpr (write) { row[row_layout.offset(in_row + i)] = ((const char *) host)[copy*host_stride + done + i]; }
                    else       { ((char *) host)[copy*host_stride + done + i] = row[row_layout.offset(in_row + i)]; }
                }
                if constexpr (write) {
                    CUDA_CHECK(cudaMemcpyAsync(device_row, row.data(), row_bytes, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }
                done += count;
            }
        }
        return;
    }
    void * scratch = workspace.data;
    if (workspace.recorded) { CUDA_CHECK(cudaStreamWaitEvent(stream, workspace.ready, 0)); }
    for (size_t copy = 0; copy < copies; ++copy) {
        for (size_t done = 0; done < size;) {
            const size_t count = std::min(capacity, size - done);
            auto chunk = layout;
            chunk.offset += copy*tensor_stride + done;
            if constexpr (write) {
                CUDA_CHECK(cudaMemcpyAsync(scratch, (const char *) host + copy*host_stride + done, count, cudaMemcpyHostToDevice, stream));
                ggml_cuda_q8_copy_bytes(scratch, {}, nullptr, chunk, count, stream);
            } else {
                ggml_cuda_q8_copy_bytes(nullptr, chunk, scratch, {}, count, stream);
                CUDA_CHECK(cudaMemcpyAsync((char *) host + copy*host_stride + done, scratch, count, cudaMemcpyDeviceToHost, stream));
            }
            done += count;
        }
    }
    CUDA_CHECK(cudaEventRecord(workspace.ready, stream));
    workspace.recorded = true;
    if (!async) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    // A replacement ends every overlapping packed lifetime, including a new tensor starting inside an old one.
    if (ctx->q8_tracked.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(ctx->q8_mutex);
        const uintptr_t begin = (uintptr_t) tensor->data;
        const uintptr_t end = begin + ggml_backend_buft_get_alloc_size(buffer->buft, tensor);
        auto it = ctx->q8_rows.lower_bound(begin);
        if (it != ctx->q8_rows.begin()) {
            auto previous = std::prev(it);
            if (previous->first + previous->second.bytes > begin) { it = previous; }
        }
        bool changed = false;
        while (it != ctx->q8_rows.end() && it->first < end) {
            ctx->q8_written.erase(it->first);
            it = ctx->q8_rows.erase(it);
            changed = true;
        }
        ctx->q8_written.erase(ctx->q8_written.lower_bound(begin), ctx->q8_written.lower_bound(end));
        if (changed) {
            ctx->q8_revision.fetch_add(1, std::memory_order_release);
            ctx->q8_present.store(!ctx->q8_rows.empty(), std::memory_order_release);
        }
        ctx->q8_tracked.store(!ctx->q8_written.empty(), std::memory_order_release);
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            if (ctx->host_ptr) {
                memset((char *) ctx->host_ptr + ((uintptr_t) tensor->data - (uintptr_t) ctx->dev_ptr) + original_size, 0, padded_size - original_size);
            } else {
                CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
                CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ctx->host_ptr) {
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        memset((char *) ctx->host_ptr + ((uintptr_t) tensor->data - (uintptr_t) ctx->dev_ptr) + offset, value, size);
        return;
    }
    ggml_cuda_q8_register(buffer, tensor);
    auto layout = ggml_cuda_q8_layout_of(tensor);
    if (layout.base) {
        layout.offset += offset;
        ggml_cuda_q8_memset_bytes(layout, value, size, cudaStreamPerThread);
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return;
    }
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ggml_cuda_mapped_transfer<true>(tensor, data, offset, size, cudaStreamPerThread)) { return; }
    ggml_cuda_q8_register(buffer, tensor);
    if (ggml_cuda_q8_layout_of(tensor).base) {
        ggml_cuda_q8_transfer<true>(*ctx, tensor, data, offset, size, cudaStreamPerThread);
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ggml_cuda_mapped_transfer<false>(tensor, data, offset, size, cudaStreamPerThread)) { return; }
    if (ggml_cuda_q8_layout_of(tensor).base) {
        ggml_cuda_q8_transfer<false>(*ctx, tensor, data, offset, size, cudaStreamPerThread);
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ggml_cuda_mapped_transfer<true>(tensor, data, offset, size, cudaStreamPerThread, n_copies, stride_tensor, stride_data)) { return; }
    ggml_cuda_q8_register(buffer, tensor);
    if (ggml_cuda_q8_layout_of(tensor).base) {
        ggml_cuda_q8_transfer<true>(*ctx, tensor, data, offset, size, cudaStreamPerThread, n_copies, stride_tensor, stride_data);
        return;
    }
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ggml_cuda_mapped_transfer<false>(tensor, data, offset, size, cudaStreamPerThread, n_copies, stride_tensor, stride_data)) { return; }
    if (ggml_cuda_q8_layout_of(tensor).base) {
        ggml_cuda_q8_transfer<false>(*ctx, tensor, data, offset, size, cudaStreamPerThread, n_copies, stride_tensor, stride_data);
        return;
    }
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

// A batched copy moves the device's bytes as they are, so not a tensor of a buffer in host memory or with a q8 row layout.
static bool ggml_cuda_tensor_n_plain(const struct ggml_tensor * const * tensors, size_t n_tensors) {
    const ggml_tensor * prev = nullptr;
    for (size_t i = 0; i < n_tensors; i++) {
        if (tensors[i] == prev) {
            continue;
        }
        prev = tensors[i];
        if (ggml_cuda_buffer_is_host_mapped(prev) || ggml_cuda_q8_layout_of(prev).base) {
            return false;
        }
    }
    return true;
}

// GGML_TENSOR_N_STAGE_LEGACY=1: a batch is not copied through the device's scratch (ggml_cuda_get_tensor_n_staged)
static bool ggml_cuda_tensor_n_stage() {
    static const bool legacy = ggml_env_switch("GGML_TENSOR_N_STAGE_LEGACY");
    return !legacy;
}

static void ggml_backend_cuda_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_cuda_q8_register(tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer, tensors[i]);
    }
    if (!ggml_cuda_tensor_n_plain(tensors, n_tensors)) {
        for (size_t i = 0; i < n_tensors; i++) {
            if (sizes[i] != 0) {
                ggml_backend_cuda_buffer_set_tensor(tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer, tensors[i], data[i], offsets[i], sizes[i]);
            }
        }
        return;
    }

    // As the read below: a batch the scratch holds at once goes through it, a larger one is written from pinned host memory
    // (ggml_cuda_set_tensor_n, upstream's batched write), and goes through the scratch when that call does not take it.
    const bool stage = ggml_cuda_tensor_n_stage();
    bool fits = stage;
    for (size_t i = 0, bytes = 0; i < n_tensors && fits; i++) {
        bytes += sizes[i];
        fits = bytes <= ggml_cuda_tensor_n_stage_bytes;
    }
    if (fits && ggml_cuda_set_tensor_n_staged(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    if (!fits && !ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_set_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    if (stage && !fits && ggml_cuda_set_tensor_n_staged(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            (char *) tensors[i]->data + offsets[i],
            data[i],
            sizes[i],
            cudaMemcpyHostToDevice,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_tensor_n_plain(tensors, n_tensors)) {
        for (size_t i = 0; i < n_tensors; i++) {
            if (sizes[i] != 0) {
                ggml_backend_cuda_buffer_get_tensor(tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer, tensors[i], data[i], offsets[i], sizes[i]);
            }
        }
        return;
    }

    // A batch the scratch holds at once goes through it, or range by range when it is too few ranges for that: pinning its host memory for the read below costs more than its copies.
    // A larger one is read into pinned host memory (ggml_cuda_get_tensor_n), and goes through the scratch when that call does not take it.
    // GGML_TENSOR_N_STAGE_READ=1: a larger one goes through the scratch first as well
    static const bool stage_read = ggml_env_switch("GGML_TENSOR_N_STAGE_READ");
    const bool stage = ggml_cuda_tensor_n_stage();
    bool fits = stage;
    for (size_t i = 0, bytes = 0; i < n_tensors && fits; i++) {
        bytes += sizes[i];
        fits = bytes <= ggml_cuda_tensor_n_stage_bytes;
    }
    if (stage && (fits || stage_read) && ggml_cuda_get_tensor_n_staged(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    if (!fits && !ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_get_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    if (stage && !fits && !stage_read && ggml_cuda_get_tensor_n_staged(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            data[i],
            (const char *) tensors[i]->data + offsets[i],
            sizes[i],
            cudaMemcpyDeviceToHost,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_cuda_q8_prepare_write(dst);
    if (ggml_cuda_buffer_is_host_mapped(src) || ggml_cuda_buffer_is_host_mapped(dst)) { return false; }
    if (ggml_cuda_q8_layout_of(src).base || ggml_cuda_q8_layout_of(dst).base) {
        return false; // canonical host fallback also covers peer and mixed-layout copies
    }

    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cuda_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        if (!ggml_backend_buffer_is_cuda(src_buf) || !ggml_backend_buffer_is_cuda(dst_buf)) {
            return false;
        }
        ggml_cuda_q8_prepare_write(dsts[i]);
        if (ggml_cuda_buffer_is_host_mapped(srcs[i]) || ggml_cuda_buffer_is_host_mapped(dsts[i])) {
            return false;
        }
        if (ggml_cuda_q8_layout_of(srcs[i]).base || ggml_cuda_q8_layout_of(dsts[i]).base) {
            return false; // packed Q8_0 weights require canonical host fallback
        }
    }

#ifdef GGML_CUDA_NO_PEER_COPY
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical != dst_physical) {
            return false;
        }
    }
#endif

    ggml_cuda_set_device(dst_ctx->device);

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            GGML_ABORT("peer copy not supported");
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dsts[i]->data, dst_physical, srcs[i]->data, src_physical, ggml_nbytes(srcs[i]), cudaStreamPerThread));
#endif
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ctx->host_ptr) {
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        memset(ctx->host_ptr, value, buffer->size);
        return;
    }
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_cuda_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_cuda_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_cuda_buffer_cpy_tensor_n,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
    bool host_mapped = false;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr = nullptr;
    void * host_ptr = nullptr;
    cudaError_t err;
    if (buft_ctx->host_mapped) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        err = cudaHostAlloc(&host_ptr, std::max(size, size_t(1)), cudaHostAllocMapped | cudaHostAllocPortable);
        if (err == cudaSuccess) {
            err = cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0);
            if (err != cudaSuccess) { CUDA_CHECK(cudaFreeHost(host_ptr)); }
        }
#else
        return nullptr;
#endif
    } else {
        err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    }
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB in %s failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->name.c_str(), cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);
    ctx->host_ptr = host_ptr;

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = ggml_nbytes(tensor);
    if (tensor->op == GGML_OP_FLASH_ATTN_EXT || tensor->op == GGML_OP_FLASH_ATTN_EXT_SPARSE) {
        size = ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor);
    } else if (tensor->op == GGML_OP_GATED_DELTA_NET) {
        size = ggml_cuda_gdn_get_alloc_size(tensor); // + the chunked prefill scratch when eligible
    }
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

static ggml_backend_buffer_type_t ggml_backend_cuda_mapped_buffer_type(ggml_backend_dev_t dev) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int device = ((ggml_backend_cuda_buffer_type_context *) ggml_backend_dev_buffer_type(dev)->context)->device;
    int supported = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrCanMapHostMemory, ggml_cuda_get_physical_device(device)));
    if (!supported) { return nullptr; }
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    static ggml_backend_buffer_type types[GGML_CUDA_MAX_DEVICES] = {};
    if (!types[device].context) {
        types[device] = {ggml_backend_cuda_buffer_type_interface, dev,
            new ggml_backend_cuda_buffer_type_context{device, GGML_CUDA_NAME + std::to_string(device) + "_HostMapped", true}};
    }
    return &types[device];
#else
    GGML_UNUSED(dev);
    return nullptr;
#endif
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing. NCCL gathers can also use `comms` with internal reductions. Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

    // Number of ranks in the communicator when each rank is a separate process. Zero unless
    // comm_init_rank created this context.
    int                         world_size = 0;

    // Number of ranks taking part in the reduction. For a communicator from comm_init_rank this is
    // world_size. Otherwise it is the number of backends this process holds. The NCCL reduction
    // uses it to choose the tensor size below which it reduces in F32 rather than converting to
    // BF16 first.
    size_t n_ranks() const {
        return world_size > 0 ? (size_t) world_size : backends.size();
    }

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
    bool                        gather_slices = false;
    uint64_t                    n_sliced_gathers = 0;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        if (n_sliced_gathers) {
            GGML_LOG_DEBUG("%s: %llu native NCCL slice gathers scheduled\n", __func__, (unsigned long long) n_sliced_gathers);
        }
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();
    const size_t n_ranks    = comm_ctx->n_ranks();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_ranks <= 2 && ne < 32768) || (n_ranks == 3 && ne < 131072) || (n_ranks >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Whether the internal AR pipeline takes these tensors: F32, F16 or BF16 of one
// shape on all devices, contiguously allocated and 16-byte aligned, or empty.
static bool ggml_backend_cuda_comm_internal_supports(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends >= 2 && n_backends <= GGML_CUDA_MAX_DEVICES);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
    }

    return true;
}

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors, const ggml_cgraph * const * next = nullptr) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    if (!ggml_backend_cuda_comm_internal_supports(comm_ctx, tensors)) {
        return false;
    }
    if (ggml_nelements(tensors[0]) == 0) {
        return true;
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors, next);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

// Ranks on one GPU spin while they wait for each other's all-reduce packets.
// A side stream can delay graph replay until those ranks stop spinning, so do not use side streams for these ranks.
static void ggml_backend_cuda_comm_mark_shared(ggml_backend_cuda_comm_context * comm, int delta) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    for (size_t i = 0; i < comm->backends.size(); i++) {
        for (size_t j = 0; j < comm->backends.size(); j++) {
            if (j == i || info.devices[comm->dev_ids[i]].physical_device != info.devices[comm->dev_ids[j]].physical_device) {
                continue;
            }
            auto * ctx = static_cast<ggml_backend_cuda_context *>(comm->backends[i]->context);
#ifdef USE_CUDA_GRAPH
            const bool was_shared = ctx->card_shared > 0;
#endif // USE_CUDA_GRAPH
            ctx->card_shared += delta;
#ifdef USE_CUDA_GRAPH
            if (was_shared != (ctx->card_shared > 0)) {
                // graphs captured under the other policy keep its side streams
                if (!ctx->cuda_graphs.empty()) {
                    ggml_cuda_set_device(ctx->device);
                }
                for (const auto & [key, graph] : ctx->cuda_graphs) {
                    ctx->inner_retire_exec(graph.get(), /*detach_graph=*/ true);
                    ctx->cuda_graph_forget(graph.get());
                }
                ctx->cuda_graphs.clear();
            }
#endif // USE_CUDA_GRAPH
            break;
        }
    }
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->world_size == 0) {
        ggml_backend_cuda_comm_mark_shared(comm_ctx, -1);
    }
    delete comm_ctx;
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed; "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->gather_slices = ggml_env_switch("GGML_CUDA_NCCL_GATHER_SLICES");
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        // the GUID is shared with other builds of this source (HIP, MUSA), whose contexts differ
        if (!ggml_backend_is_cuda(backends[i]) ||
                ggml_backend_dev_backend_reg(ggml_backend_get_device(backends[i])) != ggml_backend_cuda_reg()) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }
    ggml_backend_cuda_comm_mark_shared(ret, 1);

    const char * env = ggml_env_str("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "auto") {
#if defined(__linux__)
            if (ggml_env_switch("GGML_CUDA_NCCL_GATHER_SLICES") ||
                    ggml_cuda_devices_have_nvlink(ret->dev_ids.data(), ret->dev_ids.size())) {
                ggml_backend_cuda_comm_init_nccl(ret);
            } else {
                ggml_backend_cuda_comm_init_internal(ret);
            }
#else
            ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
        } else if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal-nccl-gather") {
            ggml_backend_cuda_comm_init_nccl(ret);
#ifdef GGML_USE_NCCL
            if (!ret->comms.empty()) {
                ggml_backend_cuda_comm_init_internal(ret);
            }
#endif // GGML_USE_NCCL
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else {
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

#ifdef GGML_USE_NCCL
// Builds the communicator with ncclCommInitRank, for the case where each rank is its own
// process. Blocks until all world_size ranks have joined.
static void * ggml_backend_cuda_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                               ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data) {
    if (world_size < 1 || rank < 0 || rank >= world_size) {
        GGML_LOG_ERROR("%s: invalid rank %d for world size %d\n", __func__, rank, world_size);
        return nullptr;
    }

    // Every rank sends whether its local checks passed, and rank 0 also sends the NCCL unique id.
    // So all ranks either join together or fail together, and no rank waits in ncclCommInitRank alone.
    struct bootstrap_msg {
        uint8_t      ok;
        ncclUniqueId id;
    };
    bootstrap_msg local;
    memset(&local, 0, sizeof(local));
    local.ok = 1;

    if (!ggml_backend_is_cuda(backend)) {
        GGML_LOG_ERROR("%s: backend is not a CUDA backend\n", __func__);
        local.ok = 0;
    } else {
        // NCCL requires one distinct physical GPU per rank, see ggml_backend_cuda_comm_init_nccl.
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (info.device_count > info.physical_device_count) {
            GGML_LOG_ERROR("%s: CUDA virtual devices are in use, which NCCL does not support\n", __func__);
            local.ok = 0;
        }
    }
    if (local.ok && rank == 0) {
        const ncclResult_t rc = ncclGetUniqueId(&local.id);
        if (rc != ncclSuccess) {
            GGML_LOG_ERROR("%s: ncclGetUniqueId failed (%s)\n", __func__, ncclGetErrorString(rc));
            local.ok = 0;
        }
    }

    std::vector<bootstrap_msg> all(world_size);
    if (!bootstrap_callback(bootstrap_callback_data, &local, all.data(), sizeof(local))) {
        GGML_LOG_ERROR("%s: bootstrap exchange failed on rank %d\n", __func__, rank);
        return nullptr;
    }
    for (int i = 0; i < world_size; i++) {
        if (!all[i].ok) {
            GGML_LOG_ERROR("%s: rank %d failed its setup checks\n", __func__, i);
            return nullptr;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.push_back(backend);
    ret->dev_ids.push_back(cuda_ctx->device);
    ret->world_size = world_size;
    ret->comms.resize(1);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;

    // On DGX Spark, NCCL picks 64 channels by default, which is slower and uses more memory than 8.
    // NCCL_MAX_CTAS still overrides this.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        config.maxCTAs = 8;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const ncclResult_t rc = ncclCommInitRankConfig(&ret->comms[0], world_size, all[0].id, rank, &config);
    if (rc != ncclSuccess) {
        GGML_LOG_ERROR("%s: ncclCommInitRankConfig failed for rank %d/%d (%s)\n",
                       __func__, rank, world_size, ncclGetErrorString(rc));
        ret->comms.clear();
        delete ret;
        return nullptr;
    }

    GGML_LOG_INFO("%s: joined NCCL communicator as rank %d/%d on device %d\n",
                  __func__, rank, world_size, cuda_ctx->device);
    return ret;
}
#endif // GGML_USE_NCCL

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_allreduce_next(void * comm_ctx_v, ggml_tensor ** tensors, const ggml_cgraph * const * next) {
    if (comm_ctx_v == nullptr) { return false; }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->try_allreduce == ggml_backend_cuda_comm_try_allreduce_internal) {
        return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors, next);
    }
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// The exact gather (ggml_backend_comm_allgather_tensor_t): the tensors are taken as 32-bit words, each word nonzero on
// one device at most, so the internal pipeline's OR and NCCL's integer sum both give every word bit for bit (-0.0,
// denormals and NaN payloads included), where an F32 sum would not. Contiguous tensors of one size, a whole number of
// words, 16-byte aligned for the pipeline's vector loads.
static bool ggml_backend_cuda_comm_allgather_takes(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const size_t nbytes = ggml_nbytes(tensors[0]);
    for (size_t i = 0; i < comm_ctx->backends.size(); ++i) {
        if (tensors[i] == nullptr || ggml_nbytes(tensors[i]) != nbytes || !ggml_is_contiguous(tensors[i]) ||
                ((uintptr_t) tensors[i]->data & 0xF) != 0) {
            return false;
        }
    }
    return nbytes % sizeof(uint32_t) == 0;
}

static bool ggml_backend_cuda_comm_allgather_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (!ggml_backend_cuda_comm_allgather_takes(comm_ctx, tensors)) {
        return false;
    }
    const size_t n_words = ggml_nbytes(tensors[0]) / sizeof(uint32_t);
    if (n_words == 0) {
        return true;
    }
#ifdef GGML_USE_NCCL
    if (!comm_ctx->comms.empty()) {
        const size_t count = comm_ctx->gather_slices ? ggml_cuda_ar_equal_gather_count(tensors, comm_ctx->backends.size()) : 0;
        for (size_t i = 0; i < comm_ctx->backends.size(); ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < comm_ctx->backends.size(); ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            if (count) {
                auto * data = static_cast<uint32_t *>(tensors[i]->data);
                NCCL_CHECK(ncclAllGather(data + i*count, data, count, ncclUint32, comm_ctx->comms[i], cuda_ctx->stream()));
            } else {
                NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, n_words, ncclUint32, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupEnd());
        comm_ctx->n_sliced_gathers += count != 0;
        return true;
    }
#endif // GGML_USE_NCCL
    if (comm_ctx->try_allreduce == ggml_backend_cuda_comm_try_allreduce_internal) {
        return ggml_cuda_ar_allgather(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
    }
    return false;
}

// The internal AllReduce's sum, delivered to each rank's own elements only (ggml_cuda_ar_reduce_owned). NCCL and the
// meta backend's own reduction decline, and the caller reduces to every rank.
static bool ggml_backend_cuda_comm_reduce_owned_tensor(
        void * comm_ctx_v, struct ggml_tensor ** tensors, const int64_t * begin, const int64_t * len) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->try_allreduce != ggml_backend_cuda_comm_try_allreduce_internal || comm_ctx->ar_pipeline == nullptr ||
            ggml_nelements(tensors[0]) == 0 || !ggml_backend_cuda_comm_internal_supports(comm_ctx, tensors)) {
        return false;
    }
    return ggml_cuda_ar_reduce_owned(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors, begin, len, 0);
}

static bool ggml_backend_cuda_comm_reduce_owned_rows(void * comm_ctx_v, ggml_tensor ** tensors) {
    auto * comm = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (!comm || comm->backends.size() != 4 || comm->try_allreduce != ggml_backend_cuda_comm_try_allreduce_internal ||
            !comm->ar_pipeline || !ggml_backend_cuda_comm_internal_supports(comm, tensors) ||
            tensors[0]->type != GGML_TYPE_F32 || tensors[0]->ne[0] != 4608 ||
            tensors[0]->ne[2] != 1 || tensors[0]->ne[3] != 1) {
        return false;
    }
    for (size_t rank = 0; rank < comm->backends.size(); ++rank) {
        if (!ggml_are_same_shape(tensors[0], tensors[rank]) || !ggml_is_contiguous(tensors[rank])) { return false; }
    }
    // through host memory or card to card, any number of rows: a step of 23 sessions and its drafted steps alike
    return ggml_cuda_ar_allreduce(comm->ar_pipeline, comm->backends.data(), tensors, nullptr, true);
}

// Whether the AllReduce of these tensors can be captured with the rest of an
// evaluation (ggml_backend_cuda_capture_begin) and replayed: only on the
// internal pipeline's chunked kernel (ggml_cuda_ar_capturable), since NCCL's is
// not captured here and the meta backend's own reduction syncs the host.  Nor
// an empty one, which launches nothing: the graphs evaluated before and after
// it would meet in the capture with nothing between them, where uncaptured
// they always have a launch that waits for all before it (a graph launch, or
// the all-reduce's kernel), which the kernels of an evaluation may rely on
// where PDL lets the next launch start early.
#ifdef USE_CUDA_GRAPH
static bool ggml_backend_cuda_comm_allreduce_capturable(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce == ggml_backend_cuda_comm_try_allreduce_internal &&
        ggml_backend_cuda_comm_internal_supports(comm_ctx, tensors) && ggml_nelements(tensors[0]) > 0 &&
        ggml_cuda_ar_capturable(comm_ctx->ar_pipeline, tensors[0]);
}

// Both native integer gathers and the internal pipeline support capture; not an empty gather (above).
static bool ggml_backend_cuda_comm_allgather_capturable(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (!ggml_backend_cuda_comm_allgather_takes(comm_ctx, tensors) || ggml_nbytes(tensors[0]) == 0) {
        return false;
    }
#ifdef GGML_USE_NCCL
    if (!comm_ctx->comms.empty()) {
        return true;
    }
#endif // GGML_USE_NCCL
    return comm_ctx->try_allreduce == ggml_backend_cuda_comm_try_allreduce_internal;
}
#endif // USE_CUDA_GRAPH

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed
    return 4ull*1024*1024*1024;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / sizeof(float);
    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_cuda_q8_layout_of(src0).base) {
            ggml_cuda_q8_convert(src0, src0_alloc.get(), main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        } else if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4_M(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

// The type cuBLAS runs a MUL_MAT in, the type its operands are cast to first
static ggml_type ggml_cuda_mul_mat_cublas_compute_type(const ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || compute_type == GGML_TYPE_F8_E4M3) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        if (ggml_cuda_info().devices[ctx.device].prefer_fp32_acc) {
            compute_type = GGML_TYPE_BF16;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    // unset and auto keep the type chosen above
    if (const char * env_c = ggml_env_str("GGML_CUDA_CUBLAS_COMPUTE_TYPE"); env_c != nullptr) {
        const std::string forced = env_c;
        if (forced == "f32" || forced == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (forced == "f16" || forced == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (forced == "bf16") {
            compute_type = GGML_TYPE_BF16;
        }
    }
    return compute_type;
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const ggml_type compute_type = ggml_cuda_mul_mat_cublas_compute_type(ctx, src0, src1, dst);
    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
            }
            return;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// A SwiGLU limit (GLM-5.3, DeepSeek-V4): the gate clamped to [-inf, L] and the up projection to [-L, L] before the GLU,
// two CLAMP nodes the mat-vec epilogue takes as one float. 0 when the pair is not exactly that.
static float ggml_cuda_glu_limit(const ggml_tensor * gate_clamp, const ggml_tensor * up_clamp) {
    if (gate_clamp->op != GGML_OP_CLAMP || up_clamp->op != GGML_OP_CLAMP) {
        return 0.0f;
    }
    const float limit = ggml_get_op_params_f32(up_clamp, 1);
    if (!(limit > 0.0f) || !std::isfinite(limit) || ggml_get_op_params_f32(up_clamp, 0) != -limit ||
        ggml_get_op_params_f32(gate_clamp, 0) != -INFINITY || ggml_get_op_params_f32(gate_clamp, 1) != limit) {
        return 0.0f;
    }
    return limit;
}

// the GLU op of a fused gated product and its parameters: the limit in op param 3, or the SITU's softcaps in 2 and 3
static void ggml_cuda_set_glu_fusion(ggml_cuda_mm_fusion_args_host & fusion, const ggml_tensor * glu) {
    fusion.glu_op = ggml_get_glu_op(glu);
    if (fusion.glu_op == GGML_GLU_OP_SITU) {
        fusion.glu_beta = ggml_get_op_params_f32(glu, 2);
        fusion.glu_lb   = ggml_get_op_params_f32(glu, 3);
    } else {
        fusion.glu_limit = ggml_get_op_params_f32(glu, 3);
    }
}

// the SITU has its epilogue in the gated mat-vec kernels alone (mmvq.cu, mmvq-moe.cu)
static bool ggml_cuda_glu_fuses_in_mmvq_only(const ggml_tensor * glu) {
    return ggml_get_glu_op(glu) == GGML_GLU_OP_SITU;
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr,
                                          const ggml_tensor * ffn_up_clamp = nullptr,
                                          const ggml_tensor * ffn_gate_clamp = nullptr) {
    const bool has_clamp = ffn_up_clamp != nullptr || ffn_gate_clamp != nullptr;
    if (has_clamp) {
        // a limit fuses alone: no bias or scale between the mat-vec and its clamp, and only into a SwiGLU
        if (!ffn_up_clamp || !ffn_gate_clamp || ffn_up_bias || ffn_gate_bias || ffn_up_scale || ffn_gate_scale ||
            ffn_up_clamp->src[0] != ffn_up || ffn_gate_clamp->src[0] != ffn_gate ||
            ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_cuda_glu_limit(ffn_gate_clamp, ffn_up_clamp) == 0.0f) {
            return false;
        }
    }
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_clamp ? ffn_up_clamp   : has_bias ? ffn_up_bias   : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_clamp ? ffn_gate_clamp : has_bias ? ffn_gate_bias : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    // the SITU (Inkling 2's experts) fuses into the plain gated mat-vec alone (mmvq.cu, mmvq-moe.cu): no bias, scale or
    // clamp, and none of the other fused kernels (ggml_cuda_glu_fuses_in_mmvq_only)
    const bool situ = ggml_get_glu_op(glu) == GGML_GLU_OP_SITU && !has_bias && !has_scale && !has_clamp;
    if (!situ && std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

// gate: the src0 of the gate product fused into this one (nullptr if none). The kernel reads it like src0, so it must
// pass the same check; a gate with src0's type, shape and strides can still sit at a misaligned address.
static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;
    if (ggml_get_op_params_i32(tensor, 1) == GGML_HINT_MUL_MAT_FORCE_MMF) {
        return false;
    }

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, src1, cc, warp_size, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    if (gate && !ggml_cuda_should_use_mmvf(gate, src1, cc, warp_size, is_mul_mat_id ? src1->ne[2] : src1->ne[1])) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

// with_gate: the fusion carries a gate and GLU (gate/up + GLU), which fuses at one column only (MMVQ_MAX_FUSED_NCOLS).
// No default: every caller states it, as the kernel aborts on a gate at more than one column.
static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor, const bool with_gate,
                                                const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    // A MUL_MAT fuses its bias or residual add up to MMVQ_MAX_FUSED_NCOLS columns, the kernel reading one per column at
    // dst's column stride (ggml_cuda_mmvq_fusion_operand_ok), so an MTP verify of 2-3 rows fuses its residual adds as
    // decode does. GGML_CUDA_MMVQ_FUSION_MULTICOL_LEGACY=1 fuses one column only.
    static const bool multicol_legacy = ggml_env_switch("GGML_CUDA_MMVQ_FUSION_MULTICOL_LEGACY");
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] > (multicol_legacy || with_gate ? 1 : MMVQ_MAX_FUSED_NCOLS)) {
        return false;
    }

    // A MUL_MAT_ID fuses at one token, and past it when its gate's weights are given (a fusion with no scales) and the
    // routed-expert ring takes the fused launch with the tokens' vectors in shared memory: an MTP verify's gate/up and
    // GLU (and the SwiGLU limit's clamps) in one launch where they were two and three. GGML_CUDA_MMVQ_MOE_GATE_1TOK_LEGACY=1
    // fuses at one token only.
    // Upstream v1.0.0 fuses a MUL_MAT_ID past one token on mul_mat_vec_q up to get_mmvq_mmid_max_batch, the ring or not.
    // That is not taken here: the fork's bound reaches 16 tokens for IQ3_XXS from Ada on, where the unfused kernel is the
    // measured one, and under the data split (op param 2) that fused launch read the absent experts' lanes (the fused
    // MUL_MAT_ID_PARTITION cases at 16 tokens came out 0.15 off on an RTX 5080)
    static const bool moe_gate_1tok_legacy = ggml_env_switch("GGML_CUDA_MMVQ_MOE_GATE_1TOK_LEGACY");
    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1 && (gate == nullptr || moe_gate_1tok_legacy ||
            !ggml_cuda_mul_mat_vec_q_moe_gate_fuses(tensor, gate, cc))) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

// Whether the PQ2_0 tensor-core kernel (mmvq-pq2-mma.cu) takes this MUL_MAT fused past what mul_mat_vec_q fuses: a gate
// (glu: the GLU node, SWIGLU, no biases) at 1-8 columns, or a residual add at 1-8 columns (glu nullptr, no scale).
// ggml_cuda_mul_mat_vec_q sends the fused call to that kernel on the same conditions, so it never sees one it cannot run.
static bool ggml_cuda_pq2_mma_fuses(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * gate_src0,
                                    const ggml_tensor * glu) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (mm->op != GGML_OP_MUL_MAT || src0->type != GGML_TYPE_PQ2_0 || src1->type != GGML_TYPE_F32 ||
            mm->type != GGML_TYPE_F32 || (gate_src0 != nullptr && ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU) ||
            ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    return ggml_cuda_mmvq_pq2_mma_usable(ggml_cuda_info().devices[ctx.device].cc, src0->data,
        gate_src0 != nullptr ? gate_src0->data : nullptr, src0->ne[0], src0->ne[1], src0->nb[1] / ggml_type_size(src0->type),
        mm->ne[1]);
}

// PQ2_0 group launches: MUL_MATs that read one src1 (qwen35's qkv and z, or q, k and v) and sit next to each other run as
// one launch of the tensor-core kernel over all their tiles, with src1 quantized once (ggml_cuda_mul_mat_vec_q_pq2_group).
// ggml_backend_cuda_graph_optimize moves them next to each other. GGML_CUDA_PQ2_MMA_GROUP_LEGACY=1 turns both off. So
// does GGML_CUDA_GRAPH_OPT=1, whose concurrent streams give q, k and v a stream each.
static bool ggml_cuda_pq2_mma_group_enabled() {
    static const bool enabled = [] {
        return !ggml_env_switch("GGML_CUDA_PQ2_MMA_GROUP_LEGACY") && !ggml_cuda_fusion_disabled() && !ggml_env_switch("GGML_CUDA_GRAPH_OPT");
    }();
    return enabled;
}

// A MUL_MAT that ggml_cuda_mul_mat sends to ggml_cuda_mul_mat_vec_q and that sends it, unfused, to the tensor-core kernel
static bool ggml_cuda_pq2_mma_group_member(ggml_backend_cuda_context & ctx, const ggml_tensor * mm) {
    // a node the graph does not compute (GGML_TENSOR_FLAG_COMPUTE unset, ggml_build_forward_select) is no member: the node
    // loop skips it, and a group would compute it
    return mm->op == GGML_OP_MUL_MAT && (mm->flags & GGML_TENSOR_FLAG_COMPUTE) && !ggml_is_empty(mm) &&
        ggml_get_op_params_i32(mm, 1) != GGML_HINT_SRC0_IS_HADAMARD &&
        mm->src[1]->nb[0] == sizeof(float) && mm->nb[0] == sizeof(float) &&
        ggml_cuda_should_use_mmvq(GGML_TYPE_PQ2_0, ggml_cuda_info().devices[ctx.device].cc, mm->src[1]->ne[1]) &&
        ggml_cuda_pq2_mma_fuses(ctx, mm, nullptr, nullptr);
}

// Whether a fusion may start at node i: an ADD, MUL or GLU reads it within the next four nodes (a bias or scale after
// it, a gate/up pair's GLU, the LoRA terms added to it), so it stays out of a group
static bool ggml_cuda_pq2_mma_group_fusion_follows(const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    for (int k = i + 1; k < std::min(i + 5, cgraph->n_nodes); ++k) {
        const ggml_tensor * next = cgraph->nodes[k];
        if (next->op != GGML_OP_ADD && next->op != GGML_OP_ADD_ID && next->op != GGML_OP_MUL && next->op != GGML_OP_GLU) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (next->src[s] == node) {
                return true;
            }
        }
    }
    return false;
}

// The group starting at node i, next to each other in the graph: how many MUL_MATs (0 if fewer than two)
static int ggml_cuda_pq2_mma_group_size(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * first = cgraph->nodes[i];
    if (!ggml_cuda_pq2_mma_group_enabled() || !ggml_cuda_pq2_mma_group_member(ctx, first) ||
            ggml_cuda_pq2_mma_group_fusion_follows(cgraph, i)) {
        return 0;
    }
    int n = 1;
    while (n < PQ2_MMA_MAX_GROUP && i + n < cgraph->n_nodes) {
        const ggml_tensor * mm = cgraph->nodes[i + n];
        if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != first->src[1] || mm->src[0]->ne[0] != first->src[0]->ne[0] ||
                !ggml_cuda_pq2_mma_group_member(ctx, mm) || ggml_cuda_pq2_mma_group_fusion_follows(cgraph, i + n)) {
            break;
        }
        ++n;
    }
    return n > 1 ? n : 0;
}

// mul_mat_vec_q group launches: MUL_MATs that read one src1 by weights of one type and row length (Inkling 2's q, rel,
// sink, gate, k and v of an attention input) and sit next to each other run as one launch over all their rows, with src1
// quantized once (ggml_cuda_mul_mat_vec_q_group). ggml_backend_cuda_graph_optimize moves them next to each other.
// GGML_CUDA_MMVQ_GROUP_LEGACY=1 turns both off. So does GGML_CUDA_GRAPH_OPT=1, as for the PQ2_0 groups.
static bool ggml_cuda_mmvq_group_enabled() {
    static const bool enabled = [] {
        return !ggml_env_switch("GGML_CUDA_MMVQ_GROUP_LEGACY") && !ggml_cuda_fusion_disabled() && !ggml_env_switch("GGML_CUDA_GRAPH_OPT");
    }();
    return enabled;
}

// A MUL_MAT that ggml_cuda_mul_mat sends to ggml_cuda_mul_mat_vec_q and that runs it on mul_mat_vec_q itself: a 2D
// weight of a type the group takes, in a buffer no kernel writes and not in the Q8_0 split layout (the TMA kernel's), an
// F32 src1 at mul_mat_vec_q's columns and not few-row MMQ's, a contiguous F32 output, no hint. A node the graph does not
// compute is no member: the node loop skips it, and a group would compute it
static bool ggml_cuda_mmvq_group_member(ggml_backend_cuda_context & ctx, const ggml_tensor * mm) {
    if (mm->op != GGML_OP_MUL_MAT || !(mm->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_is_empty(mm)) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const int           cc   = ggml_cuda_info().devices[ctx.device].cc;
    return ggml_cuda_mul_mat_vec_q_group_type(src0->type) && ggml_get_op_params_i32(mm, 1) == GGML_HINT_NONE &&
        src1->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 && src1->nb[0] == sizeof(float) && ggml_is_contiguous(mm) &&
        src0->nb[0] == ggml_type_size(src0->type) && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 &&
        src1->ne[3] == 1 && src0->buffer != nullptr &&
        ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        ggml_cuda_q8_layout_of(src0).base == nullptr && !ggml_cuda_should_use_mmq_few(src0, src1, nullptr, cc) &&
        ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]);
}

// Whether the fusion pass would fuse node i, a member, with nodes after it, which keeps it out of a group: its bias or
// residual ADD right after it where mul_mat_vec_q fuses that, a rank-1 LoRA's second product right after it, a gate/up
// pair's GLU within four nodes (both its inputs products, it one of them, each straight or through the ADD, CLAMP or MUL
// between them), or a CONCAT within four nodes (KDA's q, k and v as one launch, ggml_cuda_mul_mat_vec_q_concat). Any
// other reader leaves it a member: Inkling 2's attention gate, whose GLU's other input is the attention's output.
static bool ggml_cuda_mmvq_group_fusion_follows(const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const auto          reads = [](const ggml_tensor * t, const ggml_tensor * s) {
        return t != nullptr && std::find(t->src, t->src + GGML_MAX_SRC, s) != t->src + GGML_MAX_SRC;
    };
    // whether a GLU input is the output of a MUL_MAT (mm, or any with nullptr), straight or through an ADD, CLAMP or MUL
    const auto product = [](const ggml_tensor * t, const ggml_tensor * mm) {
        const auto is_mm = [mm](const ggml_tensor * s) {
            return s != nullptr && (mm != nullptr ? s == mm : s->op == GGML_OP_MUL_MAT);
        };
        if (t != nullptr && (t->op == GGML_OP_ADD || t->op == GGML_OP_CLAMP || t->op == GGML_OP_MUL)) {
            return is_mm(t->src[0]) || is_mm(t->src[1]);
        }
        return is_mm(t);
    };
    if (i + 1 < cgraph->n_nodes) {
        const ggml_tensor * next = cgraph->nodes[i + 1];
        if (reads(next, node) && ((next->op == GGML_OP_ADD && ggml_cuda_should_fuse_mul_mat_vec_q(node, /*with_gate =*/ false)) ||
                next->op == GGML_OP_MUL_MAT)) {
            return true;
        }
    }
    for (int k = i + 1; k < std::min(i + 5, cgraph->n_nodes); ++k) {
        const ggml_tensor * next = cgraph->nodes[k];
        if (next->op == GGML_OP_CONCAT && reads(next, node)) {
            return true;
        }
        if (next->op == GGML_OP_GLU && ((product(next->src[0], node) && product(next->src[1], nullptr)) ||
                (product(next->src[1], node) && product(next->src[0], nullptr)))) {
            return true;
        }
    }
    return false;
}

// The group starting at node i, next to each other in the graph: how many MUL_MATs (0 if fewer than two)
static int ggml_cuda_mmvq_group_size(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * first = cgraph->nodes[i];
    if (!ggml_cuda_mmvq_group_enabled() || !ggml_cuda_mmvq_group_member(ctx, first) ||
            ggml_cuda_mmvq_group_fusion_follows(cgraph, i)) {
        return 0;
    }
    int n = 1;
    while (n < MMVQ_GROUP_MAX && i + n < cgraph->n_nodes) {
        const ggml_tensor * mm = cgraph->nodes[i + n];
        if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != first->src[1] || mm->src[0]->type != first->src[0]->type ||
                mm->src[0]->ne[0] != first->src[0]->ne[0] || !ggml_cuda_mmvq_group_member(ctx, mm) ||
                ggml_cuda_mmvq_group_fusion_follows(cgraph, i + n)) {
            break;
        }
        ++n;
    }
    return n > 1 ? n : 0;
}

// GGML_CUDA_PQ2_PREFETCH_US=<us>: how much of the next PQ2_0 launch a launch prefetches into L2, as the time the card's
// DRAM takes to read it, at most a quarter of its L2; 0 turns it off. The kernels between two matmuls are latencies,
// the same microseconds on every card, so one value sizes it on each from its own profile. Default 2: Ternary Bonsai 2
// 27B's decode, graphs on, per-rep medians against the tiles in contiguous runs and no prefetch, 20 reps a cell, the
// order rotated each round: an RTX 5080 +2.4 % at depth 16,384 and +2.7 % at 0; an RTX 5070 Ti +1.6 % and +1.1 %
// (1 us: +1.3 to +1.7 %; 4 us: +0.6 to +2.8 %; the interleaved tiles alone: 0.0 to +0.7 %).
static double ggml_cuda_pq2_prefetch_us() {
    static const double us = [] {
        const char * env = getenv("GGML_CUDA_PQ2_PREFETCH_US");
        return env != nullptr ? std::max(0.0, atof(env)) : 2.0;
    }();
    return us;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t);

// GGML_CUDA_PQ2_PREFETCH_BETWEEN_LEGACY=1: a launch prefetches the next launch's heads alone, not the weights of the
// kernels before it
static bool ggml_cuda_pq2_prefetch_between() {
    static const bool legacy = ggml_env_switch("GGML_CUDA_PQ2_PREFETCH_BETWEEN_LEGACY");
    return !legacy;
}

// For each node the evaluation may dispatch as a PQ2_0 tensor-core launch, what it prefetches (ggml_cuda_pq2_prefetch):
// the weights the nodes after it and before the next launch read, in node order, up to the budget (a node's sources in a
// weights buffer; not a GET_ROWS' table, whose ids pick its rows), then the heads of the next launch; after the graph's
// last launch, the nodes to the graph's end and the first launch's heads (the next evaluation of a decode graph starts
// there). A launch is the members that read one src1 (a group, or a gated pair whose GLU reads both); its heads are its
// first member's weights and, for a gated pair, the other's, which it streams beside them, up to the budget together.
// Empty when nothing is prefetched.
static std::vector<ggml_cuda_pq2_prefetch> ggml_cuda_pq2_prefetch_plan(ggml_backend_cuda_context & ctx,
                                                                       const ggml_cgraph * cgraph) {
    const ggml_cuda_device_info::cuda_device_info & dev = ggml_cuda_info().devices[ctx.device];
    const int64_t budget = std::min((int64_t) (ggml_cuda_pq2_prefetch_us() * dev.dram_gbs * 1e3), (int64_t) dev.l2_bytes / 4);
    if (budget < 16) {
        return {};
    }
    struct launch {
        const ggml_tensor * members[PQ2_MMA_MAX_GROUP];
        int                 at[PQ2_MMA_MAX_GROUP]; // their node indices
        int                 n;
    };
    std::vector<launch> launches;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * mm = cgraph->nodes[i];
        if (!ggml_cuda_pq2_mma_group_member(ctx, mm)) {
            continue;
        }
        launch * l = launches.empty() ? nullptr : &launches.back();
        if (l != nullptr && l->members[0]->src[1] == mm->src[1] && l->n < PQ2_MMA_MAX_GROUP) {
            l->members[l->n] = mm;
            l->at[l->n++]    = i;
            continue;
        }
        launches.push_back({ { mm }, { i }, 1 });
    }
    if (launches.empty()) {
        return {};
    }
    const bool between = ggml_cuda_pq2_prefetch_between();
    std::vector<ggml_cuda_pq2_prefetch> plan(cgraph->n_nodes);
    for (size_t k = 0; k < launches.size(); ++k) {
        ggml_cuda_pq2_prefetch p;
        if (between) {
            const int to   = k + 1 < launches.size() ? launches[k + 1].at[0] : cgraph->n_nodes;
            int64_t   left = budget;
            for (int i = launches[k].at[launches[k].n - 1] + 1; i < to && left > 0; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (ggml_cuda_is_view_or_noop(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }
                // skipped, as no kernel reads them whole: a GET_ROWS table and a MUL_MAT_ID expert stack (rows by their
                // ids), and a Hadamard-hint MUL_MAT's rotation table (the rotation is computed, the table never read)
                const auto unread = [&](int j) {
                    return j == 0 && (node->op == GGML_OP_GET_ROWS || node->op == GGML_OP_MUL_MAT_ID ||
                        (node->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD));
                };
                for (int j = 0; j < GGML_MAX_SRC && left > 0; ++j) {
                    const ggml_tensor * src = node->src[j];
                    if (src == nullptr || src->buffer == nullptr || unread(j) ||
                            ggml_backend_buffer_get_usage(src->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        continue;
                    }
                    bool seen = false;
                    for (int r = 0; r < p.n; ++r) {
                        seen |= (const char *) src->data >= (const char *) p.ptr[r] - 15 &&
                                (const char *) src->data <  (const char *) p.ptr[r] + p.bytes[r];
                    }
                    const int64_t nbytes = std::min((int64_t) ggml_nbytes(src), left);
                    if (!seen && p.add(src->data, nbytes)) {
                        left -= nbytes;
                    }
                }
            }
        }
        const launch &      l     = launches[(k + 1) % launches.size()];
        const ggml_tensor * first = l.members[0];
        const ggml_tensor * gate  = nullptr;
        if (l.n == 2) {
            for (int j = l.at[1] + 1; j < std::min(l.at[1] + 5, cgraph->n_nodes); ++j) {
                const ggml_tensor * glu = cgraph->nodes[j];
                if (glu->op == GGML_OP_GLU && ((glu->src[0] == l.members[0] && glu->src[1] == l.members[1]) ||
                                               (glu->src[0] == l.members[1] && glu->src[1] == l.members[0]))) {
                    gate = l.members[1]->src[0];
                }
            }
        }
        int64_t bytes = std::min(gate != nullptr ? budget / 2 : budget, (int64_t) ggml_nbytes(first->src[0]));
        if (gate != nullptr) {
            bytes = std::min(bytes, (int64_t) ggml_nbytes(gate));
        }
        p.add(first->src[0]->data, bytes);
        if (gate != nullptr) {
            p.add(gate->data, bytes);
        }
        for (int m = 0; m < launches[k].n; ++m) {
            plan[launches[k].at[m]] = p;
        }
    }
    return plan;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t);

// The L2 set-aside each device granted for persisting lines (cudaLimitPersistingL2CacheSize), 0 until a launch first
// asks for it and again once no context persists (ggml_cuda_l2_persist_release), SIZE_MAX if refused: what persists
// there is out of the L2 an issue requests into (ggml_cuda_l2_issue_plan_of).
static std::atomic<size_t> ggml_cuda_l2_set_aside[GGML_CUDA_MAX_DEVICES];
#if defined(GGML_CUDA_USE_L2_WINDOW)
// under it: the set-aside's grant and return, and each device's contexts whose launches were given a window
static std::mutex ggml_cuda_l2_persist_mutex;
static int        ggml_cuda_l2_persisting_contexts[GGML_CUDA_MAX_DEVICES];
#endif // defined(GGML_CUDA_USE_L2_WINDOW)

// KDA's gated_delta_net reads and writes its layer's recurrent state in place every token (the fused gather,
// ggml_cuda_try_gdn_gather_skip), and the weights the token streams between two such layers evict it: each token reads
// it from DRAM again, the 2x RTX PRO 6000 head 34 MB a card (-sm tensor, -cts f16), beside the L2 issuer's requests
// (GGML_CUDA_L2_ISSUE_BUSY_KB's measurements: gated_delta_net 241 against 123 us a token). Its launch persists it in L2
// instead: an access policy window over the whole buffer the states are in, one for every layer, so that the lines chosen
// to persist are the same for every launch, at hitRatio set-aside / window, so that those lines fit the set-aside. The
// set-aside is the smaller of the window and the most the device allows, set when its first launch asks. Measured:
// 34 layers of 1 MB behind 15 MB of streamed weights each, an RTX 5070 Ti with 30 MB set aside, the state kernel
// 1.67 us a layer against 2.39 without; an idle process holding the lines left another process's L2-resident reads at
// full speed. (ncu cannot measure it: its kernel profiling returns the lines to normal, 1 % hits with the window or
// without.) In the model it pays for itself only where the L2 is large beside the states: the 44-layer GLM-5.3 proxy
// on an RTX 5070 Ti alone (77 MB of states, 30 MB set aside of 48), gated_delta_net 289 -> 211 us a token (nsys), but
// tg64 -0.1 %, and -1.0 % over the fused KDA store (6a565c9af): what the set-aside takes from the rest costs as much.
// Off by default; GGML_CUDA_GDN_STATE_PERSIST=1 turns it on (the 2x RTX PRO 6000 head: 34 MB a card of 128), for the
// launches that take the fused gather: one sequence's. None on a GPU split into virtual devices, whose set-aside would
// be shared; where the switch asks for a window and none is given, the first reason is logged, once a device. The
// set-aside is kept while a context given a window lives (ggml_cuda_l2_persist_release). Returns the window, num_bytes
// 0 for none.
#if defined(GGML_CUDA_USE_L2_WINDOW)
static cudaAccessPolicyWindow ggml_cuda_l2_persist_window(ggml_backend_cuda_context & ctx, const ggml_tensor * state, bool inkling = false) {
    static const bool        gdn_enabled     = ggml_env_switch("GGML_CUDA_GDN_STATE_PERSIST");
    static const bool        inkling_enabled = ggml_env_switch("GGML_CUDA_INKLING2_L2_PERSIST");
    static std::atomic<bool> told[GGML_CUDA_MAX_DEVICES];

    cudaAccessPolicyWindow window = {};
    if (!(inkling ? inkling_enabled : gdn_enabled)) {
        return window;
    }
    const char * const fn = __func__; // the lambda's own is operator()
    const auto none = [&](const std::string & why) {
        if (!told[ctx.device].exchange(true)) {
            GGML_LOG_WARN("%s: device %d: %s=1, but no L2 window: %s\n", fn, ctx.device,
                          inkling ? "GGML_CUDA_INKLING2_L2_PERSIST" : "GGML_CUDA_GDN_STATE_PERSIST",
                          why.c_str());
        }
        return window;
    };
    const ggml_cuda_device_info::cuda_device_info & dev = ggml_cuda_info().devices[ctx.device];
    if (!GGML_CUDA_CC_IS_NVIDIA(dev.cc) || dev.cc < GGML_CUDA_CC_AMPERE || dev.l2_persist_bytes == 0 || dev.l2_window_bytes == 0) {
        return none("the device has no persisting L2");
    }
    if (inkling && dev.l2_persist_bytes < (size_t) 32 * 1024 * 1024) {
        return none("persisting L2 budget below 32 MiB");
    }
    if (dev.physical_share_count > 1) {
        return none("the GPU is split into virtual devices, whose set-aside would be shared");
    }
    const ggml_backend_buffer_t buf = state->view_src ? state->view_src->buffer : state->buffer;
    if (buf == nullptr || !ggml_backend_buffer_is_cuda(buf)) {
        return none("the recurrent states are not in a CUDA buffer");
    }
    const ggml_tensor * root = state;
    while (root->view_src) { root = root->view_src; }
    const auto arena = ggml_recurrent_arena_of(root);
    const auto arena_window = ggml_recurrent_arena_window_of(state, dev.l2_window_bytes);
    char * const buf_base = (char *) ggml_backend_buffer_get_base(buf);
    const size_t buf_size = ggml_backend_buffer_get_size(buf);
    char * base = arena.magic ? (char *) arena_window.base : buf_base;
    // Only the current plane persists. Prefix snapshots keep their ordinary
    // cache policy; a rollback reads them correctly and writes current state.
    size_t bytes = arena.magic ? arena_window.bytes : std::min(buf_size, dev.l2_window_bytes);
    size_t active_bytes = arena.magic ? arena_window.active_bytes : bytes;
    if (!arena.magic && buf_size > dev.l2_window_bytes && (const char *) state->data >= buf_base) {
        // Window this layer's recurrent tensor individually when the combined state buffer exceeds l2_window_bytes.
        const uintptr_t p0 = (uintptr_t) state->data & ~(uintptr_t) 255;
        const uintptr_t p1 = std::min<uintptr_t>(
                ((uintptr_t) state->data + ggml_nbytes(state) + 255) & ~(uintptr_t) 255,
                (uintptr_t) buf_base + buf_size);
        if (p1 > p0 && p1 - p0 <= dev.l2_window_bytes) {
            base         = (char *) p0;
            bytes        = p1 - p0;
            active_bytes = buf_size;
        }
    }
    if (bytes == 0 || bytes > dev.l2_window_bytes || (!arena.magic &&
        ((const char *) state->data < base || (const char *) state->data + ggml_nbytes(state) > base + bytes))) {
        return none("a layer's recurrent states lie past the largest window, " + std::to_string(dev.l2_window_bytes / 1024) +
                    " KiB from the base of their " + std::to_string(buf_size / 1024) + " KiB buffer");
    }

    std::atomic<size_t> & set_aside = ggml_cuda_l2_set_aside[ctx.device];
    if (!ctx.l2_persisting) {
        if (set_aside.load(std::memory_order_acquire) == SIZE_MAX) {
            return window; // refused, and told
        }
        // this context's first window: the device's first asks for the set-aside, and it is kept while any lives
        std::lock_guard<std::mutex> lock(ggml_cuda_l2_persist_mutex);
        if (arena.magic && ggml_cuda_l2_persisting_contexts[ctx.device] > 0) {
            return none("another context owns this device's recurrent cache budget");
        }
        if (set_aside.load(std::memory_order_relaxed) == 0) {
            // a relaxed capture allows it, a global one does not: this thread's mode is relaxed for the call
            ggml_cuda_set_device(ctx.device);
            cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
            CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
            size_t            granted = 0;
            const size_t desired = std::min(active_bytes, dev.l2_persist_bytes);
            const cudaError_t set     = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, desired);
            const cudaError_t get     = set == cudaSuccess ? cudaDeviceGetLimit(&granted, cudaLimitPersistingL2CacheSize) : set;
            if (get != cudaSuccess || granted == 0) {
                // refused: never asked again, and no window. The failed call's error is this thread's last, cleared so
                // that no later check takes it for its own; a limit set but not read back returns to 0.
                if (get != cudaSuccess) {
                    (void) cudaGetLastError();
                }
                if (set == cudaSuccess && cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                }
                GGML_LOG_WARN("%s: device %d: GGML_CUDA_GDN_STATE_PERSIST=1, but no L2 set-aside: %s\n", __func__,
                              ctx.device, get != cudaSuccess ? cudaGetErrorString(get) : "0 bytes granted");
                granted = SIZE_MAX;
            } else {
                GGML_LOG_INFO("%s: device %d: L2 %zu KiB, window %zu/%zu KiB, active budget %zu KiB, requested/granted %zu/%zu KiB, max set-aside %zu KiB, physical shares %d, arena %d\n", __func__,
                              ctx.device, dev.l2_bytes / 1024, bytes / 1024, dev.l2_window_bytes / 1024,
                              active_bytes / 1024, desired / 1024, granted / 1024, dev.l2_persist_bytes / 1024,
                              dev.physical_share_count, arena.magic != 0);
            }
            CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
            set_aside.store(granted, std::memory_order_release);
        }
        if (set_aside.load(std::memory_order_relaxed) == SIZE_MAX) {
            return window;
        }
        ++ggml_cuda_l2_persisting_contexts[ctx.device];
        ctx.l2_persisting = true;
    }
    const size_t granted = set_aside.load(std::memory_order_acquire);
    window.base_ptr  = base;
    window.num_bytes = bytes;
    window.hitRatio  = std::min(1.0f, (float) granted / (float) active_bytes);
    window.hitProp   = cudaAccessPropertyPersisting;
    window.missProp  = cudaAccessPropertyStreaming;
    return window;
}

// A context whose launches were given a window (ggml_cuda_l2_persist_window) goes: the last on its device returns the
// lines they made persisting to normal and the set-aside to 0, for what the device runs after it (and its L2 issuer's
// budget, ggml_cuda_l2_issue_plan_of); one before it leaves both to the contexts still persisting.
static void ggml_cuda_l2_persist_release(const int device) {
    std::lock_guard<std::mutex> lock(ggml_cuda_l2_persist_mutex);
    if (--ggml_cuda_l2_persisting_contexts[device] > 0) {
        return;
    }
    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaCtxResetPersistingL2Cache());
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
    ggml_cuda_l2_set_aside[device].store(0, std::memory_order_release);
}

// GGML_CUDA_L2_PERSIST_CHECK=1: after a capture, how many of the graph's kernel nodes hold an access policy window, and
// the first one's: whether the launch attribute (ggml_cuda_l2_persist_window) reached the graph on this driver. A node
// whose attribute cannot be read is counted apart, with the first error.
static void ggml_cuda_l2_persist_check(const ggml_backend_cuda_context & ctx, cudaGraph_t graph) {
    static const bool check = ggml_env_switch("GGML_CUDA_L2_PERSIST_CHECK");
    if (!check) {
        return;
    }
    size_t n = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &n));
    if (!ctx.l2_persisting) {
        GGML_LOG_INFO("%s: %s: 0 of %zu nodes hold an L2 window: no launch was given one\n", __func__, ctx.name.c_str(), n);
        return;
    }
    std::vector<cudaGraphNode_t> nodes(n);
    CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &n));
    int                    armed      = 0;
    int                    unread     = 0;
    cudaError_t            unread_err = cudaSuccess;
    cudaAccessPolicyWindow first      = {};
    for (const cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaKernelNodeAttrValue v   = {};
        const cudaError_t       err = cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributeAccessPolicyWindow, &v);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            if (unread++ == 0) {
                unread_err = err;
            }
        } else if (v.accessPolicyWindow.num_bytes > 0 && armed++ == 0) {
            first = v.accessPolicyWindow;
        }
    }
    GGML_LOG_INFO("%s: %s: %d of %zu nodes hold an L2 window, %d unread (%s); the first: base %p, %zu KiB, hitRatio %.3f\n",
                  __func__, ctx.name.c_str(), armed, n, unread, unread == 0 ? "-" : cudaGetErrorString(unread_err),
                  first.base_ptr, first.num_bytes / 1024, first.hitRatio);
}
#endif // defined(GGML_CUDA_USE_L2_WINDOW)

// A decode graph's weight-heavy launches, and what a kernel beside the graph requests into L2 after each (ggml_cuda_l2_issue).
// A launch is the mat-vecs in a row that read one src1 with the same op (a gated pair, KDA's q, k and v), at mul_mat_vec's
// columns, reading weights; it is heavy when it is a MUL_MAT reading the minimum. Once a heavy launch has been enqueued, the
// issuer requests, at a pace DRAM serves, the weights the nodes after it read in their order, through the next heavy
// launch's, up to the budget; a MUL_MAT_ID's expert stack, a GET_ROWS' table and a Hadamard hint's table are read by ids
// the plan does not know, or not at all, and are left out (the scan runs on past a MoE launch to the shared expert after
// it). The small kernels between two matmuls leave DRAM idle (a
// GLM-5.3 token on two RTX PRO 6000s: 8,848 us against 4,297 at the DRAM peak), and a Q8_0 mat-vec whose weights are in L2
// streams them 3x as fast (an RTX 5070 Ti: 2,476 against 823 GB/s).
// - GGML_CUDA_L2_ISSUE_LEGACY=1: no issuer;
// - GGML_CUDA_L2_ISSUE_MIN_KB (default 8192): the weights a MUL_MAT launch reads to be heavy (at 2,048 KDA's 2 MB gate
//   projections cut its chain in three and attn_output, after them, gained nothing);
// - GGML_CUDA_L2_ISSUE_NODE_US (default 0.75): the latency a node of the chain beside the issuer stands for; the issuer
//   requests what DRAM serves in the chain's nodes' time and no more (the 44-layer proxy on an RTX 5070 Ti, tg32 against
//   no issuer: 0.5 +1.8 %, 0.75 +2.7 %, 1 +2.7 %, 1.25 -1.3 %, 2 0.0 %);
// - GGML_CUDA_L2_ISSUE_BUSY_KB (default 0, off): a node that moves this much besides weights (its other srcs and its
//   dst: a recurrence over its state, attention over its cache) keeps DRAM busy, and the chain beside an issuer ends
//   before it, as before routed experts: requested beside it, the issuer halves its bandwidth for bytes it would have to
//   read anyway (the 44-layer proxy under -sm tensor, chain to the next heavy launch: KDA's gated_delta_net 241 against
//   123 us a token on the 5070 Ti, the hyper-connection kernels +13-18 %); 1024 is the value under test;
// - GGML_CUDA_L2_ISSUE_AR_US (default 4): the latency the all-reduce between this graph and the next stands for, when
//   the meta backend says which graph comes next (ggml_backend_graph_next): the issue after the graph's last heavy launch
//   then runs on across the all-reduce, through the next graph's first heavy launch, and joins the evaluation's stream
//   only at the capture's end (or never, uncaptured), not before the all-reduce;
// - GGML_CUDA_L2_ISSUE_L2_FRAC (default 0.5): the most an issuer requests, a share of the card's L2 outside a persisting
//   set-aside (a stream prefetched alone stays whole in L2 up to ~58 % of it, an RTX 5080);
// - GGML_CUDA_L2_ISSUE_RATE_FRAC (default 0.9): its pace, a share of the card's DRAM peak (a 5070 Ti's L2 took a 17.8 MB
//   matrix whole at 400-1,000 GB/s of its 896).
struct ggml_cuda_l2_issue_plan {
    struct issue {
        int                 last;    // the heavy launch's last node: the issuer starts once the nodes up to it are enqueued
        bool                crosses; // it runs on into the next graph
        ggml_cuda_l2_ranges ranges;
    };
    std::vector<int>   at;     // per node: the issue of the heavy launch it is in, or -1
    std::vector<issue> issues;
    double             rate_gbs = 0.0;
};

// next: the graph computed after cgraph, an all-reduce between them, or null (ggml_backend_graph_next)
static ggml_cuda_l2_issue_plan ggml_cuda_l2_issue_plan_of(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph,
                                                          const ggml_cgraph * next) {
    static const bool legacy = ggml_env_switch("GGML_CUDA_L2_ISSUE_LEGACY");
    static const double min_kb    = ggml_env_float("GGML_CUDA_L2_ISSUE_MIN_KB");
    static const double l2_frac   = ggml_env_float("GGML_CUDA_L2_ISSUE_L2_FRAC");
    static const double rate_frac = ggml_env_float("GGML_CUDA_L2_ISSUE_RATE_FRAC");
    static const double node_us   = ggml_env_float("GGML_CUDA_L2_ISSUE_NODE_US");
    static const double ar_us     = ggml_env_float("GGML_CUDA_L2_ISSUE_AR_US");
    static const double busy_kb   = ggml_env_float("GGML_CUDA_L2_ISSUE_BUSY_KB");

    ggml_cuda_l2_issue_plan plan;
    const ggml_cuda_device_info::cuda_device_info & dev = ggml_cuda_info().devices[ctx.device];
    if (legacy || ctx.card_shared || !GGML_CUDA_CC_IS_NVIDIA(dev.cc) || dev.cc < GGML_CUDA_CC_HOPPER || dev.dram_gbs <= 0.0 ||
            dev.l2_bytes == 0) {
        return plan;
    }
    // of the L2 outside the lines the recurrent states persist in (ggml_cuda_l2_persist_window)
    const size_t  set_aside = ggml_cuda_l2_set_aside[ctx.device].load(std::memory_order_acquire);
    const int64_t budget    = (int64_t) (l2_frac * (dev.l2_bytes - (set_aside == SIZE_MAX ? 0 : std::min(set_aside, dev.l2_bytes))));
    plan.rate_gbs           = rate_frac * dev.dram_gbs;

    const auto weights = [](const ggml_tensor * t) {
        return t != nullptr && t->buffer != nullptr &&
            ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    };
    const auto runs = [](const ggml_tensor * node) {
        return (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && !ggml_cuda_is_view_or_noop(node);
    };
    const auto matvec = [&](const ggml_tensor * node) {
        if ((node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) || node->src[1] == nullptr ||
                !weights(node->src[0])) {
            return false;
        }
        return (node->op == GGML_OP_MUL_MAT ? node->src[1]->ne[1] : node->src[1]->ne[2]) <= MMVQ_MMID_CEILING;
    };

    struct launch {
        int     first;
        int     last;
        int64_t bytes;
    };
    const auto heavy_of = [&](const ggml_cgraph * g) {
        std::vector<launch> heavy;
        launch cur    = { -1, -1, 0 };
        int    since  = 0; // nodes that run since cur's last member
        const auto end = [&]() {
            if (cur.first >= 0 && g->nodes[cur.first]->op == GGML_OP_MUL_MAT && cur.bytes >= (int64_t) (min_kb * 1024)) {
                heavy.push_back(cur);
            }
            cur = { -1, -1, 0 };
        };
        for (int i = 0; i < g->n_nodes; ++i) {
            const ggml_tensor * node = g->nodes[i];
            if (!runs(node)) {
                continue;
            }
            if (!matvec(node)) {
                // a gated pair's GLU follows both, KDA's q, k and v take a CONCAT between k and v
                if (cur.first >= 0 && ++since > 1) {
                    end();
                }
                continue;
            }
            const ggml_tensor * head = cur.first >= 0 ? g->nodes[cur.first] : nullptr;
            if (head != nullptr && (head->op != node->op || head->src[1] != node->src[1])) {
                end();
            }
            if (cur.first < 0) {
                cur.first = i;
            }
            cur.last   = i;
            cur.bytes += ggml_nbytes(node->src[0]);
            since      = 0;
        }
        end();
        return heavy;
    };
    // routed experts, or a node moving busy_kb besides the weights it reads (which an issue requests itself)
    const auto keeps_dram_busy = [&](const ggml_tensor * node) {
        if (node->op == GGML_OP_MUL_MAT_ID) {
            return true;
        }
        if (busy_kb <= 0.0) {
            return false;
        }
        int64_t moved = ggml_nbytes(node);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (node->src[j] != nullptr && !weights(node->src[j])) {
                moved += ggml_nbytes(node->src[j]);
            }
        }
        return moved >= (int64_t) (busy_kb * 1024);
    };
    // the nodes of g in [from, to) that run before one that keeps DRAM busy; busy: one was met
    const auto chain_of = [&](const ggml_cgraph * g, const int from, const int to, bool & busy) {
        int n = 0;
        for (int i = from; i < to && !busy; ++i) {
            if (runs(g->nodes[i])) {
                busy = keeps_dram_busy(g->nodes[i]);
                n   += !busy;
            }
        }
        return n;
    };
    // the weights nodes [from, to] of g read, in their order, into r while left lasts
    const auto scan = [&](ggml_cuda_l2_ranges & r, const ggml_cgraph * g, const int from, const int to, int64_t & left) {
        for (int i = from; i <= to && left > 0; ++i) {
            const ggml_tensor * node = g->nodes[i];
            if (!runs(node)) {
                continue;
            }
            for (int j = 0; j < GGML_MAX_SRC && left > 0; ++j) {
                const ggml_tensor * src = node->src[j];
                if (!weights(src) || r.covers(src->data) ||
                        (j == 0 && (node->op == GGML_OP_GET_ROWS || node->op == GGML_OP_MUL_MAT_ID ||
                            (node->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD)))) {
                    continue;
                }
                const int64_t nbytes = std::min((int64_t) ggml_nbytes(src), left);
                if (!r.add(src->data, nbytes)) {
                    left = 0;
                    break;
                }
                left -= nbytes;
            }
        }
    };

    const std::vector<launch> heavy      = heavy_of(cgraph);
    const std::vector<launch> heavy_next = next != nullptr ? heavy_of(next) : std::vector<launch>{};
    plan.at.assign(cgraph->n_nodes, -1);
    for (size_t k = 0; k < heavy.size(); ++k) {
        ggml_cuda_l2_issue_plan::issue is;
        is.last    = heavy[k].last;
        is.crosses = k + 1 == heavy.size();
        if (is.crosses && next == nullptr) {
            break;
        }
        // the chain it runs beside: the nodes up to the next launch that keeps DRAM busy (the next heavy one, routed
        // experts, or a node moving busy_kb), each node_us of latency, and the all-reduce if it crosses one; requested
        // past its end the issuer takes DRAM from that launch (the 44-layer proxy on an RTX 5070 Ti, L2/2 an issue: the
        // routed experts 5,970 against 5,280 us a token, qkv 4,506 against 4,252). A node is not a launch where the
        // evaluation fuses (a hyper-connection front's, a top-k's), so the chain may be shorter: a routed-expert ring
        // stops the issue as it starts (ggml_cuda_l2_issue_fork)
        bool   busy     = false;
        double chain_us = 0.0;
        if (!is.crosses) {
            chain_us = chain_of(cgraph, heavy[k].last + 1, heavy[k + 1].first, busy) * node_us;
        } else {
            chain_us = chain_of(cgraph, heavy[k].last + 1, cgraph->n_nodes, busy) * node_us;
            if (!busy) {
                const int to = heavy_next.empty() ? next->n_nodes : heavy_next[0].first;
                chain_us += ar_us + chain_of(next, 0, to, busy) * node_us;
            }
        }
        int64_t left = std::min(budget, (int64_t) (chain_us * plan.rate_gbs * 1e3));
        if (left < (1 << 20)) {
            continue; // a graph node beside the graph for less than a MB costs more than it brings
        }
        if (!is.crosses) {
            scan(is.ranges, cgraph, heavy[k].last + 1, heavy[k + 1].last, left);
        } else {
            scan(is.ranges, cgraph, heavy[k].last + 1, cgraph->n_nodes - 1, left);
            scan(is.ranges, next, 0, heavy_next.empty() ? next->n_nodes - 1 : heavy_next[0].last, left);
        }
        if (is.ranges.total == 0) {
            continue;
        }
        for (int i = heavy[k].first; i <= heavy[k].last; ++i) {
            plan.at[i] = (int) plan.issues.size();
        }
        plan.issues.push_back(is);
    }
    static std::atomic<int> logged{0};
    if (!plan.issues.empty() && logged.fetch_add(1) < 2) {
        int64_t total = 0;
        for (const auto & is : plan.issues) {
            total += is.ranges.total;
        }
        GGML_LOG_INFO("%s: device %d: %zu L2 issues a graph of %d nodes%s, %.1f MB, at %.0f GB/s\n", __func__, ctx.device,
                      plan.issues.size(), cgraph->n_nodes, plan.issues.back().crosses ? ", the last into the next" : "",
                      total / 1e6, plan.rate_gbs);
    }
    return plan;
}

// Device-side arrival counter kernels for ordering-only stream handoffs (no host wait, no CUDA event).
static __global__ void ggml_cuda_arrival_signal_kernel(uint32_t * ctr) {
    if (threadIdx.x == 0) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(ctr) : "memory");
#else
        __threadfence();
        atomicAdd(ctr, 1u);
#endif
    }
}

static __global__ void ggml_cuda_arrival_wait_kernel(const uint32_t * ctr, const uint32_t target) {
    if (threadIdx.x != 0) {
        return;
    }
    for (;;) {
        uint32_t val;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(ctr) : "memory");
#else
        val = *(const volatile uint32_t *) ctr;
        __threadfence();
#endif
        if ((int32_t) (val - target) >= 0) {
            return;
        }
#ifdef GGML_USE_HIP
        __builtin_amdgcn_s_sleep(4);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
        __nanosleep(64);
#endif
    }
}

static uint32_t ggml_cuda_arrival_signal(ggml_backend_cuda_context & ctx,
                                         ggml_cuda_arrival_counters::slot_id slot, cudaStream_t stream) {
    const uint32_t next = ++ctx.arrival_counters.seq[slot];
    ggml_cuda_arrival_signal_kernel<<<1, 32, 0, stream>>>(ctx.arrival_counters.slot(slot));
    CUDA_CHECK(cudaGetLastError());
    return next;
}

static void ggml_cuda_arrival_wait(ggml_backend_cuda_context & ctx,
                                   ggml_cuda_arrival_counters::slot_id slot, const uint32_t target,
                                   cudaStream_t stream) {
    ggml_cuda_arrival_wait_kernel<<<1, 32, 0, stream>>>(ctx.arrival_counters.slot(slot), target);
    CUDA_CHECK(cudaGetLastError());
}

// Starts the issuer for r on its own stream, after all that the evaluation's stream has been given so far. It stops at the
// first launch that bumps the context's stop word (ggml_cuda_l2_issue_stop: a routed-expert ring, whose reads would share
// DRAM with it: GLM-5.3's proxy at 3 tokens on an RTX 5070 Ti, the issue after the attention output ran ~25 us into the
// gate/up, 125.0 us against 108.5 with no issuer, where the shared expert it brought into L2 gained back 9.2).
// GGML_CUDA_L2_ISSUE_STOP_LEGACY=1: it runs its length.
static void ggml_cuda_l2_side_fork(ggml_backend_cuda_context & ctx, const bool capturing, cudaStream_t & side) {
    side = ctx.stream(ctx.device, GGML_CUDA_L2_ISSUE_STREAM);
    const bool use_counter = !capturing && !ggml_env_switch("GGML_CUDA_COUNTER_SYNC_LEGACY") &&
                             ctx.arrival_counters.ptr != nullptr;
    if (use_counter) {
        const uint32_t target = ggml_cuda_arrival_signal(ctx, ggml_cuda_arrival_counters::SLOT_L2_FORK, ctx.stream());
        ggml_cuda_arrival_wait(ctx, ggml_cuda_arrival_counters::SLOT_L2_FORK, target, side);
        ctx.l2_issue_counter = true;
    } else {
        if (ctx.l2_issue_fork == nullptr) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ctx.l2_issue_fork, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ctx.l2_issue_join, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(ctx.l2_issue_fork, ctx.stream()));
        CUDA_CHECK(cudaStreamWaitEvent(side, ctx.l2_issue_fork, 0));
        ctx.l2_issue_counter = false;
    }
    ctx.l2_issue_open = true;
}

static void ggml_cuda_l2_issue_fork(ggml_backend_cuda_context & ctx, const ggml_cuda_l2_ranges & r,
                                    const double rate_gbs, const bool capturing) {
    static const bool stop_legacy = ggml_env_switch("GGML_CUDA_L2_ISSUE_STOP_LEGACY");
    cudaStream_t side = nullptr;
    ggml_cuda_l2_side_fork(ctx, capturing, side);
    ggml_cuda_l2_issue(r, rate_gbs, ggml_cuda_info().devices[ctx.device].nsm, stop_legacy ? nullptr : ctx.l2_issue_stop.ptr,
                       side);
}

// The evaluation's stream waits for the issuers started on it (a capture ends only with every fork joined)
static void ggml_cuda_l2_issue_join(ggml_backend_cuda_context & ctx) {
    if (!ctx.l2_issue_open) {
        return;
    }
    cudaStream_t side = ctx.stream(ctx.device, GGML_CUDA_L2_ISSUE_STREAM);
    if (ctx.l2_issue_counter && ctx.arrival_counters.ptr != nullptr) {
        const uint32_t target = ggml_cuda_arrival_signal(ctx, ggml_cuda_arrival_counters::SLOT_L2_JOIN, side);
        ggml_cuda_arrival_wait(ctx, ggml_cuda_arrival_counters::SLOT_L2_JOIN, target, ctx.stream());
    } else {
        CUDA_CHECK(cudaEventRecord(ctx.l2_issue_join, side));
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), ctx.l2_issue_join, 0));
    }
    ctx.l2_issue_open    = false;
    ctx.l2_issue_counter = false;
    ctx.l2_issue_stop.reset_snaps();
}

// Plan of early routed-expert L2 tensor prefetches (inkling-optimize-l2-warm): once a layer's router ids complete,
// warm the routed expert weight tiles into L2 through cp.async.bulk.prefetch.tensor up to the MiB dose cap, stopped
// by ctx.l2_issue_stop when the consumer starts reading weights.
struct ggml_cuda_l2_expert_warm_plan {
    struct entry {
        int                 trigger_after; // fire once node index > trigger_after (-1: at graph start)
        int                 consumer_idx;  // skip warm if node index already passed this MUL_MAT_ID
        const ggml_tensor * weight;
        const ggml_tensor * ids;
        int32_t             first;
        int32_t             count;
        bool                paired_halves;
    };
    std::vector<entry> entries;
    double             dose_mib = 0.0;
    double             rate_gbs = 0.0;
};

static ggml_cuda_l2_expert_warm_plan ggml_cuda_l2_expert_warm_plan_of(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    ggml_cuda_l2_expert_warm_plan plan;
    if (!ggml_env_switch("GGML_CUDA_L2_EXPERT_WARM") || ctx.card_shared) {
        return plan;
    }
    const double dose_mib = ggml_env_float("GGML_CUDA_L2_EXPERT_WARM_MIB");
    if (dose_mib <= 0.0) {
        return plan;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (!GGML_CUDA_CC_IS_NVIDIA(dev.cc) || dev.cc < GGML_CUDA_CC_HOPPER ||
            dev.dram_gbs <= 0.0 || dev.l2_bytes == 0) {
        return plan;
    }
    const size_t set_aside = ggml_cuda_l2_set_aside[ctx.device].load(std::memory_order_acquire);
    const size_t avail_l2  = dev.l2_bytes - (set_aside == SIZE_MAX ? 0 : std::min(set_aside, dev.l2_bytes));
    const double l2_frac   = ggml_env_float("GGML_CUDA_L2_ISSUE_L2_FRAC");
    const double rate_frac = ggml_env_float("GGML_CUDA_L2_ISSUE_RATE_FRAC");
    const double cap_mib   = (l2_frac * (double) avail_l2) / (1024.0 * 1024.0);
    plan.dose_mib          = std::min(dose_mib, cap_mib);
    plan.rate_gbs          = rate_frac * dev.dram_gbs;
    if (plan.dose_mib <= 0.0 || plan.rate_gbs <= 0.0) {
        return plan;
    }

    // Map each compute tensor to its node index so we can find when router ids are ready.
    std::unordered_map<const ggml_tensor *, int> node_idx;
    node_idx.reserve(cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        node_idx[cgraph->nodes[i]] = i;
    }
    auto producer_of = [&](const ggml_tensor * t) {
        while (t != nullptr && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
                t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) && t->view_src != nullptr) {
            t = t->view_src;
        }
        auto it = node_idx.find(t);
        return it != node_idx.end() ? it->second : -1;
    };

    const bool moe_fuse = ggml_env_switch("GGML_CUDA_MOE_FUSE");
    std::unordered_set<const ggml_tensor *> seen_mm_ids;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_MOE_EXPERT_BANKS && (node->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                node->src[0] != nullptr && node->src[5] != nullptr) {
            const ggml_tensor * w           = node->src[0];
            const ggml_tensor * ids         = node->src[5];
            const int32_t       base_first  = ggml_get_op_params_i32(node, 4);
            const int32_t       base_stride = std::max<int32_t>(1, ggml_get_op_params_i32(node, 5));
            if (base_first >= 0 && base_stride == 1 &&
                    ids->type == GGML_TYPE_I32 && ids->ne[1] >= 1 && ids->ne[1] <= MMVQ_MMID_CEILING && w->ne[2] >= 2 &&
                    seen_mm_ids.insert(ids).second) {
                plan.entries.push_back({ producer_of(ids), i, w, ids, base_first, (int32_t) w->ne[2], true });
            }
            continue;
        }
        if (node->op != GGML_OP_MUL_MAT_ID || !(node->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                node->src[0] == nullptr || node->src[2] == nullptr) {
            continue;
        }
        const ggml_tensor * w   = node->src[0];
        const ggml_tensor * ids = node->src[2];
        const int32_t first  = ggml_get_op_params_i32(node, 2) > 0 ? ggml_get_op_params_i32(node, 1) : 0;
        const int32_t stride = ggml_mul_mat_id_expert_stride(node);
        if (first < 0 || stride != 1 ||
                ids->type != GGML_TYPE_I32 || ids->ne[1] < 1 || ids->ne[1] > MMVQ_MMID_CEILING || w->ne[2] < 2) {
            continue;
        }
        if (!seen_mm_ids.insert(ids).second) {
            // Subsequent MUL_MAT_ID sharing ids (down) warms via in-kernel pre-wait PDL instead of
            // forking a side-stream wait that would occupy an SM while gate/up runs.
            continue;
        }
        const int trigger = producer_of(ids);

        const bool paired_halves = moe_fuse && (i + 3 < cgraph->n_nodes) &&
            cgraph->nodes[i + 1]->op == GGML_OP_VIEW && cgraph->nodes[i + 1]->view_src == node &&
            cgraph->nodes[i + 2]->op == GGML_OP_VIEW && cgraph->nodes[i + 2]->view_src == node &&
            cgraph->nodes[i + 3]->op == GGML_OP_GLU  && ggml_get_glu_op(cgraph->nodes[i + 3]) == GGML_GLU_OP_SITU;
        const int32_t count = (int32_t) w->ne[2];
        plan.entries.push_back({ trigger, i, w, ids, first, count, paired_halves });
    }
    std::stable_sort(plan.entries.begin(), plan.entries.end(),
        [](const auto & a, const auto & b) { return a.trigger_after < b.trigger_after; });
    return plan;
}

static bool ggml_cuda_l2_expert_warm_fork(ggml_backend_cuda_context & ctx,
                                          const ggml_cuda_l2_expert_warm_plan::entry & e,
                                          const double dose_mib, const double rate_gbs, const bool capturing) {
    static const bool stop_legacy = ggml_env_switch("GGML_CUDA_L2_ISSUE_STOP_LEGACY");
    ggml_cuda_l2_expert_warm_args args;
    args.device        = ctx.device;
    args.weight        = e.weight;
    args.ids           = e.ids;
    args.first         = e.first;
    args.count         = e.count;
    args.paired_halves = e.paired_halves;
    args.dose_mib      = dose_mib;
    args.rate_gbs      = rate_gbs;
    args.stop          = stop_legacy ? nullptr : ctx.l2_issue_stop.ptr;
    if (!ggml_cuda_l2_warm_experts_supported(args)) {
        return false;
    }
    if (args.stop != nullptr) {
        unsigned int * snap = ctx.l2_issue_stop.next_snap();
        if (snap == nullptr) {
            return false;
        }
        ggml_cuda_l2_stop_snapshot(args.stop, snap, ctx.stream());
        args.stop_snap = snap;
    }
    cudaStream_t side = nullptr;
    ggml_cuda_l2_side_fork(ctx, capturing, side);
    return ggml_cuda_l2_warm_experts(args, side);
}

static const ggml_tensor * ggml_cuda_view_root(const ggml_tensor * t) {
    while (t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

// Moves the group members that read one src1 next to the first of them, in graph order, so the fusion pass launches them
// as one. A member moves only past nodes that none of its operands comes from and that write nothing over src1's bytes
// (an in-place op or a view of src1's storage), so it reads the same src1 at its new place; the nodes it moves past keep
// their order. It runs before ggml-alloc places the tensors, so their lifetimes follow the new order.
// The groups are the PQ2_0 tensor-core kernel's (ggml_cuda_pq2_mma_group_size) and mul_mat_vec_q's
// (ggml_cuda_mmvq_group_size), whose weight types are disjoint; a member joins only a group of its own kind and type.
enum ggml_cuda_mm_group_kind { GGML_CUDA_MM_GROUP_NONE, GGML_CUDA_MM_GROUP_PQ2, GGML_CUDA_MM_GROUP_MMVQ };

// the group node i may lead or join where it is in the graph
static ggml_cuda_mm_group_kind ggml_cuda_mm_group_kind_of(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * mm = cgraph->nodes[i];
    if (ggml_cuda_pq2_mma_group_enabled() && ggml_cuda_pq2_mma_group_member(ctx, mm)) {
        return ggml_cuda_pq2_mma_group_fusion_follows(cgraph, i) ? GGML_CUDA_MM_GROUP_NONE : GGML_CUDA_MM_GROUP_PQ2;
    }
    if (ggml_cuda_mmvq_group_enabled() && ggml_cuda_mmvq_group_member(ctx, mm)) {
        return ggml_cuda_mmvq_group_fusion_follows(cgraph, i) ? GGML_CUDA_MM_GROUP_NONE : GGML_CUDA_MM_GROUP_MMVQ;
    }
    return GGML_CUDA_MM_GROUP_NONE;
}

static void ggml_cuda_mm_group_reorder(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph) {
    if (!ggml_cuda_pq2_mma_group_enabled() && !ggml_cuda_mmvq_group_enabled()) {
        return;
    }
    std::unordered_map<const ggml_tensor *, int> readers;
    for (int k = 0; k < cgraph->n_nodes; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (node->src[s] != nullptr && std::find(node->src, node->src + s, node->src[s]) == node->src + s) {
                readers[node->src[s]]++;
            }
        }
    }
    const auto is_view_op = [](const ggml_tensor * t) {
        return t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
            t->op == GGML_OP_TRANSPOSE;
    };
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor *           first = cgraph->nodes[i];
        const ggml_cuda_mm_group_kind kind  = ggml_cuda_mm_group_kind_of(ctx, cgraph, i);
        if (kind == GGML_CUDA_MM_GROUP_NONE) {
            continue;
        }
        const int           max_group = kind == GGML_CUDA_MM_GROUP_PQ2 ? PQ2_MMA_MAX_GROUP : MMVQ_GROUP_MAX;
        const ggml_tensor * src1      = first->src[1];
        const ggml_tensor * root      = ggml_cuda_view_root(src1);
        int                 left      = readers[src1] - 1; // src1's readers after this one
        int                 end       = i + 1;             // where the next member moves to
        for (int j = i + 1; j < cgraph->n_nodes && left > 0 && end - i < max_group; ++j) {
            ggml_tensor * node = cgraph->nodes[j];
            if (!is_view_op(node) && ggml_cuda_view_root(node) == root) {
                break; // writes over src1's bytes: a reader past it reads what it wrote
            }
            if (std::find(node->src, node->src + GGML_MAX_SRC, src1) == node->src + GGML_MAX_SRC) {
                continue;
            }
            --left;
            if (node->op != GGML_OP_MUL_MAT || node->src[1] != src1 || node->src[0]->type != first->src[0]->type ||
                    node->src[0]->ne[0] != first->src[0]->ne[0] || ggml_cuda_mm_group_kind_of(ctx, cgraph, j) != kind) {
                continue;
            }
            bool operands_before = true;
            for (int k = end; k < j && operands_before; ++k) {
                operands_before = std::find(node->src, node->src + GGML_MAX_SRC, cgraph->nodes[k]) == node->src + GGML_MAX_SRC;
            }
            if (!operands_before) {
                continue;
            }
            std::rotate(cgraph->nodes + end, cgraph->nodes + j, cgraph->nodes + j + 1);
            ++end;
        }
        i = end - 1;
    }
}

bool ggml_cuda_mul_mat_q1_hopper(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// A float src0 that mmf cannot tile (it needs whole blocks of MMF_ROWS_PER_BLOCK rows) falls through to cuBLAS at every
// batch > 1, and for a small dst cuBLAS picks an f32->bf16 copy plus a 4-block sm80 WMMA GEMM that costs ~26 us however
// little it computes: qwen35's 48 x 5120 bf16 ssm_alpha/ssm_beta at a 3-row MTP verify. Measured on a 5070 Ti (bf16,
// K = 5120, rows not a multiple of 32): that kernel is chosen at rows x cols 48x2..8, 80x2..4 and 176x2, where the vector
// kernel takes 2.6-6.5 us; elsewhere cuBLAS runs 6-9 us and the vector kernel only keeps up while rows x cols is small
// (80x6: 6.3 vs 6.1 us, 80x8: 8.0 vs 6.2). So the vector kernel takes rows x cols <= 512, cuBLAS the rest.
// GGML_CUDA_MMVF_UNTILED_LEGACY=1 restores cuBLAS here too. The kernel must be able to read both operands
// (ggml_cuda_mmvf_supports: types, strides and data addresses).
static bool ggml_cuda_should_use_mmvf_untiled(const ggml_tensor * src0, const ggml_tensor * src1, int64_t ne11) {
    static const bool legacy = ggml_env_switch("GGML_CUDA_MMVF_UNTILED_LEGACY");
    return !legacy && ne11 <= MMVF_MAX_BATCH_SIZE && src0->ne[1]*ne11 <= 512
        && ggml_cuda_mmvf_supports(src0, src1);
}

// On NVIDIA from Ampere on, ggml_cuda_should_use_mmvf leaves f16 and bf16 weights past one column (f32 past 3) to
// mul_mat_f, which launches a block for each MMF_ROWS_PER_BLOCK rows of each dst channel and reads a row's whole K in
// it: a wide projection to few rows runs on a few SMs. glm5next's ssm_f_a and ssm_g_a (4096 -> 128 bf16) took 8.6 us
// each on 4 blocks at an MTP verify's 3 columns and ssm_beta (4096 -> 64) 6.4 us on 2, RTX 5070 Ti, where at one column
// mul_mat_vec_f, a block a row, ran f_a and g_a as one launch in 5.6 us. mul_mat_f's time there follows K, the vector
// kernel's rows x cols: over f16/bf16 weights of 64-2048 rows, K 1024-8192 and 2-8 columns (test-backend-ops perf, RTX
// 5070 Ti) the vector kernel took 0.21-0.68 of mul_mat_f's time at rows x cols <= 1024, 0.76-1.13 at 2048 and 1.1-4.4
// past it. So there, at 2 to MMVF_MAX_BATCH_SIZE columns and rows x cols <= 1024, where mul_mat_f would launch fewer
// blocks than the device has SMs, mul_mat_vec_f takes the product (and a pair of them on one src1 runs as one launch,
// ggml_cuda_mul_mat_vec_f_pair). GGML_CUDA_MMVF_UNDERFILLED_LEGACY=1: mul_mat_f.
static bool ggml_cuda_should_use_mmvf_underfilled(const ggml_tensor * src0, const ggml_tensor * src1,
                                                  const ggml_tensor * dst, const int cc, const int nsm) {
    static const bool legacy = ggml_env_switch("GGML_CUDA_MMVF_UNDERFILLED_LEGACY");
    return !legacy && ampere_mma_available(cc) && src1->ne[1] >= 2 && src1->ne[1] <= MMVF_MAX_BATCH_SIZE
        && src0->ne[1]*src1->ne[1] <= 1024 && ggml_cuda_mmvf_supports(src0, src1)
        && src0->ne[1]/MMF_ROWS_PER_BLOCK * dst->ne[2]*dst->ne[3] < nsm;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            ggml_cuda_glu_fuses_in_mmvq_only(routed) || ggml_cuda_glu_fuses_in_mmvq_only(shared) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// The weight scale that scale_node (MUL) applies to the output of mm_node (MUL_MAT), or nullptr.
// Shared by ggml_cuda_try_fuse and graph_optimize so that both accept the same patterns.
static const ggml_tensor * ggml_cuda_get_mul_mat_scale(const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
    const bool scale_lhs_mm = scale_node->src[0] == mm_node;
    const bool scale_rhs_mm = scale_node->src[1] == mm_node;
    if (!scale_lhs_mm && !scale_rhs_mm) {
        return nullptr;
    }

    const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
    if ((mm_node->src[0]->type != GGML_TYPE_NVFP4 && mm_node->src[0]->type != GGML_TYPE_F8_E4M3) || scale_node->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
            !ggml_are_same_shape(scale_node, mm_node)) {
        return nullptr;
    }

    return scale;
}

// The same for MUL_MAT_ID with one scale per expert: RESHAPE, REPEAT and GET_ROWS (by the ids) of the scales, then the MUL.
static const ggml_tensor * ggml_cuda_get_mul_mat_id_scale(const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
        const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
    if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
        return nullptr;
    }
    if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
            (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
        return nullptr;
    }

    const ggml_tensor * scale = reshape->src[0];
    if ((mm_node->src[0]->type != GGML_TYPE_NVFP4 && mm_node->src[0]->type != GGML_TYPE_F8_E4M3) || scale_node->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
            !ggml_are_same_shape(scale_node, mm_node)) {
        return nullptr;
    }

    return scale;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
// up_scale/gate_scale: the MUL nodes that apply the NVFP4 weight scales (per tensor or per expert) between the MUL_MATs and the GLU.
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device,
        const ggml_tensor * up_scale = nullptr, const ggml_tensor * gate_scale = nullptr) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) || y->type != GGML_TYPE_F32) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (ggml_cuda_glu_fuses_in_mmvq_only(glu) || !ggml_cuda_should_fuse_mul_mat(up, gate, glu, nullptr, nullptr, up_scale, gate_scale)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_can_share_mmq_id(const ggml_tensor * a, const ggml_tensor * b, const ggml_tensor * clamp);

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu,
        const ggml_tensor * up_scale = nullptr, const ggml_tensor * gate_scale = nullptr) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }
    // the data split's experts (op param 2), a split Q8_0 layout and the pairs ggml_cuda_mul_mat_q_id_pair takes run unfused
    if ((up->op == GGML_OP_MUL_MAT_ID && (ggml_get_op_params_i32(up, 2) > 0 || ggml_get_op_params_i32(gate, 2) > 0)) ||
            ggml_cuda_q8_layout_of(up->src[0]).base || ggml_cuda_q8_layout_of(gate->src[0]).base ||
            ggml_cuda_can_share_mmq_id(up, gate, nullptr) || ggml_cuda_can_share_mmq_id(gate, up, nullptr)) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device, up_scale, gate_scale) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // Fused MMQ runs one block per tile, with no Stream-K split.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, x_up->ne[0], nchannels, device);
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const bool force_mmf = ggml_get_op_params_i32(dst, 1) == GGML_HINT_MUL_MAT_FORCE_MMF;

    // F32 weights at few columns or a short K, where cuBLAS runs below the bytes' time (GGML_CUDA_F32_FEW)
    if (ggml_cuda_mul_mat_f32_few(ctx, src0, src1, dst)) {
        return;
    }

    if (!force_mmf && ggml_cuda_should_use_mmvf(src0, src1, cc, warp_size, ne11)) {
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // A transposed vector can still use MMVF (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(/*src0 =*/ src1, /*src1 =*/ src0, cc, warp_size, /*ne11 =*/ 1)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return;
    }
    if (ggml_cuda_should_use_mmf(src0, src1, cc, warp_size, ne11, /*mul_mat_id =*/ false)) {
        if (!force_mmf && ggml_cuda_should_use_mmvf_underfilled(src0, src1, dst, cc, ggml_cuda_info().devices[ctx.device].nsm)) {
            ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
            return;
        }
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmvf_untiled(src0, src1, ne11)) {
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // from a per-type number of src1 columns up to GGML_CUDA_MMQ_FEW_MAX_COLS, few-row MMQ is faster than MMVQ and MMQ
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, cc);
    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst);
        return;
    }
    if ((src0->type == GGML_TYPE_Q1_0 || src0->type == GGML_TYPE_PQ2_0) && ne11 >= 128
            && ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)
            && ggml_cuda_mul_mat_q1_hopper(ctx, src0, src1, dst)) {
        // handled by the opt-in Hopper wgmma path (returns false to fall through when unsupported)
        return;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst)) {
        return;
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// Whether ggml_cuda_mul_mat runs the MUL_MAT dst on ggml_cuda_mul_mat_vec_f with its own operands, as its choices above
// go at up to MMVF_MAX_BATCH_SIZE columns (where the transposed-vector path cannot apply).
static bool ggml_cuda_mul_mat_runs_mmvf(const ggml_tensor * dst, const int cc, const int warp_size, const int nsm) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int64_t       ne11 = src1->ne[1];

    if (ggml_get_op_params_i32(dst, 1) == GGML_HINT_MUL_MAT_FORCE_MMF) {
        return false;
    }

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (ggml_get_op_params_i32(dst, 1) == GGML_HINT_SRC0_IS_HADAMARD || bad_padding_clear
            || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ne11 > MMVF_MAX_BATCH_SIZE) {
        return false;
    }
    if (ggml_cuda_should_use_mmvf(src0, src1, cc, warp_size, ne11)) {
        return true;
    }
    return ggml_cuda_should_use_mmf(src0, src1, cc, warp_size, ne11, /*mul_mat_id =*/ false)
        ? ggml_cuda_should_use_mmvf_underfilled(src0, src1, dst, cc, nsm)
        : ggml_cuda_should_use_mmvf_untiled(src0, src1, ne11);
}

// Whether ggml_cuda_mul_mat runs the MUL_MAT dst on cuBLAS in BF16, casting its F32 src1 to BF16 first: a BF16 src0
// that none of its kernels above takes (a BF16 src0 is never quantized, nor the F32 of the transposed vector).
static bool ggml_cuda_mul_mat_runs_cublas_bf16(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int64_t       ne11 = src1->ne[1];
    const int           cc   = ggml_cuda_info().devices[ctx.device].cc;

    if (src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            ggml_get_op_params_i32(dst, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }
    if (ggml_cuda_should_use_mmvf(src0, src1, cc, ggml_cuda_info().devices[ctx.device].warp_size, ne11) ||
            ggml_cuda_should_use_mmf(src0, src1, cc, ggml_cuda_info().devices[ctx.device].warp_size, ne11, /*mul_mat_id =*/ false) ||
            ggml_cuda_should_use_mmvf_untiled(src0, src1, ne11)) {
        return false;
    }
    return ggml_cuda_mul_mat_cublas_compute_type(ctx, src0, src1, dst) == GGML_TYPE_BF16;
}

// AMD runs a float MUL_MAT_ID of up to MMVF_MAX_BATCH_SIZE tokens on the vector kernel, which can read only operands
// that pass ggml_cuda_mmvf_supports. ggml_cuda_mul_mat_id and ggml_cuda_mul_mat_id_needs_sync ask here.
static bool ggml_cuda_mul_mat_id_use_mmvf(const ggml_tensor * src0, const ggml_tensor * src1, const int cc) {
    return GGML_CUDA_CC_IS_AMD(cc) && ggml_cuda_mmvf_supports(src0, src1);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return true;
    }

    if (ggml_get_op_params_i32(dst, 2) == 0 &&
            dst->ne[2] <= (ggml_is_quantized(src0->type) ? MMVQ_MMID_CEILING : MMVQ_MAX_BATCH_SIZE)) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (src0->type == GGML_TYPE_F8_E4M3 &&
                ggml_cuda_should_use_mmvf(src0, src1, cc, warp_size, dst->ne[2])) {
            return false;
        } else if (src0->type != GGML_TYPE_F8_E4M3 && ggml_cuda_mul_mat_id_use_mmvf(src0, src1, cc)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq_few(src0, src1, dst->src[2], cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (ggml_get_op_params_i32(dst, 2) > 0 &&
            (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16)) {
        return false;
    }

    if (ggml_cuda_should_use_mmf(src0, src1, cc, warp_size, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

struct ggml_cuda_dp_expert_stats {
    struct entry {
        int first;
        int count;
        unsigned long long * hits;
    };
    std::mutex mutex;
    std::map<ggml_backend_cuda_context *, std::map<std::string, entry>> contexts;
};

static ggml_cuda_dp_expert_stats & ggml_cuda_dp_stats() {
    static ggml_cuda_dp_expert_stats stats;
    return stats;
}

static unsigned long long * ggml_cuda_dp_expert_counters(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    static const bool enabled = ggml_env_switch("GGML_CUDA_DP_EXPERT_STATS");
    const ggml_tensor * weight = dst->src[0];
    if (!enabled || !strstr(weight->name, "ffn_up_exps")) { return nullptr; }
    auto & stats = ggml_cuda_dp_stats();
    std::lock_guard<std::mutex> lock(stats.mutex);
    auto & entries = stats.contexts[&ctx];
    auto found = entries.find(weight->name);
    if (found == entries.end()) {
        ggml_cuda_dp_expert_stats::entry entry {ggml_get_op_params_i32(dst, 1), int(weight->ne[2]), nullptr};
        CUDA_CHECK(cudaMalloc(&entry.hits, entry.count*sizeof(*entry.hits)));
        CUDA_CHECK(cudaMemsetAsync(entry.hits, 0, entry.count*sizeof(*entry.hits), ctx.stream()));
        found = entries.emplace(weight->name, entry).first;
    }
    GGML_ASSERT(found->second.first == ggml_get_op_params_i32(dst, 1) && found->second.count == weight->ne[2]);
    return found->second.hits;
}

static void ggml_cuda_dp_expert_stats_free(ggml_backend_cuda_context & ctx) {
    auto & stats = ggml_cuda_dp_stats();
    std::lock_guard<std::mutex> lock(stats.mutex);
    const auto found = stats.contexts.find(&ctx);
    if (found == stats.contexts.end()) { return; }
    ggml_cuda_set_device(ctx.device);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    for (const auto & named : found->second) {
        const auto & entry = named.second;
        std::vector<unsigned long long> hits(entry.count);
        CUDA_CHECK(cudaMemcpy(hits.data(), entry.hits, hits.size()*sizeof(hits[0]), cudaMemcpyDeviceToHost));
        unsigned long long total = 0;
        std::string counts;
        for (const auto n : hits) { total += n; counts += (counts.empty() ? "" : ",") + std::to_string(n); }
        GGML_LOG_INFO("dp_experts device=%d first=%d total=%llu weight=%s counts=%s\n",
            ctx.device, entry.first, total, named.first.c_str(), counts.c_str());
        CUDA_CHECK(cudaFree(entry.hits));
    }
    stats.contexts.erase(found);
}

static __global__ void ggml_cuda_local_expert_ids(const int32_t * ids, int32_t * local,
        float * dst, int64_t n, int64_t rows, int64_t row_blocks, int n_used, int64_t stride,
        int first, int count, int expert_stride, int missing, unsigned long long * hits,
        float * paired_dst = nullptr, unsigned long long * paired_hits = nullptr) {
    const int64_t i = dst ? blockIdx.x / row_blocks : int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    const int64_t row = dst ? (blockIdx.x % row_blocks)*blockDim.x + threadIdx.x : 0;
    const int delta = ids[(i/n_used)*stride + i % n_used] - first;
    const int expert = expert_stride == 1 ? delta : delta / expert_stride;
    const bool owned = delta >= 0 && expert < count && (expert_stride == 1 || expert * expert_stride == delta);
    if (row == 0) {
        local[i] = owned ? expert : missing;
        if (hits && owned) { atomicAdd(hits + expert, 1ULL); }
        if (paired_hits && owned) { atomicAdd(paired_hits + expert, 1ULL); }
    }
    // Every local row is overwritten by its expert. Only absent experts need zero contributions.
    if (dst && !owned && row < rows) {
        dst[i*rows + row] = 0.0f;
        if (paired_dst) { paired_dst[i*rows + row] = 0.0f; }
    }
}

template <typename T>
static __global__ void ggml_cuda_mul_mat_id_float_fallback_kernel(
        const char * __restrict__ src0, const char * __restrict__ src1, const int32_t * __restrict__ local_ids,
        float * __restrict__ dst, const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const int64_t ne11, const int64_t n_used, const int64_t ne12,
        const size_t nb01, const size_t nb02, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2) {
    const int64_t row = int64_t(blockIdx.x)*blockDim.y + threadIdx.y;
    const int64_t slot = blockIdx.y;
    const int64_t tok = blockIdx.z;
    if (row >= ne01 || slot >= n_used || tok >= ne12) {
        return;
    }
    const int32_t expert = local_ids[tok*n_used + slot];
    if (expert < 0 || expert >= ne02) {
        return;
    }
    const T * w = (const T *) (src0 + size_t(expert)*nb02 + size_t(row)*nb01);
    const float * x = (const float *) (src1 + size_t(tok)*nb12 + size_t(slot % ne11)*nb11);
    float acc = 0.0f;
    for (int64_t k = threadIdx.x; k < ne00; k += WARP_SIZE) {
        acc += ggml_cuda_cast<float>(w[k]) * x[k];
    }
    acc = warp_reduce_sum(acc);
    if (threadIdx.x == 0) {
        float * out = (float *) ((char *) dst + size_t(tok)*nb2 + size_t(slot)*nb1);
        out[row] = acc;
    }
}

static void ggml_cuda_mul_mat_id_float_fallback(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const int32_t * local_ids, int64_t n_used, ggml_tensor * dst) {
    GGML_ASSERT(src1->ne[2] <= 65535);
    const dim3 block(WARP_SIZE, 4, 1);
    const dim3 grid((src0->ne[1] + 3)/4, n_used, src1->ne[2]);
    switch (src0->type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_id_float_fallback_kernel<float><<<grid, block, 0, ctx.stream()>>>(
                (const char *) src0->data, (const char *) src1->data, local_ids, (float *) dst->data,
                src0->ne[0], src0->ne[1], src0->ne[2], src1->ne[1], n_used, src1->ne[2],
                src0->nb[1], src0->nb[2], src1->nb[1], src1->nb[2], dst->nb[1], dst->nb[2]);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_id_float_fallback_kernel<half><<<grid, block, 0, ctx.stream()>>>(
                (const char *) src0->data, (const char *) src1->data, local_ids, (float *) dst->data,
                src0->ne[0], src0->ne[1], src0->ne[2], src1->ne[1], n_used, src1->ne[2],
                src0->nb[1], src0->nb[2], src1->nb[1], src1->nb[2], dst->nb[1], dst->nb[2]);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_id_float_fallback_kernel<nv_bfloat16><<<grid, block, 0, ctx.stream()>>>(
                (const char *) src0->data, (const char *) src1->data, local_ids, (float *) dst->data,
                src0->ne[0], src0->ne[1], src0->ne[2], src1->ne[1], n_used, src1->ne[2],
                src0->nb[1], src0->nb[2], src1->nb[1], src1->nb[2], dst->nb[1], dst->nb[2]);
            break;
        default:
            GGML_ABORT("unsupported partitioned MUL_MAT_ID float type: %s", ggml_type_name(src0->type));
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_mul_mat_id_partition(ggml_backend_cuda_context & ctx, const ggml_tensor * mm,
        ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr, ggml_tensor * paired = nullptr) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * ids = mm->src[2];
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool vector_ok = ggml_is_quantized(src0->type) && mm->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc);
    const bool try_tma = !fusion && !paired &&
        (src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K) &&
        mm->ne[2] >= 2 && mm->ne[2] <= ggml_cuda_mmq_tma_max_tokens();
    const bool use_mmq_few = !fusion && !paired && !try_tma && ggml_cuda_should_use_mmq_few(src0, src1, ids, cc);
    const bool vector = !try_tma && !use_mmq_few && vector_ok;
    GGML_ASSERT(ggml_is_contiguous(dst) && ids->nb[0] == sizeof(int32_t));
    GGML_ASSERT(!fusion || vector);
    GGML_ASSERT(!paired || (!vector && !fusion));
    const int64_t n = ggml_nelements(ids);
    const int64_t rows = mm->ne[0];
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_nelements(dst) == n*rows);
    const int64_t row_blocks = (rows + 255)/256;
    GGML_ASSERT(n*row_blocks <= INT_MAX);
    ggml_cuda_pool_alloc<int32_t> local_ids(ctx.pool(), n);
    auto * hits = ggml_cuda_dp_expert_counters(ctx, mm);
    // Sorted expert compaction retires absent CTAs early, so zero absent slots coalesced here.
    static const bool sort_experts = ggml_env_switch("GGML_CUDA_MMVQ_EXPERT_SORT_23");
    const bool zero_dst = !(vector && mm->ne[2] > MMVQ_MAX_BATCH_SIZE && !sort_experts);
    // A fused output can reuse storage whose last reader was one of the fused nodes. Read all IDs before clearing it.
    const uintptr_t ids_begin = (uintptr_t) ids->data;
    const uintptr_t ids_end   = ids_begin + ggml_nbytes(ids);
    const uintptr_t dst_begin = (uintptr_t) dst->data;
    const bool dst_overlap    = ids_begin < dst_begin + ggml_nbytes(dst) && dst_begin < ids_end;
    const bool paired_overlap = paired != nullptr &&
        ids_begin < (uintptr_t) paired->data + ggml_nbytes(paired) && (uintptr_t) paired->data < ids_end;
    const bool overlap = zero_dst && (dst_overlap || paired_overlap);
    const bool clear_in_kernel = zero_dst && !overlap;
    ggml_cuda_local_expert_ids<<<clear_in_kernel ? n*row_blocks : (n + 255)/256, 256, 0, ctx.stream()>>>(
        (const int32_t *) ids->data, local_ids.get(), clear_in_kernel ? (float *) dst->data : nullptr, n, rows, row_blocks,
        ids->ne[0], ids->nb[1]/sizeof(int32_t),
        ggml_get_op_params_i32(mm, 1), src0->ne[2], ggml_mul_mat_id_expert_stride(mm), vector_ok ? -1 : src0->ne[2], hits,
        clear_in_kernel && paired ? (float *) paired->data : nullptr, paired ? ggml_cuda_dp_expert_counters(ctx, paired) : nullptr);
    CUDA_CHECK(cudaGetLastError());
    if (overlap) {
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), ctx.stream()));
        if (paired) {
            CUDA_CHECK(cudaMemsetAsync(paired->data, 0, ggml_nbytes(paired), ctx.stream()));
        }
    }
    ggml_tensor mapped = *ids;
    mapped.data = local_ids.get();
    mapped.nb[1] = mapped.ne[0]*sizeof(int32_t);
    mapped.nb[2] = mapped.nb[1]*mapped.ne[1];
    mapped.nb[3] = mapped.nb[2];
    if (try_tma && ggml_cuda_mmq_tma_id(ctx, src0, src1, &mapped, dst)) {
        return;
    }
    if (use_mmq_few || (try_tma && ggml_cuda_should_use_mmq_few(src0, src1, &mapped, cc))) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, &mapped, dst);
        return;
    }
    if (vector || (try_tma && vector_ok)) {
        // The temporary tensor's address can recur for unrelated routing buffers.
        ctx.mmvq_moe_ids[ctx.curr_stream_no] = nullptr;
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, &mapped, dst, fusion);
        ctx.mmvq_moe_ids[ctx.curr_stream_no] = nullptr;
    } else if (paired) {
        ggml_cuda_mul_mat_q_id_pair(ctx, src0, paired->src[0], src1, &mapped, dst, paired);
    } else if (ggml_is_quantized(src0->type)) {
        if (!ggml_cuda_moe_route_gate(ctx, src0, src1, &mapped, dst)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, &mapped, dst);
        }
    } else if (ggml_cuda_should_use_mmf(src0, src1, cc, ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size, src1->ne[2], /*mul_mat_id=*/true)) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, &mapped, dst);
    } else {
        ggml_cuda_mul_mat_id_float_fallback(ctx, src0, src1, local_ids.get(), ids->ne[0], dst);
    }
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if (ggml_get_op_params_i32(dst, 2) > 0) {
        GGML_ASSERT(!ggml_cuda_mul_mat_id_needs_sync(dst, cc));
        ggml_cuda_mul_mat_id_partition(ctx, dst, dst);
        return;
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        // [experts] the expert MMQ's weight tiles through TMA where Blackwell has them, off by default
        const bool tma_ids_ready = !(ids->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                                   ctx.mmvq_moe_ids[ctx.curr_stream_no] == ids;
        if (ggml_cuda_mmq_tma_id(ctx, src0, src1, ids, dst, tma_ids_ready)) {
            ctx.mmvq_moe_ids[ctx.curr_stream_no] = ids;
            return;
        }
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, ids, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (!use_mmq_few && ne2 <= (ggml_is_quantized(src0->type) ? MMVQ_MMID_CEILING : MMVQ_MAX_BATCH_SIZE)) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                    return;
                }
            } else if (src0->type == GGML_TYPE_F8_E4M3 &&
                    ggml_cuda_should_use_mmvf(src0, src1, cc, warp_size, ne2)) {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return;
            } else {
                if (src0->type != GGML_TYPE_F8_E4M3 && ggml_cuda_mul_mat_id_use_mmvf(src0, src1, cc)) {
                    ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                    return;
                }
            }
        }

        if (use_mmq_few) {
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            if (!ggml_cuda_moe_route_gate(ctx, src0, src1, ids, dst)) {
                ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            }
            return;
        }

        if (ggml_cuda_should_use_mmf(src0, src1, cc, warp_size, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || src0->type == GGML_TYPE_F8_E4M3 ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= 0 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    // TODO: removing the break here was done to make duplicate IDs work but this caused a ~10% performance regression, better solution needed.
                    // break;
                }
            }
        }
    }
    GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows));

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.op     = GGML_OP_MUL_MAT; // ggml_prec_get_acc/ggml_prec_get_src check the op
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

static void ggml_cuda_op_moe_expert_banks(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_cuda_mmq_tma_moe_expert_banks(ctx, dst)) {
        return;
    }

    const ggml_tensor * gu_base  = dst->src[0];
    const ggml_tensor * gu_bonus = dst->src[1];
    const ggml_tensor * dn_base  = dst->src[2];
    const ggml_tensor * dn_bonus = dst->src[3];
    const ggml_tensor * cur      = dst->src[4];
    const ggml_tensor * ids      = dst->src[5];
    const ggml_tensor * weights  = dst->src[6];

    const float   situ_beta    = ggml_get_op_params_f32(dst, 0);
    const float   situ_lb      = ggml_get_op_params_f32(dst, 1);
    const int32_t bonus_first  = ggml_get_op_params_i32(dst, 2);
    const int32_t bonus_stride = std::max<int32_t>(1, ggml_get_op_params_i32(dst, 3));
    const int32_t base_first   = ggml_get_op_params_i32(dst, 4);
    const int32_t base_stride  = std::max<int32_t>(1, ggml_get_op_params_i32(dst, 5));
    const int64_t n_experts    = ggml_get_op_params_i32(dst, 6) > 0 ? (int64_t) ggml_get_op_params_i32(dst, 6) : gu_base->ne[2];
    const bool    bonus_fwht64 = (ggml_get_op_params_i32(dst, 7) & GGML_MOE_EXPERT_BANKS_FLAG_BONUS_FWHT64) != 0;

    const int64_t n_embd    = dst->ne[0];
    const int64_t n_tokens  = dst->ne[1];
    const int64_t n_used    = ids->ne[0];

    ggml_tensor cur_3d = *cur;
    if (n_tokens == 1) {
        cur_3d.ne[1] = 1;
        cur_3d.ne[2] = 1;
        cur_3d.nb[1] = (size_t) n_embd * sizeof(float);
        cur_3d.nb[2] = cur_3d.nb[1];
        cur_3d.nb[3] = cur_3d.nb[2];
    } else if (cur->ne[1] == n_tokens && cur->ne[2] == 1) {
        cur_3d.ne[1] = 1;
        cur_3d.ne[2] = n_tokens;
        cur_3d.nb[2] = cur->nb[1];
        cur_3d.nb[3] = cur->nb[2];
    }

    auto make_f32 = [&](void * data, int64_t ne0, int64_t ne1, int64_t ne2) {
        ggml_tensor t{};
        t.type   = GGML_TYPE_F32;
        t.buffer = dst->buffer;
        t.ne[0]  = ne0;
        t.ne[1]  = ne1;
        t.ne[2]  = ne2;
        t.ne[3]  = 1;
        t.nb[0]  = sizeof(float);
        t.nb[1]  = sizeof(float) * (size_t) ne0;
        t.nb[2]  = t.nb[1] * (size_t) ne1;
        t.nb[3]  = t.nb[2] * (size_t) ne2;
        t.data   = data;
        return t;
    };

    auto run_bank = [&](const ggml_tensor * gu, const ggml_tensor * dn, ggml_tensor * out_t, bool is_bonus) {
        const int64_t n_ff = gu->ne[1] / 2;
        const bool do_fwht64 = is_bonus && bonus_fwht64;
        ggml_cuda_pool_alloc<float> buf_cur_rot(ctx.pool());
        ggml_tensor cur_rot_3d = cur_3d;
        if (do_fwht64) {
            GGML_ASSERT(n_embd % 64 == 0 && n_ff % 64 == 0);
            GGML_ASSERT(cur_3d.nb[0] == sizeof(float) && cur_3d.nb[2] % sizeof(float) == 0);
            buf_cur_rot.alloc((size_t) (n_embd*n_tokens));
            const int64_t src_row_stride = (int64_t) (cur_3d.nb[2] / sizeof(float));
            ggml_cuda_op_block_fwht64_f32((const float *) cur_3d.data, buf_cur_rot.get(), n_tokens, n_embd, ctx.stream(), src_row_stride);
            cur_rot_3d = make_f32(buf_cur_rot.get(), n_embd, 1, n_tokens);
        }
        ggml_cuda_pool_alloc<float> buf_gu(ctx.pool(), (size_t) (2*n_ff*n_used*n_tokens));
        ggml_cuda_pool_alloc<float> buf_glu(ctx.pool(), (size_t) (n_ff*n_used*n_tokens));
        ggml_cuda_pool_alloc<float> buf_dn(ctx.pool(), (size_t) (n_embd*n_used*n_tokens));

        ggml_tensor t_gu = make_f32(buf_gu.get(), 2*n_ff, n_used, n_tokens);
        t_gu.op     = GGML_OP_MUL_MAT_ID;
        t_gu.src[0] = const_cast<ggml_tensor *>(gu);
        t_gu.src[1] = do_fwht64 ? &cur_rot_3d : &cur_3d;
        t_gu.src[2] = const_cast<ggml_tensor *>(ids);
        const int32_t first_e  = is_bonus ? bonus_first : base_first;
        const int32_t stride_e = is_bonus ? bonus_stride : base_stride;
        if (stride_e > 1) {
            ggml_mul_mat_id_set_strided_expert_range(&t_gu, first_e, (int32_t) n_experts, stride_e);
        } else {
            ggml_mul_mat_id_set_expert_range(&t_gu, first_e, (int32_t) n_experts);
        }
        ggml_cuda_mul_mat_id(ctx, &t_gu);

        ggml_tensor t_glu = make_f32(buf_glu.get(), n_ff, n_used, n_tokens);
        t_glu.op     = GGML_OP_GLU;
        t_glu.src[0] = &t_gu;
        ggml_set_op_params_i32(&t_glu, 0, (int32_t) GGML_GLU_OP_SITU);
        ggml_set_op_params_i32(&t_glu, 1, 0);
        ggml_set_op_params_f32(&t_glu, 2, situ_beta);
        ggml_set_op_params_f32(&t_glu, 3, situ_lb);
        if (do_fwht64) {
            ggml_cuda_op_situ_fwht64(ctx, &t_glu);
        } else {
            ggml_cuda_op_situ(ctx, &t_glu);
        }

        ggml_tensor t_dn = make_f32(buf_dn.get(), n_embd, n_used, n_tokens);
        t_dn.op     = GGML_OP_MUL_MAT_ID;
        t_dn.src[0] = const_cast<ggml_tensor *>(dn);
        t_dn.src[1] = &t_glu;
        t_dn.src[2] = const_cast<ggml_tensor *>(ids);
        if (stride_e > 1) {
            ggml_mul_mat_id_set_strided_expert_range(&t_dn, first_e, (int32_t) n_experts, stride_e);
        } else {
            ggml_mul_mat_id_set_expert_range(&t_dn, first_e, (int32_t) n_experts);
        }
        ggml_cuda_mul_mat_id(ctx, &t_dn);

        ggml_cuda_op_moe_weighted_sum(ctx, &t_dn, weights, out_t);
    };

    if (gu_bonus != nullptr && dn_bonus != nullptr) {
        ggml_cuda_pool_alloc<float> buf_out_b(ctx.pool(), (size_t) (n_embd*n_tokens));
        ggml_cuda_pool_alloc<float> buf_out_n(ctx.pool(), (size_t) (n_embd*n_tokens));
        ggml_tensor t_out_b = make_f32(buf_out_b.get(), n_embd, n_tokens, 1);
        ggml_tensor t_out_n = make_f32(buf_out_n.get(), n_embd, n_tokens, 1);
        run_bank(gu_base, dn_base, &t_out_b, false);
        run_bank(gu_bonus, dn_bonus, &t_out_n, true);

        ggml_tensor t_add = *dst;
        t_add.op     = GGML_OP_ADD;
        t_add.src[0] = &t_out_b;
        t_add.src[1] = &t_out_n;
        ggml_cuda_op_add(ctx, &t_add);
    } else {
        run_bank(gu_base, dn_base, dst, false);
    }
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                case GGML_GLU_OP_SITU:
                    ggml_cuda_op_situ(ctx, dst);
                    break;
                case GGML_GLU_OP_SIGLU:
                    ggml_cuda_op_siglu(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K_CANDIDATES:
            ggml_cuda_op_top_k_candidates(ctx, dst);
            break;
        case GGML_OP_NORM_CLIP:
            ggml_cuda_op_norm_clip(ctx, dst);
            break;
        case GGML_OP_ATTN_RES_MIX:
            ggml_cuda_op_attn_res_mix(ctx, dst);
            break;
        case GGML_OP_LOOP_CONTROL:
            ggml_cuda_op_loop_control(ctx, dst);
            break;
        case GGML_OP_MOE_EXPERT_BANKS:
            ggml_cuda_op_moe_expert_banks(ctx, dst);
            break;
        case GGML_OP_SHORT_CONV: {
#if defined(GGML_CUDA_USE_L2_WINDOW)
            const auto * win = ctx.short_conv_windows().find(dst);
            const cudaAccessPolicyWindow l2w = win && win->past ? ggml_cuda_l2_persist_window(ctx, win->past, /*inkling=*/true) : cudaAccessPolicyWindow{};
            ggml_cuda_op_short_conv(ctx, dst, nullptr, nullptr, l2w);
#else
            ggml_cuda_op_short_conv(ctx, dst);
#endif
            break;
        }
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT_SPARSE:
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_WEIGHTS:
            ggml_cuda_op_dsv4_hc_weights(ctx, dst);
            break;
        case GGML_OP_KPOOL_MASK:
            ggml_cuda_op_kpool_mask(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_SLEEP:
            ggml_cuda_op_sleep(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_dp_expert_stats_free(*cuda_ctx);
    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    if (ggml_cuda_mapped_transfer<true>(tensor, data, offset, size, cuda_ctx->stream())) { return; }
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");
    ggml_cuda_q8_register(buf, tensor);
    if (ggml_cuda_q8_layout_of(tensor).base) {
        auto * ctx = (ggml_backend_cuda_buffer_context *) buf->context;
        ggml_cuda_set_device(ctx->device);
        ggml_cuda_q8_transfer<true>(*ctx, tensor, data, offset, size, cuda_ctx->stream(), 1, 0, 0, true);
        return;
    }

    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_n_async(ggml_backend_t backend, struct ggml_tensor * const * tensors,
        const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    ggml_backend_buffer_type_t dev_buft = ggml_backend_cuda_buffer_type(cuda_ctx->device);
    bool plain = !cuda_ctx->outer_capture;
    const ggml_tensor * prev = nullptr;
    for (size_t i = 0; i < n_tensors && plain; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        ggml_tensor * t = tensors[i];
        if (t == prev) {
            continue;
        }
        prev = t;
        if (ggml_cuda_buffer_is_host_mapped(t)) {
            plain = false;
            break;
        }
        ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
        if (buf == nullptr || buf->buft != dev_buft) {
            plain = false;
            break;
        }
        ggml_cuda_q8_register(buf, t);
        if (ggml_cuda_q8_layout_of(t).base) {
            plain = false;
            break;
        }
    }
    if (plain && ggml_cuda_set_tensor_n_async(*cuda_ctx, tensors, data, offsets, sizes, n_tensors, !ggml_cuda_pinned_memory_disabled())) {
        return;
    }
    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] > 0) {
            ggml_backend_cuda_set_tensor_async(backend, tensors[i], data[i], offsets[i], sizes[i]);
        }
    }
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    if (ggml_cuda_mapped_transfer<false>(tensor, data, offset, size, cuda_ctx->stream())) { return; }
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");
    if (ggml_cuda_q8_layout_of(tensor).base) {
        auto * ctx = (ggml_backend_cuda_buffer_context *) buf->context;
        ggml_cuda_set_device(ctx->device);
        ggml_cuda_q8_transfer<false>(*ctx, tensor, data, offset, size, cuda_ctx->stream(), 1, 0, 0, true);
        return;
    }

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    if (ggml_cuda_mapped_transfer<true>(tensor, data, offset, size, cuda_ctx->stream(), n_copies, stride_tensor, stride_data)) { return; }
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");
    ggml_cuda_q8_register(buf, tensor);
    if (ggml_cuda_q8_layout_of(tensor).base) {
        auto * ctx = (ggml_backend_cuda_buffer_context *) buf->context;
        ggml_cuda_set_device(ctx->device);
        ggml_cuda_q8_transfer<true>(*ctx, tensor, data, offset, size, cuda_ctx->stream(), n_copies, stride_tensor, stride_data, true);
        return;
    }

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    if (ggml_cuda_mapped_transfer<false>(tensor, data, offset, size, cuda_ctx->stream(), n_copies, stride_tensor, stride_data)) { return; }
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");
    if (ggml_cuda_q8_layout_of(tensor).base) {
        auto * ctx = (ggml_backend_cuda_buffer_context *) buf->context;
        ggml_cuda_set_device(ctx->device);
        ggml_cuda_q8_transfer<false>(*ctx, tensor, data, offset, size, cuda_ctx->stream(), n_copies, stride_tensor, stride_data, true);
        return;
    }

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_cuda_q8_prepare_write(dst);
    if (ggml_cuda_buffer_is_host_mapped(src) || ggml_cuda_buffer_is_host_mapped(dst)) { return false; }
    if (ggml_cuda_q8_layout_of(src).base || ggml_cuda_q8_layout_of(dst).base) {
        return false; // canonical host fallback also covers peer and mixed-layout copies
    }

    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    ggml_cuda_set_device(cuda_ctx_src->device);
    if (backend_src != backend_dst) {
        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        ggml_cuda_set_device(cuda_ctx_dst->device);
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_env_switch("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                // unguarded, so a Release build names it under -lv: this is the line a missing replay is read from
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type: %s (%s, src0 %s, ne2 %" PRId64 ")\n",
                        __func__, node->name, ggml_op_name(node->op), ggml_type_name(node->src[0]->type), node->ne[2]);
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static ggml_cuda_graph_key ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    // GGML_CUDA_GRAPH_KEY_LEGACY=1: the first node's address alone, one CUDA graph for every shape built there
    static const bool legacy = ggml_env_switch("GGML_CUDA_GRAPH_KEY_LEGACY");

    ggml_cuda_graph_key key;
    key.first_node = cgraph->n_nodes > 0 ? cgraph->nodes[0] : nullptr; // an empty graph's slot 0 is no node of it
    if (legacy) {
        return key;
    }
    key.n_nodes = cgraph->n_nodes;
    if (cgraph->n_nodes == 0) {
        return key;
    }

    const ggml_tensor * first = cgraph->nodes[0];
    const ggml_tensor * last  = cgraph->nodes[cgraph->n_nodes - 1];
    std::copy(first->ne, first->ne + GGML_MAX_DIMS, key.first_ne);
    std::copy(last->ne,  last->ne  + GGML_MAX_DIMS, key.last_ne);
    return key;
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const ggml_cuda_graph_key graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        }
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = cgraph->nodes[i]->src[j];
            if (src) {
                ggml_cuda_graph::src_properties & src_prop = prop.srcs[j];
                src_prop.data      = src->data;
                src_prop.buffer    = src->buffer;
                src_prop.view_src  = src->view_src;
                src_prop.view_offs = src->view_offs;
                memcpy(src_prop.ne, src->ne, sizeof(src_prop.ne));
                memcpy(src_prop.nb, src->nb, sizeof(src_prop.nb));
                src_prop.type      = src->type;
                src_prop.op        = src->op;
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
static std::vector<ggml_cuda_graph_cluster> ggml_cuda_graph_get_clusters(cudaGraph_t cuda_graph, int device) {
    std::vector<ggml_cuda_graph_cluster> clusters;
    static const bool runtime_affected = [] {
        int version = 0;
        CUDA_CHECK(cudaRuntimeGetVersion(&version));
        // TODO: upper bound once fixed in the CUDA runtime
        return version >= 11080;
    }();
    if (!runtime_affected || ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER) {
        return clusters;
    }
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
        cudaGraphNodeType type;
        const cudaError_t err = cudaGraphNodeGetType(nodes[i], &type);
        if (err != cudaSuccess) {
            (void) cudaGetLastError(); // driver-only nodes (e.g. stream mem-ops) have no runtime node type
            continue;
        }
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaLaunchAttributeValue val = {};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(nodes[i], cudaLaunchAttributeClusterDimension, &val));
        if (val.clusterDim.x * val.clusterDim.y * val.clusterDim.z > 1) {
            clusters.push_back({ i, val.clusterDim.x, val.clusterDim.y, val.clusterDim.z });
        }
    }
    return clusters;
}
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

// `graph`, just captured and with no executable, takes the one of `donor`, a graph the caps evicted whose capture has as
// many CUDA nodes (cuda_graph_make_room), when the driver updates it to the capture: cudaGraphExecUpdate needs the same
// topology, kernels of the same context and copies between the same devices, which a graph rebuilt in other memory or
// for other rows keeps, and it leaves the executable as it was when it cannot. The executable keeps the graph it was
// instantiated from, as one updated in place does. An update costs a fraction of an instantiation: on four RTX PRO 6000
// S (Nov 11, 2026, graphs of some 36 nodes) a device thread updated an executable in place in 0.20 to 0.35 ms and
// instantiated one in 0.97 with few held. False when the driver refuses: the donor's executable goes with it, and the
// caller instantiates one.
static bool ggml_cuda_graph_adopt(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, ggml_cuda_graph & donor) {
    GGML_ASSERT(graph->instance == nullptr && donor.instance != nullptr && donor.can_be_donor());
    donor.transition_exec(ggml_cuda_graph_exec_state::DonorUpdating);
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    // the update would keep the donor's cluster dims (see ggml_cuda_graph_get_clusters)
    std::vector<ggml_cuda_graph_cluster> clusters = ggml_cuda_graph_get_clusters(graph->graph, cuda_ctx->device);
    if (donor.clusters != clusters) {
        donor.transition_exec(ggml_cuda_graph_exec_state::Retiring);
        return false;
    }
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    const cudaError_t stat = cudaGraphExecUpdate(donor.instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    const cudaError_t stat = cudaGraphExecUpdate(donor.instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000
    if (stat != cudaSuccess) {
        (void) cudaGetLastError();
        donor.transition_exec(ggml_cuda_graph_exec_state::Retiring);
        if (cuda_ctx->graph_trace_enabled()) {
            GGML_LOG_INFO("graph_trace layer=cuda event=recycle_failed context=%p device=%d uid=%llu from_uid=%llu nodes=%zu\n",
                (void *) cuda_ctx, cuda_ctx->device, (unsigned long long) graph->uid, (unsigned long long) donor.uid,
                graph->num_nodes);
        }
        return false;
    }
    if (graph->instance_source != nullptr && graph->instance_source != graph->graph) {
        CUDA_CHECK(cudaGraphDestroy(graph->instance_source));
    }
    graph->instance        = donor.instance;
    graph->instance_source = donor.instance_source;
    if (donor.graph == donor.instance_source) {
        donor.graph = nullptr; // the executable's source, which went with it
    }
    donor.instance        = nullptr;
    donor.instance_source = nullptr;
    donor.transition_exec(ggml_cuda_graph_exec_state::Retiring);
    donor.transition_exec(ggml_cuda_graph_exec_state::Destroyed);
    if (graph->exec_state == ggml_cuda_graph_exec_state::Destroyed) {
        graph->reset_exec_slot();
    }
    if (graph->exec_state == ggml_cuda_graph_exec_state::Empty) {
        graph->transition_exec(ggml_cuda_graph_exec_state::Capturing);
    }
    graph->transition_exec(ggml_cuda_graph_exec_state::Ready);
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    graph->clusters = std::move(clusters);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
    GGML_LOG_DEBUG("%s: CUDA graph executable recycled\n", __func__);
    return true;
}

// create `graph`'s executable from its captured graph, first evicting what the caps need (cuda_graph_make_room), or
// take one of those evicted when it can be updated to the capture (ggml_cuda_graph_adopt); the device memory an
// instantiation takes is measured (what the driver's pool grew by, if it did), and logged whenever what is held or
// the most one took is the most on this context so far: at INFO when that is the most memory, or the nodes held reach a
// power of two (a -sm tensor split's context holds hundreds of small graphs), at DEBUG otherwise
static void ggml_cuda_graph_instantiate(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph) {
    const bool mem_stats = cuda_ctx->graph_mem_stats_enabled();
    if (graph->exec_state == ggml_cuda_graph_exec_state::Destroyed) {
        graph->reset_exec_slot();
    }
    if (graph->exec_state == ggml_cuda_graph_exec_state::Empty) {
        graph->transition_exec(ggml_cuda_graph_exec_state::Capturing);
    }
    std::unique_ptr<ggml_cuda_graph> donor;
    const ggml_backend_cuda_context::cuda_graphs_held held = cuda_ctx->cuda_graph_make_room(graph,
            ggml_backend_cuda_context::cuda_graph_recycle() ? &donor : nullptr);
    const bool recycled = donor != nullptr && ggml_cuda_graph_adopt(cuda_ctx, graph, *donor);
    donor.reset(); // what is left of it: its capture, and its executable when the driver refused the update

    size_t free_before = 0;
    size_t free_after = 0;
    size_t total = 0;
    if (recycled) {
        if (cuda_ctx->graph_trace_enabled()) {
            GGML_LOG_INFO("graph_trace layer=cuda event=recycle context=%p device=%d uid=%llu nodes=%zu held_graphs=%zu held_nodes=%zu\n",
                (void *) cuda_ctx, cuda_ctx->device, (unsigned long long) graph->uid, graph->num_nodes, held.graphs, held.nodes);
        }
    } else {
        if (mem_stats) {
            CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
        }
        if (graph->instance_source != nullptr && graph->instance_source != graph->graph) {
            CUDA_CHECK(cudaGraphDestroy(graph->instance_source));
        }
        graph->instance_source = graph->graph;
        {
            const ggml_ledger_timer ledger_timer(ggml_ledger_on() ? ggml_cuda_ledger(cuda_ctx->device).instantiate : -1);
            CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
        }
        cuda_ctx->cuda_mem_floor_invalidate();
        graph->transition_exec(ggml_cuda_graph_exec_state::Ready);
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
        graph->clusters = ggml_cuda_graph_get_clusters(graph->graph, cuda_ctx->device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
        if (cuda_ctx->graph_trace_enabled()) {
            GGML_LOG_INFO("graph_trace layer=cuda event=instantiate context=%p device=%d uid=%llu nodes=%zu held_graphs=%zu held_nodes=%zu\n",
                (void *) cuda_ctx, cuda_ctx->device, (unsigned long long) graph->uid, graph->num_nodes, held.graphs, held.nodes);
        }
        if (mem_stats) {
            CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
        }
    }
    cuda_ctx->cuda_graph_account(graph);
    const size_t bytes = free_before > free_after ? free_before - free_after : 0;
    cuda_ctx->cuda_graph_bytes += bytes;

    if (mem_stats && (held.graphs > cuda_ctx->cuda_graphs_held_max || held.nodes > cuda_ctx->cuda_graph_nodes_held_max ||
            bytes > cuda_ctx->cuda_graph_bytes_max)) {
        const auto pow2_floor = [](size_t n) {
            size_t p = 0;
            for (size_t q = 1; q != 0 && q <= n; q <<= 1) {
                p = q;
            }
            return p;
        };
        const bool info = bytes > cuda_ctx->cuda_graph_bytes_max ||
            pow2_floor(held.nodes) > pow2_floor(cuda_ctx->cuda_graph_nodes_held_max);
        cuda_ctx->cuda_graphs_held_max      = std::max(cuda_ctx->cuda_graphs_held_max, held.graphs);
        cuda_ctx->cuda_graph_nodes_held_max = std::max(cuda_ctx->cuda_graph_nodes_held_max, held.nodes);
        cuda_ctx->cuda_graph_bytes_max      = std::max(cuda_ctx->cuda_graph_bytes_max, bytes);
        ggml_log_internal(info ? GGML_LOG_LEVEL_INFO : GGML_LOG_LEVEL_DEBUG,
                "%s: %s (context %p): %zu CUDA graphs held at most, %zu nodes (caps %zu and %zu, 0 for none); "
                "instantiating one took %.2f MiB at most, all of them %.2f MiB\n",
                __func__, cuda_ctx->name.c_str(), (void *) cuda_ctx, cuda_ctx->cuda_graphs_held_max,
                cuda_ctx->cuda_graph_nodes_held_max, ggml_backend_cuda_context::cuda_graphs_max(),
                ggml_backend_cuda_context::cuda_graph_nodes_max(), cuda_ctx->cuda_graph_bytes_max / 1024.0 / 1024.0,
                cuda_ctx->cuda_graph_bytes / 1024.0 / 1024.0);
    }
}

static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_graph_key & graph_key) {
    cuda_ctx->inner_reap_retired();
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->exec_state == ggml_cuda_graph_exec_state::Executing) {
        if (cuda_ctx->stream_is_quiescent()) {
            graph->transition_exec(ggml_cuda_graph_exec_state::Ready);
        } else {
            // Never mutate an executing executable; defer retirement and instantiate a fresh one.
            cuda_ctx->inner_retire_exec(graph, /*detach_graph=*/ false);
            ggml_cuda_graph_instantiate(cuda_ctx, graph);
            return;
        }
    }
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    if (graph->clusters != ggml_cuda_graph_get_clusters(graph->graph, cuda_ctx->device)) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: cluster dims changed, re-instantiating CUDA graph\n", __func__);
        }
        cuda_ctx->inner_retire_exec(graph, /*detach_graph=*/ false);
        ggml_cuda_graph_instantiate(cuda_ctx, graph);
        return;
    }
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

    graph->transition_exec(ggml_cuda_graph_exec_state::DonorUpdating);
#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
        if (cuda_ctx->graph_trace_enabled()) {
            GGML_LOG_INFO("graph_trace layer=cuda event=update_failed context=%p device=%d uid=%llu\n",
                (void *) cuda_ctx, cuda_ctx->device, (unsigned long long) graph->uid);
        }
        GGML_LOG_DEBUG("%s: CUDA graph update failed, re-instantiating\n", __func__);

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        cuda_ctx->inner_retire_exec(graph, /*detach_graph=*/ false);
        ggml_cuda_graph_instantiate(cuda_ctx, graph);
    } else {
        GGML_ASSERT(stat == cudaSuccess);
        graph->transition_exec(ggml_cuda_graph_exec_state::Ready);
        if (cuda_ctx->graph_trace_enabled()) {
            GGML_LOG_INFO("graph_trace layer=cuda event=update context=%p device=%d uid=%llu\n",
                (void *) cuda_ctx, cuda_ctx->device, (unsigned long long) graph->uid);
        }
    }
}

#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm/neox rope modes only
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

static bool ggml_cuda_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// the recurrent cache types the GATED_DELTA_NET kernel reads and writes itself: f32, q8_0 (-cts q8_0) and f16 (-cts f16),
// the last unless GGML_CUDA_GDN_F16_CACHE_LEGACY=1 keeps its GET_ROWS and CPY
static bool ggml_cuda_gdn_cache_type_fusable(ggml_type type) {
    static const bool f16_legacy = ggml_env_switch("GGML_CUDA_GDN_F16_CACHE_LEGACY");
    return type == GGML_TYPE_F32 || type == GGML_TYPE_Q8_0 || (type == GGML_TYPE_F16 && !f16_legacy);
}

// GET_ROWS(cache, ids) -> [RESHAPE] -> GATED_DELTA_NET src[5], build_rs's recurrent-state gather: skip the GET_ROWS and
// register the gather for the GDN node, whose kernel then reads each sequence's cache row ids[seq] itself (f32, or q8_0
// dequantized as it loads) instead of the temp, which the allocator still reserved. One sequence, or several where the
// GET_ROWS carries GGML_TENSOR_FLAG_ROWS_DISJOINT: with several, a sequence's source row can be another's destination
// (a copied sequence, a set in another order), which the GET_ROWS read before any write and the kernel's blocks would
// race on; with one, or with the flag's promise that no sequence is read from a row another is stored to, the block
// that reads a region is the only one that writes it, after (llama.cpp's recurrent memory keeps the promise under
// LLAMA_GRAPH_ANY_SEQS=1, llama_memory_recurrent::relocate_disjoint; LLAMA_RS_GATHER_LEGACY=1 there leaves the flag off).
// Declined when anything else reads the temp, when a node between the two writes the cache (build_rs's extra-states
// copy relocates rows there; the GET_ROWS read them before it, the kernel would read after), when a node up to the GDN
// was allocated over ids (freed after the GET_ROWS if it was their last reader), and when the GDN takes the chunked
// prefill path (its pipeline reads a gathered s0). From PrismML-Eng/llama.cpp#220 (f32), plus a q8_0
// cache (-cts q8_0) and an f16 one (-cts f16, the one the served head runs). GGML_CUDA_GDN_STATE_GATHER_LEGACY=1 keeps
// the GET_ROWS, GGML_CUDA_GDN_F16_CACHE_LEGACY=1 an f16 cache's.
static bool ggml_cuda_try_gdn_gather_skip(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx) {
    static const bool legacy = ggml_env_switch("GGML_CUDA_GDN_STATE_GATHER_LEGACY");
    if (legacy) {
        return false;
    }

    const ggml_tensor * gr = cgraph->nodes[node_idx];
    // several sequences only where the graph's builder says none is read from a row another's state is stored to
    const bool disjoint = (gr->flags & GGML_TENSOR_FLAG_ROWS_DISJOINT) != 0;
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || (gr->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !ggml_is_contiguous(gr) || (gr->ne[1] != 1 && !disjoint) || gr->ne[2] != 1 || gr->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * cache = gr->src[0];
    const ggml_tensor * ids   = gr->src[1];
    const bool          q8    = cache->type == GGML_TYPE_Q8_0;
    if (!ggml_cuda_gdn_cache_type_fusable(cache->type) || ids->type != GGML_TYPE_I32 || cache->data == nullptr ||
            ids->data == nullptr || cache->ne[0] != gr->ne[0] || cache->nb[0] != ggml_type_size(cache->type) ||
            cache->nb[1] % ggml_type_size(cache->type) != 0 || !ggml_is_contiguous(ids) || ids->ne[0] != gr->ne[1] ||
            ggml_nelements(ids) != gr->ne[1] || ggml_node_get_use_count(cgraph, node_idx) != 1) {
        return false;
    }
    const ggml_tensor * cache_base = cache->view_src ? cache->view_src : cache;

    const ggml_tensor * cur = gr;
    for (int j = node_idx + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        // the kernel reads ids at the GDN, and the GET_ROWS it skips may have been ids' last reader (the last recurrent
        // layer's), after which the allocator hands ids' memory on: nothing up to and including the GDN may be on it
        if (!ggml_cuda_is_view_or_noop(n) && ggml_cuda_ranges_overlap(n, ids)) {
            return false;
        }
        if (n->op == GGML_OP_GATED_DELTA_NET && n->src[5] == cur) {
            const ggml_tensor * v = n->src[2];
            const int64_t       D = v->ne[0] * v->ne[0] * v->ne[1];
            if (gr->ne[0] != D || gr->ne[1] != v->ne[3] || ggml_nelements(cur) != D * v->ne[3] ||
                    (q8 && D % QK8_0 != 0) || ggml_cuda_should_use_chunked_gdn(n)) {
                return false;
            }
            ggml_cuda_gated_delta_net_gather gather;
            gather.base       = cache->data;
            gather.ids        = (const int32_t *) ids->data;
            gather.row_stride = (int64_t) (cache->nb[1] / ggml_type_size(cache->type)) * ggml_blck_size(cache->type);
            gather.type       = cache->type;
#if defined(GGML_CUDA_USE_L2_WINDOW)
            gather.l2_window  = ggml_cuda_l2_persist_window(ctx, cache);
#endif // defined(GGML_CUDA_USE_L2_WINDOW)
            ctx.gdn_gathers().set(n, gather);
            return true;
        }
        if (n->op == GGML_OP_RESHAPE && n->src[0] == cur) {
            if (ggml_node_get_use_count(cgraph, j) != 1) {
                return false;
            }
            cur = n;
            continue;
        }
        if (!ggml_cuda_is_view_or_noop(n) && ggml_nelements(n) > 0 && (n == cache_base || n->view_src == cache_base)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] == cur || (n->view_src != nullptr && n->view_src == gr)) {
                return false;
            }
        }
    }
    return false;
}

// Qwen3.5's alpha/beta pair, folded into the conv-state update matched for the SSM_CONV at conv_idx (u, which this
// fills in): the two MUL_MATs of bf16 weights on the layer's normed input that come first after the SSM_CONV (past its
// SILU, the L2_NORM it folds and views) and that ggml_cuda_mul_mat would run on mul_mat_vec_f at 256 threads, one
// launch where there were two, and one boundary fewer on the chain from the qkv group to the recurrence. The conv's
// blocks compute the rows before their dependency wait and write them after it (ssm_conv_ab_rows), so:
// - the normed input reaches them by a release/acquire handoff on the plan's slot (ggml_cuda_ssm_conv_ab_slots): the
//   writer (rms_norm_fwht, which knows the plan by its activation) or else the PQ2 group after it releases to the slot,
//   one of the two, and the conv folds the pair in only after that release;
// - the PQ2_0 group launch writing the conv's new inputs must come after that writer and before the conv (checked when
//   the group is dispatched against the plan's y_idx and conv_idx, ggml_cuda_try_fuse: every plan is registered before
//   the graph runs, and ggml-alloc gives the layers' same-shaped inputs one address, so by address alone a group would
//   match a later layer's plan too); it then lets the kernels after it launch only after its own wait
//   (ggml_cuda_ssm_conv_ab_enabled), so the writer has ended when the conv starts and the conv's blocks never wait on
//   the slot beside writer blocks still to run. Nodes between the group and the conv may launch kernels (the SSM
//   state's GET_ROWS, unless the recurrence gathers it);
// - the weights sit in a weights buffer, which no kernel writes;
// - the outputs, written when the conv runs instead of at their place, overlap nothing the conv reads or writes,
//   nothing a node from the SSM_CONV up to the pair reads or writes, and neither the input nor each other; and none
//   of those nodes writes over the input.
// Registers the plan under the SSM_CONV. CUDA only (the fold copies mul_mat_vec_f's CUDA arithmetic).
static void ggml_cuda_try_ssm_conv_ab(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int conv_idx,
        const ggml_tensor * concat, const ggml_tensor * x,
        const ggml_tensor * ids, const ggml_tensor * l2, ggml_cuda_ssm_conv_state_update & u,
        const std::vector<const ggml_tensor *> & write_ids) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, cgraph, conv_idx, concat, x, ids, l2, u, write_ids);
#else
    if (!ggml_cuda_ssm_conv_ab_enabled()) {
        return;
    }
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const int nsm       = ggml_cuda_info().devices[ctx.device].nsm;
    if (warp_size != WARP_SIZE) {
        return;
    }

    // the pair: the first computed nodes after the SSM_CONV but its SILU and the folded L2_NORM, up to 4 skipped nodes apart
    const ggml_tensor * silu = cgraph->nodes[conv_idx + 1];
    const auto skipped = [](const ggml_tensor * t) {
        return ggml_cuda_is_view_or_noop(t) || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0;
    };
    int ia = conv_idx + 2;
    while (ia < cgraph->n_nodes && (skipped(cgraph->nodes[ia]) || cgraph->nodes[ia]->op == GGML_OP_L2_NORM)) {
        ++ia;
    }
    int ib = ia + 1;
    while (ib < cgraph->n_nodes && ib - ia <= 4 && skipped(cgraph->nodes[ib])) {
        ++ib;
    }
    if (ib >= cgraph->n_nodes) {
        return;
    }
    const ggml_tensor * mm[2] = { cgraph->nodes[ia], cgraph->nodes[ib] };
    const ggml_tensor * y     = mm[0]->src[1];
    for (const ggml_tensor * m : mm) {
        const ggml_tensor * w = m->src[0];
        if (m->op != GGML_OP_MUL_MAT || !(m->flags & GGML_TENSOR_FLAG_COMPUTE) || m->src[1] != y ||
                w->type != GGML_TYPE_BF16 || w->buffer == nullptr ||
                ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                !ggml_cuda_mul_mat_runs_mmvf(m, cc, warp_size, nsm)) {
            return;
        }
    }
    if (!ggml_cuda_mmvf_pair_supports(mm[0]->src[0], mm[1]->src[0], y, mm[0], mm[1])) {
        return;
    }
    const ggml_tensor * w0     = mm[0]->src[0];
    const int64_t       n_t    = concat->ne[0] - (GGML_CUDA_SSM_CONV_UPDATE_D_CONV - 1);
    const int64_t       n_rows = w0->ne[1];
    const int64_t       n_blk  = concat->ne[1] / GGML_CUDA_SSM_CONV_UPDATE_THREADS; // the conv's blocks
    if (y->ne[1] != n_t || y->nb[0] != sizeof(float) || y->nb[1] % (2*sizeof(float)) != 0 ||
            (uintptr_t) y->data % (2*sizeof(float)) != 0 || mm[0]->ne[0] != n_rows || mm[0]->ne[1] != n_t ||
            mm[0]->nb[1] % sizeof(float) != 0 || 2*n_rows > GGML_CUDA_SSM_CONV_AB_MAX_ROWS*n_blk) {
        return;
    }
    // mul_mat_vec_f's block for these columns (launch_mul_mat_vec_f_cuda) must be the 256 threads the fold copies
    int64_t block = warp_size;
    int64_t niter = (w0->ne[0] + 2*warp_size - 1) / (2*warp_size);
    for (int64_t b = 2*warp_size; b <= 256; b += warp_size) {
        const int64_t it = (w0->ne[0] + 2*b - 1) / (2*b);
        if (it < niter) {
            niter = it;
            block = b;
        }
    }
    // The fold reads eight columns per chunk and has no tail.
    if (block != 2*GGML_CUDA_SSM_CONV_UPDATE_THREADS || w0->ne[0] % 8 != 0) {
        return;
    }

    // The graph allocator owns these outputs. Fuse only if its allocation is safe for the early writes;
    // a tensor address can be reused for a different shape when graph metadata is rebuilt.
    // The outputs are written when the conv runs; every kernel before it has completed by then.
    const ggml_tensor * conv       = cgraph->nodes[conv_idx];
    const ggml_tensor * no_touch[] = { y, x, ids, conv, silu, l2, concat };
    for (const ggml_tensor * m : mm) {
        for (const ggml_tensor * t : no_touch) {
            if (t != nullptr && ggml_cuda_ranges_overlap(m, t)) {
                return;
            }
        }
        for (const ggml_tensor * t : write_ids) {
            if (ggml_cuda_ranges_overlap(m, t)) {
                return;
            }
        }
        for (int j = conv_idx; j < ia; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (skipped(n)) {
                continue;
            }
            if (ggml_cuda_ranges_overlap(m, n)) {
                return;
            }
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (n->src[s] != nullptr && ggml_cuda_ranges_overlap(m, n->src[s])) {
                    return;
                }
            }
        }
    }
    if (ggml_cuda_ranges_overlap(mm[0], mm[1])) {
        return;
    }
    for (int j = conv_idx; j < ia; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (!skipped(n) && ggml_cuda_ranges_overlap(n, y)) {
            return;
        }
    }

    // the handoff slot, and the ticket's 16 bits for the conv's blocks (ggml_cuda_ssm_conv_ab_slots)
    ggml_cuda_ssm_conv_update_context & cu = ctx.ssm_conv_updates();
    if (cu.ab_slots >= ggml_cuda_ssm_conv_ab_slots::n || n_blk >= (1 << 16) || cu.ab_by_y.count(y) != 0) {
        return;
    }

    u.ab_w          = (const nv_bfloat16 *) w0->data;
    u.ab_y          = (const float *) y->data;
    u.ab_dst        = (float *) mm[0]->data;
    u.ab_s02        = ((const char *) mm[1]->src[0]->data - (const char *) w0->data) / (int64_t) sizeof(nv_bfloat16);
    u.ab_s2         = ((const char *) mm[1]->data - (const char *) mm[0]->data) / (int64_t) sizeof(float);
    u.ab_stride_row = w0->nb[1] / sizeof(nv_bfloat16);
    u.ab_stride_y   = y->nb[1] / sizeof(float);
    u.ab_stride_dst = mm[0]->nb[1] / sizeof(float);
    u.ab_rows       = (int) n_rows;
    u.ab_ncols      = (int) w0->ne[0];
    int y_idx = -1; // the node writing y, or -1 for a graph input, written before the graph runs
    for (int j = conv_idx - 1; j >= 0 && y_idx < 0; --j) {
        if (cgraph->nodes[j] == y) {
            y_idx = j;
        }
    }
    cu.ab_plans[conv] = { { mm[0], mm[1] }, y, x, cu.ab_slots++, 0, false, conv_idx, y_idx };
    cu.ab_by_y[y]     = conv;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

// KDA builds the SSM_CONV's weights as CONCAT(CONCAT(q, k), v) along rows of three RESHAPEd model weights, every token.
// When the SSM_CONV at conv_idx reads such a pair, let the fused conv kernel read the three weights itself (w_seg) and
// return the two CONCATs, for the caller to skip. Needs equal weight rows, nothing else reading the CONCATs.
// GGML_CUDA_SSM_CONV_W_SEGMENTS_LEGACY=1 keeps them.
static bool ggml_cuda_ssm_conv_w_segments(const ggml_cgraph * cgraph, const int conv_idx, const int64_t d_conv,
                                          ggml_cuda_ssm_conv_state_update & u, const ggml_tensor * (&concats)[2]) {
    static const bool legacy = ggml_env_switch("GGML_CUDA_SSM_CONV_W_SEGMENTS_LEGACY");
    const ggml_tensor * outer = cgraph->nodes[conv_idx]->src[1];
    if (legacy || outer->op != GGML_OP_CONCAT || ggml_get_op_params_i32(outer, 0) != 1 ||
            outer->src[0]->op != GGML_OP_CONCAT || ggml_get_op_params_i32(outer->src[0], 0) != 1) {
        return false;
    }
    const ggml_tensor * inner = outer->src[0];
    const ggml_tensor * segs[3] = { inner->src[0], inner->src[1], outer->src[1] };
    const int64_t       rows    = segs[0]->ne[1];
    for (const ggml_tensor * seg : segs) {
        const ggml_tensor * leaf = seg->view_src;
        if (seg->op != GGML_OP_RESHAPE || seg->type != GGML_TYPE_F32 || seg->data == nullptr || seg->ne[0] != d_conv ||
                seg->ne[1] != rows || seg->ne[2] != 1 || seg->ne[3] != 1 || seg->nb[0] != sizeof(float) ||
                seg->nb[1] != d_conv * sizeof(float) || leaf == nullptr || leaf->op != GGML_OP_NONE ||
                leaf->buffer == nullptr || ggml_backend_buffer_get_usage(leaf->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return false;
        }
    }
    if (outer->type != GGML_TYPE_F32 || outer->ne[1] != 3 * rows || outer->nb[1] != d_conv * sizeof(float)) {
        return false;
    }
    // the CONCATs come before the SSM_CONV; the outer is read by it alone (checked by the caller), the inner by the outer
    int found = 0;
    for (int k = conv_idx - 1; k >= 0 && found < 2; --k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n == outer || n == inner) {
            if (ggml_node_get_use_count(cgraph, k) != 1 || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                return false;
            }
            concats[found++] = n;
        }
    }
    if (found != 2) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        u.w_seg[i] = (const float *) segs[i]->data;
    }
    u.w_seg_channels = (int) rows;
    return true;
}

// build_conv_state's chain for one sequence: GET_ROWS(conv cache, ids) -> RESHAPE -> CONCAT(state, TRANSPOSE(x)) ->
// VIEW -> CPY into the cache per rollback snapshot, and the SSM_CONV reading the CONCAT. Skip the GET_ROWS, the CONCAT
// and the CPYs and register the chain for the SSM_CONV, whose kernel (ggml_cuda_ssm_conv_state_update) reads the cache
// row and x itself and writes the snapshots, one launch where there were five or more. The kernel runs at the SSM_CONV,
// later than the GET_ROWS and CPYs it stands in for, and reads x after the CONCAT (x's last reader) let the allocator
// hand x's memory on, so every node in between is checked: none may touch the cache (build_rs's extra-states copy
// relocates rows there), none may write over x, and nothing but the CPYs and the SSM_CONV may read the CONCAT. One
// sequence only, for the reason ggml_cuda_try_gdn_gather_skip gives. GGML_CUDA_SSM_CONV_STATE_UPDATE_LEGACY=1 keeps
// the chain.
static bool ggml_cuda_try_ssm_conv_state_update(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx) {
    static const bool legacy = ggml_env_switch("GGML_CUDA_SSM_CONV_STATE_UPDATE_LEGACY");
    if (legacy || !ctx.stream_context().concurrent_events.empty()) {
        return false;
    }

    const ggml_tensor * gr = cgraph->nodes[node_idx];
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || (gr->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !ggml_is_contiguous(gr) || gr->ne[1] < 1 || gr->ne[2] != 1 || gr->ne[3] != 1 ||
            ggml_node_get_use_count(cgraph, node_idx) != 1) {
        return false;
    }
    // More than one sequence: a kernel of its own (ssm_conv_state_update_seqs_f32), a warp a sequence and up to
    // GGML_CUDA_SSM_CONV_UPDATE_SEQS_N_T new tokens, with no alpha/beta fold. At 23 sequences of 3 rows the chain was 7
    // launches a KDA layer: the gather, the CONCAT, three snapshot CPYs, the conv and the q/k L2_NORM.
    // GGML_CUDA_SSM_CONV_SEQS_LEGACY=1 keeps the chain there.
    static const bool seqs_legacy = ggml_env_switch("GGML_CUDA_SSM_CONV_SEQS_LEGACY");
    const int64_t     n_seqs      = gr->ne[1];
    if (n_seqs > 1 && (seqs_legacy || n_seqs > GGML_CUDA_SSM_CONV_UPDATE_MAX_SEQS ||
            ggml_cuda_info().devices[ctx.device].warp_size != WARP_SIZE)) {
        return false;
    }
    const int64_t max_n_t = n_seqs > 1 ? GGML_CUDA_SSM_CONV_UPDATE_SEQS_N_T : GGML_CUDA_SSM_CONV_UPDATE_MAX_N_T;
    const ggml_tensor * cache = gr->src[0];
    const ggml_tensor * ids   = gr->src[1];
    if (cache->type != GGML_TYPE_F32 || cache->data == nullptr || cache->ne[0] != gr->ne[0] ||
            cache->nb[0] != sizeof(float) || cache->nb[1] % sizeof(float) != 0 || ids->type != GGML_TYPE_I32 ||
            ids->data == nullptr || !ggml_is_contiguous(ids) || ggml_nelements(ids) != n_seqs) {
        return false;
    }
    const ggml_tensor * cache_base = cache->view_src ? cache->view_src : cache;
    const auto touches_cache = [cache_base](const ggml_tensor * t) {
        return t != nullptr && (t == cache_base || t->view_src == cache_base);
    };

    constexpr int64_t d_conv = GGML_CUDA_SSM_CONV_UPDATE_D_CONV;

    ggml_cuda_ssm_conv_state_update u;
    const ggml_tensor *             state  = gr; // the gathered row, through its RESHAPEs
    const ggml_tensor *             concat = nullptr;
    int                             concat_idx = -1;
    const ggml_tensor *             x      = nullptr;
    std::vector<const ggml_tensor *> cpys;
    std::vector<const ggml_tensor *> conts;
    std::vector<const ggml_tensor *> write_ids;
    std::vector<const ggml_tensor *> over_x; // the nodes after the CONCAT whose output the allocator put over x
    for (int j = node_idx + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        // the kernel reads ids at the SSM_CONV, after the GET_ROWS it skips: as in ggml_cuda_try_gdn_gather_skip,
        // nothing up to and including the SSM_CONV may have been allocated over them
        if (!ggml_cuda_is_view_or_noop(n) && (ggml_cuda_ranges_overlap(n, ids) ||
                std::any_of(write_ids.begin(), write_ids.end(), [&](const ggml_tensor * rows) {
                    return ggml_cuda_ranges_overlap(n, rows);
                }))) {
            return false;
        }
        if (concat == nullptr) {
            if (n->op == GGML_OP_RESHAPE && n->src[0] == state) {
                if (ggml_node_get_use_count(cgraph, j) != 1) {
                    return false;
                }
                state = n;
                continue;
            }
            if (n->op == GGML_OP_CONCAT && n->src[0] == state) {
                const ggml_tensor * xt = n->src[1];
                if (ggml_get_op_params_i32(n, 0) != 0 || n->type != GGML_TYPE_F32 || !ggml_is_contiguous(n) ||
                        (n->flags & GGML_TENSOR_FLAG_OUTPUT) || n->ne[2] != n_seqs || n->ne[3] != 1 ||
                        state->ne[0] != d_conv - 1 || state->ne[1] != n->ne[1] || state->ne[2] != n_seqs ||
                        xt->op != GGML_OP_TRANSPOSE) {
                    return false;
                }
                x = xt->src[0];
                const int64_t n_t = n->ne[0] - (d_conv - 1);
                if (x->type != GGML_TYPE_F32 || x->data == nullptr || x->nb[0] != sizeof(float) ||
                        x->nb[1] % sizeof(float) != 0 || x->nb[2] % sizeof(float) != 0 || x->ne[0] != n->ne[1] ||
                        x->ne[1] != n_t || x->ne[2] != n_seqs || x->ne[3] != 1 || n_t < 1 || n_t > max_n_t ||
                        n->ne[1] % GGML_CUDA_SSM_CONV_UPDATE_THREADS != 0) {
                    return false;
                }
                concat     = n;
                concat_idx = j;
                continue;
            }
        } else {
            // Fixed rows: CONT(VIEW(concat)) followed by SET_ROWS into the cache.
            if (n->op == GGML_OP_CONT && n->src[0]->op == GGML_OP_VIEW && n->src[0]->view_src == concat) {
                static const bool rows_enabled = ggml_env_switch("GGML_CUDA_SSM_CONV_ROWS");
                if (!rows_enabled) {
                    return false;
                }
                const ggml_tensor * src = n->src[0];
                const size_t col = src->view_offs / sizeof(float);
                int src_idx = j - 1;
                while (src_idx > concat_idx && cgraph->nodes[src_idx] != src) {
                    --src_idx;
                }
                int set_idx = j + 1;
                while (set_idx < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[set_idx])) {
                    ++set_idx;
                }
                if (src_idx == concat_idx || set_idx == cgraph->n_nodes ||
                        cpys.size() != write_ids.size() || cpys.size() == GGML_CUDA_SSM_CONV_MAX_SNAPSHOTS ||
                        ggml_node_get_use_count(cgraph, src_idx) != 1 || ggml_node_get_use_count(cgraph, j) != 1 ||
                        (src->flags & GGML_TENSOR_FLAG_OUTPUT) || (n->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                        src->view_offs % sizeof(float) != 0 || src->ne[0] != d_conv - 1 ||
                        src->ne[1] != concat->ne[1] || src->ne[2] != n_seqs || src->ne[3] != 1 ||
                        src->nb[1] != concat->nb[1] || src->nb[2] != concat->nb[2] ||
                        col + (d_conv - 1) > (size_t) concat->ne[0] ||
                        n->type != GGML_TYPE_F32 || !ggml_is_contiguous(n) ||
                        n->ne[0] != cache->ne[0] || ggml_nelements(n) != cache->ne[0]*n_seqs) {
                    return false;
                }
                const ggml_tensor * set = cgraph->nodes[set_idx];
                const ggml_tensor * rows = set->src[1];
                if (set->op != GGML_OP_SET_ROWS || set->src[0] != n || (set->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                        !touches_cache(set) || set->type != GGML_TYPE_F32 || set->data != cache->data ||
                        set->ne[0] != cache->ne[0] || set->nb[1] != cache->nb[1] ||
                        rows == nullptr || rows->type != GGML_TYPE_I64 || rows->data == nullptr ||
                        !ggml_is_contiguous(rows) || ggml_nelements(rows) != n_seqs ||
                        ggml_cuda_ranges_overlap(rows, cache) || ggml_cuda_ranges_overlap(rows, n)) {
                    return false;
                }
                u.snapshot_dst[cpys.size()] = (float *) set->data;
                u.snapshot_rows[cpys.size()] = (const int64_t *) rows->data;
                u.snapshot_col[cpys.size()] = (int) col;
                cpys.push_back(set);
                conts.push_back(n);
                write_ids.push_back(rows);
                j = set_idx;
                continue;
            }
            // a rollback snapshot: CPY(VIEW(concat) at a column, the conv cache's [(d_conv - 1) * channels] row)
            if (n->op == GGML_OP_CPY && n->src[0]->op == GGML_OP_VIEW && n->src[0]->view_src == concat) {
                if (!write_ids.empty()) {
                    return false;
                }
                const ggml_tensor * src = n->src[0];
                const ggml_tensor * dst = n->src[1];
                const size_t        col = src->view_offs / sizeof(float);
                int                 src_idx = j - 1; // the VIEW node, which only this CPY may read
                while (src_idx > concat_idx && cgraph->nodes[src_idx] != src) {
                    --src_idx;
                }
                if (src_idx == concat_idx || ggml_node_get_use_count(cgraph, src_idx) != 1 ||
                        cpys.size() == GGML_CUDA_SSM_CONV_MAX_SNAPSHOTS || src->view_offs % sizeof(float) != 0 ||
                        src->ne[0] != d_conv - 1 || src->ne[1] != concat->ne[1] || src->ne[2] != n_seqs ||
                        src->nb[1] != concat->nb[1] || src->nb[2] != concat->nb[2] ||
                        col + (d_conv - 1) > (size_t) concat->ne[0] ||
                        !touches_cache(dst) || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
                        !ggml_is_contiguous(dst) || ggml_nelements(dst) != ggml_nelements(src)) {
                    return false;
                }
                // A destination is whole rows of the cache: a thread reads and writes its own channels of a row, so a
                // snapshot landing on a gathered row is written after that row was read. At more than one sequence
                // the rows are packed, as the kernel steps a sequence's destination, and no two destinations share a
                // row: a warp writes a sequence's rows, and the CPYs' order would be lost between warps.
                const ptrdiff_t dst_off = (const char *) dst->data - (const char *) cache->data;
                if (dst_off % (ptrdiff_t) cache->nb[1] != 0 ||
                        (n_seqs > 1 && cache->nb[1] != cache->ne[0] * sizeof(float))) {
                    return false;
                }
                for (const ggml_tensor * c : cpys) {
                    if (n_seqs > 1 && ggml_cuda_ranges_overlap(c->src[1], dst)) {
                        return false;
                    }
                }
                u.snapshot_dst[cpys.size()] = (float *) dst->data;
                u.snapshot_col[cpys.size()] = (int) col;
                cpys.push_back(n);
                continue;
            }
            if (n->op == GGML_OP_SSM_CONV && n->src[0] == concat) {
                const ggml_tensor * w = n->src[1];
                // the SSM_CONV reads the CONCAT; the snapshot VIEWs the rest of its readers, no other
                if (w->type != GGML_TYPE_F32 || w->ne[0] != d_conv || w->nb[0] != sizeof(float) ||
                        w->nb[1] % sizeof(float) != 0 || n->type != GGML_TYPE_F32 || n->ne[2] != n_seqs ||
                        ggml_node_get_use_count(cgraph, j) != 1 || j + 1 >= cgraph->n_nodes ||
                        cgraph->nodes[j + 1]->op != GGML_OP_UNARY ||
                        ggml_get_unary_op(cgraph->nodes[j + 1]) != GGML_UNARY_OP_SILU ||
                        cgraph->nodes[j + 1]->src[0] != n || cpys.empty() ||
                        ggml_node_get_use_count(cgraph, concat_idx) != (int) cpys.size() + 1) {
                    return false;
                }
                // the output the kernel writes (SILU fused or not) may sit exactly on x, which it reads first; any
                // other overlap would have a thread overwrite another's inputs, and none may touch ids
                const ggml_tensor * outs[] = { n, cgraph->nodes[j + 1] };
                for (const ggml_tensor * out : outs) {
                    if ((ggml_cuda_ranges_overlap(out, x) &&
                            !(out->data == x->data && out->nb[1] == x->nb[1] && out->nb[2] == x->nb[2])) ||
                            ggml_cuda_ranges_overlap(out, ids) ||
                            std::any_of(write_ids.begin(), write_ids.end(), [&](const ggml_tensor * rows) {
                                return ggml_cuda_ranges_overlap(out, rows);
                            })) {
                        return false;
                    }
                }
                const ggml_tensor * w_concats[2] = {};
                const bool          w_fused      = ggml_cuda_ssm_conv_w_segments(cgraph, j, d_conv, u, w_concats);
                for (const ggml_tensor * o : over_x) {
                    if (!w_fused || (o != w_concats[0] && o != w_concats[1])) {
                        return false;
                    }
                }

                u.cache       = (const float *) cache->data;
                u.ids         = (const int32_t *) ids->data;
                u.row_stride  = cache->nb[1] / sizeof(float);
                u.x           = (const float *) x->data;
                u.x_stride    = x->nb[1] / sizeof(float);
                u.n_seqs       = (int) n_seqs;
                u.x_seq_stride = x->nb[2] / sizeof(float);
                u.n_snapshots = (int) cpys.size();

                // Qwen3.5's joint q/k L2_NORM, the first node after the SILU that is not a view: a view of the leading
                // whole heads of its output, one row per head and token. The kernel writes it at the SSM_CONV, before
                // its place, which only views separate; it may overlap nothing the kernel reads or writes
                const ggml_tensor * silu = cgraph->nodes[j + 1];
                const ggml_tensor * l2   = nullptr;
                for (int k = j + 2; k < cgraph->n_nodes; ++k) {
                    if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                        l2 = cgraph->nodes[k]->op == GGML_OP_L2_NORM ? cgraph->nodes[k] : nullptr;
                        break;
                    }
                }
                if (l2 != nullptr) {
                    const ggml_tensor * qk    = l2->src[0];
                    const int64_t       width = GGML_CUDA_SSM_CONV_UPDATE_THREADS;
                    const bool ok = qk->op == GGML_OP_VIEW && qk->view_src == silu && qk->view_offs == 0 &&
                            qk->ne[0] == width && qk->nb[1] == width * sizeof(float) && qk->nb[2] == silu->nb[1] &&
                            qk->ne[1] * width <= concat->ne[1] && qk->ne[2] == concat->ne[0] - (d_conv - 1) &&
                            qk->ne[3] == n_seqs && (n_seqs == 1 || qk->nb[3] == silu->nb[2]) &&
                            l2->type == GGML_TYPE_F32 && ggml_is_contiguous(l2) &&
                            !(l2->flags & GGML_TENSOR_FLAG_OUTPUT) && !ggml_cuda_ranges_overlap(l2, x) &&
                            !ggml_cuda_ranges_overlap(l2, ids) && !ggml_cuda_ranges_overlap(l2, n) &&
                            !ggml_cuda_ranges_overlap(l2, silu) &&
                            std::none_of(write_ids.begin(), write_ids.end(), [&](const ggml_tensor * rows) {
                                return ggml_cuda_ranges_overlap(l2, rows);
                            });
                    if (ok) {
                        u.l2_dst   = (float *) l2->data;
                        u.l2_heads = (int) qk->ne[1];
                        memcpy(&u.l2_eps, l2->op_params, sizeof(float));
                        ctx.ssm_conv_updates().l2_norms[n] = l2;
                    }
                }

                if (n_seqs == 1) {
                    ggml_cuda_try_ssm_conv_ab(ctx, cgraph, j, concat, x, ids, ctx.ssm_conv_updates().l2_norm_of(n), u, write_ids);
                }

                auto & reg = ctx.ssm_conv_updates();
                reg.updates.emplace(n, u);
                reg.skipped.insert(concat);
                reg.skipped.insert(cpys.begin(), cpys.end());
                reg.skipped.insert(conts.begin(), conts.end());
                if (w_fused) {
                    reg.skipped.insert(w_concats, w_concats + 2);
                }
                return true;
            }
            if (!ggml_cuda_is_view_or_noop(n) && ggml_cuda_ranges_overlap(n, x)) {
                over_x.push_back(n); // only the weight CONCATs this fusion drops may
            }
        }
        if (ggml_cuda_is_view_or_noop(n)) {
            if (n->view_src == gr) {
                return false;
            }
            continue;
        }
        if (touches_cache(n)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (src != nullptr && (src == state || touches_cache(src) || (concat != nullptr && (src == concat || src->view_src == concat)))) {
                return false;
            }
        }
    }
    return false;
}

// The bytes a tensor's elements span, strides included: ggml_nbytes counts elements, which is less for a strided
// view. A repeated dimension (stride 0 with more than one element) spans what it reads once, so it adds nothing.
static size_t ggml_cuda_tensor_span(const ggml_tensor * t) {
    size_t span = ggml_type_size(t->type);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (t->ne[i] > 1) {
            span += (size_t) (t->ne[i] - 1)*t->nb[i];
        }
    }
    return span;
}

static bool ggml_cuda_spans_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_cuda_tensor_span(b) && b0 < a0 + ggml_cuda_tensor_span(a);
}

// Whether t is base or a view of it, through as many views as a graph stacks between a tensor and its reader.
// A view's source is always an older tensor, so the chain ends.
static bool ggml_cuda_tensor_views(const ggml_tensor * t, const ggml_tensor * base) {
    for (; t != nullptr; t = t->view_src) {
        if (t == base) {
            return true;
        }
    }
    return false;
}

// Match CONCAT(history, transposed new rows) -> SHORT_CONV (inkling2.cpp convolve) and record the pair under the
// SHORT_CONV (ggml_cuda_short_conv_window): the evaluator skips the CONCAT and the convolution's kernel reads the
// two sources itself and writes the joined window, which the layer's state store reads after the convolution as
// before. What goes is only the CONCAT launch. The kernel reads the two sources at the SHORT_CONV, later than
// the allocator planned their lives around the CONCAT (the taps it also reads there are the convolution's own
// sources on both paths, so their lives already reach it), so nothing between the two may be allocated over the
// sources or over the window, and nothing there may read the window the CONCAT no longer writes first. The two writes
// (the window, the output) may not alias anything the kernel reads either. Any doubt keeps the chain.
// GGML_CUDA_SHORT_CONV_WINDOW_LEGACY=1 keeps it everywhere.
static bool ggml_cuda_try_short_conv_window(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx) {
    static const bool legacy = ggml_env_switch("GGML_CUDA_SHORT_CONV_WINDOW_LEGACY");
    const ggml_tensor * conv = cgraph->nodes[node_idx];
    if (legacy || conv->op != GGML_OP_SHORT_CONV || !ctx.stream_context().concurrent_events.empty() ||
            ctx.short_conv_windows().find(conv) != nullptr || conv->data == nullptr) {
        return false;
    }
    const ggml_tensor * window = conv->src[0];
    const ggml_tensor * w      = conv->src[1];
    const ggml_tensor * d      = conv->src[2];
    const int64_t       k      = w->ne[0];
    if (window->op != GGML_OP_CONCAT || ggml_get_op_params_i32(window, 0) != 0 || window->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(window) || (window->flags & GGML_TENSOR_FLAG_OUTPUT) || window->data == nullptr ||
            (k != 3 && k != 4) || !ggml_is_contiguous(w) || w->data == nullptr ||
            (d && (d->type != GGML_TYPE_F32 || d->nb[0] != sizeof(float) || d->data == nullptr))) {
        return false;
    }
    const ggml_tensor * past = window->src[0];
    const ggml_tensor * rows = window->src[1];
    const int64_t channels = conv->ne[0];
    const int64_t n_t      = conv->ne[1];
    const int64_t n_seqs   = conv->ne[2];
    if (n_t < 1 || n_t > GGML_CUDA_SHORT_CONV_WINDOW_MAX_N_T || conv->ne[3] != 1 ||
            window->ne[0] != n_t + k - 1 || window->ne[1] != channels || window->ne[2] != n_seqs || window->ne[3] != 1) {
        return false;
    }
    const auto source_ok = [](const ggml_tensor * t, int64_t cols, int64_t channels_, int64_t n_seqs_) {
        if (t->type != GGML_TYPE_F32 || t->data == nullptr || t->ne[0] != cols || t->ne[1] != channels_ ||
                t->ne[2] != n_seqs_ || t->ne[3] != 1) {
            return false;
        }
        for (int i = 0; i < 3; ++i) {
            if (t->nb[i] % sizeof(float) != 0 || (t->ne[i] > 1 && t->nb[i] == 0)) {
                return false;
            }
        }
        return true;
    };
    if (!source_ok(past, k - 1, channels, n_seqs) || !source_ok(rows, n_t, channels, n_seqs)) {
        return false;
    }

    int concat_idx = -1;
    for (int j = node_idx - 1; j >= 0; --j) {
        if (cgraph->nodes[j] == window) {
            concat_idx = j;
            break;
        }
    }
    if (concat_idx < 0) {
        return false;
    }

    // only the two sources end their planned lives at the CONCAT: the taps are read at the SHORT_CONV on both
    // paths, so the allocator already keeps them (and their producer, which graph expansion puts between the
    // CONCAT and the convolution) clear of everything between the two
    const ggml_tensor * reads[] = { past, rows };
    // The allocator often puts the output over the new rows' storage, dead after the CONCAT: safe here when it
    // is the transposed contiguous input itself, since each thread then reads the very element it later writes,
    // in that order, and no other thread touches it. Any other overlap of a write with a source refuses.
    const bool rows_alias = conv->data == rows->data && ggml_is_contiguous(conv) &&
        (channels == 1 || rows->nb[1] == sizeof(float)) &&
        (n_t      == 1 || rows->nb[0] == (size_t) channels*sizeof(float)) &&
        (n_seqs   == 1 || rows->nb[2] == (size_t) channels*n_t*sizeof(float));
    for (int ri = 0; ri < 2; ++ri) {
        const ggml_tensor * r = reads[ri];
        const bool conv_over = ggml_cuda_spans_overlap(conv, r) && !(ri == 1 && rows_alias);
        if (ggml_cuda_spans_overlap(window, r) || conv_over) {
            return false;
        }
    }
    if (ggml_cuda_spans_overlap(conv, window)) {
        return false;
    }
    for (int j = concat_idx + 1; j < node_idx; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        // another fold's anchor writes more than its own output (its snapshots, its own joined window), and one
        // of those writes could sit over a source whose planned life ended at this CONCAT
        if (ctx.ssm_conv_updates().find(n) || ctx.short_conv_windows().find(n)) {
            return false;
        }
        for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) {
            const ggml_tensor * src = n->src[s_];
            if (ggml_cuda_tensor_views(src, window) ||
                    (src && src->data && ggml_cuda_spans_overlap(src, window))) {
                return false;
            }
        }
        if (ggml_cuda_spans_overlap(n, window)) {
            return false;
        }
        for (const ggml_tensor * r : reads) {
            if (ggml_cuda_spans_overlap(n, r)) {
                return false;
            }
        }
    }

    auto & reg = ctx.short_conv_windows();
    reg.windows.emplace(conv, ggml_cuda_short_conv_window{ past, rows, const_cast<ggml_tensor *>(window) });
    reg.skipped.insert(window);
    return true;
}

// Whether a node the evaluation reaches is folded into a later kernel and must not run: the recurrent-state gather its
// GATED_DELTA_NET reads itself, the conv-state chain's GET_ROWS (registered for its SSM_CONV), and the CONCAT and snapshot
// CPYs that chain skips. Asked for every node the graph loop reaches and for the nodes a fusion runs ahead of its own
// launch (rms_norm + FWHT), so a fold is found wherever its first node runs.
static bool ggml_cuda_node_is_folded(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx,
        bool concurrent_event_active) {
    const ggml_tensor * node = cgraph->nodes[node_idx];
    if (node->op == GGML_OP_GET_ROWS && !concurrent_event_active &&
            (ggml_cuda_try_gdn_gather_skip(ctx, cgraph, node_idx) || ggml_cuda_try_ssm_conv_state_update(ctx, cgraph, node_idx))) {
        return true;
    }
    return ctx.ssm_conv_updates().skips(node) || ctx.short_conv_windows().skips(node);
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
// Whether the recurrent kernel can write gdn's snapshots into a cache of this type here (gdn_store_state). f16 and q8_0:
// the recurrent kernel, with the scalar gate or KDA's (the chunked prefill pipeline writes f32; its stores stay). KDA
// stores its state as the scalar gate does, one column a warp, and until it was taken here glm5next under -cts f16 paid
// the f32 -> f16 cpy on every KDA layer: 262 us a token against 289 for the kernel, the 44-layer GLM-5.3 proxy on an RTX
// 5070 Ti. q8_0 besides: the kernel quantizes one block per warp-wide slice of a state column, so a 32-lane warp and a
// head width that is a multiple of 32. GGML_CUDA_GDN_Q8_CACHE_LEGACY=1 keeps a q8_0 cache on the separate store,
// GGML_CUDA_GDN_KDA_CACHE_LEGACY=1 a KDA layer's f16 or q8_0 one.
static bool ggml_cuda_gdn_store_fusable(const ggml_tensor * gdn, ggml_type type) {
    static const bool q8_legacy  = ggml_env_switch("GGML_CUDA_GDN_Q8_CACHE_LEGACY");
    static const bool kda_legacy = ggml_env_switch("GGML_CUDA_GDN_KDA_CACHE_LEGACY");
    const int64_t S_v = gdn->src[2]->ne[0];
    if (!ggml_cuda_gdn_cache_type_fusable(type)) {
        return false;
    }
    if (type != GGML_TYPE_F32 && ((kda_legacy && gdn->src[3]->ne[0] == S_v) || ggml_cuda_should_use_chunked_gdn(gdn))) {
        return false;
    }
    return type != GGML_TYPE_Q8_0 ||
        (!q8_legacy && S_v % QK8_0 == 0 && ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size == QK8_0);
}

// -sm dp: build_rs_store_local stores each written snapshot slot on its own, view -> cont -> set_rows into the sequence
// owner's cache at each sequence's row (I64 ids, the owner's cells in any order). Matched from the first cont after the
// gdn: one store per written slot, each slot once, only views and no-ops between, all into one cache. The kernel then
// writes every snapshot to its row (ggml_cuda_gated_delta_net_store_rows) and the conts and set_rows are skipped: under
// four-way -sm dp a 36-session verify made three f32 copies of 4 MiB a session per KDA layer, each quantized again, about
// 12% of the 108-row target pass. Returns the nodes to skip, 0 to keep the stores. GGML_CUDA_GDN_ROWS_STORE_LEGACY=1
// keeps them.
static int ggml_cuda_try_gdn_rows_fusion(const ggml_cgraph * cgraph, int node_idx, int first,
        ggml_cuda_gated_delta_net_fused_cache & fused) {
    static const bool legacy = ggml_env_switch("GGML_CUDA_GDN_ROWS_STORE_LEGACY");
    if (legacy) {
        return 0;
    }
    const ggml_tensor * gdn       = cgraph->nodes[node_idx];
    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * src_v->ne[1];
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0);
    const int64_t       n_written = std::min<int64_t>(n_tokens, K);
    if (n_written > GGML_CUDA_GDN_STORE_ROWS_MAX || ggml_cuda_should_use_chunked_gdn(gdn)) {
        return 0;
    }
    // slot i of the snapshot tail starts i slots after the attention scores
    const size_t tail_off   = ggml_row_size(GGML_TYPE_F32, S_v * src_v->ne[1] * n_tokens * n_seqs);
    const size_t slot_bytes = ggml_row_size(GGML_TYPE_F32, D * n_seqs);

    ggml_cuda_gated_delta_net_store_rows rows;
    std::array<const ggml_tensor *, GGML_CUDA_GDN_STORE_ROWS_MAX> snapshots{};
    const ggml_tensor * cache = nullptr; // the first store's destination: every store writes the same cache
    int found = 0;
    int last  = first;
    for (int j = first; j < cgraph->n_nodes && found < n_written; ++j) {
        const ggml_tensor * cont = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(cont)) {
            continue;
        }
        // one written slot's cont: [D, n_seqs] f32 of the slot's view, read by its set_rows alone
        const ggml_tensor * view = cont->src[0];
        if (cont->op != GGML_OP_CONT || cont->type != GGML_TYPE_F32 || (cont->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                cont->ne[0] != D || ggml_nelements(cont) != D * n_seqs || !ggml_is_contiguous(cont) ||
                ggml_node_get_use_count(cgraph, j) != 1 ||
                view->op != GGML_OP_VIEW || view->view_src != gdn || view->type != GGML_TYPE_F32 ||
                (view->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                ggml_nelements(view) != D * n_seqs || !ggml_is_contiguous(view) ||
                view->view_offs < tail_off || (view->view_offs - tail_off) % slot_bytes != 0) {
            return 0;
        }
        const size_t view_pos = ggml_hash_find(&cgraph->visited_hash_set, view);
        if (!ggml_bitset_get(cgraph->visited_hash_set.used, view_pos) || cgraph->use_counts[view_pos] != 1) {
            return 0;
        }
        const size_t slot = (view->view_offs - tail_off) / slot_bytes;
        if (slot >= (size_t) n_written || rows.slot[slot] != nullptr) {
            return 0;
        }
        // its set_rows, the next real node: the sequences' rows of this slot in the cache
        int k = j + 1;
        while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
            ++k;
        }
        if (k == cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * set = cgraph->nodes[k];
        const ggml_tensor * ids = set->src[1];
        if (set->op != GGML_OP_SET_ROWS || set->src[0] != cont || (set->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                set->data == nullptr || !ggml_cuda_gdn_cache_type_fusable(set->type) || set->ne[0] != D ||
                set->nb[0] != ggml_type_size(set->type) || set->nb[1] != ggml_row_size(set->type, D) ||
                ids->type != GGML_TYPE_I64 || ids->data == nullptr || !ggml_is_contiguous(ids) ||
                ids->ne[0] != n_seqs || ggml_nelements(ids) != n_seqs) {
            return 0;
        }
        if (cache != nullptr && (set->data != cache->data || set->type != cache->type || set->nb[1] != cache->nb[1])) {
            return 0;
        }
        cache           = set;
        rows.slot[slot] = (const int64_t *) ids->data;
        snapshots[slot] = view;
        ++found;
        last = j = k;
    }
    if (found != n_written || !ggml_cuda_gdn_store_fusable(gdn, cache->type)) {
        return 0;
    }
    // Only the matched stores may read the omitted tail; attention-only views still read the normal output.
    int uses_left = ggml_node_get_use_count(cgraph, node_idx);
    for (int j = node_idx + 1; j < cgraph->n_nodes && uses_left > 0; ++j) {
        const ggml_tensor * user = cgraph->nodes[j];
        int uses = 0;
        for (const ggml_tensor * src : user->src) { uses += src == gdn; }
        if (uses == 0) { continue; }
        uses_left -= uses;
        if (uses != 1 || user->view_src != gdn) { return 0; }
        if (user->view_offs < tail_off && ggml_nbytes(user) <= tail_off - user->view_offs) { continue; }
        if (std::find(snapshots.begin(), snapshots.end(), user) == snapshots.end()) { return 0; }
    }
    if (uses_left != 0) { return 0; }
    rows.row_stride   = (int64_t) (cache->nb[1] / ggml_type_size(cache->type)) * ggml_blck_size(cache->type);
    fused.data        = cache->data;
    fused.slot_stride = 0;
    fused.type        = cache->type;
    fused.rows        = rows;
    return last - node_idx;
}

static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op == GGML_OP_CONT) {
            return ggml_cuda_try_gdn_rows_fusion(cgraph, node_idx, j, fused_state_cpy);
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view, f32, f16 (-cts f16) or q8_0 (-cts q8_0); require nb[1] == one row
    // of D (the per-seq stride the kernel assumes) and nb[2] a whole number of blocks (the slot stride below is nb[2]
    // in elements; a remainder would be truncated and every slot after the first written shifted). ggml_cpy pins src
    // to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || !ggml_cuda_gdn_cache_type_fusable(dst->type) || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(dst->type) || dst->nb[1] != (size_t) ggml_row_size(dst->type, D) ||
        dst->nb[2] % ggml_type_size(dst->type) != 0) {
        return 0;
    }
    if (!ggml_cuda_gdn_store_fusable(gdn, dst->type)) {
        return 0;
    }

    fused_state_cpy.data        = dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / ggml_type_size(dst->type) * ggml_blck_size(dst->type)) : 0;
    fused_state_cpy.type        = dst->type;
    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_eps        = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE, or SCALE in place of the CLAMP when the sum gets an epsilon added
        //(ggml_scale_bias(sum, 1, eps): DeepSeek V4.1, Inkling 2)
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            const ggml_tensor * n = node_idx < n_nodes ? nodes[node_idx] : nullptr;
            const bool eps = op == GGML_OP_CLAMP && n && n->op == GGML_OP_SCALE && ggml_get_op_params_f32(n, 0) == 1.0f;
            if (n && (n->op == op || eps) && n->src[0] == nodes[node_idx - 1]) {
                args.norm_eps = eps;
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// A fused mul_mat_vec_q never reads src1 in the kernel that writes dst: ggml_cuda_mul_mat_vec_q first quantizes all of src1
// to a q8_1 pool buffer, in its own kernel on the same stream, so the output may overlap src1. ggml-alloc can put it there,
// the fused matmuls being src1's last readers: at decode, Ternary Bonsai 2 27B's GLU output starts at the address of its
// FFN input on 24 of 64 layers, which then ran gate, up and the GLU unfused. mul_mat_vec_f reads src1 in the kernel that
// writes dst, so its src1 stays checked (the dispatch tries it first; it takes only float src0, mul_mat_vec_q only
// quantized). GGML_CUDA_MMVQ_FUSION_SRC1_LEGACY=1 checks src1 for mul_mat_vec_q too.
static const ggml_tensor * ggml_cuda_mmvq_staged_src1(const ggml_tensor * mm) {
    static const bool legacy = ggml_env_switch("GGML_CUDA_MMVQ_FUSION_SRC1_LEGACY");
    // no gate: a gate only adds constraints to mul_mat_vec_f, so without one this errs toward keeping src1 checked. A PQ2_0
    // matmul at 1-8 columns that mul_mat_vec_q does not fuse can only fuse into the tensor-core kernel
    // (ggml_cuda_pq2_mma_fuses), which reads src1 through the same q8_1 copy.
    const bool pq2_mma = mm->op == GGML_OP_MUL_MAT && mm->src[0]->type == GGML_TYPE_PQ2_0 && mm->ne[1] <= 8;
    if (legacy || ggml_cuda_should_fuse_mul_mat_vec_f(mm, /*gate =*/ nullptr) ||
            !(ggml_cuda_should_fuse_mul_mat_vec_q(mm, /*with_gate =*/ false) || pq2_mma)) {
        return nullptr;
    }
    return mm->src[1];
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// staged_src: a src the fused op reads in full, in an earlier kernel on the same stream, before it writes any output, so
// the outputs may overlap it (see ggml_cuda_mmvq_staged_src1)
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false,
                                                 const ggml_tensor * staged_src  = nullptr) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // exception for topk-moe at one row: its one warp reads every src before it writes
    const int64_t topk_moe_rows = ggml_nrows(cgraph->nodes[node_idx]);
    if (is_topk_moe && topk_moe_rows == 1) {
        return true;
    }
    // at the rows that fit one block, its warps meet at a barrier once the logits (the first node's src) are read, so the
    // outputs may overlap the logits themselves, or gpt-oss's reshape of them; the bias is read past the barrier, so it
    // is checked (ggml_cuda_topk_moe_reads_before_writes). GGML_CUDA_TOPK_MOE_ALIAS_LEGACY=1: at one row only
    static const bool   topk_moe_alias_legacy = ggml_env_switch("GGML_CUDA_TOPK_MOE_ALIAS_LEGACY");
    const ggml_tensor * read_first            = is_topk_moe && !topk_moe_alias_legacy &&
        ggml_cuda_topk_moe_reads_before_writes(topk_moe_rows) ? cgraph->nodes[node_idx]->src[0] : nullptr;
    // the logits and a reshape of them, which share both, and nothing else: a src merely CONTAINED in the logits is a
    // strict sub-view, and the two that can be one are both read past the barrier, not before it. The bias is one (its
    // every instance here is a model weight, so GGML_OP_NONE above already skips it, and a weight shares no buffer with
    // the logits); the other is the tail of a logits tensor with ne[2] > 1, which ggml_nrows counts and the launch's
    // logits->ne[1] does not read.
    auto reads_first_whole = [&](const ggml_tensor * src) {
        return read_first != nullptr && src->buffer == read_first->buffer && src->data == read_first->data &&
            ggml_nbytes(src) == ggml_nbytes(read_first);
    };

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == staged_src || reads_first_whole(src)) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, false,
                                                        ggml_cuda_mmvq_staged_src1(ffn_up));
        }
    }

    std::initializer_list<enum ggml_op> mul_mat_id_clamp_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_CLAMP, GGML_OP_MUL_MAT_ID, GGML_OP_CLAMP, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_clamp_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_CLAMP, GGML_OP_MUL_MAT,    GGML_OP_CLAMP, GGML_OP_GLU };

    if ((is_equal(mul_mat_id_clamp_glu_ops, ops) || is_equal(mul_mat_clamp_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        // each mat-vec is followed by its clamp; the GLU's first source names which pair is the gate
        const ggml_tensor * glu        = cgraph->nodes[node_idx + 4];
        const bool          gate_first = glu->src[0] == cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_gate   = cgraph->nodes[node_idx + (gate_first ? 0 : 2)];
        const ggml_tensor * gate_clamp = cgraph->nodes[node_idx + (gate_first ? 1 : 3)];
        const ggml_tensor * ffn_up     = cgraph->nodes[node_idx + (gate_first ? 2 : 0)];
        const ggml_tensor * up_clamp   = cgraph->nodes[node_idx + (gate_first ? 3 : 1)];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, nullptr, nullptr, nullptr, nullptr, up_clamp, gate_clamp)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, false,
                                                        ggml_cuda_mmvq_staged_src1(ffn_up));
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, false,
                                                        ggml_cuda_mmvq_staged_src1(ffn_up));
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_glu_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_GLU };

    if (is_equal(rms_norm_mul_glu_ops, ops)) {
        // Qwen3.5's gated norm: silu(gate) * (rms_norm(x) * w), w one row (ggml_cuda_op_rms_norm_mul_gate_fused)
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];
        const ggml_tensor * x        = rms_norm->src[0];
        const ggml_tensor * w        = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        const ggml_tensor * gate     = glu->src[0];
        if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[1] != mul || gate == nullptr ||
            (mul->src[0] != rms_norm && mul->src[1] != rms_norm)) {
            return false;
        }
        if (x->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
            return false;
        }
        if (!ggml_are_same_shape(mul, rms_norm) || !ggml_are_same_shape(x, glu) || !ggml_are_same_shape(gate, glu) ||
            !ggml_is_contiguous(glu) || x->nb[0] != sizeof(float) || gate->nb[0] != sizeof(float) ||
            !ggml_is_contiguous(w) || ggml_nrows(w) != 1 || w->ne[0] != x->ne[0]) {
            return false;
        }
        int out_nodes[] = { node_idx + 2 };
        return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// mm, which ggml_cuda_mul_mat_runs_cublas_bf16 runs on cuBLAS in BF16, reading y: the BF16 copy of its F32 src1 (norm)
// that an earlier kernel wrote where norm's output went unwritten, the values mm would have cast from it
static void ggml_cuda_mul_mat_cublas_bf16_src1(ggml_backend_cuda_context & ctx, ggml_tensor * mm, const ggml_tensor * norm,
        nv_bfloat16 * y) {
    ggml_tensor y_bf16 = *norm;
    y_bf16.type  = GGML_TYPE_BF16;
    y_bf16.data  = y;
    y_bf16.nb[0] = ggml_type_size(GGML_TYPE_BF16);
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        y_bf16.nb[d] = y_bf16.nb[d - 1]*y_bf16.ne[d - 1];
    }
    ggml_cuda_mul_mat_cublas(ctx, mm->src[0], &y_bf16, mm);
}

// try and fuse nodes and return the number of nodes to skip
static bool ggml_cuda_can_share_mmq_id(const ggml_tensor * a, const ggml_tensor * b, const ggml_tensor * clamp) {
    if (a->op != GGML_OP_MUL_MAT_ID || b->op != GGML_OP_MUL_MAT_ID ||
            a->src[1] != b->src[1] || a->src[2] != b->src[2] ||
            memcmp(a->op_params, b->op_params, sizeof(a->op_params)) != 0) {
        return false;
    }
    const ggml_tensor * wa = a->src[0];
    const ggml_tensor * wb = b->src[0];
    const ggml_tensor * x = a->src[1];
    const ggml_tensor * ids = a->src[2];
    if (!ggml_is_quantized(wa->type) || !ggml_are_same_layout(wa, wb) ||
            !ggml_is_contiguous(wa) || !ggml_is_contiguous(wb) || wa->ne[3] != 1 ||
            x->type != GGML_TYPE_F32 || x->ne[0] != wa->ne[0] || x->ne[0] % 4 != 0 ||
            x->ne[1] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float) ||
            x->nb[1] < x->ne[0]*sizeof(float) || x->nb[1] % sizeof(float) != 0 ||
            x->nb[2] % x->nb[1] != 0 || x->nb[3] % sizeof(float) != 0 ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            ids->nb[1] % sizeof(int32_t) != 0 || ids->nb[1]/sizeof(int32_t) > INT_MAX ||
            ids->ne[0] < 2 || ids->ne[0] >= 1024 || ids->ne[1] != x->ne[2] ||
            ids->ne[2] != 1 || ids->ne[3] != 1 || x->ne[2] >= (1 << 22) ||
            a->type != GGML_TYPE_F32 || !ggml_are_same_layout(a, b) ||
            !ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
            a->ne[0] != wa->ne[1] || a->ne[1] != ids->ne[0] || a->ne[2] != x->ne[2] || a->ne[3] != 1 ||
            ggml_nelements(ids)*((a->ne[0] + 255)/256) > INT_MAX ||
            (clamp && (clamp->src[0] != a || clamp->type != a->type ||
                       !ggml_are_same_shape(clamp, a) || !ggml_is_contiguous(clamp)))) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (a->ne[2] <= get_mmvq_mmid_max_batch(wa->type, cc) ||
            !ggml_cuda_should_use_mmq(wa->type, cc, x->ne[2], wa->ne[2])) {
        return false;
    }
    const ggml_tensor * inputs[] = { wa, wb, x, ids };
    const ggml_tensor * outputs[] = { a, b, clamp };
    const auto overlaps = [](const ggml_tensor * dst, const ggml_tensor * src) {
        const uintptr_t d = (uintptr_t) dst->data;
        const uintptr_t s = (uintptr_t) src->data;
        const size_t dn = ggml_nbytes(dst);
        const size_t sn = ggml_backend_buffer_get_alloc_size(src->buffer, src);
        return d <= s ? s - d < dn : d - s < sn;
    };
    for (const ggml_tensor * src : inputs) {
        if (!src->data || !src->buffer || !ggml_backend_buffer_is_cuda(src->buffer)) { return false; }
        if ((src == wa || src == wb) &&
                ggml_backend_buffer_get_usage(src->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                src->view_src && ggml_backend_buffer_get_alloc_size(src->buffer, src) > ggml_nbytes(src)) {
            return false;
        }
    }
    for (const ggml_tensor * dst : outputs) {
        if (!dst) { continue; }
        if (!dst->data || !dst->buffer || !ggml_backend_buffer_is_cuda(dst->buffer)) { return false; }
        for (const ggml_tensor * src : inputs) {
            if (overlaps(dst, src)) { return false; }
        }
    }
    // The first clamp may run after the second matmul only if their outputs do not alias.
    return !overlaps(a, b) && (!clamp || !overlaps(b, clamp));
}

static int ggml_cuda_try_share_mmq_q8(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool legacy = ggml_env_switch("GGML_CUDA_MMQ_SHARED_Q8_LEGACY");
    const ggml_tensor * first = cgraph->nodes[i];
    if (legacy || first->op != GGML_OP_MUL_MAT || !first->src[0] || !first->src[1] || ctx.curr_stream_no != 0 ||
            !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }

    const auto supported_type = [](const ggml_type t) {
        switch (t) {
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_IQ3_S:
                return true;
            default:
                return false;
        }
    };
    if (!supported_type(first->src[0]->type)) {
        return 0;
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_tensor * x = first->src[1];
    const mmq_q8_1_ds_layout ds_layout = mmq_get_q8_1_ds_layout(first->src[0]->type);
    const auto eligible = [&](const ggml_tensor * mm) {
        if (mm->op != GGML_OP_MUL_MAT || !(mm->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                mm->src[1] != x || !mm->src[0] || ggml_get_op_params_i32(mm, 1) != 0 ||
                !supported_type(mm->src[0]->type) || mmq_get_q8_1_ds_layout(mm->src[0]->type) != ds_layout ||
                x->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(mm->src[0]) || !ggml_is_contiguous(x) || !ggml_is_contiguous(mm) ||
                ggml_cuda_should_use_mmvq(mm->src[0]->type, cc, x->ne[1]) ||
                ggml_cuda_should_use_mmq_few(mm->src[0], x, nullptr, cc) ||
                !ggml_cuda_should_use_mmq(mm->src[0]->type, cc, x->ne[1], 0)) {
            return false;
        }
        const ggml_tensor * tensors[] = { mm->src[0], x, mm };
        for (const ggml_tensor * t : tensors) {
            if (!t->data || !t->buffer || !ggml_backend_buffer_is_cuda(t->buffer)) {
                return false;
            }
        }
        const ggml_tensor * w = mm->src[0];
        return !(w->view_src && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                 ggml_backend_buffer_get_alloc_size(w->buffer, w) != ggml_nbytes(w));
    };

    const auto glu_fuses_pair = [&](const int pos) {
        if (pos + 2 >= cgraph->n_nodes || cgraph->nodes[pos + 2]->op != GGML_OP_GLU) {
            return false;
        }
        const ggml_tensor * a   = cgraph->nodes[pos];
        const ggml_tensor * b   = cgraph->nodes[pos + 1];
        const ggml_tensor * glu = cgraph->nodes[pos + 2];
        if (!((glu->src[0] == a && glu->src[1] == b) || (glu->src[0] == b && glu->src[1] == a))) {
            return false;
        }
        return ggml_cuda_can_fuse(cgraph, pos, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {}) &&
            ggml_cuda_should_fuse_mul_mat_q(glu->src[1], glu->src[0], glu);
    };

    constexpr int max_readers = 6;
    const ggml_op ops[max_readers] = {
        GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT,
        GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT,
    };
    const int outputs[max_readers] = { i, i + 1, i + 2, i + 3, i + 4, i + 5 };
    int count = 0;
    size_t q8_bytes = 0;
    while (count < max_readers && i + count < cgraph->n_nodes &&
            eligible(cgraph->nodes[i + count]) && !glu_fuses_pair(i + count)) {
        const ggml_tensor * mm = cgraph->nodes[i + count++];
        // Row-tail kernels can need different padding for the same input.
        q8_bytes = std::max(q8_bytes, ggml_cuda_mul_mat_q_q8_size(mm->src[0], x));
    }
    if (count < 2 || !ggml_can_fuse_subgraph(cgraph, i, count, ops, outputs, count)) {
        return 0;
    }

    const auto overlaps = [](const ggml_tensor * dst, const ggml_tensor * src) {
        const uintptr_t d = (uintptr_t) dst->data;
        const uintptr_t s = (uintptr_t) src->data;
        const size_t dn = ggml_nbytes(dst);
        const size_t sn = ggml_backend_buffer_get_alloc_size(src->buffer, src);
        return d <= s ? s - d < dn : d - s < sn;
    };
    for (int a = 0; a < count; ++a) {
        const ggml_tensor * dst = cgraph->nodes[i + a];
        if (overlaps(dst, x)) { return 0; }
        for (int b = 0; b < count; ++b) {
            const ggml_tensor * other = cgraph->nodes[i + b];
            if (overlaps(dst, other->src[0]) || (a != b && overlaps(dst, other))) { return 0; }
        }
    }

    // Scratch lives through every reader's enqueue; the MMQ arithmetic is unchanged.
    ggml_cuda_pool_alloc<char> q8(ctx.pool(), q8_bytes);
    for (int j = 0; j < count; ++j) {
        ggml_tensor * mm = cgraph->nodes[i + j];
        ggml_cuda_mul_mat_q(ctx, mm->src[0], x, nullptr, mm, nullptr, nullptr, nullptr, q8.get(), j == 0);
    }
    return count - 1;
}

// ===== C3: Inkling 2's routed-expert chain, one launch a piece (fuse-moe.cu; plan 17 section C, group 3) =====
// GGML_CUDA_MOE_FUSE opts in. The vector path keeps the arithmetic of the launches it replaces.

static bool ggml_cuda_moe_fuse_ff(int64_t n_ff, int64_t n_tokens) {
    return n_ff == 2304 || (n_tokens > MMVQ_MMID_CEILING && (n_ff == 512 || n_ff == 768));
}

// One set of scratch serves all layers. Only the vector path needs q8_1 and sorted routes.
static void ggml_cuda_moe_fuse_plan(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph,
        std::vector<std::unique_ptr<ggml_cuda_pool_alloc<char>>> & allocs) {
    static const bool enabled = ggml_env_switch("GGML_CUDA_MOE_FUSE");
    ctx.moe_fuse = ggml_cuda_moe_fuse_scratch{};
    if (!enabled) {
        return;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int max_tokens = cc == GGML_CUDA_CC_BLACKWELL && ggml_cuda_highest_compiled_arch(cc) == cc ?
        std::max(MMVQ_MMID_CEILING, ggml_cuda_mmq_tma_max_tokens()) : MMVQ_MMID_CEILING;
    const ggml_tensor * gate_up    = nullptr;
    const ggml_tensor * glu        = nullptr;
    const ggml_tensor * banks_node = nullptr;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_MOE_EXPERT_BANKS && node->src[0] != nullptr &&
                node->src[4] != nullptr && node->src[5] != nullptr) {
            const ggml_tensor * w   = node->src[0];
            const ggml_tensor * ids = node->src[5];
            if (w->ne[0] == 4608 && w->ne[1] == 1024 && w->ne[2] == 384 &&
                    w->type == GGML_TYPE_Q3_K && node->src[4]->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32) {
                banks_node = node;
                break;
            }
            continue;
        }
        if (i + 3 >= cgraph->n_nodes) {
            continue;
        }
        if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] == nullptr || node->src[1] == nullptr || node->src[2] == nullptr) {
            continue;
        }
        const ggml_tensor * w = node->src[0];
        const ggml_tensor * ids = node->src[2];
        const int64_t rows = ids->ne[1];
        if (w->ne[0] != 4608 || w->ne[1] % 2 || !ggml_cuda_moe_fuse_ff(w->ne[1]/2, rows) ||
                (w->ne[2] != 96 && w->ne[2] != 384) ||
                (rows > MMVQ_MMID_CEILING ? w->type != GGML_TYPE_Q3_K :
                    (w->type != GGML_TYPE_Q3_K && w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K)) ||
                node->src[1]->type != GGML_TYPE_F32 || node->src[2]->type != GGML_TYPE_I32) {
            continue;
        }
        const ggml_tensor * v0 = cgraph->nodes[i + 1];
        const ggml_tensor * v1 = cgraph->nodes[i + 2];
        const ggml_tensor * g  = cgraph->nodes[i + 3];
        if (v0->op != GGML_OP_VIEW || v0->view_src != node || v1->op != GGML_OP_VIEW || v1->view_src != node ||
                g->op != GGML_OP_GLU || ggml_get_glu_op(g) != GGML_GLU_OP_SITU ||
                ggml_get_op_params_i32(g, 1) != 0 || g->src[0] != v0 || g->src[1] != v1 ||
                g->ne[0] != w->ne[1]/2 || g->ne[1] != node->src[2]->ne[0] || g->ne[2] != node->src[2]->ne[1]) {
            continue;
        }
        gate_up = node;
        glu     = g;
        break;
    }
    if (banks_node != nullptr) {
        const int64_t n_tokens = banks_node->src[5]->ne[1];
        const int64_t n_used   = banks_node->src[5]->ne[0];
        if (n_tokens < 1 || n_tokens > max_tokens || n_used < 1 || n_used > 8) {
            return;
        }
        auto flag = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), sizeof(unsigned int));
        ctx.moe_fuse.flag     = (unsigned int *) flag->get();
        ctx.moe_fuse.n_tokens = n_tokens;
        ctx.moe_fuse.n_used   = n_used;
        CUDA_CHECK(cudaMemsetAsync(ctx.moe_fuse.flag, 0, sizeof(unsigned int), ctx.stream()));
        allocs.push_back(std::move(flag));
        return;
    }
    if (gate_up == nullptr) {
        return;
    }
    const int64_t n_tokens = gate_up->src[2]->ne[1];
    const int64_t n_used   = gate_up->src[2]->ne[0];
    if (n_tokens < 1 || n_tokens > max_tokens || n_used < 1 || n_used > 8) {
        return;
    }
    if (n_tokens <= MMVQ_MMID_CEILING) {
        const int64_t q8_cur_bytes = n_tokens*GGML_PAD(gate_up->src[1]->ne[0], MATRIX_ROW_PADDING)*sizeof(block_q8_1)/QK8_1;
        const int64_t q8_glu_bytes = n_used*n_tokens*GGML_PAD(glu->ne[0], MATRIX_ROW_PADDING)*sizeof(block_q8_1)/QK8_1;
        auto q8_cur = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), q8_cur_bytes);
        auto q8_glu = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), q8_glu_bytes);
        auto routes = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), n_tokens*n_used*sizeof(int32_t));
        ctx.moe_fuse.q8_cur = q8_cur->get();
        ctx.moe_fuse.q8_glu = (block_q8_1 *) q8_glu->get();
        ctx.moe_fuse.routes = (int32_t *) routes->get();
        allocs.push_back(std::move(q8_cur));
        allocs.push_back(std::move(q8_glu));
        allocs.push_back(std::move(routes));
    }
    auto local_ids = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), n_tokens*n_used*sizeof(int32_t));
    auto flag      = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), sizeof(unsigned int));
    ctx.moe_fuse.local_ids = (int32_t *) local_ids->get();
    ctx.moe_fuse.flag      = (unsigned int *) flag->get();
    ctx.moe_fuse.n_tokens  = n_tokens;
    ctx.moe_fuse.n_used    = n_used;
    CUDA_CHECK(cudaMemsetAsync(ctx.moe_fuse.flag, 0, sizeof(unsigned int), ctx.stream()));
    allocs.push_back(std::move(local_ids));
    allocs.push_back(std::move(flag));
}

// The router product, the top-k selection, the sorted routes and the quantized expert input as one launch. The node loop
// asks at every node; only the router's F32 product whose top-k group follows can match.
static int ggml_cuda_try_moe_chain(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool enabled = ggml_env_switch("GGML_CUDA_MOE_FUSE");
    static const bool legacy  = ggml_env_switch("GGML_CUDA_ROUTE_MATVEC_TOPK_LEGACY");
    ggml_cuda_moe_fuse_scratch & scratch = ctx.moe_fuse;
    if (!enabled || legacy || scratch.flag == nullptr) {
        return 0;
    }
    // the router product it replaces must be f32_cols (f32-few.cu), whose summation order it keeps; with the switch off
    // the dispatch runs cuBLAS over the same product, which sums in another order
    static const bool f32_few = ggml_env_switch("GGML_CUDA_F32_FEW");
    if (!f32_few) {
        return 0;
    }
    ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL_MAT || node->src[0] == nullptr || node->src[1] == nullptr) {
        return 0;
    }
    const ggml_tensor * router = node->src[0];
    const ggml_tensor * cur    = node->src[1];
    if (node->type != GGML_TYPE_F32 || router->type != GGML_TYPE_F32 || cur->type != GGML_TYPE_F32 ||
            node->ne[0] != 384 || node->ne[1] < 1 || node->ne[2] != 1 || node->ne[3] != 1 ||
            router->ne[0] != 4608 || router->ne[1] != 384 || cur->ne[0] != 4608 ||
            ((uintptr_t) router->data & 15) != 0 || ((uintptr_t) cur->data & 15) != 0 ||
            cur->nb[0] != sizeof(float) || !ggml_is_contiguous(cur) || !ggml_is_contiguous(node) ||
            ggml_nrows(cur) != node->ne[1] || scratch.n_tokens != node->ne[1]) {
        return 0;
    }
    if (i + 1 >= cgraph->n_nodes || cgraph->nodes[i + 1]->src[0] != node) {
        return 0;
    }

    ggml_cuda_topk_moe_args args;
    if (!ggml_cuda_topk_moe_fusion(cgraph, i + 1, args) || !args.sigmoid || !args.prob_bias || !args.norm ||
            args.n_groups != 0 || args.delayed_softmax || args.sqrt_softplus || args.softmax) {
        return 0;
    }

    // the group's spans, as the top-k-moe block counts them
    std::vector<ggml_op> ops;
    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD });
    ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_eps ? GGML_OP_SCALE : GGML_OP_CLAMP,
                            GGML_OP_DIV, GGML_OP_RESHAPE });
    if (args.scale) {
        ops.push_back(GGML_OP_SCALE);
    }
    const int start = i + 1;
    const int group = (int) ops.size();
    if (start + group > cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor *       ids     = cgraph->nodes[start + 4]; // the argsort's kept view
    ggml_tensor *       weights = cgraph->nodes[start + group - 1];
    const ggml_tensor * bias    = cgraph->nodes[start + 2]->src[1];
    const ggml_tensor * clamp   = cgraph->nodes[start + 8];
    const ggml_tensor * scale   = args.scale ? cgraph->nodes[start + group - 1] : nullptr;
    const int out_nodes[] = { start + 4, start + group - 1 };
    if (bias == nullptr || bias->type != GGML_TYPE_F32 || bias->ne[0] != 384 || ggml_nrows(bias) != 1 ||
            !ggml_is_contiguous(bias) || ids->type != GGML_TYPE_I32 || weights->type != GGML_TYPE_F32 ||
            ids->ne[0] != scratch.n_used || ids->ne[1] != scratch.n_tokens || ids->nb[0] != sizeof(int32_t) ||
            weights->ne[0] != 1 || weights->ne[1] != scratch.n_used || weights->ne[2] != scratch.n_tokens ||
            weights->nb[0] != sizeof(float) || weights->nb[1] != sizeof(float) ||
            weights->nb[2] != (size_t) ids->ne[0]*sizeof(float) ||
            !ggml_can_fuse_subgraph(cgraph, start, group, ops.data(), out_nodes, 2) ||
            !ggml_cuda_should_use_topk_moe(cgraph->nodes[start], node, weights, ids) ||
            !ggml_cuda_check_fusion_memory_ranges(cgraph, start, group, out_nodes, 2, /*is_topk_moe=*/true)) {
        return 0;
    }

    // the gate/up product (or unified expert-banks op) after the group gives the card's share of the experts
    const ggml_tensor * mm = nullptr;
    for (int j = start + group; j < std::min(start + group + 8, cgraph->n_nodes); ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_MOE_EXPERT_BANKS && t->src[5] == ids && t->src[0] != nullptr && t->src[4] != nullptr &&
                t->src[0]->ne[0] == 4608 && t->src[0]->ne[1] == 1024 && t->src[0]->ne[2] == 384) {
            mm = t;
            break;
        }
        if (t->op == GGML_OP_MUL_MAT_ID && t->src[2] == ids && t->src[0] != nullptr && t->src[0]->ne[0] == 4608 &&
                t->src[0]->ne[1] % 2 == 0 && ggml_cuda_moe_fuse_ff(t->src[0]->ne[1]/2, scratch.n_tokens)) {
            mm = t;
            break;
        }
    }
    const bool is_banks = mm != nullptr && mm->op == GGML_OP_MOE_EXPERT_BANKS;
    const ggml_tensor * expert_cur = mm != nullptr ? (is_banks ? mm->src[4] : mm->src[1]) : nullptr;
    if (mm == nullptr || expert_cur == nullptr) {
        return 0;
    }
    // The router can read a signed basis, but the experts must read the original rows.
    if (expert_cur->data != cur->data &&
            (cur->op != GGML_OP_MUL || cur->src[0] == nullptr || cur->src[0]->data != expert_cur->data ||
             expert_cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(expert_cur) ||
             expert_cur->ne[0] != cur->ne[0] || ggml_nrows(expert_cur) != ggml_nrows(cur))) {
        return 0;
    }
    if (ggml_cuda_spans_overlap(expert_cur, ids) || ggml_cuda_spans_overlap(expert_cur, weights) ||
            ggml_cuda_spans_overlap(expert_cur, node) || ggml_cuda_spans_overlap(cur, node)) {
        return 0;
    }
    if (ggml_cuda_spans_overlap(cur, ids) || ggml_cuda_spans_overlap(cur, weights)) {
        // All blocks read the projection before the last block writes the routes.
        const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, cur);
        if (cur->data == expert_cur->data || (cur->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                pos >= cgraph->visited_hash_set.size || !ggml_bitset_get(cgraph->visited_hash_set.used, pos) ||
                cgraph->use_counts[pos] != 1) {
            return 0;
        }
    }
    const int32_t first = (!is_banks && ggml_get_op_params_i32(mm, 2) > 0) ? ggml_get_op_params_i32(mm, 1) : 0;
    const int32_t count = (int32_t) mm->src[0]->ne[2];

    const float scale_val = scale != nullptr ? ggml_get_op_params_f32(scale, 0) : 1.0f;
    const bool  norm_eps  = clamp->op == GGML_OP_SCALE;
    const float clamp_val = ggml_get_op_params_f32(clamp, norm_eps ? 1 : 0);

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_tensor * mw = mm->src[0];
    if (is_banks) {
        if (scratch.n_tokens > MMVQ_MMID_CEILING &&
                !(cc == GGML_CUDA_CC_BLACKWELL && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_BLACKWELL &&
                  scratch.n_tokens <= ggml_cuda_mmq_tma_max_tokens())) {
            return 0;
        }
        ggml_cuda_op_moe_router_chain(ctx, router, cur, expert_cur, bias, node, ids, weights,
            nullptr, nullptr, scratch.flag, first, count, clamp_val, scale_val, norm_eps, nullptr, true);
        scratch.q8_cur_src      = nullptr;
        scratch.routes_ids      = nullptr;
        scratch.local_ids_src   = nullptr;
        scratch.down_local_ids  = nullptr;
        scratch.tma_chain       = false;
        scratch.q8_glu_src      = nullptr;
        scratch.tma_glu         = false;
        return group;
    }
    const bool tma_chain_ok = cc == GGML_CUDA_CC_BLACKWELL &&
        ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_BLACKWELL &&
        mw->type == GGML_TYPE_Q3_K && count >= 2 && mw->ne[3] == 1 &&
        ggml_is_contiguous(mw) && ((uintptr_t) mw->data % 16) == 0 &&
        scratch.n_tokens >= 2 && scratch.n_tokens <= ggml_cuda_mmq_tma_max_tokens();
    if (scratch.n_tokens > MMVQ_MMID_CEILING &&
            (!tma_chain_ok || ggml_mul_mat_id_expert_stride(mm) != 1)) {
        return 0;
    }
    const bool skip_vec_prep = tma_chain_ok || scratch.n_tokens < 2;

    ggml_cuda_op_moe_router_chain(ctx, router, cur, expert_cur, bias, node, ids, weights,
        skip_vec_prep ? nullptr : scratch.routes,
        skip_vec_prep ? nullptr : (block_q8_1 *) scratch.q8_cur,
        scratch.flag, first, count, clamp_val, scale_val, norm_eps,
        scratch.n_tokens >= 2 ? scratch.local_ids : nullptr, skip_vec_prep);
    scratch.q8_cur_src      = expert_cur->data;
    scratch.routes_ids      = (const int32_t *) ids->data;
    scratch.local_ids_src   = (scratch.n_tokens >= 2 && scratch.local_ids != nullptr) ? (const int32_t *) ids->data : nullptr;
    scratch.down_local_ids  = nullptr;
    scratch.local_ids_first = first;
    scratch.local_ids_count = count;
    scratch.tma_chain       = skip_vec_prep;
    scratch.q8_glu_src      = nullptr;
    scratch.tma_glu         = false;
    return group;
}

// The merged gate/up product and the SITU over its halves as one launch: the product's node, the two views and the GLU.
static int ggml_cuda_try_moe_gate_up_situ(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool enabled = ggml_env_switch("GGML_CUDA_MOE_FUSE");
    ggml_cuda_moe_fuse_scratch & scratch = ctx.moe_fuse;
    if (!enabled || scratch.q8_cur_src == nullptr) {
        return 0;
    }
    ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL_MAT_ID) {
        return 0;
    }
    const void *    q8_cur_src    = scratch.q8_cur_src;
    const int32_t * routes_ids    = scratch.routes_ids;
    const int32_t * local_ids_src = scratch.local_ids_src;
    const bool      tma_chain     = scratch.tma_chain;
    scratch.q8_cur_src     = nullptr;
    scratch.routes_ids     = nullptr;
    scratch.local_ids_src  = nullptr;
    scratch.down_local_ids = nullptr;
    scratch.tma_chain      = false;
    if (node->src[0] == nullptr || node->src[1] == nullptr || node->src[2] == nullptr) {
        return 0;
    }
    const ggml_tensor * w   = node->src[0];
    const ggml_tensor * x   = node->src[1];
    const ggml_tensor * ids = node->src[2];
    if (w->ne[0] != 4608 || w->ne[1] % 2 || !ggml_cuda_moe_fuse_ff(w->ne[1]/2, ids->ne[1]) ||
            (w->ne[2] != 96 && w->ne[2] != 384) ||
            (w->type != GGML_TYPE_Q3_K && w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K) ||
            x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || ids->type != GGML_TYPE_I32 ||
            q8_cur_src != x->data || routes_ids != (const int32_t *) ids->data) {
        return 0;
    }
    if (i + 3 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * gate_view = cgraph->nodes[i + 1];
    ggml_tensor * up_view   = cgraph->nodes[i + 2];
    ggml_tensor * glu       = cgraph->nodes[i + 3];
    const int64_t n_ff = w->ne[1]/2;
    if (gate_view->op != GGML_OP_VIEW || gate_view->view_src != node || gate_view->view_offs != 0 ||
            up_view->op != GGML_OP_VIEW || up_view->view_src != node || up_view->view_offs != (size_t) (n_ff*sizeof(float)) ||
            glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SITU ||
            ggml_get_op_params_i32(glu, 1) != 0 || glu->src[0] != gate_view || glu->src[1] != up_view ||
            glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
            glu->ne[0] != n_ff || glu->ne[1] != ids->ne[0] || glu->ne[2] != ids->ne[1] || glu->ne[3] != 1) {
        return 0;
    }
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_GLU };
    const int out_nodes[] = { i + 3 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 4, ops, out_nodes, 1) ||
            !ggml_cuda_check_fusion_memory_ranges(cgraph, i, 4, out_nodes, 1, /*is_topk_moe=*/false, x)) {
        return 0;
    }

    // only where the launch it replaces is mul_mat_vec_q_moe itself (or Blackwell TMA when GGML_CUDA_MMQ_TMA=1)
    const int64_t n_tokens = ids->ne[1];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool tma_ok = cc == GGML_CUDA_CC_BLACKWELL && w->type == GGML_TYPE_Q3_K &&
        n_tokens >= 2 && n_tokens <= ggml_cuda_mmq_tma_max_tokens();
    const bool vector_ref = scratch.q8_cur != nullptr && !tma_chain && n_tokens >= 2 &&
        (ggml_get_op_params_i32(node, 2) > 0 ? n_tokens <= get_mmvq_mmid_max_batch(w->type, cc) :
         !ggml_cuda_should_use_mmq_few(w, x, ids, cc) && n_tokens <= MMVQ_MMID_CEILING &&
         n_tokens <= get_mmvq_mmid_max_batch(w->type, cc));
    if (!vector_ref && !tma_ok) {
        return 0;
    }

    const int32_t first = ggml_get_op_params_i32(node, 2) > 0 ? ggml_get_op_params_i32(node, 1) : 0;
    const int32_t count = (int32_t) w->ne[2];
    const float beta = ggml_get_op_params_f32(glu, 2);
    const float lb   = ggml_get_op_params_f32(glu, 3);
    const int32_t * pre_lids = (local_ids_src == (const int32_t *) ids->data &&
        first == scratch.local_ids_first && count == scratch.local_ids_count) ? scratch.local_ids : nullptr;

    const ggml_tensor * next_mm = (i + 4 < cgraph->n_nodes) ? cgraph->nodes[i + 4] : nullptr;
    const int32_t next_first = (next_mm != nullptr && ggml_get_op_params_i32(next_mm, 2) > 0) ?
        ggml_get_op_params_i32(next_mm, 1) : 0;
    const bool glu_sole_tma_down = (glu->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ggml_node_get_use_count(cgraph, i + 3) == 1 &&
        next_mm != nullptr && next_mm->op == GGML_OP_MUL_MAT_ID &&
        next_mm->type == GGML_TYPE_F32 && ggml_is_contiguous(next_mm) &&
        next_mm->src[0] != nullptr && (next_mm->src[0]->type == GGML_TYPE_Q4_K || next_mm->src[0]->type == GGML_TYPE_Q5_K) &&
        next_mm->src[0]->ne[0] == n_ff && next_mm->src[0]->ne[1] == 4608 &&
        next_mm->src[0]->ne[2] == count && next_mm->src[0]->ne[3] == 1 &&
        ggml_is_contiguous(next_mm->src[0]) && ((uintptr_t) next_mm->src[0]->data % 16) == 0 &&
        next_mm->src[1] == glu && next_mm->src[2] == ids && next_first == first &&
        ggml_mul_mat_id_expert_stride(next_mm) == ggml_mul_mat_id_expert_stride(node);

    if (tma_ok && ggml_cuda_mmq_tma_gate_up_situ(ctx, w, x, ids, glu, first, count, beta, lb, pre_lids, !glu_sole_tma_down)) {
        scratch.q8_glu_src     = glu->data;
        scratch.tma_glu        = true;
        scratch.down_local_ids = pre_lids != nullptr ? (const int32_t *) ids->data : nullptr;
        return 3;
    }
    if (!vector_ref) {
        return 0;
    }

    static const bool sort_experts  = ggml_env_switch("GGML_CUDA_MMVQ_EXPERT_SORT_23");
    static const int  sort_rows_min = ggml_env_int("GGML_CUDA_MMVQ_EXPERT_SORT_ROWS_MIN");
    static const int  sort_rows_max = ggml_env_int("GGML_CUDA_MMVQ_EXPERT_SORT_ROWS_MAX");
    // the same shape rule as the dispatch's sorted path (inkling_experts in mmvq.cu): the card's Q3_K gate/up
    const bool sorted = sort_experts && n_tokens >= sort_rows_min && n_tokens <= sort_rows_max && ids->ne[0] == 8 &&
        cc == GGML_CUDA_CC_BLACKWELL && w->ne[2] == 96 &&
        (w->type == GGML_TYPE_Q3_K || w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K);

    ggml_cuda_op_moe_gate_up_situ(ctx, w, x, ids, glu, (const block_q8_1 *) scratch.q8_cur, scratch.q8_glu,
        scratch.routes, first, count, beta, lb, sorted);
    scratch.q8_glu_src     = glu->data;
    scratch.tma_glu        = false;
    scratch.down_local_ids = pre_lids != nullptr ? (const int32_t *) ids->data : nullptr;
    return 3;
}

// The down product and the weighted sum of the eight experts as one launch: the product, the MUL by the router weights,
// the eight views of its output and the seven adds. The sum runs in the slot order of k_moe_weighted_sum.
static int ggml_cuda_try_moe_experts_weighted_sum(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool enabled = ggml_env_switch("GGML_CUDA_MOE_FUSE");
    ggml_cuda_moe_fuse_scratch & scratch = ctx.moe_fuse;
    if (!enabled || scratch.q8_glu_src == nullptr) {
        return 0;
    }
    ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL_MAT_ID) {
        return 0;
    }
    const void *    q8_glu_src     = scratch.q8_glu_src;
    const bool      tma_glu        = scratch.tma_glu;
    const int32_t * down_local_ids = scratch.down_local_ids;
    scratch.q8_glu_src     = nullptr;
    scratch.tma_glu        = false;
    scratch.down_local_ids = nullptr;
    if (node->src[0] == nullptr || node->src[1] == nullptr || node->src[2] == nullptr) {
        return 0;
    }
    const ggml_tensor * w   = node->src[0];
    const ggml_tensor * x   = node->src[1];
    const ggml_tensor * ids = node->src[2];
    if (!ggml_cuda_moe_fuse_ff(w->ne[0], ids->ne[1]) || w->ne[1] != 4608 ||
            (w->ne[2] != 96 && w->ne[2] != 384) ||
            (w->type != GGML_TYPE_Q3_K && w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K) ||
            x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || ids->type != GGML_TYPE_I32 ||
            ids->nb[0] != sizeof(int32_t) || q8_glu_src != x->data ||
            ids->ne[0] != 8 || ids->ne[0] != scratch.n_used || ids->ne[1] != scratch.n_tokens ||
            ids->ne[2] != 1 || ids->ne[3] != 1 ||
            x->ne[0] != w->ne[0] || x->ne[1] != ids->ne[0] || x->ne[2] != ids->ne[1] || x->ne[3] != 1 ||
            node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) ||
            node->ne[0] != w->ne[1] || node->ne[1] != ids->ne[0] || node->ne[2] != ids->ne[1] || node->ne[3] != 1) {
        return 0;
    }
    if (i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * mul = cgraph->nodes[i + 1];
    if (mul->op != GGML_OP_MUL || (mul->src[0] != node && mul->src[1] != node) ||
            mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, node)) {
        return 0;
    }
    const ggml_tensor * wsum = mul->src[0] == node ? mul->src[1] : mul->src[0];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];

    // only where the launch it replaces is mul_mat_vec_q_moe itself (or Blackwell TMA when GGML_CUDA_MMQ_TMA=1)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool tma_ok = cc == GGML_CUDA_CC_BLACKWELL &&
        (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K) &&
        n_tokens >= 2 && n_tokens <= ggml_cuda_mmq_tma_max_tokens();
    const bool vector_ref = scratch.q8_glu != nullptr && n_tokens >= 2 &&
        (ggml_get_op_params_i32(node, 2) > 0 ? n_tokens <= get_mmvq_mmid_max_batch(w->type, cc) :
         !ggml_cuda_should_use_mmq_few(w, x, ids, cc) && n_tokens <= MMVQ_MMID_CEILING &&
         n_tokens <= get_mmvq_mmid_max_batch(w->type, cc));
    if (!vector_ref && !tma_ok) {
        return 0;
    }
    if (wsum == nullptr || wsum->type != GGML_TYPE_F32 || wsum->ne[0] != 1 || wsum->ne[1] != n_used ||
            wsum->ne[2] != n_tokens || wsum->ne[3] != 1 ||
            wsum->nb[0] != sizeof(float) || wsum->nb[1] != sizeof(float)) {
        return 0;
    }

    std::vector<ggml_op> ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL };
    int j = i + 2;
    for (int64_t s = 0; s < n_used; ++s, ++j) {
        const ggml_tensor * v = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
        if (v == nullptr || v->op != GGML_OP_VIEW || v->view_src != mul || v->view_offs != (size_t) (s*mul->nb[1]) ||
                v->type != GGML_TYPE_F32 || v->ne[0] != node->ne[0] || v->ne[1] != n_tokens || ggml_nrows(v) != n_tokens ||
                v->nb[0] != sizeof(float) || v->nb[1] != mul->nb[2]) {
            return 0;
        }
        ops.push_back(GGML_OP_VIEW);
    }
    for (int64_t s = 1; s < n_used; ++s, ++j) {
        const ggml_tensor * a    = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
        const ggml_tensor * prev = s == 1 ? cgraph->nodes[i + 2] : cgraph->nodes[j - 1];
        if (a == nullptr || a->op != GGML_OP_ADD || a->type != GGML_TYPE_F32 ||
                a->src[0] != prev || a->src[1] != cgraph->nodes[i + 2 + s] ||
                !ggml_is_contiguous(a) || a->ne[0] != node->ne[0] || a->ne[1] != n_tokens || ggml_nrows(a) != n_tokens) {
            return 0;
        }
        ops.push_back(GGML_OP_ADD);
    }
    ggml_tensor * out = cgraph->nodes[j - 1];
    const int out_nodes[] = { j - 1 };
    if (out->type != GGML_TYPE_F32 || out->ne[0] != node->ne[0] || out->ne[1] != n_tokens ||
            !ggml_is_contiguous(out) || !ggml_can_fuse_subgraph(cgraph, i, (int) ops.size(), ops.data(), out_nodes, 1) ||
            !ggml_cuda_check_fusion_memory_ranges(cgraph, i, (int) ops.size(), out_nodes, 1, /*is_topk_moe=*/false, x)) {
        return 0;
    }

    const int32_t first = ggml_get_op_params_i32(node, 2) > 0 ? ggml_get_op_params_i32(node, 1) : 0;
    const int32_t count = (int32_t) w->ne[2];
    const int32_t stride = ggml_mul_mat_id_expert_stride(node);
    const int32_t * pre_lids = (down_local_ids == (const int32_t *) ids->data && stride == 1 &&
        first == scratch.local_ids_first && count == scratch.local_ids_count) ? scratch.local_ids : nullptr;

    if (tma_ok && ggml_cuda_mmq_tma_down_weighted_sum(ctx, w, x, ids, wsum, out, first, count, pre_lids, stride)) {
        return j - 1 - i;
    }
    if (!vector_ref) {
        return 0;
    }
    if (tma_glu) {
        const int64_t glu_pad = GGML_PAD(x->ne[0], MATRIX_ROW_PADDING);
        quantize_row_q8_1_cuda((const float *) x->data, scratch.q8_glu, x->ne[0], x->nb[1]/sizeof(float),
            x->nb[2]/sizeof(float), x->nb[3]/sizeof(float), glu_pad, n_used, n_tokens, 1, ctx.stream());
    }

    ggml_cuda_op_moe_experts_weighted_sum(ctx, w, x, ids, wsum, scratch.q8_glu, out, first, count);
    return j - 1 - i;
}

static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, bool allow_mmq_pair) {

    if (ggml_cuda_fusion_disabled()) {
        return 0;
    }
    static const bool dual_rms_q8_enabled = [] {
        const char * env = getenv("GGML_CUDA_GB10_DUAL_RMS_Q8");
        return !env || std::atoi(env) != 0;
    }();

    ggml_tensor * node = cgraph->nodes[i];

    // Inkling 2's routed-expert chain, one launch a piece (fuse-moe.cu; off behind GGML_CUDA_MOE_FUSE). Its buffers are
    // filled once an evaluation, and one stream keeps the chain's launches in the graph's order.
    if (allow_mmq_pair && node->op == GGML_OP_MUL_MAT) {
        const int chain = ggml_cuda_try_moe_chain(*cuda_ctx, cgraph, i);
        if (chain > 0) {
            return chain;
        }
    }
    if (allow_mmq_pair && node->op == GGML_OP_MUL_MAT_ID) {
        const int gate_up = ggml_cuda_try_moe_gate_up_situ(*cuda_ctx, cgraph, i);
        if (gate_up > 0) {
            return gate_up;
        }
        const int down = ggml_cuda_try_moe_experts_weighted_sum(*cuda_ctx, cgraph, i);
        if (down > 0) {
            return down;
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID) {
        const bool partitioned = ggml_get_op_params_i32(node, 2) > 0;
        if (partitioned) {
            for (const bool clamped : {false, true}) {
                const bool matches = clamped
                    ? !ggml_env_switch("GGML_CUDA_GLU_LIMIT_FUSE_LEGACY") && ggml_cuda_can_fuse(cgraph, i, {GGML_OP_MUL_MAT_ID, GGML_OP_CLAMP, GGML_OP_MUL_MAT_ID, GGML_OP_CLAMP, GGML_OP_GLU}, {})
                    : ggml_cuda_can_fuse(cgraph, i, {GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU}, {});
                if (!matches) { continue; }
                ggml_tensor * glu = cgraph->nodes[i + (clamped ? 4 : 2)];
                ggml_tensor * gate = clamped ? glu->src[0]->src[0] : glu->src[0];
                ggml_tensor * up = clamped ? glu->src[1]->src[0] : glu->src[1];
                if (gate->op != GGML_OP_MUL_MAT_ID || up->op != GGML_OP_MUL_MAT_ID ||
                        gate->src[1] != up->src[1] || gate->src[2] != up->src[2] ||
                        ggml_get_op_params_i32(gate, 1) != ggml_get_op_params_i32(up, 1) ||
                        ggml_get_op_params_i32(gate, 2) != ggml_get_op_params_i32(up, 2) ||
                        !ggml_are_same_shape(gate->src[0], up->src[0]) ||
                        !ggml_cuda_should_fuse_mul_mat_vec_q(up, true, gate->src[0])) { continue; }
                ggml_cuda_mm_fusion_args_host fusion{};
                fusion.gate = gate->src[0];
                // without the clamps the limit is the GLU op's own (upstream's ggml_swiglu_clamp keeps it in op param
                // 3, which is 0 for a plain GLU)
                ggml_cuda_set_glu_fusion(fusion, glu);
                if (clamped) {
                    fusion.glu_limit = ggml_cuda_glu_limit(glu->src[0], glu->src[1]);
                }
                ggml_cuda_mul_mat_id_partition(*cuda_ctx, up, glu, &fusion);
                return clamped ? 4 : 2;
            }
        }
        if (allow_mmq_pair && i + 1 < cgraph->n_nodes) {
            ggml_tensor * clamp = cgraph->nodes[i + 1]->op == GGML_OP_CLAMP ? cgraph->nodes[i + 1] : nullptr;
            const int next = i + (clamp ? 2 : 1);
            const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, clamp ? GGML_OP_CLAMP : GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID };
            const int outputs[] = { i, i + 1, i + 2 };
            const int count = clamp ? 3 : 2;
            if (next < cgraph->n_nodes &&
                    ggml_can_fuse_subgraph(cgraph, i, count, ops, outputs, count) &&
                    ggml_cuda_can_share_mmq_id(node, cgraph->nodes[next], clamp)) {
                // All scratch belongs to this pair and is released after both readers are enqueued.
                ggml_tensor * paired = cgraph->nodes[next];
                if (partitioned) {
                    ggml_cuda_mul_mat_id_partition(*cuda_ctx, node, node, nullptr, paired);
                } else {
                    ggml_cuda_mul_mat_q_id_pair(*cuda_ctx, node->src[0], paired->src[0],
                                               node->src[1], node->src[2], node, paired);
                }
                if (clamp) { ggml_cuda_op_clamp(*cuda_ctx, clamp); }
                return next - i;
            }
        }
        if (partitioned) { return 0; }
    }

    if (allow_mmq_pair) {
        const int skipped = ggml_cuda_try_share_mmq_q8(*cuda_ctx, cgraph, i);
        if (skipped) { return skipped; }
    }

    // GB10 prefill: apply SWIGLU while quantizing the activation consumed by the
    // following low-bit down projection. This avoids materializing and rereading
    // the GLU output and removes one launch per transformer block.
    if (node->op == GGML_OP_GLU && i + 1 < cgraph->n_nodes) {
        ggml_tensor * mm = cgraph->nodes[i + 1];
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        const ggml_op ops[] = { GGML_OP_GLU, GGML_OP_MUL_MAT };
        const int out_nodes[] = { i + 1 };
        if (cc == GGML_CUDA_CC_GB10 && mm->op == GGML_OP_MUL_MAT && mm->src[1] == node &&
                node->src[0] && node->src[1] && node->src[0]->type == GGML_TYPE_F32 &&
                node->src[1]->type == GGML_TYPE_F32 && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU &&
                ggml_get_op_params_i32(node, 1) == 0 && ggml_are_same_shape(node->src[0], node->src[1]) &&
                ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node->src[1]) &&
                mm->src[1]->ne[1] >= 32 &&
                ggml_cuda_should_use_mmq(mm->src[0]->type, cc, mm->src[1]->ne[1], 0) &&
                ggml_can_fuse_subgraph(cgraph, i, 2, ops, out_nodes, 1) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_nodes, 1)) {
            ggml_cuda_mul_mat_q(*cuda_ctx, mm->src[0], node->src[1], nullptr, mm, node->src[0]);
            return 1;
        }
    }

    // Post-attention normalization feeds adjacent gate and up projections.
    // Quantize the normalized residual once and reuse it for both MMQs.
    if (node->op == GGML_OP_ADD && i + 4 < cgraph->n_nodes) {
        ggml_tensor * rms_norm = cgraph->nodes[i + 1];
        ggml_tensor * mul = cgraph->nodes[i + 2];
        ggml_tensor * mm_a = cgraph->nodes[i + 3];
        ggml_tensor * mm_b = cgraph->nodes[i + 4];
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        const ggml_op ops[] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
        const int out_nodes[] = { i, i + 3, i + 4 };
        if (dual_rms_q8_enabled && cc == GGML_CUDA_CC_GB10 && rms_norm->op == GGML_OP_RMS_NORM &&
                mul->op == GGML_OP_MUL && mm_a->op == GGML_OP_MUL_MAT && mm_b->op == GGML_OP_MUL_MAT &&
                mm_a->src[1] == mul && mm_b->src[1] == mul &&
                (mul->src[0] == rms_norm || mul->src[1] == rms_norm) && rms_norm->src[0] == node &&
                node->src[0] && node->src[1] && node->type == GGML_TYPE_F32 &&
                node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
                rms_norm->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(node->src[0], node->src[1]) && ggml_are_same_shape(node, rms_norm) &&
                ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node->src[1]) &&
                ggml_is_contiguous(node) && ggml_is_contiguous(rms_norm) && ggml_is_contiguous(mul) &&
                mul->ne[1] >= 32 && mm_a->src[0]->type == mm_b->src[0]->type &&
                (mm_a->src[0]->type == GGML_TYPE_Q1_0 ||
                 mm_a->src[0]->type == GGML_TYPE_Q2_0 ||
                 mm_a->src[0]->type == GGML_TYPE_PQ2_0) &&
                ggml_cuda_should_use_mmq(mm_a->src[0]->type, cc, mul->ne[1], 0) &&
                ggml_cuda_should_use_mmq(mm_b->src[0]->type, cc, mul->ne[1], 0) &&
                ggml_can_fuse_subgraph(cgraph, i, 5, ops, out_nodes, 3) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 5, out_nodes, 3)) {
            const ggml_tensor * weight = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
            if (weight && weight->type == GGML_TYPE_F32 && ggml_is_contiguous(weight) &&
                    weight->ne[0] == node->ne[0] && ggml_nrows(weight) == 1) {
                ggml_cuda_pool_alloc<float> row_scale(cuda_ctx->pool(), ggml_nrows(node));
                ggml_cuda_op_add_rms_norm_scale_fused(*cuda_ctx, node, rms_norm, row_scale.get());
                ggml_cuda_mul_mat_q_fused_two(*cuda_ctx, mm_a->src[0], mm_b->src[0], node,
                                               mm_a, mm_b, weight, row_scale.get());
                return 4;
            }
        }
    }

    // Preserve the residual sum for later graph consumers while normalizing it
    // in the same launch. This removes a full read of the residual tensor.
    if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes) {
        ggml_tensor * rms_norm = cgraph->nodes[i + 1];
        ggml_tensor * mul = cgraph->nodes[i + 2];
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        const ggml_op ops[] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
        const int out_nodes[] = { i, i + 2 };
        if (cc == GGML_CUDA_CC_GB10 && rms_norm->op == GGML_OP_RMS_NORM &&
                mul->op == GGML_OP_MUL && (mul->src[0] == rms_norm || mul->src[1] == rms_norm) &&
                rms_norm->src[0] == node && node->src[0] && node->src[1] &&
                node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
                node->src[1]->type == GGML_TYPE_F32 && rms_norm->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(node->src[0], node->src[1]) &&
                ggml_are_same_shape(node, rms_norm) && ggml_is_contiguous(node->src[0]) &&
                ggml_is_contiguous(node->src[1]) && ggml_is_contiguous(node) &&
                ggml_is_contiguous(rms_norm) && ggml_is_contiguous(mul) &&
                ggml_can_fuse_subgraph(cgraph, i, 3, ops, out_nodes, 2) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_nodes, 2)) {
            const ggml_tensor * weight = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
            if (weight && weight->type == GGML_TYPE_F32 && ggml_is_contiguous(weight) &&
                    weight->ne[0] == node->ne[0] && ggml_nrows(weight) == 1) {
                ggml_cuda_op_add_rms_norm_fused(*cuda_ctx, node, rms_norm, mul);
                return 2;
            }
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1], /*with_gate =*/ true)) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    // routed experts' weighted sum as build_moe_ffn writes it: MUL(experts, weights), each slot's view of it, and the
    // views added in slot order, in one launch (ggml_cuda_op_moe_weighted_sum) where the MUL and the fused ADDs took two.
    // GGML_CUDA_MOE_WSUM_LEGACY=1: the two.
    // Upstream v1.0.0 fuses the same nodes (ggml_cuda_op_moe_weighted_reduction, below), in a kernel whose products and
    // sums the compiler contracts into FMAs. This shape stays with the launch above, which rounds each product and each
    // sum as the nodes do, so a graph gives the same bits fused or not, and under the switch it stays the two launches
    bool moe_wsum_shape = false;
    static const bool moe_wsum_legacy = ggml_env_switch("GGML_CUDA_MOE_WSUM_LEGACY");
    if (node->op == GGML_OP_MUL && node->ne[1] >= 2 && 2*node->ne[1] < 32 && i + 2*node->ne[1] <= cgraph->n_nodes) {
        const int           n_used  = (int) node->ne[1];
        const int           n_ops   = 2*n_used; // the MUL, n_used views, n_used - 1 ADDs
        const ggml_tensor * experts = node->src[0];
        const ggml_tensor * weights = node->src[1];
        bool ok = node->type == GGML_TYPE_F32 && experts->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(node, experts) && node->ne[3] == 1 && weights->ne[0] == 1 &&
            weights->ne[1] == n_used && weights->ne[2] == node->ne[2] && weights->ne[3] == 1 &&
            experts->nb[0] == sizeof(float) && ggml_is_contiguous(node);
        // slot s's view: [n_embd, n_tokens] at s*nb[1], its rows nb[2] apart
        for (int s = 0; ok && s < n_used; ++s) {
            const ggml_tensor * v = cgraph->nodes[i + 1 + s];
            ok = v->op == GGML_OP_VIEW && v->src[0] == node && v->view_offs == s*node->nb[1] &&
                v->ne[0] == node->ne[0] && v->ne[1] == node->ne[2] && v->ne[2] == 1 && v->nb[1] == node->nb[2];
        }
        // ADD(v0, v1), then ADD(the sum so far, v_s)
        for (int s = 1; ok && s < n_used; ++s) {
            const ggml_tensor * a    = cgraph->nodes[i + n_used + s];
            const ggml_tensor * prev = s == 1 ? cgraph->nodes[i + 1] : cgraph->nodes[i + n_used + s - 1];
            ok = a->op == GGML_OP_ADD && a->type == GGML_TYPE_F32 && a->src[0] == prev &&
                a->src[1] == cgraph->nodes[i + 1 + s] && a->nb[0] == sizeof(float);
        }
        moe_wsum_shape = ok;
        if (ok && !moe_wsum_legacy) {
            ggml_op ops[32];
            ops[0] = GGML_OP_MUL;
            std::fill(ops + 1, ops + 1 + n_used, GGML_OP_VIEW);
            std::fill(ops + 1 + n_used, ops + n_ops, GGML_OP_ADD);
            const int out = i + n_ops - 1;
            if (ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, &out, 1) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, &out, 1)) {
                ggml_cuda_op_moe_weighted_sum(*cuda_ctx, experts, weights, cgraph->nodes[out]);
                return n_ops - 1;
            }
        }
    }

    // upstream v1.0.0's weighted reduction, for what the shape above is not: (experts * expert_scale) * weights, the
    // operands the other way round, a batch in the fourth dimension
    if (node->op == GGML_OP_MUL && !moe_wsum_shape) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_eps ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    // Rank-1 LoRA at decode, as build_lora_mm emits it: MUL_MAT(a, x) -> MUL_MAT(b, .) -> SCALE ->
    // ADD(res, .). One launch computes res + scale * dot(a, x) * b (lora-rank1.cu).
    // GGML_CUDA_LORA_RANK1_FUSE=0 restores the four separate launches for A/B.
    static const bool lora_rank1_fuse_enabled = [] {
        const char * env = getenv("GGML_CUDA_LORA_RANK1_FUSE");
        return !env || std::atoi(env) != 0;
    }();
    if (lora_rank1_fuse_enabled && node->op == GGML_OP_MUL_MAT && i + 3 < cgraph->n_nodes &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_ADD }, { i + 3 })) {
        const ggml_tensor * mm_a  = cgraph->nodes[i];
        const ggml_tensor * mm_b  = cgraph->nodes[i + 1];
        const ggml_tensor * scale = cgraph->nodes[i + 2];
        ggml_tensor *       add   = cgraph->nodes[i + 3];

        const ggml_tensor * a   = mm_a->src[0];
        const ggml_tensor * x   = mm_a->src[1];
        const ggml_tensor * b   = mm_b->src[0];
        const ggml_tensor * res = add->src[0];

        float scale_v = 0.0f;
        float bias_v  = 0.0f;
        memcpy(&scale_v, (const float *) scale->op_params + 0, sizeof(float));
        memcpy(&bias_v,  (const float *) scale->op_params + 1, sizeof(float));

        const bool pattern_ok = mm_b->src[1] == mm_a && scale->src[0] == mm_b && add->src[1] == scale &&
            a && x && b && res && bias_v == 0.0f &&
            a->ne[1] == 1 && ggml_nrows(a) == 1 &&                     // rank 1
            ggml_nrows(x) == 1 && ggml_nelements(mm_a) == 1 &&         // one token
            b->ne[0] == 1 && ggml_nrows(res) == 1 &&
            ggml_are_same_shape(res, add);

        // The allocator routinely places the ADD in place over `res` (both die here); the kernel is
        // elementwise in n, so that alias is fine. The inputs it reads across the whole row (a, x, b)
        // must not alias the destination.
        const auto overlaps_dst = [&](const ggml_tensor * t) {
            const int64_t t_start = (int64_t) t->data;
            const int64_t t_end   = t_start + ggml_nbytes(t);
            const int64_t d_start = (int64_t) add->data;
            const int64_t d_end   = d_start + ggml_nbytes(add);
            return t_start < d_end && d_start < t_end;
        };
        if (pattern_ok && !overlaps_dst(a) && !overlaps_dst(x) && !overlaps_dst(b) &&
                ggml_cuda_op_lora_rank1_fused(*cuda_ctx, a, x, b, scale_v, res, add)) {
            return 3;
        }
    }

    // CONT of a view + reshape + the sign flip, reshape and FWHT-hint matmul below (the grouped head order qwen35's Gated
    // DeltaNet output takes for ssm_out): the transform reads its input through the view, so the copy is not made.
    // GGML_CUDA_FWHT_VIEW_LEGACY=1 makes the copy first.
    static const bool fwht_view_legacy = ggml_env_switch("GGML_CUDA_FWHT_VIEW_LEGACY");
    if (!fwht_view_legacy && ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT }, { i + 4 })) {
        const ggml_tensor * cont  = cgraph->nodes[i];
        const ggml_tensor * mul   = cgraph->nodes[i + 2];
        ggml_tensor *       mm    = cgraph->nodes[i + 4];
        const ggml_tensor * signs = mul->src[1];
        const int out_nodes[] = { i + 4 };

        const bool pattern_ok = ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
            cgraph->nodes[i + 1]->src[0] == cont && mul->src[0] == cgraph->nodes[i + 1] &&
            cgraph->nodes[i + 3]->src[0] == mul && mm->src[1] == cgraph->nodes[i + 3] &&
            cont->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && ggml_is_contiguous(cont) &&
            signs->ne[1] == 1 && signs->ne[2] == 1 && signs->ne[3] == 1 && signs->ne[0] == mul->ne[0] &&
            ggml_nelements(mul) == ggml_nelements(cont);

        if (pattern_ok && ggml_cuda_check_fusion_memory_ranges(cgraph, i, 5, out_nodes, 1) &&
                ggml_cuda_op_fwht_view(*cuda_ctx, cont->src[0], signs, mm)) {
            return 4;
        }
    }

    // Hadamard sign flip + reshape + FWHT-hint matmul: multiply the sign
    // vector during the transform's load instead of a separate full pass
    if (ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT }, { i + 2 })) {
        const ggml_tensor * mul     = cgraph->nodes[i];
        const ggml_tensor * reshape = cgraph->nodes[i + 1];
        ggml_tensor *       mm      = cgraph->nodes[i + 2];

        const ggml_tensor * x     = mul->src[0];
        const ggml_tensor * signs = mul->src[1];

        const bool pattern_ok = ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
            mm->src[1] == reshape && reshape->src[0] == mul &&
            signs->ne[1] == 1 && signs->ne[2] == 1 && signs->ne[3] == 1 &&
            signs->type == GGML_TYPE_F32 &&
            (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) &&
            // ggml_mul keeps src0's type, so an F16 x gives an F16 mul
            mul->type == x->type &&
            ggml_is_contiguous(x) && ggml_is_contiguous(signs) &&
            signs->ne[0] == x->ne[0] && signs->ne[0] % mm->src[0]->ne[0] == 0;

        if (pattern_ok && ggml_cuda_op_fwht_signed(*cuda_ctx, x, signs, mm)) {
            return 2;
        }
    }

    // Inkling 2 Mini's attention-prep fusions (the decode profile's candidates C1..E1): Q's clip, its tau mul and
    // Hadamard rotation in one launch (C1), K's and V's convolution epilogues through to their rotations (C2/C3),
    // the relative-position rows' clip and bias table (D1), and the conv-state store's window joins and cache write
    // (E1). GGML_CUDA_ATTN_PREP_*_LEGACY=1 restores any of them as separate launches.
    static const bool attn_prep_q_legacy     = ggml_env_switch("GGML_CUDA_ATTN_PREP_Q_LEGACY");
    static const bool attn_prep_rel_legacy   = ggml_env_switch("GGML_CUDA_ATTN_PREP_REL_LEGACY");
    static const bool attn_prep_kv_legacy    = ggml_env_switch("GGML_CUDA_ATTN_PREP_KV_LEGACY");
    static const bool attn_prep_store_legacy = ggml_env_switch("GGML_CUDA_ATTN_PREP_STATE_STORE_LEGACY");
    if ((!attn_prep_q_legacy || !attn_prep_rel_legacy || !attn_prep_kv_legacy || !attn_prep_store_legacy) &&
            cuda_ctx->stream_context().concurrent_events.empty() && cuda_ctx->curr_stream_no == 0) {

        // C1 and D1: NORM_CLIP -> MUL(tau)? -> reshape?/MUL_MAT. The scale must be present, which keeps K's own
        // null-scale clip (fused into C2 when it fits) out of both; Q's product is its rotation itself behind a
        // reshape, the rel rows' their bias table straight from the clip or the tau.
        if ((node->op == GGML_OP_NORM_CLIP && node->src[1]) && (!attn_prep_q_legacy || !attn_prep_rel_legacy)) {
            for (int with_tau = 0; with_tau < 2; ++with_tau) {
                const int off_mul = with_tau ? 1 : 0;
                if (i + off_mul >= cgraph->n_nodes) {
                    break;
                }
                ggml_tensor * mul_n = with_tau ? cgraph->nodes[i + 1] : nullptr;
                if (!(mul_n == nullptr ||
                        (mul_n->op == GGML_OP_MUL && (mul_n->src[0] == node || mul_n->src[1] == node)))) {
                    continue;
                }
                for (int with_resh = 0; with_resh < 2; ++with_resh) {
                    const int cnt = 1 + off_mul + with_resh + 1;
                    if (i + cnt > cgraph->n_nodes) {
                        break;
                    }
                    const ggml_tensor * pre = mul_n ? mul_n : node;
                    ggml_tensor * mid = with_resh ? cgraph->nodes[i + off_mul + 1] : nullptr;
                    bool ok = !mid || (mid->op == GGML_OP_RESHAPE && mid->src[0] == pre);
                    ggml_tensor * mm = ok ? cgraph->nodes[i + cnt - 1] : nullptr;
                    ok = ok && mm && mm->op == GGML_OP_MUL_MAT && mm->src[1] == (mid ? mid : pre);
                    // Q's matmul is the rotation itself; D1's multiplies the rel bias weight
                    const bool fwht = ok && ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD;
                    if (fwht && (!mm->src[0] || mm->src[0]->ne[0] != mm->src[0]->ne[1] ||
                            mm->src[0]->ne[2] != 1 || mm->src[0]->ne[3] != 1 ||
                            mm->src[0]->ne[0] != node->ne[0] || mm->ne[0] != node->ne[0] ||
                            (node->ne[0] != 16 && node->ne[0] != 64 && node->ne[0] != 128))) {
                        continue;
                    }
                    if (!ok || (fwht ? attn_prep_q_legacy : attn_prep_rel_legacy)) {
                        continue;
                    }

                    std::vector<enum ggml_op> ops(cnt, GGML_OP_NORM_CLIP);
                    if (with_tau) { ops[1] = GGML_OP_MUL; }
                    if (with_resh) { ops[cnt - 2] = GGML_OP_RESHAPE; }
                    ops[cnt - 1] = GGML_OP_MUL_MAT;
                    const int outs[] = { i + cnt - 1 };
                    if (!ggml_can_fuse_subgraph(cgraph, i, cnt, ops.data(), outs, 1) ||
                            !ggml_cuda_check_fusion_memory_ranges(cgraph, i, cnt, outs, 1)) {
                        continue;
                    }
                    bool launched = false;
                    if (fwht) {
                        launched = ggml_cuda_op_attn_prep_clip_fwht(*cuda_ctx, node, mul_n, mm);
                    } else {
                        launched = ggml_cuda_op_attn_prep_rel_table(*cuda_ctx, node, mul_n, mm);
                    }
                    if (launched) {
                        return cnt - 1;
                    }
                }
            }
            // C1 without Hadamard (F16 global layers): NORM_CLIP(scale) -> MUL(tau).
            if (!attn_prep_q_legacy && i + 1 < cgraph->n_nodes) {
                ggml_tensor * mul_n = cgraph->nodes[i + 1];
                if (mul_n->op == GGML_OP_MUL && (mul_n->src[0] == node || mul_n->src[1] == node)) {
                    const int outs[] = { i + 1 };
                    if (ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_NORM_CLIP, GGML_OP_MUL }, { i + 1 }) &&
                            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, outs, 1) &&
                            ggml_cuda_op_attn_prep_clip_fwht(*cuda_ctx, node, mul_n, mul_n, /*do_fwht=*/false)) {
                        return 1;
                    }
                }
            }
        }

        // C2/C3: SHORT_CONV -> RESHAPE([ch, t]) -> RESHAPE([hd, nk, t]) -> NORM_CLIP(null scale)/RMS_NORM
        // optionally followed by RESHAPE -> MUL_MAT(hadamard hint) and KV SET_ROWS (+ hot_kv SET_ROWS).
        static const bool attn_prep_kv_sr_legacy = ggml_env_switch("GGML_CUDA_ATTN_PREP_KV_SET_ROWS_LEGACY");
        if (!attn_prep_kv_legacy && node->op == GGML_OP_SHORT_CONV && i + 3 < cgraph->n_nodes &&
                node->src[0] && node->src[0]->type == GGML_TYPE_F32) {
            ggml_tensor * r1 = cgraph->nodes[i + 1];
            ggml_tensor * r2 = cgraph->nodes[i + 2];
            ggml_tensor * nn = cgraph->nodes[i + 3];

            const bool clip_path = nn->op == GGML_OP_NORM_CLIP && nn->src[1] == nullptr;
            bool base_ok = (clip_path || nn->op == GGML_OP_RMS_NORM) &&
                r1->op == GGML_OP_RESHAPE && r1->src[0] == node &&
                r2->op == GGML_OP_RESHAPE && r2->src[0] == r1 &&
                nn->src[0] == r2 &&
                r1->ne[0] == node->ne[0] && ggml_nelements(r1) == ggml_nelements(node) &&
                node->ne[0] == r2->ne[0]*r2->ne[1] && ggml_nelements(r2) == ggml_nelements(node);

            const auto * win = base_ok ? cuda_ctx->short_conv_windows().find(node) : nullptr;
            auto win_ok = [&](const ggml_tensor * out_t) -> bool {
                if (!win) {
                    return true;
                }
                for (const ggml_tensor * srd : { win->past, win->rows }) {
                    if (ggml_cuda_spans_overlap(win->window, srd) || ggml_cuda_spans_overlap(out_t, srd)) {
                        return false;
                    }
                }
                return !ggml_cuda_spans_overlap(win->window, out_t);
            };
            auto match_kv_sr = [&](int start_pos, ggml_tensor * base_t, bool hot,
                                   ggml_tensor *& sr_out, int & sr_idx_out, int & r_idx_out) -> bool {
                sr_out     = nullptr;
                sr_idx_out = -1;
                r_idx_out  = -1;
                if (start_pos + 1 >= cgraph->n_nodes) {
                    return false;
                }
                ggml_tensor * v = cgraph->nodes[start_pos];
                if ((v->op != GGML_OP_VIEW && v->op != GGML_OP_RESHAPE) || v->src[0] != base_t || v->view_offs != 0) {
                    return false;
                }
                ggml_tensor * cand = cgraph->nodes[start_pos + 1];
                int cand_idx       = start_pos + 1;
                int cand_r_idx     = -1;
                if (cand->op == GGML_OP_RESHAPE) {
                    if (start_pos + 2 >= cgraph->n_nodes || ggml_node_get_use_count(cgraph, start_pos + 1) != 1) {
                        return false;
                    }
                    ggml_tensor * sr2 = cgraph->nodes[start_pos + 2];
                    if (sr2->op != GGML_OP_SET_ROWS || sr2->src[0] != v || sr2->src[2] != cand) {
                        return false;
                    }
                    cand_r_idx = start_pos + 1;
                    cand       = sr2;
                    cand_idx   = start_pos + 2;
                } else if (cand->op != GGML_OP_SET_ROWS || cand->src[0] != v) {
                    return false;
                }
                if (hot ? cand->type != GGML_TYPE_F16
                        : (cand->type != GGML_TYPE_F16 && cand->type != GGML_TYPE_Q8_0)) {
                    return false;
                }
                if (!win_ok(cand) || ggml_cuda_spans_overlap(cand, node->src[0]) ||
                        (cand->src[1] && ggml_cuda_spans_overlap(cand, cand->src[1]))) {
                    return false;
                }
                sr_out     = cand;
                sr_idx_out = cand_idx;
                r_idx_out  = cand_r_idx;
                return true;
            };
            auto try_fuse_kv_sr = [&](ggml_tensor * out_t, bool do_fwht, ggml_tensor * cur_t, int pos) -> int {
                if (attn_prep_kv_sr_legacy) {
                    return 0;
                }
                ggml_tensor * sr  = nullptr;
                int           isr = -1;
                int           ir  = -1;
                if (!match_kv_sr(pos, cur_t, /*hot=*/false, sr, isr, ir)) {
                    return 0;
                }
                ggml_tensor * hsr  = nullptr;
                int           ihsr = -1;
                int           ihr  = -1;
                const bool has_hot = match_kv_sr(isr + 1, cur_t, /*hot=*/true, hsr, ihsr, ihr) &&
                    !ggml_cuda_spans_overlap(sr, hsr);
                for (int with_hot = has_hot ? 1 : 0; with_hot >= 0; --with_hot) {
                    ggml_tensor * use_hsr = with_hot ? hsr : nullptr;
                    const int     end_idx = with_hot ? ihsr : isr;
                    const int     cnt     = end_idx - i + 1;
                    if (cnt > 31) {
                        continue;
                    }
                    std::vector<ggml_op> ops(cnt);
                    for (int k2 = 0; k2 < cnt; ++k2) {
                        ops[k2] = cgraph->nodes[i + k2]->op;
                    }
                    int outs[4];
                    int n_outs = 0;
                    if (ir >= 0) {
                        outs[n_outs++] = ir;
                    }
                    outs[n_outs++] = isr;
                    if (with_hot) {
                        if (ihr >= 0) {
                            outs[n_outs++] = ihr;
                        }
                        outs[n_outs++] = ihsr;
                    }
                    if (ggml_can_fuse_subgraph(cgraph, i, cnt, ops.data(), outs, n_outs) &&
                            ggml_cuda_check_fusion_memory_ranges(cgraph, i, cnt, outs, n_outs) &&
                            ggml_cuda_op_attn_prep_kv_tail(*cuda_ctx, node, nn, out_t, win, do_fwht,
                                sr, use_hsr, /*write_f32_dst=*/false)) {
                        return cnt - 1;
                    }
                }
                return 0;
            };

            if (base_ok && i + 5 < cgraph->n_nodes) {
                ggml_tensor * r3 = cgraph->nodes[i + 4];
                ggml_tensor * mm = cgraph->nodes[i + 5];
                const bool fwht_shape_ok = r3->op == GGML_OP_RESHAPE && r3->src[0] == nn &&
                    mm->op == GGML_OP_MUL_MAT && mm->src[1] == r3 &&
                    ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD && mm->src[0] &&
                    (r2->ne[0] == mm->src[0]->ne[0] || (r2->ne[0] == 128 && mm->src[0]->ne[0] == 64)) &&
                    r3->ne[0] == mm->src[0]->ne[0] &&
                    ggml_nelements(r3) == ggml_nelements(node);
                if (fwht_shape_ok) {
                    ggml_tensor * cur_t = mm;
                    int           pos   = i + 6;
                    if (pos < cgraph->n_nodes && cgraph->nodes[pos]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[pos]->src[0] == mm &&
                            ggml_nelements(cgraph->nodes[pos]) == ggml_nelements(node)) {
                        cur_t = cgraph->nodes[pos];
                        pos++;
                    }
                    const int sr_skip = try_fuse_kv_sr(mm, /*do_fwht=*/true, cur_t, pos);
                    if (sr_skip > 0) {
                        return sr_skip;
                    }
                    if (win_ok(mm)) {
                        const int outs[] = { i + 5 };
                        if (ggml_can_fuse_subgraph(cgraph, i,
                                { GGML_OP_SHORT_CONV, GGML_OP_RESHAPE, GGML_OP_RESHAPE,
                                  clip_path ? GGML_OP_NORM_CLIP : GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT },
                                { i + 5 }) &&
                                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outs, 1) &&
                                ggml_cuda_op_attn_prep_kv_tail(*cuda_ctx, node, nn, mm, win, /*do_fwht=*/true)) {
                            return 5;
                        }
                    }
                }
            }
            if (base_ok) {
                const int sr_skip = try_fuse_kv_sr(nn, /*do_fwht=*/false, nn, i + 4);
                if (sr_skip > 0) {
                    return sr_skip;
                }
                if (win_ok(nn)) {
                    const int outs[] = { i + 3 };
                    if (ggml_can_fuse_subgraph(cgraph, i,
                            { GGML_OP_SHORT_CONV, GGML_OP_RESHAPE, GGML_OP_RESHAPE,
                              clip_path ? GGML_OP_NORM_CLIP : GGML_OP_RMS_NORM },
                            { i + 3 }) &&
                            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 4, outs, 1) &&
                            ggml_cuda_op_attn_prep_kv_tail(*cuda_ctx, node, nn, nn, win, /*do_fwht=*/false)) {
                        return 3;
                    }
                }
            }
        }

        // Fuse hidden SHORT_CONV -> RESHAPE -> ADD(residual, conv) into one short_conv launch.
        static const bool short_conv_add_legacy = ggml_env_switch("GGML_CUDA_SHORT_CONV_ADD_LEGACY");
        if (!short_conv_add_legacy && node->op == GGML_OP_SHORT_CONV && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE && cgraph->nodes[i + 1]->src[0] == node &&
                cgraph->nodes[i + 2]->op == GGML_OP_ADD) {
            ggml_tensor * r1  = cgraph->nodes[i + 1];
            ggml_tensor * add = cgraph->nodes[i + 2];
            const ggml_tensor * res = add->src[0] == r1 ? add->src[1] : (add->src[1] == r1 ? add->src[0] : nullptr);
            bool ok = res && res->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 &&
                      ggml_is_contiguous(res) && ggml_is_contiguous(add) &&
                      ggml_nelements(res) == ggml_nelements(node) && ggml_nelements(add) == ggml_nelements(node);
            const auto * win = ok ? cuda_ctx->short_conv_windows().find(node) : nullptr;
            if (ok && win) {
                for (const ggml_tensor * srd : { win->past, win->rows }) {
                    if (ggml_cuda_spans_overlap(win->window, srd) || ggml_cuda_spans_overlap(add, srd)) {
                        ok = false;
                        break;
                    }
                }
                ok = ok && !ggml_cuda_spans_overlap(win->window, add) && !ggml_cuda_spans_overlap(win->window, res);
            }
            if (ok) {
                const int outs[] = { i + 2 };
                if (ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SHORT_CONV, GGML_OP_RESHAPE, GGML_OP_ADD }, { i + 2 }) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, outs, 1)) {
#if defined(GGML_CUDA_USE_L2_WINDOW)
                    const cudaAccessPolicyWindow l2w = win && win->past ?
                        ggml_cuda_l2_persist_window(*cuda_ctx, win->past, /*inkling=*/true) : cudaAccessPolicyWindow{};
                    ggml_cuda_op_short_conv(*cuda_ctx, node, res, add, l2w);
#else
                    ggml_cuda_op_short_conv(*cuda_ctx, node, res, add);
#endif
                    return 2;
                }
            }
        }

        // E1: build_conv_state_store joins window parts along dim 1, then emits one VIEW -> CONT -> SET_ROWS per
        // rollback snapshot. Read the parts directly and write all snapshots of the window in one launch.
        if (!attn_prep_store_legacy && node->op == GGML_OP_CONCAT && ggml_get_op_params_i32(node, 0) == 1 &&
                i + 2 < cgraph->n_nodes) {
            attn_prep_store_parts parts;
            parts.part[parts.m++] = node->src[0];
            parts.part[parts.m++] = node->src[1];
            const ggml_tensor * prev = node;
            int end = i;
            while (end + 1 < cgraph->n_nodes && cgraph->nodes[end + 1]->op == GGML_OP_CONCAT &&
                    ggml_get_op_params_i32(cgraph->nodes[end + 1], 0) == 1 &&
                    cgraph->nodes[end + 1]->src[0] == prev) {
                if (parts.m >= 8) { break; }
                parts.part[parts.m++] = cgraph->nodes[end + 1]->src[1];
                prev = cgraph->nodes[end + 1];
                ++end;
            }

            const ggml_tensor * window = prev;
            attn_prep_store_snapshot snaps[ATTN_PREP_STORE_MAX_SNAPSHOTS];
            int outs[ATTN_PREP_STORE_MAX_SNAPSHOTS];
            int n_snap = 0;
            int k = end + 1;
            bool span_ok = true;
            while (span_ok && n_snap < ATTN_PREP_STORE_MAX_SNAPSHOTS) {
                // the snapshot view of this window, then its cont: only views and no-ops in between. The cont copies the
                // snapshot's own elements, not the whole joined window.
                const ggml_tensor * view = nullptr;
                const ggml_tensor * cont = nullptr;
                for (; k < cgraph->n_nodes; ++k) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    if (view == nullptr) {
                        // only a view of this window starts the next snapshot; anything else ends the chain
                        if (n->op == GGML_OP_VIEW && n->view_src == window) {
                            view = n;
                            continue;
                        }
                        break;
                    }
                    if (ggml_cuda_is_view_or_noop(n)) {
                        if (n->op == GGML_OP_VIEW) { break; } // one view per snapshot; no second view may sneak in
                        continue;
                    }
                    if (n->op != GGML_OP_CONT || n->src[0] != view || n->type != GGML_TYPE_F32 ||
                            !ggml_is_contiguous(n) ||
                            ggml_nelements(n) != ggml_nelements(view) || n->ne[1] != view->ne[2]) {
                        span_ok = false;
                    } else {
                        cont = n;
                    }
                    ++k;
                    break;
                }
                if (!span_ok) { break; }
                // a clean chain end is the first node that is not a view of this window; a view with
                // no cont after it is a partial snapshot: the fold declines the whole chain
                if (cont == nullptr) {
                    if (view != nullptr) {
                        span_ok = false;
                    }
                    break;
                }
                const ggml_tensor * set = nullptr;
                for (; k < cgraph->n_nodes; ++k) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    if (ggml_cuda_is_view_or_noop(n)) {
                        continue;
                    }
                    if (n->op == GGML_OP_SET_ROWS && n->src[0] == cont) {
                        set = n;
                    } else {
                        span_ok = false;
                    }
                    ++k;
                    break;
                }
                if (set == nullptr) {
                    span_ok = false; // the cont was not consumed by a SET_ROWS: the chain is not a store
                }
                if (!span_ok) { break; }
                snaps[n_snap] = {view, set};
                outs[n_snap] = k - 1;
                ++n_snap;
            }
            if (span_ok && n_snap > 0) {
                const int span_len = outs[n_snap - 1] + 1 - i;
                int      span_idx[64];
                ggml_op  span_ops[64];
                const bool span_in = span_len <= 64;
                for (int j2 = 0; span_in && j2 < span_len; ++j2) {
                    span_idx[j2] = i + j2;
                    span_ops[j2] = cgraph->nodes[i + j2]->op;
                }
                if (span_in &&
                        ggml_can_fuse_subgraph_ext(cgraph, span_idx, span_len, span_ops, outs, n_snap) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, span_len, outs, n_snap)) {
#if defined(GGML_CUDA_USE_L2_WINDOW)
                    const cudaAccessPolicyWindow l2w = ggml_cuda_l2_persist_window(*cuda_ctx, snaps[0].set_rows, /*inkling=*/true);
                    if (ggml_cuda_op_attn_prep_state_store(*cuda_ctx, parts, window, snaps, n_snap, l2w)) {
#else
                    if (ggml_cuda_op_attn_prep_state_store(*cuda_ctx, parts, window, snaps, n_snap)) {
#endif
                        return span_len - 1;
                    }
                }
            }
        }
    }

    // Fuse final logit softcap {SCALE(1/cap), TANH, SCALE(cap), TOP_K_CANDIDATES} into one top-k pass.
    static const bool topk_softcap_legacy = ggml_env_switch("GGML_CUDA_TOPK_SOFTCAP_FUSE_LEGACY");
    if (!topk_softcap_legacy && node->op == GGML_OP_SCALE && i + 3 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_TANH &&
            cgraph->nodes[i + 2]->op == GGML_OP_SCALE && cgraph->nodes[i + 3]->op == GGML_OP_TOP_K_CANDIDATES) {
        const ggml_tensor * sc0  = node;
        const ggml_tensor * th   = cgraph->nodes[i + 1];
        const ggml_tensor * sc1  = cgraph->nodes[i + 2];
        ggml_tensor *       topk = cgraph->nodes[i + 3];
        const float s0 = ggml_get_op_params_f32(sc0, 0);
        const float b0 = ggml_get_op_params_f32(sc0, 1);
        const float s1 = ggml_get_op_params_f32(sc1, 0);
        const float b1 = ggml_get_op_params_f32(sc1, 1);
        const int outs[] = { i + 3 };
        if (b0 == 0.0f && b1 == 0.0f && s1 > 0.0f && fabsf(s0*s1 - 1.0f) < 1e-5f &&
                th->src[0] == sc0 && sc1->src[0] == th && topk->src[0] == sc1 &&
                sc0->src[0] && sc0->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(sc0->src[0]) &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_TOP_K_CANDIDATES }, { i + 3 }) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 4, outs, 1)) {
            ggml_cuda_op_top_k_candidates(*cuda_ctx, topk, sc0->src[0], s1, s0);
            return 3;
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Inkling 2's router product and top-k selection as one launch at decode shapes (moe-fuse.cu): MUL_MAT(f32
    // router rows over n_embd columns, up to 8 tokens) -> SIGMOID (+ the experts' bias when present) -> the
    // reshape/argsort/view/get_rows chain, with the weights normalization (a sum clamped, or summed with an
    // epsilon) and scale that follow, fused so ids and weights stay byte for byte what mul_mat_id and
    // k_moe_weighted_sum read. GGML_CUDA_ROUTE_MATVEC_TOPK_LEGACY=1 keeps the mat-vec + topk pair.
    static const bool route_matvec_topk_legacy = ggml_env_switch("GGML_CUDA_ROUTE_MATVEC_TOPK_LEGACY");
    if (!route_matvec_topk_legacy && node->op == GGML_OP_MUL_MAT &&
            node->src[0] && node->src[0]->type == GGML_TYPE_F32 && node->src[0]->ne[1] == 128 &&
            node->src[0]->ne[0] % MOE_ROUTER_COL_TILE_C == 0 &&
            node->type == GGML_TYPE_F32 && i + 4 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
            cgraph->nodes[i + 1]->src[0] == node && node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
            node->src[1]->ne[1] <= 8 &&
            ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node->src[1])) {
        ggml_cuda_topk_moe_args args;
        if (ggml_cuda_topk_moe_fusion(cgraph, i + 1, args) && args.sigmoid && !args.delayed_softmax &&
                args.n_groups == 0) {
            // the nodes their recognition walks past mine, replayed to find where it ends
            int                 last = i + 1;  // UNARY
            const ggml_tensor * bias = nullptr;
            last++;                            // RESHAPE of the probs
            if (args.prob_bias) {
                bias = cgraph->nodes[last + 1]->src[1];
                last++;
            }
            last += 3;                         // ARGSORT, VIEW, GET_ROWS

            std::vector<ggml_op> ops;
            ops.reserve(13);
            ops.insert(ops.end(), { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_RESHAPE });
            if (bias) {
                ops.push_back(GGML_OP_ADD);
            }
            ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });

            bool  norm_eps  = false;
            float clamp_val = -INFINITY;

            if (args.norm) {
                last += 5;     // RESHAPE, SUM_ROWS, CLAMP or SCALE(+eps), DIV, RESHAPE
                const ggml_tensor * sum_node = cgraph->nodes[last - 2];
                norm_eps  = sum_node->op == GGML_OP_SCALE && ggml_get_op_params_f32(sum_node, 0) == 1.0f;
                clamp_val = ggml_get_op_params_f32(sum_node, norm_eps ? 1 : 0);
                ops.insert(ops.end(),
                        { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, norm_eps ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                          GGML_OP_RESHAPE });
            }

            float scale_val = 1.0f;
            if (args.scale) {
                last++;
                memcpy(&scale_val, (const float *) cgraph->nodes[last]->op_params + 0, sizeof(float));
                ops.push_back(GGML_OP_SCALE);
            }

            const int out_nodes[2] = { bias ? i + 5 : i + 4, last };  // the ids view and the weights

            const ggml_tensor * logits  = node;
            ggml_tensor *       weights = cgraph->nodes[out_nodes[1]];
            ggml_tensor *       ids     = cgraph->nodes[out_nodes[0]];

            if ((int) ops.size() == last - i + 1 &&
                    weights->ne[0] == 1 && weights->ne[1] == ids->ne[0] && weights->ne[2] == logits->ne[1] &&
                    ids->nb[0] == sizeof(int32_t) && ggml_is_contiguous(weights) &&
                    (!bias || (bias->type == GGML_TYPE_F32 && bias->ne[0] == 128 && ggml_nrows(bias) == 1 && ggml_is_contiguous(bias))) &&
                    ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                    ggml_cuda_should_use_topk_moe(cgraph->nodes[i + 1], logits, weights, ids) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2)) {
                ggml_cuda_op_moe_router_topk(*cuda_ctx, node->src[1], node->src[0], ids, weights, bias,
                        args.norm, norm_eps, clamp_val, scale_val);
                return last - i;
            }
        }
    }

    // Inkling 2's attention output tail in one launch (moe-fuse.cu): optional FWHT + SIGLU + optional wo Q8_1 staging.
    // GGML_CUDA_FWHT_SIGLU_Q81_STAGED_LEGACY=1 keeps fwht, siglu, staging quantize and matmul apart.
    static const bool fwht_siglu_q81_staged_legacy = ggml_env_switch("GGML_CUDA_FWHT_SIGLU_Q81_STAGED_LEGACY");
    if (!fwht_siglu_q81_staged_legacy && cuda_ctx->curr_stream_no == 0 &&
            cuda_ctx->stream_context().concurrent_events.empty()) {
        const int dev_cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const auto cuda_tensor_ok = [](const ggml_tensor * t) {
            return t && t->data && t->buffer && ggml_backend_buffer_is_cuda(t->buffer);
        };
        // SIGLU reads one dense gate row per token; a projection view can have padding between rows.
        const auto gate_rows_ok = [](const ggml_tensor * g) {
            return ggml_is_contiguous_1(g) && g->nb[1] % sizeof(float) == 0;
        };
        const auto wo_ok = [&](const ggml_tensor * wo, const ggml_tensor * glu, int64_t ncols) {
            if (!wo || wo->op != GGML_OP_MUL_MAT || !(wo->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                    !wo->src[0] || wo->src[1] != glu ||
                    ggml_get_op_params_i32(wo, 1) != 0 ||
                    !ggml_is_quantized(wo->src[0]->type) || wo->type != GGML_TYPE_F32 ||
                    !ggml_is_contiguous(wo) || !cuda_tensor_ok(wo->src[0]) || !cuda_tensor_ok(wo) ||
                    wo->src[0]->ne[0] != ncols || wo->src[0]->ne[2] != 1 || wo->src[0]->ne[3] != 1 ||
                    wo->src[0]->nb[0] != ggml_type_size(wo->src[0]->type) ||
                    wo->ne[2] != 1 || wo->ne[3] != 1) {
                return false;
            }
            const bool bad_pad = ggml_backend_buffer_get_usage(wo->src[0]->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                ggml_nbytes(wo->src[0]) != ggml_backend_buffer_get_alloc_size(wo->src[0]->buffer, wo->src[0]) &&
                wo->src[0]->view_src;
            return !bad_pad;
        };
        const auto mmq_few_ok = [&](const ggml_tensor * w, const ggml_tensor * glu) {
            if (!ggml_cuda_should_use_mmq_few(w, glu, nullptr, dev_cc)) {
                return false;
            }
            const mmq_q8_1_ds_layout ds = mmq_get_q8_1_ds_layout(w->type);
            return ds == MMQ_Q8_1_DS_LAYOUT_D4 || ds == MMQ_Q8_1_DS_LAYOUT_DS4;
        };

        // Full-row power-of-two FWHT (512..4096) + SIGLU + MMVQ Q8_1 staging.
        if (node->op == GGML_OP_MUL_MAT && ggml_cuda_op_mul_mat_use_fwht(node) && i + 3 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE && cgraph->nodes[i + 1]->src[0] == node &&
                cgraph->nodes[i + 2]->op == GGML_OP_GLU && ggml_get_glu_op(cgraph->nodes[i + 2]) == GGML_GLU_OP_SIGLU &&
                ggml_get_op_params_i32(cgraph->nodes[i + 2], 1) == 0 &&
                cgraph->nodes[i + 2]->src[1] == cgraph->nodes[i + 1] && cgraph->nodes[i + 2]->src[0] &&
                cgraph->nodes[i + 3]->op == GGML_OP_MUL_MAT &&
                (cgraph->nodes[i + 3]->flags & GGML_TENSOR_FLAG_COMPUTE) && cgraph->nodes[i + 3]->src[0] &&
                cgraph->nodes[i + 3]->src[1] == cgraph->nodes[i + 2]) {
            ggml_tensor *       glu  = cgraph->nodes[i + 2];
            ggml_tensor *       wo   = cgraph->nodes[i + 3];
            const ggml_tensor * x    = node->src[1];
            const ggml_tensor * gate = glu->src[0];

            const int64_t n = node->ne[0];
            const bool widths_ok = (n & (n - 1)) == 0 && n >= 512 && n <= 4096 &&
                node->src[0]->ne[0] == n && node->src[0]->ne[1] == n &&
                node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
                x->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 &&
                glu->type == GGML_TYPE_F32 && wo->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(x) && gate_rows_ok(gate) && ggml_is_contiguous(glu) && ggml_is_contiguous(wo) &&
                ggml_are_same_shape(gate, glu);

            const bool bad_pad = ggml_backend_buffer_get_usage(wo->src[0]->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                ggml_nbytes(wo->src[0]) != ggml_backend_buffer_get_alloc_size(wo->src[0]->buffer, wo->src[0]) &&
                wo->src[0]->view_src;

            const int64_t tokens = glu->ne[1];

            if (widths_ok && !bad_pad && wo->src[1] == glu && wo->src[1]->ne[2] == 1 && wo->src[1]->ne[3] == 1 &&
                    glu->ne[2] == 1 && glu->ne[3] == 1 &&
                    ggml_is_quantized(wo->src[0]->type) &&
                    wo->src[1]->type == GGML_TYPE_F32 && wo->type == GGML_TYPE_F32 &&
                    !ggml_cuda_should_use_mmq_few(wo->src[0], wo->src[1], nullptr, dev_cc) &&
                    ggml_cuda_should_use_mmvq(wo->src[0]->type, dev_cc, wo->src[1]->ne[1]) &&
                    node->src[1]->ne[0] == n && node->ne[1] == tokens && wo->src[1]->ne[0] == n) {
                const int out_nodes[] = { i + 2, i + 3 };
                if (ggml_can_fuse_subgraph(cgraph, i,
                        { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_GLU, GGML_OP_MUL_MAT },
                        { i + 2, i + 3 }) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, 4, out_nodes, 2)) {
                    const size_t q8_bytes = tokens * GGML_PAD(n, MATRIX_ROW_PADDING) / QK8_1 * sizeof(block_q8_1);

                    ggml_cuda_pool_alloc<char> q8(cuda_ctx->pool(), q8_bytes);
                    ggml_cuda_op_fwht_siglu_q8(*cuda_ctx, x, gate, glu, (block_q8_1 *) q8.get(),
                            GGML_PAD(n, MATRIX_ROW_PADDING) / QK8_1);
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, wo->src[0], glu, nullptr, wo, /*fusion =*/ nullptr, q8.get());
                    return 3;
                }
            }
        }

        // Case A: block Hadamard v_rot (R in {64, 128}) -> RESHAPE([C, tokens]) -> SIGLU (-> optional wo).
        if (node->op == GGML_OP_MUL_MAT && ggml_cuda_op_mul_mat_use_fwht(node) && i + 2 < cgraph->n_nodes &&
                (node->ne[0] == 64 || node->ne[0] == 128) &&
                node->src[0]->ne[0] == node->ne[0] && node->src[0]->ne[1] == node->ne[0] &&
                node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
                cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE && cgraph->nodes[i + 1]->src[0] == node &&
                cgraph->nodes[i + 2]->op == GGML_OP_GLU && ggml_get_glu_op(cgraph->nodes[i + 2]) == GGML_GLU_OP_SIGLU &&
                ggml_get_op_params_i32(cgraph->nodes[i + 2], 1) == 0 &&
                cgraph->nodes[i + 2]->src[0] && cgraph->nodes[i + 2]->src[1] == cgraph->nodes[i + 1]) {
            const int64_t       R       = node->ne[0];
            ggml_tensor *       reshape = cgraph->nodes[i + 1];
            ggml_tensor *       glu     = cgraph->nodes[i + 2];
            const ggml_tensor * x       = node->src[1];
            const ggml_tensor * gate    = glu->src[0];
            const int64_t       C       = glu->ne[0];
            const int64_t       tokens  = glu->ne[1];

            const bool shapes_ok = C >= 256 && C <= INT_MAX && C % QK_K == 0 && C % R == 0 && tokens >= 1 &&
                glu->ne[2] == 1 && glu->ne[3] == 1 &&
                ggml_are_same_shape(reshape, glu) && ggml_are_same_shape(gate, glu) &&
                ggml_nelements(node) == C * tokens &&
                x->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 &&
                reshape->type == GGML_TYPE_F32 && glu->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(x) && gate_rows_ok(gate) &&
                ggml_is_contiguous(reshape) && ggml_is_contiguous(glu) &&
                cuda_tensor_ok(x) && cuda_tensor_ok(gate) && cuda_tensor_ok(glu);

            if (shapes_ok) {
                const bool glu_alias_ok =
                    (!ggml_cuda_spans_overlap(glu, x)    || glu->data == x->data) &&
                    (!ggml_cuda_spans_overlap(glu, gate) || (glu->data == gate->data && ggml_is_contiguous(gate)));
                const ggml_tensor * glu_staged = glu->data == x->data ? x : (glu->data == gate->data ? gate : nullptr);

                if (i + 3 < cgraph->n_nodes && wo_ok(cgraph->nodes[i + 3], glu, C)) {
                    ggml_tensor * wo = cgraph->nodes[i + 3];
                    const bool use_mmq_few = mmq_few_ok(wo->src[0], glu);
                    const bool use_mmvq    = !use_mmq_few && ggml_cuda_should_use_mmvq(wo->src[0]->type, dev_cc, tokens);

                    if ((use_mmq_few || use_mmvq) && !ggml_cuda_spans_overlap(wo, wo->src[0])) {
                        const int out2[] = { i + 2, i + 3 };
                        // When glu is elided, attn_siglu_* writes only pool scratch before wo runs, so wo may reuse x or gate.
                        const bool can_elide = ggml_can_fuse_subgraph(cgraph, i,
                                { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_GLU, GGML_OP_MUL_MAT }, { i + 3 });
                        const bool can_keep = !can_elide && glu_alias_ok &&
                            !ggml_cuda_spans_overlap(wo, x) && !ggml_cuda_spans_overlap(wo, gate) &&
                            !ggml_cuda_spans_overlap(glu, wo) && !ggml_cuda_spans_overlap(glu, wo->src[0]) &&
                            ggml_can_fuse_subgraph(cgraph, i,
                                { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_GLU, GGML_OP_MUL_MAT }, { i + 2, i + 3 }) &&
                            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 4, out2, 2, false, glu_staged);

                        if (can_elide || can_keep) {
                            float * dst_f32 = can_elide ? nullptr : (float *) glu->data;
                            if (use_mmq_few) {
                                const size_t q8_bytes = ggml_cuda_mmq_few_shared_q8_size(wo->src[0], glu);
                                ggml_cuda_pool_alloc<char> q8_few(cuda_ctx->pool(), q8_bytes);
                                ggml_cuda_op_attn_siglu_fuse(*cuda_ctx, x, gate, dst_f32, (int) R, (int) C, tokens,
                                        GGML_CUDA_SIGLU_Q8_MMQ_FEW, wo->src[0]->type, q8_few.get());
                                ggml_cuda_mul_mat_q_few(*cuda_ctx, wo->src[0], glu, nullptr, wo, q8_few.get(), false);
                            } else {
                                const size_t q8_bytes = (size_t) tokens * (GGML_PAD(C, MATRIX_ROW_PADDING) / QK8_1) * sizeof(block_q8_1);
                                ggml_cuda_pool_alloc<char> q8(cuda_ctx->pool(), q8_bytes);
                                ggml_cuda_op_attn_siglu_fuse(*cuda_ctx, x, gate, dst_f32, (int) R, (int) C, tokens,
                                        GGML_CUDA_SIGLU_Q8_MMVQ, wo->src[0]->type, q8.get());
                                ggml_cuda_mul_mat_vec_q(*cuda_ctx, wo->src[0], glu, nullptr, wo, nullptr, q8.get());
                            }
                            return 3;
                        }
                    }
                }

                // Subcase A2: fuse v_rot + reshape + siglu into glu->data when wo is absent or runs MMQ/cuBLAS.
                const int out_a2[] = { i + 2 };
                if ((glu->flags & GGML_TENSOR_FLAG_COMPUTE) && glu_alias_ok &&
                        ggml_can_fuse_subgraph(cgraph, i,
                            { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_GLU }, { i + 2 }) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_a2, 1, false, glu_staged)) {
                    ggml_cuda_op_attn_siglu_fuse(*cuda_ctx, x, gate, (float *) glu->data, (int) R, (int) C, tokens,
                            GGML_CUDA_SIGLU_Q8_NONE, GGML_TYPE_F32, nullptr);
                    return 2;
                }
            }
        }

        // Case B: unrotated SIGLU -> wo (global F16 KV layers without v_rot).
        if (node->op == GGML_OP_GLU && ggml_get_glu_op(node) == GGML_GLU_OP_SIGLU &&
                ggml_get_op_params_i32(node, 1) == 0 && node->src[0] && node->src[1] &&
                i + 1 < cgraph->n_nodes) {
            ggml_tensor *       glu    = node;
            ggml_tensor *       wo     = cgraph->nodes[i + 1];
            const ggml_tensor * gate   = glu->src[0];
            const ggml_tensor * up     = glu->src[1];
            const int64_t       C      = glu->ne[0];
            const int64_t       tokens = glu->ne[1];

            const bool shapes_ok = C >= 256 && C <= INT_MAX && C % QK_K == 0 && tokens >= 1 &&
                glu->ne[2] == 1 && glu->ne[3] == 1 &&
                ggml_are_same_shape(gate, glu) && ggml_are_same_shape(up, glu) &&
                gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && glu->type == GGML_TYPE_F32 &&
                gate_rows_ok(gate) && ggml_is_contiguous(up) && ggml_is_contiguous(glu) &&
                cuda_tensor_ok(gate) && cuda_tensor_ok(up) && cuda_tensor_ok(glu) &&
                wo_ok(wo, glu, C);

            if (shapes_ok) {
                const bool use_mmq_few = mmq_few_ok(wo->src[0], glu);
                const bool use_mmvq    = !use_mmq_few && ggml_cuda_should_use_mmvq(wo->src[0]->type, dev_cc, tokens);

                if ((use_mmq_few || use_mmvq) && !ggml_cuda_spans_overlap(wo, wo->src[0])) {
                    const bool glu_alias_ok =
                        (!ggml_cuda_spans_overlap(glu, up)   || glu->data == up->data) &&
                        (!ggml_cuda_spans_overlap(glu, gate) || (glu->data == gate->data && ggml_is_contiguous(gate)));
                    const ggml_tensor * glu_staged = glu->data == up->data ? up : (glu->data == gate->data ? gate : nullptr);

                    const int out2[] = { i, i + 1 };
                    const bool can_elide = ggml_can_fuse_subgraph(cgraph, i,
                            { GGML_OP_GLU, GGML_OP_MUL_MAT }, { i + 1 });
                    const bool can_keep = !can_elide && glu_alias_ok &&
                        !ggml_cuda_spans_overlap(wo, up) && !ggml_cuda_spans_overlap(wo, gate) &&
                        !ggml_cuda_spans_overlap(glu, wo) && !ggml_cuda_spans_overlap(glu, wo->src[0]) &&
                        ggml_can_fuse_subgraph(cgraph, i,
                            { GGML_OP_GLU, GGML_OP_MUL_MAT }, { i, i + 1 }) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out2, 2, false, glu_staged);

                    if (can_elide || can_keep) {
                        float * dst_f32 = can_elide ? nullptr : (float *) glu->data;
                        if (use_mmq_few) {
                            const size_t q8_bytes = ggml_cuda_mmq_few_shared_q8_size(wo->src[0], glu);
                            ggml_cuda_pool_alloc<char> q8_few(cuda_ctx->pool(), q8_bytes);
                            ggml_cuda_op_attn_siglu_fuse(*cuda_ctx, up, gate, dst_f32, 0, (int) C, tokens,
                                    GGML_CUDA_SIGLU_Q8_MMQ_FEW, wo->src[0]->type, q8_few.get());
                            ggml_cuda_mul_mat_q_few(*cuda_ctx, wo->src[0], glu, nullptr, wo, q8_few.get(), false);
                        } else {
                            const size_t q8_bytes = (size_t) tokens * (GGML_PAD(C, MATRIX_ROW_PADDING) / QK8_1) * sizeof(block_q8_1);
                            ggml_cuda_pool_alloc<char> q8(cuda_ctx->pool(), q8_bytes);
                            ggml_cuda_op_attn_siglu_fuse(*cuda_ctx, up, gate, dst_f32, 0, (int) C, tokens,
                                    GGML_CUDA_SIGLU_Q8_MMVQ, wo->src[0]->type, q8.get());
                            ggml_cuda_mul_mat_vec_q(*cuda_ctx, wo->src[0], glu, nullptr, wo, nullptr, q8.get());
                        }
                        return 1;
                    }
                }
            }
        }
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // a bias the fused mul_mat_vec_q reads at its output's strides; MUL_MAT_ID indexes its bias by expert instead
    auto mmvq_bias_ok = [](const ggml_tensor * bias, const ggml_tensor * ids, const ggml_tensor * out) {
        return bias == nullptr || ids != nullptr || ggml_cuda_mmvq_fusion_operand_ok(bias, out);
    };

    // gate + glu + up, with optional scale/bias on both lanes, or a SwiGLU limit's two clamps.
    // GGML_CUDA_GLU_LIMIT_FUSE_LEGACY=1: the clamps stay nodes of their own and the mat-vecs run apart.
    static const bool glu_limit_legacy = ggml_env_switch("GGML_CUDA_GLU_LIMIT_FUSE_LEGACY");
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1, false,
                                                              ggml_cuda_mmvq_staged_src1(cgraph->nodes[gate_idx]))) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = ggml_cuda_get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = ggml_cuda_get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n->src[0])) {
                    ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n, /*with_gate =*/ true) && mmvq_bias_ok(up_bias, ids, cgraph->nodes[glu_idx]) &&
                        mmvq_bias_ok(gate_bias, ids, cgraph->nodes[glu_idx])) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (!with_bias && ggml_cuda_should_fuse_mul_mat_q(up_n, gate_n, glu, up_scale_n, gate_scale_n)) {
                    fusion_data.prec_src1 = ggml_prec_get_src(up_n, 1);
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1, false,
                                                              ggml_cuda_mmvq_staged_src1(cgraph->nodes[gate_idx]))) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n->src[0])) {
                    ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n, /*with_gate =*/ true) && mmvq_bias_ok(up_bias, ids, cgraph->nodes[glu_idx]) &&
                        mmvq_bias_ok(gate_bias, ids, cgraph->nodes[glu_idx])) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (!with_bias && ggml_cuda_should_fuse_mul_mat_q(up_n, gate_n, glu, up_scale_n, gate_scale_n)) {
                    fusion_data.prec_src1 = ggml_prec_get_src(up_n, 1);
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, /*gate =*/ gate_n->src[0])) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n, /*with_gate =*/ true, gate_n->src[0]) &&
                    mmvq_bias_ok(up_bias_tensor, ids, glu) && mmvq_bias_ok(gate_bias_tensor, ids, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            const bool mmvq_only = ggml_cuda_glu_fuses_in_mmvq_only(glu);
            if (!mmvq_only && ggml_cuda_should_fuse_mul_mat_vec_f(up, /*gate =*/ gate->src[0])) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up, /*with_gate =*/ true, gate->src[0]) ||
                    (!mmvq_only && ggml_cuda_pq2_mma_fuses(*cuda_ctx, up, gate->src[0], glu))) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                ggml_cuda_set_glu_fusion(fusion_data, glu);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1 = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        } else if (!glu_limit_legacy && ggml_cuda_can_fuse(cgraph, i, { op, GGML_OP_CLAMP, op, GGML_OP_CLAMP, GGML_OP_GLU }, {})) {
            // a SwiGLU limit (GLM-5.3's experts, shared experts and dense FFN): the two clamps ride the quantized
            // mat-vec's epilogue with the GLU, one launch for five nodes
            ggml_tensor * glu        = cgraph->nodes[i + 4];
            const bool    gate_first = glu->src[0] == cgraph->nodes[i + 1];
            ggml_tensor * gate       = cgraph->nodes[i + (gate_first ? 0 : 2)];
            ggml_tensor * up         = cgraph->nodes[i + (gate_first ? 2 : 0)];

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up, /*with_gate =*/ true, gate->src[0])) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_cuda_glu_limit(glu->src[0], glu->src[1]);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = ggml_cuda_get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }

            if (op == GGML_OP_MUL_MAT && !with_bias && src0->type == GGML_TYPE_F8_E4M3 &&
                    ggml_get_op_params_i32(mm_node, 3) != GGML_PREC_F32 &&
                    ggml_cuda_mul_mat_fp8(*cuda_ctx, src0, src1, scale_node, scale)) {
                return 1;
            }

            if (!with_bias && src0->type == GGML_TYPE_NVFP4 && src1->type == GGML_TYPE_F32 && mm_node->type == GGML_TYPE_F32) {
                const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                const bool is_id = op == GGML_OP_MUL_MAT_ID;
                const int64_t ncols = is_id ? src1->ne[2] : src1->ne[1];
                const bool use_mmvq = is_id ? ncols <= get_mmvq_mmid_max_batch(src0->type, cc) :
                                            ggml_cuda_should_use_mmvq(src0->type, cc, ncols);
                const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                               ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                               src0->view_src;
                if (!use_mmvq && !bad_padding_clear &&
                        ggml_cuda_should_use_mmq(src0->type, cc, ncols, /*n_experts =*/ is_id ? src0->ne[2] : 0)) {
                    fusion_data.prec_src1 = ggml_prec_get_src(mm_node, 1);
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                    return n_ops - 1;
                }
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node, /*with_gate =*/ false) && mmvq_bias_ok(bias, ids, out_node)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node, /*gate =*/ nullptr)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if ((ggml_cuda_should_fuse_mul_mat_vec_q(mm_node, /*with_gate =*/ false) ||
                ggml_cuda_pq2_mma_fuses(*cuda_ctx, mm_node, nullptr, nullptr)) && mmvq_bias_ok(bias_tensor, ids, bias_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // rms_norm + weight multiply + Hadamard sign flip + reshape + FWHT-hint matmul in one launch at decode.
    // The graph may order a few nodes that read none of these between the multiply and the sign flip: they run first,
    // through the folds the graph loop applies (on qwen35 they hold each Gated DeltaNet layer after the first's conv-state
    // GET_ROWS, whose chain the SSM_CONV runs). GGML_CUDA_NORM_FWHT_LEGACY=1 restores the separate launches;
    // GGML_CUDA_NORM_FWHT_FOLDS_LEGACY=1 runs the nodes in between as they are, without the folds.
    static const bool norm_fwht_legacy = ggml_env_switch("GGML_CUDA_NORM_FWHT_LEGACY");
    static const bool norm_fwht_folds_legacy = ggml_env_switch("GGML_CUDA_NORM_FWHT_FOLDS_LEGACY");
    if (!norm_fwht_legacy && node->op == GGML_OP_RMS_NORM && i + 4 < cgraph->n_nodes && cuda_ctx->curr_stream_no == 0 &&
            cuda_ctx->stream_context().concurrent_events.empty()) {
        ggml_tensor * mul_w = cgraph->nodes[i + 1];
        const ggml_tensor * w = mul_w->op != GGML_OP_MUL ? nullptr :
            mul_w->src[0] == node ? mul_w->src[1] : mul_w->src[1] == node ? mul_w->src[0] : nullptr;

        const auto based_on = [](const ggml_tensor * t, const ggml_tensor * s) {
            for (; t != nullptr; t = t->view_src) {
                if (t == s) {
                    return true;
                }
            }
            return false;
        };
        const auto reads = [&](const ggml_tensor * t, const ggml_tensor * s) {
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                if (based_on(t->src[k], s)) {
                    return true;
                }
            }
            return based_on(t->view_src, s);
        };
        int j = i + 2;
        while (w && j < cgraph->n_nodes && j <= i + 9 && !reads(cgraph->nodes[j], mul_w) && !reads(cgraph->nodes[j], node)) {
            ++j;
        }

        if (w && j + 2 < cgraph->n_nodes) {
            ggml_tensor * mul_s   = cgraph->nodes[j];
            ggml_tensor * reshape = cgraph->nodes[j + 1];
            ggml_tensor * mm      = cgraph->nodes[j + 2];
            const ggml_op ops[]   = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT };
            const int     idxs[]  = { i, i + 1, j, j + 1, j + 2 };
            const int     out_mm[]    = { j + 2 };
            const int     out_both[]  = { i + 1, j + 2 };

            const bool chain_ok = mul_s->op == GGML_OP_MUL && mul_s->src[0] == mul_w && reshape->src[0] == mul_s &&
                mm->op == GGML_OP_MUL_MAT && mm->src[1] == reshape &&
                ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD;
            const bool normed_elided = chain_ok && ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops, out_mm, 1);
            const bool fusable = normed_elided || (chain_ok && ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops, out_both, 2));

            // the kernel reads x, w and the signs after the nodes in between run and while it writes normed and dst (each block of a token reads the token's whole row)
            // ggml-alloc may have placed any of those on what it reads once a skipped node was that tensor's last reader
            const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
                const char * a0 = (const char *) a->data;
                const char * b0 = (const char *) b->data;
                return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
            };
            ggml_tensor * normed = normed_elided ? nullptr : mul_w;
            bool ok = fusable && ggml_cuda_rms_norm_fwht_supported(node, w, normed, mul_s->src[1], mm);
            const ggml_tensor * late_reads[] = { node->src[0], w, mul_s->src[1] };
            for (const ggml_tensor * r : late_reads) {
                ok = ok && !overlap(mm, r) && (normed == nullptr || !overlap(normed, r));
                for (int k = i + 2; ok && k < j; ++k) {
                    ok = ggml_cuda_is_view_or_noop(cgraph->nodes[k]) || !overlap(cgraph->nodes[k], r);
                }
            }

            if (ok) {
                for (int k = i + 2; k < j; ++k) {
                    ggml_tensor * t = cgraph->nodes[k];
                    if (!ggml_cuda_is_view_or_noop(t) && (t->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                            (norm_fwht_folds_legacy || !ggml_cuda_node_is_folded(*cuda_ctx, cgraph, k, false))) {
                        GGML_ASSERT(ggml_cuda_compute_forward(*cuda_ctx, t));
                    }
                }
                // normed may be an alpha/beta fold's activation: the kernel then releases it to the fold's slot
                ggml_cuda_ssm_conv_ab_plan * ab = normed != nullptr ? cuda_ctx->ssm_conv_updates().ab_plan_of_y(normed) : nullptr;
                const int blocks = ggml_cuda_op_rms_norm_fwht(*cuda_ctx, node, w, normed, mul_s->src[1], mm,
                    ab != nullptr ? cuda_ctx->ssm_conv_ab_slots.ptr + ab->slot : nullptr);
                if (ab != nullptr) {
                    ab->writers = blocks;
                }
                return j + 2 - i;
            }
        }
    }

    if (const int n = ggml_cuda_pq2_mma_group_size(*cuda_ctx, cgraph, i); n > 1) {
        // a group writing the new inputs of a conv whose alpha/beta fold is planned feeds that fold: the plan whose
        // activation is written before the group and whose conv comes after it, at most one, since the layers' node
        // ranges do not interleave. Every plan is registered before the graph runs and ggml-alloc gives the layers'
        // same-shaped inputs one address, so by address alone a later layer's plan would match too. The slot has one
        // releaser: the activation's writer where it released (rms_norm_fwht, writers set), else the group after its
        // stores, which has waited on every kernel before it
        ggml_cuda_ssm_conv_ab_plan * fed = nullptr;
        for (auto & [conv, ab] : cuda_ctx->ssm_conv_updates().ab_plans) {
            if (ab.fed || !(ab.y_idx < i && i < ab.conv_idx)) {
                continue;
            }
            for (int g = 0; g < n && fed != &ab; ++g) {
                if (ggml_cuda_ranges_overlap(cgraph->nodes[i + g], ab.x)) {
                    GGML_ASSERT(fed == nullptr);
                    fed = &ab;
                }
            }
        }
        unsigned int * release_to = fed != nullptr && fed->writers == 0 ? cuda_ctx->ssm_conv_ab_slots.ptr + fed->slot : nullptr;
        const int writers = ggml_cuda_mul_mat_vec_q_pq2_group(*cuda_ctx, cgraph->nodes + i, n, fed != nullptr, release_to);
        if (fed != nullptr) {
            fed->fed = true;
            if (release_to != nullptr) {
                fed->writers = writers;
            }
        }
        return n - 1;
    }

    if (const int n = ggml_cuda_mmvq_group_size(*cuda_ctx, cgraph, i); n > 1) {
        ggml_cuda_mul_mat_vec_q_group(*cuda_ctx, cgraph->nodes + i, n);
        return n - 1;
    }

    // Three quantized MUL_MATs of one input on mul_mat_vec_q whose outputs two CONCATs join along dim 0 (GLM-5.3's KDA q,
    // k and v): the weights, one stride from each other as create_tensor_qkv's three tensors are laid out, are the channels
    // of one launch writing the second CONCAT (ggml_cuda_mul_mat_vec_q_concat), which was five launches.
    // GGML_CUDA_MMVQ_CONCAT_LEGACY=1 runs the five nodes.
    static const bool mmvq_concat_legacy = ggml_env_switch("GGML_CUDA_MMVQ_CONCAT_LEGACY");
    if (!mmvq_concat_legacy && node->op == GGML_OP_MUL_MAT && cuda_ctx->curr_stream_no == 0 &&
            cuda_ctx->stream_context().concurrent_events.empty()) {
        // the next node after j that is neither a view nor a no-op, or -1
        auto next = [&](int j) {
            if (j < 0) {
                return -1;
            }
            for (++j; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {
            }
            return j < cgraph->n_nodes ? j : -1;
        };
        const int i1 = next(i);
        const int i2 = next(i1);
        const int i3 = next(i2);
        const int i4 = next(i3);
        if (i4 >= 0) {
            // q, k, concat(q, k), v, concat(qk, v) as a graph orders the concats' sources, or q, k, v and the two concats
            const bool    v_last = cgraph->nodes[i2]->op == GGML_OP_CONCAT;
            ggml_tensor * mm[3]  = { node, cgraph->nodes[i1], cgraph->nodes[v_last ? i3 : i2] };
            ggml_tensor * qk     = cgraph->nodes[v_last ? i2 : i3];
            ggml_tensor * qkv    = cgraph->nodes[i4];
            const ggml_op ops[]  = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, v_last ? GGML_OP_CONCAT : GGML_OP_MUL_MAT,
                                     v_last ? GGML_OP_MUL_MAT : GGML_OP_CONCAT, GGML_OP_CONCAT };
            const int     idxs[] = { i, i1, i2, i3, i4 };
            const int     outs[] = { i4 };
            bool ok = qk->op == GGML_OP_CONCAT && qkv->op == GGML_OP_CONCAT && ggml_get_op_params_i32(qk, 0) == 0 &&
                ggml_get_op_params_i32(qkv, 0) == 0 && qk->src[0] == mm[0] && qk->src[1] == mm[1] && qkv->src[0] == qk &&
                qkv->src[1] == mm[2];
            const ggml_tensor * w[3];
            for (int g = 0; ok && g < 3; ++g) {
                ok = mm[g]->op == GGML_OP_MUL_MAT && mm[g]->src[1] == node->src[1] &&
                    ggml_get_op_params_i32(mm[g], 1) != GGML_HINT_SRC0_IS_HADAMARD;
                w[g] = mm[g]->src[0];
            }
            if (ok && ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops, outs, 1) &&
                    ggml_cuda_mul_mat_vec_q_concat_supported(w, 3, node->src[1], qkv,
                        ggml_cuda_info().devices[cuda_ctx->device].cc) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, i4 - i + 1, outs, 1)) {
                ggml_cuda_mul_mat_vec_q_concat(*cuda_ctx, w, 3, node->src[1], qkv);
                return i4 - i;
            }
        }
    }

    // Two MUL_MATs of one src1 by float weights of one shape, up to 4 views between them, that ggml_cuda_mul_mat runs on
    // mul_mat_vec_f one after the other (qwen35's ssm_beta and ssm_alpha at decode and verify): one launch runs both.
    // GGML_CUDA_MMVF_PAIR_LEGACY=1 launches them one by one.
    static const bool mmvf_pair_legacy = ggml_env_switch("GGML_CUDA_MMVF_PAIR_LEGACY");
    if (!mmvf_pair_legacy && node->op == GGML_OP_MUL_MAT && cuda_ctx->curr_stream_no == 0 &&
            cuda_ctx->stream_context().concurrent_events.empty()) {
        int j = i + 1;
        while (j < cgraph->n_nodes && j - i <= 4 && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        ggml_tensor * mm_b = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;

        // the second weights must not be the first output (or a view of it), which the launch writes while it reads them
        bool reads_first = false;
        for (const ggml_tensor * t = mm_b ? mm_b->src[0] : nullptr; t != nullptr; t = t->view_src) {
            reads_first = reads_first || t == node;
        }

        const int cc          = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const int warp_size   = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
        const int nsm         = ggml_cuda_info().devices[cuda_ctx->device].nsm;
        const int out_nodes[] = { i, j };
        if (mm_b && mm_b->op == GGML_OP_MUL_MAT && (mm_b->flags & GGML_TENSOR_FLAG_COMPUTE) && mm_b->src[1] == node->src[1] &&
                !reads_first && ggml_cuda_mul_mat_runs_mmvf(node, cc, warp_size, nsm) &&
                ggml_cuda_mul_mat_runs_mmvf(mm_b, cc, warp_size, nsm) &&
                ggml_cuda_mmvf_pair_supports(node->src[0], mm_b->src[0], node->src[1], node, mm_b) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, j - i + 1, out_nodes, 2)) {
            ggml_cuda_mul_mat_vec_f_pair(*cuda_ctx, node->src[0], mm_b->src[0], node->src[1], node, mm_b);
            return j - i;
        }
    }

    // A sublayer's DSV4_HC_POST and the front after it (the next sublayer's), where the front fuses on the Gram path: the
    // front's first kernel makes the streams the post makes and writes them, where the post was a launch of its own and
    // the front read them back. GGML_CUDA_HC_POST_FUSE_LEGACY=1 launches the post on its own.
    static const bool hc_post_fuse_legacy = ggml_env_switch("GGML_CUDA_HC_POST_FUSE_LEGACY") ||
                                            ggml_env_switch("GGML_CUDA_HC_PRE_FUSE_LEGACY");
    if (!hc_post_fuse_legacy && node->op == GGML_OP_DSV4_HC_POST &&
            cuda_ctx->curr_stream_no == 0 && cuda_ctx->stream_context().concurrent_events.empty()) {
        // the next node after j that is neither a view nor a no-op, or -1
        auto next = [&](int j) {
            if (j < 0) {
                return -1;
            }
            for (++j; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {
            }
            return j < cgraph->n_nodes ? j : -1;
        };
        const int i_flat = next(i);
        const int i_mm   = next(i_flat);
        const int i_w    = next(i_mm);
        const int i_pre  = next(i_w);
        const int i_rms  = next(i_pre);
        const int i_mul  = next(i_rms);
        if (i_mul >= 0) {
            ggml_tensor * flat = cgraph->nodes[i_flat];
            ggml_tensor * mm   = cgraph->nodes[i_mm];
            ggml_tensor * w    = cgraph->nodes[i_w];
            ggml_tensor * pre  = cgraph->nodes[i_pre];
            ggml_tensor * rms  = cgraph->nodes[i_rms];
            ggml_tensor * mul  = cgraph->nodes[i_mul];
            const ggml_op ops[]  = { GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_WEIGHTS,
                                     GGML_OP_DSV4_HC_PRE, GGML_OP_RMS_NORM, GGML_OP_MUL };
            const int     idxs[] = { i, i_flat, i_mm, i_w, i_pre, i_rms, i_mul };
            const int     outs[] = { i, i_w, i_mul };
            // the memory check is the front's: the post is the last reader of its inputs, so the allocator places the
            // weights or the normed mix over them in most sublayers, which the second kernel writes only after its PDL
            // wait, once the first has read them; the streams over them is dsv4_hc_post_pre_fused_supported's check
            if (flat->op == GGML_OP_RMS_NORM && mm->op == GGML_OP_MUL_MAT && mm->src[1] == flat &&
                    w->op == GGML_OP_DSV4_HC_WEIGHTS && w->src[0] == mm && pre->op == GGML_OP_DSV4_HC_PRE &&
                    rms->op == GGML_OP_RMS_NORM && rms->src[0] == pre && mul->op == GGML_OP_MUL &&
                    (mul->src[0] == rms) != (mul->src[1] == rms) &&
                    ggml_can_fuse_subgraph_ext(cgraph, idxs, 7, ops, outs, 3) &&
                    ggml_cuda_dsv4_hc_post_pre_fused_supported(node, flat, mm, w, pre, rms, mul) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i_flat, i_mul - i_flat + 1, outs + 1, 2)) {
                ggml_cuda_op_dsv4_hc_post_pre_fused(*cuda_ctx, node, flat, mm, w, pre, rms, mul);
                return i_mul - i;
            }
        }
    }

    // A DSV4_HC_POST and the next front's weightless RMS_NORM of its flat streams where the norm feeds a MUL_MAT on cuBLAS
    // in BF16, as at a prefill ubatch (the norm-and-cast pair below): the post's kernel, a block a token, holds the
    // token's streams as it writes them, so it sums their squares in the norm's order and writes the norm's BF16 copy as
    // well, where the norm was a launch of its own that read the streams back. GGML_CUDA_HC_POST_NORM_LEGACY=1 launches
    // them on their own.
    static const bool hc_post_norm_legacy = ggml_env_switch("GGML_CUDA_HC_POST_NORM_LEGACY");
    if (!hc_post_norm_legacy && node->op == GGML_OP_DSV4_HC_POST) {
        int i_rms = i + 1;
        while (i_rms < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[i_rms])) {
            ++i_rms;
        }
        const int i_mm = i_rms + 1;
        if (i_mm < cgraph->n_nodes) {
            ggml_tensor * rms     = cgraph->nodes[i_rms];
            ggml_tensor * mm      = cgraph->nodes[i_mm];
            const ggml_op ops[]   = { GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL_MAT };
            const int     idxs[]  = { i, i_rms, i_mm };
            const int     outs[]  = { i, i_mm };
            // the norm-and-cast pair's memory check: the post's kernel writes the post's output and the pool's copy, and the
            // MUL_MAT's launch after it may sit over the post's inputs as it may unfused
            const int     mm_out[] = { i_mm };
            if (rms->op == GGML_OP_RMS_NORM && mm->op == GGML_OP_MUL_MAT && mm->src[1] == rms && mm->src[0] != rms &&
                    ggml_can_fuse_subgraph_ext(cgraph, idxs, 3, ops, outs, 2) &&
                    ggml_cuda_dsv4_hc_post_norm_supported(node, rms) &&
                    ggml_cuda_mul_mat_runs_cublas_bf16(*cuda_ctx, mm) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i_rms, 2, mm_out, 1)) {
                ggml_cuda_pool_alloc<nv_bfloat16> y(cuda_ctx->pool(), ggml_nelements(rms));
                ggml_cuda_op_dsv4_hc_post_norm_bf16(*cuda_ctx, node, rms, y.get());
                ggml_cuda_mul_mat_cublas_bf16_src1(*cuda_ctx, mm, rms, y.get());
                return i_mm - i;
            }
        }
    }

    // The front of a hyper-connection cycle (DeepSeek V4, GLM-5.3) at a few tokens: the weightless RMS_NORM of the flat
    // streams, their MUL_MAT by hc_fn, DSV4_HC_WEIGHTS, DSV4_HC_PRE on its pre weights' view, and the RMS_NORM and MUL of
    // the sublayer's norm, in two kernels (ggml_cuda_op_dsv4_hc_pre_fused) where they were four to six launches, the
    // mat-vec one block a row. Views between them (the post and comb weights', which a model expands there) run as
    // ever: they are no-ops. GGML_CUDA_HC_PRE_FUSE_LEGACY=1 runs the nodes as before.
    static const bool hc_pre_fuse_legacy = ggml_env_switch("GGML_CUDA_HC_PRE_FUSE_LEGACY");
    if (!hc_pre_fuse_legacy && node->op == GGML_OP_RMS_NORM && cuda_ctx->curr_stream_no == 0 &&
            cuda_ctx->stream_context().concurrent_events.empty()) {
        // the next node after j that is neither a view nor a no-op, or -1
        auto next = [&](int j) {
            if (j < 0) {
                return -1;
            }
            for (++j; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {
            }
            return j < cgraph->n_nodes ? j : -1;
        };
        const int i_mm  = next(i);
        const int i_w   = next(i_mm);
        const int i_pre = next(i_w);
        const int i_rms = next(i_pre);
        const int i_mul = next(i_rms);
        if (i_mul >= 0) {
            ggml_tensor * mm  = cgraph->nodes[i_mm];
            ggml_tensor * w   = cgraph->nodes[i_w];
            ggml_tensor * pre = cgraph->nodes[i_pre];
            ggml_tensor * rms = cgraph->nodes[i_rms];
            ggml_tensor * mul = cgraph->nodes[i_mul];
            const ggml_op ops[]    = { GGML_OP_RMS_NORM, GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_WEIGHTS, GGML_OP_DSV4_HC_PRE,
                                       GGML_OP_RMS_NORM, GGML_OP_MUL };
            const int     idxs[]   = { i, i_mm, i_w, i_pre, i_rms, i_mul };
            const int     outs[]   = { i_w, i_mul };
            if (mm->op == GGML_OP_MUL_MAT && mm->src[1] == node && w->op == GGML_OP_DSV4_HC_WEIGHTS && w->src[0] == mm &&
                    pre->op == GGML_OP_DSV4_HC_PRE && rms->op == GGML_OP_RMS_NORM && rms->src[0] == pre &&
                    mul->op == GGML_OP_MUL && (mul->src[0] == rms) != (mul->src[1] == rms) &&
                    ggml_can_fuse_subgraph_ext(cgraph, idxs, 6, ops, outs, 2) &&
                    ggml_cuda_dsv4_hc_pre_fused_supported(node, mm, w, pre, rms, mul) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, i_mul - i + 1, outs, 2)) {
                ggml_cuda_op_dsv4_hc_pre_fused(*cuda_ctx, node, mm, w, pre, rms, mul);
                return i_mul - i;
            }
        }
    }

    // The back of a hyper-connection site at more tokens than the front above takes, where a GEMM made the mixes:
    // DSV4_HC_WEIGHTS, DSV4_HC_PRE on its pre weights' view, and the RMS_NORM and MUL of the sublayer's norm in one
    // launch (ggml_cuda_op_dsv4_hc_back_fused), where they were three that each read what the one before wrote: 90 sites
    // of a 69-row decode of GLM-5.3. The values are the three launches', bit for bit.
    // GGML_CUDA_HC_BACK_LEGACY=1 runs the nodes as before.
    static const bool hc_back_legacy = ggml_env_switch("GGML_CUDA_HC_BACK_LEGACY");
    if (!hc_back_legacy && node->op == GGML_OP_DSV4_HC_WEIGHTS && cuda_ctx->curr_stream_no == 0 &&
            cuda_ctx->stream_context().concurrent_events.empty()) {
        // the next node after j that is neither a view nor a no-op, or -1
        auto next = [&](int j) {
            if (j < 0) {
                return -1;
            }
            for (++j; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {
            }
            return j < cgraph->n_nodes ? j : -1;
        };
        const int i_pre = next(i);
        const int i_rms = next(i_pre);
        const int i_mul = next(i_rms);
        if (i_mul >= 0) {
            ggml_tensor * pre = cgraph->nodes[i_pre];
            ggml_tensor * rms = cgraph->nodes[i_rms];
            ggml_tensor * mul = cgraph->nodes[i_mul];
            const ggml_op ops[]  = { GGML_OP_DSV4_HC_WEIGHTS, GGML_OP_DSV4_HC_PRE, GGML_OP_RMS_NORM, GGML_OP_MUL };
            const int     idxs[] = { i, i_pre, i_rms, i_mul };
            const int     outs[] = { i, i_mul };
            if (pre->op == GGML_OP_DSV4_HC_PRE && pre->src[1]->view_src == node && rms->op == GGML_OP_RMS_NORM &&
                    rms->src[0] == pre && mul->op == GGML_OP_MUL && (mul->src[0] == rms) != (mul->src[1] == rms) &&
                    ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, outs, 2) &&
                    ggml_cuda_dsv4_hc_back_fused_supported(node, pre, rms, mul) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, i_mul - i + 1, outs, 2)) {
                ggml_cuda_op_dsv4_hc_back_fused(*cuda_ctx, node, pre, rms, mul);
                return i_mul - i;
            }
        }
    }

    // A weightless RMS_NORM read only by a MUL_MAT that runs on mul_mat_vec_f (the hyper-connection mixes of DeepSeek V4
    // and GLM-5.3, hc_fn times the normalized streams): the matvec reads the norm's input and scales its dot products by
    // the norm's scale, one per column, so the normalized copy is neither written nor read.
    // GGML_CUDA_RMS_NORM_MMVF_LEGACY=1 launches the norm on its own.
    static const bool rms_norm_mmvf_legacy = ggml_env_switch("GGML_CUDA_RMS_NORM_MMVF_LEGACY");
    if (!rms_norm_mmvf_legacy && node->op == GGML_OP_RMS_NORM && i + 1 < cgraph->n_nodes) {
        ggml_tensor       * mm = cgraph->nodes[i + 1];
        const ggml_tensor * x  = node->src[0];
        const ggml_op ops[]    = { GGML_OP_RMS_NORM, GGML_OP_MUL_MAT };
        const int out_nodes[]  = { i + 1 };
        // ggml_can_fuse wants every node the shape of the one before it; the subgraph check counts the norm's readers only
        if (mm->op == GGML_OP_MUL_MAT && mm->src[1] == node && mm->src[0] != node && x->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(x) && ggml_can_fuse_subgraph(cgraph, i, 2, ops, out_nodes, 1) &&
                ggml_cuda_should_fuse_mul_mat_vec_f(mm, /*gate =*/ nullptr) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_nodes, 1)) {
            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.rms_norm = node;
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, mm->src[0], x, /*ids =*/ nullptr, mm, &fusion_data);
            return 1;
        }
    }

    // The same pair at a prefill ubatch's columns, where the MUL_MAT runs on cuBLAS in BF16 and casts the norm's F32
    // output to BF16 before its GEMM: the norm writes that BF16 copy itself, the F32 one is neither written nor read, and
    // cuBLAS reads the same values it would have cast (GLM-5.3's hc mixes: the norm and the cast were 94 % of norm, cast
    // and GEMM, around a 21 us GEMM). GGML_CUDA_RMS_NORM_BF16_LEGACY=1 runs the norm and the cast on their own.
    static const bool rms_norm_bf16_legacy = ggml_env_switch("GGML_CUDA_RMS_NORM_BF16_LEGACY");
    if (!rms_norm_bf16_legacy && node->op == GGML_OP_RMS_NORM && i + 1 < cgraph->n_nodes) {
        ggml_tensor       * mm = cgraph->nodes[i + 1];
        const ggml_tensor * x  = node->src[0];
        const ggml_op ops[]    = { GGML_OP_RMS_NORM, GGML_OP_MUL_MAT };
        const int out_nodes[]  = { i + 1 };
        if (mm->op == GGML_OP_MUL_MAT && mm->src[1] == node && mm->src[0] != node && x->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(node) && ggml_can_fuse_subgraph(cgraph, i, 2, ops, out_nodes, 1) &&
                ggml_cuda_mul_mat_runs_cublas_bf16(*cuda_ctx, mm) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_nodes, 1)) {
            ggml_cuda_pool_alloc<nv_bfloat16> y(cuda_ctx->pool(), ggml_nelements(node));
            ggml_cuda_op_rms_norm_bf16(*cuda_ctx, node, y.get());
            ggml_cuda_mul_mat_cublas_bf16_src1(*cuda_ctx, mm, node, y.get());
            return 1;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    // GGML_CUDA_RMS_NORM_GATE_LEGACY=1: the gated norm's GLU runs on its own after the fused RMS_NORM -> MUL
    static const bool rms_norm_gate_legacy = ggml_env_switch("GGML_CUDA_RMS_NORM_GATE_LEGACY");
    if (!rms_norm_gate_legacy && ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_GLU }, {})) {
        ggml_cuda_op_rms_norm_mul_gate_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    // CONT of a view + the unary + MUL below (qwen35's attention gate, every other head's slice of the joint Q/gate
    // projection): the fused unary + mul reads the view in place, so the copy is not made.
    // GGML_CUDA_UNARY_MUL_VIEW_LEGACY=1 makes the copy first.
    static const bool unary_mul_view_legacy = ggml_env_switch("GGML_CUDA_UNARY_MUL_VIEW_LEGACY");
    if (!unary_mul_view_legacy && node->op == GGML_OP_CONT && i + 2 < cgraph->n_nodes) {
        ggml_tensor * unary = cgraph->nodes[i + 1];
        ggml_tensor * mul   = cgraph->nodes[i + 2];
        const ggml_op ops[]       = { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL };
        const int     out_nodes[] = { i + 2 };
        if (unary->op == GGML_OP_UNARY && unary->src[0] == node && mul->op == GGML_OP_MUL &&
                (mul->src[0] == unary || mul->src[1] == unary) && ggml_can_fuse_subgraph(cgraph, i, 3, ops, out_nodes, 1) &&
                ggml_cuda_op_unary_mul_view(*cuda_ctx, node->src[0], unary, mul)) {
            return 2;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    return 0;
}

// the nodes after i that the launch at i consumed, marked inside i's NVTX range
static void ggml_cuda_nvtx_mark_fused(const ggml_cgraph * cgraph, const int i, const int n) {
    if (!ggml_cuda_nvtx_enabled()) {
        return;
    }
    for (int j = i + 1; j <= i + n; ++j) {
        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ggml_cuda_nvtx_mark_fused(cgraph->nodes[j]);
        }
    }
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const ggml_cuda_graph_key & graph_key) {
    bool graph_evaluated_or_captured = false;
#ifdef USE_CUDA_GRAPH
    cudaGraph_t previous_graph = nullptr;
#endif

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    struct gb10_shared_q8_entry {
        const ggml_tensor * src1;
        ggml_type type;
        ggml_cuda_pool_alloc<char> * data;
        bool quantized = false;
        int remaining = 0;
    };
    std::vector<gb10_shared_q8_entry> gb10_shared_q8;

    // a few-row MMQ copy of an F32 input shared by the MUL_MATs that read it for one weight type: the first reader
    // quantizes it in the type's few-row layout, the later readers take the copy. The shape and strides stand in the
    // entry, so views of one buffer at different shapes do not meet. A node that writes over the input stales the copy.
    struct mmq_few_shared_q8_entry {
        const ggml_tensor * src1;
        ggml_type           type;
        ggml_cuda_pool_alloc<char> * data;
        int64_t ne10;
        int64_t ne11;
        int64_t ne12;
        int64_t ne13;
        size_t  nb11;
        size_t  nb12;
        size_t  nb13;
        size_t  nbytes; // the input's whole extent
        bool    quantized = false;
    };
    std::vector<mmq_few_shared_q8_entry> mmq_few_shared_q8;

    struct gb10_virtual_rms_entry {
        const ggml_tensor * normalized;
        ggml_tensor * residual;
        const ggml_tensor * weight;
        ggml_type type;
        ggml_cuda_pool_alloc<char> * row_scale;
        int remaining;
    };
    std::vector<gb10_virtual_rms_entry> gb10_virtual_rms;
    // Keep every persistent pool allocation in true allocation order. The VMM
    // scratch pool is stack-like, so all releases happen globally in reverse.
    std::vector<std::unique_ptr<ggml_cuda_pool_alloc<char>>> gb10_pool_allocations;

    // counted at the first read, so an evaluation that never reaches the GB10 shared Q8 path (another GPU, a replayed CUDA graph) does not build the map
    // GGML_CUDA_GB10_Q8_COUNT_LEGACY=1: counted on every evaluation, as before
    static const bool gb10_q8_count_legacy = ggml_env_switch("GGML_CUDA_GB10_Q8_COUNT_LEGACY");
    std::map<const ggml_tensor *, std::array<int, GGML_TYPE_COUNT>> gb10_shared_q8_consumer_counts;
    bool gb10_shared_q8_counted = false;
    const auto gb10_shared_q8_count = [&]() {
        for (int j = 0; j < cgraph->n_nodes; ++j) {
            const ggml_tensor * candidate = cgraph->nodes[j];
            if (candidate->op == GGML_OP_MUL_MAT && candidate->src[0] && candidate->src[1]) {
                ++gb10_shared_q8_consumer_counts[candidate->src[1]][candidate->src[0]->type];
            }
        }
        gb10_shared_q8_counted = true;
    };
    if (gb10_q8_count_legacy) {
        gb10_shared_q8_count();
    }
    const auto gb10_shared_q8_consumer_count = [&](const ggml_tensor * src1, ggml_type type) {
        if (!gb10_shared_q8_counted) {
            gb10_shared_q8_count();
        }
        const auto it = gb10_shared_q8_consumer_counts.find(src1);
        return it == gb10_shared_q8_consumer_counts.end() ? 0 : it->second[type];
    };

    // An F32 input that two or more quantized MUL_MAT / MUL_MAT_ID read at mul_mat_vec_q's columns is quantized once
    // (ggml_cuda_mmvq_shared_q8_1): its copy is made before its first reader and held to the end of the evaluation, and
    // the readers are counted by the input's first byte at the first candidate. Off while the graph has concurrent streams.
    // GGML_CUDA_MMVQ_SHARED_Q8_1_LEGACY=1 quantizes it at each reader.
    // GGML_CUDA_MMVQ_Q8_1_PRODUCER_LEGACY=1: no kernel writes a copy beside its output, the first reader quantizes it
    static const bool mmvq_shared_q8_1_legacy   = ggml_env_switch("GGML_CUDA_MMVQ_SHARED_Q8_1_LEGACY");
    static const bool mmvq_q8_1_producer_legacy = ggml_env_switch("GGML_CUDA_MMVQ_Q8_1_PRODUCER_LEGACY");
    static const bool mmvq_few_shared_q8_legacy = ggml_env_switch("GGML_CUDA_MMVQ_FEW_SHARED_Q8_1_LEGACY");
    // read at each evaluation, so that one process can compare the two ways (a context's backend captures its own graphs)
    const bool mmq_few_group_legacy = ggml_env_switch("GGML_CUDA_MMQ_FEW_GROUP_LEGACY") || ggml_cuda_fusion_disabled();
    const auto mmvq_shared_q8_1_candidate = [](const ggml_tensor * node) {
        if ((node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) || node->src[0] == nullptr ||
                node->src[1] == nullptr || !ggml_is_quantized(node->src[0]->type) || node->src[1]->type != GGML_TYPE_F32 ||
                (node->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD)) {
            return false;
        }
        // mul_mat_vec_q's columns: a MUL_MAT's src1 rows, a MUL_MAT_ID's tokens
        return (node->op == GGML_OP_MUL_MAT ? node->src[1]->ne[1] : node->src[1]->ne[2]) <= MMVQ_MAX_BATCH_SIZE;
    };
    std::unordered_map<const void *, int> mmvq_shared_q8_1_readers;
    bool mmvq_shared_q8_1_counted = false;
    const auto mmvq_shared_q8_1_reader_count = [&](const ggml_tensor * src1) {
        if (!mmvq_shared_q8_1_counted) {
            for (int j = 0; j < cgraph->n_nodes; ++j) {
                const ggml_tensor * candidate = cgraph->nodes[j];
                if ((candidate->flags & GGML_TENSOR_FLAG_COMPUTE) && mmvq_shared_q8_1_candidate(candidate)) {
                    ++mmvq_shared_q8_1_readers[candidate->src[1]->data];
                }
            }
            mmvq_shared_q8_1_counted = true;
        }
        const auto it = mmvq_shared_q8_1_readers.find(src1->data);
        return it == mmvq_shared_q8_1_readers.end() ? 0 : it->second;
    };

    // the few-row readers of one input, by its weight type: an over-count only makes a copy nobody but the first
    // reader takes, so the candidates need no dispatch checks here
    std::map<const ggml_tensor *, std::array<int, GGML_TYPE_COUNT>> mmq_few_shared_q8_counts;
    bool mmq_few_shared_q8_counted = false;
    const auto mmq_few_shared_q8_count = [&]() {
        for (int j = 0; j < cgraph->n_nodes; ++j) {
            const ggml_tensor * candidate = cgraph->nodes[j];
            if (candidate->op == GGML_OP_MUL_MAT && candidate->src[0] && candidate->src[1] &&
                    ggml_is_quantized(candidate->src[0]->type) && candidate->src[1]->type == GGML_TYPE_F32) {
                ++mmq_few_shared_q8_counts[candidate->src[1]][candidate->src[0]->type];
            }
        }
        mmq_few_shared_q8_counted = true;
    };
    const auto mmq_few_shared_q8_consumer_count = [&](const ggml_tensor * src1, ggml_type type) {
        if (!mmq_few_shared_q8_counted) {
            mmq_few_shared_q8_count();
        }
        const auto it = mmq_few_shared_q8_counts.find(src1);
        return it == mmq_few_shared_q8_counts.end() ? 0 : it->second[type];
    };
    cuda_ctx->mmvq_shared_q8_1.reset();
    std::fill(std::begin(cuda_ctx->mmvq_moe_ids), std::end(cuda_ctx->mmvq_moe_ids), nullptr);

    static const bool virtual_rms_q8_enabled = [] {
        const char * env = getenv("GGML_CUDA_GB10_VIRTUAL_RMS_Q8");
        return !env || std::atoi(env) != 0;
    }();
    static const bool shared_q8_enabled = [] {
        const char * env = getenv("GGML_CUDA_GB10_SHARED_Q8");
        return !env || std::atoi(env) != 0;
    }();

    bool concurrent_event_counter = false;
    const bool capturing_eval = use_cuda_graph || cuda_ctx->outer_capture;
    const bool counter_sync_legacy = ggml_env_switch("GGML_CUDA_COUNTER_SYNC_LEGACY");

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            if (!capturing_eval && !counter_sync_legacy && cuda_ctx->arrival_counters.ptr != nullptr) {
                const uint32_t target = ggml_cuda_arrival_signal(*cuda_ctx, ggml_cuda_arrival_counters::SLOT_FORK, main_stream);
                for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                    cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                    ggml_cuda_arrival_wait(*cuda_ctx, ggml_cuda_arrival_counters::SLOT_FORK, target, stream);
                }
                concurrent_event_counter = true;
            } else {
                CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

                for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                    cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                    CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
                }
                concurrent_event_counter = false;
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        for (auto & entry : gb10_shared_q8) {
            entry.quantized = false;
            entry.remaining = gb10_shared_q8_consumer_count(entry.src1, entry.type);
        }
        for (auto & entry : cuda_ctx->mmvq_shared_q8_1.entries) {
            entry.quantized = false;
        }
        for (auto & entry : mmq_few_shared_q8) {
            entry.quantized = false;
        }
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            cuda_ctx->gdn_gathers().reset();
            cuda_ctx->ssm_conv_updates().reset();
            cuda_ctx->short_conv_windows().reset();
            cuda_ctx->fattn_kv_live().reset();

            for (int j = 0; j < cgraph->n_nodes; ++j) {
                ggml_cuda_try_ssm_conv_state_update(*cuda_ctx, cgraph, j);
                ggml_cuda_try_short_conv_window(*cuda_ctx, cgraph, j);
            }
            ggml_cuda_moe_fuse_plan(*cuda_ctx, cgraph, gb10_pool_allocations);
            const std::vector<ggml_cuda_pq2_prefetch> pq2_plan = ggml_cuda_pq2_prefetch_plan(*cuda_ctx, cgraph);

            // the paced L2 issuer beside the graph (ggml_cuda_l2_issue_plan_of): an issue starts once its heavy launch has
            // been enqueued, at the first node after it; none while the graph has concurrent streams, and none into the
            // next graph while this one is captured alone (its capture must join every fork before it ends)
            const ggml_cuda_l2_issue_plan l2_plan = should_launch_concurrent_events ? ggml_cuda_l2_issue_plan{} :
                ggml_cuda_l2_issue_plan_of(*cuda_ctx, cgraph, use_cuda_graph ? nullptr : cuda_ctx->l2_graph_next);
            const ggml_cuda_l2_expert_warm_plan l2_expert_plan = should_launch_concurrent_events ? ggml_cuda_l2_expert_warm_plan{} :
                ggml_cuda_l2_expert_warm_plan_of(*cuda_ctx, cgraph);
            size_t l2_expert_next = 0;
            int    l2_due         = -1;
            bool   l2_crossed     = false;
            const auto l2_issue_due = [&](const int i) {
                if (l2_due >= 0 && i > l2_plan.issues[l2_due].last) {
                    ggml_cuda_l2_issue_fork(*cuda_ctx, l2_plan.issues[l2_due].ranges, l2_plan.rate_gbs, capturing_eval);
                    l2_crossed = l2_plan.issues[l2_due].crosses;
                    l2_due     = -1;
                }
                if (i < (int) l2_plan.at.size() && l2_plan.at[i] >= 0) {
                    l2_due = l2_plan.at[i];
                }
                while (l2_expert_next < l2_expert_plan.entries.size() &&
                        i > l2_expert_plan.entries[l2_expert_next].trigger_after) {
                    const auto & entry = l2_expert_plan.entries[l2_expert_next];
                    if (i <= entry.consumer_idx && ggml_cuda_l2_expert_warm_fork(*cuda_ctx, entry,
                            l2_expert_plan.dose_mib, l2_expert_plan.rate_gbs, capturing_eval)) {
                        l2_crossed = false;
                    }
                    ++l2_expert_next;
                }
            };

            int mmvq_shared_q8_1_seen = 0; // the nodes before it have been checked for writes over a q8_1 copy's input

            // the copies whose producers write them (a hyper-connection front's normed mix with a quantized reader), made
            // before any node runs: one a key, which each of its producers writes in turn
            if (!mmvq_shared_q8_1_legacy && !mmvq_q8_1_producer_legacy && !should_launch_concurrent_events) {
                ggml_cuda_mmvq_shared_q8_1 & shared = cuda_ctx->mmvq_shared_q8_1;
                for (int j = 0; j < cgraph->n_nodes; ++j) {
                    const ggml_tensor * node = cgraph->nodes[j];
                    ggml_cuda_mmvq_shared_q8_1::key k;
                    if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE) || !ggml_cuda_dsv4_hc_writes_q8_1(node) ||
                            mmvq_shared_q8_1_reader_count(node) == 0 || !ggml_cuda_mmvq_shared_q8_1::key_of(node, k)) {
                        continue;
                    }
                    if (shared.find_any(node) == nullptr) {
                        const size_t size = ggml_cuda_mmvq_shared_q8_1::q8_1_size(k);
                        auto data = std::make_unique<ggml_cuda_pool_alloc<char>>(cuda_ctx->pool(), size);
                        shared.entries.push_back({ k, data->get(), size, false });
                        gb10_pool_allocations.push_back(std::move(data));
                    }
                    shared.producers[node] = j;
                }
            }

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        if (concurrent_event_counter && cuda_ctx->arrival_counters.ptr != nullptr) {
                            uint32_t join_target = 0;
                            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                                join_target = ggml_cuda_arrival_signal(
                                    *cuda_ctx, ggml_cuda_arrival_counters::SLOT_JOIN, cuda_ctx->stream(cuda_ctx->device, i));
                            }
                            if (concurrent_event->n_streams > 0) {
                                ggml_cuda_arrival_wait(
                                    *cuda_ctx, ggml_cuda_arrival_counters::SLOT_JOIN, join_target, cuda_ctx->stream());
                            }
                        } else {
                            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                                // Wait on join events of forked streams in the main stream
                                CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                           cuda_ctx->stream(cuda_ctx->device, i)));
                                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                            }
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                        concurrent_event_counter   = false;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                l2_issue_due(i);

                // the nodes since the last iteration have run (or were fused, or folded into a node that ran), and a q8_1
                // copy of an input any of them wrote over is stale
                if (!cuda_ctx->mmvq_shared_q8_1.entries.empty() || !mmq_few_shared_q8.empty()) {
                    for (int k = mmvq_shared_q8_1_seen; k < i; ++k) {
                        const ggml_tensor * ran = cgraph->nodes[k];
                        if (!ggml_cuda_is_view_or_noop(ran) && (ran->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                            cuda_ctx->mmvq_shared_q8_1.written((const char *) ran->data, ggml_nbytes(ran), k);
                            if (!mmq_few_shared_q8.empty()) {
                                const char * wrote      = (const char *) ran->data;
                                const size_t wrote_bytes = ggml_nbytes(ran);
                                for (auto & entry : mmq_few_shared_q8) {
                                    const char * in = (const char *) entry.src1->data;
                                    if (entry.quantized && wrote < in + (ptrdiff_t) entry.nbytes && in < wrote + (ptrdiff_t) wrote_bytes) {
                                        entry.quantized = false;
                                    }
                                }
                            }
                        }
                    }
                }
                mmvq_shared_q8_1_seen          = i;
                cuda_ctx->mmvq_shared_q8_1.head = nullptr;

                if (node == cuda_ctx->ar_hc_completed) {
                    cuda_ctx->ar_hc_completed = nullptr;
                    continue; // the collective ran the consumer; host bookkeeping still applies
                }

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                // the recurrent-state gather whose only reader is a GATED_DELTA_NET (its kernel reads the cache rows), and
                // the conv-state chain: its GET_ROWS here, its CONCAT and snapshot CPYs as they come; the SSM_CONV runs all of it
                if (ggml_cuda_node_is_folded(*cuda_ctx, cgraph, i, is_concurrent_event_active)) {
                    continue;
                }

                const ggml_cuda_nvtx_range nvtx_node(node);
                cuda_ctx->pq2_next = pq2_plan.empty() ? ggml_cuda_pq2_prefetch{} : pq2_plan[i];

                // The normalized pre-attention residual is consumed only by a
                // group of low-bit projections. Preserve residual + one scale per
                // row and let their shared Q8 quantizer apply the norm weight.
                const int virtual_rms_cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                if (virtual_rms_q8_enabled && virtual_rms_cc == GGML_CUDA_CC_GB10 && !is_concurrent_event_active &&
                        node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes) {
                    ggml_tensor * rms = cgraph->nodes[i + 1];
                    ggml_tensor * mul = cgraph->nodes[i + 2];
                    const ggml_op ops[] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
                    const int out_nodes[] = { i, i + 2 };
                    const ggml_tensor * weight = mul->src[0] == rms ? mul->src[1] : mul->src[0];
                    int consumers = 0;
                    ggml_type consumer_type = GGML_TYPE_COUNT;
                    bool consumers_ok = true;
                    for (int j = i + 3; j < cgraph->n_nodes; ++j) {
                        ggml_tensor * consumer = cgraph->nodes[j];
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            if (consumer->src[s] != mul) {
                                continue;
                            }
                            const bool is_mmq = s == 1 && consumer->op == GGML_OP_MUL_MAT && consumer->src[0] &&
                                (consumer->src[0]->type == GGML_TYPE_Q1_0 ||
                                 consumer->src[0]->type == GGML_TYPE_Q2_0 ||
                                 consumer->src[0]->type == GGML_TYPE_PQ2_0) &&
                                ggml_cuda_should_use_mmq(consumer->src[0]->type, virtual_rms_cc, mul->ne[1], 0);
                            if (!is_mmq || (consumers > 0 && consumer_type != consumer->src[0]->type)) {
                                consumers_ok = false;
                            } else {
                                consumer_type = consumer->src[0]->type;
                                ++consumers;
                            }
                        }
                    }
                    if (consumers_ok && consumers > 1 && rms->op == GGML_OP_RMS_NORM &&
                            mul->op == GGML_OP_MUL && (mul->src[0] == rms || mul->src[1] == rms) &&
                            rms->src[0] == node && node->src[0] && node->src[1] && weight &&
                            node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
                            node->src[1]->type == GGML_TYPE_F32 && rms->type == GGML_TYPE_F32 &&
                            mul->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 &&
                            ggml_are_same_shape(node->src[0], node->src[1]) &&
                            ggml_are_same_shape(node, rms) && ggml_is_contiguous(node->src[0]) &&
                            ggml_is_contiguous(node->src[1]) && ggml_is_contiguous(node) &&
                            ggml_is_contiguous(mul) && ggml_is_contiguous(weight) &&
                            weight->ne[0] == node->ne[0] && ggml_nrows(weight) == 1 && node->ne[1] >= 32 &&
                            ggml_can_fuse_subgraph(cgraph, i, 3, ops, out_nodes, 2) &&
                            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_nodes, 2)) {
                        auto row_scale = std::make_unique<ggml_cuda_pool_alloc<char>>(
                            cuda_ctx->pool(), ggml_nrows(node)*sizeof(float));
                        ggml_cuda_pool_alloc<char> * row_scale_ptr = row_scale.get();
                        gb10_pool_allocations.push_back(std::move(row_scale));
                        ggml_cuda_op_add_rms_norm_scale_fused(
                            *cuda_ctx, node, rms, (float *) row_scale_ptr->get());
                        gb10_virtual_rms.push_back({ mul, node, weight, consumer_type, row_scale_ptr, consumers });
                        ggml_cuda_nvtx_mark_fused(cgraph, i, 2);
                        i += 2;
                        continue;
                    }
                }

                // a MUL_MAT whose input other MUL_MATs read too, or has a copy already, leads its group: the first to run
                // makes the input's copy where no producer has
                if (!mmvq_shared_q8_1_legacy && !should_launch_concurrent_events && mmvq_shared_q8_1_candidate(node) &&
                        (mmvq_shared_q8_1_reader_count(node->src[1]) > 1 || (!mmvq_q8_1_producer_legacy &&
                             cuda_ctx->mmvq_shared_q8_1.find_any(node->src[1]) != nullptr))) {
                    ggml_cuda_mmvq_shared_q8_1 & shared = cuda_ctx->mmvq_shared_q8_1;
                    ggml_cuda_mmvq_shared_q8_1::key k;
                    if (ggml_cuda_mmvq_shared_q8_1::key_of(node->src[1], k)) {
                        shared.head = node;
                        if (shared.find(node->src[1]) == nullptr) {
                            const size_t size = ggml_cuda_mmvq_shared_q8_1::q8_1_size(k);
                            auto data = std::make_unique<ggml_cuda_pool_alloc<char>>(cuda_ctx->pool(), size);
                            shared.entries.push_back({ k, data->get(), size, false });
                            gb10_pool_allocations.push_back(std::move(data));
                        }
                    }
                }

                int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i, !should_launch_concurrent_events);

                if (nodes_to_skip != 0) {
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    ggml_cuda_nvtx_mark_fused(cgraph, i, nodes_to_skip);
                    i += nodes_to_skip;
                    continue;
                }

                // Several Qwen3.5 attention projections consume the exact same
                // normalized activation. Quantize it once per graph execution and
                // reuse the Q8 tile for the later MMQs on the same CUDA stream.
                const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                if (shared_q8_enabled && cc == GGML_CUDA_CC_GB10 && !is_concurrent_event_active &&
                        node->op == GGML_OP_MUL_MAT && node->src[0] && node->src[1] &&
                        node->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(node->src[1]) &&
                        node->src[1]->ne[1] >= 32 &&
                        (node->src[0]->type == GGML_TYPE_Q1_0 ||
                         node->src[0]->type == GGML_TYPE_Q2_0 ||
                         node->src[0]->type == GGML_TYPE_PQ2_0) &&
                        ggml_cuda_should_use_mmq(node->src[0]->type, cc, node->src[1]->ne[1], 0) &&
                        gb10_shared_q8_consumer_count(node->src[1], node->src[0]->type) > 1) {
                    auto virtual_it = std::find_if(gb10_virtual_rms.begin(), gb10_virtual_rms.end(), [&](const auto & entry) {
                        return entry.normalized == node->src[1] && entry.type == node->src[0]->type;
                    });
                    const bool virtual_rms = virtual_it != gb10_virtual_rms.end() && virtual_it->row_scale;
                    auto it = std::find_if(gb10_shared_q8.begin(), gb10_shared_q8.end(), [&](const auto & entry) {
                        return entry.src1 == node->src[1] && entry.type == node->src[0]->type;
                    });
                    if (it == gb10_shared_q8.end()) {
                        auto data = std::make_unique<ggml_cuda_pool_alloc<char>>(cuda_ctx->pool(),
                                ggml_cuda_mul_mat_q_q8_size(node->src[0], node->src[1]));
                        ggml_cuda_pool_alloc<char> * data_ptr = data.get();
                        gb10_pool_allocations.push_back(std::move(data));
                        gb10_shared_q8.push_back({ node->src[1], node->src[0]->type, data_ptr, false,
                                gb10_shared_q8_consumer_count(node->src[1], node->src[0]->type) });
                        it = std::prev(gb10_shared_q8.end());
                    }
                    ggml_cuda_mul_mat_q(*cuda_ctx, node->src[0], virtual_rms ? virtual_it->residual : node->src[1],
                            nullptr, node, nullptr, virtual_rms ? virtual_it->weight : nullptr, nullptr,
                            it->data->get(), !it->quantized,
                            virtual_rms ? (float *) virtual_it->row_scale->get() : nullptr);
                    it->quantized = true;
                    --it->remaining;
                    if (virtual_rms) {
                        --virtual_it->remaining;
                    }
                    if (!is_concurrent_event_active) {
                        try_launch_concurrent_event(node);
                    }
                    continue;
                }

                // An F32 input that several few-row MMQ MUL_MATs read for one weight type is quantized once in the
                // type's few-row layout: the first reader makes the copy, the later readers take it. Writes over the
                // input stale the copy, checked above. GGML_CUDA_MMVQ_FEW_SHARED_Q8_1_LEGACY=1 quantizes it at each
                // reader.
                if (!mmvq_few_shared_q8_legacy && !should_launch_concurrent_events && !is_concurrent_event_active &&
                        node->op == GGML_OP_MUL_MAT && node->src[0] && node->src[1] &&
                        node->src[1]->type == GGML_TYPE_F32 && ggml_is_quantized(node->src[0]->type) &&
                        mmq_few_shared_q8_consumer_count(node->src[1], node->src[0]->type) > 1 &&
                        ggml_cuda_should_use_mmq_few(node->src[0], node->src[1], nullptr, cc)) {
                    const ggml_tensor * s1 = node->src[1];
                    auto it = std::find_if(mmq_few_shared_q8.begin(), mmq_few_shared_q8.end(),
                        [&](const mmq_few_shared_q8_entry & e) {
                            return e.src1 == s1 && e.type == node->src[0]->type && e.ne10 == s1->ne[0] && e.ne11 == s1->ne[1] &&
                                e.ne12 == s1->ne[2] && e.ne13 == s1->ne[3] && e.nb11 == size_t(s1->nb[1]) &&
                                e.nb12 == size_t(s1->nb[2]) && e.nb13 == size_t(s1->nb[3]);
                        });
                    if (it == mmq_few_shared_q8.end()) {
                        auto data = std::make_unique<ggml_cuda_pool_alloc<char>>(cuda_ctx->pool(),
                                ggml_cuda_mmq_few_shared_q8_size(node->src[0], node->src[1]));
                        ggml_cuda_pool_alloc<char> * data_ptr = data.get();
                        gb10_pool_allocations.push_back(std::move(data));
                        mmq_few_shared_q8.push_back({ s1, node->src[0]->type, data_ptr,
                            s1->ne[0], s1->ne[1], s1->ne[2], s1->ne[3],
                            size_t(s1->nb[1]), size_t(s1->nb[2]), size_t(s1->nb[3]), ggml_nbytes(s1), false });
                        it = std::prev(mmq_few_shared_q8.end());
                    }
                    const bool need_quantize = !it->quantized;

                    // The MUL_MATs right after it (views aside) that read the same input by weights of its type at its
                    // tile shape run with it as one launch over all their row tiles (ggml_cuda_mul_mat_q_few_group), each
                    // output the same bit for bit: Inkling 2's q, rel, sink, gate and (sliding layers) k products, which
                    // its graph puts next to each other. A MUL_MAT that an ADD, MUL or GLU right after it reads stays out,
                    // for the fusions of those. GGML_CUDA_MMQ_FEW_GROUP_LEGACY=1: one launch each.
                    const auto group_member = [&](const int j) {
                        const ggml_tensor * mm = cgraph->nodes[j];
                        const ggml_tensor * w  = mm->src[0];
                        return mm->op == GGML_OP_MUL_MAT && (mm->flags & GGML_TENSOR_FLAG_COMPUTE) && mm->src[1] == s1 &&
                            ggml_get_op_params_i32(mm, 1) == GGML_HINT_NONE && w->buffer &&
                            ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                            ggml_cuda_should_use_mmq_few(w, s1, nullptr, cc) && ggml_cuda_mmq_few_group_fits(node, mm) &&
                            !ggml_cuda_pq2_mma_group_fusion_follows(cgraph, j);
                    };
                    ggml_tensor * group[MMQ_FEW_GROUP_MAX] = { node };
                    int n_group = 1;
                    int last    = i;
                    if (!mmq_few_group_legacy && group_member(i)) {
                        for (int j = i + 1; j < cgraph->n_nodes && n_group < MMQ_FEW_GROUP_MAX; ++j) {
                            if (ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                                continue;
                            }
                            if (!group_member(j)) {
                                break;
                            }
                            group[n_group++] = cgraph->nodes[j];
                            last = j;
                        }
                    }
                    // the outputs are written together: none may lie over the input, a weight or another output
                    for (int a = 0; a < n_group && n_group > 1; ++a) {
                        for (int b = 0; b < n_group; ++b) {
                            if (ggml_cuda_spans_overlap(group[a], s1) || ggml_cuda_spans_overlap(group[a], group[b]->src[0]) ||
                                    (a != b && ggml_cuda_spans_overlap(group[a], group[b]))) {
                                n_group = 1;
                                break;
                            }
                        }
                    }
                    if (n_group > 1) {
                        ggml_cuda_mul_mat_q_few_group(*cuda_ctx, group, n_group, it->data->get(), need_quantize);
                        it->quantized = true;
                        ggml_cuda_nvtx_mark_fused(cgraph, i, last - i);
                        i = last;
                        continue;
                    }
                    ggml_cuda_mul_mat_q_few(*cuda_ctx, node->src[0], node->src[1], nullptr, node, it->data->get(), need_quantize);
                    it->quantized = true;
                    if (!is_concurrent_event_active) {
                        try_launch_concurrent_event(node);
                    }
                    continue;
                }

#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
            cuda_ctx->pq2_next = {};
            l2_issue_due(cgraph->n_nodes);
            if (!l2_crossed) { // an issue into the next graph is waited for later, never before the all-reduce between
                ggml_cuda_l2_issue_join(*cuda_ctx);
            }
        }

#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
            // CUPTI's update callbacks inspect the executable's original graph and nodes.
            // Keep that source alive until the executable has adopted the new capture.
            previous_graph = graph->graph;
            graph->graph = nullptr;

            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            CUDA_CHECK(cudaGraphGetNodes(graph->graph, nullptr, &graph->num_nodes));
#if defined(GGML_CUDA_USE_L2_WINDOW)
            ggml_cuda_l2_persist_check(*cuda_ctx, graph->graph);
#endif // defined(GGML_CUDA_USE_L2_WINDOW)
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        const cudaGraph_t instance_source = graph->instance_source;
        // An executable made for this capture just now, instantiated from it or recycled and updated to it
        // (ggml_cuda_graph_adopt), has nothing to be updated to: only one kept from an earlier capture has.
        if (graph->instance == nullptr) { // Create executable graph from captured graph.
            ggml_cuda_graph_instantiate(cuda_ctx, graph);
        } else if (cuda_graph_update_required) {
            ggml_cuda_graph_update_executable(cuda_ctx, graph_key);
        }
        if (cuda_graph_update_required) {
            cuda_ctx->cuda_graph_account(graph); // a capture's nodes may differ from the one before
        }
        // The instantiation source is either still owned by the executable or was released
        // when a failed update replaced that executable. Only an intermediate capture is ours.
        if (previous_graph != nullptr && previous_graph != instance_source) {
            CUDA_CHECK(cudaGraphDestroy(previous_graph));
        }
        // Launch graph
        ggml_cuda_l2_issue_join(*cuda_ctx); // order replay snapshot writes after any uncaptured side-stream readers
        GGML_ASSERT(graph->exec_state == ggml_cuda_graph_exec_state::Ready ||
                    graph->exec_state == ggml_cuda_graph_exec_state::Executing);
        if (graph->exec_state == ggml_cuda_graph_exec_state::Ready) {
            graph->transition_exec(ggml_cuda_graph_exec_state::Executing);
        }
        if (ggml_cuda_time_launch()) {
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
            clock_gettime(CLOCK_MONOTONIC, &t1);
            ggml_cuda_time_launch_record(cuda_ctx->device,
                (t1.tv_sec - t0.tv_sec)*1e6 + (t1.tv_nsec - t0.tv_nsec)/1e3);
        } else {
            CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
        }
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }

    // The VMM scratch pool is stack-like, so release all persistent allocations
    // explicitly in reverse order across both shared-Q8 and row-scale buffers.
    cuda_ctx->mmvq_shared_q8_1.reset();
    std::fill(std::begin(cuda_ctx->mmvq_moe_ids), std::end(cuda_ctx->mmvq_moe_ids), nullptr);
    for (auto it = gb10_pool_allocations.rbegin(); it != gb10_pool_allocations.rend(); ++it) {
        it->reset();
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_graph_key & graph_key) {
    const auto it = cuda_ctx->cuda_graphs.find(graph_key);
    if (it == cuda_ctx->cuda_graphs.end()) {
        return ggml_cuda_info().devices[cuda_ctx->device].cc >= GGML_CUDA_CC_VOLTA && ggml_cuda_graph{}.is_enabled();
    }
    ggml_cuda_graph * graph = it->second.get();

    if (graph->graph == nullptr) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    if (!cuda_ctx->outer_capture || cuda_ctx->ar_hc_graph != cgraph) {
        cuda_ctx->ar_hc_completed = nullptr;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    cuda_ctx->pq2_tile_counters.ensure(); // before a capture can begin
    cuda_ctx->ssm_conv_ab_slots.ensure();
    cuda_ctx->l2_issue_stop.ensure();
    cuda_ctx->arrival_counters.ensure();
    cuda_ctx->hc_front_tickets.ensure();
    cuda_ctx->route_stats.ensure();
    cuda_ctx->mmq_route_log.ensure();
    if (cuda_ctx->mmq_route_log.records != nullptr) {
        // on the stream as it is: inside an outer capture it is captured, and counts each replay
        ggml_cuda_mmq_route_evaluation(cuda_ctx->mmq_route_log, cuda_ctx->stream());
    }

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    ggml_cuda_graph_key graph_key;

#ifdef USE_CUDA_GRAPH
    ggml_cuda_ledger_eval ledger_eval(cuda_ctx->device, cuda_ctx->stream(), cuda_ctx->outer_capture, cgraph->n_nodes,
            cuda_ctx->cuda_graphs_held_now.graphs);
    const char * graph_reason = "disabled";

    if (cuda_ctx->outer_capture) {
        ledger_eval.kind = GGML_CUDA_LEDGER_OUTER;
        const ggml_cuda_nvtx_range nvtx_graph("graph");
        ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, false, false, graph_key);
        cuda_ctx->l2_graph_next = nullptr;
        cuda_ctx->ar_hc_completed = nullptr;
        cuda_ctx->ar_hc_graph = nullptr;
        return GGML_STATUS_SUCCESS;
    }

    graph_key = ggml_cuda_graph_get_key(cgraph);
    if (cgraph->no_capture) {
        graph_reason = "no_capture";
    } else if (ggml_cuda_graph_set_enabled(cuda_ctx, graph_key)) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        graph_reason = "incompatible";
        // graph->uid is set only for a compatible graph (see ggml_cuda_graph_update_required), so a reused graph needs no new check
        const bool graph_reused     = cgraph->uid != 0 && cgraph->uid == graph->uid;
        const bool graph_compatible = graph_reused || ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);
            graph_reason = properties_changed ? "properties_changed" : "warmup";

            if (properties_changed) {
                // Recapture a warm executable once. Another change before a replay goes direct until stable.
                use_cuda_graph = cuda_graph_update_required = graph->warmup_complete && graph->instance != nullptr;
                graph->warmup_complete = false;
            } else {
                use_cuda_graph = true;
                cuda_graph_update_required = graph->instance == nullptr;
                if (!graph->warmup_complete && cuda_graph_update_required && ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                }
                graph->warmup_complete = true;
            }
            // Even an update can need a new executable when the driver rejects it.
            if (cuda_graph_update_required && !cuda_ctx->cuda_graph_has_room()) {
                use_cuda_graph             = false;
                cuda_graph_update_required = false;
                graph_reason               = "no_memory";
            }
            if (!use_cuda_graph && graph->instance != nullptr) {
                // The property snapshot already describes this call, not the old executable.
                cuda_ctx->inner_retire_exec(graph, /*detach_graph=*/ true);
                if (graph->graph != nullptr) {
                    CUDA_CHECK(cudaGraphDestroy(graph->graph));
                    graph->graph = nullptr;
                }
                graph->instance_source = nullptr;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                }
            }
        }
    }
    if (cuda_ctx->graph_trace_enabled()) {
        GGML_LOG_INFO("graph_trace layer=cuda event=%s context=%p device=%d uid=%llu key=%p ggml_nodes=%d reason=%s\n",
            use_cuda_graph ? (cuda_graph_update_required ? "capture" : "replay") : "direct",
            (void *) cuda_ctx, cuda_ctx->device, (unsigned long long) cgraph->uid, graph_key.first_node, cgraph->n_nodes,
            use_cuda_graph ? "ready" : graph_reason);
    }
    ledger_eval.kind   = use_cuda_graph ? (cuda_graph_update_required ? GGML_CUDA_LEDGER_CAPTURE : GGML_CUDA_LEDGER_REPLAY)
                                        : GGML_CUDA_LEDGER_DIRECT;
    ledger_eval.reason = graph_reason;
#endif // USE_CUDA_GRAPH

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        ggml_cuda_l2_issue_join(*cuda_ctx); // an issuer an uncaptured evaluation left running, outside the capture
        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    const ggml_cuda_nvtx_range nvtx_graph("graph");
    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);
    cuda_ctx->l2_graph_next = nullptr;
    cuda_ctx->ar_hc_completed = nullptr;
    cuda_ctx->ar_hc_graph = nullptr;

    return GGML_STATUS_SUCCESS;
}

// ggml_backend_graph_next_t: the graph the backend computes after the next one (ggml_cuda_l2_issue_plan_of)
static void ggml_backend_cuda_graph_next(ggml_backend_t backend, const ggml_cgraph * next) {
    ((ggml_backend_cuda_context *) backend->context)->l2_graph_next = next;
}

#ifdef USE_CUDA_GRAPH
// An evaluation across backends captured whole, into one CUDA graph a backend (the meta backend's,
// ggml_backend_meta_graph_compute): capture_begin starts capturing the backend's stream, every graph computed on the
// backend until capture_end is evaluated into it (outer_capture) beside what the caller queues on the stream meanwhile
// (the all-reduces), and capture_end returns the executable, which capture_launch replays and capture_free destroys.

// whether a graph computed on this backend can be evaluated into such a capture: CUDA graphs are on for it, and none of
// its nodes syncs the stream to the host (ggml_cuda_graph_check_compability)
static bool ggml_backend_cuda_graph_capturable(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    return ggml_cuda_graph_set_enabled(cuda_ctx, ggml_cuda_graph_get_key(cgraph)) &&
        ggml_cuda_graph_check_compability(cgraph);
}

static void ggml_backend_cuda_capture_begin(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    GGML_ASSERT(!cuda_ctx->outer_capture);
    cuda_ctx->ar_hc_completed = nullptr;
    cuda_ctx->ar_hc_graph = nullptr;
    ggml_cuda_set_device(cuda_ctx->device);
    cuda_ctx->pq2_tile_counters.ensure(); // before a capture can begin
    cuda_ctx->ssm_conv_ab_slots.ensure();
    cuda_ctx->l2_issue_stop.ensure();
    cuda_ctx->arrival_counters.ensure();
    cuda_ctx->hc_front_tickets.ensure();
    cuda_ctx->route_stats.ensure();
    cuda_ctx->mmq_route_log.ensure();
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
    }
    ggml_cuda_l2_issue_join(*cuda_ctx); // an issuer an uncaptured evaluation left running, outside the capture
    CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    cuda_ctx->outer_capture = true;
}

// the executable of what the stream was given since capture_begin, or nullptr if the capture failed
#if defined(GGML_USE_HIP)
static constexpr auto outer_update_success = hipGraphExecUpdateSuccess;
static constexpr auto outer_update_error = hipGraphExecUpdateError;
static constexpr auto outer_update_topology = hipGraphExecUpdateErrorTopologyChanged;
#elif defined(GGML_USE_MUSA)
static constexpr auto outer_update_success = musaGraphExecUpdateSuccess;
static constexpr auto outer_update_error = musaGraphExecUpdateError;
static constexpr auto outer_update_topology = musaGraphExecUpdateErrorTopologyChanged;
#else
static constexpr auto outer_update_success = cudaGraphExecUpdateSuccess;
static constexpr auto outer_update_error = cudaGraphExecUpdateError;
static constexpr auto outer_update_topology = cudaGraphExecUpdateErrorTopologyChanged;
#endif

struct ggml_cuda_outer_ledger {
    std::once_flag once;
    int skip_empty, skip_disabled, skip_epoch, skip_nodes, skip_cluster, skip_busy;
    int update_result[9], update_unknown, update_runtime_error;
    int fresh_no_donor, fresh_rejected, oom_retry, instantiate_us, recycle_us;

    void init(int rank) {
        std::call_once(once, [&] {
            skip_empty    = ggml_ledger_slot_at("cuda.outer.donor.empty", rank);
            skip_disabled = ggml_ledger_slot_at("cuda.outer.donor.disabled", rank);
            skip_epoch    = ggml_ledger_slot_at("cuda.outer.donor.epoch", rank);
            skip_nodes    = ggml_ledger_slot_at("cuda.outer.donor.node_count", rank);
            skip_cluster  = ggml_ledger_slot_at("cuda.outer.donor.cluster_dims", rank);
            skip_busy     = ggml_ledger_slot_at("cuda.outer.donor.busy", rank);
            for (int code = 0; code < (int) std::size(update_result); ++code) {
                if (code == (int) outer_update_success) {
                    update_result[code] = ggml_ledger_slot_at("cuda.outer.update.success", rank);
                } else if (code == (int) outer_update_topology) {
                    update_result[code] = ggml_ledger_slot_at("cuda.outer.update.topology_changed", rank);
                } else {
                    char name[64];
                    snprintf(name, sizeof(name), "cuda.outer.update.code_%d", code);
                    update_result[code] = ggml_ledger_slot_at(name, rank);
                }
            }
            update_unknown       = ggml_ledger_slot_at("cuda.outer.update.unknown_code", rank);
            update_runtime_error = ggml_ledger_slot_at("cuda.outer.update.runtime_error", rank);
            fresh_no_donor = ggml_ledger_slot_at("cuda.outer.fresh.no_eligible_donor", rank);
            fresh_rejected = ggml_ledger_slot_at("cuda.outer.fresh.attempted_and_rejected", rank);
            oom_retry      = ggml_ledger_slot_at("cuda.outer.instantiate.oom_retry", rank);
            instantiate_us = ggml_ledger_slot_at("cuda.outer.rank_instantiate_us", rank);
            recycle_us     = ggml_ledger_slot_at("cuda.outer.rank_recycle_us", rank);
        });
    }
};

static void * ggml_backend_cuda_capture_end_ranked(ggml_backend_t backend, int rank, uint64_t parent_uid, uint64_t split_uid) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    GGML_ASSERT(cuda_ctx->outer_capture);
    cuda_ctx->outer_capture = false;
    cuda_ctx->ar_hc_completed = nullptr;
    cuda_ctx->ar_hc_graph = nullptr;
    ggml_cuda_set_device(cuda_ctx->device);
    ggml_cuda_l2_issue_join(*cuda_ctx); // an issue into a graph after the last one computed (the capture joins every fork)

    cudaGraph_t graph = nullptr;
    const cudaError_t err = cudaStreamEndCapture(cuda_ctx->stream(), &graph);
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
            ggml_cuda_lock_cv.notify_all();
        }
    }
    if (err != cudaSuccess || graph == nullptr) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: %s: capture failed: %s\n", __func__, cuda_ctx->name.c_str(), cudaGetErrorString(err));
        if (graph != nullptr) {
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
        return nullptr;
    }
#if defined(GGML_CUDA_USE_L2_WINDOW)
    ggml_cuda_l2_persist_check(*cuda_ctx, graph);
#endif // defined(GGML_CUDA_USE_L2_WINDOW)

    cuda_ctx->outer_reap_retired();

    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &n_nodes));
    const uint64_t cur_epoch = cuda_ctx->capture_epoch.load(std::memory_order_acquire);
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters = ggml_cuda_graph_get_clusters(graph, cuda_ctx->device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

    ggml_cuda_outer_ledger * ledger = nullptr;
    if (ggml_ledger_on()) {
        static ggml_cuda_outer_ledger ranks[GGML_CUDA_MAX_DEVICES];
        const int index = rank < 0 ? cuda_ctx->device : rank;
        GGML_ASSERT(index >= 0 && index < GGML_CUDA_MAX_DEVICES);
        ledger = &ranks[index];
        ledger->init(index);
    }
    bool attempted_update = false;
    const bool recycle = ggml_backend_cuda_context::cuda_graph_recycle();
    if (ledger && (!recycle || cuda_ctx->outer_donors.empty())) {
        ggml_ledger_add(recycle ? ledger->skip_empty : ledger->skip_disabled, 1);
    }
    if (recycle) {
        for (auto it = cuda_ctx->outer_donors.begin(); it != cuda_ctx->outer_donors.end(); ) {
            if ((*it)->epoch != cur_epoch) {
                if (ledger) { ggml_ledger_add(ledger->skip_epoch, 1); }
                // Retire stale-epoch donor safely; never destroy while previous launch is still in flight.
                cuda_ctx->outer_retire(std::move(*it));
                it = cuda_ctx->outer_donors.erase(it);
                continue;
            }
            if ((*it)->n_nodes != n_nodes) {
                if (ledger) { ggml_ledger_add(ledger->skip_nodes, 1); }
                ++it;
                continue;
            }
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
            if ((*it)->clusters != clusters) {
                if (ledger) { ggml_ledger_add(ledger->skip_cluster, 1); }
                ++it;
                continue;
            }
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
            if (!(*it)->poll_quiescent()) {
                if (ledger) { ggml_ledger_add(ledger->skip_busy, 1); }
                ++it;
                continue;
            }
            if ((*it)->state != ggml_cuda_graph_exec_state::Ready) {
                ++it;
                continue;
            }
            attempted_update = true;
            (*it)->transition(ggml_cuda_graph_exec_state::DonorUpdating);
            const int64_t t_recycle_start = ggml_time_us();
#if CUDART_VERSION >= 12000
            cudaGraphExecUpdateResultInfo result_info = {};
            result_info.result = outer_update_error;
            const cudaError_t stat = cudaGraphExecUpdate((*it)->exec, graph, &result_info);
#else
            cudaGraphNode_t error_node;
            cudaGraphExecUpdateResult result_info = outer_update_error;
            const cudaError_t stat = cudaGraphExecUpdate((*it)->exec, graph, &error_node, &result_info);
#endif // CUDART_VERSION >= 12000
#if CUDART_VERSION >= 12000
            const auto result = result_info.result;
#else
            const auto result = result_info;
#endif
            if (ledger) {
                const int code = (int) result;
                if (stat != cudaSuccess && result == outer_update_success) {
                    ggml_ledger_add(ledger->update_runtime_error, (int) stat);
                } else {
                    ggml_ledger_add(code >= 0 && code < (int) std::size(ledger->update_result) ?
                            ledger->update_result[code] : ledger->update_unknown, code);
                }
            }
            if (stat == cudaSuccess && result == outer_update_success) {
                const int64_t t_recycle_us = ggml_time_us() - t_recycle_start;
                if (ledger) {
                    ggml_ledger_add(ledger->recycle_us, t_recycle_us);
                    ggml_ledger_add(ggml_cuda_ledger(cuda_ctx->device).outer_recycle, t_recycle_us);
                }
                (*it)->transition(ggml_cuda_graph_exec_state::Ready);
                std::unique_ptr<ggml_cuda_outer_exec> oe = std::move(*it);
                cuda_ctx->outer_donors.erase(it);
                oe->epoch = cur_epoch;
                oe->gen   = ++cuda_ctx->outer_exec_gen;
                CUDA_CHECK(cudaGraphDestroy(graph));
                GGML_LOG_DEBUG("%s: %s: %zu nodes, recycled in %.2f ms\n", __func__, cuda_ctx->name.c_str(), n_nodes, t_recycle_us / 1e3);
                if (cuda_ctx->graph_trace_enabled()) {
                    GGML_LOG_INFO("graph_trace layer=cuda_outer event=recycle context=%p device=%d exec=%p nodes=%zu host_us=%lld rank=%d parent_uid=%llu split_uid=%llu\n",
                        (void *) cuda_ctx, cuda_ctx->device, (void *) oe->exec, n_nodes, (long long) t_recycle_us, rank,
                        (unsigned long long) parent_uid, (unsigned long long) split_uid);
                }
                return oe.release();
            }
            (void) cudaGetLastError();
            if (stat == cudaErrorGraphExecUpdateFailure && (*it)->epoch == cur_epoch) {
                (*it)->transition(ggml_cuda_graph_exec_state::Ready);
                ++it;
            } else {
                cuda_ctx->outer_retire(std::move(*it));
                it = cuda_ctx->outer_donors.erase(it);
            }
        }
    }

    if (!cuda_ctx->outer_donors.empty() && !cuda_ctx->cuda_graph_has_donor_room()) {
        cuda_ctx->outer_retire_all_donors(/*drain_immediately=*/ false);
        cuda_ctx->outer_reap_retired();
        cuda_ctx->cuda_mem_floor_invalidate();
    }
    const bool mem_stats = cuda_ctx->graph_mem_stats_enabled();
    size_t free_before = 0, free_after = 0, total = 0;
    if (mem_stats) { CUDA_CHECK(cudaMemGetInfo(&free_before, &total)); }
    auto oe = std::make_unique<ggml_cuda_outer_exec>();
    oe->transition(ggml_cuda_graph_exec_state::Capturing);
    oe->n_nodes = n_nodes;
    oe->epoch   = cur_epoch;
    oe->source  = graph;
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    oe->clusters = std::move(clusters);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
    CUDA_CHECK(cudaEventCreateWithFlags(&oe->done, cudaEventDisableTiming));
    if (ledger) {
        ggml_ledger_add(attempted_update ? ledger->fresh_rejected : ledger->fresh_no_donor, 1);
    }
    const int64_t t_start_us = ggml_time_us();
    cudaError_t inst_err = cudaGraphInstantiate(&oe->exec, graph, NULL, NULL, 0);
    if (inst_err == cudaErrorMemoryAllocation && (!cuda_ctx->outer_donors.empty() || !cuda_ctx->outer_retiring.empty())) {
        if (ledger) { ggml_ledger_add(ledger->oom_retry, 1); }
        (void) cudaGetLastError();
        cuda_ctx->outer_retire_all_donors(/*drain_immediately=*/ true);
        cuda_ctx->outer_drain_retired();
        cuda_ctx->cuda_mem_floor_invalidate();
        inst_err = cudaGraphInstantiate(&oe->exec, graph, NULL, NULL, 0);
    }
    cuda_ctx->cuda_mem_floor_invalidate();
    if (inst_err != cudaSuccess) {
        oe->transition(ggml_cuda_graph_exec_state::Retiring);
    }
    CUDA_CHECK(inst_err);
    oe->gen = ++cuda_ctx->outer_exec_gen;
    oe->transition(ggml_cuda_graph_exec_state::Ready);
    const int64_t t_instantiate_us = ggml_time_us() - t_start_us;
    if (ledger) {
        ggml_ledger_add(ledger->instantiate_us, t_instantiate_us);
        ggml_ledger_add(ggml_cuda_ledger(cuda_ctx->device).outer_instantiate, t_instantiate_us);
    }
    if (mem_stats) { CUDA_CHECK(cudaMemGetInfo(&free_after, &total)); }
    if (mem_stats) {
        GGML_LOG_DEBUG("%s: %s: %zu nodes, instantiating took %.2f MiB and %.2f ms\n", __func__, cuda_ctx->name.c_str(),
            n_nodes, (free_before > free_after ? free_before - free_after : 0) / 1024.0 / 1024.0, t_instantiate_us / 1e3);
    } else {
        GGML_LOG_DEBUG("%s: %s: %zu nodes, instantiating took %.2f ms (memory measurement disabled)\n",
            __func__, cuda_ctx->name.c_str(), n_nodes, t_instantiate_us / 1e3);
    }
    if (cuda_ctx->graph_trace_enabled()) {
        GGML_LOG_INFO("graph_trace layer=cuda_outer event=instantiate context=%p device=%d exec=%p nodes=%zu host_us=%lld rank=%d parent_uid=%llu split_uid=%llu\n",
            (void *) cuda_ctx, cuda_ctx->device, (void *) oe->exec, n_nodes, (long long) t_instantiate_us, rank,
            (unsigned long long) parent_uid, (unsigned long long) split_uid);
    }
    return oe.release();
}

static void * ggml_backend_cuda_capture_end(ggml_backend_t backend) {
    return ggml_backend_cuda_capture_end_ranked(backend, -1, 0, 0);
}

// whether the backend's device has no room for a capture's executable now (cuda_graph_has_room): asked before
// capture_begin, since capture_end's instantiation cannot be left to fail
static bool ggml_backend_cuda_capture_no_memory(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    return !cuda_ctx->cuda_graph_has_room();
}

static uint64_t ggml_backend_cuda_capture_epoch(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    return cuda_ctx->capture_epoch.load(std::memory_order_acquire);
}

static void ggml_backend_cuda_capture_launch(ggml_backend_t backend, void * exec) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    auto * oe = (ggml_cuda_outer_exec *) exec;
    ggml_cuda_set_device(cuda_ctx->device);
    cuda_ctx->outer_reap_retired();
    GGML_ASSERT(oe->state == ggml_cuda_graph_exec_state::Ready ||
                oe->state == ggml_cuda_graph_exec_state::Executing);
    if (oe->state == ggml_cuda_graph_exec_state::Executing) {
        (void) oe->poll_quiescent();
    }
    if (oe->state == ggml_cuda_graph_exec_state::Ready) {
        oe->transition(ggml_cuda_graph_exec_state::Executing);
    }
    ggml_cuda_l2_issue_join(*cuda_ctx); // order replay snapshot writes after any uncaptured side-stream readers
    if (ggml_ledger_on() && !ggml_cuda_count_inflight() && !ggml_cuda_time_launch()) {
        // a whole step of this device in one launch: counted, and on a timed decode its span on the device
        ggml_cuda_ledger_device & led = ggml_cuda_ledger(cuda_ctx->device);
        ggml_cuda_ledger_collect(led);
        ggml_cuda_ledger_memory(led);
        const bool timed = ggml_ledger_step_timed();
        ggml_cuda_ledger_span span;
        if (timed) {
            span = ggml_cuda_ledger_span_begin(led, cuda_ctx->stream());
        }
        {
            const ggml_ledger_timer ledger_timer(led.launch_outer);
            CUDA_CHECK(cudaGraphLaunch(oe->exec, cuda_ctx->stream()));
        }
        if (timed) {
            ggml_cuda_ledger_span_end(led, span, cuda_ctx->stream());
        }
        CUDA_CHECK(cudaEventRecord(oe->done, cuda_ctx->stream()));
        oe->launched = true;
        return;
    }
    if (ggml_cuda_count_inflight()) {
        ggml_cuda_count_inflight_before(cuda_ctx->device);
        CUDA_CHECK(cudaGraphLaunch(oe->exec, cuda_ctx->stream()));
        ggml_cuda_count_inflight_after(cuda_ctx->device, cuda_ctx->stream());
    } else if (ggml_cuda_time_launch()) {
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        CUDA_CHECK(cudaGraphLaunch(oe->exec, cuda_ctx->stream()));
        clock_gettime(CLOCK_MONOTONIC, &t1);
        ggml_cuda_time_launch_record(cuda_ctx->device,
            (t1.tv_sec - t0.tv_sec)*1e6 + (t1.tv_nsec - t0.tv_nsec)/1e3);
    } else {
        CUDA_CHECK(cudaGraphLaunch(oe->exec, cuda_ctx->stream()));
    }
    CUDA_CHECK(cudaEventRecord(oe->done, cuda_ctx->stream()));
    oe->launched = true;
}

static void ggml_backend_cuda_capture_free(ggml_backend_t backend, void * exec) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    cuda_ctx->outer_reap_retired();
    std::unique_ptr<ggml_cuda_outer_exec> oe((ggml_cuda_outer_exec *) exec);
    (void) oe->poll_quiescent();
    const uint64_t cur_epoch = cuda_ctx->capture_epoch.load(std::memory_order_acquire);
    if (ggml_backend_cuda_context::cuda_graph_recycle() && oe->epoch == cur_epoch && cuda_ctx->cuda_graph_has_donor_room()) {
        if (cuda_ctx->outer_donors.size() >= 16) {
            cuda_ctx->outer_retire(std::move(cuda_ctx->outer_donors.front()));
            cuda_ctx->outer_donors.erase(cuda_ctx->outer_donors.begin());
        }
        cuda_ctx->outer_donors.push_back(std::move(oe));
    } else {
        cuda_ctx->outer_retire(std::move(oe));
    }
}
#endif // USE_CUDA_GRAPH

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_mm_group_reorder(*cuda_ctx, cgraph);

    const bool disable_fusion = ggml_cuda_fusion_disabled();

    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    if (!disable_fusion) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_set_device(cuda_ctx->device);
        for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
                if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                    break;
                }
                if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                    continue;
                }
                // Group both outputs before allocation so the shared result cannot alias intervening nodes.
                std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
                ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
                params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
                params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
                i += 5;
                break;
            }
        }
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
            if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
                ggml_tensor * glu  = cgraph->nodes[i + 2];
                ggml_tensor * gate = glu->src[0];
                ggml_tensor * up   = glu->src[1];
                const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
                if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                    add_alloc_deps(i, i + 2);
                    i += 2;
                    continue;
                }
            }
            // Same with the NVFP4 scales: MUL_MAT(gate), MUL(gate scale), MUL_MAT(up), MUL(up scale), GLU.
            if (i + 4 < cgraph->n_nodes && cgraph->nodes[i + 4]->op == GGML_OP_GLU) {
                ggml_tensor * glu        = cgraph->nodes[i + 4];
                ggml_tensor * gate_scale = cgraph->nodes[i + 1];
                ggml_tensor * up_scale   = cgraph->nodes[i + 3];
                if (glu->src[0] == gate_scale && glu->src[1] == up_scale &&
                        ggml_cuda_mul_mat_q_fusion_matches(cgraph->nodes[i + 2], cgraph->nodes[i], glu, cuda_ctx->device, up_scale, gate_scale) &&
                        ggml_cuda_get_mul_mat_scale(gate_scale, cgraph->nodes[i]) && ggml_cuda_get_mul_mat_scale(up_scale, cgraph->nodes[i + 2])) {
                    add_alloc_deps(i, i + 4);
                    i += 4;
                    continue;
                }
            }
            // Same with per-expert NVFP4 scales: MUL_MAT_ID, RESHAPE, REPEAT, GET_ROWS, MUL for gate and for up, GLU.
            if (i + 10 < cgraph->n_nodes && cgraph->nodes[i + 10]->op == GGML_OP_GLU) {
                ggml_tensor * glu        = cgraph->nodes[i + 10];
                ggml_tensor * gate_scale = cgraph->nodes[i + 4];
                ggml_tensor * up_scale   = cgraph->nodes[i + 9];
                if (glu->src[0] == gate_scale && glu->src[1] == up_scale &&
                        ggml_cuda_mul_mat_q_fusion_matches(cgraph->nodes[i + 5], cgraph->nodes[i], glu, cuda_ctx->device, up_scale, gate_scale) &&
                        ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], gate_scale, cgraph->nodes[i]) &&
                        ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 6], cgraph->nodes[i + 7], cgraph->nodes[i + 8], up_scale, cgraph->nodes[i + 5])) {
                    add_alloc_deps(i, i + 10);
                    i += 10;
                    continue;
                }
            }

            ggml_cuda_moe_weighted_reduction_match match;
            if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
                if (match.expert_scale != nullptr) {
                    params->add_alloc_dep(
                        params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
                }
                i += match.node_count - 1;
            }

            if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                    cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
                ggml_cuda_topk_moe_args args;
                const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
                std::vector<ggml_op>    ops;
                ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

                const ggml_tensor * node = cgraph->nodes[i];

                if (can_fuse) {
                    const ggml_tensor * logits  = node->src[0];
                    ggml_tensor *       weights = nullptr;
                    ggml_tensor *       ids     = nullptr;

                    if (!args.delayed_softmax) {
                        int out_nodes[2];  // nodes which can't be elided

                        if (args.sigmoid) {
                            ops.insert(ops.end(), { GGML_OP_UNARY });
                        } else if (args.sqrt_softplus) {
                            ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                        } else {
                            ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                        }
                        const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                        if (args.prob_bias) {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                    GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 4;
                        } else {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 3;
                        }
                        ids = cgraph->nodes[out_nodes[0]];

                        if (args.norm) {
                            ops.insert(ops.end(),
                                       { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                        }
                        if (args.scale) {
                            ops.insert(ops.end(), { GGML_OP_SCALE });
                        }

                        weights      = cgraph->nodes[i + ops.size() - 1];
                        out_nodes[1] = i + ops.size() - 1;

                        if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                                ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                            add_alloc_deps(i, i + ops.size());
                            i += ops.size() - 1;
                        }
                    }
                }
            }
        }
    }

#ifdef USE_CUDA_GRAPH
    const ggml_cuda_graph_key graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = ggml_env_switch("GGML_CUDA_GRAPH_OPT");

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
    /* .set_tensor_n_async      = */ ggml_backend_cuda_set_tensor_n_async,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (!ggml_cuda_register_host_enabled()) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = prop.integrated > 0 || ggml_cuda_unified_memory_enabled();

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    // A single attribute query, not cudaGetDeviceProperties: this is called on hot host
    // paths (graph construction queries the device type per layer) and the full property
    // read costs ~0.7 ms per call, the attribute read ~20 ns.
    int integrated = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, ggml_cuda_get_physical_device(ctx->device)));

    return integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

static bool ggml_backend_cuda_supports_op_storage(const ggml_tensor * op,
        const ggml_tensor * const tensors[GGML_MAX_SRC + 1], const bool unresolved[GGML_MAX_SRC + 1]) {
    for (int i = -1; i < GGML_MAX_SRC; ++i) {
        const ggml_tensor * t = tensors[i+1];
        const auto layout = ggml_cuda_q8_layout_of(t);
        if (!layout.base) { continue; }
        if (op->op == GGML_OP_NONE || op->op == GGML_OP_VIEW || op->op == GGML_OP_RESHAPE ||
            op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE) { continue; }
        if (unresolved[i+1]) { return false; }
        if (t->type != GGML_TYPE_Q8_0 || t->nb[0] != sizeof(block_q8_0) || layout.offset % sizeof(block_q8_0)) {
            return false;
        }
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                if (i != 0 || t->ne[0] % 256) { return false; }
                // A packed row can be sliced, but cannot straddle two physical
                // row planes. Such reshapes use the canonical backend fallback.
                if (layout.offset/sizeof(block_q8_0) % layout.blocks_per_row.z + t->ne[0]/QK8_0 > layout.blocks_per_row.z) { return false; }
                for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
                    if (t->ne[dim] > 1 && t->nb[dim] % (layout.blocks_per_row.z*sizeof(block_q8_0))) { return false; }
                }
                break;
            case GGML_OP_GET_ROWS:
                if (i != 0 || (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_BF16)) {
                    return false;
                }
                break;
            case GGML_OP_DUP:
            case GGML_OP_CONT:
            case GGML_OP_CPY:
                if (op->src[0]->type != GGML_TYPE_Q8_0 || (op->type != GGML_TYPE_Q8_0 && op->type != GGML_TYPE_F32)) {
                    return false;
                }
                // Concurrent in-place reordering is not a copy. Let the host
                // fallback materialize its source before writing overlapping views.
                if (ggml_q8_copy_needs_staging(tensors[1], tensors[0])) { return false; }
                break;
            default: return false;
        }
    }
    return true;
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const ggml_tensor * tensors[GGML_MAX_SRC + 1] = {op};
    const bool unresolved[GGML_MAX_SRC + 1] = {};
    for (int i = 0; i < GGML_MAX_SRC; ++i) { tensors[i+1] = op->src[i]; }
    if (!ggml_backend_cuda_supports_op_storage(op, tensors, unresolved)) { return false; }

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (op->src[0]->type == GGML_TYPE_BF16 && ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                case GGML_GLU_OP_SITU:
                case GGML_GLU_OP_SIGLU:
                    if ((ggml_get_glu_op(op) == GGML_GLU_OP_SITU || ggml_get_glu_op(op) == GGML_GLU_OP_SIGLU) &&
                            op->src[0]->type == GGML_TYPE_BF16) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (op->op == GGML_OP_MUL_MAT_ID && ggml_get_op_params_i32(op, 2) > 0) {
                    switch (a->type) {
                        case GGML_TYPE_F32:
                        case GGML_TYPE_F16:
                        case GGML_TYPE_BF16:
                        case GGML_TYPE_Q8_0:
                        case GGML_TYPE_IQ3_XXS:
                        case GGML_TYPE_IQ2_S:
                        case GGML_TYPE_IQ3_S:
                        case GGML_TYPE_IQ4_XS:
                        case GGML_TYPE_Q2_K:
                        case GGML_TYPE_Q3_K:
                        // Inkling 2's experts split by expert (LLAMA_INKLING2_EXPERT_SPLIT) and its fixtures
                        case GGML_TYPE_Q4_0:
                        case GGML_TYPE_Q4_1:
                        case GGML_TYPE_Q5_0:
                        case GGML_TYPE_Q5_1:
                        case GGML_TYPE_Q4_K:
                        case GGML_TYPE_Q5_K:
                        case GGML_TYPE_Q6_K:
                            break;
                        default:
                            return false;
                    }
                    if (!ggml_is_contiguous(op) || op->src[2]->nb[0] != sizeof(int32_t) ||
                            ggml_cuda_mul_mat_id_needs_sync(op, ggml_cuda_info().devices[dev_ctx->device].cc)) { return false; }
                }
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                const bool is_hadamard = op->op == GGML_OP_MUL_MAT &&
                    ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD;
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 &&
                    !(is_hadamard && a->type == GGML_TYPE_F32)) {
                    return false;
                }
                const int cc_dev = ggml_cuda_info().devices[dev_ctx->device].cc;
                const bool f32_src1_ok = GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE;
                const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
                const bool fp8_id_mmvf = op->op == GGML_OP_MUL_MAT_ID &&
                    a->type == GGML_TYPE_F8_E4M3 && b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                    ggml_cuda_should_use_mmvf(a, b, cc_dev, ggml_cuda_info().devices[dev_ctx->device].warp_size, b->ne[2]);
                if (prec_src1 == GGML_PREC_F32 && !fp8_id_mmvf && (op->op == GGML_OP_MUL_MAT_ID || !f32_src1_ok || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (prec_src1 == GGML_PREC_BF16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F32)) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_PQ2_0:
                    case GGML_TYPE_PTQ1_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_PQ2_0:
                    case GGML_TYPE_PTQ1_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_F8_E4M3 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16)
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            return true;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            const int64_t nc = op->src[1]->ne[0];
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   (nc == 2 || nc == 3 || nc == 4 || nc == 5 || nc == 6 || nc == 7 || nc == 9 || nc == 15);
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                   op->type == op->src[0]->type &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]));
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K_CANDIDATES: {
            const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
            return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA &&
                op->src[0]->type == (ggml_get_op_params_i32(op, 4) == TOPK_MERGE ? GGML_TYPE_I32 : GGML_TYPE_F32) && ggml_is_contiguous(op->src[0]) &&
                (!op->src[1] || (op->src[1]->type == GGML_TYPE_I32 && ggml_is_contiguous(op->src[1]))) &&
                (!op->src[2] || (op->src[2]->type == GGML_TYPE_I32 && ggml_is_contiguous(op->src[2]))) &&
                (!op->src[3] || (op->src[3]->type == GGML_TYPE_I32 && ggml_is_contiguous(op->src[3])));
        }
        case GGML_OP_TOP_K:
            return op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            {
                // bitonic path: the padded row must fit in shared memory
                int64_t ncols_pad = 1;
                while (ncols_pad < op->src[0]->ne[0]) {
                    ncols_pad *= 2;
                }
                return ncols_pad * sizeof(int) <= ggml_cuda_info().devices[dev_ctx->device].smpb;
            }
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_NORM_CLIP:
            return true;
        case GGML_OP_ATTN_RES_MIX:
            return op->src[0]->ne[1] <= 4;
        case GGML_OP_LOOP_CONTROL:
            return ggml_cuda_loop_control_supported(op);
        case GGML_OP_MOE_EXPERT_BANKS: {
            auto w_ok = [](const ggml_tensor * w) {
                if (w == nullptr) {
                    return true;
                }
                switch (w->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                        return w->nb[0] == ggml_type_size(w->type);
                    default:
                        return false;
                }
            };
            const bool fwht64 = (ggml_get_op_params_i32(op, 7) & GGML_MOE_EXPERT_BANKS_FLAG_BONUS_FWHT64) != 0;
            const ggml_tensor * cur = op->src[4];
            const bool cur_is_2d = cur != nullptr && cur->ne[1] == op->ne[1] && cur->ne[2] == 1;
            const size_t cur_tok_nb = cur == nullptr ? 0 : (cur_is_2d ? cur->nb[1] : cur->nb[2]);
            const size_t cur_row_nb = (size_t) op->ne[0] * sizeof(float);
            const bool cur_stride_ok = cur != nullptr && cur->nb[0] == sizeof(float) &&
                (op->ne[1] <= 1 || (cur_tok_nb >= cur_row_nb && cur_tok_nb % sizeof(float) == 0 &&
                    (cur_is_2d || (cur->nb[1] > 0 && cur->nb[2] >= cur->nb[1] && cur->nb[2] % cur->nb[1] == 0))));
            const bool cur_ok = cur != nullptr && cur->type == GGML_TYPE_F32 && cur_stride_ok &&
                (!fwht64 || (op->ne[0] % 64 == 0 && (op->src[3] == nullptr || op->src[3]->ne[0] % 64 == 0)));
            return op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
                op->src[0] != nullptr && op->src[2] != nullptr &&
                cur_ok && op->src[5] != nullptr && op->src[6] != nullptr &&
                w_ok(op->src[0]) && w_ok(op->src[1]) && w_ok(op->src[2]) && w_ok(op->src[3]) &&
                op->src[5]->type == GGML_TYPE_I32 && op->src[6]->type == GGML_TYPE_F32;
        }
        case GGML_OP_SHORT_CONV:
            return true;
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
            return true;
        case GGML_OP_LEAKY_RELU:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            // rows-indexed state read (src[6]) not implemented on CUDA yet;
            // reject so it falls back instead of silently reading src[5] as a scratch
            if (op->src[6] != NULL) {
                return false;
            }
            return ggml_are_same_stride(op->src[0], op->src[1]);
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_WEIGHTS:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_KPOOL_MASK:
            if (ggml_get_op_params_i32(op, 0) == GGML_KPOOL_MATERIALIZE_PATCH) {
                return op->type == GGML_TYPE_I32 && op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32 &&
                    ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && op->view_src != nullptr;
            }
            if (ggml_get_op_params_i32(op, 0) >= GGML_KPOOL_MATERIALIZE_FACTS) {
                return ggml_get_op_params_i32(op, 0) <= GGML_KPOOL_MATERIALIZE_BIAS &&
                    op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32 &&
                    ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                    (op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F32);
            }
            if (ggml_get_op_params_i32(op, 0) == GGML_KPOOL_MASK_INDICES) {
                return op->type == GGML_TYPE_I32 && op->src[2] && op->src[3] &&
                    op->src[2]->ne[0] + op->src[3]->ne[0] <= GGML_KPOOL_INDICES_MAX &&
                    op->ne[1] <= 65535 && op->ne[3] <= 65535;
            }
            // two columns a thread
            return op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F16 &&
                op->ne[0] % 2 == 0 && op->ne[1] <= 65535 && op->ne[3] <= 65535;
        case GGML_OP_FLASH_ATTN_EXT_SPARSE:
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
            return true;
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_TOP_K_MASK:
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
        case GGML_OP_SLEEP:
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
            return false;
#else
            return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        bool has_fp8 = false;
        bool has_fp4 = false;
        for (int id = 0; id < info.device_count; ++id) {
            has_fp8 |= fp8_mma_hardware_available(info.devices[id].cc);
            has_fp4 |= blackwell_mma_available(info.devices[id].cc);
            if (has_fp8 && has_fp4) {
                break;
            }
        }
        if (has_fp8) {
            features.push_back({ "NATIVE_FP8", "1"});
        }
        if (has_fp4) {
            features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static bool ggml_backend_cuda_swa_ring(ggml_backend_dev_t dev, ggml_type type) {
    const auto * ctx = static_cast<const ggml_backend_cuda_device_context *>(dev->context);
    return ggml_cuda_fattn_swa_ring_supported(ctx->device, type);
}
#endif

static bool ggml_backend_cuda_supports_expert_partition() { return true; }

static ggml_backend_dev_t ggml_backend_cuda_get_physical_device(ggml_backend_dev_t dev) {
    const auto * ctx = static_cast<const ggml_backend_cuda_device_context *>(dev->context);
    return ggml_backend_reg_dev_get(dev->reg, ggml_cuda_get_physical_device(ctx->device));
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// ggml_backend_tensor_copy_n_async_t: the copies of plain tensors that fit ggml_cuda_copy_2d_batch_max go to one kernel
// over descriptors written to scratch; the others (a q8_0 layout, a host-mapped buffer, a large copy, an outer capture)
// are the copies of ggml_backend_tensor_{get,set}_2d_async.
static bool ggml_backend_cuda_tensor_copy_n_async(ggml_backend_t backend, const ggml_backend_tensor_copy_2d * copies, size_t n,
        bool write, void * scratch) {
    static_assert(sizeof(ggml_cuda_copy_2d_descriptor) <= sizeof(ggml_backend_tensor_copy_2d), "a descriptor outgrows its scratch");
    static_assert(alignof(ggml_cuda_copy_2d_descriptor) <= 16, "a descriptor needs more than the scratch's alignment");
    if ((uintptr_t) scratch % 16 != 0) {
        return false;
    }
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    const auto dev_buft = ggml_backend_cuda_buffer_type(ctx->device);

    auto * descs = static_cast<ggml_cuda_copy_2d_descriptor *>(scratch);
    size_t n_descs = 0;
    const ggml_tensor * prev = nullptr;
    bool plain = false;
    for (size_t i = 0; i < n; ++i) {
        const auto & c = copies[i];
        if (c.size == 0 || c.rows == 0) {
            continue;
        }
        if (c.tensor != prev) {
            prev = c.tensor;
            auto * buf = c.tensor->view_src ? c.tensor->view_src->buffer : c.tensor->buffer;
            plain = !ctx->outer_capture && buf && buf->buft == dev_buft && !ggml_cuda_buffer_is_host_mapped(c.tensor);
            if (plain && write) {
                ggml_cuda_q8_register(buf, c.tensor);
            }
            plain = plain && !ggml_cuda_q8_layout_of(c.tensor).base;
        }
        if (plain && c.size*c.rows <= ggml_cuda_copy_2d_batch_max) {
            auto * tensor = (unsigned char *) c.tensor->data + c.offset;
            auto * host   = (unsigned char *) c.data;
            descs[n_descs++] = write ?
                ggml_cuda_copy_2d_descriptor{ host, tensor, c.size, c.rows, c.stride_data, c.stride_tensor } :
                ggml_cuda_copy_2d_descriptor{ tensor, host, c.size, c.rows, c.stride_tensor, c.stride_data };
        } else if (write) {
            ggml_backend_tensor_set_2d_async(backend, c.tensor, c.data, c.offset, c.size, c.rows, c.stride_tensor, c.stride_data);
        } else {
            ggml_backend_tensor_get_2d_async(backend, c.tensor, c.data, c.offset, c.size, c.rows, c.stride_tensor, c.stride_data);
        }
    }
    if (n_descs > 0) {
        ggml_cuda_copy_2d_batch(ctx->stream(), descs, n_descs);
    }
    return true;
}
#endif

static bool ggml_backend_cuda_copy_split_rows(ggml_backend_t backend, ggml_backend_buffer_t staging, void * host,
        ggml_tensor * const * tensors, const size_t * offsets, const size_t * widths, const size_t * pitches,
        size_t count, size_t rows, size_t stride, bool write) {
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);

    if (!host) {
        for (size_t i = 0; i < count; ++i) {
            auto * tensor = tensors[i];
            auto * buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
            if (!ggml_backend_buffer_is_cuda(buf) || ggml_cuda_buffer_is_host_mapped(tensor)) {
                return false;
            }
            const auto * child = static_cast<const ggml_backend_cuda_buffer_context *>(buf->context);
            if (ggml_cuda_get_physical_device(child->device) != ggml_cuda_get_physical_device(ctx->device)) {
                return false;
            }
            if (write) {
                ggml_cuda_q8_register(buf, tensor);
            }
            if (ggml_cuda_q8_layout_of(tensor).base) {
                return false;
            }
        }
        return true;
    }

    auto * scratch = static_cast<char *>(ggml_backend_buffer_get_base(staging));
    const auto stream = ctx->stream();
    const size_t bytes = rows*stride;
    if (write) {
        CUDA_CHECK(cudaMemcpyAsync(scratch, host, bytes, cudaMemcpyHostToDevice, stream));
    }
    for (size_t i = 0, at = 0; i < count; ++i) {
        auto * tensor = static_cast<char *>(tensors[i]->data) + offsets[i];
        if (write) {
            CUDA_CHECK(cudaMemcpy2DAsync(tensor, pitches[i], scratch + at, stride, widths[i], rows, cudaMemcpyDeviceToDevice, stream));
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(scratch + at, stride, tensor, pitches[i], widths[i], rows, cudaMemcpyDeviceToDevice, stream));
        }
        at += widths[i];
    }
    if (!write) {
        CUDA_CHECK(cudaMemcpyAsync(host, scratch, bytes, cudaMemcpyDeviceToHost, stream));
    }
    return true;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static bool ggml_backend_cuda_ignores_src(ggml_backend_dev_t dev, const ggml_tensor * node, int src) {
    return src == 3 && node->op == GGML_OP_FLASH_ATTN_EXT &&
            ggml_cuda_fattn_ignores_mask(static_cast<ggml_backend_cuda_device_context *>(dev->context)->device, node);
}
#endif

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (strcmp(name, "ggml_backend_swa_ring") == 0) { return (void *) ggml_backend_cuda_swa_ring; }
#endif
    if (strcmp(name, "ggml_backend_copy_split_rows") == 0) {
        return (void *) ggml_backend_cuda_copy_split_rows;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (strcmp(name, "ggml_backend_ignores_src") == 0) {
        return (void *) ggml_backend_cuda_ignores_src;
    }
    if (strcmp(name, "ggml_backend_tensor_copy_n_async") == 0) {
        return (void *) ggml_backend_cuda_tensor_copy_n_async;
    }
#endif
    if (strcmp(name, "ggml_backend_dev_get_physical_device") == 0) {
        return (void *) ggml_backend_cuda_get_physical_device;
    }
    if (strcmp(name, "ggml_backend_dev_mapped_buffer_type") == 0) {
        return (void *) ggml_backend_cuda_mapped_buffer_type;
    }
    if (strcmp(name, "ggml_backend_supports_expert_partition") == 0) {
        return (void *) ggml_backend_cuda_supports_expert_partition;
    }
    if (strcmp(name, "ggml_backend_supports_op_storage") == 0) {
        return (void *)ggml_backend_cuda_supports_op_storage;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_next") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_next;
    }
    if (strcmp(name, "ggml_backend_comm_allgather_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allgather_tensor;
    }
    if (strcmp(name, "ggml_backend_comm_reduce_owned_rows") == 0) {
        // through host memory (GGML_CUDA_AR_HOST_OWNER_ROWS) or on the chunked kernel (GGML_CUDA_AR_REDUCE_OWNERS)
        return ggml_env_switch("GGML_CUDA_AR_HOST_OWNER_ROWS") || ggml_env_switch("GGML_CUDA_AR_REDUCE_OWNERS") ?
            (void *) ggml_backend_cuda_comm_reduce_owned_rows : nullptr;
    }
    if (strcmp(name, "ggml_backend_comm_reduce_owned_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_reduce_owned_tensor;
    }
    if (strcmp(name, "ggml_backend_buft_is_pinned") == 0) {
        return (void *) ggml_backend_buft_is_cuda_host;
    }
    if (strcmp(name, "ggml_backend_graph_next") == 0) {
        return (void *)ggml_backend_cuda_graph_next;
    }
#ifdef USE_CUDA_GRAPH
    if (strcmp(name, "ggml_backend_comm_allreduce_capturable") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_capturable;
    }
    if (strcmp(name, "ggml_backend_comm_allgather_capturable") == 0) {
        return (void *)ggml_backend_cuda_comm_allgather_capturable;
    }
    if (strcmp(name, "ggml_backend_graph_capturable") == 0) {
        return (void *)ggml_backend_cuda_graph_capturable;
    }
    if (strcmp(name, "ggml_backend_capture_begin") == 0) {
        return (void *)ggml_backend_cuda_capture_begin;
    }
    if (strcmp(name, "ggml_backend_capture_end") == 0) {
        return (void *)ggml_backend_cuda_capture_end;
    }
    if (strcmp(name, "ggml_backend_capture_end_ranked") == 0) {
        return (void *)ggml_backend_cuda_capture_end_ranked;
    }
    if (strcmp(name, "ggml_backend_capture_no_memory") == 0) {
        return (void *)ggml_backend_cuda_capture_no_memory;
    }
    if (strcmp(name, "ggml_backend_capture_launch") == 0) {
        return (void *)ggml_backend_cuda_capture_launch;
    }
    if (strcmp(name, "ggml_backend_capture_free") == 0) {
        return (void *)ggml_backend_cuda_capture_free;
    }
    if (strcmp(name, "ggml_backend_capture_epoch") == 0) {
        return (void *)ggml_backend_cuda_capture_epoch;
    }
#endif // USE_CUDA_GRAPH
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

#ifdef USE_CUDA_GRAPH
    static std::once_flag cuda_graphs_max_logged;
    std::call_once(cuda_graphs_max_logged, [] {
        GGML_LOG_INFO("%s: CUDA graphs kept per context: at most %zu nodes (GGML_CUDA_GRAPH_NODES) and %zu graphs "
                "(GGML_CUDA_GRAPH_MAX); 0 = no cap\n", __func__, ggml_backend_cuda_context::cuda_graph_nodes_max(),
                ggml_backend_cuda_context::cuda_graphs_max());
    });
#endif // USE_CUDA_GRAPH

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static void ggml_cuda_probe_nvlink(
        ggml_cuda_device_info & info,
        decltype(&nvmlDeviceGetHandleByPciBusId_v2) get_device,
        decltype(&nvmlDeviceGetP2PStatus) get_p2p_status) {
    nvmlDevice_t nvml_devs[GGML_CUDA_MAX_DEVICES] = {};
    const int n_phys = std::min(info.physical_device_count, GGML_CUDA_MAX_DEVICES);
    for (int p = 0; p < n_phys; ++p) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, p) == cudaSuccess) {
            char pci_bus_id[32];
            snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0",
                     (unsigned int) prop.pciDomainID, (unsigned int) prop.pciBusID, (unsigned int) prop.pciDeviceID);
            if (get_device(pci_bus_id, &nvml_devs[p]) != NVML_SUCCESS) {
                nvml_devs[p] = nullptr;
            }
        }
    }
    for (int a = 0; a < n_phys; ++a) {
        for (int b = a + 1; b < n_phys; ++b) {
            nvmlGpuP2PStatus_t st = NVML_P2P_STATUS_UNKNOWN;
            if (nvml_devs[a] && nvml_devs[b] &&
                    get_p2p_status(nvml_devs[a], nvml_devs[b], NVML_P2P_CAPS_INDEX_NVLINK, &st) == NVML_SUCCESS &&
                    st == NVML_P2P_STATUS_OK) {
                info.nvlink[a][b] = true;
                info.nvlink[b][a] = true;
            }
        }
    }
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
