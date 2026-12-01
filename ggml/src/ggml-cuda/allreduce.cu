#include "allreduce.cuh"

#if !defined(GGML_USE_MUSA)

#include "allreduce-q8.cuh"
#include "convert.cuh"
#include "ggml-impl.h"
#include "prefill-sp.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

// ---------------------------------------------------------------------------
// AllReduce for tensor- and expert-parallel inference across CUDA (or
// ROCm/HIP) GPUs.
//
// Provides an in-place sum reduction over matching tensors on GPUs
// in the same process.  Used by the tensor-split path alongside NCCL;
// targets setups without NVLink/xGMI, where data is exchanged between the
// GPUs by staging it through pinned host memory over PCIe.
//
// Two reduction strategies are selected per call by tensor size:
//
//   * Chunked kernel path (small reductions): a single CUDA kernel both
//     stages data through pinned host memory and performs the local sum.
//     Cross-GPU synchronization happens *inside the kernel* (busy-wait on
//     a host-memory flag), which keeps launch overhead low for the
//     latency-sensitive token-generation case.
//
//   * Copy-engine path (large reductions): the transfer is split into
//     D2H + H2D cudaMemcpyAsync chunks driven by the GPU's copy engine,
//     followed by a small device-side add kernel.  Cross-GPU
//     synchronization happens *outside the kernel*, via CUDA events
//     between streams.  This keeps the compute engine free while large
//     transfers are in flight, which matters for prefill-sized tensors.
//     Reductions larger than the per-call inner cap are processed by an
//     outer chunker that issues sequential inner calls.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cross-GPU signal mechanism
//
// One int per (slot, rank) pair in pinned host memory.  Each AR call writes a
// strictly increasing token (= the chunked kernel's call number, counted on the
// device: ggml_cuda_ar_kernel) into its own arrival int.
// The peer spins until its read of the other's arrival int equals the token
// it expects for this call -- a mismatch means the peer hasn't arrived yet.
// Tokens never repeat over realistic call rates (32-bit int wraps in tens of
// days at thousands of ARs/sec), so arrival ints don't need to be reset
// between calls; we initialize once at pipeline init and let the values
// accumulate.
//
// There is exactly one writer (the owning GPU) and one reader (the peer), so
// we don't need atomics.  A volatile store paired with __threadfence_system()
// provides the release ordering that makes the D2H writes visible system-wide
// before the arrival token is observed.
//
// atomicAdd_system() requires hostNativeAtomicSupported, which is unavailable
// on PCIe-attached consumer GPUs without NVLink, so the volatile path is the
// portable choice.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void ggml_cuda_ar_signal_set(int * p, int token) {
    *(volatile int *)p = token;
}
static __device__ __forceinline__ int ggml_cuda_ar_signal_get(const int * p) {
    return *(const volatile int *)p;
}

// Byte spacing between adjacent arrival ints.  64 bytes (one cache line)
// ensures each GPU/block's arrival slot lives on its own line, preventing
// false-sharing stalls on the polling GPU.
static constexpr size_t GGML_CUDA_AR_ARRIVAL_STRIDE = 64;

// Number of blocks the chunked kernel launches with.  Each block stripes a
// disjoint slice of the data and synchronizes through its own arrival-token
// slot so multiple SMs can pump PCIe stores in parallel.
static constexpr int GGML_CUDA_AR_KERNEL_BLOCKS = 8;

// Arrival slots a rank has in the ring: the most blocks a kernel may launch with. Every kernel indexes the ring by
// this, so one that launches with more blocks (GGML_CUDA_AR_GATHER_BLOCKS) never lands on another's slots.
static constexpr int GGML_CUDA_AR_ARRIVAL_BLOCKS = 64;

// A device's value and its peer's: summed in float, each rounded through T_wire first so both devices get the same
// bits; 32-bit words (ggml_cuda_ar_allgather) are ORed, which keeps every bit of a part the peer has zeros for.
template <typename T_dst, typename T_wire>
static __device__ __forceinline__ T_dst ggml_cuda_ar_combine(const T_dst mine, const T_wire other) {
    if constexpr (std::is_same_v<T_dst, uint32_t>) {
        static_assert(std::is_same_v<T_wire, uint32_t>, "words go on the wire as words");
        return mine | other;
    } else {
        const T_wire d_low = ggml_cuda_cast<T_wire>(mine);
        return ggml_cuda_cast<T_dst>(ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(other));
    }
}

// A zero of T_wire: the LL kernel's padding past the last element.
template <typename T_wire>
static __device__ __forceinline__ T_wire ggml_cuda_ar_wire_zero() {
    if constexpr (std::is_same_v<T_wire, uint32_t>) {
        return 0u;
    } else {
        return ggml_cuda_cast<T_wire>(0.0f);
    }
}

// ---------------------------------------------------------------------------
// Chunked kernel AllReduce -- 2 GPUs, supports float, half, and bfloat16.
//
// Both GPUs run this kernel simultaneously on independent streams.  sendbuf
// and recvbuf live in T_dst (the caller's tensor type); host_mine / host_other
// carry data in T_wire (the on-wire type, possibly narrower than T_dst -- e.g.
// T_dst=F32 with T_wire=BF16 halves the bytes pushed across PCIe).  When
// T_dst == T_wire the casts below are no-ops.
//
// Each GPU runs three phases:
//
//   Phase 1 (all threads): cast sendbuf (T_dst) -> T_wire and store as
//                          single-instruction-width vectors into host_mine.
//                          __threadfence_system() commits these writes to host
//                          memory.
//   Phase 2 (thread 0):    write token to arrival_mine; spin until
//                          arrival_other == token.
//   Phase 3 (all threads): read T_wire vectors from host_other, cast
//                          each element to T_dst, and sum with the local
//                          sendbuf value (also rounded through T_wire so that
//                          both GPUs truncate identically -- this guarantees
//                          bit-equivalent results across the two devices).
//
// Multi-block: blocks stripe vectors across (gridDim.x * blockDim.x) global
// threads to keep multiple SMs issuing PCIe stores in parallel.  Each block
// has its own arrival-token slot (offset by blockIdx.x * ARRIVAL_STRIDE);
// thread 0 of each block signals/spins on that slot independently of other
// blocks.  Tail elements (the leftover < ELEMS_PER_VEC at the end) are
// handled only by block 0 to avoid cross-block writes to the same slots.
// ---------------------------------------------------------------------------
//
// The call's token and slot come from the device: counter[0] holds the token of
// this device's last AllReduce (both devices start at 0 and run the same
// sequence of calls, so both reach the same token), every block reads it before
// any block can finish, and the last block to finish publishes the new token
// (counter[1] counts the finished blocks).  The token is monotonic and never
// reset, so a replayed CUDA graph that captured the kernel keeps advancing it.
// The slot is the token's parity: a device reaching call N has seen its peer
// arrive at N-1, so the peer has finished call N-2 and its reads of slot N%2.
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_kernel(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ host_mine,  // slot 0; slot 1 follows at slot_elems
        const T_wire * __restrict__ host_other, // slot 0 of the peer's ring
        size_t                      slot_elems,
        int                         count,
        int *                       arrival,    // the arrival ring
        int                         rank,
        int *                       counter) {

    // Vector unit for the wire type, sized to the arch's widest single-instruction
    // copy (16 B on Volta+).  Each phase-1 iter writes one vector to host memory;
    // each phase-3 iter reads one and produces ELEMS_PER_VEC sums.
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int bid       = blockIdx.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    __shared__ int token_shared;
    if (tid == 0) {
        token_shared = ggml_cuda_ar_signal_get(counter) + 1;
    }
    __syncthreads();
    const int token = token_shared;
    const int slot  = token & 1;
    host_mine  += slot * slot_elems;
    host_other += slot * slot_elems;
    int       * arrival_mine  = arrival + (size_t) (slot*2 + rank)     * GGML_CUDA_AR_ARRIVAL_BLOCKS * ARRIVAL_INTS;
    const int * arrival_other = arrival + (size_t) (slot*2 + 1 - rank) * GGML_CUDA_AR_ARRIVAL_BLOCKS * ARRIVAL_INTS;

    // Phase 1: cast sendbuf (T_dst) -> host_mine (T_wire) and store as vectors.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
        }
        if (bid == 0 && tid < count - tail) {
            host_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
        }
    }

    // Commit this block's host writes before signalling.
    __threadfence_system();
    __syncthreads();

    // Phase 2: thread 0 of each block signals on its own arrival slot, then
    // spins for the matching slot from peer.  Per-block tokens mean blocks
    // proceed independently -- no inter-block barrier needed.
    if (tid == 0) {
        int       * my_slot    = arrival_mine  + bid * ARRIVAL_INTS;
        const int * other_slot = arrival_other + bid * ARRIVAL_INTS;

        ggml_cuda_ar_signal_set(my_slot, token);
        __threadfence_system(); // make our signal visible system-wide

        while (ggml_cuda_ar_signal_get(other_slot) != token) {
#ifdef GGML_USE_HIP
            // Equals ~100ns at 2500 MHz (sleeps for n * [1,64] clock cycles)
            __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(100);
#else
            NO_DEVICE_CODE;
#endif // GGML_USE_HIP
        }
    }

    __syncthreads();

    // Acquire peer's host_other writes (this block's stripe of them).
    __threadfence_system();

    // Phase 3: read peer's T_wire vector, cast both sides through T_wire for
    // bit-equivalence, sum in T_dst precision, and write back to recvbuf.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_other[off]);
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                recvbuf[off + k] = ggml_cuda_ar_combine<T_dst, T_wire>(sendbuf[off + k], wire[k]);
            }
        }
        if (bid == 0 && tid < count - tail) {
            recvbuf[tail + tid] = ggml_cuda_ar_combine<T_dst, T_wire>(sendbuf[tail + tid], host_other[tail + tid]);
        }
    }

    // The last block to finish publishes this call's token for the next call.
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&counter[1], 1) == (int) gridDim.x - 1) {
            atomicExch(&counter[1], 0);
            ggml_cuda_ar_signal_set(counter, token);
            __threadfence();
        }
    }
}

// ---------------------------------------------------------------------------
// LL (low latency) kernel: small reductions, 2 GPUs.
//
// Each 8 B packet holds 4 B of wire data and the call's token. One st.v2 puts both in host memory and the peer polls the packet
// itself, so there is no __threadfence_system, no arrival int and no second read for the data: one PCIe write and one read
// round trip in place of the chunked kernel's three. The wire carries twice the bytes, so it only pays for small tensors
// (GGML_CUDA_AR_LL_MAX_BYTES). The token comes from the device counter as in ggml_cuda_ar_kernel, and the packets live in their
// own zeroed staging: a stale packet has the token of a call two back, never this one, and a packet is overwritten only after
// the peer finished the call that read it (it arrived at the call between). One block, so the token is published by a plain
// store once every thread has read it. The sum is the chunked kernel's: both sides round through T_wire, so the two devices and
// the two kernels give the same bits.
//
// Where the cards can map each other's memory, reductions up to GGML_CUDA_AR_P2P_MAX_BYTES on the wire run the same kernel on
// an inbox in each card's own memory: a device stores its packets straight into the peer's inbox and polls its own, so the
// call is one PCIe write and no PCIe read (NCCL's P2P transport writes to the receiver the same way). The slot and token
// rules above hold for the inboxes unchanged.
// ---------------------------------------------------------------------------

static constexpr int GGML_CUDA_AR_LL_THREADS = 1024;
static constexpr int GGML_CUDA_AR_LL_UNROLL  = 4;

static __device__ __forceinline__ void ggml_cuda_ar_ll_store(uint2 * p, uint32_t data, uint32_t flag) {
    asm volatile("st.volatile.global.v2.u32 [%0], {%1, %2};" :: "l"(p), "r"(data), "r"(flag) : "memory");
}

static __device__ __forceinline__ uint2 ggml_cuda_ar_ll_load(const uint2 * p) {
    uint2 v;
    asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
    return v;
}

struct ggml_cuda_ar_hc_post {
    const float * residual = nullptr;
    const float * post = nullptr;
    const float * comb = nullptr;
    float * dst = nullptr;
    int width = 0;
    int sr1 = 0, sr2 = 0, sp1 = 0, sc1 = 0, sc2 = 0, sd1 = 0, sd2 = 0;
};

template <typename T_dst, typename T_wire, bool HC_POST = false>
static __global__ void ggml_cuda_ar_ll_kernel(
        const T_dst * sendbuf,
        T_dst       * recvbuf,
        uint2       * ll_mine,       // where this device's packets go, slot 0; slot 1 follows at slot_packets
        const uint2 * ll_other,      // where the peer's packets arrive, slot 0
        int           slot_packets,
        int           count,
        int         * counter,
        ggml_cuda_ar_hc_post hc = {}) {
    constexpr int W = 4 / sizeof(T_wire);

    const int tid = threadIdx.x;
    const int gnt = blockDim.x;
    const int npk = (count + W - 1) / W;

    const int token = ggml_cuda_ar_signal_get(counter) + 1;
    ll_mine  += (size_t) (token & 1) * slot_packets;
    ll_other += (size_t) (token & 1) * slot_packets;

    for (int i = tid; i < npk; i += gnt) {
        T_wire wire[W];
        #pragma unroll
        for (int k = 0; k < W; ++k) {
            const int j = i * W + k;
            wire[k] = j < count ? ggml_cuda_cast<T_wire>(sendbuf[j]) : ggml_cuda_ar_wire_zero<T_wire>();
        }
        uint32_t data;
        memcpy(&data, wire, sizeof(data));
        ggml_cuda_ar_ll_store(ll_mine + i, data, (uint32_t) token);
    }

    // The peer's packets are read LL_UNROLL at a time so their PCIe round trips overlap.
    for (int i0 = tid; i0 < npk; i0 += GGML_CUDA_AR_LL_UNROLL * gnt) {
        uint2 v[GGML_CUDA_AR_LL_UNROLL];
        #pragma unroll
        for (int u = 0; u < GGML_CUDA_AR_LL_UNROLL; ++u) {
            if (i0 + u * gnt < npk) {
                v[u] = ggml_cuda_ar_ll_load(ll_other + i0 + u * gnt);
            }
        }
        #pragma unroll
        for (int u = 0; u < GGML_CUDA_AR_LL_UNROLL; ++u) {
            const int i = i0 + u * gnt;
            if (i < npk) {
                while (v[u].y != (uint32_t) token) {
                    v[u] = ggml_cuda_ar_ll_load(ll_other + i);
                }
                T_wire wire[W];
                memcpy(wire, &v[u].x, sizeof(v[u].x));
                #pragma unroll
                for (int k = 0; k < W; ++k) {
                    const int j = i * W + k;
                    if (j < count) {
                        const T_dst reduced = ggml_cuda_ar_combine<T_dst, T_wire>(sendbuf[j], wire[k]);
                        recvbuf[j] = reduced;
                        if constexpr (HC_POST) {
                            static_assert(std::is_same_v<T_dst, float>, "mHC consumes F32");
                            const int row = j / hc.width;
                            const int col = j % hc.width;
                            float residual[4];
#pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                residual[s] = hc.residual[col + s*hc.sr1 + row*hc.sr2];
                            }
#pragma unroll
                            for (int d = 0; d < 4; ++d) {
                                float sum = __fmul_rn(reduced, hc.post[d + row*hc.sp1]);
#pragma unroll
                                for (int s = 0; s < 4; ++s) {
                                    sum = __fmaf_rn(residual[s], hc.comb[d + s*hc.sc1 + row*hc.sc2], sum);
                                }
                                hc.dst[col + d*hc.sd1 + row*hc.sd2] = sum;
                            }
                        }
                    }
                }
            }
        }
    }

    // Every thread has read the token: publish it for the next call.
    __syncthreads();
    if (tid == 0) {
        ggml_cuda_ar_signal_set(counter, token);
    }
}

// Combined load-convert-add kernel.  The peer's contribution arrives as T_src
// (which may be a lower-precision type than T_dst when the BF16 round-trip is
// active).  For bit-equivalence between the two GPUs, dst is first rounded
// through T_src's precision via ggml_cuda_cast -- peer already truncated its
// own value the same way before sending -- so both sides perform identical
// arithmetic.  When T_dst == T_src the round-trip cast is a no-op.
template <typename T_dst, typename T_src>
static __global__ void ggml_cuda_ar_add_kernel(
        T_dst       * __restrict__ dst,
        const T_src * __restrict__ src,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        const T_src d_low = ggml_cuda_cast<T_src>(dst[i]);
        dst[i] = ggml_cuda_cast<T_dst>(
            ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(src[i]));
    }
}

template <typename T>
struct ggml_cuda_ar_rank_ptrs {
    T * ptr[GGML_CUDA_MAX_DEVICES] = {};
};

template <typename T_wire>
using ggml_cuda_ar_accumulator = std::conditional_t<std::is_same_v<T_wire, uint32_t>, uint32_t, float>;

template <typename T_wire>
static __device__ __forceinline__ ggml_cuda_ar_accumulator<T_wire> ggml_cuda_ar_accumulate(
        ggml_cuda_ar_accumulator<T_wire> sum, T_wire value, int rank) {
    if constexpr (std::is_same_v<T_wire, uint32_t>) {
        return sum | value;
    } else {
        const float v = ggml_cuda_cast<float>(value);
        return rank == 0 ? v : __fadd_rn(sum, v);
    }
}

// Every receiver adds the original shares in increasing rank order, rounding only at the wire and destination.
template <typename T_dst, typename T_wire, bool peer_push = false>
static __global__ void ggml_cuda_ar_kernel_n(
        T_dst * data, ggml_cuda_ar_rank_ptrs<T_wire> staging, ggml_cuda_ar_rank_ptrs<T_wire> receives, size_t slot_elems, int count,
        int * arrival, int rank, int n_ranks, int * counter) {
    constexpr int V = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int A = GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int);
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gtid = bid * blockDim.x + tid;
    const int gnt = gridDim.x * blockDim.x;
    const int nv = count / V;
    const int tail = nv * V;
    __shared__ int token_shared;
    if (tid == 0) { token_shared = ggml_cuda_ar_signal_get(counter) + 1; }
    __syncthreads();
    const int token = token_shared;
    const size_t offset = (size_t) (token & 1) * slot_elems;
    for (int i = gtid; i < nv; i += gnt) {
        T_wire wire[V];
#pragma unroll
        for (int k = 0; k < V; ++k) { wire[k] = ggml_cuda_cast<T_wire>(data[i*V + k]); }
        if constexpr (peer_push) {
            for (int peer = 0; peer < n_ranks; ++peer) {
                if (peer != rank) { ggml_cuda_memcpy_1<sizeof(wire)>(staging.ptr[peer] + offset + i*V, wire); }
            }
        } else {
            ggml_cuda_memcpy_1<sizeof(wire)>(staging.ptr[rank] + offset + i*V, wire);
        }
    }
    if (bid == 0 && tid < count - tail) {
        const T_wire wire = ggml_cuda_cast<T_wire>(data[tail + tid]);
        if constexpr (peer_push) {
            for (int peer = 0; peer < n_ranks; ++peer) {
                if (peer != rank) { staging.ptr[peer][offset + tail + tid] = wire; }
            }
        } else {
            staging.ptr[rank][offset + tail + tid] = wire;
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        int * slots = arrival + (size_t) (token & 1) * n_ranks * GGML_CUDA_AR_ARRIVAL_BLOCKS * A;
        ggml_cuda_ar_signal_set(slots + (rank*GGML_CUDA_AR_ARRIVAL_BLOCKS + bid)*A, token);
        __threadfence_system();
        for (int peer = 0; peer < n_ranks; ++peer) {
            if (peer == rank) { continue; }
            while (ggml_cuda_ar_signal_get(slots + (peer*GGML_CUDA_AR_ARRIVAL_BLOCKS + bid)*A) != token) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
                __nanosleep(100);
#else
                NO_DEVICE_CODE;
#endif
            }
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = gtid; i < nv; i += gnt) {
        ggml_cuda_ar_accumulator<T_wire> sum[V] = {};
        for (int peer = 0; peer < n_ranks; ++peer) {
            T_wire wire[V];
            if (peer == rank) {
#pragma unroll
                for (int k = 0; k < V; ++k) { wire[k] = ggml_cuda_cast<T_wire>(data[i*V + k]); }
            } else {
                ggml_cuda_memcpy_1<sizeof(wire)>(wire, receives.ptr[peer] + offset + i*V);
            }
#pragma unroll
            for (int k = 0; k < V; ++k) { sum[k] = ggml_cuda_ar_accumulate<T_wire>(sum[k], wire[k], peer); }
        }
#pragma unroll
        for (int k = 0; k < V; ++k) { data[i*V + k] = ggml_cuda_cast<T_dst>(sum[k]); }
    }
    if (bid == 0 && tid < count - tail) {
        ggml_cuda_ar_accumulator<T_wire> sum = {};
        for (int peer = 0; peer < n_ranks; ++peer) {
            const T_wire v = peer == rank ? ggml_cuda_cast<T_wire>(data[tail + tid]) : receives.ptr[peer][offset + tail + tid];
            sum = ggml_cuda_ar_accumulate<T_wire>(sum, v, peer);
        }
        data[tail + tid] = ggml_cuda_cast<T_dst>(sum);
    }
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(counter + 1, 1) == (int) gridDim.x - 1) {
            atomicExch(counter + 1, 0);
            ggml_cuda_ar_signal_set(counter, token);
            __threadfence();
        }
    }
}

// Owner-sliced gather: each rank publishes only its own elements, and each non-owned element is read from its owner.
struct ggml_cuda_ar_owner_layout {
    int64_t begin[GGML_CUDA_MAX_DEVICES] = {};
    int64_t len[GGML_CUDA_MAX_DEVICES] = {};
    bool valid = false;
    uint32_t host_period = 0; // words until the owner ranges repeat (16-byte aligned for SM host_slices)
    int64_t ce_period = 0;    // words until the owner ranges repeat (4-byte aligned for copy-engine gather)
    int64_t period = 0;       // the reduction to owners: elements until the ranges repeat, 0 when they do not
};

// An element's place in the owner ranges, which repeat every owner.period elements when it is set.
static __device__ __forceinline__ int ggml_cuda_ar_owner_pos(const ggml_cuda_ar_owner_layout & owner, int index) {
    return owner.period > 0 ? index % (int) owner.period : index;
}

static __device__ int ggml_cuda_ar_owner_of(const ggml_cuda_ar_owner_layout & owner, int index, int n_ranks) {
    for (int peer = 0; peer < n_ranks; ++peer) {
        if (index >= owner.begin[peer] && index < owner.begin[peer] + owner.len[peer]) {
            return peer;
        }
    }
    return -1;
}

// The sender and receiver use the same stripe within each owner, so each arrival flag covers its block's reads.
static __device__ __forceinline__ void ggml_cuda_ar_copy_owner(
        uint32_t * dst, const uint32_t * src, int begin, int end, int gtid, int gnt) {
    const int first = min(end, (begin + 3) & ~3);
    const int last = max(first, end & ~3);
    if (begin + gtid < first) { dst[begin + gtid] = src[begin + gtid]; }
    for (int i = first/4 + gtid; i < last/4; i += gnt) {
        reinterpret_cast<uint4 *>(dst)[i] = reinterpret_cast<const uint4 *>(src)[i];
    }
    if (last + gtid < end) { dst[last + gtid] = src[last + gtid]; }
}

#if CUDART_VERSION >= 12000 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
#define GGML_CUDA_AR_GRID_CONSTANT __grid_constant__
#else
#define GGML_CUDA_AR_GRID_CONSTANT
#endif

// Count the owner's uint4 vectors before pos in a repeating row of period vectors.
static __device__ __forceinline__ uint32_t ggml_cuda_ar_stripe_prefix(
        uint32_t pos, uint32_t begin, uint32_t width, uint32_t period) {
    return (pos/period)*width + min(max(pos%period, begin) - begin, width);
}

static __device__ void ggml_cuda_ar_copy_stripes(uint32_t * dst, const uint32_t * src,
        uint32_t begin, uint32_t width, uint32_t period, uint32_t phase, uint32_t count, int tid, int stride) {
    if (width == 0) {
        return;
    }
    begin /= 4;
    width /= 4;
    period /= 4;
    phase /= 4;
    const uint32_t first = ggml_cuda_ar_stripe_prefix(phase, begin, width, period);
    const uint32_t last = ggml_cuda_ar_stripe_prefix(phase + count/4, begin, width, period);
    for (uint32_t i = first + tid; i < last; i += stride) {
        const uint32_t index = (i/width)*period + begin + i%width - phase;
        ((uint4 *) dst)[index] = ((const uint4 *) src)[index];
    }
}

template <bool host = false>
static __global__ void ggml_cuda_ar_owner_gather_kernel_n(
        uint32_t * data, GGML_CUDA_AR_GRID_CONSTANT const ggml_cuda_ar_rank_ptrs<uint32_t> staging,
        GGML_CUDA_AR_GRID_CONSTANT const ggml_cuda_ar_rank_ptrs<uint32_t> receives, size_t slot_elems,
        GGML_CUDA_AR_GRID_CONSTANT const ggml_cuda_ar_owner_layout owner, int * arrival, int rank, int n_ranks, int * counter,
        uint32_t phase = 0, uint32_t count = 0) {
    constexpr int A = GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int);
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gtid = bid * blockDim.x + tid;
    const int gnt = gridDim.x * blockDim.x;
    __shared__ int token_shared;
    if (tid == 0) { token_shared = ggml_cuda_ar_signal_get(counter) + 1; }
    __syncthreads();
    const int token = token_shared;
    const size_t offset = (size_t) (token & 1) * slot_elems;
    const int own_begin = (int) owner.begin[rank];
    const int own_end = own_begin + (int) owner.len[rank];
    if constexpr (host) {
        ggml_cuda_ar_copy_stripes(staging.ptr[rank] + offset, data, own_begin, owner.len[rank], owner.host_period, phase, count, gtid, gnt);
    } else {
#pragma unroll 1
        for (int dst = 0; dst < n_ranks; ++dst) {
            if (dst != rank) {
                ggml_cuda_ar_copy_owner(staging.ptr[dst] + offset, data, own_begin, own_end, gtid, gnt);
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        int * slots = arrival + (size_t) (token & 1) * n_ranks * GGML_CUDA_AR_ARRIVAL_BLOCKS * A;
        ggml_cuda_ar_signal_set(slots + (rank*GGML_CUDA_AR_ARRIVAL_BLOCKS + bid)*A, token);
        __threadfence_system();
        for (int peer = 0; peer < n_ranks; ++peer) {
            if (peer == rank) { continue; }
            while (ggml_cuda_ar_signal_get(slots + (peer*GGML_CUDA_AR_ARRIVAL_BLOCKS + bid)*A) != token) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
                __nanosleep(100);
#else
                NO_DEVICE_CODE;
#endif
            }
        }
    }
    __syncthreads();
    __threadfence_system();
#pragma unroll 1
    for (int src = 0; src < n_ranks; ++src) {
        if (src != rank) {
            const int begin = (int) owner.begin[src];
            const int end = begin + (int) owner.len[src];
            if constexpr (host) {
                ggml_cuda_ar_copy_stripes(data, receives.ptr[src] + offset, begin, owner.len[src], owner.host_period, phase, count, gtid, gnt);
            } else {
                ggml_cuda_ar_copy_owner(data, receives.ptr[src] + offset, begin, end, gtid, gnt);
            }
        }
    }
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(counter + 1, 1) == (int) gridDim.x - 1) {
            atomicExch(counter + 1, 0);
            ggml_cuda_ar_signal_set(counter, token);
            __threadfence();
        }
    }
}

// Reduce to owners on the chunked kernel's staging (ggml_cuda_ar_kernel_n's): a rank sends only the elements another
// rank owns, each to its owner (sends.ptr[owner], the owner's inbox from this rank, or this rank's host staging), and
// sums only its own, from the same shares (receives.ptr[peer]) in the same increasing rank order, so its elements take
// the AllReduce's bits while its others keep its share. Every block still waits for that block of every peer, so the
// ranks stay in lockstep (a rank that owns nothing would otherwise run ahead into a slot its peers still read).
#undef GGML_CUDA_AR_GRID_CONSTANT

template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_owner_reduce_kernel_n(
        T_dst * data, ggml_cuda_ar_rank_ptrs<T_wire> sends, ggml_cuda_ar_rank_ptrs<T_wire> receives, size_t slot_elems, int count,
        ggml_cuda_ar_owner_layout owner, int * arrival, int rank, int n_ranks, int * counter) {
    constexpr int V = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int A = GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int);
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gtid = bid * blockDim.x + tid;
    const int gnt = gridDim.x * blockDim.x;
    const int nv = count / V;
    const int tail = nv * V;
    const int own_begin = (int) owner.begin[rank];
    const int own_end = own_begin + (int) owner.len[rank];
    __shared__ int token_shared;
    if (tid == 0) { token_shared = ggml_cuda_ar_signal_get(counter) + 1; }
    __syncthreads();
    const int token = token_shared;
    const size_t offset = (size_t) (token & 1) * slot_elems;
    for (int i = gtid; i < nv; i += gnt) {
        const int first = i*V;
        const int pos = ggml_cuda_ar_owner_pos(owner, first);
        const int peer = ggml_cuda_ar_owner_of(owner, pos, n_ranks);
        if (peer >= 0 && pos + V <= owner.begin[peer] + owner.len[peer]) {
            if (peer != rank) {
                T_wire wire[V];
#pragma unroll
                for (int k = 0; k < V; ++k) { wire[k] = ggml_cuda_cast<T_wire>(data[first + k]); }
                ggml_cuda_memcpy_1<sizeof(wire)>(sends.ptr[peer] + offset + first, wire);
            }
            continue;
        }
#pragma unroll
        for (int k = 0; k < V; ++k) {
            const int dst = ggml_cuda_ar_owner_of(owner, ggml_cuda_ar_owner_pos(owner, first + k), n_ranks);
            if (dst >= 0 && dst != rank) { sends.ptr[dst][offset + first + k] = ggml_cuda_cast<T_wire>(data[first + k]); }
        }
    }
    if (bid == 0 && tid < count - tail) {
        const int dst = ggml_cuda_ar_owner_of(owner, ggml_cuda_ar_owner_pos(owner, tail + tid), n_ranks);
        if (dst >= 0 && dst != rank) { sends.ptr[dst][offset + tail + tid] = ggml_cuda_cast<T_wire>(data[tail + tid]); }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        int * slots = arrival + (size_t) (token & 1) * n_ranks * GGML_CUDA_AR_ARRIVAL_BLOCKS * A;
        ggml_cuda_ar_signal_set(slots + (rank*GGML_CUDA_AR_ARRIVAL_BLOCKS + bid)*A, token);
        __threadfence_system();
        for (int peer = 0; peer < n_ranks; ++peer) {
            if (peer == rank) { continue; }
            while (ggml_cuda_ar_signal_get(slots + (peer*GGML_CUDA_AR_ARRIVAL_BLOCKS + bid)*A) != token) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
                __nanosleep(100);
#else
                NO_DEVICE_CODE;
#endif
            }
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = gtid; i < nv; i += gnt) {
        const int first = i*V;
        const int pos = ggml_cuda_ar_owner_pos(owner, first);
        // a vector that runs past the period's end goes element by element
        const bool wraps = owner.period > 0 && pos + V > owner.period;
        if (!wraps && (pos + V <= own_begin || pos >= own_end)) { continue; }
        if (pos >= own_begin && pos + V <= own_end) {
            ggml_cuda_ar_accumulator<T_wire> sum[V] = {};
            for (int peer = 0; peer < n_ranks; ++peer) {
                T_wire wire[V];
                if (peer == rank) {
#pragma unroll
                    for (int k = 0; k < V; ++k) { wire[k] = ggml_cuda_cast<T_wire>(data[first + k]); }
                } else {
                    ggml_cuda_memcpy_1<sizeof(wire)>(wire, receives.ptr[peer] + offset + first);
                }
#pragma unroll
                for (int k = 0; k < V; ++k) { sum[k] = ggml_cuda_ar_accumulate<T_wire>(sum[k], wire[k], peer); }
            }
#pragma unroll
            for (int k = 0; k < V; ++k) { data[first + k] = ggml_cuda_cast<T_dst>(sum[k]); }
            continue;
        }
#pragma unroll
        for (int k = 0; k < V; ++k) {
            const int index = first + k;
            const int at = ggml_cuda_ar_owner_pos(owner, index);
            if (at < own_begin || at >= own_end) { continue; }
            ggml_cuda_ar_accumulator<T_wire> sum = {};
            for (int peer = 0; peer < n_ranks; ++peer) {
                const T_wire v = peer == rank ? ggml_cuda_cast<T_wire>(data[index]) : receives.ptr[peer][offset + index];
                sum = ggml_cuda_ar_accumulate<T_wire>(sum, v, peer);
            }
            data[index] = ggml_cuda_cast<T_dst>(sum);
        }
    }
    const int tail_pos = ggml_cuda_ar_owner_pos(owner, tail + tid);
    if (bid == 0 && tid < count - tail && tail_pos >= own_begin && tail_pos < own_end) {
        const int index = tail + tid;
        ggml_cuda_ar_accumulator<T_wire> sum = {};
        for (int peer = 0; peer < n_ranks; ++peer) {
            const T_wire v = peer == rank ? ggml_cuda_cast<T_wire>(data[index]) : receives.ptr[peer][offset + index];
            sum = ggml_cuda_ar_accumulate<T_wire>(sum, v, peer);
        }
        data[index] = ggml_cuda_cast<T_dst>(sum);
    }
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(counter + 1, 1) == (int) gridDim.x - 1) {
            atomicExch(counter + 1, 0);
            ggml_cuda_ar_signal_set(counter, token);
            __threadfence();
        }
    }
}

template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_ll_kernel_n(
        T_dst * data, ggml_cuda_ar_rank_ptrs<uint2> sends, ggml_cuda_ar_rank_ptrs<const uint2> receives,
        int slot_packets, int count, int rank, int n_ranks, int * counter) {
    constexpr int W = 4 / sizeof(T_wire);
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int npk = (count + W - 1) / W;
    const int token = ggml_cuda_ar_signal_get(counter) + 1;
    const size_t offset = (size_t) (token & 1) * slot_packets;
    for (int i = tid; i < npk; i += nt) {
        T_wire wire[W];
#pragma unroll
        for (int k = 0; k < W; ++k) {
            wire[k] = i*W + k < count ? ggml_cuda_cast<T_wire>(data[i*W + k]) : ggml_cuda_ar_wire_zero<T_wire>();
        }
        uint32_t bits;
        memcpy(&bits, wire, sizeof(bits));
        for (int peer = 0; peer < n_ranks; ++peer) {
            if (sends.ptr[peer]) { ggml_cuda_ar_ll_store(sends.ptr[peer] + offset + i, bits, (uint32_t) token); }
        }
    }
    for (int i0 = tid; i0 < npk; i0 += GGML_CUDA_AR_LL_UNROLL * nt) {
        ggml_cuda_ar_accumulator<T_wire> sum[GGML_CUDA_AR_LL_UNROLL][W] = {};
        for (int peer = 0; peer < n_ranks; ++peer) {
            uint2 packets[GGML_CUDA_AR_LL_UNROLL];
#pragma unroll
            for (int u = 0; u < GGML_CUDA_AR_LL_UNROLL; ++u) {
                if (peer != rank && i0 + u*nt < npk) {
                    packets[u] = ggml_cuda_ar_ll_load(receives.ptr[peer] + offset + i0 + u*nt);
                }
            }
#pragma unroll
            for (int u = 0; u < GGML_CUDA_AR_LL_UNROLL; ++u) {
                const int i = i0 + u*nt;
                if (i >= npk) { continue; }
                T_wire wire[W];
                if (peer == rank) {
#pragma unroll
                    for (int k = 0; k < W; ++k) {
                        wire[k] = i*W + k < count ? ggml_cuda_cast<T_wire>(data[i*W + k]) : ggml_cuda_ar_wire_zero<T_wire>();
                    }
                } else {
                    while (packets[u].y != (uint32_t) token) {
                        packets[u] = ggml_cuda_ar_ll_load(receives.ptr[peer] + offset + i);
                    }
                    memcpy(wire, &packets[u].x, sizeof(wire));
                }
#pragma unroll
                for (int k = 0; k < W; ++k) { sum[u][k] = ggml_cuda_ar_accumulate<T_wire>(sum[u][k], wire[k], peer); }
            }
        }
#pragma unroll
        for (int u = 0; u < GGML_CUDA_AR_LL_UNROLL; ++u) {
#pragma unroll
            for (int k = 0; k < W; ++k) {
                const int j = (i0 + u*nt)*W + k;
                if (j < count) { data[j] = ggml_cuda_cast<T_dst>(sum[u][k]); }
            }
        }
    }
    __syncthreads();
    if (tid == 0) { ggml_cuda_ar_signal_set(counter, token); }
}

template <typename T_dst, typename T_wire, bool owned_rows = false>
static __global__ void ggml_cuda_ar_add_kernel_n(
        T_dst * dst, const T_wire * peers, size_t peer_elems, int count, int rank, int n_ranks) {
    if constexpr (!owned_rows && std::is_same_v<T_dst, float> && std::is_same_v<T_wire, nv_bfloat16>) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL
        if ((((uintptr_t) dst) & 31u) == 0 && (((uintptr_t) peers) & 15u) == 0 &&
                (peer_elems & 7u) == 0 && (count & 7) == 0) {
            const int n_vec = count >> 3;
            const size_t peer_vecs = peer_elems >> 3;
            const int4 * peers8 = reinterpret_cast<const int4 *>(peers);
            const uint64_t policy = ggml_cuda_l2_policy_evict_first();
            for (int v = blockIdx.x*blockDim.x + threadIdx.x; v < n_vec; v += gridDim.x*blockDim.x) {
                int4 lo_i, hi_i;
                ggml_cuda_ldg_256(dst + (size_t(v) << 3), lo_i, hi_i);
                float d[8];
                memcpy(d + 0, &lo_i, sizeof(int4));
                memcpy(d + 4, &hi_i, sizeof(int4));
                float s[8] = {};
                for (int peer = 0; peer < n_ranks; ++peer) {
                    nv_bfloat16 w[8];
                    if (peer == rank) {
#pragma unroll
                        for (int k = 0; k < 8; ++k) { w[k] = ggml_cuda_cast<nv_bfloat16>(d[k]); }
                    } else {
                        const int index = peer < rank ? peer : peer - 1;
                        const int4 raw = ggml_cuda_ldg_128_evict_first(peers8 + index*peer_vecs + v, policy);
                        memcpy(w, &raw, sizeof(raw));
                    }
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        s[k] = ggml_cuda_ar_accumulate<nv_bfloat16>(s[k], w[k], peer);
                    }
                }
                memcpy(&lo_i, s + 0, sizeof(int4));
                memcpy(&hi_i, s + 4, sizeof(int4));
                ggml_cuda_stg_256(dst + (size_t(v) << 3), lo_i, hi_i);
            }
            return;
        }
#endif
        if ((((uintptr_t) dst | (uintptr_t) peers) & 15u) == 0 && (peer_elems & 3u) == 0 && (count & 3) == 0) {
            const int n_vec = count >> 2;
            const size_t peer_vecs = peer_elems >> 2;
            float4 * dst4 = reinterpret_cast<float4 *>(dst);
            const uint2 * peers4 = reinterpret_cast<const uint2 *>(peers);
            for (int v = blockIdx.x*blockDim.x + threadIdx.x; v < n_vec; v += gridDim.x*blockDim.x) {
                const float4 d = dst4[v];
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (int peer = 0; peer < n_ranks; ++peer) {
                    nv_bfloat16 w[4];
                    if (peer == rank) {
                        w[0] = ggml_cuda_cast<nv_bfloat16>(d.x);
                        w[1] = ggml_cuda_cast<nv_bfloat16>(d.y);
                        w[2] = ggml_cuda_cast<nv_bfloat16>(d.z);
                        w[3] = ggml_cuda_cast<nv_bfloat16>(d.w);
                    } else {
                        const int index = peer < rank ? peer : peer - 1;
                        const uint2 raw = peers4[index*peer_vecs + v];
                        memcpy(w, &raw, sizeof(raw));
                    }
                    s0 = ggml_cuda_ar_accumulate<nv_bfloat16>(s0, w[0], peer);
                    s1 = ggml_cuda_ar_accumulate<nv_bfloat16>(s1, w[1], peer);
                    s2 = ggml_cuda_ar_accumulate<nv_bfloat16>(s2, w[2], peer);
                    s3 = ggml_cuda_ar_accumulate<nv_bfloat16>(s3, w[3], peer);
                }
                dst4[v] = make_float4(s0, s1, s2, s3);
            }
            return;
        }
    }
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < count; i += gridDim.x*blockDim.x) {
        const int dst_i = owned_rows ? (i / 1152) * 4608 + rank * 1152 + i % 1152 : i;
        ggml_cuda_ar_accumulator<T_wire> sum = {};
        for (int peer = 0; peer < n_ranks; ++peer) {
            const int index = peer < rank ? peer : peer - 1;
            const T_wire v = peer == rank ? ggml_cuda_cast<T_wire>(dst[dst_i]) : peers[index*peer_elems + i];
            sum = ggml_cuda_ar_accumulate<T_wire>(sum, v, peer);
        }
        dst[dst_i] = ggml_cuda_cast<T_dst>(sum);
    }
}

// ---------------------------------------------------------------------------
// Captured copy-engine rendezvous
//
// The copy-engine route's cross-card guards are CUDA events recorded on one
// device's streams and waited on by another's. A whole-step capture keeps one
// graph a device (ggml-backend-meta.cpp), so such an event cannot join the two
// graphs. Inside a capture the same guards run as tiny kernels over mapped
// pinned counters instead: a sender bumps "sent" after its staging is in,
// a receiver bumps "read" once it has taken the share in, and each side spins
// on the pair. Both routes bump the same counters at the same points, live
// included, so a captured step replayed beside live steps shares one sequence
// per pair and every probe compares two runtime values -- never a constant
// baked at issue time.
//
// The counter block is carved out of one mapping, MAX_DEVICES-based whatever
// the rank count, indexed [row * GGML_CUDA_MAX_DEVICES + col].
// ---------------------------------------------------------------------------

static constexpr size_t GGML_CUDA_AR_CE_STRIDE = 16; // 64 bytes per counter slot to avoid false sharing across GPUs
static constexpr size_t GGML_CUDA_AR_CE_SENT = 0;
static constexpr size_t GGML_CUDA_AR_CE_READ = GGML_CUDA_MAX_DEVICES;
static constexpr size_t GGML_CUDA_AR_CE_DT_WROTE = GGML_CUDA_MAX_DEVICES + GGML_CUDA_MAX_DEVICES * GGML_CUDA_MAX_DEVICES;
static constexpr size_t GGML_CUDA_AR_CE_DT_ADD = GGML_CUDA_AR_CE_DT_WROTE + GGML_CUDA_MAX_DEVICES;
static constexpr size_t GGML_CUDA_AR_CE_LAND = GGML_CUDA_AR_CE_DT_ADD + GGML_CUDA_MAX_DEVICES * GGML_CUDA_MAX_DEVICES;
static constexpr size_t GGML_CUDA_AR_CE_TOK_COUNT =
    GGML_CUDA_AR_CE_LAND + GGML_CUDA_MAX_DEVICES * GGML_CUDA_MAX_DEVICES;

// System-scope release store and acquire load for mapped pinned rendezvous counters over PCIe.
static __device__ __forceinline__ void ggml_cuda_ar_sys_inc_release(uint32_t * ctr) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    const uint32_t next = *(const volatile uint32_t *) ctr + 1u;
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ctr), "r"(next) : "memory");
#else
    __threadfence_system();
    *(volatile uint32_t *) ctr = *(const volatile uint32_t *) ctr + 1u;
    __threadfence_system();
#endif
}

static __device__ __forceinline__ uint32_t ggml_cuda_ar_sys_load_acquire(const volatile uint32_t * ctr) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ctr) : "memory");
    return val;
#else
    const uint32_t val = *ctr;
    __threadfence_system();
    return val;
#endif
}

// GPU-scope release atomicAdd and acquire load for device-memory arrival counters on a single GPU.
static __device__ __forceinline__ void ggml_cuda_ar_gpu_inc_release(uint32_t * ctr) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(ctr) : "memory");
#else
    __threadfence();
    atomicAdd(ctr, 1u);
#endif
}

static __device__ __forceinline__ uint32_t ggml_cuda_ar_gpu_load_acquire(const uint32_t * ctr) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    uint32_t val;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(ctr) : "memory");
    return val;
#else
    const uint32_t val = *(const volatile uint32_t *) ctr;
    __threadfence();
    return val;
#endif
}

__global__ static void ggml_cuda_ar_pace_signal_gpu(uint32_t * ctr) {
    if (threadIdx.x == 0) {
        ggml_cuda_ar_gpu_inc_release(ctr);
    }
}

__global__ static void ggml_cuda_ar_pace_wait_gpu(const uint32_t * base, int n_devices, uint32_t target) {
    if (threadIdx.x != 0) {
        return;
    }
    for (int r = 0; r < n_devices; ++r) {
        const uint32_t * ctr = base + (size_t) r * GGML_CUDA_AR_CE_STRIDE;
        while ((int32_t) (ggml_cuda_ar_gpu_load_acquire(ctr) - target) < 0) {
#ifdef GGML_USE_HIP
            __builtin_amdgcn_s_sleep(4);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(64);
#endif
        }
    }
}

__global__ static void ggml_cuda_ar_pace_signal_sys(uint32_t * ctr) {
    if (threadIdx.x == 0) {
        ggml_cuda_ar_sys_inc_release(ctr);
    }
}

__global__ static void ggml_cuda_ar_pace_wait_sys(const volatile uint32_t * base, int n_devices, uint32_t target) {
    if (threadIdx.x != 0) {
        return;
    }
    for (int r = 0; r < n_devices; ++r) {
        const volatile uint32_t * ctr = base + (size_t) r * GGML_CUDA_AR_CE_STRIDE;
        while ((int32_t) (ggml_cuda_ar_sys_load_acquire(ctr) - target) < 0) {
#ifdef GGML_USE_HIP
            __builtin_amdgcn_s_sleep(4);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(100);
#endif
        }
    }
}

// Every counter below has exactly one device writing it, so system-scope release/acquire
// orders each bump after the stores of the copy or add that released it without needing
// host-native PCIe atomics.

__global__ static void ggml_cuda_ar_ce_bump(uint32_t * ctr) {
    if (threadIdx.x == 0) {
        ggml_cuda_ar_sys_inc_release(ctr);
    }
}

// Load the target from its counter at execution, not when the graph is captured.
template <bool wait_new>
static __device__ __forceinline__ void ggml_cuda_ar_ce_wait(
        const volatile uint32_t * waited, const volatile uint32_t * against) {
    const uint32_t target = ggml_cuda_ar_sys_load_acquire(against);
    while ((int32_t) (ggml_cuda_ar_sys_load_acquire(waited) - target) < (wait_new ? 1 : 0)) {
#ifdef GGML_USE_HIP
        __builtin_amdgcn_s_sleep(4);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
        __nanosleep(100);
#endif
    }
}

__global__ static void ggml_cuda_ar_ce_wait_geq(const volatile uint32_t * waited, const volatile uint32_t * against) {
    if (threadIdx.x == 0) {
        ggml_cuda_ar_ce_wait<false>(waited, against);
    }
}

__global__ static void ggml_cuda_ar_ce_wait_new(const volatile uint32_t * sent, const volatile uint32_t * read) {
    if (threadIdx.x == 0) {
        ggml_cuda_ar_ce_wait<true>(sent, read);
    }
}

// A sender waits down its column against its own publish counter. A receiver waits along its row against each peer's read counter.
template <bool wait_new>
__global__ static void ggml_cuda_ar_ce_wait_peers(
        const volatile uint32_t * waited, const volatile uint32_t * against, int self, int n_devices) {
    if (threadIdx.x == 0) {
        for (int peer = 0; peer < n_devices; ++peer) {
            if (peer == self) { continue; }
            const size_t offset = (size_t) peer * GGML_CUDA_AR_CE_STRIDE;
            if constexpr (wait_new) {
                ggml_cuda_ar_ce_wait<true>(waited + offset, against + offset);
            } else {
                ggml_cuda_ar_ce_wait<false>(waited + offset * GGML_CUDA_MAX_DEVICES, against);
            }
        }
    }
}

// every rank of self's row but itself took one more share in
__global__ static void ggml_cuda_ar_ce_read_all(uint32_t * read_base, int self, int n_devices) {
    if (threadIdx.x == 0) {
        for (int k = 0; k < n_devices; ++k) {
            if (k != self) {
                uint32_t * at = read_base + (size_t) (self * GGML_CUDA_MAX_DEVICES + k) * GGML_CUDA_AR_CE_STRIDE;
                ggml_cuda_ar_sys_inc_release(at);
            }
        }
    }
}

// card-to-card shares from src landed in every peer's scratch
static __global__ void ggml_cuda_ar_ce_publish_d2d(uint32_t * land_base, uint32_t * dt_wrote, int src, int n_devices) {
    if (threadIdx.x == 0) {
        for (int dest = 0; dest < n_devices; ++dest) {
            if (dest != src) {
                uint32_t * land = land_base + (size_t) (dest * GGML_CUDA_MAX_DEVICES + src) * GGML_CUDA_AR_CE_STRIDE;
                ggml_cuda_ar_sys_inc_release(land);
            }
        }
        ggml_cuda_ar_sys_inc_release(dt_wrote);
    }
}

// ---------------------------------------------------------------------------
// Pipeline structure
// ---------------------------------------------------------------------------

// Number of slots in the event / arrival ring.  Two slots is sufficient:
// lockstep guarantees the two GPUs are at most one AR (or chunk) apart, so
// slot[N%2] is always safe to reuse -- peer has already consumed slot[N%2]
// from AR N-2 by the time we get to AR N.  The chunked and LL kernels take
// their slot from the device (the token), so the host never waits for them.
// The copy-engine path's slot is only events, which it may record again as
// soon as the waits on their last record are issued (ggml_cuda_ar_acquire_slot).
static constexpr int GGML_CUDA_AR_POOL_SIZE = 2;

// Maximum chunk size (bytes per GPU) handled by one chunked kernel launch.
// Larger tensors are reduced by issuing multiple chunked launches.
static constexpr size_t GGML_CUDA_AR_MAX_BYTES = 1024 * 1024; // 1 MB
// Peer inboxes can hold a larger gather without splitting its owners across synchronization rounds.
static constexpr size_t GGML_CUDA_AR_PEER_MAX_BYTES = 2 * 1024 * 1024;

// The knobs GGML_CUDA_AR_LL_MAX_BYTES (16 KB) and GGML_CUDA_AR_P2P_MAX_BYTES (128 KB) set the largest wire size the host LL path
// and the card to card LL kernel reduce; 0 disables the path. Their defaults are in tunables.toml.

// Copy-engine path: largest tensor accepted on this path; sets host_large /
// dev_tmp allocation size.
static constexpr size_t GGML_CUDA_AR_COPY_MAX_BYTES = 32 * 1024 * 1024; // 32 MB

// The knob GGML_CUDA_AR_COPY_THRESHOLD (1 MB) is the AR wire size at which the copy-engine path takes over from the
// chunked-kernel path.
// Per-call CE chunk-size heuristic: chunk_bytes = clamp(nbytes / 4, MIN, MAX).
// The /4 keeps ~4 chunks in flight at any moment (good D2H/H2D overlap with
// the peer); the clamps cover the cases where nbytes/4 is too small (per-
// memcpy fixed cost dominates) or too large (chunk-level pipelining stalls).
// Env var GGML_CUDA_AR_COPY_CHUNK_BYTES can override with a fixed value.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN = 512 * 1024;       // 512 KB
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX = 2 * 1024 * 1024;  // 2 MB
// Absolute floor that an env-var override is allowed to set; this caps the
// per-slot copy-event array.  256 KB -> up to 128 chunks per 32 MB tensor.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN = 256 * 1024;
static constexpr int GGML_CUDA_AR_COPY_MAX_CHUNKS =
    static_cast<int>((GGML_CUDA_AR_COPY_MAX_BYTES + GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN - 1) /
                    GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);

struct ggml_cuda_ar_event_slot {
    cudaEvent_t app = nullptr;  // upstream computation complete
    cudaEvent_t cpy[GGML_CUDA_AR_COPY_MAX_CHUNKS] = {};  // copy-engine D2H chunks complete
    cudaEvent_t h2d = nullptr;  // copy-engine H2Ds complete (handoff AR stream -> compute stream)
    cudaEvent_t ker = nullptr;  // AllReduce kernel complete
};

// Mapped pinned host allocation: cudaHostAlloc + cudaHostGetDevicePointer
// in one place, with the host handle preserved for cudaFreeHost.  Used where
// the CPU never touches the buffer -- only the device reads/writes via the
// mapped device pointer.  Required on systems where cudaDevAttrCanUseHost-
// PointerForRegisteredMem is 0 and the host pointer can't be used as a
// device pointer.
struct ggml_cuda_ar_host_mapping {
    uint8_t * host = nullptr;   // cudaFreeHost handle; also the H-side ptr for cudaMemcpyAsync
    uint8_t * dev  = nullptr;   // device-side pointer for kernels / cudaMemset

    cudaError_t alloc(size_t bytes) {
        cudaError_t rc = cudaHostAlloc(reinterpret_cast<void **>(&host), bytes,
                                       cudaHostAllocPortable | cudaHostAllocMapped);
        if (rc != cudaSuccess) {
            host = nullptr;
            return rc;
        }
        rc = cudaHostGetDevicePointer(reinterpret_cast<void **>(&dev), host, 0);
        if (rc != cudaSuccess) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
        return rc;
    }

    void free() {
        if (host) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
    }
};

// Device memory on one card that its peer may also store to: cudaMalloc when both ranks are one GPU, else a VMM mapping
// both GPUs may access (ggml_cuda_ar_peer_alloc). Also holds a plain cudaMalloc that only its own card uses.
struct ggml_cuda_ar_peer_mem {
    void * dev  = nullptr;
    size_t size = 0;     // bytes allocated or mapped
    bool   vmm  = false; // mapped with cuMemMap

    template <typename T>
    T * as() const {
        return static_cast<T *>(dev);
    }
};

struct ggml_cuda_ar_pipeline {
    int      n_devices;
    int      devices[GGML_CUDA_MAX_DEVICES];
    size_t   buf_bytes;    // bytes per device in host_buf[]
    size_t   copy_bytes;   // bytes per device in host_large[] / dev_tmp[]
    size_t   copy_threshold;
    size_t   copy_chunk_bytes;
    bool     copy_tail_legacy; // GGML_CUDA_AR_COPY_TAIL_LEGACY: a payload's remainder is a chunk of its own, however short
    size_t   bf16_threshold; // tensors >= this size (bytes) are reduced via FP32->BF16 round-trip; 0 disables
    bool     wire_q8;        // GGML_CUDA_AR_WIRE_Q8: an F32 share the copy engines would carry in BF16 crosses in 8-bit blocks
    bool     gather_q8;      // GGML_CUDA_AR_GATHER_Q8: contiguous 32-aligned F32 row gathers cross in 36-byte block_q8_1
    size_t   ll_max_bytes;   // wire bytes up to which the host LL path reduces; 0 disables this path
    size_t   p2p_max_bytes;  // wire bytes up to which the LL kernel reduces card to card; 0 when off or unavailable
    bool     copy_peer;      // copy-engine shares go card to card, into the peer's dev_tmp (ggml_cuda_ar_allreduce_copy_peer)
    bool     gather_peer;    // large captured gathers push into a separate parity ring on each peer
    bool     host_slices;    // stage only owned gather words in host memory
    uint64_t n_host_slice_gathers;
    bool     gather_copy;    // stage owned gather slices via copy engines on the host route
    uint64_t n_copy_gathers;
    bool     owner_slices;   // captured gathers write only each rank's own slice to every peer
    bool     host_owner_rows;
    bool     host_owner_stream_ordered;
    int      gather_blocks;  // blocks the owner gather launches with (GGML_CUDA_AR_GATHER_BLOCKS)
    bool     reduce_owners;  // a reduce whose result each rank reads only in part sums only that part (ggml_cuda_ar_reduce_owned)
    uint64_t n_reduced_owned; // reductions summed to their owners, and to every rank, logged when the pipeline is freed
    uint64_t n_reduced_all;
    uint64_t n_chunked_peer;  // reductions on the chunked kernel that moved card to card, and through host memory
    uint64_t n_chunked_host;
    uint64_t n_split;         // reductions that went to owners and were gathered from them (GGML_CUDA_AR_SPLIT_REDUCE)
    uint64_t n_wire_q8;       // reductions to every rank that crossed in 8-bit blocks (wire_q8)
    uint64_t call_count;
    bool     slot_no_sync;        // GGML_CUDA_AR_SLOT_NO_SYNC: no two-back pacing at all
    bool     counter_sync_legacy; // GGML_CUDA_AR_COUNTER_SYNC_LEGACY: host cudaEventSynchronize pacing
    bool     pace_same_gpu;       // all ranks share one physical GPU: device-memory pacing counters
    ggml_cuda_ar_host_mapping pace_tokens; // mapped pinned pacing counters across physical GPUs
    uint32_t * pace_dev;          // device-memory pacing counters when pace_same_gpu
    uint32_t * pace_ptr;          // active pacing counter array (n_devices * GGML_CUDA_AR_CE_STRIDE)
    uint64_t pace_call_count;     // live copy-engine calls that signal pace_ptr

    // Per-device resources.
    ggml_cuda_ar_host_mapping host_buf[GGML_CUDA_MAX_DEVICES];   // pinned staging (chunked kernel)
    ggml_cuda_ar_host_mapping ll_buf[GGML_CUDA_MAX_DEVICES];     // pinned packets (LL kernel), 2 slots
    ggml_cuda_ar_peer_mem     p2p[GGML_CUDA_MAX_DEVICES];        // device packets (LL kernel card to card), 2 slots
    ggml_cuda_ar_peer_mem     gather_buf[GGML_CUDA_MAX_DEVICES]; // one parity ring per sender, local reads after peer writes
    ggml_cuda_ar_host_mapping host_large[GGML_CUDA_MAX_DEVICES]; // pinned staging (copy-engine), none under copy_peer
    // Device scratch for the copy-engine path: the peer's share, which the add_kernel adds. Under copy_peer the peer
    // copies it in, so it is mapped for both cards.
    ggml_cuda_ar_peer_mem     dev_tmp[GGML_CUDA_MAX_DEVICES];
    cudaStream_t             streams[GGML_CUDA_MAX_DEVICES];   // non-blocking
    // Copy-engine receives: the H2Ds of the peer's share run here, beside the D2Hs of the device's own share on
    // streams[], so a device takes in its peer's share while it sends its own. streams[] itself under
    // GGML_CUDA_AR_COPY_ONE_STREAM=1, where every receive waits for the device's last send.
    cudaStream_t             recv_streams[GGML_CUDA_MAX_DEVICES];
    // Copy-engine receives through host memory at three devices or more (ggml_cuda_ar_allreduce_copy_n), one stream a
    // peer: recv_peer_streams[i][k] takes in the share of device i's k-th peer in rank order, and recv_peer_done[i][k]
    // is recorded there once that share is in dev_tmp[i]. A share comes in as soon as its sender has staged it,
    // whatever the peers before it in rank order are doing: on one stream the receives ran in rank order, and a device
    // whose first peer was the last to send took nothing in until then. The sender waits on the event before it
    // overwrites its staging, the device's add waits on all of them. recv_rank_order: one stream and that order
    // (GGML_CUDA_AR_RECV_RANK_ORDER_LEGACY=1, GGML_CUDA_AR_COPY_ONE_STREAM=1); the streams and events are not made.
    // A reduction of fewer than recv_streams_min_bytes on the wire keeps the one stream and the rank order
    // (GGML_CUDA_AR_RECV_STREAMS_MIN_BYTES, default 65536, 0 for the streams at every size): its shares are a few
    // microseconds each, so the order can cost it no more than that, and four ranks on one RTX 5080 or 5070 Ti took 5
    // to 11 us longer over a reduction of under 32 KB on the streams. Which of the two the reduction before took is
    // in host_large_read_done_valid and recv_peer_done_valid, and the senders wait on that one's events.
    cudaStream_t             recv_peer_streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_DEVICES - 1];
    cudaEvent_t              recv_peer_done[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_DEVICES - 1];
    bool                     recv_peer_done_valid;
    bool                     recv_rank_order;
    size_t                   recv_streams_min_bytes;
    ggml_cuda_ar_event_slot  ev_pool[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_POOL_SIZE];

    // Copy-engine: per-device "I finished reading my peer's host_large"
    // event.  Indexed by RECORDER device.  Recorded same-device on recv_streams[i]
    // after stage 2's last H2D from host_large[peer].  Waited cross-device
    // by peer's stage-1 stream before the next AR overwrites host_large[peer].
    cudaEvent_t              host_large_read_done[GGML_CUDA_MAX_DEVICES];
    bool                     host_large_read_done_valid;

    // Copy-engine: per-device "my add_kernel is done with dev_tmp" event.
    // Recorded on the compute stream after each add_kernel; the receive
    // stream waits on it before the next copy_impl's H2D overwrites dev_tmp.  Lets us
    // single-buffer dev_tmp despite add_kernel running on a separate stream.
    cudaEvent_t              dev_tmp_kernel_done[GGML_CUDA_MAX_DEVICES];
    bool                     dev_tmp_kernel_done_valid;

    // Arrival ring: ARRIVAL_STRIDE bytes between adjacent ints, a block of
    // ARRIVAL_BLOCKS ints per (slot, rank) in that order (ggml_cuda_ar_kernel
    // indexes it).  Mapped pinned memory; CPU never reads/writes -- only the
    // kernel and cudaMemset.
    ggml_cuda_ar_host_mapping arrival;

    // Per-device chunked-kernel counters (device memory, 2 ints): the token of
    // the device's last AllReduce, and the blocks of the running call that have
    // finished (ggml_cuda_ar_kernel).
    int *                    counter[GGML_CUDA_MAX_DEVICES];

    // Mapped pinned counters for copy-engine capture (zeroed once on CPU at init; updated only by device kernels).
    ggml_cuda_ar_host_mapping ce_tokens;
    uint32_t               * ce_tok       = nullptr;

    // Captured conversions write BF16 or Q8 wire shares here rather than into a
    // pool block, so no captured node references allocator-managed memory:
    // one copy_bytes piece a device, admitted sizes fit inside one.
    ggml_cuda_ar_peer_mem      ce_wire[GGML_CUDA_MAX_DEVICES];

    // Per-device capture session id and call count, so intra-capture event waits stay within the same step.
    unsigned long long        ce_sess_id[GGML_CUDA_MAX_DEVICES]  = {};
    int                       ce_sess_calls[GGML_CUDA_MAX_DEVICES] = {};

    // this pipeline was born with GGML_CUDA_AR_COPY_ENGINE_CAPTURE=1 and without the LEGACY revert: its
    // copy-engine route may capture whole, and its rendezvous tokens exist
    bool                      ce_cap                             = false;
    // stream memory ops (cuStreamWaitValue32/WriteValue32/BatchMemOp) replace CE sync kernels when supported
    bool                      ce_memop                           = false;

    // a captured call ran and no capture is open now: if meta refused the step,
    // its pooled events need fresh records before the live route syncs one
    bool                      ce_refusal_possible                = false;
};

// The copy-engine path's event slot for its next call, once every device has
// ended the call two back: a wait a device a reduction, so the host queues no
// more than two reductions ahead. The wait guards no buffer. Every event of a
// slot is recorded and waited on within one call, a cudaStreamWaitEvent waits
// for the record current when it was called, and the buffers a call reuses
// are held by the devices: a sender waits for its peers' last read of its
// staging (host_large_read_done, recv_peer_done), a receiver for its own last
// add (dev_tmp_kernel_done), the compute stream for the last send. So
// GGML_CUDA_AR_SLOT_NO_SYNC=1 drops it and the host queues a whole step. It
// stays opt-in because it was slower where measured with ranks on two cards:
// on an RTX 5080 and an RTX 5070 Ti that drives a desktop, 23 x 4,096 on the
// BF16 wire, 43.6 us a reduction against 38.9 at the median (Nov 21, 2026),
// the 5070 Ti starting its receive 12.4 us after the 5080's send had ended;
// with both ranks on the 5080 alone it was faster, 36.4 against 37.4. On four
// cards the host already ran over 1 ms ahead with the wait. A caller that orders
// its storage reuse on its streams drops it too (stream_ordered: the host
// route's owned rows under GGML_CUDA_AR_HOST_OWNER_STREAM_ORDERED), and so does
// the captured copy-engine route (graph_captured): a capture cannot block its
// host, and reuse pacing lives in mapped counters and graph edges instead.
static void ggml_cuda_ar_pace_signal(const ggml_cuda_ar_pipeline * p, int rank, cudaStream_t stream) {
    uint32_t * ctr = p->pace_ptr + (size_t) rank * GGML_CUDA_AR_CE_STRIDE;
    if (p->pace_same_gpu) {
        ggml_cuda_ar_pace_signal_gpu<<<1, 32, 0, stream>>>(ctr);
    } else {
        ggml_cuda_ar_pace_signal_sys<<<1, 32, 0, stream>>>(ctr);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_ar_pace_wait(const ggml_cuda_ar_pipeline * p, uint32_t target, cudaStream_t stream) {
    if (p->pace_same_gpu) {
        ggml_cuda_ar_pace_wait_gpu<<<1, 32, 0, stream>>>(p->pace_ptr, p->n_devices, target);
    } else {
        ggml_cuda_ar_pace_wait_sys<<<1, 32, 0, stream>>>(p->pace_ptr, p->n_devices, target);
    }
    CUDA_CHECK(cudaGetLastError());
}

static int ggml_cuda_ar_acquire_slot(ggml_cuda_ar_pipeline * p, bool stream_ordered = false, bool graph_captured = false,
                                     uint32_t * pace_wait_target = nullptr) {
    if (pace_wait_target != nullptr) {
        *pace_wait_target = 0;
    }
    const int  slot        = static_cast<int>(p->call_count % GGML_CUDA_AR_POOL_SIZE);
    const bool pool_lapped = p->call_count >= GGML_CUDA_AR_POOL_SIZE;
    p->call_count++;

    if (!graph_captured && !p->slot_no_sync) {
        if (p->counter_sync_legacy) {
            if (pool_lapped && !stream_ordered) {
                for (int i = 0; i < p->n_devices; ++i) {
                    ggml_cuda_set_device(p->devices[i]);
                    CUDA_CHECK(cudaEventSynchronize(p->ev_pool[i][slot].ker));
                }
            }
        } else if (p->pace_ptr != nullptr) {
            // Device-side two-back arrival counter pacing: host never blocks.
            const uint64_t pk = p->pace_call_count++;
            if (!stream_ordered && pk >= GGML_CUDA_AR_POOL_SIZE && pace_wait_target != nullptr) {
                *pace_wait_target = (uint32_t) (pk - GGML_CUDA_AR_POOL_SIZE + 1);
            }
        }
    }

    return slot;
}

// Whether the backend's stream is being captured into a CUDA graph.
static bool ggml_cuda_ar_capturing(ggml_backend_t backend) {
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(cuda_ctx->device);
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(cuda_ctx->stream(), &status));
    return status != cudaStreamCaptureStatusNone;
}

// How a reduction of t goes: F32 at or over bf16_threshold bytes goes on the
// wire as BF16, halving the bytes pushed across PCIe (matches NCCL's
// behaviour), and nbytes on the wire at or over copy_threshold go over the
// copy engines, fewer over the chunked kernel.
struct ggml_cuda_ar_route {
    bool      use_bf16;
    ggml_type kernel_type;
    size_t    nbytes;
    bool      use_copy_engine;
};

static ggml_cuda_ar_route ggml_cuda_ar_route_of(const ggml_cuda_ar_pipeline * p, const ggml_tensor * t) {
    ggml_cuda_ar_route r;
    r.use_bf16 = t->type == GGML_TYPE_F32 && p->bf16_threshold > 0 && ggml_nbytes(t) >= p->bf16_threshold;
    r.kernel_type = r.use_bf16 ? GGML_TYPE_BF16 : t->type;
    r.nbytes = (size_t) ggml_nelements(t) * ggml_type_size(r.kernel_type);
    // No upper bound: copy_outer slices reductions larger than copy_bytes into
    // copy_bytes-sized pieces.
    r.use_copy_engine = p->copy_threshold > 0 && r.nbytes >= p->copy_threshold;
    return r;
}

// Packets one slot of the LL staging holds: a packet carries 4 wire bytes.
static size_t ggml_cuda_ar_ll_slot_packets(const ggml_cuda_ar_pipeline * p) {
    return (p->ll_max_bytes + 3) / 4;
}

// Packets one slot of a P2P inbox holds.
static size_t ggml_cuda_ar_p2p_slot_packets(const ggml_cuda_ar_pipeline * p) {
    return (p->p2p_max_bytes + 3) / 4;
}

// Per-AR copy-engine chunk size: env-var override if set, else heuristic
// (clamp(nbytes/4, HEURISTIC_MIN, HEURISTIC_MAX)), the payload then cut into
// as many equal chunks as it holds of those, to the nearest, each a whole
// number of 4 KB: a remainder under half a chunk rides with the chunks before
// it.  69 x 4,096 on a BF16 wire is 565,248 bytes, which the clamp alone sent
// as 524,288 and 40,960: the tail and its event on the sender, and one more
// copy and wait a peer on each receiver, about 7 us of a reduction's 72 with
// no kernel on a card (four RTX PRO 6000 S, Nov 11, 2026).  A chunk is at most
// half again the clamp's.  GGML_CUDA_AR_COPY_TAIL_LEGACY=1: the clamp alone.
static size_t ggml_cuda_ar_chunk_bytes(const ggml_cuda_ar_pipeline * p, size_t nbytes) {
    if (p->copy_chunk_bytes > 0) {
        return p->copy_chunk_bytes;
    }
    const size_t chunk = std::min(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX,
                                  std::max(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN, nbytes / 4));
    if (p->copy_tail_legacy || nbytes <= chunk) {
        return chunk;
    }
    const size_t chunks = (nbytes + chunk / 2) / chunk;
    const size_t page   = 4096;
    return ((nbytes + chunks - 1) / chunks + page - 1) / page * page;
}

static void ggml_cuda_ar_wait_for_compute(
        ggml_cuda_ar_pipeline * p, ggml_backend_cuda_context * cuda_ctx, int rank, int slot) {
    ggml_cuda_ar_event_slot & ev = p->ev_pool[rank][slot];
    CUDA_CHECK(cudaEventRecord(ev.app, cuda_ctx->stream()));
    CUDA_CHECK(cudaStreamWaitEvent(p->streams[rank], ev.app));
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_CUDA_NO_VMM) && defined(CUDA_VERSION) && CUDA_VERSION >= 12000
#define GGML_CUDA_AR_HAS_STREAM_MEM_OPS 1
#else
#define GGML_CUDA_AR_HAS_STREAM_MEM_OPS 0
#endif

// The rendezvous counters at [row * GGML_CUDA_MAX_DEVICES + col] of each block
static uint32_t * ggml_cuda_ar_ce_at(const ggml_cuda_ar_pipeline * p, size_t base, int row, int col) {
    return p->ce_tok + (base + (size_t) row * GGML_CUDA_MAX_DEVICES + col) * GGML_CUDA_AR_CE_STRIDE;
}

#if GGML_CUDA_AR_HAS_STREAM_MEM_OPS
static void ggml_cuda_ar_ce_memop_wait_peers(
        const ggml_cuda_ar_pipeline * p, size_t base, int fixed_idx, bool fixed_is_col, uint32_t value, cudaStream_t stream) {
    CUstream s = reinterpret_cast<CUstream>(stream);
    if (p->n_devices == 2) {
        const int other = 1 - fixed_idx;
        const int row = fixed_is_col ? other : fixed_idx;
        const int col = fixed_is_col ? fixed_idx : other;
        CU_CHECK(cuStreamWaitValue32(s, reinterpret_cast<CUdeviceptr>(ggml_cuda_ar_ce_at(p, base, row, col)),
                                     value, CU_STREAM_WAIT_VALUE_EQ));
        return;
    }
    CUstreamBatchMemOpParams ops[GGML_CUDA_MAX_DEVICES] = {};
    unsigned int n_ops = 0;
    for (int peer = 0; peer < p->n_devices; ++peer) {
        if (peer == fixed_idx) { continue; }
        const int row = fixed_is_col ? peer : fixed_idx;
        const int col = fixed_is_col ? fixed_idx : peer;
        ops[n_ops].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        ops[n_ops].waitValue.address   = reinterpret_cast<CUdeviceptr>(ggml_cuda_ar_ce_at(p, base, row, col));
        ops[n_ops].waitValue.value     = value;
        ops[n_ops].waitValue.flags     = CU_STREAM_WAIT_VALUE_EQ;
        ++n_ops;
    }
    CU_CHECK(cuStreamBatchMemOp(s, n_ops, ops, 0));
}

static void ggml_cuda_ar_ce_memop_write_peers(
        const ggml_cuda_ar_pipeline * p, size_t base, int fixed_idx, bool fixed_is_col, uint32_t value, cudaStream_t stream) {
    CUstream s = reinterpret_cast<CUstream>(stream);
    if (p->n_devices == 2) {
        const int other = 1 - fixed_idx;
        const int row = fixed_is_col ? other : fixed_idx;
        const int col = fixed_is_col ? fixed_idx : other;
        CU_CHECK(cuStreamWriteValue32(s, reinterpret_cast<CUdeviceptr>(ggml_cuda_ar_ce_at(p, base, row, col)),
                                      value, CU_STREAM_WRITE_VALUE_DEFAULT));
        return;
    }
    CUstreamBatchMemOpParams ops[GGML_CUDA_MAX_DEVICES] = {};
    unsigned int n_ops = 0;
    for (int peer = 0; peer < p->n_devices; ++peer) {
        if (peer == fixed_idx) { continue; }
        const int row = fixed_is_col ? peer : fixed_idx;
        const int col = fixed_is_col ? fixed_idx : peer;
        ops[n_ops].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        ops[n_ops].writeValue.address   = reinterpret_cast<CUdeviceptr>(ggml_cuda_ar_ce_at(p, base, row, col));
        ops[n_ops].writeValue.value     = value;
        ops[n_ops].writeValue.flags     = CU_STREAM_WRITE_VALUE_DEFAULT;
        ++n_ops;
    }
    CU_CHECK(cuStreamBatchMemOp(s, n_ops, ops, 0));
}
#endif

static void ggml_cuda_ar_ce_wait_send(const ggml_cuda_ar_pipeline * p, int rank, cudaStream_t stream) {
#if GGML_CUDA_AR_HAS_STREAM_MEM_OPS
    if (p->ce_memop) {
        const size_t base = p->copy_peer ? GGML_CUDA_AR_CE_LAND : GGML_CUDA_AR_CE_READ;
        ggml_cuda_ar_ce_memop_wait_peers(p, base, rank, /*fixed_is_col=*/true, 0u, stream);
        return;
    }
#endif
    const size_t waited = p->copy_peer ? GGML_CUDA_AR_CE_DT_ADD : GGML_CUDA_AR_CE_READ;
    const uint32_t * against = ggml_cuda_ar_ce_at(p, p->copy_peer ? GGML_CUDA_AR_CE_DT_WROTE : GGML_CUDA_AR_CE_SENT, 0, rank);
    if (p->n_devices == 2) {
        ggml_cuda_ar_ce_wait_geq<<<1, 32, 0, stream>>>(ggml_cuda_ar_ce_at(p, waited, 1 - rank, rank), against);
    } else {
        ggml_cuda_ar_ce_wait_peers<false><<<1, 32, 0, stream>>>(
            ggml_cuda_ar_ce_at(p, waited, 0, rank), against, rank, p->n_devices);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_ar_ce_publish_send(const ggml_cuda_ar_pipeline * p, int rank, cudaStream_t stream) {
#if GGML_CUDA_AR_HAS_STREAM_MEM_OPS
    if (p->ce_memop) {
        const size_t base = p->copy_peer ? GGML_CUDA_AR_CE_LAND : GGML_CUDA_AR_CE_READ;
        ggml_cuda_ar_ce_memop_write_peers(p, base, rank, /*fixed_is_col=*/true, 1u, stream);
        return;
    }
#endif
    if (!p->copy_peer) {
        ggml_cuda_ar_ce_bump<<<1, 32, 0, stream>>>(
            ggml_cuda_ar_ce_at(p, GGML_CUDA_AR_CE_SENT, 0, rank));
    } else {
        ggml_cuda_ar_ce_publish_d2d<<<1, 32, 0, stream>>>(
            ggml_cuda_ar_ce_at(p, GGML_CUDA_AR_CE_LAND, 0, 0),
            ggml_cuda_ar_ce_at(p, GGML_CUDA_AR_CE_DT_WROTE, 0, rank), rank, p->n_devices);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_ar_ce_wait_recv_peer(const ggml_cuda_ar_pipeline * p, int rank, int peer, cudaStream_t stream) {
#if GGML_CUDA_AR_HAS_STREAM_MEM_OPS
    if (p->ce_memop) {
        const size_t base = p->copy_peer ? GGML_CUDA_AR_CE_LAND : GGML_CUDA_AR_CE_READ;
        CU_CHECK(cuStreamWaitValue32(
            reinterpret_cast<CUstream>(stream),
            reinterpret_cast<CUdeviceptr>(ggml_cuda_ar_ce_at(p, base, rank, peer)),
            1u, CU_STREAM_WAIT_VALUE_EQ));
        return;
    }
#endif
    const uint32_t * sent = p->copy_peer ? ggml_cuda_ar_ce_at(p, GGML_CUDA_AR_CE_LAND, rank, peer)
                                         : ggml_cuda_ar_ce_at(p, GGML_CUDA_AR_CE_SENT, 0, peer);
    const size_t read_base = p->copy_peer ? GGML_CUDA_AR_CE_DT_ADD : GGML_CUDA_AR_CE_READ;
    ggml_cuda_ar_ce_wait_new<<<1, 32, 0, stream>>>(
        (const volatile uint32_t *) sent,
        (volatile uint32_t *) ggml_cuda_ar_ce_at(p, read_base, rank, peer));
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_ar_ce_wait_recv_all_d2d(const ggml_cuda_ar_pipeline * p, int rank, cudaStream_t stream) {
#if GGML_CUDA_AR_HAS_STREAM_MEM_OPS
    if (p->ce_memop) {
        ggml_cuda_ar_ce_memop_wait_peers(p, GGML_CUDA_AR_CE_LAND, rank, /*fixed_is_col=*/false, 1u, stream);
        return;
    }
#endif
    if (p->n_devices == 2) {
        ggml_cuda_ar_ce_wait_new<<<1, 32, 0, stream>>>(
            ggml_cuda_ar_ce_at(p, GGML_CUDA_AR_CE_LAND, rank, 1 - rank),
            ggml_cuda_ar_ce_at(p, GGML_CUDA_AR_CE_DT_ADD, rank, 1 - rank));
    } else {
        ggml_cuda_ar_ce_wait_peers<true><<<1, 32, 0, stream>>>(
            ggml_cuda_ar_ce_at(p, GGML_CUDA_AR_CE_LAND, rank, 0),
            ggml_cuda_ar_ce_at(p, GGML_CUDA_AR_CE_DT_ADD, rank, 0), rank, p->n_devices);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_ar_ce_release_recv_peer(const ggml_cuda_ar_pipeline * p, int rank, int peer, cudaStream_t stream) {
#if GGML_CUDA_AR_HAS_STREAM_MEM_OPS
    if (p->ce_memop) {
        const size_t base = p->copy_peer ? GGML_CUDA_AR_CE_LAND : GGML_CUDA_AR_CE_READ;
        CU_CHECK(cuStreamWriteValue32(
            reinterpret_cast<CUstream>(stream),
            reinterpret_cast<CUdeviceptr>(ggml_cuda_ar_ce_at(p, base, rank, peer)),
            0u, CU_STREAM_WRITE_VALUE_DEFAULT));
        return;
    }
#endif
    const size_t base = p->copy_peer ? GGML_CUDA_AR_CE_DT_ADD : GGML_CUDA_AR_CE_READ;
    ggml_cuda_ar_ce_bump<<<1, 32, 0, stream>>>(
        ggml_cuda_ar_ce_at(p, base, rank, peer));
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_ar_ce_release_recv_all(const ggml_cuda_ar_pipeline * p, int rank, cudaStream_t stream) {
#if GGML_CUDA_AR_HAS_STREAM_MEM_OPS
    if (p->ce_memop) {
        const size_t base = p->copy_peer ? GGML_CUDA_AR_CE_LAND : GGML_CUDA_AR_CE_READ;
        ggml_cuda_ar_ce_memop_write_peers(p, base, rank, /*fixed_is_col=*/false, 0u, stream);
        return;
    }
#endif
    const size_t base = p->copy_peer ? GGML_CUDA_AR_CE_DT_ADD : GGML_CUDA_AR_CE_READ;
    ggml_cuda_ar_ce_read_all<<<1, 32, 0, stream>>>(
        ggml_cuda_ar_ce_at(p, base, 0, 0), rank, p->n_devices);
    CUDA_CHECK(cudaGetLastError());
}

// This call's index in device i's active capture (-1 if uncaptured); resets on a new capture id.
static int ggml_cuda_ar_ce_session_index(ggml_cuda_ar_pipeline * p, int i, cudaStream_t stream) {
#if CUDART_VERSION >= 11030
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    unsigned long long      id     = 0;
    if (cudaStreamGetCaptureInfo(stream, &status, &id) != cudaSuccess || status == cudaStreamCaptureStatusNone) {
        return -1;
    }
    if (p->ce_sess_id[i] != id) {
        p->ce_sess_id[i]   = id;
        p->ce_sess_calls[i] = 0;
    }
    return p->ce_sess_calls[i]++;
#else
    GGML_UNUSED(p);
    GGML_UNUSED(i);
    return -1;
#endif
}

static const char * ggml_cuda_ar_ce_status_name(cudaStreamCaptureStatus s) {
    return s == cudaStreamCaptureStatusActive ? "active" :
           s == cudaStreamCaptureStatusInvalidated ? "invalidated" : "none";
}

// Drain AR streams, zero rendezvous tokens, and refresh pooled events after a refused capture.
static void ggml_cuda_ar_ce_reset_after_refusal(ggml_cuda_ar_pipeline * p, ggml_backend_t * backends) {
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        const cudaStream_t s = cuda_ctx->stream();
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        unsigned long long      cid = 0;
        cudaError_t err = cudaStreamGetCaptureInfo(s, &cs, &cid);
        cudaStreamCaptureStatus ts = cudaStreamCaptureStatusNone, rs = cudaStreamCaptureStatusNone;
        unsigned long long tid = 0, rid = 0;
        (void) cudaStreamGetCaptureInfo(p->streams[i], &ts, &tid);
        if (p->recv_streams[i] && p->recv_streams[i] != p->streams[i]) {
            (void) cudaStreamGetCaptureInfo(p->recv_streams[i], &rs, &rid);
        }
        GGML_LOG_DEBUG("%s: rank %d streams after capture: compute=%s/%llu (err %d), send=%s/%llu, recv=%s/%llu\n",
                       __func__, i, ggml_cuda_ar_ce_status_name(cs), cid, (int) err,
                       ggml_cuda_ar_ce_status_name(ts), tid, ggml_cuda_ar_ce_status_name(rs), rid);

        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaStreamSynchronize(p->streams[i]));
        if (p->recv_streams[i] && p->recv_streams[i] != p->streams[i]) {
            CUDA_CHECK(cudaStreamSynchronize(p->recv_streams[i]));
        }
        for (int k = 0; k + 1 < p->n_devices; ++k) {
            if (p->recv_peer_streams[i][k] && p->recv_peer_streams[i][k] != p->recv_streams[i] &&
                    p->recv_peer_streams[i][k] != p->streams[i]) {
                CUDA_CHECK(cudaStreamSynchronize(p->recv_peer_streams[i][k]));
            }
        }
    }
    if (p->ce_tokens.host != nullptr) {
        std::memset(p->ce_tokens.host, 0, GGML_CUDA_AR_CE_TOK_COUNT * GGML_CUDA_AR_CE_STRIDE * sizeof(uint32_t));
    }
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        const cudaStream_t s = cuda_ctx->stream();
        for (int slot = 0; slot < GGML_CUDA_AR_POOL_SIZE; ++slot) {
            ggml_cuda_ar_event_slot & ev = p->ev_pool[i][slot];
            CUDA_CHECK(cudaEventRecord(ev.app, s));
            CUDA_CHECK(cudaEventRecord(ev.h2d, s));
            CUDA_CHECK(cudaEventRecord(ev.ker, s));
            for (int c = 0; c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                if (ev.cpy[c]) { CUDA_CHECK(cudaEventRecord(ev.cpy[c], s)); }
            }
        }
        CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], s));
        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], s));
        for (int k = 0; k + 1 < p->n_devices; ++k) {
            if (p->recv_peer_done[i][k]) { CUDA_CHECK(cudaEventRecord(p->recv_peer_done[i][k], s)); }
        }
    }
}

// ---------------------------------------------------------------------------
// Init / free
// ---------------------------------------------------------------------------

// Stores a known pattern over all of the peer's inbox, which ggml_cuda_ar_p2p_init reads back.
static __global__ void ggml_cuda_ar_p2p_probe_kernel(uint2 * inbox, int n_packets, uint32_t flag) {
    for (int i = threadIdx.x; i < n_packets; i += blockDim.x) {
        ggml_cuda_ar_ll_store(inbox + i, (uint32_t) i, flag);
    }
}

static void ggml_cuda_ar_peer_free(ggml_cuda_ar_pipeline * p, int i, ggml_cuda_ar_peer_mem & mem) {
    if (mem.dev == nullptr) {
        return;
    }
    if (mem.vmm) {
#if defined(GGML_USE_VMM)
        // Both cards may still read or store it from a compute stream, which the pipeline's own drain does not cover.
        for (int k = 0; k < p->n_devices; ++k) {
            ggml_cuda_set_device(p->devices[k]);
            cudaDeviceSynchronize();
        }
        ggml_cuda_set_device(p->devices[i]);
        cuMemUnmap(reinterpret_cast<CUdeviceptr>(mem.dev), mem.size);
        cuMemAddressFree(reinterpret_cast<CUdeviceptr>(mem.dev), mem.size);
#endif // defined(GGML_USE_VMM)
    } else {
        ggml_cuda_set_device(p->devices[i]);
        cudaFree(mem.dev);
    }
    mem = {};
}

static void ggml_cuda_ar_p2p_free(ggml_cuda_ar_pipeline * p, int i) {
    ggml_cuda_ar_peer_free(p, i, p->p2p[i]);
}

// Allocates bytes on device i's card that both devices can store to. Two ranks on one GPU take cudaMalloc; two GPUs take
// a VMM mapping that grants both of them access, which leaves cudaDeviceEnablePeerAccess (every cudaMalloc of either
// card mapped to the other) alone. On failure mem may hold a partial mapping, which ggml_cuda_ar_peer_free releases.
static bool ggml_cuda_ar_peer_alloc(ggml_cuda_ar_pipeline * p, int i, size_t bytes, ggml_cuda_ar_peer_mem & mem) {
    const int phys = ggml_cuda_info().devices[p->devices[i]].physical_device;
    std::vector<int> physical;
    for (int rank = 0; rank < p->n_devices; ++rank) {
        const int id = ggml_cuda_info().devices[p->devices[rank]].physical_device;
        if (std::find(physical.begin(), physical.end(), id) == physical.end()) { physical.push_back(id); }
    }
    ggml_cuda_set_device(p->devices[i]);
    if (physical.size() == 1) {
        void * ptr = nullptr;
        if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
            return false;
        }
        mem.dev  = ptr;
        mem.size = bytes;
        return true;
    }
#if defined(GGML_USE_VMM)
    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = phys;
    size_t granularity = 0;
    if (cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
            granularity == 0) {
        return false;
    }
    const size_t size = granularity * ((bytes + granularity - 1) / granularity);
    CUmemGenericAllocationHandle handle;
    if (cuMemCreate(&handle, size, &prop, 0) != CUDA_SUCCESS) {
        return false;
    }
    CUdeviceptr ptr = 0;
    if (cuMemAddressReserve(&ptr, size, 0, 0, 0) != CUDA_SUCCESS) {
        cuMemRelease(handle);
        return false;
    }
    const bool mapped = cuMemMap(ptr, size, 0, handle, 0) == CUDA_SUCCESS;
    cuMemRelease(handle); // the mapping keeps the memory
    if (!mapped) {
        cuMemAddressFree(ptr, size);
        return false;
    }
    mem.dev  = reinterpret_cast<void *>(ptr);
    mem.size = size;
    mem.vmm  = true;
    std::vector<CUmemAccessDesc> access(physical.size());
    for (size_t k = 0; k < physical.size(); ++k) {
        access[k].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access[k].location.id   = physical[k];
        access[k].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    return cuMemSetAccess(ptr, size, access.data(), access.size()) == CUDA_SUCCESS;
#else
    return false;
#endif // defined(GGML_USE_VMM)
}

// Sets up both inboxes and checks the link before a reduction relies on it: each device stores a pattern into the
// peer's inbox, the host reads it back, and the inboxes are zeroed so no slot holds a call's token. False when the
// cards cannot map each other's memory or the pattern does not arrive; the host paths then reduce everything.
static bool ggml_cuda_ar_p2p_init(ggml_cuda_ar_pipeline * p, size_t probe_bytes = 0) {
    for (int i = 0; i < p->n_devices; ++i) {
        for (int peer = 0; peer < p->n_devices; ++peer) {
            const auto & a = ggml_cuda_info().devices[p->devices[i]];
            const auto & b = ggml_cuda_info().devices[p->devices[peer]];
            if (a.physical_device == b.physical_device) { continue; }
            int access = 0;
            if (!a.vmm || !b.vmm || cudaDeviceCanAccessPeer(&access, a.physical_device, b.physical_device) != cudaSuccess || !access) {
                GGML_LOG_INFO("%s: GPUs %d and %d cannot map each other's memory: no card to card reduction\n",
                              __func__, a.physical_device, b.physical_device);
                return false;
            }
        }
    }

    const size_t slot_packets = probe_bytes > 0 ? (probe_bytes + 3) / 4 : ggml_cuda_ar_p2p_slot_packets(p);
    const int    n_packets    = (int) (GGML_CUDA_AR_POOL_SIZE * slot_packets);
    const size_t bytes     = (size_t) n_packets * sizeof(uint2) * (p->n_devices - 1);
    for (int i = 0; i < p->n_devices; ++i) {
        if (!ggml_cuda_ar_peer_alloc(p, i, bytes, p->p2p[i])) {
            GGML_LOG_WARN("%s: P2P inbox of %zu bytes failed on device %d: no card to card reduction\n",
                          __func__, bytes, p->devices[i]);
            return false;
        }
    }

    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        for (int peer = 0; peer < p->n_devices; ++peer) {
            if (peer == i) { continue; }
            const int index = i < peer ? i : i - 1;
            ggml_cuda_ar_p2p_probe_kernel<<<1, GGML_CUDA_AR_LL_THREADS, 0, p->streams[i]>>>(
                p->p2p[peer].as<uint2>() + (size_t) index*n_packets, n_packets, 0xA5A50000u + i);
            if (cudaGetLastError() != cudaSuccess) {
                GGML_LOG_WARN("%s: P2P probe launch failed on device %d: no card to card reduction\n", __func__, p->devices[i]);
                return false;
            }
        }
    }
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (cudaStreamSynchronize(p->streams[i]) != cudaSuccess) {
            GGML_LOG_WARN("%s: P2P probe failed on device %d: no card to card reduction\n", __func__, p->devices[i]);
            return false;
        }
    }
    std::vector<uint2> seen((size_t) n_packets * (p->n_devices - 1));
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (cudaMemcpy(seen.data(), p->p2p[i].dev, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            GGML_LOG_WARN("%s: P2P probe readback failed on device %d: no card to card reduction\n", __func__, p->devices[i]);
            return false;
        }
        for (int peer = 0; peer < p->n_devices; ++peer) {
            if (peer == i) { continue; }
            const int index = peer < i ? peer : peer - 1;
            for (int k = 0; k < n_packets; ++k) {
                const auto & packet = seen[(size_t) index*n_packets + k];
                if (packet.x != (uint32_t) k || packet.y != 0xA5A50000u + peer) {
                    GGML_LOG_WARN("%s: device %d's stores did not reach device %d's memory (packet %d): "
                                  "no card to card reduction\n", __func__, p->devices[peer], p->devices[i], k);
                    return false;
                }
            }
        }
        if (cudaMemsetAsync(p->p2p[i].dev, 0, bytes, p->streams[i]) != cudaSuccess ||
                cudaStreamSynchronize(p->streams[i]) != cudaSuccess) {
            GGML_LOG_WARN("%s: P2P inbox reset failed on device %d: no card to card reduction\n", __func__, p->devices[i]);
            return false;
        }
    }
    return true;
}

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int * devices, size_t n_devices) {

    if (n_devices < 2 || n_devices > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_DEBUG("%s: internal AllReduce needs 2..%d devices (got %zu); "
                       "falling back\n", __func__, GGML_CUDA_MAX_DEVICES, n_devices);
        return nullptr;
    }

    // The chunked kernel uses __nanosleep (NVIDIA, sm70+) or
    // __builtin_amdgcn_s_sleep (AMD).
    for (size_t i = 0; i < n_devices; ++i) {
        const int cc = ggml_cuda_info().devices[devices[i]].cc;
        if (cc < GGML_CUDA_CC_VOLTA) {
            GGML_LOG_DEBUG("%s: internal AllReduce requires compute capability >= %d "
                           "(device %d has cc=%d); falling back\n",
                           __func__, GGML_CUDA_CC_VOLTA, devices[i], cc);
            return nullptr;
        }
    }

    // One host thread launches the kernel on device 0, then on device 1 (ggml_cuda_ar_allreduce). Under
    // CUDA_LAUNCH_BLOCKING the first launch waits for the kernel to end, which waits for device 1's, so it never returns.
    const char * launch_blocking = getenv("CUDA_LAUNCH_BLOCKING");
    if (launch_blocking != nullptr && atoi(launch_blocking) != 0) {
        GGML_LOG_WARN("%s: CUDA_LAUNCH_BLOCKING=%s would deadlock the internal AllReduce; "
                      "falling back to the meta backend's butterfly\n", __func__, launch_blocking);
        return nullptr;
    }

    auto * p = new ggml_cuda_ar_pipeline{};
    p->n_devices        = n_devices;
    const bool shared_gpu = ggml_cuda_devices_share_gpu(devices, n_devices);
    const char * ar_env = ggml_env_str("GGML_CUDA_ALLREDUCE");
    const bool auto_route = ar_env != nullptr && strcmp(ar_env, "auto") == 0;
    // Under GGML_CUDA_ALLREDUCE=auto, 3+ distinct PCIe GPUs without NVLink default to the host copy-engine route.
    const bool pcie_multi_host = auto_route && !shared_gpu && n_devices >= 3 && !ggml_cuda_devices_have_nvlink(devices, n_devices);
    p->copy_bytes       = GGML_CUDA_AR_COPY_MAX_BYTES;
    p->copy_threshold   = (size_t) ggml_env_int_or("GGML_CUDA_AR_COPY_THRESHOLD", pcie_multi_host ? 1 : 1048576);
    // 0 = use the per-call heuristic (default).  Non-zero env value forces a
    // fixed chunk size for diagnostics, with a floor at COPY_CHUNK_BYTES_MIN.
    p->copy_chunk_bytes = (size_t) ggml_env_int("GGML_CUDA_AR_COPY_CHUNK_BYTES");
    if (p->copy_chunk_bytes > 0 && p->copy_chunk_bytes < GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_COPY_CHUNK_BYTES=%zu below minimum %zu; clamping\n",
                      __func__, p->copy_chunk_bytes, GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);
        p->copy_chunk_bytes = GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN;
    }
    p->copy_tail_legacy    = ggml_env_switch("GGML_CUDA_AR_COPY_TAIL_LEGACY");
    p->slot_no_sync        = ggml_env_switch("GGML_CUDA_AR_SLOT_NO_SYNC");
    p->counter_sync_legacy = ggml_env_switch("GGML_CUDA_AR_COUNTER_SYNC_LEGACY");
    // Default 1: BF16 round-trip is always on for F32 inputs (any non-zero
    // ne).  Set GGML_CUDA_AR_BF16_THRESHOLD=0 to disable, or to a larger
    // byte threshold to opt out for small tensors.
    p->bf16_threshold   = (size_t) ggml_env_int("GGML_CUDA_AR_BF16_THRESHOLD");
    // Default 0.  1: an F32 share that the copy engines would carry in BF16 crosses in blocks of 32 signed bytes and
    // an F32 scale (ggml_cuda_ar_allreduce_copy_q8).  The sums differ from the BF16 wire's.
    p->wire_q8          = ggml_env_switch("GGML_CUDA_AR_WIRE_Q8");
    p->gather_q8        = ggml_env_switch("GGML_CUDA_AR_GATHER_Q8");
    // Wire bytes up to which the host LL path reduces (0 disables this path), capped at one chunk's size.
    p->ll_max_bytes     = std::min((uint64_t) ggml_env_int_or("GGML_CUDA_AR_LL_MAX_BYTES", pcie_multi_host ? 0 : 16384),
                                   (uint64_t) GGML_CUDA_AR_MAX_BYTES);
    // The same for the LL kernel card to card (ggml_cuda_ar_p2p_init), which takes over from the limit above where it is
    // larger.
    const bool p2p_max_bytes_is_set = ggml_env_is_set("GGML_CUDA_AR_P2P_MAX_BYTES");
    p->p2p_max_bytes    = std::min((uint64_t) ggml_env_int_or("GGML_CUDA_AR_P2P_MAX_BYTES", pcie_multi_host ? 0 : 131072),
                                   (uint64_t) GGML_CUDA_AR_MAX_BYTES);
    // Default 1: a reduce whose only reader is a scatter by rows sums each element only on the rank that reads it.
    p->host_owner_rows  = ggml_env_switch("GGML_CUDA_AR_HOST_OWNER_ROWS");
    p->host_owner_stream_ordered = ggml_env_switch("GGML_CUDA_AR_HOST_OWNER_STREAM_ORDERED");
    p->reduce_owners    = ggml_env_switch("GGML_CUDA_AR_REDUCE_OWNERS");
    // Each thread of the gather reads its share of the peers' quarters one vector after another, and every read of the
    // mapped memory is a round trip on the bus: more blocks make fewer in a row. Every block waits for the same block of
    // every peer, so ranks that share one card (the logical ranks of a test) hold it while they wait: on a card of 36 SMs
    // four ranks stopped in some runs at 12 blocks each and in most at 16, the card not starting the last rank's queued
    // kernels under the other three's waiting blocks. More than 8 are for ranks on cards of their own.
    p->gather_blocks    = (int) std::clamp<int64_t>(ggml_env_int("GGML_CUDA_AR_GATHER_BLOCKS"), 1, GGML_CUDA_AR_ARRIVAL_BLOCKS);
    for (size_t i = 0; i < n_devices; ++i) {
        p->devices[i] = devices[i];
    }

    // Per-device streams and event pools.
    const bool one_stream = ggml_env_switch("GGML_CUDA_AR_COPY_ONE_STREAM");
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);

        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        p->streams[i] = stream;

        if (one_stream) {
            p->recv_streams[i] = stream;
        } else if (cudaStreamCreateWithFlags(&p->recv_streams[i], cudaStreamNonBlocking) != cudaSuccess) {
            p->recv_streams[i] = nullptr;
            GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed for device %d's receives\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }

        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            bool ok =
                cudaEventCreateWithFlags(&p->ev_pool[i][s].app, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].h2d, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].ker, cudaEventDisableTiming) == cudaSuccess;
            for (int c = 0; ok && c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                ok = cudaEventCreateWithFlags(&p->ev_pool[i][s].cpy[c], cudaEventDisableTiming) == cudaSuccess;
            }
            if (!ok) {
                GGML_LOG_ERROR("%s: cudaEventCreate failed for device %d slot %d\n",
                               __func__, p->devices[i], s);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        if (cudaEventCreateWithFlags(&p->host_large_read_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for host_large_read_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaEventCreateWithFlags(&p->dev_tmp_kernel_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for dev_tmp_kernel_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Arrival ring: cache-line padded so each GPU's int is on its own line.
    const size_t arrival_bytes =
        (size_t)GGML_CUDA_AR_POOL_SIZE * n_devices *
        GGML_CUDA_AR_ARRIVAL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    if (p->arrival.alloc(arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: alloc for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
    ggml_cuda_set_device(p->devices[0]);
    if (cudaMemset(p->arrival.dev, 0, arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: cudaMemset for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }

    // Chunked-kernel counters, zero on both devices: the first call is token 1.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (cudaMalloc(reinterpret_cast<void **>(&p->counter[i]), 2*sizeof(int)) != cudaSuccess ||
                cudaMemset(p->counter[i], 0, 2*sizeof(int)) != cudaSuccess) {
            GGML_LOG_ERROR("%s: counters failed on device %d\n", __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Per-device pinned staging buffers -- POOL_SIZE-deep ring so the chunked-
    // kernel can write the next slot's data while the peer is still reading
    // the previous slot's. Indexed by (slot * buf_bytes) at the call site.
    p->buf_bytes = GGML_CUDA_AR_MAX_BYTES;
    const size_t host_buf_total = (size_t) GGML_CUDA_AR_POOL_SIZE * p->buf_bytes;
    for (size_t i = 0; i < n_devices; ++i) {
        if (p->host_buf[i].alloc(host_buf_total) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for staging failed (%zu bytes)\n",
                           __func__, host_buf_total);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // LL packets: zero, so no slot holds a call's token before the call writes it.
    const size_t ll_total = (size_t) GGML_CUDA_AR_POOL_SIZE * ggml_cuda_ar_ll_slot_packets(p) * sizeof(uint2);
    for (size_t i = 0; ll_total > 0 && i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (p->ll_buf[i].alloc(ll_total) != cudaSuccess || cudaMemset(p->ll_buf[i].dev, 0, ll_total) != cudaSuccess) {
            GGML_LOG_ERROR("%s: LL staging failed (%zu bytes) on device %d\n", __func__, ll_total, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    const bool want_copy_peer = ggml_env_switch_or("GGML_CUDA_AR_COPY_PEER", !pcie_multi_host);
    bool p2p_ok = false;
    if (p->p2p_max_bytes > 0) {
        p2p_ok = ggml_cuda_ar_p2p_init(p);
        if (!p2p_ok) {
            for (size_t i = 0; i < n_devices; ++i) {
                ggml_cuda_ar_p2p_free(p, i);
            }
            p->p2p_max_bytes = 0;
        }
    } else if (pcie_multi_host && want_copy_peer && !p2p_max_bytes_is_set) {
        // Explicit GGML_CUDA_AR_COPY_PEER=1 probes peer reachability when LL P2P defaulted to 0 via auto route.
        p2p_ok = ggml_cuda_ar_p2p_init(p, 4096);
        for (size_t i = 0; i < n_devices; ++i) {
            ggml_cuda_ar_p2p_free(p, i);
        }
    }

    // Copy-engine path: device scratch sized for the largest piece copy_impl
    // takes (GGML_CUDA_AR_COPY_MAX_BYTES), and pinned host staging unless the
    // shares go card to card.  dev_tmp is single-buffered; cross-AR safety is
    // enforced by an explicit cross-stream wait on the prior AR's
    // add_kernel-done event.
    //
    // Card to card where the probe above found that each card's stores reach
    // the other's memory, unless GGML_CUDA_AR_COPY_PEER=0: each device then
    // copies its share straight into its peer's dev_tmp, which is mapped for
    // both cards.  A mapping that fails leaves the host staging.
    p->copy_peer = p2p_ok && want_copy_peer;
    const size_t receive_bytes = p->copy_bytes * (n_devices - 1);
    for (size_t i = 0; p->copy_peer && i < n_devices; ++i) {
        if (!ggml_cuda_ar_peer_alloc(p, (int) i, receive_bytes, p->dev_tmp[i])) {
            GGML_LOG_WARN("%s: copy-engine receive buffer of %zu bytes failed on device %d: "
                          "copy-engine shares stage through host memory\n", __func__, receive_bytes, p->devices[i]);
            for (size_t k = 0; k < n_devices; ++k) {
                ggml_cuda_ar_peer_free(p, (int) k, p->dev_tmp[k]);
            }
            p->copy_peer = false;
        }
    }
    for (size_t i = 0; !p->copy_peer && i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (p->host_large[i].alloc(p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for large staging failed (%zu bytes)\n",
                           __func__, p->copy_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaMalloc(&p->dev_tmp[i].dev, receive_bytes) != cudaSuccess) {
            p->dev_tmp[i].dev = nullptr;
            GGML_LOG_ERROR("%s: cudaMalloc for copy scratch failed (%zu bytes) on device %d\n",
                           __func__, receive_bytes, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        p->dev_tmp[i].size = receive_bytes;
    }
    // Default 0.  1: a device takes its peers' shares in on one stream, in rank order.
    p->recv_rank_order = one_stream || n_devices == 2 || ggml_env_switch("GGML_CUDA_AR_RECV_RANK_ORDER_LEGACY");
    p->recv_streams_min_bytes = (size_t) ggml_env_int("GGML_CUDA_AR_RECV_STREAMS_MIN_BYTES");
    for (size_t i = 0; !p->copy_peer && !p->recv_rank_order && i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        for (size_t k = 0; k + 1 < n_devices; ++k) {
            // the first peer's share on the receive stream there is, the others on streams of their own
            if (k == 0) {
                p->recv_peer_streams[i][k] = p->recv_streams[i];
            } else if (cudaStreamCreateWithFlags(&p->recv_peer_streams[i][k], cudaStreamNonBlocking) != cudaSuccess) {
                p->recv_peer_streams[i][k] = nullptr;
                GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed for device %d's receives\n", __func__, p->devices[i]);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
            if (cudaEventCreateWithFlags(&p->recv_peer_done[i][k], cudaEventDisableTiming) != cudaSuccess) {
                p->recv_peer_done[i][k] = nullptr;
                GGML_LOG_ERROR("%s: cudaEventCreate for recv_peer_done failed for device %d\n", __func__, p->devices[i]);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }
    }

    // Device-side two-back pacing arrival counters for live copy-engine reductions.
    // Same physical GPU uses device memory (GPU-scope atomicAdd/acquire); multi-GPU uses mapped pinned memory.
    if (!p->counter_sync_legacy && !p->slot_no_sync) {
        bool same_gpu = true;
        const int phys0 = ggml_cuda_info().devices[p->devices[0]].physical_device;
        for (size_t i = 1; i < n_devices; ++i) {
            if (ggml_cuda_info().devices[p->devices[i]].physical_device != phys0) {
                same_gpu = false;
                break;
            }
        }
        p->pace_same_gpu = same_gpu;
        const size_t pace_bytes = (size_t) n_devices * GGML_CUDA_AR_CE_STRIDE * sizeof(uint32_t);
        if (same_gpu) {
            ggml_cuda_set_device(p->devices[0]);
            if (cudaMalloc(reinterpret_cast<void **>(&p->pace_dev), pace_bytes) != cudaSuccess ||
                    cudaMemset(p->pace_dev, 0, pace_bytes) != cudaSuccess) {
                GGML_LOG_ERROR("%s: alloc for device pacing counters failed (%zu bytes)\n", __func__, pace_bytes);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
            p->pace_ptr = p->pace_dev;
        } else {
            if (p->pace_tokens.alloc(pace_bytes) != cudaSuccess) {
                GGML_LOG_ERROR("%s: alloc for mapped pacing counters failed (%zu bytes)\n", __func__, pace_bytes);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
            std::memset(p->pace_tokens.host, 0, pace_bytes);
            p->pace_ptr = reinterpret_cast<uint32_t *>(p->pace_tokens.dev);
        }
    }

    // Captured copy-engine rendezvous tokens: one mapped pinned block, zeroed
    // so the first share on every pair reads as unpublished and unread.
    //
    // GGML_CUDA_AR_COPY_ENGINE_CAPTURE=1 admits this pipeline's copy-engine route into whole-step captures
    // (ggml_cuda_ar_capturable_copy_engine); opt-in, since default-on would flip served steps from live
    // host-driven segments to one replayed graph a card unasked. GGML_CUDA_AR_COPY_ENGINE_CAPTURE_LEGACY=1
    // reverts even that to today's refusal. Read here once per pipeline like the other switches tests flip
    // between configs; both unset means the route stays on the live path.
#ifdef USE_CUDA_GRAPH
    p->ce_cap = !ggml_env_switch("GGML_CUDA_AR_COPY_ENGINE_CAPTURE_LEGACY") &&
                ggml_env_switch("GGML_CUDA_AR_COPY_ENGINE_CAPTURE");
#else
    p->ce_cap = false;
#endif
    // Ranks on one GPU share its work queues: in captured steps one rank's publish can queue behind the other ranks'
    // branches that wait on it, so these ranks keep their reductions on their compute streams.
    if (p->ce_cap && shared_gpu) {
        GGML_LOG_INFO("%s: ranks share a GPU: copy-engine capture off, reductions stay off the copy engines\n", __func__);
        p->ce_cap         = false;
        p->copy_threshold = 0;
    }
    if (p->ce_cap) {
        const size_t tok_bytes = GGML_CUDA_AR_CE_TOK_COUNT * GGML_CUDA_AR_CE_STRIDE * sizeof(uint32_t);
        if (p->ce_tokens.alloc(tok_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for capture rendezvous failed (%zu bytes)\n", __func__, tok_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        p->ce_tok = reinterpret_cast<uint32_t *>(p->ce_tokens.dev);
        std::memset(p->ce_tokens.host, 0, tok_bytes);
        // conversion scratch of one piece a device, so a captured node never touches the allocator
        for (size_t i = 0; i < n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (cudaMalloc(&p->ce_wire[i].dev, p->copy_bytes) != cudaSuccess) {
                p->ce_wire[i].dev = nullptr;
                GGML_LOG_ERROR("%s: alloc for captured wire staging failed (%zu bytes) on device %d\n",
                               __func__, p->copy_bytes, p->devices[i]);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
            p->ce_wire[i].size = p->copy_bytes;
        }
#if GGML_CUDA_AR_HAS_STREAM_MEM_OPS
        if (!ggml_env_switch("GGML_CUDA_AR_CE_MEMOP_LEGACY")) {
            bool memop_ok = true;
            for (size_t i = 0; i < n_devices && memop_ok; ++i) {
                ggml_cuda_set_device(p->devices[i]);
                CUstream s = reinterpret_cast<CUstream>(p->streams[i]);
                CUdeviceptr probe_addr = reinterpret_cast<CUdeviceptr>(p->ce_tok);
                if (cuStreamWriteValue32(s, probe_addr, 0u, CU_STREAM_WRITE_VALUE_DEFAULT) != CUDA_SUCCESS ||
                        cuStreamWaitValue32(s, probe_addr, 0u, CU_STREAM_WAIT_VALUE_EQ) != CUDA_SUCCESS ||
                        cudaStreamSynchronize(p->streams[i]) != cudaSuccess) {
                    memop_ok = false;
                }
            }
            p->ce_memop = memop_ok;
            if (memop_ok) {
                GGML_LOG_INFO("%s: copy-engine capture rendezvous uses CUDA stream memory operations\n", __func__);
            } else {
                GGML_LOG_WARN("%s: stream memory operations unavailable on mapped rendezvous flags; using CE sync kernels\n", __func__);
            }
        }
#endif
    }

    const size_t gather_bytes = GGML_CUDA_AR_POOL_SIZE * GGML_CUDA_AR_PEER_MAX_BYTES * (n_devices - 1);
    p->gather_peer = p->copy_peer;
    for (size_t i = 0; p->gather_peer && i < n_devices; ++i) {
        if (!ggml_cuda_ar_peer_alloc(p, (int) i, gather_bytes, p->gather_buf[i])) {
            for (size_t k = 0; k < n_devices; ++k) { ggml_cuda_ar_peer_free(p, (int) k, p->gather_buf[k]); }
            p->gather_peer = false;
            GGML_LOG_WARN("%s: gather inbox allocation failed; large gathers stage through host memory\n", __func__);
        }
    }
    p->host_slices = !ggml_env_switch("GGML_CUDA_AR_GATHER_HOST_SLICES_LEGACY") &&
                     ggml_env_switch_or("GGML_CUDA_AR_GATHER_HOST_SLICES", !pcie_multi_host) && !p->gather_peer;
    p->owner_slices = ggml_env_switch("GGML_CUDA_AR_GATHER_OWNER_SLICES") && p->gather_peer;
    bool recv_streams_ok = true;
    for (size_t i = 0; i < n_devices; ++i) {
        recv_streams_ok = recv_streams_ok && p->recv_streams[i] != nullptr;
    }
    p->gather_copy = !ggml_env_switch("GGML_CUDA_AR_GATHER_COPY_LEGACY") &&
                     !p->copy_peer && !p->gather_peer && p->copy_threshold > 0 && recv_streams_ok;

    GGML_LOG_INFO("%s: initialized AllReduce pipeline: %zu GPUs, "
                  "%zu KB chunked kernel staging + %zu KB LL staging (up to %zu KB on the wire) + %zu MB copy-engine %s per GPU, "
                  "LL card to card up to %zu bytes on the wire, copy-engine receives %s, %zu MB receive scratch per GPU, large gather %s\n",
                  __func__, n_devices, p->buf_bytes >> 10, ll_total >> 10, p->ll_max_bytes >> 10, p->copy_bytes >> 20,
                  p->copy_peer ? "receive buffer" : "staging", p->p2p_max_bytes,
                  p->copy_peer ? "card to card" : one_stream ? "after the sends" : "beside the sends", receive_bytes >> 20,
                  p->gather_peer ? "card to card" : "through host memory");
    if (!p->copy_peer && n_devices > 2) {
        if (p->recv_rank_order) {
            GGML_LOG_INFO("%s: copy-engine receives in rank order on one stream\n", __func__);
        } else {
            GGML_LOG_INFO("%s: copy-engine receives on a stream a peer, each as its sender stages it, from %zu bytes on the wire; "
                          "in rank order on one stream under that\n", __func__, p->recv_streams_min_bytes);
        }
    }
    if (p->gather_copy) {
        GGML_LOG_INFO("%s: copy-engine host gather enabled\n", __func__);
    }
    if (p->host_slices) {
        GGML_LOG_INFO("%s: host-staged owner-slice gather enabled\n", __func__);
    }
    if (p->owner_slices) {
        GGML_LOG_INFO("%s: owner-slice-peer gather enabled\n", __func__);
    }
    if (p->wire_q8) {
        GGML_LOG_INFO("%s: F32 shares on the copy engines cross on the Q8 wire, %zu bytes to %d elements\n", __func__,
                      sizeof(ggml_cuda_ar_q8_block), GGML_CUDA_AR_Q8_BLOCK_SIZE);
    }

    return p;
}

void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * p) {
    if (!p) {
        return;
    }
    GGML_LOG_DEBUG("%s: %llu reductions to owners, %llu to every rank\n", __func__,
                   (unsigned long long) p->n_reduced_owned, (unsigned long long) p->n_reduced_all);
    GGML_LOG_DEBUG("%s: on the chunked kernel %llu card to card, %llu through host memory\n", __func__,
                   (unsigned long long) p->n_chunked_peer, (unsigned long long) p->n_chunked_host);
    GGML_LOG_DEBUG("%s: %llu split reductions, to owners and gathered from them\n", __func__, (unsigned long long) p->n_split);
    GGML_LOG_DEBUG("%s: %llu reductions to every rank on the Q8 wire\n", __func__, (unsigned long long) p->n_wire_q8);

    if (p->host_slices) {
        GGML_LOG_DEBUG("%s: %llu host-sliced gathers scheduled\n", __func__, (unsigned long long) p->n_host_slice_gathers);
    }
    if (p->gather_copy) {
        GGML_LOG_DEBUG("%s: %llu copy-engine gathers scheduled\n", __func__, (unsigned long long) p->n_copy_gathers);
    }

    // Drain all in-flight kernels and copies before tearing down resources.
    for (int i = 0; i < p->n_devices; ++i) {
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamSynchronize(p->streams[i]));
        }
        if (p->recv_streams[i] && p->recv_streams[i] != p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            cudaStreamSynchronize(p->recv_streams[i]);
        }
        for (int k = 1; k < GGML_CUDA_MAX_DEVICES - 1; ++k) {
            if (p->recv_peer_streams[i][k]) {
                ggml_cuda_set_device(p->devices[i]);
                cudaStreamSynchronize(p->recv_peer_streams[i][k]);
            }
        }
    }

    for (int i = 0; i < p->n_devices; ++i) {
        p->host_buf[i].free();
        p->ll_buf[i].free();
        ggml_cuda_ar_p2p_free(p, i);
        ggml_cuda_ar_peer_free(p, i, p->gather_buf[i]);
        p->host_large[i].free();
        ggml_cuda_ar_peer_free(p, i, p->dev_tmp[i]);
        if (p->counter[i]) {
            ggml_cuda_set_device(p->devices[i]);
            cudaFree(p->counter[i]);
        }
        ggml_cuda_set_device(p->devices[i]);
        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            if (p->ev_pool[i][s].app) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].app)); }
            for (int c = 0; c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                if (p->ev_pool[i][s].cpy[c]) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].cpy[c])); }
            }
            if (p->ev_pool[i][s].h2d) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].h2d)); }
            if (p->ev_pool[i][s].ker) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].ker)); }
        }
        if (p->host_large_read_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->host_large_read_done[i]));
        }
        if (p->dev_tmp_kernel_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->dev_tmp_kernel_done[i]));
        }
        for (int k = 0; k < GGML_CUDA_MAX_DEVICES - 1; ++k) {
            ggml_cuda_set_device(p->devices[i]);
            if (p->recv_peer_done[i][k]) { cudaEventDestroy(p->recv_peer_done[i][k]); }
            // [i][0] is recv_streams[i], destroyed below
            if (k > 0 && p->recv_peer_streams[i][k]) { cudaStreamDestroy(p->recv_peer_streams[i][k]); }
        }
        if (p->recv_streams[i] && p->recv_streams[i] != p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            cudaStreamDestroy(p->recv_streams[i]);
        }
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamDestroy(p->streams[i]));
        }
    }
    for (size_t i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        ggml_cuda_ar_peer_free(p, (int) i, p->ce_wire[i]);
    }
    if (p->pace_dev) {
        ggml_cuda_set_device(p->devices[0]);
        cudaFree(p->pace_dev);
        p->pace_dev = nullptr;
    }
    p->pace_tokens.free();
    p->pace_ptr = nullptr;
    p->ce_tokens.free();
    p->arrival.free();
    ggml_cuda_prefill_sp_q8_1_staging_free(p);
    delete p;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

// The copy-engine path's last step on device i, once the compute stream waits
// for the peer's share in dev_tmp[i]: dst_buf += that share, on the compute
// stream.  Records dev_tmp-released, which the next call waits for before
// dev_tmp[i] is overwritten, and AR-done as ev.ker, which the host waits on
// two calls later unless GGML_CUDA_AR_SLOT_NO_SYNC (ggml_cuda_ar_acquire_slot).  On the
// Q8 wire the share the device sent, own, is summed as its peers received it, so dst_buf is written, not added to: each
// peer's blocks lie a whole copy_bytes apart in dev_tmp[i], in rank order.
template <typename T_src, typename T_dst, bool owned_rows = false>
static void ggml_cuda_ar_copy_add(
        ggml_cuda_ar_pipeline * p, int i, int slot, cudaStream_t stream, const T_src * own, T_dst * dst_buf, int64_t ne,
        bool signal_pace = true) {
    if constexpr (std::is_same_v<T_src, ggml_cuda_ar_q8_block>) {
        ggml_cuda_ar_reduce_q8(dst_buf, own, p->dev_tmp[i].as<const char>(), p->copy_bytes, ne, i, p->n_devices, stream);
    } else {
        GGML_UNUSED(own);
        const int block_size = 256;
        const int count = (int) (owned_rows ? ne / 4 : ne);
        int n_blocks = (count + block_size - 1) / block_size;
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        if (p->n_devices == 2) {
            ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, stream>>>(
                dst_buf, p->dev_tmp[i].as<const T_src>(), (int) ne);
        } else {
            ggml_cuda_ar_add_kernel_n<T_dst, T_src, owned_rows><<<n_blocks, block_size, 0, stream>>>(
                dst_buf, p->dev_tmp[i].as<const T_src>(), p->copy_bytes / sizeof(T_src), count, i, p->n_devices);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], stream));
    CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
    if (signal_pace && !p->counter_sync_legacy && !p->slot_no_sync && p->pace_ptr != nullptr) {
        ggml_cuda_ar_pace_signal(p, i, stream);
    }
}

// The copy-engine reduction card to card (p->copy_peer): each device copies its
// share once, over the link, straight into its peer's dev_tmp, which the
// pipeline mapped for both cards, and adds the share its peer copied into its
// own.  A share crosses the link once and never touches host memory, where the
// host staging takes it across twice.  The same add_kernel adds the same bytes
// as the host-staged path, so each device's result is bit for bit the same.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_peer(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    uint32_t pace_target = 0;
    const int slot = ggml_cuda_ar_acquire_slot(p, false, false, &pace_target);

    ggml_backend_cuda_context * cuda_ctx[2] = {};

    // Stage 1, on each device's AR stream: once its compute has produced the
    // share, and its peer's add_kernel of the previous call is done reading
    // dev_tmp[peer], the share goes into dev_tmp[peer].
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);
        if (pace_target > 0) {
            ggml_cuda_ar_pace_wait(p, pace_target, p->streams[i]);
        }
        if (p->ce_tok) {
            // guard peer dev_tmp with counters so replay->live steps do not wait on stale events
            ggml_cuda_ar_ce_wait_send(p, i, p->streams[i]);
        } else if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[peer]));
        }
        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
        }
        CUDA_CHECK(cudaMemcpyAsync(p->dev_tmp[peer].dev, src_buf[i], nbytes, cudaMemcpyDeviceToDevice, p->streams[i]));
        // publish before recording cpy[0] so compute joins after the counter update
        if (p->ce_tok) {
            ggml_cuda_ar_ce_publish_send(p, i, p->streams[i]);
        }
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[0], p->streams[i]));
    }

    // Stage 2, on each device's compute stream: once the peer's share has
    // arrived, and this device's own copy has read its share (the add writes
    // it in place, and the compute stream reuses a BF16 copy's pool memory once
    // it goes on), add.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        cudaStream_t stream = cuda_ctx[i]->stream();
        CUDA_CHECK(cudaStreamWaitEvent(stream, p->ev_pool[peer][slot].cpy[0]));
        CUDA_CHECK(cudaStreamWaitEvent(stream, p->ev_pool[i][slot].cpy[0]));
        ggml_cuda_ar_copy_add<T_src, T_dst>(p, i, slot, stream, src_buf[i], dst_buf[i], ne);
        // the captured route's rendezvous: this device's adds are done with what its peers wrote it
        if (p->ce_tok) {
            ggml_cuda_ar_ce_release_recv_all(p, i, stream);
        }
    }
    p->dev_tmp_kernel_done_valid = true;

    return true;
}

// Asymmetric copy_impl: data sent over PCIe in T_src precision (one element of
// nbytes per ne element); accumulated locally into a T_dst buffer.  When
// T_src == T_dst this is the original homogeneous reduction.  When they differ
// (e.g. BF16 wire / F32 accumulator) the add kernel rounds dst through T_src
// for bit-equivalence between GPUs and we skip the otherwise-needed
// post-conversion entirely.
template <typename T_src, typename T_dst, bool owned_rows = false>
static bool ggml_cuda_ar_allreduce_copy_n(
        ggml_cuda_ar_pipeline * p, ggml_backend_t * backends,
        T_src * const src_buf[GGML_CUDA_MAX_DEVICES], T_dst * const dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool compute[GGML_CUDA_MAX_DEVICES], int64_t ne, size_t nbytes) {
    const bool stream_ordered = owned_rows && p->host_owner_stream_ordered;
    // All waits for this event generation are enqueued before the next call records it again.
    // The previous receives release host_large; the previous add releases dev_tmp below.
    uint32_t pace_target = 0;
    const int slot = ggml_cuda_ar_acquire_slot(p, stream_ordered, false, &pace_target);
    // owned rows go in one piece: each rank takes its quarter of every row, which a byte range of the rows does not hold
    const size_t chunk_bytes = owned_rows ? nbytes : ggml_cuda_ar_chunk_bytes(p, nbytes);
    const size_t chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(chunks > 0 && chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);
    ggml_backend_cuda_context * contexts[GGML_CUDA_MAX_DEVICES] = {};
    // this reduction's receives through host memory: one stream in rank order, or a stream a peer
    const bool rank_order = p->recv_rank_order || nbytes < p->recv_streams_min_bytes;

    auto receive = [&](int rank, int peer, int index, size_t offset, size_t bytes, cudaStream_t stream) {
        char * dst = p->dev_tmp[rank].as<char>() + index*p->copy_bytes + offset;
        const uint8_t * src = p->host_large[peer].host + offset;
        if constexpr (owned_rows) {
            GGML_ASSERT(chunks == 1 && ne % 4608 == 0);
            constexpr size_t width = 1152 * sizeof(T_src);
            CUDA_CHECK(cudaMemcpy2DAsync(dst, width, src + rank * width, 4 * width, width, ne / 4608, cudaMemcpyHostToDevice, stream));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
        }
    };

    // Queue every sender's previous-call waits before recording any of this call's completion events.
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        contexts[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(contexts[i]->device == p->devices[i]);
        ggml_cuda_ar_wait_for_compute(p, contexts[i], i, slot);
        if (pace_target > 0) {
            ggml_cuda_ar_pace_wait(p, pace_target, p->streams[i]);
        }
        if (p->ce_tok) {
            // guard peer reuse with counters so replay->live steps do not wait on stale events
            ggml_cuda_ar_ce_wait_send(p, i, p->streams[i]);
        } else {
            for (int peer = 0; peer < p->n_devices; ++peer) {
                if (peer == i) { continue; }
                if (p->copy_peer && p->dev_tmp_kernel_done_valid) {
                    CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[peer]));
                } else if (!p->copy_peer && p->host_large_read_done_valid) {
                    CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->host_large_read_done[peer]));
                } else if (!p->copy_peer && p->recv_peer_done_valid) {
                    // the peer's last read of this device's staging, on the stream it takes this device's share in on
                    CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->recv_peer_done[peer][i < peer ? i : i - 1]));
                }
            }
        }
        if (!compute[i]) { CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i])); }
        for (size_t c = 0; c < chunks; ++c) {
            const size_t offset = c*chunk_bytes;
            const size_t bytes = std::min(chunk_bytes, nbytes - offset);
            const char * src = reinterpret_cast<const char *>(src_buf[i]) + offset;
            if (p->copy_peer) {
                for (int peer = 0; peer < p->n_devices; ++peer) {
                    if (peer == i) { continue; }
                    const int index = i < peer ? i : i - 1;
                    CUDA_CHECK(cudaMemcpyAsync(p->dev_tmp[peer].as<char>() + index*p->copy_bytes + offset,
                                               src, bytes, cudaMemcpyDeviceToDevice, p->streams[i]));
                }
            } else {
                CUDA_CHECK(cudaMemcpyAsync(p->host_large[i].host + offset, src, bytes,
                                           cudaMemcpyDeviceToHost, p->streams[i]));
            }
            if (c + 1 < chunks || !p->ce_tok) {
                CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c], p->streams[i]));
            }
        }
        // publish before recording the final copy event so compute joins after the counter update
        if (p->ce_tok) {
            ggml_cuda_ar_ce_publish_send(p, i, p->streams[i]);
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[chunks - 1], p->streams[i]));
        }
    }
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        const cudaStream_t stream = contexts[i]->stream();
        if (p->copy_peer) {
            for (int peer = 0; peer < p->n_devices; ++peer) {
                // Includes this rank's sends: its in-place source must remain unchanged until every copy has read it.
                CUDA_CHECK(cudaStreamWaitEvent(stream, p->ev_pool[peer][slot].cpy[chunks - 1]));
            }
        } else if (rank_order) {
            const cudaStream_t recv = p->recv_streams[i];
            if (p->ce_tok) {
                // ev.app sits after any prior replayed or live copy_add on this device's compute stream
                CUDA_CHECK(cudaStreamWaitEvent(recv, p->ev_pool[i][slot].app));
            } else if (p->dev_tmp_kernel_done_valid) {
                CUDA_CHECK(cudaStreamWaitEvent(recv, p->dev_tmp_kernel_done[i]));
            }
            for (size_t c = 0; c < chunks; ++c) {
                const size_t offset = c*chunk_bytes;
                const size_t bytes = std::min(chunk_bytes, nbytes - offset);
                for (int peer = 0; peer < p->n_devices; ++peer) {
                    if (peer == i) { continue; }
                    const int index = peer < i ? peer : peer - 1;
                    CUDA_CHECK(cudaStreamWaitEvent(recv, p->ev_pool[peer][slot].cpy[c]));
                    receive(i, peer, index, offset, bytes, recv);
                }
            }
            // update rendezvous counters before recording completion events so compute and later captures see them
            if (p->ce_tok) {
                ggml_cuda_ar_ce_release_recv_all(p, i, recv);
            }
            CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], recv));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, recv));
            CUDA_CHECK(cudaStreamWaitEvent(stream, p->ev_pool[i][slot].h2d));
            CUDA_CHECK(cudaStreamWaitEvent(stream, p->ev_pool[i][slot].cpy[chunks - 1]));
        } else {
            // A stream a peer: each share waits for its own sender's chunks and for nothing of the other peers'. The
            // shares land where the rank order puts them, so the add reads the same bytes in the same order.
            for (int peer = 0; peer < p->n_devices; ++peer) {
                if (peer == i) { continue; }
                const int index = peer < i ? peer : peer - 1;
                const cudaStream_t recv = p->recv_peer_streams[i][index];
                if (p->ce_tok) {
                    // ev.app sits after any prior replayed or live copy_add on this device's compute stream
                    CUDA_CHECK(cudaStreamWaitEvent(recv, p->ev_pool[i][slot].app));
                } else if (p->dev_tmp_kernel_done_valid) {
                    CUDA_CHECK(cudaStreamWaitEvent(recv, p->dev_tmp_kernel_done[i]));
                }
                for (size_t c = 0; c < chunks; ++c) {
                    const size_t offset = c*chunk_bytes;
                    const size_t bytes = std::min(chunk_bytes, nbytes - offset);
                    CUDA_CHECK(cudaStreamWaitEvent(recv, p->ev_pool[peer][slot].cpy[c]));
                    receive(i, peer, index, offset, bytes, recv);
                }
                // update READ before recording recv_peer_done so compute joins after the counter bump
                if (p->ce_tok) {
                    ggml_cuda_ar_ce_release_recv_peer(p, i, peer, recv);
                }
                CUDA_CHECK(cudaEventRecord(p->recv_peer_done[i][index], recv));
                CUDA_CHECK(cudaStreamWaitEvent(stream, p->recv_peer_done[i][index]));
            }
            CUDA_CHECK(cudaStreamWaitEvent(stream, p->ev_pool[i][slot].cpy[chunks - 1]));
        }
        ggml_cuda_ar_copy_add<T_src, T_dst, owned_rows>(p, i, slot, stream, src_buf[i], dst_buf[i], ne);
        // the captured route's rendezvous: this device's adds are done with what its peers wrote it
        if (p->ce_tok && p->copy_peer) {
            ggml_cuda_ar_ce_release_recv_all(p, i, stream);
        }
    }
    p->host_large_read_done_valid = !p->copy_peer && rank_order;
    p->recv_peer_done_valid = !p->copy_peer && !rank_order;
    p->dev_tmp_kernel_done_valid = true;
    return true;
}

template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    if (p->n_devices != 2) {
        return ggml_cuda_ar_allreduce_copy_n<T_src, T_dst>(p, backends, src_buf, dst_buf, compute, ne, nbytes);
    }
    if (p->copy_peer) {
        return ggml_cuda_ar_allreduce_copy_peer<T_src, T_dst>(p, backends, src_buf, dst_buf, compute, ne, nbytes);
    }

    const size_t chunk_bytes = ggml_cuda_ar_chunk_bytes(p, nbytes);
    GGML_ASSERT(chunk_bytes > 0);

    uint32_t pace_target = 0;
    const int slot = ggml_cuda_ar_acquire_slot(p, false, false, &pace_target);
    const size_t copy_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(copy_chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    ggml_backend_cuda_context * cuda_ctx[2] = {};

    // Stage 1: both GPUs copy their local contribution to pinned host memory.
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);
        if (pace_target > 0) {
            ggml_cuda_ar_pace_wait(p, pace_target, p->streams[i]);
        }

        // Wait for peer's H2D from our host_large[i] to finish before overwriting it.
        if (p->ce_tok) {
            ggml_cuda_ar_ce_wait_send(p, i, p->streams[i]);
        } else if (p->host_large_read_done_valid) {
            const int peer = 1 - i;
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->host_large_read_done[peer]));
        }

        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaMemcpyAsync(
                p->host_large[i].host + offset, reinterpret_cast<char *>(src_buf[i]) + offset, this_bytes,
                cudaMemcpyDeviceToHost, p->streams[i]));
            if (c + 1 < copy_chunks || !p->ce_tok) {
                CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c], p->streams[i]));
            }
        }
        // publish SENT before recording the final copy event so compute joins after the counter bump
        if (p->ce_tok) {
            ggml_cuda_ar_ce_publish_send(p, i, p->streams[i]);
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[copy_chunks - 1], p->streams[i]));
        }
    }

    // Stage 2: each GPU waits for each peer D2H chunk, pulls that chunk back to
    // local device scratch (dev_tmp), then performs one device-local add over
    // the assembled peer tensor.  The H2Ds run on the receive stream, beside
    // this device's own D2Hs on the AR stream, so each chunk of the peer's share
    // comes in as soon as the peer has sent it, while this device is still
    // sending its own: the two directions of the link carry both at once.  The
    // add_kernel runs on the caller's compute stream, so the copy streams stay
    // pure-copy.  dev_tmp is single-buffered: the receive stream waits
    // cross-stream on the prior AR's add_kernel-done event before overwriting
    // it.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        cudaStream_t recv = p->recv_streams[i];

        // Wait for the previous AR's add_kernel to finish reading dev_tmp before H2D overwrites it.
        if (p->ce_tok) {
            // ev.app sits after any prior replayed or live copy_add on this device's compute stream
            CUDA_CHECK(cudaStreamWaitEvent(recv, p->ev_pool[i][slot].app));
        } else if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(recv, p->dev_tmp_kernel_done[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaStreamWaitEvent(recv, p->ev_pool[peer][slot].cpy[c]));
            CUDA_CHECK(cudaMemcpyAsync(
                p->dev_tmp[i].as<char>() + offset, p->host_large[peer].host + offset, this_bytes,
                cudaMemcpyHostToDevice, recv));
        }

        // update READ before recording host_large_read_done so senders and later captures see it
        if (p->ce_tok) {
            ggml_cuda_ar_ce_release_recv_peer(p, i, peer, recv);
        }
        CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], recv));

        // Hand off from the copy streams to the compute stream: it waits for
        // all H2Ds, and for this device's own last D2H, then runs the
        // add_kernel.  The receives no longer follow the sends on one stream,
        // and a late device takes in its peer's share before it has sent its
        // own: the add_kernel writes the share in place (src_buf == dst_buf),
        // and the compute stream reuses a BF16 copy's pool memory once it goes
        // on, so neither may happen before the last D2H has read it.
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, recv));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].cpy[copy_chunks - 1]));

        ggml_cuda_ar_copy_add<T_src, T_dst>(p, i, slot, cuda_ctx[i]->stream(), src_buf[i], dst_buf[i], ne);
    }
    p->host_large_read_done_valid = true;
    p->dev_tmp_kernel_done_valid = true;

    return true;
}

// Outer-level chunker: copy_impl handles up to copy_bytes per call (limited by
// the host_large / dev_tmp allocation size).  When the full AR exceeds that,
// slice the tensor into copy_bytes-sized pieces and call copy_impl repeatedly.
// Each slice goes through its own stage 1 -> stage 2 cycle and acquires its own
// slot, so cross-AR fences and pool wraparound work the same way as for any
// other sequence of small ARs.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_outer(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne) {
    const int64_t outer_max_elems = (int64_t) (p->copy_bytes / sizeof(T_src));
    GGML_ASSERT(outer_max_elems > 0);

    bool ok = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {
        const int64_t outer_ne     = std::min(outer_max_elems, ne - outer_start);
        const size_t  outer_nbytes = (size_t) outer_ne * sizeof(T_src);

        T_src * src[GGML_CUDA_MAX_DEVICES] = {};
        T_dst * dst[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src[i] = src_buf[i] + outer_start;
            dst[i] = dst_buf[i] + outer_start;
        }
        ok = ggml_cuda_ar_allreduce_copy_impl<T_src, T_dst>(
            p, backends, src, dst, compute, outer_ne, outer_nbytes);
    }
    return ok;
}

// ---------------------------------------------------------------------------
// The captured copy-engine route: the same sends, receives and add kernels as
// the live functions above, issued while the caller's evaluation is being
// captured whole (doc 17 B), with every cross-card event handshake replaced by
// a probe of the mapped rendezvous counters -- which both routes bump at their
// matching points, so one sequence per pair serves live steps and replayed
// graphs alike. Intra-device edges stay CUDA events (graph dependency nodes):
// fork from compute, hand-off back to compute, and intra-step reuse edges.
// Nothing here waits on the host.
// ---------------------------------------------------------------------------

template <typename T_src, typename T_dst, bool owned_rows = false>
static bool ggml_cuda_ar_allreduce_copy_captured(
        ggml_cuda_ar_pipeline * p, ggml_backend_t * backends,
        T_src * const src_buf[GGML_CUDA_MAX_DEVICES], T_dst * const dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool compute[GGML_CUDA_MAX_DEVICES], int64_t ne, size_t nbytes) {
    const bool stream_ordered = owned_rows && p->host_owner_stream_ordered;
    // meta may still refuse this whole-step capture when it ends; if it does, its
    // pooled events need fresh records before the live route relies on them again
    p->ce_refusal_possible   = true;
    // no host wait may run inside a capture (ggml_cuda_ar_acquire_slot)
    const int slot = ggml_cuda_ar_acquire_slot(p, stream_ordered, /*graph_captured=*/true);
    // owned rows go in one piece: each rank takes its quarter of every row, which a byte range of the rows does not hold
    const size_t chunk_bytes = owned_rows ? nbytes : ggml_cuda_ar_chunk_bytes(p, nbytes);
    const size_t chunks      = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(chunks > 0 && chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    auto receive = [&](int rank, int peer, int index, size_t offset, size_t bytes, cudaStream_t stream) {
        char * dst = p->dev_tmp[rank].as<char>() + index*p->copy_bytes + offset;
        const uint8_t * src = p->host_large[peer].host + offset;
        if constexpr (owned_rows) {
            GGML_ASSERT(chunks == 1 && ne % 4608 == 0);
            constexpr size_t width = 1152 * sizeof(T_src);
            CUDA_CHECK(cudaMemcpy2DAsync(dst, width, src + rank * width, 4 * width, width, ne / 4608, cudaMemcpyHostToDevice, stream));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
        }
    };

    // Stage 1: each device forks its send copy stream off compute, guards its
    // staging (or scratch) reuse with a rendezvous probe where the live route
    // waits on an event another card recorded, then sends the same chunks.
    int session_call[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx->device == p->devices[i]);
        ggml_cuda_ar_wait_for_compute(p, cuda_ctx, i, slot);
        const cudaStream_t send = p->streams[i];
        session_call[i] = ggml_cuda_ar_ce_session_index(p, i, cuda_ctx->stream());
        ggml_cuda_ar_ce_wait_send(p, i, send);
        if (!compute[i]) { CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, send)); }
        for (size_t c = 0; c < chunks; ++c) {
            const size_t offset = c*chunk_bytes;
            const size_t bytes = std::min(chunk_bytes, nbytes - offset);
            const char * src = reinterpret_cast<const char *>(src_buf[i]) + offset;
            if (p->copy_peer) {
                for (int peer = 0; peer < p->n_devices; ++peer) {
                    if (peer == i) { continue; }
                    const int index = i < peer ? i : i - 1;
                    CUDA_CHECK(cudaMemcpyAsync(p->dev_tmp[peer].as<char>() + index*p->copy_bytes + offset,
                                               src, bytes, cudaMemcpyDeviceToDevice, send));
                }
            } else {
                CUDA_CHECK(cudaMemcpyAsync(p->host_large[i].host + offset, src, bytes,
                                           cudaMemcpyDeviceToHost, send));
            }
        }
        // the publication the other cards probe for
        ggml_cuda_ar_ce_publish_send(p, i, send);
        // join after the publish node so the send stream leaves no unjoined work at capture end
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[chunks - 1], send));
    }

    // Stage 2: receives on the same streams in the same order as the live route,
    // each share gated by a probe that fires once its sender published it and
    // this device has not consumed it yet.
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(session_call[i] >= 0); // stage 1 took this device's session index already
        const cudaStream_t stream = cuda_ctx->stream();
        if (!p->copy_peer && !p->recv_rank_order && nbytes >= p->recv_streams_min_bytes) {
            // a stream a peer, gated behind this device's own send so a shared hardware queue cannot deadlock send
            for (int peer = 0; peer < p->n_devices; ++peer) {
                if (peer == i) { continue; }
                const int index = peer < i ? peer : peer - 1;
                const cudaStream_t recv = p->recv_peer_streams[i][index];
                CUDA_CHECK(cudaStreamWaitEvent(recv, p->ev_pool[i][slot].cpy[chunks - 1]));
                // from this session's second call the prior add's record is one of ours; before that
                // the record predates the capture and the send anchor above already orders us behind it
                if (session_call[i] > 0 && p->dev_tmp_kernel_done_valid) {
                    CUDA_CHECK(cudaStreamWaitEvent(recv, p->dev_tmp_kernel_done[i]));
                }
                ggml_cuda_ar_ce_wait_recv_peer(p, i, peer, recv);
                for (size_t c = 0; c < chunks; ++c) {
                    const size_t offset = c*chunk_bytes;
                    const size_t bytes = std::min(chunk_bytes, nbytes - offset);
                    receive(i, peer, index, offset, bytes, recv);
                }
                // this share is fully in: the sender may overwrite its staging next round
                ggml_cuda_ar_ce_release_recv_peer(p, i, peer, recv);
                CUDA_CHECK(cudaEventRecord(p->recv_peer_done[i][index], recv));
                CUDA_CHECK(cudaStreamWaitEvent(stream, p->recv_peer_done[i][index]));
            }
        } else if (!p->copy_peer) {
            // one stream in rank order (the two-rank shape included), gated behind this device's own send
            const cudaStream_t recv = p->recv_streams[i];
            CUDA_CHECK(cudaStreamWaitEvent(recv, p->ev_pool[i][slot].cpy[chunks - 1]));
            // from this session's second call the prior add's record is one of ours; before that
            // the record predates the capture and the send anchor above already orders us behind it
            if (session_call[i] > 0 && p->dev_tmp_kernel_done_valid) {
                CUDA_CHECK(cudaStreamWaitEvent(recv, p->dev_tmp_kernel_done[i]));
            }
            for (int peer = 0; peer < p->n_devices; ++peer) {
                if (peer == i) { continue; }
                const int index = peer < i ? peer : peer - 1;
                ggml_cuda_ar_ce_wait_recv_peer(p, i, peer, recv);
                for (size_t c = 0; c < chunks; ++c) {
                    const size_t offset = c*chunk_bytes;
                    const size_t bytes = std::min(chunk_bytes, nbytes - offset);
                    receive(i, peer, index, offset, bytes, recv);
                }
            }
            // this device took every share in: its senders may overwrite their staging
            ggml_cuda_ar_ce_release_recv_all(p, i, recv);
            CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], recv));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, recv));
            CUDA_CHECK(cudaStreamWaitEvent(stream, p->ev_pool[i][slot].h2d));
        } else {
            // card to card: wait for this device's own sends first so send always publishes before compute spins
            CUDA_CHECK(cudaStreamWaitEvent(stream, p->ev_pool[i][slot].cpy[chunks - 1]));
            ggml_cuda_ar_ce_wait_recv_all_d2d(p, i, stream);
        }
        ggml_cuda_ar_copy_add<T_src, T_dst, owned_rows>(p, i, slot, stream, src_buf[i], dst_buf[i], ne, /*signal_pace=*/false);
        if (p->copy_peer) {
            // my adds released the scratch my peers write me at: they may overwrite it next round
            ggml_cuda_ar_ce_release_recv_all(p, i, stream);
        }
    }
    p->dev_tmp_kernel_done_valid = true;
    return true;
}

template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_captured_outer(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne) {
    const int64_t outer_max_elems = (int64_t) (p->copy_bytes / sizeof(T_src));
    GGML_ASSERT(outer_max_elems > 0);

    for (int64_t outer_start = 0; outer_start < ne; outer_start += outer_max_elems) {
        const int64_t outer_ne     = std::min(outer_max_elems, ne - outer_start);
        const size_t  outer_nbytes = (size_t) outer_ne * sizeof(T_src);

        T_src * src[GGML_CUDA_MAX_DEVICES] = {};
        T_dst * dst[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src[i] = src_buf[i] + outer_start;
            dst[i] = dst_buf[i] + outer_start;
        }
        ggml_cuda_ar_allreduce_copy_captured<T_src, T_dst>(
            p, backends, src, dst, compute, outer_ne, outer_nbytes);
    }
    return true;
}

// The Q8 wire's slices go through the captured impl one after another, as the
// live wrapper's do.
static bool ggml_cuda_ar_allreduce_copy_captured_q8(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_cuda_ar_q8_block * const wire[GGML_CUDA_MAX_DEVICES],
        float * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne) {
    const int64_t slice_blocks = (int64_t) (p->copy_bytes / sizeof(ggml_cuda_ar_q8_block));
    GGML_ASSERT(slice_blocks > 0);
    const int64_t slice_elems = slice_blocks * GGML_CUDA_AR_Q8_BLOCK_SIZE;

    bool compute[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < p->n_devices; ++i) {
        compute[i] = true; // an inactive shard's wire is zero blocks already
    }

    for (int64_t start = 0; start < ne; start += slice_elems) {
        const int64_t slice_ne     = std::min(slice_elems, ne - start);
        const size_t  slice_nbytes = ggml_cuda_ar_q8_nbytes(slice_ne);

        ggml_cuda_ar_q8_block * src[GGML_CUDA_MAX_DEVICES] = {};
        float                 * dst[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src[i] = wire[i] + start / GGML_CUDA_AR_Q8_BLOCK_SIZE;
            dst[i] = dst_buf[i] + start;
        }
        ggml_cuda_ar_allreduce_copy_captured<ggml_cuda_ar_q8_block, float>(
            p, backends, src, dst, compute, slice_ne, slice_nbytes);
    }
    return true;
}

// The same for the Q8 wire, whose unit is a block of GGML_CUDA_AR_Q8_BLOCK_SIZE elements: a slice is as many whole
// blocks as copy_bytes holds, so the wire's last, partly filled block is the last slice's.  wire[i] is the share device
// i quantized (ggml_cuda_ar_quantize_q8), dst_buf[i] the F32 tensor the sum is written to.
static bool ggml_cuda_ar_allreduce_copy_q8(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_cuda_ar_q8_block * const wire[GGML_CUDA_MAX_DEVICES],
        float * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne) {
    const int64_t slice_blocks = (int64_t) (p->copy_bytes / sizeof(ggml_cuda_ar_q8_block));
    GGML_ASSERT(slice_blocks > 0);
    const int64_t slice_elems = slice_blocks * GGML_CUDA_AR_Q8_BLOCK_SIZE;

    bool compute[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < p->n_devices; ++i) {
        compute[i] = true; // an inactive shard's wire is zero blocks already
    }

    bool ok = true;
    for (int64_t start = 0; start < ne && ok; start += slice_elems) {
        const int64_t slice_ne     = std::min(slice_elems, ne - start);
        const size_t  slice_nbytes = ggml_cuda_ar_q8_nbytes(slice_ne);

        ggml_cuda_ar_q8_block * src[GGML_CUDA_MAX_DEVICES] = {};
        float                 * dst[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src[i] = wire[i] + start / GGML_CUDA_AR_Q8_BLOCK_SIZE;
            dst[i] = dst_buf[i] + start;
        }
        ok = ggml_cuda_ar_allreduce_copy_impl<ggml_cuda_ar_q8_block, float>(
            p, backends, src, dst, compute, slice_ne, slice_nbytes);
    }
    return ok;
}

// The part of each rank's elements in the chunk [chunk_start, chunk_start + chunk_elems), counted from the chunk's start.
static ggml_cuda_ar_owner_layout ggml_cuda_ar_chunk_owner(
        const ggml_cuda_ar_owner_layout & owner, int64_t chunk_start, int64_t chunk_elems, int n_ranks) {
    ggml_cuda_ar_owner_layout chunk_owner;
    chunk_owner.valid = true;
    for (int rank = 0; rank < n_ranks; ++rank) {
        const int64_t begin = std::max(owner.begin[rank], chunk_start);
        const int64_t end = std::min(owner.begin[rank] + owner.len[rank], chunk_start + chunk_elems);
        chunk_owner.begin[rank] = end > begin ? begin - chunk_start : 0;
        chunk_owner.len[rank] = end > begin ? end - begin : 0;
    }
    return chunk_owner;
}

// Rank i's chunked staging in the gather inboxes: sends.ptr[peer] is the parity ring rank i pushes into on that peer, and
// receives.ptr[peer] the one that peer pushes into on rank i, each of GGML_CUDA_AR_POOL_SIZE slots of max_chunk_elems.
template <typename T_wire>
static void ggml_cuda_ar_peer_inboxes(ggml_cuda_ar_pipeline * p, int i, size_t max_chunk_elems,
                                      ggml_cuda_ar_rank_ptrs<T_wire> & sends, ggml_cuda_ar_rank_ptrs<T_wire> & receives) {
    for (int peer = 0; peer < p->n_devices; ++peer) {
        if (peer == i) { continue; }
        const int send_index = i < peer ? i : i - 1;
        const int recv_index = peer < i ? peer : peer - 1;
        sends.ptr[peer] = p->gather_buf[peer].as<T_wire>() + send_index*GGML_CUDA_AR_POOL_SIZE*max_chunk_elems;
        receives.ptr[peer] = p->gather_buf[i].as<T_wire>() + recv_index*GGML_CUDA_AR_POOL_SIZE*max_chunk_elems;
    }
}

// Queues the reduction of ne elements of T_dst at data[i] on each device's compute stream, one LL launch when it is
// small (ggml_cuda_ar_ll_kernel), else one chunked launch a chunk (ggml_cuda_ar_kernel); zero_first[i]: data[i] is
// zeroed first. Where the cards map each other's memory (p->gather_peer), the chunked launches push each share into
// its peers' gather inboxes, card to card, instead of staging it through host memory.  Since the reduction is a barrier here, same-stream ordering subsumes any cross-stream event handshake
// that the copy-engine path needs, and skips the cross-stream scheduling overhead that was hurting the small-tensor
// (tg) latency on the AR-stream variant.  The kernels take their tokens and slots from the device, so the host
// neither waits nor records anything here: it can queue a whole graph's reductions ahead of the devices, and a CUDA
// graph that captured them replays them.
template <typename T_dst, typename T_wire>
static void ggml_cuda_ar_launch_kernels(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        void * const          * data,
        const bool            * zero_first,
        int64_t                 ne,
        const ggml_cuda_ar_owner_layout * owner = nullptr) {
    // nbytes on the wire is the same on both devices, so both take the same kernel and buffers
    const size_t wire_bytes      = (size_t) ne * sizeof(T_wire);
    const bool   use_p2p         = wire_bytes <= p->p2p_max_bytes;
    const bool   use_ll          = use_p2p || wire_bytes <= p->ll_max_bytes;
    const bool   gather_peer     = p->gather_peer && !use_ll;
    const size_t max_chunk_elems = (gather_peer ? GGML_CUDA_AR_PEER_MAX_BYTES : p->buf_bytes) / sizeof(T_wire);
    const bool host_sliced = owner && owner->host_period && !use_ll && !gather_peer && p->n_devices > 2 && max_chunk_elems%4 == 0;
    if (host_sliced) {
        ++p->n_host_slice_gathers;
    }
    if constexpr (!std::is_same_v<T_dst, uint32_t>) {
        if (!use_ll) { (gather_peer ? p->n_chunked_peer : p->n_chunked_host)++; }
    }

    for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += (int64_t) max_chunk_elems) {
        const size_t remaining_elems = (size_t) (ne - chunk_start);
        const size_t chunk_elems     = remaining_elems < max_chunk_elems ? remaining_elems : max_chunk_elems;
        const ggml_cuda_ar_owner_layout chunk_owner = gather_peer && owner != nullptr && owner->valid ?
            ggml_cuda_ar_chunk_owner(*owner, chunk_start, (int64_t) chunk_elems, p->n_devices) : ggml_cuda_ar_owner_layout{};

        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            cudaStream_t stream = cuda_ctx->stream();

            T_dst * chunk = static_cast<T_dst *>(data[i]) + chunk_start;
            if (zero_first[i]) {
                CUDA_CHECK(cudaMemsetAsync(chunk, 0, chunk_elems * sizeof(T_dst), stream));
            }

            if (gather_peer) {
                ggml_cuda_ar_rank_ptrs<T_wire> sends, receives;
                ggml_cuda_ar_peer_inboxes<T_wire>(p, i, max_chunk_elems, sends, receives);
                if constexpr (std::is_same_v<T_dst, uint32_t> && std::is_same_v<T_wire, uint32_t>) {
                    if (p->owner_slices && chunk_owner.valid) {
                        ggml_cuda_ar_owner_gather_kernel_n<<<p->gather_blocks, 256, 0, stream>>>(
                            chunk, sends, receives, max_chunk_elems, chunk_owner,
                            reinterpret_cast<int *>(p->arrival.dev), i, p->n_devices, p->counter[i]);
                        CUDA_CHECK(cudaGetLastError());
                        continue;
                    }
                }
                ggml_cuda_ar_kernel_n<T_dst, T_wire, true><<<GGML_CUDA_AR_KERNEL_BLOCKS, 256, 0, stream>>>(
                    chunk, sends, receives, max_chunk_elems, (int) chunk_elems, reinterpret_cast<int *>(p->arrival.dev),
                    i, p->n_devices, p->counter[i]);
                CUDA_CHECK(cudaGetLastError());
                continue;
            }
            if (p->n_devices != 2) {
                if (use_ll) {
                    ggml_cuda_ar_rank_ptrs<uint2> sends;
                    ggml_cuda_ar_rank_ptrs<const uint2> receives;
                    const size_t packets = use_p2p ? ggml_cuda_ar_p2p_slot_packets(p) : ggml_cuda_ar_ll_slot_packets(p);
                    if (!use_p2p) { sends.ptr[i] = reinterpret_cast<uint2 *>(p->ll_buf[i].dev); }
                    for (int rank = 0; rank < p->n_devices; ++rank) {
                        if (rank == i) { continue; }
                        if (use_p2p) {
                            const int send_index = i < rank ? i : i - 1;
                            const int recv_index = rank < i ? rank : rank - 1;
                            sends.ptr[rank] = p->p2p[rank].as<uint2>() + send_index*GGML_CUDA_AR_POOL_SIZE*packets;
                            receives.ptr[rank] = p->p2p[i].as<const uint2>() + recv_index*GGML_CUDA_AR_POOL_SIZE*packets;
                        } else {
                            receives.ptr[rank] = reinterpret_cast<const uint2 *>(p->ll_buf[rank].dev);
                        }
                    }
                    ggml_cuda_ar_ll_kernel_n<T_dst, T_wire><<<1, GGML_CUDA_AR_LL_THREADS, 0, stream>>>(
                        chunk, sends, receives, (int) packets, (int) chunk_elems, i, p->n_devices, p->counter[i]);
                } else {
                    ggml_cuda_ar_rank_ptrs<T_wire> staging;
                    for (int rank = 0; rank < p->n_devices; ++rank) {
                        staging.ptr[rank] = reinterpret_cast<T_wire *>(p->host_buf[rank].dev);
                    }
                    if constexpr (std::is_same_v<T_dst, uint32_t> && std::is_same_v<T_wire, uint32_t>) {
                        if (host_sliced) {
                            ggml_cuda_ar_owner_gather_kernel_n<true><<<p->gather_blocks, 256, 0, stream>>>(
                                chunk, staging, staging, max_chunk_elems, *owner, reinterpret_cast<int *>(p->arrival.dev),
                                i, p->n_devices, p->counter[i], chunk_start%owner->host_period, chunk_elems);
                            CUDA_CHECK(cudaGetLastError());
                            continue;
                        }
                    }
                    ggml_cuda_ar_kernel_n<T_dst, T_wire><<<GGML_CUDA_AR_KERNEL_BLOCKS, 256, 0, stream>>>(
                        chunk, staging, staging, max_chunk_elems, (int) chunk_elems, reinterpret_cast<int *>(p->arrival.dev),
                        i, p->n_devices, p->counter[i]);
                }
                CUDA_CHECK(cudaGetLastError());
                continue;
            }
            const int peer = 1 - i;
            if (use_p2p) {
                // into the peer's inbox, from this device's own
                ggml_cuda_ar_ll_kernel<T_dst, T_wire><<<dim3(1), dim3(GGML_CUDA_AR_LL_THREADS), 0, stream>>>(
                    chunk,
                    chunk,
                    p->p2p[peer].as<uint2>(),
                    p->p2p[i].as<uint2>(),
                    static_cast<int>(ggml_cuda_ar_p2p_slot_packets(p)),
                    static_cast<int>(chunk_elems),
                    p->counter[i]);
            } else if (use_ll) {
                ggml_cuda_ar_ll_kernel<T_dst, T_wire><<<dim3(1), dim3(GGML_CUDA_AR_LL_THREADS), 0, stream>>>(
                    chunk,
                    chunk,
                    reinterpret_cast<uint2 *>(p->ll_buf[i].dev),
                    reinterpret_cast<const uint2 *>(p->ll_buf[peer].dev),
                    static_cast<int>(ggml_cuda_ar_ll_slot_packets(p)),
                    static_cast<int>(chunk_elems),
                    p->counter[i]);
            } else {
                ggml_cuda_ar_kernel<T_dst, T_wire><<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>(
                    chunk,
                    chunk,
                    reinterpret_cast<T_wire *>(p->host_buf[i].dev),
                    reinterpret_cast<const T_wire *>(p->host_buf[peer].dev),
                    p->buf_bytes / sizeof(T_wire),
                    static_cast<int>(chunk_elems),
                    reinterpret_cast<int *>(p->arrival.dev),
                    i,
                    p->counter[i]);
            }
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

// Fuse only inside a joined meta capture. A standalone subgraph executable
// must never remember that a consumer was skipped by a preceding evaluation.
// The LL packet format, polling, parity slots and final counter stay identical.
static bool ggml_cuda_ar_try_hc_post(ggml_cuda_ar_pipeline * p, ggml_backend_t * backends,
                                    ggml_tensor ** tensors, const ggml_cgraph * const * next, bool bf16, bool copy_engine) {
    static const bool enabled = ggml_env_switch("GGML_CUDA_AR_HC_POST");
    if (p->n_devices != 2 || !enabled || !next || copy_engine || tensors[0]->type != GGML_TYPE_F32 || tensors[0]->ne[1] > 8 ||
        tensors[0]->ne[2] != 1 || tensors[0]->ne[3] != 1) { return false; }
    const int64_t count = ggml_nelements(tensors[0]);
    const size_t wire_bytes = (size_t) count * (bf16 ? sizeof(nv_bfloat16) : sizeof(float));
    const bool p2p = wire_bytes <= p->p2p_max_bytes;
    if (wire_bytes > p->buf_bytes || (!p2p && wire_bytes > p->ll_max_bytes)) { return false; }
    ggml_cuda_ar_hc_post args[2];
    ggml_tensor * consumer[2] = {};
    for (int rank = 0; rank < 2; ++rank) {
        auto * ctx = static_cast<ggml_backend_cuda_context *>(backends[rank]->context);
        const auto * graph = next[rank];
        if (!ctx->outer_capture || !graph || ctx->curr_stream_no != 0 ||
            ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_BLACKWELL ||
            !(tensors[rank]->flags & GGML_TENSOR_FLAG_COMPUTE) || !ggml_is_contiguous(tensors[rank])) { return false; }
        for (int i = 0; i < graph->n_nodes; ++i) {
            auto * n = graph->nodes[i];
            if (n->op == GGML_OP_NONE || n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE ||
                n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE) { continue; }
            consumer[rank] = n;
            break;
        }
        auto * node = consumer[rank];
        if (!node || !(node->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            node->op != GGML_OP_DSV4_HC_POST || node->src[0] != tensors[rank] ||
            node->ne[0] != tensors[rank]->ne[0] || node->ne[1] != 4 ||
            node->ne[2] != tensors[rank]->ne[1] || node->ne[3] != 1) { return false; }
        const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
            const uintptr_t ap = (uintptr_t) a->data, bp = (uintptr_t) b->data;
            return ap < bp + ggml_nbytes(b) && bp < ap + ggml_nbytes(a);
        };
        for (auto * t : {node, node->src[1], node->src[2], node->src[3]}) {
            if (!t || t->type != GGML_TYPE_F32 || !t->data || t->nb[0] != sizeof(float) ||
                t->ne[3] != 1 || ggml_nbytes(t) > INT_MAX) { return false; }
            for (int d = 1; d < 4; ++d) { if (t->nb[d] % sizeof(float)) { return false; } }
        }
        for (int s = 0; s < 4; ++s) {
            if (overlaps(node, node->src[s])) { return false; }
        }
        const auto * r = node->src[1];
        const auto * post = node->src[2];
        const auto * comb = node->src[3];
        args[rank] = {(const float *) r->data, (const float *) post->data, (const float *) comb->data,
                      (float *) node->data, (int) node->ne[0],
                      (int) (r->nb[1]/4), (int) (r->nb[2]/4), (int) (post->nb[1]/4),
                      (int) (comb->nb[1]/4), (int) (comb->nb[2]/4), (int) (node->nb[1]/4), (int) (node->nb[2]/4)};
    }
    for (int rank = 0; rank < 2; ++rank) {
        auto * ctx = static_cast<ggml_backend_cuda_context *>(backends[rank]->context);
        ggml_cuda_set_device(ctx->device);
        auto * mine = p2p ? p->p2p[1-rank].as<uint2>() : reinterpret_cast<uint2 *>(p->ll_buf[rank].dev);
        const auto * other = p2p ? p->p2p[rank].as<const uint2>() : reinterpret_cast<const uint2 *>(p->ll_buf[1-rank].dev);
        const int slots = (int) (p2p ? ggml_cuda_ar_p2p_slot_packets(p) : ggml_cuda_ar_ll_slot_packets(p));
        auto * data = (float *) tensors[rank]->data;
        if (bf16) {
            ggml_cuda_ar_ll_kernel<float, nv_bfloat16, true><<<1, GGML_CUDA_AR_LL_THREADS, 0, ctx->stream()>>>(
                data, data, mine, other, slots, (int) count, p->counter[rank], args[rank]);
        } else {
            ggml_cuda_ar_ll_kernel<float, float, true><<<1, GGML_CUDA_AR_LL_THREADS, 0, ctx->stream()>>>(
                data, data, mine, other, slots, (int) count, p->counter[rank], args[rank]);
        }
        CUDA_CHECK(cudaGetLastError());
        ctx->ar_hc_completed = consumer[rank];
        ctx->ar_hc_graph = next[rank];
    }
    GGML_LOG_DEBUG("%s: captured LL collective + HC_POST, %lld values, %s wire, %s inbox\n", __func__,
                   (long long) count, bf16 ? "bf16" : "f32", p2p ? "peer" : "host");
    return true;
}

template <typename T_dst, typename T_wire>
static void ggml_cuda_ar_launch_owner_reduce(
        ggml_cuda_ar_pipeline * p, ggml_backend_t * backends, void * const * data, const bool * zero_first, int64_t ne,
        const ggml_cuda_ar_owner_layout & owner);

bool ggml_cuda_ar_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors,
        const ggml_cgraph * const * next, bool owned_rows) {
    GGML_ASSERT(p != nullptr);

    // a captured call ran and the streams stand uncaptured now: if meta refused
    // that step, hand the pooled events fresh records before anything syncs one
    if (p->ce_tok && p->ce_refusal_possible && !ggml_cuda_ar_capturing(backends[0])) {
        ggml_cuda_ar_ce_reset_after_refusal(p, backends);
        p->ce_refusal_possible = false;
    }

    const int n = p->n_devices;
    GGML_ASSERT(n >= 2 && n <= GGML_CUDA_MAX_DEVICES);

    const ggml_type input_type = tensors[0]->type;
    GGML_ASSERT(input_type == GGML_TYPE_F32 || input_type == GGML_TYPE_F16 || input_type == GGML_TYPE_BF16);

    const int64_t ne = ggml_nelements(tensors[0]);
    GGML_ASSERT(ne > 0);

    // BF16 round-trip (chunked or copy-engine): the pre-conversion zeroes
    // inactive shards so the inner paths see them as already-prepared compute
    // tensors.
    const ggml_cuda_ar_route route = ggml_cuda_ar_route_of(p, tensors[0]);
    const bool      use_bf16        = route.use_bf16;
    const ggml_type kernel_type     = route.kernel_type;
    const size_t    type_size       = ggml_type_size(kernel_type);
    GGML_ASSERT(p->buf_bytes >= type_size);
    const size_t    nbytes          = route.nbytes;
    const bool      use_copy_engine = route.use_copy_engine;

    // The captured copy-engine route takes over while this evaluation is being
    // captured whole, once GGML_CUDA_AR_COPY_ENGINE_CAPTURE opted the route in
    // and its rendezvous tokens exist (ggml_cuda_ar_capturable_copy_engine).
    const bool ce_capture = use_copy_engine && p->ce_cap && ggml_cuda_ar_capturing(backends[0]);

    if (owned_rows) {
        if (!p->host_owner_rows || !p->reduce_owners || n != 4 || p->copy_peer || p->wire_q8 || !use_copy_engine ||
                !use_bf16 || nbytes > p->copy_bytes || tensors[0]->ne[0] != 4608 ||
                tensors[0]->ne[2] != 1 || tensors[0]->ne[3] != 1 ||
                (ggml_cuda_ar_capturing(backends[0]) && !ce_capture)) {
            // off the host route the chunked kernel sums each rank's equal part of every row
            const int64_t width = tensors[0]->ne[0];
            int64_t begin[GGML_CUDA_MAX_DEVICES], len[GGML_CUDA_MAX_DEVICES];
            for (int rank = 0; rank < n; ++rank) {
                begin[rank] = rank*(width/n);
                len[rank]   = width/n;
            }
            return width % n == 0 && ggml_cuda_ar_reduce_owned(p, backends, tensors, begin, len, width);
        }
        ++p->n_reduced_owned;
    } else {
        ++p->n_reduced_all;
    }
    if (ggml_cuda_ar_try_hc_post(p, backends, tensors, next, use_bf16, use_copy_engine)) { return true; }

    // The live copy-engine path's streams wait on events recorded on the other
    // devices' streams, which a graph captured on one device cannot hold; the
    // captured route replaces those handshakes with mapped-counter probes.
    GGML_ASSERT(!use_copy_engine || !ggml_cuda_ar_capturing(backends[0]) || p->ce_tok != nullptr);

    bool compute_flag[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        compute_flag[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    // BF16 inactive-shard zeroing: when use_bf16 is on, the combined kernel
    // (chunked kernel path) and the combined add kernel (copy_engine path)
    // both accumulate into the F32 tensor data directly, so an inactive
    // shard's accumulator must start at zero.
    if (use_bf16) {
        for (int i = 0; i < n; ++i) {
            if (!compute_flag[i]) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, (size_t) ne * sizeof(float), cuda_ctx->stream()));
            }
        }
    }

    // Pre-convert F32 -> BF16 into bf16_tmp ONLY for the copy_engine + use_bf16
    // path; the chunked kernel path's combined kernel does the conversion
    // inline as it writes to host_buf.
    ggml_cuda_pool_alloc<nv_bfloat16> bf16_tmp[GGML_CUDA_MAX_DEVICES];
    void * copy_src_ptr[GGML_CUDA_MAX_DEVICES] = {};

    // The Q8 wire takes the BF16 wire's place on the copy engines: each share is quantized in a launch of its own on the
    // device's compute stream, an inactive shard's to zero blocks, and every device sums the quantized shares, its own
    // among them, in rank order.
    const bool use_q8 = p->wire_q8 && use_copy_engine && use_bf16;
    ggml_cuda_pool_alloc<ggml_cuda_ar_q8_block> q8_tmp[GGML_CUDA_MAX_DEVICES];

    if (use_q8) {
        GGML_ASSERT(input_type == GGML_TYPE_F32);
        for (int i = 0; i < n; ++i) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            // the captured route quantizes into pipeline-owned scratch instead of a pool block
            ggml_cuda_ar_q8_block * dst;
            if (ce_capture) {
                dst = reinterpret_cast<ggml_cuda_ar_q8_block *>(p->ce_wire[i].dev);
            } else {
                q8_tmp[i].pool = &cuda_ctx->pool();
                dst = q8_tmp[i].alloc(ggml_cuda_ar_q8_nbytes(ne) / sizeof(ggml_cuda_ar_q8_block));
            }
            ggml_cuda_set_device(p->devices[i]);
            ggml_cuda_ar_quantize_q8(static_cast<const float *>(tensors[i]->data), dst, ne, compute_flag[i],
                                     cuda_ctx->stream());
            CUDA_CHECK(cudaGetLastError());
        }
    } else if (use_copy_engine && use_bf16) {
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        for (int i = 0; i < n; ++i) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            // the captured route converts into pipeline-owned scratch instead of a pool block
            nv_bfloat16 * out;
            if (ce_capture) {
                out = reinterpret_cast<nv_bfloat16 *>(p->ce_wire[i].dev);
            } else {
                bf16_tmp[i].pool = &cuda_ctx->pool();
                out = bf16_tmp[i].alloc(ne);
            }
            ggml_cuda_set_device(p->devices[i]);
            if (compute_flag[i]) {
                to_bf16(tensors[i]->data, out, ne, cuda_ctx->stream());
                CUDA_CHECK(cudaGetLastError());
            } else {
                CUDA_CHECK(cudaMemsetAsync(out, 0, nbytes, cuda_ctx->stream()));
            }
            copy_src_ptr[i] = out;
        }
    }

    bool ok = true;
    if (use_copy_engine) {
        // After up-front BF16 conversion, the tmp buffers already hold the
        // (possibly zeroed-for-inactive) data, so the inner path can treat
        // every shard as compute.
        bool inner_compute[GGML_CUDA_MAX_DEVICES];
        for (int i = 0; i < n; ++i) {
            inner_compute[i] = use_bf16 ? true : compute_flag[i];
        }

        if (ce_capture) {
            // Captured copy-engine route: cross-card guards via mapped counters, intra-device edges in the graph.
            if (use_q8) {
                ggml_cuda_ar_q8_block * src[GGML_CUDA_MAX_DEVICES] = {};
                float                 * dst[GGML_CUDA_MAX_DEVICES] = {};
                for (int i = 0; i < n; ++i) {
                    src[i] = reinterpret_cast<ggml_cuda_ar_q8_block *>(p->ce_wire[i].dev);
                    dst[i] = static_cast<float *>(tensors[i]->data);
                }
                p->n_wire_q8++;
                return ggml_cuda_ar_allreduce_copy_captured_q8(p, backends, src, dst, ne);
            }
            if (use_bf16) {
                GGML_ASSERT(kernel_type == GGML_TYPE_BF16);
                nv_bfloat16 * src[GGML_CUDA_MAX_DEVICES] = {};
                float       * dst[GGML_CUDA_MAX_DEVICES] = {};
                for (int i = 0; i < n; ++i) {
                    src[i] = static_cast<nv_bfloat16 *>(copy_src_ptr[i]);
                    dst[i] = static_cast<float *>(tensors[i]->data);
                }
                if (owned_rows) {
                    return ggml_cuda_ar_allreduce_copy_captured<nv_bfloat16, float, true>(
                        p, backends, src, dst, inner_compute, ne, nbytes);
                }
                return ggml_cuda_ar_allreduce_copy_captured_outer<nv_bfloat16, float>(p, backends, src, dst, inner_compute, ne);
            }
            switch (kernel_type) {
                case GGML_TYPE_F32: {
                    float * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<float *>(tensors[i]->data);
                    }
                    return ggml_cuda_ar_allreduce_copy_captured_outer<float, float>(p, backends, buf, buf, inner_compute, ne);
                }
                case GGML_TYPE_BF16: {
                    nv_bfloat16 * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<nv_bfloat16 *>(tensors[i]->data);
                    }
                    return ggml_cuda_ar_allreduce_copy_captured_outer<nv_bfloat16, nv_bfloat16>(p, backends, buf, buf, inner_compute, ne);
                }
                case GGML_TYPE_F16: {
                    half * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<half *>(tensors[i]->data);
                    }
                    return ggml_cuda_ar_allreduce_copy_captured_outer<half, half>(p, backends, buf, buf, inner_compute, ne);
                }
                default:
                    GGML_ABORT("unreachable");
            }
        }

        // Dispatch into copy_impl with explicit src/dst types.  When use_bf16
        // is on, the wire type is BF16 (src = bf16_tmp) and the accumulator
        // is F32 (dst = tensors[i]->data); the combined add kernel rounds dst
        // through BF16 for bit-equivalence and writes F32 directly, so no
        // post-conversion is needed.  Otherwise src == dst (same native type).
        if (use_q8) {
            ggml_cuda_ar_q8_block * src[GGML_CUDA_MAX_DEVICES] = {};
            float                 * dst[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < n; ++i) {
                src[i] = q8_tmp[i].get();
                dst[i] = static_cast<float *>(tensors[i]->data);
            }
            p->n_wire_q8++;
            ok = ggml_cuda_ar_allreduce_copy_q8(p, backends, src, dst, ne);
        } else if (use_bf16) {
            GGML_ASSERT(kernel_type == GGML_TYPE_BF16);
            nv_bfloat16 * src[GGML_CUDA_MAX_DEVICES] = {};
            float       * dst[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < n; ++i) {
                src[i] = static_cast<nv_bfloat16 *>(copy_src_ptr[i]);
                dst[i] = static_cast<float *>(tensors[i]->data);
            }
            if (owned_rows) {
                ok = ggml_cuda_ar_allreduce_copy_n<nv_bfloat16, float, true>(p, backends, src, dst, inner_compute, ne, nbytes);
            } else {
                ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, float>(p, backends, src, dst, inner_compute, ne);
            }
        } else {
            switch (kernel_type) {
                case GGML_TYPE_F32: {
                    float * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<float *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<float, float>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_BF16: {
                    nv_bfloat16 * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<nv_bfloat16 *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, nv_bfloat16>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_F16: {
                    half * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<half *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<half, half>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                default:
                    GGML_ASSERT(false);
            }
        }
    } else {
        // Match NCCL/meta-backend semantics: inactive shards contribute
        // zeros.  On the BF16 path the F32 tensor data was already
        // zeroed up-front (above), so per-chunk zeroing isn't needed.
        void * data[GGML_CUDA_MAX_DEVICES] = {};
        bool   zero_first[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < n; ++i) {
            data[i]       = tensors[i]->data;
            zero_first[i] = !compute_flag[i] && !use_bf16;
        }

        // GGML_CUDA_AR_SPLIT_REDUCE=1, four ranks or more that map each other's memory: each share goes to its elements'
        // owner (a rank's contiguous part), the owners add the shares in rank order as below, and each owner's F32 sums
        // go to its peers as they are, so the result is the one below. A rank then sends 4.5 bytes an element on a BF16
        // wire where sending every peer its whole share is 6, for a second barrier. Off by default: with four ranks on
        // one card, where no byte crosses PCIe, it read 46 us against 40 a reduction at 69 x 4,096 (RTX 5080, Nov 10,
        // 2026), and it is not read on cards that reach each other over PCIe.
        static const bool split_reduce = ggml_env_switch("GGML_CUDA_AR_SPLIT_REDUCE");
        if (split_reduce && input_type == GGML_TYPE_F32 && n >= 4 && p->gather_peer && p->owner_slices &&
                nbytes > std::max(p->p2p_max_bytes, p->ll_max_bytes)) {
            p->n_split++;
            ggml_cuda_ar_owner_layout owner = {};
            owner.valid = true;
            for (int i = 0; i < n; ++i) {
                owner.begin[i] = ne*i/n;
                owner.len[i]   = ne*(i + 1)/n - owner.begin[i];
            }
            if (use_bf16) {
                ggml_cuda_ar_launch_owner_reduce<float, nv_bfloat16>(p, backends, data, zero_first, ne, owner);
            } else {
                ggml_cuda_ar_launch_owner_reduce<float, float>(p, backends, data, zero_first, ne, owner);
            }
            // the sums travel as their bits: rounded to the wire type they would not be the sums every rank adds below
            const bool no_zero[GGML_CUDA_MAX_DEVICES] = {};
            ggml_cuda_ar_launch_kernels<uint32_t, uint32_t>(p, backends, data, no_zero, ne, &owner);
        } else if (use_bf16) {
            GGML_ASSERT(input_type == GGML_TYPE_F32);
            ggml_cuda_ar_launch_kernels<float, nv_bfloat16>(p, backends, data, zero_first, ne);
        } else {
            switch (input_type) {
                case GGML_TYPE_F32:  ggml_cuda_ar_launch_kernels<float,       float>      (p, backends, data, zero_first, ne); break;
                case GGML_TYPE_F16:  ggml_cuda_ar_launch_kernels<half,        half>       (p, backends, data, zero_first, ne); break;
                case GGML_TYPE_BF16: ggml_cuda_ar_launch_kernels<nv_bfloat16, nv_bfloat16>(p, backends, data, zero_first, ne); break;
                default: GGML_ASSERT(false);
            }
        }
    }

    return ok;
}

static void ggml_cuda_ar_gather_d2h(
        const ggml_cuda_ar_pipeline * p, int rank, const void * src_base,
        size_t begin_bytes, size_t len_bytes, size_t pitch_bytes,
        size_t row_start, size_t n_rows, size_t width_off, size_t width_bytes,
        cudaStream_t stream) {
    if (width_bytes == 0 || n_rows == 0) {
        return;
    }
    const char * src = static_cast<const char *>(src_base) + row_start * pitch_bytes + begin_bytes + width_off;
    if (n_rows == 1 || (width_off == 0 && width_bytes == pitch_bytes && len_bytes == pitch_bytes)) {
        CUDA_CHECK(cudaMemcpyAsync(p->host_large[rank].host, src, width_bytes * n_rows,
                                   cudaMemcpyDeviceToHost, stream));
    } else {
        CUDA_CHECK(cudaMemcpy2DAsync(p->host_large[rank].host, len_bytes, src, pitch_bytes,
                                     len_bytes, n_rows, cudaMemcpyDeviceToHost, stream));
    }
}

static void ggml_cuda_ar_gather_h2d(
        const ggml_cuda_ar_pipeline * p, int peer, void * dst_base,
        size_t begin_bytes, size_t len_bytes, size_t pitch_bytes,
        size_t row_start, size_t n_rows, size_t width_off, size_t width_bytes,
        cudaStream_t stream) {
    if (width_bytes == 0 || n_rows == 0) {
        return;
    }
    char * dst = static_cast<char *>(dst_base) + row_start * pitch_bytes + begin_bytes + width_off;
    if (n_rows == 1 || (width_off == 0 && width_bytes == pitch_bytes && len_bytes == pitch_bytes)) {
        CUDA_CHECK(cudaMemcpyAsync(dst, p->host_large[peer].host, width_bytes * n_rows,
                                   cudaMemcpyHostToDevice, stream));
    } else {
        CUDA_CHECK(cudaMemcpy2DAsync(dst, pitch_bytes, p->host_large[peer].host, len_bytes,
                                     len_bytes, n_rows, cudaMemcpyHostToDevice, stream));
    }
}

// One live copy-engine gather round: each rank D2Hs only its owned slice to host_large[i] and H2Ds peer slices into data[i].
static void ggml_cuda_ar_allgather_copy_round_live(
        ggml_cuda_ar_pipeline * p, ggml_backend_t * backends, void * const * data,
        const size_t * begin_bytes, const size_t * len_bytes, size_t pitch_bytes,
        size_t row_start, size_t n_rows, size_t width_off, const size_t * width_bytes) {
    const int n = p->n_devices;
    uint32_t pace_target = 0;
    const int slot = ggml_cuda_ar_acquire_slot(p, false, false, &pace_target);

    size_t chunk_total_bytes = 0;
    for (int i = 0; i < n; ++i) {
        chunk_total_bytes += width_bytes[i] * n_rows;
    }
    const bool rank_order = p->recv_rank_order || chunk_total_bytes < p->recv_streams_min_bytes;
    ggml_backend_cuda_context * contexts[GGML_CUDA_MAX_DEVICES] = {};

    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        contexts[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(contexts[i]->device == p->devices[i]);
        ggml_cuda_ar_wait_for_compute(p, contexts[i], i, slot);
        if (pace_target > 0) {
            ggml_cuda_ar_pace_wait(p, pace_target, p->streams[i]);
        }
        if (p->ce_tok) {
            ggml_cuda_ar_ce_wait_send(p, i, p->streams[i]);
        } else {
            for (int peer = 0; peer < n; ++peer) {
                if (peer == i) { continue; }
                if (p->host_large_read_done_valid) {
                    CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->host_large_read_done[peer]));
                } else if (p->recv_peer_done_valid) {
                    CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->recv_peer_done[peer][i < peer ? i : i - 1]));
                }
            }
        }
        ggml_cuda_ar_gather_d2h(p, i, data[i], begin_bytes[i], len_bytes[i], pitch_bytes,
                                row_start, n_rows, width_off, width_bytes[i], p->streams[i]);
        if (p->ce_tok) {
            ggml_cuda_ar_ce_publish_send(p, i, p->streams[i]);
        }
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[0], p->streams[i]));
    }

    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        const cudaStream_t stream = contexts[i]->stream();
        if (rank_order) {
            const cudaStream_t recv = p->recv_streams[i];
            // Wait for compute (PAD / zero_first) before H2D writes peer slices into data[i].
            CUDA_CHECK(cudaStreamWaitEvent(recv, p->ev_pool[i][slot].app));
            for (int peer = 0; peer < n; ++peer) {
                if (peer == i) { continue; }
                CUDA_CHECK(cudaStreamWaitEvent(recv, p->ev_pool[peer][slot].cpy[0]));
                ggml_cuda_ar_gather_h2d(p, peer, data[i], begin_bytes[peer], len_bytes[peer], pitch_bytes,
                                        row_start, n_rows, width_off, width_bytes[peer], recv);
            }
            if (p->ce_tok) {
                ggml_cuda_ar_ce_release_recv_all(p, i, recv);
            }
            CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], recv));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, recv));
            CUDA_CHECK(cudaStreamWaitEvent(stream, p->ev_pool[i][slot].h2d));
            CUDA_CHECK(cudaStreamWaitEvent(stream, p->ev_pool[i][slot].cpy[0]));
        } else {
            for (int peer = 0; peer < n; ++peer) {
                if (peer == i) { continue; }
                const int index = peer < i ? peer : peer - 1;
                const cudaStream_t recv = p->recv_peer_streams[i][index];
                CUDA_CHECK(cudaStreamWaitEvent(recv, p->ev_pool[i][slot].app));
                CUDA_CHECK(cudaStreamWaitEvent(recv, p->ev_pool[peer][slot].cpy[0]));
                ggml_cuda_ar_gather_h2d(p, peer, data[i], begin_bytes[peer], len_bytes[peer], pitch_bytes,
                                        row_start, n_rows, width_off, width_bytes[peer], recv);
                if (p->ce_tok) {
                    ggml_cuda_ar_ce_release_recv_peer(p, i, peer, recv);
                }
                CUDA_CHECK(cudaEventRecord(p->recv_peer_done[i][index], recv));
                CUDA_CHECK(cudaStreamWaitEvent(stream, p->recv_peer_done[i][index]));
            }
            CUDA_CHECK(cudaStreamWaitEvent(stream, p->ev_pool[i][slot].cpy[0]));
        }
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
        if (!p->counter_sync_legacy && !p->slot_no_sync && p->pace_ptr != nullptr) {
            ggml_cuda_ar_pace_signal(p, i, stream);
        }
    }
    p->host_large_read_done_valid = rank_order;
    p->recv_peer_done_valid       = !rank_order;
}

// One captured copy-engine gather round: cross-card handshakes use mapped rendezvous flags (stream memops when supported).
static void ggml_cuda_ar_allgather_copy_round_captured(
        ggml_cuda_ar_pipeline * p, ggml_backend_t * backends, void * const * data,
        const size_t * begin_bytes, const size_t * len_bytes, size_t pitch_bytes,
        size_t row_start, size_t n_rows, size_t width_off, const size_t * width_bytes) {
    const int n = p->n_devices;
    p->ce_refusal_possible = true;
    const int slot = ggml_cuda_ar_acquire_slot(p, false, /*graph_captured=*/true);

    size_t chunk_total_bytes = 0;
    for (int i = 0; i < n; ++i) {
        chunk_total_bytes += width_bytes[i] * n_rows;
    }
    const bool use_peer_streams = !p->recv_rank_order && chunk_total_bytes >= p->recv_streams_min_bytes;

    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx->device == p->devices[i]);
        ggml_cuda_ar_wait_for_compute(p, cuda_ctx, i, slot);
        const cudaStream_t send = p->streams[i];
        ggml_cuda_ar_ce_wait_send(p, i, send);
        ggml_cuda_ar_gather_d2h(p, i, data[i], begin_bytes[i], len_bytes[i], pitch_bytes,
                                row_start, n_rows, width_off, width_bytes[i], send);
        ggml_cuda_ar_ce_publish_send(p, i, send);
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[0], send));
    }

    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        const cudaStream_t stream = cuda_ctx->stream();
        if (use_peer_streams) {
            for (int peer = 0; peer < n; ++peer) {
                if (peer == i) { continue; }
                const int index = peer < i ? peer : peer - 1;
                const cudaStream_t recv = p->recv_peer_streams[i][index];
                // Gate behind own send so send publishes before recv waits and compute finished before H2D writes data[i].
                CUDA_CHECK(cudaStreamWaitEvent(recv, p->ev_pool[i][slot].cpy[0]));
                ggml_cuda_ar_ce_wait_recv_peer(p, i, peer, recv);
                ggml_cuda_ar_gather_h2d(p, peer, data[i], begin_bytes[peer], len_bytes[peer], pitch_bytes,
                                        row_start, n_rows, width_off, width_bytes[peer], recv);
                ggml_cuda_ar_ce_release_recv_peer(p, i, peer, recv);
                CUDA_CHECK(cudaEventRecord(p->recv_peer_done[i][index], recv));
                CUDA_CHECK(cudaStreamWaitEvent(stream, p->recv_peer_done[i][index]));
            }
        } else {
            const cudaStream_t recv = p->recv_streams[i];
            CUDA_CHECK(cudaStreamWaitEvent(recv, p->ev_pool[i][slot].cpy[0]));
            for (int peer = 0; peer < n; ++peer) {
                if (peer == i) { continue; }
                ggml_cuda_ar_ce_wait_recv_peer(p, i, peer, recv);
                ggml_cuda_ar_gather_h2d(p, peer, data[i], begin_bytes[peer], len_bytes[peer], pitch_bytes,
                                        row_start, n_rows, width_off, width_bytes[peer], recv);
            }
            ggml_cuda_ar_ce_release_recv_all(p, i, recv);
            CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], recv));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, recv));
            CUDA_CHECK(cudaStreamWaitEvent(stream, p->ev_pool[i][slot].h2d));
        }
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
    }
}

static bool ggml_cuda_ar_allgather_copy(
        ggml_cuda_ar_pipeline * p, ggml_backend_t * backends, void * const * data,
        const bool * zero_first, int64_t words, const ggml_cuda_ar_owner_layout & owner) {
    const int n = p->n_devices;
    const bool capturing = ggml_cuda_ar_capturing(backends[0]);
    if (capturing && (!p->ce_cap || p->ce_tok == nullptr)) {
        return false;
    }
    GGML_ASSERT(owner.ce_period > 0 && words % owner.ce_period == 0);
    const size_t pitch_bytes = (size_t) owner.ce_period * sizeof(uint32_t);
    const size_t n_rows      = (size_t) (words / owner.ce_period);
    const size_t nbytes      = (size_t) words * sizeof(uint32_t);

    size_t begin_bytes[GGML_CUDA_MAX_DEVICES] = {};
    size_t len_bytes[GGML_CUDA_MAX_DEVICES]   = {};
    size_t max_len_bytes = 0;
    for (int i = 0; i < n; ++i) {
        begin_bytes[i] = (size_t) owner.begin[i] * sizeof(uint32_t);
        len_bytes[i]   = (size_t) owner.len[i] * sizeof(uint32_t);
        max_len_bytes  = std::max(max_len_bytes, len_bytes[i]);
    }
    if (n_rows > 1 && max_len_bytes > p->copy_bytes) {
        return false;
    }

    for (int i = 0; i < n; ++i) {
        if (zero_first[i]) {
            ggml_cuda_set_device(p->devices[i]);
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            CUDA_CHECK(cudaMemsetAsync(data[i], 0, nbytes, cuda_ctx->stream()));
        }
    }
    if (max_len_bytes == 0) {
        return true;
    }

    p->n_copy_gathers++;
    auto run_round = [&](size_t row_start, size_t this_rows, size_t width_off, const size_t * this_width) {
        if (capturing) {
            ggml_cuda_ar_allgather_copy_round_captured(
                p, backends, data, begin_bytes, len_bytes, pitch_bytes, row_start, this_rows, width_off, this_width);
        } else {
            ggml_cuda_ar_allgather_copy_round_live(
                p, backends, data, begin_bytes, len_bytes, pitch_bytes, row_start, this_rows, width_off, this_width);
        }
    };

    if (n_rows == 1) {
        for (size_t width_off = 0; width_off < max_len_bytes; width_off += p->copy_bytes) {
            size_t this_width[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < n; ++i) {
                this_width[i] = width_off < len_bytes[i] ? std::min(p->copy_bytes, len_bytes[i] - width_off) : 0;
            }
            run_round(0, 1, width_off, this_width);
        }
    } else {
        const size_t rows_per_chunk = p->copy_bytes / max_len_bytes;
        GGML_ASSERT(rows_per_chunk > 0);
        for (size_t row_start = 0; row_start < n_rows; row_start += rows_per_chunk) {
            const size_t this_rows = std::min(rows_per_chunk, n_rows - row_start);
            run_round(row_start, this_rows, 0, len_bytes);
        }
    }
    return true;
}

static ggml_cuda_ar_owner_layout ggml_cuda_ar_owner_layout_of(ggml_tensor ** tensors, int n_ranks, bool host_slices) {
    ggml_cuda_ar_owner_layout owner;
    const int64_t words = ggml_nbytes(tensors[0]) / sizeof(uint32_t);
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        ggml_cuda_ar_owner_layout candidate;
        bool axis_ok = tensors[0]->nb[axis] % sizeof(uint32_t) == 0;
        const int64_t words_per_count = tensors[0]->nb[axis] / sizeof(uint32_t);
        int64_t pad_before = 0;
        int64_t total = 0;
        bool exact_meta = true;
        for (int rank = 0; axis_ok && rank < n_ranks; ++rank) {
            const ggml_tensor * tensor = tensors[rank];
            if (tensor->op != GGML_OP_PAD || ggml_get_op_params_i32(tensor, 8) != 0 ||
                    !ggml_is_contiguous(tensor) || !ggml_are_same_shape(tensor, tensors[0]) ||
                    !ggml_are_same_stride(tensor, tensors[0])) {
                axis_ok = false;
                break;
            }
            const int64_t before = ggml_get_op_params_i32(tensor, 2*axis + 0);
            const int64_t after  = ggml_get_op_params_i32(tensor, 2*axis + 1);
            const int64_t count  = tensor->ne[axis] - before - after;
            if (rank == 0) {
                pad_before = before;
            }
            if (before < 0 || after < 0 || count < 0 || before != pad_before + total) {
                axis_ok = false;
                break;
            }
            exact_meta = exact_meta && (tensor->flags & GGML_TENSOR_FLAG_META) != 0;
            for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                if (d == axis) { continue; }
                const int32_t p0 = ggml_get_op_params_i32(tensor, 2*d + 0);
                const int32_t p1 = ggml_get_op_params_i32(tensor, 2*d + 1);
                if (p0 != ggml_get_op_params_i32(tensors[0], 2*d + 0) ||
                        p1 != ggml_get_op_params_i32(tensors[0], 2*d + 1)) {
                    axis_ok = false;
                    break;
                }
                if (p0 != 0 || p1 != 0) {
                    exact_meta = false;
                }
            }
            candidate.begin[rank] = before * words_per_count;
            candidate.len[rank]   = count * words_per_count;
            total += count;
        }
        const int64_t period = tensors[0]->ne[axis] * words_per_count;
        exact_meta = exact_meta && pad_before == 0 && total == tensors[0]->ne[axis];
        if (!axis_ok || total <= 0 || pad_before + total > tensors[0]->ne[axis] || period <= 0 || words % period != 0) {
            continue;
        }
        candidate.ce_period = period;
        candidate.valid = exact_meta && period == words;
        if (host_slices && exact_meta && period <= INT_MAX) {
            bool aligned = true;
            for (int rank = 0; rank < n_ranks; ++rank) {
                aligned = aligned && candidate.begin[rank] % 4 == 0 && candidate.len[rank] % 4 == 0 &&
                          uintptr_t(tensors[rank]->data) % sizeof(uint4) == 0;
            }
            if (aligned) {
                candidate.host_period = (uint32_t) period;
            }
        }
        if (owner.ce_period > 0) {
            return {}; // ambiguous axes must retain the generic bitwise gather
        }
        owner = candidate;
    }
    return owner;
}

size_t ggml_cuda_ar_equal_gather_count(ggml_tensor ** tensors, size_t n_ranks) {
    if (n_ranks < 2 || n_ranks > GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
    const auto layout = ggml_cuda_ar_owner_layout_of(tensors, int(n_ranks), true);
    const size_t words = ggml_nbytes(tensors[0])/sizeof(uint32_t);
    if (!layout.valid || layout.host_period != words || words % n_ranks != 0) {
        return 0;
    }
    const int64_t count = words/n_ranks;
    for (size_t i = 0; i < n_ranks; ++i) {
        if (!(tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) || layout.len[i] != count) {
            return 0;
        }
    }
    return count;
}

static constexpr size_t GGML_CUDA_AR_GATHER_COPY_MIN_BYTES = 256 * 1024; // below 256 KB, host_slices SM kernel has lower latency

bool ggml_cuda_ar_allgather(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    GGML_ASSERT(p != nullptr);
    GGML_ASSERT(p->n_devices >= 2 && p->n_devices <= GGML_CUDA_MAX_DEVICES);

    if (p->ce_tok && p->ce_refusal_possible && !ggml_cuda_ar_capturing(backends[0])) {
        ggml_cuda_ar_ce_reset_after_refusal(p, backends);
        p->ce_refusal_possible = false;
    }

    const size_t nbytes = ggml_nbytes(tensors[0]);
    GGML_ASSERT(nbytes % sizeof(uint32_t) == 0);

    void * data[GGML_CUDA_MAX_DEVICES] = {};
    bool   zero_first[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < p->n_devices; ++i) {
        GGML_ASSERT(ggml_nbytes(tensors[i]) == nbytes);
        data[i]       = tensors[i]->data;
        zero_first[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0; // a device with no part brings none
    }
    // Device counters and peer inboxes keep large gathers capturable; unsupported peers retain host staging.
    ggml_cuda_ar_owner_layout owner = ggml_cuda_ar_owner_layout_of(tensors, p->n_devices, p->host_slices);
    const int64_t words = (int64_t) (nbytes / sizeof(uint32_t));

    if (p->gather_q8 && tensors[0]->type == GGML_TYPE_F32 && owner.valid && words > 0 && words % QK8_1 == 0) {
        int64_t owner_total = 0;
        bool q8_ok = true;
        for (int i = 0; i < p->n_devices; ++i) {
            if (owner.begin[i] % QK8_1 != 0 || owner.len[i] % QK8_1 != 0 || owner.begin[i] != owner_total) {
                q8_ok = false;
                break;
            }
            owner_total += owner.len[i];
        }
        q8_ok &= (owner_total == words);
        if (q8_ok) {
            static_assert(sizeof(block_q8_1) % sizeof(uint32_t) == 0, "block_q8_1 must be 4-byte aligned");
            constexpr int64_t q8_words_per_block = (int64_t) (sizeof(block_q8_1) / sizeof(uint32_t));
            const int64_t q8_words = (words / QK8_1) * q8_words_per_block;
            void * q8_data[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < p->n_devices; ++i) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                q8_data[i] = ggml_cuda_prefill_sp_q8_1_staging(p->devices[i], words, cuda_ctx->stream(), i, p);
                if (q8_data[i] == nullptr) {
                    q8_ok = false;
                    break;
                }
            }
            if (q8_ok) {
                ggml_cuda_ar_owner_layout q8_owner;
                q8_owner.valid = true;
                q8_owner.ce_period = q8_words;
                bool aligned = p->host_slices && q8_words <= INT_MAX;
                for (int i = 0; i < p->n_devices; ++i) {
                    q8_owner.begin[i] = (owner.begin[i] / QK8_1) * q8_words_per_block;
                    q8_owner.len[i]   = (owner.len[i]   / QK8_1) * q8_words_per_block;
                    aligned &= (q8_owner.begin[i] % 4 == 0 && q8_owner.len[i] % 4 == 0 &&
                                uintptr_t(q8_data[i]) % sizeof(uint4) == 0);
                }
                if (aligned) {
                    q8_owner.host_period = (uint32_t) q8_words;
                }

                const size_t q8_wire_bytes = (size_t) q8_words * sizeof(uint32_t);
                const bool use_ll = q8_wire_bytes <= p->p2p_max_bytes || q8_wire_bytes <= p->ll_max_bytes;
                const bool gather_peer = p->gather_peer && !use_ll;
                const size_t max_chunk_elems = (gather_peer ? GGML_CUDA_AR_PEER_MAX_BYTES : p->buf_bytes) / sizeof(uint32_t);
                const size_t q8_ce_min = (q8_owner.host_period != 0 && p->n_devices > 2)
                    ? std::max(p->copy_threshold, GGML_CUDA_AR_GATHER_COPY_MIN_BYTES) : p->copy_threshold;
                const bool q8_use_ce = p->gather_copy && p->copy_threshold > 0 && !use_ll &&
                                       q8_wire_bytes >= q8_ce_min &&
                                       (!ggml_cuda_ar_capturing(backends[0]) || (p->ce_cap && p->ce_tok != nullptr));
                const bool owner_copy = q8_use_ce || (gather_peer && p->owner_slices) ||
                    (q8_owner.host_period != 0 && !use_ll && !gather_peer && p->n_devices > 2 && max_chunk_elems % 4 == 0);

                for (int i = 0; i < p->n_devices; ++i) {
                    ggml_cuda_set_device(p->devices[i]);
                    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                    cudaStream_t stream = cuda_ctx->stream();
                    uint32_t * dst_w = static_cast<uint32_t *>(q8_data[i]);
                    if (zero_first[i]) {
                        if (owner_copy) {
                            if (q8_owner.len[i] > 0) {
                                CUDA_CHECK(cudaMemsetAsync(dst_w + q8_owner.begin[i], 0, (size_t) q8_owner.len[i] * sizeof(uint32_t), stream));
                            }
                        } else {
                            CUDA_CHECK(cudaMemsetAsync(dst_w, 0, q8_wire_bytes, stream));
                        }
                    } else {
                        if (!owner_copy) {
                            if (q8_owner.begin[i] > 0) {
                                CUDA_CHECK(cudaMemsetAsync(dst_w, 0, (size_t) q8_owner.begin[i] * sizeof(uint32_t), stream));
                            }
                            const int64_t tail = q8_owner.begin[i] + q8_owner.len[i];
                            if (tail < q8_words) {
                                CUDA_CHECK(cudaMemsetAsync(dst_w + tail, 0, (size_t) (q8_words - tail) * sizeof(uint32_t), stream));
                            }
                        }
                        if (owner.len[i] > 0) {
                            const float * src_f = static_cast<const float *>(data[i]) + owner.begin[i];
                            ggml_cuda_prefill_sp_q8_1_quantize(stream, src_f, dst_w + q8_owner.begin[i], owner.len[i]);
                        }
                    }
                }

                const bool no_zero[GGML_CUDA_MAX_DEVICES] = {};
                if (!q8_use_ce || !ggml_cuda_ar_allgather_copy(p, backends, q8_data, no_zero, q8_words, q8_owner)) {
                    ggml_cuda_ar_launch_kernels<uint32_t, uint32_t>(p, backends, q8_data, no_zero, q8_words, &q8_owner);
                }

                for (int i = 0; i < p->n_devices; ++i) {
                    ggml_cuda_set_device(p->devices[i]);
                    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                    ggml_cuda_prefill_sp_q8_1_dequantize(cuda_ctx->stream(), q8_data[i], static_cast<float *>(data[i]), words);
                }
                return true;
            }
        }
    }

    const bool use_ll = nbytes <= p->p2p_max_bytes || nbytes <= p->ll_max_bytes;
    const size_t ce_min_bytes = (owner.host_period != 0 && p->n_devices > 2)
        ? std::max(p->copy_threshold, GGML_CUDA_AR_GATHER_COPY_MIN_BYTES) : p->copy_threshold;
    if (p->gather_copy && p->copy_threshold > 0 && !use_ll && owner.ce_period > 0 && nbytes >= ce_min_bytes &&
            ggml_cuda_ar_allgather_copy(p, backends, data, zero_first, words, owner)) {
        return true;
    }

    ggml_cuda_ar_launch_kernels<uint32_t, uint32_t>(p, backends, data, zero_first, words, &owner);
    return true;
}

// Queues the reduction to owners of ne elements of T_dst at data[i], one chunked launch a chunk on the chunked kernel's
// staging, as ggml_cuda_ar_launch_kernels queues the reduction to every rank: card to card through the gather inboxes
// where the cards map each other's memory, else through host memory; zero_first[i]: data[i] is zeroed first.
template <typename T_dst, typename T_wire>
static void ggml_cuda_ar_launch_owner_reduce(
        ggml_cuda_ar_pipeline * p, ggml_backend_t * backends, void * const * data, const bool * zero_first, int64_t ne,
        const ggml_cuda_ar_owner_layout & owner) {
    const size_t max_chunk_elems = (p->gather_peer ? GGML_CUDA_AR_PEER_MAX_BYTES : p->buf_bytes) / sizeof(T_wire);
    // a chunk of ranges that repeat holds whole periods, so each chunk starts where the ranges do
    const int64_t step = (int64_t) max_chunk_elems - (owner.period > 0 ? (int64_t) max_chunk_elems % owner.period : 0);
    GGML_ASSERT(step > 0);
    (p->gather_peer ? p->n_chunked_peer : p->n_chunked_host)++;
    for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += step) {
        const int64_t chunk_elems = std::min(ne - chunk_start, step);
        const ggml_cuda_ar_owner_layout chunk_owner = owner.period > 0 ? owner :
            ggml_cuda_ar_chunk_owner(owner, chunk_start, chunk_elems, p->n_devices);
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            cudaStream_t stream = cuda_ctx->stream();
            T_dst * chunk = static_cast<T_dst *>(data[i]) + chunk_start;
            if (zero_first[i]) {
                CUDA_CHECK(cudaMemsetAsync(chunk, 0, (size_t) chunk_elems * sizeof(T_dst), stream));
            }
            ggml_cuda_ar_rank_ptrs<T_wire> sends, receives;
            if (p->gather_peer) {
                ggml_cuda_ar_peer_inboxes<T_wire>(p, i, max_chunk_elems, sends, receives);
            } else {
                // each rank stages what it sends in its own host buffer, at the element's place, and reads its peers'
                for (int rank = 0; rank < p->n_devices; ++rank) {
                    sends.ptr[rank] = reinterpret_cast<T_wire *>(p->host_buf[i].dev);
                    receives.ptr[rank] = reinterpret_cast<T_wire *>(p->host_buf[rank].dev);
                }
            }
            ggml_cuda_ar_owner_reduce_kernel_n<T_dst, T_wire><<<GGML_CUDA_AR_KERNEL_BLOCKS, 256, 0, stream>>>(
                chunk, sends, receives, max_chunk_elems, (int) chunk_elems, chunk_owner, reinterpret_cast<int *>(p->arrival.dev),
                i, p->n_devices, p->counter[i]);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

bool ggml_cuda_ar_reduce_owned(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors,
        const int64_t         * begin,
        const int64_t         * len,
        int64_t                 period) {
    GGML_ASSERT(p != nullptr);
    const int n = p->n_devices;
    // Two ranks take kernels of their own. The LL kernels pace a rank by the packets it receives, so one that owns
    // nothing would run ahead into a slot its peers still read; and the copy engine's shares go whole. Each of those
    // reduces to every rank.
    if (!p->reduce_owners || n <= 2) {
        return false;
    }
    const ggml_type input_type = tensors[0]->type;
    if (input_type != GGML_TYPE_F32 && input_type != GGML_TYPE_F16 && input_type != GGML_TYPE_BF16) {
        return false;
    }
    const int64_t ne = ggml_nelements(tensors[0]);
    if (ne <= 0) {
        return false;
    }
    const ggml_cuda_ar_route route = ggml_cuda_ar_route_of(p, tensors[0]);
    if (route.use_copy_engine || route.nbytes <= p->p2p_max_bytes || route.nbytes <= p->ll_max_bytes) {
        return false;
    }
    // ranges that repeat lie in their first period, and a chunk holds at least one
    const size_t chunk_bytes = p->gather_peer ? GGML_CUDA_AR_PEER_MAX_BYTES : p->buf_bytes;
    if (period < 0 || period > ne || period > (int64_t) (chunk_bytes / ggml_type_size(route.kernel_type))) {
        return false;
    }
    ggml_cuda_ar_owner_layout owner;
    owner.valid = true;
    owner.period = period;
    for (int rank = 0; rank < n; ++rank) {
        if (begin[rank] < 0 || len[rank] < 0 || begin[rank] + len[rank] > (period > 0 ? period : ne)) {
            return false;
        }
        for (int other = 0; other < rank; ++other) {
            if (len[rank] > 0 && len[other] > 0 &&
                    begin[rank] < begin[other] + len[other] && begin[other] < begin[rank] + len[rank]) {
                return false; // an element two ranks own would be summed twice
            }
        }
        owner.begin[rank] = begin[rank];
        owner.len[rank] = len[rank];
    }
    p->n_reduced_owned++;

    // As in the AllReduce, an inactive rank's share is zeros.
    void * data[GGML_CUDA_MAX_DEVICES] = {};
    bool   zero_first[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        data[i]       = tensors[i]->data;
        zero_first[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0;
    }
    if (route.use_bf16) {
        ggml_cuda_ar_launch_owner_reduce<float, nv_bfloat16>(p, backends, data, zero_first, ne, owner);
    } else {
        switch (input_type) {
            case GGML_TYPE_F32:  ggml_cuda_ar_launch_owner_reduce<float,       float>      (p, backends, data, zero_first, ne, owner); break;
            case GGML_TYPE_F16:  ggml_cuda_ar_launch_owner_reduce<half,        half>       (p, backends, data, zero_first, ne, owner); break;
            case GGML_TYPE_BF16: ggml_cuda_ar_launch_owner_reduce<nv_bfloat16, nv_bfloat16>(p, backends, data, zero_first, ne, owner); break;
            default: GGML_ABORT("unreachable");
        }
    }
    return true;
}

// Whether this tensor's reduction would run over the copy engines and can be
// captured anyway: GGML_CUDA_AR_COPY_ENGINE_CAPTURE opts it in (the captured
// route runs its copies, add kernels and cross-card guards as graph nodes or
// mapped-counter probes, doc 17 B), LEGACY reverts to the refusal. Everything
// else about the route -- chunking, receive ordering, the Q8 wire, owner rows,
// card-to-card shares -- captures alike. One more limit: a converted share
// (F32 carried as BF16 or Q8 blocks) must fit the pipeline-owned one-piece
// wire scratch, so bigger reductions stay with the host-sliced route.
bool ggml_cuda_ar_capturable_copy_engine(const ggml_cuda_ar_pipeline * p, const ggml_tensor * t) {
    GGML_ASSERT(p != nullptr);
    const ggml_cuda_ar_route r = ggml_cuda_ar_route_of(p, t);
    // the switch was read at this pipeline's init; its tokens were allocated then too
    if (!p->ce_cap || !r.use_copy_engine || !p->ce_tok) {
        return false;
    }
    // a device whose receive stream failed to open has nowhere to take shares in
    for (int i = 0; i < p->n_devices; ++i) {
        if (p->recv_streams[i] == nullptr) {
            return false;
        }
    }
    if (r.use_bf16) {
        const int64_t ne        = ggml_nelements(t);
        const size_t  wire_need = p->wire_q8 ? ggml_cuda_ar_q8_nbytes(ne)
                                             : (size_t) ne * sizeof(nv_bfloat16);
        if (wire_need > p->copy_bytes || p->ce_wire[0].dev == nullptr) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_ar_capturable(const ggml_cuda_ar_pipeline * p, const ggml_tensor * t) {
    GGML_ASSERT(p != nullptr);
    return !ggml_cuda_ar_route_of(p, t).use_copy_engine || ggml_cuda_ar_capturable_copy_engine(p, t);
}

#else // defined(GGML_USE_MUSA)

// MUSA lacks the host-mapped pinned-memory APIs (cudaHostAllocPortable
// / cudaHostAllocMapped / cudaHostGetDevicePointer) and a device-side
// sleep intrinsic that this implementation relies on, so the internal
// AllReduce is unavailable there. The dispatcher in ggml-cuda.cu treats
// a nullptr pipeline as "init failed" and silently falls back to the meta
// backend's generic AllReduce.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int *, size_t) {
    return nullptr;
}
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline *) {
}
bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **, const ggml_cgraph * const *, bool) {
    return false;
}
size_t ggml_cuda_ar_equal_gather_count(ggml_tensor **, size_t) {
    return 0;
}
bool ggml_cuda_ar_allgather(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}
bool ggml_cuda_ar_reduce_owned(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **, const int64_t *, const int64_t *, int64_t) {
    return false;
}
bool ggml_cuda_ar_capturable_copy_engine(const ggml_cuda_ar_pipeline *, const ggml_tensor *) {
    return false;
}
bool ggml_cuda_ar_capturable(const ggml_cuda_ar_pipeline *, const ggml_tensor *) {
    return false;
}

#endif // !defined(GGML_USE_MUSA)
