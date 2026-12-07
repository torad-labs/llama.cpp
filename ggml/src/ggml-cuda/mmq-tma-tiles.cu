#include "mmq-tma-tiles.cuh"

#include "mma.cuh"
#include "mmq-few.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

int ggml_cuda_mmq_tma_max_tokens() {
    static const bool enabled = ggml_env_switch("GGML_CUDA_MMQ_TMA");
    static const bool legacy  = ggml_env_switch("GGML_CUDA_MMQ_TMA_WIDE_LEGACY");
    return enabled ? (legacy ? 32 : MMQ_TMA_MAX_TOKENS) : 0;
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <cuda.h>
#include <cudaTypedefs.h>

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <tuple>
#include <type_traits>
#include <utility>

using namespace ggml_cuda_mma;

// A Q3_K row of 4,608 values is 18 blocks of 110 bytes = 1,980 bytes. Four adjacent rows are 7,920 = 9 * 880 bytes,
// so the weight buffer viewed as a rank-2 map of UINT64 chunks (110 elements = 880 bytes a chunk, 16-byte stride)
// has whole 16-row tiles as boxes of 36 chunks, and shared memory receives the tile's rows in order.
static constexpr int MMQ_TMA_ROW_BYTES      = 1980;
static constexpr int MMQ_TMA_UNIT_BYTES     = 110; // one 256-value unit of a Q3_K row
static constexpr int MMQ_TMA_CHUNK          = 880;
static constexpr int MMQ_TMA_TILE_ROWS      = 16;
static constexpr int MMQ_TMA_BOX            = MMQ_TMA_TILE_ROWS*MMQ_TMA_ROW_BYTES/MMQ_TMA_CHUNK; // 36
static constexpr int MMQ_TMA_TILE_BYTES     = MMQ_TMA_BOX*MMQ_TMA_CHUNK;                         // 31,680
static constexpr int MMQ_TMA_TILE_STRIDE    = ((MMQ_TMA_TILE_BYTES + 127)/128)*128;              // 31,744 (128B TMA align)
static constexpr int MMQ_TMA_UNITS          = 18; // 256-value units of the Q3_K row
static constexpr int MMQ_TMA_Q3K_NWARPS     = 9;  // 18 / 9 = 2 units per warp (balanced, >2 warps/SMSP)
static constexpr int MMQ_TMA_Q4K_UNIT_BYTES = 144;
static constexpr int MMQ_TMA_Q5K_UNIT_BYTES = 176;
static constexpr int MMQ_TMA_Q45_MAX_BOX_U64 = 256; // hardware TMA rank-2 inner box limit in UINT64 elements

static_assert(MMQ_TMA_CHUNK % 16 == 0, "a chunk starts on a TMA stride boundary");
static_assert(MMQ_TMA_CHUNK/8 <= 256, "a TMA box is at most 256 8-byte elements wide");
static_assert(MMQ_TMA_BOX <= 256, "a TMA box is at most 256 elements in every dimension");
static_assert(MMQ_TMA_TILE_ROWS % 4 == 0, "whole 4-row chunks");
static_assert(MMQ_TMA_TILE_STRIDE % 128 == 0, "second TMA tile starts 128-byte aligned");
static_assert(MMQ_TMA_Q4K_UNIT_BYTES % 16 == 0, "Q4_K unit is 16-byte aligned");
static_assert(MMQ_TMA_Q5K_UNIT_BYTES % 16 == 0, "Q5_K unit is 16-byte aligned");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_BLACKWELL
static __device__ __forceinline__ uint32_t mmq_tma_smem(const void * p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

static __device__ __forceinline__ void mmq_tma_mbar_init(uint64_t * bar) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mmq_tma_smem(bar)) : "memory");
}

static __device__ __forceinline__ void mmq_tma_mbar_expect(uint64_t * bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
        :: "r"(mmq_tma_smem(bar)), "r"(bytes) : "memory");
}

static __device__ __forceinline__ void mmq_tma_mbar_wait(uint64_t * bar, uint32_t parity) {
    const uint32_t addr = mmq_tma_smem(bar);
    uint32_t done = 0;
    do {
        asm volatile(
            "{\n"
            ".reg .pred p;\n"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
            "selp.u32 %0, 1, 0, p;\n"
            "}\n"
            : "=r"(done) : "r"(addr), "r"(parity) : "memory");
    } while (!done);
}

static __device__ __forceinline__ void mmq_tma_load(void * dst, const CUtensorMap * map, const int x, const int y,
                                                    uint64_t * bar, const uint64_t policy) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;"
        :: "r"(mmq_tma_smem(dst)), "l"((uint64_t) map), "r"(x), "r"(y), "r"(mmq_tma_smem(bar)), "l"(policy)
        : "memory");
}

// Tensor-map L2 prefetch before dependency wait: no SMEM destination, no mbarrier, no evict_last.
static __device__ __forceinline__ void mmq_tma_prefetch_tile(const CUtensorMap * map, const int x, const int y) {
    asm volatile(
        "cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];"
        :: "l"((uint64_t) map), "r"(x), "r"(y)
        : "memory");
}

// Warp 0 warms this CTA's leading routed expert tiles in consumer walk order before ggml_cuda_pdl_sync().
// Uses the dynamic SMEM scratch temporarily; all warps hit __syncthreads() before any TMA copy writes SMEM.
static __device__ __forceinline__ void mmq_tma_prewait_warm(
        char * s_scratch, const CUtensorMap * map,
        const int32_t * ids, const int nentries, const int n_used, const int ids_stride,
        const int n_experts, const int n_row_tiles, const int64_t expert_chunks, const int64_t half_chunks,
        const int box_rows, const bool paired_halves, const int max_tiles_per_cta) {
    if (max_tiles_per_cta <= 0 || threadIdx.y != 0 || n_experts <= 0 || n_experts > 512) {
        return;
    }
    constexpr int MASK_WORDS = 16;
    uint32_t * mask    = reinterpret_cast<uint32_t *>(s_scratch);
    uint16_t * experts = reinterpret_cast<uint16_t *>(mask + MASK_WORDS);
    const int  lane    = threadIdx.x;
    if (lane < MASK_WORDS) {
        mask[lane] = 0u;
    }
    __syncwarp();
    for (int i = lane; i < nentries; i += WARP_SIZE) {
        const int32_t e = __ldcg(&ids[(i / n_used) * ids_stride + (i % n_used)]);
        if (e >= 0 && e < n_experts) {
            atomicOr(&mask[e >> 5], 1u << (e & 31));
        }
    }
    __syncwarp();
    uint32_t w   = lane < MASK_WORDS ? mask[lane] : 0u;
    int      cnt = __popc(w);
    int      inc = cnt;
#pragma unroll
    for (int off = 1; off < MASK_WORDS; off <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off) {
            inc += up;
        }
    }
    int base = inc - cnt;
    while (w != 0u) {
        const int bit = __ffs(w) - 1;
        experts[base++] = (uint16_t) (lane * 32 + bit);
        w &= w - 1u;
    }
    const int n_unique = __shfl_sync(0xFFFFFFFFu, inc, MASK_WORDS - 1);
    __syncwarp();
    if (lane != 0 || n_unique <= 0) {
        return;
    }
    const int total_tiles = n_unique * n_row_tiles;
    const int t_begin     = (int) (((int64_t) total_tiles * blockIdx.x) / gridDim.x);
    const int t_end       = (int) (((int64_t) total_tiles * (blockIdx.x + 1)) / gridDim.x);
    const int t_lim       = min(t_end, t_begin + max_tiles_per_cta);
    for (int t = t_begin; t < t_lim; ++t) {
        const int u  = t / n_row_tiles;
        const int rt = t % n_row_tiles;
        const int e  = (int) experts[u];
        const int y0 = (int) ((int64_t) e * expert_chunks + (int64_t) rt * box_rows);
        mmq_tma_prefetch_tile(map, 0, y0);
        if (paired_halves) {
            mmq_tma_prefetch_tile(map, 0, (int) ((int64_t) y0 + half_chunks));
        }
    }
}

// Weight stream is read once a step: evict_first, matching the fork's other TMA weight loads.
static __device__ __forceinline__ uint64_t mmq_tma_evict_first() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}
#endif // __CUDA_ARCH__ == BLACKWELL

// The src1 fragments of a lane for one unit of 256 values, as quantize.cuh lays them out (ggml_cuda_mul_mat_q_few).
static constexpr int MMQ_TMA_TOKEN_D4_INT4 = 16 + 2; // 256 int8s (16 int4) + 8 float scales (2 int4)

// Conflict-free SMEM bijection [0..7] x [0..15] -> [0..127] (and [0..3] x [0..15] -> [0..63]).
static __device__ __forceinline__ int mmq_tma_smem_pos8(const int col, const int row) {
    const int p = col >> 1;
    return (p << 5) | ((((col & 1) << 4) | row) ^ (p << 3));
}

struct alignas(16) mmq_tma_bank_group {
    int32_t  expert;
    int32_t  bonus_local;
    int32_t  ncols;
    int32_t  base_slot0;
    int32_t  bonus_slot0;
    int32_t  bonus_pair;
    uint32_t tok_lo;
    uint32_t tok_hi;
};
static_assert(sizeof(mmq_tma_bank_group) == 32, "mmq_tma_bank_group must be 32 bytes");

static __device__ __forceinline__ int mmq_tma_group_tok(const mmq_tma_bank_group & grp, const int col) {
    const uint32_t w = (col & 4) ? grp.tok_hi : grp.tok_lo;
    return (int) ((w >> ((col & 3) * 8)) & 0xFFu);
}

struct mmq_tma_y_frag {
    int4 qs[4];
    int4 ds[4];
};

static __device__ __forceinline__ void mmq_tma_load_y(mmq_tma_y_frag & yf, const int4 * y) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yf.qs[j] = y[j*WARP_SIZE + threadIdx.x];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yf.ds[j] = y[4*WARP_SIZE + 4*(threadIdx.x % 4) + j];
    }
}

static __device__ __forceinline__ void mmq_tma_load_y_cols(mmq_tma_y_frag & yf, const int4 * y, const int ncols) {
    const int g = threadIdx.x >> 2;
    const int t = threadIdx.x & 3;
    if (g < ncols) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            yf.qs[j] = y[j*WARP_SIZE + threadIdx.x];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            yf.qs[j] = make_int4(0, 0, 0, 0);
        }
    }
    if (2*t < ncols) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            yf.ds[j] = y[4*WARP_SIZE + 4*t + j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            yf.ds[j] = make_int4(0, 0, 0, 0);
        }
    }
}

static __device__ __forceinline__ void mmq_tma_load_y_token_d4(
        mmq_tma_y_frag & yf, const int4 * q8_tokens, const mmq_tma_bank_group & grp, const int unit) {
    const int ncols = grp.ncols;
    const int g     = threadIdx.x >> 2;
    const int t     = threadIdx.x & 3;
    if (g < ncols) {
        const int tok_g = mmq_tma_group_tok(grp, g);
        const int4 * qu = q8_tokens + (int64_t(tok_g)*MMQ_TMA_UNITS + unit)*MMQ_TMA_TOKEN_D4_INT4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            yf.qs[j] = qu[j*4 + t];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            yf.qs[j] = make_int4(0, 0, 0, 0);
        }
    }
    float4 d0_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 d0_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 d1_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 d1_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int c0 = 2*t;
    const int c1 = 2*t + 1;
    if (c0 < ncols) {
        const int tok0 = mmq_tma_group_tok(grp, c0);
        const float4 * du0 = reinterpret_cast<const float4 *>(
            q8_tokens + (int64_t(tok0)*MMQ_TMA_UNITS + unit)*MMQ_TMA_TOKEN_D4_INT4 + 16);
        d0_lo = du0[0];
        d0_hi = du0[1];
    }
    if (c1 < ncols) {
        const int tok1 = mmq_tma_group_tok(grp, c1);
        const float4 * du1 = reinterpret_cast<const float4 *>(
            q8_tokens + (int64_t(tok1)*MMQ_TMA_UNITS + unit)*MMQ_TMA_TOKEN_D4_INT4 + 16);
        d1_lo = du1[0];
        d1_hi = du1[1];
    }
    *reinterpret_cast<float4 *>(&yf.ds[0]) = make_float4(d0_lo.x, d1_lo.x, d0_lo.y, d1_lo.y);
    *reinterpret_cast<float4 *>(&yf.ds[1]) = make_float4(d0_lo.z, d1_lo.z, d0_lo.w, d1_lo.w);
    *reinterpret_cast<float4 *>(&yf.ds[2]) = make_float4(d0_hi.x, d1_hi.x, d0_hi.y, d1_hi.y);
    *reinterpret_cast<float4 *>(&yf.ds[3]) = make_float4(d0_hi.z, d1_hi.z, d0_hi.w, d1_hi.w);
}

static __device__ __forceinline__ int2 mmq_tma_get_b(const mmq_tma_y_frag & yf, const int s) {
    const int4 q = yf.qs[s/2];
    return s % 2 == 0 ? make_int2(q.x, q.y) : make_int2(q.z, q.w);
}

// Q3_K quantizes its activations with one scale a sub-block (MMQ_Q8_1_DS_LAYOUT_D4).
static __device__ __forceinline__ float2 mmq_tma_get_d(const mmq_tma_y_frag & yf, const int s) {
    const float * d = (const float *) &yf.ds[s/2];
    return make_float2(d[2*(s % 2) + 0], d[2*(s % 2) + 1]);
}

// Q4_K and Q5_K use MMQ_Q8_1_DS_LAYOUT_DS4 (half2 {d, sum} per sub-block).
static __device__ __forceinline__ float2 mmq_tma_get_d_ds4(const mmq_tma_y_frag & yf, const int s) {
    const half2 * ds = (const half2 *) &yf.ds[s/2];
    return make_float2(__low2float(ds[2*(s % 2) + 0]), __low2float(ds[2*(s % 2) + 1]));
}

static __device__ __forceinline__ float2 mmq_tma_get_sum_ds4(const mmq_tma_y_frag & yf, const int s) {
    const half2 * ds = (const half2 *) &yf.ds[s/2];
    return make_float2(__high2float(ds[2*(s % 2) + 0]), __high2float(ds[2*(s % 2) + 1]));
}

static __device__ __forceinline__ tile<16, 8, int> mmq_tma_mma(const int (&lo)[2], const int (&hi)[2], const int2 b) {
    tile<16, 8, int> A;
    A.x[0] = lo[0];
    A.x[1] = lo[1];
    A.x[2] = hi[0];
    A.x[3] = hi[1];
    tile<8, 8, int> B;
    B.x[0] = b.x;
    B.x[1] = b.y;
    tile<16, 8, int> C;
    mma(C, A, B);
    return C;
}

// C.x[0], C.x[1]: row g, columns 2t and 2t+1. C.x[2], C.x[3]: row g+8.
static __device__ __forceinline__ tile<16, 8, int> mmq_tma_mma_k16(const int (&a)[2], const int b) {
    tile<16, 4, int> A;
    A.x[0] = a[0];
    A.x[1] = a[1];
    tile<8, 4, int> B;
    B.x[0] = b;
    tile<16, 8, int> C;
    mma(C, A, B);
    return C;
}

// One k=16 MMA a half of sub-block s, the int8 scales of the halves are bytes 0 and 1 of sc[r].
template <int NCOLS_MAX = 8>
static __device__ __forceinline__ void mmq_tma_mma_k16_add(
        const int (&lo)[2], const int (&hi)[2], const int (&sc)[2], const mmq_tma_y_frag & yf, const int s, float (&sum_d)[4]) {
    const int sc_lo[2] = {(int8_t) sc[0], (int8_t) sc[1]};
    const int sc_hi[2] = {(int8_t) (sc[0] >> 8), (int8_t) (sc[1] >> 8)};

    const int2 b = mmq_tma_get_b(yf, s);
    const tile<16, 8, int> C_lo = mmq_tma_mma_k16(lo, b.x);
    const tile<16, 8, int> C_hi = mmq_tma_mma_k16(hi, b.y);

    const float2 d = mmq_tma_get_d(yf, s);
    sum_d[0] += d.x * float(C_lo.x[0]*sc_lo[0] + C_hi.x[0]*sc_hi[0]);
    sum_d[2] += d.x * float(C_lo.x[2]*sc_lo[1] + C_hi.x[2]*sc_hi[1]);
    if constexpr (NCOLS_MAX > 1) {
        sum_d[1] += d.y * float(C_lo.x[1]*sc_lo[0] + C_hi.x[1]*sc_hi[0]);
        sum_d[3] += d.y * float(C_lo.x[3]*sc_lo[1] + C_hi.x[3]*sc_hi[1]);
    }
}

template <int NCOLS_MAX = 8>
static __device__ __forceinline__ void mmq_tma_add_scaled(float (&sum)[4], const float (&d)[2], const float (&sum_d)[4]) {
    sum[0] += d[0]*sum_d[0];
    sum[2] += d[1]*sum_d[2];
    if constexpr (NCOLS_MAX > 1) {
        sum[1] += d[0]*sum_d[1];
        sum[3] += d[1]*sum_d[3];
    }
}

// The 6-bit scales 4*ksc .. 4*ksc + 3 of a q3_K block, minus 32, as int8 (ggml_cuda_mmq_load_tiles_q3_K's unpack).
static __device__ __forceinline__ int mmq_tma_unpack_scales_q3_K(const uint8_t * scales, const int ksc) {
    const int sc_low  = (get_int_b2(scales, ksc % 2) >> (4 * (ksc / 2))) & 0x0F0F0F0F;
    const int sc_high = ((get_int_b2(scales, 2) >> (2 * ksc)) << 4) & 0x30303030;
    return __vsub4(sc_low | sc_high, 0x20202020);
}

// One unit of 256 values of the 16 rows of a warp: x[0] and x[1] are the rows g and g+8 of lane (g, t).
template <int NCOLS_MAX = 8>
static __device__ __forceinline__ void mmq_tma_vec_dot_q3_K(const char * const (&x)[2], const mmq_tma_y_frag & yf, float (&sum)[4]) {
    const int t = threadIdx.x % 4;

    int   hm[2][2];
    int   sc[2][4]; // the 16 scales of a row as int8, minus 32
    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_q3_K * bx = (const block_q3_K *) x[r];
        hm[r][0] = ~get_int_b2(bx->hmask,      t); // a set bit means that 4 is subtracted
        hm[r][1] = ~get_int_b2(bx->hmask + 16, t);
#pragma unroll
        for (int ksc = 0; ksc < 4; ++ksc) {
            sc[r][ksc] = mmq_tma_unpack_scales_q3_K(bx->scales, ksc);
        }
        d[r] = __half2float(bx->d);
    }

    float sum_d[4] = {0.0f};
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        int qs[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q3_K * bx = (const block_q3_K *) x[r];
            qs[r][0] = get_int_b2(bx->qs + 32*n,      t);
            qs[r][1] = get_int_b2(bx->qs + 32*n + 16, t);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = 4*n + j;
            int lo[2];
            int hi[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                lo[r] = __vsub4((qs[r][0] >> (2*j)) & 0x03030303, ((hm[r][0] >> s) & 0x01010101) << 2);
                hi[r] = __vsub4((qs[r][1] >> (2*j)) & 0x03030303, ((hm[r][1] >> s) & 0x01010101) << 2);
            }
            const int sc_s[2] = {sc[0][s/2] >> (16*(s % 2)), sc[1][s/2] >> (16*(s % 2))}; // scales 2s and 2s+1
            mmq_tma_mma_k16_add<NCOLS_MAX>(lo, hi, sc_s, yf, s, sum_d);
        }
    }
    mmq_tma_add_scaled<NCOLS_MAX>(sum, d, sum_d);
}

// One 256-value unit of 16 Q4_K or Q5_K rows, matching mmq_few_vec_dot_q45_K<type, 1>.
template <ggml_type type, int NCOLS_MAX = 8>
static __device__ __forceinline__ void mmq_tma_vec_dot_q45_K(const char * const (&x)[2], const mmq_tma_y_frag & yf, float (&sum)[4]) {
    using block_t = std::conditional_t<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
    const int t = threadIdx.x % 4;

    int   qs[2][4][2];
    [[maybe_unused]] int qh[2][2];
    int   sc[2][2];
    int   mn[2][2];
    float d[2];
    float dmin[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_t * bx = (const block_t *) x[r];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qs[r][j][0] = get_int_b4(bx->qs + 32*j,      t);
            qs[r][j][1] = get_int_b4(bx->qs + 32*j + 16, t);
        }
        if constexpr (type == GGML_TYPE_Q5_K) {
            qh[r][0] = get_int_b4(bx->qh,      t);
            qh[r][1] = get_int_b4(bx->qh + 16, t);
        }
        const int4 hdr = *(const int4 *) bx;
        const int scales[3] = {hdr.y, hdr.z, hdr.w};
        sc[r][0] = unpack_scales_q45_K(scales, 0);
        sc[r][1] = unpack_scales_q45_K(scales, 1);
        mn[r][0] = unpack_scales_q45_K(scales, 2);
        mn[r][1] = unpack_scales_q45_K(scales, 3);
        const float2 dm = __half22float2(bx->dm);
        d[r]    = dm.x;
        dmin[r] = dm.y;
    }

    float sum_d[4] = {0.0f};
    float sum_m[4] = {0.0f};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int j     = s/2;
        const int shift = 4*(s % 2);
        int lo[2];
        int hi[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            lo[r] = (qs[r][j][0] >> shift) & 0x0F0F0F0F;
            hi[r] = (qs[r][j][1] >> shift) & 0x0F0F0F0F;
            if constexpr (type == GGML_TYPE_Q5_K) {
                lo[r] |= ((qh[r][0] >> s) & 0x01010101) << 4;
                hi[r] |= ((qh[r][1] >> s) & 0x01010101) << 4;
            }
        }
        const int   ls[2] = {(sc[0][s/4] >> (8*(s % 4))) & 0xFF, (sc[1][s/4] >> (8*(s % 4))) & 0xFF};
        const float m0    = (mn[0][s/4] >> (8*(s % 4))) & 0xFF;
        const float m1    = (mn[1][s/4] >> (8*(s % 4))) & 0xFF;
        const tile<16, 8, int> C = mmq_tma_mma(lo, hi, mmq_tma_get_b(yf, s));
        const float2 dy = mmq_tma_get_d_ds4(yf, s);
        const float2 sm = mmq_tma_get_sum_ds4(yf, s);
        sum_d[0] += dy.x * float(C.x[0]*ls[0]);
        sum_d[2] += dy.x * float(C.x[2]*ls[1]);
        sum_m[0] += m0 * sm.x;
        sum_m[2] += m1 * sm.x;
        if constexpr (NCOLS_MAX > 1) {
            sum_d[1] += dy.y * float(C.x[1]*ls[0]);
            sum_d[3] += dy.y * float(C.x[3]*ls[1]);
            sum_m[1] += m0 * sm.y;
            sum_m[3] += m1 * sm.y;
        }
    }
    sum[0] += d[0]*sum_d[0] - dmin[0]*sum_m[0];
    sum[2] += d[1]*sum_d[2] - dmin[1]*sum_m[2];
    if constexpr (NCOLS_MAX > 1) {
        sum[1] += d[0]*sum_d[1] - dmin[0]*sum_m[1];
        sum[3] += d[1]*sum_d[3] - dmin[1]*sum_m[3];
    }
}

struct mmq_tma_warm_args {
    const int32_t * ids               = nullptr;
    int             nentries          = 0;
    int             n_used            = 0;
    int             ids_stride        = 0;
    int             n_experts         = 0;
    int             max_tiles_per_cta = 0;
    unsigned int *  l2_issue_stop     = nullptr;
};

static int mmq_tma_prewait_tiles_per_cta(const int device, const int grid_x, const int tile_step_bytes,
                                         const bool ids_ready, const int n_experts) {
    if (!ids_ready || grid_x <= 0 || tile_step_bytes <= 0 || n_experts <= 0 || n_experts > 512) {
        return 0;
    }
    if (!ggml_env_switch("GGML_CUDA_L2_EXPERT_WARM")) {
        return 0;
    }
    const double dose_mib = ggml_env_float("GGML_CUDA_L2_EXPERT_WARM_MIB");
    if (dose_mib <= 0.0) {
        return 0;
    }
    const int64_t k_blocks = ggml_env_int("GGML_CUDA_L2_WARM_K_BLOCKS");
    if (k_blocks > 0) {
        return (int) k_blocks;
    }
    const auto & dev      = ggml_cuda_info().devices[device];
    const double l2_frac  = ggml_env_float("GGML_CUDA_L2_ISSUE_L2_FRAC");
    const int64_t l2_cap  = dev.l2_bytes > 0 ? (int64_t) (l2_frac * (double) dev.l2_bytes) : (int64_t) (dose_mib * 1024.0 * 1024.0);
    const int64_t cap_b   = std::min<int64_t>(l2_cap, (int64_t) (dose_mib * 1024.0 * 1024.0));
    const int total_tiles = (int) (cap_b / tile_step_bytes);
    return std::max(1, total_tiles / grid_x);
}

// Persistent 2-slot double-buffered Q3_K TMA kernel (9 balanced warps x 2 units = 18 units).
static __global__ __launch_bounds__(MMQ_TMA_Q3K_NWARPS*WARP_SIZE, 1)
void mul_mat_q_tma_q3_K(const __grid_constant__ CUtensorMap map, const int4 * y, float * dst,
                        const int nrows_x, const int64_t expert_chunks, const int ncols_dst,
                        const int stride_col_dst, const int64_t stride_channel_dst,
                        const int * pairs, const int * npairs_ptr, const mmq_tma_warm_args warm,
                        const bool narrow_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_BLACKWELL
    constexpr int NWARPS = MMQ_TMA_Q3K_NWARPS;
    constexpr int REDUCE_FLOATS = NWARPS*4*WARP_SIZE;

    extern __shared__ __align__(128) char s_dyn[];
    char *     s_buf0   = s_dyn;
    char *     s_buf1   = s_dyn + MMQ_TMA_TILE_STRIDE;
    uint64_t * bar      = reinterpret_cast<uint64_t *>(s_dyn + 2*MMQ_TMA_TILE_STRIDE);
    float *    buf_sum0 = reinterpret_cast<float *>(bar + 2);
    float *    buf_sum1 = buf_sum0 + REDUCE_FLOATS;

    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid  = warp*WARP_SIZE + lane;

    if (warm.max_tiles_per_cta > 0) {
        mmq_tma_prewait_warm(s_dyn, &map, warm.ids, warm.nentries, warm.n_used, warm.ids_stride,
            warm.n_experts, nrows_x / MMQ_TMA_TILE_ROWS, expert_chunks, 0, MMQ_TMA_BOX, false, warm.max_tiles_per_cta);
    }

    ggml_cuda_pdl_sync();

    if (warm.l2_issue_stop != nullptr && blockIdx.x == 0 && tid == 0) {
        atomicAdd(warm.l2_issue_stop, 1u);
    }

    const int npairs      = *npairs_ptr;
    const int n_row_tiles = nrows_x / MMQ_TMA_TILE_ROWS;
    const int total_tiles = npairs * n_row_tiles;
    const int t_begin     = (int) ((int64_t(total_tiles) * blockIdx.x) / gridDim.x);
    const int t_end       = (int) ((int64_t(total_tiles) * (blockIdx.x + 1)) / gridDim.x);
    if (t_begin >= t_end) {
        ggml_cuda_pdl_lc();
        return;
    }

    const uint64_t policy = mmq_tma_evict_first();
    if (tid == 0) {
        mmq_tma_mbar_init(&bar[0]);
        mmq_tma_mbar_init(&bar[1]);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (tid == 0) {
        const int p0  = t_begin / n_row_tiles;
        const int rt0 = t_begin % n_row_tiles;
        const int e0  = pairs[p0*MMQ_FEW_PAIR_INTS];
        mmq_tma_mbar_expect(&bar[0], MMQ_TMA_TILE_BYTES);
        const int chunk0 = (int) (int64_t(e0)*expert_chunks + int64_t(rt0)*MMQ_TMA_BOX);
        mmq_tma_load(s_buf0, &map, 0, chunk0, &bar[0], policy);
    }
    __syncthreads();

    uint32_t par0 = 0;
    uint32_t par1 = 0;
    int cur = 0;
    int cached_p = -1;
    mmq_tma_y_frag yf0, yf1;
    for (int t = t_begin; t < t_end; ++t) {
        if (tid == 0 && t + 1 < t_end) {
            const int pn  = (t + 1) / n_row_tiles;
            const int rtn = (t + 1) % n_row_tiles;
            const int en  = pairs[pn*MMQ_FEW_PAIR_INTS];
            const int chunk_n = (int) (int64_t(en)*expert_chunks + int64_t(rtn)*MMQ_TMA_BOX);
            uint64_t * bar_nxt = cur == 0 ? &bar[1] : &bar[0];
            char *     s_nxt   = cur == 0 ? s_buf1 : s_buf0;
            mmq_tma_mbar_expect(bar_nxt, MMQ_TMA_TILE_BYTES);
            mmq_tma_load(s_nxt, &map, 0, chunk_n, bar_nxt, policy);
        }

        const int p    = t / n_row_tiles;
        const int rt   = t % n_row_tiles;
        const int row0 = rt*MMQ_TMA_TILE_ROWS;
        const int * pair = pairs + p*MMQ_FEW_PAIR_INTS;
        const int ncols  = pair[1];
        if (p != cached_p) {
            const int4 * y_pair = y + int64_t(p)*MMQ_TMA_UNITS*MMQ_FEW_Q8_1_INT4;
            if (narrow_tiles) {
                mmq_tma_load_y_cols(yf0, y_pair + warp*MMQ_FEW_Q8_1_INT4, ncols);
                mmq_tma_load_y_cols(yf1, y_pair + (warp + NWARPS)*MMQ_FEW_Q8_1_INT4, ncols);
            } else {
                mmq_tma_load_y(yf0, y_pair + warp*MMQ_FEW_Q8_1_INT4);
                mmq_tma_load_y(yf1, y_pair + (warp + NWARPS)*MMQ_FEW_Q8_1_INT4);
            }
            cached_p = p;
        }

        if (cur == 0) {
            mmq_tma_mbar_wait(&bar[0], par0);
            par0 ^= 1;
        } else {
            mmq_tma_mbar_wait(&bar[1], par1);
            par1 ^= 1;
        }

        float sum[4] = {0.0f};
        const char * s_cur = cur == 0 ? s_buf0 : s_buf1;
        {
            const char * const xr0[2] = {
                s_cur + (lane/4 + 0)*MMQ_TMA_ROW_BYTES + warp*MMQ_TMA_UNIT_BYTES,
                s_cur + (lane/4 + 8)*MMQ_TMA_ROW_BYTES + warp*MMQ_TMA_UNIT_BYTES,
            };
            const char * const xr1[2] = {
                s_cur + (lane/4 + 0)*MMQ_TMA_ROW_BYTES + (warp + NWARPS)*MMQ_TMA_UNIT_BYTES,
                s_cur + (lane/4 + 8)*MMQ_TMA_ROW_BYTES + (warp + NWARPS)*MMQ_TMA_UNIT_BYTES,
            };
            if (narrow_tiles && ncols == 1) {
                mmq_tma_vec_dot_q3_K<1>(xr0, yf0, sum);
                mmq_tma_vec_dot_q3_K<1>(xr1, yf1, sum);
            } else {
                mmq_tma_vec_dot_q3_K<8>(xr0, yf0, sum);
                mmq_tma_vec_dot_q3_K<8>(xr1, yf1, sum);
            }
        }

        float * buf_sum = cur == 0 ? buf_sum0 : buf_sum1;
        if (narrow_tiles) {
            const int g = lane >> 2;
            const int t_sub = lane & 3;
            if (2*t_sub < ncols) {
                float * bw = buf_sum + warp*128;
                bw[mmq_tma_smem_pos8(2*t_sub + 0, g + 0)] = sum[0];
                bw[mmq_tma_smem_pos8(2*t_sub + 0, g + 8)] = sum[2];
                if (2*t_sub + 1 < ncols) {
                    bw[mmq_tma_smem_pos8(2*t_sub + 1, g + 0)] = sum[1];
                    bw[mmq_tma_smem_pos8(2*t_sub + 1, g + 8)] = sum[3];
                }
            }
            __syncthreads();

            if (2*warp < ncols) {
                const int col = 2*warp + (lane >> 4);
                const int row = lane & 15;
                if (col < ncols && row0 + row < nrows_x) {
                    const int pos = (warp << 5) | (lane ^ (warp << 3));
                    float acc = buf_sum[pos];
#pragma unroll
                    for (int w = 1; w < NWARPS; ++w) {
                        acc += buf_sum[w*128 + pos];
                    }
                    const int e = pair[2 + col];
                    dst[int64_t(e / ncols_dst)*stride_channel_dst + int64_t(e % ncols_dst)*stride_col_dst + row0 + row] = acc;
                }
            }
        } else {
            if (warp > 0) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    buf_sum[((warp - 1)*4 + i)*WARP_SIZE + lane] = sum[i];
                }
            }
            __syncthreads();

            if (warp == 0) {
#pragma unroll
                for (int w = 0; w < NWARPS - 1; ++w) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sum[i] += buf_sum[(w*4 + i)*WARP_SIZE + lane];
                    }
                }
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int i = row0 + tile<16, 8, int>::get_i(l);
                    const int j = tile<16, 8, int>::get_j(l);
                    if (i < nrows_x && j < ncols) {
                        const int e = pair[2 + j];
                        dst[int64_t(e / ncols_dst)*stride_channel_dst + int64_t(e % ncols_dst)*stride_col_dst + i] = sum[l];
                    }
                }
            }
        }
        cur ^= 1;
    }

    ggml_cuda_pdl_lc();
#else
    GGML_UNUSED_VARS(map, y, dst, nrows_x, expert_chunks, ncols_dst, stride_col_dst, stride_channel_dst,
        pairs, npairs_ptr, warm, narrow_tiles);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_BLACKWELL
}

// Persistent 2-slot alternating gate/up Q3_K + SITU kernel: overlaps every up TMA load with SITU writeback + gate compute
// and every next-tile gate TMA load with up compute. Bit-identical to mul_mat_q_tma_q3_K + SITU.
static __global__ __launch_bounds__(MMQ_TMA_Q3K_NWARPS*WARP_SIZE, 1)
void mul_mat_q_tma_q3_K_gate_up_situ(
        const __grid_constant__ CUtensorMap map, const int4 * y, float * dst,
        const int n_ff, const int64_t expert_chunks, const int64_t half_chunks,
        const int ncols_dst, const int stride_col_dst, const int64_t stride_channel_dst,
        const int * pairs, const int * npairs_ptr, const float beta, const float lb,
        const mmq_tma_warm_args warm, const bool narrow_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_BLACKWELL
    constexpr int NWARPS = MMQ_TMA_Q3K_NWARPS;
    constexpr int REDUCE_FLOATS = NWARPS*4*WARP_SIZE;

    extern __shared__ __align__(128) char s_dyn[];
    char *     s_gate   = s_dyn;
    char *     s_up     = s_dyn + MMQ_TMA_TILE_STRIDE;
    uint64_t * bar      = reinterpret_cast<uint64_t *>(s_dyn + 2*MMQ_TMA_TILE_STRIDE);
    float *    buf_gate = reinterpret_cast<float *>(bar + 2);
    float *    buf_up   = buf_gate + REDUCE_FLOATS;

    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid  = warp*WARP_SIZE + lane;

    if (warm.max_tiles_per_cta > 0) {
        mmq_tma_prewait_warm(s_dyn, &map, warm.ids, warm.nentries, warm.n_used, warm.ids_stride,
            warm.n_experts, n_ff / MMQ_TMA_TILE_ROWS, expert_chunks, half_chunks, MMQ_TMA_BOX, true, warm.max_tiles_per_cta);
    }

    ggml_cuda_pdl_sync();

    if (warm.l2_issue_stop != nullptr && blockIdx.x == 0 && tid == 0) {
        atomicAdd(warm.l2_issue_stop, 1u);
    }

    const int npairs      = *npairs_ptr;
    const int n_row_tiles = n_ff / MMQ_TMA_TILE_ROWS;
    const int total_tiles = npairs * n_row_tiles;
    const int t_begin     = (int) ((int64_t(total_tiles) * blockIdx.x) / gridDim.x);
    const int t_end       = (int) ((int64_t(total_tiles) * (blockIdx.x + 1)) / gridDim.x);
    if (t_begin >= t_end) {
        ggml_cuda_pdl_lc();
        return;
    }

    const uint64_t policy = mmq_tma_evict_first();
    if (tid == 0) {
        mmq_tma_mbar_init(&bar[0]);
        mmq_tma_mbar_init(&bar[1]);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (tid == 0) {
        const int p0  = t_begin / n_row_tiles;
        const int rt0 = t_begin % n_row_tiles;
        const int e0  = pairs[p0*MMQ_FEW_PAIR_INTS];
        const int chunk_g0 = (int) (int64_t(e0)*expert_chunks + int64_t(rt0)*MMQ_TMA_BOX);
        mmq_tma_mbar_expect(&bar[0], MMQ_TMA_TILE_BYTES);
        mmq_tma_load(s_gate, &map, 0, chunk_g0, &bar[0], policy);
        mmq_tma_mbar_expect(&bar[1], MMQ_TMA_TILE_BYTES);
        mmq_tma_load(s_up, &map, 0, chunk_g0 + (int) half_chunks, &bar[1], policy);
    }
    __syncthreads();

    uint32_t p0 = 0;
    uint32_t p1 = 0;
    int cached_p = -1;
    mmq_tma_y_frag yf0, yf1;
    for (int t = t_begin; t < t_end; ++t) {
        const int p    = t / n_row_tiles;
        const int rt   = t % n_row_tiles;
        const int row0 = rt*MMQ_TMA_TILE_ROWS;
        const int * pair = pairs + p*MMQ_FEW_PAIR_INTS;
        const int ncols  = pair[1];

        if (p != cached_p) {
            const int4 * y_pair = y + int64_t(p)*MMQ_TMA_UNITS*MMQ_FEW_Q8_1_INT4;
            if (narrow_tiles) {
                mmq_tma_load_y_cols(yf0, y_pair + warp*MMQ_FEW_Q8_1_INT4, ncols);
                mmq_tma_load_y_cols(yf1, y_pair + (warp + NWARPS)*MMQ_FEW_Q8_1_INT4, ncols);
            } else {
                mmq_tma_load_y(yf0, y_pair + warp*MMQ_FEW_Q8_1_INT4);
                mmq_tma_load_y(yf1, y_pair + (warp + NWARPS)*MMQ_FEW_Q8_1_INT4);
            }
            cached_p = p;
        }

        mmq_tma_mbar_wait(&bar[0], p0);
        p0 ^= 1;

        float sum_g[4] = {0.0f};
        {
            const char * const xg0[2] = {
                s_gate + (lane/4 + 0)*MMQ_TMA_ROW_BYTES + warp*MMQ_TMA_UNIT_BYTES,
                s_gate + (lane/4 + 8)*MMQ_TMA_ROW_BYTES + warp*MMQ_TMA_UNIT_BYTES,
            };
            const char * const xg1[2] = {
                s_gate + (lane/4 + 0)*MMQ_TMA_ROW_BYTES + (warp + NWARPS)*MMQ_TMA_UNIT_BYTES,
                s_gate + (lane/4 + 8)*MMQ_TMA_ROW_BYTES + (warp + NWARPS)*MMQ_TMA_UNIT_BYTES,
            };
            if (narrow_tiles && ncols == 1) {
                mmq_tma_vec_dot_q3_K<1>(xg0, yf0, sum_g);
                mmq_tma_vec_dot_q3_K<1>(xg1, yf1, sum_g);
            } else {
                mmq_tma_vec_dot_q3_K<8>(xg0, yf0, sum_g);
                mmq_tma_vec_dot_q3_K<8>(xg1, yf1, sum_g);
            }
        }
        // Release s_gate and ensure prior iter's reduction finished reading buf_gate/buf_up.
        __syncthreads();

        if (tid == 0 && t + 1 < t_end) {
            const int pn  = (t + 1) / n_row_tiles;
            const int rtn = (t + 1) % n_row_tiles;
            const int en  = pairs[pn*MMQ_FEW_PAIR_INTS];
            mmq_tma_mbar_expect(&bar[0], MMQ_TMA_TILE_BYTES);
            const int chunk_gn = (int) (int64_t(en)*expert_chunks + int64_t(rtn)*MMQ_TMA_BOX);
            mmq_tma_load(s_gate, &map, 0, chunk_gn, &bar[0], policy);
        }

        mmq_tma_mbar_wait(&bar[1], p1);
        p1 ^= 1;

        float sum_u[4] = {0.0f};
        {
            const char * const xu0[2] = {
                s_up + (lane/4 + 0)*MMQ_TMA_ROW_BYTES + warp*MMQ_TMA_UNIT_BYTES,
                s_up + (lane/4 + 8)*MMQ_TMA_ROW_BYTES + warp*MMQ_TMA_UNIT_BYTES,
            };
            const char * const xu1[2] = {
                s_up + (lane/4 + 0)*MMQ_TMA_ROW_BYTES + (warp + NWARPS)*MMQ_TMA_UNIT_BYTES,
                s_up + (lane/4 + 8)*MMQ_TMA_ROW_BYTES + (warp + NWARPS)*MMQ_TMA_UNIT_BYTES,
            };
            if (narrow_tiles && ncols == 1) {
                mmq_tma_vec_dot_q3_K<1>(xu0, yf0, sum_u);
                mmq_tma_vec_dot_q3_K<1>(xu1, yf1, sum_u);
            } else {
                mmq_tma_vec_dot_q3_K<8>(xu0, yf0, sum_u);
                mmq_tma_vec_dot_q3_K<8>(xu1, yf1, sum_u);
            }
        }

        if (narrow_tiles) {
            const int g = lane >> 2;
            const int t_sub = lane & 3;
            if (2*t_sub < ncols) {
                float * bg = buf_gate + warp*128;
                float * bu = buf_up   + warp*128;
                const int p00 = mmq_tma_smem_pos8(2*t_sub + 0, g + 0);
                const int p08 = mmq_tma_smem_pos8(2*t_sub + 0, g + 8);
                bg[p00] = sum_g[0];
                bg[p08] = sum_g[2];
                bu[p00] = sum_u[0];
                bu[p08] = sum_u[2];
                if (2*t_sub + 1 < ncols) {
                    const int p10 = mmq_tma_smem_pos8(2*t_sub + 1, g + 0);
                    const int p18 = mmq_tma_smem_pos8(2*t_sub + 1, g + 8);
                    bg[p10] = sum_g[1];
                    bg[p18] = sum_g[3];
                    bu[p10] = sum_u[1];
                    bu[p18] = sum_u[3];
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                buf_gate[(warp*4 + i)*WARP_SIZE + lane] = sum_g[i];
                buf_up[(warp*4 + i)*WARP_SIZE + lane]   = sum_u[i];
            }
        }
        // Release s_up for up(t+1) and publish buf_gate/buf_up.
        __syncthreads();

        if (tid == 0 && t + 1 < t_end) {
            const int pn  = (t + 1) / n_row_tiles;
            const int rtn = (t + 1) % n_row_tiles;
            const int en  = pairs[pn*MMQ_FEW_PAIR_INTS];
            mmq_tma_mbar_expect(&bar[1], MMQ_TMA_TILE_BYTES);
            const int chunk_un = (int) (int64_t(en)*expert_chunks + half_chunks + int64_t(rtn)*MMQ_TMA_BOX);
            mmq_tma_load(s_up, &map, 0, chunk_un, &bar[1], policy);
        }

        if (narrow_tiles) {
            if (2*warp < ncols) {
                const int col = 2*warp + (lane >> 4);
                const int row = lane & 15;
                if (col < ncols && row0 + row < n_ff) {
                    const int pos = (warp << 5) | (lane ^ (warp << 3));
                    float g = buf_gate[pos];
                    float u = buf_up[pos];
#pragma unroll
                    for (int w = 1; w < NWARPS; ++w) {
                        g += buf_gate[w*128 + pos];
                        u += buf_up[w*128 + pos];
                    }
                    const int e = pair[2 + col];
                    dst[int64_t(e / ncols_dst)*stride_channel_dst + int64_t(e % ncols_dst)*stride_col_dst + row0 + row] =
                        ggml_cuda_op_situ_single(g, u, beta, lb);
                }
            }
        } else if (warp < 4) {
            const int l = warp;
            float g = buf_gate[l*WARP_SIZE + lane];
            float u = buf_up[l*WARP_SIZE + lane];
#pragma unroll
            for (int w = 1; w < NWARPS; ++w) {
                g += buf_gate[(w*4 + l)*WARP_SIZE + lane];
                u += buf_up[(w*4 + l)*WARP_SIZE + lane];
            }
            const int i = row0 + tile<16, 8, int>::get_i(l);
            const int j = tile<16, 8, int>::get_j(l);
            if (i < n_ff && j < ncols) {
                const int e = pair[2 + j];
                dst[int64_t(e / ncols_dst)*stride_channel_dst + int64_t(e % ncols_dst)*stride_col_dst + i] =
                    ggml_cuda_op_situ_single(g, u, beta, lb);
            }
        }
    }

    ggml_cuda_pdl_lc();
#else
    GGML_UNUSED_VARS(map, y, dst, n_ff, expert_chunks, half_chunks, ncols_dst, stride_col_dst, stride_channel_dst,
        pairs, npairs_ptr, beta, lb, warm, narrow_tiles);
    NO_DEVICE_CODE;
#endif
}

// Persistent 2-slot double-buffered Q4_K / Q5_K TMA kernel for any 16-byte-aligned K = nunits * 256.
template <ggml_type type, int NWARPS, int OCC, bool SINGLE_UNIT>
static __global__ __launch_bounds__(NWARPS*WARP_SIZE, OCC)
void mul_mat_q_tma_q45_K(const __grid_constant__ CUtensorMap map, const int4 * y, float * dst,
                         const int nrows_x, const int64_t expert_rows, const int nunits,
                         const int row_bytes, const int tile_bytes, const int tile_stride,
                         const int ncols_dst, const int stride_col_dst, const int64_t stride_channel_dst,
                         const int * pairs, const int * npairs_ptr, const mmq_tma_warm_args warm,
                         const bool narrow_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_BLACKWELL
    constexpr int UNIT_BYTES    = type == GGML_TYPE_Q4_K ? MMQ_TMA_Q4K_UNIT_BYTES : MMQ_TMA_Q5K_UNIT_BYTES;
    constexpr int REDUCE_FLOATS = (NWARPS - 1)*4*WARP_SIZE;

    extern __shared__ __align__(128) char s_dyn[];
    char *     s_buf0   = s_dyn;
    char *     s_buf1   = s_dyn + tile_stride;
    uint64_t * bar      = reinterpret_cast<uint64_t *>(s_dyn + 2*tile_stride);
    float *    buf_sum0 = reinterpret_cast<float *>(bar + 2);
    float *    buf_sum1 = buf_sum0 + REDUCE_FLOATS;

    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid  = warp*WARP_SIZE + lane;

    if (warm.max_tiles_per_cta > 0) {
        mmq_tma_prewait_warm(s_dyn, &map, warm.ids, warm.nentries, warm.n_used, warm.ids_stride,
            warm.n_experts, nrows_x / MMQ_TMA_TILE_ROWS, expert_rows, 0, MMQ_TMA_TILE_ROWS, false, warm.max_tiles_per_cta);
    }

    ggml_cuda_pdl_sync();

    if (warm.l2_issue_stop != nullptr && blockIdx.x == 0 && tid == 0) {
        atomicAdd(warm.l2_issue_stop, 1u);
    }

    const int npairs      = *npairs_ptr;
    const int n_row_tiles = nrows_x / MMQ_TMA_TILE_ROWS;
    const int total_tiles = npairs * n_row_tiles;
    const int t_begin     = (int) ((int64_t(total_tiles) * blockIdx.x) / gridDim.x);
    const int t_end       = (int) ((int64_t(total_tiles) * (blockIdx.x + 1)) / gridDim.x);
    if (t_begin >= t_end) {
        ggml_cuda_pdl_lc();
        return;
    }

    const uint64_t policy = mmq_tma_evict_first();
    if (tid == 0) {
        mmq_tma_mbar_init(&bar[0]);
        mmq_tma_mbar_init(&bar[1]);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (tid == 0) {
        const int p0  = t_begin / n_row_tiles;
        const int rt0 = t_begin % n_row_tiles;
        const int e0  = pairs[p0*MMQ_FEW_PAIR_INTS];
        mmq_tma_mbar_expect(&bar[0], (uint32_t) tile_bytes);
        const int y_row0 = (int) (int64_t(e0)*expert_rows + int64_t(rt0)*MMQ_TMA_TILE_ROWS);
        mmq_tma_load(s_buf0, &map, 0, y_row0, &bar[0], policy);
    }
    __syncthreads();

    uint32_t par0 = 0;
    uint32_t par1 = 0;
    int cur = 0;
    int cached_p = -1;
    mmq_tma_y_frag yf;

    for (int t = t_begin; t < t_end; ++t) {
        if (tid == 0 && t + 1 < t_end) {
            const int pn  = (t + 1) / n_row_tiles;
            const int rtn = (t + 1) % n_row_tiles;
            const int en  = pairs[pn*MMQ_FEW_PAIR_INTS];
            const int y_rown = (int) (int64_t(en)*expert_rows + int64_t(rtn)*MMQ_TMA_TILE_ROWS);
            uint64_t * bar_nxt = cur == 0 ? &bar[1] : &bar[0];
            char *     s_nxt   = cur == 0 ? s_buf1 : s_buf0;
            mmq_tma_mbar_expect(bar_nxt, (uint32_t) tile_bytes);
            mmq_tma_load(s_nxt, &map, 0, y_rown, bar_nxt, policy);
        }

        const int p    = t / n_row_tiles;
        const int rt   = t % n_row_tiles;
        const int row0 = rt*MMQ_TMA_TILE_ROWS;
        const int * pair = pairs + p*MMQ_FEW_PAIR_INTS;
        const int ncols  = pair[1];
        const int4 * y_pair = y + int64_t(p)*nunits*MMQ_FEW_Q8_1_INT4;

        if constexpr (SINGLE_UNIT) {
            if (p != cached_p && warp < nunits) {
                if (narrow_tiles) {
                    mmq_tma_load_y_cols(yf, y_pair + warp*MMQ_FEW_Q8_1_INT4, ncols);
                } else {
                    mmq_tma_load_y(yf, y_pair + warp*MMQ_FEW_Q8_1_INT4);
                }
                cached_p = p;
            }
        } else if (warp < nunits) {
            if (narrow_tiles) {
                mmq_tma_load_y_cols(yf, y_pair + warp*MMQ_FEW_Q8_1_INT4, ncols);
            } else {
                mmq_tma_load_y(yf, y_pair + warp*MMQ_FEW_Q8_1_INT4);
            }
        }

        if (cur == 0) {
            mmq_tma_mbar_wait(&bar[0], par0);
            par0 ^= 1;
        } else {
            mmq_tma_mbar_wait(&bar[1], par1);
            par1 ^= 1;
        }

        float sum[4] = {0.0f};
        const char * s_cur = cur == 0 ? s_buf0 : s_buf1;
        if constexpr (SINGLE_UNIT) {
            if (warp < nunits) {
                const char * const xr[2] = {
                    s_cur + (lane/4 + 0)*row_bytes + warp*UNIT_BYTES,
                    s_cur + (lane/4 + 8)*row_bytes + warp*UNIT_BYTES,
                };
                if (narrow_tiles && ncols == 1) {
                    mmq_tma_vec_dot_q45_K<type, 1>(xr, yf, sum);
                } else {
                    mmq_tma_vec_dot_q45_K<type, 8>(xr, yf, sum);
                }
            }
        } else {
            for (int iu = warp; iu < nunits; iu += NWARPS) {
                if (iu != warp) {
                    if (narrow_tiles) {
                        mmq_tma_load_y_cols(yf, y_pair + iu*MMQ_FEW_Q8_1_INT4, ncols);
                    } else {
                        mmq_tma_load_y(yf, y_pair + iu*MMQ_FEW_Q8_1_INT4);
                    }
                }
                const char * const xr[2] = {
                    s_cur + (lane/4 + 0)*row_bytes + iu*UNIT_BYTES,
                    s_cur + (lane/4 + 8)*row_bytes + iu*UNIT_BYTES,
                };
                if (narrow_tiles && ncols == 1) {
                    mmq_tma_vec_dot_q45_K<type, 1>(xr, yf, sum);
                } else {
                    mmq_tma_vec_dot_q45_K<type, 8>(xr, yf, sum);
                }
            }
        }

        float * buf_sum = cur == 0 ? buf_sum0 : buf_sum1;
        if constexpr (NWARPS >= 2) {
            if (narrow_tiles) {
                const int g     = lane >> 2;
                const int t_sub = lane & 3;
                const int p00   = mmq_tma_smem_pos8(2*t_sub + 0, g + 0);
                const int p08   = mmq_tma_smem_pos8(2*t_sub + 0, g + 8);
                const int p10   = mmq_tma_smem_pos8(2*t_sub + 1, g + 0);
                const int p18   = mmq_tma_smem_pos8(2*t_sub + 1, g + 8);
                if (warp > 0 && 2*t_sub < ncols) {
                    float * bw = buf_sum + (warp - 1)*128;
                    bw[p00] = sum[0];
                    bw[p08] = sum[2];
                    if (2*t_sub + 1 < ncols) {
                        bw[p10] = sum[1];
                        bw[p18] = sum[3];
                    }
                }
                __syncthreads();

                if (warp == 0) {
                    if (2*t_sub < ncols) {
#pragma unroll
                        for (int w = 0; w < NWARPS - 1; ++w) {
                            const float * bw = buf_sum + w*128;
                            sum[0] += bw[p00];
                            sum[2] += bw[p08];
                            if (2*t_sub + 1 < ncols) {
                                sum[1] += bw[p10];
                                sum[3] += bw[p18];
                            }
                        }
                        buf_sum[p00] = sum[0];
                        buf_sum[p08] = sum[2];
                        if (2*t_sub + 1 < ncols) {
                            buf_sum[p10] = sum[1];
                            buf_sum[p18] = sum[3];
                        }
                    }
                    __syncwarp();
                    const int np = (ncols + 1) >> 1;
                    for (int pr = 0; pr < np; ++pr) {
                        const int col = 2*pr + (lane >> 4);
                        const int row = lane & 15;
                        if (col < ncols && row0 + row < nrows_x) {
                            const int pos = (pr << 5) | (lane ^ (pr << 3));
                            const int e   = pair[2 + col];
                            dst[int64_t(e / ncols_dst)*stride_channel_dst + int64_t(e % ncols_dst)*stride_col_dst + row0 + row] =
                                buf_sum[pos];
                        }
                    }
                }
                cur ^= 1;
                continue;
            }
        }

        if (warp > 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                buf_sum[((warp - 1)*4 + i)*WARP_SIZE + lane] = sum[i];
            }
        }
        __syncthreads();

        if (warp == 0) {
#pragma unroll
            for (int w = 0; w < NWARPS - 1; ++w) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum[i] += buf_sum[(w*4 + i)*WARP_SIZE + lane];
                }
            }
            if (narrow_tiles && ncols == 1) {
                if ((lane & 3) == 0) {
                    const int g = lane >> 2;
                    const int e = pair[2];
                    float * dcol = dst + int64_t(e / ncols_dst)*stride_channel_dst + int64_t(e % ncols_dst)*stride_col_dst + row0;
                    if (row0 + g < nrows_x) {
                        dcol[g] = sum[0];
                    }
                    if (row0 + g + 8 < nrows_x) {
                        dcol[g + 8] = sum[2];
                    }
                }
            } else {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int i = row0 + tile<16, 8, int>::get_i(l);
                    const int j = tile<16, 8, int>::get_j(l);
                    if (i < nrows_x && j < ncols) {
                        const int e = pair[2 + j];
                        dst[int64_t(e / ncols_dst)*stride_channel_dst + int64_t(e % ncols_dst)*stride_col_dst + i] = sum[l];
                    }
                }
            }
        }
        cur ^= 1;
    }

    ggml_cuda_pdl_lc();
#else
    GGML_UNUSED_VARS(map, y, dst, nrows_x, expert_rows, nunits, row_bytes, tile_bytes, tile_stride,
        ncols_dst, stride_col_dst, stride_channel_dst, pairs, npairs_ptr, warm, narrow_tiles);
    NO_DEVICE_CODE;
#endif
}

// Map global expert ids to [0, count) or -1: global expert first + expert_stride*l is local l.
static __global__ void mmq_tma_local_ids_kernel(
        const int32_t * GGML_CUDA_RESTRICT global_ids, int32_t * GGML_CUDA_RESTRICT local_ids,
        const int n_entries, const int n_used, const int ids_stride,
        const int32_t first, const int32_t count, const int32_t expert_stride) {
    ggml_cuda_pdl_sync();
    const int entry = (int) (blockIdx.x*blockDim.x + threadIdx.x);
    if (entry >= n_entries) {
        return;
    }
    const int token = entry / n_used;
    const int slot  = entry % n_used;
    const int32_t d = global_ids[token*ids_stride + slot] - first;
    const int32_t l = d / expert_stride;
    local_ids[entry] = d >= 0 && l*expert_stride == d && l < count ? l : -1;
}

// Zero non-owned dst rows after inputs have been staged.
static __global__ void mmq_tma_zero_non_owned_kernel(
        const int32_t * GGML_CUDA_RESTRICT local_ids, float * GGML_CUDA_RESTRICT zero_dst,
        const int n_entries, const int row_elems, const int row_blocks) {
    ggml_cuda_pdl_sync();
    const int entry = (int) (blockIdx.x / row_blocks);
    if (entry >= n_entries || local_ids[entry] >= 0) {
        return;
    }
    const int rb  = (int) (blockIdx.x % row_blocks);
    const int col = rb*blockDim.x + threadIdx.x;
    if (col < row_elems) {
        zero_dst[int64_t(entry)*row_elems + col] = 0.0f;
    }
}

// Deterministic slot-order weighted sum over local expert outputs only (skips non-owned slots without memset).
static __global__ void mmq_tma_weighted_sum_kernel(
        const float * GGML_CUDA_RESTRICT tmp_down, const int32_t * GGML_CUDA_RESTRICT local_ids,
        const float * GGML_CUDA_RESTRICT weights, float * GGML_CUDA_RESTRICT dst,
        const int n_embd, const int n_used, const int dst_col_stride, const int weights_s2) {
    ggml_cuda_pdl_sync();
    const int token = blockIdx.y;
    const int col4  = (blockIdx.x*blockDim.x + threadIdx.x)*4;
    if (col4 >= n_embd) {
        return;
    }
    const int32_t * lids = local_ids + token*n_used;
    const float   * w    = weights   + token*weights_s2;
    const float   * base = tmp_down  + int64_t(token)*n_used*n_embd + col4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < n_used; ++s) {
        const float ws = w[s];
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (lids[s] >= 0) {
            const float4 v = *reinterpret_cast<const float4 *>(base + int64_t(s)*n_embd);
            v0 = v.x; v1 = v.y; v2 = v.z; v3 = v.w;
        }
        if (s == 0) {
            a0 = __fmul_rn(v0, ws);
            a1 = __fmul_rn(v1, ws);
            a2 = __fmul_rn(v2, ws);
            a3 = __fmul_rn(v3, ws);
        } else {
            a0 = __fadd_rn(a0, __fmul_rn(v0, ws));
            a1 = __fadd_rn(a1, __fmul_rn(v1, ws));
            a2 = __fadd_rn(a2, __fmul_rn(v2, ws));
            a3 = __fadd_rn(a3, __fmul_rn(v3, ws));
        }
    }
    *reinterpret_cast<float4 *>(dst + int64_t(token)*dst_col_stride + col4) = make_float4(a0, a1, a2, a3);
}

// Opt in to >48 KiB dynamic SMEM per kernel and device, safe inside CUDA graph capture.
template <typename KernelFn>
static void mmq_tma_ensure_smem(const int device, KernelFn kernel_fn,
        std::atomic<int> (&max_smem)[GGML_CUDA_MAX_DEVICES], const size_t smem_bytes) {
    if (smem_bytes <= 48*1024) {
        return;
    }
    const int need = (int) smem_bytes;
    int prev = max_smem[device].load(std::memory_order_acquire);
    if (need <= prev) {
        return;
    }
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
    CUDA_CHECK(cudaFuncSetAttribute(kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, need));
    CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
    while (need > prev && !max_smem[device].compare_exchange_weak(prev, need, std::memory_order_release)) {
    }
}

template <ggml_type type, int NWARPS, int OCC, bool SINGLE_UNIT>
static void launch_mul_mat_q_tma_q45_K(
        const int device, const CUtensorMap & map, const int4 * y, float * dst,
        const int nrows_x, const int64_t expert_rows, const int nunits, const int row_bytes,
        const int ncols_dst, const int stride_col_dst, const int64_t stride_channel_dst,
        const int * pairs, const int * npairs_ptr, const int npairs_max,
        mmq_tma_warm_args warm, const bool ids_ready, const bool narrow_tiles, cudaStream_t stream) {
    const int tile_bytes  = MMQ_TMA_TILE_ROWS * row_bytes;
    const int tile_stride = ((tile_bytes + 127) / 128) * 128;
    const size_t smem_bytes = (size_t) (2*tile_stride) + 2*sizeof(uint64_t) +
        (size_t) (2*(NWARPS - 1)*4*WARP_SIZE)*sizeof(float);
    static std::atomic<int> max_smem[GGML_CUDA_MAX_DEVICES];
    mmq_tma_ensure_smem(device, mul_mat_q_tma_q45_K<type, NWARPS, OCC, SINGLE_UNIT>, max_smem, smem_bytes);

    const int nsm = ggml_cuda_info().devices[device].nsm;
    const int max_tiles = (nrows_x / MMQ_TMA_TILE_ROWS) * npairs_max;
    const int grid_x = std::max(1, std::min(nsm * OCC, max_tiles));
    warm.max_tiles_per_cta = mmq_tma_prewait_tiles_per_cta(device, grid_x, tile_bytes, ids_ready, warm.n_experts);
    const dim3 grid((unsigned) grid_x, 1, 1);
    const dim3 block(WARP_SIZE, NWARPS, 1);
    const ggml_cuda_kernel_launch_params params(grid, block, smem_bytes, stream);
    ggml_cuda_kernel_launch(mul_mat_q_tma_q45_K<type, NWARPS, OCC, SINGLE_UNIT>, params,
        map, y, dst, nrows_x, expert_rows, nunits, row_bytes, tile_bytes, tile_stride,
        ncols_dst, stride_col_dst, stride_channel_dst, pairs, npairs_ptr, warm, narrow_tiles);
}

// CTAs an sm_120 SM holds by SMEM (100 KiB, 1 KiB reserved a CTA) for one unit a warp.
template <ggml_type type, int NWARPS>
static constexpr int mmq_tma_q45_occ() {
    constexpr int row_bytes   = NWARPS*(type == GGML_TYPE_Q4_K ? MMQ_TMA_Q4K_UNIT_BYTES : MMQ_TMA_Q5K_UNIT_BYTES);
    constexpr int tile_stride = (MMQ_TMA_TILE_ROWS*row_bytes + 127)/128*128;
    constexpr int smem        = 2*tile_stride + 2*(int) sizeof(uint64_t) + 2*(NWARPS - 1)*4*WARP_SIZE*(int) sizeof(float);
    return 100*1024/(smem + 1024);
}

template <ggml_type type>
static void dispatch_mul_mat_q_tma_q45_K(
        const int device, const CUtensorMap & map, const int4 * y, float * dst,
        const int nrows_x, const int64_t expert_rows, const int nunits, const int row_bytes,
        const int ncols_dst, const int stride_col_dst, const int64_t stride_channel_dst,
        const int * pairs, const int * npairs_ptr, const int npairs_max,
        const mmq_tma_warm_args & warm, const bool ids_ready, const bool narrow_tiles, cudaStream_t stream) {
    if (nunits == 9) {
        // 9 warps x 1 unit/warp: 0% warp imbalance, y cached in regs across row tiles of each pair.
        // Two Q4_K CTAs (2 x 49,680 B SMEM) fit one SM; one Q5_K CTA (58,896 B) does.
        constexpr int occ = type == GGML_TYPE_Q4_K ? 2 : 1;
        launch_mul_mat_q_tma_q45_K<type, 9, occ, true>(device, map, y, dst, nrows_x, expert_rows, nunits, row_bytes,
            ncols_dst, stride_col_dst, stride_channel_dst, pairs, npairs_ptr, npairs_max, warm, ids_ready, narrow_tiles, stream);
    } else if (nunits == 6) {
        launch_mul_mat_q_tma_q45_K<type, 6, 2, true>(device, map, y, dst, nrows_x, expert_rows, nunits, row_bytes,
            ncols_dst, stride_col_dst, stride_channel_dst, pairs, npairs_ptr, npairs_max, warm, ids_ready, narrow_tiles, stream);
    } else if (nunits == 4) {
        launch_mul_mat_q_tma_q45_K<type, 4, 2, true>(device, map, y, dst, nrows_x, expert_rows, nunits, row_bytes,
            ncols_dst, stride_col_dst, stride_channel_dst, pairs, npairs_ptr, npairs_max, warm, ids_ready, narrow_tiles, stream);
    } else if (nunits == 3) {
        launch_mul_mat_q_tma_q45_K<type, 3, mmq_tma_q45_occ<type, 3>(), true>(device, map, y, dst, nrows_x, expert_rows,
            nunits, row_bytes, ncols_dst, stride_col_dst, stride_channel_dst, pairs, npairs_ptr, npairs_max, warm, ids_ready, narrow_tiles, stream);
    } else if (nunits == 2) {
        // K=512 bank: Q4_K 10,256 B a CTA (9 an SM), Q5_K 12,304 B (7).
        launch_mul_mat_q_tma_q45_K<type, 2, mmq_tma_q45_occ<type, 2>(), true>(device, map, y, dst, nrows_x, expert_rows,
            nunits, row_bytes, ncols_dst, stride_col_dst, stride_channel_dst, pairs, npairs_ptr, npairs_max, warm, ids_ready, narrow_tiles, stream);
    } else if (nunits == 1) {
        // K=256 bank: Q4_K 4,624 B a CTA (18 an SM), Q5_K 5,648 B (15).
        launch_mul_mat_q_tma_q45_K<type, 1, mmq_tma_q45_occ<type, 1>(), true>(device, map, y, dst, nrows_x, expert_rows,
            nunits, row_bytes, ncols_dst, stride_col_dst, stride_channel_dst, pairs, npairs_ptr, npairs_max, warm, ids_ready, narrow_tiles, stream);
    } else {
        GGML_ABORT("unexpected nunits %d for Q4_K/Q5_K TMA", nunits);
    }
}

// The tensor map of one weight buffer, encoded once and kept: the weights never move under it.
static const CUtensorMap * mmq_tma_map_of(const int device, const void * base, const int chunk_bytes,
                                          const int box_rows, const int64_t chunks) {
    static std::mutex mutex;
    static std::map<std::tuple<int, const void *, int, int, int64_t>, CUtensorMap> maps;
    std::lock_guard<std::mutex> lock(mutex);

    const auto key = std::make_tuple(device, base, chunk_bytes, box_rows, chunks);
    const auto it = maps.find(key);
    if (it != maps.end()) {
        return &it->second;
    }

    static const auto encode = [] {
        void * p = nullptr;
        cudaDriverEntryPointQueryResult query;
        const auto err = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &query);
        if (err != cudaSuccess || query != cudaDriverEntryPointSuccess) {
            (void) cudaGetLastError();
            return (PFN_cuTensorMapEncodeTiled_v12000) nullptr;
        }
        return (PFN_cuTensorMapEncodeTiled_v12000) p;
    }();
    if (!encode) {
        return nullptr;
    }

    CUtensorMap map;
    const cuuint64_t dims[]    = { (cuuint64_t) (chunk_bytes/8), (cuuint64_t) chunks };
    const cuuint64_t strides[] = { (cuuint64_t) chunk_bytes };
    const cuuint32_t box[]     = { (cuuint32_t) (chunk_bytes/8), (cuuint32_t) box_rows };
    const cuuint32_t esteps[]  = { 1, 1 };
    if (encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT64, 2, const_cast<void *>(base), dims, strides, box, esteps,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
               CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        return nullptr;
    }
    return &maps.emplace(key, map).first->second;
}

static bool mmq_tma_arch_ok(const int device) {
    const int cc = ggml_cuda_info().devices[device].cc;
    return cc == GGML_CUDA_CC_BLACKWELL && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_BLACKWELL;
}

static int mmq_tma_narrow_max() {
    return (int) ggml_env_int("GGML_CUDA_MOE_BANKS_NARROW_MAX");
}

static bool mmq_tma_narrow_tiles() {
    return mmq_tma_narrow_max() > 0;
}

static int mmq_tma_banks_work_threads() {
    const int t = (int) ggml_env_int("GGML_CUDA_MOE_BANKS_WORK_THREADS");
    return t > 0 ? t : 256;
}

static int mmq_tma_banks_eff_nsm(const int nsm) {
    const int cap = (int) ggml_env_int("GGML_CUDA_MOE_BANKS_SM_CAP");
    return cap > 0 ? std::min(nsm, cap) : nsm;
}

template <int WORDS>
static __device__ __forceinline__ int mmq_tma_id_popc(const uint32_t * bits) {
    int count = 0;
#pragma unroll
    for (int w = 0; w < WORDS; ++w) {
        count += __popc(bits[w]);
    }
    return count;
}

template <int WORDS>
static __device__ __forceinline__ int mmq_tma_id_rank(const uint32_t * bits, const int token) {
    const int word = token >> 5;
    int rank = __popc(bits[word] & ((1u << (token & 31)) - 1u));
#pragma unroll
    for (int w = 0; w < WORDS - 1; ++w) {
        if (w < word) {
            rank += __popc(bits[w]);
        }
    }
    return rank;
}

// Quantize shared gate/up input once per token into D4 MMA fragment layout.
static __global__ void mmq_tma_quantize_tokens_d4(
        const float * GGML_CUDA_RESTRICT x, int4 * GGML_CUDA_RESTRICT q8_tokens, const int64_t s_tok) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    __shared__ int4 s_q[2][MMQ_TMA_TOKEN_D4_INT4];
    const int tid   = threadIdx.x;
    const int u     = tid >> 6;
    const int lane6 = tid & 63;
    const int iu    = lane6 * 4;
    const int unit  = 2 * (int) blockIdx.y + u;
    const int tok   = (int) blockIdx.x;

    const float4 xi = *reinterpret_cast<const float4 *>(x + int64_t(tok)*s_tok + int64_t(unit)*QK_K + iu);
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = warp_reduce_max<8>(amax);
    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x * d_inv);
    q.y = roundf(xi.y * d_inv);
    q.z = roundf(xi.z * d_inv);
    q.w = roundf(xi.w * d_inv);
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;
    int q_packed;
    memcpy(&q_packed, &q, sizeof(int));

    const int s = lane6 >> 3;
    const int t = lane6 & 3;
    const int h = (lane6 >> 2) & 1;
    reinterpret_cast<int *>(s_q[u])[16*(s >> 1) + 4*t + 2*(s & 1) + h] = q_packed;
    if ((lane6 & 7) == 0) {
        reinterpret_cast<float *>(s_q[u] + 16)[s] = d;
    }
    __syncthreads();

    if (tid < 2*MMQ_TMA_TOKEN_D4_INT4) {
        q8_tokens[(int64_t(tok)*MMQ_TMA_UNITS + 2*int64_t(blockIdx.y))*MMQ_TMA_TOKEN_D4_INT4 + tid] =
            reinterpret_cast<const int4 *>(&s_q[0][0])[tid];
    }
}

// Build one expert-keyed routing and slice list for both base and strided bonus banks.
template <int WORDS>
static __global__ void mmq_tma_banks_build_work(
        const int32_t * ids,
        mmq_tma_bank_group * groups,
        int32_t * slices,
        int32_t * base_slot_map,
        int32_t * bonus_slot_map,
        int32_t * meta_counts,
        const int n_entries, const uint3 n_used_fd, const int64_t ids_stride,
        const int n_experts, const int32_t bonus_first, const int32_t bonus_count,
        const int32_t bonus_stride, const int base_slices, const int npairs_max) {
    static_assert(MMQ_TMA_MAX_TOKENS <= 256, "mmq_tma_bank_group packs token indices as uint8_t");
    constexpr int MAX_EXPERTS = 512;

    __shared__ uint32_t tokens[MAX_EXPERTS * WORDS];
    __shared__ int32_t  grp0[MAX_EXPERTS];
    __shared__ int32_t  bslot0[MAX_EXPERTS];
    __shared__ int32_t  bpair0[MAX_EXPERTS];
    __shared__ int32_t  nslot0[MAX_EXPERTS];
    __shared__ int32_t  slice0[MAX_EXPERTS];
    __shared__ int32_t  s_npairs;

    ggml_cuda_pdl_sync();

    const int tid = threadIdx.x;
    auto expert_of = [&](const int i) {
        const uint2 ts = fast_div_modulo(i, n_used_fd);
        const int32_t e = ids[int64_t(ts.x)*ids_stride + ts.y];
        return e >= 0 && e < n_experts ? (int) e : -1;
    };

    for (int i = tid; i < WORDS*n_experts; i += blockDim.x) {
        tokens[i] = 0u;
    }
    __syncthreads();

    int local_dup = 0;
    for (int i = tid; i < n_entries; i += blockDim.x) {
        const int e = expert_of(i);
        if (e >= 0) {
            const int token = fastdiv(i, n_used_fd);
            const uint32_t bit = 1u << (token & 31);
            if (atomicOr(&tokens[WORDS*e + (token >> 5)], bit) & bit) {
                local_dup = 1;
            }
        }
    }
    const bool dup = __syncthreads_or(local_dup) != 0;
    if (dup) {
        for (int e = tid; e < n_experts; e += blockDim.x) {
            tokens[WORDS*e] = 0u;
        }
        __syncthreads();
        for (int i = tid; i < n_entries; i += blockDim.x) {
            const int e = expert_of(i);
            if (e >= 0) {
                atomicAdd(&tokens[WORDS*e], 1u);
            }
        }
        __syncthreads();
    }

    auto count_of = [&](const int e) {
        return dup ? (int) tokens[WORDS*e] : mmq_tma_id_popc<WORDS>(tokens + WORDS*e);
    };
    auto bonus_local_of = [&](const int e) -> int32_t {
        if (bonus_count <= 0) {
            return -1;
        }
        const int32_t d = (int32_t) e - bonus_first;
        const int32_t l = d / bonus_stride;
        return d >= 0 && l*bonus_stride == d && l < bonus_count ? l : -1;
    };

    if (tid < WARP_SIZE) {
        const int per_lane = (n_experts + WARP_SIZE - 1) / WARP_SIZE;
        const int e0       = min(tid * per_lane, n_experts);
        const int e1       = min(e0 + per_lane, n_experts);
        int sum_grp   = 0;
        int sum_bslot = 0;
        int sum_bpair = 0;
        int sum_nslot = 0;
        int sum_slice = 0;
        for (int e = e0; e < e1; ++e) {
            const int cnt = count_of(e);
            const int ng  = (cnt + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
            const bool ib = bonus_local_of(e) >= 0;
            sum_grp   += ng;
            sum_bslot += cnt;
            sum_bpair += ib ? ng : 0;
            sum_nslot += ib ? cnt : 0;
            sum_slice += ng * (base_slices + (ib ? 1 : 0));
        }
        int p_grp   = warp_prefix_inclusive_sum<int>(sum_grp)   - sum_grp;
        int p_bslot = warp_prefix_inclusive_sum<int>(sum_bslot) - sum_bslot;
        int p_bpair = warp_prefix_inclusive_sum<int>(sum_bpair) - sum_bpair;
        int p_nslot = warp_prefix_inclusive_sum<int>(sum_nslot) - sum_nslot;
        int p_slice = warp_prefix_inclusive_sum<int>(sum_slice) - sum_slice;
        for (int e = e0; e < e1; ++e) {
            const int cnt = count_of(e);
            const int ng  = (cnt + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
            const bool ib = bonus_local_of(e) >= 0;
            grp0[e]   = p_grp;
            bslot0[e] = p_bslot;
            bpair0[e] = ib ? p_bpair : -1;
            nslot0[e] = ib ? p_nslot : -1;
            slice0[e] = p_slice;
            p_grp   += ng;
            p_bslot += cnt;
            if (ib) {
                p_bpair += ng;
                p_nslot += cnt;
            }
            p_slice += ng * (base_slices + (ib ? 1 : 0));
        }
        if (tid == WARP_SIZE - 1) {
            s_npairs       = p_grp;
            meta_counts[0] = p_grp;
            meta_counts[1] = p_bpair;
            meta_counts[2] = p_slice;
            meta_counts[3] = p_nslot;
        }
    }
    __syncthreads();

    auto rank_of = [&](const int i, const int e, const int token) {
        if (!dup) {
            return mmq_tma_id_rank<WORDS>(tokens + WORDS*e, token);
        }
        int r = 0;
        for (int j = 0; j < i; ++j) {
            if (expert_of(j) == e) {
                ++r;
            }
        }
        return r;
    };

    for (int i = tid; i < n_entries; i += blockDim.x) {
        const uint2 ts = fast_div_modulo(i, n_used_fd);
        const int token = (int) ts.x;
        const int32_t raw_e = ids[int64_t(token)*ids_stride + ts.y];
        if (raw_e < 0 || raw_e >= n_experts) {
            base_slot_map[i]  = -1;
            bonus_slot_map[i] = -1;
            continue;
        }
        const int e     = (int) raw_e;
        const int r     = rank_of(i, e, token);
        const int g_off = r / MMQ_FEW_NCOLS;
        const int col   = r % MMQ_FEW_NCOLS;
        const int g_idx = grp0[e] + g_off;
        const int bslot = bslot0[e] + r;
        const int bp0   = bpair0[e];

        base_slot_map[i]  = bslot;
        bonus_slot_map[i] = bp0 >= 0 ? (nslot0[e] + r) : -1;
        reinterpret_cast<uint8_t *>(&groups[g_idx].tok_lo)[col] = (uint8_t) token;

        if (col == 0) {
            const int ncols = min(count_of(e) - r, MMQ_FEW_NCOLS);
            groups[g_idx].expert      = e;
            groups[g_idx].bonus_local = bonus_local_of(e);
            groups[g_idx].ncols       = ncols;
            groups[g_idx].base_slot0  = bslot;
            groups[g_idx].bonus_slot0 = bp0 >= 0 ? (nslot0[e] + r) : -1;
            groups[g_idx].bonus_pair  = bp0 >= 0 ? (bp0 + g_off) : -1;
            for (int c = ncols; c < MMQ_FEW_NCOLS; ++c) {
                reinterpret_cast<uint8_t *>(&groups[g_idx].tok_lo)[c] = 0u;
            }
            const int s_per_grp = base_slices + (bp0 >= 0 ? 1 : 0);
            const int s_out     = slice0[e] + g_off * s_per_grp;
            for (int k = 0; k < base_slices; ++k) {
                slices[s_out + k] = (g_idx << 4) | (k << 1);
            }
            if (bp0 >= 0) {
                slices[s_out + base_slices] = (g_idx << 4) | 1;
            }
        }
    }

    for (int p = s_npairs + tid; p < npairs_max; p += blockDim.x) {
        groups[p].ncols = 0;
    }

    ggml_cuda_pdl_lc();
}

// Persistent Q3_K gate/up + SITU over rotated base and strided bonus slices, sharing y fragments across both banks.
template <int NWARPS>
static __global__ __launch_bounds__(NWARPS*WARP_SIZE, 1)
void mul_mat_q_tma_q3_K_banks_gate_up_situ(
        const __grid_constant__ CUtensorMap map_base,
        const __grid_constant__ CUtensorMap map_bonus,
        const int4 * q8_tokens,
        float * glu_base,
        float * glu_bonus,
        const mmq_tma_bank_group * groups,
        const int32_t * slices,
        const int32_t * meta_counts,
        const int n_ff_base, const int n_ff_slice, const uint3 tps_fd,
        const int64_t expert_chunks_base, const int64_t half_chunks_base,
        const int64_t expert_chunks_bonus, const int64_t half_chunks_bonus,
        const float beta, const float lb,
        const int max_warm_tiles, unsigned int * l2_issue_stop, const int narrow_max) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_BLACKWELL
    static_assert(NWARPS >= 4, "gate/up epilogue requires at least 4 warps");
    constexpr int  REDUCE_FLOATS = NWARPS*4*WARP_SIZE;
    constexpr int  MAX_UPW       = (MMQ_TMA_UNITS + NWARPS - 1) / NWARPS;
    constexpr bool CACHE_Y       = MAX_UPW <= 3;

    extern __shared__ __align__(128) char s_dyn[];
    char *     s_gate   = s_dyn;
    char *     s_up     = s_dyn + MMQ_TMA_TILE_STRIDE;
    uint64_t * bar      = reinterpret_cast<uint64_t *>(s_dyn + 2*MMQ_TMA_TILE_STRIDE);
    float *    buf_gate = reinterpret_cast<float *>(bar + 2);
    float *    buf_up   = buf_gate + REDUCE_FLOATS;

    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid  = warp*WARP_SIZE + lane;
    const int tps  = (int) tps_fd.z;

    if (max_warm_tiles > 0 && tid == 0) {
        const int n_slices    = meta_counts[2];
        const int total_tiles = n_slices * tps;
        const int t_b         = (int) ((int64_t(total_tiles) * blockIdx.x) / gridDim.x);
        const int t_e         = (int) ((int64_t(total_tiles) * (blockIdx.x + 1)) / gridDim.x);
        const int t_lim       = min(t_e, t_b + max_warm_tiles);
        for (int t = t_b; t < t_lim; ++t) {
            const uint2 sr  = fast_div_modulo(t, tps_fd);
            const int32_t sv = slices[sr.x];
            const bool is_b  = (sv & 1) != 0;
            const int  sub   = (sv >> 1) & 7;
            const mmq_tma_bank_group & grp = groups[sv >> 4];
            if (is_b) {
                const int cg = (int) (int64_t(grp.bonus_local)*expert_chunks_bonus + int64_t(sr.y)*MMQ_TMA_BOX);
                mmq_tma_prefetch_tile(&map_bonus, 0, cg);
                mmq_tma_prefetch_tile(&map_bonus, 0, cg + (int) half_chunks_bonus);
            } else {
                const int rt_full = sub * tps + (int) sr.y;
                const int cg = (int) (int64_t(grp.expert)*expert_chunks_base + int64_t(rt_full)*MMQ_TMA_BOX);
                mmq_tma_prefetch_tile(&map_base, 0, cg);
                mmq_tma_prefetch_tile(&map_base, 0, cg + (int) half_chunks_base);
            }
        }
    }

    ggml_cuda_pdl_sync();

    if (l2_issue_stop != nullptr && blockIdx.x == 0 && tid == 0) {
        atomicAdd(l2_issue_stop, 1u);
    }

    const int n_slices    = meta_counts[2];
    const int total_tiles = n_slices * tps;
    const int t_begin     = (int) ((int64_t(total_tiles) * blockIdx.x) / gridDim.x);
    const int t_end       = (int) ((int64_t(total_tiles) * (blockIdx.x + 1)) / gridDim.x);
    if (t_begin >= t_end) {
        ggml_cuda_pdl_lc();
        return;
    }

    const uint64_t policy = mmq_tma_evict_first();
    if (tid == 0) {
        mmq_tma_mbar_init(&bar[0]);
        mmq_tma_mbar_init(&bar[1]);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    auto issue_gate = [&](const int t_idx) {
        const uint2 sr   = fast_div_modulo(t_idx, tps_fd);
        const int32_t sv = slices[sr.x];
        const bool is_b  = (sv & 1) != 0;
        const int  sub   = (sv >> 1) & 7;
        const mmq_tma_bank_group & grp = groups[sv >> 4];
        mmq_tma_mbar_expect(&bar[0], MMQ_TMA_TILE_BYTES);
        if (is_b) {
            const int cg = (int) (int64_t(grp.bonus_local)*expert_chunks_bonus + int64_t(sr.y)*MMQ_TMA_BOX);
            mmq_tma_load(s_gate, &map_bonus, 0, cg, &bar[0], policy);
        } else {
            const int rt_full = sub * tps + (int) sr.y;
            const int cg = (int) (int64_t(grp.expert)*expert_chunks_base + int64_t(rt_full)*MMQ_TMA_BOX);
            mmq_tma_load(s_gate, &map_base, 0, cg, &bar[0], policy);
        }
    };
    auto issue_up = [&](const int t_idx) {
        const uint2 sr   = fast_div_modulo(t_idx, tps_fd);
        const int32_t sv = slices[sr.x];
        const bool is_b  = (sv & 1) != 0;
        const int  sub   = (sv >> 1) & 7;
        const mmq_tma_bank_group & grp = groups[sv >> 4];
        mmq_tma_mbar_expect(&bar[1], MMQ_TMA_TILE_BYTES);
        if (is_b) {
            const int cu = (int) (int64_t(grp.bonus_local)*expert_chunks_bonus + half_chunks_bonus + int64_t(sr.y)*MMQ_TMA_BOX);
            mmq_tma_load(s_up, &map_bonus, 0, cu, &bar[1], policy);
        } else {
            const int rt_full = sub * tps + (int) sr.y;
            const int cu = (int) (int64_t(grp.expert)*expert_chunks_base + half_chunks_base + int64_t(rt_full)*MMQ_TMA_BOX);
            mmq_tma_load(s_up, &map_base, 0, cu, &bar[1], policy);
        }
    };

    if (tid == 0) {
        issue_gate(t_begin);
        issue_up(t_begin);
    }
    __syncthreads();

    uint32_t p0 = 0;
    uint32_t p1 = 0;
    int cached_g = -1;
    mmq_tma_y_frag yf_cache[CACHE_Y ? MAX_UPW : 1];

    for (int t = t_begin; t < t_end; ++t) {
        const uint2 sr     = fast_div_modulo(t, tps_fd);
        const int32_t sv   = slices[sr.x];
        const bool is_b    = (sv & 1) != 0;
        const int  sub     = (sv >> 1) & 7;
        const int  g_idx   = sv >> 4;
        const mmq_tma_bank_group grp = groups[g_idx];
        const int  ncols   = grp.ncols;
        const bool use_narrow = ncols <= narrow_max;
        const int  row0    = (is_b ? (int) sr.y : (sub * tps + (int) sr.y)) * MMQ_TMA_TILE_ROWS;
        const int  n_ff_cur = is_b ? n_ff_slice : n_ff_base;
        float *    dst_cur  = is_b ? glu_bonus : glu_base;
        const int  slot0    = is_b ? grp.bonus_slot0 : grp.base_slot0;

        if constexpr (CACHE_Y) {
            if (g_idx != cached_g) {
#pragma unroll
                for (int u = 0; u < MAX_UPW; ++u) {
                    const int iu = warp + u*NWARPS;
                    if (iu < MMQ_TMA_UNITS) {
                        mmq_tma_load_y_token_d4(yf_cache[u], q8_tokens, grp, iu);
                    }
                }
                cached_g = g_idx;
            }
        } else {
            GGML_UNUSED(cached_g);
        }

        mmq_tma_mbar_wait(&bar[0], p0);
        p0 ^= 1;

        float sum_g[4] = {0.0f};
        if constexpr (CACHE_Y) {
#pragma unroll
            for (int u = 0; u < MAX_UPW; ++u) {
                const int iu = warp + u*NWARPS;
                if (iu < MMQ_TMA_UNITS) {
                    const char * const xg[2] = {
                        s_gate + (lane/4 + 0)*MMQ_TMA_ROW_BYTES + iu*MMQ_TMA_UNIT_BYTES,
                        s_gate + (lane/4 + 8)*MMQ_TMA_ROW_BYTES + iu*MMQ_TMA_UNIT_BYTES,
                    };
                    if (use_narrow && ncols == 1) {
                        mmq_tma_vec_dot_q3_K<1>(xg, yf_cache[u], sum_g);
                    } else {
                        mmq_tma_vec_dot_q3_K<8>(xg, yf_cache[u], sum_g);
                    }
                }
            }
        } else {
            for (int iu = warp; iu < MMQ_TMA_UNITS; iu += NWARPS) {
                mmq_tma_load_y_token_d4(yf_cache[0], q8_tokens, grp, iu);
                const char * const xg[2] = {
                    s_gate + (lane/4 + 0)*MMQ_TMA_ROW_BYTES + iu*MMQ_TMA_UNIT_BYTES,
                    s_gate + (lane/4 + 8)*MMQ_TMA_ROW_BYTES + iu*MMQ_TMA_UNIT_BYTES,
                };
                if (use_narrow && ncols == 1) {
                    mmq_tma_vec_dot_q3_K<1>(xg, yf_cache[0], sum_g);
                } else {
                    mmq_tma_vec_dot_q3_K<8>(xg, yf_cache[0], sum_g);
                }
            }
        }
        __syncthreads();

        if (tid == 0 && t + 1 < t_end) {
            issue_gate(t + 1);
        }

        mmq_tma_mbar_wait(&bar[1], p1);
        p1 ^= 1;

        float sum_u[4] = {0.0f};
        if constexpr (CACHE_Y) {
#pragma unroll
            for (int u = 0; u < MAX_UPW; ++u) {
                const int iu = warp + u*NWARPS;
                if (iu < MMQ_TMA_UNITS) {
                    const char * const xu[2] = {
                        s_up + (lane/4 + 0)*MMQ_TMA_ROW_BYTES + iu*MMQ_TMA_UNIT_BYTES,
                        s_up + (lane/4 + 8)*MMQ_TMA_ROW_BYTES + iu*MMQ_TMA_UNIT_BYTES,
                    };
                    if (use_narrow && ncols == 1) {
                        mmq_tma_vec_dot_q3_K<1>(xu, yf_cache[u], sum_u);
                    } else {
                        mmq_tma_vec_dot_q3_K<8>(xu, yf_cache[u], sum_u);
                    }
                }
            }
        } else {
            for (int iu = warp; iu < MMQ_TMA_UNITS; iu += NWARPS) {
                mmq_tma_load_y_token_d4(yf_cache[0], q8_tokens, grp, iu);
                const char * const xu[2] = {
                    s_up + (lane/4 + 0)*MMQ_TMA_ROW_BYTES + iu*MMQ_TMA_UNIT_BYTES,
                    s_up + (lane/4 + 8)*MMQ_TMA_ROW_BYTES + iu*MMQ_TMA_UNIT_BYTES,
                };
                if (use_narrow && ncols == 1) {
                    mmq_tma_vec_dot_q3_K<1>(xu, yf_cache[0], sum_u);
                } else {
                    mmq_tma_vec_dot_q3_K<8>(xu, yf_cache[0], sum_u);
                }
            }
        }

        if (use_narrow) {
            const int g     = lane >> 2;
            const int t_sub = lane & 3;
            if (2*t_sub < ncols) {
                float * bg = buf_gate + warp*128;
                float * bu = buf_up   + warp*128;
                const int p00 = mmq_tma_smem_pos8(2*t_sub + 0, g + 0);
                const int p08 = mmq_tma_smem_pos8(2*t_sub + 0, g + 8);
                bg[p00] = sum_g[0];
                bg[p08] = sum_g[2];
                bu[p00] = sum_u[0];
                bu[p08] = sum_u[2];
                if (2*t_sub + 1 < ncols) {
                    const int p10 = mmq_tma_smem_pos8(2*t_sub + 1, g + 0);
                    const int p18 = mmq_tma_smem_pos8(2*t_sub + 1, g + 8);
                    bg[p10] = sum_g[1];
                    bg[p18] = sum_g[3];
                    bu[p10] = sum_u[1];
                    bu[p18] = sum_u[3];
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                buf_gate[(warp*4 + i)*WARP_SIZE + lane] = sum_g[i];
                buf_up[(warp*4 + i)*WARP_SIZE + lane]   = sum_u[i];
            }
        }
        __syncthreads();

        if (tid == 0 && t + 1 < t_end) {
            issue_up(t + 1);
        }

        if (use_narrow) {
            if (2*warp < ncols) {
                const int col = 2*warp + (lane >> 4);
                const int row = lane & 15;
                if (col < ncols && row0 + row < n_ff_cur) {
                    const int pos = (warp << 5) | (lane ^ (warp << 3));
                    float g = buf_gate[pos];
                    float u = buf_up[pos];
#pragma unroll
                    for (int w = 1; w < NWARPS; ++w) {
                        g += buf_gate[w*128 + pos];
                        u += buf_up[w*128 + pos];
                    }
                    dst_cur[int64_t(slot0 + col)*n_ff_cur + row0 + row] = ggml_cuda_op_situ_single(g, u, beta, lb);
                }
            }
        } else if (warp < 4) {
            const int l = warp;
            float g = buf_gate[l*WARP_SIZE + lane];
            float u = buf_up[l*WARP_SIZE + lane];
#pragma unroll
            for (int w = 1; w < NWARPS; ++w) {
                g += buf_gate[(w*4 + l)*WARP_SIZE + lane];
                u += buf_up[(w*4 + l)*WARP_SIZE + lane];
            }
            const int i = row0 + tile<16, 8, int>::get_i(l);
            const int j = tile<16, 8, int>::get_j(l);
            if (i < n_ff_cur && j < ncols) {
                dst_cur[int64_t(slot0 + j)*n_ff_cur + i] = ggml_cuda_op_situ_single(g, u, beta, lb);
            }
        }
    }

    ggml_cuda_pdl_lc();
#else
    GGML_UNUSED_VARS(map_base, map_bonus, q8_tokens, glu_base, glu_bonus, groups, slices, meta_counts,
        n_ff_base, n_ff_slice, tps_fd, expert_chunks_base, half_chunks_base, expert_chunks_bonus, half_chunks_bonus,
        beta, lb, max_warm_tiles, l2_issue_stop, narrow_max);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void mmq_tma_store_ds4(
        const float4 xi, int4 * yg, const int lane6, const int g) {
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = warp_reduce_max<8>(amax);
    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x * d_inv);
    q.y = roundf(xi.y * d_inv);
    q.z = roundf(xi.z * d_inv);
    q.w = roundf(xi.w * d_inv);
    const float d   = amax == 0.0f ? 0.0f : 1.0f / d_inv;
    const float sum = d * warp_reduce_sum<8>(float(q.x + q.y + q.z + q.w));
    int q_packed;
    memcpy(&q_packed, &q, sizeof(int));

    const int s = lane6 >> 3;
    const int t = lane6 & 3;
    const int h = (lane6 >> 2) & 1;
    reinterpret_cast<int *>(yg + (s >> 1)*WARP_SIZE + 4*g + t)[2*(s & 1) + h] = q_packed;
    if ((lane6 & 7) == 0) {
        reinterpret_cast<half2 *>(yg + 4*WARP_SIZE + 4*(g >> 1) + (s >> 1))[2*(s & 1) + (g & 1)] = make_half2(d, sum);
    }
}

static __device__ __forceinline__ void mmq_tma_flush_ds4_unit(
        const int4 * sq, int4 * dst, const int tid, const int ncols, const bool narrow_tiles) {
    constexpr int qs_int4 = 4*WARP_SIZE;
    const int col_q = (tid & (WARP_SIZE - 1)) >> 2;
    if (col_q < ncols) {
        dst[tid] = sq[tid];
    } else if (!narrow_tiles) {
        dst[tid] = make_int4(0, 0, 0, 0);
    }
    if (tid < MMQ_FEW_Q8_1_INT4 - qs_int4) {
        const int g = 2*(tid >> 2);
        if (g + 1 < ncols) {
            dst[qs_int4 + tid] = sq[qs_int4 + tid];
        } else if (g < ncols) {
            const int * src = reinterpret_cast<const int *>(&sq[qs_int4 + tid]);
            dst[qs_int4 + tid] = make_int4(src[0], 0, src[2], 0);
        } else if (!narrow_tiles) {
            dst[qs_int4 + tid] = make_int4(0, 0, 0, 0);
        }
    }
}

// Quantize post-SITU glu_base (2 units) and optional glu_bonus (1 unit) in one pass over active groups.
static __global__ void quantize_mmq_banks_down_q8_1(
        const float * GGML_CUDA_RESTRICT glu_base,
        const float * GGML_CUDA_RESTRICT glu_bonus,
        int4 * GGML_CUDA_RESTRICT src1_q_base,
        int4 * GGML_CUDA_RESTRICT src1_q_bonus,
        const mmq_tma_bank_group * GGML_CUDA_RESTRICT groups,
        const int32_t * GGML_CUDA_RESTRICT meta_counts,
        const int n_ff_base, const int n_ff_slice, const int narrow_max) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int p = (int) blockIdx.x;
    if (p >= meta_counts[0]) {
        return;
    }
    const mmq_tma_bank_group grp = groups[p];
    const int ncols = grp.ncols;
    if (ncols <= 0) {
        return;
    }
    const bool use_narrow = ncols <= narrow_max;

    __shared__ int4 s_q[2][MMQ_FEW_Q8_1_INT4];
    const int tid   = threadIdx.x;
    const int u     = tid >> 6;
    const int lane6 = tid & 63;
    const int iu    = lane6 * 4;

    const int base_units = n_ff_base / QK_K;
    for (int u0 = 0; u0 < base_units; u0 += 2) {
        const bool has_u1 = u0 + 1 < base_units;
        if (u == 0 || has_u1) {
            for (int g = 0; g < ncols; ++g) {
                const float4 xi = *reinterpret_cast<const float4 *>(
                    glu_base + int64_t(grp.base_slot0 + g)*n_ff_base + int64_t(u0 + u)*QK_K + iu);
                mmq_tma_store_ds4(xi, s_q[u], lane6, g);
            }
        }
        __syncthreads();

        int4 * dst = src1_q_base + (int64_t(p)*base_units + u0)*MMQ_FEW_Q8_1_INT4;
        mmq_tma_flush_ds4_unit(s_q[0], dst, tid, ncols, use_narrow);
        if (has_u1) {
            mmq_tma_flush_ds4_unit(s_q[1], dst + MMQ_FEW_Q8_1_INT4, tid, ncols, use_narrow);
        }
        if (u0 + 2 < base_units || grp.bonus_pair >= 0) {
            __syncthreads();
        }
    }

    if (grp.bonus_pair >= 0 && glu_bonus != nullptr && src1_q_bonus != nullptr) {
        for (int g = u; g < ncols; g += 2) {
            const float4 xi = *reinterpret_cast<const float4 *>(
                glu_bonus + int64_t(grp.bonus_slot0 + g)*n_ff_slice + iu);
            mmq_tma_store_ds4(xi, s_q[0], lane6, g);
        }
        __syncthreads();

        int4 * dst_b = src1_q_bonus + int64_t(grp.bonus_pair)*MMQ_FEW_Q8_1_INT4;
        mmq_tma_flush_ds4_unit(s_q[0], dst_b, tid, ncols, use_narrow);
    }
}

// Persistent Q4_K/Q5_K down projection over dn_base (16*WGROUPS rows x 2 units) and dn_bonus (32*WGROUPS rows x 1 unit).
template <ggml_type type, int NWARPS, int OCC>
static __global__ __launch_bounds__(NWARPS*WARP_SIZE, OCC)
void mul_mat_q_tma_q45_K_banks_down(
        const __grid_constant__ CUtensorMap map_base,
        const __grid_constant__ CUtensorMap map_bonus,
        const int4 * src1_q_base,
        const int4 * src1_q_bonus,
        float * tmp_down_base,
        float * tmp_down_bonus,
        const mmq_tma_bank_group * groups,
        const int32_t * slices,
        const int32_t * meta_counts,
        const int nrows_x, const uint3 sub_tiles_dn,
        const int64_t expert_rows_base, const int64_t expert_rows_bonus,
        const int max_warm_tiles, unsigned int * l2_issue_stop,
        const int narrow_max, const int nstages) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_BLACKWELL
    static_assert(NWARPS >= 2 && (NWARPS % 2) == 0, "down kernel warps must be a positive even count");
    constexpr int WGROUPS       = NWARPS / 2;
    constexpr int UNIT_BYTES    = type == GGML_TYPE_Q4_K ? MMQ_TMA_Q4K_UNIT_BYTES : MMQ_TMA_Q5K_UNIT_BYTES;
    constexpr int GROUP_BYTES   = 32 * UNIT_BYTES;
    constexpr int TILE_BYTES    = WGROUPS * GROUP_BYTES;
    constexpr int TILE_STRIDE   = ((TILE_BYTES + 127) / 128) * 128;
    constexpr int REDUCE_FLOATS = WGROUPS * 4 * WARP_SIZE;

    extern __shared__ __align__(128) char s_dyn[];
    uint64_t * bar      = reinterpret_cast<uint64_t *>(s_dyn + nstages*TILE_STRIDE);
    float *    buf_sum0 = reinterpret_cast<float *>(bar + nstages);
    float *    buf_sum1 = buf_sum0 + REDUCE_FLOATS;

    const int warp  = threadIdx.y;
    const int wg    = warp >> 1;
    const int sub_w = warp & 1;
    const int lane  = threadIdx.x;
    const int tid   = warp*WARP_SIZE + lane;
    const int tps   = (int) sub_tiles_dn.z;

    if (max_warm_tiles > 0 && tid == 0) {
        const int n_slices    = meta_counts[2];
        const int total_tiles = n_slices * tps;
        const int t_b         = (int) ((int64_t(total_tiles) * blockIdx.x) / gridDim.x);
        const int t_e         = (int) ((int64_t(total_tiles) * (blockIdx.x + 1)) / gridDim.x);
        const int t_lim       = min(t_e, t_b + max_warm_tiles);
        for (int t = t_b; t < t_lim; ++t) {
            const uint2 sr   = fast_div_modulo(t, sub_tiles_dn);
            const int32_t sv = slices[sr.x];
            const bool is_b  = (sv & 1) != 0;
            const int  sub   = (sv >> 1) & 7;
            const mmq_tma_bank_group & grp = groups[sv >> 4];
            if (is_b) {
                const int yr = (int) (int64_t(grp.bonus_local)*expert_rows_bonus + int64_t(sr.y)*(32*WGROUPS));
                mmq_tma_prefetch_tile(&map_bonus, 0, yr);
            } else {
                const int rt_full = sub * tps + (int) sr.y;
                const int yr = (int) (int64_t(grp.expert)*expert_rows_base + int64_t(rt_full)*(16*WGROUPS));
                mmq_tma_prefetch_tile(&map_base, 0, yr);
            }
        }
    }

    ggml_cuda_pdl_sync();

    if (l2_issue_stop != nullptr && blockIdx.x == 0 && tid == 0) {
        atomicAdd(l2_issue_stop, 1u);
    }

    const int n_slices    = meta_counts[2];
    const int total_tiles = n_slices * tps;
    const int t_begin     = (int) ((int64_t(total_tiles) * blockIdx.x) / gridDim.x);
    const int t_end       = (int) ((int64_t(total_tiles) * (blockIdx.x + 1)) / gridDim.x);
    if (t_begin >= t_end) {
        ggml_cuda_pdl_lc();
        return;
    }

    const uint64_t policy = mmq_tma_evict_first();
    if (tid == 0) {
        for (int s = 0; s < nstages; ++s) {
            mmq_tma_mbar_init(&bar[s]);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    auto issue_tile = [&](const int t_idx, char * s_dst, uint64_t * bar_dst) {
        const uint2 sr   = fast_div_modulo(t_idx, sub_tiles_dn);
        const int32_t sv = slices[sr.x];
        const bool is_b  = (sv & 1) != 0;
        const int  sub   = (sv >> 1) & 7;
        const mmq_tma_bank_group & grp = groups[sv >> 4];
        mmq_tma_mbar_expect(bar_dst, (uint32_t) TILE_BYTES);
        if (is_b) {
            const int yr = (int) (int64_t(grp.bonus_local)*expert_rows_bonus + int64_t(sr.y)*(32*WGROUPS));
            mmq_tma_load(s_dst, &map_bonus, 0, yr, bar_dst, policy);
        } else {
            const int rt_full = sub * tps + (int) sr.y;
            const int yr = (int) (int64_t(grp.expert)*expert_rows_base + int64_t(rt_full)*(16*WGROUPS));
            mmq_tma_load(s_dst, &map_base, 0, yr, bar_dst, policy);
        }
    };

    const int prefill_stages = min(nstages - 1, t_end - t_begin);
    if (tid == 0) {
        for (int s = 0; s < prefill_stages; ++s) {
            issue_tile(t_begin + s, s_dyn + s*TILE_STRIDE, &bar[s]);
        }
    }
    __syncthreads();

    uint32_t par_bits = 0;
    int slot = 0;
    int buf_cur = 0;
    int cached_y_key = -1;
    mmq_tma_y_frag yf;

    for (int t = t_begin; t < t_end; ++t) {
        if (tid == 0 && t + nstages - 1 < t_end) {
            const int nxt = (slot + nstages - 1) % nstages;
            issue_tile(t + nstages - 1, s_dyn + nxt*TILE_STRIDE, &bar[nxt]);
        }

        const uint2 sr   = fast_div_modulo(t, sub_tiles_dn);
        const int32_t sv = slices[sr.x];
        const bool is_b  = (sv & 1) != 0;
        const int  sub   = (sv >> 1) & 7;
        const int  g_idx = sv >> 4;
        const mmq_tma_bank_group grp = groups[g_idx];
        const int  ncols = grp.ncols;
        const bool use_narrow = ncols <= narrow_max;
        const int  y_key = (g_idx << 1) | int(is_b);

        if (y_key != cached_y_key) {
            const int4 * y_ptr = is_b ?
                (src1_q_bonus + int64_t(grp.bonus_pair)*MMQ_FEW_Q8_1_INT4) :
                (src1_q_base  + (int64_t(g_idx)*2 + sub_w)*MMQ_FEW_Q8_1_INT4);
            if (use_narrow) {
                mmq_tma_load_y_cols(yf, y_ptr, ncols);
            } else {
                mmq_tma_load_y(yf, y_ptr);
            }
            cached_y_key = y_key;
        }

        mmq_tma_mbar_wait(&bar[slot], (par_bits >> slot) & 1u);
        par_bits ^= (1u << slot);

        float sum[4] = {0.0f};
        const char * s_cur = s_dyn + slot*TILE_STRIDE;
        float *    buf_sum = buf_cur == 0 ? buf_sum0 : buf_sum1;

        if (!is_b) {
            const char * s_wg = s_cur + wg*GROUP_BYTES;
            const char * const xr[2] = {
                s_wg + (lane/4 + 0)*(2*UNIT_BYTES) + sub_w*UNIT_BYTES,
                s_wg + (lane/4 + 8)*(2*UNIT_BYTES) + sub_w*UNIT_BYTES,
            };
            if (use_narrow && ncols == 1) {
                mmq_tma_vec_dot_q45_K<type, 1>(xr, yf, sum);
            } else {
                mmq_tma_vec_dot_q45_K<type, 8>(xr, yf, sum);
            }

            const int row0 = (sub * tps + (int) sr.y) * (16*WGROUPS) + wg * 16;
            float * buf_wg = buf_sum + wg*128;
            if (use_narrow) {
                const int g     = lane >> 2;
                const int t_sub = lane & 3;
                const int p00   = mmq_tma_smem_pos8(2*t_sub + 0, g + 0);
                const int p08   = mmq_tma_smem_pos8(2*t_sub + 0, g + 8);
                const int p10   = mmq_tma_smem_pos8(2*t_sub + 1, g + 0);
                const int p18   = mmq_tma_smem_pos8(2*t_sub + 1, g + 8);
                if (sub_w == 1 && 2*t_sub < ncols) {
                    buf_wg[p00] = sum[0];
                    buf_wg[p08] = sum[2];
                    if (2*t_sub + 1 < ncols) {
                        buf_wg[p10] = sum[1];
                        buf_wg[p18] = sum[3];
                    }
                }
                __syncthreads();

                if (sub_w == 0) {
                    if (2*t_sub < ncols) {
                        sum[0] += buf_wg[p00];
                        sum[2] += buf_wg[p08];
                        buf_wg[p00] = sum[0];
                        buf_wg[p08] = sum[2];
                        if (2*t_sub + 1 < ncols) {
                            sum[1] += buf_wg[p10];
                            sum[3] += buf_wg[p18];
                            buf_wg[p10] = sum[1];
                            buf_wg[p18] = sum[3];
                        }
                    }
                    __syncwarp();
                    const int np = (ncols + 1) >> 1;
                    for (int pr = 0; pr < np; ++pr) {
                        const int col = 2*pr + (lane >> 4);
                        const int row = lane & 15;
                        if (col < ncols && row0 + row < nrows_x) {
                            const int pos = (pr << 5) | (lane ^ (pr << 3));
                            tmp_down_base[int64_t(grp.base_slot0 + col)*nrows_x + row0 + row] = buf_wg[pos];
                        }
                    }
                }
            } else {
                if (sub_w == 1) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        buf_wg[i*WARP_SIZE + lane] = sum[i];
                    }
                }
                __syncthreads();
                if (sub_w == 0) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sum[i] += buf_wg[i*WARP_SIZE + lane];
                    }
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int i = row0 + tile<16, 8, int>::get_i(l);
                        const int j = tile<16, 8, int>::get_j(l);
                        if (i < nrows_x && j < ncols) {
                            tmp_down_base[int64_t(grp.base_slot0 + j)*nrows_x + i] = sum[l];
                        }
                    }
                }
            }
        } else {
            const char * s_w = s_cur + warp*16*UNIT_BYTES;
            const char * const xr[2] = {
                s_w + (lane/4 + 0)*UNIT_BYTES,
                s_w + (lane/4 + 8)*UNIT_BYTES,
            };
            if (use_narrow && ncols == 1) {
                mmq_tma_vec_dot_q45_K<type, 1>(xr, yf, sum);
            } else {
                mmq_tma_vec_dot_q45_K<type, 8>(xr, yf, sum);
            }

            const int row_w = (int) sr.y * (32*WGROUPS) + warp * 16;
            __syncthreads();
            if (use_narrow) {
                float * bw      = buf_sum + warp*64;
                const int g     = lane >> 2;
                const int t_sub = lane & 3;
                if (t_sub < 2 && 2*t_sub < ncols) {
                    bw[mmq_tma_smem_pos8(2*t_sub + 0, g + 0)] = sum[0];
                    bw[mmq_tma_smem_pos8(2*t_sub + 0, g + 8)] = sum[2];
                    if (2*t_sub + 1 < ncols) {
                        bw[mmq_tma_smem_pos8(2*t_sub + 1, g + 0)] = sum[1];
                        bw[mmq_tma_smem_pos8(2*t_sub + 1, g + 8)] = sum[3];
                    }
                }
                __syncwarp();
                const int n0 = min(ncols, 4);
                for (int pr = 0; pr < ((n0 + 1) >> 1); ++pr) {
                    const int col = 2*pr + (lane >> 4);
                    const int row = lane & 15;
                    if (col < n0 && row_w + row < nrows_x) {
                        const int pos = (pr << 5) | (lane ^ (pr << 3));
                        tmp_down_bonus[int64_t(grp.bonus_slot0 + col)*nrows_x + row_w + row] = bw[pos];
                    }
                }
                if (ncols > 4) {
                    __syncwarp();
                    if (t_sub >= 2 && 2*t_sub < ncols) {
                        const int c0 = 2*t_sub - 4;
                        bw[mmq_tma_smem_pos8(c0 + 0, g + 0)] = sum[0];
                        bw[mmq_tma_smem_pos8(c0 + 0, g + 8)] = sum[2];
                        if (2*t_sub + 1 < ncols) {
                            bw[mmq_tma_smem_pos8(c0 + 1, g + 0)] = sum[1];
                            bw[mmq_tma_smem_pos8(c0 + 1, g + 8)] = sum[3];
                        }
                    }
                    __syncwarp();
                    const int n1 = ncols - 4;
                    for (int pr = 0; pr < ((n1 + 1) >> 1); ++pr) {
                        const int col = 4 + 2*pr + (lane >> 4);
                        const int row = lane & 15;
                        if (col < ncols && row_w + row < nrows_x) {
                            const int pos = (pr << 5) | (lane ^ (pr << 3));
                            tmp_down_bonus[int64_t(grp.bonus_slot0 + col)*nrows_x + row_w + row] = bw[pos];
                        }
                    }
                }
            } else {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int i = row_w + tile<16, 8, int>::get_i(l);
                    const int j = tile<16, 8, int>::get_j(l);
                    if (i < nrows_x && j < ncols) {
                        tmp_down_bonus[int64_t(grp.bonus_slot0 + j)*nrows_x + i] = sum[l];
                    }
                }
            }
        }
        slot = (slot + 1 == nstages) ? 0 : (slot + 1);
        buf_cur ^= 1;
    }

    ggml_cuda_pdl_lc();
#else
    GGML_UNUSED_VARS(map_base, map_bonus, src1_q_base, src1_q_bonus, tmp_down_base, tmp_down_bonus,
        groups, slices, meta_counts, nrows_x, sub_tiles_dn, expert_rows_base, expert_rows_bonus,
        max_warm_tiles, l2_issue_stop, narrow_max, nstages);
    NO_DEVICE_CODE;
#endif
}

// Slot-order top-k accumulation preserving distinct base and bonus partials.
static __global__ void mmq_tma_banks_weighted_sum_kernel(
        const float * GGML_CUDA_RESTRICT tmp_down_base,
        const float * GGML_CUDA_RESTRICT tmp_down_bonus,
        const int32_t * GGML_CUDA_RESTRICT base_slot_map,
        const int32_t * GGML_CUDA_RESTRICT bonus_slot_map,
        const float * GGML_CUDA_RESTRICT weights,
        float * GGML_CUDA_RESTRICT dst,
        const int n_embd, const int n_used, const int dst_col_stride,
        const int64_t weights_s1, const int64_t weights_s2, const bool has_bonus) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int token = (int) blockIdx.y;
    const int col4  = (int) (blockIdx.x*blockDim.x + threadIdx.x)*4;
    if (col4 >= n_embd) {
        return;
    }
    const int32_t * bmap = base_slot_map  + token*n_used;
    const int32_t * nmap = bonus_slot_map + token*n_used;
    const float   * w    = weights        + int64_t(token)*weights_s2;

    float ab0 = 0.0f, ab1 = 0.0f, ab2 = 0.0f, ab3 = 0.0f;
    float an0 = 0.0f, an1 = 0.0f, an2 = 0.0f, an3 = 0.0f;
    for (int s = 0; s < n_used; ++s) {
        const float ws = w[int64_t(s)*weights_s1];
        float vb0 = 0.0f, vb1 = 0.0f, vb2 = 0.0f, vb3 = 0.0f;
        const int32_t bs = bmap[s];
        if (bs >= 0) {
            const float4 v = *reinterpret_cast<const float4 *>(tmp_down_base + int64_t(bs)*n_embd + col4);
            vb0 = v.x; vb1 = v.y; vb2 = v.z; vb3 = v.w;
        }
        if (s == 0) {
            ab0 = __fmul_rn(vb0, ws);
            ab1 = __fmul_rn(vb1, ws);
            ab2 = __fmul_rn(vb2, ws);
            ab3 = __fmul_rn(vb3, ws);
        } else {
            ab0 = __fadd_rn(ab0, __fmul_rn(vb0, ws));
            ab1 = __fadd_rn(ab1, __fmul_rn(vb1, ws));
            ab2 = __fadd_rn(ab2, __fmul_rn(vb2, ws));
            ab3 = __fadd_rn(ab3, __fmul_rn(vb3, ws));
        }

        if (has_bonus) {
            float vn0 = 0.0f, vn1 = 0.0f, vn2 = 0.0f, vn3 = 0.0f;
            const int32_t ns = nmap[s];
            if (ns >= 0) {
                const float4 v = *reinterpret_cast<const float4 *>(tmp_down_bonus + int64_t(ns)*n_embd + col4);
                vn0 = v.x; vn1 = v.y; vn2 = v.z; vn3 = v.w;
            }
            if (s == 0) {
                an0 = __fmul_rn(vn0, ws);
                an1 = __fmul_rn(vn1, ws);
                an2 = __fmul_rn(vn2, ws);
                an3 = __fmul_rn(vn3, ws);
            } else {
                an0 = __fadd_rn(an0, __fmul_rn(vn0, ws));
                an1 = __fadd_rn(an1, __fmul_rn(vn1, ws));
                an2 = __fadd_rn(an2, __fmul_rn(vn2, ws));
                an3 = __fadd_rn(an3, __fmul_rn(vn3, ws));
            }
        }
    }

    if (has_bonus) {
        ab0 = __fadd_rn(ab0, an0);
        ab1 = __fadd_rn(ab1, an1);
        ab2 = __fadd_rn(ab2, an2);
        ab3 = __fadd_rn(ab3, an3);
    }
    *reinterpret_cast<float4 *>(dst + int64_t(token)*dst_col_stride + col4) = make_float4(ab0, ab1, ab2, ab3);
}

// Compact 16-byte group descriptor for disjoint hot/cold TMA expert banks.
struct alignas(16) mmq_tma_hc_group {
    int16_t  local_expert;
    int16_t  ncols;
    int32_t  slot0;
    uint32_t tok_lo;
    uint32_t tok_hi;
};
static_assert(sizeof(mmq_tma_hc_group) == 16, "mmq_tma_hc_group must be 16 bytes");

static __device__ __forceinline__ int mmq_tma_hc_group_tok(const mmq_tma_hc_group & grp, const int col) {
    const uint32_t w = (col & 4) ? grp.tok_hi : grp.tok_lo;
    return (int) ((w >> ((col & 3) * 8)) & 0xFFu);
}

// In-register 64-point Sylvester Walsh-Hadamard transform (H_64 = S_64 / 8) on one warp (lane, lane + 32).
static __device__ __forceinline__ void mmq_tma_warp_fwht64(float & r0, float & r1, const int lane) {
    r0 *= 0.125f;
    r1 *= 0.125f;
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, r0, h);
        const float o1 = __shfl_xor_sync(0xffffffffu, r1, h);
        r0 = (lane & h) == 0 ? r0 + o0 : o0 - r0;
        r1 = (lane & h) == 0 ? r1 + o1 : o1 - r1;
    }
    const float a = r0;
    const float b = r1;
    r0 = a + b;
    r1 = a - b;
}

static __device__ __forceinline__ void mmq_tma_store_d4(
        const float4 xi, int4 * yg, const int lane6, const int g) {
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = warp_reduce_max<8>(amax);
    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x * d_inv);
    q.y = roundf(xi.y * d_inv);
    q.z = roundf(xi.z * d_inv);
    q.w = roundf(xi.w * d_inv);
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;
    int q_packed;
    memcpy(&q_packed, &q, sizeof(int));

    const int s = lane6 >> 3;
    const int t = lane6 & 3;
    const int h = (lane6 >> 2) & 1;
    reinterpret_cast<int *>(yg + (s >> 1)*WARP_SIZE + 4*g + t)[2*(s & 1) + h] = q_packed;
    if ((lane6 & 7) == 0) {
        reinterpret_cast<float *>(yg + 4*WARP_SIZE + 4*(g >> 1) + (s >> 1))[2*(s & 1) + (g & 1)] = d;
    }
}

// Quantize one 256-float unit in s_x into per-token D4 (Q3_K) or DS4 (Q4_K/Q5_K) layout (18 int4).
static __device__ __forceinline__ void mmq_tma_quantize_unit_token(
        const float * s_x, int4 * s_q, const int lane6, const bool ds4) {
    const float4 xi = *reinterpret_cast<const float4 *>(s_x + lane6*4);
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = warp_reduce_max<8>(amax);
    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x * d_inv);
    q.y = roundf(xi.y * d_inv);
    q.z = roundf(xi.z * d_inv);
    q.w = roundf(xi.w * d_inv);
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;
    int q_packed;
    memcpy(&q_packed, &q, sizeof(int));

    const int s = lane6 >> 3;
    const int t = lane6 & 3;
    const int h = (lane6 >> 2) & 1;
    reinterpret_cast<int *>(s_q)[16*(s >> 1) + 4*t + 2*(s & 1) + h] = q_packed;
    if (ds4) {
        const float sum = d * warp_reduce_sum<8>(float(q.x + q.y + q.z + q.w));
        if ((lane6 & 7) == 0) {
            reinterpret_cast<half2 *>(s_q + 16)[s] = make_half2(d, sum);
        }
    } else if ((lane6 & 7) == 0) {
        reinterpret_cast<float *>(s_q + 16)[s] = d;
    }
}

// Load per-token Q8_1 fragment (D4 or DS4, both 32-bit per sub-block) for one group and unit.
static __device__ __forceinline__ void mmq_tma_load_y_token_hc(
        mmq_tma_y_frag & yf, const int4 * q8_tokens, const mmq_tma_hc_group & grp,
        const int unit, const int nunits) {
    const int ncols = grp.ncols;
    const int g     = threadIdx.x >> 2;
    const int t     = threadIdx.x & 3;
    if (g < ncols) {
        const int tok_g = mmq_tma_hc_group_tok(grp, g);
        const int4 * qu = q8_tokens + (int64_t(tok_g)*nunits + unit)*MMQ_TMA_TOKEN_D4_INT4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            yf.qs[j] = qu[j*4 + t];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            yf.qs[j] = make_int4(0, 0, 0, 0);
        }
    }
    uint4 d0_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 d0_hi = make_uint4(0u, 0u, 0u, 0u);
    uint4 d1_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 d1_hi = make_uint4(0u, 0u, 0u, 0u);
    const int c0 = 2*t;
    const int c1 = 2*t + 1;
    if (c0 < ncols) {
        const int tok0 = mmq_tma_hc_group_tok(grp, c0);
        const uint4 * du0 = reinterpret_cast<const uint4 *>(
            q8_tokens + (int64_t(tok0)*nunits + unit)*MMQ_TMA_TOKEN_D4_INT4 + 16);
        d0_lo = du0[0];
        d0_hi = du0[1];
    }
    if (c1 < ncols) {
        const int tok1 = mmq_tma_hc_group_tok(grp, c1);
        const uint4 * du1 = reinterpret_cast<const uint4 *>(
            q8_tokens + (int64_t(tok1)*nunits + unit)*MMQ_TMA_TOKEN_D4_INT4 + 16);
        d1_lo = du1[0];
        d1_hi = du1[1];
    }
    *reinterpret_cast<uint4 *>(&yf.ds[0]) = make_uint4(d0_lo.x, d1_lo.x, d0_lo.y, d1_lo.y);
    *reinterpret_cast<uint4 *>(&yf.ds[1]) = make_uint4(d0_lo.z, d1_lo.z, d0_lo.w, d1_lo.w);
    *reinterpret_cast<uint4 *>(&yf.ds[2]) = make_uint4(d0_hi.x, d1_hi.x, d0_hi.y, d1_hi.y);
    *reinterpret_cast<uint4 *>(&yf.ds[3]) = make_uint4(d0_hi.z, d1_hi.z, d0_hi.w, d1_hi.w);
}

// Build disjoint hot and cold group lists and slot maps from global ids in one launch.
template <int WORDS>
static __global__ void mmq_tma_hc_build_work(
        const int32_t * ids,
        mmq_tma_hc_group * hot_groups,
        mmq_tma_hc_group * cold_groups,
        int32_t * base_slot_map,
        int32_t * bonus_slot_map,
        int32_t * meta_counts,
        const int n_entries, const uint3 n_used_fd, const int64_t ids_stride,
        const int32_t base_first, const int32_t base_count, const int32_t base_stride,
        const int32_t bonus_first, const int32_t bonus_count, const int32_t bonus_stride,
        const int npairs_hot_max, const int npairs_cold_max) {
    static_assert(MMQ_TMA_MAX_TOKENS <= 256, "mmq_tma_hc_group packs token indices as uint8_t");
    constexpr int MAX_BANK_EXPERTS = 512;

    __shared__ uint32_t tokens[MAX_BANK_EXPERTS * WORDS];
    __shared__ int32_t  grp0[MAX_BANK_EXPERTS];
    __shared__ int32_t  slot0_arr[MAX_BANK_EXPERTS];

    ggml_cuda_pdl_sync();

    const int tid = threadIdx.x;

    auto build_one = [&](const int bank_idx, const int32_t first, const int32_t count, const int32_t stride,
                         mmq_tma_hc_group * out_groups, int32_t * out_slot_map, const int npairs_max) {
        auto local_of = [&](const int i) -> int {
            const uint2 ts = fast_div_modulo(i, n_used_fd);
            const int32_t raw_e = ids[int64_t(ts.x)*ids_stride + ts.y];
            const int32_t d = raw_e - first;
            const int32_t l = d / stride;
            return (d >= 0 && l*stride == d && l < count) ? (int) l : -1;
        };

        for (int p = tid; p < npairs_max; p += blockDim.x) {
            out_groups[p] = {0, 0, 0, 0u, 0u};
        }
        for (int i = tid; i < WORDS*count; i += blockDim.x) {
            tokens[i] = 0u;
        }
        __syncthreads();

        int local_dup = 0;
        for (int i = tid; i < n_entries; i += blockDim.x) {
            const int l = local_of(i);
            if (l >= 0) {
                const int token = fastdiv(i, n_used_fd);
                const uint32_t bit = 1u << (token & 31);
                if (atomicOr(&tokens[WORDS*l + (token >> 5)], bit) & bit) {
                    local_dup = 1;
                }
            }
        }
        const bool dup = __syncthreads_or(local_dup) != 0;
        if (dup) {
            for (int l = tid; l < count; l += blockDim.x) {
                tokens[WORDS*l] = 0u;
            }
            __syncthreads();
            for (int i = tid; i < n_entries; i += blockDim.x) {
                const int l = local_of(i);
                if (l >= 0) {
                    atomicAdd(&tokens[WORDS*l], 1u);
                }
            }
            __syncthreads();
        }

        auto count_of = [&](const int l) {
            return dup ? (int) tokens[WORDS*l] : mmq_tma_id_popc<WORDS>(tokens + WORDS*l);
        };

        if (tid < WARP_SIZE) {
            const int per_lane = (count + WARP_SIZE - 1) / WARP_SIZE;
            const int e0       = min(tid * per_lane, count);
            const int e1       = min(e0 + per_lane, count);
            int sum_grp  = 0;
            int sum_slot = 0;
            for (int l = e0; l < e1; ++l) {
                const int cnt = count_of(l);
                const int ng  = (cnt + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
                sum_grp  += ng;
                sum_slot += cnt;
            }
            int p_grp  = warp_prefix_inclusive_sum<int>(sum_grp)  - sum_grp;
            int p_slot = warp_prefix_inclusive_sum<int>(sum_slot) - sum_slot;
            for (int l = e0; l < e1; ++l) {
                const int cnt = count_of(l);
                const int ng  = (cnt + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
                grp0[l]      = p_grp;
                slot0_arr[l] = p_slot;
                p_grp  += ng;
                p_slot += cnt;
            }
            if (tid == WARP_SIZE - 1) {
                meta_counts[bank_idx]     = p_grp;
                meta_counts[2 + bank_idx] = p_slot;
            }
        }
        __syncthreads();

        auto rank_of = [&](const int i, const int l, const int token) {
            if (!dup) {
                return mmq_tma_id_rank<WORDS>(tokens + WORDS*l, token);
            }
            int r = 0;
            for (int j = 0; j < i; ++j) {
                if (local_of(j) == l) {
                    ++r;
                }
            }
            return r;
        };

        for (int i = tid; i < n_entries; i += blockDim.x) {
            const int l = local_of(i);
            if (l < 0) {
                out_slot_map[i] = -1;
                continue;
            }
            const int token = fastdiv(i, n_used_fd);
            const int r     = rank_of(i, l, token);
            const int g_off = r / MMQ_FEW_NCOLS;
            const int col   = r % MMQ_FEW_NCOLS;
            const int g_idx = grp0[l] + g_off;
            const int slot  = slot0_arr[l] + r;

            out_slot_map[i] = slot;
            reinterpret_cast<uint8_t *>(&out_groups[g_idx].tok_lo)[col] = (uint8_t) token;
            if (col == 0) {
                out_groups[g_idx].local_expert = (int16_t) l;
                out_groups[g_idx].ncols        = (int16_t) min(count_of(l) - r, MMQ_FEW_NCOLS);
                out_groups[g_idx].slot0        = slot;
            }
        }
        __syncthreads();
    };

    build_one(0, base_first,  base_count,  base_stride,  hot_groups,  base_slot_map,  npairs_hot_max);
    build_one(1, bonus_first, bonus_count, bonus_stride, cold_groups, bonus_slot_map, npairs_cold_max);

    ggml_cuda_pdl_lc();
}

// Read cur once per (token, 256-unit) and quantize for hot bank and (optionally H_64-rotated) cold bank.
static __global__ void mmq_tma_hc_quantize_tokens(
        const float * GGML_CUDA_RESTRICT x,
        int4 * GGML_CUDA_RESTRICT q8_hot,
        int4 * GGML_CUDA_RESTRICT q8_cold,
        const int64_t s_tok, const int nunits,
        const bool hot_ds4, const bool cold_ds4, const bool bonus_fwht64) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    __shared__ float s_x[QK_K];
    __shared__ int4  s_q[MMQ_TMA_TOKEN_D4_INT4];

    const int tid  = threadIdx.x;
    const int w    = tid >> 5;
    const int lane = tid & 31;
    const int tok  = (int) blockIdx.x;
    const int unit = (int) blockIdx.y;

    const float * x_unit = x + int64_t(tok)*s_tok + int64_t(unit)*QK_K;
    const float x0 = x_unit[w*64 + lane];
    const float x1 = x_unit[w*64 + lane + 32];
    s_x[w*64 + lane]      = x0;
    s_x[w*64 + lane + 32] = x1;
    __syncthreads();

    if (tid < 64) {
        mmq_tma_quantize_unit_token(s_x, s_q, tid, hot_ds4);
    }
    __syncthreads();

    const int64_t out_off = (int64_t(tok)*nunits + unit)*MMQ_TMA_TOKEN_D4_INT4;
    if (tid < MMQ_TMA_TOKEN_D4_INT4) {
        q8_hot[out_off + tid] = s_q[tid];
    }

    if (q8_cold != nullptr) {
        __syncthreads();
        if (bonus_fwht64) {
            float r0 = x0;
            float r1 = x1;
            mmq_tma_warp_fwht64(r0, r1, lane);
            s_x[w*64 + lane]      = r0;
            s_x[w*64 + lane + 32] = r1;
            __syncthreads();
        }
        if (tid < 64) {
            mmq_tma_quantize_unit_token(s_x, s_q, tid, cold_ds4);
        }
        __syncthreads();
        if (tid < MMQ_TMA_TOKEN_D4_INT4) {
            q8_cold[out_off + tid] = s_q[tid];
        }
    }
}

// Persistent TMA gate/up + SITU for one hot/cold bank (Q3_K or Q4_K, NUNITS in {1, 18}).
template <ggml_type type, int NWARPS, int NUNITS>
static __global__ __launch_bounds__(NWARPS*WARP_SIZE, 1)
void mul_mat_q_tma_hc_gate_up_situ(
        const __grid_constant__ CUtensorMap map,
        const int4 * q8_tokens,
        float * glu_out,
        const mmq_tma_hc_group * groups,
        const int32_t * meta_counts,
        const int bank_idx,
        const int n_ff,
        const int64_t expert_chunks, const int64_t half_chunks,
        const float beta, const float lb,
        unsigned int * l2_issue_stop, const int narrow_max) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_BLACKWELL
    static_assert(type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K, "unsupported gate/up TMA type");
    static_assert(NWARPS >= 4, "gate/up epilogue requires at least 4 warps");
    constexpr int UNIT_BYTES    = type == GGML_TYPE_Q3_K ? MMQ_TMA_UNIT_BYTES : MMQ_TMA_Q4K_UNIT_BYTES;
    constexpr int ROW_BYTES     = NUNITS * UNIT_BYTES;
    constexpr int TILE_BYTES    = MMQ_TMA_TILE_ROWS * ROW_BYTES;
    constexpr int TILE_STRIDE   = ((TILE_BYTES + 127) / 128) * 128;
    constexpr int BOX_ROWS      = type == GGML_TYPE_Q3_K ? (2 * NUNITS) : (NUNITS == 18 ? 32 : MMQ_TMA_TILE_ROWS);
    constexpr int REDUCE_FLOATS = NWARPS * 4 * WARP_SIZE;
    constexpr int MAX_UPW       = (NUNITS + NWARPS - 1) / NWARPS;

    extern __shared__ __align__(128) char s_dyn[];
    char *     s_gate   = s_dyn;
    char *     s_up     = s_dyn + TILE_STRIDE;
    uint64_t * bar      = reinterpret_cast<uint64_t *>(s_dyn + 2*TILE_STRIDE);
    float *    buf_gate = reinterpret_cast<float *>(bar + 2);
    float *    buf_up   = buf_gate + REDUCE_FLOATS;

    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid  = warp*WARP_SIZE + lane;

    ggml_cuda_pdl_sync();

    if (l2_issue_stop != nullptr && blockIdx.x == 0 && tid == 0) {
        atomicAdd(l2_issue_stop, 1u);
    }

    const int ngroups     = meta_counts[bank_idx];
    const int n_row_tiles = n_ff / MMQ_TMA_TILE_ROWS;
    const int total_tiles = ngroups * n_row_tiles;
    const int t_begin     = (int) ((int64_t(total_tiles) * blockIdx.x) / gridDim.x);
    const int t_end       = (int) ((int64_t(total_tiles) * (blockIdx.x + 1)) / gridDim.x);
    if (t_begin >= t_end) {
        ggml_cuda_pdl_lc();
        return;
    }

    const uint64_t policy = mmq_tma_evict_first();
    if (tid == 0) {
        mmq_tma_mbar_init(&bar[0]);
        mmq_tma_mbar_init(&bar[1]);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    auto issue_gate = [&](const int t_idx) {
        const int g_idx = t_idx / n_row_tiles;
        const int rt    = t_idx % n_row_tiles;
        const int e     = (int) groups[g_idx].local_expert;
        const int cg    = (int) (int64_t(e)*expert_chunks + int64_t(rt)*BOX_ROWS);
        mmq_tma_mbar_expect(&bar[0], (uint32_t) TILE_BYTES);
        mmq_tma_load(s_gate, &map, 0, cg, &bar[0], policy);
    };
    auto issue_up = [&](const int t_idx) {
        const int g_idx = t_idx / n_row_tiles;
        const int rt    = t_idx % n_row_tiles;
        const int e     = (int) groups[g_idx].local_expert;
        const int cu    = (int) (int64_t(e)*expert_chunks + half_chunks + int64_t(rt)*BOX_ROWS);
        mmq_tma_mbar_expect(&bar[1], (uint32_t) TILE_BYTES);
        mmq_tma_load(s_up, &map, 0, cu, &bar[1], policy);
    };

    if (tid == 0) {
        issue_gate(t_begin);
        issue_up(t_begin);
    }
    __syncthreads();

    uint32_t p0 = 0;
    uint32_t p1 = 0;
    int cached_g = -1;
    mmq_tma_y_frag yf_cache[MAX_UPW];

    for (int t = t_begin; t < t_end; ++t) {
        const int g_idx = t / n_row_tiles;
        const int rt    = t % n_row_tiles;
        const int row0  = rt * MMQ_TMA_TILE_ROWS;
        const mmq_tma_hc_group grp = groups[g_idx];
        const int ncols = (int) grp.ncols;
        const int slot0 = grp.slot0;
        const bool use_narrow = ncols <= narrow_max;

        if (g_idx != cached_g) {
#pragma unroll
            for (int u = 0; u < MAX_UPW; ++u) {
                const int iu = warp + u*NWARPS;
                if (iu < NUNITS) {
                    mmq_tma_load_y_token_hc(yf_cache[u], q8_tokens, grp, iu, NUNITS);
                }
            }
            cached_g = g_idx;
        }

        mmq_tma_mbar_wait(&bar[0], p0);
        p0 ^= 1;

        float sum_g[4] = {0.0f};
#pragma unroll
        for (int u = 0; u < MAX_UPW; ++u) {
            const int iu = warp + u*NWARPS;
            if (iu < NUNITS) {
                const char * const xg[2] = {
                    s_gate + (lane/4 + 0)*ROW_BYTES + iu*UNIT_BYTES,
                    s_gate + (lane/4 + 8)*ROW_BYTES + iu*UNIT_BYTES,
                };
                if constexpr (type == GGML_TYPE_Q3_K) {
                    if (use_narrow && ncols == 1) {
                        mmq_tma_vec_dot_q3_K<1>(xg, yf_cache[u], sum_g);
                    } else {
                        mmq_tma_vec_dot_q3_K<8>(xg, yf_cache[u], sum_g);
                    }
                } else {
                    if (use_narrow && ncols == 1) {
                        mmq_tma_vec_dot_q45_K<GGML_TYPE_Q4_K, 1>(xg, yf_cache[u], sum_g);
                    } else {
                        mmq_tma_vec_dot_q45_K<GGML_TYPE_Q4_K, 8>(xg, yf_cache[u], sum_g);
                    }
                }
            }
        }
        __syncthreads();

        if (tid == 0 && t + 1 < t_end) {
            issue_gate(t + 1);
        }

        mmq_tma_mbar_wait(&bar[1], p1);
        p1 ^= 1;

        float sum_u[4] = {0.0f};
#pragma unroll
        for (int u = 0; u < MAX_UPW; ++u) {
            const int iu = warp + u*NWARPS;
            if (iu < NUNITS) {
                const char * const xu[2] = {
                    s_up + (lane/4 + 0)*ROW_BYTES + iu*UNIT_BYTES,
                    s_up + (lane/4 + 8)*ROW_BYTES + iu*UNIT_BYTES,
                };
                if constexpr (type == GGML_TYPE_Q3_K) {
                    if (use_narrow && ncols == 1) {
                        mmq_tma_vec_dot_q3_K<1>(xu, yf_cache[u], sum_u);
                    } else {
                        mmq_tma_vec_dot_q3_K<8>(xu, yf_cache[u], sum_u);
                    }
                } else {
                    if (use_narrow && ncols == 1) {
                        mmq_tma_vec_dot_q45_K<GGML_TYPE_Q4_K, 1>(xu, yf_cache[u], sum_u);
                    } else {
                        mmq_tma_vec_dot_q45_K<GGML_TYPE_Q4_K, 8>(xu, yf_cache[u], sum_u);
                    }
                }
            }
        }

        if (use_narrow) {
            const int g     = lane >> 2;
            const int t_sub = lane & 3;
            if (2*t_sub < ncols) {
                float * bg = buf_gate + warp*128;
                float * bu = buf_up   + warp*128;
                const int p00 = mmq_tma_smem_pos8(2*t_sub + 0, g + 0);
                const int p08 = mmq_tma_smem_pos8(2*t_sub + 0, g + 8);
                bg[p00] = sum_g[0];
                bg[p08] = sum_g[2];
                bu[p00] = sum_u[0];
                bu[p08] = sum_u[2];
                if (2*t_sub + 1 < ncols) {
                    const int p10 = mmq_tma_smem_pos8(2*t_sub + 1, g + 0);
                    const int p18 = mmq_tma_smem_pos8(2*t_sub + 1, g + 8);
                    bg[p10] = sum_g[1];
                    bg[p18] = sum_g[3];
                    bu[p10] = sum_u[1];
                    bu[p18] = sum_u[3];
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                buf_gate[(warp*4 + i)*WARP_SIZE + lane] = sum_g[i];
                buf_up[(warp*4 + i)*WARP_SIZE + lane]   = sum_u[i];
            }
        }
        __syncthreads();

        if (tid == 0 && t + 1 < t_end) {
            issue_up(t + 1);
        }

        if (use_narrow) {
            if (2*warp < ncols) {
                const int col = 2*warp + (lane >> 4);
                const int row = lane & 15;
                if (col < ncols && row0 + row < n_ff) {
                    const int pos = (warp << 5) | (lane ^ (warp << 3));
                    float g = buf_gate[pos];
                    float u = buf_up[pos];
#pragma unroll
                    for (int w = 1; w < NWARPS; ++w) {
                        g += buf_gate[w*128 + pos];
                        u += buf_up[w*128 + pos];
                    }
                    glu_out[int64_t(slot0 + col)*n_ff + row0 + row] = ggml_cuda_op_situ_single(g, u, beta, lb);
                }
            }
        } else if (warp < 4) {
            const int l = warp;
            float g = buf_gate[l*WARP_SIZE + lane];
            float u = buf_up[l*WARP_SIZE + lane];
#pragma unroll
            for (int w = 1; w < NWARPS; ++w) {
                g += buf_gate[(w*4 + l)*WARP_SIZE + lane];
                u += buf_up[(w*4 + l)*WARP_SIZE + lane];
            }
            const int i = row0 + tile<16, 8, int>::get_i(l);
            const int j = tile<16, 8, int>::get_j(l);
            if (i < n_ff && j < ncols) {
                glu_out[int64_t(slot0 + j)*n_ff + i] = ggml_cuda_op_situ_single(g, u, beta, lb);
            }
        }
    }

    ggml_cuda_pdl_lc();
#else
    GGML_UNUSED_VARS(map, q8_tokens, glu_out, groups, meta_counts, bank_idx, n_ff,
        expert_chunks, half_chunks, beta, lb, l2_issue_stop, narrow_max);
    NO_DEVICE_CODE;
#endif
}

// Quantize post-SITU glu of one bank into Q8_1 (D4 or DS4), optionally applying FP32 block-64 FWHT first.
template <bool DS4_OUT, bool DO_FWHT64>
static __global__ void mmq_tma_hc_quantize_down(
        const float * glu,
        int4 * src1_q,
        const mmq_tma_hc_group * groups,
        const int32_t * meta_counts,
        const int bank_idx, const int n_ff, const int nunits, const int narrow_max) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int p = (int) blockIdx.x;
    const int u = (int) blockIdx.y;
    if (p >= meta_counts[bank_idx]) {
        return;
    }
    const mmq_tma_hc_group grp = groups[p];
    const int ncols = (int) grp.ncols;
    if (ncols <= 0) {
        return;
    }
    const bool use_narrow = ncols <= narrow_max;

    __shared__ float s_x[QK_K];
    __shared__ int4  s_q[MMQ_FEW_Q8_1_INT4];

    const int tid  = threadIdx.x;
    const int w    = tid >> 5;
    const int lane = tid & 31;

    for (int g = 0; g < ncols; ++g) {
        const float * row = glu + int64_t(grp.slot0 + g)*n_ff + int64_t(u)*QK_K;
        float r0 = row[w*64 + lane];
        float r1 = row[w*64 + lane + 32];
        if constexpr (DO_FWHT64) {
            mmq_tma_warp_fwht64(r0, r1, lane);
        }
        s_x[w*64 + lane]      = r0;
        s_x[w*64 + lane + 32] = r1;
        __syncthreads();

        if (tid < 64) {
            const float4 xi = *reinterpret_cast<const float4 *>(s_x + tid*4);
            if constexpr (DS4_OUT) {
                mmq_tma_store_ds4(xi, s_q, tid, g);
            } else {
                mmq_tma_store_d4(xi, s_q, tid, g);
            }
        }
        __syncthreads();
    }

    int4 * dst = src1_q + (int64_t(p)*nunits + u)*MMQ_FEW_Q8_1_INT4;
    mmq_tma_flush_ds4_unit(s_q, dst, tid, ncols, use_narrow);
}

// Persistent 2-slot double-buffered TMA down projection for one hot/cold bank (Q3_K, Q4_K, or Q5_K; NWARPS == nunits).
template <ggml_type type, int NWARPS, int OCC>
static __global__ __launch_bounds__(NWARPS*WARP_SIZE, OCC)
void mul_mat_q_tma_hc_down(
        const __grid_constant__ CUtensorMap map,
        const int4 * y,
        float * tmp_down,
        const mmq_tma_hc_group * groups,
        const int32_t * meta_counts,
        const int bank_idx,
        const int nrows_x, const int64_t expert_chunks,
        unsigned int * l2_issue_stop, const int narrow_max) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_BLACKWELL
    static_assert(type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K, "unsupported down TMA type");
    constexpr int UNIT_BYTES    = type == GGML_TYPE_Q3_K ? MMQ_TMA_UNIT_BYTES :
                                  (type == GGML_TYPE_Q4_K ? MMQ_TMA_Q4K_UNIT_BYTES : MMQ_TMA_Q5K_UNIT_BYTES);
    constexpr int ROW_BYTES     = NWARPS * UNIT_BYTES;
    constexpr int TILE_BYTES    = MMQ_TMA_TILE_ROWS * ROW_BYTES;
    constexpr int TILE_STRIDE   = ((TILE_BYTES + 127) / 128) * 128;
    constexpr int BOX_ROWS      = type == GGML_TYPE_Q3_K ? (2 * NWARPS) : MMQ_TMA_TILE_ROWS;
    constexpr int REDUCE_FLOATS = NWARPS > 1 ? (NWARPS - 1)*4*WARP_SIZE : 0;

    extern __shared__ __align__(128) char s_dyn[];
    char *     s_buf0   = s_dyn;
    char *     s_buf1   = s_dyn + TILE_STRIDE;
    uint64_t * bar      = reinterpret_cast<uint64_t *>(s_dyn + 2*TILE_STRIDE);
    float *    buf_sum0 = reinterpret_cast<float *>(bar + 2);
    float *    buf_sum1 = buf_sum0 + REDUCE_FLOATS;

    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid  = warp*WARP_SIZE + lane;

    ggml_cuda_pdl_sync();

    if (l2_issue_stop != nullptr && blockIdx.x == 0 && tid == 0) {
        atomicAdd(l2_issue_stop, 1u);
    }

    const int ngroups     = meta_counts[bank_idx];
    const int n_row_tiles = nrows_x / MMQ_TMA_TILE_ROWS;
    const int total_tiles = ngroups * n_row_tiles;
    const int t_begin     = (int) ((int64_t(total_tiles) * blockIdx.x) / gridDim.x);
    const int t_end       = (int) ((int64_t(total_tiles) * (blockIdx.x + 1)) / gridDim.x);
    if (t_begin >= t_end) {
        ggml_cuda_pdl_lc();
        return;
    }

    const uint64_t policy = mmq_tma_evict_first();
    if (tid == 0) {
        mmq_tma_mbar_init(&bar[0]);
        mmq_tma_mbar_init(&bar[1]);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    auto issue_tile = [&](const int t_idx, char * s_dst, uint64_t * bar_dst) {
        const int g_idx = t_idx / n_row_tiles;
        const int rt    = t_idx % n_row_tiles;
        const int e     = (int) groups[g_idx].local_expert;
        const int y_row = (int) (int64_t(e)*expert_chunks + int64_t(rt)*BOX_ROWS);
        mmq_tma_mbar_expect(bar_dst, (uint32_t) TILE_BYTES);
        mmq_tma_load(s_dst, &map, 0, y_row, bar_dst, policy);
    };

    if (tid == 0) {
        issue_tile(t_begin, s_buf0, &bar[0]);
    }
    __syncthreads();

    uint32_t par0 = 0;
    uint32_t par1 = 0;
    int cur = 0;
    int cached_g = -1;
    mmq_tma_y_frag yf;

    for (int t = t_begin; t < t_end; ++t) {
        if (tid == 0 && t + 1 < t_end) {
            issue_tile(t + 1, cur == 0 ? s_buf1 : s_buf0, cur == 0 ? &bar[1] : &bar[0]);
        }

        const int g_idx = t / n_row_tiles;
        const int rt    = t % n_row_tiles;
        const int row0  = rt * MMQ_TMA_TILE_ROWS;
        const mmq_tma_hc_group grp = groups[g_idx];
        const int ncols = (int) grp.ncols;
        const int slot0 = grp.slot0;
        const bool use_narrow = ncols <= narrow_max;

        if (g_idx != cached_g) {
            const int4 * y_ptr = y + (int64_t(g_idx)*NWARPS + warp)*MMQ_FEW_Q8_1_INT4;
            if (use_narrow) {
                mmq_tma_load_y_cols(yf, y_ptr, ncols);
            } else {
                mmq_tma_load_y(yf, y_ptr);
            }
            cached_g = g_idx;
        }

        if (cur == 0) {
            mmq_tma_mbar_wait(&bar[0], par0);
            par0 ^= 1;
        } else {
            mmq_tma_mbar_wait(&bar[1], par1);
            par1 ^= 1;
        }

        float sum[4] = {0.0f};
        const char * s_cur = cur == 0 ? s_buf0 : s_buf1;
        const char * const xr[2] = {
            s_cur + (lane/4 + 0)*ROW_BYTES + warp*UNIT_BYTES,
            s_cur + (lane/4 + 8)*ROW_BYTES + warp*UNIT_BYTES,
        };
        if constexpr (type == GGML_TYPE_Q3_K) {
            if (use_narrow && ncols == 1) {
                mmq_tma_vec_dot_q3_K<1>(xr, yf, sum);
            } else {
                mmq_tma_vec_dot_q3_K<8>(xr, yf, sum);
            }
        } else {
            if (use_narrow && ncols == 1) {
                mmq_tma_vec_dot_q45_K<type, 1>(xr, yf, sum);
            } else {
                mmq_tma_vec_dot_q45_K<type, 8>(xr, yf, sum);
            }
        }

        float * buf_sum = cur == 0 ? buf_sum0 : buf_sum1;
        if constexpr (NWARPS >= 2) {
            if (use_narrow) {
                const int g     = lane >> 2;
                const int t_sub = lane & 3;
                const int p00   = mmq_tma_smem_pos8(2*t_sub + 0, g + 0);
                const int p08   = mmq_tma_smem_pos8(2*t_sub + 0, g + 8);
                const int p10   = mmq_tma_smem_pos8(2*t_sub + 1, g + 0);
                const int p18   = mmq_tma_smem_pos8(2*t_sub + 1, g + 8);
                if (warp > 0 && 2*t_sub < ncols) {
                    float * bw = buf_sum + (warp - 1)*128;
                    bw[p00] = sum[0];
                    bw[p08] = sum[2];
                    if (2*t_sub + 1 < ncols) {
                        bw[p10] = sum[1];
                        bw[p18] = sum[3];
                    }
                }
                __syncthreads();

                if (warp == 0) {
                    if (2*t_sub < ncols) {
#pragma unroll
                        for (int w = 0; w < NWARPS - 1; ++w) {
                            const float * bw = buf_sum + w*128;
                            sum[0] += bw[p00];
                            sum[2] += bw[p08];
                            if (2*t_sub + 1 < ncols) {
                                sum[1] += bw[p10];
                                sum[3] += bw[p18];
                            }
                        }
                        buf_sum[p00] = sum[0];
                        buf_sum[p08] = sum[2];
                        if (2*t_sub + 1 < ncols) {
                            buf_sum[p10] = sum[1];
                            buf_sum[p18] = sum[3];
                        }
                    }
                    __syncwarp();
                    const int np = (ncols + 1) >> 1;
                    for (int pr = 0; pr < np; ++pr) {
                        const int col = 2*pr + (lane >> 4);
                        const int row = lane & 15;
                        if (col < ncols && row0 + row < nrows_x) {
                            const int pos = (pr << 5) | (lane ^ (pr << 3));
                            tmp_down[int64_t(slot0 + col)*nrows_x + row0 + row] = buf_sum[pos];
                        }
                    }
                }
                cur ^= 1;
                continue;
            }
        }

        if (warp > 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                buf_sum[((warp - 1)*4 + i)*WARP_SIZE + lane] = sum[i];
            }
        }
        __syncthreads();

        if (warp == 0) {
#pragma unroll
            for (int w = 0; w < NWARPS - 1; ++w) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum[i] += buf_sum[(w*4 + i)*WARP_SIZE + lane];
                }
            }
            if (use_narrow && ncols == 1) {
                if ((lane & 3) == 0) {
                    const int g = lane >> 2;
                    float * dcol = tmp_down + int64_t(slot0)*nrows_x + row0;
                    if (row0 + g < nrows_x) {
                        dcol[g] = sum[0];
                    }
                    if (row0 + g + 8 < nrows_x) {
                        dcol[g + 8] = sum[2];
                    }
                }
            } else {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int i = row0 + tile<16, 8, int>::get_i(l);
                    const int j = tile<16, 8, int>::get_j(l);
                    if (i < nrows_x && j < ncols) {
                        tmp_down[int64_t(slot0 + j)*nrows_x + i] = sum[l];
                    }
                }
            }
        }
        cur ^= 1;
    }

    ggml_cuda_pdl_lc();
#else
    GGML_UNUSED_VARS(map, y, tmp_down, groups, meta_counts, bank_idx, nrows_x, expert_chunks, l2_issue_stop, narrow_max);
    NO_DEVICE_CODE;
#endif
}

template <ggml_type type, int NWARPS>
static constexpr int mmq_tma_hc_down_occ() {
    constexpr int unit_bytes  = type == GGML_TYPE_Q3_K ? MMQ_TMA_UNIT_BYTES :
                                (type == GGML_TYPE_Q4_K ? MMQ_TMA_Q4K_UNIT_BYTES : MMQ_TMA_Q5K_UNIT_BYTES);
    constexpr int row_bytes   = NWARPS * unit_bytes;
    constexpr int tile_stride = ((MMQ_TMA_TILE_ROWS * row_bytes + 127) / 128) * 128;
    constexpr int smem        = 2*tile_stride + 2*(int) sizeof(uint64_t) +
                                2*(NWARPS > 1 ? (NWARPS - 1) : 0)*4*WARP_SIZE*(int) sizeof(float);
    constexpr int occ         = (100 * 1024) / (smem + 1024);
    return occ < 1 ? 1 : (occ > 4 ? 4 : occ);
}

template <ggml_type type, int NWARPS>
static void launch_mul_mat_q_tma_hc_down(
        const int device, const CUtensorMap & map, const int4 * y, float * tmp_down,
        const mmq_tma_hc_group * groups, const int32_t * meta_counts, const int bank_idx,
        const int nrows_x, const int64_t expert_chunks, const int npairs_max,
        unsigned int * l2_issue_stop, const int narrow_max, const int eff_nsm, cudaStream_t stream) {
    constexpr int OCC         = mmq_tma_hc_down_occ<type, NWARPS>();
    constexpr int unit_bytes  = type == GGML_TYPE_Q3_K ? MMQ_TMA_UNIT_BYTES :
                                (type == GGML_TYPE_Q4_K ? MMQ_TMA_Q4K_UNIT_BYTES : MMQ_TMA_Q5K_UNIT_BYTES);
    constexpr int tile_stride = ((MMQ_TMA_TILE_ROWS * NWARPS * unit_bytes + 127) / 128) * 128;
    constexpr size_t smem     = (size_t) (2*tile_stride) + 2*sizeof(uint64_t) +
                                (size_t) (2*(NWARPS > 1 ? (NWARPS - 1) : 0)*4*WARP_SIZE)*sizeof(float);
    static std::atomic<int> max_smem[GGML_CUDA_MAX_DEVICES];
    mmq_tma_ensure_smem(device, mul_mat_q_tma_hc_down<type, NWARPS, OCC>, max_smem, smem);

    const int max_tiles = (nrows_x / MMQ_TMA_TILE_ROWS) * npairs_max;
    const int grid_x    = std::max(1, std::min(eff_nsm * OCC, max_tiles));
    const ggml_cuda_kernel_launch_params p_dn(
        dim3((unsigned) grid_x, 1, 1), dim3(WARP_SIZE, NWARPS, 1), smem, stream);
    ggml_cuda_kernel_launch(mul_mat_q_tma_hc_down<type, NWARPS, OCC>, p_dn,
        map, y, tmp_down, groups, meta_counts, bank_idx, nrows_x, expert_chunks, l2_issue_stop, narrow_max);
}

template <ggml_type type>
static void dispatch_mul_mat_q_tma_hc_down(
        const int device, const CUtensorMap & map, const int4 * y, float * tmp_down,
        const mmq_tma_hc_group * groups, const int32_t * meta_counts, const int bank_idx,
        const int nrows_x, const int64_t expert_chunks, const int nunits, const int npairs_max,
        unsigned int * l2_issue_stop, const int narrow_max, const int eff_nsm, cudaStream_t stream) {
    switch (nunits) {
        case 1: launch_mul_mat_q_tma_hc_down<type, 1>(device, map, y, tmp_down, groups, meta_counts, bank_idx, nrows_x, expert_chunks, npairs_max, l2_issue_stop, narrow_max, eff_nsm, stream); break;
        case 2: launch_mul_mat_q_tma_hc_down<type, 2>(device, map, y, tmp_down, groups, meta_counts, bank_idx, nrows_x, expert_chunks, npairs_max, l2_issue_stop, narrow_max, eff_nsm, stream); break;
        case 3: launch_mul_mat_q_tma_hc_down<type, 3>(device, map, y, tmp_down, groups, meta_counts, bank_idx, nrows_x, expert_chunks, npairs_max, l2_issue_stop, narrow_max, eff_nsm, stream); break;
        case 4: launch_mul_mat_q_tma_hc_down<type, 4>(device, map, y, tmp_down, groups, meta_counts, bank_idx, nrows_x, expert_chunks, npairs_max, l2_issue_stop, narrow_max, eff_nsm, stream); break;
        case 6: launch_mul_mat_q_tma_hc_down<type, 6>(device, map, y, tmp_down, groups, meta_counts, bank_idx, nrows_x, expert_chunks, npairs_max, l2_issue_stop, narrow_max, eff_nsm, stream); break;
        case 9: launch_mul_mat_q_tma_hc_down<type, 9>(device, map, y, tmp_down, groups, meta_counts, bank_idx, nrows_x, expert_chunks, npairs_max, l2_issue_stop, narrow_max, eff_nsm, stream); break;
        default: GGML_ABORT("unexpected nunits %d for hot/cold down TMA", nunits);
    }
}

static bool mmq_tma_hc_gu_ok(const ggml_tensor * w, const int64_t n_embd, const size_t max_smem,
                             int & chunk_bytes, int & box_rows) {
    if (w->type != GGML_TYPE_Q3_K && w->type != GGML_TYPE_Q4_K) {
        return false;
    }
    if (w->ne[0] != n_embd || (n_embd % QK_K) != 0 || w->ne[2] < 1 || w->ne[2] > 512 || w->ne[3] != 1) {
        return false;
    }
    const int u = (int) (n_embd / QK_K);
    if (u != 1 && u != MMQ_TMA_UNITS) {
        return false;
    }
    const int64_t n_ff = w->ne[1] / 2;
    if (w->ne[1] != 2*n_ff || n_ff <= 0 || (n_ff % MMQ_TMA_TILE_ROWS) != 0) {
        return false;
    }
    const int unit_bytes = w->type == GGML_TYPE_Q3_K ? MMQ_TMA_UNIT_BYTES : MMQ_TMA_Q4K_UNIT_BYTES;
    const int row_bytes  = u * unit_bytes;
    chunk_bytes = w->type == GGML_TYPE_Q3_K ? MMQ_TMA_CHUNK : (u == MMQ_TMA_UNITS ? 9*MMQ_TMA_Q4K_UNIT_BYTES : row_bytes);
    box_rows    = w->type == GGML_TYPE_Q3_K ? (2 * u) : (u == MMQ_TMA_UNITS ? 32 : MMQ_TMA_TILE_ROWS);
    if (w->nb[0] != ggml_type_size(w->type) || w->nb[1] != (size_t) row_bytes ||
            (w->nb[2] % (size_t) chunk_bytes) != 0 || ((n_ff * (int64_t) row_bytes) % chunk_bytes) != 0 ||
            !ggml_is_contiguous(w) || ((uintptr_t) w->data % 16) != 0) {
        return false;
    }
    const int nwarps      = u == MMQ_TMA_UNITS ? MMQ_TMA_Q3K_NWARPS : 4;
    const int tile_stride = ((MMQ_TMA_TILE_ROWS * row_bytes + 127) / 128) * 128;
    const size_t need     = (size_t) (2*tile_stride) + 2*sizeof(uint64_t) + (size_t) (2*nwarps*4*WARP_SIZE)*sizeof(float);
    return need <= max_smem;
}

static bool mmq_tma_hc_dn_ok(const ggml_tensor * w, const int64_t n_ff, const int64_t n_embd,
                             const int64_t n_exp, const size_t max_smem,
                             int & nunits, int & chunk_bytes, int & box_rows) {
    if (w->type != GGML_TYPE_Q3_K && w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K) {
        return false;
    }
    if (w->ne[0] != n_ff || (n_ff % QK_K) != 0 || w->ne[1] != n_embd ||
            (n_embd % MMQ_TMA_TILE_ROWS) != 0 || w->ne[2] != n_exp || w->ne[3] != 1) {
        return false;
    }
    const int u = (int) (n_ff / QK_K);
    if (u != 1 && u != 2 && u != 3 && u != 4 && u != 6 && u != 9) {
        return false;
    }
    const int unit_bytes = w->type == GGML_TYPE_Q3_K ? MMQ_TMA_UNIT_BYTES :
                           (w->type == GGML_TYPE_Q4_K ? MMQ_TMA_Q4K_UNIT_BYTES : MMQ_TMA_Q5K_UNIT_BYTES);
    const int row_bytes  = u * unit_bytes;
    chunk_bytes = w->type == GGML_TYPE_Q3_K ? MMQ_TMA_CHUNK : row_bytes;
    box_rows    = w->type == GGML_TYPE_Q3_K ? (2 * u) : MMQ_TMA_TILE_ROWS;
    if (chunk_bytes / 8 > MMQ_TMA_Q45_MAX_BOX_U64 ||
            w->nb[0] != ggml_type_size(w->type) || w->nb[1] != (size_t) row_bytes ||
            (w->nb[2] % (size_t) chunk_bytes) != 0 ||
            !ggml_is_contiguous(w) || ((uintptr_t) w->data % 16) != 0) {
        return false;
    }
    const int tile_stride = ((MMQ_TMA_TILE_ROWS * row_bytes + 127) / 128) * 128;
    const size_t need     = (size_t) (2*tile_stride) + 2*sizeof(uint64_t) +
                            (size_t) (2*(u > 1 ? (u - 1) : 0)*4*WARP_SIZE)*sizeof(float);
    if (need > max_smem) {
        return false;
    }
    nunits = u;
    return true;
}

// Disjoint-range / mixed-type hot-cold TMA path with fused block-64 FWHT64 on the cold bank.
static bool mmq_tma_moe_expert_banks_hot_cold(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int max_tokens) {
    const ggml_tensor * gu_base  = dst->src[0];
    const ggml_tensor * gu_bonus = dst->src[1];
    const ggml_tensor * dn_base  = dst->src[2];
    const ggml_tensor * dn_bonus = dst->src[3];
    const ggml_tensor * cur      = dst->src[4];
    const ggml_tensor * ids      = dst->src[5];
    const ggml_tensor * weights  = dst->src[6];

    if (!gu_base || !gu_bonus || !dn_base || !dn_bonus || !cur || !ids || !weights) {
        return false;
    }

    const int32_t bank_flags = ggml_get_op_params_i32(dst, 7);
    if ((bank_flags & ~GGML_MOE_EXPERT_BANKS_FLAG_BONUS_FWHT64) != 0) {
        return false;
    }
    const bool bonus_fwht64 = (bank_flags & GGML_MOE_EXPERT_BANKS_FLAG_BONUS_FWHT64) != 0;

    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const int64_t n_embd    = dst->ne[0];
    const int64_t n_tokens  = dst->ne[1];
    const int64_t n_used    = ids->ne[0];
    const int64_t n_ff_hot  = gu_base->ne[1] / 2;
    const int64_t n_ff_cold = gu_bonus->ne[1] / 2;

    if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->ne[1] != n_tokens ||
            ids->ne[2] != 1 || ids->ne[3] != 1 ||
            (n_tokens > 1 && (ids->nb[1] % sizeof(int32_t)) != 0) ||
            n_used < 1 || n_used > 16 || n_tokens < 1 || n_tokens > max_tokens) {
        return false;
    }
    const int64_t ids_stride = n_tokens == 1 ? n_used : (int64_t) (ids->nb[1] / sizeof(int32_t));
    const bool cur_3d = cur->ne[1] == 1 && cur->ne[2] == n_tokens && cur->ne[3] == 1;
    const bool cur_2d = cur->ne[1] == n_tokens && cur->ne[2] == 1 && cur->ne[3] == 1;
    if (cur->type != GGML_TYPE_F32 || cur->ne[0] != n_embd || cur->nb[0] != sizeof(float) ||
            (!cur_3d && !cur_2d) || ((uintptr_t) cur->data % 16) != 0) {
        return false;
    }
    const size_t cur_tok_nb = n_tokens == 1 ? (size_t) n_embd * sizeof(float) : (cur_3d ? cur->nb[2] : cur->nb[1]);
    if ((cur_tok_nb % 16) != 0 || cur_tok_nb < (size_t) n_embd * sizeof(float)) {
        return false;
    }
    if (weights->type != GGML_TYPE_F32 || weights->nb[0] != sizeof(float) ||
            weights->ne[0] != 1 || weights->ne[1] != n_used || weights->ne[2] != n_tokens || weights->ne[3] != 1 ||
            (n_used > 1 && (weights->nb[1] % sizeof(float)) != 0) ||
            (n_tokens > 1 && (weights->nb[2] % sizeof(float)) != 0)) {
        return false;
    }
    const int64_t weights_s1 = n_used > 1 ? (int64_t) (weights->nb[1] / sizeof(float)) : 0;
    const int64_t weights_s2 = n_tokens > 1 ? (int64_t) (weights->nb[2] / sizeof(float)) : 0;
    if (dst->type != GGML_TYPE_F32 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            !ggml_is_contiguous(dst) || ((uintptr_t) dst->data % 16) != 0 || (n_embd & 3) != 0) {
        return false;
    }

    int gu_hot_chunk = 0, gu_hot_box = 0;
    int gu_cld_chunk = 0, gu_cld_box = 0;
    int dn_hot_u = 0, dn_hot_chunk = 0, dn_hot_box = 0;
    int dn_cld_u = 0, dn_cld_chunk = 0, dn_cld_box = 0;
    if (!mmq_tma_hc_gu_ok(gu_base,  n_embd, dev.smpbo, gu_hot_chunk, gu_hot_box) ||
        !mmq_tma_hc_gu_ok(gu_bonus, n_embd, dev.smpbo, gu_cld_chunk, gu_cld_box) ||
        !mmq_tma_hc_dn_ok(dn_base,  n_ff_hot,  n_embd, gu_base->ne[2],  dev.smpbo, dn_hot_u, dn_hot_chunk, dn_hot_box) ||
        !mmq_tma_hc_dn_ok(dn_bonus, n_ff_cold, n_embd, gu_bonus->ne[2], dev.smpbo, dn_cld_u, dn_cld_chunk, dn_cld_box)) {
        return false;
    }

    const CUtensorMap * map_gu_hot = mmq_tma_map_of(ctx.device, gu_base->data, gu_hot_chunk, gu_hot_box,
        (int64_t) gu_base->ne[2]*gu_base->nb[2]/gu_hot_chunk);
    const CUtensorMap * map_gu_cld = mmq_tma_map_of(ctx.device, gu_bonus->data, gu_cld_chunk, gu_cld_box,
        (int64_t) gu_bonus->ne[2]*gu_bonus->nb[2]/gu_cld_chunk);
    const CUtensorMap * map_dn_hot = mmq_tma_map_of(ctx.device, dn_base->data, dn_hot_chunk, dn_hot_box,
        (int64_t) dn_base->ne[2]*dn_base->nb[2]/dn_hot_chunk);
    const CUtensorMap * map_dn_cld = mmq_tma_map_of(ctx.device, dn_bonus->data, dn_cld_chunk, dn_cld_box,
        (int64_t) dn_bonus->ne[2]*dn_bonus->nb[2]/dn_cld_chunk);
    if (!map_gu_hot || !map_gu_cld || !map_dn_hot || !map_dn_cld) {
        return false;
    }

    const float   situ_beta    = ggml_get_op_params_f32(dst, 0);
    const float   situ_lb      = ggml_get_op_params_f32(dst, 1);
    const int32_t bonus_first  = ggml_get_op_params_i32(dst, 2);
    const int32_t bonus_stride = std::max<int32_t>(1, ggml_get_op_params_i32(dst, 3));
    const int32_t base_first   = ggml_get_op_params_i32(dst, 4);
    const int32_t base_stride  = std::max<int32_t>(1, ggml_get_op_params_i32(dst, 5));
    const int32_t base_count   = (int32_t) gu_base->ne[2];
    const int32_t bonus_count  = (int32_t) gu_bonus->ne[2];

    const int     gu_units        = (int) (n_embd / QK_K);
    const int64_t n_entries       = n_tokens * n_used;
    const int64_t nused_hot       = std::min<int64_t>(base_count, n_entries);
    const int     npairs_hot_max  = std::max(1, (int) (nused_hot + (n_entries - nused_hot)/MMQ_FEW_NCOLS));
    const int64_t nused_cold      = std::min<int64_t>(bonus_count, n_entries);
    const int     npairs_cold_max = std::max(1, (int) (nused_cold + (n_entries - nused_cold)/MMQ_FEW_NCOLS));

    const bool hot_gu_ds4  = gu_base->type  != GGML_TYPE_Q3_K;
    const bool cold_gu_ds4 = gu_bonus->type != GGML_TYPE_Q3_K;
    const bool hot_dn_ds4  = dn_base->type  != GGML_TYPE_Q3_K;
    const bool cold_dn_ds4 = dn_bonus->type != GGML_TYPE_Q3_K;
    const bool separate_q8_cold = bonus_fwht64 || (hot_gu_ds4 != cold_gu_ds4);

    const int work_threads = std::max(WARP_SIZE, mmq_tma_banks_work_threads());
    const int narrow_max   = mmq_tma_narrow_max();
    const int eff_nsm      = mmq_tma_banks_eff_nsm(dev.nsm);
    cudaStream_t stream    = ctx.stream();

    ggml_cuda_pool_alloc<mmq_tma_hc_group> hot_groups(ctx.pool(), (size_t) npairs_hot_max);
    ggml_cuda_pool_alloc<mmq_tma_hc_group> cold_groups(ctx.pool(), (size_t) npairs_cold_max);
    ggml_cuda_pool_alloc<int32_t>          slot_maps(ctx.pool(), (size_t) (2*n_entries + 4));
    ggml_cuda_pool_alloc<int4>             q8_hot(ctx.pool(), (size_t) (n_tokens*gu_units*MMQ_TMA_TOKEN_D4_INT4));
    ggml_cuda_pool_alloc<int4>             q8_cold(ctx.pool());
    if (separate_q8_cold) {
        q8_cold.alloc((size_t) (n_tokens*gu_units*MMQ_TMA_TOKEN_D4_INT4));
    }
    ggml_cuda_pool_alloc<float> glu_hot(ctx.pool(), (size_t) (n_entries*n_ff_hot));
    ggml_cuda_pool_alloc<float> glu_cold(ctx.pool(), (size_t) (n_entries*n_ff_cold));
    ggml_cuda_pool_alloc<int4>  src1_q_hot(ctx.pool(), (size_t) (npairs_hot_max*dn_hot_u*MMQ_FEW_Q8_1_INT4));
    ggml_cuda_pool_alloc<int4>  src1_q_cold(ctx.pool(), (size_t) (npairs_cold_max*dn_cld_u*MMQ_FEW_Q8_1_INT4));
    ggml_cuda_pool_alloc<float> tmp_down_hot(ctx.pool(), (size_t) (n_entries*n_embd));
    ggml_cuda_pool_alloc<float> tmp_down_cold(ctx.pool(), (size_t) (n_entries*n_embd));

    int32_t * base_slot_map  = slot_maps.get();
    int32_t * bonus_slot_map = base_slot_map + n_entries;
    int32_t * meta_counts    = bonus_slot_map + n_entries;

    // 1. Build disjoint hot and cold expert groups and compact slot maps.
    const uint3 n_used_fd = init_fastdiv_values((uint32_t) n_used);
    {
        const ggml_cuda_kernel_launch_params p_work(dim3(1, 1, 1), dim3((unsigned) work_threads, 1, 1), 0, stream);
        if (n_tokens <= 128) {
            ggml_cuda_kernel_launch(mmq_tma_hc_build_work<4>, p_work,
                (const int32_t *) ids->data, hot_groups.get(), cold_groups.get(),
                base_slot_map, bonus_slot_map, meta_counts,
                (int) n_entries, n_used_fd, ids_stride,
                base_first, base_count, base_stride, bonus_first, bonus_count, bonus_stride,
                npairs_hot_max, npairs_cold_max);
        } else {
            ggml_cuda_kernel_launch(mmq_tma_hc_build_work<8>, p_work,
                (const int32_t *) ids->data, hot_groups.get(), cold_groups.get(),
                base_slot_map, bonus_slot_map, meta_counts,
                (int) n_entries, n_used_fd, ids_stride,
                base_first, base_count, base_stride, bonus_first, bonus_count, bonus_stride,
                npairs_hot_max, npairs_cold_max);
        }
    }

    // 2. Quantize cur once per token for hot and (optionally H_64-rotated) cold banks.
    {
        const ggml_cuda_kernel_launch_params p_qtok(
            dim3((unsigned) n_tokens, (unsigned) gu_units, 1), dim3(128, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(mmq_tma_hc_quantize_tokens, p_qtok,
            (const float *) cur->data, q8_hot.get(), separate_q8_cold ? q8_cold.get() : (int4 *) nullptr,
            (int64_t) (cur_tok_nb / sizeof(float)), gu_units, hot_gu_ds4, cold_gu_ds4, bonus_fwht64);
    }

    // 3. Persistent TMA gate/up + SITU for hot and cold banks.
    auto launch_gu = [&](const ggml_tensor * gu, const CUtensorMap & map, const int4 * q8_ptr, float * glu_ptr,
                         const mmq_tma_hc_group * grps, const int bank_idx, const int64_t n_ff,
                         const int chunk_b, const int npairs_max) {
        const int max_tiles = (int) (n_ff / MMQ_TMA_TILE_ROWS) * npairs_max;
        const int grid_gu   = std::max(1, std::min(eff_nsm, max_tiles));
        const int64_t exp_chunks  = (int64_t) (gu->nb[2] / chunk_b);
        const int unit_b          = gu->type == GGML_TYPE_Q3_K ? MMQ_TMA_UNIT_BYTES : MMQ_TMA_Q4K_UNIT_BYTES;
        const int64_t half_chunks = (n_ff * (int64_t) gu_units * unit_b) / chunk_b;

        auto run_gu = [&](auto type_tag, auto warps_tag, auto units_tag) {
            constexpr ggml_type T  = decltype(type_tag)::value;
            constexpr int       NW = decltype(warps_tag)::value;
            constexpr int       NU = decltype(units_tag)::value;
            constexpr int UB = T == GGML_TYPE_Q3_K ? MMQ_TMA_UNIT_BYTES : MMQ_TMA_Q4K_UNIT_BYTES;
            constexpr int TS = ((MMQ_TMA_TILE_ROWS * NU * UB + 127) / 128) * 128;
            constexpr size_t smem_gu = (size_t) (2*TS) + 2*sizeof(uint64_t) + (size_t) (2*NW*4*WARP_SIZE)*sizeof(float);
            static std::atomic<int> max_smem_gu[GGML_CUDA_MAX_DEVICES];
            mmq_tma_ensure_smem(ctx.device, mul_mat_q_tma_hc_gate_up_situ<T, NW, NU>, max_smem_gu, smem_gu);
            const ggml_cuda_kernel_launch_params p_gu(
                dim3((unsigned) grid_gu, 1, 1), dim3(WARP_SIZE, NW, 1), smem_gu, stream);
            ggml_cuda_kernel_launch(mul_mat_q_tma_hc_gate_up_situ<T, NW, NU>, p_gu,
                map, q8_ptr, glu_ptr, grps, (const int32_t *) meta_counts, bank_idx,
                (int) n_ff, exp_chunks, half_chunks, situ_beta, situ_lb, ctx.l2_issue_stop.ptr, narrow_max);
        };
        if (gu->type == GGML_TYPE_Q3_K) {
            if (gu_units == MMQ_TMA_UNITS) {
                run_gu(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{}, std::integral_constant<int, MMQ_TMA_Q3K_NWARPS>{}, std::integral_constant<int, MMQ_TMA_UNITS>{});
            } else {
                run_gu(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
            }
        } else {
            if (gu_units == MMQ_TMA_UNITS) {
                run_gu(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{}, std::integral_constant<int, MMQ_TMA_Q3K_NWARPS>{}, std::integral_constant<int, MMQ_TMA_UNITS>{});
            } else {
                run_gu(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
            }
        }
    };

    const int4 * q8_cold_ptr = separate_q8_cold ? q8_cold.get() : q8_hot.get();
    launch_gu(gu_base,  *map_gu_hot, q8_hot.get(), glu_hot.get(),  hot_groups.get(),  0, n_ff_hot,  gu_hot_chunk, npairs_hot_max);
    launch_gu(gu_bonus, *map_gu_cld, q8_cold_ptr,  glu_cold.get(), cold_groups.get(), 1, n_ff_cold, gu_cld_chunk, npairs_cold_max);

    // 4. Quantize post-SITU glu for down TMA (with fused FP32 block-64 FWHT on cold bank when enabled).
    {
        const ggml_cuda_kernel_launch_params p_qhot(
            dim3((unsigned) npairs_hot_max, (unsigned) dn_hot_u, 1), dim3(128, 1, 1), 0, stream);
        if (hot_dn_ds4) {
            ggml_cuda_kernel_launch(mmq_tma_hc_quantize_down<true, false>, p_qhot,
                (const float *) glu_hot.get(), src1_q_hot.get(), (const mmq_tma_hc_group *) hot_groups.get(),
                (const int32_t *) meta_counts, 0, (int) n_ff_hot, dn_hot_u, narrow_max);
        } else {
            ggml_cuda_kernel_launch(mmq_tma_hc_quantize_down<false, false>, p_qhot,
                (const float *) glu_hot.get(), src1_q_hot.get(), (const mmq_tma_hc_group *) hot_groups.get(),
                (const int32_t *) meta_counts, 0, (int) n_ff_hot, dn_hot_u, narrow_max);
        }

        const ggml_cuda_kernel_launch_params p_qcld(
            dim3((unsigned) npairs_cold_max, (unsigned) dn_cld_u, 1), dim3(128, 1, 1), 0, stream);
        if (cold_dn_ds4 && bonus_fwht64) {
            ggml_cuda_kernel_launch(mmq_tma_hc_quantize_down<true, true>, p_qcld,
                (const float *) glu_cold.get(), src1_q_cold.get(), (const mmq_tma_hc_group *) cold_groups.get(),
                (const int32_t *) meta_counts, 1, (int) n_ff_cold, dn_cld_u, narrow_max);
        } else if (cold_dn_ds4) {
            ggml_cuda_kernel_launch(mmq_tma_hc_quantize_down<true, false>, p_qcld,
                (const float *) glu_cold.get(), src1_q_cold.get(), (const mmq_tma_hc_group *) cold_groups.get(),
                (const int32_t *) meta_counts, 1, (int) n_ff_cold, dn_cld_u, narrow_max);
        } else if (bonus_fwht64) {
            ggml_cuda_kernel_launch(mmq_tma_hc_quantize_down<false, true>, p_qcld,
                (const float *) glu_cold.get(), src1_q_cold.get(), (const mmq_tma_hc_group *) cold_groups.get(),
                (const int32_t *) meta_counts, 1, (int) n_ff_cold, dn_cld_u, narrow_max);
        } else {
            ggml_cuda_kernel_launch(mmq_tma_hc_quantize_down<false, false>, p_qcld,
                (const float *) glu_cold.get(), src1_q_cold.get(), (const mmq_tma_hc_group *) cold_groups.get(),
                (const int32_t *) meta_counts, 1, (int) n_ff_cold, dn_cld_u, narrow_max);
        }
    }

    // 5. Persistent TMA down projection for hot and cold banks.
    auto launch_dn = [&](const ggml_tensor * dn, const CUtensorMap & map, const int4 * src1_q, float * tmp_dn,
                         const mmq_tma_hc_group * grps, const int bank_idx, const int nunits,
                         const int chunk_b, const int npairs_max) {
        const int64_t exp_chunks = (int64_t) (dn->nb[2] / chunk_b);
        if (dn->type == GGML_TYPE_Q3_K) {
            dispatch_mul_mat_q_tma_hc_down<GGML_TYPE_Q3_K>(ctx.device, map, src1_q, tmp_dn, grps,
                (const int32_t *) meta_counts, bank_idx, (int) n_embd, exp_chunks, nunits, npairs_max,
                ctx.l2_issue_stop.ptr, narrow_max, eff_nsm, stream);
        } else if (dn->type == GGML_TYPE_Q4_K) {
            dispatch_mul_mat_q_tma_hc_down<GGML_TYPE_Q4_K>(ctx.device, map, src1_q, tmp_dn, grps,
                (const int32_t *) meta_counts, bank_idx, (int) n_embd, exp_chunks, nunits, npairs_max,
                ctx.l2_issue_stop.ptr, narrow_max, eff_nsm, stream);
        } else {
            dispatch_mul_mat_q_tma_hc_down<GGML_TYPE_Q5_K>(ctx.device, map, src1_q, tmp_dn, grps,
                (const int32_t *) meta_counts, bank_idx, (int) n_embd, exp_chunks, nunits, npairs_max,
                ctx.l2_issue_stop.ptr, narrow_max, eff_nsm, stream);
        }
    };

    launch_dn(dn_base,  *map_dn_hot, src1_q_hot.get(),  tmp_down_hot.get(),  hot_groups.get(),  0, dn_hot_u, dn_hot_chunk, npairs_hot_max);
    launch_dn(dn_bonus, *map_dn_cld, src1_q_cold.get(), tmp_down_cold.get(), cold_groups.get(), 1, dn_cld_u, dn_cld_chunk, npairs_cold_max);

    // 6. Deterministic FP32 slot-order weighted sum combining hot and cold partials.
    {
        const dim3 sum_grid((unsigned) ((n_embd/4 + work_threads - 1)/work_threads), (unsigned) n_tokens, 1);
        const ggml_cuda_kernel_launch_params p_sum(sum_grid, dim3((unsigned) work_threads, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(mmq_tma_banks_weighted_sum_kernel, p_sum,
            (const float *) tmp_down_hot.get(), (const float *) tmp_down_cold.get(),
            (const int32_t *) base_slot_map, (const int32_t *) bonus_slot_map,
            (const float *) weights->data, (float *) dst->data,
            (int) n_embd, (int) n_used, (int) (dst->nb[1]/sizeof(float)),
            weights_s1, weights_s2, true);
    }

    return true;
}

static bool mmq_tma_q45_shape_ok(const ggml_tensor * w, int64_t n_tokens, int & nunits, int & row_bytes) {
    if (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K) {
        return false;
    }
    if (w->ne[0] % QK_K != 0) {
        return false;
    }
    const int u = (int) (w->ne[0] / QK_K);
    if (u != 1 && u != 2 && u != 4 && u != 6 && u != 9 && !(u == 3 && n_tokens > 32)) {
        return false;
    }
    const int unit_bytes = w->type == GGML_TYPE_Q4_K ? MMQ_TMA_Q4K_UNIT_BYTES : MMQ_TMA_Q5K_UNIT_BYTES;
    nunits    = u;
    row_bytes = nunits * unit_bytes;
    return row_bytes / 8 <= MMQ_TMA_Q45_MAX_BOX_U64;
}

bool ggml_cuda_mmq_tma_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                          const ggml_tensor * ids, ggml_tensor * dst, const bool ids_ready) {
    const int max_tokens = ggml_cuda_mmq_tma_max_tokens();
    if (max_tokens == 0 || src0 == nullptr || ids == nullptr) {
        return false;
    }
    const bool is_q3k = src0->type == GGML_TYPE_Q3_K && src0->ne[0] == MMQ_TMA_UNITS*QK_K;
    int q45_nunits = 0;
    int q45_row_bytes = 0;
    const bool is_q45 = !is_q3k && mmq_tma_q45_shape_ok(src0, ids->ne[1], q45_nunits, q45_row_bytes);
    if ((!is_q3k && !is_q45) || src0->ne[1] % MMQ_TMA_TILE_ROWS != 0 || src0->ne[2] < 2 || src0->ne[3] != 1) {
        return false;
    }
    const int chunk_bytes = is_q3k ? MMQ_TMA_CHUNK : q45_row_bytes;
    const int row_bytes   = is_q3k ? MMQ_TMA_ROW_BYTES : q45_row_bytes;
    if (src0->nb[0] != ggml_type_size(src0->type) || src0->nb[1] != (size_t) row_bytes ||
            src0->nb[2] % chunk_bytes != 0 || !ggml_is_contiguous(src0) ||
            (uintptr_t) src0->data % 16 != 0) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            src1->ne[3] != 1 || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) ||
            (uintptr_t) src1->data % 16 != 0) {
        return false;
    }
    if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            ids->ne[1] < 2 || ids->ne[1] > max_tokens || src1->ne[2] != ids->ne[1] ||
            ids->ne[0] % src1->ne[1] != 0 ||
            dst->ne[1] != ids->ne[0] || dst->ne[2] != ids->ne[1] || dst->ne[3] != 1) {
        return false;
    }
    if (!mmq_tma_arch_ok(ctx.device)) {
        return false;
    }

    const int box_rows = is_q3k ? MMQ_TMA_BOX : MMQ_TMA_TILE_ROWS;
    const int64_t chunks = (int64_t) src0->ne[2]*src0->nb[2]/chunk_bytes;
    const CUtensorMap * map = mmq_tma_map_of(ctx.device, src0->data, chunk_bytes, box_rows, chunks);
    if (map == nullptr) {
        return false;
    }

    cudaStream_t stream = ctx.stream();

    const int64_t ne10          = src1->ne[0];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_tokens      = ids->ne[1];
    const int64_t nentries      = n_tokens*n_expert_used;
    const int64_t nused         = std::min<int64_t>(src0->ne[2], nentries);
    const int npairs_max = (int) (nused + (nentries - nused)/MMQ_FEW_NCOLS);
    const int nunits = is_q3k ? MMQ_TMA_UNITS : q45_nunits;

    ggml_cuda_pool_alloc<int>  pairs(ctx.pool());
    ggml_cuda_pool_alloc<int4> src1_q(ctx.pool());
    pairs.alloc((size_t) npairs_max*MMQ_FEW_PAIR_INTS + 1);
    int * npairs_ptr = pairs.get() + (size_t) npairs_max*MMQ_FEW_PAIR_INTS;
    src1_q.alloc((size_t) npairs_max*nunits*MMQ_FEW_Q8_1_INT4);
    quantize_mmq_few_id_q8_1_cuda((const float *) src1->data, (const int32_t *) ids->data, src1_q.get(), pairs.get(),
        is_q3k ? MMQ_Q8_1_DS_LAYOUT_D4 : MMQ_Q8_1_DS_LAYOUT_DS4, ne10, src1->nb[1]/sizeof(float), src1->nb[2]/sizeof(float),
        src1->ne[1], src0->ne[2], n_expert_used, n_tokens, ids->nb[1]/sizeof(int32_t), npairs_max, stream, npairs_ptr);

    mmq_tma_warm_args warm;
    warm.ids           = (const int32_t *) ids->data;
    warm.nentries      = (int) nentries;
    warm.n_used        = (int) n_expert_used;
    warm.ids_stride    = (int) (ids->nb[1]/sizeof(int32_t));
    warm.n_experts     = (int) src0->ne[2];
    warm.l2_issue_stop = ctx.l2_issue_stop.ptr;
    const bool narrow_tiles = mmq_tma_narrow_tiles();

    if (is_q3k) {
        constexpr size_t smem_bytes = (size_t) (2*MMQ_TMA_TILE_STRIDE) + 2*sizeof(uint64_t) +
            (size_t) (2*MMQ_TMA_Q3K_NWARPS*4*WARP_SIZE)*sizeof(float);
        static std::atomic<int> max_smem_q3k[GGML_CUDA_MAX_DEVICES];
        mmq_tma_ensure_smem(ctx.device, mul_mat_q_tma_q3_K, max_smem_q3k, smem_bytes);
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        const int max_tiles = (int) (src0->ne[1]/MMQ_TMA_TILE_ROWS) * npairs_max;
        const int grid_x = std::max(1, std::min(nsm, max_tiles));
        warm.max_tiles_per_cta = mmq_tma_prewait_tiles_per_cta(ctx.device, grid_x, MMQ_TMA_TILE_BYTES, ids_ready, warm.n_experts);
        const dim3 grid((unsigned) grid_x, 1, 1);
        const dim3 block(WARP_SIZE, MMQ_TMA_Q3K_NWARPS, 1);
        const ggml_cuda_kernel_launch_params params(grid, block, smem_bytes, stream);
        ggml_cuda_kernel_launch(mul_mat_q_tma_q3_K, params, *map, (const int4 *) src1_q.get(), (float *) dst->data,
            (int) src0->ne[1], (int64_t) (src0->nb[2]/MMQ_TMA_CHUNK), (int) dst->ne[1],
            (int) (dst->nb[1]/sizeof(float)), (int64_t) (dst->nb[2]/sizeof(float)),
            pairs.get(), npairs_ptr, warm, narrow_tiles);
    } else if (src0->type == GGML_TYPE_Q4_K) {
        dispatch_mul_mat_q_tma_q45_K<GGML_TYPE_Q4_K>(ctx.device, *map, (const int4 *) src1_q.get(), (float *) dst->data,
            (int) src0->ne[1], (int64_t) (src0->nb[2]/q45_row_bytes), q45_nunits, q45_row_bytes,
            (int) dst->ne[1], (int) (dst->nb[1]/sizeof(float)), (int64_t) (dst->nb[2]/sizeof(float)),
            pairs.get(), npairs_ptr, npairs_max, warm, ids_ready, narrow_tiles, stream);
    } else {
        dispatch_mul_mat_q_tma_q45_K<GGML_TYPE_Q5_K>(ctx.device, *map, (const int4 *) src1_q.get(), (float *) dst->data,
            (int) src0->ne[1], (int64_t) (src0->nb[2]/q45_row_bytes), q45_nunits, q45_row_bytes,
            (int) dst->ne[1], (int) (dst->nb[1]/sizeof(float)), (int64_t) (dst->nb[2]/sizeof(float)),
            pairs.get(), npairs_ptr, npairs_max, warm, ids_ready, narrow_tiles, stream);
    }
    return true;
}

bool ggml_cuda_mmq_tma_gate_up_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
                                    const ggml_tensor * ids, ggml_tensor * glu, int32_t first, int32_t count,
                                    float beta, float lb, const int32_t * precomputed_local_ids,
                                    bool zero_non_owned, int32_t expert_stride) {
    const int max_tokens = ggml_cuda_mmq_tma_max_tokens();
    GGML_ASSERT(expert_stride >= 1);
    if (max_tokens == 0 || !w || !x || !ids || !glu || w->type != GGML_TYPE_Q3_K) {
        return false;
    }
    const int64_t n_ff = w->ne[1]/2;
    if (w->ne[0] != MMQ_TMA_UNITS*QK_K || n_ff % MMQ_TMA_TILE_ROWS != 0 || (n_ff*MMQ_TMA_ROW_BYTES) % MMQ_TMA_CHUNK != 0 ||
            w->ne[2] != count || w->ne[2] < 2 || w->ne[3] != 1) {
        return false;
    }
    if (w->nb[0] != ggml_type_size(w->type) || w->nb[1] != MMQ_TMA_ROW_BYTES ||
            w->nb[2] % MMQ_TMA_CHUNK != 0 || !ggml_is_contiguous(w) || (uintptr_t) w->data % 16 != 0) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_contiguous(glu) ||
            (uintptr_t) x->data % 16 != 0 ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            ids->ne[1] < 2 || ids->ne[1] > max_tokens || x->ne[2] != ids->ne[1] ||
            ids->ne[0] % x->ne[1] != 0 || glu->ne[0] != n_ff || glu->ne[1] != ids->ne[0] || glu->ne[2] != ids->ne[1]) {
        return false;
    }
    if (!mmq_tma_arch_ok(ctx.device)) {
        return false;
    }

    const int64_t chunks = (int64_t) w->ne[2]*w->nb[2]/MMQ_TMA_CHUNK;
    const CUtensorMap * map = mmq_tma_map_of(ctx.device, w->data, MMQ_TMA_CHUNK, MMQ_TMA_BOX, chunks);
    if (map == nullptr) {
        return false;
    }

    constexpr size_t smem_bytes = (size_t) (2*MMQ_TMA_TILE_STRIDE) + 2*sizeof(uint64_t) +
        (size_t) (2*MMQ_TMA_Q3K_NWARPS*4*WARP_SIZE)*sizeof(float);
    static std::atomic<int> max_smem_gu[GGML_CUDA_MAX_DEVICES];
    mmq_tma_ensure_smem(ctx.device, mul_mat_q_tma_q3_K_gate_up_situ, max_smem_gu, smem_bytes);

    cudaStream_t stream = ctx.stream();
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_tokens      = ids->ne[1];
    const int64_t nentries      = n_tokens*n_expert_used;
    const int64_t ids_stride    = ids->nb[1]/sizeof(int32_t);

    ggml_cuda_pool_alloc<int32_t> local_ids_buf(ctx.pool());
    const int32_t * local_ids = precomputed_local_ids;
    if (local_ids == nullptr) {
        local_ids_buf.alloc((size_t) nentries);
        const ggml_cuda_kernel_launch_params lid_params(
            dim3((unsigned) ((nentries + 255)/256), 1, 1), dim3(256, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(mmq_tma_local_ids_kernel, lid_params,
            (const int32_t *) ids->data, local_ids_buf.get(),
            (int) nentries, (int) n_expert_used, (int) ids_stride, first, count, expert_stride);
        local_ids = local_ids_buf.get();
    }

    const int64_t nused = std::min<int64_t>(count, nentries);
    const int npairs_max = (int) (nused + (nentries - nused)/MMQ_FEW_NCOLS);
    ggml_cuda_pool_alloc<int>  pairs(ctx.pool(), (size_t) npairs_max*MMQ_FEW_PAIR_INTS + 1);
    int * npairs_ptr = pairs.get() + (size_t) npairs_max*MMQ_FEW_PAIR_INTS;
    ggml_cuda_pool_alloc<int4> src1_q(ctx.pool(), (size_t) npairs_max*MMQ_TMA_UNITS*MMQ_FEW_Q8_1_INT4);
    // Quantize x before zeroing non-owned glu rows so glu may alias x.
    quantize_mmq_few_id_q8_1_cuda((const float *) x->data, local_ids, src1_q.get(), pairs.get(),
        MMQ_Q8_1_DS_LAYOUT_D4, x->ne[0], x->nb[1]/sizeof(float), x->nb[2]/sizeof(float),
        x->ne[1], count, n_expert_used, n_tokens, n_expert_used, npairs_max, stream, npairs_ptr);

    if (zero_non_owned) {
        const int row_blocks = (int) ((n_ff + 255)/256);
        const ggml_cuda_kernel_launch_params zero_params(
            dim3((unsigned) (nentries*row_blocks), 1, 1), dim3(256, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(mmq_tma_zero_non_owned_kernel, zero_params,
            local_ids, (float *) glu->data, (int) nentries, (int) n_ff, row_blocks);
    }

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int max_tiles = (int) (n_ff/MMQ_TMA_TILE_ROWS) * npairs_max;
    const int grid_x = std::max(1, std::min(nsm, max_tiles));
    // local_ids is guaranteed ready before pdl_sync only if zero_non_owned ran after quantize/local_ids.
    mmq_tma_warm_args warm;
    warm.ids               = local_ids;
    warm.nentries          = (int) nentries;
    warm.n_used            = (int) n_expert_used;
    warm.ids_stride        = (int) n_expert_used;
    warm.n_experts         = count;
    warm.max_tiles_per_cta = mmq_tma_prewait_tiles_per_cta(ctx.device, grid_x, 2*MMQ_TMA_TILE_BYTES, zero_non_owned, count);
    warm.l2_issue_stop     = ctx.l2_issue_stop.ptr;
    const bool narrow_tiles = mmq_tma_narrow_tiles();
    const dim3 grid((unsigned) grid_x, 1, 1);
    const dim3 block(WARP_SIZE, MMQ_TMA_Q3K_NWARPS, 1);
    const ggml_cuda_kernel_launch_params params(grid, block, smem_bytes, stream);
    ggml_cuda_kernel_launch(mul_mat_q_tma_q3_K_gate_up_situ, params, *map, (const int4 *) src1_q.get(), (float *) glu->data,
        (int) n_ff, (int64_t) (w->nb[2]/MMQ_TMA_CHUNK), (int64_t) (n_ff*MMQ_TMA_ROW_BYTES/MMQ_TMA_CHUNK),
        (int) glu->ne[1], (int) (glu->nb[1]/sizeof(float)), (int64_t) (glu->nb[2]/sizeof(float)),
        pairs.get(), npairs_ptr, beta, lb, warm, narrow_tiles);
    return true;
}

bool ggml_cuda_mmq_tma_down_weighted_sum(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
                                         const ggml_tensor * ids, const ggml_tensor * weights, ggml_tensor * dst,
                                         int32_t first, int32_t count,
                                         const int32_t * precomputed_local_ids, int32_t expert_stride) {
    const int max_tokens = ggml_cuda_mmq_tma_max_tokens();
    GGML_ASSERT(expert_stride >= 1);
    if (max_tokens == 0 || !w || !x || !ids || !weights || !dst) {
        return false;
    }
    int nunits = 0;
    int row_bytes = 0;
    if (!mmq_tma_q45_shape_ok(w, ids->ne[1], nunits, row_bytes)) {
        return false;
    }
    if (w->ne[1] % MMQ_TMA_TILE_ROWS != 0 || w->ne[2] != count || w->ne[2] < 2 || w->ne[3] != 1) {
        return false;
    }
    if (w->nb[0] != ggml_type_size(w->type) || w->nb[1] != (size_t) row_bytes ||
            w->nb[2] % row_bytes != 0 || !ggml_is_contiguous(w) || (uintptr_t) w->data % 16 != 0) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) || (uintptr_t) x->data % 16 != 0 ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            ids->ne[1] < 2 || ids->ne[1] > max_tokens || x->ne[2] != ids->ne[1] ||
            ids->ne[0] % x->ne[1] != 0 || weights->ne[0] != 1 || weights->nb[1] != sizeof(float) ||
            dst->ne[0] != w->ne[1] || dst->ne[1] != ids->ne[1] ||
            (dst->ne[0] & 3) != 0 || (uintptr_t) dst->data % 16 != 0) {
        return false;
    }
    if (!mmq_tma_arch_ok(ctx.device)) {
        return false;
    }

    const int64_t chunks = (int64_t) w->ne[2]*w->nb[2]/row_bytes;
    const CUtensorMap * map = mmq_tma_map_of(ctx.device, w->data, row_bytes, MMQ_TMA_TILE_ROWS, chunks);
    if (map == nullptr) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t n_embd        = w->ne[1];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_tokens      = ids->ne[1];
    const int64_t nentries      = n_tokens*n_expert_used;
    const int64_t ids_stride    = ids->nb[1]/sizeof(int32_t);

    ggml_cuda_pool_alloc<int32_t> local_ids_buf(ctx.pool());
    const int32_t * local_ids = precomputed_local_ids;
    if (local_ids == nullptr) {
        local_ids_buf.alloc((size_t) nentries);
        const ggml_cuda_kernel_launch_params lid_params(
            dim3((unsigned) ((nentries + 255)/256), 1, 1), dim3(256, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(mmq_tma_local_ids_kernel, lid_params,
            (const int32_t *) ids->data, local_ids_buf.get(),
            (int) nentries, (int) n_expert_used, (int) ids_stride, first, count, expert_stride);
        local_ids = local_ids_buf.get();
    }

    const int64_t nused = std::min<int64_t>(count, nentries);
    const int npairs_max = (int) (nused + (nentries - nused)/MMQ_FEW_NCOLS);
    ggml_cuda_pool_alloc<int>   pairs(ctx.pool(), (size_t) npairs_max*MMQ_FEW_PAIR_INTS + 1);
    int * npairs_ptr = pairs.get() + (size_t) npairs_max*MMQ_FEW_PAIR_INTS;
    ggml_cuda_pool_alloc<int4>  src1_q(ctx.pool(), (size_t) npairs_max*nunits*MMQ_FEW_Q8_1_INT4);
    ggml_cuda_pool_alloc<float> tmp_down(ctx.pool(), (size_t) nentries*n_embd);

    quantize_mmq_few_id_q8_1_cuda((const float *) x->data, local_ids, src1_q.get(), pairs.get(),
        MMQ_Q8_1_DS_LAYOUT_DS4, x->ne[0], x->nb[1]/sizeof(float), x->nb[2]/sizeof(float),
        x->ne[1], count, n_expert_used, n_tokens, n_expert_used, npairs_max, stream, npairs_ptr);

    // When precomputed_local_ids is set, moe_router_chain wrote local_ids before gate_up_situ finished,
    // so local_ids is already visible before down's ggml_cuda_pdl_sync().
    mmq_tma_warm_args warm;
    warm.ids           = local_ids;
    warm.nentries      = (int) nentries;
    warm.n_used        = (int) n_expert_used;
    warm.ids_stride    = (int) n_expert_used;
    warm.n_experts     = count;
    warm.l2_issue_stop = ctx.l2_issue_stop.ptr;
    const bool prewait_ok   = precomputed_local_ids != nullptr;
    const bool narrow_tiles = mmq_tma_narrow_tiles();

    if (w->type == GGML_TYPE_Q4_K) {
        dispatch_mul_mat_q_tma_q45_K<GGML_TYPE_Q4_K>(ctx.device, *map, (const int4 *) src1_q.get(), tmp_down.get(),
            (int) n_embd, (int64_t) (w->nb[2]/row_bytes), nunits, row_bytes,
            (int) n_expert_used, (int) n_embd, (int64_t) (n_expert_used*n_embd),
            pairs.get(), npairs_ptr, npairs_max, warm, prewait_ok, narrow_tiles, stream);
    } else {
        dispatch_mul_mat_q_tma_q45_K<GGML_TYPE_Q5_K>(ctx.device, *map, (const int4 *) src1_q.get(), tmp_down.get(),
            (int) n_embd, (int64_t) (w->nb[2]/row_bytes), nunits, row_bytes,
            (int) n_expert_used, (int) n_embd, (int64_t) (n_expert_used*n_embd),
            pairs.get(), npairs_ptr, npairs_max, warm, prewait_ok, narrow_tiles, stream);
    }

    const dim3 sum_grid((unsigned) ((n_embd/4 + 255)/256), (unsigned) n_tokens, 1);
    const ggml_cuda_kernel_launch_params sum_params(sum_grid, dim3(256, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(mmq_tma_weighted_sum_kernel, sum_params,
        tmp_down.get(), local_ids, (const float *) weights->data, (float *) dst->data,
        (int) n_embd, (int) n_expert_used, (int) (dst->nb[1]/sizeof(float)),
        (int) (weights->nb[2]/sizeof(float)));
    return true;
}

bool ggml_cuda_mmq_tma_moe_expert_banks(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int max_tokens = ggml_cuda_mmq_tma_max_tokens();
    if (max_tokens == 0 || dst == nullptr || !mmq_tma_arch_ok(ctx.device)) {
        return false;
    }

    const ggml_tensor * gu_base  = dst->src[0];
    const ggml_tensor * gu_bonus = dst->src[1];
    const ggml_tensor * dn_base  = dst->src[2];
    const ggml_tensor * dn_bonus = dst->src[3];
    const ggml_tensor * cur      = dst->src[4];
    const ggml_tensor * ids      = dst->src[5];
    const ggml_tensor * weights  = dst->src[6];

    if (!gu_base || !dn_base || !cur || !ids || !weights || ((gu_bonus == nullptr) != (dn_bonus == nullptr))) {
        return false;
    }
    const bool has_bonus = gu_bonus != nullptr;

    // disjoint-range / mixed-type / rotated hot-cold banks use the dedicated TMA hot/cold path
    {
        const int32_t base_first      = ggml_get_op_params_i32(dst, 4);
        const int32_t base_stride     = std::max<int32_t>(1, ggml_get_op_params_i32(dst, 5));
        const int32_t n_experts_total = ggml_get_op_params_i32(dst, 6) > 0 ? ggml_get_op_params_i32(dst, 6) : (int32_t) gu_base->ne[2];
        const int32_t bank_flags      = ggml_get_op_params_i32(dst, 7);
        if (base_first != 0 || base_stride != 1 || n_experts_total != (int32_t) gu_base->ne[2] ||
                bank_flags != 0 ||
                (has_bonus && gu_base->type != gu_bonus->type) ||
                (has_bonus && dn_base->type != dn_bonus->type) ||
                (has_bonus && gu_base->ne[1] == gu_bonus->ne[1])) {
            return mmq_tma_moe_expert_banks_hot_cold(ctx, dst, max_tokens);
        }
    }

    const int64_t n_embd    = cur->ne[0];
    const int64_t n_ff_base = gu_base->ne[1] / 2;
    const int64_t n_ff_slice = has_bonus ? (gu_bonus->ne[1] / 2) : QK_K;
    if (n_embd != MMQ_TMA_UNITS*QK_K || (n_embd % 32) != 0 ||
            gu_base->ne[1] != 2*n_ff_base || n_ff_base != 2*QK_K || n_ff_slice != QK_K) {
        return false;
    }
    if (gu_base->type != GGML_TYPE_Q3_K || gu_base->ne[0] != n_embd ||
            gu_base->ne[2] < 2 || gu_base->ne[2] > 512 || gu_base->ne[3] != 1 ||
            gu_base->nb[1] != MMQ_TMA_ROW_BYTES || (gu_base->nb[2] % MMQ_TMA_CHUNK) != 0 ||
            !ggml_is_contiguous(gu_base) || ((uintptr_t) gu_base->data % 16) != 0) {
        return false;
    }
    if ((dn_base->type != GGML_TYPE_Q4_K && dn_base->type != GGML_TYPE_Q5_K) ||
            dn_base->ne[0] != n_ff_base || dn_base->ne[1] != n_embd ||
            dn_base->ne[2] != gu_base->ne[2] || dn_base->ne[3] != 1 ||
            !ggml_is_contiguous(dn_base) || ((uintptr_t) dn_base->data % 16) != 0) {
        return false;
    }
    const int unit_bytes_dn  = dn_base->type == GGML_TYPE_Q4_K ? MMQ_TMA_Q4K_UNIT_BYTES : MMQ_TMA_Q5K_UNIT_BYTES;
    const int row_bytes_dn_b = 2 * unit_bytes_dn;
    const int row_bytes_dn_n = unit_bytes_dn;
    if (dn_base->nb[1] != (size_t) row_bytes_dn_b || (dn_base->nb[2] % row_bytes_dn_b) != 0) {
        return false;
    }
    if (has_bonus) {
        if (gu_bonus->type != GGML_TYPE_Q3_K || gu_bonus->ne[0] != n_embd || gu_bonus->ne[1] != 2*n_ff_slice ||
                gu_bonus->ne[2] < 2 || gu_bonus->ne[3] != 1 ||
                gu_bonus->nb[1] != MMQ_TMA_ROW_BYTES || (gu_bonus->nb[2] % MMQ_TMA_CHUNK) != 0 ||
                !ggml_is_contiguous(gu_bonus) || ((uintptr_t) gu_bonus->data % 16) != 0) {
            return false;
        }
        if (dn_bonus->type != dn_base->type || dn_bonus->ne[0] != n_ff_slice || dn_bonus->ne[1] != n_embd ||
                dn_bonus->ne[2] != gu_bonus->ne[2] || dn_bonus->ne[3] != 1 ||
                dn_bonus->nb[1] != (size_t) row_bytes_dn_n || (dn_bonus->nb[2] % row_bytes_dn_n) != 0 ||
                !ggml_is_contiguous(dn_bonus) || ((uintptr_t) dn_bonus->data % 16) != 0) {
            return false;
        }
    }

    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            n_used < 1 || n_used > 16 || n_tokens < 1 || n_tokens > max_tokens) {
        return false;
    }
    const bool cur_3d = cur->ne[1] == 1 && cur->ne[2] == n_tokens && cur->ne[3] == 1;
    const bool cur_2d = cur->ne[1] == n_tokens && cur->ne[2] == 1 && cur->ne[3] == 1;
    if (cur->type != GGML_TYPE_F32 || cur->nb[0] != sizeof(float) || (!cur_3d && !cur_2d) ||
            ((uintptr_t) cur->data % 16) != 0) {
        return false;
    }
    const size_t cur_tok_nb = cur_3d ? cur->nb[2] : cur->nb[1];
    if ((cur_tok_nb % 16) != 0) {
        return false;
    }
    if (weights->type != GGML_TYPE_F32 || weights->nb[0] != sizeof(float) ||
            weights->ne[0] != 1 || weights->ne[1] != n_used || weights->ne[2] != n_tokens || weights->ne[3] != 1 ||
            (weights->nb[1] % sizeof(float)) != 0 || (weights->nb[2] % sizeof(float)) != 0) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || dst->ne[0] != n_embd || dst->ne[1] != n_tokens ||
            dst->ne[2] != 1 || dst->ne[3] != 1 || !ggml_is_contiguous(dst) || ((uintptr_t) dst->data % 16) != 0) {
        return false;
    }

    const int req_gu_warps = (int) ggml_env_int("GGML_CUDA_MOE_BANKS_GU_WARPS");
    const int gu_warps     = req_gu_warps > 0 ? req_gu_warps : MMQ_TMA_Q3K_NWARPS;
    const int req_dn_warps = (int) ggml_env_int("GGML_CUDA_MOE_BANKS_DN_WARPS");
    int       dn_warps     = req_dn_warps > 0 ? req_dn_warps : 2;
    if (dn_warps > 2 && (n_embd % (32 * (dn_warps / 2))) != 0) {
        dn_warps = 2;
    }
    const int dn_wgroups   = dn_warps / 2;
    const int req_stages   = (int) ggml_env_int("GGML_CUDA_MOE_BANKS_STAGES");
    const int cta_mult     = (int) ggml_env_int("GGML_CUDA_MOE_BANKS_CTA_MULT");
    const int work_threads = std::max(WARP_SIZE, mmq_tma_banks_work_threads());
    const int narrow_max   = mmq_tma_narrow_max();

    const CUtensorMap * map_gu_base = mmq_tma_map_of(ctx.device, gu_base->data, MMQ_TMA_CHUNK, MMQ_TMA_BOX,
        (int64_t) gu_base->ne[2]*gu_base->nb[2]/MMQ_TMA_CHUNK);
    const CUtensorMap * map_dn_base = mmq_tma_map_of(ctx.device, dn_base->data, row_bytes_dn_b, 16*dn_wgroups,
        (int64_t) dn_base->ne[2]*dn_base->nb[2]/row_bytes_dn_b);
    if (!map_gu_base || !map_dn_base) {
        return false;
    }
    const CUtensorMap * map_gu_bonus = map_gu_base;
    const CUtensorMap * map_dn_bonus = map_dn_base;
    if (has_bonus) {
        map_gu_bonus = mmq_tma_map_of(ctx.device, gu_bonus->data, MMQ_TMA_CHUNK, MMQ_TMA_BOX,
            (int64_t) gu_bonus->ne[2]*gu_bonus->nb[2]/MMQ_TMA_CHUNK);
        map_dn_bonus = mmq_tma_map_of(ctx.device, dn_bonus->data, row_bytes_dn_n, 32*dn_wgroups,
            (int64_t) dn_bonus->ne[2]*dn_bonus->nb[2]/row_bytes_dn_n);
        if (!map_gu_bonus || !map_dn_bonus) {
            return false;
        }
    }

    const float   situ_beta    = ggml_get_op_params_f32(dst, 0);
    const float   situ_lb      = ggml_get_op_params_f32(dst, 1);
    const int32_t bonus_first  = ggml_get_op_params_i32(dst, 2);
    const int32_t bonus_stride = std::max<int32_t>(1, ggml_get_op_params_i32(dst, 3));
    const int32_t bonus_count  = has_bonus ? (int32_t) gu_bonus->ne[2] : 0;

    const int64_t n_experts  = gu_base->ne[2];
    const int64_t n_entries  = n_tokens * n_used;
    const int64_t nused_base = std::min<int64_t>(n_experts, n_entries);
    const int     npairs_max = std::max(1, (int) (nused_base + (n_entries - nused_base)/MMQ_FEW_NCOLS));
    const int64_t nused_bon  = has_bonus ? std::min<int64_t>(bonus_count, n_entries) : 0;
    const int     npairs_bon_max = has_bonus ? std::max(1, (int) (nused_bon + (n_entries - nused_bon)/MMQ_FEW_NCOLS)) : 0;
    const int     base_slices  = (int) (n_ff_base / n_ff_slice);
    const int     n_slices_max = base_slices * npairs_max + npairs_bon_max;

    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<mmq_tma_bank_group> groups(ctx.pool(), (size_t) npairs_max);
    ggml_cuda_pool_alloc<int32_t>            slices(ctx.pool(), (size_t) n_slices_max);
    ggml_cuda_pool_alloc<int32_t>            slot_maps(ctx.pool(), (size_t) (2*n_entries + 4));
    ggml_cuda_pool_alloc<int4>               q8_tokens(ctx.pool(), (size_t) (n_tokens*MMQ_TMA_UNITS*MMQ_TMA_TOKEN_D4_INT4));
    ggml_cuda_pool_alloc<float>              glu_base(ctx.pool(), (size_t) (n_entries*n_ff_base));
    ggml_cuda_pool_alloc<float>              glu_bonus(ctx.pool(), has_bonus ? (size_t) (n_entries*n_ff_slice) : 1);
    ggml_cuda_pool_alloc<int4>               src1_q_base(ctx.pool(), (size_t) (npairs_max*2*MMQ_FEW_Q8_1_INT4));
    ggml_cuda_pool_alloc<int4>               src1_q_bonus(ctx.pool(), has_bonus ? (size_t) (npairs_bon_max*MMQ_FEW_Q8_1_INT4) : 1);
    ggml_cuda_pool_alloc<float>              tmp_down_base(ctx.pool(), (size_t) (n_entries*n_embd));
    ggml_cuda_pool_alloc<float>              tmp_down_bonus(ctx.pool(), has_bonus ? (size_t) (n_entries*n_embd) : 1);

    int32_t * base_slot_map  = slot_maps.get();
    int32_t * bonus_slot_map = base_slot_map + n_entries;
    int32_t * meta_counts    = bonus_slot_map + n_entries;

    // 1. Build unified expert groups, slice schedule, and compact slot maps from ids.
    const uint3 n_used_fd = init_fastdiv_values((uint32_t) n_used);
    {
        const ggml_cuda_kernel_launch_params p_work(dim3(1, 1, 1), dim3((unsigned) work_threads, 1, 1), 0, stream);
        if (n_tokens <= 128) {
            ggml_cuda_kernel_launch(mmq_tma_banks_build_work<4>, p_work,
                (const int32_t *) ids->data, groups.get(), slices.get(), base_slot_map, bonus_slot_map, meta_counts,
                (int) n_entries, n_used_fd, (int64_t) (ids->nb[1]/sizeof(int32_t)),
                (int) n_experts, bonus_first, bonus_count, bonus_stride, base_slices, npairs_max);
        } else {
            ggml_cuda_kernel_launch(mmq_tma_banks_build_work<8>, p_work,
                (const int32_t *) ids->data, groups.get(), slices.get(), base_slot_map, bonus_slot_map, meta_counts,
                (int) n_entries, n_used_fd, (int64_t) (ids->nb[1]/sizeof(int32_t)),
                (int) n_experts, bonus_first, bonus_count, bonus_stride, base_slices, npairs_max);
        }
    }

    // 2. Quantize cur once per token; its pdl_sync -> pdl_lc barrier publishes slices/groups before gate/up pre-wait warm.
    {
        const dim3 q_grid((unsigned) n_tokens, (unsigned) (MMQ_TMA_UNITS / 2), 1);
        const ggml_cuda_kernel_launch_params p_qtok(q_grid, dim3(128, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(mmq_tma_quantize_tokens_d4, p_qtok,
            (const float *) cur->data, q8_tokens.get(), (int64_t) (cur_tok_nb/sizeof(float)));
    }

    // 3. Persistent Q3_K gate/up + SITU over base and bonus slices.
    const auto & dev     = ggml_cuda_info().devices[ctx.device];
    const int    nsm     = dev.nsm;
    const int    eff_nsm = mmq_tma_banks_eff_nsm(nsm);
    {
        const int   tps_gu       = (int) (n_ff_slice / MMQ_TMA_TILE_ROWS);
        const uint3 tps_gu_fd    = init_fastdiv_values((uint32_t) tps_gu);
        const int   max_tiles_gu = n_slices_max * tps_gu;
        const int   gu_mult      = cta_mult > 0 ? cta_mult : 1;
        const int   grid_gu      = std::max(1, std::min(eff_nsm * gu_mult, max_tiles_gu));
        const int   warm_gu      = mmq_tma_prewait_tiles_per_cta(ctx.device, grid_gu, 2*MMQ_TMA_TILE_BYTES, true, (int) n_experts);

        auto launch_gu = [&](auto warps_tag) {
            constexpr int NW = decltype(warps_tag)::value;
            constexpr size_t smem_gu = (size_t) (2*MMQ_TMA_TILE_STRIDE) + 2*sizeof(uint64_t) +
                (size_t) (2*NW*4*WARP_SIZE)*sizeof(float);
            static std::atomic<int> max_smem_banks_gu[GGML_CUDA_MAX_DEVICES];
            mmq_tma_ensure_smem(ctx.device, mul_mat_q_tma_q3_K_banks_gate_up_situ<NW>, max_smem_banks_gu, smem_gu);
            const ggml_cuda_kernel_launch_params p_gu(
                dim3((unsigned) grid_gu, 1, 1), dim3(WARP_SIZE, NW, 1), smem_gu, stream);
            ggml_cuda_kernel_launch(mul_mat_q_tma_q3_K_banks_gate_up_situ<NW>, p_gu,
                *map_gu_base, *map_gu_bonus, (const int4 *) q8_tokens.get(),
                glu_base.get(), has_bonus ? glu_bonus.get() : (float *) nullptr,
                (const mmq_tma_bank_group *) groups.get(), (const int32_t *) slices.get(), (const int32_t *) meta_counts,
                (int) n_ff_base, (int) n_ff_slice, tps_gu_fd,
                (int64_t) (gu_base->nb[2]/MMQ_TMA_CHUNK), (int64_t) (n_ff_base*MMQ_TMA_ROW_BYTES/MMQ_TMA_CHUNK),
                has_bonus ? (int64_t) (gu_bonus->nb[2]/MMQ_TMA_CHUNK) : 0,
                has_bonus ? (int64_t) (n_ff_slice*MMQ_TMA_ROW_BYTES/MMQ_TMA_CHUNK) : 0,
                situ_beta, situ_lb, warm_gu, ctx.l2_issue_stop.ptr, narrow_max);
        };
        switch (gu_warps) {
            case  4: launch_gu(std::integral_constant<int,  4>{}); break;
            case  6: launch_gu(std::integral_constant<int,  6>{}); break;
            case  8: launch_gu(std::integral_constant<int,  8>{}); break;
            case 18: launch_gu(std::integral_constant<int, 18>{}); break;
            default: launch_gu(std::integral_constant<int,  9>{}); break;
        }
    }

    // 4. Quantize glu_base and glu_bonus in DS4 layout for down TMA.
    {
        const ggml_cuda_kernel_launch_params p_qdn(dim3((unsigned) npairs_max, 1, 1), dim3(128, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(quantize_mmq_banks_down_q8_1, p_qdn,
            (const float *) glu_base.get(), has_bonus ? (const float *) glu_bonus.get() : (const float *) nullptr,
            src1_q_base.get(), has_bonus ? src1_q_bonus.get() : (int4 *) nullptr,
            (const mmq_tma_bank_group *) groups.get(), (const int32_t *) meta_counts,
            (int) n_ff_base, (int) n_ff_slice, narrow_max);
    }

    // 5. Persistent Q4_K/Q5_K down projection over dn_base and dn_bonus slices.
    {
        const int   tps_dn         = (int) (n_embd / (32 * dn_wgroups));
        const uint3 tps_dn_fd      = init_fastdiv_values((uint32_t) tps_dn);
        const int   max_tiles_dn   = n_slices_max * tps_dn;
        const int   tile_bytes_dn  = 32 * dn_wgroups * unit_bytes_dn;
        const int   tile_stride_dn = ((tile_bytes_dn + 127) / 128) * 128;
        int nstages = req_stages > 0 ? req_stages : 2;
        while (nstages > 2) {
            const size_t need = (size_t) (nstages * tile_stride_dn) + (size_t) nstages * sizeof(uint64_t) +
                (size_t) (2 * dn_wgroups * 4 * WARP_SIZE) * sizeof(float);
            if (need <= dev.smpbo) {
                break;
            }
            --nstages;
        }
        const size_t smem_dn = (size_t) (nstages * tile_stride_dn) + (size_t) nstages * sizeof(uint64_t) +
            (size_t) (2 * dn_wgroups * 4 * WARP_SIZE) * sizeof(float);

        auto launch_dn = [&](auto type_tag, auto warps_tag, auto occ_tag) {
            constexpr ggml_type T   = decltype(type_tag)::value;
            constexpr int       NW  = decltype(warps_tag)::value;
            constexpr int       OCC = decltype(occ_tag)::value;
            static std::atomic<int> max_smem_dn[GGML_CUDA_MAX_DEVICES];
            mmq_tma_ensure_smem(ctx.device, mul_mat_q_tma_q45_K_banks_down<T, NW, OCC>, max_smem_dn, smem_dn);
            const int smem_occ = std::max(1, (int) ((100 * 1024) / (smem_dn + 1024)));
            const int eff_occ  = cta_mult > 0 ? cta_mult : std::min(OCC, smem_occ);
            const int grid_dn  = std::max(1, std::min(eff_nsm * eff_occ, max_tiles_dn));
            const int warm_dn  = mmq_tma_prewait_tiles_per_cta(ctx.device, grid_dn, tile_bytes_dn, true, (int) n_experts);
            const ggml_cuda_kernel_launch_params p_dn(
                dim3((unsigned) grid_dn, 1, 1), dim3(WARP_SIZE, NW, 1), smem_dn, stream);
            ggml_cuda_kernel_launch(mul_mat_q_tma_q45_K_banks_down<T, NW, OCC>, p_dn,
                *map_dn_base, *map_dn_bonus,
                (const int4 *) src1_q_base.get(), has_bonus ? (const int4 *) src1_q_bonus.get() : (const int4 *) nullptr,
                tmp_down_base.get(), has_bonus ? tmp_down_bonus.get() : (float *) nullptr,
                (const mmq_tma_bank_group *) groups.get(), (const int32_t *) slices.get(), (const int32_t *) meta_counts,
                (int) n_embd, tps_dn_fd,
                (int64_t) (dn_base->nb[2]/row_bytes_dn_b),
                has_bonus ? (int64_t) (dn_bonus->nb[2]/row_bytes_dn_n) : 0,
                warm_dn, ctx.l2_issue_stop.ptr, narrow_max, nstages);
        };
        auto dispatch_dn = [&](auto type_tag) {
            constexpr ggml_type T = decltype(type_tag)::value;
            switch (dn_warps) {
                case 4:  launch_dn(type_tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}); break;
                case 8:  launch_dn(type_tag, std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}); break;
                default: launch_dn(type_tag, std::integral_constant<int, 2>{}, std::integral_constant<int, mmq_tma_q45_occ<T, 2>()>{}); break;
            }
        };
        if (dn_base->type == GGML_TYPE_Q4_K) {
            dispatch_dn(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
        } else {
            dispatch_dn(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
        }
    }

    // 6. Deterministic slot-order weighted sum combining base and bonus partials.
    {
        const dim3 sum_grid((unsigned) ((n_embd/4 + work_threads - 1)/work_threads), (unsigned) n_tokens, 1);
        const ggml_cuda_kernel_launch_params p_sum(sum_grid, dim3((unsigned) work_threads, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(mmq_tma_banks_weighted_sum_kernel, p_sum,
            (const float *) tmp_down_base.get(), has_bonus ? (const float *) tmp_down_bonus.get() : (const float *) nullptr,
            (const int32_t *) base_slot_map, (const int32_t *) bonus_slot_map,
            (const float *) weights->data, (float *) dst->data,
            (int) n_embd, (int) n_used, (int) (dst->nb[1]/sizeof(float)),
            (int64_t) (weights->nb[1]/sizeof(float)), (int64_t) (weights->nb[2]/sizeof(float)), has_bonus);
    }

    return true;
}

#else

bool ggml_cuda_mmq_tma_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                          const ggml_tensor * ids, ggml_tensor * dst, const bool ids_ready) {
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst, ids_ready);
    return false;
}

bool ggml_cuda_mmq_tma_gate_up_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
                                    const ggml_tensor * ids, ggml_tensor * glu, int32_t first, int32_t count,
                                    float beta, float lb, const int32_t * precomputed_local_ids,
                                    bool zero_non_owned, int32_t expert_stride) {
    GGML_UNUSED_VARS(ctx, w, x, ids, glu, first, count, beta, lb, precomputed_local_ids, zero_non_owned, expert_stride);
    return false;
}

bool ggml_cuda_mmq_tma_down_weighted_sum(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
                                         const ggml_tensor * ids, const ggml_tensor * weights, ggml_tensor * dst,
                                         int32_t first, int32_t count,
                                         const int32_t * precomputed_local_ids, int32_t expert_stride) {
    GGML_UNUSED_VARS(ctx, w, x, ids, weights, dst, first, count, precomputed_local_ids, expert_stride);
    return false;
}

bool ggml_cuda_mmq_tma_moe_expert_banks(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    return false;
}

#endif
