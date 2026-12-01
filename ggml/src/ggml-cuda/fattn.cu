#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"
#include "fattn-rel-decode.cuh"
#include "fattn-rel-mma.cuh"
#include "fattn-rel-prefill.cuh"
#include "fattn-rel-runs.cuh"
#include "fattn-rel-rows.cuh"
#include "ggml-attn-mask.h"

#include <atomic>

// ggml_flash_attn_ext_add_rel_pos: a bias of its own a Q head, which the kernels add as they load the mask
static bool ggml_cuda_fattn_rel_pos(const ggml_tensor * dst) {
    return dst->op == GGML_OP_FLASH_ATTN_EXT && dst->src[6] != nullptr;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// A row with more finite cells than n_kv_max breaks ggml_flash_attn_ext_set_n_kv_max's contract, and its first n_kv_max
// would attend to part of the row without a sign: the launch traps instead, and the next sync fails
static __device__ __forceinline__ void flash_attn_sparse_check_count(
        const int count, const int n_kv_max, const int query, const int sequence) {
    if (count > n_kv_max && threadIdx.x == 0) {
        printf("ERROR: sparse flash attention: mask row %d of sequence %d has %d finite cells, over n_kv_max %d\n",
               query, sequence, count, n_kv_max);
        __trap();
    }
}

// A block a mask row: its finite entries' cells, ascending, into the row's n_kv_max indices, -1 past its count (a count
// over n_kv_max writes the first n_kv_max and traps: the bound is the graph's to keep), and the count into counts_ptr if set.
// Upstream's scan (8e93a9773): 256 threads, 2048 columns a round of scalar loads. A decode's one row is one block, so
// a round is a memory round trip: 11 us at 32K columns. GGML_CUDA_FATTN_SPARSE_SCAN_LEGACY=1, or a mask row not
// 16-byte aligned.
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_sparse_indices_legacy(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_kv_max,
        const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int values_per_lane = 8;
    const int tid      = threadIdx.x;
    const int warp     = tid / WARP_SIZE;
    const int lane     = tid % WARP_SIZE;
    const int sequence = blockIdx.y;
    const int query    = blockIdx.x;

    const half * mask = mask_ptr + sequence*s33 + query*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + query)*n_kv_max;

    __shared__ int warp_offsets[256/WARP_SIZE];
    __shared__ int row_count;
    __shared__ int chunk_count;

    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    for (int i0 = 0; i0 < ne30; i0 += blockDim.x*values_per_lane) {
        uint32_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*WARP_SIZE + lane;
            const bool selected = i < ne30 && isfinite(__half2float(mask[i]));
            selected_warp[item] = __ballot_sync(0xFFFFFFFF, selected);
            warp_count += __popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int offset = 0;
#pragma unroll
            for (int iw = 0; iw < 256/WARP_SIZE; ++iw) {
                const int count = warp_offsets[iw];
                warp_offsets[iw] = offset;
                offset += count;
            }
            chunk_count = offset;
        }
        __syncthreads();

        const uint32_t lane_mask = lane == 0 ? 0 : (1u << lane) - 1;
        int warp_item_offset = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*WARP_SIZE + lane;
            const int dst = row_count + warp_offsets[warp] + warp_item_offset + __popc(selected_warp[item] & lane_mask);
            if ((selected_warp[item] & (uint32_t(1) << lane)) && dst < n_kv_max) {
                indices[dst] = i;
            }
            warp_item_offset += __popc(selected_warp[item]);
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_count;
        }
        __syncthreads();
    }

    const int count = row_count;
    flash_attn_sparse_check_count(count, n_kv_max, query, sequence);
    if (counts_ptr && tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + query] = min(count, n_kv_max);
    }
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        indices[i] = -1;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}

// The same lists, one block of 1024 threads a row: a thread tests 32 consecutive columns from four 16-byte loads issued
// together, so up to 32768 columns are one round trip, and a block-wide scan of the threads' counts places each
// thread's cells after the lower columns'. The row is 16-byte aligned and ne30 % 8 == 0.
static constexpr int sparse_scan_threads = 1024;
static constexpr int sparse_scan_cols    = 32;

__launch_bounds__(sparse_scan_threads, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_kv_max,
        const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int nwarps = sparse_scan_threads/WARP_SIZE;
    static_assert(nwarps == WARP_SIZE, "one warp scans the warps' sums");
    const int tid      = threadIdx.x;
    const int warp     = tid / WARP_SIZE;
    const int lane     = tid % WARP_SIZE;
    const int sequence = blockIdx.y;
    const int query    = blockIdx.x;

    const half * mask = mask_ptr + sequence*s33 + query*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + query)*n_kv_max;

    __shared__ int warp_sums[nwarps];
    int row_count = 0;

    for (int i0 = 0; i0 < ne30; i0 += sparse_scan_threads*sparse_scan_cols) {
        const int c0 = i0 + tid*sparse_scan_cols;

        // 8 halves a load, -inf past the row (ne30 % 8 == 0: a load is all in or all out)
        uint4 v[sparse_scan_cols/8];
#pragma unroll
        for (int j = 0; j < sparse_scan_cols/8; ++j) {
            v[j] = c0 + 8*j < ne30 ? ((const uint4 *) (mask + c0))[j] : make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);
        }

        // bit c: column c0 + c is finite (a half is inf or nan exactly when its exponent bits are all set)
        uint32_t finite = 0;
#pragma unroll
        for (int j = 0; j < sparse_scan_cols/8; ++j) {
            const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                finite |= uint32_t((w[k] & 0x00007C00u) != 0x00007C00u) << (8*j + 2*k + 0);
                finite |= uint32_t((w[k] & 0x7C000000u) != 0x7C000000u) << (8*j + 2*k + 1);
            }
        }
        const int count = __popc(finite);

        // inclusive scan of the counts in the warp, then of the warps' sums
        int incl = count;
#pragma unroll
        for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
            const int t = __shfl_up_sync(0xFFFFFFFF, incl, offset);
            incl += lane >= offset ? t : 0;
        }
        if (lane == WARP_SIZE - 1) {
            warp_sums[warp] = incl;
        }
        __syncthreads();
        if (warp == 0) {
            int s = warp_sums[lane];
#pragma unroll
            for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
                const int t = __shfl_up_sync(0xFFFFFFFF, s, offset);
                s += lane >= offset ? t : 0;
            }
            warp_sums[lane] = s;
        }
        __syncthreads();

        int dst = row_count + (warp == 0 ? 0 : warp_sums[warp - 1]) + incl - count;
        while (finite != 0 && dst < n_kv_max) {
            indices[dst++] = c0 + __ffs(finite) - 1;
            finite &= finite - 1;
        }
        row_count += warp_sums[nwarps - 1];
        __syncthreads(); // the next chunk rewrites warp_sums
    }

    flash_attn_sparse_check_count(row_count, n_kv_max, query, sequence);
    if (counts_ptr && tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + query] = min(row_count, n_kv_max);
    }
    for (int i = row_count + tid; i < n_kv_max; i += sparse_scan_threads) {
        indices[i] = -1;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_kv_max, cudaStream_t stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(mask, indices, counts, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is only supported on NVIDIA CUDA");
#else
    GGML_ASSERT(mask->type == GGML_TYPE_F16);
    static const bool scan_legacy = ggml_env_switch("GGML_CUDA_FATTN_SPARSE_SCAN_LEGACY");
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const bool aligned = (uintptr_t) mask->data % 16 == 0 && mask->ne[0] % 8 == 0 && s31 % 8 == 0 && s33 % 8 == 0;
    const bool wide = !scan_legacy && aligned;
    const dim3 blocks_num(mask->ne[1], mask->ne[3], 1);
    const dim3 block_dim(wide ? sparse_scan_threads : 256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);
    ggml_cuda_kernel_launch(wide ? flash_attn_mask_to_sparse_indices : flash_attn_mask_to_sparse_indices_legacy, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// One thread a q8_0 block of one slot of one (query row, sequence): the slot's cell, dequantized with the converter's
// arithmetic (dequantize_block_q8_0_f16: one half multiply of the exact int8 by the block's scale) into the cell's place in
// the dense f16 copy. Slots [0, n_kv_max) are the row's indices (-1: none), slot n_kv_max is cell 0, which the K tile load
// reads for a slot with no cell when it copies asynchronously (flash_attn_ext_f16_load_tile, the single stage's): left
// unconverted it is whatever the scratch held, and the masked cell's 0 x V turns a non-finite one into NaN.
static __global__ void flash_attn_gather_k_q8_0(
        const char * __restrict__ K, const int32_t * __restrict__ indices, half * __restrict__ K_f16,
        const size_t nb11, const size_t nb13, const int64_t ne1, const int nblocks, const int n_kv_max, const int ne31) {
    const int64_t item = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const int64_t slot = item / nblocks;
    if (slot > n_kv_max) {
        return;
    }
    const int block    = item % nblocks;
    const int row      = blockIdx.y;
    const int sequence = blockIdx.z;

    const int32_t cell = slot < n_kv_max ? indices[(int64_t(sequence)*ne31 + row)*n_kv_max + slot] : 0;
    if (cell < 0) {
        return;
    }

    const block_q8_0 * b = (const block_q8_0 *) (K + sequence*nb13 + cell*nb11) + block;
    const half d  = b->d;
    const char2 * qs = (const char2 *) b->qs;
    half2 * y = (half2 *) (K_f16 + (sequence*ne1 + cell)*(int64_t(nblocks)*QK8_0) + block*QK8_0);
#pragma unroll
    for (int i = 0; i < QK8_0/2; ++i) {
        y[i] = __hmul2(make_half2(qs[i].x, qs[i].y), __half2half2(d));
    }
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_gather_k_q8_0(
        const char * K, size_t nb11, size_t nb13, int64_t ne0, int64_t ne1, half * K_f16, const int32_t * indices,
        int32_t n_kv_max, int64_t ne31, int64_t n_tokens, int64_t n_seq, cudaStream_t stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(K, nb11, nb13, ne0, ne1, K_f16, indices, n_kv_max, ne31, n_tokens, n_seq, stream);
    GGML_ABORT("sparse flash attention is only supported on NVIDIA CUDA");
#else
    GGML_ASSERT(ne0 % QK8_0 == 0);
    const int nblocks = ne0 / QK8_0;
    const int64_t items = int64_t(n_kv_max + 1)*nblocks;
    const int threads = 256;
    const dim3 blocks_num((items + threads - 1)/threads, n_tokens, n_seq);
    flash_attn_gather_k_q8_0<<<blocks_num, threads, 0, stream>>>(K, indices, K_f16, nb11, nb13, ne1, nblocks, n_kv_max, int(ne31));
    CUDA_CHECK(cudaGetLastError());
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

// GGML_CUDA_FATTN_SPARSE_LEGACY=1: the hint is ignored, and the dense kernel runs as it did before the gather: over the
// KV steps a row of its Q tile sees (launch_fattn's kv_live, 2f0ca785a), the whole cache under the mask only with
// GGML_CUDA_FATTN_LIVE_TILES_LEGACY=1 as well.
// The gather reads n_kv_max cells a query; the dense kernel reads the cache once for up to 64/ncols2 queries. The gather
// wins where the cache is at least those queries' cells (GLM-5.3's DSA shape, 32 heads on the latent, RTX 5080 and
// 5070 Ti: at 0.25-0.99x the dense time wherever K >= n_gather, at 1.13-1.27x wherever it is under; upstream's 2x margin
// gave up a verify's 3 tokens at 8K cells, 0.73x, and a prefill at 16K, 0.63-0.72x).
// GGML_CUDA_FATTN_SPARSE_HEADS_SWITCHOVER=1: where the 32-head tile takes the launch (sparse_heads_take), the gather reads a
// query's cells once for 32 heads, so it wins from 2 queries' cells, 4160 for GLM's 2080. Between that and the 8-head
// tile's switch-over it replaces the masked dense kernel, a different summation: not bit for bit.
static __global__ void flash_attn_sparse_counts(const int32_t * indices, int32_t * counts, int bound, int64_t nrows) {
    const int64_t row = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (row >= nrows) { return; }
    const int32_t * ids = indices + row*bound;
    int lo = 0, hi = bound;
    while (lo < hi) {
        const int mid = lo + (hi-lo)/2;
        if (ids[mid] >= 0) { lo = mid+1; } else { hi = mid; }
    }
    counts[row] = lo;
}

void ggml_cuda_flash_attn_ext_sparse_counts(const ggml_tensor * indices, int32_t * counts, cudaStream_t stream) {
    const int64_t nrows = indices->ne[1]*indices->ne[3];
    flash_attn_sparse_counts<<<(nrows+255)/256, 256, 0, stream>>>((const int32_t *) indices->data, counts, indices->ne[0], nrows);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int device, const ggml_tensor * dst, const int ncols2) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(device, dst, ncols2);
    return false;
#else
    static const bool sparse_legacy    = ggml_env_switch("GGML_CUDA_FATTN_SPARSE_LEGACY");
    static const bool heads_switchover = ggml_env_switch("GGML_CUDA_FATTN_SPARSE_HEADS_SWITCHOVER");

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];
    const int cc = ggml_cuda_info().devices[device].cc;

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    const int32_t n_kv_max = ggml_flash_attn_ext_get_n_kv_max(dst);
    const int ncols2_gather = heads_switchover && ncols2 == 8 && ggml_cuda_flash_attn_ext_mma_f16_sparse_heads_take(device, dst) ? 32 : ncols2;
    const int64_t n_gather = std::min<int64_t>(Q->ne[1], 64/ncols2_gather) * n_kv_max;
    if (dst->op == GGML_OP_FLASH_ATTN_EXT_SPARSE) {
        return GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && n_kv_max > 0;
    }
    return !sparse_legacy && GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && dst->src[5] == nullptr &&
        mask != nullptr && mask->type == GGML_TYPE_F16 && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= std::max<int64_t>(4096, n_gather);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

// The 32-head tile takes a sparse launch of GLM's 512-wide latent with 32 heads or a multiple on it, where the 8-head tiles
// number at least 4 for each block of the 8-head launch's stream-k grid: the tiles that grid splits, which its kernel redoes
// after the head tile, are then a few of them. The block count is the bound the shared memory sets on the blocks an SM holds,
// at least the occupancy launch_fattn finds, so the test only errs toward the 8-head launch.
// GGML_CUDA_FATTN_SPARSE_HEADS_LEGACY=1: the 8-head launch alone.
bool ggml_cuda_flash_attn_ext_mma_f16_sparse_heads_take(const int device, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(device, dst);
    return false;
#else
    static const bool heads_legacy = ggml_env_switch("GGML_CUDA_FATTN_SPARSE_HEADS_LEGACY");

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const int id = device;
    const ggml_cuda_device_info::cuda_device_info & info = ggml_cuda_info().devices[id];

    const int64_t gqa_ratio = Q->ne[2] / K->ne[2];
    if (heads_legacy || !GGML_CUDA_CC_IS_NVIDIA(info.cc) || !turing_mma_available(info.cc) ||
            Q->ne[0] != 512 || V->ne[0] != 512 || gqa_ratio % 32 != 0) {
        return false;
    }

    static int smem_sm[GGML_CUDA_MAX_DEVICES]    = {0}; // shared memory an SM holds, and what each block reserves of it
    static int smem_block[GGML_CUDA_MAX_DEVICES] = {0};
    if (smem_sm[id] == 0) {
        CUDA_CHECK(cudaDeviceGetAttribute(&smem_block[id], cudaDevAttrReservedSharedMemoryPerBlock, id));
        CUDA_CHECK(cudaDeviceGetAttribute(&smem_sm[id], cudaDevAttrMaxSharedMemoryPerMultiprocessor, id));
    }
    const fattn_mma_geometry geom = ggml_cuda_fattn_mma_get_geometry<512, 512, 1, 8, GGML_TYPE_F16, GGML_TYPE_F16>(info.cc, info.warp_size);
    const int64_t blocks = int64_t(smem_sm[id] / (geom.nbytes_shared + smem_block[id])) * info.nsm;
    const int64_t ntiles = Q->ne[1] * (gqa_ratio/8) * K->ne[2] * Q->ne[3];
    return ntiles >= 4*blocks;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_flash_attn_ext_get_n_kv_max(dst);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)) && dst->src[5] == nullptr &&
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max);
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // the sparse variant is one token a tile, whatever the batch
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        if (ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(ctx.device, dst, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2>(ctx, dst);
}

template <int DKQ, int DV>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head
    // as is a relative position bias
    bool use_gqa_opt = (mask || dst->op == GGML_OP_FLASH_ATTN_EXT_SPARSE) && (!mask || mask->ne[2] == 1) &&
        !ggml_cuda_fattn_rel_pos(dst) && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    // On Volta the GQA optimizations aren't as impactful vs. minimizing wasted compute:
    if (cc == GGML_CUDA_CC_VOLTA) {
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
            return;
        }

        if constexpr (DKQ <= 256) {
            if (use_gqa_opt && gqa_ratio % 2 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
                return;
            }

            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst);
            return;
        } else {
            GGML_ABORT("fatal error");
        }
    }

    // On RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask.
    if (amd_wmma_available(cc)) {
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 2 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
            return;
        }
    }

    if (use_gqa_opt && gqa_ratio > 4) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 2) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 1) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
        return;
    }

    if constexpr (DKQ <= 256) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst);
    } else {
        GGML_ABORT("fatal error");
    }
}

// q4_0 or q8_0 K/V (both of one type) with head size 256 and GQA > 4 are read by the MMA kernel directly, without the
// f16 copy of K and V. Must match the ncols2 == 8 choice of ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2, it also
// sizes the f16 buffer. GGML_CUDA_FATTN_Q4_0_LEGACY / GGML_CUDA_FATTN_Q8_0_LEGACY restore the stock kernels for that
// type (the f16 copy, the vector kernel for decode): the A/B for each path within one binary, and its off switch.
static bool ggml_cuda_fattn_mma_raw(const int cc, const ggml_tensor * dst) {
    static const bool legacy_q4_0 = ggml_env_switch("GGML_CUDA_FATTN_Q4_0_LEGACY");
    static const bool legacy_q8_0 = ggml_env_switch("GGML_CUDA_FATTN_Q8_0_LEGACY");

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (ggml_flash_attn_ext_get_kv_rows(dst) != nullptr) {
        return false; // kv_rows (ggml_flash_attn_ext_rows): the f16 path reads K/V through them
    }
    if (ggml_cuda_fattn_rel_pos(dst)) {
        return false; // a bias a Q head: one head a tile, not the raw kernel's GQA tiles
    }
    // head size 256, and 128 for q8_0 alone (GGML_CUDA_FATTN_RAW_D128_LEGACY=1: the f16 copy there)
    static const bool legacy_d128 = ggml_env_switch("GGML_CUDA_FATTN_RAW_D128_LEGACY");
    const bool d128 = K->ne[0] == 128 && K->type == GGML_TYPE_Q8_0 && !legacy_d128;
    if (K->type != V->type || (K->ne[0] != 256 && !d128) || V->ne[0] != K->ne[0]) {
        return false;
    }
    switch (K->type) {
        case GGML_TYPE_Q4_0:
            if (legacy_q4_0) {
                return false;
            }
            break;
        case GGML_TYPE_Q8_0:
            if (legacy_q8_0) {
                return false;
            }
            break;
        default:
            return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc)) {
        return false; // needs cp.async and the int8 m16n8k32 MMA
    }

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    if (!mask || max_bias != 0.0f || K->ne[1] % FATTN_KQ_STRIDE != 0 || Q->ne[2] / K->ne[2] <= 4) {
        return false;
    }
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        // q8_0 rows of head size 128 are 136 bytes, copied in 8 byte chunks
        const size_t align = d128 && (t == K || t == V) ? 8 : 16;
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % align != 0) {
                return false; // Q and mask as in use_gqa_opt, q4_0 rows are copied in 16 byte chunks
            }
        }
    }
    return true;
}

// A q4_0 or q8_0 K/V of head size 128 under a relative position bias (Inkling 2: a bias a Q head, so one Q head a tile,
// ncols2 == 1) is read without the f16 copy of K and V: each tile's rows are converted as they load
// (flash_attn_ext_deq_dense_load_tile) to the values the copy holds, so the output is the copy's bit for bit. The copy was
// 4 bytes a cell and KV head in the compute buffer, sized for the whole cache and written again by every attention.
// Shapes, strides and view offsets only: the f16 buffer's size (ggml_cuda_flash_attn_ext_get_alloc_size) asks before K
// has an address and the launch after, and both must agree. GGML_CUDA_FATTN_DEQ_DENSE_LEGACY=1: the f16 copy.
static bool ggml_cuda_fattn_mma_deq_dense(const int cc, const ggml_tensor * dst) {
    static const bool legacy = ggml_env_switch("GGML_CUDA_FATTN_DEQ_DENSE_LEGACY");

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if (legacy || !ggml_cuda_fattn_rel_pos(dst) || ggml_flash_attn_ext_get_kv_rows(dst) != nullptr) {
        return false; // kv_rows (ggml_flash_attn_ext_rows): the f16 path reads K/V through them
    }
    const ggml_tensor * hot_kv = ggml_flash_attn_ext_get_hot_kv(dst);
    if (hot_kv && ((hot_kv->data && ((uintptr_t) hot_kv->data % 16 != 0)) ||
            (hot_kv->view_src ? hot_kv->view_offs : 0) % 16 != 0 ||
            hot_kv->nb[1] % 16 != 0 || hot_kv->nb[2] % 16 != 0 || hot_kv->nb[3] % 16 != 0)) {
        return false;
    }
    if (K->type != V->type || (K->type != GGML_TYPE_Q4_0 && K->type != GGML_TYPE_Q8_0) ||
            Q->ne[0] != 128 || K->ne[0] != 128 || V->ne[0] != 128) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc)) {
        return false; // needs cp.async
    }

    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        return false;
    }
    // rows of 136 (q8_0) or 72 (q4_0) bytes are copied in 8 byte chunks
    for (const ggml_tensor * t : {K, V}) {
        if ((t->view_src ? t->view_offs : 0) % 8 != 0) {
            return false;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 8 != 0) {
                return false;
            }
        }
    }
    return true;
}

// One or two decode rows on such a cache take the MMA kernel's in-place read too, from this many cells on, where they took
// the vector kernel, which reads K and V thread by thread (4 sessions on an RTX 5090 at 38K tokens each ran 66.6 tokens a
// second a session on the MMA read where one session alone ran 57 on the vector kernel).
// GGML_CUDA_FATTN_DEQ_DENSE_MIN_KV (default 4096): the cells; above any cache, the vector kernel as before.
static bool ggml_cuda_fattn_deq_dense_small_batch(const int cc, const ggml_tensor * dst) {
    static const int64_t min_kv = ggml_env_int("GGML_CUDA_FATTN_DEQ_DENSE_MIN_KV");
    return dst->src[1]->ne[1] >= min_kv && ggml_cuda_fattn_mma_deq_dense(cc, dst);
}

// GLM-5.3's DSA attention on a q8_0 latent cache, V a view of K: the sparse launch reads the q8_0 rows its indices name,
// each converted to f16 in the K tile and read there by V (flash_attn_ext_deq_load_tile), with no f16 copy of K. The
// launch ggml_cuda_flash_attn_ext_mma_f16 takes, and the f16 buffer's size (ggml_cuda_flash_attn_ext_get_alloc_size), both
// ask this, so a launch never writes a copy its buffer has no room for. It holds where the f16 path takes the sparse 8-head
// launch (switch_ncols2's GQA tile for more than 4 heads on a K head, then shall_use_sparse), and where the rows can be copied
// in 16-byte chunks: from a view's offset, which data is known by at the graph's allocation. The q8_0 values the kernel
// converts are an f16 copy's, so its output is the copy's bit for bit.
// GGML_CUDA_FATTN_SPARSE_DEQ_LEGACY=1: the f16 copy, the cells' gather for a decode or a verify and the whole K otherwise.
static bool ggml_cuda_fattn_mma_sparse_deq(const int device, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(device, dst);
    return false;
#else
    static const bool deq_legacy = ggml_env_switch("GGML_CUDA_FATTN_SPARSE_DEQ_LEGACY");

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const int cc = ggml_cuda_info().devices[device].cc;

    if (deq_legacy || (K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_Q4_0) || Q->ne[0] != 512 || K->ne[0] != 512 ||
            V->ne[0] != 512 || !ggml_cuda_fattn_V_same_as_K(dst)) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc)) {
        return false; // cp.async
    }

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    if ((!mask && dst->op != GGML_OP_FLASH_ATTN_EXT_SPARSE) || max_bias != 0.0f || K->ne[1] % FATTN_KQ_STRIDE != 0 || Q->ne[2] % K->ne[2] != 0 || Q->ne[2] / K->ne[2] <= 4) {
        return false;
    }
    for (const ggml_tensor * t : {Q, mask}) {
        if (!t) { continue; }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false; // use_gqa_opt's alignment
            }
        }
    }
    // rows copied in 16-byte chunks. Shapes, strides and the view's offset only: get_alloc_size asks before K has an
    // address and the launch after, and both must agree or the launch writes an f16 copy nobody reserved. A buffer's
    // base is aligned past 16 bytes, so the address is the launch's assert (ggml_cuda_flash_attn_ext_mma_f16_case).
    const size_t offs = K->view_src ? K->view_offs : 0;
    if (offs % 16 != 0 || K->nb[1] % 16 != 0 || K->nb[2] % 16 != 0 || K->nb[3] % 16 != 0) {
        return false;
    }
    return ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(device, dst, 8);
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, ggml_type type_KV>
static void ggml_cuda_flash_attn_ext_mma_raw_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr int ncols2 = 8;
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];

    // the raw tiles are copied in 16 byte chunks, or in 8 where a row is not a multiple of 16 (q8_0, head size 128)
    constexpr size_t align = (DKQ/QK8_0)*sizeof(block_q8_0) % 16 == 0 || type_KV != GGML_TYPE_Q8_0 ? 16 : 8;
    GGML_ASSERT((uintptr_t) dst->src[1]->data % align == 0 && (uintptr_t) dst->src[2]->data % align == 0);

    // An 8 head tile pads GQA 6 with 2 empty heads, a quarter of its work. With 32 or more tokens a 32 token x 2 head
    // tile of the same width has no padding, and every K/V tile it reads serves 64 Q columns instead of 48.
    const int gqa_ratio = Q->ne[2] / K->ne[2];
    if (gqa_ratio % 8 != 0 && gqa_ratio % 2 == 0 && Q->ne[1] >= 32) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32, 2, type_KV, type_KV>(ctx, dst);
        return;
    }

    // A single token also takes the 2 token tile: K*Q with 16 Q columns per warp runs on int8 tensor cores
    // (flash_attn_ext_raw_KQ), which beat the 1 token tile at every context length tried (4096 to 262144).
    if (Q->ne[1] <= 16/ncols2) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2, type_KV, type_KV>(ctx, dst);
        return;
    }
    if (Q->ne[1] <= 32/ncols2) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2, type_KV, type_KV>(ctx, dst);
        return;
    }
    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_KV, type_KV>(ctx, dst);
}

// The launch ggml_cuda_fattn_mma_deq_dense takes: one Q head a tile, the token tile
// ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1 picks at ncols2 == 1.
template <int DKQ, int DV, ggml_type type_KV>
static void ggml_cuda_flash_attn_ext_mma_deq_dense_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q      = dst->src[0];
    const ggml_tensor * hot_kv = ggml_flash_attn_ext_get_hot_kv(dst);

    GGML_ASSERT((uintptr_t) dst->src[1]->data % 8 == 0 && (uintptr_t) dst->src[2]->data % 8 == 0);
    GGML_ASSERT(!hot_kv || (uintptr_t) hot_kv->data % 16 == 0);

    if (Q->ne[1] <= 8) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV,  8, 1, type_KV, type_KV>(ctx, dst);
    } else if (Q->ne[1] <= 16) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16, 1, type_KV, type_KV>(ctx, dst);
    } else if (Q->ne[1] <= 32) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32, 1, type_KV, type_KV>(ctx, dst);
    } else {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64, 1, type_KV, type_KV>(ctx, dst);
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            if (ggml_cuda_fattn_mma_raw(cc, dst)) {
                ggml_cuda_flash_attn_ext_mma_raw_switch_ncols1<128, 128, GGML_TYPE_Q8_0>(ctx, dst);
                break;
            }
            if (ggml_cuda_fattn_mma_deq_dense(cc, dst)) {
                if (K->type == GGML_TYPE_Q4_0) {
                    ggml_cuda_flash_attn_ext_mma_deq_dense_switch_ncols1<128, 128, GGML_TYPE_Q4_0>(ctx, dst);
                } else {
                    ggml_cuda_flash_attn_ext_mma_deq_dense_switch_ncols1<128, 128, GGML_TYPE_Q8_0>(ctx, dst);
                }
                break;
            }
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            if (ggml_cuda_fattn_mma_raw(cc, dst)) {
                if (K->type == GGML_TYPE_Q4_0) {
                    ggml_cuda_flash_attn_ext_mma_raw_switch_ncols1<256, 256, GGML_TYPE_Q4_0>(ctx, dst);
                } else {
                    ggml_cuda_flash_attn_ext_mma_raw_switch_ncols1<256, 256, GGML_TYPE_Q8_0>(ctx, dst);
                }
                break;
            }
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            if (ggml_cuda_fattn_mma_sparse_deq(ctx.device, dst)) {
                if (K->type == GGML_TYPE_Q4_0) {
                    ggml_cuda_flash_attn_ext_mma_f16_case<512, 512, 1, 8, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst);
                } else {
                    ggml_cuda_flash_attn_ext_mma_f16_case<512, 512, 1, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst);
                }
                break;
            }
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)

    return nullptr;
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
    BEST_FATTN_KERNEL_REL_DECODE = 500,
    BEST_FATTN_KERNEL_REL_SHORT  = 510,
    BEST_FATTN_KERNEL_REL_PREFILL = 520,
    BEST_FATTN_KERNEL_REL_ROWS    = 530,
    BEST_FATTN_KERNEL_SWA_RING    = 540,
};

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel_impl(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    // The kernels read Q, float K/V and the mask in chunks of up to 16 bytes (float4/int4 loads, cp.async), so one
    // whose data does not start at a multiple of 16 bytes (a view offset by an odd number of elements, say) would fault
    // with a misaligned address. There is no kernel for it here; this also runs in supports_op, before allocation, so
    // such an operand goes to another backend.
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t != nullptr && !ggml_is_quantized(t->type) && !ggml_cuda_data_is_aligned(t, 16)) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && !ggml_cuda_fattn_rel_pos(dst) && max_bias == 0.0f &&
        n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;
    if (dst->op == GGML_OP_FLASH_ATTN_EXT_SPARSE) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
        return BEST_FATTN_KERNEL_NONE;
#else
        const ggml_tensor * ids = dst->src[5];
        if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !turing_mma_available(cc) || Q->type != GGML_TYPE_F32 ||
                Q->ne[0] != 512 || K->ne[0] != 512 || V->ne[0] != 512 || K->ne[2] != 1 || V->ne[2] != 1 ||
                K->ne[1] % FATTN_KQ_STRIDE != 0 || gqa_ratio <= 4 || !ids ||
                ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) || ids->ne[0] % 32 != 0 ||
                ids->ne[1] != Q->ne[1] || ids->ne[2] != 1 || ids->ne[3] != Q->ne[3]) {
            return BEST_FATTN_KERNEL_NONE;
        }
        for (const ggml_tensor * t : {Q, K, V}) {
            if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_Q8_0 && t->type != GGML_TYPE_Q4_0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!ggml_is_quantized(t->type)) {
                for (int i = 1; i < GGML_MAX_DIMS; ++i) {
                    if (t->nb[i] % 16 != 0) { return BEST_FATTN_KERNEL_NONE; }
                }
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
#endif
    }

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // only the MMA kernel reads K/V through kv_rows
    if (kv_rows) {
        return GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask && Q->ne[0] != 40 && Q->ne[0] != 72 ?
            BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    const bool can_use_vector_kernel = Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        if (can_use_vector_kernel) {
            if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
                // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4
                const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                    ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                    ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(device, dst, 8);
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    // The vector kernel reads K and V once per Q head, the raw q4_0 / q8_0 MMA kernel once per GQA group.
                    // Decoding on an RTX 5080 the MMA kernel is ahead from 4096 tokens of context on (llama-bench tg64);
                    // q8_0 on an RTX 5090 too: level at 4096, +4 % at 8192, +10 % at 16384, 1.86x at 245760.
                    if (Q->ne[1] <= 2 && !(K->ne[1] >= 4096 && ggml_cuda_fattn_mma_raw(cc, dst)) &&
                            !ggml_cuda_fattn_deq_dense_small_batch(cc, dst)) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1 && !ggml_cuda_fattn_deq_dense_small_batch(cc, dst)) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 192) ? 16 : 8);
    int gqa_ratio_eff = 1;
    while (max_bias == 0.0f && (!mask || mask->ne[2] == 1) && gqa_ratio % (2*gqa_ratio_eff) == 0 && gqa_ratio_eff < ncols2_max) {
        gqa_ratio_eff *= 2;
    }

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * gqa_ratio_eff <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * gqa_ratio_eff <= 16) {
            return BEST_FATTN_KERNEL_TILE; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * gqa_ratio_eff > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * gqa_ratio_eff > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * gqa_ratio_eff > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * gqa_ratio_eff > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * gqa_ratio_eff > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return BEST_FATTN_KERNEL_TILE;
}

static bool ggml_cuda_fattn_may_use_rel_prefill(int device, const ggml_tensor * dst) {
    static const bool f32_prefill = ggml_env_switch("GGML_CUDA_FATTN_REL_PREFILL_F32");
    static const bool gqa_packed  = ggml_env_switch("GGML_CUDA_FATTN_REL_PACKED_PREFILL");
    const ggml_tensor * hot_kv = ggml_flash_attn_ext_get_hot_kv(dst);
    if ((!f32_prefill && !gqa_packed) || !ggml_cuda_fattn_rel_pos(dst) || !dst->src[9] || dst->src[4] || (dst->src[5] && !hot_kv) || !dst->src[3]) {
        return false;
    }
    if (hot_kv && ((hot_kv->view_offs | hot_kv->nb[1] | hot_kv->nb[2]) % 16 != 0)) {
        return false;
    }
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    const bool packed_ok = gqa_packed && k->ne[2] > 0 && q->ne[2] % k->ne[2] == 0 &&
            q->ne[2]/k->ne[2] >= 2 && q->ne[2]/k->ne[2] <= 8;
    if (!f32_prefill && !packed_ok) {
        return false;
    }
    static const int64_t decode_rows_min = ggml_env_int("GGML_CUDA_FATTN_REL_DECODE_ROWS_MIN");
    static const int64_t decode_rows_max = ggml_env_int("GGML_CUDA_FATTN_REL_DECODE_ROWS_MAX");
    static const int64_t dense_rows      = ggml_env_int("GGML_CUDA_FATTN_REL_DECODE_DENSE_ROWS");
    static const int64_t prefill_rows    = ggml_env_int("GGML_CUDA_FATTN_REL_PREFILL_ROWS_MAX");
    // Keep bounded decode and the unmarked decode batch of every session (23 as served) on their existing kernels.
    if (q->ne[1] >= decode_rows_min && q->ne[1] <= decode_rows_max && (ggml_flash_attn_ext_get_n_kv_max(dst) > 0 ||
            ggml_flash_attn_ext_has_low_mean_mask(dst) || (q->ne[1] == dense_rows && !ggml_flash_attn_ext_get_mask_prefix(dst)))) {
        return false;
    }
    float params[3];
    memcpy(params, dst->op_params, sizeof(params));
    const bool kv_f16 = k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16;
    const bool kv_quant_packed = packed_ok && q->ne[0] == 128 && k->type == v->type &&
            (fattn_rel_elem_one_byte(k->type) || k->type == GGML_TYPE_Q4_0);
    return ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_BLACKWELL &&
            (packed_ok || ggml_prec_get_acc(dst) == GGML_PREC_F32) &&
            params[1] == 0.0f && params[2] == 0.0f && q->ne[1] <= prefill_rows &&
            (q->ne[0] == 64 || q->ne[0] == 128) && q->ne[0] == k->ne[0] && k->ne[0] == v->ne[0] &&
            q->type == GGML_TYPE_F32 && (kv_f16 || kv_quant_packed) &&
            k->ne[1] <= INT_MAX - 2048 && k->ne[1] % 16 == 0 && mask->type == GGML_TYPE_I16 &&
            mask->ne[0]*16 >= k->ne[1] && mask->ne[1] >= q->ne[1];
}

// The vector and MMA kernels add a relative position bias over a mask without ALiBi, one Q head a tile, as the mask's cells
static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
    if (ggml_flash_attn_ext_is_swa_ring(dst)) {
        const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2];
        const auto type = k->type;
        return ggml_cuda_fattn_swa_ring_supported(device, type) &&
                type == v->type && q->type == GGML_TYPE_F32 && q->ne[0] == 128 && k->ne[0] == 128 && v->ne[0] == 128 &&
                q->ne[2]/k->ne[2] <= 8 && q->ne[3] == 1 && dst->src[9] ? BEST_FATTN_KERNEL_SWA_RING : BEST_FATTN_KERNEL_NONE;
    }
    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel_impl(device, dst);
    if (!ggml_cuda_fattn_rel_pos(dst)) {
        return kernel;
    }
    const ggml_tensor * hot_kv = ggml_flash_attn_ext_get_hot_kv(dst);
    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    if (!dst->src[3] || max_bias != 0.0f || (dst->src[5] && !hot_kv) ||
            (ggml_flash_attn_ext_get_n_kv_max(dst) > 0 && dst->src[3]->type != GGML_TYPE_I16)) {
        return BEST_FATTN_KERNEL_NONE;
    }
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const int n_live = ggml_flash_attn_ext_get_n_kv_max(dst);
    const bool sparse_rows = n_live > 0 && int64_t(n_live)*8 <= k->ne[1];
    // The model picks the steps that are low-mean (LLAMA_INKLING2_DECODE_POOL_READS): 1 to 32 rows of F16, Q8_0 or F8_E4M3
    // K/V (F8_E4M3 reads by element, or on the tile kernel under GGML_CUDA_FATTN_REL_DECODE_ONE_BYTE), any of which may
    // read the whole pool, and which read fewer cells together than the dense kernels would.
    const bool sparse_mean = ggml_flash_attn_ext_has_low_mean_mask(dst) && q->ne[2] == 6*k->ne[2];
    float softcap;
    memcpy(&softcap, dst->op_params + 2, sizeof(softcap));
    const auto * mask = dst->src[3];
    static const int64_t short_rows_max = ggml_env_int("GGML_CUDA_FATTN_REL_SHORT_ROWS");
    const bool short_rows = q->ne[1] <= short_rows_max && (k->ne[1] <= FATTN_KQ_STRIDE || (n_live > 0 && n_live <= 32));
    // The reference mode accumulates in double to diagnose placement-sensitive prefills.
    static const bool ordered_ref = ggml_env_switch("GGML_CUDA_FATTN_REL_ORDERED_REF");
    const bool short_kv_ok = k->type == v->type &&
            (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_F8_E4M3);
    if (kernel != BEST_FATTN_KERNEL_NONE && ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_BLACKWELL &&
            ggml_prec_get_acc(dst) == GGML_PREC_F32 && dst->src[9] && q->ne[3] == 1 && (short_rows || ordered_ref) &&
            k->ne[1] <= INT_MAX - 1024 && q->ne[1] <= 65535 &&
            k->ne[1]%32 == 0 && (q->ne[0] == 64 || q->ne[0] == 128) &&
            q->ne[0] == k->ne[0] && k->ne[0] == v->ne[0] && q->type == GGML_TYPE_F32 &&
            short_kv_ok && q->nb[0] == sizeof(float) && k->nb[0] == ggml_type_size(k->type) &&
            v->nb[0] == k->nb[0] && mask->ne[1] >= q->ne[1] && mask->ne[2] == 1 &&
            mask->ne[0]*(mask->type == GGML_TYPE_I16 ? 16 : 1) >= k->ne[1] &&
            (mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_I16) && softcap == 0.0f) {
        return BEST_FATTN_KERNEL_REL_SHORT;
    }
    if (kernel != BEST_FATTN_KERNEL_NONE && ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_BLACKWELL &&
            (sparse_rows || sparse_mean || fattn_rel_runs_hinted(dst)) && dst->src[9] && dst->src[3]->type == GGML_TYPE_I16 &&
            dst->src[3]->ne[0]*16 == k->ne[1] && dst->src[3]->ne[1] == q->ne[1] && dst->src[3]->ne[2] == 1 &&
            (k->ne[1] >= 8192 || (fattn_rel_runs_hinted(dst) && k->ne[1] >= 256)) && k->ne[1] <= INT32_MAX && k->ne[1]%32 == 0 &&
            q->ne[3] == 1 && q->ne[1] <= 32*fattn_rel_decode_group(dst) && q->ne[0] == 128 && k->ne[0] == 128 && v->ne[0] == 128 &&
            q->type == GGML_TYPE_F32 && q->nb[0] == sizeof(float) && k->nb[0] == ggml_type_size(k->type) && v->nb[0] == k->nb[0] &&
            k->type == v->type && (k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_F8_E4M3 ||
                fattn_rel_mma_type(k->type) || fattn_rel_elem_q4(k->type)) && softcap == 0.0f) {
        return BEST_FATTN_KERNEL_REL_DECODE;
    }
    // Inkling 2 Mini's decode rows on a q4_0 or q8_0 cache: only their cells' reads and streams balanced to fill the
    // card (fattn-rel-rows.cuh). The bounded and low-mean classes above keep their steps.
    if (kernel != BEST_FATTN_KERNEL_NONE && fattn_rel_rows_takes(device, dst)) {
        return BEST_FATTN_KERNEL_REL_ROWS;
    }
    const size_t rel_prefill_align = k->type == GGML_TYPE_F16 ? 32 : fattn_rel_elem_align(k->type);
    if (kernel == BEST_FATTN_KERNEL_MMA_F16 && ggml_cuda_fattn_may_use_rel_prefill(device, dst) &&
            q->ne[3] == 1 && q->ne[2] <= REL_PREFILL_MAX_HEADS && mask->ne[2] == 1 &&
            q->nb[0] == sizeof(float) && k->nb[0] == ggml_type_size(k->type) && v->nb[0] == k->nb[0] &&
            (k->view_offs | v->view_offs | k->nb[1] | v->nb[1] | k->nb[2] | v->nb[2]) % rel_prefill_align == 0) {
        return BEST_FATTN_KERNEL_REL_PREFILL;
    }
    if (hot_kv && k->type != v->type) {
        return BEST_FATTN_KERNEL_NONE;
    }
    if (hot_kv && kernel == BEST_FATTN_KERNEL_VEC && (k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16)) {
        const int cc = ggml_cuda_info().devices[device].cc;
        if (ggml_cuda_fattn_mma_deq_dense(cc, dst)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (cc == GGML_CUDA_CC_BLACKWELL && dst->src[9] && mask->type == GGML_TYPE_I16 &&
                mask->ne[0]*16 == k->ne[1] && mask->ne[1] == q->ne[1] && mask->ne[2] == 1 &&
                k->ne[1] >= 256 && k->ne[1] <= INT32_MAX && k->ne[1] % 32 == 0 &&
                q->ne[3] == 1 && q->ne[0] == 128 && k->ne[0] == 128 && v->ne[0] == 128 &&
                q->type == GGML_TYPE_F32 && q->nb[0] == sizeof(float) && k->nb[0] == ggml_type_size(k->type) &&
                v->nb[0] == k->nb[0] && k->type == v->type &&
                (k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_F8_E4M3) && softcap == 0.0f) {
            return BEST_FATTN_KERNEL_REL_DECODE;
        }
        return turing_mma_available(cc) ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }
    return kernel == BEST_FATTN_KERNEL_VEC || kernel == BEST_FATTN_KERNEL_MMA_F16 ? kernel : BEST_FATTN_KERNEL_NONE;
}

static size_t ggml_cuda_flash_attn_ext_device_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT || dst->op == GGML_OP_FLASH_ATTN_EXT_SPARSE);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_REL_PREFILL:
            return fattn_rel_prefill_alloc_size(dst);
        case BEST_FATTN_KERNEL_REL_SHORT:
        case BEST_FATTN_KERNEL_SWA_RING:
            return ggml_nbytes(dst);
        case BEST_FATTN_KERNEL_REL_ROWS:
            return fattn_rel_rows_alloc_size(device, dst);
        case BEST_FATTN_KERNEL_REL_DECODE:
            // K and V have no address yet, and the launch takes the one-cell kernel when they are not aligned.
            return std::max({fattn_rel_decode_alloc_size(dst), fattn_rel_mma_alloc_size(device, dst), fattn_rel_runs_alloc_size(device, dst)});
        case BEST_FATTN_KERNEL_TILE:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            need_f16_K = !ggml_cuda_fattn_mma_raw(ggml_cuda_info().devices[device].cc, dst) && !ggml_cuda_fattn_mma_sparse_deq(device, dst) &&
                !ggml_cuda_fattn_mma_deq_dense(ggml_cuda_info().devices[device].cc, dst);
            need_f16_V = need_f16_K;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

// The first launch of each kernel on each K type, at debug level: the inkling-kvg tests read which kernel a cache type takes.
// The relative decode names the kernel it hands the step to: REL_RUNS, REL_MMA or REL_DECODE (one cell a warp).
enum ggml_cuda_fattn_note {
    FATTN_NOTE_TILE, FATTN_NOTE_VEC, FATTN_NOTE_MMA_F16, FATTN_NOTE_REL_SHORT, FATTN_NOTE_REL_PREFILL, FATTN_NOTE_REL_ROWS,
    FATTN_NOTE_REL_RUNS, FATTN_NOTE_REL_MMA, FATTN_NOTE_REL_DECODE, FATTN_NOTE_SWA_RING,
};

static void ggml_cuda_fattn_note_kernel(const ggml_cuda_fattn_note note, const ggml_tensor * dst) {
    static const char * names[] = {
        "TILE", "VEC", "MMA_F16", "REL_SHORT", "REL_PREFILL", "REL_ROWS", "REL_RUNS", "REL_MMA", "REL_DECODE", "SWA_RING"};
    static std::atomic<uint16_t> seen[2][GGML_TYPE_COUNT];
    const ggml_type type = dst->src[1]->type;
    const bool projected = dst->src[10] != nullptr;
    const uint16_t mask = uint16_t(1u << note);
    if ((int) type < 0 || (int) type >= GGML_TYPE_COUNT || (seen[projected][type].load(std::memory_order_relaxed) & mask) ||
            (seen[projected][type].fetch_or(mask, std::memory_order_relaxed) & mask)) {
        return;
    }
    GGML_LOG_DEBUG("ggml_cuda_fattn: kernel %s on K %s%s\n", names[note], ggml_type_name(type), projected ? " inline bias" : "");
}

static bool fattn_rel_runs_placed(int device, const ggml_tensor * dst) {
    return fattn_rel_runs_takes(device, dst) && fattn_rel_runs_aligned(dst);
}

bool ggml_cuda_fattn_ignores_mask(int device, const ggml_tensor * dst) {
    return ggml_flash_attn_ext_get_kv_runs(dst) && !ggml_cuda_buffer_is_host_mapped(dst->src[1]) &&
            ggml_cuda_get_best_fattn_kernel(device, dst) == BEST_FATTN_KERNEL_REL_DECODE && fattn_rel_runs_placed(device, dst);
}

static void ggml_cuda_flash_attn_ext_device(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    switch (ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst)) {
        case BEST_FATTN_KERNEL_SWA_RING:
            ggml_cuda_fattn_note_kernel(FATTN_NOTE_SWA_RING, dst);
            ggml_cuda_fattn_rel_runs(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_REL_PREFILL:
            ggml_cuda_fattn_note_kernel(FATTN_NOTE_REL_PREFILL, dst);
            ggml_cuda_flash_attn_ext_rel_prefill(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_REL_SHORT:
            ggml_cuda_fattn_note_kernel(FATTN_NOTE_REL_SHORT, dst);
            ggml_cuda_fattn_rel_short(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_REL_ROWS:
            ggml_cuda_fattn_note_kernel(FATTN_NOTE_REL_ROWS, dst);
            ggml_cuda_fattn_rel_rows(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_REL_DECODE:
            // the runs of cells the model gives, read by address (ggml_flash_attn_ext_set_kv_runs)
            if (fattn_rel_runs_placed(ctx.device, dst)) {
                ggml_cuda_fattn_note_kernel(FATTN_NOTE_REL_RUNS, dst);
                ggml_cuda_fattn_rel_runs(ctx, dst);
                break;
            }
            if (fattn_rel_mma_shapes(ctx.device, dst) && fattn_rel_mma_aligned(dst)) {
                ggml_cuda_fattn_note_kernel(FATTN_NOTE_REL_MMA, dst);
                ggml_cuda_fattn_rel_mma(ctx, dst);
            } else {
                ggml_cuda_fattn_note_kernel(FATTN_NOTE_REL_DECODE, dst);
                ggml_cuda_fattn_rel_decode(ctx, dst);
            }
            break;
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_fattn_note_kernel(FATTN_NOTE_TILE, dst);
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_fattn_note_kernel(FATTN_NOTE_VEC, dst);
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_fattn_note_kernel(FATTN_NOTE_MMA_F16, dst);
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

struct ggml_cuda_fattn_host_stage {
    ggml_tensor k, v, ids, node;
    size_t rows, selected, kv_offset, ids_offset, bytes;

    ggml_cuda_fattn_host_stage(int device, const ggml_tensor * dst) : k(*dst->src[1]), v(*dst->src[2]), ids{}, node(*dst) {
        GGML_ASSERT(k.type == GGML_TYPE_Q8_0 && k.ne[0] == 512 && v.ne[0] == 512 && k.ne[2] == 1);
        GGML_ASSERT(ggml_cuda_fattn_V_same_as_K(dst) && k.ne[3] == dst->src[0]->ne[3]);
        selected = dst->op == GGML_OP_FLASH_ATTN_EXT_SPARSE ? dst->src[5]->ne[0]*dst->src[0]->ne[1] : 0;
        rows = selected ? GGML_PAD(selected, FATTN_KQ_STRIDE) : k.ne[1];
        GGML_ASSERT(rows <= INT32_MAX);
        k.ne[1] = rows;
        k.nb[1] = ggml_row_size(k.type, k.ne[0]);
        k.nb[2] = k.nb[3] = k.nb[1]*rows;
        k.view_src = nullptr;
        k.view_offs = 0;
        k.buffer = dst->buffer;
        v = k;
        v.view_src = &k;
        node.src[1] = &k;
        node.src[2] = &v;
        if (selected) {
            ids = *dst->src[5];
            GGML_ASSERT(ids.type == GGML_TYPE_I32 && ggml_is_contiguous(&ids) && ids.ne[2] == 1 && ids.ne[3] == k.ne[3]);
            ids.view_src = nullptr;
            ids.view_offs = 0;
            ids.buffer = dst->buffer;
            node.src[5] = &ids;
        }
        kv_offset = GGML_PAD(ggml_cuda_flash_attn_ext_device_alloc_size(device, &node), 128);
        ids_offset = GGML_PAD(kv_offset + ggml_nbytes(&k), 128);
        bytes = ids_offset + (selected ? ggml_nbytes(&ids) : 0);
        k.data = v.data = (void *) ((uintptr_t) dst->data + kv_offset);
        ids.data = (void *) ((uintptr_t) dst->data + ids_offset);
    }
};

// Copy selected canonical Q8 rows once; attention reads GPU memory and keeps the original selection order.
static __global__ void fattn_stage_host_rows(const char * src, char * dst, const int32_t * indices, int32_t * remapped,
        int64_t src_rows, int64_t rows, int64_t selected, size_t row_bytes, size_t src_nb1, size_t src_nb3, size_t dst_nb3) {
    const int64_t row = int64_t(blockIdx.x)*blockDim.y + threadIdx.y;
    const int64_t seq = blockIdx.y;
    if (row >= rows) { return; }
    const int64_t cell = selected ? (row < selected ? indices[seq*selected + row] : -1) : row;
    const bool valid = cell >= 0 && cell < src_rows;
    if (selected && row < selected && threadIdx.x == 0) { remapped[seq*selected + row] = valid ? int32_t(row) : -1; }
    for (size_t i = threadIdx.x; i < row_bytes/sizeof(uint32_t); i += blockDim.x) {
        ((uint32_t *) (dst + seq*dst_nb3 + row*row_bytes))[i] = valid ?
            ((const uint32_t *) (src + seq*src_nb3 + cell*src_nb1))[i] : 0;
    }
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    if (ggml_cuda_buffer_is_host_mapped(dst->src[1])) {
        return ggml_cuda_fattn_host_stage(device, dst).bytes;
    }
    const size_t size = ggml_cuda_flash_attn_ext_device_alloc_size(device, dst);
    // The meta allocator sizes the full tensor. A head or sequence shard can select relative prefill at launch.
    if (ggml_cuda_fattn_may_use_rel_prefill(device, dst)) {
        return std::max(size, fattn_rel_prefill_alloc_size(dst));
    }
    return size;
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ggml_cuda_buffer_is_host_mapped(dst->src[1])) {
        ggml_cuda_flash_attn_ext_device(ctx, dst);
        return;
    }
    ggml_cuda_set_device(ctx.device);
    ggml_cuda_fattn_host_stage stage(ctx.device, dst);
    const ggml_tensor * src = dst->src[1];
    const dim3 threads(32, 4);
    const dim3 blocks((stage.rows + threads.y - 1)/threads.y, src->ne[3]);
    fattn_stage_host_rows<<<blocks, threads, 0, ctx.stream()>>>((const char *) src->data, (char *) stage.k.data,
        stage.selected ? (const int32_t *) dst->src[5]->data : nullptr, (int32_t *) stage.ids.data,
        src->ne[1], stage.rows, stage.selected, stage.k.nb[1], src->nb[1], src->nb[3], stage.k.nb[3]);
    ggml_cuda_flash_attn_ext_device(ctx, &stage.node);
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}

bool ggml_cuda_fattn_swa_ring_supported(int device, ggml_type type) {
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int cc = ggml_cuda_info().devices[device].cc;
    return cc == GGML_CUDA_CC_BLACKWELL && blackwell_mma_available(cc) &&
            (type == GGML_TYPE_F16 || type == GGML_TYPE_Q4_0 || fattn_rel_elem_one_byte(type));
#else
    GGML_UNUSED_VARS(device, type);
    return false;
#endif
}
