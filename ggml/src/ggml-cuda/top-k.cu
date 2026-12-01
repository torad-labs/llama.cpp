#include "argsort.cuh"
#include "top-k.cuh"
#include "ggml-topk-reject.h"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}


// Two-stage top-k for wide rows: a global top-k element has at most k-1 larger
// elements, so at most k-1 inside its own tile and tiling cannot drop a winner.
#define TOPK_CAND  1024   // argsort_f32_i32_cuda_bitonic's row limit

// measured on H200 and A10G
#define TOPK_BLOCK     256
#define TOPK_TILE_WIDE 8192
#define TOPK_TILE      4096

template <int TILE, int BLOCK>
static __global__ void topk_tile(const float * src, float * cand_val, int * cand_idx,
                                 const int ncols, const int ntiles, const int k) {
    __shared__ uint64_t smem[BLOCK];

    const int     row     = blockIdx.x / ntiles;
    const int     tile    = blockIdx.x % ntiles;
    const float * row_ptr = src + (size_t) row * ncols;

    uint64_t keys[TILE / BLOCK];
#pragma unroll
    for (int i = 0; i < TILE / BLOCK; ++i) {
        const int col = tile * TILE + threadIdx.x + i * BLOCK;
        uint32_t  b   = col < ncols ? __float_as_uint(row_ptr[col]) : 0;
        b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
        keys[i] = col < ncols ? (((uint64_t) b << 32) | (uint32_t) (ncols - 1 - col)) : 0;
    }

    const size_t out = ((size_t) row * ntiles + tile) * k;
    for (int j = 0; j < k; ++j) {
        uint64_t local = 0;
#pragma unroll
        for (int i = 0; i < TILE / BLOCK; ++i) {
            local = max(local, keys[i]);
        }
        smem[threadIdx.x] = local;
        __syncthreads();
        for (int s = BLOCK / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                smem[threadIdx.x] = max(smem[threadIdx.x], smem[threadIdx.x + s]);
            }
            __syncthreads();
        }
        const uint64_t best = smem[0];
        if (threadIdx.x == 0) {
            const int col = ncols - 1 - (int) (best & 0xFFFFFFFFu);
            cand_val[out + j] = best ? row_ptr[col] : -INFINITY;
            cand_idx[out + j] = best ? col : 0;
        }
#pragma unroll
        for (int i = 0; i < TILE / BLOCK; ++i) {
            if (keys[i] == best) {
                keys[i] = 0;
            }
        }
        __syncthreads();
    }
}

// The argsort ranks candidates; turn its positions back into columns.
static __global__ void topk_unmap(const int * cand_idx, const int * order, int * dst,
                                  const int ncand, const int k) {
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        dst[(size_t) blockIdx.x * k + i] = cand_idx[(size_t) blockIdx.x * ncand + order[(size_t) blockIdx.x * ncand + i]];
    }
}

static __device__ __forceinline__ bool topk_k1_better(float val, int col, float best_val, int best_col) {
    if (best_col < 0) {
        return true;
    }
    const bool v_nan = isnan(val);
    const bool b_nan = isnan(best_val);
    if (v_nan != b_nan) {
        return !v_nan;
    }
    if (v_nan) {
        return col < best_col;
    }
    return val > best_val || (val == best_val && col < best_col);
}

static __global__ void topk_k1_stage1(const float * __restrict__ src, float * __restrict__ part_val,
                                      int * __restrict__ part_idx, int * __restrict__ dst,
                                      const int64_t ncols, const int ntiles, const int stride) {
    constexpr int BLOCK = 256;
    constexpr int NWARPS = BLOCK / WARP_SIZE;
    __shared__ float s_val[NWARPS];
    __shared__ int   s_idx[NWARPS];

    const int row  = blockIdx.x / ntiles;
    const int tidx = blockIdx.x % ntiles;
    const int64_t col_beg = (int64_t) tidx * stride;
    const int64_t col_end = col_beg + stride < ncols ? col_beg + stride : ncols;
    const float * row_ptr = src + (size_t) row * ncols;

    float best_val = -INFINITY;
    int   best_col = -1;
    for (int64_t col = col_beg + threadIdx.x; col < col_end; col += BLOCK) {
        const float v = row_ptr[col];
        if (topk_k1_better(v, (int) col, best_val, best_col)) {
            best_val = v;
            best_col = (int) col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float v = ggml_cuda_shfl_xor(best_val, offset, WARP_SIZE);
        const int   c = ggml_cuda_shfl_xor(best_col, offset, WARP_SIZE);
        if (c >= 0 && topk_k1_better(v, c, best_val, best_col)) {
            best_val = v;
            best_col = c;
        }
    }

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    if (lane == 0) {
        s_val[warp] = best_val;
        s_idx[warp] = best_col;
    }
    __syncthreads();

    if (warp == 0) {
        best_val = lane < NWARPS ? s_val[lane] : -INFINITY;
        best_col = lane < NWARPS ? s_idx[lane] : -1;
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float v = ggml_cuda_shfl_xor(best_val, offset, WARP_SIZE);
            const int   c = ggml_cuda_shfl_xor(best_col, offset, WARP_SIZE);
            if (c >= 0 && topk_k1_better(v, c, best_val, best_col)) {
                best_val = v;
                best_col = c;
            }
        }
        if (lane == 0) {
            if (ntiles == 1) {
                dst[row] = best_col >= 0 ? best_col : 0;
            } else {
                part_val[(size_t) row * ntiles + tidx] = best_val;
                part_idx[(size_t) row * ntiles + tidx] = best_col;
            }
        }
    }
}

static __global__ void topk_k1_stage2(const float * __restrict__ part_val, const int * __restrict__ part_idx,
                                      int * __restrict__ dst, const int ntiles) {
    constexpr int BLOCK = 128;
    constexpr int NWARPS = BLOCK / WARP_SIZE;
    __shared__ float s_val[NWARPS];
    __shared__ int   s_idx[NWARPS];

    const int row = blockIdx.x;
    const float * vals = part_val + (size_t) row * ntiles;
    const int   * idxs = part_idx + (size_t) row * ntiles;

    float best_val = -INFINITY;
    int   best_col = -1;
    for (int i = threadIdx.x; i < ntiles; i += BLOCK) {
        const int c = idxs[i];
        if (c >= 0 && topk_k1_better(vals[i], c, best_val, best_col)) {
            best_val = vals[i];
            best_col = c;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float v = ggml_cuda_shfl_xor(best_val, offset, WARP_SIZE);
        const int   c = ggml_cuda_shfl_xor(best_col, offset, WARP_SIZE);
        if (c >= 0 && topk_k1_better(v, c, best_val, best_col)) {
            best_val = v;
            best_col = c;
        }
    }

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    if (lane == 0) {
        s_val[warp] = best_val;
        s_idx[warp] = best_col;
    }
    __syncthreads();

    if (warp == 0) {
        best_val = lane < NWARPS ? s_val[lane] : -INFINITY;
        best_col = lane < NWARPS ? s_idx[lane] : -1;
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float v = ggml_cuda_shfl_xor(best_val, offset, WARP_SIZE);
            const int   c = ggml_cuda_shfl_xor(best_col, offset, WARP_SIZE);
            if (c >= 0 && topk_k1_better(v, c, best_val, best_col)) {
                best_val = v;
                best_col = c;
            }
        }
        if (lane == 0) {
            dst[row] = best_col >= 0 ? best_col : 0;
        }
    }
}

static bool ggml_cuda_top_k_1(ggml_cuda_pool & pool, const float * src, int * dst,
                              const int64_t ncols, const int64_t nrows, cudaStream_t stream) {
    if (ncols <= 0 || nrows <= 0 || ncols > INT32_MAX || nrows > INT32_MAX) {
        return false;
    }
    const int tile   = ncols >= 65536 ? 4096 : 2048;
    const int ntiles = (nrows >= 128 || ncols <= tile) ? 1 : std::min<int>(128, (int) ((ncols + tile - 1) / tile));
    const int stride = (int) ((ncols + ntiles - 1) / ntiles);
    if (ntiles == 1) {
        topk_k1_stage1<<<(unsigned int) nrows, 256, 0, stream>>>(src, nullptr, nullptr, dst, ncols, 1, stride);
        return true;
    }
    ggml_cuda_pool_alloc<float> part_val(pool, (size_t) nrows * ntiles);
    ggml_cuda_pool_alloc<int>   part_idx(pool, (size_t) nrows * ntiles);
    topk_k1_stage1<<<(unsigned int) (nrows * ntiles), 256, 0, stream>>>(
            src, part_val.get(), part_idx.get(), dst, ncols, ntiles, stride);
    topk_k1_stage2<<<(unsigned int) nrows, 128, 0, stream>>>(part_val.get(), part_idx.get(), dst, ntiles);
    return true;
}

static bool ggml_cuda_top_k_tiled(ggml_cuda_pool & pool, const float * src, int * dst,
                                  const int ncols, const int nrows, const int k,
                                  cudaStream_t stream) {
    // Narrow rows are already handled whole by the bitonic sort below.
    const int tile   = ncols >= 65536 ? TOPK_TILE_WIDE : TOPK_TILE;
    const int ntiles = (ncols + tile - 1) / tile;
    const int ncand  = ntiles * k;
    if (ncols <= TOPK_CAND || ncand > TOPK_CAND) {
        return false;
    }

    ggml_cuda_pool_alloc<float> cand_val(pool, (size_t) nrows * ncand);
    ggml_cuda_pool_alloc<int>   cand_idx(pool, (size_t) nrows * ncand);
    ggml_cuda_pool_alloc<int>   order   (pool, (size_t) nrows * ncand);

    if (tile == TOPK_TILE_WIDE) {
        topk_tile<TOPK_TILE_WIDE, TOPK_BLOCK><<<nrows * ntiles, TOPK_BLOCK, 0, stream>>>(
                src, cand_val.get(), cand_idx.get(), ncols, ntiles, k);
    } else {
        topk_tile<TOPK_TILE, TOPK_BLOCK><<<nrows * ntiles, TOPK_BLOCK, 0, stream>>>(
                src, cand_val.get(), cand_idx.get(), ncols, ntiles, k);
    }
    argsort_f32_i32_cuda_bitonic(cand_val.get(), order.get(), ncand, nrows,
            GGML_SORT_ORDER_DESC, stream);
    topk_unmap<<<nrows, TOPK_BLOCK, 0, stream>>>(cand_idx.get(), order.get(), dst, ncand, k);
    return true;
}

// Radix select for a large k: one block a row finds the k-th largest key in four passes of 8 bits (a histogram of
// the next digit among the keys that share the digits found so far), then one pass writes, in column order, every
// column above that key and the lowest columns equal to it. Its time does not grow with k, where the tiled path runs
// k block reductions one after another (a DSA indexer's 512 pools of thousands, one launch a layer).
#define TOPK_RADIX_BLOCK 1024
#define TOPK_RADIX_MIN_K 64
#define TOPK_RADIX_TILE  8192 // RTX 5080, k 512: 3 rows of 109,020 in 21.7 us (4,096: 26.3; 16,384: 27.3)

static __device__ __forceinline__ uint32_t topk_radix_key(const float x) {
    const uint32_t b = __float_as_uint(x);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

static __device__ __forceinline__ uint32_t topk_radix_warp_incl_scan(uint32_t v, const int lane) {
#pragma unroll
    for (int o = 1; o < WARP_SIZE; o <<= 1) {
        const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, v, o);
        if (lane >= o) {
            v += t;
        }
    }
    return v;
}

struct topk_reject_rows {
    const int32_t * data;
    int width;

    __device__ const int32_t * row(int r) const { return data + int64_t(r)*width; }
    __device__ bool active(int r) const { return data && row(r)[0] >= 0; }
};

// One block a segment of seg_len columns, nseg segments a row: a whole row (nseg 1), or a tile of a wide row whose k
// best, keys and columns, a second launch selects among (CAND: src_key/src_col are that first launch's out_key/out_col).
// A tile narrower than k pads its candidates with key 0, below every float's key, so they are never taken.
// ITEMS > 0: the segment's keys stay in registers (seg_len <= ITEMS*BLOCK); 0: every pass reads the segment again.
static __device__ __forceinline__ float topk_apply_softcap(const float z, const float inv_cap, const float cap) {
    return cap != 0.0f ? cap * tanhf(z * inv_cap) : z;
}

template <int ITEMS, bool CAND, bool CANONICAL = false>
static __global__ void __launch_bounds__(TOPK_RADIX_BLOCK) topk_radix(
        const float * src, const uint32_t * src_key, const int * src_col, int * out_col, uint32_t * out_key,
        const int64_t row_stride, const int seg_len, const int nseg, const int ncols, const int k, const bool first_nan,
        const float inv_cap, const float cap, topk_reject_rows reject) {
    constexpr int BLOCK  = TOPK_RADIX_BLOCK;
    constexpr int NWARPS = BLOCK / WARP_SIZE;
    static_assert(NWARPS <= WARP_SIZE, "one warp scans the warps' sums");

    __shared__ uint32_t hist[256];
    __shared__ uint32_t warp_sums[NWARPS];
    __shared__ uint32_t s_digit;
    __shared__ uint32_t s_krem;

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const int     row  = blockIdx.x / nseg;
    if (reject.active(row)) { return; }
    const int     col0 = (blockIdx.x % nseg) * seg_len;
    const int     n    = min(seg_len, ncols - col0);
    const int     kn   = min(k, n);
    const int64_t base = row*row_stride + col0;
    int      * out   = out_col + (size_t) blockIdx.x * k;
    uint32_t * out_k = out_key ? out_key + (size_t) blockIdx.x * k : nullptr;

    auto load_key = [&](const int col) -> uint32_t {
        if (col >= n) {
            return 0;
        }
        if constexpr (CAND) {
            return src_key[base + col];
        } else {
            const float value = topk_apply_softcap(src[base + col], inv_cap, cap);
            if constexpr (CANONICAL) {
                // Keep numeric ties equal without changing the bits packed in the result.
                if (isnan(value)) { return first_nan && col0 + col == 0 ? UINT32_MAX : 1u; }
                return topk_radix_key(value == 0.0f ? 0.0f : value);
            }
            return topk_radix_key(value);
        }
    };

    const int n_iter = ITEMS > 0 ? ITEMS : (n + BLOCK - 1) / BLOCK;

    uint32_t keys[ITEMS > 0 ? ITEMS : 1];
    if constexpr (ITEMS > 0) {
#pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            keys[i] = load_key(i*BLOCK + tid);
        }
    }

    uint32_t prefix = 0;
    uint32_t mask   = 0;
    uint32_t krem   = kn; // how many of the keys matching prefix/mask are still to be taken

#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += BLOCK) {
            hist[b] = 0;
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < n_iter; ++i) {
            const int col = i*BLOCK + tid;
            uint32_t key;
            if constexpr (ITEMS > 0) {
                key = keys[i];
            } else {
                key = load_key(col);
            }
            const bool     in    = col < n && (key & mask) == prefix;
            const uint32_t digit = (key >> shift) & 0xFFu;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            // keys close in value share their high digits: one atomic a digit a warp, not one a key
            const uint32_t active = __ballot_sync(0xFFFFFFFFu, in);
            if (in) {
                const uint32_t peers = __match_any_sync(active, digit);
                if (lane == __ffs(peers) - 1) {
                    atomicAdd(&hist[digit], (uint32_t) __popc(peers));
                }
            }
#else
            if (in) {
                atomicAdd(&hist[digit], 1u);
            }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
        }
        __syncthreads();

        // the digit d with (keys above d) < krem <= (keys at or above d), scanning the bins from the top
        const int      b = 255 - tid;
        const uint32_t h = tid < 256 ? hist[b] : 0;
        const uint32_t incl = topk_radix_warp_incl_scan(h, lane);
        if (tid < 256 && lane == WARP_SIZE - 1) {
            warp_sums[warp] = incl;
        }
        __syncthreads();
        if (tid < 256) {
            uint32_t ge = incl;
            for (int w = 0; w < warp; ++w) {
                ge += warp_sums[w];
            }
            const uint32_t gt = ge - h;
            if (gt < krem && ge >= krem) {
                s_digit = b;
                s_krem  = krem - gt;
            }
        }
        __syncthreads();

        prefix |= s_digit << shift;
        mask   |= 0xFFu   << shift;
        krem    = s_krem;
    }

    // prefix is now the kn-th largest key; krem of the keys equal to it are taken, the lowest columns first
    const uint32_t n_gt = kn - krem;
    uint32_t base_gt = 0;
    uint32_t base_eq = 0;

    auto emit = [&](const uint32_t pos, const int col, const uint32_t key) {
        if constexpr (CAND) {
            out[pos] = src_col[base + col];
        } else {
            out[pos] = col0 + col;
        }
        if (out_k) {
            out_k[pos] = key;
        }
    };
    if (out_k) {
        for (int pos = kn + tid; pos < k; pos += BLOCK) {
            out[pos]   = -1;
            out_k[pos] = 0;
        }
    }

#pragma unroll
    for (int i = 0; i < n_iter; ++i) {
        const int col = i*BLOCK + tid;
        uint32_t key;
        if constexpr (ITEMS > 0) {
            key = keys[i];
        } else {
            key = load_key(col);
        }
        const bool gt = col < n && key >  prefix;
        const bool eq = col < n && key == prefix;

        // a block's counts fit in 16 bits: the column's rank among the chunk's gt keys low, among its eq keys high
        const uint32_t v    = (uint32_t) gt | ((uint32_t) eq << 16);
        const uint32_t incl = topk_radix_warp_incl_scan(v, lane);
        if (lane == WARP_SIZE - 1) {
            warp_sums[warp] = incl;
        }
        __syncthreads();
        if (warp == 0) {
            const uint32_t w = topk_radix_warp_incl_scan(lane < NWARPS ? warp_sums[lane] : 0, lane);
            if (lane < NWARPS) {
                warp_sums[lane] = w;
            }
        }
        __syncthreads();

        const uint32_t excl  = (warp > 0 ? warp_sums[warp - 1] : 0) + incl - v;
        const uint32_t total = warp_sums[NWARPS - 1];
        if (gt) {
            emit(base_gt + (excl & 0xFFFFu), col, key);
        }
        if (eq) {
            const uint32_t r = base_eq + (excl >> 16);
            if (r < krem) {
                emit(n_gt + r, col, key);
            }
        }
        base_gt += total & 0xFFFFu;
        base_eq += total >> 16;
        if (base_gt == n_gt && base_eq >= krem) {
            break; // uniform: every thread read the same total
        }
        __syncthreads(); // warp_sums is written again by the next chunk
    }
}

template <bool CAND, bool CANONICAL = false>
static void topk_radix_launch(const int nblocks, const float * src, const uint32_t * src_key, const int * src_col,
                              int * out_col, uint32_t * out_key, const int64_t row_stride, const int seg_len,
                              const int nseg, const int ncols, const int k, cudaStream_t stream, bool first_nan = false,
                              const float inv_cap = 0.0f, const float cap = 0.0f, topk_reject_rows reject = {}) {
    if (seg_len <= 4*TOPK_RADIX_BLOCK) {
        topk_radix<4, CAND, CANONICAL><<<nblocks, TOPK_RADIX_BLOCK, 0, stream>>>(src, src_key, src_col, out_col, out_key, row_stride, seg_len, nseg, ncols, k, first_nan, inv_cap, cap, reject);
    } else if (seg_len <= 8*TOPK_RADIX_BLOCK) {
        topk_radix<8, CAND, CANONICAL><<<nblocks, TOPK_RADIX_BLOCK, 0, stream>>>(src, src_key, src_col, out_col, out_key, row_stride, seg_len, nseg, ncols, k, first_nan, inv_cap, cap, reject);
    } else if (seg_len <= 16*TOPK_RADIX_BLOCK) {
        topk_radix<16, CAND, CANONICAL><<<nblocks, TOPK_RADIX_BLOCK, 0, stream>>>(src, src_key, src_col, out_col, out_key, row_stride, seg_len, nseg, ncols, k, first_nan, inv_cap, cap, reject);
    } else {
        topk_radix<0, CAND, CANONICAL><<<nblocks, TOPK_RADIX_BLOCK, 0, stream>>>(src, src_key, src_col, out_col, out_key, row_stride, seg_len, nseg, ncols, k, first_nan, inv_cap, cap, reject);
    }
}

static bool ggml_cuda_top_k_radix(ggml_cuda_pool & pool, const float * src, int * dst, const int ncols, const int nrows,
                                  const int k, const int cc, cudaStream_t stream) {
    // A wide row with a small k stays with the tiled path, whose blocks split the row. A narrow row (no tiling) at any k
    // is taken here: the other route is CUB's top-k one row after another, four launches a row (a 512-token ubatch of a
    // DSA indexer under 4,096 cells: 2,048 launches a layer). GGML_CUDA_TOPK_RADIX_LEGACY=1: never taken.
    static const bool legacy = ggml_env_switch("GGML_CUDA_TOPK_RADIX_LEGACY");
    if (legacy || (ncols > TOPK_CAND && k < TOPK_RADIX_MIN_K) || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    if (ncols <= 16*TOPK_RADIX_BLOCK) {
        topk_radix_launch<false>(nrows, src, nullptr, nullptr, dst, nullptr, ncols, ncols, 1, ncols, k, stream);
        return true;
    }
#ifdef CUB_TOP_K_AVAILABLE
    // one wide row: CUB's device-wide top-k spreads it over the card (RTX 5080, k 512: 12.7 us at 109,020 columns
    // against the two stages' 22.4; at 3 rows its launch a row costs 68.4 against 21.7)
    if (nrows == 1) {
        return false;
    }
#endif // CUB_TOP_K_AVAILABLE
    // A row too wide for one block's registers is cut into tiles whose blocks select their k in parallel: a key among
    // the row's k best has fewer than k better keys (by value, then lower column), so its tile keeps it too.
    const int tile = TOPK_RADIX_TILE;
    if (2*k > tile) {
        topk_radix_launch<false>(nrows, src, nullptr, nullptr, dst, nullptr, ncols, ncols, 1, ncols, k, stream);
        return true;
    }
    const int ntiles = (ncols + tile - 1) / tile;
    const int ncand  = ntiles * k;
    ggml_cuda_pool_alloc<uint32_t> cand_key(pool, (size_t) nrows * ncand);
    ggml_cuda_pool_alloc<int>      cand_col(pool, (size_t) nrows * ncand);
    topk_radix_launch<false>(nrows * ntiles, src, nullptr, nullptr, cand_col.get(), cand_key.get(), ncols, tile, ntiles, ncols, k, stream);
    topk_radix_launch<true>(nrows, nullptr, cand_key.get(), cand_col.get(), dst, nullptr, ncand, ncand, 1, ncand, k, stream);
    return true;
}

static __global__ void topk_pack_candidates(const float * src, const int * ids, uint64_t * dst,
        const int ncols, const int k, const int count, const int parts, const int offset, const int64_t total,
        const float inv_cap, const float cap, topk_reject_rows reject) {
    const int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= total) { return; }
    const int candidate = i % k;
    const int part = (i / k) % parts;
    const int64_t row = i / (int64_t(k)*parts);
    if (reject.active(row)) { return; }
    uint64_t record = UINT32_MAX;
    if (part == 0 && candidate < count) {
        const int id = ids[row*count + candidate];
        const float val = topk_apply_softcap(src[row*ncols + id], inv_cap, cap);
        record = (uint64_t(__float_as_uint(val)) << 32) | uint32_t(offset + id);
    }
    dst[i] = record;
}

static constexpr int TOPK_SKIP_TILE = 65536;

template <bool only_sampled, bool sparse = false>
static __global__ void topk_gumbel_max_kernel(
        const float * __restrict__ src, const int32_t * __restrict__ draw, uint64_t * __restrict__ dst,
        const int stride, const int ncols, const int k, const int parts, const int offset, const bool first_nan,
        const float inv_cap, const float cap, const int32_t * skips = nullptr, topk_reject_rows reject = {}) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const float    inv_temp = draw ? __int_as_float(draw[2*row + 0]) : 0.0f;
    const uint32_t seed     = draw ? (uint32_t) draw[2*row + 1] : 0u;
    if (reject.active(row) || (only_sampled && !(inv_temp > 0.0f))) {
        return;
    }

    uint64_t * out = dst + int64_t(row)*parts*k;
    if (ncols <= 0) {
        for (int64_t i = tid; i < int64_t(parts)*k; i += blockDim.x) {
            out[i] = sparse && i % k == 1 ? 0 : UINT32_MAX;
        }
        return;
    }

    const float * vals = src + int64_t(row)*stride;
    if (!sparse && first_nan && offset == 0 && !(inv_temp > 0.0f)) {
        const float v0 = topk_apply_softcap(vals[0], inv_cap, cap);
        if (isnan(v0)) {
            if (tid == 0) {
                out[0] = (uint64_t(__float_as_uint(v0)) << 32) | 0u;
            }
            for (int i = tid + 1; i < parts*k; i += blockDim.x) {
                out[i] = UINT32_MAX;
            }
            return;
        }
    }

    const bool sample = inv_temp > 0.0f;
    constexpr float inv2p32 = 2.3283064365386963e-10f;

    float    best_s  = -INFINITY;
    uint32_t best_id = UINT32_MAX;
    bool     best_valid = false;

    extern __shared__ uint32_t excluded[];
    bool saw_nan = false;
    float leading_nan = 0.0f;
    auto better = [&](float score, uint32_t id, bool nan) {
        if (!best_valid) { return true; }
        if constexpr (sparse) {
            // The CPU compares subnormals without flushing them. CUDA fast math otherwise merges them with zero.
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            uint32_t gt, eq;
            asm("set.gt.u32.f32 %0, %1, %2;" : "=r"(gt) : "f"(score), "f"(best_s));
            asm("set.eq.u32.f32 %0, %1, %2;" : "=r"(eq) : "f"(score), "f"(best_s));
            return gt || (eq && id < best_id);
#else
            return score > best_s || (score == best_s && id < best_id);
#endif
        }
        return (!nan && (isnan(best_s) || score > best_s || (!(score < best_s) && id < best_id))) ||
               (nan && isnan(best_s) && id < best_id);
    };
    auto consider = [&](const float raw_z, const int col) {
        const float z = topk_apply_softcap(raw_z, inv_cap, cap);
        const uint32_t gid = uint32_t(offset + col);
        float score;
        bool  is_nan = isnan(z);
        if constexpr (sparse) {
            saw_nan |= is_nan;
            const int bit = col % TOPK_SKIP_TILE;
            if (excluded[bit/32] & (1u << (bit % 32))) { return; }
            if (is_nan) {
                if (gid == 0) { leading_nan = z; }
                return;
            }
        }
        if (sample) {
            if (is_nan || z == -INFINITY) {
                score = -INFINITY;
                is_nan = false;
            } else {
                uint64_t h = (uint64_t(seed) << 32) | uint64_t(gid);
                h += 0x9e3779b97f4a7c15ull;
                h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
                h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
                h ^= h >> 31;
                const uint32_t u32 = uint32_t(h >> 32);
                const float e = (u32 < 0x80000000u)
                    ? -log1pf(-((float) u32 + 0.5f) * inv2p32)
                    : -logf(((float) (~u32) + 0.5f) * inv2p32);
                score = z * inv_temp - logf(e);
            }
        } else {
            score = z;
        }

        if (better(score, gid, is_nan)) {
            best_s     = score;
            best_id    = gid;
            best_valid = true;
        }
    };

    const uint64_t policy = ggml_cuda_l2_policy_evict_first();
    const int tile = sparse ? TOPK_SKIP_TILE : ncols;
    for (int64_t start = 0; start < ncols; start += tile) {
        const int n = min(tile, ncols - int(start));
        if constexpr (sparse) {
            for (int i = tid; i < (n + 31)/32; i += blockDim.x) { excluded[i] = 0; }
            __syncthreads();
            for (int64_t a = tid; a < k - 2; a += blockDim.x) {
                const int id = skips[int64_t(row)*(k - 2) + a];
                const int64_t bit = int64_t(id) - offset - start;
                if (bit >= 0 && bit < n) {
                    atomicOr(excluded + bit/32, 1u << (bit % 32));
                    const float z = topk_apply_softcap(vals[start + bit], inv_cap, cap);
                    out[2 + a] = (uint64_t(__float_as_uint(z)) << 32) | uint32_t(id);
                } else if (start == 0) {
                    out[2 + a] = UINT32_MAX;
                }
            }
            __syncthreads();
        }
        const int nvec = ((((uintptr_t) vals) & 15u) == 0) ? (n >> 2) : 0;
        const int4 * vals4 = reinterpret_cast<const int4 *>(vals + start);
        for (int v = tid; v < nvec; v += blockDim.x) {
            const int4 raw = ggml_cuda_ldg_128_evict_first(vals4 + v, policy);
            float z4[4];
            memcpy(z4, &raw, sizeof(z4));
            const int col0 = int(start) + (v << 2);
            for (int i = 0; i < 4; ++i) { consider(z4[i], col0 + i); }
        }
        for (int c = (nvec << 2) + tid; c < n; c += blockDim.x) {
            consider(vals[start + c], int(start) + c);
        }
        if constexpr (sparse) { __syncthreads(); }
    }
    if constexpr (sparse) {
        const bool any_nan = __syncthreads_or(saw_nan);
        if (tid == 0) { out[1] = any_nan; }
    }

    // warp reduce
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float    os = __shfl_xor_sync(0xffffffffu, best_s, mask);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_id, mask);
        const int      ov = __shfl_xor_sync(0xffffffffu, best_valid ? 1 : 0, mask);
        if (ov) {
            if (better(os, oi, isnan(os))) {
                best_s     = os;
                best_id    = oi;
                best_valid = true;
            }
        }
    }

    __shared__ float    s_score[8];
    __shared__ uint32_t s_id[8];
    __shared__ int      s_valid[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_score[warp] = best_s;
        s_id[warp]    = best_id;
        s_valid[warp] = best_valid ? 1 : 0;
    }
    __syncthreads();

    if (warp == 0) {
        best_valid = lane < 8 ? (s_valid[lane] != 0) : false;
        best_s     = lane < 8 ? s_score[lane] : -INFINITY;
        best_id    = lane < 8 ? s_id[lane]    : UINT32_MAX;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            const float    os = __shfl_xor_sync(0xffffffffu, best_s, mask);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_id, mask);
            const int      ov = __shfl_xor_sync(0xffffffffu, best_valid ? 1 : 0, mask);
            if (ov) {
                if (better(os, oi, isnan(os))) {
                    best_s     = os;
                    best_id    = oi;
                    best_valid = true;
                }
            }
        }
        if (lane == 0) {
            if (sparse && isnan(leading_nan)) { best_s = leading_nan; best_id = 0; best_valid = true; }
            out[0] = best_valid ? ((uint64_t(__float_as_uint(best_s)) << 32) | best_id) : UINT32_MAX;
        }
    }
    for (int64_t i = int64_t(tid) + (sparse ? k : 1); i < int64_t(parts)*k; i += blockDim.x) {
        out[i] = sparse && i % k == 1 ? 0 : UINT32_MAX;
    }
}

static constexpr int TOPK_REJECT_TILE = 256;

struct topk_reject_tile {
    float peak;
    double sum, outside;
};

static __device__ int topk_q_begin(const int32_t * q, int nq, int id) {
    int lo = 0;
    while (lo < nq) {
        const int mid = lo + (nq - lo)/2;
        if (q[2*mid] < id) { lo = mid + 1; } else { nq = mid; }
    }
    return lo;
}

static __device__ double topk_sum(double x, double * warps) {
    const int lane = threadIdx.x % WARP_SIZE;
    for (int d = WARP_SIZE/2; d; d >>= 1) { x += __shfl_xor_sync(0xffffffffu, x, d); }
    if (!lane) { warps[threadIdx.x/WARP_SIZE] = x; }
    __syncthreads();
    x = lane < TOPK_REJECT_TILE/WARP_SIZE ? warps[lane] : 0;
    for (int d = TOPK_REJECT_TILE/WARP_SIZE/2; d; d >>= 1) { x += __shfl_xor_sync(0xffffffffu, x, d); }
    return __shfl_sync(0xffffffffu, x, 0);
}

static __global__ void topk_plan_rows(const int32_t * stats, int sw, int parts, const int32_t * draws,
        topk_reject_rows reject, topk_reject_plan * plans, int nrows) {
    const int row = blockIdx.x*blockDim.x + threadIdx.x;
    if (row < nrows && reject.active(row)) {
        plans[row] = topk_plan(stats + int64_t(row)*sw*parts, sw, parts, reject.row(row), __int_as_float(draws[2*int64_t(row)]));
    }
}

// Keep the off-q sum separately. Subtracting near-unit q support from the row sum can erase the entire residual.
static __global__ void topk_reject_stats(const float * values, int stride, int ncols, const int32_t * draws,
        topk_reject_rows reject, topk_reject_tile * tiles, int ntiles, int offset, float inv_cap, float cap, const topk_reject_plan * plans, int part) {
    const int row = blockIdx.x / ntiles;
    if (!reject.active(row) || (plans && plans[row].part != part)) { return; }
    const int id = int(blockIdx.x % ntiles)*TOPK_REJECT_TILE + threadIdx.x;
    const int32_t * desc = reject.row(row);
    const int nq = min(max(0, desc[1]), (reject.width - 4)/2);
    const int32_t * q = desc + 4;
    const float z = id < ncols ? topk_apply_softcap(values[int64_t(row)*stride + id], inv_cap, cap) : -INFINITY;
    __shared__ float peaks[TOPK_REJECT_TILE/WARP_SIZE];
    __shared__ double sums[TOPK_REJECT_TILE/WARP_SIZE], off[TOPK_REJECT_TILE/WARP_SIZE];
    const int gid = id < ncols ? offset + id : INT_MAX;
    const int j = topk_q_begin(q, nq, gid);
    const bool in_q = j < nq && q[2*j] == gid;
    const float inv_temp = __int_as_float(draws[2*int64_t(row)]);
    if (plans) {
        const double qi = in_q ? __int_as_float(q[2*j + 1]) : 0;
        const double r = topk_residual(z, plans[row].peak, inv_temp, plans[row].sum, qi);
        const double mass = topk_sum(r, sums);
        if (!threadIdx.x) { tiles[blockIdx.x].outside = mass; }
        return;
    }
    const float peak = block_reduce<block_reduce_method::MAX, TOPK_REJECT_TILE>(isnan(z) ? -INFINITY : z, peaks);
    const double w = topk_weight(z, peak, inv_temp);
    const double sum = topk_sum(w, sums);
    const double outside = topk_sum(in_q ? 0 : w, off);
    if (!threadIdx.x) { tiles[blockIdx.x] = {peak, sum, outside}; }
}

static __global__ void topk_save_stats(const float * values, int stride, int ncols, const int32_t * draws,
        topk_reject_rows reject, const topk_reject_tile * tiles, int ntiles, int offset, int32_t * stats, int sw,
        int parts, float inv_cap, float cap) {
    const int row = blockIdx.x;
    if (!reject.active(row)) { return; }
    const int tid = threadIdx.x;
    tiles += int64_t(row)*ntiles;
    values += int64_t(row)*stride;
    stats += int64_t(row)*sw*parts;
    __shared__ float peaks[TOPK_REJECT_TILE/WARP_SIZE];
    __shared__ double sums[TOPK_REJECT_TILE/WARP_SIZE], off[TOPK_REJECT_TILE/WARP_SIZE];
    float peak = -INFINITY;
    for (int b = tid; b < ntiles; b += blockDim.x) { peak = fmaxf(peak, tiles[b].peak); }
    peak = block_reduce<block_reduce_method::MAX, TOPK_REJECT_TILE>(peak, peaks);
    const float inv_temp = __int_as_float(draws[2*int64_t(row)]);
    double sum = 0, outside = 0;
    __shared__ int best_tile, best_id;
    if (!tid) { best_tile = ntiles; best_id = ncols; }
    __syncthreads();
    int first = ntiles;
    for (int b = tid; b < ntiles; b += blockDim.x) {
        const double scale = topk_weight(tiles[b].peak, peak, inv_temp);
        sum += scale*tiles[b].sum;
        outside += scale*tiles[b].outside;
        if (tiles[b].peak == peak) { first = min(first, b); }
    }
    atomicMin(&best_tile, first);
    sum = topk_sum(sum, sums);
    outside = topk_sum(outside, off);
    const int id = best_tile*TOPK_REJECT_TILE + tid;
    if (id < ncols && topk_apply_softcap(values[id], inv_cap, cap) == peak) { atomicMin(&best_id, id); }
    __syncthreads();
    if (!tid) {
        stats[TK_BEGIN] = offset;
        stats[TK_END] = offset + ncols;
        stats[TK_PEAK] = __float_as_int(peak);
        stats[TK_BEST] = offset + (best_id < ncols ? best_id : 0);
        memcpy(stats + TK_SUM, &sum, sizeof(sum));
        memcpy(stats + TK_OUT, &outside, sizeof(outside));
    }
    const int32_t * desc = reject.row(row);
    const int nq = min(desc[1], sw - TK_Q);
    for (int j = tid; j < nq; j += blockDim.x) {
        const int gid = desc[4 + 2*j];
        if (gid >= offset && gid < offset + ncols) {
            stats[TK_Q + j] = __float_as_int(topk_apply_softcap(values[gid - offset], inv_cap, cap));
        }
    }
}

static __global__ void topk_merge_rows(const uint64_t * src, int parts, int k, uint64_t * dst,
        const int32_t * draws, topk_reject_rows reject, bool first_nan, int nrows) {
    const int r = blockIdx.x*blockDim.x + threadIdx.x;
    if (r < nrows) {
        topk_merge(src + int64_t(r)*parts*k, parts, k, reject.active(r) || __int_as_float(draws[2*int64_t(r)]) > 0,
            first_nan, dst + int64_t(r)*k);
    }
}

static __global__ void topk_reject_draw(const float * values, int stride, int ncols, const int32_t * draws,
        topk_reject_rows reject, topk_reject_tile * tiles, int ntiles, uint64_t * output, int64_t width,
        float inv_cap, float cap, int offset, const topk_reject_plan * plans, int part) {
    const int row = blockIdx.x;
    if (!reject.active(row)) { return; }
    const int tid = threadIdx.x;
    tiles += int64_t(row)*ntiles;
    values += int64_t(row)*stride;
    output += int64_t(row)*width;
    for (int64_t i = tid + 1; i < width; i += blockDim.x) { output[i] = UINT32_MAX; }

    const int32_t * desc = reject.row(row);
    const int draft = desc[0];
    const int nq = min(max(0, desc[1]), (reject.width - 4)/2);
    const int32_t * q = desc + 4;
    const float inv_temp = __int_as_float(draws[2*int64_t(row)]);
    auto logit = [&](int id) { return topk_apply_softcap(values[id], inv_cap, cap); };
    auto emit = [&](int id) {
        const float z = logit(id);
        output[0] = (uint64_t(__float_as_uint(isnan(z) ? -INFINITY : z)) << 32) | uint32_t(offset + id);
    };

    __shared__ float peaks[TOPK_REJECT_TILE/WARP_SIZE];
    __shared__ double sums[TOPK_REJECT_TILE/WARP_SIZE];
    float peak = -INFINITY;
    double sum = 0;
    if (plans) {
        const auto & plan = plans[row];
        if (plan.part != part) {
            if (!tid) {
                if (plan.token >= offset && plan.token < offset + ncols) { emit(plan.token - offset); }
                else { output[0] = UINT32_MAX; }
            }
            return;
        }
        peak = plan.peak;
        sum = plan.sum;
    } else {
        for (int b = tid; b < ntiles; b += blockDim.x) { peak = fmaxf(peak, tiles[b].peak); }
        peak = block_reduce<block_reduce_method::MAX, TOPK_REJECT_TILE>(peak, peaks);
        if (peak == -INFINITY) {
            if (!tid) { emit(0); }
            return;
        }
        for (int b = tid; b < ntiles; b += blockDim.x) { sum += tiles[b].sum*topk_weight(tiles[b].peak, peak, inv_temp); }
        sum = topk_sum(sum, sums);

        const int jx = topk_q_begin(q, nq, draft);
        if (draft < ncols && jx < nq && q[2*jx] == draft) {
            const double qx = __int_as_float(q[2*jx + 1]);
            const double px = topk_weight(logit(draft), peak, inv_temp)/sum;
            if (qx > 0 && (px >= qx || double(__int_as_float(desc[2]))*qx < px)) {
                if (!tid) { emit(draft); }
                return;
            }
        }

        for (int b = tid; b < ntiles; b += blockDim.x) {
            const int start = b*TOPK_REJECT_TILE;
            double r = tiles[b].outside*topk_weight(tiles[b].peak, peak, inv_temp);
            for (int j = topk_q_begin(q, nq, offset + start); j < nq; ++j) {
                const int id = q[2*j] - offset;
                if (id >= ncols || id - start >= TOPK_REJECT_TILE) { break; }
                r += topk_residual(logit(id), peak, inv_temp, sum, __int_as_float(q[2*j + 1]));
            }
            tiles[b].outside = r;
        }
        __syncthreads();
    }
    __shared__ int selected;
    __shared__ double within;
    if (!tid) {
        double total = 0;
        if (!plans) { for (int b = 0; b < ntiles; ++b) { total += tiles[b].outside; } }
        const float u = __int_as_float(desc[3]);
        double target = plans ? plans[row].target : (u >= 1 ? INFINITY : u*total);
        selected = -1;
        for (int b = 0; b < ntiles; ++b) {
            const double mass = tiles[b].outside;
            if (mass > 0) {
                selected = b;
                within = target;
                if (target < mass) { break; }
                target -= mass;
            }
        }
        // An empty residual cannot reject a valid proposal. Use the first peak for a missing proposal.
        if (selected < 0) {
            if (!plans) {
                for (int b = 0; b < ntiles; ++b) {
                    if (tiles[b].peak == peak) { selected = b; break; }
                }
            }
            within = -1;
        }
    }
    __syncthreads();
    if (selected < 0) {
        // A shard total may round up when every tile residual underflows. Choose its highest eligible logit.
        float best = -INFINITY;
        for (int64_t i = tid; i < ncols; i += blockDim.x) { best = fmaxf(best, logit(i)); }
        best = block_reduce<block_reduce_method::MAX, TOPK_REJECT_TILE>(best, peaks);
        __shared__ int best_id;
        if (!tid) { best_id = ncols; }
        __syncthreads();
        for (int64_t i = tid; i < ncols; i += blockDim.x) {
            if (logit(i) == best) { atomicMin(&best_id, int(i)); break; }
        }
        __syncthreads();
        if (!tid) { emit(best_id < ncols ? best_id : 0); }
        return;
    }
    const int id = selected*TOPK_REJECT_TILE + tid;
    const int gid = id < ncols ? offset + id : INT_MAX;
    const int j = topk_q_begin(q, nq, gid);
    const double qi = j < nq && q[2*j] == gid ? __int_as_float(q[2*j + 1]) : 0;
    __shared__ double residual[TOPK_REJECT_TILE];
    const float z = id < ncols ? logit(id) : -INFINITY;
    residual[tid] = within < 0 ? double(z == peak) : topk_residual(z, peak, inv_temp, sum, qi);
    __syncthreads();
    if (!tid) {
        double target = within;
        int chosen = 0;
        for (int i = 0; i < TOPK_REJECT_TILE; ++i) {
            if (residual[i] > 0) {
                chosen = i;
                if (target < residual[i]) { break; }
                target -= residual[i];
            }
        }
        emit(selected*TOPK_REJECT_TILE + chosen);
    }
}

void ggml_cuda_op_top_k_candidates(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * src_override, float softcap, float input_scale) {
    const ggml_tensor * src  = src_override ? src_override : dst->src[0];
    const ggml_tensor * draw = dst->src[1];
    const int stage = ggml_get_op_params_i32(dst, 4);
    GGML_ASSERT(ggml_is_contiguous(src) && ggml_is_contiguous(dst));
    const int stride = src->ne[0];
    const int offset = ggml_get_op_params_i32(dst, 0);
    const int vocab = ggml_get_op_params_i32(dst, 1);
    const int ncols = vocab ? std::clamp(vocab - offset, 0, stride) : stride;
    const bool first_nan = offset == 0 && ggml_get_op_params_i32(dst, 2);
    const float inv_cap = input_scale;
    const int nrows = dst->ne[2];
    const int k = dst->ne[0]/(stage == TOPK_RECORDS ? 2 : 1);
    const int count = std::min(k, ncols);
    const float * values = (const float *) src->data;
    cudaStream_t stream = ctx.stream();
    if (nrows == 0) { return; }
    const int row0 = ggml_get_op_params_i32(dst, 3);
    const int32_t * draws = draw ? (const int32_t *) draw->data + 2*int64_t(row0) : nullptr;
    topk_reject_rows reject = {};
    if (const ggml_tensor * desc = dst->src[3]) {
        reject = { (const int32_t *) desc->data + row0*desc->ne[0], int(desc->ne[0]) };
        if (stage == TOPK_MERGE) {
            topk_merge_rows<<<(nrows + 127)/128, 128, 0, stream>>>((const uint64_t *) src->data, src->ne[1],
                k, (uint64_t *) dst->data, draws, reject, first_nan, nrows);
            return;
        }
        if (stage == TOPK_STATS) {
            CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
            if (!ncols) { return; }
        }
        if (ncols > 0) {
            const int ntiles = 1 + (ncols - 1)/TOPK_REJECT_TILE;
            const auto * all = dst->src[4];
            const int32_t * stats = all ? (const int32_t *) all->data + row0*all->ne[0]*all->ne[1] : nullptr;
            const int part = ggml_get_op_params_i32(dst, 5);
            ggml_cuda_pool_alloc<topk_reject_plan> plans(ctx.pool());
            if (all) {
                plans.alloc(nrows);
                topk_plan_rows<<<(nrows + 127)/128, 128, 0, stream>>>(stats, all->ne[0], all->ne[1], draws, reject, plans.get(), nrows);
            }
            ggml_cuda_pool_alloc<topk_reject_tile> tiles(ctx.pool(), size_t(nrows)*ntiles);
            topk_reject_stats<<<int64_t(ntiles)*nrows, TOPK_REJECT_TILE, 0, stream>>>(
                values, stride, ncols, draws, reject, tiles.get(), ntiles, offset, inv_cap, softcap, plans.get(), part);
            if (stage == TOPK_STATS) {
                topk_save_stats<<<nrows, TOPK_REJECT_TILE, 0, stream>>>(values, stride, ncols, draws, reject, tiles.get(),
                    ntiles, offset, (int32_t *) dst->data, dst->ne[0], dst->ne[1], inv_cap, softcap);
                return;
            }
            topk_reject_draw<<<nrows, TOPK_REJECT_TILE, 0, stream>>>(
                values, stride, ncols, draws, reject, tiles.get(), ntiles, (uint64_t *) dst->data,
                int64_t(k)*dst->ne[1], inv_cap, softcap, offset, plans.get(), part);
        } else {
            reject = {}; // ordinary empty-row padding
        }
    }
    if (const ggml_tensor * skip = dst->src[2]) {
        const int32_t * ids = (const int32_t *) skip->data + int64_t(ggml_get_op_params_i32(dst, 3))*skip->ne[0];
        const size_t shared = sizeof(uint32_t)*((std::min(ncols, TOPK_SKIP_TILE) + 31)/32);
        topk_gumbel_max_kernel<false, true><<<nrows, 256, shared, stream>>>(
            values, nullptr, (uint64_t *) dst->data, stride, ncols, k, dst->ne[1], offset, first_nan, input_scale, softcap, ids);
        return;
    }
    if (k == 1 && nrows > 0) {
        topk_gumbel_max_kernel<false><<<nrows, 256, 0, stream>>>(
            values, draws, (uint64_t *) dst->data,
            stride, ncols, k, dst->ne[1], offset, first_nan, inv_cap, softcap, nullptr, reject);
        return;
    }
    ggml_cuda_pool_alloc<int> ids(ctx.pool(), std::max(size_t(1), size_t(nrows)*count));
    if (count > 0 && nrows > 0) {
        if (ncols <= 16*TOPK_RADIX_BLOCK || 2*int64_t(count) > TOPK_RADIX_TILE) {
            topk_radix_launch<false, true>(nrows, values, nullptr, nullptr, ids.get(), nullptr,
                                          stride, ncols, 1, ncols, count, stream, first_nan, inv_cap, softcap, reject);
        } else {
            const int tile = TOPK_RADIX_TILE;
            const int ntiles = (ncols + tile - 1) / tile;
            const int ncand = ntiles*count;
            ggml_cuda_pool_alloc<uint32_t> keys(ctx.pool(), size_t(nrows)*ncand);
            ggml_cuda_pool_alloc<int> cols(ctx.pool(), size_t(nrows)*ncand);
            topk_radix_launch<false, true>(nrows*ntiles, values, nullptr, nullptr, cols.get(), keys.get(),
                                          stride, tile, ntiles, ncols, count, stream, first_nan, inv_cap, softcap, reject);
            topk_radix_launch<true>(nrows, nullptr, keys.get(), cols.get(), ids.get(), nullptr,
                                   ncand, ncand, 1, ncand, count, stream, false, 0, 0, reject);
        }
    }
    const int64_t total = int64_t(nrows)*dst->ne[1]*k;
    if (total > 0) {
        topk_pack_candidates<<<(total + 255)/256, 256, 0, stream>>>(values, ids.get(), (uint64_t *) dst->data,
            stride, k, count, dst->ne[1], offset, total, inv_cap, softcap, reject);
    }
    if (draw != nullptr && nrows > 0) {
        topk_gumbel_max_kernel<true><<<nrows, 256, 0, stream>>>(
            values, draws, (uint64_t *) dst->data,
            stride, ncols, k, dst->ne[1], offset, first_nan, inv_cap, softcap, nullptr, reject);
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    if (k == 1 && ggml_cuda_top_k_1(pool, src0_d, dst_d, ncols, nrows, stream)) {
        return;
    }

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (ggml_cuda_top_k_radix(pool, src0_d, dst_d, ncols, nrows, k, cc, stream)) {
        return;
    }

    if (ggml_cuda_top_k_tiled(pool, src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
