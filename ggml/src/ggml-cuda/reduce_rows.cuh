#include "common.cuh"

#include <climits>

static __device__ __forceinline__ float reduce_row_scalar_f32(const float * x, const int ncols) {
    const int num_unroll = 8;
    float temp[num_unroll];
    float sum_temp[num_unroll] = { 0.0f };

    for (int i = threadIdx.x; i < ncols;) {
        for (int j = 0; j < num_unroll; ++j) {
            temp[j] = i < ncols ? x[i] : 0.0f;
            i += blockDim.x;
        }
        for (int j = 0; j < num_unroll; ++j) {
            sum_temp[j] += temp[j];
        }
    }
    float sum = 0.0f;
    for (int j = 0; j < num_unroll; ++j) {
        sum += sum_temp[j];
    }
    return sum;
}

static __device__ __forceinline__ float reduce_row_vec_f32(const float * x, const int ncols) {
    const int nvec = ncols / 4;
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    float4 sum = {};
    for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
        const float4 v = x4[i];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }
    const float tail = threadIdx.x < ncols % 4 ? x[4*nvec + threadIdx.x] : 0.0f;
    return (sum.x + sum.y) + (sum.z + sum.w) + tail;
}

struct reduce_rows_layout {
    int64_t ne1, ne2;
    size_t nb1, nb2, nb3;
};

template <bool norm, bool strided, bool split, bool vector>
static __global__ void reduce_rows_f32(const float * x, float * dst, const int ncols,
        const reduce_rows_layout layout, const int cols_per_part) {
    const int64_t row = blockIdx.x;
    if constexpr (strided) {
        const int64_t i1 = row % layout.ne1;
        const int64_t i2 = (row / layout.ne1) % layout.ne2;
        const int64_t i3 = row / (layout.ne1 * layout.ne2);
        x = (const float *) ((const char *) x + i1*layout.nb1 + i2*layout.nb2 + i3*layout.nb3);
    } else {
        x += row*ncols;
    }
    const int64_t begin = split ? (int64_t) blockIdx.y * cols_per_part : 0;
    const int len = split && blockIdx.y + 1 < gridDim.y ? cols_per_part : ncols - begin;
    x += begin;

    ggml_cuda_pdl_sync();
    const bool aligned = reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0;
    float sum = vector && aligned ? reduce_row_vec_f32(x, len) : reduce_row_scalar_f32(x, len);

    __shared__ float shared_vals[32];
    sum = block_reduce<block_reduce_method::SUM>(sum, shared_vals);
    if (threadIdx.x == 0) {
        if constexpr (split) {
            dst[row*gridDim.y + blockIdx.y] = sum;
        } else {
            dst[row] = norm ? sum / ncols : sum;
        }
    }
}

template <bool norm>
static __global__ void reduce_rows_f32_finish(const float * partials, float * dst, const int nparts, const int ncols) {
    const int64_t row = blockIdx.x;
    float sum = 0.0f;
    ggml_cuda_pdl_sync();
    for (int i = threadIdx.x; i < nparts; i += blockDim.x) {
        sum += partials[row*nparts + i];
    }
    sum = warp_reduce_sum(sum);
    if (threadIdx.x == 0) {
        dst[row] = norm ? sum / ncols : sum;
    }
}

template <bool norm, bool split, bool vector>
static void launch_reduce_rows_f32(const float * x, float * dst, const int ncols, const ggml_tensor * src,
        const int cols_per_part, const ggml_cuda_kernel_launch_params & launch) {
    if (src && !ggml_is_contiguous(src)) {
        const reduce_rows_layout layout{src->ne[1], src->ne[2], src->nb[1], src->nb[2], src->nb[3]};
        ggml_cuda_kernel_launch(reduce_rows_f32<norm, true, split, vector>, launch, x, dst, ncols, layout, cols_per_part);
    } else {
        ggml_cuda_kernel_launch(reduce_rows_f32<norm, false, split, vector>, launch, x, dst, ncols, reduce_rows_layout{}, cols_per_part);
    }
}

template <bool norm, bool strided>
static __global__ void reduce_rows_narrow_f32(const float * x, float * dst, const int ncols,
        const int64_t nrows, const reduce_rows_layout layout) {
    ggml_cuda_pdl_sync();
    const int64_t row = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nrows) {
        return;
    }
    const float * row_x;
    if constexpr (strided) {
        const int64_t i1 = row % layout.ne1;
        const int64_t i2 = (row / layout.ne1) % layout.ne2;
        const int64_t i3 = row / (layout.ne1 * layout.ne2);
        row_x = (const float *) ((const char *) x + i1*layout.nb1 + i2*layout.nb2 + i3*layout.nb3);
    } else {
        row_x = x + row*ncols;
    }
    double sum = 0.0;
    if constexpr (!strided) {
        if (ncols % 4 == 0 && reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0) {
            const float4 * x4 = reinterpret_cast<const float4 *>(row_x);
            const int nvec = ncols / 4;
            for (int i = 0; i < nvec; ++i) {
                const float4 v = x4[i];
                sum += (double) v.x;
                sum += (double) v.y;
                sum += (double) v.z;
                sum += (double) v.w;
            }
            dst[row] = (float) (norm ? sum / ncols : sum);
            return;
        }
    }
    for (int i = 0; i < ncols; ++i) {
        sum += (double) row_x[i];
    }
    dst[row] = (float) (norm ? sum / ncols : sum);
}

static constexpr int REDUCE_ROWS_WIDE_COLS = 8192;
static constexpr int REDUCE_ROWS_NARROW_COLS = 32;

template <bool norm>
static void reduce_rows_f32_cuda(const float * x, float * dst, const int ncols, const int nrows,
        cudaStream_t stream, const ggml_tensor * src = nullptr) {
    if (ncols >= 1 && ncols <= REDUCE_ROWS_NARROW_COLS && nrows >= 64) {
        const int threads = 256;
        const int blocks = (int) (((int64_t) nrows + threads - 1) / threads);
        const ggml_cuda_kernel_launch_params launch(dim3(blocks), dim3(threads), 0, stream);
        if (src && !ggml_is_contiguous(src)) {
            const reduce_rows_layout layout{src->ne[1], src->ne[2], src->nb[1], src->nb[2], src->nb[3]};
            ggml_cuda_kernel_launch(reduce_rows_narrow_f32<norm, true>, launch, x, dst, ncols, (int64_t) nrows, layout);
        } else {
            ggml_cuda_kernel_launch(reduce_rows_narrow_f32<norm, false>, launch, x, dst, ncols, (int64_t) nrows, reduce_rows_layout{});
        }
        return;
    }
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const bool few_rows = nrows / nsm < 2;
    const int threads = few_rows ? 512 : (ncols < 1024 ? 32 : 128);
    const ggml_cuda_kernel_launch_params launch(dim3(nrows), dim3(threads), 0, stream);
    if (ncols >= (few_rows ? REDUCE_ROWS_WIDE_COLS : 1024)) {
        launch_reduce_rows_f32<norm, false, true>(x, dst, ncols, src, 0, launch);
    } else {
        launch_reduce_rows_f32<norm, false, false>(x, dst, ncols, src, 0, launch);
    }
}

template <bool norm>
static bool reduce_rows_f32_cuda_split(ggml_backend_cuda_context & ctx, const ggml_tensor * src, float * dst) {
#if defined(GGML_USE_VMM)
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const int64_t nrows = ggml_nrows(src);
    const int64_t ncols = src->ne[0];
    // Outer graphs can keep scratch addresses after legacy pool eviction.
    if (ncols < REDUCE_ROWS_WIDE_COLS || ncols > INT_MAX || nrows < 1 || nrows >= dev.nsm ||
            dev.cc < GGML_CUDA_CC_BLACKWELL || dev.cc >= GGML_CUDA_CC_RUBIN ||
            !dev.vmm || ggml_cuda_pool_debug_enabled()) {
        return false;
    }

    const int threads = nrows == 1 ? 128 : 256;
    const int64_t target_blocks = (int64_t) (1024 / threads) * dev.nsm;
    const int nparts = std::min<int64_t>({128, ncols / 1024, (target_blocks + nrows - 1) / nrows});

    // Round to whole float4s. At least 1024 floats per part leaves room for rounding and the tail.
    const int cols_per_part = 4 * ((ncols / 4 + nparts - 1) / nparts);
    const int ncols_kernel = (int) ncols;
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float> partials(ctx.pool(), nrows*nparts);
    const ggml_cuda_kernel_launch_params tiles(dim3(nrows, nparts), dim3(threads), 0, stream);
    launch_reduce_rows_f32<norm, true, true>((const float *) src->data, partials.ptr, ncols_kernel, src, cols_per_part, tiles);
    const ggml_cuda_kernel_launch_params finish(dim3(nrows), dim3(WARP_SIZE), 0, stream);
    ggml_cuda_kernel_launch(reduce_rows_f32_finish<norm>, finish, partials.ptr, dst, nparts, ncols_kernel);
    return true;
#else
    GGML_UNUSED_VARS(ctx, src, dst);
    return false;
#endif
}
