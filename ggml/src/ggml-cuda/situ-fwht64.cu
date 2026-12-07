// Block-64 Sylvester Walsh-Hadamard (H_64 = S_64 / 8) kernels and the fused SiTU + Block-64 FWHT.
// See situ-fwht64.cuh for the contract. Butterfly order matches fwht.cu: h = 1,2,4,8,16 across the
// warp lanes (reg[0] = element lane, reg[1] = element lane + 32), then one register butterfly at h = 32.

#include "situ-fwht64.cuh"
#include "unary.cuh"

#include <cstdint>

#define SITU_FWHT64_WARPS_PER_BLOCK 4

static __global__ __launch_bounds__(32 * SITU_FWHT64_WARPS_PER_BLOCK) void block_fwht64_f32_kernel(
        const float * __restrict__ src, float * __restrict__ dst, int64_t n_rows, int64_t row_dim,
        int64_t src_row_stride, int64_t blocks_per_row) {
    const int lane = threadIdx.x & 31;
    const int64_t warp = (int64_t) blockIdx.x * SITU_FWHT64_WARPS_PER_BLOCK + (threadIdx.x >> 5);
    if (warp >= n_rows * blocks_per_row) {
        return;
    }
    const int64_t row = warp / blocks_per_row;
    const int64_t blk = warp % blocks_per_row;
    const int64_t src_off = row * src_row_stride + blk * 64;
    const int64_t dst_off = row * row_dim + blk * 64;

    float r0 = src[src_off + lane]      * 0.125f;
    float r1 = src[src_off + lane + 32] * 0.125f;

#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, r0, h);
        const float o1 = __shfl_xor_sync(0xffffffffu, r1, h);
        r0 = (lane & h) == 0 ? r0 + o0 : o0 - r0;
        r1 = (lane & h) == 0 ? r1 + o1 : o1 - r1;
    }
    {
        const float x = r0, y = r1;
        r0 = x + y;
        r1 = x - y;
    }

    dst[dst_off + lane]      = r0;
    dst[dst_off + lane + 32] = r1;
}

static __global__ __launch_bounds__(32 * SITU_FWHT64_WARPS_PER_BLOCK) void situ_fwht64_f32_kernel(
        const float * __restrict__ gu_src, float * __restrict__ dst, int64_t n_rows, int64_t n_ff,
        float beta, float lb, int64_t gate_off, int64_t up_off, int blocks_per_row) {
    const int lane = threadIdx.x & 31;
    const int64_t warp = (int64_t) blockIdx.x * SITU_FWHT64_WARPS_PER_BLOCK + (threadIdx.x >> 5);
    if (warp >= n_rows * blocks_per_row) {
        return;
    }
    const int64_t row = warp / blocks_per_row;
    const int64_t blk = warp % blocks_per_row;
    const float * row_base = gu_src + row * (2 * n_ff);
    const float * gate = row_base + gate_off + blk * 64;
    const float * up   = row_base + up_off   + blk * 64;

    float r0 = ggml_cuda_op_situ_single(gate[lane],      up[lane],      beta, lb) * 0.125f;
    float r1 = ggml_cuda_op_situ_single(gate[lane + 32], up[lane + 32], beta, lb) * 0.125f;

#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, r0, h);
        const float o1 = __shfl_xor_sync(0xffffffffu, r1, h);
        r0 = (lane & h) == 0 ? r0 + o0 : o0 - r0;
        r1 = (lane & h) == 0 ? r1 + o1 : o1 - r1;
    }
    {
        const float x = r0, y = r1;
        r0 = x + y;
        r1 = x - y;
    }

    float * drow = dst + row * n_ff + blk * 64;
    drow[lane]      = r0;
    drow[lane + 32] = r1;
}

void ggml_cuda_op_block_fwht64_f32(const float * src, float * dst, int64_t n_rows, int64_t row_dim,
                                   cudaStream_t stream, int64_t src_row_stride) {
    GGML_ASSERT(row_dim % 64 == 0);
    const int64_t stride         = src_row_stride > 0 ? src_row_stride : row_dim;
    GGML_ASSERT(stride >= row_dim);
    GGML_ASSERT(src != dst || stride == row_dim);
    const int64_t blocks_per_row = row_dim / 64;
    const int64_t total_warps    = n_rows * blocks_per_row;
    if (total_warps == 0) {
        return;
    }
    const int64_t blocks = (total_warps + SITU_FWHT64_WARPS_PER_BLOCK - 1) / SITU_FWHT64_WARPS_PER_BLOCK;
    block_fwht64_f32_kernel<<<(unsigned) blocks, 32 * SITU_FWHT64_WARPS_PER_BLOCK, 0, stream>>>(
        src, dst, n_rows, row_dim, stride, blocks_per_row);
}

static void situ_fwht64_launch(const float * gu_src, float * dst, int64_t n_rows, int64_t n_ff,
                               float beta, float lb, int64_t gate_off, int64_t up_off, cudaStream_t stream) {
    const int blocks_per_row = (int) (n_ff / 64);
    const int64_t total_warps = n_rows * blocks_per_row;
    if (total_warps == 0) {
        return;
    }
    const int64_t blocks = (total_warps + SITU_FWHT64_WARPS_PER_BLOCK - 1) / SITU_FWHT64_WARPS_PER_BLOCK;
    situ_fwht64_f32_kernel<<<(unsigned) blocks, 32 * SITU_FWHT64_WARPS_PER_BLOCK, 0, stream>>>(
        gu_src, dst, n_rows, n_ff, beta, lb, gate_off, up_off, blocks_per_row);
}

void ggml_cuda_op_situ_fwht64_f32(const float * gu_src, float * dst, int64_t n_rows, int64_t n_ff,
                                  float beta, float lb, cudaStream_t stream) {
    GGML_ASSERT(n_ff % 64 == 0);
    situ_fwht64_launch(gu_src, dst, n_rows, n_ff, beta, lb, /* gate_off = */ 0, /* up_off = */ n_ff, stream);
}

void ggml_cuda_op_situ_fwht64(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0 != nullptr);
    GGML_ASSERT(dst->src[1] == nullptr); // src1 != nullptr is the two-tensor glu path; not supported here
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int64_t n_ff = dst->ne[0];
    GGML_ASSERT(n_ff % 64 == 0);
    GGML_ASSERT(src0->ne[0] == 2 * n_ff);
    GGML_ASSERT(ggml_nelements(src0) == 2 * ggml_nelements(dst));

    const int swapped = ggml_get_op_params_i32(dst, 1);
    const float beta  = ggml_get_op_params_f32(dst, 2);
    const float lb    = ggml_get_op_params_f32(dst, 3);

    const int64_t n_rows = ggml_nelements(dst) / n_ff;
    const int64_t gate_off = swapped ? n_ff : 0;
    const int64_t up_off   = swapped ? 0 : n_ff;

    situ_fwht64_launch((const float *) src0->data, (float *) dst->data, n_rows, n_ff, beta, lb, gate_off, up_off,
                       ctx.stream());
}

void ggml_cuda_op_block_fwht64(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_ASSERT(src != nullptr && dst != nullptr);
    GGML_ASSERT(ggml_are_same_shape(src, dst));
    GGML_ASSERT(ggml_is_contiguous(src));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t row_dim = dst->ne[0];
    GGML_ASSERT(row_dim % 64 == 0);
    const int64_t n_rows = ggml_nelements(dst) / row_dim;

    ggml_cuda_op_block_fwht64_f32((const float *) src->data, (float *) dst->data, n_rows, row_dim, ctx.stream());
}
