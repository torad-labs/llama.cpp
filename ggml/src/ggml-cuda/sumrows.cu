#include "reduce_rows.cuh"
#include "sumrows.cuh"

void sum_rows_f32_cuda(const float * x, float * dst, const int ncols, const int nrows, cudaStream_t stream) {
    reduce_rows_f32_cuda<false>(x, dst, ncols, nrows, stream);
}

void ggml_cuda_op_sum_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    float * dst_d = (float *) dst->data;

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_rows(src0));

    if (!reduce_rows_f32_cuda_split<false>(ctx, src0, dst_d)) {
        reduce_rows_f32_cuda<false>((const float *) src0->data, dst_d, src0->ne[0], ggml_nrows(src0), ctx.stream(), src0);
    }
}
