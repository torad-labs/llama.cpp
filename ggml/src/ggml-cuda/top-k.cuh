#include "common.cuh"

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_top_k_candidates(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * src_override = nullptr, float softcap = 0.0f, float input_scale = 0.0f);
