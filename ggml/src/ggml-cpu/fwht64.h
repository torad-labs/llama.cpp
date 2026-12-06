// CPU reference for the Block-64 Sylvester Walsh-Hadamard transform (H_64 = S_64 / 8),
// bit-compatible in operation order with ggml/src/ggml-cuda/situ-fwht64.cu (5 shuffle stages
// h = 1..16 plus the h = 32 register butterfly). Header-only; no ggml dependencies.
// Used by the parity test and as the pack-side reference; do not add allocation or I/O here.
#ifndef GGML_FWHT64_H
#define GGML_FWHT64_H

#include <stdint.h>
#include <math.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// In-place 64-point Sylvester FWHT on one block, scaled by 0.125f (= 1/sqrt(64)).
// H_64 is symmetric and orthogonal; H_64 == H_64^T, H_64 @ H_64 == I.
static inline void ggml_fwht64_block_f32(float * block) {
    float r[64];
    memcpy(r, block, sizeof(r));
    for (int i = 0; i < 64; ++i) {
        r[i] *= 0.125f;
    }
    // stages h = 1..32 over a flat 64-element array; stride h pairs (i, i^h) with i & h == 0.
    for (int h = 1; h < 64; h <<= 1) {
        for (int i = 0; i < 64; ++i) {
            if ((i & h) != 0) {
                continue;
            }
            const float x = r[i];
            const float y = r[i + h];
            r[i]     = x + y;
            r[i + h] = x - y;
        }
    }
    memcpy(block, r, sizeof(r));
}

// Applies H_64 block-wise along row_dim (row_dim % 64 == 0) for n_rows contiguous rows.
// src == dst selects in-place operation.
static inline void ggml_cpu_block_fwht64_f32(const float * src, float * dst, int64_t n_rows, int64_t row_dim) {
    if (row_dim % 64 != 0) {
        return;
    }
    const int64_t blocks_per_row = row_dim / 64;
    for (int64_t row = 0; row < n_rows; ++row) {
        const float * srow = src + row * row_dim;
        float * drow = dst + row * row_dim;
        for (int64_t b = 0; b < blocks_per_row; ++b) {
            float block[64];
            memcpy(block, srow + b * 64, sizeof(block));
            ggml_fwht64_block_f32(block);
            memcpy(drow + b * 64, block, sizeof(block));
        }
    }
}

// Exact SiTU, identical formula to ggml_cuda_op_situ_single (unary.cuh):
//   act = beta * tanhf(gate / beta) / (1 + expf(-gate));
//   out = act * (lb > 0 ? lb * tanhf(up / lb) : up)
static inline float ggml_cpu_situ_single_f32(float gate, float up, float beta, float lb) {
    const float act = beta * tanhf(gate / beta) / (1.0f + expf(-gate));
    return act * (lb > 0.0f ? lb * tanhf(up / lb) : up);
}

// Fused SiTU + Block-64 FWHT. Row layout matches the CUDA kernel: gu_src rows hold
// [gate (n_ff) | up (n_ff)], dst rows hold n_ff floats. n_ff % 64 == 0.
static inline void ggml_cpu_situ_fwht64_f32(const float * gu_src, float * dst, int64_t n_rows, int64_t n_ff,
                                            float beta, float lb) {
    if (n_ff % 64 != 0) {
        return;
    }
    for (int64_t row = 0; row < n_rows; ++row) {
        const float * gate = gu_src + row * (2 * n_ff);
        const float * up   = gate + n_ff;
        float * drow = dst + row * n_ff;
        for (int64_t off = 0; off < n_ff; off += 64) {
            float block[64];
            for (int i = 0; i < 64; ++i) {
                block[i] = ggml_cpu_situ_single_f32(gate[off + i], up[off + i], beta, lb) * 0.125f;
            }
            // Same butterfly as ggml_fwht64_block_f32 but without the extra 0.125 scaling.
            float r[64];
            memcpy(r, block, sizeof(r));
            for (int h = 1; h < 64; h <<= 1) {
                for (int i = 0; i < 64; ++i) {
                    if ((i & h) != 0) {
                        continue;
                    }
                    const float x = r[i];
                    const float y = r[i + h];
                    r[i]     = x + y;
                    r[i + h] = x - y;
                }
            }
            memcpy(drow + off, r, sizeof(r));
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif // GGML_FWHT64_H
