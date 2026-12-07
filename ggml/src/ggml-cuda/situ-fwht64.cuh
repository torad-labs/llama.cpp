#pragma once

#include "common.cuh"

// Block-64 Sylvester Walsh-Hadamard rotation (H_64 = S_64 / sqrt(64)) for the Hot/Cold W3/W4
// Inkling 2 Small MoE cold banks, and the fused SiTU + Block-64 FWHT used pre-w_dn_cold.
// Sylvester S_64: S_1 = [1], S_2n = [[S_n, S_n], [S_n, -S_n]]; H_64 is symmetric and orthogonal.
// Butterfly order matches the fwht.cu register kernel: 5 shuffle XOR stages (h = 1..16) plus one
// in-register butterfly (h = 32), which is bit-for-bit the same transform as the 64-point Sylvester matrix.
// D = 4608, I = 2304 and TP4 I_loc = 576 are all exact multiples of 64, so block-64 never straddles a shard.

// Applies H_64 block-wise along row_dim of an (n_rows x row_dim) F32 matrix (row_dim % 64 == 0).
// src_row_stride is the distance in floats between consecutive source rows (< 0 defaults to row_dim;
// 0 and overlapping strides are valid for out-of-place src != dst). dst is written densely with row
// stride row_dim; in-place (src == dst) requires dense non-overlapping rows (stride == row_dim).
void ggml_cuda_op_block_fwht64_f32(const float * src, float * dst, int64_t n_rows, int64_t row_dim,
                                   cudaStream_t stream, int64_t src_row_stride = -1);

// Fused SiTU + Block-64 FWHT. Each row of gu_src holds [gate (n_ff) | up (n_ff)] contiguously
// (the ggml_cuda_op_situ layout with src1 == nullptr), n_ff % 64 == 0. Each warp owns one 64-element
// block of the gate/up pair, computes SiTU * 0.125f in registers, runs the 64-point butterfly and
// stores n_ff floats per row to dst. Zero shared memory, zero extra round-trips through HBM.
void ggml_cuda_op_situ_fwht64_f32(const float * gu_src, float * dst, int64_t n_rows, int64_t n_ff,
                                  float beta, float lb, cudaStream_t stream);

// Tensor wrappers, same dst->src[0] / op_params convention as ggml_cuda_op_situ:
//   beta = op_params_f32(dst, 2), lb = op_params_f32(dst, 3), swapped = op_params_i32(dst, 1).
// dst->ne[0] is n_ff (% 64 == 0), src[0] is F32 [2*n_ff, ...] contiguous, dst F32 contiguous.
void ggml_cuda_op_situ_fwht64(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Block-64 FWHT along dst->ne[0] of a contiguous F32 tensor; src and dst must be same shape.
void ggml_cuda_op_block_fwht64(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst);
