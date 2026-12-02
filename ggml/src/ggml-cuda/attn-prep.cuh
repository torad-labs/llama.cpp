#pragma once

#include "common.cuh"

// fwht.cu's own gate for its register kernels; declared here so my launchers can check the hint-marked matmuls their
// chains end at without pulling in that header again inside one translation unit
bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op);

// Schedule-level fusions of Inkling 2 Mini's attention-prep chains (the decode profile's candidates C1, C2, C3, D1
// and E1): the row normalizer, the tau mul and the Hadamard rotation of Q (C1), the K and V epilogues' convolution,
// normalization and rotation (C2/C3), the relative-position clip and bias table (D1) and the conv-state store's
// window joins and cache write (E1), each in one launch where the graph walk recognizes them. Every launcher returns
// false where the shapes do not fit, leaving the chain to its own kernels.
//
//   q tail (C1)    ggml_cuda_op_attn_prep_clip_fwht:  NORM_CLIP -> MUL(tau)? -> reshape -> MUL_MAT(hadamard hint)
//   rel tail (D1)  ggml_cuda_op_attn_prep_rel_table: NORM_CLIP -> MUL(tau)? -> MUL_MAT(rel bias)
//   k/v tails      ggml_cuda_op_attn_prep_kv_tail:   SHORT_CONV -> reshapes -> NORM_CLIP(null)/RMS_NORM ->
//                                                                    (reshape -> MUL_MAT(hadamard hint))? -> SET_ROWS?
//   state store    ggml_cuda_attn_prep_state_store_prepare + _launch: CONCAT(dim 1) chain -> snapshot view/cont -> SET_ROWS

// C1: clip (and the tau mul it feeds) with optional Hadamard rotation, per head row of n elements.
bool ggml_cuda_op_attn_prep_clip_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * norm,
        const ggml_tensor * mul, ggml_tensor * out, bool do_fwht = true);

// D1: the relative-position rows' clip and their bias-table matmul in one kernel after the rel mat-vec.
bool ggml_cuda_op_attn_prep_rel_table(ggml_backend_cuda_context & ctx, const ggml_tensor * norm,
        const ggml_tensor * mul, ggml_tensor * table);

// C2/C3: a K or V epilogue from the window's sources with optional Hadamard rotation and KV SET_ROWS scatter.
bool ggml_cuda_op_attn_prep_kv_tail(ggml_backend_cuda_context & ctx, const ggml_tensor * conv,
        const ggml_tensor * norm, ggml_tensor * out, const ggml_cuda_short_conv_window * win,
        bool do_fwht = true, const ggml_tensor * set_rows = nullptr,
        const ggml_tensor * hot_set_rows = nullptr, bool write_f32_dst = true);

// E1: the state store's kernel arguments, filled by the prepare step and consumed by the launch. Prepared
// args are plain host data, so a whole snapshot chain can be validated before anything is enqueued.
struct attn_prep_store_args {
    const float * p[8];
    int64_t s0[8], s1[8], s2[8]; // each part's strides in floats
    int     cbeg[9];             // the first global channel of each part, one past the last
    int     m = 0;
    int     ncols = 0;
    int     sum_ch = 0;
    int64_t c0 = 0;              // the joined window's column where the copied columns start
    int64_t total = 0;           // n_cols*channels*n_seqs elements
};

// E1: the state store. parts are the layer's window pieces in channel order (base first), window their dim-1 join,
// snapshot the view of it whose columns replace the cache rows, and set_rows the SET_ROWS into the recurrent cache
// this kernel takes over.
struct attn_prep_store_parts {
    const ggml_tensor * part[8];
    int                 m = 0;
};

// E1: prepare (validate only, nothing enqueued) and launch, so a whole snapshot chain can be checked before
// the first launch. `prepare` returns false where the graph walk should leave the chain to its own kernels.
bool ggml_cuda_attn_prep_state_store_prepare(const attn_prep_store_parts & parts,
        const ggml_tensor * window, const ggml_tensor * snapshot, const ggml_tensor * set_rows,
        attn_prep_store_args & out);
#if defined(GGML_CUDA_USE_L2_WINDOW)
void ggml_cuda_attn_prep_state_store_launch(ggml_backend_cuda_context & ctx, const attn_prep_store_args & a,
        const ggml_tensor * set_rows, cudaAccessPolicyWindow l2_window = {});
#else
void ggml_cuda_attn_prep_state_store_launch(ggml_backend_cuda_context & ctx, const attn_prep_store_args & a,
        const ggml_tensor * set_rows);
#endif
