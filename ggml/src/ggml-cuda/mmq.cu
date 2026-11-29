#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_PQ2_0:
            mul_mat_q_case<GGML_TYPE_PQ2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
#if !defined(GGML_USE_HIP)
        case GGML_TYPE_PTQ1_0:
            mul_mat_q_case<GGML_TYPE_PTQ1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
#endif
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = ggml_env_str("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    return strcmp(env_c, "q4") == 0 ? GGML_PREC_Q4 : strcmp(env_c, "q8") == 0 ? GGML_PREC_Q8 : GGML_PREC_UNDEFINED;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
static ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();

    ggml_prec prec = prec_env;
    if (prec == GGML_PREC_UNDEFINED) {
        prec = prec_requested;
    }

    // Q4 only for the FP4 types on Blackwell
    GGML_ASSERT(prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4);
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

static bool ggml_cuda_mmq_q8_sm_tiling(const ggml_type type, const int cc) {
    static const bool legacy = ggml_env_switch("GGML_CUDA_MMQ_Q8_SM_TILING_LEGACY");
    return !legacy && type == GGML_TYPE_Q8_0 && cc == GGML_CUDA_CC_BLACKWELL && blackwell_mma_available(cc);
}

static bool ggml_cuda_mmq_q8_fuse_tile(
        const int64_t nrows, const int64_t ncols, const int64_t k, const int64_t nchannels, const int nsm) {
    // J=16, I/2=32: keep at least a third of the SMs working without a Stream-K split.
    return nrows == 512 && k == 4096 && nchannels == 1 && ncols > 32 && ncols <= 80 &&
        ((ncols + 15) / 16) * (nrows / 32) * 3 >= nsm;
}

// Pick the width with the fewest column tiles unless small Blackwell Q8_0 products benefit from more parallel tiles.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr, const int64_t nrows_x = 0, const int64_t k = 0, const int64_t nchannels = 1,
        const int nsm = 0, const bool has_fusion = false, const bool override_J = false) {
    int J_best        = 0;
    int64_t ntiles_J_best = INT64_MAX;

    if (!override_J && ggml_cuda_mmq_q8_sm_tiling(type, cc) && !fallback && nrows_x > 0 && k > 0 && nsm > 0 && ncols > 32 && ncols <= 80) {
        if (has_fusion) {
            const auto cfg = ggml_cuda_mmq_get_config(type, 16, fallback, cc, prec_src1);
            if (ggml_cuda_mmq_q8_fuse_tile(nrows_x, ncols, k, nchannels, nsm) && mmq_get_nbytes_shared(cfg, cc) <= smpbo) {
                if (nthreads_best) {
                    *nthreads_best = cfg.nthreads;
                }
                return cfg.J;
            }
        } else {
            const auto wide = ggml_cuda_mmq_get_config(type, 80, fallback, cc, prec_src1);
            const int64_t rows = (nrows_x + wide.I - 1) / wide.I * nchannels;
            const int64_t steps = (k + wide.K_vram - 1) / wide.K_vram;
            // When the wide tile already has enough K work, do not read the weights again for extra column tiles.
            if (steps < 8 || 2 * rows * steps < 5 * nsm) {
                int64_t best_work = INT64_MAX;
                for (const int J : {16, 24, 32, 40, 48, 64, 80}) {
                    const auto cfg = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
                    if (mmq_get_nbytes_shared(cfg, cc) > smpbo) {
                        continue;
                    }
                    const int64_t tiles = rows * ((ncols + J - 1) / J);
                    const int64_t waves = (tiles + nsm - 1) / nsm;
                    // Match the split in launch_mul_mat_q_one and minimize the longest SM's padded work.
                    const int64_t work = J * (100 * tiles / (nsm * waves) >= 90 ?
                            waves * steps : (tiles * steps + nsm - 1) / nsm);
                    if (work < best_work || (work == best_work && tiles < ntiles_J_best)) {
                        J_best = J;
                        best_work = work;
                        ntiles_J_best = tiles;
                        if (nthreads_best) {
                            *nthreads_best = cfg.nthreads;
                        }
                    }
                }
                if (J_best != 0) {
                    return J_best;
                }
            }
        }
    }

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

static size_t ggml_cuda_mmq_q8_buffer_size(int64_t ne10_padded, int64_t ne11, int64_t ne12, int64_t ne13);

// act_gate: our SwiGLU folded into the quantization of src1 (an F32 tensor), not upstream's fused gate weight.
static void ggml_cuda_mul_mat_q_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion, const ggml_tensor * act_gate,
        const ggml_tensor * norm_weight, const ggml_tensor * norm_scale,
        void * external_q8, bool quantize_external, const float * external_norm_scale,
        const ggml_tensor * paired_src0 = nullptr, ggml_tensor * paired_dst = nullptr) {
    GGML_ASSERT((paired_src0 == nullptr) == (paired_dst == nullptr));
    GGML_ASSERT(!paired_src0 || (ids && !fusion && !act_gate && !norm_weight && !external_q8 &&
                ggml_are_same_layout(src0, paired_src0) && ggml_are_same_layout(dst, paired_dst)));
    GGML_ASSERT(!fusion || (!act_gate && !norm_weight && !external_q8));
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.
    GGML_ASSERT(!act_gate || (!ids && act_gate->type == GGML_TYPE_F32));
    GGML_ASSERT((norm_weight == nullptr) == (norm_scale == nullptr && external_norm_scale == nullptr));
    GGML_ASSERT(!norm_weight || (!ids && !act_gate && norm_weight->type == GGML_TYPE_F32 &&
                ((norm_scale && norm_scale->type == GGML_TYPE_F32) || external_norm_scale)));

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL that applies the weight scale to the MUL_MAT.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || (src0->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            GGML_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate, paired_src0 }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    // With fusion dst is the GLU output or the scale node, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    // The data split's experts over all ranks (MUL_MAT_ID's op param 2), 0 where this context has every expert. With
    // fusion dst is not the MUL_MAT_ID, so it is never read there.
    const int64_t n_experts_total = ids && !fusion ? ggml_get_op_params_i32(dst, 2) : 0;

    int J_best        = 0;
    int nthreads_best = 0;
    {
        int64_t ncols_opt = ne11;
        bool override_dense_J = false;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // An expert's columns spread about their mean m like a count's, by about sqrt(m), so the width is the
            // narrowest that holds m + 3 sqrt(m) in one tile (the widest past that): on the E288 proxy (288 experts,
            // 8 used) the measured best at 1024 and 512 tokens a ubatch, J 48 and 32. GGML_CUDA_MMQ_MOE_TILES_LEGACY:
            // the width for n_tokens columns.
            if (!ggml_cuda_mmq_moe_tiles_legacy()) {
                static const bool kquant_spread_legacy = ggml_env_switch("GGML_CUDA_MMQ_KQUANT_SPREAD_LEGACY");
                const int64_t n_experts = n_experts_total > 0 ? n_experts_total : ne02;
                const int64_t spread    = ggml_cuda_mmq_moe_spread_ncols(
                    src0->type, cc, ne12, n_expert_used, n_experts, kquant_spread_legacy);
                const int64_t ncols     = ggml_cuda_mmq_moe_ncols() > 0 ? ggml_cuda_mmq_moe_ncols() : spread;
                ncols_opt = std::min({ne12, int64_t(128), ncols});
            }
        } else {
            const int64_t dense_ncols = ggml_cuda_mmq_dense_ncols();
            if (dense_ncols > 0) {
                ncols_opt = dense_ncols;
                override_dense_J = true;
            }
        }

        const int nsm = ggml_cuda_info().devices[id].nsm;
        J_best = ggml_cuda_mmq_get_J_best(
            src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best,
            ids ? 0 : ne01, ne00, ids ? 1 : ne12 * ne13, nsm, fusion && fusion->gate != nullptr, override_dense_J);
    }
    GGML_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        GGML_ASSERT(!external_q8 || (!act_gate && !use_native_fp4));
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
        char * src1_q8_ptr = external_q8 ? (char *) external_q8 : src1_q8_1.alloc(nbytes_src1_q8_1);
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11);
        }

        if (!external_q8 || quantize_external) {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1_d, nullptr, src1_q8_ptr, src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                if (norm_weight) {
                    GGML_ASSERT(norm_weight->ne[0] == src1->ne[0] && ggml_nrows(norm_weight) == 1);
                    GGML_ASSERT(ggml_is_contiguous(norm_weight));
                    GGML_ASSERT(external_norm_scale || (ggml_is_contiguous(norm_scale) &&
                                ggml_nelements(norm_scale) >= ggml_nrows(src1)));
                    quantize_mmq_q8_1_rms_cuda(src1_d, (const float *) norm_weight->data,
                                               external_norm_scale ? external_norm_scale : (const float *) norm_scale->data,
                                               src1_q8_ptr, src0->type,
                                               ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
                } else if (act_gate) {
                    GGML_ASSERT(ggml_are_same_shape(src1, act_gate));
                    GGML_ASSERT(ggml_is_contiguous(act_gate));
                    quantize_mmq_q8_1_swiglu_cuda(src1_d, (const float *) act_gate->data, src1_q8_ptr, src0->type,
                                                  ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
                } else {
                    quantize_mmq_q8_1_cuda(src1_d, nullptr, src1_q8_ptr, src0->type, ne10, s11, s12, s13, ne10_padded,
                                           ne11, ne12, ne13, stream);
                }
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_ptr, nullptr, nullptr, dst_d,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device};
        args.q8_layout = ggml_cuda_q8_layout_of(src0);
        // the fused gate/up loader reads plain Q8_0 rows, not the split layout
        GGML_ASSERT(!fusion_device.gate || !args.q8_layout.base);
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.

    const int ntj = (ne_get_rows + J_best - 1) / J_best + ne02;
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    if (n_experts_total > 0) {
        // Non-local lanes have no compact row. Forward-map padding must still address valid input.
        CUDA_CHECK(cudaMemsetAsync(ids_src1.get(), dedup_bcast ? 0xff : 0, ne_get_rows*sizeof(int32_t), stream));
        // The helper writes the tiles at the seams of the local columns only, fewer than ne_get_rows: the seams past
        // them stay empty tiles (col_low == col_high).
        CUDA_CHECK(cudaMemsetAsync(tile_spec.get(), 0, ntj*sizeof(ggml_cuda_mm_id_tile_spec), stream));
    }

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used);
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), tile_spec.get(), dst_d,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device};

    args.q8_layout = ggml_cuda_q8_layout_of(src0);
    GGML_ASSERT(!fusion_device.gate || !args.q8_layout.base);
    args.n_experts_total = n_experts_total;
    args.route_name = src0->name;
    if (paired_src0) {
        args.paired_x = (const char *) paired_src0->data;
        args.paired_dst = (float *) paired_dst->data;
        args.paired_q8_layout = ggml_cuda_q8_layout_of(paired_src0);
    }
    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    ggml_cuda_mul_mat_q_impl(ctx, src0, src1, ids, dst, fusion, nullptr, nullptr, nullptr, nullptr, true, nullptr);
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst, const ggml_tensor * gate,
        const ggml_tensor * norm_weight, const ggml_tensor * norm_scale,
        void * external_q8, bool quantize_external, const float * external_norm_scale) {
    ggml_cuda_mul_mat_q_impl(ctx, src0, src1, ids, dst, nullptr, gate, norm_weight, norm_scale,
                            external_q8, quantize_external, external_norm_scale);
}

void ggml_cuda_mul_mat_q_id_pair(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0_a, const ggml_tensor * src0_b,
        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst_a, ggml_tensor * dst_b) {
    ggml_cuda_mul_mat_q_impl(ctx, src0_a, src1, ids, dst_a, nullptr, nullptr, nullptr, nullptr,
                            nullptr, true, nullptr, src0_b, dst_b);
}

bool ggml_cuda_mmq_moe_tiles_legacy() {
    static const bool legacy = ggml_env_switch("GGML_CUDA_MMQ_MOE_TILES_LEGACY");
    return legacy;
}

bool ggml_cuda_mmq_fixup_compact_legacy() {
    static const bool legacy = ggml_env_switch("GGML_CUDA_MMQ_FIXUP_COMPACT_LEGACY");
    return legacy;
}

template <int COLS_PER_WARP, bool COMPACT>
static __global__ void mul_mat_q_stream_k_fixup(
        const int32_t * __restrict__ ids_dst, const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        float * __restrict__ dst, const float * __restrict__ tmp_last_tile,
        const uint3 blocks_per_ne00, const int blocks_per_iter_mask,
        const int I, const int J, const int nrows_x, const int ncols_dst,
        const int stride_col_dst, const uint3 nchannels_y, const int stride_channel_dst,
        const uint3 nsamples_y, const int stride_sample_dst, const uint3 ntj,
        const uint3 ntiles_fd, const uint3 stream_k_blocks_fd,
        const int step_q, const int step_r, const bool no_empty_blocks) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int nwarps = int(blockDim.y);
    const int i = int(blockIdx.y) * warp_size + int(threadIdx.x);
    const int stream_k_blocks = int(stream_k_blocks_fd.z);

    // Compact mode addresses each output tile directly and recovers its finishing compute block.
    const int bidx0 = COMPACT ?
        int(fastdiv(uint32_t(blockIdx.x + 1) * uint32_t(stream_k_blocks) + ntiles_fd.z - 1, ntiles_fd)) - 1 :
        int(blockIdx.x);

    const uint2 qr0 = fast_div_modulo(uint32_t(bidx0) * uint32_t(step_r), stream_k_blocks_fd);
    const int raw0 = bidx0 * step_q + int(qr0.x);
    const int rem0 = int(qr0.y);
    const int raw0_stop = raw0 + step_q + (rem0 + step_r >= stream_k_blocks ? 1 : 0);

    const int kbc0      = blocks_per_iter_mask ? raw0      - (int(fastmodulo(raw0,      blocks_per_ne00)) & blocks_per_iter_mask) : raw0;
    const int kbc0_stop = blocks_per_iter_mask ? raw0_stop - (int(fastmodulo(raw0_stop, blocks_per_ne00)) & blocks_per_iter_mask) : raw0_stop;

    const uint2 dm0     = fast_div_modulo(kbc0,      blocks_per_ne00);
    const uint2 dm_stop = fast_div_modulo(kbc0_stop, blocks_per_ne00);
    const int tile_id = int(dm0.x);

    const bool did_not_have_any_data   = kbc0 == kbc0_stop;
    const bool wrote_beginning_of_tile = dm0.y == 0;
    const bool did_not_write_last      = int(dm_stop.x) == tile_id && dm_stop.y != 0;
    if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
        return;
    }

    int tmp = tile_id;
    uint2 tmp2 = fast_div_modulo(tmp, ntj);
    const int jt = int(tmp2.y);
    tmp = int(tmp2.x);
    tmp2 = fast_div_modulo(tmp, nchannels_y);
    const int zt = int(tmp2.y);
    tmp = int(tmp2.x);
    tmp2 = fast_div_modulo(tmp, nsamples_y);
    const int wt = int(tmp2.y);
    const int it = int(tmp2.x);

    if (i > nrows_x - it * I - 1) {
        return;
    }

    int col_low = 0;
    int j_sup   = 0;
    if (!ids_dst) {
        j_sup = min(J, ncols_dst - jt * J);
    } else {
        const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
        col_low = tsj.col_low;
        j_sup   = min(J, tsj.col_high - col_low);
    }

    const int col_base = int(blockIdx.z) * (nwarps * COLS_PER_WARP) + int(threadIdx.y);
    if (col_base >= j_sup) {
        return;
    }

    const int tile_kbc_start = tile_id * int(blocks_per_ne00.z);
    const int stride_tile = J * I;
    const int col_stride  = nwarps * I;

    float sum[COLS_PER_WARP];
#pragma unroll
    for (int c = 0; c < COLS_PER_WARP; ++c) {
        sum[c] = 0.0f;
    }

    bool any_fixup = false;
    if (no_empty_blocks) {
        int bidx_first = bidx0;
        int raw = raw0;
        int rem = rem0;
        while (true) {
            bidx_first--;
            raw -= step_q;
            rem -= step_r;
            if (rem < 0) {
                rem += stream_k_blocks;
                raw -= 1;
            }
            const int kbc = blocks_per_iter_mask ? raw - (int(fastmodulo(raw, blocks_per_ne00)) & blocks_per_iter_mask) : raw;
            if (kbc <= tile_kbc_start) {
                break;
            }
        }
        any_fixup = true;
        const int n_bidx = bidx0 - bidx_first;
        const float * base = tmp_last_tile + size_t(col_base) * I + i;
        if constexpr (COLS_PER_WARP == 1) {
            float s = 0.0f;
#pragma unroll 4
            for (int k = 0; k < n_bidx; ++k) {
                s += base[size_t(bidx0 - 1 - k) * stride_tile];
            }
            sum[0] = s;
        } else {
            for (int k = 0; k < n_bidx; ++k) {
                const float * p = base + size_t(bidx0 - 1 - k) * stride_tile;
#pragma unroll
                for (int c = 0; c < COLS_PER_WARP; ++c) {
                    if (col_base + c * nwarps < j_sup) {
                        sum[c] += p[c * col_stride];
                    }
                }
            }
        }
    } else {
        int bidx = bidx0 - 1;
        int raw = raw0;
        int rem = rem0;
        int kbc_stop = kbc0;
        while (true) {
            raw -= step_q;
            rem -= step_r;
            if (rem < 0) {
                rem += stream_k_blocks;
                raw -= 1;
            }
            const int kbc = blocks_per_iter_mask ? raw - (int(fastmodulo(raw, blocks_per_ne00)) & blocks_per_iter_mask) : raw;
            if (kbc == kbc_stop) {
                bidx--;
                kbc_stop = kbc;
                continue;
            }
            any_fixup = true;
            const float * p = tmp_last_tile + size_t(bidx) * stride_tile + col_base * I + i;
#pragma unroll
            for (int c = 0; c < COLS_PER_WARP; ++c) {
                if (col_base + c * nwarps < j_sup) {
                    sum[c] += p[c * col_stride];
                }
            }
            if (kbc <= tile_kbc_start) {
                break;
            }
            bidx--;
            kbc_stop = kbc;
        }
    }

    if (!any_fixup) {
        return;
    }

    if (!ids_dst) {
        const int64_t offset_dst = (int64_t) wt * stride_sample_dst + (int64_t) zt * stride_channel_dst +
                                   (int64_t) jt * J * stride_col_dst + it * I;
        dst += offset_dst;
#pragma unroll
        for (int c = 0; c < COLS_PER_WARP; ++c) {
            const int j = col_base + c * nwarps;
            if (j < j_sup) {
                dst[(int64_t) j * stride_col_dst + i] += sum[c];
            }
        }
        return;
    }

    dst += it * I;
#pragma unroll
    for (int c = 0; c < COLS_PER_WARP; ++c) {
        const int j = col_base + c * nwarps;
        if (j < j_sup) {
            dst[(int64_t) ids_dst[col_low + j] * stride_col_dst + i] += sum[c];
        }
    }
}

static __global__ void mul_mat_q_stream_k_fixup_legacy(
        const int32_t * __restrict__ ids_dst, const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        float * __restrict__ dst, const float * __restrict__ tmp_last_tile,
        const uint3 blocks_per_ne00, const int blocks_per_iter,
        const int I, const int J, const int nrows_x, const int ncols_dst,
        const int stride_col_dst, const uint3 nchannels_y, const int stride_channel_dst,
        const uint3 nsamples_y, const int stride_sample_dst, const uint3 ntj,
        const int ntiles, const int stream_k_blocks) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int nwarps = int(blockDim.y);
    const int i = int(blockIdx.y) * warp_size + int(threadIdx.x);
    const int bidx0 = int(blockIdx.x);

    int kbc0      = int64_t(bidx0)     * (ntiles * blocks_per_ne00.z) / stream_k_blocks;
    int kbc0_stop = int64_t(bidx0 + 1) * (ntiles * blocks_per_ne00.z) / stream_k_blocks;
    kbc0      -= fastmodulo(kbc0,      blocks_per_ne00) % blocks_per_iter;
    kbc0_stop -= fastmodulo(kbc0_stop, blocks_per_ne00) % blocks_per_iter;

    const bool did_not_have_any_data   = kbc0 == kbc0_stop;
    const bool wrote_beginning_of_tile = fastmodulo(kbc0, blocks_per_ne00) == 0;
    const bool did_not_write_last      = fastdiv(kbc0, blocks_per_ne00) == fastdiv(kbc0_stop, blocks_per_ne00) &&
                                         fastmodulo(kbc0_stop, blocks_per_ne00) != 0;
    if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
        return;
    }

    int tmp = fastdiv(kbc0, blocks_per_ne00);
    uint2 tmp2 = fast_div_modulo(tmp, ntj);
    const int jt = int(tmp2.y);
    tmp = int(tmp2.x);
    tmp2 = fast_div_modulo(tmp, nchannels_y);
    const int zt = int(tmp2.y);
    tmp = int(tmp2.x);
    tmp2 = fast_div_modulo(tmp, nsamples_y);
    const int wt = int(tmp2.y);
    const int it = int(tmp2.x);

    if (i > nrows_x - it * I - 1) {
        return;
    }

    int col_low = 0;
    int j_sup   = 0;
    if (!ids_dst) {
        j_sup = min(J, ncols_dst - jt * J);
        dst += (int64_t) wt * stride_sample_dst + (int64_t) zt * stride_channel_dst +
               (int64_t) jt * J * stride_col_dst + it * I;
    } else {
        const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
        col_low = tsj.col_low;
        j_sup   = min(J, tsj.col_high - col_low);
        dst += it * I;
    }

    for (int j_base = 0; j_base < j_sup; j_base += nwarps * 32) {
        float sum[32] = {0.0f};
        bool any_fixup = false;
        int bidx = bidx0 - 1;
        int kbc_stop = kbc0;
        while (true) {
            int kbc = int64_t(bidx) * (ntiles * blocks_per_ne00.z) / stream_k_blocks;
            kbc -= fastmodulo(kbc, blocks_per_ne00) % blocks_per_iter;
            if (kbc == kbc_stop) {
                bidx--;
                kbc_stop = kbc;
                continue;
            }
            any_fixup = true;
            const float * p = tmp_last_tile + size_t(bidx) * (J * I) + i;
            for (int c = 0; c < 32; ++c) {
                const int j = j_base + c * nwarps + int(threadIdx.y);
                if (j >= j_sup) {
                    break;
                }
                sum[c] += p[j * I];
            }
            if (fastmodulo(kbc, blocks_per_ne00) == 0 || fastdiv(kbc, blocks_per_ne00) < fastdiv(kbc0, blocks_per_ne00)) {
                break;
            }
            bidx--;
            kbc_stop = kbc;
        }
        if (any_fixup) {
            for (int c = 0; c < 32; ++c) {
                const int j = j_base + c * nwarps + int(threadIdx.y);
                if (j >= j_sup) {
                    break;
                }
                const int64_t dst_col = ids_dst ? int64_t(ids_dst[col_low + j]) : int64_t(j);
                dst[dst_col * stride_col_dst + i] += sum[c];
            }
        }
    }
}

void ggml_cuda_mmq_launch_stream_k_fixup(
        const int32_t * ids_dst, const ggml_cuda_mm_id_tile_spec * tile_spec, float * dst,
        const float * tmp_last_tile, const uint3 blocks_per_ne00, const int blocks_per_iter,
        const int I, const int J, const int nrows_x, const int ncols_dst, const int stride_col_dst,
        const uint3 nchannels_y, const int stride_channel_dst, const uint3 nsamples_y, const int stride_sample_dst,
        const uint3 ntj, const int ntiles, const int stream_k_blocks, const int nsm, const int warp_size, const int cc,
        const int nwarps_compute, cudaStream_t stream) {
    if (ggml_cuda_mmq_fixup_compact_legacy() || stream_k_blocks >= 46340) {
        const int nwarps_fixup = std::max(1, GGML_CUDA_CC_IS_GCN(cc) ? nwarps_compute : nwarps_compute / 2);
        const dim3 block_nums_fixup(stream_k_blocks, I / warp_size, 1);
        const dim3 block_dims_fixup(warp_size, nwarps_fixup, 1);
        mul_mat_q_stream_k_fixup_legacy<<<block_nums_fixup, block_dims_fixup, 0, stream>>>(
            ids_dst, tile_spec, dst, tmp_last_tile, blocks_per_ne00, blocks_per_iter,
            I, J, nrows_x, ncols_dst, stride_col_dst, nchannels_y, stride_channel_dst,
            nsamples_y, stride_sample_dst, ntj, ntiles, stream_k_blocks);
        return;
    }

    GGML_ASSERT(blocks_per_iter > 0 && (blocks_per_iter & (blocks_per_iter - 1)) == 0);

    const bool compact = ntiles < stream_k_blocks;
    const int nti = (nrows_x + I - 1) / I;
    const int grid_x = compact ? ntiles : stream_k_blocks;
    const int grid_y = nti == 1 ? (nrows_x + warp_size - 1) / warp_size : I / warp_size;
    const int req_fixup_warps = ggml_cuda_mmq_fixup_warps();
    const int nwarps_fixup = req_fixup_warps > 0 ? req_fixup_warps : 4;
    const int eff_J = std::max(1, (!ids_dst && ntj.z == 1) ? std::min(J, ncols_dst) : J);

    const int row_blocks = grid_x * grid_y;
    const int target_blocks = 4 * nsm;
    int cpw = 1;
    while (cpw < 8) {
        const int next_cpw = cpw * 2;
        const int next_gz = (eff_J + nwarps_fixup * next_cpw - 1) / (nwarps_fixup * next_cpw);
        if (row_blocks * next_gz < target_blocks) {
            break;
        }
        cpw = next_cpw;
    }
    const int grid_z = (eff_J + nwarps_fixup * cpw - 1) / (nwarps_fixup * cpw);

    const int total_blocks = ntiles * int(blocks_per_ne00.z);
    const int step_q = total_blocks / stream_k_blocks;
    const int step_r = total_blocks - step_q * stream_k_blocks;
    const bool no_empty_blocks = int64_t(total_blocks) >= int64_t(stream_k_blocks) * blocks_per_iter;

    const uint3 ntiles_fd = init_fastdiv_values(ntiles);
    const uint3 stream_k_blocks_fd = init_fastdiv_values(stream_k_blocks);

    const dim3 block_nums_fixup(grid_x, grid_y, grid_z);
    const dim3 block_dims_fixup(warp_size, nwarps_fixup, 1);

    auto launch = [&](auto kernel) {
        kernel<<<block_nums_fixup, block_dims_fixup, 0, stream>>>(
            ids_dst, tile_spec, dst, tmp_last_tile, blocks_per_ne00, blocks_per_iter - 1,
            I, J, nrows_x, ncols_dst, stride_col_dst, nchannels_y, stride_channel_dst,
            nsamples_y, stride_sample_dst, ntj, ntiles_fd, stream_k_blocks_fd,
            step_q, step_r, no_empty_blocks);
    };

    if (compact) {
        switch (cpw) {
            case 1: launch(mul_mat_q_stream_k_fixup<1, true>); break;
            case 2: launch(mul_mat_q_stream_k_fixup<2, true>); break;
            case 4: launch(mul_mat_q_stream_k_fixup<4, true>); break;
            default: launch(mul_mat_q_stream_k_fixup<8, true>); break;
        }
    } else {
        switch (cpw) {
            case 1: launch(mul_mat_q_stream_k_fixup<1, false>); break;
            case 2: launch(mul_mat_q_stream_k_fixup<2, false>); break;
            case 4: launch(mul_mat_q_stream_k_fixup<4, false>); break;
            default: launch(mul_mat_q_stream_k_fixup<8, false>); break;
        }
    }
}

bool ggml_cuda_mmq_kquant_staged_legacy() {
    static const bool legacy = ggml_env_switch("GGML_CUDA_MMQ_KQUANT_STAGED_LEGACY");
    return legacy;
}

int ggml_cuda_mmq_l2_prefetch() {
    static const int pf = (int) ggml_env_int("GGML_CUDA_MMQ_L2_PF");
    return pf;
}

int64_t ggml_cuda_mmq_moe_ncols() {
    static const int64_t ncols = ggml_env_int("GGML_CUDA_MMQ_MOE_NCOLS");
    return ncols;
}

int64_t ggml_cuda_mmq_dense_ncols() {
    return ggml_env_int("GGML_CUDA_MMQ_DENSE_NCOLS");
}

int ggml_cuda_mmq_stream_k_sm_mult() {
    return (int) ggml_env_int("GGML_CUDA_MMQ_STREAM_K_SM_MULT");
}

int ggml_cuda_mmq_fixup_warps() {
    return (int) ggml_env_int("GGML_CUDA_MMQ_FIXUP_WARPS");
}

// One block: every thread sums the columns of its tiles into their experts and counts its non-empty tiles, then sums
// its experts; the block's first thread takes the next record, if one is left, and writes the launch's totals there.
// The count goes up either way, so the records the log could not hold are known. cols is n_expert ints of dynamic
// shared memory.
static __global__ void mmq_moe_route_kernel(const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, const int ntiles,
                                            const int n_expert, const int J, const uint32_t site,
                                            unsigned int * __restrict__ head,
                                            ggml_cuda_mmq_route_log::record * __restrict__ records, const uint32_t capacity,
                                            unsigned long long * __restrict__ hist) {
    extern __shared__ int cols[];
    __shared__ unsigned int total, used, tiles8, tiles;
    if (threadIdx.x == 0) {
        total  = 0;
        used   = 0;
        tiles8 = 0;
        tiles  = 0;
    }
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        cols[e] = 0;
    }
    __syncthreads();

    unsigned int t = 0;
    for (int k = threadIdx.x; k < ntiles; k += blockDim.x) {
        const ggml_cuda_mm_id_tile_spec ts = tile_spec[k];
        if (ts.col_high > ts.col_low) {
            atomicAdd(&cols[ts.expert], ts.col_high - ts.col_low);
            t++;
        }
    }
    atomicAdd(&tiles, t);
    __syncthreads();

    if (hist != nullptr && site < (uint32_t) ggml_cuda_mmq_route_log::hist_sites) {
        constexpr int bins = ggml_cuda_mmq_route_log::hist_bins;
        unsigned long long * h = hist + (size_t) site*(bins + 1);
        for (int e = threadIdx.x; e < n_expert && e < bins; e += blockDim.x) {
            if (cols[e] > 0) {
                atomicAdd(h + e, (unsigned long long) cols[e]);
            }
        }
        if (threadIdx.x == 0) {
            atomicAdd(h + bins, 1ull);
        }
    }

    unsigned int c = 0, u = 0, t8 = 0;
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        c  += cols[e];
        u  += cols[e] > 0;
        t8 += (cols[e] + 7) / 8;
    }
    atomicAdd(&total, c);
    atomicAdd(&used, u);
    atomicAdd(&tiles8, t8);
    __syncthreads();

    if (threadIdx.x == 0) {
        const unsigned int at = atomicAdd(head, 1u);
        if (at < capacity) {
            records[at] = {site, head[1], total, used, tiles8, tiles, (uint32_t) J};
        }
    }
}

static __global__ void mmq_route_evaluation_kernel(unsigned int * __restrict__ head) {
    head[1]++;
}

void ggml_cuda_mmq_moe_route_record(const ggml_cuda_mm_id_tile_spec * tile_spec, const int ntiles, const int n_expert,
                                    const int J, const uint32_t site, const ggml_cuda_mmq_route_log & log,
                                    cudaStream_t stream) {
    GGML_ASSERT(n_expert*sizeof(int) <= 48*1024);
    mmq_moe_route_kernel<<<1, 256, n_expert*sizeof(int), stream>>>(tile_spec, ntiles, n_expert, J, site, log.head,
                                                                  log.records, log.capacity, log.hist);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mmq_route_evaluation(const ggml_cuda_mmq_route_log & log, cudaStream_t stream) {
    mmq_route_evaluation_kernel<<<1, 1, 0, stream>>>(log.head);
    CUDA_CHECK(cudaGetLastError());
}

// A tile reads in up to J - 1 columns past the data, rounded up to what a block's threads load at once
// (ggml_cuda_mul_mat_q's src1_q8_1_padding): J <= 128 and at most 512 threads bound it for every type and width.
static size_t ggml_cuda_mmq_q8_buffer_size(int64_t ne10_padded, int64_t ne11, int64_t ne12, int64_t ne13) {
    return ne13*ne12*ne11*ne10_padded*sizeof(block_q8_1_mmq)/QK8_1_MMQ +
        128*sizeof(block_q8_1_mmq) + 512*sizeof(int);
}

size_t ggml_cuda_mul_mat_q_q8_size(const ggml_tensor * src0, const ggml_tensor * src1) {
    GGML_ASSERT(src0 && src1 && src1->type == GGML_TYPE_F32);
    return ggml_cuda_mmq_q8_buffer_size(
        GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING), src1->ne[1], src1->ne[2], src1->ne[3]);
}

void ggml_cuda_mul_mat_q_fused_two(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0_a, const ggml_tensor * src0_b, const ggml_tensor * src1,
        ggml_tensor * dst_a, ggml_tensor * dst_b,
        const ggml_tensor * norm_weight, const float * norm_scale) {
    GGML_ASSERT(src0_a && src0_b && src1 && dst_a && dst_b && norm_weight && norm_scale);
    GGML_ASSERT(src0_a->type == src0_b->type && src1->type == GGML_TYPE_F32 &&
                dst_a->type == GGML_TYPE_F32 && dst_b->type == GGML_TYPE_F32);
    GGML_ASSERT(src0_a->ne[0] == src1->ne[0] && src0_b->ne[0] == src1->ne[0]);
    GGML_ASSERT(src0_a->ne[2] == src0_b->ne[2] && src0_a->ne[3] == src0_b->ne[3]);
    GGML_ASSERT(ggml_is_contiguous(src1) && ggml_is_contiguous(norm_weight));
    GGML_ASSERT(norm_weight->type == GGML_TYPE_F32 && norm_weight->ne[0] == src1->ne[0] &&
                ggml_nrows(norm_weight) == 1);

    cudaStream_t stream = ctx.stream();
    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const bool fallback = ggml_cuda_mmq_needs_fallback(src0_a->ne[1]);
    GGML_ASSERT(fallback == ggml_cuda_mmq_needs_fallback(src0_b->ne[1]));

    const int dense_ncols = ggml_cuda_mmq_dense_ncols();
    const int J_best = ggml_cuda_mmq_get_J_best(
        src0_a->type, dense_ncols > 0 ? dense_ncols : ne11, fallback, cc, smpbo, GGML_PREC_Q8,
        nullptr, 0, 0, 1, 0, false, dense_ncols > 0);
    GGML_ASSERT(J_best > 0);

    const size_t nbytes_src1_q8_1 = ggml_cuda_mmq_q8_buffer_size(ne10_padded, ne11, ne12, ne13);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    const int64_t s11 = src1->nb[1] / sizeof(float);
    const int64_t s12_src = src1->nb[2] / sizeof(float);
    const int64_t s13_src = src1->nb[3] / sizeof(float);
    quantize_mmq_q8_1_rms_cuda((const float *) src1->data, (const float *) norm_weight->data,
                               norm_scale, src1_q8_1.get(), src0_a->type,
                               ne10, s11, s12_src, s13_src, ne10_padded, ne11, ne12, ne13, stream);
    CUDA_CHECK(cudaGetLastError());

    const int64_t stride_q_channel = ne11*ne10_padded*sizeof(block_q8_1_mmq)/(QK8_1_MMQ*sizeof(int));
    const int64_t stride_q_sample = ne12*stride_q_channel;
    auto launch_one = [&](const ggml_tensor * src0, ggml_tensor * dst) {
        GGML_ASSERT(src0->type == src0_a->type && src0->ne[0] == ne10);
        const size_t ts0 = ggml_type_size(src0->type);
        mmq_args args = {
            (const char *) src0->data, src0->type, (const int *) src1_q8_1.ptr, nullptr, nullptr, (float *) dst->data,
            nullptr,
            src0->ne[0], src0->ne[1], dst->ne[1], (int64_t)(src0->nb[1]/ts0), ne11, (int64_t)(dst->nb[1]/sizeof(float)),
            src0->ne[2], ne12, (int64_t)(src0->nb[2]/ts0), stride_q_channel, (int64_t)(dst->nb[2]/sizeof(float)),
            src0->ne[3], ne13, (int64_t)(src0->nb[3]/ts0), stride_q_sample, (int64_t)(dst->nb[3]/sizeof(float)),
            (dst->ne[1] + J_best - 1) / J_best, J_best};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, GGML_PREC_Q8);
    };
    launch_one(src0_a, dst_a);
    launch_one(src0_b, dst_b);
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
#if !defined(GGML_USE_HIP)
        case GGML_TYPE_PTQ1_0:
            mmq_supported = turing_mma_available(cc);
            break;
#endif
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

#if !defined(GGML_USE_HIP)
    if (type == GGML_TYPE_PTQ1_0) {
        // the fp16 dequantize + cuBLAS fallback is the source of PTQ1_0's extra error on CUDA, so
        // the MMQ tile path runs at every batch by default; the env var is the A/B knob for
        // deployments that prefer cuBLAS's ~7% at pp512 over the accuracy
        static const int64_t max_batch = [] {
            const char * s = getenv("GGML_CUDA_PTQ1_0_MMQ_MAX_BATCH");
            return s ? (int64_t) atoll(s) : (int64_t) MMQ_PTQ1_0_MAX_BATCH_SIZE;
        }();
        return ne11 <= max_batch;
    }
#endif

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t k,
        const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       dense_ncols = ggml_cuda_mmq_dense_ncols();
    const int       J_best      = ggml_cuda_mmq_get_J_best(
        type, dense_ncols > 0 ? dense_ncols : ncols, fallback, cc, smpbo, prec_src1,
        nullptr, nrows_x, k, nchannels, nsm, true, dense_ncols > 0);
    if (J_best == 0) {
        return false;
    }
    if (J_best == 16 && ggml_cuda_mmq_q8_sm_tiling(type, cc) && ggml_cuda_mmq_q8_fuse_tile(nrows_x, ncols, k, nchannels, nsm)) {
        return true;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}
