#pragma once

#include "common.cuh"
#include "convert.cuh"
#include "vecdotq.cuh"
#include "ggml-attn-mask.h"

#include <cstdint>

#define FATTN_KQ_STRIDE       256
#define HALF_MAX_HALF         __float2half(65504.0f/2) // Use neg. of this instead of -INFINITY to initialize KQ max vals to avoid NaN upon subtraction.
#define SOFTMAX_FTZ_THRESHOLD -20.0f                   // Softmax exp. of values smaller than this are flushed to zero to avoid NaNs.

// log(2) = 0.6931, by adding this to the KQ maximum used for the softmax the numerical range representable
//     by the VKQ accumulators is effectively being shifted up by a factor of 2.
// This reduces issues with numerical overflow but also causes larger values to be flushed to zero.
// However, as the output from FlashAttention will usually be used as an input for a matrix multiplication this should be negligible.
// Still, the value range should be shifted as much as necessary but as little as possible.
// The macro on the following line shifts it by a factor of 2**3=8, as was needed to fix https://github.com/ggml-org/llama.cpp/issues/18606 .
#define FATTN_KQ_MAX_OFFSET (3.0f*0.6931f)

// A materialized row holds one bias per distance. A projected row holds the query's 16 features.
struct fattn_rel_bias_row {
    const float * __restrict__ values;
    const float * __restrict__ weights;

    __device__ __forceinline__ void load_features(float4 (&rv)[4]) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            rv[i] = ((const float4 *) values)[i];
        }
    }

    __device__ __forceinline__ float at(int d, const float4 * __restrict__ rv) const {
        if (!weights) {
            return values[d];
        }
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 w = ((const float4 *) weights)[int64_t(d)*4 + i];
            const float4 r = rv[i];
            sum = fmaf(w.x, r.x, sum);
            sum = fmaf(w.y, r.y, sum);
            sum = fmaf(w.z, r.z, sum);
            sum = fmaf(w.w, r.w, sum);
        }
        return sum;
    }

    __device__ __forceinline__ float operator[](int d) const {
        return at(d, (const float4 *) values);
    }
};

struct fattn_rel_bias {
    const float * values;
    const float * weights;
    int stride;

    __device__ __forceinline__ fattn_rel_bias_row row(int64_t i) const {
        return {values + i*stride, weights};
    }
};

static inline fattn_rel_bias fattn_rel_bias_from(const ggml_tensor * dst) {
    const ggml_tensor * rows = dst->src[6], * weights = dst->src[10];
    return {(const float *) rows->data, weights ? (const float *) weights->data : nullptr, (int) rows->ne[0]};
}

static inline int fattn_rel_bias_extent(const ggml_tensor * dst) {
    return dst->src[10] ? dst->src[10]->ne[1] : dst->src[6]->ne[0];
}

// Relative position bias (ggml_flash_attn_ext_add_rel_pos): the logit of Q row i of head h at KV cell j gets
// table[d, h, i, seq] with d = q_pos[i, seq] - kv_pos[j, seq % ne81]. The out-of-range bias is the sentinel or zero.
struct fattn_rel_pos {
    const float   * weights = nullptr;
    const float   * table = nullptr; // nullptr: no bias
    const int32_t * q_pos = nullptr;
    const int32_t * kv_pos = nullptr;
    const char    * hot_kv = nullptr;
    const int32_t * hot_map = nullptr;
    size_t hot_nb1 = 0;
    size_t hot_nb2 = 0;
    size_t hot_nb3 = 0;
    int32_t extent = 0;
    int32_t sink_stride = 0;         // query-specific sinks, in floats per row
    int32_t s_head = 0;              // table strides in floats
    int32_t s_row = 0;
    int64_t s_seq = 0;
    int32_t s_q_pos = 0;             // q_pos stride of a sequence
    int32_t s_kv_pos = 0;            // kv_pos stride of a sequence
    int32_t ne81 = 1;                // kv_pos sequences
    bool shift_sinks = false;
};

static inline bool ggml_cuda_fattn_shift_query_sinks() {
    static const bool native = ggml_env_switch("GGML_CUDA_FATTN_NATIVE_SINKS");
    return !native;
}

// The bias of one Q head of one sequence: rows and cells index it as they index the mask.
struct fattn_rel_pos_head {
    const float   * weights = nullptr;
    const float   * table = nullptr;
    const float   * shift = nullptr;
    const int32_t * q_pos = nullptr;
    const int32_t * kv_pos = nullptr;
    const char    * hot_kv = nullptr;
    const int32_t * hot_map = nullptr;
    size_t hot_nb1 = 0;
    int32_t extent = 0;
    int32_t sink_stride = 0;
    int32_t s_row = 0;

    __device__ __forceinline__ float operator()(const int row, const int cell) const {
        const int32_t q = q_pos[row], k = kv_pos[cell];
        const uint32_t d = uint32_t(q) - uint32_t(k);
        const fattn_rel_bias_row entries = {table + int64_t(row)*s_row, weights};
        return q >= k && d < uint32_t(extent) ? entries[d] : (sink_stride ? 0.0f : entries[extent]);
    }
};

static __device__ __forceinline__ fattn_rel_pos_head fattn_rel_pos_at(const fattn_rel_pos & rel, const int head, const int sequence) {
    fattn_rel_pos_head r;
    if (rel.table) {
        r.weights = rel.weights;
        r.table  = rel.table + sequence*rel.s_seq + int64_t(head)*rel.s_head;
        r.q_pos  = rel.q_pos + int64_t(sequence)*rel.s_q_pos;
        r.kv_pos = rel.kv_pos + int64_t(sequence % rel.ne81)*rel.s_kv_pos;
        r.extent = rel.extent;
        r.sink_stride = rel.sink_stride;
        r.s_row  = rel.s_row;
    }
    return r;
}

typedef void (* fattn_kernel_t)(
        const char * __restrict__ Q,
        const char * __restrict__ K,
        const char * __restrict__ V,
        const char * __restrict__ mask,
        const char * __restrict__ sinks,
        const int  * __restrict__ KV_max,
        const int  * __restrict__ KV_live, // the live KV steps (flash_attn_mask_to_KV_live), read by the mma kernel only
        const int  * __restrict__ KV_rows,
        float      * __restrict__ dst,
        float2     * __restrict__ dst_meta,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int64_t nb32, const int64_t nb33,
        const int32_t mask_packed,
        const fattn_rel_pos rel);

// The mask is f16 additive values or bit-packed (GGML_TYPE_I16: 16 KV cells per 16-bit word, LSB first, bit set = attend).
// A row is nb31 bytes in both layouts, so a row stride in halves is the row stride in words.
static __device__ __forceinline__ float fattn_mask_value(const half * mask, const bool packed, const int64_t row_off, const int i) {
    if (packed) {
        const uint16_t w = ((const uint16_t *) mask)[row_off + (i >> 4)];
        return (w >> (i & 15)) & 1 ? 0.0f : -INFINITY;
    }
    return __half2float(mask[row_off + i]);
}

typedef float (*vec_dot_KQ_t)(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8 , const void * __restrict__ Q_ds);

struct ggml_cuda_flash_attn_ext_f16_extra_data {
    uintptr_t K;
    uintptr_t V;
    uintptr_t end;
};

static inline ggml_cuda_flash_attn_ext_f16_extra_data ggml_cuda_flash_attn_ext_get_f16_extra_data(
        const ggml_tensor * dst, const bool need_f16_K, const bool need_f16_V) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT || dst->op == GGML_OP_FLASH_ATTN_EXT_SPARSE);

    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    ggml_cuda_flash_attn_ext_f16_extra_data data = {};
    data.end = (uintptr_t) dst->data + ggml_nbytes(dst);

    if (need_f16_K && K->type != GGML_TYPE_F16) {
        data.end = GGML_PAD(data.end, 128);
        data.K   = data.end;
        data.end += ggml_nelements(K)*ggml_type_size(GGML_TYPE_F16);
    }

    if (need_f16_V && V->type != GGML_TYPE_F16) {
        if (V_is_K_view) {
            data.V = data.K;
        } else {
            data.end = GGML_PAD(data.end, 128);
            data.V   = data.end;
            data.end += ggml_nelements(V)*ggml_type_size(GGML_TYPE_F16);
        }
    }

    return data;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_f16(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8 , const void * __restrict__ Q_ds_v) {

    const half2 * K_h2 = (const half2 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
        __align__(16) half2 tmp[cpy_ne];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_h2 + k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
#ifdef V_DOT2_F32_F16_AVAILABLE
            ggml_cuda_mad(sum,                tmp[k_KQ_1] , ((const half2  *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#else
            ggml_cuda_mad(sum, __half22float2(tmp[k_KQ_1]), ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_bf16(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8 , const void * __restrict__ Q_ds_v) {

    const nv_bfloat162 * K_bf16 = (const nv_bfloat162 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
        __align__(16) nv_bfloat162 tmp[cpy_ne];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_bf16 + k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
#ifdef V_DOT2_F32_F16_AVAILABLE
            // FIXME replace macros in vector FA kernel with templating and use FP32 for BF16
            ggml_cuda_mad(sum, ggml_cuda_cast<float2>(tmp[k_KQ_1]), __half22float2(((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]));
#else
            ggml_cuda_mad(sum, ggml_cuda_cast<float2>(tmp[k_KQ_1]), ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_f8_e4m3(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const uint8_t * K_f8 = (const uint8_t *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D; k_KQ_0 += nthreads*4) {
        uint8_t tmp[4];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_f8 + k_KQ_0 + (threadIdx.x % nthreads)*4);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < 4; ++k_KQ_1) {
            const float k = ggml_cuda_f8_e4m3_to_fp32(tmp[k_KQ_1]);
#ifdef V_DOT2_F32_F16_AVAILABLE
            sum += k * __half2float(((const half *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#else
            sum += k * ((const float *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q4_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q4_0 * K_q4_0 = (const block_q4_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI4_0;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_q4_0[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];
        sum += __half2float(K_q4_0[ib].d) * (sumi*Q_ds.x - (8/QI8_1)*Q_ds.y);
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q4_1(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q4_1 * K_q4_1 = (const block_q4_1 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI4_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int)>(&v, K_q4_1[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 K_dm = __half22float2(K_q4_1[ib].dm);
        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += K_dm.x*Q_ds.x*sumi + K_dm.y*Q_ds.y/QI8_1;
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q5_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q5_0 * K_q5_0 = (const block_q5_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI5_0;
        const int iqs8  = k_KQ %  QI8_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_q5_0[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;

        {
            int vh;
            ggml_cuda_memcpy_1<sizeof(int), 2>(&vh, K_q5_0[ib].qh);
            vh >>= iqs8 * QI5_0;

            v |= (vh <<  4) & 0x00000010; // 0 ->  4
            v |= (vh << 11) & 0x00001000; // 1 -> 12
            v |= (vh << 18) & 0x00100000; // 2 -> 20
            v |= (vh << 25) & 0x10000000; // 3 -> 28
        }

        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += __half2float(K_q5_0[ib].d) * (sumi*Q_ds.x - (16/QI8_1)*Q_ds.y);
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q5_1(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q5_1 * K_q5_1 = (const block_q5_1 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI5_1;
        const int iqs8  = k_KQ %  QI8_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int)>(&v, K_q5_1[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;

        {
            int vh;
            ggml_cuda_memcpy_1<sizeof(int)>(&vh, K_q5_1[ib].qh);
            vh >>= iqs8 * QI5_0;

            v |= (vh <<  4) & 0x00000010; // 0 ->  4
            v |= (vh << 11) & 0x00001000; // 1 -> 12
            v |= (vh << 18) & 0x00100000; // 2 -> 20
            v |= (vh << 25) & 0x10000000; // 3 -> 28
        }

        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 K_dm = __half22float2(K_q5_1[ib].dm);
        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += K_dm.x*Q_ds.x*sumi + K_dm.y*Q_ds.y/QI8_1;
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q8_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q8_0 * K_q8_0 = (const block_q8_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib  = k_KQ / QI8_0;
        const int iqs = k_KQ % QI8_0;

        int v;
        ggml_cuda_memcpy_1<sizeof(v), 2>(&v, K_q8_0[ib].qs + 4*iqs);

        const float2 * Q_ds = (const float2 *) Q_ds_v;
        const float Q_d = Q_ds[k_KQ_0/nthreads].x;

        sum += vec_dot_q8_0_q8_1_impl<float, 1>(&v, &Q_q8[k_KQ_0/nthreads], K_q8_0[ib].d, Q_d);
    }

    return sum;
}

template <typename Tds, int ni>
static __device__ __forceinline__ void quantize_q8_1_to_shared(
    const float * __restrict__ x, const float scale, int * __restrict__ yq32, void * __restrict__ yds) {

    float vals[sizeof(int)] = {0.0f};
#pragma unroll
    for (int l = 0; l < int(sizeof(int)); ++l) {
        vals[l] = (ni == WARP_SIZE || threadIdx.x < ni) ? scale * x[4*threadIdx.x + l] : 0.0f;
    }

    float amax = fabsf(vals[0]);
    float sum  = vals[0];
#pragma unroll
    for (int l = 1; l < int(sizeof(int)); ++l) {
        amax = fmaxf(amax, fabsf(vals[l]));
        sum += vals[l];
    }
#pragma unroll
    for (int mask = QI8_1/2; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, mask, 32));
        sum +=             ggml_cuda_shfl_xor(sum,  mask, 32);
    }

    const float d = amax / 127;
    int q32 = 0;
    int8_t * q8 = (int8_t *) &q32;

    if (d != 0.0f) {
#pragma unroll
        for (int l = 0; l < int(sizeof(int)); ++l) {
            q8[l] = roundf(vals[l] / d);
        }
    }

    yq32[threadIdx.x] = q32;
    if (threadIdx.x % QI8_1 == 0 && (ni == WARP_SIZE || threadIdx.x < ni)) {
        if (std::is_same<Tds, half2>::value) {
            ((half2  *) yds)[threadIdx.x/QI8_1] =  make_half2(d, sum);
        } else {
            ((float2 *) yds)[threadIdx.x/QI8_1] = make_float2(d, sum);
        }
    }
}

typedef void (*dequantize_V_t)(const void *, void *, const int64_t);

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_f16(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    if constexpr (std::is_same_v<T, half>) {
        ggml_cuda_memcpy_1<ne*sizeof(half)>(dst, (const half *) vx + i0);
    } else if constexpr (std::is_same_v<T, float>) {
        static_assert(ne % 2 == 0, "bad ne");
        __align__(16) half2 tmp[ne/2];
        ggml_cuda_memcpy_1<ne*sizeof(half)>(tmp, (const half *) vx + i0);
        float2 * dst_f2 = (float2 *) dst;
#pragma unroll
        for (int l = 0; l < ne/2; ++l) {
            dst_f2[l] = __half22float2(tmp[l]);
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_bf16(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    static_assert(std::is_same_v<T, float>, "BF16 V dequantization only supports float output");
    static_assert(ne % 2 == 0, "bad ne");
    __align__(16) nv_bfloat162 tmp[ne/2];
    ggml_cuda_memcpy_1<ne*sizeof(nv_bfloat16)>(tmp, (const nv_bfloat16 *) vx + i0);
    float2 * dst_f2 = (float2 *) dst;
#pragma unroll
    for (int l = 0; l < ne/2; ++l) {
        dst_f2[l] = ggml_cuda_cast<float2>(tmp[l]);
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_f8_e4m3(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    static_assert(ne == 2 || ne == 4, "bad ne");
    static_assert(std::is_same_v<T, half> || std::is_same_v<T, float>, "unsupported type");
    ggml_fp8_e4m3_t tmp[ne];
    ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, (const ggml_fp8_e4m3_t *) vx + i0);

#pragma unroll
    for (int l = 0; l < ne; ++l) {
        ((T *) dst)[l] = ggml_cuda_cast<T>(tmp[l]);
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q4_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q4_0 * x = (const block_q4_0 *) vx;

    const int64_t ib    =  i0          /  QK4_0;
    const int     iqs   =  i0          % (QK4_0/2);
    const int     shift = (i0 % QK4_0) / (QK4_0/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs);
#if defined(GGML_USE_HIP)
    // Keep this VMEM read close to its packed-byte dequantization. Hoisting it too far
    // increases VGPR pressure substantially in some FlashAttention vector kernels.
    __builtin_amdgcn_sched_group_barrier(0x20, 1, 0);
#endif // defined(GGML_USE_HIP)
    q >>= 4*shift;
    q &= 0x0F0F0F0F;
    q = __vsub4(q, 0x08080808);

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * q8[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q4_1(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q4_1 * x = (const block_q4_1 *) vx;

    const int64_t ib    =  i0          /  QK4_1;
    const int     iqs   =  i0          % (QK4_1/2);
    const int     shift = (i0 % QK4_1) / (QK4_1/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float2 dm = __half22float2(x[ib].dm);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = dm.x * q8[l] + dm.y;
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q5_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q5_0 * x = (const block_q5_0 *) vx;

    const int64_t ib    =  i0          /  QK5_0;
    const int     idq   =  i0          %  QK5_0;
    const int     iqs   =  i0          % (QK5_0/2);
    const int     shift = (i0 % QK5_0) / (QK5_0/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    {
        int qh;
        ggml_cuda_memcpy_1<ne, 2>(&qh, x[ib].qh);
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            q |= ((qh >> (idq + l)) & 0x00000001) << (8*l + 4);
        }
    }

    q = __vsub4(q, 0x10101010);

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * q8[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q5_1(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q5_1 * x = (const block_q5_1 *) vx;

    const int64_t ib    =  i0          /  QK5_1;
    const int     idq   =  i0          %  QK5_1;
    const int     iqs   =  i0          % (QK5_1/2);
    const int     shift = (i0 % QK5_1) / (QK5_1/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    {
        int qh;
        ggml_cuda_memcpy_1<ne>(&qh, x[ib].qh);
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            q |= ((qh >> (idq + l)) & 0x00000001) << (8*l + 4);
        }
    }

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float2 dm = __half22float2(x[ib].dm);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = dm.x * q8[l] + dm.y;
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q8_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q8_0 * x = (const block_q8_0 *) vx;

    const int64_t ib  = i0 / QK8_0;
    const int     iqs = i0 % QK8_0;

    static_assert(ne % 2 == 0, "bad ne");
    int8_t qs[ne];
    ggml_cuda_memcpy_1<ne, 2>(qs, x[ib].qs + iqs);

    if constexpr (std::is_same<T, half>::value) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(qs[l0 + 0], qs[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same<T, float>::value) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * qs[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <ggml_type type_K, int D, int nthreads>
constexpr __device__ vec_dot_KQ_t get_vec_dot_KQ() {
    if constexpr (type_K == GGML_TYPE_F16) {
        return vec_dot_fattn_vec_KQ_f16<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_0) {
        return vec_dot_fattn_vec_KQ_q4_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_1) {
        return vec_dot_fattn_vec_KQ_q4_1<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q5_0) {
        return vec_dot_fattn_vec_KQ_q5_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q5_1) {
        return vec_dot_fattn_vec_KQ_q5_1<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q8_0) {
        return vec_dot_fattn_vec_KQ_q8_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_BF16) {
        return vec_dot_fattn_vec_KQ_bf16<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_F8_E4M3) {
        return vec_dot_fattn_vec_KQ_f8_e4m3<D, nthreads>;
    } else {
        static_assert(type_K == -1, "bad type");
        return nullptr;
    }
}

template <ggml_type type_V, typename T, int ne>
constexpr __device__ dequantize_V_t get_dequantize_V() {
    if constexpr (type_V == GGML_TYPE_F16) {
        return dequantize_V_f16<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_0) {
        return dequantize_V_q4_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_1) {
        return dequantize_V_q4_1<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q5_0) {
        return dequantize_V_q5_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q5_1) {
        return dequantize_V_q5_1<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q8_0) {
        return dequantize_V_q8_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_BF16) {
        return dequantize_V_bf16<float, ne>;
    } else if constexpr (type_V == GGML_TYPE_F8_E4M3) {
        return dequantize_V_f8_e4m3<T, ne>;
    } else {
        static_assert(type_V == -1, "bad type");
        return nullptr;
    }
}

// f16 mask: s31/s33 in half2, every thread reads 2 cells; packed mask: s31/s33 in 16-bit words, threads < FATTN_KQ_STRIDE/16 read one word (16 cells) each
// Per (sequence, Q tile), n = gridDim.y*gridDim.x values each: KV_max, the upper edge of the last FATTN_KQ_STRIDE tile
// with a non-masked value, in KV_max_ptr[0, n); KV_min, the lower edge of the first one, in KV_max_ptr[n, 2n).
// Mask rows at or past nrows (the last Q tile's padding) count as masked.
// scan_range == false: KV_max by a cooperative backward scan, one tile per pass; KV_min = 0.
// scan_range == true: one tile per thread, blockDim.x tiles per pass, forward to KV_min then backward to KV_max. For
//     few Q rows on a large KV cache, where the masked tiles can be most of it: with --kv-unified, n_kv spans every
//     sequence's cells, and one sequence's cells can sit before or after another's.
template <int ncols1, bool packed, bool scan_range>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_to_KV_max(
        const void * mask_ptr, int * KV_max_ptr, const int ne30, const int nrows, const int ne33, const int64_t s31, const int64_t s33) {
    const half2    * GGML_CUDA_RESTRICT mask   = (const half2    *) mask_ptr;
    const uint16_t * GGML_CUDA_RESTRICT maskw  = (const uint16_t *) mask_ptr;
    int            * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;
    const int ncols1_v = min(ncols1, nrows - jt*ncols1); // mask rows of this Q tile

    mask  += (sequence % ne33)*s33 + jt*ncols1*s31;
    maskw += (sequence % ne33)*s33 + jt*ncols1*s31;

    int * KV_min = KV_max + ne31*gridDim.y;

    if constexpr (scan_range) {
        static_assert(FATTN_KQ_STRIDE % 128 == 0, "a tile's mask row is read in 16-byte vectors");
        // A tile's mask row is read in 16-byte vectors, loaded together and tested once per group (the launch checks the
        // alignment): packed, 16 cells per 16-bit word, a cell live when its bit is set; f16, a cell live when it is not
        // +-inf, i.e. a 32-bit word of two cells is fully masked when (word & 0x7FFF7FFF) == 0x7C007C00.
        const auto tile_live = [&](const int t) {
            for (int j = 0; j < ncols1_v; ++j) {
                if constexpr (packed) {
                    const uint4 * w = (const uint4 *) (maskw + j*s31 + t*(FATTN_KQ_STRIDE/16));
                    uint32_t live = 0;
#pragma unroll
                    for (int i = 0; i < FATTN_KQ_STRIDE/128; ++i) {
                        const uint4 v = w[i];
                        live |= v.x | v.y | v.z | v.w;
                    }
                    if (live) {
                        return true;
                    }
                } else {
                    const uint4 * m = (const uint4 *) (mask + j*s31 + t*(FATTN_KQ_STRIDE/2));
                    constexpr int group = 16;
                    for (int i0 = 0; i0 < FATTN_KQ_STRIDE/8; i0 += group) {
                        uint32_t live = 0;
#pragma unroll
                        for (int i = 0; i < group; ++i) {
                            const uint4 v = m[i0 + i];
                            live |= ((v.x & 0x7FFF7FFF) ^ 0x7C007C00) | ((v.y & 0x7FFF7FFF) ^ 0x7C007C00) |
                                    ((v.z & 0x7FFF7FFF) ^ 0x7C007C00) | ((v.w & 0x7FFF7FFF) ^ 0x7C007C00);
                        }
                        if (live) {
                            return true;
                        }
                    }
                }
            }
            return false;
        };

        __shared__ int found;
        ggml_cuda_pdl_sync();

        int t_min = INT_MAX;
        for (int t0 = 0; t0 < ne30; t0 += blockDim.x) {
            if (tid == 0) {
                found = INT_MAX;
            }
            __syncthreads();
            const int t = t0 + tid;
            if (t < ne30 && tile_live(t)) {
                atomicMin(&found, t);
            }
            __syncthreads();
            t_min = found;
            __syncthreads();
            if (t_min != INT_MAX) {
                break;
            }
        }

        // t_min is live, so when there is one the backward scan ends at or above it.
        int t_max = -1;
        for (int t1 = ne30 - 1; t_min != INT_MAX && t1 >= t_min; t1 -= blockDim.x) {
            if (tid == 0) {
                found = -1;
            }
            __syncthreads();
            const int t = t1 - tid;
            if (t >= t_min && tile_live(t)) {
                atomicMax(&found, t);
            }
            __syncthreads();
            t_max = found;
            __syncthreads();
            if (t_max >= 0) {
                break;
            }
        }

        if (tid == 0) {
            KV_min[sequence*ne31 + jt] = t_min == INT_MAX ? 0 : t_min*FATTN_KQ_STRIDE;
            KV_max[sequence*ne31 + jt] = (t_max + 1)*FATTN_KQ_STRIDE;
        }
        return;
    }

    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 1;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    int KV_max_sj = (ne30 - 1) * FATTN_KQ_STRIDE;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        int all_inf = 1;

#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
            if (j >= ncols1_v) {
                break;
            }
            if constexpr (packed) {
                if (tid < FATTN_KQ_STRIDE/16) {
                    all_inf = all_inf && int(maskw[j*s31 + KV_max_sj/16 + tid] == 0);
                }
            } else {
                const float2 tmp = __half22float2(mask[j*s31 + KV_max_sj/2 + tid]);
                all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
            }
        }

        all_inf = warp_reduce_all(all_inf);
        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = all_inf;
        }
        __syncthreads();
        all_inf = buf_iw[tid % WARP_SIZE];
        __syncthreads();
        all_inf = warp_reduce_all(all_inf);

        if (!all_inf) {
            break;
        }
    }

    // If the break in the loop was not triggered, KV_max_sj is now -FATTN_KQ_STRIDE.
    // If the break was triggered it's the lower edge of the tile with the first non-masked values.
    // In either case, walk back the decrementation by FATTN_KQ_STRIDE.
    KV_max_sj += FATTN_KQ_STRIDE;

    if (threadIdx.x != 0) {
        return;
    }

    KV_max[sequence*ne31 + jt] = KV_max_sj;
    KV_min[sequence*ne31 + jt] = 0;
}

// The sparse mode (ggml_flash_attn_ext_set_n_kv_max): each f16 mask row's finite entries as ascending cell indices, n_kv_max
// a row (sequence, then row, of mask->ne[1] rows), -1 past the row's count, and if counts is set the counts, one a row in
// the same order. Defined in fattn.cu.
void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_kv_max, cudaStream_t stream);

// A q8_0 K read by a sparse launch: only the cells the indices name (ggml_cuda_flash_attn_ext_compact_mask's lists for
// `n_tokens` rows of `n_seq` sequences, `ne31` mask rows a sequence) and cell 0, which a slot with no cell reads,
// dequantized into `K_f16` at their own cell positions ([ne0, ne1, 1, n_seq] dense, K's f16 copy but for every cell the
// launch never reads), the f16 values the whole K's conversion gives. nb11 and nb13 are K's byte strides. Defined in fattn.cu.
void ggml_cuda_flash_attn_ext_gather_k_q8_0(
        const char * K, size_t nb11, size_t nb13, int64_t ne0, int64_t ne1, half * K_f16, const int32_t * indices,
        int32_t n_kv_max, int64_t ne31, int64_t n_tokens, int64_t n_seq, cudaStream_t stream);

// KV_live, the live KV steps of the mma kernel (nbatch_fa cells each) for n = Q tiles x sequences:
// [0, n) live steps per (sequence, Q tile), at least 1 | [n] blocks done | [n+1, 2n+1) its first live step within its sequence |
// [ne03] live steps per sequence | [ne03 + 1] a sequence's first unit of work (its steps times its output tiles per Q tile), then the total |
// n*nwords words, a bit per step.
static __host__ __device__ int fattn_kv_live_size(const int n, const int ne03, const int iter_k) {
    return 2*n + 1 + 2*ne03 + 1 + n*((iter_k + 31)/32);
}

struct fattn_kv_live {
    const int      * n_steps;
    const int      * step0;
    const int      * seq_steps;
    const int      * seq_start;
    const uint32_t * bits;
    int iter_j;
    int ne03;
    int nwords;
};

static __device__ __forceinline__ fattn_kv_live fattn_kv_live_view(const int * KV_live, const int iter_j, const int ne03, const int iter_k) {
    fattn_kv_live live = {};
    if (KV_live) {
        const int n = iter_j*ne03;
        live.n_steps   = KV_live;
        live.step0     = KV_live + n + 1;
        live.seq_steps = live.step0 + n;
        live.seq_start = live.seq_steps + ne03;
        live.bits      = (const uint32_t *) (live.seq_start + ne03 + 1);
        live.iter_j    = iter_j;
        live.ne03      = ne03;
        live.nwords    = (iter_k + 31)/32;
    }
    return live;
}

// The output tile of unit of work w in the live mode's stream-k order (the kernel's tile order, a tile being its live steps).
struct fattn_kv_live_tile {
    int sequence;
    int zt; // z_KV*iter_z_gqa + zt_gqa
    int jt;
    int start;
    int n;
};

static __device__ __forceinline__ fattn_kv_live_tile fattn_kv_live_find(const fattn_kv_live & live, const int w) {
    fattn_kv_live_tile tile;
    tile.sequence = 0;
    while (tile.sequence + 1 < live.ne03 && live.seq_start[tile.sequence + 1] <= w) {
        tile.sequence++;
    }
    const int r     = w - live.seq_start[tile.sequence];
    const int steps = live.seq_steps[tile.sequence];
    tile.zt         = r / steps;
    const int r_seq = r - tile.zt*steps;

    const int * step0 = live.step0 + tile.sequence*live.iter_j;
    int lo = 0;
    int hi = live.iter_j - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1)/2;
        if (step0[mid] <= r_seq) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    tile.jt    = lo;
    tile.start = w - (r_seq - step0[lo]);
    tile.n     = live.n_steps[tile.sequence*live.iter_j + lo];
    return tile;
}

// The step of the i-th live bit of bits[0, nwords), found by a whole warp.
template <int warp_size>
static __device__ __forceinline__ int fattn_kv_live_select(const uint32_t * bits, const int nwords, const int i) {
    const int lane = threadIdx.x % warp_size;
    int base = 0;
    for (int w0 = 0; w0 < nwords; w0 += warp_size) {
        const uint32_t word  = w0 + lane < nwords ? bits[w0 + lane] : 0u;
        const int      incl  = warp_prefix_inclusive_sum<int, warp_size>(__popc(word));
        const int      total = __shfl_sync(0xFFFFFFFF, incl, warp_size - 1, warp_size);
        if (base + total > i) {
            const int src = warp_reduce_sum<warp_size>(int(base + incl <= i)); // the lane whose word holds bit i
            uint32_t  sel = __shfl_sync(0xFFFFFFFF, word, src, warp_size);
            for (int k = i - base - (__shfl_sync(0xFFFFFFFF, incl, src, warp_size) - __popc(sel)); k > 0; --k) {
                sel &= sel - 1;
            }
            return (w0 + src)*32 + __ffs(sel) - 1;
        }
        base += total;
    }
    return 0;
}

// The next live step after kb, which must exist.
static __device__ __forceinline__ int fattn_kv_live_next(const uint32_t * bits, const int kb) {
    int      w    = (kb + 1)/32;
    uint32_t word = bits[w] & (0xFFFFFFFFu << ((kb + 1) % 32));
    while (word == 0) {
        word = bits[++w];
    }
    return w*32 + __ffs(word) - 1;
}

#define FATTN_KV_LIVE_THREADS 256

// KV_live for the mma kernel: per (sequence, Q tile) a bit per nbatch_fa KV cells, set when a row of the tile has a live cell
// there, and the sums its stream-k partition splits the live steps by, written by the last block to finish. n_steps and the
// blocks-done count must be zero.
template <int ncols1, bool packed, int nbatch_fa>
__launch_bounds__(FATTN_KV_LIVE_THREADS, 1)
static __global__ void flash_attn_mask_to_KV_live(
        const void * mask_ptr, int * KV_live, const int iter_k, const int nrows, const int ne33, const int64_t s31, const int64_t s33,
        const int ntiles_per_q_tile) {
    const half2    * GGML_CUDA_RESTRICT mask  = (const half2    *) mask_ptr;
    const uint16_t * GGML_CUDA_RESTRICT maskw = (const uint16_t *) mask_ptr;

    const int iter_j   = gridDim.y;
    const int ne03     = gridDim.z;
    const int n        = iter_j*ne03;
    const int nwords   = (iter_k + 31)/32;
    const int jt       = blockIdx.y;
    const int sequence = blockIdx.z;
    const int tid      = threadIdx.x;
    const int t        = blockIdx.x*FATTN_KV_LIVE_THREADS + tid; // the step this thread tests
    const int ncols1_v = min(ncols1, nrows - jt*ncols1);

    int      * n_steps   = KV_live;
    int      * done      = KV_live + n;
    int      * step0     = KV_live + n + 1;
    int      * seq_steps = step0 + n;
    int      * seq_start = seq_steps + ne03;
    uint32_t * bits      = (uint32_t *) (seq_start + ne03 + 1);

    mask  += (sequence % ne33)*s33 + jt*ncols1*s31;
    maskw += (sequence % ne33)*s33 + jt*ncols1*s31;

    __shared__ uint32_t words[FATTN_KV_LIVE_THREADS/32];
    __shared__ int      warp_sums[FATTN_KV_LIVE_THREADS/WARP_SIZE];
    __shared__ bool     last;
    if (tid < FATTN_KV_LIVE_THREADS/32) {
        words[tid] = 0;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    bool live = false;
    for (int j = 0; t < iter_k && j < ncols1_v && !live; ++j) {
        if constexpr (packed) {
            if constexpr (nbatch_fa == 32) {
                live = *(const uint32_t *) (maskw + j*s31 + 2*t) != 0;
            } else {
                const uint2 v = *(const uint2 *) (maskw + j*s31 + 4*t);
                live = (v.x | v.y) != 0;
            }
        } else {
            const uint4 * m = (const uint4 *) (mask + j*s31 + t*(nbatch_fa/2));
            uint32_t any = 0;
#pragma unroll
            for (int i = 0; i < nbatch_fa/8; ++i) {
                const uint4 v = m[i];
                any |= ((v.x & 0x7FFF7FFF) ^ 0x7C007C00) | ((v.y & 0x7FFF7FFF) ^ 0x7C007C00) |
                       ((v.z & 0x7FFF7FFF) ^ 0x7C007C00) | ((v.w & 0x7FFF7FFF) ^ 0x7C007C00);
            }
            live = any != 0;
        }
    }
    if (live) {
        atomicOr(&words[tid/32], 1u << (tid % 32));
    }
    __syncthreads();

    const int w = blockIdx.x*(FATTN_KV_LIVE_THREADS/32) + tid;
    if (tid < FATTN_KV_LIVE_THREADS/32 && w < nwords) {
        bits[(sequence*iter_j + jt)*nwords + w] = words[tid];
        if (words[tid] != 0) {
            atomicAdd(n_steps + sequence*iter_j + jt, __popc(words[tid]));
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        last = atomicAdd(done, 1) == int(gridDim.x*gridDim.y*gridDim.z) - 1;
    }
    __syncthreads();
    if (!last) {
        return;
    }
    __threadfence();

    int total = 0;
    for (int s = 0; s < ne03; ++s) {
        int carry = 0;
        for (int j0 = 0; j0 < iter_j; j0 += FATTN_KV_LIVE_THREADS) {
            const int j = j0 + tid;
            int v = 0;
            if (j < iter_j) {
                v = ((volatile int *) n_steps)[s*iter_j + j];
                if (v == 0) { // no live cell: step 0 as a masked iteration, as KV_max = 0 gives
                    v = 1;
                    n_steps[s*iter_j + j] = 1;
                    bits[(s*iter_j + j)*nwords] = 1;
                }
            }
            const int incl = warp_prefix_inclusive_sum<int, WARP_SIZE>(v);
            if (tid % WARP_SIZE == WARP_SIZE - 1) {
                warp_sums[tid/WARP_SIZE] = incl;
            }
            __syncthreads();
            int before = carry;
            int chunk  = 0;
            for (int k = 0; k < FATTN_KV_LIVE_THREADS/WARP_SIZE; ++k) {
                before += k < tid/WARP_SIZE ? warp_sums[k] : 0;
                chunk  += warp_sums[k];
            }
            if (j < iter_j) {
                step0[s*iter_j + j] = before + incl - v;
            }
            __syncthreads();
            carry += chunk;
        }
        if (tid == 0) {
            seq_steps[s] = carry;
            seq_start[s] = total;
        }
        total += carry*ntiles_per_q_tile;
    }
    if (tid == 0) {
        seq_start[ne03] = total;
    }
}

// A stream-k tile's fold: the partial results of blocks b_last - 1 down to b_first, onto the one of block b_last (dst_val,
// max_val, rowsum), the order and the formulas every fixup kernel used, so the bits are theirs. data: the blocks' partial
// results (block b's column jc at b*ncols*D + jc*D); meta: their KQ max and rowsum (at b*ncols + jc); skip(b): the block did
// no work on this tile. Each of the next FATTN_FIXUP_CHUNK blocks' loads goes out before the current ones fold, so a fold
// waits on its fmaxf and its FMAs, not on a load per block: with one load per block in turn, a decode token's fixup at
// 65,536 cells took 6.9 us (ncu, RTX 5080, 42 blocks a tile), folded 8 ahead 5.9 us at 63.
#define FATTN_FIXUP_CHUNK 8

template <int D, int ncols, typename skip_t>
static __device__ __forceinline__ void flash_attn_fixup_fold(
        float & dst_val, float & max_val, float & rowsum, const float * __restrict__ data, const float2 * __restrict__ meta,
        const int jc, const int tid, const int b_first, const int b_last, const skip_t & skip) {
    constexpr int C = FATTN_FIXUP_CHUNK;

    float  add[2][C];
    float2 mk[2][C];
    const auto load = [&](const int buf, const int b0) {
#pragma unroll
        for (int k = 0; k < C; ++k) {
            const int b = b0 - k;
            if (b >= b_first) {
                add[buf][k] = data[b*ncols*D + jc*D + tid];
                mk[buf][k]  = meta[b*ncols + jc];
            }
        }
    };
    const auto fold = [&](const int buf, const int b0) {
#pragma unroll
        for (int k = 0; k < C; ++k) {
            const int b = b0 - k;
            if (b < b_first || skip(b)) {
                continue;
            }
            const float2 tmp = mk[buf][k];

            const float max_val_new = fmaxf(max_val, tmp.x);

            const float diff_val = max_val - max_val_new;
            const float diff_add = tmp.x   - max_val_new;

            const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
            const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

            dst_val = scale_val*dst_val + scale_add*add[buf][k];
            rowsum  = scale_val*rowsum  + scale_add*tmp.y;

            max_val = max_val_new;
        }
    };

    int b0 = b_last - 1;
    load(0, b0);
    while (b0 >= b_first) {
        if (b0 - C >= b_first) {
            load(1, b0 - C);
        }
        fold(0, b0);
        b0 -= C;
        if (b0 < b_first) {
            break;
        }
        if (b0 - C >= b_first) {
            load(0, b0 - C);
        }
        fold(1, b0);
        b0 -= C;
    }
}

template<int D, int ncols1, int ncols2> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_uniform(
        float * dst_ptr,
        const float2 * dst_fixup_ptr,
        const int ne01, const int ne02,
        const int ne12, const int nblocks_stream_k,
        const int gqa_ratio,
        const int blocks_per_tile,
        const uint3 fd_iter_j_z_ne12,
        const uint3 fd_iter_j_z,
        const uint3 fd_iter_j) {
    constexpr int ncols = ncols1*ncols2;
    ggml_cuda_pdl_lc();
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    const float2 * GGML_CUDA_RESTRICT dst_fixup = dst_fixup_ptr;

    const int tile_idx = blockIdx.x; // One block per output tile.
    const int j        = blockIdx.y;
    const int c        = blockIdx.z;
    const int jc       = j*ncols2 + c;
    const int tid      = threadIdx.x;

    // nblocks_stream_k is a multiple of ntiles_dst (== gridDim.x), so each tile gets the same number of blocks.
    const int b_first = tile_idx * blocks_per_tile;
    const int b_last  = b_first + blocks_per_tile - 1;

    const float * dst_fixup_data = ((const float *) dst_fixup) + nblocks_stream_k*(2*2*ncols);

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
    const uint2 dm0 = fast_div_modulo(tile_idx, fd_iter_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y,    fd_iter_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y,    fd_iter_j);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int zt_gqa   = dm2.x;
    const int jt       = dm2.y;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    ggml_cuda_pdl_sync();
    // Load the partial result that needs a fixup
    float dst_val = *dst;
    float max_val;
    float rowsum;
    {
        const float2 tmp = dst_fixup[b_last*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    // Combine with all previous blocks in this tile.
    flash_attn_fixup_fold<D, ncols>(dst_val, max_val, rowsum, dst_fixup_data, dst_fixup + nblocks_stream_k*ncols, jc, tid,
        b_first, b_last, [](const int) { return false; });

    // Write back final result:
    *dst = rowsum == 0.0f ? 0.0f : dst_val / rowsum;
}

// General fixup kernel for the case where the number of blocks per tile is not uniform across tiles
// (blocks_num.x not a multiple of ntiles_dst)
template <int D, int ncols1, int ncols2> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_general(
        float * dst_ptr,
        const float2 * dst_fixup_ptr,
        const int ne01, const int ne02,
        const int gqa_ratio,
        const int total_work,
        const uint3 fd_iter_k_j_z_ne12,
        const uint3 fd_iter_k_j_z,
        const uint3 fd_iter_k_j,
        const uint3 fd_iter_k) {
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    const float2 * GGML_CUDA_RESTRICT dst_fixup = dst_fixup_ptr;
    constexpr int ncols = ncols1*ncols2;

    const int bidx0 = blockIdx.x;
    const int j     = blockIdx.y;
    const int c     = blockIdx.z;
    const int jc    = j*ncols2 + c;
    const int tid   = threadIdx.x;

    const float * dst_fixup_data = ((const float *) dst_fixup) + gridDim.x*(2*2*ncols);

    const int kbc0      = int64_t(bidx0 + 0)*total_work / gridDim.x;
    const int kbc0_stop = int64_t(bidx0 + 1)*total_work / gridDim.x;

    const bool did_not_have_any_data   = kbc0 == kbc0_stop;
    const bool wrote_beginning_of_tile = fastmodulo(kbc0, fd_iter_k) == 0;
    const bool did_not_write_last      = fastdiv(kbc0, fd_iter_k) == fastdiv(kbc0_stop, fd_iter_k) && fastmodulo(kbc0_stop, fd_iter_k) != 0;
    if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
        return;
    }

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
    const uint2 dm0 = fast_div_modulo(kbc0, fd_iter_k_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y, fd_iter_k_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y, fd_iter_k_j);
    const uint2 dm3 = fast_div_modulo(dm2.y, fd_iter_k);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int zt_gqa   = dm2.x;
    const int jt       = dm3.x;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    // Load the partial result that needs a fixup:
    float dst_val = 0.0f;
    float max_val = 0.0f;
    float rowsum  = 0.0f;
    ggml_cuda_pdl_sync();
    {
        dst_val = *dst;

        const float2 tmp = dst_fixup[bidx0*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    // Iterate over previous blocks and compute the combined results.
    // All CUDA blocks that get here must have a previous block that needs a fixup.
    const int tile_kbc0 = fastdiv(kbc0, fd_iter_k);
    int bidx = bidx0 - 1;
    int kbc_stop = kbc0;
    while(true) {
        const int kbc = int64_t(bidx)*total_work / gridDim.x;
        if (kbc == kbc_stop) { // Did not have any data.
            bidx--;
            kbc_stop = kbc;
            continue;
        }

        const float dst_add = dst_fixup_data[bidx*ncols*D + jc*D + tid];

        const float2 tmp = dst_fixup[(gridDim.x + bidx)*ncols + jc];

        // Scale the current and new value accumulators depending on the max. values.
        const float max_val_new = fmaxf(max_val, tmp.x);

        const float diff_val = max_val - max_val_new;
        const float diff_add = tmp.x   - max_val_new;

        const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
        const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

        dst_val = scale_val*dst_val + scale_add*dst_add;
        rowsum  = scale_val*rowsum  + scale_add*tmp.y;

        max_val = max_val_new;

        // If this block started in a previous tile we are done and don't need to combine additional partial results.
        if (fastmodulo(kbc, fd_iter_k) == 0 || fastdiv(kbc, fd_iter_k) < tile_kbc0) {
            break;
        }
        bidx--;
        kbc_stop = kbc;
    }

    // Write back final result:
    *dst = rowsum == 0.0f ? 0.0f : dst_val / rowsum;
}

// The stream-k fixup of the live mode (KV_live): one block per output tile and column, as flash_attn_stream_k_fixup_uniform, combining
// the blocks that split the tile's live steps. Block b of nblocks worked on [b*W/nblocks, (b+1)*W/nblocks) of the W units of work.
template <int D, int ncols1, int ncols2> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_live(
        float * dst_ptr,
        const float2 * dst_fixup_ptr,
        const int * KV_live,
        const int ne01, const int ne02, const int ne03, const int ne12, const int nblocks,
        const int gqa_ratio, const int iter_k, const int iter_j, const int iter_z_gqa, const int fixup_legacy) {
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    const float2 * GGML_CUDA_RESTRICT dst_fixup = dst_fixup_ptr;
    constexpr int ncols = ncols1*ncols2;
    if (!fixup_legacy) {
        ggml_cuda_pdl_lc();
    }

    const int tile = blockIdx.x; // ((sequence*ne12 + z_KV)*iter_z_gqa + zt_gqa)*iter_j + jt
    const int j    = blockIdx.y;
    const int c    = blockIdx.z;
    const int jc   = j*ncols2 + c;
    const int tid  = threadIdx.x;

    const int jt       = tile % iter_j;
    const int zt       = (tile / iter_j) % (iter_z_gqa*ne12);
    const int sequence = tile / (iter_j*iter_z_gqa*ne12);
    const int z_KV     = zt / iter_z_gqa;
    const int zt_gqa   = zt - z_KV*iter_z_gqa;
    const int zt_Q     = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    ggml_cuda_pdl_sync();
    const fattn_kv_live live = fattn_kv_live_view(KV_live, iter_j, ne03, iter_k);
    const int total_work = live.seq_start[ne03];
    const int pair       = sequence*iter_j + jt;
    const int start      = live.seq_start[sequence] + zt*live.seq_steps[sequence] + live.step0[pair];
    const int end        = start + live.n_steps[pair];

    // The block that worked on unit w: the last b with b*W/nblocks <= w.
    const int b_first = (int64_t(start + 1)*nblocks - 1) / total_work;
    const int b_last  = (int64_t(end)*nblocks - 1) / total_work;
    if (b_first == b_last) {
        return; // one block worked on the whole tile
    }

    const float * dst_fixup_data = ((const float *) dst_fixup) + nblocks*(2*2*ncols);

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    // The block that finished the tile wrote its result to dst, the ones before it to the fixup buffer.
    float dst_val = *dst;
    float max_val;
    float rowsum;
    {
        const float2 tmp = dst_fixup[b_last*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    // A block can have no unit of work only when there are fewer units than blocks; the test is two 64-bit divisions ahead of
    // every load, so it runs only then.
    const bool maybe_empty = fixup_legacy || total_work < nblocks;
    flash_attn_fixup_fold<D, ncols>(dst_val, max_val, rowsum, dst_fixup_data, dst_fixup + nblocks*ncols, jc, tid,
        b_first, b_last, [&](const int b) { // did not have any data
            return maybe_empty && int64_t(b)*total_work / nblocks == int64_t(b + 1)*total_work / nblocks;
        });

    *dst = rowsum == 0.0f ? 0.0f : dst_val / rowsum;
}

template<int D> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_combine_results(
        const float  * VKQ_parts_ptr,
        const float2 * VKQ_meta_ptr,
        float * dst_ptr,
        const int parallel_blocks) {
    ggml_cuda_pdl_lc();
    const float  * GGML_CUDA_RESTRICT VKQ_parts = VKQ_parts_ptr;
    const float2 * GGML_CUDA_RESTRICT VKQ_meta  = VKQ_meta_ptr;
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    // Dimension 0: threadIdx.x
    // Dimension 1: blockIdx.x
    // Dimension 2: blockIdx.y
    // Dimension 3: blockIdx.z
    // Memory layout is permuted with [0, 2, 1, 3]

    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int j_dst_unrolled = (sequence*ne01 + col)*ne02 + head;

    VKQ_parts += j_dst_unrolled * parallel_blocks*D;
    VKQ_meta  += j_dst_unrolled * parallel_blocks;
    dst       += j_dst_unrolled *                 D;

    const int tid = threadIdx.x;
    __builtin_assume(tid < D);

    extern __shared__ float2 meta[];
    ggml_cuda_pdl_sync();
    for (int i = tid; i < 2*parallel_blocks; i += D) {
        ((float *) meta)[i] = ((const float *)VKQ_meta) [i];
    }

    __syncthreads();

    float kqmax = meta[0].x;
    for (int l = 1; l < parallel_blocks; ++l) {
        kqmax = max(kqmax, meta[l].x);
    }

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
    for (int l = 0; l < parallel_blocks; ++l) {
        const float KQ_max_scale = expf(meta[l].x - kqmax);

        VKQ_numerator   += KQ_max_scale * VKQ_parts[l*D + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }

    dst[tid] = VKQ_denominator == 0.0f ? 0.0f : VKQ_numerator / VKQ_denominator;
}

// V is K's data: the same tensor, or a view of K's data at K's offset with K's strides and K's cells, as GLM-5.3's absorbed
// MLA passes its latent as both. The kernel's V_is_K_view then reads V's rows from K's tile.
static bool ggml_cuda_fattn_V_same_as_K(const ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    if (V == K) {
        return true;
    }
    const bool same_data = V->view_src && (V->view_src == K ? V->view_offs == 0 :
        V->view_src == K->view_src && V->view_offs == K->view_offs);
    return same_data && V->type == K->type && V->ne[0] <= K->ne[0] && V->ne[1] == K->ne[1] && V->ne[2] == K->ne[2] &&
        V->ne[3] == K->ne[3] && V->nb[1] == K->nb[1] && V->nb[2] == K->nb[2] && V->nb[3] == K->nb[3];
}

// A sparse launch that shares its gather with another (ggml_cuda_flash_attn_ext_mma_f16_sparse_heads).
void ggml_cuda_flash_attn_ext_sparse_counts(const ggml_tensor * indices, int32_t * counts, cudaStream_t stream);

struct fattn_sparse_launch {
    const int32_t * indices     = nullptr; // the compacted mask rows (ggml_cuda_flash_attn_ext_compact_mask); null: compacted here
    bool            whole_tiles = false;   // one block a tile: no tile split, no fixup
    fattn_kernel_t  grid_kernel = nullptr; // the stream-k grid is the one this kernel's occupancy gives (same block and shared memory)
    const int32_t * counts      = nullptr; // the rows' counts, with indices
};

static __global__ void fattn_rel_hot_overlay_f16(
        half * __restrict__ k_f16, half * __restrict__ v_f16,
        const char * __restrict__ hot_kv, const int32_t * __restrict__ hot_map,
        const int64_t dk, const int64_t n_kv, const int64_t map_streams, const size_t map_nb1,
        const size_t k_nb1, const size_t k_nb2, const size_t k_nb3,
        const size_t v_nb1, const size_t v_nb2, const size_t v_nb3,
        const size_t hot_nb1, const size_t hot_nb2, const size_t hot_nb3) {
    const int64_t cell = int64_t(blockIdx.x)*blockDim.y + threadIdx.y;
    const int64_t head = blockIdx.y;
    const int64_t strm = blockIdx.z;
    if (cell >= n_kv) {
        return;
    }
    const int32_t * map = (const int32_t *) ((const char *) hot_map + (strm % map_streams)*map_nb1);
    const int32_t hslot = map[cell];
    if (hslot < 0) {
        return;
    }
    const half * hk = (const half *) (hot_kv + (2*int64_t(hslot) + 0)*hot_nb1 + head*hot_nb2 + strm*hot_nb3);
    const half * hv = (const half *) (hot_kv + (2*int64_t(hslot) + 1)*hot_nb1 + head*hot_nb2 + strm*hot_nb3);
    half * dk_dst = k_f16 ? (half *) ((char *) k_f16 + cell*k_nb1 + head*k_nb2 + strm*k_nb3) : nullptr;
    half * dv_dst = v_f16 ? (half *) ((char *) v_f16 + cell*v_nb1 + head*v_nb2 + strm*v_nb3) : nullptr;
    for (int64_t d = threadIdx.x; d < dk; d += blockDim.x) {
        if (dk_dst) { dk_dst[d] = hk[d]; }
        if (dv_dst) { dv_dst[d] = hv[d]; }
    }
}

template <int DV, int ncols1, int ncols2>
void launch_fattn(
    ggml_backend_cuda_context & ctx, ggml_tensor * dst, fattn_kernel_t fattn_kernel, const int nwarps, const size_t nbytes_shared,
    const int nbatch_fa, const bool need_f16_K, const bool need_f16_V, const bool stream_k, const int warp_size = WARP_SIZE,
    const bool kv_live_ok = false, // the kernel reads KV_live
    const bool use_sparse = false, // the kernel reads K, V and the mask by the indices in KV_max, n_kv_max of them
    fattn_sparse_launch sparse_launch = {}, const bool async_kv_preload = false
) {
    constexpr int ncols = ncols1 * ncols2;

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[9] ? dst->src[9] : dst->src[4];
    const ggml_tensor * direct = dst->op == GGML_OP_FLASH_ATTN_EXT_SPARSE ? dst->src[5] : nullptr;
    const ggml_tensor * sparse_shape = direct ? direct : mask;
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);

    // with kv_rows the kernel iterates over the mask columns and reads K/V rows through kv_rows
    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : K->ne[1];
    GGML_ASSERT(!kv_rows || !use_sparse);

    ggml_tensor * KQV = dst;

    GGML_ASSERT(Q->type == GGML_TYPE_F32);
    GGML_ASSERT(KQV->type == GGML_TYPE_F32);

    GGML_ASSERT(Q->nb[0] == ggml_element_size(Q));
    GGML_ASSERT(K->nb[0] == ggml_element_size(K));
    GGML_ASSERT(V->nb[0] == ggml_element_size(V));

    GGML_ASSERT(!mask || mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_I16);
    const bool mask_packed = mask && mask->type == GGML_TYPE_I16;
    GGML_ASSERT(!mask_packed || mask->ne[2] == 1); // a packed mask is shared by all heads

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t main_stream = ctx.stream();
    const int id  = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(KQV, need_f16_K, need_f16_V);

    ggml_cuda_pool_alloc<int>    KV_max(pool);
    ggml_cuda_pool_alloc<int>    KV_live(pool);
    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);

    const char * K_data = (const char *) K->data;
    size_t nb11 = K->nb[1];
    size_t nb12 = K->nb[2];
    size_t nb13 = K->nb[3];

    const char * V_data = (const char *) V->data;
    size_t nb21 = V->nb[1];
    size_t nb22 = V->nb[2];
    size_t nb23 = V->nb[3];

    // use_sparse: the mask rows compacted to their live cells, which the kernel reads in place of the whole cache, so none
    // of the scans below
    const int32_t n_kv_max = use_sparse ? ggml_flash_attn_ext_get_n_kv_max(KQV) : 0;
    // use_sparse: each tile stops at its row's last live step (the kernel reads the rows' counts where KV_live goes), as a
    // step past a row's count is all -1 slots: masked, the softmax as it was, but loaded, and at cell 0 for every such slot
    // of every row, which a sequence's first ubatch beside others' cells is mostly (5.7x the attention of a full ubatch on
    // an RTX PRO 6000). GGML_CUDA_FATTN_SPARSE_STEPS_LEGACY=1: every row steps over its n_kv_max slots.
    static const bool sparse_steps_legacy = ggml_env_switch("GGML_CUDA_FATTN_SPARSE_STEPS_LEGACY");
    const int32_t * sparse_counts = nullptr;
    if (use_sparse) {
        GGML_ASSERT(sparse_shape != nullptr && !mask_packed);
        GGML_ASSERT(n_kv_max > 0);

        if (direct && !sparse_launch.indices) {
            const size_t nrows = size_t(direct->ne[1])*direct->ne[3];
            KV_max.alloc(nrows);
            ggml_cuda_flash_attn_ext_sparse_counts(direct, KV_max.ptr, main_stream);
            sparse_launch.indices = (const int32_t *) direct->data;
            sparse_launch.counts = KV_max.ptr;
        }
        if (!sparse_launch.indices) {
            const size_t nrows = size_t(mask->ne[1]) * mask->ne[3];
            KV_max.alloc(size_t(n_kv_max) * nrows + nrows); // the indices, then the counts
            ggml_cuda_flash_attn_ext_compact_mask(mask, KV_max.ptr, KV_max.ptr + size_t(n_kv_max) * nrows, n_kv_max, main_stream);
            sparse_counts = KV_max.ptr + size_t(n_kv_max) * nrows;
        } else {
            sparse_counts = sparse_launch.counts;
        }
        if (sparse_steps_legacy) {
            sparse_counts = nullptr;
        }
    }
    GGML_ASSERT(use_sparse || (!sparse_launch.indices && !sparse_launch.whole_tiles && !sparse_launch.grid_kernel && !sparse_launch.counts));

    // A sparse launch of a q8_0 K whose queries gather fewer cells than the cache holds (a decode, an MTP verify: the whole
    // K's conversion reads and writes the cache a token, 411 MB a layer at 262,144 cells, for the 2,051 cells it uses)
    // dequantizes those cells alone. The kernel reads the same f16 values at the same cells, so its output is the whole
    // conversion's bit for bit. GGML_CUDA_FATTN_KGATHER_LEGACY=1: the whole K.
    static const bool kgather_legacy = ggml_env_switch("GGML_CUDA_FATTN_KGATHER_LEGACY");
    const bool gather_K = use_sparse && need_f16_K && !kgather_legacy && K->type == GGML_TYPE_Q8_0 &&
        (V_is_K_view || !need_f16_V) && K->ne[2] == 1 && K->ne[3] == Q->ne[3] && sparse_shape->ne[3] == Q->ne[3] &&
        K->nb[0] == ggml_type_size(K->type) && K->nb[1] % 2 == 0 && K->ne[0] % ggml_blck_size(K->type) == 0 &&
        2*Q->ne[1]*Q->ne[3]*n_kv_max <= K->ne[1]*K->ne[3];

    if (gather_K) {
        GGML_ASSERT(f16_extra.K != 0);
        half * K_f16 = (half *) f16_extra.K;
        ggml_cuda_flash_attn_ext_gather_k_q8_0(K_data, nb11, nb13, K->ne[0], K->ne[1], K_f16,
            sparse_launch.indices ? sparse_launch.indices : KV_max.ptr, n_kv_max, sparse_shape->ne[1], Q->ne[1], Q->ne[3], main_stream);

        nb11 = K->ne[0] * sizeof(half);
        nb12 = K->ne[1] * nb11;
        nb13 = K->ne[2] * nb12;
        K_data = (char *) K_f16;
    } else if (need_f16_K && K->type != GGML_TYPE_F16) {
        const size_t bs = ggml_blck_size(K->type);
        const size_t ts = ggml_type_size(K->type);

        GGML_ASSERT(f16_extra.K != 0);
        half * K_f16 = (half *) f16_extra.K;
        if (ggml_is_contiguously_allocated(K)) {
            to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(K->type);
            to_fp16(K_data, K_f16, ggml_nelements(K), main_stream);

            nb11 = nb11*bs*sizeof(half)/ts;
            nb12 = nb12*bs*sizeof(half)/ts;
            nb13 = nb13*bs*sizeof(half)/ts;
        } else {
            GGML_ASSERT(K->nb[0] == ts);
            to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(K->type);
            const int64_t s01 = nb11 / ts;
            const int64_t s02 = nb12 / ts;
            const int64_t s03 = nb13 / ts;
            to_fp16(K_data, K_f16, K->ne[0], K->ne[1], K->ne[2], K->ne[3], s01, s02, s03, main_stream);

            nb11 = K->ne[0] * sizeof(half);
            nb12 = K->ne[1] * nb11;
            nb13 = K->ne[2] * nb12;
        }
        K_data = (char *) K_f16;
    }

    if (need_f16_V && V->type != GGML_TYPE_F16) {
        if (V_is_K_view) {
            V_data = K_data;
            nb21   = nb11;
            nb22   = nb12;
            nb23   = nb13;
        } else {
            const size_t bs = ggml_blck_size(V->type);
            const size_t ts = ggml_type_size(V->type);

            GGML_ASSERT(f16_extra.V != 0);
            half * V_f16 = (half *) f16_extra.V;
            if (ggml_is_contiguously_allocated(V)) {
                to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(V->type);
                to_fp16(V_data, V_f16, ggml_nelements(V), main_stream);
                V_data = (char *) V_f16;

                nb21 = nb21*bs*sizeof(half)/ts;
                nb22 = nb22*bs*sizeof(half)/ts;
                nb23 = nb23*bs*sizeof(half)/ts;
            } else {
                GGML_ASSERT(V->nb[0] == ts);
                to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(V->type);
                const int64_t s01 = nb21 / ts;
                const int64_t s02 = nb22 / ts;
                const int64_t s03 = nb23 / ts;
                to_fp16(V_data, V_f16, V->ne[0], V->ne[1], V->ne[2], V->ne[3], s01, s02, s03, main_stream);

                nb21 = V->ne[0] * sizeof(half);
                nb22 = V->ne[1] * nb21;
                nb23 = V->ne[2] * nb22;
            }
            V_data = (char *) V_f16;
        }
    }

    const ggml_tensor * hot_kv = ggml_flash_attn_ext_get_hot_kv(KQV);
    if (hot_kv && KQV->src[8] && KQV->src[8]->ne[2] == 2 && (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16)) {
        const int32_t * hot_map = (const int32_t *) ((const char *) KQV->src[8]->data + KQV->src[8]->nb[2]);
        half * k_dst = (need_f16_K && K->type != GGML_TYPE_F16 && f16_extra.K != 0) ? (half *) f16_extra.K : nullptr;
        half * v_dst = (need_f16_V && V->type != GGML_TYPE_F16 && f16_extra.V != 0) ? (half *) f16_extra.V : nullptr;
        if (k_dst || v_dst) {
            const dim3 threads(32, 4);
            const dim3 blocks((K->ne[1] + threads.y - 1)/threads.y, K->ne[2], K->ne[3]);
            fattn_rel_hot_overlay_f16<<<blocks, threads, 0, main_stream>>>(
                k_dst, v_dst, (const char *) hot_kv->data, hot_map,
                K->ne[0], K->ne[1], KQV->src[8]->ne[1], KQV->src[8]->nb[1],
                nb11, nb12, nb13, nb21, nb22, nb23,
                hot_kv->nb[1], hot_kv->nb[2], hot_kv->nb[3]);
        }
    }

    const int ntiles_x     = ((Q->ne[1] + ncols1 - 1) / ncols1);
    const int gqa_ratio    = Q->ne[2] / K->ne[2];
    const int ntiles_z_gqa = ((gqa_ratio + ncols2 - 1) / ncols2);
    const int ntiles_dst   = ntiles_x * ntiles_z_gqa * K->ne[2] * Q->ne[3];


    // Optional optimization where the mask is scanned to determine whether part of the calculation can be skipped.
    // Only worth the overhead if there is at lease one FATTN_KQ_STRIDE x FATTN_KQ_STRIDE square to be skipped or
    //     multiple sequences of possibly different lengths, or kv_rows lists that end with padding.
    // kv_range: a decode-sized batch on a large KV cache, where with --kv-unified the other sequences' cells are masked
    //     tiles before or after this batch's; the scan bounds the range from both ends. One thread reads every row of
    //     its tile, so the batch is bounded (a decode, or an MTP verify of up to 5 sequences at 2 drafts): at a 512-row
    //     ubatch the scan cost more than the attention it saved. GGML_CUDA_FATTN_KV_RANGE_LEGACY=1: off.
    static const bool kv_range_legacy = ggml_env_switch("GGML_CUDA_FATTN_KV_RANGE_LEGACY");
    // mask_prefix: the graph's hint that every row's mask is a prefix of the cells (one sequence per stream, causal, no window).
    //     At a decode-sized batch neither the range scan nor the live steps below find a tile to skip, so both are left out and
    //     the kernel applies the mask over the whole range. GGML_CUDA_FATTN_MASK_PREFIX_LEGACY=1: the hint is ignored.
    static const bool mask_prefix_legacy = ggml_env_switch("GGML_CUDA_FATTN_MASK_PREFIX_LEGACY");
    // A mask with a head dimension (one mask a Q head) is read as it is: the scans below read one mask for all heads.
    const bool mask_shared = mask && mask->ne[2] == 1;
    const bool mask_prefix = !mask_prefix_legacy && mask_shared && Q->ne[1] <= 16 && ggml_flash_attn_ext_get_mask_prefix(KQV);
    const bool kv_range = !use_sparse && !kv_rows && !kv_range_legacy && !mask_prefix && mask_shared && Q->ne[1] <= 16 && K->ne[1] >= 4096 &&
        (uintptr_t) mask->data % 16 == 0 && mask->nb[1] % 16 == 0 && mask->nb[3] % 16 == 0; // 16-byte mask reads

    // kv_live: the mma kernel reads only the KV steps a row of its Q tile sees, the masked tiles between them skipped too (with
    //     --kv-unified the slots' turns interleave, so a slot's range spans the others' cells), and splits its blocks over those
    //     steps alone. At any batch size, prefill included. GGML_CUDA_FATTN_LIVE_TILES_LEGACY=1: off.
    static const bool kv_live_legacy = ggml_env_switch("GGML_CUDA_FATTN_LIVE_TILES_LEGACY");
    // The live fixup tests the blocks it combines for an empty range only when there can be one (fewer units of work than
    // blocks), and lets the next kernel launch as it starts. GGML_CUDA_FATTN_LIVE_FIXUP_LEGACY=1: it tests every block and does not.
    static const bool kv_live_fixup_legacy = ggml_env_switch("GGML_CUDA_FATTN_LIVE_FIXUP_LEGACY");
    const bool kv_live = !use_sparse && !kv_rows && kv_live_ok && !kv_live_legacy && !mask_prefix && stream_k && GGML_CUDA_CC_IS_NVIDIA(cc) && mask_shared && K->ne[1] >= 4096 &&
        K->ne[1] % FATTN_KQ_STRIDE == 0 && (nbatch_fa == 32 || nbatch_fa == 64) &&
        (uintptr_t) mask->data % 16 == 0 && mask->nb[1] % 16 == 0 && mask->nb[3] % 16 == 0;
    // The live steps depend on the mask and the split alone, and every attention layer of a graph reads the same mask: the
    // first layer scans it into the context's memory and the others read what it found (ggml_cuda_fattn_kv_live_context),
    // one memset and one scan a graph instead of one a layer. GGML_CUDA_FATTN_LIVE_SCAN_EACH_LEGACY=1: every layer scans.
    static const bool kv_live_scan_each_legacy = ggml_env_switch("GGML_CUDA_FATTN_LIVE_SCAN_EACH_LEGACY");
    const bool scan_mask = !use_sparse && !kv_live && mask_shared && n_kv_cols % FATTN_KQ_STRIDE == 0 &&
        (Q->ne[1] >= 1024 || Q->ne[3] > 1 || kv_range || kv_rows);
    const int * KV_live_ptr = nullptr;
    if (kv_live) {
        const size_t  unit = mask_packed ? sizeof(uint16_t) : sizeof(half2);
        const int64_t s31  = mask->nb[1] / unit;
        const int64_t s33  = mask->nb[3] / unit;

        const int iter_k = K->ne[1] / nbatch_fa;
        const int n      = ntiles_x*Q->ne[3];
        const int nrows  = mask->ne[1];
        const int ne33   = mask->ne[3];
        const int ntiles_per_q_tile = ntiles_z_gqa*K->ne[2];

        ggml_cuda_fattn_kv_live_context::key_t key = {};
        key.mask      = mask;
        key.mask_data = mask->data;
        key.stream    = main_stream;
        for (int i = 0; i < 4; ++i) {
            key.ne[i] = mask->ne[i];
            key.nb[i] = mask->nb[i];
        }
        const int geometry[6] = {ncols1, nbatch_fa, iter_k, ntiles_x, ntiles_per_q_tile, (int) Q->ne[3]};
        memcpy(key.geometry, geometry, sizeof(geometry));

        ggml_cuda_fattn_kv_live_context & scans = ctx.fattn_kv_live();
        KV_live_ptr = kv_live_scan_each_legacy ? nullptr : scans.find(key);
        if (KV_live_ptr == nullptr) {
            const size_t size = fattn_kv_live_size(n, Q->ne[3], iter_k);
            int * live;
            if (kv_live_scan_each_legacy) {
                KV_live.alloc(size);
                live = KV_live.ptr;
            } else {
                live = scans.fill(key, size);
            }
            CUDA_CHECK(cudaMemsetAsync(live, 0, (n + 1)*sizeof(int), main_stream)); // the step counts and the blocks done

            const dim3 blocks_num_KV_live((iter_k + FATTN_KV_LIVE_THREADS - 1)/FATTN_KV_LIVE_THREADS, ntiles_x, Q->ne[3]);
            const dim3 block_dim_KV_live(FATTN_KV_LIVE_THREADS, 1, 1);

            ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_KV_live, block_dim_KV_live, 0, main_stream);
            if (mask_packed && nbatch_fa == 32) {
                ggml_cuda_kernel_launch(flash_attn_mask_to_KV_live<ncols1, true,  32>, launch_params, mask->data, live, iter_k, nrows, ne33, s31, s33, ntiles_per_q_tile);
            } else if (mask_packed) {
                ggml_cuda_kernel_launch(flash_attn_mask_to_KV_live<ncols1, true,  64>, launch_params, mask->data, live, iter_k, nrows, ne33, s31, s33, ntiles_per_q_tile);
            } else if (nbatch_fa == 32) {
                ggml_cuda_kernel_launch(flash_attn_mask_to_KV_live<ncols1, false, 32>, launch_params, mask->data, live, iter_k, nrows, ne33, s31, s33, ntiles_per_q_tile);
            } else {
                ggml_cuda_kernel_launch(flash_attn_mask_to_KV_live<ncols1, false, 64>, launch_params, mask->data, live, iter_k, nrows, ne33, s31, s33, ntiles_per_q_tile);
            }
            CUDA_CHECK(cudaGetLastError());
            KV_live_ptr = live;
        }
    } else if (scan_mask) {
        const size_t  unit = mask_packed ? sizeof(uint16_t) : sizeof(half2);
        const int64_t s31 = mask->nb[1] / unit;
        const int64_t s33 = mask->nb[3] / unit;

        const dim3 blocks_num_KV_max(ntiles_x, Q->ne[3], 1);
        const dim3 block_dim_KV_max(FATTN_KQ_STRIDE/2, 1, 1);

        const int ne_KV_max = blocks_num_KV_max.x*blocks_num_KV_max.y;
        const int iter_k = n_kv_cols / FATTN_KQ_STRIDE;
        const int nrows  = mask->ne[1];
        const int ne33   = mask->ne[3];

        KV_max.alloc(2*ne_KV_max); // KV_max, then KV_min
        ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_KV_max, block_dim_KV_max, 0, main_stream);
        if (mask_packed && kv_range) {
            ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1, true,  true>,  launch_params, mask->data, KV_max.ptr, iter_k, nrows, ne33, s31, s33);
        } else if (mask_packed) {
            ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1, true,  false>, launch_params, mask->data, KV_max.ptr, iter_k, nrows, ne33, s31, s33);
        } else if (kv_range) {
            ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1, false, true>,  launch_params, mask->data, KV_max.ptr, iter_k, nrows, ne33, s31, s33);
        } else {
            ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1, false, false>, launch_params, mask->data, KV_max.ptr, iter_k, nrows, ne33, s31, s33);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // K/V are shared by all slices when read through kv_rows
    if (kv_rows) {
        nb13 = 0;
        nb23 = 0;
    }

    const dim3 block_dim(warp_size, nwarps, 1);
    int max_blocks_per_sm = 1; // Max. number of active blocks limited by occupancy.
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm,
        sparse_launch.grid_kernel ? sparse_launch.grid_kernel : fattn_kernel, block_dim.x * block_dim.y * block_dim.z, nbytes_shared));
    GGML_ASSERT(max_blocks_per_sm > 0);
    int parallel_blocks = max_blocks_per_sm;

    const int64_t n_kv = use_sparse ? n_kv_max : n_kv_cols; // the cells the kernel steps over
    const int ntiles_KV = (n_kv + nbatch_fa - 1) / nbatch_fa; // Max. number of parallel blocks limited by KV cache length.

    dim3 blocks_num;
    if (stream_k) {
        // Stream-K splits the work before the mask scan is applied, so skipped KV tiles make the blocks uneven.
        const bool prefer_whole_tiles = GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10 && async_kv_preload && scan_mask;

        auto should_use_stream_k = [prefer_whole_tiles](const int cc, const int ntiles_dst, const int max_blocks, const int DKQ) {
            const int tiles_nwaves             = (ntiles_dst + max_blocks - 1) / max_blocks;
            const int tiles_efficiency_percent = 100 * ntiles_dst / (max_blocks*tiles_nwaves);

            if (prefer_whole_tiles && tiles_efficiency_percent >= 75) {
                return false;
            }
            if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                return true;
            }
            if (amd_wmma_available(cc) && DKQ == 64) {
                return true; // TODO better configuration
            }
            return tiles_efficiency_percent < 75;
        };

        const int  max_blocks   = max_blocks_per_sm*nsm;
        const bool use_stream_k = should_use_stream_k(cc, ntiles_dst, max_blocks, Q->ne[0]);

        blocks_num.x = ntiles_dst;
        blocks_num.y = 1;
        blocks_num.z = 1;

        if((use_stream_k || kv_live) && !sparse_launch.whole_tiles) {
            const int nblocks_stream_k_raw = std::min(max_blocks, ntiles_KV*ntiles_dst);
            // Round down to a multiple of ntiles_dst so that each output tile gets the same number of blocks (avoids fixup).
            // Only do this if the occupancy loss from rounding is acceptable. Live tiles differ in their steps, so never then.
            const int nblocks_stream_k_rounded = (nblocks_stream_k_raw / ntiles_dst) * ntiles_dst;
            const int max_efficiency_loss_percent = 5;
            const int efficiency_loss_percent = nblocks_stream_k_rounded > 0
                ? 100 * (nblocks_stream_k_raw - nblocks_stream_k_rounded) / nblocks_stream_k_raw
                : 100;
            // kv_live: the output tiles of a Q tile (its KV heads x GQA groups) share its live steps, so a block count that is a
            // multiple of them gives every head the same blocks over the same steps. A cell's K and V rows hold the heads side by
            // side (q4_0, head 256: 144 bytes each), so neighbouring heads share the 64-byte units the L2 fetches from DRAM, and
            // only blocks reading a cell's rows together fetch a shared unit once. 510 blocks (3 an SM on an RTX 5090) split 4
            // heads 127.5 ways, the heads' blocks half a block apart: 12 units fetched a cell row where 9 hold it, 4/3 the K/V
            // bytes from DRAM. At most ntiles_per_q_tile - 1 blocks go. GGML_CUDA_FATTN_LIVE_BLOCKS_ALIGN_LEGACY=1: every block the
            // SMs hold.
            static const bool kv_live_align_legacy = ggml_env_switch("GGML_CUDA_FATTN_LIVE_BLOCKS_ALIGN_LEGACY");
            const int ntiles_per_q_tile = ntiles_z_gqa*K->ne[2];
            const int nblocks_live = !kv_live_align_legacy && nblocks_stream_k_raw >= ntiles_per_q_tile
                ? nblocks_stream_k_raw - nblocks_stream_k_raw % ntiles_per_q_tile
                : nblocks_stream_k_raw;
            const int nblocks_stream_k = kv_live ? nblocks_live :
                efficiency_loss_percent <= max_efficiency_loss_percent ? nblocks_stream_k_rounded : nblocks_stream_k_raw;

            blocks_num.x = nblocks_stream_k;
        }

        if (kv_live || ntiles_dst % blocks_num.x != 0) { // Fixup is only needed if the SMs work on fractional tiles.
            dst_tmp_meta.alloc((size_t(blocks_num.x) * ncols * (2 + DV/2)));
        }
    } else {
        // parallel_blocks must not be larger than what the tensor size allows:
        parallel_blocks = std::min(parallel_blocks, ntiles_KV);

        // If ntiles_total % blocks_per_wave != 0 then some efficiency is lost due to tail effects.
        // Test whether parallel_blocks can be set to a higher value for better efficiency.
        const int blocks_per_wave = nsm * max_blocks_per_sm;
        int nwaves_best = 0;
        int efficiency_percent_best = 0;
        for (int parallel_blocks_test = parallel_blocks; parallel_blocks_test <= ntiles_KV; ++parallel_blocks_test) {
            const int nblocks_total = ntiles_dst * parallel_blocks_test;
            const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
            const int efficiency_percent = 100 * nblocks_total / (nwaves*blocks_per_wave);

            // Stop trying configurations with more waves if we already have good efficiency to avoid excessive overhead.
            if (efficiency_percent_best >= 95 && nwaves > nwaves_best) {
                break;
            }

            if (efficiency_percent > efficiency_percent_best) {
                nwaves_best = nwaves;
                efficiency_percent_best = efficiency_percent;
                parallel_blocks = parallel_blocks_test;
            }
        }

        blocks_num.x = ntiles_x;
        blocks_num.y = parallel_blocks;
        blocks_num.z = ntiles_z_gqa*K->ne[2]*Q->ne[3];

        if (parallel_blocks > 1) {
            dst_tmp.alloc(parallel_blocks*ggml_nelements(KQV));
            dst_tmp_meta.alloc(parallel_blocks*ggml_nrows(KQV));
        }
    }

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (const float *) KQV->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) KQV->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = Q->ne[2];
    const uint32_t n_head_log2 = 1u << uint32_t(floorf(log2f(float(n_head))));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    // TODO other tensor dimensions after removal of WMMA kernel:
    const uint3 ne01 = init_fastdiv_values(Q->ne[1]);

    fattn_rel_pos rel;
    if (const ggml_tensor * table = dst->op == GGML_OP_FLASH_ATTN_EXT ? dst->src[6] : nullptr) {
        const ggml_tensor * q_pos  = dst->src[7];
        const ggml_tensor * kv_pos = dst->src[8];
        GGML_ASSERT(ncols2 == 1 && !kv_rows && !use_sparse); // one Q head a tile, cells as the mask's columns
        rel.weights  = dst->src[10] ? (const float *) dst->src[10]->data : nullptr;
        rel.table    = (const float *) table->data;
        rel.q_pos    = (const int32_t *) q_pos->data;
        rel.kv_pos   = (const int32_t *) kv_pos->data;
        rel.sink_stride = dst->src[9] ? dst->src[9]->ne[0] : 0;
        rel.extent   = fattn_rel_bias_extent(dst) - (rel.sink_stride ? 0 : 1);
        rel.shift_sinks = rel.sink_stride && ggml_cuda_fattn_shift_query_sinks();
        rel.s_head   = table->nb[1] / sizeof(float);
        rel.s_row    = table->nb[2] / sizeof(float);
        rel.s_seq    = table->nb[3] / sizeof(float);
        rel.s_q_pos  = q_pos->nb[1] / sizeof(int32_t);
        rel.s_kv_pos = kv_pos->nb[1] / sizeof(int32_t);
        rel.ne81     = kv_pos->ne[1];
        if (hot_kv && kv_pos->ne[2] == 2 && !need_f16_K && !need_f16_V) {
            rel.hot_kv  = (const char *) hot_kv->data;
            rel.hot_map = (const int32_t *) ((const char *) kv_pos->data + kv_pos->nb[2]);
            rel.hot_nb1 = hot_kv->nb[1];
            rel.hot_nb2 = hot_kv->nb[2];
            rel.hot_nb3 = hot_kv->nb[3];
        }
    }

    GGML_ASSERT(block_dim.x % warp_size == 0);

    ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num, block_dim, nbytes_shared, main_stream);
    ggml_cuda_kernel_launch(fattn_kernel, launch_params,
        (const char *) Q->data,
        K_data,
        V_data,
        mask ? ((const char *) mask->data) : nullptr,
        sinks ? ((const char *) sinks->data) : nullptr,
        sparse_launch.indices ? sparse_launch.indices : KV_max.ptr,
        use_sparse ? sparse_counts : KV_live_ptr,
        kv_rows ? (const int *) kv_rows->data : nullptr,
        !stream_k && parallel_blocks > 1 ? dst_tmp.ptr : (float *) KQV->data, dst_tmp_meta.ptr,
        scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        Q->ne[0], ne01,     Q->ne[2], Q->ne[3], Q->nb[1], Q->nb[2], Q->nb[3],
        K->ne[0], n_kv,     K->ne[2], K->ne[3], nb11, nb12, nb13,
        nb21, nb22, nb23,
        sparse_shape ? sparse_shape->ne[1] : 0, sparse_shape ? sparse_shape->ne[2] : 0, sparse_shape ? sparse_shape->ne[3] : 0,
        mask ? mask->nb[1] : 0, mask ? mask->nb[2] : 0, mask ? mask->nb[3] : 0,
        mask_packed ? 1 : 0,
        rel
    );
    CUDA_CHECK(cudaGetLastError());

    if (stream_k) {
        if (kv_live) {
            const dim3 block_dim_combine(DV, 1, 1);
            const dim3 blocks_num_combine = {(unsigned)ntiles_dst, ncols1, ncols2};

            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, 0, main_stream);
            ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_live<DV, ncols1, ncols2>, launch_params,
                (float *) KQV->data, dst_tmp_meta.ptr, KV_live_ptr,
                 Q->ne[1], Q->ne[2], Q->ne[3], K->ne[2], (int)blocks_num.x,
                 gqa_ratio, K->ne[1] / nbatch_fa, ntiles_x, ntiles_z_gqa, kv_live_fixup_legacy ? 1 : 0);
        } else if ((int)blocks_num.x % ntiles_dst == 0 && (int)blocks_num.x > ntiles_dst) {
            // Optimized fixup: nblocks_stream_k is a multiple of ntiles_dst, launch one block per tile.
            const int nblocks_sk  = (int)blocks_num.x;
            const int bpt         = nblocks_sk / ntiles_dst;

            const uint3 fd0 = init_fastdiv_values(ntiles_x * ntiles_z_gqa * K->ne[2]);
            const uint3 fd1 = init_fastdiv_values(ntiles_x * ntiles_z_gqa);
            const uint3 fd2 = init_fastdiv_values(ntiles_x);

            const dim3 block_dim_combine(DV, 1, 1);
            const dim3 blocks_num_combine = {(unsigned)ntiles_dst, ncols1, ncols2};

            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, 0, main_stream);
            ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_uniform<DV, ncols1, ncols2>, launch_params,
                (float *) KQV->data, dst_tmp_meta.ptr,
                 Q->ne[1], Q->ne[2], K->ne[2], nblocks_sk,
                 gqa_ratio, bpt, fd0, fd1, fd2);
        } else if (ntiles_dst % blocks_num.x != 0) {
            // General fixup for the cases where nblocks_stream_k < ntiles_dst.
            const int total_work = ntiles_KV * ntiles_dst;

            const uint3 fd_k_j_z_ne12 = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa * K->ne[2]);
            const uint3 fd_k_j_z      = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa);
            const uint3 fd_k_j        = init_fastdiv_values(ntiles_KV * ntiles_x);
            const uint3 fd_k          = init_fastdiv_values(ntiles_KV);

            const dim3 block_dim_combine(DV, 1, 1);
            const dim3 blocks_num_combine = {blocks_num.x, ncols1, ncols2};

            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, 0, main_stream);
            ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_general<DV, ncols1, ncols2>, launch_params,
                (float *) KQV->data, dst_tmp_meta.ptr,
                 Q->ne[1], Q->ne[2], gqa_ratio, total_work,
                 fd_k_j_z_ne12, fd_k_j_z, fd_k_j, fd_k);
        }
    } else if (parallel_blocks > 1) {
        const dim3 block_dim_combine(DV, 1, 1);
        const dim3 blocks_num_combine(Q->ne[1], Q->ne[2], Q->ne[3]);
        const size_t nbytes_shared_combine = parallel_blocks*sizeof(float2);

        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream);
        ggml_cuda_kernel_launch(flash_attn_combine_results<DV>, launch_params,
            dst_tmp.ptr, dst_tmp_meta.ptr, (float *) KQV->data, parallel_blocks);
    }
    CUDA_CHECK(cudaGetLastError());
}
