#pragma once

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-cuda.h"
#include "ggml-ledger.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>

#if defined(GGML_USE_HIP)
#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#else
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#if defined(GGML_USE_MUSA)
#define GGML_COMMON_DECL_MUSA
#define GGML_COMMON_IMPL_MUSA
#endif
#endif

#include <array>
#include <atomic>
#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cstdio>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(GGML_USE_HIP)
#include "vendors/hip.h"
#elif defined(GGML_USE_MUSA)
#include "vendors/musa.h"
#else
#include "vendors/cuda.h"
#endif // defined(GGML_USE_HIP)

#include "ggml-common.h"

#define STRINGIZE_IMPL(...) #__VA_ARGS__
#define STRINGIZE(...) STRINGIZE_IMPL(__VA_ARGS__)

#define WARP_SIZE 32

bool ggml_cuda_buffer_is_host_mapped(const ggml_tensor * tensor);
#define CUDART_HMAX   11070 // CUDA 11.7, min. ver. for which __hmax and __hmax2 are known to work (may be higher than needed)
#define CUDART_HMASK  12000 // CUDA 12.0, min. ver. for half2 -> uint mask comparisons

#define GGML_CUDA_CC_PASCAL          600
#define GGML_CUDA_CC_DP4A            610 // minimum compute capability for __dp4a, an intrinsic for byte-wise dot products
#define GGML_CUDA_CC_VOLTA           700
#define GGML_CUDA_CC_TURING          750
#define GGML_CUDA_CC_AMPERE          800
#define GGML_CUDA_CC_AMPERE_GA10X    860
#define GGML_CUDA_CC_ORIN            870
#define GGML_CUDA_CC_ADA_LOVELACE    890
#define GGML_CUDA_CC_HOPPER          900
// While BW spans CC 1000, 1100 & 1200, we are integrating Tensor Core instructions available to 1200 family, see
// https://docs.nvidia.com/cutlass/media/docs/cpp/blackwell_functionality.html#blackwell-sm120-gemms
#define GGML_CUDA_CC_BLACKWELL       1200
#define GGML_CUDA_CC_GB10            1210
#define GGML_CUDA_CC_RUBIN           1300
#define GGML_CUDA_CC_OFFSET_AMD      0x1000000
#define GGML_CUDA_CC_OFFSET_MTHREADS 0x0100000
#define GGML_CUDA_CC_IS_NVIDIA(cc)   (cc < GGML_CUDA_CC_OFFSET_MTHREADS)

// AMD
// GCN/CDNA, wave size is 64
#define GGML_CUDA_CC_GCN4       (GGML_CUDA_CC_OFFSET_AMD + 0x803)  // Tonga, Fiji, Polaris, minimum for fast fp16
#define GGML_CUDA_CC_VEGA       (GGML_CUDA_CC_OFFSET_AMD + 0x900)  // Vega56/64, minimum for fp16 dual issue
#define GGML_CUDA_CC_VEGA20     (GGML_CUDA_CC_OFFSET_AMD + 0x906)  // MI50/Radeon VII, minimum for dp4a
#define GGML_CUDA_CC_GFX909     (GGML_CUDA_CC_OFFSET_AMD + 0x909)  // GCN APU
#define GGML_CUDA_CC_GFX90C     (GGML_CUDA_CC_OFFSET_AMD + 0x90c)  // GCN APU
#define GGML_CUDA_CC_CDNA1      (GGML_CUDA_CC_OFFSET_AMD + 0x908)  // MI100, minimum for MFMA, acc registers
#define GGML_CUDA_CC_CDNA2      (GGML_CUDA_CC_OFFSET_AMD + 0x90a)  // MI210 (gfx90a), minimum acc register renaming
#define GGML_CUDA_CC_CDNA3      (GGML_CUDA_CC_OFFSET_AMD + 0x942)  // MI300
#define GGML_CUDA_CC_CDNA4      (GGML_CUDA_CC_OFFSET_AMD + 0x950)  // MI350X/MI355X

// RDNA removes MFMA, dp4a, xnack, acc registers, wave size is 32
#define GGML_CUDA_CC_RDNA1      (GGML_CUDA_CC_OFFSET_AMD + 0x1010) // RX 5000
#define GGML_CUDA_CC_RDNA2      (GGML_CUDA_CC_OFFSET_AMD + 0x1030) // RX 6000, minimum for dp4a
#define GGML_CUDA_CC_RDNA3      (GGML_CUDA_CC_OFFSET_AMD + 0x1100) // RX 7000, minimum for WMMA
#define GGML_CUDA_CC_RDNA3_5    (GGML_CUDA_CC_OFFSET_AMD + 0x1150) // AI 370, AI Max 395 laptops.
#define GGML_CUDA_CC_RDNA4_M    (GGML_CUDA_CC_OFFSET_AMD + 0x1170) // gfx117X
#define GGML_CUDA_CC_RDNA4      (GGML_CUDA_CC_OFFSET_AMD + 0x1200) // RX 9000

#define GGML_CUDA_CC_IS_AMD(cc)     (cc >= GGML_CUDA_CC_OFFSET_AMD)
#define GGML_CUDA_CC_IS_RDNA(cc)    (cc >= GGML_CUDA_CC_RDNA1)
#define GGML_CUDA_CC_IS_RDNA1(cc)   (cc >= GGML_CUDA_CC_RDNA1 && cc < GGML_CUDA_CC_RDNA2)
#define GGML_CUDA_CC_IS_RDNA2(cc)   (cc >= GGML_CUDA_CC_RDNA2 && cc < GGML_CUDA_CC_RDNA3)
#define GGML_CUDA_CC_IS_RDNA3_0(cc) (cc >= GGML_CUDA_CC_RDNA3 && cc < GGML_CUDA_CC_RDNA3_5)
#define GGML_CUDA_CC_IS_RDNA3_5(cc) (cc >= GGML_CUDA_CC_RDNA3_5 && cc < GGML_CUDA_CC_RDNA4_M)
#define GGML_CUDA_CC_IS_RDNA3(cc)   (GGML_CUDA_CC_IS_RDNA3_0(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc))
#define GGML_CUDA_CC_IS_RDNA4_M(cc) (cc >= GGML_CUDA_CC_RDNA4_M && cc < GGML_CUDA_CC_RDNA4)
#define GGML_CUDA_CC_IS_RDNA4(cc)   (cc >= GGML_CUDA_CC_RDNA4)
#define GGML_CUDA_CC_IS_GCN_APU(cc) ((cc) == GGML_CUDA_CC_GFX909 || (cc) == GGML_CUDA_CC_GFX90C)
#define GGML_CUDA_CC_IS_GCN(cc)     ((cc > GGML_CUDA_CC_OFFSET_AMD && cc < GGML_CUDA_CC_CDNA1) || GGML_CUDA_CC_IS_GCN_APU(cc))
#define GGML_CUDA_CC_IS_CDNA(cc)    (!GGML_CUDA_CC_IS_GCN_APU(cc) && cc >= GGML_CUDA_CC_CDNA1 && cc < GGML_CUDA_CC_RDNA1)
#define GGML_CUDA_CC_IS_CDNA1(cc)   (GGML_CUDA_CC_IS_CDNA(cc) && cc >= GGML_CUDA_CC_CDNA1 && cc < GGML_CUDA_CC_CDNA2)
#define GGML_CUDA_CC_IS_CDNA2(cc)   (GGML_CUDA_CC_IS_CDNA(cc) && cc >= GGML_CUDA_CC_CDNA2 && cc < GGML_CUDA_CC_CDNA3)
#define GGML_CUDA_CC_IS_CDNA3(cc)   (GGML_CUDA_CC_IS_CDNA(cc) && cc >= GGML_CUDA_CC_CDNA3 && cc < GGML_CUDA_CC_CDNA4)
#define GGML_CUDA_CC_IS_CDNA4(cc)   (GGML_CUDA_CC_IS_CDNA(cc) && cc >= GGML_CUDA_CC_CDNA4 && cc < GGML_CUDA_CC_RDNA1)

// Moore Threads
#define MUSART_HMASK 40300 // MUSA rc4.3, min. ver. for half2 -> uint mask comparisons

#define GGML_CUDA_CC_QY1 (GGML_CUDA_CC_OFFSET_MTHREADS + 0x210) // MTT S80, MTT S3000
#define GGML_CUDA_CC_QY2 (GGML_CUDA_CC_OFFSET_MTHREADS + 0x220) // MTT S4000
#define GGML_CUDA_CC_PH1 (GGML_CUDA_CC_OFFSET_MTHREADS + 0x310) // MTT S5000

#define GGML_CUDA_CC_IS_MTHREADS(cc) (cc >= GGML_CUDA_CC_OFFSET_MTHREADS && cc < GGML_CUDA_CC_OFFSET_AMD)
#define GGML_CUDA_CC_IS_QY1(cc)      (cc >= GGML_CUDA_CC_QY1 && cc < GGML_CUDA_CC_QY2)
#define GGML_CUDA_CC_IS_QY2(cc)      (cc >= GGML_CUDA_CC_QY2 && cc < GGML_CUDA_CC_PH1)
#define GGML_CUDA_CC_IS_PH1(cc)      (cc >= GGML_CUDA_CC_PH1)

#if !defined(GGML_USE_HIP) && (defined(GGML_USE_MUSA) || CUDART_VERSION >= 11070)
#    define GGML_CUDA_USE_CUB
#endif  // !defined(GGML_USE_HIP) && (defined(GGML_USE_MUSA) || CUDART_VERSION >= 11070)

// PDL host-side support (cudaLaunchKernelEx) requires CUDART >= 11.8.
// However, this has been bugged in CTK < 12.3 for MSVC builds, see
// https://github.com/ggml-org/llama.cpp/pull/22522#discussion_r3302393293
// __CUDA_ARCH__  is undefined in host passes; GPU arch check happens in device-side code.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && \
    (CUDART_VERSION >= 12030 || (!(defined(_MSC_VER) && !defined(__clang__)) && CUDART_VERSION >= 11080))
#    define GGML_CUDA_USE_PDL
#endif  // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (CUDART_VERSION >= 12030 || (!(defined(_MSC_VER) && !defined(__clang__)) && CUDART_VERSION >= 11080))

// the other launch attribute cudaLaunchKernelEx carries: an L2 access policy window (ggml_cuda_kernel_launch_params)
#if defined(GGML_CUDA_USE_PDL)
#    define GGML_CUDA_USE_L2_WINDOW
#endif  // defined(GGML_CUDA_USE_PDL)
constexpr ggml_cuda_thread_mask_t GGML_CUDA_FULL_THREAD_MASK = (ggml_cuda_thread_mask_t)0xffffffffffffffffULL;

static __device__ __forceinline__ void ggml_cuda_syncwarp() {
#ifndef GGML_USE_HIP
    __syncwarp();
#endif // GGML_USE_HIP
}

static __device__ __forceinline__ void ggml_cuda_prefetch_l2(const void * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#else
    GGML_UNUSED(p);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

// SM80+ L2 eviction policy helpers for streamed weights and cold KV reads.
static __device__ __forceinline__ uint64_t ggml_cuda_l2_policy_evict_first() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0;
#endif
}

static __device__ __forceinline__ int2 ggml_cuda_ldg_64_evict_first(const int2 * p, const uint64_t policy) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    int2 out;
    asm volatile("ld.global.L2::cache_hint.v2.b32 {%0, %1}, [%2], %3;"
        : "=r"(out.x), "=r"(out.y) : "l"(p), "l"(policy));
    return out;
#else
    GGML_UNUSED(policy);
    return *p;
#endif
}

static __device__ __forceinline__ int4 ggml_cuda_ldg_128_evict_first(const int4 * p, const uint64_t policy) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    int4 out;
    asm volatile("ld.global.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w) : "l"(p), "l"(policy));
    return out;
#else
    GGML_UNUSED(policy);
    return *p;
#endif
}

// SM120 native 256-bit global load/store (requires 32-byte aligned pointer).
static __device__ __forceinline__ void ggml_cuda_ldg_256_evict_first(const void * p, const uint64_t policy, int4 & lo, int4 & hi) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL
    asm volatile("ld.global.L2::cache_hint.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w), "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(p), "l"(policy));
#else
    const int4 * p4 = (const int4 *) p;
    lo = ggml_cuda_ldg_128_evict_first(p4 + 0, policy);
    hi = ggml_cuda_ldg_128_evict_first(p4 + 1, policy);
#endif
}

static __device__ __forceinline__ void ggml_cuda_ldg_256(const void * p, int4 & lo, int4 & hi) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL
    asm volatile("ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w), "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(p));
#else
    const int4 * p4 = (const int4 *) p;
    lo = p4[0];
    hi = p4[1];
#endif
}

static __device__ __forceinline__ void ggml_cuda_stg_256(void * p, const int4 lo, const int4 hi) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL
    asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
        :: "l"(p), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w), "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w)
        : "memory");
#else
    int4 * p4 = (int4 *) p;
    p4[0] = lo;
    p4[1] = hi;
#endif
}

static __device__ __forceinline__ void ggml_cuda_pdl_sync() {
#if defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    cudaGridDependencySynchronize();
#endif // defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}

static __device__ __forceinline__ void ggml_cuda_pdl_lc() {
#if defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    cudaTriggerProgrammaticLaunchCompletion();
#endif // defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}

// [p, p + nbytes), shrunk to the whole 16-byte units inside it, into L2 with nothing to wait on: a hint, which a kernel
// can issue before its PDL wait for data no kernel still running writes, so DRAM streams it under those kernels
// (cp.async.bulk.prefetch, sm_90 on; nothing below it). No result depends on it: L2 is where writes become coherent.
static __device__ __forceinline__ void ggml_cuda_prefetch_l2(const void * p, const int64_t nbytes) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    const uintptr_t b = ((uintptr_t) p + 15) & ~(uintptr_t) 15;
    const uintptr_t e = ((uintptr_t) p + nbytes) & ~(uintptr_t) 15;
    if (b < e) {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((uint64_t) b), "r"((uint32_t) (e - b)) : "memory");
    }
#else
    GGML_UNUSED_VARS(p, nbytes);
#endif
}

// A handoff between two kernels in flight together under PDL, one writing what the other reads before its dependency
// wait. In the PTX memory model a write reaches a thread of another grid only through a release that the reader's acquire
// reads from (or a barrier, or a fence.sc); griddepcontrol.wait makes a prerequisite grid's writes visible to the waiting
// grid alone, so a chain of waits proves nothing to a grid further on. The writer's threads end their stores with a block
// barrier and one of them adds with release semantics (cumulative over what the barrier ordered before it); the reader's
// thread loads with acquire semantics, then a block barrier hands the order on to its block.
static __device__ __forceinline__ void ggml_cuda_red_release_add(unsigned int * p, const unsigned int v) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    __threadfence();
    atomicAdd(p, v);
#endif
}

static __device__ __forceinline__ unsigned int ggml_cuda_ld_acquire(const unsigned int * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    unsigned int v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    const unsigned int v = atomicAdd((unsigned int *) p, 0u);
    __threadfence();
    return v;
#endif
}

#ifdef __CUDA_ARCH_LIST__
constexpr bool ggml_cuda_has_arch_impl(int) {
    return false;
}

template<class ... Archs>
constexpr bool ggml_cuda_has_arch_impl(const int arch, const int first, Archs... rest) {
    return arch == first || ggml_cuda_has_arch_impl(arch, rest...);
}

constexpr bool ggml_cuda_has_arch(const int arch) {
    return ggml_cuda_has_arch_impl(arch, __CUDA_ARCH_LIST__);
}

constexpr int ggml_cuda_highest_compiled_arch_impl(const int /*arch*/, const int cur) {
    if (cur == 0) {
        return -1;
    }
    return cur;
}

template<class ... Archs>
constexpr int ggml_cuda_highest_compiled_arch_impl(const int arch, const int cur, const int first, Archs... rest) {
    if (first <= arch && first > cur) {
        return ggml_cuda_highest_compiled_arch_impl(arch, first, rest...);
    } else {
        return ggml_cuda_highest_compiled_arch_impl(arch, cur, rest...);
    }
}

constexpr int ggml_cuda_highest_compiled_arch(const int arch) {
    return ggml_cuda_highest_compiled_arch_impl(arch, 0, __CUDA_ARCH_LIST__);
}
#else
static int ggml_cuda_highest_compiled_arch(const int arch) {
    return arch;
}
#endif // __CUDA_ARCH_LIST__

// ---------------------------------------------------------------------------------------------------------

#define MATRIX_ROW_PADDING 512 // last row of quant. matrices is a multiple of this to avoid out-of-bounds memory accesses

#define GGML_CUDA_MAX_STREAMS 8

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg);

#define CUDA_CHECK_GEN(err, success, error_fn)                                      \
     do {                                                                           \
        auto err_ = (err);                                                          \
        if (err_ != (success)) {                                                    \
            ggml_cuda_error(#err, __func__, __FILE__, __LINE__, error_fn(err_));    \
        }                                                                           \
    } while (0)

#define CUDA_CHECK(err) CUDA_CHECK_GEN(err, cudaSuccess, cudaGetErrorString)


#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

#if !defined(GGML_USE_HIP)
#    define CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes)                                                       \
        do {                                                                                                   \
            static bool shared_memory_limit_raised[GGML_CUDA_MAX_DEVICES] = { false };                         \
            const int   id                                                = ggml_cuda_get_device();            \
            if (!shared_memory_limit_raised[id]) {                                                             \
                CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes)); \
                shared_memory_limit_raised[id] = true;                                                         \
            }                                                                                                  \
        } while (0)
#else
#    define CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes) \
        do {                                             \
            GGML_UNUSED(nbytes);                         \
        } while (0)
#endif // !defined(GGML_USE_HIP)

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
#define GGML_CUDA_ASSUME(x) __builtin_assume(x)
#else
#define GGML_CUDA_ASSUME(x)
#endif // CUDART_VERSION >= 11010

#if (!defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)) || (defined(GGML_USE_HIP) && !defined(GGML_HIP_NO_VMM))
#define GGML_USE_VMM
#endif // (!defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)) || (defined(GGML_USE_HIP) && !defined(GGML_HIP_NO_VMM))

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
#define FP16_AVAILABLE
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL

#if defined(FP16_AVAILABLE) && __CUDA_ARCH__ != 610
#define FAST_FP16_AVAILABLE
#endif // defined(FP16_AVAILABLE) && __CUDA_ARCH__ != 610

#if defined(GGML_USE_HIP) && defined(CDNA) && !defined(GGML_HIP_NO_MMQ_MFMA)
#define AMD_MFMA_AVAILABLE
#endif // defined(GGML_USE_HIP) && defined(CDNA) && !defined(GGML_HIP_NO_MMQ_MFMA)

#if defined(GGML_USE_HIP) && (defined(RDNA4) || defined(RDNA4_M))
#define AMD_WMMA_128B_AVAILABLE
#endif // defined(GGML_USE_HIP) && (defined(RDNA4) || defined(RDNA4_M))

#if defined(GGML_USE_HIP) && defined(RDNA3)
#define AMD_WMMA_256B_AVAILABLE
#endif // defined(GGML_USE_HIP) && defined(RDNA3)

#if defined(AMD_WMMA_128B_AVAILABLE) || defined(AMD_WMMA_256B_AVAILABLE)
#define AMD_WMMA_AVAILABLE
#endif // defined(AMD_WMMA_128B_AVAILABLE) || defined(AMD_WMMA_256B_AVAILABLE)

// The Volta instructions are in principle available on Turing or newer but they are effectively unusable:
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
#define VOLTA_MMA_AVAILABLE
#endif // !defined(GGML_USE_HIP) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
#define TURING_MMA_AVAILABLE
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
#define AMPERE_MMA_AVAILABLE
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL && __CUDA_ARCH__ < GGML_CUDA_CC_RUBIN
#    define BLACKWELL_MMA_AVAILABLE
#endif // !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
#define CP_ASYNC_AVAILABLE
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

#if !defined(GGML_CUDA_NO_FA) && !(defined(GGML_USE_MUSA) && __MUSA_ARCH__ < 220)
#define FLASH_ATTN_AVAILABLE
#endif // !defined(GGML_CUDA_NO_FA) && !(defined(GGML_USE_MUSA) && __MUSA_ARCH__ < 220)

static bool fp16_available(const int cc) {
    return ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_PASCAL ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_PH1);
}

static bool fast_fp16_available(const int cc) {
    return GGML_CUDA_CC_IS_AMD(cc) ||
        (GGML_CUDA_CC_IS_NVIDIA(cc) && fp16_available(cc) && ggml_cuda_highest_compiled_arch(cc) != 610) ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && fp16_available(cc));
}

// To be used for feature selection of external libraries, e.g. cuBLAS.
static bool fast_fp16_hardware_available(const int cc) {
    return (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc != 610) || GGML_CUDA_CC_IS_AMD(cc) ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_QY2);
}

// To be used for feature selection of external libraries, e.g. cuBLAS.
static bool fp16_mma_hardware_available(const int cc) {
    return (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA) ||
        GGML_CUDA_CC_IS_CDNA(cc) || GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_RDNA4(cc) ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_QY2);
}

// To be used for feature selection of external libraries, e.g. cuBLAS.
static bool fast_bf16_hardware_available(const int cc) {
        return (GGML_CUDA_CC_IS_AMD(cc) && (cc >= GGML_CUDA_CC_RDNA3 || GGML_CUDA_CC_IS_CDNA(cc)))
            || (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE);
}

static bool bf16_mma_hardware_available(const int cc) {
    return (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE) ||
        GGML_CUDA_CC_IS_CDNA(cc) || cc >= GGML_CUDA_CC_RDNA3 ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_PH1);
}

static bool fp32_mma_hardware_available(const int cc) {
    return GGML_CUDA_CC_IS_CDNA(cc);
}

static bool amd_mfma_available(const int cc) {
#if !defined(GGML_HIP_NO_MMQ_MFMA)
    return GGML_CUDA_CC_IS_CDNA(cc);
#else
    return false;
#endif //!defined(GGML_HIP_NO_MMQ_MFMA)
}

static bool amd_wmma_available(const int cc) {
    return GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
}

static bool volta_mma_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_VOLTA;
}

static bool turing_mma_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_TURING;
}

static bool ampere_mma_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
}

static bool cp_async_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
}

static bool blackwell_mma_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_BLACKWELL &&
           ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_RUBIN;
}

static bool fp8_mma_hardware_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_ADA_LOVELACE && cc < GGML_CUDA_CC_RUBIN;
}

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

// Whether the tensor's data address is a multiple of `alignment`, also while the tensor is not allocated yet, as when
// the scheduler asks supports_op: every buffer places a tensor that is not a view at a multiple of TENSOR_ALIGNMENT or
// more, so the address of a view is aligned as its offset into the tensor it views is.
static bool ggml_cuda_data_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr && alignment <= TENSOR_ALIGNMENT);
    if (tensor->data != nullptr) {
        return reinterpret_cast<uintptr_t>(tensor->data) % alignment == 0;
    }
    if (tensor->view_src != nullptr && tensor->view_src->data != nullptr) {
        return (reinterpret_cast<uintptr_t>(tensor->view_src->data) + tensor->view_offs) % alignment == 0;
    }
    return tensor->view_offs % alignment == 0;
}

static constexpr __device__ int ggml_cuda_get_physical_warp_size() {
#if defined(GGML_USE_HIP) && (defined(__GFX9__) || defined(__GFX8__))
    return 64;
#else
    return 32;
#endif // defined(GGML_USE_HIP) && (defined(__GFX9__) || defined(__GFX8__))
}

// Maximum number of bytes that can be copied in a single instruction.
static constexpr __device__ int ggml_cuda_get_max_cpy_bytes() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return 16;
#else
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    return 16;
#else
    return 8;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl(T value, int src_lane, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_sync(mask, value, src_lane, width);
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl_up(T value, unsigned delta, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_up_sync(mask, value, delta, width);
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl_xor(T value, int lane_mask, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_xor_sync(mask, value, lane_mask, width);
}

static __device__ __forceinline__ ggml_cuda_thread_mask_t ggml_cuda_ballot(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __ballot_sync(mask, predicate);
}

static __device__ __forceinline__ int ggml_cuda_popc(ggml_cuda_thread_mask_t x) {
    static_assert(sizeof(ggml_cuda_thread_mask_t) == 4 || sizeof(ggml_cuda_thread_mask_t) == 8, "unsupported thread mask type");
    if constexpr (sizeof(ggml_cuda_thread_mask_t) == 4) {
        return __popc(x);
    } else {
        return __popcll(x);
    }
}
template<typename T> static __device__ __forceinline__ int ggml_cuda_popc(T x) = delete; // Makes implicit type casts result in an error.

static __device__ __forceinline__ int ggml_cuda_all(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __all_sync(mask, predicate);
}

static __device__ __forceinline__ int ggml_cuda_any(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __any_sync(mask, predicate);
}

[[noreturn]]
static __device__ void no_device_code(
    const char * file_name, const int line, const char * function_name, const int arch, const char * arch_list) {

#if defined(GGML_USE_HIP)
    printf("%s:%d: ERROR: HIP kernel %s has no device code compatible with HIP arch %d.\n",
           file_name, line, function_name, arch);
    GGML_UNUSED(arch_list);
#else
    printf("%s:%d: ERROR: CUDA kernel %s has no device code compatible with CUDA arch %d. ggml-cuda.cu was compiled for: %s\n",
           file_name, line, function_name, arch, arch_list);
#endif // defined(GGML_USE_HIP)
    __trap();

    GGML_UNUSED(no_device_code); // suppress unused function warning
}

#ifdef __CUDA_ARCH__
#define NO_DEVICE_CODE no_device_code(__FILE__, __LINE__, __FUNCTION__, __CUDA_ARCH__, STRINGIZE(__CUDA_ARCH_LIST__))
#else
#define NO_DEVICE_CODE //GGML_ABORT("NO_DEVICE_CODE not valid in host code.")
#endif // __CUDA_ARCH__

// The compiler is always able to unroll loops if they contain continue expressions.
// In such cases loop unrolling can still be achieved via recursion:
template <int n>
struct ggml_cuda_unroll {
    template <typename Func, typename... Args>
    __device__ void operator()(const Func & f, Args... args) const {
        f(n - 1, args...);
        ggml_cuda_unroll<n - 1>{}(f, args...);
    }
};

template <>
struct ggml_cuda_unroll<1> {
    template <typename Func, typename... Args>
    __device__ void operator()(const Func & f, Args... args) const {
        f(0, args...);
    }
};

template<int width = WARP_SIZE>
static __device__ __forceinline__ int warp_reduce_sum(int x) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    return __reduce_add_sync(GGML_CUDA_FULL_THREAD_MASK, x);
#else
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        x += ggml_cuda_shfl_xor(x, offset, width);
    }
    return x;
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        x += ggml_cuda_shfl_xor(x, offset, width);
    }
    return x;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float2 warp_reduce_sum(float2 a) {
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        a.x += ggml_cuda_shfl_xor(a.x, offset, width);
        a.y += ggml_cuda_shfl_xor(a.y, offset, width);
    }
    return a;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_reduce_sum(half2 a) {
#ifdef FP16_AVAILABLE
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        a = __hadd2(a, ggml_cuda_shfl_xor(a, offset, width));
    }
    return a;

#else
    NO_DEVICE_CODE;
    return a;
#endif // FP16_AVAILABLE
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ int warp_reduce_all(int x) {
    if (width == ggml_cuda_get_physical_warp_size()) {
        return ggml_cuda_all(x);
    } else {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x = ggml_cuda_shfl_xor(x, offset, width) && x;
        }
        return x;
    }
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ int warp_reduce_any(int x) {
    if (width == ggml_cuda_get_physical_warp_size()) {
        return ggml_cuda_any(x);
    } else {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x = ggml_cuda_shfl_xor(x, offset, width) || x;
        }
        return x;
    }
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float warp_reduce_max(float x) {
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        x = fmaxf(x, ggml_cuda_shfl_xor(x, offset, width));
    }
    return x;
}

template<typename T, int width = WARP_SIZE>
static __device__ __forceinline__ T warp_prefix_inclusive_sum(T x) {
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const T t = ggml_cuda_shfl_up(x, offset, width);
        if (lane_id >= offset) {
            x += t;
        }
    }
    return x;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float2 warp_prefix_inclusive_sum(float2 a) {
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const float t_x = ggml_cuda_shfl_up(a.x, offset, width);
        const float t_y = ggml_cuda_shfl_up(a.y, offset, width);
        if (lane_id >= offset) {
            a.x += t_x;
            a.y += t_y;
        }
    }
    return a;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_prefix_inclusive_sum(half2 a) {
#ifdef FP16_AVAILABLE
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const half2 t = ggml_cuda_shfl_up(a, offset, width);
        if (lane_id >= offset) {
            a = __hadd2(a, t);
        }
    }
    return a;

#else
    NO_DEVICE_CODE;
    return a;
#endif // FP16_AVAILABLE
}

enum class block_reduce_method {
    MAX,
    SUM,
};

template<block_reduce_method method_t, typename T>
struct block_reduce_policy;

template <typename T, typename... Ts>
inline constexpr bool is_any = (std::is_same_v<T, Ts> || ...);

template<typename...>
inline constexpr bool ggml_cuda_dependent_false_v = false;

template <typename T> struct block_reduce_policy<block_reduce_method::SUM, T> {
    static __device__ T reduce(T val) {
        if constexpr(is_any<T, float, float2, half2, int>) {
            return warp_reduce_sum(val);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce sum");
        }
    }

    static __device__ T sentinel() {
        if constexpr (std::is_same_v<T, float>) {
            return 0.0f;
        } else if constexpr (std::is_same_v<T, float2>) {
            return make_float2(0.0f, 0.0f);
        } else if constexpr (std::is_same_v<T, half2>) {
            return make_half2(0.0f, 0.0f);
        } else if constexpr (std::is_same_v<T, int>) {
            return 0;
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce sum");
        }
    }
};

template <typename T> struct block_reduce_policy<block_reduce_method::MAX, T> {
    static __device__ T reduce(T val) {
        if constexpr (is_any<T, float, half2>) {
            return warp_reduce_max(val);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce max");
        }
    }

    static __device__ T sentinel() {
        if constexpr (std::is_same_v<T, float>) {
            return -INFINITY;
        } else if constexpr (std::is_same_v<T, half2>) {
            return make_half2(-INFINITY, -INFINITY);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce max");
        }
    }
};

template <block_reduce_method reduce_method_t, const unsigned int block_size_template = 0, typename T>
static __device__ T block_reduce(T val, [[maybe_unused]] T * shared_vals) {
    // for multi-warp reductions, callers must not reuse shared_vals until all reads from this invocation have completed
    val                           = block_reduce_policy<reduce_method_t, T>::reduce(val);
    const unsigned int block_size = block_size_template == 0 ? blockDim.x : block_size_template;
    if (block_size > WARP_SIZE) {
        assert((block_size <= 1024) && (block_size % WARP_SIZE) == 0);
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            shared_vals[warp_id] = val;
        }
        __syncthreads();
        val = block_reduce_policy<reduce_method_t, T>::sentinel();
        if (lane_id < (static_cast<int>(block_size) / WARP_SIZE)) {
            val = shared_vals[lane_id];
        }
        return block_reduce_policy<reduce_method_t, T>::reduce(val);
    }

    return val;
}

static __device__ __forceinline__ half ggml_cuda_hmax(const half a, const half b) {
#ifdef FP16_AVAILABLE

#if !defined(GGML_USE_HIP) && CUDART_VERSION < CUDART_HMAX
    return __float2half(fmaxf(__half2float(a), __half2float(b)));
#else
    return __hmax(a, b);
#endif // !defined(GGML_USE_HIP) && CUDART_VERSION < CUDART_HMAX

#else
   NO_DEVICE_CODE;
   GGML_UNUSED(b);
   return a;
#endif // FP16_AVAILABLE
}

static __device__ __forceinline__ half2 ggml_cuda_hmax2(const half2 a, const half2 b) {
#if defined(GGML_USE_HIP)
    return half2(__hmax(a.x, b.x), __hmax(a.y, b.y));
#elif CUDART_VERSION >= CUDART_HMAX
    return __hmax2(a, b);
#else
    half2 ret;
    reinterpret_cast<half&>(ret.x) = __float2half(fmaxf( __low2float(a),  __low2float(b)));
    reinterpret_cast<half&>(ret.y) = __float2half(fmaxf(__high2float(a), __high2float(b)));
    return ret;
#endif
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_reduce_max(half2 x) {
#pragma unroll
   for (int offset = width/2; offset > 0; offset >>= 1) {
       x = ggml_cuda_hmax2(x, ggml_cuda_shfl_xor(x, offset, width));
   }
   return x;
}

#if (defined(CUDART_VERSION) && CUDART_VERSION < CUDART_HMASK) || defined(GGML_USE_HIP) || \
    (defined(MUSART_VERSION) && MUSART_VERSION < MUSART_HMASK)
static __device__ __forceinline__ uint32_t __hgt2_mask(const half2 a, const half2 b) {
    const uint32_t mask_low  = 0x0000FFFF * (float( __low2half(a)) > float( __low2half(b)));
    const uint32_t mask_high = 0xFFFF0000 * (float(__high2half(a)) > float(__high2half(b)));
    return mask_low | mask_high;
}
#endif // (defined(CUDART_VERSION) && CUDART_VERSION < CUDART_HMASK) || defined(GGML_USE_HIP) || (defined(MUSART_VERSION) && MUSART_VERSION < MUSART_HMASK)

static __device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) {
#if defined(GGML_USE_HIP)
#if defined(CDNA) || defined(RDNA2) || defined(__gfx906__)
    c = __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4)
    c = __builtin_amdgcn_sudot4( true, a, true, b, c, false);
#elif defined(RDNA1) || defined(__gfx900__)
    int tmp1;
    int tmp2;
    asm("\n \
        v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:BYTE_0 \n \
        v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:BYTE_1 \n \
        v_add3_u32 %0, %1, %2, %0 \n \
        v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2 src1_sel:BYTE_2 \n \
        v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:BYTE_3 \n \
        v_add3_u32 %0, %1, %2, %0 \n \
        "
        : "+v"(c), "=&v"(tmp1), "=&v"(tmp2)
        : "v"(a), "v"(b)
    );
#else
    const int8x4_t va = reinterpret_cast<const int8x4_t&>(a);
    const int8x4_t vb = reinterpret_cast<const int8x4_t&>(b);
    c += va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] + va[3] * vb[3];
#endif
    return c;

#else // defined(GGML_USE_HIP)

#if __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A || defined(GGML_USE_MUSA)
    return __dp4a(a, b, c);
#else // __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A || defined(GGML_USE_MUSA)
    const int8_t * a8 = (const int8_t *) &a;
    const int8_t * b8 = (const int8_t *) &b;
    return c + a8[0]*b8[0] + a8[1]*b8[1] + a8[2]*b8[2] + a8[3]*b8[3];
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A || defined(GGML_USE_MUSA)

#endif // defined(GGML_USE_HIP)
}

static __device__ __forceinline__ void ggml_cuda_mad(float & acc, const float v, const float u) {
    acc += v*u;
}

static __device__ __forceinline__ void ggml_cuda_mad(float & acc, const float2 v, const float2 u) {
    acc += v.x*u.x;
    acc += v.y*u.y;
}

#if defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4) || defined(__gfx906__) || defined(CDNA))
#define V_DOT2_F32_F16_AVAILABLE
#endif // defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4) || defined(__gfx906__) || defined(CDNA))

static __device__ __forceinline__ void ggml_cuda_mad(float & acc, const half2 v, const half2 u) {
#ifdef V_DOT2_F32_F16_AVAILABLE
    asm volatile("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(v), "v"(u));
#else
#ifdef FAST_FP16_AVAILABLE
    const float2 tmp = __half22float2(v*u);
    acc += tmp.x + tmp.y;
#else
    const float2 tmpv = __half22float2(v);
    const float2 tmpu = __half22float2(u);
    acc += tmpv.x * tmpu.x;
    acc += tmpv.y * tmpu.y;
#endif // FAST_FP16_AVAILABLE
#endif // V_DOT2_F32_F16_AVAILABLE
}

static __device__ __forceinline__ void ggml_cuda_mad(half2 & acc, const half2 v, const half2 u) {
#ifdef FAST_FP16_AVAILABLE
    acc += v*u;
#else
    const float2 tmpv = __half22float2(v);
    const float2 tmpu = __half22float2(u);
    float2 tmpacc = __half22float2(acc);
    tmpacc.x += tmpv.x * tmpu.x;
    tmpacc.y += tmpv.y * tmpu.y;
    acc = make_half2(tmpacc.x, tmpacc.y);
#endif // FAST_FP16_AVAILABLE
}

// Aligned memory transfers of 8/16 bytes can be faster than 2 transfers with 4 bytes, especially on AMD.
// Important: do not use this function if dst and src both point at registers.
//     Due to the strict aliasing rule the compiler can do incorrect optimizations if src and dst have different types.
//     The function is intended for copies between registers and SRAM/VRAM to make the compiler emit the right instructions.
//     If dst and src point at different address spaces then they are guaranteed to not be aliased.
template <int nbytes, int alignment = 0>
static __device__ __forceinline__ void ggml_cuda_memcpy_1(void * __restrict__ dst, const void * __restrict__ src) {
    static_assert(
        nbytes <= ggml_cuda_get_max_cpy_bytes() || alignment == 0,
        "You are misusing the alignment parameter for ggml_cuda_memcpy_1. "
        "The intent is for the parameter is only as a workaround if either one of the pointers is not properly aligned. "
        "If you use it to do more bytes per copy than ggml_cuda_max_cpy_bytes() the reads and writes may not be coalesced. "
        "Call ggml_cuda_memcpy_1 in a loop instead.");
    if constexpr (alignment != 0) {
        static_assert(nbytes % alignment == 0, "bad alignment");
    }
    constexpr int nb_per_cpy = alignment == 0 ? nbytes : alignment;

#pragma unroll
    for (int i = 0; i < nbytes/nb_per_cpy; ++i) {
        if constexpr (nb_per_cpy == 1) {
            ((char *) dst)[i] = ((const char *) src)[i];
        } else if constexpr (nb_per_cpy == 2) {
            ((short *) dst)[i] = ((const short *) src)[i];
        } else if constexpr (nb_per_cpy == 4) {
            ((int *) dst)[i] = ((const int *) src)[i];
        } else if constexpr (nb_per_cpy == 8) {
            ((int2 *) dst)[i] = ((const int2 *) src)[i];
        } else if constexpr (nb_per_cpy == 16) {
            ((int4 *) dst)[i] = ((const int4 *) src)[i];
        } else {
            static_assert(nbytes == 0 && nbytes == -1, "bad nbytes");
        }
    }
}

static __device__ __forceinline__ float ggml_cuda_e8m0_to_fp32(uint8_t x) {
#if CUDART_VERSION >= 12080
    const nv_bfloat16 e = __nv_cvt_e8m0_to_bf16raw(x);
    return (float) e;
#else
    uint32_t bits;
    if (x == 0) {
        bits = 0x00400000;
    } else {
        bits = (uint32_t) x << 23;
    }

    float result;
    memcpy(&result, &bits, sizeof(float));
    return result;
#endif // CUDART_VERSION >= 12050
}

static __device__ __forceinline__ float ggml_cuda_ue4m3_to_fp32(uint8_t x) {
#if defined(GGML_USE_HIP) && defined(CDNA3) && defined(FP8_AVAILABLE)
    // ROCm does not support fp8 in software on devices with fp8 hardware,
    // but CDNA3 supports only e4m3_fnuz (no inf).
    const uint32_t bits = x * (x != 0x7F && x != 0xFF); // Convert NaN to 0.0f to match CPU implementation.
    const __hip_fp8_e4m3_fnuz xf = *reinterpret_cast<const __hip_fp8_e4m3_fnuz *>(&bits);
    return static_cast<float>(xf) / 2;
#else
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP)
    const uint32_t bits = x * (x != 0x7F && x != 0xFF); // Convert NaN to 0.0f to match CPU implementation.
    const __nv_fp8_e4m3 xf = *reinterpret_cast<const __nv_fp8_e4m3 *>(&bits);
    return static_cast<float>(xf) / 2;
#else
    if (x == 0 || (x == 0x7F && x != 0xFF)) { // Convert NaN to 0.0f
        return 0.0f;
    }
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    float raw;
    if (exp == 0) {
        raw = ldexpf((float) man, -9);
    } else {
        raw = ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    }
    return static_cast<float>(raw / 2);
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP)
#endif // defined(GGML_USE_HIP) && defined(CDNA3) && defined(FP8_AVAILABLE) && HIP_VERSION >= 60200000
}

static __host__ __device__ __forceinline__ float ggml_cuda_f8_e4m3_to_fp32(uint8_t x) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    __nv_fp8_e4m3 xf;
    xf.__x = x;
    return static_cast<float>(xf);
#else
    const uint8_t magnitude = x & 0x7F;
    if (magnitude == 0x7F) {
        return NAN;
    }

    const int exp = (magnitude >> 3) & 0x0F;
    const int man = magnitude & 0x07;
    float value;
    if (exp == 0) {
        value = ldexpf((float) man, -9);
    } else {
        value = ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    }
    return x & 0x80 ? -value : value;
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

static __host__ __device__ __forceinline__ uint8_t ggml_cuda_fp32_to_f8_e4m3(float x) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
#elif !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__MUSA_ARCH__)
    // ggml_cuda_cast also runs on the host, where __float2int_rn is not available.
    return ggml_fp32_to_f8_e4m3(x);
#else
    const uint8_t sign = signbit(x) ? 0x80 : 0;
    x = fabsf(x);

    if (isnan(x)) {
        return sign | 0x7F;
    }
    if (x == 0.0f) {
        return sign;
    }
    if (isinf(x) || x >= 448.0f) {
        return sign | 0x7E;
    }
    if (x < 0.015625f) {
        return sign | (uint8_t) __float2int_rn(x * 512.0f);
    }

    int exp;
    const float mantissa = frexpf(x, &exp) * 2.0f;
    int encoded_exp = exp + 6;
    int encoded_man = __float2int_rn((mantissa - 1.0f) * 8.0f);
    if (encoded_man == 8) {
        encoded_man = 0;
        encoded_exp++;
    }
    if (encoded_exp > 15 || (encoded_exp == 15 && encoded_man > 6)) {
        return sign | 0x7E;
    }
    return sign | (uint8_t) (encoded_exp << 3) | (uint8_t) encoded_man;
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

static __device__ __forceinline__ uint8_t ggml_cuda_fp32_to_ue4m3(float x) {
#if defined(BLACKWELL_MMA_AVAILABLE) // This is used for NVFP4 subblock scale quantizations only
    if (!(x > 0.0f)) {
        return 0;
    }
    const __nv_fp8_e4m3 xf(x);
    return xf.__x;
#else
     GGML_UNUSED(x);
     NO_DEVICE_CODE; // Used only for NVFP4 Scales for Activations, only for Blackwell
#endif // defined(BLACKWELL_MMA_AVAILABLE)
}

__device__ __forceinline__ uint8_t ggml_cuda_float_to_fp4_e2m1(float x, float e) {
    const uint8_t sign_bit = (x < 0.0f) << 3;
    float         ax       = fabsf(x) * e;

    // Positive LUT
    static constexpr float pos_lut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };

    int   best_i   = 0;
    float best_err = fabsf(ax - pos_lut[0]);

#pragma unroll
    for (int i = 1; i < 8; ++i) {
        const float err = fabsf(ax - pos_lut[i]);
        if (err < best_err) {
            best_err = err;
            best_i   = i;
        }
    }

    return static_cast<uint8_t>(best_i | sign_bit);
}

// See https://gmplib.org/~tege/divcnst-pldi94.pdf figure 4.1.
// Precompute mp (m' in the paper) and L such that division
// can be computed using a multiply (high 32b of 64b result)
// and a shift:
//
// n/d = (mulhi(n, mp) + n) >> L;
static const uint3 init_fastdiv_values(uint64_t d_64) {
    GGML_ASSERT(d_64 != 0);
    GGML_ASSERT(d_64 <= std::numeric_limits<uint32_t>::max());

    uint32_t d = (uint32_t)d_64;

    // compute L = ceil(log2(d));
    uint32_t L = 0;
    while (L < 32 && (uint32_t{ 1 } << L) < d) {
        L++;
        if (L == 32) {
            // Shifting uint32_t by 32 to the right is undefined behavior.
            // On NVIDIA it will produce 0.
            // On AMD the value by which is shifted is masked with & 31 so it is shifting by 0 bits.
            GGML_ABORT("undefined behavior in fastdiv");
        }
    }

    uint32_t mp = (uint32_t) ((uint64_t{ 1 } << 32) * ((uint64_t{ 1 } << L) - d) / d + 1);
    // pack divisor as well to reduce error surface
    return make_uint3(mp, L, d);
}

static __device__ __forceinline__ uint32_t fastdiv(uint32_t n, const uint3 fastdiv_values) {
    // expects fastdiv_values to contain <mp, L, divisor> in <x, y, z>
    // fastdiv_values.z is unused and optimized away by the compiler.
    // Compute high 32 bits of n * mp
    const uint32_t hi = __umulhi(n, fastdiv_values.x);
    // add n, apply bit shift
    return (hi + n) >> fastdiv_values.y;
}

static __device__ __forceinline__ uint32_t fastmodulo(uint32_t n, const uint3 fastdiv_values) {
    // expects  fastdiv_values to contain <mp, L, divisor> in <x, y, z> (see init_fastdiv_values)
    return n - fastdiv(n, fastdiv_values) * fastdiv_values.z;
}

// Calculate both division and modulo at once, returns <n/divisor, n%divisor>
static __device__ __forceinline__ uint2 fast_div_modulo(uint32_t n, const uint3 fastdiv_values) {
    // expects  fastdiv_values to contain <mp, L, divisor> in <x, y, z> (see init_fastdiv_values)
    const uint32_t div_val = fastdiv(n, fastdiv_values);
    const uint32_t mod_val = n - div_val * fastdiv_values.z;
    return make_uint2(div_val, mod_val);
}

typedef void (*dequantize_kernel_t)(const void * vx, const int64_t ib, const int iqs, float2 & v);

template<typename dst_t>
using dequantize_kq_t = void (*)(const void * vx, const int64_t ib, dst_t * y, const int tid);

static __device__ __forceinline__ float get_alibi_slope(
    const float max_bias, const uint32_t h, const uint32_t n_head_log2, const float m0, const float m1
) {
    if (max_bias <= 0.0f) {
        return 1.0f;
    }
    const float base = h < n_head_log2 ? m0 : m1;
    const int   exph = h < n_head_log2 ? h + 1 : 2*(h - n_head_log2) + 1;

    return powf(base, exph);
}

template <ggml_type type>
struct ggml_cuda_type_traits;

template<>
struct ggml_cuda_type_traits<GGML_TYPE_F16> {
    static constexpr int qk = 1;
    static constexpr int qr = 1;
    static constexpr int bs = sizeof(ggml_half);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q1_0> {
    static constexpr int qk = QK1_0;
    static constexpr int qr = QR1_0;
    static constexpr int qi = QI1_0;
    static constexpr int bs = sizeof(block_q1_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q2_0> {
    static constexpr int qk = QK2_0;
    static constexpr int qr = QR2_0;
    static constexpr int qi = QI2_0;
    static constexpr int bs = sizeof(block_q2_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_PQ2_0> {
    static constexpr int qk = QK_PQ2_0;
    static constexpr int qr = QR_PQ2_0;
    static constexpr int qi = QI_PQ2_0;
};

// PTQ1_0 packs trits base-3, five per byte, so element order is not positional. It
// follows the CPU codec exactly: a 16-byte chunk of qs, then an 8-byte chunk, then qh
// at four trits per byte. Trits come out by the base-3 remainder recurrence
// t = (v*3)>>8 with v = (v*3)&0xFF, two integer ops per step and no table.
static __device__ __forceinline__ int ptq1_0_trit(const block_ptq1_0 * x, const int e) {
    uint8_t b;
    int n;
    if (e < 80) {                       // qs[0..15], chunk of 16
        b = x->qs[e & 15];              n = e >> 4;
    } else if (e < 120) {               // qs[16..23], chunk of 8
        const int t = e - 80;
        b = x->qs[16 + (t & 7)];        n = t >> 3;
    } else {                            // qh[0..1], four trits per byte
        const int t = e - 120;
        b = x->qh[t & 1];               n = t >> 1;
    }

    uint32_t v = b;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < n) {
            v = (v * 3) & 0xFF;
        }
    }
    return (int) ((v * 3) >> 8) - 1;
}

template<>
struct ggml_cuda_type_traits<GGML_TYPE_PTQ1_0> {
    static constexpr int qk = QK_PTQ1_0;
    static constexpr int qr = QR_PTQ1_0;
    static constexpr int qi = QI_PTQ1_0;
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_0> {
    static constexpr int qk = QK4_0;
    static constexpr int qr = QR4_0;
    static constexpr int qi = QI4_0;
    static constexpr int bs = sizeof(block_q4_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_1> {
    static constexpr int qk = QK4_1;
    static constexpr int qr = QR4_1;
    static constexpr int qi = QI4_1;
    static constexpr int bs = sizeof(block_q4_1);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_0> {
    static constexpr int qk = QK5_0;
    static constexpr int qr = QR5_0;
    static constexpr int qi = QI5_0;
    static constexpr int bs = sizeof(block_q5_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_1> {
    static constexpr int qk = QK5_1;
    static constexpr int qr = QR5_1;
    static constexpr int qi = QI5_1;
    static constexpr int bs = sizeof(block_q5_1);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q8_0> {
    static constexpr int qk = QK8_0;
    static constexpr int qr = QR8_0;
    static constexpr int qi = QI8_0;
    static constexpr int bs = sizeof(block_q8_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_MXFP4> {
    static constexpr int qk = QK_MXFP4;
    static constexpr int qr = QR_MXFP4;
    static constexpr int qi = QI_MXFP4;
    static constexpr int bs = sizeof(block_mxfp4);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_NVFP4> {
    static constexpr int qk = QK_NVFP4;
    static constexpr int qr = QR_NVFP4;
    static constexpr int qi = QI_NVFP4;
    static constexpr int bs = sizeof(block_nvfp4);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q2_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_K;
    static constexpr int qi = QI2_K;
    static constexpr int bs = sizeof(block_q2_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q3_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_K;
    static constexpr int qi = QI3_K;
    static constexpr int bs = sizeof(block_q3_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR4_K;
    static constexpr int qi = QI4_K;
    static constexpr int bs = sizeof(block_q4_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR5_K;
    static constexpr int qi = QI5_K;
    static constexpr int bs = sizeof(block_q5_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q6_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR6_K;
    static constexpr int qi = QI6_K;
    static constexpr int bs = sizeof(block_q6_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_XXS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_XXS;
    static constexpr int qi = QI2_XXS;
    static constexpr int bs = sizeof(block_iq2_xxs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_XS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_XS;
    static constexpr int qi = QI2_XS;
    static constexpr int bs = sizeof(block_iq2_xs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_S;
    static constexpr int qi = QI2_S;
    static constexpr int bs = sizeof(block_iq2_s);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ3_XXS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_XXS;
    static constexpr int qi = QI3_XXS;
    static constexpr int bs = sizeof(block_iq3_xxs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ1_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR1_S;
    static constexpr int qi = QI1_S;
    static constexpr int bs = sizeof(block_iq1_s);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ1_M> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR1_M;
    static constexpr int qi = QI1_M;
    static constexpr int bs = sizeof(block_iq1_m);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ4_NL> {
    static constexpr int qk = QK4_NL;
    static constexpr int qr = QR4_NL;
    static constexpr int qi = QI4_NL;
    static constexpr int bs = sizeof(block_iq4_nl);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ4_XS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR4_XS;
    static constexpr int qi = QI4_XS;
    static constexpr int bs = sizeof(block_iq4_xs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ3_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_S;
    static constexpr int qi = QI3_S;
    static constexpr int bs = sizeof(block_iq3_s);
};

//////////////////////

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
        size_t  l2_bytes;                       // L2 cache (NVIDIA; 0 elsewhere)
        size_t  l2_persist_bytes;               // the most of it a persisting set-aside can take (NVIDIA; 0 elsewhere)
        size_t  l2_window_bytes;                // the largest L2 access policy window (NVIDIA; 0 elsewhere)
        double  dram_gbs;                       // DRAM peak, GB/s, from the memory clock and bus (NVIDIA; 0 elsewhere)
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};
    bool nvlink[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

void ggml_cuda_set_device(int device);
int ggml_cuda_get_device();

bool ggml_cuda_pool_debug_enabled();

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

struct ggml_cuda_graph_key;

#ifdef USE_CUDA_GRAPH
// cudaGraphExecUpdate keeps stale kernel cluster dims (cuBLAS sm90), re-instantiate when they change
// TODO: add a test, fails on H100 (driver 590.48.01, CUDA runtime 12.9.79, cuBLAS 12.9.1.4) for F16 MUL_MAT with
//       ne01 1200 <-> 1040 (k=768, n=1024) between graph updates, see https://github.com/ggml-org/llama.cpp/pull/31284
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
#define USE_CUDA_GRAPH_CLUSTER_CHECK
#endif

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
// cluster dims of a clustered kernel node
struct ggml_cuda_graph_cluster {
    size_t   node;
    uint32_t x, y, z;

    bool operator==(const ggml_cuda_graph_cluster & other) const {
        return node == other.node && x == other.x && y == other.y && z == other.z;
    }
};
#endif
// CUDA graph executable lifetime FSM (Area 3):
// Empty -> Capturing -> Ready -> Executing -> DonorUpdating -> Retiring -> Destroyed
enum class ggml_cuda_graph_exec_state : uint8_t {
    Empty = 0,
    Capturing,
    Ready,
    Executing,
    DonorUpdating,
    Retiring,
    Destroyed,
};

constexpr bool ggml_cuda_graph_exec_can_transition(
        ggml_cuda_graph_exec_state from,
        ggml_cuda_graph_exec_state to) noexcept {
    switch (from) {
        case ggml_cuda_graph_exec_state::Empty:
            return to == ggml_cuda_graph_exec_state::Capturing ||
                   to == ggml_cuda_graph_exec_state::Destroyed;
        case ggml_cuda_graph_exec_state::Capturing:
            return to == ggml_cuda_graph_exec_state::Ready ||
                   to == ggml_cuda_graph_exec_state::Retiring;
        case ggml_cuda_graph_exec_state::Ready:
            return to == ggml_cuda_graph_exec_state::Executing ||
                   to == ggml_cuda_graph_exec_state::DonorUpdating ||
                   to == ggml_cuda_graph_exec_state::Retiring;
        case ggml_cuda_graph_exec_state::Executing:
            return to == ggml_cuda_graph_exec_state::Ready ||
                   to == ggml_cuda_graph_exec_state::Retiring;
        case ggml_cuda_graph_exec_state::DonorUpdating:
            return to == ggml_cuda_graph_exec_state::Ready ||
                   to == ggml_cuda_graph_exec_state::Retiring;
        case ggml_cuda_graph_exec_state::Retiring:
            return to == ggml_cuda_graph_exec_state::Destroyed;
        case ggml_cuda_graph_exec_state::Destroyed:
            return false;
    }
    return false;
}

struct ggml_cuda_outer_exec {
    cudaGraphExec_t            exec     = nullptr;
    cudaGraph_t                source   = nullptr;
    cudaEvent_t                done     = nullptr;
    bool                       launched = false;
    size_t                     n_nodes  = 0;
    uint64_t                   epoch    = 0;
    uint64_t                   gen      = 0;
    ggml_cuda_graph_exec_state state    = ggml_cuda_graph_exec_state::Empty;
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters;
#endif
    void transition(ggml_cuda_graph_exec_state next) {
        GGML_ASSERT(ggml_cuda_graph_exec_can_transition(state, next));
        state = next;
    }

    bool poll_quiescent() {
        if (!launched) {
            if (state == ggml_cuda_graph_exec_state::Executing) {
                transition(ggml_cuda_graph_exec_state::Ready);
            }
            return true;
        }
        if (done == nullptr) {
            launched = false;
            if (state == ggml_cuda_graph_exec_state::Executing) {
                transition(ggml_cuda_graph_exec_state::Ready);
            }
            return true;
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const cudaError_t q = cudaEventQuery(done);
        if (q == cudaErrorNotReady) {
            return false;
        }
        CUDA_CHECK(q);
        launched = false;
        if (state == ggml_cuda_graph_exec_state::Executing) {
            transition(ggml_cuda_graph_exec_state::Ready);
        }
        return true;
#else
        return false;
#endif
    }

    void wait_quiescent() {
        if (launched && done != nullptr) {
            CUDA_CHECK(cudaEventSynchronize(done));
            launched = false;
        }
        if (state == ggml_cuda_graph_exec_state::Executing) {
            transition(ggml_cuda_graph_exec_state::Ready);
        }
    }

    void destroy_handles() {
        GGML_ASSERT(!launched);
        if (state == ggml_cuda_graph_exec_state::Empty) {
            transition(ggml_cuda_graph_exec_state::Destroyed);
        } else if (state != ggml_cuda_graph_exec_state::Destroyed) {
            if (state != ggml_cuda_graph_exec_state::Retiring) {
                transition(ggml_cuda_graph_exec_state::Retiring);
            }
            transition(ggml_cuda_graph_exec_state::Destroyed);
        }
        if (done != nullptr) {
            CUDA_CHECK(cudaEventDestroy(done));
            done = nullptr;
        }
        if (exec != nullptr) {
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            exec = nullptr;
        }
        if (source != nullptr) {
            CUDA_CHECK(cudaGraphDestroy(source));
            source = nullptr;
        }
    }

    ~ggml_cuda_outer_exec() {
        wait_quiescent();
        destroy_handles();
    }
};

struct ggml_cuda_retired_inner_exec {
    cudaGraphExec_t            instance        = nullptr;
    cudaGraph_t                instance_source = nullptr;
    size_t                     num_nodes       = 0;
    ggml_cuda_graph_exec_state state           = ggml_cuda_graph_exec_state::Retiring;

    void destroy_handles() {
        if (state == ggml_cuda_graph_exec_state::Retiring) {
            GGML_ASSERT(ggml_cuda_graph_exec_can_transition(state, ggml_cuda_graph_exec_state::Destroyed));
            state = ggml_cuda_graph_exec_state::Destroyed;
        }
        if (instance != nullptr) {
            CUDA_CHECK(cudaGraphExecDestroy(instance));
            instance = nullptr;
        }
        if (instance_source != nullptr) {
            CUDA_CHECK(cudaGraphDestroy(instance_source));
            instance_source = nullptr;
        }
    }
};
#endif // USE_CUDA_GRAPH

struct ggml_cuda_graph {
#ifdef USE_CUDA_GRAPH
    ~ggml_cuda_graph() {
        if (exec_state == ggml_cuda_graph_exec_state::Empty) {
            transition_exec(ggml_cuda_graph_exec_state::Destroyed);
        } else if (exec_state != ggml_cuda_graph_exec_state::Destroyed) {
            if (exec_state != ggml_cuda_graph_exec_state::Retiring) {
                transition_exec(ggml_cuda_graph_exec_state::Retiring);
            }
            transition_exec(ggml_cuda_graph_exec_state::Destroyed);
        }
        if (instance != nullptr) {
            CUDA_CHECK(cudaGraphExecDestroy(instance));
        }
        if (instance_source != nullptr && instance_source != graph) {
            CUDA_CHECK(cudaGraphDestroy(instance_source));
        }
        if (graph != nullptr) {
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
    }
    cudaGraph_t graph = nullptr;
    // CUPTI update callbacks can refer to the original instantiation's nodes after many updates.
    cudaGraph_t instance_source = nullptr;
    cudaGraphExec_t instance = nullptr;
    ggml_cuda_graph_exec_state exec_state = ggml_cuda_graph_exec_state::Empty;
    uint64_t exec_gen = 0;

    void transition_exec(ggml_cuda_graph_exec_state next) {
        GGML_ASSERT(ggml_cuda_graph_exec_can_transition(exec_state, next));
        exec_state = next;
    }

    void reset_exec_slot() {
        // Fresh generation after Destroyed; never resurrects the old executable.
        GGML_ASSERT(exec_state == ggml_cuda_graph_exec_state::Empty ||
                    exec_state == ggml_cuda_graph_exec_state::Destroyed);
        exec_state = ggml_cuda_graph_exec_state::Empty;
        exec_gen  += 1;
    }

    bool can_be_donor() const {
        return instance != nullptr && exec_state == ggml_cuda_graph_exec_state::Ready;
    }
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters; // the executable's clustered kernel nodes
#endif
    size_t num_nodes = 0; // the captured graph's: its executable holds device memory for each (cuda_graph_make_room)
    std::vector<cudaGraphNode_t> nodes;
    bool disable_due_to_gpu_arch = false;
    bool warmup_complete = false;
    uint64_t uid = 0;
    int64_t last_used_time = 0;
    // The context's bookkeeping (ggml_backend_cuda_context::cuda_graph_account): its key in the context's map, whether
    // it has an executable and the nodes that counts for, and its place among the graphs that have one, in order of
    // last use. Kept by the context so that making room for an executable does not walk every graph it holds.
    const ggml_cuda_graph_key * key = nullptr;
    bool   held       = false;
    size_t held_nodes = 0;
    ggml_cuda_graph * lru_prev = nullptr;
    ggml_cuda_graph * lru_next = nullptr;
    // What evaluating a node reads from one of its srcs, beyond the node itself: a captured graph is replayed only while
    // all of it is unchanged. A src that is a node of the same graph is also compared whole as that node; a leaf, or a
    // node of an earlier split, is compared only here.
    struct src_properties {
        void *                data;
        ggml_backend_buffer_t buffer;    // usage and buffer type: whether and how far MMQ/MMVQ clear src0's padding,
                                         // and the extent the fusion overlap test compares
        ggml_tensor *         view_src;  // a view's padding is never cleared (cuBLAS instead); gated delta net fusion
        size_t                view_offs; // gated delta net fusion
        int64_t               ne[GGML_MAX_DIMS];
        size_t                nb[GGML_MAX_DIMS];
        ggml_type             type;      // selects the kernel; f16 and bf16 have the same ne and nb
        ggml_op               op;        // fusion: a leaf (GGML_OP_NONE) is exempt from the overlap test, and the gated
                                         // delta net fusion takes only a VIEW
    };
    // compared with memcmp: no byte of it may be padding
    static_assert(std::has_unique_object_representations_v<src_properties>, "src_properties has padding");

    struct node_properties {
        ggml_tensor    node;
        src_properties srcs[GGML_MAX_SRC];
    };
    static_assert(sizeof(node_properties) == sizeof(ggml_tensor) + GGML_MAX_SRC * sizeof(src_properties),
                  "node_properties has padding");
    std::vector<node_properties> node_props;

    bool is_enabled() const {
        static const bool disable_cuda_graphs_due_to_env = ggml_env_switch("GGML_CUDA_DISABLE_GRAPHS");
        return !(disable_due_to_gpu_arch || disable_cuda_graphs_due_to_env || ggml_cuda_pool_debug_enabled());
    }
#endif
};

struct ggml_cuda_concurrent_event {
    std::vector<cudaEvent_t> join_events;
    cudaEvent_t              fork_event = nullptr;

    int                                          n_streams = 0;
    std::unordered_map<const ggml_tensor *, int> stream_mapping;

    // Original order of nodes in this concurrent region (before interleaving)
    // Used to restore grouping for fusion within streams
    std::vector<const ggml_tensor *> original_order;

    const ggml_tensor * join_node;

    ggml_cuda_concurrent_event() = default;

    ggml_cuda_concurrent_event(const ggml_cuda_concurrent_event &) = delete;
    ggml_cuda_concurrent_event & operator=(const ggml_cuda_concurrent_event &) = delete;

    explicit ggml_cuda_concurrent_event(int n_streams) : n_streams(n_streams) {
        join_events.resize(n_streams);

        for (size_t i = 0; i < join_events.size(); ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&join_events[i], cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming));
    }

    ggml_cuda_concurrent_event(ggml_cuda_concurrent_event && other) noexcept
    : join_events(std::move(other.join_events))
    , fork_event(other.fork_event)
    , n_streams(other.n_streams)
    , stream_mapping(std::move(other.stream_mapping))
    , original_order(std::move(other.original_order))
    , join_node(other.join_node) {
        other.fork_event = nullptr;
    }

    // 1. check if any branches write to overlapping memory ranges (except the join node)
    // 2. check whether all srcs are either within the branch or outside the nodes covered by ggml_cuda_concurrent_event
    // we assume all nodes have the same buffer
    bool is_valid() const {
        std::vector<std::vector<std::pair<int64_t, int64_t>>> write_ranges;
        write_ranges.resize(n_streams);

        // get join_node's memory range to exclude from overlap checking.
        // multiple nodes can use join_node's buffer; we synchronize on the join node.
        const ggml_tensor * join_t     = join_node->view_src ? join_node->view_src : join_node;
        const int64_t       join_start = (int64_t) join_t->data;
        const int64_t       join_end   = join_start + ggml_nbytes(join_t);

        for (const auto & [tensor, stream] : stream_mapping) {
            const ggml_tensor * t = tensor->view_src ? tensor->view_src : tensor;
            const int64_t       t_start = (int64_t) t->data;
            const int64_t       t_end   = t_start + ggml_nbytes(t);

            // skip tensors that overlap with join_node's buffer.
            if ((t_start <= join_start && join_start < t_end) || (join_start <= t_start && t_start < join_end)) {
                continue;
            }

            // concurrent streams begin from 1
            write_ranges[stream - 1].emplace_back(t_start, t_end);
        }

        for (int i = 0; i < n_streams; ++i) {
            // sorts first by start then by end of write range
            std::sort(write_ranges[i].begin(), write_ranges[i].end());
        }

        bool writes_overlap = false;
        bool dependent_srcs = false;
        for (const auto & [tensor, stream] : stream_mapping) {
            const ggml_tensor * t = tensor->view_src ? tensor->view_src : tensor;
            const int64_t       t_start = (int64_t) t->data;
            const int64_t       t_end   = t_start + ggml_nbytes(t);

            // skip tensors that overlap with join_node's buffer
            if ((t_start <= join_start && join_start < t_end) || (join_start <= t_start && t_start < join_end)) {
                continue;
            }

            // check if this buffer's write data overlaps with another stream's
            std::pair<int64_t, int64_t> data_range = std::make_pair(t_start, t_end);
            for (int i = 0; i < n_streams; ++i) {
                if (i == stream - 1) {
                    continue;
                }
                auto it = std::lower_bound(write_ranges[i].begin(), write_ranges[i].end(), data_range);

                if (it != write_ranges[i].end()) {
                    const std::pair<int64_t, int64_t> & other = *it;

                    // std::lower_bound returns the first element where other >= data_range (lexicographically).
                    // This guarantees other.first >= data_range.first.
                    // Therefore, overlap occurs iff other.first < data_range.second
                    // (i.e., the other range starts before this range ends).
                    if (other.first < data_range.second) {
                        GGML_LOG_DEBUG("Writes overlap for %s", tensor->name);
                        writes_overlap = true;
                        break;
                    }
                }
            }

            //check if all srcs are either in branch or don't have a branch
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                if (!tensor->src[i]) {
                    continue;
                }

                auto it = stream_mapping.find(tensor->src[i]);

                if (it == stream_mapping.end()) {
                    continue;
                }

                if (it->second != stream) {
                    dependent_srcs = true;
                    break;
                }
            }

            if (dependent_srcs || writes_overlap) {
                break;
            }
        }

        return !writes_overlap && !dependent_srcs;
    }

    ~ggml_cuda_concurrent_event() {
        if (fork_event != nullptr) {
            CUDA_CHECK(cudaEventDestroy(fork_event));
        }
        for (cudaEvent_t e : join_events) {
            if (e != nullptr) {
                CUDA_CHECK(cudaEventDestroy(e));
            }
        }
    }
};

struct ggml_cuda_stream_context {
    std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> concurrent_events;

    void reset() {
        concurrent_events.clear();
    }
};

// Fused recurrent-state gather for GATED_DELTA_NET (PrismML-Eng/llama.cpp#220, plus an f16 or q8_0 cache): build_rs
// materialises GET_ROWS(cache, s_copy) into a temp that only the GDN kernel reads; the graph evaluator skips that
// GET_ROWS (ggml_cuda_try_gdn_gather_skip) and records the gather here, so the kernel reads each sequence's state
// row ids[seq] out of the cache itself.
struct ggml_cuda_gated_delta_net_gather {
    const void *    base       = nullptr;       // cache rows of type
    const int32_t * ids        = nullptr;       // per-seq row index
    int64_t         row_stride = 0;             // between rows, in elements
    ggml_type       type       = GGML_TYPE_F32; // f32, or the -cts cache f16 or q8_0, converted as the kernel loads it
#if defined(GGML_CUDA_USE_L2_WINDOW)
    cudaAccessPolicyWindow l2_window = {};      // the launch's, persisting the recurrent states (ggml_cuda_l2_persist_window)
#endif // defined(GGML_CUDA_USE_L2_WINDOW)
};

// What a PQ2_0 launch prefetches into L2 once it has requested all of its own weights (mmvq-pq2-mma.cu), as byte ranges
// its blocks share out laid end to end: first the weights the kernels between it and the next launch read (the Gated
// DeltaNet's alpha/beta matvec and conv, the norms, the rotations' signs: DRAM misses each token, each read on the chain
// between two matmuls), then the heads of the next launch's weights (its first matrix and, for a gated pair, the one it
// streams beside it: every block of a launch starts on the tiles at its matrices' heads), which DRAM streams while the
// kernels between the two run. Each range a multiple of 16 bytes from a 16-byte aligned start. A hint: no result depends
// on it. The graph evaluation sets the context's before each node it dispatches (ggml_cuda_pq2_prefetch_plan).
struct ggml_cuda_pq2_prefetch {
    static constexpr int max_ranges = 12;

    const void * ptr[max_ranges]   = {};
    int64_t      bytes[max_ranges] = {};
    int          n                 = 0;
    int64_t      total             = 0; // the ranges' bytes together

    // [p, p + nbytes) shrunk to whole 16-byte units inside it, merged into the last range when it continues it; false
    // when the ranges are full
    bool add(const void * p, int64_t nbytes) {
        const uintptr_t b = ((uintptr_t) p + 15) & ~(uintptr_t) 15;
        const uintptr_t e = ((uintptr_t) p + nbytes) & ~(uintptr_t) 15;
        if (e <= b) {
            return true;
        }
        if (n > 0 && (uintptr_t) ptr[n - 1] + bytes[n - 1] == b) {
            bytes[n - 1] += e - b;
        } else if (n < max_ranges) {
            ptr[n]   = (const void *) b;
            bytes[n] = e - b;
            ++n;
        } else {
            return false;
        }
        total += e - b;
        return true;
    }
};

// One tile counter a stream for the routed experts' ring launches (mmvq-moe.cu): past its own first tiles a block takes
// the next by an atomic add on it, and the block that takes the launch's last ticket sets it back to 0. A launch takes tickets only after its dependency wait, when every launch before
// it on the stream has ended, so one counter serves every launch of a stream, CUDA graph replays included. Made zeroed
// before a graph evaluation, never inside a capture.
struct ggml_cuda_pq2_tile_counters {
    int * ptr = nullptr; // GGML_CUDA_MAX_STREAMS ints

    void ensure() {
        if (ptr == nullptr) {
            CUDA_CHECK(cudaMalloc(&ptr, GGML_CUDA_MAX_STREAMS * sizeof(int)));
            CUDA_CHECK(cudaMemset(ptr, 0, GGML_CUDA_MAX_STREAMS * sizeof(int)));
        }
    }

    void release() {
        if (ptr != nullptr) {
            CUDA_CHECK(cudaFree(ptr));
            ptr = nullptr;
        }
    }
};

// The hyper-connection front's tickets in one launch (dsv4_hc_front_one, dsv4-hc.cu), one a stream and token: each
// block takes its token's after writing its partials, and the block with the last sets it back to 0 and finishes the
// token. Taken after the launch's dependency wait, like ggml_cuda_pq2_tile_counters, so one serves every launch of a
// stream, CUDA graph replays included. Made zeroed before a graph evaluation, never inside a capture.
struct ggml_cuda_hc_front_tickets {
    static constexpr int n_tokens = 16; // a stream's tickets: the most tokens a front takes in one launch

    unsigned int * ptr = nullptr; // GGML_CUDA_MAX_STREAMS*n_tokens

    void ensure() {
        if (ptr == nullptr) {
            CUDA_CHECK(cudaMalloc(&ptr, GGML_CUDA_MAX_STREAMS * n_tokens * sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(ptr, 0, GGML_CUDA_MAX_STREAMS * n_tokens * sizeof(unsigned int)));
        }
    }

    void release() {
        if (ptr != nullptr) {
            CUDA_CHECK(cudaFree(ptr));
            ptr = nullptr;
        }
    }
};

// Optional diagnostic counters, stable across captures. Disabled in throughput
// runs: one producer CTA records actual route multiplicity per expert operation.
struct ggml_cuda_route_stats {
    static constexpr int size = 76; // calls, pairs, unique, reused; rows[8]; multiplicity[64]
    unsigned long long * ptr = nullptr;
    void ensure() {
        static const bool enabled = ggml_env_switch("GGML_CUDA_ROUTE_STATS");
        if (enabled && ptr == nullptr) {
            CUDA_CHECK(cudaMalloc(&ptr, size*sizeof(*ptr)));
            CUDA_CHECK(cudaMemset(ptr, 0, size*sizeof(*ptr)));
        }
    }
};

// GGML_CUDA_MMQ_ROUTE_LOG=N (default off): how the columns of each routed-expert MMQ launch fell over its experts, as
// the device ran it, a captured graph's replays among them. A one-block launch beside the tile list's
// (ggml_cuda_mmq_moe_route_record) appends a record on the device, up to N a backend context; past N it only counts.
// The context writes them when it is freed, as lines of JSON to the file GGML_CUDA_MMQ_ROUTE_LOG_FILE names (appended
// to, so every context of the process lands in it) or, without one, to the log at info level: an MMQ_ROUTE_SITE line
// for each launch site, named by its weights as the host queued it (the name carries the layer and the operation; a
// paired site's one record stands for both of its products, which run as a kernel each on the same tiles), an MMQ_ROUTE
// line a record in the order the device ran them, and an MMQ_ROUTE_END line with the records it ran and kept. ctx
// numbers the contexts of the process, which several logical ranks on one card share a device with, and eval the graph
// evaluations of the context (ggml_cuda_mmq_route_evaluation, one launch at the head of each, replays included): the
// records of one eval are one evaluation's, and under the tensor split a decode is many evaluations. A site's
// experts_total is 0 where the context's launch has every expert and every column (the tensor split slices an expert's
// width, not the experts) and the experts of all ranks where each rank holds some of them (the data split), so that a
// launch's columns are the sum over the ranks. Made before a graph evaluation, never inside a capture, like the
// counters above. A diagnostic: it adds launches to every evaluation and every routed MMQ, so its legs give no rate.
// GGML_CUDA_MMQ_ROUTE_HIST (default off, needs the log on): the same one-block launch also adds each expert's columns
// into a per-site hit histogram on the device, over every launch and replay, written as one MMQ_ROUTE_HIST line a site.
struct ggml_cuda_mmq_route_log {
    static constexpr int hist_sites = 512; // sites past these get no histogram
    static constexpr int hist_bins  = 512; // experts past these are not counted; a row ends with its launch count

    struct record {
        uint32_t site;   // index into sites
        uint32_t eval;   // the context's graph evaluation the launch ran in
        uint32_t cols;   // columns over all of the launch's experts
        uint32_t used;   // U: experts with a column or more
        uint32_t tiles8; // T8: the sum over the experts of ceil(columns/8)
        uint32_t tiles;  // the launch's live column tiles, the sum of ceil(columns/J)
        uint32_t j;      // J, the launch's tile width
    };
    struct site {
        std::string name;
        int         type;           // the weights' ggml_type
        int         n_expert;       // the experts this context holds
        int         n_expert_total; // the experts of all ranks where the ranks hold different experts, or 0: this
                                    // context's launch has every expert and every column
        bool        paired;         // two weights of the same routing prepared as one (gate and up): one record, both
                                    // products, each on these tiles
    };
    unsigned int *    head     = nullptr; // on the device: [0] the records its launches tried to append, [1] evaluations begun
    record *          records  = nullptr; // on the device
    unsigned long long * hist  = nullptr; // on the device: hist_sites rows of hist_bins hits and one launch count
    uint32_t          capacity = 0;
    int               ctx      = -1;      // the context's number in the process
    std::vector<site> sites;

    void ensure() {
        static const uint32_t n = [] {
            const char * s = getenv("GGML_CUDA_MMQ_ROUTE_LOG");
            return s ? (uint32_t) std::min<long long>(std::max<long long>(0, atoll(s)), 1 << 26) : 0u;
        }();
        if (n > 0 && records == nullptr) {
            static std::atomic<int> n_ctx{0};
            CUDA_CHECK(cudaMalloc(&head, 2*sizeof(*head)));
            CUDA_CHECK(cudaMemset(head, 0, 2*sizeof(*head)));
            CUDA_CHECK(cudaMalloc(&records, n*sizeof(*records)));
            if (ggml_env_switch("GGML_CUDA_MMQ_ROUTE_HIST")) {
                const size_t bytes = (size_t) hist_sites*(hist_bins + 1)*sizeof(*hist);
                CUDA_CHECK(cudaMalloc(&hist, bytes));
                CUDA_CHECK(cudaMemset(hist, 0, bytes));
            }
            capacity = n;
            ctx      = n_ctx.fetch_add(1);
        }
    }

    uint32_t site_of(const char * name, int type, int n_expert, int n_expert_total, bool paired) {
        for (size_t i = 0; i < sites.size(); ++i) {
            if (sites[i].type == type && sites[i].n_expert == n_expert && sites[i].n_expert_total == n_expert_total &&
                    sites[i].paired == paired && sites[i].name == name) {
                return (uint32_t) i;
            }
        }
        sites.push_back({name, type, n_expert, n_expert_total, paired});
        return (uint32_t) sites.size() - 1;
    }
};

// The word a launch that keeps DRAM busy bumps as its reads start (the routed experts' ring, mmvq-moe.cu), and the paced
// L2 issuer beside the stream watches: past a change it requests no more (ggml_cuda_l2_issue), where it would take DRAM
// from that launch for bytes a later kernel reads. Only its changes mean anything. Made before a graph evaluation, never
// inside a capture, like ggml_cuda_pq2_tile_counters.
struct ggml_cuda_l2_issue_stop {
    static constexpr size_t max_snaps = 512;

    unsigned int * ptr       = nullptr;
    size_t         snap_next = 0;

    void ensure() {
        if (ptr == nullptr) {
            CUDA_CHECK(cudaMalloc(&ptr, (1 + max_snaps) * sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(ptr, 0, (1 + max_snaps) * sizeof(unsigned int)));
            snap_next = 0;
        }
    }

    unsigned int * next_snap() {
        if (ptr == nullptr || snap_next >= max_snaps) {
            return nullptr;
        }
        return ptr + 1 + snap_next++;
    }

    void reset_snaps() {
        snap_next = 0;
    }

    void release() {
        if (ptr != nullptr) {
            CUDA_CHECK(cudaFree(ptr));
            ptr       = nullptr;
            snap_next = 0;
        }
    }
};

// Device-side arrival counters for ordering-only stream handoffs (fork/join, side-stream L2 warm).
// Each slot sits on its own 64-byte cache line (16 uint32_t stride). Allocated before graph evaluation.
struct ggml_cuda_arrival_counters {
    static constexpr int stride_u32 = 16;
    static constexpr int n_slots    = 4;
    enum slot_id {
        SLOT_FORK    = 0,
        SLOT_JOIN    = 1,
        SLOT_L2_FORK = 2,
        SLOT_L2_JOIN = 3,
    };

    uint32_t * ptr = nullptr;
    uint32_t   seq[n_slots] = {};

    void ensure() {
        if (ptr == nullptr) {
            CUDA_CHECK(cudaMalloc(&ptr, (size_t) n_slots * stride_u32 * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(ptr, 0, (size_t) n_slots * stride_u32 * sizeof(uint32_t)));
            for (int i = 0; i < n_slots; ++i) {
                seq[i] = 0;
            }
        }
    }

    void release() {
        if (ptr != nullptr) {
            CUDA_CHECK(cudaFree(ptr));
            ptr = nullptr;
        }
        for (int i = 0; i < n_slots; ++i) {
            seq[i] = 0;
        }
    }

    uint32_t * slot(slot_id id) const {
        return ptr != nullptr ? ptr + (size_t) id * stride_u32 : nullptr;
    }
};

// The q8_1 copies of the F32 inputs that two or more quantized MUL_MAT / MUL_MAT_ID of one graph evaluation read on
// mul_mat_vec_q (the q, k and v projections of one input; a shared expert's and the routed experts' gate/up): the first
// reader quantizes into a pool allocation the evaluation holds (ggml_cuda_graph_evaluate_and_capture makes it before
// that node), and the others read the copy (ggml_cuda_mul_mat_vec_q). An input whose own kernel can write the copy (the
// hyper-connection front's normed mix, ggml_cuda_dsv4_hc_writes_q8_1) has it made before any node runs, for one reader
// or more, and the kernel writes it; the first reader quantizes it where it did not. A copy is keyed by its input's
// first byte and rows, and its next reader quantizes it again once a node has written over any of those bytes (an
// in-place op, or ggml-alloc handing them to a later tensor).
struct ggml_cuda_mmvq_shared_q8_1 {
    // an input as nrows rows of ne0 floats, row r at data + r*row_stride in the order quantize_row_q8_1_cuda writes them
    // (r = i1 + ne1*(i2 + ne2*i3))
    struct key {
        const char * data;
        int64_t      ne0;
        int64_t      nrows;
        size_t       row_stride;

        bool operator==(const key & other) const {
            return data == other.data && ne0 == other.ne0 && nrows == other.nrows && row_stride == other.row_stride;
        }
    };
    struct entry {
        key    k;
        char * q8_1;
        size_t size;
        bool   quantized;
        // the index of the last producer to write the copy, or -1: a write by a node up to it, in its fused group or
        // before it, precedes the copy on the stream and leaves it whole
        int    made_at = -1;
    };
    std::vector<entry> entries;
    // the nodes whose kernels write their outputs' copies (the key their copy's), by their index in the graph
    std::unordered_map<const ggml_tensor *, int> producers;
    // The MUL_MAT that leads the node group being run, or nullptr: only its input is read from a copy. The evaluation
    // learns of a group's writes after the group, and a MUL_MAT further in a group may read what an earlier node wrote.
    const ggml_tensor * head = nullptr;

    void reset() {
        entries.clear();
        producers.clear();
        head = nullptr;
    }

    // false when t's rows are not evenly strided
    static bool key_of(const ggml_tensor * t, key & k) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return false;
        }
        k.data       = (const char *) t->data;
        k.ne0        = t->ne[0];
        k.nrows      = t->ne[1]*t->ne[2]*t->ne[3];
        k.row_stride = t->nb[1];
        bool   first = true;
        size_t next  = 0; // the stride the next dim of more than one element must have
        for (int d = 1; d < GGML_MAX_DIMS; ++d) {
            if (t->ne[d] == 1) {
                continue;
            }
            if (first) {
                k.row_stride = t->nb[d];
                first        = false;
            } else if (t->nb[d] != next) {
                return false;
            }
            next = t->nb[d]*t->ne[d];
        }
        return k.row_stride >= k.ne0*sizeof(float);
    }

    // the bytes the q8_1 rows take on mul_mat_vec_q (rows padded to MATRIX_ROW_PADDING)
    static size_t q8_1_size(const key & k) {
        return k.nrows*GGML_PAD(k.ne0, MATRIX_ROW_PADDING)*sizeof(block_q8_1)/QK8_1;
    }

    // the copy of t, whoever makes it
    entry * find_any(const ggml_tensor * t) {
        key k;
        if (entries.empty() || !key_of(t, k)) {
            return nullptr;
        }
        for (entry & e : entries) {
            if (e.k == k) {
                GGML_ASSERT(e.size >= q8_1_size(k));
                return &e;
            }
        }
        return nullptr;
    }

    // the copy of t, when t is the input of head
    entry * find(const ggml_tensor * t) {
        key head_k;
        if (head == nullptr || !key_of(head->src[1], head_k)) {
            return nullptr;
        }
        entry * e = find_any(t);
        return e != nullptr && e->k == head_k ? e : nullptr;
    }

    // the copy of node's output that node's kernel writes, when node is a producer, marked made by it: a caller given
    // one writes all of it on the stream
    entry * produce(const ggml_tensor * node) {
        const auto it = producers.find(node);
        entry * e = it == producers.end() ? nullptr : find_any(node);
        if (e != nullptr) {
            e->quantized = true;
            e->made_at   = it->second;
        }
        return e;
    }

    // the graph's node at wrote [data, data + nbytes)
    void written(const char * data, size_t nbytes, const int at) {
        for (entry & e : entries) {
            const char * end = e.k.data + (e.k.nrows - 1)*e.k.row_stride + e.k.ne0*sizeof(float);
            if (data < end && e.k.data < data + nbytes && at > e.made_at) {
                e.quantized = false;
            }
        }
    }
};

// Owned by the backend context that evaluates the graph: registrations are keyed by node pointer, so they only mean
// something for the evaluation that made them. Cleared at the start of every graph evaluation/capture.
struct ggml_cuda_gdn_gather_context {
    std::unordered_map<const ggml_tensor *, ggml_cuda_gated_delta_net_gather> gathers;

    void reset() {
        gathers.clear();
    }

    void set(const ggml_tensor * gdn, const ggml_cuda_gated_delta_net_gather & gather) {
        gathers[gdn] = gather;
    }

    const ggml_cuda_gated_delta_net_gather * find(const ggml_tensor * gdn) const {
        const auto it = gathers.find(gdn);
        return it == gathers.end() ? nullptr : &it->second;
    }
};

// The flash attention's live KV steps (flash_attn_mask_to_KV_live) for the graph being evaluated: every attention layer of a
// graph reads the same mask, so the first one scans it and the others read what it found. What the scan read and how it
// split the steps is the key; a different mask, shape or stream scans again. The memory is the context's and outlives every
// graph evaluation: a CUDA graph captured with the scan writes it again on each replay, before the layers after it read it.
// A buffer too small for a later scan is kept, not freed, since a graph captured earlier may still name it.
struct ggml_cuda_fattn_kv_live_context {
    struct key_t {
        const void * mask;
        const void * mask_data;
        cudaStream_t stream;
        int64_t      ne[4];      // the mask's
        size_t       nb[4];      // the mask's
        int          geometry[6]; // ncols1, nbatch_fa, iter_k, the Q tiles, the output tiles per Q tile, the sequences

        bool operator==(const key_t & o) const {
            return mask == o.mask && mask_data == o.mask_data && stream == o.stream &&
                memcmp(ne, o.ne, sizeof(ne)) == 0 && memcmp(nb, o.nb, sizeof(nb)) == 0 &&
                memcmp(geometry, o.geometry, sizeof(geometry)) == 0;
        }
    };

    bool                valid = false; // filled in this graph evaluation
    key_t               key   = {};
    int *               ptr   = nullptr;
    size_t              size  = 0;     // ints
    std::vector<int *>  kept;          // smaller buffers graphs captured before may still name

    void reset() {
        valid = false;
    }

    // the steps a scan of this key found in this graph evaluation, or nullptr
    const int * find(const key_t & k) const {
        return valid && k == key ? ptr : nullptr;
    }

    // n ints for a scan of this key to fill, found by the next find() with the same key until reset()
    int * fill(const key_t & k, const size_t n) {
        if (n > size) {
            if (ptr != nullptr) {
                kept.push_back(ptr);
            }
            CUDA_CHECK(cudaMalloc(&ptr, n*sizeof(int)));
            size = n;
        }
        key   = k;
        valid = true;
        return ptr;
    }

    void release() {
        for (int * p : kept) {
            CUDA_CHECK(cudaFree(p));
        }
        kept.clear();
        if (ptr != nullptr) {
            CUDA_CHECK(cudaFree(ptr));
            ptr = nullptr;
        }
        size  = 0;
        valid = false;
    }
};

// Fused conv-state update for the GDN's causal conv (build_conv_state): GET_ROWS(conv cache, s_copy) -> RESHAPE ->
// CONCAT(state, transposed new inputs) -> the rollback snapshots' CPYs into the cache, and the SSM_CONV reading the
// CONCAT. The graph evaluator skips the GET_ROWS, the CONCAT and the CPYs (ggml_cuda_try_ssm_conv_state_update) and
// records the chain here under the SSM_CONV, whose kernel then reads the sequence's state row out of the cache and the
// new inputs out of their projection, and writes the snapshots itself. A snapshot's destination is its CPY's: the
// sequences' rows one after another, (d_conv - 1) * channels floats each.
#define GGML_CUDA_SSM_CONV_MAX_SNAPSHOTS  8
#define GGML_CUDA_SSM_CONV_UPDATE_D_CONV  4 // the kernel width it is built for (Qwen3-Next, Qwen3.5)
#define GGML_CUDA_SSM_CONV_UPDATE_MAX_N_T 8 // new tokens per step it holds in registers
#define GGML_CUDA_SSM_CONV_UPDATE_THREADS 128 // channels per block, and so the head width the L2 fold takes
#define GGML_CUDA_SSM_CONV_AB_MAX_ROWS    4   // alpha/beta rows a block of the fold computes (ggml_cuda_try_ssm_conv_ab)
#define GGML_CUDA_SSM_CONV_UPDATE_MAX_SEQS  32 // sequences the kernel for more than one takes: a warp each in a block
#define GGML_CUDA_SSM_CONV_UPDATE_SEQS_N_T  4  // new tokens per step that kernel holds in registers

struct ggml_cuda_ssm_conv_state_update {
    const float *   cache      = nullptr; // conv cache rows, f32
    const int32_t * ids        = nullptr; // each sequence's state row, ids[s]
    int64_t         row_stride = 0;       // between cache rows, in floats
    const float *   x          = nullptr; // the new tokens' inputs, [channels, n_t, n_seqs]
    int64_t         x_stride   = 0;       // between tokens, in floats
    int             n_seqs       = 1;     // sequences; more than one runs ssm_conv_state_update_seqs_f32
    int64_t         x_seq_stride = 0;     // between sequences' inputs, in floats
    int             n_snapshots = 0;
    float *         snapshot_dst[GGML_CUDA_SSM_CONV_MAX_SNAPSHOTS] = {}; // cache row, or cache base for indexed stores
    const int64_t * snapshot_rows[GGML_CUDA_SSM_CONV_MAX_SNAPSHOTS] = {};
    int             snapshot_col[GGML_CUDA_SSM_CONV_MAX_SNAPSHOTS] = {}; // the CONCAT column its window starts at
    // the L2_NORM over the leading heads of the SILU output (Qwen3.5's joint q/k norm), folded in: 0 heads, not
    float *         l2_dst   = nullptr; // [GGML_CUDA_SSM_CONV_UPDATE_THREADS, l2_heads, n_t], contiguous
    int             l2_heads = 0;
    float           l2_eps   = 0.0f;
    // KDA's conv weights, when the graph concatenates three tensors of them along rows (ggml_cuda_ssm_conv_w_segments skips
    // the CONCATs): w_seg_channels rows of the SSM_CONV's src1 from each in turn; 0 channels, src1 itself
    const float *   w_seg[3]       = {};
    int             w_seg_channels = 0;
    // Qwen3.5's alpha/beta pair, folded in (ggml_cuda_try_ssm_conv_ab): two bf16 matrices of ab_rows rows by ab_ncols
    // on one activation, which the blocks compute before the dependency wait and write after it; 0 rows, not
    const nv_bfloat16 * ab_w          = nullptr; // the first matrix; the second is ab_s02 elements on
    const float *       ab_y          = nullptr; // the activation, [ab_ncols, n_t]
    float *             ab_dst        = nullptr; // the first output; the second is ab_s2 floats on
    int64_t             ab_s02        = 0;
    int64_t             ab_s2         = 0;
    int64_t             ab_stride_row = 0; // between a matrix's rows, in elements
    int64_t             ab_stride_y   = 0; // between the activation's tokens, in floats
    int64_t             ab_stride_dst = 0; // between an output's tokens, in floats
    int                 ab_rows       = 0;
    int                 ab_ncols      = 0;
    int                 conv_blocks   = 0;
    // the fold's handoff slot (ggml_cuda_ssm_conv_ab_slots) and the blocks of the activation's writer that release
    // to it; set whenever that writer released to it, fold or not, since the conv's blocks are what set it back to 0
    unsigned int *      ab_slot       = nullptr;
    int                 ab_writers    = 0;
};

// Whether the conv-state update may fold in the alpha/beta pair (ggml_cuda_try_ssm_conv_ab), and so whether the PQ2_0
// group launch writing the conv's inputs takes 152 registers, which leaves its SMs room for the conv's blocks, and
// triggers its dependents only after its own dependency wait, which keeps the fold's wait on its handoff slot from ever
// spinning beside blocks still to run (ssm_conv_ab_acquire): GGML_CUDA_SSM_CONV_AB_LEGACY=1 keeps the pair's own launch,
// and every group launch at 168 registers with the trigger at its start.
static bool ggml_cuda_ssm_conv_ab_enabled() {
    static const bool legacy = ggml_env_switch("GGML_CUDA_SSM_CONV_AB_LEGACY");
    return !legacy;
}

// The alpha/beta pair an SSM_CONV's update may fold in (ggml_cuda_try_ssm_conv_ab): its two MUL_MATs, the pair's
// activation, the conv's new inputs, the fold's handoff slot, the blocks released by the writer or the PQ2 group after it,
// and whether that group launched (ggml_cuda_ssm_conv_ab_enabled). The conv folds the pair in only with both.
struct ggml_cuda_ssm_conv_ab_plan {
    const ggml_tensor * pair[2]  = { nullptr, nullptr };
    const ggml_tensor * y        = nullptr;
    const ggml_tensor * x        = nullptr;
    int                 slot     = -1;
    int                 writers  = 0;     // releases the conv acquires: the writer's blocks, else the group's
    bool                fed      = false;
    int                 conv_idx = -1;    // the SSM_CONV's node in the graph being evaluated
    int                 y_idx    = -1;    // the node writing y (-1: a graph input), so a group feeds only the plan
                                          // whose activation is written before it and whose conv comes after it
};

// The alpha/beta folds' handoff slots, one unsigned int a fold of an evaluation, in the order the folds are planned.
// The activation's writer or the PQ2 group after it releases to the slot, a block at a time (the low 16 bits);
// every block of the conv acquires it until all the writer's blocks have, then takes a ticket (the high 16 bits), and
// the block with the grid's last ticket sets it back to 0 (ssm_conv_ab_acquire). A slot is released to and acquired once
// an evaluation, so every slot is 0 between two evaluations, and a reset reaches the slot's next use across the boundary
// between them, which PDL does not overlap (a graph launch; the copy and the host's wait for the logits). Made zeroed
// before a graph evaluation, never inside a capture, like ggml_cuda_pq2_tile_counters.
struct ggml_cuda_ssm_conv_ab_slots {
    static constexpr int n = 256;

    unsigned int * ptr = nullptr;

    void ensure() {
        if (ptr == nullptr) {
            CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(ptr, 0, n * sizeof(unsigned int)));
        }
    }

    void release() {
        if (ptr != nullptr) {
            CUDA_CHECK(cudaFree(ptr));
            ptr = nullptr;
        }
    }
};

// Registrations are keyed by node pointer, like ggml_cuda_gdn_gather_context, and cleared at the start of every graph
// evaluation/capture.
struct ggml_cuda_ssm_conv_update_context {
    std::unordered_map<const ggml_tensor *, ggml_cuda_ssm_conv_state_update> updates;  // by SSM_CONV
    std::unordered_map<const ggml_tensor *, const ggml_tensor *>             l2_norms; // SSM_CONV -> its L2_NORM
    std::unordered_map<const ggml_tensor *, ggml_cuda_ssm_conv_ab_plan>      ab_plans; // by SSM_CONV
    std::unordered_map<const ggml_tensor *, const ggml_tensor *>             ab_by_y;  // a plan's activation -> its SSM_CONV
    std::unordered_set<const ggml_tensor *>                                  skipped;  // the CONCATs, CPYs, L2_NORMs, pairs
    int                                                                      ab_slots = 0; // handoff slots planned

    void reset() {
        updates.clear();
        l2_norms.clear();
        ab_plans.clear();
        ab_by_y.clear();
        skipped.clear();
        ab_slots = 0;
    }

    const ggml_cuda_ssm_conv_ab_plan * ab_plan_of(const ggml_tensor * conv) const {
        const auto it = ab_plans.find(conv);
        return it == ab_plans.end() ? nullptr : &it->second;
    }

    // the plan whose activation is y, for the kernel writing it to release to (rms_norm_fwht_cuda)
    ggml_cuda_ssm_conv_ab_plan * ab_plan_of_y(const ggml_tensor * y) {
        const auto it = ab_by_y.find(y);
        return it == ab_by_y.end() ? nullptr : &ab_plans.at(it->second);
    }

    const ggml_cuda_ssm_conv_state_update * find(const ggml_tensor * conv) const {
        const auto it = updates.find(conv);
        return it == updates.end() ? nullptr : &it->second;
    }

    const ggml_tensor * l2_norm_of(const ggml_tensor * conv) const {
        const auto it = l2_norms.find(conv);
        return it == l2_norms.end() ? nullptr : it->second;
    }

    bool skips(const ggml_tensor * node) const {
        return skipped.count(node) != 0;
    }
};

// Inkling's short convolution (inkling2.cpp convolve): CONCAT(history, transposed new rows) -> SHORT_CONV, with the
// state store reading the CONCAT's tail later in the layer. At one token per sequence the CONCAT's generic kernel
// runs a 256-thread block per channel and sequence to join four columns: on four RTX PRO 6000s it measured 15.9 us
// a hidden convolution against 1.5 us for the convolution itself. The evaluator skips the CONCAT
// (ggml_cuda_try_short_conv_window) and records it here under the SHORT_CONV, whose kernel reads the history and
// the new rows at their own strides and writes the joined window beside its output, so every later reader of the
// window sees the same values the CONCAT would have written.
#define GGML_CUDA_SHORT_CONV_WINDOW_MAX_N_T 16 // new tokens the fused kernel streams; prefill keeps the chain

struct ggml_cuda_short_conv_window {
    const ggml_tensor * past   = nullptr; // the CONCAT's first source, [k - 1, channels, n_seqs]
    const ggml_tensor * rows   = nullptr; // the CONCAT's second source, [n_t, channels, n_seqs]
    ggml_tensor *       window = nullptr; // the CONCAT itself, contiguous, [n_t + k - 1, channels, n_seqs]
};

// Registrations are keyed by node pointer, like ggml_cuda_ssm_conv_update_context, and cleared at the start of
// every graph evaluation/capture.
struct ggml_cuda_short_conv_window_context {
    std::unordered_map<const ggml_tensor *, ggml_cuda_short_conv_window> windows; // by SHORT_CONV
    std::unordered_set<const ggml_tensor *>                              skipped; // the CONCATs

    void reset() {
        windows.clear();
        skipped.clear();
    }

    const ggml_cuda_short_conv_window * find(const ggml_tensor * conv) const {
        const auto it = windows.find(conv);
        return it == windows.end() ? nullptr : &it->second;
    }

    bool skips(const ggml_tensor * node) const {
        return skipped.count(node) != 0;
    }
};

// Names one ggml graph across computes, to find its CUDA graph. The first node's address alone names the memory a
// graph is built in, and graphs of different shapes built there in turn (a speculative draft context's catch-up batch
// and its one-row draft step) would share one CUDA graph, each finding the other's capture stale on every compute and
// running uncaptured. The node count and the first and last nodes' shapes tell them apart; a graph that only grows in
// the middle (a longer KV view) keeps its key and is updated in place.
struct ggml_cuda_graph_key {
    const void * first_node = nullptr;
    int          n_nodes    = 0;
    int64_t      first_ne[GGML_MAX_DIMS] = {};
    int64_t      last_ne[GGML_MAX_DIMS]  = {};

    bool operator==(const ggml_cuda_graph_key & other) const {
        return first_node == other.first_node && n_nodes == other.n_nodes &&
               std::equal(first_ne, first_ne + GGML_MAX_DIMS, other.first_ne) &&
               std::equal(last_ne, last_ne + GGML_MAX_DIMS, other.last_ne);
    }
};

struct ggml_cuda_graph_key_hash {
    size_t operator()(const ggml_cuda_graph_key & key) const {
        size_t h = std::hash<const void *>{}(key.first_node);
        const auto mix = [&h](int64_t v) {
            h ^= std::hash<int64_t>{}(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        };
        mix(key.n_nodes);
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            mix(key.first_ne[i]);
            mix(key.last_ne[i]);
        }
        return h;
    }
};

// Inkling 2's fused MoE chain (fuse-moe.cu, plan 17 C3): one evaluation's scratch and the hand-off from the chain launch
// to the expert products it feeds. The graph runs its layers in order, so one set of buffers serves them all.
struct ggml_cuda_moe_fuse_scratch {
    char *          q8_cur          = nullptr; // the chain's q8_1 copy of the expert input
    block_q8_1 *    q8_glu          = nullptr; // the gate/up launch's q8_1 copy of the GLU output
    int32_t *       routes          = nullptr; // the sorted routes of the ids tensor
    int32_t *       local_ids       = nullptr; // [n_used, n_tokens] local expert ids in [0, count) or -1
    unsigned int *  flag            = nullptr; // the chain's arrival counter, zero before each launch
    int64_t         n_tokens        = 0;
    int64_t         n_used          = 0;
    int32_t         local_ids_first = 0;
    int32_t         local_ids_count = 0;
    const void *    q8_cur_src      = nullptr; // the tensor q8_cur holds, while a gate/up launch may read it
    const void *    q8_glu_src      = nullptr; // the tensor q8_glu holds, while the down launch may read it
    const int32_t * routes_ids      = nullptr; // the ids tensor the routes were sorted from
    const int32_t * local_ids_src   = nullptr; // ids->data while gate/up may consume local_ids
    const int32_t * down_local_ids  = nullptr; // ids->data while down may consume local_ids
    bool            tma_chain       = false;   // chain skipped q8_cur and routes for TMA gate/up
    bool            tma_glu         = false;   // gate/up ran via TMA, so q8_glu was not materialized yet
};

struct ggml_backend_cuda_context {
    int device;
    std::string name;
    cudaEvent_t copy_event = nullptr;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

#ifdef USE_CUDA_GRAPH
    // Map from graph key to cuda_graph - allows multiple graphs per context: the splits of a computation divided
    // across CPU/GPU (e.g., with --n-cpu-moe), and graphs of different shapes computed in turn
    std::unordered_map<ggml_cuda_graph_key, std::unique_ptr<ggml_cuda_graph>, ggml_cuda_graph_key_hash> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time      = 0;

    static bool graph_trace_enabled() {
        static const bool enabled = ggml_env_switch("GGML_GRAPH_TRACE");
        return enabled;
    }

    static bool graph_mem_stats_enabled() {
        static const bool enabled = ggml_env_switch("GGML_CUDA_GRAPH_MEM_STATS");
        return enabled;
    }

    static int64_t cuda_graph_idle_us() {
        static const int64_t timeout = ggml_env_int("GGML_CUDA_GRAPH_IDLE_MS") * 1000;
        return timeout;
    }

    ggml_cuda_graph * cuda_graph(const ggml_cuda_graph_key & key, int64_t time_now = ggml_time_us()) {
        const int64_t idle_us = cuda_graph_idle_us();
        // Give cached graphs another idle interval to be reused after the context wakes up.
        if (idle_us && !cuda_graphs.empty() && time_now - last_graph_use_time >= idle_us) {
            next_graph_eviction_time = time_now + idle_us;
        }
        last_graph_use_time = time_now;

        // Zero disables time-based eviction; the node and executable caps still apply.
        if (idle_us && time_now >= next_graph_eviction_time) {
            next_graph_eviction_time = time_now + std::min<int64_t>(idle_us, 5'000'000);
            for (auto it = cuda_graphs.begin(); it != cuda_graphs.end(); ) {
                if (!(it->first == key) && time_now - it->second->last_used_time >= idle_us) {
                    ggml_ledger_add(ggml_ledger_slot_at("cuda.graph.evict.idle", device), (int64_t) it->second->num_nodes);
                    if (graph_trace_enabled()) {
                        GGML_LOG_INFO("graph_trace layer=cuda event=evict context=%p device=%d uid=%llu reason=idle nodes=%zu\n",
                            (void *) this, device, (unsigned long long) it->second->uid, it->second->num_nodes);
                    }
                    inner_retire_exec(it->second.get(), /*detach_graph=*/ true);
                    cuda_graph_forget(it->second.get());
                    it = cuda_graphs.erase(it);
                } else {
                    ++it;
                }
            }
        }

        auto it = cuda_graphs.find(key);
        if (it == cuda_graphs.end()) {
            it = cuda_graphs.emplace(key, std::make_unique<ggml_cuda_graph>()).first;
            it->second->key = &it->first; // a node's key stays where it is until the node is erased
            ggml_ledger_add(ggml_ledger_slot_at("cuda.graph.miss", device), key.n_nodes);
            if (graph_trace_enabled()) {
                GGML_LOG_INFO("graph_trace layer=cuda event=miss context=%p device=%d key=%p ggml_nodes=%d entries=%zu\n",
                    (void *) this, device, key.first_node, key.n_nodes, cuda_graphs.size());
            }
        }
        ggml_cuda_graph * graph = it->second.get();
        graph->last_used_time = time_now;
        if (graph->held && graph != cuda_graph_lru_tail) {
            cuda_graph_lru_unlink(graph);
            cuda_graph_lru_push(graph);
        }
        return graph;
    }

    // The CUDA graph executables a context keeps. Each holds device memory beside the buffers the scheduler sizes, a few
    // KiB for each node of its graph (2.75 on an RTX 5080), from a pool of the driver's that never shrinks: destroying
    // one returns nothing to the device, a later one reuses it, and the pool stays at the most nodes held at once. The
    // graphs a context computes follow its traffic (one per graph shape, and per graph slot for the same shape), bounded
    // otherwise only by GGML_CUDA_GRAPH_IDLE_MS (default 10000; 0 disables expiry), so a new one evicts the least recently used others until the nodes held
    // fit under GGML_CUDA_GRAPH_NODES (default 32768, 88 MiB on that card; 0 for no cap) and the executables under
    // GGML_CUDA_GRAPH_MAX (default 0, no cap). The memory follows the nodes, not the count: a -sm tensor split computes a
    // small graph for each all-reduce step on each device, hundreds a token, and a cap on the count below that evicts
    // every one of them before its turn comes round again, to be captured anew every token.
    static size_t cuda_graphs_max() {
        static const size_t n = (size_t) ggml_env_int("GGML_CUDA_GRAPH_MAX");
        return n;
    }
    static size_t cuda_graph_nodes_max() {
        static const size_t n = (size_t) ggml_env_int("GGML_CUDA_GRAPH_NODES");
        return n;
    }
    size_t cuda_graphs_held_max      = 0; // the most executables held at once here
    size_t cuda_graph_nodes_held_max = 0; // the most nodes they held at once here
    size_t cuda_graph_bytes_max      = 0; // the most device memory one took to instantiate here (cudaMemGetInfo around it)
    size_t cuda_graph_bytes          = 0; // and all of them

    // cudaMemGetInfo is a ~50 us driver round trip; the graph-memory floor only needs a fresh enough answer
    static constexpr int64_t mem_floor_max_age_us = 100000;
    int64_t cuda_mem_floor_us   = -1;
    size_t  cuda_mem_floor_free = 0;

    struct cuda_graphs_held {
        size_t graphs;
        size_t nodes;
    };

    // Whether an executable the caps evict is given to the graph being captured (ggml_cuda_graph_adopt) instead of
    // destroyed. GGML_CUDA_GRAPH_RECYCLE_LEGACY=1: it is destroyed and every new graph's is instantiated, as before.
    static bool cuda_graph_recycle() {
        static const bool on = !ggml_env_switch("GGML_CUDA_GRAPH_RECYCLE_LEGACY");
        return on;
    }

    // The executables held now and their nodes, and the graphs that have one from the least recently used to the most:
    // kept as executables come and go (cuda_graph_account) and as graphs are used (cuda_graph). cuda_graph_make_room
    // walked every graph of the context for both, twice when it evicted one: with 7,684 executables held a device
    // (four RTX PRO 6000 S, Nov 11, 2026) making one took 2.9 to 3.2 ms where it took 0.97 with under 2,000 held.
    cuda_graphs_held  cuda_graphs_held_now = { 0, 0 };
    ggml_cuda_graph * cuda_graph_lru_head  = nullptr;
    ggml_cuda_graph * cuda_graph_lru_tail  = nullptr;

    void cuda_graph_lru_unlink(ggml_cuda_graph * graph) {
        (graph->lru_prev ? graph->lru_prev->lru_next : cuda_graph_lru_head) = graph->lru_next;
        (graph->lru_next ? graph->lru_next->lru_prev : cuda_graph_lru_tail) = graph->lru_prev;
        graph->lru_prev = graph->lru_next = nullptr;
    }
    void cuda_graph_lru_push(ggml_cuda_graph * graph) { // the most recently used
        graph->lru_prev = cuda_graph_lru_tail;
        graph->lru_next = nullptr;
        (cuda_graph_lru_tail ? cuda_graph_lru_tail->lru_next : cuda_graph_lru_head) = graph;
        cuda_graph_lru_tail = graph;
    }

    // after `graph` got or lost its executable, or was captured again with one (its nodes may differ)
    void cuda_graph_account(ggml_cuda_graph * graph) {
        const bool held = graph->instance != nullptr;
        if (graph->held) {
            cuda_graphs_held_now.graphs--;
            cuda_graphs_held_now.nodes -= graph->held_nodes;
        }
        if (graph->held && !held) {
            cuda_graph_lru_unlink(graph);
        } else if (!graph->held && held) {
            cuda_graph_lru_push(graph);
        }
        graph->held       = held;
        graph->held_nodes = held ? graph->num_nodes : 0;
        if (held) {
            cuda_graphs_held_now.graphs++;
            cuda_graphs_held_now.nodes += graph->held_nodes;
        }
    }

    // before `graph` leaves the map: out of the totals and the list
    void cuda_graph_forget(ggml_cuda_graph * graph) {
        if (graph->held) {
            cuda_graphs_held_now.graphs--;
            cuda_graphs_held_now.nodes -= graph->held_nodes;
            cuda_graph_lru_unlink(graph);
            graph->held       = false;
            graph->held_nodes = 0;
        }
        graph->key = nullptr;
    }

    // before `graph` gets an executable: evict the least recently used others until it fits under the caps (alone, it is
    // kept whatever its nodes); returns what is held with it. With `donor`, one evicted graph whose capture has as many
    // CUDA nodes as `graph`'s is handed over whole instead of destroyed: the least recently used of those, when it was
    // last used within a second of the least recently used of all and is among the 256 after it, so it is of the
    // evaluation the caps would take from anyway (a graph rebuilt elsewhere leaves a twin of every one of its
    // executables, all last used together).
    bool stream_is_quiescent() {
        cudaStream_t s = streams[device][curr_stream_no];
        if (s == nullptr) {
            return true;
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const cudaError_t q = cudaStreamQuery(s);
        if (q == cudaErrorNotReady) {
            return false;
        }
        CUDA_CHECK(q);
        return true;
#else
        return false;
#endif
    }

    void inner_reap_retired() {
        if (inner_retiring.empty() || !stream_is_quiescent()) {
            return;
        }
        for (auto & r : inner_retiring) {
            r.destroy_handles();
        }
        inner_retiring.clear();
        inner_retiring_nodes = 0;
    }

    void inner_drain_retired() {
        if (inner_retiring.empty()) {
            return;
        }
        cudaStream_t s = streams[device][curr_stream_no];
        if (s != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(s));
        }
        for (auto & r : inner_retiring) {
            r.destroy_handles();
        }
        inner_retiring.clear();
        inner_retiring_nodes = 0;
    }

    // Move an inner graph executable out of live lookup into Retiring; defer destroy until stream quiescence.
    void inner_retire_exec(ggml_cuda_graph * g, bool detach_graph) {
        if (g->instance == nullptr) {
            return;
        }
        const bool quiescent = (g->exec_state != ggml_cuda_graph_exec_state::Executing) || stream_is_quiescent();
        if (quiescent && g->exec_state == ggml_cuda_graph_exec_state::Executing) {
            g->transition_exec(ggml_cuda_graph_exec_state::Ready);
        }
        if (g->exec_state != ggml_cuda_graph_exec_state::Retiring &&
            g->exec_state != ggml_cuda_graph_exec_state::Destroyed) {
            g->transition_exec(ggml_cuda_graph_exec_state::Retiring);
        }
        ggml_cuda_retired_inner_exec r;
        r.instance  = g->instance;
        r.num_nodes = g->held ? g->held_nodes : g->num_nodes;
        g->instance = nullptr;
        if (g->instance_source != nullptr && (detach_graph || g->instance_source != g->graph)) {
            r.instance_source = g->instance_source;
            if (g->graph == g->instance_source) {
                g->graph = nullptr;
            }
            g->instance_source = nullptr;
        }
        cuda_graph_account(g);
        if (quiescent) {
            r.destroy_handles();
        } else {
            inner_retiring_nodes += r.num_nodes;
            inner_retiring.push_back(r);
        }
        g->transition_exec(ggml_cuda_graph_exec_state::Destroyed);
        g->reset_exec_slot();
    }

    cuda_graphs_held cuda_graph_make_room(const ggml_cuda_graph * graph, std::unique_ptr<ggml_cuda_graph> * donor = nullptr) {
        inner_reap_retired();
        const size_t max       = cuda_graphs_max();
        const size_t max_nodes = cuda_graph_nodes_max();
        if (!max && !max_nodes && !graph_mem_stats_enabled() && !graph_trace_enabled()) {
            return {0, 0};
        }
        const bool stream_idle = stream_is_quiescent();
        for (;;) {
            cuda_graphs_held held = cuda_graphs_held_now; // the others' executables, and this graph's to come
            held.graphs += inner_retiring.size();
            held.nodes  += inner_retiring_nodes;
            if (graph->held) {
                held.graphs--;
                held.nodes -= graph->held_nodes;
            }
            held.graphs++;
            held.nodes += graph->num_nodes;
            ggml_cuda_graph * lru = cuda_graph_lru_head;
            if (lru == graph) {
                lru = lru->lru_next;
            }
            const bool fits = (max == 0 || held.graphs <= max) && (max_nodes == 0 || held.nodes <= max_nodes);
            if (fits || lru == nullptr) {
                return held;
            }
            bool give = false;
            if (donor != nullptr && *donor == nullptr) {
                int n = 0;
                for (ggml_cuda_graph * alike = lru; alike != nullptr && n < 256 &&
                        alike->last_used_time - lru->last_used_time <= 1'000'000; alike = alike->lru_next, ++n) {
                    if (alike == graph || alike->num_nodes != graph->num_nodes) {
                        continue;
                    }
                    if (alike->exec_state == ggml_cuda_graph_exec_state::Executing && stream_idle) {
                        alike->transition_exec(ggml_cuda_graph_exec_state::Ready);
                    }
                    if (alike->can_be_donor()) {
                        lru  = alike;
                        give = true;
                        break;
                    }
                }
            }
            ggml_ledger_add(ggml_ledger_slot_at(max && held.graphs > max ? "cuda.graph.evict.count_cap" : "cuda.graph.evict.node_cap",
                    device), (int64_t) lru->num_nodes);
            if (graph_trace_enabled()) {
                GGML_LOG_INFO("graph_trace layer=cuda event=evict context=%p device=%d uid=%llu reason=%s nodes=%zu held_graphs=%zu held_nodes=%zu\n",
                    (void *) this, device, (unsigned long long) lru->uid,
                    max && held.graphs > max ? "count_cap" : "node_cap", lru->num_nodes, held.graphs, held.nodes);
            }
            const auto it = cuda_graphs.find(*lru->key);
            GGML_ASSERT(it != cuda_graphs.end() && it->second.get() == lru);
            if (!give) {
                inner_retire_exec(lru, /*detach_graph=*/ true);
                cuda_mem_floor_invalidate();
            }
            cuda_graph_forget(lru);
            if (give) {
                *donor = std::move(it->second);
            }
            cuda_graphs.erase(it);
        }
    }

    // Whether the device has room for one more executable: GGML_CUDA_GRAPH_MEM_FLOOR_MIB free (default 64; 0: never
    // asked). An executable takes device memory for each node (about 2.75 KiB), and cudaGraphInstantiate on a device
    // with none left is not survivable: it returns cudaErrorMemoryAllocation, and an instantiate after that has ended
    // the process inside the driver (a segfault in cuGraphInstantiateWithFlags, CUDA 13.3). So a graph gets an
    // executable only while this holds, and is evaluated directly otherwise.
    std::vector<std::unique_ptr<ggml_cuda_outer_exec>> outer_donors;
    std::vector<std::unique_ptr<ggml_cuda_outer_exec>> outer_retiring;
    uint64_t                                           outer_exec_gen = 0;

    std::vector<ggml_cuda_retired_inner_exec> inner_retiring;
    size_t                                    inner_retiring_nodes = 0;

    // Retire an outer executable out of lookup/donor pools; destroy immediately only when quiescent.
    void outer_retire(std::unique_ptr<ggml_cuda_outer_exec> oe) {
        if (!oe) {
            return;
        }
        if (oe->state != ggml_cuda_graph_exec_state::Retiring &&
            oe->state != ggml_cuda_graph_exec_state::Destroyed) {
            oe->transition(ggml_cuda_graph_exec_state::Retiring);
        }
        if (oe->poll_quiescent()) {
            oe->destroy_handles();
            return;
        }
        outer_retiring.push_back(std::move(oe));
    }

    void outer_reap_retired() {
        for (auto it = outer_retiring.begin(); it != outer_retiring.end(); ) {
            if ((*it)->poll_quiescent()) {
                (*it)->destroy_handles();
                it = outer_retiring.erase(it);
            } else {
                ++it;
            }
        }
    }

    void outer_drain_retired() {
        for (auto & oe : outer_retiring) {
            oe->wait_quiescent();
            oe->destroy_handles();
        }
        outer_retiring.clear();
    }

    void outer_retire_all_donors(bool drain_immediately) {
        for (auto & oe : outer_donors) {
            outer_retire(std::move(oe));
        }
        outer_donors.clear();
        if (drain_immediately) {
            outer_drain_retired();
        }
    }

    size_t cuda_mem_floor(int64_t max_age_us, size_t min_cached_free) {
        const int64_t now = ggml_time_us();
        if (cuda_mem_floor_us < 0 || now - cuda_mem_floor_us > max_age_us || cuda_mem_floor_free < min_cached_free) {
            size_t free_bytes = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total));
            cuda_mem_floor_free = free_bytes;
            cuda_mem_floor_us   = now;
        }
        return cuda_mem_floor_free;
    }

    void cuda_mem_floor_invalidate() {
        cuda_mem_floor_us = -1;
    }

    bool cuda_graph_has_donor_room() {
        static const size_t floor_bytes = (size_t) ggml_env_int("GGML_CUDA_GRAPH_MEM_FLOOR_MIB") * 1024 * 1024;
        if (floor_bytes == 0) {
            return true;
        }
        return cuda_mem_floor(mem_floor_max_age_us, floor_bytes + 2ULL * 1024 * 1024 * 1024) >= floor_bytes + 512ULL * 1024 * 1024;
    }

    bool cuda_graph_has_room() {
        static const size_t floor_bytes = (size_t) ggml_env_int("GGML_CUDA_GRAPH_MEM_FLOOR_MIB") * 1024 * 1024;
        if (floor_bytes == 0) {
            return true;
        }
        size_t free_bytes = cuda_mem_floor(mem_floor_max_age_us, floor_bytes + 2ULL * 1024 * 1024 * 1024);
        if (free_bytes >= floor_bytes) {
            return true;
        }
        if (!outer_donors.empty() || !outer_retiring.empty() || !inner_retiring.empty()) {
            ggml_cuda_set_device(device);
            outer_retire_all_donors(/*drain_immediately=*/ false);
            outer_reap_retired();
            inner_reap_retired();
            cuda_mem_floor_invalidate();
            free_bytes = cuda_mem_floor(0, SIZE_MAX);
            if (free_bytes >= floor_bytes) {
                return true;
            }
        }
        if (cuda_graph_no_room++ == 0) {
            GGML_LOG_WARN("%s: %s: %.0f MiB of device memory free, under the %.0f MiB a CUDA graph executable is made "
                "with (GGML_CUDA_GRAPH_MEM_FLOOR_MIB): graphs without one are evaluated directly until there is room "
                "(logged once a context)\n", __func__, name.c_str(), free_bytes / 1048576.0, floor_bytes / 1048576.0);
        }
        return false;
    }
    size_t cuda_graph_no_room = 0; // evaluations that found none

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device);

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;
    ggml_cuda_gdn_gather_context gdn_gather_context;
    ggml_cuda_ssm_conv_update_context ssm_conv_update_context;
    ggml_cuda_short_conv_window_context short_conv_window_context;
    ggml_cuda_fattn_kv_live_context fattn_kv_live_context;
    ggml_cuda_pq2_prefetch pq2_next; // for the node being dispatched
    ggml_cuda_pq2_tile_counters pq2_tile_counters;
    ggml_cuda_mmvq_shared_q8_1 mmvq_shared_q8_1; // filled during a graph evaluation only
    // each stream's last routed-expert ring launch's ids in this graph evaluation (ggml_cuda_mul_mat_vec_q): a later
    // ring launch there reading the same ids reads them before its dependency wait (mmvq-moe.cu). A graph's tensor is
    // written once, and ggml-alloc hands its bytes on only past its last reader.
    const ggml_tensor * mmvq_moe_ids[GGML_CUDA_MAX_STREAMS] = {};
    ggml_cuda_moe_fuse_scratch moe_fuse; // Inkling 2's fused MoE chain (fuse-moe.cu), one graph evaluation's
    ggml_cuda_ssm_conv_ab_slots ssm_conv_ab_slots;
    ggml_cuda_hc_front_tickets hc_front_tickets;
    ggml_cuda_route_stats route_stats;
    ggml_cuda_mmq_route_log mmq_route_log;
    cudaEvent_t l2_issue_fork = nullptr; // the paced L2 issuer's fork from the evaluation's stream, and its join back
    cudaEvent_t l2_issue_join = nullptr;
    bool        l2_issue_open = false;   // an issuer was started and the stream has not waited for it
    bool        l2_issue_counter = false; // the open issuer forked through device arrival counters
    int         card_shared = 0; // live comms in which another rank of this backend runs on the same GPU (ggml_backend_cuda_comm_mark_shared)
    ggml_cuda_l2_issue_stop l2_issue_stop;
    ggml_cuda_arrival_counters arrival_counters;
    bool        l2_persisting = false;   // a launch was given a persisting L2 window (ggml_cuda_l2_persist_window)
    const ggml_cgraph * l2_graph_next = nullptr; // the graph after the next computed, while it computes (ggml_backend_graph_next)
    const ggml_cgraph * ar_hc_graph = nullptr;
    const ggml_tensor * ar_hc_completed = nullptr; // consumed once, only during an outer capture
    // the stream is being captured with the rest of an evaluation across backends (ggml_backend_cuda_capture_begin):
    // the graphs computed meanwhile are evaluated into it, with no CUDA graph of their own
    bool outer_capture = false;
    // incremented when legacy pool flushes/frees memory that retained outer captures may still reference
    std::atomic<uint64_t> capture_epoch{0};

    // Per-context staging for async batched H2D tensor writes (batch-copy.cu).
    struct ggml_cuda_async_batch_stage {
        static constexpr size_t max_bytes = 4*1024*1024;
        static constexpr int    n_slots   = 4;

        struct slot_t {
            unsigned char * host     = nullptr;
            size_t          cap      = 0;
            cudaEvent_t     event    = nullptr;
            bool            recorded = false;
        };

        unsigned char * dev_buf        = nullptr;
        size_t          dev_cap        = 0;
        slot_t          slots[n_slots] = {};
        int             cur_slot       = 0;
        bool            failed         = false;

        bool active() const {
            if (dev_buf != nullptr) {
                return true;
            }
            for (const auto & s : slots) {
                if (s.host != nullptr || s.event != nullptr) {
                    return true;
                }
            }
            return false;
        }

        void release() {
            for (auto & s : slots) {
                if (s.recorded && s.event != nullptr) {
                    (void) cudaEventSynchronize(s.event);
                    s.recorded = false;
                }
                if (s.event != nullptr) {
                    CUDA_CHECK(cudaEventDestroy(s.event));
                    s.event = nullptr;
                }
                if (s.host != nullptr) {
                    CUDA_CHECK(cudaFreeHost(s.host));
                    s.host = nullptr;
                    s.cap = 0;
                }
            }
            if (dev_buf != nullptr) {
                CUDA_CHECK(cudaFree(dev_buf));
                dev_buf = nullptr;
                dev_cap = 0;
            }
            cur_slot = 0;
            failed = false;
        }
    };

    ggml_cuda_async_batch_stage async_batch_stage;

    ~ggml_backend_cuda_context();

    // the current stream's PQ2_0 tile counter, or nullptr before the first graph evaluation made them
    int * pq2_tile_counter() { return pq2_tile_counters.ptr != nullptr ? pq2_tile_counters.ptr + curr_stream_no : nullptr; }

    // the current stream's hyper-connection front tickets, or nullptr before the first graph evaluation made them
    unsigned int * hc_front_ticket() {
        return hc_front_tickets.ptr != nullptr ? hc_front_tickets.ptr + curr_stream_no*ggml_cuda_hc_front_tickets::n_tokens : nullptr;
    }

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    ggml_cuda_gdn_gather_context & gdn_gathers() { return gdn_gather_context; }

    ggml_cuda_ssm_conv_update_context & ssm_conv_updates() { return ssm_conv_update_context; }

    ggml_cuda_short_conv_window_context & short_conv_windows() { return short_conv_window_context; }

    ggml_cuda_fattn_kv_live_context & fattn_kv_live() { return fattn_kv_live_context; }

    cublasHandle_t cublas_handle() {
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], CUBLAS_TF32_TENSOR_OP_MATH));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = 32 * 1024 * 1024;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
#endif
        }
        return cublas_handles[device][curr_stream_no];
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }
};

struct ggml_cuda_q8_layout {
    char * base = nullptr;
    size_t offset = 0;
    size_t bytes = 0;
    uint3 blocks_per_row = {};
};

struct ggml_cuda_mm_fusion_args_host {
    const ggml_tensor * x_bias = nullptr;
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * gate_bias = nullptr;
    const ggml_tensor * x_scale = nullptr;
    const ggml_tensor * gate_scale = nullptr;
    ggml_glu_op glu_op;
    float glu_limit = 0.0f; // > 0: before the GLU, the gate clamped to at most glu_limit and x to +-glu_limit (a SwiGLU limit)
    float glu_beta  = 0.0f; // GGML_GLU_OP_SITU: the gate's softcap
    float glu_lb    = 0.0f; // GGML_GLU_OP_SITU: x's softcap, none when <= 0
    const ggml_tensor * rms_norm = nullptr; // a weightless RMS_NORM whose input src1 is: the dot products take its scale (mmvf)
    ggml_prec prec_src1 = GGML_PREC_UNDEFINED; // src1 precision requested by the fused MUL_MATs (MMQ)
    const ggml_tensor * shared_up = nullptr;
    const ggml_tensor * shared_gate = nullptr;
    ggml_tensor * shared_dst = nullptr;
};
struct ggml_cuda_mm_fusion_args_device {
    const void * x_bias = nullptr;
    const void * gate = nullptr;
    const void * gate_bias = nullptr;
    const void * x_scale = nullptr;
    const void * gate_scale = nullptr;
    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    float glu_beta  = 0.0f;
    float glu_lb    = 0.0f;
    bool  rms_norm = false;
    float rms_norm_eps = 0.0f;
    ggml_cuda_q8_layout q8_layout;
    ggml_cuda_q8_layout gate_q8_layout;
    const void * shared_up = nullptr;
    const void * shared_gate = nullptr;
    float * shared_dst = nullptr;
    uint32_t shared_stride_col_dst = 0;
};

struct ggml_cuda_kernel_launch_params {
    dim3 block_nums;
    dim3 block_dims;
    size_t shmem;
    cudaStream_t stream;
#if defined(GGML_CUDA_USE_L2_WINDOW)
    cudaAccessPolicyWindow l2_window = {}; // num_bytes 0: none; else a launch attribute, kept by a capture in the node
#endif // defined(GGML_CUDA_USE_L2_WINDOW)

    // size_t shmem
    ggml_cuda_kernel_launch_params(const dim3& block_nums_, const dim3& block_dims_, const size_t shmem_, const cudaStream_t stream_)
        : block_nums(block_nums_), block_dims(block_dims_), shmem(shmem_), stream(stream_) {}

    // Some call sites pass ints instead of the required size_t. This 2nd constructor casts int->size_t to avoid these -Wnarrowing warnings.
    ggml_cuda_kernel_launch_params(const dim3& block_nums_, const dim3& block_dims_, const int shmem_, const cudaStream_t stream_)
        : block_nums(block_nums_), block_dims(block_dims_), shmem((size_t)shmem_), stream(stream_) {}
};

#if defined(GGML_CUDA_USE_PDL)
struct ggml_cuda_pdl_config {
    cudaLaunchAttribute attr[2];
    cudaLaunchConfig_t  cfg;

    // PDL if pdl, and the params' L2 access policy window if it has one
    ggml_cuda_pdl_config(const ggml_cuda_kernel_launch_params & params, const bool pdl = true) {
        cfg = {};
        cfg.gridDim          = params.block_nums;
        cfg.blockDim         = params.block_dims;
        cfg.dynamicSmemBytes = params.shmem;
        cfg.stream           = params.stream;
        cfg.attrs            = attr;
        cfg.numAttrs         = 0;

        if (pdl) {
            attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
            ++cfg.numAttrs;
        }
        if (params.l2_window.num_bytes > 0) {
            attr[cfg.numAttrs].id                     = cudaLaunchAttributeAccessPolicyWindow;
            attr[cfg.numAttrs].val.accessPolicyWindow = params.l2_window;
            ++cfg.numAttrs;
        }
    }

    // Delete due to &attr
    ggml_cuda_pdl_config(const ggml_cuda_pdl_config&) = delete;
    ggml_cuda_pdl_config& operator=(const ggml_cuda_pdl_config&) = delete;
    ggml_cuda_pdl_config& operator=(ggml_cuda_pdl_config&&) = delete;

};

// whether kernel can be launched with PDL on the current device (also honors GGML_CUDA_PDL=0), defined in ggml-cuda.cu
bool ggml_cuda_kernel_can_use_pdl(const void * kernel);

#endif //defined(GGML_CUDA_USE_PDL)

// PDL and __restrict__ need to be mutually exclusive, see https://github.com/ggml-org/llama.cpp/pull/24030
# if (defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER)
# define GGML_CUDA_RESTRICT
# else
# define GGML_CUDA_RESTRICT __restrict__
# endif // defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER

template<typename Kernel, typename... Args>
static __inline__ void ggml_cuda_kernel_launch(Kernel kernel, const ggml_cuda_kernel_launch_params & launch_params, Args&&... args) {
#if defined(GGML_CUDA_USE_PDL)
    const bool pdl = ggml_cuda_kernel_can_use_pdl(reinterpret_cast<const void *>(kernel));
    if (pdl || launch_params.l2_window.num_bytes > 0) {
        auto pdl_cfg = ggml_cuda_pdl_config(launch_params, pdl);

        CUDA_CHECK(cudaLaunchKernelEx(&pdl_cfg.cfg, kernel, std::forward<Args>(args)... ));
        return;
    }
#endif //defined(GGML_CUDA_USE_PDL)

    kernel<<<launch_params.block_nums, launch_params.block_dims, launch_params.shmem, launch_params.stream>>>(std::forward<Args>(args)... );
    CUDA_CHECK(cudaGetLastError());
}

static inline bool ggml_cuda_devices_share_gpu(const int * devices, size_t n_devices) {
    const auto & info = ggml_cuda_info();
    for (size_t i = 0; i < n_devices; ++i) {
        for (size_t j = i + 1; j < n_devices; ++j) {
            if (info.devices[devices[i]].physical_device == info.devices[devices[j]].physical_device) {
                return true;
            }
        }
    }
    return false;
}

static inline bool ggml_cuda_devices_have_nvlink(const int * devices, size_t n_devices) {
    if (n_devices < 2) {
        return false;
    }
    const auto & info = ggml_cuda_info();
    for (size_t i = 0; i < n_devices; ++i) {
        const int pa = info.devices[devices[i]].physical_device;
        if (pa < 0 || pa >= GGML_CUDA_MAX_DEVICES) {
            return false;
        }
        for (size_t j = i + 1; j < n_devices; ++j) {
            const int pb = info.devices[devices[j]].physical_device;
            if (pb < 0 || pb >= GGML_CUDA_MAX_DEVICES || pa == pb || !info.nvlink[pa][pb]) {
                return false;
            }
        }
    }
    return true;
}
