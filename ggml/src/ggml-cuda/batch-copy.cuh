#pragma once

#include "ggml-backend.h"

bool ggml_cuda_get_tensor_n(int device,
        const ggml_tensor * const * tensors, void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors);

// the bytes of the scratch each card keeps for batched copies
constexpr size_t ggml_cuda_tensor_n_stage_bytes = 4*1024*1024;

// A batch of tensor ranges copied through the scratch: a kernel gathers the ranges and they go to host memory as one copy per run of adjacent host ranges (get), or they come that way and a kernel scatters them (set).
// false: nothing was copied (fewer than a few ranges fit the scratch, the ranges written overlap, or there is no scratch).
bool ggml_cuda_get_tensor_n_staged(int device,
        const ggml_tensor * const * tensors, void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors);

bool ggml_cuda_set_tensor_n_staged(int device,
        const ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors);

struct ggml_backend_cuda_context;

bool ggml_cuda_set_tensor_n(int device,
        ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors);

// Async batched H2D writes on ctx.stream(). Returns false if caller should fall back to sequential copies.
bool ggml_cuda_set_tensor_n_async(ggml_backend_cuda_context & ctx,
        ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors, bool allow_pinned);

// A copy of rows rows of size bytes, between device memory and pinned host memory the device can address.
struct ggml_cuda_copy_2d_descriptor {
    const unsigned char * src;
    unsigned char *       dst;
    size_t                size;
    size_t                rows;
    size_t                src_stride;
    size_t                dst_stride;
};

// the most bytes of one copy ggml_cuda_copy_2d_batch takes: one block makes it, a larger one is the copy engine's
constexpr size_t ggml_cuda_copy_2d_batch_max = 64*1024;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// copies[0..n) on stream, one kernel launch, in no set order: copies is in pinned host memory, and it and the host memory
// the copies read or write stay until the stream has passed them.
void ggml_cuda_copy_2d_batch(cudaStream_t stream, const ggml_cuda_copy_2d_descriptor * copies, size_t n);
#endif
