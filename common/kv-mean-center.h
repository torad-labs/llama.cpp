#pragma once

#include <cstdint>
#include <string>
#include <vector>

// Shared GGUF file format for the KV-cache mean-centering bias vectors produced by
// tools/kv-mean-center and consumed by llama_kv_cache::load_kv_mean_center() (see
// docs/kv-mean-center.md).
//
// The file stores one F32 tensor per model layer and per cache kind that has a bias:
//   "kv_bar.blk.<il>.k"  K bias, n_embd_head_k(il) * n_head_kv(il) values laid out as
//                        [n_embd_head_k, n_head_kv] (channel-fastest), matching the memory
//                        layout of the K tensor at the point it is written into the cache.
//   "kv_bar.blk.<il>.v"  V bias, same layout with n_embd_head_v(il).
// A layer may carry one, both or neither.

// per-layer entry to write; a field that is empty means "no bias for this layer" (skipped on write)
struct common_kv_mean_center_layer {
    int32_t            il = -1;
    std::vector<float> bias;   // K bias, length n_embd_head_k(il) * n_head_kv(il)
    std::vector<float> v_bias; // V bias, length n_embd_head_v(il) * n_head_kv(il)
};

// write a K/V-cache mean-centering bias file in GGUF format.
// `k_rot` / `v_rot` record whether the corresponding bias was measured with the Hadamard
// cache rotation active (stored as the "kv_mean_center.k_rot" / "kv_mean_center.v_rot" KVs);
// the loader refuses a bias whose basis does not match the inference-time rotation state.
// returns false (and logs an error) on failure.
bool common_kv_mean_center_write(
        const std::string & fname,
        const std::vector<common_kv_mean_center_layer> & layers,
        bool k_rot = false,
        bool v_rot = false);
