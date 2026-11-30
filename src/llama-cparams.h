#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_seq_cells = 0; // the cells a sequence of a shared pool holds at most (LLAMA_KV_SEQ_CELLS); 0: the pool's
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_seq_devices = 1; // sequences are pinned by seq_id % n_seq_devices
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    uint32_t n_swa_mtp;       // MTP context: the attention window over a sequence's last positions (0 = the whole context)
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    // lens rows the host buffer holds: one sampled row per sequence plus every drafted row a
    // speculative verify batch can carry (n_rs_seq is the draft length the context can roll back)
    uint32_t n_lens_rows() const { return n_seq_max * (1 + n_rs_seq); }

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_lid;          // use fused lightning indexer
    bool auto_flid;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool fused_dsv4_hc_weights; // pre, post and comb from the mixes in one op
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool fused_kv_rows;      // unified cache: attend to the cells of each sequence only (ggml_flash_attn_ext_rows)
    bool auto_fkvr;
    bool fused_rel_pos;      // Inkling 2: the relative position bias inside the attention kernel (ggml_flash_attn_ext_add_rel_pos)
    bool rel_query_group;    // a sequence's token and its drafts read each cell of the relative attention once together
    bool rel_decode_rows;    // Inkling 2: a decode step's mask is classed by its rows' cells together, at 1 to 32 rows
    bool auto_frel;
    bool fused_inkling2;     // Inkling 2: the residual depth mix, the norm clips and the output gate as one op each
    bool auto_finkling2;
    bool fused_inkling2_conv; // Inkling 2: each short convolution of a layer as one op (ggml_short_conv)
    bool auto_fconv;
    bool fused_inkling2_loop_control; // Inkling 2 Loop: each controller of a looped layer as one op (ggml_loop_control)
    bool auto_floopctl;
    bool no_perf;
    bool op_offload;
    bool kv_unified;
    bool attn_mask_bits;     // the KV attention mask is bit-packed (GGML_TYPE_I16) instead of f16; only with flash_attn
    bool pipeline_parallel;
    bool training;           // set by llama_opt_init()
    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs

    size_t moe_cache_size;
    float  moe_cache_cpu_share;
    bool logits_gather = false; // -sm tensor: the logits are split by vocab, and backend sampling gathers them first
    int32_t n_logits_parts = 1;   // devices that each hold a share of the vocab's logits: 1 unless -sm tensor
    int32_t n_out_candidates = 0; // each output row as its k largest logits, 0 for the row (llama_set_output_candidates)
    int32_t n_out_skip       = 0; // skip list width of compact greedy rows, 0 for off (llama_set_output_skip)

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_dev; // write enabled layer inputs to a device buffer instead of host
    bool embeddings_nextn_dev;     // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()

    std::vector<int32_t> lens_layers; // layers whose output the logit lens reads through the head (empty = off)
    bool lens_channels = false;       // also read each lens layer's block input and its attention and FFN contributions, through the same head, in the block output's scale

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;
};
