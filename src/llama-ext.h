#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Restrict the MTP draft head to these token ids (strictly increasing): a draft step then reads their rows of
// the LM head only, and every other token's draft logit is -inf. Call before the MTP context is created.
// Returns false (and logs why) for a model whose MTP graph cannot score a trimmed head.
LLAMA_API bool llama_model_set_draft_vocab(struct llama_model * model, const llama_token * ids, size_t n_ids);

// GLM MTP index reuse: 0 starts a draft round, successive positive steps may reuse its
// pooled selection, and -1 ends it. Unsupported contexts return false. Prompt/catch-up
// decodes must happen outside a round. KV mutations invalidate every retained selection.
LLAMA_API bool llama_mtp_draft_step(struct llama_context * ctx, int32_t step);

// Retain bounded GLM MTP shapes in the existing three extra graph slots: the head's generation/catch-up shapes on its
// context, and the verifications of its drafts on the target's (n_max + 1 rows a sequence). Set during drafter setup.
// Zero restores the default 32-row limit; unsupported contexts return false.
LLAMA_API bool llama_set_mtp_graph_reuse(struct llama_context * ctx, int32_t n_max);

// True while a lazy grammar sampler waits for its trigger: its apply leaves every logit as it is until then.
// False for any other sampler, and for a grammar that constrains (triggered, or not lazy).
LLAMA_API bool llama_sampler_grammar_awaiting_trigger(const struct llama_sampler * smpl);

// Token-ID bitset for built-in grammars. Returns false for other sampler types.
LLAMA_API bool llama_sampler_grammar_allowed_mask(const struct llama_sampler * smpl, std::vector<uint64_t> & allowed);

// Raw row draws with grammar masking. LLAMA_TOKEN_NULL leaves the draw to the candidate path.
LLAMA_API llama_token llama_sampler_chain_sample_row_masked(
        struct llama_sampler * chain, const float * logits, int32_t n_vocab, const uint64_t * allowed);
LLAMA_API llama_token llama_sampler_chain_reject_row_masked(
        struct llama_sampler * chain, const float * logits, int32_t n_vocab, const uint64_t * allowed,
        llama_token draft, const llama_token_data * q, size_t n_q, double u_accept, double u_residual);

// A temperature-zero greedy chain whose logit changes are one bias and one penalties sampler, before any filter: the
// most token IDs it can change (distinct bias IDs plus the penalty window), or -1 for any other chain.
LLAMA_API int32_t llama_sampler_chain_greedy_adjusted_max(const struct llama_sampler * chain);

// Append the token IDs such a chain changes now: its bias IDs and the tokens in its penalty window.
LLAMA_API void llama_sampler_chain_greedy_adjusted(const struct llama_sampler * chain, std::vector<llama_token> & ids);

// Select from a greedy shortlist of raw logits: the chain's bias and penalties are applied here, in chain order. The
// shortlist must hold every adjusted ID and the best unadjusted one. skip_nan: no NaN is selected, as a whole row cut
// to its largest logits first selects (common_sampler_top_k_candidates); else a NaN at token 0 is, as a scan in token
// order selects, and token 0 must then be in the shortlist when it is NaN.
LLAMA_API llama_token llama_sampler_chain_sample_greedy_candidates(const struct llama_sampler * chain, const llama_sampling_row & row, bool skip_nan);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

// Supply input tensor bytes without storing an intermediate model. The GGUF provides the tensor descriptors.
using llama_quant_read_tensor = bool (*)(const char * name, size_t offset, void * dst, size_t size, void * user_data);
LLAMA_API uint32_t llama_model_quantize_with_reader(
        const char * fname_inp, const char * fname_out, const llama_model_quantize_params * params,
        llama_quant_read_tensor reader, void * user_data);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// Marks the entries that a decision head (clef, vllm-decision2) reads, the default is 0
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// A run of entries with the same value is one span, spans must be separated by entries with value 0
// An option belongs to the last question before it
enum llama_decision_order {
    LLAMA_DECISION_ORDER_NONE            = 0, // not read by the head
    LLAMA_DECISION_ORDER_QUESTION_NOUL   = 1, // text of a question
    LLAMA_DECISION_ORDER_QUESTION_CHOICE = 2,
    LLAMA_DECISION_ORDER_QUESTION_SCORE  = 3,
    LLAMA_DECISION_ORDER_OPTION          = 4, // text of an option
};
// The embeddings output has one value per entry: row i is the score of option i
LLAMA_API bool llama_batch_ext_set_decision_order(struct llama_batch_ext * batch, int32_t idx, enum llama_decision_order order);

// Questions packed after a shared state in one sequence, contexts without memory only
// 0 (default) is the state, k > 0 the k-th question; full attention layers hide other questions from a question
LLAMA_API bool llama_batch_ext_set_decision_group(struct llama_batch_ext * batch, int32_t idx, int32_t group);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// The MTP head reads the target's next-token hidden rows in device memory (GLM5NEXT; common turns it on with
// LLAMA_MTP_DEVICE_H=1). Binding gives the target a store of rows in the memory of its output device (on every card
// under -sm tensor): each target batch of at least LLAMA_MTP_DEVICE_H_MIN_ROWS rows (default 64) writes every row there
// by batch index, and the head gathers its rows there instead of from a host copy. Returns false, and both contexts
// keep the host path, when the pair cannot take it: another model, another arch, a masked target, pooling, or no room
// for the store itself. Once the store is in place, binding reserves both contexts' graphs again with it, and like a
// context's first reserve that throws std::runtime_error when the devices cannot hold them; neither context is usable
// after such a throw, so a caller short of memory fails as it would at context creation.
LLAMA_API bool    llama_set_nextn_source(struct llama_context * ctx_dft, struct llama_context * ctx_tgt, int32_t n_keep = 0);

// Optional sequence-owned rows, separate from the two reusable batch halves. A retained binding stores short batches too.
LLAMA_API bool    llama_nextn_keep_rows(struct llama_context * ctx_tgt, llama_seq_id seq, const int32_t * rows, int32_t n);
LLAMA_API bool    llama_nextn_keep_rows_at(struct llama_context * ctx_tgt, llama_seq_id seq, const int32_t * rows, int32_t n, int32_t dst_offset);
LLAMA_API int32_t llama_nextn_kept_row(const struct llama_context * ctx_tgt, llama_seq_id seq, int32_t row);
LLAMA_API bool    llama_nextn_kept_get(struct llama_context * ctx_tgt, int32_t ref, float * dst);
LLAMA_API bool    llama_nextn_kept_set(struct llama_context * ctx_tgt, int32_t ref, const float * src);

// the rows the target's last decode left in the store: its batch's row count, or 0 when it did not write the store
LLAMA_API int32_t llama_get_nextn_store_rows(const struct llama_context * ctx_tgt);

// for the head's next decode, of a batch without embd: per batch row, the target batch row whose hidden row it reads,
// or -(c + 1) for host carry row c, or an owned reference from llama_nextn_kept_row (seq -1 gives zeros).
LLAMA_API void    llama_set_nextn_h_rows(struct llama_context * ctx_dft, const int32_t * src, int32_t n,
                                         const float * carry, int32_t n_carry);

// copies the listed batch rows of the target's last write to dst, n rows of n_embd floats
LLAMA_API bool    llama_get_embeddings_nextn_row_list(struct llama_context * ctx_tgt, const int32_t * rows, int32_t n, float * dst);

// the hidden rows the target has copied to host memory since it was created
LLAMA_API int64_t llama_get_nextn_rows_to_host(const struct llama_context * ctx_tgt);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);
