// Fixed-cost histories run with LLAMA_MTP_TIMING_LEGACY=1; synthetic boundaries test service costs, and timed-driver tests default wiring.
// The MTP drafter driven the way the server drives it: target verification batches, process, draft, accept, begin and
// end, on a small GLM-5.3 model with its NextN head.
//
// Goal: with --spec-draft-mtp-adaptive COST each sequence drafts either one token or --spec-draft-n-max tokens a round,
// from the acceptance of its own MTP drafts in the current request. It drafts the full depth while the extra tokens the
// positions past the first are expected to land, relative to a one-token round, exceed (n_max - 1) * COST. Shapes stay
// stable: a sequence's depth holds for windows of 8 of its rounds, the first window of a request is full depth, and a
// one-token window ends in one full-depth probe. Concurrent batches use one pooled policy and probe cadence, not the maximum of individual choices.
// Another sequence's isolated rounds, an earlier request on the same slot, and a
// round verified twice (a checkpoint replay) never move it. Without the flag every round drafts n_max, as before.
// With --spec-draft-n-min m the low depth is max(1, m), capped at n_max, before the request's output limit shortens a draft.
// Full depth is kept while the tokens past the low depth pay for their added time; at m == n_max the depth stays n_max, and m > n_max disables drafting.
// When all drafts start landing after two windows capped at m, full depth returns within three windows and stays there.
// The head's kept hidden row stays the target row that a verification accepted, however the batch is laid out.
// A request with an image keeps drafting: the head takes the image's rows, so its cells stay consecutive with the target's.
// With LLAMA_MTP_DEVICE_H=1 the head reads a long target batch's hidden rows where the target left them, in device memory:
// the same drafts, kept rows and target logits as the host path, byte for byte. Retained rows reach the host only when serialized.

#include "common.h"
#include "log.h"
#include "llama.h"
#include "llama-cpp.h"
#include "speculative.h"
#include "sampling.h"
#include "gguf.h"
#include "ggml-cpp.h"

#include "../src/llama-arch.h"
#include "../src/llama-ext.h"
#include "../src/llama-model.h"
#include "../src/llama-model-saver.h"
#include "../src/llama-memory-hybrid.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <cmath>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr int N_SEQ  = 3;
static constexpr int N_MAX  = 2;
static constexpr int WINDOW = 8;

// the target's batch as the drafter takes it (common_speculative_process reads a common_batch): the same rows, viewed
static common_batch drafter_view(llama_context * ctx, const llama_batch & batch) {
    common_batch res(ctx);
    GGML_ASSERT(res.n_pos == 1);
    const size_t n_embd = (size_t) llama_model_n_embd_inp(llama_get_model(ctx));
    for (int i = 0; i < batch.n_tokens; ++i) {
        const bool output = batch.logits[i] != 0;
        const int32_t idx = batch.token ?
            res.add(batch.token[i], batch.pos[i], batch.seq_id[i][0], output) :
            res.add_embd({ batch.embd + (size_t) i*n_embd, 1, n_embd }, &batch.pos[i], batch.seq_id[i][0], output);
        for (int s = 1; s < batch.n_seq_id[i]; ++s) {
            res.add_seq(idx, batch.seq_id[i][s]);
        }
    }
    return res;
}

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    size_t seed = *(const size_t *) userdata;
    seed ^= std::hash<std::string>()(tensor->name);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dis(0.0f, 1.0e-2f);
    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(ne);
        for (auto & v : tmp) v = dis(gen);
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(ne);
        for (auto & v : tmp) v = ggml_fp32_to_fp16(dis(gen));
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("fatal error");
    }
}

// the GLM-5.3 fixture of test-llama-archs: KDA and DSA layers, routed experts, and one NextN block
static gguf_context_ptr glm_gguf() {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_GLM5NEXT, ret.get());
    const uint32_t n_embd = 128, n_head = 4, n_ff = 192, n_layer = 3;
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llm_arch_name(LLM_ARCH_GLM5NEXT));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                uint32_t(128));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            uint32_t(128));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS,      uint32_t(1));
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,       n_ff);
    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,     false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,               1.0f);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,   uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,      n_head);
    const uint32_t n_head_kv[] = {1, 0, 1};
    gguf_set_arr_data(ret.get(), ms.llm_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV).c_str(), GGUF_TYPE_UINT32,
            n_head_kv, sizeof(n_head_kv) / sizeof(n_head_kv[0]));
    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS,  8.0f);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(0));
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-6f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,           uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         uint32_t(16));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,     uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,     uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,          uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,     uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS,   uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,          uint32_t(4));
    const uint32_t rope_sections[] = {8, 8, 8, 8};
    gguf_set_arr_data(ret.get(), ms.llm_kv(LLM_KV_ROPE_DIMENSION_SECTIONS).c_str(), GGUF_TYPE_UINT32,
            rope_sections, sizeof(rope_sections) / sizeof(rope_sections[0]));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1.0e-6f);
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                 1.0f);
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                  true);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,                      "no_vocab");
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);
    ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,              n_ff);
    ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,         uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_COUNT,                      uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,               uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,                uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,                1.0f);
    ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,                 uint32_t(1));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,       2*n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,      uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,       uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,   n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,      uint32_t(2));
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,         uint32_t(128));
    ms.add_kv(LLM_KV_KDA_SAFE_GATE,        true);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND, -5.0f);
    return ret;
}

static llama_model_ptr glm_model(size_t seed, std::vector<ggml_backend_dev_t> devices = {},
        llama_split_mode split = LLAMA_SPLIT_MODE_LAYER, bool no_alloc = false) {
    auto gguf = glm_gguf();
    if (!devices.empty()) {
        llama_model_saver ms(LLM_ARCH_GLM5NEXT, gguf.get());
        ms.add_kv(LLM_KV_EXPERT_COUNT, uint32_t(8));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(128));
    }
    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = [](float, void *) { return true; };
    mparams.load_mtp = true;
    mparams.no_alloc = no_alloc;
    devices.push_back(nullptr);
    mparams.devices = devices.data();
    mparams.split_mode = split;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data, &seed, mparams));
    if (!model) {
        throw std::runtime_error("failed to create the GLM model");
    }
    return model;
}

// one server: the target context, the MTP head's context made by the server's own path, and the drafter
struct server_rig {
    common_params params;
    llama_context_ptr tgt;
    common_speculative_init_result_ptr init;
    common_speculative_ptr spec;
    int32_t n_vocab = 0;
    int32_t n_max   = N_MAX;

    struct seq {
        llama_pos    n_past  = 0;
        llama_token  id_last = 0;
        llama_tokens prompt;
        llama_tokens draft;
    };
    std::vector<seq> seqs = std::vector<seq>(N_SEQ);

    // the target's logits of the last batch's output rows, in batch order
    std::vector<float> logits;
    size_t selection_reads = 0;
    std::vector<bool> selection_seqs;
    // with count_passes: the target graphs computed so far, one per ubatch the batch was split into
    int target_passes = 0;
    std::function<void()> on_draft_eval;

    server_rig(llama_model * model, float adaptive, int32_t n_max = N_MAX, int32_t n_min = 0, int32_t n_ubatch_dft = 0,
               ggml_type type_idx = GGML_TYPE_F16, int32_t n_ubatch_tgt = 512,
               bool private_streams = false, bool q8_cache = false, int32_t n_seq = N_SEQ,
               bool observe_selections = false, bool count_passes = false, std::function<void()> on_draft_eval = {})
        : n_max(n_max), on_draft_eval(std::move(on_draft_eval)) {
        seqs.resize(n_seq);
        selection_seqs.resize(n_seq);
        params.n_ctx      = 8192;
        params.cache_type_idx = type_idx;
        params.n_parallel = n_seq;
        params.n_batch    = 512;
        params.n_ubatch   = n_ubatch_tgt;
        params.kv_unified = !private_streams;
        if (private_streams) {
            params.n_ctx = n_seq*1024;
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        params.cpuparams.n_threads       = 4;
        params.cpuparams_batch.n_threads = 4;
        params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        params.speculative.draft.n_max = n_max;
        params.speculative.draft.n_min = n_min;
        params.speculative.draft.n_ubatch = n_ubatch_dft;
        params.speculative.draft.mtp_adaptive = adaptive;
        if (q8_cache) {
            params.cache_type_k = params.cache_type_v = params.cache_type_s = params.cache_type_idx = GGML_TYPE_Q8_0;
            params.speculative.draft.cache_type_k = params.speculative.draft.cache_type_v = GGML_TYPE_Q8_0;
        }
        const auto limits = common_speculative_get_output_limits(params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
        params.n_outputs_max         = limits.total;
        params.n_outputs_max_per_seq = limits.per_seq;

        if (count_passes) {
            // every target graph ends in its logits: one result_output per computed ubatch
            params.cb_eval = [](ggml_tensor * t, bool ask, void * data) {
                if (ask && strcmp(t->name, "result_output") == 0) { ++static_cast<server_rig *>(data)->target_passes; }
                return false;
            };
            params.cb_eval_user_data = this;
        }
        tgt.reset(llama_init_from_model(model, common_context_params_to_llama(params)));
        params.cb_eval = nullptr;
        params.cb_eval_user_data = nullptr;
        if (!tgt) {
            throw std::runtime_error("failed to create the target context");
        }
        common_params params_dft = common_base_params_to_speculative(params);
        if (observe_selections || this->on_draft_eval) {
            params_dft.cb_eval = [](ggml_tensor * t, bool ask, void * data) {
                auto & rig = *static_cast<server_rig *>(data);
                if (!ask) { return false; }
                if (rig.on_draft_eval) { rig.on_draft_eval(); }
                if (t->op != GGML_OP_GET_ROWS || !rig.init) { return false; }
                auto * draft = static_cast<llama_memory_hybrid *>(llama_get_memory(rig.init->context()))->get_mtp_index();
                for (size_t seq = 0; seq < rig.seqs.size(); ++seq) {
                    const auto bank = draft->backend_row(seq);
                    if (bank && t->src[0] == bank->tensor && bank->tensor->ne[1] == (int64_t) rig.seqs.size()) {
                        ++rig.selection_reads;
                        rig.selection_seqs[seq] = true;
                    }
                }
                return false;
            };
            params_dft.cb_eval_user_data = this;
        }
        init = common_speculative_init_from_params(params_dft, model, tgt.get());
        if (!init->context()) {
            throw std::runtime_error("failed to create the MTP context");
        }
        params.speculative.draft.ctx_tgt = tgt.get();
        params.speculative.draft.ctx_dft = init->context();
        spec.reset(common_speculative_init(params.speculative, n_seq));
        if (!spec) {
            throw std::runtime_error("failed to create the drafter");
        }
        n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    }

    // the target computes a batch of rows, each sequence's rows consecutive; the drafter sees it as the server shows it
    // returns, per sequence, the batch index of its first row
    std::map<llama_seq_id, int> decode(const std::vector<std::pair<llama_seq_id, llama_tokens>> & rows) {
        int n = 0;
        for (const auto & r : rows) n += (int) r.second.size();
        llama_batch batch = llama_batch_init(n, 0, 1);
        std::map<llama_seq_id, int> first;
        for (const auto & r : rows) {
            // as the server asks: every row of a verification, the last row of a prompt
            const size_t n_out = r.second.size() <= (size_t) (1 + n_max) ? r.second.size() : 1;
            first[r.first] = batch.n_tokens;
            for (size_t i = 0; i < r.second.size(); ++i) {
                common_batch_add(batch, r.second[i], seqs[r.first].n_past++, { r.first }, i + n_out >= r.second.size());
            }
        }
        const int rc = llama_decode(tgt.get(), batch);
        const bool ok = rc == 0 && common_speculative_process(spec.get(), drafter_view(tgt.get(), batch));
        logits.clear();
        for (int i = 0; ok && i < batch.n_tokens; ++i) {
            if (batch.logits[i]) {
                const float * row = llama_get_logits_ith(tgt.get(), i);
                logits.insert(logits.end(), row, row + n_vocab);
            }
        }
        llama_batch_free(batch);
        if (!ok) {
            throw std::runtime_error("failed to decode a target batch");
        }
        return first;
    }

    // an image piece of a sequence: n rows of embeddings and no tokens, shown to the drafter as the server's callback does
    void image(llama_seq_id s, const std::vector<float> & embd, int n) {
        const int n_embd_inp = llama_model_n_embd_inp(llama_get_model(tgt.get()));
        llama_batch batch = llama_batch_init(n, n_embd_inp, 1);
        std::memcpy(batch.embd, embd.data(), (size_t) n*n_embd_inp*sizeof(float));
        for (int i = 0; i < n; ++i) {
            batch.pos[i]       = seqs[s].n_past++;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = s;
            batch.logits[i]    = false;
        }
        batch.n_tokens = n;
        const bool ok = llama_decode(tgt.get(), batch) == 0 && common_speculative_process(spec.get(), drafter_view(tgt.get(), batch));
        llama_batch_free(batch);
        logits.clear();
        if (!ok) {
            throw std::runtime_error("failed to decode an image piece");
        }
        seqs[s].prompt.insert(seqs[s].prompt.end(), n, LLAMA_TOKEN_NULL);
    }

    llama_tokens tokens(std::mt19937 & rng, int n) const {
        std::uniform_int_distribution<int> dis(0, n_vocab - 1);
        llama_tokens out(n);
        for (auto & t : out) t = dis(rng);
        return out;
    }

    // a new request on a slot: the last one released and its cells cleared, the prompt, then generation begins
    void request(llama_seq_id s, std::mt19937 & rng, int n_prompt) {
        common_speculative_end(spec.get(), s);
        llama_memory_seq_rm(llama_get_memory(tgt.get()), s, -1, -1);
        llama_memory_seq_rm(llama_get_memory(init->context()), s, -1, -1);
        common_speculative_set_state(spec.get(), s, {});
        seqs[s].n_past = 0;
        seqs[s].prompt = tokens(rng, n_prompt);
        decode({{ s, seqs[s].prompt }});
        common_speculative_begin(spec.get(), s, seqs[s].prompt);
        seqs[s].id_last = tokens(rng, 1)[0];
    }

    // the sequences given draft in one call; returns each one's draft length
    std::map<llama_seq_id, int> draft(const std::vector<llama_seq_id> & which) {
        for (const llama_seq_id s : which) {
            seqs[s].draft.clear();
            common_speculative_get_draft_params(spec.get(), s) = {
                /* .drafting = */ true,
                /* .n_max    = */ 64,
                /* .n_past   = */ seqs[s].n_past,
                /* .id_last  = */ seqs[s].id_last,
                /* .prompt   = */ &seqs[s].prompt,
                /* .result   = */ &seqs[s].draft,
            };
        }
        common_speculative_draft(spec.get());
        std::map<llama_seq_id, int> len;
        for (const llama_seq_id s : which) {
            len[s] = (int) seqs[s].draft.size();
            // the server drops the head's draft cells before the verification writes them again
            llama_memory_seq_rm(llama_get_memory(init->context()), s, seqs[s].n_past, -1);
        }
        return len;
    }

    // the sequences given generate together and draft as the server sets them up: left holds the tokens a sequence's
    // request may still emit (none listed: no limit), and a sequence whose limit leaves it no draft does not draft
    std::map<llama_seq_id, int> draft(const std::vector<llama_seq_id> & which, const std::map<llama_seq_id, int32_t> & left) {
        const int32_t n_generating = (int32_t) which.size();
        const int32_t n_per_slot   = std::max(0, params.n_batch / std::max(1, n_generating) - 1);
        for (const llama_seq_id s : which) {
            seqs[s].draft.clear();
            const auto it = left.find(s);
            const int32_t n_max = common_speculative_draft_limit(tgt.get(), n_generating,
                    (int32_t) llama_n_ctx_seq(tgt.get()) - seqs[s].n_past - 2, it == left.end() ? -1 : it->second, n_per_slot);
            common_speculative_get_draft_params(spec.get(), s) = {
                /* .drafting = */ n_max > 0,
                /* .n_max    = */ n_max,
                /* .n_past   = */ seqs[s].n_past,
                /* .id_last  = */ seqs[s].id_last,
                /* .prompt   = */ &seqs[s].prompt,
                /* .result   = */ &seqs[s].draft,
            };
        }
        common_speculative_draft(spec.get());
        std::map<llama_seq_id, int> len;
        for (const llama_seq_id s : which) {
            len[s] = (int) seqs[s].draft.size();
            llama_memory_seq_rm(llama_get_memory(init->context()), s, seqs[s].n_past, -1);
        }
        return len;
    }

    // the verification batch of the drafted sequences, in the given row order
    std::map<llama_seq_id, int> verify(const std::vector<llama_seq_id> & order) {
        std::vector<std::pair<llama_seq_id, llama_tokens>> rows;
        for (const llama_seq_id s : order) {
            llama_tokens r = { seqs[s].id_last };
            r.insert(r.end(), seqs[s].draft.begin(), seqs[s].draft.end());
            rows.emplace_back(s, r);
        }
        return decode(rows);
    }

    void accept(llama_seq_id s, int n, std::mt19937 & rng) {
        common_speculative_accept(spec.get(), s, (uint16_t) n);
        seqs[s].id_last = tokens(rng, 1)[0];
    }
};

// which draft positions land: the first with probability p1, the next ones (given the first) with probability p2; none
// at or past position cap
struct acceptance {
    float p1  = 1.0f;
    float p2  = 1.0f;
    int   cap = 1 << 30;
    int operator()(int len, std::mt19937 & rng) const {
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        int n = 0;
        while (n < std::min(len, cap) && u(rng) < (n == 0 ? p1 : p2)) {
            ++n;
        }
        return n;
    }
};

static void log_errors(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR || getenv("LLAMA_GRAPH_RESULT_DEBUG") || getenv("GGML_GRAPH_TRACE")) fputs(text, stderr);
}

static bool fail(const char * what) {
    fprintf(stderr, "FAIL: %s\n", what);
    return false;
}

// Synthetic round-start boundaries exercise the same observer and policy as the MTP driver.
static bool test_service_timing(llama_model *) {
    common_mtp_service service;
    const auto round = [&](int seq, int chosen, double now, int accepted) {
        service.boundary(seq, chosen, 1, 2, now);
        service.drafted(seq, chosen);
        service.verify(seq, chosen + 1);
        service.accept(seq, accepted);
    };
    if (service.relative_cost(0.18f) != 0.18f) return fail("cold timing did not use the prior");
    round(0, 1, 10, 1);
    if (service.n_samples[0] != 0) return fail("accept closed an unfinished service cycle");
    round(0, 2, 110, 2);
    if (service.n_samples[0] != 1 || service.samples[0][0] != 100) return fail("the next first-step boundary omitted catch-up delay");
    round(0, 1, 290, 1);
    if (service.n_samples[0] != 1 || service.n_samples[1] != 1 || service.samples[1][0] != 180) return fail("a probe was charged to the following depth or counted twice");
    round(0, 2, 390, 2);
    round(0, 1, 570, 1);
    round(0, 2, 670, 2);
    round(0, 1, 850, 1);
    if (std::abs(service.relative_cost(0.18f) - 0.8f) > 1e-6f) return fail("the measured ratio was converted a second time");
    service.invalidate();
    if (service.relative_cost(0.18f) != 0.18f) return fail("invalid timing kept a measured cost");
    for (int kind = 0; kind < 8; ++kind) {
        round(0, 2, 100, 2);
        if (kind == 0) service.verify(0, 3); // replay
        if (kind == 1) service.verify(1, 3); // foreign slot
        if (kind == 2) service.verify(0, 2); // prompt/truncation
        if (kind == 3) service.accept(0, 2, true); // another drafter
        if (kind == 4) service.drafted(0, 1); // p_min/output cutoff
        if (kind == 5) service.invalidate(); // begin/end/restore/error
        const double next = kind == 6 ? 100 : kind == 7 ? std::numeric_limits<double>::infinity() : 200;
        service.boundary(0, 1, 1, 2, next);
        if (service.n_samples[0] || service.n_samples[1]) return fail("an invalid interval created a timing sample");
        service.invalidate();
    }
    round(0, 2, 100, 2);
    service.boundary(1, 1, 1, 2, 200);
    if (service.n_samples[1]) return fail("a cross-slot boundary closed another slot's cycle");
    service.invalidate();
    service.boundary(0, 2, 1, 2, std::numeric_limits<double>::quiet_NaN());
    service.drafted(0, 2);
    service.verify(0, 3);
    service.accept(0, 2);
    service.boundary(0, 1, 1, 2, 300);
    if (service.n_samples[1]) return fail("a nonfinite start created a sample");

    service.invalidate();
    for (int i = 0; i < 8; ++i) round(0, i % 2 ? 2 : 1, 100 + i*100, 1);
    const float stable = service.relative_cost(0.18f);
    round(0, 1, 1000000, 1);
    if (service.relative_cost(0.18f) != stable) return fail("one scheduler stall dominated the service estimate");
    for (int i = 1; i < 40; ++i) round(0, 1, 1000000 + i*100, 1);
    if (service.relative_cost(0.18f) != 0.18f) return fail("stale full-depth samples did not fall back to the prior");

    std::vector<llama_seq_id> members(36);
    std::iota(members.begin(), members.end(), 0);
    std::mt19937 rng(73);
    const auto batch_round = [&](int chosen, double now, int accepted) {
        service.boundary(members, chosen, 1, 2, now);
        for (llama_seq_id seq : members) {
            service.drafted(seq, chosen);
            service.verify(seq, chosen + 1);
        }
        auto order = members;
        std::shuffle(order.begin(), order.end(), rng);
        for (llama_seq_id seq : order) { service.accept(seq, accepted); }
    };
    for (double full_time : {105.0, 180.0}) {
        service.invalidate();
        double now = 100;
        int previous = 0;
        for (int i = 0; i < 16; ++i) {
            now += previous == 2 ? full_time : 100;
            const int chosen = i % 2 ? 2 : 1;
            batch_round(chosen, now, chosen);
            previous = chosen;
        }
        if (service.preferred_depth(2) != (full_time < 150 ? 2 : 1)) return fail("batch depth ignored delivered tokens per full service cycle");
    }
    for (int kind = 0; kind < 7; ++kind) {
        service.invalidate();
        batch_round(2, 100, 1);
        if (kind == 0) service.verify(17, 3);
        if (kind == 1) service.drafted(17, 1);
        if (kind == 2) service.accept(17, 1, true);
        if (kind == 3) service.verify(36, 3);
        if (kind == 4) service.invalidate();
        if (kind == 5) {
            service.boundary(members, 2, 1, 2, 200);
            for (llama_seq_id seq : members) { service.drafted(seq, 2); service.verify(seq, 3); }
            for (llama_seq_id seq = 0; seq < 35; ++seq) { service.accept(seq, 1); }
        }
        auto changed = members;
        if (kind == 6) changed.pop_back();
        service.boundary(changed, 1, 1, 2, 300);
        if (service.n_samples[0] || service.n_samples[1]) return fail("contaminated or incomplete batch service became a timing sample");
    }
    common_mtp_depth fixed;
    fixed.reset(2, 0);
    for (int i = 0; i < WINDOW; ++i) {
        if (fixed.n_draft(2) != 2) return fail("fixed observation mode changed its first window");
        fixed.n_drafted = 2;
        fixed.observe(2, 0.18f, 0);
    }
    if (fixed.depth != 1) return fail("no valid timing samples disabled the fixed-cost fallback");

    common_mtp_depth policy;
    double now = 10000;
    int previous = 0;
    const auto run = [&](double full_time, int count, bool reset) {
        if (reset) { policy.reset(2, 0); service.invalidate(); previous = 0; }
        for (int i = 0; i < count; ++i) {
            const int chosen = policy.n_draft(2, true);
            now += previous == 2 ? full_time : 100;
            service.boundary(0, chosen, 1, 2, now);
            service.drafted(0, chosen);
            service.verify(0, chosen + 1);
            service.accept(0, chosen);
            policy.n_drafted = chosen;
            policy.observe(2, 0.18f, chosen, service.relative_cost(0.18f));
            previous = chosen;
        }
        return policy.depth;
    };
    if (run(105, 128, true) != 2) return fail("cheap full rounds lost despite identical acceptance");
    if (run(180, 128, true) != 1) return fail("expensive full rounds were not learned from low probes");
    if (run(105, 128, false) != 2) return fail("unchanged acceptance did not recover after service cost fell");
    if (run(350, 128, true) != 1 || service.relative_cost(0.18f) <= 1) return fail("relative cost above one was rejected");
    policy.reset(4, 3);
    for (int i = 0; i < 32; ++i) {
        const int chosen = policy.n_draft(4, true);
        if (chosen < 3) return fail("timed probes violated n_min");
        policy.n_drafted = chosen;
        policy.observe(4, 0.18f, 0, 1.0f);
    }
    policy.reset(2, 2);
    if (policy.n_draft(2, true) != 2) return fail("equal low/full depths probed below n_min");
    return true;
}

// set or clear an environment variable the drafter reads when it is created
static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// Three available slots with one active request still qualify. The cold full policy probes low on its eighth round.
static bool test_timed_driver(llama_model * model) {
    double cadence_clock = 100;
    struct reset_mtp_clock {
        ~reset_mtp_clock() { common_mtp_set_clock_for_testing({}); }
    } reset_clock;
    // Probe cadence must not depend on scheduler jitter in the real model fixture.
    common_mtp_set_clock_for_testing([&] { return cadence_clock += 100; });
    set_env("LLAMA_MTP_TIMING_LEGACY", nullptr);
    server_rig rig(model, 0.18f);
    set_env("LLAMA_MTP_TIMING_LEGACY", "1");
    std::mt19937 rng(21);
    rig.request(0, rng, 7);
    for (int round = 0; round < WINDOW; ++round) {
        const int len = rig.draft({0}).at(0);
        if (len != (round == WINDOW - 1 ? 1 : N_MAX)) return fail("an isolated active slot did not make a low timing probe");
        rig.verify({0});
        rig.accept(0, len, rng);
    }
    set_env("LLAMA_MTP_TIMING_LEGACY", nullptr);
    server_rig concurrent(model, 0.18f);
    set_env("LLAMA_MTP_TIMING_LEGACY", "1");
    for (llama_seq_id s = 0; s < N_SEQ; ++s) concurrent.request(s, rng, 7 + s);
    for (llama_seq_id s = 0; s < N_SEQ; ++s) {
        for (int round = 0; round < WINDOW + s; ++round) {
            concurrent.draft({s});
            concurrent.verify({s});
            concurrent.accept(s, 0, rng);
        }
    }
    for (int round = 0; round < 3*WINDOW; ++round) {
        const auto lengths = concurrent.draft({0, 1, 2});
        const int expected = round < WINDOW || round % WINDOW == WINDOW - 1 ? N_MAX : 1;
        for (const auto & entry : lengths) {
            if (entry.second != expected) return fail("batch misses did not share one depth and probe cadence");
        }
        concurrent.verify({2, 0, 1});
        for (llama_seq_id s : {1, 2, 0}) concurrent.accept(s, 0, rng);
    }
    // Identical acceptance must keep a cheap full draft and reject an expensive one. Charge
    // the first draft evaluation itself, so starting the interval after it credits the wrong
    // depth at probe transitions. The real target/head/accept path runs with only the clock faked.
    for (const int full_cost : {12 + (int) (rng() % 8), 200 + (int) (rng() % 100)}) {
        double now = 100;
        int draft_cost = 0;
        bool measure_draft = false, in_draft = false;
        common_mtp_set_clock_for_testing([&] { return now; });
        set_env("LLAMA_MTP_TIMING_LEGACY", nullptr);
        server_rig boundary(model, 0.18f, N_MAX, 0, 0, GGML_TYPE_F16, 512, false, false, N_SEQ, false, false, [&] {
            if (measure_draft && !in_draft) {
                in_draft = true;
                now += draft_cost;
            }
        });
        set_env("LLAMA_MTP_TIMING_LEGACY", "1");
        std::vector<llama_seq_id> all = {0, 1, 2};
        for (llama_seq_id s : all) boundary.request(s, rng, 7 + s);
        for (int round = 0; round <= 5*WINDOW; ++round) {
            const bool probe = round >= WINDOW && round % WINDOW == WINDOW - 1;
            const int expected = probe || (round == 5*WINDOW && full_cost > 100) ? 1 : N_MAX;
            draft_cost = expected == N_MAX ? full_cost : 10;
            in_draft = false;
            measure_draft = true;
            const auto lengths = boundary.draft(all);
            measure_draft = false;
            if (!in_draft) return fail("the timing regression did not enter the draft evaluation");
            for (const auto & entry : lengths) {
                if (entry.second != expected) return fail("concurrent depth did not credit the first draft step to its own round");
            }
            std::shuffle(all.begin(), all.end(), rng);
            boundary.verify(all);
            for (llama_seq_id s : all) boundary.accept(s, lengths.at(s), rng);
            now += 20; // verification, acceptance and catch-up cost
        }
        common_mtp_set_clock_for_testing({});
    }
    // Request lifecycle events may invalidate timing, but only invalidate an acceptance round when
    // they replace a member whose result is still outstanding. The server starts newly-prefilled
    // slots before accepting drafts, and may release an accepted slot before accepting its peers.
    for (llama_seq_id spare = 0; spare < N_SEQ; ++spare) {
        set_env("LLAMA_MTP_TIMING_LEGACY", nullptr);
        server_rig mixed(model, 0.18f);
        set_env("LLAMA_MTP_TIMING_LEGACY", "1");
        std::vector<llama_seq_id> members;
        for (llama_seq_id s = 0; s < N_SEQ; ++s) {
            if (s != spare) { members.push_back(s); mixed.request(s, rng, 7 + s); }
        }
        for (int round = 0; round <= WINDOW; ++round) {
            const auto lengths = mixed.draft(members);
            const int expected = round == WINDOW ? 1 : N_MAX;
            for (const auto & entry : lengths) {
                if (entry.second != expected) return fail("mixed prompt verification discarded valid batch acceptance");
            }
            std::vector<std::pair<llama_seq_id, llama_tokens>> rows;
            for (llama_seq_id s : members) {
                llama_tokens verification = {mixed.seqs[s].id_last};
                verification.insert(verification.end(), mixed.seqs[s].draft.begin(), mixed.seqs[s].draft.end());
                rows.emplace_back(s, verification);
            }
            const auto prompt = mixed.tokens(rng, 1 + rng() % 4);
            rows.emplace_back(spare, prompt);
            std::shuffle(rows.begin(), rows.end(), rng);
            mixed.decode(rows);
            common_speculative_begin(mixed.spec.get(), spare, prompt);
            common_speculative_end(mixed.spec.get(), spare);
            common_speculative_set_state(mixed.spec.get(), spare, {});
            std::shuffle(members.begin(), members.end(), rng);
            mixed.accept(members.front(), 0, rng);
            if (round % 2 == 0) {
                common_speculative_end(mixed.spec.get(), members.front());
                common_speculative_begin(mixed.spec.get(), members.front(), mixed.seqs[members.front()].prompt);
            } else {
                std::vector<uint8_t> state;
                if (!common_speculative_get_state(mixed.spec.get(), members.front(), state)) return fail("accepted slot lost its state");
                common_speculative_set_state(mixed.spec.get(), members.front(), state);
            }
            mixed.accept(members.back(), 0, rng);
        }
    }
    // A truncated draft, replay and state restore retain the existing acceptance and kept-row contracts.
    rig.seqs[0].draft.clear();
    common_speculative_get_draft_params(rig.spec.get(), 0) = {true, 1, rig.seqs[0].n_past, rig.seqs[0].id_last,
        &rig.seqs[0].prompt, &rig.seqs[0].draft};
    common_speculative_draft(rig.spec.get());
    if (rig.seqs[0].draft.size() != 1) return fail("timed drafting ignored the output limit");
    llama_memory_seq_rm(llama_get_memory(rig.init->context()), 0, rig.seqs[0].n_past, -1);
    rig.verify({0});
    rig.verify({0});
    rig.accept(0, 0, rng);
    std::vector<uint8_t> state;
    if (!common_speculative_get_state(rig.spec.get(), 0, state)) return fail("timed replay lost the kept row");
    common_speculative_set_state(rig.spec.get(), 0, state);
    std::vector<uint8_t> restored;
    if (!common_speculative_get_state(rig.spec.get(), 0, restored) || restored != state) return fail("timed restore changed the kept row");
    return true;
}

// a rig made with LLAMA_MTP_DEVICE_H=1: target steps of 64 rows, head steps of 32
static std::unique_ptr<server_rig> device_rig(llama_model * model) {
    set_env("LLAMA_MTP_DEVICE_H", "1");
    std::unique_ptr<server_rig> rig;
    try {
        rig = std::make_unique<server_rig>(model, 0.0f, N_MAX, 0, 32, GGML_TYPE_F16, 64);
    } catch (...) {
        set_env("LLAMA_MTP_DEVICE_H", nullptr);
        throw;
    }
    set_env("LLAMA_MTP_DEVICE_H", nullptr);
    return rig;
}

static std::string str(const std::vector<int> & v) {
    std::string s;
    for (const int x : v) s += std::to_string(x);
    return s;
}

// draft lengths from a window boundary, replayed rounds left out: every window full depth or 7 low-depth rounds and a
// full-depth probe, the last window a prefix of either; a request's first window is full depth
static bool stable_shape(const std::vector<int> & len, bool request_start = true, int n_max = N_MAX, int n_low = 1) {
    for (size_t w = 0; w*WINDOW < len.size(); ++w) {
        bool full = true, low = w > 0 || !request_start;
        for (size_t i = w*WINDOW; i < std::min(len.size(), (w + 1)*WINDOW); ++i) {
            full = full && len[i] == n_max;
            low  = low  && len[i] == (i % WINDOW == WINDOW - 1 ? n_max : n_low);
        }
        if (!full && !low) {
            return false;
        }
    }
    return true;
}

// --spec-draft-ubatch: the head reads each target batch in steps of at most N rows, so its compute is sized for N rows
// while the target keeps its own step, and every draft is the one a head reading the whole batch at once makes: prompts
// longer than a step, a batch carrying two sequences' prompts across a step boundary, then rounds of drafts, verifications
// and partial acceptance
static bool test_draft_ubatch(llama_model * model) {
    server_rig whole(model, 0.0f);
    server_rig steps(model, 0.0f, N_MAX, 0, 32);
    if (llama_n_ubatch(steps.init->context()) != 32) return fail("the head does not step at --spec-draft-ubatch's 32 rows");
    if (llama_n_ubatch(steps.tgt.get()) != 512 || llama_n_ubatch(whole.init->context()) != 512) {
        return fail("the target's step, or the head's without the flag, is not the target's 512");
    }
    std::mt19937 rng_whole(7), rng_steps(7);
    for (llama_seq_id s = 0; s < N_SEQ; ++s) {
        whole.request(s, rng_whole, 70 + 37*s);
        steps.request(s, rng_steps, 70 + 37*s);
    }
    // two sequences' new prompt rows in one target batch, 45 + 45 rows: a 32-row step ends inside each of them
    const auto more = whole.tokens(rng_whole, 45), other = whole.tokens(rng_whole, 45);
    steps.tokens(rng_steps, 90);
    whole.decode({{0, more}, {1, other}});
    steps.decode({{0, more}, {1, other}});
    for (llama_seq_id s : {0, 1}) {
        whole.seqs[s].prompt.insert(whole.seqs[s].prompt.end(), s == 0 ? more.begin() : other.begin(), s == 0 ? more.end() : other.end());
        steps.seqs[s].prompt = whole.seqs[s].prompt;
    }
    const acceptance acc[N_SEQ] = { {1.0f, 1.0f}, {1.0f, 0.0f}, {0.5f, 0.5f} };
    for (int round = 0; round < 2*WINDOW; ++round) {
        whole.draft({0, 1, 2});
        steps.draft({0, 1, 2});
        for (llama_seq_id s = 0; s < N_SEQ; ++s) {
            if (whole.seqs[s].draft != steps.seqs[s].draft) return fail("a head stepping 32 rows drafted other tokens");
        }
        whole.verify({1, 2, 0});
        steps.verify({1, 2, 0});
        for (llama_seq_id s = 0; s < N_SEQ; ++s) {
            const int n = acc[s]((int) whole.seqs[s].draft.size(), rng_whole);
            acc[s]((int) steps.seqs[s].draft.size(), rng_steps);
            whole.accept(s, n, rng_whole);
            steps.accept(s, n, rng_steps);
        }
    }
    return true;
}

// -ctki q8_0 holds the head's indexer cache in q8_0, as it does the target's: the load names both caches' type, and the
// head drafts its full depth every round
static bool test_draft_indexer_type(llama_model * model) {
    std::vector<std::string> lines;
    llama_log_set([](ggml_log_level level, const char * text, void * data) {
        log_errors(level, text, nullptr);
        if (strstr(text, "creating indexer KV cache")) static_cast<std::vector<std::string> *>(data)->push_back(text);
    }, &lines);
    std::unique_ptr<server_rig> rig;
    try {
        rig = std::make_unique<server_rig>(model, 0.0f, N_MAX, 0, 0, GGML_TYPE_Q8_0);
    } catch (...) {
        llama_log_set(log_errors, nullptr);
        throw;
    }
    llama_log_set(log_errors, nullptr);
    if (lines.size() != 2) return fail("the load did not create the target's and the head's indexer caches");
    for (const auto & line : lines) {
        if (line.find("type = q8_0") == std::string::npos) return fail("an indexer cache is not -ctki's q8_0");
    }
    std::mt19937 rng(3);
    for (llama_seq_id s = 0; s < N_SEQ; ++s) rig->request(s, rng, 40 + 11*s);
    for (int round = 0; round < 2*WINDOW; ++round) {
        const auto len = rig->draft({0, 1, 2});
        rig->verify({0, 1, 2});
        for (llama_seq_id s = 0; s < N_SEQ; ++s) {
            if (len.at(s) != N_MAX) return fail("a head on a q8_0 indexer cache drafted fewer than n_max tokens");
            rig->accept(s, 1, rng);
        }
    }
    return true;
}

// fixed depth: every round of every sequence drafts n_max whatever lands
static bool test_baseline(llama_model * model) {
    server_rig rig(model, 0.0f);
    std::mt19937 rng(1);
    for (llama_seq_id s = 0; s < N_SEQ; ++s) rig.request(s, rng, 9 + s);
    const acceptance acc[N_SEQ] = { {0.0f, 0.0f}, {1.0f, 0.0f}, {0.5f, 0.5f} };
    for (int round = 0; round < 4*WINDOW; ++round) {
        const auto len = rig.draft({0, 1, 2});
        rig.verify({2, 0, 1});
        for (llama_seq_id s = 0; s < N_SEQ; ++s) {
            if (len.at(s) != N_MAX) return fail("fixed depth drafted fewer than n_max tokens");
            rig.accept(s, acc[s](len.at(s), rng), rng);
        }
    }
    return true;
}

// one batch, three sequences: the one whose drafts all land keeps the full depth; the one whose drafts never land and
// the one whose second token never lands drop to one token after the first window, probing once a window. A new request
// on a slot starts at full depth again, and leaves the other slots as they were. A sequence that starts to land again
// returns to the full depth within three windows
// each sequence drafts alone and the three verify in one batch: a sequence's length is its own adaptive depth (drafting
// together, sequences draft the deepest of their depths: test_dp_uniform_width)
static std::map<llama_seq_id, int> draft_alone(server_rig & rig, const std::vector<llama_seq_id> & which) {
    std::map<llama_seq_id, int> len;
    for (const llama_seq_id s : which) len[s] = rig.draft({s}).at(s);
    return len;
}

static bool test_adaptive(llama_model * model) {
    server_rig rig(model, 0.18f);
    std::mt19937 rng(2);
    for (llama_seq_id s = 0; s < N_SEQ; ++s) rig.request(s, rng, 7 + 2*s);
    acceptance acc[N_SEQ] = { {1.0f, 1.0f}, {0.0f, 0.0f}, {1.0f, 0.0f} };
    std::vector<int> len[N_SEQ];
    auto run = [&](int rounds) {
        for (int round = 0; round < rounds; ++round) {
            const auto l = draft_alone(rig, {0, 1, 2});
            rig.verify(round % 2 ? std::vector<llama_seq_id>{1, 2, 0} : std::vector<llama_seq_id>{0, 1, 2});
            for (llama_seq_id s = 0; s < N_SEQ; ++s) {
                len[s].push_back(l.at(s));
                rig.accept(s, acc[s](l.at(s), rng), rng);
            }
        }
    };
    run(3*WINDOW);
    const std::string low = "11111112";
    const std::string full(WINDOW, '0' + N_MAX);
    if (str(len[0]) != full + full + full) return fail("a sequence whose drafts all land left the full depth");
    if (str(len[1]) != full + low + low) return fail("a sequence whose drafts never land did not drop to one token");
    if (str(len[2]) != full + low + low) return fail("a sequence whose second token never lands did not drop to one token");

    // a new request on slot 1: full depth from its first round; slots 0 and 2 keep their own depth
    rig.request(1, rng, 5);
    for (auto & l : len) l.clear();
    run(WINDOW);
    if (str(len[1]) != full) return fail("a new request inherited the depth of the slot's previous request");
    if (str(len[0]) != full) return fail("another slot's new request moved a full-depth sequence");
    if (str(len[2]) != low) return fail("another slot's new request moved a one-token sequence");

    // slot 2 starts to land everything: back to the full depth within three windows, and it stays there
    acc[2] = {1.0f, 1.0f};
    for (auto & l : len) l.clear();
    run(6*WINDOW);
    const std::string tail = str(len[2]).substr(3*WINDOW);
    if (tail != full + full + full) return fail("a sequence whose drafts land again did not return to the full depth");
    for (llama_seq_id s = 0; s < N_SEQ; ++s) {
        if (!stable_shape(len[s], false)) return fail("a sequence's depth changed inside a window");
    }
    return true;
}

// a round the target verifies twice (a checkpoint replay) is not an observation: a sequence whose every round is
// replayed keeps the full depth however little lands
static bool test_replay(llama_model * model) {
    set_env("LLAMA_MTP_DEVICE_H", "1");
    server_rig rig(model, 0.18f);
    set_env("LLAMA_MTP_DEVICE_H", nullptr);
    std::mt19937 rng(3);
    rig.request(0, rng, 11);
    for (int round = 0; round < 4*WINDOW; ++round) {
        const auto len = rig.draft({0});
        if (len.at(0) != N_MAX) return fail("a replayed sequence left the full depth");
        rig.verify({0});
        rig.seqs[0].draft.resize(1);
        rig.verify({0});
        rig.accept(0, 0, rng);
    }
    // the same rounds verified once each are observations: one window, then one token
    std::vector<int> len;
    for (int round = 0; round < 2*WINDOW; ++round) {
        len.push_back(rig.draft({0}).at(0));
        rig.verify({0});
        rig.accept(0, 0, rng);
    }
    if (str(len) != std::string(WINDOW, '0' + N_MAX) + "11111112") return fail("rounds verified once did not move the depth");
    server_rig concurrent(model, 0.18f);
    for (llama_seq_id s = 0; s < N_SEQ; ++s) concurrent.request(s, rng, 7 + s);
    for (int round = 0; round < 2*WINDOW; ++round) {
        const auto lengths = concurrent.draft({0, 1, 2});
        for (const auto & entry : lengths) {
            if (entry.second != N_MAX) return fail("replayed batches trained the concurrent policy");
        }
        concurrent.verify({2, 0, 1});
        concurrent.verify({1, 2, 0});
        for (llama_seq_id s : {2, 1, 0}) concurrent.accept(s, 0, rng);
    }
    return true;
}

struct history_round {
    std::vector<llama_seq_id> drafting; // the sequences that draft this round, in batch order
    std::vector<bool>         replay;   // per sequence of the round
    std::vector<acceptance>   acc;      // per sequence of the round
};

// generated rounds: acceptance moves in phases, so that depths change; some rounds leave sequences out or replay them
static std::vector<history_round> generate(std::mt19937 & rng, int n_rounds, const std::vector<llama_seq_id> & seqs) {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::vector<acceptance> phase(N_SEQ);
    std::vector<history_round> out;
    for (int round = 0; round < n_rounds; ++round) {
        if (round % 12 == 0) {
            for (auto & a : phase) {
                const float levels[] = { 0.0f, 0.2f, 0.6f, 1.0f };
                a = { levels[rng() % 4], levels[rng() % 4] };
            }
        }
        history_round r;
        for (const llama_seq_id s : seqs) {
            if (u(rng) < 0.85f) {
                r.drafting.push_back(s);
            }
        }
        std::shuffle(r.drafting.begin(), r.drafting.end(), rng);
        for (const llama_seq_id s : r.drafting) {
            r.replay.push_back(u(rng) < 0.1f);
            r.acc.push_back(phase[s]);
        }
        out.push_back(r);
    }
    return out;
}

// plays rounds; each sequence's acceptance draws from its own stream, so that a sequence's own rounds alone decide its
// draws. Returns, per sequence, its draft lengths with replayed rounds left out; with per_round, every round's lengths
static std::vector<std::vector<int>> play(server_rig & rig, const std::vector<history_round> & rounds, std::vector<std::mt19937> & draws,
        std::vector<std::map<llama_seq_id, int>> * per_round = nullptr) {
    std::vector<std::vector<int>> len(N_SEQ);
    std::mt19937 rng(7);
    for (const auto & r : rounds) {
        if (r.drafting.empty()) {
            continue;
        }
        const auto l = rig.draft(r.drafting);
        if (per_round) per_round->push_back(l);
        rig.verify(r.drafting);
        std::vector<llama_seq_id> replayed;
        for (size_t i = 0; i < r.drafting.size(); ++i) {
            if (r.replay[i]) {
                replayed.push_back(r.drafting[i]);
                rig.seqs[r.drafting[i]].draft.resize(draws[r.drafting[i]]() % (l.at(r.drafting[i]) + 1));
            }
        }
        if (!replayed.empty()) {
            rig.verify(replayed);
        }
        for (size_t i = 0; i < r.drafting.size(); ++i) {
            const llama_seq_id s = r.drafting[i];
            const int n_rows = r.replay[i] ? (int) rig.seqs[s].draft.size() : l.at(s);
            rig.accept(s, r.acc[i](n_rows, draws[s]), rng);
            if (!r.replay[i]) {
                len[s].push_back(l.at(s));
            }
        }
    }
    return len;
}

// over generated histories: no round drafts fewer than n_min tokens, and sequences drafting in one round draft one
// length (test_dp_uniform_width). A sequence drafting alone keeps its own depth: over its own rounds alone, shapes stay
// stable, and a slot's earlier request never reaches the next (the same rounds after one give the same lengths)
static bool histories(llama_model * model, int n_max, int n_min, uint32_t n_seeds) {
    const int n_low = std::min(std::max(1, n_min), n_max);
    int n_low_rounds = 0;
    for (uint32_t seed = 0; seed < n_seeds; ++seed) {
        std::mt19937 rng(100 + seed);
        const auto rounds = generate(rng, 5*WINDOW, {0, 1, 2});

        // all three sequences together
        server_rig together(model, 0.18f, n_max, n_min);
        std::vector<std::mt19937> draws = { std::mt19937(seed*3 + 0), std::mt19937(seed*3 + 1), std::mt19937(seed*3 + 2) };
        for (llama_seq_id s = 0; s < N_SEQ; ++s) together.request(s, rng, 6 + s);
        std::vector<std::map<llama_seq_id, int>> per_round;
        const auto len = play(together, rounds, draws, &per_round);
        for (const auto & l : per_round) {
            if (std::any_of(l.begin(), l.end(), [&](const auto & e) { return e.second != l.begin()->second; })) {
                std::string lens;
                for (const auto & e : l) lens += " " + std::to_string(e.first) + ":" + std::to_string(e.second);
                fprintf(stderr, "n_max %d n_min %d seed %u round lengths%s\n", n_max, n_min, seed, lens.c_str());
                return fail("sequences drafting in one round drafted different lengths");
            }
        }

        for (llama_seq_id s = 0; s < N_SEQ; ++s) {
            if (std::any_of(len[s].begin(), len[s].end(), [&](int l) { return l < std::max(1, n_min); })) {
                fprintf(stderr, "n_max %d n_min %d seed %u seq %d: %s\n", n_max, n_min, seed, s, str(len[s]).c_str());
                return fail("a generated history drafted fewer than n_min tokens");
            }
            // the same sequence's rounds alone: on a fresh slot, and after an earlier request of its own on the slot
            std::vector<history_round> own;
            for (const auto & r : rounds) {
                history_round o;
                for (size_t i = 0; i < r.drafting.size(); ++i) {
                    if (r.drafting[i] == s) {
                        o.drafting = { s };
                        o.replay   = { r.replay[i] };
                        o.acc      = { r.acc[i] };
                    }
                }
                own.push_back(o);
            }
            server_rig fresh(model, 0.18f, n_max, n_min);
            fresh.request(s, rng, 8);
            std::vector<std::mt19937> draws_fresh = { std::mt19937(seed*3 + 0), std::mt19937(seed*3 + 1), std::mt19937(seed*3 + 2) };
            const auto len_fresh = play(fresh, own, draws_fresh);
            if (n_low < n_max) {
                n_low_rounds += (int) std::count(len_fresh[s].begin(), len_fresh[s].end(), n_low);
            }
            if (std::any_of(len_fresh[s].begin(), len_fresh[s].end(), [&](int l) { return l < std::max(1, n_min); })) {
                fprintf(stderr, "n_max %d n_min %d seed %u seq %d alone: %s\n", n_max, n_min, seed, s, str(len_fresh[s]).c_str());
                return fail("a generated history drafted fewer than n_min tokens");
            }
            if (!stable_shape(len_fresh[s], true, n_max, n_low)) {
                fprintf(stderr, "n_max %d n_min %d seed %u seq %d alone: %s\n", n_max, n_min, seed, s, str(len_fresh[s]).c_str());
                return fail("a generated history changed a depth inside a window");
            }
            server_rig alone(model, 0.18f, n_max, n_min);
            std::vector<std::mt19937> earlier = { std::mt19937(99), std::mt19937(98), std::mt19937(97) };
            alone.request(s, rng, 5);
            std::vector<history_round> before = generate(rng, 3*WINDOW, {s});
            for (auto & r : before) {
                for (auto & a : r.acc) a = { 0.0f, 0.0f };
            }
            play(alone, before, earlier);
            alone.request(s, rng, 8);
            std::vector<std::mt19937> draws_alone = { std::mt19937(seed*3 + 0), std::mt19937(seed*3 + 1), std::mt19937(seed*3 + 2) };
            const auto len_alone = play(alone, own, draws_alone);
            if (len_alone[s] != len_fresh[s]) {
                fprintf(stderr, "n_max %d n_min %d seed %u seq %d: fresh %s, after an earlier request %s\n", n_max, n_min, seed, s, str(len_fresh[s]).c_str(), str(len_alone[s]).c_str());
                return fail("a sequence's depths depend on the slot's earlier request");
            }
        }
    }
    // the histories hold phases where nothing lands: where a low depth exists, some rounds must have drafted it
    if (n_low < n_max && n_low_rounds == 0) return fail("no generated history ever drafted the low depth");
    return true;
}

static bool test_histories(llama_model * model) {
    return histories(model, N_MAX, 0, 6);
}

// --spec-draft-n-min: three sequences in one batch, whose drafts all land, never land, or land up to n_min tokens and
// none past. The full-depth one keeps n_max. The other two drop to n_min after the first window, with one full-depth
// probe a window: the tokens past n_min never land, so they do not pay for their cost. No round drafts fewer than n_min
// tokens or skips verification. At n_min = n_max every round drafts n_max. Then the same over generated histories, for
// n_max up to 4
static bool test_n_min(llama_model * model) {
    struct config { int n_max, n_min; };
    for (const config c : { config{2, 2}, config{3, 2}, config{4, 2}, config{4, 3}, config{4, 4}, config{3, 5} }) {
        server_rig rig(model, 0.18f, c.n_max, c.n_min);
        std::mt19937 rng(20 + 8*c.n_max + c.n_min);
        for (llama_seq_id s = 0; s < N_SEQ; ++s) rig.request(s, rng, 7 + 2*s);
        const acceptance acc[N_SEQ] = { {1.0f, 1.0f}, {0.0f, 0.0f}, {1.0f, 1.0f, c.n_min} };
        std::vector<int> len[N_SEQ];
        for (int round = 0; round < 3*WINDOW; ++round) {
            const auto l = draft_alone(rig, {0, 1, 2});
            rig.verify(round % 2 ? std::vector<llama_seq_id>{2, 0, 1} : std::vector<llama_seq_id>{0, 1, 2});
            for (llama_seq_id s = 0; s < N_SEQ; ++s) {
                len[s].push_back(l.at(s));
                rig.accept(s, acc[s](l.at(s), rng), rng);
            }
        }
        // n_min past n_max: no draft is ever long enough, with the flag or without it
        const bool none = c.n_min > c.n_max;
        const std::string full = none ? std::string(WINDOW, '0') : std::string(WINDOW, '0' + c.n_max);
        const std::string low  = c.n_min >= c.n_max ? full : std::string(WINDOW - 1, '0' + c.n_min) + std::string(1, '0' + c.n_max);
        bool ok = str(len[0]) == full + full + full;
        ok = ok && str(len[1]) == full + low + low;
        ok = ok && str(len[2]) == full + low + low;
        if (!ok) {
            fprintf(stderr, "n_max %d n_min %d: %s %s %s\n", c.n_max, c.n_min, str(len[0]).c_str(), str(len[1]).c_str(), str(len[2]).c_str());
            return fail("with n_min, a sequence did not keep drafting at least n_min tokens at the depth its acceptance calls for");
        }
    }
    for (const config c : { config{2, 2}, config{3, 2}, config{4, 2}, config{4, 3} }) {
        if (!histories(model, c.n_max, c.n_min, 2)) return false;
    }
    for (const config c : { config{3, 2}, config{4, 2}, config{4, 3} }) {
        server_rig rig(model, 0.18f, c.n_max, c.n_min);
        std::mt19937 rng(50 + 8*c.n_max + c.n_min);
        rig.request(0, rng, 11);
        std::vector<int> len;
        for (int round = 0; round < 8*WINDOW; ++round) {
            const int n = rig.draft({0}).at(0);
            len.push_back(n);
            rig.verify({0});
            rig.accept(0, round < 2*WINDOW ? std::min(n, c.n_min) : n, rng);
        }
        const std::string full(WINDOW, '0' + c.n_max);
        const std::string low = std::string(WINDOW - 1, '0' + c.n_min) + std::string(1, '0' + c.n_max);
        if (str(len).substr(0, 2*WINDOW) != full + low) {
            return fail("a sequence capped at n_min did not reach low depth before acceptance improved");
        }
        if (!stable_shape(len, true, c.n_max, c.n_min)) {
            return fail("a sequence recovering from n_min changed depth inside a window");
        }
        if (str(len).substr(5*WINDOW) != full + full + full) {
            fprintf(stderr, "n_max %d n_min %d recovery: %s\n", c.n_max, c.n_min, str(len).c_str());
            return fail("a sequence whose drafts all land did not recover from n_min to full depth within three windows");
        }
    }
    return true;
}

// the kept row: after a batch, a sequence's state is its last row's position and the target's hidden row there; after
// accept(n) it is the verification's row n. Generated layouts: sequences in any order, prompt-length runs of rows
// longer than any draft, and verification-length runs; with the adaptive depth on and off
static bool test_kept_row(llama_model * model) {
    for (const float adaptive : {0.0f, 0.18f}) {
        set_env("LLAMA_MTP_DEVICE_H", adaptive > 0.0f ? "1" : nullptr);
        server_rig rig(model, adaptive);
        set_env("LLAMA_MTP_DEVICE_H", nullptr);
        std::mt19937 rng(adaptive > 0.0f ? 11 : 12);
        const int n_embd = llama_model_n_embd_out(llama_get_model(rig.tgt.get()));
        auto check = [&](llama_seq_id s, llama_pos pos, const float * h) {
            std::vector<uint8_t> state;
            if (!common_speculative_get_state(rig.spec.get(), s, state)) return false;
            if (state.size() != sizeof(llama_pos) + (size_t) n_embd*sizeof(float)) return false;
            llama_pos kept = -1;
            std::memcpy(&kept, state.data(), sizeof(llama_pos));
            return kept == pos && std::memcmp(state.data() + sizeof(llama_pos), h, (size_t) n_embd*sizeof(float)) == 0;
        };
        for (llama_seq_id s = 0; s < N_SEQ; ++s) rig.request(s, rng, 3 + s);
        // the head drafts once for every sequence, so that accept reaches it
        rig.draft({0, 1, 2});
        rig.verify({0, 1, 2});
        for (int step = 0; step < 40; ++step) {
            std::vector<llama_seq_id> order = {0, 1, 2};
            std::shuffle(order.begin(), order.end(), rng);
            order.resize(1 + rng() % N_SEQ);
            std::vector<std::pair<llama_seq_id, llama_tokens>> rows;
            for (const llama_seq_id s : order) {
                const int n = rng() % 3 == 0 ? 5 + rng() % 40 : 1 + rng() % (N_MAX + 1);
                rows.emplace_back(s, rig.tokens(rng, n));
            }
            std::map<llama_seq_id, llama_pos> pos0;
            for (const llama_seq_id s : order) pos0[s] = rig.seqs[s].n_past;
            const auto first = rig.decode(rows);
            std::map<llama_seq_id, std::vector<float>> h;
            for (const auto & r : rows) {
                const int n = (int) r.second.size();
                for (int i = 0; i < n; ++i) {
                    const float * row = llama_get_embeddings_nextn_ith(rig.tgt.get(), first.at(r.first) + i);
                    h[r.first].insert(h[r.first].end(), row, row + n_embd);
                }
                if (!check(r.first, pos0[r.first] + n - 1, h[r.first].data() + (size_t) (n - 1)*n_embd)) {
                    return fail("the kept row after a batch is not the sequence's last target row");
                }
            }
            for (const auto & r : rows) {
                if (rng() % 5 == 0) {
                    std::vector<uint8_t> state;
                    common_speculative_get_state(rig.spec.get(), r.first, state);
                    common_speculative_set_state(rig.spec.get(), r.first, {});
                    common_speculative_accept(rig.spec.get(), r.first, 0);
                    std::vector<uint8_t> cleared;
                    if (common_speculative_get_state(rig.spec.get(), r.first, cleared)) return fail("accept resurrected a cleared verification");
                    common_speculative_set_state(rig.spec.get(), r.first, state);
                    common_speculative_accept(rig.spec.get(), r.first, 0);
                    std::vector<uint8_t> restored;
                    if (!common_speculative_get_state(rig.spec.get(), r.first, restored) || restored != state) return fail("accept replaced a restored row with stale verification");
                    continue;
                }
                if (rng() % 2) continue;
                const int n_rows = (int) r.second.size();
                const int n = rng() % (std::min(n_rows - 1, N_MAX + 1) + 1);
                common_speculative_accept(rig.spec.get(), r.first, (uint16_t) n);
                if (!check(r.first, pos0[r.first] + n, h[r.first].data() + (size_t) n*n_embd)) {
                    return fail("the kept row after accept is not the verification's accepted row");
                }
            }
        }
    }
    return true;
}

static double nmse(const float * a, const float * b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        num += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
        den += (double) a[i] * a[i];
    }
    return den > 0.0 ? num / den : num;
}

// a sequence's hidden rows do not depend on its batch neighbours: a batch carrying a longer prompt of one sequence before
// a shorter one of another (the hybrid memory's equal split interleaves them) gives every batch row the target row of
// its own sequence and position, as each prompt read alone does, and each sequence keeps its own last row. Generated:
// the two lengths and which sequence comes first
static bool test_rows_in_batch_order(llama_model * model) {
    const int n_embd = llama_model_n_embd_out(model);
    std::mt19937 gen(41);
    for (int trial = 0; trial < 6; ++trial) {
        const int n_long = 60 + (int) (gen() % 80), n_short = 5 + (int) (gen() % 50);
        const llama_seq_id s_first = trial % 2, s_second = 1 - s_first;
        server_rig alone(model, 0.0f), both(model, 0.0f);
        std::mt19937 rng_a(100 + trial), rng_b(100 + trial);
        for (llama_seq_id s = 0; s < 2; ++s) {
            alone.request(s, rng_a, 4 + s);
            both.request(s, rng_b, 4 + s);
        }
        const llama_tokens first = alone.tokens(rng_a, n_long), second = alone.tokens(rng_a, n_short);
        std::vector<float> h_alone[2];
        for (const auto & r : { std::make_pair(s_first, first), std::make_pair(s_second, second) }) {
            alone.decode({ r });
            for (int i = 0; i < (int) r.second.size(); ++i) {
                const float * row = llama_get_embeddings_nextn_ith(alone.tgt.get(), i);
                h_alone[r.first].insert(h_alone[r.first].end(), row, row + n_embd);
            }
        }
        const auto at = both.decode({{ s_first, first }, { s_second, second }});
        for (const llama_seq_id s : { s_first, s_second }) {
            const int n = s == s_first ? n_long : n_short;
            std::vector<float> h;
            for (int i = 0; i < n; ++i) {
                const float * row = llama_get_embeddings_nextn_ith(both.tgt.get(), at.at(s) + i);
                h.insert(h.end(), row, row + n_embd);
            }
            if (nmse(h_alone[s].data(), h.data(), h.size()) > 1e-6) {
                fprintf(stderr, "trial %d: %d rows then %d rows, seq %d: nmse %.3g\n", trial, n_long, n_short, s,
                        nmse(h_alone[s].data(), h.data(), h.size()));
                return fail("a batch row holds another row's hidden state when a longer prompt comes first");
            }
            std::vector<uint8_t> st_alone, st_both;
            if (!common_speculative_get_state(alone.spec.get(), s, st_alone) ||
                !common_speculative_get_state(both.spec.get(), s, st_both) || st_alone.size() != st_both.size() ||
                std::memcmp(st_alone.data(), st_both.data(), sizeof(llama_pos)) != 0 ||
                nmse((const float *) (st_alone.data() + sizeof(llama_pos)), (const float *) (st_both.data() + sizeof(llama_pos)),
                     (size_t) n_embd) > 1e-6) {
                return fail("a sequence's kept row is not its own last row when a longer prompt comes first");
            }
        }
    }
    return true;
}

// a request with an image: the target reads text, the image's rows (embeddings and no tokens, cut at n_batch as mtmd cuts
// a chunk, each piece shown to the drafter by the server's post-decode callback), then the text after it. The head takes
// every row, so its cells end where the target's end, the kept row is the last target row read, and the head drafts at
// full depth after the image. Generated: text and image lengths, images longer than n_batch, every slot in turn
static bool test_media(llama_model * model) {
    server_rig rig(model, 0.0f);
    std::mt19937 rng(31);
    const int n_embd     = llama_model_n_embd_out(model);
    const int n_embd_inp = llama_model_n_embd_inp(model);
    const int n_batch    = (int) rig.params.n_batch;
    auto * mem_tgt = llama_get_memory(rig.tgt.get());
    auto * mem_dft = llama_get_memory(rig.init->context());
    std::normal_distribution<float> embd_dis(0.0f, 1.0e-2f);
    auto kept = [&](llama_seq_id s, llama_pos pos, const std::vector<float> & h) {
        std::vector<uint8_t> state;
        if (!common_speculative_get_state(rig.spec.get(), s, state)) return false;
        if (state.size() != sizeof(llama_pos) + (size_t) n_embd*sizeof(float)) return false;
        llama_pos p = -1;
        std::memcpy(&p, state.data(), sizeof(llama_pos));
        return p == pos && std::memcmp(state.data() + sizeof(llama_pos), h.data(), (size_t) n_embd*sizeof(float)) == 0;
    };
    auto same_end = [&](llama_seq_id s) {
        return llama_memory_seq_pos_max(mem_dft, s) == llama_memory_seq_pos_max(mem_tgt, s) &&
               llama_memory_seq_pos_max(mem_tgt, s) == rig.seqs[s].n_past - 1;
    };
    for (int trial = 0; trial < 9; ++trial) {
        const llama_seq_id s = trial % N_SEQ;
        common_speculative_end(rig.spec.get(), s);
        llama_memory_seq_rm(mem_tgt, s, -1, -1);
        llama_memory_seq_rm(mem_dft, s, -1, -1);
        common_speculative_set_state(rig.spec.get(), s, {});
        rig.seqs[s].n_past = 0;
        const llama_tokens before = rig.tokens(rng, 1 + rng() % 8);
        rig.decode({{ s, before }});
        const int n_img = trial < N_SEQ ? n_batch + 1 + (int) (rng() % n_batch) : 1 + (int) (rng() % (2*n_batch));
        for (int i0 = 0; i0 < n_img; i0 += n_batch) {
            const int n = std::min(n_batch, n_img - i0);
            llama_batch batch = llama_batch_init(n, n_embd_inp, 1);
            for (int64_t i = 0; i < (int64_t) n*n_embd_inp; ++i) batch.embd[i] = embd_dis(rng);
            for (int i = 0; i < n; ++i) {
                batch.pos[i]       = rig.seqs[s].n_past++;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = s;
                batch.logits[i]    = false;
            }
            batch.n_tokens = n;
            bool ok = llama_decode(rig.tgt.get(), batch) == 0;
            std::vector<float> h_last;
            if (ok) {
                const float * row = llama_get_embeddings_nextn_ith(rig.tgt.get(), n - 1);
                h_last.assign(row, row + n_embd);
                ok = common_speculative_process(rig.spec.get(), drafter_view(rig.tgt.get(), batch));
            }
            llama_batch_free(batch);
            if (!ok) return fail("the drafter refused an image's rows");
            if (!kept(s, rig.seqs[s].n_past - 1, h_last)) return fail("the kept row after an image piece is not its last target row");
            if (!same_end(s)) return fail("the head's cells do not end where the target's do after an image piece");
        }
        const llama_tokens after = rig.tokens(rng, 1 + rng() % 8);
        try {
            rig.decode({{ s, after }});
        } catch (const std::exception &) {
            return fail("the text after an image did not reach the head");
        }
        if (!same_end(s)) return fail("the head's cells do not end where the target's do after the text that follows an image");
        llama_tokens prompt = before;
        prompt.insert(prompt.end(), n_img, LLAMA_TOKEN_NULL);
        prompt.insert(prompt.end(), after.begin(), after.end());
        rig.seqs[s].prompt = prompt;
        common_speculative_begin(rig.spec.get(), s, rig.seqs[s].prompt);
        rig.seqs[s].id_last = rig.tokens(rng, 1)[0];
        for (int round = 0; round < 3; ++round) {
            const auto len = rig.draft({ s });
            if (len.at(s) != N_MAX) return fail("the head drafted fewer than n_max tokens after an image");
            try {
                rig.verify({ s });
            } catch (const std::exception &) {
                return fail("a verification after an image did not reach the head");
            }
            rig.accept(s, (int) (rng() % (N_MAX + 1)), rng);
        }
    }
    return true;
}

// LLAMA_MTP_DEVICE_H=1: the head reads a long target batch's hidden rows where the target left them. On the served
// GLM-5.3 Flash each 2,048-row prefill step copied the target's 32 MiB of hidden rows from card 0 to the host, shifted
// them there and copied them to each card again for the head (the host-gap trace of Nov 1, 2026). With the switch, a
// target batch of 64 rows or more leaves every row in the store and the head gathers its rows there. Against a rig
// without it: after every batch the store holds that batch's rows exactly when it has 64 or more, the target's logits
// and every sequence's kept row are the same bytes, and every draft is the same, through prompts longer than the
// target's step, a batch carrying a longer prompt before a shorter one, an image piece, and rounds of drafts,
// verifications and partial acceptance
static bool test_device_h(llama_model * model) {
    server_rig host(model, 0.0f, N_MAX, 0, 32, GGML_TYPE_F16, 64);
    auto dev_rig = device_rig(model);
    server_rig & dev = *dev_rig;
    std::mt19937 rng_h(5), rng_d(5);

    const auto same = [&](const char * what, int n_rows) {
        const int want = n_rows;
        const int got  = llama_get_nextn_store_rows(dev.tgt.get());
        if (got != want || llama_get_nextn_store_rows(host.tgt.get()) != 0) {
            fprintf(stderr, "%s: %d rows, the store holds %d (want %d), the host rig's %d (want 0)\n", what, n_rows, got,
                    want, llama_get_nextn_store_rows(host.tgt.get()));
            return fail("the store does not hold exactly the rows of a target batch of 64 rows or more");
        }
        if (host.logits != dev.logits) {
            fprintf(stderr, "%s: %d rows\n", what, n_rows);
            return fail("the target's logits moved with the hidden rows on the device");
        }
        for (llama_seq_id s = 0; s < N_SEQ; ++s) {
            // a sequence with no row yet keeps none in either rig
            std::vector<uint8_t> st_h, st_d;
            const bool kept_h = common_speculative_get_state(host.spec.get(), s, st_h);
            const bool kept_d = common_speculative_get_state(dev.spec.get(), s, st_d);
            if (kept_h != kept_d || st_h != st_d) {
                fprintf(stderr, "%s: %d rows, seq %d, kept %d and %d\n", what, n_rows, s, kept_h, kept_d);
                return fail("a sequence kept another row with the hidden rows on the device");
            }
            // the head read the same rows, so each sequence's cells in it are the same bytes
            const auto cells = [s](server_rig & rig) {
                llama_context * head = rig.init->context();
                std::vector<uint8_t> out(llama_state_seq_get_size(head, s));
                out.resize(llama_state_seq_get_data(head, out.data(), out.size(), s));
                return out;
            };
            const auto c_h = cells(host), c_d = cells(dev);
            if (c_h != c_d) {
                size_t i = 0;
                while (i < std::min(c_h.size(), c_d.size()) && c_h[i] == c_d[i]) ++i;
                fprintf(stderr, "%s: %d rows, seq %d, the head's cells %zu and %zu bytes, first difference at byte %zu\n",
                        what, n_rows, s, c_h.size(), c_d.size(), i);
                return fail("the head's cells differ with the hidden rows on the device");
            }
        }
        return true;
    };

    const int n_prompt[N_SEQ] = { 150, 70, 200 };
    for (llama_seq_id s = 0; s < N_SEQ; ++s) {
        host.request(s, rng_h, n_prompt[s]);
        dev.request(s, rng_d, n_prompt[s]);
        if (!same("a prompt", n_prompt[s])) return false;
    }
    // two sequences' prompt rows in one batch, the longer first: the equal split interleaves them
    const auto more = host.tokens(rng_h, 90), other = host.tokens(rng_h, 40);
    dev.tokens(rng_d, 130);
    for (server_rig * rig : { &host, &dev }) {
        rig->decode({{ 0, more }, { 1, other }});
        rig->seqs[0].prompt.insert(rig->seqs[0].prompt.end(), more.begin(), more.end());
        rig->seqs[1].prompt.insert(rig->seqs[1].prompt.end(), other.begin(), other.end());
    }
    if (!same("two prompts, the longer first", 130)) return false;
    // an image piece, then the text after it; its rows come from a generator of their own, so both rigs' streams stay
    // in step
    std::vector<float> embd((size_t) 100*llama_model_n_embd_inp(model));
    std::mt19937 rng_img(11);
    std::normal_distribution<float> embd_dis(0.0f, 1.0e-2f);
    for (auto & v : embd) v = embd_dis(rng_img);
    host.image(2, embd, 100);
    dev.image(2, embd, 100);
    if (!same("an image piece", 100)) return false;
    const auto after = host.tokens(rng_h, 6);
    dev.tokens(rng_d, 6);
    host.decode({{ 2, after }});
    dev.decode({{ 2, after }});
    if (!same("the text after an image", 6)) return false;
    for (server_rig * rig : { &host, &dev }) {
        rig->seqs[2].prompt.insert(rig->seqs[2].prompt.end(), after.begin(), after.end());
        for (llama_seq_id s = 0; s < N_SEQ; ++s) {
            common_speculative_begin(rig->spec.get(), s, rig->seqs[s].prompt);
        }
    }

    const acceptance acc[N_SEQ] = { {1.0f, 1.0f}, {1.0f, 0.0f}, {0.5f, 0.5f} };
    for (int round = 0; round < 3*WINDOW; ++round) {
        if (round >= 2*WINDOW) {
            const llama_seq_id replaced = rng_h() % N_SEQ;
            rng_d();
            host.request(replaced, rng_h, 3 + round);
            dev.request(replaced, rng_d, 3 + round);
            if (!same("a replacement", 3 + round)) return false;
        }
        host.draft({0, 1, 2});
        dev.draft({0, 1, 2});
        for (llama_seq_id s = 0; s < N_SEQ; ++s) {
            if (host.seqs[s].draft != dev.seqs[s].draft) {
                fprintf(stderr, "round %d, seq %d: drafts", round, s);
                for (const auto t : host.seqs[s].draft) fprintf(stderr, " %d", t);
                fprintf(stderr, " /");
                for (const auto t : dev.seqs[s].draft) fprintf(stderr, " %d", t);
                fprintf(stderr, "\n");
                return fail("the head drafted other tokens with the hidden rows on the device");
            }
        }
        host.verify({2, 0, 1});
        const int64_t before = llama_get_nextn_rows_to_host(dev.tgt.get());
        dev.verify({2, 0, 1});
        if (llama_get_nextn_rows_to_host(dev.tgt.get()) != before) return fail("ordinary verification materialized hidden rows");
        int n_rows = 0;
        for (llama_seq_id s = 0; s < N_SEQ; ++s) n_rows += 1 + (int) host.seqs[s].draft.size();
        if (!same("a verification", n_rows)) return false;
        for (llama_seq_id s = 0; s < N_SEQ; ++s) {
            const int n = acc[s]((int) host.seqs[s].draft.size(), rng_h);
            acc[s]((int) dev.seqs[s].draft.size(), rng_d);
            host.accept(s, n, rng_h);
            dev.accept(s, n, rng_d);
        }
    }
    return true;
}

// with LLAMA_MTP_DEVICE_H=1 only the rows the drafter keeps reach the host: after three sequences' prompts in one
// 200-row batch, at most n_max + 3 rows a sequence (its first n_max + 2 and its last), where the host path copies all
// 200; a 3-row verification, which keeps the host path, reads its 3 rows in both
static bool test_device_h_rows(llama_model * model) {
    server_rig host(model, 0.0f, N_MAX, 0, 32, GGML_TYPE_F16, 64);
    auto dev_rig = device_rig(model);
    server_rig & dev = *dev_rig;
    std::mt19937 rng(6);
    const std::vector<std::pair<llama_seq_id, llama_tokens>> prompts = {
        { 0, host.tokens(rng, 80) }, { 1, host.tokens(rng, 70) }, { 2, host.tokens(rng, 50) } };
    const auto read = [&](server_rig & rig, const std::function<void()> & step) {
        const int64_t before = llama_get_nextn_rows_to_host(rig.tgt.get());
        step();
        return llama_get_nextn_rows_to_host(rig.tgt.get()) - before;
    };
    const int64_t n_host = read(host, [&] { host.decode(prompts); });
    const int64_t n_dev  = read(dev,  [&] { dev.decode(prompts); });
    if (n_host != 200 || n_dev != 0) {
        fprintf(stderr, "a 200-row batch: the host rig read %lld rows (want 200), the device rig %lld (want 0)\n",
                (long long) n_host, (long long) n_dev);
        return fail("the device rig's target read more than the kept rows back to the host");
    }
    const std::vector<std::pair<llama_seq_id, llama_tokens>> mixed = {
        { 0, host.tokens(rng, 60) }, { 1, host.tokens(rng, 2) }, { 2, host.tokens(rng, 4) } };
    const int64_t mixed_host = read(host, [&] { host.decode(mixed); });
    const int64_t mixed_dev = read(dev, [&] { dev.decode(mixed); });
    if (mixed_host != 66 || mixed_dev != 0) return fail("retaining hidden rows copied them to the host");
    for (llama_seq_id seq = 0; seq < N_SEQ; ++seq) {
        std::vector<uint8_t> a, b;
        if (!common_speculative_get_state(host.spec.get(), seq, a) ||
            !common_speculative_get_state(dev.spec.get(), seq, b) || a != b) return fail("deduplicated hidden rows changed the kept state");
    }
    if (host.logits != dev.logits) return fail("deduplicated hidden rows changed target logits");
    for (server_rig * rig : { &host, &dev }) {
        for (const auto & p : prompts) {
            rig->seqs[p.first].prompt = p.second;
            common_speculative_begin(rig->spec.get(), p.first, p.second);
            rig->seqs[p.first].id_last = 1;
        }
        rig->draft({0});
    }
    const int64_t v_host = read(host, [&] { host.verify({0}); });
    const int64_t v_dev  = read(dev,  [&] { dev.verify({0}); });
    if (v_host != 1 + N_MAX || v_dev != 0) {
        fprintf(stderr, "a %d-row verification: the host rig read %lld rows, the device rig %lld\n", 1 + N_MAX,
                (long long) v_host, (long long) v_dev);
        return fail("ordinary verification did not retain its rows on the backend");
    }
    return true;
}

// a row as its context gives it: whole, or the candidates it was cut to (each id, then its logit)
static void append_row(llama_context * ctx, int32_t i, int32_t n_vocab, std::vector<float> & out) {
    const auto row = llama_get_sampling_row_ith(ctx, i);
    if (row.logits) {
        out.insert(out.end(), row.logits, row.logits + n_vocab);
        return;
    }
    for (uint32_t k = 0; k < row.n_candidates && row.sampled_logits; ++k) {
        out.push_back((float) row.candidates[k]);
        out.push_back(row.sampled_logits[k]);
    }
}

static bool test_graph_shapes(llama_model * model) {
    for (int n_seq : {32, 33, 40}) {
        server_rig rig(model, 0, N_MAX, 0, 128, GGML_TYPE_F16, 128, true, false, n_seq);
        set_env("LLAMA_GRAPH_REUSE_DISABLE", "1");
        server_rig ref(model, 0, N_MAX, 0, 128, GGML_TYPE_F16, 128, true, false, n_seq);
        set_env("LLAMA_GRAPH_REUSE_DISABLE", nullptr);
        const int n_embd = llama_model_n_embd_out(model);

        for (int round = 0; round < 8; ++round) {
            const int width = round % 2 ? N_MAX + 1 : 1;
            const int active = round < 6 ? n_seq : n_seq - (round - 5);
            llama_batch batch = llama_batch_init(active*width, 0, 1);
            std::vector<float> hidden((size_t) active*width*n_embd);
            for (size_t i = 0; i < hidden.size(); ++i) { hidden[i] = 0.01f*((i + round) % 17); }
            for (int s = 0; s < active; ++s) {
                for (int p = 0; p < width; ++p) {
                    common_batch_add(batch, (s + p + round) % rig.n_vocab, p, {s}, p == width - 1);
                }
            }
            batch.embd = hidden.data();
            const auto finish = [&](bool result) {
                batch.embd = nullptr;
                llama_batch_free(batch);
                return result;
            };
            std::vector<float> expected;
            for (auto * current : {&ref, &rig}) {
                auto * ctx = current->init->context();
                llama_memory_clear(llama_get_memory(ctx), true);
                const auto before = llama_perf_context(ctx).n_reused;
                if (llama_decode(ctx, batch) != 0) { return finish(fail("concurrent MTP shape decode failed")); }
                std::vector<float> actual;
                for (int s = 0; s < active; ++s) {
                    append_row(ctx, (s + 1)*width - 1, rig.n_vocab, actual);
                }
                if (actual.empty()) { return finish(fail("concurrent MTP shape decode gave no rows")); }
                if (current == &ref) {
                    expected = std::move(actual);
                } else {
                    if (actual != expected) { return finish(fail("retained MTP graph changed logits")); }
                    if (round >= 2 && round < 6 && llama_perf_context(ctx).n_reused != before + 1) {
                        fprintf(stderr, "MTP graph reuse: %d sequences, %d rows, round %d\n", n_seq, active*width, round);
                        return finish(fail("ordinary concurrent MTP shape rebuilt after warmup"));
                    }
                }
            }
            finish(true);
        }
    }
    return true;
}

// Goal: a target that verifies MTP drafts keeps its verification graphs past 32 rows, as the MTP head keeps its own, so
// a row count it has computed before is reused, with the logits it gives without reuse. A target kept only graphs of up
// to 32 rows: at 36 sessions over four data-parallel ranks, a verify of 108 rows was rebuilt whenever its row count
// changed, about 720 ms against a 121 ms pass, and a session joining or leaving changes it.
static bool test_target_graph_shapes(llama_model * model) {
    for (int n_seq : {33, 40}) {
        server_rig rig(model, 0, N_MAX, 0, 128, GGML_TYPE_F16, 128, true, false, n_seq);
        set_env("LLAMA_GRAPH_REUSE_DISABLE", "1");
        server_rig ref(model, 0, N_MAX, 0, 128, GGML_TYPE_F16, 128, true, false, n_seq);
        set_env("LLAMA_GRAPH_REUSE_DISABLE", nullptr);

        // a decode round of every sequence and a verify of N_MAX drafts each, alternating, then a session leaving
        for (int round = 0; round < 8; ++round) {
            const int width = round % 2 ? N_MAX + 1 : 1;
            const int active = round < 6 ? n_seq : n_seq - (round - 5);
            llama_batch batch = llama_batch_init(active*width, 0, 1);
            for (int s = 0; s < active; ++s) {
                for (int p = 0; p < width; ++p) {
                    common_batch_add(batch, (s + p + round) % rig.n_vocab, p, {s}, true);
                }
            }
            std::vector<float> expected;
            for (auto * current : {&ref, &rig}) {
                auto * ctx = current->tgt.get();
                llama_memory_clear(llama_get_memory(ctx), true);
                const auto before = llama_perf_context(ctx).n_reused;
                if (llama_decode(ctx, batch) != 0) {
                    llama_batch_free(batch);
                    return fail("target verification decode failed");
                }
                std::vector<float> actual;
                for (int i = 0; i < active*width; ++i) {
                    const auto * row = llama_get_logits_ith(ctx, i);
                    actual.insert(actual.end(), row, row + rig.n_vocab);
                }
                if (current == &ref) {
                    expected = std::move(actual);
                    continue;
                }
                if (actual != expected) {
                    llama_batch_free(batch);
                    return fail("retained target graph changed logits");
                }
                if (round >= 2 && round < 6 && llama_perf_context(ctx).n_reused != before + 1) {
                    fprintf(stderr, "target graph reuse: %d sequences, %d rows, round %d\n", n_seq, active*width, round);
                    llama_batch_free(batch);
                    return fail("a target verification shape computed before was rebuilt");
                }
            }
            llama_batch_free(batch);
        }
    }
    printf("DP MTP target: verifications of 33 and 40 sequences reuse their graphs past 32 rows\n");
    return true;
}

// Goal: a context that gives output rows as candidates (llama_set_output_candidates) gives, for each row of a sequence
// set to read so, the k largest logits the host cuts from the whole row, in the same order, and leaves the rows of the
// other sequences whole. Sequences are added last first, so the rows are reordered on the way out.
static bool test_output_candidates(llama_model * model) {
    const int n_seq = 6;
    const int width = 3;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto params = llama_context_default_params();
    params.n_ctx = n_seq*128;
    params.n_seq_max = n_seq;
    params.n_batch = 2048;
    params.n_ubatch = 512;
    params.n_outputs_max = n_seq*width;
    params.n_outputs_max_per_seq = width;
    params.n_threads = params.n_threads_batch = 4;
    params.kv_unified = false;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr ctx(llama_init_from_model(model, params));
    if (!ctx) { return fail("candidates context failed"); }

    llama_batch batch = llama_batch_init(n_seq*width, 0, 1);
    for (int s = n_seq - 1; s >= 0; --s) {
        for (int p = 0; p < width; ++p) {
            common_batch_add(batch, (s*5 + p) % n_vocab, p, {s}, true);
        }
    }
    const auto finish = [&](bool result) {
        llama_batch_free(batch);
        return result;
    };

    if (llama_decode(ctx.get(), batch) != 0) { return finish(fail("candidates reference decode failed")); }
    std::vector<float> whole;
    for (int i = 0; i < batch.n_tokens; ++i) {
        const float * row = llama_get_logits_ith(ctx.get(), i);
        whole.insert(whole.end(), row, row + n_vocab);
    }

    for (int k : {1, 7, n_vocab/2, n_vocab + 5}) {
        const uint32_t k_out = std::min(k, n_vocab);
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        llama_set_output_candidates(ctx.get(), k);
        for (int s = 0; s < n_seq; ++s) { llama_set_seq_candidates(ctx.get(), s, s % 3 != 0); }
        if (llama_decode(ctx.get(), batch) != 0) { return finish(fail("candidates decode failed")); }

        std::vector<llama_token_data> expected;
        for (int i = 0; i < batch.n_tokens; ++i) {
            const float * row_whole = whole.data() + (size_t) i*n_vocab;
            const auto row = llama_get_sampling_row_ith(ctx.get(), i);
            if (batch.seq_id[i][0] % 3 == 0) {
                if (!row.logits || row.sampled_logits || memcmp(row.logits, row_whole, n_vocab*sizeof(float))) {
                    return finish(fail("a sequence not set to read candidates did not get its row whole"));
                }
                continue;
            }
            common_sampler_top_k_candidates(row_whole, n_vocab, k_out, expected);
            if (row.logits || row.token != LLAMA_TOKEN_NULL || row.n_candidates != k_out || row.n_sampled_logits != k_out) {
                fprintf(stderr, "candidates: k %d row %d gave %u candidates\n", k, i, row.n_candidates);
                return finish(fail("a candidate row has the wrong shape"));
            }
            for (uint32_t c = 0; c < k_out; ++c) {
                if (row.candidates[c] != expected[c].id || memcmp(&row.sampled_logits[c], &expected[c].logit, sizeof(float))) {
                    fprintf(stderr, "candidates: k %d row %d candidate %u is %d, the host's cut gives %d\n", k, i, c, row.candidates[c], expected[c].id);
                    return finish(fail("a candidate row differs from the host's cut of the whole row"));
                }
            }
        }
    }

    // off again: every row whole
    llama_memory_clear(llama_get_memory(ctx.get()), true);
    llama_set_output_candidates(ctx.get(), 0);
    if (llama_decode(ctx.get(), batch) != 0) { return finish(fail("candidates off decode failed")); }
    for (int i = 0; i < batch.n_tokens; ++i) {
        const auto row = llama_get_sampling_row_ith(ctx.get(), i);
        if (!row.logits || memcmp(row.logits, whole.data() + (size_t) i*n_vocab, n_vocab*sizeof(float))) {
            return finish(fail("rows are not whole after candidates were turned off"));
        }
    }
    return finish(true);
}

static bool test_packed_candidates(const std::vector<ggml_backend_dev_t> & devices = {}) {
    constexpr int n_seq = 6;
    constexpr int n_seq_max = 8;
    constexpr int width = 2;
    for (int n_hot : {7, 63}) {
        auto model = glm_model(1234, devices, devices.empty() ? LLAMA_SPLIT_MODE_LAYER : LLAMA_SPLIT_MODE_TENSOR);
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        std::vector<llama_token> hot(n_vocab);
        std::iota(hot.begin(), hot.end(), 0);
        std::mt19937 rng(1729);
        std::shuffle(hot.begin(), hot.end(), rng);
        hot.resize(n_hot);
        std::sort(hot.begin(), hot.end());
        if (!llama_model_set_draft_vocab(model.get(), hot.data(), hot.size())) {
            return fail("packed candidates vocabulary failed");
        }
        // Equal finite logits and all-NaN hot logits must still rank the cold -infinity tokens correctly.
        if (n_hot == 7) {
            std::vector<float> weights(ggml_nelements(model->output_draft), 0.0f);
            ggml_backend_tensor_set(model->output_draft, weights.data(), 0, weights.size()*sizeof(float));
        }
        for (uint32_t n_ubatch : {4u, 32u}) {
            auto params = llama_context_default_params();
            params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            params.n_ctx = n_seq_max*128;
            params.n_seq_max = n_seq_max;
            params.n_batch = 32;
            params.n_ubatch = n_ubatch;
            params.n_outputs_max = n_seq*width;
            params.n_outputs_max_per_seq = width;
            params.n_threads = params.n_threads_batch = 4;
            params.kv_unified = false;
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            llama_context_ptr reference(llama_init_from_model(model.get(), params));
            llama_context_ptr ctx(llama_init_from_model(model.get(), params));
            if (!reference || !ctx) { return fail("packed candidates context failed"); }
            for (int k : {1, 10, n_vocab + 5, 0}) {
                llama_set_output_candidates(ctx.get(), k);
                for (int round = 0; round < 5; ++round) {
                    llama_batch batch = llama_batch_init(n_seq*width, 0, 1);
                    std::vector<float> hidden(n_seq*width*llama_model_n_embd(model.get()));
                    for (auto & h : hidden) {
                        h = round == 4 ? std::numeric_limits<float>::quiet_NaN() : float(int(rng()%101) - 50)/100;
                    }
                    for (int i = 0; i < n_seq; ++i) {
                        const int s = (n_seq - 1 - i + round) % n_seq_max;
                        const bool eligible = k > 0 && round != 2 && (round != 1 || s % 2 != 0);
                        llama_set_seq_candidates(ctx.get(), s, eligible);
                        for (int p = 0; p < width; ++p) {
                            common_batch_add(batch, (s*7 + p + round) % n_vocab, p, {s}, true);
                        }
                    }
                    batch.embd = hidden.data();
                    const auto finish = [&](bool result) {
                        batch.embd = nullptr;
                        llama_batch_free(batch);
                        return result;
                    };
                    llama_memory_clear(llama_get_memory(reference.get()), true);
                    llama_memory_clear(llama_get_memory(ctx.get()), true);
                    if (llama_decode(reference.get(), batch) || llama_decode(ctx.get(), batch)) {
                        return finish(fail("packed candidates decode failed"));
                    }
                    // Read in reverse order, then again, to cover both record merging and cached cuts.
                    for (int pass = 0; pass < 2; ++pass) {
                        for (int i = batch.n_tokens - 1; i >= 0; --i) {
                            const float * whole = llama_get_logits_ith(reference.get(), i);
                            const auto row = llama_get_sampling_row_ith(ctx.get(), i);
                            const int s = batch.seq_id[i][0];
                            const bool eligible = k > 0 && round != 2 && (round != 1 || s % 2 != 0);
                            if (!eligible) {
                                if (!row.logits || memcmp(row.logits, whole, n_vocab*sizeof(float))) {
                                    return finish(fail("packed candidates lost a whole row"));
                                }
                                continue;
                            }
                            std::vector<llama_token_data> expected;
                            for (llama_token id = 0; id < n_vocab; ++id) {
                                const float value = std::isnan(whole[id]) ? std::numeric_limits<float>::quiet_NaN() :
                                                    whole[id] == 0.0f ? 0.0f : whole[id];
                                expected.push_back({id, value, 0.0f});
                            }
                            std::sort(expected.begin(), expected.end(), [](const llama_token_data & a, const llama_token_data & b) {
                                if (std::isnan(a.logit) != std::isnan(b.logit)) { return !std::isnan(a.logit); }
                                return a.logit > b.logit || (!(a.logit < b.logit) && a.id < b.id);
                            });
                            expected.resize(std::min(k, n_vocab));
                            if (row.logits || row.token != LLAMA_TOKEN_NULL || row.n_candidates != expected.size() ||
                                    row.n_sampled_logits != expected.size()) {
                                return finish(fail("packed candidate row has the wrong shape"));
                            }
                            for (size_t c = 0; c < expected.size(); ++c) {
                                if (row.candidates[c] != expected[c].id ||
                                        memcmp(&row.sampled_logits[c], &expected[c].logit, sizeof(float))) {
                                    fprintf(stderr, "packed: hot=%d ubatch=%u k=%d round=%d row=%d candidate=%zu got=%d/%g expected=%d/%g\n",
                                            n_hot, n_ubatch, k, round, i, c, row.candidates[c], row.sampled_logits[c],
                                            expected[c].id, expected[c].logit);
                                    return finish(fail("packed candidates differ from the whole-row cut"));
                                }
                            }
                        }
                    }
                    finish(true);
                }
            }

            std::vector<llama_sampler_ptr> samplers[2];
            std::vector<llama_sampler_seq_config> configs[2];
            llama_context_ptr sampled[2];
            for (int side = 0; side < 2; ++side) {
                for (int s = 0; s < n_seq; ++s) {
                    samplers[side].emplace_back(llama_sampler_chain_init(llama_sampler_chain_default_params()));
                    llama_sampler_chain_add(samplers[side].back().get(), llama_sampler_init_greedy());
                    configs[side].push_back({s, samplers[side].back().get()});
                }
                params.samplers = configs[side].data();
                params.n_samplers = configs[side].size();
                sampled[side].reset(llama_init_from_model(model.get(), params));
                if (!sampled[side]) { return fail("packed sampler context failed"); }
                llama_set_output_candidates(sampled[side].get(), side ? 10 : 0);
                for (int s = 0; s < n_seq; ++s) { llama_set_seq_candidates(sampled[side].get(), s, true); }
            }
            llama_batch batch = llama_batch_init(n_seq, 0, 1);
            std::vector<float> hidden(n_seq*llama_model_n_embd(model.get()), 0.1f);
            for (int s = n_seq - 1; s >= 0; --s) {
                common_batch_add(batch, s*7, 0, {s}, true);
            }
            batch.embd = hidden.data();
            bool ok = llama_decode(sampled[0].get(), batch) == 0 && llama_decode(sampled[1].get(), batch) == 0;
            for (int i = 0; ok && i < n_seq; ++i) {
                const auto expected = llama_get_sampling_row_ith(sampled[0].get(), i);
                const auto actual = llama_get_sampling_row_ith(sampled[1].get(), i);
                ok = expected.token != LLAMA_TOKEN_NULL && actual.token == expected.token;
            }
            batch.embd = nullptr;
            llama_batch_free(batch);
            if (!ok) { return fail("packed candidates changed backend sampling"); }
        }
    }
    return true;
}

static bool test_sampler_graphs(llama_model * model) {
    constexpr int n_seq = 4;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const auto make_sampler = [n_vocab](int seq) {
        llama_sampler_ptr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        const llama_logit_bias bias[] = {{5, 0.3f}, {17, -INFINITY}};
        llama_sampler_chain_add(chain.get(), llama_sampler_init_logit_bias(n_vocab, 2, bias));
        llama_sampler_chain_add(chain.get(), llama_sampler_init_penalties(n_vocab, 16, 1.1f, 0.1f, 0.1f));
        llama_sampler_chain_add(chain.get(), llama_sampler_init_top_k(40));
        llama_sampler_chain_add(chain.get(), llama_sampler_init_top_p(0.95f, 1));
        llama_sampler_chain_add(chain.get(), llama_sampler_init_temp(0.8f));
        llama_sampler_chain_add(chain.get(), llama_sampler_init_dist(1000 + seq));
        for (llama_token t : {5, 5, 12, 17}) { llama_sampler_accept(chain.get(), t); }
        return chain;
    };
    std::vector<llama_sampler_ptr> samplers[2];
    std::vector<llama_sampler_seq_config> configs[2];
    llama_context_ptr contexts[2];
    for (int side = 0; side < 2; ++side) {
        for (int s = 0; s < n_seq; ++s) {
            samplers[side].push_back(make_sampler(s));
            auto * chain = samplers[side].back().get();
            configs[side].push_back({s, chain});
        }
        auto params = llama_context_default_params();
        params.n_ctx = 128*n_seq;
        params.n_seq_max = n_seq;
        params.n_batch = params.n_ubatch = 32;
        params.n_outputs_max = 3*n_seq;
        params.n_outputs_max_per_seq = 3;
        params.n_rs_seq = N_MAX;
        params.n_threads = params.n_threads_batch = 4;
        params.no_perf = false;
        params.kv_unified = false;
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        params.samplers = configs[side].data();
        params.n_samplers = configs[side].size();
        set_env("LLAMA_GRAPH_REUSE_DISABLE", side == 0 ? "1" : nullptr);
        contexts[side].reset(llama_init_from_model(model, params));
        set_env("LLAMA_GRAPH_REUSE_DISABLE", nullptr);
        if (!contexts[side]) { return fail("sampler graph context initialization failed"); }
    }
    // Three live shapes, changing history and random draws; then evict them with different active owners and revisit.
    for (int round = 0; round < 15; ++round) {
        const int width = 1 + round % 3;
        const int seq = round >= 9 && round < 12 ? 2 : 3;
        llama_batch batch = llama_batch_init(width, 0, 1);
        for (int p = 0; p < width; ++p) {
            common_batch_add(batch, (seq*7 + p + round) % n_vocab, p, {seq}, true);
        }
        bool ok = true;
        for (int side = 0; side < 2; ++side) {
            llama_memory_clear(llama_get_memory(contexts[side].get()), true);
            const auto reused = llama_perf_context(contexts[side].get()).n_reused;
            if (llama_decode(contexts[side].get(), batch) != 0) { ok = fail("sampler graph decode failed"); break; }
            if (side == 1 && round >= 3 && round < 9 && llama_perf_context(contexts[side].get()).n_reused != reused + 1) {
                ok = fail("backend sampler inputs forced a warm shape to rebuild");
            }
        }
        for (int i = 0; ok && i < batch.n_tokens; ++i) {
            const auto a = llama_get_sampled_token_ith(contexts[0].get(), i);
            const auto b = llama_get_sampled_token_ith(contexts[1].get(), i);
            if (a == LLAMA_TOKEN_NULL || a != b) { ok = fail("retaining sampler graphs changed a seeded token"); break; }
            const auto row_a = llama_get_sampling_row_ith(contexts[0].get(), i);
            const auto row_b = llama_get_sampling_row_ith(contexts[1].get(), i);
            if (row_a.n_sampled_probs != row_b.n_sampled_probs || row_a.n_sampled_logits != row_b.n_sampled_logits ||
                row_a.n_candidates != row_b.n_candidates ||
                memcmp(row_a.sampled_probs, row_b.sampled_probs, row_a.n_sampled_probs*sizeof(float)) ||
                memcmp(row_a.sampled_logits, row_b.sampled_logits, row_a.n_sampled_logits*sizeof(float)) ||
                memcmp(row_a.candidates, row_b.candidates, row_a.n_candidates*sizeof(llama_token))) {
                fprintf(stderr, "sampler graphs round %d row %d counts %u/%u %u/%u %u/%u\n", round, i,
                    row_a.n_sampled_probs, row_b.n_sampled_probs, row_a.n_sampled_logits, row_b.n_sampled_logits,
                    row_a.n_candidates, row_b.n_candidates);
                for (uint32_t j = 0; j < std::min(row_a.n_sampled_logits, row_b.n_sampled_logits); ++j) {
                    if (row_a.sampled_logits[j] != row_b.sampled_logits[j]) {
                        fprintf(stderr, "logit %u: %.9g %.9g\n", j, row_a.sampled_logits[j], row_b.sampled_logits[j]); break;
                    }
                }
                ok = fail("retaining sampler graphs changed probabilities, logits or candidates"); break;
            }
            // Partial MTP acceptance consumes only a prefix of the generated draws/history.
            if (i % width <= round % width) {
                for (int side = 0; side < 2; ++side) { llama_sampler_accept(samplers[side][batch.seq_id[i][0]].get(), a); }
            }
        }
        llama_batch_free(batch);
        if (!ok) { return false; }
    }
    // Finish one sequence after warming all owners, then keep decoding the unequal verification tails without clearing KV.
    for (auto & ctx : contexts) { llama_memory_clear(llama_get_memory(ctx.get()), true); }
    llama_pos positions[n_seq] = {};
    for (int round = 0; round < 6; ++round) {
        if (round == 2 || round == 5) {
            for (int side = 0; side < 2; ++side) {
                if (round == 5) { samplers[side][1] = make_sampler(1); }
                if (!llama_set_sampler(contexts[side].get(), 1, round == 2 ? nullptr : samplers[side][1].get())) {
                    return fail("sampler completion detach/reattach failed");
                }
            }
        }
        const bool completed = round >= 2 && round < 5;
        llama_batch batch = llama_batch_init(3*n_seq, 0, 1);
        for (int s = 0; s < n_seq; ++s) {
            const int width = completed ? (s == 1 ? 0 : s == 3 ? 1 : 3) : 3;
            for (int i = 0; i < width; ++i) {
                common_batch_add(batch, (s*11 + positions[s]) % n_vocab, positions[s], {s}, true);
                ++positions[s];
            }
        }
        bool ok = true;
        const auto reused = llama_perf_context(contexts[1].get()).n_reused;
        for (auto & ctx : contexts) {
            if (llama_decode(ctx.get(), batch) != 0) { ok = fail("sampler completion decode failed"); break; }
        }
        if (ok && round == 4 && llama_perf_context(contexts[1].get()).n_reused <= reused) {
            ok = fail("sampler completion never returned to graph reuse");
        }
        for (int i = 0; ok && i < batch.n_tokens; ++i) {
            const auto token = llama_get_sampled_token_ith(contexts[0].get(), i);
            if (token == LLAMA_TOKEN_NULL || token != llama_get_sampled_token_ith(contexts[1].get(), i)) {
                ok = fail("sampler completion changed a seeded token"); break;
            }
            const auto a = llama_get_sampling_row_ith(contexts[0].get(), i);
            const auto b = llama_get_sampling_row_ith(contexts[1].get(), i);
            if (a.n_sampled_probs != b.n_sampled_probs || a.n_sampled_logits != b.n_sampled_logits || a.n_candidates != b.n_candidates ||
                    memcmp(a.sampled_probs, b.sampled_probs, a.n_sampled_probs*sizeof(float)) ||
                    memcmp(a.sampled_logits, b.sampled_logits, a.n_sampled_logits*sizeof(float)) ||
                    memcmp(a.candidates, b.candidates, a.n_candidates*sizeof(llama_token))) {
                ok = fail("sampler completion changed sampling outputs"); break;
            }
            for (int side = 0; side < 2; ++side) { llama_sampler_accept(samplers[side][batch.seq_id[i][0]].get(), token); }
        }
        llama_batch_free(batch);
        if (!ok) { return false; }
    }
    return true;
}

static bool test_sampler_reorder(llama_model * model) {
    constexpr int n_seq = 8;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (int n_sampled : {n_seq, n_seq - 1}) {
        std::vector<llama_sampler_ptr> samplers[2];
        std::vector<llama_sampler_seq_config> configs[2];
        llama_context_ptr contexts[2];
        for (int side = 0; side < 2; ++side) {
            for (int s = 0; s < n_sampled; ++s) {
                samplers[side].emplace_back(llama_sampler_chain_init(llama_sampler_chain_default_params()));
                auto * chain = samplers[side].back().get();
                if (s % 3 == 2) {
                    llama_sampler_chain_add(chain, llama_sampler_init_greedy());
                } else {
                    llama_sampler_chain_add(chain, llama_sampler_init_top_k(s % 3 == 0 ? 10 : 40));
                    if (s % 3 == 1) {
                        llama_sampler_chain_add(chain, llama_sampler_init_temp(0.8f));
                        llama_sampler_chain_add(chain, llama_sampler_init_dist(1000 + s));
                    }
                }
                configs[side].push_back({s, chain});
            }
            auto params = llama_context_default_params();
            params.n_ctx = 128*n_seq;
            params.n_seq_max = n_seq;
            params.n_batch = params.n_ubatch = 32;
            params.n_outputs_max = 3*n_seq;
            params.n_outputs_max_per_seq = 3;
            params.n_threads = params.n_threads_batch = 4;
            params.kv_unified = false;
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            params.samplers = configs[side].data();
            params.n_samplers = configs[side].size();
            contexts[side].reset(llama_init_from_model(model, params));
            if (!contexts[side]) { return fail("sampler reorder context initialization failed"); }
        }
        for (int round = 0; round < 6; ++round) {
            const int width = 1 + round % 3;
            llama_batch batches[2] = {llama_batch_init(n_seq*width, 0, 1), llama_batch_init(n_seq*width, 0, 1)};
            int row_of[2][n_seq];
            bool ok = true;
            for (int side = 0; side < 2; ++side) {
                for (int i = 0; i < n_seq; ++i) {
                    const int s = side == 0 ? (i % 2)*4 + i/2 : (i + round) % n_seq;
                    row_of[side][s] = batches[side].n_tokens;
                    for (int p = 0; p < width; ++p) {
                        common_batch_add(batches[side], (s*7 + p + round) % n_vocab, p, {s}, true);
                    }
                }
                llama_memory_clear(llama_get_memory(contexts[side].get()), true);
                if (llama_decode(contexts[side].get(), batches[side]) != 0) { ok = fail("sampler reorder decode failed"); break; }
            }
            for (int s = 0; ok && s < n_seq; ++s) {
                for (int p = 0; ok && p < width; ++p) {
                    const int ia = row_of[0][s] + p, ib = row_of[1][s] + p;
                    if (s >= n_sampled) {
                        if (memcmp(llama_get_logits_ith(contexts[0].get(), ia), llama_get_logits_ith(contexts[1].get(), ib), n_vocab*sizeof(float))) {
                            ok = fail("output reorder changed raw fallback logits");
                        }
                        continue;
                    }
                    const auto a = llama_get_sampling_row_ith(contexts[0].get(), ia);
                    const auto b = llama_get_sampling_row_ith(contexts[1].get(), ib);
                    if (a.n_sampled_logits != b.n_sampled_logits || a.n_sampled_probs != b.n_sampled_probs || a.n_candidates != b.n_candidates ||
                            memcmp(a.sampled_logits, b.sampled_logits, a.n_sampled_logits*sizeof(float)) ||
                            memcmp(a.sampled_probs, b.sampled_probs, a.n_sampled_probs*sizeof(float)) ||
                            memcmp(a.candidates, b.candidates, a.n_candidates*sizeof(llama_token)) ||
                            llama_get_sampled_token_ith(contexts[0].get(), ia) != llama_get_sampled_token_ith(contexts[1].get(), ib)) {
                        ok = fail("output reorder changed sampling values or counts");
                    }
                    const uint32_t expected = s % 3 == 2 ? 0 : (s % 3 == 0 ? 10 : 40);
                    if (a.n_sampled_logits != (s % 3 == 2 ? (uint32_t) n_vocab : expected) || a.n_candidates != expected || a.n_sampled_probs != (s % 3 == 1 ? expected : 0)) {
                        fprintf(stderr, "reorder seq %d: logits=%u probs=%u candidates=%u expected=%u\n", s, a.n_sampled_logits, a.n_sampled_probs, a.n_candidates, expected);
                        ok = fail("sampler reorder did not exercise mixed output lengths");
                    }
                }
            }
            for (auto & batch : batches) { llama_batch_free(batch); }
            if (!ok) { return false; }
        }
    }
    return true;
}

static bool test_sampler_reserve(llama_model * model) {
    const int n_seq = 40;
    const int width = N_MAX + 1;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto params = llama_context_default_params();
    params.n_ctx = n_seq*128;
    params.n_seq_max = n_seq;
    params.n_batch = 2048;
    params.n_ubatch = 512;
    params.n_outputs_max = n_seq*width;
    params.n_outputs_max_per_seq = width;
    params.n_threads = params.n_threads_batch = 4;
    params.kv_unified = false;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr ref(llama_init_from_model(model, params));
    if (!ref) { return fail("sampler reserve reference context failed"); }

    llama_batch batch = llama_batch_init(n_seq*width, 0, 1);
    for (int s = n_seq - 1; s >= 0; --s) {
        for (int p = 0; p < width; ++p) {
            common_batch_add(batch, (s + p) % n_vocab, p, {s}, true);
        }
    }
    const auto finish = [&](bool result) {
        llama_batch_free(batch);
        return result;
    };
    if (llama_decode(ref.get(), batch) != 0) { return finish(fail("sampler reserve reference decode failed")); }
    std::vector<llama_token> expected;
    for (int i = 0; i < batch.n_tokens; ++i) {
        const float * row = llama_get_logits_ith(ref.get(), i);
        expected.push_back(std::max_element(row, row + n_vocab) - row);
    }
    ref.reset();

    // Fused-op probes request more outputs than the sampler limits allow, including with unsampled sequences.
    for (int n_sampled : {n_seq, n_seq/2}) {
        std::vector<llama_sampler_ptr> samplers;
        std::vector<llama_sampler_seq_config> configs;
        for (int s = 0; s < n_sampled; ++s) {
            samplers.emplace_back(llama_sampler_chain_init(llama_sampler_chain_default_params()));
            llama_sampler_chain_add(samplers.back().get(), llama_sampler_init_greedy());
            configs.push_back({s, samplers.back().get()});
        }
        params.samplers = configs.data();
        params.n_samplers = configs.size();
        llama_context_ptr ctx(llama_init_from_model(model, params));
        if (!ctx) { return finish(fail("sampler-limited context reservation failed")); }
        if (llama_decode(ctx.get(), batch) != 0) { return finish(fail("sampler-limited verification decode failed")); }
        for (int i = 0; i < batch.n_tokens; ++i) {
            llama_token actual;
            if (batch.seq_id[i][0] < n_sampled) {
                actual = llama_get_sampled_token_ith(ctx.get(), i);
            } else {
                const float * row = llama_get_logits_ith(ctx.get(), i);
                actual = std::max_element(row, row + n_vocab) - row;
            }
            if (actual != expected[i]) { return finish(fail("reserved sampler graph changed a verification token")); }
        }
    }
    return finish(true);
}

static bool test_prepared_weights(llama_model *) {
    auto * cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    const std::pair<llama_split_mode, size_t> configs[] = {
        {LLAMA_SPLIT_MODE_LAYER, 1}, {LLAMA_SPLIT_MODE_TENSOR, 2}, {LLAMA_SPLIT_MODE_TENSOR, 4},
        {LLAMA_SPLIT_MODE_DATA, 2}, {LLAMA_SPLIT_MODE_DATA, 4},
    };
    for (const auto & config : configs) {
        const auto mode = config.first;
        const std::vector<ggml_backend_dev_t> devices(config.second, cpu);
        set_env("LLAMA_GLM5NEXT_PREPACK_LEGACY", "1");
        auto legacy = glm_model(1234, devices, mode);
        auto legacy_estimate = glm_model(1234, devices, mode, true);
        set_env("LLAMA_GLM5NEXT_PREPACK_LEGACY", nullptr);
        auto prepared = glm_model(1234, devices, mode);
        auto estimate = glm_model(1234, devices, mode, true);
        const auto bytes = [](const llama_model & model) {
            size_t result = 0;
            for (const auto & entry : model.memory_breakdown()) { result += entry.second; }
            return result;
        };
        if (bytes(*prepared) <= bytes(*legacy) || bytes(*estimate) <= bytes(*legacy_estimate) ||
                bytes(*estimate) - bytes(*legacy_estimate) < bytes(*prepared) - bytes(*legacy)) {
            fprintf(stderr, "prepared weights mode %d: legacy %zu/%zu, prepared %zu/%zu bytes (allocated/estimated)\n",
                    int(mode), bytes(*legacy), bytes(*legacy_estimate), bytes(*prepared), bytes(*estimate));
            return fail("prepared weights are missing from model memory accounting");
        }
        if (prepared->n_tensors() != legacy->n_tensors()) { return fail("prepared weights changed the GGUF tensor count"); }
        for (const auto & layer : prepared->layers) {
            if (layer.ssm_q_conv && !layer.ssm_qkv_conv) { return fail("KDA convolution weights were not prepared"); }
            if (layer.indexer_comp_ape && !layer.indexer_comp_ape_transposed) { return fail("indexer APE was not prepared"); }
        }
        server_rig ref(legacy.get(), 0, N_MAX, 0, 32, GGML_TYPE_F16, 64, mode == LLAMA_SPLIT_MODE_DATA);
        server_rig packed(prepared.get(), 0, N_MAX, 0, 32, GGML_TYPE_F16, 64, mode == LLAMA_SPLIT_MODE_DATA);
        std::mt19937 rng_ref(5), rng_packed(5);
        for (llama_seq_id s = 0; s < N_SEQ; ++s) {
            ref.request(s, rng_ref, 150 + 17*s);
            packed.request(s, rng_packed, 150 + 17*s);
            if (ref.logits != packed.logits) { return fail("prepared weights changed prefill logits"); }
        }
        for (int round = 0; round < 6; ++round) {
            const std::vector<llama_seq_id> order = round % 2 ? std::vector<llama_seq_id>{1, 2, 0} : std::vector<llama_seq_id>{2, 0, 1};
            ref.draft(order);
            packed.draft(order);
            for (llama_seq_id s : order) {
                if (ref.seqs[s].draft != packed.seqs[s].draft) { return fail("prepared weights changed draft tokens"); }
            }
            ref.verify(order);
            packed.verify(order);
            if (ref.logits != packed.logits) { return fail("prepared weights changed verification logits"); }
            for (llama_seq_id s : order) {
                const int accepted = (round + s) % (N_MAX + 1);
                for (auto * rig : {&ref, &packed}) {
                    common_speculative_accept(rig->spec.get(), s, accepted);
                    rig->seqs[s].n_past -= N_MAX - accepted;
                    llama_memory_seq_rm(llama_get_memory(rig->tgt.get()), s, rig->seqs[s].n_past, -1);
                    llama_memory_seq_rm(llama_get_memory(rig->init->context()), s, rig->seqs[s].n_past, -1);
                }
            }
        }
        printf("prepared weights mode %d, %zu ranks: exact prefill, draft and verify parity; memory %zu bytes\n",
                int(mode), devices.size(), bytes(*prepared));
    }
    return true;
}

static bool test_dp(const std::vector<ggml_backend_dev_t> & devices, bool q8_cache) {
    set_env("LLAMA_GLM5NEXT_PREPACK_LEGACY", "1");
    auto baseline = glm_model(1234, {devices.front()});
    set_env("LLAMA_GLM5NEXT_PREPACK_LEGACY", nullptr);
    auto split = glm_model(1234, devices, LLAMA_SPLIT_MODE_DATA);
    if (!q8_cache && (!test_sampler_reserve(split.get()) || !test_sampler_graphs(split.get()) || !test_sampler_reorder(split.get()))) { return false; }
    set_env("LLAMA_MTP_DEVICE_H", "1");
    server_rig ref(baseline.get(), 0, N_MAX, 0, 32, GGML_TYPE_F16, 64, true, q8_cache);
    server_rig dp(split.get(), 0, N_MAX, 0, 32, GGML_TYPE_F16, 64, true, q8_cache, N_SEQ, true);
    set_env("LLAMA_MTP_DEVICE_H", nullptr);
    std::mt19937 rng_ref(5), rng_dp(5);
    for (llama_seq_id seq = 0; seq < N_SEQ; ++seq) {
        ref.request(seq, rng_ref, 150 + 17*seq);
        dp.request(seq, rng_dp, 150 + 17*seq);
    }
    size_t greedy_accepted = 0;
    size_t forced_counts[N_MAX + 1] = {};
    for (int round = 0; round < 16; ++round) {
        const bool host_selection = round >= 12;
        set_env("LLAMA_KPOOL_SELECTION_HOST_LEGACY", host_selection ? "1" : nullptr);
        const size_t previous_reads = dp.selection_reads;
        const std::vector<llama_seq_id> order = round % 2 ? std::vector<llama_seq_id>{1, 2, 0} : std::vector<llama_seq_id>{2, 0, 1};
        ref.draft(order);
        dp.draft(order);
        set_env("LLAMA_KPOOL_SELECTION_HOST_LEGACY", nullptr);
        if (host_selection && dp.selection_reads != previous_reads) { return fail("host selection control read the device bank"); }
        std::vector<llama_pos> before;
        for (llama_seq_id seq = 0; seq < N_SEQ; ++seq) {
            before.push_back(ref.seqs[seq].n_past);
            if (ref.seqs[seq].draft.size() != N_MAX || dp.seqs[seq].draft.size() != N_MAX) {
                return fail("DP draft round did not produce n_max tokens");
            }
            if (ref.seqs[seq].draft != dp.seqs[seq].draft) { return fail("DP draft tokens differ from the unsplit model"); }
        }
        const auto first = ref.verify(order);
        dp.verify(order);
        const auto top = [](const server_rig & rig, int row) {
            const float * start = rig.logits.data() + row*rig.n_vocab;
            return llama_token(std::max_element(start, start + rig.n_vocab) - start);
        };
        for (llama_seq_id seq : order) {
            int accepted = 0;
            const auto & draft = ref.seqs[seq].draft;
            for (int i = 0; i <= int(draft.size()); ++i) {
                const auto a = top(ref, first.at(seq) + i), b = top(dp, first.at(seq) + i);
                if (a != b) { return fail("DP verification token differs from the unsplit model"); }
                if (i == int(draft.size()) || draft[i] != a) { break; }
                ++accepted;
            }
            greedy_accepted += accepted;
            if (round >= 8) {
                accepted = (round + seq) % (N_MAX + 1);
                ++forced_counts[accepted];
                if (top(ref, first.at(seq) + accepted) != top(dp, first.at(seq) + accepted)) {
                    return fail("DP correction after controlled acceptance differs");
                }
            }
            for (auto * rig : {&ref, &dp}) {
                common_speculative_accept(rig->spec.get(), seq, accepted);
                rig->seqs[seq].n_past = before[seq] + 1 + accepted;
                rig->seqs[seq].id_last = top(*rig, first.at(seq) + accepted);
                if (!llama_memory_seq_rm(llama_get_memory(rig->tgt.get()), seq, rig->seqs[seq].n_past, -1)) {
                    return fail("DP verification rollback failed");
                }
                if (!llama_memory_seq_rm(llama_get_memory(rig->init->context()), seq, rig->seqs[seq].n_past, -1)) {
                    return fail("DP draft cache rollback failed");
                }
            }
        }
        if (round == 7) {
            ref.request(1, rng_ref, 83);
            dp.request(1, rng_dp, 83);
        }
    }
    for (auto count : forced_counts) { if (count == 0) { return fail("DP acceptance coverage is incomplete"); } }
    if (!dp.selection_reads || !std::all_of(dp.selection_seqs.begin(), dp.selection_seqs.end(), [](bool seen) { return seen; })) {
        return fail("DP MTP did not read every sequence's persistent selection bank");
    }
    printf("DP MTP %zu ranks %s: 48 identical draft/verify rounds, %zu greedy matches, controlled 0/1/2 accepts %zu/%zu/%zu\n",
        devices.size(), q8_cache ? "Q8" : "default", greedy_accepted, forced_counts[0], forced_counts[1], forced_counts[2]);
    printf("DP MTP selection bank: %zu observed sequence reads; host control used none\n", dp.selection_reads);
    return q8_cache || (test_graph_shapes(split.get()) && test_target_graph_shapes(split.get()) && test_output_candidates(split.get()));
}

// Goal: sequences that draft in the same round draft the same length, the deepest any of them chose (each still capped
// by its own output limit), so a data-parallel verification of all of them is one target pass. The rollback split keeps
// each sequence's verified rows in one ubatch and takes as many rows from every sequence of a ubatch, so a sequence
// whose rows differ from the others' goes into a pass of its own: with every sequence on its own adaptive depth, one
// short draft split a 36-session round into one pass per session (34-36 passes, 4.2 s, where an equal-width round of
// the same sessions was one 121 ms pass on four RTX PRO 6000 cards). A sequence that drafts alone keeps its own depth.
static bool test_dp_uniform_width(const std::vector<ggml_backend_dev_t> & devices) {
    auto split = glm_model(1234, devices, LLAMA_SPLIT_MODE_DATA);
    constexpr int n_seq = 36;
    set_env("LLAMA_MTP_TIMING_LEGACY", "1");
    set_env("LLAMA_MTP_DEVICE_H", "1");
    server_rig rig(split.get(), 0.18f, N_MAX, 0, 32, GGML_TYPE_F16, 128, true, false, n_seq, false, true);
    set_env("LLAMA_MTP_DEVICE_H", nullptr);
    std::vector<llama_seq_id> all(n_seq);
    std::iota(all.begin(), all.end(), 0);
    std::mt19937 rng(7);
    for (const llama_seq_id s : all) rig.request(s, rng, 9 + 3*s);
    // Individual probe phases must not become batch-wide probes.
    for (const llama_seq_id s : all) {
        for (int round = 0; round < WINDOW + s % WINDOW; ++round) {
            rig.draft({s});
            rig.verify({s});
            rig.accept(s, 0, rng);
        }
    }
    for (int round = 0; round < 3*WINDOW; ++round) {
        const auto len = rig.draft(all);
        const int expected = round < WINDOW || round % WINDOW == WINDOW - 1 ? N_MAX : 1;
        for (const llama_seq_id s : all) {
            if (len.at(s) != expected) {
                fprintf(stderr, "round %d: sequence %d drafted %d, the round's depth is %d\n", round, s, len.at(s), expected);
                return fail("staggered session probes overrode the batch depth");
            }
        }
        rig.target_passes = 0;
        const int64_t before = llama_get_nextn_rows_to_host(rig.tgt.get());
        rig.verify(all);
        if (llama_get_nextn_rows_to_host(rig.tgt.get()) != before) return fail("DP verification copied retained hidden rows to host");
        if (rig.target_passes != 1) {
            fprintf(stderr, "round %d: %d target passes for %d rows\n", round, rig.target_passes, n_seq*(N_MAX + 1));
            return fail("a data-parallel verification of equal drafts was not one target pass");
        }
        for (const llama_seq_id s : all) rig.accept(s, 0, rng);
    }
    // Changing the active set retains equal widths and does not revive individual probe phases.
    std::vector<llama_seq_id> odd;
    for (const llama_seq_id s : all) if (s % 2) odd.push_back(s);
    for (const auto & [s, n] : rig.draft(odd)) {
        if (n != 1) return fail("sequences that all chose one token drafted more together");
    }
    // an odd sequence drafting alone takes the depth its own misses earned
    if (rig.draft({1}).at(1) != 1) return fail("a sequence drafting alone lost its own adaptive depth");
    printf("DP MTP %zu ranks: %d rounds of %d equal drafts, one target pass each\n", devices.size(), 3*WINDOW, n_seq);
    return true;
}

// Goal: a sequence close to its request's output limit still drafts the round's depth when it verifies with others,
// so a data-parallel verification of them all stays one target pass; the server emits none of the tokens past the
// limit. The limit used to cut its draft (with one token left it did not draft at all), so its rows differed from the
// others' and the rollback split verified the round one sequence at a time: at 36 sessions, about 4.2 s for a round
// that takes 0.12 s, in the last round of most sessions. A sequence that drafts alone keeps its limit.
static bool test_dp_output_limit(const std::vector<ggml_backend_dev_t> & devices) {
    auto split = glm_model(1234, devices, LLAMA_SPLIT_MODE_DATA);
    constexpr int n_seq = 36;
    set_env("LLAMA_MTP_TIMING_LEGACY", "1");
    set_env("LLAMA_MTP_DEVICE_H", "1");
    server_rig rig(split.get(), 0.18f, N_MAX, 0, 32, GGML_TYPE_F16, 128, true, false, n_seq, false, true);
    set_env("LLAMA_MTP_DEVICE_H", nullptr);
    std::vector<llama_seq_id> all(n_seq);
    std::iota(all.begin(), all.end(), 0);
    std::mt19937 rng(11);
    for (const llama_seq_id s : all) rig.request(s, rng, 9 + 3*s);
    const acceptance land = {1.0f, 1.0f};
    // sequence 0 has one token left to emit and sequence 1 two; the others have no limit
    const std::map<llama_seq_id, int32_t> left = {{0, 1}, {1, 2}};
    for (int round = 0; round < WINDOW; ++round) {
        const auto len = rig.draft(all, left);
        for (const llama_seq_id s : all) {
            if (len.at(s) != N_MAX) {
                fprintf(stderr, "round %d: sequence %d drafted %d, the round's depth is %d\n", round, s, len.at(s), N_MAX);
                return fail("a sequence near its output limit, drafting with others, did not draft the round's depth");
            }
        }
        rig.target_passes = 0;
        const int64_t before = llama_get_nextn_rows_to_host(rig.tgt.get());
        rig.verify(all);
        if (llama_get_nextn_rows_to_host(rig.tgt.get()) != before) return fail("DP verification copied retained hidden rows to host");
        if (rig.target_passes != 1) {
            fprintf(stderr, "round %d: %d target passes for %d rows\n", round, rig.target_passes, n_seq*(N_MAX + 1));
            return fail("a data-parallel verification with sequences near their output limits was not one target pass");
        }
        for (const llama_seq_id s : all) rig.accept(s, land(len.at(s), rng), rng);
    }
    // a round where the target agrees with every draft: a sequence keeps no token past its output limit, so the rows it
    // drafted past the limit roll back as rejected ones and its cache ends where a sequence that never drafted them would
    // (the next request of its session then reuses the cache up to its last token)
    {
        const auto len = rig.draft(all, left);
        const llama_token agreed = 7;
        common_params_sampling sp;
        sp.temp = 0.0f;
        sp.logit_bias.push_back({agreed, 1.0e4f});
        for (const llama_seq_id s : all) rig.seqs[s].draft.assign(len.at(s), agreed);
        const auto first = rig.verify(all);
        for (const llama_seq_id s : all) {
            std::vector<int> idxs(len.at(s) + 1);
            std::iota(idxs.begin(), idxs.end(), first.at(s));
            const auto it = left.find(s);
            const int32_t n_left = it == left.end() ? -1 : it->second;
            common_sampler * smpl = common_sampler_init(split.get(), sp);
            const auto kept = common_speculative_sample_and_accept(smpl, rig.tgt.get(), idxs, rig.seqs[s].draft, n_left);
            common_sampler_free(smpl);
            const size_t expected = n_left > 0 ? std::min((size_t) n_left, idxs.size()) : idxs.size();
            if (kept.size() != expected || std::count(kept.begin(), kept.end(), agreed) != (std::ptrdiff_t) kept.size()) {
                fprintf(stderr, "sequence %d with %d tokens left kept %zu tokens of %zu verified rows, expected %zu\n",
                        s, n_left, kept.size(), idxs.size(), expected);
                return fail("a sequence that drafted past its output limit kept tokens past it");
            }
            rig.accept(s, (int) kept.size() - 1, rng);
        }
    }
    // drafting alone, a sequence's output limit still cuts its draft
    if (rig.draft({1}, left).at(1) != 1) return fail("a sequence drafting alone drafted past its output limit");
    if (rig.draft({0}, left).at(0) != 0) return fail("a sequence drafting alone with one token left drafted");
    printf("DP MTP %zu ranks: %d rounds with sequences at their output limits, one target pass each\n", devices.size(), WINDOW);
    return true;
}

// common_sampler_sample_coupled: what a drafter proposes for the next three positions from given candidates is what the
// sampler's chain then draws from the same candidates as it accepts them one by one. The second position's candidates
// lead with the token proposed for the first, which was not in the window: the repeat penalty must count it, as the
// target's chain will have accepted it. The proposals leave the sampler as it was, and a chain that is not coupled
// gives none.
static bool test_coupled(llama_model * model) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    common_params_sampling sp;
    sp.seed           = 77;
    sp.temp           = 1.0f;
    sp.penalty_repeat = 1.1f;
    sp.penalty_last_n = 64;
    {
        common_sampler * plain = common_sampler_init(model, sp);
        const llama_token_data one[] = { { 5, 1.0f, 0.0f } };
        const bool none = common_sampler_sample_coupled(plain, one, 1, nullptr, 0) == LLAMA_TOKEN_NULL;
        common_sampler_free(plain);
        if (!none) { return fail("a sampler whose chain is not coupled proposed a draft token"); }
    }
    sp.coupled = true;
    common_sampler * smpl = common_sampler_init(model, sp);
    if (!llama_sampler_chain_coupled(common_sampler_get(smpl))) {
        common_sampler_free(smpl);
        return fail("common_params_sampling::coupled did not build a coupled chain");
    }
    std::mt19937 rng(5);
    std::uniform_int_distribution<llama_token> any(3, n_vocab - 1);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    for (int i = 0; i < 16; ++i) { common_sampler_accept(smpl, any(rng), false); }

    const auto draw = [&](const std::vector<llama_token_data> & cands) {
        std::vector<llama_token_data> cur = cands;
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(common_sampler_get(smpl), &cur_p);
        return cur_p.data[cur_p.selected].id;
    };
    bool ok = true;
    for (int round = 0; ok && round < 400; ++round) {
        std::vector<llama_token_data> cands[3];
        llama_token proposed[3];
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 10; ++k) {
                llama_token id = any(rng);
                while (std::any_of(cands[j].begin(), cands[j].end(), [id](const llama_token_data & c) { return c.id == id; })) { id = any(rng); }
                cands[j].push_back({ id, 6.0f + gauss(rng), 0.0f });
            }
            if (j == 1) {
                // the first proposal again, a little ahead of the others: behind them once the penalty counts it
                cands[1][0] = { proposed[0], 8.0f, 0.0f };
                cands[1][1].logit = 7.8f;
            }
            proposed[j] = common_sampler_sample_coupled(smpl, cands[j].data(), cands[j].size(), proposed, j);
            ok = ok && proposed[j] != LLAMA_TOKEN_NULL;
            // asked again at the same place, the same token: the copy's second draw there would be another
            ok = ok && common_sampler_sample_coupled(smpl, cands[j].data(), cands[j].size(), proposed, j) == proposed[j];
        }
        for (int j = 0; ok && j < 3; ++j) {
            const llama_token id = draw(cands[j]);
            if (id != proposed[j]) {
                fprintf(stderr, "round %d, position %d: proposed %d, the chain drew %d\n", round, j, proposed[j], id);
                ok = false;
            }
            common_sampler_accept(smpl, id, true);
        }
    }
    common_sampler_free(smpl);
    return ok ? true : fail("a coupled proposal is not the token the sampler's chain then drew from the same candidates");
}

static bool test_dspark_adaptive(llama_model *) {
    auto verify_rows = [](const std::vector<llama_seq_id> & members, int32_t d) {
        std::vector<llama_seq_id> rows;
        rows.reserve(members.size() * (size_t) (d + 1));
        for (llama_seq_id s : members) {
            for (int32_t i = 0; i < d + 1; ++i) {
                rows.push_back(s);
            }
        }
        return rows;
    };

    // Rung ladder construction
    {
        common_dspark_depth c;
        c.reset(7, 1);
        if (c.rungs != std::vector<int32_t>({ 1, 3, 5, 7 }) || !c.enabled()) return fail("rung ladder (7,1)");
        c.reset(7, 3);
        if (c.rungs != std::vector<int32_t>({ 3, 5, 7 })) return fail("rung ladder (7,3)");
        c.reset(6, 1);
        if (c.rungs != std::vector<int32_t>({ 1, 2, 4, 6 })) return fail("rung ladder (6,1)");
        c.reset(5, 1);
        if (c.rungs != std::vector<int32_t>({ 1, 3, 5 })) return fail("rung ladder (5,1)");
        c.reset(3, 1);
        if (c.rungs != std::vector<int32_t>({ 1, 3 })) return fail("rung ladder (3,1)");
        c.reset(4, 4);
        if (c.rungs != std::vector<int32_t>({ 4 }) || !c.enabled()) return fail("single rung should keep row-cap active");
        c.reset(0, 0);
        if (c.enabled() || c.begin_round({ 0 }, 20000, 0, 10.0) != 0) return fail("n_max=0 must stay disabled and return 0");
    }

    // 256-row MOE_EXPERT_BANKS cap (drafting + server-padded generating slots, and single-rung depth 1)
    {
        common_dspark_depth c;
        c.reset(7, 1);
        std::vector<llama_seq_id> m36(36);
        std::iota(m36.begin(), m36.end(), 0);
        if (c.begin_round(m36, 20000, 7, 10.0) > 5) return fail("36 slots exceeded 256-row cap");
        std::vector<llama_seq_id> m63(63);
        std::iota(m63.begin(), m63.end(), 0);
        if (c.begin_round(m63, 20000, 3, 15.0, 65) > 2) return fail("63 drafting + 2 excluded slots exceeded 256-row padded cap");
        std::vector<llama_seq_id> m64(64);
        std::iota(m64.begin(), m64.end(), 0);
        if (c.begin_round(m64, 20000, 7, 20.0) > 3) return fail("64 slots exceeded 256-row cap");
        std::vector<llama_seq_id> m128(128);
        std::iota(m128.begin(), m128.end(), 0);
        if (c.begin_round(m128, 20000, 7, 22.0) != 1) return fail("128 slots should cap at d=1 (256 rows)");
        if (c.begin_round(m128, 20000, 7, 23.0, 129) != 0) return fail("128 drafting + 1 anchor-only exceeded 256-row cap");
        if (c.begin_round({ 0 }, 20000, 0, 23.5) != 0) return fail("slot_n_max=0 must return 0");
        std::vector<llama_seq_id> m129(129);
        std::iota(m129.begin(), m129.end(), 0);
        if (c.begin_round(m129, 20000, 7, 24.0) != 0) return fail("129 slots exceeded 256-row cap");
        std::vector<llama_seq_id> m256(256);
        std::iota(m256.begin(), m256.end(), 0);
        if (c.begin_round(m256, 20000, 7, 26.0) != 0) return fail("256 slots exceeded 256-row cap");
        if (c.begin_round({ 0, 1 }, 20000, 3, 30.0) > 3) return fail("slot_n_max cap ignored");
        common_dspark_depth c1;
        c1.reset(1, 1);
        if (c1.begin_round(m128, 20000, 1, 10.0) != 1) return fail("single-rung d=1 at 128 slots");
        if (c1.begin_round(m129, 20000, 1, 20.0) != 0) return fail("single-rung d=1 at 129 slots exceeded 256-row cap");
    }

    // First-sample cold CUDA graph discard and contamination rejection
    {
        common_dspark_depth c;
        c.reset(7, 1);
        const std::vector<llama_seq_id> m = { 0 };
        double now = 100.0;
        // 1st sighting of (c=1, rung=3) with 5000ms cold graph spike must be discarded
        int32_t d = c.begin_round(m, 20000, 7, now);
        if (d != 7) return fail("cold start at 20K should begin at top rung 7");
        c.observe_verify(verify_rows(m, d), false);
        c.observe_accept(0, d, d, 5, false, false);
        now += 5000.0;
        d = c.begin_round(m, 20000, 7, now);
        if (c.n_samples[3] != 0) return fail("first cold-graph sighting was not discarded");
        // 2nd and 3rd sightings record real timing
        for (int i = 0; i < 2; ++i) {
            c.observe_verify(verify_rows(m, d), false);
            c.observe_accept(0, d, d, 5, false, false);
            now += 30.0;
            d = c.begin_round(m, 20000, 7, now);
        }
        if (c.n_samples[3] != 2 || std::abs(c.median_time(3) - 30.0) > 1e-6) return fail("warm timing not recorded cleanly");

        // Contaminated rounds must produce zero new samples
        for (int kind = 0; kind < 7; ++kind) {
            const int before = c.n_samples[3];
            auto rows = verify_rows(m, d);
            if (kind == 0) rows.push_back(0);                          // mixed prefill chunk
            if (kind == 1) rows[0] = 9;                                // foreign slot
            c.observe_verify(rows, kind == 2);                         // kind 2: has_embd
            if (kind == 3) c.observe_verify(verify_rows(m, d), false); // replay verify
            if (kind == 4) c.observe_accept(0, d, d, 5, false, true);  // is_other
            else if (kind == 6) c.observe_accept(0, d, d, 1, true, false); // is_replay
            else if (kind != 5) c.observe_accept(0, d, d, 5, false, false); // kind 5: missing accept
            now += 999.0;
            d = c.begin_round(m, 20000, 7, now);
            if (c.n_samples[3] != before) return fail("contaminated round recorded a timing sample");
        }
    }

    auto sim_regime = [&](const std::vector<llama_seq_id> & members, llama_pos pos,
            const std::array<double, 4> & step_ms, double p_pos, int n_rounds) {
        common_dspark_depth c;
        c.reset(7, 1);
        std::mt19937 rng(42);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        double now = 1000.0;
        int32_t d = c.begin_round(members, pos, 7, now);
        for (int r = 0; r < n_rounds; ++r) {
            c.observe_verify(verify_rows(members, d), false);
            for (llama_seq_id s : members) {
                int32_t acc = 0;
                while (acc < d && u01(rng) < p_pos) {
                    ++acc;
                }
                c.observe_accept(s, d, d, acc, false, false);
            }
            const int ridx = (int) (std::find(c.rungs.begin(), c.rungs.end(), d) - c.rungs.begin());
            now += step_ms[ridx];
            d = c.begin_round(members, pos, 7, now);
        }
        return c.rungs[c.cur_rung];
    };

    // Measured pro6000-4x regimes:
    // c=1 @ 20K: d=5 beats d=3 and d=7 across 100 random seeds (>= 95/100)
    {
        int hits_d5 = 0;
        for (int seed = 1; seed <= 100; ++seed) {
            common_dspark_depth c;
            c.reset(7, 1);
            std::mt19937 rng(seed);
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            const std::vector<llama_seq_id> m = { 0 };
            const std::array<double, 4> step_ms = { 21.0, 23.8, 27.1, 35.5 };
            double now = 1000.0;
            int32_t d = c.begin_round(m, 20000, 7, now);
            for (int r = 0; r < 160; ++r) {
                c.observe_verify(verify_rows(m, d), false);
                int32_t acc = 0;
                while (acc < d && u01(rng) < 0.82) {
                    ++acc;
                }
                c.observe_accept(0, d, d, acc, false, false);
                const int ridx = (int) (std::find(c.rungs.begin(), c.rungs.end(), d) - c.rungs.begin());
                now += step_ms[ridx];
                d = c.begin_round(m, 20000, 7, now);
            }
            if (c.rungs[c.cur_rung] == 5) {
                ++hits_d5;
            }
        }
        if (hits_d5 < 95) {
            fprintf(stderr, "c=1 @ 20K converged to d=5 in only %d/100 seeds\n", hits_d5);
            return fail("c=1 @ 20K stochastic convergence below 95/100");
        }
    }
    // c=8 @ 20K (measured mean_len=5.85 at d=7 -> p~0.91): d=7 beats d=5 and d=3
    {
        std::vector<llama_seq_id> m8(8);
        std::iota(m8.begin(), m8.end(), 0);
        if (sim_regime(m8, 20000, { 46.0, 58.0, 71.0, 82.0 }, 0.91, 160) != 7) {
            return fail("c=8 @ 20K did not converge to d=7");
        }
    }
    // c=23 @ 237K: d=3 beats d=5 and d=7
    {
        std::vector<llama_seq_id> m23(23);
        std::iota(m23.begin(), m23.end(), 0);
        if (sim_regime(m23, 237000, { 56.0, 82.7, 114.0, 145.0 }, 0.82, 160) != 3) {
            return fail("c=23 @ 237K did not converge to d=3");
        }
    }

    // Acceptance collapse to d=1 and recovery back to d=7 (clean rounds)
    {
        common_dspark_depth c;
        c.reset(7, 1);
        const std::vector<llama_seq_id> m = { 0, 1, 2, 3 };
        const std::array<double, 4> step_ms = { 46.0, 58.0, 72.0, 82.0 };
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        double now = 1000.0;
        int32_t d = c.begin_round(m, 20000, 7, now);
        auto run_phase = [&](double p_pos, int n_rounds) {
            for (int r = 0; r < n_rounds; ++r) {
                c.observe_verify(verify_rows(m, d), false);
                for (llama_seq_id s : m) {
                    int32_t acc = 0;
                    while (acc < d && u01(rng) < p_pos) {
                        ++acc;
                    }
                    c.observe_accept(s, d, d, acc, false, false);
                }
                const int ridx = (int) (std::find(c.rungs.begin(), c.rungs.end(), d) - c.rungs.begin());
                now += step_ms[ridx];
                d = c.begin_round(m, 20000, 7, now);
            }
        };
        run_phase(0.15, 64);
        if (c.rungs[c.cur_rung] != 1) return fail("low acceptance did not collapse to d=1");
        run_phase(0.90, 260);
        if (c.rungs[c.cur_rung] != 7) return fail("recovered high acceptance did not climb back to d=7");
    }

    // Recovery under sustained mixed prefill+decode (every verify batch carries extra prompt rows)
    {
        common_dspark_depth c;
        c.reset(7, 1);
        const std::vector<llama_seq_id> m = { 0, 1 };
        double now = 1000.0;
        int32_t d = c.begin_round(m, 20000, 7, now);
        auto run_mixed = [&](bool accept_all, int n_rounds) {
            for (int r = 0; r < n_rounds; ++r) {
                auto rows = verify_rows(m, d);
                rows.push_back(99); // prompt chunk prevents timing samples
                c.observe_verify(rows, false);
                for (llama_seq_id s : m) {
                    c.observe_accept(s, d, d, accept_all ? d : 0, false, false);
                }
                now += 50.0;
                d = c.begin_round(m, 20000, 7, now);
            }
        };
        run_mixed(false, 40);
        if (c.rungs[c.cur_rung] != 1) return fail("mixed prefill collapse did not drop to d=1");
        run_mixed(true, 160);
        if (c.rungs[c.cur_rung] != 7) return fail("mixed prefill recovery failed to climb back to d=7");
        for (int n : c.n_samples) {
            if (n != 0) return fail("mixed prefill rounds leaked a timing sample");
        }
    }

    // Trimmed non-causal block: d=5 accepts all 5 (6 tok/step) while d=7 rejects pos 0 (1 tok/step) at equal timing
    {
        common_dspark_depth c;
        c.reset(7, 1);
        const std::vector<llama_seq_id> m = { 0 };
        double now = 1000.0;
        int32_t d = c.begin_round(m, 20000, 7, now);
        // Warm timings equally for d=7 and d=5
        for (int r = 0; r < 40; ++r) {
            c.observe_verify(verify_rows(m, d), false);
            c.observe_accept(0, d, d, d, false, false);
            now += 30.0;
            d = c.begin_round(m, 20000, 7, now);
        }
        // Now d=7 rejects pos 0 (yield 1) while d=5 accepts all 5 (yield 6)
        for (int r = 0; r < 60; ++r) {
            c.observe_verify(verify_rows(m, d), false);
            c.observe_accept(0, d, d, d == 5 ? 5 : 0, false, false);
            now += 30.0;
            d = c.begin_round(m, 20000, 7, now);
        }
        if (c.rungs[c.cur_rung] != 5) return fail("trimmed block with higher acceptance at d=5 did not promote d=5");
    }

    // Warmed timing followed by sustained mixed prefill+decode must expire stale timing and recover
    {
        for (bool trimmed_only_d3 : { false, true }) {
            common_dspark_depth c;
            c.reset(7, 1);
            const std::vector<llama_seq_id> m = { 0 };
            double now = 1000.0;
            int32_t d = c.begin_round(m, 20000, 7, now);
            // Warm d=1 (30ms) and d=3 (69ms) under zero acceptance so controller settles at d=1 with warm timing
            for (int r = 0; r < 120; ++r) {
                c.observe_verify(verify_rows(m, d), false);
                c.observe_accept(0, d, d, 0, false, false);
                now += d == 1 ? 30.0 : d == 3 ? 69.0 : 90.0;
                d = c.begin_round(m, 20000, 7, now);
            }
            if (c.rungs[c.cur_rung] != 1) return fail("warmed zero-acc phase did not settle at d=1");
            // Switch to sustained mixed prefill+decode with high acceptance
            for (int r = 0; r < 240; ++r) {
                auto rows = verify_rows(m, d);
                rows.push_back(99);
                c.observe_verify(rows, false);
                const int32_t acc = trimmed_only_d3 ? (d >= 3 ? d : 0) : d;
                c.observe_accept(0, d, d, acc, false, false);
                now += 300.0;
                d = c.begin_round(m, 20000, 7, now);
            }
            if (c.rungs[c.cur_rung] < 3) {
                return fail(trimmed_only_d3 ? "warmed mixed trimmed-block recovery stuck at d=1"
                                            : "warmed mixed prefill recovery stuck at d=1");
            }
        }
        // Mixed traffic where d=1 stays cleanly timed while every upward d=3 probe is contaminated by prompt rows
        {
            common_dspark_depth c;
            c.reset(7, 1);
            const std::vector<llama_seq_id> m = { 0 };
            double now = 1000.0;
            int32_t d = c.begin_round(m, 20000, 7, now);
            for (int r = 0; r < 120; ++r) {
                c.observe_verify(verify_rows(m, d), false);
                c.observe_accept(0, d, d, 0, false, false);
                now += d == 1 ? 30.0 : d == 3 ? 69.0 : 90.0;
                d = c.begin_round(m, 20000, 7, now);
            }
            if (c.rungs[c.cur_rung] != 1) return fail("contaminated-probe test did not settle at d=1");
            for (int r = 0; r < 300; ++r) {
                auto rows = verify_rows(m, d);
                if (d >= 3) {
                    rows.push_back(99);
                }
                c.observe_verify(rows, false);
                c.observe_accept(0, d, d, d >= 3 ? d : 0, false, false);
                now += d == 1 ? 30.0 : 300.0;
                d = c.begin_round(m, 20000, 7, now);
            }
            if (c.rungs[c.cur_rung] < 3) {
                return fail("cleanly-timed incumbent blocked upward promotion when upward probes were mixed");
            }
        }
        // Mixed n-gram + DSpark traffic where server pads DSpark d=3 probe to 8 rows (with extra pad hit)
        {
            // Direct unit check on the production verified-row accounting helper
            common_dspark_depth v;
            v.reset(7, 1);
            v.observe_accept_verified(0, /*drafted=*/ 3, /*checked=*/ 3, /*verified_rows=*/ 8, /*verify_passes=*/ 1, /*n_accepted=*/ 4, false);
            v.flush_ema();
            if (std::abs(v.rung_weight[1] - 1.0) > 1e-9 || std::abs(v.rung_delivered[1] - 4.0) > 1e-9) {
                return fail("observe_accept_verified did not record exact 4.0 yield for server-padded d=3 probe");
            }
            // Shortened verify (drafted 7, only 4 rows = 3 draft rows verified): must not record d=7 yield
            v.observe_accept_verified(0, /*drafted=*/ 7, /*checked=*/ 7, /*verified_rows=*/ 4, /*verify_passes=*/ 1, /*n_accepted=*/ 3, false);
            v.flush_ema();
            if (v.rung_weight[3] != 0.0) {
                return fail("observe_accept_verified recorded bogus d=7 yield on shortened verification");
            }

            common_dspark_depth c;
            c.reset(7, 1);
            const std::vector<llama_seq_id> m = { 0 };
            double now = 1000.0;
            int32_t d = c.begin_round(m, 20000, 7, now);
            for (int r = 0; r < 120; ++r) {
                c.observe_verify(verify_rows(m, d), false);
                c.observe_accept_verified(0, d, d, d + 1, 1, 0, false);
                now += d == 1 ? 30.0 : d == 3 ? 69.0 : 90.0;
                d = c.begin_round(m, 20000, 7, now);
            }
            if (c.rungs[c.cur_rung] != 1) return fail("padded-probe test did not settle at d=1");
            for (int r = 0; r < 300; ++r) {
                if (d >= 3) {
                    // slot 0 padded to 8 rows alongside slot 1 (7-tok n-gram); server reports 4 accepted (3 real + 1 pad)
                    std::vector<llama_seq_id> rows;
                    rows.insert(rows.end(), 8, 0);
                    rows.insert(rows.end(), 8, 1);
                    c.observe_verify(rows, false);
                    c.observe_accept_verified(0, d, d, 8, 1, d + 1, false);
                    now += 90.0;
                } else {
                    c.observe_verify(verify_rows(m, d), false);
                    c.observe_accept_verified(0, d, d, d + 1, 1, 0, false);
                    now += 30.0;
                }
                d = c.begin_round(m, 20000, 7, now);
            }
            if (c.rungs[c.cur_rung] < 3) {
                return fail("padded DSpark probe failed to record yield and promote d=3");
            }
            if (c.rung_expected_tokens(1) > 4.01) {
                return fail("padded DSpark probe inflated d=3 expected tokens past real proposal count");
            }
        }
    }

    // 3-of-4 mixed traffic with clean upward probes: sparse probe yield must accumulate and hold d=3 without oscillating
    for (int32_t d3_acc : { 3, 2 }) {
        common_dspark_depth c;
        c.reset(7, 1);
        const std::vector<llama_seq_id> m = { 0 };
        double now = 1000.0;
        int32_t d = c.begin_round(m, 20000, 7, now);
        for (int r = 0; r < 120; ++r) {
            c.observe_verify(verify_rows(m, d), false);
            c.observe_accept(0, d, d, 0, false, false);
            now += d == 1 ? 30.0 : d == 3 ? 69.0 : 90.0;
            d = c.begin_round(m, 20000, 7, now);
        }
        if (c.rungs[c.cur_rung] != 1) return fail("3-of-4 mixed test did not settle at d=1");
        bool promoted = false;
        for (int r = 0; r < 800; ++r) {
            auto rows = verify_rows(m, d);
            const bool clean = (d >= 3) || (r % 4 == 0);
            if (!clean) rows.push_back(99);
            c.observe_verify(rows, false);
            c.observe_accept(0, d, d, d >= 3 ? d3_acc : 0, false, false);
            now += clean ? (d == 1 ? 30.0 : d == 3 ? 69.0 : 90.0) : 300.0;
            d = c.begin_round(m, 20000, 7, now);
            if (c.rungs[c.cur_rung] == 3) {
                promoted = true;
            } else if (promoted) {
                return fail("3-of-4 mixed trimmed-block changed rung after settling at d=3");
            }
        }
        if (!promoted || c.rungs[c.cur_rung] != 3) {
            return fail("3-of-4 mixed trimmed-block probes failed to promote d=3");
        }
        // Then make d=5 deliver 6 tokens/90ms (+53% over d=3's 3/69ms) under clean traffic: must promote d=5
        if (d3_acc == 2) {
            for (int r = 0; r < 600; ++r) {
                c.observe_verify(verify_rows(m, d), false);
                const int32_t acc = d == 5 ? 5 : d == 3 ? 2 : 0;
                c.observe_accept(0, d, d, acc, false, false);
                now += d == 1 ? 30.0 : d == 3 ? 69.0 : d == 5 ? 90.0 : 120.0;
                d = c.begin_round(m, 20000, 7, now);
            }
            if (c.rungs[c.cur_rung] != 5) {
                return fail("d=3 -> d=5 trimmed-block 6-tok/90ms transition failed to promote d=5");
            }
        }
    }

    // Replay, output-limit truncation (n_checked == 0), and shortened-verify (reservation retry) must not corrupt EMA
    {
        common_dspark_depth c;
        c.reset(7, 1);
        const float h0_before = c.hits[0];
        const float t0_before = c.trials[0];
        const float h3_before = c.hits[3];
        const float t3_before = c.trials[3];
        c.observe_accept(0, 7, 7, 1, true, false);  // replay reporting 1 accepted
        c.observe_accept(0, 7, 0, 0, false, false); // output limit n_remaining == 1 (0 checked)
        c.flush_ema();
        if (c.hits[0] != h0_before || c.trials[0] != t0_before || c.rung_weight[3] != 0.0) {
            return fail("replay or zero-checked output limit corrupted EMA");
        }
        // Shortened verify (drafted 7, only 3 verified and all 3 matched): no pos-3 miss and no d=7 rung yield sample
        c.observe_accept(0, 7, 3, 3, false, false);
        c.flush_ema();
        if (c.rung_weight[3] != 0.0 || std::abs((c.hits[3] / c.trials[3]) - (h3_before / t3_before)) > 1e-6f) {
            return fail("shortened verify recorded bogus pos-3 miss or d=7 yield sample");
        }
    }

    // 5% hysteresis prevents switching on small (< 5%) differences
    {
        common_dspark_depth c;
        c.reset(7, 1);
        const std::vector<llama_seq_id> m = { 0 };
        // Seed identical acceptance at every position (always accept all)
        // E(5) = 6, E(7) = 8 -> ratio 8/6 = 1.3333; give T(5)=30, T(7)=40.8 -> TPS(5)=0.200, TPS(7)=0.196 (+2% < 5%)
        double now = 1000.0;
        int32_t d = c.begin_round(m, 20000, 7, now);
        for (int r = 0; r < 120; ++r) {
            c.observe_verify(verify_rows(m, d), false);
            c.observe_accept(0, d, d, d, false, false);
            const double dt = d == 7 ? 40.8 : d == 5 ? 30.0 : d == 3 ? 25.0 : 20.0;
            now += dt;
            d = c.begin_round(m, 20000, 7, now);
        }
        if (c.rungs[c.cur_rung] != 7) return fail("hysteresis failed to hold rung on 2% margin");
    }

    return true;
}

int main(int argc, char ** argv) {
    common_init();
    common_log_set_verbosity_thold(LOG_LEVEL_WARN);
    llama_log_set(log_errors, nullptr);
    llama_backend_init();

    bool ok = true;
    try {
        if (argc == 3 && strcmp(argv[1], "--packed-device") == 0) {
            ggml_backend_load_all();
            std::vector<ggml_backend_dev_t> devices;
            for (const auto & name : string_split(argv[2], ",")) {
                auto device = ggml_backend_dev_by_name(name.c_str());
                if (!device) { throw std::runtime_error("unknown packed candidates device " + name); }
                devices.push_back(device);
            }
            ok = test_packed_candidates(devices);
            llama_backend_free();
            return ok ? 0 : 1;
        }
        if (argc == 3 && strcmp(argv[1], "--dp-device") == 0) {
            ggml_backend_load_all();
            std::vector<ggml_backend_dev_t> devices;
            for (const auto & name : string_split(argv[2], ",")) {
                auto device = ggml_backend_dev_by_name(name.c_str());
                if (!device) { throw std::runtime_error("unknown DP device " + name); }
                devices.push_back(device);
            }
            if (devices.empty()) { throw std::runtime_error("DP devices are empty"); }
            {
                std::vector<ggml_backend_dev_t> ranks;
                for (size_t i = 0; i < 4; ++i) { ranks.push_back(devices[i % devices.size()]); }
                ok = test_dp_uniform_width(ranks) && ok;
                ok = test_dp_output_limit(ranks) && ok;
            }
            for (size_t count : {2u, 4u}) {
                std::vector<ggml_backend_dev_t> ranks;
                for (size_t i = 0; i < count; ++i) { ranks.push_back(devices[i % devices.size()]); }
                for (const bool q8 : {false, true}) { ok = test_dp(ranks, q8) && ok; }
            }
            llama_backend_free();
            return ok ? 0 : 1;
        }
        const std::string requested = argc == 3 && strcmp(argv[1], "--test") == 0 ? argv[2] : "";
        if (argc != 1 && requested.empty()) { throw std::runtime_error("usage: test-speculative-mtp [--dp-device CPU|CUDA0,CUDA1,... | --packed-device CPU|CUDA0,CUDA1,... | --test NAME]"); }
        // These model histories assert the fixed-cost policy; synthetic tests cover measured service costs.
        set_env("LLAMA_MTP_TIMING_LEGACY", "1");
        auto model = glm_model(1234);
        const std::pair<const char *, std::function<bool(llama_model *)>> tests[] = {
            { "coupled", test_coupled },
            { "sampler-reserve", test_sampler_reserve },
            { "sampler-graphs", test_sampler_graphs },
            { "sampler-reorder", test_sampler_reorder },
            { "prepared-weights", test_prepared_weights },
            { "graph-shapes", test_graph_shapes },
            { "candidates", test_output_candidates },
            { "packed-candidates", [](llama_model *) { return test_packed_candidates(); } },
            { "service-timing", test_service_timing },
            { "dspark-adaptive", test_dspark_adaptive },
            { "timed-driver", test_timed_driver },
            { "baseline",  test_baseline  },
            { "adaptive",  test_adaptive  },
            { "replay",    test_replay    },
            { "histories", test_histories },
            { "n-min",     test_n_min     },
            { "kept-row",  test_kept_row  },
            { "row-order", test_rows_in_batch_order },
            { "media",     test_media     },
            { "ubatch",    test_draft_ubatch },
            { "indexer",   test_draft_indexer_type },
            { "device-h",  test_device_h  },
            { "device-h-rows", test_device_h_rows },
        };
        bool ran = false;
        for (const auto & t : tests) {
            if (!requested.empty() && requested != t.first) { continue; }
            ran = true;
            const bool pass = t.second(model.get());
            printf("%-10s %s\n", t.first, pass ? "OK" : "FAIL");
            ok = ok && pass;
        }
        if (!ran) { throw std::runtime_error("unknown test " + requested); }
    } catch (const std::exception & err) {
        fprintf(stderr, "error: %s\n", err.what());
        ok = false;
    }
    llama_backend_free();
    return ok ? 0 : 1;
}
