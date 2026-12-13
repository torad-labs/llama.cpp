#pragma once

#include "server-context.h"
#include <atomic>
#include <thread>
#include "server-chat.h"
#include "server-common.h"
#include "server-route-model.h"
#include "server-http.h"
#include "server-known-prompt.h"
#include "server-step-plan.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-realtime.h"

#include "build-info.h"
#include "common.h"
#include "decode-trace.h"
#include "ggml-ledger.h"
#include "fit.h"
#include "llama.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "src/llama-step-future.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <array>
#include <map>
#include <cstddef>
#include <cinttypes>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <filesystem>
#include <future>
#include <random>
#include <utility>
#include <tuple>
#include <fstream>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <condition_variable>
#include <numeric>
#include <cctype>
#include <cmath>

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

struct target_step_rows {
    llama_host_output_lease output;
    std::vector<int32_t> packed;
    std::map<int32_t, std::vector<float>> adjusted_logits;

    void index(int32_t n_batch_rows) {
        if (!output.valid()) {
            return;
        }
        packed.assign(n_batch_rows, -1);
        for (uint32_t i = 0; i < output.n_rows(); ++i) {
            const auto * row = output.row_meta(i);
            if (row && row->batch_idx >= 0 && row->batch_idx < n_batch_rows) {
                packed[row->batch_idx] = i;
            }
        }
    }

    int32_t at(int32_t batch_row) const {
        return batch_row >= 0 && batch_row < (int32_t) packed.size() ? packed[batch_row] : -1;
    }

    llama_sampling_row sample(int32_t batch_row) const {
        llama_sampling_row row{};
        row.token = LLAMA_TOKEN_NULL;
        const int32_t i = at(batch_row);
        if (i >= 0) {
            if (!output.read_sampling_row(i, row)) {
                throw std::runtime_error("step sampling row is unavailable");
            }
        }
        const auto it = adjusted_logits.find(batch_row);
        if (it != adjusted_logits.end()) {
            row.logits = it->second.data();
        }
        return row;
    }

    const float * logits(int32_t batch_row) const {
        const auto row = sample(batch_row);
        return row.sampled_logits ? row.sampled_logits : row.logits;
    }

    const float * embedding(int32_t batch_row) const {
        const int32_t i = at(batch_row);
        return i >= 0 ? output.aux_row(LLAMA_STEP_AUX_EMBD, i) : nullptr;
    }
};

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target

enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for parent slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
};

struct server_slot; // forward declaration


struct server_batch {
    common_batch view; // the rendered sub-batch [off, off + n_tokens), see render()

    std::vector<server_batch_row> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    void init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd);

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt);

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt);

    bool has_embd() const;

    void clear();

    int32_t size() const;

    // remove the entries after the first n
    void truncate(int32_t n);

    void set_output(int32_t idx, bool output);

    void set_decision_order(int32_t idx, int32_t order);

    void set_decision_group(int32_t idx, int32_t group);

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void render(int32_t off, int32_t n_tokens);
};

// The state buffers context checkpoints are copied into, for every slot: those of dropped checkpoints, and new ones a
// thread of its own maps and zeroes before they are needed. A new buffer costs its page faults and zeroing, and a
// dropped one its unmapping, with every slot waiting: on four RTX PRO 6000 with GLM-5.3 Flash, 146 MiB a checkpoint,
// 81.7 ms into a new buffer and 18.6 ms into a used one (Nov 12, 2026). A slot's own spare covered a checkpoint that

class checkpoint_buffers {
public:
    // n_keep: the pairs kept ready at most
    explicit checkpoint_buffers(size_t n_keep) : n_keep(n_keep), worker([this]() { run(); }) {}

    ~checkpoint_buffers() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv.notify_all();
        worker.join();
    }

    // a dropped checkpoint's buffers: kept for the next checkpoint while there is room, freed by the worker otherwise
    void give(common_state_data & tgt, common_state_data & dft);

    // buffers for a new checkpoint, which resizes them to its state: false when none is kept, and the checkpoint
    // allocates its own
    bool take(common_state_data & tgt, common_state_data & dft);

    // the sizes of the checkpoint just made: the worker fills the pool with buffers of these
    void made(size_t n_tgt, size_t n_dft);

private:
    using pair = std::pair<common_state_data, common_state_data>;

    void run();

    const size_t n_keep;

    std::mutex              mutex;
    std::condition_variable cv;
    std::vector<pair>       kept;
    std::vector<pair>       dropped;
    size_t                  size_tgt = 0;
    size_t                  size_dft = 0;
    bool                    stop     = false;

    std::thread worker; // last: it uses every member above
};

// LLAMA_SPEC_PROMPT_COPY_LEGACY=1: every draft round copies the prompt's text tokens for the drafters, even when the

inline bool spec_prompt_copy_legacy() {
    static const bool legacy = ggml_env_switch("LLAMA_SPEC_PROMPT_COPY_LEGACY");
    return legacy;
}

// LLAMA_SPEC_PAD_LEGACY=1: each slot verifies only its own draft, so a step whose drafts differ in length is split
// into several forward passes
inline bool pad_drafts_legacy() {
    static const bool legacy = ggml_env_switch("LLAMA_SPEC_PAD_LEGACY");
    return legacy;
}

// LLAMA_PROMPT_SHARE_LEGACY=1: a step's prompt tokens are shared among the reading slots rounded up, so the first
// slots served read one token more than the rest
inline bool prompt_share_legacy() {
    static const bool legacy = ggml_env_switch("LLAMA_PROMPT_SHARE_LEGACY");
    return legacy;
}

// LLAMA_SLOT_PREFIX_COPY=1: requests reuse a shared prefix from an idle or active slot instead of reading it again.
// KV cells are shared and recurrent state is copied, only with --kv-unified.
inline bool slot_prefix_copy() {
    static const bool copy = ggml_env_switch("LLAMA_SLOT_PREFIX_COPY");
    return copy;
}

// LLAMA_SAMPLE_THREADS: the most threads that sample a step's rows on the CPU side by side
inline int sample_threads_max() {
    static const int n = (int) ggml_env_int("LLAMA_SAMPLE_THREADS");
    return n;
}

// LLAMA_SLOT_VICTIM_LRU_LEGACY=1: the idle slot whose conversation is cut for a request is the least recently used one, whatever it holds
inline bool slot_victim_lru_legacy() {
    static const bool legacy = ggml_env_switch("LLAMA_SLOT_VICTIM_LRU_LEGACY");
    return legacy;
}

// LLAMA_SLOT_VICTIM_IDLE_LEGACY=1: an idle slot's cost is its tokens over the seconds it has been idle, as before the measured chance of a return
inline bool slot_victim_idle_legacy() {
    static const bool legacy = ggml_env_switch("LLAMA_SLOT_VICTIM_IDLE_LEGACY");
    return legacy;
}

// LLAMA_SLOT_VICTIM_RETURN_S: the seconds of idleness that halve the part of a conversation's chance of a return that fades with its time away (90 when unset)
inline double slot_victim_return_s() {
    static const double seconds = ggml_env_float("LLAMA_SLOT_VICTIM_RETURN_S");
    return seconds;
}


struct server_slot {
    int id;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    common_memory mem;

    // multimodal
    mtmd_context * mctx = nullptr;
    mtmd::batch_ptr mbatch = nullptr;

    struct tts_ctx {
        mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        llama_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = LLAMA_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;

    // speculative decoding
    common_speculative * spec = nullptr; // the context's, once init ran

    llama_tokens spec_draft;

    // the draft's distribution of each token in spec_draft, for rejection; empty for a drafter that gives none. Either
    // empty or one entry a token of spec_draft: change the draft's length through spec_draft_cut and spec_draft_pad
    std::vector<std::vector<llama_token_data>> spec_draft_q;
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;
    common_prompt_checkpoint spec_ckpt;
    struct replay_result {
        llama_tokens tokens;
        std::vector<completion_token_output> probs;
        size_t n_real;
    };
    std::optional<replay_result> spec_replay;
    size_t spec_n_real = 0; // the drafter's tokens at the front of spec_draft; any after them are pads
    std::mt19937 spec_synth_rng;

    // the state buffers of a context checkpoint the slot dropped, which its next checkpoint takes: a state copied into
    // buffers of its size lands in pages already mapped, where a new buffer's pages are faulted in and zeroed first
    common_state_data ckpt_spare_tgt;
    common_state_data ckpt_spare_dft;

    // the server's buffers for context checkpoints; null: the slot keeps the spare above, as before there was a pool
    checkpoint_buffers * ckpt_buffers = nullptr;

    // the spare rows of the context from which a thread still copies checkpoints of this slot (create_checkpoint with
    // LLAMA_RS_STAGE_ROWS). A checkpoint's bytes are not read, copied or freed before checkpoints_wait(): whatever
    // restores a checkpoint, clones or clears the prompt, or drops a checkpoint calls it first
    mutable std::vector<int32_t> ckpt_staged;

    void checkpoints_wait() const;

    // before a checkpoint is dropped: its buffers go to the server's pool, or become the slot's spare unless it has one
    void checkpoint_spare(const std::shared_ptr<const common_prompt_checkpoint> & ptr);

    // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // What cutting this idle slot's conversation is expected to cost: the tokens it has to bring back if it returns (a restore from RAM or a second read, both by the token),
    // times the chance that it returns. The chance is the share of conversations idle that long that took another turn in a deployment's records
    // (#238, 1,867 turns: 0.97 at 1 s, 0.89 at 10 s, 0.67 at 60 s, 0.34 at 5 min, 0.15 at 30 min), fitted as 0.17 + 0.83 / (1 + idle / 90 s):
    // a part that fades with the time away and a part that does not. LLAMA_SLOT_VICTIM_IDLE_LEGACY=1: the tokens over the seconds idle,
    // a second at least, which takes the chance as 1 / idle: 300 times lower at 5 min than at 1 s, where those records have it 3 times lower.
    double victim_cost(int64_t t_now) const;

    // This idle slot is reused before the other one: the lower cost, and between equal costs the one idle for longer. The least recently used one with LLAMA_SLOT_VICTIM_LRU_LEGACY=1.
    bool is_victim_before(const server_slot & other, int64_t t_now) const;

    // generation props
    int32_t n_ctx   = 0;  // context size per slot
    int32_t n_keep  = 0;
    int32_t i_batch = -1;

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;

    size_t last_nl_pos = 0;

    common_chat_input generated;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;
    llama_tokens pending_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;
    uint64_t prompt_revision = 0;
    server_prompt_cache_refusal idle_cache_refusal;
    int64_t t_idle_offload_retry = 0;
    std::shared_ptr<const server_prompt_cache_claim> offloaded_claim;
    bool prompt_from_ram = false;
    bool copied_prefix_for_pin = false;
    int32_t pin_fork = -1;
    bool pin_seed_waiting = false;

    // Copies inherit the same group. Trims may stop actual sharing before the group is cleared.
    mutable std::shared_ptr<llama_pos> prefix_share_group;

    server_prompt_cache_result prompt_save(server_prompt_cache & prompt_cache,
            const server_prompt_cache_state * protect = nullptr, bool allow_evict = true, bool async = false,
            server_prompt_cache_reason reason = server_prompt_cache_reason::exchange, server_prompt_cache_save * info = nullptr) const;

    bool prompt_load(server_prompt_cache & prompt_cache, const server_prompt_cache_state * selected, bool consume = true);

    // a thread of the context still copies this slot's rows: from a snapshot of the prompt cache restored into it (LLAMA_STATE_RESTORE_ASYNC=1) or to one saved from it (LLAMA_STATE_SAVE_ASYNC=1)
    bool copy_pending() const;

    void copy_wait() const;

    void prompt_clear();

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // where the current prompt forks from the one previously cached in the slot, when the prefix up to it
    // has to be re-processed; a checkpoint is placed there [--checkpoint-every] (-1 = none)
    int32_t n_fork = -1;

    // An independent request waits for this task's live prefix, never for a reused slot ID alone.
    struct {
        int slot = -1;
        int task = -1;
        size_t n_tokens = 0;
        uint64_t pin = 0;
    } prefix_source;

    // the task's prompt has its checkpoint near the end (pre_decode)
    bool checkpoint_near_end = false;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    // the sampler chain, or smpl_top_k, is attached to the context and the decode draws this slot's tokens, or takes each
    // row's top k, on the backend
    bool backend_sampler = false;

    // the chain's top-k alone, taken on the backend for the chain drawing on the CPU (see launch_slot_with_task)
    llama_sampler_ptr smpl_top_k;

    // the context gives this slot's rows as the candidates its chain reads (llama_set_seq_candidates)
    bool cand_rows = false;
    bool cand_temp_sample = false;
    bool cand_skip = false; // compact greedy rows with this slot's skip list, refreshed before each decode

    llama_token sampled; // in speculative mode, this is the last accepted token

    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows
    std::deque<int64_t> audio_commit_rows; // end row of each non-final commit not yet completed

    // realtime conversation, see SERVER_TASK_TYPE_REALTIME
    std::unique_ptr<server_realtime_slot> rt;

    server_slot_stats stats;

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;

    void reset();

    // a lazy grammar that just triggered or a reasoning budget that turned to forcing constrains the next token: the
    // backend draws it without that constraint, so the slot samples on the CPU chain from here to the end of the task
    void release_backend_sampler_if_constrained();

    void init_sampler() const;

    bool need_embd() const;

    bool can_split() const;

    bool can_batch_with(server_slot & other_slot) const;

    // returns -1 if the generation is limitless
    int32_t n_remaining() const;

    bool has_budget() const;

    bool is_processing() const;

    bool can_speculate() const;

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    // a coupled chain (LLAMA_SPEC_COUPLED) drafts the token its own noise draws, not a sample of the draft's q: it is
    // verified by sample-and-match (common_speculative_sample_and_accept)
    bool use_spec_rejection() const;

    void add_token(const completion_token_output & token);

    // n_generating sequences generate in this batch, each given n_per_slot rows past its next token
    int get_n_draft_max(int32_t n_generating, int32_t n_per_slot) const;

    // keeps the draft's first n tokens and their distributions
    void spec_draft_cut(size_t n);

    // pads the draft to n tokens with pad, proposed with certainty: rejection keeps a pad with probability p(pad) and
    // else draws from p without it, so the token is a sample of p either way
    void spec_draft_pad(size_t n, llama_token pad);

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any.
    // n_draft_rows > 0 pads a shorter draft with copies of its last token up to that many draft rows, so every slot of
    // the step brings the same row count and the step stays one forward pass; a pad is verified like a draft token,
    // so it lands only where the target samples that same token.
    void handle_last_sampled_token(server_batch & batch, size_t n_draft_rows = 0);

    void release();

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop);

    void print_timings_tg();

    void print_timings_pp() const;

    void print_timings() const;

    json to_json(bool only_metrics = false, int32_t pending_rows = 0) const;

    void copy_memory_to(server_slot & other) const;

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const;

    void copy_state_to(server_slot & other) const;
};

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// returns 0 on success


common_speculative_output_limits server_output_limits(const common_params & params);
std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        const llama_vocab * vocab,
        const std::vector<llama_sampling_row> & rows,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng);
int encode_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx);
int process_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx, size_t & n_tokens_out);
bool add_mtmd_chunk(const server_slot & slot, const mtmd_input_chunk * chunk, const float * embd, server_batch & batch);

struct server_context_impl : server_route_model {
    friend struct server_context;
    friend struct server_routes;

public:
    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    // logit lens: the decode thread only copies the rows it wants written (one memcpy per row);
    // the top-k over the vocabulary, the JSON and the file append run on this worker, so the
    // lens never costs the head more than that copy. A full queue drops the line and says so:
    // the head's instrumentation must never stall the head.
    // training-pull detector: what the decode thread saw for one sampled token, before the sampler:
    // the served argmax's write profile over the pull layers, whether the prompt states its text,
    // and the decision. Shape scalars are annotation for calibration; the fire rule is the text test.
    struct pull_rec {
        bool  fired      = false;
        int   argmax     = -1;
        float p          = -1.0f; // served probability of the argmax; computed only for a candidate
        bool  in_source  = false; // the argmax's text occurs in the prompt
        bool  content    = false; // a digit, or three or more letters, and not a control token
        int   first_attn = -1;    // first pull layer whose token mixing wrote >= 1 logit for the argmax
        int   first_ffn  = -1;    // first pull layer whose FFN did
        float max_share  = 0.0f;  // largest single write over the sum of positive writes
        float ffn_share  = 0.0f;  // FFN's part of the sum of positive writes
        std::vector<std::pair<int, float>> attn; // (layer, write for the argmax) per pull layer
        std::vector<std::pair<int, float>> ffn;
        int   tok_after  = -1;    // served argmax after surgery (== argmax unless surgery fired)
        float p_after    = -1.0f;
    };
    struct pull_src {
        int task = -1;
        std::string text;                   // the prompt, detokenized
        std::unordered_set<llama_token> ids; // the prompt's token ids, for the surgery bias
    };

    struct lens_job {
        int slot;
        int task;
        int pos;
        int n_gen;
        llama_token tok;
        std::vector<float> served;            // the served logit row, or empty
        std::vector<std::vector<float>> rows; // one row per lens layer, or empty when the batch carried no lens
        std::vector<std::vector<float>> chan; // with --lens-channels: per lens layer its prev, attn, ffn rows (k*3 + c), else empty
        bool has_pull = false;                // the detector ran on this token
        pull_rec pull;
    };
    static constexpr size_t LENS_QUEUE_MAX = 64;
    std::thread lens_thread;
    std::mutex lens_mutex;
    std::condition_variable lens_cv;
    std::deque<lens_job> lens_queue;
    bool lens_stop = false;
    size_t lens_dropped = 0;
    std::vector<int32_t>              pull_k;    // lens entry of each pull layer

    // the candidates a row the context gives for the slots that read theirs so (launch_slot_with_task)
    int32_t cand_k = 0;
    static constexpr int32_t cand_k_max = 1024;
    // the skip list width of compact greedy rows: the largest bound a slot has needed (llama_set_output_skip)
    int32_t skip_k = 0;
    std::unordered_map<int, pull_rec> pull_recs; // batch index -> record, for the current decode only
    std::unordered_map<int, pull_src> pull_srcs; // slot id -> its current task's prompt

    ~server_context_impl() {
        if (lens_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lock(lens_mutex);
                lens_stop = true;
            }
            lens_cv.notify_all();
            lens_thread.join();
        }
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    server_batch batch;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_speculative_ptr spec;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // n_swa for server_prompt::get_reuse(): 0 with a recurrent state, which holds one position only
    int32_t n_swa_reuse;

    // slots / clients
    std::vector<server_slot> slots;
    size_t prompt_cursor = 0;
    server_prompt_scheduler prompt_scheduler;
    server_prompt_budget prompt_budget;

    int trace = 0;        // env: LLAMA_TRACE
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    std::unordered_set<int> pool_stalled_tasks;
    server_known_prompt_batch prepared_prompts;
    std::unordered_set<int> step_cancellations;
    int32_t awaiting_target_from = -1;

    std::unique_ptr<server_prompt_cache> prompt_cache;
    uint64_t prompt_cache_epoch = 0;
    int32_t idle_offload_slot = -1;
    int64_t t_idle_offload_next = 0;
    static constexpr int64_t idle_offload_tick_us = 50000;
    static constexpr int64_t idle_offload_retry_us = 30000000;
    // slots that recently finished saving or released and can wake deferred tasks
    std::deque<int> ready_wake_slots;
    int ready_wake_slot = -1;
    int ready_wake_task_id = -1;
    std::unordered_set<int> ready_wake_tried;

    // LLAMA_PROMPT_CACHE_DIR: a directory of these models' own in it, where a stop leaves the prompt cache and the next start takes it from
    std::string prompt_cache_dir;
    uint64_t    prompt_cache_id = 0;

    // the slots' buffers for context checkpoints (null without checkpoints)
    std::unique_ptr<checkpoint_buffers> ckpt_buffers;

    server_metrics metrics;

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    json json_ui_settings = json::object();

    // Necessary similarity of prompt for slot selection
    float slot_prompt_similarity = 0.0f;

    // the slot the last get_available_slot() gave a copy of another slot's prompt, or -1 [LLAMA_SLOT_PREFIX_COPY]
    int id_slot_copied = -1;

    // LLAMA_SLOT_PREFIX_COPY=1 on a unified cache: two slots can hold the same cells, so no slot's positions are shifted
    bool prefix_copy() const {
        return slot_prefix_copy() && params_base.kv_unified;
    }

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    int64_t t_last_load_progress_ms = 0;

    void destroy();

    static void id_mix(uint64_t & id, const void * data, size_t size);

    // a model as it is loaded, and 16 windows of the file it was loaded from: two files of one shape with other weights differ
    static void id_mix_model(uint64_t & id, const llama_model * model, const std::string & path);

    template <typename T>
    static void id_mix_value(uint64_t & id, const T & value) {
        id_mix(id, &value, sizeof(value));
    }

    static void id_mix_text(uint64_t & id, const char * text, size_t size);

    // What a snapshot of the prompt cache is a state of, as one number: the models, and the settings that decide what a
    // context computes from them and how it keeps it. A file a stop wrote is taken by a start with the same number, so
    // a start with another model, adapter, override, cache type or context size begins with no session, as before.
    uint64_t models_id();

    // LLAMA_PROMPT_CACHE_DIR, when the loop has ended: every session goes to the prompt cache, the least recently used
    // first so that the cache's limits leave out the oldest, and the cache to files (server_prompt_cache::store)
    void store_prompt_cache();

    void handle_sleeping_state(bool new_state);

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data);

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params);

    // unlike load_model(), this is only called once during initialization
    bool init();

    server_slot * get_slot_by_id(int id_slot);

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id);

    // A sequence the memory dropped because it could not vouch for its state (llama_memory_seq_lost): an idle slot is
    // emptied, so its conversation comes back from the prompt cache or is read again. A slot at work is left to the
    // decode, which fails with its batch (llama_decode's -4)
    void drop_lost_slots();

    bool is_slot_saving(int32_t id_slot) const;

    bool is_slot_ready(int id_slot);

    bool is_slot_already_saved(const server_slot & slot) const;

    void clear_ready_wake_slot();

    bool advance_ready_wake();

    void wake_deferred_for_slot(int id_slot);

    bool wait_for_save(server_task & task, int32_t slot_id, server_prompt_cache_result result) const;

    void wake_deferred_from_prompt_cache();

    void on_slot_launched(int id_slot);

    server_slot * get_available_slot(server_task & task, bool & saved_prompt);

    void copy_active_prefix(server_slot & source, server_slot & recipient, size_t n_reuse);

    struct prompt_resume {
        int32_t n_past;
        llama_pos pos_next;
        const common_prompt_checkpoint * checkpoint;
    };

    prompt_resume plan_prompt_resume(const server_slot & slot, int32_t n_past, llama_pos pos_min, llama_pos pos_next) const;

    static int32_t prompt_eval_start(int32_t n_past, int32_t n_input);

    void share_active_prefix(server_slot & recipient, bool saved_prompt);

    void resume_prefix_waiters();

    bool prefix_pins_enabled() const;

    server_prompt_cache_result save_prefix_pin(server_slot & slot);

    void reply_prefix_pin(int task_id, json data);

    void finish_runtime_pin(server_slot & slot, server_prompt_cache_result result);

    bool idle_offload_enabled() const;

    bool slot_has_prefix_waiter(const server_slot & slot) const;

    bool slot_has_active_sharer(const server_slot & slot) const;

    bool finish_slot_offload(server_slot & slot, const server_prompt_cache_save & info);

    bool offload_slot(server_slot & slot, server_prompt_cache_reason reason, const server_prompt_cache_state * protect = nullptr);

    void update_idle_offload();

    bool try_clear_idle_slots(const server_prompt_cache_state * protect = nullptr);

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const;

    // per-request lora if given, otherwise the global config
    std::vector<common_adapter_lora_info> get_task_lora(const server_task & task) const;

    bool launch_slot_with_task(server_slot & slot, server_task && task);

    bool process_token(completion_token_output & result, server_slot & slot);

    // logit lens: the top entries of one n_vocab logit row as {id, piece, p}. Three linear passes
    // (max, softmax denominator, a bounded top-k insertion) — no vocabulary-sized index array,
    // no sort; runs on the lens worker, never on the decode thread.
    json lens_top(const float * logits, int n_vocab, int top, bool prob = true) const;

    /** a token's piece from the immutable vocabulary (safe off the decode thread) */
    std::string llama_token_to_piece_str(llama_token id) const;

    /** the lens worker: pops jobs, ranks the rows, appends the lines */
    void lens_worker();

    // a token piece is bytes, not always a whole UTF-8 string (byte-level BPE): a piece that is
    // not valid UTF-8 (a fragment of a multi-byte character) is written as "bytes" instead
    static json lens_piece(const std::string & raw);

    // logit lens: one JSONL line per generated token, in the slot's own file, from the same
    // batch row the served token was sampled from (idx). "served" is the head's actual logit
    // row, so the last layer's lens can be checked against it in the file itself.
    /** one lens line for the token `tok` sampled from output row `idx`, at sequence position `pos`:
     *  the decode thread copies the rows and hands them to the lens worker */
    static float pull_softmax_p(const float * logits, int n, int tok);

    static bool pull_is_content(const std::string & piece);

    // training-pull detector: on the decode thread, after the decode and before the sampler, on the
    // served logits of batch index idx. Surgery changes a private copy of the row.
    void pull_eval(target_step_rows & rows, const server_slot & slot, int idx);

    void lens_write(const target_step_rows & rows, const server_slot & slot, llama_token tok, int idx, int pos);

    void populate_token_probs(const target_step_rows & rows, const server_slot & slot, completion_token_output & result,
            bool post_sampling, bool special, int idx) const;

    void reject_pool_pressure(server_slot & slot);

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER);

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER);

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0);

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false);

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final);

    void send_final_response(server_slot & slot);

    void send_embedding(const target_step_rows & rows, const server_slot & slot, const common_batch & batch);

    void send_decision(const target_step_rows & rows, const server_slot & slot, const common_batch & batch, int32_t i_batch);

    void send_rerank(const target_step_rows & rows, const server_slot & slot, const common_batch & batch);

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task);

    // idle slots that lose the least by being reused: empty slots first, then already-cached slots while saving, then lowest victim cost
    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot);

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task);

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    // pinned: placed on request [--checkpoint-every], exempt from the min-step thinning below
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max, bool pinned = false);

    // checkpoints are appended to the slot save file, after the llama state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read);

    template <typename Buf>
    static bool ckpt_read_buf(std::ifstream & ifs, Buf & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // check the size against the bytes left in the file before allocating, the size field may be corrupted
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
    }

    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written);

    template <typename Buf>
    static void ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // returns false if the appendix could not be written completely
    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, const server_prompt & prompt, size_t & n_written) const;

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const;

    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the llama state payload holds the target context only
    static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

    template <typename DraftBytes>
    bool append_slot_draft(const std::string & filepath, const server_slot & slot,
            const DraftBytes & data_dft, const std::vector<uint8_t> & data_spec, size_t & n_written) const {
        n_written = 0;
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write_buf(ofs, data_dft,  n_written);
        ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const;

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const;

    static size_t save_parked_slot_payload(const std::string & filepath, const std::vector<char> & packed,
            const server_state_bytes & state);

    void save_slot_file(const server_task & task, const server_slot & slot, const server_prompt_cache_state * parked = nullptr);

    void preempt_prefix_prefill(const server_task & task);

    static server_prompt_frontier queued_prompt_key(const server_task & task);

    static server_prompt_frontier bound_prompt_key(const server_slot & slot);

    static bool has_known_text_prompt(const server_task & task);

    void prepare_arriving_prompt(const server_task & task);

    void prepare_bound_prompt(const server_slot & slot);

    void prepare_independent_prompts();

    // Returns false to decline the task until the current decode is done.
    bool process_single_task(server_task && task, bool is_yielding);

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback);

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback);

    void abort_all_slots(const std::string & reason);

    // Cells a request may still take for its generated tokens, held back from admissions on a unified pool
    // [--kv-unified-growth-reserve]: the rest of n_predict, at most the reserve. A request that named no limit
    // (n_predict -1, a live transcription) reserves one row: reserving its whole context would let one such
    // request hold the pool against every other, and the breaker ends it by length rather than by an error.
    int64_t growth_reserve(const server_slot & slot) const;

    // An error ends a whole HTTP response. It may be sent only to a request that has streamed nothing and shares
    // its response with no other task: every task after a request's first (its later prompts, its n_cmpl children)
    // and any task with a generating sibling is held or ended by length instead.
    // An error may be sent to a request only when it cannot cut text already delivered. A response that is one
    // object (anything not streaming, and every embedding, rerank or decision) takes an error in place of itself,
    // so it always may. A streaming completion may not once it has sent a token, nor once any task of the same
    // response has (the flag outlives the slot that sent it), and a response made of several tasks may not at
    // all: a sibling can send its first token at any moment. Those are held, or ended by length.
    bool can_fail(const server_slot & slot) const;

    // the waiter cannot start until the slot it waits for has run: a child of its parent's task, or a request
    // taking a copy of another slot's prefix
    static bool waits_for(const server_slot & waiter, const server_slot & slot);

    // the newest admitting slot, or the newest stalled generator: one that has streamed no text before one that has
    server_slot * newest_slot(bool admitting);

    server_slot * untried_generator();

    // Keep decoded rows and remap the output indices of the remaining rows.
    void prune_batch(int32_t off, llama_seq_id hold = -1);

    void hold_generation(server_slot & slot, int32_t off);

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    // Group independent ready splittable text prompt chunks by (width, output layout) while preserving
    // first-appearance group order and within-group fair order.
    void group_prompt_chunks(int32_t off_start, int32_t off_end);

    server_decode_plan plan_target_step(int32_t off, int32_t n_max) const;

    void render_target_step(const server_decode_plan & plan);

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot);

    bool update_slots();

    bool execute_batch(uint64_t trace_id);

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots();

    void process_tts_slots();

    void prepare_slot_contexts();

    struct generation_round {
        std::vector<server_slot *> slots;
        int32_t n_generating = 0;
        int32_t n_draft_per_slot = 0;
    };

    generation_round select_generators();

    void prepare_slot_draft(server_slot & slot, const generation_round & round, std::vector<server_slot *> & drafting);

    void checkpoint_slot_draft(server_slot & slot);

    int32_t append_generators(uint64_t trace_id);

    void pre_decode(uint64_t trace_id);

    void append_prompts(const server_prompt_plan & plan, uint64_t trace_id);

    void append_prompt_round(const server_prompt_plan & plan, std::vector<server_slot *> & prompting, bool & add_ok, uint64_t trace_id);

    bool begin_slot_prompt(server_slot & slot, const server_known_prompt * known_prompt,
            int32_t n_batch, int32_t n_ubatch, uint64_t trace_id);

    void append_slot_prompt(server_slot & slot, int32_t n_fill, int32_t n_generated, bool & add_ok, uint64_t trace_id);

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    bool use_mixed_batch() const;

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(server_slot & slot);

    void fail_batch(int32_t off, int32_t n_tokens, int ret, bool only_lost = true);

    // Discard unissued rows from cancelled tenants without changing the remaining row order.
    void retire_cancelled_requests(int32_t next_row);

    bool cancelled_during_step(const server_slot & slot) const;

    void yield_target_step(int32_t off, std::function<void()> work);

    // returns 0 = success; non-zero = backend status code (refused_before_issue distinguishes pre-issue refusal from post-issue error)
    // throws std::runtime_error on fatal step transport or configuration failure
    int execute_target_step(const server_decode_plan & plan, uint64_t trace_id, bool & refused_before_issue);

    void finish_child_prompts(int32_t off, int32_t n_tokens);

    // Each compact greedy slot's rows return the raw logits of every ID its chain can change in this decode: the bias
    // IDs, the penalty window, and the draft, which joins the window row by row as verify accepts it.
    void set_greedy_skip_lists();

    struct cpu_sample_result {
        llama_token token = LLAMA_TOKEN_NULL;
        std::exception_ptr error;
    };

    std::vector<cpu_sample_result> sample_cpu_batch(const target_step_rows & rows, int32_t off, int32_t n_batch_tokens, uint64_t trace_id);

    struct spec_verify_result {
        bool                     done = false;
        std::vector<llama_token> accepted;
        std::exception_ptr       error;
    };

    // the recurrent snapshots are only guaranteed for batches of up to n_rs_seq + 1 tokens, so a longer draft uses its checkpoint
    bool spec_uses_ckpt_tgt(size_t n_draft) const;

    struct spec_verify_batch {
        int n_threads = 0;
        std::vector<int32_t> ids;
        std::vector<common_speculative_verify> seqs;
        std::vector<spec_verify_result> results;
    };

    spec_verify_batch prepare_verify_batch(int32_t off, int32_t n_batch_tokens);

    void ledger_verify_rows(int32_t off, int32_t n_batch_tokens);

    void verify_cpu_batch(spec_verify_batch & verify, const target_step_rows & rows, int32_t off, uint64_t trace_id);

    void consume_target_step(target_step_rows & rows, int32_t n_batch_tokens, int32_t off, uint64_t trace_id);

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model
    int n_ctx_slot() const;

    server_response_reader get_response_reader();

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode();

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens);

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt();

    void metrics_post_decode(int32_t off, int32_t n_tokens);

    void metrics_finish_decode(int32_t off, int32_t n_tokens, bool has_output);

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle();

    void metrics_on_prediction(const server_slot & slot);
};

