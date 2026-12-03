#include "server-context.h"
#include <atomic>
#include <thread>
#include "base64.hpp"
#include "server-chat.h"
#include "server-common.h"
#include "server-decision.h"
#include "server-http.h"
#include "server-known-prompt.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-realtime.h"
#include "server-schema.h"
#include "server-stream.h"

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
#include "base64.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <map>
#include <cstddef>
#include <cinttypes>
#include <charconv>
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
#include <thread>
#include <mutex>
#include <deque>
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

constexpr int HTTP_POLLING_SECONDS = 1;

static common_speculative_output_limits server_output_limits(const common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    auto result = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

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
static std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        const llama_vocab * vocab,
        const std::vector<llama_sampling_row> & rows,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng) {
    GGML_ASSERT(rows.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<llama_token> result;
    result.reserve(rows.size());

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, vocab, rows[i]);
        const bool accept = dist(rng) < synth_probs[i];
        if (accept && !llama_vocab_is_eog(vocab, draft[i])) {
            // Synthetic draft tokens do not advance grammar or reasoning state.
            common_sampler_accept(smpl, draft[i], false);
            result.push_back(draft[i]);
            continue;
        }

        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const llama_token id = common_sampler_sample(smpl, vocab, rows[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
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

    struct token {
        int32_t id_slot;
        llama_token token;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t decision_order = 0;
        int32_t decision_group = 0;
        int32_t i_embd = -1; // row in embd, -1 if this is a token
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    void init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        view = common_batch(ctx);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
        return true;
    }

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool has_embd() const {
        return !embd.empty();
    }

    void clear() {
        tokens.clear();
        embd.clear();
        view.clear();
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= size());
        for (int32_t i = n; i < size(); i++) {
            if (tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
                break;
            }
        }
        tokens.resize(n);
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_decision_order(int32_t idx, int32_t order) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].decision_order = order;
    }

    void set_decision_group(int32_t idx, int32_t group) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].decision_group = group;
    }

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void render(int32_t off, int32_t n_tokens) {
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), t.id_slot, t.output);
            } else {
                view.add(t.token, t.pos[0], t.id_slot, t.output);
            }
            view.tokens.back().decision_order = t.decision_order;
            view.tokens.back().decision_group = t.decision_group;
        }
    }
};

// The state buffers context checkpoints are copied into, for every slot: those of dropped checkpoints, and new ones a
// thread of its own maps and zeroes before they are needed. A new buffer costs its page faults and zeroing, and a
// dropped one its unmapping, with every slot waiting: on four RTX PRO 6000 with GLM-5.3 Flash, 146 MiB a checkpoint,
// 81.7 ms into a new buffer and 18.6 ms into a used one (Nov 12, 2026). A slot's own spare covered a checkpoint that
// replaces one; a slot whose list still grows, or that dropped its whole list for a new conversation, had none.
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
    void give(common_state_data & tgt, common_state_data & dft) {
        if (tgt.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto & list = kept.size() < n_keep ? kept : dropped;
            list.emplace_back();
            list.back().first.swap(tgt);
            list.back().second.swap(dft);
        }
        cv.notify_one();
    }

    // buffers for a new checkpoint, which resizes them to its state: false when none is kept, and the checkpoint
    // allocates its own
    bool take(common_state_data & tgt, common_state_data & dft) {
        std::lock_guard<std::mutex> lock(mutex);
        if (kept.empty()) {
            return false;
        }
        tgt.swap(kept.back().first);
        dft.swap(kept.back().second);
        kept.pop_back();
        return true;
    }

    // the sizes of the checkpoint just made: the worker fills the pool with buffers of these
    void made(size_t n_tgt, size_t n_dft) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            size_tgt = n_tgt;
            size_dft = n_dft;
        }
        cv.notify_one();
    }

private:
    using pair = std::pair<common_state_data, common_state_data>;

    void run() {
        std::unique_lock<std::mutex> lock(mutex);
        while (true) {
            cv.wait(lock, [this]() { return stop || !dropped.empty() || (size_tgt > 0 && kept.size() < n_keep); });
            if (stop) {
                return;
            }
            std::vector<pair> freed;
            freed.swap(dropped);
            const bool   fill  = size_tgt > 0 && kept.size() < n_keep;
            const size_t n_tgt = size_tgt;
            const size_t n_dft = size_dft;
            lock.unlock();
            freed.clear();
            pair next;
            if (fill) {
                // zeroed: every page is mapped here (common_state_data leaves new bytes as they are)
                next.first.resize(n_tgt);
                next.second.resize(n_dft);
                std::fill(next.first.begin(), next.first.end(), 0);
                std::fill(next.second.begin(), next.second.end(), 0);
            }
            lock.lock();
            if (fill) {
                // the pool may have been filled meanwhile: a pair it has no room for is freed by the next round, unlocked
                auto & list = kept.size() < n_keep ? kept : dropped;
                list.push_back(std::move(next));
            }
        }
    }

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
// slot's list is text only
static bool spec_prompt_copy_legacy() {
    static const bool legacy = ggml_env_switch("LLAMA_SPEC_PROMPT_COPY_LEGACY");
    return legacy;
}

// LLAMA_SPEC_PAD_LEGACY=1: each slot verifies only its own draft, so a step whose drafts differ in length is split
// into several forward passes
static bool pad_drafts_legacy() {
    static const bool legacy = ggml_env_switch("LLAMA_SPEC_PAD_LEGACY");
    return legacy;
}

// LLAMA_PROMPT_SHARE_LEGACY=1: a step's prompt tokens are shared among the reading slots rounded up, so the first
// slots served read one token more than the rest
static bool prompt_share_legacy() {
    static const bool legacy = ggml_env_switch("LLAMA_PROMPT_SHARE_LEGACY");
    return legacy;
}

// LLAMA_SLOT_PREFIX_COPY=1: requests reuse a shared prefix from an idle or active slot instead of reading it again.
// KV cells are shared and recurrent state is copied, only with --kv-unified.
static bool slot_prefix_copy() {
    static const bool copy = ggml_env_switch("LLAMA_SLOT_PREFIX_COPY");
    return copy;
}

// LLAMA_SAMPLE_THREADS: the most threads that sample a step's rows on the CPU side by side
static int sample_threads_max() {
    static const int n = (int) ggml_env_int("LLAMA_SAMPLE_THREADS");
    return n;
}

// LLAMA_SLOT_VICTIM_LRU_LEGACY=1: the idle slot whose conversation is cut for a request is the least recently used one, whatever it holds
static bool slot_victim_lru_legacy() {
    static const bool legacy = ggml_env_switch("LLAMA_SLOT_VICTIM_LRU_LEGACY");
    return legacy;
}

// LLAMA_SLOT_VICTIM_IDLE_LEGACY=1: an idle slot's cost is its tokens over the seconds it has been idle, as before the measured chance of a return
static bool slot_victim_idle_legacy() {
    static const bool legacy = ggml_env_switch("LLAMA_SLOT_VICTIM_IDLE_LEGACY");
    return legacy;
}

// LLAMA_SLOT_VICTIM_RETURN_S: the seconds of idleness that halve the part of a conversation's chance of a return that fades with its time away (90 when unset)
static double slot_victim_return_s() {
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

    void checkpoints_wait() const {
        for (const int32_t row : ckpt_staged) {
            llama_state_staged_wait(ctx_tgt, row);
        }
        ckpt_staged.clear();
    }

    // before a checkpoint is dropped: its buffers go to the server's pool, or become the slot's spare unless it has one
    void checkpoint_spare(const std::shared_ptr<const common_prompt_checkpoint> & ptr) {
        checkpoints_wait();
        // a checkpoint the prompt cache or a clone of the prompt still shares keeps its bytes
        if (!ptr || ptr.use_count() != 1) {
            return;
        }
        auto & ckpt = const_cast<common_prompt_checkpoint &>(*ptr);
        if (ckpt_buffers) {
            ckpt_buffers->give(ckpt.data_tgt, ckpt.data_dft);
            return;
        }
        if (!ckpt_spare_tgt.empty()) {
            return;
        }
        ckpt_spare_tgt.swap(ckpt.data_tgt);
        ckpt_spare_dft.swap(ckpt.data_dft);
    }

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
    double victim_cost(int64_t t_now) const {
        const double idle = std::max(0.0, (t_now - t_last_used) / 1e6);
        if (slot_victim_idle_legacy()) {
            return prompt.n_tokens() / std::max(1.0, idle);
        }
        return prompt.n_tokens() * (0.17 + 0.83 / (1.0 + idle / slot_victim_return_s()));
    }

    // This idle slot is reused before the other one: the lower cost, and between equal costs the one idle for longer. The least recently used one with LLAMA_SLOT_VICTIM_LRU_LEGACY=1.
    bool is_victim_before(const server_slot & other, int64_t t_now) const {
        if (!slot_victim_lru_legacy()) {
            const double cost       = victim_cost(t_now);
            const double cost_other = other.victim_cost(t_now);
            if (cost != cost_other) {
                return cost < cost_other;
            }
        }
        return t_last_used < other.t_last_used;
    }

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
            server_prompt_cache_reason reason = server_prompt_cache_reason::exchange, server_prompt_cache_save * info = nullptr) const {
        checkpoints_wait();
        return prompt_cache.save(prompt, ctx_tgt, ctx_dft, spec, id, protect, allow_evict, async, reason, info);
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_prompt_cache_state * selected, bool consume = true) {
        idle_cache_refusal = {};
        checkpoints_wait(); // the load drops the prompt's checkpoints
        if (selected) {
            prefix_share_group.reset();
        }
        const bool restored = prompt_cache.load(prompt, selected, ctx_tgt, ctx_dft, spec, id, consume, offloaded_claim.get());
        ++prompt_revision;
        prompt_from_ram = restored && selected;
        return restored;
    }

    // a thread of the context still copies this slot's rows: from a snapshot of the prompt cache restored into it (LLAMA_STATE_RESTORE_ASYNC=1) or to one saved from it (LLAMA_STATE_SAVE_ASYNC=1)
    bool copy_pending() const {
        return llama_state_seq_async_pending(ctx_tgt, id) || (ctx_dft && llama_state_seq_async_pending(ctx_dft, id));
    }

    void copy_wait() const {
        llama_state_seq_async_wait(ctx_tgt, id);
        if (ctx_dft) {
            llama_state_seq_async_wait(ctx_dft, id);
        }
    }

    void prompt_clear() {
        idle_cache_refusal = {};
        offloaded_claim.reset();
        prefix_share_group.reset();
        prompt_from_ram = false;
        copy_wait(); // the slot's cells still belong to a pending save or restore
        checkpoints_wait();
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        mem.seq_rm(id, -1, -1);
        common_speculative_set_state(spec, id, {}); // the cells a kept row belongs to are gone

        if (ckpt_buffers) {
            for (auto & ckpt : prompt.checkpoints) {
                checkpoint_spare(ckpt);
            }
        } else if (!prompt.checkpoints.empty()) {
            checkpoint_spare(prompt.checkpoints.back());
        }

        prompt.clear();
        ++prompt_revision;
    }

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

    void reset() {
        idle_cache_refusal = {};
        prefix_source = {};
        i_batch = -1;
        SLT_DBG(*this, "%s", "\n");

        spec_replay.reset();

        last_nl_pos    = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        if (can_speculate()) {
            spec_draft.clear();
            spec_draft_q.clear();
            spec_n_real = 0;
            spec_i_batch.clear();
            spec_ckpt.clear();
            common_speculative_end(spec, id);
        }
        generated_tokens.clear();
        pending_tokens.clear();
        generated_token_probs.clear();
        json_schema = json();

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_accepted_per_pos.clear();

        n_predict_max = -1;

        llama_set_sampler(ctx_tgt, id, nullptr);
        backend_sampler = false;
        smpl_top_k.reset();

        llama_set_seq_candidates(ctx_tgt, id, false);
        cand_rows = false;
        cand_temp_sample = false;
        cand_skip = false;

        // clear alora start
        alora_invocation_start = -1;
        copied_prefix_for_pin = false;
        pin_fork = -1;
        pin_seed_waiting = false;

        // clear multimodal state
        mbatch.reset();

        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        audio_commit_rows.clear();
        inp_embd.clear();
        rt.reset();
    }

    // a lazy grammar that just triggered or a reasoning budget that turned to forcing constrains the next token: the
    // backend draws it without that constraint, so the slot samples on the CPU chain from here to the end of the task
    void release_backend_sampler_if_constrained() {
        if (backend_sampler && !common_sampler_backend_passive(smpl.get())) {
            llama_set_sampler(ctx_tgt, id, nullptr);
            backend_sampler = false;
            smpl_top_k.reset();
            SLT_INF(*this, "%s", "grammar or reasoning budget constrains the next token, sampling on the CPU\n");
        }
        if (cand_rows && !common_sampler_backend_passive(smpl.get())) {
            llama_set_seq_candidates(ctx_tgt, id, false);
            cand_rows = false;
            cand_temp_sample = false;
            cand_skip = false;
            SLT_INF(*this, "%s", "grammar or reasoning budget constrains the next token, reading every logit\n");
        }
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        // the sampler's state depends on its last n_history text tokens only (common_sampler_n_history): the ones
        // before are not replayed, 245,760 accepts at the operator's depth
        int i0 = 0;
        const int32_t n_history = common_sampler_n_history(smpl.get());
        for (int n = 0, i = (int) prompt.tokens.size(); i > 0 && n < n_history; --i) {
            n += prompt.tokens[i - 1] != LLAMA_TOKEN_NULL;
            i0 = i - 1;
        }

        int n_text = 0;

        for (int i = i0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text replayed = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd();
    }

    bool can_split() const {
        GGML_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!llama_get_memory(ctx_tgt)) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = llama_pooling_type(ctx_tgt);
        if (pooling == LLAMA_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        // a joint decision head reads the whole batch
        if (!task->decision.order.empty() || !other_slot.task->decision.order.empty()) {
            return false;
        }

        // lfm3 d1 has no memory, its prompt is read as one flat ubatch and the short convs would mix the sequences
        // TODO: batch them along the sequence dimension, this needs ubatches of sequences with unequal lengths
        if (task->decision.no_batching || other_slot.task->decision.no_batching) {
            return false;
        }

        return task->type == other_slot.task->type
            && inp_embd.size() == other_slot.inp_embd.size()
            && are_lora_equal(lora, other_slot.lora);
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    // a coupled chain (LLAMA_SPEC_COUPLED) drafts the token its own noise draws, not a sample of the draft's q: it is
    // verified by sample-and-match (common_speculative_sample_and_accept)
    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f &&
            !(smpl && llama_sampler_chain_coupled(common_sampler_get(smpl.get())));
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    // n_generating sequences generate in this batch, each given n_per_slot rows past its next token
    int get_n_draft_max(int32_t n_generating, int32_t n_per_slot) const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        const int n_draft_max = common_speculative_draft_limit(
                ctx_tgt, n_generating, n_ctx - prompt.n_tokens() - 2, n_remaining(), n_per_slot);

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // keeps the draft's first n tokens and their distributions
    void spec_draft_cut(size_t n) {
        spec_draft.resize(std::min(n, spec_draft.size()));
        spec_draft_q.resize(std::min(n, spec_draft_q.size()));
    }

    // pads the draft to n tokens with pad, proposed with certainty: rejection keeps a pad with probability p(pad) and
    // else draws from p without it, so the token is a sample of p either way
    void spec_draft_pad(size_t n, llama_token pad) {
        if (!spec_draft_q.empty()) {
            spec_draft_q.resize(n, std::vector<llama_token_data>{ { pad, 0.0f, 1.0f } });
        }
        spec_draft.resize(n, pad);
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any.
    // n_draft_rows > 0 pads a shorter draft with copies of its last token up to that many draft rows, so every slot of
    // the step brings the same row count and the step stays one forward pass; a pad is verified like a draft token,
    // so it lands only where the target samples that same token.
    void handle_last_sampled_token(server_batch & batch, size_t n_draft_rows = 0) {
        const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx_tgt));
        if (!spec_draft.empty()) {
            const auto eog = std::find_if(spec_draft.begin(), spec_draft.end(), [&](llama_token token) {
                return llama_vocab_is_eog(vocab, token);
            });
            if (eog != spec_draft.end()) {
                // A sampled EOG carries proposal mass. Verify it, but never draw a bonus after accepting it.
                spec_draft_cut(eog - spec_draft.begin() + (spec_draft_q.empty() ? 0 : 1));
            }
        }

        spec_n_real = spec_draft.size();
        if (n_draft_rows > spec_draft.size() && can_speculate() && !spec_replay && inp_embd.empty()) {
            // Pad with a non-terminal token, including when the draft ended in EOG.
            llama_token pad = spec_draft.empty() ? sampled : spec_draft.back();
            if (llama_vocab_is_eog(vocab, pad)) {
                pad = 0;
                while (llama_vocab_is_eog(vocab, pad)) {
                    ++pad;
                }
            }
            spec_draft_pad(n_draft_rows, pad);
        }

        bool add_ok = true;
        // the audio stream has no token before the first step, track the position with a dummy token
        const llama_token tok_track = sampled == LLAMA_TOKEN_NULL ? 0 : sampled;
        if (spec_draft.empty() && !spec_replay) {
            // no speculative decoding
            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                GGML_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const llama_pos p = prompt.tokens.pos_next();
                    const llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, 0 };
                    add_ok &= batch.add_embd(id, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(id, sampled, prompt.tokens.pos_next(), true, false);
            }

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            add_ok &= batch.add(id, sampled, pos0++, true, false);
            for (auto token : spec_draft) {
                add_ok &= batch.add(this->id, token, pos0++, true, false);
            }
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        prompt.tokens.insert(spec_draft);
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used = ggml_time_us();
            t_idle_offload_retry = 0;
            prompt_from_ram = false;

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            // nor of the stateless slots - no task ever reuses it
            if (task->is_child() || task->is_stateless() || audio_stream || task->type == SERVER_TASK_TYPE_REALTIME) {
                prompt_clear();
            }

            // mtmd_helper always re-eval the whole prompt
            if (task->type == SERVER_TASK_TYPE_TTS) {
                prompt_clear();
            }

            callback_on_reset(*this);

            reset();

            callback_on_release(id);
        }
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            if (word.empty()) {
                continue;
            }

            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double t_prompt_total = stats.t_prompt_ms();

        if (t_prompt_total < 3000.0) {
            return;
        }

        const double n_prompt_second = stats.n_prompt_tps();
        const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                (int) stats.n_prompt_processed, f_progress, t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt_total = stats.t_prompt_ms();
        const double t_gen_total    = stats.t_gen_ms();

        const double t_prompt        = stats.t_prompt_per_token_ms();
        const double n_prompt_second = stats.n_prompt_tps();

        const double t_gen        = stats.t_gen_per_token_ms();
        const double n_gen_second = stats.n_gen_tps();

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        SLT_INF(*this,
                "  graph reallocs = %10d    / %5d        (same size) / (changed size)\n",
                llama_perf_context(ctx_tgt).n_reallocs_same, llama_perf_context(ctx_tgt).n_reallocs_diff);

        const int32_t n_draft_total       = stats.n_draft_tokens;
        const int32_t n_draft_accepted    = stats.n_draft_accepted;
        const int32_t n_draft_verif_steps = stats.n_draft_verif_steps;

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            SLT_TRC(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
        }

        common_speculative_print_stats(spec);
    }

    json to_json(bool only_metrics = false, int32_t pending_rows = 0) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size() - pending_rows;
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    void copy_memory_to(server_slot & other) const {
        mem.seq_rm(other.id, -1, -1);
        mem.seq_cp(id, other.id, -1, -1);
        const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), id);
        if (!prefix_share_group) {
            prefix_share_group = std::make_shared<llama_pos>(pos_max);
        } else {
            *prefix_share_group = std::max(*prefix_share_group, pos_max);
        }
        other.prefix_share_group = prefix_share_group;
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const {
        copy_memory_to(other);

        other.prompt = prompt.clone();
        ++other.prompt_revision;

        std::vector<uint8_t> spec_state;
        common_speculative_get_state(spec, id, spec_state);
        common_speculative_set_state(spec, other.id, spec_state);
    }

    void copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        copy_memory_to(other);

        other.i_batch = i_batch;

        const int64_t child_t_queued   = other.stats.t_queued;
        const int64_t child_t_launched = other.stats.t_launched;
        other.stats = stats;
        other.stats.t_queued   = child_t_queued;
        other.stats.t_launched = child_t_launched;

        // the clone copies this slot's checkpoints and drops the other's
        checkpoints_wait();
        other.checkpoints_wait();
        other.prompt = prompt.clone();
        ++other.prompt_revision;
        other.init_sampler();

        std::vector<uint8_t> spec_state;
        common_speculative_get_state(spec, id, spec_state);
        common_speculative_set_state(spec, other.id, spec_state);
    }
};

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// returns 0 on success
static int encode_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx) {
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);

    mbatch.reset(mtmd_batch_init(mctx));
    int32_t res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
    GGML_ASSERT(res == 0); // we should never have an empty batch

    // try batching as much as possible
    int n_added = 1;
    size_t idx_cur = idx;
    while (res == 0) {
        auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
        if (next_chunk == nullptr) {
            break;
        }
        res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
        n_added += (res == 0 ? 1 : 0);
        idx_cur = next_idx;
        SLT_DBG(slot, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
        // if res != 0, batch is full or chunk is not compatible -> this loop breaks
    }

    // TODO @ngxson : move this log line to debug when it become more stable
    SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

    res = mtmd_batch_encode(mbatch.get());
    if (res != 0) {
        SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
        return -1;
    }

    return 0;
}

// returns 0 on success
// caller need to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int process_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx, size_t & n_tokens_out) {
    GGML_ASSERT(slot.mctx);
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);
    int32_t res = 0;

    auto try_decode = [&]() -> int32_t {
        if (mbatch) {
            float * embd = mtmd_batch_get_output_embd(mbatch.get(), chunk.get());
            if (embd) {
                struct cb_data_t {
                    common_speculative * spec;
                    llama_context * ctx;
                } cb_data = { slot.spec, slot.ctx_tgt };

                static auto cb = [](const mtmd_helper_embd_batch * b, void * user_data) {
                    const auto * data = static_cast<cb_data_t *>(user_data);

                    common_batch batch(data->ctx);
                    for (int32_t i = 0; i < b->n_tokens; ++i) {
                        llama_pos pos[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
                        for (int32_t j = 0; j < b->n_pos; ++j) {
                            pos[j] = b->pos[j * b->n_tokens + i];
                        }
                        batch.add_embd({ b->embd + (size_t) i * b->n_embd, 1, (size_t) b->n_embd }, pos, b->seq_id, false);
                    }

                    return common_speculative_process(data->spec, batch) ? 0 : 1;
                };

                llama_pos new_n_past; // unused for now
                res = mtmd_helper_decode_image_chunk(
                    mctx,
                    slot.ctx_tgt,
                    chunk.get(),
                    embd,
                    slot.prompt.tokens.pos_next(),
                    slot.id,
                    llama_n_batch(slot.ctx_tgt),
                    &new_n_past,
                    cb,
                    &cb_data
                );
                if (res != 0) {
                    SLT_ERR(slot, "failed to decode mtmd chunk, idx = %zu, res = %d\n", idx, res);
                    return -1;
                }
                n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
                return 0; // success
            }
        }
        return 1; // (non-error) need to create & encode batch
    };

    // if the batch is already exist, try searching & encode
    res = try_decode();
    if (res == 0) {
        return 0;
    }
    if (res < 0) {
        // fatal error
        return res;
    }

    // otherwise, the batch is either uninitialized or is used up
    // we need to create & encode a new batch
    if (encode_mtmd_chunk(slot, mbatch, idx) != 0) {
        return -1;
    }

    return try_decode();
}

// add an encoded mtmd chunk to the batch of the text tokens, instead of decoding it on its own like process_mtmd_chunk()
// embd is the output of the encoder for this chunk
// returns false if the batch is full
static bool add_mtmd_chunk(const server_slot & slot, const mtmd_input_chunk * chunk, const float * embd, server_batch & batch) {
    // positions are the ones of mtmd_helper_decode_image_chunk()
    const auto * image    = mtmd_input_chunk_get_tokens_image(chunk);
    const bool   is_mrope = mtmd_decode_use_mrope(slot.mctx);
    const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
    const size_t n_embd   = batch.n_embd;
    const llama_pos pos_0 = slot.prompt.tokens.pos_next();

    for (size_t i = 0; i < n_tokens; i++) {
        const llama_pos p = pos_0 + (llama_pos) i;
        llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (is_mrope && image) {
            const mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(image, pos_0, i);
            pos[0] = rel.t;
            pos[1] = rel.y;
            pos[2] = rel.x;
            pos[3] = rel.z;
        }
        if (!batch.add_embd(slot.id, embd + i * n_embd, pos, slot.need_embd(), /* is_prompt */ true)) {
            return false;
        }
    }
    return true;
}

//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    mtmd_helper_cap mtmd_cap = {};
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    const llama_vocab * vocab = nullptr;

    // prompt of the "asr" chat template, for live ASR
    llama_tokens asr_prompt;

    bool has_cap_tts() const {
        return mtmd_cap.audio_gen;
    }

    bool has_cap_chat() const {
        return mtmd_cap.chat;
    }

    server_decision_context decision;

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

    server_metrics get_metrics() const {
        return metrics;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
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

    void destroy() {
        prepared_prompts.clear();
        // a restore or a save that still copies uses a snapshot of the cache and the contexts freed here
        if (prompt_cache) {
            prompt_cache->reap(/*wait =*/ true);
        }

        for (server_slot & slot : slots) {
            slot.checkpoints_wait(); // while the context they are copied from is there
            slot.spec = nullptr; // the slots outlive it: sleeping destroys and load_model builds both again
        }
        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;
    }

    static void id_mix(uint64_t & id, const void * data, size_t size) {
        const auto * ptr = static_cast<const uint8_t *>(data);
        for (size_t i = 0; i < size; i++) {
            id = (id ^ ptr[i]) * 0x100000001b3ull;
        }
    }

    // a model as it is loaded, and 16 windows of the file it was loaded from: two files of one shape with other weights differ
    static void id_mix_model(uint64_t & id, const llama_model * model, const std::string & path) {
        char desc[256] = {};
        llama_model_desc(model, desc, sizeof(desc));
        const uint64_t shape[2] = { llama_model_size(model), llama_model_n_params(model) };
        id_mix(id, desc, sizeof(desc));
        id_mix(id, shape, sizeof(shape));

        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) {
            return;
        }
        const uint64_t n_file   = file.tellg();
        const uint64_t n_window = 64 * 1024;
        id_mix(id, &n_file, sizeof(n_file));
        std::vector<char> window(n_window);
        for (uint64_t i = 0; i < 16; i++) {
            file.clear();
            file.seekg(n_file > n_window ? (n_file - n_window) / 15 * i : 0);
            file.read(window.data(), window.size());
            id_mix(id, window.data(), file.gcount());
        }
    }

    template <typename T>
    static void id_mix_value(uint64_t & id, const T & value) {
        id_mix(id, &value, sizeof(value));
    }

    static void id_mix_text(uint64_t & id, const char * text, size_t size) {
        id_mix_value(id, (uint64_t) size);
        id_mix(id, text, size);
    }

    // What a snapshot of the prompt cache is a state of, as one number: the models, and the settings that decide what a
    // context computes from them and how it keeps it. A file a stop wrote is taken by a start with the same number, so
    // a start with another model, adapter, override, cache type or context size begins with no session, as before.
    uint64_t models_id() {
        uint64_t id = 0xcbf29ce484222325ull;
        id_mix_model(id, model_tgt, params_base.model.path);
        if (model_dft != nullptr && model_dft != model_tgt) {
            id_mix_model(id, model_dft, common_base_params_to_speculative(params_base).model.path);
        }

        id_mix_value(id, (int64_t) llama_n_ctx(ctx_tgt));
        const float rope[] = { params_base.rope_freq_base, params_base.rope_freq_scale, params_base.yarn_ext_factor,
                               params_base.yarn_attn_factor, params_base.yarn_beta_fast, params_base.yarn_beta_slow };
        const int32_t kinds[] = { params_base.yarn_orig_ctx, (int32_t) params_base.rope_scaling_type, params_base.grp_attn_n,
                                  params_base.grp_attn_w, (int32_t) params_base.cache_type_k, (int32_t) params_base.cache_type_v,
                                  (int32_t) params_base.cache_type_s, (int32_t) params_base.cache_type_idx,
                                  params_base.control_vector_layer_start, params_base.control_vector_layer_end };
        id_mix(id, rope,  sizeof(rope));
        id_mix(id, kinds, sizeof(kinds));
        // the drafters: a snapshot holds the state of one (common_speculative_get_state), and a context keeps as many
        // recurrent states a sequence as the longest draft rolls back
        for (const auto type : params_base.speculative.types) {
            id_mix_value(id, (int32_t) type);
        }
        id_mix_value(id, (int32_t) params_base.speculative.draft.n_max);
        id_mix_value(id, (int32_t) params_base.speculative.n_rollback);
        id_mix_text(id, params_base.kv_mean_center_path.data(), params_base.kv_mean_center_path.size());
        for (const auto & kv : params_base.kv_overrides) {
            // by field: the bytes of the union a value does not use are whatever they were
            id_mix_text(id, kv.key, strnlen(kv.key, sizeof(kv.key)));
            id_mix_value(id, (int32_t) kv.tag);
            switch (kv.tag) {
                case LLAMA_KV_OVERRIDE_TYPE_INT:   id_mix_value(id, kv.val_i64);                                  break;
                case LLAMA_KV_OVERRIDE_TYPE_FLOAT: id_mix_value(id, kv.val_f64);                                  break;
                case LLAMA_KV_OVERRIDE_TYPE_BOOL:  id_mix_value(id, (int32_t) kv.val_bool);                       break;
                case LLAMA_KV_OVERRIDE_TYPE_STR:   id_mix_text(id, kv.val_str, strnlen(kv.val_str, sizeof(kv.val_str))); break;
            }
        }
        for (const auto & lora : params_base.lora_adapters) {
            id_mix_text(id, lora.path.data(), lora.path.size());
            id_mix_value(id, lora.scale);
        }
        for (const auto & vector : params_base.control_vectors) {
            id_mix_text(id, vector.fname.data(), vector.fname.size());
            id_mix_value(id, vector.strength);
        }
        return id;
    }

    // LLAMA_PROMPT_CACHE_DIR, when the loop has ended: every session goes to the prompt cache, the least recently used
    // first so that the cache's limits leave out the oldest, and the cache to files (server_prompt_cache::store)
    void store_prompt_cache() {
        if (!prompt_cache || prompt_cache_dir.empty()) {
            return;
        }
        const int64_t t_start = ggml_time_us();
        prompt_cache->reap(/*wait =*/ true);

        // a sleeping server has no contexts, and its slots nothing to save: the cache is stored as it is
        std::vector<server_slot *> order;
        for (server_slot & slot : slots) {
            if (!sleeping && ctx_tgt != nullptr) {
                order.push_back(&slot);
            }
        }
        std::stable_sort(order.begin(), order.end(), [](const server_slot * a, const server_slot * b) {
            return a->t_last_used < b->t_last_used;
        });
        for (server_slot * slot : order) {
            // a task the stop cut short ends as a cancelled one does: its slot keeps what was decoded
            const bool cut = slot->is_processing();
            slot->release();
            slot->copy_wait();
            if (slot->prompt.tokens.empty()) {
                continue;
            }
            const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot->id);
            if (pos_max + 1 != slot->prompt.tokens.pos_next()) {
                SLT_WRN(*slot, "not stored: its memory ends at position %d and its %d tokens at %d\n",
                        pos_max, slot->prompt.n_tokens(), slot->prompt.tokens.pos_next() - 1);
                continue;
            }
            const auto res = slot->prompt_save(*prompt_cache);
            SLT_INF(*slot, "stop: %d tokens to the prompt cache, %s%s\n", slot->prompt.n_tokens(),
                    server_prompt_cache_result_name(res), cut ? ", its task cut short" : "");
        }
        prompt_cache->store(prompt_cache_dir, prompt_cache_id);
        SRV_INF("sessions stored for the next start in %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        const bool is_resume = sleeping;

        params_base = params;
        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool spec_dspark = std::find(params_base.speculative.types.begin(),
                                           params_base.speculative.types.end(),
                                           COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != params_base.speculative.types.end();
        const bool spec_dflash = std::find(params_base.speculative.types.begin(),
                                           params_base.speculative.types.end(),
                                           COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != params_base.speculative.types.end();
        const bool has_spec = has_draft || spec_mtp;

        // the MTP head's options are read only where it drafts: without draft-mtp no draft context is built and the
        // server would serve as if they had been taken (a vocabulary file never opened, a window never applied)
        const auto & draft_opts = params_base.speculative.draft;
        if (!spec_mtp && (!draft_opts.mtp_vocab.empty() || draft_opts.mtp_swa > 0 || draft_opts.mtp_decode_only ||
                          draft_opts.mtp_window != common_params_speculative_draft{}.mtp_window || draft_opts.mtp_adaptive > 0.0f)) {
            SRV_ERR("%s", "--spec-draft-mtp-vocab, --spec-draft-mtp-swa, --spec-draft-mtp-decode-only, --spec-draft-mtp-window and "
                          "--spec-draft-mtp-adaptive need the MTP head drafting (--spec-type draft-mtp)\n");
            return false;
        }
        if (!spec_dspark && !spec_dflash && draft_opts.dspark_adaptive && !(has_draft && params_base.speculative.types.empty())) {
            SRV_ERR("%s", "--spec-draft-dspark-adaptive needs DSpark drafting (--spec-type draft-dspark)\n");
            return false;
        }

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.device           = params_base.mmproj_device;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = get_media_marker();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // the projector's header is read before the text model loads: a file this build cannot load (an unknown
        // projector type, a missing key) ends the start here and not after the whole text model has loaded, which
        // under a restart policy was paid on every attempt
        if (has_mmproj && !mtmd_check_header_from_file(mmproj_path.c_str(), mparams)) {
            SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
            return false;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = ggml_time_us();
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            mmproj_usage_t_us = ggml_time_us() - t_start;
        }

        // optionally fit mmproj memory usage
        // on resume params_base already holds the margin from the first load
        if (has_mmproj && params_base.fit_params && !is_resume) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        {
            common_scoped_env_defaults server_env_defaults;
            const auto model_paths = params_base.model.get_paths();
            if (!model_paths.empty() && common_gguf_is_inkling2(model_paths.front()) &&
                    params_base.lora_adapters.empty() && params_base.cb_eval == nullptr &&
                    !ggml_env_switch("LLAMA_INKLING2_EXPERT_SPLIT") &&
                    !ggml_env_switch("LLAMA_INKLING2_EXPERT_SPLIT_LEGACY")) {
                // Server never attaches new LoRA adapters after startup, so rotated banks are safe when no --lora is configured.
                server_env_defaults.push_default("LLAMA_INKLING2_EXPERT_LAYOUT", "rotated");
            }
            llama_init = common_init_from_params(params_base);
        }

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = llama_model_get_vocab(model_tgt);

        // logit lens (torad-labs fork): read the named layers through the head inside the served
        // graph; every generated token of every slot is written under lens_out, thinking included
        if (!params_base.lens_layers.empty()) {
            const int32_t n_layer = llama_model_n_layer(model_tgt);
            for (const int32_t il : params_base.lens_layers) {
                if (il < 0 || il >= n_layer) {
                    SRV_ERR("--lens-layers: layer %d is outside this model's 0..%d\n", il, n_layer - 1);
                    return false;
                }
            }
            llama_set_lens_layers(ctx_tgt, params_base.lens_layers.data(), (int32_t) params_base.lens_layers.size());
            if (params_base.lens_channels) {
                llama_set_lens_channels(ctx_tgt, true);
            }
            if (!params_base.pull_layers.empty()) {
                if (!params_base.lens_channels) {
                    SRV_ERR("%s", "--pull-layers needs --lens-channels: the detector reads the block's channels\n");
                    return false;
                }
                for (const int32_t il : params_base.pull_layers) {
                    int32_t k_found = -1;
                    for (int32_t k = 0; k < llama_n_lens_layers(ctx_tgt); ++k) {
                        if (llama_lens_layer(ctx_tgt, k) == il) {
                            k_found = k;
                            break;
                        }
                    }
                    if (k_found < 0) {
                        SRV_ERR("--pull-layers: layer %d is not a lens layer; add it to --lens-layers\n", il);
                        return false;
                    }
                    pull_k.push_back(k_found);
                }
                SRV_INF("training-pull detector on %zu layers, fires at p >= %.2f on a content token the prompt never states, action %s\n",
                        pull_k.size(), (double) params_base.pull_p, params_base.pull_action.c_str());
                if (params_base.sampling.backend_sampling) {
                    SRV_WRN("%s", "backend sampling (-bs) is off while the pull detector runs: it reads, and may edit, "
                                  "the served logits before the sampler, so every slot samples on the CPU\n");
                }
            }
            if (params_base.lens_out.empty()) {
                SRV_WRN("%s", "--lens-layers without --lens-out: the lens is computed and never written\n");
            } else {
                std::error_code ec;
                common_create_directories(params_base.lens_out, ec);
                if (ec) {
                    SRV_ERR("failed to create the lens directory '%s': %s\n", params_base.lens_out.c_str(), ec.message().c_str());
                    return false;
                }
            }
        }

        try {
            decision.init(model_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = llama_n_ctx(ctx_tgt);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    SRV_ERR("%s", "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;

                // a verify batch carries 1 + n_draft rows per slot; the lens holds 1 + n_rs_seq rows per
                // sequence (the draft length the context rolls back), so a longer draft would leave
                // every row of every verify batch NULL
                if (!params_base.lens_layers.empty()) {
                    const int n_draft_max = common_speculative_n_max(&params_base.speculative);
                    if (n_draft_max > (int) llama_n_rs_seq(ctx_tgt)) {
                        SRV_ERR("--lens-layers cannot be combined with this speculative config: it drafts up to %d tokens but the lens holds 1 + %u rows per slot\n",
                                n_draft_max, llama_n_rs_seq(ctx_tgt));
                        return false;
                    }
                }
            }

            load_progress_callback(1.0f, &load_progress_spec);
        }

        {
            constexpr uint32_t reference = 32768;
            const auto estimate = [=](const llama_context * ctx) -> std::string {
                if (!ctx) {
                    return "none";
                }
                llama_state_seq_size info;
                if (!llama_state_seq_size_info(ctx, &info)) {
                    return "unavailable";
                }
                const size_t swa = info.swa_bytes_per_cell * info.swa_window;
                const size_t hot = info.hot_bytes_per_pair * std::min(reference, info.hot_pairs_per_stream);
                const size_t swa_at_reference = info.swa_bytes_per_cell * std::min(reference, info.swa_window);
                const double effective = info.global_bytes_per_cell + (hot + swa_at_reference + info.fixed_bytes_per_seq) / double(reference);
                return string_format("global %zu B/cell, hot %zu B/pair (up to %u pairs), SWA %zu B/cell (%zu B for %u cells), fixed %zu B/seq, %.1f B/token",
                        info.global_bytes_per_cell, info.hot_bytes_per_pair, info.hot_pairs_per_stream,
                        info.swa_bytes_per_cell, swa, info.swa_window, info.fixed_bytes_per_seq, effective);
            };
            SRV_INF("host snapshot payload estimate at %u tokens (hot capacity bound): target [%s], draft [%s]\n",
                    reference, estimate(ctx_tgt).c_str(), estimate(ctx_dft).c_str());
        }

        if (has_mmproj) {
            if (callback_state) {
                callback_state(SERVER_STATE_LOADING, {{"stage", "mmproj_model"}});
            }

            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = llama_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch();
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                }
            }

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        mtmd_cap = mtmd_helper_get_capabilities(model_tgt, mctx);
        // the helper only knows about the built-in video decoder
        mtmd_cap.video = mtmd_cap.video || (mtmd_cap.vision && init_opt.video_params.decoder != nullptr);

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        // A copied prefix leaves two slots on the same cells, and a shift of one slot's positions moves the other's.
        if (prefix_copy()) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported with LLAMA_SLOT_PREFIX_COPY, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported with LLAMA_SLOT_PREFIX_COPY, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // the min position of a hybrid memory is the position of its recurrent state, not the start of the SWA window
        n_swa_reuse = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) ? 0 : n_swa;

        // Necessary similarity of prompt for slot selection
        slot_prompt_similarity = params_base.slot_prompt_similarity;

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        {
            // note: the capping itself is done in n_ctx_slot(), here we only report it
            const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
                std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;

            if (n_ctx_capped > n_ctx_train) {
                SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                        n_ctx_capped, n_ctx_train);
            }
        }

        slots.clear();

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
                params_base.n_parallel, n_ctx_slot(), params_base.kv_unified ? "true" : "false");

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        // one pair of checkpoint buffers a slot kept ready: a step in which every slot takes a checkpoint finds them
        ckpt_buffers.reset();
        if (params_base.n_ctx_checkpoints > 0) {
            ckpt_buffers = std::make_unique<checkpoint_buffers>(params_base.n_parallel);
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                if (params_base.speculative.has_synth() || params_base.speculative.draft.dspark_adaptive) {
                    return false;
                }
            }
        }

        if (ctx_dft) {
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        if (!spec && params_base.speculative.has_synth()) {
            SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }
        if (params_base.speculative.draft.dspark_adaptive && params_base.speculative.draft.n_max > 0 &&
                !common_speculative_dspark_adaptive(spec.get())) {
            SRV_ERR("%s", "--spec-draft-dspark-adaptive requires an active Inkling DSpark draft context\n");
            return false;
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id      = i;
            slot.ctx_tgt = ctx_tgt;
            slot.ctx_dft = ctx_dft;
            slot.mem.init(ctx_tgt, ctx_dft);
            slot.spec    = spec.get();
            slot.n_ctx   = n_ctx_slot();

            slot.ckpt_buffers = ckpt_buffers.get();

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            if (has_cap_tts()) {
                slot.tts.ctx.init(ctx_tgt, mctx);
                if (!slot.tts.is_supported()) {
                    SRV_ERR("%s", "the context cannot run the audio generation of this model\n");
                    return false;
                }
            }

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                wake_deferred_for_slot(id_slot);
            };

            slot.callback_on_reset = [this](const server_slot & slot) {
                prepared_prompts.cancel(slot.task->id);
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            slot.reset();
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel), n_embd);
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (decision.type != COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib    = 0;
            params_base.cache_idle_slots = false;
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            if (!is_resume || (!idle_offload_enabled() && !prefix_pins_enabled())) {
                auto new_cache = std::make_unique<server_prompt_cache>(
                    params_base.cache_ram_mib, n_ctx, params_base.kv_unified ? params_base.prefix_cache_pins : 0);
                if (prompt_cache) {
                    new_cache->stats = prompt_cache->stats;
                }
                prompt_cache = std::move(new_cache);
            }
            prompt_cache->set_context_epoch(++prompt_cache_epoch);
            idle_offload_slot = -1;
            const auto notify = [](void * queue) { static_cast<server_queue *>(queue)->notify_state_copy(); };
            llama_state_seq_async_set_notify(ctx_tgt, notify, &queue_tasks);
            if (ctx_dft) {
                llama_state_seq_async_set_notify(ctx_dft, notify, &queue_tasks);
            }

            // LLAMA_PROMPT_CACHE_DIR: where a stop leaves this cache (store_prompt_cache), in a directory of these
            // models' own. Waking from sleep is not a start.
            const char * dir = getenv("LLAMA_PROMPT_CACHE_DIR");
            if (dir != nullptr && dir[0] != '\0' && !is_resume) {
                prompt_cache_id = models_id();
                char name[32];
                snprintf(name, sizeof(name), "%016" PRIx64, prompt_cache_id);
                prompt_cache_dir = std::string(dir) + "/" + name;
            }
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
            if (getenv("LLAMA_PROMPT_CACHE_DIR") != nullptr) {
                SRV_WRN("%s", "LLAMA_PROMPT_CACHE_DIR is set and the prompt cache is disabled (--cache-ram 0): no session is kept across a stop\n");
            }
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        if (!params_base.model_alias.empty()) {
            // backward compat: use first alias as model name
            model_name = *params_base.model_alias.begin();
        } else if (!params_base.model.get_name().empty()) {
            model_name = params_base.model.get_name();
        } else {
            // fallback: derive model name from file name
            auto model_path = std::filesystem::path(params_base.model.path);
            model_name = model_path.filename().string();
        }

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // propagate new defaults back to caller
        params = params_base;

        if (!is_resume) {
            if (!init()) {
                return false;
            }
            // The sessions a stop left are snapshots of the cache from the start: each comes back to a slot as any
            // snapshot does, when its conversation does. A start that fails before here leaves the files for the next.
            if (prompt_cache && !prompt_cache_dir.empty()) {
                prompt_cache->open(prompt_cache_dir, prompt_cache_id, mctx != nullptr);
            }
            return true;
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        prepared_prompts.setup(slots.size());
        queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            return process_single_task(std::move(task), is_yielding);
        });
        queue_tasks.on_update_slots([this]() {
            return update_slots();
        });
        queue_tasks.on_can_sleep([this] {
            return !llama_state_seq_async_pending(ctx_tgt, -1) && !(ctx_dft && llama_state_seq_async_pending(ctx_dft, -1));
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        if (params_base.slot_idle_offload > 0 && !idle_offload_enabled()) {
            SRV_WRN("%s", "--slot-idle-offload requires --kv-unified and --cache-ram\n");
        }
        if (params_base.cache_idle_slots && !idle_offload_enabled()) {
            if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            try {
                asr_prompt = server_chat_get_asr_prompt(model_tgt);
            } catch (const std::exception & e) {
                SRV_ERR("%s: \"asr\" chat template error: %s\n", __func__, e.what());
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mtmd_cap.vision,
                /* allow_audio           */ mtmd_cap.audio,
                /* allow_video           */ mtmd_cap.video,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* media_allow_private   */ params_base.media_allow_private_urls,
                /* force_pure_content    */ params_base.force_pure_content_parser
            };

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                if (params_base.enable_reasoning == 0 && caps.at("reasoning_effort_none").get<bool>()) {
                    chat_params.chat_template_kwargs.emplace("enable_thinking", "false");
                }
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning").get<bool>();
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        return true;
    }

    server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around)
        id_slot = id_slot % slots.size();

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    // A sequence the memory dropped because it could not vouch for its state (llama_memory_seq_lost): an idle slot is
    // emptied, so its conversation comes back from the prompt cache or is read again. A slot at work is left to the
    // decode, which fails with its batch (llama_decode's -4)
    void drop_lost_slots() {
        for (server_slot & slot : slots) {
            if (slot.is_processing() || is_slot_saving(slot.id) || slot.copy_pending() || !llama_memory_seq_lost(llama_get_memory(ctx_tgt), slot.id)) {
                continue;
            }
            SLT_ERR(slot, "the memory dropped this slot's state (%d tokens): the slot starts empty\n", slot.prompt.n_tokens());
            slot.prompt_clear();
        }
    }

    bool is_slot_saving(int32_t id_slot) const {
        return id_slot == idle_offload_slot || (prompt_cache && prompt_cache->is_saving_slot(id_slot));
    }

    bool is_slot_ready(int id_slot) {
        const server_slot * s = get_slot_by_id(id_slot);
        return s && !s->is_processing() && !is_slot_saving(id_slot) && !s->copy_pending();
    }

    bool is_slot_already_saved(const server_slot & slot) const {
        if (!prompt_cache || slot.prompt.tokens.empty()) {
            return true;
        }
        const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
        return prompt_cache->is_cached(slot.prompt, pos_min, ctx_dft) ||
               prompt_cache->has_save_refusal(slot.id, slot.prompt.tokens.size());
    }

    void clear_ready_wake_slot() {
        ready_wake_slot = -1;
        ready_wake_task_id = -1;
        ready_wake_tried.clear();
    }

    bool advance_ready_wake() {
        if (ready_wake_task_id >= 0) {
            if (queue_tasks.has_pending_task(ready_wake_task_id)) {
                return true;
            }
            ready_wake_task_id = -1;
        }
        while (true) {
            if (ready_wake_slot < 0) {
                if (ready_wake_slots.empty()) {
                    return false;
                }
                ready_wake_slot = ready_wake_slots.front();
                ready_wake_slots.pop_front();
                ready_wake_tried.clear();
            }
            if (!is_slot_ready(ready_wake_slot)) {
                clear_ready_wake_slot();
                continue;
            }
            std::unordered_set<int> ready_slots;
            for (const auto & s : slots) {
                if (is_slot_ready(s.id)) {
                    ready_slots.insert(s.id);
                }
            }
            int popped_id = -1;
            if (queue_tasks.pop_deferred_task(ready_wake_slot, &ready_wake_tried, &popped_id, ready_slots.size(), &ready_slots)) {
                ready_wake_task_id = popped_id;
                ready_wake_tried.insert(popped_id);
                return true;
            }
            clear_ready_wake_slot();
        }
    }

    void wake_deferred_for_slot(int id_slot) {
        if (id_slot < 0 || queue_tasks.queue_tasks_deferred_size() == 0) {
            return;
        }
        if (ready_wake_slot != id_slot &&
                std::find(ready_wake_slots.begin(), ready_wake_slots.end(), id_slot) == ready_wake_slots.end()) {
            ready_wake_slots.push_back(id_slot);
        }
        if (ready_wake_slot < 0 || ready_wake_task_id < 0 || !queue_tasks.has_pending_task(ready_wake_task_id)) {
            advance_ready_wake();
        }
    }

    bool wait_for_save(server_task & task, int32_t slot_id, server_prompt_cache_result result) const {
        if (result == server_prompt_cache_result::saving) {
            task.wait_save = prompt_cache->saving_key(slot_id);
            GGML_ASSERT(task.wait_save);
            return true;
        }
        if (result == server_prompt_cache_result::busy) {
            task.wait_save_credit = true;
            return true;
        }
        return false;
    }

    void wake_deferred_from_prompt_cache() {
        if (!prompt_cache) {
            return;
        }
        const auto completed = prompt_cache->take_saved_slots();
        for (const auto & entry : completed) {
            if (entry.reason == server_prompt_cache_reason::idle && entry.id_slot == idle_offload_slot) {
                idle_offload_slot = -1;
                t_idle_offload_next = ggml_time_us() + idle_offload_tick_us;
                auto & slot = slots[entry.id_slot];
                if (!queue_tasks.has_task_for_slot(slot.id) && !slot_has_active_sharer(slot)) {
                    finish_slot_offload(slot, entry);
                }
            }
            if (entry.reason == server_prompt_cache_reason::pin) {
                auto & slot = slots[entry.id_slot];
                if (slot.task && slot.task->type == SERVER_TASK_TYPE_PREFIX_PIN_CREATE) {
                    finish_runtime_pin(slot, entry.result);
                }
            }
            queue_tasks.wake_deferred_save(entry.key);
            wake_deferred_for_slot(entry.id_slot);
        }
        for (const int32_t slot : prompt_cache->take_restored_slots()) {
            wake_deferred_for_slot(slot);
        }
    }

    void on_slot_launched(int id_slot) {
        if (ready_wake_slot == id_slot || (ready_wake_slot >= 0 && !is_slot_ready(ready_wake_slot))) {
            clear_ready_wake_slot();
        }
        if (ready_wake_slot < 0 && !ready_wake_slots.empty()) {
            advance_ready_wake();
            return;
        }
        // Let the next ready slot start progress.
        if (ready_wake_slot < 0 && prompt_cache &&
                queue_tasks.queue_tasks_deferred_size() > 0) {
            for (const auto & s : slots) {
                if (is_slot_ready(s.id)) {
                    wake_deferred_for_slot(s.id);
                    break;
                }
            }
        }
    }

    server_slot * get_available_slot(server_task & task, bool & saved_prompt) {
        server_slot * ret = nullptr;

        // before a slot is matched by what it holds
        drop_lost_slots();
        if (prompt_cache) {
            prompt_cache->reap(false);
            wake_deferred_from_prompt_cache();
        }

        bool update_cache = false;
        std::optional<size_t> resident_reuse;
        size_t best_saving_reuse = 0;
        std::optional<server_save_key> best_saving_key;
        // the idle slot an empty slot starts as a copy of, and the tokens the request reuses of it [LLAMA_SLOT_PREFIX_COPY]
        const server_slot * donor = nullptr;
        size_t donor_reuse = 0;
        const server_slot * pending_pin_source = nullptr;
        server_prompt_cache_state * resident_pin = nullptr;
        uint64_t waiting_pin = 0;
        size_t waiting_pin_tokens = 0;
        bool copy_overwrite = false;
        id_slot_copied = -1;
        // the adapters the task runs with: a state made with others is not reused for it
        const auto task_lora = get_task_lora(task);
        const bool named = task.id_slot != -1;

        // if a specific slot is requested, use it (still goes through cache update logic below)
        if (named) {
            ret = get_slot_by_id(task.id_slot);
            if (ret) {
                // a busy slot is returned untouched, the caller defers the task
                if (ret->is_processing()) {
                    return ret;
                }
                task.wait_save = prompt_cache ? prompt_cache->saving_key(ret->id) : std::nullopt;
                if (task.wait_save || ret->copy_pending()) {
                    return nullptr;
                }

                SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);

                // a slot with no tokens (an idle slot saved and cleared) keeps nothing, so its context can only come from the prompt cache
                update_cache = ret->prompt.tokens.empty();
            }
        }

        // find the slot that has at least n% prompt similarity
        if (slot_prompt_similarity != 0.0f) {
            float f_sim_best = 0;
            // the ready idle slots that hold a prompt, each with the tokens the request can reuse from it
            std::vector<std::pair<server_slot *, size_t>> held;
            bool has_empty = false;
            const server_slot * passed = nullptr;
            float f_sim_passed = 0;
            size_t reuse_passed = 0;

            for (server_slot & slot : slots) {
                if (named && slot.id != task.id_slot) {
                    continue;
                }

                // skip the slot if it is not available
                if (slot.is_processing()) {
                    SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing());
                    continue;
                }

                server_save_key key{};
                const auto * saving = prompt_cache ? prompt_cache->pending_snapshot(slot.id, &key) : nullptr;
                if (saving) {
                    const auto & prompt = saving->prompt;
                    const size_t reusable = lora_should_clear_cache(prompt.lora, task_lora) ? 0 :
                        server_prompt_cache::reusable_prefix(prompt, task.tokens, saving->pos_min, n_swa_reuse);
                    if (reusable > best_saving_reuse && 4 * reusable >= prompt.tokens.size()) {
                        best_saving_reuse = reusable;
                        best_saving_key = key;
                    }
                    continue;
                }
                if (slot.copy_pending()) {
                    continue;
                }

                const auto & tokens = slot.prompt.tokens;
                // skip the slot if it does not contains cached tokens
                if (tokens.empty()) {
                    has_empty = true;
                    SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                    continue;
                }

                // Rank resident slots by recoverable work, just like RAM
                // snapshots: recurrent/SWA rollback can shorten the raw LCP.
                const size_t lcp_len = tokens.get_common_prefix(task.tokens);
                // the launch would clear this slot, its state cannot be reused with another lora config
                const bool lora_clash = lora_should_clear_cache(slot.prompt.lora, task_lora);
                if (lora_clash) {
                    SLT_TRC(slot, "%s", " - nothing to reuse, other lora config\n");
                }
                const size_t reusable = lora_clash ? 0 : server_prompt_cache::reusable_prefix(slot.prompt, task.tokens,
                        llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id), n_swa_reuse, lcp_len);
                const float f_sim_cur = task.tokens.empty() ? 0.0f : float(reusable) / task.tokens.size();

                SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu, lcp=%zu) > %.3f\n",
                        f_sim_cur, reusable, task.tokens.size(), lcp_len, slot_prompt_similarity);

                held.emplace_back(&slot, reusable);
                if (f_sim_cur <= slot_prompt_similarity) {
                    continue;
                }

                // Separate branches only when copying preserves their prefix. Otherwise an edited prompt must keep the old reuse path.
                const bool split_branch = prefix_copy() && slot.prompt.n_tokens_input >= 0;
                if (named || (split_branch ? slot.prompt.is_continuation(lcp_len) : 2 * reusable >= tokens.size())) {
                    if (f_sim_cur > f_sim_best) {
                        f_sim_best = f_sim_cur;
                        resident_reuse = reusable;

                        ret = &slot;
                    }
                } else if (f_sim_cur > f_sim_passed) {
                    f_sim_passed = f_sim_cur;
                    reuse_passed = reusable;
                    passed = &slot;
                }
            }

            bool by_lru = false;
            if (ret == nullptr && has_empty) {
                // an empty slot is taken below: no conversation is saved and cut for a prefix
                if (passed) {
                    SLT_INF(*passed, "slot keeps its prompt, f_sim = %.3f, f_keep = %.3f: an empty slot is free\n",
                            f_sim_passed, f_sim_passed * task.tokens.size() / passed->prompt.tokens.size());
                    // the prefix was computed with the slot's adapters: it serves a request that runs with the same ones
                    if (prefix_copy() && are_lora_equal(passed->lora, task_lora)) {
                        donor = passed;
                        donor_reuse = reuse_passed;
                    }
                }
            } else if (ret == nullptr && !held.empty()) {
                // With no empty slot, prefer low rebuild cost. Without a separate copy donor, keep the near-best-prefix candidates.
                size_t reuse_best = 0;
                for (const auto & cur : held) {
                    reuse_best = std::max(reuse_best, cur.second);
                }
                if (prefix_copy() && task.type == SERVER_TASK_TYPE_COMPLETION && task.params.cache_prompt &&
                        !task.is_parent() && !task.is_child() && !task.is_stateless() && !task.tokens.has_media()) {
                    for (const auto & cur : held) {
                        if (cur.second > donor_reuse && !cur.first->prompt.tokens.has_media() &&
                                float(cur.second) / task.tokens.size() > slot_prompt_similarity &&
                                are_lora_equal(cur.first->lora, task_lora)) {
                            donor = cur.first;
                            donor_reuse = cur.second;
                        }
                    }
                }
                const size_t margin = task.tokens.size() / 4;
                const int64_t t_now = ggml_time_us();
                const bool save_busy = prompt_cache && prompt_cache->is_saving();
                bool best_cached = false;
                for (const auto & cur : held) {
                    // A separate donor keeps the reusable prefix, so the cheapest victim need not hold it.
                    if (!(donor || cur.second + margin >= reuse_best)) {
                        continue;
                    }
                    const bool cur_cached = save_busy && is_slot_already_saved(*cur.first);
                    if (ret == nullptr || (cur_cached != best_cached ? cur_cached : cur.first->is_victim_before(*ret, t_now))) {
                        ret = cur.first;
                        resident_reuse = cur.second;
                        best_cached = cur_cached;
                    }
                }
                if (donor && donor != ret) {
                    copy_overwrite = true;
                    update_cache = true;
                } else {
                    donor = nullptr;
                }
                f_sim_best = task.tokens.empty() ? 0.0f : float(*resident_reuse) / task.tokens.size();
                by_lru = true;
            }

            if (ret != nullptr && !ret->prompt.tokens.empty()) {
                const float f_keep = (f_sim_best*task.tokens.size()) / ret->prompt.tokens.size();

                if (by_lru && slot_victim_lru_legacy()) {
                    SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 ", f_sim = %.3f, f_keep = %.3f\n",
                            ret->prompt.n_tokens(), ret->t_last_used, f_sim_best, f_keep);
                } else if (by_lru) {
                    SLT_INF(*ret, "selected slot by cost, n_tokens = %d, idle = %.1f s, f_sim = %.3f, f_keep = %.3f\n",
                            ret->prompt.n_tokens(), (ggml_time_us() - ret->t_last_used) / 1e6, f_sim_best, f_keep);
                } else if (!named) {
                    SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                            f_sim_best, slot_prompt_similarity, f_keep);
                }

                // Save a displaced branch even when it shares most of this young conversation.
                if (f_keep < 0.5f || (!named && prefix_copy() && ret->prompt.n_tokens_input >= 0 &&
                        !ret->prompt.is_continuation(ret->prompt.tokens.get_common_prefix(task.tokens)))) {
                    update_cache = true;
                }
            }
        }

        // find an empty slot, or the one that has been least recently used
        if (ret == nullptr) {
            resident_reuse.reset();
            const auto free_slots = get_free_slots(1, -1);

            if (!free_slots.empty()) {
                ret = free_slots[0];

                SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt.n_tokens(), ret->t_last_used);

                update_cache = true;
            }
        }

        // A victim is saved before its prompt is replaced by the donor's. A better RAM snapshot still wins over the copy.
        if (donor && ret && (ret->prompt.tokens.empty() || copy_overwrite) && task.params.cache_prompt && !task.is_stateless() && !task.is_parent()) {
            resident_reuse = donor_reuse;
        } else {
            donor = nullptr;
        }

        // Lookup and preservation are separate decisions. Even an exact resident
        // prefix can be much shorter than a recoverable snapshot in RAM.
        // cache prompts only for the tasks that reuse them
        if (ret && prompt_cache && !task.is_stateless()) {
            const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), ret->id);
            auto * incoming = task.params.cache_prompt ?
                prompt_cache->find_best(ret->prompt, task.tokens, pos_min, n_swa_reuse, resident_reuse, &task_lora) : nullptr;
            if (!named && task.params.cache_prompt && best_saving_reuse > 0 && !task.tokens.empty()) {
                const size_t best_ready_reuse = incoming ?
                    server_prompt_cache::reusable_prefix(incoming->prompt, task.tokens, incoming->pos_min, n_swa_reuse) :
                    resident_reuse.value_or(0);
                const size_t margin = task.tokens.size() / 4;
                if (best_saving_reuse > best_ready_reuse + margin &&
                        float(best_saving_reuse) / task.tokens.size() > slot_prompt_similarity) {
                    SLT_TRC(*ret, "deferring task=%d for saving prefix (%zu vs ready %zu)\n",
                            task.id, best_saving_reuse, best_ready_reuse);
                    task.wait_save = best_saving_key;
                    return nullptr;
                }
            }
            if (incoming && incoming->pin_id && prefix_copy() && task.type == SERVER_TASK_TYPE_COMPLETION &&
                    !task.is_parent() && !task.is_child() && !lora_all_alora(task_lora)) {
                // A slot already holding the pin (including a restore in flight) is cheaper than another upload.
                const size_t n_pin = incoming->prompt.tokens.size();
                const server_slot * source = nullptr;
                size_t best = n_pin - 1;
                for (const auto & candidate : slots) {
                    if (&candidate == ret || is_slot_saving(candidate.id) || candidate.prompt.tokens.has_media() ||
                            !are_lora_equal(candidate.lora, task_lora) || candidate.alora_invocation_start >= 0 ||
                            candidate.prompt.tokens.get_common_prefix(incoming->prompt.tokens) != n_pin) {
                        continue;
                    }
                    const auto pos = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), candidate.id);
                    const auto recoverable = server_prompt_cache::reusable_prefix(candidate.prompt, task.tokens, pos, n_swa_reuse);
                    const auto reuse = pos >= 0 && !incoming->prompt.checkpoints.empty() && !candidate.copy_pending() ?
                        std::max(recoverable, n_pin) : recoverable;
                    if (reuse > best) {
                        source = &candidate;
                        best = reuse;
                    }
                }
                if (source) {
                    if (source->copy_pending() && source->task) {
                        pending_pin_source = source;
                        waiting_pin = incoming->pin_id;
                        waiting_pin_tokens = n_pin;
                        donor = nullptr;
                    } else {
                        donor = source;
                        donor_reuse = best;
                        resident_pin = incoming;
                    }
                    update_cache |= !ret->prompt.tokens.empty();
                    incoming = nullptr;
                }
            }
            if (incoming) {
                donor = nullptr;
                if (!named && !ret->prompt.tokens.empty()) {
                    const auto ready = get_free_slots(1, ret->id);
                    if (!ready.empty() && ready.front()->prompt.tokens.empty()) {
                        ret = ready.front();
                    }
                }
            }
            if (update_cache || incoming) {
                SRV_TRC("%s", "updating prompt cache\n");
                const int64_t t_start = ggml_time_us();
                const auto saved = ret->prompt_save(*prompt_cache, incoming ? incoming : resident_pin, true, /*async =*/ true);
                if (wait_for_save(task, ret->id, saved)) {
                    SLT_TRC(*ret, "cache_exchange task=%d save=%s incoming=%d\n", task.id, server_prompt_cache_result_name(saved), incoming != nullptr);
                    return nullptr;
                }
                SLT_TRC(*ret, "cache_exchange task=%d save=%s incoming=%d\n", task.id,
                        server_prompt_cache_result_name(saved), incoming != nullptr);
                saved_prompt = !incoming && (saved == server_prompt_cache_result::saved || saved == server_prompt_cache_result::already_cached);
                // The snapshot is consumed only when the new prompt keeps all of it (one token may be re-evaluated for
                // the logits); a partial match restores a copy, and the snapshot stays for its own conversation.
                const size_t incoming_lcp = incoming ? incoming->prompt.tokens.get_common_prefix(task.tokens) : 0;
                const bool consume = incoming == nullptr ||
                    incoming_lcp + 1 >= incoming->prompt.tokens.size();
                // the whole cached prompt is a prefix of the new one
                const bool full_restore = incoming != nullptr && incoming_lcp == incoming->prompt.tokens.size();
                bool restored = true;
                while (!resident_pin && !ret->prompt_load(*prompt_cache, incoming, consume)) {
                    // Restoring a saved sequence can itself run out of unified
                    // KV cells. Free idle residents before falling back to a
                    // cold prefill; keep the selected host snapshot protected.
                    if (!try_clear_idle_slots(incoming)) {
                        ret->prompt_clear();
                        restored = false;
                        break;
                    }
                }
                if (restored && full_restore) {
                    SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
                }
                prompt_cache->update();
                SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
            }
            if (task.params.cache_prompt) {
                ++(incoming ? prompt_cache->stats.hits : prompt_cache->stats.misses);
            }
        }

        if (donor) {
            // The request keeps the prefix it shares and cuts the rest of the copy when it starts, as it does in a slot it takes over. The slot copied from keeps everything.
            donor->checkpoints_wait(); // the copy shares the checkpoints: every one it holds is whole before it can be restored
            if (!ret->prompt.tokens.empty()) {
                ret->prompt_clear();
            }
            donor->copy_prompt_to(*ret);
            ret->lora = donor->lora; // the request runs with these adapters, so the launch finds none changed and keeps the copy
            id_slot_copied = ret->id;
            ret->copied_prefix_for_pin = prefix_pins_enabled() && donor_reuse >= 256;
            if (resident_pin && donor_reuse == resident_pin->prompt.tokens.size() &&
                    donor_reuse < ret->prompt.tokens.size() && !resident_pin->prompt.checkpoints.empty()) {
                // Use the pin's exact rollback state but keep the donor's shared global KV cells.
                const auto & checkpoint = *resident_pin->prompt.checkpoints.back();
                if (checkpoint.load_tgt(ctx_tgt, ret->id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) &&
                        checkpoint.load_dft(ctx_dft, ret->id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                    common_speculative_set_state(spec.get(), ret->id, checkpoint.data_spec);
                    ret->mem.seq_rm(ret->id, resident_pin->prompt.tokens.pos_next(), -1);
                    ret->prompt = resident_pin->prompt.clone();
                    ret->copied_prefix_for_pin = false;
                } else {
                    ret->prompt_clear();
                    ret->prompt_load(*prompt_cache, resident_pin, false);
                }
            }
            SLT_INF(*ret, "copied the prompt of slot %d, %d tokens, to reuse %zu of them\n", donor->id, donor->prompt.n_tokens(), donor_reuse);
        }

        if (pending_pin_source) {
            ret->prompt_clear();
            ret->prefix_source = { pending_pin_source->id, pending_pin_source->task->id, waiting_pin_tokens, waiting_pin };
        }
        return ret;
    }

    void copy_active_prefix(server_slot & source, server_slot & recipient, size_t n_reuse) {
        source.checkpoints_wait();
        source.copy_prompt_to(recipient);
        recipient.lora = source.lora;
        recipient.copied_prefix_for_pin = prefix_pins_enabled() && n_reuse >= 256;
        SLT_INF(recipient, "copied the prompt of active slot %d, %d tokens, to reuse %zu of them\n",
                source.id, source.prompt.n_tokens(), n_reuse);
    }

    struct prompt_resume {
        int32_t n_past;
        llama_pos pos_next;
        const common_prompt_checkpoint * checkpoint;
    };

    prompt_resume plan_prompt_resume(const server_slot & slot, int32_t n_past, llama_pos pos_min, llama_pos pos_next) const {
        const int32_t n_input = slot.task->n_tokens();
        // The last token must be read for logits even when the whole prompt matches.
        const llama_pos pos_eval = pos_next - (n_past == n_input);
        const llama_pos pos_min_thold = std::max(0, n_swa_reuse > 0 ? pos_eval - n_swa_reuse + 2 : pos_eval);
        if (n_past == 0 || pos_min < pos_min_thold || slot.prompt.can_append(n_past, n_input)) {
            return { n_past, pos_next, nullptr };
        }
        const auto * checkpoint = slot.prompt.checkpoint_before(n_past, n_input, pos_next, pos_min_thold);
        if (!checkpoint) {
            return { 0, 0, nullptr };
        }
        pos_next = std::min(pos_next, std::max(checkpoint->pos_min + 1, checkpoint->pos_max));
        n_past = std::min(slot.prompt.tokens.size_up_to_pos(pos_next), (size_t) checkpoint->n_tokens);
        return { n_past, pos_next, checkpoint };
    }

    static int32_t prompt_eval_start(int32_t n_past, int32_t n_input) {
        return n_past - (n_past > 0 && n_past == n_input);
    }

    void share_active_prefix(server_slot & recipient, bool saved_prompt) {
        const auto & task = *recipient.task;
        if (!prefix_copy() || slot_prompt_similarity == 0 || task.id_slot != -1 ||
                task.type != SERVER_TASK_TYPE_COMPLETION || task.is_parent() || task.is_child() ||
                task.is_stateless() || !task.params.cache_prompt || task.tokens.has_media() ||
                task.n_tokens() < 2 || task.n_tokens() >= recipient.n_ctx ||
                recipient.alora_invocation_start >= 0 ||
                (!recipient.prompt.tokens.empty() && !saved_prompt && id_slot_copied != recipient.id)) {
            return;
        }

        size_t best = server_prompt_cache::reusable_prefix(recipient.prompt, task.tokens,
                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), recipient.id), n_swa_reuse);
        server_slot * source = nullptr;
        bool wait = false;
        for (auto & candidate : slots) {
            if (&candidate == &recipient || !candidate.task || candidate.copy_pending() ||
                    (candidate.state != SLOT_STATE_STARTED && candidate.state != SLOT_STATE_PROCESSING_PROMPT &&
                     candidate.state != SLOT_STATE_GENERATING) ||
                    candidate.task->type != SERVER_TASK_TYPE_COMPLETION || candidate.task->is_parent() ||
                    candidate.task->is_child() || candidate.task->is_stateless() ||
                    !candidate.task->params.cache_prompt || candidate.task->tokens.has_media() ||
                    candidate.task->n_tokens() < 2 || candidate.task->n_tokens() >= candidate.n_ctx ||
                    candidate.alora_invocation_start >= 0 || !are_lora_equal(candidate.lora, recipient.lora)) {
                continue;
            }
            const size_t common = candidate.task->tokens.get_common_prefix(task.tokens);
            // Leave one token for each request's own logits.
            const size_t fork = std::min({ common, (size_t) task.n_tokens() - 1,
                    (size_t) candidate.task->n_tokens() - 1 });
            const auto pos_min = candidate.prompt.tokens.empty() ? -1 :
                    llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), candidate.id);
            const size_t ready = server_prompt_cache::reusable_prefix(candidate.prompt, task.tokens, pos_min, n_swa_reuse);
            bool future = false;
            if (ready < fork && candidate.can_split()) {
                if (candidate.state == SLOT_STATE_STARTED) {
                    // This task can only reuse a prefix, with no shift or shared parent prompt.
                    const int32_t matched = candidate.prompt.tokens.get_common_prefix(candidate.task->tokens);
                    const auto resume = plan_prompt_resume(candidate, matched, pos_min, candidate.prompt.tokens.pos_next(matched));
                    future = (size_t) prompt_eval_start(resume.n_past, candidate.task->n_tokens()) <= fork;
                } else if (candidate.state == SLOT_STATE_PROCESSING_PROMPT) {
                    future = (size_t) candidate.prompt.n_tokens() < fork;
                }
            }
            const size_t reuse = future ? fork : ready;
            // A handoff should save a useful prompt pass, not wait for a few common tokens.
            if (reuse < 256 || reuse <= best || float(reuse) / task.tokens.size() <= slot_prompt_similarity) {
                continue;
            }
            best = reuse;
            source = &candidate;
            wait = future;
        }
        if (!source) {
            return;
        }
        recipient.prompt_clear();
        if (wait) {
            recipient.prefix_source = { source->id, source->task->id, best };
            recipient.state = SLOT_STATE_WAIT_OTHER;
            SLT_INF(recipient, "waiting for %zu prefix tokens from slot %d, task %d\n", best, source->id, source->task->id);
        } else {
            copy_active_prefix(*source, recipient, best);
        }
    }

    void resume_prefix_waiters() {
        if (prefix_pins_enabled()) {
            for (auto & slot : slots) {
                slot.pin_seed_waiting = false;
            }
        }
        for (auto & recipient : slots) {
            if (recipient.state != SLOT_STATE_WAIT_OTHER || recipient.prefix_source.slot < 0) {
                continue;
            }
            const auto waiting = recipient.prefix_source;
            auto * source = get_slot_by_id(waiting.slot);
            if (waiting.pin) {
                if (source && source->task && source->task->id == waiting.task && source->copy_pending()) {
                    source->pin_seed_waiting = true;
                    continue;
                }
                auto * pin = prompt_cache->find_pin(waiting.pin);
                if (source && source->task && source->task->id == waiting.task &&
                        source->prompt.tokens.size() == waiting.n_tokens &&
                        source->prompt.tokens.get_common_prefix(recipient.task->tokens) == waiting.n_tokens &&
                        llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), source->id) + 1 == (llama_pos) waiting.n_tokens) {
                    copy_active_prefix(*source, recipient, waiting.n_tokens);
                } else if (pin) {
                    recipient.prompt_load(*prompt_cache, pin, false);
                }
                recipient.prefix_source = {};
                recipient.state = SLOT_STATE_STARTED;
                continue;
            }
            if (!source || !source->task || source->task->id != waiting.task ||
                    (source->state != SLOT_STATE_STARTED && source->state != SLOT_STATE_PROCESSING_PROMPT &&
                     source->state != SLOT_STATE_GENERATING)) {
                SLT_INF(recipient, "%s", "prefix source ended, reading the prompt independently\n");
                recipient.prefix_source = {};
                recipient.state = SLOT_STATE_STARTED;
                continue;
            }
            if (source->state == SLOT_STATE_STARTED || source->copy_pending() ||
                    (source->state == SLOT_STATE_PROCESSING_PROMPT && (size_t) source->prompt.n_tokens() < waiting.n_tokens)) {
                continue;
            }

            const auto memory = llama_get_memory(ctx_tgt);
            const auto pos_min = llama_memory_seq_pos_min(memory, source->id);
            const auto pos_max = llama_memory_seq_pos_max(memory, source->id);
            if ((size_t) source->prompt.n_tokens() == waiting.n_tokens && params_base.n_ctx_checkpoints > 0 &&
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                     ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS || n_swa > 0) &&
                    std::none_of(source->prompt.checkpoints.begin(), source->prompt.checkpoints.end(),
                        [&](const auto & checkpoint) { return checkpoint->n_tokens == (int64_t) waiting.n_tokens; })) {
                create_checkpoint(*source, 0, pos_min, pos_max, true);
            }
            const size_t reuse = server_prompt_cache::reusable_prefix(source->prompt, recipient.task->tokens, pos_min, n_swa_reuse);
            if (reuse >= 256) {
                copy_active_prefix(*source, recipient, reuse);
            } else {
                SLT_INF(recipient, "%s", "prefix source cannot be reused, reading the prompt independently\n");
            }
            recipient.prefix_source = {};
            recipient.state = SLOT_STATE_STARTED;
        }
    }

    bool prefix_pins_enabled() const {
        return params_base.prefix_cache_pins > 0 && params_base.kv_unified && prompt_cache;
    }

    server_prompt_cache_result save_prefix_pin(server_slot & slot) {
        if (prompt_cache->find_pin(slot.prompt, true)) {
            return server_prompt_cache_result::already_cached;
        }
        server_prompt prefix { slot.prompt.tokens.clone(), {}, slot.prompt.n_tokens(), slot.prompt.lora };
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART || n_swa > 0 || ctx_dft) {
            // A later sharer needs the boundary's SWA and recurrent state, not its donor's current state.
            const auto exact = [&](const auto & checkpoint) {
                return checkpoint->n_tokens == prefix.n_tokens() && checkpoint->pos_max + 1 == prefix.tokens.pos_next();
            };
            const auto existing = std::find_if(slot.prompt.checkpoints.begin(), slot.prompt.checkpoints.end(), exact);
            if (existing != slot.prompt.checkpoints.end()) {
                slot.checkpoints_wait();
                prefix.checkpoints.push_back(*existing);
            } else if (params_base.n_ctx_checkpoints > 0) {
                const auto memory = llama_get_memory(ctx_tgt);
                create_checkpoint(slot, 0, llama_memory_seq_pos_min(memory, slot.id), llama_memory_seq_pos_max(memory, slot.id), true);
                slot.checkpoints_wait();
                prefix.checkpoints.push_back(slot.prompt.checkpoints.back());
            }
        }
        return prompt_cache->save(prefix, ctx_tgt, ctx_dft, spec.get(), slot.id, nullptr, true, true,
                server_prompt_cache_reason::pin);
    }

    void reply_prefix_pin(int task_id, json data) {
        auto res = std::make_unique<server_task_result_prefix_pin>();
        res->id = task_id;
        res->data = std::move(data);
        queue_results.send(std::move(res));
    }

    void finish_runtime_pin(server_slot & slot, server_prompt_cache_result result) {
        if (result == server_prompt_cache_result::saving || result == server_prompt_cache_result::busy) {
            return;
        }
        if (const auto * pin = prompt_cache->find_pin(slot.prompt)) {
            reply_prefix_pin(slot.task->id, pin->pin_json());
        } else {
            send_error(slot, std::string("Could not save prefix pin: ") + server_prompt_cache_result_name(result),
                    ERROR_TYPE_UNAVAILABLE);
        }
        slot.release();
    }

    bool idle_offload_enabled() const {
        return params_base.slot_idle_offload > 0 && params_base.kv_unified && prompt_cache;
    }

    bool slot_has_prefix_waiter(const server_slot & slot) const {
        return std::any_of(slots.begin(), slots.end(), [&](const server_slot & other) {
            return other.state == SLOT_STATE_WAIT_OTHER && other.prefix_source.slot == slot.id;
        });
    }

    bool slot_has_active_sharer(const server_slot & slot) const {
        return slot_has_prefix_waiter(slot) || (slot.prefix_share_group && std::any_of(slots.begin(), slots.end(), [&](const server_slot & other) {
            return other.is_processing() && other.prefix_share_group == slot.prefix_share_group;
        }));
    }

    bool finish_slot_offload(server_slot & slot, const server_prompt_cache_save & info) {
        const bool saved = info.result == server_prompt_cache_result::saved || info.result == server_prompt_cache_result::already_cached;
        auto claim = saved ? prompt_cache->claim_snapshot(info.snapshot) : nullptr;
        if (!claim) {
            if (info.reason == server_prompt_cache_reason::idle) {
                slot.t_idle_offload_retry = ggml_time_us() + idle_offload_retry_us;
            }
            SLT_TRC(slot, "offload retained reason=%s cache=%s\n",
                    server_prompt_cache_reason_name(info.reason), server_prompt_cache_result_name(info.result));
            return false;
        }
        slot.prompt_clear();
        slot.offloaded_claim = std::move(claim);
        ++(info.reason == server_prompt_cache_reason::idle ? metrics.n_idle_offloads : metrics.n_pressure_offloads);
        SRV_INF("slot_offload slot=%d tokens=%d bytes=%zu reason=%s elapsed_ms=%.2f\n",
                slot.id, info.n_tokens, info.n_bytes, server_prompt_cache_reason_name(info.reason), info.elapsed_us / 1000.0);
        return true;
    }

    bool offload_slot(server_slot & slot, server_prompt_cache_reason reason, const server_prompt_cache_state * protect = nullptr) {
        const bool async = reason == server_prompt_cache_reason::idle;
        server_prompt_cache_save info;
        info.reason = reason;
        const bool allow_evict = async || idle_offload_enabled();
        info.result = slot.prompt_save(*prompt_cache, protect, allow_evict, async, reason, &info);
        if (info.result == server_prompt_cache_result::busy) {
            return false;
        }
        if (info.result == server_prompt_cache_result::saving) {
            idle_offload_slot = slot.id;
            return false;
        }
        return finish_slot_offload(slot, info);
    }

    void update_idle_offload() {
        const int64_t now = ggml_time_us();
        if (idle_offload_slot >= 0 || !prompt_cache->has_save_credit()) {
            queue_tasks.set_update_deadline(0);
            return;
        }

        const int64_t timeout = int64_t(params_base.slot_idle_offload) * 1000000;
        int64_t next = 0;
        server_slot * victim = nullptr;

        for (auto & slot : slots) {
            if (slot.is_processing() || slot.prompt.tokens.empty() || is_slot_saving(slot.id)) {
                continue;
            }
            int64_t due = std::max({slot.t_last_used + timeout, slot.t_idle_offload_retry, t_idle_offload_next});
            if (due <= now) {
                if (slot.copy_pending() || std::any_of(slot.ckpt_staged.begin(), slot.ckpt_staged.end(),
                        [&](int32_t row) { return llama_state_staged_pending(slot.ctx_tgt, row); })) {
                    due = now + idle_offload_tick_us;
                } else if (queue_tasks.has_task_for_slot(slot.id) || slot_has_active_sharer(slot) ||
                        llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id) < 0) {
                    continue;
                } else if (!victim || slot.t_last_used < victim->t_last_used) {
                    victim = &slot;
                }
            }
            if (next == 0 || due < next) {
                next = due;
            }
        }
        if (victim) {
            offload_slot(*victim, server_prompt_cache_reason::idle);
            t_idle_offload_next = ggml_time_us() + idle_offload_tick_us;
            next = t_idle_offload_next;
        }
        queue_tasks.set_update_deadline(next);
    }

    bool try_clear_idle_slots(const server_prompt_cache_state * protect = nullptr) {
        if (!params_base.kv_unified) {
            return false;
        }
        const auto memory = llama_get_memory(ctx_tgt);
        const auto can_free_cells = [&](const server_slot & slot) {
            const auto & group = slot.prefix_share_group;
            if (group.use_count() <= 1) {
                return true;
            }
            const llama_pos pos_max = llama_memory_seq_pos_max(memory, slot.id);
            if (pos_max > *group) {
                return true;
            }
            for (const auto & other : slots) {
                if (&other != &slot && other.prefix_share_group == group) {
                    // Only cells beyond the common prefix are known to be private.
                    const size_t shared = slot.prompt.tokens.get_common_prefix(other.prompt.tokens);
                    if (pos_max < slot.prompt.tokens.pos_next(shared)) {
                        return false;
                    }
                }
            }
            return true;
        };

        struct pressure_victim {
            server_slot * slot;
            bool shares_active;
            bool frees_cells;
            bool saving;
        };
        std::vector<pressure_victim> victims;
        for (auto & slot : slots) {
            if (!slot.is_processing() && !slot.prompt.tokens.empty() &&
                    llama_memory_seq_pos_min(memory, slot.id) >= 0 && !slot_has_prefix_waiter(slot)) {
                victims.push_back({&slot, slot_has_active_sharer(slot), can_free_cells(slot), is_slot_saving(slot.id)});
            }
        }
        const auto priority = [](const pressure_victim & v) {
            return std::make_tuple(v.shares_active, !v.frees_cells, v.saving, v.slot->t_last_used);
        };
        std::sort(victims.begin(), victims.end(), [&](const pressure_victim & a, const pressure_victim & b) {
            return priority(a) < priority(b);
        });
        server_slot * fallback = nullptr;
        for (const auto & candidate : victims) {
            auto * victim = candidate.slot;
            if (victim->prompt.tokens.empty()) {
                continue;
            }
            if (candidate.shares_active && fallback && !idle_offload_enabled()) {
                break;
            }
            const bool frees_cells = candidate.frees_cells || can_free_cells(*victim);
            if (!frees_cells && candidate.shares_active) {
                continue;
            }
            if (is_slot_saving(victim->id)) {
                // Only wait for this victim when reclaiming its rows; never wait on the FIFO head for admission.
                victim->copy_wait();
                prompt_cache->reap(false, protect);
                wake_deferred_from_prompt_cache();
                if (victim->prompt.tokens.empty()) {
                    if (frees_cells) {
                        return true;
                    }
                    continue;
                }
            }
            if (prompt_cache) {
                if (!offload_slot(*victim, server_prompt_cache_reason::pressure, protect)) {
                    if (frees_cells && !fallback) {
                        fallback = victim;
                    }
                    continue;
                }
            } else {
                SRV_WRN("purging slot %d with %d tokens reason=kv_pressure cache=disabled\n", victim->id, victim->prompt.n_tokens());
                victim->prompt_clear();
            }
            if (frees_cells) {
                return true;
            }
        }
        // Without timed offload, retain the legacy pressure purge when no snapshot fits.
        if (fallback && !idle_offload_enabled()) {
            SRV_WRN("purging slot %d with %d tokens reason=kv_pressure cache=refused\n", fallback->id, fallback->prompt.n_tokens());
            fallback->prompt_clear();
            return true;
        }
        return false;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    // per-request lora if given, otherwise the global config
    std::vector<common_adapter_lora_info> get_task_lora(const server_task & task) const {
        return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        slot.idle_cache_refusal = {};
        slot.offloaded_claim.reset();
        auto task_loras = get_task_lora(task);

        // the state can come from the prompt cache, so it is compared with its own lora config, not with the one of the last task
        if (!are_lora_equal(task_loras, slot.prompt.lora)) {
            // if lora has changed, check to see if the cache should be cleared
            if (lora_should_clear_cache(slot.prompt.lora, task_loras)) {
                SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.prompt.lora.size(), task_loras.size());
                slot.checkpoints_wait();
                slot.prompt.clear();
            } else {
                SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
            }
        }
        slot.lora = task_loras;

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        slot.prompt.lora = slot.lora;

        const auto * prepared = prepared_prompts.find(queued_prompt_key(task));
        if (!(prepared ? prepared->valid : task.tokens.validate(ctx_tgt))) {
            prepared_prompts.cancel(task.id);
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        if (task.type == SERVER_TASK_TYPE_TTS) {
            GGML_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
            }
            // mtmd_helper always re-eval the whole prompt
            slot.prompt_clear();
            task.tts_inp.data.seq_id = slot.id;
            const int32_t ret = slot.tts.ctx.set_input(task.tts_inp.get());
            if (ret == 2) {
                send_error(task, "invalid TTS input: the model may not support \"speed\", \"loudness\", \"cfg_scale\" or \"flow_steps\", see the server log", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            if (ret != 0) {
                send_error(task, "failed to process TTS prompt", ERROR_TYPE_SERVER);
                return false;
            }
        }

        // realtime transcription: the rows come from the audio stream, the helper may bias some tokens
        if (task.type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            auto sparams = mtmd_audio_stream_params_default();
            sparams.prompt   = asr_prompt.data();
            sparams.n_prompt = asr_prompt.size();
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, sparams));
            if (!slot.audio_stream) {
                send_error(task, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                return false;
            }
            if (!asr_prompt.empty()) {
                for (const auto & b : mtmd_helper::audio_stream_logit_bias(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
            }
        }

        // initialize samplers
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

            const bool candidates_enabled = !common_output_candidates_legacy();
            static const bool compact_greedy = ggml_env_switch("LLAMA_INKLING2_COMPACT_GREEDY");
            const bool compact_verify = compact_greedy && candidates_enabled && slot.can_speculate() &&
                    !(task.params.sampling.temp > 0.0f) && llama_supports_seq_greedy_candidates(ctx_tgt);
            bool use_backend_sampling = task.params.sampling.backend_sampling && !compact_verify;

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // the pull detector reads, and may edit, the served logits before the sampler (pull_eval)
            use_backend_sampling &= pull_k.empty();
            // TODO: check verify if this actually works with TTS
            use_backend_sampling &= task.type != SERVER_TASK_TYPE_TTS;

            // TODO: tmp until backend sampling is fully implemented
            if (use_backend_sampling) {
                slot.backend_sampler = llama_set_sampler(ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
            } else {
                llama_set_sampler(ctx_tgt, slot.id, nullptr);
                slot.backend_sampler = false;
            }
            slot.smpl_top_k.reset(); // attached to no sequence after the calls above

            // a chain drawing on the CPU from a row's k largest logits (common_sampler_backend_top_k) has the backend take
            // them in the graph: a decode copies k logits a row instead of n_vocab and the CPU scans none, while the same
            // chain and RNG draw, so each token is the one the CPU's top k gives. The pre-sampling probabilities of at most
            // k tokens ride along: row-probs gives the row's softmax over every token and the top k keeps the k's, which
            // get_token_probabilities reads. Not with a reader of every logit (more pre-sampling probabilities than k, the
            // pull detector, the lens), and taken off as the chain is when a grammar or a reasoning budget starts to
            // constrain (release_backend_sampler_if_constrained)
            const int32_t top_k   = common_sampler_backend_top_k(slot.smpl.get());
            const bool    lens_on = !params_base.lens_out.empty() && llama_n_lens_layers(ctx_tgt) > 0;
            const bool    pre_probs_in_k = !need_pre_sample_logits || task.params.sampling.n_probs <= top_k;

            // or the context takes them for every slot's rows in one node, each device from its share of the vocab: the k
            // the chain reads on the CPU, a penalty window before its top-k included (common_sampler_n_candidates), so
            // no row is gathered or copied whole and no sampler graph is built a row. One k a context: the largest a
            // slot has asked for. LLAMA_OUTPUT_CANDIDATES_LEGACY=1: off
            const bool can_cut = candidates_enabled && !slot.backend_sampler && !need_pre_sample_logits &&
                    pull_k.empty() && !lens_on && common_sampler_backend_passive(slot.smpl.get());
            const int32_t top_k_cand = can_cut ? common_sampler_n_candidates(slot.smpl.get()) : 0;
            const bool top_k_fallback = top_k_cand > 0 && top_k_cand <= cand_k_max;
            const bool synthetic = slot.can_speculate() && !common_speculative_get_synth_probs(spec.get()).empty();
            // A greedy chain with a bias and penalties reads each row as its parts' best tokens outside a skip list plus
            // the raw logits of the list: the IDs the chain can change, with this step's draft. The width covers the
            // chain's bound and the longest draft, so a list always fits. LLAMA_INKLING2_COMPACT_SKIP_LEGACY=1: the
            // shortlist of the k largest, for chains without penalties or finite biases only
            static const bool skip_legacy = ggml_env_switch("LLAMA_INKLING2_COMPACT_SKIP_LEGACY");
            const int32_t n_adjust = !skip_legacy && compact_greedy && can_cut && !synthetic &&
                    llama_supports_seq_greedy_candidates(ctx_tgt) ? common_sampler_greedy_adjusted_max(slot.smpl.get()) : -1;
            // token 0 is always listed: the sampler then reads its raw logit, NaN or not, and each part's best is a number
            const int32_t n_skip = n_adjust + 1 + (slot.can_speculate() ? common_speculative_n_max(&params_base.speculative) : 0);
            slot.cand_skip = n_adjust >= 0 && n_skip <= cand_k_max &&
                    llama_set_seq_greedy_skip_candidates(ctx_tgt, slot.id, top_k_fallback);
            if (slot.cand_skip && n_skip > skip_k) {
                skip_k = n_skip;
                llama_set_output_skip(ctx_tgt, skip_k);
            }
            const int32_t n_greedy = slot.cand_skip ? 1 : !skip_legacy ? 0 : compact_greedy && can_cut && !synthetic ?
                    common_sampler_n_greedy_candidates(slot.smpl.get()) : 0;
            const bool greedy = slot.cand_skip || (n_greedy > 0 && n_greedy <= cand_k_max &&
                    llama_set_seq_greedy_candidates(ctx_tgt, slot.id));
            // The greedy verify gate must not disable the exact top-k route for stochastic chains.
            int32_t n_cand = !compact_verify && !greedy ? top_k_cand : 0;
            slot.cand_rows = n_cand > 0 && n_cand <= cand_k_max;
            const float pure_temp = candidates_enabled && !slot.backend_sampler && !slot.cand_rows && !greedy &&
                    (!slot.can_speculate() || !params_base.speculative.draft.probabilistic ||
                     (!synthetic && task.params.sampling.grammar.empty() && task.params.sampling.reasoning_budget_tokens < 0 &&
                      llama_supports_seq_temp_reject(ctx_tgt))) &&
                    task.params.sampling.n_probs == 0 && pull_k.empty() && !lens_on &&
                    common_sampler_backend_passive(slot.smpl.get()) ? common_sampler_pure_temp(slot.smpl.get()) : 0.0f;
            const bool temp_sample = pure_temp > 0.0f &&
                    llama_set_seq_temp_sample(ctx_tgt, slot.id, pure_temp, 0);
            slot.cand_temp_sample = temp_sample;
            if (greedy) {
                n_cand = slot.cand_skip && top_k_fallback ? top_k_cand : n_greedy;
                slot.cand_rows = true;
            } else if (temp_sample) {
                n_cand = 1;
                slot.cand_rows = true;
            } else {
                llama_set_seq_candidates(ctx_tgt, slot.id, slot.cand_rows);
            }
            if (slot.cand_rows && n_cand > cand_k) {
                cand_k = n_cand;
                llama_set_output_candidates(ctx_tgt, cand_k);
            }

            if (!compact_verify && !slot.backend_sampler && !slot.cand_rows && top_k > 0 && pre_probs_in_k && pull_k.empty() && !lens_on &&
                    common_sampler_backend_passive(slot.smpl.get())) {
                slot.smpl_top_k.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
                if (need_pre_sample_logits) {
                    llama_sampler_chain_add(slot.smpl_top_k.get(), llama_sampler_init_row_probs());
                }
                llama_sampler_chain_add(slot.smpl_top_k.get(), llama_sampler_init_top_k(top_k));
                slot.backend_sampler = llama_set_sampler(ctx_tgt, slot.id, slot.smpl_top_k.get());
            }

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }
        } else {
            slot.smpl.reset();
        }

        // the per-request limit takes priority over the global one
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

        slot.task = std::make_unique<const server_task>(std::move(task));
        prepared_prompts.bind(queued_prompt_key(*slot.task), bound_prompt_key(slot));
        slot.stats.update_launched(slot.task->t_enqueue);

        if (slot.task->type == SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->is_child()
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
        }

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.prompt_clear();
            slot.init_sampler();
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // no prompt either, the session appends text and audio and asks for responses with its controls
        if (slot.task->type == SERVER_TASK_TYPE_REALTIME) {
            slot.rt = std::make_unique<server_realtime_slot>(ctx_tgt, mctx, slot.id, slot.n_ctx, slot.task->params.sampling,
                                                             queue_results, slot.task->id, slot.task->index);
            slot.prompt_clear();
            slot.stats.update_prompt_start();
            slot.state      = SLOT_STATE_GENERATING;
            slot.audio_wait = true;
            send_partial_response(slot, {}, false, true);
        }

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        if (slot.task->params.stream) {
            slot.pending_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // a byte the model sampled that cannot continue the character before it, or a continuation byte with no lead,
        // reads U+FFFD: the final parse of the text (common_chat_peg_parse) refuses malformed UTF-8 and the request
        // would answer 500 after the whole generation. The text already sent is well-formed, so the scan starts there.
        {
            // slot.generated keeps a token per byte: a tail that changes is put back as text, its replaced bytes carry no token
            const size_t from = std::min(slot.n_sent_text, slot.generated.text.size());
            std::string tail = slot.generated.text.substr(from);
            const std::string tail_in = tail;
            utf8_replace_malformed(tail, 0);
            if (tail != tail_in) {
                slot.generated.truncate(from);
                slot.generated.append(common_chat_input(tail));
            }
        }

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        slot.stop           = STOP_TYPE_LIMIT;
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);

                        SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        if (slot.has_next_token && !params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    // logit lens: the top entries of one n_vocab logit row as {id, piece, p}. Three linear passes
    // (max, softmax denominator, a bounded top-k insertion) — no vocabulary-sized index array,
    // no sort; runs on the lens worker, never on the decode thread.
    json lens_top(const float * logits, int n_vocab, int top, bool prob = true) const {
        float max_logit = logits[0];
        for (int i = 1; i < n_vocab; ++i) {
            max_logit = std::max(max_logit, logits[i]);
        }
        float sum = 0.0f;
        if (prob) {
            for (int i = 0; i < n_vocab; ++i) {
                sum += expf(logits[i] - max_logit);
            }
        }
        // ids[0..n) sorted by logit, descending; a new entry is inserted only when it beats the last
        std::vector<int> ids;
        ids.reserve(top);
        for (int i = 0; i < n_vocab; ++i) {
            const float l = logits[i];
            if ((int) ids.size() == top && l <= logits[ids.back()]) {
                continue;
            }
            auto pos = std::upper_bound(ids.begin(), ids.end(), l, [logits](float v, int id) { return v > logits[id]; });
            ids.insert(pos, i);
            if ((int) ids.size() > top) {
                ids.pop_back();
            }
        }
        json out = json::array();
        for (const int id : ids) {
            json entry = lens_piece(llama_token_to_piece_str(id));
            entry["id"] = id;
            if (prob) {
                entry["p"] = expf(logits[id] - max_logit) / sum;
            } else {
                entry["v"] = logits[id]; // a channel row is a logit contribution, not a distribution
            }
            out.push_back(std::move(entry));
        }
        return out;
    }

    /** a token's piece from the immutable vocabulary (safe off the decode thread) */
    std::string llama_token_to_piece_str(llama_token id) const {
        std::string piece(64, '\0');
        int n = llama_token_to_piece(vocab, id, piece.data(), (int) piece.size(), 0, true);
        if (n < 0) {
            piece.resize(-n);
            n = llama_token_to_piece(vocab, id, piece.data(), (int) piece.size(), 0, true);
        }
        piece.resize(std::max(n, 0));
        return piece;
    }

    /** the lens worker: pops jobs, ranks the rows, appends the lines */
    void lens_worker() {
        const int n_vocab = llama_vocab_n_tokens(vocab);
        const int top     = std::min(std::max(params_base.lens_top, 1), n_vocab);
        for (;;) {
            lens_job job;
            {
                std::unique_lock<std::mutex> lock(lens_mutex);
                lens_cv.wait(lock, [&] { return lens_stop || !lens_queue.empty(); });
                if (lens_queue.empty()) {
                    return; // stop, and nothing left to write
                }
                job = std::move(lens_queue.front());
                lens_queue.pop_front();
            }
            json line = lens_piece(llama_token_to_piece_str(job.tok));
            line["slot"]  = job.slot;
            line["task"]  = job.task;
            line["pos"]   = job.pos;
            line["n_gen"] = job.n_gen;
            line["tok"]   = job.tok;
            if (job.has_pull) {
                const auto & r = job.pull;
                json pull = json::object();
                pull["fired"]      = r.fired;
                pull["argmax"]     = r.argmax;
                pull["in_source"]  = r.in_source;
                pull["content"]    = r.content;
                if (r.p >= 0.0f) {
                    pull["p"] = r.p;
                }
                pull["first_attn"] = r.first_attn;
                pull["first_ffn"]  = r.first_ffn;
                pull["max_share"]  = r.max_share;
                pull["ffn_share"]  = r.ffn_share;
                json attn = json::array(), ffn = json::array();
                for (const auto & e : r.attn) {
                    json pair = json::array();
                    pair.push_back(json(e.first));
                    pair.push_back(json(e.second));
                    attn.push_back(pair);
                }
                for (const auto & e : r.ffn) {
                    json pair = json::array();
                    pair.push_back(json(e.first));
                    pair.push_back(json(e.second));
                    ffn.push_back(pair);
                }
                pull["attn"] = std::move(attn);
                pull["ffn"]  = std::move(ffn);
                if (r.fired && params_base.pull_action == "surgery") {
                    pull["after"] = json{{"argmax", r.tok_after}, {"p", r.p_after}};
                }
                line["pull"] = std::move(pull);
            }
            if (!job.served.empty()) {
                line["served"] = lens_top(job.served.data(), n_vocab, top);
            }
            if (job.rows.empty()) {
                line["layers"] = nullptr; // this batch carried no lens (more output rows than the capacity)
            } else {
                json layers = json::object();
                for (size_t k = 0; k < job.rows.size(); ++k) {
                    layers[std::to_string(llama_lens_layer(ctx_tgt, (int32_t) k))] = lens_top(job.rows[k].data(), n_vocab, top);
                }
                line["layers"] = std::move(layers);
                if (!job.chan.empty()) {
                    // lens channels, per layer: the out logit of the sampled token and of the served
                    // argmax, and each channel's top pushes plus its contribution to those two tokens.
                    // The instrument check, for every layer and token: out == prev + attn + ffn.
                    int argmax = -1;
                    if (!job.served.empty()) {
                        argmax = (int) (std::max_element(job.served.begin(), job.served.end()) - job.served.begin());
                    }
                    line["argmax"] = argmax;
                    static const char * names[3] = { "prev", "attn", "ffn" };
                    auto at = [&](const std::vector<float> & row) {
                        json v = json::object();
                        v["tok"] = row[job.tok];
                        if (argmax >= 0) {
                            v["argmax"] = row[argmax];
                        }
                        return v;
                    };
                    json channels = json::object();
                    for (size_t k = 0; k < job.rows.size(); ++k) {
                        json layer = json::object();
                        layer["out"] = at(job.rows[k]);
                        for (int c = 0; c < 3; ++c) {
                            const auto & row = job.chan[k*3 + c];
                            json entry = at(row);
                            entry["top"] = lens_top(row.data(), n_vocab, top, false);
                            layer[names[c]] = std::move(entry);
                        }
                        channels[std::to_string(llama_lens_layer(ctx_tgt, (int32_t) k))] = std::move(layer);
                    }
                    line["channels"] = std::move(channels);
                }
            }
            const std::string path = params_base.lens_out + "/slot" + std::to_string(job.slot) + "-task" + std::to_string(job.task) + ".jsonl";
            std::ofstream out(path, std::ios::app);
            if (!out) {
                SRV_WRN("lens: cannot append to %s\n", path.c_str());
                continue;
            }
            out << line.dump() << '\n';
        }
    }

    // a token piece is bytes, not always a whole UTF-8 string (byte-level BPE): a piece that is
    // not valid UTF-8 (a fragment of a multi-byte character) is written as "bytes" instead
    static json lens_piece(const std::string & raw) {
        if (is_valid_utf8(raw)) {
            return {{"piece", raw}};
        }
        return {{"piece", ""}, {"bytes", completion_token_output::str_to_bytes(raw)}};
    }

    // logit lens: one JSONL line per generated token, in the slot's own file, from the same
    // batch row the served token was sampled from (idx). "served" is the head's actual logit
    // row, so the last layer's lens can be checked against it in the file itself.
    /** one lens line for the token `tok` sampled from output row `idx`, at sequence position `pos`:
     *  the decode thread copies the rows and hands them to the lens worker */
    static float pull_softmax_p(const float * logits, int n, int tok) {
        const float m = *std::max_element(logits, logits + n);
        double s = 0.0;
        for (int v = 0; v < n; ++v) {
            s += std::exp((double) (logits[v] - m));
        }
        return (float) (std::exp((double) (logits[tok] - m)) / s);
    }

    static bool pull_is_content(const std::string & piece) {
        int  alnum = 0;
        bool digit = false;
        for (const unsigned char c : piece) {
            if (std::isdigit(c)) {
                digit = true;
                ++alnum;
            } else if (std::isalpha(c) || c >= 0x80) {
                ++alnum;
            }
        }
        return digit || alnum >= 3;
    }

    // training-pull detector: on the decode thread, after the decode and before the sampler, on the
    // served logits of batch index idx. Surgery changes a private copy of the row.
    void pull_eval(target_step_rows & rows, const server_slot & slot, int idx) {
        if (pull_k.empty()) {
            return;
        }
        const float * logits = rows.logits(idx);
        if (logits == nullptr) {
            return;
        }
        const int n_vocab = llama_vocab_n_tokens(vocab);
        pull_rec rec;
        rec.argmax    = (int) (std::max_element(logits, logits + n_vocab) - logits);
        rec.tok_after = rec.argmax;

        // the write profile of the argmax over the pull layers
        float total = 0.0f, largest = 0.0f, ffn_sum = 0.0f;
        for (const int32_t k : pull_k) {
            const float * attn = llama_get_lens_channel_ith(ctx_tgt, k, LLAMA_LENS_CHANNEL_ATTN, idx);
            const float * ffn  = llama_get_lens_channel_ith(ctx_tgt, k, LLAMA_LENS_CHANNEL_FFN,  idx);
            if (attn == nullptr || ffn == nullptr) {
                return; // this batch carried no lens: no record, no surgery
            }
            const int   il = llama_lens_layer(ctx_tgt, k);
            const float a  = attn[rec.argmax];
            const float f  = ffn[rec.argmax];
            rec.attn.emplace_back(il, a);
            rec.ffn.emplace_back(il, f);
            if (a >= 1.0f && rec.first_attn < 0) { rec.first_attn = il; }
            if (f >= 1.0f && rec.first_ffn  < 0) { rec.first_ffn  = il; }
            total   += std::max(a, 0.0f) + std::max(f, 0.0f);
            ffn_sum += std::max(f, 0.0f);
            largest  = std::max(largest, std::max(a, f));
        }
        if (total > 0.0f) {
            rec.max_share = largest / total;
            rec.ffn_share = ffn_sum / total;
        }

        // the source test: does the prompt state this token's text
        auto & src = pull_srcs[slot.id];
        if (src.task != slot.task->id) {
            const llama_tokens toks = slot.task->tokens.get_text_tokens();
            src.task = slot.task->id;
            src.text = common_detokenize(ctx_tgt, toks, true);
            src.ids.clear();
            src.ids.insert(toks.begin(), toks.end());
        }
        std::string piece = common_token_to_piece(ctx_tgt, rec.argmax, false);
        piece.erase(0, piece.find_first_not_of(" \t\n\r"));
        const bool control = (llama_vocab_get_attr(vocab, rec.argmax) & LLAMA_TOKEN_ATTR_CONTROL) != 0;
        rec.content   = !control && !piece.empty() && pull_is_content(piece);
        rec.in_source = !piece.empty() && src.text.find(piece) != std::string::npos;

        if (rec.content && !rec.in_source) {
            rec.p       = pull_softmax_p(logits, n_vocab, rec.argmax);
            rec.p_after = rec.p;
            rec.fired   = rec.p >= params_base.pull_p;
        }
        if (rec.fired && params_base.pull_action == "surgery") {
            auto & adjusted = rows.adjusted_logits[idx];
            adjusted.assign(logits, logits + n_vocab);
            for (const llama_token v : src.ids) {
                if (v >= 0 && v < n_vocab) {
                    adjusted[v] += params_base.pull_lambda;
                }
            }
            rec.tok_after = (int) (std::max_element(adjusted.begin(), adjusted.end()) - adjusted.begin());
            rec.p_after   = pull_softmax_p(adjusted.data(), n_vocab, rec.tok_after);
        }
        pull_recs[idx] = rec;
    }

    void lens_write(const target_step_rows & rows, const server_slot & slot, llama_token tok, int idx, int pos) {
        if (params_base.lens_out.empty() || llama_n_lens_layers(ctx_tgt) == 0) {
            return;
        }
        const int n_vocab = llama_vocab_n_tokens(vocab);

        lens_job job;
        job.slot  = slot.id;
        job.task  = slot.task->id;
        job.pos   = pos;
        job.n_gen = (int) slot.stats.n_gen;
        job.tok   = tok;
        if (const float * served = rows.logits(idx)) {
            job.served.assign(served, served + n_vocab);
        }
        for (int32_t k = 0; k < llama_n_lens_layers(ctx_tgt); ++k) {
            const float * row = llama_get_lens_ith(ctx_tgt, k, idx);
            if (row == nullptr) {
                job.rows.clear(); // this batch carried no lens (more output rows than the capacity)
                break;
            }
            job.rows.emplace_back(row, row + n_vocab);
        }
        const int32_t n_chan = llama_n_lens_channels(ctx_tgt);
        if (!job.rows.empty() && n_chan > 1) {
            bool complete = true;
            for (int32_t k = 0; complete && k < llama_n_lens_layers(ctx_tgt); ++k) {
                for (int32_t c = 1; c < n_chan; ++c) {
                    const float * row = llama_get_lens_channel_ith(ctx_tgt, k, (enum llama_lens_channel) c, idx);
                    if (row == nullptr) {
                        complete = false;
                        break;
                    }
                    job.chan.emplace_back(row, row + n_vocab);
                }
            }
            if (!complete) {
                job.chan.clear();
            }
        }

        if (const auto it = pull_recs.find(idx); it != pull_recs.end()) {
            job.has_pull = true;
            job.pull     = it->second;
            pull_recs.erase(it);
        }

        {
            std::lock_guard<std::mutex> lock(lens_mutex);
            if (!lens_thread.joinable()) {
                lens_thread = std::thread([this] { lens_worker(); });
            }
            // the queue is bounded in bytes, not lines: a channels job carries four rows per layer
            if (lens_queue.size() >= LENS_QUEUE_MAX / (size_t) n_chan) {
                if (lens_dropped++ == 0) {
                    SLT_WRN(slot, "lens: the writer is %zu lines behind, dropping lines until it catches up\n", lens_queue.size());
                }
                return;
            }
            lens_queue.push_back(std::move(job));
        }
        lens_cv.notify_one();
    }

    void populate_token_probs(const target_step_rows & rows, const server_slot & slot, completion_token_output & result,
            bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(rows.sample(idx), llama_vocab_n_tokens(vocab), n_probs_request);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void reject_pool_pressure(server_slot & slot) {
        ++metrics.requests_rejected_pool_pressure_total;
        prepared_prompts.cancel(slot.task->id);
        send_error(slot, "The shared KV pool is full. Retry the request.", ERROR_TYPE_POOL_PRESSURE);
        slot.release();
        slot.prompt_clear();
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        if (!is_progress && !is_begin && slot.task->response_sent_tokens) {
            slot.task->response_sent_tokens->store(true); // this response's body now holds generated text
        }
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
            if (is_progress) {
                res->tokens.assign(1, tkn.tok);
            } else {
                res->tokens.swap(slot.pending_tokens);
            }
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // Streaming probabilities cover the latest token, even if UTF-8 buffering groups multiple IDs.
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->stats = slot.stats;
        }

        queue_results.send(std::move(res));
    }

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<server_task_result_tts>();

        res->id          = slot.task->id;
        res->index       = slot.task->index;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // A token limit can leave IDs whose UTF-8 text is still incomplete.
        if (slot.task->params.stream) {
            res->content     = {};
            res->tokens.swap(slot.pending_tokens);
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->stats           = slot.stats;
        res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        queue_results.send(std::move(res));
    }

    void send_embedding(const target_step_rows & rows, const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = rows.embedding(i);
            } else {
                embd = rows.output.seq_embedding(slot.id);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const target_step_rows & rows, const server_slot & slot, const common_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<server_task_result_decision>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const auto & decision = slot.task->decision;

        if (decision.pooled) {
            size_t n_scores = 0;
            const float * embd = rows.output.seq_embedding(slot.id, &n_scores);
            if (embd == nullptr) {
                send_error(slot, "failed to get the class scores", ERROR_TYPE_SERVER);
                return;
            }
            res->scores.assign(embd, embd + n_scores);
        } else if (!decision.labels.empty()) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            const size_t  n_out   = decision.label_groups.empty() ? decision.labels.size() : decision.label_groups.size();
            GGML_ASSERT(decision.label_pos.empty() || decision.label_pos.size() == n_out);
            size_t i = 0;
            for (size_t o = 0; o < n_out; o++) {
                const int32_t i_out  = decision.label_pos.empty() ? i_batch : i_batch - (slot.task->n_tokens() - 1 - decision.label_pos[o]);
                const float * logits = rows.logits(i_out);
                if (logits == nullptr) {
                    send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
                    return;
                }
                const size_t n = decision.label_groups.empty() ? 1 : decision.label_groups[o];
                GGML_ASSERT(n > 0 && i + n <= decision.labels.size());
                float score = -INFINITY;
                for (size_t j = i; j < i + n; j++) {
                    GGML_ASSERT(decision.labels[j] >= 0 && decision.labels[j] < n_vocab);
                    score = std::max(score, logits[decision.labels[j]]);
                }
                res->scores.push_back(score);
                i += n;
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.size(); ++i) {
                if (batch.tokens[i].output && batch.tokens[i].seq_id == slot.id) {
                    idx.push_back(i);
                }
            }
            const int32_t pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? rows.embedding(idx[i]) : nullptr;
            };

            // joint head (decision model): the scores are the first rows
            for (int32_t i = 0; i < decision.n_scores; i++) {
                const float * embd = i < (int32_t) idx.size() ? rows.embedding(idx[i]) : nullptr;
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = llama_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
            GGML_ASSERT(decision.column >= 0 && decision.column < n_embd_out);

            for (const int32_t marker : decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", ERROR_TYPE_SERVER);
                    return;
                }
                if (decision.pointer < 0) {
                    res->scores.push_back(embd[decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        SLT_DBG(slot, "%s", "sending decision result\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const target_step_rows & rows, const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = rows.output.seq_embedding(slot.id);
            if (embd == NULL) {
                embd = rows.embedding(i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    // idle slots that lose the least by being reused: empty slots first, then already-cached slots while saving, then lowest victim cost
    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (auto & slot : slots) {
            if (slot.id != exclude_id_slot && !slot.is_processing() && !is_slot_saving(slot.id) && !slot.copy_pending()) {
                free_slots.push_back(&slot);
            }
        }

        const int64_t t_now = ggml_time_us();
        const bool save_busy = prompt_cache && prompt_cache->is_saving();
        std::stable_sort(free_slots.begin(), free_slots.end(), [this, t_now, save_busy](const server_slot * a, const server_slot * b) {
            if ((a->prompt.n_tokens() == 0) != (b->prompt.n_tokens() == 0)) {
                return a->prompt.n_tokens() == 0;
            }
            if (save_busy) {
                const bool a_saved = is_slot_already_saved(*a);
                const bool b_saved = is_slot_already_saved(*b);
                if (a_saved != b_saved) {
                    return a_saved;
                }
            }
            return a->is_victim_before(*b, t_now);
        });

        free_slots.resize(std::min(free_slots.size(), n_slots_needed));

        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            // keep the state that the child task is about to overwrite
            if (prompt_cache && slot->prompt_save(*prompt_cache) == server_prompt_cache_result::saved) {
                prompt_cache->update();
            }

            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    // pinned: placed on request [--checkpoint-every], exempt from the min-step thinning below
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max, bool pinned = false) {
        const int id_task = slot.task->id;

        // evict checkpoints within min-step of a previous checkpoint, unless they were
        // created by the current task or pinned
        // only when the list is full, otherwise short prompts keep just the oldest checkpoint
        int64_t last = -1;
        for (auto it = slot.prompt.checkpoints.begin();
                slot.prompt.checkpoints.size() + 1 >= (size_t) params_base.n_ctx_checkpoints &&
                it != slot.prompt.checkpoints.end(); ) {
            const auto & cur = **it;
            if (cur.id_task != id_task && !cur.pinned && last >= 0 && cur.n_tokens <= last + params_base.checkpoint_min_step) {
                SLT_TRC(slot, "erasing context checkpoint too close to an earlier one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                        cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

                slot.checkpoint_spare(*it);
                it = slot.prompt.checkpoints.erase(it);
                continue;
            }

            last = cur.n_tokens;
            ++it;
        }

        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            // make room for the new checkpoint, if needed
            const auto & cur = *slot.prompt.checkpoints.front();

            SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

            slot.checkpoint_spare(slot.prompt.checkpoints.front());
            slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
        }

        // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                if ((*it)->n_tokens == n_tokens_new) {
                    SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", (*it)->n_tokens);
                    slot.checkpoint_spare(*it);
                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        }

        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *ckpt;

        // buffers the pool keeps, or the slot's spare: update_tgt and update_dft resize them to the state and copy it in
        bool kept = false;
        if (slot.ckpt_buffers) {
            kept = slot.ckpt_buffers->take(cur.data_tgt, cur.data_dft);
        } else {
            kept = !slot.ckpt_spare_tgt.empty();
            cur.data_tgt.swap(slot.ckpt_spare_tgt);
            cur.data_dft.swap(slot.ckpt_spare_dft);
        }

        cur.id_task = id_task;
        cur.pinned  = pinned;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

        // every slot waits while these copy the state to host memory: the line below says how long each took.
        // LLAMA_RS_STAGE_ROWS=N: the target's state is copied to one of N spare rows on the devices and a thread of
        // the context copies it to the checkpoint from there, while this slot and the others go on decoding
        const int64_t t_start = ggml_time_us();
        int32_t staged = -1;
        if (llama_state_staged_rows(ctx_tgt) > 0) {
            const llama_state_seq_plan_ptr plan(llama_state_seq_plan_init(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
            const size_t size = llama_state_seq_plan_size(plan.get());
            cur.data_tgt.resize(size);
            const size_t n = plan ? llama_state_seq_get_data_plan_staged(ctx_tgt, plan.get(), cur.data_tgt.data(), size, &staged) : 0;
            if (n != size) {
                GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", size, n);
            }
            if (staged >= 0) {
                slot.ckpt_staged.push_back(staged);
            }
        } else {
            cur.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        }
        const int64_t t_tgt = ggml_time_us();
        cur.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        const int64_t t_dft = ggml_time_us();
        // stash the draft's speculative state with the checkpoint
        common_speculative_get_state(spec.get(), slot.id, cur.data_spec);
        const int64_t t_spec = ggml_time_us();

        if (slot.ckpt_buffers) {
            slot.ckpt_buffers->made(cur.data_tgt.size(), cur.data_dft.size());
        }

        slot.prompt.checkpoints.push_back(std::move(ckpt));

        static const size_t ckpt_ram_cap = (size_t) ggml_env_int("LLAMA_CHECKPOINT_RAM_MIB") * 1024 * 1024;
        if (ckpt_ram_cap > 0) {
            auto total_ckpt_bytes = [&]() {
                std::unordered_set<const common_prompt_checkpoint *> seen;
                size_t total = 0;
                for (const auto & s : slots) {
                    for (const auto & c : s.prompt.checkpoints) {
                        if (c && seen.insert(c.get()).second) {
                            total += c->size();
                        }
                    }
                }
                return total;
            };
            while (total_ckpt_bytes() > ckpt_ram_cap) {
                server_slot * victim_slot = nullptr;
                for (auto & s : slots) {
                    const size_t min_keep = (&s == &slot) ? 1 : 0;
                    if (s.prompt.checkpoints.size() <= min_keep) {
                        continue;
                    }
                    if (!victim_slot || s.t_last_used < victim_slot->t_last_used) {
                        victim_slot = &s;
                    }
                }
                if (!victim_slot) {
                    break;
                }
                const auto & old = *victim_slot->prompt.checkpoints.front();
                SLT_WRN(*victim_slot, "evicting checkpoint for LLAMA_CHECKPOINT_RAM_MIB cap (n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                        old.n_tokens, (float) old.size() / 1024 / 1024);
                victim_slot->checkpoint_spare(victim_slot->prompt.checkpoints.front());
                victim_slot->prompt.checkpoints.erase(victim_slot->prompt.checkpoints.begin());
            }
        }

        SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB, %s buffers, "
                "%.2f ms: target %.3f MiB %.2f%s, draft %.3f MiB %.2f, speculative %.2f)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024, kept ? "kept" : "new",
                (t_spec - t_start) / 1000.0,
                (float) cur.data_tgt.size() / 1024 / 1024, (t_tgt - t_start) / 1000.0, staged >= 0 ? " to a spare row" : "",
                (float) cur.data_dft.size() / 1024 / 1024, (t_dft - t_tgt) / 1000.0,
                (t_spec - t_dft) / 1000.0);
    }

    // checkpoints are appended to the slot save file, after the llama state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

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

    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    template <typename Buf>
    static void ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // returns false if the appendix could not be written completely
    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, const server_prompt & prompt, size_t & n_written) const {
        n_written = 0;
        if (prompt.checkpoints.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        const uint32_t count   = (uint32_t) prompt.checkpoints.size();
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto & ckpt : prompt.checkpoints) {
            const auto & cur = *ckpt;
            ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
            ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
            ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
            ckpt_write_buf(ofs, cur.data_tgt,  n_written);
            ckpt_write_buf(ofs, cur.data_dft,  n_written);
            ckpt_write_buf(ofs, cur.data_spec, n_written);
        }
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const {
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset; // bytes after the llama state payload
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        uint32_t count   = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
            return 0;
        }
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
            !ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
            SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::list<std::shared_ptr<common_prompt_checkpoint>> checkpoints;
        for (uint32_t i = 0; i < count; ++i) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            auto & cur = *ckpt;
            cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
            if (!ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
                !ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
                !ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
                !ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
                SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
            if (cur.data_tgt.empty()) {
                SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            checkpoints.push_back(std::move(ckpt));
            if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                checkpoints.pop_front();
            }
        }
        // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
        if (ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back()->data_dft.empty()) {
            const bool ok = checkpoints.back()->load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
            if (!ok) {
                SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
                for (auto & cur : checkpoints) {
                    cur->clear_dft();
                }
            }
        }
        slot.prompt.checkpoints.assign(checkpoints.begin(), checkpoints.end());
        SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
        return n_read;
    }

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

    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (ctx_dft != nullptr) {
            const llama_state_seq_plan_ptr plan(llama_state_seq_plan_init(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE));
            data_dft.resize(llama_state_seq_plan_size(plan.get()));
            if (plan) {
                llama_state_seq_get_data_plan(ctx_dft, plan.get(), data_dft.data(), data_dft.size(), false);
            }
        }
        common_speculative_get_state(spec.get(), slot.id, data_spec);
        return append_slot_draft(filepath, slot, data_dft, data_spec, n_written);
    }

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const {
        if (ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
        }
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
            return 0;
        }
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
            !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        if (!data_dft.empty()) {
            if (ctx_dft == nullptr ||
                llama_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                if (ctx_dft != nullptr) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                }
                SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
                return n_read;
            }
        }
        if (!data_spec.empty()) {
            common_speculative_set_state(spec.get(), slot.id, data_spec);
        }
        SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
        return n_read;
    }

    static size_t save_parked_slot_payload(const std::string & filepath, const std::vector<char> & packed,
            const server_state_bytes & state) {
        // The RAM format prefixes the same KV payload with io_magic and the source sequence id.
        constexpr uint32_t cache_magic = 0xaf143cd8;
        constexpr size_t cache_header_size = sizeof(cache_magic) + sizeof(llama_seq_id);
        uint32_t magic;
        if (state.size() <= cache_header_size) {
            return 0;
        }
        std::memcpy(&magic, state.data(), sizeof(magic));
        if (magic != cache_magic) {
            return 0;
        }

        std::ofstream ofs(filepath, std::ios::binary);
        if (!ofs) {
            return 0;
        }
        const uint32_t header[] = {
            LLAMA_STATE_SEQ_MAGIC, LLAMA_STATE_SEQ_VERSION, uint32_t(packed.size() / sizeof(llama_token))
        };
        size_t n_written = 0;
        ckpt_write(ofs, header, sizeof(header), n_written);
        ckpt_write(ofs, packed.data(), packed.size(), n_written);
        ckpt_write(ofs, state.data() + cache_header_size, state.size() - cache_header_size, n_written);
        return ofs.flush() ? n_written : 0;
    }

    void save_slot_file(const server_task & task, const server_slot & slot, const server_prompt_cache_state * parked = nullptr) {
        const auto & prompt = parked ? parked->prompt : slot.prompt;
        const int64_t t_start = ggml_time_us();

        std::string filename = task.slot_action.filename;
        std::string filepath = task.slot_action.filepath;

        std::vector<char> packed;
        try {
            packed = prompt.tokens.serialize();
        } catch (const std::exception & err) {
            send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
            return;
        }

        GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);
        const size_t nwrite = parked ? save_parked_slot_payload(filepath, packed, parked->data->main) :
            llama_state_seq_save_file(ctx_tgt, filepath.c_str(), slot.id,
                reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
        if (nwrite == 0) {
            send_error(task, "Unable to save slot", ERROR_TYPE_SERVER);
            return;
        }

        size_t nwrite_ckpt = 0;
        if (!parked) {
            slot.checkpoints_wait();
        }
        if (!save_slot_checkpoints(filepath, slot, prompt, nwrite_ckpt)) {
            send_error(task, "Unable to save slot: incomplete context checkpoints", ERROR_TYPE_SERVER);
            return;
        }

        size_t nwrite_dft = 0;
        const bool draft_saved = parked ? append_slot_draft(filepath, slot, parked->data->drft, parked->data->spec, nwrite_dft) :
            save_slot_draft(filepath, slot, nwrite_dft);
        if (!draft_saved) {
            send_error(task, "Unable to save slot: incomplete draft state", ERROR_TYPE_SERVER);
            return;
        }

        const int64_t t_end = ggml_time_us();
        const double t_save_ms = (t_end - t_start) / 1000.0;

        auto res = std::make_unique<server_task_result_slot_save_load>();
        res->id       = task.id;
        res->id_slot  = slot.id;
        res->filename = filename;
        res->is_save  = true;
        res->n_tokens = prompt.tokens.size();
        res->n_bytes  = nwrite + nwrite_ckpt + nwrite_dft;
        res->t_ms     = t_save_ms;
        queue_results.send(std::move(res));
    }

    void preempt_prefix_prefill(const server_task & task) {
        const auto can_preempt = [](const server_slot & slot) {
            return (slot.state == SLOT_STATE_STARTED || slot.state == SLOT_STATE_PROCESSING_PROMPT) &&
                   slot.task->type == SERVER_TASK_TYPE_PREFIX_PIN_CREATE;
        };
        const auto preempt = [&](server_slot & slot) {
            server_task retry(SERVER_TASK_TYPE_PREFIX_PIN_CREATE);
            retry.id = slot.task->id;
            retry.t_enqueue = slot.task->t_enqueue;
            retry.tokens = slot.task->tokens.clone();
            slot.prompt_clear();
            slot.release();
            queue_tasks.defer(std::move(retry));
        };
        if (task.id_slot >= 0) {
            auto & named = slots[task.id_slot];
            if (can_preempt(named)) {
                preempt(named);
            } else if (named.is_processing()) {
                return;
            }
        }
        const size_t needed = 1 + task.child_tasks.size();
        size_t ready = std::count_if(slots.begin(), slots.end(), [&](const auto & slot) { return is_slot_ready(slot.id); });
        if (ready < needed) {
            for (auto & slot : slots) {
                if (can_preempt(slot)) {
                    preempt(slot);
                    if (++ready == needed) {
                        break;
                    }
                }
            }
        }
    }

    static server_prompt_frontier queued_prompt_key(const server_task & task) {
        return {task.id, -1, 0, 0};
    }

    static server_prompt_frontier bound_prompt_key(const server_slot & slot) {
        // The queue ID is monotonic and is also this slot's incarnation for this tenant.
        return {slot.task->id, slot.id, (uint64_t) slot.task->id + 1,
            (size_t) slot.prompt.n_tokens(), slot.prompt_revision};
    }

    static bool has_known_text_prompt(const server_task & task) {
        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_DECISION:
                return !task.cli && !task.tokens.has_media();
            default:
                return false;
        }
    }

    void prepare_arriving_prompt(const server_task & task) {
        if (has_known_text_prompt(task)) {
            llama_tokens buf;
            const auto & tokens = task.tokens.get_text_tokens(buf);
            prepared_prompts.add(queued_prompt_key(task), tokens.data(), tokens.size(), llama_vocab_n_tokens(vocab), task.need_embd());
        }
    }

    void prepare_bound_prompt(const server_slot & slot) {
        const auto key = bound_prompt_key(slot);
        if (!has_known_text_prompt(*slot.task) || prepared_prompts.find(key)) {
            return;
        }
        std::optional<int32_t> common_prefix;
        if (slot.state == SLOT_STATE_STARTED && slot.task->params.cache_prompt && !slot.task->is_stateless()) {
            common_prefix = slot.prompt.tokens.get_common_prefix(slot.task->tokens);
        }
        prepared_prompts.add(key, nullptr, slot.task->tokens.size(), 0, slot.need_embd(), common_prefix);
    }

    void prepare_independent_prompts() {
        std::vector<bool> already_bound(slots.size());
        for (const auto & row : batch.tokens) {
            already_bound[row.id_slot] = true;
        }
        for (size_t i = 0; i < slots.size(); ++i) {
            const auto & slot = slots[(prompt_cursor + i) % slots.size()];
            if (!already_bound[slot.id] && (slot.state == SLOT_STATE_STARTED || slot.state == SLOT_STATE_PROCESSING_PROMPT)) {
                prepare_bound_prompt(slot);
            }
        }
    }

    // Returns false to decline the task until the current decode is done.
    bool process_single_task(server_task && task, bool is_yielding) {
        if (is_yielding && awaiting_target_from >= 0) {
            if (task.type == SERVER_TASK_TYPE_CANCEL) {
                prepared_prompts.cancel(task.id_target);
                step_cancellations.insert(task.id_target);
                return false; // release physical state only after the step completes
            }
        }
        // Other tasks may change live context state and must wait for the execution boundary.
        if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET) {
            SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

        // Ordinary ingress, after the step that was outstanding is done: describe the arriving prompt for its bind.
        if (!is_yielding) {
            prepare_arriving_prompt(task);
        }

        if (task.id_slot != -1 && !slots.empty()) {
            task.id_slot = (int) ((size_t) task.id_slot % slots.size());
        }

        const bool owns_ready_wake = (ready_wake_task_id >= 0 && task.id == ready_wake_task_id);
        if (owns_ready_wake) {
            ready_wake_task_id = -1;
        }
        struct ready_wake_guard {
            server_context_impl * self;
            bool active;
            ~ready_wake_guard() {
                if (!active) {
                    return;
                }
                if (self->ready_wake_slot >= 0 && !self->is_slot_ready(self->ready_wake_slot)) {
                    self->clear_ready_wake_slot();
                }
                self->advance_ready_wake();
            }
        } wake_guard { this, owns_ready_wake };

        if ((task.type == SERVER_TASK_TYPE_PREFIX_PIN_CREATE || task.type == SERVER_TASK_TYPE_PREFIX_PIN_LIST ||
                task.type == SERVER_TASK_TYPE_PREFIX_PIN_DROP) && !prefix_pins_enabled()) {
            send_error(task, "Prefix pins require a unified host prompt cache", ERROR_TYPE_NOT_SUPPORTED);
            return true;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_REALTIME:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:
                {
                    if (task.need_sampling() && !decision.can_generate()) {
                        prepared_prompts.cancel(task.id);
                        send_error(task, "This model is a decision model without text generation, use /v1/systemone", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    if (prefix_pins_enabled()) {
                        preempt_prefix_prefill(task);
                    }
                    bool saved_prompt = false;
                    server_slot * slot = get_available_slot(task, saved_prompt);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        std::vector<server_slot *> child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            task.deferred_need_children = true;
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            prepared_prompts.cancel(id_task);
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        slot->prefix_source = {};
                        prepared_prompts.cancel(id_task);
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        if (slot->id == id_slot_copied) {
                            slot->prompt_clear(); // the copy was for this task: the slot is empty again
                        }
                        break; // drop the task
                    }

                    on_slot_launched(slot->id);

                    if (!slot->task->is_parent()) {
                        if (slot->prefix_source.pin) {
                            slot->state = SLOT_STATE_WAIT_OTHER;
                        } else {
                            share_active_prefix(*slot, saved_prompt);
                        }
                    }

                    if (params_base.cache_idle_slots && !idle_offload_enabled()) {
                        for (auto & slot : slots) {
                            if (is_slot_ready(slot.id)) {
                                SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

                                // wait as prompt_save does: the cache shares the checkpoints, and one can still be copying
                                slot.checkpoints_wait();
                                const auto saved = prompt_cache->save_idle(slot.prompt, slot.ctx_tgt, slot.ctx_dft,
                                        slot.spec, slot.id, slot.idle_cache_refusal);
                                const bool recoverable = saved == server_prompt_cache_result::saved ||
                                                         saved == server_prompt_cache_result::already_cached;
                                if (recoverable) {
                                    SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                                }
                                if (params_base.kv_unified && recoverable) {
                                    // [TAG_IDLE_SLOT_CLEAR]
                                    slot.prompt_clear();
                                } else if (!slot.prompt.tokens.empty()) {
                                    SLT_TRC(slot, "cache_idle action=retain reason=%s\n", server_prompt_cache_result_name(saved));
                                }
                            }
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    prepared_prompts.cancel(task.id_target);
                    if (task.id_target == ready_wake_task_id) {
                        ready_wake_task_id = -1;
                        advance_ready_wake();
                    }
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else if (slot->rt) {
                        // a cancel acts now, everything else runs after what is already queued
                        if (task.params.control_action == SERVER_CONTROL_ACTION_RESPONSE_CANCEL) {
                            slot->rt->cancel();
                        } else {
                            slot->rt->push({
                                task.params.control_action,
                                std::move(task.params.control_text),
                                std::move(task.params.control_audio),
                                task.params.control_response,
                            });
                        }
                        slot->audio_wait = false;
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                const int32_t ret = mtmd_audio_stream_flush(stream, task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END);
                                // a non-final commit completes its item once the rows of its audio are decoded
                                if (ret == 0 && task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT) {
                                    slot->audio_commit_rows.push_back(mtmd_audio_stream_get_n_rows_flushed(stream));
                                }
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->metrics             = metrics;
                    for (const auto & slot : slots) {
                        res->n_slots_resident += !slot.prompt.tokens.empty();
                        res->n_slots_idle += !slot.is_processing();
                        res->n_slots_offloaded += prompt_cache && slot.offloaded_claim && prompt_cache->contains(slot.offloaded_claim->snapshot);
                    }
                    if (prompt_cache) {
                        res->prompt_cache_bytes = prompt_cache->size();
                        res->prompt_cache_entries = prompt_cache->n_entries();
                        res->prompt_cache_pins = prompt_cache->n_pins();
                        res->prompt_cache_pin_bytes = prompt_cache->pin_bytes();
                        res->prompt_cache_stats = prompt_cache->stats;
                    }

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_PREFIX_PIN_LIST:
                reply_prefix_pin(task.id, prompt_cache->list_pins());
                break;
            case SERVER_TASK_TYPE_PREFIX_PIN_DROP:
                if (prompt_cache->drop_pin(task.prefix_pin_id)) {
                    reply_prefix_pin(task.id, {{ "id", task.prefix_pin_id }});
                } else {
                    send_error(task, "Unknown prefix pin", ERROR_TYPE_NOT_FOUND);
                }
                break;
            case SERVER_TASK_TYPE_PREFIX_PIN_CREATE:
                {
                    const auto lora = get_task_lora(task);
                    if (lora_all_alora(lora) || !decision.can_generate() || !task.tokens.validate(ctx_tgt)) {
                        send_error(task, "Pin requires valid text tokens and a generative model without active aLoRA",
                                ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    const server_prompt prefix { task.tokens.clone(), {}, task.n_tokens(), lora };
                    if (const auto * pin = prompt_cache->find_pin(prefix, true)) {
                        reply_prefix_pin(task.id, pin->pin_json());
                        break;
                    }
                    const auto free_slots = get_free_slots(1, -1);
                    if (free_slots.empty()) {
                        queue_tasks.defer(std::move(task));
                        break;
                    }
                    auto & slot = *free_slots.front();
                    if (!slot.prompt.tokens.empty()) {
                        const auto saved = slot.prompt_save(*prompt_cache, nullptr, true, true);
                        if (wait_for_save(task, slot.id, saved)) {
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                        slot.prompt_clear();
                    }
                    launch_slot_with_task(slot, std::move(task));
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();

                    int n_idle_slots = 0;

                    std::vector<int32_t> pending_rows(slots.size());
                    if (awaiting_target_from >= 0) {
                        for (int32_t i = awaiting_target_from; i < batch.size(); ++i) {
                            ++pending_rows[batch.tokens[i].id_slot];
                        }
                    }
                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot.to_json(slots_debug == 0, pending_rows[slot.id]));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (!is_slot_ready(id_slot)) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        task.id_slot = slot->id;
                        task.wait_save = prompt_cache ? prompt_cache->saving_key(slot->id) : std::nullopt;
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (!slot->prompt.tokens.empty() && llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot->id) >= 0) {
                        save_slot_file(task, *slot);
                        break;
                    }
                    const auto * parked = prompt_cache && slot->offloaded_claim ?
                        prompt_cache->find_snapshot(slot->offloaded_claim->snapshot) : nullptr;
                    if (!parked) {
                        send_error(task, "Unable to save slot: no resident or offloaded state", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    save_slot_file(task, *slot, parked);
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (!is_slot_ready(id_slot)) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        task.id_slot = slot->id;
                        task.wait_save = prompt_cache ? prompt_cache->saving_key(slot->id) : std::nullopt;
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    slot->idle_cache_refusal = {};
                    auto claim = std::move(slot->offloaded_claim);
                    slot->prefix_share_group.reset();

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    size_t nread = 0;
                    try {
                        size_t n_packed = 0;
                        llama_tokens packed;
                        nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, nullptr, 0, &n_packed);
                        if (nread != 0) {
                            packed.resize(std::max<size_t>(1, n_packed));
                            nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, packed.data(), packed.size(), &n_packed);
                        }
                        if (nread == 0) {
                            throw std::runtime_error("No available space in KV cache or invalid slot save file");
                        }
                        packed.resize(n_packed);

                        server_tokens restored = server_tokens::deserialize(packed, mctx != nullptr);

                        if (restored.empty()) {
                            throw std::runtime_error("Slot save file has no prompt state");
                        }
                        if (restored.size() > (size_t) slot->n_ctx) {
                            throw std::runtime_error("Restored prompt does not fit in the slot context");
                        }

                        if (!restored.validate(ctx_tgt)) {
                            throw std::runtime_error("Invalid tokens in slot save file");
                        }

                        slot->checkpoints_wait();
                        slot->prompt.clear();
                        slot->prompt.tokens = std::move(restored);
                    } catch (const std::exception & err) {
                        slot->prompt_clear();
                        slot->offloaded_claim = std::move(claim);
                        send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    // nread is the end offset of the llama state payload within the file
                    const size_t nread_ckpt = load_slot_checkpoints(filepath, nread, *slot);
                    const size_t nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, *slot);
                    if (prompt_cache) {
                        prompt_cache->erase_snapshot_claim(claim);
                    }

                    const int64_t t_end = ggml_time_us();
                    slot->t_last_used = t_end;
                    slot->t_idle_offload_retry = 0;
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nread + nread_ckpt + nread_dft;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (!is_slot_ready(id_slot)) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        task.id_slot = slot->id;
                        task.wait_save = prompt_cache ? prompt_cache->saving_key(slot->id) : std::nullopt;
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    size_t n_erased = slot->prompt.tokens.size();
                    if (prompt_cache) {
                        n_erased += prompt_cache->erase_snapshot_claim(slot->offloaded_claim);
                    }
                    slot->prompt_clear();

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
        }

        return true;
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (int pass = 0; pass < 2; ++pass) {
            for (auto & slot : slots) {
                const bool is_child = slot.is_processing() && slot.task->is_child();
                if (is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot);
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot->release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                prepared_prompts.cancel(slot.task->id);
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();
            }
        }
    }

    // Cells a request may still take for its generated tokens, held back from admissions on a unified pool
    // [--kv-unified-growth-reserve]: the rest of n_predict, at most the reserve. A request that named no limit
    // (n_predict -1, a live transcription) reserves one row: reserving its whole context would let one such
    // request hold the pool against every other, and the breaker ends it by length rather than by an error.
    int64_t growth_reserve(const server_slot & slot) const {
        if (!slot.task->need_sampling()) {
            return 0;
        }
        const int64_t rem = std::min<int64_t>(slot.n_remaining(),
                slot.n_ctx - std::max<int64_t>(slot.task->n_tokens(), slot.prompt.n_tokens()));
        return std::max<int64_t>(1, std::min<int64_t>(rem, params_base.kv_unified_growth_reserve));
    }

    // An error ends a whole HTTP response. It may be sent only to a request that has streamed nothing and shares
    // its response with no other task: every task after a request's first (its later prompts, its n_cmpl children)
    // and any task with a generating sibling is held or ended by length instead.
    // An error may be sent to a request only when it cannot cut text already delivered. A response that is one
    // object (anything not streaming, and every embedding, rerank or decision) takes an error in place of itself,
    // so it always may. A streaming completion may not once it has sent a token, nor once any task of the same
    // response has (the flag outlives the slot that sent it), and a response made of several tasks may not at
    // all: a sibling can send its first token at any moment. Those are held, or ended by length.
    bool can_fail(const server_slot & slot) const {
        const auto & task = *slot.task;
        if (!task.params.stream || !task.need_sampling()) {
            return true;
        }
        if (slot.stats.n_gen > 0) {
            return false;
        }
        if (task.response_sent_tokens && task.response_sent_tokens->load()) {
            return false;
        }
        return task.id_request < 0;
    }

    // the waiter cannot start until the slot it waits for has run: a child of its parent's task, or a request
    // taking a copy of another slot's prefix
    static bool waits_for(const server_slot & waiter, const server_slot & slot) {
        return waiter.task->id_parent == slot.task->id ||
            (waiter.prefix_source.slot == slot.id && waiter.prefix_source.task == slot.task->id);
    }

    // the newest admitting slot, or the newest stalled generator: one that has streamed no text before one that has
    server_slot * newest_slot(bool admitting) {
        server_slot * newest = nullptr;
        for (auto & slot : slots) {
            if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                continue;
            }
            if (admitting ? slot.state == SLOT_STATE_GENERATING : !pool_stalled_tasks.count(slot.task->id)) {
                continue;
            }
            if (!can_fail(slot) && (admitting || slot.state != SLOT_STATE_GENERATING)) {
                // its response cannot take an error, and only a generation can be ended by length instead:
                // a prompt still being read is held, and the batch is split or retried around it
                continue;
            }
            if (!newest || std::make_tuple(!can_fail(slot), slot.stats.t_launched, slot.task->id) >
                    std::make_tuple(!can_fail(*newest), newest->stats.t_launched, newest->task->id)) {
                newest = &slot;
            }
        }
        return newest;
    }

    server_slot * untried_generator() {
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_GENERATING && !slot.audio_wait &&
                    slot.task->type != SERVER_TASK_TYPE_TTS && slot.task->type != SERVER_TASK_TYPE_REALTIME &&
                    !pool_stalled_tasks.count(slot.task->id)) {
                return &slot;
            }
        }
        return nullptr;
    }

    // Keep decoded rows and remap the output indices of the remaining rows.
    void prune_batch(int32_t off, llama_seq_id hold = -1) {
        std::vector<int32_t> remap(batch.size() - off, -1);
        int32_t dst = off;
        for (int32_t i = off; i < batch.size(); ++i) {
            const auto & row = batch.tokens[i];
            if (row.id_slot != hold && slots[row.id_slot].is_processing()) {
                remap[i - off] = dst;
                batch.tokens[dst++] = row;
            }
        }
        for (auto & slot : slots) {
            if (slot.i_batch >= off) {
                slot.i_batch = remap[slot.i_batch - off];
            }
            for (auto & i : slot.spec_i_batch) {
                if (i >= off) {
                    i = remap[i - off];
                }
            }
        }
        batch.tokens.resize(dst);
    }

    void hold_generation(server_slot & slot, int32_t off) {
        int32_t n_removed = 0;
        for (int32_t i = off; i < batch.size(); ++i) {
            const auto & row = batch.tokens[i];
            if (row.id_slot == slot.id) {
                ++n_removed;
                if (row.i_embd >= 0) {
                    const auto * data = batch.embd.data() + (size_t) row.i_embd * batch.n_embd;
                    if (n_removed == 1) {
                        slot.inp_embd.clear();
                    }
                    slot.inp_embd.insert(slot.inp_embd.end(), data, data + batch.n_embd);
                }
            }
        }
        // Preparation failed before evaluation, so only the prompt's queued rows need to be undone.
        slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_removed);
        slot.spec_i_batch.clear();
        if (slot.state == SLOT_STATE_DONE_PROMPT) {
            // Its last prompt rows were taken back, so the prompt is unfinished again. A slot left in
            // DONE_PROMPT only moves on when it has a row in the batch, and it has none now: the next pass has
            // to queue these tokens again.
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        }
        prune_batch(off, slot.id);
    }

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

    // 0 = no outputs, 1 = last token output only, 2 = all tokens output, -1 = other
    int prompt_run_output_kind(int32_t start, int32_t stop) const {
        const int32_t width = stop - start;
        if (width <= 0) {
            return -1;
        }
        int32_t n_out = 0;
        for (int32_t i = start; i < stop; ++i) {
            n_out += batch.tokens[i].output ? 1 : 0;
        }
        if (n_out == 0) {
            return 0;
        }
        if (n_out == 1 && batch.tokens[stop - 1].output) {
            return 1;
        }
        if (n_out == width) {
            return 2;
        }
        return -1;
    }

    // Group independent ready splittable text prompt chunks by (width, output layout) while preserving
    // first-appearance group order and within-group fair order.
    void group_prompt_chunks(int32_t off_start, int32_t off_end) {
        if (params_base.n_prompt_chunk <= 0 || batch.has_embd() || off_end - off_start <= 1) {
            return;
        }

        struct run_info {
            int32_t start;
            int32_t stop;
            int32_t id_slot;
            int32_t width;
            int     out_kind;
            bool    eligible;
        };

        std::vector<run_info> runs;
        for (int32_t i = off_start; i < off_end;) {
            const int32_t id_slot = batch.tokens[i].id_slot;
            const bool is_prompt  = batch.tokens[i].is_prompt;
            int32_t j = i + 1;
            while (j < off_end && batch.tokens[j].is_prompt == is_prompt && batch.tokens[j].id_slot == id_slot) {
                ++j;
            }
            const int out_kind = is_prompt ? prompt_run_output_kind(i, j) : -1;
            bool eligible = is_prompt && out_kind >= 0 && id_slot >= 0 && (size_t) id_slot < slots.size();
            if (eligible) {
                const auto & slot = slots[id_slot];
                eligible = slot.can_split() && slot.task &&
                    !slot.task->is_parent() && !slot.task->is_child() &&
                    slot.task->decision.order.empty() &&
                    slot.task->decision.group.empty() &&
                    slot.task->decision.label_pos.empty() &&
                    slot.spec_i_batch.empty();
            }
            for (int32_t k = i; eligible && k < j; ++k) {
                eligible = batch.tokens[k].i_embd < 0;
            }
            runs.push_back({ i, j, id_slot, j - i, out_kind, eligible });
            i = j;
        }

        for (size_t r0 = 0; r0 < runs.size();) {
            if (!runs[r0].eligible) {
                ++r0;
                continue;
            }
            size_t r1 = r0 + 1;
            std::set<int32_t> seen_slots = { runs[r0].id_slot };
            while (r1 < runs.size() && runs[r1].eligible && seen_slots.insert(runs[r1].id_slot).second) {
                ++r1;
            }
            if (r1 - r0 >= 2) {
                std::map<std::pair<int32_t, int>, size_t> first_pos;
                std::vector<size_t> order;
                order.reserve(r1 - r0);
                for (size_t r = r0; r < r1; ++r) {
                    first_pos.emplace(std::make_pair(runs[r].width, runs[r].out_kind), r);
                    order.push_back(r);
                }
                std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    return first_pos[{ runs[a].width, runs[a].out_kind }] <
                           first_pos[{ runs[b].width, runs[b].out_kind }];
                });
                bool changed = false;
                for (size_t k = 0; k < order.size(); ++k) {
                    if (order[k] != r0 + k) {
                        changed = true;
                        break;
                    }
                }
                if (changed) {
                    const int32_t seg_start = runs[r0].start;
                    const int32_t seg_end   = runs[r1 - 1].stop;
                    std::vector<server_batch::token> tmp;
                    tmp.reserve(seg_end - seg_start);
                    int32_t dst = seg_start;
                    for (size_t r : order) {
                        const auto & run = runs[r];
                        auto & slot = slots[run.id_slot];
                        if (slot.i_batch >= run.start && slot.i_batch < run.stop) {
                            slot.i_batch = dst + (slot.i_batch - run.start);
                        }
                        tmp.insert(tmp.end(), batch.tokens.begin() + run.start, batch.tokens.begin() + run.stop);
                        dst += run.width;
                    }
                    std::copy(tmp.begin(), tmp.end(), batch.tokens.begin() + seg_start);
                }
            }
            r0 = r1;
        }
    }

    int32_t prepare_batch_view(int32_t off, int32_t n_max) {
        int32_t end = std::min(batch.size(), off + n_max);
        if (params_base.n_prompt_chunk > 0 || (spec && common_speculative_dspark_adaptive(spec.get()) && !batch.tokens[off].is_prompt)) {
            const bool is_prompt = batch.tokens[off].is_prompt;
            for (int32_t i = off + 1; i < end; ++i) {
                if (batch.tokens[i].is_prompt != is_prompt) {
                    end = i;
                    break;
                }
            }
            if (is_prompt && slots[batch.tokens[off].id_slot].can_split()) {
                // Do not spread a physical batch across every pending sequence. Keep whole,
                // equally sized prompt chunks with matching output layout together; a short tail gets its own view.
                const int32_t ubatch = llama_n_ubatch(ctx_tgt);
                const int32_t chunk = std::min(params_base.n_prompt_chunk, ubatch);
                end = std::min(end, off + ubatch / chunk * chunk);
                int32_t first_end = off + 1;
                while (first_end < end && batch.tokens[first_end].id_slot == batch.tokens[off].id_slot) {
                    ++first_end;
                }
                const int32_t width    = first_end - off;
                const int     out_kind = prompt_run_output_kind(off, first_end);
                for (int32_t i = first_end; i < end;) {
                    int32_t next = i + 1;
                    while (next < batch.size() && batch.tokens[next].is_prompt &&
                            batch.tokens[next].id_slot == batch.tokens[i].id_slot) {
                        ++next;
                    }
                    if (next > end || next - i != width ||
                            out_kind < 0 || prompt_run_output_kind(i, next) != out_kind) {
                        end = i;
                        break;
                    }
                    i = next;
                }
            }
        }
        for (auto & slot : slots) {
            if (slot.spec_i_batch.empty()) {
                continue;
            }
            const int32_t first = slot.spec_i_batch.front();
            const int32_t last  = slot.spec_i_batch.back();
            if (first >= end || last < end) {
                continue;
            }
            GGML_ASSERT(first >= off);
            if (first > off) {
                end = first;
                continue;
            }

            if (slot.spec_replay) {
                throw std::runtime_error("Context capacity is insufficient to replay the accepted prefix.");
            }

            // A failed memory reservation has not evaluated any tokens. Shorten this draft before retrying.
            const int32_t removed = last + 1 - end;
            SLT_WRN(slot, "shortening verification from %zu to %d tokens to fit the decode batch\n", slot.spec_i_batch.size(), end - off);
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - removed);
            slot.spec_draft_cut(end - off - 1);
            slot.spec_n_real = std::min(slot.spec_n_real, slot.spec_draft.size());
            slot.spec_i_batch.resize(end - off);
            if (slot.spec_draft.empty()) {
                slot.spec_i_batch.clear();
                slot.i_batch = off;
            }
            for (auto & other : slots) {
                if (other.i_batch > last) {
                    other.i_batch -= removed;
                }
                for (auto & idx : other.spec_i_batch) {
                    if (idx > last) {
                        idx -= removed;
                    }
                }
            }
            GGML_ASSERT(!batch.has_embd());
            batch.tokens.erase(batch.tokens.begin() + end, batch.tokens.begin() + last + 1);
        }
        return end - off;
    }

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);

        // complete the commits whose rows have their text sampled, before the new rows: their text goes to the next item
        const int64_t n_rows = mtmd_audio_stream_get_n_rows(slot.audio_stream.get());
        while (!slot.audio_commit_rows.empty() && slot.audio_commit_rows.front() <= n_rows) {
            slot.audio_commit_rows.pop_front();
            auto res = std::make_unique<server_task_result_cmpl_partial>();
            res->id                   = slot.task->id;
            res->index                = slot.task->index;
            res->n_decoded            = slot.stats.n_gen;
            res->n_prompt_tokens      = slot.task->n_tokens();
            res->res_type             = slot.task->params.res_type;
            res->oaicompat_model      = slot.task->params.oaicompat_model;
            res->oaicompat_cmpl_id    = slot.task->params.oaicompat_cmpl_id;
            res->audio_commit_drained = true;
            queue_results.send(std::move(res));
        }

        if (n > 0) {
            // new sequence (e.g. live ASR restart): drop the old one, the text goes on in a new line
            if (mtmd_audio_stream_is_seq_start(slot.audio_stream.get())) {
                slot.prompt_clear();
                if (slot.n_sent_text > 0) {
                    completion_token_output sep;
                    sep.tok          = LLAMA_TOKEN_NULL;
                    sep.text_to_send = "\n";
                    slot.generated.append(common_chat_input(sep.text_to_send));
                    slot.n_sent_text += sep.text_to_send.size();
                    send_partial_response(slot, sep, false);
                }
            }
            const float * rows = mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        // end of stream
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.release();
        return false;
    }

    bool update_slots() {
        // One server iteration may contain prompt work, retries or several sequence cycles.
        // Do not call it a decode cycle until its recorded phases and rows establish that.
        static std::atomic<uint64_t> trace_iteration{0};
        const uint64_t trace_id = common_decode_trace::enabled() ? ++trace_iteration : 0;
        common_decode_trace::range trace_scope([&] {
            return "stage=iteration iteration=" + std::to_string(trace_id);
        });
#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop
        {
            const bool all_idle = std::none_of(slots.begin(), slots.end(), [](const server_slot & slot) {
                return slot.is_processing() && !slot.audio_wait;
            });

            if (prompt_cache) {
                common_decode_trace::range trace_reap([&] {
                    return "stage=idle_reap iteration=" + std::to_string(trace_id);
                });
                prompt_cache->reap(false);
                wake_deferred_from_prompt_cache();
            }

            if (prefix_pins_enabled()) {
                for (auto & slot : slots) {
                    if (slot.state == SLOT_STATE_DONE_PROMPT && slot.i_batch < 0 && !slot.copy_pending() &&
                            slot.task->type == SERVER_TASK_TYPE_PREFIX_PIN_CREATE) {
                        finish_runtime_pin(slot, save_prefix_pin(slot));
                    }
                }
            }

            if (idle_offload_enabled()) {
                update_idle_offload();
            }

            if (all_idle) {
                pool_stalled_tasks.clear();
                SRV_TRC("%s", "all slots are idle\n");

                metrics_flush_idle();
                prompt_budget.idle();

                return false; // skip further processing

            }

        }

        // before the decode that samples the next tokens: a token accepted or a reasoning-end control since the last one
        // may have switched a grammar or a reasoning budget on
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                slot.release_backend_sampler_if_constrained();
            }
        }

        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            common_decode_trace::range trace_pre([&] {
                return "stage=pre_decode iteration=" + std::to_string(trace_id);
            });
            pre_decode(trace_id);
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return false;
        }

        // note: TTS slots bypass the shared batch entirely
        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
            return false;
        }

        // so do the realtime conversations
        try {
            process_realtime_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_realtime_slots() failed: %s\n", e.what());
            abort_all_slots("process_realtime_slots() failed: " + std::string(e.what()));
            return false;
        }

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
        }

        set_greedy_skip_lists();

        bool progressed = false;
        std::vector<int> held;
        int32_t n_batch = llama_n_batch(ctx_tgt);
        for (int32_t off = 0; off < batch.size();) {
            int32_t n_tokens = 0;
            int ret = 0;
            bool refused_before_issue = false;
            try {
                n_tokens = prepare_batch_view(off, n_batch);
                batch.render(off, n_tokens);
                ret = execute_target_step(off, trace_id, refused_before_issue);
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif
            } catch (const std::exception & e) {
                SRV_ERR("target step failed: %s\n", e.what());
                retire_cancelled_requests(batch.size());
                for (auto & slot : slots) {
                    if (slot.is_processing()) {
                        prepared_prompts.cancel(slot.task->id);
                        send_error(slot, e.what());
                        slot.release();
                        slot.prompt_clear();
                    }
                }
                break; // stop any further processing
            }

            if (ret == 1 && params_base.kv_unified) {
                if (try_clear_idle_slots()) {
                    continue;
                }
                if (auto * victim = newest_slot(true)) {
                    reject_pool_pressure(*victim);
                    prune_batch(off);
                } else if (n_tokens > 1) {
                    n_batch = n_tokens / 2;
                } else {
                    auto & slot = slots[batch.tokens[off].id_slot];
                    if (slot.is_processing()) {
                        held.push_back(slot.task->id);
                        hold_generation(slot, off);
                    } else {
                        prune_batch(off);
                    }
                    n_batch = llama_n_batch(ctx_tgt);
                }
                continue;
            }
            if (ret == 1 && n_tokens > 1) {
                n_batch = n_tokens / 2;
                continue;
            }
            if (ret != 0) {
                fail_batch(off, n_tokens, ret, refused_before_issue);
                prune_batch(off);
                n_batch = llama_n_batch(ctx_tgt);
                continue;
            }

            progressed = true;
            off += n_tokens;
            retire_cancelled_requests(off);
            n_batch = llama_n_batch(ctx_tgt);
        }

        bool wait_for_pool = false;
        if (progressed || held.empty()) {
            pool_stalled_tasks.clear();
        } else {
            const bool retry = !pool_stalled_tasks.empty();
            pool_stalled_tasks.insert(held.begin(), held.end());
            if (retry && !untried_generator()) {
                if (prompt_cache && prompt_cache->is_saving()) {
                    // Transfer completion or new work wakes the loop; don't spin on the blocked batch.
                    wait_for_pool = true;
                } else if (auto * victim = newest_slot(false)) {
                    if (!can_fail(*victim)) {
                        // the newest stalled generation whose response cannot take an error: end it where the pool
                        // ran out, as at the end of its context, and let the idle purge take its cells on the retry
                        SLT_WRN(*victim, "shared KV pool made no progress after retry; ending newest stream at the pool's capacity, n_gen = %d\n",
                                (int) victim->stats.n_gen);
                        ++metrics.requests_truncated_pool_pressure_total;
                        victim->truncated      = true;
                        victim->stop           = STOP_TYPE_LIMIT;
                        victim->has_next_token = false;
                        victim->print_timings();
                        send_final_response(*victim);
                        victim->release();
                        // the pool is full: its cells are needed now, so the conversation is not kept for reuse
                        victim->prompt_clear();
                    } else {
                        SLT_ERR(*victim, "%s", "shared KV pool made no progress after retry; rejecting newest generator\n");
                        reject_pool_pressure(*victim);
                    }
                    pool_stalled_tasks.clear();
                }
            }
        }
        // A successful decode can enter idle; the next update arms its offload deadline.
        return progressed || std::any_of(slots.begin(), slots.end(), [this, wait_for_pool](const server_slot & slot) {
            if (!slot.is_processing() || slot.state == SLOT_STATE_WAIT_OTHER || slot.audio_wait || slot.copy_pending()) {
                return false;
            }
            if (slot.pin_fork == slot.prompt.n_tokens() && !prompt_cache->has_save_credit()) {
                return false;
            }
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->type == SERVER_TASK_TYPE_PREFIX_PIN_CREATE) {
                return false;
            }
            return !wait_for_pool || slot.rt || !pool_stalled_tasks.count(slot.task->id);
        });
    }

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || !slot.rt) {
                return;
            }
            if (!slot.rt->update()) {
                send_error(slot, slot.rt->error, slot.rt->error_type);
                slot.release();
                return;
            }
            slot.audio_wait = slot.rt->is_idle();
        });
    }

    void process_tts_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != SERVER_TASK_TYPE_TTS) {
                return;
            }

            llama_set_embeddings(ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(llama_n_batch(ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                    common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
                    const float * h_embd = llama_get_embeddings_ith(ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + llama_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.tts.ctx.max_frames(slot.n_predict_max);
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    void pre_decode(uint64_t trace_id) {
        resume_prefix_waiters();

        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.task && (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME)) {
                // TTS and realtime conversation slots drive their own decode loop, never enter the shared batch
                return;
            }
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                slot.mem.seq_rm (slot.id, n_keep            , n_keep + n_discard);
                slot.mem.seq_add(slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.checkpoints_wait();
                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                slot.truncated = true;
            }
        });

        // start populating the batch for this iteration
        batch.clear();

        auto & slot_batched = batch.slot_batched;

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;
        int32_t n_generating = 0;
        int32_t n_replay_rows = 0;
        int32_t n_replays = 0;
        for (const auto & slot : slots) {
            if (slot.state != SLOT_STATE_GENERATING) {
                continue;
            }
            ++n_generating;
            if (slot.spec_replay) {
                n_replay_rows += slot.spec_draft.size() + 1;
                ++n_replays;
            }
        }
        const int32_t batch_row_cap = spec && common_speculative_dspark_adaptive(spec.get())
            ? std::min<int32_t>(batch.n_tokens_alloc, common_dspark_depth::moe_banks_max_rows)
            : batch.n_tokens_alloc;
        int32_t n_regular_slots = std::max(0, batch_row_cap - n_replay_rows);
        const int32_t n_draft_per_slot = std::max(0, n_regular_slots /
                std::max(1, n_generating - n_replays) - 1);

        // determine which slots are generating and drafting
        const auto add_generator = [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                return;
            }

            if (!slot.spec_replay && n_regular_slots <= 0) {
                return;
            }
            if (slot.audio_stream && !slot_audio_step(slot)) {
                return; // waiting for audio, or the stream ended
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);
            n_regular_slots -= !slot.spec_replay;

            if (spec) {
                common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                if (slot.spec_replay) {
                    return; // this slot already has its exact replay input
                }

                const int n_draft_max = slot.get_n_draft_max(n_generating, n_draft_per_slot);
                if ((int) slot.spec_draft.size() > std::max(0, n_draft_max)) {
                    slot.spec_draft_cut(std::max(0, n_draft_max));
                }

                if (n_draft_max > 0) {
                    GGML_ASSERT(slot.can_speculate());

                    // stale candidates: a replay never reads them, a new draft refills them
                    slot.spec_draft_q.clear();

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        GGML_ASSERT(slot.spec_i_batch.empty());

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));
                        if (spec_uses_ckpt_tgt(n_draft_max)) {
                            common_speculative_get_state(spec.get(), slot.id, slot.spec_ckpt.data_spec);
                        }

                        if (use_ckpt_dft) {
                            slot.spec_ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        }

                        // the drafters that read the prompt (the n-gram ones) are given the slot's own list when it holds only
                        // text; a copy each round is ~1 MB at 245,760 tokens, host time before every draft
                        const llama_tokens & spec_prompt = spec_prompt_copy_legacy()
                            ? (slot.spec_prompt = slot.prompt.tokens.get_text_tokens())
                            : slot.prompt.tokens.get_text_tokens(slot.spec_prompt);

                        const bool spec_reject = slot.use_spec_rejection();

                        // set by name: the fields of both sides follow each other in an order the struct decides
                        auto & draft_params = common_speculative_get_draft_params(spec.get(), slot.id);
                        draft_params          = {};
                        draft_params.drafting = true;
                        draft_params.n_max    = n_draft_max;
                        draft_params.n_remaining = slot.n_remaining();
                        draft_params.n_generating = n_generating;
                        draft_params.pos0     = slot.prompt.tokens.pos_next();
                        draft_params.id_last  = slot.sampled;
                        draft_params.prompt   = &spec_prompt;
                        draft_params.result   = &slot.spec_draft;
                        draft_params.smpl     = slot.smpl.get();
                        draft_params.result_q = spec_reject ? &slot.spec_draft_q : nullptr;
                        draft_params.temp     = slot.task->params.sampling.temp;
                        draft_params.seed     = slot.task->params.sampling.seed;

                        drafting.push_back(&slot);
                    }
                }
            }
        };

        // Try a different adapter/task group if the previous one made no progress.
        auto * probe = pool_stalled_tasks.empty() ? nullptr : untried_generator();
        if (probe) {
            std::vector<server_slot *> first = {probe};
            iterate(first, add_generator);
            iterate(slots, [&](server_slot & slot) {
                if (&slot != probe) {
                    add_generator(slot);
                }
            });
        } else {
            iterate(slots, add_generator);
        }

        // generate the actual drafts (if any)
        if (!drafting.empty()) {
            queue_tasks.yield_to_queue([&]() {
                common_decode_trace::range trace_draft([&] {
                    return "stage=spec_draft iteration=" + std::to_string(trace_id) +
                            " rows=" + std::to_string(drafting.size());
                });
                common_speculative_draft(spec.get());
            });
        }

        // make checkpoints if needed
        if (!drafting.empty()) {
            common_decode_trace::range trace_dckpt([&] {
                return "stage=spec_draft_ckpt iteration=" + std::to_string(trace_id) +
                        " rows=" + std::to_string(drafting.size());
            });
            iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            slot.stats.n_draft_tokens += draft.size();

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                const llama_pos rm_from = (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART &&
                        common_speculative_keep_draft_step0(spec.get(), slot.id, ckpt.pos_max + 1))
                    ? ckpt.pos_max + 2
                    : ckpt.pos_max + 1;
                if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, rm_from, -1)) {
                    GGML_ABORT("failed to remove sequence %d\n", slot.id);
                }
            }

            if (!draft.empty()) {
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_tgt));

                const bool use_ckpt_dft =
                   (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft));

                if (use_ckpt_tgt) {
                    //const int64_t t_start = ggml_time_us();

                    ckpt.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                    //const int64_t t_total = ggml_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }
            });
        }

        // update the batch with the sampled/drafted tokens. The memory splits a batch into ubatches of equal rows per
        // sequence and keeps a sequence's rollback rows together, and every ubatch is a whole forward pass: 23 slots
        // whose drafts differ in length (a drafter that stops early, a block or copy drafter, a draft cut at an
        // end-of-generation token) verify in about 20 passes, with a unified cache as with private streams. Shorter
        // drafts are padded to the step's longest, within the rollback rows (no checkpoint is taken for a pad) and the
        // slot's context; past the output limit, the accept step rolls pads back.
        size_t n_draft_rows = 0;
        if (spec && generating.size() > 1 && ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_FULL && !pad_drafts_legacy()) {
            for (const auto * slot : generating) {
                n_draft_rows = std::max(n_draft_rows, slot->spec_draft.size());
            }
            if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
                n_draft_rows = std::min<size_t>(n_draft_rows, llama_n_rs_seq(ctx_tgt));
            }
        }
        iterate(generating, [&](server_slot & slot) {
            const int n_slot_max = std::min(slot.n_ctx - slot.prompt.n_tokens() - 2, n_draft_per_slot);
            slot.handle_last_sampled_token(batch, std::min<size_t>(n_draft_rows, (size_t) std::max(0, n_slot_max)));
        });

        // process in chunks of params.n_batch
        int32_t n_batch  = llama_n_batch(ctx_tgt);
        int32_t n_ubatch = llama_n_ubatch(ctx_tgt);

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // with --prompt-step, a step in which a slot generates takes at most that many prompt tokens besides the generated
        // ones, so the reply waits one short step instead of a whole batch; a prompt read while no slot generates still
        // fills the batch. A prompt that cannot be split keeps n_batch
        // with --prompt-step-ms the step's prompt tokens follow what the last steps cost, up to --prompt-step
        if (params_base.n_prompt_step_ms > 0 && !prompt_budget.enabled()) {
            prompt_budget.init(params_base.n_prompt_step_ms,
                    params_base.n_prompt_step > 0 ? std::min(params_base.n_prompt_step, n_batch) : n_batch);
        }
        const int32_t n_generated    = batch.size();
        const int32_t n_prompt_step  = prompt_budget.enabled() ? prompt_budget.allowance() : params_base.n_prompt_step;
        const int32_t n_batch_prompt = n_prompt_step > 0 && n_generated > 0 ?
            n_generated + std::min(n_batch - n_generated, n_prompt_step) : n_batch;

        // next, batch any pending prompts without exceeding n_batch
        if (params_base.cont_batching || batch.size() == 0) {
            common_decode_trace::range trace_prompt([&] {
                return "stage=prompt_setup iteration=" + std::to_string(trace_id);
            });
            bool add_ok = true; // false means the batch is full, skip remaining slots

            std::vector<server_slot *> prompting;
            for (size_t i = 0; i < slots.size(); ++i) {
                auto & slot = slots[(prompt_cursor + i) % slots.size()];
                if ((slot.state == SLOT_STATE_STARTED || slot.state == SLOT_STATE_PROCESSING_PROMPT) &&
                        (!slot_batched || slot_batched->can_batch_with(slot)) && !slot.copy_pending() && !slot.pin_seed_waiting) {
                    prompting.push_back(&slot);
                }
            }
            if (params_base.n_prompt_chunk > 0) {
                std::vector<llama_seq_id> ids;
                for (const auto * slot : prompting) {
                    ids.push_back(slot->id);
                }
                ids = prompt_scheduler.order(std::move(ids), llama_model_n_seq_devices(model_tgt));
                for (size_t i = 0; i < ids.size(); ++i) {
                    prompting[i] = &slots[ids[i]];
                }
            } else if (!slots.empty()) {
                prompt_cursor = (prompt_cursor + 1) % slots.size();
            }
            if (prefix_pins_enabled()) {
                const auto background = [](const server_slot * slot) {
                    return slot->task->type == SERVER_TASK_TYPE_PREFIX_PIN_CREATE;
                };
                if (std::any_of(prompting.begin(), prompting.end(), [&](const auto * slot) { return !background(slot); })) {
                    prompting.erase(std::remove_if(prompting.begin(), prompting.end(), background), prompting.end());
                }
            }
            size_t n_pending = prompting.size();

            const int32_t chunk = std::min(params_base.n_prompt_chunk, n_ubatch);
            const auto chunk_rows = [chunk](int32_t n) { return chunk > 0 && n >= chunk ? n / chunk * chunk : n; };
            const auto remaining_rows = [](const server_slot & slot) {
                return std::max(0, slot.task->n_tokens() -
                        (slot.state == SLOT_STATE_PROCESSING_PROMPT ? slot.prompt.n_tokens() : 0));
            };
            // Set one width for the round after smaller readers take what they need.
            // A slot that has not matched its cache yet counts its whole prompt.
            const auto share_step = [&](const std::vector<server_slot *> & reading) -> int32_t {
                if (prompt_share_legacy()) {
                    return -1;
                }
                std::vector<int32_t> n_rest;
                for (const auto * slot : reading) {
                    if (chunk == 0 || slot->can_split()) {
                        n_rest.push_back(chunk_rows(remaining_rows(*slot)));
                    }
                }
                std::sort(n_rest.begin(), n_rest.end());
                int32_t n_avail = std::max(0, n_batch_prompt - batch.size());
                int32_t n_share = 0;
                for (size_t i = 0; i < n_rest.size(); ++i) {
                    n_share = std::max(chunk, chunk_rows(n_avail / (int32_t) (n_rest.size() - i)));
                    if (n_rest[i] > n_share || (chunk > 0 && n_rest[i] == n_share)) {
                        break;
                    }
                    n_avail = std::max(0, n_avail - n_rest[i]);
                }
                return n_share;
            };
            int32_t n_share_step = share_step(prompting);

            const std::function<void(server_slot &)> read_prompt = [&](server_slot & slot) {
                const int32_t n_left = (int32_t) n_pending--;
                if (!add_ok || batch.size() >= n_batch) {
                    return; // batch is full, skip remaining slots
                }
                int32_t n_share = n_share_step >= 0 ? std::max(1, n_share_step) :
                    (std::max(0, n_batch_prompt - batch.size()) + n_left - 1) / n_left;

                if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    if (slot.can_split() && chunk > 0) {
                        const int32_t available = n_batch_prompt - batch.size();
                        const int32_t remaining = remaining_rows(slot);
                        if (available < std::min(chunk, n_batch_prompt - n_generated) && remaining > available) {
                            return; // a short tail may fit; a long read waits for a useful chunk next round
                        }
                        if (n_share_step < 0) {
                            n_share = std::max(chunk, chunk_rows(n_share));
                        } else {
                            n_share = std::min(n_share, chunk_rows(available));
                            if (remaining >= chunk) {
                                n_share = std::min(n_share, chunk_rows(remaining));
                            }
                        }
                    }
                    const int32_t n_fill = slot.can_split() ? std::min(n_batch_prompt, batch.size() + n_share) : n_batch;

                    // this step's prompt tokens are already --prompt-step beside a reply: the read goes on next step
                    if (batch.size() >= n_fill) {
                        return;
                    }

                    const auto & input_tokens = slot.task->tokens;
                    const auto key = bound_prompt_key(slot);
                    const auto * known_prompt = prepared_prompts.find(key);
                    const int32_t prompt_end = known_prompt ? known_prompt->end : slot.task->n_tokens();
                    const bool output_all = known_prompt ? known_prompt->output_all : slot.need_embd();

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    const bool starting = slot.state == SLOT_STATE_STARTED;
                    if (starting) {
                        slot.stats.update_prompt_start();

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // length of the common prefix with the cached prompt, before any checkpoint fallback
                        int n_lcp = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            return;
                        }

                        // TODO: support memory-less logits computation
                        // a decision reads its logits from the one batch of its prompt
                        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt) && slot.task->type != SERVER_TASK_TYPE_DECISION) {
                            send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_SERVER);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            // the outputs of a decision are read from one batch
                            const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
                            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch) {
                                send_error(slot,
                                           string_format("the question and its options (%d tokens) are too large to process. "
                                                         "increase the batch size (current batch size: %d)",
                                                         slot.task->n_tokens() - n_decision_first, n_batch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            if (slot.task->params.cache_prompt && !slot.task->is_stateless()) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = known_prompt && known_prompt->common_prefix ? *known_prompt->common_prefix :
                                    slot.prompt.tokens.get_common_prefix(input_tokens);

                                // the children start from the shared prefix, do not go past it
                                if (slot.task->n_tokens_shared > 0) {
                                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                                }

                                // the outputs of a decision are read from the batch, so its first position must be evaluated
                                if (n_decision_first >= 0) {
                                    n_past = std::min(n_past, n_decision_first);
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                n_lcp = n_past;

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                // not with a copied prefix: the slot can hold cells another slot holds, and the shift would move both
                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd &&
                                    !prefix_copy();

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported - ignoring n_cache_reuse = %d\n", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            slot.mem.seq_rm (slot.id, head_p, head_c);
                                            slot.mem.seq_add(slot.id, head_c, head_c + n_match, kv_shift);

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // number of cached tokens shared with the new prompt, before any checkpoint is restored
                            const int n_prefix = n_past;

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                                if (pos_min == -1) {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                    const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                const auto resume = plan_prompt_resume(slot, n_past, pos_min, pos_next);
                                if (resume.checkpoint || resume.n_past != n_past) {
                                    const auto * checkpoint = resume.checkpoint;
                                    bool do_reset = !checkpoint;
                                    double ms_restore = 0.0;

                                    if (!do_reset) {
                                        const auto & cur = *checkpoint;

                                        // restore the context checkpoint: every slot waits while it is copied to the devices,
                                        // and the line below says how long that took
                                        common_decode_trace::range trace_restore([&] {
                                            return "stage=ckpt_restore iteration=" + std::to_string(trace_id);
                                        });
                                        slot.checkpoints_wait();
                                        const int64_t t_restore = ggml_time_us();

                                        if (!cur.load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
                                            !cur.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                                            if (cur.id_task != -1) {
                                                GGML_ABORT("failed to restore context checkpoint\n");
                                            }
                                            // restored from a slot file, not guaranteed to load - fall back to full prompt re-processing
                                            SLT_WRN(slot, "%s", "failed to load context checkpoint restored from a slot file\n");
                                            do_reset = true;
                                        }
                                        ms_restore = (ggml_time_us() - t_restore) / 1000.0;
                                    }

                                    if (!do_reset) {
                                        const auto & cur = *checkpoint;

                                        // one restored from a slot file has loaded, so it is no longer the unverified kind
                                        if (cur.id_task == -1) {
                                            const_cast<common_prompt_checkpoint &>(cur).id_task = slot.task->id;
                                        }

                                        // restore the draft's speculative state
                                        common_speculative_set_state(spec.get(), slot.id, cur.data_spec);

                                        pos_next = resume.pos_next;
                                        n_past   = resume.n_past;
                                        if (slot.copied_prefix_for_pin && cur.n_tokens <= n_lcp &&
                                                cur.n_tokens < slot.task->n_tokens() &&
                                                slot.prompt.tokens.pos_next(cur.n_tokens) == cur.pos_max + 1) {
                                            pos_next = cur.pos_max + 1;
                                            n_past = cur.n_tokens;
                                        }
                                        SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB, %.2f ms)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_past, (float) cur.size() / 1024 / 1024, ms_restore);
                                    }

                                    if (do_reset) {
                                        SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                                "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                        pos_next = 0;
                                        n_past = 0;
                                    }
                                }
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next, or that cover tokens not shared with the new prompt
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = **it;
                                    if (cur.pos_max > pos_next || cur.n_tokens > n_prefix) {
                                        SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                                        slot.checkpoint_spare(*it);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        // [TAG_PROMPT_LOGITS]
                        const int32_t n_start = prompt_eval_start(n_past, slot.task->n_tokens());
                        if (n_start != n_past) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past = n_start;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        // the prefix up to the fork point is re-processed from an earlier checkpoint (or from 0):
                        // place a checkpoint at the fork, the likeliest point for the next prompt to fork again
                        slot.n_fork = n_lcp >= n_past + n_ubatch ? n_lcp : -1;

                        slot.stats.n_prompt_cached    = n_past;
                        slot.stats.n_prompt_processed = 0;

                        slot.checkpoint_near_end = false;

                        if (slot.copied_prefix_for_pin) {
                            const int32_t fork = std::min(n_lcp, slot.task->n_tokens() - 1);
                            if (fork >= 256 && slot.alora_invocation_start < 0 && !input_tokens.has_media()) {
                                slot.pin_fork = fork;
                            }
                            slot.copied_prefix_for_pin = false;
                        }

                        slot.prompt.tokens.keep_first(n_past);
                        ++slot.prompt_revision;
                    }

                    const llama_pos p0 = slot.prompt.tokens.pos_next();
                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);
                    slot.mem.seq_rm(slot.id, p0, -1);

                    if (starting) {
                        if (params_base.kv_unified) {
                            const auto mem = llama_get_memory(ctx_tgt);
                            // Keep room for the rest of every admitted prompt and for each admitted request's growth
                            // [--kv-unified-growth-reserve], so that no admission takes the cells a running stream needs.
                            // Draft guesses get no room of their own.
                            int64_t needed = int64_t(slot.task->n_tokens() - slot.prompt.n_tokens()) +
                                (batch.size() - n_generated) + growth_reserve(slot);
                            for (const auto & other : slots) {
                                if (&other == &slot || !other.is_processing()) {
                                    continue;
                                }
                                // Count what every request ahead of this one still needs. A slot that holds a task
                                // but has not begun its prompt counts only when its task is older, so that the
                                // oldest of two prompts admitted in the same pass always gets in: counting both
                                // ways would hold each for the other.
                                const bool ahead = other.state != SLOT_STATE_STARTED ||
                                    other.task->id < slot.task->id;
                                if (!ahead) {
                                    continue;
                                }
                                if (other.state == SLOT_STATE_WAIT_OTHER) {
                                    // A waiter takes its prompt from the slot it waits for, by copy or by sharing
                                    // its cells, so only its own generated tokens need room. One waiting for this
                                    // slot is charged nothing at all: it cannot run until this slot does, and
                                    // charging it here would hold the prompt that makes it runnable.
                                    if (waits_for(other, slot)) {
                                        continue;
                                    }
                                    needed += growth_reserve(other);
                                    continue;
                                }
                                needed += std::max(0, other.task->n_tokens() - other.prompt.n_tokens()) + growth_reserve(other);
                            }
                            int64_t free = llama_memory_seq_free_cells(mem, slot.id);
                            while (free >= 0 && free < needed && try_clear_idle_slots()) {
                                free = llama_memory_seq_free_cells(mem, slot.id);
                            }
                            SLT_DBG(slot, "pool admission: free = %" PRId64 ", needed = %" PRId64 "\n", free, needed);
                            if (free >= 0 && free < needed) {
                                if (!can_fail(slot)) {
                                    // Hold this prompt: an error would end a response that may have streamed
                                    // already. It starts over on a later pass, once the requests ahead of it
                                    // free their cells, so the check runs again instead of being skipped.
                                    SLT_DBG(slot, "holding prompt: free = %" PRId64 ", needed = %" PRId64 "\n", free, needed);
                                    prepared_prompts.cancel(slot.task->id);
                                    slot.stats.undo_prompt_start();
                                    slot.state = SLOT_STATE_STARTED;
                                    return;
                                }
                                reject_pool_pressure(slot);
                                return;
                            }
                        }

                        metrics.add_prompt_cached(slot.stats.n_prompt_cached);
                        if (slot.prompt_from_ram) {
                            metrics.n_prompt_restored += slot.stats.n_prompt_cached;
                            slot.prompt_from_ram = false;
                        }
                        if (prefix_pins_enabled()) {
                            prompt_cache->touch_pins(slot.prompt, slot.stats.n_prompt_cached);
                        }
                        if (slot.task->params.stream) {
                            if (slot.task->params.return_progress) {
                                send_partial_response(slot, {}, true);
                            } else {
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                    }

                    if (!slot.can_split() && batch.size() + slot.task->n_tokens() > n_batch) {
                        return;
                    }

                    // note: the prompt timing is advanced on step completion, so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    if (slot.pin_fork == slot.prompt.n_tokens()) {
                        if (llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) + 1 == p0) {
                            if (!prompt_cache->has_save_credit()) {
                                return;
                            }
                            slot.pin_fork = -1;
                            save_prefix_pin(slot);
                            if (slot.copy_pending()) {
                                return;
                            }
                        } else {
                            slot.pin_fork = -1;
                        }
                    }

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (auto & other : slots) {
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0);

                    // TODO: do the same for all models, then remove process_mtmd_chunk()
                    if (use_mixed_batch() && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!add_prompt_mixed(slot)) {
                            return;
                        }
                    }

                    bool has_mtmd = false;

                    // check if we should process the mtmd chunk
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL // encountered a text token
                        ) {
                            break;
                        }

                        // process the mtmd chunk
                        // note: it submits its own decode, potentially be async
                        //       so the timing is queued and flushed on the next sync
                        metrics_pre_decode();

                        // encode on the worker thread, so we can still handle metrics tasks
                        size_t n_tokens_out = 0;
                        int32_t res = 0;
                        queue_tasks.yield_to_queue([&]() {
                            res = process_mtmd_chunk(slot, slot.mbatch, cur_token_idx, n_tokens_out);
                        });

                        if (res != 0) {
                            SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return; // the slot is done, skip it entirely
                        }

                        metrics_queue_prompt(n_tokens_out);
                        slot.stats.n_prompt_processed += n_tokens_out;
                        slot.stats.update_prompt_last();

                        // add the mtmd chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            // the chunk is already in the KV cache at this point, so we don't need to keep its data around
                            slot.prompt.tokens.push_back_placeholder(chunk.get());
                        }

                        has_mtmd = true;
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();

                    // a checkpoint at n tokens holds the state a new one there would copy: every checkpoint past the
                    // point this task resumed from was erased, and resuming before the cached end restores one
                    const auto has_checkpoint_at = [&](int64_t n) {
                        for (const auto & cur : slot.prompt.checkpoints) {
                            if (cur->n_tokens == n) {
                                return true;
                            }
                        }
                        return false;
                    };

                    // checkpoints requested by --checkpoint-every: on the N-token grid and at the fork point.
                    // hybrid/recurrent memory resumes only from a checkpoint at or before the first differing
                    // token, so these bound the re-processing after a mid-prompt change (e.g. a tool list
                    // that grew) to the distance back to the nearest one
                    const auto is_requested_checkpoint = [&](int32_t pos) {
                        if (params_base.checkpoint_every <= 0 || pos <= 0) {
                            return false;
                        }
                        if (pos % params_base.checkpoint_every != 0 && pos != slot.n_fork) {
                            return false;
                        }
                        return !has_checkpoint_at(pos); // already there, e.g. the checkpoint this task resumed from
                    };

                    const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;

                    size_t prefix_end = slot.pin_fork >= 0 ? slot.pin_fork : slot.task->n_tokens();
                    for (const auto & other : slots) {
                        if (other.state == SLOT_STATE_WAIT_OTHER && other.prefix_source.slot == slot.id &&
                                other.prefix_source.task == slot.task->id &&
                                other.prefix_source.n_tokens >= (size_t) slot.prompt.n_tokens()) {
                            prefix_end = std::min(prefix_end, other.prefix_source.n_tokens);
                        }
                    }

                    // a checkpoint fewer than n_ckpt_near tokens past another saves at most that many tokens of re-reading,
                    // less than its copy and the extra step its split costs (--checkpoint-min-step 0 keeps every one)
                    const int32_t n_ckpt_near   = std::min(n_ubatch / 8, params_base.checkpoint_min_step);
                    const int32_t n_batch_start = slot.prompt.n_tokens();

                    // split the batch for a checkpoint only n_ckpt_near or more past its start: a nearer one is taken at
                    // the batch start in its place (at token 0, or after a media chunk, the start takes none)
                    const auto split_for_checkpoint = [&](int32_t pos) {
                        return n_batch_start == 0 || has_mtmd || pos - n_batch_start >= n_ckpt_near;
                    };
                    bool user_start_in_batch = false;

                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < prompt_end && batch.size() < n_fill) {
                        if ((size_t) slot.prompt.n_tokens() == prefix_end) {
                            break;
                        }
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        add_ok &= batch.add(slot.id,
                            cur_tok,
                            /* pos       = */ slot.prompt.tokens.pos_next(),
                            /* output    = */ output_all,
                            /* is_prompt = */ true);
                        if (!slot.task->decision.order.empty()) {
                            batch.set_decision_order(batch.size() - 1, slot.task->decision.order[slot.prompt.n_tokens()]);
                        }
                        if (!slot.task->decision.group.empty()) {
                            batch.set_decision_group(batch.size() - 1, slot.task->decision.group[slot.prompt.n_tokens()]);
                        }
                        slot.prompt.tokens.push_back(cur_tok);

                        // break at the last user message, or at user messages at least min step past the last checkpoint
                        if (do_checkpoint && spans.is_user_start(slot.prompt.n_tokens())) {
                            const auto pos = slot.prompt.n_tokens();
                            const auto & checkpoints = slot.prompt.checkpoints;

                            if (pos == last_user_pos || checkpoints.empty() || pos > checkpoints.back()->n_tokens + params_base.checkpoint_min_step) {
                                if (split_for_checkpoint(pos)) {
                                    break;
                                }
                                user_start_in_batch = true;
                            }
                        }

                        // break where a checkpoint was requested, so that the next batch starts there
                        if (do_checkpoint && is_requested_checkpoint(slot.prompt.n_tokens())) {
                            break;
                        }

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 4 + n_ubatch
                        //  - 4
                        // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                        if (do_checkpoint) {
                            static const int checkpoint_offsets[] = {4 + n_ubatch, 4};

                            bool should_break = false;
                            for (int offset : checkpoint_offsets) {
                                const int n_last = std::min(n_batch, offset);
                                if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last && split_for_checkpoint(slot.prompt.n_tokens())) {
                                    should_break = true;
                                    break;
                                }
                            }
                            if (should_break) {
                                break;
                            }
                        }
                    }

                    slot.prompt.n_tokens_input = slot.prompt.n_tokens();

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;
                    if (n_tokens_cur > 0 && known_prompt) {
                        prepared_prompts.take(key);
                        if (common_decode_trace::enabled()) {
                            common_decode_trace::mark("stage=prompt_prepare_used sequence=" + std::to_string(slot.id) +
                                    " rows=" + std::to_string(n_tokens_cur));
                        }
                    }
                    if (params_base.n_prompt_chunk > 0 && n_tokens_cur > 0) {
                        prompt_scheduler.admitted(slot.id);
                    }

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    // Near the prompt's end the minimum step between checkpoints is lifted, so the next task resumes close
                    // to where this one stopped. A prompt read in whole batches met that once or twice. Read in slices
                    // (--prompt-step beside other slots' replies, --prompt-chunk), every slice of its last n_ubatch tokens
                    // is near the end, and each copied the slot's state with every other slot waiting: on four RTX PRO 6000
                    // with GLM-5.3 Flash 146 MiB and 13 to 40 ms a copy, 803 copies for 46 requests (Nov 11, 2026). So it
                    // is lifted for the first batch near the end and for the one that ends the prompt, as whole batches
                    // had it
                    const bool near_end_any    = slot.task->n_tokens() < slot.prompt.n_tokens() + n_ubatch;
                    const bool near_prompt_end = near_end_any && (!slot.checkpoint_near_end ||
                            slot.prompt.n_tokens() == slot.task->n_tokens());

                    // a user message that starts in this batch near its start has its checkpoint at the batch start
                    const bool is_user_start = spans.is_user_start(n_tokens_start) || user_start_in_batch;
                    const bool is_last_user_message = n_tokens_start == last_user_pos;
                    const bool is_requested = is_requested_checkpoint(n_tokens_start);

                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        // and at the answer of each packed question
                        for (const int32_t pos : slot.task->decision.label_pos) {
                            batch.set_output(batch.size() - slot.task->n_tokens() + pos, true);
                        }

                        slot.stats.n_gen = 0;
                        slot.i_batch     = batch.size() - 1;

                        slot.init_sampler();
                    } else {
                        // skip ordinary mid-prompt checkpoints, unless the batch starts a user
                        // message or we are near the end of the prompt
                        if (!is_user_start && !near_prompt_end && !is_requested) {
                            do_checkpoint = false;
                        }
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

                    // nothing to checkpoint yet
                    // TODO: is this check needed?
                    if (do_checkpoint && pos_min < 0) {
                        do_checkpoint = false;
                    }

                    // do not checkpoint after mtmd chunks
                    do_checkpoint = do_checkpoint && !has_mtmd;

                    // no need to create checkpoints that are too close together, unless it's the last user message
                    do_checkpoint = do_checkpoint && (
                            slot.prompt.checkpoints.empty() ||
                            is_last_user_message || user_start_in_batch || near_prompt_end || is_requested ||
                            n_tokens_start > slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_min_step);

                    // none where one already is (the first batch after a resume starts at the checkpoint it resumed from), nor
                    // fewer than n_ckpt_near tokens past one unless requested: the task takes that one as its own, as it would
                    // a new one there, so the min-step thinning keeps it for the next tasks. The nearest one is taken, and
                    // never one from a slot file that has not loaded (id_task -1): it may be damaged, so a new one is made
                    if (do_checkpoint) {
                        for (auto it = slot.prompt.checkpoints.rbegin(); it != slot.prompt.checkpoints.rend(); ++it) {
                            const auto & cur = *it;
                            if (cur->id_task != -1 && (cur->n_tokens == n_tokens_start || (!is_requested &&
                                        cur->n_tokens < n_tokens_start && n_tokens_start < cur->n_tokens + n_ckpt_near))) {
                                // id_task is the slot's mark on a checkpoint, not part of the state the prompt cache shares
                                const_cast<common_prompt_checkpoint &>(*cur).id_task = slot.task->id;
                                do_checkpoint = false;

                                slot.checkpoint_near_end = slot.checkpoint_near_end || near_end_any;
                                break;
                            }
                        }
                    }
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        common_decode_trace::range trace_ckpt([&] {
                            return "stage=ckpt_create iteration=" + std::to_string(trace_id);
                        });
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max, is_requested);

                        slot.checkpoint_near_end = slot.checkpoint_near_end || near_end_any;
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            };
            iterate(prompting, read_prompt);
            group_prompt_chunks(n_generated, batch.size());

            // A parent that reached the end of its shared prefix has just started its children (SLOT_STATE_STARTED
            // above). They were not among the slots that read, and read their own prompts in this batch too, as
            // upstream's order of parents before children has it. A child whose parent still reads the prefix waits
            std::vector<server_slot *> children;
            for (auto & slot : slots) {
                if (!slot.is_processing() || !slot.task->is_child() ||
                        (slot_batched && !slot_batched->can_batch_with(slot))) {
                    continue;
                }
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    if (add_ok && batch.size() < n_batch) {
                        SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                        SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                    }
                } else if (slot.state == SLOT_STATE_STARTED && !slot.copy_pending() &&
                        std::find(prompting.begin(), prompting.end(), &slot) == prompting.end()) {
                    children.push_back(&slot);
                }
            }
            if (!children.empty()) {
                n_pending    = children.size();
                n_share_step = share_step(children);
                iterate(children, read_prompt);
            }
        }

        if (prompt_budget.enabled()) {
            const int32_t n_before   = prompt_budget.allowance();
            const bool    over_floor = prompt_budget.floor_over_us() > 0;
            prompt_budget.step(ggml_time_us(), (int32_t) generating.size(), batch.size() - n_generated);
            if (prompt_budget.allowance() != n_before) {
                SRV_TRC("prompt step beside replies: %d -> %d tokens\n", n_before, prompt_budget.allowance());
            }
            if (!over_floor && prompt_budget.floor_over_us() > 0) {
                SRV_WRN("a prompt step of %d tokens takes %.1f ms beside replies, over --prompt-step-ms %d: steps of up to %.1f ms are taken\n",
                        prompt_budget.levels.front().n_tokens, prompt_budget.floor_over_us() / 1000.0, params_base.n_prompt_step_ms,
                        prompt_budget.limit_us() / 1000.0);
            }
        }
    }

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    bool use_mixed_batch() const {
        return !llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt);
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const llama_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != LLAMA_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.id,
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.pos_next(),
                    /* output    = */ slot.need_embd(),
                    /* is_prompt = */ true);
                GGML_ASSERT(add_ok);
                if (!slot.task->decision.order.empty()) {
                    batch.set_decision_order(batch.size() - 1, slot.task->decision.order[cur_token_idx]);
                }
                if (!slot.task->decision.group.empty()) {
                    batch.set_decision_group(batch.size() - 1, slot.task->decision.group[cur_token_idx]);
                }
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.find_chunk(cur_token_idx);

            float * embd = slot.mbatch ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            if (!embd) {
                // encode on the worker thread, so we can still handle metrics tasks
                int32_t res = 0;
                queue_tasks.yield_to_queue([&]() {
                    res = encode_mtmd_chunk(slot, slot.mbatch, cur_token_idx);
                });
                embd = res == 0 ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            }

            if (!embd || !add_mtmd_chunk(slot, chunk.get(), embd, batch)) {
                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }

            slot.prompt.tokens.push_back_placeholder(chunk.get());
        }

        return true;
    }

    void fail_batch(int32_t off, int32_t n_tokens, int ret, bool only_lost = true) {
        const char * err = ret == 1  ? "Context size has been exceeded." :
                           ret == -1 ? "Invalid input batch." :
                           ret == -4 ? "A session's cached state could not be trusted and was dropped. Send the request again." :
                           ret == 2  ? "Decode was aborted." : "Compute error.";
        SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err, off, n_tokens, ret);

        std::set<llama_seq_id> owners;
        for (int32_t i = off; i < off + n_tokens; ++i) {
            owners.insert(batch.tokens[i].id_slot);
        }

        std::vector<llama_seq_id> lost;
        if (ret == -4 && only_lost) {
            for (auto id : owners) {
                if (llama_memory_seq_lost(llama_get_memory(ctx_tgt), id)) {
                    lost.push_back(id);
                }
            }
        }

        // For compute errors the core does not report which ubatches committed.
        if (lost.empty()) {
            lost.assign(owners.begin(), owners.end());
        }
        for (auto id : lost) {
            auto & slot = slots[id];
            if (slot.is_processing()) {
                prepared_prompts.cancel(slot.task->id);
                send_error(slot, err);
                slot.release();
                slot.prompt_clear();
            }
        }
    }

    // Discard unissued rows from cancelled tenants without changing the remaining row order.
    void retire_cancelled_requests(int32_t next_row) {
        if (step_cancellations.empty()) {
            return;
        }

        std::vector<bool> cancelled(slots.size());
        for (auto & slot : slots) {
            if (cancelled_during_step(slot)) {
                cancelled[slot.id] = true;
                // Batch assembly can already have advanced prompt tokens for rows not issued yet.
                // A slot outside the batch keeps its prefix and any copy, just like an ordinary cancel.
                if (std::any_of(batch.tokens.begin(), batch.tokens.end(), [&](const auto & row) { return row.id_slot == slot.id; })) {
                    slot.prompt_clear();
                }
                slot.release();
            }
        }
        step_cancellations.clear();

        std::vector<int32_t> remap(batch.size(), -1);
        int32_t keep = next_row;
        for (int32_t i = next_row; i < batch.size(); ++i) {
            if (!cancelled[batch.tokens[i].id_slot]) {
                remap[i] = keep;
                batch.tokens[keep++] = batch.tokens[i];
            }
        }
        batch.tokens.resize(keep);
        for (auto & slot : slots) {
            if (slot.is_processing() && slot.i_batch >= next_row) {
                slot.i_batch = remap[slot.i_batch];
            }
            for (auto & row : slot.spec_i_batch) {
                if (row >= next_row) {
                    row = remap[row];
                }
            }
        }
    }

    bool cancelled_during_step(const server_slot & slot) const {
        return slot.task && (step_cancellations.count(slot.task->id) ||
                (slot.state == SLOT_STATE_WAIT_OTHER && step_cancellations.count(slot.task->id_parent)));
    }

    void yield_target_step(int32_t off, std::function<void()> work) {
        awaiting_target_from = off;
        try {
            queue_tasks.yield_to_queue(std::move(work));
        } catch (...) {
            awaiting_target_from = -1;
            throw;
        }
        awaiting_target_from = -1;
    }

    // returns 0 = success; non-zero = backend status code (refused_before_issue distinguishes pre-issue refusal from post-issue error)
    // throws std::runtime_error on fatal step transport or configuration failure
    int execute_target_step(int32_t off, uint64_t trace_id, bool & refused_before_issue) {
        refused_before_issue = false;
        metrics_pre_decode();

        if (spec && batch.has_embd() && llama_model_n_embd_inp(model_dft) != llama_model_n_embd_inp(model_tgt)) {
            throw std::runtime_error("unsupported batch.has_embd + spec case");
        }

        const int32_t n_tokens = batch.view.size();
        const auto first = batch.tokens.begin() + off;
        const auto last = first + n_tokens;
        const bool has_output = std::any_of(first, last, [](const auto & row) { return row.output; });

        llama_step_future future;
        {
            scoped_timer t(t_decode, n_decode);
            common_decode_trace::range trace_eval([&] {
                return "stage=target_eval iteration=" + std::to_string(trace_id) +
                        " rows=" + std::to_string(n_tokens) + " offset=" + std::to_string(off);
            });
            if (common_decode_trace::enabled()) {
                std::map<int32_t, std::vector<const server_batch::token *>> by_slot;
                for (auto row = first; row != last; ++row) {
                    by_slot[row->id_slot].push_back(&*row);
                }
                for (const auto & entry : by_slot) {
                    int prompt_rows = 0;
                    llama_pos first_pos = entry.second.front()->pos[0], last_pos = first_pos;
                    for (const auto * row : entry.second) {
                        prompt_rows += row->is_prompt;
                        first_pos = std::min(first_pos, row->pos[0]);
                        last_pos = std::max(last_pos, row->pos[0]);
                    }
                    common_decode_trace::mark("stage=batch sequence=" + std::to_string(entry.first) +
                            " rows=" + std::to_string(entry.second.size()) + " prompt_rows=" + std::to_string(prompt_rows) +
                            " position_min=" + std::to_string(first_pos) + " position_max=" + std::to_string(last_pos));
                }
            }

            // A refused step has not drawn anything. Commit its request RNGs only after successful submission.
            std::vector<std::pair<common_sampler *, std::mt19937>> pending_rng;
            for (auto & slot : slots) {
                if (!slot.spec_replay && slot.cand_temp_sample && slot.cand_rows && slot.smpl &&
                        std::any_of(first, last, [&](const auto & row) { return row.id_slot == slot.id && row.output; })) {
                    if (!slot.can_speculate() || !params_base.speculative.draft.probabilistic) {
                        llama_set_seq_sample_seed(ctx_tgt, slot.id, common_sampler_next_seed(slot.smpl.get()));
                        continue;
                    }
                    auto & rng = pending_rng.emplace_back(slot.smpl.get(), common_sampler_rng(slot.smpl.get())).second;
                    llama_set_seq_sample_seed(ctx_tgt, slot.id, rng());
                    if (!slot.spec_draft_q.empty() && !slot.spec_i_batch.empty() && slot.use_spec_rejection()) {
                        const size_t n = common_speculative_n_check(slot.spec_draft.size(), slot.n_remaining());
                        for (size_t j = 0; j < n; ++j) {
                            const int idx = slot.spec_i_batch.at(j);
                            if (idx < off || idx >= off + n_tokens) {
                                continue;
                            }
                            const auto & q = slot.spec_draft_q.at(j);
                            std::uniform_real_distribution<float> uniform;
                            const float accept = uniform(rng);
                            const float residual = uniform(rng);
                            llama_set_seq_reject_row(ctx_tgt, slot.id, batch.tokens[idx].pos[0],
                                    slot.spec_draft[j], q.data(), q.size(), accept, residual);
                        }
                    }
                }
            }
            auto submitted = llama_context_decode_async_step(ctx_tgt, *batch.view.get(), trace_id);
            if (!submitted) {
                refused_before_issue = submitted.refused();
                if (submitted.backend_code() != 0) {
                    return submitted.backend_code();
                }
                throw std::runtime_error(std::string("step submission failed: ") + llama_step_error_name(submitted.error()));
            }
            for (const auto & entry : pending_rng) {
                common_sampler_rng(entry.first) = entry.second;
            }
            future = std::move(submitted).value();
        }

        auto reset_spec_owners = [&]() {
            if (!spec) {
                return;
            }
            std::set<llama_seq_id> owners;
            for (const auto & row : batch.view.tokens) {
                if (row.seq_id >= 0) {
                    owners.insert(row.seq_id);
                }
            }
            const auto mem_dft = ctx_dft ? llama_get_memory(ctx_dft) : nullptr;
            for (auto id : owners) {
                common_speculative_set_state(spec.get(), id, {});
                if (mem_dft && mem_dft != llama_get_memory(ctx_tgt)) {
                    llama_memory_seq_rm(mem_dft, id, -1, -1);
                }
            }
        };

        // Queue draft feed before awaiting target host readback so ctx_dft pipelines behind ctx_tgt on GPU.
        bool spec_ok = true;
        llama_step_error await_err = LLAMA_STEP_ERR_NONE;
        target_step_rows rows;
        yield_target_step(off, [&] {
            if (spec) {
                common_decode_trace::range trace_spec([&] {
                    return "stage=spec_process iteration=" + std::to_string(trace_id) +
                            " rows=" + std::to_string(batch.view.size());
                });
                spec_ok = common_speculative_process(spec.get(), batch.view);
            }
            if (future.is_no_host()) {
                await_err = future.await_compute();
            } else {
                static const int wait_us = ggml_ledger_slot("server.output_wait_us");
                const ggml_ledger_timer timer(wait_us);
                auto ready = future.await_host();
                if (!ready) {
                    await_err = ready.error();
                } else {
                    rows.output = std::move(ready).value();
                }
            }
        });
        if (await_err != LLAMA_STEP_ERR_NONE) {
            if (spec) {
                reset_spec_owners();
                llama_synchronize(ctx_tgt);
            }
            throw std::runtime_error(llama_step_error_name(await_err));
        }

        // Request preparation runs once the step is done, on the thread that owns the slots: the same retained CPU
        // description the bind consumes, built after the wait and not during it.
        prepare_independent_prompts();

        rows.index(n_tokens);
        metrics_post_decode(off, n_tokens);
        metrics_finish_decode(off, n_tokens, has_output);

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        if (spec && !spec_ok) {
            SRV_WRN("%s", "draft feed failed; continuing with target outputs\n");
            reset_spec_owners();
        }

        finish_child_prompts(off, n_tokens);

        {
            scoped_timer t(t_post_decode, n_post_decode);
            consume_target_step(rows, n_tokens, off, trace_id);
        }

        return 0;
    }

    void finish_child_prompts(int32_t off, int32_t n_tokens) {
        // State copies can read the target KV cache.
        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            if (!cancelled_during_step(slot) && slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent() &&
                    slot.i_batch >= off && slot.i_batch < off + n_tokens) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent &&
                            !cancelled_during_step(other)) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    GGML_ASSERT(slot.task->n_tokens_shared == 0);

                    slot.copy_state_to(*child);
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }
    }

    // Each compact greedy slot's rows return the raw logits of every ID its chain can change in this decode: the bias
    // IDs, the penalty window, and the draft, which joins the window row by row as verify accepts it.
    void set_greedy_skip_lists() {
        if (skip_k <= 0) {
            return;
        }
        std::vector<llama_token> ids;
        for (auto & slot : slots) {
            if (slot.spec_replay || !slot.cand_skip || !slot.is_processing() || !slot.smpl) {
                continue;
            }
            ids.assign(1, 0);
            common_sampler_greedy_adjusted(slot.smpl.get(), ids);
            ids.insert(ids.end(), slot.spec_draft.begin(), slot.spec_draft.end());
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            llama_set_seq_greedy_skip(ctx_tgt, slot.id, ids.data(), (int32_t) ids.size());
        }
    }

    struct cpu_sample_result {
        llama_token token = LLAMA_TOKEN_NULL;
        std::exception_ptr error;
    };

    std::vector<cpu_sample_result> sample_cpu_batch(const target_step_rows & rows, int32_t off, int32_t n_batch_tokens, uint64_t trace_id) {
        const int cpu_threads = std::max(params_base.cpuparams.n_threads, params_base.cpuparams_batch.n_threads);
        const int n_threads_max = std::min(cpu_threads, sample_threads_max());
        if (n_threads_max < 2 || n_batch_tokens < 2 || !pull_k.empty() ||
                llama_vocab_n_tokens(vocab) < 128*1024) {
            return {};
        }

        struct job {
            int32_t slot;
            common_sampler * sampler;
            llama_sampling_row row;
        };
        std::vector<job> jobs;
        for (auto & slot : slots) {
            if (cancelled_during_step(slot) || slot.state != SLOT_STATE_GENERATING || !slot.spec_draft.empty() || slot.spec_replay || slot.i_batch < off || slot.i_batch >= off + n_batch_tokens ||
                    slot.backend_sampler || slot.cand_rows || slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
                continue;
            }
            const auto & sampling = slot.task->params.sampling;
            if (sampling.n_probs > 0) {
                continue;
            }
            const bool passive = common_sampler_backend_passive(slot.smpl.get());
            if (passive && (sampling.top_k > 0 || sampling.temp <= 0.0f)) {
                continue;
            }
            const auto row = rows.sample(slot.i_batch - off);
            if (!passive && row.sampled_logits != nullptr) {
                continue;
            }
            if (row.logits && row.token == LLAMA_TOKEN_NULL) {
                jobs.push_back({slot.id, slot.smpl.get(), row});
            }
        }
        if (jobs.size() < 2) {
            return {};
        }
        // One thread a row, so every row is sampled in one round: 23 sessions on four RTX PRO 6000 measured
        // 571.0 tokens/s at 23 threads against 560.3 at 32, 554.4 at 16 and 491.8 at the former default of 4
        const int n_threads = std::min<int>(jobs.size(), n_threads_max);

        common_decode_trace::range trace([&] {
            return "stage=cpu_sample iteration=" + std::to_string(trace_id) +
                    " rows=" + std::to_string(jobs.size()) + " threads=" + std::to_string(n_threads);
        });
        std::vector<cpu_sample_result> results(slots.size());
        // Each worker reads a completed logit row and changes only its slot's sampler.
        common_parallel_for(n_threads, [&](int start) {
            for (size_t i = (size_t) start; i < jobs.size(); i += (size_t) n_threads) {
                const auto & entry = jobs[i];
                auto & result = results[entry.slot];
                try {
                    result.token = common_sampler_sample(entry.sampler, vocab, entry.row, false, true);
                } catch (...) {
                    result.error = std::current_exception();
                }
            }
        });
        return results;
    }

    struct spec_verify_result {
        bool                     done = false;
        std::vector<llama_token> accepted;
        std::exception_ptr       error;
    };

    // the recurrent snapshots are only guaranteed for batches of up to n_rs_seq + 1 tokens, so a longer draft uses its checkpoint
    bool spec_uses_ckpt_tgt(size_t n_draft) const {
        return ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
            (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));
    }

    struct spec_verify_batch {
        int n_threads = 0;
        std::vector<int32_t> ids;
        std::vector<common_speculative_verify> seqs;
        std::vector<spec_verify_result> results;
    };

    spec_verify_batch prepare_verify_batch(int32_t off, int32_t n_batch_tokens) {
        static const int prep_us = ggml_ledger_slot("server.verify_prepare_us");
        const ggml_ledger_timer timer(prep_us);
        spec_verify_batch verify;
        if (!spec) {
            return verify;
        }

        const int cpu_threads = std::max(params_base.cpuparams.n_threads, params_base.cpuparams_batch.n_threads);
        verify.n_threads = std::min(cpu_threads, sample_threads_max());
        const bool parallel = verify.n_threads >= 2 && pull_k.empty() && llama_vocab_n_tokens(vocab) >= 128*1024 &&
                common_speculative_get_synth_probs(spec.get()).empty();

        for (auto & slot : slots) {
            if (cancelled_during_step(slot) || slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_draft.empty() || slot.spec_i_batch.empty() ||
                    slot.spec_i_batch.front() < off || slot.spec_i_batch.front() >= off + n_batch_tokens) {
                continue;
            }
            for (const auto i : slot.spec_i_batch) {
                if (i < off || i >= off + n_batch_tokens) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
            if (!parallel || slot.backend_sampler || slot.task->params.sampling.n_probs > 0 || slot.spec_replay) {
                continue;
            }
            const bool reject = slot.use_spec_rejection() && !slot.spec_draft_q.empty();
            common_speculative_verify seq;
            seq.smpl        = slot.smpl.get();
            seq.draft       = &slot.spec_draft;
            seq.n_remaining = slot.n_remaining();
            seq.draft_q     = reject ? &slot.spec_draft_q : nullptr;
            seq.rows.reserve(common_speculative_n_check(seq.draft->size(), seq.n_remaining) + 1);
            verify.ids.push_back(slot.id);
            verify.seqs.push_back(std::move(seq));
        }
        return verify;
    }

    void ledger_verify_rows(int32_t off, int32_t n_batch_tokens) {
        if (!spec || !ggml_ledger_on()) {
            return;
        }
        static const int counters[2][LLAMA_SAMPLING_ROW_OTHER] = {
            { ggml_ledger_slot("spec.verify_rows.greedy.whole"),    ggml_ledger_slot("spec.verify_rows.greedy.topk"),
              ggml_ledger_slot("spec.verify_rows.greedy.compact"),  ggml_ledger_slot("spec.verify_rows.greedy.skip"),
              ggml_ledger_slot("spec.verify_rows.greedy.sample"), ggml_ledger_slot("spec.verify_rows.greedy.reject") },
            { ggml_ledger_slot("spec.verify_rows.temp.whole"),      ggml_ledger_slot("spec.verify_rows.temp.topk"),
              ggml_ledger_slot("spec.verify_rows.temp.compact"),    ggml_ledger_slot("spec.verify_rows.temp.skip"),
              ggml_ledger_slot("spec.verify_rows.temp.sample"), ggml_ledger_slot("spec.verify_rows.temp.reject") },
        };
        int64_t counts[2][LLAMA_SAMPLING_ROW_OTHER] = {};
        for (const auto & slot : slots) {
            if (cancelled_during_step(slot) || slot.spec_replay || slot.state != SLOT_STATE_GENERATING || slot.spec_draft.empty() || slot.spec_i_batch.empty() ||
                    slot.spec_i_batch.front() < off || slot.spec_i_batch.front() >= off + n_batch_tokens) {
                continue;
            }
            for (const auto i : slot.spec_i_batch) {
                const auto route = llama_get_sampling_row_route_ith(ctx_tgt, i - off);
                if (route != LLAMA_SAMPLING_ROW_OTHER) {
                    ++counts[slot.task->params.sampling.temp > 0.0f][route];
                }
            }
        }
        for (int t = 0; t < 2; ++t) {
            for (int route = 0; route < LLAMA_SAMPLING_ROW_OTHER; ++route) {
                if (counts[t][route] > 0) {
                    ggml_ledger_add(counters[t][route], counts[t][route]);
                }
            }
        }
    }

    void verify_cpu_batch(spec_verify_batch & verify, const target_step_rows & rows, int32_t off, uint64_t trace_id) {
        auto & ids = verify.ids;
        auto & seqs = verify.seqs;
        if (seqs.size() < 2) {
            return;
        }

        size_t n_rows = 0, ready = 0;
        for (size_t i = 0; i < seqs.size(); ++i) {
            const auto & slot = slots[ids[i]];
            auto & seq = seqs[i];
            const bool passive = common_sampler_backend_passive(seq.smpl);
            const size_t n_check = common_speculative_n_check(seq.draft->size(), seq.n_remaining);
            GGML_ASSERT(slot.spec_i_batch.size() == seq.draft->size() + 1);
            for (size_t j = 0; j <= n_check; ++j) {
                const auto row = rows.sample(slot.spec_i_batch[j] - off);
                const bool compact = row.greedy_candidates && passive && !seq.draft_q;
                if ((!row.logits && !compact) || row.token != LLAMA_TOKEN_NULL || (!passive && row.sampled_logits != nullptr)) {
                    break;
                }
                seq.rows.push_back(row);
            }
            if (seq.rows.size() != n_check + 1) {
                continue;
            }
            n_rows += seq.rows.size();
            if (ready != i) {
                ids[ready] = ids[i];
                seqs[ready] = std::move(seq);
            }
            ++ready;
        }
        if (ready < 2) {
            return;
        }
        ids.resize(ready);
        seqs.resize(ready);
        if (verify.results.empty()) {
            verify.results.resize(slots.size());
        }
        const int n_threads = verify.n_threads;

        common_decode_trace::range trace([&] {
            return "stage=cpu_verify iteration=" + std::to_string(trace_id) + " sequences=" + std::to_string(seqs.size()) +
                    " rows=" + std::to_string(n_rows) + " threads=" + std::to_string(n_threads);
        });
        common_speculative_sample_and_accept_batch(vocab, seqs, n_threads);
        for (size_t i = 0; i < seqs.size(); ++i) {
            auto & result = verify.results[ids[i]];
            result.done     = true;
            result.accepted = std::move(seqs[i].accepted);
            result.error    = seqs[i].error;
        }
    }

    void consume_target_step(target_step_rows & rows, int32_t n_batch_tokens, int32_t off, uint64_t trace_id) {
        pull_recs.clear(); // the records are per decode: batch indices repeat across decodes
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        const auto sampled = sample_cpu_batch(rows, off, n_batch_tokens, trace_id);
        iterate(slots, [&](server_slot & slot) {
            if (cancelled_during_step(slot)) {
                return;
            }
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_PREFIX_PIN_CREATE) {
                    slot.i_batch = -1;
                    finish_runtime_pin(slot, save_prefix_pin(slot));
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(rows, slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(rows, slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                    send_decision(rows, slot, batch.view, slot.i_batch - off);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;

                if (slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && (!slot.spec_draft.empty() || slot.spec_replay)) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            pull_eval(rows, slot, tok_idx);

            llama_token id = LLAMA_TOKEN_NULL;
            if (!sampled.empty()) {
                const auto & result = sampled[slot.id];
                if (result.error) {
                    std::rethrow_exception(result.error);
                }
                id = result.token;
            }
            if (id == LLAMA_TOKEN_NULL) {
                scoped_timer timer(t_sampl, n_sampl);
                // the candidates are read for a request that asked for probabilities, and for no other
                id = common_sampler_sample(slot.smpl.get(), vocab, rows.sample(tok_idx), false, slot.task->params.sampling.n_probs == 0);
            }

            slot.i_batch = -1;

            common_sampler_accept(slot.smpl.get(), id, true);

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = ggml_time_us();

            slot.stats.n_gen += 1;

            if (slot.stats.n_gen == 1) {
                slot.stats.update_prompt_last();
                slot.t_print_last = t_now;
                slot.n_gen_last = 0;
            }

            slot.stats.update_gen_last();

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            lens_write(rows, slot, id, tok_idx, slot.prompt.n_tokens());
            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(rows, slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            if (!process_token(result, slot)) {
                // release slot because of stop condition
                slot.print_timings();
                send_final_response(slot);
                slot.release();

                return;
            }

            slot.print_timings_tg();
        });

        // speculative decoding - main model sample and accept
        ledger_verify_rows(off, n_batch_tokens);
        auto verify = prepare_verify_batch(off, n_batch_tokens);
        verify_cpu_batch(verify, rows, off, trace_id);
        struct spec_commit {
            server_slot * slot;
            bool stopped;
        };
        std::vector<spec_commit> committed;
        std::vector<server_slot *> restored;
        iterate(slots, [&](server_slot & slot) {
            if (cancelled_during_step(slot) || slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_i_batch.empty() || !is_inside_view(slot.spec_i_batch.front())) {
                return;
            }

            std::vector<int> spec_i_batch;
            spec_i_batch.reserve(slot.spec_i_batch.size());
            for (const auto idx : slot.spec_i_batch) {
                spec_i_batch.push_back(idx - off);
            }

            const size_t n_draft = slot.spec_draft.size();
            const bool is_replay = slot.spec_replay.has_value();
            GGML_ASSERT(n_draft > 0 || is_replay);
            GGML_ASSERT(spec_i_batch.size() == n_draft + 1);
            slot.stats.record_draft_verification(spec_i_batch.size(), is_replay);
            slot.spec_i_batch.clear();

            llama_tokens ids;
            size_t n_real = slot.spec_n_real;
            std::vector<completion_token_output> spec_probs;
            if (is_replay) {
                ids = std::move(slot.spec_replay->tokens);
                spec_probs = std::move(slot.spec_replay->probs);
                n_real = slot.spec_replay->n_real;
                slot.spec_replay.reset();
            } else {
                spec_verify_result batched;
                if (!verify.results.empty()) {
                    batched = std::move(verify.results[slot.id]);
                }
                GGML_ASSERT(slot.spec_draft_q.empty() || slot.spec_draft_q.size() == n_draft);
                for (const auto idx : spec_i_batch) {
                    pull_eval(rows, slot, (int) idx);
                }
                std::function<void(size_t, llama_token)> on_sample;
                if (slot.task->params.sampling.n_probs > 0) {
                    on_sample = [&](size_t i, llama_token id) {
                        completion_token_output out;
                        out.tok  = id;
                        out.prob = 1.0f;
                        populate_token_probs(rows, slot, out, slot.task->params.post_sampling_probs, params_base.special, spec_i_batch[i]);
                        spec_probs.push_back(std::move(out));
                    };
                }
                const auto & synth_probs = common_speculative_get_synth_probs(spec.get());

                // drafters that fill no distribution fall back here
                const bool use_rejection = slot.use_spec_rejection() && !slot.spec_draft_q.empty();

                std::vector<llama_sampling_row> verify_rows;
                if (!batched.done) {
                    verify_rows.reserve(spec_i_batch.size());
                    for (int32_t i : spec_i_batch) {
                        verify_rows.push_back(rows.sample(i));
                    }
                }

                std::vector<llama_token> accepted;
                if (batched.done) {
                    if (batched.error) {
                        std::rethrow_exception(batched.error);
                    }
                    accepted = std::move(batched.accepted);
                } else if (!synth_probs.empty()) {
                    // synthetic acceptance replaces verification entirely, so it comes first
                    accepted = server_sample_and_accept_synth(
                            slot.smpl.get(), vocab, verify_rows, slot.spec_draft,
                            synth_probs, slot.spec_synth_rng);
                } else {
                    common_speculative_verify seq;
                    seq.smpl = slot.smpl.get();
                    seq.draft = &slot.spec_draft;
                    seq.rows = std::move(verify_rows);
                    seq.n_remaining = slot.n_remaining();
                    seq.draft_q = use_rejection ? &slot.spec_draft_q : nullptr;
                    common_speculative_sample_and_accept_rows(vocab, seq, !on_sample, on_sample);
                    accepted = std::move(seq.accepted);
                }
                if (use_rejection && synth_probs.empty()) {
                    // the draft rows rejection decided: those kept, and the one it drew in place of a draft token
                    slot.stats.n_draft_reject_rows += std::min(accepted.size(), common_speculative_n_check(n_draft, slot.n_remaining()));
                }
                slot.release_backend_sampler_if_constrained();

                GGML_ASSERT(accepted.size() >= 1);

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();
                if (common_decode_trace::enabled()) {
                    common_decode_trace::mark("stage=accept_candidate sequence=" + std::to_string(slot.id) +
                            " drafted=" + std::to_string(n_draft) + " accepted=" + std::to_string(accepted.size() - 1) +
                            " verified_rows=" + std::to_string(spec_i_batch.size()) +
                            " rollback_rows=" + std::to_string(n_rollback));
                }

                const bool use_ckpt_tgt = spec_uses_ckpt_tgt(n_draft);

                // check for partial draft acceptance
                if (n_rollback > 0) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                            for (size_t i = spec_probs.size(); i < accepted.size(); ++i) {
                                completion_token_output out;
                                out.tok = accepted[i];
                                out.prob = 1.0f;
                                populate_token_probs(rows, slot, out, false, params_base.special, spec_i_batch[i]);
                                spec_probs.push_back(std::move(out));
                            }
                        }

                        // Restore the memory, not the judge. The last sample is an output, not a replay input.
                        slot.spec_draft.assign(accepted.begin(), accepted.end() - 1);
                        slot.spec_draft_q.clear();
                        slot.spec_replay = server_slot::replay_result{std::move(accepted), std::move(spec_probs), n_real};

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        common_decode_trace::range trace_srestore([&] {
                            return "stage=spec_ckpt_restore iteration=" + std::to_string(trace_id);
                        });
                        GGML_ASSERT(ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                        if (slot.ctx_dft) {
                            GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        }

                        slot.mem.seq_rm(slot.id, ckpt.pos_max + 1, -1);

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        restored.push_back(&slot);

                        return;
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                ids = std::move(accepted);
            }

            slot.spec_draft.clear();
            slot.spec_draft_q.clear();
            slot.stats.update_gen_last();

            // Trim draft tokens before delivering verified tokens one by one so context-limit
            // checks and saved slot state match plain decoding.
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            const int pos_first = slot.prompt.n_tokens();

            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", ids.back(), ids.size(), n_draft);

            bool stopped = false;
            size_t n_kept = 0;
            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f;

                if (i < spec_probs.size()) {
                    result.prob  = spec_probs[i].prob;
                    result.probs = std::move(spec_probs[i].probs);
                } else if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                    populate_token_probs(rows, slot, result, false, params_base.special, spec_i_batch[i]);
                }

                slot.stats.n_gen += 1;
                slot.stats.n_draft_delivered += 1;

                if (!params_base.lens_layers.empty()) {
                    lens_write(rows, slot, ids[i], spec_i_batch[i], pos_first + (int) i);
                }

                if (!process_token(result, slot)) {
                    stopped = true;
                    break;
                }

                if (i + 1 < ids.size()) {
                    slot.prompt.tokens.push_back(ids[i]);
                    ++n_kept;
                }
            }

            // Only rows before the last delivered token belong in the cache.
            common_speculative_accept(spec.get(), slot.id, n_kept);
            committed.push_back({&slot, stopped});

            // A landed pad is not a real draft token.
            const size_t n_accepted = std::min(n_kept, n_real);
            slot.stats.n_draft_accepted += n_accepted;
            slot.stats.n_draft_verif_steps += 1;

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                n_accepted_per_pos.resize(common_speculative_n_max(spec.get()), 0);
            }
            for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                n_accepted_per_pos[i]++;
            }
            if (common_decode_trace::enabled()) {
                common_decode_trace::mark("stage=accept sequence=" + std::to_string(slot.id) +
                        " drafted=" + std::to_string(n_draft) + " accepted=" + std::to_string(n_kept));
            }
        });

        if (spec) {
            bool ok = true;
            queue_tasks.yield_to_queue([&]() {
                common_decode_trace::range trace_flush([&] {
                    return "stage=spec_flush iteration=" + std::to_string(trace_id);
                });
                ok = common_speculative_flush(spec.get());
            });
            if (!ok) {
                SRV_ERR("%s", "failed to flush deferred speculative catch-up\n");
                throw std::runtime_error("failed to flush deferred speculative catch-up");
            }
        }

        for (auto * slot : restored) {
            common_speculative_set_state(spec.get(), slot->id, slot->spec_ckpt.data_spec);
        }

        for (const auto & result : committed) {
            server_slot & slot = *result.slot;
            if (!result.stopped) {
                slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);
                slot.print_timings_tg();
                continue;
            }

            auto trim_slot_mem = [&]() -> bool {
                const llama_pos p0 = slot.prompt.tokens.pos_next();
                llama_state_seq_async_wait(slot.ctx_tgt, slot.id);
                if (!llama_memory_seq_rm(llama_get_memory(slot.ctx_tgt), slot.id, p0, -1)) {
                    return false;
                }
                if (slot.ctx_dft) {
                    llama_state_seq_async_wait(slot.ctx_dft, slot.id);
                    if (!llama_memory_seq_rm(llama_get_memory(slot.ctx_dft), slot.id, p0, -1)) {
                        return false;
                    }
                }
                return true;
            };
            if (!trim_slot_mem()) {
                const auto & ckpt = slot.spec_ckpt;
                if (ckpt.n_tokens > 0 && ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                    if (slot.ctx_dft) {
                        GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                    }
                    slot.mem.seq_rm(slot.id, ckpt.pos_max + 1, -1);
                    slot.prompt.tokens.keep_first(ckpt.n_tokens);
                } else {
                    slot.prompt_clear();
                }
            }
            slot.print_timings();
            send_final_response(slot);
            slot.release();
        }
    }

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model
    int n_ctx_slot() const {
        int res = llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        return std::min(res, llama_model_n_ctx_train(model_tgt));
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    void metrics_post_decode(int32_t off, int32_t n_tokens) {
        static const int prep_us = ggml_ledger_slot("server.metrics_prepare_us");
        const ggml_ledger_timer timer(prep_us);
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            auto & slot = slots[t.id_slot];
            if (slot.stats.is_set() && !cancelled_during_step(slot)) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);
    }

    void metrics_finish_decode(int32_t off, int32_t n_tokens, bool has_output) {
        if (has_output) {
            metrics_flush_prompt();
        }

        // Advance prompt timing after the wait to include compute.
        const int64_t t_now = ggml_time_us();
        int32_t last_slot = -1;
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = slots[t.id_slot];
            if (last_slot != t.id_slot) {
                ++slot.prompt_revision;
                last_slot = t.id_slot;
            }
            if (t.is_prompt && slot.stats.is_set() && !cancelled_during_step(slot)) {
                slot.stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        llama_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;
        metrics.n_draft_reject_rows += slot.stats.n_draft_reject_rows;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);

    // the loop has ended and nothing decodes: the sessions are left for the next start (LLAMA_PROMPT_CACHE_DIR)
    impl->store_prompt_cache();
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    std::vector<std::string> tts_voices;
    if (impl->mctx) {
        for (int32_t i = 0; i < mtmd_gen_audio_get_info(impl->mctx).n_voices; i++) {
            tts_voices.push_back(mtmd_gen_audio_voice_name(impl->mctx, i));
        }
    }

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* model_output_modalities */ server_model_output_modalities(impl->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->mctx != nullptr,
        /* has_inp_image           */ impl->chat_params.allow_image,
        /* has_inp_audio           */ impl->chat_params.allow_audio,
        /* has_inp_video           */ impl->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->mtmd_cap.audio_stream,
        /* tts_voices              */ std::move(tts_voices),
        /* json_ui_settings        */ impl->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* pooling_type            */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token           */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token           */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token           */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token           */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token           */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params          */ llama_model_n_params(impl->model_tgt),
        /* model_size              */ llama_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_queue * queue_awake = nullptr; // set while this response keeps the server awake
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
            queue_awake = &queue_tasks;
        }
    }
    ~server_res_generator() {
        if (queue_awake) {
            queue_awake->release_inflight();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        const int retry_after = json_value(error_data, "retry_after", 0);
        if (retry_after > 0) {
            headers["Retry-After"] = std::to_string(retry_after);
        }
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

void server_context::set_video_decoder(const mtmd_helper_video_decoder * decoder) {
    impl->init_opt.video_params.decoder = decoder;
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_chat()) {
        res->error(format_error_response("this server does not support chat/completions", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // This is the case used by OAI compatible chat path with MTMD. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        for (size_t i = 0; i < inputs.size(); i++) {
            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            task.apply_chat_session(chat_session);

            task.id_slot = json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks), chat_session);
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & usage   = arr[0]["usage"];
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }

                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;

                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // simply send HTTP headers and status code
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
    });
}

static json get_res_model_info(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
}

static json get_res_models(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return json{
        {"models", json::array({
            {
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", json::array({""})},
                {"capabilities", meta.has_mtmd ? json::array({"completion","multimodal"}) : json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", "gguf"},
                    {"family", ""},
                    {"families", json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta),
        })}
    };
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
    };

    if (!params.server_connect_code.empty()) {
        props["connect_code"] = params.server_connect_code;
    }
    if (!meta.tts_voices.empty()) {
        props["voices"] = meta.tts_voices;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta);
}

// body of /tts and /v1/audio/speech; multipart form fields arrive as strings, the numeric and boolean params get their types back
static json parse_tts_body(const server_http_req & req) {
    json body = json::parse(req.body);
    for (const char * k : { "top_k", "n_predict", "max_tokens", "seed", "flow_steps" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stoll(body[k].get<std::string>());
        }
    }
    for (const char * k : { "top_p", "temperature", "repeat_penalty", "speed", "loudness", "cfg_scale" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stof(body[k].get<std::string>());
        }
    }
    if (body.contains("stream") && body["stream"].is_string()) {
        body["stream"] = body["stream"] == "true";
    }
    return body;
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping();
            });
            if (!result) {
                if (!req.should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics();
        }

        return res;
    };

    this->get_prefix_pins = [this](const server_http_req & req) {
        return handle_prefix_pin(req, SERVER_TASK_TYPE_PREFIX_PIN_LIST);
    };
    this->post_prefix_pin = [this](const server_http_req & req) {
        return handle_prefix_pin(req, SERVER_TASK_TYPE_PREFIX_PIN_CREATE);
    };
    this->delete_prefix_pin = [this](const server_http_req & req) {
        return handle_prefix_pin(req, SERVER_TASK_TYPE_PREFIX_PIN_DROP);
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->to_json());
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    // The engine's ledger as it stands (ggml-ledger.h): a reader takes it before and after a stretch of work and reads
    // the difference. It holds counts and times, never text, and reading it touches no slot and no device.
    this->get_ledger = [this](const server_http_req &) {
        auto res = create_response(true);
        std::string text(ggml_ledger_json(nullptr, 0), '\0');
        ggml_ledger_json(text.data(), text.size());
        text.resize(text.size() - 1);
        res->ok(json::parse(text));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
            res->ok(get_res_props(*meta, params, false));
        }
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = SERVER_CONTROL_ACTION_REASONING_END;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP,
            session);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const server_http_req & req, server_http_context::ws_conn & conn) {
        // make sure sleep state is handled by create_response()
        auto res = create_response();

        auto send_event = [&conn](json ev) {
            ev["event_id"] = "event_" + random_string();
            conn.send(safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        // models that answer after the audio hold a conversation, see server-realtime.h
        // live transcription: Voxtral Realtime (no chat), or an "asr" model in a session opened with ?intent=transcription
        const bool live_asr = !ctx_server.asr_prompt.empty() && req.get_param("intent") == "transcription";
        if (ctx_server.mtmd_cap.audio_duplex || (ctx_server.mtmd_cap.audio_stream && ctx_server.mtmd_cap.chat && !live_asr)) {
            server_realtime_conversation({queue_tasks, queue_results, *meta, params, ctx_server.mctx, ctx_server.mtmd_cap, ctx_server.vocab}, conn);
            return;
        }

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + random_string();
        const int model_rate = mtmd_get_audio_sample_rate(ctx_server.mctx);
        json session_config = json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", model_rate}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](server_control_action action, std::vector<float> && audio) {
            server_response_reader ctl(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.post_task(std::move(task));
            auto result = ctl.next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            int                        input_rate = model_rate;
            mtmd_helper::resampler_ptr resampler; // input_rate -> model_rate
            std::string msg;
            while (conn.read(msg) != 0) {
                json ev;
                try {
                    ev = json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    const json session = json_value(ev, "session", json::object());
                    const json audio   = session.is_object() ? session.value("audio", json::object()) : json::object();
                    const json in      = audio.is_object() ? audio.value("input", json::object()) : json::object();
                    if (in.is_object() && in.contains("format") && in["format"].is_object()) {
                        const int rate = json_value(in["format"], "rate", input_rate);
                        if (rate < 8000 || rate > 192000) {
                            send_error_event("session.update: the input audio rate must be between 8000 and 192000 Hz", "invalid_request_error");
                            continue;
                        }
                        if (rate != input_rate) {
                            input_rate = rate;
                            resampler.reset();
                            session_config["audio"]["input"]["format"]["rate"] = rate;
                        }
                    }
                    send_event(json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!resampler) {
                        resampler.reset(mtmd_helper_resampler_init(input_rate, model_rate));
                        if (!resampler) {
                            send_error_event("failed to initialize the audio resampler", "server_error");
                            break;
                        }
                    }
                    const float * out = nullptr;
                    const int64_t n   = mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
                    if (n < 0) {
                        send_error_event("failed to resample the audio", "server_error");
                        break;
                    }
                    if (n == 0) {
                        continue;
                    }
                    if (out != samples.data()) {
                        samples.assign(out, out + n);
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // completed is sent once the rows of the committed audio are decoded (audio_commit_drained below)
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? json(nullptr) : json(item_prev)},
                        {"item_id",          item_id},
                    });
                } else if (type == "input_audio_buffer.clear") {
                    send_event(json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->is_error()) {
                send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
                if (partial->audio_commit_drained) {
                    // complete the committed item and open the next one
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + random_string();
                } else if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC,
            session);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        common_chat_session session;   // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta));
        }
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        return handle_rerank_impl(req);
    };

    this->post_tts = [this](const server_http_req & req) {
        return handle_tts_impl(req, parse_tts_body(req));
    };

    this->post_speech_oai = [this](const server_http_req & req) {
        json body = convert_speech_to_tts(parse_tts_body(req));
        SRV_DBG("%s\n", "Request converted: OpenAI Speech -> TTS");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        return handle_tts_impl(req, std::move(body));
    };

    this->post_systemone = [this](const server_http_req & req) {
        auto res = create_response();
        const auto & decision = ctx_server.decision;
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res->error(format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);
        const auto questions = decision.parse_questions(body, meta->has_inp_audio);
        const size_t set_size = decision.set_size(questions);

        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        if (!files.empty() && (!decision.can_use_images() || !meta->has_inp_image)) {
            res->error(format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions, or per packed set
        const bool is_packed = decision.is_joint() || set_size > 0;
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            if (decision.is_joint()) {
                server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                task.id = rd.get_new_id();
                decision.fill_task_joint(state, questions, files, ctx_server.mctx, ctx_server.init_opt, task);
                tasks.push_back(std::move(task));
            } else if (set_size > 0) {
                for (size_t i = 0; i < questions.size(); i += set_size) {
                    const std::vector<server_decision_question> set(questions.begin() + i, questions.begin() + std::min(questions.size(), i + set_size));
                    server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                    task.id = rd.get_new_id();
                    decision.fill_task_set(state, set, files, ctx_server.mctx, ctx_server.init_opt, task);
                    tasks.push_back(std::move(task));
                }
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task(state, questions, question, variant, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (decision.can_share_prompt()) {
                tasks = server_decision_group_tasks(std::move(tasks), params.n_parallel);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.should_stop);

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (is_packed) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result].get());
                GGML_ASSERT(result != nullptr && i_score + question.options.size() <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + question.options.size());
                if (i_score == 0) {
                    n_tokens += result->n_tokens;
                }
                i_score += question.options.size();
                if (i_score == result->scores.size()) {
                    i_result++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty());
        }

        res->ok(json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_prefix_pin(const server_http_req & req, server_task_type type) {
    auto res = create_response();
    if (params.prefix_cache_pins == 0 || params.api_keys.empty()) {
        res->error(format_error_response("Prefix pin management requires --prefix-cache-pins, --kv-unified, --cache-ram and an API key",
                ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    server_task task(type);
    if (type == SERVER_TASK_TYPE_PREFIX_PIN_CREATE) {
        const json body = json::parse(req.body);
        llama_tokens tokens;
        if (body.contains("content") && body.at("content").is_string() && !body.contains("tokens")) {
            const auto text = body.at("content").get<std::string>();
            if (text.empty()) {
                throw std::invalid_argument("Prefix text must be nonempty");
            }
            tokens = common_tokenize(ctx_server.vocab, text, true, true);
        } else if (body.contains("tokens") && body.at("tokens").is_array() && !body.contains("content")) {
            for (const auto & value : body.at("tokens")) {
                if (!value.is_number_integer() || value.get<uint64_t>() >= (uint64_t) llama_vocab_n_tokens(ctx_server.vocab)) {
                    throw std::invalid_argument("Invalid prefix token ID");
                }
                tokens.push_back(value.get<llama_token>());
            }
        } else {
            throw std::invalid_argument("Expected content or an array of token IDs");
        }
        if (tokens.empty() || tokens.size() >= (size_t) meta->slot_n_ctx) {
            throw std::invalid_argument("Prefix must be nonempty and leave room for a suffix");
        }
        task.tokens = server_tokens(tokens, false);
    } else if (type == SERVER_TASK_TYPE_PREFIX_PIN_DROP) {
        const std::string id = req.get_param("pin_id");
        const auto parsed = std::from_chars(id.data(), id.data() + id.size(), task.prefix_pin_id);
        if (parsed.ec != std::errc() || parsed.ptr != id.data() + id.size() || task.prefix_pin_id == 0) {
            throw std::invalid_argument("Invalid prefix pin ID");
        }
    }

    task.id = res->rd.get_new_id();
    res->rd.post_task(std::move(task));
    auto result = res->rd.next(req.should_stop);
    if (result) {
        if (result->is_error()) {
            res->error(result->to_json());
        } else {
            res->ok(result->to_json());
        }
    }
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const json & p) {
        if (p.is_object() && p.contains("content")) {
            return tokenize_oai_content_array(ctx_server.vocab, ctx_server.mctx, meta->chat_params, p.at("content"), true, true, ctx_server.init_opt);
        }
        return tokenize_input_subprompt(ctx_server.vocab, ctx_server.mctx, p, true, true, ctx_server.init_opt);
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<server_tokens> tokenized_prompts;
    if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(format_error_response("\"input\" must not be empty", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_rerank_impl(const server_http_req & req) {
    auto res = create_response();
    if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const json body = json::parse(req.body);

    // if true, use TEI API format, otherwise use Jina API format
    // Jina: https://jina.ai/reranker/
    // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
    bool is_tei_format = body.contains("texts");

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const json & item, std::string & out_text, std::vector<raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        json text = item.value("text", json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        json image = item.value("image", json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                handle_media(out_files, url, params.media_path, params.media_allow_private_urls);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    json documents_json = json_value(body, "documents",
        json_value(body, "texts", json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(format_error_response("\"documents\" must be a non-empty array of strings or objects", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(format_error_response("\"top_n\" must be >= 0", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query_str, documents[i], query_files, document_files[i], ctx_server.init_opt);
            server_task task = server_task(SERVER_TASK_TYPE_RERANK);
            task.id     = rd.get_new_id();
            task.tokens = std::move(tmp);
            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = format_response_rerank(
        body,
        meta->model_name,
        responses,
        is_tei_format,
        documents,
        top_n);

    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_tts_impl(const server_http_req & req, json body) {
    auto res = create_response();
    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_tts()) {
        res->error(format_error_response("this server does not support audio generation", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const auto info = mtmd_gen_audio_get_info(ctx_server.mctx);

    std::string prompt = json_value(body, "input", json_value(body, "prompt", std::string()));
    if (prompt.empty()) {
        res->error(format_error_response("\"input\" must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const std::string response_format = json_value(body, "response_format", std::string("wav"));
    const bool pcm16 = response_format == "pcm16";

    server_task task(SERVER_TASK_TYPE_TTS);
    server_schema::eval_tts_schema(params, task, body);
    const bool stream = task.params.stream;
    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    const std::string lang       = json_value(body, "lang", params.tts_lang);
    // speaker_ref in the request overrides the default voice
    const bool has_speaker_ref   = req.files.count("speaker_ref") > 0 || !json_value(body, "speaker_ref_b64", std::string()).empty();
    const std::string voice      = json_value(body, "voice", has_speaker_ref ? std::string() : params.tts_voice);
    // raw_prompt: the input goes to the model as is (e.g. phonemes), the "tts" chat template is skipped
    const bool raw_prompt        = json_value(body, "raw_prompt", false);
    const auto g2p = [this](const std::string & word) {
        char buf[512];
        return mtmd_gen_audio_g2p(ctx_server.mctx, word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
    };
    const std::string tts_prompt = raw_prompt ? std::string() : common_chat_get_tts_prompt(meta->chat_params.tmpls.get(), prompt, lang, voice, g2p);
    // a model with predefined voices only speaks with one of them
    mtmd::bitmap_ptr voice_ref;
    if (!voice.empty() && info.n_voices > 0) {
        voice_ref.reset(mtmd_gen_audio_get_voice(ctx_server.mctx, voice.c_str()));
        if (!voice_ref) {
            res->error(format_error_response("unknown voice \"" + voice + "\", see \"voices\" in GET /props", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.tts_inp.set_prompt(tts_prompt.empty() ? prompt : tts_prompt);
    task.tts_inp.set_lang(lang);
    task.tts_inp.set_speaker_ref_text(json_value(body, "speaker_ref_text", std::string()));
    task.tts_inp.data.stream    = stream;
    task.tts_inp.data.out_type  = response_format == "pcm" || pcm16
        ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    // note: -1 is clamped to 0 by the sampler, it will disable the penalty
    task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
    task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
    if (task.tts_inp.data.top_k > 0) {
        task.params.sampling.top_k = task.tts_inp.data.top_k;
    }
    if (task.tts_inp.data.top_p > 0) {
        task.params.sampling.top_p = task.tts_inp.data.top_p;
    }
    if (task.tts_inp.data.temp >= 0) {
        task.params.sampling.temp = task.tts_inp.data.temp;
    }

    // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
    const unsigned char * speaker_ref_data = nullptr;
    size_t speaker_ref_len  = 0;
    std::string speaker_ref_b64_decoded;

    auto speaker_ref_file = req.files.find("speaker_ref");
    if (speaker_ref_file != req.files.end()) {
        speaker_ref_data = speaker_ref_file->second.data.data();
        speaker_ref_len  = speaker_ref_file->second.data.size();
    } else {
        std::string speaker_ref_b64 = json_value(body, "speaker_ref_b64", std::string());
        if (!speaker_ref_b64.empty()) {
            try {
                speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
            } catch (const std::exception &) {
                res->error(format_error_response("\"speaker_ref_b64\" is not valid base64", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
            speaker_ref_len  = speaker_ref_b64_decoded.size();
        }
    }

    if (speaker_ref_len > 0) {
        if (voice_ref) {
            res->error(format_error_response("\"voice\" and \"speaker_ref\" cannot be used together", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!mtmd_support_audio(ctx_server.mctx)) {
            res->error(format_error_response("this model has no voice encoder, \"speaker_ref\" cannot be used", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_buf(ctx_server.mctx, speaker_ref_data, speaker_ref_len, false, ctx_server.init_opt);
        if (!wrapper.bitmap) {
            res->error(format_error_response("failed to decode \"speaker_ref\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(wrapper.bitmap));
    } else if (voice_ref) {
        task.tts_inp.set_speaker_ref(std::move(voice_ref));
    } else if (info.n_voices > 0) {
        // without a voice prompt the model produces near silence: the first voice is the default
        const char * first = mtmd_gen_audio_voice_name(ctx_server.mctx, 0);
        SRV_WRN("no voice given, speaking with \"%s\"\n", first);
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(mtmd_gen_audio_get_voice(ctx_server.mctx, first)));
    } else {
        SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
    }

    auto & rd = res->rd;
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));

    // raw LE samples, channels interleaved; audio/L16 would imply 16-bit big-endian (RFC 2586)
    const std::string pcm_type = "audio/pcm;rate=" + std::to_string(info.sample_rate) +
        (info.n_channels > 1 ? ";channels=" + std::to_string(info.n_channels) : "");
    const std::string content_type = pcm16 ? pcm_type + ";encoding=signed-int;bits=16"
        : response_format == "pcm" ? pcm_type + ";encoding=float;bits=32"
        : "audio/wav";

    // the pipeline outputs float32 samples
    auto take_audio = [pcm16](server_task_result_tts * tts_res) {
        const std::string & audio = tts_res->audio;
        return pcm16 ? pcm_f32_to_s16((const float *) audio.data(), audio.size() / sizeof(float)) : std::move(tts_res->audio);
    };

    if (!stream) {
        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
        GGML_ASSERT(tts_res != nullptr);
        res->status       = 200;
        res->content_type = content_type;
        res->data         = take_audio(tts_res);
        return res;
    } else {
        auto first_result = rd.next(req.should_stop);
        if (!first_result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        auto * first_tts_res = dynamic_cast<server_task_result_tts *>(first_result.get());
        GGML_ASSERT(first_tts_res != nullptr);

        res->status       = 200;
        res->content_type = content_type;
        res->data          = take_audio(first_tts_res);
        bool is_done       = first_tts_res->final;

        res->set_next([res_this = res.get(), is_done, take_audio](std::string & output) mutable -> bool {
            // flush buffered audio before is_done - the first result can already be final
            if (!res_this->data.empty()) {
                output = std::move(res_this->data);
                res_this->data.clear();
                return true;
            }
            if (is_done) {
                return false;
            }
            if (res_this->should_stop()) {
                return false;
            }

            server_response_reader & rd = res_this->rd;
            if (!rd.has_next()) {
                return false;
            }
            auto result = rd.next([&res_this]() { return res_this->should_stop(); });
            if (!result || result->is_error()) {
                return false;
            }
            auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
            GGML_ASSERT(tts_res != nullptr);
            output  = take_audio(tts_res);
            is_done = tts_res->final;
            return true;
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    common_chat_session session; // dummy, unused
    json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
    json prompt = body_parsed.at("prompt");
    // SRV_DBG("prompt = %s\n", prompt.dump().c_str());

    // TODO @ngxson : refactor this code block, move this to server-common and reuse it in other places
    size_t n_tokens;
    if (ctx_server.mctx != nullptr) {
        if (!prompt.is_string()) {
            throw std::runtime_error("for mtmd, input prompt must be a string.");
        }
        n_tokens = process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt, true).size();
    } else {
        n_tokens = tokenize_mixed(ctx_server.vocab, prompt, true, true).size();
    }

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        cached_models  = get_res_models(*meta);
        cached_props   = get_res_props(*meta, params, true);
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
