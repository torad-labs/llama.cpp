// Slot state, server_batch, checkpoint buffers, and slot checkpoint/draft persistence.
#include "server-context-impl.h"

void server_batch::init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
    this->n_tokens_alloc = n_tokens_alloc;
    this->n_embd = n_embd;
    view = common_batch(ctx);
    tokens.reserve(n_tokens_alloc);
}

bool server_batch::add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt) {
    if ((int32_t)tokens.size() >= n_tokens_alloc) {
        return false;
    }
    tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
    return true;
}

bool server_batch::add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt) {
    if ((int32_t)tokens.size() >= n_tokens_alloc) {
        return false;
    }
    tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
    tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
    embd.insert(embd.end(), embd_in, embd_in + n_embd);
    return true;
}

bool server_batch::has_embd() const {
    return !embd.empty();
}

void server_batch::clear() {
    tokens.clear();
    embd.clear();
    view.clear();
    slot_batched      = nullptr;
    alora_scale       = -1.0f;
    alora_disabled_id = 0;
}

int32_t server_batch::size() const {
    return (int32_t)tokens.size();
}

void server_batch::truncate(int32_t n) {
    GGML_ASSERT(n >= 0 && n <= size());
    for (int32_t i = n; i < size(); i++) {
        if (tokens[i].i_embd >= 0) {
            embd.resize((size_t) tokens[i].i_embd * n_embd);
            break;
        }
    }
    tokens.resize(n);
}

void server_batch::set_output(int32_t idx, bool output) {
    GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
    tokens[idx].output = output;
}

void server_batch::set_decision_order(int32_t idx, int32_t order) {
    GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
    tokens[idx].decision_order = order;
}

void server_batch::set_decision_group(int32_t idx, int32_t group) {
    GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
    tokens[idx].decision_group = group;
}

void server_batch::render(int32_t off, int32_t n_tokens) {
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

void checkpoint_buffers::give(common_state_data & tgt, common_state_data & dft) {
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

bool checkpoint_buffers::take(common_state_data & tgt, common_state_data & dft) {
    std::lock_guard<std::mutex> lock(mutex);
    if (kept.empty()) {
        return false;
    }
    tgt.swap(kept.back().first);
    dft.swap(kept.back().second);
    kept.pop_back();
    return true;
}

void checkpoint_buffers::made(size_t n_tgt, size_t n_dft) {
    {
        std::lock_guard<std::mutex> lock(mutex);
        size_tgt = n_tgt;
        size_dft = n_dft;
    }
    cv.notify_one();
}

void checkpoint_buffers::run() {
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

void server_slot::checkpoints_wait() const {
    for (const int32_t row : ckpt_staged) {
        llama_state_staged_wait(ctx_tgt, row);
    }
    ckpt_staged.clear();
}

void server_slot::checkpoint_spare(const std::shared_ptr<const common_prompt_checkpoint> & ptr) {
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

double server_slot::victim_cost(int64_t t_now) const {
    const double idle = std::max(0.0, (t_now - t_last_used) / 1e6);
    if (slot_victim_idle_legacy()) {
        return prompt.n_tokens() / std::max(1.0, idle);
    }
    return prompt.n_tokens() * (0.17 + 0.83 / (1.0 + idle / slot_victim_return_s()));
}

bool server_slot::is_victim_before(const server_slot & other, int64_t t_now) const {
    if (!slot_victim_lru_legacy()) {
        const double cost       = victim_cost(t_now);
        const double cost_other = other.victim_cost(t_now);
        if (cost != cost_other) {
            return cost < cost_other;
        }
    }
    return t_last_used < other.t_last_used;
}

server_prompt_cache_result server_slot::prompt_save(server_prompt_cache & prompt_cache,
        const server_prompt_cache_state * protect, bool allow_evict, bool async,
        server_prompt_cache_reason reason, server_prompt_cache_save * info) const {
    checkpoints_wait();
    return prompt_cache.save(prompt, ctx_tgt, ctx_dft, spec, id, protect, allow_evict, async, reason, info);
}

bool server_slot::prompt_load(server_prompt_cache & prompt_cache, const server_prompt_cache_state * selected, bool consume) {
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

bool server_slot::copy_pending() const {
    return llama_state_seq_async_pending(ctx_tgt, id) || (ctx_dft && llama_state_seq_async_pending(ctx_dft, id));
}

void server_slot::copy_wait() const {
    llama_state_seq_async_wait(ctx_tgt, id);
    if (ctx_dft) {
        llama_state_seq_async_wait(ctx_dft, id);
    }
}

void server_slot::prompt_clear() {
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

void server_slot::reset() {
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

void server_slot::release_backend_sampler_if_constrained() {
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

void server_slot::init_sampler() const {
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

bool server_slot::need_embd() const {
    GGML_ASSERT(task);
    return task->need_embd();
}

bool server_slot::can_split() const {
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

bool server_slot::can_batch_with(server_slot & other_slot) const {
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

int32_t server_slot::n_remaining() const {
    return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
}

bool server_slot::has_budget() const {
    return n_predict_max == -1 || n_remaining() > 0;
}

bool server_slot::is_processing() const {
    return state != SLOT_STATE_IDLE;
}

bool server_slot::can_speculate() const {
    return !!spec;
}

bool server_slot::use_spec_rejection() const {
    return task && task->params.sampling.temp > 0.0f &&
        !(smpl && llama_sampler_chain_coupled(common_sampler_get(smpl.get())));
}

void server_slot::add_token(const completion_token_output & token) {
    if (!is_processing()) {
        SLT_WRN(*this, "%s", "slot is not processing\n");
        return;
    }

    generated_token_probs.push_back(token);
}

int server_slot::get_n_draft_max(int32_t n_generating, int32_t n_per_slot) const {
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

void server_slot::spec_draft_cut(size_t n) {
    spec_draft.resize(std::min(n, spec_draft.size()));
    spec_draft_q.resize(std::min(n, spec_draft_q.size()));
}

void server_slot::spec_draft_pad(size_t n, llama_token pad) {
    if (!spec_draft_q.empty()) {
        spec_draft_q.resize(n, std::vector<llama_token_data>{ { pad, 0.0f, 1.0f } });
    }
    spec_draft.resize(n, pad);
}

void server_slot::handle_last_sampled_token(server_batch & batch, size_t n_draft_rows) {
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

void server_slot::release() {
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

size_t server_slot::find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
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

void server_slot::print_timings_tg() {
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

void server_slot::print_timings_pp() const {
    const double t_prompt_total = stats.t_prompt_ms();

    if (t_prompt_total < 3000.0) {
        return;
    }

    const double n_prompt_second = stats.n_prompt_tps();
    const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

    SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
            (int) stats.n_prompt_processed, f_progress, t_prompt_total / 1e3, n_prompt_second);
}

void server_slot::print_timings() const {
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

json server_slot::to_json(bool only_metrics, int32_t pending_rows) const {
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

void server_slot::copy_memory_to(server_slot & other) const {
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

void server_slot::copy_prompt_to(server_slot & other) const {
    copy_memory_to(other);

    other.prompt = prompt.clone();
    ++other.prompt_revision;

    std::vector<uint8_t> spec_state;
    common_speculative_get_state(spec, id, spec_state);
    common_speculative_set_state(spec, other.id, spec_state);
}

void server_slot::copy_state_to(server_slot & other) const {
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

void server_context_impl::create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max, bool pinned) {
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

bool server_context_impl::ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
    if (!ifs.read((char *) dst, size)) {
        return false;
    }
    n_read += size;
    return true;
}

void server_context_impl::ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
    ofs.write((const char *) src, size);
    n_written += size;
}

bool server_context_impl::save_slot_checkpoints(const std::string & filepath, const server_slot & slot, const server_prompt & prompt, size_t & n_written) const {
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

size_t server_context_impl::load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const {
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

bool server_context_impl::save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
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

size_t server_context_impl::load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const {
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

size_t server_context_impl::save_parked_slot_payload(const std::string & filepath, const std::vector<char> & packed,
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

void server_context_impl::save_slot_file(const server_task & task, const server_slot & slot, const server_prompt_cache_state * parked) {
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

