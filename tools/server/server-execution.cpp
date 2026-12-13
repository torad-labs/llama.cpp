// Per-step batch preparation, target execution, speculative verification, and post-decode handling.
#include "server-context-impl.h"

std::vector<llama_token> server_sample_and_accept_synth(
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


int encode_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx) {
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


int process_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx, size_t & n_tokens_out) {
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


bool add_mtmd_chunk(const server_slot & slot, const mtmd_input_chunk * chunk, const float * embd, server_batch & batch) {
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


void server_context_impl::iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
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

void server_context_impl::iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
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

void server_context_impl::abort_all_slots(const std::string & reason) {
    for (auto & slot : slots) {
        if (slot.is_processing()) {
            prepared_prompts.cancel(slot.task->id);
            send_error(slot, reason, ERROR_TYPE_SERVER);
            slot.release();
        }
    }
}

int64_t server_context_impl::growth_reserve(const server_slot & slot) const {
    if (!slot.task->need_sampling()) {
        return 0;
    }
    const int64_t rem = std::min<int64_t>(slot.n_remaining(),
            slot.n_ctx - std::max<int64_t>(slot.task->n_tokens(), slot.prompt.n_tokens()));
    return std::max<int64_t>(1, std::min<int64_t>(rem, params_base.kv_unified_growth_reserve));
}

bool server_context_impl::can_fail(const server_slot & slot) const {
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

bool server_context_impl::waits_for(const server_slot & waiter, const server_slot & slot) {
    return waiter.task->id_parent == slot.task->id ||
        (waiter.prefix_source.slot == slot.id && waiter.prefix_source.task == slot.task->id);
}

server_slot * server_context_impl::newest_slot(bool admitting) {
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

server_slot * server_context_impl::untried_generator() {
    for (auto & slot : slots) {
        if (slot.state == SLOT_STATE_GENERATING && !slot.audio_wait &&
                slot.task->type != SERVER_TASK_TYPE_TTS && slot.task->type != SERVER_TASK_TYPE_REALTIME &&
                !pool_stalled_tasks.count(slot.task->id)) {
            return &slot;
        }
    }
    return nullptr;
}

void server_context_impl::prune_batch(int32_t off, llama_seq_id hold) {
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

void server_context_impl::hold_generation(server_slot & slot, int32_t off) {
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

void server_context_impl::group_prompt_chunks(int32_t off_start, int32_t off_end) {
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
        const int out_kind = is_prompt ? prompt_run_output_kind(batch.tokens, i, j) : -1;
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
                std::vector<server_batch_row> tmp;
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

server_decode_plan server_context_impl::plan_target_step(int32_t off, int32_t n_max) const {
    const auto & first = batch.tokens[off];
    const bool separate = params_base.n_prompt_chunk > 0 ||
            (!first.is_prompt && spec && common_speculative_dspark_adaptive(spec.get()));
    const int32_t ubatch = llama_n_ubatch(ctx_tgt);
    const int32_t chunk = params_base.n_prompt_chunk > 0 && first.is_prompt && slots[first.id_slot].can_split() ?
            std::min(params_base.n_prompt_chunk, ubatch) : 0;
    auto plan = server_decode_plan::from_rows(batch.tokens, off, n_max, separate, chunk, ubatch);
    for (const auto & slot : slots) {
        if (!slot.spec_i_batch.empty()) {
            plan.fit_draft(slot.id, slot.spec_i_batch.front(), slot.spec_i_batch.back(), slot.spec_replay.has_value());
        }
    }
    return plan;
}

void server_context_impl::render_target_step(const server_decode_plan & plan) {
    if (plan.trim_slot >= 0) {
        auto & slot = slots[plan.trim_slot];
        const int32_t last = slot.spec_i_batch.back();
        const int32_t end = plan.end;
        const int32_t off = plan.begin;
        GGML_ASSERT(slot.spec_i_batch.front() == off);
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
    batch.render(plan.begin, plan.size());
}

bool server_context_impl::slot_audio_step(server_slot & slot) {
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

bool server_context_impl::update_slots() {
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

    return execute_batch(trace_id);
}

bool server_context_impl::execute_batch(uint64_t trace_id) {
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
            const auto plan = plan_target_step(off, n_batch);
            n_tokens = plan.size();
            ret = execute_target_step(plan, trace_id, refused_before_issue);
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

void server_context_impl::process_realtime_slots() {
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

void server_context_impl::process_tts_slots() {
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

void server_context_impl::prepare_slot_contexts() {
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
}

server_context_impl::generation_round server_context_impl::select_generators() {
    generation_round round;
    auto & slot_batched = batch.slot_batched;
    int32_t n_replay_rows = 0;
    int32_t n_replays = 0;
    for (const auto & slot : slots) {
        if (slot.state != SLOT_STATE_GENERATING) {
            continue;
        }
        ++round.n_generating;
        if (slot.spec_replay) {
            n_replay_rows += slot.spec_draft.size() + 1;
            ++n_replays;
        }
    }
    const int32_t batch_row_cap = spec && common_speculative_dspark_adaptive(spec.get())
        ? std::min<int32_t>(batch.n_tokens_alloc, common_dspark_depth::moe_banks_max_rows)
        : batch.n_tokens_alloc;
    int32_t n_regular_slots = std::max(0, batch_row_cap - n_replay_rows);
    round.n_draft_per_slot = std::max(0, n_regular_slots /
            std::max(1, round.n_generating - n_replays) - 1);

    // Select generators in admission order before preparing any draft checkpoint.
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

        round.slots.push_back(&slot);
        n_regular_slots -= !slot.spec_replay;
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
    return round;
}

void server_context_impl::prepare_slot_draft(server_slot & slot, const generation_round & round, std::vector<server_slot *> & drafting) {
    common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

    const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
    const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

    if (slot.spec_replay) {
        return; // this slot already has its exact replay input
    }

    const int n_draft_max = slot.get_n_draft_max(round.n_generating, round.n_draft_per_slot);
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
            draft_params.n_generating = round.n_generating;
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

void server_context_impl::checkpoint_slot_draft(server_slot & slot) {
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
}

int32_t server_context_impl::append_generators(uint64_t trace_id) {
    auto round = select_generators();
    auto & generating = round.slots;
    std::vector<server_slot *> drafting;
    if (spec) {
        iterate(generating, [&](server_slot & slot) {
            prepare_slot_draft(slot, round, drafting);
        });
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
            checkpoint_slot_draft(slot);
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
        const int n_slot_max = std::min(slot.n_ctx - slot.prompt.n_tokens() - 2, round.n_draft_per_slot);
        slot.handle_last_sampled_token(batch, std::min<size_t>(n_draft_rows, (size_t) std::max(0, n_slot_max)));
    });

    return (int32_t) generating.size();
}

void server_context_impl::pre_decode(uint64_t trace_id) {
    prepare_slot_contexts();
    batch.clear();
    const int32_t n_generating = append_generators(trace_id);
    const int32_t n_generated = batch.size();
    const int32_t n_batch = llama_n_batch(ctx_tgt);
    if (params_base.n_prompt_step_ms > 0 && !prompt_budget.enabled()) {
        prompt_budget.init(params_base.n_prompt_step_ms,
                params_base.n_prompt_step > 0 ? std::min(params_base.n_prompt_step, n_batch) : n_batch);
    }
    const server_prompt_plan plan(n_batch, n_generated,
            prompt_budget.enabled() ? prompt_budget.allowance() : params_base.n_prompt_step,
            std::min<int32_t>(params_base.n_prompt_chunk, llama_n_ubatch(ctx_tgt)));

    if (params_base.cont_batching || n_generated == 0) {
        append_prompts(plan, trace_id);
    }

    if (prompt_budget.enabled()) {
        const int32_t n_before   = prompt_budget.allowance();
        const bool    over_floor = prompt_budget.floor_over_us() > 0;
        prompt_budget.step(ggml_time_us(), n_generating, batch.size() - n_generated);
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

void server_context_impl::append_prompts(const server_prompt_plan & plan, uint64_t trace_id) {
    auto & slot_batched = batch.slot_batched;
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
    append_prompt_round(plan, prompting, add_ok, trace_id);
    group_prompt_chunks(plan.generated, batch.size());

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
            if (add_ok && batch.size() < plan.batch_limit) {
                SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
            }
        } else if (slot.state == SLOT_STATE_STARTED && !slot.copy_pending() &&
                std::find(prompting.begin(), prompting.end(), &slot) == prompting.end()) {
            children.push_back(&slot);
        }
    }
    if (!children.empty()) {
        append_prompt_round(plan, children, add_ok, trace_id);
    }
}

void server_context_impl::append_prompt_round(const server_prompt_plan & plan, std::vector<server_slot *> & prompting, bool & add_ok, uint64_t trace_id) {
    const auto remaining_rows = [](const server_slot & slot) {
        return std::max(0, slot.task->n_tokens() -
                (slot.state == SLOT_STATE_PROCESSING_PROMPT ? slot.prompt.n_tokens() : 0));
    };
    std::vector<int32_t> remaining;
    const bool legacy = prompt_share_legacy();
    if (!legacy) {
        remaining.reserve(prompting.size());
        for (const auto * slot : prompting) {
            if (!plan.chunk || slot->can_split()) {
                remaining.push_back(remaining_rows(*slot));
            }
        }
    }
    const auto round = plan.round(batch.size(), std::move(remaining), legacy);
    int32_t pending = (int32_t) prompting.size();
    iterate(prompting, [&](server_slot & slot) {
        const int32_t readers_left = pending--;
        if (!add_ok || batch.size() >= plan.batch_limit || !slot.is_processing() ||
                slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME ||
                slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT ||
                (batch.slot_batched && !batch.slot_batched->can_batch_with(slot))) {
            return;
        }
        if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
            const int32_t limit = round.fill_limit(batch.size(), remaining_rows(slot), slot.can_split(), readers_left);
            if (batch.size() < limit) {
                append_slot_prompt(slot, limit, plan.generated, add_ok, trace_id);
            }
        } else if (!batch.slot_batched) {
            batch.slot_batched = &slot;
        }
    });
}

bool server_context_impl::begin_slot_prompt(server_slot & slot, const server_known_prompt * known_prompt,
        int32_t n_batch, int32_t n_ubatch, uint64_t trace_id) {
    const auto & input_tokens = slot.task->tokens;
    slot.stats.update_prompt_start();

    slot.state = SLOT_STATE_PROCESSING_PROMPT;

    SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
            slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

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

        return false;
    }

    // TODO: support memory-less logits computation
    // a decision reads its logits from the one batch of its prompt
    if (slot.task->need_logits() && !llama_get_memory(ctx_tgt) && slot.task->type != SERVER_TASK_TYPE_DECISION) {
        send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
        slot.release();
        return false;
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
            return false;
        }

        if (slot.task->n_tokens() > slot.n_ctx) {
            send_error(
                slot,
                string_format(
                    "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                    slot.task->n_tokens(), slot.n_ctx),
                ERROR_TYPE_EXCEED_CONTEXT_SIZE);
            slot.release();
            return false;
        }
    } else {
        if (slot.task->n_tokens() >= slot.n_ctx) {
            send_error(slot,
                       string_format("request (%d tokens) exceeds the available context size (%d "
                                     "tokens), try increasing it",
                                     slot.task->n_tokens(), slot.n_ctx),
                       ERROR_TYPE_EXCEED_CONTEXT_SIZE);
            slot.release();
            return false;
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
            return false;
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
    return true;
}

void server_context_impl::append_slot_prompt(server_slot & slot, int32_t n_fill, int32_t n_generated, bool & add_ok, uint64_t trace_id) {
    const int32_t n_batch = llama_n_batch(ctx_tgt);
    const int32_t n_ubatch = llama_n_ubatch(ctx_tgt);
    const auto & input_tokens = slot.task->tokens;
    const auto key = bound_prompt_key(slot);
    const auto * known_prompt = prepared_prompts.find(key);
    const int32_t prompt_end = known_prompt ? known_prompt->end : slot.task->n_tokens();
    const bool output_all = known_prompt ? known_prompt->output_all : slot.need_embd();

    // used to determine the number of tokens added to the batch for the current slot
    const auto n_tokens_prev = batch.size();

    const bool starting = slot.state == SLOT_STATE_STARTED;
    if (starting && !begin_slot_prompt(slot, known_prompt, n_batch, n_ubatch, trace_id)) {
        return;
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
        batch.alora_scale = slot.lora[enabled_loras[0]].scale;
        slot.lora[enabled_loras[0]].scale = 0.0f;
        batch.alora_disabled_id = enabled_loras[0];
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
        if (batch.alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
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

    if (!batch.slot_batched) {
        batch.slot_batched = &slot;
    }
}

bool server_context_impl::use_mixed_batch() const {
    return !llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt);
}

bool server_context_impl::add_prompt_mixed(server_slot & slot) {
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

void server_context_impl::fail_batch(int32_t off, int32_t n_tokens, int ret, bool only_lost) {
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

void server_context_impl::retire_cancelled_requests(int32_t next_row) {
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

bool server_context_impl::cancelled_during_step(const server_slot & slot) const {
    return slot.task && (step_cancellations.count(slot.task->id) ||
            (slot.state == SLOT_STATE_WAIT_OTHER && step_cancellations.count(slot.task->id_parent)));
}

void server_context_impl::yield_target_step(int32_t off, std::function<void()> work) {
    awaiting_target_from = off;
    try {
        queue_tasks.yield_to_queue(std::move(work));
    } catch (...) {
        awaiting_target_from = -1;
        throw;
    }
    awaiting_target_from = -1;
}

int server_context_impl::execute_target_step(const server_decode_plan & plan, uint64_t trace_id, bool & refused_before_issue) {
    render_target_step(plan);
    const int32_t off = plan.begin;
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
            std::map<int32_t, std::vector<const server_batch_row *>> by_slot;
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

void server_context_impl::finish_child_prompts(int32_t off, int32_t n_tokens) {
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

void server_context_impl::set_greedy_skip_lists() {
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

std::vector<server_context_impl::cpu_sample_result> server_context_impl::sample_cpu_batch(const target_step_rows & rows, int32_t off, int32_t n_batch_tokens, uint64_t trace_id) {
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

bool server_context_impl::spec_uses_ckpt_tgt(size_t n_draft) const {
    return ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
        (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));
}

server_context_impl::spec_verify_batch server_context_impl::prepare_verify_batch(int32_t off, int32_t n_batch_tokens) {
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

void server_context_impl::ledger_verify_rows(int32_t off, int32_t n_batch_tokens) {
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

void server_context_impl::verify_cpu_batch(spec_verify_batch & verify, const target_step_rows & rows, int32_t off, uint64_t trace_id) {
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

void server_context_impl::consume_target_step(target_step_rows & rows, int32_t n_batch_tokens, int32_t off, uint64_t trace_id) {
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

