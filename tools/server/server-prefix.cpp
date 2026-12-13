// Slot selection, deferred wakeups, active prefix sharing, runtime prefix pins, and idle offload.
#include "server-context-impl.h"

server_slot * server_context_impl::get_slot_by_id(int id_slot) {
    // note: allow id_slot to be out of bounds (wrap around)
    id_slot = id_slot % slots.size();

    for (server_slot & slot : slots) {
        if (slot.id == id_slot) {
            return &slot;
        }
    }

    return nullptr;
}

server_slot * server_context_impl::get_slot_by_cmpl_id(const std::string & cmpl_id) {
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

void server_context_impl::drop_lost_slots() {
    for (server_slot & slot : slots) {
        if (slot.is_processing() || is_slot_saving(slot.id) || slot.copy_pending() || !llama_memory_seq_lost(llama_get_memory(ctx_tgt), slot.id)) {
            continue;
        }
        SLT_ERR(slot, "the memory dropped this slot's state (%d tokens): the slot starts empty\n", slot.prompt.n_tokens());
        slot.prompt_clear();
    }
}

bool server_context_impl::is_slot_saving(int32_t id_slot) const {
    return id_slot == idle_offload_slot || (prompt_cache && prompt_cache->is_saving_slot(id_slot));
}

bool server_context_impl::is_slot_ready(int id_slot) {
    const server_slot * s = get_slot_by_id(id_slot);
    return s && !s->is_processing() && !is_slot_saving(id_slot) && !s->copy_pending();
}

bool server_context_impl::is_slot_already_saved(const server_slot & slot) const {
    if (!prompt_cache || slot.prompt.tokens.empty()) {
        return true;
    }
    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
    return prompt_cache->is_cached(slot.prompt, pos_min, ctx_dft) ||
           prompt_cache->has_save_refusal(slot.id, slot.prompt.tokens.size());
}

void server_context_impl::clear_ready_wake_slot() {
    ready_wake_slot = -1;
    ready_wake_task_id = -1;
    ready_wake_tried.clear();
}

bool server_context_impl::advance_ready_wake() {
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

void server_context_impl::wake_deferred_for_slot(int id_slot) {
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

bool server_context_impl::wait_for_save(server_task & task, int32_t slot_id, server_prompt_cache_result result) const {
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

void server_context_impl::wake_deferred_from_prompt_cache() {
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

void server_context_impl::on_slot_launched(int id_slot) {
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

server_slot * server_context_impl::get_available_slot(server_task & task, bool & saved_prompt) {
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

void server_context_impl::copy_active_prefix(server_slot & source, server_slot & recipient, size_t n_reuse) {
    source.checkpoints_wait();
    source.copy_prompt_to(recipient);
    recipient.lora = source.lora;
    recipient.copied_prefix_for_pin = prefix_pins_enabled() && n_reuse >= 256;
    SLT_INF(recipient, "copied the prompt of active slot %d, %d tokens, to reuse %zu of them\n",
            source.id, source.prompt.n_tokens(), n_reuse);
}

server_context_impl::prompt_resume server_context_impl::plan_prompt_resume(const server_slot & slot, int32_t n_past, llama_pos pos_min, llama_pos pos_next) const {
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

int32_t server_context_impl::prompt_eval_start(int32_t n_past, int32_t n_input) {
    return n_past - (n_past > 0 && n_past == n_input);
}

void server_context_impl::share_active_prefix(server_slot & recipient, bool saved_prompt) {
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

void server_context_impl::resume_prefix_waiters() {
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

bool server_context_impl::prefix_pins_enabled() const {
    return params_base.prefix_cache_pins > 0 && params_base.kv_unified && prompt_cache;
}

server_prompt_cache_result server_context_impl::save_prefix_pin(server_slot & slot) {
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

void server_context_impl::reply_prefix_pin(int task_id, json data) {
    auto res = std::make_unique<server_task_result_prefix_pin>();
    res->id = task_id;
    res->data = std::move(data);
    queue_results.send(std::move(res));
}

void server_context_impl::finish_runtime_pin(server_slot & slot, server_prompt_cache_result result) {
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

bool server_context_impl::idle_offload_enabled() const {
    return params_base.slot_idle_offload > 0 && params_base.kv_unified && prompt_cache;
}

bool server_context_impl::slot_has_prefix_waiter(const server_slot & slot) const {
    return std::any_of(slots.begin(), slots.end(), [&](const server_slot & other) {
        return other.state == SLOT_STATE_WAIT_OTHER && other.prefix_source.slot == slot.id;
    });
}

bool server_context_impl::slot_has_active_sharer(const server_slot & slot) const {
    return slot_has_prefix_waiter(slot) || (slot.prefix_share_group && std::any_of(slots.begin(), slots.end(), [&](const server_slot & other) {
        return other.is_processing() && other.prefix_share_group == slot.prefix_share_group;
    }));
}

bool server_context_impl::finish_slot_offload(server_slot & slot, const server_prompt_cache_save & info) {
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

bool server_context_impl::offload_slot(server_slot & slot, server_prompt_cache_reason reason, const server_prompt_cache_state * protect) {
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

void server_context_impl::update_idle_offload() {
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

bool server_context_impl::try_clear_idle_slots(const server_prompt_cache_state * protect) {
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

