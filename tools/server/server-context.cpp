// Task admission, token processing, response dispatch, and server_context public facade.
#include "server-context-impl.h"

std::vector<common_adapter_lora_info> server_context_impl::construct_lora_list(const std::map<int, float> & config) const {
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

std::vector<common_adapter_lora_info> server_context_impl::get_task_lora(const server_task & task) const {
    return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
}

bool server_context_impl::launch_slot_with_task(server_slot & slot, server_task && task) {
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

bool server_context_impl::process_token(completion_token_output & result, server_slot & slot) {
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

void server_context_impl::reject_pool_pressure(server_slot & slot) {
    ++metrics.requests_rejected_pool_pressure_total;
    prepared_prompts.cancel(slot.task->id);
    send_error(slot, "The shared KV pool is full. Retry the request.", ERROR_TYPE_POOL_PRESSURE);
    slot.release();
    slot.prompt_clear();
}

void server_context_impl::send_error(const server_task & task, const std::string & error, const enum error_type type) {
    send_error(task.id, error, type);
}

void server_context_impl::send_error(const server_slot & slot, const std::string & error, const enum error_type type) {
    send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
}

void server_context_impl::send_error(const int id_task, const std::string & error, const enum error_type type, const int32_t n_prompt_tokens, const int32_t n_ctx) {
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

void server_context_impl::send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin) {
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

void server_context_impl::send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
    auto res = std::make_unique<server_task_result_tts>();

    res->id          = slot.task->id;
    res->index       = slot.task->index;
    res->sample_rate = sample_rate;
    res->audio.assign(data, data_len);
    res->final       = final;

    queue_results.send(std::move(res));
}

void server_context_impl::send_final_response(server_slot & slot) {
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

void server_context_impl::send_embedding(const target_step_rows & rows, const server_slot & slot, const common_batch & batch) {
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

void server_context_impl::send_decision(const target_step_rows & rows, const server_slot & slot, const common_batch & batch, int32_t i_batch) {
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

void server_context_impl::send_rerank(const target_step_rows & rows, const server_slot & slot, const common_batch & batch) {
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

bool server_context_impl::tokenize_cli_input(server_task & task) {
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

std::vector<server_slot *> server_context_impl::get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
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

bool server_context_impl::launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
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

void server_context_impl::preempt_prefix_prefill(const server_task & task) {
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

server_prompt_frontier server_context_impl::queued_prompt_key(const server_task & task) {
    return {task.id, -1, 0, 0};
}

server_prompt_frontier server_context_impl::bound_prompt_key(const server_slot & slot) {
    // The queue ID is monotonic and is also this slot's incarnation for this tenant.
    return {slot.task->id, slot.id, (uint64_t) slot.task->id + 1,
        (size_t) slot.prompt.n_tokens(), slot.prompt_revision};
}

bool server_context_impl::has_known_text_prompt(const server_task & task) {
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

void server_context_impl::prepare_arriving_prompt(const server_task & task) {
    if (has_known_text_prompt(task)) {
        llama_tokens buf;
        const auto & tokens = task.tokens.get_text_tokens(buf);
        prepared_prompts.add(queued_prompt_key(task), tokens.data(), tokens.size(), llama_vocab_n_tokens(vocab), task.need_embd());
    }
}

void server_context_impl::prepare_bound_prompt(const server_slot & slot) {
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

void server_context_impl::prepare_independent_prompts() {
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

bool server_context_impl::process_single_task(server_task && task, bool is_yielding) {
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

int server_context_impl::n_ctx_slot() const {
    int res = llama_n_ctx_seq(ctx_tgt);

    if (params_base.kv_unified_per_slot > 0) {
        res = std::min(res, params_base.kv_unified_per_slot);
    }

    return std::min(res, llama_model_n_ctx_train(model_tgt));
}

server_response_reader server_context_impl::get_response_reader() {
    return server_response_reader(queue_tasks, queue_results);
}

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

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

void server_context::set_video_decoder(const mtmd_helper_video_decoder * decoder) {
    impl->init_opt.video_params.decoder = decoder;
}

server_routes::server_routes(const common_params & params, server_context & context)
        : params(params),
          ctx_server(*context.impl),
          queue_tasks(context.impl->queue_tasks),
          queue_results(context.impl->queue_results) {
    init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this, &context](bool is_sleeping) {
        update_cached_responses(is_sleeping, context.impl->metrics);
    });
}
