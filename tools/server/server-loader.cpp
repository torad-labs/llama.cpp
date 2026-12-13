// Model loading, context initialization, sleep/wake lifecycle, and prompt-cache persistence.
#include "server-context-impl.h"

common_speculative_output_limits server_output_limits(const common_params & params) {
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


void server_context_impl::destroy() {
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

void server_context_impl::id_mix(uint64_t & id, const void * data, size_t size) {
    const auto * ptr = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size; i++) {
        id = (id ^ ptr[i]) * 0x100000001b3ull;
    }
}

void server_context_impl::id_mix_model(uint64_t & id, const llama_model * model, const std::string & path) {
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

void server_context_impl::id_mix_text(uint64_t & id, const char * text, size_t size) {
    id_mix_value(id, (uint64_t) size);
    id_mix(id, text, size);
}

uint64_t server_context_impl::models_id() {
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

void server_context_impl::store_prompt_cache() {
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

void server_context_impl::handle_sleeping_state(bool new_state) {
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

bool server_context_impl::load_progress_callback(float progress, void * user_data) {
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

bool server_context_impl::load_model(common_params & params) {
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

bool server_context_impl::init() {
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

