// Logit lens worker, training-pull detector, and server decode metrics.
#include "server-context-impl.h"

json server_context_impl::lens_top(const float * logits, int n_vocab, int top, bool prob) const {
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

std::string server_context_impl::llama_token_to_piece_str(llama_token id) const {
    std::string piece(64, '\0');
    int n = llama_token_to_piece(vocab, id, piece.data(), (int) piece.size(), 0, true);
    if (n < 0) {
        piece.resize(-n);
        n = llama_token_to_piece(vocab, id, piece.data(), (int) piece.size(), 0, true);
    }
    piece.resize(std::max(n, 0));
    return piece;
}

void server_context_impl::lens_worker() {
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

json server_context_impl::lens_piece(const std::string & raw) {
    if (is_valid_utf8(raw)) {
        return {{"piece", raw}};
    }
    return {{"piece", ""}, {"bytes", completion_token_output::str_to_bytes(raw)}};
}

float server_context_impl::pull_softmax_p(const float * logits, int n, int tok) {
    const float m = *std::max_element(logits, logits + n);
    double s = 0.0;
    for (int v = 0; v < n; ++v) {
        s += std::exp((double) (logits[v] - m));
    }
    return (float) (std::exp((double) (logits[tok] - m)) / s);
}

bool server_context_impl::pull_is_content(const std::string & piece) {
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

void server_context_impl::pull_eval(target_step_rows & rows, const server_slot & slot, int idx) {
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

void server_context_impl::lens_write(const target_step_rows & rows, const server_slot & slot, llama_token tok, int idx, int pos) {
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

void server_context_impl::populate_token_probs(const target_step_rows & rows, const server_slot & slot, completion_token_output & result,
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

void server_context_impl::metrics_pre_decode() {
    t_decode_start = ggml_time_us();
}

void server_context_impl::metrics_queue_prompt(uint64_t n_tokens) {
    if (n_tokens == 0) {
        return;
    }
    if (n_prompt_queued == 0) {
        t_prompt_start = t_decode_start;
    }
    n_prompt_queued += n_tokens;
}

void server_context_impl::metrics_flush_prompt() {
    if (n_prompt_queued == 0) {
        return;
    }
    metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
    n_prompt_queued = 0;
}

void server_context_impl::metrics_post_decode(int32_t off, int32_t n_tokens) {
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

void server_context_impl::metrics_finish_decode(int32_t off, int32_t n_tokens, bool has_output) {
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

void server_context_impl::metrics_flush_idle() {
    if (n_prompt_queued == 0) {
        return;
    }

    llama_synchronize(ctx_tgt);
    metrics_flush_prompt();
}

void server_context_impl::metrics_on_prediction(const server_slot & slot) {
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

