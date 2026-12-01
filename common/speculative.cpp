#include "speculative.h"
#include "decode-trace.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include "../src/llama-ext.h"
#include "../src/llama-step-future.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <system_error>
#include <thread>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// LLAMA_MTP_PENDING_H_LEGACY=1: the MTP head pairs a batch's first token with the last h row it kept whatever position
// that row was at, so a new prompt's first row took the previous request's last h (the behaviour before pending_pos)
static bool mtp_pending_h_legacy() {
    static const bool legacy = ggml_env_switch("LLAMA_MTP_PENDING_H_LEGACY");
    return legacy;
}

static std::function<double()> & mtp_clock_for_testing() {
    static std::function<double()> clock;
    return clock;
}

static double mtp_now() {
    const auto & clock = mtp_clock_for_testing();
    return clock ? clock() : (double) ggml_time_us();
}

void common_mtp_set_clock_for_testing(std::function<double()> clock) {
    mtp_clock_for_testing() = std::move(clock);
}

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// what made a draft settle the context rows its last feed left pending
enum spec_settle_trigger { SPEC_SETTLE_NEXT_FEED, SPEC_SETTLE_FLUSH, SPEC_SETTLE_LEGACY_WAIT, SPEC_SETTLE_FALLBACK, SPEC_SETTLE_DRAFT,
                           SPEC_SETTLE_STATE_GET, SPEC_SETTLE_STATE_SET, SPEC_SETTLE_COUNT };

// why a sequence was fed alone and not in the grouped feed
enum spec_feed_fallback { SPEC_FEED_FORCED, SPEC_FEED_NO_DEV_FEATURES, SPEC_FEED_NO_ROW_ORDER, SPEC_FEED_PHYSICAL_LIMIT,
                          SPEC_FEED_LOGICAL_LIMIT, SPEC_FEED_FALLBACK_COUNT };

// ledger slots of the draft feed routing, made once (all -1 when the ledger is off)
struct spec_feed_ledger {
    int group_calls, group_rows, group_spans, pinned_skips, call_device, call_host;
    int fallback[SPEC_FEED_FALLBACK_COUNT];
    int settled[SPEC_SETTLE_COUNT];

    static const spec_feed_ledger & get() {
        static const spec_feed_ledger l = [] {
            spec_feed_ledger r;
            r.group_calls  = ggml_ledger_slot("spec.feed.group_calls");
            r.group_rows   = ggml_ledger_slot("spec.feed.group_rows");
            r.group_spans  = ggml_ledger_slot("spec.feed.group_spans");
            r.pinned_skips = ggml_ledger_slot("spec.feed.pinned_skips");
            r.call_device  = ggml_ledger_slot("spec.feed.fallback_calls.device");
            r.call_host    = ggml_ledger_slot("spec.feed.fallback_calls.host");
            r.fallback[SPEC_FEED_FORCED]          = ggml_ledger_slot("spec.feed.fallback_sequences.forced");
            r.fallback[SPEC_FEED_NO_DEV_FEATURES] = ggml_ledger_slot("spec.feed.fallback_sequences.no_dev_features");
            r.fallback[SPEC_FEED_NO_ROW_ORDER]    = ggml_ledger_slot("spec.feed.fallback_sequences.no_row_order");
            r.fallback[SPEC_FEED_PHYSICAL_LIMIT]  = ggml_ledger_slot("spec.feed.fallback_sequences.physical_limit");
            r.fallback[SPEC_FEED_LOGICAL_LIMIT]   = ggml_ledger_slot("spec.feed.fallback_sequences.logical_limit");
            r.settled[SPEC_SETTLE_NEXT_FEED]   = ggml_ledger_slot("spec.feed.settled_spans.next_feed");
            r.settled[SPEC_SETTLE_FLUSH]       = ggml_ledger_slot("spec.feed.settled_spans.flush");
            r.settled[SPEC_SETTLE_LEGACY_WAIT] = ggml_ledger_slot("spec.feed.settled_spans.legacy_wait");
            r.settled[SPEC_SETTLE_FALLBACK]    = ggml_ledger_slot("spec.feed.settled_spans.fallback");
            r.settled[SPEC_SETTLE_DRAFT]       = ggml_ledger_slot("spec.feed.settled_spans.draft");
            r.settled[SPEC_SETTLE_STATE_GET]   = ggml_ledger_slot("spec.feed.settled_spans.state_get");
            r.settled[SPEC_SETTLE_STATE_SET]   = ggml_ledger_slot("spec.feed.settled_spans.state_set");
            return r;
        }();
        return l;
    }
};

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // the sequence stopped generating; default: nothing to do
    virtual void end(llama_seq_id /*seq_id*/) {}

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}

    // finish what process() left running, before the state it writes is read or changed
    virtual void settle(spec_settle_trigger /*why*/) {}

    // flush deferred post-acceptance catch-up work; default: nothing deferred
    virtual bool flush() { return true; }

    // true when draft() step 0 already wrote exact KV at pos0 for seq_id and caller should keep it
    virtual bool keep_draft_step0(llama_seq_id /*seq_id*/, llama_pos /*pos0*/) const { return false; }

    // true when this impl drives an active Inkling DSpark adaptive depth controller
    virtual bool is_dspark_adaptive() const { return false; }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, chain_p_min=%.2f\n", this->params.n_max, this->params.n_min, this->params.p_min, this->params.chain_p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            if (t.seq_id < 0) {
                continue;
            }
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, false);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, false);
            }
        }

        if (batch.size() == 0) {
            return true;
        }
        batch.set_output(batch.size() - 1, true);

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);
        std::vector<float> chain_p(n_seq, 1.0f); // product of the chain's top-1 probabilities so far

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                // the chain lands only if every token before it lands: stop once the product of the
                // draft's top-1 probabilities along it is under chain_p_min (the token that drops it
                // under is not worth its draft and verify cost)
                if (params.chain_p_min > 0.0f) {
                    // the draft sampler chain ends in a softmax, so the top-1 probability is never 0; a chain that
                    // stopped computing probabilities would otherwise silence drafting at the first position
                    GGML_ASSERT(cur_p->data[0].p > 0.0f && "chain_p_min needs draft probabilities");
                }
                chain_p[seq_id] *= cur_p->data[0].p;
                if (params.chain_p_min > 0.0f && chain_p[seq_id] < params.chain_p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, chain_p_min=%.2f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, params.draft.chain_p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                if (batch_in.tokens[i].seq_id < 0) {
                    std::fill_n(dst, n_embd_tgt, 0.0f);
                } else {
                    const float * src = layer + (size_t) i * n_embd_tgt;
                    std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                }
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);
        std::vector<float> chain_p(n_seq, 1.0f); // product of the chain's top-1 probabilities so far

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                // the chain lands only if every token before it lands: stop once the product of the
                // draft's top-1 probabilities along it is under chain_p_min (the token that drops it
                // under is not worth its draft and verify cost)
                if (params.chain_p_min > 0.0f) {
                    // the draft sampler chain ends in a softmax, so the top-1 probability is never 0; a chain that
                    // stopped computing probabilities would otherwise silence drafting at the first position
                    GGML_ASSERT(cur_p->data[0].p > 0.0f && "chain_p_min needs draft probabilities");
                }
                chain_p[seq_id] *= cur_p->data[0].p;
                if (params.chain_p_min > 0.0f && chain_p[seq_id] < params.chain_p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        // Empty state also clears ordinary attention targets: the slot's old
        // boundary and verification rows belong to the discarded conversation.
        if (data.empty()) {
            pending_pos_last[seq_id] = -1;
            verify_pos_first[seq_id] = -1;
            verify_g_rows[seq_id] = 0;
            verify_g[seq_id].clear();
            return;
        }
        if (!need_boundary_stash()) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;
    bool context_on_device = false; // draft feed writes NextN rows in its device buffer

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
        bool    greedy = false;  // preserve the first maximum for the recurrent head
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        // without a mask token every masked slot is drafted as token id -1: runs, accepts nothing,
        // and reads as a bad drafter instead of a bad conversion that dropped the vocab
        GGML_ASSERT(mask_token_id != LLAMA_TOKEN_NULL &&
                    "draft model has no mask token: check tokenizer.ggml.mask_token_id and tokenizer.ggml.model (a 'none' stub skips the vocab) in the GGUF");

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            if (opt.greedy) {
                sparams.temp = 0.0f;
                sparams.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
            }
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && opt.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = opt.dev_features && ascending && (env == nullptr || atoi(env) != 0);
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, use_dev_features ? "device buffer" : "host copies");
        }

        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    // Called while h_nextn holds the projected features of feed_step: n_chunk rows start at row first.
    virtual void store_context_features(
            llama_seq_id      /*seq_id*/,
            int32_t           /*first*/,
            int32_t           /*n_chunk*/,
            const llama_pos * /*positions*/,
            llama_step_id     /*feed_step*/) {}

    // True when store_context_features stays on ctx_dft's stream and needs no host wait before draft.
    virtual bool can_defer_feed_retire() const { return false; }

    // Immutable pending feed span: owns frozen positions and a device handoff lease until settle().
    struct feed_span {
        llama_seq_id               seq_id    = -1;
        int32_t                    first     = 0;
        int32_t                    n_rows    = 0;
        llama_step_id              feed_step = {};
        std::vector<llama_pos>     positions;
        llama_device_handoff_lease dev_lease;
    };
    std::vector<feed_span> feed_pending;
    std::vector<llama_seq_id> feed_retire_seqs;
    llama_step_future feed_future;
    llama_device_handoff_lease feed_source;

    bool retire_feed() {
        if (!feed_future.valid()) {
            feed_source.release();
            feed_retire_seqs.clear();
            return true;
        }
        llama_host_output_lease host;
        auto err = LLAMA_STEP_ERR_NONE;
        if (feed_future.is_no_host()) {
            err = feed_future.await_compute();
        } else {
            auto ready = feed_future.await_host();
            if (ready) {
                host = std::move(ready).value();
            } else {
                err = ready.error();
            }
        }
        feed_source.release();
        feed_future.discard();
        if (err != LLAMA_STEP_ERR_NONE) {
            LOG_WRN("%s: async draft feed failed (%s); resetting %zu sequences\n",
                    __func__, llama_step_error_name(err), feed_retire_seqs.size());
            for (const llama_seq_id seq_id : feed_retire_seqs) {
                reset_feed(seq_id);
            }
            feed_retire_seqs.clear();
            return false;
        }
        feed_retire_seqs.clear();
        return true;
    }

    void settle_impl(spec_settle_trigger why, bool allow_defer) {
        if (feed_pending.empty()) {
            if (!allow_defer) {
                retire_feed();
            }
            return;
        }

        ggml_ledger_add(spec_feed_ledger::get().settled[why], (int64_t) feed_pending.size());
        if (allow_defer && can_defer_feed_retire() && feed_future.valid() && feed_future.is_no_host()) {
            feed_retire_seqs.clear();
            feed_retire_seqs.reserve(feed_pending.size());
            for (auto & sp : feed_pending) {
                store_context_features(sp.seq_id, sp.first, sp.n_rows, sp.positions.data(), sp.feed_step);
                feed_retire_seqs.push_back(sp.seq_id);
            }
            feed_pending.clear();
            return;
        }

        llama_host_output_lease host;
        auto err = LLAMA_STEP_ERR_NONE;
        if (feed_future.is_no_host()) {
            err = feed_future.await_compute();
        } else {
            auto ready = feed_future.await_host();
            if (ready) {
                host = std::move(ready).value();
            } else {
                err = ready.error();
            }
        }
        feed_source.release();
        if (err != LLAMA_STEP_ERR_NONE) {
            LOG_WRN("%s: async draft feed failed (%s); resetting %zu sequences\n",
                    __func__, llama_step_error_name(err), feed_pending.size());
            for (const auto & sp : feed_pending) {
                reset_feed(sp.seq_id);
            }
            feed_pending.clear();
            feed_retire_seqs.clear();
            feed_future.discard();
            return;
        }

        for (auto & sp : feed_pending) {
            store_context_features(sp.seq_id, sp.first, sp.n_rows, sp.positions.data(), sp.feed_step);
        }
        feed_pending.clear();
        feed_retire_seqs.clear();
        feed_future.discard();
    }

public:
    void settle(spec_settle_trigger why) override {
        settle_impl(why, why == SPEC_SETTLE_FLUSH || why == SPEC_SETTLE_DRAFT);
    }

    bool flush() override {
        settle(SPEC_SETTLE_FLUSH);
        return true;
    }

protected:

    // Whether a decode may feed several sequences at once: the context rows a draft keeps must then be read by their row
    // in the batch, which the host copy of a micro-batch split by sequences does not keep.
    virtual bool feed_together() const { return true; }

    void reset_feed(llama_seq_id seq_id) {
        // The next feed must not append across a gap or use an invalid draft anchor.
        llama_memory_seq_rm(llama_get_memory(params.ctx_dft), seq_id, -1, -1);
        set_state(seq_id, {});
    }

public:
    ~common_speculative_impl_draft_dflash() override {
        if (feed_future.valid()) {
            if (feed_future.is_no_host()) {
                (void) feed_future.await_compute();
            } else {
                (void) feed_future.await_host();
            }
            feed_future.discard();
        }
        feed_source.release();
        feed_pending.clear();
        feed_retire_seqs.clear();
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        settle(SPEC_SETTLE_NEXT_FEED);

        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        // A decode step's rows from the device buffer: every sequence whose rows fit the draft feed limit is fed in one
        // decode with the others, then each one's context rows are read from it. A decode a sequence made 23 decodes and
        // 23 waits a step at 23 sessions. LLAMA_SPEC_FEED_PER_SEQ_LEGACY=1: one decode a sequence
        static const bool feed_per_seq = ggml_env_switch("LLAMA_SPEC_FEED_PER_SEQ_LEGACY");
        // The last decode's context rows are read when the draft is next used (settle), so the host does not wait for the
        // feed and samples the verified rows while the draft's device runs it. LLAMA_SPEC_FEED_WAIT_LEGACY=1: read them here
        static const bool feed_wait = ggml_env_switch("LLAMA_SPEC_FEED_WAIT_LEGACY");
        const spec_feed_ledger & ledger = spec_feed_ledger::get();
        std::vector<bool> handled(n_seq, false);
        spec_feed_fallback why_alone = feed_per_seq ? SPEC_FEED_FORCED : !use_dev_features ? SPEC_FEED_NO_DEV_FEATURES :
                                       !feed_together() ? SPEC_FEED_NO_ROW_ORDER : SPEC_FEED_PHYSICAL_LIMIT;
        if (use_dev_features && !feed_per_seq && feed_together()) {
            const bool chunked = llama_supports_chunked_draft_feed(ctx_dft);
            const int32_t n_feed_max = chunked ? std::max(n_ubatch, (int32_t) llama_n_batch(ctx_dft)) : n_ubatch;
            why_alone = chunked ? SPEC_FEED_LOGICAL_LIMIT : SPEC_FEED_PHYSICAL_LIMIT;
            std::vector<feed_span> spans;
            const auto flush = [&](bool last) {
                if (spans.empty()) {
                    return;
                }
                auto tgt_lease = llama_context_acquire_device_handoff(ctx_tgt, -1, 0, (int32_t) batch_inject.size());
                if (!tgt_lease) {
                    for (const auto & span : spans) {
                        handled[span.seq_id] = true;
                        reset_feed(span.seq_id);
                    }
                    LOG_WRN("%s: target features are not owned: %s; skipping %zu sequences\n",
                            __func__, llama_step_error_name(tgt_lease.error()), spans.size());
                    spans.clear();
                    return;
                }
                auto submitted = llama_context_decode_async_step(ctx_dft, *batch_inject.get());
                if (!submitted) {
                    if (submitted.refused() && submitted.backend_code() == 1) {
                        // Leave these sequences for the per-sequence feed below.
                        spans.clear();
                        return;
                    }
                    for (const auto & span : spans) {
                        handled[span.seq_id] = true;
                        reset_feed(span.seq_id);
                    }
                    LOG_WRN("%s: draft feed submission failed: %s (n_tokens=%d, sequences=%zu); skipping\n",
                            __func__, llama_step_error_name(submitted.error()), (int) batch_inject.size(), spans.size());
                    spans.clear();
                    return;
                }
                feed_future = std::move(submitted).value();
                feed_source = std::move(tgt_lease).value();
                ggml_ledger_add(ledger.group_calls, 1);
                ggml_ledger_add(ledger.group_rows, (int64_t) batch_inject.size());
                ggml_ledger_add(ledger.group_spans, (int64_t) spans.size());
                const llama_step_id dft_step = feed_future.id();
                for (auto & sp : spans) {
                    handled[sp.seq_id] = true;
                    sp.feed_step = dft_step;
                    auto dft_lease = llama_context_acquire_device_handoff(ctx_dft, sp.seq_id, sp.first, sp.n_rows);
                    if (dft_lease.ok()) {
                        sp.dev_lease = std::move(dft_lease.value());
                    }
                }
                feed_pending = std::move(spans);
                spans.clear();
                if (!last || feed_wait) {
                    settle_impl(last ? SPEC_SETTLE_LEGACY_WAIT : SPEC_SETTLE_FLUSH, /*allow_defer=*/ false);
                }
            };
            batch_inject.clear();
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }
                const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
                const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
                if (n_rows > n_feed_max || (has_embeddings && n_rows > 1 && pos_pinned)) {
                    continue; // a prompt longer than the draft batch, or a pinned image: the loop below
                }
                if ((int32_t) batch_inject.size() + n_rows > n_feed_max) {
                    flush(false);
                    batch_inject.clear();
                }
                feed_span sp;
                sp.seq_id = seq_id;
                sp.first  = (int32_t) batch_inject.size();
                sp.n_rows = n_rows;
                sp.positions.reserve((size_t) n_rows);
                for (int32_t i = 0; i < n_rows; ++i) {
                    const int32_t   row        = i_batch_beg[seq_id] + i;
                    const llama_pos p          = batch_in.tokens[row].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                    sp.positions.push_back(p);
                }
                spans.push_back(std::move(sp));
            }
            flush(true);
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0 || handled[seq_id]) {
                continue;
            }
            settle(SPEC_SETTLE_FALLBACK); // the loop below takes batch_inject
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                ggml_ledger_add(ledger.pinned_skips, n_rows);
                continue;
            }
            ggml_ledger_add(ledger.fallback[why_alone], n_rows);

            for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                if (use_dev_features) {
                    // the features are the target batch rows in the target's device buffer
                    std::vector<llama_pos> chunk_pos;
                    chunk_pos.reserve((size_t) n_chunk);
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p          = batch_in.tokens[row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                        chunk_pos.push_back(p);
                    }
                    auto tgt_lease = llama_context_acquire_device_handoff(ctx_tgt, seq_id, i_batch_beg[seq_id] + offset, n_chunk);
                    if (!tgt_lease) {
                        LOG_WRN("%s: target features are not owned: %s, skipping seq_id=%d\n",
                                __func__, llama_step_error_name(tgt_lease.error()), seq_id);
                        reset_feed(seq_id);
                        break;
                    }
                    auto submitted = llama_context_decode_async_step(ctx_dft, *batch_inject.get());
                    if (!submitted) {
                        LOG_WRN("%s: draft feed submission failed: %s (n_tokens=%d, offset=%d), skipping seq_id=%d\n",
                                __func__, llama_step_error_name(submitted.error()), (int) n_chunk, (int) offset, seq_id);
                        reset_feed(seq_id);
                        break;
                    }
                    feed_future = std::move(submitted).value();
                    feed_source = std::move(tgt_lease).value();
                    ggml_ledger_add(ledger.call_device, n_chunk);
                    feed_span sp;
                    sp.seq_id = seq_id;
                    sp.n_rows = n_chunk;
                    sp.feed_step = feed_future.id();
                    sp.positions = std::move(chunk_pos);
                    auto dft_lease = feed_future.take_device_handoff(seq_id, 0, n_chunk);
                    if (dft_lease) {
                        sp.dev_lease = std::move(dft_lease).value();
                    }
                    feed_pending.push_back(std::move(sp));
                    settle(SPEC_SETTLE_FALLBACK);
                    continue;
                }

                // Gather target features to encode and feed at the target positions.
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                std::vector<llama_pos> chunk_pos;
                chunk_pos.reserve((size_t) n_chunk);
                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                    chunk_pos.push_back(p);
                }
                if (context_on_device) {
                    // Host input does not make the device output a host result. Retire it through its future.
                    auto submitted = llama_context_decode_async_step(ctx_dft, *batch_inject.get());
                    if (!submitted) {
                        LOG_WRN("%s: draft feed submission failed: %s (n_tokens=%d, offset=%d), skipping seq_id=%d\n",
                                __func__, llama_step_error_name(submitted.error()), (int) n_chunk, (int) offset, seq_id);
                        reset_feed(seq_id);
                        break;
                    }
                    feed_future = std::move(submitted).value();
                    auto lease = feed_future.take_device_handoff(seq_id, 0, n_chunk);
                    GGML_ASSERT(lease.ok());
                    feed_pending.push_back({seq_id, 0, n_chunk, feed_future.id(), std::move(chunk_pos), std::move(lease).value()});
                    settle(SPEC_SETTLE_FALLBACK);
                } else {
                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_WRN("%s: draft feed failed rc=%d (n_tokens=%d, offset=%d), skipping seq_id=%d\n",
                                __func__, rc, (int) n_chunk, (int) offset, seq_id);
                        reset_feed(seq_id);
                        break;
                    }
                    store_context_features(seq_id, 0, n_chunk, chunk_pos.data(), llama_context_last_step_id(ctx_dft));
                }
                ggml_ledger_add(ledger.call_host, n_chunk);
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                common_sampler_sample(smpl, ctx_dft, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                if (cur_p->data[0].p < params.p_min) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// Draws a row of the Inkling DSpark draft from its candidates (its k largest logits) as the draft graph draws a step's
// token (build_inkling2_draw, src/models/dflash.cpp): in token id order at inverse temperature inv_temp, the first whose
// cumulative probability is above u. q gets the distribution the token was drawn from, for rejection sampling.
static llama_token dspark_draw(const llama_sampling_row & row, float inv_temp, float u, std::vector<llama_token_data> & q) {
    q.clear();
    if (row.token != LLAMA_TOKEN_NULL && row.sampled_probs) {
        GGML_ASSERT(row.candidates && row.n_candidates == row.n_sampled_probs);
        for (uint32_t k = 0; k < row.n_candidates; ++k) {
            q.push_back({row.candidates[k], row.sampled_logits[k], row.sampled_probs[k]});
        }
        return row.token;
    }
    GGML_ASSERT(row.candidates && row.sampled_logits && row.n_candidates > 0 && "a sampled DSpark draft reads candidate rows");
    for (uint32_t k = 0; k < row.n_candidates; ++k) {
        q.push_back({ row.candidates[k], row.sampled_logits[k], 0.0f });
    }
    std::sort(q.begin(), q.end(), [](const llama_token_data & a, const llama_token_data & b) { return a.id < b.id; });

    float max_l = -INFINITY;
    for (const auto & c : q) {
        max_l = std::max(max_l, c.logit*inv_temp);
    }
    float sum = 0.0f;
    for (auto & c : q) {
        c.p = expf(c.logit*inv_temp - max_l);
        sum += c.p;
    }
    float total = 0.0f;
    for (auto & c : q) {
        c.p /= sum;
        total += c.p;
    }

    // u is scaled to the sum the round-off leaves, so the token drawn always has a probability above 0
    float cdf = 0.0f;
    for (const auto & c : q) {
        cdf += c.p;
        if (cdf > u*total) {
            return c.id;
        }
    }
    for (auto it = q.rbegin(); it != q.rend(); ++it) {
        if (it->p > 0.0f) {
            return it->id;
        }
    }
    return q.back().id;
}

void common_dspark_depth::reset(int32_t n_max, int32_t n_min) {
    *this = {};
    if (n_max <= 0) {
        return;
    }
    const int32_t hi = n_max;
    const int32_t lo = std::max<int32_t>(1, std::min<int32_t>(n_min, hi));
    for (int32_t d = hi; d >= lo; d -= 2) {
        rungs.push_back(d);
    }
    if (rungs.back() != lo) {
        rungs.push_back(lo);
    }
    std::reverse(rungs.begin(), rungs.end());

    hits.assign(hi, 0.7f);
    trials.assign(hi, 1.0f);
    round_hits.assign(hi, 0.0f);
    round_trials.assign(hi, 0.0f);
    rung_delivered.assign(rungs.size(), 0.0);
    rung_weight.assign(rungs.size(), 0.0);
    last_rung_round.assign(rungs.size(), 0);
    rung_untimed_rounds.assign(rungs.size(), 0);
    samples.assign(rungs.size(), {});
    n_samples.assign(rungs.size(), 0);
    next_sample.assign(rungs.size(), 0);
    last_sample_round.assign(rungs.size(), 0);
    cur_rung = (int) rungs.size() - 1;
}

void common_dspark_depth::invalidate_round() {
    active_members.clear();
    active_accepted.clear();
    active_rung = -1;
    active_drafted = 0;
    active_start = 0.0;
    active_verified_pure = false;
    active_verify_count = 0;
}

void common_dspark_depth::flush_ema() {
    if (round_accept_seqs > 0) {
        const float inv = 1.0f / (float) round_accept_seqs;
        for (size_t j = 0; j < hits.size(); ++j) {
            if (round_trials[j] > 0.0f) {
                hits[j]   = ema_keep * hits[j]   + round_hits[j]   * inv;
                trials[j] = ema_keep * trials[j] + round_trials[j] * inv;
            } else if (trials[j] * ema_keep >= 0.25f) {
                // age out stale tail confidence so recovery probes adapt quickly
                hits[j]   *= ema_keep;
                trials[j] *= ema_keep;
            }
            round_hits[j] = 0.0f;
            round_trials[j] = 0.0f;
        }
        round_accept_seqs = 0;
    }

    if (round_delivered_seqs > 0 && round_delivered_rung >= 0 && round_delivered_rung < (int) rung_delivered.size()) {
        const int r = round_delivered_rung;
        const double mean_del = round_delivered_sum / (double) round_delivered_seqs;
        // decay per-rung yield only on observations of that rung so sparse probes accumulate cleanly
        const double w = std::min<double>(4.0, std::sqrt((double) round_delivered_seqs));
        if (rung_weight[r] > 0.0 && round_serial > last_rung_round[r] + rung_yield_ttl) {
            rung_delivered[r] = 0.0;
            rung_weight[r] = 0.0;
            rung_untimed_rounds[r] = 0;
        }
        rung_delivered[r] = ema_keep * rung_delivered[r] + w * mean_del;
        rung_weight[r]    = ema_keep * rung_weight[r]    + w;
        last_rung_round[r] = round_serial;
        rung_untimed_rounds[r] = median_time(r) > 0.0 ? 0 : rung_untimed_rounds[r] + 1;
        round_delivered_sum = 0.0;
        round_delivered_seqs = 0;
        round_delivered_rung = -1;
    }
}

double common_dspark_depth::expected_tokens(int32_t d) const {
    const int32_t lim = std::min<int32_t>(d, (int32_t) hits.size());
    double e = 1.0;
    double prod = 1.0;
    for (int32_t j = 0; j < lim; ++j) {
        const double p = trials[j] > 0.0f ? (double) hits[j] / (double) trials[j] : 0.7;
        prod *= std::max(0.0, std::min(1.0, p));
        e += prod;
    }
    return e;
}

double common_dspark_depth::rung_expected_tokens(int rung) const {
    if (rung < 0 || rung >= (int) rungs.size()) {
        return 1.0;
    }
    const double prior = expected_tokens(rungs[rung]);
    if (rung < (int) rung_weight.size() && rung_weight[rung] >= 2.5 &&
            round_serial <= last_rung_round[rung] + rung_yield_ttl) {
        // trust low-variance survival prior unless >=3 rounds show a >2-sigma trimmed-block divergence
        const double w = rung_weight[rung];
        const double mean = rung_delivered[rung] / w;
        const double se = std::min(1.6, 0.35 * (double) rungs[rung]) / std::sqrt(w);
        const double excess = std::abs(mean - prior) - 2.0 * se;
        if (excess > 0.0) {
            const double z = excess / se;
            const double prior_w = 4.0 / (1.0 + z * z);
            return (rung_delivered[rung] + prior_w * prior) / (w + prior_w);
        }
    }
    return prior;
}

double common_dspark_depth::median_time(int rung) const {
    if (rung < 0 || rung >= (int) n_samples.size() || n_samples[rung] < 2) {
        return 0.0;
    }
    if (round_serial > last_sample_round[rung] + timing_ttl) {
        return 0.0;
    }
    auto sorted = samples[rung];
    const int n = n_samples[rung];
    std::sort(sorted.begin(), sorted.begin() + n);
    if (n % 2 == 1) {
        return sorted[n / 2];
    }
    return 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
}

bool common_dspark_depth::round_complete() const {
    if (active_members.empty() || active_rung < 0 || active_drafted <= 0 || !active_verified_pure || active_verify_count != 1) {
        return false;
    }
    for (int32_t acc : active_accepted) {
        if (acc < 0) {
            return false;
        }
    }
    return true;
}

int32_t common_dspark_depth::begin_round(const std::vector<llama_seq_id> & members, llama_pos max_pos, int32_t slot_n_max,
        double now, int32_t n_generating) {
    flush_ema();
    ++round_serial;

    if (rungs.empty()) {
        invalidate_round();
        return 0;
    }
    if (members.empty() || members.front() < 0 || !std::is_sorted(members.begin(), members.end()) ||
            std::adjacent_find(members.begin(), members.end()) != members.end()) {
        invalidate_round();
        return rungs[cur_rung];
    }

    if (round_complete() && std::isfinite(now) && now > 0.0) {
        const double elapsed = now - active_start;
        if (std::isfinite(elapsed) && elapsed > 0.0 && active_rung < (int) samples.size()) {
            const std::pair<size_t, int> shape = { active_members.size(), active_rung };
            if (std::find(seen_shapes.begin(), seen_shapes.end(), shape) == seen_shapes.end()) {
                // skip first sighting so cold CUDA graph capture does not bias timing
                seen_shapes.push_back(shape);
            } else {
                const int r = active_rung;
                if (n_samples[r] > 0 && round_serial > last_sample_round[r] + timing_ttl) {
                    n_samples[r] = 0;
                    next_sample[r] = 0;
                }
                samples[r][next_sample[r]] = elapsed;
                next_sample[r] = (next_sample[r] + 1) % history;
                n_samples[r] = std::min(history, n_samples[r] + 1);
                last_sample_round[r] = round_serial;
                if (n_samples[r] >= 2) {
                    rung_untimed_rounds[r] = 0;
                }
            }
        }
    }
    invalidate_round();

    const size_t n_active = members.size();
    const int32_t hi = rungs.back();
    const int32_t n_total = std::max<int32_t>((int32_t) n_active, n_generating);
    // server pads every generating slot up to n_draft_rows, so cap total rows = n_total * (d + 1) <= 256
    const int32_t row_cap = moe_banks_max_rows / n_total - 1;
    const int32_t slot_cap = slot_n_max < 0 ? hi : slot_n_max;
    const int32_t cap_d = std::min<int32_t>(hi, std::min<int32_t>(slot_cap, row_cap));
    if (cap_d <= 0) {
        return 0;
    }

    int max_elig = -1;
    for (int r = 0; r < (int) rungs.size(); ++r) {
        if (rungs[r] <= cap_d) {
            max_elig = r;
        }
    }
    if (max_elig < 0) {
        return cap_d;
    }

    const int32_t ctx_bucket = std::max<int32_t>(0, (int32_t) (max_pos / ctx_bucket_tokens));
    const size_t tol = std::max<size_t>(1, timing_n_active / 4);
    const bool n_shifted = timing_n_active == 0 ||
        (n_active > timing_n_active ? n_active - timing_n_active : timing_n_active - n_active) > tol;
    if (n_shifted || ctx_bucket != timing_ctx_bucket) {
        std::fill(n_samples.begin(), n_samples.end(), 0);
        std::fill(next_sample.begin(), next_sample.end(), 0);
        std::fill(last_sample_round.begin(), last_sample_round.end(), 0);
        std::fill(rung_untimed_rounds.begin(), rung_untimed_rounds.end(), 0);
        timing_n_active = n_active;
        timing_ctx_bucket = ctx_bucket;
        rounds_in_regime = 0;
        rounds_since_probe = 0;
        probe_dir = -1;
        if (max_pos >= long_ctx_threshold) {
            cur_rung = 0;
            for (int r = 0; r <= max_elig; ++r) {
                if (rungs[r] <= 3) {
                    cur_rung = r;
                }
            }
        } else {
            cur_rung = max_elig;
        }
    }

    cur_rung = std::min(cur_rung, max_elig);

    const auto leave_rung = [&](int old_r) {
        if (old_r >= 0 && old_r < (int) rung_weight.size() && rung_weight[old_r] > 3.0) {
            // trim departing incumbent mass so future recovery probes adapt without forgetting its mean
            const double scale = 3.0 / rung_weight[old_r];
            rung_delivered[old_r] *= scale;
            rung_weight[old_r] = 3.0;
        }
    };

    bool switched = false;
    const double t_cur = median_time(cur_rung);
    if (t_cur > 0.0) {
        const double tps_cur = rung_expected_tokens(cur_rung) / t_cur;
        int best = cur_rung;
        double best_tps = tps_cur * (1.0 + hysteresis);
        for (int delta : { -1, 1 }) {
            const int nbr = cur_rung + delta;
            if (nbr < 0 || nbr > max_elig) {
                continue;
            }
            const double t_nbr = median_time(nbr);
            if (t_nbr <= 0.0) {
                continue;
            }
            const double tps_nbr = rung_expected_tokens(nbr) / t_nbr;
            if (tps_nbr > best_tps) {
                best_tps = tps_nbr;
                best = nbr;
            }
        }
        if (best != cur_rung) {
            if (best < cur_rung) {
                leave_rung(cur_rung);
            }
            cur_rung = best;
            rounds_since_probe = 0;
            switched = true;
        }
    }

    // fallback rule before timing settles or after timing goes stale under mixed prefill+decode
    if (!switched && rounds_in_regime >= warmup_period) {
        const auto cold_tps = [&](int r) {
            return rung_expected_tokens(r) / (1.0 + cold_cost_per_token * rungs[r]);
        };
        const double cur_score = cold_tps(cur_rung);
        int best = cur_rung;
        double best_score = cur_score * (1.0 + cold_drop_hysteresis);
        if (cur_rung > 0 && (t_cur <= 0.0 || median_time(cur_rung - 1) <= 0.0)) {
            for (int r = 0; r < cur_rung; ++r) {
                const double s = cold_tps(r);
                if (s > best_score) {
                    best_score = s;
                    best = r;
                }
            }
        }
        if (cur_rung < max_elig &&
                (t_cur <= 0.0 || (median_time(cur_rung + 1) <= 0.0 && rung_untimed_rounds[cur_rung + 1] >= 4)) &&
                rung_weight[cur_rung + 1] >= 0.75 &&
                round_serial <= last_rung_round[cur_rung + 1] + rung_yield_ttl) {
            const double s = cold_tps(cur_rung + 1);
            if (s > best_score) {
                best_score = s;
                best = cur_rung + 1;
            }
        }
        if (best != cur_rung) {
            if (best < cur_rung) {
                leave_rung(cur_rung);
            }
            cur_rung = best;
            rounds_since_probe = 0;
        }
    }

    ++rounds_in_regime;
    ++rounds_since_probe;

    bool needs_warmup = false;
    for (int delta : { -1, 1 }) {
        const int nbr = cur_rung + delta;
        if (nbr >= 0 && nbr <= max_elig && median_time(nbr) <= 0.0) {
            needs_warmup = true;
        }
    }
    const int32_t period = needs_warmup ? warmup_period : steady_period;

    int chosen_rung = cur_rung;
    if (max_elig > 0 && rounds_since_probe >= period) {
        auto can_probe = [&](int nbr) {
            if (nbr < 0 || nbr > max_elig) {
                return false;
            }
            if (nbr > cur_rung && median_time(nbr) > 0.0) {
                const int32_t tail = rungs[cur_rung] - 1;
                if (tail >= 0 && tail < (int32_t) trials.size() && trials[tail] >= 4.0f &&
                        (double) hits[tail] / (double) trials[tail] < upward_tail_min_p) {
                    // slow upward probes on dead tail, but never starve trimmed-block recovery
                    return rounds_since_probe >= 2 * steady_period;
                }
            }
            return true;
        };
        int pick = -1;
        const int order[2] = { cur_rung + probe_dir, cur_rung - probe_dir };
        if (needs_warmup) {
            for (int nbr : order) {
                if (can_probe(nbr) && median_time(nbr) <= 0.0) {
                    pick = nbr;
                    break;
                }
            }
        }
        if (pick < 0) {
            for (int nbr : order) {
                if (can_probe(nbr)) {
                    pick = nbr;
                    break;
                }
            }
        }
        if (pick >= 0) {
            chosen_rung = pick;
            probe_dir = -probe_dir;
            rounds_since_probe = 0;
        }
    }

    const int32_t chosen_d = rungs[chosen_rung];
    if (std::isfinite(now) && now > 0.0) {
        active_members = members;
        active_accepted.assign(members.size(), -1);
        active_rung = chosen_rung;
        active_drafted = chosen_d;
        active_start = now;
        active_verified_pure = false;
        active_verify_count = 0;
    }
    return chosen_d;
}

void common_dspark_depth::observe_verify(const std::vector<llama_seq_id> & row_seqs, bool has_embd) {
    if (active_members.empty()) {
        return;
    }
    const size_t per_seq = (size_t) active_drafted + 1;
    if (has_embd || active_verify_count > 0 || row_seqs.size() != active_members.size() * per_seq) {
        invalidate_round();
        return;
    }
    std::vector<size_t> counts(active_members.size(), 0);
    for (llama_seq_id seq_id : row_seqs) {
        const auto it = std::lower_bound(active_members.begin(), active_members.end(), seq_id);
        if (it == active_members.end() || *it != seq_id) {
            invalidate_round();
            return;
        }
        counts[it - active_members.begin()]++;
    }
    for (size_t c : counts) {
        if (c != per_seq) {
            invalidate_round();
            return;
        }
    }
    active_verify_count = 1;
    active_verified_pure = true;
}

void common_dspark_depth::observe_accept(llama_seq_id seq_id, int32_t n_drafted, int32_t n_checked,
        int32_t n_accepted, bool is_replay, bool is_other) {
    if (!is_other && !is_replay && n_drafted > 0 && n_checked > 0 && n_accepted >= 0 && !hits.empty()) {
        const int32_t chk = std::min<int32_t>(std::min<int32_t>(n_checked, n_drafted), (int32_t) hits.size());
        const int32_t k = std::min<int32_t>(n_accepted, chk);
        for (int32_t j = 0; j < k; ++j) {
            round_hits[j]   += 1.0f;
            round_trials[j] += 1.0f;
        }
        if (k < chk) {
            round_trials[k] += 1.0f;
        }
        ++round_accept_seqs;

        if (n_checked >= n_drafted) {
            const auto rit = std::find(rungs.begin(), rungs.end(), n_drafted);
            if (rit != rungs.end()) {
                const int ridx = (int) (rit - rungs.begin());
                if (round_delivered_seqs == 0 || round_delivered_rung == ridx) {
                    round_delivered_rung = ridx;
                    round_delivered_sum += 1.0 + (double) k;
                    ++round_delivered_seqs;
                }
            }
        }
    }

    if (active_members.empty()) {
        return;
    }
    const auto it = std::lower_bound(active_members.begin(), active_members.end(), seq_id);
    if (it == active_members.end() || *it != seq_id) {
        invalidate_round();
        return;
    }
    const size_t idx = it - active_members.begin();
    if (is_other || is_replay || !active_verified_pure || n_drafted != active_drafted ||
            n_accepted < 0 || n_accepted > active_drafted || active_accepted[idx] >= 0) {
        invalidate_round();
        return;
    }
    active_accepted[idx] = n_accepted;
}

void common_dspark_depth::observe_accept_verified(llama_seq_id seq_id, int32_t drafted, int32_t checked,
        int32_t verified_rows, int32_t verify_passes, int32_t n_accepted, bool is_other) {
    const int32_t actual_drafted = verified_rows > 0 ? verified_rows - 1 : 0;
    const bool is_replay = verify_passes != 1;
    // server padding adds rows past drafted; keep real drafted count for yield while clamping checked prefix
    const int32_t eff_checked = std::min(checked, actual_drafted);
    observe_accept(seq_id, drafted, eff_checked, n_accepted, is_replay, is_other);
}

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;
    bool inkling = false;
    bool context_ring_on_device = false;
    bool trim_block = false;
    bool cand_rows = false;
    bool adaptive = false;
    int64_t ring_base = 0;
    size_t context_rows = 0;
    std::vector<llama_pos> context_pos;
    std::vector<uint64_t>  context_ring_gen;
    uint64_t               next_ring_write_gen = 1;
    std::vector<float> context_embd;
    std::vector<float> context_tail;

    common_dspark_depth depth_ctrl;
    std::vector<int32_t> last_drafted;
    std::vector<int32_t> last_checked;
    std::vector<int32_t> verify_passes;
    std::vector<int32_t> verified_rows;
    std::vector<llama_seq_id> verify_row_seqs;

    // Inkling sampled drafting: the k candidates a row is drawn from (0: greedy), a generator a sequence and the seed it was
    // seeded with (-1: reseed), and the state rows that carry each step's uniform and inverse temperature to the graph
    int32_t draw_k = 0;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t> draw_seed;
    std::vector<float> draw_state;

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);
        char rank[32] = {};
        inkling = llama_model_meta_val_str(model_dft, "dflash.dspark.markov_rank", rank, sizeof(rank)) >= 0;

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
        }

        if (inkling) {
            if (n_embd_tgt != n_embd_dec || sample_from_anchor || causal_attn ||
                    target_layer_ids[target_layer_ids_n - 1] != llama_model_n_layer(llama_get_model(this->params.ctx_tgt))) {
                throw std::runtime_error("Inkling2 DSpark target and draft do not match");
            }
            // Keep enough rows for the accepted boundary after discarding a verification suffix.
            context_rows = block_size + 1;
            context_pos.assign(size_t(n_seq)*context_rows, -1);
            context_ring_gen.assign(size_t(n_seq)*context_rows, 0);
            context_embd.resize(context_pos.size()*n_embd_dec);
            context_tail.resize(context_rows*n_embd_dec);
        }

        if (this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s\n", __func__, sample_from_anchor ? "true" : "false");

        // anchor-first DSpark yields a full block_size draft tokens
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ !inkling,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !inkling,
            /* .greedy          = */ inkling,
        });
        if (inkling) {
            llama_set_mtp_graph_reuse(this->params.ctx_tgt, this->params.n_max);
            llama_set_mtp_graph_reuse(this->params.ctx_dft, block_size - 1);
            trim_block = ggml_env_switch("LLAMA_DSPARK_TRIM_BLOCK");
            if (this->params.dspark_adaptive) {
                depth_ctrl.reset(this->params.n_max, this->params.n_min);
                adaptive = depth_ctrl.enabled();
                last_drafted.assign(n_seq, 0);
                last_checked.assign(n_seq, 0);
                verify_passes.assign(n_seq, 0);
                verified_rows.assign(n_seq, 0);
                if (adaptive) {
                    LOG_INF("%s: - Inkling2 DSpark adaptive depth enabled (%zu rungs, %d..%d)\n",
                            __func__, depth_ctrl.rungs.size(), depth_ctrl.rungs.front(), depth_ctrl.rungs.back());
                }
            }
            context_on_device = llama_set_embeddings_nextn_dev(this->params.ctx_dft, true);
            cand_rows = this->params.backend_sampling && !common_output_candidates_legacy();
            // the graph draws each step from the k candidates the host reads, so a sampled draft needs them
            if (this->params.probabilistic && !cand_rows) {
                throw std::runtime_error("Inkling2 DSpark --spec-draft-sampling probabilistic needs draft backend sampling and output candidates");
            }
            if (this->params.probabilistic) {
                draw_k = (int32_t) ggml_env_int("LLAMA_SPEC_DSPARK_DRAW_K");
                draw_rng.resize(n_seq);
                draw_seed.assign(n_seq, -1);
                draw_state.assign(size_t(n_seq)*block_size*n_embd_dec, 0.0f);
                LOG_INF("%s: - Inkling2 DSpark samples its draft from the %d largest logits a row\n", __func__, draw_k);
            }
            if (context_on_device && draw_k == 0 && llama_set_ctx_state_src(this->params.ctx_dft, this->params.ctx_dft)) {
                context_ring_on_device = true;
                ring_base = llama_n_batch(this->params.ctx_dft);
                LOG_INF("%s: - Inkling2 DSpark anchor ring stays on device\n", __func__);
            }
            if (cand_rows) {
                llama_set_output_candidates(this->params.ctx_dft, std::max(1, draw_k));
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    llama_set_seq_candidates(this->params.ctx_dft, seq_id, true);
                }
            }
        } else if (this->params.dspark_adaptive) {
            throw std::runtime_error("--spec-draft-dspark-adaptive requires an Inkling DSpark draft model");
        }
    }

    ~common_speculative_impl_draft_dspark() override {
        if (inkling) {
            llama_set_mtp_graph_reuse(params.ctx_tgt, 0);
            llama_set_mtp_graph_reuse(params.ctx_dft, 0);
        }
        if (cand_rows) {
            llama_set_output_candidates(params.ctx_dft, 0);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_set_seq_candidates(params.ctx_dft, seq_id, false);
            }
        }
    }

    // the device copy of the context rows is placed by batch row; the host copy follows the micro-batches' order
    bool feed_together() const override { return !inkling || context_on_device; }

    bool can_defer_feed_retire() const override { return context_ring_on_device; }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && (size_t) seq_id < draw_seed.size()) {
            // reseed per request rather than per round, or two identical requests differ
            draw_seed[seq_id] = -1;
        }
        if (adaptive) {
            if (seq_id >= 0 && (size_t) seq_id < last_drafted.size()) {
                last_drafted[seq_id] = 0;
                last_checked[seq_id] = 0;
                verify_passes[seq_id] = 0;
                verified_rows[seq_id] = 0;
            }
            depth_ctrl.invalidate_round();
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void end(llama_seq_id seq_id) override {
        if (adaptive) {
            if (seq_id >= 0 && (size_t) seq_id < last_drafted.size()) {
                last_drafted[seq_id] = 0;
                last_checked[seq_id] = 0;
                verify_passes[seq_id] = 0;
                verified_rows[seq_id] = 0;
            }
            depth_ctrl.invalidate_round();
        }
        common_speculative_impl_draft_dflash::end(seq_id);
    }

    bool process(const common_batch & batch_in) override {
        if (adaptive && batch_in.size() > 0) {
            verify_row_seqs.resize((size_t) batch_in.size());
            std::vector<int32_t> row_counts(n_seq, 0);
            for (int32_t k = 0; k < batch_in.size(); ++k) {
                const llama_seq_id sid = batch_in.tokens[k].seq_id;
                verify_row_seqs[k] = sid;
                if (batch_in.has_token() && sid >= 0 && (size_t) sid < last_drafted.size() && last_drafted[sid] > 0) {
                    row_counts[sid]++;
                }
            }
            for (size_t sid = 0; sid < row_counts.size(); ++sid) {
                if (row_counts[sid] > 0) {
                    verify_passes[sid]++;
                    verified_rows[sid] = row_counts[sid];
                }
            }
            depth_ctrl.observe_verify(verify_row_seqs, batch_in.has_embd());
        }
        const bool ok = common_speculative_impl_draft_dflash::process(batch_in);
        if (adaptive && !ok) {
            depth_ctrl.invalidate_round();
        }
        return ok;
    }

    bool is_dspark_adaptive() const override { return adaptive; }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (adaptive && seq_id >= 0 && (size_t) seq_id < last_drafted.size()) {
            const int32_t drafted = last_drafted[seq_id];
            const int32_t checked = last_checked[seq_id];
            const int32_t rows    = verified_rows[seq_id];
            const int32_t passes  = verify_passes[seq_id];
            last_drafted[seq_id] = 0;
            last_checked[seq_id] = 0;
            verify_passes[seq_id] = 0;
            verified_rows[seq_id] = 0;
            depth_ctrl.observe_accept_verified(seq_id, drafted, checked, rows, passes, (int32_t) n_accepted, is_other);
        }
    }

    void store_context_features(
            llama_seq_id      seq_id,
            int32_t           first,
            int32_t           n_chunk,
            const llama_pos * positions,
            llama_step_id     feed_step) override {
        if (!inkling || positions == nullptr || n_chunk <= 0) {
            return;
        }
        const int32_t keep = std::min<int32_t>(n_chunk, context_rows);
        const int32_t start = first + n_chunk - keep;
        const int32_t pos_off = n_chunk - keep;
        const uint64_t write_gen = feed_step.valid() ? feed_step.generation : next_ring_write_gen++;
        if (write_gen >= next_ring_write_gen) {
            next_ring_write_gen = write_gen + 1;
        }
        if (context_ring_on_device) {
            // Coalesce contiguous ring-slot runs using frozen positions and record each write generation.
            const size_t seq_base = size_t(seq_id)*context_rows;
            int32_t i = 0;
            while (i < keep) {
                const llama_pos pos0 = positions[pos_off + i];
                if (pos0 < 0) {
                    ++i;
                    continue;
                }
                const size_t slot0 = size_t(pos0) % context_rows;
                int32_t run = 1;
                while (i + run < keep && slot0 + (size_t) run < context_rows) {
                    const llama_pos pos = positions[pos_off + i + run];
                    if (pos < 0 || size_t(pos) % context_rows != slot0 + (size_t) run) {
                        break;
                    }
                    ++run;
                }
                const bool ok = llama_copy_embeddings_nextn_rows(
                        params.ctx_dft, start + i, ring_base + (int64_t) (seq_base + slot0), run);
                for (int32_t j = 0; j < run; ++j) {
                    const llama_pos pos = positions[pos_off + i + j];
                    context_pos[seq_base + slot0 + j]      = ok ? pos : -1;
                    context_ring_gen[seq_base + slot0 + j] = ok ? write_gen : 0;
                }
                i += run;
            }
            return;
        }
        const float * tail = nullptr;
        if (context_on_device) {
            if (llama_get_embeddings_nextn_rows(params.ctx_dft, start, keep, context_tail.data())) {
                tail = context_tail.data();
            }
        } else if (const float * rows = llama_get_embeddings_nextn(params.ctx_dft)) {
            tail = rows + size_t(start)*n_embd_dec;
        }
        for (int32_t i = 0; i < keep; ++i) {
            const llama_pos pos = positions[pos_off + i];
            if (pos < 0) {
                continue;
            }
            const size_t row = size_t(seq_id)*context_rows + size_t(pos)%context_rows;
            context_pos[row]      = tail ? pos : -1;
            context_ring_gen[row] = tail ? write_gen : 0;
            if (tail) {
                std::memcpy(context_embd.data() + row*n_embd_dec, tail + size_t(i)*n_embd_dec, n_embd_dec*sizeof(float));
            }
        }
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!inkling || seq_id < 0 || (uint32_t) seq_id >= n_seq) {
            return false;
        }
        const size_t row = size_t(seq_id)*context_rows;
        const size_t pos_bytes = context_rows*sizeof(llama_pos);
        const size_t embd_bytes = context_rows*n_embd_dec*sizeof(float);
        data.resize(pos_bytes + embd_bytes);
        std::memcpy(data.data(), context_pos.data() + row, pos_bytes);
        if (context_ring_on_device) {
            if (!llama_get_embeddings_nextn_rows(params.ctx_dft, ring_base + (int64_t) row, (int64_t) context_rows,
                    reinterpret_cast<float *>(data.data() + pos_bytes))) {
                data.clear();
                return false;
            }
        } else {
            std::memcpy(data.data() + pos_bytes, context_embd.data() + row*n_embd_dec, embd_bytes);
        }
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!inkling || seq_id < 0 || (uint32_t) seq_id >= n_seq) {
            return;
        }
        const size_t row = size_t(seq_id)*context_rows;
        const size_t pos_bytes = context_rows*sizeof(llama_pos);
        const size_t embd_bytes = context_rows*n_embd_dec*sizeof(float);
        if (data.size() == pos_bytes + embd_bytes) {
            std::memcpy(context_pos.data() + row, data.data(), pos_bytes);
            bool restored = true;
            if (context_ring_on_device) {
                if (!llama_set_embeddings_nextn_rows(params.ctx_dft, ring_base + (int64_t) row, (int64_t) context_rows,
                        reinterpret_cast<const float *>(data.data() + pos_bytes))) {
                    std::fill_n(context_pos.data() + row, context_rows, -1);
                    restored = false;
                }
            } else {
                std::memcpy(context_embd.data() + row*n_embd_dec, data.data() + pos_bytes, embd_bytes);
            }
            const uint64_t write_gen = next_ring_write_gen++;
            for (size_t j = 0; j < context_rows; ++j) {
                context_ring_gen[row + j] = (restored && context_pos[row + j] >= 0) ? write_gen : 0;
            }
        } else {
            std::fill_n(context_pos.data() + row, context_rows, -1);
            std::fill_n(context_ring_gen.data() + row, context_rows, 0);
        }
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        int32_t d_step = params.n_max;
        if (d_step <= 0) {
            return;
        }
        if (adaptive) {
            std::vector<llama_seq_id> members;
            llama_pos max_pos = 0;
            int32_t slot_n_max = params.n_max;
            int32_t n_generating = 0;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                const auto & dp = dparams[seq_id];
                if (!dp.drafting) {
                    continue;
                }
                n_generating = std::max(n_generating, dp.n_generating);
                const int32_t n = (int32_t) dp.pos0;
                if (n <= 0) {
                    continue;
                }
                const llama_pos pos = n - 1;
                const size_t context_row = size_t(seq_id)*context_rows + size_t(pos)%context_rows;
                if (context_pos[context_row] != pos) {
                    continue;
                }
                if (dp.n_max >= 0 && dp.n_max < params.n_min) {
                    continue;
                }
                members.push_back(seq_id);
                max_pos = std::max(max_pos, dp.pos0);
                if (dp.n_max >= std::max<int32_t>(1, params.n_min)) {
                    slot_n_max = std::min(slot_n_max, dp.n_max);
                }
            }
            if (!members.empty()) {
                d_step = depth_ctrl.begin_round(members, max_pos, slot_n_max, mtp_now(), n_generating);
                if (d_step <= 0) {
                    return;
                }
            } else {
                depth_ctrl.invalidate_round();
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || dp.n_max == 0) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;
            size_t context_row = 0;
            if (inkling) {
                if (n <= 0) {
                    continue;
                }
                const llama_pos pos = n - 1;
                context_row = size_t(seq_id)*context_rows + size_t(pos)%context_rows;
                if (context_pos[context_row] != pos || context_ring_gen[context_row] == 0) {
                    continue;
                }
                if (adaptive && dp.n_max >= 0 && dp.n_max < params.n_min) {
                    continue;
                }
            }

            const int32_t n_block_tokens = inkling
                    ? (trim_block ? std::min<int32_t>(block_size, d_step + 1) : block_size)
                    : params.n_max + (sample_from_anchor ? 0 : 1);
            // a block row past the anchor carries its draw to the graph: the row's uniform and the inverse temperature,
            // which is 0 for a sequence the target samples greedily (the graph then keeps the first maximum)
            float * draw = nullptr;
            if (draw_k > 0) {
                draw = draw_state.data() + size_t(seq_id)*block_size*n_embd_dec;
                const bool sample = samples(dp);
                if (sample && draw_seed[seq_id] != dp.seed) {
                    draw_seed[seq_id] = dp.seed;
                    // the default seed means random; mixed so it differs from the target's, as in spec_retune
                    draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
                }
                std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                for (int32_t i = 1; i < n_block_tokens; ++i) {
                    draw[size_t(i)*n_embd_dec + 0] = sample && i <= d_step ?
                        std::min(uniform(draw_rng[seq_id]), std::nextafter(1.0f, 0.0f)) : 0.0f;
                    draw[size_t(i)*n_embd_dec + 1] = sample ? 1.0f/dp.temp : 0.0f;
                }
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const bool output = !inkling || i <= d_step;
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, output);
                if (inkling) {
                    if (context_ring_on_device) {
                        batch.set_embd_state_row(idx, (int32_t) (ring_base + context_row));
                    } else {
                        const float * state = draw && i > 0 ? draw + size_t(i)*n_embd_dec : context_embd.data() + context_row*n_embd_dec;
                        batch.set_embd_state(idx, {state, 1, size_t(n_embd_dec)});
                    }
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch; keep ring write step pinned across launch
        llama_device_handoff_lease ring_lease;
        if (context_ring_on_device) {
            auto leased = llama_context_acquire_device_handoff(ctx_dft, -1, 0, batch.size(), ring_base);
            if (leased.ok()) {
                ring_lease = std::move(leased.value());
            }
        }
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        ring_lease.release();
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            retire_feed();
            if (adaptive) {
                depth_ctrl.invalidate_round();
            }
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            // bonus-anchor drafts read the mask positions only, like DFlash
            const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;
            const int32_t n_draft_end = inkling ? std::min(n_block_tokens, std::min(d_step, dp.n_max < 0 ? d_step : dp.n_max) + 1)
                                               : n_block_tokens;
            for (int32_t i = i_draft_beg; i < n_draft_end; ++i) {
                const int32_t idx = beg + i;

                if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                    break;
                }

                if (inkling && samples(dp)) {
                    const float * draw = draw_state.data() + (size_t(seq_id)*block_size + i)*n_embd_dec;
                    result.push_back(dspark_draw(llama_get_sampling_row_ith(ctx_dft, idx), draw[1], draw[0], dp.result_q->emplace_back()));
                    continue;
                }
                if (inkling) {
                    result.push_back(common_sampler_sample(smpl, ctx_dft, idx, true));
                    continue;
                }
                common_sampler_sample(smpl, ctx_dft, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (samples(dp)) {
                    dp.result_q->clear();
                }
            }
            if (adaptive) {
                int32_t checked = (int32_t) common_speculative_n_check(result.size(), dp.n_remaining);
                const llama_vocab * vocab_tgt = llama_model_get_vocab(llama_get_model(params.ctx_tgt));
                for (int32_t j = 0; j < checked; ++j) {
                    if (llama_vocab_is_eog(vocab_tgt, result[j])) {
                        checked = j + (samples(dp) ? 1 : 0);
                        break;
                    }
                }
                last_drafted[seq_id] = (int32_t) result.size();
                last_checked[seq_id] = checked;
                verify_passes[seq_id] = 0;
                verified_rows[seq_id] = 0;
            }
        }
        // Draft token reads above already synchronized ctx_dft, so retire any deferred feed now.
        if (!retire_feed()) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] < 0) {
                    continue;
                }
                dparams[seq_id].result->clear();
                if (dparams[seq_id].result_q) {
                    dparams[seq_id].result_q->clear();
                }
            }
            if (adaptive) {
                depth_ctrl.invalidate_round();
            }
        }
    }

private:
    bool samples(const common_speculative_draft_params & dp) const {
        return draw_k > 0 && dp.result_q && dp.temp > 0.0f;
    }
};

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

            // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
            const bool sample = params.probabilistic && dp.result_q;

            // greedy keeps temperature 1, sampling uses the target's
            const float temp = sample ? dp.temp : 1.0f;

            if (sample && dflash2_seed[seq_id] != dp.seed) {
                dflash2_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            std::vector<float>   probs;
            std::vector<int32_t> sorted_idx;

            int32_t predecessor = 0;
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = selector_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f || sample) {
                    // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                    probs.resize(top_k);
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                        sum += probs[k];
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] /= sum;
                    }
                }
                if (sample) {
                    // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
                    sorted_idx.resize(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        sorted_idx[k] = k;
                    }
                    std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                    // a round-off overshoot keeps the argmax, which has q > 0
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                    for (const int32_t k : sorted_idx) {
                        u -= probs[k];
                        if (u < 0.0) {
                            predecessor = k;
                            break;
                        }
                    }

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        q.push_back({ (llama_token) row[k], scores[k], probs[k] });
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
    }

protected:
    void store_context_features(
            llama_seq_id      seq_id,
            int32_t           /*first*/,
            int32_t           n_chunk,
            const llama_pos * positions,
            llama_step_id     /*feed_step*/) override {
        if (positions == nullptr || n_chunk <= 0) {
            return;
        }
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, positions[n_chunk - 1] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = positions[i];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

public:
    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

            int32_t predecessor = 0;
            for (int32_t i = 1; i < params.n_max + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};
void common_mtp_service::invalidate() {
    *this = {};
}

void common_mtp_service::boundary(llama_seq_id seq, int depth, int low_depth, int full_depth, double now) {
    if (!batch.empty()) { invalidate(); }
    if (seq < 0 || !std::isfinite(now) || now <= 0 || low_depth < 1 || low_depth >= full_depth || (depth != low_depth && depth != full_depth)) {
        invalidate();
        return;
    }
    if (owner >= 0) {
        const double elapsed = now - start;
        if (owner != seq || low != low_depth || full != full_depth || realized != chosen || verified != 1 || accepted < 0 || elapsed <= 0 || !std::isfinite(elapsed)) {
            invalidate();
        } else {
            const int which = chosen == low ? 0 : 1;
            samples[which][next[which]] = elapsed;
            next[which] = (next[which] + 1) % history;
            n_samples[which] = std::min(history, n_samples[which] + 1);
            last[which] = serial;
        }
    }
    ++serial;
    owner = seq;
    chosen = depth;
    low = low_depth;
    full = full_depth;
    start = now;
    realized = verified = 0;
    accepted = -1;
}

void common_mtp_service::boundary(const std::vector<llama_seq_id> & seqs, int depth, int low_depth, int full_depth, double now) {
    if (seqs.size() == 1) {
        if (!batch.empty()) { invalidate(); }
        boundary(seqs.front(), depth, low_depth, full_depth, now);
        return;
    }
    if (seqs.empty() || seqs.front() < 0 || !std::is_sorted(seqs.begin(), seqs.end()) ||
            std::adjacent_find(seqs.begin(), seqs.end()) != seqs.end() || !std::isfinite(now) || now <= 0 ||
            low_depth < 1 || low_depth >= full_depth || (depth != low_depth && depth != full_depth)) {
        invalidate();
        return;
    }
    if (owner >= 0) {
        const double elapsed = now - start;
        if (batch != seqs || low != low_depth || full != full_depth || !complete() || elapsed <= 0 || !std::isfinite(elapsed)) {
            invalidate();
        } else {
            const int which = chosen == low ? 0 : 1;
            const double delivered = batch.size() + std::accumulate(batch_accepted.begin(), batch_accepted.end(), 0.0);
            samples[which][next[which]] = elapsed;
            rates[which][next[which]] = delivered / elapsed;
            next[which] = (next[which] + 1) % history;
            n_samples[which] = std::min(history, n_samples[which] + 1);
            last[which] = serial;
        }
    }
    ++serial;
    batch = seqs;
    batch_drafted.assign(batch.size(), 0);
    batch_verified.assign(batch.size(), 0);
    batch_accepted.assign(batch.size(), -1);
    owner = batch.front();
    chosen = depth;
    low = low_depth;
    full = full_depth;
    start = now;
}

bool common_mtp_service::complete() const {
    if (owner < 0) { return false; }
    if (batch.empty()) { return realized == chosen && verified == 1 && accepted >= 0; }
    for (size_t i = 0; i < batch.size(); ++i) {
        if (batch_drafted[i] != chosen || batch_verified[i] != 1 || batch_accepted[i] < 0) { return false; }
    }
    return true;
}

int common_mtp_service::preferred_depth(int current) const {
    double rate[2];
    for (int i = 0; i < 2; ++i) {
        if (n_samples[i] < 3 || serial - last[i] > 4*common_mtp_depth::window) { return current; }
        auto sorted = rates[i];
        std::sort(sorted.begin(), sorted.begin() + n_samples[i]);
        rate[i] = sorted[n_samples[i] / 2];
    }
    if (rate[1] > rate[0]*(1.0 + common_mtp_depth::band)) { return full; }
    if (rate[1] < rate[0]*(1.0 - common_mtp_depth::band)) { return low; }
    return current;
}

void common_mtp_service::drafted(llama_seq_id seq, int depth) {
    if (!batch.empty()) {
        const auto it = std::find(batch.begin(), batch.end(), seq);
        if (it == batch.end() || depth != chosen || batch_drafted[it - batch.begin()] != 0) { invalidate(); return; }
        batch_drafted[it - batch.begin()] = depth;
        return;
    }
    if (owner != seq || depth != chosen) {
        invalidate();
        return;
    }
    realized = depth;
}

void common_mtp_service::verify(llama_seq_id seq, int rows) {
    if (!batch.empty()) {
        const auto it = std::find(batch.begin(), batch.end(), seq);
        if (it == batch.end()) { invalidate(); return; }
        const size_t i = it - batch.begin();
        if (batch_drafted[i] != chosen || rows != chosen + 1 || ++batch_verified[i] != 1 || batch_accepted[i] >= 0) { invalidate(); }
        return;
    }
    if (owner != seq || realized != chosen || rows != chosen + 1 || ++verified != 1 || accepted >= 0) {
        invalidate();
    }
}

void common_mtp_service::accept(llama_seq_id seq, int count, bool other) {
    if (!batch.empty()) {
        const auto it = std::find(batch.begin(), batch.end(), seq);
        if (it == batch.end()) { invalidate(); return; }
        const size_t i = it - batch.begin();
        if (other || batch_verified[i] != 1 || count < 0 || count > batch_drafted[i] || batch_accepted[i] >= 0) { invalidate(); return; }
        batch_accepted[i] = count;
        return;
    }
    if (other || owner != seq || verified != 1 || count < 0 || count > realized || accepted >= 0) {
        invalidate();
        return;
    }
    accepted = count;
}

float common_mtp_service::relative_cost(float fallback) const {
    double time[2];
    for (int i = 0; i < 2; ++i) {
        if (n_samples[i] < 3 || serial - last[i] > 4*common_mtp_depth::window) {
            return fallback;
        }
        auto sorted = samples[i];
        std::sort(sorted.begin(), sorted.begin() + n_samples[i]);
        time[i] = sorted[n_samples[i] / 2];
    }
    // A short median window bounds the effect of scheduler stalls. This is wall-clock service time, including host work.
    return (float) std::max(0.0, time[1] / time[0] - 1.0);
}

void common_mtp_depth::reset(int32_t n_max, int32_t n_min) {
    *this = {};
    low       = std::max(1, std::min(n_min, n_max));
    depth     = n_max;
    first_sum = first_w = extra_w = 1.0f;
    extra_sum = (float) (n_max - 1);
    low_sum   = (float) (low - 1);
}

int32_t common_mtp_depth::n_draft(int32_t n_max, bool timed) const {
    if (rounds % window == window - 1) {
        if (depth == low) return n_max;
        if (timed) return low;
    }
    return depth;
}

void common_mtp_depth::observe(int32_t n_max, float cost, int32_t n_accepted, float service_cut) {
    observe(n_max, cost, &n_accepted, 1, service_cut);
}

void common_mtp_depth::observe(int32_t n_max, float cost, const std::vector<int> & accepted, float service_cut) {
    observe(n_max, cost, accepted.data(), accepted.size(), service_cut);
}

void common_mtp_depth::observe(int32_t n_max, float cost, const int * accepted, size_t count, float service_cut) {
    if (!count) { return; }
    const float weight = 1.0f / count;
    first_sum = keep*first_sum;
    for (size_t i = 0; i < count; ++i) { first_sum += accepted[i] > 0 ? weight : 0.0f; }
    first_w   = keep*first_w   + 1.0f;
    extra_sum *= keep;
    low_sum   *= keep;
    extra_w   *= keep;
    if (n_drafted == n_max) {
        for (size_t i = 0; i < count; ++i) {
            const int n = accepted[i];
            if (n <= 0) { continue; }
            extra_sum += weight * (n - 1);
            low_sum   += weight * (std::min(n, low) - 1);
            extra_w   += weight;
        }
    }
    if (++rounds % window != 0) return;
    const float p1   = first_sum / first_w;
    const float e    = extra_sum / extra_w;
    const float e_lo = low_sum / extra_w;
    const float gain = p1 * (e - e_lo) / (1.0f + p1 * (1.0f + e_lo));
    const float cut  = service_cut >= 0 ? service_cut : (float) (n_max - low) * cost / (1.0f + (float) (low - 1) * cost);
    if (depth == n_max && gain < cut * (1.0f - band)) {
        depth = low;
    } else if (depth == low && gain > cut * (1.0f + band)) {
        depth = n_max;
    }
}

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    llama_batch batch;
    common_batch catchup_batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;
    bool cand_rows = false; // the head's rows come as their 10 largest logits (llama_set_output_candidates)

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // decode-only mode (params.mtp_decode_only): the head's cache never receives a prompt row; a
    // sequence's rows enter it only between begin() and end(), and its cells are capped at
    // params.mtp_window (the oldest half is evicted when the next batch would not fit)
    bool decode_only = false;
    std::vector<uint8_t> generating; // per sequence: between begin() and end()

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    mutable std::vector<std::vector<float>> pending_h; // lazy host checkpoint/fallback rows
    std::vector<int32_t> pending_ref;
    std::vector<uint8_t> verify_device;
    // the position p of the row pending_h holds (-1: none); a batch whose first row is not at p + 1 (a new prompt at
    // position 0, or one resumed past a cached prefix) pairs its first token with a zero row, as the first prompt does
    std::vector<llama_pos> pending_pos;          // [n_seq]
    std::vector<float>     zero_h;               // [n_embd]
    // the position of the first row of the most recent target verification batch, per seq
    std::vector<llama_pos> verify_pos;           // [n_seq]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    // Only the first verify_h_keep rows are kept: no drafter's verification (or its replay) has more
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;
    int32_t verify_h_keep = 0;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // LLAMA_MTP_DEVICE_H=1: target batches and sequence-owned carry/verification rows stay in the backend store.
    // Host rows are materialized only for checkpoints or unsupported target batches.
    bool                 device_h = false;
    std::vector<int32_t> device_src;
    std::vector<float>   device_carry;
    std::vector<int32_t> device_rows;

    // Deferred post-acceptance catch-up: keep pos0 from draft step 0 and run catch-up only for accepted drafts.
    struct deferred_catchup {
        bool        active   = false;
        int32_t     accepted = -1;
        llama_pos   pos0     = -1;
        int32_t     prev_ref = 0;
        llama_pos   prev_pos = -1;
        int         bank     = 0;
        llama_tokens tokens;
    };
    int32_t                       kept_bank_stride = 0;
    std::vector<int>              kept_bank;
    std::vector<int>              verify_bank;
    std::vector<uint8_t>          draft_step0_valid;
    std::vector<llama_pos>        draft_step0_pos;
    std::vector<llama_token>      draft_step0_tok;
    std::vector<deferred_catchup> deferred;

    static bool mtp_defer_catchup_legacy() {
        static const bool legacy = ggml_env_switch("LLAMA_MTP_DEFER_CATCHUP_LEGACY");
        return legacy;
    }

    std::vector<common_mtp_depth> depth; // per seq, with --spec-draft-mtp-adaptive
    std::vector<int32_t>          n_draft_max;
    common_mtp_service service;
    common_mtp_depth batch_depth;
    std::vector<llama_seq_id> batch_accept_members;
    std::vector<int> batch_accept;
    int32_t batch_accept_depth = 0;
    std::vector<llama_pos> service_pos;
    bool timing = false;

    void clear_batch_accept() {
        batch_accept_members.clear();
        batch_accept.clear();
        batch_accept_depth = 0;
    }

    void invalidate_batch_accept(llama_seq_id seq) {
        const auto it = std::find(batch_accept_members.begin(), batch_accept_members.end(), seq);
        // A finished result survives its slot being released; an unrelated slot never owned this round.
        if (it != batch_accept_members.end() && batch_accept[it - batch_accept_members.begin()] < 0) {
            clear_batch_accept();
        }
    }

    // the token the head reads at an image or audio row, where the target read an embedding (LLAMA_TOKEN_NULL: such
    // rows stay out of the head, as for models whose media rows share positions under M-RoPE)
    llama_token media_token = LLAMA_TOKEN_NULL;

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        decode_only = this->params.mtp_decode_only;
        generating.assign(n_seq, 0);
        if (decode_only) {
            SPC_TRC("- decode-only MTP: the prompt never enters the head; window=%d cells per sequence\n", this->params.mtp_window);
        }
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, chain_p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, this->params.chain_p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        catchup_batch = common_batch(ctx_dft);
        const int32_t n_b = (int32_t) llama_n_batch(ctx_dft);
        batch = llama_batch_init(/*n_tokens=*/ n_b, /*embd=*/ n_embd, /*n_seq_max=*/ 1);
        // llama_batch_init allocates only one of token/embd; MTP needs both.
        // TODO: fix, how to call without malloc
        batch.token = (llama_token *) malloc(sizeof(llama_token) * n_b);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            // a draft is the row's first candidate, so no draw decides it; with the default seed every reset of the chain,
            // one a sequence a draft, asked the system's random device for a new one
            sparams.seed     = 0;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        // one node takes the 10 largest logits of every row, each device from its share of the vocab: no row is gathered
        // and no sampler graph is built a row. LLAMA_OUTPUT_CANDIDATES_LEGACY=1: a top-k chain a sequence
        cand_rows = this->params.backend_sampling && !common_output_candidates_legacy();
        if (cand_rows) {
            llama_set_output_candidates(ctx_dft, 10);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_set_seq_candidates(ctx_dft, seq_id, true);
            }
        } else if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        if (llama_set_mtp_graph_reuse(ctx_dft, this->params.n_max)) {
            llama_set_mtp_graph_reuse(ctx_tgt, this->params.n_max);
        }
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;
        timing = this->params.mtp_adaptive > 0.0f && !is_mem_shared && !chain_heads && !decode_only &&
            !ggml_env_switch("LLAMA_MTP_TIMING_LEGACY");

        // a verification holds the sampled token and a draft, a replay the accepted part and the target's token
        verify_h_keep    = common_speculative_n_max(&params) + 2;
        kept_bank_stride = verify_h_keep + 1;
        kept_bank.assign(n_seq, 0);
        verify_bank.assign(n_seq, 0);
        draft_step0_valid.assign(n_seq, 0);
        draft_step0_pos.assign(n_seq, -1);
        draft_step0_tok.assign(n_seq, LLAMA_TOKEN_NULL);
        deferred.assign(n_seq, {});

        {
            const char * env = getenv("LLAMA_MTP_DEVICE_H");
            // Two kept banks (each verify_h_keep + 1) plus one slot for set_state so prev_ref survives nextn_keep_rows.
            device_h = env && atoi(env) != 0 && n_mtp_layers == 1 && !is_mem_shared && !chain_heads && !decode_only &&
                llama_set_nextn_source(ctx_dft, ctx_tgt, 2 * kept_bank_stride + 1);
            if (env && atoi(env) != 0) {
                SPC_INF("- the head reads the target's hidden rows %s\n", device_h ? "in device memory" : "through the host (no store)");
            }
        }

        // a media row takes one position, so it can enter the head in place, under the vocabulary's image placeholder
        // when it has one, else token 0; the target verifies every draft, so the choice moves acceptance, never output
        {
            const llama_model * model = llama_get_model(ctx_dft);
            const auto rope = llama_model_rope_type(model);
            if (!is_mem_shared && rope != LLAMA_ROPE_TYPE_MROPE && rope != LLAMA_ROPE_TYPE_IMROPE) {
                media_token = 0;
                const llama_vocab * vocab = llama_model_get_vocab(model);
                if (llama_vocab_type(vocab) != LLAMA_VOCAB_TYPE_NONE) {
                    for (const char * text : { "<|image|>", "<|image_pad|>", "<image_soft_token>" }) {
                        const llama_tokens t = common_tokenize(vocab, text, false, true);
                        if (t.size() == 1) {
                            media_token = t[0];
                            break;
                        }
                    }
                }
                SPC_TRC("- media rows enter the head as token %d\n", (int) media_token);
            }
        }

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));
        pending_pos.assign(n_seq, -1);
        pending_ref.assign(n_seq, 0);
        verify_device.assign(n_seq, 0);
        zero_h.assign(n_embd, 0.0f);
        verify_pos.assign(n_seq, -1);

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        depth.assign(n_seq, {});
        for (auto & d : depth) {
            d.reset(this->params.n_max, this->params.n_min);
        }
        n_draft_max.assign(n_seq, this->params.n_max);
        service_pos.assign(n_seq, -1);
        batch_depth.reset(this->params.n_max, this->params.n_min);
        if (this->params.n_min > this->params.n_max) {
            SPC_WRN("MTP drafting is disabled: --spec-draft-n-min = %d exceeds the effective maximum draft depth = %d\n", this->params.n_min, this->params.n_max);
        } else if (this->params.mtp_adaptive > 0.0f) {
            const int32_t low = depth.empty() ? 1 : depth[0].low;
            SPC_TRC("- adaptive depth: %d or %d tokens per sequence, cost %.3f\n", low, this->params.n_max, this->params.mtp_adaptive);
            if (low >= this->params.n_max) {
                SPC_WRN("--spec-draft-mtp-adaptive has no effect at n_max = %d, n_min = %d\n", this->params.n_max, this->params.n_min);
            }
        }
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        if (cand_rows && ctx_dft) {
            llama_set_output_candidates(ctx_dft, 0);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) smpls.size(); ++seq_id) {
                llama_set_seq_candidates(ctx_dft, seq_id, false);
            }
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        if (batch.token != nullptr) {
            free(batch.token);
            batch.token = nullptr;
        }
        llama_batch_free(batch);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        service.invalidate();
        invalidate_batch_accept(seq_id);
        // reset here rather than per round, or two identical requests differ
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            common_sampler_reset(smpls[seq_id].get());
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            generating[seq_id] = 1;
            depth[seq_id].reset(params.n_max, params.n_min);
            draft_step0_valid[seq_id] = 0;
            deferred[seq_id].active = false;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared && !decode_only) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / logits=1 on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    // the h row to pair with a sequence's token at pos: the kept row when it is the one right before, else a zero row
    const float * h_before(llama_seq_id seq_id, llama_pos pos) const {
        if (!mtp_pending_h_legacy() && pending_pos[seq_id] + 1 != pos) { return zero_h.data(); }
        if (pending_ref[seq_id]) {
            GGML_ASSERT(llama_nextn_kept_get(params.ctx_tgt, pending_ref[seq_id], pending_h[seq_id].data()));
        }
        return pending_h[seq_id].data();
    }

    bool keep_draft_step0(llama_seq_id seq_id, llama_pos pos0) const override {
        if (mtp_defer_catchup_legacy() || !device_h || is_mem_shared || chain_heads || decode_only) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }
        return draft_step0_valid[seq_id] != 0 && draft_step0_pos[seq_id] == pos0;
    }

    bool flush() override {
        if (mtp_defer_catchup_legacy() || !device_h || is_mem_shared || chain_heads || decode_only) {
            return true;
        }
        int32_t max_acc = 0;
        bool any_active = false;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (!deferred[seq_id].active) {
                continue;
            }
            any_active = true;
            if (deferred[seq_id].accepted <= 0) {
                deferred[seq_id].active = false;
                continue;
            }
            max_acc = std::max(max_acc, deferred[seq_id].accepted);
        }
        if (!any_active || max_acc <= 0) {
            return true;
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        auto * mem_dft = llama_get_memory(ctx_dft);

        catchup_batch.clear();
        device_src.clear();
        device_carry.clear();
        const int32_t zero_ref = llama_nextn_kept_row(ctx_tgt, -1, 0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & df = deferred[seq_id];
            if (!df.active) {
                continue;
            }
            const int32_t bank_off = df.bank * kept_bank_stride;
            // Re-evaluate pos0 for (max_acc - 1) sequences so all active rows share equal n_tps in one pass.
            const bool pad_with_pos0 = (df.accepted == max_acc - 1) && (df.prev_ref != 0 || df.prev_pos < 0);
            if (pad_with_pos0) {
                llama_memory_seq_rm(mem_dft, seq_id, df.pos0, -1);
                catchup_batch.add(df.tokens[0], df.pos0, seq_id, false);
                device_src.push_back(df.prev_ref != 0 ? df.prev_ref : zero_ref);
            }
            for (int32_t j = 1; j <= df.accepted; ++j) {
                catchup_batch.add(df.tokens[j], df.pos0 + j, seq_id, false);
                device_src.push_back(llama_nextn_kept_row(ctx_tgt, seq_id, bank_off + (j - 1)));
            }
            df.active = false;
        }

        if (catchup_batch.size() == 0) {
            return true;
        }

        llama_set_nextn_h_rows(ctx_dft, device_src.data(), catchup_batch.size(), device_carry.data(), 0);
        common_decode_trace::range trace_catchup([&] {
            return "stage=catchup head=0 rows=" + std::to_string(catchup_batch.size());
        });
        auto reset_catchup_seqs = [&]() {
            service.invalidate();
            llama_seq_id previous = -1;
            for (const auto & tok : catchup_batch.tokens) {
                const auto id = tok.seq_id;
                if (id != previous) {
                    llama_memory_seq_rm(mem_dft, id, -1, -1);
                    set_state(id, {});
                    previous = id;
                }
            }
        };
        auto submitted = llama_context_decode_async_step(ctx_dft, *catchup_batch.get());
        if (!submitted) {
            SPC_WRN("MTP catch-up submission failed: %s (rows=%d); continuing with target outputs\n",
                    llama_step_error_name(submitted.error()), (int) catchup_batch.size());
            reset_catchup_seqs();
            return true;
        }

        // Slot trimming or reuse must follow the draft's KV write.
        const auto err = submitted.value().await_compute();
        if (err != LLAMA_STEP_ERR_NONE) {
            SPC_WRN("MTP catch-up step failed: %s (rows=%d); continuing with target outputs\n",
                    llama_step_error_name(err), (int) catchup_batch.size());
            reset_catchup_seqs();
        }
        return true;
    }

    void settle(spec_settle_trigger /*why*/) override {
        GGML_ASSERT(flush());
    }

    bool process(const common_batch & batch_in) override {
        if (!flush()) {
            return false;
        }
        if (service.owner >= 0) {
            const auto members = service.batch.empty() ? std::vector<llama_seq_id>{service.owner} : service.batch;
            std::vector<int> rows(n_seq, 0);
            bool ordinary = batch_in.has_token() && batch_in.size() > 0;
            for (int k = 0; ordinary && k < batch_in.size(); ++k) {
                const llama_seq_id seq = batch_in.tokens[k].seq_id;
                ordinary = batch_in.tokens[k].seq_ids_extra.empty() && std::find(members.begin(), members.end(), seq) != members.end() &&
                    batch_in.tokens[k].output && batch_in.tokens[k].pos[0] == service_pos[seq] + rows[seq]++;
            }
            if (ordinary) {
                for (llama_seq_id seq : members) {
                    service.verify(seq, rows[seq]);
                    if (service.owner < 0) { break; }
                }
            } else { service.invalidate(); }
        }
        if (batch_in.size() <= 0) {
            return true;
        }

        // an image or audio piece (embeddings, no tokens) enters the head as prompt rows do, each row under media_token
        // and paired with the target's hidden row before it, so the head's cells stay consecutive with the target's and
        // the text and drafts after the image decode
        const bool media = !batch_in.has_token();
        if (media && (!batch_in.has_embd() || media_token == LLAMA_TOKEN_NULL)) {
            return true;
        }
        auto token_at = [&](int k) { return media ? media_token : batch_in.tokens[k].id; };

        const int32_t n_tokens = batch_in.size();

        // remember the first and last batch index for each sequence
        bool skipped_rows = false;
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            GGML_ASSERT(batch_in.tokens[k].seq_ids_extra.empty());
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0) {
                skipped_rows = true;
                continue;
            }
            if (seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // Use the target's device rows for the tracked sequences.
        bool device = device_h && !is_mem_shared && !decode_only && llama_get_nextn_store_rows(ctx_tgt) == n_tokens;
        for (int k = 0; device && k < n_tokens; ++k) {
            device = batch_in.tokens[k].seq_id < (llama_seq_id) n_seq;
        }

        // Defer ctx_dft catch-up for pure verification batches whose pos0 was already written by draft step 0.
        bool defer_catchup = !mtp_defer_catchup_legacy() && device && !is_mem_shared && !chain_heads && !decode_only && !media;
        if (defer_catchup) {
            auto * mem_dft = llama_get_memory(ctx_dft);
            bool any_seq = false;
            for (llama_seq_id seq_id = 0; defer_catchup && seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }
                any_seq = true;
                const int32_t beg    = i_batch_beg[seq_id];
                const int32_t end    = i_batch_end[seq_id];
                const int32_t n_rows = end - beg + 1;
                if (n_rows < 1 || n_rows > verify_h_keep || !draft_step0_valid[seq_id] ||
                        batch_in.tokens[beg].pos[0] != draft_step0_pos[seq_id] ||
                        batch_in.tokens[beg].id != draft_step0_tok[seq_id] ||
                        llama_memory_seq_pos_max(mem_dft, seq_id) != draft_step0_pos[seq_id]) {
                    defer_catchup = false;
                    break;
                }
                for (int32_t k = beg; k <= end; ++k) {
                    if (!batch_in.tokens[k].output || batch_in.tokens[k].pos[0] != draft_step0_pos[seq_id] + (k - beg)) {
                        defer_catchup = false;
                        break;
                    }
                }
            }
            defer_catchup = defer_catchup && any_seq;
        }

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared && !defer_catchup) {
            common_batch_clear(batch);

            if (decode_only || (skipped_rows && !device)) {
                // Pack only the sequences being fed, keeping their original target feature indices.
                const float * h_tgt = llama_get_embeddings_nextn(ctx_tgt);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] < 0 || (decode_only && !generating[seq_id])) {
                        continue;
                    }
                    if (decode_only) {
                        evict_to_window(seq_id, i_batch_end[seq_id] - i_batch_beg[seq_id] + 1);
                    }
                    for (int k = i_batch_beg[seq_id]; k <= i_batch_end[seq_id]; ++k) {
                        common_batch_add(batch, token_at(k), batch_in.tokens[k].pos[0], { seq_id }, 0);
                        const float * h = k == i_batch_beg[seq_id] ? h_before(seq_id, batch_in.tokens[k].pos[0]) : h_tgt + (size_t) (k - 1) * n_embd;
                        std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, h, row_bytes);
                    }
                }
            } else if (device) {
            // the target's rows stay where it wrote them: row k reads the target's row k - 1, a sequence's first row the
            // row before it (the kept row, or zeros), sent as a carry row
            llama_synchronize(ctx_tgt);
            device_src.resize(n_tokens);
            for (int k = 0; k < n_tokens; ++k) {
                device_src[k] = k - 1;
            }
            device_carry.clear();
            int32_t n_carry = 0;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }
                const bool adjacent = mtp_pending_h_legacy() || pending_pos[seq_id] + 1 == batch_in.tokens[i_batch_beg[seq_id]].pos[0];
                if (adjacent && pending_ref[seq_id]) {
                    device_src[i_batch_beg[seq_id]] = pending_ref[seq_id];
                } else if (!adjacent || pending_pos[seq_id] < 0) {
                    device_src[i_batch_beg[seq_id]] = llama_nextn_kept_row(ctx_tgt, -1, 0);
                } else {
                    const float * h = h_before(seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0]);
                    device_src[i_batch_beg[seq_id]] = -(++n_carry);
                    device_carry.insert(device_carry.end(), h, h + n_embd);
                }
            }
            for (int k = 0; k < n_tokens; ++k) {
                if (batch_in.tokens[k].seq_id >= 0) {
                    device_src[batch.n_tokens] = device_src[k];
                    common_batch_add(batch, token_at(k), batch_in.tokens[k].pos[0], { batch_in.tokens[k].seq_id }, 0);
                }
            }
            llama_set_nextn_h_rows(ctx_dft, device_src.data(), batch.n_tokens, device_carry.data(), n_carry);
            } else {
            for (int k = 0; k < n_tokens; ++k) {
                common_batch_add(batch, token_at(k), batch_in.tokens[k].pos[0], { batch_in.tokens[k].seq_id }, 0);
            }

            // shift the tgt embeddings to the right by one position
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            {
                const float * h_tgt = llama_get_embeddings_nextn(ctx_tgt);
                std::memcpy(batch.embd + (size_t) 1 * n_embd, h_tgt, row_bytes * (n_tokens-1));
            }

            // fill the pending embeddings from a previous run
            auto set_h = [&](int idx, const float * h_row) {
                std::memcpy(batch.embd + (size_t) idx * n_embd, h_row, row_bytes);
            };

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }

                set_h(i_batch_beg[seq_id], h_before(seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0]));
            }
            } // !decode_only

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            if (batch.n_tokens == 0) {
                // every row was a prompt row of a sequence not generating: the head stays untouched
            } else
            for (int head = 0; head < n_mtp_layers; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                // the device path's head batch carries tokens only: the head reads its hidden rows in the store
                float * embd = batch.embd;
                if (device) {
                    batch.embd = nullptr;
                }
                common_decode_trace::range trace_catchup([&] {
                    return "stage=catchup head=" + std::to_string(head) + " rows=" + std::to_string(batch.n_tokens);
                });
                const int32_t rc = llama_decode(ctx_dft, batch);
                batch.embd = embd;
                if (rc != 0) {
                    SPC_ERR("llama_decode(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                service.invalidate();
                return false;
            }
        }

        // Keep each sequence's verification prefix and last row independently of the reusable target batch halves.
        const float * h_tgt = nullptr;
        if (device) {
            device_rows.clear();
            device_rows.reserve(n_tokens);
        } else if (!is_mem_shared) {
            h_tgt = llama_get_embeddings_nextn(ctx_tgt);
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const int32_t n_keep = std::min(n_rows, verify_h_keep);
            verify_h_rows[seq_id] = n_rows;
            verify_device[seq_id] = device;
            if (is_mem_shared) {
                const bool all_rows_output = std::all_of(
                        batch_in.tokens.begin() + i_batch_beg[seq_id],
                        batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                        [](const common_batch::token & token) { return token.output; });
                const int32_t h_rows = !all_rows_output ? 1 : n_keep;
                const int32_t h_offset = !all_rows_output ? i_batch_end[seq_id] : i_batch_beg[seq_id];

                verify_h_rows[seq_id] = !all_rows_output ? 1 : n_rows;
                verify_h[seq_id].resize((size_t) h_rows * n_embd);
                for (int32_t i = 0; i < h_rows; ++i) {
                    const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                    std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
                }
                std::memcpy(pending_h[seq_id].data(), llama_get_embeddings_nextn_ith(ctx_tgt, i_batch_end[seq_id]), row_bytes);
                pending_ref[seq_id] = 0;
                pending_pos[seq_id] = batch_in.tokens[i_batch_end[seq_id]].pos[0];
                verify_pos[seq_id]  = batch_in.tokens[h_offset].pos[0];
                if (depth[seq_id].n_drafted > 0) {
                    depth[seq_id].n_verified++;
                }
                continue;
            }
            if (device) {
                const int32_t prev_ref = pending_ref[seq_id];
                const llama_pos prev_pos = pending_pos[seq_id];
                const int next_bank = kept_bank[seq_id] ^ 1;
                const int32_t dst_offset = next_bank * kept_bank_stride;
                const size_t row_begin = device_rows.size();
                for (int32_t i = 0; i < n_keep; ++i) {
                    device_rows.push_back(i_batch_beg[seq_id] + i);
                }
                if (n_keep < n_rows) {
                    device_rows.push_back(i_batch_end[seq_id]);
                }
                const int32_t count = (int32_t) (device_rows.size() - row_begin);
                if (!llama_nextn_keep_rows_at(ctx_tgt, seq_id, device_rows.data() + row_begin, count, dst_offset)) {
                    service.invalidate();
                    return false;
                }
                kept_bank[seq_id]   = next_bank;
                verify_bank[seq_id] = next_bank;
                pending_ref[seq_id] = llama_nextn_kept_row(ctx_tgt, seq_id, dst_offset + count - 1);
                verify_h[seq_id].clear();
                draft_step0_valid[seq_id] = 0;
                if (defer_catchup) {
                    auto & df = deferred[seq_id];
                    df.active   = true;
                    df.accepted = -1;
                    df.pos0     = batch_in.tokens[i_batch_beg[seq_id]].pos[0];
                    df.prev_ref = prev_ref;
                    df.prev_pos = prev_pos;
                    df.bank     = next_bank;
                    df.tokens.resize(n_rows);
                    for (int32_t r = 0; r < n_rows; ++r) {
                        df.tokens[r] = batch_in.tokens[i_batch_beg[seq_id] + r].id;
                    }
                }
            } else {
                const float * h_beg = h_tgt + (size_t) i_batch_beg[seq_id] * n_embd;
                verify_h[seq_id].assign(h_beg, h_beg + (size_t) n_keep * n_embd);
                std::memcpy(pending_h[seq_id].data(), h_tgt + (size_t) i_batch_end[seq_id] * n_embd, row_bytes);
                pending_ref[seq_id] = 0;
                draft_step0_valid[seq_id] = 0;
            }
            pending_pos[seq_id] = batch_in.tokens[i_batch_end[seq_id]].pos[0];
            verify_pos[seq_id]  = batch_in.tokens[i_batch_beg[seq_id]].pos[0];

            if (depth[seq_id].n_drafted > 0) {
                depth[seq_id].n_verified++;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);
        clear_batch_accept();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);
        std::vector<float> chain_p(n_seq, 1.0f); // product of the chain's top-1 probabilities so far
        std::vector<llama_seq_id> members;
        for (llama_seq_id seq = 0; seq < (llama_seq_id) n_seq; ++seq) {
            if (dparams[seq].drafting) { members.push_back(seq); }
        }
        const bool isolated = timing && members.size() == 1 &&
            std::count(generating.begin(), generating.end(), uint8_t(1)) == 1 && generating[members.front()];
        const bool concurrent = params.mtp_adaptive > 0.0f && members.size() > 1 && !is_mem_shared && !chain_heads && !decode_only;
        const bool measured = timing && std::count(generating.begin(), generating.end(), uint8_t(1)) == (int) members.size() &&
            std::all_of(members.begin(), members.end(), [&](llama_seq_id seq) { return generating[seq]; });
        if ((!isolated && !concurrent) || (concurrent && (!measured || service.batch != members))) { service.invalidate(); }
        if (concurrent && measured && batch_depth.rounds % common_mtp_depth::window == 0) {
            batch_depth.depth = service.preferred_depth(batch_depth.depth);
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }
            n_draft_max[seq_id] = params.mtp_adaptive > 0.0f ? depth[seq_id].n_draft(params.n_max, isolated && generating[seq_id]) : params.n_max;

            common_batch_add(batch, dp.id_last, dp.pos0, { seq_id }, true);
            if (!device_h) {
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, pending_h[seq_id].data(), row_bytes);
            }

            i_last[seq_id] = batch.n_tokens - 1;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        // A concurrent round has one policy and one probe cadence, independent of individual session phases.
        if (concurrent) {
            int32_t n_round = batch_depth.n_draft(params.n_max, measured && batch_depth.rounds >= common_mtp_depth::window);
            for (llama_seq_id seq : members) {
                if (dparams[seq].n_max > 0) { n_round = std::min(n_round, dparams[seq].n_max); }
            }
            for (llama_seq_id seq : members) { n_draft_max[seq] = n_round; }
        } else if (params.mtp_adaptive > 0.0f && n_drafting > 1) {
            int32_t n_round = 0;
            for (llama_seq_id seq : members) { n_round = std::max(n_round, n_draft_max[seq]); }
            for (llama_seq_id seq : members) { n_draft_max[seq] = n_round; }
        }

        if (isolated) {
            const llama_seq_id seq = members.front();
            const int chosen = n_draft_max[seq];
            if (params.n_min <= chosen && (dparams[seq].n_max <= 0 || dparams[seq].n_max >= chosen)) {
                service.boundary(seq, chosen, depth[seq].low, params.n_max, mtp_now());
                service_pos[seq] = dparams[seq].pos0;
            } else {
                service.invalidate();
            }
        } else if (concurrent) {
            const int chosen = n_draft_max[members.front()];
            bool complete = params.n_min <= chosen;
            for (llama_seq_id seq : members) {
                complete = complete && (dparams[seq].n_max <= 0 || dparams[seq].n_max >= chosen);
                service_pos[seq] = dparams[seq].pos0;
            }
            if (complete) {
                service.boundary(members, chosen, batch_depth.low, params.n_max, mtp_now());
            } else {
                service.invalidate();
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            static const bool index_share_legacy = ggml_env_switch("LLAMA_MTP_INDEX_SHARE_LEGACY");
            if (!index_share_legacy) llama_mtp_draft_step(ctx_dft, i);
            int ret;
            {
                common_decode_trace::range trace_proposal([&] {
                    return "stage=proposal proposal=" + std::to_string(i + 1) + " rows=" + std::to_string(batch.n_tokens);
                });
                float * embd = batch.embd;
                if (device_h && i == 0) {
                    device_src.clear();
                    device_carry.clear();
                    int32_t n_carry = 0;
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (!drafting[seq_id]) { continue; }
                        if (pending_ref[seq_id]) {
                            device_src.push_back(pending_ref[seq_id]);
                        } else if (pending_pos[seq_id] < 0) {
                            device_src.push_back(llama_nextn_kept_row(params.ctx_tgt, -1, 0));
                        } else {
                            device_src.push_back(-(++n_carry));
                            device_carry.insert(device_carry.end(), pending_h[seq_id].begin(), pending_h[seq_id].end());
                        }
                    }
                    llama_set_nextn_h_rows(ctx_dft, device_src.data(), batch.n_tokens, device_carry.data(), n_carry);
                    batch.embd = nullptr;
                }
                ret = llama_decode(ctx_dft, batch);
                batch.embd = embd;
            }
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                service.invalidate();
                break;
            }
            if (i == 0 && device_h && !chain_heads && !is_mem_shared && !decode_only) {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        draft_step0_valid[seq_id] = 1;
                        draft_step0_pos[seq_id]   = dparams[seq_id].pos0;
                        draft_step0_tok[seq_id]   = dparams[seq_id].id_last;
                    }
                }
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            common_batch_clear(batch);

            // traced: the proposal's range above ends when the head's decode returns, and its compute is awaited by the
            // first row's sampling below. This range holds that wait and the rows' sampling, and the mark after the
            // first row parts the two
            std::optional<common_decode_trace::range> trace_sample;
            trace_sample.emplace([&] {
                return "stage=proposal_sample proposal=" + std::to_string(i + 1) + " rows=" + std::to_string(n_drafting);
            });
            bool sampled_first = false;

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                if (!sampled_first && common_decode_trace::enabled()) {
                    common_decode_trace::mark("stage=proposal_sampled proposal=" + std::to_string(i + 1));
                }
                sampled_first = true;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence: the head's top token, or what the sequence's own chain draws from
                // the head's candidates when it is coupled, which the target's draw of the position then repeats
                // wherever the head's logits are near the target's (the thresholds below stay on the head's top token)
                llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;
                if (!dparams[seq_id].result_q && dparams[seq_id].smpl) {
                    const llama_tokens & proposed = *dparams[seq_id].result;
                    const llama_token    coupled  = common_sampler_sample_coupled(dparams[seq_id].smpl,
                            cur_p->data, cur_p->size, proposed.data(), proposed.size());
                    if (coupled != LLAMA_TOKEN_NULL) {
                        id = coupled;
                    }
                }

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    service.invalidate();
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                // the chain lands only if every token before it lands: stop once the product of the
                // draft's top-1 probabilities along it is under chain_p_min (the token that drops it
                // under is not worth its draft and verify cost)
                if (params.chain_p_min > 0.0f) {
                    // the draft sampler chain ends in a softmax, so the top-1 probability is never 0; a chain that
                    // stopped computing probabilities would otherwise silence drafting at the first position
                    GGML_ASSERT(cur_p->data[0].p > 0.0f && "chain_p_min needs draft probabilities");
                }
                chain_p[seq_id] *= cur_p->data[0].p;
                if (params.chain_p_min > 0.0f && chain_p[seq_id] < params.chain_p_min) {
                    service.invalidate();
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if (n_draft_max[seq_id] <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        common_batch_add(batch, tok, dp.pos0 + t, { seq_id }, t == n_rows - 1);
                        std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd,
                                    chain_h[seq_id].data() + (size_t) t * n_embd, row_bytes);
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    common_batch_add(batch, id, dp.pos0, { seq_id }, true);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, h_row, row_bytes);
                } else {
                    common_batch_add(batch, id, dp.pos0 + i + 1, { seq_id }, true);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, h_row, row_bytes);
                }

                i_last[seq_id] = batch.n_tokens - 1;
            }
            trace_sample.reset();

            if (batch.n_tokens == 0) {
                break;
            }

            ++i;
        }

        llama_mtp_draft_step(ctx_dft, -1);
        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
                if (dp.result_q) {
                    dp.result_q->clear();
                }
            }

            // the length the target verifies (common_speculative_draft truncates to dp.n_max)
            const int32_t n_drafted = (int32_t) dp.result->size();
            depth[seq_id].n_drafted  = dp.n_max > 0 ? std::min(n_drafted, dp.n_max) : n_drafted;
            depth[seq_id].n_verified = 0;
            if (service.owner >= 0) service.drafted(seq_id, depth[seq_id].n_drafted);
        }
        if (concurrent) {
            const int chosen = n_draft_max[members.front()];
            bool complete = params.n_min <= chosen;
            for (llama_seq_id seq : members) {
                complete = complete && depth[seq].n_drafted == chosen;
            }
            if (complete) {
                batch_accept_members = members;
                batch_accept.assign(members.size(), -1);
                batch_accept_depth = chosen;
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            service.invalidate();
            return;
        }

        // a round counts once its draft is verified once: a checkpoint replay verifies it twice, and another
        // drafter's round is not this head's
        auto & d = depth[seq_id];
        if (service.owner >= 0) {
            service.accept(seq_id, n_accepted, is_other);
        }
        const auto batch_it = std::find(batch_accept_members.begin(), batch_accept_members.end(), seq_id);
        if (batch_it != batch_accept_members.end()) {
            const size_t i = batch_it - batch_accept_members.begin();
            if (is_other || d.n_drafted != batch_accept_depth || d.n_verified != 1 || n_accepted > d.n_drafted || batch_accept[i] >= 0) {
                clear_batch_accept();
            } else {
                batch_accept[i] = n_accepted;
                if (std::all_of(batch_accept.begin(), batch_accept.end(), [](int n) { return n >= 0; })) {
                    batch_depth.n_drafted = batch_accept_depth;
                    batch_depth.observe(params.n_max, params.mtp_adaptive, batch_accept);
                    clear_batch_accept();
                }
            }
        }
        if (params.mtp_adaptive > 0.0f && !is_other && d.n_drafted > 0 && d.n_verified == 1) {
            const float prior = (params.n_max - d.low)*params.mtp_adaptive / (1.0f + (d.low - 1)*params.mtp_adaptive);
            const float cut = service.batch.empty() && service.owner == seq_id ? service.relative_cost(prior) : -1.0f;
            d.observe(params.n_max, params.mtp_adaptive, std::min<int32_t>(n_accepted, d.n_drafted), cut);
        }
        d.n_drafted  = 0;
        d.n_verified = 0;

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        if (i_h >= verify_h_keep || (!verify_device[seq_id] && (size_t) (i_h + 1) * n_embd > verify_h[seq_id].size())) {
            // past every row a verification can accept: keep no row rather than a wrong one
            SPC_WRN("seq_id %d: accepted row %d of a %d-row batch was not kept\n", (int) seq_id, i_h, n_rows);
            pending_pos[seq_id] = -1;
            pending_ref[seq_id] = 0;
            std::fill(pending_h[seq_id].begin(), pending_h[seq_id].end(), 0.0f);
            service.invalidate();
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        const int32_t bank_off = verify_bank[seq_id] * kept_bank_stride;
        pending_ref[seq_id] = verify_device[seq_id] ? llama_nextn_kept_row(params.ctx_tgt, seq_id, bank_off + i_h) : 0;
        if (!verify_device[seq_id]) {
            std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
        }
        pending_pos[seq_id] = verify_pos[seq_id] + i_h;
        if (deferred[seq_id].active) {
            deferred[seq_id].accepted = i_h;
        }
    }

    // the kept row and the position it is for, so a restored checkpoint pairs the token after it with the row the
    // generation it belongs to produced. A sequence with no kept row has no state, and an empty one clears it: a slot
    // whose cells are removed or replaced by another conversation's keeps a row that is no longer the one before
    // anything (position alone does not tell the two apart, h_before)
    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos[seq_id] < 0) {
            return false;
        }

        const llama_pos pos = pending_pos[seq_id];
        if (pending_ref[seq_id] && !llama_nextn_kept_get(params.ctx_tgt, pending_ref[seq_id], pending_h[seq_id].data())) {
            return false;
        }

        data.resize(sizeof(llama_pos) + (size_t) n_embd * sizeof(float));
        std::memcpy(data.data(),                     &pos,                       sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), pending_h[seq_id].data(), (size_t) n_embd * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        service.invalidate();
        invalidate_batch_accept(seq_id);
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (!data.empty() && data.size() != sizeof(llama_pos) + (size_t) n_embd * sizeof(float)) { return; }
        verify_h_rows[seq_id] = 0;
        verify_device[seq_id] = 0;
        draft_step0_valid[seq_id] = 0;
        deferred[seq_id].active = false;
        depth[seq_id].n_drafted = depth[seq_id].n_verified = 0;
        pending_ref[seq_id] = 0;
        if (data.empty()) {
            std::fill(pending_h[seq_id].begin(), pending_h[seq_id].end(), 0.0f);
            pending_pos[seq_id] = -1;
            return;
        }
        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos[seq_id] = pos;
        std::memcpy(pending_h[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd * sizeof(float));
        if (device_h && pos >= 0) {
            pending_ref[seq_id] = llama_nextn_kept_row(params.ctx_tgt, seq_id, 2 * kept_bank_stride);
            GGML_ASSERT(llama_nextn_kept_set(params.ctx_tgt, pending_ref[seq_id], pending_h[seq_id].data()));
        }
    }

    void end(llama_seq_id seq_id) override {
        service.invalidate();
        invalidate_batch_accept(seq_id);
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            generating[seq_id] = 0;
            depth[seq_id].reset(params.n_max, params.n_min);
            draft_step0_valid[seq_id] = 0;
            deferred[seq_id].active = false;
        }
    }

    // decode-only mode: keep the head's cells for this sequence under the window. Cells never exceed
    // the position span, so the span is a safe upper bound; the next batch and the tokens draft()
    // will add are reserved. Evicting the oldest half keeps the head warm while halving the churn.
    void evict_to_window(llama_seq_id seq_id, int32_t n_new) {
        auto * mem_dft = llama_get_memory(params.ctx_dft);
        const llama_pos p_min = llama_memory_seq_pos_min(mem_dft, seq_id);
        const llama_pos p_max = llama_memory_seq_pos_max(mem_dft, seq_id);
        if (p_min < 0 || p_max < 0) {
            return;
        }
        const int64_t span = (int64_t) p_max - p_min + 1;
        if (span + n_new + params.n_max + 1 > params.mtp_window) {
            const llama_pos keep_from = p_max - params.mtp_window / 2;
            llama_memory_seq_rm(mem_dft, seq_id, -1, keep_from);
        }
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

bool common_speculative_is_inkling2_dspark_gguf(const std::string & path, bool require_own_head) {
    if (path.empty()) {
        return false;
    }
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };
    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return false;
    }
    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return false;
    }
    if (std::string(gguf_get_val_str(gguf_ctx.get(), arch_id)) != "dflash") {
        return false;
    }
    const int64_t rank_id = gguf_find_key(gguf_ctx.get(), "dflash.dspark.markov_rank");
    if (rank_id < 0) {
        return false;
    }
    bool has_markov_w1 = false;
    bool has_tok_embd  = false;
    bool has_tok_norm  = false;
    bool has_output    = false;
    auto scan_tensors = [&](const gguf_context * ctx) {
        has_markov_w1 = has_markov_w1 || gguf_find_tensor(ctx, "markov_w1.weight") >= 0;
        if (require_own_head) {
            has_tok_embd = has_tok_embd || gguf_find_tensor(ctx, "token_embd.weight") >= 0;
            has_tok_norm = has_tok_norm || gguf_find_tensor(ctx, "token_embd_norm.weight") >= 0;
            has_output   = has_output   || gguf_find_tensor(ctx, "output.weight") >= 0;
        }
    };
    auto satisfied = [&]() {
        return has_markov_w1 && (!require_own_head || (has_tok_embd && has_tok_norm && has_output));
    };
    scan_tensors(gguf_ctx.get());
    if (satisfied()) {
        return true;
    }
    const int64_t split_count_id = gguf_find_key(gguf_ctx.get(), "split.count");
    if (split_count_id >= 0 && gguf_get_kv_type(gguf_ctx.get(), split_count_id) == GGUF_TYPE_UINT16) {
        const uint16_t n_split = gguf_get_val_u16(gguf_ctx.get(), split_count_id);
        uint16_t split_no = 0;
        const int64_t split_no_id = gguf_find_key(gguf_ctx.get(), "split.no");
        if (split_no_id >= 0 && gguf_get_kv_type(gguf_ctx.get(), split_no_id) == GGUF_TYPE_UINT16) {
            split_no = gguf_get_val_u16(gguf_ctx.get(), split_no_id);
        }
        if (n_split > 1) {
            std::vector<char> buf(path.size() + 32, 0);
            const int prefix_len = llama_split_prefix(buf.data(), buf.size(), path.c_str(), split_no, n_split);
            if (prefix_len > 0) {
                const std::string split_prefix(buf.data(), (size_t) prefix_len);
                for (uint16_t idx = 0; idx < n_split && !satisfied(); ++idx) {
                    if (idx == split_no) {
                        continue;
                    }
                    const int shard_len = llama_split_path(buf.data(), buf.size(), split_prefix.c_str(), idx, n_split);
                    if (shard_len <= 0) {
                        continue;
                    }
                    gguf_context_ptr shard_ctx(gguf_init_from_file(buf.data(), gguf_params));
                    if (shard_ctx) {
                        scan_tensors(shard_ctx.get());
                    }
                }
            }
        }
    }
    return satisfied();
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;
        if (params_spec.split_mode) {
            result.split_mode = *params_spec.split_mode;
            if (result.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
                // Target proportions describe its rank order, not the draft's.
                std::fill_n(result.tensor_split, llama_max_devices(), 0.0f);
            }
        } else {
            const auto count_devs = [](const std::vector<ggml_backend_dev_t> & devs) {
                return (size_t) std::count_if(devs.begin(), devs.end(),
                        [](ggml_backend_dev_t d) { return d != nullptr; });
            };
            const size_t n_spec_devs = count_devs(params_spec.devices);
            // Count only resolved draft devices; an explicit --spec-draft-device none ({nullptr}) yields 0.
            size_t n_draft_devs = 0;
            if (!result.devices.empty()) {
                n_draft_devs = count_devs(result.devices);
            } else {
                for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                    auto * dev = ggml_backend_dev_get(i);
                    if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                        ++n_draft_devs;
                    }
                }
            }
            const bool inkling_dspark = common_speculative_is_inkling2_dspark_gguf(params_spec.mparams.path, /*require_own_head=*/true);
            if (inkling_dspark && result.split_mode == LLAMA_SPLIT_MODE_TENSOR && n_draft_devs >= 2) {
                // Keep tensor split for multi-device Inkling 2 DSpark; target proportions do not apply to the draft.
                std::fill_n(result.tensor_split, llama_max_devices(), 0.0f);
            } else if (n_spec_devs == 1 || result.split_mode == LLAMA_SPLIT_MODE_TENSOR || result.split_mode == LLAMA_SPLIT_MODE_DATA) {
                result.split_mode = LLAMA_SPLIT_MODE_LAYER;
            }
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    // the draft's indexer cache (an MTP head's DSA keys) keeps the type -ctki names for the target's: result's copy

    // the draft reads each target batch (n_batch rows at most, one llama_decode) in steps of at most n_ubatch rows, and
    // its compute buffer is reserved for that step: an MTP head's catch-up holds an n_kv x n_ubatch attention mask
    // the target's own step: -ub 0 steps the whole batch (llama_context reads 0 as n_batch)
    const int32_t n_ubatch_tgt = params.n_ubatch > 0 ? params.n_ubatch : params.n_batch;
    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = std::min(n_ubatch_tgt, params_spec.n_ubatch);
    }

    // the K-cache mean-center bias is calibrated for the target model
    // (per-head/channel K layout); the draft model has a different K
    // geometry, so it must not inherit the bias
    result.kv_mean_center_path.clear();
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        // the block decode is non-causal and must fit one ubatch (llama_context::decode asserts it): the flag's step
        // never drops below every slot's block, up to the target's own step
        if (params_spec.n_ubatch > 0) {
            result.n_ubatch = std::max(result.n_ubatch, std::min(n_ubatch_tgt, result.n_outputs_max));
        }
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

// the MTP draft vocabulary (--spec-draft-mtp-vocab) applied to the model the head runs on; an empty path is the
// full vocabulary. False (logged) leaves no draft context: a vocabulary asked for is never silently dropped
static bool common_mtp_set_vocab(llama_model * model, const std::string & path) {
    if (path.empty()) {
        return true;
    }
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = f ? (std::streamoff) f.tellg() : -1;
    if (size <= 0 || size % (std::streamoff) sizeof(llama_token) != 0) {
        LOG_ERR("%s: the MTP draft vocabulary '%s' is not a non-empty file of int32 token ids\n", __func__, path.c_str());
        return false;
    }
    std::vector<llama_token> ids((size_t) size / sizeof(llama_token));
    f.seekg(0).read((char *) ids.data(), size);
    if (!f || !llama_model_set_draft_vocab(model, ids.data(), ids.size())) {
        LOG_ERR("%s: the MTP draft vocabulary '%s' could not be applied\n", __func__, path.c_str());
        return false;
    }
    return true;
}

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    if (!spec_mtp && !params.speculative.draft.mtp_vocab.empty()) {
        LOG_ERR("%s: --spec-draft-mtp-vocab is set but no draft-mtp speculative type is\n", __func__);
        return;
    }
    if (params.speculative.draft.mtp_swa > 0 && (!spec_mtp || params.speculative.draft.mtp_decode_only)) {
        LOG_ERR("%s: --spec-draft-mtp-swa needs the draft-mtp speculative type and excludes --spec-draft-mtp-decode-only\n", __func__);
        return;
    }

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);
    if (spec_mtp && params.speculative.draft.mtp_decode_only) {
        // decode-only MTP: the head keeps only the current turn, mtp_window cells per sequence
        cparams.n_ctx = (uint32_t) params.speculative.draft.mtp_window * (uint32_t) std::max(1, params.n_parallel);
        LOG_INF("%s: decode-only MTP draft context: %u cells (%d per sequence)\n", __func__, cparams.n_ctx, params.speculative.draft.mtp_window);
    }
    if (spec_mtp) {
        cparams.n_swa_mtp = (uint32_t) params.speculative.draft.mtp_swa;
    }

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    const bool explicit_draft_tp = params.speculative.draft.split_mode == LLAMA_SPLIT_MODE_TENSOR;
    const bool draft_tp = explicit_draft_tp || (has_draft && params.split_mode == LLAMA_SPLIT_MODE_TENSOR);
    size_t n_draft_devs = std::count_if(params.devices.begin(), params.devices.end(),
            [](ggml_backend_dev_t dev) { return dev != nullptr; });
    if (params.devices.empty()) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                ++n_draft_devs;
            }
        }
    }
    if (draft_tp && (!has_draft || n_draft_devs < 2)) {
        LOG_ERR("%s: --spec-draft-split-mode tensor requires a separate draft and at least two devices\n", __func__);
        return;
    }

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        char inkling_rank[32] = {};
        const bool inkling = llama_model_meta_val_str(model_dft, "dflash.dspark.markov_rank", inkling_rank, sizeof(inkling_rank)) >= 0;
        if (draft_tp && (!inkling || llama_model_dflash_variant(model_dft) != LLAMA_DFLASH_VARIANT_DSPARK)) {
            LOG_ERR("%s: --spec-draft-split-mode tensor is implemented only for Inkling 2 DSpark\n", __func__);
            pimpl->model.reset();
            return;
        }
        if (inkling) {
            if (!params.attn_mask_bits_explicit && !cparams.attn_mask_bits &&
                    cparams.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED) {
                auto dev_supports_bits = [](ggml_backend_dev_t dev) {
                    if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                        return true;
                    }
                    const char * reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
                    return reg != nullptr && strcmp(reg, "CUDA") == 0;
                };
                bool supported = params.n_gpu_layers == 0;
                if (!supported) {
                    if (!params.devices.empty()) {
                        supported = std::all_of(params.devices.begin(), params.devices.end(), dev_supports_bits);
                    } else {
                        supported = true;
                        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU && !dev_supports_bits(dev)) {
                                supported = false;
                                break;
                            }
                        }
                    }
                }
                if (supported) {
                    cparams.attn_mask_bits = true;
                }
            }
            const uint32_t n_seq = std::max(1, params.n_parallel);
            const uint32_t block_rows = 8u*n_seq;
            const uint32_t output_rows = std::clamp(params.speculative.draft.n_max, 1, 7) + 1;
            if (block_rows > cparams.n_batch) {
                LOG_ERR("%s: Inkling2 DSpark needs at least %u draft batch rows\n", __func__, block_rows);
                return;
            }
            cparams.n_ubatch = std::max(cparams.n_ubatch, block_rows);
            cparams.n_outputs_max = output_rows*n_seq;
            cparams.n_outputs_max_per_seq = output_rows;
        }

        if (spec_mtp && !common_mtp_set_vocab(model_dft, params.speculative.draft.mtp_vocab)) {
            return;
        }

        llama_context * ctx_dft = nullptr;
        {
            common_scoped_env_defaults draft_env_defaults;
            if (inkling) {
                draft_env_defaults.apply_inkling2_serving_defaults(/*enable_rotated_experts=*/false);
            }
            ctx_dft = llama_init_from_model(model_dft, cparams);
        }
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        if (!common_mtp_set_vocab(model_tgt, params.speculative.draft.mtp_vocab)) {
            return;
        }

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

int32_t common_speculative_draft_limit(
        const llama_context * ctx_tgt, int32_t n_generating, int32_t n_room, int32_t n_remaining, int32_t n_per_seq) {
    int32_t n_max = std::min(n_room, n_per_seq);
    // A target that keeps each sequence's rollback rows in one ubatch takes as many rows from every sequence of a
    // ubatch, so a sequence verifying with others whose draft its output limit shortened (or, one token from the
    // limit, left out) split their verification into a pass per sequence: at 36 sessions on four PCIe cards, about
    // 4.2 s for a round that takes 0.12 s, in most sessions' last round. It drafts what the others draft instead,
    // and the tokens past its limit are verified and rolled back as rejected (common_speculative_sample_and_accept).
    const bool verifies_with_others = n_generating > 1 && ctx_tgt != nullptr && llama_n_rs_seq(ctx_tgt) > 0;
    if (n_remaining > 0 && !verifies_with_others) {
        n_max = std::min(n_max, n_remaining - 1);
    }
    return n_max;
}

size_t common_speculative_n_check(size_t n_draft, int32_t n_remaining) {
    return n_remaining > 0 ? std::min(n_draft, (size_t) n_remaining - 1) : n_draft;
}

std::vector<llama_token> common_speculative_sample_and_accept(
        common_sampler * smpl, llama_context * ctx_tgt, const std::vector<int> & idxs, const llama_tokens & draft,
        int32_t n_remaining, const std::function<void(size_t, llama_token)> & on_sample) {
    // A sequence verifying with others drafts past its output limit (common_speculative_draft_limit). It checks at most
    // n_remaining - 1 of its draft tokens, so with the target's own next token it keeps at most n_remaining: the rows
    // past them roll back as rejected ones, and its cache ends where it would had it never drafted them. Kept, they
    // left the cache a token or two past the request's end, and on four PCIe cards at 36 sessions half the next
    // requests restored a checkpoint 20 tokens back (about 4.8 s each) instead of reusing the cache to the last token.
    const size_t n_check = common_speculative_n_check(draft.size(), n_remaining);
    if (n_check == draft.size()) {
        return common_sampler_sample_and_accept_n(smpl, ctx_tgt, idxs, draft, false, on_sample);
    }
    const std::vector<int> idxs_checked(idxs.begin(), idxs.begin() + n_check + 1);
    const llama_tokens     draft_checked(draft.begin(), draft.begin() + n_check);
    return common_sampler_sample_and_accept_n(smpl, ctx_tgt, idxs_checked, draft_checked, false, on_sample);
}

std::vector<llama_token> common_speculative_sample_and_accept_rejection(
        common_sampler * smpl, llama_context * ctx_tgt, const std::vector<int> & idxs, const llama_tokens & draft,
        const std::vector<std::vector<llama_token_data>> & draft_q, int32_t n_remaining) {
    const size_t n_check = common_speculative_n_check(draft.size(), n_remaining);
    if (n_check == draft.size()) {
        return common_sampler_sample_and_accept_n_rejection(smpl, ctx_tgt, idxs, draft, draft_q);
    }
    const std::vector<int>                           idxs_checked(idxs.begin(), idxs.begin() + n_check + 1);
    const llama_tokens                               draft_checked(draft.begin(), draft.begin() + n_check);
    const std::vector<std::vector<llama_token_data>> q_checked(draft_q.begin(), draft_q.begin() + n_check);
    return common_sampler_sample_and_accept_n_rejection(smpl, ctx_tgt, idxs_checked, draft_checked, q_checked);
}

void common_speculative_sample_and_accept_rows(
        const llama_vocab * vocab, common_speculative_verify & seq, bool token_only,
        const std::function<void(size_t, llama_token)> & on_sample) {
    const size_t n_check = common_speculative_n_check(seq.draft->size(), seq.n_remaining);
    GGML_ASSERT(seq.rows.size() >= n_check + 1 && "a sequence needs one row more than it checks");
    if (n_check == seq.draft->size()) {
        seq.accepted = seq.draft_q ?
            common_sampler_sample_and_accept_n_rejection(seq.smpl, vocab, seq.rows.data(), *seq.draft, *seq.draft_q, false, token_only, on_sample) :
            common_sampler_sample_and_accept_n(seq.smpl, vocab, seq.rows.data(), *seq.draft, false, on_sample, token_only);
        return;
    }

    const llama_tokens draft(seq.draft->begin(), seq.draft->begin() + n_check);
    if (seq.draft_q) {
        const std::vector<std::vector<llama_token_data>> draft_q(seq.draft_q->begin(), seq.draft_q->begin() + n_check);
        seq.accepted = common_sampler_sample_and_accept_n_rejection(seq.smpl, vocab, seq.rows.data(), draft, draft_q, false, token_only, on_sample);
    } else {
        seq.accepted = common_sampler_sample_and_accept_n(seq.smpl, vocab, seq.rows.data(), draft, false, on_sample, token_only);
    }
}

void common_speculative_sample_and_accept_batch(
        const llama_vocab * vocab, std::vector<common_speculative_verify> & seqs, int n_threads) {
    // A sequence is one job: its rows are sampled in order. A thread takes the next sequence nobody holds, since one
    // sequence's draft may end at its first row and another's run to its last.
    std::atomic<size_t> next{0};
    const auto work = [&]() {
        for (size_t i = next.fetch_add(1); i < seqs.size(); i = next.fetch_add(1)) {
            auto & seq = seqs[i];
            try {
                common_speculative_sample_and_accept_rows(vocab, seq, true);
            } catch (...) {
                seq.error = std::current_exception();
            }
        }
    };

    const int n_active = seqs.empty() ? 1 : (int) std::min(seqs.size(), (size_t) std::max(n_threads, 1));
    common_parallel_for(n_active, [&](int) { work(); });
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 13);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                switch (llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft))) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                if (config.params.draft.dspark_adaptive && type_model != COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) {
                    throw std::runtime_error("--spec-draft-dspark-adaptive requires a DSpark draft model");
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (params.draft.chain_p_min > 0.0f) {
        for (const auto & impl : impls) {
            if (impl->type != COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE &&
                impl->type != COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3 &&
                impl->type != COMMON_SPECULATIVE_TYPE_DRAFT_MTP) {
                SPC_WRN("--spec-draft-chain-p-min %.2f has no effect on '%s': the chain cutoff applies to draft-simple, draft-eagle3 and draft-mtp only\n",
                        params.draft.chain_p_min, common_speculative_type_to_str(impl->type).c_str());
            }
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
    });

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

void common_speculative_end(common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->end(seq_id);
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

bool common_speculative_flush(common_speculative * spec) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->flush();
    }

    return result;
}

bool common_speculative_keep_draft_step0(const common_speculative * spec, llama_seq_id seq_id, llama_pos pos0) {
    if (spec == nullptr) {
        return false;
    }

    for (const auto & impl : spec->impls) {
        if (impl->keep_draft_step0(seq_id, pos0)) {
            return true;
        }
    }

    return false;
}

bool common_speculative_dspark_adaptive(const common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (const auto & impl : spec->impls) {
        if (impl->is_dspark_adaptive()) {
            return true;
        }
    }

    return false;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->settle(SPEC_SETTLE_DRAFT);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(dp.n_max);
                        }
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        impl->settle(SPEC_SETTLE_STATE_GET);
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->settle(SPEC_SETTLE_STATE_SET);
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}
