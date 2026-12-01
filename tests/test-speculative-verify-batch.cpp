// Sequences that verify their drafts side by side keep the tokens each keeps alone.

#include "common.h"
#include "llama.h"
#include "llama-cpp.h"
#include "sampling.h"
#include "speculative.h"

#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <tuple>
#include <vector>

static const llama_model * g_model   = nullptr;
static const llama_vocab * g_vocab   = nullptr;
static int32_t             g_n_vocab = 0;

// a sequence about to verify its draft: its sampler, its draft and the logits of its rows (the row of the token before
// the draft, then one row per draft token)
struct sequence {
    common_sampler_ptr                      smpl;
    llama_tokens                            draft;
    std::vector<const std::vector<float> *> rows;
    int32_t                                 n_remaining = -1;
};

// the sampling the Inkling 2 launcher serves with: the whole vocabulary at temperature 1
static common_sampler_ptr sampler(uint32_t seed) {
    common_params_sampling params;
    params.seed  = seed;
    params.temp  = 1.0f;
    params.top_k = 0;
    params.top_p = 1.0f;
    params.min_p = 0.0f;
    return common_sampler_ptr(common_sampler_init(g_model, params));
}

static llama_sampling_row row_of(const std::vector<float> & logits) {
    llama_sampling_row row = {};
    row.token  = LLAMA_TOKEN_NULL;
    row.logits = logits.data();
    return row;
}

// the tokens every sequence keeps, verified in one call on n_threads threads
static std::vector<llama_tokens> verify(std::vector<sequence> & seqs, int n_threads) {
    std::vector<common_speculative_verify> jobs(seqs.size());
    for (size_t i = 0; i < seqs.size(); ++i) {
        jobs[i].smpl        = seqs[i].smpl.get();
        jobs[i].draft       = &seqs[i].draft;
        jobs[i].n_remaining = seqs[i].n_remaining;
        for (const auto * logits : seqs[i].rows) {
            jobs[i].rows.push_back(row_of(*logits));
        }
    }
    common_speculative_sample_and_accept_batch(g_vocab, jobs, n_threads);

    std::vector<llama_tokens> kept;
    for (auto & job : jobs) {
        assert(!job.error);
        kept.push_back(std::move(job.accepted));
    }
    return kept;
}

// a row the target draws one token from, whatever its seed
static std::vector<float> only(llama_token token) {
    std::vector<float> logits(g_n_vocab, -1000.0f);
    logits[token] = 0.0f;
    return logits;
}

static void test_what_a_sequence_keeps() {
    const llama_token a = 1000, b = 2000, c = 3000, d = 4000, x = 5000;
    const llama_token end = llama_vocab_eos(g_vocab);
    assert(llama_vocab_is_eog(g_vocab, end));

    const auto row_a = only(a), row_b = only(b), row_c = only(c), row_d = only(d), row_x = only(x), row_end = only(end);

    std::vector<sequence> seqs(5);
    // the target agrees with the whole draft: the draft, then the target's next token
    seqs[0].draft = {a, b, c};
    seqs[0].rows  = {&row_a, &row_b, &row_c, &row_d};
    // the target departs at the second token: its own token ends what is kept
    seqs[1].draft = {a, b, c};
    seqs[1].rows  = {&row_a, &row_x, &row_c, &row_d};
    // an end token is the last one, even where the draft goes on and the target agrees with it
    seqs[2].draft = {a, end, c};
    seqs[2].rows  = {&row_a, &row_end, &row_c, &row_d};
    // a request with two tokens left to emit keeps two
    seqs[3].draft       = {a, b, c};
    seqs[3].rows        = {&row_a, &row_b, &row_c, &row_d};
    seqs[3].n_remaining = 2;
    // no draft: the target's next token
    seqs[4].rows = {&row_a};
    for (size_t i = 0; i < seqs.size(); ++i) {
        seqs[i].smpl = sampler(7 + i);
    }

    const auto kept = verify(seqs, 4);
    assert(kept[0] == llama_tokens({a, b, c, d}));
    assert(kept[1] == llama_tokens({a, x}));
    assert(kept[2] == llama_tokens({a, end}));
    assert(kept[3] == llama_tokens({a, b}));
    assert(kept[4] == llama_tokens({a}));
    // each sampler has accepted what its sequence kept, and nothing after it
    for (size_t i = 0; i < seqs.size(); ++i) {
        assert(common_sampler_last(seqs[i].smpl.get()) == kept[i].back());
    }

    // Device verdicts have already drawn from p - q. Do not verify a second time from a one-token row.
    {
        auto smpl = sampler(17);
        const llama_tokens draft = { a, b, c };
        const std::vector<std::vector<llama_token_data>> q = { {{a, 0, 1}}, {{b, 0, 1}}, {{c, 0, 1}} };
        common_speculative_verify seq;
        seq.smpl = smpl.get();
        seq.draft = &draft;
        seq.draft_q = &q;
        for (llama_token t : { a, x, c, d }) {
            llama_sampling_row row = {};
            row.token = t;
            row.rejection_decided = t != d;
            seq.rows.push_back(row);
        }
        common_speculative_sample_and_accept_rows(g_vocab, seq, true);
        assert(seq.accepted == llama_tokens({a, x}));
        assert(common_sampler_last(smpl.get()) == x);
    }

    // An enabled EOG is a proposal like any other, and its acceptance is the last emitted token.
    {
        auto smpl = sampler(97);
        const llama_tokens draft = {end};
        const std::vector<std::vector<llama_token_data>> q = {{{end, 0, 0.5f}, {a, 0, 0.5f}}};
        auto logits = row_end;
        logits[a] = logits[end];
        common_speculative_verify seq;
        seq.smpl = smpl.get();
        seq.draft = &draft;
        seq.draft_q = &q;
        seq.rows = {row_of(logits), row_of(row_x)};
        size_t callbacks = 0;
        common_speculative_sample_and_accept_rows(g_vocab, seq, false, [&](size_t i, llama_token tok) {
            assert(i == 0 && tok == end);
            const auto * p = common_sampler_get_candidates(seq.smpl, true);
            assert(p->size >= 2 && p->data[0].p == 0.5f && p->data[1].p == 0.5f);
            ++callbacks;
        });
        assert(seq.accepted == llama_tokens({end}) && callbacks == 1);
    }

    // by rejection too, no more than the request may still emit: a draft proposed with certainty the target agrees with
    for (const int32_t n_remaining : {2, 1, -1}) {
        const llama_tokens draft = {a, b, c};
        std::vector<std::vector<llama_token_data>> q;
        for (const auto t : draft) {
            q.push_back({ { t, 0.0f, 1.0f } });
        }
        auto smpl = sampler(17);
        common_speculative_verify job;
        job.smpl        = smpl.get();
        job.draft       = &draft;
        job.draft_q     = &q;
        job.n_remaining = n_remaining;
        for (const auto * logits : {&row_a, &row_b, &row_c, &row_d}) {
            job.rows.push_back(row_of(*logits));
        }
        std::vector<common_speculative_verify> jobs = { job };
        common_speculative_sample_and_accept_batch(g_vocab, jobs, 1);
        assert(!jobs[0].error);
        assert(jobs[0].accepted == (n_remaining == 2 ? llama_tokens({a, b}) : n_remaining == 1 ? llama_tokens({a}) : llama_tokens({a, b, c, d})));
    }
}

static common_params_sampling greedy_params() {
    common_params_sampling params;
    params.seed = 19;
    params.temp = 0.0f;
    params.top_k = 0;
    params.top_p = 1.0f;
    params.min_p = 0.0f;
    return params;
}

struct compact_row {
    std::vector<llama_token> ids;
    std::vector<float> logits;

    llama_sampling_row view() const {
        llama_sampling_row row = {};
        row.token = LLAMA_TOKEN_NULL;
        row.greedy_candidates = true;
        row.candidates = ids.data();
        row.sampled_logits = logits.data();
        row.n_candidates = row.n_sampled_logits = ids.size();
        return row;
    }
};

static void test_compact_greedy_verify() {
    const llama_token a = 1000, b = g_n_vocab/2 - 1, c = 3000, d = 4000, ban = 23;
    const llama_token end = llama_vocab_eos(g_vocab);
    const llama_token other = b + 1;
    auto ra = only(a), rb = only(b), rc = only(c), rd = only(d), re = only(end);
    rb[other] = rb[b];
    for (bool filtered : {false, true}) {
        auto params = greedy_params();
        if (filtered) {
            params.top_k = 40;
            params.top_p = 0.95f;
            params.min_p = 0.05f;
            params.logit_bias = {{ban, -INFINITY}, {ban, -INFINITY}};
        }
        ra[ban] = filtered ? 1.0f : -1000.0f;
        rb[ban] = ra[ban];
        rc[ban] = ra[ban];
        rd[ban] = ra[ban];
        re[ban] = ra[ban];
        const compact_row ca = filtered ? compact_row{{ban, a}, {1.0f, 0.0f}} : compact_row{{a}, {0.0f}};
        const compact_row cb = filtered ? compact_row{{ban, b}, {1.0f, 0.0f}} : compact_row{{b}, {0.0f}};
        const compact_row cc = filtered ? compact_row{{ban, c}, {1.0f, 0.0f}} : compact_row{{c}, {0.0f}};
        const compact_row cd = filtered ? compact_row{{ban, d}, {1.0f, 0.0f}} : compact_row{{d}, {0.0f}};
        const compact_row ce = filtered ? compact_row{{ban, end}, {1.0f, 0.0f}} : compact_row{{end}, {0.0f}};
        const llama_tokens draft = {a, b, c}, eog_draft = {a, end, c}, mismatch = {c, b, c};
        for (const auto & tc : std::vector<std::tuple<const llama_tokens *, int, llama_tokens>>{
                {&draft, -1, {a, b, c, d}}, {&eog_draft, -1, {a, end}},
                {&draft, 1, {a}}, {&draft, 2, {a, b}}, {&mismatch, -1, {a}}}) {
            const auto & [proposed, remaining, expected] = tc;
            const bool eog = proposed == &eog_draft;
            common_sampler_ptr whole(common_sampler_init(g_model, params));
            common_sampler_ptr cut(common_sampler_clone(whole.get()));
            common_sampler_ptr checkpoint(common_sampler_clone(cut.get()));
            assert(common_sampler_n_greedy_candidates(cut.get()) == (filtered ? 2 : 1));

            std::vector<common_speculative_verify> jobs(2);
            jobs[0].smpl = whole.get();
            jobs[1].smpl = cut.get();
            for (auto & job : jobs) {
                job.draft = proposed;
                job.n_remaining = remaining;
            }
            jobs[0].rows = {row_of(ra), row_of(eog ? re : rb), row_of(rc), row_of(rd)};
            jobs[1].rows = {ca.view(), (eog ? ce : cb).view(), cc.view(), cd.view()};
            jobs[1].rows.resize(common_speculative_n_check(proposed->size(), remaining) + 1);
            common_speculative_sample_and_accept_batch(g_vocab, jobs, 2);
            for (const auto & job : jobs) {
                assert(!job.error && job.accepted == expected);
                assert(common_sampler_last(job.smpl) == expected.back());
            }
            assert(common_sampler_next_seed(whole.get()) == common_sampler_next_seed(cut.get()));

            common_sampler_copy(checkpoint.get(), cut.get());
            common_speculative_sample_and_accept_batch(g_vocab, jobs, 2);
            assert(!jobs[1].error && jobs[1].accepted == expected);
            assert(common_sampler_last(cut.get()) == expected.back());
            assert(common_sampler_next_seed(cut.get()) == common_sampler_next_seed(checkpoint.get()));
        }
    }

    auto params = greedy_params();
    params.grammar = {COMMON_GRAMMAR_TYPE_TOOL_CALLS, "root ::= .+"};
    params.grammar_lazy = true;
    params.grammar_triggers = {{COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN, "", a}};
    common_sampler_ptr lazy(common_sampler_init(g_model, params));
    const compact_row trigger{{a}, {0.0f}}, next{{b}, {0.0f}};
    const llama_sampling_row rows[] = {trigger.view(), next.view()};
    assert(common_sampler_backend_passive(lazy.get()));
    assert(common_sampler_sample_and_accept_n(lazy.get(), g_vocab, rows, {a}) == llama_tokens{a});
    assert(!common_sampler_backend_passive(lazy.get()));
}

static void test_compact_nonfinite_greedy() {
    auto params = greedy_params();
    params.top_p = 0.95f;
    common_sampler_ptr smpl(common_sampler_init(g_model, params));
    assert(common_sampler_n_greedy_candidates(smpl.get()) == 1);
    const compact_row sticky{{0}, {NAN}}, skip{{5, 7}, {NAN, 3.0f}}, all_inf{{0}, {-INFINITY}};
    assert(common_sampler_sample(smpl.get(), g_vocab, sticky.view()) == 0);
    assert(common_sampler_sample(smpl.get(), g_vocab, skip.view()) == 7);
    assert(common_sampler_sample(smpl.get(), g_vocab, all_inf.view()) == 0);
}

static void test_compact_refuses_other_samplers() {
    const auto row = only(1000);
    for (auto configure : std::vector<void (*)(common_params_sampling &)>{
            [](auto & p) { p.penalty_repeat = 1.1f; },
            [](auto & p) { p.logit_bias = {{5000, 1.0f}}; }}) {
        auto params = greedy_params();
        configure(params);
        common_sampler_ptr smpl(common_sampler_init(g_model, params));
        assert(common_sampler_n_greedy_candidates(smpl.get()) == 0);
        assert(common_sampler_greedy_adjusted_max(smpl.get()) >= 0);
    }
    for (auto configure : std::vector<void (*)(common_params_sampling &)>{
            [](auto & p) { p.typ_p = 0.95f; },
            [](auto & p) { p.xtc_probability = 0.5f; },
            [](auto & p) { p.dry_multiplier = 0.5f; },
            [](auto & p) { p.top_n_sigma = 1.0f; },
            [](auto & p) { p.mirostat = 2; },
            [](auto & p) { p.n_probs = 1; },
            [](auto & p) { p.temp = 0.5f; }}) {
        auto params = greedy_params();
        configure(params);
        common_sampler_ptr smpl(common_sampler_init(g_model, params));
        assert(common_sampler_n_greedy_candidates(smpl.get()) == 0);
        assert(common_sampler_greedy_adjusted_max(smpl.get()) == -1);
        assert(common_sampler_sample(smpl.get(), g_vocab, row_of(row)) == 1000);
    }
    // a penalty after a filter changes only the tokens the filter kept: not the argmax of adjusted logits
    auto params = greedy_params();
    params.penalty_repeat = 1.1f;
    params.top_k = 40;
    params.samplers = {COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_PENALTIES, COMMON_SAMPLER_TYPE_TEMPERATURE};
    common_sampler_ptr late(common_sampler_init(g_model, params));
    assert(common_sampler_greedy_adjusted_max(late.get()) == -1);
}

// What get_candidates_ith gives for a skip row (ggml_top_k_candidates_sample with skip_ids): each of 4 vocab parts'
// best token outside the list, greedy order (first NaN only at token 0), then the raw logit of every listed ID.
static compact_row skip_row(const std::vector<float> & logits, const std::vector<llama_token> & skip) {
    constexpr int parts = 4;
    const int32_t shard = (g_n_vocab + parts - 1)/parts;
    std::vector<bool> listed(g_n_vocab);
    for (const auto id : skip) {
        listed[id] = true;
    }
    compact_row row;
    for (int p = 0; p < parts; ++p) {
        int32_t best = -1;
        for (int32_t t = p*shard; t < std::min(g_n_vocab, (p + 1)*shard); ++t) {
            if (listed[t] || (std::isnan(logits[t]) && t != 0)) {
                continue;
            }
            if (best < 0 || logits[t] > logits[best]) {
                best = t;
            }
        }
        if (best >= 0) {
            row.ids.push_back(best);
            row.logits.push_back(logits[best]);
        }
    }
    for (const auto id : skip) {
        row.ids.push_back(id);
        row.logits.push_back(logits[id]);
    }
    return row;
}

// The list the server gives a slot before a decode (set_greedy_skip_lists): token 0, the IDs its chain changes, and
// the draft.
static std::vector<llama_token> skip_list(const common_sampler * smpl, const llama_tokens & draft) {
    std::vector<llama_token> ids(1, 0);
    common_sampler_greedy_adjusted(smpl, ids);
    ids.insert(ids.end(), draft.begin(), draft.end());
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    assert((int32_t) ids.size() <= common_sampler_greedy_adjusted_max(smpl) + 1 + (int32_t) draft.size());
    return ids;
}

// Skip rows verify a draft as whole rows do, for penalized and biased greedy chains: the same tokens kept, the same
// sampler after, and the same again after a checkpoint restore.
static void test_compact_skip_verify() {
    const llama_token end = llama_vocab_eos(g_vocab);
    std::vector<void (*)(common_params_sampling &)> chains = {
        [](auto & p) { p.logit_bias = {{23, -INFINITY}, {77, -INFINITY}}; },
        [](auto & p) { p.logit_bias = {{501, 5.0f}, {502, -3.0f}, {501, 0.25f}}; },
        [](auto & p) { p.penalty_repeat = 1.1f; p.penalty_last_n = 256; },
        [](auto & p) { p.penalty_repeat = 0.9f; p.penalty_freq = -0.5f; p.penalty_last_n = 64; },
        // scripts/glm53/rate.py over the default chain
        [](auto & p) { p.penalty_repeat = 1.1f; p.penalty_last_n = 256; p.top_k = 40; p.top_p = 0.95f; p.min_p = 0.05f; },
        [](auto & p) { p.penalty_repeat = 1.1f; p.penalty_last_n = 256; p.logit_bias = {{503, 2.0f}}; p.top_k = 40; },
    };
    std::mt19937 rng(4242);
    std::uniform_int_distribution<int32_t> any_token(1, g_n_vocab - 1);
    std::uniform_int_distribution<int32_t> recent(1000, 1063);
    std::normal_distribution<float> noise(0.0f, 1.0f);
    size_t n_rows = 0, n_kept = 0, max_list = 0;
    for (size_t c = 0; c < chains.size(); ++c) {
        auto params = greedy_params();
        chains[c](params);
        common_sampler_ptr base(common_sampler_init(g_model, params));
        // a whole row of a chain cut to its largest logits first never selects a NaN, token 0's included; a row of
        // every token's through a top-k has no fixed answer for one
        const bool cut_first = common_sampler_n_candidates(base.get()) > 0;
        const bool nan_ok    = cut_first || params.top_k <= 0;
        assert(common_sampler_greedy_adjusted_max(base.get()) >= 0);
        // a history the window holds, each token several times, so the penalties change the winners below
        llama_tokens history;
        for (int i = 0; i < 300; ++i) {
            history.push_back(recent(rng));
            common_sampler_accept(base.get(), history.back(), true);
        }
        for (int trial = 0; trial < 24; ++trial) {
            // rows whose largest raw logits are recent tokens, an unpenalized rival tied with a penalized one after
            // the penalty, and a few ties and NaNs
            std::vector<std::vector<float>> rows(8, std::vector<float>(g_n_vocab));
            for (auto & row : rows) {
                for (auto & v : row) {
                    v = noise(rng);
                }
                for (int k = 0; k < 6; ++k) {
                    row[recent(rng)] = 6.0f + noise(rng);
                }
                const llama_token h = history[history.size() - 1 - (rng() % 50)];
                row[h] = 9.0f;
                row[any_token(rng)] = 9.0f/1.1f;
                row[any_token(rng)] = 9.0f/1.1f;
                row[501] = row[502] = row[503] = 4.0f;
                row[any_token(rng)] = row[any_token(rng)] = 8.5f;
                if (nan_ok && trial % 4 == 1) {
                    row[any_token(rng)] = NAN;
                }
                if (cut_first && trial % 8 == 5) {
                    row[0] = NAN;
                }
                // fewer numbers than the cut keeps: NaN everywhere but the strongest tokens
                if (cut_first && trial % 12 == 7) {
                    for (auto & v : row) {
                        v = v > 5.0f ? v : NAN;
                    }
                }
                if (trial % 8 == 3) {
                    row[0] = row[h];
                }
            }
            // the draft the whole rows accept, then cut by a mismatch, an EOG, or the output limit
            common_sampler_ptr probe(common_sampler_clone(base.get()));
            llama_tokens draft;
            for (int i = 0; i < 7; ++i) {
                draft.push_back(common_sampler_sample(probe.get(), g_vocab, row_of(rows[i])));
                common_sampler_accept(probe.get(), draft.back(), true);
            }
            const int kind = trial % 6;
            int32_t n_remaining = -1;
            if (kind == 1) {
                draft[rng() % 7] = any_token(rng);
            } else if (kind == 2) {
                draft[3] = end;
                rows[3][end] = 50.0f;
            } else if (kind == 3) {
                n_remaining = 1 + trial % 2;
            } else if (kind == 4) {
                draft.resize(1 + rng() % 7);
            }

            common_sampler_ptr whole(common_sampler_clone(base.get()));
            common_sampler_ptr cut(common_sampler_clone(base.get()));
            common_sampler_ptr checkpoint(common_sampler_clone(base.get()));
            const auto skip = skip_list(cut.get(), draft);
            max_list = std::max(max_list, skip.size());
            std::vector<compact_row> compact;
            for (size_t i = 0; i <= draft.size(); ++i) {
                compact.push_back(skip_row(rows[i], skip));
            }

            std::vector<common_speculative_verify> jobs(2);
            jobs[0].smpl = whole.get();
            jobs[1].smpl = cut.get();
            for (auto & job : jobs) {
                job.draft = &draft;
                job.n_remaining = n_remaining;
            }
            const size_t n_check = common_speculative_n_check(draft.size(), n_remaining);
            for (size_t i = 0; i <= n_check; ++i) {
                jobs[0].rows.push_back(row_of(rows[i]));
                jobs[1].rows.push_back(compact[i].view());
            }
            common_speculative_sample_and_accept_batch(g_vocab, jobs, 2);
            assert(!jobs[0].error && !jobs[1].error);
            if (jobs[0].accepted != jobs[1].accepted) {
                fprintf(stderr, "FAIL skip verify chain=%zu trial=%d kept %zu vs %zu\n", c, trial,
                        jobs[0].accepted.size(), jobs[1].accepted.size());
                assert(false);
            }
            assert(common_sampler_last(whole.get()) == common_sampler_last(cut.get()));
            const llama_tokens kept = jobs[1].accepted;
            n_rows += n_check + 1;
            n_kept += jobs[1].accepted.size();

            // the samplers after verify agree on a fresh row, penalties included
            const auto & fresh = rows[7];
            const auto fresh_skip = skip_list(cut.get(), {});
            assert(common_sampler_sample(whole.get(), g_vocab, row_of(fresh)) ==
                   common_sampler_sample(cut.get(), g_vocab, skip_row(fresh, fresh_skip).view()));

            // rollback: the restored sampler verifies the same rows to the same tokens
            common_sampler_copy(checkpoint.get(), cut.get());
            jobs.resize(1);
            jobs[0] = {};
            jobs[0].smpl = cut.get();
            jobs[0].draft = &draft;
            jobs[0].n_remaining = n_remaining;
            for (size_t i = 0; i <= n_check; ++i) {
                jobs[0].rows.push_back(compact[i].view());
            }
            common_speculative_sample_and_accept_batch(g_vocab, jobs, 1);
            assert(!jobs[0].error && jobs[0].accepted == kept);
            assert(common_sampler_last(cut.get()) == kept.back());
        }
    }
    printf("skip verify: %zu rows, %zu tokens kept, longest list %zu\n", n_rows, n_kept, max_list);
}

// rows a drafter guesses right six times in ten: logits of unit noise, and one token holding 0.6 of the probability
struct guessable_rows {
    std::vector<std::vector<float>> logits;
    std::vector<llama_token>        guess;

    guessable_rows(size_t n, std::mt19937 & rng) {
        std::normal_distribution<float>        noise(0.0f, 1.0f);
        std::uniform_int_distribution<int32_t> any_token(0, g_n_vocab - 1);
        for (size_t r = 0; r < n; ++r) {
            std::vector<float> row(g_n_vocab);
            const llama_token  top  = any_token(rng);
            double             rest = 0.0;
            for (int32_t t = 0; t < g_n_vocab; ++t) {
                row[t] = noise(rng);
                rest  += t == top ? 0.0 : std::exp((double) row[t]);
            }
            row[top] = (float) std::log(1.5 * rest);
            logits.push_back(std::move(row));
            guess.push_back(top);
        }
    }
};

// 23 sessions as a server step holds them: drafts of 1 to 7 tokens, each on its own seed, some near their output limit
static std::vector<sequence> sessions(const guessable_rows & pool) {
    std::mt19937                          rng(23);
    std::uniform_int_distribution<size_t> any_row(0, pool.logits.size() - 1);
    std::vector<sequence> seqs(23);
    for (size_t s = 0; s < seqs.size(); ++s) {
        auto & seq = seqs[s];
        seq.smpl = sampler(100 + s);
        const size_t n_draft = 1 + s % 7;
        for (size_t i = 0; i <= n_draft; ++i) {
            const size_t r = any_row(rng);
            seq.rows.push_back(&pool.logits[r]);
            if (i < n_draft) {
                seq.draft.push_back(pool.guess[r]);
            }
        }
        seq.n_remaining = s % 5 == 4 ? 2 + (int32_t) (s % 3) : -1;
    }
    return seqs;
}

// the token each sampler draws next from one more row: equal draws mean the samplers were left in equal states
static llama_tokens next_tokens(std::vector<sequence> & seqs, const std::vector<float> & logits) {
    llama_tokens next;
    for (auto & seq : seqs) {
        next.push_back(common_sampler_sample(seq.smpl.get(), g_vocab, row_of(logits)));
    }
    return next;
}

static void test_side_by_side_keeps_what_each_keeps_alone() {
    std::mt19937         rng(1234);
    const guessable_rows pool(12, rng);

    // each session verified in a call of its own
    std::vector<llama_tokens> alone;
    llama_tokens              alone_next;
    {
        auto seqs = sessions(pool);
        for (auto & seq : seqs) {
            std::vector<sequence> one;
            one.push_back(std::move(seq));
            alone.push_back(verify(one, 1)[0]);
            alone_next.push_back(next_tokens(one, pool.logits[0])[0]);
        }
    }

    // the drafts are worth verifying: some session keeps draft tokens, and some session's draft is cut
    bool kept_draft = false, cut = false;
    {
        const auto seqs = sessions(pool);
        for (size_t s = 0; s < seqs.size(); ++s) {
            kept_draft = kept_draft || alone[s].size() > 1;
            cut        = cut || (seqs[s].n_remaining < 0 && alone[s].size() <= seqs[s].draft.size());
        }
    }
    assert(kept_draft && cut);

    for (const int n_threads : {1, 2, 4, 16, 64}) {
        auto seqs = sessions(pool);
        const auto kept = verify(seqs, n_threads);
        assert(kept == alone);
        assert(next_tokens(seqs, pool.logits[0]) == alone_next);
    }
}

// a draft distribution over the k largest logits of a row at temperature 1, and a token drawn from it
static std::vector<llama_token_data> top_k_q(const std::vector<float> & logits, size_t k) {
    std::vector<llama_token_data> q;
    for (int32_t t = 0; t < g_n_vocab; ++t) {
        q.push_back({ t, logits[t], 0.0f });
    }
    std::partial_sort(q.begin(), q.begin() + k, q.end(),
            [](const llama_token_data & a, const llama_token_data & b) { return a.logit > b.logit; });
    q.resize(k);
    double sum = 0.0;
    for (const auto & c : q) {
        sum += std::exp((double) c.logit - q[0].logit);
    }
    for (auto & c : q) {
        c.p = (float) (std::exp((double) c.logit - q[0].logit)/sum);
    }
    return q;
}

static llama_token draw_from(const std::vector<llama_token_data> & q, std::mt19937 & rng) {
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    for (const auto & c : q) {
        u -= c.p;
        if (u < 0.0) {
            return c.id;
        }
    }
    return q.back().id;
}

// sequences whose drafts came with their distribution are verified by rejection, side by side as alone
static void test_rejection_side_by_side_keeps_what_each_keeps_alone() {
    std::mt19937         rng(4321);
    const guessable_rows pool(12, rng);

    const auto make = [&](std::vector<std::vector<std::vector<llama_token_data>>> & qs) {
        std::mt19937 draw(99);
        auto seqs = sessions(pool);
        qs.assign(seqs.size(), {});
        for (size_t s = 0; s < seqs.size(); ++s) {
            for (size_t i = 0; i < seqs[s].draft.size(); ++i) {
                // a draft near the target: the 16 largest logits of the row, so it is kept often and rejected now and then
                qs[s].push_back(top_k_q(*seqs[s].rows[i], 16));
                seqs[s].draft[i] = draw_from(qs[s].back(), draw);
            }
        }
        return seqs;
    };
    const auto run = [&](int n_threads, llama_tokens & next) {
        std::vector<std::vector<std::vector<llama_token_data>>> qs;
        auto seqs = make(qs);
        std::vector<common_speculative_verify> jobs(seqs.size());
        for (size_t i = 0; i < seqs.size(); ++i) {
            jobs[i].smpl    = seqs[i].smpl.get();
            jobs[i].draft   = &seqs[i].draft;
            jobs[i].draft_q = &qs[i];
            for (const auto * logits : seqs[i].rows) {
                jobs[i].rows.push_back(row_of(*logits));
            }
        }
        common_speculative_sample_and_accept_batch(g_vocab, jobs, n_threads);
        std::vector<llama_tokens> kept;
        for (auto & job : jobs) {
            assert(!job.error);
            kept.push_back(std::move(job.accepted));
        }
        next = next_tokens(seqs, pool.logits[0]);
        return kept;
    };

    llama_tokens alone_next;
    const auto alone = run(1, alone_next);
    bool kept_draft = false, rejected = false;
    {
        std::vector<std::vector<std::vector<llama_token_data>>> qs;
        const auto seqs = make(qs);
        for (size_t s = 0; s < seqs.size(); ++s) {
            kept_draft = kept_draft || alone[s].size() > 1;
            rejected   = rejected || alone[s].size() <= seqs[s].draft.size();
        }
    }
    assert(kept_draft && rejected);

    for (const int n_threads : {2, 4, 16, 64}) {
        llama_tokens next;
        assert(run(n_threads, next) == alone);
        assert(next == alone_next);
    }
}

// The token a row keeps is a sample of the target's distribution, whatever the draft proposed: a draft over its own top
// k (part of it outside what the target can sample) checked by rejection. A chi-square over the target's support, and
// the same check catches a draft that proposes from another distribution than its q. top_k 5: the chain cuts the row and
// the row is sampled through its candidates; 0: the whole row at temperature 1, checked in one vector pass.
static void test_rejection_keeps_the_target_distribution(int32_t top_k) {
    const int32_t n_live = 6;
    std::vector<float> target(g_n_vocab, -1000.0f), draft(g_n_vocab, -1000.0f);
    const float target_live[n_live] = { 1.0f, 0.5f, 0.0f, -0.5f, -1.0f, -2.0f };
    const float draft_live [n_live] = { -1.0f, 1.2f, 0.3f, -0.5f, 0.8f, -3.0f };
    for (int32_t t = 0; t < n_live; ++t) {
        target[1000 + 7*t] = target_live[t];
        draft [1000 + 7*t] = draft_live[t];
    }
    draft[50000] = 0.9f; // the target never samples it

    // a chain that samples the 5 largest leaves the target's 6th live token out of its support too
    common_params_sampling params;
    params.seed  = 5;
    params.temp  = 1.0f;
    params.top_k = top_k;
    params.top_p = 1.0f;
    params.min_p = 0.0f;
    common_sampler_ptr smpl(common_sampler_init(g_model, params));

    double p_sum = 0.0;
    std::vector<double> p(n_live, 0.0);
    for (int32_t t = 0; t < (top_k > 0 ? top_k : n_live); ++t) {
        p[t] = std::exp((double) target_live[t]);
        p_sum += p[t];
    }
    for (auto & x : p) {
        x /= p_sum;
    }

    const auto q      = top_k_q(draft, 4);
    const auto q_skew = top_k_q(target, 4); // what a draft that says q but draws this would propose
    const llama_sampling_row rows[2] = { row_of(target), row_of(target) };

    // the whole row at temperature 1 is checked in the vector pass wherever the CPU has AVX2 and FMA
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool cpu_vec = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && !ggml_env_switch("LLAMA_SAMPLING_ONE_PASS_LEGACY");
#else
    const bool cpu_vec = false;
#endif
    llama_sampler * chain = common_sampler_get(smpl.get());
    assert(llama_sampler_chain_takes_row(chain) == (top_k == 0 && cpu_vec));
    if (top_k == 0 && cpu_vec) {
        for (const auto & c : q) {
            assert(llama_sampler_chain_reject_row(chain, target.data(), g_n_vocab, c.id, q.data(), q.size(), 0.5, 0.5) != LLAMA_TOKEN_NULL);
        }
        // a row whose mass is all on q's tokens, drawn at the end of the residual (u_residual 1): rounding leaves nothing
        // outside q, and the token is one with residual mass, never the rejected draft (50000, q's last token by id,
        // which the target never samples)
        std::vector<float> on_q(g_n_vocab, -1000.0f);
        for (const auto & c : q) {
            on_q[c.id] = c.id == 50000 ? -1000.0f : target[c.id];
        }
        double z = 0.0;
        for (const auto & c : q) {
            z += c.id == 50000 ? 0.0 : std::exp((double) target[c.id]);
        }
        const llama_token id = llama_sampler_chain_reject_row(chain, on_q.data(), g_n_vocab, 50000, q.data(), q.size(), 1.0, 1.0);
        double p_id = 0.0, q_id = 0.0;
        for (const auto & c : q) {
            if (c.id == id) {
                p_id = std::exp((double) on_q[c.id])/z;
                q_id = c.p;
            }
        }
        assert(id != 50000 && p_id > q_id);
    }

    const auto chi2 = [&](const std::vector<llama_token_data> & proposals, int n_trials) {
        std::mt19937 rng(77);
        std::vector<int> count(n_live, 0);
        int outside = 0;
        for (int n = 0; n < n_trials; ++n) {
            const llama_tokens one = { draw_from(proposals, rng) };
            const auto kept = common_sampler_sample_and_accept_n_rejection(smpl.get(), g_vocab, rows, one, { q });
            const int32_t t = (kept[0] - 1000)/7;
            if (kept[0] < 1000 || (kept[0] - 1000) % 7 != 0 || t >= n_live || p[t] == 0.0) {
                outside++;
                continue;
            }
            count[t]++;
        }
        assert(outside == 0);
        double x2 = 0.0;
        for (int32_t t = 0; t < n_live; ++t) {
            if (p[t] > 0.0) {
                const double e = p[t]*n_trials;
                x2 += (count[t] - e)*(count[t] - e)/e;
            }
        }
        return x2;
    };

    // 4 or 5 degrees of freedom: 30 is beyond the 1e-5 tail of either (25.4, 28.5)
    const double x2      = chi2(q, 20000);
    const double x2_skew = chi2(q_skew, 20000);
    printf("rejection keeps the target's distribution (top-k %d): chi-square %.2f, a draft drawing from another q %.2f\n",
            top_k, x2, x2_skew);
    assert(x2 < 30.0);
    assert(x2_skew > 30.0);
}

static void test_single_completed_round_stops_at_the_correction() {
    const llama_token a = 1000, b = 2000, c = 3000, correction = 4000;
    const auto row_a = only(a), row_correction = only(correction), row_c = only(c);
    const llama_tokens proposed = {a, b, c};
    auto smpl = sampler(17);
    common_speculative_verify seq;
    seq.smpl = smpl.get();
    seq.draft = &proposed;
    seq.rows = {row_of(row_a), row_of(row_correction), row_of(row_c), row_of(row_a)};

    llama_tokens observed;
    common_speculative_sample_and_accept_rows(g_vocab, seq, false, [&](size_t idx, llama_token token) {
        assert(idx == observed.size());
        assert(common_sampler_get_candidates(smpl.get(), false)->size > 0);
        observed.push_back(token);
    });
    assert((seq.accepted == llama_tokens{a, correction}));
    assert(observed == seq.accepted);
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <vocab-file>\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model_ptr model(llama_model_load_from_file(argv[1], mparams));
    if (!model) {
        fprintf(stderr, "failed to load the vocabulary of '%s'\n", argv[1]);
        return 1;
    }
    g_model   = model.get();
    g_vocab   = llama_model_get_vocab(g_model);
    g_n_vocab = llama_vocab_n_tokens(g_vocab);

    test_what_a_sequence_keeps();
    test_compact_greedy_verify();
    test_compact_nonfinite_greedy();
    test_compact_refuses_other_samplers();
    test_compact_skip_verify();
    test_single_completed_round_stops_at_the_correction();
    test_side_by_side_keeps_what_each_keeps_alone();
    test_rejection_side_by_side_keeps_what_each_keeps_alone();
    test_rejection_keeps_the_target_distribution(5);
    test_rejection_keeps_the_target_distribution(0);

    printf("OK speculative verify batch\n");
    return 0;
}
