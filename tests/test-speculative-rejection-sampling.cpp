#include "sampling.h"
#include "llama.h"
#include "gguf.h"
#include "common.h"
#include "arg.h"
#include "log.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <random>
#include <unordered_map>

// Tests that common_sampler_sample_and_accept_n_rejection preserves the target
// distribution regardless of what the draft distribution Q looks like.

static void test_masked_row_distribution() {
    llama_sampler_ptr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    const llama_logit_bias bias = { 257, -2.0f };
    llama_sampler_chain_add(chain.get(), llama_sampler_init_logit_bias(521, 1, &bias));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_temp(2.0f));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_dist(18));

    if (!llama_sampler_chain_takes_row(chain.get())) {
        return;
    }

    const llama_token allowed[] = { 1, 63, 257, 520 };
    std::vector<float> logits(521, 10.0f);
    std::vector<uint64_t> mask((logits.size() + 63) / 64);
    std::vector<llama_token_data> candidates;
    for (llama_token id : allowed) {
        mask[id/64] |= 1ull << (id%64);
        logits[id] = id == bias.token ? 2.0f : 0.0f;
    }
    for (size_t i = 0; i < logits.size(); ++i) {
        candidates.push_back({llama_token(i), mask[i/64] >> (i%64) & 1 ? logits[i] : -INFINITY, 0.0f});
    }
    const auto unscaled = candidates;
    llama_token_data_array cur_p{candidates.data(), candidates.size(), -1, false};
    llama_sampler_apply(chain.get(), &cur_p);

    llama_sampler_ptr ref(llama_sampler_clone(chain.get()));
    for (int i = 0; i < 256; ++i) {
        candidates = unscaled;
        cur_p = {candidates.data(), candidates.size(), -1, false};
        llama_sampler_apply(ref.get(), &cur_p);
        GGML_ASSERT(llama_sampler_chain_sample_row_masked(chain.get(), logits.data(), logits.size(), mask.data()) ==
                cur_p.data[cur_p.selected].id);
    }

    const llama_token_data q[] = {{3, 0.0f, 0.375f}, {63, 0.0f, 0.5f}, {257, 0.0f, 0.125f}};
    std::vector<llama_token_data> dense_q(logits.size());
    for (size_t i = 0; i < dense_q.size(); ++i) {
        dense_q[i].id = dense_q.size() - i - 1;
    }
    for (const auto & prop : q) {
        dense_q[dense_q.size() - prop.id - 1] = prop;
    }
    const auto reject = [&](llama_token draft, double u_accept, double u_residual) {
        return llama_sampler_chain_reject_row_masked(chain.get(), logits.data(), logits.size(), mask.data(),
                draft, q, 3, u_accept, u_residual);
    };
    GGML_ASSERT(reject(63, 0.49, 0.1) == 63);
    GGML_ASSERT(reject(257, 0.99, 0.1) == 257);

    // Compare counts on a uniform draw grid, independent of the order of residual buckets.
    const int draws = 1000;
    std::vector<int> actual(logits.size()), expected(logits.size());
    double residual_sum = 0.0;
    for (auto & c : candidates) {
        for (const auto & prop : q) {
            if (c.id == prop.id) {
                c.p = std::fmax(0.0f, c.p - prop.p);
            }
        }
        residual_sum += c.p;
    }
    for (int i = 0; i < draws; ++i) {
        const double u = (i + 0.5) / draws;
        const llama_token draft = i % 2 == 0 ? 3 : 63;
        const llama_token id = reject(draft, 0.51, u);
        const llama_token dense_id = llama_sampler_chain_reject_row_masked(chain.get(), logits.data(), logits.size(), mask.data(),
                draft, dense_q.data(), dense_q.size(), 0.51, u);
        GGML_ASSERT(id == dense_id && id >= 0 && size_t(id) < logits.size());
        ++actual[id];
        double target = u * residual_sum;
        for (const auto & c : candidates) {
            target -= c.p;
            if (target < 0.0) {
                ++expected[c.id];
                break;
            }
        }
    }
    GGML_ASSERT(actual == expected);

    for (llama_token id : allowed) {
        logits[id] = -INFINITY;
    }
    GGML_ASSERT(reject(63, 0.0, 0.5) == LLAMA_TOKEN_NULL);
    GGML_ASSERT(llama_sampler_chain_sample_row_masked(chain.get(), logits.data(), logits.size(), mask.data()) == LLAMA_TOKEN_NULL);
    std::fill(mask.begin(), mask.end(), 0);
    logits[63] = 100.0f;
    GGML_ASSERT(reject(63, 0.0, 0.5) == LLAMA_TOKEN_NULL);
}

static void test_lazy_and_active_rejection() {
    gguf_context * gguf = gguf_init_empty();
    const char * tokens[] = {"a", "b", "c", "d", "e", "</s>"};
    constexpr llama_token a = 0, b = 1, eog = 5;
    gguf_set_val_str(gguf, "general.architecture", "llama");
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "test");
    gguf_set_val_u32(gguf, "tokenizer.ggml.eos_token_id", eog);
    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens, sizeof(tokens)/sizeof(tokens[0]));

    auto params = llama_model_default_params();
    params.vocab_only = true;
    llama_model_ptr model(llama_model_init_from_user(gguf, nullptr, nullptr, params));
    gguf_free(gguf);
    GGML_ASSERT(model);
    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const int n_vocab = llama_vocab_n_tokens(vocab);
    GGML_ASSERT(llama_vocab_is_eog(vocab, eog));

    common_params_sampling sampling;
    sampling.seed = 18;
    sampling.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
    sampling.temp = 1.0f;
    sampling.grammar = { COMMON_GRAMMAR_TYPE_USER, "root ::= <[" + std::to_string(a) + "]>" };
    sampling.grammar_lazy = true;
    sampling.grammar_triggers = {{COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN, "", a}};

    common_sampler_ptr smpl(common_sampler_init(model.get(), sampling));
    if (!llama_sampler_chain_takes_row(common_sampler_get(smpl.get()))) {
        return;
    }

    std::vector<float> logits(n_vocab, -INFINITY);
    llama_sampling_row rows[2] = {};
    rows[0].logits = rows[1].logits = logits.data();
    rows[0].token = rows[1].token = LLAMA_TOKEN_NULL;
    const auto verify = [&](llama_token draft) {
        return common_sampler_sample_and_accept_n_rejection(smpl.get(), vocab, rows, {draft},
                {{{draft, 0.0f, 1.0f}}}, false, true, nullptr);
    };

    logits[b] = 0.0f;
    auto result = verify(b);
    GGML_ASSERT((result == llama_tokens{b, b}));
    GGML_ASSERT(common_sampler_get_candidates(smpl.get(), false)->size == 0);

    sampling.grammar_lazy = false;
    sampling.grammar_triggers.clear();
    smpl.reset(common_sampler_init(model.get(), sampling));
    logits[a] = logits[eog] = 0.0f;
    result = verify(b);
    GGML_ASSERT((result == llama_tokens{a}));
    GGML_ASSERT(common_sampler_get_candidates(smpl.get(), false)->size == 0);

    smpl.reset(common_sampler_init(model.get(), sampling));
    result = verify(a);
    GGML_ASSERT((result == llama_tokens{a, eog}));
    GGML_ASSERT(common_sampler_get_candidates(smpl.get(), false)->size == 0);
    result = verify(eog);
    GGML_ASSERT((result == llama_tokens{eog}));
}

static int test_speculative_rejection_sampling(common_params & params, int n_trials) {
    params.sampling.backend_sampling = false;
    auto llama_init = common_init_from_params(params);

    auto * model_tgt = llama_init->model();
    auto * ctx_tgt   = llama_init->context();
    if (!model_tgt || !ctx_tgt) {
        LOG_ERR("failed to initialize target model and context\n");
        return 1;
    }

    test_masked_row_distribution();
    test_lazy_and_active_rejection();

    const llama_tokens prompt = { 1, 2, 3, 1, 2 };

    // Process the prompt with the target model to get its true distribution for
    // the position right after the prompt.
    common_batch batch = common_batch_get_one(ctx_tgt, prompt);
    if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        LOG_ERR("failed to decode the test prompt\n");
        return 1;
    }

    common_params_sampling sampling;
    sampling.seed     = 18;
    sampling.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
    sampling.temp     = 1.0f;

    // Initialize the sampler for the target model.
    common_sampler_ptr smpl(common_sampler_init(model_tgt, sampling));
    if (!smpl) {
        LOG_ERR("failed to initialize target sampler\n");
        return 1;
    }

    // Sample once so the sampler chain runs and populates cur_p. We don't need
    // the returned token id itself so the return value is ignored.
    common_sampler_sample(smpl.get(), ctx_tgt, -1);

    // Get the target candidates distribution in sorted order.
    const llama_token_data_array * dist_tgt = common_sampler_get_candidates(smpl.get(), true);

    // Clone smpl before the trial loop starts. We need the dist_tgt pointer to stay valid.
    common_sampler_ptr smpl_verify(common_sampler_clone(smpl.get()));
    if (!smpl_verify) {
        LOG_ERR("failed to clone target sampler\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::mt19937 rng(18);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::unordered_map<llama_token, int> token_counts;

    std::vector<llama_token_data> q(n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
        q[i].id = i;
        q[i].logit = 0.0f;
    }

    for (int trial = 0; trial < n_trials; ++trial) {
        float q_sum = 0.0f;

        for (auto & td : q) {
            td.p = uni(rng);
            q_sum += td.p;
        }

        const float inv_sum = 1.0f / q_sum;
        for (auto & td : q) {
            td.p *= inv_sum;
        }

        float u = uni(rng);

        // Fallback to the last bucket to absorb residual probability from FP precision loss
        llama_token draft_tok = q.back().id;
        for (const auto & e : q) {
            u -= e.p;
            if (u <= 0.0f) {
                draft_tok = e.id;
                break;
            }
        }

        // Both indices reuse the prompt's last output logits. The second entry
        // is the bonus draw slot; it is always stale and its result is ignored.
        const llama_tokens draft = { draft_tok };
        const std::vector<std::vector<llama_token_data>> draft_q = { q };
        const std::vector<int> idxs = { -1, -1 };

        const std::vector<llama_token> result =
            common_sampler_sample_and_accept_n_rejection(smpl_verify.get(), ctx_tgt, idxs, draft, draft_q, false);

        token_counts[result[0]]++;
    }

    LOG("\n");
    LOG("Empirical vs target distribution after %d trials:\n", n_trials);

    bool   ok      = true;
    size_t covered = 0;

    auto get_count_for = [&](llama_token id) -> int {
        const auto it = token_counts.find(id);
        return it != token_counts.end() ? it->second : 0;
    };

    // Iterate over the target distribution
    for (size_t i = 0; i < dist_tgt->size; ++i) {
        const llama_token id  = dist_tgt->data[i].id;
        const float       p_t = dist_tgt->data[i].p;

        const int   count = get_count_for(id);
        const float p_e   = (float) count / n_trials;
        const float diff  = std::fabs(p_t - p_e);

        // We only deal with ids in dist_tgt, and if each trial result was one
        // of dist_tgt's candidates then covered ends up equal to the number of
        // trials. If not this inconsistency tells us how many trials produced
        // a token outside of the target's distribution.
        covered += count;

        const float standard_error = std::sqrt(p_t * (1.0f - p_t) / n_trials);
        const float tolerance      = 6.0f * standard_error;

        LOG("token %3d : target = %f, empirical = %f, diff = %f, tol = %f\n", id, p_t, p_e, diff, tolerance);

        if (diff > tolerance) {
            LOG_ERR("token %d: empirical probability %f too far from target %f (diff %f > tol %f)\n",
                    id, p_e, p_t, diff, tolerance);
            ok = false;
        }
    }

    if (covered != (size_t) n_trials) {
        LOG_ERR("%zu of %d trials produced a token outside dist_tgt's candidates\n",
                (size_t) n_trials - covered, n_trials);
        ok = false;
    }

    if (!ok) {
        return 1;
    }

    return 0;
}

struct parsed_args {
    int n_trials;
    std::vector<char *> argv;
};

static std::optional<parsed_args> parse_n_trials_arg(int argc, char ** argv, int default_n_trials) {
    parsed_args result;
    result.n_trials = default_n_trials;
    result.argv.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--n-trials") == 0) {
            if (i + 1 >= argc) {
                LOG_ERR("%s: --n-trials requires a number argument\n", __func__);
                return std::nullopt;
            }
            int value = std::atoi(argv[i + 1]);
            if (value <= 0) {
                LOG_ERR("%s: --n-trials requires a positive number argument\n", __func__);
                return std::nullopt;
            }
            result.n_trials = value;
            i++;
        } else {
            result.argv.push_back(argv[i]);
        }
    }
    result.argv.push_back(nullptr);

    return result;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.n_ctx = 256;

    common_init();

    auto parsed = parse_n_trials_arg(argc, argv, 5000);
    if (!parsed) {
        return 1;
    }
    const int fargc = (int) parsed->argv.size() - 1;

    if (!common_params_parse(fargc, parsed->argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    LOG("Using target model '%s'\n", params.model.path.c_str());

    llama_backend_init();

    const int result = test_speculative_rejection_sampling(params, parsed->n_trials);
    if (result == 0) {
        LOG("\nAll tests passed.\n");
    } else {
        LOG("\nSome tests failed.\n");
    }

    llama_backend_free();
    return result;
}
