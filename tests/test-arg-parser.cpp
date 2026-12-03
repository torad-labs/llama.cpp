#include "arg.h"
#include "common.h"
#include "download.h"
#include "gguf.h"
#include "llama.h"
#include "speculative.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <sstream>
#include <unordered_set>

#undef NDEBUG
#include <cassert>

static void test(void) {
    common_params params;

    auto assert_output_limits = [](int32_t n_batch, int32_t n_parallel, int32_t n_draft,
                                   int32_t total, int32_t per_seq) {
        const auto limits = common_speculative_get_output_limits(n_batch, n_parallel, n_draft);
        assert(limits.total == total);
        assert(limits.per_seq == per_seq);
    };

    assert_output_limits(16, 2,  3, 8, 4);
    assert_output_limits(16, 2, -1, 2, 1);
    assert_output_limits( 6, 2,  3, 6, 4);
    assert_output_limits( 2, 1,  3, 2, 2);
    assert_output_limits(
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max());

    {
        common_params_speculative spec;
        spec.synth_len = 3.4;

        auto assert_invalid = [](const common_params_speculative & value, int32_t n_max) {
            try {
                common_speculative_synth_rates_resolve(&value, n_max);
                assert(false);
            } catch (const std::invalid_argument &) {
            }
        };

        const auto rates = common_speculative_synth_rates_resolve(&spec, 4);
        assert(rates.size() == 4);
        assert(std::abs(rates[0] - 0.80581) < 1e-5);
        assert(std::abs(rates[1] - 0.64933) < 1e-5);
        assert(std::abs(rates[2] - 0.52323) < 1e-5);
        assert(std::abs(rates[3] - 0.42163) < 1e-5);
        assert(std::abs(1.0 + rates[0] + rates[1] + rates[2] + rates[3] - 3.4) < 1e-8);

        spec.synth_len = 1.0;
        assert(common_speculative_synth_rates_resolve(&spec, 4) == std::vector<double>({0.0, 0.0, 0.0, 0.0}));

        spec.synth_len = 5.0;
        assert(common_speculative_synth_rates_resolve(&spec, 4) == std::vector<double>({1.0, 1.0, 1.0, 1.0}));

        spec.synth_len = 5.1;
        assert_invalid(spec, 4);

        spec.synth_len = std::numeric_limits<double>::quiet_NaN();
        assert_invalid(spec, 4);

        spec.synth_len = 0.0;
        assert_invalid(spec, 4);

        spec.synth_len = -1.0;
        spec.synth_rates = {0.8, 0.6, 0.4};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, 0.2};
        assert(common_speculative_synth_rates_resolve(&spec, 4) == spec.synth_rates);

        spec.synth_rates = {0.8, 0.9, 0.4, 0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, std::numeric_limits<double>::quiet_NaN(), 0.4, 0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, -0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, 0.2};
        spec.synth_len = 3.0;
        assert_invalid(spec, 4);
    }

    {
        common_params base;
        base.n_parallel = 4;
        base.n_outputs_max_per_seq = 8;
        base.n_ubatch = 512;

        {
            const auto draft = common_base_params_to_speculative(base);
            assert(draft.n_outputs_max == 4);
            assert(draft.n_outputs_max_per_seq == 1);
            assert(draft.n_ubatch == 512); // inherits the target by default
        }

        base.speculative.draft.n_ubatch = 8;
        {
            const auto draft = common_base_params_to_speculative(base);
            assert(draft.n_ubatch == 8);
        }
    }

    printf("test-arg-parser: make sure there is no duplicated arguments in any examples\n\n");
    for (int ex = 0; ex < LLAMA_EXAMPLE_COUNT; ex++) {
        try {
            auto ctx_arg = common_params_parser_init(params, (enum llama_example)ex);
            common_params_add_preset_options(ctx_arg.options);
            std::unordered_set<std::string> seen_args;
            std::unordered_set<std::string> seen_env_vars;
            for (const auto & opt : ctx_arg.options) {
                // check for args duplications
                for (const auto & arg : opt.get_args()) {
                    if (seen_args.find(arg) == seen_args.end()) {
                        seen_args.insert(arg);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same argument: %s", arg.c_str());
                        exit(1);
                    }
                }
                // check for env var duplications
                for (const auto & env : opt.get_env()) {
                    if (seen_env_vars.find(env) == seen_env_vars.end()) {
                        seen_env_vars.insert(env);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same env var: %s", env.c_str());
                        exit(1);
                    }
                }

                // exclude spec args from this check
                // ref: https://github.com/ggml-org/llama.cpp/pull/22397
                const bool skip = opt.is_spec;

                // ensure shorter argument precedes longer argument
                if (!skip && opt.args.size() > 1) {
                    const std::string first(opt.args.front());
                    const std::string last(opt.args.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }

                // same check for negated arguments
                if (opt.args_neg.size() > 1) {
                    const std::string first(opt.args_neg.front());
                    const std::string last(opt.args_neg.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter negated argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }
            }
        } catch (std::exception & e) {
            printf("%s\n", e.what());
            assert(false);
        }
    }

    auto list_str_to_char = [](std::vector<std::string> & argv) -> std::vector<char *> {
        std::vector<char *> res;
        for (auto & arg : argv) {
            res.push_back(const_cast<char *>(arg.data()));
        }
        return res;
    };

    std::vector<std::string> argv;

    printf("test-arg-parser: test invalid usage\n\n");

    // missing value
    argv = {"binary_name", "-m"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (int)
    argv = {"binary_name", "-ngl", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (enum)
    argv = {"binary_name", "-sm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    {
        common_params dp;
        argv = {"binary_name", "-sm", "dp", "-ts", "1,1,1,1", "-np", "40", "-c", "17694720", "-fa", "on"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), dp, LLAMA_EXAMPLE_SERVER));
        assert(dp.split_mode == LLAMA_SPLIT_MODE_DATA && dp.n_parallel == 40 && dp.n_ctx == 17694720);
        for (size_t i = 0; i < 4; ++i) { assert(dp.tensor_split[i] == 1.0f); }
    }

    {
        common_params penalty_params;
        assert(penalty_params.sampling.penalty_last_n == 64);
        assert(penalty_params.sampling.dry_penalty_last_n == 64);

        argv = {"binary_name", "--repeat-last-n", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--dry-penalty-last-n", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "0"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "nan"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "inf"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "-inf"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        const char * penalty_options[] = {"--frequency-penalty", "--presence-penalty"};
        const char * nonfinite_values[] = {"nan", "inf", "-inf"};
        for (const char * option : penalty_options) {
            for (const char * value : nonfinite_values) {
                argv = {"binary_name", option, value};
                assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));
            }
        }
    }

    // non-existence arg in specific example (--draft cannot be used outside llama-speculative)
    argv = {"binary_name", "--draft", "123"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_EMBEDDING));

    argv = {"binary_name", "-lm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // --ignore-eos is not supported with a grammar
    {
        common_params grammar_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--grammar", "root ::= \"ok\""};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), grammar_params, LLAMA_EXAMPLE_COMMON));

        common_params grammar_eos_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--grammar", "root ::= \"ok\"", "--ignore-eos"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), grammar_eos_params, LLAMA_EXAMPLE_COMMON));
    }

    printf("test-arg-parser: test valid usage\n\n");

    argv = {"binary_name", "-m", "model_file.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "model_file.gguf");

    {
        auto parse_shards = [&list_str_to_char](std::vector<std::string> args) {
            common_params shard_params;
            args.insert(args.begin(), {"binary_name", "-m", "model_file.gguf"});
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), shard_params, LLAMA_EXAMPLE_COMMON));
            auto paths = shard_params.model.get_paths();
            assert(paths.front() == "model_file.gguf");
            return std::vector<std::string>(paths.begin() + 1, paths.end());
        };
        assert(parse_shards({"--shard", "a.gguf"}) == std::vector<std::string>({"a.gguf"}));
        const std::vector<std::string> two = {"a.gguf", "b.gguf"};
        assert(parse_shards({"--shard", "a.gguf", "--shard", "b.gguf"}) == two);
        assert(parse_shards({"--shard", "a.gguf,b.gguf"}) == two);
        const std::vector<std::string> three = {"a.gguf", "b.gguf", "c.gguf"};
        assert(parse_shards({"--shard", "a.gguf,b.gguf", "--shard", "c.gguf"}) == three);
        assert(parse_shards({"--shard", "a.gguf", "--shard", "b.gguf", "--shard", "c.gguf"}) == three);
        assert(parse_shards({"--ple", "p.gguf"}) == parse_shards({"--shard", "p.gguf"}));
        assert(parse_shards({"--shard", "model_file.gguf,a.gguf,b.gguf,a.gguf"}) == two);
    }

    argv = {"binary_name", "-t", "1234"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.cpuparams.n_threads == 1234);

    argv = {"binary_name", "--verbose"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.verbosity > 1);

    argv = {"binary_name", "-m", "abc.gguf", "--predict", "6789", "--batch-size", "9090"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "abc.gguf");
    assert(params.n_predict == 6789);
    assert(params.n_batch == 9090);

    // --draft cannot be used outside llama-speculative
    argv = {"binary_name", "--spec-draft-n-max", "123"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SPECULATIVE));
    assert(params.speculative.draft.n_max == 123);

    // the recurrent rollback covers the draft model's drafts, and an n-gram's longer copy when asked to
    {
        common_params spec_params;
        argv = {"binary_name", "--spec-type", "ngram-mod,draft-mtp", "--spec-draft-n-max", "3", "--spec-ngram-mod-n-max", "15"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), spec_params, LLAMA_EXAMPLE_SERVER));
        assert(spec_params.speculative.need_n_rs_seq() == 3);

        argv = {"binary_name", "--spec-type", "ngram-mod,draft-mtp", "--spec-draft-n-max", "3", "--spec-rollback", "15"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), spec_params, LLAMA_EXAMPLE_SERVER));
        assert(spec_params.speculative.need_n_rs_seq() == 15);

        common_params ngram_only;
        argv = {"binary_name", "--spec-type", "ngram-mod", "--spec-rollback", "15"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), ngram_only, LLAMA_EXAMPLE_SERVER));
        assert(ngram_only.speculative.need_n_rs_seq() == 0); // no draft model: nothing rolls back in place

        argv = {"binary_name", "--spec-rollback", "257"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), spec_params, LLAMA_EXAMPLE_SERVER));
    }

    // --spec-draft-ubatch N: the draft context reads a batch in steps of at most N rows, never more than the target's own
    // step, and takes the target's whole batch in one call; without it the draft steps as the target does
    {
        common_params steps;
        argv = {"binary_name", "-b", "2048", "-ub", "2048", "--spec-draft-ubatch", "512"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), steps, LLAMA_EXAMPLE_SERVER));
        const auto draft = common_base_params_to_speculative(steps);
        assert(draft.n_ubatch == 512);
        assert(draft.n_batch == 2048);
        assert(steps.n_ubatch == 2048);

        common_params whole;
        argv = {"binary_name", "-b", "2048", "-ub", "1024"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), whole, LLAMA_EXAMPLE_SERVER));
        assert(common_base_params_to_speculative(whole).n_ubatch == 1024);

        common_params wider;
        argv = {"binary_name", "-b", "1024", "-ub", "1024", "--spec-draft-ubatch", "4096"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), wider, LLAMA_EXAMPLE_SERVER));
        assert(common_base_params_to_speculative(wider).n_ubatch == 1024);

        for (const char * bad : {"0", "-1", "half"}) {
            common_params refused;
            argv = {"binary_name", "--spec-draft-ubatch", bad};
            assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), refused, LLAMA_EXAMPLE_SERVER));
        }

        // a block draft (DFlash, DSpark) decodes every drafting slot's noise block in one non-causal step, which must fit
        // one ubatch: its step never drops below n_parallel x (n_max + 1) rows, up to the target's own step, whatever
        // --spec-draft-ubatch says (3 slots x 16 rows = 48 here)
        for (const char * type : {"draft-dflash", "draft-dspark"}) {
            common_params block;
            argv = {"binary_name", "-ub", "512", "-np", "3", "--spec-type", type, "--spec-draft-n-max", "15",
                    "--spec-draft-ubatch", "32"};
            assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), block, LLAMA_EXAMPLE_SERVER));
            assert(common_base_params_to_speculative(block).n_ubatch == 48);

            // a block wider than the target's own step keeps the target's step, as before the flag existed
            common_params narrow;
            argv = {"binary_name", "-ub", "32", "-np", "3", "--spec-type", type, "--spec-draft-n-max", "15",
                    "--spec-draft-ubatch", "16"};
            assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), narrow, LLAMA_EXAMPLE_SERVER));
            assert(common_base_params_to_speculative(narrow).n_ubatch == 32);

            // a block that fits the flag's step takes the flag's step
            common_params fits;
            argv = {"binary_name", "-ub", "512", "-np", "1", "--spec-type", type, "--spec-draft-n-max", "15",
                    "--spec-draft-ubatch", "64"};
            assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), fits, LLAMA_EXAMPLE_SERVER));
            assert(common_base_params_to_speculative(fits).n_ubatch == 64);
        }

        // -ub 0 is the target stepping its whole batch (llama_context reads it as n_batch): the flag still caps the
        // draft at N rows, and a block draft's floor stays the slots' rows; without the flag nothing changes
        {
            common_params zero;
            argv = {"binary_name", "-b", "2048", "-ub", "0", "--spec-draft-ubatch", "512"};
            assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), zero, LLAMA_EXAMPLE_SERVER));
            assert(common_base_params_to_speculative(zero).n_ubatch == 512);

            common_params zero_block;
            argv = {"binary_name", "-b", "512", "-ub", "0", "-np", "3", "--spec-type", "draft-dflash", "--spec-draft-n-max", "15",
                    "--spec-draft-ubatch", "32"};
            assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), zero_block, LLAMA_EXAMPLE_SERVER));
            assert(common_base_params_to_speculative(zero_block).n_ubatch == 48);

            common_params zero_plain;
            argv = {"binary_name", "-b", "512", "-ub", "0", "-np", "3", "--spec-type", "draft-dflash", "--spec-draft-n-max", "15"};
            assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), zero_plain, LLAMA_EXAMPLE_SERVER));
            assert(common_base_params_to_speculative(zero_plain).n_ubatch == 0);
        }

        // an MTP draft catches up causally, so the flag's step holds below the slots' rows
        common_params mtp;
        argv = {"binary_name", "-ub", "512", "-np", "3", "--spec-type", "draft-mtp", "--spec-draft-n-max", "15",
                "--spec-draft-ubatch", "32"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), mtp, LLAMA_EXAMPLE_SERVER));
        assert(common_base_params_to_speculative(mtp).n_ubatch == 32);
    }

    // -sm tensor and -sm dp are how the target spans the cards: a draft model of its own loads whole, by layers, and a
    // draft head inside the target (MTP) keeps the target's mode
    for (const llama_split_mode mode : {LLAMA_SPLIT_MODE_TENSOR, LLAMA_SPLIT_MODE_DATA}) {
        common_params target;
        target.split_mode = mode;
        assert(common_base_params_to_speculative(target).split_mode == mode);

        target.speculative.draft.mparams.path = "draft.gguf";
        assert(common_base_params_to_speculative(target).split_mode == LLAMA_SPLIT_MODE_LAYER);
        assert(target.split_mode == mode);
    }
    {
        common_params rows;
        rows.split_mode = LLAMA_SPLIT_MODE_ROW;
        rows.speculative.draft.mparams.path = "draft.gguf";
        assert(common_base_params_to_speculative(rows).split_mode == LLAMA_SPLIT_MODE_ROW);
    }

    {
        common_params target;
        argv = {"binary_name", "--split-mode", "layer", "--spec-draft-split-mode", "tensor"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), target, LLAMA_EXAMPLE_SERVER));
        target.speculative.draft.mparams.path = "draft.gguf";
        assert(common_base_params_to_speculative(target).split_mode == LLAMA_SPLIT_MODE_TENSOR);
        assert(target.split_mode == LLAMA_SPLIT_MODE_LAYER);
    }

    // the draft's indexer cache takes the type -ctki names, as the target's does; without -ctki both stay f16
    {
        common_params named;
        argv = {"binary_name", "-ctki", "q8_0"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), named, LLAMA_EXAMPLE_SERVER));
        assert(common_base_params_to_speculative(named).cache_type_idx == GGML_TYPE_Q8_0);
        common_params plain;
        assert(common_base_params_to_speculative(plain).cache_type_idx == GGML_TYPE_F16);
    }

    // the adaptive MTP depth takes the cost of a draft token past the first, as a share of a one-token round; off by default
    {
        common_params adaptive;
        assert(adaptive.speculative.draft.mtp_adaptive == 0.0f);
        argv = {"binary_name", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-mtp-adaptive", "0.18"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), adaptive, LLAMA_EXAMPLE_SERVER));
        assert(adaptive.speculative.draft.mtp_adaptive == 0.18f);
        argv = {"binary_name", "--spec-draft-mtp-adaptive", "0"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), adaptive, LLAMA_EXAMPLE_SERVER));
        assert(adaptive.speculative.draft.mtp_adaptive == 0.0f);
        for (const char * bad : {"-0.1", "1.5", "nan", "inf", "cheap"}) {
            argv = {"binary_name", "--spec-draft-mtp-adaptive", bad};
            assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), adaptive, LLAMA_EXAMPLE_SERVER));
        }
    }

    {
        common_params poll_def;
        assert(poll_def.cpuparams.poll == 0);

        auto write_dspark_gguf = [](const std::string & path, bool inkling, bool has_markov, bool own_head,
                uint16_t split_no = 0, uint16_t split_count = 0) {
            gguf_context * gctx = gguf_init_empty();
            if (split_no == 0) {
                gguf_set_val_str(gctx, "general.architecture", "dflash");
                if (inkling) {
                    gguf_set_val_u32(gctx, "dflash.dspark.markov_rank", 16);
                }
            }
            if (split_count > 1) {
                gguf_set_val_u16(gctx, "split.no", split_no);
                gguf_set_val_u16(gctx, "split.count", split_count);
            }
            ggml_context * mctx = ggml_init({ggml_tensor_overhead() * 8 + 1024, nullptr, false});
            auto add_tensor = [&](const char * name) {
                ggml_tensor * t = ggml_new_tensor_2d(mctx, GGML_TYPE_F32, 4, 4);
                ggml_set_name(t, name);
                gguf_add_tensor(gctx, t);
            };
            if (has_markov) {
                add_tensor("markov_w1.weight");
            }
            if (own_head) {
                add_tensor("token_embd.weight");
                add_tensor("token_embd_norm.weight");
                add_tensor("output.weight");
            }
            assert(gguf_write_to_file(gctx, path.c_str(), false));
            ggml_free(mctx);
            gguf_free(gctx);
        };
        struct temp_dir_guard {
            std::filesystem::path dir;
            ~temp_dir_guard() {
                if (!dir.empty()) {
                    std::error_code ec;
                    std::filesystem::remove_all(dir, ec);
                }
            }
        } tmp_guard;
        std::random_device rd;
        std::mt19937_64 rng((uint64_t(rd()) << 32) ^ uint64_t(rd()));
        for (int attempt = 0; attempt < 32; ++attempt) {
            std::ostringstream oss;
            oss << "test-arg-parser-" << std::hex << rng();
            auto candidate = std::filesystem::temp_directory_path() / oss.str();
            if (std::filesystem::create_directory(candidate)) {
                tmp_guard.dir = candidate;
                break;
            }
        }
        assert(!tmp_guard.dir.empty());
        const std::string inkling_own_path      = (tmp_guard.dir / "inkling-dspark-own-head.gguf").string();
        const std::string inkling_borrowed_path = (tmp_guard.dir / "inkling-dspark-borrowed-head.gguf").string();
        const std::string plain_path            = (tmp_guard.dir / "plain-dspark.gguf").string();
        const std::string shard1_path           = (tmp_guard.dir / "inkling-dspark-sharded-00001-of-00002.gguf").string();
        const std::string shard2_path           = (tmp_guard.dir / "inkling-dspark-sharded-00002-of-00002.gguf").string();
        write_dspark_gguf(inkling_own_path, true, true, true);
        write_dspark_gguf(inkling_borrowed_path, true, true, false);
        write_dspark_gguf(plain_path, false, true, true);
        write_dspark_gguf(shard1_path, true, false, false, 0, 2);
        write_dspark_gguf(shard2_path, true, true, true, 1, 2);

        // non-Inkling DSpark keeps generic defaults (must not force 7/1/256)
        common_params dspark_plain;
        argv = {"binary_name", "--spec-type", "draft-dspark", "-md", plain_path.c_str()};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dspark_plain, LLAMA_EXAMPLE_SERVER));
        assert(dspark_plain.speculative.draft.n_max == 3);
        assert(dspark_plain.speculative.draft.n_min == 0);
        assert(dspark_plain.speculative.draft.n_ubatch == 0);
        assert(!dspark_plain.speculative.draft.probabilistic);

        common_params dspark_explicit;
        argv = {"binary_name", "--spec-type", "draft-dspark", "-md", inkling_own_path.c_str(),
                "--spec-draft-n-max", "3", "--spec-draft-n-min", "0", "--spec-draft-ubatch", "128", "--spec-draft-sampling", "greedy"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dspark_explicit, LLAMA_EXAMPLE_SERVER));
        assert(dspark_explicit.speculative.draft.n_max == 3);
        assert(dspark_explicit.speculative.draft.n_min == 0);
        assert(dspark_explicit.speculative.draft.n_ubatch == 128);
        assert(!dspark_explicit.speculative.draft.probabilistic);

        common_params dspark_inferred;
        argv = {"binary_name", "-md", inkling_own_path.c_str()};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dspark_inferred, LLAMA_EXAMPLE_SERVER));
        assert(dspark_inferred.speculative.draft.n_max == 7);
        assert(dspark_inferred.speculative.draft.n_min == 1);
        assert(dspark_inferred.speculative.draft.n_ubatch == 256);
        assert(dspark_inferred.speculative.draft.probabilistic);

        common_params dspark_borrowed_inferred;
        argv = {"binary_name", "-md", inkling_borrowed_path.c_str()};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dspark_borrowed_inferred, LLAMA_EXAMPLE_SERVER));
        assert(dspark_borrowed_inferred.speculative.draft.n_max == 7);
        assert(dspark_borrowed_inferred.speculative.draft.n_min == 1);
        assert(dspark_borrowed_inferred.speculative.draft.n_ubatch == 256);

        common_params dspark_sharded_inferred;
        argv = {"binary_name", "-md", shard1_path.c_str()};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dspark_sharded_inferred, LLAMA_EXAMPLE_SERVER));
        assert(dspark_sharded_inferred.speculative.draft.n_max == 7);
        assert(dspark_sharded_inferred.speculative.draft.n_min == 1);
        assert(dspark_sharded_inferred.speculative.draft.n_ubatch == 256);

        common_params dspark_tp;
        dspark_tp.split_mode = LLAMA_SPLIT_MODE_TENSOR;
        dspark_tp.tensor_split[0] = 1.0f;
        dspark_tp.devices = {
            reinterpret_cast<ggml_backend_dev_t>(uintptr_t(1)),
            reinterpret_cast<ggml_backend_dev_t>(uintptr_t(2)),
        };
        dspark_tp.speculative.types = {COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK};
        dspark_tp.speculative.draft.mparams.path = inkling_own_path;
        dspark_tp.speculative.draft.devices = dspark_tp.devices;
        const auto dspark_tp_spec = common_base_params_to_speculative(dspark_tp);
        assert(dspark_tp_spec.split_mode == LLAMA_SPLIT_MODE_TENSOR);
        assert(dspark_tp_spec.tensor_split[0] == 0.0f);

        // sharded own-head Inkling DSpark must also auto-select tensor mode
        dspark_tp.speculative.draft.mparams.path = shard1_path;
        assert(common_base_params_to_speculative(dspark_tp).split_mode == LLAMA_SPLIT_MODE_TENSOR);

        // borrowed-head Inkling DSpark must stay layer mode (dflash rejects tensor split without own head)
        dspark_tp.speculative.draft.mparams.path = inkling_borrowed_path;
        assert(common_base_params_to_speculative(dspark_tp).split_mode == LLAMA_SPLIT_MODE_LAYER);

        // explicit --spec-draft-device none ({nullptr}) must stay layer mode even when target has 2+ GPUs
        dspark_tp.speculative.draft.mparams.path = inkling_own_path;
        dspark_tp.speculative.draft.devices = {nullptr};
        assert(common_base_params_to_speculative(dspark_tp).split_mode == LLAMA_SPLIT_MODE_LAYER);

        // single draft device stays layer mode
        dspark_tp.speculative.draft.devices = {reinterpret_cast<ggml_backend_dev_t>(uintptr_t(1))};
        assert(common_base_params_to_speculative(dspark_tp).split_mode == LLAMA_SPLIT_MODE_LAYER);

        // non-Inkling DSpark draft must not auto-select tensor mode
        dspark_tp.speculative.draft.mparams.path = plain_path;
        dspark_tp.speculative.draft.devices = dspark_tp.devices;
        assert(common_base_params_to_speculative(dspark_tp).split_mode == LLAMA_SPLIT_MODE_LAYER);

        // thread-local env defaults must not be visible on another thread, must pop cleanly, and must survive ggml_tunables_dump
        if (getenv("GGML_CUDA_ALLREDUCE") == nullptr && getenv("GGML_CUDA_AR_WIRE_Q8") == nullptr) {
            {
                common_scoped_env_defaults scoped;
                std::string dynamic_val = "au";
                dynamic_val += "to";
                scoped.push_default("GGML_CUDA_ALLREDUCE", dynamic_val.c_str());
                dynamic_val.assign(64, 'x');
                scoped.push_default("GGML_CUDA_AR_WIRE_Q8", "1");
                bool other_thread_saw_tls = true;
                std::thread([&]() {
                    other_thread_saw_tls = (ggml_env_str("GGML_CUDA_ALLREDUCE") != nullptr) ||
                                           ggml_env_switch("GGML_CUDA_AR_WIRE_Q8");
                }).join();
                assert(!other_thread_saw_tls);
                const char * ar = ggml_env_str("GGML_CUDA_ALLREDUCE");
                assert(ar != nullptr && std::string(ar) == "auto");
                assert(ggml_env_switch("GGML_CUDA_AR_WIRE_Q8") == true);
            }
            const std::string dump_path = (tmp_guard.dir / "tunables-dump.json").string();
            assert(ggml_tunables_dump(dump_path.c_str()));
            std::ifstream dump_in(dump_path);
            std::ostringstream dump_buf;
            dump_buf << dump_in.rdbuf();
            assert(dump_buf.str().find("\"GGML_CUDA_ALLREDUCE\", \"type\": \"str\", \"value\": \"auto\", \"source\": \"auto\"") != std::string::npos);
            assert(ggml_env_str("GGML_CUDA_ALLREDUCE") == nullptr);
            assert(ggml_env_switch("GGML_CUDA_AR_WIRE_Q8") == false);
        }

        common_params mask_bits;
        argv = {"binary_name", "--no-attn-mask-bits"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), mask_bits, LLAMA_EXAMPLE_SERVER));
        assert(mask_bits.attn_mask_bits == false);
        assert(mask_bits.attn_mask_bits_explicit == true);
    }

    {
        common_params dspark_ad;
        assert(dspark_ad.speculative.draft.dspark_adaptive == false);
        argv = {"binary_name", "--spec-type", "draft-dspark", "--spec-draft-n-max", "7", "--spec-draft-dspark-adaptive"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dspark_ad, LLAMA_EXAMPLE_SERVER));
        assert(dspark_ad.speculative.draft.dspark_adaptive == true);
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-len", "3.4"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
        assert(synth_params.speculative.synth_len == 3.4);
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-rates", "0.8,0.6,0.2"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
        assert(synth_params.speculative.synth_rates == std::vector<double>({0.8, 0.6, 0.2}));
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-len", "3.4x"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
    }

    argv = {"binary_name", "-lm", "none"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_NONE);

    argv = {"binary_name", "-lm", "mmap"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP);

    argv = {"binary_name", "-lm", "mlock"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MLOCK);

    argv = {"binary_name", "-lm", "mmap+mlock"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);

    argv = {"binary_name", "-lm", "dio"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    // multi-value args (CSV)
    argv = {"binary_name", "--lora", "file1.gguf,\"file2,2.gguf\",\"file3\"\"3\"\".gguf\",file4\".gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.lora_adapters.size() == 4);
    assert(params.lora_adapters[0].path == "file1.gguf");
    assert(params.lora_adapters[1].path == "file2,2.gguf");
    assert(params.lora_adapters[2].path == "file3\"3\".gguf");
    assert(params.lora_adapters[3].path == "file4\".gguf");

    {
        std::string ts_exact;
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            ts_exact += (i > 0 ? "," : "") + std::to_string(i + 1);
        }
        common_params p_ts;
        argv = {"binary_name", "-m", "model.gguf", "-ts", ts_exact};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_ts, LLAMA_EXAMPLE_COMMON));
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            assert(p_ts.tensor_split[i] == static_cast<float>(i + 1));
        }

        common_params p_fitt;
        argv = {"binary_name", "-m", "model.gguf", "-fitt", ts_exact};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_fitt, LLAMA_EXAMPLE_COMMON));
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            assert(p_fitt.fit_params_target[i] == static_cast<size_t>(i + 1) * 1024 * 1024);
        }

        std::string ts_too_many = ts_exact + ",99";
        argv = {"binary_name", "-m", "model.gguf", "-ts", ts_too_many};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_ts, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "-m", "model.gguf", "-fitt", ts_too_many};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_fitt, LLAMA_EXAMPLE_COMMON));
    }

// skip this part on windows, because setenv is not supported
#ifdef _WIN32
    printf("test-arg-parser: skip on windows build\n");
#else
    printf("test-arg-parser: test environment variables (valid + invalid usages)\n\n");

    setenv("LLAMA_ARG_THREADS", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "blah.gguf");
    assert(params.cpuparams.n_threads == 1010);

    setenv("LLAMA_ARG_LOAD_MODE", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_LOAD_MODE", "mmap", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP);

    setenv("LLAMA_ARG_LOAD_MODE", "mlock", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MLOCK);

    setenv("LLAMA_ARG_LOAD_MODE", "mmap+mlock", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);

    setenv("LLAMA_ARG_LOAD_MODE", "dio", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    setenv("LLAMA_ARG_SPEC_DRAFT_MTP_ADAPTIVE", "0.25", true);
    {
        common_params adaptive;
        argv = {"binary_name"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), adaptive, LLAMA_EXAMPLE_SERVER));
        assert(adaptive.speculative.draft.mtp_adaptive == 0.25f);
    }
    unsetenv("LLAMA_ARG_SPEC_DRAFT_MTP_ADAPTIVE");

    printf("test-arg-parser: test negated environment variables\n\n");

    setenv("LLAMA_ARG_LOAD_MODE", "none", true);
    setenv("LLAMA_ARG_NO_PERF", "1", true); // legacy format
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_NONE);
    assert(params.no_perf == true);

    printf("test-arg-parser: test environment variables being overwritten\n\n");

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name", "-m", "overwritten.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "overwritten.gguf");
    assert(params.cpuparams.n_threads == 1010);

    printf("test-arg-parser: test the values of an off switch (ggml_env_switch, every *_LEGACY variable)\n\n");

    unsetenv("LLAMA_TEST_SWITCH_LEGACY");
    assert(!ggml_env_switch("LLAMA_TEST_SWITCH_LEGACY"));
    for (const char * off : { "", "0", "00", "false", "No", "OFF", " \t", "0\r", " off\n" }) {
        setenv("LLAMA_TEST_SWITCH_LEGACY", off, true);
        assert(!ggml_env_switch("LLAMA_TEST_SWITCH_LEGACY"));
    }
    for (const char * on : { "1", "2", "-1", "true", "YES", "On", "1\r", " yes ", "enable", "0 0" }) { // the last two with a warning
        setenv("LLAMA_TEST_SWITCH_LEGACY", on, true);
        assert(ggml_env_switch("LLAMA_TEST_SWITCH_LEGACY"));
    }
    unsetenv("LLAMA_TEST_SWITCH_LEGACY");
#endif // _WIN32

    printf("test-arg-parser: test download functions\n\n");
    const char * GOOD_URL = "http://ggml.ai/";
    const char * BAD_URL  = "http://ggml.ai/404";

    {
        printf("test-arg-parser: test good URL\n\n");
        auto res = common_remote_get_content(GOOD_URL, {});
        assert(res.first == 200);
        assert(res.second.size() > 0);
        std::string str(res.second.data(), res.second.size());
        assert(str.find("llama.cpp") != std::string::npos);
    }

    {
        printf("test-arg-parser: test bad URL\n\n");
        auto res = common_remote_get_content(BAD_URL, {});
        assert(res.first == 404);
    }

    {
        printf("test-arg-parser: test max size error\n");
        common_remote_params params;
        params.max_size = 1;
        try {
            common_remote_get_content(GOOD_URL, params);
            assert(false && "it should throw an error");
        } catch (std::exception & e) {
            printf("  expected error: %s\n\n", e.what());
        }
    }

    printf("test-arg-parser: all tests OK\n\n");
}

int main(void) {
    try {
        test();
    } catch (std::exception & e) {
        fprintf(stderr, "test-arg-parser: exception: %s\n", e.what());
        return 1;
    }
    return 0;
}
