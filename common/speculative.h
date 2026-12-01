#pragma once

#include "llama.h"
#include "common.h"

#include <array>
#include <exception>
#include <functional>
#include <vector>

// MTP policy and service-cycle observer. Boundaries precede a round's first draft step, in any common time unit.
struct common_mtp_service {
    static constexpr int history = 5;
    std::array<std::array<double, history>, 2> samples = {};
    std::array<std::array<double, history>, 2> rates = {};
    std::vector<llama_seq_id> batch;
    std::vector<int> batch_drafted, batch_verified, batch_accepted;
    std::array<int, 2> n_samples = {};
    std::array<int, 2> next = {};
    std::array<uint64_t, 2> last = {};
    uint64_t serial = 0;
    llama_seq_id owner = -1;
    int chosen = 0, low = 0, full = 0, realized = 0, verified = 0, accepted = -1;
    double start = 0;

    void invalidate();
    void boundary(llama_seq_id seq, int depth, int low_depth, int full_depth, double now);
    void boundary(const std::vector<llama_seq_id> & seqs, int depth, int low_depth, int full_depth, double now);
    bool complete() const;
    int preferred_depth(int current) const;
    void drafted(llama_seq_id seq, int depth);
    void verify(llama_seq_id seq, int rows);
    void accept(llama_seq_id seq, int count, bool other = false);
    float relative_cost(float fallback) const;
};

// Tests can replace the MTP driver's clock; an empty callback restores the monotonic clock.
void common_mtp_set_clock_for_testing(std::function<double()> clock);

struct common_mtp_depth {
    static constexpr int32_t window = 8;
    static constexpr float keep = 15.0f / 16.0f;
    static constexpr float band = 0.125f;
    int32_t low = 1, depth = 0, rounds = 0;
    int32_t n_drafted = 0, n_verified = 0; // awaited draft length and target batch count (two means replay)
    // Decayed acceptance: first token, extra full-depth tokens, and extra tokens within low depth.
    float first_sum = 0, first_w = 0, extra_sum = 0, extra_w = 0, low_sum = 0;

    void reset(int32_t n_max, int32_t n_min);
    int32_t n_draft(int32_t n_max, bool timed = false) const;
    void observe(int32_t n_max, float cost, int32_t n_accepted, float service_cut = -1);
    void observe(int32_t n_max, float cost, const std::vector<int> & accepted, float service_cut = -1);

private:
    void observe(int32_t n_max, float cost, const int * accepted, size_t count, float service_cut);
};

// Adaptive batch-level DSpark draft depth controller over a discrete rung ladder.
struct common_dspark_depth {
    static constexpr int history = 5;
    static constexpr int32_t moe_banks_max_rows = 256;
    static constexpr int32_t ctx_bucket_tokens = 32768;
    static constexpr int32_t long_ctx_threshold = 131072;
    static constexpr int32_t warmup_period = 8;
    static constexpr int32_t steady_period = 16;
    static constexpr uint64_t timing_ttl = 6 * steady_period;
    static constexpr uint64_t rung_yield_ttl = 8 * steady_period;
    static constexpr float ema_keep = 15.0f / 16.0f;
    static constexpr double hysteresis = 0.05;
    static constexpr double cold_drop_hysteresis = 0.10;
    static constexpr double cold_cost_per_token = 0.06;
    static constexpr double upward_tail_min_p = 0.30;

    std::vector<int32_t> rungs;
    std::vector<float> hits;
    std::vector<float> trials;
    std::vector<float> round_hits;
    std::vector<float> round_trials;
    int32_t round_accept_seqs = 0;

    // per-rung decayed delivered tokens (captures non-causal trimmed-block acceptance differences across rungs)
    std::vector<double> rung_delivered;
    std::vector<double> rung_weight;
    std::vector<uint64_t> last_rung_round;
    std::vector<int32_t> rung_untimed_rounds;
    double round_delivered_sum = 0.0;
    int32_t round_delivered_seqs = 0;
    int round_delivered_rung = -1;

    std::vector<std::array<double, history>> samples;
    std::vector<int> n_samples;
    std::vector<int> next_sample;
    std::vector<uint64_t> last_sample_round;
    std::vector<std::pair<size_t, int>> seen_shapes;

    int cur_rung = 0;
    int probe_dir = -1;
    uint64_t round_serial = 0;
    int32_t rounds_in_regime = 0;
    int32_t rounds_since_probe = 0;
    size_t timing_n_active = 0;
    int32_t timing_ctx_bucket = -1;

    std::vector<llama_seq_id> active_members;
    std::vector<int32_t> active_accepted;
    int active_rung = -1;
    int32_t active_drafted = 0;
    double active_start = 0.0;
    bool active_verified_pure = false;
    int active_verify_count = 0;

    void reset(int32_t n_max, int32_t n_min);
    bool enabled() const { return !rungs.empty(); }
    void invalidate_round();
    void flush_ema();
    int32_t begin_round(const std::vector<llama_seq_id> & members, llama_pos max_pos, int32_t slot_n_max,
            double now, int32_t n_generating = 0);
    void observe_verify(const std::vector<llama_seq_id> & row_seqs, bool has_embd);
    void observe_accept(llama_seq_id seq_id, int32_t n_drafted, int32_t n_checked, int32_t n_accepted,
            bool is_replay = false, bool is_other = false);
    void observe_accept_verified(llama_seq_id seq_id, int32_t drafted, int32_t checked,
            int32_t verified_rows, int32_t verify_passes, int32_t n_accepted, bool is_other = false);
    double expected_tokens(int32_t d) const;
    double rung_expected_tokens(int rung) const;
    double median_time(int rung) const;
    bool round_complete() const;
};

struct common_speculative;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// true when path is an Inkling 2 DSpark draft GGUF (dflash arch with markov_rank and markov_w1.weight)
bool common_speculative_is_inkling2_dspark_gguf(const std::string & path, bool require_own_head = false);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

common_params common_base_params_to_speculative(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// the most tokens a sequence may draft this round: what its context has room for past the next token (n_room), what
// the batch gives each of the n_generating sequences (n_per_seq), and one less than the tokens its request may still
// emit (n_remaining, -1 when it has no limit) unless it verifies with other sequences in a target that keeps each
// sequence's rollback rows in one ubatch, where a shorter draft would split the verification into a pass per sequence
int32_t common_speculative_draft_limit(
        const llama_context * ctx_tgt, int32_t n_generating, int32_t n_room, int32_t n_remaining, int32_t n_per_seq);

struct common_sampler;

// samples a sequence's verification rows (idxs: the row of the token before its draft, then one row per draft token)
// and keeps the prefix of its draft the target agrees with, then the target's own next token, as
// common_sampler_sample_and_accept_n does, but no more than n_remaining tokens, what its request may still emit (-1 when
// it has no limit): draft rows past the output limit roll back as rejected ones
std::vector<llama_token> common_speculative_sample_and_accept(
        common_sampler * smpl, llama_context * ctx_tgt, const std::vector<int> & idxs, const llama_tokens & draft,
        int32_t n_remaining, const std::function<void(size_t, llama_token)> & on_sample = nullptr);

// common_speculative_sample_and_accept for a draft that came with its distribution of each token (draft_q): the tokens
// it checks are kept by rejection sampling (common_sampler_sample_and_accept_n_rejection)
std::vector<llama_token> common_speculative_sample_and_accept_rejection(
        common_sampler * smpl, llama_context * ctx_tgt, const std::vector<int> & idxs, const llama_tokens & draft,
        const std::vector<std::vector<llama_token_data>> & draft_q, int32_t n_remaining);

// the draft tokens a sequence checks: all n_draft, or the n_remaining - 1 its output limit leaves
size_t common_speculative_n_check(size_t n_draft, int32_t n_remaining);

// One sequence of common_speculative_sample_and_accept_batch: its sampler, its draft, and its draft.size() + 1
// verification rows from the completed step.
struct common_speculative_verify {
    common_sampler *                smpl        = nullptr;
    const llama_tokens *            draft       = nullptr;
    std::vector<llama_sampling_row> rows;
    int32_t                         n_remaining = -1;

    // the draft's distribution per token: the sequence is verified by rejection sampling, else by sampling and matching
    const std::vector<std::vector<llama_token_data>> * draft_q = nullptr;

    std::vector<llama_token> accepted; // what common_speculative_sample_and_accept returns for it
    std::exception_ptr       error;    // or what it threw
};

// Verify one sequence with rows retained by the caller's step result.
void common_speculative_sample_and_accept_rows(
        const llama_vocab * vocab, common_speculative_verify & seq, bool token_only,
        const std::function<void(size_t, llama_token)> & on_sample = nullptr);

// common_speculative_sample_and_accept (or, with draft_q, common_speculative_sample_and_accept_rejection) for the
// sequences of a step side by side, on n_threads threads or fewer. Each keeps the tokens it keeps verified alone: a
// thread reads fetched rows and changes only its sequence's sampler.
void common_speculative_sample_and_accept_batch(
        const llama_vocab * vocab, std::vector<common_speculative_verify> & seqs, int n_threads);

// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash2 sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // the target's temp and seed, read only when the drafter samples probabilistically
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;

    // the sequence's own sampler, or nullptr. With a coupled chain (common_params_sampling::coupled) the MTP drafter
    // proposes each token as that chain would draw it from the head's candidates (common_sampler_sample_coupled), with
    // the noise the target then draws the position with; otherwise the head's top token
    struct common_sampler * smpl = nullptr;

    // tokens the request may still emit (-1 when unlimited), so adaptive drafters ignore unverified tail rows
    int32_t n_remaining = -1;

    // total generating slots in this step (including non-drafting slots), for batch row budgeting
    int32_t n_generating = 0;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// the sequence stopped generating (slot released): a decode-only MTP head stops feeding it until the next begin
void common_speculative_end(common_speculative * spec, llama_seq_id seq_id);

// process the batch and update the internal state of the speculative context
// Negative seq_id entries are skipped without shifting the other target feature indices.
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// flush any deferred draft-context catch-up work after verification acceptance is known
bool common_speculative_flush(common_speculative * spec);

// true when the drafter already populated ctx_dft at pos0 during draft step 0 and wants it kept
bool common_speculative_keep_draft_step0(const common_speculative * spec, llama_seq_id seq_id, llama_pos pos0);

// true when an Inkling DSpark adaptive depth controller is active
bool common_speculative_dspark_adaptive(const common_speculative * spec);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
