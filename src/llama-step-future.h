#pragma once

#include "llama.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <variant>
#include <vector>

struct llama_context;
struct llama_batch_ext;

// Monotonic step identity across one context incarnation and all its microbatches/ranks.
struct llama_step_id {
    uint64_t context_epoch = 0;
    uint64_t generation    = 0;

    bool valid() const noexcept {
        return context_epoch != 0 && generation != 0;
    }

    bool operator==(const llama_step_id & other) const noexcept {
        return context_epoch == other.context_epoch && generation == other.generation;
    }

    bool operator!=(const llama_step_id & other) const noexcept {
        return !(*this == other);
    }

    bool operator<(const llama_step_id & other) const noexcept {
        if (context_epoch != other.context_epoch) {
            return context_epoch < other.context_epoch;
        }
        return generation < other.generation;
    }
};

// Explicit GPU step execution FSM states.
enum llama_step_state : uint8_t {
    LLAMA_STEP_STATE_EMPTY            = 0,
    LLAMA_STEP_STATE_STAGED           = 1,
    LLAMA_STEP_STATE_SUBMITTED        = 2,
    LLAMA_STEP_STATE_H2D_COMPLETE     = 3,
    LLAMA_STEP_STATE_COMPUTE_COMPLETE = 4,
    LLAMA_STEP_STATE_READBACK_READY   = 5,
    LLAMA_STEP_STATE_CONSUMED         = 6,
    LLAMA_STEP_STATE_RETIRED          = 7,
    LLAMA_STEP_STATE_FAILED           = 8,
    LLAMA_STEP_STATE_CANCELLED        = 9,
};

// Host-visible output projection selected before submission.
enum llama_step_output_kind : uint8_t {
    LLAMA_STEP_OUTPUT_NO_HOST         = 0,
    LLAMA_STEP_OUTPUT_COMPACT_VERIFY  = 1,
    LLAMA_STEP_OUTPUT_FULL_LOGITS     = 2,
    LLAMA_STEP_OUTPUT_DRAFT_PROPOSALS = 3,
    LLAMA_STEP_OUTPUT_AUX             = 4,
    LLAMA_STEP_OUTPUT_MIXED           = 5,
};

enum llama_step_aux_kind : uint32_t {
    LLAMA_STEP_AUX_NONE      = 0,
    LLAMA_STEP_AUX_EMBD      = 1u << 0,
    LLAMA_STEP_AUX_EMBD_SEQ  = 1u << 1,
    LLAMA_STEP_AUX_NEXTN     = 1u << 2,
    LLAMA_STEP_AUX_LAYER_INP = 1u << 3,
    LLAMA_STEP_AUX_LENS      = 1u << 4,
    LLAMA_STEP_AUX_SAMPLED   = 1u << 5,
};

enum llama_step_stage : uint8_t {
    LLAMA_STEP_STAGE_NONE     = 0,
    LLAMA_STEP_STAGE_STAGE    = 1,
    LLAMA_STEP_STAGE_SUBMIT   = 2,
    LLAMA_STEP_STAGE_H2D      = 3,
    LLAMA_STEP_STAGE_COMPUTE  = 4,
    LLAMA_STEP_STAGE_READBACK = 5,
    LLAMA_STEP_STAGE_CONSUME  = 6,
    LLAMA_STEP_STAGE_RETIRE   = 7,
};

enum llama_step_recovery : uint8_t {
    LLAMA_STEP_RECOVERY_RETRYABLE      = 0,
    LLAMA_STEP_RECOVERY_NEED_COLD      = 1,
    LLAMA_STEP_RECOVERY_CANCELLED      = 2,
    LLAMA_STEP_RECOVERY_EPOCH_POISONED = 3,
};

enum llama_step_error : int32_t {
    LLAMA_STEP_ERR_NONE                = 0,
    LLAMA_STEP_ERR_INVALID_PLAN        = 1,
    LLAMA_STEP_ERR_INVALID_TRANSITION  = 2,
    LLAMA_STEP_ERR_GENERATION_MISMATCH = 3,
    LLAMA_STEP_ERR_OUTPUT_KIND_MISMATCH = 4,
    LLAMA_STEP_ERR_NOT_READY           = 5,
    LLAMA_STEP_ERR_ALREADY_CONSUMED    = 6,
    LLAMA_STEP_ERR_NO_HOST_OUTPUT      = 7,
    LLAMA_STEP_ERR_LEASES_ACTIVE       = 8,
    LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY = 9,
    LLAMA_STEP_ERR_STEP_FAILED         = 10,
    LLAMA_STEP_ERR_STEP_CANCELLED      = 11,
    LLAMA_STEP_ERR_RANK_FAILURE        = 12,
    LLAMA_STEP_ERR_NOT_FOUND           = 13,
    LLAMA_STEP_ERR_BACKEND_ERROR       = 14,
};

LLAMA_API const char * llama_step_state_name(llama_step_state state) noexcept;
LLAMA_API const char * llama_step_output_kind_name(llama_step_output_kind kind) noexcept;
LLAMA_API const char * llama_step_error_name(llama_step_error err) noexcept;

// Pure transition table check for the GPU step FSM.
LLAMA_API bool llama_step_transition_allowed(
        llama_step_state       from,
        llama_step_state       to,
        llama_step_output_kind output_kind) noexcept;

template<typename T>
struct llama_step_result {
    std::optional<T> value_;
    llama_step_error error_ = LLAMA_STEP_ERR_NONE;

    llama_step_result() = default;

    static llama_step_result success(T && val) {
        llama_step_result res;
        res.value_.emplace(std::move(val));
        res.error_ = LLAMA_STEP_ERR_NONE;
        return res;
    }

    static llama_step_result failure(llama_step_error err) noexcept {
        llama_step_result res;
        res.error_ = err;
        return res;
    }

    bool ok() const noexcept {
        return error_ == LLAMA_STEP_ERR_NONE && value_.has_value();
    }

    explicit operator bool() const noexcept {
        return ok();
    }

    llama_step_error error() const noexcept {
        return error_;
    }

    T & value() & {
        return *value_;
    }

    const T & value() const & {
        return *value_;
    }

    T && value() && {
        return std::move(*value_);
    }
};

// Immutable per-row identity frozen at stage time.
struct llama_step_row_meta {
    uint64_t               slot_generation    = 0;
    uint64_t               committed_frontier = 0;
    uint32_t               spec_round         = 0;
    int32_t                logical_row        = -1;
    int32_t                batch_idx          = -1;
    llama_seq_id           seq_id             = -1;
    llama_pos              pos                = -1;
    llama_step_output_kind row_kind           = LLAMA_STEP_OUTPUT_NO_HOST;
};

// One compact target verdict row; target_logprob is set only when normalized globally.
struct llama_compact_verdict {
    llama_seq_id seq_id         = -1;
    int32_t      logical_row    = -1;
    llama_token  target_token   = LLAMA_TOKEN_NULL;
    float        target_logprob = 0.0f;
    bool         has_logprob    = false;
};

// Sequence-level compact speculative verdict: candidate reply is d[0..n_matched) + next_token.
struct llama_compact_verify_seq_verdict {
    llama_seq_id seq_id            = -1;
    uint32_t     n_matched         = 0;
    uint32_t     n_real_matched    = 0;
    llama_token  next_token        = LLAMA_TOKEN_NULL;
    float        next_token_logprob = 0.0f;
    bool         has_next_token    = false;
    bool         has_next_logprob  = false;
    bool         all_draft_matched = false;
};

struct llama_draft_proposal_row {
    llama_seq_id seq_id      = -1;
    int32_t      logical_row = -1;
    llama_token  token       = LLAMA_TOKEN_NULL;
    float        confidence  = 1.0f;
    float        proposal_q  = 0.0f;
    bool         has_q       = false;
};

static constexpr size_t LLAMA_STEP_MAX_RANKS = 16;

struct llama_step_rank_timing {
    int64_t enqueue_begin_ns   = 0;
    int64_t enqueue_end_ns     = 0;
    int64_t h2d_done_ns        = 0;
    int64_t compute_done_ns    = 0;
    int64_t readback_done_ns   = 0;
    double  device_duration_ms = -1.0;
    bool    participated       = false;
    bool    replayed_graph     = false;
};

struct LLAMA_API llama_step_telemetry {
    uint32_t n_ranks             = 1;
    int64_t  staged_ns           = 0;
    int64_t  submit_begin_ns     = 0;
    int64_t  submit_end_ns       = 0;
    int64_t  h2d_complete_ns     = 0;
    int64_t  compute_complete_ns = 0;
    int64_t  readback_ready_ns   = 0;
    int64_t  inbox_delivered_ns  = 0;
    int64_t  host_taken_ns       = 0;
    int64_t  last_release_ns     = 0;
    int64_t  retired_ns          = 0;
    std::array<llama_step_rank_timing, LLAMA_STEP_MAX_RANKS> ranks = {};

    int64_t enqueue_skew_ns() const noexcept;
    int64_t compute_spread_ns() const noexcept;
    int64_t readback_to_release_ns() const noexcept;
};

// Upward event payloads (notifications only - zero pointers, tensors, streams, or tokens).
struct llama_ev_step_h2d_complete {
    uint64_t rank_mask      = 0;
    size_t   upload_bytes   = 0;
    bool     no_copy_needed = false;
};

struct llama_ev_step_compute_complete {
    uint64_t rank_mask          = 0;
    uint32_t n_microbatches     = 0;
    bool     has_host_output    = false;
    bool     has_device_handoff = false;
};

struct llama_ev_step_compact_verify_ready {
    uint32_t n_rows       = 0;
    uint32_t n_seqs       = 0;
    bool     exact_greedy = true;
};

struct llama_ev_step_logits_ready {
    uint32_t n_rows  = 0;
    int32_t  n_vocab = 0;
};

struct llama_ev_step_draft_proposals_ready {
    uint32_t n_rows     = 0;
    uint32_t n_seqs     = 0;
    bool     has_draw_q = false;
};

struct llama_ev_step_aux_ready {
    uint32_t n_rows    = 0;
    uint32_t aux_flags = 0;
};

struct llama_ev_step_mixed_ready {
    uint32_t n_rows         = 0;
    uint32_t n_compact_rows = 0;
    uint32_t n_full_rows    = 0;
    uint32_t aux_flags      = 0;
};

struct llama_ev_step_failed {
    llama_step_stage    stage            = LLAMA_STEP_STAGE_NONE;
    llama_step_error    error            = LLAMA_STEP_ERR_NONE;
    llama_step_recovery recovery         = LLAMA_STEP_RECOVERY_RETRYABLE;
    int32_t             backend_code     = 0;
    uint64_t            failed_rank_mask = 0;
};

// Wire-compatible aliases matching reports/cpu-gpu-decoupling/02 and 05.
namespace llama_gpu_wire {
using StepId                  = llama_step_id;
using StepH2DComplete         = llama_ev_step_h2d_complete;
using StepComputeComplete     = llama_ev_step_compute_complete;
using StepCompactVerifyReady  = llama_ev_step_compact_verify_ready;
using StepLogitsReady         = llama_ev_step_logits_ready;
using StepDraftProposalsReady = llama_ev_step_draft_proposals_ready;
using StepAuxReady            = llama_ev_step_aux_ready;
using StepMixedReady          = llama_ev_step_mixed_ready;
using StepFailed              = llama_ev_step_failed;
} // namespace llama_gpu_wire

enum llama_step_event_kind : uint8_t {
    LLAMA_STEP_EVENT_H2D_COMPLETE         = 0,
    LLAMA_STEP_EVENT_COMPUTE_COMPLETE     = 1,
    LLAMA_STEP_EVENT_COMPACT_VERIFY_READY = 2,
    LLAMA_STEP_EVENT_LOGITS_READY         = 3,
    LLAMA_STEP_EVENT_DRAFT_PROPOSALS_READY = 4,
    LLAMA_STEP_EVENT_AUX_READY            = 5,
    LLAMA_STEP_EVENT_MIXED_READY          = 6,
    LLAMA_STEP_EVENT_FAILED               = 7,
};

struct llama_step_event_meta {
    llama_step_id        step       = {};
    uint32_t             notice_seq = 0;
    uint64_t             trace_key  = 0;
    int64_t              emitted_ns = 0;
    llama_step_telemetry telemetry  = {};
};

struct LLAMA_API llama_step_event {
    llama_step_event_meta meta;
    std::variant<
        llama_ev_step_h2d_complete,
        llama_ev_step_compute_complete,
        llama_ev_step_compact_verify_ready,
        llama_ev_step_logits_ready,
        llama_ev_step_draft_proposals_ready,
        llama_ev_step_aux_ready,
        llama_ev_step_mixed_ready,
        llama_ev_step_failed> payload;

    llama_step_event_kind kind() const noexcept;
    bool is_host_ready() const noexcept;
    bool is_terminal_failure() const noexcept;
};

struct llama_step_plan {
    uint64_t               trace_key          = 0;
    llama_step_output_kind output_kind        = LLAMA_STEP_OUTPUT_NO_HOST;
    uint32_t               aux_flags          = LLAMA_STEP_AUX_NONE;
    uint32_t               n_tokens           = 0;
    uint32_t               n_outputs          = 0;
    int32_t                n_vocab            = 0;
    uint32_t               n_ranks            = 1;
    uint64_t               h2d_rank_mask      = 1;
    uint64_t               compute_rank_mask  = 1;
    uint64_t               readback_rank_mask = 0;
    size_t                 upload_bytes       = 0;
    bool                   no_h2d_copy_needed = false;
    bool                   has_device_handoff = false;
    bool                   exact_greedy       = false;
    bool                   serial_lane        = false;
    std::vector<llama_step_row_meta> rows;
};

// Internal frozen host payload bound by the executor before publishing ReadbackReady.
struct llama_step_host_payload {
    int32_t                              n_vocab         = 0;
    uint32_t                             n_rows          = 0;
    const float *                        full_logits     = nullptr;
    size_t                               full_logits_cap = 0;
    const float *                        aux_embd        = nullptr;
    size_t                               aux_embd_width  = 0;
    const float *                        aux_nextn       = nullptr;
    size_t                               aux_nextn_width = 0;
    const float *                        aux_layer_inp   = nullptr;
    size_t                               aux_layer_width = 0;
    const float *                        aux_lens        = nullptr;
    size_t                               aux_lens_width  = 0;
    std::vector<llama_step_row_meta>     rows;
    std::vector<llama_compact_verdict>   compact_verdicts;
    std::vector<llama_draft_proposal_row> draft_proposals;
    std::function<bool(uint32_t, llama_sampling_row &)> sampling_row_reader;
};

struct llama_step_record;
class llama_step_executor;
class llama_step_future;

// Move-only device consumer lease (e.g. DSpark feature ring handoff) without host access.
class LLAMA_API llama_device_handoff_lease {
    friend class llama_step_executor;
    friend class llama_step_future;

    std::shared_ptr<llama_step_record> record_;
    llama_step_id                      producer_id_     = {};
    llama_seq_id                       seq_id_          = -1;
    int32_t                            first_row_       = 0;
    int32_t                            n_rows_          = 0;
    int64_t                            ring_dst_row_    = -1;
    uint64_t                           ring_generation_ = 0;
    ggml_backend_event_t               dep_event_       = nullptr;

    llama_device_handoff_lease(
            std::shared_ptr<llama_step_record> record,
            llama_step_id                      producer_id,
            llama_seq_id                       seq_id,
            int32_t                            first_row,
            int32_t                            n_rows,
            int64_t                            ring_dst_row,
            uint64_t                           ring_generation,
            ggml_backend_event_t               dep_event) noexcept;

public:
    llama_device_handoff_lease() noexcept = default;
    ~llama_device_handoff_lease() noexcept;

    llama_device_handoff_lease(const llama_device_handoff_lease &) = delete;
    llama_device_handoff_lease & operator=(const llama_device_handoff_lease &) = delete;

    llama_device_handoff_lease(llama_device_handoff_lease && other) noexcept;
    llama_device_handoff_lease & operator=(llama_device_handoff_lease && other) noexcept;

    bool                 valid() const noexcept;
    llama_step_id        producer_id() const noexcept { return producer_id_; }
    llama_seq_id         seq_id() const noexcept { return seq_id_; }
    int32_t              first_row() const noexcept { return first_row_; }
    int32_t              n_rows() const noexcept { return n_rows_; }
    int64_t              ring_dst_row() const noexcept { return ring_dst_row_; }
    uint64_t             ring_generation() const noexcept { return ring_generation_; }
    ggml_backend_event_t dep_event() const noexcept { return dep_event_; }

    void release() noexcept;
};

// Generation-checked RAII lease granting read-only access to frozen host outputs.
// Dropping the last lease transitions Consumed -> Retired and releases output storage.
class LLAMA_API llama_host_output_lease {
    friend class llama_step_future;

    std::shared_ptr<llama_step_record> record_;
    llama_step_id                      expected_id_   = {};
    llama_step_output_kind             expected_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;

    llama_host_output_lease(
            std::shared_ptr<llama_step_record> record,
            llama_step_id                      expected_id,
            llama_step_output_kind             expected_kind) noexcept;

    bool check_generation_locked() const noexcept;

public:
    llama_host_output_lease() noexcept = default;
    ~llama_host_output_lease() noexcept;

    llama_host_output_lease(const llama_host_output_lease &) = delete;
    llama_host_output_lease & operator=(const llama_host_output_lease &) = delete;

    llama_host_output_lease(llama_host_output_lease && other) noexcept;
    llama_host_output_lease & operator=(llama_host_output_lease && other) noexcept;

    bool                   valid() const noexcept;
    llama_step_id          id() const noexcept { return expected_id_; }
    llama_step_output_kind output_kind() const noexcept { return expected_kind_; }
    uint32_t               n_rows() const noexcept;

    // Mint an additional counted reader pin on the same immutable generation.
    [[nodiscard]] llama_host_output_lease fork_reader() const &;
    llama_host_output_lease fork_reader() const && = delete;

    const llama_step_row_meta * row_meta(uint32_t row_idx) const & noexcept;
    const llama_step_row_meta * row_meta(uint32_t row_idx) const && = delete;

    bool read_compact_verdict(uint32_t row_idx, llama_compact_verdict & out) const & noexcept;
    bool read_compact_verdict(uint32_t row_idx, llama_compact_verdict & out) const && = delete;

    // Evaluate speculative draft tokens [0..n_draft) against frozen compact verdicts for seq_id.
    // Pad positions (pad_mask[i] != 0) may match and be delivered without counting as real drafts.
    bool evaluate_compact_verify_seq(
            llama_seq_id                      seq_id,
            const llama_token *               draft_tokens,
            uint32_t                          n_draft,
            uint32_t                          max_tokens_budget,
            llama_compact_verify_seq_verdict & out,
            const uint8_t *                   pad_mask = nullptr) const & noexcept;
    bool evaluate_compact_verify_seq(
            llama_seq_id, const llama_token *, uint32_t, uint32_t,
            llama_compact_verify_seq_verdict &, const uint8_t * = nullptr) const && = delete;

    const float * full_logits_row(uint32_t row_idx, int32_t * out_n_vocab = nullptr) const & noexcept;
    const float * full_logits_row(uint32_t row_idx, int32_t * out_n_vocab = nullptr) const && = delete;

    bool read_sampling_row(uint32_t row_idx, llama_sampling_row & out) const & noexcept;
    bool read_sampling_row(uint32_t row_idx, llama_sampling_row & out) const && = delete;

    bool read_draft_proposal(uint32_t row_idx, llama_draft_proposal_row & out) const & noexcept;
    bool read_draft_proposal(uint32_t row_idx, llama_draft_proposal_row & out) const && = delete;

    const float * aux_row(llama_step_aux_kind kind, uint32_t row_idx, size_t * out_width = nullptr) const & noexcept;
    const float * aux_row(llama_step_aux_kind kind, uint32_t row_idx, size_t * out_width = nullptr) const && = delete;

    void release() noexcept;
};

// Move-only step future issued exclusively by llama_step_executor::submit().
class LLAMA_API llama_step_future {
    friend class llama_step_executor;

    std::shared_ptr<llama_step_record> record_;
    llama_step_id                      id_          = {};
    llama_step_output_kind             output_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;

    llama_step_future(
            std::shared_ptr<llama_step_record> record,
            llama_step_id                      id,
            llama_step_output_kind             output_kind) noexcept;

public:
    llama_step_future() noexcept = default;
    ~llama_step_future() noexcept;

    llama_step_future(const llama_step_future &) = delete;
    llama_step_future & operator=(const llama_step_future &) = delete;

    llama_step_future(llama_step_future && other) noexcept;
    llama_step_future & operator=(llama_step_future && other) noexcept;

    bool                   valid() const noexcept;
    bool                   is_no_host() const noexcept { return output_kind_ == LLAMA_STEP_OUTPUT_NO_HOST; }
    llama_step_id          id() const noexcept { return id_; }
    llama_step_output_kind output_kind() const noexcept { return output_kind_; }
    llama_step_state       state() const noexcept;

    // Nonblocking claim: requires matching generation, ready event kind, and ReadbackReady state.
    // Mismatched or early events return an error and keep this future intact.
    [[nodiscard]] llama_step_result<llama_host_output_lease> take_ready(const llama_step_event & ev);

    // Explicit blocking wait for this step only; forbidden for NO_HOST steps.
    [[nodiscard]] llama_step_result<llama_host_output_lease> await_host();

    // Acquire a device-only consumer lease (legal for NO_HOST and output-producing steps).
    [[nodiscard]] llama_step_result<llama_device_handoff_lease> take_device_handoff(
            llama_seq_id         seq_id,
            int32_t              first_row,
            int32_t              n_rows,
            int64_t              ring_dst_row = -1,
            uint64_t             ring_generation = 0,
            ggml_backend_event_t dep_event = nullptr) const;

    // Nonblocking discard of an unclaimed future; never waits in destructor.
    void discard() noexcept;
};

// Sole physical executor state machine and event publisher for one context epoch.
class LLAMA_API llama_step_executor {
    friend struct llama_step_record;
    friend class llama_host_output_lease;
    friend class llama_device_handoff_lease;
    friend class llama_step_future;

    struct impl;
    std::unique_ptr<impl> impl_;

public:
    static uint64_t next_context_epoch() noexcept;
    static int64_t  steady_now_ns() noexcept;

    explicit llama_step_executor(uint64_t context_epoch = 0);
    ~llama_step_executor() noexcept;

    llama_step_executor(const llama_step_executor &) = delete;
    llama_step_executor & operator=(const llama_step_executor &) = delete;

    uint64_t context_epoch() const noexcept;

    // Empty -> Staged. Rejects invalid plans or host-output overwrite while readers hold leases.
    [[nodiscard]] llama_step_result<llama_step_id> stage(const llama_step_plan & plan);

    // Staged -> Submitted. Issues the sole move-only llama_step_future for this generation.
    [[nodiscard]] llama_step_result<llama_step_future> submit(
            llama_step_id         id,
            std::function<void()> wait_fn = nullptr);

    // Per-rank enqueue telemetry hook.
    llama_step_error record_rank_enqueue(
            llama_step_id id,
            uint32_t      rank,
            int64_t       begin_ns,
            int64_t       end_ns,
            bool          replayed_graph = false);

    // Multi-rank cut completion hooks (idempotent per rank; failure poisons the step).
    llama_step_error on_rank_h2d_complete(
            llama_step_id id,
            uint32_t      rank,
            bool          ok,
            int64_t       done_ns = 0);

    llama_step_error on_rank_compute_complete(
            llama_step_id id,
            uint32_t      rank,
            bool          ok,
            int64_t       done_ns            = 0,
            double        device_duration_ms = -1.0);

    llama_step_error on_rank_readback_complete(
            llama_step_id id,
            uint32_t      rank,
            bool          ok,
            int64_t       done_ns = 0);

    // Freeze host payload storage/mappings before ReadbackReady publication.
    llama_step_error bind_host_payload(llama_step_id id, llama_step_host_payload && payload);

    // Single-call milestone transitions for folded or serial-lane execution.
    llama_step_error mark_h2d_complete(llama_step_id id, int64_t done_ns = 0);
    llama_step_error mark_compute_complete(llama_step_id id, uint32_t n_microbatches = 1, int64_t done_ns = 0);
    llama_step_error mark_readback_ready(llama_step_id id, llama_step_host_payload && payload, int64_t done_ns = 0);

    llama_step_error fail_step(
            llama_step_id       id,
            llama_step_stage    stage,
            llama_step_error    err,
            llama_step_recovery recovery         = LLAMA_STEP_RECOVERY_RETRYABLE,
            int32_t             backend_code     = 0,
            uint64_t            failed_rank_mask = 0);

    llama_step_error cancel_step(llama_step_id id);
    llama_step_error mark_drained(llama_step_id id);

    [[nodiscard]] llama_step_result<llama_device_handoff_lease> acquire_device_handoff(
            llama_step_id        id,
            llama_seq_id         seq_id,
            int32_t              first_row,
            int32_t              n_rows,
            int64_t              ring_dst_row    = -1,
            uint64_t             ring_generation = 0,
            ggml_backend_event_t dep_event       = nullptr);

    llama_step_state state(llama_step_id id) const noexcept;
    bool             telemetry(llama_step_id id, llama_step_telemetry & out) const noexcept;
    uint32_t         active_host_lease_count(llama_step_id id) const noexcept;
    uint32_t         active_device_lease_count(llama_step_id id) const noexcept;
    uint32_t         total_active_host_leases() const noexcept;
    bool             has_active_host_readers() const noexcept;
    llama_step_error check_output_storage_writable() const noexcept;

    void set_event_callback(std::function<void(const llama_step_event &)> cb);
    void set_retire_callback(std::function<void(llama_step_id)> cb);

    std::vector<llama_step_event> drain_events();
    bool                          pop_event(llama_step_event & out);
    size_t                        pending_event_count() const noexcept;

    void prune_retired(size_t keep_recent = 64);
};

// Internal context bridges for common/speculative and server composition (not public llama.h ABI).
LLAMA_API uint64_t      llama_context_step_epoch(const struct llama_context * ctx);
LLAMA_API llama_step_id llama_context_last_step_id(const struct llama_context * ctx);
LLAMA_API llama_step_result<llama_step_future>
                        llama_context_decode_async_step(struct llama_context * ctx, const struct llama_batch_ext & batch_inp, uint64_t trace_key = 0);
LLAMA_API llama_step_result<llama_device_handoff_lease>
                        llama_context_acquire_device_handoff(
                                struct llama_context * ctx,
                                llama_seq_id           seq_id,
                                int32_t                first_row,
                                int32_t                n_rows,
                                int64_t                ring_dst_row    = -1,
                                uint64_t               ring_generation = 0);
LLAMA_API bool          llama_context_finish_step_events(struct llama_context * ctx);
LLAMA_API bool          llama_context_has_active_host_readers(const struct llama_context * ctx);
LLAMA_API llama_step_executor * llama_context_step_executor(struct llama_context * ctx);
