#include "llama-step-future.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <variant>
#include <unordered_map>
#include <utility>

namespace {

static uint64_t rank_all_mask(uint32_t n_ranks) noexcept {
    if (n_ranks == 0) {
        return 0;
    }
    return n_ranks >= 64 ? ~uint64_t(0) : ((uint64_t(1) << n_ranks) - 1);
}

static bool compute_reached(llama_step_state st) noexcept {
    return st == LLAMA_STEP_STATE_COMPUTE_COMPLETE || st == LLAMA_STEP_STATE_READBACK_READY ||
           st == LLAMA_STEP_STATE_CONSUMED || st == LLAMA_STEP_STATE_RETIRED;
}

struct rank_cut_fold {
    uint64_t expected_mask  = 0;
    uint64_t completed_mask = 0;
    uint64_t failed_mask    = 0;
    bool     sealed         = false;
    bool     satisfied      = false;
};

struct executor_shared {
    uint64_t                          context_epoch = 0;
    // A standalone executor owns its lease book. A llama_context injects its own, which must outlive every lease.
    std::unique_ptr<llama_lease_book> owned_lease_book;
    llama_lease_book *                lease_book = nullptr;

};

// Default pools of a standalone executor: one compact slab, one full slab and one device bank, sized so no plan is refused for size.
static constexpr size_t   DEFAULT_SLAB_BYTES = size_t(1) << 30;
static constexpr uint32_t DEFAULT_SLAB_ROWS  = 1u << 20;

static llama_step_demand make_demand(const llama_step_plan & plan, const llama_lease_book & book, uint64_t op) {
    llama_step_demand d;
    d.operation          = op;
    d.required_rank_mask = plan.compute_rank_mask;
    d.readback_rank_mask = plan.readback_rank_mask;
    if (plan.output_kind != LLAMA_STEP_OUTPUT_NO_HOST) {
        bool compact = plan.output_kind == LLAMA_STEP_OUTPUT_COMPACT_VERIFY ||
                       plan.output_kind == LLAMA_STEP_OUTPUT_DRAFT_PROPOSALS;
        if (plan.output_pool == LLAMA_STEP_POOL_COMPACT) {
            compact = true;
        } else if (plan.output_pool == LLAMA_STEP_POOL_FULL) {
            compact = false;
        } else if (compact && !book.has_output_pool(false)) {
            compact = false;
        }
        if (compact) {
            d.need_compact_output  = true;
            d.compact_output_bytes = plan.output_bytes;
            d.compact_output_rows  = plan.n_outputs;
        } else {
            d.need_full_output  = true;
            d.full_output_bytes = plan.output_bytes;
            d.full_output_rows  = plan.n_outputs;
        }
    }
    if (plan.has_device_handoff || plan.device_bank_bytes > 0) {
        d.need_device_bank  = true;
        d.device_bank_bytes = std::max<size_t>(plan.device_bank_bytes, 1);
    }
    return d;
}

} // namespace

struct llama_step_record {
    std::shared_ptr<executor_shared> shared;
    llama_step_id                    id = {};
    llama_step_plan                  plan;

    mutable std::mutex      mtx;
    std::condition_variable cv;

    llama_step_state    state             = LLAMA_STEP_STATE_EMPTY;
    llama_step_error    terminal_error    = LLAMA_STEP_ERR_NONE;
    llama_step_stage    terminal_stage    = LLAMA_STEP_STAGE_NONE;
    llama_step_recovery terminal_recovery = LLAMA_STEP_RECOVERY_RETRYABLE;
    int32_t             backend_code      = 0;

    uint32_t n_microbatches  = 1;

    bool was_submitted     = false;
    bool claimed           = false;
    bool future_discarded  = false;
    bool drained           = false;
    bool payload_frozen    = false;
    bool delivery_dropped  = false;

    // Physical resources of this step. The grant is held from staging until submission, the bundle after.
    llama_step_grant                  grant;
    llama_submitted_step              bundle;
    std::optional<llama_resource_use> out_use;
    std::optional<llama_resource_use> bank_use;
    std::vector<int32_t>              row_by_batch;

    rank_cut_fold h2d_fold;
    rank_cut_fold compute_fold;
    rank_cut_fold readback_fold;

    llama_step_telemetry    telemetry;
    llama_step_host_payload payload;
    std::function<void()>   wait_host_fn;
    std::function<void()>   wait_compute_fn;

    llama_lease_book * book() const noexcept {
        return shared ? shared->lease_book : nullptr;
    }

    uint32_t host_readers_locked() const noexcept {
        return (out_use && book()) ? book()->output_active_reader_count_for(*out_use) : 0;
    }

    uint32_t device_readers_locked() const noexcept {
        return (bank_use && book()) ? book()->device_bank_reader_count_for(*bank_use) : 0;
    }

    void rebuild_row_map_locked() {
        row_by_batch.clear();
        const auto & rows = !payload.rows.empty() ? payload.rows : plan.rows;
        int32_t max_idx = -1;
        for (const auto & r : rows) {
            max_idx = std::max(max_idx, r.batch_idx);
        }
        row_by_batch.assign((size_t) (max_idx + 1), -1);
        for (size_t i = 0; i < rows.size(); ++i) {
            if (rows[i].batch_idx >= 0) {
                row_by_batch[(size_t) rows[i].batch_idx] = (int32_t) i;
            }
        }
    }

    // Receipts name the physical use, so a rank fact can only reach the storage this step actually bound.
    void observe_h2d_locked(uint64_t mask) noexcept {
        if (auto * b = book()) {
            for (uint32_t i = 0; i < bundle.upload_count; ++i) {
                b->observe(llama_backend_publisher::make(bundle.upload_uses[i], llama_backend_fact::h2d_done, mask));
            }
        }
    }

    void observe_compute_locked(uint64_t mask) noexcept {
        if (auto * b = book()) {
            if (bank_use) {
                b->observe(llama_backend_publisher::make(*bank_use, llama_backend_fact::compute_done, mask));
            }
            if (out_use) {
                b->observe(llama_backend_publisher::make(*out_use, llama_backend_fact::compute_done, mask));
            }
        }
    }

    void observe_readback_locked(uint64_t mask) noexcept {
        if (auto * b = book(); b && out_use) {
            b->observe(llama_backend_publisher::make(*out_use, llama_backend_fact::readback_done, mask));
        }
    }

    // The result was handed over or dropped: the storage is reusable once the last reader is gone.
    void end_delivery_locked() noexcept {
        if (delivery_dropped) {
            return;
        }
        delivery_dropped = true;
        if (auto * b = book(); b && out_use) {
            b->drop_output_delivery_claim(*out_use);
        }
    }

    // The devices no longer touch this step's storage (failure, cancel or shutdown after a drain).
    void release_drained_locked() noexcept {
        if (auto * b = book()) {
            b->release_drained_step(bundle);
        }
        delivery_dropped = true;
    }

    // A device consumer may take the producer rows from the moment the step is issued until another step rebinds the bank
    // (the lease book refuses a pin of a superseded generation). A step that finished well (even one that already retired,
    // a NO_HOST step retires at compute complete) still qualifies; a failed or cancelled one never does.
    bool handoff_possible_locked() const noexcept {
        switch (state) {
            case LLAMA_STEP_STATE_SUBMITTED:
            case LLAMA_STEP_STATE_H2D_COMPLETE:
            case LLAMA_STEP_STATE_COMPUTE_COMPLETE:
            case LLAMA_STEP_STATE_READBACK_READY:
            case LLAMA_STEP_STATE_CONSUMED:
                return true;
            case LLAMA_STEP_STATE_RETIRED:
                return terminal_error == LLAMA_STEP_ERR_NONE;
            default:
                return false;
        }
    }

    void try_retire_locked(int64_t now_ns) {
        if (state == LLAMA_STEP_STATE_RETIRED) {
            return;
        }
        if (host_readers_locked() != 0 || device_readers_locked() != 0) {
            return;
        }
        if (state == LLAMA_STEP_STATE_CONSUMED) {
            state = LLAMA_STEP_STATE_RETIRED;
        } else if (state == LLAMA_STEP_STATE_FAILED && drained) {
            state = LLAMA_STEP_STATE_RETIRED;
        } else if (state == LLAMA_STEP_STATE_CANCELLED && (!was_submitted || drained)) {
            state = LLAMA_STEP_STATE_RETIRED;
        } else {
            return;
        }
        telemetry.retired_ns = now_ns;
        payload = {};
        payload_frozen = false;
        wait_host_fn = nullptr;
        wait_compute_fn = nullptr;
        cv.notify_all();
    }

    // Advance milestones in strict causal order using latched cut facts. Resource receipts were observed by the caller first,
    // so a state a reader can see is never ahead of the storage state.
    void advance_milestones_locked(int64_t now_ns) {
        if (state == LLAMA_STEP_STATE_FAILED || state == LLAMA_STEP_STATE_CANCELLED || state == LLAMA_STEP_STATE_RETIRED) {
            return;
        }

        if (state == LLAMA_STEP_STATE_SUBMITTED && (h2d_fold.satisfied || plan.no_h2d_copy_needed)) {
            state = LLAMA_STEP_STATE_H2D_COMPLETE;
            telemetry.h2d_complete_ns = now_ns;
        }

        if (state == LLAMA_STEP_STATE_H2D_COMPLETE && compute_fold.satisfied) {
            state = LLAMA_STEP_STATE_COMPUTE_COMPLETE;
            telemetry.compute_complete_ns = now_ns;
        }

        if (state == LLAMA_STEP_STATE_COMPUTE_COMPLETE) {
            if (plan.output_kind == LLAMA_STEP_OUTPUT_NO_HOST) {
                state = LLAMA_STEP_STATE_CONSUMED;
                try_retire_locked(now_ns);
            } else if (readback_fold.satisfied && payload_frozen) {
                state = LLAMA_STEP_STATE_READBACK_READY;
                telemetry.readback_ready_ns = now_ns;
                if (future_discarded) {
                    end_delivery_locked();
                    state = LLAMA_STEP_STATE_CONSUMED;
                    try_retire_locked(now_ns);
                }
            }
        }
        cv.notify_all();
    }

    llama_step_error fail_locked(
            llama_step_stage                stage,
            llama_step_error                err,
            llama_step_recovery             recovery,
            int32_t                         code,
            uint64_t                        bad_rank_mask,
            int64_t                         now_ns) {
        if (!llama_step_transition_allowed(state, LLAMA_STEP_STATE_FAILED, plan.output_kind)) {
            return LLAMA_STEP_ERR_INVALID_TRANSITION;
        }
        const bool before_submit = (state == LLAMA_STEP_STATE_STAGED);
        state             = LLAMA_STEP_STATE_FAILED;
        terminal_stage    = stage;
        terminal_error    = err == LLAMA_STEP_ERR_NONE ? LLAMA_STEP_ERR_STEP_FAILED : err;
        terminal_recovery = recovery;
        backend_code      = code;
        telemetry.failed_rank_mask |= bad_rank_mask;
        if (before_submit) {
            // Nothing reached a device: giving the grant back frees every bound slot at once.
            grant   = llama_step_grant();
            drained = true;
        }
        try_retire_locked(now_ns);
        cv.notify_all();
        return LLAMA_STEP_ERR_NONE;
    }
};

//
// Naming and transition table
//

const char * llama_step_state_name(llama_step_state state) noexcept {
    switch (state) {
        case LLAMA_STEP_STATE_EMPTY:            return "Empty";
        case LLAMA_STEP_STATE_STAGED:           return "Staged";
        case LLAMA_STEP_STATE_SUBMITTED:        return "Submitted";
        case LLAMA_STEP_STATE_H2D_COMPLETE:     return "H2DComplete";
        case LLAMA_STEP_STATE_COMPUTE_COMPLETE: return "ComputeComplete";
        case LLAMA_STEP_STATE_READBACK_READY:   return "ReadbackReady";
        case LLAMA_STEP_STATE_CONSUMED:         return "Consumed";
        case LLAMA_STEP_STATE_RETIRED:          return "Retired";
        case LLAMA_STEP_STATE_FAILED:           return "Failed";
        case LLAMA_STEP_STATE_CANCELLED:        return "Cancelled";
    }
    return "Unknown";
}

const char * llama_step_output_kind_name(llama_step_output_kind kind) noexcept {
    switch (kind) {
        case LLAMA_STEP_OUTPUT_NO_HOST:         return "NoHost";
        case LLAMA_STEP_OUTPUT_COMPACT_VERIFY:  return "CompactVerify";
        case LLAMA_STEP_OUTPUT_FULL_LOGITS:     return "FullLogits";
        case LLAMA_STEP_OUTPUT_DRAFT_PROPOSALS: return "DraftProposals";
        case LLAMA_STEP_OUTPUT_AUX:             return "Aux";
        case LLAMA_STEP_OUTPUT_MIXED:           return "Mixed";
    }
    return "Unknown";
}

const char * llama_step_error_name(llama_step_error err) noexcept {
    switch (err) {
        case LLAMA_STEP_ERR_NONE:                 return "None";
        case LLAMA_STEP_ERR_INVALID_PLAN:         return "InvalidPlan";
        case LLAMA_STEP_ERR_INVALID_TRANSITION:   return "InvalidTransition";
        case LLAMA_STEP_ERR_GENERATION_MISMATCH:  return "GenerationMismatch";
        case LLAMA_STEP_ERR_OUTPUT_KIND_MISMATCH: return "OutputKindMismatch";
        case LLAMA_STEP_ERR_NOT_READY:            return "NotReady";
        case LLAMA_STEP_ERR_ALREADY_CONSUMED:     return "AlreadyConsumed";
        case LLAMA_STEP_ERR_NO_HOST_OUTPUT:       return "NoHostOutput";
        case LLAMA_STEP_ERR_LEASES_ACTIVE:        return "LeasesActive";
        case LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY:  return "OutputStorageBusy";
        case LLAMA_STEP_ERR_STEP_FAILED:          return "StepFailed";
        case LLAMA_STEP_ERR_STEP_CANCELLED:       return "StepCancelled";
        case LLAMA_STEP_ERR_RANK_FAILURE:         return "RankFailure";
        case LLAMA_STEP_ERR_NOT_FOUND:            return "NotFound";
        case LLAMA_STEP_ERR_BACKEND_ERROR:        return "BackendError";
        case LLAMA_STEP_ERR_COLD_GROWTH_REQUIRED: return "ColdGrowthRequired";
        case LLAMA_STEP_ERR_RESOURCE_BUSY:        return "ResourceBusy";
    }
    return "Unknown";
}

bool llama_step_transition_allowed(
        llama_step_state       from,
        llama_step_state       to,
        llama_step_output_kind output_kind) noexcept {
    const bool has_host = output_kind != LLAMA_STEP_OUTPUT_NO_HOST;
    switch (from) {
        case LLAMA_STEP_STATE_EMPTY:
            return to == LLAMA_STEP_STATE_STAGED;
        case LLAMA_STEP_STATE_STAGED:
            return to == LLAMA_STEP_STATE_SUBMITTED ||
                   to == LLAMA_STEP_STATE_CANCELLED ||
                   to == LLAMA_STEP_STATE_FAILED;
        case LLAMA_STEP_STATE_SUBMITTED:
            return to == LLAMA_STEP_STATE_H2D_COMPLETE ||
                   to == LLAMA_STEP_STATE_FAILED       ||
                   to == LLAMA_STEP_STATE_CANCELLED;
        case LLAMA_STEP_STATE_H2D_COMPLETE:
            return to == LLAMA_STEP_STATE_COMPUTE_COMPLETE ||
                   to == LLAMA_STEP_STATE_FAILED           ||
                   to == LLAMA_STEP_STATE_CANCELLED;
        case LLAMA_STEP_STATE_COMPUTE_COMPLETE:
            if (to == LLAMA_STEP_STATE_READBACK_READY) {
                return has_host;
            }
            if (to == LLAMA_STEP_STATE_CONSUMED) {
                return !has_host;
            }
            return to == LLAMA_STEP_STATE_FAILED ||
                   to == LLAMA_STEP_STATE_CANCELLED;
        case LLAMA_STEP_STATE_READBACK_READY:
            return to == LLAMA_STEP_STATE_CONSUMED ||
                   to == LLAMA_STEP_STATE_CANCELLED;
        case LLAMA_STEP_STATE_CONSUMED:
            return to == LLAMA_STEP_STATE_RETIRED;
        case LLAMA_STEP_STATE_FAILED:
            return to == LLAMA_STEP_STATE_RETIRED;
        case LLAMA_STEP_STATE_CANCELLED:
            return to == LLAMA_STEP_STATE_RETIRED;
        case LLAMA_STEP_STATE_RETIRED:
            return false;
    }
    return false;
}

//
// Telemetry & event helpers
//

int64_t llama_step_telemetry::enqueue_skew_ns() const noexcept {
    int64_t lo = 0;
    int64_t hi = 0;
    bool found = false;
    const uint32_t count = std::min<uint32_t>(n_ranks, (uint32_t) LLAMA_STEP_MAX_RANKS);
    for (uint32_t r = 0; r < count; ++r) {
        if (!ranks[r].participated || ranks[r].enqueue_begin_ns <= 0 || ranks[r].enqueue_end_ns <= 0) {
            continue;
        }
        if (!found) {
            lo = ranks[r].enqueue_begin_ns;
            hi = ranks[r].enqueue_end_ns;
            found = true;
        } else {
            lo = std::min(lo, ranks[r].enqueue_begin_ns);
            hi = std::max(hi, ranks[r].enqueue_end_ns);
        }
    }
    return found && hi >= lo ? (hi - lo) : 0;
}

int64_t llama_step_telemetry::compute_spread_ns() const noexcept {
    int64_t lo = 0;
    int64_t hi = 0;
    bool found = false;
    const uint32_t count = std::min<uint32_t>(n_ranks, (uint32_t) LLAMA_STEP_MAX_RANKS);
    for (uint32_t r = 0; r < count; ++r) {
        if (!ranks[r].participated || ranks[r].compute_done_ns <= 0) {
            continue;
        }
        if (!found) {
            lo = hi = ranks[r].compute_done_ns;
            found = true;
        } else {
            lo = std::min(lo, ranks[r].compute_done_ns);
            hi = std::max(hi, ranks[r].compute_done_ns);
        }
    }
    return found && hi >= lo ? (hi - lo) : 0;
}

int64_t llama_step_telemetry::readback_to_release_ns() const noexcept {
    if (readback_ready_ns <= 0 || last_release_ns < readback_ready_ns) {
        return 0;
    }
    return last_release_ns - readback_ready_ns;
}

//
// llama_device_handoff_lease
//

llama_device_handoff_lease::llama_device_handoff_lease(
        std::shared_ptr<llama_step_record> record,
        llama_resource_use                 bank_use,
        llama_step_id                      producer_id,
        llama_seq_id                       seq_id,
        int32_t                            first_row,
        int32_t                            n_rows,
        int64_t                            ring_dst_row,
        uint64_t                           ring_generation,
        ggml_backend_event_t               dep_event) noexcept
    : record_(std::move(record))
    , bank_use_(bank_use)
    , bank_pinned_(true)
    , producer_id_(producer_id)
    , seq_id_(seq_id)
    , first_row_(first_row)
    , n_rows_(n_rows)
    , ring_dst_row_(ring_dst_row)
    , ring_generation_(ring_generation)
    , dep_event_(dep_event) {}

llama_device_handoff_lease::~llama_device_handoff_lease() noexcept {
    release();
}

llama_device_handoff_lease::llama_device_handoff_lease(llama_device_handoff_lease && other) noexcept
    : record_(std::move(other.record_))
    , bank_use_(other.bank_use_)
    , bank_pinned_(other.bank_pinned_)
    , producer_id_(other.producer_id_)
    , seq_id_(other.seq_id_)
    , first_row_(other.first_row_)
    , n_rows_(other.n_rows_)
    , ring_dst_row_(other.ring_dst_row_)
    , ring_generation_(other.ring_generation_)
    , dep_event_(other.dep_event_) {
    other.bank_pinned_     = false;
    other.producer_id_     = {};
    other.seq_id_          = -1;
    other.first_row_       = 0;
    other.n_rows_          = 0;
    other.ring_dst_row_    = -1;
    other.ring_generation_ = 0;
    other.dep_event_       = nullptr;
}

llama_device_handoff_lease & llama_device_handoff_lease::operator=(llama_device_handoff_lease && other) noexcept {
    if (this != &other) {
        release();
        record_          = std::move(other.record_);
        bank_use_        = other.bank_use_;
        bank_pinned_     = other.bank_pinned_;
        producer_id_     = other.producer_id_;
        seq_id_          = other.seq_id_;
        first_row_       = other.first_row_;
        n_rows_          = other.n_rows_;
        ring_dst_row_    = other.ring_dst_row_;
        ring_generation_ = other.ring_generation_;
        dep_event_       = other.dep_event_;

        other.bank_pinned_     = false;
        other.producer_id_     = {};
        other.seq_id_          = -1;
        other.first_row_       = 0;
        other.n_rows_          = 0;
        other.ring_dst_row_    = -1;
        other.ring_generation_ = 0;
        other.dep_event_       = nullptr;
    }
    return *this;
}

bool llama_device_handoff_lease::valid() const noexcept {
    return record_ != nullptr && producer_id_.valid() && bank_pinned_;
}

void llama_device_handoff_lease::release() noexcept {
    if (!record_) {
        return;
    }
    auto rec = std::move(record_);
    const bool pinned      = bank_pinned_;
    producer_id_     = {};
    bank_pinned_     = false;
    seq_id_          = -1;
    first_row_       = 0;
    n_rows_          = 0;
    ring_dst_row_    = -1;
    ring_generation_ = 0;
    dep_event_       = nullptr;

    if (pinned && rec->book()) {
        rec->book()->release_device_bank_reader(bank_use_);
    }

    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        rec->try_retire_locked(llama_step_executor::steady_now_ns());
        rec->cv.notify_all();
    }
}

//
// llama_host_output_lease
//

llama_host_output_lease::llama_host_output_lease(
        std::shared_ptr<llama_step_record> record,
        llama_cpu_output_lease             slab_lease,
        llama_step_id                      expected_id,
        llama_step_output_kind             expected_kind) noexcept
    : record_(std::move(record))
    , slab_lease_(std::move(slab_lease))
    , expected_id_(expected_id)
    , expected_kind_(expected_kind) {}

llama_host_output_lease::~llama_host_output_lease() noexcept {
    release();
}

llama_host_output_lease::llama_host_output_lease(llama_host_output_lease && other) noexcept
    : record_(std::move(other.record_))
    , slab_lease_(std::move(other.slab_lease_))
    , expected_id_(other.expected_id_)
    , expected_kind_(other.expected_kind_) {
    other.expected_id_   = {};
    other.expected_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;
}

llama_host_output_lease & llama_host_output_lease::operator=(llama_host_output_lease && other) noexcept {
    if (this != &other) {
        release();
        record_        = std::move(other.record_);
        slab_lease_    = std::move(other.slab_lease_);
        expected_id_   = other.expected_id_;
        expected_kind_ = other.expected_kind_;
        other.expected_id_   = {};
        other.expected_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;
    }
    return *this;
}

bool llama_host_output_lease::check_generation_locked() const noexcept {
    return record_ != nullptr &&
           slab_lease_.active() &&
           expected_id_.valid() &&
           record_->id == expected_id_ &&
           record_->plan.output_kind == expected_kind_ &&
           record_->state == LLAMA_STEP_STATE_CONSUMED &&
           record_->payload_frozen;
}

bool llama_host_output_lease::valid() const noexcept {
    if (!record_ || !expected_id_.valid()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(record_->mtx);
    return check_generation_locked();
}

uint32_t llama_host_output_lease::n_rows() const noexcept {
    if (!record_) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(record_->mtx);
    if (!check_generation_locked()) {
        return 0;
    }
    return record_->payload.n_rows;
}

llama_host_output_lease llama_host_output_lease::fork_reader() const & {
    if (!record_) {
        return {};
    }
    std::lock_guard<std::mutex> lock(record_->mtx);
    if (!check_generation_locked() || !record_->out_use || !record_->book()) {
        return {};
    }
    auto extra = record_->book()->acquire_output_read_lease(*record_->out_use);
    if (!extra) {
        return {};
    }
    return llama_host_output_lease(record_, std::move(*extra), expected_id_, expected_kind_);
}

const llama_step_row_meta * llama_host_output_lease::row_meta(uint32_t row_idx) const & noexcept {
    if (!record_) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(record_->mtx);
    if (!check_generation_locked()) {
        return nullptr;
    }
    const auto & rows = !record_->payload.rows.empty() ? record_->payload.rows : record_->plan.rows;
    if (row_idx >= rows.size()) {
        return nullptr;
    }
    return &rows[row_idx];
}

int32_t llama_host_output_lease::row_for_batch_idx(int32_t batch_idx) const & noexcept {
    if (!record_ || batch_idx < 0) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(record_->mtx);
    if (!check_generation_locked() || (size_t) batch_idx >= record_->row_by_batch.size()) {
        return -1;
    }
    return record_->row_by_batch[(size_t) batch_idx];
}

bool llama_host_output_lease::read_compact_verdict(uint32_t row_idx, llama_compact_verdict & out) const & noexcept {
    if (!record_) {
        return false;
    }
    std::lock_guard<std::mutex> lock(record_->mtx);
    if (!check_generation_locked()) {
        return false;
    }
    if (expected_kind_ != LLAMA_STEP_OUTPUT_COMPACT_VERIFY && expected_kind_ != LLAMA_STEP_OUTPUT_MIXED) {
        return false;
    }
    if (row_idx >= record_->payload.compact_verdicts.size()) {
        return false;
    }
    const auto & v = record_->payload.compact_verdicts[row_idx];
    if (v.target_token == LLAMA_TOKEN_NULL) {
        return false;
    }
    out = v;
    return true;
}

bool llama_host_output_lease::evaluate_compact_verify_seq(
        llama_seq_id                      seq_id,
        const llama_token *               draft_tokens,
        uint32_t                          n_draft,
        uint32_t                          max_tokens_budget,
        llama_compact_verify_seq_verdict & out,
        const uint8_t *                   pad_mask) const & noexcept {
    out = {};
    out.seq_id = seq_id;
    if (!record_ || (n_draft > 0 && draft_tokens == nullptr)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(record_->mtx);
    if (!check_generation_locked()) {
        return false;
    }
    if (expected_kind_ != LLAMA_STEP_OUTPUT_COMPACT_VERIFY && expected_kind_ != LLAMA_STEP_OUTPUT_MIXED) {
        return false;
    }

    // Gather frozen verdicts for seq_id in logical verification order.
    std::vector<const llama_compact_verdict *> seq_verdicts;
    seq_verdicts.reserve(n_draft + 1);
    for (const auto & v : record_->payload.compact_verdicts) {
        if (v.seq_id == seq_id) {
            if (v.target_token == LLAMA_TOKEN_NULL) {
                return false;
            }
            seq_verdicts.push_back(&v);
        }
    }
    if (seq_verdicts.empty() || seq_verdicts.size() < n_draft) {
        return false;
    }
    if (max_tokens_budget == 0) {
        out.all_draft_matched = (n_draft == 0);
        return true;
    }

    for (uint32_t i = 0; i < n_draft; ++i) {
        const auto & v = *seq_verdicts[i];
        if (v.target_token == draft_tokens[i]) {
            out.n_matched++;
            if (pad_mask == nullptr || pad_mask[i] == 0) {
                out.n_real_matched++;
            }
            if (out.n_matched >= max_tokens_budget) {
                out.all_draft_matched = (i + 1 == n_draft);
                return true;
            }
        } else {
            out.next_token         = v.target_token;
            out.next_token_logprob = v.target_logprob;
            out.has_next_token     = true;
            out.has_next_logprob   = v.has_logprob;
            out.all_draft_matched  = false;
            return true;
        }
    }

    out.all_draft_matched = true;
    if (out.n_matched < max_tokens_budget && seq_verdicts.size() > n_draft) {
        const auto & bonus = *seq_verdicts[n_draft];
        out.next_token         = bonus.target_token;
        out.next_token_logprob = bonus.target_logprob;
        out.has_next_token     = true;
        out.has_next_logprob   = bonus.has_logprob;
    }
    return true;
}

const float * llama_host_output_lease::full_logits_row(uint32_t row_idx, int32_t * out_n_vocab) const & noexcept {
    if (!record_) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(record_->mtx);
    if (!check_generation_locked()) {
        return nullptr;
    }
    if (expected_kind_ != LLAMA_STEP_OUTPUT_FULL_LOGITS && expected_kind_ != LLAMA_STEP_OUTPUT_MIXED) {
        return nullptr;
    }
    if (record_->payload.full_logits == nullptr || record_->payload.n_vocab <= 0 || row_idx >= record_->payload.n_rows) {
        return nullptr;
    }
    if (expected_kind_ == LLAMA_STEP_OUTPUT_MIXED) {
        const auto & rows = !record_->payload.rows.empty() ? record_->payload.rows : record_->plan.rows;
        if (row_idx < rows.size() && rows[row_idx].row_kind != LLAMA_STEP_OUTPUT_FULL_LOGITS) {
            return nullptr;
        }
    }
    const size_t offset = (size_t) row_idx * (size_t) record_->payload.n_vocab;
    if (offset + (size_t) record_->payload.n_vocab > record_->payload.full_logits_cap) {
        return nullptr;
    }
    if (out_n_vocab != nullptr) {
        *out_n_vocab = record_->payload.n_vocab;
    }
    return record_->payload.full_logits + offset;
}

bool llama_host_output_lease::read_sampling_row(uint32_t row_idx, llama_sampling_row & out) const & noexcept {
    if (!record_) {
        return false;
    }
    std::lock_guard<std::mutex> lock(record_->mtx);
    if (!check_generation_locked() || !record_->payload.sampling_row_reader || row_idx >= record_->payload.n_rows) {
        return false;
    }
    return record_->payload.sampling_row_reader(row_idx, out);
}

bool llama_host_output_lease::read_sampling_row_for_batch_idx(int32_t batch_idx, llama_sampling_row & out) const & noexcept {
    const int32_t row = row_for_batch_idx(batch_idx);
    return row >= 0 && read_sampling_row((uint32_t) row, out);
}

bool llama_host_output_lease::read_draft_proposal(uint32_t row_idx, llama_draft_proposal_row & out) const & noexcept {
    if (!record_) {
        return false;
    }
    std::lock_guard<std::mutex> lock(record_->mtx);
    if (!check_generation_locked()) {
        return false;
    }
    if (expected_kind_ != LLAMA_STEP_OUTPUT_DRAFT_PROPOSALS && expected_kind_ != LLAMA_STEP_OUTPUT_MIXED) {
        return false;
    }
    if (row_idx >= record_->payload.draft_proposals.size()) {
        return false;
    }
    out = record_->payload.draft_proposals[row_idx];
    return true;
}

const float * llama_host_output_lease::aux_row(llama_step_aux_kind kind, uint32_t row_idx, size_t * out_width) const & noexcept {
    if (!record_) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(record_->mtx);
    if (!check_generation_locked()) {
        return nullptr;
    }
    if (expected_kind_ != LLAMA_STEP_OUTPUT_AUX && expected_kind_ != LLAMA_STEP_OUTPUT_MIXED) {
        return nullptr;
    }
    const float * base  = nullptr;
    size_t        width = 0;
    switch (kind) {
        case LLAMA_STEP_AUX_EMBD:
            base  = record_->payload.aux_embd;
            width = record_->payload.aux_embd_width;
            break;
        case LLAMA_STEP_AUX_NEXTN:
            base  = record_->payload.aux_nextn;
            width = record_->payload.aux_nextn_width;
            break;
        case LLAMA_STEP_AUX_LAYER_INP:
            base  = record_->payload.aux_layer_inp;
            width = record_->payload.aux_layer_width;
            break;
        case LLAMA_STEP_AUX_LENS:
            base  = record_->payload.aux_lens;
            width = record_->payload.aux_lens_width;
            break;
        case LLAMA_STEP_AUX_NONE:
        case LLAMA_STEP_AUX_EMBD_SEQ:
        case LLAMA_STEP_AUX_SAMPLED:
            return nullptr;
    }
    if (base == nullptr || width == 0 || row_idx >= record_->payload.n_rows) {
        return nullptr;
    }
    if (out_width != nullptr) {
        *out_width = width;
    }
    return base + (size_t) row_idx * width;
}

const float * llama_host_output_lease::seq_embedding(llama_seq_id seq_id, size_t * out_width) const & noexcept {
    if (!record_) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(record_->mtx);
    if (!check_generation_locked()) {
        return nullptr;
    }
    if (expected_kind_ != LLAMA_STEP_OUTPUT_AUX && expected_kind_ != LLAMA_STEP_OUTPUT_MIXED) {
        return nullptr;
    }
    const auto & p = record_->payload;
    if (p.aux_seq_width == 0) {
        return nullptr;
    }
    for (size_t i = 0; i < p.aux_seq_ids.size(); ++i) {
        if (p.aux_seq_ids[i] == seq_id && (i + 1) * p.aux_seq_width <= p.aux_seq_embd.size()) {
            if (out_width != nullptr) {
                *out_width = p.aux_seq_width;
            }
            return p.aux_seq_embd.data() + i * p.aux_seq_width;
        }
    }
    return nullptr;
}

void llama_host_output_lease::release() noexcept {
    if (!record_) {
        return;
    }
    auto rec = std::move(record_);
    expected_id_   = {};
    expected_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;

    // The book owns the reader count: dropping the lease is the only decrement.
    slab_lease_.release();

    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        const int64_t now_ns = llama_step_executor::steady_now_ns();
        if (rec->host_readers_locked() == 0) {
            rec->telemetry.last_release_ns = now_ns;
            rec->try_retire_locked(now_ns);
        }
        rec->cv.notify_all();
    }
}

//
// llama_step_future
//

llama_step_future::llama_step_future(
        std::shared_ptr<llama_step_record> record,
        llama_step_id                      id,
        llama_step_output_kind             output_kind) noexcept
    : record_(std::move(record))
    , id_(id)
    , output_kind_(output_kind) {}

llama_step_future::~llama_step_future() noexcept {
    discard();
}

llama_step_future::llama_step_future(llama_step_future && other) noexcept
    : record_(std::move(other.record_))
    , id_(other.id_)
    , output_kind_(other.output_kind_) {
    other.id_          = {};
    other.output_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;
}

llama_step_future & llama_step_future::operator=(llama_step_future && other) noexcept {
    if (this != &other) {
        discard();
        record_      = std::move(other.record_);
        id_          = other.id_;
        output_kind_ = other.output_kind_;
        other.id_          = {};
        other.output_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;
    }
    return *this;
}

bool llama_step_future::valid() const noexcept {
    return record_ != nullptr && id_.valid();
}

llama_step_state llama_step_future::state() const noexcept {
    if (!record_) {
        return LLAMA_STEP_STATE_EMPTY;
    }
    std::lock_guard<std::mutex> lock(record_->mtx);
    return record_->state;
}

bool llama_step_future::compute_done() const noexcept {
    if (!record_) {
        return true;
    }
    std::lock_guard<std::mutex> lock(record_->mtx);
    return compute_reached(record_->state) || record_->state == LLAMA_STEP_STATE_FAILED ||
           record_->state == LLAMA_STEP_STATE_CANCELLED;
}

llama_step_result<llama_host_output_lease> llama_step_future::claim_ready() {
    using res_t = llama_step_result<llama_host_output_lease>;
    auto rec = record_;
    llama_step_id          claimed_id   = {};
    llama_step_output_kind claimed_kind = LLAMA_STEP_OUTPUT_NO_HOST;
    llama_cpu_output_lease slab_lease;
    {
        std::lock_guard<std::mutex> lock(record_->mtx);
        if (record_->state == LLAMA_STEP_STATE_FAILED || record_->state == LLAMA_STEP_STATE_CANCELLED ||
                (record_->state == LLAMA_STEP_STATE_RETIRED && record_->terminal_error != LLAMA_STEP_ERR_NONE)) {
            const llama_step_error err = record_->state == LLAMA_STEP_STATE_CANCELLED ||
                    record_->terminal_error == LLAMA_STEP_ERR_STEP_CANCELLED
                    ? LLAMA_STEP_ERR_STEP_CANCELLED
                    : (record_->terminal_error != LLAMA_STEP_ERR_NONE ? record_->terminal_error : LLAMA_STEP_ERR_STEP_FAILED);
            record_.reset();
            id_          = {};
            output_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;
            return res_t::failure(err);
        }
        if (record_->claimed) {
            return res_t::failure(LLAMA_STEP_ERR_ALREADY_CONSUMED);
        }
        if (record_->state != LLAMA_STEP_STATE_READBACK_READY || !record_->payload_frozen) {
            record_.reset();
            id_          = {};
            output_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;
            return res_t::failure(LLAMA_STEP_ERR_ALREADY_CONSUMED);
        }
        if (!record_->out_use || !record_->book()) {
            return res_t::failure(LLAMA_STEP_ERR_INVALID_PLAN);
        }
        auto lease = record_->book()->acquire_output_read_lease(*record_->out_use);
        if (!lease) {
            return res_t::failure(LLAMA_STEP_ERR_NOT_READY);
        }
        slab_lease = std::move(*lease);

        record_->state   = LLAMA_STEP_STATE_CONSUMED;
        record_->claimed = true;
        record_->telemetry.host_taken_ns = llama_step_executor::steady_now_ns();
        record_->end_delivery_locked();
        record_.reset();
        claimed_id   = id_;
        claimed_kind = output_kind_;
        id_          = {};
        output_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;
    }
    return res_t::success(llama_host_output_lease(std::move(rec), std::move(slab_lease), claimed_id, claimed_kind));
}

llama_step_result<llama_host_output_lease> llama_step_future::await_host() {
    using res_t = llama_step_result<llama_host_output_lease>;
    if (!valid()) {
        return res_t::failure(LLAMA_STEP_ERR_ALREADY_CONSUMED);
    }
    if (output_kind_ == LLAMA_STEP_OUTPUT_NO_HOST) {
        return res_t::failure(LLAMA_STEP_ERR_NO_HOST_OUTPUT);
    }

    std::function<void()> waiter;
    {
        std::lock_guard<std::mutex> lock(record_->mtx);
        if (record_->state != LLAMA_STEP_STATE_READBACK_READY &&
                record_->state != LLAMA_STEP_STATE_FAILED &&
                record_->state != LLAMA_STEP_STATE_CANCELLED &&
                record_->state != LLAMA_STEP_STATE_RETIRED) {
            waiter = record_->wait_host_fn;
        }
    }
    if (waiter) {
        waiter();
    }

    {
        std::unique_lock<std::mutex> lock(record_->mtx);
        record_->cv.wait(lock, [&]() {
            return record_->state == LLAMA_STEP_STATE_READBACK_READY ||
                   record_->state == LLAMA_STEP_STATE_FAILED ||
                   record_->state == LLAMA_STEP_STATE_CANCELLED ||
                   record_->state == LLAMA_STEP_STATE_RETIRED ||
                   record_->claimed;
        });
    }
    return claim_ready();
}

llama_step_error llama_step_future::await_compute() {
    if (!valid()) {
        return LLAMA_STEP_ERR_ALREADY_CONSUMED;
    }
    std::function<void()> waiter;
    {
        std::lock_guard<std::mutex> lock(record_->mtx);
        if (!compute_reached(record_->state) && record_->state != LLAMA_STEP_STATE_FAILED &&
                record_->state != LLAMA_STEP_STATE_CANCELLED) {
            waiter = record_->wait_compute_fn ? record_->wait_compute_fn : record_->wait_host_fn;
        }
    }
    if (waiter) {
        waiter();
    }

    std::unique_lock<std::mutex> lock(record_->mtx);
    record_->cv.wait(lock, [&]() {
        return compute_reached(record_->state) || record_->state == LLAMA_STEP_STATE_FAILED ||
               record_->state == LLAMA_STEP_STATE_CANCELLED;
    });
    if (record_->state == LLAMA_STEP_STATE_CANCELLED || record_->terminal_error == LLAMA_STEP_ERR_STEP_CANCELLED) {
        return LLAMA_STEP_ERR_STEP_CANCELLED;
    }
    if (record_->state == LLAMA_STEP_STATE_FAILED || record_->terminal_error != LLAMA_STEP_ERR_NONE) {
        return record_->terminal_error != LLAMA_STEP_ERR_NONE ? record_->terminal_error : LLAMA_STEP_ERR_STEP_FAILED;
    }
    return LLAMA_STEP_ERR_NONE;
}

llama_step_result<llama_device_handoff_lease> llama_step_future::take_device_handoff(
        llama_seq_id         seq_id,
        int32_t              first_row,
        int32_t              n_rows,
        int64_t              ring_dst_row,
        uint64_t             ring_generation,
        ggml_backend_event_t dep_event) const {
    using res_t = llama_step_result<llama_device_handoff_lease>;
    if (!valid()) {
        return res_t::failure(LLAMA_STEP_ERR_ALREADY_CONSUMED);
    }
    std::lock_guard<std::mutex> lock(record_->mtx);
    if (!record_->handoff_possible_locked()) {
        return res_t::failure(LLAMA_STEP_ERR_INVALID_TRANSITION);
    }
    if (!record_->bank_use || !record_->book()) {
        return res_t::failure(LLAMA_STEP_ERR_INVALID_PLAN);
    }
    // The consumer pins the bound bank: it is not rebound while the consumer reads the producer rows.
    if (!record_->book()->add_device_bank_reader(*record_->bank_use)) {
        return res_t::failure(LLAMA_STEP_ERR_INVALID_TRANSITION);
    }
    return res_t::success(llama_device_handoff_lease(
            record_, *record_->bank_use, id_, seq_id, first_row, n_rows, ring_dst_row, ring_generation, dep_event));
}

void llama_step_future::discard() noexcept {
    if (!record_) {
        return;
    }
    auto rec = std::move(record_);
    id_          = {};
    output_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;

    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        rec->future_discarded = true;
        if (rec->state == LLAMA_STEP_STATE_READBACK_READY && !rec->claimed) {
            rec->end_delivery_locked();
            rec->state = LLAMA_STEP_STATE_CONSUMED;
            rec->try_retire_locked(llama_step_executor::steady_now_ns());
        } else if (rec->state == LLAMA_STEP_STATE_CONSUMED) {
            rec->try_retire_locked(llama_step_executor::steady_now_ns());
        }
        rec->cv.notify_all();
    }
}

//
// llama_step_executor
//

struct llama_step_executor::impl {
    std::shared_ptr<executor_shared> shared;

    mutable std::mutex                                              records_mtx;
    uint64_t                                                        next_generation = 1;
    std::unordered_map<uint64_t, std::shared_ptr<llama_step_record>> records;
    std::deque<uint64_t>                                            generation_order;

    impl(uint64_t epoch, llama_lease_book * book) : shared(std::make_shared<executor_shared>()) {
        shared->context_epoch = epoch;
        if (book != nullptr) {
            shared->lease_book = book;
            return;
        }
        shared->owned_lease_book = std::make_unique<llama_lease_book>(0u);
        shared->lease_book       = shared->owned_lease_book.get();
        if (auto tok = shared->lease_book->acquire_cold_growth_token()) {
            shared->lease_book->add_output_slab_cold(*tok, /*full_vocab=*/ false, DEFAULT_SLAB_BYTES, DEFAULT_SLAB_ROWS, false);
            shared->lease_book->add_output_slab_cold(*tok, /*full_vocab=*/ true,  DEFAULT_SLAB_BYTES, DEFAULT_SLAB_ROWS, false);
            shared->lease_book->add_device_bank_cold(*tok, DEFAULT_SLAB_BYTES);
        }
    }

    std::shared_ptr<llama_step_record> find_record(llama_step_id id) const {
        if (!id.valid() || id.context_epoch != shared->context_epoch) {
            return nullptr;
        }
        std::lock_guard<std::mutex> lock(records_mtx);
        const auto it = records.find(id.generation);
        return it == records.end() ? nullptr : it->second;
    }
};

uint64_t llama_step_executor::next_context_epoch() noexcept {
    static std::atomic<uint64_t> epoch_counter{1};
    return epoch_counter.fetch_add(1, std::memory_order_relaxed);
}

int64_t llama_step_executor::steady_now_ns() noexcept {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

llama_step_executor::llama_step_executor(uint64_t context_epoch)
    : impl_(std::make_unique<impl>(context_epoch == 0 ? next_context_epoch() : context_epoch, nullptr)) {}

llama_step_executor::llama_step_executor(llama_lease_book * lease_book, uint64_t context_epoch)
    : impl_(std::make_unique<impl>(context_epoch == 0 ? next_context_epoch() : context_epoch, lease_book)) {}

llama_step_executor::~llama_step_executor() noexcept {
    if (!impl_) {
        return;
    }
    // A reader that outlives the executor must not call back into the producer that owned the frozen rows.
    std::lock_guard<std::mutex> lock(impl_->records_mtx);
    for (auto & kv : impl_->records) {
        std::lock_guard<std::mutex> rlock(kv.second->mtx);
        kv.second->payload.sampling_row_reader = nullptr;
        kv.second->wait_host_fn                = nullptr;
        kv.second->wait_compute_fn             = nullptr;
    }
}

uint64_t llama_step_executor::context_epoch() const noexcept {
    return impl_->shared->context_epoch;
}

llama_lease_book * llama_step_executor::lease_book() noexcept {
    return impl_->shared->lease_book;
}

const llama_lease_book * llama_step_executor::lease_book() const noexcept {
    return impl_->shared->lease_book;
}

llama_step_admission llama_step_executor::admission(const llama_step_plan & plan) const noexcept {
    llama_step_admission res;
    const llama_step_demand demand = make_demand(plan, *impl_->shared->lease_book, 0);
    const llama_capacity_decision d = impl_->shared->lease_book->query_capacity(demand);
    res.fit   = d.fit;
    res.waits = d.waits;
    res.cold  = d.cold;
    return res;
}

llama_step_result<llama_step_id> llama_step_executor::stage(const llama_step_plan & plan) {
    using res_t = llama_step_result<llama_step_id>;
    if (plan.n_ranks == 0 || plan.n_ranks > LLAMA_STEP_MAX_RANKS) {
        return res_t::failure(LLAMA_STEP_ERR_INVALID_PLAN);
    }
    const uint64_t all_mask = rank_all_mask(plan.n_ranks);
    if (plan.compute_rank_mask == 0 || (plan.compute_rank_mask & ~all_mask) != 0) {
        return res_t::failure(LLAMA_STEP_ERR_INVALID_PLAN);
    }
    if ((plan.h2d_rank_mask & ~all_mask) != 0 || (plan.readback_rank_mask & ~all_mask) != 0) {
        return res_t::failure(LLAMA_STEP_ERR_INVALID_PLAN);
    }
    if (!plan.no_h2d_copy_needed && plan.h2d_rank_mask == 0) {
        return res_t::failure(LLAMA_STEP_ERR_INVALID_PLAN);
    }
    if (plan.output_kind == LLAMA_STEP_OUTPUT_NO_HOST) {
        if (plan.readback_rank_mask != 0) {
            return res_t::failure(LLAMA_STEP_ERR_INVALID_PLAN);
        }
    } else if (plan.readback_rank_mask == 0) {
        return res_t::failure(LLAMA_STEP_ERR_INVALID_PLAN);
    }

    auto rec = std::make_shared<llama_step_record>();
    rec->shared = impl_->shared;
    rec->plan   = plan;

    llama_step_id id = {};
    {
        std::lock_guard<std::mutex> lock(impl_->records_mtx);
        id.context_epoch = impl_->shared->context_epoch;
        id.generation    = impl_->next_generation++;
    }

    // All storage the step needs is bound together, or none is: a busy pool names the release it waits for.
    const llama_step_demand demand = make_demand(plan, *impl_->shared->lease_book, id.generation);
    auto bound = impl_->shared->lease_book->try_bind(demand);
    if (auto * wait = std::get_if<llama_wait_set>(&bound)) {
        bool output_blocked = false;
        for (uint32_t i = 0; i < wait->count; ++i) {
            output_blocked |= wait->blockers[i].pool == llama_resource_pool_kind::output_compact ||
                              wait->blockers[i].pool == llama_resource_pool_kind::output_full;
        }
        return res_t::failure(output_blocked ? LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY : LLAMA_STEP_ERR_RESOURCE_BUSY);
    }
    if (std::holds_alternative<llama_cold_requirement>(bound)) {
        return res_t::failure(LLAMA_STEP_ERR_COLD_GROWTH_REQUIRED);
    }
    if (std::holds_alternative<llama_stale_descriptor>(bound)) {
        return res_t::failure(LLAMA_STEP_ERR_INVALID_PLAN);
    }
    rec->grant = std::move(std::get<llama_step_grant>(bound));
    const auto & uses = rec->grant.uses();
    if (uses.compact_output_use) {
        rec->out_use = uses.compact_output_use;
    } else if (uses.full_output_use) {
        rec->out_use = uses.full_output_use;
    }
    rec->bank_use = uses.device_bank_use;
    rec->state    = LLAMA_STEP_STATE_STAGED;

    rec->h2d_fold.expected_mask      = plan.no_h2d_copy_needed ? 0 : plan.h2d_rank_mask;
    rec->h2d_fold.sealed             = true;
    rec->h2d_fold.satisfied          = plan.no_h2d_copy_needed;
    rec->compute_fold.expected_mask  = plan.compute_rank_mask;
    rec->compute_fold.sealed         = true;
    rec->readback_fold.expected_mask = plan.readback_rank_mask;
    rec->readback_fold.sealed        = true;

    rec->telemetry.n_ranks   = plan.n_ranks;
    rec->telemetry.staged_ns = steady_now_ns();
    for (uint32_t r = 0; r < plan.n_ranks; ++r) {
        const uint64_t bit = uint64_t(1) << r;
        rec->telemetry.ranks[r].participated =
                ((plan.compute_rank_mask | plan.h2d_rank_mask | plan.readback_rank_mask) & bit) != 0;
    }
    rec->rebuild_row_map_locked();

    {
        std::lock_guard<std::mutex> lock(impl_->records_mtx);
        rec->id = id;
        impl_->records.emplace(id.generation, rec);
        impl_->generation_order.push_back(id.generation);
    }

    return res_t::success(std::move(id));
}

llama_step_result<llama_step_future> llama_step_executor::submit(
        llama_step_id         id,
        std::function<void()> wait_host_fn,
        std::function<void()> wait_compute_fn) {
    if (!id.valid() || id.context_epoch != impl_->shared->context_epoch) {
        return llama_step_result<llama_step_future>::failure(LLAMA_STEP_ERR_GENERATION_MISMATCH);
    }
    auto rec = impl_->find_record(id);
    if (!rec) {
        return llama_step_result<llama_step_future>::failure(LLAMA_STEP_ERR_NOT_FOUND);
    }

    llama_step_output_kind kind = LLAMA_STEP_OUTPUT_NO_HOST;
    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        if (!llama_step_transition_allowed(rec->state, LLAMA_STEP_STATE_SUBMITTED, rec->plan.output_kind)) {
            return llama_step_result<llama_step_future>::failure(LLAMA_STEP_ERR_INVALID_TRANSITION);
        }
        const int64_t now_ns = steady_now_ns();
        // Submission seals the grant: uploads are in flight, the bank is read by the devices, the output is being written.
        rec->bundle                    = impl_->shared->lease_book->submit(std::move(rec->grant));
        rec->state                     = LLAMA_STEP_STATE_SUBMITTED;
        rec->was_submitted             = true;
        rec->wait_host_fn              = std::move(wait_host_fn);
        rec->wait_compute_fn           = std::move(wait_compute_fn);
        rec->telemetry.submit_begin_ns = now_ns;
        rec->telemetry.submit_end_ns   = now_ns;
        kind                           = rec->plan.output_kind;
    }

    return llama_step_result<llama_step_future>::success(llama_step_future(std::move(rec), id, kind));
}

llama_step_error llama_step_executor::record_rank_enqueue(
        llama_step_id id,
        uint32_t      rank,
        int64_t       begin_ns,
        int64_t       end_ns,
        bool          replayed_graph) {
    if (!id.valid() || id.context_epoch != impl_->shared->context_epoch) {
        return LLAMA_STEP_ERR_GENERATION_MISMATCH;
    }
    auto rec = impl_->find_record(id);
    if (!rec) {
        return LLAMA_STEP_ERR_NOT_FOUND;
    }
    std::lock_guard<std::mutex> lock(rec->mtx);
    if (rank >= rec->plan.n_ranks || rank >= LLAMA_STEP_MAX_RANKS) {
        return LLAMA_STEP_ERR_INVALID_PLAN;
    }
    rec->telemetry.ranks[rank].participated     = true;
    rec->telemetry.ranks[rank].enqueue_begin_ns = begin_ns;
    rec->telemetry.ranks[rank].enqueue_end_ns   = end_ns;
    rec->telemetry.ranks[rank].replayed_graph   = replayed_graph;
    if (begin_ns > 0 && (rec->telemetry.submit_begin_ns == 0 || begin_ns < rec->telemetry.submit_begin_ns)) {
        rec->telemetry.submit_begin_ns = begin_ns;
    }
    if (end_ns > rec->telemetry.submit_end_ns) {
        rec->telemetry.submit_end_ns = end_ns;
    }
    return LLAMA_STEP_ERR_NONE;
}

llama_step_error llama_step_executor::on_rank_h2d_complete(
        llama_step_id id,
        uint32_t      rank,
        bool          ok,
        int64_t       done_ns) {
    if (!id.valid() || id.context_epoch != impl_->shared->context_epoch) {
        return LLAMA_STEP_ERR_GENERATION_MISMATCH;
    }
    auto rec = impl_->find_record(id);
    if (!rec) {
        return LLAMA_STEP_ERR_NOT_FOUND;
    }
    const int64_t ts = done_ns != 0 ? done_ns : steady_now_ns();
    llama_step_error res = LLAMA_STEP_ERR_NONE;
    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        if (rec->state != LLAMA_STEP_STATE_SUBMITTED) {
            return LLAMA_STEP_ERR_INVALID_TRANSITION;
        }
        if (rank >= rec->plan.n_ranks) {
            return LLAMA_STEP_ERR_INVALID_PLAN;
        }
        const uint64_t bit = uint64_t(1) << rank;
        if ((rec->h2d_fold.expected_mask & bit) == 0) {
            return LLAMA_STEP_ERR_INVALID_PLAN;
        }
        rec->telemetry.ranks[rank].h2d_done_ns = ts;
        if (!ok) {
            rec->h2d_fold.failed_mask |= bit;
            res = rec->fail_locked(
                    LLAMA_STEP_STAGE_H2D, LLAMA_STEP_ERR_RANK_FAILURE,
                    LLAMA_STEP_RECOVERY_RETRYABLE, 0, bit, ts);
        } else if ((rec->h2d_fold.completed_mask & bit) == 0 && rec->h2d_fold.failed_mask == 0) {
            rec->h2d_fold.completed_mask |= bit;
            rec->observe_h2d_locked(bit);
            if (rec->h2d_fold.sealed && rec->h2d_fold.completed_mask == rec->h2d_fold.expected_mask) {
                rec->h2d_fold.satisfied = true;
            }
            rec->advance_milestones_locked(ts);
        }
    }
    return res;
}

llama_step_error llama_step_executor::on_rank_compute_complete(
        llama_step_id id,
        uint32_t      rank,
        bool          ok,
        int64_t       done_ns,
        double        device_duration_ms) {
    if (!id.valid() || id.context_epoch != impl_->shared->context_epoch) {
        return LLAMA_STEP_ERR_GENERATION_MISMATCH;
    }
    auto rec = impl_->find_record(id);
    if (!rec) {
        return LLAMA_STEP_ERR_NOT_FOUND;
    }
    const int64_t ts = done_ns != 0 ? done_ns : steady_now_ns();
    llama_step_error res = LLAMA_STEP_ERR_NONE;
    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        if (rec->state != LLAMA_STEP_STATE_SUBMITTED && rec->state != LLAMA_STEP_STATE_H2D_COMPLETE) {
            return LLAMA_STEP_ERR_INVALID_TRANSITION;
        }
        if (rank >= rec->plan.n_ranks) {
            return LLAMA_STEP_ERR_INVALID_PLAN;
        }
        const uint64_t bit = uint64_t(1) << rank;
        if ((rec->compute_fold.expected_mask & bit) == 0) {
            return LLAMA_STEP_ERR_INVALID_PLAN;
        }
        rec->telemetry.ranks[rank].compute_done_ns = ts;
        if (device_duration_ms >= 0.0) {
            rec->telemetry.ranks[rank].device_duration_ms = device_duration_ms;
        }
        if (!ok) {
            rec->compute_fold.failed_mask |= bit;
            res = rec->fail_locked(
                    LLAMA_STEP_STAGE_COMPUTE, LLAMA_STEP_ERR_RANK_FAILURE,
                    LLAMA_STEP_RECOVERY_EPOCH_POISONED, 0, bit, ts);
        } else if ((rec->compute_fold.completed_mask & bit) == 0 && rec->compute_fold.failed_mask == 0) {
            rec->compute_fold.completed_mask |= bit;
            rec->observe_compute_locked(bit);
            if (rec->compute_fold.sealed && rec->compute_fold.completed_mask == rec->compute_fold.expected_mask) {
                rec->compute_fold.satisfied = true;
            }
            rec->advance_milestones_locked(ts);
        }
    }
    return res;
}

llama_step_error llama_step_executor::on_rank_readback_complete(
        llama_step_id id,
        uint32_t      rank,
        bool          ok,
        int64_t       done_ns) {
    if (!id.valid() || id.context_epoch != impl_->shared->context_epoch) {
        return LLAMA_STEP_ERR_GENERATION_MISMATCH;
    }
    auto rec = impl_->find_record(id);
    if (!rec) {
        return LLAMA_STEP_ERR_NOT_FOUND;
    }
    const int64_t ts = done_ns != 0 ? done_ns : steady_now_ns();
    llama_step_error res = LLAMA_STEP_ERR_NONE;
    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        if (rec->plan.output_kind == LLAMA_STEP_OUTPUT_NO_HOST) {
            return LLAMA_STEP_ERR_NO_HOST_OUTPUT;
        }
        if (rec->state != LLAMA_STEP_STATE_SUBMITTED &&
                rec->state != LLAMA_STEP_STATE_H2D_COMPLETE &&
                rec->state != LLAMA_STEP_STATE_COMPUTE_COMPLETE) {
            return LLAMA_STEP_ERR_INVALID_TRANSITION;
        }
        if (rank >= rec->plan.n_ranks) {
            return LLAMA_STEP_ERR_INVALID_PLAN;
        }
        const uint64_t bit = uint64_t(1) << rank;
        if ((rec->readback_fold.expected_mask & bit) == 0) {
            return LLAMA_STEP_ERR_INVALID_PLAN;
        }
        rec->telemetry.ranks[rank].readback_done_ns = ts;
        if (!ok) {
            rec->readback_fold.failed_mask |= bit;
            res = rec->fail_locked(
                    LLAMA_STEP_STAGE_READBACK, LLAMA_STEP_ERR_RANK_FAILURE,
                    LLAMA_STEP_RECOVERY_RETRYABLE, 0, bit, ts);
        } else if ((rec->readback_fold.completed_mask & bit) == 0 && rec->readback_fold.failed_mask == 0) {
            rec->readback_fold.completed_mask |= bit;
            rec->observe_readback_locked(bit);
            if (rec->readback_fold.sealed && rec->readback_fold.completed_mask == rec->readback_fold.expected_mask) {
                rec->readback_fold.satisfied = true;
            }
            rec->advance_milestones_locked(ts);
        }
    }
    return res;
}

llama_step_error llama_step_executor::bind_host_payload(llama_step_id id, llama_step_host_payload && payload) {
    if (!id.valid() || id.context_epoch != impl_->shared->context_epoch) {
        return LLAMA_STEP_ERR_GENERATION_MISMATCH;
    }
    auto rec = impl_->find_record(id);
    if (!rec) {
        return LLAMA_STEP_ERR_NOT_FOUND;
    }
    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        if (rec->plan.output_kind == LLAMA_STEP_OUTPUT_NO_HOST) {
            return LLAMA_STEP_ERR_NO_HOST_OUTPUT;
        }
        if (rec->state != LLAMA_STEP_STATE_SUBMITTED &&
                rec->state != LLAMA_STEP_STATE_H2D_COMPLETE &&
                rec->state != LLAMA_STEP_STATE_COMPUTE_COMPLETE) {
            return LLAMA_STEP_ERR_INVALID_TRANSITION;
        }
        rec->payload        = std::move(payload);
        rec->payload_frozen = true;
        rec->rebuild_row_map_locked();
        // The host view is final: the storage can publish as soon as compute and readback receipts are in.
        if (auto * b = rec->book(); b && rec->out_use) {
            b->finalize_output_host_view(*rec->out_use);
        }
        rec->advance_milestones_locked(steady_now_ns());
    }
    return LLAMA_STEP_ERR_NONE;
}

llama_step_error llama_step_executor::mark_h2d_complete(llama_step_id id, int64_t done_ns) {
    if (!id.valid() || id.context_epoch != impl_->shared->context_epoch) {
        return LLAMA_STEP_ERR_GENERATION_MISMATCH;
    }
    auto rec = impl_->find_record(id);
    if (!rec) {
        return LLAMA_STEP_ERR_NOT_FOUND;
    }
    const int64_t ts = done_ns != 0 ? done_ns : steady_now_ns();
    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        if (!llama_step_transition_allowed(rec->state, LLAMA_STEP_STATE_H2D_COMPLETE, rec->plan.output_kind)) {
            return LLAMA_STEP_ERR_INVALID_TRANSITION;
        }
        rec->h2d_fold.completed_mask = rec->h2d_fold.expected_mask;
        rec->h2d_fold.satisfied      = true;
        for (uint32_t r = 0; r < rec->plan.n_ranks; ++r) {
            if (rec->h2d_fold.expected_mask & (uint64_t(1) << r)) {
                rec->telemetry.ranks[r].h2d_done_ns = ts;
            }
        }
        rec->observe_h2d_locked(rec->h2d_fold.expected_mask != 0 ? rec->h2d_fold.expected_mask : rank_all_mask(rec->plan.n_ranks));
        rec->advance_milestones_locked(ts);
    }
    return LLAMA_STEP_ERR_NONE;
}

llama_step_error llama_step_executor::mark_compute_complete(
        llama_step_id id,
        uint32_t      n_microbatches,
        int64_t       done_ns) {
    if (!id.valid() || id.context_epoch != impl_->shared->context_epoch) {
        return LLAMA_STEP_ERR_GENERATION_MISMATCH;
    }
    auto rec = impl_->find_record(id);
    if (!rec) {
        return LLAMA_STEP_ERR_NOT_FOUND;
    }
    const int64_t ts = done_ns != 0 ? done_ns : steady_now_ns();
    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        if (!llama_step_transition_allowed(rec->state, LLAMA_STEP_STATE_COMPUTE_COMPLETE, rec->plan.output_kind)) {
            return LLAMA_STEP_ERR_INVALID_TRANSITION;
        }
        rec->n_microbatches              = n_microbatches;
        rec->compute_fold.completed_mask = rec->compute_fold.expected_mask;
        rec->compute_fold.satisfied      = true;
        for (uint32_t r = 0; r < rec->plan.n_ranks; ++r) {
            if (rec->compute_fold.expected_mask & (uint64_t(1) << r)) {
                rec->telemetry.ranks[r].compute_done_ns = ts;
            }
        }
        rec->observe_compute_locked(rec->compute_fold.expected_mask);
        rec->advance_milestones_locked(ts);
    }
    return LLAMA_STEP_ERR_NONE;
}

llama_step_error llama_step_executor::mark_readback_ready(
        llama_step_id              id,
        llama_step_host_payload && payload,
        int64_t                    done_ns) {
    if (!id.valid() || id.context_epoch != impl_->shared->context_epoch) {
        return LLAMA_STEP_ERR_GENERATION_MISMATCH;
    }
    auto rec = impl_->find_record(id);
    if (!rec) {
        return LLAMA_STEP_ERR_NOT_FOUND;
    }
    const int64_t ts = done_ns != 0 ? done_ns : steady_now_ns();
    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        if (rec->plan.output_kind == LLAMA_STEP_OUTPUT_NO_HOST) {
            return LLAMA_STEP_ERR_NO_HOST_OUTPUT;
        }
        if (!llama_step_transition_allowed(rec->state, LLAMA_STEP_STATE_READBACK_READY, rec->plan.output_kind)) {
            return LLAMA_STEP_ERR_INVALID_TRANSITION;
        }
        rec->payload                      = std::move(payload);
        rec->payload_frozen               = true;
        rec->rebuild_row_map_locked();
        rec->readback_fold.completed_mask = rec->readback_fold.expected_mask;
        rec->readback_fold.satisfied      = true;
        for (uint32_t r = 0; r < rec->plan.n_ranks; ++r) {
            if (rec->readback_fold.expected_mask & (uint64_t(1) << r)) {
                rec->telemetry.ranks[r].readback_done_ns = ts;
            }
        }
        rec->observe_readback_locked(rec->readback_fold.expected_mask);
        if (auto * b = rec->book(); b && rec->out_use) {
            b->finalize_output_host_view(*rec->out_use);
        }
        rec->advance_milestones_locked(ts);
    }
    return LLAMA_STEP_ERR_NONE;
}

llama_step_error llama_step_executor::fail_step(
        llama_step_id       id,
        llama_step_stage    stage,
        llama_step_error    err,
        llama_step_recovery recovery,
        int32_t             backend_code,
        uint64_t            failed_rank_mask) {
    if (!id.valid() || id.context_epoch != impl_->shared->context_epoch) {
        return LLAMA_STEP_ERR_GENERATION_MISMATCH;
    }
    auto rec = impl_->find_record(id);
    if (!rec) {
        return LLAMA_STEP_ERR_NOT_FOUND;
    }
    llama_step_error res = LLAMA_STEP_ERR_NONE;
    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        res = rec->fail_locked(stage, err, recovery, backend_code, failed_rank_mask, steady_now_ns());
    }
    return res;
}

llama_step_error llama_step_executor::cancel_step(llama_step_id id) {
    if (!id.valid() || id.context_epoch != impl_->shared->context_epoch) {
        return LLAMA_STEP_ERR_GENERATION_MISMATCH;
    }
    auto rec = impl_->find_record(id);
    if (!rec) {
        return LLAMA_STEP_ERR_NOT_FOUND;
    }
    const int64_t now_ns = steady_now_ns();
    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        if (!llama_step_transition_allowed(rec->state, LLAMA_STEP_STATE_CANCELLED, rec->plan.output_kind)) {
            return LLAMA_STEP_ERR_INVALID_TRANSITION;
        }
        const llama_step_state prev = rec->state;
        rec->state             = LLAMA_STEP_STATE_CANCELLED;
        rec->terminal_error    = LLAMA_STEP_ERR_STEP_CANCELLED;
        rec->terminal_recovery = LLAMA_STEP_RECOVERY_CANCELLED;

        if (prev == LLAMA_STEP_STATE_STAGED) {
            // Cancelled before any GPU enqueue: the grant goes back and nothing pretends a device event happened.
            rec->grant   = llama_step_grant();
            rec->drained = true;
        } else if (prev == LLAMA_STEP_STATE_READBACK_READY) {
            // Cancel after terminal success discards unclaimed output without a second terminal error.
            rec->end_delivery_locked();
            rec->drained = true;
        }
        rec->try_retire_locked(now_ns);
        rec->cv.notify_all();
    }
    return LLAMA_STEP_ERR_NONE;
}

llama_step_error llama_step_executor::mark_drained(llama_step_id id) {
    if (!id.valid() || id.context_epoch != impl_->shared->context_epoch) {
        return LLAMA_STEP_ERR_GENERATION_MISMATCH;
    }
    auto rec = impl_->find_record(id);
    if (!rec) {
        return LLAMA_STEP_ERR_NOT_FOUND;
    }
    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        if (rec->state != LLAMA_STEP_STATE_FAILED && rec->state != LLAMA_STEP_STATE_CANCELLED) {
            return LLAMA_STEP_ERR_INVALID_TRANSITION;
        }
        if (rec->device_readers_locked() != 0) {
            return LLAMA_STEP_ERR_LEASES_ACTIVE;
        }
        // The devices are done with this step: the storage it bound is free again.
        rec->drained = true;
        rec->release_drained_locked();
        rec->try_retire_locked(steady_now_ns());
    }
    return LLAMA_STEP_ERR_NONE;
}

llama_step_result<llama_device_handoff_lease> llama_step_executor::acquire_device_handoff(
        llama_step_id        id,
        llama_seq_id         seq_id,
        int32_t              first_row,
        int32_t              n_rows,
        int64_t              ring_dst_row,
        uint64_t             ring_generation,
        ggml_backend_event_t dep_event) {
    using res_t = llama_step_result<llama_device_handoff_lease>;
    if (!id.valid() || id.context_epoch != impl_->shared->context_epoch) {
        return res_t::failure(LLAMA_STEP_ERR_GENERATION_MISMATCH);
    }
    auto rec = impl_->find_record(id);
    if (!rec) {
        return res_t::failure(LLAMA_STEP_ERR_NOT_FOUND);
    }
    std::lock_guard<std::mutex> lock(rec->mtx);
    if (!rec->handoff_possible_locked()) {
        return res_t::failure(LLAMA_STEP_ERR_INVALID_TRANSITION);
    }
    if (!rec->bank_use || !rec->book()) {
        return res_t::failure(LLAMA_STEP_ERR_INVALID_PLAN);
    }
    if (!rec->book()->add_device_bank_reader(*rec->bank_use)) {
        return res_t::failure(LLAMA_STEP_ERR_INVALID_TRANSITION);
    }
    return res_t::success(llama_device_handoff_lease(
            rec, *rec->bank_use, id, seq_id, first_row, n_rows, ring_dst_row, ring_generation, dep_event));
}

llama_step_state llama_step_executor::state(llama_step_id id) const noexcept {
    auto rec = impl_->find_record(id);
    if (!rec) {
        return LLAMA_STEP_STATE_EMPTY;
    }
    std::lock_guard<std::mutex> lock(rec->mtx);
    return rec->state;
}

bool llama_step_executor::telemetry(llama_step_id id, llama_step_telemetry & out) const noexcept {
    auto rec = impl_->find_record(id);
    if (!rec) {
        return false;
    }
    std::lock_guard<std::mutex> lock(rec->mtx);
    out = rec->telemetry;
    return true;
}

std::optional<llama_resource_use> llama_step_executor::output_resource_use(llama_step_id id) const noexcept {
    auto rec = impl_->find_record(id);
    if (!rec) {
        return std::nullopt;
    }
    std::lock_guard<std::mutex> lock(rec->mtx);
    return rec->out_use;
}

bool llama_step_executor::result_wanted(llama_step_id id) const noexcept {
    auto rec = impl_->find_record(id);
    if (!rec) {
        return false;
    }
    std::lock_guard<std::mutex> lock(rec->mtx);
    if (rec->plan.output_kind == LLAMA_STEP_OUTPUT_NO_HOST || rec->future_discarded || rec->claimed) {
        return false;
    }
    return rec->state != LLAMA_STEP_STATE_FAILED && rec->state != LLAMA_STEP_STATE_CANCELLED &&
           rec->state != LLAMA_STEP_STATE_CONSUMED && rec->state != LLAMA_STEP_STATE_RETIRED;
}

uint32_t llama_step_executor::active_host_lease_count(llama_step_id id) const noexcept {
    auto rec = impl_->find_record(id);
    if (!rec) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(rec->mtx);
    return rec->host_readers_locked();
}

uint32_t llama_step_executor::active_device_lease_count(llama_step_id id) const noexcept {
    auto rec = impl_->find_record(id);
    if (!rec) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(rec->mtx);
    return rec->device_readers_locked();
}

uint32_t llama_step_executor::total_active_host_leases() const noexcept {
    return impl_->shared->lease_book->total_output_active_readers();
}

bool llama_step_executor::has_active_host_readers() const noexcept {
    return impl_->shared->lease_book->any_output_has_active_readers();
}

llama_step_error llama_step_executor::check_output_storage_writable() const noexcept {
    return has_active_host_readers() ? LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY : LLAMA_STEP_ERR_NONE;
}

void llama_step_executor::prune_retired(size_t keep_recent) {
    std::lock_guard<std::mutex> lock(impl_->records_mtx);
    auto & order = impl_->generation_order;
    if (order.size() <= keep_recent) {
        return;
    }
    // An older live lease must not retain the history of unrelated retired steps.
    const auto recent = order.end() - keep_recent;
    const auto kept = std::remove_if(order.begin(), recent, [&](uint64_t generation) {
        const auto it = impl_->records.find(generation);
        if (it == impl_->records.end()) {
            return true;
        }
        {
            std::lock_guard<std::mutex> rlock(it->second->mtx);
            if (it->second->state != LLAMA_STEP_STATE_RETIRED) {
                return false;
            }
        }
        impl_->records.erase(it);
        return true;
    });
    order.erase(kept, recent);
}
