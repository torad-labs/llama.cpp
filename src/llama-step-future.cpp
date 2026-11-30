#include "llama-step-future.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <unordered_map>
#include <utility>

namespace {

static uint64_t rank_all_mask(uint32_t n_ranks) noexcept {
    if (n_ranks == 0) {
        return 0;
    }
    return n_ranks >= 64 ? ~uint64_t(0) : ((uint64_t(1) << n_ranks) - 1);
}

static llama_step_event_kind ready_event_kind_for(llama_step_output_kind kind) noexcept {
    switch (kind) {
        case LLAMA_STEP_OUTPUT_NO_HOST:         return LLAMA_STEP_EVENT_FAILED;
        case LLAMA_STEP_OUTPUT_COMPACT_VERIFY:  return LLAMA_STEP_EVENT_COMPACT_VERIFY_READY;
        case LLAMA_STEP_OUTPUT_FULL_LOGITS:     return LLAMA_STEP_EVENT_LOGITS_READY;
        case LLAMA_STEP_OUTPUT_DRAFT_PROPOSALS: return LLAMA_STEP_EVENT_DRAFT_PROPOSALS_READY;
        case LLAMA_STEP_OUTPUT_AUX:             return LLAMA_STEP_EVENT_AUX_READY;
        case LLAMA_STEP_OUTPUT_MIXED:           return LLAMA_STEP_EVENT_MIXED_READY;
    }
    return LLAMA_STEP_EVENT_FAILED;
}

struct rank_cut_fold {
    uint64_t expected_mask  = 0;
    uint64_t completed_mask = 0;
    uint64_t failed_mask    = 0;
    bool     sealed         = false;
    bool     satisfied      = false;
};

struct executor_shared {
    uint64_t              context_epoch = 0;
    std::atomic<uint32_t> total_active_host_leases{0};

    mutable std::mutex                             inbox_mtx;
    std::deque<llama_step_event>                   inbox;
    std::function<void(const llama_step_event &)>  on_event;
    std::function<void(llama_step_id)>             on_retire;
    bool                                           alive = true;

    void publish_events(std::vector<llama_step_event> & events) {
        if (events.empty()) {
            return;
        }
        std::function<void(const llama_step_event &)> cb;
        {
            std::lock_guard<std::mutex> lock(inbox_mtx);
            if (!alive) {
                return;
            }
            for (const auto & ev : events) {
                inbox.push_back(ev);
            }
            cb = on_event;
        }
        if (cb) {
            for (const auto & ev : events) {
                cb(ev);
            }
        }
    }

    void notify_retired(llama_step_id id) {
        std::function<void(llama_step_id)> cb;
        {
            std::lock_guard<std::mutex> lock(inbox_mtx);
            if (!alive) {
                return;
            }
            cb = on_retire;
        }
        if (cb) {
            cb(id);
        }
    }
};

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
    uint64_t            failed_rank_mask  = 0;

    uint32_t next_notice_seq  = 1;
    uint32_t n_microbatches   = 1;
    uint32_t active_host_leases   = 0;
    uint32_t active_device_leases = 0;

    bool was_submitted    = false;
    bool claimed          = false;
    bool future_discarded = false;
    bool failure_emitted  = false;
    bool drained          = false;
    bool payload_frozen   = false;
    bool retired_notified = false;

    rank_cut_fold h2d_fold;
    rank_cut_fold compute_fold;
    rank_cut_fold readback_fold;

    llama_step_telemetry    telemetry;
    llama_step_host_payload payload;
    std::function<void()>   wait_fn;

    llama_step_event make_event_locked(int64_t now_ns) {
        llama_step_event ev;
        ev.meta.step       = id;
        ev.meta.notice_seq = next_notice_seq++;
        ev.meta.trace_key  = plan.trace_key;
        ev.meta.emitted_ns = now_ns;
        ev.meta.telemetry  = telemetry;
        return ev;
    }

    bool try_retire_locked(int64_t now_ns) {
        if (state == LLAMA_STEP_STATE_RETIRED) {
            return false;
        }
        if (active_host_leases != 0 || active_device_leases != 0) {
            return false;
        }
        if (state == LLAMA_STEP_STATE_CONSUMED) {
            state = LLAMA_STEP_STATE_RETIRED;
        } else if (state == LLAMA_STEP_STATE_FAILED && drained) {
            state = LLAMA_STEP_STATE_RETIRED;
        } else if (state == LLAMA_STEP_STATE_CANCELLED && (!was_submitted || drained)) {
            state = LLAMA_STEP_STATE_RETIRED;
        } else {
            return false;
        }
        telemetry.retired_ns = now_ns;
        payload = {};
        payload_frozen = false;
        wait_fn = nullptr;
        cv.notify_all();
        if (!retired_notified) {
            retired_notified = true;
            return true;
        }
        return false;
    }

    llama_step_event make_ready_event_locked(int64_t now_ns) {
        llama_step_event ev = make_event_locked(now_ns);
        switch (plan.output_kind) {
            case LLAMA_STEP_OUTPUT_NO_HOST: {
                llama_ev_step_failed fail;
                fail.stage = LLAMA_STEP_STAGE_READBACK;
                fail.error = LLAMA_STEP_ERR_NO_HOST_OUTPUT;
                ev.payload = fail;
            } break;
            case LLAMA_STEP_OUTPUT_COMPACT_VERIFY: {
                llama_ev_step_compact_verify_ready ready;
                ready.n_rows       = payload.n_rows > 0 ? payload.n_rows : plan.n_outputs;
                ready.exact_greedy = plan.exact_greedy;
                std::vector<llama_seq_id> seen_seqs;
                for (const auto & v : payload.compact_verdicts) {
                    if (v.seq_id >= 0 && std::find(seen_seqs.begin(), seen_seqs.end(), v.seq_id) == seen_seqs.end()) {
                        seen_seqs.push_back(v.seq_id);
                    }
                }
                ready.n_seqs = (uint32_t) seen_seqs.size();
                ev.payload   = ready;
            } break;
            case LLAMA_STEP_OUTPUT_FULL_LOGITS: {
                llama_ev_step_logits_ready ready;
                ready.n_rows  = payload.n_rows > 0 ? payload.n_rows : plan.n_outputs;
                ready.n_vocab = payload.n_vocab > 0 ? payload.n_vocab : plan.n_vocab;
                ev.payload    = ready;
            } break;
            case LLAMA_STEP_OUTPUT_DRAFT_PROPOSALS: {
                llama_ev_step_draft_proposals_ready ready;
                ready.n_rows = payload.n_rows > 0 ? payload.n_rows : plan.n_outputs;
                std::vector<llama_seq_id> seen_seqs;
                for (const auto & p : payload.draft_proposals) {
                    if (p.has_q) {
                        ready.has_draw_q = true;
                    }
                    if (p.seq_id >= 0 && std::find(seen_seqs.begin(), seen_seqs.end(), p.seq_id) == seen_seqs.end()) {
                        seen_seqs.push_back(p.seq_id);
                    }
                }
                ready.n_seqs = (uint32_t) seen_seqs.size();
                ev.payload   = ready;
            } break;
            case LLAMA_STEP_OUTPUT_AUX: {
                llama_ev_step_aux_ready ready;
                ready.n_rows    = payload.n_rows > 0 ? payload.n_rows : plan.n_outputs;
                ready.aux_flags = plan.aux_flags;
                ev.payload      = ready;
            } break;
            case LLAMA_STEP_OUTPUT_MIXED: {
                llama_ev_step_mixed_ready ready;
                ready.n_rows    = payload.n_rows > 0 ? payload.n_rows : plan.n_outputs;
                ready.aux_flags = plan.aux_flags;
                const auto & rows = !payload.rows.empty() ? payload.rows : plan.rows;
                for (const auto & r : rows) {
                    if (r.row_kind == LLAMA_STEP_OUTPUT_COMPACT_VERIFY) {
                        ready.n_compact_rows++;
                    } else if (r.row_kind == LLAMA_STEP_OUTPUT_FULL_LOGITS) {
                        ready.n_full_rows++;
                    }
                }
                ev.payload = ready;
            } break;
        }
        return ev;
    }

    // Advance milestones in strict causal order using latched cut facts.
    void advance_milestones_locked(
            int64_t                         now_ns,
            std::vector<llama_step_event> & emitted,
            bool &                          retired_now) {
        if (state == LLAMA_STEP_STATE_FAILED || state == LLAMA_STEP_STATE_CANCELLED || state == LLAMA_STEP_STATE_RETIRED) {
            return;
        }

        if (state == LLAMA_STEP_STATE_SUBMITTED && (h2d_fold.satisfied || plan.no_h2d_copy_needed)) {
            state = LLAMA_STEP_STATE_H2D_COMPLETE;
            telemetry.h2d_complete_ns = now_ns;
            llama_step_event ev = make_event_locked(now_ns);
            llama_ev_step_h2d_complete h2d;
            h2d.rank_mask      = h2d_fold.expected_mask;
            h2d.upload_bytes   = plan.upload_bytes;
            h2d.no_copy_needed = plan.no_h2d_copy_needed;
            ev.payload         = h2d;
            emitted.push_back(std::move(ev));
        }

        if (state == LLAMA_STEP_STATE_H2D_COMPLETE && compute_fold.satisfied) {
            state = LLAMA_STEP_STATE_COMPUTE_COMPLETE;
            telemetry.compute_complete_ns = now_ns;
            llama_step_event ev = make_event_locked(now_ns);
            llama_ev_step_compute_complete comp;
            comp.rank_mask          = compute_fold.expected_mask;
            comp.n_microbatches     = n_microbatches;
            comp.has_host_output    = plan.output_kind != LLAMA_STEP_OUTPUT_NO_HOST;
            comp.has_device_handoff = plan.has_device_handoff;
            ev.payload              = comp;
            emitted.push_back(std::move(ev));
        }

        if (state == LLAMA_STEP_STATE_COMPUTE_COMPLETE) {
            if (plan.output_kind == LLAMA_STEP_OUTPUT_NO_HOST) {
                state = LLAMA_STEP_STATE_CONSUMED;
                if (try_retire_locked(now_ns)) {
                    retired_now = true;
                }
                cv.notify_all();
            } else if (readback_fold.satisfied && payload_frozen) {
                state = LLAMA_STEP_STATE_READBACK_READY;
                telemetry.readback_ready_ns = now_ns;
                emitted.push_back(make_ready_event_locked(now_ns));
                if (future_discarded) {
                    state = LLAMA_STEP_STATE_CONSUMED;
                    if (try_retire_locked(now_ns)) {
                        retired_now = true;
                    }
                }
                cv.notify_all();
            }
        }
    }

    llama_step_error fail_locked(
            llama_step_stage                stage,
            llama_step_error                err,
            llama_step_recovery             recovery,
            int32_t                         code,
            uint64_t                        bad_rank_mask,
            int64_t                         now_ns,
            std::vector<llama_step_event> & emitted,
            bool &                          retired_now) {
        if (!llama_step_transition_allowed(state, LLAMA_STEP_STATE_FAILED, plan.output_kind)) {
            return LLAMA_STEP_ERR_INVALID_TRANSITION;
        }
        const bool before_submit = (state == LLAMA_STEP_STATE_STAGED);
        state             = LLAMA_STEP_STATE_FAILED;
        terminal_stage    = stage;
        terminal_error    = err == LLAMA_STEP_ERR_NONE ? LLAMA_STEP_ERR_STEP_FAILED : err;
        terminal_recovery = recovery;
        backend_code      = code;
        failed_rank_mask |= bad_rank_mask;
        if (before_submit) {
            drained = true;
        }
        if (!failure_emitted) {
            failure_emitted = true;
            llama_step_event ev = make_event_locked(now_ns);
            llama_ev_step_failed f;
            f.stage            = terminal_stage;
            f.error            = terminal_error;
            f.recovery         = terminal_recovery;
            f.backend_code     = backend_code;
            f.failed_rank_mask = failed_rank_mask;
            ev.payload         = f;
            emitted.push_back(std::move(ev));
        }
        if (try_retire_locked(now_ns)) {
            retired_now = true;
        }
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

llama_step_event_kind llama_step_event::kind() const noexcept {
    switch (payload.index()) {
        case 0: return LLAMA_STEP_EVENT_H2D_COMPLETE;
        case 1: return LLAMA_STEP_EVENT_COMPUTE_COMPLETE;
        case 2: return LLAMA_STEP_EVENT_COMPACT_VERIFY_READY;
        case 3: return LLAMA_STEP_EVENT_LOGITS_READY;
        case 4: return LLAMA_STEP_EVENT_DRAFT_PROPOSALS_READY;
        case 5: return LLAMA_STEP_EVENT_AUX_READY;
        case 6: return LLAMA_STEP_EVENT_MIXED_READY;
        case 7: return LLAMA_STEP_EVENT_FAILED;
        default: return LLAMA_STEP_EVENT_FAILED;
    }
}

bool llama_step_event::is_host_ready() const noexcept {
    switch (kind()) {
        case LLAMA_STEP_EVENT_COMPACT_VERIFY_READY:
        case LLAMA_STEP_EVENT_LOGITS_READY:
        case LLAMA_STEP_EVENT_DRAFT_PROPOSALS_READY:
        case LLAMA_STEP_EVENT_AUX_READY:
        case LLAMA_STEP_EVENT_MIXED_READY:
            return true;
        case LLAMA_STEP_EVENT_H2D_COMPLETE:
        case LLAMA_STEP_EVENT_COMPUTE_COMPLETE:
        case LLAMA_STEP_EVENT_FAILED:
            return false;
    }
    return false;
}

bool llama_step_event::is_terminal_failure() const noexcept {
    return kind() == LLAMA_STEP_EVENT_FAILED;
}

//
// llama_device_handoff_lease
//

llama_device_handoff_lease::llama_device_handoff_lease(
        std::shared_ptr<llama_step_record> record,
        llama_step_id                      producer_id,
        llama_seq_id                       seq_id,
        int32_t                            first_row,
        int32_t                            n_rows,
        int64_t                            ring_dst_row,
        uint64_t                           ring_generation,
        ggml_backend_event_t               dep_event) noexcept
    : record_(std::move(record))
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
    , producer_id_(other.producer_id_)
    , seq_id_(other.seq_id_)
    , first_row_(other.first_row_)
    , n_rows_(other.n_rows_)
    , ring_dst_row_(other.ring_dst_row_)
    , ring_generation_(other.ring_generation_)
    , dep_event_(other.dep_event_) {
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
        producer_id_     = other.producer_id_;
        seq_id_          = other.seq_id_;
        first_row_       = other.first_row_;
        n_rows_          = other.n_rows_;
        ring_dst_row_    = other.ring_dst_row_;
        ring_generation_ = other.ring_generation_;
        dep_event_       = other.dep_event_;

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
    return record_ != nullptr && producer_id_.valid();
}

void llama_device_handoff_lease::release() noexcept {
    if (!record_) {
        return;
    }
    auto rec = std::move(record_);
    const llama_step_id id = producer_id_;
    producer_id_     = {};
    seq_id_          = -1;
    first_row_       = 0;
    n_rows_          = 0;
    ring_dst_row_    = -1;
    ring_generation_ = 0;
    dep_event_       = nullptr;

    bool retired_now = false;
    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        if (rec->active_device_leases > 0) {
            rec->active_device_leases--;
        }
        if (rec->active_device_leases == 0 && rec->active_host_leases == 0) {
            retired_now = rec->try_retire_locked(llama_step_executor::steady_now_ns());
        }
    }
    if (retired_now && rec->shared) {
        rec->shared->notify_retired(id);
    }
}

//
// llama_host_output_lease
//

llama_host_output_lease::llama_host_output_lease(
        std::shared_ptr<llama_step_record> record,
        llama_step_id                      expected_id,
        llama_step_output_kind             expected_kind) noexcept
    : record_(std::move(record))
    , expected_id_(expected_id)
    , expected_kind_(expected_kind) {}

llama_host_output_lease::~llama_host_output_lease() noexcept {
    release();
}

llama_host_output_lease::llama_host_output_lease(llama_host_output_lease && other) noexcept
    : record_(std::move(other.record_))
    , expected_id_(other.expected_id_)
    , expected_kind_(other.expected_kind_) {
    other.expected_id_   = {};
    other.expected_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;
}

llama_host_output_lease & llama_host_output_lease::operator=(llama_host_output_lease && other) noexcept {
    if (this != &other) {
        release();
        record_        = std::move(other.record_);
        expected_id_   = other.expected_id_;
        expected_kind_ = other.expected_kind_;
        other.expected_id_   = {};
        other.expected_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;
    }
    return *this;
}

bool llama_host_output_lease::check_generation_locked() const noexcept {
    return record_ != nullptr &&
           expected_id_.valid() &&
           record_->id == expected_id_ &&
           record_->plan.output_kind == expected_kind_ &&
           record_->state == LLAMA_STEP_STATE_CONSUMED &&
           record_->active_host_leases > 0 &&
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
    if (!check_generation_locked()) {
        return {};
    }
    record_->active_host_leases++;
    if (record_->shared) {
        record_->shared->total_active_host_leases.fetch_add(1, std::memory_order_acq_rel);
    }
    return llama_host_output_lease(record_, expected_id_, expected_kind_);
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
            out.next_token        = v.target_token;
            out.next_token_logprob = v.target_logprob;
            out.has_next_token    = true;
            out.has_next_logprob  = v.has_logprob;
            out.all_draft_matched = false;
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

void llama_host_output_lease::release() noexcept {
    if (!record_) {
        return;
    }
    auto rec = std::move(record_);
    const llama_step_id id = expected_id_;
    expected_id_   = {};
    expected_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;

    bool retired_now = false;
    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        if (rec->active_host_leases > 0) {
            rec->active_host_leases--;
            if (rec->shared) {
                rec->shared->total_active_host_leases.fetch_sub(1, std::memory_order_acq_rel);
            }
            if (rec->active_host_leases == 0) {
                const int64_t now_ns = llama_step_executor::steady_now_ns();
                rec->telemetry.last_release_ns = now_ns;
                retired_now = rec->try_retire_locked(now_ns);
            }
        }
    }
    if (retired_now && rec->shared) {
        rec->shared->notify_retired(id);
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

llama_step_result<llama_host_output_lease> llama_step_future::take_ready(const llama_step_event & ev) {
    if (!valid()) {
        return llama_step_result<llama_host_output_lease>::failure(LLAMA_STEP_ERR_ALREADY_CONSUMED);
    }
    if (output_kind_ == LLAMA_STEP_OUTPUT_NO_HOST) {
        return llama_step_result<llama_host_output_lease>::failure(LLAMA_STEP_ERR_NO_HOST_OUTPUT);
    }
    if (ev.meta.step != id_) {
        return llama_step_result<llama_host_output_lease>::failure(LLAMA_STEP_ERR_GENERATION_MISMATCH);
    }

    if (ev.is_terminal_failure()) {
        std::lock_guard<std::mutex> lock(record_->mtx);
        if (record_->state != LLAMA_STEP_STATE_FAILED && record_->state != LLAMA_STEP_STATE_CANCELLED) {
            return llama_step_result<llama_host_output_lease>::failure(LLAMA_STEP_ERR_NOT_READY);
        }
        const llama_step_error err = record_->state == LLAMA_STEP_STATE_CANCELLED
                ? LLAMA_STEP_ERR_STEP_CANCELLED
                : (record_->terminal_error != LLAMA_STEP_ERR_NONE ? record_->terminal_error : LLAMA_STEP_ERR_STEP_FAILED);
        record_.reset();
        id_          = {};
        output_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;
        return llama_step_result<llama_host_output_lease>::failure(err);
    }

    if (!ev.is_host_ready()) {
        return llama_step_result<llama_host_output_lease>::failure(LLAMA_STEP_ERR_NOT_READY);
    }
    if (ev.kind() != ready_event_kind_for(output_kind_)) {
        return llama_step_result<llama_host_output_lease>::failure(LLAMA_STEP_ERR_OUTPUT_KIND_MISMATCH);
    }

    std::shared_ptr<llama_step_record> rec;
    llama_step_id claimed_id = {};
    llama_step_output_kind claimed_kind = LLAMA_STEP_OUTPUT_NO_HOST;
    {
        std::lock_guard<std::mutex> lock(record_->mtx);
        if (record_->state == LLAMA_STEP_STATE_FAILED) {
            const llama_step_error err = record_->terminal_error != LLAMA_STEP_ERR_NONE
                    ? record_->terminal_error : LLAMA_STEP_ERR_STEP_FAILED;
            record_.reset();
            id_          = {};
            output_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;
            return llama_step_result<llama_host_output_lease>::failure(err);
        }
        if (record_->state == LLAMA_STEP_STATE_CANCELLED) {
            record_.reset();
            id_          = {};
            output_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;
            return llama_step_result<llama_host_output_lease>::failure(LLAMA_STEP_ERR_STEP_CANCELLED);
        }
        if (record_->claimed) {
            return llama_step_result<llama_host_output_lease>::failure(LLAMA_STEP_ERR_ALREADY_CONSUMED);
        }
        if (record_->state != LLAMA_STEP_STATE_READBACK_READY || !record_->payload_frozen) {
            return llama_step_result<llama_host_output_lease>::failure(LLAMA_STEP_ERR_NOT_READY);
        }

        record_->state = LLAMA_STEP_STATE_CONSUMED;
        record_->claimed = true;
        record_->active_host_leases = 1;
        record_->telemetry.host_taken_ns = llama_step_executor::steady_now_ns();
        if (record_->shared) {
            record_->shared->total_active_host_leases.fetch_add(1, std::memory_order_acq_rel);
        }
        rec          = std::move(record_);
        claimed_id   = id_;
        claimed_kind = output_kind_;
        id_          = {};
        output_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;
    }

    return llama_step_result<llama_host_output_lease>::success(
            llama_host_output_lease(std::move(rec), claimed_id, claimed_kind));
}

llama_step_result<llama_host_output_lease> llama_step_future::await_host() {
    if (!valid()) {
        return llama_step_result<llama_host_output_lease>::failure(LLAMA_STEP_ERR_ALREADY_CONSUMED);
    }
    if (output_kind_ == LLAMA_STEP_OUTPUT_NO_HOST) {
        return llama_step_result<llama_host_output_lease>::failure(LLAMA_STEP_ERR_NO_HOST_OUTPUT);
    }

    std::function<void()> waiter;
    {
        std::lock_guard<std::mutex> lock(record_->mtx);
        if (record_->state != LLAMA_STEP_STATE_READBACK_READY &&
                record_->state != LLAMA_STEP_STATE_FAILED &&
                record_->state != LLAMA_STEP_STATE_CANCELLED &&
                record_->state != LLAMA_STEP_STATE_RETIRED) {
            waiter = record_->wait_fn;
        }
    }
    if (waiter) {
        waiter();
    }

    std::shared_ptr<llama_step_record> rec;
    llama_step_id claimed_id = {};
    llama_step_output_kind claimed_kind = LLAMA_STEP_OUTPUT_NO_HOST;
    {
        std::unique_lock<std::mutex> lock(record_->mtx);
        record_->cv.wait(lock, [&]() {
            return record_->state == LLAMA_STEP_STATE_READBACK_READY ||
                   record_->state == LLAMA_STEP_STATE_FAILED ||
                   record_->state == LLAMA_STEP_STATE_CANCELLED ||
                   record_->state == LLAMA_STEP_STATE_RETIRED;
        });

        if (record_->state == LLAMA_STEP_STATE_FAILED) {
            const llama_step_error err = record_->terminal_error != LLAMA_STEP_ERR_NONE
                    ? record_->terminal_error : LLAMA_STEP_ERR_STEP_FAILED;
            record_.reset();
            id_          = {};
            output_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;
            return llama_step_result<llama_host_output_lease>::failure(err);
        }
        if (record_->state == LLAMA_STEP_STATE_CANCELLED) {
            record_.reset();
            id_          = {};
            output_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;
            return llama_step_result<llama_host_output_lease>::failure(LLAMA_STEP_ERR_STEP_CANCELLED);
        }
        if (record_->claimed || record_->state != LLAMA_STEP_STATE_READBACK_READY || !record_->payload_frozen) {
            record_.reset();
            id_          = {};
            output_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;
            return llama_step_result<llama_host_output_lease>::failure(LLAMA_STEP_ERR_ALREADY_CONSUMED);
        }

        record_->state = LLAMA_STEP_STATE_CONSUMED;
        record_->claimed = true;
        record_->active_host_leases = 1;
        record_->telemetry.host_taken_ns = llama_step_executor::steady_now_ns();
        if (record_->shared) {
            record_->shared->total_active_host_leases.fetch_add(1, std::memory_order_acq_rel);
        }
        rec          = std::move(record_);
        claimed_id   = id_;
        claimed_kind = output_kind_;
        id_          = {};
        output_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;
    }

    return llama_step_result<llama_host_output_lease>::success(
            llama_host_output_lease(std::move(rec), claimed_id, claimed_kind));
}

llama_step_result<llama_device_handoff_lease> llama_step_future::take_device_handoff(
        llama_seq_id         seq_id,
        int32_t              first_row,
        int32_t              n_rows,
        int64_t              ring_dst_row,
        uint64_t             ring_generation,
        ggml_backend_event_t dep_event) const {
    if (!valid()) {
        return llama_step_result<llama_device_handoff_lease>::failure(LLAMA_STEP_ERR_ALREADY_CONSUMED);
    }
    std::lock_guard<std::mutex> lock(record_->mtx);
    if (record_->state == LLAMA_STEP_STATE_EMPTY ||
            record_->state == LLAMA_STEP_STATE_STAGED ||
            record_->state == LLAMA_STEP_STATE_FAILED ||
            record_->state == LLAMA_STEP_STATE_CANCELLED ||
            record_->state == LLAMA_STEP_STATE_RETIRED) {
        return llama_step_result<llama_device_handoff_lease>::failure(LLAMA_STEP_ERR_INVALID_TRANSITION);
    }
    record_->active_device_leases++;
    return llama_step_result<llama_device_handoff_lease>::success(
            llama_device_handoff_lease(record_, id_, seq_id, first_row, n_rows, ring_dst_row, ring_generation, dep_event));
}

void llama_step_future::discard() noexcept {
    if (!record_) {
        return;
    }
    auto rec = std::move(record_);
    const llama_step_id id = id_;
    id_          = {};
    output_kind_ = LLAMA_STEP_OUTPUT_NO_HOST;

    bool retired_now = false;
    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        rec->future_discarded = true;
        if (rec->state == LLAMA_STEP_STATE_READBACK_READY && !rec->claimed) {
            rec->state = LLAMA_STEP_STATE_CONSUMED;
            retired_now = rec->try_retire_locked(llama_step_executor::steady_now_ns());
        } else if (rec->state == LLAMA_STEP_STATE_CONSUMED) {
            retired_now = rec->try_retire_locked(llama_step_executor::steady_now_ns());
        }
    }
    if (retired_now && rec->shared) {
        rec->shared->notify_retired(id);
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

    explicit impl(uint64_t epoch) : shared(std::make_shared<executor_shared>()) {
        shared->context_epoch = epoch;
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
    : impl_(std::make_unique<impl>(context_epoch == 0 ? next_context_epoch() : context_epoch)) {}

llama_step_executor::~llama_step_executor() noexcept {
    if (!impl_) {
        return;
    }
    std::lock_guard<std::mutex> lock(impl_->shared->inbox_mtx);
    impl_->shared->alive     = false;
    impl_->shared->on_event  = nullptr;
    impl_->shared->on_retire = nullptr;
}

uint64_t llama_step_executor::context_epoch() const noexcept {
    return impl_->shared->context_epoch;
}

llama_step_result<llama_step_id> llama_step_executor::stage(const llama_step_plan & plan) {
    if (plan.n_ranks == 0 || plan.n_ranks > LLAMA_STEP_MAX_RANKS) {
        return llama_step_result<llama_step_id>::failure(LLAMA_STEP_ERR_INVALID_PLAN);
    }
    const uint64_t all_mask = rank_all_mask(plan.n_ranks);
    if (plan.compute_rank_mask == 0 || (plan.compute_rank_mask & ~all_mask) != 0) {
        return llama_step_result<llama_step_id>::failure(LLAMA_STEP_ERR_INVALID_PLAN);
    }
    if ((plan.h2d_rank_mask & ~all_mask) != 0 || (plan.readback_rank_mask & ~all_mask) != 0) {
        return llama_step_result<llama_step_id>::failure(LLAMA_STEP_ERR_INVALID_PLAN);
    }
    if (!plan.no_h2d_copy_needed && plan.h2d_rank_mask == 0) {
        return llama_step_result<llama_step_id>::failure(LLAMA_STEP_ERR_INVALID_PLAN);
    }
    if (plan.output_kind == LLAMA_STEP_OUTPUT_NO_HOST) {
        if (plan.readback_rank_mask != 0) {
            return llama_step_result<llama_step_id>::failure(LLAMA_STEP_ERR_INVALID_PLAN);
        }
    } else {
        if (plan.readback_rank_mask == 0) {
            return llama_step_result<llama_step_id>::failure(LLAMA_STEP_ERR_INVALID_PLAN);
        }
        if (has_active_host_readers()) {
            return llama_step_result<llama_step_id>::failure(LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY);
        }
    }

    auto rec = std::make_shared<llama_step_record>();
    rec->shared = impl_->shared;
    rec->plan   = plan;
    rec->state  = LLAMA_STEP_STATE_STAGED;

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

    llama_step_id id = {};
    {
        std::lock_guard<std::mutex> lock(impl_->records_mtx);
        id.context_epoch = impl_->shared->context_epoch;
        id.generation    = impl_->next_generation++;
        rec->id          = id;
        impl_->records.emplace(id.generation, rec);
        impl_->generation_order.push_back(id.generation);
    }

    return llama_step_result<llama_step_id>::success(std::move(id));
}

llama_step_result<llama_step_future> llama_step_executor::submit(
        llama_step_id         id,
        std::function<void()> wait_fn) {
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
        if (rec->plan.output_kind != LLAMA_STEP_OUTPUT_NO_HOST && has_active_host_readers()) {
            return llama_step_result<llama_step_future>::failure(LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY);
        }
        const int64_t now_ns = steady_now_ns();
        rec->state                     = LLAMA_STEP_STATE_SUBMITTED;
        rec->was_submitted             = true;
        rec->wait_fn                   = std::move(wait_fn);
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
    std::vector<llama_step_event> emitted;
    bool retired_now = false;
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
                    LLAMA_STEP_RECOVERY_RETRYABLE, 0, bit, ts, emitted, retired_now);
        } else if ((rec->h2d_fold.completed_mask & bit) == 0 && rec->h2d_fold.failed_mask == 0) {
            rec->h2d_fold.completed_mask |= bit;
            if (rec->h2d_fold.sealed && rec->h2d_fold.completed_mask == rec->h2d_fold.expected_mask) {
                rec->h2d_fold.satisfied = true;
            }
            rec->advance_milestones_locked(ts, emitted, retired_now);
        }
    }
    impl_->shared->publish_events(emitted);
    if (retired_now) {
        impl_->shared->notify_retired(id);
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
    std::vector<llama_step_event> emitted;
    bool retired_now = false;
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
                    LLAMA_STEP_RECOVERY_EPOCH_POISONED, 0, bit, ts, emitted, retired_now);
        } else if ((rec->compute_fold.completed_mask & bit) == 0 && rec->compute_fold.failed_mask == 0) {
            rec->compute_fold.completed_mask |= bit;
            if (rec->compute_fold.sealed && rec->compute_fold.completed_mask == rec->compute_fold.expected_mask) {
                rec->compute_fold.satisfied = true;
            }
            rec->advance_milestones_locked(ts, emitted, retired_now);
        }
    }
    impl_->shared->publish_events(emitted);
    if (retired_now) {
        impl_->shared->notify_retired(id);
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
    std::vector<llama_step_event> emitted;
    bool retired_now = false;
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
                    LLAMA_STEP_RECOVERY_RETRYABLE, 0, bit, ts, emitted, retired_now);
        } else if ((rec->readback_fold.completed_mask & bit) == 0 && rec->readback_fold.failed_mask == 0) {
            rec->readback_fold.completed_mask |= bit;
            if (rec->readback_fold.sealed && rec->readback_fold.completed_mask == rec->readback_fold.expected_mask) {
                rec->readback_fold.satisfied = true;
            }
            rec->advance_milestones_locked(ts, emitted, retired_now);
        }
    }
    impl_->shared->publish_events(emitted);
    if (retired_now) {
        impl_->shared->notify_retired(id);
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
    std::vector<llama_step_event> emitted;
    bool retired_now = false;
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
        rec->advance_milestones_locked(steady_now_ns(), emitted, retired_now);
    }
    impl_->shared->publish_events(emitted);
    if (retired_now) {
        impl_->shared->notify_retired(id);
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
    std::vector<llama_step_event> emitted;
    bool retired_now = false;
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
        rec->advance_milestones_locked(ts, emitted, retired_now);
    }
    impl_->shared->publish_events(emitted);
    if (retired_now) {
        impl_->shared->notify_retired(id);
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
    std::vector<llama_step_event> emitted;
    bool retired_now = false;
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
        rec->advance_milestones_locked(ts, emitted, retired_now);
    }
    impl_->shared->publish_events(emitted);
    if (retired_now) {
        impl_->shared->notify_retired(id);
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
    std::vector<llama_step_event> emitted;
    bool retired_now = false;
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
        rec->readback_fold.completed_mask = rec->readback_fold.expected_mask;
        rec->readback_fold.satisfied      = true;
        for (uint32_t r = 0; r < rec->plan.n_ranks; ++r) {
            if (rec->readback_fold.expected_mask & (uint64_t(1) << r)) {
                rec->telemetry.ranks[r].readback_done_ns = ts;
            }
        }
        rec->advance_milestones_locked(ts, emitted, retired_now);
    }
    impl_->shared->publish_events(emitted);
    if (retired_now) {
        impl_->shared->notify_retired(id);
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
    std::vector<llama_step_event> emitted;
    bool retired_now = false;
    llama_step_error res = LLAMA_STEP_ERR_NONE;
    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        res = rec->fail_locked(stage, err, recovery, backend_code, failed_rank_mask, steady_now_ns(), emitted, retired_now);
    }
    impl_->shared->publish_events(emitted);
    if (retired_now) {
        impl_->shared->notify_retired(id);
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
    std::vector<llama_step_event> emitted;
    bool retired_now = false;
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
            // Cancelled before any GPU enqueue: retire directly with no pretend GPU event.
            rec->drained = true;
        } else if (prev == LLAMA_STEP_STATE_READBACK_READY) {
            // Cancel after terminal success discards unclaimed output without a second terminal error.
            rec->drained = true;
        } else if (!rec->failure_emitted) {
            rec->failure_emitted = true;
            llama_step_event ev = rec->make_event_locked(now_ns);
            llama_ev_step_failed f;
            f.stage = prev == LLAMA_STEP_STATE_SUBMITTED
                    ? LLAMA_STEP_STAGE_H2D
                    : (prev == LLAMA_STEP_STATE_H2D_COMPLETE ? LLAMA_STEP_STAGE_COMPUTE : LLAMA_STEP_STAGE_READBACK);
            f.error    = LLAMA_STEP_ERR_STEP_CANCELLED;
            f.recovery = LLAMA_STEP_RECOVERY_CANCELLED;
            ev.payload = f;
            emitted.push_back(std::move(ev));
        }
        retired_now = rec->try_retire_locked(now_ns);
        rec->cv.notify_all();
    }
    impl_->shared->publish_events(emitted);
    if (retired_now) {
        impl_->shared->notify_retired(id);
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
    bool retired_now = false;
    {
        std::lock_guard<std::mutex> lock(rec->mtx);
        if (rec->state != LLAMA_STEP_STATE_FAILED && rec->state != LLAMA_STEP_STATE_CANCELLED) {
            return LLAMA_STEP_ERR_INVALID_TRANSITION;
        }
        rec->drained = true;
        if (rec->active_host_leases != 0 || rec->active_device_leases != 0) {
            return LLAMA_STEP_ERR_LEASES_ACTIVE;
        }
        retired_now = rec->try_retire_locked(steady_now_ns());
    }
    if (retired_now) {
        impl_->shared->notify_retired(id);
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
    if (!id.valid() || id.context_epoch != impl_->shared->context_epoch) {
        return llama_step_result<llama_device_handoff_lease>::failure(LLAMA_STEP_ERR_GENERATION_MISMATCH);
    }
    auto rec = impl_->find_record(id);
    if (!rec) {
        return llama_step_result<llama_device_handoff_lease>::failure(LLAMA_STEP_ERR_NOT_FOUND);
    }
    std::lock_guard<std::mutex> lock(rec->mtx);
    if (rec->state == LLAMA_STEP_STATE_EMPTY ||
            rec->state == LLAMA_STEP_STATE_STAGED ||
            rec->state == LLAMA_STEP_STATE_FAILED ||
            rec->state == LLAMA_STEP_STATE_CANCELLED ||
            rec->state == LLAMA_STEP_STATE_RETIRED) {
        return llama_step_result<llama_device_handoff_lease>::failure(LLAMA_STEP_ERR_INVALID_TRANSITION);
    }
    rec->active_device_leases++;
    return llama_step_result<llama_device_handoff_lease>::success(
            llama_device_handoff_lease(rec, id, seq_id, first_row, n_rows, ring_dst_row, ring_generation, dep_event));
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

uint32_t llama_step_executor::active_host_lease_count(llama_step_id id) const noexcept {
    auto rec = impl_->find_record(id);
    if (!rec) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(rec->mtx);
    return rec->active_host_leases;
}

uint32_t llama_step_executor::active_device_lease_count(llama_step_id id) const noexcept {
    auto rec = impl_->find_record(id);
    if (!rec) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(rec->mtx);
    return rec->active_device_leases;
}

uint32_t llama_step_executor::total_active_host_leases() const noexcept {
    return impl_->shared->total_active_host_leases.load(std::memory_order_acquire);
}

bool llama_step_executor::has_active_host_readers() const noexcept {
    return total_active_host_leases() > 0;
}

llama_step_error llama_step_executor::check_output_storage_writable() const noexcept {
    return has_active_host_readers() ? LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY : LLAMA_STEP_ERR_NONE;
}

void llama_step_executor::set_event_callback(std::function<void(const llama_step_event &)> cb) {
    std::lock_guard<std::mutex> lock(impl_->shared->inbox_mtx);
    impl_->shared->on_event = std::move(cb);
}

void llama_step_executor::set_retire_callback(std::function<void(llama_step_id)> cb) {
    std::lock_guard<std::mutex> lock(impl_->shared->inbox_mtx);
    impl_->shared->on_retire = std::move(cb);
}

std::vector<llama_step_event> llama_step_executor::drain_events() {
    std::vector<llama_step_event> out;
    const int64_t now_ns = steady_now_ns();
    std::lock_guard<std::mutex> lock(impl_->shared->inbox_mtx);
    out.reserve(impl_->shared->inbox.size());
    while (!impl_->shared->inbox.empty()) {
        auto ev = std::move(impl_->shared->inbox.front());
        impl_->shared->inbox.pop_front();
        ev.meta.telemetry.inbox_delivered_ns = now_ns;
        out.push_back(std::move(ev));
    }
    return out;
}

bool llama_step_executor::pop_event(llama_step_event & out) {
    std::lock_guard<std::mutex> lock(impl_->shared->inbox_mtx);
    if (impl_->shared->inbox.empty()) {
        return false;
    }
    out = std::move(impl_->shared->inbox.front());
    impl_->shared->inbox.pop_front();
    out.meta.telemetry.inbox_delivered_ns = steady_now_ns();
    return true;
}

size_t llama_step_executor::pending_event_count() const noexcept {
    std::lock_guard<std::mutex> lock(impl_->shared->inbox_mtx);
    return impl_->shared->inbox.size();
}

void llama_step_executor::prune_retired(size_t keep_recent) {
    std::lock_guard<std::mutex> lock(impl_->records_mtx);
    while (impl_->generation_order.size() > keep_recent) {
        const uint64_t gen = impl_->generation_order.front();
        const auto it = impl_->records.find(gen);
        if (it == impl_->records.end()) {
            impl_->generation_order.pop_front();
            continue;
        }
        bool is_retired = false;
        {
            std::lock_guard<std::mutex> rlock(it->second->mtx);
            is_retired = (it->second->state == LLAMA_STEP_STATE_RETIRED);
        }
        if (!is_retired) {
            break;
        }
        impl_->records.erase(it);
        impl_->generation_order.pop_front();
    }
}
