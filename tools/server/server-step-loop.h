#pragma once

#include "server-fsm-contract.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

// Pure CPU reactive step-loop coordinator: poll -> reduce -> dispatch.
// Owns the single semantic writer for slot, request, turn, and read-grant lifecycles.

namespace server_fsm {

// Initial slot snapshot passed via ValueArena in EpochReady.
struct SlotInit {
    Slot          key;
    CommittedView committed;
    bool          has_resident    = false;
    bool          is_backed_up    = false;
    i32           resident_tokens = 0;
    u64           victim_cost     = 0;
};
static_assert(is_wire_pod<SlotInit>);

// Append-only typed CPU value-block store indexed by Slice / Values<T>.
// Block IDs are monotonic and never recycled while in use.
class ValueArena {
public:
    Values<StepMember> put_members(std::vector<StepMember> items);
    Values<StepRow>    put_rows(std::vector<StepRow> items);
    Values<RowMap>     put_row_maps(std::vector<RowMap> items);
    Values<SamplingJob> put_jobs(std::vector<SamplingJob> items);
    Values<Verdict>    put_verdicts(std::vector<Verdict> items);
    Values<PhaseInput> put_phase_inputs(std::vector<PhaseInput> items);
    Values<Frame>      put_frames(std::vector<Frame> items);
    Values<ApplyRow>   put_apply_rows(std::vector<ApplyRow> items);
    Values<MemberEnd>  put_member_ends(std::vector<MemberEnd> items);
    Values<StepFailed> put_step_failed(std::vector<StepFailed> items);
    Values<Watch>      put_watches(std::vector<Watch> items);
    Values<Need>       put_needs(std::vector<Need> items);
    Slice              put_i32(std::vector<i32> items);
    Slice              put_slot_inits(std::vector<SlotInit> items);

    const std::vector<StepMember> *  get(Values<StepMember> ref) const;
    const std::vector<StepRow> *     get(Values<StepRow> ref) const;
    const std::vector<RowMap> *      get(Values<RowMap> ref) const;
    const std::vector<SamplingJob> * get(Values<SamplingJob> ref) const;
    const std::vector<Verdict> *     get(Values<Verdict> ref) const;
    const std::vector<PhaseInput> *  get(Values<PhaseInput> ref) const;
    const std::vector<Frame> *       get(Values<Frame> ref) const;
    const std::vector<ApplyRow> *    get(Values<ApplyRow> ref) const;
    const std::vector<MemberEnd> *   get(Values<MemberEnd> ref) const;
    const std::vector<StepFailed> *  get(Values<StepFailed> ref) const;
    const std::vector<Watch> *       get(Values<Watch> ref) const;
    const std::vector<Need> *        get(Values<Need> ref) const;
    const std::vector<i32> *         get_i32(Slice ref) const;
    const std::vector<SlotInit> *    get_slot_inits(Slice ref) const;

    void clear();
    // Free transient per-turn blocks when no turn, read grant, or outbox command is live.
    void clear_turn_blocks();

private:
    u64 next_block_ = 1;
    std::unordered_map<u64, std::vector<StepMember>>  members_;
    std::unordered_map<u64, std::vector<StepRow>>     rows_;
    std::unordered_map<u64, std::vector<RowMap>>      row_maps_;
    std::unordered_map<u64, std::vector<SamplingJob>> jobs_;
    std::unordered_map<u64, std::vector<Verdict>>     verdicts_;
    std::unordered_map<u64, std::vector<PhaseInput>>  phase_inputs_;
    std::unordered_map<u64, std::vector<Frame>>       frames_;
    std::unordered_map<u64, std::vector<ApplyRow>>    apply_rows_;
    std::unordered_map<u64, std::vector<MemberEnd>>   member_ends_;
    std::unordered_map<u64, std::vector<StepFailed>>  step_failed_;
    std::unordered_map<u64, std::vector<Watch>>       watches_;
    std::unordered_map<u64, std::vector<Need>>        needs_;
    std::unordered_map<u64, std::vector<i32>>         i32_blocks_;
    std::unordered_map<u64, std::vector<SlotInit>>    slot_inits_;
};

// Thread-safe wakeable mailbox prioritizing completions over ingress arrivals.
class EventMailbox {
public:
    u64  wake_sequence() const;
    void post(Fact fact);
    void notify_wake();

    bool empty() const;
    size_t pending_completions() const;
    size_t pending_ingress() const;

    // Drain all completions plus up to max_ingress arrival/control facts.
    std::vector<Event> take_ready_cut(size_t max_ingress, bool & has_more);

    // Park only if wake_sequence is unchanged and both queues remain empty.
    bool park_if_unchanged(u64 observed_stamp, std::optional<u64> timeout_ms = std::nullopt);

private:
    enum class Lane : u32 { completion, control, ingress };
    static Lane classify_fact(const Fact & fact) noexcept;

    mutable std::mutex      mutex_;
    std::condition_variable cv_;
    u64                     wake_seq_   = 0;
    u64                     next_order_ = 1;
    std::deque<Event>       completions_;
    std::deque<Event>       controls_;
    std::deque<Event>       ingress_;
};

// Level-predicate wait record for queued requests.
struct WaitPredicate {
    bool wait_any_seat       = false;
    i32  named_slot          = -1;
    u32  needed_seats        = 1;
    bool wait_save_key       = false;
    Save save_key;
    i32  preferred_slot      = -1;
    u64  preference_deadline = 0;
    bool wait_credit         = false;
    u64  after_credit_rev    = 0;
};

struct SlotRecord {
    Slot          key;
    CommittedView committed;
    SlotPhase     phase                = SlotPhase::idle;
    bool          has_resident         = false;
    bool          is_backed_up         = false;
    i32           resident_tokens      = 0;
    u64           victim_cost          = 0;
    u64           bound_request        = 0;
    Slot          parent_slot;
    OpKey         active_op;
    Save          active_save;
    SavePurpose   save_purpose         = SavePurpose::preserve;
    EntryKey      restore_entry;
    bool          consume_on_restore   = false;
    WorkKind      work                 = WorkKind::prefill;
    BasisKind     basis                = BasisKind::resident;
    u64           active_step          = 0;
    u64           submitted_req_rev    = 0;
    u32           spec_round           = 0;
    bool          is_replay            = false;
    Slice         replay_tokens;
    bool          awaiting_mtp_flush   = false;
    bool          release_emitted      = false;
    CloseCause    close_cause          = CloseCause::complete;
    KeepPolicy    close_keep           = KeepPolicy::discard;
};

struct RequestRecord {
    u64               id                   = 0;
    u64               revision             = 0;
    u64               arrival_seq          = 0;
    u64               spec_id              = 0;
    RequestPhase      phase                = RequestPhase::queued;
    RequestEnd        end_reason           = RequestEnd::finished;
    Arrive            spec;
    WaitPredicate     wait;
    bool              has_wait             = false;
    Slot              bound_slot;
    std::vector<Slot> child_slots;
    u64               next_stream_seq      = 1;
    u64               sampler_txn_id       = 1;
    u32               tokens_generated     = 0;
    bool              final_emitted        = false;
    bool              cancelled_or_stopped = false;
};

struct RefusedImage {
    Slot        slot;
    u64         view_rev   = 0;
    u64         budget_rev = 0;
    RefusalKind why        = RefusalKind::invalid;
};

struct ActiveTurn {
    Turn                    turn;
    TurnPhase               phase                 = TurnPhase::empty;
    Mode                    mode                  = Mode::hot;
    StepId                  current_step_id;
    std::vector<StepMember> members;
    bool                    has_pending_next_leaf = false;
    Leaf                    next_leaf;
    StepId                  next_leaf_pred;
    bool                    next_leaf_submitted   = false;
    bool                    awaiting_mtp_flush    = false;
    StepId                  mtp_flush_step_id;
    bool                    h2d_complete          = false;
    bool                    compute_complete      = false;
    bool                    no_host               = false;
    bool                    products_received     = false;
    bool                    judged_received       = false;
    bool                    resolve_emitted       = false;
    std::vector<ApplyRow>   deferred_resolve_rows;
    std::vector<Read>       turn_reads;
    std::optional<Fault>    fault;

    bool active() const noexcept {
        return phase != TurnPhase::empty && phase != TurnPhase::retired;
    }
};

struct LaneState {
    u64          epoch                     = 0;
    u64          next_serial               = 1;
    u64          next_turn_step            = 1;
    u64          next_candidate_id         = 1;
    u64          step_permit               = 1;
    u64          last_used_step_permit     = 0;
    u32          max_concurrent_saves      = 2;
    u32          saves_in_flight           = 0;
    u64          credit_rev                = 1;
    u64          save_bytes_budget         = 0;
    ServiceState service                   = ServiceState::offline;
    bool         shutdown_requested        = false;
    bool         close_epoch_emitted       = false;
    bool         serial_boundary_requested = false;
    u32          consecutive_cold_denials  = 0;
};

struct StepLoopStats {
    u64 ticks_total             = 0;
    u64 events_reduced          = 0;
    u64 submits_first           = 0;
    u64 submits_next            = 0;
    u64 denials_busy            = 0;
    u64 denials_cold            = 0;
    u64 serial_boundary_submits = 0;
    u64 reads_granted           = 0;
    u64 reads_released          = 0;
    u64 saves_pinned            = 0;
    u64 saves_completed         = 0;
    u64 saves_failed            = 0;
    u64 replays_triggered       = 0;
    u64 cancels_processed       = 0;
    u64 emits_sent              = 0;
    u64 candidate_prepares      = 0;
    u64 candidate_invalidations = 0;
    u64 candidate_survivals     = 0;
    u64 protocol_faults         = 0;
};

struct StepLoopConfig {
    u32    lookahead_depth       = 0;   // 0 = default depth-0; 1 = one CPU-only candidate
    size_t max_events_per_tick   = 64;  // bound ingress per tick so arrivals cannot starve submits
    u32    max_batch_members     = 64;  // max slots per single Turn
    bool   preserve_idle_victims = true;
};

struct StepLoopState {
    LaneState                        lane;
    std::vector<SlotRecord>          slots;
    std::vector<RequestRecord>       requests;
    std::vector<CacheEntry>          catalog;
    std::vector<RefusedImage>        refusals;
    ActiveTurn                       active_turn;
    std::vector<Read>                active_reads;
    std::vector<Changed>             known_signals;
    std::vector<Watch>               blocked_watches;
    std::optional<CandidateTemplate> candidate;
    StepLoopStats                    stats;

    SlotRecord *          find_slot(const Slot & key);
    const SlotRecord *    find_slot(const Slot & key) const;
    SlotRecord *          find_slot_by_id(i32 slot_id);
    const SlotRecord *    find_slot_by_id(i32 slot_id) const;
    RequestRecord *       find_request(u64 request_id);
    const RequestRecord * find_request(u64 request_id) const;
    u64                   signal_version(u64 domain, u64 signal) const;
    bool                  watches_satisfied() const;
    bool                  is_quiescent_for_serial_boundary() const;
    bool                  is_quiescent_for_close() const;
};

enum class TickOutcome : u32 {
    again,
    parked_idle,
    shutdown_done,
};

// Abstract non-blocking execution/IO port implemented by server_context or test fakes.
// Never invokes the reducer recursively; all answers flow back through EventMailbox.
class StepPort {
public:
    virtual ~StepPort() = default;

    // Phase 1: non-blocking poll of GPU fences, async saves/restores, and worker verdicts.
    virtual void poll_ready_now(EventMailbox & inbox) = 0;

    // Phase 3a: non-blocking dispatch for Maintenance, Judge, ReleaseRead, Supply, Resolve, Emit.
    // Returns false only on temporary backpressure (command stays ordered in the outbox).
    virtual bool dispatch_non_submit(const Command & cmd, const ValueArena & arena, EventMailbox & inbox) = 0;

    // Phase 3b: true when the submit lane accepts a TrySubmit command without waiting.
    virtual bool submit_port_writable() const = 0;

    // Phase 3c: submit at most one First or Next step per tick; must enqueue Denied or Issued.
    virtual void try_submit(const TrySubmit & submit, const ValueArena & arena, EventMailbox & inbox) = 0;
};

// Pure deterministic reducer implementing poll -> reduce -> dispatch state transitions.
class StepReducer {
public:
    explicit StepReducer(const StepLoopConfig & config) : config_(config) {}

    void reduce(StepLoopState & state, ValueArena & arena, const Event & ev, std::deque<Command> & outbox);
    void drive_cpu_ready(StepLoopState & state, ValueArena & arena, u64 now_us, std::deque<Command> & outbox);

    // Build and claim at most one TrySubmit (Next continuation or First turn) if eligible.
    std::optional<TrySubmit> bind_next_submit(StepLoopState & state, ValueArena & arena);

    bool has_actionable_cpu_work(const StepLoopState & state, u64 now_us) const;
    bool has_ready_submit(const StepLoopState & state) const;

private:
    void handle_arrive(StepLoopState & state, const Arrive & e);
    void handle_cancel_or_stop(StepLoopState & state, u64 request_id, bool is_cancel, std::deque<Command> & outbox);
    void handle_control(StepLoopState & state, const Control & e);
    void handle_shutdown(StepLoopState & state, std::deque<Command> & outbox);
    void handle_epoch_ready(StepLoopState & state, ValueArena & arena, const EpochReady & e);
    void handle_epoch_lost(StepLoopState & state, std::deque<Command> & outbox, const EpochLost & e);
    void handle_epoch_closed(StepLoopState & state, const EpochClosed & e);
    void handle_credits(StepLoopState & state, const Credits & e);
    void handle_resident_lost(StepLoopState & state, const ResidentLost & e);
    void handle_save_pinned(StepLoopState & state, std::deque<Command> & outbox, const SaveSnapshotPinned & e);
    void handle_pin_denied(StepLoopState & state, std::deque<Command> & outbox, const PinDenied & e);
    void handle_save_complete(StepLoopState & state, std::deque<Command> & outbox, const SaveComplete & e);
    void handle_save_failed(StepLoopState & state, std::deque<Command> & outbox, const SaveFailed & e);
    void handle_restore_complete(StepLoopState & state, const RestoreComplete & e);
    void handle_restore_failed(StepLoopState & state, std::deque<Command> & outbox, const RestoreFailed & e);
    void handle_slot_released(StepLoopState & state, const ReleasedAck & ack, bool was_cancel);
    void handle_h2d_complete(StepLoopState & state, const StepH2DComplete & e);
    void handle_compute_complete(StepLoopState & state, ValueArena & arena, std::deque<Command> & outbox, const StepComputeComplete & e);
    void handle_changed(StepLoopState & state, const Changed & e);
    void handle_denied(StepLoopState & state, ValueArena & arena, std::deque<Command> & outbox, const Denied & e);
    void handle_issued(StepLoopState & state, const Issued & e);
    void handle_products(StepLoopState & state, ValueArena & arena, std::deque<Command> & outbox, const Products & e);
    void handle_judged(StepLoopState & state, ValueArena & arena, std::deque<Command> & outbox, const Judged & e);
    void handle_next_leaf(StepLoopState & state, const NextLeaf & e);
    void handle_gpu_fault(StepLoopState & state, const GpuFault & e);
    void handle_retired(StepLoopState & state, ValueArena & arena, std::deque<Command> & outbox, const Retired & e);

    void release_read_once(StepLoopState & state, const Read & reader, std::deque<Command> & outbox);
    void emit_release_slot_once(StepLoopState & state, SlotRecord & slot, CloseCause cause, KeepPolicy keep, std::deque<Command> & outbox);
    void invalidate_candidate_for_slot(StepLoopState & state, i32 slot_id);
    void invalidate_candidate_for_request(StepLoopState & state, u64 request_id);
    void revalidate_candidate_after_retire(StepLoopState & state);
    void maybe_prepare_candidate(StepLoopState & state);
    void try_admit_queued(StepLoopState & state, u64 now_us, std::deque<Command> & outbox);
    void try_close_epoch_if_draining(StepLoopState & state, std::deque<Command> & outbox);
    bool is_image_refused(const StepLoopState & state, const Slot & slot, u64 view_rev) const;
    bool is_wait_satisfied(const StepLoopState & state, const RequestRecord & req, u64 now_us) const;
    void wake_matching_waiters(StepLoopState & state, i32 slot_id, const std::optional<Save> & save_key, bool credit_changed);

    StepLoopConfig config_;
};

// Reactive step-loop coordinator executing one bounded tick in canonical order:
// 1) poll non-blocking GPU & async save/restore completions
// 2) reduce ordered cut + drive bounded CPU admission/candidate work
// 3) dispatch non-blocking commands + submit at most ONE ready GPU step (Next or First)
class ReactiveStepLoop {
public:
    explicit ReactiveStepLoop(StepLoopConfig config = {});

    // Execute one non-blocking reactive tick. Never sleeps or blocks on GPU/DMA.
    [[nodiscard]] TickOutcome tick(StepPort & port, u64 now_us = 0);

    // Park only when the last tick returned parked_idle and wake_sequence is unchanged.
    bool park_if_unchanged(std::optional<u64> timeout_ms = std::nullopt);

    // Post an external host or completion event into the wakeable mailbox.
    void post(Fact fact);

    // Convenience helper to initialize a fresh epoch with n_slots empty idle slots.
    void init_epoch(u64 epoch, u32 n_slots, u32 max_saves = 2, u64 save_bytes_budget = 0);

    // Convenience helper to initialize a fresh epoch with explicit SlotInit records.
    void init_epoch_with_slots(u64 epoch, std::vector<SlotInit> slot_inits, u32 max_saves = 2, u64 save_bytes_budget = 0);

    // Reclaim terminal request records and transient turn arena blocks once quiescent.
    void gc_quiescent();

    ValueArena &          arena() noexcept { return arena_; }
    const ValueArena &    arena() const noexcept { return arena_; }
    EventMailbox &        mailbox() noexcept { return mailbox_; }
    const EventMailbox &  mailbox() const noexcept { return mailbox_; }
    const StepLoopState & state() const noexcept { return state_; }
    const StepLoopConfig & config() const noexcept { return config_; }
    u64                   last_wake_stamp() const noexcept { return last_stamp_; }
    size_t                pending_outbox_size() const noexcept { return outbox_.size(); }

private:
    StepLoopConfig      config_;
    ValueArena          arena_;
    EventMailbox        mailbox_;
    StepLoopState       state_;
    StepReducer         reducer_;
    std::deque<Command> outbox_;
    u64                 last_stamp_ = 0;
};

} // namespace server_fsm
