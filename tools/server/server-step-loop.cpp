#include "server-step-loop.h"

#include <algorithm>
#include <chrono>
#include <utility>

namespace server_fsm {

namespace {

template <class T>
Values<T> arena_put(u64 & next_block, std::unordered_map<u64, std::vector<T>> & store, std::vector<T> items) {
    const u64 id = next_block++;
    const u32 n  = static_cast<u32>(items.size());
    store.emplace(id, std::move(items));
    return Values<T>{ Slice{ id, 0, n } };
}

template <class T>
const std::vector<T> * arena_get(const std::unordered_map<u64, std::vector<T>> & store, Values<T> ref) {
    if (ref.range.block == 0) {
        return nullptr;
    }
    const auto it = store.find(ref.range.block);
    return it == store.end() ? nullptr : &it->second;
}

bool slot_is_immediately_admissible(
        const StepLoopState & state,
        const SlotRecord & slot,
        bool preserve_idle_victims,
        bool image_refused) {
    if (slot.phase != SlotPhase::idle) {
        return false;
    }
    if (!slot.has_resident || slot.is_backed_up || !preserve_idle_victims || image_refused) {
        return true;
    }
    (void) state;
    return false;
}

} // namespace

//
// ValueArena
//

Values<StepMember>  ValueArena::put_members(std::vector<StepMember> items)     { return arena_put(next_block_, members_, std::move(items)); }
Values<StepRow>     ValueArena::put_rows(std::vector<StepRow> items)           { return arena_put(next_block_, rows_, std::move(items)); }
Values<RowMap>      ValueArena::put_row_maps(std::vector<RowMap> items)        { return arena_put(next_block_, row_maps_, std::move(items)); }
Values<SamplingJob> ValueArena::put_jobs(std::vector<SamplingJob> items)       { return arena_put(next_block_, jobs_, std::move(items)); }
Values<Verdict>     ValueArena::put_verdicts(std::vector<Verdict> items)       { return arena_put(next_block_, verdicts_, std::move(items)); }
Values<PhaseInput>  ValueArena::put_phase_inputs(std::vector<PhaseInput> items){ return arena_put(next_block_, phase_inputs_, std::move(items)); }
Values<Frame>       ValueArena::put_frames(std::vector<Frame> items)           { return arena_put(next_block_, frames_, std::move(items)); }
Values<ApplyRow>    ValueArena::put_apply_rows(std::vector<ApplyRow> items)    { return arena_put(next_block_, apply_rows_, std::move(items)); }
Values<MemberEnd>   ValueArena::put_member_ends(std::vector<MemberEnd> items)  { return arena_put(next_block_, member_ends_, std::move(items)); }
Values<StepFailed>  ValueArena::put_step_failed(std::vector<StepFailed> items) { return arena_put(next_block_, step_failed_, std::move(items)); }
Values<Watch>       ValueArena::put_watches(std::vector<Watch> items)          { return arena_put(next_block_, watches_, std::move(items)); }
Values<Need>        ValueArena::put_needs(std::vector<Need> items)             { return arena_put(next_block_, needs_, std::move(items)); }

Slice ValueArena::put_i32(std::vector<i32> items) {
    const u64 id = next_block_++;
    const u32 n  = static_cast<u32>(items.size());
    i32_blocks_.emplace(id, std::move(items));
    return Slice{ id, 0, n };
}

Slice ValueArena::put_slot_inits(std::vector<SlotInit> items) {
    const u64 id = next_block_++;
    const u32 n  = static_cast<u32>(items.size());
    slot_inits_.emplace(id, std::move(items));
    return Slice{ id, 0, n };
}

const std::vector<StepMember> *  ValueArena::get(Values<StepMember> ref) const  { return arena_get(members_, ref); }
const std::vector<StepRow> *     ValueArena::get(Values<StepRow> ref) const     { return arena_get(rows_, ref); }
const std::vector<RowMap> *      ValueArena::get(Values<RowMap> ref) const      { return arena_get(row_maps_, ref); }
const std::vector<SamplingJob> * ValueArena::get(Values<SamplingJob> ref) const { return arena_get(jobs_, ref); }
const std::vector<Verdict> *     ValueArena::get(Values<Verdict> ref) const     { return arena_get(verdicts_, ref); }
const std::vector<PhaseInput> *  ValueArena::get(Values<PhaseInput> ref) const  { return arena_get(phase_inputs_, ref); }
const std::vector<Frame> *       ValueArena::get(Values<Frame> ref) const       { return arena_get(frames_, ref); }
const std::vector<ApplyRow> *    ValueArena::get(Values<ApplyRow> ref) const    { return arena_get(apply_rows_, ref); }
const std::vector<MemberEnd> *   ValueArena::get(Values<MemberEnd> ref) const   { return arena_get(member_ends_, ref); }
const std::vector<StepFailed> *  ValueArena::get(Values<StepFailed> ref) const  { return arena_get(step_failed_, ref); }
const std::vector<Watch> *       ValueArena::get(Values<Watch> ref) const       { return arena_get(watches_, ref); }
const std::vector<Need> *        ValueArena::get(Values<Need> ref) const        { return arena_get(needs_, ref); }

const std::vector<i32> * ValueArena::get_i32(Slice ref) const {
    if (ref.block == 0) {
        return nullptr;
    }
    const auto it = i32_blocks_.find(ref.block);
    return it == i32_blocks_.end() ? nullptr : &it->second;
}

const std::vector<SlotInit> * ValueArena::get_slot_inits(Slice ref) const {
    if (ref.block == 0) {
        return nullptr;
    }
    const auto it = slot_inits_.find(ref.block);
    return it == slot_inits_.end() ? nullptr : &it->second;
}

void ValueArena::clear_turn_blocks() {
    members_.clear();
    rows_.clear();
    row_maps_.clear();
    jobs_.clear();
    verdicts_.clear();
    phase_inputs_.clear();
    frames_.clear();
    apply_rows_.clear();
    member_ends_.clear();
    step_failed_.clear();
    watches_.clear();
    needs_.clear();
}

void ValueArena::clear() {
    clear_turn_blocks();
    i32_blocks_.clear();
    slot_inits_.clear();
}

//
// EventMailbox
//

EventMailbox::Lane EventMailbox::classify_fact(const Fact & fact) noexcept {
    return std::visit([](const auto & v) -> Lane {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, Arrive> || std::is_same_v<T, Pump>) {
            return Lane::ingress;
        } else if constexpr (
                std::is_same_v<T, Cancel> ||
                std::is_same_v<T, Stop> ||
                std::is_same_v<T, Control> ||
                std::is_same_v<T, Shutdown>) {
            return Lane::control;
        } else {
            return Lane::completion;
        }
    }, fact);
}

u64 EventMailbox::wake_sequence() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return wake_seq_;
}

void EventMailbox::post(Fact fact) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        Event ev{ next_order_++, std::move(fact) };
        Lane lane = classify_fact(ev.fact);
        if (lane == Lane::control) {
            // Keep Cancel/Stop/Control behind an unreduced Arrive for the same request.
            u64 target_req = 0;
            if (const auto * c = std::get_if<Cancel>(&ev.fact)) {
                target_req = c->request;
            } else if (const auto * s = std::get_if<Stop>(&ev.fact)) {
                target_req = s->request;
            } else if (const auto * ctrl = std::get_if<Control>(&ev.fact)) {
                target_req = ctrl->request;
            }
            if (target_req != 0) {
                for (const auto & ing : ingress_) {
                    if (const auto * arr = std::get_if<Arrive>(&ing.fact); arr && arr->request == target_req) {
                        lane = Lane::ingress;
                        break;
                    }
                }
            }
        }
        switch (lane) {
            case Lane::completion:
                completions_.push_back(std::move(ev));
                break;
            case Lane::control:
                controls_.push_back(std::move(ev));
                break;
            case Lane::ingress:
                ingress_.push_back(std::move(ev));
                break;
        }
        wake_seq_++;
    }
    cv_.notify_one();
}

void EventMailbox::notify_wake() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        wake_seq_++;
    }
    cv_.notify_one();
}

bool EventMailbox::empty() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return completions_.empty() && controls_.empty() && ingress_.empty();
}

size_t EventMailbox::pending_completions() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return completions_.size();
}

size_t EventMailbox::pending_ingress() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return controls_.size() + ingress_.size();
}

std::vector<Event> EventMailbox::take_ready_cut(size_t max_ingress, bool & has_more) {
    std::vector<Event> cut;
    std::lock_guard<std::mutex> lock(mutex_);
    cut.reserve(completions_.size() + controls_.size() + std::min(max_ingress, ingress_.size()));

    // Always drain completions and active-request controls so arrival bursts cannot starve them.
    while (!completions_.empty()) {
        cut.push_back(std::move(completions_.front()));
        completions_.pop_front();
    }
    while (!controls_.empty()) {
        cut.push_back(std::move(controls_.front()));
        controls_.pop_front();
    }

    size_t taken = 0;
    while (!ingress_.empty() && taken < max_ingress) {
        cut.push_back(std::move(ingress_.front()));
        ingress_.pop_front();
        taken++;
    }

    // Preserve exact causal arrival order across all events taken into this cut.
    std::sort(cut.begin(), cut.end(), [](const Event & a, const Event & b) {
        return a.order < b.order;
    });

    has_more = !ingress_.empty();
    return cut;
}

bool EventMailbox::park_if_unchanged(u64 observed_stamp, std::optional<u64> timeout_ms) {
    std::unique_lock<std::mutex> lock(mutex_);
    auto predicate = [&]() {
        return wake_seq_ != observed_stamp || !completions_.empty() || !controls_.empty() || !ingress_.empty();
    };
    if (predicate()) {
        return true;
    }
    if (timeout_ms.has_value()) {
        return cv_.wait_for(lock, std::chrono::milliseconds(*timeout_ms), predicate);
    }
    cv_.wait(lock, predicate);
    return true;
}

//
// StepLoopState helpers
//

SlotRecord * StepLoopState::find_slot(const Slot & key) {
    for (auto & s : slots) {
        if (s.key == key) {
            return &s;
        }
    }
    return nullptr;
}

const SlotRecord * StepLoopState::find_slot(const Slot & key) const {
    for (const auto & s : slots) {
        if (s.key == key) {
            return &s;
        }
    }
    return nullptr;
}

SlotRecord * StepLoopState::find_slot_by_id(i32 slot_id) {
    for (auto & s : slots) {
        if (s.key.slot_id == slot_id) {
            return &s;
        }
    }
    return nullptr;
}

const SlotRecord * StepLoopState::find_slot_by_id(i32 slot_id) const {
    for (const auto & s : slots) {
        if (s.key.slot_id == slot_id) {
            return &s;
        }
    }
    return nullptr;
}

RequestRecord * StepLoopState::find_request(u64 request_id) {
    for (auto & r : requests) {
        if (r.id == request_id) {
            return &r;
        }
    }
    return nullptr;
}

const RequestRecord * StepLoopState::find_request(u64 request_id) const {
    for (const auto & r : requests) {
        if (r.id == request_id) {
            return &r;
        }
    }
    return nullptr;
}

u64 StepLoopState::signal_version(u64 domain, u64 signal) const {
    for (const auto & sig : known_signals) {
        if (sig.domain == domain && sig.signal == signal) {
            return sig.version;
        }
    }
    return 0;
}

bool StepLoopState::watches_satisfied() const {
    if (blocked_watches.empty()) {
        return true;
    }
    for (const auto & w : blocked_watches) {
        if (signal_version(w.domain, w.signal) > w.observed) {
            return true;
        }
    }
    return false;
}

bool StepLoopState::is_quiescent_for_serial_boundary() const {
    if (active_turn.active() || !active_reads.empty()) {
        return false;
    }
    for (const auto & s : slots) {
        if (s.phase == SlotPhase::in_flight_step || s.phase == SlotPhase::retiring) {
            return false;
        }
    }
    return true;
}

bool StepLoopState::is_quiescent_for_close() const {
    if (active_turn.active() || !active_reads.empty()) {
        return false;
    }
    for (const auto & s : slots) {
        if (s.phase != SlotPhase::idle) {
            return false;
        }
    }
    return true;
}

//
// StepReducer
//

void StepReducer::reduce(StepLoopState & state, ValueArena & arena, const Event & ev, std::deque<Command> & outbox) {
    state.stats.events_reduced++;
    std::visit([&](const auto & fact) {
        using T = std::decay_t<decltype(fact)>;
        if constexpr (std::is_same_v<T, Arrive>) {
            handle_arrive(state, fact);
        } else if constexpr (std::is_same_v<T, Cancel>) {
            handle_cancel_or_stop(state, fact.request, true, outbox);
        } else if constexpr (std::is_same_v<T, Stop>) {
            handle_cancel_or_stop(state, fact.request, false, outbox);
        } else if constexpr (std::is_same_v<T, Control>) {
            handle_control(state, fact);
        } else if constexpr (std::is_same_v<T, Pump>) {
            drive_cpu_ready(state, arena, fact.now, outbox);
        } else if constexpr (std::is_same_v<T, Shutdown>) {
            handle_shutdown(state, outbox);
        } else if constexpr (std::is_same_v<T, EpochReady>) {
            handle_epoch_ready(state, arena, fact);
        } else if constexpr (std::is_same_v<T, EpochLost>) {
            handle_epoch_lost(state, outbox, fact);
        } else if constexpr (std::is_same_v<T, EpochClosed>) {
            handle_epoch_closed(state, fact);
        } else if constexpr (std::is_same_v<T, Credits>) {
            handle_credits(state, fact);
        } else if constexpr (std::is_same_v<T, ResidentLost>) {
            handle_resident_lost(state, fact);
        } else if constexpr (std::is_same_v<T, SaveSnapshotPinned>) {
            handle_save_pinned(state, outbox, fact);
        } else if constexpr (std::is_same_v<T, PinDenied>) {
            handle_pin_denied(state, outbox, fact);
        } else if constexpr (std::is_same_v<T, SaveComplete>) {
            handle_save_complete(state, outbox, fact);
        } else if constexpr (std::is_same_v<T, SaveFailed>) {
            handle_save_failed(state, outbox, fact);
        } else if constexpr (std::is_same_v<T, RestoreComplete>) {
            handle_restore_complete(state, fact);
        } else if constexpr (std::is_same_v<T, RestoreFailed>) {
            handle_restore_failed(state, outbox, fact);
        } else if constexpr (std::is_same_v<T, SlotReleased>) {
            handle_slot_released(state, fact.ack, false);
        } else if constexpr (std::is_same_v<T, SlotCancelled>) {
            handle_slot_released(state, fact.ack, true);
        } else if constexpr (std::is_same_v<T, StepH2DComplete>) {
            handle_h2d_complete(state, fact);
        } else if constexpr (std::is_same_v<T, StepComputeComplete>) {
            handle_compute_complete(state, arena, outbox, fact);
        } else if constexpr (std::is_same_v<T, Changed>) {
            handle_changed(state, fact);
        } else if constexpr (std::is_same_v<T, Denied>) {
            handle_denied(state, arena, outbox, fact);
        } else if constexpr (std::is_same_v<T, Issued>) {
            handle_issued(state, fact);
        } else if constexpr (std::is_same_v<T, Products>) {
            handle_products(state, arena, outbox, fact);
        } else if constexpr (std::is_same_v<T, Judged>) {
            handle_judged(state, arena, outbox, fact);
        } else if constexpr (std::is_same_v<T, NextLeaf>) {
            handle_next_leaf(state, fact);
        } else if constexpr (std::is_same_v<T, GpuFault>) {
            handle_gpu_fault(state, fact);
        } else if constexpr (std::is_same_v<T, Retired>) {
            handle_retired(state, arena, outbox, fact);
        }
    }, ev.fact);
}

void StepReducer::release_read_once(StepLoopState & state, const Read & reader, std::deque<Command> & outbox) {
    if (!reader.valid()) {
        return;
    }
    const auto it = std::find(state.active_reads.begin(), state.active_reads.end(), reader);
    if (it == state.active_reads.end()) {
        return;
    }
    state.active_reads.erase(it);
    state.stats.reads_released++;
    outbox.push_back(Command{ ReleaseRead{ reader } });
}

void StepReducer::emit_release_slot_once(
        StepLoopState & state,
        SlotRecord & slot,
        CloseCause cause,
        KeepPolicy keep,
        std::deque<Command> & outbox) {
    slot.phase       = SlotPhase::retiring;
    slot.close_cause = cause;
    slot.close_keep  = keep;
    if (slot.release_emitted) {
        return;
    }
    slot.release_emitted = true;
    slot.active_op       = OpKey{ slot.key, state.lane.next_serial++ };
    outbox.push_back(Command{ Maintenance{
        Mode::hot,
        ReleaseSlot{ slot.active_op, cause, keep, slot.committed.rev }
    } });
}

void StepReducer::invalidate_candidate_for_slot(StepLoopState & state, i32 slot_id) {
    if (!state.candidate.has_value()) {
        return;
    }
    auto & members = state.candidate->members;
    const size_t before = members.size();
    members.erase(std::remove_if(members.begin(), members.end(), [slot_id](const CandidateMember & cm) {
        return std::visit([slot_id](const auto & m) -> bool {
            return m.slot.slot_id == slot_id;
        }, cm);
    }), members.end());
    if (members.size() < before) {
        state.stats.candidate_invalidations++;
    }
    if (members.empty()) {
        state.candidate.reset();
    }
}

void StepReducer::invalidate_candidate_for_request(StepLoopState & state, u64 request_id) {
    if (!state.candidate.has_value()) {
        return;
    }
    auto & members = state.candidate->members;
    const size_t before = members.size();
    members.erase(std::remove_if(members.begin(), members.end(), [request_id](const CandidateMember & cm) {
        return std::visit([request_id](const auto & m) -> bool {
            return m.request == request_id;
        }, cm);
    }), members.end());
    if (members.size() < before) {
        state.stats.candidate_invalidations++;
    }
    if (members.empty()) {
        state.candidate.reset();
    }
}

void StepReducer::revalidate_candidate_after_retire(StepLoopState & state) {
    if (!state.candidate.has_value()) {
        return;
    }
    std::vector<CandidateMember> kept;
    for (const auto & cm : state.candidate->members) {
        const bool valid = std::visit([&](const auto & m) -> bool {
            const SlotRecord * slot = state.find_slot(m.slot);
            if (!slot || slot->phase != SlotPhase::ready || slot->is_replay) {
                return false;
            }
            const RequestRecord * req = state.find_request(m.request);
            if (!req || req->phase != RequestPhase::bound || req->cancelled_or_stopped) {
                return false;
            }
            if (req->revision != m.request_rev) {
                return false;
            }
            using T = std::decay_t<decltype(m)>;
            if constexpr (std::is_same_v<T, ReadyMember>) {
                return slot->committed.rev == m.base_rev;
            } else {
                // AfterCommit survives only if the predecessor committed normally (rev advanced, no replay).
                return slot->committed.rev > m.base_rev;
            }
        }, cm);
        if (valid) {
            kept.push_back(cm);
            state.stats.candidate_survivals++;
        } else {
            state.stats.candidate_invalidations++;
        }
    }
    if (kept.empty()) {
        state.candidate.reset();
    } else {
        state.candidate->members = std::move(kept);
    }
}

void StepReducer::maybe_prepare_candidate(StepLoopState & state) {
    if (config_.lookahead_depth == 0) {
        return;
    }
    if (state.candidate.has_value()) {
        return;
    }
    if (state.lane.service != ServiceState::running) {
        return;
    }
    // Depth 1 prepares a CPU-only candidate only while an active turn is already issued.
    if (state.active_turn.phase != TurnPhase::issued &&
            state.active_turn.phase != TurnPhase::products_ready &&
            state.active_turn.phase != TurnPhase::judging) {
        return;
    }

    CandidateTemplate tmpl;
    tmpl.candidate_id = state.lane.next_candidate_id++;
    tmpl.epoch        = state.lane.epoch;

    for (const auto & slot : state.slots) {
        if (slot.phase == SlotPhase::ready) {
            const RequestRecord * req = state.find_request(slot.bound_request);
            if (req && req->phase == RequestPhase::bound && !req->cancelled_or_stopped) {
                tmpl.members.emplace_back(ReadyMember{
                    slot.key, req->id, req->revision, slot.committed.rev, req->spec.prompt_tokens
                });
            }
        } else if (slot.phase == SlotPhase::in_flight_step && slot.active_step == state.active_turn.turn.step) {
            const RequestRecord * req = state.find_request(slot.bound_request);
            if (req && req->phase == RequestPhase::bound && !req->cancelled_or_stopped) {
                tmpl.members.emplace_back(AfterCommit{
                    state.active_turn.turn, slot.key, slot.committed.rev, req->id, req->revision
                });
            }
        }
    }

    if (!tmpl.members.empty()) {
        state.candidate = std::move(tmpl);
        state.stats.candidate_prepares++;
    }
}

bool StepReducer::is_image_refused(const StepLoopState & state, const Slot & slot, u64 view_rev) const {
    for (const auto & r : state.refusals) {
        if (r.slot == slot && r.view_rev == view_rev && r.budget_rev == state.lane.credit_rev) {
            return true;
        }
    }
    return false;
}

bool StepReducer::is_wait_satisfied(const StepLoopState & state, const RequestRecord & req, u64 now_us) const {
    if (!req.has_wait) {
        return true;
    }
    const WaitPredicate & w = req.wait;
    if (w.preference_deadline != 0 && now_us >= w.preference_deadline) {
        return true;
    }
    if (w.wait_credit && state.lane.credit_rev > w.after_credit_rev) {
        return true;
    }
    if (w.wait_save_key) {
        const SlotRecord * pref = state.find_slot_by_id(w.save_key.slot_id);
        if (!pref || pref->phase != SlotPhase::saving || pref->active_save != w.save_key) {
            return true;
        }
    }
    if (w.preferred_slot >= 0 && !w.wait_save_key) {
        const SlotRecord * pref = state.find_slot_by_id(w.preferred_slot);
        if (!pref || pref->phase == SlotPhase::idle) {
            return true;
        }
    }
    if (w.wait_any_seat) {
        if (w.named_slot >= 0) {
            const SlotRecord * named = state.find_slot_by_id(w.named_slot);
            if (!named || named->phase != SlotPhase::idle) {
                return false;
            }
            if (w.needed_seats <= 1) {
                return true;
            }
            u32 ready_others = 0;
            for (const auto & s : state.slots) {
                if (s.key.slot_id == w.named_slot) {
                    continue;
                }
                if (slot_is_immediately_admissible(state, s, config_.preserve_idle_victims,
                        is_image_refused(state, s.key, s.committed.rev))) {
                    ready_others++;
                }
            }
            return (1u + ready_others) >= w.needed_seats;
        }
        u32 ready_count = 0;
        for (const auto & s : state.slots) {
            if (slot_is_immediately_admissible(state, s, config_.preserve_idle_victims,
                    is_image_refused(state, s.key, s.committed.rev))) {
                ready_count++;
            }
        }
        if (ready_count >= w.needed_seats) {
            return true;
        }
        if ((ready_count + state.lane.saves_in_flight) < w.needed_seats &&
                state.lane.saves_in_flight < state.lane.max_concurrent_saves) {
            for (const auto & s : state.slots) {
                if (s.phase == SlotPhase::idle && s.has_resident && !s.is_backed_up &&
                        !is_image_refused(state, s.key, s.committed.rev)) {
                    return true;
                }
            }
        }
    }
    return false;
}

void StepReducer::wake_matching_waiters(
        StepLoopState & state,
        i32 slot_id,
        const std::optional<Save> & save_key,
        bool credit_changed) {
    for (auto & req : state.requests) {
        if (req.phase != RequestPhase::queued || !req.has_wait) {
            continue;
        }
        const WaitPredicate & w = req.wait;
        bool wake = false;
        if (credit_changed && w.wait_credit) {
            wake = true;
        }
        if (save_key.has_value() && w.wait_save_key && w.save_key == *save_key) {
            wake = true;
        }
        if (slot_id >= 0) {
            if (w.named_slot == slot_id || w.preferred_slot == slot_id) {
                wake = true;
            }
            if (w.wait_any_seat && (w.named_slot < 0 || w.needed_seats > 1)) {
                wake = true;
            }
        }
        if (wake) {
            req.has_wait = false;
            req.wait     = {};
        }
    }
}

void StepReducer::handle_arrive(StepLoopState & state, const Arrive & e) {
    if (state.find_request(e.request) != nullptr) {
        return;
    }
    RequestRecord req;
    req.id          = e.request;
    req.revision    = 1;
    req.arrival_seq = e.arrival_seq;
    req.spec_id     = e.spec_id;
    req.spec        = e;
    if (state.lane.service != ServiceState::running) {
        req.phase      = RequestPhase::terminal;
        req.end_reason = RequestEnd::stopped;
    } else {
        req.phase = RequestPhase::queued;
    }
    state.requests.push_back(std::move(req));
}

void StepReducer::handle_cancel_or_stop(StepLoopState & state, u64 request_id, bool is_cancel, std::deque<Command> & outbox) {
    RequestRecord * req = state.find_request(request_id);
    if (!req || req->phase == RequestPhase::terminal) {
        return;
    }
    state.stats.cancels_processed++;
    req->cancelled_or_stopped = true;
    req->end_reason           = is_cancel ? RequestEnd::cancelled : RequestEnd::stopped;
    invalidate_candidate_for_request(state, request_id);

    if (req->phase == RequestPhase::queued) {
        // Queued cancel unlinks wait predicates only; any triggered victim save continues independently.
        req->phase    = RequestPhase::terminal;
        req->has_wait = false;
        req->wait     = {};
        return;
    }

    req->phase = RequestPhase::terminal;
    const CloseCause cause = is_cancel ? CloseCause::cancel : CloseCause::host_stop;
    const KeepPolicy keep  = is_cancel ? KeepPolicy::discard : KeepPolicy::committed;

    auto retire_slot = [&](const Slot & slot_key) {
        SlotRecord * slot = state.find_slot(slot_key);
        if (!slot) {
            return;
        }
        invalidate_candidate_for_slot(state, slot->key.slot_id);
        switch (slot->phase) {
            case SlotPhase::idle:
            case SlotPhase::pinning:
            case SlotPhase::saving:
                break;
            case SlotPhase::waiting_parent:
            case SlotPhase::restoring:
            case SlotPhase::ready:
                emit_release_slot_once(state, *slot, cause, keep, outbox);
                break;
            case SlotPhase::in_flight_step:
                // Hold release until turn resolves or is denied; suppress all future outputs now.
                slot->phase       = SlotPhase::retiring;
                slot->close_cause = cause;
                slot->close_keep  = keep;
                break;
            case SlotPhase::retiring:
                break;
        }
    };

    retire_slot(req->bound_slot);
    for (const auto & child_key : req->child_slots) {
        retire_slot(child_key);
    }
}

void StepReducer::handle_control(StepLoopState & state, const Control & e) {
    RequestRecord * req = state.find_request(e.request);
    if (!req || req->phase == RequestPhase::terminal || e.revision <= req->revision) {
        return;
    }
    req->revision              = e.revision;
    req->spec_id               = e.spec_id;
    req->spec.has_grammar      = e.has_grammar;
    req->spec.has_stop_strings = e.has_stop_strings;
    if (e.has_grammar || e.has_stop_strings) {
        req->spec.host_kind = HostKind::full_logits;
    }
    invalidate_candidate_for_request(state, req->id);
}

void StepReducer::handle_shutdown(StepLoopState & state, std::deque<Command> & outbox) {
    state.lane.shutdown_requested = true;
    if (state.lane.service == ServiceState::offline || state.lane.service == ServiceState::closing) {
        return;
    }
    state.lane.service = ServiceState::draining;
    state.candidate.reset();

    for (auto & req : state.requests) {
        if (req.phase == RequestPhase::queued) {
            req.phase                = RequestPhase::terminal;
            req.end_reason           = RequestEnd::stopped;
            req.cancelled_or_stopped = true;
            req.has_wait             = false;
        } else if (req.phase == RequestPhase::bound) {
            handle_cancel_or_stop(state, req.id, false, outbox);
        }
    }
    try_close_epoch_if_draining(state, outbox);
}

void StepReducer::handle_epoch_ready(StepLoopState & state, ValueArena & arena, const EpochReady & e) {
    if (e.epoch == 0 || e.epoch <= state.lane.epoch) {
        return;
    }
    state.lane                         = LaneState{};
    state.lane.epoch                   = e.epoch;
    state.lane.service                 = ServiceState::running;
    state.lane.step_permit             = e.credits.step_permit != 0 ? e.credits.step_permit : 1;
    state.lane.max_concurrent_saves    = e.credits.saves != 0 ? e.credits.saves : 2;
    state.lane.save_bytes_budget       = e.credits.bytes;
    state.lane.credit_rev              = e.credits.rev != 0 ? e.credits.rev : 1;
    state.slots.clear();
    state.requests.clear();
    state.catalog.clear();
    state.refusals.clear();
    state.active_turn = ActiveTurn{};
    state.active_reads.clear();
    state.known_signals.clear();
    state.blocked_watches.clear();
    state.candidate.reset();

    const auto * inits = arena.get_slot_inits(e.certified_slots);
    if (inits) {
        state.slots.reserve(inits->size());
        for (const auto & init : *inits) {
            SlotRecord rec;
            rec.key             = init.key;
            rec.committed       = init.committed;
            rec.phase           = SlotPhase::idle;
            rec.has_resident    = init.has_resident;
            rec.is_backed_up    = init.is_backed_up;
            rec.resident_tokens = init.resident_tokens;
            rec.victim_cost     = init.victim_cost;
            state.slots.push_back(rec);
        }
    }
}

void StepReducer::handle_epoch_lost(StepLoopState & state, std::deque<Command> & outbox, const EpochLost & e) {
    if (e.epoch != state.lane.epoch) {
        return;
    }
    state.lane.service = ServiceState::offline;
    state.candidate.reset();
    while (!state.active_reads.empty()) {
        const Read r = state.active_reads.front();
        release_read_once(state, r, outbox);
    }
    for (auto & req : state.requests) {
        if (req.phase != RequestPhase::terminal) {
            req.phase                = RequestPhase::terminal;
            req.end_reason           = RequestEnd::error;
            req.cancelled_or_stopped = true;
        }
    }
    state.active_turn = ActiveTurn{};
    state.slots.clear();
}

void StepReducer::handle_epoch_closed(StepLoopState & state, const EpochClosed & e) {
    if (e.epoch != state.lane.epoch) {
        return;
    }
    state.lane.service = ServiceState::offline;
    state.slots.clear();
    state.active_turn = ActiveTurn{};
    state.candidate.reset();
}

void StepReducer::handle_credits(StepLoopState & state, const Credits & e) {
    if (e.epoch != state.lane.epoch || e.rev <= state.lane.credit_rev) {
        return;
    }
    state.lane.credit_rev           = e.rev;
    state.lane.save_bytes_budget    = e.bytes;
    state.lane.max_concurrent_saves = e.saves;
    if (e.step_permit != 0 && !state.active_turn.active() && e.step_permit > state.lane.last_used_step_permit) {
        state.lane.step_permit = e.step_permit;
    }
    wake_matching_waiters(state, -1, std::nullopt, true);
}

void StepReducer::handle_resident_lost(StepLoopState & state, const ResidentLost & e) {
    SlotRecord * slot = state.find_slot(e.slot);
    if (!slot || slot->phase != SlotPhase::idle || slot->committed.rev != e.prior_rev) {
        return;
    }
    slot->committed       = e.clean;
    slot->has_resident    = false;
    slot->is_backed_up    = false;
    slot->resident_tokens = 0;
    wake_matching_waiters(state, slot->key.slot_id, std::nullopt, false);
}

void StepReducer::handle_save_pinned(StepLoopState & state, std::deque<Command> & outbox, const SaveSnapshotPinned & e) {
    SlotRecord * slot = state.find_slot(e.pin.dst);
    if (!slot || slot->phase != SlotPhase::pinning ||
            slot->active_op != e.pin || slot->committed.rev != e.view_rev ||
            !e.key.valid() || e.key.context_epoch != slot->key.context_epoch ||
            e.key.slot_id != slot->key.slot_id) {
        state.stats.protocol_faults++;
        return;
    }
    slot->phase       = SlotPhase::saving;
    slot->active_save = e.key;
    outbox.push_back(Command{ Maintenance{ Mode::hot, StartSave{ e.key } } });

    // Upgrade any waiter parked on this preferred slot to the exact canonical save key.
    for (auto & req : state.requests) {
        if (req.phase == RequestPhase::queued && req.has_wait && req.wait.preferred_slot == slot->key.slot_id) {
            req.wait.wait_save_key = true;
            req.wait.save_key      = e.key;
        }
    }
}

void StepReducer::handle_pin_denied(StepLoopState & state, std::deque<Command> & outbox, const PinDenied & e) {
    SlotRecord * slot = state.find_slot(e.pin.dst);
    if (!slot || slot->phase != SlotPhase::pinning || slot->active_op != e.pin) {
        return;
    }
    if (state.lane.saves_in_flight > 0) {
        state.lane.saves_in_flight--;
    }
    state.lane.credit_rev++;
    state.stats.saves_failed++;

    if (!e.source_valid) {
        emit_release_slot_once(state, *slot, CloseCause::error, KeepPolicy::discard, outbox);
        wake_matching_waiters(state, slot->key.slot_id, std::nullopt, true);
        return;
    }

    slot->committed = e.source_now;
    slot->phase     = SlotPhase::idle;
    slot->active_op = OpKey{};
    if (e.why != RefusalKind::busy) {
        state.refusals.push_back(RefusedImage{ slot->key, slot->committed.rev, state.lane.credit_rev, e.why });
    }
    wake_matching_waiters(state, slot->key.slot_id, std::nullopt, true);
    try_close_epoch_if_draining(state, outbox);
}

void StepReducer::handle_save_complete(StepLoopState & state, std::deque<Command> & outbox, const SaveComplete & e) {
    SlotRecord * slot = state.find_slot_by_id(e.key.slot_id);
    if (!slot || slot->phase != SlotPhase::saving || slot->active_save != e.key) {
        return;
    }
    if (state.lane.saves_in_flight > 0) {
        state.lane.saves_in_flight--;
    }
    state.lane.credit_rev++;
    state.stats.saves_completed++;

    // Publish certified image to logical catalog once.
    state.catalog.push_back(e.published);
    slot->is_backed_up = true;
    slot->active_save  = Save{};

    if (slot->save_purpose == SavePurpose::offload) {
        emit_release_slot_once(state, *slot, CloseCause::evict, KeepPolicy::discard, outbox);
    } else {
        slot->phase = SlotPhase::idle;
    }
    wake_matching_waiters(state, slot->key.slot_id, e.key, true);
    try_close_epoch_if_draining(state, outbox);
}

void StepReducer::handle_save_failed(StepLoopState & state, std::deque<Command> & outbox, const SaveFailed & e) {
    SlotRecord * slot = state.find_slot_by_id(e.key.slot_id);
    if (!slot || slot->phase != SlotPhase::saving || slot->active_save != e.key) {
        return;
    }
    if (state.lane.saves_in_flight > 0) {
        state.lane.saves_in_flight--;
    }
    state.lane.credit_rev++;
    state.stats.saves_failed++;
    slot->active_save = Save{};

    if (!e.source_valid) {
        emit_release_slot_once(state, *slot, CloseCause::error, KeepPolicy::discard, outbox);
    } else {
        slot->committed = e.source_now;
        slot->phase     = SlotPhase::idle;
        // Remember refusal so admission falls back instead of retrying the same failing save forever.
        state.refusals.push_back(RefusedImage{ slot->key, slot->committed.rev, state.lane.credit_rev, e.why });
    }
    wake_matching_waiters(state, slot->key.slot_id, e.key, true);
    try_close_epoch_if_draining(state, outbox);
}

void StepReducer::handle_restore_complete(StepLoopState & state, const RestoreComplete & e) {
    SlotRecord * slot = state.find_slot(e.load.dst);
    if (!slot) {
        return;
    }
    if (slot->phase == SlotPhase::retiring) {
        // Cancelled mid-restore: suppress hit and keep waiting for SlotCancelled.
        return;
    }
    if (slot->phase != SlotPhase::restoring || slot->active_op != e.load) {
        return;
    }
    slot->committed       = e.after;
    slot->has_resident    = (e.after.evaluated > 0);
    slot->resident_tokens = e.after.evaluated;
    slot->active_op       = OpKey{};
    if (slot->consume_on_restore && slot->restore_entry.valid()) {
        state.catalog.erase(std::remove_if(state.catalog.begin(), state.catalog.end(),
            [&](const CacheEntry & c) { return c.key == slot->restore_entry; }), state.catalog.end());
    }
    slot->restore_entry = EntryKey{};
    slot->phase         = SlotPhase::ready;
    slot->work          = WorkKind::prefill;
    slot->basis         = BasisKind::resident;
}

void StepReducer::handle_restore_failed(StepLoopState & state, std::deque<Command> & outbox, const RestoreFailed & e) {
    SlotRecord * slot = state.find_slot(e.load.dst);
    if (!slot) {
        return;
    }
    if (slot->phase == SlotPhase::retiring) {
        return;
    }
    if (slot->phase != SlotPhase::restoring || slot->active_op != e.load) {
        return;
    }
    slot->active_op = OpKey{};
    RequestRecord * req = state.find_request(slot->bound_request);

    if (!e.destination_valid) {
        if (req && req->phase != RequestPhase::terminal) {
            req->phase      = RequestPhase::terminal;
            req->end_reason = RequestEnd::error;
        }
        emit_release_slot_once(state, *slot, CloseCause::error, KeepPolicy::discard, outbox);
        return;
    }

    if ((e.why == RefusalKind::busy || e.why == RefusalKind::no_space) && e.recoverable_space && req) {
        // Requeue at original arrival age without holding destination lease.
        req->phase                     = RequestPhase::queued;
        req->bound_slot                = Slot{};
        req->has_wait                  = true;
        req->wait                      = {};
        req->wait.wait_credit          = true;
        req->wait.after_credit_rev     = state.lane.credit_rev;
        req->wait.wait_any_seat        = true;
        req->wait.needed_seats         = 1;
        emit_release_slot_once(state, *slot, CloseCause::retry, KeepPolicy::discard, outbox);
        return;
    }

    // Optional cache source failed on clean destination: fall back to cold prefill.
    slot->committed     = e.destination_now;
    slot->restore_entry = EntryKey{};
    slot->phase         = SlotPhase::ready;
    slot->work          = WorkKind::prefill;
    slot->basis         = BasisKind::cold;
}

void StepReducer::handle_slot_released(StepLoopState & state, const ReleasedAck & ack, bool was_cancel) {
    (void) was_cancel;
    SlotRecord * slot = state.find_slot(ack.closing.dst);
    if (!slot || slot->phase != SlotPhase::retiring || slot->active_op != ack.closing) {
        return;
    }
    if (!ack.fresh.valid() || ack.fresh.context_epoch != slot->key.context_epoch ||
            ack.fresh.slot_id != slot->key.slot_id || ack.fresh.lease_gen <= slot->key.lease_gen) {
        state.stats.protocol_faults++;
        return;
    }
    invalidate_candidate_for_slot(state, slot->key.slot_id);

    slot->key                = ack.fresh;
    slot->committed          = ack.actual;
    slot->phase              = SlotPhase::idle;
    slot->has_resident       = (ack.actual.evaluated > 0);
    slot->is_backed_up       = false;
    slot->resident_tokens    = ack.actual.evaluated;
    slot->bound_request      = 0;
    slot->parent_slot        = Slot{};
    slot->active_op          = OpKey{};
    slot->active_save        = Save{};
    slot->restore_entry      = EntryKey{};
    slot->active_step        = 0;
    slot->submitted_req_rev  = 0;
    slot->is_replay          = false;
    slot->replay_tokens      = {};
    slot->awaiting_mtp_flush = false;
    slot->release_emitted    = false;

    wake_matching_waiters(state, slot->key.slot_id, std::nullopt, false);
}

void StepReducer::handle_h2d_complete(StepLoopState & state, const StepH2DComplete & e) {
    if (!state.active_turn.active() || state.active_turn.current_step_id != e.step) {
        return;
    }
    // H2D completion only pays upload credit; never authorizes host reads or commits tokens.
    state.active_turn.h2d_complete = true;
}

void StepReducer::handle_compute_complete(
        StepLoopState & state,
        ValueArena & arena,
        std::deque<Command> & outbox,
        const StepComputeComplete & e) {
    if (!state.active_turn.active() || state.active_turn.current_step_id != e.step) {
        return;
    }
    state.active_turn.compute_complete = true;

    // While awaiting MTP deferred catch-up flush, only its exact StepId can release deferred Resolve.
    if (state.active_turn.awaiting_mtp_flush) {
        if (state.active_turn.mtp_flush_step_id.valid() && state.active_turn.mtp_flush_step_id == e.step) {
            state.active_turn.awaiting_mtp_flush = false;
            state.active_turn.mtp_flush_step_id  = StepId{};
            if (!state.active_turn.deferred_resolve_rows.empty() && !state.active_turn.resolve_emitted) {
                auto rows = arena.put_apply_rows(std::move(state.active_turn.deferred_resolve_rows));
                state.active_turn.deferred_resolve_rows.clear();
                state.active_turn.resolve_emitted = true;
                state.active_turn.phase           = TurnPhase::resolving;
                outbox.push_back(Command{ Resolve{ state.active_turn.turn, rows } });
            }
        }
        return;
    }

    // No-host step (e.g. prompt prefill chunk): skip Judge/ReleaseRead and proceed directly to Resolve.
    if (e.no_host && !state.active_turn.products_received && !state.active_turn.judged_received &&
            !state.active_turn.resolve_emitted) {
        state.active_turn.no_host = true;
        std::vector<ApplyRow> apply_rows;
        apply_rows.reserve(state.active_turn.members.size());
        for (const auto & m : state.active_turn.members) {
            const SlotRecord * slot   = state.find_slot(m.slot);
            const RequestRecord * req = state.find_request(m.request);
            const bool closing = !slot || slot->phase == SlotPhase::retiring || !req || req->cancelled_or_stopped;
            apply_rows.push_back(ApplyRow{
                MemberTag{ m.slot, m.request, state.active_turn.turn.step, m.view_rev, m.request_rev },
                closing ? ApplyKind::cancel_trim : ApplyKind::keep,
                0,
                0,
                {},
                false
            });
        }
        state.active_turn.resolve_emitted = true;
        state.active_turn.phase           = TurnPhase::resolving;
        outbox.push_back(Command{ Resolve{ state.active_turn.turn, arena.put_apply_rows(std::move(apply_rows)) } });
    }
}

void StepReducer::handle_changed(StepLoopState & state, const Changed & e) {
    bool found = false;
    for (auto & sig : state.known_signals) {
        if (sig.domain == e.domain && sig.signal == e.signal) {
            if (e.version > sig.version) {
                sig.version = e.version;
            }
            found = true;
            break;
        }
    }
    if (!found) {
        state.known_signals.push_back(e);
    }
    if (!state.blocked_watches.empty() && state.watches_satisfied()) {
        state.blocked_watches.clear();
    }
}

void StepReducer::handle_denied(StepLoopState & state, ValueArena & arena, std::deque<Command> & outbox, const Denied & e) {
    if (state.active_turn.phase != TurnPhase::offered || state.active_turn.turn != e.turn) {
        return;
    }

    // Return the single lane permit and unwind every claimed member with zero partial leases held.
    state.lane.step_permit = state.lane.last_used_step_permit + 1;

    const auto * failed_members = arena.get(e.members);
    for (const auto & m : state.active_turn.members) {
        SlotRecord * slot = state.find_slot(m.slot);
        if (!slot) {
            continue;
        }
        if (slot->phase == SlotPhase::retiring) {
            emit_release_slot_once(state, *slot, slot->close_cause, slot->close_keep, outbox);
            continue;
        }
        bool untrusted = false;
        if (failed_members) {
            for (const auto & fm : *failed_members) {
                if (fm.member.slot == m.slot && !fm.unchanged_certified) {
                    untrusted = true;
                    break;
                }
            }
        }
        slot->active_step = 0;
        if (untrusted) {
            RequestRecord * req = state.find_request(m.request);
            if (req && req->phase != RequestPhase::terminal) {
                req->phase      = RequestPhase::terminal;
                req->end_reason = RequestEnd::error;
            }
            emit_release_slot_once(state, *slot, CloseCause::error, KeepPolicy::discard, outbox);
        } else {
            slot->phase = SlotPhase::ready;
        }
    }

    std::visit([&](const auto & why) {
        using T = std::decay_t<decltype(why)>;
        if constexpr (std::is_same_v<T, Busy>) {
            state.stats.denials_busy++;
            state.blocked_watches.clear();
            const auto * watches = arena.get(why.any_change);
            if (watches) {
                state.blocked_watches = *watches;
            }
            if (state.watches_satisfied()) {
                state.blocked_watches.clear();
            }
        } else if constexpr (std::is_same_v<T, Cold>) {
            state.stats.denials_cold++;
            state.lane.consecutive_cold_denials++;
            state.lane.serial_boundary_requested = true;
        } else if constexpr (std::is_same_v<T, Unsupported>) {
            state.lane.serial_boundary_requested = true;
        } else if constexpr (std::is_same_v<T, Stale>) {
            state.candidate.reset();
        } else if constexpr (std::is_same_v<T, Fault>) {
            state.stats.protocol_faults++;
        }
    }, e.why);

    state.active_turn = ActiveTurn{};
    try_close_epoch_if_draining(state, outbox);
}

void StepReducer::handle_issued(StepLoopState & state, const Issued & e) {
    if (!state.active_turn.active() || state.active_turn.turn != e.turn) {
        return;
    }
    state.active_turn.current_step_id = e.step_id;
    state.active_turn.phase           = TurnPhase::issued;
    if (state.active_turn.awaiting_mtp_flush && state.active_turn.next_leaf_submitted) {
        state.active_turn.mtp_flush_step_id = e.step_id;
    }
}

void StepReducer::handle_products(StepLoopState & state, ValueArena & arena, std::deque<Command> & outbox, const Products & e) {
    std::optional<Read> reader;
    HostKind host_kind = HostKind::full_logits;
    if (const auto * hr = std::get_if<HostRows>(&e.access)) {
        reader    = hr->reader;
        host_kind = hr->kind;
        if (reader->valid()) {
            state.active_reads.push_back(*reader);
            state.stats.reads_granted++;
        }
    }

    if (!state.active_turn.active() || state.active_turn.turn != e.turn) {
        // Stale products for an old turn: discard and release the read grant immediately.
        if (reader.has_value()) {
            release_read_once(state, *reader, outbox);
        }
        return;
    }

    if (reader.has_value() && reader->valid()) {
        state.active_turn.turn_reads.push_back(*reader);
    }
    state.active_turn.products_received = true;

    if (std::holds_alternative<NoHost>(e.access)) {
        return;
    }

    // Build CPU sampling/verification jobs for every produced row map.
    std::vector<SamplingJob> jobs;
    const auto * row_maps = arena.get(e.rows);
    if (row_maps) {
        jobs.reserve(row_maps->size());
        for (const auto & rm : *row_maps) {
            const SlotRecord * slot   = state.find_slot(rm.slot);
            const RequestRecord * req = state.find_request(rm.request);
            const u64 base_rev        = slot ? slot->committed.rev : 0;
            const u64 sub_rev         = slot ? slot->submitted_req_rev : 0;
            const u64 txn_id          = req ? req->sampler_txn_id : 0;
            const u32 rem_budget      = (req && req->spec.max_predict > req->tokens_generated)
                ? (req->spec.max_predict - req->tokens_generated) : 0;
            jobs.push_back(SamplingJob{
                MemberTag{ rm.slot, rm.request, e.turn.step, base_rev, sub_rev },
                txn_id,
                rm.row_first,
                rm.row_count,
                rm.n_real_draft,
                rem_budget,
                req ? req->spec.has_grammar : false,
                req ? req->spec.has_stop_strings : false,
                true,
                host_kind == HostKind::draft_proposals
            });
        }
    }

    state.active_turn.phase = TurnPhase::judging;
    outbox.push_back(Command{ Judge{
        e.turn,
        e.from,
        e.access,
        e.rows,
        arena.put_jobs(std::move(jobs))
    } });
}

void StepReducer::handle_judged(StepLoopState & state, ValueArena & arena, std::deque<Command> & outbox, const Judged & e) {
    // Always release the host read grant once, even on fault, cancel, or stale late verdict.
    HostKind access_kind = HostKind::full_logits;
    if (const auto * hr = std::get_if<HostRows>(&e.access)) {
        access_kind = hr->kind;
        release_read_once(state, hr->reader, outbox);
    }

    if (!state.active_turn.active() || state.active_turn.turn != e.turn) {
        return;
    }
    if (state.active_turn.phase == TurnPhase::draining_fault) {
        return;
    }
    state.active_turn.judged_received = true;

    if (const auto * fault = std::get_if<Fault>(&e.result)) {
        state.active_turn.phase = TurnPhase::draining_fault;
        state.active_turn.fault = *fault;
        return;
    }

    const auto verdicts_ref = std::get<Values<Verdict>>(e.result);
    const auto * verdicts   = arena.get(verdicts_ref);
    if (!verdicts) {
        return;
    }

    // Intermediate draft proposal leaf: supply verified proposals to next leaf without emitting client frames.
    if (access_kind == HostKind::draft_proposals) {
        std::vector<PhaseInput> inputs;
        inputs.reserve(verdicts->size());
        for (const auto & v : *verdicts) {
            const SlotRecord * slot   = state.find_slot(v.member.slot);
            const RequestRecord * req = state.find_request(v.member.request);
            if (!slot || slot->phase == SlotPhase::retiring || !req || req->cancelled_or_stopped) {
                continue;
            }
            inputs.push_back(PhaseInput{
                v.member,
                v.n_accepted_total,
                v.accepted_tokens,
                {},
                false
            });
        }
        outbox.push_back(Command{ Supply{ e.turn, e.from, arena.put_phase_inputs(std::move(inputs)) } });
        return;
    }

    std::vector<ApplyRow>   apply_rows;
    std::vector<PhaseInput> mtp_flush_inputs;
    apply_rows.reserve(verdicts->size());

    for (const auto & v : *verdicts) {
        SlotRecord * slot   = state.find_slot(v.member.slot);
        RequestRecord * req = state.find_request(v.member.request);

        if (!slot || slot->phase == SlotPhase::retiring || !req || req->cancelled_or_stopped) {
            // Cancelled mid-step: suppress all client output and request cancel trim.
            apply_rows.push_back(ApplyRow{
                v.member, ApplyKind::cancel_trim, 0, 0, {}, false
            });
            continue;
        }

        if (v.requires_checkpoint_replay) {
            // Zero-output checkpoint replay: expose no provisional tokens and invalidate N+1 hole.
            slot->is_replay     = true;
            slot->replay_tokens = v.replay_tokens;
            state.stats.replays_triggered++;
            invalidate_candidate_for_slot(state, slot->key.slot_id);
            apply_rows.push_back(ApplyRow{
                v.member, ApplyKind::restore_for_replay, v.n_matched_draft, v.logical_cut, v.replay_tokens, false
            });
            continue;
        }

        // Definitive validated acceptance.
        if (v.next_sampler_txn_id != 0) {
            req->sampler_txn_id = v.next_sampler_txn_id;
        }
        req->tokens_generated += v.n_accepted_total;

        const bool is_terminal = v.hit_stop || v.hit_eog || (req->tokens_generated >= req->spec.max_predict);
        if (!v.deliverable_frames.empty()) {
            const u64 seq = req->next_stream_seq++;
            outbox.push_back(Command{ Emit{
                req->id, req->revision, seq, Values<Frame>{ v.deliverable_frames }
            } });
            state.stats.emits_sent++;
        } else if (is_terminal && !req->final_emitted) {
            std::vector<Frame> final_frame;
            final_frame.push_back(Frame{
                req->id,
                req->revision,
                req->next_stream_seq,
                v.correction_or_bonus,
                true,
                v.hit_eog ? RequestEnd::finished : RequestEnd::stopped,
                {}
            });
            const u64 seq = req->next_stream_seq++;
            outbox.push_back(Command{ Emit{
                req->id, req->revision, seq, arena.put_frames(std::move(final_frame))
            } });
            state.stats.emits_sent++;
        }

        if (is_terminal) {
            req->final_emitted = true;
            req->end_reason    = v.hit_eog ? RequestEnd::finished : RequestEnd::stopped;
            invalidate_candidate_for_slot(state, slot->key.slot_id);
        }

        if (v.requires_mtp_flush) {
            // Order MTP deferred draft flush strictly before stopped-slot trim or reuse.
            slot->awaiting_mtp_flush             = true;
            state.active_turn.awaiting_mtp_flush = true;
            mtp_flush_inputs.push_back(PhaseInput{ v.member, 0, {}, {}, true });
        }

        apply_rows.push_back(ApplyRow{
            v.member,
            is_terminal ? ApplyKind::stop_trim : ApplyKind::keep,
            v.n_matched_draft,
            v.logical_cut,
            {},
            v.requires_mtp_flush
        });
    }

    if (!mtp_flush_inputs.empty()) {
        state.active_turn.deferred_resolve_rows = std::move(apply_rows);
        outbox.push_back(Command{ Supply{ e.turn, e.from, arena.put_phase_inputs(std::move(mtp_flush_inputs)) } });
    } else {
        state.active_turn.resolve_emitted = true;
        state.active_turn.phase           = TurnPhase::resolving;
        outbox.push_back(Command{ Resolve{ e.turn, arena.put_apply_rows(std::move(apply_rows)) } });
    }
}

void StepReducer::handle_next_leaf(StepLoopState & state, const NextLeaf & e) {
    if (!state.active_turn.active() || state.active_turn.turn != e.ready.owner) {
        return;
    }
    if (state.active_turn.phase == TurnPhase::draining_fault) {
        return;
    }
    state.active_turn.has_pending_next_leaf = true;
    state.active_turn.next_leaf             = e.ready;
    state.active_turn.next_leaf_pred        = e.predecessor;
    state.active_turn.next_leaf_submitted   = false;
}

void StepReducer::handle_gpu_fault(StepLoopState & state, const GpuFault & e) {
    if (!state.active_turn.active() || state.active_turn.turn != e.turn) {
        return;
    }
    // Failure after issue drains until authoritative Retired; never treat as unchanged preflight denial.
    state.active_turn.phase                 = TurnPhase::draining_fault;
    state.active_turn.fault                 = e.fault;
    state.active_turn.has_pending_next_leaf = false;
}

void StepReducer::handle_retired(StepLoopState & state, ValueArena & arena, std::deque<Command> & outbox, const Retired & e) {
    if (!state.active_turn.active() || state.active_turn.turn != e.turn) {
        return;
    }

    // Drain any unreleased read grants owned by this turn so zero read leases ever leak.
    for (const auto & r : state.active_turn.turn_reads) {
        release_read_once(state, r, outbox);
    }

    const auto * ends = arena.get(e.members);
    if (ends) {
        for (const auto & end_var : *ends) {
            std::visit([&](const auto & rec) {
                using T = std::decay_t<decltype(rec)>;
                if constexpr (std::is_same_v<T, StepAccepted>) {
                    SlotRecord * slot   = state.find_slot(rec.member.slot);
                    RequestRecord * req = state.find_request(rec.member.request);
                    if (!slot) {
                        return;
                    }
                    slot->active_step        = 0;
                    slot->awaiting_mtp_flush = false;
                    if (slot->phase == SlotPhase::retiring) {
                        emit_release_slot_once(state, *slot, slot->close_cause, slot->close_keep, outbox);
                        return;
                    }
                    slot->committed       = rec.after;
                    slot->has_resident    = (rec.after.evaluated > 0);
                    slot->is_backed_up    = false;
                    slot->resident_tokens = rec.after.evaluated;
                    slot->is_replay       = false;
                    slot->replay_tokens   = {};

                    // Materialized parent fork wakes bound children in WaitingParent.
                    if (rec.has_fork && rec.fork.id != 0) {
                        for (auto & child : state.slots) {
                            if (child.phase == SlotPhase::waiting_parent && child.parent_slot == slot->key) {
                                child.phase     = SlotPhase::restoring;
                                child.active_op = OpKey{ child.key, state.lane.next_serial++ };
                                outbox.push_back(Command{ Maintenance{
                                    Mode::hot,
                                    StartRestoreParentFork{ child.active_op, child.committed.rev, rec.fork, rec.after.evaluated }
                                } });
                            }
                        }
                    }

                    const bool done = rec.terminal || (req && req->final_emitted);
                    if (done) {
                        if (req && req->phase != RequestPhase::terminal) {
                            req->phase      = RequestPhase::terminal;
                            req->end_reason = rec.terminal_reason;
                        }
                        invalidate_candidate_for_slot(state, slot->key.slot_id);
                        emit_release_slot_once(state, *slot, CloseCause::complete, KeepPolicy::committed, outbox);
                    } else {
                        slot->phase = SlotPhase::ready;
                        slot->work  = rec.next_work;
                    }
                } else if constexpr (std::is_same_v<T, ReplayRequired>) {
                    SlotRecord * slot = state.find_slot(rec.member.slot);
                    if (!slot) {
                        return;
                    }
                    slot->active_step        = 0;
                    slot->awaiting_mtp_flush = false;
                    if (slot->phase == SlotPhase::retiring) {
                        emit_release_slot_once(state, *slot, slot->close_cause, slot->close_keep, outbox);
                        return;
                    }
                    slot->committed     = rec.restored;
                    slot->is_replay     = true;
                    slot->replay_tokens = rec.replay;
                    slot->spec_round    = rec.spec_round;
                    slot->phase         = SlotPhase::ready;
                    invalidate_candidate_for_slot(state, slot->key.slot_id);
                } else if constexpr (std::is_same_v<T, StepFailed>) {
                    SlotRecord * slot   = state.find_slot(rec.member.slot);
                    RequestRecord * req = state.find_request(rec.member.request);
                    if (!slot) {
                        return;
                    }
                    slot->active_step        = 0;
                    slot->awaiting_mtp_flush = false;
                    if (slot->phase == SlotPhase::retiring) {
                        emit_release_slot_once(state, *slot, slot->close_cause, slot->close_keep, outbox);
                        return;
                    }
                    if (rec.unchanged_certified && rec.unchanged_rev == slot->committed.rev) {
                        slot->phase = SlotPhase::ready;
                        if (rec.why == RefusalKind::no_space || rec.why == RefusalKind::busy) {
                            state.lane.serial_boundary_requested = true;
                        }
                    } else {
                        if (req && req->phase != RequestPhase::terminal) {
                            req->phase      = RequestPhase::terminal;
                            req->end_reason = RequestEnd::error;
                        }
                        invalidate_candidate_for_slot(state, slot->key.slot_id);
                        emit_release_slot_once(state, *slot, CloseCause::error, KeepPolicy::discard, outbox);
                    }
                } else if constexpr (std::is_same_v<T, Dropped>) {
                    SlotRecord * slot = state.find_slot(rec.member.slot);
                    if (!slot) {
                        return;
                    }
                    slot->active_step        = 0;
                    slot->awaiting_mtp_flush = false;
                    invalidate_candidate_for_slot(state, slot->key.slot_id);
                    emit_release_slot_once(state, *slot,
                        slot->phase == SlotPhase::retiring ? slot->close_cause : CloseCause::cancel,
                        slot->phase == SlotPhase::retiring ? slot->close_keep : KeepPolicy::discard,
                        outbox);
                }
            }, end_var);
        }
    }

    // Defensive guard: never strand any claimed member in in_flight_step after Retired.
    for (const auto & m : state.active_turn.members) {
        SlotRecord * slot = state.find_slot(m.slot);
        if (!slot) {
            continue;
        }
        if (slot->phase == SlotPhase::in_flight_step && slot->active_step == e.turn.step) {
            slot->active_step = 0;
            RequestRecord * req = state.find_request(m.request);
            if (req && req->phase != RequestPhase::terminal) {
                req->phase      = RequestPhase::terminal;
                req->end_reason = RequestEnd::error;
            }
            emit_release_slot_once(state, *slot, CloseCause::error, KeepPolicy::discard, outbox);
        } else if (slot->phase == SlotPhase::retiring && !slot->release_emitted) {
            emit_release_slot_once(state, *slot, slot->close_cause, slot->close_keep, outbox);
        }
    }

    if (state.active_turn.mode == Mode::serial_boundary && !e.fault.has_value()) {
        state.lane.serial_boundary_requested = false;
        state.lane.consecutive_cold_denials  = 0;
    }

    // Revalidate any prepared depth-1 candidate against the committed outcomes before freeing the lane.
    revalidate_candidate_after_retire(state);

    // Return the one compute lane permit only upon physical retirement.
    state.lane.step_permit = state.lane.last_used_step_permit + 1;
    state.active_turn      = ActiveTurn{};

    try_close_epoch_if_draining(state, outbox);
}

void StepReducer::try_admit_queued(StepLoopState & state, u64 now_us, std::deque<Command> & outbox) {
    if (state.lane.service != ServiceState::running) {
        return;
    }

    for (auto & req : state.requests) {
        if (req.phase != RequestPhase::queued) {
            continue;
        }
        if (req.has_wait && !is_wait_satisfied(state, req, now_us)) {
            continue;
        }
        req.has_wait = false;
        req.wait     = {};

        const u32 needed = 1u + req.spec.n_children;

        auto bind_group = [&](SlotRecord * primary, const std::vector<SlotRecord *> & children) {
            req.phase      = RequestPhase::bound;
            req.bound_slot = primary->key;
            req.child_slots.clear();
            primary->bound_request = req.id;

            if (req.spec.has_restore_entry && req.spec.restore_entry.valid()) {
                primary->phase              = SlotPhase::restoring;
                primary->active_op          = OpKey{ primary->key, state.lane.next_serial++ };
                primary->restore_entry      = req.spec.restore_entry;
                primary->consume_on_restore = req.spec.consume_on_restore;
                outbox.push_back(Command{ Maintenance{
                    Mode::hot,
                    StartRestoreEntry{ primary->active_op, primary->committed.rev, req.spec.restore_entry, req.spec.prompt_tokens }
                } });
            } else {
                primary->phase = SlotPhase::ready;
                primary->work  = WorkKind::prefill;
                primary->basis = primary->has_resident ? BasisKind::resident : BasisKind::cold;
            }

            for (SlotRecord * child : children) {
                child->phase         = SlotPhase::waiting_parent;
                child->bound_request = req.id;
                child->parent_slot   = primary->key;
                req.child_slots.push_back(child->key);
            }
        };

        auto collect_admissible_slots = [&](i32 exclude_slot_id) -> std::vector<SlotRecord *> {
            std::vector<SlotRecord *> empty_slots;
            std::vector<SlotRecord *> reusable_slots;
            for (auto & s : state.slots) {
                if (s.key.slot_id == exclude_slot_id) {
                    continue;
                }
                const bool refused = is_image_refused(state, s.key, s.committed.rev);
                if (!slot_is_immediately_admissible(state, s, config_.preserve_idle_victims, refused)) {
                    continue;
                }
                if (!s.has_resident) {
                    empty_slots.push_back(&s);
                } else {
                    reusable_slots.push_back(&s);
                }
            }
            std::sort(reusable_slots.begin(), reusable_slots.end(), [](const SlotRecord * a, const SlotRecord * b) {
                if (a->victim_cost != b->victim_cost) {
                    return a->victim_cost < b->victim_cost;
                }
                return a->key.slot_id < b->key.slot_id;
            });
            empty_slots.insert(empty_slots.end(), reusable_slots.begin(), reusable_slots.end());
            return empty_slots;
        };

        auto try_start_victim_pin = [&](SlotRecord * victim) -> bool {
            if (!victim || victim->phase != SlotPhase::idle || !victim->has_resident || victim->is_backed_up) {
                return false;
            }
            if (is_image_refused(state, victim->key, victim->committed.rev)) {
                return false;
            }
            if (state.lane.saves_in_flight >= state.lane.max_concurrent_saves) {
                return false;
            }
            victim->phase        = SlotPhase::pinning;
            victim->active_op    = OpKey{ victim->key, state.lane.next_serial++ };
            victim->save_purpose = SavePurpose::preserve;
            state.lane.saves_in_flight++;
            state.stats.saves_pinned++;
            outbox.push_back(Command{ Maintenance{
                Mode::hot,
                PinSnapshot{
                    victim->active_op,
                    victim->committed.rev,
                    SavePurpose::preserve,
                    req.spec.has_restore_entry ? req.spec.restore_entry : EntryKey{}
                }
            } });
            return true;
        };

        // Case 1: Named slot constraint.
        if (req.spec.named_slot >= 0) {
            SlotRecord * named = state.find_slot_by_id(req.spec.named_slot);
            if (!named) {
                req.phase      = RequestPhase::terminal;
                req.end_reason = RequestEnd::error;
                continue;
            }
            const bool named_refused = is_image_refused(state, named->key, named->committed.rev);
            if (!slot_is_immediately_admissible(state, *named, config_.preserve_idle_victims, named_refused)) {
                req.has_wait          = true;
                req.wait.named_slot   = named->key.slot_id;
                req.wait.needed_seats = needed;
                if (named->phase == SlotPhase::saving) {
                    req.wait.wait_save_key = true;
                    req.wait.save_key      = named->active_save;
                } else if (named->phase == SlotPhase::idle && named->has_resident && !named->is_backed_up) {
                    if (!try_start_victim_pin(named)) {
                        req.wait.wait_credit      = true;
                        req.wait.after_credit_rev = state.lane.credit_rev;
                    }
                    req.wait.wait_any_seat = true;
                } else {
                    req.wait.wait_any_seat = true;
                }
                continue;
            }

            std::vector<SlotRecord *> children;
            if (req.spec.n_children > 0) {
                auto others = collect_admissible_slots(named->key.slot_id);
                if (others.size() < req.spec.n_children) {
                    // Never allocate partial child groups while waiting for remaining seats.
                    req.has_wait           = true;
                    req.wait.wait_any_seat = true;
                    req.wait.named_slot    = named->key.slot_id;
                    req.wait.needed_seats  = needed;
                    continue;
                }
                children.assign(others.begin(), others.begin() + req.spec.n_children);
            }
            bind_group(named, children);
            continue;
        }

        // Case 2: Victim-prefix preference (parks on preferred slot/save key without taking unrelated F).
        if (req.spec.prefer_victim_prefix && req.spec.preferred_slot >= 0 &&
                (req.spec.preference_deadline == 0 || now_us < req.spec.preference_deadline)) {
            SlotRecord * pref = state.find_slot_by_id(req.spec.preferred_slot);
            if (pref) {
                const bool pref_refused = is_image_refused(state, pref->key, pref->committed.rev);
                if (pref->phase == SlotPhase::saving) {
                    req.has_wait                 = true;
                    req.wait.wait_save_key       = true;
                    req.wait.save_key            = pref->active_save;
                    req.wait.preferred_slot      = pref->key.slot_id;
                    req.wait.preference_deadline = req.spec.preference_deadline;
                    continue;
                }
                if (pref->phase == SlotPhase::pinning) {
                    req.has_wait                 = true;
                    req.wait.preferred_slot      = pref->key.slot_id;
                    req.wait.preference_deadline = req.spec.preference_deadline;
                    continue;
                }
                if (pref->phase == SlotPhase::idle && pref->has_resident && !pref->is_backed_up &&
                        config_.preserve_idle_victims && !pref_refused) {
                    if (!try_start_victim_pin(pref)) {
                        req.has_wait                 = true;
                        req.wait.wait_credit         = true;
                        req.wait.after_credit_rev    = state.lane.credit_rev;
                        req.wait.preferred_slot      = pref->key.slot_id;
                        req.wait.preference_deadline = req.spec.preference_deadline;
                    } else {
                        req.has_wait                 = true;
                        req.wait.preferred_slot      = pref->key.slot_id;
                        req.wait.preference_deadline = req.spec.preference_deadline;
                    }
                    continue;
                }
                if (slot_is_immediately_admissible(state, *pref, config_.preserve_idle_victims, pref_refused)) {
                    std::vector<SlotRecord *> children;
                    if (req.spec.n_children > 0) {
                        auto others = collect_admissible_slots(pref->key.slot_id);
                        if (others.size() < req.spec.n_children) {
                            req.has_wait           = true;
                            req.wait.wait_any_seat = true;
                            req.wait.needed_seats  = needed;
                            continue;
                        }
                        children.assign(others.begin(), others.begin() + req.spec.n_children);
                    }
                    bind_group(pref, children);
                    continue;
                }
            }
        }

        // Case 3: Unnamed eligible request. Unrelated victim saves never block free slot F.
        auto free_slots = collect_admissible_slots(-1);
        if (free_slots.size() >= needed) {
            SlotRecord * primary = free_slots[0];
            std::vector<SlotRecord *> children(free_slots.begin() + 1, free_slots.begin() + needed);
            bind_group(primary, children);
            continue;
        }

        // Not enough free slots: optionally start pinning the cheapest unsaved idle victim if credit allows.
        SlotRecord * best_victim = nullptr;
        for (auto & s : state.slots) {
            if (s.phase != SlotPhase::idle || !s.has_resident || s.is_backed_up) {
                continue;
            }
            if (is_image_refused(state, s.key, s.committed.rev)) {
                continue;
            }
            if (!best_victim || s.victim_cost < best_victim->victim_cost ||
                    (s.victim_cost == best_victim->victim_cost && s.key.slot_id < best_victim->key.slot_id)) {
                best_victim = &s;
            }
        }

        req.has_wait           = true;
        req.wait.wait_any_seat = true;
        req.wait.needed_seats  = needed;
        if (best_victim && !try_start_victim_pin(best_victim)) {
            req.wait.wait_credit      = true;
            req.wait.after_credit_rev = state.lane.credit_rev;
        }
    }
}

void StepReducer::try_close_epoch_if_draining(StepLoopState & state, std::deque<Command> & outbox) {
    if (state.lane.service != ServiceState::draining || state.lane.close_epoch_emitted) {
        return;
    }
    if (!state.is_quiescent_for_close()) {
        return;
    }
    state.lane.service             = ServiceState::closing;
    state.lane.close_epoch_emitted = true;
    outbox.push_back(Command{ Maintenance{ Mode::serial_boundary, CloseEpoch{ state.lane.epoch } } });
}

void StepReducer::drive_cpu_ready(StepLoopState & state, ValueArena & arena, u64 now_us, std::deque<Command> & outbox) {
    (void) arena;
    if (state.lane.service == ServiceState::running) {
        try_admit_queued(state, now_us, outbox);
        maybe_prepare_candidate(state);
    } else if (state.lane.service == ServiceState::draining) {
        try_close_epoch_if_draining(state, outbox);
    }
}

std::optional<TrySubmit> StepReducer::bind_next_submit(StepLoopState & state, ValueArena & arena) {
    if (state.lane.service != ServiceState::running && state.lane.service != ServiceState::draining) {
        return std::nullopt;
    }

    // Mandatory intra-turn continuation runs on the active turn's existing credit.
    if (state.active_turn.active()) {
        if (state.active_turn.has_pending_next_leaf && !state.active_turn.next_leaf_submitted &&
                state.active_turn.phase != TurnPhase::draining_fault) {
            state.active_turn.next_leaf_submitted   = true;
            state.active_turn.has_pending_next_leaf = false;
            state.stats.submits_next++;
            return TrySubmit{ Next{ state.active_turn.next_leaf, state.active_turn.mode } };
        }
        return std::nullopt;
    }

    if (state.lane.service != ServiceState::running || state.lane.step_permit == 0) {
        return std::nullopt;
    }

    if (state.lane.serial_boundary_requested) {
        if (!state.is_quiescent_for_serial_boundary()) {
            return std::nullopt;
        }
    } else if (!state.blocked_watches.empty()) {
        if (!state.watches_satisfied()) {
            return std::nullopt;
        }
        state.blocked_watches.clear();
    }

    // Gather compatible ready slots in deterministic request arrival order.
    std::vector<SlotRecord *> selected;
    for (const auto & req : state.requests) {
        if (req.phase != RequestPhase::bound || req.cancelled_or_stopped) {
            continue;
        }
        SlotRecord * slot = state.find_slot(req.bound_slot);
        if (slot && slot->phase == SlotPhase::ready) {
            selected.push_back(slot);
        }
        for (const auto & child_key : req.child_slots) {
            SlotRecord * child = state.find_slot(child_key);
            if (child && child->phase == SlotPhase::ready) {
                selected.push_back(child);
            }
        }
        if (selected.size() >= config_.max_batch_members) {
            break;
        }
    }

    if (selected.empty()) {
        return std::nullopt;
    }

    Mode mode = state.lane.serial_boundary_requested ? Mode::serial_boundary : Mode::hot;
    const RequestRecord * lead_req = state.find_request(selected[0]->bound_request);
    if (lead_req && lead_req->spec.capability == CapabilityKind::serial_only) {
        mode = Mode::serial_boundary;
    }

    if (mode == Mode::serial_boundary && !state.is_quiescent_for_serial_boundary()) {
        state.lane.serial_boundary_requested = true;
        return std::nullopt;
    }

    // Filter out incompatible serial_only members from a hot batch.
    if (mode == Mode::hot) {
        selected.erase(std::remove_if(selected.begin(), selected.end(), [&](const SlotRecord * s) {
            const RequestRecord * r = state.find_request(s->bound_request);
            return !r || r->spec.capability == CapabilityKind::serial_only;
        }), selected.end());
        if (selected.empty()) {
            return std::nullopt;
        }
    }

    const Turn turn{ state.lane.epoch, state.lane.next_turn_step++ };
    const u64  permit                 = state.lane.step_permit;
    state.lane.last_used_step_permit  = permit;
    state.lane.step_permit            = 0;

    std::vector<StepMember> members;
    std::vector<StepRow>    rows;
    members.reserve(selected.size());
    rows.reserve(selected.size());

    for (u32 idx = 0; idx < static_cast<u32>(selected.size()); ++idx) {
        SlotRecord * slot   = selected[idx];
        RequestRecord * req = state.find_request(slot->bound_request);
        if (!req) {
            continue;
        }
        slot->phase             = SlotPhase::in_flight_step;
        slot->active_step       = turn.step;
        slot->submitted_req_rev = req->revision;

        const HostKind hk = (req->spec.has_grammar || req->spec.has_stop_strings)
            ? HostKind::full_logits
            : req->spec.host_kind;

        members.push_back(StepMember{
            slot->key,
            req->id,
            req->revision,
            slot->committed.rev,
            req->spec_id,
            slot->committed.evaluated,
            slot->basis,
            hk,
            req->spec.capability,
            req->spec.needs_host,
            slot->is_replay,
            req->spec.needs_mtp_flush
        });
        rows.push_back(StepRow{
            idx,
            slot->committed.has_next_sample ? slot->committed.next_sample : 0,
            { slot->committed.next_pos, 0, 0, 0 },
            req->spec.needs_host ? 1u : 0u
        });
    }

    state.candidate.reset();

    state.active_turn         = ActiveTurn{};
    state.active_turn.turn    = turn;
    state.active_turn.phase   = TurnPhase::offered;
    state.active_turn.mode    = mode;
    state.active_turn.members = members;

    StepIntent intent;
    intent.turn    = turn;
    intent.permit  = permit;
    intent.members = arena.put_members(std::move(members));
    intent.rows    = arena.put_rows(std::move(rows));

    state.stats.submits_first++;
    if (mode == Mode::serial_boundary) {
        state.stats.serial_boundary_submits++;
    }
    return TrySubmit{ First{ intent, mode } };
}

bool StepReducer::has_actionable_cpu_work(const StepLoopState & state, u64 now_us) const {
    if (state.lane.service == ServiceState::draining) {
        return !state.lane.close_epoch_emitted && state.is_quiescent_for_close();
    }
    if (state.lane.service != ServiceState::running) {
        return false;
    }
    for (const auto & req : state.requests) {
        if (req.phase != RequestPhase::queued) {
            continue;
        }
        if (!req.has_wait || is_wait_satisfied(state, req, now_us)) {
            return true;
        }
    }
    if (config_.lookahead_depth > 0 && !state.candidate.has_value() &&
            (state.active_turn.phase == TurnPhase::issued ||
             state.active_turn.phase == TurnPhase::products_ready ||
             state.active_turn.phase == TurnPhase::judging)) {
        for (const auto & s : state.slots) {
            if (s.phase == SlotPhase::ready || s.phase == SlotPhase::in_flight_step) {
                return true;
            }
        }
    }
    return false;
}

bool StepReducer::has_ready_submit(const StepLoopState & state) const {
    if (state.active_turn.active()) {
        return state.active_turn.has_pending_next_leaf &&
               !state.active_turn.next_leaf_submitted &&
               state.active_turn.phase != TurnPhase::draining_fault;
    }
    if (state.lane.service != ServiceState::running || state.lane.step_permit == 0) {
        return false;
    }
    if (state.lane.serial_boundary_requested && !state.is_quiescent_for_serial_boundary()) {
        return false;
    }
    if (!state.lane.serial_boundary_requested && !state.blocked_watches.empty() && !state.watches_satisfied()) {
        return false;
    }
    for (const auto & s : state.slots) {
        if (s.phase == SlotPhase::ready) {
            const RequestRecord * req = state.find_request(s.bound_request);
            if (req && req->phase == RequestPhase::bound && !req->cancelled_or_stopped) {
                return true;
            }
        }
    }
    return false;
}

//
// ReactiveStepLoop
//

ReactiveStepLoop::ReactiveStepLoop(StepLoopConfig config)
    : config_(config), reducer_(config) {}

void ReactiveStepLoop::post(Fact fact) {
    mailbox_.post(std::move(fact));
}

void ReactiveStepLoop::init_epoch(u64 epoch, u32 n_slots, u32 max_saves, u64 save_bytes_budget) {
    std::vector<SlotInit> inits;
    inits.reserve(n_slots);
    for (u32 i = 0; i < n_slots; ++i) {
        SlotInit init;
        init.key = Slot{ epoch, static_cast<i32>(i), 1 };
        inits.push_back(init);
    }
    init_epoch_with_slots(epoch, std::move(inits), max_saves, save_bytes_budget);
}

void ReactiveStepLoop::init_epoch_with_slots(
        u64 epoch,
        std::vector<SlotInit> slot_inits,
        u32 max_saves,
        u64 save_bytes_budget) {
    const Slice ref = arena_.put_slot_inits(std::move(slot_inits));
    Credits credits;
    credits.epoch       = epoch;
    credits.rev         = 1;
    credits.bytes       = save_bytes_budget;
    credits.step_permit = 1;
    credits.saves       = max_saves;
    mailbox_.post(EpochReady{ epoch, ref, credits });
}

TickOutcome ReactiveStepLoop::tick(StepPort & port, u64 now_us) {
    // 1. Stamp wake sequence before polling so completions racing with park cannot be lost.
    last_stamp_ = mailbox_.wake_sequence();
    port.poll_ready_now(mailbox_);

    // 2. Reduce ordered completion-first cut and run bounded CPU readiness work.
    bool has_more_ingress = false;
    const std::vector<Event> cut = mailbox_.take_ready_cut(config_.max_events_per_tick, has_more_ingress);
    for (const Event & ev : cut) {
        reducer_.reduce(state_, arena_, ev, outbox_);
    }
    reducer_.drive_cpu_ready(state_, arena_, now_us, outbox_);

    // 3a. Dispatch non-blocking CPU/async/release/emit commands without waiting.
    bool dispatch_backpressured = false;
    while (!outbox_.empty()) {
        if (!port.dispatch_non_submit(outbox_.front(), arena_, mailbox_)) {
            dispatch_backpressured = true;
            break;
        }
        outbox_.pop_front();
    }

    // 3b. Submit at most ONE ready GPU step (intra-turn Next or new First) per tick.
    if (port.submit_port_writable()) {
        if (auto submit = reducer_.bind_next_submit(state_, arena_)) {
            port.try_submit(*submit, arena_, mailbox_);
        }
    }

    state_.stats.ticks_total++;

    if (state_.lane.service == ServiceState::offline && state_.lane.shutdown_requested &&
            mailbox_.empty() && outbox_.empty()) {
        return TickOutcome::shutdown_done;
    }

    const bool can_dispatch_outbox = !outbox_.empty() && !dispatch_backpressured;
    const bool can_submit_step     = port.submit_port_writable() && reducer_.has_ready_submit(state_);
    if (!mailbox_.empty() || has_more_ingress || can_dispatch_outbox ||
            reducer_.has_actionable_cpu_work(state_, now_us) || can_submit_step) {
        return TickOutcome::again;
    }

    return TickOutcome::parked_idle;
}

bool ReactiveStepLoop::park_if_unchanged(std::optional<u64> timeout_ms) {
    return mailbox_.park_if_unchanged(last_stamp_, timeout_ms);
}

void ReactiveStepLoop::gc_quiescent() {
    if (state_.active_turn.active() || !state_.active_reads.empty() || !outbox_.empty()) {
        return;
    }
    state_.requests.erase(
        std::remove_if(state_.requests.begin(), state_.requests.end(), [](const RequestRecord & r) {
            return r.phase == RequestPhase::terminal;
        }),
        state_.requests.end());
    arena_.clear_turn_blocks();
}

} // namespace server_fsm
