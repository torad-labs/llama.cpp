#include "server-orchestration-fsm.h"

#include <algorithm>
#include <cassert>
#include <limits>

namespace orch {

namespace {

constexpr u32 k_min_prefix_copy_default = 256;

bool is_permanent_refusal(refusal r) noexcept {
    switch (r) {
        case refusal::too_large:
        case refusal::no_space:
        case refusal::invalid:
        case refusal::io_error:
            return true;
        case refusal::busy:
        case refusal::stale:
            return false;
    }
    return false;
}

bool is_cancel_close_cause(close_cause c) noexcept {
    switch (c) {
        case close_cause::cancel:
        case close_cause::host_stop:
            return true;
        case close_cause::complete:
        case close_cause::error:
        case close_cause::evict:
        case close_cause::retry:
            return false;
    }
    return false;
}

u64 bound_request_of(const Phase & p) noexcept {
    return std::visit([](const auto & alt) -> u64 {
        using T = std::decay_t<decltype(alt)>;
        if constexpr (std::is_same_v<T, WaitingParent> ||
                      std::is_same_v<T, Restoring> ||
                      std::is_same_v<T, Ready> ||
                      std::is_same_v<T, InFlightStep>) {
            return alt.request;
        } else if constexpr (std::is_same_v<T, Retiring>) {
            return alt.bound_request;
        } else {
            return 0;
        }
    }, p);
}

bool has_resident_tokens(const view & v) noexcept {
    return v.evaluated > 0 || v.history.count > 0;
}

const std::vector<i32> * lookup_token_block(const input_facts & inputs, u64 block) noexcept {
    if (block == 0 || block > inputs.blocks.size()) {
        return nullptr;
    }
    return &inputs.blocks[block - 1];
}

u32 common_prefix_len(const input_facts & inputs, slice a, slice b) noexcept {
    if (a.count == 0 || b.count == 0) {
        return 0;
    }
    const auto * ba = lookup_token_block(inputs, a.block);
    const auto * bb = lookup_token_block(inputs, b.block);
    if (!ba || !bb) {
        return 0;
    }
    if (a.first > ba->size() || b.first > bb->size()) {
        return 0;
    }
    const u32 avail_a = static_cast<u32>(std::min<std::size_t>(a.count, ba->size() - a.first));
    const u32 avail_b = static_cast<u32>(std::min<std::size_t>(b.count, bb->size() - b.first));
    const u32 limit = std::min(avail_a, avail_b);
    u32 n = 0;
    while (n < limit && (*ba)[a.first + n] == (*bb)[b.first + n]) {
        ++n;
    }
    return n;
}

// Compute recoverable prefix against SWA window and recorded checkpoints.
// Never exceeds evaluated KV rows; reserves the final token for logits when full prompt matches.
u32 recoverable_prefix(const input_facts & inputs, const view & v, const request_spec & spec) noexcept {
    if (v.compatibility != spec.compatibility) {
        return 0;
    }
    if (v.evaluated <= 0 || spec.prompt.count == 0) {
        return 0;
    }
    const u32 raw_lcp = common_prefix_len(inputs, v.history, spec.prompt);
    const u32 lcp = std::min<u32>(raw_lcp, static_cast<u32>(v.evaluated));
    if (lcp == 0) {
        return 0;
    }

    const i32 pos_eval = static_cast<i32>(lcp) - (lcp == spec.prompt.count ? 1 : 0);
    const i32 min_thold = spec.n_swa_reuse > 0
        ? std::max<i32>(0, pos_eval - spec.n_swa_reuse + 2)
        : pos_eval;

    // Full resident coverage when target_min covers the required frontier or exact append holds.
    if (v.target_min <= 0 || v.target_min <= min_thold ||
            (static_cast<u32>(v.evaluated) == lcp && lcp < spec.prompt.count)) {
        return lcp;
    }

    // Otherwise fall back to the deepest checkpoint at or before lcp.
    if (v.checkpoints.block == 0 || v.checkpoints.block > inputs.checkpoint_blocks.size()) {
        return 0;
    }
    const auto & ckpts = inputs.checkpoint_blocks[v.checkpoints.block - 1];
    if (v.checkpoints.first > ckpts.size()) {
        return 0;
    }
    const std::size_t end_idx = std::min<std::size_t>(ckpts.size(), v.checkpoints.first + v.checkpoints.count);
    u32 best = 0;
    for (std::size_t i = v.checkpoints.first; i < end_idx; ++i) {
        const auto & c = ckpts[i];
        if (c.n_tokens > 0 && static_cast<u32>(c.n_tokens) <= lcp && c.pos_min <= min_thold) {
            best = std::max<u32>(best, static_cast<u32>(c.n_tokens));
        }
    }
    return best;
}

double victim_eviction_cost(const Slot & slot, u64 now_us, u32 return_s) noexcept {
    const double idle_s = now_us >= slot.last_used_us
        ? static_cast<double>(now_us - slot.last_used_us) / 1e6
        : 0.0;
    const double denom = 1.0 + idle_s / static_cast<double>(std::max<u32>(1, return_s));
    return static_cast<double>(std::max<i32>(0, slot.committed.evaluated)) * (0.17 + 0.83 / denom);
}

bool victim_is_cheaper(const Slot & a, const Slot & b, u64 now_us, u32 return_s) noexcept {
    const double ca = victim_eviction_cost(a, now_us, return_s);
    const double cb = victim_eviction_cost(b, now_us, return_s);
    if (ca != cb) {
        return ca < cb;
    }
    if (a.last_used_us != b.last_used_us) {
        return a.last_used_us < b.last_used_us;
    }
    return a.key.slot_id < b.key.slot_id;
}

bool meets_similarity(u32 reusable, u32 prompt_len, u32 threshold_permille) noexcept {
    if (threshold_permille == 0) {
        return false;
    }
    if (prompt_len == 0) {
        return false;
    }
    return static_cast<u64>(reusable) * 1000ull > static_cast<u64>(prompt_len) * static_cast<u64>(threshold_permille);
}

bool is_continuation_of(const view & v, u32 lcp) noexcept {
    if (v.input_boundary < 0) {
        return false;
    }
    return lcp >= static_cast<u32>(v.input_boundary);
}

Slot * find_slot_mut(std::vector<Slot> & slots, i32 slot_id) noexcept {
    for (auto & s : slots) {
        if (s.key.slot_id == slot_id) {
            return &s;
        }
    }
    return nullptr;
}

Request * find_request_mut(std::vector<Request> & reqs, u64 id) noexcept {
    for (auto & r : reqs) {
        if (r.id == id) {
            return &r;
        }
    }
    return nullptr;
}

// Allocate the next lane operation serial inside Delta.
op alloc_op(Lane & lane, lease dst) noexcept {
    const u64 serial = lane.next_serial++;
    return op{ dst, serial };
}

// Emit protocol fault, fail any bound request once, and move non-Retiring slot to Retiring(discard).
Delta protocol_fault(
        const State & before,
        const Slot * slot,
        fault_code code,
        event_kind ev) {
    Delta d;
    if (!slot) {
        d.faults.push_back({ code, slot_state::idle, ev, -1, 0 });
        return d;
    }

    const slot_state cur = phase_state(slot->phase);
    const u64 req_id = bound_request_of(slot->phase);
    d.faults.push_back({ code, cur, ev, slot->key.slot_id, req_id });

    // Already retiring: record fault but never emit a second ReleaseSlot.
    if (cur == slot_state::retiring) {
        return d;
    }

    Lane lane = before.lane;
    const op rel_op = alloc_op(lane, slot->key);
    d.lane = lane;

    if (req_id != 0) {
        if (const Request * req = lookup_request(before, req_id)) {
            if (request_phase_state(req->phase) != request_state::terminal) {
                Request next_req = *req;
                next_req.provisional_tokens = 0;
                next_req.phase = Terminal{ end::error };
                d.requests.push_back(next_req);
                d.notices.push_back({ next_req.id, Terminal{ end::error } });
            }
        }
    }

    Slot next_slot = *slot;
    next_slot.phase = Retiring{ rel_op, close_cause::error, req_id };
    d.slots.push_back(next_slot);
    d.commands.emplace_back(ReleaseSlot{ rel_op, close_cause::error, keep::discard, slot->committed.rev });
    return d;
}

// Retire any WaitingParent children bound to a closing parent lease.
void retire_dependent_children(
        const State & before,
        lease parent_lease,
        end child_end,
        close_cause cause,
        Lane & lane,
        Delta & d) {
    for (const auto & child_slot : before.slots) {
        const auto * wp = std::get_if<WaitingParent>(&child_slot.phase);
        if (!wp || wp->parent != parent_lease) {
            continue;
        }
        const op rel_op = alloc_op(lane, child_slot.key);
        Slot next_child = child_slot;
        next_child.phase = Retiring{ rel_op, cause, wp->request };
        d.slots.push_back(next_child);
        d.commands.emplace_back(ReleaseSlot{ rel_op, cause, keep::discard, child_slot.committed.rev });

        if (const Request * child_req = lookup_request(before, wp->request)) {
            if (request_phase_state(child_req->phase) != request_state::terminal) {
                Request next_req = *child_req;
                next_req.provisional_tokens = 0;
                next_req.phase = Terminal{ child_end };
                d.requests.push_back(next_req);
                d.notices.push_back({ next_req.id, Terminal{ child_end } });
            }
        }
    }
}

// Wake queued requests whose level predicate is satisfied by a matching slot, save key, or credit revision.
void wake_matching_waiters(
        const State & before,
        Delta & d,
        i32 slot_id,
        const std::optional<server_save_key> & save_key,
        bool credit_changed,
        const std::optional<lease> & donor_changed,
        i32 donor_evaluated) {
    for (const auto & req : before.requests) {
        const auto * q = std::get_if<Queued>(&req.phase);
        if (!q || q->wake_on_any.empty()) {
            continue;
        }
        bool wake = false;
        for (const auto & intr : q->wake_on_any) {
            std::visit([&](const auto & w) {
                using T = std::decay_t<decltype(w)>;
                if constexpr (std::is_same_v<T, SeatSet>) {
                    if (slot_id >= 0 && (w.named_slot < 0 || w.named_slot == slot_id || w.count > 1)) {
                        wake = true;
                    }
                } else if constexpr (std::is_same_v<T, server_save_key>) {
                    if (save_key.has_value() && *save_key == w) {
                        wake = true;
                    }
                } else if constexpr (std::is_same_v<T, CreditAfter>) {
                    if (credit_changed && before.lane.credits.rev >= w.rev) {
                        wake = true;
                    }
                } else if constexpr (std::is_same_v<T, DonorUntil>) {
                    if (donor_changed.has_value() && *donor_changed == w.donor &&
                            (donor_evaluated < 0 || donor_evaluated >= w.fork_pos)) {
                        wake = true;
                    }
                }
            }, intr);
            if (wake) {
                break;
            }
        }
        if (wake) {
            Request woke = req;
            woke.phase = Queued{};
            d.requests.push_back(woke);
        }
    }
}

// Evaluate level predicates on working vectors during Pump.
bool predicate_satisfied(
        const std::vector<interest> & wake_on_any,
        const Lane & lane,
        const std::vector<Slot> & slots,
        u64 now_us) noexcept {
    if (wake_on_any.empty()) {
        return true;
    }
    u32 idle_count = 0;
    for (const auto & s : slots) {
        if (is_slot_admissible(s)) {
            ++idle_count;
        }
    }
    for (const auto & intr : wake_on_any) {
        const bool sat = std::visit([&](const auto & w) -> bool {
            using T = std::decay_t<decltype(w)>;
            if constexpr (std::is_same_v<T, SeatSet>) {
                if (idle_count < std::max<u32>(1, w.count)) {
                    return false;
                }
                if (w.named_slot >= 0) {
                    for (const auto & s : slots) {
                        if (s.key.slot_id == w.named_slot) {
                            return is_slot_admissible(s);
                        }
                    }
                    return false;
                }
                return true;
            } else if constexpr (std::is_same_v<T, server_save_key>) {
                // Satisfied once no slot is still saving that exact key.
                for (const auto & s : slots) {
                    if (const auto * sv = std::get_if<Saving>(&s.phase)) {
                        if (sv->key == w) {
                            return false;
                        }
                    }
                }
                return true;
            } else if constexpr (std::is_same_v<T, CreditAfter>) {
                return lane.credits.rev > w.rev;
            } else if constexpr (std::is_same_v<T, DonorUntil>) {
                if (now_us >= w.deadline) {
                    return true;
                }
                for (const auto & s : slots) {
                    if (s.key != w.donor) {
                        continue;
                    }
                    const slot_state st = phase_state(s.phase);
                    if (st != slot_state::ready && st != slot_state::in_flight_step) {
                        return true;
                    }
                    return s.committed.evaluated >= w.fork_pos;
                }
                return true;
            }
        }, intr);
        if (sat) {
            return true;
        }
    }
    return false;
}

bool is_backed_up_in(const std::vector<entry> & catalog, const Slot & slot) noexcept {
    if (!has_resident_tokens(slot.committed)) {
        return true;
    }
    if (slot.backed_up_rev != 0 && slot.backed_up_rev == slot.committed.rev) {
        return true;
    }
    for (const auto & e : catalog) {
        if (e.image.rev == slot.committed.rev &&
                e.image.compatibility == slot.committed.compatibility &&
                e.image.evaluated == slot.committed.evaluated &&
                e.image.history == slot.committed.history) {
            return true;
        }
    }
    return false;
}

bool has_refusal_in(const std::vector<refused_image> & refusals, const Lane & lane, const Slot & slot) noexcept {
    for (const auto & r : refusals) {
        if (r.slot == slot.key && r.view_rev == slot.committed.rev && r.budget_rev == lane.credits.rev) {
            return true;
        }
    }
    return false;
}

u32 active_saves_in(const std::vector<Slot> & slots) noexcept {
    u32 n = 0;
    for (const auto & s : slots) {
        if (is_slot_saving_phase(phase_state(s.phase))) {
            ++n;
        }
    }
    return n;
}

// Verify current-lease event against slot state table.
// Returns true if caller should proceed to handle apply edge; false if ignored or faulted.
bool validate_slot_lease_event(
        const State & before,
        lease event_lease,
        event_kind kind,
        const Slot *& out_slot,
        Delta & out_delta) {
    out_slot = nullptr;
    if (event_lease.epoch != before.lane.epoch) {
        return false;
    }
    const Slot * slot = lookup_slot_id(before, event_lease.slot_id);
    if (!slot) {
        return false;
    }
    if (event_lease.gen < slot->key.gen) {
        return false;
    }
    if (event_lease.gen > slot->key.gen) {
        out_delta = protocol_fault(before, slot, fault_code::forbidden_slot_event, kind);
        return false;
    }
    const edge_disposition disp = lookup_slot_edge(phase_state(slot->phase), kind);
    switch (disp) {
        case edge_disposition::apply:
            out_slot = slot;
            return true;
        case edge_disposition::ignore_stale:
        case edge_disposition::defer:
            return false;
        case edge_disposition::forbidden:
            out_delta = protocol_fault(before, slot, fault_code::forbidden_slot_event, kind);
            return false;
    }
    return false;
}

struct rules {
    const State & s;

    Delta operator()(const EpochReady & e) const {
        Delta d;
        if (s.lane.state != service::offline || e.epoch == 0 || e.epoch <= s.lane.epoch) {
            return d;
        }
        if (e.credits.epoch != e.epoch) {
            return d;
        }

        Lane lane = s.lane;
        lane.epoch = e.epoch;
        lane.next_serial = 1;
        lane.next_step = 1;
        lane.next_plan_block = 1;
        lane.last_used_step_permit = 0;
        lane.state = service::running;
        lane.credits = e.credits;
        d.lane = lane;

        if (e.certified_slots.block > 0 && e.certified_slots.block <= s.inputs.certified_slot_blocks.size()) {
            const auto & block = s.inputs.certified_slot_blocks[e.certified_slots.block - 1];
            const std::size_t first = std::min<std::size_t>(e.certified_slots.first, block.size());
            const std::size_t end_idx = std::min<std::size_t>(block.size(), first + e.certified_slots.count);
            for (std::size_t i = first; i < end_idx; ++i) {
                const auto & cf = block[i];
                Slot slot;
                slot.key = lease{ e.epoch, cf.slot_id, 1 };
                slot.committed = cf.committed;
                slot.phase = Idle{};
                slot.last_used_us = cf.last_used_us;
                slot.backed_up_rev = cf.backed_up_rev;
                slot.last_save_gen = 0;
                d.slots.push_back(slot);
            }
        }
        return d;
    }

    Delta operator()(const EpochLost & e) const {
        Delta d;
        if (s.lane.state == service::offline || e.epoch != s.lane.epoch) {
            return d;
        }
        Lane lane = s.lane;
        lane.state = service::offline;
        lane.credits = { 0, 0, 0, 0, 0 };
        d.lane = lane;

        for (const auto & req : s.requests) {
            if (request_phase_state(req.phase) != request_state::terminal) {
                Request failed = req;
                failed.provisional_tokens = 0;
                failed.phase = Terminal{ end::error };
                d.requests.push_back(failed);
                d.notices.push_back({ failed.id, Terminal{ end::error } });
            }
        }
        return d;
    }

    Delta operator()(const EpochClosed & e) const {
        Delta d;
        if (s.lane.state != service::closing || e.epoch != s.lane.epoch) {
            return d;
        }
        Lane lane = s.lane;
        lane.state = service::offline;
        lane.credits = { 0, 0, 0, 0, 0 };
        d.lane = lane;
        return d;
    }

    Delta operator()(const Shutdown &) const {
        Delta d;
        if (s.lane.state != service::running) {
            return d;
        }
        Lane lane = s.lane;
        lane.state = service::draining;

        for (const auto & req : s.requests) {
            const auto st = request_phase_state(req.phase);
            if (st == request_state::queued) {
                Request stopped = req;
                stopped.provisional_tokens = 0;
                stopped.phase = Terminal{ end::stopped };
                d.requests.push_back(stopped);
                d.notices.push_back({ stopped.id, Terminal{ end::stopped } });
            }
        }

        bool any_live = false;
        for (const auto & slot : s.slots) {
            const slot_state st = phase_state(slot.phase);
            if (st == slot_state::idle) {
                continue;
            }
            any_live = true;
            if (!is_slot_bound_phase(st)) {
                continue;
            }
            const u64 req_id = bound_request_of(slot.phase);
            const op rel_op = alloc_op(lane, slot.key);
            keep keep_policy = keep::discard;
            if (const Request * req = lookup_request(s, req_id)) {
                const request_spec * spec = s.inputs.find_spec(req->spec_id);
                if (spec && spec->keep_on_stop &&
                        (st == slot_state::ready || st == slot_state::in_flight_step) &&
                        slot.committed.evaluated > 0) {
                    keep_policy = keep::committed;
                }
                if (request_phase_state(req->phase) != request_state::terminal) {
                    Request stopped = *req;
                    stopped.provisional_tokens = 0;
                    stopped.phase = Terminal{ end::stopped };
                    d.requests.push_back(stopped);
                    d.notices.push_back({ stopped.id, Terminal{ end::stopped } });
                }
            }
            Slot retiring = slot;
            retiring.phase = Retiring{ rel_op, close_cause::host_stop, req_id };
            d.slots.push_back(retiring);
            d.commands.emplace_back(ReleaseSlot{ rel_op, close_cause::host_stop, keep_policy, slot.committed.rev });
        }

        if (!any_live) {
            lane.state = service::closing;
            d.commands.emplace_back(CloseEpoch{ lane.epoch });
        }
        d.lane = lane;
        return d;
    }

    Delta operator()(const Credits & e) const {
        Delta d;
        if ((s.lane.state != service::running && s.lane.state != service::draining) ||
                e.epoch != s.lane.epoch || e.rev <= s.lane.credits.rev) {
            return d;
        }
        Lane lane = s.lane;
        lane.credits = e;
        d.lane = lane;

        // Wake CreditAfter waiters and slots parked on after_credit_rev.
        for (const auto & req : s.requests) {
            const auto * q = std::get_if<Queued>(&req.phase);
            if (!q || q->wake_on_any.empty()) {
                continue;
            }
            for (const auto & intr : q->wake_on_any) {
                if (const auto * ca = std::get_if<CreditAfter>(&intr)) {
                    if (e.rev > ca->rev) {
                        Request woke = req;
                        woke.phase = Queued{};
                        d.requests.push_back(woke);
                        break;
                    }
                }
            }
        }
        for (const auto & slot : s.slots) {
            if (const auto * r = std::get_if<Ready>(&slot.phase)) {
                if (r->after_credit_rev.has_value() && e.rev > *r->after_credit_rev) {
                    Slot ready = slot;
                    Ready next_r = *r;
                    next_r.after_credit_rev = std::nullopt;
                    ready.phase = next_r;
                    d.slots.push_back(ready);
                }
            }
        }
        return d;
    }

    Delta operator()(const Arrive & e) const {
        Delta d;
        if (e.request == 0) {
            return d;
        }
        if (lookup_request(s, e.request) != nullptr) {
            return d;
        }
        if (s.lane.state != service::running) {
            d.notices.push_back({ e.request, Terminal{ end::error } });
            return d;
        }
        const request_spec * spec = s.inputs.find_spec(e.spec_id);
        bool valid = spec != nullptr && spec->valid;
        if (valid && spec->named_slot >= 0 && lookup_slot_id(s, spec->named_slot) == nullptr) {
            valid = false;
        }
        if (valid && static_cast<std::size_t>(spec->child_count) + 1 > s.slots.size()) {
            valid = false;
        }
        if (!valid) {
            d.notices.push_back({ e.request, Terminal{ end::error } });
            return d;
        }

        Request req;
        req.id = e.request;
        req.revision = 1;
        req.arrival_seq = e.arrival_seq;
        req.spec_id = e.spec_id;
        req.committed_tokens = 0;
        req.provisional_tokens = 0;
        req.phase = Queued{};
        d.requests.push_back(req);
        return d;
    }

    Delta handle_cancel_or_stop(u64 request_id, end reason, close_cause cause) const {
        Delta d;
        const Request * req = lookup_request(s, request_id);
        if (!req || request_phase_state(req->phase) == request_state::terminal) {
            return d;
        }

        if (std::holds_alternative<Queued>(req->phase)) {
            Request term = *req;
            term.provisional_tokens = 0;
            term.phase = Terminal{ reason };
            d.requests.push_back(term);
            d.notices.push_back({ term.id, Terminal{ reason } });
            return d;
        }

        const auto * bound = std::get_if<Bound>(&req->phase);
        if (!bound) {
            return d;
        }

        const Slot * slot = lookup(s, bound->slot);
        Request term = *req;
        term.provisional_tokens = 0;
        term.phase = Terminal{ reason };
        d.requests.push_back(term);
        d.notices.push_back({ term.id, Terminal{ reason } });

        if (!slot) {
            return d;
        }
        const slot_state st = phase_state(slot->phase);
        if (st == slot_state::retiring || st == slot_state::idle || is_slot_saving_phase(st)) {
            return d;
        }

        Lane lane = s.lane;
        const op rel_op = alloc_op(lane, slot->key);
        keep keep_policy = keep::discard;
        const request_spec * spec = s.inputs.find_spec(req->spec_id);
        if (spec && spec->keep_on_stop && !spec->stateless &&
                (st == slot_state::ready || st == slot_state::in_flight_step) &&
                slot->committed.evaluated > 0) {
            keep_policy = keep::committed;
        }

        Slot retiring = *slot;
        retiring.phase = Retiring{ rel_op, cause, req->id };
        d.slots.push_back(retiring);
        d.commands.emplace_back(ReleaseSlot{ rel_op, cause, keep_policy, slot->committed.rev });

        // Fail dependent children if this was a parent slot.
        retire_dependent_children(s, slot->key, reason, cause, lane, d);
        d.lane = lane;

        // Wake any request waiting on this slot as an active prefix donor.
        wake_matching_waiters(s, d, -1, std::nullopt, false, slot->key, -1);
        return d;
    }

    Delta operator()(const Cancel & e) const {
        return handle_cancel_or_stop(e.request, end::cancelled, close_cause::cancel);
    }

    Delta operator()(const Stop & e) const {
        return handle_cancel_or_stop(e.request, end::stopped, close_cause::host_stop);
    }

    Delta operator()(const Control & e) const {
        Delta d;
        const Request * req = lookup_request(s, e.request);
        if (!req || request_phase_state(req->phase) == request_state::terminal) {
            return d;
        }
        if (e.revision <= req->revision) {
            return d;
        }
        const request_spec * old_spec = s.inputs.find_spec(req->spec_id);
        const request_spec * new_spec = s.inputs.find_spec(e.spec_id);
        if (!new_spec || !new_spec->valid) {
            return d;
        }
        // Model or adapter compatibility change is not a retroactive control.
        if (old_spec && old_spec->compatibility != new_spec->compatibility) {
            return d;
        }
        Request updated = *req;
        updated.revision = e.revision;
        updated.spec_id = e.spec_id;
        d.requests.push_back(updated);
        return d;
    }

    Delta operator()(const ResidentLost & e) const {
        Delta d;
        const Slot * slot = nullptr;
        if (!validate_slot_lease_event(s, e.slot, event_kind::resident_lost, slot, d)) {
            return d;
        }
        if (slot->committed.rev != e.prior_rev) {
            return protocol_fault(s, slot, fault_code::mismatched_view_rev, event_kind::resident_lost);
        }
        Slot clean_slot = *slot;
        clean_slot.committed = e.clean;
        clean_slot.backed_up_rev = 0;
        d.slots.push_back(clean_slot);
        wake_matching_waiters(s, d, clean_slot.key.slot_id, std::nullopt, true, std::nullopt, -1);
        return d;
    }

    Delta operator()(const SaveSnapshotPinned & e) const {
        Delta d;
        const Slot * slot = nullptr;
        if (!validate_slot_lease_event(s, e.pin.dst, event_kind::save_snapshot_pinned, slot, d)) {
            return d;
        }
        const auto * pin = std::get_if<Pinning>(&slot->phase);
        if (!pin || pin->pin.serial != e.pin.serial) {
            return protocol_fault(s, slot, fault_code::mismatched_operation_serial, event_kind::save_snapshot_pinned);
        }
        if (slot->committed.rev != e.view_rev) {
            return protocol_fault(s, slot, fault_code::mismatched_view_rev, event_kind::save_snapshot_pinned);
        }
        if (e.key.context_epoch != slot->key.epoch ||
                e.key.slot_id != slot->key.slot_id ||
                e.key.save_gen == 0 ||
                e.key.save_gen <= slot->last_save_gen) {
            return protocol_fault(s, slot, fault_code::mismatched_save_key, event_kind::save_snapshot_pinned);
        }

        Slot next = *slot;
        next.last_save_gen = e.key.save_gen;
        next.phase = Saving{ e.key, pin->why, e.view_rev };
        d.slots.push_back(next);
        d.commands.emplace_back(StartSave{ e.key });
        return d;
    }

    Delta operator()(const PinDenied & e) const {
        Delta d;
        const Slot * slot = nullptr;
        if (!validate_slot_lease_event(s, e.pin.dst, event_kind::pin_denied, slot, d)) {
            return d;
        }
        const auto * pin = std::get_if<Pinning>(&slot->phase);
        if (!pin || pin->pin.serial != e.pin.serial) {
            return protocol_fault(s, slot, fault_code::mismatched_operation_serial, event_kind::pin_denied);
        }

        if (const auto * actual = std::get_if<view>(&e.source_now)) {
            Slot next = *slot;
            next.committed = *actual;
            next.phase = Idle{};
            d.slots.push_back(next);
            if (is_permanent_refusal(e.why)) {
                d.refusals.push_back(refused_image{ slot->key, actual->rev, s.lane.credits.rev, e.why });
            }
            wake_matching_waiters(s, d, slot->key.slot_id, std::nullopt, true, std::nullopt, -1);
            return d;
        }

        // Untrusted source after pin denial: retire with discard.
        Lane lane = s.lane;
        const op rel_op = alloc_op(lane, slot->key);
        d.lane = lane;
        Slot retiring = *slot;
        retiring.phase = Retiring{ rel_op, close_cause::error, 0 };
        d.slots.push_back(retiring);
        d.commands.emplace_back(ReleaseSlot{ rel_op, close_cause::error, keep::discard, slot->committed.rev });
        return d;
    }

    Delta operator()(const SaveComplete & e) const {
        Delta d;
        if (e.key.context_epoch != s.lane.epoch) {
            return d;
        }
        const Slot * slot = lookup_slot_id(s, e.key.slot_id);
        if (!slot) {
            return d;
        }
        const auto * sv = std::get_if<Saving>(&slot->phase);
        if (!sv) {
            if (e.key.save_gen != 0 && e.key.save_gen <= slot->last_save_gen) {
                return d; // Duplicate completion of an earlier save.
            }
            return protocol_fault(s, slot, fault_code::forbidden_slot_event, event_kind::save_complete);
        }
        if (sv->key != e.key) {
            if (e.key.save_gen != 0 && e.key.save_gen < sv->key.save_gen) {
                return d;
            }
            return protocol_fault(s, slot, fault_code::mismatched_save_key, event_kind::save_complete);
        }

        d.catalog.emplace_back(e.published);

        if (sv->why == purpose::preserve) {
            Slot next = *slot;
            next.backed_up_rev = slot->committed.rev;
            next.phase = Idle{};
            d.slots.push_back(next);
            wake_matching_waiters(s, d, slot->key.slot_id, e.key, true, std::nullopt, -1);
        } else {
            Lane lane = s.lane;
            const op rel_op = alloc_op(lane, slot->key);
            d.lane = lane;
            Slot retiring = *slot;
            retiring.backed_up_rev = slot->committed.rev;
            retiring.phase = Retiring{ rel_op, close_cause::evict, 0 };
            d.slots.push_back(retiring);
            d.commands.emplace_back(ReleaseSlot{ rel_op, close_cause::evict, keep::discard, slot->committed.rev });
            wake_matching_waiters(s, d, -1, e.key, true, std::nullopt, -1);
        }
        return d;
    }

    Delta operator()(const SaveFailed & e) const {
        Delta d;
        if (e.key.context_epoch != s.lane.epoch) {
            return d;
        }
        const Slot * slot = lookup_slot_id(s, e.key.slot_id);
        if (!slot) {
            return d;
        }
        const auto * sv = std::get_if<Saving>(&slot->phase);
        if (!sv) {
            if (e.key.save_gen != 0 && e.key.save_gen <= slot->last_save_gen) {
                return d;
            }
            return protocol_fault(s, slot, fault_code::forbidden_slot_event, event_kind::save_failed);
        }
        if (sv->key != e.key) {
            if (e.key.save_gen != 0 && e.key.save_gen < sv->key.save_gen) {
                return d;
            }
            return protocol_fault(s, slot, fault_code::mismatched_save_key, event_kind::save_failed);
        }

        if (const auto * actual = std::get_if<view>(&e.source_now)) {
            Slot next = *slot;
            next.committed = *actual;
            next.phase = Idle{};
            d.slots.push_back(next);
            if (is_permanent_refusal(e.why)) {
                d.refusals.push_back(refused_image{ slot->key, actual->rev, s.lane.credits.rev, e.why });
            }
            wake_matching_waiters(s, d, slot->key.slot_id, e.key, true, std::nullopt, -1);
            return d;
        }

        Lane lane = s.lane;
        const op rel_op = alloc_op(lane, slot->key);
        d.lane = lane;
        Slot retiring = *slot;
        retiring.phase = Retiring{ rel_op, close_cause::error, 0 };
        d.slots.push_back(retiring);
        d.commands.emplace_back(ReleaseSlot{ rel_op, close_cause::error, keep::discard, slot->committed.rev });
        wake_matching_waiters(s, d, -1, e.key, true, std::nullopt, -1);
        return d;
    }

    Delta operator()(const RestoreComplete & e) const {
        Delta d;
        const Slot * slot = nullptr;
        if (!validate_slot_lease_event(s, e.load.dst, event_kind::restore_complete, slot, d)) {
            return d;
        }
        const auto * rest = std::get_if<Restoring>(&slot->phase);
        if (!rest || rest->load.serial != e.load.serial) {
            return protocol_fault(s, slot, fault_code::mismatched_operation_serial, event_kind::restore_complete);
        }

        // Consume full-match catalog entry only on successful restore commit.
        if (rest->consume_on_success) {
            if (const auto * ek = std::get_if<entry_key>(&rest->from)) {
                d.catalog.emplace_back(ForgetEntry{ *ek });
                d.commands.emplace_back(ForgetEntry{ *ek });
            }
        }

        Slot ready = *slot;
        ready.committed = e.after;
        ready.backed_up_rev = 0;
        ready.phase = Ready{ rest->request, work::prefill, basis::resident, -1, std::nullopt };
        d.slots.push_back(ready);
        return d;
    }

    Delta operator()(const RestoreFailed & e) const {
        Delta d;
        const Slot * slot = nullptr;
        if (!validate_slot_lease_event(s, e.load.dst, event_kind::restore_failed, slot, d)) {
            return d;
        }
        const auto * rest = std::get_if<Restoring>(&slot->phase);
        if (!rest || rest->load.serial != e.load.serial) {
            return protocol_fault(s, slot, fault_code::mismatched_operation_serial, event_kind::restore_failed);
        }

        const auto * usable = std::get_if<view>(&e.destination_now);
        const bool is_parent_fork = std::holds_alternative<parent_fork>(rest->from);

        // Untrusted destination or required parent fork failure: fail request and discard slot.
        if (!usable || is_parent_fork) {
            Lane lane = s.lane;
            const op rel_op = alloc_op(lane, slot->key);
            d.lane = lane;

            Slot retiring = *slot;
            retiring.phase = Retiring{ rel_op, close_cause::error, rest->request };
            d.slots.push_back(retiring);
            d.commands.emplace_back(ReleaseSlot{ rel_op, close_cause::error, keep::discard, slot->committed.rev });

            if (const Request * req = lookup_request(s, rest->request)) {
                if (request_phase_state(req->phase) != request_state::terminal) {
                    Request failed = *req;
                    failed.provisional_tokens = 0;
                    failed.phase = Terminal{ end::error };
                    d.requests.push_back(failed);
                    d.notices.push_back({ failed.id, Terminal{ end::error } });
                }
            }
            return d;
        }

        // Recoverable capacity refusal on a preferred RAM entry: release destination, requeue at original age,
        // and reclaim an eligible idle victim while protecting the incoming entry.
        const auto * ek = std::get_if<entry_key>(&rest->from);
        if (ek && rest->allow_reclaim_retry && (e.why == refusal::busy || e.why == refusal::no_space)) {
            const Slot * victim = nullptr;
            for (const auto & cand : s.slots) {
                if (cand.key.slot_id == slot->key.slot_id || !is_slot_admissible(cand) || !has_resident_tokens(cand.committed)) {
                    continue;
                }
                if (!victim || cand.last_used_us < victim->last_used_us ||
                        (cand.last_used_us == victim->last_used_us && cand.key.slot_id < victim->key.slot_id)) {
                    victim = &cand;
                }
            }
            if (victim != nullptr) {
                Lane lane = s.lane;
                const op rel_op = alloc_op(lane, slot->key);

                Slot retiring = *slot;
                retiring.committed = *usable;
                retiring.phase = Retiring{ rel_op, close_cause::retry, 0 };
                d.slots.push_back(retiring);
                d.commands.emplace_back(ReleaseSlot{ rel_op, close_cause::retry, keep::discard, usable->rev });

                if (const Request * req = lookup_request(s, rest->request)) {
                    Request requeued = *req;
                    requeued.provisional_tokens = 0;
                    requeued.phase = Queued{{ SeatSet{ -1, 1 }, CreditAfter{ s.lane.credits.rev } }};
                    d.requests.push_back(requeued);
                }

                // Reclaim chosen idle victim with the incoming entry protected.
                const bool victim_backed_up = is_backed_up_in(s.catalog, *victim);
                if (!victim_backed_up && active_saves_in(s.slots) < lane.credits.saves &&
                        !has_refusal_in(s.refusals, lane, *victim)) {
                    const op pin_op = alloc_op(lane, victim->key);
                    Slot pinning = *victim;
                    pinning.phase = Pinning{ pin_op, purpose::offload, *ek };
                    d.slots.push_back(pinning);
                    d.commands.emplace_back(PinSnapshot{ pin_op, victim->committed.rev, purpose::offload, *ek });
                } else {
                    const op evict_op = alloc_op(lane, victim->key);
                    Slot evicting = *victim;
                    evicting.phase = Retiring{ evict_op, close_cause::evict, 0 };
                    d.slots.push_back(evicting);
                    d.commands.emplace_back(ReleaseSlot{ evict_op, close_cause::evict, keep::discard, victim->committed.rev });
                }
                d.lane = lane;
                return d;
            }
        }

        // Optional source stale/missing or unrecoverable space with certified usable destination: cold Ready.
        Slot cold_ready = *slot;
        cold_ready.committed = *usable;
        cold_ready.phase = Ready{ rest->request, work::prefill, basis::cold, 0, std::nullopt };
        d.slots.push_back(cold_ready);
        return d;
    }

    Delta operator()(const StepAccepted & e) const {
        Delta d;
        const Slot * slot = nullptr;
        if (!validate_slot_lease_event(s, e.member.slot, event_kind::step_accepted, slot, d)) {
            return d;
        }
        const auto * flt = std::get_if<InFlightStep>(&slot->phase);
        if (!flt ||
                flt->step != e.member.step ||
                flt->base_view_rev != e.member.base_rev ||
                flt->submitted_request_rev != e.member.submitted_request_rev) {
            return protocol_fault(s, slot, fault_code::mismatched_step_member, event_kind::step_accepted);
        }

        const Request * req = lookup_request(s, flt->request);
        if (!req || request_phase_state(req->phase) == request_state::terminal) {
            return protocol_fault(s, slot, fault_code::mismatched_step_member, event_kind::step_accepted);
        }

        Lane lane = s.lane;
        bool lane_dirty = false;

        Request next_req = *req;
        next_req.committed_tokens += e.accepted_tokens;
        next_req.provisional_tokens = 0;

        if (e.accepted_output.count > 0) {
            d.notices.push_back({ next_req.id, e.accepted_output });
        }

        // Materialized parent fork wakes WaitingParent children into Restoring(parent_fork).
        if (e.fork.has_value()) {
            for (const auto & child_slot : s.slots) {
                const auto * wp = std::get_if<WaitingParent>(&child_slot.phase);
                if (!wp || wp->parent != slot->key) {
                    continue;
                }
                const op load_op = alloc_op(lane, child_slot.key);
                lane_dirty = true;
                Slot rest_child = child_slot;
                rest_child.phase = Restoring{ wp->request, load_op, *e.fork, false, false };
                d.slots.push_back(rest_child);
                d.commands.emplace_back(StartRestore<parent_fork>{ load_op, child_slot.committed.rev, *e.fork, e.after.evaluated });
            }
        }

        if (const auto * next_work = std::get_if<work>(&e.next)) {
            d.requests.push_back(next_req);
            Slot ready = *slot;
            ready.committed = e.after;
            ready.backed_up_rev = 0;
            ready.phase = Ready{ next_req.id, *next_work, basis::resident, -1, std::nullopt };
            d.slots.push_back(ready);
            wake_matching_waiters(s, d, -1, std::nullopt, false, slot->key, e.after.evaluated);
        } else {
            const auto term = std::get<Terminal>(e.next);
            next_req.phase = term;
            d.requests.push_back(next_req);
            d.notices.push_back({ next_req.id, term });

            const op rel_op = alloc_op(lane, slot->key);
            lane_dirty = true;
            const request_spec * spec = s.inputs.find_spec(req->spec_id);
            const keep keep_policy = (spec && !spec->stateless && spec->parent_request == 0 && e.after.evaluated > 0)
                ? keep::committed
                : keep::discard;

            Slot retiring = *slot;
            retiring.committed = e.after;
            retiring.backed_up_rev = 0;
            retiring.phase = Retiring{ rel_op, close_cause::complete, next_req.id };
            d.slots.push_back(retiring);
            d.commands.emplace_back(ReleaseSlot{ rel_op, close_cause::complete, keep_policy, e.after.rev });

            // Any child still waiting without a fork fails cleanly.
            if (!e.fork.has_value()) {
                retire_dependent_children(s, slot->key, end::error, close_cause::error, lane, d);
            }
            wake_matching_waiters(s, d, -1, std::nullopt, false, slot->key, -1);
        }

        if (lane_dirty) {
            d.lane = lane;
        }
        return d;
    }

    Delta operator()(const ReplayRequired & e) const {
        Delta d;
        const Slot * slot = nullptr;
        if (!validate_slot_lease_event(s, e.member.slot, event_kind::replay_required, slot, d)) {
            return d;
        }
        const auto * flt = std::get_if<InFlightStep>(&slot->phase);
        if (!flt ||
                flt->step != e.member.step ||
                flt->base_view_rev != e.member.base_rev ||
                flt->submitted_request_rev != e.member.submitted_request_rev) {
            return protocol_fault(s, slot, fault_code::mismatched_step_member, event_kind::replay_required);
        }

        // Zero-output repair edge: drop provisional tokens without advancing committed count or emitting notices.
        if (const Request * req = lookup_request(s, flt->request)) {
            Request next_req = *req;
            next_req.provisional_tokens = 0;
            d.requests.push_back(next_req);
        }

        Slot ready = *slot;
        ready.committed = e.restored;
        ready.backed_up_rev = 0;
        ready.phase = Ready{ flt->request, work::generate, basis::resident, -1, std::nullopt };
        d.slots.push_back(ready);
        return d;
    }

    Delta operator()(const StepFailed & e) const {
        Delta d;
        const Slot * slot = nullptr;
        if (!validate_slot_lease_event(s, e.member.slot, event_kind::step_failed, slot, d)) {
            return d;
        }
        const auto * flt = std::get_if<InFlightStep>(&slot->phase);
        if (!flt ||
                flt->step != e.member.step ||
                flt->base_view_rev != e.member.base_rev ||
                flt->submitted_request_rev != e.member.submitted_request_rev) {
            return protocol_fault(s, slot, fault_code::mismatched_step_member, event_kind::step_failed);
        }

        const auto * unchanged = std::get_if<Unchanged>(&e.recovery);
        if (unchanged && unchanged->rev == slot->committed.rev &&
                (e.why == refusal::busy || e.why == refusal::no_space)) {
            if (const Request * req = lookup_request(s, flt->request)) {
                Request next_req = *req;
                next_req.provisional_tokens = 0;
                d.requests.push_back(next_req);
            }
            Slot ready = *slot;
            ready.phase = Ready{ flt->request, flt->phase, basis::resident, -1, s.lane.credits.rev };
            d.slots.push_back(ready);
            return d;
        }

        Lane lane = s.lane;
        const op rel_op = alloc_op(lane, slot->key);
        Slot retiring = *slot;
        retiring.phase = Retiring{ rel_op, close_cause::error, flt->request };
        d.slots.push_back(retiring);
        d.commands.emplace_back(ReleaseSlot{ rel_op, close_cause::error, keep::discard, slot->committed.rev });

        if (const Request * req = lookup_request(s, flt->request)) {
            if (request_phase_state(req->phase) != request_state::terminal) {
                Request failed = *req;
                failed.provisional_tokens = 0;
                failed.phase = Terminal{ end::error };
                d.requests.push_back(failed);
                d.notices.push_back({ failed.id, Terminal{ end::error } });
            }
        }
        retire_dependent_children(s, slot->key, end::error, close_cause::error, lane, d);
        d.lane = lane;
        wake_matching_waiters(s, d, -1, std::nullopt, false, slot->key, -1);
        return d;
    }

    Delta handle_release_ack(const released & ack, bool is_cancel_event, event_kind kind) const {
        Delta d;
        const Slot * slot = nullptr;
        if (!validate_slot_lease_event(s, ack.closing.dst, kind, slot, d)) {
            return d;
        }
        const auto * ret = std::get_if<Retiring>(&slot->phase);
        if (!ret || ret->release.serial != ack.closing.serial) {
            return protocol_fault(s, slot, fault_code::mismatched_operation_serial, kind);
        }
        if (is_cancel_close_cause(ret->why) != is_cancel_event) {
            return protocol_fault(s, slot, fault_code::mismatched_release_ack, kind);
        }
        if (ack.fresh.epoch != s.lane.epoch ||
                ack.fresh.slot_id != slot->key.slot_id ||
                ack.fresh.gen <= slot->key.gen) {
            return protocol_fault(s, slot, fault_code::invalid_fresh_lease, kind);
        }

        Slot reopened = *slot;
        reopened.key = ack.fresh;
        reopened.committed = ack.actual;
        reopened.phase = Idle{};
        if (!has_resident_tokens(ack.actual) || ack.actual.rev != slot->backed_up_rev) {
            reopened.backed_up_rev = 0;
        }
        d.slots.push_back(reopened);

        if (s.lane.state == service::running) {
            wake_matching_waiters(s, d, reopened.key.slot_id, std::nullopt, true, std::nullopt, -1);
        }
        return d;
    }

    Delta operator()(const SlotReleased & e) const {
        return handle_release_ack(e.ack, false, event_kind::slot_released);
    }

    Delta operator()(const SlotCancelled & e) const {
        return handle_release_ack(e.ack, true, event_kind::slot_cancelled);
    }

    Delta operator()(const Pump & e) const {
        Delta d;
        if (s.lane.state == service::offline || s.lane.state == service::closing) {
            return d;
        }

        Lane lane = s.lane;
        bool lane_dirty = false;
        std::vector<Slot> work_slots = s.slots;
        std::vector<Request> work_reqs = s.requests;
        std::vector<bool> req_dirty(work_reqs.size(), false);

        auto record_slot = [&](const Slot & updated) {
            if (Slot * dst = find_slot_mut(work_slots, updated.key.slot_id)) {
                *dst = updated;
            }
            d.slots.push_back(updated);
        };

        // Draining: wait for all in-flight saves/retirements, then emit CloseEpoch once.
        if (lane.state == service::draining) {
            bool all_idle = true;
            for (const auto & sl : work_slots) {
                if (phase_state(sl.phase) != slot_state::idle) {
                    all_idle = false;
                    break;
                }
            }
            bool any_bound = false;
            for (const auto & r : work_reqs) {
                if (request_phase_state(r.phase) == request_state::bound) {
                    any_bound = true;
                    break;
                }
            }
            if (all_idle && !any_bound) {
                lane.state = service::closing;
                d.lane = lane;
                d.commands.emplace_back(CloseEpoch{ lane.epoch });
            }
            return d;
        }

        // 1. Evaluate level predicates on queued requests.
        for (std::size_t i = 0; i < work_reqs.size(); ++i) {
            auto * q = std::get_if<Queued>(&work_reqs[i].phase);
            if (!q || q->wake_on_any.empty()) {
                continue;
            }
            const bool save_pref_expired =
                work_reqs[i].save_wait_deadline != 0 && e.now >= work_reqs[i].save_wait_deadline;
            if (save_pref_expired || predicate_satisfied(q->wake_on_any, lane, work_slots, e.now)) {
                work_reqs[i].phase = Queued{};
                req_dirty[i] = true;
            }
        }

        // 2. Admit eligible queued requests in FIFO arrival_seq order.
        // Never block independent requests behind a saving victim or an unready request.
        std::vector<std::size_t> order;
        order.reserve(work_reqs.size());
        for (std::size_t i = 0; i < work_reqs.size(); ++i) {
            if (const auto * q = std::get_if<Queued>(&work_reqs[i].phase)) {
                if (q->wake_on_any.empty()) {
                    order.push_back(i);
                }
            }
        }
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            if (work_reqs[a].arrival_seq != work_reqs[b].arrival_seq) {
                return work_reqs[a].arrival_seq < work_reqs[b].arrival_seq;
            }
            return work_reqs[a].id < work_reqs[b].id;
        });

        for (std::size_t idx : order) {
            Request & req = work_reqs[idx];
            const request_spec * spec = s.inputs.find_spec(req.spec_id);
            if (!spec || !spec->valid) {
                req.phase = Terminal{ end::error };
                req_dirty[idx] = true;
                d.notices.push_back({ req.id, Terminal{ end::error } });
                continue;
            }

            const bool named = spec->named_slot >= 0;
            const u32 group_size = 1u + spec->child_count;

            // Check idle slots available right now.
            std::vector<i32> idle_ids;
            idle_ids.reserve(work_slots.size());
            for (const auto & sl : work_slots) {
                if (is_slot_admissible(sl)) {
                    idle_ids.push_back(sl.key.slot_id);
                }
            }

            // Named slot availability check.
            Slot * chosen = nullptr;
            if (named) {
                Slot * named_sl = find_slot_mut(work_slots, spec->named_slot);
                if (!named_sl || !is_slot_admissible(*named_sl)) {
                    std::vector<interest> waits;
                    waits.emplace_back(SeatSet{ spec->named_slot, group_size });
                    if (named_sl) {
                        if (const auto * sv = std::get_if<Saving>(&named_sl->phase)) {
                            waits.emplace_back(sv->key);
                        }
                    }
                    req.phase = Queued{ std::move(waits) };
                    req_dirty[idx] = true;
                    continue;
                }
                if (idle_ids.size() < group_size) {
                    req.phase = Queued{{ SeatSet{ spec->named_slot, group_size } }};
                    req_dirty[idx] = true;
                    continue;
                }
                chosen = named_sl;
            } else if (idle_ids.size() < group_size) {
                req.phase = Queued{{ SeatSet{ -1, group_size } }};
                req_dirty[idx] = true;
                continue;
            }

            // Score idle slots for resident LCP, empty slots, and saving slots for richer pending prefixes.
            u32 best_saving_reuse = 0;
            std::optional<server_save_key> best_saving_key;
            if (!named && spec->cache_prompt && !spec->stateless) {
                for (const auto & sl : work_slots) {
                    const auto * sv = std::get_if<Saving>(&sl.phase);
                    if (!sv) {
                        continue;
                    }
                    const u32 r = recoverable_prefix(s.inputs, sl.committed, *spec);
                    if (r > best_saving_reuse) {
                        best_saving_reuse = r;
                        best_saving_key = sv->key;
                    }
                }
            }

            u32 chosen_reuse = 0;
            bool need_preserve = false;
            bool need_cold = false;
            std::optional<live_prefix> idle_donor;
            u32 idle_donor_reuse = 0;

            if (chosen != nullptr) {
                if (has_resident_tokens(chosen->committed)) {
                    chosen_reuse = recoverable_prefix(s.inputs, chosen->committed, *spec);
                    const bool compat_ok = chosen->committed.compatibility == spec->compatibility;
                    if (!compat_ok || chosen_reuse == 0) {
                        need_cold = true;
                        need_preserve = true;
                    } else if (2u * chosen_reuse < static_cast<u32>(chosen->committed.evaluated)) {
                        need_preserve = true;
                    }
                } else {
                    need_cold = true;
                }
            } else {
                // Separate empty idle slots from occupied idle slots.
                Slot * first_empty = nullptr;
                Slot * best_match = nullptr;
                u32 best_match_reuse = 0;
                Slot * passed_donor = nullptr;
                u32 passed_donor_reuse = 0;
                std::vector<std::pair<Slot *, u32>> held;

                for (auto & sl : work_slots) {
                    if (!is_slot_admissible(sl)) {
                        continue;
                    }
                    if (!has_resident_tokens(sl.committed)) {
                        if (!first_empty) {
                            first_empty = &sl;
                        }
                        continue;
                    }
                    const u32 reusable = recoverable_prefix(s.inputs, sl.committed, *spec);
                    held.emplace_back(&sl, reusable);

                    if (!meets_similarity(reusable, spec->prompt.count, spec->similarity_threshold_permille)) {
                        continue;
                    }
                    const bool split_branch = spec->allow_prefix_copy && sl.committed.input_boundary >= 0;
                    const bool keep_in_place = split_branch
                        ? is_continuation_of(sl.committed, reusable)
                        : (2u * reusable >= static_cast<u32>(sl.committed.evaluated));
                    if (keep_in_place) {
                        if (reusable > best_match_reuse) {
                            best_match_reuse = reusable;
                            best_match = &sl;
                        }
                    } else if (reusable > passed_donor_reuse) {
                        passed_donor_reuse = reusable;
                        passed_donor = &sl;
                    }
                }

                if (best_match != nullptr) {
                    chosen = best_match;
                    chosen_reuse = best_match_reuse;
                    if (2u * chosen_reuse < static_cast<u32>(chosen->committed.evaluated)) {
                        need_preserve = true;
                    }
                } else if (first_empty != nullptr) {
                    chosen = first_empty;
                    chosen_reuse = 0;
                    need_cold = true;
                    if (passed_donor != nullptr && spec->allow_prefix_copy &&
                            passed_donor_reuse >= s.inputs.min_prefix_copy_tokens) {
                        idle_donor = live_prefix{
                            passed_donor->key,
                            passed_donor->committed.rev,
                            static_cast<i32>(passed_donor_reuse)
                        };
                        idle_donor_reuse = passed_donor_reuse;
                    }
                } else if (!held.empty()) {
                    // Pick cheapest victim; prefer already backed-up victim when save credit is busy.
                    const bool save_tight = active_saves_in(work_slots) >= lane.credits.saves;
                    u32 reuse_best = 0;
                    for (const auto & cur : held) {
                        reuse_best = std::max(reuse_best, cur.second);
                    }
                    const u32 margin = spec->prompt.count / 4;
                    bool best_cached = false;
                    for (const auto & cur : held) {
                        if (cur.second + margin < reuse_best) {
                            continue;
                        }
                        const bool cur_cached = save_tight && is_backed_up_in(s.catalog, *cur.first);
                        if (!chosen ||
                                (cur_cached != best_cached
                                    ? cur_cached
                                    : victim_is_cheaper(*cur.first, *chosen, e.now, spec->victim_return_s))) {
                            chosen = cur.first;
                            chosen_reuse = cur.second;
                            best_cached = cur_cached;
                        }
                    }
                    need_preserve = true;
                    if (chosen_reuse == 0) {
                        need_cold = true;
                    }
                }
            }

            if (chosen == nullptr) {
                req.phase = Queued{{ SeatSet{ -1, group_size } }};
                req_dirty[idx] = true;
                continue;
            }

            // Look up published RAM cache entries for a better recoverable prefix.
            const entry * best_entry = nullptr;
            u32 best_entry_reuse = std::max(chosen_reuse, idle_donor_reuse);
            if (spec->cache_prompt && !spec->stateless) {
                for (const auto & ce : s.catalog) {
                    const u32 r = recoverable_prefix(s.inputs, ce.image, *spec);
                    if (r > best_entry_reuse &&
                            meets_similarity(r, spec->prompt.count, spec->similarity_threshold_permille)) {
                        best_entry_reuse = r;
                        best_entry = &ce;
                    }
                }
            }

            // Prefer waiting on a saving slot only when it holds a substantially richer prefix and preference has not expired.
            if (!named && best_saving_key.has_value() && spec->prompt.count > 0) {
                const u32 margin = spec->prompt.count / 4;
                const bool within_deadline = req.save_wait_deadline == 0 || e.now < req.save_wait_deadline;
                if (within_deadline && best_saving_reuse > best_entry_reuse + margin &&
                        meets_similarity(best_saving_reuse, spec->prompt.count, spec->similarity_threshold_permille)) {
                    if (req.save_wait_deadline == 0) {
                        req.save_wait_deadline = e.now + spec->save_wait_timeout_us;
                    }
                    req.phase = Queued{{ *best_saving_key, CreditAfter{ lane.credits.rev } }};
                    req_dirty[idx] = true;
                    continue;
                }
            }

            // Victim preservation: pin the victim without binding the request to the save.
            const bool slot_needs_save =
                spec->preserve_on_evict &&
                !spec->stateless &&
                (need_preserve || best_entry != nullptr) &&
                has_resident_tokens(chosen->committed) &&
                !is_backed_up_in(s.catalog, *chosen) &&
                !has_refusal_in(s.refusals, lane, *chosen);

            if (slot_needs_save) {
                if (active_saves_in(work_slots) < lane.credits.saves) {
                    const op pin_op = alloc_op(lane, chosen->key);
                    lane_dirty = true;
                    const entry_key protect = best_entry ? best_entry->key : entry_key{ 0, 0 };
                    Slot pinning = *chosen;
                    pinning.phase = Pinning{ pin_op, purpose::preserve, protect };
                    record_slot(pinning);
                    d.commands.emplace_back(PinSnapshot{ pin_op, chosen->committed.rev, purpose::preserve, protect });

                    // Keep request parked until save settles, another slot frees, or credits advance.
                    if (named) {
                        req.phase = Queued{{ SeatSet{ spec->named_slot, group_size }, CreditAfter{ lane.credits.rev } }};
                    } else {
                        req.phase = Queued{{ CreditAfter{ lane.credits.rev } }};
                    }
                    req_dirty[idx] = true;
                    continue;
                }
                if (!spec->allow_discard_on_pressure) {
                    req.phase = Queued{{ CreditAfter{ lane.credits.rev } }};
                    req_dirty[idx] = true;
                    continue;
                }
            }

            // Active live-donor prefix-copy check for single non-named cold requests.
            if (!named && spec->allow_prefix_copy && !spec->stateless && spec->child_count == 0 &&
                    best_entry == nullptr && !idle_donor.has_value() && chosen_reuse == 0 &&
                    spec->prompt.count >= 2) {
                const Slot * active_donor = nullptr;
                u32 active_reuse = 0;
                bool active_future = false;
                i32 active_fork = 0;
                const u32 min_copy = s.inputs.min_prefix_copy_tokens > 0
                    ? s.inputs.min_prefix_copy_tokens
                    : k_min_prefix_copy_default;

                for (const auto & cand : work_slots) {
                    const slot_state cst = phase_state(cand.phase);
                    if (cst != slot_state::ready && cst != slot_state::in_flight_step) {
                        continue;
                    }
                    const u64 cand_req_id = bound_request_of(cand.phase);
                    const Request * cand_req = find_request_mut(work_reqs, cand_req_id);
                    if (!cand_req) {
                        continue;
                    }
                    const request_spec * cand_spec = s.inputs.find_spec(cand_req->spec_id);
                    if (!cand_spec || cand_spec->compatibility != spec->compatibility ||
                            cand_spec->stateless || cand_spec->child_count > 0 || cand_spec->prompt.count < 2) {
                        continue;
                    }
                    const u32 shared = common_prefix_len(s.inputs, cand_spec->prompt, spec->prompt);
                    const u32 fork = std::min({ shared, spec->prompt.count - 1, cand_spec->prompt.count - 1 });
                    const u32 ready_reuse = recoverable_prefix(s.inputs, cand.committed, *spec);
                    const bool future = ready_reuse < fork && static_cast<u32>(std::max<i32>(0, cand.committed.evaluated)) < fork;
                    const u32 score = future ? fork : ready_reuse;
                    if (score < min_copy || score <= active_reuse ||
                            !meets_similarity(score, spec->prompt.count, spec->similarity_threshold_permille)) {
                        continue;
                    }
                    active_reuse = score;
                    active_donor = &cand;
                    active_future = future;
                    active_fork = static_cast<i32>(fork);
                }

                if (active_donor != nullptr && active_future) {
                    const bool within_deadline = req.prefix_wait_deadline == 0 || e.now < req.prefix_wait_deadline;
                    if (within_deadline) {
                        if (req.prefix_wait_deadline == 0) {
                            req.prefix_wait_deadline = e.now + spec->prefix_wait_timeout_us;
                        }
                        // Hold NO destination slot while waiting for a future donor frontier.
                        req.phase = Queued{{ DonorUntil{ active_donor->key, active_fork, req.prefix_wait_deadline } }};
                        req_dirty[idx] = true;
                        continue;
                    }
                }
                if (active_donor != nullptr && !active_future) {
                    idle_donor = live_prefix{
                        active_donor->key,
                        active_donor->committed.rev,
                        static_cast<i32>(active_reuse)
                    };
                }
            }

            // Pick child slots atomically if this is a parent request.
            std::vector<Slot *> child_slots;
            if (spec->child_count > 0) {
                for (auto & sl : work_slots) {
                    if (sl.key.slot_id == chosen->key.slot_id || !is_slot_admissible(sl)) {
                        continue;
                    }
                    child_slots.push_back(&sl);
                    if (child_slots.size() == spec->child_count) {
                        break;
                    }
                }
                if (child_slots.size() < spec->child_count) {
                    req.phase = Queued{{ SeatSet{ named ? spec->named_slot : -1, group_size } }};
                    req_dirty[idx] = true;
                    continue;
                }
            }

            // Bind parent/request slot now.
            const lease parent_lease = chosen->key;
            req.phase = Bound{ parent_lease };
            req_dirty[idx] = true;

            if (best_entry != nullptr) {
                const op load_op = alloc_op(lane, parent_lease);
                lane_dirty = true;
                const u32 entry_lcp = common_prefix_len(s.inputs, best_entry->image.history, spec->prompt);
                const bool consume = entry_lcp + 1 >= static_cast<u32>(std::max<i32>(0, best_entry->image.evaluated));
                Slot restoring = *chosen;
                restoring.phase = Restoring{ req.id, load_op, best_entry->key, consume, spec->allow_reclaim_retry };
                record_slot(restoring);
                d.commands.emplace_back(StartRestore<entry_key>{
                    load_op, chosen->committed.rev, best_entry->key, static_cast<i32>(best_entry_reuse)
                });
            } else if (idle_donor.has_value()) {
                const op load_op = alloc_op(lane, parent_lease);
                lane_dirty = true;
                Slot restoring = *chosen;
                restoring.phase = Restoring{ req.id, load_op, *idle_donor, false, false };
                record_slot(restoring);
                d.commands.emplace_back(StartRestore<live_prefix>{
                    load_op, chosen->committed.rev, *idle_donor, idle_donor->cutoff
                });
            } else {
                const basis b = need_cold ? basis::cold : basis::resident;
                const i32 trim_to = need_cold ? 0 : static_cast<i32>(chosen_reuse);
                Slot ready = *chosen;
                ready.phase = Ready{ req.id, work::prefill, b, trim_to, std::nullopt };
                record_slot(ready);
            }

            // Bind all children atomically into WaitingParent without allocating device transfers yet.
            for (std::size_t ci = 0; ci < child_slots.size(); ++ci) {
                const u64 child_req_id = ci < spec->child_request_ids.size()
                    ? spec->child_request_ids[ci]
                    : (req.id * 1000ull + ci + 1ull);
                Slot child = *child_slots[ci];
                child.phase = WaitingParent{ child_req_id, parent_lease };
                record_slot(child);

                if (Request * existing_child = find_request_mut(work_reqs, child_req_id)) {
                    existing_child->phase = Bound{ child.key };
                    const std::size_t cidx = static_cast<std::size_t>(existing_child - work_reqs.data());
                    req_dirty[cidx] = true;
                } else {
                    Request cr;
                    cr.id = child_req_id;
                    cr.revision = 1;
                    cr.arrival_seq = req.arrival_seq;
                    cr.spec_id = req.spec_id;
                    cr.committed_tokens = 0;
                    cr.provisional_tokens = 0;
                    cr.phase = Bound{ child.key };
                    work_reqs.push_back(cr);
                    req_dirty.push_back(true);
                }
            }
        }

        // 3. Batch selection: if a fresh step permit is available, claim compatible Ready slots atomically.
        if (lane.credits.step_permit != 0 && lane.credits.step_permit != lane.last_used_step_permit) {
            std::optional<u64> batch_compat;
            u32 batch_rows = 0;
            std::vector<Slot *> selected;

            for (auto & sl : work_slots) {
                const auto * r = std::get_if<Ready>(&sl.phase);
                if (!r) {
                    continue;
                }
                if (r->after_credit_rev.has_value() && lane.credits.rev <= *r->after_credit_rev) {
                    continue;
                }
                Request * req = find_request_mut(work_reqs, r->request);
                if (!req || request_phase_state(req->phase) != request_state::bound) {
                    continue;
                }
                const request_spec * spec = s.inputs.find_spec(req->spec_id);
                if (!spec || !spec->valid) {
                    continue;
                }
                if (!batch_compat.has_value()) {
                    batch_compat = spec->compatibility;
                } else if (*batch_compat != spec->compatibility) {
                    continue;
                }
                const u32 need_rows = std::max<u32>(1, spec->batch_rows_hint);
                if (!selected.empty() && batch_rows + need_rows > s.inputs.max_batch_tokens) {
                    continue;
                }
                batch_rows += need_rows;
                selected.push_back(&sl);
            }

            if (!selected.empty()) {
                const u64 step_id = lane.next_step++;
                const u64 permit = lane.credits.step_permit;
                lane.last_used_step_permit = permit;
                const u64 members_block = lane.next_plan_block++;
                const u64 rows_block = lane.next_plan_block++;
                lane_dirty = true;

                sealed_plan plan;
                plan.members_id = members_block;
                plan.rows_id = rows_block;

                for (u32 mi = 0; mi < static_cast<u32>(selected.size()); ++mi) {
                    Slot & sl = *selected[mi];
                    const auto r = std::get<Ready>(sl.phase);
                    Request * req = find_request_mut(work_reqs, r.request);
                    const request_spec * spec = s.inputs.find_spec(req->spec_id);
                    const u32 prov = (r.phase == work::generate)
                        ? std::max<u32>(1, spec->max_provisional_tokens)
                        : 0u;

                    plan.members.push_back(member{
                        sl.key,
                        req->id,
                        req->revision,
                        sl.committed.rev,
                        spec->policy_id,
                        r.trim_to >= 0 ? r.trim_to : sl.committed.evaluated,
                        r.base,
                        prov
                    });

                    // Populate representative row entry for this member.
                    const i32 tok = sl.committed.next_sample.value_or(0);
                    const i32 pos0 = r.base == basis::cold ? 0 : sl.committed.next_pos;
                    plan.rows.push_back(row{ mi, tok, { pos0, 0, 0, 0 }, 1u });

                    req->provisional_tokens = prov;
                    const std::size_t ridx = static_cast<std::size_t>(req - work_reqs.data());
                    req_dirty[ridx] = true;

                    Slot in_flight = sl;
                    in_flight.phase = InFlightStep{
                        req->id,
                        step_id,
                        req->revision,
                        sl.committed.rev,
                        prov,
                        r.phase
                    };
                    record_slot(in_flight);
                }

                const StepIntent intent{
                    lane.epoch,
                    step_id,
                    permit,
                    slice{ members_block, 0, static_cast<u32>(plan.members.size()) },
                    slice{ rows_block, 0, static_cast<u32>(plan.rows.size()) }
                };
                d.new_plan = std::move(plan);
                d.commands.emplace_back(SubmitStepIntent{ intent });
            }
        }

        for (std::size_t i = 0; i < work_reqs.size(); ++i) {
            if (req_dirty[i]) {
                d.requests.push_back(work_reqs[i]);
            }
        }
        if (lane_dirty) {
            d.lane = lane;
        }
        return d;
    }
};

} // namespace

const Slot * lookup(const State & s, lease key) noexcept {
    for (const auto & slot : s.slots) {
        if (slot.key == key) {
            return &slot;
        }
    }
    return nullptr;
}

const Slot * lookup_slot_id(const State & s, i32 slot_id) noexcept {
    for (const auto & slot : s.slots) {
        if (slot.key.slot_id == slot_id) {
            return &slot;
        }
    }
    return nullptr;
}

const Request * lookup_request(const State & s, u64 request_id) noexcept {
    for (const auto & req : s.requests) {
        if (req.id == request_id) {
            return &req;
        }
    }
    return nullptr;
}

u32 count_active_saves(const State & s) noexcept {
    return active_saves_in(s.slots);
}

u32 count_idle_slots(const State & s) noexcept {
    u32 n = 0;
    for (const auto & slot : s.slots) {
        if (is_slot_admissible(slot)) {
            ++n;
        }
    }
    return n;
}

bool has_save_credit(const State & s) noexcept {
    return count_active_saves(s) < s.lane.credits.saves;
}

bool is_slot_backed_up(const State & s, const Slot & slot) noexcept {
    return is_backed_up_in(s.catalog, slot);
}

bool has_active_refusal(const State & s, const Slot & slot) noexcept {
    return has_refusal_in(s.refusals, s.lane, slot);
}

Delta step_fsm(const State & before, const Event & event) {
    return std::visit(rules{ before }, event);
}

bool apply_delta(State & state, const Delta & delta) {
    const bool seeding_epoch = delta.lane.has_value() &&
        state.lane.state == service::offline &&
        delta.lane->state == service::running;
    const bool going_offline = delta.lane.has_value() &&
        delta.lane->state == service::offline;

    // Pre-validate every slot transition atomically before mutating state.
    if (!seeding_epoch && !going_offline) {
        std::vector<std::pair<i32, slot_state>> cur_states;
        cur_states.reserve(state.slots.size());
        for (const auto & sl : state.slots) {
            cur_states.emplace_back(sl.key.slot_id, phase_state(sl.phase));
        }
        for (const auto & upd : delta.slots) {
            bool found = false;
            for (auto & entry_st : cur_states) {
                if (entry_st.first == upd.key.slot_id) {
                    const slot_state next_st = phase_state(upd.phase);
                    if (!is_direct_slot_transition_allowed(entry_st.second, next_st)) {
                        return false;
                    }
                    entry_st.second = next_st;
                    found = true;
                    break;
                }
            }
            if (!found) {
                return false;
            }
        }
    }

    if (delta.lane.has_value()) {
        state.lane = *delta.lane;
    }

    if (going_offline) {
        state.slots.clear();
        state.refusals.clear();
    } else if (seeding_epoch) {
        state.slots = delta.slots;
        state.refusals.clear();
    } else {
        for (const auto & upd : delta.slots) {
            if (Slot * dst = find_slot_mut(state.slots, upd.key.slot_id)) {
                *dst = upd;
            }
        }
    }

    for (const auto & upd_req : delta.requests) {
        if (Request * dst = find_request_mut(state.requests, upd_req.id)) {
            *dst = upd_req;
        } else {
            state.requests.push_back(upd_req);
        }
    }

    for (const auto & cat_ev : delta.catalog) {
        std::visit([&](const auto & item) {
            using T = std::decay_t<decltype(item)>;
            if constexpr (std::is_same_v<T, entry>) {
                for (auto & existing : state.catalog) {
                    if (existing.key == item.key) {
                        existing = item;
                        return;
                    }
                }
                state.catalog.push_back(item);
            } else {
                state.catalog.erase(
                    std::remove_if(state.catalog.begin(), state.catalog.end(),
                        [&](const entry & e) { return e.key == item.entry; }),
                    state.catalog.end());
            }
        }, cat_ev);
    }

    for (const auto & ref : delta.refusals) {
        const bool exists = std::any_of(state.refusals.begin(), state.refusals.end(),
            [&](const refused_image & r) {
                return r.slot == ref.slot && r.view_rev == ref.view_rev && r.budget_rev == ref.budget_rev;
            });
        if (!exists) {
            state.refusals.push_back(ref);
        }
    }

    return true;
}

Delta reduce(State & state, const Event & event) {
    Delta d = step_fsm(state, event);
    const bool ok = apply_delta(state, d);
    assert(ok && "step_fsm produced a forbidden direct slot transition");
    (void) ok;
    return d;
}

std::vector<server_fsm::Command> translate_commands(const Delta & delta, server_fsm::Mode mode) {
    std::vector<server_fsm::Command> out;
    out.reserve(delta.commands.size());
    for (const auto & cmd : delta.commands) {
        std::visit([&](const auto & c) {
            using T = std::decay_t<decltype(c)>;
            if constexpr (std::is_same_v<T, SubmitStepIntent>) {
                out.push_back(server_fsm::Command{
                    server_fsm::TrySubmit{ server_fsm::First{ c, mode } }
                });
            } else {
                out.push_back(server_fsm::Command{
                    server_fsm::Maintenance{ mode, server_fsm::MaintenanceOp{ c } }
                });
            }
        }, cmd);
    }
    return out;
}

Delta make_pin_victim_delta(
        const State & before,
        i32 slot_id,
        purpose why,
        entry_key protect) {
    Delta d;
    if (before.lane.state != service::running) {
        return d;
    }
    const Slot * slot = lookup_slot_id(before, slot_id);
    if (!slot || !is_slot_admissible(*slot)) {
        return d;
    }
    if (!has_save_credit(before)) {
        return d;
    }
    Lane lane = before.lane;
    const op pin_op = alloc_op(lane, slot->key);
    d.lane = lane;

    Slot pinning = *slot;
    pinning.phase = Pinning{ pin_op, why, protect };
    d.slots.push_back(pinning);
    d.commands.emplace_back(PinSnapshot{ pin_op, slot->committed.rev, why, protect });
    return d;
}

Delta make_bind_slot_delta(
        const State & before,
        u64 request_id,
        u64 spec_id,
        i32 slot_id,
        bool restoring_async,
        i32 parent_slot_id,
        u64 now_us) {
    Delta d;
    if (before.lane.state != service::running || request_id == 0) {
        return d;
    }
    const Slot * slot = lookup_slot_id(before, slot_id);
    if (!slot || !is_slot_admissible(*slot)) {
        return d;
    }

    Lane lane = before.lane;
    bool lane_dirty = false;

    Request req;
    if (const Request * existing = lookup_request(before, request_id)) {
        if (request_phase_state(existing->phase) == request_state::terminal) {
            return d;
        }
        req = *existing;
    } else {
        req.id = request_id;
        req.revision = 1;
        req.arrival_seq = now_us;
        req.spec_id = spec_id;
    }
    req.phase = Bound{ slot->key };
    d.requests.push_back(req);

    Slot next = *slot;
    if (parent_slot_id >= 0) {
        const Slot * parent = lookup_slot_id(before, parent_slot_id);
        if (!parent || !is_slot_bound_phase(phase_state(parent->phase))) {
            return Delta{};
        }
        next.phase = WaitingParent{ req.id, parent->key };
    } else if (restoring_async) {
        const op load_op = alloc_op(lane, slot->key);
        lane_dirty = true;
        const entry_key ek{ 0, 0 };
        next.phase = Restoring{ req.id, load_op, ek, false, false };
        d.commands.emplace_back(StartRestore<entry_key>{ load_op, slot->committed.rev, ek, 0 });
    } else {
        next.phase = Ready{ req.id, work::prefill, basis::resident, -1, std::nullopt };
    }

    d.slots.push_back(next);
    if (lane_dirty) {
        d.lane = lane;
    }
    return d;
}

Delta make_begin_step_delta(
        const State & before,
        const std::vector<std::pair<i32, u32>> & slot_provisional_tokens) {
    Delta d;
    if (before.lane.state != service::running || slot_provisional_tokens.empty()) {
        return d;
    }

    Lane lane = before.lane;
    const u64 step_id = lane.next_step++;
    const u64 permit = lane.credits.step_permit;
    const u64 members_block = lane.next_plan_block++;
    const u64 rows_block = lane.next_plan_block++;

    sealed_plan plan;
    plan.members_id = members_block;
    plan.rows_id = rows_block;

    for (const auto & item : slot_provisional_tokens) {
        const Slot * slot = lookup_slot_id(before, item.first);
        if (!slot) {
            return Delta{};
        }
        const auto * ready = std::get_if<Ready>(&slot->phase);
        if (!ready) {
            return Delta{};
        }
        const Request * req = lookup_request(before, ready->request);
        if (!req || request_phase_state(req->phase) != request_state::bound) {
            return Delta{};
        }

        Request next_req = *req;
        next_req.provisional_tokens = item.second;
        d.requests.push_back(next_req);

        plan.members.push_back(member{
            slot->key,
            req->id,
            req->revision,
            slot->committed.rev,
            0,
            slot->committed.evaluated,
            ready->base,
            item.second
        });

        Slot flt = *slot;
        flt.phase = InFlightStep{
            req->id,
            step_id,
            req->revision,
            slot->committed.rev,
            item.second,
            ready->phase
        };
        d.slots.push_back(flt);
    }

    lane.last_used_step_permit = permit;
    d.lane = lane;
    const StepIntent intent{
        lane.epoch,
        step_id,
        permit,
        slice{ members_block, 0, static_cast<u32>(plan.members.size()) },
        slice{ rows_block, 0, 0 }
    };
    d.new_plan = std::move(plan);
    d.commands.emplace_back(SubmitStepIntent{ intent });
    return d;
}

Delta make_parent_fork_restore_delta(
        const State & before,
        i32 child_slot_id,
        parent_fork fork,
        i32 cutoff) {
    Delta d;
    if (before.lane.state != service::running) {
        return d;
    }
    const Slot * child = lookup_slot_id(before, child_slot_id);
    if (!child) {
        return d;
    }
    const auto * wp = std::get_if<WaitingParent>(&child->phase);
    if (!wp) {
        return d;
    }
    Lane lane = before.lane;
    const op load_op = alloc_op(lane, child->key);
    d.lane = lane;

    Slot restoring = *child;
    restoring.phase = Restoring{ wp->request, load_op, fork, false, false };
    d.slots.push_back(restoring);
    d.commands.emplace_back(StartRestore<parent_fork>{ load_op, child->committed.rev, fork, cutoff });
    return d;
}

bool sync_idle_slot_view(
        State & state,
        i32 slot_id,
        const view & committed,
        u64 last_used_us,
        u64 backed_up_rev) noexcept {
    Slot * slot = find_slot_mut(state.slots, slot_id);
    if (!slot || !is_slot_admissible(*slot)) {
        return false;
    }
    slot->committed = committed;
    slot->last_used_us = last_used_us;
    slot->backed_up_rev = backed_up_rev;
    return true;
}

} // namespace orch
