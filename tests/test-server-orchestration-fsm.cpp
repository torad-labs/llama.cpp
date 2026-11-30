#include "server-orchestration-fsm.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <variant>
#include <vector>

namespace {

using namespace orch;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

struct test_fixture {
    input_facts inputs;
    State state{ Lane{}, inputs, {}, {}, {}, {} };
    u64 next_view_rev = 10;
    u64 next_save_gen = 1;
    u64 next_entry_id = 1;
    u64 next_permit = 1;
    u64 next_credit_rev = 1;

    u64 add_tokens(std::vector<i32> toks) {
        inputs.blocks.push_back(std::move(toks));
        return inputs.blocks.size();
    }

    slice make_token_slice(std::vector<i32> toks) {
        const u32 cnt = static_cast<u32>(toks.size());
        const u64 blk = add_tokens(std::move(toks));
        return slice{ blk, 0, cnt };
    }

    u64 add_spec(request_spec spec) {
        if (spec.spec_id == 0) {
            spec.spec_id = inputs.specs.size() + 1;
        }
        inputs.specs.push_back(spec);
        return spec.spec_id;
    }

    void start_epoch(u64 epoch, std::vector<certified_slot_fact> slots_init, u32 saves = 1) {
        inputs.certified_slot_blocks.push_back(std::move(slots_init));
        const u64 blk = inputs.certified_slot_blocks.size();
        const u32 cnt = static_cast<u32>(inputs.certified_slot_blocks.back().size());
        const Credits cr{ epoch, next_credit_rev++, 1024 * 1024, next_permit++, saves };
        const Delta d = reduce(state, EpochReady{ epoch, slice{ blk, 0, cnt }, cr });
        CHECK(d.faults.empty());
        CHECK(state.lane.state == service::running);
        CHECK(state.slots.size() == cnt);
    }

    void issue_fresh_permit(u32 saves = 1) {
        const Credits cr{ state.lane.epoch, next_credit_rev++, 1024 * 1024, next_permit++, saves };
        const Delta d = reduce(state, cr);
        CHECK(d.faults.empty());
    }
};

view make_resident_view(u64 rev, slice hist, i32 evaluated, u64 compat = 1) {
    view v;
    v.rev = rev;
    v.compatibility = compat;
    v.history = hist;
    v.evaluated = evaluated;
    v.next_pos = evaluated;
    v.target_min = 0;
    v.target_max = evaluated > 0 ? evaluated - 1 : -1;
    return v;
}

template <class T>
const T * find_command(const Delta & d) {
    for (const auto & cmd : d.commands) {
        if (const auto * p = std::get_if<T>(&cmd)) {
            return p;
        }
    }
    return nullptr;
}

template <class T>
u32 count_commands(const Delta & d) {
    u32 n = 0;
    for (const auto & cmd : d.commands) {
        if (std::holds_alternative<T>(cmd)) {
            ++n;
        }
    }
    return n;
}

void test_transition_table_and_forbidden_edges() {
    static_assert(verify_slot_transition_table(), "table must be total");

    test_fixture fx;
    const slice victim_toks = fx.make_token_slice({ 10, 11, 12, 13 });
    certified_slot_fact sf0;
    sf0.slot_id = 0;
    sf0.committed = make_resident_view(1, victim_toks, 4);
    sf0.last_used_us = 100;
    certified_slot_fact sf1;
    sf1.slot_id = 1;
    fx.start_epoch(1, { sf0, sf1 }, 1);

    // 1. Forbidden direct state jumps rejected atomically by apply_delta.
    {
        Delta bad;
        Slot s = fx.state.slots[0];
        s.phase = InFlightStep{ 1, 1, 1, s.committed.rev, 1, work::generate };
        bad.slots.push_back(s);
        CHECK(!apply_delta(fx.state, bad));
        CHECK(phase_state(fx.state.slots[0].phase) == slot_state::idle);
    }

    // 2. Pinning slot 0 cannot skip to Ready/Restoring, nor accept SaveComplete before StartSave.
    const Delta pin_d = make_pin_victim_delta(fx.state, 0, purpose::preserve, entry_key{ 0, 0 });
    CHECK(apply_delta(fx.state, pin_d));
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::pinning);
    {
        Delta bad_skip;
        Slot s = fx.state.slots[0];
        s.phase = Ready{ 99, work::prefill, basis::cold, 0, std::nullopt };
        bad_skip.slots.push_back(s);
        CHECK(!apply_delta(fx.state, bad_skip));
        CHECK(phase_state(fx.state.slots[0].phase) == slot_state::pinning);
    }

    // SaveComplete while still Pinning -> protocol fault + Retiring(discard), never published.
    const Delta fault_d = reduce(fx.state, SaveComplete{
        server_save_key{ 1, 0, 1 },
        entry{ entry_key{ 1, 1 }, sf0.committed, 64 }
    });
    CHECK(fault_d.faults.size() == 1);
    CHECK(fault_d.faults[0].code == fault_code::forbidden_slot_event);
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::retiring);
    CHECK(count_commands<ReleaseSlot>(fault_d) == 1);
    CHECK(fx.state.catalog.empty());

    // Wrong release ack (SlotCancelled for error close_cause) -> protocol fault, NO second release.
    const auto ret0 = std::get<Retiring>(fx.state.slots[0].phase);
    const Delta wrong_ack = reduce(fx.state, SlotCancelled{
        released{ ret0.release, lease{ 1, 0, 2 }, view{} }
    });
    CHECK(wrong_ack.faults.size() == 1);
    CHECK(wrong_ack.faults[0].code == fault_code::mismatched_release_ack);
    CHECK(count_commands<ReleaseSlot>(wrong_ack) == 0);
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::retiring);

    // Invalid fresh lease gen (gen <= old gen) -> protocol fault, remains Retiring.
    const Delta bad_gen = reduce(fx.state, SlotReleased{
        released{ ret0.release, lease{ 1, 0, 1 }, view{} }
    });
    CHECK(bad_gen.faults.size() == 1);
    CHECK(bad_gen.faults[0].code == fault_code::invalid_fresh_lease);
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::retiring);

    // Valid SlotReleased reopens slot 0 with gen = 2.
    const Delta ok_rel = reduce(fx.state, SlotReleased{
        released{ ret0.release, lease{ 1, 0, 2 }, view{} }
    });
    CHECK(ok_rel.faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::idle);
    CHECK(fx.state.slots[0].key.gen == 2);

    // Stale lease generation (gen=1) and stale epoch (epoch=0) are safely ignored with zero faults.
    const Delta stale_gen = reduce(fx.state, StepAccepted{
        tag{ lease{ 1, 0, 1 }, 1, 1, 1 }, view{}, slice{ 0, 0, 0 }, 0, work::generate, std::nullopt
    });
    CHECK(stale_gen.faults.empty() && stale_gen.commands.empty() && stale_gen.notices.empty());

    const Delta stale_epoch = reduce(fx.state, SaveComplete{
        server_save_key{ 999, 0, 1 }, entry{}
    });
    CHECK(stale_epoch.faults.empty() && stale_epoch.commands.empty());

    // Saving slot cannot receive RestoreComplete; Restoring slot cannot receive StepAccepted.
    const slice toks = fx.make_token_slice({ 1, 2, 3, 4 });
    CHECK(sync_idle_slot_view(fx.state, 0, make_resident_view(2, toks, 4), 200, 0));
    const Delta pin2 = make_pin_victim_delta(fx.state, 0, purpose::preserve, entry_key{ 0, 0 });
    CHECK(apply_delta(fx.state, pin2));
    const auto p2 = std::get<Pinning>(fx.state.slots[0].phase);
    const Delta pinned2 = reduce(fx.state, SaveSnapshotPinned{
        p2.pin, fx.state.slots[0].committed.rev, server_save_key{ 1, 0, 5 }
    });
    CHECK(pinned2.faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::saving);
    CHECK(find_command<StartSave>(pinned2) != nullptr);

    // Duplicate SaveComplete after normal completion is ignored, never faults.
    const Delta saved2 = reduce(fx.state, SaveComplete{
        server_save_key{ 1, 0, 5 }, entry{ entry_key{ 10, 1 }, fx.state.slots[0].committed, 128 }
    });
    CHECK(saved2.faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::idle);
    CHECK(fx.state.catalog.size() == 1);

    const Delta dup_save = reduce(fx.state, SaveComplete{
        server_save_key{ 1, 0, 5 }, entry{ entry_key{ 10, 1 }, fx.state.slots[0].committed, 128 }
    });
    CHECK(dup_save.faults.empty() && dup_save.commands.empty());
    CHECK(fx.state.catalog.size() == 1);

    // Restoring slot receiving StepAccepted -> protocol fault + fail bound request + Retiring.
    request_spec sp;
    sp.compatibility = 1;
    sp.prompt = toks;
    const u64 sid = fx.add_spec(sp);
    CHECK(reduce(fx.state, Arrive{ 101, sid, 1 }).faults.empty());
    const Delta bind_rest = make_bind_slot_delta(fx.state, 101, sid, 1, true, -1, 300);
    CHECK(apply_delta(fx.state, bind_rest));
    CHECK(phase_state(fx.state.slots[1].phase) == slot_state::restoring);
    const Delta bad_step = reduce(fx.state, StepAccepted{
        tag{ fx.state.slots[1].key, 1, 0, 1 }, view{}, slice{ 0, 0, 1 }, 1, work::generate, std::nullopt
    });
    CHECK(bad_step.faults.size() == 1);
    CHECK(bad_step.faults[0].code == fault_code::forbidden_slot_event);
    CHECK(phase_state(fx.state.slots[1].phase) == slot_state::retiring);
    CHECK(request_phase_state(lookup_request(fx.state, 101)->phase) == request_state::terminal);
}

void test_legal_full_lifecycle_and_wire_translation() {
    test_fixture fx;
    certified_slot_fact sf0;
    sf0.slot_id = 0;
    fx.start_epoch(1, { sf0 }, 1);

    request_spec sp;
    sp.compatibility = 7;
    sp.prompt = fx.make_token_slice({ 1, 2, 3 });
    sp.max_provisional_tokens = 1;
    const u64 sid = fx.add_spec(sp);

    CHECK(reduce(fx.state, Arrive{ 1, sid, 1 }).faults.empty());
    CHECK(request_phase_state(lookup_request(fx.state, 1)->phase) == request_state::queued);

    const Delta p1 = reduce(fx.state, Pump{ 1000 });
    CHECK(p1.faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::in_flight_step);
    CHECK(request_phase_state(lookup_request(fx.state, 1)->phase) == request_state::bound);
    const auto * sub = find_command<SubmitStepIntent>(p1);
    CHECK(sub != nullptr);
    CHECK(p1.new_plan.has_value() && p1.new_plan->members.size() == 1);

    // Wire translation maps SubmitStepIntent -> TrySubmit{First}.
    const auto wire_cmds = translate_commands(p1, server_fsm::Mode::hot);
    CHECK(wire_cmds.size() == 1);
    CHECK(std::holds_alternative<server_fsm::TrySubmit>(wire_cmds[0].effect));

    // Duplicate Credits with same permit cannot open a second step.
    const auto flt1 = std::get<InFlightStep>(fx.state.slots[0].phase);
    const Delta acc1 = reduce(fx.state, StepAccepted{
        tag{ fx.state.slots[0].key, flt1.step, flt1.base_view_rev, flt1.submitted_request_rev },
        make_resident_view(20, sp.prompt, 3, 7),
        slice{ 0, 0, 0 },
        0,
        work::generate,
        std::nullopt
    });
    CHECK(acc1.faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::ready);

    // Same permit (already consumed) must not submit a second step.
    const Delta dup_cr = reduce(fx.state, Credits{ 1, fx.next_credit_rev++, 1024, sub->intent.permit, 1 });
    CHECK(dup_cr.faults.empty());
    const Delta p_no_permit = reduce(fx.state, Pump{ 1100 });
    CHECK(find_command<SubmitStepIntent>(p_no_permit) == nullptr);
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::ready);

    // Fresh permit submits next step and finishes terminally.
    fx.issue_fresh_permit(1);
    const Delta p2 = reduce(fx.state, Pump{ 1200 });
    CHECK(find_command<SubmitStepIntent>(p2) != nullptr);
    const auto flt2 = std::get<InFlightStep>(fx.state.slots[0].phase);
    const Delta acc2 = reduce(fx.state, StepAccepted{
        tag{ fx.state.slots[0].key, flt2.step, flt2.base_view_rev, flt2.submitted_request_rev },
        make_resident_view(21, sp.prompt, 4, 7),
        slice{ 1, 0, 1 },
        1,
        Terminal{ end::finished },
        std::nullopt
    });
    CHECK(acc2.faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::retiring);
    CHECK(request_phase_state(lookup_request(fx.state, 1)->phase) == request_state::terminal);
    CHECK(lookup_request(fx.state, 1)->committed_tokens == 1);
    CHECK(lookup_request(fx.state, 1)->provisional_tokens == 0);
    const auto * rel_cmd = find_command<ReleaseSlot>(acc2);
    CHECK(rel_cmd != nullptr && rel_cmd->why == close_cause::complete);

    const Delta released_d = reduce(fx.state, SlotReleased{
        released{ rel_cmd->release, lease{ 1, 0, 2 }, make_resident_view(21, sp.prompt, 4, 7) }
    });
    CHECK(released_d.faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::idle);

    // Shutdown -> Closing -> EpochClosed -> Offline.
    const Delta sd = reduce(fx.state, Shutdown{});
    CHECK(fx.state.lane.state == service::closing);
    CHECK(find_command<CloseEpoch>(sd) != nullptr);
    const Delta ec = reduce(fx.state, EpochClosed{ 1 });
    CHECK(ec.faults.empty());
    CHECK(fx.state.lane.state == service::offline);
    CHECK(fx.state.slots.empty());
}

void test_23_slot_burst_with_saving_victim() {
    test_fixture fx;
    const slice v0_toks = fx.make_token_slice({ 100, 101, 102, 103, 104, 105 });
    const slice v1_toks = fx.make_token_slice({ 200, 201, 202, 203, 204, 205 });

    std::vector<certified_slot_fact> slots_init(23);
    for (i32 i = 0; i < 23; ++i) {
        slots_init[i].slot_id = i;
        slots_init[i].last_used_us = 100;
    }
    slots_init[0].committed = make_resident_view(1, v0_toks, 6, 1);
    slots_init[1].committed = make_resident_view(2, v1_toks, 6, 1);

    // Save credit = 1: slot 0 is saving while slots 2..22 are empty and slot 1 is an unsaved victim.
    fx.start_epoch(1, std::move(slots_init), /*saves=*/ 1);

    // Request 1 pinned to slot 0 triggers victim save on slot 0.
    request_spec sp_named0;
    sp_named0.compatibility = 1;
    sp_named0.named_slot = 0;
    sp_named0.prompt = fx.make_token_slice({ 500, 501, 502 });
    sp_named0.preserve_on_evict = true;
    sp_named0.allow_discard_on_pressure = false;
    const u64 sid0 = fx.add_spec(sp_named0);

    CHECK(reduce(fx.state, Arrive{ 1, sid0, 1 }).faults.empty());
    const Delta p_pin = reduce(fx.state, Pump{ 1000 });
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::pinning);
    const auto * pin0 = find_command<PinSnapshot>(p_pin);
    CHECK(pin0 != nullptr && pin0->pin.dst.slot_id == 0);

    const Delta pinned0 = reduce(fx.state, SaveSnapshotPinned{
        pin0->pin, fx.state.slots[0].committed.rev, server_save_key{ 1, 0, 1 }
    });
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::saving);
    CHECK(find_command<StartSave>(pinned0) != nullptr);

    // Burst of 22 unnamed requests arrives while slot 0 is STILL in Saving.
    for (u64 r = 2; r <= 23; ++r) {
        request_spec sp;
        sp.compatibility = 1;
        sp.prompt = fx.make_token_slice({ static_cast<i32>(600 + r), static_cast<i32>(700 + r) });
        sp.preserve_on_evict = true;
        sp.allow_discard_on_pressure = false;
        const u64 sid = fx.add_spec(sp);
        CHECK(reduce(fx.state, Arrive{ r, sid, r }).faults.empty());
    }

    // Single Pump admits ALL 21 empty slots (2..22) and submits their foreground step BEFORE slot 0 finishes saving!
    const Delta burst = reduce(fx.state, Pump{ 1010 });
    CHECK(burst.faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::saving);
    CHECK(phase_state(fx.state.slots[1].phase) == slot_state::idle); // save credit = 1 exhausted, victim 1 not clobbered
    for (i32 i = 2; i < 23; ++i) {
        CHECK(phase_state(fx.state.slots[i].phase) == slot_state::in_flight_step);
    }
    const auto * sub = find_command<SubmitStepIntent>(burst);
    CHECK(sub != nullptr);
    CHECK(burst.new_plan.has_value() && burst.new_plan->members.size() == 21);
    // Req 23 parked cleanly on save credit without blocking slots 2..22.
    CHECK(request_phase_state(lookup_request(fx.state, 23)->phase) == request_state::queued);

    // When slot 0's save finishes, slot 0 becomes Idle(backed_up), waking Req 1 (named for slot 0) and freeing save credit for Req 23.
    const Delta sc0 = reduce(fx.state, SaveComplete{
        server_save_key{ 1, 0, 1 },
        entry{ entry_key{ 1, 1 }, fx.state.slots[0].committed, 1024 }
    });
    CHECK(sc0.faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::idle);
    CHECK(fx.state.slots[0].backed_up_rev == fx.state.slots[0].committed.rev);

    const Delta after_save = reduce(fx.state, Pump{ 1020 });
    CHECK(after_save.faults.empty());
    // Req 1 binds slot 0 immediately (already backed up), Req 23 pins victim slot 1 now that save credit returned.
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::ready);
    CHECK(phase_state(fx.state.slots[1].phase) == slot_state::pinning);
    CHECK(find_command<PinSnapshot>(after_save) != nullptr);
}

void test_out_of_order_victim_saves() {
    test_fixture fx;
    const slice t0 = fx.make_token_slice({ 10, 11, 12 });
    const slice t1 = fx.make_token_slice({ 20, 21, 22 });
    certified_slot_fact s0;
    s0.slot_id = 0;
    s0.committed = make_resident_view(1, t0, 3, 1);
    certified_slot_fact s1;
    s1.slot_id = 1;
    s1.committed = make_resident_view(2, t1, 3, 1);
    fx.start_epoch(1, { s0, s1 }, /*saves=*/ 2);

    const Delta p0 = make_pin_victim_delta(fx.state, 0, purpose::preserve, entry_key{ 0, 0 });
    CHECK(apply_delta(fx.state, p0));
    const Delta p1 = make_pin_victim_delta(fx.state, 1, purpose::preserve, entry_key{ 0, 0 });
    CHECK(apply_delta(fx.state, p1));

    const auto pin0 = std::get<Pinning>(fx.state.slots[0].phase).pin;
    const auto pin1 = std::get<Pinning>(fx.state.slots[1].phase).pin;
    CHECK(reduce(fx.state, SaveSnapshotPinned{ pin0, 1, server_save_key{ 1, 0, 1 } }).faults.empty());
    CHECK(reduce(fx.state, SaveSnapshotPinned{ pin1, 2, server_save_key{ 1, 1, 2 } }).faults.empty());

    // Newer save W (slot 1) finishes before older save V (slot 0).
    const Delta done1 = reduce(fx.state, SaveComplete{
        server_save_key{ 1, 1, 2 }, entry{ entry_key{ 2, 1 }, s1.committed, 512 }
    });
    CHECK(done1.faults.empty());
    CHECK(phase_state(fx.state.slots[1].phase) == slot_state::idle);
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::saving);
    CHECK(fx.state.catalog.size() == 1 && fx.state.catalog[0].key.id == 2);
}

void test_cancel_mid_step_restore_and_victim_save() {
    test_fixture fx;
    const slice v0 = fx.make_token_slice({ 1, 2, 3, 4 });
    certified_slot_fact s0;
    s0.slot_id = 0;
    s0.committed = make_resident_view(1, v0, 4, 1);
    certified_slot_fact s1;
    s1.slot_id = 1;
    certified_slot_fact s2;
    s2.slot_id = 2;
    fx.start_epoch(1, { s0, s1, s2 }, 1);

    // Publish a catalog entry to test cancel during Restoring.
    fx.state.catalog.push_back(entry{ entry_key{ 50, 1 }, make_resident_view(50, v0, 4, 1), 256 });

    // A: Cancel mid-step suppresses late StepAccepted (zero late tokens, zero double release).
    request_spec sp_a;
    sp_a.compatibility = 1;
    sp_a.named_slot = 1;
    sp_a.prompt = fx.make_token_slice({ 9, 8, 7 });
    sp_a.cache_prompt = false;
    sp_a.max_provisional_tokens = 3;
    const u64 sid_a = fx.add_spec(sp_a);
    CHECK(reduce(fx.state, Arrive{ 10, sid_a, 1 }).faults.empty());
    CHECK(reduce(fx.state, Pump{ 100 }).faults.empty());
    CHECK(phase_state(fx.state.slots[1].phase) == slot_state::in_flight_step);
    const auto flt_a = std::get<InFlightStep>(fx.state.slots[1].phase);
    const lease lease_a = fx.state.slots[1].key;

    const Delta cancel_a = reduce(fx.state, Cancel{ 10 });
    CHECK(cancel_a.faults.empty());
    CHECK(phase_state(fx.state.slots[1].phase) == slot_state::retiring);
    CHECK(request_phase_state(lookup_request(fx.state, 10)->phase) == request_state::terminal);
    CHECK(lookup_request(fx.state, 10)->provisional_tokens == 0);
    CHECK(count_commands<ReleaseSlot>(cancel_a) == 1);
    const auto rel_a = find_command<ReleaseSlot>(cancel_a)->release;

    // Late StepAccepted on closing lease must be suppressed cleanly.
    const Delta late_acc = reduce(fx.state, StepAccepted{
        tag{ lease_a, flt_a.step, flt_a.base_view_rev, flt_a.submitted_request_rev },
        make_resident_view(99, sp_a.prompt, 5, 1),
        slice{ 1, 0, 2 },
        2,
        work::generate,
        std::nullopt
    });
    CHECK(late_acc.faults.empty());
    CHECK(late_acc.notices.empty());
    CHECK(late_acc.commands.empty());
    CHECK(lookup_request(fx.state, 10)->committed_tokens == 0);
    CHECK(phase_state(fx.state.slots[1].phase) == slot_state::retiring);

    // Duplicate cancel is a no-op.
    const Delta dup_cancel = reduce(fx.state, Cancel{ 10 });
    CHECK(dup_cancel.commands.empty() && dup_cancel.notices.empty());

    // SlotCancelled with fresh lease reopens slot 1.
    CHECK(reduce(fx.state, SlotCancelled{ released{ rel_a, lease{ 1, 1, 2 }, view{} } }).faults.empty());
    CHECK(phase_state(fx.state.slots[1].phase) == slot_state::idle);

    // B: Cancel while Restoring suppresses late RestoreComplete and does NOT consume catalog entry.
    request_spec sp_b;
    sp_b.compatibility = 1;
    sp_b.named_slot = 2;
    sp_b.prompt = v0;
    sp_b.cache_prompt = true;
    const u64 sid_b = fx.add_spec(sp_b);
    CHECK(reduce(fx.state, Arrive{ 11, sid_b, 2 }).faults.empty());
    const Delta bind_b = reduce(fx.state, Pump{ 200 });
    CHECK(phase_state(fx.state.slots[2].phase) == slot_state::restoring);
    const auto load_b = std::get<Restoring>(fx.state.slots[2].phase).load;
    CHECK(find_command<StartRestore<entry_key>>(bind_b) != nullptr);

    const Delta cancel_b = reduce(fx.state, Cancel{ 11 });
    CHECK(phase_state(fx.state.slots[2].phase) == slot_state::retiring);
    const Delta late_rest = reduce(fx.state, RestoreComplete{ load_b, make_resident_view(55, v0, 4, 1) });
    CHECK(late_rest.faults.empty() && late_rest.commands.empty());
    CHECK(fx.state.catalog.size() == 1); // catalog entry NOT consumed!

    // C: Cancel a Queued request that triggered a victim save on slot 0 -> save continues unharmed.
    request_spec sp_c;
    sp_c.compatibility = 1;
    sp_c.named_slot = 0;
    sp_c.prompt = fx.make_token_slice({ 77, 78, 79 });
    sp_c.preserve_on_evict = true;
    const u64 sid_c = fx.add_spec(sp_c);
    CHECK(reduce(fx.state, Arrive{ 12, sid_c, 3 }).faults.empty());
    const Delta pin_c = reduce(fx.state, Pump{ 300 });
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::pinning);
    const auto pin_op_c = find_command<PinSnapshot>(pin_c)->pin;
    CHECK(reduce(fx.state, SaveSnapshotPinned{ pin_op_c, 1, server_save_key{ 1, 0, 1 } }).faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::saving);

    const Delta cancel_c = reduce(fx.state, Cancel{ 12 });
    CHECK(cancel_c.faults.empty());
    CHECK(request_phase_state(lookup_request(fx.state, 12)->phase) == request_state::terminal);
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::saving); // save unaffected!
    CHECK(reduce(fx.state, SaveComplete{
        server_save_key{ 1, 0, 1 }, entry{ entry_key{ 51, 1 }, s0.committed, 128 }
    }).faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::idle);
    CHECK(fx.state.catalog.size() == 2);
}

void test_restore_failures() {
    test_fixture fx;
    const slice prompt = fx.make_token_slice({ 1, 2, 3, 4 });
    const slice victim_toks = fx.make_token_slice({ 90, 91, 92, 93 });
    certified_slot_fact s0;
    s0.slot_id = 0;
    certified_slot_fact s1;
    s1.slot_id = 1;
    s1.committed = make_resident_view(2, victim_toks, 4, 1);
    s1.last_used_us = 10;
    fx.start_epoch(1, { s0, s1 }, 1);

    const entry_key ek{ 77, 1 };
    fx.state.catalog.push_back(entry{ ek, make_resident_view(77, prompt, 4, 1), 512 });

    // Case A: RestoreFailed(no_space) with usable destination + eligible idle victim -> requeue at original age + protect incoming.
    request_spec sp;
    sp.compatibility = 1;
    sp.prompt = prompt;
    sp.cache_prompt = true;
    sp.allow_reclaim_retry = true;
    const u64 sid = fx.add_spec(sp);

    CHECK(reduce(fx.state, Arrive{ 20, sid, 42 }).faults.empty());
    CHECK(reduce(fx.state, Pump{ 100 }).faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::restoring);
    const auto load0 = std::get<Restoring>(fx.state.slots[0].phase).load;

    const Delta rf_space = reduce(fx.state, RestoreFailed{ load0, refusal::no_space, view{} });
    CHECK(rf_space.faults.empty());
    CHECK(rf_space.notices.empty()); // NO error reply!
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::retiring);
    CHECK(phase_state(fx.state.slots[1].phase) == slot_state::pinning);
    const auto * pin_v = find_command<PinSnapshot>(rf_space);
    CHECK(pin_v != nullptr && pin_v->why == purpose::offload && pin_v->protect == ek);
    const Request * req20 = lookup_request(fx.state, 20);
    CHECK(req20 != nullptr && request_phase_state(req20->phase) == request_state::queued);
    CHECK(req20->arrival_seq == 42); // original age preserved!

    // Case B: RestoreFailed(stale) on optional source with usable destination -> Ready(basis::cold), no catalog consume.
    const auto rel0 = std::get<Retiring>(fx.state.slots[0].phase).release;
    CHECK(reduce(fx.state, SlotReleased{ released{ rel0, lease{ 1, 0, 2 }, view{} } }).faults.empty());
    CHECK(reduce(fx.state, Pump{ 200 }).faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::restoring);
    const auto load1 = std::get<Restoring>(fx.state.slots[0].phase).load;

    const Delta rf_stale = reduce(fx.state, RestoreFailed{ load1, refusal::stale, view{} });
    CHECK(rf_stale.faults.empty() && rf_stale.notices.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::ready);
    CHECK(std::get<Ready>(fx.state.slots[0].phase).base == basis::cold);
    CHECK(fx.state.catalog.size() == 1);

    // Case C: RestoreFailed with Untrusted destination -> fail request + Retiring(discard).
    const Delta cancel20 = reduce(fx.state, Cancel{ 20 });
    const auto rel20 = find_command<ReleaseSlot>(cancel20)->release;
    CHECK(reduce(fx.state, SlotCancelled{ released{ rel20, lease{ 1, 0, 3 }, view{} } }).faults.empty());

    CHECK(reduce(fx.state, Arrive{ 21, sid, 43 }).faults.empty());
    CHECK(reduce(fx.state, Pump{ 300 }).faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::restoring);
    const auto load2 = std::get<Restoring>(fx.state.slots[0].phase).load;
    const Delta rf_untrusted = reduce(fx.state, RestoreFailed{ load2, refusal::io_error, Untrusted{} });
    CHECK(rf_untrusted.faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::retiring);
    CHECK(request_phase_state(lookup_request(fx.state, 21)->phase) == request_state::terminal);
    CHECK(std::get<Terminal>(lookup_request(fx.state, 21)->phase).why == end::error);
}

void test_prefix_copy_races() {
    test_fixture fx;
    fx.inputs.min_prefix_copy_tokens = 4;

    certified_slot_fact s0;
    s0.slot_id = 0;
    certified_slot_fact s1;
    s1.slot_id = 1;
    fx.start_epoch(1, { s0, s1 }, 1);

    const slice p_a = fx.make_token_slice({ 1, 2, 3, 4, 5, 6, 7, 8 });
    const slice p_b = fx.make_token_slice({ 1, 2, 3, 4, 5, 6, 9, 10 });

    request_spec sp_a;
    sp_a.compatibility = 1;
    sp_a.prompt = p_a;
    sp_a.allow_prefix_copy = true;
    const u64 sid_a = fx.add_spec(sp_a);

    request_spec sp_b;
    sp_b.compatibility = 1;
    sp_b.prompt = p_b;
    sp_b.allow_prefix_copy = true;
    sp_b.prefix_wait_timeout_us = 1000;
    const u64 sid_b = fx.add_spec(sp_b);

    // Donor A starts prefilling on slot 0 (evaluated == 0).
    CHECK(reduce(fx.state, Arrive{ 1, sid_a, 1 }).faults.empty());
    CHECK(reduce(fx.state, Pump{ 100 }).faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::in_flight_step);
    const lease donor_lease = fx.state.slots[0].key;

    // Req B arrives and parks on DonorUntil WITHOUT holding slot 1!
    CHECK(reduce(fx.state, Arrive{ 2, sid_b, 2 }).faults.empty());
    CHECK(reduce(fx.state, Pump{ 110 }).faults.empty());
    CHECK(request_phase_state(lookup_request(fx.state, 2)->phase) == request_state::queued);
    CHECK(phase_state(fx.state.slots[1].phase) == slot_state::idle);

    // Donor A commits 6 evaluated tokens -> wakes Req B, which issues StartRestore<live_prefix>.
    const auto flt_a = std::get<InFlightStep>(fx.state.slots[0].phase);
    CHECK(reduce(fx.state, StepAccepted{
        tag{ donor_lease, flt_a.step, flt_a.base_view_rev, flt_a.submitted_request_rev },
        make_resident_view(11, p_a, 6, 1),
        slice{ 0, 0, 0 },
        0,
        work::prefill,
        std::nullopt
    }).faults.empty());

    const Delta p_copy = reduce(fx.state, Pump{ 150 });
    CHECK(phase_state(fx.state.slots[1].phase) == slot_state::restoring);
    const auto * sr = find_command<StartRestore<live_prefix>>(p_copy);
    CHECK(sr != nullptr && sr->from.donor == donor_lease && sr->from.rev == 11);

    // Prefix-copy race: donor changed/reused before physical bind -> RestoreFailed(stale) -> cold Ready!
    const Delta race_fail = reduce(fx.state, RestoreFailed{ sr->load, refusal::stale, view{} });
    CHECK(race_fail.faults.empty() && race_fail.notices.empty());
    CHECK(phase_state(fx.state.slots[1].phase) == slot_state::ready);
    CHECK(std::get<Ready>(fx.state.slots[1].phase).base == basis::cold);

    // Subtest: Donor cancelled while another waiter C is in Queued(DonorUntil) -> C wakes and binds cold.
    const Delta cancel_b = reduce(fx.state, Cancel{ 2 });
    const auto rel_b = find_command<ReleaseSlot>(cancel_b)->release;
    CHECK(reduce(fx.state, SlotCancelled{ released{ rel_b, lease{ 1, 1, 2 }, view{} } }).faults.empty());

    // Move donor A back to partial evaluated (0) via fresh request on slot 0 to test DonorUntil deadline/cancel.
    const Delta cancel_a = reduce(fx.state, Cancel{ 1 });
    const auto rel_a = find_command<ReleaseSlot>(cancel_a)->release;
    CHECK(reduce(fx.state, SlotCancelled{ released{ rel_a, lease{ 1, 0, 2 }, view{} } }).faults.empty());

    fx.issue_fresh_permit(1);
    CHECK(reduce(fx.state, Arrive{ 3, sid_a, 3 }).faults.empty());
    CHECK(reduce(fx.state, Pump{ 500 }).faults.empty());
    CHECK(reduce(fx.state, Arrive{ 4, sid_b, 4 }).faults.empty());
    CHECK(reduce(fx.state, Pump{ 510 }).faults.empty());
    CHECK(request_phase_state(lookup_request(fx.state, 4)->phase) == request_state::queued);
    // Expire deadline -> Req 4 wakes and binds slot 1 cold!
    CHECK(reduce(fx.state, Pump{ 2000 }).faults.empty());
    CHECK(request_phase_state(lookup_request(fx.state, 4)->phase) == request_state::bound);
    CHECK(phase_state(fx.state.slots[1].phase) == slot_state::ready);
}

void test_speculative_provisional_vs_committed_counters() {
    test_fixture fx;
    certified_slot_fact s0;
    s0.slot_id = 0;
    fx.start_epoch(1, { s0 }, 1);

    request_spec sp;
    sp.compatibility = 1;
    sp.prompt = fx.make_token_slice({ 1, 2, 3 });
    sp.max_provisional_tokens = 4; // 1 anchor + 3 draft proposals
    const u64 sid = fx.add_spec(sp);

    CHECK(reduce(fx.state, Arrive{ 1, sid, 1 }).faults.empty());
    // Step 1: prefill (provisional == 0).
    CHECK(reduce(fx.state, Pump{ 100 }).faults.empty());
    CHECK(lookup_request(fx.state, 1)->provisional_tokens == 0);
    CHECK(lookup_request(fx.state, 1)->committed_tokens == 0);

    auto flt = std::get<InFlightStep>(fx.state.slots[0].phase);
    CHECK(reduce(fx.state, StepAccepted{
        tag{ fx.state.slots[0].key, flt.step, flt.base_view_rev, flt.submitted_request_rev },
        make_resident_view(10, sp.prompt, 3, 1),
        slice{ 1, 0, 1 },
        1,
        work::generate,
        std::nullopt
    }).faults.empty());
    CHECK(lookup_request(fx.state, 1)->committed_tokens == 1);
    CHECK(lookup_request(fx.state, 1)->provisional_tokens == 0);

    // Step 2: speculative generate submits 4 provisional tokens; partial accept commits 2.
    fx.issue_fresh_permit(1);
    CHECK(reduce(fx.state, Pump{ 200 }).faults.empty());
    CHECK(lookup_request(fx.state, 1)->provisional_tokens == 4);
    CHECK(lookup_request(fx.state, 1)->committed_tokens == 1);

    flt = std::get<InFlightStep>(fx.state.slots[0].phase);
    CHECK(reduce(fx.state, StepAccepted{
        tag{ fx.state.slots[0].key, flt.step, flt.base_view_rev, flt.submitted_request_rev },
        make_resident_view(11, sp.prompt, 5, 1),
        slice{ 1, 0, 2 },
        2,
        work::generate,
        std::nullopt
    }).faults.empty());
    CHECK(lookup_request(fx.state, 1)->committed_tokens == 3);
    CHECK(lookup_request(fx.state, 1)->provisional_tokens == 0);

    // Step 3: checkpoint replay drops provisional tokens without advancing committed count or emitting notices!
    fx.issue_fresh_permit(1);
    CHECK(reduce(fx.state, Pump{ 300 }).faults.empty());
    CHECK(lookup_request(fx.state, 1)->provisional_tokens == 4);
    flt = std::get<InFlightStep>(fx.state.slots[0].phase);
    const Delta rep = reduce(fx.state, ReplayRequired{
        tag{ fx.state.slots[0].key, flt.step, flt.base_view_rev, flt.submitted_request_rev },
        make_resident_view(12, sp.prompt, 5, 1),
        slice{ 0, 0, 0 }
    });
    CHECK(rep.faults.empty() && rep.notices.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::ready);
    CHECK(lookup_request(fx.state, 1)->committed_tokens == 3);
    CHECK(lookup_request(fx.state, 1)->provisional_tokens == 0);

    // Step 4: retryable StepFailed drops provisional tokens and preserves committed count.
    fx.issue_fresh_permit(1);
    CHECK(reduce(fx.state, Pump{ 400 }).faults.empty());
    CHECK(lookup_request(fx.state, 1)->provisional_tokens == 4);
    flt = std::get<InFlightStep>(fx.state.slots[0].phase);
    CHECK(reduce(fx.state, StepFailed{
        tag{ fx.state.slots[0].key, flt.step, flt.base_view_rev, flt.submitted_request_rev },
        refusal::busy,
        Unchanged{ fx.state.slots[0].committed.rev }
    }).faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::ready);
    CHECK(lookup_request(fx.state, 1)->committed_tokens == 3);
    CHECK(lookup_request(fx.state, 1)->provisional_tokens == 0);
}

void test_parent_child_atomic_admission_and_final_child_wake() {
    test_fixture fx;
    certified_slot_fact s0;
    s0.slot_id = 0;
    certified_slot_fact s1;
    s1.slot_id = 1;
    certified_slot_fact s2;
    s2.slot_id = 2;
    fx.start_epoch(1, { s0, s1, s2 }, 1);

    // Occupy slot 2 with an unrelated request first.
    request_spec sp_other;
    sp_other.compatibility = 1;
    sp_other.named_slot = 2;
    sp_other.prompt = fx.make_token_slice({ 5, 6 });
    const u64 sid_other = fx.add_spec(sp_other);
    CHECK(reduce(fx.state, Arrive{ 1, sid_other, 1 }).faults.empty());
    CHECK(reduce(fx.state, Pump{ 100 }).faults.empty());
    CHECK(phase_state(fx.state.slots[2].phase) == slot_state::in_flight_step);

    // Named parent on slot 0 needs 2 children (3 slots total) -> claims ZERO slots while slot 2 is busy.
    request_spec sp_parent;
    sp_parent.compatibility = 1;
    sp_parent.named_slot = 0;
    sp_parent.child_count = 2;
    sp_parent.child_request_ids = { 101, 102 };
    sp_parent.prompt = fx.make_token_slice({ 10, 11, 12 });
    const u64 sid_parent = fx.add_spec(sp_parent);

    CHECK(reduce(fx.state, Arrive{ 100, sid_parent, 2 }).faults.empty());
    CHECK(reduce(fx.state, Pump{ 110 }).faults.empty());
    CHECK(request_phase_state(lookup_request(fx.state, 100)->phase) == request_state::queued);
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::idle);
    CHECK(phase_state(fx.state.slots[1].phase) == slot_state::idle);

    // Final child slot (slot 2) releases -> wakes named parent -> claims all 3 slots atomically!
    const auto flt2 = std::get<InFlightStep>(fx.state.slots[2].phase);
    const Delta fin2 = reduce(fx.state, StepAccepted{
        tag{ fx.state.slots[2].key, flt2.step, flt2.base_view_rev, flt2.submitted_request_rev },
        make_resident_view(20, sp_other.prompt, 2, 1),
        slice{ 0, 0, 1 },
        1,
        Terminal{ end::finished },
        std::nullopt
    });
    const auto rel2 = find_command<ReleaseSlot>(fin2)->release;
    CHECK(reduce(fx.state, SlotReleased{ released{ rel2, lease{ 1, 2, 2 }, view{} } }).faults.empty());

    fx.issue_fresh_permit(1);
    const Delta group_admit = reduce(fx.state, Pump{ 200 });
    CHECK(group_admit.faults.empty());
    CHECK(phase_state(fx.state.slots[0].phase) == slot_state::in_flight_step);
    CHECK(phase_state(fx.state.slots[1].phase) == slot_state::waiting_parent);
    CHECK(phase_state(fx.state.slots[2].phase) == slot_state::waiting_parent);

    // Parent emits fork -> both children enter Restoring(parent_fork{42}).
    const auto flt_p = std::get<InFlightStep>(fx.state.slots[0].phase);
    const Delta fork_d = reduce(fx.state, StepAccepted{
        tag{ fx.state.slots[0].key, flt_p.step, flt_p.base_view_rev, flt_p.submitted_request_rev },
        make_resident_view(30, sp_parent.prompt, 3, 1),
        slice{ 0, 0, 0 },
        0,
        work::generate,
        parent_fork{ 42 }
    });
    CHECK(fork_d.faults.empty());
    CHECK(count_commands<StartRestore<parent_fork>>(fork_d) == 2);
    CHECK(phase_state(fx.state.slots[1].phase) == slot_state::restoring);
    CHECK(phase_state(fx.state.slots[2].phase) == slot_state::restoring);
}

void assert_shadow_invariants(
        const State & s,
        const std::map<u64, u32> & last_committed,
        const std::map<u64, u32> & terminal_notice_count) {
    // Bijection between bound slots and Bound requests.
    std::map<u64, lease> bound_slots;
    for (const auto & sl : s.slots) {
        const slot_state st = phase_state(sl.phase);
        if (st == slot_state::pinning || st == slot_state::saving) {
            // Pinning/Saving has no bound request.
            for (const auto & r : s.requests) {
                if (const auto * b = std::get_if<Bound>(&r.phase)) {
                    CHECK(b->slot != sl.key);
                }
            }
        } else if (is_slot_bound_phase(st)) {
            u64 req_id = 0;
            if (const auto * wp = std::get_if<WaitingParent>(&sl.phase)) {
                req_id = wp->request;
            } else if (const auto * rs = std::get_if<Restoring>(&sl.phase)) {
                req_id = rs->request;
            } else if (const auto * rd = std::get_if<Ready>(&sl.phase)) {
                req_id = rd->request;
            } else if (const auto * fl = std::get_if<InFlightStep>(&sl.phase)) {
                req_id = fl->request;
            }
            CHECK(req_id != 0);
            CHECK(bound_slots.count(req_id) == 0);
            bound_slots[req_id] = sl.key;
            const Request * r = lookup_request(s, req_id);
            CHECK(r != nullptr);
            const auto * b = std::get_if<Bound>(&r->phase);
            CHECK(b != nullptr && b->slot == sl.key);
            if (st != slot_state::in_flight_step) {
                CHECK(r->provisional_tokens == 0);
            }
        }
    }

    for (const auto & r : s.requests) {
        const auto it_c = last_committed.find(r.id);
        if (it_c != last_committed.end()) {
            CHECK(r.committed_tokens >= it_c->second);
        }
        const auto it_t = terminal_notice_count.find(r.id);
        if (it_t != terminal_notice_count.end()) {
            CHECK(it_t->second <= 1);
        }
        if (const auto * b = std::get_if<Bound>(&r.phase)) {
            CHECK(bound_slots.count(r.id) == 1 && bound_slots[r.id] == b->slot);
        } else {
            CHECK(r.provisional_tokens == 0);
        }
    }
}

void test_randomized_property_fuzz_with_shadow_invariants() {
    auto next_u32 = [](u32 & state) -> u32 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };

    for (u32 seed = 1; seed <= 16; ++seed) {
        u32 rng = seed * 0x9e3779b9u + 1u;
        test_fixture fx;
        std::vector<certified_slot_fact> init_slots(6);
        for (i32 i = 0; i < 6; ++i) {
            init_slots[i].slot_id = i;
            if (i < 2) {
                const slice vt = fx.make_token_slice({ 10 + i, 20 + i, 30 + i, 40 + i });
                init_slots[i].committed = make_resident_view(fx.next_view_rev++, vt, 4, 1);
                init_slots[i].last_used_us = static_cast<u64>(i * 100);
            }
        }
        fx.start_epoch(1, std::move(init_slots), /*saves=*/ 2);

        struct pending_pin { PinSnapshot cmd; };
        struct pending_save { StartSave cmd; };
        struct pending_restore { op load; };
        struct pending_step { std::vector<member> members; u64 step_id; };
        struct pending_release { ReleaseSlot cmd; };

        std::vector<pending_pin> pins;
        std::vector<pending_save> saves;
        std::vector<pending_restore> restores;
        std::vector<pending_step> steps;
        std::vector<pending_release> releases;

        std::map<u64, u32> last_committed;
        std::map<u64, u32> terminal_notice_count;
        std::set<std::pair<i32, u64>> released_leases;
        u64 next_req_id = 1;
        u64 now = 1000;

        auto observe_delta = [&](const Delta & d) {
            CHECK(d.faults.empty());
            for (const auto & n : d.notices) {
                if (std::holds_alternative<Terminal>(n.value)) {
                    terminal_notice_count[n.request]++;
                    CHECK(terminal_notice_count[n.request] == 1);
                }
            }
            for (const auto & cmd : d.commands) {
                std::visit([&](const auto & c) {
                    using T = std::decay_t<decltype(c)>;
                    if constexpr (std::is_same_v<T, PinSnapshot>) {
                        pins.push_back({ c });
                    } else if constexpr (std::is_same_v<T, StartSave>) {
                        saves.push_back({ c });
                    } else if constexpr (std::is_same_v<T, StartRestore<entry_key>> ||
                                         std::is_same_v<T, StartRestore<live_prefix>> ||
                                         std::is_same_v<T, StartRestore<parent_fork>>) {
                        restores.push_back({ c.load });
                    } else if constexpr (std::is_same_v<T, SubmitStepIntent>) {
                        CHECK(d.new_plan.has_value());
                        steps.push_back({ d.new_plan->members, c.intent.step });
                    } else if constexpr (std::is_same_v<T, ReleaseSlot>) {
                        const auto key = std::make_pair(c.release.dst.slot_id, c.release.dst.gen);
                        CHECK(released_leases.insert(key).second); // never double-release same lease!
                        releases.push_back({ c });
                    }
                }, cmd);
            }
            assert_shadow_invariants(fx.state, last_committed, terminal_notice_count);
            for (const auto & r : fx.state.requests) {
                last_committed[r.id] = r.committed_tokens;
            }
        };

        for (u32 step = 0; step < 256; ++step) {
            now += 100;
            const u32 roll = next_u32(rng) % 100;

            if (roll < 22 && next_req_id <= 40) {
                request_spec sp;
                sp.compatibility = 1;
                const u32 pkind = next_u32(rng) % 4;
                if (pkind == 0) {
                    sp.prompt = fx.make_token_slice({ 10, 20, 30, 40, static_cast<i32>(next_req_id) });
                } else {
                    sp.prompt = fx.make_token_slice({ static_cast<i32>(100 + pkind), static_cast<i32>(next_req_id), 99 });
                }
                sp.max_provisional_tokens = 1 + (next_u32(rng) % 4);
                sp.allow_discard_on_pressure = (next_u32(rng) % 2) == 0;
                const u64 sid = fx.add_spec(sp);
                const u64 rid = next_req_id++;
                observe_delta(reduce(fx.state, Arrive{ rid, sid, rid }));
                observe_delta(reduce(fx.state, Pump{ now }));
            } else if (roll < 36 && !pins.empty()) {
                const std::size_t idx = next_u32(rng) % pins.size();
                const auto p = pins[idx];
                pins.erase(pins.begin() + static_cast<std::ptrdiff_t>(idx));
                if ((next_u32(rng) % 4) == 0) {
                    observe_delta(reduce(fx.state, PinDenied{
                        p.cmd.pin, refusal::busy, view{ p.cmd.view_rev, 1, 0, {}, {}, -1, 4, 4, 0, 3, -1, -1, std::nullopt }
                    }));
                } else {
                    const server_save_key skey{ p.cmd.pin.dst.epoch, p.cmd.pin.dst.slot_id, fx.next_save_gen++ };
                    observe_delta(reduce(fx.state, SaveSnapshotPinned{ p.cmd.pin, p.cmd.view_rev, skey }));
                }
                observe_delta(reduce(fx.state, Pump{ now }));
            } else if (roll < 50 && !saves.empty()) {
                const std::size_t idx = next_u32(rng) % saves.size();
                const auto sv = saves[idx];
                saves.erase(saves.begin() + static_cast<std::ptrdiff_t>(idx));
                const Slot * sl = lookup_slot_id(fx.state, sv.cmd.key.slot_id);
                const view img = sl ? sl->committed : view{};
                if ((next_u32(rng) % 5) == 0) {
                    observe_delta(reduce(fx.state, SaveFailed{ sv.cmd.key, refusal::no_space, img }));
                } else {
                    const entry pub{ entry_key{ fx.next_entry_id++, 1 }, img, 256 };
                    observe_delta(reduce(fx.state, SaveComplete{ sv.cmd.key, pub }));
                    // Inject duplicate SaveComplete: must be ignored without fault.
                    observe_delta(reduce(fx.state, SaveComplete{ sv.cmd.key, pub }));
                }
                observe_delta(reduce(fx.state, Pump{ now }));
            } else if (roll < 64 && !restores.empty()) {
                const std::size_t idx = next_u32(rng) % restores.size();
                const auto rs = restores[idx];
                restores.erase(restores.begin() + static_cast<std::ptrdiff_t>(idx));
                if ((next_u32(rng) % 4) == 0) {
                    observe_delta(reduce(fx.state, RestoreFailed{ rs.load, refusal::stale, view{} }));
                } else {
                    observe_delta(reduce(fx.state, RestoreComplete{
                        rs.load, make_resident_view(fx.next_view_rev++, slice{ 0, 0, 0 }, 3, 1)
                    }));
                }
                observe_delta(reduce(fx.state, Pump{ now }));
            } else if (roll < 80 && !steps.empty()) {
                const auto st = steps.front();
                steps.erase(steps.begin());
                for (const auto & m : st.members) {
                    const u32 outcome = next_u32(rng) % 5;
                    const tag t{ m.slot, st.step_id, m.view_rev, m.request_rev };
                    if (outcome == 0) {
                        observe_delta(reduce(fx.state, ReplayRequired{
                            t, make_resident_view(fx.next_view_rev++, slice{ 0, 0, 0 }, m.keep_rows, 1), slice{ 0, 0, 0 }
                        }));
                    } else if (outcome == 1) {
                        observe_delta(reduce(fx.state, StepFailed{ t, refusal::busy, Unchanged{ m.view_rev } }));
                    } else if (outcome == 2) {
                        observe_delta(reduce(fx.state, StepAccepted{
                            t, make_resident_view(fx.next_view_rev++, slice{ 0, 0, 0 }, m.keep_rows + 1, 1),
                            slice{ 1, 0, 1 }, 1, Terminal{ end::finished }, std::nullopt
                        }));
                    } else {
                        const u32 acc = m.provisional_tokens > 0 ? (1 + (next_u32(rng) % m.provisional_tokens)) : 0u;
                        observe_delta(reduce(fx.state, StepAccepted{
                            t, make_resident_view(fx.next_view_rev++, slice{ 0, 0, 0 }, m.keep_rows + static_cast<i32>(acc), 1),
                            slice{ 1, 0, acc }, acc, work::generate, std::nullopt
                        }));
                    }
                }
                fx.issue_fresh_permit(2);
                observe_delta(reduce(fx.state, Pump{ now }));
            } else if (roll < 90 && !releases.empty()) {
                const std::size_t idx = next_u32(rng) % releases.size();
                const auto rl = releases[idx];
                releases.erase(releases.begin() + static_cast<std::ptrdiff_t>(idx));
                const released ack{
                    rl.cmd.release,
                    lease{ rl.cmd.release.dst.epoch, rl.cmd.release.dst.slot_id, rl.cmd.release.dst.gen + 1 },
                    view{}
                };
                if (rl.cmd.why == close_cause::cancel || rl.cmd.why == close_cause::host_stop) {
                    observe_delta(reduce(fx.state, SlotCancelled{ ack }));
                } else {
                    observe_delta(reduce(fx.state, SlotReleased{ ack }));
                }
                observe_delta(reduce(fx.state, Pump{ now }));
            } else if (!fx.state.requests.empty()) {
                const u64 rid = fx.state.requests[next_u32(rng) % fx.state.requests.size()].id;
                observe_delta(reduce(fx.state, Cancel{ rid }));
                observe_delta(reduce(fx.state, Pump{ now }));
            } else {
                fx.issue_fresh_permit(2);
                observe_delta(reduce(fx.state, Pump{ now }));
            }
        }

        // Stop arrivals, cancel remaining requests, and drain all pending executor work to total quiescence.
        for (const auto & r : fx.state.requests) {
            if (request_phase_state(r.phase) != request_state::terminal) {
                observe_delta(reduce(fx.state, Cancel{ r.id }));
            }
        }
        for (u32 guard = 0; guard < 128; ++guard) {
            if (pins.empty() && saves.empty() && restores.empty() && steps.empty() && releases.empty()) {
                break;
            }
            while (!pins.empty()) {
                const auto p = pins.back();
                pins.pop_back();
                observe_delta(reduce(fx.state, PinDenied{ p.cmd.pin, refusal::busy, view{} }));
            }
            while (!saves.empty()) {
                const auto sv = saves.back();
                saves.pop_back();
                observe_delta(reduce(fx.state, SaveFailed{ sv.cmd.key, refusal::no_space, view{} }));
            }
            while (!restores.empty()) {
                const auto rs = restores.back();
                restores.pop_back();
                observe_delta(reduce(fx.state, RestoreFailed{ rs.load, refusal::stale, view{} }));
            }
            while (!steps.empty()) {
                const auto st = steps.back();
                steps.pop_back();
                for (const auto & m : st.members) {
                    observe_delta(reduce(fx.state, StepFailed{
                        tag{ m.slot, st.step_id, m.view_rev, m.request_rev }, refusal::io_error, Untrusted{}
                    }));
                }
            }
            while (!releases.empty()) {
                const auto rl = releases.back();
                releases.pop_back();
                const released ack{
                    rl.cmd.release,
                    lease{ rl.cmd.release.dst.epoch, rl.cmd.release.dst.slot_id, rl.cmd.release.dst.gen + 1 },
                    view{}
                };
                if (rl.cmd.why == close_cause::cancel || rl.cmd.why == close_cause::host_stop) {
                    observe_delta(reduce(fx.state, SlotCancelled{ ack }));
                } else {
                    observe_delta(reduce(fx.state, SlotReleased{ ack }));
                }
            }
        }
        CHECK(pins.empty() && saves.empty() && restores.empty() && steps.empty() && releases.empty());
        for (const auto & sl : fx.state.slots) {
            CHECK(phase_state(sl.phase) == slot_state::idle);
        }
        for (const auto & r : fx.state.requests) {
            CHECK(request_phase_state(r.phase) == request_state::terminal);
        }
    }
}

} // namespace

int main() {
    test_transition_table_and_forbidden_edges();
    test_legal_full_lifecycle_and_wire_translation();
    test_23_slot_burst_with_saving_victim();
    test_out_of_order_victim_saves();
    test_cancel_mid_step_restore_and_victim_save();
    test_restore_failures();
    test_prefix_copy_races();
    test_speculative_provisional_vs_committed_counters();
    test_parent_child_atomic_admission_and_final_child_wake();
    test_randomized_property_fuzz_with_shadow_invariants();
    std::printf("test-server-orchestration-fsm: ALL PASSED\n");
    return 0;
}
