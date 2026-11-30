#include "server-fsm-contract.h"
#include "server-step-loop.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

// Pure-CPU adversarial-schedule test harness for server-fsm-contract + server-step-loop.
// Links without llama, ggml, or GPU dependencies and verifies all 5 schedules + fuzz chaos.

using namespace server_fsm;

namespace {

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

struct RecordedEmit {
    u64 request     = 0;
    u64 request_rev = 0;
    u64 stream_seq  = 0;
    std::vector<Frame> frames;
};

struct ShadowLedger {
    std::set<u64>               live_read_grants;
    std::set<u64>               released_read_grants;
    std::map<i32, u64>          pinned_slots;      // slot_id -> op_serial
    std::map<i32, Save>         saving_slots;      // slot_id -> save_key
    std::map<i32, OpKey>        retiring_slots;    // slot_id -> release_op
    std::map<i32, u64>          slot_lease_gen;
    std::map<u64, u64>          last_emit_seq;     // request -> monotonic stream_seq
    std::set<u64>               cancelled_reqs;
    std::vector<RecordedEmit>   emits;
    std::vector<std::string>    order_log;
    u64                         total_submits      = 0;
    u64                         submits_this_tick  = 0;
    bool                        turn_live          = false;
    u64                         next_save_gen      = 1;
    u64                         next_step_gen      = 1;
    u64                         next_read_grant    = 1;
    u64                         next_entry_id      = 1;
    u64                         release_slot_count = 0;
    u64                         judge_count        = 0;
    u64                         supply_count       = 0;
    u64                         resolve_count      = 0;

    void init_slots(u32 n) {
        slot_lease_gen.clear();
        for (u32 i = 0; i < n; ++i) {
            slot_lease_gen[static_cast<i32>(i)] = 1;
        }
    }

    void note_cancel(u64 req_id) {
        cancelled_reqs.insert(req_id);
    }

    void on_products_read(const Read & r) {
        CHECK(r.valid());
        CHECK(live_read_grants.insert(r.grant).second);
    }

    void on_release_read(const Read & r) {
        CHECK(r.valid());
        // Must never release an ungranted or already-released read.
        CHECK(live_read_grants.erase(r.grant) == 1);
        CHECK(released_read_grants.insert(r.grant).second);
        order_log.push_back("RELEASE_READ:" + std::to_string(r.grant));
    }

    void on_emit(const Emit & e, const ValueArena & arena) {
        // Cancelled requests must never receive late frames.
        CHECK(cancelled_reqs.count(e.request) == 0);
        auto & prev = last_emit_seq[e.request];
        CHECK(e.stream_seq > prev);
        prev = e.stream_seq;
        RecordedEmit rec{ e.request, e.request_rev, e.stream_seq, {} };
        if (const auto * fs = arena.get(e.frames)) {
            rec.frames = *fs;
        }
        emits.push_back(std::move(rec));
        order_log.push_back("EMIT:" + std::to_string(e.request) + ":" + std::to_string(e.stream_seq));
    }
};

// Manual-completion mock port: captures commands without auto-blocking or hiding races.
class ManualPort final : public StepPort {
public:
    ShadowLedger & ledger;
    bool writable = true;
    bool backpressure_non_submit = false;

    std::deque<PinSnapshot>            pending_pins;
    std::deque<StartSave>              pending_saves;
    std::deque<StartRestoreEntry>      pending_restores;
    std::deque<StartRestoreParentFork> pending_fork_restores;
    std::deque<ReleaseSlot>            pending_releases;
    std::deque<CloseEpoch>             pending_closes;
    std::deque<Judge>                  pending_judges;
    std::deque<Supply>                 pending_supplies;
    std::deque<Resolve>                pending_resolves;
    std::deque<TrySubmit>              pending_submits;
    std::deque<Fact>                   staged_polls;

    explicit ManualPort(ShadowLedger & l) : ledger(l) {}

    void poll_ready_now(EventMailbox & inbox) override {
        ledger.submits_this_tick = 0;
        while (!staged_polls.empty()) {
            inbox.post(std::move(staged_polls.front()));
            staged_polls.pop_front();
        }
    }

    bool submit_port_writable() const override {
        return writable;
    }

    void try_submit(const TrySubmit & submit, const ValueArena &, EventMailbox &) override {
        ledger.submits_this_tick++;
        ledger.total_submits++;
        // At most one submit per tick is a hard invariant.
        CHECK(ledger.submits_this_tick == 1);
        if (const auto * f = std::get_if<First>(&submit.one)) {
            CHECK(!ledger.turn_live);
            ledger.turn_live = true;
            ledger.order_log.push_back(
                std::string(f->mode == Mode::serial_boundary ? "SUBMIT_FIRST_SERIAL:" : "SUBMIT_FIRST_HOT:") +
                std::to_string(f->intent.turn.step));
        } else if (const auto * n = std::get_if<Next>(&submit.one)) {
            CHECK(ledger.turn_live);
            ledger.order_log.push_back("SUBMIT_NEXT:" + std::to_string(n->ready.owner.step) + ":" + std::to_string(n->ready.serial));
        }
        pending_submits.push_back(submit);
    }

    bool dispatch_non_submit(const Command & cmd, const ValueArena & arena, EventMailbox &) override {
        if (backpressure_non_submit) {
            return false;
        }
        std::visit([&](const auto & eff) {
            using T = std::decay_t<decltype(eff)>;
            if constexpr (std::is_same_v<T, Maintenance>) {
                std::visit([&](const auto & op) {
                    using O = std::decay_t<decltype(op)>;
                    if constexpr (std::is_same_v<O, PinSnapshot>) {
                        CHECK(ledger.pinned_slots.count(op.pin.dst.slot_id) == 0);
                        ledger.pinned_slots[op.pin.dst.slot_id] = op.pin.serial;
                        ledger.order_log.push_back("PIN:" + std::to_string(op.pin.dst.slot_id));
                        pending_pins.push_back(op);
                    } else if constexpr (std::is_same_v<O, StartSave>) {
                        CHECK(ledger.saving_slots.count(op.key.slot_id) == 0);
                        ledger.saving_slots[op.key.slot_id] = op.key;
                        ledger.order_log.push_back("START_SAVE:" + std::to_string(op.key.slot_id));
                        pending_saves.push_back(op);
                    } else if constexpr (std::is_same_v<O, StartRestoreEntry>) {
                        ledger.order_log.push_back("START_RESTORE:" + std::to_string(op.load.dst.slot_id));
                        pending_restores.push_back(op);
                    } else if constexpr (std::is_same_v<O, StartRestoreParentFork>) {
                        ledger.order_log.push_back("START_FORK_RESTORE:" + std::to_string(op.load.dst.slot_id));
                        pending_fork_restores.push_back(op);
                    } else if constexpr (std::is_same_v<O, ReleaseSlot>) {
                        // A closing slot must never emit a second ReleaseSlot.
                        CHECK(ledger.retiring_slots.count(op.release.dst.slot_id) == 0);
                        ledger.retiring_slots[op.release.dst.slot_id] = op.release;
                        ledger.release_slot_count++;
                        ledger.order_log.push_back("RELEASE_SLOT:" + std::to_string(op.release.dst.slot_id));
                        pending_releases.push_back(op);
                    } else if constexpr (std::is_same_v<O, CloseEpoch>) {
                        ledger.order_log.push_back("CLOSE_EPOCH:" + std::to_string(op.epoch));
                        pending_closes.push_back(op);
                    } else if constexpr (std::is_same_v<O, StartRestoreLivePrefix> || std::is_same_v<O, ForgetEntry>) {
                    }
                }, eff.op);
            } else if constexpr (std::is_same_v<T, Judge>) {
                ledger.judge_count++;
                ledger.order_log.push_back("JUDGE:" + std::to_string(eff.turn.step));
                pending_judges.push_back(eff);
            } else if constexpr (std::is_same_v<T, ReleaseRead>) {
                ledger.on_release_read(eff.reader);
            } else if constexpr (std::is_same_v<T, Supply>) {
                ledger.supply_count++;
                ledger.order_log.push_back("SUPPLY:" + std::to_string(eff.turn.step));
                pending_supplies.push_back(eff);
            } else if constexpr (std::is_same_v<T, Resolve>) {
                ledger.resolve_count++;
                ledger.order_log.push_back("RESOLVE:" + std::to_string(eff.turn.step));
                pending_resolves.push_back(eff);
            } else if constexpr (std::is_same_v<T, Emit>) {
                ledger.on_emit(eff, arena);
            } else if constexpr (std::is_same_v<T, TrySubmit>) {
                CHECK(false && "TrySubmit must not travel through non-submit outbox");
            }
        }, cmd.effect);
        return true;
    }

    void complete_pin(ReactiveStepLoop & loop, size_t idx) {
        CHECK(idx < pending_pins.size());
        PinSnapshot pin = pending_pins[idx];
        pending_pins.erase(pending_pins.begin() + static_cast<ptrdiff_t>(idx));
        ledger.pinned_slots.erase(pin.pin.dst.slot_id);
        Save key{ pin.pin.dst.context_epoch, pin.pin.dst.slot_id, ledger.next_save_gen++ };
        loop.post(SaveSnapshotPinned{ pin.pin, pin.view_rev, key });
    }

    void complete_save(ReactiveStepLoop & loop, size_t idx) {
        CHECK(idx < pending_saves.size());
        StartSave ss = pending_saves[idx];
        pending_saves.erase(pending_saves.begin() + static_cast<ptrdiff_t>(idx));
        ledger.saving_slots.erase(ss.key.slot_id);
        CacheEntry ce;
        ce.key        = EntryKey{ ledger.next_entry_id++, 1 };
        ce.image.rev  = 1;
        ce.bytes      = 4096;
        ledger.order_log.push_back("SAVE_COMPLETE:" + std::to_string(ss.key.slot_id));
        loop.post(SaveComplete{ ss.key, ce });
    }

    void fail_save(ReactiveStepLoop & loop, size_t idx, RefusalKind why, bool source_valid) {
        CHECK(idx < pending_saves.size());
        StartSave ss = pending_saves[idx];
        pending_saves.erase(pending_saves.begin() + static_cast<ptrdiff_t>(idx));
        ledger.saving_slots.erase(ss.key.slot_id);
        CommittedView cv;
        cv.rev = 1;
        cv.evaluated = 1000;
        loop.post(SaveFailed{ ss.key, why, source_valid, cv });
    }

    void complete_release(ReactiveStepLoop & loop, size_t idx, bool keep_resident = false) {
        CHECK(idx < pending_releases.size());
        ReleaseSlot rs = pending_releases[idx];
        pending_releases.erase(pending_releases.begin() + static_cast<ptrdiff_t>(idx));
        ledger.retiring_slots.erase(rs.release.dst.slot_id);
        Slot fresh = rs.release.dst;
        fresh.lease_gen = ++ledger.slot_lease_gen[fresh.slot_id];
        CommittedView cv;
        cv.rev = rs.certified_rev + 1;
        cv.evaluated = keep_resident ? 64 : 0;
        ledger.order_log.push_back("SLOT_RELEASED:" + std::to_string(fresh.slot_id));
        if (rs.why == CloseCause::cancel) {
            loop.post(SlotCancelled{ ReleasedAck{ rs.release, fresh, cv } });
        } else {
            loop.post(SlotReleased{ ReleasedAck{ rs.release, fresh, cv } });
        }
    }

    void deny_submit(ReactiveStepLoop & loop, Refusal why, Values<StepFailed> failed = {}) {
        CHECK(!pending_submits.empty());
        TrySubmit ts = pending_submits.front();
        pending_submits.pop_front();
        const auto * first = std::get_if<First>(&ts.one);
        CHECK(first != nullptr);
        ledger.turn_live = false;
        loop.post(Denied{ first->intent.turn, why, failed });
    }

    StepId issue_front_submit(ReactiveStepLoop & loop, Turn & out_turn, std::vector<StepMember> * out_members = nullptr) {
        CHECK(!pending_submits.empty());
        TrySubmit ts = pending_submits.front();
        pending_submits.pop_front();
        if (const auto * first = std::get_if<First>(&ts.one)) {
            out_turn = first->intent.turn;
            if (out_members) {
                const auto * ms = loop.arena().get(first->intent.members);
                CHECK(ms != nullptr);
                *out_members = *ms;
            }
        } else {
            const auto & next = std::get<Next>(ts.one);
            out_turn = next.ready.owner;
        }
        StepId sid{ out_turn.epoch, ledger.next_step_gen++ };
        loop.post(Issued{ out_turn, sid });
        return sid;
    }

    Read publish_products(
            ReactiveStepLoop & loop,
            Turn turn,
            StepId sid,
            HostKind kind,
            const std::vector<StepMember> & members,
            u32 n_real_draft = 0) {
        Read r{ sid, ledger.next_read_grant++ };
        ledger.on_products_read(r);
        std::vector<RowMap> maps;
        maps.reserve(members.size());
        for (u32 i = 0; i < static_cast<u32>(members.size()); ++i) {
            maps.push_back(RowMap{
                turn, sid, members[i].slot, members[i].request, 1, i, 1u + n_real_draft, n_real_draft, 0, kind
            });
        }
        loop.post(Products{ turn, sid, HostRows{ kind, r }, loop.arena().put_row_maps(std::move(maps)) });
        return r;
    }

    void complete_retire(ReactiveStepLoop & loop, Turn turn, std::vector<MemberEnd> ends, std::optional<Fault> fault = std::nullopt) {
        CHECK(ledger.turn_live);
        ledger.turn_live = false;
        loop.post(Retired{ turn, loop.arena().put_member_ends(std::move(ends)), fault });
    }
};

//
// Schedule 1: 23-request burst while victim slots V and W are saving async.
//
void test_schedule_1_burst_23_during_victim_saves() {
    std::printf("[Schedule 1] 23-request burst during async victim saves...\n");

    StepLoopConfig cfg;
    cfg.lookahead_depth       = 0;
    cfg.max_events_per_tick   = 64;
    cfg.preserve_idle_victims = true;

    ReactiveStepLoop loop(cfg);
    ShadowLedger ledger;
    ledger.init_slots(23);
    ManualPort port(ledger);

    // Slot 0 (F): empty free slot.
    // Slot 1 (V): unsaved resident, cost 100.
    // Slot 2 (W): unsaved resident, cost 50 (cheaper than V).
    // Slots 3..22: unsaved residents, costs 200..390.
    std::vector<SlotInit> inits;
    for (i32 i = 0; i < 23; ++i) {
        SlotInit si;
        si.key = Slot{ 1, i, 1 };
        si.committed.rev = 1;
        if (i == 0) {
            si.has_resident = false;
            si.victim_cost  = 0;
        } else if (i == 1) {
            si.has_resident    = true;
            si.resident_tokens = 2000;
            si.committed.evaluated = 2000;
            si.victim_cost     = 100;
        } else if (i == 2) {
            si.has_resident    = true;
            si.resident_tokens = 1500;
            si.committed.evaluated = 1500;
            si.victim_cost     = 50;
        } else {
            si.has_resident    = true;
            si.resident_tokens = 1000;
            si.committed.evaluated = 1000;
            si.victim_cost     = static_cast<u64>(200 + i * 10);
        }
        inits.push_back(si);
    }
    loop.init_epoch_with_slots(1, std::move(inits), /*max_saves=*/2, /*save_bytes_budget=*/1ull << 30);

    // Enqueue 23 burst requests before tick 1.
    // R1 prefers victim V (slot 1) -> must pin V and park on V without taking free slot F!
    Arrive r1;
    r1.request              = 1;
    r1.arrival_seq          = 1;
    r1.prefer_victim_prefix = true;
    r1.preferred_slot       = 1;
    r1.max_predict          = 1;
    loop.post(r1);

    // R2 is unnamed eligible -> must admit to F (slot 0) and submit on Tick 1!
    Arrive r2;
    r2.request     = 2;
    r2.arrival_seq = 2;
    r2.max_predict = 1;
    loop.post(r2);

    // R3 is unnamed -> must start pinning cheapest remaining victim W (slot 2).
    Arrive r3;
    r3.request     = 3;
    r3.arrival_seq = 3;
    r3.max_predict = 1;
    loop.post(r3);

    // R4 is a parent needing 3 seats (1 + 2 children) -> must hold ZERO partial slots while waiting.
    Arrive r4;
    r4.request     = 4;
    r4.arrival_seq = 4;
    r4.n_children  = 2;
    r4.max_predict = 1;
    loop.post(r4);

    // R5..R23 unnamed burst.
    for (u64 id = 5; id <= 23; ++id) {
        Arrive r;
        r.request     = id;
        r.arrival_seq = id;
        r.max_predict = 1;
        loop.post(r);
    }

    // Tick 1: poll -> reduce -> admit -> dispatch -> submit at most ONE step.
    (void) loop.tick(port, 1000);

    // Invariant 1: R2 admitted to F (slot 0) and submitted IMMEDIATELY on Tick 1 while V and W pin/save.
    CHECK(port.pending_submits.size() == 1);
    const auto * first = std::get_if<First>(&port.pending_submits.front().one);
    CHECK(first != nullptr);
    const auto * members = loop.arena().get(first->intent.members);
    CHECK(members != nullptr && members->size() == 1);
    CHECK((*members)[0].slot.slot_id == 0);
    CHECK((*members)[0].request == 2);

    // Invariant 2: Exactly 2 save credits used (V=slot 1, W=slot 2), never 23 workers.
    CHECK(loop.state().lane.saves_in_flight == 2);
    CHECK(port.pending_pins.size() == 2);
    CHECK(port.pending_pins[0].pin.dst.slot_id == 1); // V
    CHECK(port.pending_pins[1].pin.dst.slot_id == 2); // W

    // Invariant 3: R1 still queued on V (did not take F); R4 holds zero partial child slots.
    CHECK(loop.state().find_request(1)->phase == RequestPhase::queued);
    CHECK(loop.state().find_request(4)->phase == RequestPhase::queued);
    CHECK(loop.state().find_request(4)->child_slots.empty());

    // Complete pins for V and W -> both enter Saving.
    port.complete_pin(loop, 0); // V
    port.complete_pin(loop, 0); // W
    (void) loop.tick(port, 1001);
    CHECK(port.pending_saves.size() == 2);
    CHECK(loop.state().find_slot_by_id(1)->phase == SlotPhase::saving);
    CHECK(loop.state().find_slot_by_id(2)->phase == SlotPhase::saving);

    // Finish R2's foreground step on F while V and W are still saving.
    Turn t1;
    std::vector<StepMember> m1;
    StepId sid1 = port.issue_front_submit(loop, t1, &m1);
    Read rd1 = port.publish_products(loop, t1, sid1, HostKind::full_logits, m1);
    (void) loop.tick(port, 1002);
    CHECK(port.pending_judges.size() == 1);
    {
        Judge j = port.pending_judges.front();
        port.pending_judges.pop_front();
        Verdict v;
        v.member = MemberTag{ m1[0].slot, m1[0].request, t1.step, m1[0].view_rev, m1[0].request_rev };
        v.n_accepted_total = 1;
        v.hit_eog = true;
        loop.post(Judged{ j.turn, j.from, j.access, loop.arena().put_verdicts({ v }) });
    }
    (void) loop.tick(port, 1003);
    CHECK(ledger.released_read_grants.count(rd1.grant) == 1);
    CHECK(port.pending_resolves.size() == 1);
    port.pending_resolves.pop_front();
    {
        StepAccepted sa;
        sa.member = MemberTag{ m1[0].slot, m1[0].request, t1.step, m1[0].view_rev, m1[0].request_rev };
        sa.after.rev = 2;
        sa.terminal = true;
        port.complete_retire(loop, t1, { sa });
    }
    (void) loop.tick(port, 1004);
    CHECK(port.pending_releases.size() == 1);
    port.complete_release(loop, 0);
    (void) loop.tick(port, 1005);
    // R3 immediately takes newly freed F (slot 0) without waiting for V or W!
    CHECK(loop.state().find_request(3)->phase == RequestPhase::bound);
    CHECK(loop.state().find_request(3)->bound_slot.slot_id == 0);

    // Out-of-order save completion: W (idx 1, slot 2) finishes BEFORE V (idx 0, slot 1)!
    port.complete_save(loop, 1); // W finishes first
    (void) loop.tick(port, 1006);
    CHECK(loop.state().catalog.size() == 1); // Only W published
    CHECK(loop.state().find_slot_by_id(1)->phase == SlotPhase::saving); // V still saving
    CHECK(loop.state().find_request(1)->phase == RequestPhase::queued); // R1 still waits on V!
    // Freed save credit immediately pins next cheapest victim (slot 3), not V again.
    CHECK(loop.state().lane.saves_in_flight == 2);
    CHECK(port.pending_pins.size() == 1);
    CHECK(port.pending_pins[0].pin.dst.slot_id == 3);

    // Test SaveFailed refusal on slot 3 -> must NOT loop infinitely retrying save on slot 3.
    port.complete_pin(loop, 0);
    (void) loop.tick(port, 1007);
    CHECK(port.pending_saves.size() == 2); // V + slot 3
    port.fail_save(loop, 1, RefusalKind::no_space, /*source_valid=*/true);
    (void) loop.tick(port, 1008);
    CHECK(loop.state().stats.saves_failed == 1);
    CHECK(!loop.state().refusals.empty());

    // Now test idle-reactor wakeup without any new HTTP request when V finally finishes saving.
    // Cancel remaining non-R1 queued/bound work except R1 so only V's save is pending.
    for (u64 id = 3; id <= 23; ++id) {
        ledger.note_cancel(id);
        loop.post(Cancel{ id });
    }
    (void) loop.tick(port, 1009);
    // Drain active step/releases/pins until only V's save remains in flight.
    while (!port.pending_submits.empty()) {
        Turn td;
        std::vector<StepMember> md;
        (void) port.issue_front_submit(loop, td, &md);
        std::vector<MemberEnd> ends;
        for (const auto & m : md) {
            ends.emplace_back(Dropped{ MemberTag{ m.slot, m.request, td.step, m.view_rev, m.request_rev } });
        }
        port.complete_retire(loop, td, std::move(ends));
        (void) loop.tick(port, 1010);
    }
    while (!port.pending_pins.empty()) {
        port.complete_pin(loop, 0);
        (void) loop.tick(port, 1011);
    }
    // Fail any non-V save so only V remains saving.
    while (port.pending_saves.size() > 1) {
        port.fail_save(loop, 1, RefusalKind::no_space, true);
        (void) loop.tick(port, 1012);
    }
    while (!port.pending_releases.empty()) {
        port.complete_release(loop, 0);
        (void) loop.tick(port, 1013);
    }

    // Reactor must now report parked_idle (zero runnable CPU work, only V saving).
    TickOutcome idle_out = loop.tick(port, 1014);
    CHECK(idle_out == TickOutcome::parked_idle);
    CHECK(loop.state().find_request(1)->phase == RequestPhase::queued);
    CHECK(port.pending_saves.size() == 1 && port.pending_saves[0].key.slot_id == 1);

    // Complete V from another thread while reactor parks -> proves wakeup with zero HTTP traffic!
    StartSave v_save = port.pending_saves.front();
    port.pending_saves.pop_front();
    ledger.saving_slots.erase(v_save.key.slot_id);
    std::atomic<bool> woke{ false };
    std::thread completer([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CacheEntry ce;
        ce.key = EntryKey{ 99, 1 };
        ce.image.rev = 1;
        ce.bytes = 8192;
        loop.post(SaveComplete{ v_save.key, ce });
    });
    woke = loop.park_if_unchanged(2000);
    completer.join();
    CHECK(woke.load());

    // Next tick admits R1 onto V and submits it immediately!
    (void) loop.tick(port, 1020);
    CHECK(loop.state().find_request(1)->phase == RequestPhase::bound);
    CHECK(loop.state().find_request(1)->bound_slot.slot_id == 1);
    CHECK(port.pending_submits.size() == 1);
    CHECK(loop.state().active_reads.empty());
    CHECK(ledger.live_read_grants.empty());
    std::printf("  PASS\n");
}

//
// Schedule 2: DSpark partial acceptance + grammar + stop string + N+1 candidate + checkpoint replay.
//
void test_schedule_2_dspark_partial_accept_replay_and_lookahead() {
    std::printf("[Schedule 2] DSpark partial accept, grammar, stop string, replay, N+1 candidate...\n");

    StepLoopConfig cfg;
    cfg.lookahead_depth       = 1; // Enable depth-1 CPU-only candidate template.
    cfg.preserve_idle_victims = false;

    ReactiveStepLoop loop(cfg);
    ShadowLedger ledger;
    ledger.init_slots(4);
    ManualPort port(ledger);
    loop.init_epoch(1, 4);

    // Subcase 2A: Slot A (req 10) with grammar + stop string; checkpoint replay required.
    Arrive reqA;
    reqA.request          = 10;
    reqA.arrival_seq      = 1;
    reqA.named_slot       = 0;
    reqA.has_grammar      = true;
    reqA.has_stop_strings = true;
    reqA.max_predict      = 16;
    loop.post(reqA);

    // Tick 1: Admit A -> submit Turn N (slot 0) with full_logits (grammar forbids compact_verify!).
    (void) loop.tick(port, 2000);
    CHECK(port.pending_submits.size() == 1);
    Turn turnN;
    std::vector<StepMember> memN;
    {
        const auto & f = std::get<First>(port.pending_submits.front().one);
        const auto * ms = loop.arena().get(f.intent.members);
        CHECK(ms != nullptr && ms->size() == 1);
        CHECK((*ms)[0].host_kind == HostKind::full_logits);
    }
    StepId stepN = port.issue_front_submit(loop, turnN, &memN);

    // While Turn N runs on GPU, Slot B (req 20) arrives!
    Arrive reqB;
    reqB.request     = 20;
    reqB.arrival_seq = 2;
    reqB.named_slot  = 1;
    reqB.max_predict = 16;
    loop.post(reqB);

    // Tick 2: Reduces Issued(N) + Arrive(B), binds B to slot 1 (Ready), prepares CPU-only N+1 Candidate!
    (void) loop.tick(port, 2001);
    CHECK(loop.state().candidate.has_value());
    CHECK(loop.state().candidate->members.size() == 2);
    CHECK(loop.state().stats.candidate_prepares == 1);
    // Candidate holds zero device/GPU submits (still only 1 active turn).
    CHECK(port.pending_submits.empty());

    // Turn N produces 4 verify rows (anchor + 3 real drafts [a, b, c]).
    Read readN = port.publish_products(loop, turnN, stepN, HostKind::full_logits, memN, /*n_real_draft=*/3);
    (void) loop.tick(port, 2002);
    CHECK(port.pending_judges.size() == 1);

    // Host verifier returns partial acceptance [a, x] (1 draft matched, 2 rolled back) requiring checkpoint replay!
    {
        Judge j = port.pending_judges.front();
        port.pending_judges.pop_front();
        Verdict v;
        v.member                     = MemberTag{ memN[0].slot, 10, turnN.step, memN[0].view_rev, memN[0].request_rev };
        v.n_matched_draft            = 1;
        v.n_accepted_total           = 2;
        v.n_rollback_rows            = 2;
        v.correction_or_bonus        = 42; // x
        v.grammar_activated          = true;
        v.requires_checkpoint_replay = true;
        v.logical_cut                = 1;
        v.replay_tokens              = loop.arena().put_i32({ 11, 42 }); // [a, x]
        loop.post(Judged{ j.turn, j.from, j.access, loop.arena().put_verdicts({ v }) });
    }

    (void) loop.tick(port, 2003);

    // Invariant: Read grant released IMMEDIATELY (not held across replay); ZERO provisional frames emitted!
    CHECK(ledger.live_read_grants.empty());
    CHECK(ledger.released_read_grants.count(readN.grant) == 1);
    CHECK(ledger.emits.empty());
    CHECK(loop.state().find_request(10)->tokens_generated == 0);
    CHECK(loop.state().stats.replays_triggered == 1);
    CHECK(port.pending_resolves.size() == 1);
    {
        const auto * arows = loop.arena().get(port.pending_resolves.front().members);
        CHECK(arows != nullptr && arows->size() == 1);
        CHECK((*arows)[0].action == ApplyKind::restore_for_replay);
    }
    port.pending_resolves.pop_front();

    // Executor restores checkpoint and posts ReplayRequired inside Retired(N).
    {
        ReplayRequired rr;
        rr.member          = MemberTag{ memN[0].slot, 10, turnN.step, memN[0].view_rev, memN[0].request_rev };
        rr.restored.rev    = memN[0].view_rev; // Certified pre-verify base view
        rr.replay          = loop.arena().put_i32({ 11, 42 });
        rr.spec_round      = 1;
        port.complete_retire(loop, turnN, { rr });
    }

    // Tick 4: Retired(N) revalidates N+1 candidate (rejects A's AfterCommit, keeps B!) and submits fresh Turn N+1.
    (void) loop.tick(port, 2004);
    CHECK(loop.state().stats.candidate_invalidations >= 1);
    CHECK(loop.state().stats.candidate_survivals >= 1);
    CHECK(loop.state().find_slot_by_id(1)->key.lease_gen == 1); // B's slot generation untouched!
    CHECK(port.pending_submits.size() == 1);

    // Definitive Turn N+1 includes A (marked is_replay=true) and surviving B!
    Turn turnN1;
    std::vector<StepMember> memN1;
    StepId stepN1 = port.issue_front_submit(loop, turnN1, &memN1);
    CHECK(turnN1.step != turnN.step);
    CHECK(stepN1.generation != stepN.generation);
    CHECK(memN1.size() == 2);
    CHECK(memN1[0].request == 10 && memN1[0].is_replay);
    CHECK(memN1[1].request == 20 && !memN1[1].is_replay);

    Read readN1 = port.publish_products(loop, turnN1, stepN1, HostKind::full_logits, memN1, 0);
    (void) loop.tick(port, 2005);
    CHECK(port.pending_judges.size() == 1);
    {
        Judge j = port.pending_judges.front();
        port.pending_judges.pop_front();
        // Definitive pass: stop string spanning a+x triggers stop; only stripped accepted prefix emitted ONCE!
        Frame fA{ 10, 1, 1, 11, true, RequestEnd::stopped, loop.arena().put_i32({ 11 }) };
        Verdict vA;
        vA.member             = MemberTag{ memN1[0].slot, 10, turnN1.step, memN1[0].view_rev, memN1[0].request_rev };
        vA.n_matched_draft    = 1;
        vA.n_accepted_total   = 2;
        vA.hit_stop           = true;
        vA.deliverable_frames = loop.arena().put_frames({ fA }).range;

        Frame fB{ 20, 1, 1, 77, false, RequestEnd::finished, loop.arena().put_i32({ 77 }) };
        Verdict vB;
        vB.member             = MemberTag{ memN1[1].slot, 20, turnN1.step, memN1[1].view_rev, memN1[1].request_rev };
        vB.n_accepted_total   = 1;
        vB.deliverable_frames = loop.arena().put_frames({ fB }).range;

        loop.post(Judged{ j.turn, j.from, j.access, loop.arena().put_verdicts({ vA, vB }) });
    }
    (void) loop.tick(port, 2006);
    CHECK(ledger.released_read_grants.count(readN1.grant) == 1);
    CHECK(ledger.emits.size() == 2); // Exactly one validated emit for A and one for B.
    CHECK(ledger.emits[0].request == 10 && ledger.emits[0].frames.size() == 1 && ledger.emits[0].frames[0].is_final);
    CHECK(ledger.emits[1].request == 20 && ledger.emits[1].frames.size() == 1 && !ledger.emits[1].frames[0].is_final);
    CHECK(port.pending_resolves.size() == 1);
    {
        const auto * arows = loop.arena().get(port.pending_resolves.front().members);
        CHECK(arows != nullptr && arows->size() == 2);
        CHECK((*arows)[0].action == ApplyKind::stop_trim);
        CHECK((*arows)[1].action == ApplyKind::keep);
    }
    port.pending_resolves.pop_front();

    // Retire N+1 -> A retires & releases slot 0 (never submitted again); B continues to N+2!
    StepAccepted saA;
    saA.member          = MemberTag{ memN1[0].slot, 10, turnN1.step, memN1[0].view_rev, memN1[0].request_rev };
    saA.after.rev       = memN1[0].view_rev + 1;
    saA.terminal        = true;
    saA.terminal_reason = RequestEnd::stopped;
    StepAccepted saB;
    saB.member    = MemberTag{ memN1[1].slot, 20, turnN1.step, memN1[1].view_rev, memN1[1].request_rev };
    saB.after.rev = memN1[1].view_rev + 1;
    saB.terminal  = false;
    port.complete_retire(loop, turnN1, { saA, saB });

    (void) loop.tick(port, 2007);
    CHECK(loop.state().find_request(10)->phase == RequestPhase::terminal);
    CHECK(loop.state().find_slot_by_id(0)->phase == SlotPhase::retiring);
    CHECK(port.pending_releases.size() == 1 && port.pending_releases[0].release.dst.slot_id == 0);
    // B alone is submitted in Turn N+2 (A never re-submitted!).
    CHECK(port.pending_submits.size() == 1);
    {
        const auto & f = std::get<First>(port.pending_submits.front().one);
        const auto * ms = loop.arena().get(f.intent.members);
        CHECK(ms != nullptr && ms->size() == 1 && (*ms)[0].request == 20);
    }
    std::printf("  PASS\n");
}

//
// Schedule 3: Client HTTP cancel/disconnect races (mid-queue, mid-step, mid-judge, mid-save, mid-restore, stale gen).
//
void test_schedule_3_cancel_disconnect_races() {
    std::printf("[Schedule 3] Cancel/disconnect races across step, read, save, restore, stale gen...\n");

    StepLoopConfig cfg;
    cfg.lookahead_depth       = 1;
    cfg.preserve_idle_victims = true;

    ReactiveStepLoop loop(cfg);
    ShadowLedger ledger;
    ledger.init_slots(4);
    ManualPort port(ledger);

    // Slot 0 & 1: empty; Slot 2: unsaved victim V; Slot 3: empty (for restore test).
    std::vector<SlotInit> inits;
    for (i32 i = 0; i < 4; ++i) {
        SlotInit si;
        si.key = Slot{ 1, i, 1 };
        si.committed.rev = 1;
        if (i == 2) {
            si.has_resident        = true;
            si.committed.evaluated = 500;
            si.resident_tokens     = 500;
            si.victim_cost         = 100;
        }
        inits.push_back(si);
    }
    loop.init_epoch_with_slots(1, std::move(inits), 2, 1ull << 30);

    // 3A: Mixed batch [A=req1 on slot 0, B=req2 on slot 1]; req3 triggers victim save on slot 2; req4 restores slot 3.
    Arrive rA; rA.request = 1; rA.arrival_seq = 1; rA.named_slot = 0; rA.max_predict = 10;
    Arrive rB; rB.request = 2; rB.arrival_seq = 2; rB.named_slot = 1; rB.max_predict = 10;
    Arrive rV; rV.request = 3; rV.arrival_seq = 3; rV.prefer_victim_prefix = true; rV.preferred_slot = 2;
    Arrive rR; rR.request = 4; rR.arrival_seq = 4; rR.named_slot = 3; rR.has_restore_entry = true; rR.restore_entry = EntryKey{ 55, 1 };
    loop.post(rA);
    loop.post(rB);
    loop.post(rV);
    loop.post(rR);

    (void) loop.tick(port, 3000);
    CHECK(port.pending_submits.size() == 1);
    CHECK(port.pending_pins.size() == 1 && port.pending_pins[0].pin.dst.slot_id == 2);
    CHECK(port.pending_restores.size() == 1 && port.pending_restores[0].load.dst.slot_id == 3);

    // Advance V to Saving, and advance mixed batch [A, B] to Judging (open read grant!).
    port.complete_pin(loop, 0);
    Turn turnAB;
    std::vector<StepMember> memAB;
    StepId stepAB = port.issue_front_submit(loop, turnAB, &memAB);
    CHECK(memAB.size() == 2);
    Read rdAB = port.publish_products(loop, turnAB, stepAB, HostKind::full_logits, memAB);
    (void) loop.tick(port, 3001);
    CHECK(port.pending_saves.size() == 1);
    CHECK(port.pending_judges.size() == 1);

    // Now cancel A (mid-judge), cancel rV (mid-save), and cancel rR (mid-restore) simultaneously!
    ledger.note_cancel(1);
    ledger.note_cancel(3);
    ledger.note_cancel(4);
    loop.post(Cancel{ 1 });
    loop.post(Cancel{ 1 }); // Duplicate cancel must be a safe no-op!
    loop.post(Cancel{ 3 });
    loop.post(Cancel{ 4 });
    (void) loop.tick(port, 3002);

    // Invariant 3A: rV is terminal, but victim V's save continues uninterrupted!
    CHECK(loop.state().find_request(3)->phase == RequestPhase::terminal);
    CHECK(loop.state().find_slot_by_id(2)->phase == SlotPhase::saving);
    // Invariant 3D: slot 3 (restoring) entered Retiring with ONE ReleaseSlot(cancel).
    CHECK(loop.state().find_slot_by_id(3)->phase == SlotPhase::retiring);
    CHECK(port.pending_releases.size() == 1 && port.pending_releases[0].release.dst.slot_id == 3);

    // Late RestoreComplete arrives for cancelled slot 3 -> must be suppressed (stays Retiring, zero 2nd release)!
    {
        StartRestoreEntry re = port.pending_restores.front();
        port.pending_restores.pop_front();
        CommittedView cv; cv.rev = 2; cv.evaluated = 100;
        loop.post(RestoreComplete{ re.load, cv });
    }
    // Victim V's save finishes -> publishes entry normally, repays credit once, never wakes cancelled rV!
    port.complete_save(loop, 0);
    // Worker finishes judging mixed batch [A, B] (A was cancelled mid-judge!).
    {
        Judge j = port.pending_judges.front();
        port.pending_judges.pop_front();
        Frame fA{ 1, 1, 1, 99, false, RequestEnd::finished, loop.arena().put_i32({ 99 }) };
        Verdict vA;
        vA.member             = MemberTag{ memAB[0].slot, 1, turnAB.step, memAB[0].view_rev, memAB[0].request_rev };
        vA.n_accepted_total   = 1;
        vA.deliverable_frames = loop.arena().put_frames({ fA }).range;

        Frame fB{ 2, 1, 1, 88, false, RequestEnd::finished, loop.arena().put_i32({ 88 }) };
        Verdict vB;
        vB.member             = MemberTag{ memAB[1].slot, 2, turnAB.step, memAB[1].view_rev, memAB[1].request_rev };
        vB.n_accepted_total   = 1;
        vB.deliverable_frames = loop.arena().put_frames({ fB }).range;

        loop.post(Judged{ j.turn, j.from, j.access, loop.arena().put_verdicts({ vA, vB }) });
    }

    (void) loop.tick(port, 3003);

    // Verify all cancel invariants!
    CHECK(loop.state().find_slot_by_id(3)->phase == SlotPhase::retiring); // Still waiting for SlotCancelled!
    CHECK(loop.state().catalog.size() == 1);                              // V's save still published!
    CHECK(loop.state().lane.saves_in_flight == 0);                        // Save credit repaid once!
    CHECK(loop.state().find_request(3)->phase == RequestPhase::terminal); // Cancelled rV never revived!
    CHECK(ledger.live_read_grants.empty());                               // rdAB released ONCE!
    CHECK(ledger.released_read_grants.count(rdAB.grant) == 1);
    CHECK(ledger.emits.size() == 1 && ledger.emits[0].request == 2);      // ONLY B emitted; A suppressed!
    CHECK(port.pending_resolves.size() == 1);
    {
        const auto * arows = loop.arena().get(port.pending_resolves.front().members);
        CHECK(arows != nullptr && arows->size() == 2);
        CHECK((*arows)[0].action == ApplyKind::cancel_trim);
        CHECK((*arows)[1].action == ApplyKind::keep);
    }
    port.pending_resolves.pop_front();

    // Retire [A, B]: A gets Dropped -> emits ONE ReleaseSlot(cancel); B continues normally!
    Dropped dropA{ MemberTag{ memAB[0].slot, 1, turnAB.step, memAB[0].view_rev, memAB[0].request_rev } };
    StepAccepted accB;
    accB.member    = MemberTag{ memAB[1].slot, 2, turnAB.step, memAB[1].view_rev, memAB[1].request_rev };
    accB.after.rev = memAB[1].view_rev + 1;
    port.complete_retire(loop, turnAB, { dropA, accB });
    (void) loop.tick(port, 3004);

    // Slot 0 cannot be reassigned until SlotCancelled returns fresh lease_gen = 2!
    Arrive rC; rC.request = 5; rC.arrival_seq = 5; rC.named_slot = 0; rC.max_predict = 10;
    loop.post(rC);
    (void) loop.tick(port, 3005);
    CHECK(loop.state().find_request(5)->phase == RequestPhase::queued); // Blocked until physical SlotCancelled!

    // Drain releases for slot 3 and slot 0 -> fresh lease_gen = 2 -> rC admits to slot 0!
    while (!port.pending_releases.empty()) {
        port.complete_release(loop, 0);
    }
    (void) loop.tick(port, 3006);
    CHECK(loop.state().find_request(5)->phase == RequestPhase::bound);
    CHECK(loop.state().find_slot_by_id(0)->key.lease_gen == 2);

    // Stale late completion for old lease_gen=1 on slot 0 -> must NOT mutate new tenant rC or leak read grant!
    {
        Slot stale_slot{ 1, 0, 1 };
        Read stale_read{ StepId{ 1, 999 }, ledger.next_read_grant++ };
        ledger.on_products_read(stale_read);
        loop.post(Products{ Turn{ 1, 1 }, StepId{ 1, 999 }, HostRows{ HostKind::full_logits, stale_read }, {} });
        loop.post(SlotCancelled{ ReleasedAck{ OpKey{ stale_slot, 999 }, Slot{ 1, 0, 99 }, {} } });
    }
    (void) loop.tick(port, 3007);
    CHECK(ledger.live_read_grants.empty()); // Stale read grant cleaned up immediately!
    CHECK(loop.state().find_slot_by_id(0)->key.lease_gen == 2);
    CHECK(loop.state().find_slot_by_id(0)->bound_request == 5);

    // 3F: Same-tick causal race: Cancel(rC) posted BEFORE Judged(rC) in the same cut -> Cancel MUST win!
    if (!port.pending_submits.empty()) {
        Turn tC;
        std::vector<StepMember> mC;
        StepId sC = port.issue_front_submit(loop, tC, &mC);
        Read rdC = port.publish_products(loop, tC, sC, HostKind::full_logits, mC);
        (void) loop.tick(port, 3008);
        CHECK(!port.pending_judges.empty());
        Judge jC = port.pending_judges.front();
        port.pending_judges.pop_front();
        // Post Cancel(5) FIRST, then Judged(5) SECOND, in the SAME tick before calling tick()!
        ledger.note_cancel(5);
        loop.post(Cancel{ 5 });
        std::vector<Verdict> vs;
        for (const auto & m : mC) {
            Frame f{ m.request, m.request_rev, 1, 55, false, RequestEnd::finished, loop.arena().put_i32({ 55 }) };
            Verdict v;
            v.member             = MemberTag{ m.slot, m.request, tC.step, m.view_rev, m.request_rev };
            v.n_accepted_total   = 1;
            v.deliverable_frames = loop.arena().put_frames({ f }).range;
            vs.push_back(v);
        }
        loop.post(Judged{ jC.turn, jC.from, jC.access, loop.arena().put_verdicts(std::move(vs)) });
        (void) loop.tick(port, 3009);
        CHECK(ledger.released_read_grants.count(rdC.grant) == 1);
        // Zero emits for req 5 because Cancel(5) preceded Judged(5) in causal Event::order!
        for (const auto & em : ledger.emits) {
            CHECK(em.request != 5);
        }
    }
    std::printf("  PASS\n");
}

//
// Schedule 4: Cold CUDA graph growth / KV pressure fallback without holding partial leases.
//
void test_schedule_4_cold_growth_and_kv_pressure() {
    std::printf("[Schedule 4] Cold graph growth, Busy watch, serial boundary, and post-issue GpuFault...\n");

    StepLoopConfig cfg;
    cfg.lookahead_depth       = 0;
    cfg.preserve_idle_victims = false;

    ReactiveStepLoop loop(cfg);
    ShadowLedger ledger;
    ledger.init_slots(3);
    ManualPort port(ledger);
    loop.init_epoch(1, 3);

    Arrive r1; r1.request = 1; r1.arrival_seq = 1; r1.named_slot = 0; r1.max_predict = 10;
    Arrive r2; r2.request = 2; r2.arrival_seq = 2; r2.named_slot = 1; r2.max_predict = 10;
    loop.post(r1);
    loop.post(r2);

    // Tick 1: Hot submit offered for [slot 0, slot 1].
    (void) loop.tick(port, 4000);
    CHECK(port.pending_submits.size() == 1);
    CHECK(std::get<First>(port.pending_submits.front().one).mode == Mode::hot);

    // 4A: Denied(Busy{Watch{domain=1, signal=3, observed=5}}) -> zero partial leases, parks until Changed > 5!
    auto watches = loop.arena().put_watches({ Watch{ 1, 3, 5 } });
    port.deny_submit(loop, Busy{ watches });
    TickOutcome out_busy = loop.tick(port, 4001);
    CHECK(out_busy == TickOutcome::parked_idle); // Does NOT busy-spin retrying hot!
    CHECK(port.pending_submits.empty());
    CHECK(loop.state().find_slot_by_id(0)->phase == SlotPhase::ready);
    CHECK(loop.state().find_slot_by_id(1)->phase == SlotPhase::ready);
    CHECK(loop.state().lane.step_permit != 0);

    // Signal advances to version 6 -> immediately retries Mode::hot on next tick!
    loop.post(Changed{ 1, 3, 6 });
    (void) loop.tick(port, 4002);
    CHECK(port.pending_submits.size() == 1);
    CHECK(std::get<First>(port.pending_submits.front().one).mode == Mode::hot);

    // 4B: Denied(Cold{Need}) while slot 2 is Retiring (simulating old reader/DMA draining)!
    Arrive r3; r3.request = 3; r3.arrival_seq = 3; r3.named_slot = 2;
    loop.post(r3);
    auto needs = loop.arena().put_needs({ Need{ 0xF, 1, 64 * 1024 * 1024, 1, false } });
    port.deny_submit(loop, Cold{ needs });
    (void) loop.tick(port, 4003);
    // Cancel r3 so slot 2 enters Retiring -> blocks serial_boundary until quiescent!
    ledger.note_cancel(3);
    loop.post(Cancel{ 3 });
    // Clear the hot attempt that might have queued if slot 2 wasn't retiring yet.
    if (!port.pending_submits.empty()) {
        // Already submitted serial_boundary because slot 2 wasn't retiring yet -> check mode!
        CHECK(std::get<First>(port.pending_submits.front().one).mode == Mode::serial_boundary);
        // Deny once more with Cold so we explicitly exercise quiescence gating with slot 2 retiring!
        port.deny_submit(loop, Cold{ needs });
    }
    TickOutcome out_wait_quiesce = loop.tick(port, 4004);
    CHECK(loop.state().find_slot_by_id(2)->phase == SlotPhase::retiring);
    CHECK(loop.state().lane.serial_boundary_requested);
    CHECK(port.pending_submits.empty());          // Must NOT submit hot OR serial while slot 2 retires!
    CHECK(out_wait_quiesce == TickOutcome::parked_idle);

    // Complete slot 2 retirement -> now quiescent -> immediately submits Mode::serial_boundary via SAME credit!
    port.complete_release(loop, 0);
    (void) loop.tick(port, 4005);
    CHECK(port.pending_submits.size() == 1);
    CHECK(std::get<First>(port.pending_submits.front().one).mode == Mode::serial_boundary);
    CHECK(loop.state().stats.serial_boundary_submits >= 1);

    // Retire serial_boundary cleanly -> serial flag clears -> next turn resumes Mode::hot!
    Turn ts;
    std::vector<StepMember> ms;
    StepId sids = port.issue_front_submit(loop, ts, &ms);
    loop.post(StepComputeComplete{ sids, true });
    (void) loop.tick(port, 4006);
    CHECK(port.pending_resolves.size() == 1);
    port.pending_resolves.pop_front();
    {
        std::vector<MemberEnd> ends;
        for (const auto & m : ms) {
            StepAccepted sa;
            sa.member    = MemberTag{ m.slot, m.request, ts.step, m.view_rev, m.request_rev };
            sa.after.rev = m.view_rev + 1;
            ends.emplace_back(sa);
        }
        port.complete_retire(loop, ts, std::move(ends));
    }
    (void) loop.tick(port, 4007);
    CHECK(!loop.state().lane.serial_boundary_requested);
    CHECK(port.pending_submits.size() == 1);
    CHECK(std::get<First>(port.pending_submits.front().one).mode == Mode::hot);

    // 4C: Failure AFTER Issued (GpuFault mid-step): must drain, never claim whole batch unchanged!
    Turn tf;
    std::vector<StepMember> mf;
    StepId sidf = port.issue_front_submit(loop, tf, &mf);
    loop.post(GpuFault{ tf, sidf, Fault{ 3, -4, 1 } });
    (void) loop.tick(port, 4008);
    CHECK(loop.state().active_turn.phase == TurnPhase::draining_fault);
    CHECK(loop.state().lane.step_permit == 0); // Lane stays closed until Retired!
    CHECK(port.pending_submits.empty());

    // Authoritative Retired: slot 0 certified unchanged (retries), slot 1 untrusted (fails & retires)!
    StepFailed sf0;
    sf0.member              = MemberTag{ mf[0].slot, mf[0].request, tf.step, mf[0].view_rev, mf[0].request_rev };
    sf0.why                 = RefusalKind::no_space;
    sf0.unchanged_certified = true;
    sf0.unchanged_rev       = mf[0].view_rev;
    StepFailed sf1;
    sf1.member              = MemberTag{ mf[1].slot, mf[1].request, tf.step, mf[1].view_rev, mf[1].request_rev };
    sf1.why                 = RefusalKind::io_error;
    sf1.unchanged_certified = false;
    port.complete_retire(loop, tf, { sf0, sf1 }, Fault{ 3, -4, 1 });
    (void) loop.tick(port, 4009);

    CHECK(loop.state().find_slot_by_id(0)->phase == SlotPhase::ready);
    CHECK(loop.state().find_slot_by_id(1)->phase == SlotPhase::retiring);
    CHECK(loop.state().find_request(2)->phase == RequestPhase::terminal);
    CHECK(loop.state().find_request(2)->end_reason == RequestEnd::error);
    CHECK(ledger.live_read_grants.empty());
    std::printf("  PASS\n");
}

//
// Schedule 5: GLM 5.3 / MTP deferred flush / non-Inkling / serial-only models on the exact same contract.
//
void test_schedule_5_glm53_mtp_and_non_inkling() {
    std::printf("[Schedule 5] GLM 5.3 MTP deferred flush ordering, no-host prefill, serial-only backend...\n");

    StepLoopConfig cfg;
    cfg.lookahead_depth       = 0;
    cfg.preserve_idle_victims = false;

    ReactiveStepLoop loop(cfg);
    ShadowLedger ledger;
    ledger.init_slots(3);
    ManualPort port(ledger);
    loop.init_epoch(1, 3);

    // 5A: GLM 5.3 MTP deferred catch-up flush ordered strictly BEFORE stopped-slot trim/release!
    Arrive rMtp;
    rMtp.request         = 100;
    rMtp.arrival_seq     = 1;
    rMtp.named_slot      = 0;
    rMtp.capability      = CapabilityKind::mtp_deferred_flush;
    rMtp.host_kind       = HostKind::full_logits;
    rMtp.needs_mtp_flush = true;
    rMtp.max_predict     = 10;
    loop.post(rMtp);

    (void) loop.tick(port, 5000);
    CHECK(port.pending_submits.size() == 1);
    const u64 submits_first_before = loop.state().stats.submits_first;

    Turn tMtp;
    std::vector<StepMember> mMtp;
    StepId stepTgt = port.issue_front_submit(loop, tMtp, &mMtp);
    Read rdMtp = port.publish_products(loop, tMtp, stepTgt, HostKind::full_logits, mMtp, 2);
    (void) loop.tick(port, 5001);
    CHECK(port.pending_judges.size() == 1);

    // Verdict hits stop AND requires MTP deferred flush!
    {
        Judge j = port.pending_judges.front();
        port.pending_judges.pop_front();
        Frame fFinal{ 100, 1, 1, 50256, true, RequestEnd::stopped, loop.arena().put_i32({ 50256 }) };
        Verdict v;
        v.member             = MemberTag{ mMtp[0].slot, 100, tMtp.step, mMtp[0].view_rev, mMtp[0].request_rev };
        v.n_matched_draft    = 1;
        v.n_accepted_total   = 2;
        v.hit_stop           = true;
        v.requires_mtp_flush = true;
        v.deliverable_frames = loop.arena().put_frames({ fFinal }).range;
        loop.post(Judged{ j.turn, j.from, j.access, loop.arena().put_verdicts({ v }) });
    }
    (void) loop.tick(port, 5002);

    // Critical MTP invariants:
    // 1. Read grant released, final frame emitted, Supply(is_mtp_flush=true) emitted.
    // 2. Resolve(stop_trim) and ReleaseSlot MUST NOT be emitted yet!
    CHECK(ledger.released_read_grants.count(rdMtp.grant) == 1);
    CHECK(ledger.emits.size() == 1 && ledger.emits[0].request == 100);
    CHECK(port.pending_supplies.size() == 1);
    CHECK(port.pending_resolves.empty());
    CHECK(port.pending_releases.empty());
    {
        const auto * pi = loop.arena().get(port.pending_supplies.front().inputs);
        CHECK(pi != nullptr && pi->size() == 1 && (*pi)[0].is_mtp_flush);
    }
    port.pending_supplies.pop_front();

    // Antibody check: a late StepComputeComplete for stepTgt must NOT prematurely release Resolve/trim!
    loop.post(StepComputeComplete{ stepTgt, true });
    (void) loop.tick(port, 5003);
    CHECK(port.pending_resolves.empty());
    CHECK(port.pending_releases.empty());

    // Executor posts NextLeaf for MTP deferred flush -> submitted via Next on turn N's EXISTING credit!
    loop.post(NextLeaf{ Leaf{ tMtp, 1 }, stepTgt });
    (void) loop.tick(port, 5004);
    CHECK(port.pending_submits.size() == 1);
    CHECK(std::holds_alternative<Next>(port.pending_submits.front().one));
    CHECK(loop.state().stats.submits_first == submits_first_before); // Did NOT consume a second turn credit!
    CHECK(loop.state().stats.submits_next == 1);

    // Issue MTP flush leaf -> complete compute -> NOW deferred Resolve(stop_trim) is emitted!
    Turn tLeaf;
    StepId stepMtp = port.issue_front_submit(loop, tLeaf);
    CHECK(tLeaf == tMtp);
    ledger.order_log.push_back("MTP_COMPUTE_DONE:" + std::to_string(stepMtp.generation));
    loop.post(StepComputeComplete{ stepMtp, true });
    (void) loop.tick(port, 5005);

    CHECK(port.pending_resolves.size() == 1);
    CHECK(port.pending_releases.empty()); // Still waits for Retired!
    {
        const auto * arows = loop.arena().get(port.pending_resolves.front().members);
        CHECK(arows != nullptr && arows->size() == 1 && (*arows)[0].action == ApplyKind::stop_trim);
    }
    port.pending_resolves.pop_front();

    // Retire turn -> NOW ReleaseSlot is emitted!
    StepAccepted saMtp;
    saMtp.member          = MemberTag{ mMtp[0].slot, 100, tMtp.step, mMtp[0].view_rev, mMtp[0].request_rev };
    saMtp.after.rev       = mMtp[0].view_rev + 1;
    saMtp.terminal        = true;
    saMtp.terminal_reason = RequestEnd::stopped;
    port.complete_retire(loop, tMtp, { saMtp });
    (void) loop.tick(port, 5006);
    CHECK(port.pending_releases.size() == 1);
    port.complete_release(loop, 0);
    (void) loop.tick(port, 5007);

    // Assert exact causal order in order_log: MTP_COMPUTE_DONE < RESOLVE < RELEASE_SLOT < SLOT_RELEASED!
    auto pos_of = [&](const std::string & prefix) -> size_t {
        for (size_t i = 0; i < ledger.order_log.size(); ++i) {
            if (ledger.order_log[i].rfind(prefix, 0) == 0) {
                return i;
            }
        }
        return SIZE_MAX;
    };
    const size_t i_mtp_done = pos_of("MTP_COMPUTE_DONE:");
    const size_t i_resolve  = pos_of("RESOLVE:");
    const size_t i_rel_slot = pos_of("RELEASE_SLOT:");
    const size_t i_released = pos_of("SLOT_RELEASED:");
    CHECK(i_mtp_done < i_resolve && i_resolve < i_rel_slot && i_rel_slot < i_released);

    // 5B: Non-speculative no-host prefill (zero Judge, zero ReleaseRead!).
    const u64 judges_before = ledger.judge_count;
    const u64 reads_before  = loop.state().stats.reads_granted;
    Arrive rPrefill;
    rPrefill.request     = 200;
    rPrefill.arrival_seq = 2;
    rPrefill.named_slot  = 1;
    rPrefill.needs_host  = false;
    rPrefill.max_predict = 1;
    loop.post(rPrefill);
    (void) loop.tick(port, 5008);
    Turn tPre;
    std::vector<StepMember> mPre;
    StepId sidPre = port.issue_front_submit(loop, tPre, &mPre);
    loop.post(StepH2DComplete{ sidPre });
    loop.post(StepComputeComplete{ sidPre, true });
    (void) loop.tick(port, 5009);
    CHECK(ledger.judge_count == judges_before);
    CHECK(loop.state().stats.reads_granted == reads_before);
    CHECK(port.pending_resolves.size() == 1);
    port.pending_resolves.pop_front();
    {
        StepAccepted sa;
        sa.member    = MemberTag{ mPre[0].slot, 200, tPre.step, mPre[0].view_rev, mPre[0].request_rev };
        sa.after.rev = mPre[0].view_rev + 1;
        sa.terminal  = true;
        port.complete_retire(loop, tPre, { sa });
    }
    (void) loop.tick(port, 5010);
    port.complete_release(loop, 0);
    (void) loop.tick(port, 5011);

    // 5C: Serial-only / CPU-only model runs through exact same contract as Mode::serial_boundary!
    Arrive rSerial;
    rSerial.request     = 300;
    rSerial.arrival_seq = 3;
    rSerial.named_slot  = 2;
    rSerial.capability  = CapabilityKind::serial_only;
    rSerial.max_predict = 1;
    loop.post(rSerial);
    (void) loop.tick(port, 5012);
    CHECK(port.pending_submits.size() == 1);
    CHECK(std::get<First>(port.pending_submits.front().one).mode == Mode::serial_boundary);
    std::printf("  PASS\n");
}

//
// Fuzz / Property Test: 16 deterministic xorshift32 seeds exercising arbitrary interleavings + clean shutdown.
//
void test_deterministic_chaos_interleavings() {
    std::printf("[Chaos Fuzz] 16 deterministic xorshift32 seeds (zero leaks, zero deadlocks)...\n");

    for (u32 seed = 1; seed <= 16; ++seed) {
        u32 rng = seed * 0x9e3779b9u + 1u;
        auto next_u32 = [&]() -> u32 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return rng;
        };

        StepLoopConfig cfg;
        cfg.lookahead_depth       = (seed % 2); // Test both depth 0 and depth 1!
        cfg.max_events_per_tick   = 8;
        cfg.preserve_idle_victims = true;

        ReactiveStepLoop loop(cfg);
        ShadowLedger ledger;
        constexpr u32 kSlots = 6;
        ledger.init_slots(kSlots);
        ManualPort port(ledger);

        std::vector<SlotInit> inits;
        for (u32 i = 0; i < kSlots; ++i) {
            SlotInit si;
            si.key = Slot{ 1, static_cast<i32>(i), 1 };
            si.committed.rev = 1;
            si.has_resident  = (i % 2 == 1);
            si.committed.evaluated = si.has_resident ? 128 : 0;
            si.victim_cost   = si.has_resident ? (100u + i * 20u) : 0u;
            inits.push_back(si);
        }
        loop.init_epoch_with_slots(1, std::move(inits), 2, 1ull << 24);

        u64 next_req_id = 1;
        u64 clock_us    = 10000;
        u64 signal_ver  = 1;

        Turn active_turn;
        std::vector<StepMember> active_members;
        StepId active_step;
        bool step_issued = false;
        bool need_mtp_leaf = false;

        for (u32 iter = 0; iter < 256; ++iter) {
            clock_us += 100;
            const u32 roll = next_u32() % 100;

            u64 cancelled_this_iter = 0;
            if (iter < 180 && roll < 22) {
                Arrive a;
                a.request         = next_req_id++;
                a.arrival_seq     = a.request;
                a.named_slot      = (next_u32() % 5 == 0) ? static_cast<i32>(next_u32() % kSlots) : -1;
                a.max_predict     = 1 + (next_u32() % 3);
                a.needs_host      = (next_u32() % 4 != 0);
                a.needs_mtp_flush = (next_u32() % 6 == 0);
                a.capability      = (next_u32() % 7 == 0) ? CapabilityKind::serial_only : CapabilityKind::hot_full_logits;
                loop.post(a);
            } else if (iter < 190 && roll < 30 && next_req_id > 1) {
                cancelled_this_iter = 1 + (next_u32() % (next_req_id - 1));
                loop.post(Cancel{ cancelled_this_iter });
            }

            (void) loop.tick(port, clock_us);
            // Once Cancel has been reduced in tick(), no subsequent tick may ever emit for that request.
            if (cancelled_this_iter != 0) {
                const auto * req = loop.state().find_request(cancelled_this_iter);
                if (req && req->phase == RequestPhase::terminal) {
                    ledger.note_cancel(cancelled_this_iter);
                }
            }

            // Randomly progress pending async ops in arbitrary order.
            if (!port.pending_pins.empty() && (next_u32() % 2 == 0 || iter >= 180)) {
                const size_t idx = next_u32() % port.pending_pins.size();
                if (iter < 180 && next_u32() % 5 == 0) {
                    PinSnapshot pin = port.pending_pins[idx];
                    port.pending_pins.erase(port.pending_pins.begin() + static_cast<ptrdiff_t>(idx));
                    ledger.pinned_slots.erase(pin.pin.dst.slot_id);
                    CommittedView cv; cv.rev = pin.view_rev; cv.evaluated = 128;
                    loop.post(PinDenied{ pin.pin, RefusalKind::no_space, true, cv });
                } else {
                    port.complete_pin(loop, idx);
                }
            }
            if (!port.pending_saves.empty() && (next_u32() % 2 == 0 || iter >= 180)) {
                const size_t idx = next_u32() % port.pending_saves.size();
                if (iter < 180 && next_u32() % 5 == 0) {
                    port.fail_save(loop, idx, RefusalKind::io_error, true);
                } else {
                    port.complete_save(loop, idx);
                }
            }
            if (!port.pending_releases.empty() && (next_u32() % 2 == 0 || iter >= 180)) {
                port.complete_release(loop, next_u32() % port.pending_releases.size());
            }
            if (!port.pending_submits.empty()) {
                const bool is_first = std::holds_alternative<First>(port.pending_submits.front().one);
                const u32 sr = next_u32() % 10;
                if (is_first && iter < 180 && sr == 0) {
                    auto ws = loop.arena().put_watches({ Watch{ 1, 1, signal_ver } });
                    port.deny_submit(loop, Busy{ ws });
                    loop.post(Changed{ 1, 1, ++signal_ver });
                } else if (is_first && iter < 180 && sr == 1) {
                    port.deny_submit(loop, Cold{});
                } else if (is_first) {
                    active_step = port.issue_front_submit(loop, active_turn, &active_members);
                    step_issued = true;
                    need_mtp_leaf = false;
                    bool any_host = false;
                    for (const auto & m : active_members) {
                        any_host |= m.needs_host;
                    }
                    if (any_host) {
                        (void) port.publish_products(loop, active_turn, active_step, HostKind::full_logits, active_members);
                    } else {
                        loop.post(StepComputeComplete{ active_step, true });
                    }
                } else {
                    Turn tl;
                    StepId sid_leaf = port.issue_front_submit(loop, tl);
                    loop.post(StepComputeComplete{ sid_leaf, true });
                    need_mtp_leaf = false;
                }
            }
            if (!port.pending_judges.empty()) {
                Judge j = port.pending_judges.front();
                port.pending_judges.pop_front();
                std::vector<Verdict> verdicts;
                if (const auto * jobs = loop.arena().get(j.jobs)) {
                    for (const auto & job : *jobs) {
                        Verdict v;
                        v.member = job.member;
                        if (iter < 170 && next_u32() % 7 == 0) {
                            v.requires_checkpoint_replay = true;
                            v.replay_tokens = loop.arena().put_i32({ 7, 8 });
                        } else {
                            v.n_accepted_total   = 1;
                            v.hit_stop           = (next_u32() % 3 == 0 || iter >= 170);
                            v.requires_mtp_flush = (next_u32() % 5 == 0);
                            if (v.requires_mtp_flush) {
                                need_mtp_leaf = true;
                            }
                        }
                        verdicts.push_back(v);
                    }
                }
                loop.post(Judged{ j.turn, j.from, j.access, loop.arena().put_verdicts(std::move(verdicts)) });
            }
            if (!port.pending_supplies.empty()) {
                Supply s = port.pending_supplies.front();
                port.pending_supplies.pop_front();
                loop.post(NextLeaf{ Leaf{ s.turn, 1 }, s.predecessor });
            }
            if (!port.pending_resolves.empty() && step_issued) {
                Resolve res = port.pending_resolves.front();
                port.pending_resolves.pop_front();
                std::vector<MemberEnd> ends;
                if (const auto * rows = loop.arena().get(res.members)) {
                    for (const auto & ar : *rows) {
                        switch (ar.action) {
                            case ApplyKind::keep: {
                                StepAccepted sa;
                                sa.member    = ar.member;
                                sa.after.rev = ar.member.base_rev + 1;
                                ends.emplace_back(sa);
                                break;
                            }
                            case ApplyKind::stop_trim: {
                                StepAccepted sa;
                                sa.member          = ar.member;
                                sa.after.rev       = ar.member.base_rev + 1;
                                sa.terminal        = true;
                                sa.terminal_reason = RequestEnd::stopped;
                                ends.emplace_back(sa);
                                break;
                            }
                            case ApplyKind::restore_for_replay: {
                                ReplayRequired rr;
                                rr.member       = ar.member;
                                rr.restored.rev = ar.member.base_rev;
                                rr.replay       = ar.replay;
                                ends.emplace_back(rr);
                                break;
                            }
                            case ApplyKind::cancel_trim:
                                ends.emplace_back(Dropped{ ar.member });
                                break;
                            case ApplyKind::fail: {
                                StepFailed sf;
                                sf.member = ar.member;
                                sf.why    = RefusalKind::io_error;
                                ends.emplace_back(sf);
                                break;
                            }
                        }
                    }
                }
                port.complete_retire(loop, res.turn, std::move(ends));
                step_issued = false;
            }
            (void) need_mtp_leaf;
        }

        // Clean shutdown & bounded drain proof.
        loop.post(Shutdown{});
        bool closed = false;
        for (int drain = 0; drain < 128; ++drain) {
            clock_us += 100;
            TickOutcome out = loop.tick(port, clock_us);
            while (!port.pending_pins.empty())     { port.complete_pin(loop, 0); }
            while (!port.pending_saves.empty())    { port.complete_save(loop, 0); }
            while (!port.pending_releases.empty()) { port.complete_release(loop, 0); }
            while (!port.pending_submits.empty()) {
                if (std::holds_alternative<First>(port.pending_submits.front().one)) {
                    port.deny_submit(loop, Stale{});
                } else {
                    Turn tl;
                    StepId sid_leaf = port.issue_front_submit(loop, tl);
                    loop.post(StepComputeComplete{ sid_leaf, true });
                }
            }
            while (!port.pending_judges.empty()) {
                Judge j = port.pending_judges.front();
                port.pending_judges.pop_front();
                loop.post(Judged{ j.turn, j.from, j.access, loop.arena().put_verdicts({}) });
            }
            while (!port.pending_supplies.empty()) {
                Supply s = port.pending_supplies.front();
                port.pending_supplies.pop_front();
                loop.post(NextLeaf{ Leaf{ s.turn, 1 }, s.predecessor });
            }
            while (!port.pending_resolves.empty()) {
                Resolve res = port.pending_resolves.front();
                port.pending_resolves.pop_front();
                std::vector<MemberEnd> ends;
                for (const auto & m : active_members) {
                    ends.emplace_back(Dropped{ MemberTag{ m.slot, m.request, res.turn.step, m.view_rev, m.request_rev } });
                }
                port.complete_retire(loop, res.turn, std::move(ends));
            }
            while (!port.pending_closes.empty()) {
                CloseEpoch ce = port.pending_closes.front();
                port.pending_closes.pop_front();
                loop.post(EpochClosed{ ce.epoch });
            }
            if (out == TickOutcome::shutdown_done) {
                closed = true;
                break;
            }
        }

        CHECK(closed);
        CHECK(!loop.state().active_turn.active());
        CHECK(loop.state().active_reads.empty());
        CHECK(ledger.live_read_grants.empty());
        CHECK(loop.state().stats.reads_granted == loop.state().stats.reads_released);
        CHECK(loop.state().lane.saves_in_flight == 0);
        CHECK(ledger.pinned_slots.empty());
        CHECK(ledger.saving_slots.empty());
        CHECK(ledger.retiring_slots.empty());
        loop.gc_quiescent();
        CHECK(loop.state().requests.empty());
    }
    std::printf("  PASS (all 16 seeds drained cleanly with zero leaks)\n");
}

} // namespace

int main() {
    test_schedule_1_burst_23_during_victim_saves();
    test_schedule_2_dspark_partial_accept_replay_and_lookahead();
    test_schedule_3_cancel_disconnect_races();
    test_schedule_4_cold_growth_and_kv_pressure();
    test_schedule_5_glm53_mtp_and_non_inkling();
    test_deterministic_chaos_interleavings();
    std::printf("ALL server-step-loop adversarial schedules PASSED.\n");
    return 0;
}
