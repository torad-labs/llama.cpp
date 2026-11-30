#include "llama-step-future.h"

#include <cassert>
#include <cstdio>
#include <type_traits>
#include <vector>

// Compile-time ownership and wire contract checks.
static_assert(!std::is_copy_constructible<llama_step_future>::value, "future must be move-only");
static_assert(!std::is_copy_assignable<llama_step_future>::value, "future must be move-only");
static_assert(std::is_move_constructible<llama_step_future>::value, "future must be movable");
static_assert(std::is_move_assignable<llama_step_future>::value, "future must be movable");

static_assert(!std::is_copy_constructible<llama_host_output_lease>::value, "host lease must be move-only");
static_assert(!std::is_copy_assignable<llama_host_output_lease>::value, "host lease must be move-only");
static_assert(std::is_move_constructible<llama_host_output_lease>::value, "host lease must be movable");
static_assert(std::is_move_assignable<llama_host_output_lease>::value, "host lease must be movable");

static_assert(!std::is_copy_constructible<llama_device_handoff_lease>::value, "device lease must be move-only");
static_assert(!std::is_copy_assignable<llama_device_handoff_lease>::value, "device lease must be move-only");
static_assert(std::is_move_constructible<llama_device_handoff_lease>::value, "device lease must be movable");
static_assert(std::is_move_assignable<llama_device_handoff_lease>::value, "device lease must be movable");

static_assert(std::is_same<llama_gpu_wire::StepId, llama_step_id>::value, "wire StepId alias");

static llama_step_plan make_decode_plan(llama_step_output_kind kind, uint32_t n_ranks = 1, uint64_t rb_mask = 1) {
    const uint64_t all_mask = n_ranks >= 64 ? ~uint64_t(0) : ((uint64_t(1) << n_ranks) - 1);
    llama_step_plan p;
    p.trace_key          = 42;
    p.output_kind        = kind;
    p.n_tokens           = 4;
    p.n_outputs          = kind == LLAMA_STEP_OUTPUT_NO_HOST ? 0 : 2;
    p.n_vocab            = 8;
    p.n_ranks            = n_ranks;
    p.h2d_rank_mask      = all_mask;
    p.compute_rank_mask  = all_mask;
    p.readback_rank_mask = kind == LLAMA_STEP_OUTPUT_NO_HOST ? 0 : rb_mask;
    p.upload_bytes       = 256;
    return p;
}

static void test_transition_table() {
    // Legal forward chain for host-producing steps.
    assert(llama_step_transition_allowed(LLAMA_STEP_STATE_EMPTY,            LLAMA_STEP_STATE_STAGED,           LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(llama_step_transition_allowed(LLAMA_STEP_STATE_STAGED,           LLAMA_STEP_STATE_SUBMITTED,        LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(llama_step_transition_allowed(LLAMA_STEP_STATE_SUBMITTED,        LLAMA_STEP_STATE_H2D_COMPLETE,     LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(llama_step_transition_allowed(LLAMA_STEP_STATE_H2D_COMPLETE,     LLAMA_STEP_STATE_COMPUTE_COMPLETE, LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(llama_step_transition_allowed(LLAMA_STEP_STATE_COMPUTE_COMPLETE, LLAMA_STEP_STATE_READBACK_READY,   LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(llama_step_transition_allowed(LLAMA_STEP_STATE_READBACK_READY,   LLAMA_STEP_STATE_CONSUMED,         LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(llama_step_transition_allowed(LLAMA_STEP_STATE_CONSUMED,         LLAMA_STEP_STATE_RETIRED,          LLAMA_STEP_OUTPUT_FULL_LOGITS));

    // No-host prefill skips ReadbackReady and goes ComputeComplete -> Consumed.
    assert(!llama_step_transition_allowed(LLAMA_STEP_STATE_COMPUTE_COMPLETE, LLAMA_STEP_STATE_READBACK_READY, LLAMA_STEP_OUTPUT_NO_HOST));
    assert( llama_step_transition_allowed(LLAMA_STEP_STATE_COMPUTE_COMPLETE, LLAMA_STEP_STATE_CONSUMED,       LLAMA_STEP_OUTPUT_NO_HOST));
    assert(!llama_step_transition_allowed(LLAMA_STEP_STATE_COMPUTE_COMPLETE, LLAMA_STEP_STATE_CONSUMED,       LLAMA_STEP_OUTPUT_FULL_LOGITS));

    // Forbidden skips and backward transitions.
    assert(!llama_step_transition_allowed(LLAMA_STEP_STATE_EMPTY,            LLAMA_STEP_STATE_SUBMITTED,        LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(!llama_step_transition_allowed(LLAMA_STEP_STATE_STAGED,           LLAMA_STEP_STATE_READBACK_READY,   LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(!llama_step_transition_allowed(LLAMA_STEP_STATE_SUBMITTED,        LLAMA_STEP_STATE_COMPUTE_COMPLETE, LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(!llama_step_transition_allowed(LLAMA_STEP_STATE_SUBMITTED,        LLAMA_STEP_STATE_READBACK_READY,   LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(!llama_step_transition_allowed(LLAMA_STEP_STATE_H2D_COMPLETE,     LLAMA_STEP_STATE_READBACK_READY,   LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(!llama_step_transition_allowed(LLAMA_STEP_STATE_COMPUTE_COMPLETE, LLAMA_STEP_STATE_H2D_COMPLETE,     LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(!llama_step_transition_allowed(LLAMA_STEP_STATE_CONSUMED,         LLAMA_STEP_STATE_READBACK_READY,   LLAMA_STEP_OUTPUT_FULL_LOGITS));

    // Retired is terminal.
    for (int s = 0; s <= (int) LLAMA_STEP_STATE_CANCELLED; ++s) {
        assert(!llama_step_transition_allowed(LLAMA_STEP_STATE_RETIRED, (llama_step_state) s, LLAMA_STEP_OUTPUT_FULL_LOGITS));
        assert(!llama_step_transition_allowed(LLAMA_STEP_STATE_RETIRED, (llama_step_state) s, LLAMA_STEP_OUTPUT_NO_HOST));
    }
}

static void test_forbidden_transitions_and_invalid_plans() {
    llama_step_executor exec;

    // Reject invalid plans.
    llama_step_plan bad = make_decode_plan(LLAMA_STEP_OUTPUT_NO_HOST);
    bad.readback_rank_mask = 1; // NO_HOST must not arm readback
    assert(exec.stage(bad).error() == LLAMA_STEP_ERR_INVALID_PLAN);

    llama_step_plan bad2 = make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS);
    bad2.readback_rank_mask = 0; // host-producing plan must declare readback rank
    assert(exec.stage(bad2).error() == LLAMA_STEP_ERR_INVALID_PLAN);

    llama_step_plan bad3 = make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS, 2, 0x1);
    bad3.compute_rank_mask = 0x7; // rank bit 2 out of range for 2 ranks
    assert(exec.stage(bad3).error() == LLAMA_STEP_ERR_INVALID_PLAN);

    // Reject out-of-order explicit transitions without mutating state.
    auto staged = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(staged.ok());
    const llama_step_id id = staged.value();
    assert(exec.state(id) == LLAMA_STEP_STATE_STAGED);
    assert(exec.mark_h2d_complete(id) == LLAMA_STEP_ERR_INVALID_TRANSITION);
    assert(exec.mark_compute_complete(id) == LLAMA_STEP_ERR_INVALID_TRANSITION);
    assert(exec.state(id) == LLAMA_STEP_STATE_STAGED);

    auto submitted = exec.submit(id);
    assert(submitted.ok());
    assert(exec.state(id) == LLAMA_STEP_STATE_SUBMITTED);

    // Double submit is rejected.
    assert(exec.submit(id).error() == LLAMA_STEP_ERR_INVALID_TRANSITION);

    // Cannot skip H2D to compute or readback.
    assert(exec.mark_compute_complete(id) == LLAMA_STEP_ERR_INVALID_TRANSITION);
    assert(exec.mark_readback_ready(id, {}) == LLAMA_STEP_ERR_INVALID_TRANSITION);
    assert(exec.state(id) == LLAMA_STEP_STATE_SUBMITTED);

    assert(exec.mark_h2d_complete(id) == LLAMA_STEP_ERR_NONE);
    assert(exec.state(id) == LLAMA_STEP_STATE_H2D_COMPLETE);
    assert(exec.mark_readback_ready(id, {}) == LLAMA_STEP_ERR_INVALID_TRANSITION);
    assert(exec.state(id) == LLAMA_STEP_STATE_H2D_COMPLETE);

    // Cancel and drain to clean up.
    assert(exec.cancel_step(id) == LLAMA_STEP_ERR_NONE);
    assert(exec.state(id) == LLAMA_STEP_STATE_CANCELLED);
    assert(exec.mark_drained(id) == LLAMA_STEP_ERR_NONE);
    assert(exec.state(id) == LLAMA_STEP_STATE_RETIRED);
}

static void test_generation_mismatch_and_event_contract() {
    llama_step_executor exec_tgt;
    llama_step_executor exec_dft;
    assert(exec_tgt.context_epoch() != exec_dft.context_epoch());

    std::vector<float> logits(16, 1.5f);
    logits[3] = 9.25f;

    // Step 1 on target completes and retires.
    auto s1 = exec_tgt.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(s1.ok());
    auto f1 = exec_tgt.submit(s1.value());
    assert(f1.ok());
    assert(exec_tgt.mark_h2d_complete(s1.value()) == LLAMA_STEP_ERR_NONE);
    assert(exec_tgt.mark_compute_complete(s1.value()) == LLAMA_STEP_ERR_NONE);
    llama_step_host_payload p1;
    p1.n_vocab         = 8;
    p1.n_rows          = 2;
    p1.full_logits     = logits.data();
    p1.full_logits_cap = logits.size();
    assert(exec_tgt.mark_readback_ready(s1.value(), std::move(p1)) == LLAMA_STEP_ERR_NONE);

    auto evs1 = exec_tgt.drain_events();
    assert(evs1.size() == 3);
    assert(evs1[0].kind() == LLAMA_STEP_EVENT_H2D_COMPLETE);
    assert(evs1[1].kind() == LLAMA_STEP_EVENT_COMPUTE_COMPLETE);
    assert(evs1[2].kind() == LLAMA_STEP_EVENT_LOGITS_READY);
    const llama_step_event stale_ready_ev = evs1[2];

    // Release step 1 by taking and dropping lease.
    {
        auto lease1 = f1.value().take_ready(stale_ready_ev);
        assert(lease1.ok());
        assert(exec_tgt.state(s1.value()) == LLAMA_STEP_STATE_CONSUMED);
    }
    assert(exec_tgt.state(s1.value()) == LLAMA_STEP_STATE_RETIRED);

    // Step 2 on target.
    auto s2 = exec_tgt.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(s2.ok());
    assert(s2.value().generation == s1.value().generation + 1);
    auto f2_res = exec_tgt.submit(s2.value());
    assert(f2_res.ok());
    llama_step_future f2 = std::move(f2_res.value());

    // Stale generation event is refused and leaves f2 intact.
    assert(f2.take_ready(stale_ready_ev).error() == LLAMA_STEP_ERR_GENERATION_MISMATCH);
    assert(f2.valid());

    // Wrong context epoch event is refused and leaves f2 intact.
    llama_step_event wrong_epoch_ev = stale_ready_ev;
    wrong_epoch_ev.meta.step = { exec_dft.context_epoch(), s2.value().generation };
    assert(f2.take_ready(wrong_epoch_ev).error() == LLAMA_STEP_ERR_GENERATION_MISMATCH);
    assert(f2.valid());

    // Forged ready event before GPU finishes is refused and leaves f2 intact.
    llama_step_event forged_ready = stale_ready_ev;
    forged_ready.meta.step = s2.value();
    assert(f2.take_ready(forged_ready).error() == LLAMA_STEP_ERR_NOT_READY);
    assert(f2.valid());

    // Advance through H2D and Compute: neither notification grants host read permission.
    assert(exec_tgt.mark_h2d_complete(s2.value()) == LLAMA_STEP_ERR_NONE);
    assert(exec_tgt.mark_compute_complete(s2.value()) == LLAMA_STEP_ERR_NONE);
    auto mid_evs = exec_tgt.drain_events();
    assert(mid_evs.size() == 2);
    assert(f2.take_ready(mid_evs[0]).error() == LLAMA_STEP_ERR_NOT_READY);
    assert(f2.take_ready(mid_evs[1]).error() == LLAMA_STEP_ERR_NOT_READY);
    assert(f2.valid());

    // Wrong ready tag (CompactVerifyReady for a FullLogits step) is refused.
    llama_step_event wrong_kind = mid_evs[1];
    wrong_kind.payload = llama_ev_step_compact_verify_ready{ 2, 1, true };
    assert(f2.take_ready(wrong_kind).error() == LLAMA_STEP_ERR_OUTPUT_KIND_MISMATCH);
    assert(f2.valid());

    // Complete readback and take lease once.
    llama_step_host_payload p2;
    p2.n_vocab         = 8;
    p2.n_rows          = 2;
    p2.full_logits     = logits.data();
    p2.full_logits_cap = logits.size();
    assert(exec_tgt.mark_readback_ready(s2.value(), std::move(p2)) == LLAMA_STEP_ERR_NONE);
    auto ready_evs = exec_tgt.drain_events();
    assert(ready_evs.size() == 1 && ready_evs[0].kind() == LLAMA_STEP_EVENT_LOGITS_READY);

    auto lease2_res = f2.take_ready(ready_evs[0]);
    assert(lease2_res.ok());
    assert(!f2.valid());
    // Second claim on moved/consumed future is rejected.
    assert(f2.take_ready(ready_evs[0]).error() == LLAMA_STEP_ERR_ALREADY_CONSUMED);

    int32_t n_vocab = 0;
    const float * row0 = lease2_res.value().full_logits_row(0, &n_vocab);
    assert(row0 != nullptr && n_vocab == 8 && row0[3] == 9.25f);
    lease2_res.value().release();
    assert(exec_tgt.state(s2.value()) == LLAMA_STEP_STATE_RETIRED);
}

static void test_no_host_prefill_and_dspark_device_handoff() {
    llama_step_executor exec;
    llama_step_id retired_id = {};
    exec.set_retire_callback([&](llama_step_id id) { retired_id = id; });

    llama_step_plan prefill = make_decode_plan(LLAMA_STEP_OUTPUT_NO_HOST);
    prefill.has_device_handoff = true;
    auto staged = exec.stage(prefill);
    assert(staged.ok());
    const llama_step_id id = staged.value();
    auto fut_res = exec.submit(id);
    assert(fut_res.ok());
    llama_step_future fut = std::move(fut_res.value());
    assert(fut.is_no_host());

    // NO_HOST refuses host await and host readback.
    assert(fut.await_host().error() == LLAMA_STEP_ERR_NO_HOST_OUTPUT);
    assert(exec.mark_readback_ready(id, {}) == LLAMA_STEP_ERR_NO_HOST_OUTPUT);

    // DSpark acquires a device-only handoff lease before compute finishes.
    auto dev_lease_res = fut.take_device_handoff(/*seq_id=*/ 0, /*first_row=*/ 0, /*n_rows=*/ 4, /*ring_dst=*/ 128, /*ring_gen=*/ 7);
    assert(dev_lease_res.ok());
    assert(exec.active_device_lease_count(id) == 1);

    assert(exec.mark_h2d_complete(id) == LLAMA_STEP_ERR_NONE);
    assert(exec.mark_compute_complete(id, 2) == LLAMA_STEP_ERR_NONE);

    // ComputeComplete -> Consumed directly, zero host-ready events, not retired while device consumer active.
    assert(exec.state(id) == LLAMA_STEP_STATE_CONSUMED);
    assert(exec.active_host_lease_count(id) == 0);
    assert(!retired_id.valid());

    auto evs = exec.drain_events();
    assert(evs.size() == 2);
    assert(evs[0].kind() == LLAMA_STEP_EVENT_H2D_COMPLETE);
    assert(evs[1].kind() == LLAMA_STEP_EVENT_COMPUTE_COMPLETE);
    assert(!evs[1].is_host_ready());

    // Dropping the device handoff lease transitions Consumed -> Retired.
    dev_lease_res.value().release();
    assert(exec.active_device_lease_count(id) == 0);
    assert(exec.state(id) == LLAMA_STEP_STATE_RETIRED);
    assert(retired_id == id);

    // A NO_HOST prefill with zero device leases retires immediately at ComputeComplete.
    auto s2 = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_NO_HOST));
    assert(s2.ok());
    auto f2 = exec.submit(s2.value());
    assert(f2.ok());
    assert(exec.mark_h2d_complete(s2.value()) == LLAMA_STEP_ERR_NONE);
    assert(exec.mark_compute_complete(s2.value()) == LLAMA_STEP_ERR_NONE);
    assert(exec.state(s2.value()) == LLAMA_STEP_STATE_RETIRED);
}

static void test_host_lease_raii_fork_and_overwrite_guard() {
    llama_step_executor exec;
    int s1_retire_count = 0;
    llama_step_id watched_id = {};
    exec.set_retire_callback([&](llama_step_id id) {
        if (id == watched_id) {
            s1_retire_count++;
        }
    });

    std::vector<float> logits(16, 0.25f);
    auto s1 = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(s1.ok());
    watched_id = s1.value();
    auto f1 = exec.submit(s1.value());
    assert(f1.ok());
    assert(exec.mark_h2d_complete(s1.value()) == LLAMA_STEP_ERR_NONE);
    assert(exec.mark_compute_complete(s1.value()) == LLAMA_STEP_ERR_NONE);
    llama_step_host_payload p1;
    p1.n_vocab = 8;
    p1.n_rows  = 2;
    p1.full_logits = logits.data();
    p1.full_logits_cap = logits.size();
    assert(exec.mark_readback_ready(s1.value(), std::move(p1)) == LLAMA_STEP_ERR_NONE);

    auto evs = exec.drain_events();
    auto lease_root = f1.value().take_ready(evs.back());
    assert(lease_root.ok());
    assert(exec.has_active_host_readers());
    assert(exec.active_host_lease_count(s1.value()) == 1);

    // Output-producing next step is blocked while host reader holds a lease.
    assert(exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS)).error() == LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY);

    // No-host prefill does not overwrite host output storage and can still stage.
    auto prefill = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_NO_HOST));
    assert(prefill.ok());
    assert(exec.cancel_step(prefill.value()) == LLAMA_STEP_ERR_NONE);
    assert(exec.state(prefill.value()) == LLAMA_STEP_STATE_RETIRED);

    // Fork a second CPU worker reader on the same generation.
    llama_host_output_lease worker_pin = lease_root.value().fork_reader();
    assert(worker_pin.valid());
    assert(exec.active_host_lease_count(s1.value()) == 2);
    assert(exec.total_active_host_leases() == 2);

    // Dropping root lease alone must NOT retire storage while worker_pin is alive.
    lease_root.value().release();
    assert(exec.active_host_lease_count(s1.value()) == 1);
    assert(exec.state(s1.value()) == LLAMA_STEP_STATE_CONSUMED);
    assert(s1_retire_count == 0);
    assert(exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS)).error() == LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY);
    assert(worker_pin.full_logits_row(1) != nullptr);

    // Dropping the last lease transitions Consumed -> Retired and unlocks storage.
    worker_pin.release();
    assert(exec.active_host_lease_count(s1.value()) == 0);
    assert(!exec.has_active_host_readers());
    assert(exec.state(s1.value()) == LLAMA_STEP_STATE_RETIRED);
    assert(s1_retire_count == 1);

    llama_step_telemetry tel;
    assert(exec.telemetry(s1.value(), tel));
    assert(tel.host_taken_ns > 0 && tel.last_release_ns >= tel.host_taken_ns && tel.retired_ns >= tel.last_release_ns);

    auto s2 = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(s2.ok());
    assert(exec.cancel_step(s2.value()) == LLAMA_STEP_ERR_NONE);

    // Dropping executor while a lease still lives must remain memory-safe and nonblocking.
    llama_host_output_lease surviving_lease;
    {
        llama_step_executor short_exec;
        auto st = short_exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
        assert(st.ok());
        auto ft = short_exec.submit(st.value());
        assert(ft.ok());
        assert(short_exec.mark_h2d_complete(st.value()) == LLAMA_STEP_ERR_NONE);
        assert(short_exec.mark_compute_complete(st.value()) == LLAMA_STEP_ERR_NONE);
        llama_step_host_payload pt;
        pt.n_vocab = 8;
        pt.n_rows  = 2;
        pt.full_logits = logits.data();
        pt.full_logits_cap = logits.size();
        assert(short_exec.mark_readback_ready(st.value(), std::move(pt)) == LLAMA_STEP_ERR_NONE);
        auto tevs = short_exec.drain_events();
        auto lr = ft.value().take_ready(tevs.back());
        assert(lr.ok());
        surviving_lease = std::move(lr.value());
    }
    assert(surviving_lease.valid());
    surviving_lease.release();
    assert(!surviving_lease.valid());
}

static void test_four_rank_fold_and_out_of_order_mirrored_d2h() {
    llama_step_executor exec;
    // 4-rank compute, mirrored rank-0 D2H.
    llama_step_plan plan = make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS, /*n_ranks=*/ 4, /*rb_mask=*/ 0x1);
    auto s1 = exec.stage(plan);
    assert(s1.ok());
    const llama_step_id id = s1.value();
    auto f1 = exec.submit(id);
    assert(f1.ok());

    for (uint32_t r = 0; r < 4; ++r) {
        assert(exec.record_rank_enqueue(id, r, 1000 + r * 100, 1050 + r * 100, true) == LLAMA_STEP_ERR_NONE);
        assert(exec.on_rank_h2d_complete(id, r, true, 2000 + r * 10) == LLAMA_STEP_ERR_NONE);
    }
    assert(exec.state(id) == LLAMA_STEP_STATE_H2D_COMPLETE);

    // Ranks 0, 1, 2 complete compute (plus duplicate rank 1): 3/4 must NOT fire ComputeComplete.
    assert(exec.on_rank_compute_complete(id, 0, true, 5000, 1.2) == LLAMA_STEP_ERR_NONE);
    assert(exec.on_rank_compute_complete(id, 1, true, 5100, 1.3) == LLAMA_STEP_ERR_NONE);
    assert(exec.on_rank_compute_complete(id, 1, true, 5150, 1.3) == LLAMA_STEP_ERR_NONE); // duplicate
    assert(exec.on_rank_compute_complete(id, 2, true, 5200, 1.4) == LLAMA_STEP_ERR_NONE);
    assert(exec.state(id) == LLAMA_STEP_STATE_H2D_COMPLETE);

    // Mirrored rank-0 D2H completes before rank 3 finishes compute: latched, NOT yet ReadbackReady.
    std::vector<float> logits(16, 2.0f);
    llama_step_host_payload p;
    p.n_vocab = 8;
    p.n_rows  = 2;
    p.full_logits = logits.data();
    p.full_logits_cap = logits.size();
    assert(exec.bind_host_payload(id, std::move(p)) == LLAMA_STEP_ERR_NONE);
    assert(exec.on_rank_readback_complete(id, 0, true, 5250) == LLAMA_STEP_ERR_NONE);
    assert(exec.state(id) == LLAMA_STEP_STATE_H2D_COMPLETE);

    // Rank 3 finishes compute -> emits ComputeComplete then LogitsReady in causal order.
    assert(exec.on_rank_compute_complete(id, 3, true, 5600, 1.8) == LLAMA_STEP_ERR_NONE);
    assert(exec.state(id) == LLAMA_STEP_STATE_READBACK_READY);

    auto evs = exec.drain_events();
    assert(evs.size() == 3);
    assert(evs[0].kind() == LLAMA_STEP_EVENT_H2D_COMPLETE);
    assert(evs[1].kind() == LLAMA_STEP_EVENT_COMPUTE_COMPLETE);
    assert(evs[2].kind() == LLAMA_STEP_EVENT_LOGITS_READY);
    assert(evs[0].meta.notice_seq == 1 && evs[1].meta.notice_seq == 2 && evs[2].meta.notice_seq == 3);

    llama_step_telemetry tel;
    assert(exec.telemetry(id, tel));
    assert(tel.enqueue_skew_ns() == 350);   // 1350 - 1000
    assert(tel.compute_spread_ns() == 600); // 5600 - 5000

    f1.value().discard();
    assert(exec.state(id) == LLAMA_STEP_STATE_RETIRED);

    // Partial-rank failure on final rank 3 poisons the step and never emits Ready.
    auto s2 = exec.stage(plan);
    assert(s2.ok());
    auto f2 = exec.submit(s2.value());
    assert(f2.ok());
    assert(exec.mark_h2d_complete(s2.value()) == LLAMA_STEP_ERR_NONE);
    assert(exec.on_rank_compute_complete(s2.value(), 0, true, 6000) == LLAMA_STEP_ERR_NONE);
    assert(exec.on_rank_compute_complete(s2.value(), 1, true, 6010) == LLAMA_STEP_ERR_NONE);
    assert(exec.on_rank_compute_complete(s2.value(), 2, true, 6020) == LLAMA_STEP_ERR_NONE);
    assert(exec.on_rank_compute_complete(s2.value(), 3, false, 6030) == LLAMA_STEP_ERR_NONE);
    assert(exec.state(s2.value()) == LLAMA_STEP_STATE_FAILED);

    auto fevs = exec.drain_events();
    assert(fevs.size() == 2);
    assert(fevs[1].kind() == LLAMA_STEP_EVENT_FAILED);
    const auto & fpayload = std::get<llama_ev_step_failed>(fevs[1].payload);
    assert(fpayload.failed_rank_mask == (uint64_t(1) << 3));
    assert(f2.value().take_ready(fevs[1]).error() == LLAMA_STEP_ERR_RANK_FAILURE);
    assert(exec.mark_drained(s2.value()) == LLAMA_STEP_ERR_NONE);
    assert(exec.state(s2.value()) == LLAMA_STEP_STATE_RETIRED);
}

static void test_compact_verify_and_mixed_fallback() {
    llama_step_executor exec;
    llama_step_plan plan = make_decode_plan(LLAMA_STEP_OUTPUT_COMPACT_VERIFY);
    plan.n_outputs    = 4;
    plan.exact_greedy = true;

    auto s = exec.stage(plan);
    assert(s.ok());
    auto f = exec.submit(s.value());
    assert(f.ok());
    assert(exec.mark_h2d_complete(s.value()) == LLAMA_STEP_ERR_NONE);
    assert(exec.mark_compute_complete(s.value()) == LLAMA_STEP_ERR_NONE);

    llama_step_host_payload p;
    p.n_rows = 4;
    p.compact_verdicts = {
        { 0, 0, 10, 0.0f, false },
        { 0, 1, 99, 0.0f, false },
        { 0, 2, 40, 0.0f, false },
        { 0, 3, 50, 0.0f, false },
    };
    assert(exec.mark_readback_ready(s.value(), std::move(p)) == LLAMA_STEP_ERR_NONE);

    auto evs = exec.drain_events();
    assert(evs.back().kind() == LLAMA_STEP_EVENT_COMPACT_VERIFY_READY);
    auto lease = f.value().take_ready(evs.back());
    assert(lease.ok());

    // Compact-only lease refuses full_logits_row.
    assert(lease.value().full_logits_row(0) == nullptr);

    // Mismatch at index 1: draft [10, 20, 30] vs target [10, 99, ...] -> [10, 99].
    const llama_token draft1[3] = { 10, 20, 30 };
    llama_compact_verify_seq_verdict v1;
    assert(lease.value().evaluate_compact_verify_seq(0, draft1, 3, 10, v1));
    assert(v1.n_matched == 1 && v1.n_real_matched == 1);
    assert(v1.has_next_token && v1.next_token == 99 && !v1.all_draft_matched);

    // Full match + bonus: draft [10, 99, 40] vs target [10, 99, 40, 50] -> match 3 + bonus 50.
    const llama_token draft2[3] = { 10, 99, 40 };
    llama_compact_verify_seq_verdict v2;
    assert(lease.value().evaluate_compact_verify_seq(0, draft2, 3, 10, v2));
    assert(v2.n_matched == 3 && v2.n_real_matched == 3);
    assert(v2.has_next_token && v2.next_token == 50 && v2.all_draft_matched);

    // Budget cap = 2 stops before bonus.
    llama_compact_verify_seq_verdict v3;
    assert(lease.value().evaluate_compact_verify_seq(0, draft2, 3, 2, v3));
    assert(v3.n_matched == 2 && !v3.has_next_token);

    // Matched pad is delivered without counting toward n_real_matched.
    const uint8_t pad[3] = { 0, 1, 0 };
    llama_compact_verify_seq_verdict v4;
    assert(lease.value().evaluate_compact_verify_seq(0, draft2, 3, 10, v4, pad));
    assert(v4.n_matched == 3 && v4.n_real_matched == 2 && v4.has_next_token && v4.next_token == 50);

    lease.value().release();
    assert(exec.state(s.value()) == LLAMA_STEP_STATE_RETIRED);

    // Mixed batch: row 0 compact verify, row 1 full-vocab logits fallback.
    llama_step_plan mix = make_decode_plan(LLAMA_STEP_OUTPUT_MIXED);
    mix.n_outputs = 2;
    mix.rows = {
        { 1, 10, 1, 0, 0, 0, 10, LLAMA_STEP_OUTPUT_COMPACT_VERIFY },
        { 2, 20, 1, 1, 1, 1, 20, LLAMA_STEP_OUTPUT_FULL_LOGITS },
    };
    auto sm = exec.stage(mix);
    assert(sm.ok());
    auto fm = exec.submit(sm.value());
    assert(fm.ok());
    assert(exec.mark_h2d_complete(sm.value()) == LLAMA_STEP_ERR_NONE);
    assert(exec.mark_compute_complete(sm.value()) == LLAMA_STEP_ERR_NONE);

    std::vector<float> mix_logits(16, 0.5f);
    mix_logits[8 + 5] = 4.25f;
    llama_step_host_payload pm;
    pm.n_vocab         = 8;
    pm.n_rows          = 2;
    pm.full_logits     = mix_logits.data();
    pm.full_logits_cap = mix_logits.size();
    pm.rows            = mix.rows;
    pm.compact_verdicts = {
        { 0, 0, 77, 0.0f, false },
        { 1, 1, LLAMA_TOKEN_NULL, 0.0f, false },
    };
    assert(exec.mark_readback_ready(sm.value(), std::move(pm)) == LLAMA_STEP_ERR_NONE);
    auto mevs = exec.drain_events();
    assert(mevs.back().kind() == LLAMA_STEP_EVENT_MIXED_READY);
    auto mlease = fm.value().take_ready(mevs.back());
    assert(mlease.ok());

    llama_compact_verdict cv;
    assert(mlease.value().read_compact_verdict(0, cv) && cv.target_token == 77);
    assert(mlease.value().full_logits_row(0) == nullptr);
    const float * r1 = mlease.value().full_logits_row(1);
    assert(r1 != nullptr && r1[5] == 4.25f);
    mlease.value().release();
    assert(exec.state(sm.value()) == LLAMA_STEP_STATE_RETIRED);
}

static void test_discard_cancel_and_await_host() {
    llama_step_executor exec;

    // Early drop of an in-flight future is nonblocking and auto-retires on completion.
    auto s1 = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(s1.ok());
    {
        auto f1 = exec.submit(s1.value());
        assert(f1.ok());
        // f1 destructor discards without blocking while GPU is still in Submitted.
    }
    assert(exec.state(s1.value()) == LLAMA_STEP_STATE_SUBMITTED);
    assert(exec.mark_h2d_complete(s1.value()) == LLAMA_STEP_ERR_NONE);
    assert(exec.mark_compute_complete(s1.value()) == LLAMA_STEP_ERR_NONE);
    std::vector<float> logits(16, 1.0f);
    llama_step_host_payload p1;
    p1.n_vocab = 8;
    p1.n_rows  = 2;
    p1.full_logits = logits.data();
    p1.full_logits_cap = logits.size();
    assert(exec.mark_readback_ready(s1.value(), std::move(p1)) == LLAMA_STEP_ERR_NONE);
    assert(exec.state(s1.value()) == LLAMA_STEP_STATE_RETIRED);

    // Explicit await_host drives the bound step waiter and returns a lease.
    auto s2 = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    assert(s2.ok());
    const llama_step_id id2 = s2.value();
    auto f2 = exec.submit(id2, [&]() {
        assert(exec.mark_h2d_complete(id2) == LLAMA_STEP_ERR_NONE);
        assert(exec.mark_compute_complete(id2) == LLAMA_STEP_ERR_NONE);
        llama_step_host_payload p2;
        p2.n_vocab = 8;
        p2.n_rows  = 2;
        p2.full_logits = logits.data();
        p2.full_logits_cap = logits.size();
        assert(exec.mark_readback_ready(id2, std::move(p2)) == LLAMA_STEP_ERR_NONE);
    });
    assert(f2.ok());
    auto lease2 = f2.value().await_host();
    assert(lease2.ok());
    assert(exec.state(id2) == LLAMA_STEP_STATE_CONSUMED);
    lease2.value().release();
    assert(exec.state(id2) == LLAMA_STEP_STATE_RETIRED);
}

int main() {
    test_transition_table();
    test_forbidden_transitions_and_invalid_plans();
    test_generation_mismatch_and_event_contract();
    test_no_host_prefill_and_dspark_device_handoff();
    test_host_lease_raii_fork_and_overwrite_guard();
    test_four_rank_fold_and_out_of_order_mirrored_d2h();
    test_compact_verify_and_mixed_fallback();
    test_discard_cancel_and_await_host();
    std::printf("test-step-future: all assertions passed\n");
    return 0;
}
