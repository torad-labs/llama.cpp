#include "llama-step-future.h"

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

// Always evaluated, also in release builds.
static void check(bool cond, const char * expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, line, expr);
        std::abort();
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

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

// Drives one single-rank host step to ReadbackReady with the given logits before the future is claimed.
static void finish_logits_step(llama_step_executor & exec, llama_step_id id, std::vector<float> & logits) {
    CHECK(exec.mark_h2d_complete(id) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.mark_compute_complete(id) == LLAMA_STEP_ERR_NONE);
    llama_step_host_payload p;
    p.n_vocab         = 8;
    p.n_rows          = 2;
    p.full_logits     = logits.data();
    p.full_logits_cap = logits.size();
    CHECK(exec.mark_readback_ready(id, std::move(p)) == LLAMA_STEP_ERR_NONE);
}

static void test_transition_table() {
    // Legal forward chain for host-producing steps.
    CHECK(llama_step_transition_allowed(LLAMA_STEP_STATE_EMPTY,            LLAMA_STEP_STATE_STAGED,           LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(llama_step_transition_allowed(LLAMA_STEP_STATE_STAGED,           LLAMA_STEP_STATE_SUBMITTED,        LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(llama_step_transition_allowed(LLAMA_STEP_STATE_SUBMITTED,        LLAMA_STEP_STATE_H2D_COMPLETE,     LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(llama_step_transition_allowed(LLAMA_STEP_STATE_H2D_COMPLETE,     LLAMA_STEP_STATE_COMPUTE_COMPLETE, LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(llama_step_transition_allowed(LLAMA_STEP_STATE_COMPUTE_COMPLETE, LLAMA_STEP_STATE_READBACK_READY,   LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(llama_step_transition_allowed(LLAMA_STEP_STATE_READBACK_READY,   LLAMA_STEP_STATE_CONSUMED,         LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(llama_step_transition_allowed(LLAMA_STEP_STATE_CONSUMED,         LLAMA_STEP_STATE_RETIRED,          LLAMA_STEP_OUTPUT_FULL_LOGITS));

    // No-host prefill skips ReadbackReady and goes ComputeComplete -> Consumed.
    CHECK(!llama_step_transition_allowed(LLAMA_STEP_STATE_COMPUTE_COMPLETE, LLAMA_STEP_STATE_READBACK_READY, LLAMA_STEP_OUTPUT_NO_HOST));
    CHECK( llama_step_transition_allowed(LLAMA_STEP_STATE_COMPUTE_COMPLETE, LLAMA_STEP_STATE_CONSUMED,       LLAMA_STEP_OUTPUT_NO_HOST));
    CHECK(!llama_step_transition_allowed(LLAMA_STEP_STATE_COMPUTE_COMPLETE, LLAMA_STEP_STATE_CONSUMED,       LLAMA_STEP_OUTPUT_FULL_LOGITS));

    // Forbidden skips and backward transitions.
    CHECK(!llama_step_transition_allowed(LLAMA_STEP_STATE_EMPTY,            LLAMA_STEP_STATE_SUBMITTED,        LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(!llama_step_transition_allowed(LLAMA_STEP_STATE_STAGED,           LLAMA_STEP_STATE_READBACK_READY,   LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(!llama_step_transition_allowed(LLAMA_STEP_STATE_SUBMITTED,        LLAMA_STEP_STATE_COMPUTE_COMPLETE, LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(!llama_step_transition_allowed(LLAMA_STEP_STATE_SUBMITTED,        LLAMA_STEP_STATE_READBACK_READY,   LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(!llama_step_transition_allowed(LLAMA_STEP_STATE_H2D_COMPLETE,     LLAMA_STEP_STATE_READBACK_READY,   LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(!llama_step_transition_allowed(LLAMA_STEP_STATE_COMPUTE_COMPLETE, LLAMA_STEP_STATE_H2D_COMPLETE,     LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(!llama_step_transition_allowed(LLAMA_STEP_STATE_CONSUMED,         LLAMA_STEP_STATE_READBACK_READY,   LLAMA_STEP_OUTPUT_FULL_LOGITS));

    // Retired is terminal.
    for (int s = 0; s <= (int) LLAMA_STEP_STATE_CANCELLED; ++s) {
        CHECK(!llama_step_transition_allowed(LLAMA_STEP_STATE_RETIRED, (llama_step_state) s, LLAMA_STEP_OUTPUT_FULL_LOGITS));
        CHECK(!llama_step_transition_allowed(LLAMA_STEP_STATE_RETIRED, (llama_step_state) s, LLAMA_STEP_OUTPUT_NO_HOST));
    }
}

static void test_forbidden_transitions_and_invalid_plans() {
    llama_step_executor exec;

    llama_step_plan bad = make_decode_plan(LLAMA_STEP_OUTPUT_NO_HOST);
    bad.readback_rank_mask = 1; // NO_HOST must not arm readback
    CHECK(exec.stage(bad).error() == LLAMA_STEP_ERR_INVALID_PLAN);

    llama_step_plan bad2 = make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS);
    bad2.readback_rank_mask = 0; // host-producing plan must declare readback rank
    CHECK(exec.stage(bad2).error() == LLAMA_STEP_ERR_INVALID_PLAN);

    llama_step_plan bad3 = make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS, 2, 0x1);
    bad3.compute_rank_mask = 0x7; // rank bit 2 out of range for 2 ranks
    CHECK(exec.stage(bad3).error() == LLAMA_STEP_ERR_INVALID_PLAN);

    // A refused plan binds nothing.
    CHECK(!exec.has_active_host_readers());
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::free);

    auto staged = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(staged.ok());
    const llama_step_id id = staged.value();
    CHECK(exec.state(id) == LLAMA_STEP_STATE_STAGED);
    CHECK(exec.mark_h2d_complete(id) == LLAMA_STEP_ERR_INVALID_TRANSITION);
    CHECK(exec.mark_compute_complete(id) == LLAMA_STEP_ERR_INVALID_TRANSITION);
    CHECK(exec.state(id) == LLAMA_STEP_STATE_STAGED);

    auto submitted = exec.submit(id);
    CHECK(submitted.ok());
    CHECK(exec.state(id) == LLAMA_STEP_STATE_SUBMITTED);
    CHECK(exec.submit(id).error() == LLAMA_STEP_ERR_INVALID_TRANSITION);

    CHECK(exec.mark_compute_complete(id) == LLAMA_STEP_ERR_INVALID_TRANSITION);
    CHECK(exec.mark_readback_ready(id, {}) == LLAMA_STEP_ERR_INVALID_TRANSITION);
    CHECK(exec.state(id) == LLAMA_STEP_STATE_SUBMITTED);

    CHECK(exec.mark_h2d_complete(id) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.state(id) == LLAMA_STEP_STATE_H2D_COMPLETE);
    CHECK(exec.mark_readback_ready(id, {}) == LLAMA_STEP_ERR_INVALID_TRANSITION);
    CHECK(exec.state(id) == LLAMA_STEP_STATE_H2D_COMPLETE);

    // Cancel is not DMA completion: the output slab stays bound until the device is drained.
    CHECK(exec.cancel_step(id) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.state(id) == LLAMA_STEP_STATE_CANCELLED);
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::gpu_writing);
    CHECK(exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS)).error() == LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY);
    CHECK(exec.mark_drained(id) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.state(id) == LLAMA_STEP_STATE_RETIRED);
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::free);
    auto again = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(again.ok());
    CHECK(exec.cancel_step(again.value()) == LLAMA_STEP_ERR_NONE);
}

static void test_stale_completion_cannot_publish_a_new_result() {
    llama_step_executor exec_tgt;
    llama_step_executor exec_dft;
    CHECK(exec_tgt.context_epoch() != exec_dft.context_epoch());

    std::vector<float> logits(16, 1.5f);
    logits[3] = 9.25f;

    const auto s1 = exec_tgt.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(s1.ok());
    auto f1 = exec_tgt.submit(s1.value());
    CHECK(f1.ok());
    finish_logits_step(exec_tgt, s1.value(), logits);
    CHECK(f1.value().await_host().ok());
    CHECK(exec_tgt.state(s1.value()) == LLAMA_STEP_STATE_RETIRED);
    exec_tgt.prune_retired(0);

    const auto s2 = exec_tgt.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(s2.ok());
    CHECK(s2.value().generation == s1.value().generation + 1);
    auto f2 = exec_tgt.submit(s2.value());
    CHECK(f2.ok());
    CHECK(exec_tgt.mark_h2d_complete(s1.value()) == LLAMA_STEP_ERR_NOT_FOUND);
    CHECK(exec_tgt.mark_h2d_complete({exec_dft.context_epoch(), s2.value().generation}) == LLAMA_STEP_ERR_GENERATION_MISMATCH);
    CHECK(f2.value().state() == LLAMA_STEP_STATE_SUBMITTED);
    CHECK(!exec_tgt.has_active_host_readers());

    finish_logits_step(exec_tgt, s2.value(), logits);
    auto lease = f2.value().await_host();
    CHECK(lease.ok());
    CHECK(f2.value().await_host().error() == LLAMA_STEP_ERR_ALREADY_CONSUMED);

    int32_t n_vocab = 0;
    const float * row0 = lease.value().full_logits_row(0, &n_vocab);
    CHECK(row0 != nullptr && n_vocab == 8 && row0[3] == 9.25f);
    lease.value().release();
    CHECK(exec_tgt.state(s2.value()) == LLAMA_STEP_STATE_RETIRED);
}

// A NO_HOST step owns no output storage, never waits on a host copy, and its compute wait claims nothing.
static void test_no_output_prefill_and_dspark_device_handoff() {
    llama_step_executor exec;

    llama_step_plan prefill = make_decode_plan(LLAMA_STEP_OUTPUT_NO_HOST);
    prefill.has_device_handoff = true;
    auto staged = exec.stage(prefill);
    CHECK(staged.ok());
    const llama_step_id id = staged.value();
    CHECK(!exec.output_resource_use(id).has_value());
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::free);
    CHECK(exec.lease_book()->output_state(false, 0) == llama_output_slab_state::free);

    auto fut_res = exec.submit(id);
    CHECK(fut_res.ok());
    llama_step_future fut = std::move(fut_res.value());
    CHECK(fut.is_no_host());
    CHECK(!fut.compute_done());

    CHECK(fut.await_host().error() == LLAMA_STEP_ERR_NO_HOST_OUTPUT);
    CHECK(exec.mark_readback_ready(id, {}) == LLAMA_STEP_ERR_NO_HOST_OUTPUT);

    // A DSpark consumer pins the step's device bank before compute finishes.
    auto dev_lease_res = fut.take_device_handoff(/*seq_id=*/ 0, /*first_row=*/ 0, /*n_rows=*/ 4, /*ring_dst=*/ 128, /*ring_gen=*/ 7);
    CHECK(dev_lease_res.ok());
    CHECK(exec.active_device_lease_count(id) == 1);

    CHECK(exec.mark_h2d_complete(id) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.mark_compute_complete(id, 2) == LLAMA_STEP_ERR_NONE);

    // The compute wait returns without any host claim, and the step stays alive for its device consumer.
    CHECK(fut.compute_done());
    CHECK(fut.await_compute() == LLAMA_STEP_ERR_NONE);
    CHECK(exec.state(id) == LLAMA_STEP_STATE_CONSUMED);
    CHECK(exec.active_host_lease_count(id) == 0);

    // The bank is pinned while the consumer lives: the next handoff step cannot bind it.
    llama_step_plan next = make_decode_plan(LLAMA_STEP_OUTPUT_NO_HOST);
    next.has_device_handoff = true;
    CHECK(exec.stage(next).error() == LLAMA_STEP_ERR_RESOURCE_BUSY);
    CHECK(exec.admission(next).fit == llama_resource_fit::must_wait);

    dev_lease_res.value().release();
    CHECK(exec.active_device_lease_count(id) == 0);
    CHECK(exec.state(id) == LLAMA_STEP_STATE_RETIRED);

    // A NO_HOST prefill without a device consumer retires at ComputeComplete.
    auto s2 = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_NO_HOST));
    CHECK(s2.ok());
    auto f2 = exec.submit(s2.value());
    CHECK(f2.ok());
    CHECK(exec.mark_h2d_complete(s2.value()) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.mark_compute_complete(s2.value()) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.state(s2.value()) == LLAMA_STEP_STATE_RETIRED);
    CHECK(f2.value().await_compute() == LLAMA_STEP_ERR_NONE);
    // It never bound a bank, so there is nothing to hand off.
    CHECK(f2.value().take_device_handoff(0, 0, 1).error() == LLAMA_STEP_ERR_INVALID_PLAN);
}

// A device consumer that arrives after the producer finished (the NO_HOST step already retired) still takes the rows, as long
// as no later step has bound the bank. A superseded or failed producer is refused.
static void test_device_handoff_after_compute_complete() {
    llama_step_executor exec;
    llama_step_plan p = make_decode_plan(LLAMA_STEP_OUTPUT_NO_HOST);
    p.has_device_handoff = true;

    auto s1 = exec.stage(p);
    CHECK(s1.ok());
    const llama_step_id id1 = s1.value();
    auto f1 = exec.submit(id1);
    CHECK(f1.ok());
    CHECK(exec.mark_h2d_complete(id1) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.mark_compute_complete(id1) == LLAMA_STEP_ERR_NONE);
    CHECK(f1.value().await_compute() == LLAMA_STEP_ERR_NONE);
    CHECK(exec.state(id1) == LLAMA_STEP_STATE_RETIRED); // no consumer yet: nothing keeps it alive

    auto late = f1.value().take_device_handoff(0, 0, 4, 128, 9);
    CHECK(late.ok());
    CHECK(exec.active_device_lease_count(id1) == 1);
    CHECK(late.value().producer_id() == id1);

    // The pinned bank is not rebound: the next handoff step waits for the consumer.
    CHECK(exec.stage(p).error() == LLAMA_STEP_ERR_RESOURCE_BUSY);
    late.value().release();
    CHECK(exec.active_device_lease_count(id1) == 0);

    // The same by step id (the context bridge), while nothing newer exists.
    auto by_id = exec.acquire_device_handoff(id1, 0, 0, 1);
    CHECK(by_id.ok());
    by_id.value().release();

    // A newer step binds the bank again: the older producer's rows are superseded.
    auto s2 = exec.stage(p);
    CHECK(s2.ok());
    const llama_step_id id2 = s2.value();
    auto f2 = exec.submit(id2);
    CHECK(f2.ok());
    CHECK(f1.value().take_device_handoff(0, 0, 1).error() == LLAMA_STEP_ERR_INVALID_TRANSITION);
    CHECK(exec.acquire_device_handoff(id1, 0, 0, 1).error() == LLAMA_STEP_ERR_INVALID_TRANSITION);
    CHECK(f2.value().take_device_handoff(0, 0, 1).ok());

    // A producer that failed never hands rows off.
    CHECK(exec.fail_step(id2, LLAMA_STEP_STAGE_COMPUTE, LLAMA_STEP_ERR_BACKEND_ERROR) == LLAMA_STEP_ERR_NONE);
    CHECK(f2.value().take_device_handoff(0, 0, 1).error() == LLAMA_STEP_ERR_INVALID_TRANSITION);
}

// The reader count lives in the lease book only; a held result keeps its rows and blocks the conflicting write.
static void test_held_reader_blocks_reuse_and_rows_stay_readable() {
    llama_step_executor exec;
    std::vector<float> logits(16, 0.25f);
    logits[8 + 5] = 7.5f;
    auto s1 = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(s1.ok());
    auto f1 = exec.submit(s1.value());
    CHECK(f1.ok());
    finish_logits_step(exec, s1.value(), logits);

    auto lease_root = f1.value().await_host();
    CHECK(lease_root.ok());
    const auto use = exec.output_resource_use(s1.value());
    CHECK(use.has_value());
    CHECK(exec.lease_book()->output_active_reader_count_for(*use) == 1);
    CHECK(exec.active_host_lease_count(s1.value()) == 1);
    CHECK(exec.has_active_host_readers());

    // The GPU work of this step is finished; the slow reader still holds the storage. A conflicting step is refused
    // before it is issued, and it names the output slab it waits for.
    const llama_step_plan conflicting = make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS);
    const llama_step_admission adm = exec.admission(conflicting);
    CHECK(adm.fit == llama_resource_fit::must_wait);
    CHECK(adm.waits.count == 1);
    CHECK(adm.waits.blockers[0].pool == use->pool && adm.waits.blockers[0].slot == use->slot);
    const auto refused = exec.stage(conflicting);
    CHECK(refused.error() == LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY);
    CHECK(refused.refused());
    CHECK(exec.state(llama_step_id{ exec.context_epoch(), s1.value().generation + 1 }) == LLAMA_STEP_STATE_EMPTY);

    // A step that writes no host output is not a conflict and does not touch the slab.
    auto prefill = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_NO_HOST));
    CHECK(prefill.ok());
    CHECK(exec.cancel_step(prefill.value()) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.state(prefill.value()) == LLAMA_STEP_STATE_RETIRED);

    // A second counted reader pins the same generation; the book counts both.
    llama_host_output_lease worker_pin = lease_root.value().fork_reader();
    CHECK(worker_pin.valid());
    CHECK(exec.lease_book()->output_active_reader_count_for(*use) == 2);
    CHECK(exec.total_active_host_leases() == 2);

    lease_root.value().release();
    CHECK(exec.active_host_lease_count(s1.value()) == 1);
    CHECK(exec.state(s1.value()) == LLAMA_STEP_STATE_CONSUMED);
    CHECK(exec.stage(conflicting).error() == LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY);

    // The old rows still read correctly while the conflicting write waits.
    int32_t n_vocab = 0;
    const float * row1 = worker_pin.full_logits_row(1, &n_vocab);
    CHECK(row1 != nullptr && n_vocab == 8 && row1[5] == 7.5f);

    worker_pin.release();
    CHECK(exec.active_host_lease_count(s1.value()) == 0);
    CHECK(!exec.has_active_host_readers());
    CHECK(exec.state(s1.value()) == LLAMA_STEP_STATE_RETIRED);

    llama_step_telemetry tel;
    CHECK(exec.telemetry(s1.value(), tel));
    CHECK(tel.host_taken_ns > 0 && tel.last_release_ns >= tel.host_taken_ns && tel.retired_ns >= tel.last_release_ns);

    // Storage is reusable only now.
    CHECK(exec.admission(conflicting).fit == llama_resource_fit::fits_hot);
    auto s2 = exec.stage(conflicting);
    CHECK(s2.ok());
    CHECK(exec.cancel_step(s2.value()) == LLAMA_STEP_ERR_NONE);

    // A lease may outlive its executor: the lease book it releases into lives as long as the record.
    llama_host_output_lease surviving_lease;
    {
        llama_step_executor short_exec;
        auto st = short_exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
        CHECK(st.ok());
        auto ft = short_exec.submit(st.value());
        CHECK(ft.ok());
        finish_logits_step(short_exec, st.value(), logits);
        auto lr = ft.value().await_host();
        CHECK(lr.ok());
        surviving_lease = std::move(lr.value());
    }
    CHECK(surviving_lease.valid());
    CHECK(surviving_lease.full_logits_row(0) != nullptr);
    surviving_lease.release();
    CHECK(!surviving_lease.valid());
}

// The unread result of a discarded or canceled step frees its storage; an unread live result is not a reader.
static void test_discard_and_unclaimed_cancel_free_storage() {
    llama_step_executor exec;
    std::vector<float> logits(16, 1.0f);

    // Early drop of an in-flight future is nonblocking; the storage frees when the result is published.
    auto s1 = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(s1.ok());
    {
        auto f1 = exec.submit(s1.value());
        CHECK(f1.ok());
    }
    CHECK(exec.state(s1.value()) == LLAMA_STEP_STATE_SUBMITTED);
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::gpu_writing);
    CHECK(exec.mark_h2d_complete(s1.value()) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.mark_compute_complete(s1.value()) == LLAMA_STEP_ERR_NONE);
    llama_step_host_payload p1;
    p1.n_vocab = 8;
    p1.n_rows  = 2;
    p1.full_logits = logits.data();
    p1.full_logits_cap = logits.size();
    CHECK(exec.mark_readback_ready(s1.value(), std::move(p1)) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.state(s1.value()) == LLAMA_STEP_STATE_RETIRED);
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::free);

    // Canceling a published but unclaimed result drops the delivery claim without a second terminal error.
    auto s2 = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(s2.ok());
    auto f2 = exec.submit(s2.value());
    CHECK(f2.ok());
    (void) finish_logits_step(exec, s2.value(), logits);
    CHECK(exec.state(s2.value()) == LLAMA_STEP_STATE_READBACK_READY);
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::awaiting_cpu_read);
    CHECK(exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS)).error() == LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY);
    CHECK(exec.cancel_step(s2.value()) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::free);
    CHECK(exec.state(s2.value()) == LLAMA_STEP_STATE_RETIRED);
    auto next = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(next.ok());
    CHECK(exec.cancel_step(next.value()) == LLAMA_STEP_ERR_NONE);
}

// Four ranks compute; rank 0 mirrors the D2H. The result is not published until the slowest rank is done.
static void test_delayed_final_rank_and_failure() {
    llama_step_executor exec;
    llama_step_plan plan = make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS, /*n_ranks=*/ 4, /*rb_mask=*/ 0x1);
    auto s1 = exec.stage(plan);
    CHECK(s1.ok());
    const llama_step_id id = s1.value();
    auto f1 = exec.submit(id);
    CHECK(f1.ok());

    for (uint32_t r = 0; r < 4; ++r) {
        CHECK(exec.record_rank_enqueue(id, r, 1000 + r * 100, 1050 + r * 100, true) == LLAMA_STEP_ERR_NONE);
        CHECK(exec.on_rank_h2d_complete(id, r, true, 2000 + r * 10) == LLAMA_STEP_ERR_NONE);
    }
    CHECK(exec.state(id) == LLAMA_STEP_STATE_H2D_COMPLETE);

    CHECK(exec.on_rank_compute_complete(id, 0, true, 5000, 1.2) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.on_rank_compute_complete(id, 1, true, 5100, 1.3) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.on_rank_compute_complete(id, 1, true, 5150, 1.3) == LLAMA_STEP_ERR_NONE); // duplicate
    CHECK(exec.on_rank_compute_complete(id, 2, true, 5200, 1.4) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.state(id) == LLAMA_STEP_STATE_H2D_COMPLETE);
    CHECK(!f1.value().compute_done());

    // The mirrored rank-0 copy finishes first: latched, but neither the step nor the storage is published.
    std::vector<float> logits(16, 2.0f);
    llama_step_host_payload p;
    p.n_vocab = 8;
    p.n_rows  = 2;
    p.full_logits = logits.data();
    p.full_logits_cap = logits.size();
    CHECK(exec.bind_host_payload(id, std::move(p)) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.on_rank_readback_complete(id, 0, true, 5250) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.state(id) == LLAMA_STEP_STATE_H2D_COMPLETE);
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::gpu_writing);
    CHECK(!exec.has_active_host_readers());
    CHECK(exec.stage(plan).error() == LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY);

    // Rank 3 finishes last: compute and then readback become visible, and the storage publishes with them.
    CHECK(exec.on_rank_compute_complete(id, 3, true, 5600, 1.8) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.state(id) == LLAMA_STEP_STATE_READBACK_READY);
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::awaiting_cpu_read);

    llama_step_telemetry tel;
    CHECK(exec.telemetry(id, tel));
    CHECK(tel.h2d_complete_ns <= tel.compute_complete_ns && tel.compute_complete_ns <= tel.readback_ready_ns);
    CHECK(tel.enqueue_skew_ns() == 350);   // 1350 - 1000
    CHECK(tel.compute_spread_ns() == 600); // 5600 - 5000

    f1.value().discard();
    CHECK(exec.state(id) == LLAMA_STEP_STATE_RETIRED);
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::free);

    // The slowest rank fails: the step fails, no result can be claimed, and the storage stays bound until drained.
    auto s2 = exec.stage(plan);
    CHECK(s2.ok());
    auto f2 = exec.submit(s2.value());
    CHECK(f2.ok());
    CHECK(exec.mark_h2d_complete(s2.value()) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.on_rank_compute_complete(s2.value(), 0, true, 6000) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.on_rank_compute_complete(s2.value(), 1, true, 6010) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.on_rank_compute_complete(s2.value(), 2, true, 6020) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.on_rank_compute_complete(s2.value(), 3, false, 6030) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.state(s2.value()) == LLAMA_STEP_STATE_FAILED);

    CHECK(exec.telemetry(s2.value(), tel));
    CHECK(tel.failed_rank_mask == (uint64_t(1) << 3));
    CHECK(f2.value().await_compute() == LLAMA_STEP_ERR_RANK_FAILURE);
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::gpu_writing);
    CHECK(exec.stage(plan).error() == LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY);
    CHECK(f2.value().await_host().error() == LLAMA_STEP_ERR_RANK_FAILURE);
    CHECK(exec.mark_drained(s2.value()) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.state(s2.value()) == LLAMA_STEP_STATE_RETIRED);
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::free);
    CHECK(exec.stage(plan).ok());
}

// Either every storage the step needs is bound, or none is.
static void test_all_or_nothing_admission() {
    llama_step_executor exec;

    // Step A pins the only device bank for a device consumer.
    llama_step_plan a = make_decode_plan(LLAMA_STEP_OUTPUT_NO_HOST);
    a.has_device_handoff = true;
    auto sa = exec.stage(a);
    CHECK(sa.ok());
    auto fa = exec.submit(sa.value());
    CHECK(fa.ok());
    auto hold = fa.value().take_device_handoff(0, 0, 1);
    CHECK(hold.ok());

    // Step B needs the bank (busy) and the full output slab (free): it is refused as a whole.
    llama_step_plan b = make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS);
    b.has_device_handoff = true;
    const llama_step_admission adm = exec.admission(b);
    CHECK(adm.fit == llama_resource_fit::must_wait);
    CHECK(adm.waits.count == 1 && adm.waits.blockers[0].pool == llama_resource_pool_kind::device_bank);
    CHECK(exec.stage(b).error() == LLAMA_STEP_ERR_RESOURCE_BUSY);
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::free); // nothing partially held

    // The free slab is still available to a plan that does not need the bank.
    auto c = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(c.ok());
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::gpu_writing);
    CHECK(exec.cancel_step(c.value()) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::free);

    // Once the consumer is done, the whole bundle binds.
    CHECK(exec.mark_h2d_complete(sa.value()) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.mark_compute_complete(sa.value()) == LLAMA_STEP_ERR_NONE);
    hold.value().release();
    auto sb = exec.stage(b);
    CHECK(sb.ok());
    CHECK(exec.cancel_step(sb.value()) == LLAMA_STEP_ERR_NONE);

    // A pool the book does not have is a cold growth need, not a wait.
    llama_lease_book bare(7u);
    llama_step_executor injected(&bare);
    CHECK(injected.lease_book() == &bare);
    CHECK(injected.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS)).error() == LLAMA_STEP_ERR_COLD_GROWTH_REQUIRED);
    {
        auto tok = bare.acquire_cold_growth_token(LLAMA_POOL_OUTPUT);
        CHECK(tok.has_value());
        CHECK(bare.add_output_slab_cold(*tok, /*full_vocab=*/ true, 4096, 8, false));
    }
    llama_step_plan sized = make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS);
    sized.output_bytes = 1u << 20; // larger than the slab
    CHECK(injected.stage(sized).error() == LLAMA_STEP_ERR_COLD_GROWTH_REQUIRED);
    sized.output_bytes = 1024;
    auto fits = injected.stage(sized);
    CHECK(fits.ok());
    CHECK(injected.output_resource_use(fits.value()).has_value());
    CHECK(injected.output_resource_use(fits.value())->domain == 7u);
    CHECK(injected.cancel_step(fits.value()) == LLAMA_STEP_ERR_NONE);
}

static void test_repeated_device_feeds_do_not_reuse_a_live_bank() {
    llama_lease_book book(7);
    {
        auto growth = book.acquire_cold_growth_token(LLAMA_POOL_DEVICE_BANK);
        CHECK(growth.has_value());
        CHECK(book.add_device_bank_cold(*growth, 1, 1, 1));
        CHECK(book.add_device_bank_cold(*growth, 1, 1, 1));
    }
    {
        auto growth = book.acquire_cold_growth_token(LLAMA_POOL_OUTPUT);
        CHECK(growth.has_value());
        CHECK(book.add_output_slab_cold(*growth, true, 4096, 8, false));
    }
    llama_step_executor exec(&book);
    auto feed = make_decode_plan(LLAMA_STEP_OUTPUT_NO_HOST);
    feed.has_device_handoff = true;
    auto draft = make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS);
    draft.has_device_handoff = true;

    const auto first = exec.stage(feed);
    CHECK(first.ok());
    auto producer = exec.submit(first.value());
    CHECK(producer.ok());
    auto held = producer.value().take_device_handoff(0, 0, 1);
    CHECK(held.ok());
    CHECK(exec.mark_h2d_complete(first.value()) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.mark_compute_complete(first.value()) == LLAMA_STEP_ERR_NONE);

    // A consumer holds the first bank. While the second producer is pending, neither bank is writable.
    for (int i = 0; i < 4; ++i) {
        const auto staged = exec.stage(feed);
        CHECK(staged.ok());
        auto ready = exec.submit(staged.value());
        CHECK(ready.ok());
        CHECK(exec.stage(draft).error() == LLAMA_STEP_ERR_RESOURCE_BUSY);
        CHECK(book.output_state(true, 0) == llama_output_slab_state::free);
        CHECK(exec.mark_h2d_complete(staged.value()) == LLAMA_STEP_ERR_NONE);
        CHECK(exec.mark_compute_complete(staged.value()) == LLAMA_STEP_ERR_NONE);
        CHECK(ready.value().await_compute() == LLAMA_STEP_ERR_NONE);
        CHECK(exec.active_device_lease_count(first.value()) == 1);
    }

    // All feeds completed, so the other bank can now hold an output-producing draft.
    const auto staged = exec.stage(draft);
    CHECK(staged.ok());
    auto issued = exec.submit(staged.value());
    CHECK(issued.ok());
    std::vector<float> logits(16, 2.0f);
    finish_logits_step(exec, staged.value(), logits);
    auto ready = issued.value().await_host();
    CHECK(ready.ok() && ready.value().full_logits_row(0)[0] == 2.0f);
    CHECK(exec.active_device_lease_count(first.value()) == 1);
    held.value().release();
    CHECK(exec.state(first.value()) == LLAMA_STEP_STATE_RETIRED);
}

// submit() returns before the producer finishes; the wait runs on the caller's side after issue.
static void test_submit_returns_before_completion() {
    llama_step_executor exec;
    std::vector<float> logits(16, 3.0f);

    std::mutex mtx;
    std::condition_variable cv;
    bool entered = false;
    bool gate    = false;

    const auto make_waiter = [&](llama_step_id id, bool with_readback) {
        return [&, id, with_readback]() {
            {
                std::unique_lock<std::mutex> lock(mtx);
                entered = true;
                cv.notify_all();
                cv.wait(lock, [&] { return gate; });
            }
            CHECK(exec.mark_h2d_complete(id) == LLAMA_STEP_ERR_NONE);
            CHECK(exec.mark_compute_complete(id) == LLAMA_STEP_ERR_NONE);
            if (with_readback) {
                llama_step_host_payload p;
                p.n_vocab = 8;
                p.n_rows  = 2;
                p.full_logits = logits.data();
                p.full_logits_cap = logits.size();
                CHECK(exec.mark_readback_ready(id, std::move(p)) == LLAMA_STEP_ERR_NONE);
            }
        };
    };

    // A host step: submission returns while the step is still in Submitted and no host data exists.
    auto s = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(s.ok());
    auto f = exec.submit(s.value(), make_waiter(s.value(), true));
    CHECK(f.ok());
    CHECK(f.value().state() == LLAMA_STEP_STATE_SUBMITTED);
    CHECK(!f.value().compute_done());
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::gpu_writing);

    std::atomic<bool> returned{false};
    llama_step_error compute_err = LLAMA_STEP_ERR_BACKEND_ERROR;
    std::thread waiter_thread([&]() {
        compute_err = f.value().await_compute();
        returned.store(true);
    });
    {
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [&] { return entered; });
    }
    // The waiter is inside the producer wait and the gate is closed: the compute wait cannot have returned.
    CHECK(!returned.load());
    CHECK(f.value().state() == LLAMA_STEP_STATE_SUBMITTED);
    CHECK(!exec.has_active_host_readers());
    {
        std::lock_guard<std::mutex> lock(mtx);
        gate = true;
    }
    cv.notify_all();
    waiter_thread.join();
    CHECK(returned.load());
    CHECK(compute_err == LLAMA_STEP_ERR_NONE);

    // await_compute claimed nothing; the host wait now returns the lease at once.
    CHECK(f.value().state() == LLAMA_STEP_STATE_READBACK_READY);
    CHECK(!exec.has_active_host_readers());
    auto lease = f.value().await_host();
    CHECK(lease.ok());
    CHECK(exec.state(s.value()) == LLAMA_STEP_STATE_CONSUMED);
    CHECK(exec.has_active_host_readers());
    lease.value().release();
    CHECK(exec.state(s.value()) == LLAMA_STEP_STATE_RETIRED);

    // A no-output step waits on its own compute without a host copy or an output slab.
    {
        std::lock_guard<std::mutex> lock(mtx);
        entered = false;
        gate    = true;
    }
    auto np = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_NO_HOST));
    CHECK(np.ok());
    auto nf = exec.submit(np.value(), make_waiter(np.value(), false));
    CHECK(nf.ok());
    CHECK(nf.value().state() == LLAMA_STEP_STATE_SUBMITTED);
    CHECK(nf.value().await_compute() == LLAMA_STEP_ERR_NONE);
    CHECK(exec.state(np.value()) == LLAMA_STEP_STATE_RETIRED);
    CHECK(exec.lease_book()->output_state(true, 0) == llama_output_slab_state::free);
}

static void test_row_map_and_aux_rows() {
    llama_step_executor exec;
    llama_step_plan plan = make_decode_plan(LLAMA_STEP_OUTPUT_AUX);
    plan.n_outputs = 3;
    plan.aux_flags = LLAMA_STEP_AUX_EMBD | LLAMA_STEP_AUX_EMBD_SEQ;
    // Output rows come from batch rows 5, 2 and 9 (logical rows 0, 1, 2).
    plan.rows = {
        { 1, 10, 1, 0, 5, 0, 10, LLAMA_STEP_OUTPUT_AUX },
        { 1, 11, 1, 1, 2, 1, 11, LLAMA_STEP_OUTPUT_AUX },
        { 1, 12, 1, 2, 9, 2, 12, LLAMA_STEP_OUTPUT_AUX },
    };
    auto s = exec.stage(plan);
    CHECK(s.ok());
    auto f = exec.submit(s.value());
    CHECK(f.ok());
    CHECK(exec.mark_h2d_complete(s.value()) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.mark_compute_complete(s.value()) == LLAMA_STEP_ERR_NONE);

    std::vector<float> embd = { 1, 2,  3, 4,  5, 6 };
    llama_step_host_payload p;
    p.n_rows         = 3;
    p.aux_embd       = embd.data();
    p.aux_embd_width = 2;
    p.aux_seq_ids    = { 1, 2 };
    p.aux_seq_embd   = { 10, 20, 30,  40, 50, 60 };
    p.aux_seq_width  = 3;
    CHECK(exec.mark_readback_ready(s.value(), std::move(p)) == LLAMA_STEP_ERR_NONE);
    auto lease = f.value().await_host();
    CHECK(lease.ok());

    CHECK(lease.value().row_for_batch_idx(5) == 0);
    CHECK(lease.value().row_for_batch_idx(2) == 1);
    CHECK(lease.value().row_for_batch_idx(9) == 2);
    CHECK(lease.value().row_for_batch_idx(0) == -1);   // a batch row with no output
    CHECK(lease.value().row_for_batch_idx(100) == -1);
    CHECK(lease.value().row_for_batch_idx(-1) == -1);
    const llama_step_row_meta * meta = lease.value().row_meta(1);
    CHECK(meta != nullptr && meta->batch_idx == 2 && meta->committed_frontier == 11);

    size_t width = 0;
    const float * e = lease.value().aux_row(LLAMA_STEP_AUX_EMBD, 2, &width);
    CHECK(e != nullptr && width == 2 && e[0] == 5.0f && e[1] == 6.0f);

    const float * pooled = lease.value().seq_embedding(2, &width);
    CHECK(pooled != nullptr && width == 3 && pooled[0] == 40.0f && pooled[2] == 60.0f);
    CHECK(lease.value().seq_embedding(7) == nullptr);

    // The frozen rows of a published step cannot be read through a forged or released lease.
    llama_host_output_lease moved = std::move(lease.value());
    CHECK(moved.valid());
    CHECK(!lease.value().valid());
    CHECK(lease.value().row_for_batch_idx(5) == -1);
    moved.release();
    CHECK(moved.row_for_batch_idx(5) == -1);
}

static void test_compact_verify_and_mixed_fallback() {
    llama_step_executor exec;
    llama_step_plan plan = make_decode_plan(LLAMA_STEP_OUTPUT_COMPACT_VERIFY);
    plan.n_outputs    = 4;
    plan.exact_greedy = true;

    auto s = exec.stage(plan);
    CHECK(s.ok());
    // Compact verdicts live in the compact slab, independent from the full-vocabulary slab.
    CHECK(exec.output_resource_use(s.value())->pool == llama_resource_pool_kind::output_compact);
    CHECK(exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS)).ok());
    auto f = exec.submit(s.value());
    CHECK(f.ok());
    CHECK(exec.mark_h2d_complete(s.value()) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.mark_compute_complete(s.value()) == LLAMA_STEP_ERR_NONE);

    llama_step_host_payload p;
    p.n_rows = 4;
    p.compact_verdicts = {
        { 0, 0, 10, 0.0f, false },
        { 0, 1, 99, 0.0f, false },
        { 0, 2, 40, 0.0f, false },
        { 0, 3, 50, 0.0f, false },
    };
    CHECK(exec.mark_readback_ready(s.value(), std::move(p)) == LLAMA_STEP_ERR_NONE);

    auto lease = f.value().await_host();
    CHECK(lease.ok());
    CHECK(lease.value().full_logits_row(0) == nullptr);

    const llama_token draft1[3] = { 10, 20, 30 };
    llama_compact_verify_seq_verdict v1;
    CHECK(lease.value().evaluate_compact_verify_seq(0, draft1, 3, 10, v1));
    CHECK(v1.n_matched == 1 && v1.n_real_matched == 1);
    CHECK(v1.has_next_token && v1.next_token == 99 && !v1.all_draft_matched);

    const llama_token draft2[3] = { 10, 99, 40 };
    llama_compact_verify_seq_verdict v2;
    CHECK(lease.value().evaluate_compact_verify_seq(0, draft2, 3, 10, v2));
    CHECK(v2.n_matched == 3 && v2.n_real_matched == 3);
    CHECK(v2.has_next_token && v2.next_token == 50 && v2.all_draft_matched);

    llama_compact_verify_seq_verdict v3;
    CHECK(lease.value().evaluate_compact_verify_seq(0, draft2, 3, 2, v3));
    CHECK(v3.n_matched == 2 && !v3.has_next_token);

    const uint8_t pad[3] = { 0, 1, 0 };
    llama_compact_verify_seq_verdict v4;
    CHECK(lease.value().evaluate_compact_verify_seq(0, draft2, 3, 10, v4, pad));
    CHECK(v4.n_matched == 3 && v4.n_real_matched == 2 && v4.has_next_token && v4.next_token == 50);

    lease.value().release();
    CHECK(exec.state(s.value()) == LLAMA_STEP_STATE_RETIRED);
}

static void test_mixed_batch_reads_each_row_by_its_kind() {
    llama_step_executor exec;
    llama_step_plan mix = make_decode_plan(LLAMA_STEP_OUTPUT_MIXED);
    mix.n_outputs = 2;
    mix.rows = {
        { 1, 10, 1, 0, 0, 0, 10, LLAMA_STEP_OUTPUT_COMPACT_VERIFY },
        { 2, 20, 1, 1, 1, 1, 20, LLAMA_STEP_OUTPUT_FULL_LOGITS },
    };
    auto sm = exec.stage(mix);
    CHECK(sm.ok());
    auto fm = exec.submit(sm.value());
    CHECK(fm.ok());
    CHECK(exec.mark_h2d_complete(sm.value()) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.mark_compute_complete(sm.value()) == LLAMA_STEP_ERR_NONE);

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
    CHECK(exec.mark_readback_ready(sm.value(), std::move(pm)) == LLAMA_STEP_ERR_NONE);
    auto mlease = fm.value().await_host();
    CHECK(mlease.ok());

    llama_compact_verdict cv;
    CHECK(mlease.value().read_compact_verdict(0, cv) && cv.target_token == 77);
    CHECK(mlease.value().full_logits_row(0) == nullptr);
    const float * r1 = mlease.value().full_logits_row(1);
    CHECK(r1 != nullptr && r1[5] == 4.25f);
    mlease.value().release();
    CHECK(exec.state(sm.value()) == LLAMA_STEP_STATE_RETIRED);
}

// Explicit await_host drives the bound producer wait and returns a lease.
static void test_await_host_drives_producer() {
    llama_step_executor exec;
    std::vector<float> logits(16, 1.0f);
    auto s = exec.stage(make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS));
    CHECK(s.ok());
    const llama_step_id id = s.value();
    auto f = exec.submit(id, [&]() {
        CHECK(exec.mark_h2d_complete(id) == LLAMA_STEP_ERR_NONE);
        CHECK(exec.mark_compute_complete(id) == LLAMA_STEP_ERR_NONE);
        llama_step_host_payload p;
        p.n_vocab = 8;
        p.n_rows  = 2;
        p.full_logits = logits.data();
        p.full_logits_cap = logits.size();
        CHECK(exec.mark_readback_ready(id, std::move(p)) == LLAMA_STEP_ERR_NONE);
    });
    CHECK(f.ok());
    auto lease = f.value().await_host();
    CHECK(lease.ok());
    CHECK(exec.state(id) == LLAMA_STEP_STATE_CONSUMED);
    lease.value().release();
    CHECK(exec.state(id) == LLAMA_STEP_STATE_RETIRED);
}

static void test_repeated_steps_retire_without_a_consumer_queue() {
    llama_step_executor exec;
    const auto plan = make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS);
    std::vector<float> logits(16, 1.0f);
    constexpr int keep_recent = 16;
    llama_step_id first{};
    for (int i = 0; i < 4096; ++i) {
        const auto staged = exec.stage(plan);
        CHECK(staged.ok());
        if (i == 0) {
            first = staged.value();
        }
        auto submitted = exec.submit(staged.value());
        CHECK(submitted.ok());
        auto & future = submitted.value();
        if (i % 2 == 0) {
            future.discard();
        }
        CHECK(exec.mark_h2d_complete(staged.value()) == LLAMA_STEP_ERR_NONE);
        CHECK(exec.mark_compute_complete(staged.value()) == LLAMA_STEP_ERR_NONE);
        llama_step_host_payload payload;
        payload.n_vocab = 8;
        payload.n_rows = 2;
        payload.full_logits = logits.data();
        payload.full_logits_cap = logits.size();
        CHECK(exec.mark_readback_ready(staged.value(), std::move(payload)) == LLAMA_STEP_ERR_NONE);
        if (i % 2 != 0) {
            auto lease = future.await_host();
            CHECK(lease.ok());
            CHECK(lease.value().full_logits_row(0)[0] == 1.0f);
        }
        CHECK(exec.state(staged.value()) == LLAMA_STEP_STATE_RETIRED);
        exec.prune_retired(keep_recent);
        if (i >= keep_recent) {
            CHECK(exec.state({first.context_epoch, staged.value().generation - keep_recent}) == LLAMA_STEP_STATE_EMPTY);
            CHECK(exec.state({first.context_epoch, staged.value().generation - keep_recent + 1}) == LLAMA_STEP_STATE_RETIRED);
        }
    }
    CHECK(exec.state(first) == LLAMA_STEP_STATE_EMPTY);

    // A held result pins its own slab, not the history of unrelated NO_HOST steps.
    const auto held_step = exec.stage(plan);
    CHECK(held_step.ok());
    auto held_future = exec.submit(held_step.value());
    CHECK(held_future.ok());
    finish_logits_step(exec, held_step.value(), logits);
    auto held = held_future.value().await_host();
    CHECK(held.ok());

    const auto no_host = make_decode_plan(LLAMA_STEP_OUTPUT_NO_HOST);
    for (int i = 0; i < 256; ++i) {
        const auto st = exec.stage(no_host);
        CHECK(st.ok());
        auto ft = exec.submit(st.value());
        CHECK(ft.ok());
        CHECK(exec.mark_h2d_complete(st.value()) == LLAMA_STEP_ERR_NONE);
        CHECK(exec.mark_compute_complete(st.value()) == LLAMA_STEP_ERR_NONE);
        CHECK(ft.value().await_compute() == LLAMA_STEP_ERR_NONE);
        exec.prune_retired(keep_recent);
        if (i >= keep_recent) {
            CHECK(exec.state({first.context_epoch, st.value().generation - keep_recent}) == LLAMA_STEP_STATE_EMPTY);
        }
    }
    CHECK(exec.state(held_step.value()) == LLAMA_STEP_STATE_CONSUMED);
    CHECK(held.value().full_logits_row(0)[0] == 1.0f);
    held.value().release();
    exec.prune_retired(keep_recent);
    CHECK(exec.state(held_step.value()) == LLAMA_STEP_STATE_EMPTY);
}

static void test_failed_step_drain_waits_for_device_reader() {
    llama_step_executor exec;
    llama_step_plan plan = make_decode_plan(LLAMA_STEP_OUTPUT_FULL_LOGITS);
    plan.has_device_handoff = true;

    auto s1 = exec.stage(plan);
    CHECK(s1.ok());
    auto f1 = exec.submit(s1.value());
    CHECK(f1.ok());

    auto dev_lease = exec.acquire_device_handoff(s1.value(), 0, 0, 2);
    CHECK(dev_lease.ok());

    CHECK(exec.fail_step(s1.value(), LLAMA_STEP_STAGE_COMPUTE, LLAMA_STEP_ERR_BACKEND_ERROR,
            LLAMA_STEP_RECOVERY_RETRYABLE, -3) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.mark_drained(s1.value()) == LLAMA_STEP_ERR_LEASES_ACTIVE);
    CHECK(exec.state(s1.value()) == LLAMA_STEP_STATE_FAILED);
    CHECK(!exec.result_wanted(s1.value()));

    auto busy = exec.stage(plan);
    CHECK(!busy.ok() && busy.error() == LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY);

    dev_lease.value().release();
    CHECK(exec.mark_drained(s1.value()) == LLAMA_STEP_ERR_NONE);
    CHECK(exec.state(s1.value()) == LLAMA_STEP_STATE_RETIRED);

    auto s2 = exec.stage(plan);
    CHECK(s2.ok());
    CHECK(exec.cancel_step(s2.value()) == LLAMA_STEP_ERR_NONE);
}

int main() {
    test_repeated_steps_retire_without_a_consumer_queue();
    test_failed_step_drain_waits_for_device_reader();
    test_transition_table();
    test_forbidden_transitions_and_invalid_plans();
    test_stale_completion_cannot_publish_a_new_result();
    test_no_output_prefill_and_dspark_device_handoff();
    test_device_handoff_after_compute_complete();
    test_held_reader_blocks_reuse_and_rows_stay_readable();
    test_discard_and_unclaimed_cancel_free_storage();
    test_delayed_final_rank_and_failure();
    test_all_or_nothing_admission();
    test_repeated_device_feeds_do_not_reuse_a_live_bank();
    test_submit_returns_before_completion();
    test_row_map_and_aux_rows();
    test_compact_verify_and_mixed_fallback();
    test_mixed_batch_reads_each_row_by_its_kind();
    test_await_host_drives_producer();
    std::printf("test-step-future: all checks passed\n");
    return 0;
}
