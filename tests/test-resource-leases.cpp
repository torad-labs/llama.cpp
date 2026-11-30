#include "llama-resource-leases.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <variant>

static void check(bool cond, const char * expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, line, expr);
        std::abort();
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

static void test_upload_slab_fsm() {
    // Exhaustive 3x3 transition matrix check.
    const llama_upload_slab_state states[] = {
        llama_upload_slab_state::free,
        llama_upload_slab_state::cpu_writing,
        llama_upload_slab_state::h2d_inflight,
    };
    for (auto from : states) {
        for (auto to : states) {
            const bool legal =
                (from == llama_upload_slab_state::free         && to == llama_upload_slab_state::cpu_writing)  ||
                (from == llama_upload_slab_state::cpu_writing  && to == llama_upload_slab_state::h2d_inflight) ||
                (from == llama_upload_slab_state::cpu_writing  && to == llama_upload_slab_state::free)         ||
                (from == llama_upload_slab_state::h2d_inflight && to == llama_upload_slab_state::free);
            CHECK(llama_upload_slab_can_transition(from, to) == legal);
        }
    }

    // Fixed power-of-two size class rounding (256 KiB .. 32 MiB).
    CHECK(llama_upload_slab_class_bytes(0) == 256u * 1024u);
    CHECK(llama_upload_slab_class_bytes(1) == 256u * 1024u);
    CHECK(llama_upload_slab_class_bytes(256u * 1024u) == 256u * 1024u);
    CHECK(llama_upload_slab_class_bytes(256u * 1024u + 1u) == 512u * 1024u);
    CHECK(llama_upload_slab_class_bytes(32u * 1024u * 1024u) == 32u * 1024u * 1024u);
    CHECK(llama_upload_slab_class_bytes(32u * 1024u * 1024u + 1u) == 0u);
    CHECK(llama_upload_slab_class_index(256u * 1024u) == 0);
    CHECK(llama_upload_slab_class_index(32u * 1024u * 1024u) == 7);
    CHECK(llama_upload_slab_class_index(32u * 1024u * 1024u + 1u) == -1);

    // Slot transitions, 4-rank H2D receipt accumulation, and stale generation rejection.
    llama_upload_slab_slot sl;
    sl.class_bytes = 256u * 1024u;
    CHECK(!sl.seal_h2d()); // forbidden from Free
    CHECK(!sl.abort_cpu_write()); // forbidden from Free
    CHECK(!sl.begin_cpu_write(512u * 1024u, 1, 0xFu)); // exceeds fixed class

    // Pre-issue abort: Free -> CpuWriting -> Free.
    CHECK(sl.begin_cpu_write(64u * 1024u, 1, 0xFu));
    CHECK(sl.state == llama_upload_slab_state::cpu_writing);
    CHECK(!sl.begin_cpu_write(64u * 1024u, 2, 0xFu)); // already writing
    CHECK(sl.abort_cpu_write());
    CHECK(sl.state == llama_upload_slab_state::free);

    // Normal 4-rank H2D lifecycle: Free -> CpuWriting -> H2DInFlight -> Free.
    CHECK(sl.begin_cpu_write(128u * 1024u, 2, 0xFu));
    const uint64_t gen = sl.use_gen;
    CHECK(!sl.observe_h2d_done(0xFu, gen)); // forbidden while CpuWriting
    CHECK(sl.seal_h2d());
    CHECK(sl.state == llama_upload_slab_state::h2d_inflight);
    CHECK(!sl.abort_cpu_write()); // forbidden once H2DInFlight
    CHECK(!sl.observe_h2d_done(0xFu, gen - 1)); // stale generation rejected

    // Partial rank completions keep slab H2DInFlight until all 4 ranks finish.
    CHECK(sl.observe_h2d_done(0x1u, gen));
    CHECK(sl.state == llama_upload_slab_state::h2d_inflight);
    CHECK(sl.observe_h2d_done(0x6u, gen));
    CHECK(sl.state == llama_upload_slab_state::h2d_inflight);
    CHECK(sl.observe_h2d_done(0x8u, gen));
    CHECK(sl.state == llama_upload_slab_state::free);
}

static void test_device_bank_fsm() {
    // Exhaustive 3x3 transition matrix check.
    const llama_device_bank_state states[] = {
        llama_device_bank_state::free,
        llama_device_bank_state::bound_to_step,
        llama_device_bank_state::gpu_reading,
    };
    for (auto from : states) {
        for (auto to : states) {
            const bool legal =
                (from == llama_device_bank_state::free          && to == llama_device_bank_state::bound_to_step) ||
                (from == llama_device_bank_state::bound_to_step && to == llama_device_bank_state::gpu_reading)   ||
                (from == llama_device_bank_state::bound_to_step && to == llama_device_bank_state::free)          ||
                (from == llama_device_bank_state::gpu_reading   && to == llama_device_bank_state::free);
            CHECK(llama_device_bank_can_transition(from, to) == legal);
        }
    }

    llama_device_bank_slot bank;
    bank.capacity_bytes = 16u * 1024u * 1024u;
    CHECK(!bank.begin_gpu_read()); // forbidden from Free
    CHECK(bank.bind_to_step(10, 0xFu));
    CHECK(bank.state == llama_device_bank_state::bound_to_step);
    CHECK(!bank.bump_address_epoch()); // forbidden while BoundToStep
    CHECK(bank.add_downstream_reader());
    CHECK(!bank.abort_bind()); // downstream reader still attached
    CHECK(bank.begin_gpu_read());
    CHECK(bank.state == llama_device_bank_state::gpu_reading);
    CHECK(!bank.bump_address_epoch()); // forbidden while GpuReading
    CHECK(!bank.abort_bind()); // forbidden once GpuReading

    // ComputeDone on all ranks cannot free bank while downstream draft/D2H reader holds it.
    CHECK(bank.observe_compute_done(0xFu, bank.use_gen));
    CHECK(bank.state == llama_device_bank_state::gpu_reading);
    CHECK(bank.release_downstream_reader());
    CHECK(bank.state == llama_device_bank_state::free);
    CHECK(bank.bump_address_epoch());
    CHECK(bank.address_epoch == 2);
}

static void test_output_slab_fsm() {
    // Exhaustive 4x4 transition matrix check.
    const llama_output_slab_state states[] = {
        llama_output_slab_state::free,
        llama_output_slab_state::gpu_writing,
        llama_output_slab_state::awaiting_cpu_read,
        llama_output_slab_state::cpu_reading,
    };
    for (auto from : states) {
        for (auto to : states) {
            const bool legal =
                (from == llama_output_slab_state::free              && to == llama_output_slab_state::gpu_writing)       ||
                (from == llama_output_slab_state::gpu_writing       && to == llama_output_slab_state::awaiting_cpu_read) ||
                (from == llama_output_slab_state::gpu_writing       && to == llama_output_slab_state::free)              ||
                (from == llama_output_slab_state::awaiting_cpu_read && to == llama_output_slab_state::cpu_reading)       ||
                (from == llama_output_slab_state::awaiting_cpu_read && to == llama_output_slab_state::free)              ||
                (from == llama_output_slab_state::cpu_reading       && to == llama_output_slab_state::cpu_reading)       ||
                (from == llama_output_slab_state::cpu_reading       && to == llama_output_slab_state::awaiting_cpu_read) ||
                (from == llama_output_slab_state::cpu_reading       && to == llama_output_slab_state::free);
            CHECK(llama_output_slab_can_transition(from, to) == legal);
        }
    }

    llama_lease_book book(0);
    auto tok = book.acquire_cold_growth_token();
    CHECK(tok.has_value());
    CHECK(book.add_output_slab_cold(*tok, /*full_vocab=*/ true, 4u * 1024u * 1024u, 32, true));

    // Start GPU write (issued).
    auto u = book.begin_output_write(/*full_vocab=*/ true, 0, 100, 0x3u);
    CHECK(u.has_value());
    CHECK(book.output_state(true, 0) == llama_output_slab_state::gpu_writing);
    CHECK(!book.abort_output_write(true, 0, u->use_gen)); // forbidden once issued
    CHECK(!book.acquire_output_read_lease(true, 0, u->use_gen).has_value()); // forbidden while GpuWriting

    // ComputeDone alone is insufficient without ReadbackDone + finalize.
    CHECK(book.observe(llama_backend_publisher::make(*u, llama_backend_fact::compute_done, 0x3u)));
    CHECK(book.output_state(true, 0) == llama_output_slab_state::gpu_writing);
    CHECK(book.observe(llama_backend_publisher::make(*u, llama_backend_fact::readback_done, 0x1u)));
    CHECK(book.output_state(true, 0) == llama_output_slab_state::gpu_writing);
    CHECK(book.observe(llama_backend_publisher::make(*u, llama_backend_fact::readback_done, 0x2u)));
    CHECK(book.output_state(true, 0) == llama_output_slab_state::gpu_writing); // not finalized yet
    CHECK(book.finalize_output_host_view(true, 0, u->use_gen));
    CHECK(book.output_state(true, 0) == llama_output_slab_state::awaiting_cpu_read);

    // Two concurrent counted CPU readers; dropping delivery claim must NOT free while readers live.
    auto r1 = book.acquire_output_read_lease(true, 0, u->use_gen);
    auto r2 = book.acquire_output_read_lease(true, 0, u->use_gen);
    CHECK(r1.has_value() && r2.has_value());
    CHECK(book.output_state(true, 0) == llama_output_slab_state::cpu_reading);
    CHECK(book.output_active_reader_count(true, 0) == 2);
    CHECK(!book.begin_output_write(true, 0, 101, 0x3u).has_value()); // blocked by CPU readers

    // Drop publisher delivery claim while readers are active: slab stays CpuReading.
    CHECK(book.drop_output_delivery_claim(true, 0, u->use_gen));
    CHECK(book.output_state(true, 0) == llama_output_slab_state::cpu_reading);

    r1->release();
    CHECK(book.output_state(true, 0) == llama_output_slab_state::cpu_reading);
    CHECK(book.output_active_reader_count(true, 0) == 1);

    // Last reader drops -> Free (both ComputeDone+ReadbackDone AND 0 readers AND 0 delivery claims).
    r2->release();
    CHECK(book.output_state(true, 0) == llama_output_slab_state::free);
    CHECK(book.output_active_reader_count(true, 0) == 0);

    // Early delivery-claim drop during GpuWriting does NOT shortcut GpuWriting.
    auto u2 = book.begin_output_write(true, 0, 102, 0x1u);
    CHECK(u2.has_value());
    CHECK(book.drop_output_delivery_claim(true, 0, u2->use_gen));
    CHECK(book.output_state(true, 0) == llama_output_slab_state::gpu_writing);
    CHECK(book.observe(llama_backend_publisher::make(*u2, llama_backend_fact::compute_done, 0x1u)));
    CHECK(book.observe(llama_backend_publisher::make(*u2, llama_backend_fact::readback_done, 0x1u)));
    CHECK(book.finalize_output_host_view(true, 0, u2->use_gen));
    CHECK(book.output_state(true, 0) == llama_output_slab_state::free);
}

static void test_snapshot_source_fsm_and_budget() {
    // Exhaustive 3x3 transition matrix check.
    const llama_snapshot_source_state states[] = {
        llama_snapshot_source_state::live_mutable,
        llama_snapshot_source_state::snapshot_pinned,
        llama_snapshot_source_state::d2h_copy_inflight,
    };
    for (auto from : states) {
        for (auto to : states) {
            const bool legal =
                (from == llama_snapshot_source_state::live_mutable      && to == llama_snapshot_source_state::snapshot_pinned)   ||
                (from == llama_snapshot_source_state::snapshot_pinned   && to == llama_snapshot_source_state::d2h_copy_inflight) ||
                (from == llama_snapshot_source_state::snapshot_pinned   && to == llama_snapshot_source_state::live_mutable)      ||
                (from == llama_snapshot_source_state::d2h_copy_inflight && to == llama_snapshot_source_state::live_mutable);
            CHECK(llama_snapshot_source_can_transition(from, to) == legal);
        }
    }

    llama_snapshot_pin_table pins;
    llama_lease_book book(0);
    book.attach_pin_table(&pins);
    auto tok = book.acquire_cold_growth_token();
    CHECK(tok.has_value());
    CHECK(book.configure_snapshot_budget_cold(*tok, /*byte_budget=*/ 16u * 1024u * 1024u, /*max_saves=*/ 2u));
    CHECK(book.add_snapshot_slots_cold(*tok, 2u));

    // Pin 10 MiB on cells [100, 200).
    CHECK(book.query_snapshot_capacity(10u * 1024u * 1024u) == llama_resource_fit::fits_hot);
    auto p1 = book.try_pin_snapshot(/*seq=*/ 3, /*strm=*/ 0, 100, 200, 10u * 1024u * 1024u, 1, 1u);
    CHECK(p1.has_value());
    CHECK(book.snapshot_state(p1->target().slot) == llama_snapshot_source_state::snapshot_pinned);
    CHECK(book.snapshot_inflight_bytes() == 10u * 1024u * 1024u);
    CHECK(pins.is_cell_pinned(0, 150));
    CHECK(!pins.is_cell_pinned(0, 200));

    // 8 MiB second concurrent save exceeds remaining 6 MiB budget -> MustWait (protects Q8 AR headroom).
    CHECK(book.query_snapshot_capacity(8u * 1024u * 1024u) == llama_resource_fit::must_wait);
    CHECK(!book.try_pin_snapshot(4, 0, 200, 300, 8u * 1024u * 1024u, 2, 1u).has_value());

    // 6 MiB second save fits budget -> succeeds, then 3rd save blocked by max_saves=2.
    auto p2 = book.try_pin_snapshot(4, 0, 200, 300, 6u * 1024u * 1024u, 3, 1u);
    CHECK(p2.has_value());
    CHECK(book.snapshot_active_saves() == 2u);
    CHECK(book.query_snapshot_capacity(1024u) == llama_resource_fit::must_wait);

    // Pre-issue cancel of p2 returns bytes and unpins cells [200, 300).
    p2->release();
    CHECK(book.snapshot_active_saves() == 1u);
    CHECK(book.snapshot_inflight_bytes() == 10u * 1024u * 1024u);
    CHECK(!pins.is_cell_pinned(0, 250));

    // Start D2H on p1: dropping host lease while D2HInFlight must NOT prematurely unpin source!
    CHECK(book.begin_snapshot_d2h(*p1));
    CHECK(book.snapshot_state(p1->target().slot) == llama_snapshot_source_state::d2h_copy_inflight);
    const llama_resource_use p1_use = p1->target();
    p1->release();
    CHECK(book.snapshot_state(p1_use.slot) == llama_snapshot_source_state::d2h_copy_inflight);
    CHECK(pins.is_cell_pinned(0, 150));

    // SnapshotCopyDone receipt completes D2H -> LiveMutable, frees budget and pin table entry.
    CHECK(book.observe(llama_backend_publisher::make(p1_use, llama_backend_fact::snapshot_copy_done, 1u)));
    CHECK(book.snapshot_state(p1_use.slot) == llama_snapshot_source_state::live_mutable);
    CHECK(book.snapshot_inflight_bytes() == 0u);
    CHECK(!pins.is_cell_pinned(0, 150));
    CHECK(!pins.has_active_pins());
}

static void test_graph_exec_fsm() {
    // Exhaustive 7x7 transition matrix check.
    const llama_graph_exec_state states[] = {
        llama_graph_exec_state::empty,
        llama_graph_exec_state::capturing,
        llama_graph_exec_state::ready,
        llama_graph_exec_state::executing,
        llama_graph_exec_state::donor_updating,
        llama_graph_exec_state::retiring,
        llama_graph_exec_state::destroyed,
    };
    for (auto from : states) {
        for (auto to : states) {
            const bool legal =
                (from == llama_graph_exec_state::empty          && (to == llama_graph_exec_state::capturing || to == llama_graph_exec_state::destroyed)) ||
                (from == llama_graph_exec_state::capturing      && (to == llama_graph_exec_state::ready || to == llama_graph_exec_state::retiring)) ||
                (from == llama_graph_exec_state::ready          && (to == llama_graph_exec_state::executing || to == llama_graph_exec_state::donor_updating || to == llama_graph_exec_state::retiring)) ||
                (from == llama_graph_exec_state::executing      && (to == llama_graph_exec_state::ready || to == llama_graph_exec_state::retiring)) ||
                (from == llama_graph_exec_state::donor_updating && (to == llama_graph_exec_state::ready || to == llama_graph_exec_state::retiring)) ||
                (from == llama_graph_exec_state::retiring       && to == llama_graph_exec_state::destroyed);
            CHECK(llama_graph_exec_can_transition(from, to) == legal);
        }
    }

    llama_lease_book book(0);
    auto tok = book.acquire_cold_growth_token();
    CHECK(tok.has_value());
    CHECK(book.add_graph_slots_cold(*tok, 2));

    // Empty -> Capturing -> Ready.
    auto g0 = book.begin_graph_capture(0, /*key=*/ 0x1111, /*epoch=*/ 1, /*n_nodes=*/ 64, /*cluster=*/ 0xABCD, 0xFu);
    CHECK(g0.has_value());
    CHECK(book.graph_state(0) == llama_graph_exec_state::capturing);
    CHECK(!book.begin_graph_donor_update(0, 1, 64, 0xABCD)); // forbidden while Capturing
    CHECK(book.finish_graph_capture(0, g0->use_gen));
    CHECK(book.graph_state(0) == llama_graph_exec_state::ready);

    // Donor update requires matching epoch, node count, and cluster hash.
    CHECK(!book.begin_graph_donor_update(0, 2, 64, 0xABCD)); // epoch mismatch
    CHECK(!book.begin_graph_donor_update(0, 1, 65, 0xABCD)); // node count mismatch
    CHECK(!book.begin_graph_donor_update(0, 1, 64, 0x9999)); // cluster mismatch
    CHECK(book.begin_graph_donor_update(0, 1, 64, 0xABCD));
    CHECK(book.graph_state(0) == llama_graph_exec_state::donor_updating);

    // Failed donor update with valid old exec restores Ready.
    CHECK(book.fail_graph_donor_update(0, /*old_still_valid=*/ true));
    CHECK(book.graph_state(0) == llama_graph_exec_state::ready);

    // Successful donor update publishes new key cleanly.
    CHECK(book.begin_graph_donor_update(0, 1, 64, 0xABCD));
    CHECK(book.finish_graph_donor_update(0, /*new_key=*/ 0x2222, /*new_epoch=*/ 1));
    CHECK(book.graph_state(0) == llama_graph_exec_state::ready);

    // Executing -> Retiring while in flight: cannot be destroyed until GraphDone across all 4 ranks.
    llama_step_demand d;
    d.operation              = 50;
    d.required_rank_mask     = 0xFu;
    d.need_graph_exec        = true;
    d.graph_key              = 0x2222;
    d.expected_address_epoch = 1;
    d.graph_n_nodes          = 64;
    d.graph_cluster_hash     = 0xABCD;
    auto bind = book.try_bind(d);
    CHECK(std::holds_alternative<llama_step_grant>(bind));
    auto submitted = book.submit(std::move(std::get<llama_step_grant>(bind)));
    CHECK(submitted.graph_exec_use.has_value());
    CHECK(book.graph_state(0) == llama_graph_exec_state::executing);

    // Request retirement while Executing: closed immediately, donor update forbidden, reap yields 0 until GraphDone.
    CHECK(book.request_graph_retire(0));
    CHECK(book.graph_state(0) == llama_graph_exec_state::retiring);
    CHECK(!book.begin_graph_donor_update(0, 1, 64, 0xABCD));
    CHECK(book.reap_destroyed_graphs() == 0);

    // Partial rank completion still cannot destroy.
    CHECK(book.observe(llama_backend_publisher::make(*submitted.graph_exec_use, llama_backend_fact::graph_done, 0x7u)));
    CHECK(book.reap_destroyed_graphs() == 0);

    // Final rank finishes -> reap transitions Retiring -> Destroyed, then reclaim creates fresh Empty slot.
    CHECK(book.observe(llama_backend_publisher::make(*submitted.graph_exec_use, llama_backend_fact::graph_done, 0x8u)));
    CHECK(book.reap_destroyed_graphs() == 1);
    CHECK(book.graph_state(0) == llama_graph_exec_state::destroyed);
    CHECK(!book.request_graph_retire(0)); // terminal Destroyed
    CHECK(book.reclaim_destroyed_graph_slot(0));
    CHECK(book.graph_state(0) == llama_graph_exec_state::empty);
}

static void test_atomic_capacity_query_and_no_partial_leases() {
    llama_snapshot_pin_table pins;
    llama_lease_book book(0);
    book.attach_pin_table(&pins);

    // Configure pinned budget with untouchable 136 MiB foreground AR reservation.
    auto tok = book.acquire_cold_growth_token();
    CHECK(tok.has_value());
    llama_pinned_budget b;
    b.ar_reserved_bytes = 136u * 1024u * 1024u;
    b.pin_limit_bytes   = 160u * 1024u * 1024u; // 24 MiB remaining for upload + output
    CHECK(book.set_pinned_budget_cold(*tok, b));

    // Reject cold growth that breaches pinned ceiling.
    CHECK(!book.add_upload_slabs_cold(*tok, 1, 32u * 1024u * 1024u, /*pinned=*/ true));

    // Pre-warm 2x 256 KiB upload slabs, 1 device bank, 1 compact output, 1 full output, 1 graph exec.
    CHECK(book.add_upload_slabs_cold(*tok, 2, 256u * 1024u, true));
    CHECK(book.add_device_bank_cold(*tok, 8u * 1024u * 1024u, /*addr_epoch=*/ 1, /*layout_epoch=*/ 1));
    CHECK(book.add_output_slab_cold(*tok, /*full_vocab=*/ false, 256u * 1024u, 32, true));
    CHECK(book.add_output_slab_cold(*tok, /*full_vocab=*/ true, 8u * 1024u * 1024u, 32, true));
    CHECK(book.add_graph_slots_cold(*tok, 1));
    CHECK(book.add_snapshot_slots_cold(*tok, 1));
    CHECK(book.configure_snapshot_budget_cold(*tok, 8u * 1024u * 1024u, 1));

    auto g0 = book.begin_graph_capture(0, 0xAAAA, 1, 32, 0x5555, 1u);
    CHECK(g0.has_value() && book.finish_graph_capture(0, g0->use_gen));

    // 1. ColdGrowthRequired cases (never parks forever when absent even if idle):
    // 1a. Upload class larger than pre-warmed 256 KiB slabs.
    {
        llama_step_demand d;
        d.upload_count    = 1;
        d.upload_bytes[0] = 512u * 1024u;
        const auto q = book.query_capacity(d);
        CHECK(q.fit == llama_resource_fit::cold_growth_required);
        CHECK(q.cold.pool == llama_resource_pool_kind::upload_slab);
        CHECK(q.cold.needed_bytes == 512u * 1024u);
    }
    // 1b. Requesting 3 simultaneous uploads when only 2 slabs exist (no double-counting).
    {
        llama_step_demand d;
        d.upload_count    = 3;
        d.upload_bytes[0] = 1024u;
        d.upload_bytes[1] = 1024u;
        d.upload_bytes[2] = 1024u;
        const auto q = book.query_capacity(d);
        CHECK(q.fit == llama_resource_fit::cold_growth_required);
        CHECK(q.cold.pool == llama_resource_pool_kind::upload_slab);
    }
    // 1c. Absent graph key is ColdGrowthRequired even though an idle donor of equal n_nodes exists.
    {
        llama_step_demand d;
        d.need_graph_exec        = true;
        d.graph_key              = 0xBBBB; // different key, same 32 nodes
        d.expected_address_epoch = 1;
        d.graph_n_nodes          = 32;
        d.graph_cluster_hash     = 0x5555;
        const auto q = book.query_capacity(d);
        CHECK(q.fit == llama_resource_fit::cold_growth_required);
        CHECK(q.cold.pool == llama_resource_pool_kind::graph_exec);
    }

    // 2. Atomic MustWait with ZERO partial leases held:
    // Hold a CPU reader lease on full_output[0] while upload[0], upload[1], device_bank[0], compact_output[0], graph[0] are all FREE.
    auto out_use = book.begin_output_write(/*full_vocab=*/ true, 0, 1, 1u);
    CHECK(out_use.has_value());
    CHECK(book.observe(llama_backend_publisher::make(*out_use, llama_backend_fact::compute_done, 1u)));
    CHECK(book.observe(llama_backend_publisher::make(*out_use, llama_backend_fact::readback_done, 1u)));
    CHECK(book.finalize_output_host_view(true, 0, out_use->use_gen));
    auto reader = book.acquire_output_read_lease(true, 0, out_use->use_gen);
    CHECK(reader.has_value());
    CHECK(book.drop_output_delivery_claim(true, 0, out_use->use_gen));

    // Step needing upload + bank + full_output + graph must return MustWait WITHOUT claiming upload, bank, or graph.
    llama_step_demand full_step;
    full_step.operation              = 2;
    full_step.upload_count           = 2;
    full_step.upload_bytes[0]        = 128u * 1024u;
    full_step.upload_bytes[1]        = 64u * 1024u;
    full_step.need_device_bank       = true;
    full_step.device_bank_bytes      = 4u * 1024u * 1024u;
    full_step.expected_address_epoch = 1;
    full_step.need_full_output       = true;
    full_step.full_output_bytes      = 4u * 1024u * 1024u;
    full_step.full_output_rows       = 16;
    full_step.need_graph_exec        = true;
    full_step.graph_key              = 0xAAAA;
    full_step.graph_n_nodes          = 32;
    full_step.graph_cluster_hash     = 0x5555;

    const auto q_wait = book.query_capacity(full_step);
    CHECK(q_wait.fit == llama_resource_fit::must_wait);
    CHECK(q_wait.waits.count == 1);
    CHECK(q_wait.waits.blockers[0].pool == llama_resource_pool_kind::output_full);

    auto denied = book.try_bind(full_step);
    CHECK(std::holds_alternative<llama_wait_set>(denied));
    // Prove ZERO partial leases were held on denial.
    CHECK(book.upload_state(0) == llama_upload_slab_state::free);
    CHECK(book.upload_state(1) == llama_upload_slab_state::free);
    CHECK(book.device_bank_state(0) == llama_device_bank_state::free);
    CHECK(book.graph_state(0) == llama_graph_exec_state::ready);

    // Compact-only step CAN proceed while full_output is held by the CPU reader.
    llama_step_demand compact_step = full_step;
    compact_step.operation            = 3;
    compact_step.need_full_output     = false;
    compact_step.need_compact_output  = true;
    compact_step.compact_output_bytes = 64u * 1024u;
    compact_step.compact_output_rows  = 16;

    const auto q_compact = book.query_capacity(compact_step);
    CHECK(q_compact.fit == llama_resource_fit::fits_hot);
    {
        auto b_res = book.try_bind(compact_step, &q_compact.witness);
        CHECK(std::holds_alternative<llama_step_grant>(b_res));
        // Cold growth token MUST be refused while hot step is bound (no hot realloc invariant).
        CHECK(!book.acquire_cold_growth_token().has_value());
        // Old cold token captured before hot bind is invalidated even after grant drops!
        CHECK(!book.add_upload_slabs_cold(*tok, 1, 256u * 1024u, true));
        // Letting llama_step_grant go out of scope abandons cleanly without blocking.
    }
    CHECK(book.upload_state(0) == llama_upload_slab_state::free);
    CHECK(book.upload_state(1) == llama_upload_slab_state::free);
    CHECK(book.device_bank_state(0) == llama_device_bank_state::free);
    CHECK(book.output_state(false, 0) == llama_output_slab_state::free);
    CHECK(book.graph_state(0) == llama_graph_exec_state::ready);

    // Old cold token stays invalid even after returning to quiescence; must acquire a fresh one.
    reader->release();
    CHECK(book.output_state(true, 0) == llama_output_slab_state::free);
    CHECK(!book.add_upload_slabs_cold(*tok, 1, 256u * 1024u, true));

    // Now full_step fits hot and binds atomically.
    const auto q_hot = book.query_capacity(full_step);
    CHECK(q_hot.fit == llama_resource_fit::fits_hot);
    auto b_full = book.try_bind(full_step, &q_hot.witness);
    CHECK(std::holds_alternative<llama_step_grant>(b_full));
    auto sub = book.submit(std::move(std::get<llama_step_grant>(b_full)));
    CHECK(book.upload_state(0) == llama_upload_slab_state::h2d_inflight);
    CHECK(book.upload_state(1) == llama_upload_slab_state::h2d_inflight);
    CHECK(book.device_bank_state(0) == llama_device_bank_state::gpu_reading);
    CHECK(book.output_state(true, 0) == llama_output_slab_state::gpu_writing);
    CHECK(book.graph_state(0) == llama_graph_exec_state::executing);

    // Complete all receipts independently (out of order).
    CHECK(book.observe(llama_backend_publisher::make(sub.upload_uses[0], llama_backend_fact::h2d_done, 1u)));
    CHECK(book.observe(llama_backend_publisher::make(sub.upload_uses[1], llama_backend_fact::h2d_done, 1u)));
    CHECK(book.upload_state(0) == llama_upload_slab_state::free);
    CHECK(book.device_bank_state(0) == llama_device_bank_state::gpu_reading); // H2D done does not free device bank!

    CHECK(book.observe(llama_backend_publisher::make(*sub.graph_exec_use, llama_backend_fact::graph_done, 1u)));
    CHECK(book.observe(llama_backend_publisher::make(*sub.device_bank_use, llama_backend_fact::compute_done, 1u)));
    CHECK(book.observe(llama_backend_publisher::make(*sub.full_output_use, llama_backend_fact::compute_done, 1u)));
    CHECK(book.observe(llama_backend_publisher::make(*sub.full_output_use, llama_backend_fact::readback_done, 1u)));
    CHECK(book.finalize_output_host_view(true, 0, sub.full_output_use->use_gen));
    CHECK(book.drop_output_delivery_claim(true, 0, sub.full_output_use->use_gen));

    // Now quiescent -> fresh cold growth token succeeds and bumping device epoch rejects stale descriptors.
    auto tok2 = book.acquire_cold_growth_token();
    CHECK(tok2.has_value());
    CHECK(book.bump_device_bank_epoch_cold(*tok2, 0));
    CHECK(book.device_bank_address_epoch(0) == 2);

    auto stale = book.try_bind(full_step); // full_step still expects address_epoch == 1
    CHECK(std::holds_alternative<llama_stale_descriptor>(stale));
}

static void test_kv_write_snapshot_conflict() {
    llama_snapshot_pin_table pins;
    llama_lease_book book(0);
    book.attach_pin_table(&pins);
    auto tok = book.acquire_cold_growth_token();
    CHECK(tok.has_value());
    CHECK(book.add_snapshot_slots_cold(*tok, 1));
    CHECK(book.configure_snapshot_budget_cold(*tok, 16u * 1024u * 1024u, 1));

    auto p = book.try_pin_snapshot(0, /*strm=*/ 0, 50, 100, 4u * 1024u * 1024u, 1, 1u);
    CHECK(p.has_value());

    // Overlapping KV write [90, 110) must wait on snapshot source pin.
    llama_step_demand write_conflict;
    write_conflict.check_kv_write_conflict = true;
    write_conflict.kv_write_strm           = 0;
    write_conflict.kv_write_cell_lo        = 90;
    write_conflict.kv_write_cell_hi        = 110;
    const auto q1 = book.query_capacity(write_conflict);
    CHECK(q1.fit == llama_resource_fit::must_wait);
    CHECK(q1.waits.blockers[0].pool == llama_resource_pool_kind::snapshot_source);

    // Non-overlapping KV write [100, 120) fits hot immediately.
    llama_step_demand write_ok = write_conflict;
    write_ok.kv_write_cell_lo = 100;
    write_ok.kv_write_cell_hi = 120;
    CHECK(book.query_capacity(write_ok).fit == llama_resource_fit::fits_hot);

    // StageCopyDone releases live cell pin in pin_table; SnapshotCopyDone finishes spare D2H.
    CHECK(book.begin_snapshot_d2h(*p));
    CHECK(book.observe(llama_backend_publisher::make(p->target(), llama_backend_fact::stage_copy_done, 1u)));
    CHECK(!pins.is_cell_pinned(0, 95));
    CHECK(book.observe(llama_backend_publisher::make(p->target(), llama_backend_fact::snapshot_copy_done, 1u)));
    CHECK(book.query_capacity(write_conflict).fit == llama_resource_fit::fits_hot);
}


// A cold growth token covers the pool groups it names: a busy output pool never stops a device bank resize, and a token for
// one group cannot grow another.
static void test_pool_scoped_cold_tokens() {
    llama_lease_book book(0);
    {
        auto tok = book.acquire_cold_growth_token();
        CHECK(tok.has_value());
        CHECK(tok->pool_mask() == LLAMA_POOL_ALL);
        CHECK(book.add_output_slab_cold(*tok, /*full_vocab=*/ true, 1u << 20, 64, false));
        CHECK(book.add_device_bank_cold(*tok, 1, 1, 1));
        CHECK(book.add_device_bank_cold(*tok, 1, 1, 1));
    }

    llama_step_demand d;
    d.operation          = 1;
    d.need_full_output   = true;
    d.full_output_bytes  = 4096;
    d.full_output_rows   = 4;
    d.readback_rank_mask = 1u;
    auto bound = book.try_bind(d);
    CHECK(std::holds_alternative<llama_step_grant>(bound));
    auto grant = std::move(std::get<llama_step_grant>(bound));
    const auto out_use = *grant.uses().full_output_use;

    // The output pool is busy: it refuses growth, the bank pool does not.
    CHECK(!book.acquire_cold_growth_token().has_value());
    CHECK(!book.acquire_cold_growth_token(LLAMA_POOL_OUTPUT).has_value());
    CHECK(!book.acquire_cold_growth_token(LLAMA_POOL_OUTPUT | LLAMA_POOL_DEVICE_BANK).has_value());
    auto bank_tok = book.acquire_cold_growth_token(LLAMA_POOL_DEVICE_BANK);
    CHECK(bank_tok.has_value());
    CHECK(bank_tok->pool_mask() == LLAMA_POOL_DEVICE_BANK);
    CHECK(book.add_device_bank_cold(*bank_tok, 1, 1, 1));
    CHECK(book.bump_device_bank_epoch_cold(*bank_tok, 0));
    CHECK(book.device_bank_address_epoch(0) == 2);
    // A bank token does not grow the output pool.
    CHECK(!book.add_output_slab_cold(*bank_tok, true, 1u << 20, 64, false));
    CHECK(!book.resize_output_slab_cold(*bank_tok, true, 0, 2u << 20, 128));
    auto upload_tok = book.acquire_cold_growth_token(LLAMA_POOL_UPLOAD);
    CHECK(upload_tok.has_value());
    CHECK(!book.add_device_bank_cold(*upload_tok, 1, 1, 1));

    // Once the step is drained the output pool is quiescent again and resizes.
    const llama_submitted_step bundle = book.submit(std::move(grant));
    book.release_drained_step(bundle);
    CHECK(book.output_state_for(out_use) == llama_output_slab_state::free);
    auto out_tok = book.acquire_cold_growth_token(LLAMA_POOL_OUTPUT);
    CHECK(out_tok.has_value());
    CHECK(book.resize_output_slab_cold(*out_tok, true, 0, 2u << 20, 128));
}

// The output lifecycle addressed by the use a step bound: finalize, read lease, delivery claim and the reader count are
// found by the use, never by a slot guess, and a use of an older generation is refused.
static void test_use_addressed_output_lifecycle() {
    llama_lease_book book(0);
    {
        auto tok = book.acquire_cold_growth_token();
        CHECK(tok.has_value());
        CHECK(book.add_output_slab_cold(*tok, /*full_vocab=*/ true, 1u << 20, 64, false));
    }
    CHECK(book.has_output_pool(true));
    CHECK(!book.has_output_pool(false));

    // Mirrored readback: four compute ranks, host rows copied back from ranks 0 and 2 only.
    llama_step_demand d;
    d.operation          = 7;
    d.required_rank_mask = 0xFu;
    d.readback_rank_mask = 0x5u;
    d.need_full_output   = true;
    d.full_output_bytes  = 4096;
    d.full_output_rows   = 4;
    auto bound = book.try_bind(d);
    CHECK(std::holds_alternative<llama_step_grant>(bound));
    auto grant = std::move(std::get<llama_step_grant>(bound));
    const llama_resource_use use = *grant.uses().full_output_use;
    const llama_submitted_step bundle = book.submit(std::move(grant));
    CHECK(book.output_state_for(use) == llama_output_slab_state::gpu_writing);

    // Finalizing marks the host view complete; the slab publishes only when compute on every rank, the mirrored
    // readback ranks and that mark are all in.
    CHECK(!book.acquire_output_read_lease(use).has_value());
    CHECK(book.observe(llama_backend_publisher::make(use, llama_backend_fact::compute_done, 0x7u)));
    CHECK(book.observe(llama_backend_publisher::make(use, llama_backend_fact::readback_done, 0x5u)));
    CHECK(book.finalize_output_host_view(use));
    CHECK(book.output_state_for(use) == llama_output_slab_state::gpu_writing); // rank 3 compute is still missing
    CHECK(!book.acquire_output_read_lease(use).has_value());
    CHECK(book.observe(llama_backend_publisher::make(use, llama_backend_fact::compute_done, 0x8u)));
    // ranks 1 and 3 never read back: the mirrored mask is the subset the plan named
    CHECK(book.output_state_for(use) == llama_output_slab_state::awaiting_cpu_read);

    auto lease = book.acquire_output_read_lease(use);
    CHECK(lease.has_value());
    CHECK(book.output_active_reader_count_for(use) == 1);
    CHECK(book.output_state_for(use) == llama_output_slab_state::cpu_reading);

    // The delivery claim ends first: the reader still holds the storage.
    CHECK(book.drop_output_delivery_claim(use));
    CHECK(!book.drop_output_delivery_claim(use));
    CHECK(book.output_state_for(use) == llama_output_slab_state::cpu_reading);
    CHECK(!book.acquire_cold_growth_token(LLAMA_POOL_OUTPUT).has_value());

    // A second counted reader on the same generation, then both drop.
    auto lease2 = book.acquire_output_read_lease(use);
    CHECK(lease2.has_value());
    CHECK(book.output_active_reader_count_for(use) == 2);
    lease->release();
    CHECK(book.output_active_reader_count_for(use) == 1);
    CHECK(book.output_state_for(use) == llama_output_slab_state::cpu_reading);
    lease2->release();
    CHECK(book.output_active_reader_count_for(use) == 0);
    CHECK(book.output_state_for(use) == llama_output_slab_state::free);

    // The use of the finished generation is stale: nothing is found by it any more.
    CHECK(!book.finalize_output_host_view(use));
    CHECK(!book.acquire_output_read_lease(use).has_value());
    CHECK(!book.drop_output_delivery_claim(use));
    (void) bundle;

    // The storage binds again under a new generation.
    auto again = book.try_bind(d);
    CHECK(std::holds_alternative<llama_step_grant>(again));
    CHECK(std::get<llama_step_grant>(again).uses().full_output_use->use_gen != use.use_gen);
}

// A drained step (failure or cancel after issue) frees what it bound once the devices are synchronized, and a reader that
// still pins a bank keeps that bank.
static void test_release_drained_step_and_bank_readers() {
    llama_lease_book book(0);
    {
        auto tok = book.acquire_cold_growth_token();
        CHECK(tok.has_value());
        CHECK(book.add_upload_slabs_cold(*tok, 2, 256u * 1024u, false));
        CHECK(book.add_device_bank_cold(*tok, 1, 1, 1));
        CHECK(book.add_output_slab_cold(*tok, /*full_vocab=*/ true, 1u << 20, 64, false));
    }

    llama_step_demand d;
    d.operation          = 3;
    d.upload_count       = 1;
    d.upload_bytes[0]    = 1024;
    d.need_device_bank   = true;
    d.device_bank_bytes  = 1;
    d.need_full_output   = true;
    d.full_output_bytes  = 4096;
    d.full_output_rows   = 2;
    d.readback_rank_mask = 1u;

    {
        auto bound = book.try_bind(d);
        CHECK(std::holds_alternative<llama_step_grant>(bound));
        auto grant = std::move(std::get<llama_step_grant>(bound));
        const llama_submitted_step bundle = book.submit(std::move(grant));
        CHECK(book.upload_state(0) == llama_upload_slab_state::h2d_inflight);
        CHECK(book.device_bank_state(0) == llama_device_bank_state::gpu_reading);
        CHECK(book.output_state_for(*bundle.full_output_use) == llama_output_slab_state::gpu_writing);

        // The step reaches the backend: nothing is free until the devices are drained.
        llama_step_demand again = d;
        again.operation = 4;
        CHECK(std::holds_alternative<llama_wait_set>(book.try_bind(again)));

        book.release_drained_step(bundle);
        CHECK(book.upload_state(0) == llama_upload_slab_state::free);
        CHECK(book.device_bank_state(0) == llama_device_bank_state::free);
        CHECK(book.output_state_for(*bundle.full_output_use) == llama_output_slab_state::free);
        CHECK(std::holds_alternative<llama_step_grant>(book.try_bind(again)));
    }

    // A bank reader (the consumer of the producer rows) keeps the bank bound after the step is done.
    {
        llama_step_demand bank_only;
        bank_only.operation         = 5;
        bank_only.need_device_bank  = true;
        bank_only.device_bank_bytes = 1;
        auto bound = book.try_bind(bank_only);
        CHECK(std::holds_alternative<llama_step_grant>(bound));
        auto grant = std::move(std::get<llama_step_grant>(bound));
        const llama_submitted_step bundle = book.submit(std::move(grant));
        const llama_resource_use bank_use = *bundle.device_bank_use;

        CHECK(book.add_device_bank_reader(bank_use));
        CHECK(book.device_bank_reader_count_for(bank_use) == 1);
        CHECK(book.add_device_bank_reader(bank_use));
        CHECK(book.device_bank_reader_count_for(bank_use) == 2);
        CHECK(book.observe(llama_backend_publisher::make(bank_use, llama_backend_fact::compute_done, 1u)));

        llama_step_demand next = bank_only;
        next.operation = 6;
        CHECK(std::holds_alternative<llama_wait_set>(book.try_bind(next)));
        CHECK(!book.acquire_cold_growth_token(LLAMA_POOL_DEVICE_BANK).has_value());

        book.release_device_bank_reader(bank_use);
        CHECK(book.device_bank_reader_count_for(bank_use) == 1);
        CHECK(std::holds_alternative<llama_wait_set>(book.try_bind(next)));
        book.release_device_bank_reader(bank_use);
        CHECK(book.device_bank_reader_count_for(bank_use) == 0);
        CHECK(std::holds_alternative<llama_step_grant>(book.try_bind(next)));
    }
}

int main() {
    test_upload_slab_fsm();
    test_device_bank_fsm();
    test_output_slab_fsm();
    test_snapshot_source_fsm_and_budget();
    test_graph_exec_fsm();
    test_atomic_capacity_query_and_no_partial_leases();
    test_kv_write_snapshot_conflict();
    test_pool_scoped_cold_tokens();
    test_use_addressed_output_lifecycle();
    test_release_drained_step_and_bank_readers();
    std::printf("test-resource-leases: all checks passed\n");
    return 0;
}
