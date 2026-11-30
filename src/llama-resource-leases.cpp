#include "llama-resource-leases.h"

#include <algorithm>
#include <limits>

const char * llama_resource_fit_name(llama_resource_fit fit) noexcept {
    switch (fit) {
        case llama_resource_fit::fits_hot:             return "FitsHot";
        case llama_resource_fit::must_wait:            return "MustWait";
        case llama_resource_fit::cold_growth_required: return "ColdGrowthRequired";
    }
    return "Unknown";
}

const char * llama_upload_slab_state_name(llama_upload_slab_state state) noexcept {
    switch (state) {
        case llama_upload_slab_state::free:         return "Free";
        case llama_upload_slab_state::cpu_writing:  return "CpuWriting";
        case llama_upload_slab_state::h2d_inflight: return "H2DInFlight";
    }
    return "Unknown";
}

const char * llama_device_bank_state_name(llama_device_bank_state state) noexcept {
    switch (state) {
        case llama_device_bank_state::free:          return "Free";
        case llama_device_bank_state::bound_to_step: return "BoundToStep";
        case llama_device_bank_state::gpu_reading:   return "GpuReading";
    }
    return "Unknown";
}

const char * llama_output_slab_state_name(llama_output_slab_state state) noexcept {
    switch (state) {
        case llama_output_slab_state::free:              return "Free";
        case llama_output_slab_state::gpu_writing:       return "GpuWriting";
        case llama_output_slab_state::awaiting_cpu_read: return "AwaitingCpuRead";
        case llama_output_slab_state::cpu_reading:       return "CpuReading";
    }
    return "Unknown";
}

const char * llama_snapshot_source_state_name(llama_snapshot_source_state state) noexcept {
    switch (state) {
        case llama_snapshot_source_state::live_mutable:      return "LiveMutable";
        case llama_snapshot_source_state::snapshot_pinned:   return "SnapshotPinned";
        case llama_snapshot_source_state::d2h_copy_inflight: return "D2HCopyInFlight";
    }
    return "Unknown";
}

const char * llama_graph_exec_state_name(llama_graph_exec_state state) noexcept {
    switch (state) {
        case llama_graph_exec_state::empty:          return "Empty";
        case llama_graph_exec_state::capturing:      return "Capturing";
        case llama_graph_exec_state::ready:          return "Ready";
        case llama_graph_exec_state::executing:      return "Executing";
        case llama_graph_exec_state::donor_updating: return "DonorUpdating";
        case llama_graph_exec_state::retiring:       return "Retiring";
        case llama_graph_exec_state::destroyed:      return "Destroyed";
    }
    return "Unknown";
}

//
// llama_snapshot_pin_table
//

uint64_t llama_snapshot_pin_table::pin_range(
        llama_seq_id seq_id,
        uint32_t     strm,
        uint32_t     cell_lo,
        uint32_t     cell_hi,
        size_t       charged_bytes) {
    std::lock_guard<std::mutex> lock(mutex);
    const uint64_t id = next_pin_id++;
    span_entry e;
    e.pin_id        = id;
    e.seq_id        = seq_id;
    e.strm          = strm;
    e.cell_lo       = cell_lo;
    e.cell_hi       = cell_hi;
    e.state         = llama_snapshot_source_state::snapshot_pinned;
    e.charged_bytes = charged_bytes;
    entries.push_back(e);
    active_pins.fetch_add(1, std::memory_order_release);
    return id;
}

bool llama_snapshot_pin_table::mark_d2h_inflight(uint64_t pin_id) {
    std::lock_guard<std::mutex> lock(mutex);
    for (auto & e : entries) {
        if (e.pin_id == pin_id) {
            if (!llama_snapshot_source_can_transition(e.state, llama_snapshot_source_state::d2h_copy_inflight)) {
                return false;
            }
            e.state = llama_snapshot_source_state::d2h_copy_inflight;
            return true;
        }
    }
    return false;
}

bool llama_snapshot_pin_table::complete_d2h(uint64_t pin_id) {
    std::lock_guard<std::mutex> lock(mutex);
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->pin_id == pin_id) {
            if (it->state != llama_snapshot_source_state::d2h_copy_inflight ||
                !llama_snapshot_source_can_transition(it->state, llama_snapshot_source_state::live_mutable)) {
                return false;
            }
            entries.erase(it);
            active_pins.fetch_sub(1, std::memory_order_release);
            return true;
        }
    }
    return false;
}

bool llama_snapshot_pin_table::cancel_pin(uint64_t pin_id) {
    std::lock_guard<std::mutex> lock(mutex);
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->pin_id == pin_id) {
            if (it->state != llama_snapshot_source_state::snapshot_pinned ||
                !llama_snapshot_source_can_transition(it->state, llama_snapshot_source_state::live_mutable)) {
                return false;
            }
            entries.erase(it);
            active_pins.fetch_sub(1, std::memory_order_release);
            return true;
        }
    }
    return false;
}

bool llama_snapshot_pin_table::is_cell_pinned_slow(uint32_t strm, uint32_t cell) const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    for (const auto & e : entries) {
        if (e.strm == strm && e.cell_lo < e.cell_hi && cell >= e.cell_lo && cell < e.cell_hi) {
            return true;
        }
    }
    return false;
}

bool llama_snapshot_pin_table::is_range_pinned_slow(uint32_t strm, uint32_t cell_lo, uint32_t cell_hi) const noexcept {
    if (cell_lo >= cell_hi) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex);
    for (const auto & e : entries) {
        if (e.strm == strm && e.cell_lo < e.cell_hi && e.cell_lo < cell_hi && cell_lo < e.cell_hi) {
            return true;
        }
    }
    return false;
}

bool llama_snapshot_pin_table::is_seq_pinned(llama_seq_id seq_id) const noexcept {
    if (active_pins.load(std::memory_order_acquire) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex);
    for (const auto & e : entries) {
        if (e.seq_id == seq_id) {
            return true;
        }
    }
    return false;
}

//
// 1. llama_upload_slab_slot
//

bool llama_upload_slab_slot::begin_cpu_write(size_t bytes, uint64_t op, uint64_t rank_mask) noexcept {
    if (class_bytes == 0 || bytes > class_bytes || rank_mask == 0) {
        return false;
    }
    if (!llama_upload_slab_can_transition(state, llama_upload_slab_state::cpu_writing)) {
        return false;
    }
    state              = llama_upload_slab_state::cpu_writing;
    used_bytes         = bytes;
    use_gen           += 1;
    operation          = op;
    required_rank_mask = rank_mask;
    observed_rank_mask = 0;
    return true;
}

bool llama_upload_slab_slot::seal_h2d() noexcept {
    if (!llama_upload_slab_can_transition(state, llama_upload_slab_state::h2d_inflight)) {
        return false;
    }
    state = llama_upload_slab_state::h2d_inflight;
    return true;
}

bool llama_upload_slab_slot::abort_cpu_write() noexcept {
    if (state != llama_upload_slab_state::cpu_writing ||
        !llama_upload_slab_can_transition(state, llama_upload_slab_state::free)) {
        return false;
    }
    state              = llama_upload_slab_state::free;
    used_bytes         = 0;
    observed_rank_mask = 0;
    return true;
}

bool llama_upload_slab_slot::observe_h2d_done(uint64_t rank_mask, uint64_t expected_gen) noexcept {
    if (state != llama_upload_slab_state::h2d_inflight || expected_gen != use_gen || rank_mask == 0) {
        return false;
    }
    observed_rank_mask |= rank_mask;
    if ((observed_rank_mask & required_rank_mask) == required_rank_mask) {
        if (!llama_upload_slab_can_transition(state, llama_upload_slab_state::free)) {
            return false;
        }
        state              = llama_upload_slab_state::free;
        used_bytes         = 0;
        observed_rank_mask = 0;
    }
    return true;
}

//
// 2. llama_device_bank_slot
//

bool llama_device_bank_slot::bind_to_step(uint64_t op, uint64_t rank_mask) noexcept {
    if (rank_mask == 0) {
        return false;
    }
    if (!llama_device_bank_can_transition(state, llama_device_bank_state::bound_to_step)) {
        return false;
    }
    state              = llama_device_bank_state::bound_to_step;
    use_gen           += 1;
    operation          = op;
    required_rank_mask = rank_mask;
    observed_rank_mask = 0;
    downstream_readers = 0;
    return true;
}

bool llama_device_bank_slot::begin_gpu_read() noexcept {
    if (!llama_device_bank_can_transition(state, llama_device_bank_state::gpu_reading)) {
        return false;
    }
    state = llama_device_bank_state::gpu_reading;
    return true;
}

bool llama_device_bank_slot::abort_bind() noexcept {
    if (state != llama_device_bank_state::bound_to_step || downstream_readers != 0 ||
        !llama_device_bank_can_transition(state, llama_device_bank_state::free)) {
        return false;
    }
    state              = llama_device_bank_state::free;
    observed_rank_mask = 0;
    return true;
}

bool llama_device_bank_slot::observe_compute_done(uint64_t rank_mask, uint64_t expected_gen) noexcept {
    if (state != llama_device_bank_state::gpu_reading || expected_gen != use_gen || rank_mask == 0) {
        return false;
    }
    observed_rank_mask |= rank_mask;
    if ((observed_rank_mask & required_rank_mask) == required_rank_mask && downstream_readers == 0) {
        if (!llama_device_bank_can_transition(state, llama_device_bank_state::free)) {
            return false;
        }
        state              = llama_device_bank_state::free;
        observed_rank_mask = 0;
    }
    return true;
}

bool llama_device_bank_slot::add_downstream_reader() noexcept {
    // A bank whose step already finished still holds that step's rows until another step binds it: the caller names the
    // generation, so a consumer that arrives after the producer is done pins the bank, a late one is refused.
    if (use_gen == 0) {
        return false;
    }
    downstream_readers += 1;
    return true;
}

bool llama_device_bank_slot::release_downstream_reader() noexcept {
    if (downstream_readers == 0) {
        return false;
    }
    downstream_readers -= 1;
    if (downstream_readers == 0 && state == llama_device_bank_state::gpu_reading &&
        (observed_rank_mask & required_rank_mask) == required_rank_mask) {
        if (!llama_device_bank_can_transition(state, llama_device_bank_state::free)) {
            return false;
        }
        state              = llama_device_bank_state::free;
        observed_rank_mask = 0;
    }
    return true;
}

bool llama_device_bank_slot::bump_address_epoch() noexcept {
    if (state != llama_device_bank_state::free || downstream_readers != 0) {
        return false;
    }
    address_epoch += 1;
    return true;
}

//
// 3. llama_output_slab_slot
//

bool llama_output_slab_slot::begin_gpu_write(
        uint64_t op,
        uint64_t rank_mask,
        bool     mark_issued,
        uint64_t readback_rank_mask) noexcept {
    if (!can_reuse_for_write() || rank_mask == 0) {
        return false;
    }
    if (!llama_output_slab_can_transition(state, llama_output_slab_state::gpu_writing)) {
        return false;
    }
    state                  = llama_output_slab_state::gpu_writing;
    issued                 = mark_issued;
    finalized              = false;
    use_gen               += 1;
    operation              = op;
    required_rank_mask     = rank_mask;
    required_readback_mask = readback_rank_mask != 0 ? readback_rank_mask : rank_mask;
    compute_done_mask      = 0;
    readback_done_mask     = 0;
    delivery_claims        = 1;
    active_readers         = 0;
    return true;
}

bool llama_output_slab_slot::mark_write_issued() noexcept {
    if (state != llama_output_slab_state::gpu_writing || issued) {
        return false;
    }
    issued = true;
    return true;
}

bool llama_output_slab_slot::abort_gpu_write() noexcept {
    // Only pre-issue abort can return directly from GpuWriting to Free.
    if (state != llama_output_slab_state::gpu_writing || issued ||
        !llama_output_slab_can_transition(state, llama_output_slab_state::free)) {
        return false;
    }
    state              = llama_output_slab_state::free;
    delivery_claims    = 0;
    active_readers     = 0;
    compute_done_mask  = 0;
    readback_done_mask = 0;
    finalized          = false;
    return true;
}

bool llama_output_slab_slot::reclaim_drained_write(uint64_t expected_gen) noexcept {
    if (state != llama_output_slab_state::gpu_writing || expected_gen != use_gen || active_readers != 0 ||
        !llama_output_slab_can_transition(state, llama_output_slab_state::free)) {
        return false;
    }
    state              = llama_output_slab_state::free;
    issued             = false;
    finalized          = false;
    delivery_claims    = 0;
    compute_done_mask  = 0;
    readback_done_mask = 0;
    return true;
}

void llama_output_slab_slot::try_publish() noexcept {
    if (state != llama_output_slab_state::gpu_writing) {
        return;
    }
    const uint64_t rb_mask = effective_readback_mask();
    const bool c_done = (compute_done_mask & required_rank_mask) == required_rank_mask;
    const bool r_done = (readback_done_mask & rb_mask) == rb_mask;
    if (llama_output_publishable(c_done, r_done, finalized)) {
        if (llama_output_slab_can_transition(state, llama_output_slab_state::awaiting_cpu_read)) {
            state = llama_output_slab_state::awaiting_cpu_read;
            try_reclaim();
        }
    }
}

void llama_output_slab_slot::try_reclaim() noexcept {
    const bool writer_finished = (state == llama_output_slab_state::awaiting_cpu_read ||
                                  state == llama_output_slab_state::cpu_reading);
    if (llama_output_reclaimable(writer_finished, delivery_claims, active_readers)) {
        if (llama_output_slab_can_transition(state, llama_output_slab_state::free)) {
            state              = llama_output_slab_state::free;
            issued             = false;
            finalized          = false;
            compute_done_mask  = 0;
            readback_done_mask = 0;
        }
    }
}

bool llama_output_slab_slot::observe_compute_done(uint64_t rank_mask, uint64_t expected_gen) noexcept {
    if (state != llama_output_slab_state::gpu_writing || expected_gen != use_gen || rank_mask == 0) {
        return false;
    }
    compute_done_mask |= rank_mask;
    try_publish();
    return true;
}

bool llama_output_slab_slot::observe_readback_done(uint64_t rank_mask, uint64_t expected_gen) noexcept {
    if (state != llama_output_slab_state::gpu_writing || expected_gen != use_gen || rank_mask == 0) {
        return false;
    }
    readback_done_mask |= rank_mask;
    try_publish();
    return true;
}

bool llama_output_slab_slot::finalize_host_view(uint64_t expected_gen) noexcept {
    if (expected_gen != use_gen) {
        return false;
    }
    if (state != llama_output_slab_state::gpu_writing &&
        state != llama_output_slab_state::awaiting_cpu_read) {
        return false;
    }
    finalized = true;
    try_publish();
    return true;
}

bool llama_output_slab_slot::acquire_reader(uint64_t expected_gen) noexcept {
    if (expected_gen != use_gen) {
        return false;
    }
    if (state != llama_output_slab_state::awaiting_cpu_read &&
        state != llama_output_slab_state::cpu_reading) {
        return false;
    }
    if (!llama_output_slab_can_transition(state, llama_output_slab_state::cpu_reading)) {
        return false;
    }
    state           = llama_output_slab_state::cpu_reading;
    active_readers += 1;
    return true;
}

bool llama_output_slab_slot::release_reader(uint64_t expected_gen) noexcept {
    if (state != llama_output_slab_state::cpu_reading || expected_gen != use_gen || active_readers == 0) {
        return false;
    }
    active_readers -= 1;
    if (active_readers == 0) {
        if (delivery_claims == 0) {
            try_reclaim();
        } else if (llama_output_slab_can_transition(state, llama_output_slab_state::awaiting_cpu_read)) {
            state = llama_output_slab_state::awaiting_cpu_read;
        }
    }
    return true;
}

bool llama_output_slab_slot::drop_delivery_claim(uint64_t expected_gen) noexcept {
    if (expected_gen != use_gen || delivery_claims == 0) {
        return false;
    }
    delivery_claims -= 1;
    try_reclaim();
    return true;
}

//
// 4. llama_snapshot_source_slot
//

bool llama_snapshot_source_slot::pin(
        llama_seq_id seq,
        uint32_t     stream,
        uint32_t     lo,
        uint32_t     hi,
        size_t       bytes,
        uint64_t     op,
        uint64_t     rank_mask) noexcept {
    if (rank_mask == 0) {
        return false;
    }
    if (!llama_snapshot_source_can_transition(state, llama_snapshot_source_state::snapshot_pinned)) {
        return false;
    }
    state              = llama_snapshot_source_state::snapshot_pinned;
    seq_id             = seq;
    strm               = stream;
    cell_lo            = lo;
    cell_hi            = hi;
    charged_bytes      = bytes;
    use_gen           += 1;
    operation          = op;
    required_rank_mask = rank_mask;
    observed_rank_mask = 0;
    pin_count          = 1;
    staged_handoff     = false;
    return true;
}

bool llama_snapshot_source_slot::begin_d2h(uint64_t expected_gen) noexcept {
    if (expected_gen != use_gen) {
        return false;
    }
    if (!llama_snapshot_source_can_transition(state, llama_snapshot_source_state::d2h_copy_inflight)) {
        return false;
    }
    state = llama_snapshot_source_state::d2h_copy_inflight;
    return true;
}

bool llama_snapshot_source_slot::cancel_pin(uint64_t expected_gen) noexcept {
    if (state != llama_snapshot_source_state::snapshot_pinned || expected_gen != use_gen) {
        return false;
    }
    if (!llama_snapshot_source_can_transition(state, llama_snapshot_source_state::live_mutable)) {
        return false;
    }
    state              = llama_snapshot_source_state::live_mutable;
    seq_id             = -1;
    cell_lo            = 0;
    cell_hi            = 0;
    charged_bytes      = 0;
    pin_table_id       = 0;
    observed_rank_mask = 0;
    pin_count          = 0;
    staged_handoff     = false;
    return true;
}

bool llama_snapshot_source_slot::observe_stage_copy_done(uint64_t rank_mask, uint64_t expected_gen) noexcept {
    if (expected_gen != use_gen || rank_mask == 0) {
        return false;
    }
    if (state != llama_snapshot_source_state::snapshot_pinned &&
        state != llama_snapshot_source_state::d2h_copy_inflight) {
        return false;
    }
    staged_handoff = true;
    return true;
}

bool llama_snapshot_source_slot::observe_snapshot_copy_done(uint64_t rank_mask, uint64_t expected_gen) noexcept {
    if (state != llama_snapshot_source_state::d2h_copy_inflight || expected_gen != use_gen || rank_mask == 0) {
        return false;
    }
    observed_rank_mask |= rank_mask;
    if ((observed_rank_mask & required_rank_mask) == required_rank_mask) {
        if (!llama_snapshot_source_can_transition(state, llama_snapshot_source_state::live_mutable)) {
            return false;
        }
        state              = llama_snapshot_source_state::live_mutable;
        seq_id             = -1;
        cell_lo            = 0;
        cell_hi            = 0;
        charged_bytes      = 0;
        pin_table_id       = 0;
        observed_rank_mask = 0;
        pin_count          = 0;
        staged_handoff     = false;
    }
    return true;
}

//
// 5. llama_graph_exec_slot
//

bool llama_graph_exec_slot::begin_capture(
        uint64_t key,
        uint64_t epoch,
        size_t   nodes,
        uint64_t c_hash,
        uint64_t dev_mask) noexcept {
    if (dev_mask == 0) {
        return false;
    }
    if (!llama_graph_exec_can_transition(state, llama_graph_exec_state::capturing)) {
        return false;
    }
    state              = llama_graph_exec_state::capturing;
    graph_key          = key;
    address_epoch      = epoch;
    n_nodes            = nodes;
    cluster_hash       = c_hash;
    device_mask        = dev_mask;
    use_gen           += 1;
    in_flight_launches = 0;
    launch_claimed     = false;
    retire_requested   = false;
    return true;
}

bool llama_graph_exec_slot::finish_capture_ready() noexcept {
    if (state != llama_graph_exec_state::capturing || retire_requested) {
        return false;
    }
    if (!llama_graph_exec_can_transition(state, llama_graph_exec_state::ready)) {
        return false;
    }
    state = llama_graph_exec_state::ready;
    return true;
}

bool llama_graph_exec_slot::fail_capture_retire() noexcept {
    if (state != llama_graph_exec_state::capturing) {
        return false;
    }
    if (!llama_graph_exec_can_transition(state, llama_graph_exec_state::retiring)) {
        return false;
    }
    state            = llama_graph_exec_state::retiring;
    retire_requested = true;
    launch_claimed   = false;
    return true;
}

bool llama_graph_exec_slot::claim_launch(uint64_t expected_epoch) noexcept {
    if (state != llama_graph_exec_state::ready || launch_claimed || retire_requested) {
        return false;
    }
    if (expected_epoch != 0 && address_epoch != expected_epoch) {
        return false;
    }
    launch_claimed = true;
    return true;
}

bool llama_graph_exec_slot::release_launch_claim() noexcept {
    if (!launch_claimed) {
        return false;
    }
    launch_claimed = false;
    return true;
}

bool llama_graph_exec_slot::begin_execute(uint64_t op, uint64_t rank_mask) noexcept {
    if (rank_mask == 0 || retire_requested || state != llama_graph_exec_state::ready) {
        return false;
    }
    if (!llama_graph_exec_can_transition(state, llama_graph_exec_state::executing)) {
        return false;
    }
    state              = llama_graph_exec_state::executing;
    launch_claimed     = false;
    in_flight_launches += 1;
    operation          = op;
    required_rank_mask = rank_mask;
    observed_rank_mask = 0;
    return true;
}

bool llama_graph_exec_slot::observe_graph_done(uint64_t rank_mask, uint64_t expected_gen) noexcept {
    if (expected_gen != use_gen || rank_mask == 0 || in_flight_launches == 0) {
        return false;
    }
    if (state != llama_graph_exec_state::executing && state != llama_graph_exec_state::retiring) {
        return false;
    }
    observed_rank_mask |= rank_mask;
    if ((observed_rank_mask & required_rank_mask) == required_rank_mask) {
        in_flight_launches -= 1;
        observed_rank_mask = 0;
        if (in_flight_launches == 0 && state == llama_graph_exec_state::executing) {
            if (retire_requested) {
                if (llama_graph_exec_can_transition(state, llama_graph_exec_state::retiring)) {
                    state = llama_graph_exec_state::retiring;
                }
            } else if (llama_graph_exec_can_transition(state, llama_graph_exec_state::ready)) {
                state = llama_graph_exec_state::ready;
            }
        }
    }
    return true;
}

bool llama_graph_exec_slot::begin_donor_update(
        uint64_t expected_epoch,
        size_t   expected_nodes,
        uint64_t expected_cluster_hash) noexcept {
    if (state != llama_graph_exec_state::ready || launch_claimed ||
        in_flight_launches != 0 || retire_requested) {
        return false;
    }
    if (address_epoch != expected_epoch || n_nodes != expected_nodes || cluster_hash != expected_cluster_hash) {
        return false;
    }
    if (!llama_graph_exec_can_transition(state, llama_graph_exec_state::donor_updating)) {
        return false;
    }
    state = llama_graph_exec_state::donor_updating;
    return true;
}

bool llama_graph_exec_slot::finish_donor_update(uint64_t new_key, uint64_t new_epoch) noexcept {
    if (state != llama_graph_exec_state::donor_updating) {
        return false;
    }
    if (retire_requested) {
        if (llama_graph_exec_can_transition(state, llama_graph_exec_state::retiring)) {
            state = llama_graph_exec_state::retiring;
        }
        return false;
    }
    if (!llama_graph_exec_can_transition(state, llama_graph_exec_state::ready)) {
        return false;
    }
    graph_key     = new_key;
    address_epoch = new_epoch;
    use_gen      += 1;
    state         = llama_graph_exec_state::ready;
    return true;
}

bool llama_graph_exec_slot::fail_donor_update(bool old_still_valid) noexcept {
    if (state != llama_graph_exec_state::donor_updating) {
        return false;
    }
    if (old_still_valid && !retire_requested) {
        if (!llama_graph_exec_can_transition(state, llama_graph_exec_state::ready)) {
            return false;
        }
        state = llama_graph_exec_state::ready;
        return true;
    }
    retire_requested = true;
    if (!llama_graph_exec_can_transition(state, llama_graph_exec_state::retiring)) {
        return false;
    }
    state = llama_graph_exec_state::retiring;
    return true;
}

bool llama_graph_exec_slot::request_retire() noexcept {
    if (state == llama_graph_exec_state::retiring) {
        retire_requested = true;
        launch_claimed   = false;
        return true;
    }
    if (!llama_graph_exec_can_transition(state, llama_graph_exec_state::retiring)) {
        return false;
    }
    retire_requested = true;
    launch_claimed   = false;
    state            = llama_graph_exec_state::retiring;
    return true;
}

bool llama_graph_exec_slot::can_destroy() const noexcept {
    return state == llama_graph_exec_state::retiring && in_flight_launches == 0 && !launch_claimed;
}

bool llama_graph_exec_slot::mark_destroyed() noexcept {
    if (!can_destroy() || !llama_graph_exec_can_transition(state, llama_graph_exec_state::destroyed)) {
        return false;
    }
    state     = llama_graph_exec_state::destroyed;
    graph_key = 0;
    return true;
}

bool llama_graph_exec_slot::reclaim_destroyed_slot() noexcept {
    // Fresh physical slot generation; old key is never resurrected.
    if (state != llama_graph_exec_state::destroyed) {
        return false;
    }
    state              = llama_graph_exec_state::empty;
    graph_key          = 0;
    address_epoch      = 0;
    n_nodes            = 0;
    cluster_hash       = 0;
    device_mask        = 1u;
    use_gen           += 1;
    operation          = 0;
    required_rank_mask = 1u;
    observed_rank_mask = 0;
    in_flight_launches = 0;
    launch_claimed     = false;
    retire_requested   = false;
    return true;
}

//
// RAII leases
//

llama_step_grant & llama_step_grant::operator=(llama_step_grant && other) noexcept {
    if (this != &other) {
        if (owner != nullptr) {
            owner->abandon_grant(bundle);
        }
        owner       = other.owner;
        bundle      = other.bundle;
        other.owner = nullptr;
    }
    return *this;
}

llama_step_grant::~llama_step_grant() noexcept {
    if (owner != nullptr) {
        owner->abandon_grant(bundle);
        owner = nullptr;
    }
}

llama_cpu_output_lease & llama_cpu_output_lease::operator=(llama_cpu_output_lease && other) noexcept {
    if (this != &other) {
        release();
        owner       = other.owner;
        use         = other.use;
        other.owner = nullptr;
    }
    return *this;
}

llama_cpu_output_lease::~llama_cpu_output_lease() noexcept {
    release();
}

void llama_cpu_output_lease::release() noexcept {
    if (owner != nullptr) {
        owner->release_output_reader(use);
        owner = nullptr;
    }
}

llama_snapshot_pin_lease & llama_snapshot_pin_lease::operator=(llama_snapshot_pin_lease && other) noexcept {
    if (this != &other) {
        release();
        owner               = other.owner;
        use                 = other.use;
        charged_bytes       = other.charged_bytes;
        other.owner         = nullptr;
        other.charged_bytes = 0;
    }
    return *this;
}

llama_snapshot_pin_lease::~llama_snapshot_pin_lease() noexcept {
    release();
}

void llama_snapshot_pin_lease::release() noexcept {
    if (owner != nullptr) {
        owner->release_snapshot_lease(use);
        owner         = nullptr;
        charged_bytes = 0;
    }
}

//
// llama_lease_book
//

llama_lease_book::llama_lease_book(uint32_t domain) : domain_id(domain) {}

bool llama_lease_book::validate_cold_token_locked(const llama_cold_growth_token & tok, uint32_t needed_pools) const noexcept {
    return tok.valid && tok.domain == domain_id && tok.epoch == cold_epoch &&
           (tok.pools & needed_pools) == needed_pools && is_quiescent_locked(needed_pools);
}

bool llama_lease_book::is_quiescent_locked(uint32_t pool_mask) const noexcept {
    if (pool_mask & LLAMA_POOL_UPLOAD) {
        for (const auto & u : upload_slabs) {
            if (u.state != llama_upload_slab_state::free) {
                return false;
            }
        }
    }
    if (pool_mask & LLAMA_POOL_DEVICE_BANK) {
        for (const auto & d : device_banks) {
            if (d.state != llama_device_bank_state::free || d.downstream_readers != 0) {
                return false;
            }
        }
    }
    if (pool_mask & LLAMA_POOL_OUTPUT) {
        for (const auto & o : compact_outputs) {
            if (o.state != llama_output_slab_state::free || o.active_readers != 0) {
                return false;
            }
        }
        for (const auto & o : full_outputs) {
            if (o.state != llama_output_slab_state::free || o.active_readers != 0) {
                return false;
            }
        }
    }
    if (pool_mask & LLAMA_POOL_SNAPSHOT) {
        for (const auto & k : snapshot_sources) {
            if (k.state != llama_snapshot_source_state::live_mutable) {
                return false;
            }
        }
    }
    if (pool_mask & LLAMA_POOL_GRAPH) {
        for (const auto & g : graph_execs) {
            if (g.state == llama_graph_exec_state::capturing ||
                g.state == llama_graph_exec_state::executing ||
                g.state == llama_graph_exec_state::donor_updating ||
                g.launch_claimed ||
                g.in_flight_launches != 0) {
                return false;
            }
        }
    }
    return true;
}

size_t llama_lease_book::compute_snapshot_charge_locked(size_t total_bytes) const noexcept {
    if (total_bytes == 0 || snap_byte_budget == 0) {
        return 0;
    }
    // Single oversized save charges the full budget so it proceeds chunk-by-chunk while blocking concurrent saves.
    return std::min(total_bytes, snap_byte_budget);
}

std::optional<llama_cold_growth_token> llama_lease_book::acquire_cold_growth_token(uint32_t pool_mask) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    pool_mask &= LLAMA_POOL_ALL;
    if (!is_quiescent_locked(pool_mask)) {
        return std::nullopt;
    }
    return llama_cold_growth_token(domain_id, cold_epoch, pool_mask);
}

bool llama_lease_book::set_pinned_budget_cold(const llama_cold_growth_token & tok, const llama_pinned_budget & next) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (!validate_cold_token_locked(tok, 0)) {
        return false;
    }
    if (next.total_pinned_bytes() > next.pin_limit_bytes) {
        return false;
    }
    budget = next;
    change_version += 1;
    return true;
}

bool llama_lease_book::add_upload_slabs_cold(
        const llama_cold_growth_token & tok,
        uint32_t                        count,
        size_t                          class_bytes,
        bool                            pinned) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (!validate_cold_token_locked(tok, LLAMA_POOL_UPLOAD) || count == 0) {
        return false;
    }
    const size_t rounded = llama_upload_slab_class_bytes(class_bytes);
    if (rounded == 0) {
        return false;
    }
    if (count > std::numeric_limits<size_t>::max() / rounded) {
        return false;
    }
    const size_t add_bytes = static_cast<size_t>(count) * rounded;
    if (pinned && !budget.can_commit(add_bytes)) {
        return false;
    }
    if (pinned) {
        budget.upload_bytes += add_bytes;
    }
    for (uint32_t i = 0; i < count; ++i) {
        llama_upload_slab_slot sl;
        sl.class_bytes = rounded;
        sl.is_pinned   = pinned;
        upload_slabs.push_back(sl);
    }
    change_version += 1;
    return true;
}

bool llama_lease_book::add_device_bank_cold(
        const llama_cold_growth_token & tok,
        size_t                          capacity_bytes,
        uint64_t                        address_epoch,
        uint64_t                        layout_epoch) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (!validate_cold_token_locked(tok, LLAMA_POOL_DEVICE_BANK) || capacity_bytes == 0) {
        return false;
    }
    llama_device_bank_slot bank;
    bank.capacity_bytes = capacity_bytes;
    bank.address_epoch  = address_epoch == 0 ? 1 : address_epoch;
    bank.layout_epoch   = layout_epoch == 0 ? 1 : layout_epoch;
    device_banks.push_back(bank);
    change_version += 1;
    return true;
}

bool llama_lease_book::bump_device_bank_epoch_cold(const llama_cold_growth_token & tok, uint32_t slot) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (!validate_cold_token_locked(tok, LLAMA_POOL_DEVICE_BANK) || slot >= device_banks.size()) {
        return false;
    }
    if (!device_banks[slot].bump_address_epoch()) {
        return false;
    }
    change_version += 1;
    return true;
}

bool llama_lease_book::add_output_slab_cold(
        const llama_cold_growth_token & tok,
        bool                            full_vocab,
        size_t                          capacity_bytes,
        uint32_t                        max_rows,
        bool                            pinned) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (!validate_cold_token_locked(tok, LLAMA_POOL_OUTPUT) || capacity_bytes == 0 || max_rows == 0) {
        return false;
    }
    if (pinned && !budget.can_commit(capacity_bytes)) {
        return false;
    }
    if (pinned) {
        if (full_vocab) {
            budget.full_output_bytes += capacity_bytes;
        } else {
            budget.compact_output_bytes += capacity_bytes;
        }
    }
    llama_output_slab_slot sl;
    sl.is_full_vocab  = full_vocab;
    sl.capacity_bytes = capacity_bytes;
    sl.max_rows       = max_rows;
    if (full_vocab) {
        full_outputs.push_back(sl);
    } else {
        compact_outputs.push_back(sl);
    }
    change_version += 1;
    return true;
}

bool llama_lease_book::resize_output_slab_cold(
        const llama_cold_growth_token & tok,
        bool                            full_vocab,
        uint32_t                        slot,
        size_t                          new_bytes,
        uint32_t                        new_max_rows) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (!validate_cold_token_locked(tok, LLAMA_POOL_OUTPUT) || new_bytes == 0 || new_max_rows == 0) {
        return false;
    }
    auto & vec = full_vocab ? full_outputs : compact_outputs;
    if (slot >= vec.size() || !vec[slot].can_reuse_for_write()) {
        return false;
    }
    const size_t old_bytes = vec[slot].capacity_bytes;
    size_t & tracked = full_vocab ? budget.full_output_bytes : budget.compact_output_bytes;
    if (new_bytes > old_bytes) {
        const size_t delta = new_bytes - old_bytes;
        if (tracked >= old_bytes && !budget.can_commit(delta)) {
            return false;
        }
        if (tracked >= old_bytes) {
            tracked += delta;
        }
    } else if (old_bytes > new_bytes && tracked >= old_bytes - new_bytes) {
        tracked -= (old_bytes - new_bytes);
    }
    vec[slot].capacity_bytes = new_bytes;
    vec[slot].max_rows       = new_max_rows;
    change_version += 1;
    return true;
}

bool llama_lease_book::add_snapshot_slots_cold(const llama_cold_growth_token & tok, uint32_t count) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (!validate_cold_token_locked(tok, LLAMA_POOL_SNAPSHOT) || count == 0) {
        return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        snapshot_sources.emplace_back();
    }
    change_version += 1;
    return true;
}

bool llama_lease_book::configure_snapshot_budget_cold(
        const llama_cold_growth_token & tok,
        size_t                          byte_budget,
        uint32_t                        max_inflight_saves) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (!validate_cold_token_locked(tok, LLAMA_POOL_SNAPSHOT)) {
        return false;
    }
    snap_byte_budget  = byte_budget;
    snap_max_inflight = max_inflight_saves;
    change_version   += 1;
    return true;
}

bool llama_lease_book::add_graph_slots_cold(const llama_cold_growth_token & tok, uint32_t count) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (!validate_cold_token_locked(tok, LLAMA_POOL_GRAPH) || count == 0) {
        return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        graph_execs.emplace_back();
    }
    change_version += 1;
    return true;
}

llama_capacity_decision llama_lease_book::query_capacity_locked(const llama_step_demand & demand) const noexcept {
    llama_capacity_decision res;
    res.fit                       = llama_resource_fit::fits_hot;
    res.witness.observed_change_seq = change_version;
    res.waits.observed_change_seq = change_version;

    bool has_cold = false;
    bool has_wait = false;

    const auto mark_cold = [&](llama_resource_pool_kind pool, size_t bytes, uint32_t count, uint64_t key, bool hard) {
        if (!has_cold) {
            has_cold                     = true;
            res.cold.pool                = pool;
            res.cold.needed_bytes        = bytes;
            res.cold.needed_count        = count;
            res.cold.missing_key         = key;
            res.cold.exceeds_hard_budget = hard;
        }
    };

    // 1. Host upload staging slabs: assign distinct free slots without double-counting.
    if (demand.upload_count > LLAMA_MAX_UPLOADS_PER_STEP) {
        mark_cold(llama_resource_pool_kind::upload_slab, 0, demand.upload_count, 0, true);
    } else if (demand.upload_count > 0) {
        std::vector<uint8_t> claimed_free(upload_slabs.size(), 0);
        std::vector<uint8_t> claimed_total(upload_slabs.size(), 0);
        res.witness.upload_count = demand.upload_count;

        for (uint32_t req = 0; req < demand.upload_count; ++req) {
            const size_t need_cls = llama_upload_slab_class_bytes(demand.upload_bytes[req]);
            if (need_cls == 0) {
                mark_cold(llama_resource_pool_kind::upload_slab, demand.upload_bytes[req], 1, 0, true);
                continue;
            }
            // Best-fit among free slabs of class >= need_cls.
            int32_t best_free = -1;
            for (size_t i = 0; i < upload_slabs.size(); ++i) {
                if (claimed_free[i] || upload_slabs[i].state != llama_upload_slab_state::free) {
                    continue;
                }
                if (upload_slabs[i].class_bytes >= need_cls) {
                    if (best_free < 0 || upload_slabs[i].class_bytes < upload_slabs[best_free].class_bytes) {
                        best_free = static_cast<int32_t>(i);
                    }
                }
            }
            // Also check total capacity (free or busy) to separate MustWait from ColdGrowthRequired.
            int32_t best_any = -1;
            for (size_t i = 0; i < upload_slabs.size(); ++i) {
                if (claimed_total[i] || upload_slabs[i].class_bytes < need_cls) {
                    continue;
                }
                if (best_any < 0 || upload_slabs[i].class_bytes < upload_slabs[best_any].class_bytes) {
                    best_any = static_cast<int32_t>(i);
                }
            }
            if (best_any < 0) {
                mark_cold(llama_resource_pool_kind::upload_slab, need_cls, 1, 0, !budget.can_commit(need_cls));
                continue;
            }
            claimed_total[best_any] = 1;
            if (best_free >= 0) {
                claimed_free[best_free] = 1;
                res.witness.upload_slots[req] = static_cast<uint32_t>(best_free);
            } else {
                has_wait = true;
                res.waits.push(llama_resource_pool_kind::upload_slab, static_cast<uint32_t>(best_any), change_version);
            }
        }
    }

    // 2. Device input / scratch bank.
    if (demand.need_device_bank) {
        int32_t free_idx = -1;
        int32_t busy_idx = -1;
        for (size_t i = 0; i < device_banks.size(); ++i) {
            const auto & b = device_banks[i];
            if (b.capacity_bytes < demand.device_bank_bytes) {
                continue;
            }
            if (demand.expected_address_epoch != 0 && b.address_epoch != demand.expected_address_epoch) {
                continue;
            }
            if (demand.expected_layout_epoch != 0 && b.layout_epoch != demand.expected_layout_epoch) {
                continue;
            }
            if (b.state == llama_device_bank_state::free && b.downstream_readers == 0) {
                free_idx = static_cast<int32_t>(i);
                break;
            }
            if (busy_idx < 0) {
                busy_idx = static_cast<int32_t>(i);
            }
        }
        if (free_idx >= 0) {
            res.witness.device_bank_slot = free_idx;
        } else if (busy_idx >= 0) {
            has_wait = true;
            res.waits.push(llama_resource_pool_kind::device_bank, static_cast<uint32_t>(busy_idx), change_version);
        } else {
            mark_cold(llama_resource_pool_kind::device_bank, demand.device_bank_bytes, 1, demand.expected_address_epoch, false);
        }
    }

    // 3a. Compact output readback slab.
    if (demand.need_compact_output) {
        int32_t free_idx = -1;
        int32_t busy_idx = -1;
        for (size_t i = 0; i < compact_outputs.size(); ++i) {
            const auto & o = compact_outputs[i];
            if (o.capacity_bytes < demand.compact_output_bytes || o.max_rows < demand.compact_output_rows) {
                continue;
            }
            if (o.can_reuse_for_write()) {
                free_idx = static_cast<int32_t>(i);
                break;
            }
            if (busy_idx < 0) {
                busy_idx = static_cast<int32_t>(i);
            }
        }
        if (free_idx >= 0) {
            res.witness.compact_output_slot = free_idx;
        } else if (busy_idx >= 0) {
            has_wait = true;
            res.waits.push(llama_resource_pool_kind::output_compact, static_cast<uint32_t>(busy_idx), change_version);
        } else {
            mark_cold(llama_resource_pool_kind::output_compact, demand.compact_output_bytes, demand.compact_output_rows, 0,
                      !budget.can_commit(demand.compact_output_bytes));
        }
    }

    // 3b. Full-vocab output readback slab (independent from compact pool).
    if (demand.need_full_output) {
        int32_t free_idx = -1;
        int32_t busy_idx = -1;
        for (size_t i = 0; i < full_outputs.size(); ++i) {
            const auto & o = full_outputs[i];
            if (o.capacity_bytes < demand.full_output_bytes || o.max_rows < demand.full_output_rows) {
                continue;
            }
            if (o.can_reuse_for_write()) {
                free_idx = static_cast<int32_t>(i);
                break;
            }
            if (busy_idx < 0) {
                busy_idx = static_cast<int32_t>(i);
            }
        }
        if (free_idx >= 0) {
            res.witness.full_output_slot = free_idx;
        } else if (busy_idx >= 0) {
            has_wait = true;
            res.waits.push(llama_resource_pool_kind::output_full, static_cast<uint32_t>(busy_idx), change_version);
        } else {
            mark_cold(llama_resource_pool_kind::output_full, demand.full_output_bytes, demand.full_output_rows, 0,
                      !budget.can_commit(demand.full_output_bytes));
        }
    }

    // 4a. Check whether writable KV cells conflict with an active snapshot pin.
    if (demand.check_kv_write_conflict && demand.kv_write_cell_lo < demand.kv_write_cell_hi) {
        for (size_t i = 0; i < snapshot_sources.size(); ++i) {
            const auto & s = snapshot_sources[i];
            if (s.state == llama_snapshot_source_state::live_mutable) {
                continue;
            }
            if (s.strm == demand.kv_write_strm &&
                s.cell_lo < demand.kv_write_cell_hi &&
                demand.kv_write_cell_lo < s.cell_hi) {
                has_wait = true;
                res.waits.push(llama_resource_pool_kind::snapshot_source, static_cast<uint32_t>(i), change_version);
                break;
            }
        }
        if (!has_wait && pin_table != nullptr &&
            pin_table->is_range_pinned(demand.kv_write_strm, demand.kv_write_cell_lo, demand.kv_write_cell_hi)) {
            has_wait = true;
            res.waits.push(llama_resource_pool_kind::snapshot_source, 0, change_version);
        }
    }

    // 4b. Snapshot source pin + bounded background byte budget.
    if (demand.need_snapshot_pin) {
        if (snapshot_sources.empty() || snap_max_inflight == 0 || snap_byte_budget == 0) {
            mark_cold(llama_resource_pool_kind::snapshot_source, demand.snapshot_bytes, 1, 0, true);
        } else {
            int32_t free_snap = -1;
            for (size_t i = 0; i < snapshot_sources.size(); ++i) {
                if (snapshot_sources[i].state == llama_snapshot_source_state::live_mutable) {
                    free_snap = static_cast<int32_t>(i);
                    break;
                }
            }
            const size_t charge = compute_snapshot_charge_locked(demand.snapshot_bytes);
            const bool budget_ok = snap_active_count < snap_max_inflight &&
                                   charge <= snap_byte_budget - snap_inflight_used;
            if (free_snap >= 0 && budget_ok) {
                res.witness.snapshot_slot = free_snap;
            } else {
                has_wait = true;
                res.waits.push(
                        budget_ok ? llama_resource_pool_kind::snapshot_source : llama_resource_pool_kind::snapshot_budget,
                        0,
                        change_version);
            }
        }
    }

    // 5. CUDA graph executable pool: only exact Ready match is hot; Executing match is MustWait; absent/donor-only is ColdGrowthRequired.
    if (demand.need_graph_exec) {
        int32_t ready_idx = -1;
        int32_t busy_idx  = -1;
        for (size_t i = 0; i < graph_execs.size(); ++i) {
            const auto & g = graph_execs[i];
            if (g.graph_key != demand.graph_key || g.retire_requested) {
                continue;
            }
            if (demand.expected_address_epoch != 0 && g.address_epoch != demand.expected_address_epoch) {
                continue;
            }
            if (demand.graph_n_nodes != 0 && g.n_nodes != demand.graph_n_nodes) {
                continue;
            }
            if (demand.graph_cluster_hash != 0 && g.cluster_hash != demand.graph_cluster_hash) {
                continue;
            }
            if (g.state == llama_graph_exec_state::ready && !g.launch_claimed) {
                ready_idx = static_cast<int32_t>(i);
                break;
            }
            if (g.state == llama_graph_exec_state::executing ||
                (g.state == llama_graph_exec_state::ready && g.launch_claimed)) {
                busy_idx = static_cast<int32_t>(i);
            }
        }
        if (ready_idx >= 0) {
            res.witness.graph_exec_slot = ready_idx;
        } else if (busy_idx >= 0) {
            has_wait = true;
            res.waits.push(llama_resource_pool_kind::graph_exec, static_cast<uint32_t>(busy_idx), change_version);
        } else {
            mark_cold(llama_resource_pool_kind::graph_exec, demand.graph_n_nodes, 1, demand.graph_key, false);
        }
    }

    if (has_cold) {
        res.fit = llama_resource_fit::cold_growth_required;
    } else if (has_wait) {
        res.fit = llama_resource_fit::must_wait;
    } else {
        res.fit = llama_resource_fit::fits_hot;
    }
    return res;
}

llama_capacity_decision llama_lease_book::query_capacity(const llama_step_demand & demand) const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    return query_capacity_locked(demand);
}

llama_bind_result llama_lease_book::try_bind(
        const llama_step_demand     & demand,
        const llama_binding_witness * hint) noexcept {
    std::lock_guard<std::mutex> lock(mutex);

    // Reject stale arena epoch descriptors before querying capacity.
    if ((demand.need_device_bank || demand.need_graph_exec) &&
        demand.expected_address_epoch != 0 && !device_banks.empty()) {
        bool any_epoch_match = false;
        uint64_t latest_epoch = 0;
        for (const auto & b : device_banks) {
            latest_epoch = std::max(latest_epoch, b.address_epoch);
            if (b.address_epoch == demand.expected_address_epoch) {
                any_epoch_match = true;
            }
        }
        if (!any_epoch_match && latest_epoch > demand.expected_address_epoch) {
            return llama_stale_descriptor{ demand.expected_address_epoch, latest_epoch };
        }
    }

    // Revalidate atomically under lock; hint is accepted only if every hinted slot is verified valid.
    const llama_capacity_decision decision = query_capacity_locked(demand);
    if (decision.fit == llama_resource_fit::cold_growth_required) {
        return decision.cold;
    }
    if (decision.fit == llama_resource_fit::must_wait) {
        return decision.waits;
    }

    const llama_binding_witness * chosen = &decision.witness;
    if (hint != nullptr && hint->observed_change_seq == change_version && hint->upload_count == demand.upload_count) {
        bool hint_valid = true;
        for (uint32_t i = 0; i < hint->upload_count && hint_valid; ++i) {
            const uint32_t s = hint->upload_slots[i];
            const size_t need_cls = llama_upload_slab_class_bytes(demand.upload_bytes[i]);
            if (s >= upload_slabs.size() || need_cls == 0 ||
                upload_slabs[s].state != llama_upload_slab_state::free ||
                upload_slabs[s].class_bytes < need_cls) {
                hint_valid = false;
                break;
            }
            for (uint32_t j = 0; j < i; ++j) {
                if (hint->upload_slots[j] == s) {
                    hint_valid = false;
                    break;
                }
            }
        }
        if (hint_valid && demand.need_device_bank) {
            const int32_t s = hint->device_bank_slot;
            hint_valid = s >= 0 && static_cast<size_t>(s) < device_banks.size() &&
                device_banks[s].state == llama_device_bank_state::free &&
                device_banks[s].downstream_readers == 0 &&
                device_banks[s].capacity_bytes >= demand.device_bank_bytes &&
                (demand.expected_address_epoch == 0 || device_banks[s].address_epoch == demand.expected_address_epoch) &&
                (demand.expected_layout_epoch == 0 || device_banks[s].layout_epoch == demand.expected_layout_epoch);
        }
        if (hint_valid && demand.need_compact_output) {
            const int32_t s = hint->compact_output_slot;
            hint_valid = s >= 0 && static_cast<size_t>(s) < compact_outputs.size() &&
                compact_outputs[s].can_reuse_for_write() &&
                compact_outputs[s].capacity_bytes >= demand.compact_output_bytes &&
                compact_outputs[s].max_rows >= demand.compact_output_rows;
        }
        if (hint_valid && demand.need_full_output) {
            const int32_t s = hint->full_output_slot;
            hint_valid = s >= 0 && static_cast<size_t>(s) < full_outputs.size() &&
                full_outputs[s].can_reuse_for_write() &&
                full_outputs[s].capacity_bytes >= demand.full_output_bytes &&
                full_outputs[s].max_rows >= demand.full_output_rows;
        }
        if (hint_valid && demand.need_snapshot_pin) {
            const int32_t s = hint->snapshot_slot;
            hint_valid = s >= 0 && static_cast<size_t>(s) < snapshot_sources.size() &&
                snapshot_sources[s].state == llama_snapshot_source_state::live_mutable;
        }
        if (hint_valid && demand.need_graph_exec) {
            const int32_t s = hint->graph_exec_slot;
            hint_valid = s >= 0 && static_cast<size_t>(s) < graph_execs.size() &&
                graph_execs[s].state == llama_graph_exec_state::ready &&
                !graph_execs[s].launch_claimed && !graph_execs[s].retire_requested &&
                graph_execs[s].graph_key == demand.graph_key &&
                (demand.expected_address_epoch == 0 || graph_execs[s].address_epoch == demand.expected_address_epoch) &&
                (demand.graph_n_nodes == 0 || graph_execs[s].n_nodes == demand.graph_n_nodes) &&
                (demand.graph_cluster_hash == 0 || graph_execs[s].cluster_hash == demand.graph_cluster_hash);
        }
        if (hint_valid) {
            chosen = hint;
        }
    }

    // Publish all reservations atomically; every slot was already verified free above.
    llama_submitted_step bundle;
    bundle.operation    = demand.operation;
    bundle.upload_count = chosen->upload_count;

    for (uint32_t i = 0; i < chosen->upload_count; ++i) {
        const uint32_t slot = chosen->upload_slots[i];
        auto & sl = upload_slabs[slot];
        sl.begin_cpu_write(demand.upload_bytes[i], demand.operation, demand.required_rank_mask);
        bundle.upload_uses[i] = { domain_id, llama_resource_pool_kind::upload_slab, slot, sl.use_gen, demand.operation };
    }

    if (chosen->device_bank_slot >= 0) {
        const uint32_t slot = static_cast<uint32_t>(chosen->device_bank_slot);
        auto & bank = device_banks[slot];
        bank.bind_to_step(demand.operation, demand.required_rank_mask);
        bundle.device_bank_use = llama_resource_use{ domain_id, llama_resource_pool_kind::device_bank, slot, bank.use_gen, demand.operation };
    }

    if (chosen->compact_output_slot >= 0) {
        const uint32_t slot = static_cast<uint32_t>(chosen->compact_output_slot);
        auto & out = compact_outputs[slot];
        out.begin_gpu_write(demand.operation, demand.required_rank_mask, /*mark_issued=*/ false, demand.readback_rank_mask);
        bundle.compact_output_use = llama_resource_use{ domain_id, llama_resource_pool_kind::output_compact, slot, out.use_gen, demand.operation };
    }

    if (chosen->full_output_slot >= 0) {
        const uint32_t slot = static_cast<uint32_t>(chosen->full_output_slot);
        auto & out = full_outputs[slot];
        out.begin_gpu_write(demand.operation, demand.required_rank_mask, /*mark_issued=*/ false, demand.readback_rank_mask);
        bundle.full_output_use = llama_resource_use{ domain_id, llama_resource_pool_kind::output_full, slot, out.use_gen, demand.operation };
    }

    if (chosen->snapshot_slot >= 0) {
        const uint32_t slot = static_cast<uint32_t>(chosen->snapshot_slot);
        auto & snap = snapshot_sources[slot];
        const size_t charge = compute_snapshot_charge_locked(demand.snapshot_bytes);
        snap.pin(demand.snapshot_seq_id, demand.snapshot_strm, demand.snapshot_cell_lo, demand.snapshot_cell_hi,
                 charge, demand.operation, demand.required_rank_mask);
        snap_inflight_used += charge;
        snap_active_count  += 1;
        if (pin_table != nullptr && demand.snapshot_cell_lo < demand.snapshot_cell_hi) {
            snap.pin_table_id = pin_table->pin_range(
                    demand.snapshot_seq_id, demand.snapshot_strm, demand.snapshot_cell_lo, demand.snapshot_cell_hi, charge);
        }
        bundle.snapshot_use = llama_resource_use{ domain_id, llama_resource_pool_kind::snapshot_source, slot, snap.use_gen, demand.operation };
    }

    if (chosen->graph_exec_slot >= 0) {
        const uint32_t slot = static_cast<uint32_t>(chosen->graph_exec_slot);
        auto & g = graph_execs[slot];
        g.claim_launch(demand.expected_address_epoch);
        bundle.graph_exec_use = llama_resource_use{ domain_id, llama_resource_pool_kind::graph_exec, slot, g.use_gen, demand.operation };
    }

    cold_epoch     += 1;
    change_version += 1;
    return llama_step_grant(*this, bundle);
}

llama_submitted_step llama_lease_book::submit(llama_step_grant && grant) noexcept {
    llama_submitted_step res = grant.bundle;
    if (grant.owner == nullptr) {
        return res;
    }
    std::lock_guard<std::mutex> lock(mutex);

    for (uint32_t i = 0; i < res.upload_count; ++i) {
        const auto & u = res.upload_uses[i];
        if (u.slot < upload_slabs.size() && upload_slabs[u.slot].use_gen == u.use_gen) {
            upload_slabs[u.slot].seal_h2d();
        }
    }
    if (res.device_bank_use) {
        const auto & u = *res.device_bank_use;
        if (u.slot < device_banks.size() && device_banks[u.slot].use_gen == u.use_gen) {
            device_banks[u.slot].begin_gpu_read();
        }
    }
    if (res.compact_output_use) {
        const auto & u = *res.compact_output_use;
        if (u.slot < compact_outputs.size() && compact_outputs[u.slot].use_gen == u.use_gen) {
            compact_outputs[u.slot].mark_write_issued();
        }
    }
    if (res.full_output_use) {
        const auto & u = *res.full_output_use;
        if (u.slot < full_outputs.size() && full_outputs[u.slot].use_gen == u.use_gen) {
            full_outputs[u.slot].mark_write_issued();
        }
    }
    if (res.snapshot_use) {
        const auto & u = *res.snapshot_use;
        if (u.slot < snapshot_sources.size() && snapshot_sources[u.slot].use_gen == u.use_gen) {
            snapshot_sources[u.slot].begin_d2h(u.use_gen);
            if (pin_table != nullptr && snapshot_sources[u.slot].pin_table_id != 0) {
                pin_table->mark_d2h_inflight(snapshot_sources[u.slot].pin_table_id);
            }
        }
    }
    if (res.graph_exec_use) {
        const auto & u = *res.graph_exec_use;
        if (u.slot < graph_execs.size() && graph_execs[u.slot].use_gen == u.use_gen) {
            const uint64_t mask = graph_execs[u.slot].device_mask ? graph_execs[u.slot].device_mask : 1u;
            graph_execs[u.slot].begin_execute(res.operation, mask);
        }
    }

    grant.owner = nullptr;
    change_version += 1;
    return res;
}

void llama_lease_book::abandon_grant(const llama_submitted_step & bundle) noexcept {
    std::lock_guard<std::mutex> lock(mutex);

    for (uint32_t i = 0; i < bundle.upload_count; ++i) {
        const auto & u = bundle.upload_uses[i];
        if (u.slot < upload_slabs.size() && upload_slabs[u.slot].use_gen == u.use_gen) {
            upload_slabs[u.slot].abort_cpu_write();
        }
    }
    if (bundle.device_bank_use) {
        const auto & u = *bundle.device_bank_use;
        if (u.slot < device_banks.size() && device_banks[u.slot].use_gen == u.use_gen) {
            device_banks[u.slot].abort_bind();
        }
    }
    if (bundle.compact_output_use) {
        const auto & u = *bundle.compact_output_use;
        if (u.slot < compact_outputs.size() && compact_outputs[u.slot].use_gen == u.use_gen) {
            compact_outputs[u.slot].abort_gpu_write();
        }
    }
    if (bundle.full_output_use) {
        const auto & u = *bundle.full_output_use;
        if (u.slot < full_outputs.size() && full_outputs[u.slot].use_gen == u.use_gen) {
            full_outputs[u.slot].abort_gpu_write();
        }
    }
    if (bundle.snapshot_use) {
        const auto & u = *bundle.snapshot_use;
        if (u.slot < snapshot_sources.size() && snapshot_sources[u.slot].use_gen == u.use_gen) {
            const size_t charge = snapshot_sources[u.slot].charged_bytes;
            const uint64_t tid  = snapshot_sources[u.slot].pin_table_id;
            if (snapshot_sources[u.slot].cancel_pin(u.use_gen)) {
                snap_inflight_used = snap_inflight_used >= charge ? snap_inflight_used - charge : 0;
                if (snap_active_count > 0) {
                    snap_active_count -= 1;
                }
                if (pin_table != nullptr && tid != 0) {
                    pin_table->cancel_pin(tid);
                }
            }
        }
    }
    if (bundle.graph_exec_use) {
        const auto & u = *bundle.graph_exec_use;
        if (u.slot < graph_execs.size() && graph_execs[u.slot].use_gen == u.use_gen) {
            graph_execs[u.slot].release_launch_claim();
        }
    }

    change_version += 1;
}

bool llama_lease_book::observe(const llama_backend_receipt & receipt) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    const auto & u = receipt.use;
    if (u.domain != domain_id || receipt.rank_mask == 0) {
        return false;
    }

    bool ok = false;
    switch (receipt.fact) {
        case llama_backend_fact::h2d_done:
            if (u.pool == llama_resource_pool_kind::upload_slab && u.slot < upload_slabs.size()) {
                ok = upload_slabs[u.slot].observe_h2d_done(receipt.rank_mask, u.use_gen);
            }
            break;
        case llama_backend_fact::compute_done:
            if (u.pool == llama_resource_pool_kind::device_bank && u.slot < device_banks.size()) {
                ok = device_banks[u.slot].observe_compute_done(receipt.rank_mask, u.use_gen);
            } else if (u.pool == llama_resource_pool_kind::output_compact && u.slot < compact_outputs.size()) {
                ok = compact_outputs[u.slot].observe_compute_done(receipt.rank_mask, u.use_gen);
            } else if (u.pool == llama_resource_pool_kind::output_full && u.slot < full_outputs.size()) {
                ok = full_outputs[u.slot].observe_compute_done(receipt.rank_mask, u.use_gen);
            }
            break;
        case llama_backend_fact::readback_done:
            if (u.pool == llama_resource_pool_kind::output_compact && u.slot < compact_outputs.size()) {
                ok = compact_outputs[u.slot].observe_readback_done(receipt.rank_mask, u.use_gen);
            } else if (u.pool == llama_resource_pool_kind::output_full && u.slot < full_outputs.size()) {
                ok = full_outputs[u.slot].observe_readback_done(receipt.rank_mask, u.use_gen);
            }
            break;
        case llama_backend_fact::stage_copy_done:
            if (u.pool == llama_resource_pool_kind::snapshot_source && u.slot < snapshot_sources.size()) {
                auto & s = snapshot_sources[u.slot];
                const uint64_t tid = s.pin_table_id;
                ok = s.observe_stage_copy_done(receipt.rank_mask, u.use_gen);
                // Stage D2D copy releases original live source span while spare row keeps the D2H lease.
                if (ok && pin_table != nullptr && tid != 0) {
                    if (!pin_table->cancel_pin(tid)) {
                        pin_table->complete_d2h(tid);
                    }
                    s.pin_table_id = 0;
                }
            }
            break;
        case llama_backend_fact::snapshot_copy_done:
            if (u.pool == llama_resource_pool_kind::snapshot_source && u.slot < snapshot_sources.size()) {
                auto & s = snapshot_sources[u.slot];
                const size_t charge = s.charged_bytes;
                const uint64_t tid  = s.pin_table_id;
                ok = s.observe_snapshot_copy_done(receipt.rank_mask, u.use_gen);
                if (ok && s.state == llama_snapshot_source_state::live_mutable) {
                    snap_inflight_used = snap_inflight_used >= charge ? snap_inflight_used - charge : 0;
                    if (snap_active_count > 0) {
                        snap_active_count -= 1;
                    }
                    if (pin_table != nullptr && tid != 0) {
                        pin_table->complete_d2h(tid);
                    }
                }
            }
            break;
        case llama_backend_fact::graph_done:
            if (u.pool == llama_resource_pool_kind::graph_exec && u.slot < graph_execs.size()) {
                ok = graph_execs[u.slot].observe_graph_done(receipt.rank_mask, u.use_gen);
            }
            break;
    }

    if (ok) {
        change_version += 1;
    }
    return ok;
}

//
// Output readback direct lifecycle helpers
//

llama_lease_book::output_bind_result llama_lease_book::stage_output_write(
        bool     prefer_compact,
        uint64_t op,
        uint64_t compute_rank_mask,
        uint64_t readback_rank_mask) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    const bool use_compact = prefer_compact && !compact_outputs.empty();
    auto & vec = use_compact ? compact_outputs : full_outputs;
    if (vec.empty()) {
        return { std::nullopt, false };
    }
    for (uint32_t slot = 0; slot < vec.size(); ++slot) {
        if (vec[slot].begin_gpu_write(op, compute_rank_mask, /*mark_issued=*/ false, readback_rank_mask)) {
            cold_epoch     += 1;
            change_version += 1;
            const auto pool = use_compact ? llama_resource_pool_kind::output_compact : llama_resource_pool_kind::output_full;
            return { llama_resource_use{ domain_id, pool, slot, vec[slot].use_gen, op }, true };
        }
    }
    return { std::nullopt, true };
}

bool llama_lease_book::mark_output_write_issued(llama_resource_use use) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (use.domain != domain_id ||
        (use.pool != llama_resource_pool_kind::output_full && use.pool != llama_resource_pool_kind::output_compact)) {
        return false;
    }
    auto & vec = (use.pool == llama_resource_pool_kind::output_full) ? full_outputs : compact_outputs;
    if (use.slot >= vec.size() || vec[use.slot].use_gen != use.use_gen) {
        return false;
    }
    if (!vec[use.slot].mark_write_issued()) {
        return false;
    }
    change_version += 1;
    return true;
}

bool llama_lease_book::reclaim_drained_output_write(llama_resource_use use) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (use.domain != domain_id ||
        (use.pool != llama_resource_pool_kind::output_full && use.pool != llama_resource_pool_kind::output_compact)) {
        return false;
    }
    auto & vec = (use.pool == llama_resource_pool_kind::output_full) ? full_outputs : compact_outputs;
    if (use.slot >= vec.size() || vec[use.slot].use_gen != use.use_gen) {
        return false;
    }
    if (!vec[use.slot].reclaim_drained_write(use.use_gen)) {
        return false;
    }
    change_version += 1;
    return true;
}

std::optional<llama_resource_use> llama_lease_book::begin_output_write(
        bool     full_vocab,
        uint32_t slot,
        uint64_t op,
        uint64_t rank_mask) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    auto & vec = full_vocab ? full_outputs : compact_outputs;
    if (slot >= vec.size()) {
        return std::nullopt;
    }
    if (!vec[slot].begin_gpu_write(op, rank_mask, /*mark_issued=*/ true)) {
        return std::nullopt;
    }
    change_version += 1;
    const auto pool = full_vocab ? llama_resource_pool_kind::output_full : llama_resource_pool_kind::output_compact;
    return llama_resource_use{ domain_id, pool, slot, vec[slot].use_gen, op };
}

bool llama_lease_book::abort_output_write(bool full_vocab, uint32_t slot, uint64_t expected_gen) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    auto & vec = full_vocab ? full_outputs : compact_outputs;
    if (slot >= vec.size() || vec[slot].use_gen != expected_gen) {
        return false;
    }
    if (!vec[slot].abort_gpu_write()) {
        return false;
    }
    change_version += 1;
    return true;
}

bool llama_lease_book::finalize_output_host_view(bool full_vocab, uint32_t slot, uint64_t expected_gen) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    auto & vec = full_vocab ? full_outputs : compact_outputs;
    if (slot >= vec.size()) {
        return false;
    }
    if (!vec[slot].finalize_host_view(expected_gen)) {
        return false;
    }
    change_version += 1;
    return true;
}

std::optional<llama_cpu_output_lease> llama_lease_book::acquire_output_read_lease(
        bool     full_vocab,
        uint32_t slot,
        uint64_t expected_gen) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    auto & vec = full_vocab ? full_outputs : compact_outputs;
    if (slot >= vec.size()) {
        return std::nullopt;
    }
    if (!vec[slot].acquire_reader(expected_gen)) {
        return std::nullopt;
    }
    const auto pool = full_vocab ? llama_resource_pool_kind::output_full : llama_resource_pool_kind::output_compact;
    llama_resource_use u{ domain_id, pool, slot, vec[slot].use_gen, vec[slot].operation };
    return llama_cpu_output_lease(*this, u);
}

bool llama_lease_book::drop_output_delivery_claim(bool full_vocab, uint32_t slot, uint64_t expected_gen) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    auto & vec = full_vocab ? full_outputs : compact_outputs;
    if (slot >= vec.size()) {
        return false;
    }
    if (!vec[slot].drop_delivery_claim(expected_gen)) {
        return false;
    }
    change_version += 1;
    return true;
}

void llama_lease_book::release_output_reader(llama_resource_use use) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    auto & vec = (use.pool == llama_resource_pool_kind::output_full) ? full_outputs : compact_outputs;
    if (use.slot < vec.size() && vec[use.slot].release_reader(use.use_gen)) {
        change_version += 1;
    }
}

bool llama_lease_book::output_has_active_readers(bool full_vocab, uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    const auto & vec = full_vocab ? full_outputs : compact_outputs;
    return slot < vec.size() && vec[slot].active_readers > 0;
}

uint32_t llama_lease_book::output_active_reader_count(bool full_vocab, uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    const auto & vec = full_vocab ? full_outputs : compact_outputs;
    return slot < vec.size() ? vec[slot].active_readers : 0;
}

uint32_t llama_lease_book::output_active_reader_count_for(llama_resource_use use) const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (use.domain != domain_id ||
        (use.pool != llama_resource_pool_kind::output_full && use.pool != llama_resource_pool_kind::output_compact)) {
        return 0;
    }
    const auto & vec = (use.pool == llama_resource_pool_kind::output_full) ? full_outputs : compact_outputs;
    if (use.slot >= vec.size() || vec[use.slot].use_gen != use.use_gen) {
        return 0;
    }
    return vec[use.slot].active_readers;
}

bool llama_lease_book::output_has_delivery_claim(bool full_vocab, uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    const auto & vec = full_vocab ? full_outputs : compact_outputs;
    return slot < vec.size() && vec[slot].delivery_claims > 0;
}

uint32_t llama_lease_book::total_output_active_readers() const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    uint32_t total = 0;
    for (const auto & s : compact_outputs) {
        total += s.active_readers;
    }
    for (const auto & s : full_outputs) {
        total += s.active_readers;
    }
    return total;
}

bool llama_lease_book::any_output_has_active_readers() const noexcept {
    return total_output_active_readers() > 0;
}

llama_output_slab_state llama_lease_book::output_state(bool full_vocab, uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    const auto & vec = full_vocab ? full_outputs : compact_outputs;
    return slot < vec.size() ? vec[slot].state : llama_output_slab_state::free;
}

uint64_t llama_lease_book::output_generation(bool full_vocab, uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    const auto & vec = full_vocab ? full_outputs : compact_outputs;
    return slot < vec.size() ? vec[slot].use_gen : 0;
}

//
// Output and bank lifecycle addressed by the use a step bound
//

bool llama_lease_book::has_output_pool(bool full_vocab) const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    return full_vocab ? !full_outputs.empty() : !compact_outputs.empty();
}

bool llama_lease_book::finalize_output_host_view(llama_resource_use use) noexcept {
    return use.domain == domain_id && use.pool == llama_resource_pool_kind::output_full
            ? finalize_output_host_view(true, use.slot, use.use_gen)
            : (use.domain == domain_id && use.pool == llama_resource_pool_kind::output_compact
                    ? finalize_output_host_view(false, use.slot, use.use_gen)
                    : false);
}

std::optional<llama_cpu_output_lease> llama_lease_book::acquire_output_read_lease(llama_resource_use use) noexcept {
    if (use.domain != domain_id) {
        return std::nullopt;
    }
    if (use.pool == llama_resource_pool_kind::output_full) {
        return acquire_output_read_lease(true, use.slot, use.use_gen);
    }
    if (use.pool == llama_resource_pool_kind::output_compact) {
        return acquire_output_read_lease(false, use.slot, use.use_gen);
    }
    return std::nullopt;
}

bool llama_lease_book::drop_output_delivery_claim(llama_resource_use use) noexcept {
    if (use.domain != domain_id) {
        return false;
    }
    if (use.pool == llama_resource_pool_kind::output_full) {
        return drop_output_delivery_claim(true, use.slot, use.use_gen);
    }
    if (use.pool == llama_resource_pool_kind::output_compact) {
        return drop_output_delivery_claim(false, use.slot, use.use_gen);
    }
    return false;
}

llama_output_slab_state llama_lease_book::output_state_for(llama_resource_use use) const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (use.domain != domain_id ||
        (use.pool != llama_resource_pool_kind::output_full && use.pool != llama_resource_pool_kind::output_compact)) {
        return llama_output_slab_state::free;
    }
    const auto & vec = use.pool == llama_resource_pool_kind::output_full ? full_outputs : compact_outputs;
    if (use.slot >= vec.size() || vec[use.slot].use_gen != use.use_gen) {
        return llama_output_slab_state::free;
    }
    return vec[use.slot].state;
}

bool llama_lease_book::add_device_bank_reader(llama_resource_use use) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (use.domain != domain_id || use.pool != llama_resource_pool_kind::device_bank ||
        use.slot >= device_banks.size() || device_banks[use.slot].use_gen != use.use_gen) {
        return false;
    }
    if (!device_banks[use.slot].add_downstream_reader()) {
        return false;
    }
    change_version += 1;
    return true;
}

void llama_lease_book::release_device_bank_reader(llama_resource_use use) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (use.domain != domain_id || use.pool != llama_resource_pool_kind::device_bank ||
        use.slot >= device_banks.size() || device_banks[use.slot].use_gen != use.use_gen) {
        return;
    }
    if (device_banks[use.slot].release_downstream_reader()) {
        change_version += 1;
    }
}

uint32_t llama_lease_book::device_bank_reader_count_for(llama_resource_use use) const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (use.domain != domain_id || use.pool != llama_resource_pool_kind::device_bank ||
        use.slot >= device_banks.size() || device_banks[use.slot].use_gen != use.use_gen) {
        return 0;
    }
    return device_banks[use.slot].downstream_readers;
}

void llama_lease_book::release_drained_step(const llama_submitted_step & bundle) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    for (uint32_t i = 0; i < bundle.upload_count; ++i) {
        const auto & u = bundle.upload_uses[i];
        if (u.slot < upload_slabs.size() && upload_slabs[u.slot].use_gen == u.use_gen &&
            upload_slabs[u.slot].state == llama_upload_slab_state::h2d_inflight) {
            upload_slabs[u.slot].observed_rank_mask = upload_slabs[u.slot].required_rank_mask;
            upload_slabs[u.slot].observe_h2d_done(upload_slabs[u.slot].required_rank_mask, u.use_gen);
        }
    }
    if (bundle.device_bank_use) {
        const auto & u = *bundle.device_bank_use;
        if (u.slot < device_banks.size() && device_banks[u.slot].use_gen == u.use_gen &&
            device_banks[u.slot].state == llama_device_bank_state::gpu_reading) {
            device_banks[u.slot].observe_compute_done(device_banks[u.slot].required_rank_mask, u.use_gen);
        }
    }
    const auto drain_output = [&](const std::optional<llama_resource_use> & use, std::vector<llama_output_slab_slot> & vec) {
        if (!use || use->slot >= vec.size() || vec[use->slot].use_gen != use->use_gen) {
            return;
        }
        auto & slab = vec[use->slot];
        if (slab.state == llama_output_slab_state::gpu_writing) {
            slab.reclaim_drained_write(use->use_gen);
        }
    };
    drain_output(bundle.compact_output_use, compact_outputs);
    drain_output(bundle.full_output_use, full_outputs);
    change_version += 1;
}

//
// Async KV snapshot helpers
//

llama_resource_fit llama_lease_book::query_snapshot_capacity(size_t bytes) const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (snapshot_sources.empty() || snap_max_inflight == 0 || snap_byte_budget == 0) {
        return llama_resource_fit::cold_growth_required;
    }
    const size_t charge = compute_snapshot_charge_locked(bytes);
    if (snap_active_count >= snap_max_inflight || charge > snap_byte_budget - snap_inflight_used) {
        return llama_resource_fit::must_wait;
    }
    for (const auto & s : snapshot_sources) {
        if (s.state == llama_snapshot_source_state::live_mutable) {
            return llama_resource_fit::fits_hot;
        }
    }
    return llama_resource_fit::must_wait;
}

std::optional<llama_snapshot_pin_lease> llama_lease_book::try_pin_snapshot(
        llama_seq_id seq_id,
        uint32_t     strm,
        uint32_t     cell_lo,
        uint32_t     cell_hi,
        size_t       total_bytes,
        uint64_t     op,
        uint64_t     rank_mask) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (snapshot_sources.empty() || snap_max_inflight == 0 || snap_byte_budget == 0) {
        return std::nullopt;
    }
    const size_t charge = compute_snapshot_charge_locked(total_bytes);
    if (snap_active_count >= snap_max_inflight || charge > snap_byte_budget - snap_inflight_used) {
        return std::nullopt;
    }
    int32_t free_idx = -1;
    for (size_t i = 0; i < snapshot_sources.size(); ++i) {
        if (snapshot_sources[i].state == llama_snapshot_source_state::live_mutable) {
            free_idx = static_cast<int32_t>(i);
            break;
        }
    }
    if (free_idx < 0) {
        return std::nullopt;
    }
    auto & s = snapshot_sources[free_idx];
    if (!s.pin(seq_id, strm, cell_lo, cell_hi, charge, op, rank_mask)) {
        return std::nullopt;
    }
    snap_inflight_used += charge;
    snap_active_count  += 1;
    if (pin_table != nullptr && cell_lo < cell_hi) {
        s.pin_table_id = pin_table->pin_range(seq_id, strm, cell_lo, cell_hi, charge);
    }
    change_version += 1;
    llama_resource_use u{ domain_id, llama_resource_pool_kind::snapshot_source, static_cast<uint32_t>(free_idx), s.use_gen, op };
    return llama_snapshot_pin_lease(*this, u, charge);
}

bool llama_lease_book::begin_snapshot_d2h(const llama_snapshot_pin_lease & lease) noexcept {
    if (!lease.active() || lease.owner != this) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex);
    const auto & u = lease.use;
    if (u.slot >= snapshot_sources.size()) {
        return false;
    }
    auto & s = snapshot_sources[u.slot];
    if (!s.begin_d2h(u.use_gen)) {
        return false;
    }
    if (pin_table != nullptr && s.pin_table_id != 0) {
        pin_table->mark_d2h_inflight(s.pin_table_id);
    }
    change_version += 1;
    return true;
}

void llama_lease_book::release_snapshot_lease(llama_resource_use use) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (use.slot >= snapshot_sources.size()) {
        return;
    }
    auto & s = snapshot_sources[use.slot];
    if (s.use_gen != use.use_gen) {
        return;
    }
    // Pre-issue cancel releases pin immediately; in-flight D2H can only finish via SnapshotCopyDone receipt.
    if (s.state == llama_snapshot_source_state::snapshot_pinned) {
        const size_t charge = s.charged_bytes;
        const uint64_t tid  = s.pin_table_id;
        if (s.cancel_pin(use.use_gen)) {
            snap_inflight_used = snap_inflight_used >= charge ? snap_inflight_used - charge : 0;
            if (snap_active_count > 0) {
                snap_active_count -= 1;
            }
            if (pin_table != nullptr && tid != 0) {
                pin_table->cancel_pin(tid);
            }
            change_version += 1;
        }
    }
}

size_t llama_lease_book::snapshot_inflight_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    return snap_inflight_used;
}

size_t llama_lease_book::snapshot_byte_budget() const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    return snap_byte_budget;
}

uint32_t llama_lease_book::snapshot_active_saves() const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    return snap_active_count;
}

llama_snapshot_source_state llama_lease_book::snapshot_state(uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    return slot < snapshot_sources.size() ? snapshot_sources[slot].state : llama_snapshot_source_state::live_mutable;
}

//
// CUDA graph executable pool maintenance
//

std::optional<llama_resource_use> llama_lease_book::begin_graph_capture(
        uint32_t slot,
        uint64_t key,
        uint64_t epoch,
        size_t   n_nodes,
        uint64_t cluster_hash,
        uint64_t device_mask) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (slot >= graph_execs.size()) {
        return std::nullopt;
    }
    auto & g = graph_execs[slot];
    if (!g.begin_capture(key, epoch, n_nodes, cluster_hash, device_mask)) {
        return std::nullopt;
    }
    change_version += 1;
    return llama_resource_use{ domain_id, llama_resource_pool_kind::graph_exec, slot, g.use_gen, 0 };
}

bool llama_lease_book::finish_graph_capture(uint32_t slot, uint64_t expected_gen) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (slot >= graph_execs.size() || graph_execs[slot].use_gen != expected_gen) {
        return false;
    }
    if (!graph_execs[slot].finish_capture_ready()) {
        return false;
    }
    change_version += 1;
    return true;
}

bool llama_lease_book::fail_graph_capture(uint32_t slot, uint64_t expected_gen) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (slot >= graph_execs.size() || graph_execs[slot].use_gen != expected_gen) {
        return false;
    }
    if (!graph_execs[slot].fail_capture_retire()) {
        return false;
    }
    change_version += 1;
    return true;
}

bool llama_lease_book::begin_graph_donor_update(
        uint32_t slot,
        uint64_t expected_epoch,
        size_t   expected_nodes,
        uint64_t expected_cluster_hash) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (slot >= graph_execs.size()) {
        return false;
    }
    if (!graph_execs[slot].begin_donor_update(expected_epoch, expected_nodes, expected_cluster_hash)) {
        return false;
    }
    change_version += 1;
    return true;
}

bool llama_lease_book::finish_graph_donor_update(uint32_t slot, uint64_t new_key, uint64_t new_epoch) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (slot >= graph_execs.size()) {
        return false;
    }
    if (!graph_execs[slot].finish_donor_update(new_key, new_epoch)) {
        return false;
    }
    change_version += 1;
    return true;
}

bool llama_lease_book::fail_graph_donor_update(uint32_t slot, bool old_still_valid) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (slot >= graph_execs.size()) {
        return false;
    }
    if (!graph_execs[slot].fail_donor_update(old_still_valid)) {
        return false;
    }
    change_version += 1;
    return true;
}

bool llama_lease_book::request_graph_retire(uint32_t slot) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (slot >= graph_execs.size()) {
        return false;
    }
    if (!graph_execs[slot].request_retire()) {
        return false;
    }
    change_version += 1;
    return true;
}

uint32_t llama_lease_book::reap_destroyed_graphs() noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    uint32_t reaped = 0;
    for (auto & g : graph_execs) {
        if (g.can_destroy() && g.mark_destroyed()) {
            reaped += 1;
        }
    }
    if (reaped > 0) {
        change_version += 1;
    }
    return reaped;
}

bool llama_lease_book::reclaim_destroyed_graph_slot(uint32_t slot) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    if (slot >= graph_execs.size()) {
        return false;
    }
    if (!graph_execs[slot].reclaim_destroyed_slot()) {
        return false;
    }
    change_version += 1;
    return true;
}

llama_graph_exec_state llama_lease_book::graph_state(uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    return slot < graph_execs.size() ? graph_execs[slot].state : llama_graph_exec_state::empty;
}

uint64_t llama_lease_book::change_seq() const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    return change_version;
}

llama_pinned_budget llama_lease_book::pinned_budget() const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    return budget;
}

llama_upload_slab_state llama_lease_book::upload_state(uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    return slot < upload_slabs.size() ? upload_slabs[slot].state : llama_upload_slab_state::free;
}

llama_device_bank_state llama_lease_book::device_bank_state(uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    return slot < device_banks.size() ? device_banks[slot].state : llama_device_bank_state::free;
}

uint64_t llama_lease_book::device_bank_address_epoch(uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    return slot < device_banks.size() ? device_banks[slot].address_epoch : 0;
}

void llama_lease_book::attach_pin_table(llama_snapshot_pin_table * table) noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    pin_table = table;
}
