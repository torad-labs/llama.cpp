#pragma once

#include "llama.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <variant>
#include <vector>

// Five hardware resource lifetime FSMs and atomic capacity/lease admission.
// Pure C++17: no CUDA or backend driver headers above this boundary.

enum class llama_resource_fit : uint8_t {
    fits_hot             = 0,
    must_wait            = 1,
    cold_growth_required = 2,
};

// 1. Host upload staging slab: Free -> CpuWriting -> H2DInFlight -> Free
enum class llama_upload_slab_state : uint8_t {
    free         = 0,
    cpu_writing  = 1,
    h2d_inflight = 2,
};

// 2. Device input / scratch bank: Free -> BoundToStep -> GpuReading -> Free
enum class llama_device_bank_state : uint8_t {
    free          = 0,
    bound_to_step = 1,
    gpu_reading   = 2,
};

// 3. Output readback storage: Free -> GpuWriting -> AwaitingCpuRead -> CpuReading -> Free
enum class llama_output_slab_state : uint8_t {
    free              = 0,
    gpu_writing       = 1,
    awaiting_cpu_read = 2,
    cpu_reading       = 3,
};

// 4. Async KV snapshot source: LiveMutable -> SnapshotPinned -> D2HCopyInFlight -> LiveMutable
enum class llama_snapshot_source_state : uint8_t {
    live_mutable      = 0,
    snapshot_pinned   = 1,
    d2h_copy_inflight = 2,
};

// 5. CUDA graph executable pool: Empty -> Capturing -> Ready -> Executing -> DonorUpdating -> Retiring -> Destroyed
enum class llama_graph_exec_state : uint8_t {
    empty          = 0,
    capturing      = 1,
    ready          = 2,
    executing      = 3,
    donor_updating = 4,
    retiring       = 5,
    destroyed      = 6,
};

enum class llama_resource_pool_kind : uint8_t {
    upload_slab     = 0,
    device_bank     = 1,
    output_compact  = 2,
    output_full     = 3,
    snapshot_source = 4,
    snapshot_budget = 5,
    graph_exec      = 6,
};

enum class llama_backend_fact : uint8_t {
    h2d_done           = 0,
    compute_done       = 1,
    readback_done      = 2,
    stage_copy_done    = 3,
    snapshot_copy_done = 4,
    graph_done         = 5,
};

// Fixed power-of-two host upload slab size classes (256 KiB .. 32 MiB).
static constexpr size_t   LLAMA_UPLOAD_SLAB_MIN_BYTES        = 256u * 1024u;
static constexpr size_t   LLAMA_UPLOAD_SLAB_MAX_BYTES        = 32u * 1024u * 1024u;
static constexpr size_t   LLAMA_UPLOAD_SLAB_NUM_CLASSES      = 8u;
static constexpr uint32_t LLAMA_MAX_UPLOADS_PER_STEP         = 4u;
static constexpr uint32_t LLAMA_MAX_WAIT_BLOCKERS            = 8u;

// Bounded background KV snapshot defaults to protect foreground Q8 allreduce PCIe headroom.
static constexpr size_t   LLAMA_SNAPSHOT_DEFAULT_BYTE_BUDGET = 64u * 1024u * 1024u;
static constexpr size_t   LLAMA_SNAPSHOT_MAX_CHUNK_BYTES     = 4u * 1024u * 1024u;
static constexpr uint32_t LLAMA_SNAPSHOT_MAX_INFLIGHT_SAVES  = 2u;

// Default total pinned host memory ceiling; overridable at cold init.
static constexpr size_t   LLAMA_PINNED_DEFAULT_LIMIT_BYTES   = 512u * 1024u * 1024u;

constexpr size_t llama_upload_slab_class_bytes(size_t need_bytes) noexcept {
    if (need_bytes == 0) {
        return LLAMA_UPLOAD_SLAB_MIN_BYTES;
    }
    if (need_bytes > LLAMA_UPLOAD_SLAB_MAX_BYTES) {
        return 0;
    }
    size_t cls = LLAMA_UPLOAD_SLAB_MIN_BYTES;
    while (cls < need_bytes && cls < LLAMA_UPLOAD_SLAB_MAX_BYTES) {
        cls <<= 1;
    }
    return cls;
}

constexpr int llama_upload_slab_class_index(size_t need_bytes) noexcept {
    const size_t cls = llama_upload_slab_class_bytes(need_bytes);
    if (cls == 0) {
        return -1;
    }
    int idx = 0;
    size_t cur = LLAMA_UPLOAD_SLAB_MIN_BYTES;
    while (cur < cls) {
        cur <<= 1;
        ++idx;
    }
    return idx;
}

constexpr bool llama_upload_slab_can_transition(
        llama_upload_slab_state from,
        llama_upload_slab_state to) noexcept {
    switch (from) {
        case llama_upload_slab_state::free:
            return to == llama_upload_slab_state::cpu_writing;
        case llama_upload_slab_state::cpu_writing:
            return to == llama_upload_slab_state::h2d_inflight ||
                   to == llama_upload_slab_state::free;
        case llama_upload_slab_state::h2d_inflight:
            return to == llama_upload_slab_state::free;
    }
    return false;
}

constexpr bool llama_device_bank_can_transition(
        llama_device_bank_state from,
        llama_device_bank_state to) noexcept {
    switch (from) {
        case llama_device_bank_state::free:
            return to == llama_device_bank_state::bound_to_step;
        case llama_device_bank_state::bound_to_step:
            return to == llama_device_bank_state::gpu_reading ||
                   to == llama_device_bank_state::free;
        case llama_device_bank_state::gpu_reading:
            return to == llama_device_bank_state::free;
    }
    return false;
}

constexpr bool llama_output_slab_can_transition(
        llama_output_slab_state from,
        llama_output_slab_state to) noexcept {
    switch (from) {
        case llama_output_slab_state::free:
            return to == llama_output_slab_state::gpu_writing;
        case llama_output_slab_state::gpu_writing:
            return to == llama_output_slab_state::awaiting_cpu_read ||
                   to == llama_output_slab_state::free;
        case llama_output_slab_state::awaiting_cpu_read:
            return to == llama_output_slab_state::cpu_reading ||
                   to == llama_output_slab_state::free;
        case llama_output_slab_state::cpu_reading:
            return to == llama_output_slab_state::cpu_reading ||
                   to == llama_output_slab_state::awaiting_cpu_read ||
                   to == llama_output_slab_state::free;
    }
    return false;
}

constexpr bool llama_snapshot_source_can_transition(
        llama_snapshot_source_state from,
        llama_snapshot_source_state to) noexcept {
    switch (from) {
        case llama_snapshot_source_state::live_mutable:
            return to == llama_snapshot_source_state::snapshot_pinned;
        case llama_snapshot_source_state::snapshot_pinned:
            return to == llama_snapshot_source_state::d2h_copy_inflight ||
                   to == llama_snapshot_source_state::live_mutable;
        case llama_snapshot_source_state::d2h_copy_inflight:
            return to == llama_snapshot_source_state::live_mutable;
    }
    return false;
}

constexpr bool llama_graph_exec_can_transition(
        llama_graph_exec_state from,
        llama_graph_exec_state to) noexcept {
    switch (from) {
        case llama_graph_exec_state::empty:
            return to == llama_graph_exec_state::capturing ||
                   to == llama_graph_exec_state::destroyed;
        case llama_graph_exec_state::capturing:
            return to == llama_graph_exec_state::ready ||
                   to == llama_graph_exec_state::retiring;
        case llama_graph_exec_state::ready:
            return to == llama_graph_exec_state::executing ||
                   to == llama_graph_exec_state::donor_updating ||
                   to == llama_graph_exec_state::retiring;
        case llama_graph_exec_state::executing:
            return to == llama_graph_exec_state::ready ||
                   to == llama_graph_exec_state::retiring;
        case llama_graph_exec_state::donor_updating:
            return to == llama_graph_exec_state::ready ||
                   to == llama_graph_exec_state::retiring;
        case llama_graph_exec_state::retiring:
            return to == llama_graph_exec_state::destroyed;
        case llama_graph_exec_state::destroyed:
            return false;
    }
    return false;
}

constexpr bool llama_output_publishable(bool compute_done, bool readback_done, bool finalized) noexcept {
    return compute_done && readback_done && finalized;
}

constexpr bool llama_output_reclaimable(bool writer_finished, uint32_t delivery_claims, uint32_t active_readers) noexcept {
    return writer_finished && delivery_claims == 0 && active_readers == 0;
}

const char * llama_resource_fit_name(llama_resource_fit fit) noexcept;
const char * llama_upload_slab_state_name(llama_upload_slab_state state) noexcept;
const char * llama_device_bank_state_name(llama_device_bank_state state) noexcept;
const char * llama_output_slab_state_name(llama_output_slab_state state) noexcept;
const char * llama_snapshot_source_state_name(llama_snapshot_source_state state) noexcept;
const char * llama_graph_exec_state_name(llama_graph_exec_state state) noexcept;

struct llama_resource_use {
    uint32_t                 domain    = 0;
    llama_resource_pool_kind pool      = llama_resource_pool_kind::upload_slab;
    uint32_t                 slot      = 0;
    uint64_t                 use_gen   = 0;
    uint64_t                 operation = 0;
};

class llama_lease_book;
class llama_backend_publisher;

// Backend-minted completion evidence; callers above this layer cannot forge receipts.
class llama_backend_receipt {
    friend class llama_backend_publisher;
    friend class llama_lease_book;

    llama_backend_receipt(llama_resource_use u, llama_backend_fact f, uint64_t mask) noexcept
        : use(u), fact(f), rank_mask(mask) {}

    llama_resource_use use;
    llama_backend_fact fact;
    uint64_t           rank_mask;

public:
    llama_resource_use target() const noexcept { return use; }
    llama_backend_fact kind() const noexcept { return fact; }
    uint64_t           ranks() const noexcept { return rank_mask; }
};

class llama_backend_publisher {
public:
    static llama_backend_receipt make(
            llama_resource_use use,
            llama_backend_fact fact,
            uint64_t           rank_mask = 1u) noexcept {
        return llama_backend_receipt(use, fact, rank_mask);
    }
};

// Physical pinned host memory invariant:
// P_AR + P_mapped_other + P_upload + P_compact + P_full + P_save + P_aux <= P_pin_limit
struct llama_pinned_budget {
    size_t ar_reserved_bytes    = 0;
    size_t mapped_other_bytes   = 0;
    size_t upload_bytes         = 0;
    size_t compact_output_bytes = 0;
    size_t full_output_bytes    = 0;
    size_t save_bytes           = 0;
    size_t aux_bytes            = 0;
    size_t pin_limit_bytes      = LLAMA_PINNED_DEFAULT_LIMIT_BYTES;

    size_t total_pinned_bytes() const noexcept {
        return ar_reserved_bytes + mapped_other_bytes + upload_bytes +
               compact_output_bytes + full_output_bytes + save_bytes + aux_bytes;
    }

    size_t remaining_pinned_bytes() const noexcept {
        const size_t total = total_pinned_bytes();
        return total < pin_limit_bytes ? pin_limit_bytes - total : 0;
    }

    bool can_commit(size_t add_bytes) const noexcept {
        const size_t total = total_pinned_bytes();
        return add_bytes <= pin_limit_bytes && total <= pin_limit_bytes - add_bytes;
    }
};

// Pool groups a cold growth token covers. A pool group blocks growth only while it is itself busy:
// a held host result never stops a graph buffer rebind, and a snapshot never stops an output resize.
enum : uint32_t {
    LLAMA_POOL_UPLOAD      = 1u << 0,
    LLAMA_POOL_DEVICE_BANK = 1u << 1,
    LLAMA_POOL_OUTPUT      = 1u << 2,
    LLAMA_POOL_SNAPSHOT    = 1u << 3,
    LLAMA_POOL_GRAPH       = 1u << 4,
    LLAMA_POOL_ALL         = (1u << 5) - 1u,
};

// Capability token proving the pool groups it covers are quiescent at a cold growth boundary.
class llama_cold_growth_token {
    friend class llama_lease_book;

    uint32_t domain = 0;
    uint64_t epoch  = 0;
    uint32_t pools  = 0;
    bool     valid  = false;

    llama_cold_growth_token(uint32_t d, uint64_t e, uint32_t p) noexcept : domain(d), epoch(e), pools(p), valid(true) {}

public:
    llama_cold_growth_token() = default;
    bool     is_valid() const noexcept { return valid; }
    uint32_t domain_id() const noexcept { return domain; }
    uint64_t growth_epoch() const noexcept { return epoch; }
    uint32_t pool_mask() const noexcept { return pools; }
};

// Thread-safe physical KV cell span pin table for snapshot source protection.
class llama_snapshot_pin_table {
public:
    struct span_entry {
        uint64_t                    pin_id        = 0;
        llama_seq_id                seq_id        = -1;
        uint32_t                    strm          = 0;
        uint32_t                    cell_lo       = 0;
        uint32_t                    cell_hi       = 0; // exclusive
        llama_snapshot_source_state state         = llama_snapshot_source_state::live_mutable;
        size_t                      charged_bytes = 0;
    };

    uint64_t pin_range(llama_seq_id seq_id, uint32_t strm, uint32_t cell_lo, uint32_t cell_hi, size_t charged_bytes);
    bool     mark_d2h_inflight(uint64_t pin_id);
    bool     complete_d2h(uint64_t pin_id);
    bool     cancel_pin(uint64_t pin_id);

    // Lock-free fast path when no snapshot pin is active.
    bool is_cell_pinned(uint32_t strm, uint32_t cell) const noexcept {
        if (active_pins.load(std::memory_order_acquire) == 0) {
            return false;
        }
        return is_cell_pinned_slow(strm, cell);
    }

    bool is_range_pinned(uint32_t strm, uint32_t cell_lo, uint32_t cell_hi) const noexcept {
        if (active_pins.load(std::memory_order_acquire) == 0) {
            return false;
        }
        return is_range_pinned_slow(strm, cell_lo, cell_hi);
    }

    bool is_seq_pinned(llama_seq_id seq_id) const noexcept;
    bool has_active_pins() const noexcept { return active_pins.load(std::memory_order_acquire) != 0; }
    uint32_t active_pin_count() const noexcept { return active_pins.load(std::memory_order_acquire); }

private:
    bool is_cell_pinned_slow(uint32_t strm, uint32_t cell) const noexcept;
    bool is_range_pinned_slow(uint32_t strm, uint32_t cell_lo, uint32_t cell_hi) const noexcept;

    mutable std::mutex      mutex;
    std::atomic<uint32_t>   active_pins{0};
    uint64_t                next_pin_id = 1;
    std::vector<span_entry> entries;
};

//
// Standalone per-slot FSMs (used both inside llama_lease_book and directly by subsystem pools)
//

struct llama_upload_slab_slot {
    llama_upload_slab_state state              = llama_upload_slab_state::free;
    size_t                  class_bytes        = 0;
    size_t                  used_bytes         = 0;
    uint64_t                use_gen            = 0;
    uint64_t                operation          = 0;
    uint64_t                required_rank_mask = 1u;
    uint64_t                observed_rank_mask = 0u;
    bool                    is_pinned          = false;

    bool begin_cpu_write(size_t bytes, uint64_t op, uint64_t rank_mask = 1u) noexcept;
    bool seal_h2d() noexcept;
    bool abort_cpu_write() noexcept;
    bool observe_h2d_done(uint64_t rank_mask, uint64_t expected_gen) noexcept;
};

struct llama_device_bank_slot {
    llama_device_bank_state state              = llama_device_bank_state::free;
    size_t                  capacity_bytes     = 0;
    uint64_t                address_epoch      = 1;
    uint64_t                layout_epoch       = 1;
    uint64_t                use_gen            = 0;
    uint64_t                operation          = 0;
    uint64_t                required_rank_mask = 1u;
    uint64_t                observed_rank_mask = 0u;
    uint32_t                downstream_readers = 0;

    bool bind_to_step(uint64_t op, uint64_t rank_mask = 1u) noexcept;
    bool begin_gpu_read() noexcept;
    bool abort_bind() noexcept;
    bool observe_compute_done(uint64_t rank_mask, uint64_t expected_gen) noexcept;
    bool add_downstream_reader() noexcept;
    bool release_downstream_reader() noexcept;
    bool bump_address_epoch() noexcept;
};

struct llama_output_slab_slot {
    llama_output_slab_state state              = llama_output_slab_state::free;
    bool                    is_full_vocab      = false;
    bool                    issued             = false;
    bool                    finalized          = false;
    size_t                  capacity_bytes     = 0;
    uint32_t                max_rows           = 0;
    uint64_t                use_gen            = 0;
    uint64_t                operation          = 0;
    uint64_t                required_rank_mask     = 1u;
    uint64_t                required_readback_mask = 0u;
    uint64_t                compute_done_mask      = 0u;
    uint64_t                readback_done_mask     = 0u;
    uint32_t                delivery_claims        = 0;
    uint32_t                active_readers         = 0;

    bool begin_gpu_write(
            uint64_t op,
            uint64_t rank_mask          = 1u,
            bool     mark_issued        = true,
            uint64_t readback_rank_mask = 0u) noexcept;
    bool mark_write_issued() noexcept;
    bool abort_gpu_write() noexcept;
    bool reclaim_drained_write(uint64_t expected_gen) noexcept;
    bool observe_compute_done(uint64_t rank_mask, uint64_t expected_gen) noexcept;
    bool observe_readback_done(uint64_t rank_mask, uint64_t expected_gen) noexcept;
    bool finalize_host_view(uint64_t expected_gen) noexcept;
    bool acquire_reader(uint64_t expected_gen) noexcept;
    bool release_reader(uint64_t expected_gen) noexcept;
    bool drop_delivery_claim(uint64_t expected_gen) noexcept;

    uint64_t effective_readback_mask() const noexcept {
        return required_readback_mask != 0 ? required_readback_mask : required_rank_mask;
    }

    bool hardware_done() const noexcept {
        const uint64_t rb_mask = effective_readback_mask();
        return (compute_done_mask & required_rank_mask) == required_rank_mask &&
               (readback_done_mask & rb_mask) == rb_mask;
    }

    bool can_reuse_for_write() const noexcept {
        return state == llama_output_slab_state::free && active_readers == 0 && delivery_claims == 0;
    }

private:
    void try_publish() noexcept;
    void try_reclaim() noexcept;
};

struct llama_snapshot_source_slot {
    llama_snapshot_source_state state              = llama_snapshot_source_state::live_mutable;
    llama_seq_id                seq_id             = -1;
    uint32_t                    strm               = 0;
    uint32_t                    cell_lo            = 0;
    uint32_t                    cell_hi            = 0; // exclusive
    size_t                      charged_bytes      = 0;
    uint64_t                    pin_table_id       = 0;
    uint64_t                    use_gen            = 0;
    uint64_t                    operation          = 0;
    uint64_t                    required_rank_mask = 1u;
    uint64_t                    observed_rank_mask = 0u;
    uint32_t                    pin_count          = 0;
    bool                        staged_handoff     = false;

    bool pin(llama_seq_id seq, uint32_t stream, uint32_t lo, uint32_t hi, size_t bytes, uint64_t op, uint64_t rank_mask = 1u) noexcept;
    bool begin_d2h(uint64_t expected_gen) noexcept;
    bool cancel_pin(uint64_t expected_gen) noexcept;
    bool observe_stage_copy_done(uint64_t rank_mask, uint64_t expected_gen) noexcept;
    bool observe_snapshot_copy_done(uint64_t rank_mask, uint64_t expected_gen) noexcept;
};

struct llama_graph_exec_slot {
    llama_graph_exec_state state              = llama_graph_exec_state::empty;
    uint64_t               graph_key          = 0;
    uint64_t               address_epoch      = 0;
    size_t                 n_nodes            = 0;
    uint64_t               cluster_hash       = 0;
    uint64_t               device_mask        = 1u;
    uint64_t               use_gen            = 0;
    uint64_t               operation          = 0;
    uint64_t               required_rank_mask = 1u;
    uint64_t               observed_rank_mask = 0u;
    uint32_t               in_flight_launches = 0;
    bool                   launch_claimed     = false;
    bool                   retire_requested   = false;

    bool begin_capture(uint64_t key, uint64_t epoch, size_t nodes, uint64_t c_hash, uint64_t dev_mask) noexcept;
    bool finish_capture_ready() noexcept;
    bool fail_capture_retire() noexcept;
    bool claim_launch(uint64_t expected_epoch) noexcept;
    bool release_launch_claim() noexcept;
    bool begin_execute(uint64_t op, uint64_t rank_mask) noexcept;
    bool observe_graph_done(uint64_t rank_mask, uint64_t expected_gen) noexcept;
    bool begin_donor_update(uint64_t expected_epoch, size_t expected_nodes, uint64_t expected_cluster_hash) noexcept;
    bool finish_donor_update(uint64_t new_key, uint64_t new_epoch) noexcept;
    bool fail_donor_update(bool old_still_valid) noexcept;
    bool request_retire() noexcept;
    bool can_destroy() const noexcept;
    bool mark_destroyed() noexcept;
    bool reclaim_destroyed_slot() noexcept;
};

//
// Atomic capacity query & non-deadlocking step lease bundle
//

struct llama_step_demand {
    uint64_t operation          = 0;
    uint64_t required_rank_mask = 1u;
    uint64_t readback_rank_mask = 0u; // 0 = every compute rank reads back (mirrored D2H sets a subset)

    uint32_t                                        upload_count = 0;
    std::array<size_t, LLAMA_MAX_UPLOADS_PER_STEP>  upload_bytes = {};

    bool     need_device_bank       = false;
    size_t   device_bank_bytes      = 0;
    uint64_t expected_address_epoch = 0; // 0 = any epoch
    uint64_t expected_layout_epoch  = 0; // 0 = any epoch

    bool     need_compact_output  = false;
    size_t   compact_output_bytes = 0;
    uint32_t compact_output_rows  = 0;

    bool     need_full_output  = false;
    size_t   full_output_bytes = 0;
    uint32_t full_output_rows  = 0;

    bool     need_graph_exec    = false;
    uint64_t graph_key          = 0;
    size_t   graph_n_nodes      = 0;
    uint64_t graph_cluster_hash = 0;

    bool         need_snapshot_pin = false;
    llama_seq_id snapshot_seq_id   = -1;
    uint32_t     snapshot_strm     = 0;
    uint32_t     snapshot_cell_lo  = 0;
    uint32_t     snapshot_cell_hi  = 0;
    size_t       snapshot_bytes    = 0;

    bool     check_kv_write_conflict = false;
    uint32_t kv_write_strm           = 0;
    uint32_t kv_write_cell_lo        = 0;
    uint32_t kv_write_cell_hi        = 0;
};

struct llama_binding_witness {
    uint64_t                                         observed_change_seq = 0;
    uint32_t                                         upload_count        = 0;
    std::array<uint32_t, LLAMA_MAX_UPLOADS_PER_STEP> upload_slots        = {};
    int32_t                                          device_bank_slot    = -1;
    int32_t                                          compact_output_slot = -1;
    int32_t                                          full_output_slot    = -1;
    int32_t                                          graph_exec_slot     = -1;
    int32_t                                          snapshot_slot       = -1;
};

struct llama_wait_blocker {
    llama_resource_pool_kind pool                = llama_resource_pool_kind::upload_slab;
    uint32_t                 slot                = 0;
    uint64_t                 observed_change_seq = 0;
};

struct llama_wait_set {
    std::array<llama_wait_blocker, LLAMA_MAX_WAIT_BLOCKERS> blockers = {};
    uint32_t count               = 0;
    uint64_t observed_change_seq = 0;

    bool empty() const noexcept { return count == 0; }
    void push(llama_resource_pool_kind pool, uint32_t slot, uint64_t seq) noexcept {
        if (count < LLAMA_MAX_WAIT_BLOCKERS) {
            blockers[count++] = { pool, slot, seq };
        }
    }
};

struct llama_cold_requirement {
    llama_resource_pool_kind pool                = llama_resource_pool_kind::upload_slab;
    size_t                   needed_bytes        = 0;
    uint32_t                 needed_count        = 0;
    uint64_t                 missing_key         = 0;
    bool                     exceeds_hard_budget = false;
};

struct llama_stale_descriptor {
    uint64_t expected_epoch = 0;
    uint64_t actual_epoch   = 0;
};

struct llama_capacity_decision {
    llama_resource_fit     fit     = llama_resource_fit::fits_hot;
    llama_binding_witness  witness = {};
    llama_wait_set         waits   = {};
    llama_cold_requirement cold    = {};
};

struct llama_submitted_step {
    uint64_t                                                   operation        = 0;
    uint32_t                                                   upload_count     = 0;
    std::array<llama_resource_use, LLAMA_MAX_UPLOADS_PER_STEP> upload_uses      = {};
    std::optional<llama_resource_use>                          device_bank_use;
    std::optional<llama_resource_use>                          compact_output_use;
    std::optional<llama_resource_use>                          full_output_use;
    std::optional<llama_resource_use>                          graph_exec_use;
    std::optional<llama_resource_use>                          snapshot_use;
};

// Move-only RAII grant for an unsubmitted step bundle; destructor abandons without blocking or freeing CUDA memory.
class llama_step_grant {
    friend class llama_lease_book;

    llama_lease_book *   owner = nullptr;
    llama_submitted_step bundle;

    llama_step_grant(llama_lease_book & book, const llama_submitted_step & b) noexcept
        : owner(&book), bundle(b) {}

public:
    llama_step_grant() = default;
    llama_step_grant(const llama_step_grant &) = delete;
    llama_step_grant & operator=(const llama_step_grant &) = delete;

    llama_step_grant(llama_step_grant && other) noexcept
        : owner(other.owner), bundle(other.bundle) {
        other.owner = nullptr;
    }

    llama_step_grant & operator=(llama_step_grant && other) noexcept;
    ~llama_step_grant() noexcept;

    bool active() const noexcept { return owner != nullptr; }
    const llama_submitted_step & uses() const noexcept { return bundle; }
};

// Move-only counted CPU reader lease on an output slab; dropping decrements readers without blocking.
class llama_cpu_output_lease {
    friend class llama_lease_book;

    llama_lease_book * owner = nullptr;
    llama_resource_use use;

    llama_cpu_output_lease(llama_lease_book & book, llama_resource_use u) noexcept
        : owner(&book), use(u) {}

public:
    llama_cpu_output_lease() = default;
    llama_cpu_output_lease(const llama_cpu_output_lease &) = delete;
    llama_cpu_output_lease & operator=(const llama_cpu_output_lease &) = delete;

    llama_cpu_output_lease(llama_cpu_output_lease && other) noexcept
        : owner(other.owner), use(other.use) {
        other.owner = nullptr;
    }

    llama_cpu_output_lease & operator=(llama_cpu_output_lease && other) noexcept;
    ~llama_cpu_output_lease() noexcept;

    bool active() const noexcept { return owner != nullptr; }
    llama_resource_use target() const noexcept { return use; }
    void release() noexcept;
};

// Move-only KV snapshot source pin + byte budget lease.
class llama_snapshot_pin_lease {
    friend class llama_lease_book;

    llama_lease_book * owner = nullptr;
    llama_resource_use use;
    size_t             charged_bytes = 0;

    llama_snapshot_pin_lease(llama_lease_book & book, llama_resource_use u, size_t bytes) noexcept
        : owner(&book), use(u), charged_bytes(bytes) {}

public:
    llama_snapshot_pin_lease() = default;
    llama_snapshot_pin_lease(const llama_snapshot_pin_lease &) = delete;
    llama_snapshot_pin_lease & operator=(const llama_snapshot_pin_lease &) = delete;

    llama_snapshot_pin_lease(llama_snapshot_pin_lease && other) noexcept
        : owner(other.owner), use(other.use), charged_bytes(other.charged_bytes) {
        other.owner = nullptr;
        other.charged_bytes = 0;
    }

    llama_snapshot_pin_lease & operator=(llama_snapshot_pin_lease && other) noexcept;
    ~llama_snapshot_pin_lease() noexcept;

    bool active() const noexcept { return owner != nullptr; }
    llama_resource_use target() const noexcept { return use; }
    size_t bytes() const noexcept { return charged_bytes; }
    void release() noexcept;
};

using llama_bind_result = std::variant<
    llama_step_grant,
    llama_wait_set,
    llama_cold_requirement,
    llama_stale_descriptor>;

// Single admission owner for one execution domain's 5 hardware lifetime pools.
class llama_lease_book {
    friend class llama_step_grant;
    friend class llama_cpu_output_lease;
    friend class llama_snapshot_pin_lease;

public:
    explicit llama_lease_book(uint32_t domain_id = 0);

    // Non-mutating, non-blocking atomic capacity query across all 5 resource classes.
    llama_capacity_decision query_capacity(const llama_step_demand & demand) const noexcept;

    // Single-linearization-point all-or-nothing bind. Never holds partial leases on refusal.
    llama_bind_result try_bind(
            const llama_step_demand     & demand,
            const llama_binding_witness * hint = nullptr) noexcept;

    // Transfers ownership of a bound grant into submitted in-flight state.
    llama_submitted_step submit(llama_step_grant && grant) noexcept;

    // Applies backend-certified completion receipt. Rejects stale generations.
    bool observe(const llama_backend_receipt & receipt) noexcept;

    // Cold growth capability: issued only when the pool groups it covers are quiescent.
    std::optional<llama_cold_growth_token> acquire_cold_growth_token(uint32_t pool_mask = LLAMA_POOL_ALL) noexcept;

    // Cold configuration / growth methods (never callable on hot submit path).
    bool set_pinned_budget_cold(const llama_cold_growth_token & tok, const llama_pinned_budget & budget) noexcept;
    bool add_upload_slabs_cold(const llama_cold_growth_token & tok, uint32_t count, size_t class_bytes, bool pinned) noexcept;
    bool add_device_bank_cold(const llama_cold_growth_token & tok, size_t capacity_bytes, uint64_t address_epoch = 1, uint64_t layout_epoch = 1) noexcept;
    bool bump_device_bank_epoch_cold(const llama_cold_growth_token & tok, uint32_t slot) noexcept;
    bool add_output_slab_cold(const llama_cold_growth_token & tok, bool full_vocab, size_t capacity_bytes, uint32_t max_rows, bool pinned) noexcept;
    bool resize_output_slab_cold(const llama_cold_growth_token & tok, bool full_vocab, uint32_t slot, size_t new_bytes, uint32_t new_max_rows) noexcept;
    bool add_snapshot_slots_cold(const llama_cold_growth_token & tok, uint32_t count) noexcept;
    bool configure_snapshot_budget_cold(const llama_cold_growth_token & tok, size_t byte_budget, uint32_t max_inflight_saves) noexcept;
    bool add_graph_slots_cold(const llama_cold_growth_token & tok, uint32_t count) noexcept;

    // Output readback direct lifecycle helpers (used by llama_context and llama_step_executor).
    struct output_bind_result {
        std::optional<llama_resource_use> use;
        bool                              pool_exists = false;
    };

    output_bind_result                stage_output_write(
            bool     prefer_compact,
            uint64_t op,
            uint64_t compute_rank_mask  = 1u,
            uint64_t readback_rank_mask = 0u) noexcept;
    bool                              mark_output_write_issued(llama_resource_use use) noexcept;
    bool                              reclaim_drained_output_write(llama_resource_use use) noexcept;
    std::optional<llama_resource_use> begin_output_write(bool full_vocab, uint32_t slot, uint64_t op, uint64_t rank_mask = 1u) noexcept;
    bool                              abort_output_write(bool full_vocab, uint32_t slot, uint64_t expected_gen) noexcept;
    bool                              finalize_output_host_view(bool full_vocab, uint32_t slot, uint64_t expected_gen) noexcept;
    std::optional<llama_cpu_output_lease> acquire_output_read_lease(bool full_vocab, uint32_t slot, uint64_t expected_gen) noexcept;
    bool                              drop_output_delivery_claim(bool full_vocab, uint32_t slot, uint64_t expected_gen) noexcept;
    bool                              output_has_active_readers(bool full_vocab, uint32_t slot) const noexcept;
    uint32_t                          output_active_reader_count(bool full_vocab, uint32_t slot) const noexcept;
    uint32_t                          output_active_reader_count_for(llama_resource_use use) const noexcept;
    bool                              output_has_delivery_claim(bool full_vocab, uint32_t slot) const noexcept;
    uint32_t                          total_output_active_readers() const noexcept;
    bool                              any_output_has_active_readers() const noexcept;
    llama_output_slab_state           output_state(bool full_vocab, uint32_t slot) const noexcept;
    uint64_t                          output_generation(bool full_vocab, uint32_t slot) const noexcept;

    // The same lifecycle addressed by the resource use a step bound, so a result is never found by slot guess.
    bool                              has_output_pool(bool full_vocab) const noexcept;
    bool                              finalize_output_host_view(llama_resource_use use) noexcept;
    std::optional<llama_cpu_output_lease> acquire_output_read_lease(llama_resource_use use) noexcept;
    bool                              drop_output_delivery_claim(llama_resource_use use) noexcept;
    llama_output_slab_state           output_state_for(llama_resource_use use) const noexcept;

    // A device consumer of a step's producer rows (the DSpark feature ring) pins the bank until it releases.
    bool     add_device_bank_reader(llama_resource_use use) noexcept;
    void     release_device_bank_reader(llama_resource_use use) noexcept;
    uint32_t device_bank_reader_count_for(llama_resource_use use) const noexcept;

    // The device is drained of this step (failure, cancel or shutdown): its slots are free once no reader holds them.
    void release_drained_step(const llama_submitted_step & bundle) noexcept;

    // Async KV snapshot source pin + bounded byte budget helpers (used by llama_state_async).
    llama_resource_fit                      query_snapshot_capacity(size_t bytes) const noexcept;
    std::optional<llama_snapshot_pin_lease> try_pin_snapshot(
            llama_seq_id seq_id, uint32_t strm, uint32_t cell_lo, uint32_t cell_hi,
            size_t total_bytes, uint64_t op, uint64_t rank_mask = 1u) noexcept;
    bool   begin_snapshot_d2h(const llama_snapshot_pin_lease & lease) noexcept;
    size_t snapshot_inflight_bytes() const noexcept;
    size_t snapshot_byte_budget() const noexcept;
    uint32_t snapshot_active_saves() const noexcept;
    llama_snapshot_source_state snapshot_state(uint32_t slot) const noexcept;

    // CUDA graph executable pool maintenance helpers.
    std::optional<llama_resource_use> begin_graph_capture(
            uint32_t slot, uint64_t key, uint64_t epoch, size_t n_nodes, uint64_t cluster_hash, uint64_t device_mask = 1u) noexcept;
    bool finish_graph_capture(uint32_t slot, uint64_t expected_gen) noexcept;
    bool fail_graph_capture(uint32_t slot, uint64_t expected_gen) noexcept;
    bool begin_graph_donor_update(uint32_t slot, uint64_t expected_epoch, size_t expected_nodes, uint64_t expected_cluster_hash) noexcept;
    bool finish_graph_donor_update(uint32_t slot, uint64_t new_key, uint64_t new_epoch) noexcept;
    bool fail_graph_donor_update(uint32_t slot, bool old_still_valid) noexcept;
    bool request_graph_retire(uint32_t slot) noexcept;
    uint32_t reap_destroyed_graphs() noexcept;
    bool reclaim_destroyed_graph_slot(uint32_t slot) noexcept;
    llama_graph_exec_state graph_state(uint32_t slot) const noexcept;

    // Observability.
    uint64_t                 change_seq() const noexcept;
    llama_pinned_budget      pinned_budget() const noexcept;
    llama_upload_slab_state  upload_state(uint32_t slot) const noexcept;
    llama_device_bank_state  device_bank_state(uint32_t slot) const noexcept;
    uint64_t                 device_bank_address_epoch(uint32_t slot) const noexcept;
    void                     attach_pin_table(llama_snapshot_pin_table * table) noexcept;

private:
    void abandon_grant(const llama_submitted_step & bundle) noexcept;
    void release_output_reader(llama_resource_use use) noexcept;
    void release_snapshot_lease(llama_resource_use use) noexcept;

    bool validate_cold_token_locked(const llama_cold_growth_token & tok, uint32_t needed_pools) const noexcept;
    bool is_quiescent_locked(uint32_t pool_mask = LLAMA_POOL_ALL) const noexcept;
    size_t compute_snapshot_charge_locked(size_t total_bytes) const noexcept;

    llama_capacity_decision query_capacity_locked(const llama_step_demand & demand) const noexcept;

    const uint32_t domain_id = 0;

    mutable std::mutex mutex;
    uint64_t           change_version = 1;
    uint64_t           cold_epoch     = 1;

    llama_pinned_budget budget;

    std::vector<llama_upload_slab_slot>     upload_slabs;
    std::vector<llama_device_bank_slot>     device_banks;
    std::vector<llama_output_slab_slot>     compact_outputs;
    std::vector<llama_output_slab_slot>     full_outputs;
    std::vector<llama_snapshot_source_slot> snapshot_sources;
    std::vector<llama_graph_exec_slot>      graph_execs;

    size_t   snap_byte_budget   = LLAMA_SNAPSHOT_DEFAULT_BYTE_BUDGET;
    size_t   snap_inflight_used = 0;
    uint32_t snap_max_inflight  = LLAMA_SNAPSHOT_MAX_INFLIGHT_SAVES;
    uint32_t snap_active_count  = 0;

    llama_snapshot_pin_table * pin_table = nullptr;
};
