#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

// Pure-CPU wire contract shared across Areas 1-5.
// Must never include llama, ggml, common, or device headers.

namespace gpu_wire {

struct StepId {
    std::uint64_t context_epoch;
    std::uint64_t generation;
};

constexpr bool operator==(const StepId & a, const StepId & b) noexcept {
    return a.context_epoch == b.context_epoch && a.generation == b.generation;
}

constexpr bool operator!=(const StepId & a, const StepId & b) noexcept {
    return !(a == b);
}

static_assert(std::is_trivial_v<StepId> && std::is_standard_layout_v<StepId>, "StepId must be POD");

} // namespace gpu_wire

namespace orch {

using u64 = std::uint64_t;
using u32 = std::uint32_t;
using i32 = std::int32_t;

template <class T>
constexpr bool pod = std::is_trivial_v<T> && std::is_standard_layout_v<T>;

// Index range into an immutable CPU value block. Never a memory address.
struct slice {
    u64 block;
    u32 first;
    u32 count;
};

constexpr bool operator==(const slice & a, const slice & b) noexcept {
    return a.block == b.block && a.first == b.first && a.count == b.count;
}
constexpr bool operator!=(const slice & a, const slice & b) noexcept {
    return !(a == b);
}

struct lease {
    u64 epoch;
    i32 slot_id;
    u64 gen;
};

constexpr bool operator==(const lease & a, const lease & b) noexcept {
    return a.epoch == b.epoch && a.slot_id == b.slot_id && a.gen == b.gen;
}
constexpr bool operator!=(const lease & a, const lease & b) noexcept {
    return !(a == b);
}

struct op {
    lease dst;
    u64 serial;
};

constexpr bool operator==(const op & a, const op & b) noexcept {
    return a.dst == b.dst && a.serial == b.serial;
}
constexpr bool operator!=(const op & a, const op & b) noexcept {
    return !(a == b);
}

struct server_save_key {
    u64 context_epoch;
    i32 slot_id;
    u64 save_gen;
};

constexpr bool operator==(const server_save_key & a, const server_save_key & b) noexcept {
    return a.context_epoch == b.context_epoch && a.slot_id == b.slot_id && a.save_gen == b.save_gen;
}
constexpr bool operator!=(const server_save_key & a, const server_save_key & b) noexcept {
    return !(a == b);
}

struct entry_key {
    u64 id;
    u64 rev;
};

constexpr bool operator==(const entry_key & a, const entry_key & b) noexcept {
    return a.id == b.id && a.rev == b.rev;
}
constexpr bool operator!=(const entry_key & a, const entry_key & b) noexcept {
    return !(a == b);
}

struct live_prefix {
    lease donor;
    u64 rev;
    i32 cutoff;
};

constexpr bool operator==(const live_prefix & a, const live_prefix & b) noexcept {
    return a.donor == b.donor && a.rev == b.rev && a.cutoff == b.cutoff;
}
constexpr bool operator!=(const live_prefix & a, const live_prefix & b) noexcept {
    return !(a == b);
}

// Owned immutable fork image plus required prompt output for child slots.
struct parent_fork {
    u64 id;
};

constexpr bool operator==(const parent_fork & a, const parent_fork & b) noexcept {
    return a.id == b.id;
}
constexpr bool operator!=(const parent_fork & a, const parent_fork & b) noexcept {
    return !(a == b);
}

using source = std::variant<entry_key, live_prefix, parent_fork>;

enum class work : u32 {
    prefill = 0,
    generate,
};

enum class basis : u32 {
    resident = 0,
    cold,
};

enum class purpose : u32 {
    preserve = 0,
    offload,
};

enum class end : u32 {
    finished = 0,
    stopped,
    cancelled,
    error,
};

enum class close_cause : u32 {
    complete = 0,
    host_stop,
    cancel,
    error,
    evict,
    retry,
};

enum class keep : u32 {
    committed = 0,
    discard,
};

enum class refusal : u32 {
    busy = 0,
    stale,
    no_space,
    too_large,
    invalid,
    io_error,
};

enum class service : u32 {
    offline = 0,
    running,
    draining,
    closing,
};

enum class slot_state : u32 {
    idle = 0,
    pinning,
    saving,
    waiting_parent,
    restoring,
    ready,
    in_flight_step,
    retiring,
};

constexpr std::size_t k_slot_state_count = 8;

enum class request_state : u32 {
    queued = 0,
    bound,
    terminal,
};

constexpr std::size_t k_request_state_count = 3;

enum class event_kind : u32 {
    arrive = 0,
    cancel,
    stop,
    control,
    pump,
    shutdown,
    epoch_ready,
    epoch_lost,
    epoch_closed,
    credits,
    resident_lost,
    save_snapshot_pinned,
    pin_denied,
    save_complete,
    save_failed,
    restore_complete,
    restore_failed,
    step_accepted,
    step_failed,
    replay_required,
    slot_released,
    slot_cancelled,
};

constexpr std::size_t k_event_kind_count = 22;

// Certified committed view of a slot or published cache entry.
// Provisional draft tokens never appear in this struct.
struct view {
    u64 rev = 0;
    u64 compatibility = 0;
    u64 sampler_spec_rev = 0;
    slice history = { 0, 0, 0 };
    slice checkpoints = { 0, 0, 0 };
    i32 input_boundary = -1;
    i32 evaluated = 0;
    i32 next_pos = 0;
    i32 target_min = -1;
    i32 target_max = -1;
    i32 draft_min = -1;
    i32 draft_max = -1;
    std::optional<i32> next_sample = std::nullopt;
};

struct entry {
    entry_key key = { 0, 0 };
    view image = {};
    u64 bytes = 0;
};

// Outbound immutable commands emitted by the reducer.
struct PinSnapshot {
    op pin;
    u64 view_rev;
    purpose why;
    entry_key protect;
};

struct StartSave {
    server_save_key key;
};

template <class From>
struct StartRestore {
    op load;
    u64 dest_rev;
    From from;
    i32 cutoff;
};

struct member {
    lease slot;
    u64 request;
    u64 request_rev;
    u64 view_rev;
    u64 policy_id;
    i32 keep_rows;
    basis base;
    u32 provisional_tokens;
};

struct row {
    u32 member_index;
    i32 token;
    i32 pos[4];
    u32 output_flags;
};

struct StepIntent {
    u64 epoch;
    u64 step;
    u64 permit;
    slice members;
    slice rows;
};

struct SubmitStepIntent {
    StepIntent intent;
};

struct ReleaseSlot {
    op release;
    close_cause why;
    keep policy;
    u64 certified_rev;
};

struct ForgetEntry {
    entry_key entry;
};

struct CloseEpoch {
    u64 epoch;
};

using Command = std::variant<
    PinSnapshot,
    StartSave,
    StartRestore<entry_key>,
    StartRestore<live_prefix>,
    StartRestore<parent_fork>,
    SubmitStepIntent,
    ReleaseSlot,
    ForgetEntry,
    CloseEpoch>;

static_assert(pod<slice> && pod<lease> && pod<op> && pod<server_save_key>, "identity types must be POD");
static_assert(pod<entry_key> && pod<live_prefix> && pod<parent_fork>, "source types must be POD");
static_assert(pod<member> && pod<row> && pod<StepIntent> && pod<SubmitStepIntent>, "step commands must be POD");
static_assert(
    pod<PinSnapshot> &&
    pod<StartSave> &&
    pod<StartRestore<entry_key>> &&
    pod<StartRestore<live_prefix>> &&
    pod<StartRestore<parent_fork>> &&
    pod<ReleaseSlot> &&
    pod<ForgetEntry> &&
    pod<CloseEpoch>,
    "maintenance commands must be POD");

// Tagged slot state sum type: each alternative holds only data valid in that state.
struct Idle {};

struct Pinning {
    op pin;
    purpose why;
    entry_key protect;
};

struct Saving {
    server_save_key key;
    purpose why;
    u64 source_rev;
};

struct WaitingParent {
    u64 request;
    lease parent;
};

struct Restoring {
    u64 request;
    op load;
    source from;
    bool consume_on_success;
    bool allow_reclaim_retry;
};

struct Ready {
    u64 request;
    work phase;
    basis base;
    i32 trim_to;
    std::optional<u64> after_credit_rev;
};

struct InFlightStep {
    u64 request;
    u64 step;
    u64 submitted_request_rev;
    u64 base_view_rev;
    u32 provisional_tokens;
    work phase;
};

struct Retiring {
    op release;
    close_cause why;
    u64 bound_request;
};

using Phase = std::variant<Idle, Pinning, Saving, WaitingParent, Restoring, Ready, InFlightStep, Retiring>;

struct Slot {
    lease key = { 0, -1, 0 };
    view committed = {};
    Phase phase = Idle{};
    u64 last_used_us = 0;
    u64 backed_up_rev = 0;
    u64 last_save_gen = 0;
};

// Request wait predicates and tagged request state sum type.
struct SeatSet {
    i32 named_slot;
    u32 count;
};

struct CreditAfter {
    u64 rev;
};

struct DonorUntil {
    lease donor;
    i32 fork_pos;
    u64 deadline;
};

using interest = std::variant<SeatSet, server_save_key, CreditAfter, DonorUntil>;

struct Queued {
    std::vector<interest> wake_on_any;
};

struct Bound {
    lease slot;
};

struct Terminal {
    end why;
};

using RequestPhase = std::variant<Queued, Bound, Terminal>;

struct Request {
    u64 id = 0;
    u64 revision = 1;
    u64 arrival_seq = 0;
    u64 spec_id = 0;
    u32 committed_tokens = 0;
    u32 provisional_tokens = 0;
    u64 prefix_wait_deadline = 0;
    u64 save_wait_deadline = 0;
    RequestPhase phase = Queued{};
};

// Inbound events from host ingress and execution receipts.
struct Credits {
    u64 epoch;
    u64 rev;
    u64 bytes;
    u64 step_permit;
    u32 saves;
};

struct Arrive {
    u64 request;
    u64 spec_id;
    u64 arrival_seq;
};

struct Cancel {
    u64 request;
};

struct Stop {
    u64 request;
};

struct Control {
    u64 request;
    u64 revision;
    u64 spec_id;
};

struct Pump {
    u64 now;
};

struct Shutdown {};

struct EpochReady {
    u64 epoch;
    slice certified_slots;
    Credits credits;
};

struct EpochLost {
    u64 epoch;
};

struct EpochClosed {
    u64 epoch;
};

struct ResidentLost {
    lease slot;
    u64 prior_rev;
    view clean;
};

struct SaveSnapshotPinned {
    op pin;
    u64 view_rev;
    server_save_key key;
};

struct Untrusted {};
using recovery = std::variant<view, Untrusted>;

struct PinDenied {
    op pin;
    refusal why;
    recovery source_now;
};

struct SaveComplete {
    server_save_key key;
    entry published;
};

struct SaveFailed {
    server_save_key key;
    refusal why;
    recovery source_now;
};

struct RestoreComplete {
    op load;
    view after;
};

struct RestoreFailed {
    op load;
    refusal why;
    recovery destination_now;
};

struct tag {
    lease slot;
    u64 step;
    u64 base_rev;
    u64 submitted_request_rev;
};

static_assert(pod<tag>, "step tag must be POD");

struct StepAccepted {
    tag member;
    view after;
    slice accepted_output;
    u32 accepted_tokens;
    std::variant<work, Terminal> next;
    std::optional<parent_fork> fork;
};

struct Unchanged {
    u64 rev;
};

struct StepFailed {
    tag member;
    refusal why;
    std::variant<Unchanged, Untrusted> recovery;
};

// Explicit zero-output checkpoint-replay edge: restores certified frontier without emitting tokens.
struct ReplayRequired {
    tag member;
    view restored;
    slice replay;
};

struct released {
    op closing;
    lease fresh;
    view actual;
};

struct SlotReleased {
    released ack;
};

struct SlotCancelled {
    released ack;
};

using Event = std::variant<
    Arrive,
    Cancel,
    Stop,
    Control,
    Pump,
    Shutdown,
    EpochReady,
    EpochLost,
    EpochClosed,
    Credits,
    ResidentLost,
    SaveSnapshotPinned,
    PinDenied,
    SaveComplete,
    SaveFailed,
    RestoreComplete,
    RestoreFailed,
    StepAccepted,
    StepFailed,
    ReplayRequired,
    SlotReleased,
    SlotCancelled>;

struct Lane {
    u64 epoch = 0;
    u64 next_serial = 1;
    u64 next_step = 1;
    u64 next_plan_block = 1;
    u64 last_used_step_permit = 0;
    service state = service::offline;
    Credits credits = { 0, 0, 0, 0, 0 };
};

struct refused_image {
    lease slot = { 0, -1, 0 };
    u64 view_rev = 0;
    u64 budget_rev = 0;
    refusal why = refusal::no_space;
};

struct checkpoint_fact {
    i32 n_tokens = 0;
    i32 pos_min = 0;
    i32 pos_max = 0;
};

struct certified_slot_fact {
    i32 slot_id = 0;
    view committed = {};
    u64 last_used_us = 0;
    u64 backed_up_rev = 0;
};

struct request_spec {
    u64 spec_id = 0;
    u64 compatibility = 0;
    u64 policy_id = 0;
    i32 named_slot = -1;
    u32 child_count = 0;
    u64 parent_request = 0;
    slice prompt = { 0, 0, 0 };
    u32 similarity_threshold_permille = 100;
    i32 n_swa_reuse = 0;
    i32 n_ctx_slot = 4096;
    u32 max_provisional_tokens = 1;
    u32 batch_rows_hint = 1;
    u64 prefix_wait_timeout_us = 2000000;
    u64 save_wait_timeout_us = 5000000;
    u32 victim_return_s = 90;
    bool cache_prompt = true;
    bool stateless = false;
    bool preserve_on_evict = true;
    bool allow_discard_on_pressure = true;
    bool allow_prefix_copy = false;
    bool keep_on_stop = true;
    bool allow_reclaim_retry = true;
    bool valid = true;
    std::vector<u64> child_request_ids;
};

// Pure-CPU immutable facts referenced by integer IDs and slices.
struct input_facts {
    std::vector<std::vector<i32>> blocks;
    std::vector<std::vector<checkpoint_fact>> checkpoint_blocks;
    std::vector<std::vector<certified_slot_fact>> certified_slot_blocks;
    std::vector<request_spec> specs;
    u32 max_batch_tokens = 2048;
    u32 min_prefix_copy_tokens = 256;

    const request_spec * find_spec(u64 spec_id) const noexcept {
        for (const auto & spec : specs) {
            if (spec.spec_id == spec_id) {
                return &spec;
            }
        }
        return nullptr;
    }
};

struct State {
    Lane lane;
    const input_facts & inputs;
    std::vector<Slot> slots;
    std::vector<Request> requests;
    std::vector<entry> catalog;
    std::vector<refused_image> refusals;
};

struct sealed_plan {
    u64 members_id = 0;
    u64 rows_id = 0;
    std::vector<member> members;
    std::vector<row> rows;
};

struct Notice {
    u64 request;
    std::variant<slice, Terminal> value;
};

enum class fault_code : u32 {
    none = 0,
    forbidden_slot_event,
    forbidden_slot_transition,
    mismatched_operation_serial,
    mismatched_view_rev,
    mismatched_save_key,
    mismatched_release_ack,
    mismatched_step_member,
    invalid_fresh_lease,
};

struct ProtocolFault {
    fault_code code = fault_code::none;
    slot_state state = slot_state::idle;
    event_kind event = event_kind::pump;
    i32 slot_id = -1;
    u64 request_id = 0;
};

struct Delta {
    std::optional<Lane> lane;
    std::vector<Slot> slots;
    std::vector<Request> requests;
    std::vector<std::variant<entry, ForgetEntry>> catalog;
    std::vector<refused_image> refusals;
    std::optional<sealed_plan> new_plan;
    std::vector<Command> commands;
    std::vector<Notice> notices;
    std::vector<ProtocolFault> faults;
};

} // namespace orch

// Shared composition wire contract for Areas 1-5.
namespace server_fsm {

using Slot = orch::lease;
using Save = orch::server_save_key;
using StepId = gpu_wire::StepId;

struct Turn {
    orch::u64 epoch;
    orch::u64 step;
};

struct Leaf {
    Turn owner;
    orch::u64 serial;
};

struct Read {
    StepId producer;
    orch::u64 grant;
};

template <class T>
struct Values {
    orch::slice range;
};

enum class Mode : orch::u32 {
    hot = 0,
    serial_boundary,
};

enum class HostKind : orch::u32 {
    compact_verify = 0,
    full_logits,
    draft_proposals,
    aux,
    mixed,
};

struct NoHost {};

struct HostRows {
    HostKind kind;
    Read reader;
};

using Access = std::variant<NoHost, HostRows>;

struct Watch {
    orch::u64 domain;
    orch::u64 signal;
    orch::u64 observed;
};

struct Changed {
    orch::u64 domain;
    orch::u64 signal;
    orch::u64 version;
};

struct Need {
    orch::u32 domain;
    orch::u32 resource_class;
    orch::u64 bytes_needed;
    orch::u64 shape_key;
};

struct Busy {
    Values<Watch> any_change;
};

struct Cold {
    Values<Need> missing;
};

struct Unsupported {};
struct Stale {};

struct Fault {
    orch::i32 stage;
    orch::i32 code;
    orch::i32 recovery;
};

using Refusal = std::variant<Busy, Cold, Unsupported, Stale, Fault>;

struct RowMap {
    orch::u32 member_index;
    orch::u32 row_offset;
    orch::u32 row_count;
    HostKind kind;
};

struct SamplingJob {
    orch::tag member;
    orch::u64 sampler_txn;
    orch::u32 first_row;
    orch::u32 n_rows;
    orch::u32 n_real_draft;
    orch::u32 flags;
};

struct Verdict {
    orch::tag member;
    orch::u64 sampler_txn_out;
    orch::u32 n_matched_draft;
    orch::i32 next_token;
    orch::u32 accepted_tokens;
    orch::u32 flags;
};

struct PhaseInput {
    orch::tag member;
    orch::slice tokens;
    orch::u32 n_rows;
    orch::u32 flags;
};

struct Frame {
    orch::u64 request;
    orch::u64 request_rev;
    orch::u64 stream_seq;
    orch::slice payload;
    orch::u32 flags;
};

using ReplayRequired = orch::ReplayRequired;

struct Dropped {
    orch::tag member;
};

using MemberEnd = std::variant<orch::StepAccepted, orch::StepFailed, ReplayRequired, Dropped>;

struct Denied {
    Turn turn;
    Refusal why;
    Values<orch::StepFailed> members;
};

struct Issued {
    Turn turn;
};

struct Products {
    Turn turn;
    StepId from;
    Access access;
    Values<RowMap> rows;
};

struct Judged {
    Turn turn;
    StepId from;
    Access access;
    std::variant<Values<Verdict>, Fault> result;
};

struct NextLeaf {
    Leaf ready;
};

struct GpuFault {
    Turn turn;
    StepId from;
    Fault fault;
};

struct Retired {
    Turn turn;
    Values<MemberEnd> members;
    std::optional<Fault> fault;
};

using Fact = std::variant<
    orch::Event,
    Changed,
    Denied,
    Issued,
    Products,
    Judged,
    NextLeaf,
    GpuFault,
    Retired>;

struct Event {
    orch::u64 order;
    Fact fact;
};

using MaintenanceOp = std::variant<
    orch::PinSnapshot,
    orch::StartSave,
    orch::StartRestore<orch::entry_key>,
    orch::StartRestore<orch::live_prefix>,
    orch::StartRestore<orch::parent_fork>,
    orch::ReleaseSlot,
    orch::ForgetEntry,
    orch::CloseEpoch>;

struct Maintenance {
    Mode mode;
    MaintenanceOp op;
};

struct First {
    orch::SubmitStepIntent intent;
    Mode mode;
};

struct Next {
    Leaf ready;
};

struct TrySubmit {
    std::variant<First, Next> one;
};

struct Judge {
    Turn turn;
    StepId from;
    Access access;
    Values<RowMap> rows;
    Values<SamplingJob> jobs;
};

struct ReleaseRead {
    Read reader;
};

struct Supply {
    Turn turn;
    StepId predecessor;
    Values<PhaseInput> inputs;
};

enum class ApplyKind : orch::u32 {
    keep = 0,
    stop_trim,
    restore_for_replay,
    cancel_trim,
    fail,
};

struct ApplyRow {
    orch::tag member;
    ApplyKind action;
    orch::u32 n_verified_draft;
    orch::i32 logical_cut;
    orch::slice replay;
};

struct Resolve {
    Turn turn;
    Values<ApplyRow> members;
};

struct Emit {
    orch::u64 request;
    orch::u64 request_rev;
    orch::u64 stream_seq;
    Values<Frame> frames;
};

using Effect = std::variant<Maintenance, Judge, ReleaseRead, Supply, Resolve, Emit, TrySubmit>;

struct Command {
    Effect effect;
};

static_assert(orch::pod<Turn> && orch::pod<Leaf> && orch::pod<Read>, "turn/leaf/read must be POD");
static_assert(orch::pod<Watch> && orch::pod<Changed> && orch::pod<Need> && orch::pod<Fault>, "wait/fault records must be POD");
static_assert(orch::pod<RowMap> && orch::pod<SamplingJob> && orch::pod<Verdict> && orch::pod<PhaseInput> && orch::pod<Frame>, "wire payloads must be POD");
static_assert(orch::pod<ApplyRow> && orch::pod<Dropped>, "resolution records must be POD");

} // namespace server_fsm
