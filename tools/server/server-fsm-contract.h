#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <variant>
#include <vector>

// Pure CPU wire contract shared across orchestration, step-loop, and execution adapters.
// Must remain free of backend, model, and device headers.

namespace server_fsm {

using u64 = std::uint64_t;
using u32 = std::uint32_t;
using i32 = std::int32_t;

template <class T>
constexpr bool is_wire_pod =
    std::is_trivially_copyable_v<T> &&
    std::is_standard_layout_v<T> &&
    std::is_trivially_destructible_v<T>;

// Immutable typed range into CPU value-arena storage (never a raw address).
struct Slice {
    u64 block = 0;
    u32 first = 0;
    u32 count = 0;

    bool empty() const noexcept { return count == 0; }
    bool operator==(const Slice & o) const noexcept {
        return block == o.block && first == o.first && count == o.count;
    }
    bool operator!=(const Slice & o) const noexcept { return !(*this == o); }
};

template <class T>
struct Values {
    Slice range;

    bool empty() const noexcept { return range.empty(); }
    u32  size()  const noexcept { return range.count; }
    bool operator==(const Values & o) const noexcept { return range == o.range; }
    bool operator!=(const Values & o) const noexcept { return !(*this == o); }
};

// Generation-tagged identity keys.
struct Slot {
    u64 context_epoch = 0;
    i32 slot_id       = -1;
    u64 lease_gen     = 0;

    bool valid() const noexcept { return context_epoch != 0 && slot_id >= 0 && lease_gen != 0; }
    bool operator==(const Slot & o) const noexcept {
        return context_epoch == o.context_epoch && slot_id == o.slot_id && lease_gen == o.lease_gen;
    }
    bool operator!=(const Slot & o) const noexcept { return !(*this == o); }
};

struct OpKey {
    Slot dst;
    u64  serial = 0;

    bool valid() const noexcept { return dst.valid() && serial != 0; }
    bool operator==(const OpKey & o) const noexcept { return dst == o.dst && serial == o.serial; }
    bool operator!=(const OpKey & o) const noexcept { return !(*this == o); }
};

struct Save {
    u64 context_epoch = 0;
    i32 slot_id       = -1;
    u64 save_gen      = 0;

    bool valid() const noexcept { return context_epoch != 0 && slot_id >= 0 && save_gen != 0; }
    bool operator==(const Save & o) const noexcept {
        return context_epoch == o.context_epoch && slot_id == o.slot_id && save_gen == o.save_gen;
    }
    bool operator!=(const Save & o) const noexcept { return !(*this == o); }
};

// Identifies one logical backend encode/decode/feed/verify call across ranks.
struct StepId {
    u64 context_epoch = 0;
    u64 generation    = 0;

    bool valid() const noexcept { return context_epoch != 0 && generation != 0; }
    bool operator==(const StepId & o) const noexcept {
        return context_epoch == o.context_epoch && generation == o.generation;
    }
    bool operator!=(const StepId & o) const noexcept { return !(*this == o); }
};

// Identifies one server batch-view turn (N); may span dependent StepIds via Leaf.
struct Turn {
    u64 epoch = 0;
    u64 step  = 0;

    bool valid() const noexcept { return epoch != 0 && step != 0; }
    bool operator==(const Turn & o) const noexcept { return epoch == o.epoch && step == o.step; }
    bool operator!=(const Turn & o) const noexcept { return !(*this == o); }
};

// Single-use intra-turn continuation (e.g. draft -> verify or MTP catch-up flush).
struct Leaf {
    Turn owner;
    u64  serial = 0;

    bool valid() const noexcept { return owner.valid() && serial != 0; }
    bool operator==(const Leaf & o) const noexcept { return owner == o.owner && serial == o.serial; }
    bool operator!=(const Leaf & o) const noexcept { return !(*this == o); }
};

// Host output reader grant key; released once after the last CPU reader finishes.
struct Read {
    StepId producer;
    u64    grant = 0;

    bool valid() const noexcept { return producer.valid() && grant != 0; }
    bool operator==(const Read & o) const noexcept { return producer == o.producer && grant == o.grant; }
    bool operator!=(const Read & o) const noexcept { return !(*this == o); }
};

struct EntryKey {
    u64 id  = 0;
    u64 rev = 0;

    bool valid() const noexcept { return id != 0; }
    bool operator==(const EntryKey & o) const noexcept { return id == o.id && rev == o.rev; }
    bool operator!=(const EntryKey & o) const noexcept { return !(*this == o); }
};

// Capacity, execution mode, and FSM enums.
enum class CapacityFit : u32 {
    fits_hot,
    must_wait,
    cold_growth_required,
};

enum class Mode : u32 {
    hot,
    serial_boundary,
};

enum class HostKind : u32 {
    compact_verify,
    full_logits,
    draft_proposals,
    aux,
    mixed,
};

enum class ApplyKind : u32 {
    keep,
    stop_trim,
    restore_for_replay,
    cancel_trim,
    fail,
};

enum class WorkKind : u32 {
    prefill,
    generate,
};

enum class BasisKind : u32 {
    resident,
    cold,
};

enum class SavePurpose : u32 {
    preserve,
    offload,
};

enum class RequestEnd : u32 {
    finished,
    stopped,
    cancelled,
    error,
};

enum class CloseCause : u32 {
    complete,
    host_stop,
    cancel,
    error,
    evict,
    retry,
};

enum class KeepPolicy : u32 {
    committed,
    discard,
};

enum class RefusalKind : u32 {
    busy,
    stale,
    no_space,
    too_large,
    invalid,
    io_error,
};

enum class ServiceState : u32 {
    offline,
    running,
    draining,
    closing,
};

enum class SlotPhase : u32 {
    idle,
    pinning,
    saving,
    waiting_parent,
    restoring,
    ready,
    in_flight_step,
    retiring,
};

enum class RequestPhase : u32 {
    queued,
    bound,
    terminal,
};

enum class TurnPhase : u32 {
    empty,
    offered,
    issued,
    products_ready,
    judging,
    resolving,
    draining_fault,
    retired,
};

enum class CapabilityKind : u32 {
    hot_compact_verify,
    hot_full_logits,
    serial_only,
    mtp_deferred_flush,
};

// Host read access descriptor for a producing GPU step.
struct NoHost {};

struct HostRows {
    HostKind kind = HostKind::full_logits;
    Read     reader;
};

using Access = std::variant<NoHost, HostRows>;

// Versioned signal watches and capacity refusals.
struct Watch {
    u64 domain   = 0;
    u64 signal   = 0;
    u64 observed = 0;

    bool operator==(const Watch & o) const noexcept {
        return domain == o.domain && signal == o.signal && observed == o.observed;
    }
    bool operator!=(const Watch & o) const noexcept { return !(*this == o); }
};

struct Changed {
    u64 domain  = 0;
    u64 signal  = 0;
    u64 version = 0;
};

struct Busy {
    Values<Watch> any_change;
};

struct Need {
    u32  rank_mask       = 0;
    u32  resource_class  = 0;
    u64  bytes           = 0;
    u32  count           = 0;
    bool permanent_limit = false;
};

struct Cold {
    Values<Need> missing;
};

struct Unsupported {};
struct Stale {};

struct Fault {
    i32 stage    = 0;
    i32 code     = 0;
    i32 recovery = 0;
};

using Refusal = std::variant<Busy, Cold, Unsupported, Stale, Fault>;

struct CapacityOffer {
    CapacityFit   fit                 = CapacityFit::fits_hot;
    Values<Watch> waits;
    Values<Need>  cold;
    u64           observed_change_seq = 0;
};

// Certified resident view of a slot or published prompt-cache image.
struct CommittedView {
    u64   rev              = 0;
    u64   compatibility    = 0;
    u64   sampler_spec_rev = 0;
    Slice history;
    Slice checkpoints;
    i32   input_boundary   = 0;
    i32   evaluated        = 0;
    i32   next_pos         = 0;
    i32   target_min       = 0;
    i32   target_max       = -1;
    i32   draft_min        = 0;
    i32   draft_max        = -1;
    bool  has_next_sample  = false;
    i32   next_sample      = -1;
};

struct CacheEntry {
    EntryKey      key;
    CommittedView image;
    u64           bytes = 0;
};

struct LivePrefix {
    Slot donor;
    u64  rev    = 0;
    i32  cutoff = 0;
};

struct ParentFork {
    u64 id = 0;
};

using RestoreSource = std::variant<EntryKey, LivePrefix, ParentFork>;

// Per-member identity carried across submit, verify, resolve, and retirement.
struct MemberTag {
    Slot slot;
    u64  request               = 0;
    u64  step                  = 0;
    u64  base_rev              = 0;
    u64  submitted_request_rev = 0;

    bool operator==(const MemberTag & o) const noexcept {
        return slot == o.slot &&
               request == o.request &&
               step == o.step &&
               base_rev == o.base_rev &&
               submitted_request_rev == o.submitted_request_rev;
    }
    bool operator!=(const MemberTag & o) const noexcept { return !(*this == o); }
};

struct StepMember {
    Slot           slot;
    u64            request         = 0;
    u64            request_rev     = 0;
    u64            view_rev        = 0;
    u64            policy_id       = 0;
    i32            keep_rows       = 0;
    BasisKind      base            = BasisKind::resident;
    HostKind       host_kind       = HostKind::full_logits;
    CapabilityKind capability      = CapabilityKind::hot_full_logits;
    bool           needs_host      = true;
    bool           is_replay       = false;
    bool           needs_mtp_flush = false;
};

struct StepRow {
    u32 member_index = 0;
    i32 token        = 0;
    i32 pos[4]       = { 0, 0, 0, 0 };
    u32 output_flags = 0;
};

struct StepIntent {
    Turn               turn;
    u64                permit = 0;
    Values<StepMember> members;
    Values<StepRow>    rows;
};

struct RowMap {
    Turn     turn;
    StepId   from;
    Slot     slot;
    u64      request      = 0;
    u32      spec_round   = 0;
    u32      row_first    = 0;
    u32      row_count    = 0;
    u32      n_real_draft = 0;
    u32      n_pad_draft  = 0;
    HostKind kind         = HostKind::full_logits;
};

struct SamplingJob {
    MemberTag member;
    u64       sampler_txn_id             = 0;
    u32       row_first                  = 0;
    u32       row_count                  = 0;
    u32       n_real_draft               = 0;
    u32       remaining_budget           = 0;
    bool      has_grammar                = false;
    bool      has_stop_strings           = false;
    bool      supports_direct_partial_rm = true;
    bool      is_draft_proposals         = false;
};

struct Verdict {
    MemberTag member;
    u64       next_sampler_txn_id        = 0;
    u32       n_matched_draft            = 0;
    u32       n_accepted_total           = 0;
    u32       n_rollback_rows            = 0;
    i32       correction_or_bonus        = -1;
    bool      hit_stop                   = false;
    bool      hit_eog                    = false;
    bool      grammar_activated          = false;
    bool      requires_checkpoint_replay = false;
    bool      requires_mtp_flush         = false;
    bool      is_draft_proposals         = false;
    i32       logical_cut                = 0;
    Slice     accepted_tokens;
    Slice     deliverable_frames;
    Slice     replay_tokens;
};

struct PhaseInput {
    MemberTag member;
    u32       n_proposals = 0;
    Slice     proposal_tokens;
    Slice     proposal_positions;
    bool      is_mtp_flush = false;
};

struct Frame {
    u64        request      = 0;
    u64        request_rev  = 0;
    u64        stream_seq   = 0;
    i32        token        = -1;
    bool       is_final     = false;
    RequestEnd final_reason = RequestEnd::finished;
    Slice      payload_bytes;
};

struct ApplyRow {
    MemberTag member;
    ApplyKind action             = ApplyKind::keep;
    u32       n_verified_draft   = 0;
    i32       logical_cut        = 0;
    Slice     replay;
    bool      requires_mtp_flush = false;
};

// Per-member terminal records delivered inside Retired.
struct StepAccepted {
    MemberTag     member;
    CommittedView after;
    Slice         accepted_output;
    bool          terminal        = false;
    WorkKind      next_work       = WorkKind::generate;
    RequestEnd    terminal_reason = RequestEnd::finished;
    bool          has_fork        = false;
    ParentFork    fork;
};

struct StepFailed {
    MemberTag   member;
    RefusalKind why                 = RefusalKind::invalid;
    bool        unchanged_certified = false;
    u64         unchanged_rev       = 0;
};

// Explicit zero-output repair edge: restore certified view and replay without emitting tokens.
struct ReplayRequired {
    MemberTag     member;
    CommittedView restored;
    Slice         replay;
    u32           spec_round = 0;
};

// Closing lease receipt: no client or cache mutation.
struct Dropped {
    MemberTag member;
};

using MemberEnd = std::variant<StepAccepted, StepFailed, ReplayRequired, Dropped>;

// Execution & transfer completion facts flowing into the reducer.
struct Denied {
    Turn               turn;
    Refusal            why;
    Values<StepFailed> members;
};

struct Issued {
    Turn   turn;
    StepId step_id;
};

struct Products {
    Turn           turn;
    StepId         from;
    Access         access;
    Values<RowMap> rows;
};

struct Judged {
    Turn                                    turn;
    StepId                                  from;
    Access                                  access;
    std::variant<Values<Verdict>, Fault>    result;
};

struct NextLeaf {
    Leaf   ready;
    StepId predecessor;
};

struct GpuFault {
    Turn   turn;
    StepId from;
    Fault  fault;
};

struct Retired {
    Turn                 turn;
    Values<MemberEnd>    members;
    std::optional<Fault> fault;
};

struct StepH2DComplete {
    StepId step;
};

struct StepComputeComplete {
    StepId step;
    bool   no_host = false;
};

// Orchestration & host control facts.
struct Credits {
    u64 epoch       = 0;
    u64 rev         = 0;
    u64 bytes       = 0;
    u64 step_permit = 0;
    u32 saves       = 0;
};

struct Arrive {
    u64            request              = 0;
    u64            spec_id              = 0;
    u64            arrival_seq          = 0;
    i32            named_slot           = -1;
    u32            n_children           = 0;
    i32            prompt_tokens        = 0;
    u32            max_predict          = 64;
    CapabilityKind capability           = CapabilityKind::hot_full_logits;
    HostKind       host_kind            = HostKind::full_logits;
    bool           needs_host           = true;
    bool           has_grammar          = false;
    bool           has_stop_strings     = false;
    bool           prefer_victim_prefix = false;
    i32            preferred_slot       = -1;
    u64            preferred_save_gen   = 0;
    u64            preference_deadline  = 0;
    EntryKey       restore_entry;
    bool           has_restore_entry    = false;
    bool           consume_on_restore   = false;
    bool           needs_mtp_flush      = false;
};

struct Cancel {
    u64 request = 0;
};

struct Stop {
    u64 request = 0;
};

struct Control {
    u64  request           = 0;
    u64  revision          = 0;
    u64  spec_id           = 0;
    bool has_grammar       = false;
    bool has_stop_strings  = false;
};

struct Pump {
    u64 now = 0;
};

struct Shutdown {};

struct EpochReady {
    u64     epoch = 0;
    Slice   certified_slots;
    Credits credits;
};

struct EpochLost {
    u64 epoch = 0;
};

struct EpochClosed {
    u64 epoch = 0;
};

struct ResidentLost {
    Slot          slot;
    u64           prior_rev = 0;
    CommittedView clean;
};

struct SaveSnapshotPinned {
    OpKey pin;
    u64   view_rev = 0;
    Save  key;
};

struct PinDenied {
    OpKey         pin;
    RefusalKind   why          = RefusalKind::busy;
    bool          source_valid = true;
    CommittedView source_now;
};

struct SaveComplete {
    Save       key;
    CacheEntry published;
};

struct SaveFailed {
    Save          key;
    RefusalKind   why          = RefusalKind::io_error;
    bool          source_valid = true;
    CommittedView source_now;
};

struct RestoreComplete {
    OpKey         load;
    CommittedView after;
};

struct RestoreFailed {
    OpKey         load;
    RefusalKind   why               = RefusalKind::io_error;
    bool          destination_valid = true;
    CommittedView destination_now;
    bool          recoverable_space = false;
};

struct ReleasedAck {
    OpKey         closing;
    Slot          fresh;
    CommittedView actual;
};

struct SlotReleased {
    ReleasedAck ack;
};

struct SlotCancelled {
    ReleasedAck ack;
};

using Fact = std::variant<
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
    SlotReleased,
    SlotCancelled,
    StepH2DComplete,
    StepComputeComplete,
    Changed,
    Denied,
    Issued,
    Products,
    Judged,
    NextLeaf,
    GpuFault,
    Retired>;

struct Event {
    u64  order = 0;
    Fact fact;
};

// Outgoing commands from the reducer to execution, cache, worker, and HTTP owners.
struct PinSnapshot {
    OpKey       pin;
    u64         view_rev = 0;
    SavePurpose why      = SavePurpose::preserve;
    EntryKey    protect;
};

struct StartSave {
    Save key;
};

struct StartRestoreEntry {
    OpKey    load;
    u64      dest_rev = 0;
    EntryKey from;
    i32      cutoff   = 0;
};

struct StartRestoreLivePrefix {
    OpKey      load;
    u64        dest_rev = 0;
    LivePrefix from;
    i32        cutoff   = 0;
};

struct StartRestoreParentFork {
    OpKey      load;
    u64        dest_rev = 0;
    ParentFork from;
    i32        cutoff   = 0;
};

struct ReleaseSlot {
    OpKey      release;
    CloseCause why           = CloseCause::complete;
    KeepPolicy policy        = KeepPolicy::discard;
    u64        certified_rev = 0;
};

struct ForgetEntry {
    EntryKey entry;
};

struct CloseEpoch {
    u64 epoch = 0;
};

using MaintenanceOp = std::variant<
    PinSnapshot,
    StartSave,
    StartRestoreEntry,
    StartRestoreLivePrefix,
    StartRestoreParentFork,
    ReleaseSlot,
    ForgetEntry,
    CloseEpoch>;

struct Maintenance {
    Mode          mode = Mode::hot;
    MaintenanceOp op;
};

struct First {
    StepIntent intent;
    Mode       mode = Mode::hot;
};

struct Next {
    Leaf ready;
    Mode mode = Mode::hot;
};

struct TrySubmit {
    std::variant<First, Next> one;
};

struct Judge {
    Turn                turn;
    StepId              from;
    Access              access;
    Values<RowMap>      rows;
    Values<SamplingJob> jobs;
};

struct ReleaseRead {
    Read reader;
};

struct Supply {
    Turn               turn;
    StepId             predecessor;
    Values<PhaseInput> inputs;
};

struct Resolve {
    Turn             turn;
    Values<ApplyRow> members;
};

struct Emit {
    u64           request     = 0;
    u64           request_rev = 0;
    u64           stream_seq  = 0;
    Values<Frame> frames;
};

using Effect = std::variant<
    Maintenance,
    Judge,
    ReleaseRead,
    Supply,
    Resolve,
    Emit,
    TrySubmit>;

struct Command {
    Effect effect;
};

// Pure-CPU lookahead candidate descriptor (depth 1). Holds zero device or KV leases.
struct AfterCommit {
    Turn predecessor;
    Slot slot;
    u64  base_rev    = 0;
    u64  request     = 0;
    u64  request_rev = 0;
};

struct ReadyMember {
    Slot slot;
    u64  request       = 0;
    u64  request_rev   = 0;
    u64  base_rev      = 0;
    i32  prompt_tokens = 0;
};

using CandidateMember = std::variant<ReadyMember, AfterCommit>;

struct CandidateTemplate {
    u64                          candidate_id = 0;
    u64                          epoch        = 0;
    std::vector<CandidateMember> members;
    bool                         invalidated  = false;
};

// Compile-time proofs that every wire identity and leaf record is pointer-free POD.
static_assert(is_wire_pod<Slice>);
static_assert(is_wire_pod<Slot>);
static_assert(is_wire_pod<OpKey>);
static_assert(is_wire_pod<Save>);
static_assert(is_wire_pod<StepId>);
static_assert(is_wire_pod<Turn>);
static_assert(is_wire_pod<Leaf>);
static_assert(is_wire_pod<Read>);
static_assert(is_wire_pod<EntryKey>);
static_assert(is_wire_pod<Watch>);
static_assert(is_wire_pod<Changed>);
static_assert(is_wire_pod<Need>);
static_assert(is_wire_pod<Fault>);
static_assert(is_wire_pod<CapacityOffer>);
static_assert(is_wire_pod<CommittedView>);
static_assert(is_wire_pod<CacheEntry>);
static_assert(is_wire_pod<LivePrefix>);
static_assert(is_wire_pod<ParentFork>);
static_assert(is_wire_pod<MemberTag>);
static_assert(is_wire_pod<StepMember>);
static_assert(is_wire_pod<StepRow>);
static_assert(is_wire_pod<StepIntent>);
static_assert(is_wire_pod<RowMap>);
static_assert(is_wire_pod<SamplingJob>);
static_assert(is_wire_pod<Verdict>);
static_assert(is_wire_pod<PhaseInput>);
static_assert(is_wire_pod<Frame>);
static_assert(is_wire_pod<ApplyRow>);
static_assert(is_wire_pod<StepAccepted>);
static_assert(is_wire_pod<StepFailed>);
static_assert(is_wire_pod<ReplayRequired>);
static_assert(is_wire_pod<Dropped>);
static_assert(is_wire_pod<PinSnapshot>);
static_assert(is_wire_pod<StartSave>);
static_assert(is_wire_pod<StartRestoreEntry>);
static_assert(is_wire_pod<StartRestoreLivePrefix>);
static_assert(is_wire_pod<StartRestoreParentFork>);
static_assert(is_wire_pod<ReleaseSlot>);
static_assert(is_wire_pod<ForgetEntry>);
static_assert(is_wire_pod<CloseEpoch>);
static_assert(is_wire_pod<ReleaseRead>);
static_assert(is_wire_pod<Emit>);
static_assert(is_wire_pod<Credits>);
static_assert(is_wire_pod<Arrive>);
static_assert(is_wire_pod<Cancel>);
static_assert(is_wire_pod<Stop>);
static_assert(is_wire_pod<Control>);
static_assert(is_wire_pod<Pump>);
static_assert(is_wire_pod<Shutdown>);
static_assert(is_wire_pod<EpochReady>);
static_assert(is_wire_pod<EpochLost>);
static_assert(is_wire_pod<EpochClosed>);
static_assert(is_wire_pod<ResidentLost>);
static_assert(is_wire_pod<SaveSnapshotPinned>);
static_assert(is_wire_pod<PinDenied>);
static_assert(is_wire_pod<SaveComplete>);
static_assert(is_wire_pod<SaveFailed>);
static_assert(is_wire_pod<RestoreComplete>);
static_assert(is_wire_pod<RestoreFailed>);
static_assert(is_wire_pod<ReleasedAck>);
static_assert(is_wire_pod<SlotReleased>);
static_assert(is_wire_pod<SlotCancelled>);
static_assert(is_wire_pod<StepH2DComplete>);
static_assert(is_wire_pod<StepComputeComplete>);
static_assert(is_wire_pod<AfterCommit>);
static_assert(is_wire_pod<ReadyMember>);

} // namespace server_fsm
