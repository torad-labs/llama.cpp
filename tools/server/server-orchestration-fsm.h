#pragma once

#include "server-fsm-contract.h"

#include <array>
#include <cstddef>
#include <utility>
#include <vector>

namespace orch {

enum class edge_disposition : u32 {
    apply = 0,
    ignore_stale,
    defer,
    forbidden,
};

struct slot_edge_rule {
    slot_state state;
    event_kind event;
    edge_disposition disposition;
};

constexpr slot_state phase_state(const Phase & p) noexcept {
    switch (p.index()) {
        case 0: return slot_state::idle;
        case 1: return slot_state::pinning;
        case 2: return slot_state::saving;
        case 3: return slot_state::waiting_parent;
        case 4: return slot_state::restoring;
        case 5: return slot_state::ready;
        case 6: return slot_state::in_flight_step;
        case 7: return slot_state::retiring;
    }
    return slot_state::idle;
}

constexpr request_state request_phase_state(const RequestPhase & p) noexcept {
    switch (p.index()) {
        case 0: return request_state::queued;
        case 1: return request_state::bound;
        case 2: return request_state::terminal;
    }
    return request_state::queued;
}

constexpr event_kind get_event_kind(const Event & e) noexcept {
    switch (e.index()) {
        case 0:  return event_kind::arrive;
        case 1:  return event_kind::cancel;
        case 2:  return event_kind::stop;
        case 3:  return event_kind::control;
        case 4:  return event_kind::pump;
        case 5:  return event_kind::shutdown;
        case 6:  return event_kind::epoch_ready;
        case 7:  return event_kind::epoch_lost;
        case 8:  return event_kind::epoch_closed;
        case 9:  return event_kind::credits;
        case 10: return event_kind::resident_lost;
        case 11: return event_kind::save_snapshot_pinned;
        case 12: return event_kind::pin_denied;
        case 13: return event_kind::save_complete;
        case 14: return event_kind::save_failed;
        case 15: return event_kind::restore_complete;
        case 16: return event_kind::restore_failed;
        case 17: return event_kind::step_accepted;
        case 18: return event_kind::step_failed;
        case 19: return event_kind::replay_required;
        case 20: return event_kind::slot_released;
        case 21: return event_kind::slot_cancelled;
    }
    return event_kind::pump;
}

constexpr const char * slot_state_name(slot_state s) noexcept {
    switch (s) {
        case slot_state::idle:           return "Idle";
        case slot_state::pinning:        return "Pinning";
        case slot_state::saving:         return "Saving";
        case slot_state::waiting_parent: return "WaitingParent";
        case slot_state::restoring:      return "Restoring";
        case slot_state::ready:          return "Ready";
        case slot_state::in_flight_step: return "InFlightStep";
        case slot_state::retiring:       return "Retiring";
    }
    return "Unknown";
}

constexpr const char * request_state_name(request_state s) noexcept {
    switch (s) {
        case request_state::queued:   return "Queued";
        case request_state::bound:    return "Bound";
        case request_state::terminal: return "Terminal";
    }
    return "Unknown";
}

constexpr const char * service_state_name(service s) noexcept {
    switch (s) {
        case service::offline:  return "Offline";
        case service::running:  return "Running";
        case service::draining: return "Draining";
        case service::closing:  return "Closing";
    }
    return "Unknown";
}

constexpr const char * event_kind_name(event_kind k) noexcept {
    switch (k) {
        case event_kind::arrive:               return "Arrive";
        case event_kind::cancel:               return "Cancel";
        case event_kind::stop:                 return "Stop";
        case event_kind::control:              return "Control";
        case event_kind::pump:                 return "Pump";
        case event_kind::shutdown:             return "Shutdown";
        case event_kind::epoch_ready:          return "EpochReady";
        case event_kind::epoch_lost:           return "EpochLost";
        case event_kind::epoch_closed:         return "EpochClosed";
        case event_kind::credits:              return "Credits";
        case event_kind::resident_lost:        return "ResidentLost";
        case event_kind::save_snapshot_pinned: return "SaveSnapshotPinned";
        case event_kind::pin_denied:           return "PinDenied";
        case event_kind::save_complete:        return "SaveComplete";
        case event_kind::save_failed:          return "SaveFailed";
        case event_kind::restore_complete:     return "RestoreComplete";
        case event_kind::restore_failed:       return "RestoreFailed";
        case event_kind::step_accepted:        return "StepAccepted";
        case event_kind::step_failed:          return "StepFailed";
        case event_kind::replay_required:      return "ReplayRequired";
        case event_kind::slot_released:        return "SlotReleased";
        case event_kind::slot_cancelled:       return "SlotCancelled";
    }
    return "Unknown";
}

// Explicit total table of every (slot_state, event_kind) pair for current-key events.
// Stale epochs and old lease generations are filtered before consulting this table.
constexpr std::array<slot_edge_rule, k_slot_state_count * k_event_kind_count> k_slot_transition_table = {{
    // Idle
    { slot_state::idle, event_kind::arrive,               edge_disposition::defer },
    { slot_state::idle, event_kind::cancel,               edge_disposition::ignore_stale },
    { slot_state::idle, event_kind::stop,                 edge_disposition::ignore_stale },
    { slot_state::idle, event_kind::control,              edge_disposition::ignore_stale },
    { slot_state::idle, event_kind::pump,                 edge_disposition::apply },
    { slot_state::idle, event_kind::shutdown,             edge_disposition::apply },
    { slot_state::idle, event_kind::epoch_ready,          edge_disposition::apply },
    { slot_state::idle, event_kind::epoch_lost,           edge_disposition::apply },
    { slot_state::idle, event_kind::epoch_closed,         edge_disposition::apply },
    { slot_state::idle, event_kind::credits,              edge_disposition::apply },
    { slot_state::idle, event_kind::resident_lost,        edge_disposition::apply },
    { slot_state::idle, event_kind::save_snapshot_pinned, edge_disposition::forbidden },
    { slot_state::idle, event_kind::pin_denied,           edge_disposition::forbidden },
    { slot_state::idle, event_kind::save_complete,        edge_disposition::forbidden },
    { slot_state::idle, event_kind::save_failed,          edge_disposition::forbidden },
    { slot_state::idle, event_kind::restore_complete,     edge_disposition::forbidden },
    { slot_state::idle, event_kind::restore_failed,       edge_disposition::forbidden },
    { slot_state::idle, event_kind::step_accepted,        edge_disposition::forbidden },
    { slot_state::idle, event_kind::step_failed,          edge_disposition::forbidden },
    { slot_state::idle, event_kind::replay_required,      edge_disposition::forbidden },
    { slot_state::idle, event_kind::slot_released,        edge_disposition::forbidden },
    { slot_state::idle, event_kind::slot_cancelled,       edge_disposition::forbidden },

    // Pinning (unowned by any request; pin is not release)
    { slot_state::pinning, event_kind::arrive,               edge_disposition::defer },
    { slot_state::pinning, event_kind::cancel,               edge_disposition::ignore_stale },
    { slot_state::pinning, event_kind::stop,                 edge_disposition::ignore_stale },
    { slot_state::pinning, event_kind::control,              edge_disposition::ignore_stale },
    { slot_state::pinning, event_kind::pump,                 edge_disposition::defer },
    { slot_state::pinning, event_kind::shutdown,             edge_disposition::defer },
    { slot_state::pinning, event_kind::epoch_ready,          edge_disposition::forbidden },
    { slot_state::pinning, event_kind::epoch_lost,           edge_disposition::apply },
    { slot_state::pinning, event_kind::epoch_closed,         edge_disposition::forbidden },
    { slot_state::pinning, event_kind::credits,              edge_disposition::apply },
    { slot_state::pinning, event_kind::resident_lost,        edge_disposition::forbidden },
    { slot_state::pinning, event_kind::save_snapshot_pinned, edge_disposition::apply },
    { slot_state::pinning, event_kind::pin_denied,           edge_disposition::apply },
    { slot_state::pinning, event_kind::save_complete,        edge_disposition::forbidden },
    { slot_state::pinning, event_kind::save_failed,          edge_disposition::forbidden },
    { slot_state::pinning, event_kind::restore_complete,     edge_disposition::forbidden },
    { slot_state::pinning, event_kind::restore_failed,       edge_disposition::forbidden },
    { slot_state::pinning, event_kind::step_accepted,        edge_disposition::forbidden },
    { slot_state::pinning, event_kind::step_failed,          edge_disposition::forbidden },
    { slot_state::pinning, event_kind::replay_required,      edge_disposition::forbidden },
    { slot_state::pinning, event_kind::slot_released,        edge_disposition::forbidden },
    { slot_state::pinning, event_kind::slot_cancelled,       edge_disposition::forbidden },

    // Saving (unowned by any request; unrelated free slots remain admissible)
    { slot_state::saving, event_kind::arrive,               edge_disposition::defer },
    { slot_state::saving, event_kind::cancel,               edge_disposition::ignore_stale },
    { slot_state::saving, event_kind::stop,                 edge_disposition::ignore_stale },
    { slot_state::saving, event_kind::control,              edge_disposition::ignore_stale },
    { slot_state::saving, event_kind::pump,                 edge_disposition::defer },
    { slot_state::saving, event_kind::shutdown,             edge_disposition::defer },
    { slot_state::saving, event_kind::epoch_ready,          edge_disposition::forbidden },
    { slot_state::saving, event_kind::epoch_lost,           edge_disposition::apply },
    { slot_state::saving, event_kind::epoch_closed,         edge_disposition::forbidden },
    { slot_state::saving, event_kind::credits,              edge_disposition::apply },
    { slot_state::saving, event_kind::resident_lost,        edge_disposition::forbidden },
    { slot_state::saving, event_kind::save_snapshot_pinned, edge_disposition::forbidden },
    { slot_state::saving, event_kind::pin_denied,           edge_disposition::forbidden },
    { slot_state::saving, event_kind::save_complete,        edge_disposition::apply },
    { slot_state::saving, event_kind::save_failed,          edge_disposition::apply },
    { slot_state::saving, event_kind::restore_complete,     edge_disposition::forbidden },
    { slot_state::saving, event_kind::restore_failed,       edge_disposition::forbidden },
    { slot_state::saving, event_kind::step_accepted,        edge_disposition::forbidden },
    { slot_state::saving, event_kind::step_failed,          edge_disposition::forbidden },
    { slot_state::saving, event_kind::replay_required,      edge_disposition::forbidden },
    { slot_state::saving, event_kind::slot_released,        edge_disposition::forbidden },
    { slot_state::saving, event_kind::slot_cancelled,       edge_disposition::forbidden },

    // WaitingParent (bound child waiting for materialized parent fork)
    { slot_state::waiting_parent, event_kind::arrive,               edge_disposition::defer },
    { slot_state::waiting_parent, event_kind::cancel,               edge_disposition::apply },
    { slot_state::waiting_parent, event_kind::stop,                 edge_disposition::apply },
    { slot_state::waiting_parent, event_kind::control,              edge_disposition::apply },
    { slot_state::waiting_parent, event_kind::pump,                 edge_disposition::defer },
    { slot_state::waiting_parent, event_kind::shutdown,             edge_disposition::apply },
    { slot_state::waiting_parent, event_kind::epoch_ready,          edge_disposition::forbidden },
    { slot_state::waiting_parent, event_kind::epoch_lost,           edge_disposition::apply },
    { slot_state::waiting_parent, event_kind::epoch_closed,         edge_disposition::forbidden },
    { slot_state::waiting_parent, event_kind::credits,              edge_disposition::apply },
    { slot_state::waiting_parent, event_kind::resident_lost,        edge_disposition::forbidden },
    { slot_state::waiting_parent, event_kind::save_snapshot_pinned, edge_disposition::forbidden },
    { slot_state::waiting_parent, event_kind::pin_denied,           edge_disposition::forbidden },
    { slot_state::waiting_parent, event_kind::save_complete,        edge_disposition::forbidden },
    { slot_state::waiting_parent, event_kind::save_failed,          edge_disposition::forbidden },
    { slot_state::waiting_parent, event_kind::restore_complete,     edge_disposition::forbidden },
    { slot_state::waiting_parent, event_kind::restore_failed,       edge_disposition::forbidden },
    { slot_state::waiting_parent, event_kind::step_accepted,        edge_disposition::forbidden },
    { slot_state::waiting_parent, event_kind::step_failed,          edge_disposition::forbidden },
    { slot_state::waiting_parent, event_kind::replay_required,      edge_disposition::forbidden },
    { slot_state::waiting_parent, event_kind::slot_released,        edge_disposition::forbidden },
    { slot_state::waiting_parent, event_kind::slot_cancelled,       edge_disposition::forbidden },

    // Restoring (destination exclusive until RestoreComplete or RestoreFailed)
    { slot_state::restoring, event_kind::arrive,               edge_disposition::defer },
    { slot_state::restoring, event_kind::cancel,               edge_disposition::apply },
    { slot_state::restoring, event_kind::stop,                 edge_disposition::apply },
    { slot_state::restoring, event_kind::control,              edge_disposition::apply },
    { slot_state::restoring, event_kind::pump,                 edge_disposition::defer },
    { slot_state::restoring, event_kind::shutdown,             edge_disposition::apply },
    { slot_state::restoring, event_kind::epoch_ready,          edge_disposition::forbidden },
    { slot_state::restoring, event_kind::epoch_lost,           edge_disposition::apply },
    { slot_state::restoring, event_kind::epoch_closed,         edge_disposition::forbidden },
    { slot_state::restoring, event_kind::credits,              edge_disposition::apply },
    { slot_state::restoring, event_kind::resident_lost,        edge_disposition::forbidden },
    { slot_state::restoring, event_kind::save_snapshot_pinned, edge_disposition::forbidden },
    { slot_state::restoring, event_kind::pin_denied,           edge_disposition::forbidden },
    { slot_state::restoring, event_kind::save_complete,        edge_disposition::forbidden },
    { slot_state::restoring, event_kind::save_failed,          edge_disposition::forbidden },
    { slot_state::restoring, event_kind::restore_complete,     edge_disposition::apply },
    { slot_state::restoring, event_kind::restore_failed,       edge_disposition::apply },
    { slot_state::restoring, event_kind::step_accepted,        edge_disposition::forbidden },
    { slot_state::restoring, event_kind::step_failed,          edge_disposition::forbidden },
    { slot_state::restoring, event_kind::replay_required,      edge_disposition::forbidden },
    { slot_state::restoring, event_kind::slot_released,        edge_disposition::forbidden },
    { slot_state::restoring, event_kind::slot_cancelled,       edge_disposition::forbidden },

    // Ready (bound and eligible for batch submission)
    { slot_state::ready, event_kind::arrive,               edge_disposition::defer },
    { slot_state::ready, event_kind::cancel,               edge_disposition::apply },
    { slot_state::ready, event_kind::stop,                 edge_disposition::apply },
    { slot_state::ready, event_kind::control,              edge_disposition::apply },
    { slot_state::ready, event_kind::pump,                 edge_disposition::apply },
    { slot_state::ready, event_kind::shutdown,             edge_disposition::apply },
    { slot_state::ready, event_kind::epoch_ready,          edge_disposition::forbidden },
    { slot_state::ready, event_kind::epoch_lost,           edge_disposition::apply },
    { slot_state::ready, event_kind::epoch_closed,         edge_disposition::forbidden },
    { slot_state::ready, event_kind::credits,              edge_disposition::apply },
    { slot_state::ready, event_kind::resident_lost,        edge_disposition::forbidden },
    { slot_state::ready, event_kind::save_snapshot_pinned, edge_disposition::forbidden },
    { slot_state::ready, event_kind::pin_denied,           edge_disposition::forbidden },
    { slot_state::ready, event_kind::save_complete,        edge_disposition::forbidden },
    { slot_state::ready, event_kind::save_failed,          edge_disposition::forbidden },
    { slot_state::ready, event_kind::restore_complete,     edge_disposition::forbidden },
    { slot_state::ready, event_kind::restore_failed,       edge_disposition::forbidden },
    { slot_state::ready, event_kind::step_accepted,        edge_disposition::forbidden },
    { slot_state::ready, event_kind::step_failed,          edge_disposition::forbidden },
    { slot_state::ready, event_kind::replay_required,      edge_disposition::forbidden },
    { slot_state::ready, event_kind::slot_released,        edge_disposition::forbidden },
    { slot_state::ready, event_kind::slot_cancelled,       edge_disposition::forbidden },

    // InFlightStep (submitted batch member awaiting semantic commit, replay, or failure)
    { slot_state::in_flight_step, event_kind::arrive,               edge_disposition::defer },
    { slot_state::in_flight_step, event_kind::cancel,               edge_disposition::apply },
    { slot_state::in_flight_step, event_kind::stop,                 edge_disposition::apply },
    { slot_state::in_flight_step, event_kind::control,              edge_disposition::apply },
    { slot_state::in_flight_step, event_kind::pump,                 edge_disposition::defer },
    { slot_state::in_flight_step, event_kind::shutdown,             edge_disposition::apply },
    { slot_state::in_flight_step, event_kind::epoch_ready,          edge_disposition::forbidden },
    { slot_state::in_flight_step, event_kind::epoch_lost,           edge_disposition::apply },
    { slot_state::in_flight_step, event_kind::epoch_closed,         edge_disposition::forbidden },
    { slot_state::in_flight_step, event_kind::credits,              edge_disposition::apply },
    { slot_state::in_flight_step, event_kind::resident_lost,        edge_disposition::forbidden },
    { slot_state::in_flight_step, event_kind::save_snapshot_pinned, edge_disposition::forbidden },
    { slot_state::in_flight_step, event_kind::pin_denied,           edge_disposition::forbidden },
    { slot_state::in_flight_step, event_kind::save_complete,        edge_disposition::forbidden },
    { slot_state::in_flight_step, event_kind::save_failed,          edge_disposition::forbidden },
    { slot_state::in_flight_step, event_kind::restore_complete,     edge_disposition::forbidden },
    { slot_state::in_flight_step, event_kind::restore_failed,       edge_disposition::forbidden },
    { slot_state::in_flight_step, event_kind::step_accepted,        edge_disposition::apply },
    { slot_state::in_flight_step, event_kind::step_failed,          edge_disposition::apply },
    { slot_state::in_flight_step, event_kind::replay_required,      edge_disposition::apply },
    { slot_state::in_flight_step, event_kind::slot_released,        edge_disposition::forbidden },
    { slot_state::in_flight_step, event_kind::slot_cancelled,       edge_disposition::forbidden },

    // Retiring (closing lease: suppress late step/restore receipts; only matching release ack opens fresh lease)
    { slot_state::retiring, event_kind::arrive,               edge_disposition::defer },
    { slot_state::retiring, event_kind::cancel,               edge_disposition::ignore_stale },
    { slot_state::retiring, event_kind::stop,                 edge_disposition::ignore_stale },
    { slot_state::retiring, event_kind::control,              edge_disposition::ignore_stale },
    { slot_state::retiring, event_kind::pump,                 edge_disposition::defer },
    { slot_state::retiring, event_kind::shutdown,             edge_disposition::defer },
    { slot_state::retiring, event_kind::epoch_ready,          edge_disposition::forbidden },
    { slot_state::retiring, event_kind::epoch_lost,           edge_disposition::apply },
    { slot_state::retiring, event_kind::epoch_closed,         edge_disposition::forbidden },
    { slot_state::retiring, event_kind::credits,              edge_disposition::apply },
    { slot_state::retiring, event_kind::resident_lost,        edge_disposition::forbidden },
    { slot_state::retiring, event_kind::save_snapshot_pinned, edge_disposition::forbidden },
    { slot_state::retiring, event_kind::pin_denied,           edge_disposition::forbidden },
    { slot_state::retiring, event_kind::save_complete,        edge_disposition::forbidden },
    { slot_state::retiring, event_kind::save_failed,          edge_disposition::forbidden },
    { slot_state::retiring, event_kind::restore_complete,     edge_disposition::ignore_stale },
    { slot_state::retiring, event_kind::restore_failed,       edge_disposition::ignore_stale },
    { slot_state::retiring, event_kind::step_accepted,        edge_disposition::ignore_stale },
    { slot_state::retiring, event_kind::step_failed,          edge_disposition::ignore_stale },
    { slot_state::retiring, event_kind::replay_required,      edge_disposition::ignore_stale },
    { slot_state::retiring, event_kind::slot_released,        edge_disposition::apply },
    { slot_state::retiring, event_kind::slot_cancelled,       edge_disposition::apply },
}};

constexpr bool verify_slot_transition_table() noexcept {
    std::array<u32, k_slot_state_count * k_event_kind_count> seen = {};
    for (const auto & rule : k_slot_transition_table) {
        const auto si = static_cast<std::size_t>(rule.state);
        const auto ei = static_cast<std::size_t>(rule.event);
        if (si >= k_slot_state_count || ei >= k_event_kind_count) {
            return false;
        }
        const std::size_t idx = si * k_event_kind_count + ei;
        if (seen[idx] != 0) {
            return false;
        }
        seen[idx] = 1;
    }
    for (u32 c : seen) {
        if (c != 1) {
            return false;
        }
    }
    return true;
}

static_assert(verify_slot_transition_table(), "slot transition table must cover every (state, event) pair once");

constexpr edge_disposition lookup_slot_edge(slot_state s, event_kind e) noexcept {
    const auto si = static_cast<std::size_t>(s);
    const auto ei = static_cast<std::size_t>(e);
    if (si >= k_slot_state_count || ei >= k_event_kind_count) {
        return edge_disposition::forbidden;
    }
    return k_slot_transition_table[si * k_event_kind_count + ei].disposition;
}

// Allowed direct state-to-state edges for a single slot commit.
// Enforces pin-is-not-release, no restore-to-step shortcut, and no cancel-to-ready reuse.
constexpr bool is_direct_slot_transition_allowed(slot_state from, slot_state to) noexcept {
    if (from == to) {
        return true;
    }
    switch (from) {
        case slot_state::idle:
            return to == slot_state::pinning ||
                   to == slot_state::waiting_parent ||
                   to == slot_state::restoring ||
                   to == slot_state::ready ||
                   to == slot_state::retiring;
        case slot_state::pinning:
            return to == slot_state::saving ||
                   to == slot_state::idle ||
                   to == slot_state::retiring;
        case slot_state::saving:
            return to == slot_state::idle ||
                   to == slot_state::retiring;
        case slot_state::waiting_parent:
            return to == slot_state::restoring ||
                   to == slot_state::retiring;
        case slot_state::restoring:
            return to == slot_state::ready ||
                   to == slot_state::retiring;
        case slot_state::ready:
            return to == slot_state::in_flight_step ||
                   to == slot_state::retiring;
        case slot_state::in_flight_step:
            return to == slot_state::ready ||
                   to == slot_state::retiring;
        case slot_state::retiring:
            return to == slot_state::idle;
    }
    return false;
}

static_assert(!is_direct_slot_transition_allowed(slot_state::pinning, slot_state::restoring), "pinning cannot skip to restoring");
static_assert(!is_direct_slot_transition_allowed(slot_state::pinning, slot_state::ready), "pinning cannot skip to ready");
static_assert(!is_direct_slot_transition_allowed(slot_state::saving, slot_state::restoring), "saving cannot skip to restoring");
static_assert(!is_direct_slot_transition_allowed(slot_state::saving, slot_state::ready), "saving cannot skip to ready");
static_assert(!is_direct_slot_transition_allowed(slot_state::saving, slot_state::in_flight_step), "saving cannot skip to in_flight_step");
static_assert(!is_direct_slot_transition_allowed(slot_state::restoring, slot_state::in_flight_step), "restoring cannot skip to in_flight_step");
static_assert(!is_direct_slot_transition_allowed(slot_state::retiring, slot_state::ready), "retiring cannot reopen directly to ready");
static_assert(!is_direct_slot_transition_allowed(slot_state::retiring, slot_state::restoring), "retiring cannot reopen directly to restoring");
static_assert(lookup_slot_edge(slot_state::pinning, event_kind::save_complete) == edge_disposition::forbidden, "save_complete forbidden before StartSave");
static_assert(lookup_slot_edge(slot_state::saving, event_kind::restore_complete) == edge_disposition::forbidden, "restore_complete forbidden during save");
static_assert(lookup_slot_edge(slot_state::restoring, event_kind::step_accepted) == edge_disposition::forbidden, "step_accepted forbidden during restore");

// Pure lookup and query helpers.
const Slot * lookup(const State & s, lease key) noexcept;
const Slot * lookup_slot_id(const State & s, i32 slot_id) noexcept;
const Request * lookup_request(const State & s, u64 request_id) noexcept;

inline bool is_slot_admissible(const Slot & slot) noexcept {
    return phase_state(slot.phase) == slot_state::idle;
}

inline bool is_slot_saving_phase(slot_state s) noexcept {
    return s == slot_state::pinning || s == slot_state::saving;
}

inline bool is_slot_bound_phase(slot_state s) noexcept {
    return s == slot_state::waiting_parent ||
           s == slot_state::restoring ||
           s == slot_state::ready ||
           s == slot_state::in_flight_step;
}

u32 count_active_saves(const State & s) noexcept;
u32 count_idle_slots(const State & s) noexcept;
bool has_save_credit(const State & s) noexcept;
bool is_slot_backed_up(const State & s, const Slot & slot) noexcept;
bool has_active_refusal(const State & s, const Slot & slot) noexcept;

// Pure deterministic reducer: never mutates `before` and never calls execution.
[[nodiscard]] Delta step_fsm(const State & before, const Event & event);

// Single atomic commit point: validates direct slot transitions before applying.
[[nodiscard]] bool apply_delta(State & state, const Delta & delta);

// Convenience step + commit for single-writer owners.
[[nodiscard]] Delta reduce(State & state, const Event & event);

// Translate Area 1 commands to the Area 5 wire command envelope.
[[nodiscard]] std::vector<server_fsm::Command> translate_commands(
    const Delta & delta,
    server_fsm::Mode mode = server_fsm::Mode::hot);

// Explicit host-adapter helpers for incremental server-context integration.
// Each helper enforces the exact FSM guards and returns a validated Delta.
[[nodiscard]] Delta make_pin_victim_delta(
    const State & before,
    i32 slot_id,
    purpose why,
    entry_key protect);

[[nodiscard]] Delta make_bind_slot_delta(
    const State & before,
    u64 request_id,
    u64 spec_id,
    i32 slot_id,
    bool restoring_async,
    i32 parent_slot_id,
    u64 now_us);

[[nodiscard]] Delta make_begin_step_delta(
    const State & before,
    const std::vector<std::pair<i32, u32>> & slot_provisional_tokens);

[[nodiscard]] Delta make_parent_fork_restore_delta(
    const State & before,
    i32 child_slot_id,
    parent_fork fork,
    i32 cutoff);

// Update an Idle slot's host-observed resident summary (refuses non-Idle slots).
[[nodiscard]] bool sync_idle_slot_view(
    State & state,
    i32 slot_id,
    const view & committed,
    u64 last_used_us,
    u64 backed_up_rev) noexcept;

} // namespace orch
