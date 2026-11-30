#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

struct server_prompt_frontier {
    int request;
    int slot;
    uint64_t incarnation;
    size_t committed;
    uint64_t revision = 0;

    bool operator==(const server_prompt_frontier & other) const {
        return request == other.request && slot == other.slot &&
            incarnation == other.incarnation && committed == other.committed && revision == other.revision;
    }
};

// A span of the immutable request token storage, not a reservation in the context.
struct server_known_prompt {
    server_prompt_frontier key;
    size_t end;
    bool output_all;
    bool valid;
    std::optional<int32_t> common_prefix;
};

class server_known_prompt_batch {
    std::vector<server_known_prompt> members;
    size_t capacity = 0;

public:
    void setup(size_t n_slots) {
        members.clear();
        members.reserve(n_slots);
        capacity = n_slots;
    }

    const server_known_prompt * find(const server_prompt_frontier & key) const {
        const auto it = std::find_if(members.begin(), members.end(),
            [&](const auto & member) { return member.key == key; });
        return it == members.end() ? nullptr : &*it;
    }

    void add(server_prompt_frontier key, const int32_t * tokens, size_t size, int32_t n_vocab, bool output_all,
            std::optional<int32_t> common_prefix = std::nullopt) {
        if (find(key)) {
            return;
        }
        cancel(key.request);
        if (members.size() == capacity) {
            return;
        }
        const bool valid = n_vocab == 0 || size == 0 ||
            std::all_of(tokens, tokens + size, [=](int32_t id) { return id >= 0 && id < n_vocab; });
        members.push_back({key, size, output_all, valid, common_prefix});
    }

    void bind(const server_prompt_frontier & queued, const server_prompt_frontier & bound) {
        for (auto & member : members) {
            if (member.key == queued) {
                member.key = bound;
                return;
            }
        }
    }

    std::optional<server_known_prompt> take(const server_prompt_frontier & key) {
        const auto * member = find(key);
        if (!member) {
            return std::nullopt;
        }
        const auto result = *member;
        cancel(key.request);
        return result;
    }

    void cancel(int request) {
        members.erase(std::remove_if(members.begin(), members.end(),
            [=](const auto & member) { return member.key.request == request; }), members.end());
    }

    void clear() { members.clear(); }
};
