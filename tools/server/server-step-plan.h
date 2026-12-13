#pragma once

#include "llama.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

// Limits for one round of ready prompts. Cache hits, checkpoints and newly started
// children change the rows actually used; each grant starts at the real batch tail.
struct server_prompt_round {
    int32_t batch_limit;
    int32_t prompt_limit;
    int32_t generated;
    int32_t chunk;
    int32_t share;

    int32_t chunk_rows(int32_t n) const {
        return chunk > 0 && n >= chunk ? n / chunk * chunk : n;
    }

    int32_t fill_limit(int32_t used, int32_t remaining, bool splittable, int32_t readers_left) const {
        if (!splittable) {
            return batch_limit;
        }
        const int32_t available = std::max(0, prompt_limit - used);
        int32_t n = share >= 0 ? std::max(1, share) :
                available / readers_left + (available % readers_left != 0);
        if (chunk > 0) {
            if (available < std::min(chunk, prompt_limit - generated) && remaining > available) {
                return used;
            }
            if (share < 0) {
                n = std::max(chunk, chunk_rows(n));
            } else {
                n = std::min(n, chunk_rows(available));
                if (remaining >= chunk) {
                    n = std::min(n, chunk_rows(remaining));
                }
            }
        }
        return used + std::min(available, n);
    }
};

struct server_prompt_plan {
    int32_t batch_limit;
    int32_t generated;
    int32_t prompt_limit;
    int32_t chunk;

    server_prompt_plan(int32_t batch, int32_t generated, int32_t allowance, int32_t chunk)
        : batch_limit(batch), generated(generated),
          prompt_limit(allowance > 0 && generated > 0 ? generated + std::min(batch - generated, allowance) : batch),
          chunk(chunk) {}

    server_prompt_round round(int32_t used, std::vector<int32_t> remaining, bool legacy_share = false) const {
        server_prompt_round result{batch_limit, prompt_limit, generated, chunk, -1};
        if (!legacy_share) {
            for (auto & n : remaining) {
                n = result.chunk_rows(n);
            }
            std::sort(remaining.begin(), remaining.end());
            int32_t available = std::max(0, prompt_limit - used);
            result.share = 0;
            for (size_t i = 0; i < remaining.size(); ++i) {
                result.share = std::max(chunk, result.chunk_rows(available / (int32_t) (remaining.size() - i)));
                if (remaining[i] > result.share || (chunk > 0 && remaining[i] == result.share)) {
                    break;
                }
                available = std::max(0, available - remaining[i]);
            }
        }
        return result;
    }
};

struct server_batch_row {
    int32_t id_slot;
    llama_token token;
    std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
    bool output;
    bool is_prompt; // for stats tracking
    int32_t decision_order = 0;
    int32_t decision_group = 0;
    int32_t i_embd = -1; // row in embd, -1 if this is a token
};

// 0 = no outputs, 1 = last token output only, 2 = all tokens output, -1 = other
inline int prompt_run_output_kind(const std::vector<server_batch_row> & rows, int32_t start, int32_t stop) {
    const int32_t width = stop - start;
    if (width <= 0) {
        return -1;
    }
    int32_t n_out = 0;
    for (int32_t i = start; i < stop; ++i) {
        n_out += rows[i].output ? 1 : 0;
    }
    if (n_out == 0) {
        return 0;
    }
    if (n_out == 1 && rows[stop - 1].output) {
        return 1;
    }
    if (n_out == width) {
        return 2;
    }
    return -1;
}

// One physical target submission. A verification must be wholly within the view.
// Shortening is an execution action, never a side effect of considering a retry.
struct server_decode_plan {
    int32_t begin;
    int32_t end;
    int32_t trim_slot = -1;

    int32_t size() const { return end - begin; }

    static server_decode_plan from_rows(const std::vector<server_batch_row> & rows, int32_t off, int32_t n_max,
            bool separate_kinds, int32_t chunk, int32_t ubatch) {
        int32_t end = off + std::min((int32_t) rows.size() - off, n_max);
        if (separate_kinds) {
            const bool is_prompt = rows[off].is_prompt;
            for (int32_t i = off + 1; i < end; ++i) {
                if (rows[i].is_prompt != is_prompt) {
                    end = i;
                    break;
                }
            }
            if (is_prompt && chunk > 0) {
                // Do not spread a physical batch across every pending sequence. Keep whole,
                // equally sized prompt chunks with matching output layout together; a short tail gets its own view.
                end = std::min(end, off + ubatch / chunk * chunk);
                int32_t first_end = off + 1;
                while (first_end < end && rows[first_end].id_slot == rows[off].id_slot) {
                    ++first_end;
                }
                const int32_t width    = first_end - off;
                const int     out_kind = prompt_run_output_kind(rows, off, first_end);
                for (int32_t i = first_end; i < end;) {
                    int32_t next = i + 1;
                    while (next < (int32_t) rows.size() && rows[next].is_prompt &&
                            rows[next].id_slot == rows[i].id_slot) {
                        ++next;
                    }
                    if (next > end || next - i != width ||
                            out_kind < 0 || prompt_run_output_kind(rows, i, next) != out_kind) {
                        end = i;
                        break;
                    }
                    i = next;
                }
            }
        }
        return {off, end};
    }

    void fit_draft(int32_t slot, int32_t first, int32_t last, bool replay) {
        if (first >= end || last < end) {
            return;
        }
        if (first > begin) {
            end = first;
        } else if (replay) {
            throw std::runtime_error("Context capacity is insufficient to replay the accepted prefix.");
        } else {
            trim_slot = slot;
        }
    }
};
