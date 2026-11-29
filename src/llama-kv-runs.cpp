#include "llama-kv-runs.h"

#include "llama-batch.h"
#include "llama-impl.h"
#include "llama-kv-cells.h"

#include <algorithm>
#include <map>
#include <tuple>

// whether run b holds cell c, and as which of its cells
static bool run_holds(const llama_kv_run & b, uint32_t c, uint32_t & offset) {
    if (c < b.cell || (c - b.cell) % b.stride != 0) {
        return false;
    }
    offset = (c - b.cell)/b.stride;
    return offset < b.len;
}

// run b takes cell c at position p when c comes after its last cell at its stride (any stride for a run of one cell)
static bool run_extend(llama_kv_run & b, uint32_t c, llama_pos p, bool shared) {
    const uint32_t last = b.cell + (b.len - 1)*b.stride;
    if (b.shared != shared || p != b.pos + llama_pos(b.len) || c <= last || (b.len > 1 && c - last != b.stride) ||
            c - last > INT32_MAX) {
        return false;
    }
    b.stride = c - last;
    b.len++;
    return true;
}

void llama_kv_runs::build(const llama_kv_cells & cells, llama_seq_id seq, seq_runs & sr) const {
    sr = seq_runs();
    const auto & pos = cells.positions();
    // Keep 7 extra older cells on SWA so drafted verify groups (up to 8 tokens) retain their window.
    const llama_pos pos_swa = n_swa > 0 ? std::max<llama_pos>(0, cells.seq_pos_max(seq) - 7) : -1;
    const uint32_t n_groups = (cells.used_max_p1() + 63)/64;
    for (uint32_t g = 0; g < n_groups; ++g) {
        for (uint64_t bits = cells.seq_cells64(seq, g); bits; bits &= bits - 1) {
            const uint32_t c = 64*g + ctz64(bits);
            if (n_swa > 0 && llama_hparams::is_masked_swa(n_swa, swa_type, pos[c], pos_swa)) {
                continue;
            }
            const bool shared = cells.seq_count(c) > 1;
            if (sr.runs.empty() || !run_extend(sr.runs.back(), c, pos[c], shared)) {
                sr.runs.push_back({c, pos[c], 1, 1, shared});
            }
            if (pos[c] >= sr.pos_end) {
                sr.pos_end = pos[c];
                sr.tail = sr.runs.size() - 1;
            }
            sr.n_cells++;
            sr.cell_max = c;
        }
    }
    sr.built = true;
}

void llama_kv_runs::sync(const llama_kv_cells & cells) {
    if (seqs.empty()) {
        seqs.resize(LLAMA_MAX_SEQ);
    }
    // a list past 1/64 of the cells costs more to apply than the runs cost to build again
    cells.changes().track(std::max<uint32_t>(256, cells.size()/64));
    const bool listed = cells.changes().take(chg) && synced == &cells;
    synced = &cells;
    if (!listed) {
        for (auto & sr : seqs) {
            sr.built = false;
        }
        return;
    }
    if (chg.empty()) {
        return;
    }
    std::sort(chg.begin(), chg.end());
    chg.erase(std::unique(chg.begin(), chg.end()), chg.end());

    const auto & pos = cells.positions();
    std::vector<uint32_t> added;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_runs & sr = seqs[s];
        if (!sr.built) {
            continue;
        }
        bool stale = false;
        added.clear();
        for (const uint32_t c : chg) {
            const bool holds = !cells.is_empty(c) && cells.seq_has(c, s);
            bool held = false;
            for (size_t i = 0; c <= sr.cell_max && i < sr.runs.size() && !held; ++i) {
                uint32_t offset = 0;
                if (run_holds(sr.runs[i], c, offset)) {
                    // a cell the runs hold stays as it was, whatever other sequences hold it
                    held = true;
                    stale = !holds || pos[c] != sr.runs[i].pos + llama_pos(offset) ||
                        (cells.seq_count(c) > 1) != sr.runs[i].shared;
                }
            }
            if (stale) {
                break;
            }
            if (holds && !held) {
                added.push_back(c);
            }
        }
        // cells added at the end of the sequence, in the order of their positions
        std::sort(added.begin(), added.end(), [&](uint32_t a, uint32_t b) { return pos[a] < pos[b]; });
        for (size_t i = 0; i < added.size() && !stale; ++i) {
            const uint32_t c = added[i];
            const bool shared = cells.seq_count(c) > 1;
            stale = pos[c] != sr.pos_end + 1;
            if (!stale && (sr.runs.empty() || !run_extend(sr.runs[sr.tail], c, pos[c], shared))) {
                sr.runs.push_back({c, pos[c], 1, 1, shared});
                sr.tail = sr.runs.size() - 1;
            }
            sr.n_cells++;
            sr.pos_end = pos[c];
            sr.cell_max = std::max(sr.cell_max, c);
        }
        if (!stale && n_swa > 0 && !added.empty()) {
            // Trim cells older than the sliding window plus 7-token draft verify slack.
            const llama_pos pos_swa = std::max<llama_pos>(0, sr.pos_end - 7);
            for (size_t ri = 0; ri < sr.runs.size(); ) {
                auto & b = sr.runs[ri];
                while (b.len > 0 && llama_hparams::is_masked_swa(n_swa, swa_type, b.pos, pos_swa)) {
                    b.cell += b.stride;
                    b.pos  += 1;
                    b.len  -= 1;
                    sr.n_cells--;
                }
                if (b.len == 0) {
                    sr.runs.erase(sr.runs.begin() + ri);
                    if (sr.tail > ri) {
                        sr.tail--;
                    } else if (sr.tail == ri) {
                        sr.tail = sr.runs.empty() ? 0 : sr.runs.size() - 1;
                    }
                } else {
                    ++ri;
                }
            }
        }
        sr.built = !stale && (n_swa > 0 || sr.n_cells == cells.seq_n_cells(s));
    }
}

const std::vector<llama_kv_run> * llama_kv_runs::get(const llama_kv_cells & cells, llama_seq_id seq, uint32_t n_max) {
    sync(cells);
    seq_runs & sr = seqs[seq];
    if (!sr.built) {
        build(cells, seq, sr);
    }
    return sr.runs.size() <= n_max ? &sr.runs : nullptr;
}

void llama_kv_runs::write_active(const llama_kv_cells & cells, const llama_ubatch & ubatch, int32_t * data, int64_t n_entries,
        std::vector<int32_t> & active_counts) {
    const uint32_t n_rows = ubatch.n_tokens;
    const std::vector<llama_kv_run> * lists[32] = {};
    uint32_t first[32] = {};
    const bool pad_window = n_swa > 0 && swa_type == LLAMA_SWA_TYPE_STANDARD;
    llama_pos min_query[32];
    if (pad_window) {
        std::fill_n(min_query, 32, INT32_MAX);
    }

    // Shared list: stride-1 runs held whole by at least two distinct sequences (skipped on SWA).
    using key = std::tuple<uint32_t, llama_pos, uint32_t>;
    std::map<key, uint32_t> held;
    for (uint32_t r = 0; r < n_rows; ++r) {
        const llama_seq_id seq = ubatch.seq_id[r][0];
        const uint32_t idx = ubatch.seq_idx[seq];
        GGML_ASSERT(idx < 32);
        if (pad_window) {
            min_query[idx] = std::min(min_query[idx], ubatch.pos[r]);
        }
        if (lists[idx]) {
            continue;
        }
        lists[idx] = get(cells, seq, uint32_t(n_entries - 2));
        GGML_ASSERT(lists[idx] && "the step was classed by llama_kv_cache::kv_runs_fit");
        first[idx] = r;
        if (n_swa == 0) {
            for (const auto & b : *lists[idx]) {
                if (b.stride == 1) {
                    held[{b.cell, b.pos, b.len}] |= 1u << idx;
                }
            }
        }
    }
    active_counts.resize(n_rows + 1);
    int32_t * list = data + 4*n_entries*n_rows;
    int32_t n_list = 0, at_list = 0;
    for (auto it = held.begin(); it != held.end();) {
        const auto & [cell, pos, len] = it->first;
        const uint32_t seq_mask = it->second;
        const bool multi_seq = (seq_mask & (seq_mask - 1u)) != 0;
        if (!multi_seq || n_list == n_entries - 2) {
            it = held.erase(it);
            continue;
        }
        int32_t * e = list + 4*(1 + n_list);
        e[0] = int32_t(cell);
        e[1] = pos;
        e[2] = at_list;
        e[3] = int32_t(seq_mask);
        at_list += int32_t(len);
        n_list++;
        ++it;
    }
    list[0] = n_list;
    list[1] = at_list;
    list[2] = 0;
    list[3] = 0;
    int32_t * list_end = list + 4*(1 + n_list);
    list_end[0] = 0;
    list_end[1] = 0;
    list_end[2] = at_list;
    list_end[3] = 0;
    active_counts[n_rows] = n_list + 2;

    // Each row: the shared runs first, then the private runs.
    std::vector<llama_kv_run> ordered;
    for (uint32_t r = 0; r < n_rows; ++r) {
        int32_t * row = data + 4*n_entries*r;
        const llama_seq_id seq = ubatch.seq_id[r][0];
        const uint32_t idx = ubatch.seq_idx[seq];
        const uint32_t src = first[idx];
        if (src != r) {
            active_counts[r] = active_counts[src];
            std::copy_n(data + 4*n_entries*src, 4*active_counts[r], row);
            continue;
        }
        const auto * runs = lists[idx];
        int32_t n = 0, at = 0, n_shared = 0;
        if (pad_window && !runs->empty()) {
            const auto by_pos = [](const auto & a, const auto & b) { return a.pos < b.pos; };
            if (!std::is_sorted(runs->begin(), runs->end(), by_pos)) {
                ordered.assign(runs->begin(), runs->end());
                std::stable_sort(ordered.begin(), ordered.end(), by_pos);
                runs = &ordered;
            }
            const auto & first_run = runs->front();
            const llama_pos retained = std::max<llama_pos>(0, cells.seq_pos_max(seq) - 7 - (llama_pos) n_swa + 1);
            const llama_pos live = std::max<llama_pos>(0, min_query[idx] - (llama_pos) n_swa + 1);
            if (first_run.pos > retained && first_run.pos <= live) {
                // Supply the masked draft slack when its rows are gone, so live keys keep the original CUDA lanes.
                row[4] = int32_t(first_run.cell);
                row[5] = retained;
                row[6] = 0;
                row[7] = 0;
                n = 1;
                at = first_run.pos - retained;
            }
        }
        for (const bool in_list : {true, false}) {
            if (in_list && held.empty()) {
                continue;
            }
            for (const auto & b : *runs) {
                if ((b.stride == 1 && held.count({b.cell, b.pos, b.len})) != in_list) {
                    continue;
                }
                int32_t * e = row + 4*(1 + n);
                e[0] = int32_t(b.cell);
                e[1] = b.pos;
                e[2] = at;
                e[3] = int32_t(b.stride | (in_list ? 1u << 31 : 0u));
                at += int32_t(b.len);
                n_shared += in_list ? int32_t(b.len) : 0;
                n++;
            }
        }
        row[0] = n;
        row[1] = at;
        row[2] = n_shared;
        row[3] = int32_t(idx);
        int32_t * row_end = row + 4*(1 + n);
        row_end[0] = 0;
        row_end[1] = 0;
        row_end[2] = at;
        row_end[3] = 0;
        active_counts[r] = n + 2;
    }
}

void llama_kv_runs::write(const llama_kv_cells & cells, const llama_ubatch & ubatch, int32_t * data, int64_t n_entries) {
    const uint32_t n_rows = ubatch.n_tokens;
    std::fill(data, data + 4*n_entries*(n_rows + 1), 0);
    std::vector<int32_t> active_counts;
    write_active(cells, ubatch, data, n_entries, active_counts);
}
